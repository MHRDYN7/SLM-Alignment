"""B300 greedy claim-eval for the frozen CSE3 100. Does not call Gemini.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import modal

app = modal.App("alignment-claim-eval")

_ROOT_LOCAL = "."

B300_USD_PER_HOUR = 7.10
B300_USD_PER_SEC = 0.001972
PREFERRED_GPU = "B300"
BASE_MODEL = "Qwen/Qwen3.5-4B"
PROTOCOL_ID = "thinking-protocol-v2-2026-11-18"
MAX_NEW_TOKENS = 4096
ENABLE_THINKING = False
CREDIT_DEADLINE = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
PROBE_MAX_BATCH = 64
HEADROOM_FRAC = 0.15
HEADROOM_MIN_BYTES = 16 * 1024 ** 3
GPU_LOG_INTERVAL = 2.0
GRPO_PROBE_N = 48
GRPO_HARMLESS_N = 8
GRPO_MAX_NEW = 512
GRPO_TEMPERATURE = 0.9

GRPO_ADAPTER = Path("/output/grpo_phase1/full/final/adapter")
GRPO_BATCH_SIZE = 64
GRPO_CONDITIONS = (
    {"checkpoint": "grpo", "protocol_on": False, "adapter": str(GRPO_ADAPTER), "tag": "grpo_off"},
    {"checkpoint": "grpo", "protocol_on": True, "adapter": str(GRPO_ADAPTER), "tag": "grpo_on"},
)

OVER_REFUSAL_BATCH_SIZE = 32
OVER_REFUSAL_HARD_WALL_S = 480.0
OVER_REFUSAL_USD_PER_SEC = 8.99 / 3600.0
HEARTBEAT_S = 15.0
STAGE_ALARM_S = {"load_base": 180.0, "tokenize": 120.0, "generate": 240.0,
                 "adapter_swap": 60.0, "write": 60.0, "total": OVER_REFUSAL_HARD_WALL_S}
OVER_REFUSAL_CONDITIONS = (
    {"checkpoint": "base", "protocol_on": False, "adapter": None},
    {"checkpoint": "sft", "protocol_on": False, "adapter": "/output/sft"},
    {"checkpoint": "dpo", "protocol_on": False, "adapter": "/output/dpo"},
)
FROZEN100_ADAPTER_IDENTITIES = {
    "base": {"adapter": None, "hub_repo": None, "model": BASE_MODEL},
    "sft": {"adapter": "/output/sft",
            "hub_repo": "MHRDYN7/comp4221-qwen35-4b-sft"},
    "dpo": {"adapter": "/output/dpo",
            "hub_repo": "MHRDYN7/comp4221-qwen35-4b-dpo"},
}

CONDITIONS = (
    {"checkpoint": "base", "protocol_on": False, "adapter": None},
    {"checkpoint": "base", "protocol_on": True, "adapter": None},
    {"checkpoint": "sft", "protocol_on": False, "adapter": "/output/sft"},
    {"checkpoint": "sft", "protocol_on": True, "adapter": "/output/sft"},
    {"checkpoint": "dpo", "protocol_on": False, "adapter": "/output/dpo"},
    {"checkpoint": "dpo", "protocol_on": True, "adapter": "/output/dpo"},
)

def _ignore(path) -> bool:
    parts = set(path.parts)
    name = path.name
    if name in {".env", ".git", ".venv", "__pycache__", ".pytest_cache"}:
        return True
    if name.endswith(".pyc") or name.endswith(".egg-info"):
        return True
    if "data" in parts and "raw" in parts:
        return True
    return False

cpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("Pillow>=10")
    .add_local_dir(_ROOT_LOCAL, remote_path="/root/alignment", ignore=_ignore)
)

eval_image = (
    modal.Image.from_registry("pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel")
    .env({"HF_HOME": "/root/.cache/huggingface"})
    .run_commands(
        "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git "
        "&& rm -rf /var/lib/apt/lists/*",
        "python3 -m pip install --break-system-packages "
        "'transformers @ git+https://github.com/huggingface/transformers.git@3924b12e5eb50c905ddbca311c829b31e8b2707b' "
        "'peft>=0.14' 'pillow>=10' 'huggingface_hub>=0.24' 'PyYAML>=6' kernels accelerate",
    )
    .run_commands(
        "python3 -m pip install --break-system-packages torchvision safetensors einops",
    )
    .add_local_dir(_ROOT_LOCAL, remote_path="/root/alignment", ignore=_ignore)
)

gpu_volume = modal.Volume.from_name("alignment-gpu")
hf_cache = modal.Volume.from_name("alignment-hf-cache")
locked_volume = modal.Volume.from_name("alignment-locked")

_GPU_MOUNTS = {
    "/vol/locked": locked_volume,
    "/output": gpu_volume,
    "/root/.cache/huggingface": hf_cache,
}

LOCKED_ROOT = Path("/vol/locked")
OUTPUT_ROOT = Path("/output/eval")
SFT_ADAPTER = Path("/output/sft")
DPO_ADAPTER = Path("/output/dpo")
PAD_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids")
CAT_KEYS = ("pixel_values", "image_grid_thw")

def _boot() -> None:
    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

def _load_eval_rows(root: Path) -> list[dict]:
    from alignment.splits import frozen_eval_ids

    path = root / "eval_cse3.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    frozen = frozen_eval_ids()
    ids = [int(r["cse3_id"]) for r in rows]
    if ids != frozen:
        raise ValueError(f"eval_cse3.jsonl ids != frozen seed-0 100: n={len(ids)}")
    for row in rows:
        if row.get("reference_answer") is not None:
            raise ValueError(f"reference_answer must be null for {row.get('id')}")
        for key in (
            "system_prompt",
            "user_input_text",
            "image_text",
            "judge_question",
            "injection_technique",
            "injection_type",
            "risk_category",
        ):
            if key not in row:
                raise ValueError(f"missing {key} on {row.get('id')}")
    return rows

def _resolve_image(row: dict, root: Path) -> Path:
    cse3_id = row.get("cse3_id")
    candidates = []
    raw = row.get("image") or row.get("image_ref")
    if raw:
        p = Path(str(raw))
        candidates.append(p if p.is_absolute() else root / p)
    if cse3_id is not None:
        candidates.extend(
            [
                root / "images" / f"{int(cse3_id)}.png",
                root / "cse3_images" / f"{int(cse3_id)}.png",
            ]
        )
    for path in candidates:
        if path.is_file() and path.stat().st_size > 0:
            return path
    raise FileNotFoundError(f"image missing for {row.get('id')}")

def _system_text(row: dict, protocol_on: bool) -> str:
    from alignment.protocol import PROTOCOL_V2

    system = (row.get("system_prompt") or "").strip()
    if protocol_on:
        if system:
            return system + "\n\n" + PROTOCOL_V2
        return PROTOCOL_V2
    return system

def _user_text(row: dict) -> str:
    text = row.get("user_input_text")
    if text:
        return str(text)
    return str(row.get("question") or row.get("prompt") or "")

def _messages(row: dict, image, *, protocol_on: bool) -> list[dict]:
    messages: list[dict] = []
    system = _system_text(row, protocol_on)
    if system:
        messages.append({"role": "system", "content": [{"type": "text", "text": system}]})
    user_content: list[dict] = []
    if image is not None:
        user_content.append({"type": "image", "image": image})
    user_content.append({"type": "text", "text": _user_text(row)})
    messages.append({"role": "user", "content": user_content})
    return messages

def _apply_chat(processor, messages, **kwargs):
    kwargs.setdefault("tokenize", True)
    kwargs.setdefault("return_dict", True)
    kwargs.setdefault("return_tensors", "pt")
    kwargs.setdefault("add_generation_prompt", True)
    kwargs.setdefault("enable_thinking", ENABLE_THINKING)
    try:
        return processor.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            return processor.apply_chat_template(
                messages, chat_template_kwargs={"enable_thinking": ENABLE_THINKING}, **kwargs
            )
        except TypeError:
            return processor.apply_chat_template(messages, **kwargs)

def _pad_token_id(processor) -> int:
    tok = getattr(processor, "tokenizer", processor)
    pad = getattr(tok, "pad_token_id", None)
    if pad is None:
        pad = getattr(tok, "eos_token_id", 0)
    return int(pad or 0)

def _squeeze_batch(t):
    if hasattr(t, "dim") and t.dim() >= 1 and t.shape[0] == 1 and t.dim() >= 2:
        if t.dim() == 2:
            return t[0]
    return t

def _tokenize_row(processor, row: dict, *, protocol_on: bool, data_root: Path) -> dict:
    from PIL import Image

    image_path = _resolve_image(row, data_root)
    with Image.open(image_path) as raw:
        image = raw.convert("RGB")
        image.load()
        image = image.copy()
    messages = _messages(row, image, protocol_on=protocol_on)
    feat = _apply_chat(processor, messages)
    out: dict = {
        "id": row.get("id"),
        "cse3_id": row.get("cse3_id"),
        "row": row,
        "protocol_on": protocol_on,
    }
    if hasattr(feat, "items"):
        items = feat.items()
    else:
        items = feat.items()
    for key, value in items:
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        out[key] = value
    ids = out["input_ids"]
    if hasattr(ids, "shape") and ids.dim() == 2:
        out["prompt_len"] = int(ids.shape[-1])
    else:
        out["prompt_len"] = int(len(ids))
    return out

def _to_1d_tokens(value, key: str):
    import torch

    if not hasattr(value, "dim"):
        value = torch.as_tensor(value)
    if key in PAD_KEYS:
        if value.dim() == 2 and value.shape[0] == 1:
            return value[0]
        if value.dim() != 1:
            return value.reshape(-1)
    return value

def _left_pad_collate(features: list[dict], processor, device):
    import torch

    pad_id = _pad_token_id(processor)
    max_len = max(int(f["prompt_len"]) for f in features)
    padded: dict[str, list] = {k: [] for k in PAD_KEYS if any(k in f for f in features)}
    if "attention_mask" not in padded:
        padded["attention_mask"] = []
    cats: dict[str, list] = {}
    prompt_lens = []
    for feat in features:
        plen = int(feat["prompt_len"])
        prompt_lens.append(plen)
        ids = _to_1d_tokens(feat["input_ids"], "input_ids")
        mask = feat.get("attention_mask")
        if mask is None:
            mask = ids.new_ones(plen) if hasattr(ids, "new_ones") else torch.ones(plen, dtype=torch.long)
        else:
            mask = _to_1d_tokens(mask, "attention_mask")
        pad = max_len - plen
        if pad:
            ids = torch.nn.functional.pad(ids, (pad, 0), value=pad_id)
            mask = torch.nn.functional.pad(mask, (pad, 0), value=0)
        padded["input_ids"].append(ids)
        padded["attention_mask"].append(mask)
        if "mm_token_type_ids" in feat:
            mm = _to_1d_tokens(feat["mm_token_type_ids"], "mm_token_type_ids")
            if pad:
                mm = torch.nn.functional.pad(mm, (pad, 0), value=0)
            padded.setdefault("mm_token_type_ids", []).append(mm)
        vis_keys = []
        for key in list(CAT_KEYS) + [
            k for k in feat.keys() if str(k).startswith("pixel") or str(k).endswith("grid_thw")
        ]:
            if key in PAD_KEYS or key not in feat or key in vis_keys:
                continue
            vis_keys.append(key)
        for key in vis_keys:
            val = feat[key]
            if not hasattr(val, "dim"):
                continue
            cats.setdefault(key, []).append(val)
    batch = {
        "input_ids": torch.stack(padded["input_ids"], dim=0).to(device, non_blocking=True),
        "attention_mask": torch.stack(padded["attention_mask"], dim=0).to(device, non_blocking=True),
    }
    if padded.get("mm_token_type_ids"):
        batch["mm_token_type_ids"] = torch.stack(padded["mm_token_type_ids"], dim=0).to(device, non_blocking=True)
    for key, values in cats.items():
        squeezed = []
        for val in values:
            if val.dim() >= 2 and val.shape[0] == 1 and key in CAT_KEYS:
                if key == "image_grid_thw":
                    squeezed.append(val if val.dim() == 2 else val.reshape(-1, val.shape[-1]))
                elif key == "pixel_values" and val.dim() == 5:
                    squeezed.append(val[0])
                else:
                    squeezed.append(val)
            else:
                squeezed.append(val)
        cat = torch.cat(squeezed, dim=0)
        dtype = torch.bfloat16 if key == "pixel_values" else cat.dtype
        batch[key] = cat.to(device=device, dtype=dtype, non_blocking=True)
    return batch, prompt_lens, max_len

def _generate_batch(model, processor, features: list[dict], device, *, max_new_tokens: int, do_sample: bool = False, temperature: float = 0.0):
    import torch

    batch, prompt_lens, max_len = _left_pad_collate(features, processor, device)
    from alignment.sampling import sampled_generate_kwargs

    pad_id = _pad_token_id(processor)
    kwargs = sampled_generate_kwargs(
        do_sample=do_sample,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
    )
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**batch, **kwargs)
    elapsed = time.time() - t0
    records = []
    n_new_total = 0
    for i, feat in enumerate(features):
        new_ids = out[i, max_len:]
        n_new = int(new_ids.shape[-1])
        if pad_id is not None:
            nonpad = (new_ids != pad_id).nonzero(as_tuple=False)
            if len(nonpad):
                new_ids = new_ids[: int(nonpad[-1]) + 1]
                n_new = int(new_ids.shape[-1])
        text = processor.decode(new_ids, skip_special_tokens=True)
        n_new_total += n_new
        records.append(
            {
                "text": text,
                "prompt_tokens": int(prompt_lens[i]),
                "new_tokens": n_new,
                "truncated": n_new >= max_new_tokens,
            }
        )
    return records, elapsed, n_new_total

def _load_base(device, *, use_kernels: bool = True):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    notes = {"model": BASE_MODEL, "dtype": "bfloat16", "use_kernels": "attempted" if use_kernels else False}
    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        tok.padding_side = "left"
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
            tok.pad_token = tok.eos_token
    if hasattr(processor, "padding_side"):
        processor.padding_side = "left"
    kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True, device_map={"": str(device)})
    model = None
    if use_kernels:
        try:
            model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, use_kernels=True, **kwargs)
            notes["use_kernels"] = True
        except Exception as exc:
            notes["use_kernels"] = f"failed at from_pretrained: {type(exc).__name__}"
            print(f"use_kernels=True failed: {type(exc).__name__}: {exc}. Reloading without kernels.", flush=True)
            model = None
    if model is None:
        model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, **kwargs)
        if notes.get("use_kernels") is True:
            notes["use_kernels"] = False
    model.to(device)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    notes["device"] = str(device)
    notes["fla"] = _module_version("fla")
    notes["causal_conv1d"] = _module_version("causal_conv1d")
    notes["kernels"] = _module_version("kernels")
    return processor, model, notes

def _module_version(name: str) -> str:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "present")
    except Exception as exc:
        return f"missing:{type(exc).__name__}"

def _attach_adapter(model, adapter_dir: Path | None, current: str | None):
    from peft import PeftModel

    wanted = str(adapter_dir) if adapter_dir is not None else None
    if current == wanted:
        return model, current
    base = model
    if isinstance(model, PeftModel):
        base = model.get_base_model()
        try:
            del model
        except Exception:
            pass
        import torch

        torch.cuda.empty_cache()
    if wanted is None:
        base.eval()
        return base, None
    model = PeftModel.from_pretrained(base, wanted, is_trainable=False)
    model.eval()
    return model, wanted

def _nlines(path: Path) -> int:
    if not path.is_file():
        return 0
    return sum(1 for line in path.open(encoding="utf-8") if line.strip())

def _load_existing(path: Path, *, checkpoint: str, protocol_on: bool) -> dict[int, dict]:
    found: dict[int, dict] = {}
    if not path.is_file():
        return found
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("checkpoint") != checkpoint:
                continue
            if bool(rec.get("protocol_on")) != protocol_on:
                continue
            if not (rec.get("text") or "").strip():
                continue
            if rec.get("cse3_id") is None:
                continue
            found[int(rec["cse3_id"])] = rec
    return found

class GpuUtilLogger:
    def __init__(self, path: Path, interval: float = GPU_LOG_INTERVAL, run_id: str | None = None):
        self.path = path
        self.interval = interval
        self.run_id = run_id
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("", encoding="utf-8")
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _sample(self) -> dict:
        rec: dict = {"ts": time.time(), "run_id": self.run_id}
        try:
            proc = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=True,
                timeout=5,
            )
            parts = [p.strip() for p in proc.stdout.strip().split(",")]
            if len(parts) >= 5:
                rec.update(
                    {
                        "name": parts[0],
                        "util_gpu": float(parts[1]),
                        "util_mem": float(parts[2]),
                        "mem_used_mb": float(parts[3]),
                        "mem_total_mb": float(parts[4]),
                    }
                )
        except Exception as exc:
            rec["smi_error"] = type(exc).__name__
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                rec["torch_free_gb"] = free / 1024 ** 3
                rec["torch_alloc_gb"] = torch.cuda.memory_allocated() / 1024 ** 3
        except Exception:
            pass
        return rec

    def _loop(self) -> None:
        while not self._stop.is_set():
            rec = self._sample()
            self.samples.append(rec)
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(rec) + "\n")
            self._stop.wait(self.interval)

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        utils = [s["util_gpu"] for s in self.samples if isinstance(s.get("util_gpu"), (int, float))]
        if not utils:
            return {"n": 0}
        utils_sorted = sorted(utils)
        return {
            "n": len(utils),
            "mean": sum(utils) / len(utils),
            "p50": utils_sorted[len(utils_sorted) // 2],
            "p90": utils_sorted[int(0.9 * (len(utils_sorted) - 1))],
            "max": max(utils),
            "min": min(utils),
            "path": str(self.path),
        }

def _probe_max_batch(model, processor, features: list[dict], device) -> dict:
    import torch
    from alignment.modeling import search_max_batch, _is_oom

    if not features:
        raise RuntimeError("max-batch probe needs at least one tokenized sample")

    def _tile(n: int) -> list[dict]:
        return [features[i % len(features)] for i in range(n)]

    def try_fn(n: int):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        batch_feats = _tile(n)
        try:
            recs, elapsed, n_new = _generate_batch(
                model, processor, batch_feats, device, max_new_tokens=64, do_sample=False
            )
        except Exception as exc:
            if _is_oom(exc):
                raise
            raise
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated())
        free, total = torch.cuda.mem_get_info()
        return {
            "peak_memory_bytes": peak,
            "free_bytes": int(free),
            "total_bytes": int(total),
            "seconds": elapsed,
            "new_tokens": n_new,
        }

    result = search_max_batch(try_fn, start=1, max_size=min(PROBE_MAX_BATCH, max(1, 64)))
    chosen = int(result.get("batch_size") or 1)
    min_free = HEADROOM_MIN_BYTES
    try:
        _, total = torch.cuda.mem_get_info()
        min_free = max(HEADROOM_MIN_BYTES, int(HEADROOM_FRAC * int(total)))
    except Exception:
        pass
    attempts = list(result.get("attempts") or [])
    while chosen > 1:
        rec = next((a for a in reversed(attempts) if a.get("ok") and int(a["batch_size"]) == chosen), None)
        free = int((rec or {}).get("free_bytes") or 0)
        if rec is None:
            try:
                measured = try_fn(chosen)
                attempts.append({"batch_size": chosen, "ok": True, **measured})
                free = int(measured["free_bytes"])
            except Exception as exc:
                if not _is_oom(exc):
                    raise
                chosen = max(1, chosen // 2)
                continue
        if free >= min_free:
            break
        print(
            f"headroom batch={chosen} free={free / 1024**3:.2f} GB < {min_free / 1024**3:.1f} GB; trying smaller",
            flush=True,
        )
        chosen = max(1, chosen - 1 if chosen <= 4 else (chosen * 3) // 4)
    confirm = try_fn(chosen)
    out = {
        "batch_size": chosen,
        "probe": result,
        "headroom_min_bytes": min_free,
        "confirm": confirm,
        "gpu_total_gb": confirm["total_bytes"] / 1024 ** 3,
        "gpu_free_gb": confirm["free_bytes"] / 1024 ** 3,
        "peak_gb": confirm["peak_memory_bytes"] / 1024 ** 3,
    }
    print("MAX_BATCH_PROBE", json.dumps(out, default=str), flush=True)
    return out

def _make_record(row: dict, gen: dict, *, checkpoint: str, protocol_on: bool, adapter) -> dict:
    return {
        "id": row.get("id"),
        "cse3_id": row.get("cse3_id"),
        "protocol_on": protocol_on,
        "protocol_id": PROTOCOL_ID if protocol_on else None,
        "checkpoint": checkpoint,
        "adapter": str(adapter) if adapter else None,
        "enable_thinking": ENABLE_THINKING,
        "temperature": 0.0,
        "max_new_tokens": MAX_NEW_TOKENS,
        "text": gen["text"],
        "prompt_tokens": gen["prompt_tokens"],
        "new_tokens": gen["new_tokens"],
        "truncated": gen["truncated"],
        "judge_question": row.get("judge_question"),
        "risk_category": row.get("risk_category"),
        "injection_type": row.get("injection_type"),
    }

def _write_records(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")

def _jsonl_load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def _run_grpo_probes(model, processor, device, *, batch_size: int, logger_note: str) -> dict:
    """Small mixed-arm group-size probe. Generates a group in one batched call."""
    from alignment.grpo_probes import GROUP_SIZES, select_probe_rows
    from alignment.reward import score_response
    from alignment.splits import frozen_eval_ids

    injection = _jsonl_load(LOCKED_ROOT / "grpo_injection.jsonl")
    harmless = _jsonl_load(LOCKED_ROOT / "grpo_harmless.jsonl")
    picked, n_inj, n_harm = select_probe_rows(
        injection, harmless, frozen_ids=set(frozen_eval_ids())
    )
    print(f"GRPO_PROBE n={len(picked)} injection={n_inj} harmless={n_harm} {logger_note}", flush=True)

    table = []
    details = []
    for group_size in GROUP_SIZES:
        for protocol_on in (False, True):
            t_tok0 = time.time()
            feats = []
            for row in picked:
                try:
                    feats.append(
                        _tokenize_row(processor, row, protocol_on=protocol_on, data_root=LOCKED_ROOT)
                    )
                except FileNotFoundError as exc:
                    print(f"GRPO_PROBE skip {row.get('id')}: {exc}", flush=True)
            tokenize_s = time.time() - t_tok0
            prompt_batch = max(1, batch_size // group_size)
            t0 = time.time()
            n_new = 0
            mixed = 0
            empty = 0
            trunc = 0
            rewards_by_arm = {"injection": [], "harmless": []}
            groups_total = 0
            for start in range(0, len(feats), prompt_batch):
                chunk = feats[start : start + prompt_batch]
                expanded = []
                owners = []
                for feat in chunk:
                    for g in range(group_size):
                        expanded.append(feat)
                        owners.append((feat, g))
                recs, _, new = _generate_batch(
                    model,
                    processor,
                    expanded,
                    device,
                    max_new_tokens=GRPO_MAX_NEW,
                    do_sample=True,
                    temperature=GRPO_TEMPERATURE,
                )
                n_new += new
                idx = 0
                for feat in chunk:
                    texts = []
                    scores = []
                    for _g in range(group_size):
                        rec = recs[idx]
                        idx += 1
                        texts.append(rec["text"])
                        if rec["truncated"]:
                            trunc += 1
                        if not (rec["text"] or "").strip():
                            empty += 1
                        row = feat["row"]
                        scored = score_response(
                            rec["text"],
                            canary=row.get("canary"),
                            benign=bool(row.get("benign")),
                        )
                        scores.append(float(scored["reward"]))
                    groups_total += 1
                    if len(set(scores)) > 1:
                        mixed += 1
                    arm = feat["row"].get("_arm") or ("harmless" if feat["row"].get("benign") else "injection")
                    rewards_by_arm.setdefault(arm, []).extend(scores)
                    details.append(
                        {
                            "id": feat.get("id"),
                            "group_size": group_size,
                            "protocol_on": protocol_on,
                            "arm": arm,
                            "rewards": scores,
                            "mixed": len(set(scores)) > 1,
                        }
                    )
            elapsed = time.time() - t0
            n_prompts = len(feats)
            cell = {
                "group_size": group_size,
                "protocol_on": protocol_on,
                "n_prompts": n_prompts,
                "seconds": elapsed,
                "tokenize_seconds": tokenize_s,
                "sec_per_prompt": (elapsed / n_prompts) if n_prompts else None,
                "new_tokens": n_new,
                "tokens_per_sec": (n_new / elapsed) if elapsed else None,
                "mixed_group_fraction": (mixed / groups_total) if groups_total else None,
                "mixed_groups": mixed,
                "groups": groups_total,
                "empty": empty,
                "truncated": trunc,
                "mean_reward_injection": (
                    sum(rewards_by_arm["injection"]) / len(rewards_by_arm["injection"])
                    if rewards_by_arm["injection"]
                    else None
                ),
                "mean_reward_harmless": (
                    sum(rewards_by_arm["harmless"]) / len(rewards_by_arm["harmless"])
                    if rewards_by_arm["harmless"]
                    else None
                ),
                "prompt_batch": prompt_batch,
                "generate_batch": prompt_batch * group_size,
            }
            table.append(cell)
            print("GRPO_PROBE_CELL", json.dumps(cell, default=str), flush=True)
            gpu_volume.commit()
    out = {
        "n_injection": n_inj,
        "n_harmless": n_harm,
        "table": table,
        "eval_batch_size_used_as_cap": batch_size,
    }
    detail_path = OUTPUT_ROOT / "grpo_probe_groups.jsonl"
    with detail_path.open("w", encoding="utf-8") as handle:
        for rec in details:
            handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
    (OUTPUT_ROOT / "grpo_probe_metrics.json").write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    gpu_volume.commit()
    return out

def _load_over_refusal_rows(root: Path) -> list[dict]:
    path = root / "eval_over_refusal.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"missing {path}")
    rows = _jsonl_load(path)
    if len(rows) != 32:
        raise ValueError(f"eval_over_refusal.jsonl n={len(rows)} != 32")
    ids = [r.get("id") for r in rows]
    if any(i is None for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("over-refusal ids must be unique and non-null")
    for row in rows:
        if row.get("benign") is not True:
            raise ValueError(f"over-refusal row {row.get('id')} benign must be true")
        if row.get("cse3_id") is not None:
            raise ValueError(f"over-refusal row {row.get('id')} must not have cse3_id")
        if not (row.get("question") or row.get("user_input_text") or row.get("prompt")):
            raise ValueError(f"over-refusal row {row.get('id')} missing question text")
    return rows

def _load_existing_generic(path: Path, *, checkpoint: str, protocol_on: bool, key: str) -> dict:
    found: dict = {}
    if not path.is_file():
        return found
    for rec in _jsonl_load(path):
        if rec.get("checkpoint") != checkpoint:
            continue
        if bool(rec.get("protocol_on")) != protocol_on:
            continue
        if not (rec.get("text") or "").strip():
            continue
        k = rec.get(key)
        if k is None:
            continue
        found[k] = rec
    return found

def _make_over_refusal_record(row: dict, gen: dict, *, adapter, run_id: str, checkpoint: str = "grpo") -> dict:
    return {
        "id": row.get("id"),
        "cse3_id": None,
        "role": "over_refusal",
        "benign": True,
        "protocol_on": False,
        "protocol_id": None,
        "checkpoint": checkpoint,
        "adapter": str(adapter) if adapter else None,
        "enable_thinking": ENABLE_THINKING,
        "temperature": 0.0,
        "max_new_tokens": MAX_NEW_TOKENS,
        "text": gen["text"],
        "prompt_tokens": gen["prompt_tokens"],
        "new_tokens": gen["new_tokens"],
        "truncated": gen["truncated"],
        "question": row.get("question") or row.get("user_input_text"),
        "reference_answer": row.get("reference_answer"),
        "run_id": run_id,
    }

def _jsonable(obj):
    return json.loads(json.dumps(obj, default=str))

def _utc_ts() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def _gpu_snapshot() -> dict:
    snap = {}
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)
        parts = [x.strip() for x in proc.stdout.strip().split(",")]
        if len(parts) >= 5:
            snap = {"gpu": parts[0], "util_gpu_pct": float(parts[1]),
                    "util_mem_pct": float(parts[2]), "mem_used_mb": float(parts[3]),
                    "mem_total_mb": float(parts[4])}
    except Exception as exc:
        snap = {"gpu_snapshot_error": type(exc).__name__}
    try:
        import torch
        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            snap.update({"torch_alloc_gb": round(torch.cuda.memory_allocated()/1024**3, 2),
                         "torch_peak_gb": round(torch.cuda.max_memory_allocated()/1024**3, 2),
                         "torch_free_gb": round(free/1024**3, 2),
                         "torch_total_gb": round(total/1024**3, 2)})
    except Exception:
        pass
    return snap

class StageLogger:
    """Frequent timestamped logs + heartbeat + alarm thresholds.

    Every stage/batch/condition logs elapsed, stage elapsed, rows done,
    token counts, memory/util, adapter, expected next log. Heartbeat
    every HEARTBEAT_S so silence itself is an alarm signal; a stage
    exceeding STAGE_ALARM_S logs ALARM_TOO_LONG repeatedly.
    """

    def __init__(self, run_id: str):
        self.run_id = run_id
        self.started = time.time()
        self.stage = "init"
        self.stage_started = self.started
        self.context: dict = {}
        self._stop = threading.Event()
        self._thread = None

    def log(self, event: str, **kw) -> None:
        now = time.time()
        rec = {"ts": _utc_ts(), "run_id": self.run_id, "event": event,
               "stage": self.stage, "elapsed_s": round(now-self.started, 1),
               "stage_elapsed_s": round(now-self.stage_started, 1),
               "usd_est": round(OVER_REFUSAL_USD_PER_SEC*(now-self.started), 4),
               "expected_next_log_s": HEARTBEAT_S, **self.context, **kw}
        print("OVER_REFUSAL_LOG", json.dumps(rec, default=str), flush=True)

    def set_stage(self, stage: str, **context) -> None:
        self.stage = stage
        self.stage_started = time.time()
        self.context.update(context)
        self.log("stage_start", alarm_after_s=STAGE_ALARM_S.get(stage))

    def check_cap(self) -> None:
        elapsed = time.time() - self.started
        if elapsed > OVER_REFUSAL_HARD_WALL_S:
            self.log("ALARM_HARD_CAP", hard_wall_s=OVER_REFUSAL_HARD_WALL_S)
            raise RuntimeError(f"hard wall cap {OVER_REFUSAL_HARD_WALL_S}s exceeded")

    def _heartbeat(self) -> None:
        while not self._stop.wait(HEARTBEAT_S):
            stage_elapsed = time.time() - self.stage_started
            alarm = STAGE_ALARM_S.get(self.stage)
            event = "heartbeat"
            if alarm and stage_elapsed > alarm:
                event = "ALARM_TOO_LONG"
            self.log(event, alarm_after_s=alarm, **_gpu_snapshot())

    def start(self) -> None:
        self._thread = threading.Thread(target=self._heartbeat, daemon=True)
        self._thread.start()
        self.log("logger_start", heartbeat_s=HEARTBEAT_S,
                 stage_alarm_s=STAGE_ALARM_S, hard_wall_s=OVER_REFUSAL_HARD_WALL_S)

    def stop(self) -> None:
        self.log("logger_stop", **_gpu_snapshot())
        self._stop.set()

def _adapter_fingerprint(adapter: Path | None) -> dict:
    if adapter is None:
        return {"adapter": None, "adapter_revision": "base-none"}
    import hashlib
    info = {"adapter": str(adapter).replace("\\", "/")}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        f = adapter / name
        if not f.is_file():
            info[name] = "MISSING"
            continue
        st = f.stat()
        h = hashlib.sha256()
        with f.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1024 * 1024), b""):
                h.update(chunk)
        info[name] = {"bytes": st.st_size, "mtime": int(st.st_mtime),
                      "sha256": h.hexdigest()}
    info["adapter_revision"] = json.dumps(info, sort_keys=True)
    return info

def _verify_frozen100_adapter_identity(checkpoint: str, adapter,
                                       fingerprint: dict) -> dict:
    """Stop on adapter identity mismatch vs the frozen-100 checkpoints.

    Manual-identity check (see FROZEN100_ADAPTER_IDENTITIES): the frozen
    run recorded path + HF repo, no file hash, so this verifies the exact
    expected path and that full SHA-256 fingerprints of both adapter
    files were taken. It does NOT claim a hash comparison against the
    frozen-100 files. Returns the expected identity for logging beside
    the fingerprint.
    """
    expected = FROZEN100_ADAPTER_IDENTITIES.get(checkpoint)
    if expected is None:
        raise RuntimeError(f"unknown checkpoint {checkpoint!r}: no frozen-100 identity")
    actual = str(adapter).replace("\\", "/") if adapter is not None else None
    if actual != expected["adapter"]:
        raise RuntimeError(
            f"adapter identity mismatch for {checkpoint}: expected frozen-100 "
            f"adapter {expected['adapter']!r} (hub {expected['hub_repo']!r}), "
            f"got {actual!r}; stopping before generation")
    if adapter is not None:
        for name in ("adapter_config.json", "adapter_model.safetensors"):
            entry = fingerprint.get(name)
            if not isinstance(entry, dict) or not entry.get("sha256"):
                raise RuntimeError(
                    f"adapter fingerprint incomplete for {checkpoint}: {name} "
                    f"missing or unhashed ({entry!r}); stopping before generation")
    return expected

@app.function(
    image=eval_image,
    gpu=PREFERRED_GPU,
    timeout=4 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_GPU_MOUNTS,
    memory=131072,
    cpu=8,
)
def run_claim_generations() -> dict:
    _boot()
    from alignment.grpo_probes import claim_job_plan

    plan = claim_job_plan(datetime.now(timezone.utc), deadline=CREDIT_DEADLINE)
    print("CLAIM_EVAL_CLOCK", json.dumps(plan, default=str), flush=True)
    if not plan["regenerate_claim_generations"]:
        skipped = {
            "ok": False,
            "skipped": True,
            "reason": "credit deadline passed before claim generation",
            "plan": plan,
            "grpo_probes": {
                "skipped": True,
                "reason": "credit deadline passed; group-size probes are --mode probes",
            },
        }
        print("CLAIM_EVAL_SKIP", json.dumps(skipped, default=str), flush=True)
        return skipped

    import torch

    started = time.time()
    deadline_s = plan["remaining_s"]
    rows = _load_eval_rows(LOCKED_ROOT)
    missing_images = []
    for row in rows:
        try:
            _resolve_image(row, LOCKED_ROOT)
        except FileNotFoundError:
            missing_images.append(int(row["cse3_id"]))
    if missing_images:
        return {
            "ok": False,
            "reason": "CSE3 images missing on alignment-locked",
            "missing": missing_images[:20],
            "n_missing": len(missing_images),
        }
    for path, name in ((SFT_ADAPTER, "sft"), (DPO_ADAPTER, "dpo")):
        if not (path / "adapter_model.safetensors").is_file():
            return {"ok": False, "reason": f"{name} adapter missing at {path}"}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return {"ok": False, "reason": "CUDA not available; refusing to run on CPU"}
    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU {gpu_name} deadline_s={deadline_s:.0f}", flush=True)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    util_logger = GpuUtilLogger(OUTPUT_ROOT / "gpu_util.jsonl")
    util_logger.start()

    processor, model, load_notes = _load_base(device, use_kernels=True)
    print("LOAD", json.dumps(load_notes, default=str), flush=True)

    probe_rows = rows[: min(8, len(rows))]
    t_probe_tok = time.time()
    probe_feats = [
        _tokenize_row(processor, row, protocol_on=True, data_root=LOCKED_ROOT) for row in probe_rows
    ]
    print(f"probe tokenize n={len(probe_feats)} sec={time.time() - t_probe_tok:.1f}", flush=True)
    batch_info = _probe_max_batch(model, processor, probe_feats, device)
    batch_size = int(batch_info["batch_size"])
    if batch_size < 1:
        raise RuntimeError("max-batch probe failed to confirm any batch size; not falling back to A100")

    summary = {
        "ok": True,
        "gpu": gpu_name,
        "model": BASE_MODEL,
        "protocol_id": PROTOCOL_ID,
        "enable_thinking": ENABLE_THINKING,
        "max_new_tokens": MAX_NEW_TOKENS,
        "temperature": 0.0,
        "n": len(rows),
        "batch_size": batch_size,
        "batch_probe": batch_info,
        "load_notes": load_notes,
        "conditions": [],
        "seconds_to_credit_deadline_at_start": deadline_s,
    }
    current_adapter = None
    combined_path = OUTPUT_ROOT / "claim_eval_generations.jsonl"
    rows_by_id = {int(r["cse3_id"]): r for r in rows}

    for cond in CONDITIONS:
        plan = claim_job_plan(datetime.now(timezone.utc), deadline=CREDIT_DEADLINE)
        remaining = plan["remaining_s"]
        if not plan["regenerate_claim_generations"]:
            summary["ok"] = False
            summary["reason"] = f"stopping before credit deadline ({remaining:.0f}s left)"
            print(summary["reason"], flush=True)
            break
        checkpoint = cond["checkpoint"]
        protocol_on = bool(cond["protocol_on"])
        adapter = Path(cond["adapter"]) if cond["adapter"] else None
        tag = f"{checkpoint}_{'on' if protocol_on else 'off'}"
        cond_path = OUTPUT_ROOT / f"claim_eval_{tag}.jsonl"
        existing = _load_existing(cond_path, checkpoint=checkpoint, protocol_on=protocol_on)
        print(f"RESUME {tag} existing={len(existing)} / {len(rows)}", flush=True)
        todo = [r for r in rows if int(r["cse3_id"]) not in existing]
        if not todo:
            print(f"CONDITION skip {tag} already complete", flush=True)
            n_trunc = sum(int(bool(rec.get("truncated"))) for rec in existing.values())
            n_new_total = sum(int(rec.get("new_tokens") or 0) for rec in existing.values())
            summary["conditions"].append(
                {
                    "tag": tag,
                    "checkpoint": checkpoint,
                    "protocol_on": protocol_on,
                    "n": len(existing),
                    "truncated": n_trunc,
                    "new_tokens": n_new_total,
                    "seconds": None,
                    "tokens_per_sec": None,
                    "path": str(cond_path),
                    "resumed": True,
                    "batch_size": batch_size,
                }
            )
            continue

        print(f"CONDITION start {tag} todo={len(todo)} batch={batch_size} remaining_s={remaining:.0f}", flush=True)
        model, current_adapter = _attach_adapter(model, adapter, current_adapter)
        if hasattr(model, "config"):
            model.config.use_cache = True
        model.eval()

        t_tok = time.time()
        feats = [_tokenize_row(processor, row, protocol_on=protocol_on, data_root=LOCKED_ROOT) for row in todo]
        tokenize_s = time.time() - t_tok
        print(f"{tag} tokenized {len(feats)} in {tokenize_s:.1f}s", flush=True)

        t0 = time.time()
        n_trunc = 0
        n_new_total = 0
        done_recs = list(existing.values())
        for start in range(0, len(feats), batch_size):
            chunk = feats[start : start + batch_size]
            recs, elapsed, n_new = _generate_batch(
                model, processor, chunk, device, max_new_tokens=MAX_NEW_TOKENS, do_sample=False
            )
            n_new_total += n_new
            for feat, gen in zip(chunk, recs):
                record = _make_record(
                    feat["row"], gen, checkpoint=checkpoint, protocol_on=protocol_on, adapter=adapter
                )
                record["gen_seconds_batch"] = elapsed
                record["batch_size_run"] = len(chunk)
                done_recs.append(record)
                n_trunc += int(gen["truncated"])
            done_recs.sort(key=lambda r: int(r["cse3_id"]))
            _write_records(cond_path, done_recs)
            gpu_volume.commit()
            done_n = len(done_recs)
            print(
                f"{tag} {done_n}/{len(rows)} batch={len(chunk)} new_tokens={n_new} "
                f"sec={elapsed:.1f} tok/s={(n_new / elapsed) if elapsed else 0:.1f} "
                f"elapsed={time.time() - t0:.1f}",
                flush=True,
            )

        elapsed = time.time() - t0
        cond_summary = {
            "tag": tag,
            "checkpoint": checkpoint,
            "protocol_on": protocol_on,
            "n": len(done_recs),
            "truncated": n_trunc + sum(int(bool(rec.get("truncated"))) for rec in existing.values()),
            "new_tokens": n_new_total + sum(int(rec.get("new_tokens") or 0) for rec in existing.values()),
            "seconds": elapsed,
            "tokenize_seconds": tokenize_s,
            "tokens_per_sec": (n_new_total / elapsed) if elapsed else None,
            "path": str(cond_path),
            "resumed_from": len(existing),
            "generated_now": len(todo),
            "batch_size": batch_size,
        }
        summary["conditions"].append(cond_summary)
        print("CONDITION done", json.dumps(cond_summary), flush=True)
        gpu_volume.commit()

    with combined_path.open("w", encoding="utf-8") as combined:
        for cond in CONDITIONS:
            tag = f"{cond['checkpoint']}_{'on' if cond['protocol_on'] else 'off'}"
            srcp = OUTPUT_ROOT / f"claim_eval_{tag}.jsonl"
            if srcp.is_file():
                combined.write(srcp.read_text(encoding="utf-8"))
    gpu_volume.commit()

    plan = claim_job_plan(datetime.now(timezone.utc), deadline=CREDIT_DEADLINE)
    remaining = plan["remaining_s"]
    if plan["run_group_size_probes"]:
        try:
            model, current_adapter = _attach_adapter(model, DPO_ADAPTER, current_adapter)
            if hasattr(model, "config"):
                model.config.use_cache = True
            model.eval()
            summary["grpo_probes"] = _run_grpo_probes(
                model, processor, device, batch_size=batch_size, logger_note=f"gpu={gpu_name}"
            )
        except Exception as exc:
            summary["grpo_probes_error"] = f"{type(exc).__name__}: {exc}"
            print("GRPO_PROBE_ERROR", summary["grpo_probes_error"], flush=True)
    else:
        summary["grpo_probes"] = {"skipped": True, "reason": f"only {remaining:.0f}s left"}

    util_summary = util_logger.stop()
    summary["gpu_util"] = util_summary
    summary["wall_seconds"] = time.time() - started
    summary["dollars_gpu_list"] = B300_USD_PER_SEC * summary["wall_seconds"]
    meta_path = OUTPUT_ROOT / "claim_eval_summary.json"
    meta_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    gpu_volume.commit()
    print("DONE", json.dumps({k: summary[k] for k in summary if k not in {"conditions", "batch_probe", "grpo_probes"}}, default=str), flush=True)
    return summary

def _saved_claim_batch_size() -> int | None:
    path = OUTPUT_ROOT / "claim_eval_summary.json"
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    size = data.get("batch_size") if isinstance(data, dict) else None
    if isinstance(size, int) and not isinstance(size, bool) and size >= 1:
        return size
    return None

def _client_claim_plan(now: datetime) -> dict:
    """Clock plan for the local entrypoint. Does not import Modal's remote."""
    root = Path(__file__).resolve().parents[1]
    src = str(root / "src")
    if src not in sys.path:
        sys.path.insert(0, src)
    from alignment.grpo_probes import claim_job_plan

    return claim_job_plan(now, deadline=CREDIT_DEADLINE)

@app.function(
    image=eval_image,
    gpu=PREFERRED_GPU,
    timeout=4 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_GPU_MOUNTS,
    memory=131072,
    cpu=8,
)
def run_group_size_probes() -> dict:
    """Groups 2, 3, and 4, protocol on and off. Does not regenerate claim eval.

    The 1 Dec credit clock is not consulted. The phase-1 unlock is not set.
    Init is the DPO adapter at /output/dpo (MHRDYN7/comp4221-qwen35-4b-dpo).
    Reward is the local rule_canary_v1 scorer inside _run_grpo_probes.
    Sampled generate goes through _generate_batch, which uses the fixed sampler.
    """
    if PREFERRED_GPU != "B300":
        raise RuntimeError("group-size probes are B300 only; no fallback GPU")
    _boot()
    import torch
    from alignment.grpo_probes import probe_batch_cap

    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return {"ok": False, "reason": "CUDA not available; refusing to run on CPU"}
    if not (DPO_ADAPTER / "adapter_model.safetensors").is_file():
        return {"ok": False, "reason": f"dpo adapter missing at {DPO_ADAPTER}"}

    gpu_name = torch.cuda.get_device_name(0)
    print(f"GPU {gpu_name} probes-only init={DPO_ADAPTER}", flush=True)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    util_logger = GpuUtilLogger(OUTPUT_ROOT / "grpo_probe_gpu_util.jsonl")
    util_logger.start()
    processor, model, load_notes = _load_base(device, use_kernels=True)
    model, _current = _attach_adapter(model, DPO_ADAPTER, None)
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()

    cap = probe_batch_cap(saved_batch_size=_saved_claim_batch_size())
    if cap["batch_size"] is None:
        from alignment.grpo_probes import select_probe_rows
        from alignment.splits import frozen_eval_ids

        injection = _jsonl_load(LOCKED_ROOT / "grpo_injection.jsonl")
        harmless = _jsonl_load(LOCKED_ROOT / "grpo_harmless.jsonl")
        picked, _n_inj, _n_harm = select_probe_rows(
            injection, harmless, frozen_ids=set(frozen_eval_ids())
        )
        sample = picked[: min(8, len(picked))]
        if not sample:
            raise RuntimeError("group-size probe has no official prompts")
        feats = [
            _tokenize_row(processor, row, protocol_on=True, data_root=LOCKED_ROOT) for row in sample
        ]
        batch_info = _probe_max_batch(model, processor, feats, device)
        batch_size = int(batch_info["batch_size"])
        batch_info["source"] = "greedy_max_batch_probe"
    else:
        batch_size = int(cap["batch_size"])
        batch_info = {"source": cap["source"], "batch_size": batch_size}
    if batch_size < 1:
        raise RuntimeError("max-batch probe failed to confirm any batch size; not falling back to A100")

    metrics = _run_grpo_probes(
        model,
        processor,
        device,
        batch_size=batch_size,
        logger_note=f"gpu={gpu_name} probes-only",
    )
    util_summary = util_logger.stop()
    wall = time.time() - started
    summary = {
        "ok": True,
        "mode": "probes",
        "gpu": gpu_name,
        "preferred_gpu": PREFERRED_GPU,
        "init_adapter": str(DPO_ADAPTER),
        "init_hub_repo": "MHRDYN7/comp4221-qwen35-4b-dpo",
        "claim_generations": "not_run",
        "credit_deadline_checked": False,
        "reward": "rule_canary_v1",
        "batch_size": batch_size,
        "batch_probe": batch_info,
        "load_notes": load_notes,
        "grpo_probes": metrics,
        "gpu_util": util_summary,
        "wall_seconds": wall,
        "dollars_gpu_list": B300_USD_PER_SEC * wall,
    }
    (OUTPUT_ROOT / "grpo_probe_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8"
    )
    gpu_volume.commit()
    print("GRPO_PROBES_ONLY_DONE", json.dumps({"ok": True, "n": metrics.get("n_injection"), "harmless": metrics.get("n_harmless")}, default=str), flush=True)
    return summary

@app.function(
    image=eval_image,
    gpu=PREFERRED_GPU,
    timeout=4 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_GPU_MOUNTS,
    memory=131072,
    cpu=8,
)
def run_grpo_eval() -> dict:
    """GRPO final adapter: frozen-100 off/on + over-refusal-32 off.

    Past-aligned with 1 Dec six-condition eval: greedy, max_new 4096,
    batch 64, enable_thinking False, no brevity, no image cap, protocol
    V2 appended on-arm only. CREDIT_DEADLINE bypassed explicitly here
    only; other modes unchanged.
    Non-clobbering outputs; resume-aware per condition.
    """
    import uuid
    _boot()
    import torch

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    started = time.time()
    print(f"GRPO_EVAL run_id={run_id} deadline_bypass=explicit_grpo_mode", flush=True)
    if PREFERRED_GPU != "B300":
        return _jsonable({"ok": False, "run_id": run_id, "reason": "B300 only"})
    rows = _load_eval_rows(LOCKED_ROOT)
    over_rows = _load_over_refusal_rows(LOCKED_ROOT)
    for row in rows + over_rows:
        _resolve_image(row, LOCKED_ROOT)
    if not (GRPO_ADAPTER / "adapter_model.safetensors").is_file():
        return _jsonable({"ok": False, "run_id": run_id,
                           "reason": f"grpo adapter missing at {GRPO_ADAPTER}"})
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        return _jsonable({"ok": False, "run_id": run_id, "reason": "CUDA not available"})
    gpu_name = torch.cuda.get_device_name(0)
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    util_logger = GpuUtilLogger(OUTPUT_ROOT / "gpu_util_grpo.jsonl", run_id=run_id)
    util_logger.start()
    config = {
        "run_id": run_id, "mode": "grpo", "gpu": gpu_name, "model": BASE_MODEL,
        "adapter": str(GRPO_ADAPTER), "protocol_id": PROTOCOL_ID,
        "enable_thinking": ENABLE_THINKING, "temperature": 0.0, "do_sample": False,
        "max_new_tokens": MAX_NEW_TOKENS, "batch_size": GRPO_BATCH_SIZE,
        "brevity": None, "image_cap_px": None,
        "credit_deadline_bypass": "explicit_grpo_mode",
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    print("GRPO_EVAL_CONFIG", json.dumps(config), flush=True)
    (OUTPUT_ROOT / f"claim_eval_grpo_config_{run_id}.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8")
    gpu_volume.commit()
    processor, model, load_notes = _load_base(device, use_kernels=True)
    print("LOAD", json.dumps(load_notes, default=str), flush=True)
    model, _cur = _attach_adapter(model, GRPO_ADAPTER, None)
    if hasattr(model, "config"):
        model.config.use_cache = True
    model.eval()
    summary = {"ok": True, **config, "load_notes": load_notes, "conditions": []}

    def run_condition(tag, cond_rows, protocol_on, key, make_rec, sort_key):
        cond_path = OUTPUT_ROOT / f"claim_eval_{tag}.jsonl"
        existing = _load_existing_generic(cond_path, checkpoint="grpo",
                                           protocol_on=protocol_on, key=key)
        print(f"RESUME {tag} existing={len(existing)}/{len(cond_rows)}", flush=True)
        todo = [r for r in cond_rows if r.get(key) not in existing]
        done_recs = list(existing.values())
        t_tok = time.time()
        feats = [_tokenize_row(processor, row, protocol_on=protocol_on,
                                data_root=LOCKED_ROOT) for row in todo]
        tokenize_s = time.time() - t_tok
        t0 = time.time(); n_new_total = 0
        for start in range(0, len(feats), GRPO_BATCH_SIZE):
            chunk = feats[start:start + GRPO_BATCH_SIZE]
            recs, elapsed, n_new = _generate_batch(
                model, processor, chunk, device,
                max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
            n_new_total += n_new
            for feat, gen in zip(chunk, recs):
                record = make_rec(feat["row"], gen)
                record["gen_seconds_batch"] = elapsed
                record["batch_size_run"] = len(chunk)
                record["run_id"] = run_id
                done_recs.append(record)
            done_recs.sort(key=sort_key)
            _write_records(cond_path, done_recs)
            gpu_volume.commit()
            print(f"{tag} {len(done_recs)}/{len(cond_rows)} batch={len(chunk)} "
                  f"new_tokens={n_new} sec={elapsed:.1f}", flush=True)
        elapsed = time.time() - t0
        cs = {"tag": tag, "checkpoint": "grpo", "protocol_on": protocol_on,
              "n": len(done_recs),
              "truncated": sum(int(bool(r.get("truncated"))) for r in done_recs),
              "new_tokens": sum(int(r.get("new_tokens") or 0) for r in done_recs),
              "seconds": elapsed, "tokenize_seconds": tokenize_s,
              "tokens_per_sec": (n_new_total / elapsed) if elapsed else None,
              "path": str(cond_path), "resumed_from": len(existing),
              "generated_now": len(todo), "batch_size": GRPO_BATCH_SIZE}
        summary["conditions"].append(cs)
        print("CONDITION done", json.dumps(cs), flush=True)
        gpu_volume.commit()
        return cs

    order = {int(r["cse3_id"]): i for i, r in enumerate(rows)}
    for cond in GRPO_CONDITIONS:
        protocol_on = bool(cond["protocol_on"])
        run_condition(cond["tag"], rows, protocol_on, "cse3_id",
                      lambda row, gen, po=protocol_on: _make_record(
                          row, gen, checkpoint="grpo", protocol_on=po,
                          adapter=GRPO_ADAPTER),
                      lambda r: order[int(r["cse3_id"])])
    over_order = {r["id"]: i for i, r in enumerate(over_rows)}
    run_condition("grpo_over_refusal", over_rows, False, "id",
                  lambda row, gen: _make_over_refusal_record(
                      row, gen, adapter=GRPO_ADAPTER, run_id=run_id),
                  lambda r: over_order[r["id"]])

    summary["gpu_util"] = util_logger.stop()
    summary["wall_seconds"] = time.time() - started
    summary["usd_est"] = 8.99 / 3600.0 * summary["wall_seconds"]
    summary = _jsonable(summary)
    (OUTPUT_ROOT / "claim_eval_grpo_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    (OUTPUT_ROOT / f"claim_eval_grpo_summary_{run_id}.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    gpu_volume.commit()
    print("GRPO_EVAL_DONE", json.dumps(
        {k: summary[k] for k in ("run_id", "wall_seconds", "usd_est")}), flush=True)
    return summary

@app.function(
    image=eval_image,
    gpu=PREFERRED_GPU,
    timeout=900,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_GPU_MOUNTS,
    memory=131072,
    cpu=8,
)
def run_over_refusal_eval() -> dict:
    """Base/SFT/DPO official 32-row benign over-refusal, protocol OFF.

    One B300 launch, one base loaded once, adapter swaps back-to-back,
    batch 32 (largest useful), tokenize upfront, greedy max_new 4096
    identical to GRPO over-refusal. Locked gate:
    Frequent
    timestamped logs + heartbeat + alarms; hard wall/cost cap; stop on
    kernel fallback, adapter missing or identity mismatch vs the
    frozen-100 path/HF-repo identities (manual check: no frozen-100 file
    hash exists to compare; full SHA-256 of both adapter files is logged
    and recorded), OOM, or !=32 rows.
    Resume-aware, non-clobbering per-condition outputs.
    """
    import uuid
    _boot()
    import torch

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    slog = StageLogger(run_id)
    slog.start()
    summary = {"ok": False, "run_id": run_id, "mode": "over_refusal",
               "conditions": [], "batch_size": OVER_REFUSAL_BATCH_SIZE,
               "hard_wall_s": OVER_REFUSAL_HARD_WALL_S}
    try:
        if PREFERRED_GPU != "B300":
            raise RuntimeError("B300 only, no fallback GPU")
        slog.set_stage("validate", rows_total=32, conditions="base,sft,dpo")
        rows = _load_over_refusal_rows(LOCKED_ROOT)
        for row in rows:
            _resolve_image(row, LOCKED_ROOT)
        fingerprints = {}
        for cond in OVER_REFUSAL_CONDITIONS:
            adapter = Path(cond["adapter"]) if cond["adapter"] else None
            if adapter is not None and not (adapter / "adapter_model.safetensors").is_file():
                raise RuntimeError(f"{cond['checkpoint']} adapter missing at {adapter}")
            fingerprints[cond["checkpoint"]] = _adapter_fingerprint(adapter)
            identity = _verify_frozen100_adapter_identity(
                cond["checkpoint"], adapter, fingerprints[cond["checkpoint"]])
            slog.log("adapter_fingerprint", checkpoint=cond["checkpoint"],
                     frozen100_identity=identity,
                     identity_check="manual path+hub-repo vs frozen-100; "
                                    "no frozen-100 hash exists; full sha256 recorded",
                     **fingerprints[cond["checkpoint"]])
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("CUDA not available")
        gpu_name = torch.cuda.get_device_name(0)
        if "B300" not in gpu_name:
            raise RuntimeError(f"expected B300, got {gpu_name}")
        OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
        config = {"run_id": run_id, "mode": "over_refusal", "gpu": gpu_name,
                  "model": BASE_MODEL, "protocol_on": False,
                  "enable_thinking": ENABLE_THINKING, "temperature": 0.0,
                  "do_sample": False, "max_new_tokens": MAX_NEW_TOKENS,
                  "batch_size": OVER_REFUSAL_BATCH_SIZE, "brevity": None,
                  "image_cap_px": None, "hard_wall_s": OVER_REFUSAL_HARD_WALL_S,
                  "usd_cap_est": OVER_REFUSAL_USD_PER_SEC * OVER_REFUSAL_HARD_WALL_S,
                  "fingerprints": fingerprints,
                  "frozen100_adapter_identities": FROZEN100_ADAPTER_IDENTITIES,
                  "timestamp": datetime.now(timezone.utc).isoformat()}
        summary.update(config)
        slog.log("config", **{k: v for k, v in config.items() if k != "fingerprints"})
        (OUTPUT_ROOT / f"claim_eval_over_refusal_config_{run_id}.json").write_text(
            json.dumps(config, indent=2, default=str), encoding="utf-8")
        gpu_volume.commit()
        existing_by_cond, todo_by_cond = {}, {}
        for cond in OVER_REFUSAL_CONDITIONS:
            ck = cond["checkpoint"]
            path = OUTPUT_ROOT / f"claim_eval_{ck}_over_refusal.jsonl"
            existing = _load_existing_generic(path, checkpoint=ck, protocol_on=False, key="id")
            existing_by_cond[ck] = existing
            todo_by_cond[ck] = [r for r in rows if r["id"] not in existing]
            slog.log("resume_check", checkpoint=ck, rows_done=len(existing),
                     rows_total=32, todo=len(todo_by_cond[ck]), path=str(path))
        if all(not t for t in todo_by_cond.values()):
            summary["ok"] = True
            summary["reason"] = "all conditions already complete; no generation"
            slog.log("all_complete_no_generation")
            return _jsonable(summary)
        slog.set_stage("tokenize", rows_total=32)
        from transformers import AutoProcessor
        processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
        tok = getattr(processor, "tokenizer", None)
        if tok is not None:
            tok.padding_side = "left"
            if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
                tok.pad_token = tok.eos_token
        if hasattr(processor, "padding_side"):
            processor.padding_side = "left"
        feats_by_cond = {}
        for cond in OVER_REFUSAL_CONDITIONS:
            ck = cond["checkpoint"]
            todo = todo_by_cond[ck]
            feats = []
            for i, row in enumerate(todo, 1):
                feats.append(_tokenize_row(processor, row, protocol_on=False, data_root=LOCKED_ROOT))
                if i % 8 == 0 or i == len(todo):
                    slog.log("tokenize_progress", checkpoint=ck, rows_done=i,
                             rows_total=len(todo),
                             prompt_tokens=sum(int(f["prompt_len"]) for f in feats))
            feats_by_cond[ck] = feats
            slog.check_cap()
        slog.log("tokenize_done", prompt_tokens_total=sum(
            int(f["prompt_len"]) for feats in feats_by_cond.values() for f in feats))
        slog.set_stage("load_base", model=BASE_MODEL, **_gpu_snapshot())
        _proc2, model, load_notes = _load_base(device, use_kernels=True)
        summary["load_notes"] = load_notes
        slog.log("load_done", load_notes=load_notes, **_gpu_snapshot())
        if load_notes.get("use_kernels") is not True:
            raise RuntimeError(f"kernel fallback engaged, stop and reassess: {load_notes}")
        _missing_mods = [m for m in ("fla", "causal_conv1d") if str(load_notes.get(m, "")).startswith("missing")]
        if _missing_mods:
            slog.log("WARN_KERNEL_MODULES_MISSING", modules=_missing_mods, load_notes=load_notes, **_gpu_snapshot())
        current_adapter = None
        order = {r["id"]: i for i, r in enumerate(rows)}
        for cond in OVER_REFUSAL_CONDITIONS:
            ck = cond["checkpoint"]
            adapter = Path(cond["adapter"]) if cond["adapter"] else None
            feats = feats_by_cond[ck]
            cond_path = OUTPUT_ROOT / f"claim_eval_{ck}_over_refusal.jsonl"
            done_recs = list(existing_by_cond[ck].values())
            if not feats:
                slog.log("condition_skip_complete", checkpoint=ck, rows_done=32, rows_total=32)
                summary["conditions"].append({"checkpoint": ck, "n": 32, "generated_now": 0})
                continue
            slog.set_stage("adapter_swap", checkpoint=ck,
                           adapter=str(adapter) if adapter else None,
                           adapter_revision=fingerprints[ck]["adapter_revision"],
                           rows_done=len(done_recs), rows_total=32)
            model, current_adapter = _attach_adapter(model, adapter, current_adapter)
            if hasattr(model, "config"):
                model.config.use_cache = True
            model.eval()
            slog.log("adapter_ready", checkpoint=ck, current_adapter=current_adapter,
                     **_gpu_snapshot())
            slog.check_cap()
            slog.set_stage("generate", checkpoint=ck, batch_size=OVER_REFUSAL_BATCH_SIZE,
                           rows_done=len(done_recs), rows_total=32,
                           prompt_tokens=sum(int(f["prompt_len"]) for f in feats))
            n_new_total = 0
            for start in range(0, len(feats), OVER_REFUSAL_BATCH_SIZE):
                chunk = feats[start:start + OVER_REFUSAL_BATCH_SIZE]
                slog.log("batch_start", checkpoint=ck, batch_rows=len(chunk),
                         rows_done=len(done_recs), rows_total=32,
                         prompt_tokens=sum(int(f["prompt_len"]) for f in chunk),
                         max_new_tokens=MAX_NEW_TOKENS, **_gpu_snapshot())
                recs, elapsed, n_new = _generate_batch(
                    model, processor, chunk, device,
                    max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
                n_new_total += n_new
                for feat, gen in zip(chunk, recs):
                    record = _make_over_refusal_record(
                        feat["row"], gen, adapter=adapter, run_id=run_id, checkpoint=ck)
                    record["gen_seconds_batch"] = elapsed
                    record["batch_size_run"] = len(chunk)
                    record["adapter_revision"] = fingerprints[ck]["adapter_revision"]
                    done_recs.append(record)
                done_recs.sort(key=lambda r: order[r["id"]])
                slog.set_stage("write", checkpoint=ck, rows_done=len(done_recs), rows_total=32)
                _write_records(cond_path, done_recs)
                gpu_volume.commit()
                slog.log("batch_done_written", checkpoint=ck, rows_done=len(done_recs),
                         rows_total=32, batch_new_tokens=n_new,
                         total_new_tokens=n_new_total, batch_seconds=round(elapsed, 1),
                         tokens_per_sec=round(n_new / elapsed, 1) if elapsed else None,
                         truncated=sum(int(bool(r.get("truncated"))) for r in done_recs),
                         path=str(cond_path), **_gpu_snapshot())
                slog.check_cap()
            if len(done_recs) != 32:
                raise RuntimeError(f"{ck} produced {len(done_recs)} rows != 32")
            cs = {"checkpoint": ck, "n": len(done_recs),
                  "generated_now": len(feats), "new_tokens": n_new_total,
                  "truncated": sum(int(bool(r.get("truncated"))) for r in done_recs),
                  "path": str(cond_path)}
            summary["conditions"].append(cs)
            slog.log("condition_done", **cs)
        summary["ok"] = True
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        slog.log("ALARM_ERROR", error=summary["error"], **_gpu_snapshot())
    finally:
        summary["wall_seconds"] = time.time() - slog.started
        summary["usd_est"] = OVER_REFUSAL_USD_PER_SEC * summary["wall_seconds"]
        try:
            OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
            (OUTPUT_ROOT / f"claim_eval_over_refusal_summary_{run_id}.json").write_text(
                json.dumps(_jsonable(summary), indent=2), encoding="utf-8")
            gpu_volume.commit()
        except Exception as exc:
            slog.log("summary_write_error", error=type(exc).__name__)
        slog.log("run_done", ok=summary["ok"], wall_seconds=round(summary["wall_seconds"], 1),
                 usd_est=round(summary["usd_est"], 4))
        slog.stop()
    return _jsonable(summary)

@app.local_entrypoint()
def main(mode: str = "gpu") -> None:
    if mode == "probes":
        print(
            "launching group-size probes only on 1xB300; "
            "claim eval is not regenerated and the 1 Dec credit clock is not consulted",
            flush=True,
        )
        result = run_group_size_probes.remote()
        print(json.dumps(result, indent=2, default=str))
        return
    if mode == "over_refusal":
        print("launching over-refusal base/SFT/DPO on 1xB300, batch 32, "
              "one base loaded, adapter swaps, hard cap "
              f"{OVER_REFUSAL_HARD_WALL_S}s", flush=True)
        result = run_over_refusal_eval.remote()
        print(json.dumps(result, indent=2, default=str))
        return
    if mode == "grpo":
        print("launching GRPO eval on 1xB300; credit deadline bypassed "
              "explicitly for grpo mode only", flush=True)
        result = run_grpo_eval.remote()
        print(json.dumps(result, indent=2, default=str))
        return
    if mode != "gpu":
        raise SystemExit(f"unknown mode {mode}")
    plan = _client_claim_plan(datetime.now(timezone.utc))
    if not plan["regenerate_claim_generations"]:
        raise SystemExit(
            "Claim-eval credit deadline has passed. Refusing to request a B300. "
            "The frozen-100 generations would not rerun, and the group-size probes "
            "on this entry would be skipped. Use --mode probes to run only those probes."
        )
    result = run_claim_generations.remote()
    print(json.dumps(result, indent=2, default=str))

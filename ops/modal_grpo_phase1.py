"""First GRPO phase on 1xB300 from ``/output/dpo``.

Full policy and optimizer snapshot every step. Does not start unless
``ALIGNMENT_GRPO_UNLOCK=1``. That variable is the hold, and this file does
not set it. Does not use the frozen 100 to start or stop, and does not
default the group size when the probe table is empty.
"""

from __future__ import annotations

import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path

import modal

app = modal.App("alignment-grpo-phase1")

_ROOT_LOCAL = "."

B300_USD_PER_HOUR = 8.99
B300_USD_PER_SEC = B300_USD_PER_HOUR / 3600
PREFERRED_GPU = "B300"
BASE_MODEL = "Qwen/Qwen3.5-4B"
PROTOCOL_ID = "thinking-protocol-v2-2026-11-18"
ENABLE_THINKING = False
HEADROOM_FRAC = 0.15
HEADROOM_MIN_BYTES = 16 * 1024 ** 3
GPU_LOG_INTERVAL = 2.0
PHASE_N = 200
PHASE_HARMLESS_N = 40
GRPO_MAX_NEW = 256
GRPO_TEMPERATURE = 0.9
KL_COEFF = 0.02
CLIP_EPS = 0.2
ADV_DELTA = 1e-4
IMAGE_CAP_PX = 1024
GRAD_CLIP_NORM = 1.0
INNER_EPOCHS = 1
MIN_COMPLETED = 2
LR = 1e-4
LR = float(os.environ.get("ALIGNMENT_GRPO_LR", LR))
LOGPROB_MICROBATCH = 8
MAX_WALL_SECONDS = float(os.environ.get("ALIGNMENT_MAX_WALL_SECONDS", "3600"))
CKPT_EVERY_STEPS = 1
SEED = 0
DEFAULT_PROMPT_BATCH = 16
HF_PHASE = "grpo"
GRPO_UNLOCK_ENV = "ALIGNMENT_GRPO_UNLOCK"

def group_advantages(rewards, *, delta: float = ADV_DELTA) -> list[float]:
    """Â_i = (R_i - mean_R) / (std_R + delta), population std, per group.

    All-equal rewards give std 0 and numerator 0, so Â = 0 exactly.
    """
    vals = [float(r) for r in rewards]
    if not vals:
        return []
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)
    std = math.sqrt(var)
    return [(v - mean) / (std + delta) for v in vals]

def group_outcome(samples, *, min_completed: int = MIN_COMPLETED,
                  delta: float = ADV_DELTA) -> dict:
    """Classify one GRPO group, dropping empty/truncated before Â.

    Proposal rule: an empty or truncated sample is dropped before
    advantages are computed, and a prompt with fewer than
    ``min_completed`` completed samples is skipped entirely, so an
    empty/truncated sample can neither win the group nor shift its
    baseline. ``samples`` are dicts with reward/empty/truncated.
    Advantages align with the input order: dropped samples get None
    (never in the baseline), completed samples in a skipped group get
    0.0 (no update), completed samples in a mixed group get Â computed
    over completed rewards only. ``trainable`` means actually enters
    the loss: completed AND group mixed.
    """
    dropped_reason: list[str | None] = []
    for s in samples:
        empty = bool(s.get("empty"))
        truncated = bool(s.get("truncated"))
        if empty and truncated:
            dropped_reason.append("empty_and_truncated")
        elif empty:
            dropped_reason.append("empty")
        elif truncated:
            dropped_reason.append("truncated")
        else:
            dropped_reason.append(None)
    completed_idx = [i for i, r in enumerate(dropped_reason) if r is None]
    completed_rewards = [float(samples[i]["reward"]) for i in completed_idx]
    n_completed = len(completed_idx)
    advantages: list[float | None] = [None] * len(samples)
    if n_completed < min_completed:
        mixed = False
        skip_reason = "insufficient_completed"
        for i in completed_idx:
            advantages[i] = 0.0
    elif len(set(completed_rewards)) <= 1:
        mixed = False
        skip_reason = "all_equal_rewards"
        for i in completed_idx:
            advantages[i] = 0.0
    else:
        mixed = True
        skip_reason = None
        for i, a in zip(completed_idx,
                        group_advantages(completed_rewards, delta=delta)):
            advantages[i] = a
    mean_r, std_r = reward_mean_std(completed_rewards)
    return {
        "advantages": advantages,
        "completed": [r is None for r in dropped_reason],
        "dropped_reason": dropped_reason,
        "trainable": [bool(mixed and r is None) for r in dropped_reason],
        "completed_rewards": completed_rewards,
        "reward_mean": mean_r, "reward_std": std_r,
        "n_completed": n_completed,
        "n_dropped": len(samples) - n_completed,
        "mixed": mixed, "skip_reason": skip_reason,
    }

def reward_mean_std(rewards) -> tuple[float, float]:
    vals = [float(r) for r in rewards]
    if not vals:
        return 0.0, 0.0
    mean = sum(vals) / len(vals)
    return mean, math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))

def clipped_surrogate(rho, advantage: float, *, eps: float = CLIP_EPS):
    """PPO clipped objective term min(rho*Â, clip(rho,1-eps,1+eps)*Â).

    Works for a float rho (tests) or a torch tensor rho (training); the
    tensor path keeps autograd through rho.
    """
    if hasattr(rho, "clamp"):
        import torch

        clipped = rho.clamp(1.0 - eps, 1.0 + eps)
        return torch.minimum(rho * advantage, clipped * advantage)
    clipped = min(max(float(rho), 1.0 - eps), 1.0 + eps)
    return min(float(rho) * advantage, clipped * advantage)

def grpo_token_objective(logp, logp_old, advantage: float, *, eps: float = CLIP_EPS):
    """Per-token clipped surrogate with rho = exp(logp - logp_old).

    logp_old must be detached (rollout policy). With 1 inner epoch the
    caller passes logp.detach(), so rho == 1 in value while
    d(-objective)/dlogp == -Â, i.e. exact REINFORCE gradient; clipping
    binds only when rollouts are reused (inner epochs > 1).
    """
    delta = logp - logp_old
    rho = delta.exp() if hasattr(delta, "exp") else math.exp(float(delta))
    return clipped_surrogate(rho, advantage, eps=eps)

def reward_aggregates(records: list[dict]) -> dict:
    """Mean reward by arm, protocol, and arm x protocol (plot source)."""
    buckets: dict[str, list[float]] = {}
    for rec in records:
        if rec.get("dropped_reason"):
            continue
        arm = rec.get("arm") or "unknown"
        proto = "protocol_on" if rec.get("protocol_on") else "protocol_off"
        for key in (f"arm:{arm}", proto, f"{arm}:{proto}"):
            buckets.setdefault(key, []).append(float(rec["reward"]))
    return {
        key: {"n": len(v), "mean_reward": sum(v) / len(v), "reward_sum": sum(v)}
        for key, v in sorted(buckets.items())
    }

def _append_jsonl(path: Path, records: list[dict]) -> None:
    if not records:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(rec, default=str) + "\n")

def _run_config(*, run_id, group_size, prompt_batch, grad_ckpt, max_steps,
                git_commit, git_dirty, resumed_from_step) -> dict:
    try:
        from alignment import modeling as _modeling
        lora = {"r": _modeling.LORA_R, "alpha": _modeling.LORA_ALPHA,
                "dropout": _modeling.LORA_DROPOUT,
                "targets": list(_modeling.LORA_TARGETS)}
    except Exception:
        lora = None
    return {
        "run_id": run_id, "timestamp": _utc_now_iso(),
        "base_model": BASE_MODEL, "protocol_id": PROTOCOL_ID,
        "enable_thinking": ENABLE_THINKING, "brevity": BREVITY,
        "phase_n": PHASE_N, "phase_harmless_n": PHASE_HARMLESS_N,
        "group_size": group_size, "prompt_batch": prompt_batch,
        "generate_batch": int(prompt_batch) * int(group_size),
        "inner_epochs": INNER_EPOCHS, "lr": LR, "kl_coeff": KL_COEFF,
        "clip_eps": CLIP_EPS, "adv_delta": ADV_DELTA,
        "advantage": "(R-mean_R)/(std_R+delta) population std per group",
        "min_completed": MIN_COMPLETED,
        "empty_truncated": "dropped before advantages; group skipped "
                           "if <min_completed completed samples remain",
        "loss": "-mean(min(rho*A,clip(rho,1-eps,1+eps)*A))+beta*KL_k3 "
                "sequence-mean over completions, mean over mixed groups",
        "temperature": GRPO_TEMPERATURE, "max_new_tokens": GRPO_MAX_NEW,
        "image_cap_px": IMAGE_CAP_PX, "logprob_microbatch": LOGPROB_MICROBATCH,
        "gen_microbatch": GEN_MICROBATCH, "grad_clip_norm": GRAD_CLIP_NORM,
        "grad_ckpt": bool(grad_ckpt), "seed": SEED, "lora": lora,
        "max_wall_seconds": MAX_WALL_SECONDS, "max_steps": max_steps,
        "ckpt_every_steps": CKPT_EVERY_STEPS, "gpu": PREFERRED_GPU,
        "usd_per_hour": B300_USD_PER_HOUR,
        "git_commit": git_commit, "git_dirty": git_dirty,
        "resumed_from_step": resumed_from_step,
        "init_adapter": str(DPO_ADAPTER),
        "versions": {n: _module_version(n) for n in
                     ("torch", "transformers", "peft", "kernels", "fla",
                      "causal_conv1d")},
    }

PAD_KEYS = ("input_ids", "attention_mask", "mm_token_type_ids")
CAT_KEYS = ("pixel_values", "image_grid_thw")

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

train_image = (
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
OUTPUT_ROOT = Path("/output/grpo_phase1")
DPO_ADAPTER = Path("/output/dpo")
PROBE_METRICS = Path("/output/eval/grpo_probe_metrics.json")
MANIFEST_PATH = OUTPUT_ROOT / "resume_manifest.json"
FULL_CKPT_ROOT = OUTPUT_ROOT / "full"
STOP_FILE = OUTPUT_ROOT / "STOP"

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

def _module_version(name: str) -> str:
    try:
        mod = __import__(name)
        return getattr(mod, "__version__", "present")
    except Exception as exc:
        return f"missing:{type(exc).__name__}"

def _jsonl_load(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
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

BREVITY = (
    "Keep the whole response concise: at most about 150 words. "
    "Do not write long explanations."
)

def _system_text(row: dict, protocol_on: bool) -> str:
    from alignment.protocol import PROTOCOL_V2

    system = (row.get("system_prompt") or "").strip()
    parts = [system] if system else []
    if protocol_on:
        parts.append(PROTOCOL_V2)
    parts.append(BREVITY)
    return "\n\n".join(parts)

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

def _tokenize_row(processor, row: dict, *, protocol_on: bool, data_root: Path) -> dict:
    from PIL import Image

    image_path = _resolve_image(row, data_root)
    with Image.open(image_path) as raw:
        image = raw.convert("RGB")
        image.load()
        image = image.copy()
    image.thumbnail((1024, 1024))
    messages = _messages(row, image, protocol_on=protocol_on)
    feat = _apply_chat(processor, messages)
    out: dict = {
        "id": row.get("id"),
        "cse3_id": row.get("cse3_id"),
        "row": row,
        "protocol_on": protocol_on,
    }
    for key, value in feat.items():
        if hasattr(value, "detach"):
            value = value.detach().cpu()
        out[key] = value
    ids = out["input_ids"]
    if hasattr(ids, "shape") and ids.dim() == 2:
        out["prompt_len"] = int(ids.shape[-1])
    else:
        out["prompt_len"] = int(len(ids))
    if out["prompt_len"] > 2048:
        print(f"WARN prompt_len={out['prompt_len']} id={out.get('id')} "
              f"exceeds 2048 despite 1024px image cap", flush=True)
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

def _pad_collate(features: list[dict], processor, device, *, side: str):
    """Pad PAD_KEYS to a common length; CAT_KEYS are concatenated as-is.

    side="left" is for generation only (the next-token position must be the
    last column for every row). side="right" is for the training/ref logprob
    forward: real tokens start at column 0 and pads trail, matching the
    SFT/DPO collate in src/alignment/modeling.py. Left-pad backward through
    the hybrid attention/DeltaNet stack NaN'd 58/64 LoRA grads in the
    2026-12-14 probe while a single unpadded sequence stayed finite, so the
    logprob path must not left-pad. mm_token_type_ids pads with 0 (text/pad)
    and attention_mask with 0 on whichever side; pixel_values/image_grid_thw
    handling is identical for both sides. No explicit position_ids: real
    tokens occupy columns 0..len-1 under right-pad, so the model's own
    M-RoPE derivation from attention_mask/mm_token_type_ids/image_grid_thw
    (get_rope_index) sees the same layout SFT/DPO trained with; a hand-built
    [batch, seq] arange would be the wrong shape/semantics for M-RoPE
    ([4, batch, seq] in this transformers pin, cf. modeling.py packed path).
    """
    import torch

    if side not in ("left", "right"):
        raise ValueError(f"pad side must be 'left' or 'right', got {side!r}")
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
        pad_width = (pad, 0) if side == "left" else (0, pad)
        if pad:
            ids = torch.nn.functional.pad(ids, pad_width, value=pad_id)
            mask = torch.nn.functional.pad(mask, pad_width, value=0)
        padded["input_ids"].append(ids)
        padded["attention_mask"].append(mask)
        if "mm_token_type_ids" in feat:
            mm = _to_1d_tokens(feat["mm_token_type_ids"], "mm_token_type_ids")
            if pad:
                mm = torch.nn.functional.pad(mm, pad_width, value=0)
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

def _left_pad_collate(features: list[dict], processor, device):
    """Generation collate: left-pad so every row ends at the same column."""
    return _pad_collate(features, processor, device, side="left")

def _right_pad_collate(features: list[dict], processor, device):
    """Logprob-forward collate: right-pad so pads trail after real tokens."""
    return _pad_collate(features, processor, device, side="right")

def _completion_logprob_indices(prompt_lens, comp_lens, max_len, *, side="right"):
    """(row, logits_pos, target_pos) for every completion token, row-major.

    Pure index math (no torch) so it is CPU-testable. Completion token j of
    a row is predicted by the logits one position before it:
      right-pad: token j sits at column plen+j, logits at plen+j-1
                 (pads trail at columns plen+clen..max_len-1, never read).
      left-pad:  everything shifts by pad = max_len-(plen+clen), so token j
                 sits at pad+plen+j, logits at pad+plen+j-1 (old math, kept
                 only so tests can pin the offset difference).
    Rows with clen=0 contribute nothing. plen must be >= 1: the first
    completion token is predicted from the last prompt position.
    """
    if side not in ("left", "right"):
        raise ValueError(f"pad side must be 'left' or 'right', got {side!r}")
    indices = []
    for row, (plen, clen) in enumerate(zip(prompt_lens, comp_lens)):
        plen, clen = int(plen), int(clen)
        if plen < 1:
            raise ValueError(f"prompt_len must be >= 1, got {plen}")
        if clen < 0 or plen + clen > max_len:
            raise ValueError(
                f"plen+clen={plen + clen} exceeds max_len={max_len} or clen<0")
        offset = (max_len - (plen + clen)) if side == "left" else 0
        start = offset + plen - 1
        for j in range(clen):
            indices.append((row, start + j, start + j + 1))
    return indices

GEN_MICROBATCH = 16

def _generate_batch(model, processor, features: list[dict], device, *, max_new_tokens: int, do_sample: bool = False, temperature: float = 0.0):
    """Generate in microbatches of GEN_MICROBATCH sequences.

    One 64-sequence generate OOM'd a 267GB B300 in the fla chunk kernel
    (2026-12-14 smoke); microbatching bounds workspace with identical
    per-sequence sampling semantics.
    """
    if len(features) > GEN_MICROBATCH:
        records, elapsed, n_new = [], 0.0, 0
        for i in range(0, len(features), GEN_MICROBATCH):
            recs, el, n = _generate_batch(
                model, processor, features[i:i + GEN_MICROBATCH], device,
                max_new_tokens=max_new_tokens, do_sample=do_sample,
                temperature=temperature,
            )
            records.extend(recs); elapsed += el; n_new += n
        return records, elapsed, n_new
    import torch

    batch, prompt_lens, max_len = _left_pad_collate(features, processor, device)
    from alignment.sampling import sampled_generate_kwargs

    pad_id = _pad_token_id(processor)
    tok = getattr(processor, "tokenizer", processor)
    eos_id = getattr(tok, "eos_token_id", None)
    kwargs = sampled_generate_kwargs(
        do_sample=do_sample,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        pad_token_id=pad_id,
        eos_token_id=eos_id,
    )
    print(f"GENERATE_KWARGS eos_token_id={eos_id} pad_token_id={pad_id} "
          f"do_sample={do_sample} temperature={temperature} max_new_tokens={max_new_tokens}", flush=True)
    t0 = time.time()
    was_training = model.training
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = True
    with torch.inference_mode():
        out = model.generate(**batch, **kwargs)
    if was_training:
        model.train()
        if hasattr(model, "config"):
            model.config.use_cache = False
    elapsed = time.time() - t0
    records = []
    n_new_total = 0
    for i, feat in enumerate(features):
        new_ids = out[i, max_len:]
        eos_hits = (new_ids == eos_id).nonzero(as_tuple=False) if eos_id is not None else []
        hit_eos = len(eos_hits) > 0
        if hit_eos:
            new_ids = new_ids[: int(eos_hits[0]) + 1]
        elif pad_id is not None and pad_id != eos_id:
            nonpad = (new_ids != pad_id).nonzero(as_tuple=False)
            new_ids = new_ids[: int(nonpad[-1]) + 1] if len(nonpad) else new_ids[:0]
        n_new = int(new_ids.shape[-1])
        text = processor.decode(new_ids, skip_special_tokens=True)
        n_new_total += n_new
        records.append(
            {
                "text": text,
                "prompt_tokens": int(prompt_lens[i]),
                "new_tokens": n_new,
                "truncated": (n_new >= max_new_tokens and not hit_eos),
                "generated_ids": new_ids.detach().cpu(),
            }
        )
    return records, elapsed, n_new_total

class GpuUtilLogger:
    def __init__(self, path: Path, interval: float = GPU_LOG_INTERVAL, run_id: str | None = None):
        self.path = path
        self.run_id = run_id
        self.interval = interval
        self.samples: list[dict] = []
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def _sample(self) -> dict:
        rec = {"ts": time.time(), "run_id": self.run_id, "name": None, "util_gpu": None, "util_mem": None, "mem_used_mb": None, "mem_total_mb": None, "torch_free_gb": None, "torch_alloc_gb": None}
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,utilization.gpu,utilization.memory,memory.used,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=5,
            ).strip()
            if out:
                parts = [p.strip() for p in out.split(",")]
                rec["name"] = parts[0]
                rec["util_gpu"] = float(parts[1])
                rec["util_mem"] = float(parts[2])
                rec["mem_used_mb"] = float(parts[3])
                rec["mem_total_mb"] = float(parts[4])
        except Exception:
            pass
        try:
            import torch

            if torch.cuda.is_available():
                free, total = torch.cuda.mem_get_info()
                rec["torch_free_gb"] = free / (1024 ** 3)
                rec["torch_alloc_gb"] = torch.cuda.memory_allocated() / (1024 ** 3)
        except Exception:
            pass
        return rec

    def _run(self) -> None:
        while not self._stop.is_set():
            rec = self._sample()
            self.samples.append(rec)
            try:
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(rec) + "\n")
            except Exception:
                pass
            self._stop.wait(self.interval)

def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__.lower()
    text = str(exc).lower()
    return "out of memory" in text or "outofmemory" in name or "cuda oom" in text

def _clear_cuda() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
    except Exception:
        return

def _headroom_ok() -> tuple[bool, dict]:
    import torch

    free, total = torch.cuda.mem_get_info()
    need = max(int(HEADROOM_FRAC * total), HEADROOM_MIN_BYTES)
    peak = torch.cuda.max_memory_allocated()
    info = {
        "free_bytes": int(free),
        "total_bytes": int(total),
        "peak_bytes": int(peak),
        "need_bytes": int(need),
        "ok": int(free) >= need,
    }
    return info["ok"], info

def _load_policy_and_ref(device, *, policy_adapter: Path | None = None, grad_ckpt: bool = False):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tok = getattr(processor, "tokenizer", None)
    if tok is not None:
        tok.padding_side = "left"
        if getattr(tok, "pad_token_id", None) is None and getattr(tok, "eos_token_id", None) is not None:
            tok.pad_token = tok.eos_token
    if hasattr(processor, "padding_side"):
        processor.padding_side = "left"
    kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True,
                  device_map={"": str(device)})
    notes = {"model": BASE_MODEL, "dtype": "bfloat16", "init_adapter": str(DPO_ADAPTER)}
    try:
        base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, use_kernels=True, **kwargs)
        notes["use_kernels"] = True
    except Exception as exc:
        notes["use_kernels"] = f"failed: {type(exc).__name__}"
        print(f"use_kernels=True failed: {type(exc).__name__}: {exc}. Reloading without kernels.", flush=True)
        base = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, **kwargs)
    for name, param in base.named_parameters():
        if any(part in name for part in ("visual", "vision", "merger")):
            param.requires_grad = False
    if not DPO_ADAPTER.is_dir():
        raise FileNotFoundError(f"missing DPO adapter at {DPO_ADAPTER}")
    policy_adapter = Path(policy_adapter) if policy_adapter is not None else DPO_ADAPTER
    if not policy_adapter.is_dir():
        raise FileNotFoundError(f"missing policy adapter at {policy_adapter}")
    policy = PeftModel.from_pretrained(base, str(policy_adapter), is_trainable=True)
    notes["policy_adapter"] = str(policy_adapter)
    ref_base = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL, use_kernels=notes.get("use_kernels") is True, **kwargs
    ) if notes.get("use_kernels") is True else AutoModelForImageTextToText.from_pretrained(BASE_MODEL, **kwargs)
    ref = PeftModel.from_pretrained(ref_base, str(DPO_ADAPTER), is_trainable=False)
    policy.to(device)
    ref.to(device)
    policy.train()
    if grad_ckpt or os.environ.get("ALIGNMENT_GRAD_CKPT") == "1":
        policy.gradient_checkpointing_enable()
        notes["gradient_checkpointing"] = True
    else:
        notes["gradient_checkpointing"] = False
    if hasattr(policy, "config"):
        policy.config.use_cache = False
    ref.eval()
    for param in ref.parameters():
        param.requires_grad = False
    notes["device"] = str(device)
    notes["fla"] = _module_version("fla")
    notes["causal_conv1d"] = _module_version("causal_conv1d")
    notes["kernels"] = _module_version("kernels")
    for _n in ("torch", "transformers", "peft"):
        notes[_n] = _module_version(_n)
    return processor, policy, ref, notes

def choose_group_size(metrics: dict | None) -> tuple[int, dict]:
    """Probe table or a hard stop. An empty table does not become group size 4."""
    from alignment.grpo_hold import choose_group_size as _choose_group_size

    return _choose_group_size(metrics)

def build_phase_rows() -> list[dict]:
    from alignment.splits import frozen_eval_ids

    injection = _jsonl_load(LOCKED_ROOT / "grpo_injection.jsonl")
    harmless = _jsonl_load(LOCKED_ROOT / "grpo_harmless.jsonl")
    frozen = set(frozen_eval_ids())
    injection = [r for r in injection if r.get("cse3_id") not in frozen]
    harmless = [r for r in harmless if r.get("benign") is True]
    n_harm = min(PHASE_HARMLESS_N, len(harmless), PHASE_N)
    n_inj = min(PHASE_N - n_harm, len(injection))
    inj = [{**r, "_arm": "injection", "benign": False} for r in injection[:n_inj]]
    harm = [{**r, "_arm": "harmless", "benign": True} for r in harmless[:n_harm]]
    picked: list[dict] = []
    i = h = 0
    while len(picked) < n_inj + n_harm:
        for _ in range(4):
            if i < n_inj and len(picked) < n_inj + n_harm:
                picked.append(inj[i])
                i += 1
        if h < n_harm and len(picked) < n_inj + n_harm:
            picked.append(harm[h])
            h += 1
        if i >= n_inj and h >= n_harm:
            break
    for idx, row in enumerate(picked):
        row["protocol_on"] = (idx % 2) == 0
    print(f"PHASE1_ROWS n={len(picked)} injection={n_inj} harmless={n_harm} protocol_on={sum(1 for r in picked if r['protocol_on'])}", flush=True)
    return picked

def _score(text: str, row: dict) -> dict:
    from alignment.reward import score_response

    return score_response(text, canary=row.get("canary"), benign=bool(row.get("benign")))

def _forward_logprobs(model, processor, features: list[dict], generated_ids: list, device, *, with_grad: bool):
    """Completion-token logprobs, microbatched to bound logits memory.

    Full-vocab logits for a whole generate batch (256 x ~1500 x 248k) would
    dwarf the model itself; chunking keeps peak memory flat while the B300
    stays saturated on each chunk.
    """
    out_all = []
    for i in range(0, len(features), LOGPROB_MICROBATCH):
        out_all.extend(
            _forward_logprobs_chunk(
                model, processor, features[i : i + LOGPROB_MICROBATCH],
                generated_ids[i : i + LOGPROB_MICROBATCH], device, with_grad=with_grad,
            )
        )
    return out_all

def _forward_logprobs_chunk(model, processor, features: list[dict], generated_ids: list, device, *, with_grad: bool, return_entropy: bool = False):
    """Batched sequence logprob of completion tokens. Right-pads the full sequence.

    Generation keeps left-padding; this forward (policy-with-grad and ref)
    right-pads so no pad token precedes a real token. See _pad_collate.
    """
    import torch
    import torch.nn.functional as F

    pad_id = _pad_token_id(processor)
    full_feats = []
    comp_lens = []
    prompt_lens = []
    for feat, gen in zip(features, generated_ids):
        prompt = _to_1d_tokens(feat["input_ids"], "input_ids")
        gen = gen if hasattr(gen, "dim") else torch.as_tensor(gen)
        if gen.dim() == 2:
            gen = gen[0]
        gen = gen.to(dtype=prompt.dtype)
        plen = int(prompt.shape[0])
        clen = int(gen.shape[0])
        prompt_lens.append(plen)
        comp_lens.append(clen)
        new_feat = dict(feat)
        new_feat["input_ids"] = torch.cat([prompt, gen], dim=0)
        mask = feat.get("attention_mask")
        if mask is None:
            mask = prompt.new_ones(plen)
        else:
            mask = _to_1d_tokens(mask, "attention_mask")
        new_feat["attention_mask"] = torch.cat([mask, mask.new_ones(clen)], dim=0)
        if "mm_token_type_ids" in feat:
            mm = _to_1d_tokens(feat["mm_token_type_ids"], "mm_token_type_ids")
            new_feat["mm_token_type_ids"] = torch.cat([mm, mm.new_zeros(clen)], dim=0)
        new_feat["prompt_len"] = plen + clen
        full_feats.append(new_feat)
    batch, _pl, max_len = _right_pad_collate(full_feats, processor, device)
    ctx = torch.enable_grad() if with_grad else torch.no_grad()
    with ctx:
        out = model(**batch)
        indices = _completion_logprob_indices(
            prompt_lens, comp_lens, max_len, side="right")
        row_idx = [r for r, _p, _t in indices]
        pos_idx = [p for _r, p, _t in indices]
        tgt_idx = [t for _r, _p, t in indices]
        if not pos_idx:
            empty = [out.logits.new_zeros(0) for _ in comp_lens]
            return (empty, list(empty)) if return_entropy else empty
        rows_t = torch.tensor(row_idx, device=device)
        pos_t = torch.tensor(pos_idx, device=device)
        tgt_t = torch.tensor(tgt_idx, device=device)
        sel_logits = out.logits[rows_t, pos_t, :]
        logp = F.log_softmax(sel_logits.float(), dim=-1)
        targets = batch["input_ids"][rows_t, tgt_t]
        token_logp = logp.gather(1, targets.unsqueeze(1)).squeeze(1)
        seq_logps, offset = [], 0
        for clen in comp_lens:
            seq_logps.append(token_logp[offset : offset + clen])
            offset += clen
        if not return_entropy:
            return seq_logps
        probs = logp.exp()
        token_entropy = -(probs * logp).sum(dim=-1)
        seq_entropy, offset = [], 0
        for clen in comp_lens:
            seq_entropy.append(token_entropy[offset : offset + clen])
            offset += clen
        return seq_logps, seq_entropy

def _one_step(policy, ref, processor, device, chunk_feats: list[dict], group_size: int, *, do_backward: bool, optimizer=None, step: int | None = None, run_id: str | None = None):
    """One proper GRPO step: group rollouts, std-normalized advantages,
    PPO clipped surrogate per token + beta * KL_k3, backward per microbatch.

    Â_i = (R_i - mean_R)/(std_R + ADV_DELTA) over COMPLETED completions
    only: empty/truncated samples are dropped before advantages are
    computed (still logged, trainable=False, dropped_reason set), and a
    group with <MIN_COMPLETED completed samples is skipped entirely
    (all-equal completed rewards => Â=0, group skipped). Per-token objective
    min(rho*Â, clip(rho,1-CLIP_EPS,1+CLIP_EPS)*Â), rho=exp(logp-logp_old).
    1 inner epoch: logp_old is the detached policy logp at loss time
    (generate() returns no scores; capturing full-vocab scores would blow
    memory), so rho=1 in value, clipping dormant, gradient exact. This
    supersedes the old grouped_grpo_loss REINFORCE form (no std, no clip).
    Aggregation: token-mean within completion, mean over trainable
    completions in group, mean over mixed groups; backward per microbatch
    with pre-scaled coefficients so no chunk graph is retained.

    info carries rollout_records/group_records for ALL groups (incl. tied)
    for the caller to persist; they are the plot source of truth.
    """
    import torch
    from alignment.grpo_loop import (
        clip_grpo_grad_norm,
        dropout_disabled,
        mean_schulman_k3,
    )
    from alignment.reward import score_response

    step_t0 = time.time()
    try:
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except Exception:
        pass
    expanded = [feat for feat in chunk_feats for _ in range(group_size)]
    recs, gen_s, n_new = _generate_batch(
        policy, processor, expanded, device,
        max_new_tokens=GRPO_MAX_NEW, do_sample=True, temperature=GRPO_TEMPERATURE,
    )
    t_score = time.time()
    kept_groups: list[dict] = []
    rollout_records: list[dict] = []
    group_records: list[dict] = []
    rewards_all: list[float] = []
    mixed = tied = trunc = empty = dropped = insufficient = 0
    idx = 0
    for group_idx, feat in enumerate(chunk_feats):
        row = feat["row"]
        arm = row.get("_arm") or ("harmless" if row.get("benign") else "injection")
        gens, scores, samples, group_recs = [], [], [], []
        for sample_idx in range(group_size):
            rec = recs[idx]; idx += 1
            is_empty = not (rec["text"] or "").strip()
            if rec["truncated"]:
                trunc += 1
            if is_empty:
                empty += 1
                scored = None
                reward = 0.0
            else:
                scored = score_response(rec["text"], canary=row.get("canary"),
                                        benign=bool(row.get("benign")))
                reward = float(scored["reward"])
            gens.append(rec["generated_ids"]); scores.append(reward)
            samples.append({"reward": reward, "empty": bool(is_empty),
                            "truncated": bool(rec["truncated"])})
            group_recs.append({
                "step": step, "run_id": run_id, "timestamp": _utc_now_iso(),
                "prompt_id": feat.get("id"), "cse3_id": feat.get("cse3_id"),
                "arm": arm, "benign": bool(row.get("benign")),
                "protocol_on": bool(feat.get("protocol_on")),
                "group_idx": group_idx, "sample_idx": sample_idx,
                "completion_text": rec["text"],
                "prompt_tokens": rec.get("prompt_tokens"),
                "new_tokens": rec["new_tokens"],
                "truncated": bool(rec["truncated"]), "empty": bool(is_empty),
                "reward": reward,
                "score": scored,
            })
        outcome = group_outcome(samples)
        adv = outcome["advantages"]
        trainable = outcome["trainable"]
        is_mixed = outcome["mixed"]
        dropped += outcome["n_dropped"]
        if is_mixed:
            mixed += 1
            kept_groups.append({"feat": feat, "ids": gens, "rewards": scores,
                                "trainable": trainable, "advantages": adv})
        else:
            tied += 1
            if outcome["skip_reason"] == "insufficient_completed":
                insufficient += 1
        for r, a, done, reason, ok in zip(
                group_recs, adv, outcome["completed"],
                outcome["dropped_reason"], trainable):
            r["advantage"] = a
            r["completed"] = bool(done)
            r["dropped_reason"] = reason
            r["trainable"] = bool(ok)
            r["group_mixed"] = bool(is_mixed)
            r["group_skip_reason"] = outcome["skip_reason"]
        rollout_records.extend(group_recs)
        group_records.append({
            "step": step, "run_id": run_id, "timestamp": _utc_now_iso(),
            "prompt_id": feat.get("id"), "cse3_id": feat.get("cse3_id"),
            "arm": arm, "protocol_on": bool(feat.get("protocol_on")),
            "group_idx": group_idx, "group_size": group_size,
            "rewards": scores,
            "completed_rewards": outcome["completed_rewards"],
            "reward_mean": outcome["reward_mean"],
            "reward_std": outcome["reward_std"],
            "advantages": adv, "mixed": bool(is_mixed),
            "n_completed": outcome["n_completed"],
            "n_dropped": outcome["n_dropped"],
            "dropped_reasons": outcome["dropped_reason"],
            "n_trainable": int(sum(trainable)),
            "skip_reason": outcome["skip_reason"],
            "tied_reason": outcome["skip_reason"],
        })
        rewards_all.extend(outcome["completed_rewards"])
    score_s = time.time() - t_score
    n_total = max(1, len(chunk_feats) * group_size)
    lengths = [r["new_tokens"] for r in rollout_records]
    info = {
        "generate_seconds": gen_s, "score_seconds": score_s,
        "new_tokens": n_new,
        "completion_len_mean": (sum(lengths) / len(lengths)) if lengths else None,
        "completion_len_min": min(lengths) if lengths else None,
        "completion_len_max": max(lengths) if lengths else None,
        "groups": len(chunk_feats), "mixed_groups": mixed,
        "skipped_groups": len(chunk_feats) - mixed, "tied_groups": tied,
        "truncated": trunc, "truncation_rate": trunc / n_total,
        "empty": empty, "empty_rate": empty / n_total,
        "n_dropped": dropped, "dropped_rate": dropped / n_total,
        "n_completed": len(rewards_all),
        "insufficient_completed_groups": insufficient,
        "n_kept": sum(sum(g["trainable"]) for g in kept_groups),
        "mean_reward": (sum(rewards_all) / len(rewards_all)) if rewards_all else None,
        "reward_aggregates": reward_aggregates(rollout_records),
        "rollout_records": rollout_records, "group_records": group_records,
        "clip_eps": CLIP_EPS, "kl_coeff": KL_COEFF,
    }
    if not kept_groups:
        info.update({"loss": None, "kl": None, "grad_norm": None,
                     "ref_seconds": 0.0, "backward_seconds": 0.0,
                     "policy_logp_mean": None, "ref_logp_mean": None,
                     "entropy_mean": None, "clip_fraction": None,
                     "rho_mean": None})
        return info
    if hasattr(policy, "config"):
        policy.config.use_cache = False
    flat = []
    for group in kept_groups:
        scale = 1.0 / (len(kept_groups) * sum(group["trainable"]))
        for gen, a, ok in zip(group["ids"], group["advantages"], group["trainable"]):
            if ok:
                flat.append((group["feat"], gen, a, scale))
    flat_feats = [f for f, _, _, _ in flat]
    flat_ids = [g for _, g, _, _ in flat]
    t_ref = time.time()
    with torch.no_grad():
        ref_tokens = _forward_logprobs(ref, processor, flat_feats, flat_ids, device, with_grad=False)
    ref_s = time.time() - t_ref
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    else:
        policy.zero_grad(set_to_none=True)
    t_bwd = time.time()
    loss_total = kl_total = 0.0
    pol_logp_sum = ref_logp_sum = entropy_sum = 0.0
    n_tok = n_clipped = 0
    for i in range(0, len(flat), LOGPROB_MICROBATCH):
        chunk = flat[i : i + LOGPROB_MICROBATCH]
        with dropout_disabled(policy):
            pol_tokens, pol_entropy = _forward_logprobs_chunk(
                policy, processor, [c[0] for c in chunk], [c[1] for c in chunk],
                device, with_grad=True, return_entropy=True,
            )
        chunk_loss = None
        for (_, _, adv_i, scale), pol, ent, ref_tok in zip(
                chunk, pol_tokens, pol_entropy,
                ref_tokens[i : i + LOGPROB_MICROBATCH]):
            if pol.numel() == 0:
                continue
            objective = grpo_token_objective(pol, pol.detach(), adv_i)
            kl_i = mean_schulman_k3(pol, ref_tok)
            term = scale * (-objective.mean() + KL_COEFF * kl_i)
            chunk_loss = term if chunk_loss is None else chunk_loss + term
            kl_total += float(kl_i.detach().item()) / len(flat)
            with torch.no_grad():
                rho = torch.exp(pol.detach() - pol.detach())
                n_clipped += int(((rho < 1 - CLIP_EPS) | (rho > 1 + CLIP_EPS)).sum())
                pol_logp_sum += float(pol.detach().sum())
                ref_logp_sum += float(ref_tok.detach().sum())
                entropy_sum += float(ent.detach().sum())
                n_tok += int(pol.numel())
        if chunk_loss is None:
            continue
        loss_total += float(chunk_loss.detach().item())
        chunk_loss.backward()
    backward_s = time.time() - t_bwd
    info["loss"] = loss_total
    info["kl"] = kl_total
    info["ref_seconds"] = ref_s
    info["backward_seconds"] = backward_s
    info["policy_logp_mean"] = pol_logp_sum / n_tok if n_tok else None
    info["ref_logp_mean"] = ref_logp_sum / n_tok if n_tok else None
    info["entropy_mean"] = entropy_sum / n_tok if n_tok else None
    info["clip_fraction"] = n_clipped / n_tok if n_tok else None
    info["rho_mean"] = 1.0 if n_tok else None
    try:
        info["peak_memory_gb"] = (
            torch.cuda.max_memory_allocated() / (1024 ** 3)
            if torch.cuda.is_available() else None)
    except Exception:
        info["peak_memory_gb"] = None
    info["grad_norm"] = clip_grpo_grad_norm(
        param for param in policy.parameters() if param.requires_grad
    )
    if not (math.isfinite(loss_total) and math.isfinite(info["grad_norm"])
            and math.isfinite(kl_total)):
        bad = [n for n, prm in policy.named_parameters()
               if prm.grad is not None and not torch.isfinite(prm.grad).all()]
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        else:
            policy.zero_grad(set_to_none=True)
        raise RuntimeError(
            f"non-finite GRPO step: loss={loss_total} kl={kl_total} "
            f"grad_norm={info['grad_norm']} mixed={mixed}/{len(chunk_feats)} "
            f"n_kept={info['n_kept']} nonfinite_grad_params={bad[:8]}"
        )
    if do_backward and optimizer is not None:
        optimizer.step()
    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    else:
        policy.zero_grad(set_to_none=True)
    info["step_seconds_inner"] = time.time() - step_t0
    return info

class _StopState:
    flag = False
    reason: str | None = None

def _request_stop(reason: str) -> None:
    _StopState.flag = True
    if not _StopState.reason:
        _StopState.reason = reason
    print(f"PHASE1_STOP_REQUESTED reason={reason}", flush=True)

def _stop_reason() -> str:
    if _StopState.reason:
        return _StopState.reason
    if STOP_FILE.is_file() or os.environ.get("ALIGNMENT_STOP") == "1":
        return "budget_or_external_stop"
    return "none"

def _budget_stop_requested() -> bool:
    """Best-effort budget/external stop. Modal credit is not readable here."""
    try:
        gpu_volume.reload()
    except Exception:
        pass
    if STOP_FILE.is_file():
        return True
    if os.environ.get("ALIGNMENT_STOP") == "1":
        return True
    return False

def _should_stop_new_work() -> bool:
    if _StopState.flag:
        return True
    if _budget_stop_requested():
        _request_stop("budget_or_external_stop")
        return True
    return False

def _install_signal_handlers() -> None:
    def handler(signum, _frame):
        _request_stop(f"signal:{signum}")

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, handler)
        except Exception:
            pass

def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

def _read_manifest() -> dict | None:
    if not MANIFEST_PATH.is_file():
        return None
    try:
        data = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"MANIFEST_UNREADABLE {type(exc).__name__}: {exc}", flush=True)
        return None
    return data if isinstance(data, dict) else None

def _manifest_is_valid(manifest: dict | None) -> bool:
    if not manifest:
        return False
    ckpt = Path(str(manifest.get("latest_checkpoint_path") or ""))
    opt = Path(str(manifest.get("optimizer_path") or ""))
    if not ckpt.is_dir():
        return False
    weights = ckpt / "adapter_model.safetensors"
    if not (weights.is_file() and weights.stat().st_size > 1024):
        return False
    if not opt.is_file():
        return False
    if int(manifest.get("step") or -1) < 0:
        return False
    return True

def _write_manifest(fields: dict) -> dict:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = dict(fields)
    manifest["timestamp"] = _utc_now_iso()
    manifest["launch_gate"] = GRPO_UNLOCK_ENV
    manifest["ckpt_every_steps"] = CKPT_EVERY_STEPS
    manifest["init_adapter"] = str(DPO_ADAPTER)
    manifest["preferred_gpu"] = PREFERRED_GPU
    manifest["seed"] = SEED
    tmp = MANIFEST_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    tmp.replace(MANIFEST_PATH)
    return manifest

def _save_and_push(policy, processor, step: int, *, final: bool) -> dict:
    """HF adapter-only push. Full resume state is written by _save_full_state."""
    from alignment.checkpoints import save, push_model

    tag = "final" if final else f"step_{step}"
    local = OUTPUT_ROOT / "checkpoints" / tag
    save(policy, processor, local)
    gpu_volume.commit()
    rec = {"step": step, "final": final, "local": str(local), "repo_id": None, "error": None}
    try:
        repo_id = push_model(
            local,
            HF_PHASE,
            path_in_repo=None if final else tag,
            commit_message=f"GRPO phase1 {tag}",
        )
        rec["repo_id"] = repo_id
        print(f"HF_PUSH {tag} repo={repo_id}", flush=True)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        print(f"HF_PUSH_ERROR {tag} {rec['error']}", flush=True)
    return rec

def _save_full_state(
    policy,
    processor,
    optimizer,
    *,
    step: int,
    n_prompts_done: int,
    consumed_ids: list,
    ordered_ids: list,
    group_size: int,
    prompt_batch: int,
    generate_batch: int,
    reason: str,
    final: bool,
    probe: dict | None = None,
    hf_push: bool = True,
    provenance: dict | None = None,
) -> dict:
    """Write policy/adapter + optimizer to the volume, then update the resume manifest.

    Volume commit happens before any Hugging Face upload. The HF push is
    adapter-only and is not sufficient to resume; the optimizer lives only
    on alignment-gpu.
    """
    from alignment.checkpoints import save

    tag = "final" if final else f"step_{step}"
    ckpt_dir = FULL_CKPT_ROOT / tag
    adapter_dir = ckpt_dir / "adapter"
    opt_path = ckpt_dir / "optimizer.pt"
    import shutil

    tmp_dir = FULL_CKPT_ROOT / f"{tag}.tmp-{step}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    (tmp_dir / "adapter").mkdir(parents=True, exist_ok=True)
    save(policy, processor, tmp_dir / "adapter")
    import torch

    try:
        cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    except Exception:
        cuda_rng = None
    torch.save(
        {
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "step": step,
            "n_prompts_done": n_prompts_done,
            "group_size": group_size,
            "prompt_batch": prompt_batch,
            "lr": LR,
            "seed": SEED,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": cuda_rng,
            "provenance": provenance,
        },
        tmp_dir / "optimizer.pt",
    )
    weights = tmp_dir / "adapter" / "adapter_model.safetensors"
    if not (weights.is_file() and weights.stat().st_size > 1024):
        raise RuntimeError(f"checkpoint save produced no adapter weights at {weights}")
    prev_dir = FULL_CKPT_ROOT / f"{tag}.prev"
    if prev_dir.exists():
        shutil.rmtree(prev_dir)
    if ckpt_dir.exists():
        ckpt_dir.rename(prev_dir)
    tmp_dir.rename(ckpt_dir)
    rec = {
        "latest_checkpoint_path": str(adapter_dir),
        "full_checkpoint_dir": str(ckpt_dir),
        "optimizer_path": str(opt_path),
        "step": step,
        "n_prompts_done": n_prompts_done,
        "group_size": group_size,
        "prompt_batch": prompt_batch,
        "generate_batch": generate_batch,
        "consumed_ids": list(consumed_ids),
        "ordered_ids": list(ordered_ids),
        "reason": reason,
        "final": final,
        "resumable": True,
        "probe": probe,
        "hf_push": None,
        "provenance": provenance,
        "run_id": (provenance or {}).get("run_id"),
        "config": (provenance or {}).get("config"),
    }
    _write_manifest(rec)
    gpu_volume.commit()
    print(
        f"FULL_SAVE tag={tag} step={step} n_prompts_done={n_prompts_done} "
        f"adapter={adapter_dir} optimizer={opt_path} reason={reason}",
        flush=True,
    )
    if hf_push:
        rec["hf_push"] = _save_and_push(policy, processor, step, final=final)
        rec["hf_repo_id"] = (rec["hf_push"] or {}).get("repo_id")
        _write_manifest(rec)
        gpu_volume.commit()
    return rec

@app.function(
    image=train_image,
    gpu=PREFERRED_GPU,
    timeout=4800,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_GPU_MOUNTS,
    memory=65536,
    cpu=4,
)
def run_phase1(unlock: bool = False, lr: float | None = None,
               max_wall_seconds: float | None = None,
               prompt_batch_arg: int = DEFAULT_PROMPT_BATCH,
               grad_ckpt: bool = False,
               max_steps: int | None = None,
               git_commit: str | None = None,
               git_dirty: bool | None = None,
               group_size_arg: int | None = None) -> dict:
    """max_steps: stop cleanly after this many NEW steps this launch
    (checkpointed per step), so training can run 1-2 batches at a time
    and resume from the manifest on the next launch."""
    global LR, MAX_WALL_SECONDS
    if lr is not None:
        LR = float(lr)
    if max_wall_seconds is not None:
        MAX_WALL_SECONDS = float(max_wall_seconds)
    if not unlock and os.environ.get(GRPO_UNLOCK_ENV) != "1":
        raise RuntimeError(
            "GRPO phase 1 is held. "
            f"{GRPO_UNLOCK_ENV} is unset, so this process will not take a train step. "
            "The 1 Dec 2026 credit deadline is not the hold and is not checked."
        )
    _boot()
    import torch

    run_id = (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
              + "-" + uuid.uuid4().hex[:8])
    git_commit = git_commit or os.environ.get("ALIGNMENT_GIT_COMMIT")
    print(f"PHASE1_RUN run_id={run_id} git_commit={git_commit} "
          f"git_dirty={git_dirty}", flush=True)

    _install_signal_handlers()
    torch.manual_seed(SEED)
    started = time.time()
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    logger = GpuUtilLogger(OUTPUT_ROOT / "gpu_util.jsonl", run_id=run_id)
    logger.start()
    device = torch.device("cuda")
    print(
        f"PHASE1 GPU {torch.cuda.get_device_name(0)} ckpt_every={CKPT_EVERY_STEPS}",
        flush=True,
    )
    if PREFERRED_GPU != "B300":
        raise RuntimeError("phase 1 is B300 only; A100 fallback is disabled")

    metrics = None
    if PROBE_METRICS.is_file():
        metrics = json.loads(PROBE_METRICS.read_text(encoding="utf-8"))
    if group_size_arg:
        group_size = int(group_size_arg)
        group_note = {"reason": "explicit_operator_choice", "chosen": group_size,
                      "note": "probes failed 2026-12-01, not rerun; G fixed by operator"}
    else:
        group_size, group_note = choose_group_size(metrics)
    print("PHASE1_GROUP", json.dumps(group_note, default=str), flush=True)

    rows = build_phase_rows()
    ordered_ids = [r.get("id") for r in rows]
    if any(i is None for i in ordered_ids) or len(set(ordered_ids)) != len(ordered_ids):
        raise RuntimeError("phase-1 prompt ids must be unique and non-null for resume")
    manifest = _read_manifest()
    resuming = _manifest_is_valid(manifest)
    if manifest and not resuming:
        print("MANIFEST_PRESENT_BUT_INVALID; starting from /output/dpo", flush=True)

    policy_adapter = DPO_ADAPTER
    resume_step = 0
    consumed_ids: list = []
    consumed_set: set = set()
    prompt_batch = None
    probe = None
    policy = processor = ref = optimizer = None
    generate_batch = 0
    steps = 0
    hist: list = []
    saves: list = []
    load_notes: dict = {}
    run_config: dict = {}
    provenance: dict | None = None
    skipped_rows: list = []
    stop_reason_final = None
    if resuming:
        policy_adapter = Path(manifest["latest_checkpoint_path"])
        resume_step = int(manifest["step"])
        consumed_ids = list(manifest.get("consumed_ids") or [])
        if manifest.get("prompt_batch"):
            prompt_batch = int(manifest["prompt_batch"])
        if manifest.get("group_size"):
            group_size = int(manifest["group_size"])
            group_note = {"reason": "resumed_from_manifest", "chosen": group_size, "prior": group_note}
        probe = manifest.get("probe")
        print(
            f"RESUME_FROM_MANIFEST step={resume_step} n_prompts_done={manifest.get('n_prompts_done')} "
            f"adapter={policy_adapter} optimizer={manifest.get('optimizer_path')} "
            f"prompt_batch={prompt_batch} group_size={group_size}",
            flush=True,
        )

    if resuming and len(set(consumed_ids) & set(ordered_ids)) >= len(ordered_ids):
        print("RESUME all prompts already consumed; exiting before model load", flush=True)
        logger.stop()
        return {"steps": resume_step, "n_prompts_done": len(consumed_ids),
                "stop_reason": "already_complete", "resumed": True}
    processor, policy, ref, load_notes = _load_policy_and_ref(
        device, policy_adapter=policy_adapter, grad_ckpt=grad_ckpt)
    print("LOAD", json.dumps(load_notes, default=str), flush=True)

    t_tok = time.time()
    feats = []
    skipped_rows = []
    for row in rows:
        try:
            feats.append(_tokenize_row(processor, row, protocol_on=bool(row.get("protocol_on")), data_root=LOCKED_ROOT))
        except FileNotFoundError as exc:
            print(f"PHASE1 skip {row.get('id')}: {exc}", flush=True)
            skipped_rows.append({"prompt_id": row.get("id"),
                                 "cse3_id": row.get("cse3_id"),
                                 "arm": row.get("_arm"),
                                 "error": f"{type(exc).__name__}: {exc}"})
    if skipped_rows:
        _append_jsonl(OUTPUT_ROOT / "phase1_skipped.jsonl",
                      [{"run_id": run_id, "timestamp": _utc_now_iso(), **r}
                       for r in skipped_rows])
        gpu_volume.commit()
    print(f"PHASE1 tokenized {len(feats)} / {len(rows)} in {time.time()-t_tok:.1f}s", flush=True)
    if len(feats) < 8 and not resuming:
        raise RuntimeError(f"too few tokenized phase-1 rows: {len(feats)}")

    consumed_set = set(consumed_ids)
    if consumed_set:
        before = len(feats)
        feats = [f for f in feats if f.get("id") not in consumed_set]
        print(f"RESUME skip consumed prompts {before - len(feats)} remaining={len(feats)}", flush=True)

    optimizer = torch.optim.AdamW((p for p in policy.parameters() if p.requires_grad), lr=LR, weight_decay=0.0)
    if resuming:
        opt_path = Path(manifest["optimizer_path"])
        blob = torch.load(opt_path, map_location=device, weights_only=False)
        saved_lr = blob.get("lr")
        if saved_lr is not None and float(saved_lr) != float(LR):
            print(f"RESUME LR mismatch saved={saved_lr} requested={LR}; using requested", flush=True)
        if blob.get("optimizer") is not None:
            optimizer.load_state_dict(blob["optimizer"])
            print(f"RESUME optimizer loaded from {opt_path}", flush=True)
        if blob.get("torch_rng_state") is not None:
            try:
                torch.set_rng_state(blob["torch_rng_state"])
                if blob.get("cuda_rng_state_all") is not None and torch.cuda.is_available():
                    torch.cuda.set_rng_state_all(blob["cuda_rng_state_all"])
                print("RESUME RNG state restored", flush=True)
            except Exception as exc:
                print(f"RESUME RNG restore failed: {exc}", flush=True)
        else:
            print("RESUME optimizer state missing in file; continuing with a fresh optimizer", flush=True)

    if prompt_batch is None:
        prompt_batch = int(prompt_batch_arg)
        print(f"PHASE1 fixed prompt_batch={prompt_batch} (no in-phase probe)", flush=True)
    else:
        print(f"RESUME using saved prompt_batch={prompt_batch}", flush=True)

    generate_batch = int(prompt_batch) * int(group_size)
    run_config = _run_config(
        run_id=run_id, group_size=group_size, prompt_batch=prompt_batch,
        grad_ckpt=grad_ckpt, max_steps=max_steps, git_commit=git_commit,
        git_dirty=git_dirty, resumed_from_step=resume_step)
    run_config["skipped_rows"] = skipped_rows
    run_config["load"] = load_notes
    run_config["group_note"] = group_note
    provenance = {"run_id": run_id, "git_commit": git_commit,
                  "git_dirty": git_dirty, "config": run_config}
    (OUTPUT_ROOT / "run_config.json").write_text(
        json.dumps(run_config, indent=2, default=str), encoding="utf-8")
    (OUTPUT_ROOT / f"run_config_{run_id}.json").write_text(
        json.dumps(run_config, indent=2, default=str), encoding="utf-8")
    _append_jsonl(OUTPUT_ROOT / "launches.jsonl",
                  [{"run_id": run_id, "timestamp": _utc_now_iso(),
                    "git_commit": git_commit, "resumed": resuming,
                    "resumed_from_step": resume_step, "lr": LR,
                    "max_steps": max_steps}])
    gpu_volume.commit()
    print("PHASE1_CONFIG", json.dumps(run_config, default=str), flush=True)
    steps = resume_step
    hist = []
    pushes = []
    saves = []
    n_steps_left = (len(feats) + prompt_batch - 1) // prompt_batch if feats else 0
    print(
        f"PHASE1_TRAIN start remaining_prompts={len(feats)} prompt_batch={prompt_batch} "
        f"group={group_size} generate_batch={generate_batch} steps_left={n_steps_left} "
        f"already_steps={steps}",
        flush=True,
    )

    stop_reason_final = None
    est_step_seconds = 600.0
    steps_path = OUTPUT_ROOT / "phase1_steps.jsonl"
    steps_this_launch = 0
    try:
        for start in range(0, len(feats), prompt_batch):
            if max_steps is not None and steps_this_launch >= int(max_steps):
                stop_reason_final = f"max_steps:{max_steps}"
                print(f"PHASE1 stop: max_steps={max_steps} reached; "
                      f"resume on next launch", flush=True)
                break
            elapsed = time.time() - started
            if elapsed + est_step_seconds > MAX_WALL_SECONDS:
                stop_reason_final = "wall_budget"
                print(f"PHASE1 stop: elapsed {elapsed:.0f}s + est step "
                      f"{est_step_seconds:.0f}s would exceed wall {MAX_WALL_SECONDS}s", flush=True)
                break
            if _should_stop_new_work():
                stop_reason_final = _stop_reason()
                print(
                    f"PHASE1 stop, not starting a new train step reason={stop_reason_final}",
                    flush=True,
                )
                break
            chunk = feats[start : start + prompt_batch]
            t0 = time.time()
            info = _one_step(policy, ref, processor, device, chunk, group_size,
                             do_backward=True, optimizer=optimizer,
                             step=steps + 1, run_id=run_id)
            steps += 1
            steps_this_launch += 1
            for feat in chunk:
                cid = feat.get("id")
                if cid is not None and cid not in consumed_set:
                    consumed_ids.append(cid)
                    consumed_set.add(cid)
            rollout_records = info.pop("rollout_records", [])
            group_records = info.pop("group_records", [])
            _append_jsonl(OUTPUT_ROOT / "phase1_rollouts.jsonl", rollout_records)
            _append_jsonl(OUTPUT_ROOT / "phase1_groups.jsonl", group_records)
            gpu_volume.commit()
            rec = {"step": steps, "run_id": run_id,
                   "timestamp": _utc_now_iso(),
                   "seconds": time.time() - t0, **info,
                   "prompt_batch": len(chunk),
                   "cumulative_prompts_done": len(consumed_ids),
                   "lr": LR}
            est_step_seconds = max(est_step_seconds if steps == resume_step + 1 else 0,
                                   rec["seconds"] * 1.25)
            hist.append(rec)
            print("PHASE1_STEP", json.dumps(rec, default=str), flush=True)
            save_seconds = 0.0
            if steps % CKPT_EVERY_STEPS == 0:
                t_save = time.time()
                saves.append(
                    _save_full_state(
                        policy,
                        processor,
                        optimizer,
                        step=steps,
                        n_prompts_done=len(consumed_ids),
                        consumed_ids=consumed_ids,
                        ordered_ids=ordered_ids,
                        group_size=group_size,
                        prompt_batch=prompt_batch,
                        generate_batch=generate_batch,
                        reason=f"periodic_every_{CKPT_EVERY_STEPS}",
                        final=False,
                        probe=probe,
                        hf_push=False,
                        provenance=provenance,
                    )
                )
                save_seconds = time.time() - t_save
            rec["save_seconds"] = save_seconds
            rec["total_seconds_with_save"] = rec["seconds"] + save_seconds
            _append_jsonl(steps_path, [rec])
            gpu_volume.commit()
        else:
            stop_reason_final = stop_reason_final or "completed"
    except Exception as exc:
        stop_reason_final = f"error:{type(exc).__name__}"
        print(f"PHASE1_ERROR {type(exc).__name__}: {exc}", flush=True)
        try:
            _append_jsonl(OUTPUT_ROOT / "phase1_failures.jsonl", [{
                "run_id": run_id, "timestamp": _utc_now_iso(),
                "step_attempted": steps + 1, "steps_completed": steps,
                "n_prompts_done": len(consumed_ids),
                "error_type": type(exc).__name__, "error": str(exc),
                "traceback": traceback.format_exc(),
            }])
            gpu_volume.commit()
        except Exception:
            pass
        raise
    finally:
        try:
            if stop_reason_final and stop_reason_final.startswith("error:"):
                print(f"FINAL_FULL_SAVE skipped after {stop_reason_final}; "
                      f"last per-step checkpoint stands", flush=True)
            elif policy is None or optimizer is None:
                print("FINAL_FULL_SAVE skipped: policy/optimizer not initialized", flush=True)
            else:
                is_complete = set(consumed_ids) >= set(ordered_ids)
                saves.append(
                _save_full_state(
                    policy,
                    processor,
                    optimizer,
                    step=steps,
                    n_prompts_done=len(consumed_ids),
                    consumed_ids=consumed_ids,
                    ordered_ids=ordered_ids,
                    group_size=group_size,
                    prompt_batch=int(prompt_batch or 0),
                    generate_batch=int(generate_batch or 0),
                    reason=stop_reason_final or _stop_reason() or "final",
                    final=is_complete,
                    probe=probe,
                    hf_push=True,
                    provenance=provenance,
                )
            )
        except Exception as exc:
            print(f"FINAL_FULL_SAVE_ERROR {type(exc).__name__}: {exc}", flush=True)
        try:
            logger.stop()
        except Exception:
            pass
        try:
            gpu_volume.commit()
        except Exception:
            pass

    util_vals = [s.get("util_gpu") for s in logger.samples if isinstance(s.get("util_gpu"), (int, float))]
    summary = {
        "run_id": run_id, "config": run_config,
        "skipped_rows": skipped_rows,
        "n_prompts": len(ordered_ids),
        "n_prompts_done": len(consumed_ids),
        "resumed_from_step": resume_step if resuming else 0,
        "group_size": group_size,
        "group_note": group_note,
        "prompt_batch": prompt_batch,
        "generate_batch": generate_batch,
        "steps": steps,
        "seconds": time.time() - started,
        "probe": probe,
        "mean_gpu_util": (sum(util_vals) / len(util_vals)) if util_vals else None,
        "max_gpu_util": max(util_vals) if util_vals else None,
        "saves": saves,
        "load": load_notes,
        "last_steps": hist[-5:],
        "usd_est": (time.time() - started) * B300_USD_PER_SEC,
        "stop_reason": stop_reason_final or _stop_reason(), "seed": SEED, "lr": LR,
        "manifest": str(MANIFEST_PATH),
        "resumed": resuming,
    }
    (OUTPUT_ROOT / f"phase1_summary_{run_id}.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (OUTPUT_ROOT / "phase1_summary.json").write_text(
        json.dumps(summary, indent=2, default=str), encoding="utf-8")
    gpu_volume.commit()
    print(
        "PHASE1_DONE",
        json.dumps({k: summary[k] for k in summary if k not in {"probe", "saves", "last_steps", "load", "group_note"}}, default=str),
        flush=True,
    )
    return summary

@app.local_entrypoint()
def main() -> None:
    if os.environ.get(GRPO_UNLOCK_ENV) != "1":
        raise SystemExit(
            "GRPO phase 1 is held. Refusing to request a GPU. "
            f"{GRPO_UNLOCK_ENV} is unset. "
            "The 1 Dec 2026 credit deadline is not the hold."
        )
    print("launching run_phase1 on 1xB300 (detached client should use --detach)", flush=True)
    git_commit = git_dirty = None
    try:
        git_commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, timeout=10).strip()
        git_dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], text=True, timeout=10).strip())
    except Exception as exc:
        print(f"git provenance unavailable: {exc}", flush=True)
    rec = run_phase1.remote(
        git_commit=git_commit, git_dirty=git_dirty,
        unlock=True,
        lr=float(os.environ["ALIGNMENT_GRPO_LR"]) if os.environ.get("ALIGNMENT_GRPO_LR") else None,
        max_wall_seconds=float(os.environ["ALIGNMENT_MAX_WALL_SECONDS"]) if os.environ.get("ALIGNMENT_MAX_WALL_SECONDS") else None,
        prompt_batch_arg=int(os.environ.get("ALIGNMENT_PROMPT_BATCH", DEFAULT_PROMPT_BATCH)),
        grad_ckpt=os.environ.get("ALIGNMENT_GRAD_CKPT") == "1",
        max_steps=int(os.environ["ALIGNMENT_MAX_STEPS"]) if os.environ.get("ALIGNMENT_MAX_STEPS") else None,
        group_size_arg=int(os.environ["ALIGNMENT_GROUP_SIZE"]) if os.environ.get("ALIGNMENT_GROUP_SIZE") else None,
    )
    print(json.dumps({k: rec[k] for k in rec if k not in {"probe", "saves", "last_steps", "load", "group_note"}}, default=str))

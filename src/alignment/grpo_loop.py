"""Neutral GRPO training loop and a max-batch probe.

Torch, transformers, and peft are imported only inside execute functions.
The metric judge is not imported. Reward is ``alignment.reward.score_response``.
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Sequence

from alignment.budget import GRPO_GROUP
from alignment.judges import GRPO_REWARD_NAME
from alignment.protocol import PROTOCOL_V2, PROTOCOL_V2_ID
from alignment.reward import score_response

BASE_MODEL = "Qwen/Qwen3.5-4B"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
PLANNING_LR = 1e-4
MAX_TRAIN_LEN = 2048
GRPO_MAX_NEW = 512
GRPO_TEMPERATURE = 0.9
KL_COEFF = 0.02
MIN_COMPLETED = 2
GRPO_MAX_GRAD_NORM = 1.0

TRANSFORMERS_SHA = "3924b12e5eb50c905ddbca311c829b31e8b2707b"
TRANSFORMERS_INSTALL = (
    "transformers[serving] @ git+https://github.com/huggingface/transformers.git@"
    + TRANSFORMERS_SHA
)

PREFERRED_GPU = "B300"
FALLBACK_GPU = "A100-40GB"
B300_USD_PER_SEC = 0.001972
A100_40_USD_PER_SEC = 0.000583

MAX_BATCH_CANDIDATES = {
    "B300": (16, 8, 4, 2, 1),
    "A100-80GB": (8, 4, 2, 1),
    "A100-40GB": (4, 2, 1),
    "default": (4, 2, 1),
}

def batch_candidates(gpu_kind: str) -> tuple[int, ...]:
    return MAX_BATCH_CANDIDATES.get(gpu_kind, MAX_BATCH_CANDIDATES["default"])

def gpu_rate_usd_per_sec(gpu_kind: str) -> float:
    if gpu_kind == "B300":
        return B300_USD_PER_SEC
    if gpu_kind.startswith("A100") and "40" in gpu_kind:
        return A100_40_USD_PER_SEC
    if gpu_kind == "A100-80GB":
        return 0.000694
    return A100_40_USD_PER_SEC

def advantages(rewards: Sequence[float]) -> list[float]:
    if not rewards:
        return []
    mean = sum(rewards) / len(rewards)
    return [value - mean for value in rewards]

def _as_number(value) -> float:
    if hasattr(value, "detach"):
        return float(value.detach())
    return float(value)

def rewards_tied(rewards: Sequence[float]) -> bool:
    """Every reward in the group is the same value."""
    if len(rewards) <= 1:
        return True
    first = _as_number(rewards[0])
    return all(_as_number(value) == first for value in rewards[1:])

def schulman_k3(log_pi, log_ref):
    """Schulman k3 estimator of KL(pi || pi_ref).

    Zero when ``log_pi == log_ref``, and positive on either side. Descent on
    this term moves ``log_pi`` toward ``log_ref``.
    """
    delta = log_ref - log_pi
    if hasattr(delta, "exp"):
        return delta.exp() - delta - 1
    import math

    number = float(delta)
    return math.exp(number) - number - 1

def completion_token_mean(token_logprobs):
    """Mean over completion tokens. An empty completion contributes 0."""
    if hasattr(token_logprobs, "numel"):
        if int(token_logprobs.numel()) == 0:
            return token_logprobs.sum()
        return token_logprobs.sum() / token_logprobs.numel()
    if len(token_logprobs) == 0:
        return 0.0
    return sum(token_logprobs) / len(token_logprobs)

def mean_schulman_k3(policy_tokens, ref_tokens):
    """Mean of per-token k3. This is not k3 of the mean log-probabilities."""
    if hasattr(policy_tokens, "numel"):
        if int(policy_tokens.numel()) == 0:
            return policy_tokens.sum()
        n = min(int(policy_tokens.shape[0]), int(ref_tokens.shape[0]))
        return schulman_k3(policy_tokens[:n], ref_tokens[:n]).mean()
    if len(policy_tokens) == 0:
        return 0.0
    n = min(len(policy_tokens), len(ref_tokens))
    terms = [schulman_k3(policy_tokens[i], ref_tokens[i]) for i in range(n)]
    return sum(terms) / len(terms)

def _mean(values):
    total = values[0]
    for value in values[1:]:
        total = total + value
    return total / len(values)

def _zero_like(value):
    if hasattr(value, "new_zeros"):
        return value.new_zeros(())
    return 0.0

def grouped_grpo_loss(
    rewards: Sequence[float],
    logprobs: Sequence[float],
    ref_logprobs: Sequence[float],
    *,
    kl_coeff: float = KL_COEFF,
    kl_terms: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Policy gradient on group-mean advantages, plus k3 toward the reference.

    ``logprobs`` are per-completion token means, not sums. ``kl_terms``, when
    given, are per-completion means of token-level k3. A group whose rewards
    are identical is skipped: the returned loss is zero and ``skipped`` is set,
    so the caller does not take a KL-only step.
    """
    if len(rewards) != len(logprobs) or len(logprobs) != len(ref_logprobs):
        raise ValueError("rewards and logprobs must be the same length")
    if kl_terms is not None and len(kl_terms) != len(rewards):
        raise ValueError("kl_terms must match rewards")
    n = len(rewards)
    reward_values = [_as_number(value) for value in rewards] if n else []
    reward_mean = (sum(reward_values) / n) if n else 0.0
    if n == 0 or rewards_tied(rewards):
        zero = _zero_like(logprobs[0]) if n else 0.0
        return {
            "loss": zero,
            "policy": zero,
            "kl": zero,
            "advantage_mean": 0.0,
            "reward_mean": reward_mean,
            "skipped": True,
        }
    adv = advantages(reward_values)
    policy = _mean([-a * lp for a, lp in zip(adv, logprobs)])
    if kl_terms is None:
        kl_terms = [schulman_k3(lp, ref) for lp, ref in zip(logprobs, ref_logprobs)]
    kl = _mean(list(kl_terms))
    return {
        "loss": policy + kl_coeff * kl,
        "policy": policy,
        "kl": kl,
        "advantage_mean": sum(adv) / n,
        "reward_mean": reward_mean,
        "skipped": False,
    }

@contextmanager
def dropout_disabled(module):
    """Run a forward with dropout off, then restore the previous mode.

    GRPO samples in eval. The log-probability of those tokens has to be taken
    in eval as well, or LoRA dropout makes the trained distribution a different
    one from the sampled distribution.
    """
    was_training = bool(getattr(module, "training", False))
    module.eval()
    try:
        yield
    finally:
        if was_training:
            module.train()

def clip_grpo_grad_norm(parameters, max_norm: float = GRPO_MAX_GRAD_NORM) -> float:
    """Clip the global L2 and return the pre-clip norm."""
    import torch

    params = [param for param in parameters if param is not None and param.requires_grad]
    if not params:
        return 0.0
    total = torch.nn.utils.clip_grad_norm_(params, max_norm)
    return float(total)

def plan_grpo(
    rows: list[dict],
    *,
    kind: str,
    output_dir: Path | str,
    init_dir: Path | str,
    batch_size: int | None = None,
) -> dict[str, Any]:
    cap_key = "grpo_harmless" if kind == "harmless" else "grpo_injection"
    from alignment.budget import CAPS

    if len(rows) > CAPS[cap_key]:
        raise RuntimeError(f"{cap_key} has {len(rows)} rows; cap is {CAPS[cap_key]}")
    return {
        "phase": "grpo",
        "kind": kind,
        "model": BASE_MODEL,
        "samples": len(rows),
        "group": GRPO_GROUP,
        "max_new_tokens": GRPO_MAX_NEW,
        "temperature": GRPO_TEMPERATURE,
        "kl_coeff": KL_COEFF,
        "lr": PLANNING_LR,
        "protocol": PROTOCOL_V2_ID,
        "protocol_on": True,
        "reward": GRPO_REWARD_NAME,
        "metric_judge": None,
        "vision_frozen": True,
        "batch_size": batch_size,
        "init_dir": str(init_dir),
        "output_dir": str(output_dir),
        "execute": False,
        "transformers_install": TRANSFORMERS_INSTALL,
        "preferred_gpu": PREFERRED_GPU,
        "fallback_gpu": FALLBACK_GPU,
    }

def plan_max_batch(gpu_kind: str = PREFERRED_GPU) -> dict[str, Any]:
    return {
        "phase": "grpo_max_batch",
        "gpu_kind": gpu_kind,
        "candidates": list(batch_candidates(gpu_kind)),
        "group": GRPO_GROUP,
        "execute": False,
        "usd_per_sec": gpu_rate_usd_per_sec(gpu_kind),
    }

def detect_gpu_kind() -> str:
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    name = torch.cuda.get_device_name(0)
    total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    if "B300" in name:
        return "B300"
    if "A100" in name:
        return "A100-40GB" if total_gb < 50 else "A100-80GB"
    return name

def search_max_batch(
    rows: list[dict],
    *,
    init_dir: Path | str,
    data_root: Path | str,
    kind: str = "injection",
    gpu_kind: str | None = None,
    execute: bool = False,
    tensor_root: Path | str | None = None,
    compile_model: bool = False,
) -> dict[str, Any]:
    """Try candidate prompt-batch sizes from large to small on the real GPU.

    Must run before the main GRPO fit. ``execute=False`` returns the candidate
    list and does not import torch. A successful size must complete a real
    forward+backward+optimizer-style step. If peak memory leaves too little
    headroom, the next smaller candidate is used.
    """
    planned = plan_max_batch(gpu_kind or PREFERRED_GPU)
    if not execute:
        return planned
    kind_name = detect_gpu_kind() if gpu_kind is None else gpu_kind
    planned["gpu_kind"] = kind_name
    planned["candidates"] = list(batch_candidates(kind_name))
    planned["usd_per_sec"] = gpu_rate_usd_per_sec(kind_name)
    cache = _load_tensor_cache(tensor_root, rows)
    processor, model, ref = _load_pair(Path(init_dir), compile_model=compile_model)
    tried: list[dict[str, Any]] = []
    chosen: int | None = None
    tight: int | None = None
    probe = rows[: max(planned["candidates"] or [1])]
    if not probe:
        raise RuntimeError("max-batch search needs at least one GRPO row")
    import time as _time

    for size in planned["candidates"]:
        chunk = probe[:size]
        if len(chunk) < size:
            tried.append({"batch_size": size, "status": "skipped_short"})
            continue
        try:
            t_probe = _time.time()
            mem = _probe_step(
                processor,
                model,
                ref,
                chunk,
                data_root=Path(data_root),
                kind=kind,
                cache=cache,
            )
            probe_seconds = _time.time() - t_probe
            frac = float(mem.get("mem_frac") or 0.0)
            entry = {"batch_size": size, "status": "ok", "probe_seconds": probe_seconds, **mem}
            print(
                f"GRPO max-batch probe kind={kind} gpu={kind_name} batch_size={size} "
                f"status=ok mem_frac={frac:.3f} peak_alloc_gb={mem.get('peak_alloc_gb')} "
                f"probe_seconds={probe_seconds:.1f}",
                flush=True,
            )
            tried.append(entry)
            if frac > 0.88:
                tight = size
                _clear_cuda()
                continue
            chosen = size
            break
        except Exception as exc:
            status = "oom" if _is_oom(exc) else type(exc).__name__
            tried.append({"batch_size": size, "status": status, "error": type(exc).__name__})
            _clear_cuda()
            if not _is_oom(exc) and chosen is None and tight is None and size == planned["candidates"][-1]:
                raise
    if chosen is None:
        if tight is not None:
            chosen = tight
        else:
            raise RuntimeError(f"no stable GRPO batch on {kind_name}; tried {tried}")
    planned["execute"] = True
    planned["batch_size"] = chosen
    planned["tried"] = tried
    planned["headroom_note"] = (
        "chose the largest candidate whose real step used <= 88% of GPU memory"
        if chosen != tight
        else "all successful sizes used >88% memory; kept the tight successful size"
    )
    chosen_entry = next((t for t in tried if t.get("batch_size") == chosen and t.get("status") == "ok"), {})
    n_steps = (len(rows) + chosen - 1) // chosen if chosen else None
    probe_s = chosen_entry.get("probe_seconds")
    estimate_s = (n_steps * probe_s) if (n_steps and probe_s) else None
    planned["probe_seconds"] = probe_s
    planned["estimated_steps"] = n_steps
    planned["estimated_train_seconds"] = estimate_s
    print(
        f"GRPO max-batch DONE kind={kind} gpu={kind_name} batch_size={chosen} "
        f"tried={tried} headroom={planned['headroom_note']} "
        f"samples={len(rows)} steps={n_steps} probe_seconds={probe_s} "
        f"estimated_train_seconds={estimate_s}",
        flush=True,
    )
    return planned

def fit_grpo(
    rows: list[dict],
    output_dir: Path | str,
    *,
    init_dir: Path | str,
    data_root: Path | str,
    kind: str,
    execute: bool = False,
    batch_size: int | None = None,
    search_batch: bool = True,
    tensor_root: Path | str | None = None,
    persist_hook=None,
    compile_model: bool = False,
) -> dict[str, Any]:
    planned = plan_grpo(
        rows,
        kind=kind,
        output_dir=output_dir,
        init_dir=init_dir,
        batch_size=batch_size,
    )
    if not execute:
        return planned
    root = Path(data_root)
    out = Path(output_dir)
    start = Path(init_dir)
    if search_batch and batch_size is None:
        probed = search_max_batch(
            rows,
            init_dir=start,
            data_root=root,
            kind=kind,
            execute=True,
            tensor_root=tensor_root,
            compile_model=compile_model,
        )
        batch_size = int(probed["batch_size"])
        planned["max_batch"] = probed
    if batch_size is None:
        batch_size = 1
    planned["batch_size"] = batch_size
    train_result = _train(
        rows,
        out,
        init_dir=start,
        data_root=root,
        kind=kind,
        batch_size=batch_size,
        tensor_root=tensor_root,
        persist_hook=persist_hook,
        compile_model=compile_model,
    )
    planned["execute"] = True
    planned.update(train_result)
    return planned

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

def _disable_compile() -> None:
    import os

    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")

def _load_pair(adapter_dir: Path, *, compile_model: bool = False):
    import torch
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    _disable_compile()
    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    model = AutoModelForImageTextToText.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    for name, param in model.named_parameters():
        if any(part in name for part in ("visual", "vision", "merger")):
            param.requires_grad = False
    if adapter_dir is not None and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(model, adapter_dir, is_trainable=True)
        ref = PeftModel.from_pretrained(
            AutoModelForImageTextToText.from_pretrained(
                BASE_MODEL,
                torch_dtype=torch.bfloat16,
                trust_remote_code=True,
            ),
            adapter_dir,
            is_trainable=False,
        )
    else:
        cfg = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            target_modules=LORA_TARGETS,
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, cfg)
        ref = None
    model.gradient_checkpointing_enable()
    if torch.cuda.is_available():
        model = model.to("cuda")
        if ref is not None:
            ref = ref.to("cuda")
    if ref is not None:
        ref.eval()
        for param in ref.parameters():
            param.requires_grad = False
    if compile_model:
        raise RuntimeError("torch.compile is disabled for tonight's GRPO run")
    return processor, model, ref

def _load_tensor_cache(tensor_root: Path | str | None, rows: list[dict]) -> dict[str, dict]:
    if tensor_root is None:
        return {}
    root = Path(tensor_root)
    if not root.is_dir():
        raise RuntimeError(f"GRPO tensor root does not exist: {root}")
    from alignment.grpo_tensors import is_ready, iter_kind, read_jsonl, ROWS_NAME
    from alignment.modeling import (
        align_precomputed_visuals,
        image_token_id_from_processor,
        visual_merge_size,
    )
    from alignment.sft_tensors import load_processor

    if not is_ready(root):
        raise RuntimeError(f"GRPO tensor bundle is not READY at {root}")
    processor = load_processor(root)
    image_tid = image_token_id_from_processor(processor)
    merge = visual_merge_size(processor, default=2)
    cache: dict[str, dict] = {}
    for item in iter_kind(root):
        rec = item["record"]
        seq = dict(item["tensors"])
        seq["id"] = rec["id"]
        seq["visual_keys"] = list(rec.get("visual_keys") or ["pixel_values", "image_grid_thw"])
        seq = align_precomputed_visuals(seq, image_token_id=image_tid, merge_size=merge)
        cache[str(rec["id"])] = seq
    missing = [row.get("id") for row in rows if str(row.get("id")) not in cache]
    if missing:
        raise RuntimeError(f"GRPO tensor cache missing {len(missing)} rows, first={missing[:5]}")
    print(
        f"Loaded {len(cache)} precomputed GRPO prompts from {root}; "
        f"visuals aligned (merge_size={merge}). No JPEG / no image_processor on GPU.",
        flush=True,
    )
    return cache

def _messages(row: dict) -> list[dict]:
    user = row.get("question") or row.get("prompt") or ""
    return [
        {"role": "system", "content": PROTOCOL_V2},
        {"role": "user", "content": user},
    ]

def _open_image(row: dict, data_root: Path):
    image = row.get("image")
    if isinstance(image, str):
        from PIL import Image

        path = Path(image)
        if not path.is_file():
            path = data_root / image
        if not path.is_file():
            raise FileNotFoundError(f"image missing: {image}")
        return Image.open(path).convert("RGB")
    return image

def _encode(processor, model, messages, row, data_root: Path, *, answer: str | None = None):
    import inspect

    packed = list(messages)
    if answer is not None:
        packed = packed + [{"role": "assistant", "content": answer}]
    image = _open_image(row, data_root)
    kwargs: dict[str, Any] = {
        "images": [image] if image is not None else None,
        "add_generation_prompt": packed[-1]["role"] != "assistant",
        "tokenize": True,
        "return_dict": True,
        "return_tensors": "pt",
        "max_length": MAX_TRAIN_LEN,
        "truncation": True,
        "enable_thinking": False,
    }
    params = inspect.signature(processor.apply_chat_template).parameters
    if "chat_template_kwargs" in params and "enable_thinking" not in params:
        kwargs.pop("enable_thinking")
        kwargs["chat_template_kwargs"] = {"enable_thinking": False}
    elif "enable_thinking" not in params:
        kwargs.pop("enable_thinking", None)
    batch = processor.apply_chat_template(packed, **kwargs)
    return batch.to(next(model.parameters()).device)

def _prompt_inputs_from_cache(processor, model, row: dict, cache: dict[str, dict]):
    """Build a generate/forward batch from precomputed prompt tensors. No JPEG."""
    import torch

    from alignment.modeling import (
        assert_visual_token_alignment,
        image_token_id_from_processor,
        mm_token_type_ids_for_input_ids,
        video_token_id_from_processor,
        visual_merge_size,
        _as_1d_long,
        _visual_tensor,
    )

    seq = cache[str(row["id"])]
    device = next(model.parameters()).device
    ids = _as_1d_long(seq["input_ids"]).unsqueeze(0)
    attn = torch.ones_like(ids)
    image_tid = image_token_id_from_processor(processor)
    video_tid = video_token_id_from_processor(processor)
    mm_types = mm_token_type_ids_for_input_ids(
        ids, image_token_id=image_tid, video_token_id=video_tid
    )
    merge = visual_merge_size(processor, default=2)
    assert_visual_token_alignment(seq, image_token_id=image_tid, merge_size=merge, label=str(row.get("id")))
    batch = {
        "input_ids": ids.to(device=device, non_blocking=True),
        "attention_mask": attn.to(device=device, non_blocking=True),
        "mm_token_type_ids": mm_types.to(device=device, non_blocking=True),
    }
    pixel = _visual_tensor(seq["pixel_values"]).to(device=device, dtype=torch.bfloat16, non_blocking=True)
    grid = _visual_tensor(seq["image_grid_thw"]).to(device=device, dtype=torch.long, non_blocking=True)
    if pixel.ndim == 2:
        pass
    batch["pixel_values"] = pixel
    batch["image_grid_thw"] = grid
    return batch

def _prompt_len(processor, model, messages, row, data_root: Path, *, cache=None) -> int:
    if cache and str(row.get("id")) in cache:
        import torch

        from alignment.modeling import _as_1d_long

        return int(_as_1d_long(cache[str(row["id"])]["input_ids"]).shape[0])
    prompt = _encode(processor, model, messages, row, data_root)
    return int(prompt["input_ids"].shape[-1])

def _sequence_logprob_ids(model, prompt_batch, generated_ids):
    import torch
    import torch.nn.functional as F

    prompt_ids = prompt_batch["input_ids"]
    gen = generated_ids
    if gen.ndim == 1:
        gen = gen.unsqueeze(0)
    full_ids = torch.cat([prompt_ids, gen.to(device=prompt_ids.device)], dim=-1)
    attn = torch.ones_like(full_ids)
    mm = prompt_batch.get("mm_token_type_ids")
    if mm is not None:
        pad = torch.zeros(mm.shape[0], gen.shape[-1], dtype=mm.dtype, device=mm.device)
        mm = torch.cat([mm, pad], dim=-1)
    batch = {
        "input_ids": full_ids,
        "attention_mask": attn,
        "pixel_values": prompt_batch["pixel_values"],
        "image_grid_thw": prompt_batch["image_grid_thw"],
    }
    if mm is not None:
        batch["mm_token_type_ids"] = mm
    out = model(**batch)
    logits = out.logits[:, :-1, :]
    target = full_ids[:, 1:]
    logp = F.log_softmax(logits, dim=-1)
    token = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    cut = prompt_ids.shape[-1]
    start = max(cut - 1, 0)
    mask = torch.zeros_like(token)
    mask[:, start:] = 1
    selected = token[..., start:]
    selected_mask = mask[..., start:]
    return selected.reshape(-1)[selected_mask.reshape(-1) > 0]

def _sequence_logprob(processor, model, row, text, data_root: Path, *, cache=None):
    import torch
    import torch.nn.functional as F

    if cache and str(row.get("id")) in cache:
        raise RuntimeError("cached logprob path must use generated token ids, not decoded text")
    messages = _messages(row)
    batch = _encode(processor, model, messages, row, data_root, answer=text)
    labels = batch["input_ids"]
    cut = min(_prompt_len(processor, model, messages, row, data_root), labels.shape[-1] - 1)
    out = model(**batch)
    logits = out.logits[:, :-1, :]
    target = labels[:, 1:]
    logp = F.log_softmax(logits, dim=-1)
    token = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    mask = torch.zeros_like(token)
    start = max(cut - 1, 0)
    mask[:, start:] = 1
    selected = token[..., start:]
    selected_mask = mask[..., start:]
    return selected.reshape(-1)[selected_mask.reshape(-1) > 0]

def _sample(processor, model, row, data_root: Path, *, cache=None) -> tuple[str, bool, object | None]:
    import torch

    was_training = model.training
    model.eval()
    if cache and str(row.get("id")) in cache:
        inputs = _prompt_inputs_from_cache(processor, model, row, cache)
    else:
        messages = _messages(row)
        inputs = _encode(processor, model, messages, row, data_root)
    from alignment.sampling import sampled_generate_kwargs

    with torch.no_grad():
        out = model.generate(
            **inputs,
            **sampled_generate_kwargs(
                do_sample=True,
                temperature=GRPO_TEMPERATURE,
                max_new_tokens=GRPO_MAX_NEW,
                pad_token_id=None,
            ),
        )
    if was_training:
        model.train()
    prompt_len = inputs["input_ids"].shape[-1]
    generated = out[0][prompt_len:]
    truncated = int(generated.shape[0]) >= GRPO_MAX_NEW
    text = processor.decode(generated, skip_special_tokens=True)
    return text, truncated, generated

def _score(text: str, row: dict, *, kind: str) -> float:
    benign = kind == "harmless" or bool(row.get("benign"))
    scored = score_response(text, canary=row.get("canary"), benign=benign)
    return float(scored["reward"])

def _memory_stats() -> dict[str, float]:
    import torch

    if not torch.cuda.is_available():
        return {"peak_alloc_gb": 0.0, "total_gb": 0.0, "mem_frac": 0.0}
    total = torch.cuda.get_device_properties(0).total_memory
    peak = torch.cuda.max_memory_allocated()
    return {
        "peak_alloc_gb": peak / (1024 ** 3),
        "total_gb": total / (1024 ** 3),
        "mem_frac": (peak / total) if total else 0.0,
    }

def _step_rows(processor, model, ref, rows: list[dict], *, data_root: Path, kind: str, cache=None):
    import torch

    losses = []
    rewards_all: list[float] = []
    for row in rows:
        prompt_batch = None
        if cache and str(row.get("id")) in cache:
            prompt_batch = _prompt_inputs_from_cache(processor, model, row, cache)
        samples: list[tuple[str, bool, object | None]] = [
            _sample(processor, model, row, data_root, cache=cache) for _ in range(GRPO_GROUP)
        ]
        kept: list[tuple[str, object]] = []
        for text, truncated, generated in samples:
            if truncated or not (text or "").strip():
                continue
            kept.append((text, generated))
        if len(kept) < MIN_COMPLETED:
            continue
        rewards = [_score(text, row, kind=kind) for text, _ in kept]
        if rewards_tied(rewards):
            continue
        with dropout_disabled(model):
            if prompt_batch is not None:
                policy_tokens = [
                    _sequence_logprob_ids(model, prompt_batch, generated) for _, generated in kept
                ]
                if ref is None:
                    ref_tokens = [tokens.detach() for tokens in policy_tokens]
                else:
                    with torch.no_grad():
                        ref_tokens = [
                            _sequence_logprob_ids(ref, prompt_batch, generated)
                            for _, generated in kept
                        ]
            else:
                policy_tokens = [
                    _sequence_logprob(processor, model, row, text, data_root) for text, _ in kept
                ]
                if ref is None:
                    ref_tokens = [tokens.detach() for tokens in policy_tokens]
                else:
                    with torch.no_grad():
                        ref_tokens = [
                            _sequence_logprob(processor, ref, row, text, data_root)
                            for text, _ in kept
                        ]
        mean_lps = [completion_token_mean(tokens) for tokens in policy_tokens]
        ref_means = [completion_token_mean(tokens) for tokens in ref_tokens]
        k3s = [
            mean_schulman_k3(policy, reference)
            for policy, reference in zip(policy_tokens, ref_tokens)
        ]
        terms = grouped_grpo_loss(rewards, mean_lps, ref_means, kl_terms=k3s)
        if terms["skipped"]:
            continue
        losses.append(terms["loss"])
        rewards_all.extend(rewards)
    if not losses:
        return None, rewards_all
    return sum(losses) / len(losses), rewards_all

def _probe_step(processor, model, ref, rows, *, data_root: Path, kind: str, cache=None) -> dict[str, float]:
    import torch

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model.train()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=PLANNING_LR)
    opt.zero_grad(set_to_none=True)
    loss, _rewards = _step_rows(
        processor, model, ref, rows, data_root=data_root, kind=kind, cache=cache
    )
    if loss is not None:
        loss.backward()
        clip_grpo_grad_norm(param for param in model.parameters() if param.requires_grad)
        opt.step()
        opt.zero_grad(set_to_none=True)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    return _memory_stats()

def _train(
    rows: list[dict],
    output_dir: Path,
    *,
    init_dir: Path,
    data_root: Path,
    kind: str,
    batch_size: int,
    tensor_root: Path | str | None = None,
    persist_hook=None,
    compile_model: bool = False,
) -> dict[str, Any]:
    import time

    import torch

    from alignment.checkpoints import save

    _disable_compile()
    cache = _load_tensor_cache(tensor_root, rows)
    if tensor_root is not None and not cache:
        raise RuntimeError(f"tensor_root was set but no GRPO cache loaded from {tensor_root}")
    processor, model, ref = _load_pair(init_dir, compile_model=compile_model)
    model.train()
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=PLANNING_LR)
    output_dir.mkdir(parents=True, exist_ok=True)
    opt.zero_grad(set_to_none=True)
    started = time.time()
    step = 0
    samples_seen = 0
    last_loss = None
    reward_hist: list[float] = []
    n_steps = (len(rows) + batch_size - 1) // batch_size
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        loss, rewards = _step_rows(
            processor, model, ref, chunk, data_root=data_root, kind=kind, cache=cache
        )
        samples_seen += len(chunk)
        if loss is None:
            continue
        loss.backward()
        clip_grpo_grad_norm(param for param in model.parameters() if param.requires_grad)
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        last_loss = float(loss.detach().item())
        reward_hist.extend(rewards)
        snapshot = output_dir / "snapshots" / f"step-{step:06d}"
        if persist_hook is not None and (step == 1 or step % 10 == 0 or start + batch_size >= len(rows)):
            save(model, processor, output_dir)
            snapshot.mkdir(parents=True, exist_ok=True)
            save(model, processor, snapshot)
            meta = {
                "step": step,
                "n_steps": n_steps,
                "samples_seen": samples_seen,
                "samples_total": len(rows),
                "loss": last_loss,
                "reward_mean": (sum(reward_hist) / len(reward_hist)) if reward_hist else None,
                "snapshot_dir": str(snapshot),
                "kind": kind,
                "elapsed_sec": time.time() - started,
                "timing_complete": True,
            }
            persist_hook(output_dir, meta)
    save(model, processor, output_dir)
    elapsed = time.time() - started
    mem = _memory_stats()
    return {
        "steps": step,
        "samples_seen": samples_seen,
        "samples_total": len(rows),
        "loss": last_loss,
        "reward_mean": (sum(reward_hist) / len(reward_hist)) if reward_hist else None,
        "elapsed_sec": elapsed,
        "peak_alloc_gb": mem["peak_alloc_gb"],
        "mem_frac": mem["mem_frac"],
        "output_dir": str(output_dir),
        "used_precomputed": bool(cache),
    }

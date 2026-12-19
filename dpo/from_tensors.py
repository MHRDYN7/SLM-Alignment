"""One-epoch DPO from a precomputed tensor bundle.

The GPU path never opens JPEGs and never calls the image processor. It
loads chosen/rejected tensors, aligns visual features to remaining
image-pad tokens, probes max batch with a real forward+backward+optimizer
step plus headroom, then continues into the epoch on the same allocation.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch.optim import AdamW

from alignment.checkpoints import save as save_checkpoint
from alignment.dpo_tensors import (
    MANIFEST_NAME,
    READY_NAME,
    ROWS_NAME,
    iter_split,
    load_processor,
    read_jsonl,
)
from alignment.modeling import (
    MAX_TRAIN_LEN,
    PLANNING_LR,
    VISION_NAME_PARTS,
    _collate_precomputed,
    _is_oom,
    _nvidia_smi,
    _oom_name,
    _patch_count,
    _sample_nvidia_smi,
    _seq_len,
    align_precomputed_visuals,
    assert_visual_token_alignment,
    dollars_for,
    gpu_usd_per_sec,
    image_token_id_from_processor,
    search_max_batch,
    visual_merge_size,
)
from dpo.config import (
    BASE_MODEL,
    BETA,
    ENABLE_THINKING,
    EPOCHS,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGETS,
    PROTOCOL_IN_PROMPT,
)

TENSOR_READY_EXPECT_TRAIN = 1000

MAX_GRAD_NORM = 1.0

def _apply_dpo_grad_clip(parameters, max_norm: float = MAX_GRAD_NORM) -> float:
    """Clip the global L2 of ``parameters`` and return the pre-clip norm.

    ``clip_grad_norm_`` returns the total norm it computed before the in-place
    rescale. The epoch loop logs that value as ``update_norm``.
    """
    total = torch.nn.utils.clip_grad_norm_(list(parameters), max_norm)
    return float(total)

def _update_norm_log(raw: float) -> str:
    """Per-step log fragment. ``raw`` is the pre-clip global L2."""
    return f"update_norm={raw:.4f}"

class DPOTensorNotReady(RuntimeError):
    """Precomputed DPO tensor bundle is missing, incomplete, or invalid."""

def inspect_tensor_bundle(root: Path | str) -> dict[str, Any]:
    """Describe a precomputed DPO tensor bundle. Does not open JPEGs."""
    root = Path(root)
    report: dict[str, Any] = {
        "tensor_root": str(root),
        "exists": root.is_dir(),
        "ready": False,
        "problems": [],
        "counts": {},
        "manifest": None,
        "processor_dir": str(root / "processor"),
    }
    if not root.is_dir():
        report["problems"] = [f"{root} is not a directory"]
        return report
    for name in (READY_NAME, MANIFEST_NAME, ROWS_NAME):
        if not (root / name).is_file():
            report["problems"].append(f"missing {name}")
    if report["problems"]:
        return report
    try:
        manifest = json.loads((root / MANIFEST_NAME).read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        report["problems"].append(f"MANIFEST.json is not valid JSON: {exc}")
        return report
    report["manifest"] = {
        "ok": manifest.get("ok"),
        "ready_for_gpu_tensors": manifest.get("ready_for_gpu_tensors"),
        "splits": manifest.get("splits"),
        "visual_keys": manifest.get("visual_keys"),
        "chosen_length_min": manifest.get("chosen_length_min"),
        "chosen_length_max": manifest.get("chosen_length_max"),
        "rejected_length_min": manifest.get("rejected_length_min"),
        "rejected_length_max": manifest.get("rejected_length_max"),
        "model": manifest.get("model"),
        "phase": manifest.get("phase"),
    }
    records = read_jsonl(root / ROWS_NAME)
    train = [row for row in records if row.get("split") == "train"]
    report["counts"] = {"dpo_pairs": len(train), "rows": len(records)}
    if len(train) != TENSOR_READY_EXPECT_TRAIN:
        report["problems"].append(f"expected {TENSOR_READY_EXPECT_TRAIN} train pairs, got {len(train)}")
    splits = manifest.get("splits") or {}
    if splits and splits.get("train") != len(train):
        report["problems"].append(f"MANIFEST splits {splits} do not match rows.jsonl")
    if not (root / "processor").is_dir():
        report["problems"].append("processor/ directory is missing")
    shards_dir = root / "shards"
    if not shards_dir.is_dir():
        report["problems"].append("shards/ directory is missing")
    else:
        missing_shards = []
        for rec in records:
            shard = rec.get("shard")
            if shard and not (root / shard).is_file():
                missing_shards.append(shard)
        if missing_shards:
            unique = sorted(set(missing_shards))
            report["problems"].append(f"missing {len(unique)} shard files, first={unique[:3]}")
    report["ready"] = not report["problems"]
    return report

def _clone_visual(value):
    if hasattr(value, "clone"):
        return value.clone()
    return value

def _side_from_tensors(row_id: str, side: str, tensors: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    pixel = tensors["pixel_values"]
    if hasattr(pixel, "to") and str(pixel.dtype) in {"torch.float32", "float32"}:
        pixel = pixel.to(dtype=torch.bfloat16)
    return {
        "id": f"{row_id}/{side}",
        "input_ids": tensors[f"{side}_input_ids"],
        "labels": tensors[f"{side}_labels"],
        "pixel_values": _clone_visual(pixel),
        "image_grid_thw": _clone_visual(tensors["image_grid_thw"]),
        "visual_keys": list(rec.get("visual_keys") or ["pixel_values", "image_grid_thw"]),
        "length": int(rec[f"{side}_length"]),
        "precomputed": True,
    }

def load_precomputed_pairs(root: Path | str) -> tuple[list[dict[str, Any]], Any]:
    """Load train pair tensors and the saved processor. Does not open JPEGs."""
    root = Path(root)
    report = inspect_tensor_bundle(root)
    if not report["ready"]:
        raise DPOTensorNotReady("; ".join(report["problems"]))
    records = [row for row in read_jsonl(root / ROWS_NAME) if row.get("split") == "train"]
    pairs: list[dict[str, Any]] = []
    loaded = 0
    for item in iter_split(root, "train", records):
        rec = item["record"]
        tensors = item["tensors"]
        pair = {
            "id": rec["id"],
            "chosen": _side_from_tensors(rec["id"], "chosen", tensors, rec),
            "rejected": _side_from_tensors(rec["id"], "rejected", tensors, rec),
            "length": int(rec.get("length") or (rec["chosen_length"] + rec["rejected_length"])),
            "precomputed": True,
        }
        pairs.append(pair)
        loaded += 1
        if loaded % 200 == 0:
            print(f"Loaded {loaded}/{len(records)} precomputed DPO pairs", flush=True)
    if len(pairs) != len(records):
        raise DPOTensorNotReady(f"loaded {len(pairs)} train tensors, expected {len(records)}")
    processor = load_processor(root)
    return pairs, processor

def _align_pair(pair: dict[str, Any], *, image_token_id: int, merge_size: int) -> tuple[dict[str, Any], int]:
    cropped = 0
    out = dict(pair)
    for side in ("chosen", "rejected"):
        fixed = align_precomputed_visuals(
            pair[side], image_token_id=image_token_id, merge_size=merge_size
        )
        if fixed is not pair[side] and fixed.get("visual_aligned"):
            cropped += 1
        out[side] = fixed
        assert_visual_token_alignment(
            out[side],
            image_token_id=image_token_id,
            merge_size=merge_size,
            label=f"{pair.get('id')}/{side}",
        )
    return out, cropped

def _pair_rank(pair: dict[str, Any]) -> tuple[int, int]:
    return (
        _seq_len(pair["chosen"]) + _seq_len(pair["rejected"]),
        _patch_count(pair["chosen"]) + _patch_count(pair["rejected"]),
    )

def _sequence_logprobs(logits, input_ids, labels, attention_mask):
    logp = torch.log_softmax(logits[:, :-1, :].float(), dim=-1)
    target = input_ids[:, 1:]
    token_lp = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1)
    mask = (labels[:, 1:] != -100) & attention_mask[:, 1:].bool()
    return (token_lp * mask).sum(dim=-1)

def _dpo_forward(policy, ref, processor, pairs: list[dict[str, Any]], device, *, beta: float = BETA):
    chosen = [pair["chosen"] for pair in pairs]
    rejected = [pair["rejected"] for pair in pairs]
    chosen_t = _collate_precomputed(processor, chosen, device)
    rejected_t = _collate_precomputed(processor, rejected, device)
    chosen_labels = chosen_t.pop("labels")
    rejected_labels = rejected_t.pop("labels")
    policy_c = policy(**chosen_t)
    policy_r = policy(**rejected_t)
    with torch.no_grad():
        ref_c = ref(**chosen_t)
        ref_r = ref(**rejected_t)
        ref_c_lp = _sequence_logprobs(ref_c.logits, chosen_t["input_ids"], chosen_labels, chosen_t["attention_mask"])
        ref_r_lp = _sequence_logprobs(ref_r.logits, rejected_t["input_ids"], rejected_labels, rejected_t["attention_mask"])
    pi_c = _sequence_logprobs(policy_c.logits, chosen_t["input_ids"], chosen_labels, chosen_t["attention_mask"])
    pi_r = _sequence_logprobs(policy_r.logits, rejected_t["input_ids"], rejected_labels, rejected_t["attention_mask"])
    logits = beta * ((pi_c - ref_c_lp) - (pi_r - ref_r_lp))
    loss = -F.logsigmoid(logits).mean()
    n_tokens = int(chosen_t["attention_mask"].sum().item() + rejected_t["attention_mask"].sum().item())
    return loss, n_tokens

def _load_base(device, *, processor=None, use_kernels: bool = True):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    notes: dict[str, Any] = {
        "model": BASE_MODEL,
        "use_kernels": "attempted" if use_kernels else False,
        "compile": "skipped",
        "dtype": "bfloat16",
        "init": "SFT LoRA adapter",
    }
    if processor is None:
        processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
        notes["processor"] = "AutoProcessor.from_pretrained(BASE_MODEL)"
    else:
        notes["processor"] = "provided (volume bundle)"
    kwargs = dict(torch_dtype=torch.bfloat16, trust_remote_code=True)
    model = None
    if use_kernels:
        try:
            model = AutoModelForImageTextToText.from_pretrained(
                BASE_MODEL, use_kernels=True, **kwargs
            )
            notes["use_kernels"] = True
        except Exception as exc:
            notes["use_kernels"] = f"failed at from_pretrained: {type(exc).__name__}"
            print(
                f"use_kernels=True failed at load: {type(exc).__name__}: {exc}. "
                "Reloading without kernels.",
                flush=True,
            )
            use_kernels = False
            model = None
    if model is None:
        model = AutoModelForImageTextToText.from_pretrained(BASE_MODEL, **kwargs)
        if notes.get("use_kernels") is True:
            notes["use_kernels"] = False
    frozen = 0
    for name, param in model.named_parameters():
        if any(part in name for part in VISION_NAME_PARTS):
            param.requires_grad = False
            frozen += 1
    notes["frozen_vision_params"] = frozen
    return processor, model, notes, use_kernels

def _load_dpo_models(device, init_dir: Path, *, processor=None, use_kernels: bool = True):
    from peft import PeftModel

    processor, base, notes, use_kernels = _load_base(
        device, processor=processor, use_kernels=use_kernels
    )
    policy = PeftModel.from_pretrained(base, str(init_dir), is_trainable=True)
    processor, base_ref, ref_notes, use_kernels = _load_base(
        device, processor=processor, use_kernels=use_kernels
    )
    notes["ref_use_kernels"] = ref_notes.get("use_kernels")
    ref = PeftModel.from_pretrained(base_ref, str(init_dir), is_trainable=False)
    for model, trainable in ((policy, True), (ref, False)):
        for name, param in model.named_parameters():
            if any(part in name for part in VISION_NAME_PARTS):
                param.requires_grad = False
        model.to(device)
        if trainable:
            cfg = getattr(model, "config", None)
            if cfg is not None and hasattr(cfg, "use_cache"):
                cfg.use_cache = False
            if hasattr(model, "enable_input_require_grads"):
                model.enable_input_require_grads()
            try:
                model.gradient_checkpointing_enable()
                notes["gradient_checkpointing"] = True
            except Exception as exc:
                notes["gradient_checkpointing"] = f"failed: {type(exc).__name__}"
            model.train()
        else:
            model.eval()
            for param in model.parameters():
                param.requires_grad = False
    if notes.get("use_kernels") is True:
        try:
            policy.train()
            notes["kernels_train"] = "ok"
        except Exception as exc:
            print(
                f"kernelize failed at policy.train(): {type(exc).__name__}: {exc}. "
                "Reloading both models without use_kernels.",
                flush=True,
            )
            del policy, ref, base, base_ref
            if device.type == "cuda":
                torch.cuda.empty_cache()
            return _load_dpo_models(
                device, init_dir, processor=processor, use_kernels=False
            )
    notes["compile"] = "skipped"
    notes["lora"] = {
        "r": LORA_R,
        "alpha": LORA_ALPHA,
        "dropout": LORA_DROPOUT,
        "target_modules": list(LORA_TARGETS),
        "source": str(init_dir),
    }
    return processor, policy, ref, notes

def _clear_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

def _probe_step(policy, ref, processor, pairs, batch_size: int, device, opt, *, beta: float, accum: int = 1):
    ranked = sorted(pairs, key=_pair_rank, reverse=True)
    batch = ranked[:batch_size]
    if len(batch) < batch_size:
        while len(batch) < batch_size:
            batch.append(ranked[len(batch) % len(ranked)])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    print(f"max-batch probe trying batch_size={batch_size} ...", flush=True)
    policy.train()
    opt.zero_grad(set_to_none=True)
    loss, n_tokens = _dpo_forward(policy, ref, processor, batch, device, beta=beta)
    (loss / max(int(accum), 1)).backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
    if device.type == "cuda":
        torch.cuda.synchronize()
        peak = int(torch.cuda.max_memory_allocated())
        print(
            f"max-batch probe batch_size={batch_size} ok  "
            f"peak_mem={peak / (1024 ** 3):.2f} GB  tokens={n_tokens}",
            flush=True,
        )
    else:
        peak = None
        print(f"max-batch probe batch_size={batch_size} ok (cpu)", flush=True)
    return {"peak_memory_bytes": peak, "tokens": n_tokens}

def _shrink_batch_to_headroom(
    policy,
    ref,
    processor,
    pairs,
    chosen: int,
    device,
    opt,
    *,
    beta: float,
    accum: int,
    min_free_bytes: int,
) -> tuple[int, dict[str, Any]]:
    confirm: dict[str, Any] = {"tried": []}
    total = int(torch.cuda.get_device_properties(0).total_memory)
    n = int(chosen)
    last_ok: dict[str, Any] | None = None
    while n >= 1:
        _clear_cuda()
        torch.cuda.reset_peak_memory_stats()
        print(f"headroom confirm trying batch_size={n} ...", flush=True)
        try:
            result = _probe_step(
                policy, ref, processor, pairs, n, device, opt, beta=beta, accum=accum
            )
            peak = int(result["peak_memory_bytes"])
            free_after = total - peak
            record = {
                "batch_size": n,
                "ok": True,
                "peak_memory_bytes": peak,
                "free_after_bytes": free_after,
                "tokens": result.get("tokens"),
            }
            confirm["tried"].append(record)
            print(
                f"headroom confirm batch_size={n} ok  peak={peak / (1024 ** 3):.2f} GB  "
                f"free={free_after / (1024 ** 3):.2f} GB",
                flush=True,
            )
            if free_after >= min_free_bytes:
                confirm.update({k: record[k] for k in record if k != "ok"})
                confirm["reason"] = "fits with headroom"
                return n, confirm
            print(
                f"headroom confirm batch_size={n} fits but free {free_after / (1024 ** 3):.2f} GB "
                f"is below the {min_free_bytes / (1024 ** 3):.1f} GB slack target; trying smaller.",
                flush=True,
            )
            last_ok = record
        except Exception as exc:
            if not _is_oom(exc):
                raise
            confirm["tried"].append({"batch_size": n, "ok": False, "error": _oom_name(exc)})
            print(f"headroom confirm batch_size={n} OOM; trying smaller.", flush=True)
            policy.zero_grad(set_to_none=True)
            opt.zero_grad(set_to_none=True)
            _clear_cuda()
        n = n - 1 if n <= 4 else max(1, (n * 3) // 4)
    if last_ok is not None:
        confirm.update({k: last_ok[k] for k in last_ok if k != "ok"})
        confirm["reason"] = "largest size that ran, even if below target slack"
        return int(last_ok["batch_size"]), confirm
    raise RuntimeError(
        "could not confirm any DPO batch size with a forward+backward+optimizer step"
    )

def fit_from_tensors(
    tensor_root: Path | str,
    output_dir: Path | str,
    *,
    init_dir: Path | str,
    execute: bool = False,
    persist_hook: Callable[[Path, dict[str, Any]], None] | None = None,
    gpu_name: str | None = None,
    compile_model: bool = False,
    probe: bool = True,
    batch_size: int | None = None,
    timing_warmup_steps: int = 3,
    timing_measure_steps: int = 5,
    timing_hook: Callable[[Path, dict[str, Any]], None] | None = None,
    beta: float = BETA,
    epochs: int = EPOCHS,
) -> dict[str, Any]:
    """Plan or fit one-epoch DPO from a precomputed tensor bundle."""
    root = Path(tensor_root)
    report = inspect_tensor_bundle(root)
    if not report["ready"]:
        raise DPOTensorNotReady("; ".join(report["problems"]))
    planned = {
        "phase": "dpo",
        "model": BASE_MODEL,
        "epochs": epochs,
        "samples": report["counts"].get("dpo_pairs"),
        "lr": PLANNING_LR,
        "beta": beta,
        "lora": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": list(LORA_TARGETS),
        },
        "vision_frozen": True,
        "protocol_in_prompt": PROTOCOL_IN_PROMPT,
        "enable_thinking": ENABLE_THINKING,
        "max_train_len": MAX_TRAIN_LEN,
        "output_dir": str(output_dir),
        "init_dir": str(init_dir),
        "tensor_root": str(root),
        "source": "precomputed_tensors",
        "execute": False,
        "compile_model": bool(compile_model),
        "inspection": {k: report[k] for k in ("counts", "manifest", "ready") if k in report},
        "max_batch": "probe on the real GPU before the main run",
    }
    if not execute:
        return planned
    print(f"Loading precomputed DPO tensors from {root} (no JPEG / no image_processor)...", flush=True)
    started_load = time.perf_counter()
    pairs, processor = load_precomputed_pairs(root)
    print(
        f"Loaded {len(pairs)} train pairs and the saved processor in "
        f"{time.perf_counter() - started_load:.1f}s",
        flush=True,
    )
    result = _fit_dpo_execute(
        pairs,
        Path(output_dir),
        init_dir=Path(init_dir),
        processor=processor,
        persist_hook=persist_hook,
        gpu_name=gpu_name,
        probe=probe,
        batch_size=batch_size,
        timing_warmup_steps=timing_warmup_steps,
        timing_measure_steps=timing_measure_steps,
        timing_hook=timing_hook,
        beta=beta,
        epochs=epochs,
    )
    planned.update(result)
    planned["execute"] = True
    planned["tensor_root"] = str(root)
    planned["source"] = "precomputed_tensors"
    return planned

def _fit_dpo_execute(
    pairs: list[dict[str, Any]],
    output_dir: Path,
    *,
    init_dir: Path,
    processor,
    persist_hook,
    gpu_name,
    probe: bool,
    batch_size: int | None,
    timing_warmup_steps: int,
    timing_measure_steps: int,
    timing_hook,
    beta: float,
    epochs: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(
        f"Using {len(pairs)} precomputed DPO pairs; "
        "no JPEG open and no image_processor on this GPU job. torch.compile is disabled.",
        flush=True,
    )
    if not init_dir.is_dir() or not (init_dir / "adapter_config.json").is_file():
        raise RuntimeError(f"SFT adapter missing at {init_dir}")

    processor, policy, ref, load_notes = _load_dpo_models(
        device, init_dir, processor=processor, use_kernels=True
    )
    load_notes["source"] = "precomputed_tensors"
    load_notes["tokenizer"] = "skipped; tensors loaded from volume"
    load_notes["image_processor"] = "skipped; visual tensors precomputed"
    load_notes["compile"] = "skipped"
    load_notes["beta"] = beta

    image_tid = image_token_id_from_processor(processor)
    merge = visual_merge_size(processor)
    aligned = []
    cropped = 0
    for pair in pairs:
        fixed, n_crop = _align_pair(pair, image_token_id=image_tid, merge_size=merge)
        cropped += n_crop
        aligned.append(fixed)
    pairs = aligned
    load_notes["image_token_id"] = image_tid
    load_notes["visual_merge_size"] = merge
    load_notes["visual_sides_cropped_to_tokens"] = cropped
    print(
        f"Aligned precomputed visuals to input_ids image tokens "
        f"(merge_size={merge}, cropped_sides={cropped}/{len(pairs) * 2}).",
        flush=True,
    )
    print(f"Visual alignment verified on all {len(pairs)} DPO pairs.", flush=True)

    trainable = [p for p in policy.parameters() if p.requires_grad]
    fused = device.type == "cuda"
    try:
        opt = AdamW(trainable, lr=PLANNING_LR, fused=fused)
        fused_note = "adamw_fused" if fused else "adamw"
    except TypeError:
        opt = AdamW(trainable, lr=PLANNING_LR)
        fused_note = "adamw"
        fused = False

    def _try(n: int) -> dict[str, Any]:
        return _probe_step(policy, ref, processor, pairs, n, device, opt, beta=beta)

    probe_result: dict[str, Any]
    if batch_size is not None:
        probe_result = {
            "batch_size": int(batch_size),
            "peak_memory_bytes": None,
            "attempts": [],
            "fallback_grad_accum": 1,
            "skipped": True,
            "reason": "caller supplied batch_size",
        }
        chosen = int(batch_size)
        accum = 1
    elif not probe:
        raise ValueError("probe=False requires an explicit batch_size")
    elif device.type != "cuda":
        probe_result = {
            "batch_size": 1,
            "peak_memory_bytes": None,
            "attempts": [],
            "fallback_grad_accum": 1,
            "skipped": True,
            "reason": "no CUDA device; probe is a GPU measurement",
        }
        chosen = 1
        accum = 1
    else:
        max_probe = min(64, max(1, len(pairs)))
        try:
            probe_result = search_max_batch(_try, start=1, max_size=max_probe)
        except Exception as exc:
            if _is_oom(exc):
                raise
            err = f"{type(exc).__name__}: {exc}".lower()
            disable_kernels = any(
                token in err for token in ("einops", "kernelize", "use_kernels", "fla")
            )
            load_notes["probe_fallback"] = (
                f"{type(exc).__name__}: retried without kernels"
                if disable_kernels
                else f"{type(exc).__name__}: retried after reload"
            )
            del policy, ref
            _clear_cuda()
            processor, policy, ref, retry_notes = _load_dpo_models(
                device, init_dir, processor=processor, use_kernels=not disable_kernels
            )
            load_notes["use_kernels"] = retry_notes.get("use_kernels")
            load_notes["ref_use_kernels"] = retry_notes.get("ref_use_kernels")
            trainable = [p for p in policy.parameters() if p.requires_grad]
            try:
                opt = AdamW(trainable, lr=PLANNING_LR, fused=fused)
            except TypeError:
                opt = AdamW(trainable, lr=PLANNING_LR)
                fused = False
                fused_note = "adamw"

            def _try(n: int) -> dict[str, Any]:
                return _probe_step(policy, ref, processor, pairs, n, device, opt, beta=beta)

            probe_result = search_max_batch(_try, start=1, max_size=max_probe)
        chosen = int(probe_result["batch_size"])
        accum = int(probe_result.get("fallback_grad_accum") or 1)
        if chosen < 1:
            raise RuntimeError("max-batch probe could not fit DPO microbatch 1; refusing to start")

    (output_dir / "max_batch_probe.json").write_text(
        json.dumps(probe_result, indent=2, default=str) + "\n", encoding="utf-8"
    )

    if device.type == "cuda":
        policy.zero_grad(set_to_none=True)
        opt.zero_grad(set_to_none=True)
        _clear_cuda()
        total_mem = int(torch.cuda.get_device_properties(0).total_memory)
        min_free = max(total_mem * 15 // 100, 24 * 1024 ** 3)
        chosen, confirm = _shrink_batch_to_headroom(
            policy,
            ref,
            processor,
            pairs,
            chosen,
            device,
            opt,
            beta=beta,
            accum=accum,
            min_free_bytes=min_free,
        )
        probe_result["batch_size"] = chosen
        probe_result["confirm"] = confirm
        if confirm.get("peak_memory_bytes") is not None:
            probe_result["peak_memory_bytes"] = confirm["peak_memory_bytes"]
        print(
            f"Batch after headroom confirm: {chosen}  "
            f"confirm_peak={(confirm.get('peak_memory_bytes') or 0) / (1024 ** 3):.2f} GB  "
            f"min_free={min_free / (1024 ** 3):.1f} GB",
            flush=True,
        )
        (output_dir / "max_batch_probe.json").write_text(
            json.dumps(probe_result, indent=2, default=str) + "\n", encoding="utf-8"
        )

    try:
        from peft.utils import set_peft_model_state_dict
        from safetensors.torch import load_file

        adapter_path = init_dir / "adapter_model.safetensors"
        if not adapter_path.is_file():
            raise FileNotFoundError(adapter_path)
        set_peft_model_state_dict(policy, load_file(str(adapter_path)))
        load_notes["adapter_restored_after_probe"] = True
        print("Restored SFT adapter weights after max-batch / headroom probe steps.", flush=True)
    except Exception as exc:
        load_notes["adapter_restored_after_probe"] = f"failed: {type(exc).__name__}: {exc}"
        print(
            f"Could not restore SFT adapter after probe ({type(exc).__name__}: {exc}). "
            "Continuing with post-probe LoRA weights.",
            flush=True,
        )
    trainable = [p for p in policy.parameters() if p.requires_grad]
    try:
        opt = AdamW(trainable, lr=PLANNING_LR, fused=fused)
    except TypeError:
        opt = AdamW(trainable, lr=PLANNING_LR)
        fused_note = "adamw"
        fused = False

    policy.train()
    opt.zero_grad(set_to_none=True)
    tokens_seen = 0

    steps = 0
    losses: list[float] = []
    update_norms: list[float] = []
    n_pairs = len(pairs)
    n_updates = (n_pairs + chosen - 1) // chosen
    ckpt_every = max(1, n_updates // 4) if n_updates >= 8 else n_updates
    warmup = max(0, min(int(timing_warmup_steps), max(0, n_updates - 1)))
    measure = max(1, min(int(timing_measure_steps), max(1, n_updates - warmup)))
    measured_steps: list[dict[str, Any]] = []
    timing_estimate: dict[str, Any] | None = None
    smi_during: dict[str, Any] | None = None
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(
        f"Starting one-epoch DPO on {device_name}: batch={chosen} accum={accum} "
        f"steps={n_updates} warmup={warmup} measure={measure} optimizer={fused_note} "
        f"beta={beta} max_grad_norm={MAX_GRAD_NORM}",
        flush=True,
    )

    def _emit_timing(now: float) -> dict[str, Any]:
        if measured_steps:
            mean_step = sum(s["step_seconds"] for s in measured_steps) / len(measured_steps)
            mean_tps = sum(s["tokens_per_sec"] for s in measured_steps) / len(measured_steps)
            mean_tokens = sum(s["tokens"] for s in measured_steps) / len(measured_steps)
        else:
            mean_step = (now - started) / max(steps, 1)
            mean_tps = tokens_seen / max(now - started, 1e-6)
            mean_tokens = tokens_seen / max(steps, 1)
        remaining = max(0, n_updates - steps)
        remaining_seconds = remaining * mean_step
        train_only_seconds = n_updates * mean_step
        total_wall = now - started + remaining_seconds
        dollars_total = dollars_train = rate = None
        if gpu_name:
            try:
                rate = gpu_usd_per_sec(gpu_name)
                dollars_total = dollars_for(gpu_name, total_wall)
                dollars_train = dollars_for(gpu_name, train_only_seconds)
            except KeyError:
                rate = None
        peak = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else None
        smi = _nvidia_smi()
        estimate = {
            "phase": "timing_estimate",
            "gpu": gpu_name,
            "device_name": device_name,
            "batch_size": chosen,
            "grad_accum": accum,
            "packed": False,
            "raw_rows": n_pairs,
            "n_pairs": n_pairs,
            "n_updates": n_updates,
            "warmup_steps": warmup,
            "measured_steps": len(measured_steps),
            "mean_step_seconds": mean_step,
            "mean_tokens_per_step": mean_tokens,
            "tokens_per_sec": mean_tps,
            "elapsed_seconds": now - started,
            "remaining_steps": remaining,
            "remaining_seconds": remaining_seconds,
            "estimated_train_only_seconds": train_only_seconds,
            "estimated_epoch_wall_seconds": total_wall,
            "estimated_dollars_list_price_gpu_only": dollars_total,
            "estimated_train_only_dollars": dollars_train,
            "usd_per_sec": rate,
            "usd_per_hour": (rate * 3600) if rate is not None else None,
            "peak_memory_bytes": peak or probe_result.get("peak_memory_bytes"),
            "nvidia_smi": smi,
            "nvidia_smi_during_step": smi_during,
            "optimizer": fused_note,
            "source": "precomputed_tensors",
            "dollars_note": (
                "GPU list price only (modal.com/pricing as of 30 Nov 2026). "
                "CPU and memory are billed separately."
            ),
        }
        (output_dir / "timing_estimate.json").write_text(
            json.dumps(estimate, indent=2, default=str) + "\n", encoding="utf-8"
        )
        util = None
        if smi_during and smi_during.get("utilization_gpu_max") is not None:
            util = smi_during.get("utilization_gpu_max")
        elif smi.get("utilization_gpu") is not None:
            util = smi.get("utilization_gpu")
        mem_gb = None
        peak_bytes = estimate["peak_memory_bytes"]
        if peak_bytes:
            mem_gb = peak_bytes / (1024 ** 3)
        print("", flush=True)
        print("=" * 72, flush=True)
        print("DPO SMALL-JOB TIMING ESTIMATE (full epoch continues on this same GPU)", flush=True)
        print(f"GPU: {device_name}  (requested={gpu_name})", flush=True)
        print(f"max batch: {chosen}   grad_accum: {accum}   packed: False   n_pairs: {n_pairs}", flush=True)
        print(
            f"measured step time: {mean_step:.4f}s  "
            f"(warmup={warmup}, measured={len(measured_steps)} steps)  "
            f"tokens/sec: {mean_tps:.1f}",
            flush=True,
        )
        print(
            f"estimated full one-epoch wall: {total_wall:.1f}s "
            f"({total_wall / 60.0:.2f} min)  "
            f"train-only at this rate: {train_only_seconds:.1f}s",
            flush=True,
        )
        if dollars_total is not None:
            print(
                f"estimated Modal list-price (GPU only): ${dollars_total:.4f}  "
                f"(train-only ${dollars_train:.4f}; {gpu_name} ${rate * 3600:.2f}/h / ${rate}/s)",
                flush=True,
            )
        if mem_gb is not None:
            print(f"peak memory: {mem_gb:.2f} GB ({peak_bytes} bytes)", flush=True)
        if util is not None:
            print(f"GPU utilization (sampled): {util}%", flush=True)
        if smi.get("ok"):
            print(
                f"nvidia-smi now: util={smi.get('utilization_gpu')}%  "
                f"mem={smi.get('memory_used_mb')}/{smi.get('memory_total_mb')} MB  "
                f"name={smi.get('name')}",
                flush=True,
            )
        print("=" * 72, flush=True)
        print("", flush=True)
        if timing_hook is not None:
            timing_hook(output_dir, estimate)
        return estimate

    index = 0
    while index < n_pairs:
        batch = pairs[index : index + chosen]
        sample_util = steps + 1 == warmup + 1 and device.type == "cuda"
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        smi_thread = None
        _smi_box: dict[str, Any] = {}
        if sample_util:
            import threading

            def _take_smi() -> None:
                _smi_box["value"] = _sample_nvidia_smi(0.4)

            smi_thread = threading.Thread(target=_take_smi, daemon=True)
            smi_thread.start()
        try:
            loss, n_tokens = _dpo_forward(policy, ref, processor, batch, device, beta=beta)
            (loss / max(int(accum), 1)).backward()
            update_norm = _apply_dpo_grad_clip(trainable)
            opt.step()
            opt.zero_grad(set_to_none=True)
        except Exception as exc:
            if not _is_oom(exc) or chosen <= 1:
                raise
            new_chosen = chosen - 1 if chosen <= 4 else max(1, (chosen * 3) // 4)
            print(
                f"DPO epoch OOM at batch_size={chosen}; dropping to {new_chosen} on the same B300 "
                f"and retrying from pair index {index}.",
                flush=True,
            )
            policy.zero_grad(set_to_none=True)
            opt.zero_grad(set_to_none=True)
            _clear_cuda()
            chosen = new_chosen
            n_updates = steps + ((n_pairs - index + chosen - 1) // chosen)
            ckpt_every = max(1, n_updates // 4) if n_updates >= 8 else max(1, n_updates - steps)
            continue
        tokens_seen += n_tokens
        losses.append(float(loss.detach().item()))
        update_norms.append(update_norm)
        steps += 1
        if device.type == "cuda":
            torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tps = n_tokens / dt if dt > 0 else 0.0
        if smi_thread is not None:
            smi_thread.join(timeout=2)
            smi_during = _smi_box.get("value")
        if steps > warmup:
            measured_steps.append(
                {"step": steps, "step_seconds": dt, "tokens": n_tokens, "tokens_per_sec": tps}
            )
        print(
            f"DPO step {steps}/{n_updates} loss={losses[-1]:.4f} "
            f"{_update_norm_log(update_norm)} "
            f"step_s={dt:.3f} tokens={n_tokens} tps={tps:.1f} batch={chosen}",
            flush=True,
        )
        if timing_estimate is None and len(measured_steps) >= measure:
            timing_estimate = _emit_timing(time.perf_counter())
            latest_meta_path = output_dir / "train_latest.json"
            if persist_hook is not None and latest_meta_path.is_file():
                try:
                    already = json.loads(latest_meta_path.read_text(encoding="utf-8"))
                except json.JSONDecodeError:
                    already = {}
                already["timing_complete"] = True
                already["after_timing_estimate"] = True
                persist_hook(output_dir, already)
        index += len(batch)
        if steps % ckpt_every == 0 or index >= n_pairs:
            snap = output_dir / "snapshots" / f"step-{steps:06d}"
            save_checkpoint(policy, processor, snap)
            save_checkpoint(policy, processor, output_dir)
            meta = {
                "step": steps,
                "samples_seen": index,
                "samples_total": n_pairs,
                "loss": losses[-1],
                "batch_size": chosen,
                "grad_accum": accum,
                "snapshot_dir": str(snap),
                "timing_complete": timing_estimate is not None,
            }
            (output_dir / "train_latest.json").write_text(
                json.dumps(meta, indent=2) + "\n", encoding="utf-8"
            )
            if persist_hook is not None:
                persist_hook(output_dir, meta)

    if timing_estimate is None:
        timing_estimate = _emit_timing(time.perf_counter())

    wall = time.perf_counter() - started
    tokens_per_sec = (tokens_seen / wall) if wall > 0 else None
    dollars = None
    if gpu_name:
        try:
            dollars = dollars_for(gpu_name, wall)
        except KeyError:
            dollars = None
    smi = _nvidia_smi()
    metrics = {
        "batch_size": chosen,
        "grad_accum": accum,
        "packed": False,
        "steps": steps,
        "samples": n_pairs,
        "raw_rows": n_pairs,
        "tokens_seen": tokens_seen,
        "tokens_per_sec": tokens_per_sec,
        "wall_seconds": wall,
        "mean_loss": sum(losses) / len(losses) if losses else None,
        "final_loss": losses[-1] if losses else None,
        "beta": beta,
        "epochs": epochs,
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else probe_result.get("peak_memory_bytes")
        ),
        "probe": probe_result,
        "load_notes": load_notes,
        "optimizer": fused_note,
        "max_grad_norm": MAX_GRAD_NORM,
        "update_norms": update_norms,
        "max_update_norm": max(update_norms) if update_norms else None,
        "gpu": gpu_name,
        "device_name": device_name,
        "dollars_list_price_gpu_only": dollars,
        "dollars_note": (
            "GPU list price only (modal.com/pricing as of 30 Nov 2026). "
            "CPU and memory are billed separately. tokens/sec and wall time are measured."
            if dollars is not None
            else "dollars not computed (unknown gpu name); wall time and tokens/sec are measured."
        ),
        "output_dir": str(output_dir),
        "init_dir": str(init_dir),
        "timing_estimate": timing_estimate,
        "source": "precomputed_tensors",
        "nvidia_smi": smi,
    }
    print(
        f"DPO epoch finished: wall={wall:.1f}s ({wall / 60.0:.2f} min) "
        f"mean_loss={metrics['mean_loss']} final_loss={metrics['final_loss']} "
        f"max_update_norm={metrics['max_update_norm']} "
        f"batch={chosen} tokens/sec={tokens_per_sec} dollars={dollars} output={output_dir}",
        flush=True,
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return metrics

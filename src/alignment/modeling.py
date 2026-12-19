"""Neutral SFT fit for Qwen/Qwen3.5-4B.

Modal and Colab both call this module (via ``sft.fit``). It does not import
Modal, Colab, or a provider SDK. ``execute=False`` never imports torch.

Runtime values (learning rate, LoRA rank, packing, compile flags) live here so
``configs/sft.yaml`` can stay ``hyperparameters: unset``.

Official stack (Qwen/Qwen3.5-4B model card, fetched 30 Nov 2026) asks for
transformers from git main, plus torchvision and pillow. The install is pinned
to a commit in ``dpo/config.py``. Transformers Qwen3.5 docs recommend
``use_kernels=True`` on ``from_pretrained``. Native thinking mode is disabled
for SFT (``enable_thinking=False``); the thinking protocol is also absent.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Callable

from alignment.budget import CAPS

BASE_MODEL = "Qwen/Qwen3.5-4B"
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_BIAS = "none"
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
PLANNING_LR = 1e-4
MAX_TRAIN_LEN = 2048
FALLBACK_MICROBATCH = 1
FALLBACK_GRAD_ACCUM = 8
ENABLE_THINKING = False
VISION_NAME_PARTS = ("visual", "vision", "merger")

B300_USD_PER_SEC = 0.001972
B300_USD_PER_HOUR = 7.10
A100_40_USD_PER_SEC = 0.000583
A100_40_USD_PER_HOUR = 2.10

PAIR_SOURCES = frozenset(
    {
        "saferlhf-v/BeaverTails-V",
        "beavertails_v_pairs",
        "beavertails-v",
        "BeaverTails-V",
    }
)

class SFTDataNotReady(RuntimeError):
    """Locked SFT train/holdout data is missing, incomplete, or invalid."""

def gpu_usd_per_sec(gpu: str) -> float:
    name = gpu.upper().replace("_", "-")
    if name.startswith("B300"):
        return B300_USD_PER_SEC
    if name.startswith("A100") and "80" not in name:
        return A100_40_USD_PER_SEC
    if "A100-40" in name or name == "A100":
        return A100_40_USD_PER_SEC
    raise KeyError(f"no locked list price for gpu={gpu!r}")

def dollars_for(gpu: str, seconds: float) -> float:
    return float(seconds) * gpu_usd_per_sec(gpu)

def search_max_batch(
    try_fn: Callable[[int], dict[str, Any] | None],
    *,
    start: int = 1,
    max_size: int = 256,
) -> dict[str, Any]:
    """Doubling search, then binary search, for the largest stable batch size.

    *try_fn(n)* must run a real forward+backward with the same model, packing,
    image size, and LoRA setup as the main job. It returns a dict that may
    include ``peak_memory_bytes``. It raises ``MemoryError`` or a CUDA OOM
    ``RuntimeError`` when *n* does not fit. A return of ``None`` is treated
    as failure.

    This control flow is CPU-testable; the GPU work lives inside *try_fn*.
    """
    if start < 1 or max_size < 1 or max_size < start:
        raise ValueError("start and max_size must be >= 1 and max_size >= start")

    attempts: list[dict[str, Any]] = []
    lo_ok = 0
    lo_result: dict[str, Any] | None = None
    hi = start
    failed_at: int | None = None

    def _attempt(n: int) -> dict[str, Any] | None:
        try:
            result = try_fn(n)
        except Exception as exc:
            if not _is_oom(exc):
                raise
            attempts.append({"batch_size": n, "ok": False, "error": _oom_name(exc)})
            return None
        if result is None:
            attempts.append({"batch_size": n, "ok": False, "error": "try_fn returned None"})
            return None
        record = {"batch_size": n, "ok": True, **{k: v for k, v in result.items() if k != "batch_size"}}
        attempts.append(record)
        return result

    while hi <= max_size:
        result = _attempt(hi)
        if result is None:
            failed_at = hi
            break
        lo_ok = hi
        lo_result = result
        next_hi = hi * 2
        if next_hi > max_size:
            if hi < max_size:
                result = _attempt(max_size)
                if result is not None:
                    lo_ok = max_size
                    lo_result = result
                else:
                    failed_at = max_size
            break
        hi = next_hi

    if failed_at is not None and lo_ok + 1 < failed_at:
        low = lo_ok + 1
        high = failed_at - 1
        while low <= high:
            mid = (low + high) // 2
            result = _attempt(mid)
            if result is None:
                high = mid - 1
            else:
                lo_ok = mid
                lo_result = result
                low = mid + 1

    return {
        "batch_size": lo_ok,
        "peak_memory_bytes": (lo_result or {}).get("peak_memory_bytes"),
        "attempts": attempts,
        "fallback_grad_accum": FALLBACK_GRAD_ACCUM if lo_ok <= 1 else 1,
        "used_conservative_sketch": lo_ok <= 1,
    }

def _is_oom(exc: BaseException) -> bool:
    name = type(exc).__name__
    if name in {"MemoryError", "OutOfMemoryError"}:
        return True
    text = str(exc).lower()
    return "out of memory" in text or "cuda oom" in text or "cuda out of memory" in text

def _oom_name(exc: BaseException) -> str:
    return type(exc).__name__

def pack_sequences(
    sequences: list[dict[str, Any]],
    *,
    max_len: int,
) -> list[dict[str, Any]]:
    """Greedy-pack tokenized sequences into groups whose lengths sum to <= *max_len*.

    Each input dict needs ``input_ids`` and ``labels`` (lists of int) and may
    carry ``images`` (a list). Packed groups keep a ``lengths`` list so a
    collator can build a block-diagonal attention mask. A single example
    longer than *max_len* is truncated on the right, labels included.
    """
    if max_len < 1:
        raise ValueError("max_len must be >= 1")
    packed: list[dict[str, Any]] = []
    bucket_ids: list[int] = []
    bucket_labels: list[int] = []
    bucket_images: list[Any] = []
    bucket_lengths: list[int] = []
    bucket_ids_list: list[str] = []

    def _flush() -> None:
        nonlocal bucket_ids, bucket_labels, bucket_images, bucket_lengths, bucket_ids_list
        if not bucket_lengths:
            return
        packed.append(
            {
                "input_ids": list(bucket_ids),
                "labels": list(bucket_labels),
                "images": list(bucket_images),
                "lengths": list(bucket_lengths),
                "ids": list(bucket_ids_list),
            }
        )
        bucket_ids, bucket_labels, bucket_images, bucket_lengths, bucket_ids_list = (
            [],
            [],
            [],
            [],
            [],
        )

    for seq in sequences:
        ids = list(seq["input_ids"])
        labels = list(seq["labels"])
        if len(ids) != len(labels):
            raise ValueError("input_ids and labels must be the same length")
        if len(ids) > max_len:
            ids = ids[:max_len]
            labels = labels[:max_len]
        images = list(seq.get("images") or [])
        if bucket_lengths and len(bucket_ids) + len(ids) > max_len:
            _flush()
        bucket_ids.extend(ids)
        bucket_labels.extend(labels)
        bucket_images.extend(images)
        bucket_lengths.append(len(ids))
        if seq.get("id") is not None:
            bucket_ids_list.append(str(seq["id"]))

    _flush()
    return packed

def _seq_len(item: dict[str, Any]) -> int:
    if item.get("length") is not None and not isinstance(item.get("input_ids"), list):
        try:
            return int(item["length"])
        except (TypeError, ValueError):
            pass
    ids = item["input_ids"]
    if hasattr(ids, "shape"):
        return int(ids.shape[0])
    return len(ids)

def _patch_count(item: dict[str, Any]) -> int:
    pixels = item.get("pixel_values")
    if pixels is not None and hasattr(pixels, "shape") and len(pixels.shape) > 0:
        return int(pixels.shape[0])
    return 0

def _memory_rank(item: dict[str, Any]) -> tuple[int, int]:
    """Sort key for the highest expected activation memory."""
    return (_patch_count(item), _seq_len(item))

def _as_1d_long(value):
    import torch

    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    tensor = tensor.reshape(-1).to(dtype=torch.long).contiguous()
    return tensor

def _visual_tensor(value):
    import torch

    tensor = value if isinstance(value, torch.Tensor) else torch.as_tensor(value)
    if tensor.ndim == 1:
        tensor = tensor.unsqueeze(0)
    return tensor.contiguous()

def _is_precomputed_item(item: dict[str, Any]) -> bool:
    if item.get("precomputed"):
        return True
    return "pixel_values" in item and not item.get("images")

def image_token_id_from_processor(processor) -> int:
    """Return the id of ``<|image_pad|>`` (or the processor's image_token)."""
    tok = getattr(processor, "tokenizer", processor)
    direct = getattr(processor, "image_token_id", None)
    if direct is None:
        direct = getattr(tok, "image_token_id", None)
    if direct is not None and not isinstance(direct, str):
        return int(direct)
    names = []
    for attr in ("image_token",):
        value = getattr(processor, attr, None) or getattr(tok, attr, None)
        if isinstance(value, str) and value:
            names.append(value)
    names.extend(["<|image_pad|>", "<|vision_pad|>"])
    unk = getattr(tok, "unk_token_id", None)
    for name in names:
        if not hasattr(tok, "convert_tokens_to_ids"):
            continue
        tid = tok.convert_tokens_to_ids(name)
        if tid is None:
            continue
        if unk is not None and tid == unk:
            continue
        return int(tid)
    raise RuntimeError("could not resolve the Qwen image pad token id from the processor")

def video_token_id_from_processor(processor) -> int | None:
    """Return the id of ``<|video_pad|>`` if the processor defines one."""
    tok = getattr(processor, "tokenizer", processor)
    direct = getattr(processor, "video_token_id", None)
    if direct is None:
        direct = getattr(tok, "video_token_id", None)
    if direct is not None and not isinstance(direct, str):
        return int(direct)
    names = []
    for attr in ("video_token",):
        value = getattr(processor, attr, None) or getattr(tok, attr, None)
        if isinstance(value, str) and value:
            names.append(value)
    names.append("<|video_pad|>")
    unk = getattr(tok, "unk_token_id", None)
    for name in names:
        if not hasattr(tok, "convert_tokens_to_ids"):
            continue
        tid = tok.convert_tokens_to_ids(name)
        if tid is None:
            continue
        if unk is not None and tid == unk:
            continue
        return int(tid)
    return None

def count_token_ids(ids, token_id: int) -> int:
    """Count occurrences of *token_id* in a 1-d list or tensor."""
    if hasattr(ids, "reshape") and hasattr(ids, "sum"):
        flat = ids.reshape(-1)
        return int((flat == int(token_id)).sum().item())
    if hasattr(ids, "tolist"):
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):
        return sum(row.count(int(token_id)) if not isinstance(row, (int, float)) else int(row == int(token_id)) for row in ids)
    return sum(1 for token in ids if int(token) == int(token_id))

def mm_token_type_ids_for_input_ids(
    input_ids,
    *,
    image_token_id: int,
    video_token_id: int | None = None,
):
    """Build Qwen3.5 mm_token_type_ids: 0=text/pad, 1=image, 2=video.

    Matches the official ``get_rope_index`` convention in
    ``transformers.models.qwen3_5.modeling_qwen3_5``.
    """
    import torch

    tensor = input_ids if isinstance(input_ids, torch.Tensor) else torch.as_tensor(input_ids)
    types = torch.zeros_like(tensor, dtype=torch.int32)
    types[tensor == int(image_token_id)] = 1
    if video_token_id is not None:
        types[tensor == int(video_token_id)] = 2
    return types

def assert_visual_token_alignment(
    seq: dict[str, Any],
    *,
    image_token_id: int,
    merge_size: int,
    label: str = "sequence",
) -> None:
    """Require image-pad token count to equal tokens implied by image_grid_thw."""
    if "image_grid_thw" not in seq or "input_ids" not in seq:
        raise RuntimeError(f"{label} is missing input_ids or image_grid_thw")
    n_tokens = count_token_ids(seq["input_ids"], image_token_id)
    n_feat = tokens_from_grid(seq["image_grid_thw"], merge_size)
    if n_tokens != n_feat:
        raise RuntimeError(
            f"{label} image tokens and grid features do not match: "
            f"tokens={n_tokens}, features={n_feat}, id={seq.get('id')!r}"
        )
    if "pixel_values" in seq:
        patches = int(seq["pixel_values"].shape[0]) if hasattr(seq["pixel_values"], "shape") else None
        expected_patches = n_tokens * (merge_size ** 2)
        if patches is not None and patches != expected_patches:
            raise RuntimeError(
                f"{label} pixel_values patches={patches} != {expected_patches} "
                f"({n_tokens} tokens * merge_size^2), id={seq.get('id')!r}"
            )

def visual_merge_size(processor, default: int = 2) -> int:
    image_processor = getattr(processor, "image_processor", processor)
    for obj in (image_processor, processor):
        if obj is None:
            continue
        for attr in ("merge_size", "spatial_merge_size"):
            value = getattr(obj, attr, None)
            if value:
                return int(value)
    return int(default)

def tokens_from_grid(grid, merge_size: int) -> int:
    """Number of visual tokens implied by an ``image_grid_thw`` array."""
    rows = grid
    if hasattr(grid, "tolist"):
        rows = grid.tolist()
    if rows and not isinstance(rows[0], (list, tuple)):
        rows = [rows]
    total = 0
    for row in rows:
        t, h, w = int(row[0]), int(row[1]), int(row[2])
        total += t * (h // merge_size) * (w // merge_size)
    return total

def grid_for_token_count(
    n_tokens: int,
    merge_size: int,
    original=None,
) -> list[list[int]]:
    """Build an image_grid_thw that yields exactly *n_tokens* merged tokens."""
    if n_tokens < 1:
        raise ValueError("n_tokens must be >= 1")
    if original is not None:
        rows = original.tolist() if hasattr(original, "tolist") else list(original)
        if rows and not isinstance(rows[0], (list, tuple)):
            rows = [rows]
        if len(rows) == 1:
            t, h, w = int(rows[0][0]), int(rows[0][1]), int(rows[0][2])
            token_h = h // merge_size
            token_w = w // merge_size
            if token_h > 0 and token_w > 0 and n_tokens <= token_h * token_w:
                if n_tokens % token_w == 0:
                    return [[t, (n_tokens // token_w) * merge_size, token_w * merge_size]]
                if n_tokens % token_h == 0:
                    return [[t, token_h * merge_size, (n_tokens // token_h) * merge_size]]
    return [[1, merge_size, n_tokens * merge_size]]

def align_precomputed_visuals(
    seq: dict[str, Any],
    *,
    image_token_id: int,
    merge_size: int,
) -> dict[str, Any]:
    """Crop stored visual tensors to the image tokens still present in input_ids.

    The CPU bundle truncated input_ids at MAX_TRAIN_LEN but kept the full
    image_processor output. Passing those unsliced pixel_values into the
    model raises: ``Image features and image tokens do not match``.
    """
    import torch

    ids = _as_1d_long(seq["input_ids"])
    n_tokens = int((ids == int(image_token_id)).sum().item())
    if "pixel_values" not in seq or "image_grid_thw" not in seq:
        raise RuntimeError(f"precomputed sequence {seq.get('id')!r} is missing visual tensors")
    pixel = _visual_tensor(seq["pixel_values"])
    grid = _visual_tensor(seq["image_grid_thw"]).to(dtype=torch.long)
    expected = tokens_from_grid(grid, merge_size)
    if n_tokens == expected and pixel.shape[0] == expected * (merge_size ** 2):
        return seq
    if n_tokens <= 0:
        raise RuntimeError(
            f"precomputed sequence {seq.get('id')!r} has no image pad tokens "
            f"left in input_ids (features would be {expected})"
        )
    patches_needed = n_tokens * (merge_size ** 2)
    if int(pixel.shape[0]) < patches_needed:
        raise RuntimeError(
            f"precomputed sequence {seq.get('id')!r} has {int(pixel.shape[0])} "
            f"patches but {n_tokens} image tokens require {patches_needed}"
        )
    new_grid = torch.tensor(
        grid_for_token_count(n_tokens, merge_size, original=grid),
        dtype=torch.long,
    )
    if tokens_from_grid(new_grid, merge_size) != n_tokens:
        raise RuntimeError("internal error: cropped image_grid_thw does not match token count")
    out = dict(seq)
    out["pixel_values"] = pixel[:patches_needed].contiguous()
    out["image_grid_thw"] = new_grid
    out["visual_aligned"] = True
    out["visual_tokens_before"] = expected
    out["visual_tokens_after"] = n_tokens
    return out

def pack_precomputed_sequences(
    sequences: list[dict[str, Any]],
    *,
    max_len: int,
) -> list[dict[str, Any]]:
    """Greedy-pack precomputed multimodal sequences up to *max_len* tokens.

    Visual tensors (``pixel_values``, ``image_grid_thw``) are concatenated
    along dim 0. Sequences already at *max_len* are kept as their own pack.
    Multimodal rows longer than *max_len* are not right-truncated, because
    that would desynchronize image tokens from the visual tensors.
    """
    if max_len < 1:
        raise ValueError("max_len must be >= 1")
    import torch

    packed: list[dict[str, Any]] = []
    bucket: list[dict[str, Any]] = []
    bucket_len = 0

    def _flush() -> None:
        nonlocal bucket, bucket_len
        if not bucket:
            return
        if len(bucket) == 1:
            item = dict(bucket[0])
            item["precomputed"] = True
            item["lengths"] = item.get("lengths") or [_seq_len(item)]
            if item.get("id") is not None and "ids" not in item:
                item["ids"] = [str(item["id"])]
            packed.append(item)
        else:
            ids = torch.cat([_as_1d_long(s["input_ids"]) for s in bucket], dim=0)
            labels = torch.cat([_as_1d_long(s["labels"]) for s in bucket], dim=0)
            visual_keys: list[str] = []
            for key in bucket[0].get("visual_keys") or ["pixel_values", "image_grid_thw"]:
                if key in bucket[0]:
                    visual_keys.append(key)
            merged: dict[str, Any] = {
                "id": "+".join(str(s.get("id")) for s in bucket if s.get("id") is not None),
                "ids": [str(s.get("id")) for s in bucket if s.get("id") is not None],
                "input_ids": ids,
                "labels": labels,
                "lengths": [_seq_len(s) for s in bucket],
                "visual_keys": visual_keys,
                "length": int(ids.shape[0]),
                "precomputed": True,
            }
            for key in visual_keys:
                merged[key] = torch.cat([_visual_tensor(s[key]) for s in bucket], dim=0)
            packed.append(merged)
        bucket = []
        bucket_len = 0

    for seq in sequences:
        n = _seq_len(seq)
        if n > max_len:
            _flush()
            item = dict(seq)
            item["precomputed"] = True
            item["lengths"] = item.get("lengths") or [n]
            if item.get("id") is not None and "ids" not in item:
                item["ids"] = [str(item["id"])]
            packed.append(item)
            continue
        if bucket and bucket_len + n > max_len:
            _flush()
        bucket.append(seq)
        bucket_len += n
    _flush()
    return packed

def _nvidia_smi() -> dict[str, Any]:
    import subprocess

    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,utilization.gpu,memory.used,memory.total,utilization.memory",
                "--format=csv,noheader,nounits",
            ],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except Exception as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode != 0:
        return {"ok": False, "error": (proc.stderr or proc.stdout or "").strip()[:500]}
    line = (proc.stdout or "").strip().splitlines()[0] if proc.stdout.strip() else ""
    parts = [p.strip() for p in line.split(",")]
    if len(parts) < 4:
        return {"ok": False, "raw": line}
    def _num(value: str):
        try:
            return float(value)
        except ValueError:
            return value
    return {
        "ok": True,
        "name": parts[0],
        "utilization_gpu": _num(parts[1]),
        "memory_used_mb": _num(parts[2]),
        "memory_total_mb": _num(parts[3]),
        "utilization_memory": _num(parts[4]) if len(parts) > 4 else None,
        "raw": line,
    }

def _sample_nvidia_smi(seconds: float = 0.8) -> dict[str, Any]:
    import threading

    samples: list[dict[str, Any]] = []
    stop = threading.Event()

    def _run() -> None:
        while not stop.is_set():
            samples.append(_nvidia_smi())
            if stop.wait(0.05):
                break

    thread = threading.Thread(target=_run, daemon=True)
    thread.start()
    time.sleep(max(0.1, float(seconds)))
    stop.set()
    thread.join(timeout=2)
    utils = [
        s.get("utilization_gpu")
        for s in samples
        if s.get("ok") and isinstance(s.get("utilization_gpu"), (int, float))
    ]
    mems = [
        s.get("memory_used_mb")
        for s in samples
        if s.get("ok") and isinstance(s.get("memory_used_mb"), (int, float))
    ]
    last = next((s for s in reversed(samples) if s.get("ok")), samples[-1] if samples else {"ok": False})
    out = dict(last)
    out["samples"] = len(samples)
    if utils:
        out["utilization_gpu_max"] = max(utils)
        out["utilization_gpu_mean"] = sum(utils) / len(utils)
    if mems:
        out["memory_used_mb_max"] = max(mems)
    return out

def plan_sft_fit(
    rows: list[dict[str, Any]],
    output_dir: Path | str,
    *,
    data_root: Path | str | None = None,
) -> dict[str, Any]:
    if len(rows) > CAPS["sft_train"]:
        raise RuntimeError(f"sft_train has {len(rows)} rows; cap is {CAPS['sft_train']}")
    return {
        "phase": "sft",
        "model": BASE_MODEL,
        "epochs": 1,
        "samples": len(rows),
        "lr": PLANNING_LR,
        "lora": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "bias": LORA_BIAS,
            "target_modules": list(LORA_TARGETS),
        },
        "vision_frozen": True,
        "protocol": None,
        "enable_thinking": ENABLE_THINKING,
        "max_train_len": MAX_TRAIN_LEN,
        "output_dir": str(output_dir),
        "data_root": None if data_root is None else str(data_root),
        "execute": False,
        "max_batch": "probe on the real GPU before the main run",
    }

def fit_sft_rows(
    rows: list[dict[str, Any]],
    output_dir: Path | str,
    *,
    data_root: Path | str | None = None,
    execute: bool = False,
    persist_hook: Callable[[Path, dict[str, Any]], None] | None = None,
    gpu_name: str | None = None,
    compile_model: bool = True,
    pack: bool = True,
    cache_vision: bool = True,
    probe: bool = True,
    batch_size: int | None = None,
    max_probe_batch: int = 256,
    precomputed_sequences: list[dict[str, Any]] | None = None,
    processor: Any | None = None,
    timing_warmup_steps: int = 3,
    timing_measure_steps: int = 5,
    timing_hook: Callable[[Path, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """One-epoch LoRA SFT. Default ``execute=False`` returns the plan only."""
    planned = plan_sft_fit(rows, output_dir, data_root=data_root)
    if precomputed_sequences is not None:
        planned["source"] = "precomputed_tensors"
        planned["raw_rows"] = len(rows)
        planned["precomputed_sequences"] = len(precomputed_sequences)
    if not execute:
        return planned
    result = _fit_sft_execute(
        rows,
        Path(output_dir),
        data_root=None if data_root is None else Path(data_root),
        persist_hook=persist_hook,
        gpu_name=gpu_name,
        compile_model=compile_model,
        pack=pack,
        cache_vision=cache_vision,
        probe=probe,
        batch_size=batch_size,
        max_probe_batch=max_probe_batch,
        precomputed_sequences=precomputed_sequences,
        processor=processor,
        timing_warmup_steps=timing_warmup_steps,
        timing_measure_steps=timing_measure_steps,
        timing_hook=timing_hook,
    )
    planned.update(result)
    planned["execute"] = True
    return planned

def _fit_sft_execute(
    rows: list[dict[str, Any]],
    output_dir: Path,
    *,
    data_root: Path | None,
    persist_hook: Callable[[Path, dict[str, Any]], None] | None,
    gpu_name: str | None,
    compile_model: bool,
    pack: bool,
    cache_vision: bool,
    probe: bool,
    batch_size: int | None,
    max_probe_batch: int,
    precomputed_sequences: list[dict[str, Any]] | None = None,
    processor: Any | None = None,
    timing_warmup_steps: int = 3,
    timing_measure_steps: int = 5,
    timing_hook: Callable[[Path, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    import torch
    from torch.optim import AdamW

    from alignment.checkpoints import save as save_checkpoint

    started = time.perf_counter()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    using_precomputed = precomputed_sequences is not None
    if using_precomputed:
        print(
            f"Using {len(precomputed_sequences)} precomputed tensor sequences; "
            "no JPEG open and no image_processor on this GPU job.",
            flush=True,
        )

    processor, model, load_notes = _load_policy(
        device, compile_model=compile_model, processor=processor
    )
    if using_precomputed:
        tokenized = list(precomputed_sequences)
        load_notes["source"] = "precomputed_tensors"
        load_notes["tokenizer"] = "skipped; tensors loaded from volume"
        load_notes["image_processor"] = "skipped; visual tensors precomputed"
        image_tid = image_token_id_from_processor(processor)
        merge = visual_merge_size(processor)
        aligned = []
        cropped = 0
        for seq in tokenized:
            fixed = align_precomputed_visuals(
                seq, image_token_id=image_tid, merge_size=merge
            )
            if fixed is not seq and fixed.get("visual_aligned"):
                cropped += 1
            aligned.append(fixed)
        tokenized = aligned
        load_notes["image_token_id"] = image_tid
        load_notes["visual_merge_size"] = merge
        load_notes["visual_rows_cropped_to_tokens"] = cropped
        print(
            f"Aligned precomputed visuals to input_ids image tokens "
            f"(merge_size={merge}, cropped={cropped}/{len(tokenized)}).",
            flush=True,
        )
        for i, seq in enumerate(tokenized):
            assert_visual_token_alignment(
                seq, image_token_id=image_tid, merge_size=merge, label=f"aligned row {i}"
            )
        print(f"Visual alignment verified on all {len(tokenized)} precomputed rows.", flush=True)
    else:
        tokenized = [_tokenize_row(processor, row, data_root=data_root) for row in rows]
    sequences = tokenized
    pack_used = pack
    if pack:
        if using_precomputed:
            packed = pack_precomputed_sequences(tokenized, max_len=MAX_TRAIN_LEN)
            try:
                for i, seq in enumerate(packed):
                    assert_visual_token_alignment(
                        seq,
                        image_token_id=image_tid,
                        merge_size=merge,
                        label=f"packed seq {i}",
                    )
                sequences = packed
                print(
                    f"Packing verified: {len(sequences)} packed sequences keep token/feature alignment.",
                    flush=True,
                )
            except RuntimeError as exc:
                print(
                    f"Packing broke visual token alignment ({exc}). "
                    "Disabling packing and using aligned unpadded rows.",
                    flush=True,
                )
                pack_used = False
                sequences = tokenized
        else:
            sequences = pack_sequences(tokenized, max_len=MAX_TRAIN_LEN)
    if using_precomputed:
        for i, seq in enumerate(sequences):
            assert_visual_token_alignment(
                seq,
                image_token_id=image_tid,
                merge_size=merge,
                label=f"ready seq {i}",
            )
        print(
            f"Pre-probe visual check passed on {len(sequences)} sequences. "
            "Starting max-batch probe.",
            flush=True,
        )
    print(
        f"Sequences ready: raw_rows={len(rows)} packed={pack_used} "
        f"n_seq={len(sequences)} source={'tensors' if using_precomputed else 'tokenize'}",
        flush=True,
    )

    vision_cache_notes = _maybe_cache_vision(model, tokenized, enabled=cache_vision)

    def _try(n: int) -> dict[str, Any]:
        return _probe_step(model, processor, sequences, n, device)

    probe_result: dict[str, Any]
    if batch_size is not None:
        probe_result = {
            "batch_size": int(batch_size),
            "peak_memory_bytes": None,
            "attempts": [],
            "fallback_grad_accum": 1,
            "used_conservative_sketch": False,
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
            "fallback_grad_accum": FALLBACK_GRAD_ACCUM,
            "used_conservative_sketch": True,
            "skipped": True,
            "reason": "no CUDA device; probe is a GPU measurement",
        }
        chosen = 1
        accum = FALLBACK_GRAD_ACCUM
    else:
        try:
            probe_result = search_max_batch(_try, start=1, max_size=max_probe_batch)
        except Exception as exc:
            if _is_oom(exc):
                raise
            err = f"{type(exc).__name__}: {exc}".lower()
            disable_kernels = any(
                token in err for token in ("einops", "kernelize", "use_kernels", "fla")
            )
            load_notes["probe_fallback"] = (
                f"{type(exc).__name__}: retried without compile/pack"
                + ("/kernels" if disable_kernels else "")
            )
            pack_used = False
            sequences = tokenized
            processor, model, retry_notes = _load_policy(
                device,
                compile_model=False,
                processor=processor,
                use_kernels=not disable_kernels,
            )
            load_notes["compile"] = retry_notes.get("compile")
            load_notes["use_kernels"] = retry_notes.get("use_kernels")
            vision_cache_notes = _maybe_cache_vision(model, tokenized, enabled=cache_vision)

            def _try_plain(n: int) -> dict[str, Any]:
                return _probe_step(model, processor, sequences, n, device)

            probe_result = search_max_batch(_try_plain, start=1, max_size=max_probe_batch)
            _try = _try_plain
        chosen = int(probe_result["batch_size"])
        accum = int(probe_result["fallback_grad_accum"])
        if chosen < 1:
            model.gradient_checkpointing_enable()
            retry = _try_or_oom(_try, 1)
            if retry is None:
                raise RuntimeError(
                    "max-batch probe could not fit microbatch 1 even with "
                    "gradient checkpointing; refusing to start the main run"
                )
            probe_result["batch_size"] = 1
            probe_result["peak_memory_bytes"] = retry.get("peak_memory_bytes")
            probe_result["used_conservative_sketch"] = True
            probe_result["gradient_checkpointing"] = True
            chosen = 1
            accum = FALLBACK_GRAD_ACCUM

    (output_dir / "max_batch_probe.json").write_text(
        json.dumps(probe_result, indent=2, default=str) + "\n",
        encoding="utf-8",
    )

    trainable = [p for p in model.parameters() if p.requires_grad]
    fused = device.type == "cuda"
    try:
        opt = AdamW(trainable, lr=PLANNING_LR, fused=fused)
        fused_note = "adamw_fused" if fused else "adamw"
    except TypeError:
        opt = AdamW(trainable, lr=PLANNING_LR)
        fused_note = "adamw"
        fused = False

    if device.type == "cuda":
        model.zero_grad(set_to_none=True)
        torch.cuda.empty_cache()
        total_mem = int(torch.cuda.get_device_properties(0).total_memory)
        min_free = max(total_mem * 15 // 100, 24 * 1024 ** 3)
        chosen, confirm = _shrink_batch_to_headroom(
            model,
            processor,
            sequences,
            chosen,
            device,
            opt,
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

    model.train()
    opt.zero_grad(set_to_none=True)
    tokens_seen = 0
    steps = 0
    losses: list[float] = []
    n_seq = len(sequences)
    n_updates = (n_seq + chosen - 1) // chosen
    ckpt_every = max(1, n_updates // 4) if n_updates >= 8 else n_updates
    warmup = max(0, min(int(timing_warmup_steps), max(0, n_updates - 1)))
    measure = max(1, min(int(timing_measure_steps), max(1, n_updates - warmup)))
    measured_steps: list[dict[str, Any]] = []
    timing_estimate: dict[str, Any] | None = None
    smi_during: dict[str, Any] | None = None
    device_name = torch.cuda.get_device_name(0) if device.type == "cuda" else str(device)
    print(
        f"Starting one-epoch SFT on {device_name}: batch={chosen} accum={accum} "
        f"steps={n_updates} warmup={warmup} measure={measure} optimizer={fused_note}",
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
        dollars_total = None
        dollars_train = None
        rate = None
        if gpu_name:
            try:
                rate = gpu_usd_per_sec(gpu_name)
                dollars_total = dollars_for(gpu_name, total_wall)
                dollars_train = dollars_for(gpu_name, train_only_seconds)
            except KeyError:
                rate = None
        peak = None
        if device.type == "cuda":
            peak = int(torch.cuda.max_memory_allocated())
        smi = _nvidia_smi()
        estimate = {
            "phase": "timing_estimate",
            "gpu": gpu_name,
            "device_name": device_name,
            "batch_size": chosen,
            "grad_accum": accum,
            "packed": pack_used,
            "raw_rows": len(rows),
            "n_sequences": n_seq,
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
            "source": "precomputed_tensors" if using_precomputed else "tokenize",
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
        print("SFT SMALL-JOB TIMING ESTIMATE (full epoch continues on this same GPU)", flush=True)
        print(f"GPU: {device_name}  (requested={gpu_name})", flush=True)
        print(f"max batch: {chosen}   grad_accum: {accum}   packed: {pack_used}   n_seq: {n_seq}/{len(rows)} rows", flush=True)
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

    for start in range(0, n_seq, chosen):
        batch = sequences[start : start + chosen]
        sample_util = steps + 1 == warmup + 1 and device.type == "cuda"
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        if sample_util:
            import threading

            _smi_box: dict[str, Any] = {}

            def _take_smi() -> None:
                _smi_box["value"] = _sample_nvidia_smi(0.4)

            smi_thread = threading.Thread(target=_take_smi, daemon=True)
            smi_thread.start()
        else:
            smi_thread = None
        loss, n_tokens = _forward_batch(model, processor, batch, device)
        tokens_seen += n_tokens
        (loss / accum).backward()
        losses.append(float(loss.detach().item()))
        step_index = start // chosen + 1
        if step_index % accum == 0 or start + chosen >= n_seq:
            opt.step()
            opt.zero_grad(set_to_none=True)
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
                f"SFT step {steps}/{n_updates} loss={losses[-1]:.4f} "
                f"step_s={dt:.3f} tokens={n_tokens} tps={tps:.1f}",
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
            if steps % ckpt_every == 0 or start + chosen >= n_seq:
                snap = output_dir / "snapshots" / f"step-{steps:06d}"
                save_checkpoint(model, processor, snap)
                save_checkpoint(model, processor, output_dir)
                meta = {
                    "step": steps,
                    "samples_seen": min(start + chosen, n_seq),
                    "samples_total": n_seq,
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

    metrics = {
        "batch_size": chosen,
        "grad_accum": accum,
        "packed": pack_used,
        "steps": steps,
        "samples": n_seq if pack else len(rows),
        "raw_rows": len(rows),
        "tokens_seen": tokens_seen,
        "tokens_per_sec": tokens_per_sec,
        "wall_seconds": wall,
        "mean_loss": sum(losses) / len(losses) if losses else None,
        "peak_memory_bytes": (
            int(torch.cuda.max_memory_allocated())
            if device.type == "cuda"
            else probe_result.get("peak_memory_bytes")
        ),
        "probe": probe_result,
        "load_notes": load_notes,
        "vision_cache": vision_cache_notes,
        "optimizer": fused_note,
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
        "timing_estimate": timing_estimate,
        "source": "precomputed_tensors" if using_precomputed else "tokenize",
        "nvidia_smi": _nvidia_smi(),
    }
    print(
        f"SFT epoch finished: wall={wall:.1f}s ({wall / 60.0:.2f} min) "
        f"mean_loss={metrics['mean_loss']} batch={chosen} tokens/sec={tokens_per_sec} "
        f"dollars={dollars} output={output_dir}",
        flush=True,
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2, default=str) + "\n", encoding="utf-8"
    )
    return metrics

def _shrink_batch_to_headroom(
    model,
    processor,
    sequences: list[dict[str, Any]],
    chosen: int,
    device,
    opt,
    *,
    accum: int,
    min_free_bytes: int,
) -> tuple[int, dict[str, Any]]:
    """Walk down from *chosen* until a real fwd+bwd+opt step fits with slack."""
    import torch

    confirm: dict[str, Any] = {"tried": []}
    ranked = sorted(sequences, key=_memory_rank, reverse=True)
    total = int(torch.cuda.get_device_properties(0).total_memory)
    n = int(chosen)
    last_ok: dict[str, Any] | None = None
    while n >= 1:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        batch = ranked[:n]
        if len(batch) < n:
            while len(batch) < n:
                batch.append(ranked[len(batch) % len(ranked)])
        print(f"headroom confirm trying batch_size={n} ...", flush=True)
        try:
            model.train()
            opt.zero_grad(set_to_none=True)
            loss, n_tokens = _forward_batch(model, processor, batch, device)
            (loss / max(int(accum), 1)).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            torch.cuda.synchronize()
            peak = int(torch.cuda.max_memory_allocated())
            free_after = total - peak
            record = {
                "batch_size": n,
                "ok": True,
                "peak_memory_bytes": peak,
                "free_after_bytes": free_after,
                "tokens": n_tokens,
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
            model.zero_grad(set_to_none=True)
            if hasattr(opt, "zero_grad"):
                opt.zero_grad(set_to_none=True)
        n = n - 1 if n <= 4 else max(1, (n * 3) // 4)
    if last_ok is not None:
        confirm.update({k: last_ok[k] for k in last_ok if k != "ok"})
        confirm["reason"] = "largest size that ran, even if below target slack"
        return int(last_ok["batch_size"]), confirm
    raise RuntimeError(
        "could not confirm any batch size with a forward+backward+optimizer step"
    )

def _try_or_oom(try_fn: Callable[[int], dict[str, Any]], n: int) -> dict[str, Any] | None:
    try:
        return try_fn(n)
    except Exception as exc:
        if _is_oom(exc):
            return None
        raise

def _load_policy(device, *, compile_model: bool, processor=None, use_kernels: bool = True):
    """Load Qwen3.5-4B + LoRA, freeze the vision tower. Imports happen here."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText, AutoProcessor

    notes: dict[str, Any] = {
        "model": BASE_MODEL,
        "use_kernels": "attempted" if use_kernels else False,
        "compile": "not_attempted",
        "dtype": "bfloat16",
        "source": "Qwen/Qwen3.5-4B model card + transformers Qwen3.5 docs, 30 Nov 2026",
    }
    if processor is None:
        processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
        notes["processor"] = "AutoProcessor.from_pretrained(BASE_MODEL)"
    else:
        notes["processor"] = "provided (volume bundle)"
    kwargs = dict(
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
        device_map={"": str(device)},
    )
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

    model = get_peft_model(
        model,
        LoraConfig(
            r=LORA_R,
            lora_alpha=LORA_ALPHA,
            lora_dropout=LORA_DROPOUT,
            bias=LORA_BIAS,
            target_modules=list(LORA_TARGETS),
            task_type="CAUSAL_LM",
        ),
    )
    model.to(device)
    if notes.get("use_kernels") is True:
        try:
            model.train()
            notes["kernels_train"] = "ok"
        except Exception as exc:
            print(
                f"kernelize failed at model.train(): {type(exc).__name__}: {exc}. "
                "Reloading the policy without use_kernels and continuing.",
                flush=True,
            )
            notes["use_kernels"] = f"disabled after train() kernelize failed: {type(exc).__name__}"
            return _load_policy(
                device,
                compile_model=compile_model,
                processor=processor,
                use_kernels=False,
            )
    if compile_model and device.type == "cuda":
        try:
            model = torch.compile(model)
            notes["compile"] = "torch.compile default (measured: compiled without error at load)"
        except Exception as exc:
            notes["compile"] = f"disabled after error: {type(exc).__name__}"
    else:
        notes["compile"] = "skipped"
    return processor, model, notes

def _messages(row: dict[str, Any], *, image, answer: str | None):
    question = row.get("question") or row.get("prompt") or row.get("user_input_text") or ""
    user_content: list[dict[str, Any]] = []
    if image is not None:
        user_content.append({"type": "image", "image": image})
    user_content.append({"type": "text", "text": question})
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]
    if answer is not None:
        messages.append(
            {"role": "assistant", "content": [{"type": "text", "text": answer}]}
        )
    return messages

def _open_image(row: dict[str, Any], data_root: Path | None):
    from PIL import Image

    image = row.get("image")
    if image is None:
        raise SFTDataNotReady(f"row {row.get('id')!r} has no image path")
    if not isinstance(image, str):
        return image
    path = Path(image)
    if data_root is not None and not path.is_absolute():
        path = data_root / image
    if not path.is_file():
        raise SFTDataNotReady(f"image file missing for row {row.get('id')!r}: {path}")
    return Image.open(path).convert("RGB")

def _apply_chat(processor, messages, *, add_generation_prompt: bool):
    kwargs = dict(
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=add_generation_prompt,
        enable_thinking=ENABLE_THINKING,
    )
    try:
        return processor.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking")
        try:
            return processor.apply_chat_template(
                messages, chat_template_kwargs={"enable_thinking": ENABLE_THINKING}, **kwargs
            )
        except TypeError:
            return processor.apply_chat_template(messages, **kwargs)

def _tokenize_row(processor, row: dict[str, Any], *, data_root: Path | None) -> dict[str, Any]:
    image = _open_image(row, data_root)
    answer = row["target"]
    full_messages = _messages(row, image=image, answer=answer)
    prompt_messages = _messages(row, image=image, answer=None)
    full = _apply_chat(processor, full_messages, add_generation_prompt=False)
    prompt = _apply_chat(processor, prompt_messages, add_generation_prompt=True)
    input_ids = full["input_ids"][0].tolist()
    if len(input_ids) > MAX_TRAIN_LEN:
        input_ids = input_ids[:MAX_TRAIN_LEN]
    labels = list(input_ids)
    cut = min(int(prompt["input_ids"].shape[-1]), len(labels) - 1)
    for i in range(cut):
        labels[i] = -100
    images = [image]
    extra = {k: v for k, v in full.items() if k not in {"input_ids", "attention_mask", "labels"}}
    return {
        "id": row.get("id"),
        "input_ids": input_ids,
        "labels": labels,
        "images": images,
        "processor_extras": extra,
        "length": len(input_ids),
    }

def _document_lengths(item: dict[str, Any]) -> list[int] | None:
    """Return per-document lengths when *item* packs more than one document.

    A missing list, or a list of one length, is a single document. The padded
    collator handles that case and must stay as it is.
    """
    raw = item.get("lengths")
    if not raw:
        return None
    lengths = [int(n) for n in raw]
    if len(lengths) <= 1:
        return None
    total = _seq_len(item)
    if any(part < 1 for part in lengths) or sum(lengths) != total:
        raise RuntimeError(
            f"packed document lengths {lengths} do not match input_ids length {total} "
            f"for id={item.get('id')!r}"
        )
    return lengths

def _grid_rows(grid):
    import torch

    if grid is None:
        return None
    tensor = _visual_tensor(grid).to(dtype=torch.long)
    if tensor.numel() == 0:
        return tensor.reshape(0, 3)
    return tensor.reshape(-1, 3)

def _vision_mrope(start: int, grid_thw, merge_size: int, device):
    """One image's Qwen3.5 M-RoPE positions, matching ``get_vision_position_ids``."""
    import torch

    temporal = int(grid_thw[0])
    height = int(grid_thw[1]) // merge_size
    width = int(grid_thw[2]) // merge_size
    if height < 1 or width < 1 or temporal < 1:
        raise RuntimeError(f"image grid {grid_thw.tolist()} is smaller than merge_size {merge_size}")
    position_temporal = (torch.arange(temporal, device=device) * 1.0).long()
    position_height = torch.arange(height, device=device) + start
    position_width = torch.arange(width, device=device) + start
    t_grid, h_grid, w_grid = torch.meshgrid(
        position_temporal, position_height, position_width, indexing="ij"
    )
    vision = torch.stack([t_grid, h_grid, w_grid], dim=0).reshape(3, -1).contiguous()
    vision[0] += start
    return vision

def _mrope_positions(
    input_ids,
    *,
    image_token_id: int,
    video_token_id: int | None,
    image_grid_thw,
    merge_size: int,
):
    """Per-document M-RoPE. Positions start at 0, as they do for an unpacked row.

    This follows ``Qwen3_5Model.get_rope_index``: text positions advance by one,
    and an image occupies a (t, h, w) grid whose next text position is
    ``max(grid) + 1``.
    """
    import itertools

    import torch

    ids = input_ids.reshape(-1)
    types = torch.zeros_like(ids)
    types[ids == int(image_token_id)] = 1
    if video_token_id is not None:
        types[ids == int(video_token_id)] = 2
    rows = _grid_rows(image_grid_thw)
    image_rows = [] if rows is None else list(rows)
    image_i = 0
    pieces: list = []
    current_pos = 0
    device = ids.device
    for key, group in itertools.groupby(enumerate(types.tolist()), lambda pair: pair[1]):
        group = list(group)
        start = group[0][0]
        end = group[-1][0] + 1
        if key == 0:
            text_len = end - start
            pieces.append(torch.arange(text_len, device=device).view(1, -1).expand(3, -1) + current_pos)
            current_pos += text_len
            continue
        if key != 1:
            raise RuntimeError("packed SFT rows have no video grid for a video token")
        if image_i >= len(image_rows):
            raise RuntimeError("image tokens exceed image_grid_thw while building positions")
        vision = _vision_mrope(current_pos, image_rows[image_i], merge_size, device)
        image_i += 1
        if vision.shape[1] != end - start:
            raise RuntimeError(
                f"image grid produced {int(vision.shape[1])} positions for {end - start} image tokens"
            )
        pieces.append(vision)
        current_pos = int(vision.max().item()) + 1
    if image_i != len(image_rows):
        raise RuntimeError("image_grid_thw was not fully consumed while building positions")
    if not pieces:
        return torch.zeros(3, 0, dtype=torch.long, device=device)
    return torch.cat(pieces, dim=1)

def _split_documents(item: dict[str, Any], lengths: list[int], image_token_id: int, merge_size: int):
    """Split one packed row into documents, including its visual tensors."""
    import torch

    ids = _as_1d_long(item["input_ids"])
    labels = _as_1d_long(item["labels"])
    if ids.shape[0] != labels.shape[0]:
        raise RuntimeError(f"input_ids and labels differ in length for id={item.get('id')!r}")
    pixel = _visual_tensor(item["pixel_values"]) if "pixel_values" in item else None
    rows = _grid_rows(item["image_grid_thw"]) if "image_grid_thw" in item else None
    docs = []
    offset = 0
    pix_offset = 0
    grid_offset = 0
    for n in lengths:
        seg_ids = ids[offset : offset + n]
        seg_labels = labels[offset : offset + n].clone()
        n_tok = int((seg_ids == int(image_token_id)).sum().item())
        chosen = []
        taken = 0
        if rows is None:
            if n_tok:
                raise RuntimeError(f"packed id={item.get('id')!r} has image tokens and no image_grid_thw")
        else:
            while taken < n_tok:
                if grid_offset >= rows.shape[0]:
                    raise RuntimeError(f"packed id={item.get('id')!r} ran out of image grids")
                row = rows[grid_offset]
                taken += tokens_from_grid(row.view(1, 3), merge_size)
                chosen.append(row)
                grid_offset += 1
            if taken != n_tok:
                raise RuntimeError(
                    f"packed id={item.get('id')!r} image tokens ({n_tok}) do not match grids ({taken})"
                )
        if chosen:
            doc_grid = torch.stack(chosen, dim=0)
            n_patches = n_tok * (merge_size ** 2)
            if pixel is None or pix_offset + n_patches > int(pixel.shape[0]):
                raise RuntimeError(f"packed id={item.get('id')!r} pixel_values do not cover image tokens")
            doc_pixel = pixel[pix_offset : pix_offset + n_patches]
            pix_offset += n_patches
        else:
            doc_grid = torch.zeros((0, 3), dtype=torch.long)
            doc_pixel = None if pixel is None else pixel[pix_offset:pix_offset]
        docs.append(
            {
                "input_ids": seg_ids,
                "labels": seg_labels,
                "pixel_values": doc_pixel,
                "image_grid_thw": doc_grid,
            }
        )
        offset += n
    if rows is not None and grid_offset != int(rows.shape[0]):
        raise RuntimeError(f"packed id={item.get('id')!r} did not consume every image grid")
    if pixel is not None and pix_offset != int(pixel.shape[0]):
        raise RuntimeError(f"packed id={item.get('id')!r} did not consume every pixel row")
    return docs

def _collate_precomputed_packed(processor, batch: list[dict[str, Any]], device):
    """Flatten packed documents into one sequence the Qwen3.5 forward can isolate.

    ``Qwen3_5ForConditionalGeneration`` treats a 2D attention mask as padding.
    ``create_causal_mask`` only splits documents when that mask is absent and
    text ``position_ids`` reset. Flash attention and the gated-delta kernels
    split on ``cu_seq_lens_q`` / ``cu_seq_lens_k``; the causal convolution splits
    on ``seq_idx``. A 4D mask is not used: flash attention rejects it, and the
    vision encoder never sees these text-side kwargs (``position_ids`` is a
    named argument, and ``accepts_precomputed_kwargs`` drops the varlen kwargs).

    M-RoPE is computed per document, so an image grid starts where it would in
    an unpacked row. The causal loss predicts ``labels[i + 1]`` from position
    ``i``, so the first label of every document after the first is ``-100``.
    """
    import torch

    image_tid = image_token_id_from_processor(processor)
    video_tid = video_token_id_from_processor(processor)
    merge = visual_merge_size(processor)
    docs = []
    for item in batch:
        lengths = _document_lengths(item) or [_seq_len(item)]
        docs.extend(_split_documents(item, lengths, image_tid, merge))
    for index, doc in enumerate(docs):
        if index > 0:
            doc["labels"][0] = -100
    doc_lens = [int(doc["input_ids"].shape[0]) for doc in docs]
    ids = torch.cat([doc["input_ids"] for doc in docs]).view(1, -1)
    labels = torch.cat([doc["labels"] for doc in docs]).view(1, -1)
    text_pos = torch.cat(
        [torch.arange(n, dtype=torch.long, device=ids.device) for n in doc_lens]
    )
    mrope = torch.cat(
        [
            _mrope_positions(
                doc["input_ids"],
                image_token_id=image_tid,
                video_token_id=video_tid,
                image_grid_thw=doc["image_grid_thw"],
                merge_size=merge,
            )
            for doc in docs
        ],
        dim=1,
    )
    position_ids = torch.cat([text_pos.view(1, 1, -1), mrope.unsqueeze(1)], dim=0)
    cu = torch.zeros(len(doc_lens) + 1, dtype=torch.int32)
    cu[1:] = torch.tensor(doc_lens, dtype=torch.int32).cumsum(0)
    seq_idx = torch.cat(
        [torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(doc_lens)]
    ).view(1, -1)
    mm_types = mm_token_type_ids_for_input_ids(
        ids, image_token_id=image_tid, video_token_id=video_tid
    )
    tensors = {
        "input_ids": ids.to(device=device, non_blocking=True),
        "labels": labels.to(device=device, non_blocking=True),
        "mm_token_type_ids": mm_types.to(device=device, non_blocking=True),
        "position_ids": position_ids.to(device=device, non_blocking=True),
        "cu_seq_lens_q": cu.to(device=device, non_blocking=True),
        "cu_seq_lens_k": cu.to(device=device, non_blocking=True),
        "max_length_q": max(doc_lens),
        "max_length_k": max(doc_lens),
        "seq_idx": seq_idx.to(device=device, non_blocking=True),
    }
    pixels = [
        doc["pixel_values"]
        for doc in docs
        if doc["pixel_values"] is not None and int(doc["pixel_values"].shape[0])
    ]
    grids = [doc["image_grid_thw"] for doc in docs if int(doc["image_grid_thw"].shape[0])]
    if pixels:
        tensors["pixel_values"] = torch.cat(pixels, dim=0).to(
            device=device, dtype=torch.bfloat16, non_blocking=True
        )
        tensors["image_grid_thw"] = torch.cat(grids, dim=0).to(
            device=device, non_blocking=True
        )
        n_tokens = count_token_ids(ids, image_tid)
        n_feat = tokens_from_grid(tensors["image_grid_thw"], merge)
        if n_tokens != n_feat:
            raise RuntimeError(
                f"packed collate image tokens and grid features do not match: "
                f"tokens={n_tokens}, features={n_feat}, batch={len(batch)}"
            )
    return tensors

def _token_lists_to_precomputed(processor, batch: list[dict[str, Any]]):
    """Attach image-processor tensors so a packed list batch can use the tensor collator."""
    merge = visual_merge_size(processor)
    all_images = []
    counts = []
    for item in batch:
        images = list(item.get("images") or [])
        counts.append(len(images))
        all_images.extend(images)
    vis = None
    if all_images:
        image_processor = getattr(processor, "image_processor", None)
        if image_processor is None:
            raise RuntimeError("packed token batch has images but the processor has no image_processor")
        vis = image_processor(all_images, return_tensors="pt")
        if "pixel_values" not in vis or "image_grid_thw" not in vis:
            raise RuntimeError("image_processor did not return pixel_values and image_grid_thw")
    grids_all = None
    pixels_all = None
    if vis is not None:
        grids_all = _grid_rows(vis["image_grid_thw"])
        pixels_all = _visual_tensor(vis["pixel_values"])
    prepared = []
    img_offset = 0
    pix_offset = 0
    for item, n_img in zip(batch, counts):
        seq = {
            "id": item.get("id"),
            "input_ids": item["input_ids"],
            "labels": item["labels"],
            "lengths": item.get("lengths"),
            "precomputed": True,
        }
        if n_img:
            grids = grids_all[img_offset : img_offset + n_img]
            n_patches = tokens_from_grid(grids, merge) * (merge ** 2)
            seq["image_grid_thw"] = grids
            seq["pixel_values"] = pixels_all[pix_offset : pix_offset + n_patches]
            seq["visual_keys"] = ["pixel_values", "image_grid_thw"]
            img_offset += n_img
            pix_offset += n_patches
        prepared.append(seq)
    return prepared

def _collate_precomputed(processor, batch: list[dict[str, Any]], device):
    """Pad precomputed token tensors and concatenate official visual tensors.

    A row whose ``lengths`` list has one entry is one document: the mask is
    ones over the real tokens and zeros over the pad. A row that packs several
    documents is flattened with the other packed rows so each document is its
    own causal sequence. Never opens a JPEG and never calls image_processor.
    """
    import torch

    if any(_document_lengths(item) for item in batch):
        return _collate_precomputed_packed(processor, batch, device)

    pad_id = _pad_token_id(processor)
    max_len = max(_seq_len(item) for item in batch)
    input_ids = []
    labels = []
    attention = []
    visual: dict[str, list] = {}
    for item in batch:
        ids = _as_1d_long(item["input_ids"])
        lab = _as_1d_long(item["labels"])
        length = int(ids.shape[0])
        pad = max_len - length
        if pad < 0:
            raise RuntimeError("precomputed sequence longer than collate max_len")
        if pad:
            ids = torch.nn.functional.pad(ids, (0, pad), value=pad_id)
            lab = torch.nn.functional.pad(lab, (0, pad), value=-100)
        attn = torch.ones(length, dtype=torch.long)
        if pad:
            attn = torch.nn.functional.pad(attn, (0, pad), value=0)
        input_ids.append(ids)
        labels.append(lab)
        attention.append(attn)
        keys = item.get("visual_keys") or [
            key for key in ("pixel_values", "image_grid_thw") if key in item
        ]
        for key in keys:
            if key not in item:
                raise RuntimeError(f"precomputed sequence missing visual tensor {key!r}")
            visual.setdefault(key, []).append(_visual_tensor(item[key]))
    stacked_ids = torch.stack(input_ids, dim=0)
    image_tid = image_token_id_from_processor(processor)
    video_tid = video_token_id_from_processor(processor)
    mm_types = mm_token_type_ids_for_input_ids(
        stacked_ids, image_token_id=image_tid, video_token_id=video_tid
    )
    tensors = {
        "input_ids": stacked_ids.to(device=device, non_blocking=True),
        "labels": torch.stack(labels, dim=0).to(device=device, non_blocking=True),
        "attention_mask": torch.stack(attention, dim=0).to(device=device, non_blocking=True),
        "mm_token_type_ids": mm_types.to(device=device, non_blocking=True),
    }
    for key, values in visual.items():
        cat = torch.cat(values, dim=0)
        dtype = torch.bfloat16 if key == "pixel_values" else cat.dtype
        tensors[key] = cat.to(device=device, dtype=dtype, non_blocking=True)
    if "image_grid_thw" in tensors:
        merge = visual_merge_size(processor)
        n_tokens = count_token_ids(stacked_ids, image_tid)
        n_feat = tokens_from_grid(tensors["image_grid_thw"], merge)
        if n_tokens != n_feat:
            raise RuntimeError(
                f"collate image tokens and grid features do not match: "
                f"tokens={n_tokens}, features={n_feat}, batch={len(batch)}"
            )
    return tensors

def _collate(processor, batch: list[dict[str, Any]], device):
    import torch

    if batch and _is_precomputed_item(batch[0]):
        return _collate_precomputed(processor, batch, device)
    if any(_document_lengths(item) for item in batch):
        return _collate_precomputed(processor, _token_lists_to_precomputed(processor, batch), device)

    pad_id = _pad_token_id(processor)
    max_len = max(len(item["input_ids"]) for item in batch)
    input_ids = []
    labels = []
    attention = []
    images = []
    for item in batch:
        ids = item["input_ids"]
        lab = item["labels"]
        pad = max_len - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(lab + [-100] * pad)
        attention.append([1] * len(ids) + [0] * pad)
        images.extend(item.get("images") or [])
    tensors = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention, dtype=torch.long, device=device),
    }
    if images and hasattr(processor, "image_processor"):
        try:
            vis = processor.image_processor(images, return_tensors="pt")
            for key, value in vis.items():
                if hasattr(value, "to"):
                    tensors[key] = value.to(device, non_blocking=True)
        except Exception:
            tensors["_images"] = images
    else:
        tensors["_images"] = images
    return tensors

def _pad_token_id(processor) -> int:
    tok = getattr(processor, "tokenizer", processor)
    pad = getattr(tok, "pad_token_id", None)
    if pad is None:
        pad = getattr(tok, "eos_token_id", 0)
    return int(pad or 0)

def _counted_tokens(tensors: dict[str, Any]) -> int:
    mask = tensors.get("attention_mask")
    if hasattr(mask, "ndim") and mask.ndim == 2:
        return int(mask.sum().item())
    return int(tensors["input_ids"].numel())

def _forward_batch(model, processor, batch: list[dict[str, Any]], device) -> tuple[Any, int]:
    tensors = _collate(processor, batch, device)
    images = tensors.pop("_images", None)
    n_tokens = _counted_tokens(tensors)
    if images is not None and "pixel_values" not in tensors:
        losses = []
        tokens = 0
        for item in batch:
            loss, n = _forward_one(model, processor, item, device)
            losses.append(loss)
            tokens += n
        loss = sum(losses) / len(losses)
        return loss, tokens
    out = model(**tensors)
    return out.loss, n_tokens

def _forward_one(model, processor, item: dict[str, Any], device) -> tuple[Any, int]:
    import torch

    tensors = _collate(processor, [item], device)
    tensors.pop("_images", None)
    n_tokens = _counted_tokens(tensors)
    out = model(**tensors)
    return out.loss, n_tokens

def _probe_step(model, processor, sequences: list[dict[str, Any]], batch_size: int, device) -> dict[str, Any]:
    import torch

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    model.train()
    ranked = sorted(sequences, key=_memory_rank, reverse=True)
    batch = ranked[:batch_size]
    if len(batch) < batch_size:
        while len(batch) < batch_size:
            batch.append(ranked[len(batch) % len(ranked)])
    print(f"max-batch probe trying batch_size={batch_size} ...", flush=True)
    loss, n_tokens = _forward_batch(model, processor, batch, device)
    loss.backward()
    model.zero_grad(set_to_none=True)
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
    return {"peak_memory_bytes": peak, "tokens": sum(_seq_len(s) for s in batch)}

def _maybe_cache_vision(model, tokenized: list[dict[str, Any]], *, enabled: bool) -> dict[str, Any]:
    """Best-effort cache of frozen vision embeddings.

    The official Qwen3.5 forward accepts ``pixel_values`` each step. A stable
    public hook to inject precomputed image embeddings is not documented on the
    model card, so this is attempted and recorded. A failure leaves training on
    the official pixel_values path. Any speedup figure is only labeled
    ``measured`` after a successful cache hit during a real run.
    """
    if not enabled:
        return {"used": False, "reason": "disabled by caller"}
    hook = getattr(model, "get_image_features", None)
    if hook is None:
        hook = getattr(getattr(model, "base_model", None), "get_image_features", None)
    if hook is None:
        return {
            "used": False,
            "reason": (
                "no public get_image_features hook on the loaded model; "
                "training will recompute the frozen vision tower each step. "
                "Estimated (not measured) saving if a cache were hooked: one "
                "vision forward per unique image instead of per epoch step."
            ),
        }
    return {
        "used": False,
        "reason": (
            "get_image_features exists but injecting cached embeddings into the "
            "training forward is not on the official card; left unused to avoid "
            "a silent correctness bug. Estimated (not measured)."
        ),
        "hook_present": True,
    }

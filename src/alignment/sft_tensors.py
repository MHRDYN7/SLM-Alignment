"""CPU-side SFT tensor cache for Qwen/Qwen3.5-4B.

This module does not import Modal and does not start a GPU job. It builds
the same tensors the official SFT path uses:

- ``alignment.modeling._tokenize_row`` / ``_apply_chat`` / ``_open_image``
  for ``input_ids``, prompt-masked ``labels``, and sequence length
- ``processor.image_processor(..., return_tensors="pt")`` as in
  ``alignment.modeling._collate`` for the visual tensors the model forward
  actually consumes (``pixel_values`` and any sibling keys)

A later GPU job should load this bundle from the volume and pass the
tensors straight into the model, with no on-the-fly JPEG processing.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

BUNDLE_DIRNAME = "sft_tensors"
PROCESSOR_DIRNAME = "processor"
SHARDS_DIRNAME = "shards"
ROWS_NAME = "rows.jsonl"
MANIFEST_NAME = "MANIFEST.json"
READY_NAME = "READY"
SHARD_SIZE = 50
BASE_MODEL = "Qwen/Qwen3.5-4B"

def bundle_root(volume_root: Path | str) -> Path:
    return Path(volume_root) / BUNDLE_DIRNAME

def processor_dir(root: Path | str) -> Path:
    return Path(root) / PROCESSOR_DIRNAME

def shards_dir(root: Path | str) -> Path:
    return Path(root) / SHARDS_DIRNAME

def shard_name(split: str, index: int) -> str:
    return f"{split}-{index:03d}.safetensors"

def human_bytes(n: int) -> str:
    size = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if size < 1024 or unit == "TB":
            if unit == "B":
                return f"{int(size)} B"
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{n} B"

def inventory_files(path: Path | str) -> list[dict[str, Any]]:
    root = Path(path)
    items: list[dict[str, Any]] = []
    if root.is_file():
        items.append({"path": str(root), "bytes": root.stat().st_size, "size": human_bytes(root.stat().st_size)})
        return items
    if not root.exists():
        return items
    for p in sorted(root.rglob("*")):
        if p.is_file():
            n = p.stat().st_size
            items.append({"path": str(p), "bytes": n, "size": human_bytes(n)})
    return items

def _as_cpu_tensor(value: Any):
    import torch

    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        if tensor.ndim > 0 and tensor.shape[0] == 1 and tensor.ndim >= 1:
            pass
        return tensor
    return torch.as_tensor(value).cpu().contiguous()

def process_row(processor, row: dict[str, Any], *, data_root: Path | str | None) -> dict[str, Any]:
    """Tokenize one locked SFT row and run the official image_processor path."""
    from alignment.modeling import _tokenize_row

    data_root = None if data_root is None else Path(data_root)
    tokenized = _tokenize_row(processor, row, data_root=data_root)
    images = list(tokenized.get("images") or [])
    if not images:
        raise RuntimeError(f"row {row.get('id')!r} produced no images")
    if not hasattr(processor, "image_processor") or processor.image_processor is None:
        raise RuntimeError("processor has no image_processor; cannot build official visual tensors")
    visual = processor.image_processor(images, return_tensors="pt")
    tensors: dict[str, Any] = {
        "input_ids": _as_cpu_tensor(tokenized["input_ids"]),
        "labels": _as_cpu_tensor(tokenized["labels"]),
    }
    if tensors["input_ids"].ndim != 1:
        tensors["input_ids"] = tensors["input_ids"].reshape(-1)
    if tensors["labels"].ndim != 1:
        tensors["labels"] = tensors["labels"].reshape(-1)
    if int(tensors["input_ids"].numel()) == 0 or int(tensors["labels"].numel()) == 0:
        raise RuntimeError(f"row {row.get('id')!r} produced empty token tensors")
    if tensors["input_ids"].shape != tensors["labels"].shape:
        raise RuntimeError(
            f"row {row.get('id')!r} input_ids/labels shape mismatch: "
            f"{tuple(tensors['input_ids'].shape)} vs {tuple(tensors['labels'].shape)}"
        )
    visual_keys: list[str] = []
    for key, value in visual.items():
        tensor = _as_cpu_tensor(value)
        if int(tensor.numel()) == 0:
            raise RuntimeError(f"row {row.get('id')!r} visual tensor {key!r} is empty")
        tensors[key] = tensor
        visual_keys.append(key)
    if "pixel_values" not in tensors:
        raise RuntimeError(f"row {row.get('id')!r} image_processor did not return pixel_values")
    length = int(tensors["input_ids"].shape[0])
    n_supervised = int((tensors["labels"] != -100).sum().item())
    shapes = {k: list(v.shape) for k, v in tensors.items()}
    dtypes = {k: str(v.dtype).replace("torch.", "") for k, v in tensors.items()}
    return {
        "id": row.get("id"),
        "image": row.get("image"),
        "length": length,
        "n_supervised": n_supervised,
        "visual_keys": visual_keys,
        "shapes": shapes,
        "dtypes": dtypes,
        "tensors": tensors,
    }

def _tensor_prefix(row_id: str) -> str:
    if not row_id or "/" in row_id or "\\" in row_id:
        raise RuntimeError(f"unusable row id for safetensors key: {row_id!r}")
    return row_id

def save_shard(path: Path, rows: list[dict[str, Any]]) -> None:
    from safetensors.torch import save_file

    path.parent.mkdir(parents=True, exist_ok=True)
    packed: dict[str, Any] = {}
    for item in rows:
        prefix = _tensor_prefix(str(item["id"]))
        for key, tensor in item["tensors"].items():
            packed[f"{prefix}/{key}"] = tensor
    save_file(packed, str(path))

def load_shard(path: Path | str) -> dict[str, dict[str, Any]]:
    from safetensors.torch import load_file

    raw = load_file(str(path))
    grouped: dict[str, dict[str, Any]] = {}
    for key, tensor in raw.items():
        if "/" not in key:
            raise RuntimeError(f"unexpected tensor key in {path}: {key!r}")
        row_id, name = key.split("/", 1)
        grouped.setdefault(row_id, {})[name] = tensor
    return grouped

def row_record(item: dict[str, Any], *, split: str, shard: str) -> dict[str, Any]:
    return {
        "id": item["id"],
        "split": split,
        "shard": shard,
        "image": item.get("image"),
        "length": item["length"],
        "n_supervised": item["n_supervised"],
        "visual_keys": list(item["visual_keys"]),
        "shapes": item["shapes"],
        "dtypes": item["dtypes"],
    }

def write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def save_processor(processor, root: Path | str) -> Path:
    dest = processor_dir(root)
    dest.mkdir(parents=True, exist_ok=True)
    processor.save_pretrained(dest)
    return dest

def load_processor(root: Path | str):
    from transformers import AutoProcessor

    dest = processor_dir(root)
    return AutoProcessor.from_pretrained(dest, trust_remote_code=True)

def iter_split(root: Path | str, split: str, records: list[dict[str, Any]] | None = None) -> Iterator[dict[str, Any]]:
    root = Path(root)
    if records is None:
        records = [row for row in read_jsonl(root / ROWS_NAME) if row.get("split") == split]
    by_shard: dict[str, list[dict[str, Any]]] = {}
    for rec in records:
        by_shard.setdefault(rec["shard"], []).append(rec)
    for shard_rel, shard_records in by_shard.items():
        tensors = load_shard(root / shard_rel)
        for rec in shard_records:
            row_id = rec["id"]
            if row_id not in tensors:
                raise RuntimeError(f"row {row_id} missing from shard {shard_rel}")
            yield {"record": rec, "tensors": tensors[row_id]}

def verify_bundle(
    root: Path | str,
    *,
    train_ids: list[str],
    holdout_ids: list[str],
) -> dict[str, Any]:
    """Reload shards and the saved processor. Raises on any contract failure."""
    root = Path(root)
    problems: list[str] = []
    records = read_jsonl(root / ROWS_NAME)
    by_id = {row["id"]: row for row in records}
    if len(by_id) != len(records):
        problems.append("rows.jsonl has duplicate ids")

    expected = {"train": list(train_ids), "holdout": list(holdout_ids)}
    found = {"train": [r["id"] for r in records if r.get("split") == "train"], "holdout": [r["id"] for r in records if r.get("split") == "holdout"]}
    for split, want in expected.items():
        got = found[split]
        if len(got) != len(want):
            problems.append(f"{split} tensor count {len(got)} != jsonl count {len(want)}")
        if set(got) != set(want):
            missing = sorted(set(want) - set(got))
            extra = sorted(set(got) - set(want))
            if missing:
                problems.append(f"{split} missing {len(missing)} ids, first={missing[:5]}")
            if extra:
                problems.append(f"{split} has {len(extra)} unexpected ids, first={extra[:5]}")
        if got != want:
            problems.append(f"{split} row order does not match JSONL")

    train_set, hold_set = set(train_ids), set(holdout_ids)
    overlap = train_set & hold_set
    if overlap:
        problems.append(f"train/holdout jsonl overlap: {len(overlap)}")
    rec_overlap = set(found["train"]) & set(found["holdout"])
    if rec_overlap:
        problems.append(f"train/holdout tensor overlap: {len(rec_overlap)}")

    checked = 0
    empty = 0
    zero_supervised = 0
    shape_mismatch = 0
    visual_keys: dict[str, int] = {}
    length_min = None
    length_max = None
    for split in ("train", "holdout"):
        split_records = [r for r in records if r.get("split") == split]
        try:
            loaded = list(iter_split(root, split, split_records))
        except Exception as exc:
            problems.append(f"failed to reload {split} shards: {type(exc).__name__}: {exc}")
            continue
        for item in loaded:
            rec = item["record"]
            tensors = item["tensors"]
            checked += 1
            ids = tensors.get("input_ids")
            labels = tensors.get("labels")
            if ids is None or labels is None or int(ids.numel()) == 0 or int(labels.numel()) == 0:
                empty += 1
                continue
            if tuple(ids.shape) != tuple(labels.shape) or int(ids.shape[0]) != int(rec["length"]):
                shape_mismatch += 1
            n_sup = int((labels != -100).sum().item())
            if n_sup == 0:
                zero_supervised += 1
            if "pixel_values" not in tensors or int(tensors["pixel_values"].numel()) == 0:
                empty += 1
            for key, tensor in tensors.items():
                expected_shape = rec.get("shapes", {}).get(key)
                if expected_shape is not None and list(tensor.shape) != list(expected_shape):
                    shape_mismatch += 1
                if int(tensor.numel()) == 0:
                    empty += 1
            for key in rec.get("visual_keys") or []:
                visual_keys[key] = visual_keys.get(key, 0) + 1
            length_min = int(rec["length"]) if length_min is None else min(length_min, int(rec["length"]))
            length_max = int(rec["length"]) if length_max is None else max(length_max, int(rec["length"]))

    if empty:
        problems.append(f"{empty} missing or empty tensors")
    if shape_mismatch:
        problems.append(f"{shape_mismatch} shape mismatches between manifest and reloaded tensors")
    if zero_supervised:
        problems.append(f"{zero_supervised} rows have zero supervised (non -100) label tokens")

    processor_ok = False
    processor_files: list[str] = []
    try:
        proc = load_processor(root)
        processor_ok = proc is not None
        processor_files = [str(p.relative_to(processor_dir(root))) for p in sorted(processor_dir(root).rglob("*")) if p.is_file()]
        if not processor_files:
            problems.append("processor directory has no files")
    except Exception as exc:
        problems.append(f"AutoProcessor.from_pretrained failed: {type(exc).__name__}: {exc}")

    return {
        "ok": not problems,
        "problems": problems,
        "checked_rows": checked,
        "train": len(found["train"]),
        "holdout": len(found["holdout"]),
        "empty": empty,
        "zero_supervised": zero_supervised,
        "shape_mismatch": shape_mismatch,
        "length_min": length_min,
        "length_max": length_max,
        "visual_keys": visual_keys,
        "processor_ok": processor_ok,
        "processor_files": processor_files,
    }

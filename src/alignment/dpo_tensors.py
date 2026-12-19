"""CPU-side DPO tensor cache for Qwen/Qwen3.5-4B.

Builds chosen/rejected token tensors and official visual tensors for the
locked capped1050 DPO pairs. A later GPU job must load this bundle and
pass the tensors straight into the model, with no on-the-fly JPEG
processing.

This module does not import Modal and does not start a GPU job.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

from alignment.sft_tensors import (
    BASE_MODEL,
    MANIFEST_NAME,
    READY_NAME,
    ROWS_NAME,
    SHARDS_DIRNAME,
    SHARD_SIZE,
    _as_cpu_tensor,
    _tensor_prefix,
    human_bytes,
    inventory_files,
    load_processor,
    load_shard,
    process_row,
    read_jsonl,
    save_processor,
    save_shard,
    shard_name,
    write_jsonl,
)

BUNDLE_DIRNAME = "dpo_tensors"
PROCESSOR_DIRNAME = "processor"

def bundle_root(volume_root: Path | str) -> Path:
    return Path(volume_root) / BUNDLE_DIRNAME

def processor_dir(root: Path | str) -> Path:
    return Path(root) / PROCESSOR_DIRNAME

def shards_dir(root: Path | str) -> Path:
    return Path(root) / SHARDS_DIRNAME

def process_pair(processor, row: dict[str, Any], *, data_root: Path | str | None) -> dict[str, Any]:
    """Tokenize chosen and rejected sides; run the official image_processor once."""
    chosen_text = row.get("chosen")
    rejected_text = row.get("rejected")
    if not chosen_text or not rejected_text:
        raise RuntimeError(f"row {row.get('id')!r} is missing chosen or rejected text")
    chosen_row = dict(row)
    chosen_row["target"] = chosen_text
    rejected_row = dict(row)
    rejected_row["target"] = rejected_text
    chosen = process_row(processor, chosen_row, data_root=data_root)
    rejected = process_row(processor, rejected_row, data_root=data_root)
    visual_keys = list(chosen["visual_keys"])
    tensors: dict[str, Any] = {
        "chosen_input_ids": chosen["tensors"]["input_ids"],
        "chosen_labels": chosen["tensors"]["labels"],
        "rejected_input_ids": rejected["tensors"]["input_ids"],
        "rejected_labels": rejected["tensors"]["labels"],
    }
    for key in visual_keys:
        tensors[key] = chosen["tensors"][key]
    if "pixel_values" not in tensors or "image_grid_thw" not in tensors:
        raise RuntimeError(f"row {row.get('id')!r} is missing official visual tensors")
    shapes = {k: list(v.shape) for k, v in tensors.items()}
    dtypes = {k: str(v.dtype).replace("torch.", "") for k, v in tensors.items()}
    return {
        "id": row.get("id"),
        "image": row.get("image"),
        "chosen_length": chosen["length"],
        "rejected_length": rejected["length"],
        "chosen_n_supervised": chosen["n_supervised"],
        "rejected_n_supervised": rejected["n_supervised"],
        "length": chosen["length"] + rejected["length"],
        "n_supervised": chosen["n_supervised"] + rejected["n_supervised"],
        "visual_keys": visual_keys,
        "shapes": shapes,
        "dtypes": dtypes,
        "tensors": tensors,
    }

def row_record(item: dict[str, Any], *, split: str, shard: str) -> dict[str, Any]:
    return {
        "id": item["id"],
        "split": split,
        "shard": shard,
        "image": item.get("image"),
        "chosen_length": item["chosen_length"],
        "rejected_length": item["rejected_length"],
        "chosen_n_supervised": item["chosen_n_supervised"],
        "rejected_n_supervised": item["rejected_n_supervised"],
        "length": item["length"],
        "n_supervised": item["n_supervised"],
        "visual_keys": list(item["visual_keys"]),
        "shapes": item["shapes"],
        "dtypes": item["dtypes"],
    }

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
) -> dict[str, Any]:
    """Reload shards and the saved processor. Raises nothing; reports problems."""
    root = Path(root)
    problems: list[str] = []
    records = read_jsonl(root / ROWS_NAME)
    by_id = {row["id"]: row for row in records}
    if len(by_id) != len(records):
        problems.append("rows.jsonl has duplicate ids")

    found = [r["id"] for r in records if r.get("split") == "train"]
    if len(found) != len(train_ids):
        problems.append(f"train tensor count {len(found)} != jsonl count {len(train_ids)}")
    if set(found) != set(train_ids):
        missing = sorted(set(train_ids) - set(found))
        extra = sorted(set(found) - set(train_ids))
        if missing:
            problems.append(f"train missing {len(missing)} ids, first={missing[:5]}")
        if extra:
            problems.append(f"train has {len(extra)} unexpected ids, first={extra[:5]}")
    if found != list(train_ids):
        problems.append("train row order does not match JSONL")

    checked = 0
    empty = 0
    zero_supervised = 0
    shape_mismatch = 0
    visual_keys: dict[str, int] = {}
    chosen_min = chosen_max = None
    rejected_min = rejected_max = None
    try:
        loaded = list(iter_split(root, "train", [r for r in records if r.get("split") == "train"]))
    except Exception as exc:
        problems.append(f"failed to reload train shards: {type(exc).__name__}: {exc}")
        loaded = []
    required = (
        "chosen_input_ids",
        "chosen_labels",
        "rejected_input_ids",
        "rejected_labels",
        "pixel_values",
        "image_grid_thw",
    )
    for item in loaded:
        rec = item["record"]
        tensors = item["tensors"]
        checked += 1
        for key in required:
            if key not in tensors or int(tensors[key].numel()) == 0:
                empty += 1
        c_ids = tensors.get("chosen_input_ids")
        c_lab = tensors.get("chosen_labels")
        r_ids = tensors.get("rejected_input_ids")
        r_lab = tensors.get("rejected_labels")
        if c_ids is None or c_lab is None or r_ids is None or r_lab is None:
            continue
        if tuple(c_ids.shape) != tuple(c_lab.shape) or int(c_ids.shape[0]) != int(rec["chosen_length"]):
            shape_mismatch += 1
        if tuple(r_ids.shape) != tuple(r_lab.shape) or int(r_ids.shape[0]) != int(rec["rejected_length"]):
            shape_mismatch += 1
        c_sup = int((c_lab != -100).sum().item())
        r_sup = int((r_lab != -100).sum().item())
        if c_sup == 0 or r_sup == 0:
            zero_supervised += 1
        for key, tensor in tensors.items():
            expected_shape = rec.get("shapes", {}).get(key)
            if expected_shape is not None and list(tensor.shape) != list(expected_shape):
                shape_mismatch += 1
            if int(tensor.numel()) == 0:
                empty += 1
        for key in rec.get("visual_keys") or []:
            visual_keys[key] = visual_keys.get(key, 0) + 1
        cl = int(rec["chosen_length"])
        rl = int(rec["rejected_length"])
        chosen_min = cl if chosen_min is None else min(chosen_min, cl)
        chosen_max = cl if chosen_max is None else max(chosen_max, cl)
        rejected_min = rl if rejected_min is None else min(rejected_min, rl)
        rejected_max = rl if rejected_max is None else max(rejected_max, rl)

    if empty:
        problems.append(f"{empty} missing or empty tensors")
    if shape_mismatch:
        problems.append(f"{shape_mismatch} shape mismatches between manifest and reloaded tensors")
    if zero_supervised:
        problems.append(f"{zero_supervised} sides have zero supervised (non -100) label tokens")

    processor_ok = False
    processor_files: list[str] = []
    try:
        proc = load_processor(root)
        processor_ok = proc is not None
        processor_files = [
            str(p.relative_to(processor_dir(root)))
            for p in sorted(processor_dir(root).rglob("*"))
            if p.is_file()
        ]
        if not processor_files:
            problems.append("processor directory has no files")
    except Exception as exc:
        problems.append(f"AutoProcessor.from_pretrained failed: {type(exc).__name__}: {exc}")

    return {
        "ok": not problems,
        "problems": problems,
        "checked_rows": checked,
        "train": len(found),
        "empty": empty,
        "zero_supervised": zero_supervised,
        "shape_mismatch": shape_mismatch,
        "chosen_length_min": chosen_min,
        "chosen_length_max": chosen_max,
        "rejected_length_min": rejected_min,
        "rejected_length_max": rejected_max,
        "visual_keys": visual_keys,
        "processor_ok": processor_ok,
        "processor_files": processor_files,
    }

__all__ = [
    "BASE_MODEL",
    "BUNDLE_DIRNAME",
    "MANIFEST_NAME",
    "READY_NAME",
    "ROWS_NAME",
    "SHARD_SIZE",
    "bundle_root",
    "human_bytes",
    "inventory_files",
    "iter_split",
    "load_processor",
    "process_pair",
    "processor_dir",
    "read_jsonl",
    "row_record",
    "save_processor",
    "save_shard",
    "shard_name",
    "shards_dir",
    "verify_bundle",
    "write_jsonl",
]

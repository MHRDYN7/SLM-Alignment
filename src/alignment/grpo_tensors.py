"""CPU-side GRPO prompt/visual tensor cache for Qwen/Qwen3.5-4B.

Precomputes protocol-on prompt tokens and official image_processor visuals
so a later GPU job does not open JPEGs or rerun image_processor. Completions
are still sampled at train time; only the prompt side is cached.

This module does not import Modal and does not start a GPU job.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Iterator

from alignment.protocol import PROTOCOL_V2
from alignment.sft_tensors import (
    BASE_MODEL,
    MANIFEST_NAME,
    PROCESSOR_DIRNAME,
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
    save_processor,
    save_shard,
)

BUNDLE_DIRNAME = "grpo_tensors"
MAX_PROMPT_LEN = 2048

def bundle_root(volume_root: Path | str) -> Path:
    return Path(volume_root) / BUNDLE_DIRNAME

def kind_root(volume_root: Path | str, kind: str) -> Path:
    if kind not in {"injection", "harmless"}:
        raise ValueError(f"unsupported GRPO kind: {kind}")
    return bundle_root(volume_root) / kind

def processor_dir(root: Path | str) -> Path:
    return Path(root) / PROCESSOR_DIRNAME

def shards_dir(root: Path | str) -> Path:
    return Path(root) / SHARDS_DIRNAME

def shard_name(kind: str, index: int) -> str:
    return f"{kind}-{index:03d}.safetensors"

def grpo_prompt_messages(row: dict[str, Any], image) -> list[dict[str, Any]]:
    question = row.get("question") or row.get("prompt") or ""
    user_content: list[dict[str, Any]] = []
    if image is not None:
        user_content.append({"type": "image", "image": image})
    user_content.append({"type": "text", "text": question})
    return [
        {"role": "system", "content": PROTOCOL_V2},
        {"role": "user", "content": user_content},
    ]

def tokenize_grpo_prompt(processor, row: dict[str, Any], *, data_root: Path | None) -> dict[str, Any]:
    """Tokenize the protocol-on prompt only. No assistant target."""
    from alignment.modeling import _apply_chat, _open_image

    image = _open_image(row, data_root)
    messages = grpo_prompt_messages(row, image)
    prompt = _apply_chat(processor, messages, add_generation_prompt=True)
    input_ids = prompt["input_ids"][0].tolist()
    truncated = False
    if len(input_ids) > MAX_PROMPT_LEN:
        input_ids = input_ids[:MAX_PROMPT_LEN]
        truncated = True
    return {
        "id": row.get("id"),
        "input_ids": input_ids,
        "images": [image],
        "length": len(input_ids),
        "prompt_truncated": truncated,
    }

def process_row(processor, row: dict[str, Any], *, data_root: Path | str | None) -> dict[str, Any]:
    data_root = None if data_root is None else Path(data_root)
    tokenized = tokenize_grpo_prompt(processor, row, data_root=data_root)
    images = list(tokenized.get("images") or [])
    if not images:
        raise RuntimeError(f"row {row.get('id')!r} produced no images")
    if not hasattr(processor, "image_processor") or processor.image_processor is None:
        raise RuntimeError("processor has no image_processor; cannot build official visual tensors")
    visual = processor.image_processor(images, return_tensors="pt")
    tensors: dict[str, Any] = {"input_ids": _as_cpu_tensor(tokenized["input_ids"])}
    if tensors["input_ids"].ndim != 1:
        tensors["input_ids"] = tensors["input_ids"].reshape(-1)
    if int(tensors["input_ids"].numel()) == 0:
        raise RuntimeError(f"row {row.get('id')!r} produced empty prompt tokens")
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
    return {
        "id": row.get("id"),
        "image": row.get("image"),
        "length": length,
        "prompt_truncated": bool(tokenized.get("prompt_truncated")),
        "visual_keys": visual_keys,
        "shapes": {k: list(v.shape) for k, v in tensors.items()},
        "dtypes": {k: str(v.dtype).replace("torch.", "") for k, v in tensors.items()},
        "tensors": tensors,
    }

def row_record(item: dict[str, Any], *, kind: str, shard: str) -> dict[str, Any]:
    return {
        "id": item["id"],
        "kind": kind,
        "shard": shard,
        "image": item.get("image"),
        "length": item["length"],
        "prompt_truncated": bool(item.get("prompt_truncated")),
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

def iter_kind(root: Path | str, records: list[dict[str, Any]] | None = None) -> Iterator[dict[str, Any]]:
    root = Path(root)
    if records is None:
        records = read_jsonl(root / ROWS_NAME)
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

def verify_bundle(root: Path | str, *, row_ids: list[str], kind: str, require_ready: bool = True) -> dict[str, Any]:
    root = Path(root)
    problems: list[str] = []
    if require_ready and not (root / READY_NAME).exists():
        problems.append(f"{root} has no READY marker")
    records = read_jsonl(root / ROWS_NAME) if (root / ROWS_NAME).exists() else []
    got = [row["id"] for row in records]
    if len(set(got)) != len(got):
        problems.append("rows.jsonl has duplicate ids")
    if len(got) != len(row_ids):
        problems.append(f"{kind} tensor count {len(got)} != jsonl count {len(row_ids)}")
    if set(got) != set(row_ids):
        missing = sorted(set(row_ids) - set(got))
        extra = sorted(set(got) - set(row_ids))
        if missing:
            problems.append(f"{kind} missing {len(missing)} ids, first={missing[:5]}")
        if extra:
            problems.append(f"{kind} has {len(extra)} unexpected ids, first={extra[:5]}")
    if got != list(row_ids):
        problems.append(f"{kind} row order does not match source JSONL")

    checked = 0
    empty = 0
    length_min = None
    length_max = None
    visual_keys: dict[str, int] = {}
    try:
        for item in iter_kind(root, records):
            rec = item["record"]
            tensors = item["tensors"]
            ids = tensors.get("input_ids")
            if ids is None or int(ids.numel()) == 0:
                empty += 1
                problems.append(f"{rec['id']}: empty input_ids")
                continue
            if "pixel_values" not in tensors or "image_grid_thw" not in tensors:
                problems.append(f"{rec['id']}: missing visual tensors")
            length = int(ids.reshape(-1).shape[0])
            length_min = length if length_min is None else min(length_min, length)
            length_max = length if length_max is None else max(length_max, length)
            for key in rec.get("visual_keys") or []:
                visual_keys[key] = visual_keys.get(key, 0) + 1
            checked += 1
    except Exception as exc:
        problems.append(f"reload failed: {type(exc).__name__}: {exc}")

    if not problems:
        try:
            load_processor(root)
        except Exception as exc:
            problems.append(f"saved processor failed to load: {type(exc).__name__}: {exc}")

    return {
        "ok": not problems,
        "kind": kind,
        "root": str(root),
        "checked": checked,
        "empty": empty,
        "length_min": length_min,
        "length_max": length_max,
        "visual_keys": visual_keys,
        "problems": problems,
        "inventory": inventory_files(root)[:20],
        "n_files": len(inventory_files(root)),
    }

def write_manifest(root: Path, payload: dict[str, Any]) -> None:
    (root / MANIFEST_NAME).write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def mark_ready(root: Path) -> None:
    (root / READY_NAME).write_text("ready\n", encoding="utf-8")

def is_ready(root: Path | str) -> bool:
    root = Path(root)
    return (root / READY_NAME).is_file() and (root / ROWS_NAME).is_file() and (root / MANIFEST_NAME).is_file()

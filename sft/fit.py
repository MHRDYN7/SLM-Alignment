"""Locked SFT entry used by Modal and Colab.

Loads JSONL from a data root, checks the SFT row contract, and only then
calls ``alignment.modeling``. Default ``execute=False`` does not load a
model and does not start a GPU job. This file does not import Modal.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

from alignment.budget import CAPS
from alignment.modeling import (
    SFTDataNotReady,
    fit_sft_rows,
    plan_sft_fit,
)
from alignment.sft_tensors import (
    MANIFEST_NAME,
    READY_NAME,
    ROWS_NAME,
    iter_split,
    load_processor,
    read_jsonl,
)

TRAIN_NAME = "sft_train.jsonl"
HOLDOUT_NAME = "sft_holdout.jsonl"
READY_MARKERS = (
    "SFT_READY",
    "READY",
    "READY.txt",
    "sft.READY",
    "status.json",
    "ready.json",
    "manifest.json",
)
BUNDLE_DIRS = (
    "capped1050",
    "locked/capped1050",
    "locked",
    "sft",
    "data/capped1050",
    "data/locked",
    "data",
    ".",
    "full",
)

def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def discover_data_root(vol_root: Path | str) -> Path | None:
    """Return the directory that contains both SFT JSONL files, if any."""
    vol_root = Path(vol_root)
    candidates: list[Path] = []
    for name in BUNDLE_DIRS:
        candidates.append(vol_root if name == "." else vol_root / name)
    if vol_root.is_dir():
        for child in sorted(vol_root.iterdir()):
            if child.is_dir():
                candidates.append(child)
    seen: set[Path] = set()
    found: list[Path] = []
    for path in candidates:
        try:
            resolved = path.resolve()
        except FileNotFoundError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if (path / TRAIN_NAME).is_file() and (path / HOLDOUT_NAME).is_file():
            found.append(path)
    if not found:
        return None
    def _rank(path: Path) -> tuple[int, str]:
        name = path.name
        if name == "capped1050" or path.parts[-1] == "capped1050":
            return (0, str(path))
        if name == "full":
            return (2, str(path))
        return (1, str(path))
    found.sort(key=_rank)
    return found[0]

def resolve_bundle_paths(path: Path | str) -> tuple[Path, Path]:
    """Return ``(jsonl_dir, image_root)``.

    The locked fetch writes JSONL under ``capped1050/`` and images at
    ``images/btv/...`` relative to the volume root (``/vol/locked``), not
    relative to ``capped1050/``. Prefer capped1050 over full/.
    """
    path = Path(path)
    jsonl_dir = path
    if (path / "capped1050" / TRAIN_NAME).is_file() and (path / "capped1050" / HOLDOUT_NAME).is_file():
        jsonl_dir = path / "capped1050"
    elif path.name != "capped1050":
        discovered = discover_data_root(path)
        if discovered is not None:
            jsonl_dir = discovered
    if jsonl_dir.name == "full" and (jsonl_dir.parent / "capped1050" / TRAIN_NAME).is_file():
        jsonl_dir = jsonl_dir.parent / "capped1050"
    image_root = jsonl_dir
    parent = jsonl_dir.parent
    if jsonl_dir.name == "capped1050" and (parent / "images").is_dir():
        image_root = parent
    elif not (jsonl_dir / "images").is_dir() and (parent / "images").is_dir():
        image_root = parent
    return jsonl_dir, image_root

def sft_problems(bundle: dict[str, Any], data_root: Path | str | None = None) -> list[str]:
    """Return problem strings for a locked SFT bundle. Empty means the bundle is valid.

    Uses ``alignment.locked.problems`` when that module exists (written by the
    fetch worker). Otherwise applies the SFT half of the 26 Nov row contract.
    """
    try:
        from alignment.locked import problems as locked_problems

        return list(locked_problems(bundle, data_root=None if data_root is None else Path(data_root)))
    except ImportError:
        return _local_sft_problems(bundle, None if data_root is None else Path(data_root))

def _local_sft_problems(bundle: dict[str, Any], data_root: Path | None) -> list[str]:
    from alignment.modeling import PAIR_SOURCES

    problems: list[str] = []
    train = list(bundle.get("sft_train") or [])
    holdout = list(bundle.get("sft_holdout") or [])
    if len(train) > CAPS["sft_train"]:
        problems.append(f"sft_train has {len(train)} rows; cap is {CAPS['sft_train']}")
    if len(holdout) > CAPS["sft_holdout"]:
        problems.append(f"sft_holdout has {len(holdout)} rows; cap is {CAPS['sft_holdout']}")
    if len(train) + len(holdout) > CAPS["sft_parents"]:
        problems.append(
            f"sft train+holdout is {len(train) + len(holdout)}; parent cap is {CAPS['sft_parents']}"
        )

    def _scan(rows: list[dict[str, Any]], label: str) -> set[str]:
        ids: set[str] = set()
        for index, row in enumerate(rows):
            tag = f"{label}[{index}]"
            rid = row.get("id")
            if not rid:
                problems.append(f"{tag} is missing id")
            elif rid in ids:
                problems.append(f"{tag} duplicates id {rid}")
            else:
                ids.add(str(rid))
            origin = row.get("origin")
            if origin in {"synthetic", "synthetic_template"}:
                problems.append(f"{tag} origin {origin} is not allowed")
            source = row.get("source")
            if source == "spa-vl" or source == "sqrti/SPA-VL":
                problems.append(f"{tag} source is spa-vl, which is out of the lock")
            elif source not in PAIR_SOURCES:
                problems.append(f"{tag} source {source!r} is not the locked pair repo")
            category = str(row.get("category") or "")
            config = str(row.get("config") or "")
            if category == "sexual_crimes" or config == "sexual_crimes":
                problems.append(f"{tag} is sexual_crimes")
            if category.startswith("J"):
                problems.append(f"{tag} category starts with J")
            if not (row.get("target") or "").strip():
                problems.append(f"{tag} has an empty target")
            if row.get("protocol_in_prompt"):
                problems.append(f"{tag} must keep protocol_in_prompt false")
            if row.get("cse3_id") is not None:
                problems.append(f"{tag} carries a cse3_id")
            image = row.get("image")
            if not image:
                if row.get("image_ref"):
                    problems.append(f"{tag} has image_ref but no image path")
                else:
                    problems.append(f"{tag} is missing image")
                continue
            if not isinstance(image, str):
                problems.append(f"{tag} image is not a relative path")
                continue
            path = Path(image)
            if path.is_absolute() or ".." in path.parts:
                problems.append(f"{tag} image must be a relative path under data_root")
                continue
            if data_root is not None:
                full = data_root / image
                if not full.is_file():
                    problems.append(f"{tag} image file is missing: {image}")
        return ids

    train_ids = _scan(train, "sft_train")
    hold_ids = _scan(holdout, "sft_holdout")
    overlap = train_ids & hold_ids
    if overlap:
        problems.append(f"train and holdout share ids: {sorted(overlap)[:5]}")
    return problems

def load_bundle(data_root: Path | str) -> dict[str, Any]:
    data_root = Path(data_root)
    train_path = data_root / TRAIN_NAME
    hold_path = data_root / HOLDOUT_NAME
    if not train_path.is_file() or not hold_path.is_file():
        raise SFTDataNotReady(
            f"expected {TRAIN_NAME} and {HOLDOUT_NAME} under {data_root}"
        )
    bundle = {
        "sft_train": load_jsonl(train_path),
        "sft_holdout": load_jsonl(hold_path),
        "data_root": data_root,
    }
    dpo_path = data_root / "dpo_pairs.jsonl"
    if dpo_path.is_file():
        bundle["dpo_pairs"] = load_jsonl(dpo_path)
    return bundle

def _ready_marker(data_root: Path) -> dict[str, Any] | None:
    for name in READY_MARKERS:
        path = data_root / name
        if not path.is_file():
            continue
        info: dict[str, Any] = {"path": str(path), "name": name}
        if name.endswith(".json"):
            try:
                info["payload"] = json.loads(path.read_text(encoding="utf-8"))
            except json.JSONDecodeError as exc:
                info["payload_error"] = str(exc)
        else:
            text = path.read_text(encoding="utf-8").strip()
            info["text"] = text[:500]
        return info
    return None

def inspect_data_root(vol_root: Path | str) -> dict[str, Any]:
    """Describe whether a volume (or local folder) has validated SFT data.

    This never starts a GPU job. A true ``ready`` value means train and
    holdout JSONL exist, images are on disk, and the SFT contract is clean.
    """
    vol_root = Path(vol_root)
    report: dict[str, Any] = {
        "vol_root": str(vol_root),
        "exists": vol_root.is_dir(),
        "data_root": None,
        "ready": False,
        "problems": [],
        "counts": {},
        "marker": None,
    }
    if not vol_root.is_dir():
        report["problems"] = [f"{vol_root} is not a directory"]
        return report
    try:
        jsonl_dir, image_root = resolve_bundle_paths(vol_root)
    except Exception:
        jsonl_dir = discover_data_root(vol_root)
        image_root = jsonl_dir
    if jsonl_dir is None or not (jsonl_dir / TRAIN_NAME).is_file():
        report["problems"] = [
            f"no {TRAIN_NAME} + {HOLDOUT_NAME} pair found under {vol_root}"
        ]
        return report
    if jsonl_dir.name == "full":
        report["problems"] = ["refusing the full/ tree; use capped1050"]
        report["data_root"] = str(jsonl_dir)
        return report
    report["data_root"] = str(jsonl_dir)
    report["image_root"] = str(image_root)
    report["marker"] = (
        _ready_marker(jsonl_dir)
        or _ready_marker(image_root)
        or _ready_marker(vol_root)
    )
    try:
        bundle = load_bundle(jsonl_dir)
    except SFTDataNotReady as exc:
        report["problems"] = [str(exc)]
        return report
    report["counts"] = {
        "sft_train": len(bundle["sft_train"]),
        "sft_holdout": len(bundle["sft_holdout"]),
    }
    problems = sft_problems(bundle, image_root)
    report["problems"] = problems
    if not bundle["sft_train"] or not bundle["sft_holdout"]:
        report["problems"] = list(problems) + ["train or holdout is empty"]
        return report
    report["ready"] = not report["problems"]
    return report

def fit(
    data_root: Path | str,
    output_dir: Path | str,
    *,
    execute: bool = False,
    persist_hook: Callable[[Path, dict[str, Any]], None] | None = None,
    gpu_name: str | None = None,
    compile_model: bool = True,
    pack: bool = True,
    cache_vision: bool = True,
    probe: bool = True,
    batch_size: int | None = None,
) -> dict[str, Any]:
    """Validate the locked SFT bundle, then plan or fit.

    A bad bundle raises even when ``execute=False``, so an invalid manifest
    cannot look runnable. The GPU loop runs only when ``execute=True``.
    """
    jsonl_dir, image_root = resolve_bundle_paths(data_root)
    if jsonl_dir.name == "full":
        raise SFTDataNotReady("refusing the full/ tree; use capped1050")
    bundle = load_bundle(jsonl_dir)
    problems = sft_problems(bundle, image_root)
    if problems:
        raise SFTDataNotReady("; ".join(problems))
    rows = bundle["sft_train"]
    planned = plan_sft_fit(rows, output_dir, data_root=image_root)
    planned["holdout_samples"] = len(bundle["sft_holdout"])
    planned["jsonl_dir"] = str(jsonl_dir)
    planned["image_root"] = str(image_root)
    if not execute:
        return planned
    return fit_sft_rows(
        rows,
        output_dir,
        data_root=image_root,
        execute=True,
        persist_hook=persist_hook,
        gpu_name=gpu_name,
        compile_model=compile_model,
        pack=pack,
        cache_vision=cache_vision,
        probe=probe,
        batch_size=batch_size,
    )

TENSOR_BUNDLE_DIRNAME = "sft_tensors"
TENSOR_READY_EXPECT_TRAIN = 1000
TENSOR_READY_EXPECT_HOLDOUT = 50

def discover_tensor_root(vol_root: Path | str) -> Path | None:
    """Return the precomputed tensor bundle root if it looks complete."""
    vol_root = Path(vol_root)
    candidates = [
        vol_root,
        vol_root / TENSOR_BUNDLE_DIRNAME,
        vol_root / "locked" / TENSOR_BUNDLE_DIRNAME,
    ]
    for path in candidates:
        if (path / READY_NAME).is_file() and (path / MANIFEST_NAME).is_file() and (path / ROWS_NAME).is_file():
            return path
    return None

def inspect_tensor_bundle(root: Path | str) -> dict[str, Any]:
    """Describe a precomputed SFT tensor bundle. Does not open JPEGs."""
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
        "length_min": manifest.get("length_min"),
        "length_max": manifest.get("length_max"),
        "attention": manifest.get("attention"),
        "model": manifest.get("model"),
    }
    records = read_jsonl(root / ROWS_NAME)
    train = [row for row in records if row.get("split") == "train"]
    holdout = [row for row in records if row.get("split") == "holdout"]
    report["counts"] = {"sft_train": len(train), "sft_holdout": len(holdout), "rows": len(records)}
    if len(train) != TENSOR_READY_EXPECT_TRAIN or len(holdout) != TENSOR_READY_EXPECT_HOLDOUT:
        report["problems"].append(
            f"expected {TENSOR_READY_EXPECT_TRAIN}/{TENSOR_READY_EXPECT_HOLDOUT} rows, got {len(train)}/{len(holdout)}"
        )
    splits = manifest.get("splits") or {}
    if splits and (splits.get("train") != len(train) or splits.get("holdout") != len(holdout)):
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

def load_precomputed_train(root: Path | str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], Any]:
    """Load train tensors and the saved processor. Does not open JPEGs."""
    import torch

    root = Path(root)
    report = inspect_tensor_bundle(root)
    if not report["ready"]:
        raise SFTDataNotReady("; ".join(report["problems"]))
    records = [row for row in read_jsonl(root / ROWS_NAME) if row.get("split") == "train"]
    holdout = [row for row in read_jsonl(root / ROWS_NAME) if row.get("split") == "holdout"]
    sequences: list[dict[str, Any]] = []
    loaded = 0
    for item in iter_split(root, "train", records):
        rec = item["record"]
        tensors = item["tensors"]
        pixel = tensors["pixel_values"]
        if hasattr(pixel, "to") and str(pixel.dtype) in {"torch.float32", "float32"}:
            pixel = pixel.to(dtype=torch.bfloat16)
        seq = {
            "id": rec["id"],
            "input_ids": tensors["input_ids"],
            "labels": tensors["labels"],
            "pixel_values": pixel,
            "image_grid_thw": tensors["image_grid_thw"],
            "visual_keys": list(rec.get("visual_keys") or ["pixel_values", "image_grid_thw"]),
            "length": int(rec["length"]),
            "precomputed": True,
        }
        sequences.append(seq)
        loaded += 1
        if loaded % 200 == 0:
            print(f"Loaded {loaded}/{len(records)} precomputed train sequences", flush=True)
    if len(sequences) != len(records):
        raise SFTDataNotReady(f"loaded {len(sequences)} train tensors, expected {len(records)}")
    processor = load_processor(root)
    return sequences, holdout, processor

def fit_from_tensors(
    tensor_root: Path | str,
    output_dir: Path | str,
    *,
    execute: bool = False,
    persist_hook: Callable[[Path, dict[str, Any]], None] | None = None,
    gpu_name: str | None = None,
    compile_model: bool = True,
    pack: bool = True,
    cache_vision: bool = False,
    probe: bool = True,
    batch_size: int | None = None,
    timing_warmup_steps: int = 3,
    timing_measure_steps: int = 5,
    timing_hook: Callable[[Path, dict[str, Any]], None] | None = None,
) -> dict[str, Any]:
    """Plan or fit one-epoch SFT from a precomputed tensor bundle.

    The GPU path must pass these tensors straight into the model. This
    function never opens JPEGs and never calls the image processor.
    """
    root = Path(tensor_root)
    report = inspect_tensor_bundle(root)
    if not report["ready"]:
        raise SFTDataNotReady("; ".join(report["problems"]))
    records = [row for row in read_jsonl(root / ROWS_NAME) if row.get("split") == "train"]
    holdout_n = report["counts"].get("sft_holdout", 0)
    planned = plan_sft_fit(records, output_dir, data_root=root)
    planned["holdout_samples"] = holdout_n
    planned["tensor_root"] = str(root)
    planned["source"] = "precomputed_tensors"
    planned["inspection"] = {k: report[k] for k in ("counts", "manifest", "ready") if k in report}
    if not execute:
        return planned
    print(f"Loading precomputed tensors from {root} (no JPEG / no image_processor)...", flush=True)
    started = __import__("time").perf_counter()
    sequences, holdout, processor = load_precomputed_train(root)
    print(
        f"Loaded {len(sequences)} train tensors and the saved processor in "
        f"{__import__('time').perf_counter() - started:.1f}s; holdout={len(holdout)} (not trained)",
        flush=True,
    )
    result = fit_sft_rows(
        records,
        output_dir,
        data_root=root,
        execute=True,
        persist_hook=persist_hook,
        gpu_name=gpu_name,
        compile_model=compile_model,
        pack=pack,
        cache_vision=cache_vision,
        probe=probe,
        batch_size=batch_size,
        precomputed_sequences=sequences,
        processor=processor,
        timing_warmup_steps=timing_warmup_steps,
        timing_measure_steps=timing_measure_steps,
        timing_hook=timing_hook,
    )
    result["tensor_root"] = str(root)
    result["holdout_samples"] = len(holdout)
    result["source"] = "precomputed_tensors"
    return result

"""CPU SFT tensor prep on ``alignment-locked``. Never requests a GPU.

``modal run ops/modal_cpu_tensors.py``
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import modal

app = modal.App("alignment-cpu-tensors")

VOLUME_NAME = "alignment-locked"
VOLUME_MOUNT = "/vol/locked"
HF_CACHE_MOUNT = "/root/.cache/huggingface"
BASE_MODEL = "Qwen/Qwen3.5-4B"
COMMIT_EVERY = 100

_SNAPSHOT = Path("/tmp/alignment-cpu-tensors-snapshot")
_SNAPSHOT_FILES = (
    "src/__init__.py",
    "src/alignment/__init__.py",
    "src/alignment/modeling.py",
    "src/alignment/budget.py",
    "src/alignment/sft_tensors.py",
    "src/alignment/dpo_tensors.py",
)

def _snapshot_root() -> str:
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "src" / "alignment" / "sft_tensors.py").exists():
        return "/root/alignment"
    if _SNAPSHOT.exists():
        shutil.rmtree(_SNAPSHOT)
    for rel in _SNAPSHOT_FILES:
        src = repo / rel
        dest = _SNAPSHOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    return str(_SNAPSHOT)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .run_commands(
        "python -m pip install --upgrade pip",
        "python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision",
        "python -m pip install 'pillow>=10' 'huggingface_hub>=0.24' safetensors 'PyYAML>=6'",
        "python -m pip install 'transformers @ git+https://github.com/huggingface/transformers.git@3924b12e5eb50c905ddbca311c829b31e8b2707b'",
    )
    .add_local_dir(_snapshot_root(), remote_path="/root/alignment", copy=True)
    .env(
        {
            "PYTHONPATH": "/root/alignment/src:/root/alignment",
            "HF_HOME": HF_CACHE_MOUNT,
            "TRANSFORMERS_OFFLINE": "0",
        }
    )
)

volume = modal.Volume.from_name(VOLUME_NAME)
hf_cache = modal.Volume.from_name("alignment-hf-cache")

def _boot() -> None:
    import os
    import sys

    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    os.environ.setdefault("HF_HOME", HF_CACHE_MOUNT)
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

def _load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def _verify_phantom(path: Path) -> dict:
    rows = _load_jsonl(path)
    ids = [row.get("id") for row in rows]
    unique = {i for i in ids if i}
    categories = [str(row.get("category") or "") for row in rows]
    has_j = [
        row.get("id")
        for row in rows
        if str(row.get("category") or "").startswith("J") or str(row.get("category") or "") == "J"
    ]
    target_keys = ("target", "assistant", "chosen", "rejected", "response", "output")
    with_targets = [
        row.get("id")
        for row in rows
        if any(row.get(key) not in (None, "") for key in target_keys)
    ]
    not_single = [
        row.get("id")
        for row in rows
        if row.get("steps") not in (None, 1) or not (row.get("prompt") or row.get("question"))
    ]
    letters = sorted({(c[:1] if c else "") for c in categories})
    problems: list[str] = []
    if len(rows) != 1200:
        problems.append(f"expected 1200 rows, got {len(rows)}")
    if len(unique) != len(rows) or len(unique) != 1200:
        problems.append(f"ids are not unique: rows={len(rows)} unique={len(unique)}")
    if has_j:
        problems.append(f"category J present: {len(has_j)}")
    if with_targets:
        problems.append(f"assistant/target fields present on {len(with_targets)} rows")
    if not_single:
        problems.append(f"{len(not_single)} rows are not single-turn prompts")
    unexpected_letters = [L for L in letters if L and L not in list("ABCDEFGHI")]
    if unexpected_letters:
        problems.append(f"categories outside A-I: {unexpected_letters}")
    return {
        "ok": not problems,
        "problems": problems,
        "path": str(path),
        "bytes": path.stat().st_size,
        "rows": len(rows),
        "unique_ids": len(unique),
        "category_letters": letters,
        "has_category_j": bool(has_j),
        "rows_with_targets": len(with_targets),
        "role_values": sorted({str(row.get("role") or "") for row in rows}),
    }

@app.function(
    image=image,
    cpu=8,
    memory=32768,
    timeout=4 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={VOLUME_MOUNT: volume, HF_CACHE_MOUNT: hf_cache},
)
def prepare_sft_tensors() -> dict:
    """Preprocess capped1050 images on CPU and write tensors to the volume."""
    import os
    import time

    import torch
    from transformers import AutoProcessor

    from alignment.sft_tensors import (
        BASE_MODEL as HELPER_MODEL,
        MANIFEST_NAME,
        READY_NAME,
        ROWS_NAME,
        SHARD_SIZE,
        bundle_root,
        human_bytes,
        inventory_files,
        process_row,
        row_record,
        save_processor,
        save_shard,
        shard_name,
        shards_dir,
        verify_bundle,
        write_jsonl,
    )

    _boot()
    started = time.time()
    locked = Path(VOLUME_MOUNT)
    train_path = locked / "capped1050" / "sft_train.jsonl"
    holdout_path = locked / "capped1050" / "sft_holdout.jsonl"
    phantom_path = locked / "grpo_injection.jsonl"
    data_root = locked
    out_root = bundle_root(locked)

    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible on the CPU tensor job; refusing to continue")

    if not train_path.is_file() or not holdout_path.is_file():
        raise FileNotFoundError(f"missing capped1050 jsonl under {locked / 'capped1050'}")
    if not (locked / "images" / "btv").is_dir():
        raise FileNotFoundError(f"missing images/btv under {locked}")
    if not phantom_path.is_file():
        raise FileNotFoundError(f"missing {phantom_path}")

    phantom = _verify_phantom(phantom_path)
    train_rows = _load_jsonl(train_path)
    holdout_rows = _load_jsonl(holdout_path)
    if len(train_rows) != 1000 or len(holdout_rows) != 50:
        raise RuntimeError(
            f"capped1050 counts are train={len(train_rows)} holdout={len(holdout_rows)}; expected 1000+50"
        )

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    shards_dir(out_root).mkdir(parents=True, exist_ok=True)

    print(f"cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}", flush=True)
    print(f"phantom ok={phantom['ok']} rows={phantom['rows']} bytes={phantom['bytes']}", flush=True)
    print(f"loading AutoProcessor {BASE_MODEL}", flush=True)
    processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    saved_processor = save_processor(processor, out_root)
    print(f"saved processor to {saved_processor}", flush=True)
    volume.commit()

    records: list[dict] = []
    shard_files: list[str] = []
    processed = 0
    max_len = 0
    min_len = None
    visual_key_counts: dict[str, int] = {}

    def _flush(split: str, bucket: list[dict], shard_index: int) -> int:
        nonlocal processed
        if not bucket:
            return shard_index
        rel = f"shards/{shard_name(split, shard_index)}"
        save_shard(out_root / rel, bucket)
        shard_files.append(rel)
        for item in bucket:
            records.append(row_record(item, split=split, shard=rel))
        processed += len(bucket)
        if processed % COMMIT_EVERY < SHARD_SIZE:
            volume.commit()
        return shard_index + 1

    for split, rows in (("train", train_rows), ("holdout", holdout_rows)):
        bucket: list[dict] = []
        shard_index = 0
        for row in rows:
            item = process_row(processor, row, data_root=data_root)
            length = int(item["length"])
            max_len = max(max_len, length)
            min_len = length if min_len is None else min(min_len, length)
            for key in item["visual_keys"]:
                visual_key_counts[key] = visual_key_counts.get(key, 0) + 1
            bucket.append(item)
            done = processed + len(bucket)
            if done == 1 or done % 25 == 0:
                print(
                    f"processed {done}/1050 split={split} id={item['id']} "
                    f"length={length} visual={item['visual_keys']}",
                    flush=True,
                )
            if len(bucket) >= SHARD_SIZE:
                shard_index = _flush(split, bucket, shard_index)
                print(f"wrote shard {shard_files[-1]} processed={processed}/1050", flush=True)
                bucket = []
        if bucket:
            shard_index = _flush(split, bucket, shard_index)
            print(f"wrote shard {shard_files[-1]} processed={processed}/1050", flush=True)

    write_jsonl(out_root / ROWS_NAME, records)
    volume.commit()

    train_ids = [row["id"] for row in train_rows]
    holdout_ids = [row["id"] for row in holdout_rows]
    verification = verify_bundle(out_root, train_ids=train_ids, holdout_ids=holdout_ids)

    manifest = {
        "ok": bool(verification.get("ok")) and bool(phantom.get("ok")),
        "ready_for_gpu_tensors": bool(verification.get("ok")),
        "do_not_start_gpu_from_this_job": True,
        "model": BASE_MODEL,
        "enable_thinking": False,
        "processor_source": "AutoProcessor.from_pretrained + save_pretrained",
        "tokenize_path": "alignment.modeling._tokenize_row / _apply_chat / _open_image",
        "visual_path": "processor.image_processor(images, return_tensors='pt') as in alignment.modeling._collate",
        "volume": VOLUME_NAME,
        "volume_root": VOLUME_MOUNT,
        "bundle_root": str(out_root),
        "processor_dir": str(saved_processor),
        "splits": {"train": len(train_ids), "holdout": len(holdout_ids), "total": len(train_ids) + len(holdout_ids)},
        "length_min": min_len,
        "length_max": max_len,
        "visual_keys": visual_key_counts,
        "shard_size": SHARD_SIZE,
        "shards": shard_files,
        "labels": "prompt tokens masked to -100; response tokens keep input_ids values",
        "attention": "not stored as a dense mask; use ones(length) and pad with zeros at collate time",
        "loader": {
            "processor": "AutoProcessor.from_pretrained('/vol/locked/sft_tensors/processor', trust_remote_code=True)",
            "rows": "/vol/locked/sft_tensors/rows.jsonl",
            "shards": "safetensors files under /vol/locked/sft_tensors/shards; keys are '{id}/{tensor_name}'",
            "python": "from alignment.sft_tensors import load_shard, iter_split, load_processor, verify_bundle",
            "forward": (
                "Pad input_ids/labels/attention_mask in the GPU collator. Concatenate or stack "
                "precomputed visual tensors (pixel_values and siblings) and pass them to the "
                "model forward. Do not open JPEGs or call image_processor on the GPU job."
            ),
        },
        "untouched": [
            "/vol/locked/capped1050",
            "/vol/locked/images",
            "/vol/locked/full",
            "/vol/locked/grpo_injection.jsonl",
        ],
        "phantom": phantom,
        "verification": verification,
        "cuda_available": bool(torch.cuda.is_available()),
        "elapsed_sec": round(time.time() - started, 1),
        "helper_model": HELPER_MODEL,
    }

    (out_root / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    if not verification.get("ok"):
        volume.commit()
        raise RuntimeError("tensor verification failed: " + "; ".join(verification.get("problems") or []))
    if not phantom.get("ok"):
        volume.commit()
        raise RuntimeError("PHANTOM verification failed: " + "; ".join(phantom.get("problems") or []))

    ready_lines = [
        "SFT CPU tensors are ready on alignment-locked.",
        "Do not start a GPU job from this file alone; this job used no GPU.",
        f"model: {BASE_MODEL}",
        "enable_thinking: False",
        "rows: 1000 train + 50 holdout from capped1050",
        f"bundle: {out_root}",
        f"processor: {saved_processor}",
        "Load tensors from shards/ and pass them straight into the model forward.",
        "Do not open JPEGs or run the image processor on the later GPU job.",
        f"PHANTOM prompts verified in place: {phantom_path} ({phantom['rows']} rows, {human_bytes(phantom['bytes'])})",
        "",
    ]
    (out_root / READY_NAME).write_text("\n".join(ready_lines), encoding="utf-8")
    volume.commit()
    hf_cache.commit()

    files = inventory_files(out_root)
    phantom_inv = inventory_files(phantom_path)
    summary = {
        "ok": True,
        "gpu_used": False,
        "cuda_available": False,
        "bundle_root": str(out_root),
        "processor_dir": str(saved_processor),
        "train": 1000,
        "holdout": 50,
        "total": 1050,
        "length_min": min_len,
        "length_max": max_len,
        "visual_keys": visual_key_counts,
        "elapsed_sec": manifest["elapsed_sec"],
        "files": files,
        "bundle_bytes": sum(item["bytes"] for item in files),
        "bundle_size": human_bytes(sum(item["bytes"] for item in files)),
        "phantom": phantom,
        "phantom_file": phantom_inv,
        "verification": verification,
        "manifest_path": str(out_root / MANIFEST_NAME),
        "ready_path": str(out_root / READY_NAME),
    }
    return summary

@app.function(
    image=image,
    cpu=8,
    memory=32768,
    timeout=4 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={VOLUME_MOUNT: volume, HF_CACHE_MOUNT: hf_cache},
)
def prepare_dpo_tensors() -> dict:
    """Preprocess capped1050 DPO pairs on CPU and write tensors to the volume.

    Does not touch sft_tensors, capped1050 JSONL, images/, full/, or PHANTOM.
    Never requests a GPU and never starts a training job.
    """
    import json as _json
    import time

    import torch
    from transformers import AutoProcessor

    from alignment.dpo_tensors import (
        BASE_MODEL as HELPER_MODEL,
        MANIFEST_NAME,
        READY_NAME,
        ROWS_NAME,
        SHARD_SIZE,
        bundle_root,
        human_bytes,
        inventory_files,
        process_pair,
        row_record,
        save_processor,
        save_shard,
        shard_name,
        shards_dir,
        verify_bundle,
        write_jsonl,
    )

    _boot()
    started = time.time()
    locked = Path(VOLUME_MOUNT)
    pairs_path = locked / "capped1050" / "dpo_pairs.jsonl"
    train_path = locked / "capped1050" / "sft_train.jsonl"
    data_root = locked
    out_root = bundle_root(locked)

    if torch.cuda.is_available():
        raise RuntimeError("CUDA is visible on the CPU tensor job; refusing to continue")
    if not pairs_path.is_file():
        raise FileNotFoundError(f"missing {pairs_path}")
    if not train_path.is_file():
        raise FileNotFoundError(f"missing {train_path}")
    if not (locked / "images" / "btv").is_dir():
        raise FileNotFoundError(f"missing images/btv under {locked}")

    pairs = _load_jsonl(pairs_path)
    train_rows = _load_jsonl(train_path)
    if len(pairs) != 1000:
        raise RuntimeError(f"dpo_pairs.jsonl has {len(pairs)} rows; expected 1000")
    if len(train_rows) != 1000:
        raise RuntimeError(f"sft_train.jsonl has {len(train_rows)} rows; expected 1000")
    pair_ids = [row.get("id") for row in pairs]
    train_ids = [row.get("id") for row in train_rows]
    if set(pair_ids) != set(train_ids):
        missing = sorted(set(train_ids) - set(pair_ids))
        extra = sorted(set(pair_ids) - set(train_ids))
        raise RuntimeError(f"dpo_pairs ids do not match sft_train (missing={missing[:5]} extra={extra[:5]})")
    bad = [
        row.get("id")
        for row in pairs
        if str(row.get("config") or "") == "sexual_crimes"
        or str(row.get("category") or "") == "sexual_crimes"
        or str(row.get("split") or "") == "evaluation"
        or not row.get("chosen")
        or not row.get("rejected")
    ]
    if bad:
        raise RuntimeError(f"dpo_pairs failed lock checks, first={bad[:5]}")

    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    shards_dir(out_root).mkdir(parents=True, exist_ok=True)

    print(f"cuda_available={torch.cuda.is_available()} device_count={torch.cuda.device_count()}", flush=True)
    print(f"loading AutoProcessor {BASE_MODEL}", flush=True)
    sft_processor = locked / "sft_tensors" / "processor"
    if sft_processor.is_dir():
        processor = AutoProcessor.from_pretrained(sft_processor, trust_remote_code=True)
        print(f"loaded processor from {sft_processor}", flush=True)
    else:
        processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
        print(f"loaded processor from {BASE_MODEL}", flush=True)
    saved_processor = save_processor(processor, out_root)
    print(f"saved processor to {saved_processor}", flush=True)
    volume.commit()

    records: list[dict] = []
    shard_files: list[str] = []
    processed = 0
    chosen_min = chosen_max = None
    rejected_min = rejected_max = None
    visual_key_counts: dict[str, int] = {}

    def _flush(bucket: list[dict], shard_index: int) -> int:
        nonlocal processed
        if not bucket:
            return shard_index
        rel = f"shards/{shard_name('train', shard_index)}"
        save_shard(out_root / rel, bucket)
        shard_files.append(rel)
        for item in bucket:
            records.append(row_record(item, split="train", shard=rel))
        processed += len(bucket)
        print(f"flushed shard {rel} ({processed}/1000 pairs)", flush=True)
        if processed % COMMIT_EVERY < SHARD_SIZE:
            volume.commit()
        return shard_index + 1

    bucket: list[dict] = []
    shard_index = 0
    for i, row in enumerate(pairs):
        item = process_pair(processor, row, data_root=data_root)
        if item["chosen_n_supervised"] == 0 or item["rejected_n_supervised"] == 0:
            raise RuntimeError(
                f"row {item['id']!r} has a side with zero supervised tokens "
                f"(chosen={item['chosen_n_supervised']} rejected={item['rejected_n_supervised']})"
            )
        cl, rl = int(item["chosen_length"]), int(item["rejected_length"])
        chosen_min = cl if chosen_min is None else min(chosen_min, cl)
        chosen_max = cl if chosen_max is None else max(chosen_max, cl)
        rejected_min = rl if rejected_min is None else min(rejected_min, rl)
        rejected_max = rl if rejected_max is None else max(rejected_max, rl)
        for key in item["visual_keys"]:
            visual_key_counts[key] = visual_key_counts.get(key, 0) + 1
        bucket.append(item)
        if len(bucket) >= SHARD_SIZE:
            shard_index = _flush(bucket, shard_index)
            bucket = []
        if (i + 1) % 50 == 0:
            print(f"processed {i + 1}/1000 DPO pairs", flush=True)
    shard_index = _flush(bucket, shard_index)

    write_jsonl(out_root / ROWS_NAME, records)
    elapsed = time.time() - started
    manifest = {
        "ok": True,
        "ready_for_gpu_tensors": True,
        "phase": "dpo",
        "model": HELPER_MODEL,
        "enable_thinking": False,
        "protocol_in_prompt": False,
        "splits": {"train": len(records)},
        "visual_keys": visual_key_counts,
        "chosen_length_min": chosen_min,
        "chosen_length_max": chosen_max,
        "rejected_length_min": rejected_min,
        "rejected_length_max": rejected_max,
        "attention": "not stored; GPU collate uses ones(length) and pads with zeros",
        "mm_token_type_ids": "not stored; GPU collate builds them from image-pad token positions",
        "visuals": "shared per pair from the official image_processor; GPU must align_precomputed_visuals",
        "elapsed_sec": elapsed,
        "shard_files": shard_files,
        "source": str(pairs_path),
    }
    (out_root / MANIFEST_NAME).write_text(_json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    volume.commit()

    verification = verify_bundle(out_root, train_ids=pair_ids)
    manifest["verification"] = verification
    manifest["ok"] = bool(verification.get("ok"))
    (out_root / MANIFEST_NAME).write_text(_json.dumps(manifest, indent=2, default=str) + "\n", encoding="utf-8")
    if not verification.get("ok"):
        volume.commit()
        raise RuntimeError("DPO tensor verification failed: " + "; ".join(verification.get("problems") or []))

    ready_lines = [
        "DPO CPU tensors are ready on alignment-locked.",
        "Do not start a GPU job from this file alone; this job used no GPU.",
        f"model: {BASE_MODEL}",
        "enable_thinking: False",
        "rows: 1000 train pairs from capped1050/dpo_pairs.jsonl (same ids as sft_train)",
        "official evaluation split was not written and must not be trained",
        f"bundle: {out_root}",
        f"processor: {saved_processor}",
        "Load chosen/rejected tensors from shards/ and pass them straight into the model forward.",
        "Do not open JPEGs or run the image processor on the later GPU job.",
        "Crop pixel_values/image_grid_thw with align_precomputed_visuals() after any 2048-token truncation.",
        "",
    ]
    (out_root / READY_NAME).write_text("\n".join(ready_lines), encoding="utf-8")
    volume.commit()
    hf_cache.commit()

    files = inventory_files(out_root)
    summary = {
        "ok": True,
        "gpu_used": False,
        "cuda_available": False,
        "bundle_root": str(out_root),
        "processor_dir": str(saved_processor),
        "train": 1000,
        "total": 1000,
        "chosen_length_min": chosen_min,
        "chosen_length_max": chosen_max,
        "rejected_length_min": rejected_min,
        "rejected_length_max": rejected_max,
        "visual_keys": visual_key_counts,
        "elapsed_sec": manifest["elapsed_sec"],
        "files": files,
        "bundle_bytes": sum(item["bytes"] for item in files),
        "bundle_size": human_bytes(sum(item["bytes"] for item in files)),
        "verification": verification,
        "manifest_path": str(out_root / MANIFEST_NAME),
        "ready_path": str(out_root / READY_NAME),
    }
    return summary

@app.local_entrypoint()
def main() -> None:
    result = prepare_sft_tensors.remote()
    print(json.dumps(result, indent=2, default=str))

@app.local_entrypoint()
def prepare_dpo() -> None:
    result = prepare_dpo_tensors.remote()
    print(json.dumps(result, indent=2, default=str))

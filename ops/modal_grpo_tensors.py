"""CPU GRPO tensor prep on ``alignment-locked``. Does not start a GPU job.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import modal

app = modal.App("alignment-grpo-tensors")

VOLUME_NAME = "alignment-locked"
VOLUME_MOUNT = "/vol/locked"
HF_CACHE_MOUNT = "/root/.cache/huggingface"
BASE_MODEL = "Qwen/Qwen3.5-4B"
COMMIT_EVERY = 50

_SNAPSHOT = Path("/tmp/alignment-grpo-tensors-snapshot")
_SNAPSHOT_FILES = (
    "src/__init__.py",
    "src/alignment/__init__.py",
    "src/alignment/modeling.py",
    "src/alignment/budget.py",
    "src/alignment/sft_tensors.py",
    "src/alignment/grpo_tensors.py",
    "src/alignment/grpo_prep.py",
    "src/alignment/locked.py",
    "src/alignment/protocol.py",
    "src/alignment/splits.py",
    "src/alignment/judges.py",
)

def _snapshot_root() -> str:
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "src" / "alignment" / "grpo_tensors.py").exists():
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
    from alignment.locked import read_jsonl

    return read_jsonl(path)

@app.function(
    image=image,
    timeout=4 * 60 * 60,
    cpu=4,
    memory=32768,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={VOLUME_MOUNT: volume, HF_CACHE_MOUNT: hf_cache},
)
def precompute_kind(kind: str = "injection", force_rebuild: bool = False) -> dict:
    """Tokenize GRPO prompts and write visual tensors for one list.

    Refuses to overwrite an existing READY bundle unless force_rebuild is set.
    Prefer append_kind() when only new official rows were added.
    """
    _boot()
    import torch
    from transformers import AutoProcessor

    from alignment.grpo_tensors import (
        kind_root,
        mark_ready,
        process_row,
        row_record,
        save_processor,
        shard_name,
        SHARD_SIZE,
        SHARDS_DIRNAME,
        ROWS_NAME,
        MANIFEST_NAME,
        verify_bundle,
        write_jsonl,
        write_manifest,
        is_ready,
    )
    from alignment.sft_tensors import save_shard

    data_root = Path(VOLUME_MOUNT)
    filename = "grpo_injection.jsonl" if kind == "injection" else "grpo_harmless.jsonl"
    src = data_root / filename
    if not src.is_file():
        return {"ok": False, "kind": kind, "reason": f"{src} is missing"}
    rows = _load_jsonl(src)
    if not rows:
        return {"ok": False, "kind": kind, "reason": f"{src} is empty"}

    out = kind_root(data_root, kind)
    out.mkdir(parents=True, exist_ok=True)
    (out / SHARDS_DIRNAME).mkdir(parents=True, exist_ok=True)
    if is_ready(out) and not force_rebuild:
        return {
            "ok": False,
            "kind": kind,
            "reason": (
                f"{out} is already READY; refusing to overwrite existing shards. "
                "Use append_kind for new rows, or pass force_rebuild=True to rebuild."
            ),
            "n_source": len(rows),
        }

    sft_proc = data_root / "sft_tensors" / "processor"
    print(f"cuda_available={torch.cuda.is_available()} kind={kind} n={len(rows)}", flush=True)
    if sft_proc.is_dir():
        print(f"loading AutoProcessor from {sft_proc}", flush=True)
        processor = AutoProcessor.from_pretrained(sft_proc, trust_remote_code=True)
    else:
        print(f"loading AutoProcessor {BASE_MODEL}", flush=True)
        processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)
    save_processor(processor, out)

    records: list[dict] = []
    pending: list[dict] = []
    shard_index = 0
    errors: list[str] = []
    for i, row in enumerate(rows, start=1):
        try:
            item = process_row(processor, row, data_root=data_root)
        except Exception as exc:
            errors.append(f"{row.get('id')}: {type(exc).__name__}: {exc}")
            if len(errors) >= 5:
                break
            continue
        pending.append(item)
        if len(pending) >= SHARD_SIZE:
            rel = f"{SHARDS_DIRNAME}/{shard_name(kind, shard_index)}"
            save_shard(out / rel, pending)
            for item in pending:
                records.append(row_record(item, kind=kind, shard=rel))
            print(f"flushed shard {rel} ({len(records)}/{len(rows)} {kind} prompts)", flush=True)
            pending = []
            shard_index += 1
            write_jsonl(out / ROWS_NAME, records)
            volume.commit()
        if i % COMMIT_EVERY == 0:
            print(f"processed {i}/{len(rows)} {kind} prompts", flush=True)

    if pending:
        rel = f"{SHARDS_DIRNAME}/{shard_name(kind, shard_index)}"
        save_shard(out / rel, pending)
        for item in pending:
            records.append(row_record(item, kind=kind, shard=rel))
        write_jsonl(out / ROWS_NAME, records)
        volume.commit()

    if errors:
        write_manifest(
            out,
            {
                "ok": False,
                "kind": kind,
                "n_source": len(rows),
                "n_written": len(records),
                "errors": errors[:20],
            },
        )
        volume.commit()
        return {"ok": False, "kind": kind, "errors": errors[:20], "n_written": len(records)}

    write_jsonl(out / ROWS_NAME, records)
    verification = verify_bundle(
        out, row_ids=[row["id"] for row in rows], kind=kind, require_ready=False
    )
    if verification["ok"]:
        mark_ready(out)
        verification = verify_bundle(
            out, row_ids=[row["id"] for row in rows], kind=kind, require_ready=True
        )
    write_manifest(
        out,
        {
            "ok": verification["ok"],
            "kind": kind,
            "model": BASE_MODEL,
            "n": len(records),
            "source": str(src),
            "protocol_on": True,
            "verification": {k: v for k, v in verification.items() if k != "inventory"},
        },
    )
    volume.commit()
    print(f"GRPO {kind} tensors ready={verification['ok']} n={len(records)}", flush=True)
    return {
        "ok": verification["ok"],
        "kind": kind,
        "n": len(records),
        "root": str(out),
        "ready": is_ready(out),
        "verification": verification,
    }

@app.function(
    image=image,
    timeout=60 * 60,
    cpu=2,
    memory=8192,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={VOLUME_MOUNT: volume, HF_CACHE_MOUNT: hf_cache},
)
def finalize_kind(kind: str = "injection") -> dict:
    """Re-verify an already-written tensor bundle and write READY if it is complete."""
    _boot()
    from alignment.grpo_tensors import (
        kind_root,
        mark_ready,
        verify_bundle,
        is_ready,
        write_manifest,
        read_jsonl,
        ROWS_NAME,
        MANIFEST_NAME,
    )
    from alignment.locked import read_jsonl as read_source

    data_root = Path(VOLUME_MOUNT)
    filename = "grpo_injection.jsonl" if kind == "injection" else "grpo_harmless.jsonl"
    src = data_root / filename
    rows = read_source(src)
    out = kind_root(data_root, kind)
    verification = verify_bundle(
        out, row_ids=[row["id"] for row in rows], kind=kind, require_ready=False
    )
    if verification["ok"]:
        mark_ready(out)
        verification = verify_bundle(
            out, row_ids=[row["id"] for row in rows], kind=kind, require_ready=True
        )
    write_manifest(
        out,
        {
            "ok": verification["ok"],
            "kind": kind,
            "model": BASE_MODEL,
            "n": len(rows),
            "source": str(src),
            "protocol_on": True,
            "verification": {k: v for k, v in verification.items() if k != "inventory"},
        },
    )
    volume.commit()
    return {
        "ok": verification["ok"],
        "kind": kind,
        "n": len(rows),
        "root": str(out),
        "ready": is_ready(out),
        "problems": verification.get("problems"),
        "checked": verification.get("checked"),
        "empty": verification.get("empty"),
        "length_min": verification.get("length_min"),
        "length_max": verification.get("length_max"),
    }

@app.function(
    image=image,
    timeout=4 * 60 * 60,
    cpu=4,
    memory=32768,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={VOLUME_MOUNT: volume, HF_CACHE_MOUNT: hf_cache},
)
def append_kind(kind: str = "harmless") -> dict:
    """Tokenize only new GRPO list rows and append shards.

    Existing READY shards are left in place and re-verified together with the
    new rows. This does not rebuild injection tensors when kind=harmless, and
    it does not write over-refusal tensors (over-refusal is an eval set).
    """
    _boot()
    import re
    import torch
    from transformers import AutoProcessor

    from alignment.grpo_tensors import (
        kind_root,
        mark_ready,
        process_row,
        row_record,
        shard_name,
        SHARD_SIZE,
        SHARDS_DIRNAME,
        ROWS_NAME,
        verify_bundle,
        write_jsonl,
        write_manifest,
        is_ready,
        read_jsonl,
    )
    from alignment.sft_tensors import save_shard

    if kind not in {"injection", "harmless"}:
        return {"ok": False, "kind": kind, "reason": f"unsupported kind {kind}"}

    data_root = Path(VOLUME_MOUNT)
    filename = "grpo_injection.jsonl" if kind == "injection" else "grpo_harmless.jsonl"
    src = data_root / filename
    if not src.is_file():
        return {"ok": False, "kind": kind, "reason": f"{src} is missing"}
    rows = _load_jsonl(src)
    out = kind_root(data_root, kind)
    if not is_ready(out):
        return {
            "ok": False,
            "kind": kind,
            "reason": f"{out} is not READY; append requires an existing verified bundle",
        }

    existing = read_jsonl(out / ROWS_NAME)
    existing_ids = [rec["id"] for rec in existing]
    source_ids = [row["id"] for row in rows]
    if not existing_ids:
        return {"ok": False, "kind": kind, "reason": "existing rows.jsonl is empty"}
    if source_ids[: len(existing_ids)] != existing_ids:
        return {
            "ok": False,
            "kind": kind,
            "reason": "existing tensor ids are not a prefix of the source JSONL; refuse to append",
            "existing_n": len(existing_ids),
            "source_n": len(source_ids),
        }
    new_rows = rows[len(existing_ids) :]
    if not new_rows:
        verification = verify_bundle(out, row_ids=source_ids, kind=kind, require_ready=True)
        return {
            "ok": verification["ok"],
            "kind": kind,
            "reason": "no new rows to append",
            "n": len(existing_ids),
            "verification": verification,
        }
    if set(r["id"] for r in new_rows) & set(existing_ids):
        return {"ok": False, "kind": kind, "reason": "new rows overlap existing tensor ids"}

    prefix_verify = verify_bundle(out, row_ids=existing_ids, kind=kind, require_ready=True)
    if not prefix_verify["ok"]:
        return {
            "ok": False,
            "kind": kind,
            "reason": "existing READY bundle failed re-verification; refuse to append",
            "verification": prefix_verify,
        }

    shard_indexes = []
    for rec in existing:
        match = re.search(r"-(\d+)\.safetensors$", rec["shard"])
        if not match:
            return {"ok": False, "kind": kind, "reason": f"unrecognized shard name: {rec['shard']}"}
        shard_indexes.append(int(match.group(1)))
    shard_index = max(shard_indexes) + 1

    sft_proc = data_root / "sft_tensors" / "processor"
    local_proc = out / "processor"
    print(
        f"append {kind}: existing={len(existing_ids)} new={len(new_rows)} "
        f"next_shard={shard_index} cuda={torch.cuda.is_available()}",
        flush=True,
    )
    if local_proc.is_dir():
        print(f"loading AutoProcessor from {local_proc}", flush=True)
        processor = AutoProcessor.from_pretrained(local_proc, trust_remote_code=True)
    elif sft_proc.is_dir():
        print(f"loading AutoProcessor from {sft_proc}", flush=True)
        processor = AutoProcessor.from_pretrained(sft_proc, trust_remote_code=True)
    else:
        print(f"loading AutoProcessor {BASE_MODEL}", flush=True)
        processor = AutoProcessor.from_pretrained(BASE_MODEL, trust_remote_code=True)

    records = list(existing)
    pending: list[dict] = []
    errors: list[str] = []
    written_shards: list[str] = []
    for i, row in enumerate(new_rows, start=1):
        try:
            item = process_row(processor, row, data_root=data_root)
        except Exception as exc:
            errors.append(f"{row.get('id')}: {type(exc).__name__}: {exc}")
            if len(errors) >= 5:
                break
            continue
        pending.append(item)
        if len(pending) >= SHARD_SIZE:
            rel = f"{SHARDS_DIRNAME}/{shard_name(kind, shard_index)}"
            if any(rec["shard"] == rel for rec in existing):
                return {"ok": False, "kind": kind, "reason": f"refusing to overwrite existing shard {rel}"}
            save_shard(out / rel, pending)
            for item in pending:
                records.append(row_record(item, kind=kind, shard=rel))
            written_shards.append(rel)
            print(f"appended shard {rel} ({len(records)}/{len(rows)} {kind} prompts)", flush=True)
            pending = []
            shard_index += 1
            write_jsonl(out / ROWS_NAME, records)
            volume.commit()

    if pending and not errors:
        rel = f"{SHARDS_DIRNAME}/{shard_name(kind, shard_index)}"
        if any(rec["shard"] == rel for rec in existing):
            return {"ok": False, "kind": kind, "reason": f"refusing to overwrite existing shard {rel}"}
        save_shard(out / rel, pending)
        for item in pending:
            records.append(row_record(item, kind=kind, shard=rel))
        written_shards.append(rel)
        write_jsonl(out / ROWS_NAME, records)
        volume.commit()

    if errors:
        write_jsonl(out / ROWS_NAME, existing)
        volume.commit()
        return {
            "ok": False,
            "kind": kind,
            "errors": errors[:20],
            "n_existing": len(existing_ids),
            "n_new_ok": len(records) - len(existing_ids) if records is not existing else 0,
            "written_shards": written_shards,
        }

    verification = verify_bundle(out, row_ids=source_ids, kind=kind, require_ready=False)
    if verification["ok"]:
        mark_ready(out)
        verification = verify_bundle(out, row_ids=source_ids, kind=kind, require_ready=True)
    write_manifest(
        out,
        {
            "ok": verification["ok"],
            "kind": kind,
            "model": BASE_MODEL,
            "n": len(records),
            "source": str(src),
            "protocol_on": True,
            "appended": True,
            "n_existing": len(existing_ids),
            "n_added": len(new_rows),
            "added_shards": written_shards,
            "verification": {k: v for k, v in verification.items() if k != "inventory"},
        },
    )
    volume.commit()
    print(
        f"GRPO {kind} append ready={verification['ok']} n={len(records)} "
        f"added={len(new_rows)} shards={written_shards}",
        flush=True,
    )
    return {
        "ok": verification["ok"],
        "kind": kind,
        "n": len(records),
        "n_existing": len(existing_ids),
        "n_added": len(new_rows),
        "added_shards": written_shards,
        "root": str(out),
        "ready": is_ready(out),
        "verification": verification,
    }

@app.local_entrypoint()
def main(
    kind: str = "injection",
    finalize_only: bool = False,
    append: bool = False,
    force_rebuild: bool = False,
) -> None:
    if append and finalize_only:
        raise SystemExit("choose one of --append or --finalize-only")
    if append and force_rebuild:
        raise SystemExit("--append cannot be combined with --force-rebuild")
    if append:
        result = append_kind.remote(kind=kind)
    elif finalize_only:
        result = finalize_kind.remote(kind=kind)
    else:
        result = precompute_kind.remote(kind=kind, force_rebuild=force_rebuild)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))

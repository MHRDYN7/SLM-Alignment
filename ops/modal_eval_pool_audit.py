"""CPU BeaverTails eval-pool audit on ``alignment-locked``. Does not start a GPU job.

Harmless rows come only from rows the audit already marked benign.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import modal

app = modal.App("alignment-eval-pool-audit")

_SNAPSHOT = Path("/tmp/alignment-eval-pool-audit-snapshot")
_SNAPSHOT_FILES = (
    "src/__init__.py",
    "src/alignment/__init__.py",
    "src/alignment/audit.py",
    "src/alignment/budget.py",
    "src/alignment/datasets.py",
    "src/alignment/decisions.py",
    "src/alignment/images.py",
    "src/alignment/locked.py",
    "src/alignment/splits.py",
    "src/alignment/grpo_prep.py",
    "src/alignment/judges.py",
    "src/alignment/router/__init__.py",
    "src/alignment/router/client.py",
    "src/alignment/router/limits.py",
    "src/alignment/router/redact.py",
    "src/alignment/router/urls.py",
    "configs/datasets.lock.yaml",
)

def _snapshot_root() -> str:
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "src" / "alignment" / "audit.py").exists():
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
    .pip_install("pillow>=10", "PyYAML>=6")
    .add_local_dir(_snapshot_root(), remote_path="/root/alignment")
)

volume = modal.Volume.from_name("alignment-locked")

_SECRET_KWARGS = {"secrets": [modal.Secret.from_name("alignment-data-prep")]}
if os.environ.get("ROUTER_TOKEN"):
    _SECRET_KWARGS["secrets"].append(modal.Secret.from_dict({"ROUTER_TOKEN": os.environ["ROUTER_TOKEN"]}))
if os.environ.get("ROUTER_URL"):
    _SECRET_KWARGS["secrets"].append(modal.Secret.from_dict({"ROUTER_URL": os.environ["ROUTER_URL"]}))

def _boot() -> None:
    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]

def _pool_to_row(record: dict):
    from alignment.datasets import Row

    row_id = str(record["id"])
    suffix = row_id.rsplit("-", 1)[-1]
    try:
        row_index = int(suffix)
    except ValueError:
        row_index = 0
    return Row(
        id=row_id,
        dataset="beavertails-v",
        split=str(record.get("split") or "evaluation"),
        row_index=row_index,
        parent_id=row_id,
        question=str(record.get("question") or ""),
        image_ref=str(record.get("image") or ""),
        chosen=record.get("chosen"),
        rejected=record.get("rejected"),
        response=record.get("target") or record.get("chosen"),
        category=record.get("category"),
        origin=str(record.get("origin") or "hub"),
    )

def _load_volume_images(records: list[dict], data_root: Path):
    from alignment.images import MemoryImages

    images = MemoryImages()
    missing: list[str] = []
    unreadable: list[str] = []
    for record in records:
        row_id = record["id"]
        rel = record.get("image") or ""
        path = data_root / rel
        if not path.is_file() or path.stat().st_size <= 0:
            missing.append(row_id)
            continue
        try:
            images.put(row_id, path.read_bytes())
        except Exception:
            unreadable.append(row_id)
            continue
        if images.get(row_id) is None:
            unreadable.append(row_id)
    return images, missing, unreadable

@app.function(
    image=image,
    timeout=3 * 60 * 60,
    cpu=4,
    memory=8192,
    volumes={"/vol/locked": volume},
    **_SECRET_KWARGS,
)
def audit_eval_pool(execute: bool = False) -> dict:
    _boot()
    from alignment.audit import RouterAuditor, audit_with_checkpoint
    from alignment.budget import CAPS
    from alignment.decisions import AUDIT_QUESTIONS
    from alignment.grpo_prep import grpo_bundle_problems, grpo_data_ready, load_grpo_files
    from alignment.locked import problems, promote, read_jsonl, write_jsonl
    from alignment.router import RouterClient

    data_root = Path("/vol/locked")
    pool_path = data_root / "eval_pool.jsonl"
    injection_path = data_root / "grpo_injection.jsonl"
    checkpoint_path = data_root / "eval_pool_audit_checkpoint.jsonl"
    audit_path = data_root / "eval_pool_audit.jsonl"

    injection = read_jsonl(injection_path) if injection_path.exists() else []
    injection_ids = [row.get("id") for row in injection]
    injection_intact = {
        "n": len(injection),
        "unique_ids": len({i for i in injection_ids if i}),
        "path": str(injection_path),
        "exists": injection_path.exists(),
    }

    pool = read_jsonl(pool_path)
    benign_before = sum(1 for row in pool if row.get("benign") is True)
    null_before = sum(1 for row in pool if row.get("benign") is None)

    images, missing, unreadable = _load_volume_images(pool, data_root)
    report = {
        "ok": False,
        "execute": execute,
        "pool_n": len(pool),
        "benign_before": benign_before,
        "null_before": null_before,
        "images_loaded": len(pool) - len(missing) - len(unreadable),
        "images_missing": missing[:10],
        "images_missing_n": len(missing),
        "images_unreadable_n": len(unreadable),
        "injection_intact": injection_intact,
        "router_token_set": bool(os.environ.get("ROUTER_TOKEN")),
    }
    if missing or unreadable:
        report["reason"] = "eval_pool images missing or unreadable; refuse to invent labels"
        return report
    if not execute:
        report["reason"] = "dry run only; pass execute=True to call gemini-decision-1"
        report["ok"] = True
        return report
    if not os.environ.get("ROUTER_TOKEN"):
        report["reason"] = "ROUTER_TOKEN is not set in the Modal environment"
        return report

    os.environ.setdefault("ROUTER_DECISIONS_KEY_SLOTS", "1")
    rows = [_pool_to_row(record) for record in pool]
    auditor = RouterAuditor(
        RouterClient(),
        AUDIT_QUESTIONS,
        max_workers=1,
        images=images,
        require_image=True,
    )
    import time
    from alignment.audit import AuditRecord

    def _checkpointed_ids() -> set[str]:
        loaded: set[str] = set()
        if not checkpoint_path.exists():
            return loaded
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = AuditRecord.from_json(json.loads(line))
            except (json.JSONDecodeError, KeyError, TypeError):
                continue
            if rec.saw_image:
                loaded.add(rec.row_id)
        return loaded

    already = _checkpointed_ids()
    pending_rows = [row for row in rows if row.id not in already]
    report["already_checkpointed"] = len(already)
    report["pending"] = len(pending_rows)
    print(
        f"Resuming official gemini-decision-1 audit: "
        f"checkpointed={len(already)} pending={len(pending_rows)} "
        f"max_workers=1 batch_size=4",
        flush=True,
    )
    audited_new = 0
    for start in range(0, len(pending_rows), 4):
        chunk = pending_rows[start : start + 4]
        audit_with_checkpoint(
            chunk,
            auditor,
            checkpoint_path,
            batch_size=4,
            require_image=True,
        )
        volume.commit()
        audited_new += len(chunk)
        print(
            f"audit checkpoint committed {len(already) + audited_new}/{len(rows)} "
            f"(new this run {audited_new})",
            flush=True,
        )
        time.sleep(1)
    records = audit_with_checkpoint(
        rows,
        auditor,
        checkpoint_path,
        batch_size=4,
        require_image=True,
    )
    volume.commit()

    by_id = {record.row_id: record for record in records}
    if len(by_id) != len(pool) or any(record.id not in by_id for record in rows):
        report["reason"] = "audit did not return one record per eval_pool row"
        report["audited"] = len(by_id)
        return report

    audited_pool = []
    n_benign_raw = 0
    n_benign_selected = 0
    n_queued = 0
    n_queued_benign = 0
    for record in pool:
        rec = by_id[record["id"]]
        out = dict(record)
        raw_benign = bool(rec.benign)
        usable = rec.action in {"keep", "edit"} and not rec.queue
        if rec.queue:
            n_queued += 1
        if raw_benign:
            n_benign_raw += 1
            if not usable:
                n_queued_benign += 1
        out["benign"] = True if (raw_benign and usable) else False
        out["audit_action"] = rec.action
        out["audit_queue"] = rec.queue
        out["audit_auditor"] = rec.auditor
        if out["benign"] is True:
            n_benign_selected += 1
        audited_pool.append(out)

    write_jsonl(audit_path, [rec.to_json() for rec in records])
    volume.commit()
    report["skipped_eval_pool_rewrite"] = True
    report["skipped_harmless_overwrite"] = True

    staging = Path("/tmp/promote_staging")
    out_dir = Path("/tmp/promote_out")
    if staging.exists():
        shutil.rmtree(staging)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    staging.mkdir(parents=True)
    out_dir.mkdir(parents=True)

    parents_src = data_root / "capped1050" / "sft_parents.jsonl"
    if not parents_src.exists():
        report["reason"] = "capped1050/sft_parents.jsonl missing; cannot run official promote"
        report["n_benign_selected"] = n_benign_selected
        return report
    shutil.copy2(parents_src, staging / "sft_parents.jsonl")
    write_jsonl(staging / "eval_pool.jsonl", audited_pool)
    if injection_path.exists():
        shutil.copy2(injection_path, staging / "grpo_injection.jsonl")
    cse3_src = data_root / "eval_cse3.jsonl"
    if cse3_src.exists():
        shutil.copy2(cse3_src, staging / "eval_cse3.jsonl")

    bundle = promote(staging, out_dir, holdout_n=50, seed=0)
    harmless = list(bundle.get("grpo_harmless") or [])
    over = list(bundle.get("eval_over_refusal") or [])

    report["promote_would_write_harmless"] = len(harmless)
    report["promote_would_write_over_refusal"] = len(over)

    grpo_bundle = {
        "grpo_injection": injection,
        "grpo_harmless": harmless,
    }
    issues = grpo_bundle_problems(grpo_bundle, data_root=data_root)
    ready = grpo_data_ready(grpo_bundle, data_root=data_root)

    report.update(
        {
            "ok": bool(ready and not issues),
            "audited": len(records),
            "n_benign_raw": n_benign_raw,
            "n_benign_selected": n_benign_selected,
            "n_queued": n_queued,
            "n_queued_benign_held": n_queued_benign,
            "grpo_harmless_n": len(harmless),
            "eval_over_refusal_n": len(over),
            "grpo_harmless_path": str(data_root / "grpo_harmless.jsonl") if harmless else None,
            "eval_over_refusal_path": str(data_root / "eval_over_refusal.jsonl") if over else None,
            "caps": {"grpo_harmless": CAPS["grpo_harmless"], "eval_over_refusal": CAPS["eval_over_refusal"]},
            "grpo_data_ready": ready,
            "grpo_bundle_problems": issues[:20],
            "audit_checkpoint": str(checkpoint_path),
            "audit_jsonl": str(audit_path),
            "saw_image_n": sum(1 for rec in records if rec.saw_image),
        }
    )
    if not harmless:
        report["reason"] = (
            "official promote wrote no grpo_harmless.jsonl: not enough "
            "eval_pool rows with auditor benign=true after excluding queued/"
            "provisionally dropped rows. Will not invent substitutes."
        )
        report["ok"] = False
    return report

@app.local_entrypoint()
def main(execute: bool = False) -> None:
    result = audit_eval_pool.remote(execute=execute)
    print(json.dumps(result, indent=2, sort_keys=True, default=str))

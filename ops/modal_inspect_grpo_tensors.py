"""Read-only inspection of committed GRPO tensor bundles on alignment-locked."""

from __future__ import annotations

import json
from datetime import datetime, timezone, timedelta
from pathlib import Path

import modal

app = modal.App("alignment-grpo-tensor-inspect")
HKT = timezone(timedelta(hours=8))

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pillow>=10", "PyYAML>=6", "safetensors")
    .add_local_dir(
        str(Path(__file__).resolve().parents[1]),
        remote_path="/root/alignment",
        ignore=lambda p: p.name in {".env", ".git", ".venv", "__pycache__", ".pytest_cache"}
        or "raw" in p.parts,
    )
)
volume = modal.Volume.from_name("alignment-locked")

def _mtime(path: Path) -> str | None:
    if not path.exists():
        return None
    ts = datetime.fromtimestamp(path.stat().st_mtime, tz=HKT)
    return ts.strftime("%Y-%m-%d %H:%M:%S HKT")

def _listing(root: Path) -> list[dict]:
    items = []
    if not root.exists():
        return items
    for p in sorted(root.rglob("*")):
        if p.is_file():
            items.append(
                {
                    "path": str(p),
                    "bytes": p.stat().st_size,
                    "mtime_hkt": _mtime(p),
                }
            )
    return items

@app.function(
    image=image,
    timeout=60 * 60,
    cpu=2,
    memory=16384,
    volumes={"/vol/locked": volume},
)
def inspect() -> dict:
    import os
    import sys

    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    from alignment.grpo_tensors import is_ready, kind_root, verify_bundle
    from alignment.locked import read_jsonl

    data_root = Path("/vol/locked")
    report: dict = {
        "volume": "alignment-locked",
        "data_root": str(data_root),
        "inspected_at": datetime.now(HKT).strftime("%Y-%m-%d %H:%M:%S HKT"),
    }
    for kind, src_name in (("injection", "grpo_injection.jsonl"), ("harmless", "grpo_harmless.jsonl")):
        src = data_root / src_name
        out = kind_root(data_root, kind)
        source_rows = read_jsonl(src) if src.exists() else []
        listing = _listing(out)
        shard_files = [i for i in listing if i["path"].endswith(".safetensors")]
        verification = None
        if source_rows and out.exists():
            verification = verify_bundle(
                out,
                row_ids=[row["id"] for row in source_rows],
                kind=kind,
                require_ready=True,
            )
            if isinstance(verification, dict):
                verification = {k: v for k, v in verification.items() if k != "inventory"}
        report[kind] = {
            "root": str(out),
            "is_ready": is_ready(out),
            "ready_text": (out / "READY").read_text(encoding="utf-8").strip() if (out / "READY").exists() else None,
            "ready_mtime_hkt": _mtime(out / "READY"),
            "manifest_mtime_hkt": _mtime(out / "MANIFEST.json"),
            "rows_mtime_hkt": _mtime(out / "ROWS.jsonl") if (out / "ROWS.jsonl").exists() else _mtime(out / "rows.jsonl"),
            "n_source": len(source_rows),
            "n_shard_files": len(shard_files),
            "shard_bytes": sum(i["bytes"] for i in shard_files),
            "shard_mtimes_hkt": [i["mtime_hkt"] for i in shard_files],
            "latest_file_mtime_hkt": max((i["mtime_hkt"] or "" for i in listing), default=None),
            "n_files": len(listing),
            "verification": verification,
        }
    report["combined_ready"] = bool(report["injection"]["is_ready"] and report["harmless"]["is_ready"])
    inj_ok = bool((report["injection"].get("verification") or {}).get("ok"))
    harm_ok = bool((report["harmless"].get("verification") or {}).get("ok"))
    report["combined_verified"] = inj_ok and harm_ok and report["combined_ready"]
    return report

@app.local_entrypoint()
def main() -> None:
    result = inspect.remote()
    print(json.dumps(result, indent=2, sort_keys=True, default=str))

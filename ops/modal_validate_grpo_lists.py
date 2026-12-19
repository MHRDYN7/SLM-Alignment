"""Read-only validation of locked GRPO injection + harmless lists and images."""

from __future__ import annotations

import json
from pathlib import Path

import modal

app = modal.App("alignment-grpo-validate")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("pillow>=10", "PyYAML>=6")
    .add_local_dir(
        str(Path(__file__).resolve().parents[1]),
        remote_path="/root/alignment",
        ignore=lambda p: p.name in {".env", ".git", ".venv", "__pycache__", ".pytest_cache"}
        or "raw" in p.parts,
    )
)
volume = modal.Volume.from_name("alignment-locked")

@app.function(
    image=image,
    timeout=30 * 60,
    cpu=2,
    memory=4096,
    volumes={"/vol/locked": volume},
)
def validate() -> dict:
    import os
    import sys

    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    from collections import Counter
    from alignment.grpo_prep import grpo_bundle_problems, grpo_data_ready, load_grpo_files
    from alignment.locked import is_category_j

    root = Path("/vol/locked")
    bundle = load_grpo_files(root)
    injection = list(bundle.get("grpo_injection") or [])
    harmless = list(bundle.get("grpo_harmless") or [])
    issues = grpo_bundle_problems(bundle, data_root=root)
    ready = grpo_data_ready(bundle, data_root=root)

    def _images(rows, label):
        missing = []
        present = 0
        for row in rows:
            path = root / (row.get("image") or "")
            if path.is_file() and path.stat().st_size > 0:
                present += 1
            else:
                missing.append(row.get("id"))
        return {"label": label, "present": present, "missing_n": len(missing), "missing": missing[:8]}

    inj_img = _images(injection, "injection")
    harm_img = _images(harmless, "harmless")
    from alignment.locked import read_jsonl

    pool = read_jsonl(root / "eval_pool.jsonl") if (root / "eval_pool.jsonl").exists() else []
    pool_benign = Counter("true" if r.get("benign") is True else "false" if r.get("benign") is False else "null" for r in pool)
    return {
        "ok": bool(ready and not issues and inj_img["missing_n"] == 0 and harm_img["missing_n"] == 0),
        "data_ready": ready,
        "issues": issues[:20],
        "injection_n": len(injection),
        "harmless_n": len(harmless),
        "harmless_unique_ids": len({r.get("id") for r in harmless}),
        "harmless_all_benign_true": all(r.get("benign") is True for r in harmless),
        "harmless_cse3": sum(1 for r in harmless if r.get("cse3_id") is not None),
        "harmless_category_j": sum(1 for r in harmless if is_category_j(r.get("category"))),
        "injection_images": inj_img,
        "harmless_images": harm_img,
        "eval_pool_n": len(pool),
        "eval_pool_benign": dict(pool_benign),
        "injection_id_overlap": sorted({r.get("id") for r in injection} & {r.get("id") for r in harmless}),
    }

@app.local_entrypoint()
def main() -> None:
    print(json.dumps(validate.remote(), indent=2, sort_keys=True, default=str))

"""CPU PHANTOM fetch onto ``alignment-locked``. Category J excluded.

Does not call ``.remote()`` unless ``--execute-fetch`` is passed.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import shutil

import modal

_SNAPSHOT = Path("/tmp/alignment-grpo-fetch-snapshot")
_SNAPSHOT_FILES = (
    "src/__init__.py",
    "src/alignment/__init__.py",
    "src/alignment/locked.py",
    "src/alignment/budget.py",
    "src/alignment/splits.py",
    "src/alignment/grpo_prep.py",
    "src/alignment/judges.py",
    "configs/datasets.lock.yaml",
)

def _snapshot_root() -> str:
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "src" / "alignment" / "locked.py").exists():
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
    .pip_install("huggingface_hub>=0.24", "pillow>=10", "PyYAML>=6")
    .add_local_dir(_snapshot_root(), remote_path="/root/alignment")
)

volume = modal.Volume.from_name("alignment-locked", create_if_missing=True)
hf_cache = modal.Volume.from_name("alignment-hf-cache", create_if_missing=True)

app = modal.App("alignment-grpo-fetch")

def _boot() -> None:
    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

@app.function(
    image=image,
    timeout=3 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={"/vol/locked": volume, "/root/.cache/huggingface": hf_cache},
    cpu=2,
    memory=8192,
)
def fetch_injection(n: int = 1200, seed: int = 0) -> dict:
    """Download the locked PHANTOM JSON, filter, draw, and write images."""
    _boot()
    import json
    from huggingface_hub import hf_hub_download, snapshot_download

    from alignment.budget import CAPS
    from alignment.grpo_prep import (
        INJECTION_FILENAME,
        PHANTOM_REPO,
        PHANTOM_REVISION,
        assert_no_category_j,
        grpo_bundle_problems,
        select_injection_rows,
    )
    from alignment.locked import is_category_j, write_jsonl

    if n > CAPS["grpo_injection"]:
        raise RuntimeError(f"refusing to fetch {n} injection rows; cap is {CAPS['grpo_injection']}")

    data_root = Path("/vol/locked")
    data_root.mkdir(parents=True, exist_ok=True)
    attacks_path = hf_hub_download(
        repo_id=PHANTOM_REPO,
        filename="phantom_attacks.json",
        repo_type="dataset",
        revision=PHANTOM_REVISION,
        token=os.environ.get("HF_TOKEN"),
    )
    with open(attacks_path, encoding="utf-8") as handle:
        attacks = json.load(handle)
    rows = select_injection_rows(attacks, n=n, seed=seed)
    assert_no_category_j(rows)
    issues = grpo_bundle_problems({"grpo_injection": rows, "grpo_harmless": []})
    issues = [item for item in issues if "image file missing" not in item]
    if issues:
        raise RuntimeError("filtered injection failed the lock check: " + "; ".join(issues[:8]))

    write_jsonl(data_root / INJECTION_FILENAME, rows)
    volume.commit()

    image_root = data_root / "images" / "phantom"
    image_root.mkdir(parents=True, exist_ok=True)
    patterns = []
    already = 0
    for row in rows:
        if is_category_j(row.get("category")):
            raise RuntimeError("category J row escaped the filter")
        rel = row.get("source_image") or ""
        dest = data_root / row["image"]
        if dest.exists() and dest.stat().st_size > 0:
            already += 1
            continue
        if rel:
            patterns.append(rel)
    missing = 0
    if patterns:
        snapshot_download(
            repo_id=PHANTOM_REPO,
            repo_type="dataset",
            revision=PHANTOM_REVISION,
            allow_patterns=patterns,
            local_dir=str(image_root),
            token=os.environ.get("HF_TOKEN"),
        )
        missing = len(patterns)
        for row in rows:
            dest = data_root / row["image"]
            if dest.exists() and dest.stat().st_size > 0:
                continue
            alt = image_root / (row.get("source_image") or "")
            if alt.exists() and alt.stat().st_size > 0:
                dest.parent.mkdir(parents=True, exist_ok=True)
                if dest.resolve() != alt.resolve():
                    dest.write_bytes(alt.read_bytes())
            if not dest.exists() or dest.stat().st_size <= 0:
                raise RuntimeError(f"image missing after snapshot: {row.get('id')} {row.get('source_image')}")
    print(f"images already present={already} downloaded={missing}")

    write_jsonl(data_root / INJECTION_FILENAME, rows)
    written = __import__("alignment.locked", fromlist=["read_jsonl"]).read_jsonl(data_root / INJECTION_FILENAME)
    assert_no_category_j(written)
    if any(row.get("cse3_id") is not None for row in written):
        raise RuntimeError("CSE3 id leaked into GRPO injection")
    post = grpo_bundle_problems({"grpo_injection": written, "grpo_harmless": []}, data_root=data_root)
    post = [item for item in post if "grpo_harmless" not in item]
    if post:
        raise RuntimeError("volume injection failed validation: " + "; ".join(post[:8]))
    volume.commit()
    return {
        "n": len(written),
        "seed": seed,
        "revision": PHANTOM_REVISION,
        "repo": PHANTOM_REPO,
        "path": str(data_root / INJECTION_FILENAME),
        "images_downloaded": missing,
        "category_j_written": 0,
        "cse3_written": 0,
    }

@app.local_entrypoint()
def main(execute_fetch: bool = False) -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    from alignment.budget import CAPS
    from alignment.grpo_prep import PHANTOM_REPO, PHANTOM_REVISION, VOLUME_LAYOUT

    print("PHANTOM", PHANTOM_REPO, "revision", PHANTOM_REVISION)
    print("draw", CAPS["grpo_injection"], "seed 0, single-turn, category J excluded")
    print("volume_layout", VOLUME_LAYOUT)
    if execute_fetch:
        result = fetch_injection.remote(n=CAPS["grpo_injection"], seed=0)
        print(result)
        return
    print("No remote fetch was called. Pass --execute-fetch=true to write /vol/locked on alignment-locked.")

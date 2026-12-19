"""Old CPU curation app. Does not train. Pins here are stale.

``modal run ops/modal_cpu_prep.py`` uses secret ``alignment-data-prep``.
Fetch is ``ops/modal_fetch.py``.
"""

from __future__ import annotations

import modal

app = modal.App("alignment-data-prep")

_ROOT_LOCAL = "."

def _ignore(path) -> bool:
    parts = set(path.parts)
    name = path.name
    if name in {".env", ".git", ".venv", "__pycache__", ".pytest_cache"}:
        return True
    if name.endswith(".pyc") or name.endswith(".egg-info"):
        return True
    if "data" in parts and "raw" in parts:
        return True
    return False

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("PyYAML>=6", "datasets>=2.18", "huggingface_hub>=0.24", "pillow>=10")
    .add_local_dir(_ROOT_LOCAL, remote_path="/root/alignment", ignore=_ignore)
)

volume = modal.Volume.from_name("alignment-data-prep", create_if_missing=True)
hf_cache = modal.Volume.from_name("alignment-hf-cache", create_if_missing=True)

@app.function(
    image=image,
    cpu=8,
    memory=16384,
    timeout=12 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={"/vol": volume, "/root/.cache/huggingface": hf_cache},
)
def curate() -> dict:
    """Export the pinned text, then audit and repair. No fit loop."""
    import json
    import os
    import subprocess
    import sys
    from pathlib import Path

    os.chdir("/root/alignment")
    env = os.environ.copy()
    env["PYTHONPATH"] = "/root/alignment/src:/root/alignment"
    env["HF_HOME"] = "/root/.cache/huggingface"
    env.setdefault("ROUTER_DECISIONS_KEY_SLOTS", "10")
    raw = "/vol/text"
    out = "/vol/processed"
    variants = "/vol/variants"
    Path(raw).mkdir(parents=True, exist_ok=True)
    Path(out).mkdir(parents=True, exist_ok=True)
    Path(variants).mkdir(parents=True, exist_ok=True)

    def _run(args: list[str]) -> int:
        completed = subprocess.run(
            [sys.executable, "-m", "alignment.cli", *args],
            env=env,
            check=False,
        )
        volume.commit()
        hf_cache.commit()
        return completed.returncode

    export_code = _run(["export-hub", "--dest", raw])
    if export_code != 0:
        return {"export_code": export_code, "prep_code": None}
    prep_code = _run(
        [
            "prep",
            "--live",
            "--repair-responses",
            "--config",
            "configs/data.yaml",
            "--fixtures",
            raw,
            "--out",
            out,
            "--variants",
            variants,
        ]
    )
    summary: dict = {"export_code": export_code, "prep_code": prep_code}
    manifest_path = Path(out) / "manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        summary["mode"] = manifest.get("mode")
        summary["counts"] = manifest.get("counts")
    return summary

@app.local_entrypoint()
def main() -> None:
    print(curate.remote())

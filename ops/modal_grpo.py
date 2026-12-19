"""GRPO on Modal. Prints the plan. Does not set ``MODAL_GPU_EXECUTE``.

Fits only when that flag is already set. Prefers B300, else A100-40GB.
"""

from __future__ import annotations

import os

import modal

PREFERRED_GPU = "B300"
FALLBACK_GPU = "A100-40GB"
TRANSFORMERS_INSTALL = (
    "transformers[serving] @ git+https://github.com/huggingface/transformers.git@3924b12e5eb50c905ddbca311c829b31e8b2707b"
)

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
    .pip_install(
        "torch",
        "torchvision",
        "pillow>=10",
        "peft>=0.14",
        "huggingface_hub>=0.24",
        "PyYAML>=6",
    )
    .pip_install(TRANSFORMERS_INSTALL)
    .add_local_dir(_ROOT_LOCAL, remote_path="/root/alignment", ignore=_ignore)
)

gpu_volume = modal.Volume.from_name("alignment-gpu", create_if_missing=True)
locked_volume = modal.Volume.from_name("alignment-locked", create_if_missing=True)
hf_cache = modal.Volume.from_name("alignment-hf-cache", create_if_missing=True)

app = modal.App("alignment-grpo")

def _armed() -> bool:
    return os.environ.get("MODAL_GPU_EXECUTE") == "1"

def _data_root():
    from pathlib import Path

    for candidate in (Path("/data/alignment-locked"), Path("/vol/locked")):
        if (candidate / "grpo_injection.jsonl").is_file():
            return candidate
    for candidate in (Path("/data/alignment-locked"), Path("/vol/locked")):
        if candidate.is_dir():
            return candidate
    return Path("/data/alignment-locked")

def _boot() -> None:
    import sys

    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

def _gpu() -> str:
    wanted = os.environ.get("MODAL_GRPO_GPU") or PREFERRED_GPU
    return wanted

@app.function(
    image=image,
    gpu=PREFERRED_GPU,
    timeout=30 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={"/vol": gpu_volume, "/data/alignment-locked": locked_volume, "/root/.cache/huggingface": hf_cache},
)
def probe_max_batch(kind: str = "injection") -> dict:
    """Max-batch search only. Refuses unless the execute flag and data are ready."""
    _boot()
    from pathlib import Path

    from grpo.fit import fit

    if not _armed():
        from alignment.grpo_loop import plan_max_batch

        plan = plan_max_batch(PREFERRED_GPU)
        plan["note"] = "MODAL_GPU_EXECUTE is not set; no GPU probe ran."
        return plan
    result = fit(
        _data_root(),
        Path("/vol/grpo-batch"),
        init_dir=Path("/vol/dpo"),
        kind=kind,
        execute=False,
    )
    if not result.get("data_ready") or not result.get("init_ready"):
        raise RuntimeError(
            "refusing max-batch: GRPO data or the init checkpoint is not ready "
            f"(data_ready={result.get('data_ready')}, init_ready={result.get('init_ready')})"
        )
    from alignment.grpo_loop import search_max_batch
    from alignment.grpo_prep import load_grpo_files

    bundle = load_grpo_files(_data_root())
    key = "grpo_harmless" if kind == "harmless" else "grpo_injection"
    probed = search_max_batch(
        list(bundle[key]),
        init_dir=Path("/vol/dpo"),
        data_root=_data_root(),
        kind=kind,
        execute=True,
    )
    Path("/vol/grpo-batch").mkdir(parents=True, exist_ok=True)
    (Path("/vol/grpo-batch") / "max_batch.json").write_text(
        __import__("json").dumps(probed, indent=2),
        encoding="utf-8",
    )
    gpu_volume.commit()
    return probed

@app.function(
    image=image,
    gpu=PREFERRED_GPU,
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={"/vol": gpu_volume, "/data/alignment-locked": locked_volume, "/root/.cache/huggingface": hf_cache},
)
def train_grpo(kind: str = "injection") -> dict:
    """Main GRPO fit. Always probes max batch first. Does not set the execute flag."""
    _boot()
    return _run_train(kind)

def _run_train(kind: str) -> dict:
    from pathlib import Path

    from alignment.checkpoints import push_model
    from grpo.fit import fit

    return _run_train(kind)

@app.function(
    image=image,
    gpu=FALLBACK_GPU,
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={"/vol": gpu_volume, "/data/alignment-locked": locked_volume, "/root/.cache/huggingface": hf_cache},
)
def train_grpo_a100(kind: str = "injection") -> dict:
    """Same fit on A100 40GB if B300 is not used."""
    _boot()
    return _run_train(kind)

@app.local_entrypoint()
def main() -> None:
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    from alignment.budget import report
    from alignment.grpo_loop import plan_max_batch
    from alignment.grpo_prep import VOLUME_LAYOUT

    print(report())
    print("preferred_gpu", PREFERRED_GPU, "fallback_gpu", FALLBACK_GPU)
    print("volume_layout", VOLUME_LAYOUT)
    print(plan_max_batch(PREFERRED_GPU))
    print("No GPU function was called.")
    if _gpu() and os.environ.get("MODAL_GPU_EXECUTE") == "1":
        raise SystemExit("ops/modal_grpo.py entrypoint will not start a GPU job")

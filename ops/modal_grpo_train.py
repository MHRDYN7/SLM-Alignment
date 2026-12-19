"""B300 GRPO from precomputed tensors. No A100 fallback. ``torch.compile`` off.

This script trains every injection prompt, then the harmless rows. That is not
the 1 Dec interleaved plan. ``--execute`` refuses before it requests a GPU.
``ALIGNMENT_GRPO_UNLOCK`` does not enable this entry. The interleaved entry is
``ops/modal_grpo_phase1.py``, and that launch stays held.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import modal

app = modal.App("alignment-grpo-train")

_ROOT_LOCAL = "."

PREFERRED_GPU = "B300"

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

train_image = (
    modal.Image.from_registry("pytorch/pytorch:2.15.0-cuda13.2-cudnn9-devel")
    .env({"HF_HOME": "/root/.cache/huggingface"})
    .run_commands(
        "apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends git "
        "&& rm -rf /var/lib/apt/lists/*",
        "python3 -m pip install --break-system-packages "
        "'transformers @ git+https://github.com/huggingface/transformers.git@3924b12e5eb50c905ddbca311c829b31e8b2707b' "
        "'peft>=0.14' 'pillow>=10' 'huggingface_hub>=0.24' 'PyYAML>=6' kernels accelerate",
    )
    .run_commands(
        "python3 -m pip install --break-system-packages torchvision safetensors einops",
    )
    .add_local_dir(_ROOT_LOCAL, remote_path="/root/alignment", ignore=_ignore)
)

gpu_volume = modal.Volume.from_name("alignment-gpu", create_if_missing=True)
hf_cache = modal.Volume.from_name("alignment-hf-cache", create_if_missing=True)
locked_volume = modal.Volume.from_name("alignment-locked", create_if_missing=True)

_TRAIN_MOUNTS = {
    "/vol/locked": locked_volume,
    "/output": gpu_volume,
    "/root/.cache/huggingface": hf_cache,
}

LOCKED_ROOT = Path("/vol/locked")
DPO_INIT_CANDIDATES = (Path("/output/dpo"), Path("/vol/dpo"))

def _boot() -> None:
    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

def _find_init() -> Path | None:
    from alignment.grpo_prep import init_checkpoint_ready

    for path in DPO_INIT_CANDIDATES:
        if init_checkpoint_ready(path):
            return path
    return None

def _preflight(kind: str) -> dict:
    from alignment.grpo_prep import grpo_bundle_problems, grpo_data_ready, load_grpo_files
    from alignment.grpo_tensors import is_ready, kind_root

    bundle = load_grpo_files(LOCKED_ROOT)
    issues = grpo_bundle_problems(bundle, data_root=LOCKED_ROOT)
    data_ready = grpo_data_ready(bundle, data_root=LOCKED_ROOT)
    init_dir = _find_init()
    tensor_dir = kind_root(LOCKED_ROOT, kind)
    tensors_ready = is_ready(tensor_dir)
    return {
        "data_ready": data_ready,
        "issues": issues[:20],
        "injection_n": len(bundle.get("grpo_injection") or []),
        "harmless_n": len(bundle.get("grpo_harmless") or []),
        "init_dir": str(init_dir) if init_dir else None,
        "init_ready": init_dir is not None,
        "tensor_root": str(tensor_dir),
        "tensors_ready": tensors_ready,
        "gpu": PREFERRED_GPU,
    }

@app.function(
    image=train_image,
    gpu=PREFERRED_GPU,
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_TRAIN_MOUNTS,
    memory=131072,
    cpu=8,
)
def train_grpo_from_tensors(kind: str = "both", execute: bool = False) -> dict:
    """Preflight only. The sequential injection-then-harmless schedule does not run."""
    _boot()

    pre_inj = _preflight("injection")
    pre_harm = _preflight("harmless")
    pre = {
        "injection": pre_inj,
        "harmless": pre_harm,
        "data_ready": bool(pre_inj["data_ready"] and pre_harm["data_ready"]),
        "init_ready": bool(pre_inj["init_ready"]),
        "init_dir": pre_inj["init_dir"],
        "injection_n": pre_inj["injection_n"],
        "harmless_n": pre_harm["harmless_n"],
        "injection_tensors_ready": pre_inj["tensors_ready"],
        "harmless_tensors_ready": pre_harm["tensors_ready"],
        "injection_tensor_root": pre_inj["tensor_root"],
        "harmless_tensor_root": pre_harm["tensor_root"],
        "issues": list(pre_inj.get("issues") or []) + list(pre_harm.get("issues") or []),
        "gpu": PREFERRED_GPU,
        "arms": ["injection", "harmless"],
        "schedule": "refused_not_interleaved",
    }
    print("GRPO preflight", json.dumps(pre, default=str), flush=True)
    if not pre["data_ready"]:
        return {"execute": False, "refused": True, "reason": "GRPO lists not validated", "preflight": pre}
    if not pre["init_ready"]:
        return {"execute": False, "refused": True, "reason": "DPO init checkpoint not found", "preflight": pre}
    if not pre["injection_tensors_ready"]:
        return {
            "execute": False,
            "refused": True,
            "reason": f"precomputed GRPO tensors are not READY at {pre['injection_tensor_root']}",
            "preflight": pre,
        }
    if not pre["harmless_tensors_ready"]:
        return {
            "execute": False,
            "refused": True,
            "reason": f"precomputed GRPO tensors are not READY at {pre['harmless_tensor_root']}",
            "preflight": pre,
        }
    if not execute:
        return {"execute": False, "refused": True, "reason": "execute=False", "preflight": pre}

    from alignment.grpo_hold import sequential_entry_message

    return {
        "execute": False,
        "refused": True,
        "reason": sequential_entry_message(),
        "preflight": pre,
    }

@app.local_entrypoint()
def main(kind: str = "both", execute: bool = False) -> None:
    if not execute:
        print("No GPU function was called. This script is not the interleaved GRPO entry.")
        return
    raise SystemExit(
        "Refusing to launch ops/modal_grpo_train.py. It would train all injection "
        "prompts, then the harmless rows. The 1 Dec plan interleaves the arms in "
        "ops/modal_grpo_phase1.py, and that launch stays held. "
        "ALIGNMENT_GRPO_UNLOCK does not enable this script."
    )

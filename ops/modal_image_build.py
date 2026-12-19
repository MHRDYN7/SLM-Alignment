"""CPU-only image build check for the GRPO probe/phase-1 image.

Runs the exact image layers from ops/modal_batch_probe.py on a cheap CPU
container so layer caching is verified before any B300 job is launched.
Fused DeltaNet kernels come from the HF Hub via the kernels package
(use_kernels=True), not from a source compile in the image. No GPU, no training, no eval.
"""

from __future__ import annotations

import os
import sys

import modal

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/root/alignment/ops")
from modal_batch_probe import probe_image

app = modal.App("alignment-image-build")

@app.function(image=probe_image, cpu=4.0, memory=8192, timeout=3600)
def check_image() -> dict:
    import importlib.metadata as md
    import platform

    import torch

    info = {
        "executable": sys.executable,
        "sys_path": sys.path,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
    }
    for pkg in ("transformers", "peft", "accelerate", "kernels"):
        try:
            info[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            info[pkg] = None
    try:
        import kernels
        info["kernels_import"] = "ok"
    except Exception as e:
        info["kernels_import"] = f"{type(e).__name__}: {e}"
    import subprocess
    info["pip_list"] = subprocess.run([sys.executable,"-m","pip","list"],capture_output=True,text=True).stdout
    print(info)
    return {k:str(v) for k,v in info.items()}

@app.local_entrypoint()
def main() -> None:
    print(check_image.remote())

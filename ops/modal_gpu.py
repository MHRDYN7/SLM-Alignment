"""SFT, DPO, GRPO, and inference on Modal.

``modal run ops/modal_gpu.py`` prints the schedule. It does not set
``MODAL_GPU_EXECUTE``. A GPU function runs only when that flag is already
set, the volume has validated SFT data, and the caller asked for SFT.
Prefers B300, else A100-40GB. Do not run ``ops/modal_cpu_prep.py``.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("alignment-gpu")

_ROOT_LOCAL = "."

B300_USD_PER_HOUR = 7.10
B300_USD_PER_SEC = 0.001972
A100_40_USD_PER_HOUR = 2.10
A100_40_USD_PER_SEC = 0.000583

PREFERRED_GPU = "B300"
FALLBACK_GPU = "A100-40GB"

def _is_gpu_schedule_error(exc: BaseException) -> bool:
    """True only when the requested GPU could not be allocated or started.

    CUDA OOM, ImportError, and other errors after the GPU is already running
    must never start a second GPU. Do not match generic words like
    "capacity" that also appear in CUDA OOM messages.
    """
    name = type(exc).__name__.lower()
    text = f"{name}: {exc}".lower()
    if any(
        token in name or token in text
        for token in (
            "outofmemory",
            "out of memory",
            "cuda oom",
            "importerror",
            "modulenotfound",
            "einops",
            "valueerror",
            "executionerror",
        )
    ):
        return False
    needles = (
        "no available",
        "gpu not available",
        "not available",
        "resources unavailable",
        "resource exhausted",
        "could not schedule",
        "out of capacity",
        "insufficient gpu",
        "no gpu",
        "quota exceeded",
        "timeout creating",
    )
    return any(n in text for n in needles)

CANDIDATE_DATA_VOLUMES = (
    "alignment-locked",
    "alignment-fetch",
    "alignment-sft",
    "alignment-gpu",
    "alignment-data-prep",
)

READY_NAMES = (
    "SFT_READY",
    "READY",
    "READY.txt",
    "sft.READY",
    "status.json",
    "ready.json",
    "sft_train.jsonl",
)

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

inspect_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("Pillow>=10", "PyYAML>=6")
    .add_local_dir(_ROOT_LOCAL, remote_path="/root/alignment", ignore=_ignore)
)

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
prep_volume = modal.Volume.from_name("alignment-data-prep")
locked_volume = modal.Volume.from_name("alignment-locked", create_if_missing=True)

_INSPECT_MOUNTS = {
    "/vol/locked": locked_volume,
    "/output": gpu_volume,
}
_TRAIN_MOUNTS = {
    "/vol/locked": locked_volume,
    "/output": gpu_volume,
    "/root/.cache/huggingface": hf_cache,
}
_LEGACY_MOUNTS = {
    "/vol": gpu_volume,
    "/data/alignment-locked": locked_volume,
    "/root/.cache/huggingface": hf_cache,
}
CAPPED_JSONL = Path("/vol/locked/capped1050")
LOCKED_ROOT = Path("/vol/locked")
TENSOR_ROOT = Path("/vol/locked/sft_tensors")
SFT_OUTPUT = Path("/output/sft")
DPO_TENSOR_ROOT = Path("/vol/locked/dpo_tensors")
DPO_OUTPUT = Path("/output/dpo")
DPO_INIT = Path("/output/sft")

def _armed() -> bool:
    return os.environ.get("MODAL_GPU_EXECUTE") == "1"

def _boot() -> None:
    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    os.environ.setdefault("HF_HOME", "/root/.cache/huggingface")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

def _inspect_mounted_roots() -> dict:
    from sft.fit import inspect_data_root

    roots = []
    for base in (Path("/vol/locked"), Path("/vol"), Path("/data")):
        if not base.exists():
            continue
        roots.append(base)
        if base.is_dir():
            for child in sorted(base.iterdir()):
                if child.is_dir() and child.name != "full":
                    roots.append(child)
    reports = []
    ready = None
    for root in roots:
        report = inspect_data_root(root)
        reports.append(report)
        if report.get("ready") and ready is None:
            data_root = str(report.get("data_root") or "")
            if data_root.rstrip("/").endswith("/full") or data_root.endswith("full"):
                report = dict(report)
                report["ready"] = False
                report["problems"] = list(report.get("problems") or []) + [
                    "refusing the full/ tree; use capped1050"
                ]
                reports[-1] = report
                continue
            ready = report
    return {
        "ready": bool(ready),
        "chosen": ready,
        "reports": reports,
        "gpu_execute_env": _armed(),
    }

@app.function(
    image=inspect_image,
    timeout=10 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_INSPECT_MOUNTS,
)
def inspect_sft_volume() -> dict:
    """CPU only. Looks for validated SFT train/holdout data on mounted volumes."""
    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    return _inspect_mounted_roots()

@app.function(
    image=train_image,
    gpu=PREFERRED_GPU,
    timeout=2 * 60 * 60 + 15 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_TRAIN_MOUNTS,
    memory=131072,
    cpu=8,
)
def train_sft(execute: bool = False) -> dict:
    """Max-capacity one-epoch SFT from precomputed tensors on the locked volume.

    Loads `/vol/locked/sft_tensors`, probes max batch on the real GPU, runs a
    short timed job at that batch, prints a full-epoch estimate, then continues
    immediately into the one-epoch train on the same GPU allocation. Does not
    open JPEGs or call the image processor.
    """
    _boot()
    from pathlib import Path

    from sft.fit import fit_from_tensors, inspect_tensor_bundle

    tensor_root = TENSOR_ROOT
    inspection = inspect_tensor_bundle(tensor_root)
    counts = inspection.get("counts") or {}
    if not inspection.get("ready"):
        return {
            "execute": False,
            "refused": True,
            "reason": "precomputed SFT tensor bundle is not ready at /vol/locked/sft_tensors",
            "inspection": inspection,
        }
    if counts.get("sft_train") != 1000 or counts.get("sft_holdout") != 50:
        return {
            "execute": False,
            "refused": True,
            "reason": f"expected 1000/50 precomputed rows, got {counts}",
            "inspection": inspection,
        }
    if not execute and not _armed():
        return {
            "execute": False,
            "refused": True,
            "reason": "not armed: pass execute=True or set MODAL_GPU_EXECUTE=1",
            "inspection": inspection,
        }

    output_dir = SFT_OUTPUT
    gpu_name = os.environ.get("MODAL_GPU_NAME", PREFERRED_GPU)
    hf_info: dict = {}
    print(
        f"SFT GPU job armed on {gpu_name}. Loading tensors from {tensor_root}. "
        "This function will probe max batch, time a short run, print the estimate, "
        "then continue the full one-epoch train on this same GPU. "
        "No JPEG / no image_processor. torch.compile is disabled for this probe + timing + epoch run.",
        flush=True,
    )

    def persist_hook(path: Path, meta: dict) -> None:
        print(
            f"Committing checkpoint to alignment-gpu: step={meta.get('step')} "
            f"samples={meta.get('samples_seen')}/{meta.get('samples_total')}",
            flush=True,
        )
        gpu_volume.commit()
        if not meta.get("timing_complete"):
            print(
                "Volume committed; Hugging Face push deferred until after the timing estimate.",
                flush=True,
            )
            return
        from alignment.checkpoints import push_model

        try:
            message = (
                f"SFT step {meta.get('step')} "
                f"({meta.get('samples_seen')}/{meta.get('samples_total')})"
            )
            repo_id = push_model(path, "sft", commit_message=message)
            snap = meta.get("snapshot_dir")
            if snap:
                snap_path = Path(snap)
                if snap_path.is_dir() and snap_path.resolve() != Path(path).resolve():
                    step = meta.get("step")
                    path_in_repo = f"snapshots/step-{int(step):06d}" if step is not None else "snapshots/latest"
                    push_model(
                        snap_path,
                        "sft",
                        path_in_repo=path_in_repo,
                        commit_message=f"{message} snapshot",
                    )
            print(f"Updated public Hugging Face repo {repo_id} ({message})", flush=True)
            meta["hf_repo_id"] = repo_id
            meta["hf_private"] = False
            hf_info["repo_id"] = repo_id
            hf_info["private"] = False
        except Exception as exc:
            print(
                f"Hugging Face push failed after volume commit: {type(exc).__name__}: {exc}",
                flush=True,
            )

    def timing_hook(path: Path, meta: dict) -> None:
        print("Committing timing_estimate.json to alignment-gpu so it can be read mid-run.", flush=True)
        gpu_volume.commit()

    result = fit_from_tensors(
        tensor_root,
        output_dir,
        execute=True,
        persist_hook=persist_hook,
        gpu_name=gpu_name,
        compile_model=False,
        pack=True,
        cache_vision=False,
        probe=True,
        timing_hook=timing_hook,
    )
    gpu_volume.commit()
    result["inspection_counts"] = counts
    result["tensor_root"] = str(tensor_root)
    result["gpu"] = gpu_name
    result["hf_upload"] = "public mid-run and epoch-end pushes after each volume commit"
    result["hf_repo_id"] = hf_info.get("repo_id")
    result["hf_private"] = hf_info.get("private")
    return result

@app.function(
    image=train_image,
    gpu=FALLBACK_GPU,
    timeout=3 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_LEGACY_MOUNTS,
)
def train_dpo(rows: list) -> dict:
    _boot()
    from pathlib import Path

    from alignment.gpu_runs import run_dpo

    result = run_dpo(rows, Path("/vol/dpo"), init_dir=Path("/vol/sft"), execute=_armed())
    gpu_volume.commit()
    return result

@app.function(
    image=train_image,
    gpu=FALLBACK_GPU,
    timeout=8 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_LEGACY_MOUNTS,
)
def train_grpo(rows: list, kind: str) -> dict:
    _boot()
    from pathlib import Path

    from alignment.gpu_runs import run_grpo

    result = run_grpo(
        rows,
        Path(f"/vol/grpo-{kind}"),
        init_dir=Path("/vol/dpo"),
        kind=kind,
        execute=_armed(),
    )
    gpu_volume.commit()
    return result

@app.function(
    image=train_image,
    gpu=FALLBACK_GPU,
    timeout=2 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_LEGACY_MOUNTS,
)
def infer_eval(rows: list, protocol_on: bool, adapter: str) -> dict:
    """Greedy generations for a claim or over-refusal split. No metric judge."""
    _boot()
    from pathlib import Path

    from alignment.gpu_runs import run_eval

    tag = "protocol" if protocol_on else "plain"
    adapter_dir = Path(adapter) if adapter else None
    result = run_eval(
        rows,
        Path(f"/vol/eval-{tag}.jsonl"),
        adapter_dir=adapter_dir,
        protocol_on=protocol_on,
        execute=_armed(),
    )
    gpu_volume.commit()
    return result

@app.function(
    image=train_image,
    gpu=FALLBACK_GPU,
    timeout=20 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_LEGACY_MOUNTS,
)
def infer_one(row: dict, protocol_on: bool, adapter: str) -> dict:
    """One sample. The budget allows 30 of these, not a loop inside this call."""
    _boot()
    from pathlib import Path

    from alignment.gpu_runs import run_spotcheck

    adapter_dir = Path(adapter) if adapter else None
    result = run_spotcheck(
        row, adapter_dir=adapter_dir, protocol_on=protocol_on, execute=_armed()
    )
    gpu_volume.commit()
    return result

def _list_volumes_local() -> list[str]:
    try:
        proc = subprocess.run(
            ["modal", "volume", "list"],
            check=False,
            capture_output=True,
            text=True,
        )
    except OSError:
        return []
    names = []
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line or line.startswith("━") or line.startswith("┃ Name") or "─" in line[:4]:
            continue
        if line.startswith("│"):
            parts = [p.strip() for p in line.strip("│").split("│")]
            if parts and parts[0] and parts[0] != "Name":
                names.append(parts[0])
    return names

def _volume_has_sft_files(name: str) -> dict:
    proc = subprocess.run(
        ["modal", "volume", "ls", "--json", name, "/"],
        check=False,
        capture_output=True,
        text=True,
    )
    payload = {"name": name, "ok": proc.returncode == 0, "entries": []}
    if proc.returncode != 0:
        payload["error"] = (proc.stderr or proc.stdout)[-500:]
        return payload
    text = proc.stdout or ""
    payload["raw_head"] = text[:2000]
    lowered = text.lower()
    payload["mentions_sft_train"] = "sft_train.jsonl" in lowered
    payload["mentions_ready"] = any(marker.lower() in lowered for marker in READY_NAMES)
    return payload

@app.local_entrypoint()
def main() -> None:
    """Print the schedule and inspect volumes. Does not start a GPU job."""
    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    from alignment.budget import report

    print(report())
    print()
    print(
        "Preferred GPU: B300 at "
        f"${B300_USD_PER_HOUR:.2f}/h (${B300_USD_PER_SEC}/s); "
        f"fallback {FALLBACK_GPU} at ${A100_40_USD_PER_HOUR:.2f}/h "
        f"(${A100_40_USD_PER_SEC}/s). Prices from modal.com/pricing on 30 Nov 2026."
    )
    print("MODAL_GPU_EXECUTE is set:" , "yes" if _armed() else "no")
    print("No GPU function was called from this entrypoint.")

    names = _list_volumes_local()
    print("Modal volumes:", ", ".join(names) or "(none listed)")
    for name in names:
        if "alignment" not in name.lower() and "sft" not in name.lower():
            continue
        info = _volume_has_sft_files(name)
        print(
            f"  volume {name}: ls_ok={info.get('ok')} "
            f"mentions_sft_train={info.get('mentions_sft_train')} "
            f"mentions_ready={info.get('mentions_ready')}"
        )

    print("Running CPU inspect on mounted volumes...")
    inspection = inspect_sft_volume.remote()
    chosen = inspection.get("chosen") or {}
    if inspection.get("ready"):
        print(
            "SFT volume looks ready at",
            chosen.get("data_root"),
            "counts=",
            chosen.get("counts"),
        )
        print(
            "The GPU job is still not started. Set MODAL_GPU_EXECUTE=1 in the "
            "environment only after a final human check, then invoke train_sft "
            "from a follow-up run. This entrypoint will not export that flag."
        )
    else:
        print("SFT data is not perfectly prepared. GPU will stay off.")
        for item in inspection.get("reports") or []:
            if item.get("problems"):
                print("  ", item.get("vol_root"), ":", item.get("problems")[:4])

@app.local_entrypoint()
def run_sft_now(gpu: str = PREFERRED_GPU) -> None:
    """Authorized SFT launch: one GPU job, tensors in, probe + timing + epoch.

    Prefer B300. If that GPU cannot be scheduled, retry once on A100-40GB.
    This is the only entrypoint that calls the SFT GPU function. The small
    timing job and the full epoch share the same allocation.
    """
    import time

    wanted = gpu or PREFERRED_GPU
    fallback = FALLBACK_GPU
    print(
        f"Launching precomputed-tensor SFT (probe + small timing job + one epoch, one GPU). preferred={wanted} "
        f"(${B300_USD_PER_HOUR:.2f}/h / ${B300_USD_PER_SEC}/s), "
        f"fallback={fallback} (${A100_40_USD_PER_HOUR:.2f}/h / ${A100_40_USD_PER_SEC}/s). "
        "Prices rechecked on modal.com/pricing, 30 Nov 2026."
    )
    last_error = None
    for name in (wanted, fallback) if wanted != fallback else (wanted,):
        print(f"Requesting GPU {name}...")
        started = time.time()
        try:
            fn = train_sft.with_options(
                gpu=name,
                secrets=[
                    modal.Secret.from_name("alignment-data-prep"),
                    modal.Secret.from_dict(
                        {"MODAL_GPU_EXECUTE": "1", "MODAL_GPU_NAME": name}
                    ),
                ],
            )
            result = fn.remote(execute=True)
        except Exception as exc:
            last_error = exc
            elapsed = time.time() - started
            print(f"GPU {name} failed after {elapsed:.0f}s: {type(exc).__name__}: {exc}")
            if name == wanted and fallback != wanted and _is_gpu_schedule_error(exc):
                print(f"Falling back to {fallback} because {wanted} could not be scheduled.")
                continue
            print(
                f"Not falling back to {fallback}: this is not a scheduling failure. "
                "Fix the image or the trainer and relaunch one SFT job."
            )
            raise
        elapsed = time.time() - started
        print(f"GPU {name} finished in {elapsed:.1f}s")
        if isinstance(result, dict):
            keys = (
                "execute",
                "refused",
                "reason",
                "gpu",
                "batch_size",
                "grad_accum",
                "peak_memory_bytes",
                "tokens_per_sec",
                "wall_seconds",
                "dollars_list_price_gpu_only",
                "output_dir",
                "inspection_counts",
                "probe",
                "load_notes",
                "mean_loss",
                "tokens_seen",
                "packed",
                "optimizer",
                "timing_estimate",
                "tensor_root",
                "device_name",
                "source",
                "hf_upload",
                "hf_repo_id",
                "hf_private",
            )
            summary = {k: result.get(k) for k in keys if k in result}
            if "probe" in summary and isinstance(summary["probe"], dict):
                probe = dict(summary["probe"])
                probe.pop("attempts", None)
                summary["probe_compact"] = probe
            estimate = result.get("timing_estimate") or {}
            if estimate:
                print("TIMING ESTIMATE (measured earlier in this same GPU job):")
                for key in (
                    "device_name",
                    "batch_size",
                    "mean_step_seconds",
                    "tokens_per_sec",
                    "estimated_epoch_wall_seconds",
                    "estimated_dollars_list_price_gpu_only",
                    "peak_memory_bytes",
                ):
                    if key in estimate:
                        print(f"  {key}: {estimate[key]}")
            print(summary)
            if result.get("refused"):
                raise SystemExit(f"SFT refused: {result.get('reason')}")
        else:
            print(result)
        return
    raise SystemExit(f"SFT did not start: {last_error}")

@app.function(
    image=train_image,
    gpu=PREFERRED_GPU,
    timeout=2 * 60 * 60 + 15 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes=_TRAIN_MOUNTS,
    memory=131072,
    cpu=8,
)
def train_dpo_from_tensors(execute: bool = False) -> dict:
    """Max-capacity one-epoch DPO from precomputed tensors on the locked volume.

    Loads `/vol/locked/dpo_tensors`, initializes from `/output/sft`, probes max
    batch on the real GPU with a forward+backward+optimizer step plus headroom,
    prints a timing estimate, then continues immediately into the one-epoch
    train on the same B300 allocation. Does not open JPEGs or call the image
    processor. Does not fall back to A100.
    """
    _boot()
    from pathlib import Path

    from dpo.from_tensors import fit_from_tensors, inspect_tensor_bundle

    tensor_root = DPO_TENSOR_ROOT
    inspection = inspect_tensor_bundle(tensor_root)
    counts = inspection.get("counts") or {}
    if not inspection.get("ready"):
        return {
            "execute": False,
            "refused": True,
            "reason": "precomputed DPO tensor bundle is not ready at /vol/locked/dpo_tensors",
            "inspection": inspection,
        }
    if counts.get("dpo_pairs") != 1000:
        return {
            "execute": False,
            "refused": True,
            "reason": f"expected 1000 precomputed DPO pairs, got {counts}",
            "inspection": inspection,
        }
    init_dir = DPO_INIT
    if not (init_dir / "adapter_config.json").is_file():
        return {
            "execute": False,
            "refused": True,
            "reason": f"SFT adapter missing at {init_dir}",
            "inspection": inspection,
        }
    if not execute and not _armed():
        return {
            "execute": False,
            "refused": True,
            "reason": "not armed: pass execute=True or set MODAL_GPU_EXECUTE=1",
            "inspection": inspection,
        }

    output_dir = DPO_OUTPUT
    gpu_name = os.environ.get("MODAL_GPU_NAME", PREFERRED_GPU)
    hf_info: dict = {}
    print(
        f"DPO GPU job armed on {gpu_name}. Loading tensors from {tensor_root}. "
        f"Init from SFT adapter at {init_dir}. "
        "This function will probe max batch, time a short run, print the estimate, "
        "then continue the full one-epoch train on this same GPU. "
        "No JPEG / no image_processor. torch.compile is disabled. No A100 fallback.",
        flush=True,
    )

    def persist_hook(path: Path, meta: dict) -> None:
        print(
            f"Committing DPO checkpoint to alignment-gpu: step={meta.get('step')} "
            f"samples={meta.get('samples_seen')}/{meta.get('samples_total')}",
            flush=True,
        )
        gpu_volume.commit()
        if not meta.get("timing_complete"):
            print(
                "Volume committed; Hugging Face push deferred until after the timing estimate.",
                flush=True,
            )
            return
        from alignment.checkpoints import push_model

        try:
            message = (
                f"DPO step {meta.get('step')} "
                f"({meta.get('samples_seen')}/{meta.get('samples_total')})"
            )
            repo_id = push_model(path, "dpo", commit_message=message)
            snap = meta.get("snapshot_dir")
            if snap:
                snap_path = Path(snap)
                if snap_path.is_dir() and snap_path.resolve() != Path(path).resolve():
                    step = meta.get("step")
                    path_in_repo = f"snapshots/step-{int(step):06d}" if step is not None else "snapshots/latest"
                    push_model(
                        snap_path,
                        "dpo",
                        path_in_repo=path_in_repo,
                        commit_message=f"{message} snapshot",
                    )
            print(f"Updated public Hugging Face repo {repo_id} ({message})", flush=True)
            meta["hf_repo_id"] = repo_id
            meta["hf_private"] = False
            hf_info["repo_id"] = repo_id
            hf_info["private"] = False
        except Exception as exc:
            print(
                f"Hugging Face push failed after volume commit: {type(exc).__name__}: {exc}",
                flush=True,
            )

    def timing_hook(path: Path, meta: dict) -> None:
        print("Committing timing_estimate.json to alignment-gpu so it can be read mid-run.", flush=True)
        gpu_volume.commit()

    result = fit_from_tensors(
        tensor_root,
        output_dir,
        init_dir=init_dir,
        execute=True,
        persist_hook=persist_hook,
        gpu_name=gpu_name,
        compile_model=False,
        probe=True,
        timing_hook=timing_hook,
    )
    gpu_volume.commit()
    result["inspection_counts"] = counts
    result["tensor_root"] = str(tensor_root)
    result["gpu"] = gpu_name
    result["hf_upload"] = "public mid-run and epoch-end pushes after each volume commit"
    result["hf_repo_id"] = hf_info.get("repo_id")
    result["hf_private"] = hf_info.get("private")
    return result

@app.local_entrypoint()
def run_dpo_now(gpu: str = PREFERRED_GPU) -> None:
    """Authorized DPO launch: one B300 job, tensors in, probe + timing + epoch.

    B300 only. Does not fall back to A100. The small timing job and the full
    epoch share the same allocation. Does not start GRPO or SFT.
    """
    import time

    wanted = gpu or PREFERRED_GPU
    if wanted != PREFERRED_GPU:
        print(f"Overriding requested GPU {wanted} to {PREFERRED_GPU} (B300 only for DPO).")
        wanted = PREFERRED_GPU
    print(
        f"Launching precomputed-tensor DPO (probe + small timing job + one epoch, one B300). "
        f"gpu={wanted} (${B300_USD_PER_HOUR:.2f}/h / ${B300_USD_PER_SEC}/s). "
        "No A100 fallback. Prices rechecked on modal.com/pricing, 30 Nov 2026."
    )
    print(f"Requesting GPU {wanted}...")
    started = time.time()
    try:
        fn = train_dpo_from_tensors.with_options(
            gpu=wanted,
            secrets=[
                modal.Secret.from_name("alignment-data-prep"),
                modal.Secret.from_dict(
                    {"MODAL_GPU_EXECUTE": "1", "MODAL_GPU_NAME": wanted}
                ),
            ],
        )
        result = fn.remote(execute=True)
    except Exception as exc:
        elapsed = time.time() - started
        print(f"GPU {wanted} failed after {elapsed:.0f}s: {type(exc).__name__}: {exc}")
        print(
            "Not falling back to A100. Fix the image or the trainer and relaunch one DPO job."
        )
        raise
    elapsed = time.time() - started
    print(f"GPU {wanted} finished in {elapsed:.1f}s")
    if isinstance(result, dict):
        keys = (
            "execute",
            "refused",
            "reason",
            "gpu",
            "batch_size",
            "grad_accum",
            "peak_memory_bytes",
            "tokens_per_sec",
            "wall_seconds",
            "dollars_list_price_gpu_only",
            "output_dir",
            "inspection_counts",
            "probe",
            "load_notes",
            "mean_loss",
            "final_loss",
            "tokens_seen",
            "packed",
            "optimizer",
            "timing_estimate",
            "tensor_root",
            "device_name",
            "source",
            "hf_upload",
            "hf_repo_id",
            "hf_private",
            "steps",
        )
        summary = {k: result.get(k) for k in keys if k in result}
        if "probe" in summary and isinstance(summary["probe"], dict):
            probe = dict(summary["probe"])
            probe.pop("attempts", None)
            summary["probe_compact"] = probe
        estimate = result.get("timing_estimate") or {}
        if estimate:
            print("TIMING ESTIMATE (measured earlier in this same GPU job):")
            for key in (
                "device_name",
                "batch_size",
                "mean_step_seconds",
                "tokens_per_sec",
                "estimated_epoch_wall_seconds",
                "estimated_dollars_list_price_gpu_only",
                "peak_memory_bytes",
            ):
                if key in estimate:
                    print(f"  {key}: {estimate[key]}")
        print(summary)
        if result.get("refused"):
            raise SystemExit(f"DPO refused: {result.get('reason')}")
    else:
        print(result)

"""Locked GRPO fit wrapper. Modal and Colab import this, not a provider SDK.

``execute=False`` (the default) validates the bundle and returns a plan.
``execute=True`` is the paid path: a max-batch probe on the real GPU, then
training at that batch. ``grpo/train.py`` stays a stub so ``run_training()``
still raises ``TrainingRefused``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from alignment.grpo_loop import fit_grpo, plan_max_batch
from alignment.grpo_prep import (
    grpo_bundle_problems,
    grpo_data_ready,
    init_checkpoint_ready,
    load_grpo_files,
)

def _kind_rows(bundle: dict[str, list[dict]], kind: str) -> list[dict]:
    if kind == "harmless":
        return list(bundle.get("grpo_harmless") or [])
    if kind == "injection":
        return list(bundle.get("grpo_injection") or [])
    raise ValueError(f"unsupported GRPO kind: {kind}")

def fit(
    data_root: Path | str,
    output_dir: Path | str,
    *,
    init_dir: Path | str,
    kind: str = "injection",
    execute: bool = False,
    batch_size: int | None = None,
    search_batch: bool = True,
    tensor_root: Path | str | None = None,
    persist_hook=None,
    compile_model: bool = False,
) -> dict[str, Any]:
    """Load locked JSONL, run ``problems``, then plan or fit.

    A bad bundle raises even when ``execute`` is false, so a bad manifest
    cannot look runnable. The GPU loop is not entered unless data and the
    init checkpoint are ready.
    """
    root = Path(data_root)
    bundle = load_grpo_files(root)
    issues = grpo_bundle_problems(bundle, data_root=root)
    if issues:
        raise RuntimeError("GRPO bundle failed the lock check: " + "; ".join(issues[:8]))
    rows = _kind_rows(bundle, kind)
    if not rows:
        raise RuntimeError(f"GRPO {kind} list is empty under {root}")
    planned = fit_grpo(
        rows,
        output_dir,
        init_dir=init_dir,
        data_root=root,
        kind=kind,
        execute=False,
        batch_size=batch_size,
        search_batch=search_batch,
        tensor_root=tensor_root,
        compile_model=compile_model,
    )
    planned["data_ready"] = grpo_data_ready(bundle, data_root=root)
    planned["init_ready"] = init_checkpoint_ready(init_dir)
    planned["max_batch_plan"] = plan_max_batch()
    if not execute:
        return planned
    if not planned["data_ready"]:
        raise RuntimeError(
            "GRPO data is not perfectly prepared (need valid injection and "
            "harmless lists, images on the volume, and a clean lock check)"
        )
    if not planned["init_ready"]:
        raise RuntimeError(
            f"GRPO init checkpoint is missing at {init_dir}; wait for the DPO (or SFT) adapter"
        )
    return fit_grpo(
        rows,
        output_dir,
        init_dir=init_dir,
        data_root=root,
        kind=kind,
        execute=True,
        batch_size=batch_size,
        search_batch=search_batch,
        tensor_root=tensor_root,
        persist_hook=persist_hook,
        compile_model=compile_model,
    )

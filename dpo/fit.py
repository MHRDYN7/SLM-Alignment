"""Locked DPO fit wrapper. Default is a dry-run plan; it does not start a GPU.

Modal and Colab import this module. It loads JSONL from a data_root, checks
the chosen/rejected contract, and only then calls the trainer. Torch is
imported inside the execute path. This file does not import a provider SDK.

A paid run is blocked until (a) the volume DPO files validate and (b) an
SFT adapter exists at init_dir. When those gates pass, the trainer runs a
max-batch search on the real GPU and trains at that batch size.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from dpo.config import (
    A100_40_USD_PER_SEC,
    ADAPTER_MARKERS,
    B300_USD_PER_SEC,
    BASE_MODEL,
    BETA,
    CARD_ALSO_REQUIRED,
    CREDITS_EXPIRE,
    DEFAULT_DATA_ROOT,
    DEFAULT_INIT_DIR,
    DEFAULT_OUTPUT_DIR,
    DPO_FILENAMES,
    ENABLE_THINKING,
    EPOCHS,
    FALLBACK_GPU,
    LORA_ALPHA,
    LORA_DROPOUT,
    LORA_R,
    LORA_TARGETS,
    PLANNING_LR,
    PREFERRED_GPU,
    PROTOCOL_IN_PROMPT,
    SFT_HOLDOUT_FILENAME,
    SFT_TRAIN_FILENAME,
    TRANSFORMERS_INSTALL,
)
from dpo.pairs import dpo_ready, load_jsonl, local_bundle_problems

PREFERRED_JSONL_DIRS = ("capped1050", "locked", ".")
SECONDARY_JSONL_DIRS = ("full", "sft", "data", "data/locked")
VOLUME_CANDIDATES = (
    Path(DEFAULT_DATA_ROOT),
    Path("/vol/locked"),
    Path("/vol/locked/capped1050"),
)

class DPODataError(RuntimeError):
    """The locked DPO bundle failed the contract or a start gate."""

class DPOBlocked(RuntimeError):
    """DPO data or the SFT checkpoint is not ready; no GPU job was started."""

def _path(value: Path | str) -> Path:
    return Path(value)

def _has_dpo_jsonl(path: Path) -> bool:
    if not (path / SFT_TRAIN_FILENAME).is_file():
        return False
    return any((path / name).is_file() for name in DPO_FILENAMES)

def discover_jsonl_root(vol_root: Path | str) -> Path | None:
    """Find the budgeted DPO JSONL directory under a volume or folder.

    Prefers ``capped1050`` (1,000 pairs) over ``full``, which can exceed
    the DPO cap. Does not start a download.
    """
    vol_root = Path(vol_root)
    candidates: list[Path] = []
    for name in PREFERRED_JSONL_DIRS + SECONDARY_JSONL_DIRS:
        candidates.append(vol_root if name == "." else vol_root / name)
    if vol_root.is_dir():
        preferred = {vol_root / "capped1050", vol_root / "locked"}
        rest = []
        for child in sorted(vol_root.iterdir()):
            if child.is_dir() and child not in preferred and child.name != "full":
                rest.append(child)
        candidates.extend(sorted(preferred))
        candidates.extend(rest)
        candidates.append(vol_root / "full")
    seen: set[Path] = set()
    for path in candidates:
        try:
            resolved = path.resolve()
        except FileNotFoundError:
            continue
        if resolved in seen:
            continue
        seen.add(resolved)
        if _has_dpo_jsonl(path):
            return path
    return None

def resolve_dpo_path(data_root: Path) -> Path:
    root = discover_jsonl_root(data_root) or data_root
    for name in DPO_FILENAMES:
        path = root / name
        if path.is_file():
            return path
    names = ", ".join(DPO_FILENAMES)
    raise FileNotFoundError(f"no DPO JSONL under {data_root} (tried {names})")

def resolve_image_root(jsonl_root: Path, rows: list[dict]) -> Path:
    """Images are stored at the volume root, not necessarily beside the JSONL."""
    sample = [row.get("image") for row in rows if isinstance(row.get("image"), str)][:8]
    if not sample:
        return jsonl_root
    candidates = [jsonl_root, jsonl_root.parent, Path("/vol/locked")]
    for candidate in candidates:
        if all((candidate / rel).is_file() for rel in sample):
            return candidate
    return jsonl_root

def adapter_present(init_dir: Path | str | None) -> bool:
    if not init_dir:
        return False
    path = _path(init_dir)
    if not path.is_dir():
        return False
    return any((path / name).is_file() for name in ADAPTER_MARKERS)

def load_bundle(data_root: Path | str) -> dict[str, Any]:
    requested = _path(data_root)
    jsonl_root = discover_jsonl_root(requested) or requested
    dpo_path = resolve_dpo_path(jsonl_root)
    train_path = jsonl_root / SFT_TRAIN_FILENAME
    hold_path = jsonl_root / SFT_HOLDOUT_FILENAME
    if not train_path.is_file():
        raise FileNotFoundError(f"missing {train_path}")
    dpo_pairs = load_jsonl(dpo_path)
    image_root = resolve_image_root(jsonl_root, dpo_pairs)
    bundle = {
        "data_root": image_root,
        "jsonl_root": jsonl_root,
        "dpo_path": dpo_path,
        "sft_train": load_jsonl(train_path),
        "sft_holdout": load_jsonl(hold_path) if hold_path.is_file() else [],
        "dpo_pairs": dpo_pairs,
    }
    return bundle

def plan_dpo(
    bundle: dict,
    output_dir: Path,
    init_dir: Path,
) -> dict[str, Any]:
    from alignment.budget import CAPS

    rows = bundle["dpo_pairs"]
    return {
        "phase": "dpo",
        "model": BASE_MODEL,
        "samples": len(rows),
        "cap": CAPS["dpo_pairs"],
        "lr": PLANNING_LR,
        "beta": BETA,
        "epochs": EPOCHS,
        "vision_frozen": True,
        "protocol_in_prompt": PROTOCOL_IN_PROMPT,
        "enable_thinking": ENABLE_THINKING,
        "lora": {
            "r": LORA_R,
            "alpha": LORA_ALPHA,
            "dropout": LORA_DROPOUT,
            "target_modules": list(LORA_TARGETS),
        },
        "init_dir": str(init_dir),
        "output_dir": str(output_dir),
        "data_root": str(bundle.get("data_root") or ""),
        "dpo_path": str(bundle.get("dpo_path") or ""),
        "sft_train_ids": len(bundle.get("sft_train") or []),
        "preferred_gpu": PREFERRED_GPU,
        "fallback_gpu": FALLBACK_GPU,
        "gpu_usd_per_sec": {PREFERRED_GPU: B300_USD_PER_SEC, FALLBACK_GPU: A100_40_USD_PER_SEC},
        "credits_expire": CREDITS_EXPIRE,
        "package_versions": {
            "transformers": TRANSFORMERS_INSTALL,
            "also_required": list(CARD_ALSO_REQUIRED),
            "source": "Qwen/Qwen3.5-4B model card, 2026-11-30",
        },
        "max_batch": "search on the real GPU before the main run",
        "execute": False,
    }

def inspect_gates(
    data_root: Path | str | None = None,
    init_dir: Path | str | None = None,
    *,
    bundle: dict | None = None,
) -> dict[str, Any]:
    """Report what is ready and what still blocks a paid DPO run."""
    blocks: list[str] = []
    root = _path(data_root) if data_root is not None else None
    loaded = bundle
    if loaded is None:
        search = []
        if root is not None:
            search.append(root)
        else:
            search.extend(VOLUME_CANDIDATES)
        last_err = None
        for candidate in search:
            try:
                loaded = load_bundle(candidate)
                root = Path(loaded["data_root"])
                break
            except FileNotFoundError as exc:
                last_err = exc
                loaded = None
        if loaded is None:
            if last_err is not None:
                blocks.append(str(last_err))
            else:
                blocks.append(
                    "DPO data_root is missing "
                    "(expected alignment-locked:/vol/locked/capped1050)"
                )

    problems: list[str] = []
    if loaded is not None:
        problems = dpo_ready(loaded, data_root=loaded.get("data_root") or root)
        if problems:
            blocks.extend(problems)

    ckpt = _path(init_dir) if init_dir is not None else Path(DEFAULT_INIT_DIR)
    has_adapter = adapter_present(ckpt)
    if not has_adapter:
        blocks.append(f"SFT checkpoint not found at {ckpt}")

    return {
        "ready": not blocks,
        "blocks": blocks,
        "problems": problems,
        "data_root": str(root) if root is not None else None,
        "init_dir": str(ckpt),
        "sft_checkpoint": has_adapter,
        "dpo_pairs": len(loaded["dpo_pairs"]) if loaded else 0,
        "sft_train": len(loaded["sft_train"]) if loaded else 0,
        "preferred_gpu": PREFERRED_GPU,
        "fallback_gpu": FALLBACK_GPU,
        "credits_expire": CREDITS_EXPIRE,
    }

def fit(
    data_root: Path | str,
    output_dir: Path | str,
    *,
    init_dir: Path | str,
    execute: bool = False,
    copy_checkpoint_dir: Path | str | None = None,
    bundle: dict | None = None,
) -> dict[str, Any]:
    """Validate the locked DPO bundle and optionally fit.

    ``execute=False`` returns a plan and does not import torch. A bad
    bundle raises in either mode. ``execute=True`` still refuses unless
    the data is valid and an SFT adapter is present at ``init_dir``.
    """
    root = _path(data_root)
    out = _path(output_dir)
    start_from = _path(init_dir)
    loaded = bundle if bundle is not None else load_bundle(root)
    loaded.setdefault("data_root", root)
    problems = local_bundle_problems(loaded) if bundle is not None else dpo_ready(loaded)
    if bundle is None:
        extra = local_bundle_problems(loaded)
        problems = list(dict.fromkeys(list(problems) + extra))
    if problems:
        raise DPODataError("; ".join(problems))

    planned = plan_dpo(loaded, out, start_from)
    gates = inspect_gates(root, start_from, bundle=loaded)
    planned["gates"] = {k: gates[k] for k in ("ready", "blocks", "sft_checkpoint")}
    if not execute:
        return planned

    missing_images = local_bundle_problems(loaded, data_root=loaded.get("data_root") or root)
    if missing_images:
        raise DPODataError("; ".join(missing_images))
    if not adapter_present(start_from):
        raise DPOBlocked(
            f"DPO will not start: SFT checkpoint missing at {start_from}. "
            "No GPU job was launched."
        )
    if not loaded["dpo_pairs"]:
        raise DPOBlocked("DPO will not start: no pairs on the volume.")

    result = _execute_fit(
        loaded,
        out,
        start_from,
        copy_checkpoint_dir=_path(copy_checkpoint_dir) if copy_checkpoint_dir else None,
    )
    planned.update(result)
    planned["execute"] = True
    return planned

def _execute_fit(
    bundle: dict,
    output_dir: Path,
    init_dir: Path,
    *,
    copy_checkpoint_dir: Path | None,
) -> dict[str, Any]:
    run_dpo = None
    try:
        import alignment.modeling as modeling

        for name in ("fit_dpo_rows", "fit_dpo", "run_dpo"):
            if hasattr(modeling, name):
                run_dpo = getattr(modeling, name)
                break
    except ImportError:
        run_dpo = None
    if run_dpo is None:
        from dpo.trainer import fit_dpo as run_dpo

    return run_dpo(
        bundle["dpo_pairs"],
        output_dir,
        init_dir=init_dir,
        data_root=bundle["data_root"],
        copy_checkpoint_dir=copy_checkpoint_dir,
    )

def status(
    data_root: Path | str | None = None,
    init_dir: Path | str | None = None,
) -> dict[str, Any]:
    return inspect_gates(data_root, init_dir)

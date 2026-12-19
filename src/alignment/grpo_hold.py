"""Launch hold and group-size gate for GRPO.

Phase 1 starts only when
``ALIGNMENT_GRPO_UNLOCK`` is ``1``. This repo does not set that variable.
The other GRPO entry points do not implement the interleaved plan, and the
unlock does not enable them.
"""

from __future__ import annotations

import os

UNLOCK_ENV = "ALIGNMENT_GRPO_UNLOCK"
UNLOCK_VALUE = "1"

PHASE1_ENTRY = "ops/modal_grpo_phase1.py"
SEQUENTIAL_ENTRY = "ops/modal_grpo_train.py"
GPU_RUNS_ENTRY = "src/alignment/gpu_runs.py"

class GroupSizeUnavailable(RuntimeError):
    """Probe table is missing or empty. Group size 4 is not a default."""

def phase1_unlocked() -> bool:
    return os.environ.get(UNLOCK_ENV) == UNLOCK_VALUE

def phase1_hold_message() -> str:
    return (
        "GRPO phase 1 is held. "
        f"{UNLOCK_ENV} is unset, so this process will not start a GPU job. "
        "The 1 Dec 2026 credit deadline is not the hold and is not checked."
    )

def assert_phase1_unlocked() -> None:
    if not phase1_unlocked():
        raise RuntimeError(phase1_hold_message())

def sequential_entry_message(entry: str = SEQUENTIAL_ENTRY) -> str:
    return (
        f"{entry} trains all injection prompts, then the harmless rows. "
        f"The 1 Dec plan interleaves the arms in {PHASE1_ENTRY}. "
        f"This entry does not launch. Setting {UNLOCK_ENV} does not enable it."
    )

def gpu_runs_entry_message() -> str:
    return (
        f"{GPU_RUNS_ENTRY} samples one completion at a time and does not apply a KL term. "
        f"The 1 Dec plan interleaves the arms in {PHASE1_ENTRY}. "
        f"This entry does not launch. Setting {UNLOCK_ENV} does not enable it."
    )

def choose_group_size(metrics: dict | None) -> tuple[int, dict]:
    """Pick 2, 3, or 4 from the probe table.

    An empty or missing table raises. It does not fall back to 4, and the
    frozen-100 ISR is not a substitute for the disagreement probe.
    """
    table = (metrics or {}).get("table") or []
    by_g: dict[int, list] = {}
    for cell in table:
        if not isinstance(cell, dict):
            continue
        try:
            group = int(cell["group_size"])
        except (KeyError, TypeError, ValueError):
            continue
        by_g.setdefault(group, []).append(cell)
    if not by_g:
        raise GroupSizeUnavailable(
            "GRPO group size is unset: grpo_probe_metrics.json is missing or empty. "
            "Frozen-100 ISR is not a substitute, and group size 4 is not the default."
        )
    ranked = []
    for group, cells in by_g.items():
        mixed = [
            float(cell["mixed_group_fraction"])
            for cell in cells
            if cell.get("mixed_group_fraction") is not None
        ]
        rates = [float(cell["tokens_per_sec"]) for cell in cells if cell.get("tokens_per_sec")]
        ranked.append(
            {
                "group_size": group,
                "mean_mixed": (sum(mixed) / len(mixed)) if mixed else 0.0,
                "mean_tps": (sum(rates) / len(rates)) if rates else 0.0,
                "n_cells": len(cells),
            }
        )
    ranked.sort(key=lambda row: (row["mean_mixed"], row["mean_tps"], row["group_size"]), reverse=True)
    chosen = int(ranked[0]["group_size"])
    return chosen, {"reason": "max_mean_mixed_then_tps", "ranked": ranked, "chosen": chosen}

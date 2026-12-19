"""DPO phase.

The demo path under data/processed/ still uses load_pairs and prepare.
The locked BeaverTails-V trainer is dpo.fit; dpo.train stays a plan stub.
"""

from __future__ import annotations

from pathlib import Path

from dpo.data import load_pairs, run_training

def prepare(root: Path | None = None):
    from dpo.job import prepare as _prepare

    return _prepare(root)

__all__ = ["load_pairs", "prepare", "run_training"]

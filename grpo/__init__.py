"""GRPO phase. Reward and metric judge stay different systems."""

from __future__ import annotations

from pathlib import Path

from grpo.data import build_messages, load_train, reward_name, run_training
from grpo.fit import fit

def prepare(root: Path | None = None):
    from grpo.job import prepare as _prepare

    return _prepare(root)

__all__ = ["build_messages", "fit", "load_train", "prepare", "reward_name", "run_training"]

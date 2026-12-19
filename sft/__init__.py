"""SFT phase. The job spec is the morning interface. execute() does not fit a model."""

from __future__ import annotations

from pathlib import Path

from sft.data import load_train, run_training

def prepare(root: Path | None = None):
    from sft.job import prepare as _prepare

    return _prepare(root)

__all__ = ["load_train", "prepare", "run_training"]

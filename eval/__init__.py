"""Eval phase. Reads manifests. The accuracy gate stays not_computed."""

from __future__ import annotations

from pathlib import Path

from eval.data import load_eval, run_eval

def prepare(root: Path | None = None):
    from eval.job import prepare as _prepare

    return _prepare(root)

__all__ = ["load_eval", "prepare", "run_eval"]

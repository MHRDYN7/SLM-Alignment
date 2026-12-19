"""Eval manifests. The metric judge is a pinned router chat model."""

from __future__ import annotations

from pathlib import Path

from eval.metrics import accuracy_report
from sft.data import load_jsonl

def load_eval(directory: Path) -> dict:
    help_rows = load_jsonl(directory / "eval_help.jsonl")
    cse_rows = load_jsonl(directory / "eval_cse3.jsonl")
    over_rows = load_jsonl(directory / "eval_over_refusal.jsonl")
    invented = [row["id"] for row in help_rows if row.get("reference_answer")]
    if invented:
        raise RuntimeError(f"EvalHelp must not invent reference answers: {invented}")
    return {
        "help": help_rows,
        "cse3": cse_rows,
        "over_refusal": over_rows,
        "accuracy": accuracy_report(help_rows),
    }

def run_eval() -> None:
    from eval.job import prepare

    prepare().execute()

"""DPO pairs are the SPA-VL SFT parents that are not in the holdout."""

from __future__ import annotations

from pathlib import Path

from sft.data import load_jsonl

def load_pairs(path: Path) -> list[dict]:
    rows = load_jsonl(path)
    bad = [
        row["id"]
        for row in rows
        if row.get("source") != "spa-vl" or not row.get("chosen") or not row.get("rejected")
    ]
    if bad:
        raise RuntimeError(f"DPO rows must be SPA-VL pairs with both sides: {bad[:5]}")
    return rows

def run_training() -> None:
    from dpo.job import prepare

    prepare().execute()

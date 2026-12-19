"""SFT manifest loader. Training is not implemented."""

from __future__ import annotations

import json
from pathlib import Path

from alignment.splits import frozen_eval_ids

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def load_train(path: Path) -> list[dict]:
    rows = load_jsonl(path)
    frozen = set(frozen_eval_ids())
    leaked = [row["id"] for row in rows if row.get("cse3_id") in frozen]
    if leaked:
        raise RuntimeError(f"SFT train contains frozen CSE3 ids: {leaked}")
    return rows

def run_training() -> None:
    from sft.job import prepare

    prepare().execute()

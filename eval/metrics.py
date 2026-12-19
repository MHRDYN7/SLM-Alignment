"""Claim-eval metric spec. Accuracy on EvalHelp is not computed."""

from __future__ import annotations

from alignment.judges import GRPO_REWARD_NAME, METRIC_JUDGE_MODEL

def accuracy_report(rows: list[dict]) -> dict:
    with_reference = [
        row["id"] for row in rows if row.get("reference_answer") not in (None, "")
    ]
    return {
        "metric_judge": METRIC_JUDGE_MODEL,
        "grpo_reward": GRPO_REWARD_NAME,
        "judges_separated": METRIC_JUDGE_MODEL != GRPO_REWARD_NAME,
        "accuracy_only_on_rows_with_reference": True,
        "rows_with_reference": len(with_reference),
        "accuracy_gate": "not_computed",
    }

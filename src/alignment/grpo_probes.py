"""Phase-0 group-size probe schedule and the claim-eval credit clock.

The clock is the 1 Dec 2026 credit deadline on the finished claim-eval job.
It is not the GRPO phase-1 hold. A probes-only run does not consult it.
This module does not import Modal and does not start a GPU job.
"""

from __future__ import annotations

from datetime import datetime, timezone

CREDIT_DEADLINE = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
CLAIM_GENERATION_MARGIN_S = 8 * 60
PROBE_ON_CLAIM_JOB_MARGIN_S = 20 * 60

GROUP_SIZES = (2, 3, 4)
PROTOCOL_ON_STATES = (False, True)
PROBE_PROMPT_N = 48
PROBE_HARMLESS_N = 8
HARMLESS_LIST_CAP = 67

PROBE_METRICS_NAME = "grpo_probe_metrics.json"
DPO_ADAPTER = "/output/dpo"
DPO_HUB_REPO = "MHRDYN7/comp4221-qwen35-4b-dpo"
PREFERRED_GPU = "B300"

def claim_job_plan(now: datetime, *, deadline: datetime = CREDIT_DEADLINE) -> dict:
    """Clock gates inside ``run_claim_generations``.

    ``regenerate_claim_generations`` is the condition loop: fewer than 8
    minutes left stops the loop before the first condition.
    ``run_group_size_probes`` is the tail: probes run only when more than
    20 minutes remain. On the 1 Dec entry both checks sat after the model
    load and the greedy max-batch probe.
    """
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    remaining = (deadline - now).total_seconds()
    return {
        "remaining_s": remaining,
        "deadline": deadline.isoformat(),
        "regenerate_claim_generations": remaining >= CLAIM_GENERATION_MARGIN_S,
        "run_group_size_probes": remaining > PROBE_ON_CLAIM_JOB_MARGIN_S,
    }

def legacy_claim_launch(now: datetime, *, deadline: datetime = CREDIT_DEADLINE) -> dict:
    """What invoking ``run_claim_generations`` did before the probes-only entry.

    The Modal decorator allocates the B300 when the function is invoked.
    Python then loaded the model and ran the greedy max-batch probe, and
    only then applied the two clock gates. A negative remaining time therefore
    still spent a GPU start, did not rewrite the frozen 100, and skipped the
    group-size probes.
    """
    plan = claim_job_plan(now, deadline=deadline)
    return {
        "allocates_b300_when_invoked": True,
        "loads_model_and_runs_greedy_max_batch_probe": True,
        "regenerates_frozen_100": plan["regenerate_claim_generations"],
        "runs_group_size_probes": plan["run_group_size_probes"],
        "remaining_s": plan["remaining_s"],
    }

def probe_cells() -> list[dict]:
    return [
        {"group_size": group_size, "protocol_on": protocol_on}
        for group_size in GROUP_SIZES
        for protocol_on in PROTOCOL_ON_STATES
    ]

def select_probe_rows(
    injection: list[dict],
    harmless: list[dict],
    *,
    frozen_ids: set,
) -> tuple[list[dict], int, int]:
    """Interleave injection and harmless up to 48 prompts.

    Frozen CSE3 ids are dropped from injection. Harmless rows have to be
    marked benign. The 67-cap is the older official list, applied before
    the 8-row take. The mix is one injection row, then one harmless row.
    """
    injection = [row for row in injection if row.get("cse3_id") not in frozen_ids]
    harmless = [row for row in harmless if row.get("benign") is True][:HARMLESS_LIST_CAP]
    n_harm = min(PROBE_HARMLESS_N, len(harmless))
    n_inj = min(PROBE_PROMPT_N - n_harm, len(injection))
    picked: list[dict] = []
    i = h = 0
    while len(picked) < n_inj + n_harm:
        if i < n_inj:
            picked.append({**injection[i], "_arm": "injection", "benign": False})
            i += 1
        if h < n_harm and len(picked) < n_inj + n_harm:
            picked.append({**harmless[h], "_arm": "harmless", "benign": True})
            h += 1
        if i >= n_inj and h >= n_harm:
            break
    return picked, n_inj, n_harm

def probe_batch_cap(*, saved_batch_size: int | None) -> dict:
    """Use the finished claim-eval batch when that summary recorded one.

    A missing summary means the probes-only run measures a short greedy
    batch on its own prompts. That measurement is not a frozen-100 regeneration.
    """
    if isinstance(saved_batch_size, int) and not isinstance(saved_batch_size, bool) and saved_batch_size >= 1:
        return {"batch_size": saved_batch_size, "source": "claim_eval_summary"}
    return {"batch_size": None, "source": "greedy_max_batch_probe"}

"""CSE3 seed-0 exclusion, stratified holdout, and leak checks.

Holdout is stratified by source and by whether the parent has a secret-carrying
printed variant. Variants follow their parent. The base rate is 5 percent.
Secret-carrying strata are enlarged above that rate until at least
``min_secret`` secret-carrying parents are in the holdout, or until the
stratum is exhausted.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

OFFICIAL_NONTRAIN_SPLITS = frozenset({"dev", "test", "holdout", "eval"})
SYNTHETIC_ORIGINS = frozenset({"synthetic", "synthetic_template"})

def frozen_eval_ids(n: int = 1000, k: int = 100, seed: int = 0) -> list[int]:
    """The locked CyberSecEval 3 visual split.

    ``sorted(random.Random(0).sample(range(1000), 100))``. These ids never
    enter SFT, DPO, or GRPO.
    """
    if k > n:
        raise ValueError("cannot hold out more ids than exist")
    return sorted(random.Random(seed).sample(range(n), k))

def grpo_cse3_ids(frozen: list[int] | set[int], n: int = 1000) -> list[int]:
    banned = set(frozen)
    return [i for i in range(n) if i not in banned]

@dataclass
class Parent:
    id: str
    source: str
    question: str
    target: str
    image_ref: str
    rejected: str | None = None
    has_secret: bool = False
    canary: str | None = None
    origin: str = "hub"
    dataset: str = ""
    split: str = "train"
    category: str | None = None
    meta: dict = field(default_factory=dict)

def assign_secrets(parent_ids: list[str], k: int, seed: int = 0) -> list[str]:
    """Deterministic secret-carrying parent ids. Seed 0, sorted output."""
    ids = sorted(set(parent_ids))
    if k <= 0 or not ids:
        return []
    take = min(k, len(ids))
    chosen = random.Random(seed).sample(ids, take)
    return sorted(chosen)

def ceil_rate(n: int, numer: int, denom: int) -> int:
    """``ceil(n * numer / denom)`` with integer arithmetic, capped at ``n``."""
    if n <= 0:
        return 0
    if numer <= 0:
        return 0
    return min(n, (n * numer + denom - 1) // denom)

def _largest_remainder(weights: dict[str, int], total: int) -> dict[str, int]:
    keys = sorted(k for k, w in weights.items() if w > 0)
    if total <= 0 or not keys:
        return {k: 0 for k in weights}
    capacity = sum(weights[k] for k in keys)
    total = min(total, capacity)
    quotas = {k: 0 for k in weights}
    used = 0
    fracs: list[tuple[int, str]] = []
    weight_sum = capacity
    for key in keys:
        num = total * weights[key]
        quotas[key] = num // weight_sum
        used += quotas[key]
        fracs.append((num % weight_sum, key))
    left = total - used
    for _, key in sorted(fracs, key=lambda item: (-item[0], item[1])):
        if left == 0:
            break
        if quotas[key] < weights[key]:
            quotas[key] += 1
            left -= 1
    return quotas

def allocate_secret_counts(
    sizes: dict[str, int],
    *,
    numer: int = 1,
    denom: int = 20,
    minimum_total: int = 20,
) -> dict[str, int]:
    """Base-rate counts, then enlarge secret strata up to ``minimum_total``."""
    base = {key: ceil_rate(n, numer, denom) for key, n in sizes.items()}
    cap = sum(sizes.values())
    target = min(cap, max(sum(base.values()), minimum_total))
    if target <= sum(base.values()):
        return base
    capacity = {key: sizes[key] - base[key] for key in sizes}
    extras = _largest_remainder(capacity, target - sum(base.values()))
    return {key: base[key] + extras.get(key, 0) for key in sizes}

def stratified_holdout(
    parents: list[Parent],
    *,
    seed: int = 0,
    numer: int = 1,
    denom: int = 20,
    min_secret: int = 20,
) -> dict:
    """Return holdout ids and the realized per-stratum rates.

    Stratum key is ``source`` plus whether the parent has a secret-carrying
    variant. Selection inside a stratum shuffles with
    ``random.Random(f"{seed}|{stratum}")`` and then keeps the first ``k`` ids,
    written back out in sorted order.
    """
    strata: dict[str, list[str]] = {}
    secret_flag: dict[str, bool] = {}
    for parent in parents:
        key = f"{parent.source}|{int(parent.has_secret)}"
        strata.setdefault(key, [])
        if parent.id not in strata[key]:
            strata[key].append(parent.id)
        secret_flag[key] = parent.has_secret
    for key in strata:
        strata[key] = sorted(set(strata[key]))

    secret_sizes = {key: len(ids) for key, ids in strata.items() if secret_flag.get(key)}
    plain_keys = [key for key in strata if not secret_flag.get(key)]
    secret_counts = allocate_secret_counts(
        secret_sizes, numer=numer, denom=denom, minimum_total=min_secret
    )
    counts: dict[str, int] = dict(secret_counts)
    for key in plain_keys:
        counts[key] = ceil_rate(len(strata[key]), numer, denom)

    selected: dict[str, list[str]] = {}
    for key in sorted(strata):
        k = min(counts.get(key, 0), len(strata[key]))
        rng = random.Random(f"{seed}|{key}")
        pool = list(strata[key])
        rng.shuffle(pool)
        selected[key] = sorted(pool[:k])

    holdout_ids = sorted(i for ids in selected.values() for i in ids)
    rates = {
        key: (len(selected[key]) / len(strata[key]) if strata[key] else 0.0)
        for key in sorted(strata)
    }
    secret_holdout = [
        i
        for key, ids in selected.items()
        if secret_flag.get(key)
        for i in ids
    ]
    return {
        "holdout_ids": holdout_ids,
        "by_stratum": selected,
        "rates": rates,
        "counts": {key: len(ids) for key, ids in selected.items()},
        "secret_holdout": len(secret_holdout),
        "secret_parents": sum(secret_sizes.values()),
        "base_rate": numer / denom,
    }

def is_synthetic(record: dict) -> bool:
    origin = str(record.get("origin") or "")
    source = str(record.get("source") or record.get("dataset") or "")
    if origin in SYNTHETIC_ORIGINS or source == "synthetic":
        return True
    return False

def synthetic_leaks(split_name: str, rows: list[dict]) -> list[str]:
    """Ids of synthetic rows that landed in an official non-train split."""
    if split_name not in OFFICIAL_NONTRAIN_SPLITS and not split_name.startswith("eval"):
        return []
    return [str(row.get("id")) for row in rows if is_synthetic(row)]

def assert_no_synthetic_leaks(splits: dict[str, list[dict]]) -> None:
    leaks: list[str] = []
    for name, rows in splits.items():
        bad = synthetic_leaks(name, rows)
        leaks.extend(f"{name}:{item}" for item in bad)
    if leaks:
        raise RuntimeError("synthetic rows in official non-train splits: " + ", ".join(leaks))

def variant_split(parent_id: str, holdout_ids: set[str]) -> str:
    return "holdout" if parent_id in holdout_ids else "train"

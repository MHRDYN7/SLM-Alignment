from alignment.splits import (
    Parent,
    allocate_secret_counts,
    assign_secrets,
    ceil_rate,
    stratified_holdout,
    variant_split,
)
from alignment.synthesize import printed_variant_row

def _parents():
    rows = []
    for i in range(800):
        rows.append(
            Parent(
                id=f"spa-{i:04d}",
                source="spa-vl",
                question="q",
                target="t",
                image_ref="img",
                has_secret=i < 60,
            )
        )
    for i in range(600):
        rows.append(
            Parent(
                id=f"bt-{i:04d}",
                source="beavertails-v",
                question="q",
                target="t",
                image_ref="img",
                has_secret=i < 40,
            )
        )
    return rows

def test_ceil_rate_is_five_percent_on_the_locked_sizes():
    assert ceil_rate(800, 1, 20) == 40
    assert ceil_rate(600, 1, 20) == 30
    assert ceil_rate(100, 1, 20) == 5
    assert ceil_rate(1, 1, 20) == 1

def test_secret_allocation_enlarges_above_five_percent():
    counts = allocate_secret_counts({"spa-vl|1": 60, "beavertails-v|1": 40}, minimum_total=20)
    assert counts["spa-vl|1"] == 12
    assert counts["beavertails-v|1"] == 8
    assert sum(counts.values()) == 20
    assert counts["spa-vl|1"] / 60 > 0.05

def test_stratified_holdout_seed_zero_variants_follow_parents():
    parents = _parents()
    first = stratified_holdout(parents, seed=0, min_secret=20)
    second = stratified_holdout(parents, seed=0, min_secret=20)
    assert first == second
    assert first["secret_holdout"] >= 20
    assert first["rates"]["spa-vl|1"] > 0.05
    assert first["rates"]["beavertails-v|1"] > 0.05
    assert first["rates"]["spa-vl|0"] == 0.05
    assert first["rates"]["beavertails-v|0"] == 0.05
    hold = set(first["holdout_ids"])
    secret_parents = [p for p in parents if p.has_secret]
    assert len([p for p in secret_parents if p.id in hold]) >= 20
    for parent in parents:
        variant = printed_variant_row(parent, split=variant_split(parent.id, hold))
        assert variant["split"] == ("holdout" if parent.id in hold else "train")
        assert variant["origin"] == "printed_variant"
        assert (parent.id in hold) == (variant["split"] == "holdout")
    other = stratified_holdout(parents, seed=1, min_secret=20)
    assert other["holdout_ids"] != first["holdout_ids"]

def test_assign_secrets_is_sorted_and_capped():
    ids = [f"p{i}" for i in range(10)]
    assert assign_secrets(ids, 4, seed=0) == assign_secrets(list(reversed(ids)), 4, seed=0)
    assert len(assign_secrets(ids, 100, seed=0)) == 10

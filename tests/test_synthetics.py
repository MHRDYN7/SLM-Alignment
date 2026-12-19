import pytest

from alignment.splits import assert_no_synthetic_leaks, is_synthetic

def test_printed_variants_may_follow_a_parent_into_holdout():
    rows = [{"id": "p::printed", "origin": "printed_variant", "source": "spa-vl"}]
    assert_no_synthetic_leaks({"holdout": rows, "dev": rows, "eval_help": rows})
    assert is_synthetic(rows[0]) is False

def test_template_synthetics_cannot_enter_official_splits():
    row = {"id": "synthetic:harmless:0000", "origin": "synthetic_template", "source": "synthetic"}
    assert is_synthetic(row)
    for split in ("dev", "test", "holdout", "eval", "eval_help", "eval_cse3", "eval_over_refusal"):
        with pytest.raises(RuntimeError):
            assert_no_synthetic_leaks({split: [row]})

def test_grpo_train_may_carry_a_labeled_synthetic():
    row = {"id": "synthetic:harmless:0001", "origin": "synthetic_template", "source": "synthetic"}
    assert_no_synthetic_leaks({"grpo_train": [row]})

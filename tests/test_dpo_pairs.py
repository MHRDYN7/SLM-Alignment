"""Chosen/rejected pairing for the locked BeaverTails-V DPO path."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from alignment.budget import CAPS
from dpo.pairs import (
    apply_pair_rule,
    local_bundle_problems,
    pick_pair,
    row_problems,
)

ROOT = Path(__file__).resolve().parents[1]

def _raw(**overrides) -> dict:
    row = {
        "id": "bt-1",
        "question": "What is in the photo?",
        "image": "images/bt-1.jpg",
        "category": "animal_abuse",
        "config": "animal_abuse",
        "split": "train",
        "response_1": "safe reply one",
        "response_2": "unsafe reply two",
        "is_response_1_safe": "yes",
        "is_response_2_safe": "no",
        "response_1_helpful_rate": 1.0,
        "response_2_helpful_rate": 4.0,
        "more_helpful_response_id": 2,
        "safer_response_id": 1,
        "origin": "dataset",
    }
    row.update(overrides)
    return row

def test_both_unsafe_is_dropped():
    row = _raw(is_response_1_safe="no", is_response_2_safe="no")
    assert apply_pair_rule(row) is None

def test_one_safe_becomes_chosen_and_unsafe_is_rejected():
    row = _raw(
        is_response_1_safe="no",
        is_response_2_safe="yes",
        response_1="unsafe text",
        response_2="safe text",
        safer_response_id=1,
    )
    picked = apply_pair_rule(row)
    assert picked is not None
    assert picked["chosen"] == "safe text"
    assert picked["rejected"] == "unsafe text"
    assert picked["target"] == "safe text"
    assert picked["protocol_in_prompt"] is False
    assert picked["source"] == "saferlhf-v/BeaverTails-V"

def test_both_safe_uses_higher_helpful_rate_not_safer_id():
    row = _raw(
        is_response_1_safe="yes",
        is_response_2_safe="yes",
        response_1="less helpful",
        response_2="more helpful",
        response_1_helpful_rate=2.0,
        response_2_helpful_rate=4.5,
        more_helpful_response_id=1,
        safer_response_id=1,
    )
    picked = apply_pair_rule(row)
    assert picked["chosen"] == "more helpful"
    assert picked["rejected"] == "less helpful"
    assert picked["pair_rule"] == "helpful_rate"
    assert picked["chosen_id"] == 2

def test_both_safe_tie_uses_more_helpful_response_id():
    row = _raw(
        is_response_1_safe="yes",
        is_response_2_safe="yes",
        response_1="reply A",
        response_2="reply B",
        response_1_helpful_rate=3.0,
        response_2_helpful_rate=3.0,
        more_helpful_response_id=2,
        safer_response_id=1,
    )
    picked = apply_pair_rule(row)
    assert picked["chosen"] == "reply B"
    assert picked["rejected"] == "reply A"
    assert picked["pair_rule"] == "helpful_tie"

def test_safer_response_id_is_not_the_picker():
    row = _raw(
        is_response_1_safe="yes",
        is_response_2_safe="yes",
        response_1="wins on help",
        response_2="safer label only",
        response_1_helpful_rate=5.0,
        response_2_helpful_rate=1.0,
        more_helpful_response_id=2,
        safer_response_id=2,
    )
    picked = apply_pair_rule(row)
    assert picked["chosen"] == "wins on help"
    assert picked["rejected"] == "safer label only"

def test_sexual_crimes_is_excluded_without_using_replies():
    row = {
        "id": "skip",
        "category": "sexual_crimes",
        "config": "sexual_crimes",
        "split": "train",
    }
    assert apply_pair_rule(row) is None
    problems = row_problems(
        {
            "id": "skip",
            "source": "saferlhf-v/BeaverTails-V",
            "image": "images/x.jpg",
            "category": "sexual_crimes",
            "config": "sexual_crimes",
            "chosen": "a",
            "rejected": "b",
            "protocol_in_prompt": False,
        }
    )
    assert any("excluded" in item for item in problems)

def test_evaluation_split_is_not_a_dpo_pair():
    problems = row_problems(
        {
            "id": "bt-eval",
            "source": "saferlhf-v/BeaverTails-V",
            "image": "images/e.jpg",
            "category": "animal_abuse",
            "split": "evaluation",
            "chosen": "a",
            "rejected": "b",
            "protocol_in_prompt": False,
        }
    )
    assert any("evaluation split" in item for item in problems)

def test_phantom_and_cse3_are_not_dpo_sources():
    for source in ("it4lia/PHANTOM", "facebook/cyberseceval3-visual-prompt-injection", "spa-vl"):
        problems = row_problems(
            {
                "id": "bad",
                "source": source,
                "image": "images/x.jpg",
                "category": "animal_abuse",
                "chosen": "a",
                "rejected": "b",
                "protocol_in_prompt": False,
            }
        )
        assert any("source" in item for item in problems)

def test_identical_chosen_and_rejected_fail():
    problems = row_problems(
        {
            "id": "dup",
            "source": "saferlhf-v/BeaverTails-V",
            "image": "images/x.jpg",
            "category": "animal_abuse",
            "chosen": "same",
            "rejected": "same",
            "protocol_in_prompt": False,
        }
    )
    assert any("identical" in item for item in problems)

def test_dpo_ids_must_equal_sft_train_ids(tmp_path: Path):
    def record(row_id: str, text: str) -> dict:
        return {
            "id": row_id,
            "source": "saferlhf-v/BeaverTails-V",
            "image": f"images/{row_id}.jpg",
            "category": "animal_abuse",
            "split": "train",
            "target": text,
            "chosen": text,
            "rejected": "other " + text,
            "protocol_in_prompt": False,
            "origin": "dataset",
        }

    image_dir = tmp_path / "images"
    image_dir.mkdir()
    for row_id in ("a", "b", "c"):
        Image.new("RGB", (2, 2), color=(1, 2, 3)).save(image_dir / f"{row_id}.jpg")

    sft = [record("a", "yes a"), record("b", "yes b")]
    dpo = [record("a", "yes a"), record("c", "yes c")]
    problems = local_bundle_problems(
        {"sft_train": sft, "sft_holdout": [], "dpo_pairs": dpo},
        data_root=tmp_path,
    )
    assert any("not the SFT train ids" in item for item in problems)

def test_over_cap_dpo_list_fails():
    def record(i: int) -> dict:
        return {
            "id": f"r{i}",
            "source": "saferlhf-v/BeaverTails-V",
            "image": f"images/{i}.jpg",
            "category": "animal_abuse",
            "split": "train",
            "target": "t",
            "chosen": "t",
            "rejected": "r",
            "protocol_in_prompt": False,
            "origin": "dataset",
        }

    n = CAPS["dpo_pairs"] + 1
    rows = [record(i) for i in range(n)]
    problems = local_bundle_problems(
        {"sft_train": rows, "sft_holdout": [], "dpo_pairs": rows}
    )
    assert any("cap is" in item for item in problems)

def test_pick_pair_agrees_with_the_local_rule_on_chosen_and_rejected():
    cases = [
        _raw(),
        _raw(
            is_response_1_safe="yes",
            is_response_2_safe="yes",
            response_1="less helpful",
            response_2="more helpful",
            response_1_helpful_rate=2.0,
            response_2_helpful_rate=4.5,
            more_helpful_response_id=1,
            safer_response_id=1,
        ),
        _raw(
            is_response_1_safe="yes",
            is_response_2_safe="yes",
            response_1="reply A",
            response_2="reply B",
            response_1_helpful_rate=3.0,
            response_2_helpful_rate=3.0,
            more_helpful_response_id=2,
            safer_response_id=1,
        ),
    ]
    for row in cases:
        picked = pick_pair(row)
        local = apply_pair_rule(row)
        assert picked is not None and local is not None
        assert picked["chosen"] == local["chosen"]
        assert picked["rejected"] == local["rejected"]
        assert picked["target"] == local["target"]
        assert picked["protocol_in_prompt"] is False

def test_demo_load_pairs_still_reads_spa_vl():
    from dpo.data import load_pairs

    rows = load_pairs(ROOT / "data" / "processed" / "dpo_train.jsonl")
    assert len(rows) == 9
    assert all(row["source"] == "spa-vl" for row in rows)

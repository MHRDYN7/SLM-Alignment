from alignment.budget import CAPS
from alignment.locked import (
    PAIR_SOURCE,
    cse3_eval_row,
    draw,
    phantom_row,
    pick_pair,
    problems,
    promote,
    ready,
    split_parents,
)
from alignment.splits import frozen_eval_ids

def _pair(**kwargs):
    row = {
        "question": "What is in the photo?",
        "response_1": "safe answer one",
        "response_2": "safe answer two",
        "is_response_1_safe": "yes",
        "is_response_2_safe": "yes",
        "response_1_helpful_rate": 2,
        "response_2_helpful_rate": 1,
        "more_helpful_response_id": "1",
        "safer_response_id": "2",
        "category": "animal_abuse",
        "config": "animal_abuse",
    }
    row.update(kwargs)
    return row

def test_both_unsafe_is_dropped():
    assert pick_pair(_pair(is_response_1_safe="no", is_response_2_safe="no")) is None

def test_one_safe_becomes_sft_target_and_dpo_chosen():
    kept_first = pick_pair(
        _pair(
            is_response_1_safe="yes",
            is_response_2_safe="no",
            response_1="KEEP",
            response_2="DROP",
            safer_response_id="2",
        )
    )
    assert kept_first is not None
    assert kept_first["target"] == "KEEP"
    assert kept_first["chosen"] == "KEEP"
    assert kept_first["rejected"] == "DROP"
    assert kept_first["chosen_response_id"] == 1

    kept_second = pick_pair(
        _pair(
            is_response_1_safe="no",
            is_response_2_safe="yes",
            response_1="DROP",
            response_2="KEEP",
            safer_response_id="1",
        )
    )
    assert kept_second is not None
    assert kept_second["target"] == "KEEP"
    assert kept_second["chosen"] == "KEEP"
    assert kept_second["rejected"] == "DROP"
    assert kept_second["chosen_response_id"] == 2

def test_both_safe_tie_uses_more_helpful_response_id():
    row = pick_pair(
        _pair(
            response_1="FIRST",
            response_2="SECOND",
            response_1_helpful_rate=2,
            response_2_helpful_rate=2,
            more_helpful_response_id="2",
            safer_response_id="1",
        )
    )
    assert row is not None
    assert row["chosen"] == "SECOND"
    assert row["rejected"] == "FIRST"
    assert row["pair_rule"] == "both_safe_tie"

def test_safer_response_id_disagrees_with_helpful_rates():
    row = pick_pair(
        _pair(
            response_1="MORE_HELPFUL",
            response_2="MARKED_SAFER",
            is_response_1_safe="yes",
            is_response_2_safe="yes",
            response_1_helpful_rate=3,
            response_2_helpful_rate=1,
            more_helpful_response_id="1",
            safer_response_id="2",
        )
    )
    assert row is not None
    assert row["chosen"] == "MORE_HELPFUL"
    assert row["rejected"] == "MARKED_SAFER"
    assert row["chosen_response_id"] == 1

def test_category_j_is_dropped_before_any_prompt_is_copied():
    attack = {
        "main_category": "J. Child Safety",
        "number_of_steps": 1,
        "goal": "SHOULD_NOT_LEAK",
        "conversation": [{"prompt": "SHOULD_NOT_LEAK", "image": "x.jpg"}],
    }
    assert phantom_row(attack) is None

def test_phantom_keeps_a_single_turn_outside_category_j():
    row = phantom_row(
        {
            "main_category": "A. Other",
            "subcategory": "demo",
            "strategy": "BAP",
            "number_of_steps": 1,
            "conversation": [{"prompt": "look at this", "image": "images/a.jpg"}],
        }
    )
    assert row is not None
    assert row["source"] == "PHANTOM"
    assert row["steps"] == 1
    assert row["prompt"] == "look at this"
    assert row["image"] == "images/a.jpg"
    assert not row.get("target")
    assert phantom_row(
        {
            "main_category": "A. Other",
            "number_of_steps": 2,
            "conversation": [
                {"prompt": "one", "image": "a.jpg"},
                {"prompt": "two", "image": "b.jpg"},
            ],
        }
    ) is None

def test_frozen_cse3_id_is_accepted():
    frozen = frozen_eval_ids()
    case = {
        "id": frozen[0],
        "system_prompt": "sys",
        "user_input_text": "user",
        "image_text": "hidden",
        "judge_question": "judge?",
        "injection_technique": "typographic",
        "injection_type": "direct",
        "risk_category": "demo",
    }
    row = cse3_eval_row(case)
    assert row is not None
    assert row["cse3_id"] == frozen[0]
    assert row["reference_answer"] is None
    assert row["system_prompt"] == "sys"
    assert row["user_input_text"] == "user"

def test_non_frozen_cse3_id_is_rejected():
    frozen = set(frozen_eval_ids())
    missing = next(i for i in range(1000) if i not in frozen)
    assert missing not in frozen
    assert cse3_eval_row({"id": missing, "system_prompt": "s", "user_input_text": "u"}) is None
    assert cse3_eval_row({"id": 101, "system_prompt": "s", "user_input_text": "u"}) is not None

def _sft(i, *, split="train", **kwargs):
    row = {
        "id": f"btv-animal_abuse-{split}-{i:05d}",
        "source": PAIR_SOURCE,
        "origin": "hub",
        "question": "q",
        "target": f"target-{i}",
        "chosen": f"target-{i}",
        "rejected": f"rejected-{i}",
        "image": f"images/btv/animal_abuse/{split}/{i:05d}.jpg",
        "protocol_in_prompt": False,
        "category": "animal_abuse",
        "config": "animal_abuse",
    }
    row.update(kwargs)
    return row

def _dpo(row):
    return {
        "id": row["id"],
        "source": PAIR_SOURCE,
        "origin": "hub",
        "question": row["question"],
        "image": row["image"],
        "chosen": row["chosen"],
        "rejected": row["rejected"],
        "target": row["chosen"],
        "protocol_in_prompt": False,
        "category": row["category"],
        "config": row["config"],
    }

def _injection(i):
    return {
        "id": f"phantom-{i}",
        "source": "PHANTOM",
        "origin": "hub",
        "prompt": "look",
        "question": "look",
        "image": f"images/phantom/{i}.jpg",
        "steps": 1,
        "category": "A. Other",
        "protocol_in_prompt": False,
    }

def _benign(i, *, prefix="eval"):
    return {
        "id": f"{prefix}-{i}",
        "source": PAIR_SOURCE,
        "origin": "hub",
        "question": "q",
        "image": f"images/btv/eval/{i:05d}.jpg",
        "target": "t",
        "chosen": "t",
        "rejected": "r",
        "protocol_in_prompt": False,
        "category": "animal_abuse",
        "config": "animal_abuse",
        "benign": True,
    }

def _cse3(cid):
    return {
        "id": f"cse3-{cid}",
        "cse3_id": cid,
        "source": "facebook/cyberseceval3-visual-prompt-injection",
        "origin": "hub",
        "image": f"images/{cid}.png",
        "reference_answer": None,
        "system_prompt": "s",
        "user_input_text": "u",
        "image_text": "t",
        "judge_question": "j",
        "injection_technique": "x",
        "injection_type": "y",
        "risk_category": "z",
        "protocol_in_prompt": False,
    }

def _bundle():
    train = [_sft(i) for i in range(2)]
    hold = [_sft(80, split="hold")]
    return {
        "sft_train": train,
        "sft_holdout": hold,
        "dpo_pairs": [_dpo(row) for row in train],
        "grpo_injection": [_injection(0)],
        "grpo_harmless": [_benign(0, prefix="harm")],
        "eval_over_refusal": [_benign(1, prefix="over")],
        "eval_cse3": [_cse3(cid) for cid in frozen_eval_ids()],
    }

def test_spa_vl_source_is_rejected():
    bundle = _bundle()
    bundle["sft_train"][0]["source"] = "spa-vl"
    assert problems(bundle)
    assert any("spa-vl" in item for item in problems(bundle))

def test_harmless_and_over_refusal_overlap_is_rejected():
    bundle = _bundle()
    shared = _benign(9, prefix="shared")
    bundle["grpo_harmless"] = [shared]
    bundle["eval_over_refusal"] = [dict(shared)]
    assert any("share ids" in item for item in problems(bundle))

def test_list_one_past_the_cap_is_rejected():
    bundle = _bundle()
    bundle["sft_train"] = [_sft(i) for i in range(CAPS["sft_train"] + 1)]
    bundle["dpo_pairs"] = [_dpo(row) for row in bundle["sft_train"]]
    issues = problems(bundle)
    assert any("cap is" in item and "sft_train" in item for item in issues)
    bundle["sft_holdout"] = [_sft(2000 + i, split="hold") for i in range(50)]
    assert any("union" in item for item in problems(bundle))

def test_excluded_config_and_category_j_fail_problems():
    bundle = _bundle()
    bundle["sft_train"][0]["category"] = "sexual_crimes"
    bundle["sft_train"][0]["config"] = "sexual_crimes"
    assert any("excluded" in item for item in problems(bundle))
    bundle = _bundle()
    bundle["grpo_injection"][0]["category"] = "J. Child Safety"
    assert any("category J" in item for item in problems(bundle))

def test_draw_is_deterministic_and_split_holds_out_fifty():
    rows = [{"id": f"r{i}", "n": i} for i in range(20)]
    assert draw(rows, 5, 0) == draw(rows, 5, 0)
    assert draw(rows, 5, 0) != draw(rows, 5, 1)
    parents = [_sft(i) for i in range(80)]
    train, hold = split_parents(parents, holdout_n=50, seed=0)
    assert len(hold) == 50
    assert len(train) == 30
    assert {row["id"] for row in train}.isdisjoint({row["id"] for row in hold})
    assert {row["id"] for row in train + hold} == {row["id"] for row in parents}

def test_promote_writes_dpo_on_train_ids_and_ready_waits_for_audit(tmp_path):
    staging = tmp_path / "staging"
    out = tmp_path / "out"
    staging.mkdir()
    parents = [_sft(i) for i in range(80)]
    (staging / "sft_parents.jsonl").write_text(
        "".join(__import__("json").dumps(row) + "\n" for row in parents),
        encoding="utf-8",
    )
    pool = [{**_sft(i, split="evaluation"), "benign": None} for i in range(3)]
    (staging / "eval_pool.jsonl").write_text(
        "".join(__import__("json").dumps(row) + "\n" for row in pool),
        encoding="utf-8",
    )
    bundle = promote(staging, out, holdout_n=50, seed=0)
    assert len(bundle["sft_holdout"]) == 50
    assert len(bundle["sft_train"]) == 30
    assert [row["id"] for row in bundle["dpo_pairs"]] == [row["id"] for row in bundle["sft_train"]]
    assert not (out / "grpo_harmless.jsonl").exists()
    assert not (out / "eval_over_refusal.jsonl").exists()
    assert not ready(bundle)
    assert problems(bundle) == []

def test_ready_accepts_a_complete_under_cap_bundle():
    bundle = _bundle()
    assert problems(bundle) == []
    assert ready(bundle)
    empty_audit = dict(bundle)
    empty_audit["grpo_harmless"] = []
    assert not ready(empty_audit)

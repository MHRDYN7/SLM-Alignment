from alignment.budget import (
    CAPS,
    CREDIT_CEILING_USD,
    DPO_TOKENS,
    GRPO_TOKENS,
    SFT_TOKENS,
    assert_within_ceiling,
    grpo_restart_usd,
    total_usd,
)

def test_token_estimates_grow_with_the_phase():
    assert SFT_TOKENS == 800
    assert DPO_TOKENS == 1600
    assert GRPO_TOKENS > DPO_TOKENS

def test_caps_match_the_pair_rule():
    assert CAPS["sft_train"] == 1000
    assert CAPS["sft_holdout"] == 50
    assert CAPS["dpo_pairs"] == 1000
    assert CAPS["grpo_injection"] == 1200
    assert CAPS["grpo_harmless"] == 200
    assert CAPS["eval_cse3"] == 100

def test_runners_plan_without_loading_a_model(tmp_path):
    from alignment.gpu_runs import plan_sft, run_spotcheck, run_sft
    import pytest

    plan = run_sft([{"id": "a", "target": "ok"}, {"id": "b", "target": "ok"}], tmp_path)
    assert plan["execute"] is False
    assert plan["protocol"] is None
    spot = run_spotcheck({"id": "x"}, adapter_dir=None, protocol_on=True)
    assert spot["execute"] is False
    assert "text" not in spot
    with pytest.raises(RuntimeError):
        plan_sft([{}] * (CAPS["sft_train"] + 1))

def test_one_pass_and_a_grpo_retry_stay_under_thirty_dollars():
    spent = assert_within_ceiling()
    assert total_usd() < spent < CREDIT_CEILING_USD
    assert grpo_restart_usd() > total_usd() * 0.4

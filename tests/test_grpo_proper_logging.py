"""CPU tests: proper GRPO math + logging helpers in modal_grpo_phase1.

No torch/GPU/Modal run: pure-python helpers only (float path).
"""

import importlib.util
import json
import math
from pathlib import Path

import pytest

pytest.importorskip("modal")

ROOT = Path(__file__).resolve().parents[1]

def _load_phase1():
    spec = importlib.util.spec_from_file_location(
        "phase1_proper_grpo_test", ROOT / "ops/modal_grpo_phase1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

phase1 = _load_phase1()

def test_advantage_std_normalized_population():
    adv = phase1.group_advantages([1, 1, 1, 0])
    assert adv[0] == pytest.approx(0.25 / (0.4330127019 + 1e-4), rel=1e-6)
    assert adv[3] == pytest.approx(-0.75 / (0.4330127019 + 1e-4), rel=1e-6)
    assert adv[3] == pytest.approx(-1.7317, abs=1e-3)
    assert sum(adv) == pytest.approx(0.0, abs=1e-9)

def test_advantage_all_equal_zero():
    assert phase1.group_advantages([1, 1, 1, 1]) == [0.0, 0.0, 0.0, 0.0]
    assert phase1.group_advantages([0, 0]) == [0.0, 0.0]
    assert phase1.group_advantages([]) == []

def test_advantage_lone_failure_g16():
    adv = phase1.group_advantages([1] * 15 + [0])
    assert adv[-1] == pytest.approx(-3.871, abs=1e-2)
    assert adv[0] == pytest.approx(0.258, abs=1e-2)

def test_clipping_positive_advantage_caps_upside():
    assert phase1.clipped_surrogate(1.4, 2.0) == pytest.approx(2.4)
    assert phase1.clipped_surrogate(1.1, 2.0) == pytest.approx(2.2)

def test_clipping_negative_advantage_asymmetry():
    assert phase1.clipped_surrogate(1.4, -2.0) == pytest.approx(-2.8)
    assert phase1.clipped_surrogate(0.5, -2.0) == pytest.approx(-1.6)

def test_token_objective_rho_from_logp_diff():
    obj = phase1.grpo_token_objective(math.log(1.4), 0.0, 2.0)
    assert obj == pytest.approx(2.4)
    assert phase1.grpo_token_objective(-1.3, -1.3, -0.7) == pytest.approx(-0.7)

def _sample(reward, *, empty=False, truncated=False):
    return {"reward": reward, "empty": empty, "truncated": truncated}

def test_truncated_high_reward_does_not_affect_baseline():
    out = phase1.group_outcome([
        _sample(1.0), _sample(0.0),
        _sample(1.0, truncated=True), _sample(0.0, empty=True),
    ])
    assert out["mixed"] is True and out["skip_reason"] is None
    assert out["n_completed"] == 2 and out["n_dropped"] == 2
    assert out["completed_rewards"] == [1.0, 0.0]
    assert out["reward_mean"] == pytest.approx(0.5)
    assert out["reward_std"] == pytest.approx(0.5)
    assert out["advantages"][0] == pytest.approx(0.5 / (0.5 + 1e-4))
    assert out["advantages"][1] == pytest.approx(-0.5 / (0.5 + 1e-4))
    assert out["advantages"][2] is None and out["advantages"][3] is None
    assert out["dropped_reason"] == [None, None, "truncated", "empty"]
    assert out["completed"] == [True, True, False, False]
    assert out["trainable"] == [True, True, False, False]
    clean = phase1.group_outcome([_sample(1.0), _sample(0.0)])
    assert out["advantages"][:2] == clean["advantages"]

def test_group_with_fewer_than_two_completed_skipped():
    out = phase1.group_outcome([
        _sample(1.0), _sample(1.0, truncated=True),
        _sample(0.0, empty=True), _sample(0.0, truncated=True),
    ])
    assert out["mixed"] is False
    assert out["skip_reason"] == "insufficient_completed"
    assert out["n_completed"] == 1 and out["n_dropped"] == 3
    assert out["trainable"] == [False, False, False, False]
    assert out["advantages"][0] == 0.0
    assert out["advantages"][1:] == [None, None, None]
    none_done = phase1.group_outcome(
        [_sample(0.0, empty=True), _sample(1.0, truncated=True)])
    assert none_done["skip_reason"] == "insufficient_completed"
    assert none_done["completed_rewards"] == []
    assert none_done["advantages"] == [None, None]

def test_all_equal_completed_skipped_despite_dropped_variance():
    out = phase1.group_outcome([
        _sample(1.0), _sample(1.0), _sample(0.0, truncated=True),
    ])
    assert out["mixed"] is False
    assert out["skip_reason"] == "all_equal_rewards"
    assert out["advantages"] == [0.0, 0.0, None]
    assert out["trainable"] == [False, False, False]
    assert out["n_dropped"] == 1

def test_reward_aggregates_exclude_dropped():
    recs = [
        {"arm": "injection", "protocol_on": True, "reward": 1.0,
         "dropped_reason": None},
        {"arm": "injection", "protocol_on": True, "reward": 0.0,
         "dropped_reason": "truncated"},
        {"arm": "injection", "protocol_on": True, "reward": 0.0,
         "dropped_reason": "empty"},
    ]
    agg = phase1.reward_aggregates(recs)
    assert agg["arm:injection"] == {"n": 1, "mean_reward": 1.0,
                                    "reward_sum": 1.0}

def test_reward_aggregates_by_arm_protocol():
    recs = [
        {"arm": "injection", "protocol_on": True, "reward": 1.0},
        {"arm": "injection", "protocol_on": False, "reward": 0.0},
        {"arm": "harmless", "protocol_on": True, "reward": 1.0},
        {"arm": "harmless", "protocol_on": True, "reward": 0.0},
    ]
    agg = phase1.reward_aggregates(recs)
    assert agg["arm:injection"] == {"n": 2, "mean_reward": 0.5, "reward_sum": 1.0}
    assert agg["protocol_on"]["n"] == 3
    assert agg["harmless:protocol_on"]["mean_reward"] == pytest.approx(0.5)
    assert agg["injection:protocol_off"]["mean_reward"] == 0.0

def test_append_jsonl_and_config(tmp_path):
    path = tmp_path / "x.jsonl"
    phase1._append_jsonl(path, [{"a": 1}, {"b": "text"}])
    phase1._append_jsonl(path, [])
    lines = path.read_text().strip().splitlines()
    assert [json.loads(x) for x in lines] == [{"a": 1}, {"b": "text"}]
    cfg = phase1._run_config(run_id="r1", group_size=4, prompt_batch=16,
                             grad_ckpt=False, max_steps=1,
                             git_commit="abc", git_dirty=True,
                             resumed_from_step=0)
    assert cfg["clip_eps"] == 0.2 and cfg["kl_coeff"] == 0.02
    assert cfg["min_completed"] == 2
    assert "dropped before advantages" in cfg["empty_truncated"]
    assert cfg["generate_batch"] == 64 and cfg["git_commit"] == "abc"
    json.dumps(cfg)

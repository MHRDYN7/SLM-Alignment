"""Group-size gate, launch hold, and the three GRPO entry points."""

from pathlib import Path

import pytest

from alignment.gpu_runs import run_grpo
from alignment.grpo_hold import (
    UNLOCK_ENV,
    GroupSizeUnavailable,
    assert_phase1_unlocked,
    choose_group_size,
    phase1_unlocked,
)
from alignment.grpo_loop import PLANNING_LR, TRANSFORMERS_SHA

ROOT = Path(__file__).resolve().parents[1]
SHA = "3924b12e5eb50c905ddbca311c829b31e8b2707b"

def test_empty_probe_table_does_not_default_to_group_size_4():
    for metrics in (None, {}, {"table": []}, {"table": [{"other": 1}]}):
        with pytest.raises(GroupSizeUnavailable):
            choose_group_size(metrics)

def test_group_size_follows_the_disagreement_rate():
    chosen, note = choose_group_size(
        {
            "table": [
                {"group_size": 2, "mixed_group_fraction": 0.1, "tokens_per_sec": 50},
                {"group_size": 4, "mixed_group_fraction": 0.5, "tokens_per_sec": 8},
                {"group_size": 3, "mixed_group_fraction": 0.5, "tokens_per_sec": 4},
            ]
        }
    )
    assert chosen == 4
    assert note["reason"] == "max_mean_mixed_then_tps"
    assert note["chosen"] == 4

def test_phase1_unlock_defaults_to_held(monkeypatch):
    monkeypatch.delenv(UNLOCK_ENV, raising=False)
    assert phase1_unlocked() is False
    with pytest.raises(RuntimeError, match="held"):
        assert_phase1_unlocked()
    monkeypatch.setenv(UNLOCK_ENV, "1")
    assert phase1_unlocked() is True

def test_gpu_runs_execute_refuses_the_one_sample_loop(tmp_path):
    with pytest.raises(RuntimeError, match="interleaves"):
        run_grpo(
            [{"id": "row-1"}],
            tmp_path / "out",
            init_dir=tmp_path / "dpo",
            kind="injection",
            execute=True,
        )

def test_entry_points_match_the_hold_and_keep_the_harmless_prefix():
    phase1 = (ROOT / "ops/modal_grpo_phase1.py").read_text(encoding="utf-8")
    train = (ROOT / "ops/modal_grpo_train.py").read_text(encoding="utf-8")
    gpu_runs = (ROOT / "src/alignment/gpu_runs.py").read_text(encoding="utf-8")
    claim = (ROOT / "ops/modal_claim_eval.py").read_text(encoding="utf-8")

    assert "CREDIT_DEADLINE" not in phase1
    assert "datetime(2026, 12, 1" not in phase1
    main = phase1.split("def main", 1)[1]
    assert UNLOCK_ENV in phase1
    assert main.index("GRPO_UNLOCK_ENV") < main.index(".remote(")
    assert "harmless[:n_harm]" in phase1
    assert "PHASE_HARMLESS_N = 40" in phase1
    assert "LR = 1e-4" in phase1
    step = phase1.split("def _one_step", 1)[1].split("\ndef ", 1)[0]
    assert "policy.train()" not in step
    assert "dropout_disabled" in step
    assert "grouped_grpo_loss" in step

    assert "CREDIT_DEADLINE" not in train
    assert "67-row" not in train
    assert ".remote(" not in train.split("def main", 1)[1]
    assert "sequential_entry_message" in train

    assert "def _fit_grpo" not in gpu_runs
    assert "def _sample" not in gpu_runs

    assert "CREDIT_DEADLINE" in claim
    assert "sampled_generate_kwargs" in claim
    assert SHA in phase1
    assert SHA in train
    assert SHA in claim

def test_transformers_install_lines_use_the_pinned_sha():
    assert TRANSFORMERS_SHA == SHA
    offenders = []
    for path in list(ROOT.rglob("*.py")) + list(ROOT.rglob("*.toml")):
        if any(part in {".venv", "docs", "notes"} for part in path.parts):
            continue
        text = path.read_text(encoding="utf-8")
        forbidden = "transformers.git@" + "main"
        if forbidden in text:
            offenders.append(str(path.relative_to(ROOT)))
    assert offenders == []
    assert PLANNING_LR == 1e-4

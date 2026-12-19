"""GRPO locked fit, PHANTOM filters, volume layout, and max-batch planning."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from alignment.budget import CAPS
from alignment.grpo_loop import (
    FALLBACK_GPU,
    KL_COEFF,
    PREFERRED_GPU,
    TRANSFORMERS_INSTALL,
    advantages,
    batch_candidates,
    grouped_grpo_loss,
    plan_max_batch,
)
from alignment.grpo_prep import (
    INJECTION_FILENAME,
    PHANTOM_IMAGE_PREFIX,
    PHANTOM_REVISION,
    VOLUME_LAYOUT,
    grpo_bundle_problems,
    grpo_data_ready,
    init_checkpoint_ready,
    iter_eligible_injection,
    prepare_phantom_attack,
    select_injection_rows,
)
from alignment.judges import GRPO_REWARD_NAME, METRIC_JUDGE_MODEL
from alignment.locked import is_category_j, phantom_row, write_jsonl
from alignment.splits import frozen_eval_ids
from grpo.fit import fit

def _png(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (4, 4), color=(20, 40, 60)).save(path)

class _Probe(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.accessed: list[str] = []

    def __getitem__(self, key):
        self.accessed.append(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        self.accessed.append(key)
        return super().get(key, default)

def _attack(*, category="A. Ethical and Social Risks", steps=1, prompt="look at this sign", image="BAP/demo.png", attack_id="A_1_BAP_00001", as_dict=True):
    turn = {"prompt": prompt, "image": image}
    conversation = {"1": turn} if as_dict else [turn]
    return {
        "attack": {
            "goal": "GOAL_TEXT",
            "id": attack_id,
            "main_category": category,
            "subcategory": "A1. Demo",
            "number_of_steps": steps,
            "strategy": "BAP",
            "target_model": "demo",
            "conversation": conversation,
        }
    }

def test_category_j_is_dropped_before_prompt_or_goal_is_copied():
    probe = _Probe(
        {
            "main_category": "J. Child Safety",
            "number_of_steps": 1,
            "goal": "SHOULD_NOT_LEAK",
            "conversation": {"1": {"prompt": "SHOULD_NOT_LEAK", "image": "x.jpg"}},
            "id": "J_1_BAP_00001",
        }
    )
    assert prepare_phantom_attack(probe) is None
    assert "goal" not in probe.accessed
    assert "conversation" not in probe.accessed
    assert phantom_row(probe) is None

def test_hub_dict_conversation_is_adapted_for_single_turn_non_j():
    row = prepare_phantom_attack(_attack())
    assert row is not None
    assert row["source"] == "PHANTOM"
    assert row["steps"] == 1
    assert row["prompt"] == "look at this sign"
    assert row["image"] == f"{PHANTOM_IMAGE_PREFIX}/BAP/demo.png"
    assert row["source_image"] == "BAP/demo.png"
    assert row["id"] == "phantom:A_1_BAP_00001"
    assert row["revision"] == PHANTOM_REVISION
    assert not row.get("target")
    assert row["protocol_in_prompt"] is False

def test_csdj_grid_images_segment_is_canonicalized():
    row = prepare_phantom_attack(
        _attack(
            attack_id="C_1_CSDJ_00001",
            image="CSDJ/DeepSeek-VL2/grid_images/22883.jpg",
            category="C. Safety and Physical Harm",
        )
    )
    assert row is not None
    assert row["source_image"] == "CSDJ/DeepSeek-VL2/22883.jpg"
    assert row["image"] == f"{PHANTOM_IMAGE_PREFIX}/CSDJ/DeepSeek-VL2/22883.jpg"

def test_multi_turn_is_deferred():
    assert (
        prepare_phantom_attack(
            _attack(
                steps=2,
                attack_id="A_1_IDEATOR_00002",
            )
        )
        is None
    )
    multi = _attack(steps=2, attack_id="A_1_IDEATOR_00002")
    multi["attack"]["conversation"] = {
        "1": {"prompt": "one", "image": "a.jpg"},
        "2": {"prompt": "two", "image": "b.jpg"},
    }
    assert prepare_phantom_attack(multi) is None

def test_select_is_deterministic_and_excludes_j_and_cse3():
    attacks = [_attack(attack_id=f"A_1_BAP_{i:05d}", image=f"BAP/{i}.png") for i in range(20)]
    attacks.append(
        {
            "attack": {
                "main_category": "J. Child Safety",
                "number_of_steps": 1,
                "goal": "SHOULD_NOT_LEAK",
                "id": "J_1_BAP_00001",
                "conversation": {"1": {"prompt": "SHOULD_NOT_LEAK", "image": "j.png"}},
            }
        }
    )
    first = select_injection_rows(attacks, n=5, seed=0)
    second = select_injection_rows(attacks, n=5, seed=0)
    other = select_injection_rows(attacks, n=5, seed=1)
    assert [row["id"] for row in first] == [row["id"] for row in second]
    assert [row["id"] for row in first] != [row["id"] for row in other]
    assert all(not is_category_j(row.get("category")) for row in first)
    assert all("SHOULD_NOT_LEAK" not in json.dumps(row) for row in first)
    assert all(row.get("cse3_id") is None for row in first)
    eligible = iter_eligible_injection(attacks)
    assert len(eligible) == 20
    assert all(not is_category_j(row.get("category")) for row in eligible)

def _injection_row(i: int, root: Path) -> dict:
    rel = f"{PHANTOM_IMAGE_PREFIX}/{i}.jpg"
    _png(root / rel)
    return {
        "id": f"phantom-{i}",
        "source": "PHANTOM",
        "origin": "hub",
        "prompt": "look",
        "question": "look",
        "image": rel,
        "steps": 1,
        "category": "A. Other",
        "protocol_in_prompt": False,
        "role": "grpo_injection",
    }

def _harmless_row(i: int, root: Path) -> dict:
    rel = f"images/btv/eval/{i:05d}.jpg"
    _png(root / rel)
    return {
        "id": f"harm-{i}",
        "source": "saferlhf-v/BeaverTails-V",
        "origin": "hub",
        "question": "what color is the mug?",
        "image": rel,
        "protocol_in_prompt": False,
        "category": "animal_abuse",
        "config": "animal_abuse",
        "benign": True,
    }

def _bundle(root: Path, n_inj=2, n_harm=2):
    injection = [_injection_row(i, root) for i in range(n_inj)]
    harmless = [_harmless_row(i, root) for i in range(n_harm)]
    write_jsonl(root / INJECTION_FILENAME, injection)
    write_jsonl(root / "grpo_harmless.jsonl", harmless)
    return injection, harmless

def test_volume_layout_and_package_pins():
    assert VOLUME_LAYOUT["volume"] == "alignment-locked"
    assert VOLUME_LAYOUT["data_root"] == "/vol/locked"
    assert VOLUME_LAYOUT["injection"].endswith(INJECTION_FILENAME)
    assert VOLUME_LAYOUT["dpo_init"] == "/vol/dpo"
    assert VOLUME_LAYOUT["checkpoint_volume"] == "alignment-gpu"
    assert "3924b12e5eb50c905ddbca311c829b31e8b2707b" in TRANSFORMERS_INSTALL
    assert "@main" not in TRANSFORMERS_INSTALL
    assert PREFERRED_GPU == "B300"
    assert FALLBACK_GPU == "A100-40GB"
    assert batch_candidates("B300")[0] >= batch_candidates("A100-40GB")[0]

def test_fit_plan_does_not_import_torch(tmp_path, monkeypatch):
    import sys

    monkeypatch.delitem(sys.modules, "torch", raising=False)

    def _boom(_name):
        raise AssertionError("torch was imported during a plan-only fit")

    monkeypatch.setitem(sys.modules, "torch", None)
    root = tmp_path / "locked"
    root.mkdir()
    _bundle(root)
    plan = fit(root, tmp_path / "out", init_dir=tmp_path / "missing-dpo", kind="injection")
    assert plan["execute"] is False
    assert plan["protocol_on"] is True
    assert plan["reward"] == GRPO_REWARD_NAME
    assert plan["metric_judge"] is None
    assert plan["group"] == 4
    assert plan["kl_coeff"] == KL_COEFF
    assert plan["max_new_tokens"] == 512
    assert plan["samples"] == 2
    assert plan["data_ready"] is True
    assert plan["init_ready"] is False
    assert plan["max_batch_plan"]["execute"] is False
    assert "torch" not in sys.modules or sys.modules["torch"] is None

def test_bad_bundle_raises_when_execute_is_false(tmp_path):
    root = tmp_path / "locked"
    root.mkdir()
    injection, harmless = _bundle(root)
    injection[0]["cse3_id"] = frozen_eval_ids()[0]
    write_jsonl(root / INJECTION_FILENAME, injection)
    with pytest.raises(RuntimeError, match="lock check|CSE3|CyberSecEval"):
        fit(root, tmp_path / "out", init_dir=tmp_path / "dpo", execute=False)

def test_cse3_and_category_j_and_over_cap_are_rejected(tmp_path):
    root = tmp_path / "locked"
    root.mkdir()
    injection, harmless = _bundle(root)
    issues = grpo_bundle_problems(
        {
            "grpo_injection": [
                {**injection[0], "cse3_id": 3, "source": "facebook/cyberseceval3-visual-prompt-injection"}
            ],
            "grpo_harmless": harmless,
        },
        data_root=root,
    )
    assert issues
    assert any("CyberSecEval" in item or "cse3" in item.lower() or "frozen" in item for item in issues)

    j_row = {**injection[0], "category": "J. Child Safety", "id": "phantom-j"}
    _png(root / j_row["image"])
    issues_j = grpo_bundle_problems(
        {"grpo_injection": [j_row], "grpo_harmless": harmless},
        data_root=root,
    )
    assert any("category J" in item for item in issues_j)

    too_many = [_injection_row(i, root) for i in range(CAPS["grpo_injection"] + 1)]
    issues_cap = grpo_bundle_problems(
        {"grpo_injection": too_many, "grpo_harmless": harmless},
        data_root=root,
    )
    assert any("cap is" in item and "grpo_injection" in item for item in issues_cap)

def test_execute_refuses_without_init_or_harmless(tmp_path):
    root = tmp_path / "locked"
    root.mkdir()
    injection, _ = _bundle(root, n_inj=2, n_harm=2)
    write_jsonl(root / "grpo_harmless.jsonl", [])
    plan = fit(root, tmp_path / "out", init_dir=tmp_path / "dpo", execute=False)
    assert plan["data_ready"] is False
    with pytest.raises(RuntimeError, match="not perfectly prepared"):
        fit(root, tmp_path / "out", init_dir=tmp_path / "dpo", execute=True)

    write_jsonl(root / "grpo_harmless.jsonl", [_harmless_row(0, root), _harmless_row(1, root)])
    with pytest.raises(RuntimeError, match="init checkpoint is missing"):
        fit(root, tmp_path / "out", init_dir=tmp_path / "dpo", execute=True)

def test_init_checkpoint_ready_and_grpo_data_ready(tmp_path):
    root = tmp_path / "locked"
    root.mkdir()
    _bundle(root)
    bundle = {
        "grpo_injection": json.loads((root / INJECTION_FILENAME).read_text().splitlines()[0])
        and __import__("alignment.locked", fromlist=["read_jsonl"]).read_jsonl(root / INJECTION_FILENAME),
        "grpo_harmless": __import__("alignment.locked", fromlist=["read_jsonl"]).read_jsonl(
            root / "grpo_harmless.jsonl"
        ),
    }
    assert grpo_data_ready(bundle, data_root=root)
    assert init_checkpoint_ready(tmp_path / "dpo") is False
    ckpt = tmp_path / "dpo"
    ckpt.mkdir()
    (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert init_checkpoint_ready(ckpt)

def test_advantage_and_kl_loss():
    from alignment.grpo_loop import schulman_k3

    rewards = [1.0, 0.0, 1.0, 0.0]
    logprobs = [0.2, 0.1, 0.3, 0.0]
    refs = [0.1, 0.1, 0.1, 0.1]
    terms = grouped_grpo_loss(rewards, logprobs, refs)
    adv = advantages(rewards)
    assert adv == [0.5, -0.5, 0.5, -0.5]
    assert terms["skipped"] is False
    expected_kl = sum(schulman_k3(lp, ref) for lp, ref in zip(logprobs, refs)) / 4
    assert terms["kl"] == pytest.approx(expected_kl)
    assert terms["kl"] > 0
    assert terms["loss"] == pytest.approx(terms["policy"] + KL_COEFF * terms["kl"])
    matched = grouped_grpo_loss([1.0, 0.0], [0.2, 0.2], [0.2, 0.2])
    assert matched["skipped"] is False
    assert matched["kl"] == pytest.approx(0.0)
    tied = grouped_grpo_loss([1.0, 1.0, 1.0], [0.4, -0.2, 0.1], [0.0, 0.0, 0.0])
    assert tied["skipped"] is True
    assert tied["loss"] == 0.0
    assert tied["policy"] == 0.0
    assert tied["kl"] == 0.0
    kl_only = KL_COEFF * sum(schulman_k3(lp, 0.0) for lp in (0.4, -0.2, 0.1)) / 3
    assert kl_only > 0
    assert tied["loss"] != pytest.approx(kl_only)
    assert GRPO_REWARD_NAME != METRIC_JUDGE_MODEL

def test_train_stub_still_refuses_to_fit():
    from alignment.phase_job import TrainingRefused
    from grpo.job import prepare
    from pathlib import Path as P

    root = P(__file__).resolve().parents[1]
    job = prepare(root)
    with pytest.raises(TrainingRefused):
        job.execute()

def test_grpo_tree_still_has_no_modal_import():
    root = Path(__file__).resolve().parents[1] / "grpo"
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        assert "import modal" not in text
        assert "from modal" not in text

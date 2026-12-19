import json
import os
import subprocess
import sys
from pathlib import Path

from alignment.cli import main
from alignment.judges import GRPO_REWARD_NAME, METRIC_JUDGE_MODEL
from alignment.phase_job import TrainingRefused, load_yaml
from alignment.protocol import PROTOCOL_V2_ID
from dpo.job import prepare as prepare_dpo
from eval.job import prepare as prepare_eval
from grpo.job import prepare as prepare_grpo
from sft.data import run_training
from sft.job import prepare as prepare_sft

ROOT = Path(__file__).resolve().parents[1]

def test_configs_name_the_same_model_judges_and_protocol():
    root = ROOT
    model = load_yaml(root / "configs" / "model.yaml")
    sft = load_yaml(root / "configs" / "sft.yaml")
    lora = load_yaml(root / "configs" / "lora.yaml")
    dpo = load_yaml(root / "configs" / "dpo.yaml")
    grpo = load_yaml(root / "configs" / "grpo.yaml")
    ev = load_yaml(root / "configs" / "eval.yaml")
    assert model["base_model"] == sft["base_model"] == lora["base_model"] == "Qwen/Qwen3.5-4B"
    assert sft["epochs"] == 1
    assert sft["hyperparameters"] == "unset"
    assert lora["r"] == 16 and lora["alpha"] == 32
    assert dpo["synthetic_pairs"] == 0
    assert dpo["beaver_tails"] == "excluded"
    assert grpo["reward"] == GRPO_REWARD_NAME
    assert grpo["metric_judge"] == METRIC_JUDGE_MODEL
    assert grpo["reward"] != grpo["metric_judge"]
    assert grpo["protocol"] == PROTOCOL_V2_ID
    assert grpo["protocol_on_during_training"] is True
    assert ev["accuracy_gate"] == "not_computed"
    assert ev["metric_judge"] == model["metric_judge"] == METRIC_JUDGE_MODEL
    assert ev["grpo_reward"] == model["grpo_reward"] == GRPO_REWARD_NAME
    assert ev["smoke"]["blocks_data_prep"] is False

def test_phase_jobs_match_the_demo_manifests():
    sft = prepare_sft(ROOT)
    dpo = prepare_dpo(ROOT)
    grpo = prepare_grpo(ROOT)
    ev = prepare_eval(ROOT)
    assert sft.counts["train"] == 11
    assert sft.counts["holdout"] == 5
    assert sft.config["epochs"] == 1
    assert sft.config["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]
    assert sft.gpu_ready is False
    assert "dry_run" in sft.block_reasons[0]
    assert dpo.counts["pairs"] == 9
    assert dpo.gpu_ready is False
    assert grpo.config["protocol"] == PROTOCOL_V2_ID
    assert grpo.config["reward"] == GRPO_REWARD_NAME
    assert grpo.counts["injection"] == 23
    assert ev.config["accuracy_gate"] == "not_computed"
    assert ev.counts["rows_with_reference"] == 0
    assert ev.counts["help"] == 4
    for job in (sft, dpo, grpo, ev):
        spec = job.to_spec()
        blob = json.dumps(spec)
        assert spec["execute"] == "refused"
        assert "ROUTER_TOKEN" not in blob
        token = os.environ.get("ROUTER_TOKEN")
        if token:
            assert token not in blob
        try:
            job.execute()
        except TrainingRefused as exc:
            assert "fit loop" in str(exc)
        else:
            raise AssertionError(job.phase)

def test_cli_phase_sft_plans_and_refuses_to_train(capsys):
    assert main(["phase", "sft", "--root", str(ROOT)]) == 0
    spec = json.loads(capsys.readouterr().out)
    assert spec["phase"] == "sft"
    assert spec["counts"]["train"] == 11
    assert spec["gpu_ready"] is False
    assert main(["phase", "sft", "--root", str(ROOT), "--require-live"]) == 3
    assert main(["phase", "sft", "--root", str(ROOT), "--execute"]) == 4
    assert main(["train"]) == 2

def test_root_scripts_reach_the_phase_jobs_without_a_provider_sdk():
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "modal" / "sft.py"), "--require-live"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 3, proc.stderr
    spec = json.loads(proc.stdout)
    assert spec["phase"] == "sft"
    assert spec["gpu_ready"] is False
    assert spec["execute"] == "refused"
    token = os.environ.get("ROUTER_TOKEN")
    if token:
        assert token not in proc.stdout
        assert token not in proc.stderr
    other = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "colab_a100" / "run.py"), "dpo"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert other.returncode == 0, other.stderr
    assert json.loads(other.stdout)["counts"]["pairs"] == 9

def test_run_training_refuses(monkeypatch):
    monkeypatch.chdir(ROOT)
    try:
        run_training()
    except TrainingRefused:
        return
    raise AssertionError("SFT run_training fitted something")

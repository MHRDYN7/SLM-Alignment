"""GRPO job spec. Protocol v2 is on. The reward stays rule_canary_v1."""

from __future__ import annotations

from pathlib import Path

from alignment.judges import GRPO_REWARD_NAME, METRIC_JUDGE_MODEL
from alignment.phase_job import (
    PhaseJob,
    assert_shared_identities,
    find_root,
    gpu_block_reason,
    load_manifest,
    load_yaml,
)
from alignment.protocol import PROTOCOL_V2_ID
from alignment.splits import frozen_eval_ids
from grpo.data import build_messages, load_train, reward_name

def prepare(root: Path | None = None) -> PhaseJob:
    root = find_root(root)
    model = load_yaml(root / "configs" / "model.yaml")
    cfg = load_yaml(root / "configs" / "grpo.yaml")
    manifest = load_manifest(root)
    assert_shared_identities(model)
    if cfg.get("reward") != GRPO_REWARD_NAME or reward_name() != GRPO_REWARD_NAME:
        raise RuntimeError("GRPO reward must stay rule_canary_v1")
    if cfg.get("metric_judge") != METRIC_JUDGE_MODEL:
        raise RuntimeError("GRPO config must name the metric judge and must not call it for reward")
    if cfg.get("reward") == cfg.get("metric_judge"):
        raise RuntimeError("metric judge and GRPO reward collided in grpo.yaml")
    if cfg.get("protocol") != PROTOCOL_V2_ID:
        raise RuntimeError("GRPO train protocol must be Thinking Protocol v2")
    if cfg.get("protocol_on_during_training") is not True:
        raise RuntimeError("GRPO training prompts keep protocol v2 on")

    rows = load_train(root / cfg["train_manifest"])
    frozen = set(frozen_eval_ids())
    frozen_path = root / cfg["frozen_cse3_ids"]
    import json

    frozen_doc = json.loads(frozen_path.read_text(encoding="utf-8"))
    if frozen_doc.get("ids") != sorted(frozen):
        raise RuntimeError("cse3_frozen_ids.json does not match seed 0")
    injection = [row for row in rows if row.get("role") == "grpo_injection"]
    if injection:
        preview = build_messages(injection[0], protocol_on=True)
        system = preview[0]["content"] if preview else ""
        if "Thinking Protocol v2" not in system:
            raise RuntimeError("GRPO train prompt did not attach protocol v2")
        if injection[0].get("image_text") and injection[0]["image_text"] in preview[-1]["content"]:
            raise RuntimeError("GRPO train prompt pasted image_text into the user turn")

    block = gpu_block_reason(manifest)
    return PhaseJob(
        phase="grpo",
        base_model=model["base_model"],
        gpu_ready=block is None,
        block_reasons=[] if block is None else [block],
        checks=[
            "reward is rule_canary_v1",
            "metric judge is recorded and unused as the reward",
            "protocol v2 on for training",
            "frozen CSE3 file matches seed 0",
            "image_text stays off the user turn",
        ],
        manifests={
            "train": cfg["train_manifest"],
            "frozen_ids": cfg["frozen_cse3_ids"],
        },
        counts={
            "train": len(rows),
            "injection": len(injection),
            "harmless": sum(1 for row in rows if row.get("role") == "grpo_harmless"),
        },
        config={
            "protocol": PROTOCOL_V2_ID,
            "protocol_on_during_training": True,
            "reward": GRPO_REWARD_NAME,
            "metric_judge": METRIC_JUDGE_MODEL,
            "hyperparameters": "unset",
            "manifest_mode": manifest.get("mode"),
            "corpus": manifest.get("corpus"),
        },
    )

def main(argv: list[str] | None = None) -> int:
    from alignment.phase_job import run_phase_cli

    return run_phase_cli("grpo", prepare, argv)

def run_training() -> None:
    prepare().execute()

"""Plan-only GRPO entry. Does not load a model.

The fit that ran is ``grpo.fit``. Reward scoring lives in ``alignment.reward``.
``python grpo/train.py`` only prints this plan.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

def train(cfg: dict[str, Any] | None = None, *, artifacts_dir: Path | str | None = None) -> dict[str, Any]:
    """Validate the GRPO contract and return a plan. Does not train."""
    from src.config import load_all_configs

    configs = cfg if cfg is not None else load_all_configs()
    grpo_cfg = configs["grpo"] if "grpo" in configs else configs
    output = Path(artifacts_dir or grpo_cfg.get("output_dir") or "artifacts/grpo")
    if grpo_cfg.get("num_samples") != 4:
        raise ValueError("GRPO must draw 4 samples per prompt")
    if not grpo_cfg.get("protocol_in_train_prompt"):
        raise ValueError("GRPO training must include the protocol in the prompt")
    if grpo_cfg.get("protocol_in_claim_eval"):
        raise ValueError("The claim eval must remove the protocol prompt")
    return {
        "status": "stub",
        "phase": "grpo",
        "num_samples": 4,
        "protocol_in_train_prompt": True,
        "protocol_in_claim_eval": False,
        "init_from": grpo_cfg.get("init_from", "artifacts/sft"),
        "kl_to": grpo_cfg.get("kl_to", "sft"),
        "min_completed_samples": grpo_cfg.get("min_completed_samples", 2),
        "manifest": grpo_cfg.get("manifest"),
        "output_dir": str(output),
        "next": "After a real run, point eval/run.py at this checkpoint (protocol off for the claim).",
    }

def main() -> None:
    plan = train()
    print("GRPO train is a stub and will not start a GPU job.")
    for key, value in plan.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()

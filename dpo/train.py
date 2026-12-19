"""Plan-only DPO entry. Does not load a model.

The fit that ran is ``dpo.fit``. ``python dpo/train.py`` only prints this plan.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

def train(cfg: dict[str, Any] | None = None, *, artifacts_dir: Path | str | None = None) -> dict[str, Any]:
    """Validate the DPO contract and return a plan. Does not train."""
    from src.config import load_all_configs

    configs = cfg if cfg is not None else load_all_configs()
    dpo_cfg = configs["dpo"] if "dpo" in configs else configs
    output = Path(artifacts_dir or dpo_cfg.get("output_dir") or "artifacts/dpo")
    if dpo_cfg.get("protocol_in_prompt"):
        raise ValueError("DPO must not include the protocol in the prompt")
    return {
        "status": "stub",
        "phase": "dpo",
        "protocol_in_prompt": False,
        "init_from": dpo_cfg.get("init_from", "artifacts/sft"),
        "pair_source": dpo_cfg.get("pair_source"),
        "manifest": dpo_cfg.get("manifest"),
        "output_dir": str(output),
        "next": "After a real run, point eval/run.py at this checkpoint.",
    }

def main() -> None:
    plan = train()
    print("DPO train is a stub and will not start a GPU job.")
    for key, value in plan.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()

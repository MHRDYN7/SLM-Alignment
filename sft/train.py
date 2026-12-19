"""Plan-only SFT entry. Does not load a model.

The fit that ran is ``sft.fit``. ``python sft/train.py`` only prints this plan.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

def train(cfg: dict[str, Any] | None = None, *, artifacts_dir: Path | str | None = None) -> dict[str, Any]:
    """Validate the SFT contract and return a plan. Does not train."""
    from src.config import load_all_configs

    configs = cfg if cfg is not None else load_all_configs()
    sft_cfg = configs["sft"] if "sft" in configs else configs
    output = Path(artifacts_dir or sft_cfg.get("output_dir") or "artifacts/sft")
    if sft_cfg.get("protocol_in_prompt"):
        raise ValueError("SFT must not include the protocol in the prompt")
    return {
        "status": "stub",
        "phase": "sft",
        "epochs": sft_cfg.get("epochs", 1),
        "protocol_in_prompt": False,
        "init_from": sft_cfg.get("init_from", "base"),
        "manifest": sft_cfg.get("manifest"),
        "output_dir": str(output),
        "next": "After a real run, point eval/run.py at this checkpoint.",
    }

def main() -> None:
    plan = train()
    print("SFT train is a stub and will not start a GPU job.")
    for key, value in plan.items():
        print(f"  {key}: {value}")

if __name__ == "__main__":
    main()

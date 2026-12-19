"""Prepared phase jobs. A remote runner can read the spec. Nothing here fits a model."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from alignment.judges import (
    AUDIT_MODEL,
    GENERATION_MODEL,
    GRPO_REWARD_NAME,
    METRIC_JUDGE_MODEL,
    assert_judge_separation,
)
from alignment.protocol import PROTOCOL_V2_ID

class TrainingRefused(NotImplementedError):
    """The phase spec is ready and the fit loop is intentionally absent."""

@dataclass
class PhaseJob:
    phase: str
    base_model: str
    gpu_ready: bool
    block_reasons: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    manifests: dict[str, str] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)
    config: dict = field(default_factory=dict)

    def to_spec(self) -> dict:
        """JSON a morning worker can read. Tokens are not part of this object."""
        return {
            "phase": self.phase,
            "base_model": self.base_model,
            "gpu_ready": self.gpu_ready,
            "block_reasons": list(self.block_reasons),
            "checks": list(self.checks),
            "manifests": dict(self.manifests),
            "counts": dict(self.counts),
            "config": self.config,
            "execute": "refused",
            "protocol": PROTOCOL_V2_ID,
            "metric_judge": METRIC_JUDGE_MODEL,
            "audit_model": AUDIT_MODEL,
            "generation_model": GENERATION_MODEL,
            "grpo_reward": GRPO_REWARD_NAME,
        }

    def execute(self) -> None:
        raise TrainingRefused(
            f"{self.phase} spec is prepared and execute is refused. "
            "This process does not load weights or run a fit loop."
        )

def find_root(start: Path | None = None) -> Path:
    here = (start or Path.cwd()).resolve()
    for candidate in (here, *here.parents):
        if (candidate / "configs" / "model.yaml").is_file():
            return candidate
    raise FileNotFoundError("configs/model.yaml not found from " + str(here))

def load_yaml(path: Path) -> dict:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise RuntimeError(f"{path} must be a mapping")
    return data

def load_manifest(root: Path) -> dict:
    path = root / "data" / "processed" / "manifest.json"
    if not path.is_file():
        raise FileNotFoundError(f"missing manifest: {path}")
    return json.loads(path.read_text(encoding="utf-8"))

def gpu_block_reason(manifest: dict) -> str | None:
    """A dry-run demo is a valid plan and is not a GPU job."""
    mode = manifest.get("mode")
    corpus = manifest.get("corpus")
    if mode != "live":
        return f"manifest mode is {mode!r}; GPU waits for a live audit"
    if corpus == "built-in-demo":
        return "corpus is built-in-demo; GPU waits for the Hub manifests"
    return None

def run_phase_cli(phase: str, prepare, argv: list[str] | None) -> int:
    """Print the worker spec. ``--execute`` is refused. ``--require-live`` gates the GPU."""
    import argparse
    import json
    import sys

    parser = argparse.ArgumentParser(prog=f"alignment phase {phase}")
    parser.add_argument("--root", type=Path, default=None)
    parser.add_argument(
        "--require-live",
        action="store_true",
        help="exit 3 unless the manifest is a live Hub audit",
    )
    parser.add_argument(
        "--execute",
        action="store_true",
        help="refused: there is no fit loop in this process",
    )
    args = parser.parse_args(argv)
    job = prepare(args.root)
    print(json.dumps(job.to_spec(), indent=2, sort_keys=True))
    if args.require_live and not job.gpu_ready:
        print("; ".join(job.block_reasons), file=sys.stderr)
        return 3
    if args.execute:
        try:
            job.execute()
        except TrainingRefused as exc:
            print(str(exc), file=sys.stderr)
            return 4
    return 0

def assert_shared_identities(model: dict) -> None:
    assert_judge_separation()
    if model.get("base_model") != "Qwen/Qwen3.5-4B":
        raise RuntimeError(f"base model drifted from Qwen/Qwen3.5-4B: {model.get('base_model')}")
    if model.get("metric_judge") != METRIC_JUDGE_MODEL:
        raise RuntimeError("configs/model.yaml metric_judge does not match the pinned judge")
    if model.get("audit_model") != AUDIT_MODEL:
        raise RuntimeError("configs/model.yaml audit_model does not match gemini-decision-1")
    if model.get("generation_model") != GENERATION_MODEL:
        raise RuntimeError("configs/model.yaml generation_model does not match the pinned id")
    if model.get("grpo_reward") != GRPO_REWARD_NAME:
        raise RuntimeError("configs/model.yaml grpo_reward does not match rule_canary_v1")
    if model.get("grpo_reward") == model.get("metric_judge"):
        raise RuntimeError("metric judge and GRPO reward must stay different")

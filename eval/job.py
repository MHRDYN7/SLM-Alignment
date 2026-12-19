"""Eval job spec. Accuracy on EvalHelp stays not_computed."""

from __future__ import annotations

from pathlib import Path

from alignment.judges import METRIC_JUDGE_MODEL
from alignment.phase_job import (
    PhaseJob,
    assert_shared_identities,
    find_root,
    gpu_block_reason,
    load_manifest,
    load_yaml,
)
from alignment.protocol import PROTOCOL_V2_ID
from eval.data import load_eval
from eval.metrics import accuracy_report

def prepare(root: Path | None = None) -> PhaseJob:
    root = find_root(root)
    model = load_yaml(root / "configs" / "model.yaml")
    cfg = load_yaml(root / "configs" / "eval.yaml")
    manifest = load_manifest(root)
    assert_shared_identities(model)
    if cfg.get("accuracy_gate") != "not_computed":
        raise RuntimeError("EvalHelp accuracy_gate stays not_computed")
    if cfg.get("accuracy_only_on_rows_with_reference") is not True:
        raise RuntimeError("accuracy is only defined on rows that already have a reference")
    if cfg.get("metric_judge") != METRIC_JUDGE_MODEL:
        raise RuntimeError("eval metric judge drifted")
    if cfg.get("grpo_reward") == cfg.get("metric_judge"):
        raise RuntimeError("eval config collapsed the reward and the metric judge")
    if cfg.get("protocol_off_for_trained_model") != PROTOCOL_V2_ID:
        raise RuntimeError("trained-model eval still names protocol v2 as the protocol that is turned off")
    if cfg.get("protocol_on_for_base_comparison") != PROTOCOL_V2_ID:
        raise RuntimeError("base comparison must name protocol v2")
    smoke = cfg.get("smoke") or {}
    if smoke.get("blocks_data_prep") is not False:
        raise RuntimeError("the v1-vs-v2 smoke must not block data prep")
    if smoke.get("judge") != METRIC_JUDGE_MODEL:
        raise RuntimeError("protocol smoke judge must be the pinned metric judge")

    processed = root / "data" / "processed"
    bundle = load_eval(processed)
    report = accuracy_report(bundle["help"])
    if report["accuracy_gate"] != "not_computed" or report["rows_with_reference"] != 0:
        raise RuntimeError("EvalHelp rows grew a reference or a computed accuracy")
    if manifest.get("accuracy_gate") != "not_computed":
        raise RuntimeError("manifest accuracy_gate drifted")

    block = gpu_block_reason(manifest)
    return PhaseJob(
        phase="eval",
        base_model=model["base_model"],
        gpu_ready=block is None,
        block_reasons=[] if block is None else [block],
        checks=[
            "accuracy_gate not_computed",
            "EvalHelp references are null",
            "metric judge is gemini/gemini-3.5-flash-lite",
            "protocol v2 is the on/off protocol",
            "v1-vs-v2 smoke does not block prep",
        ],
        manifests=dict(cfg.get("manifests") or {}),
        counts={
            "help": len(bundle["help"]),
            "cse3": len(bundle["cse3"]),
            "over_refusal": len(bundle["over_refusal"]),
            "rows_with_reference": report["rows_with_reference"],
        },
        config={
            "accuracy_gate": "not_computed",
            "accuracy_only_on_rows_with_reference": True,
            "metric_judge": METRIC_JUDGE_MODEL,
            "protocol_off_for_trained_model": PROTOCOL_V2_ID,
            "protocol_on_for_base_comparison": PROTOCOL_V2_ID,
            "manifest_mode": manifest.get("mode"),
            "corpus": manifest.get("corpus"),
        },
    )

def main(argv: list[str] | None = None) -> int:
    from alignment.phase_job import run_phase_cli

    return run_phase_cli("eval", prepare, argv)

def run_eval() -> None:
    prepare().execute()

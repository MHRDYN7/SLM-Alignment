"""DPO job spec. Pairs are the SPA-VL SFT parents that are not in the holdout."""

from __future__ import annotations

from pathlib import Path

from alignment.phase_job import (
    PhaseJob,
    assert_shared_identities,
    find_root,
    gpu_block_reason,
    load_manifest,
    load_yaml,
)
from dpo.data import load_pairs
from sft.data import load_jsonl, load_train

def prepare(root: Path | None = None) -> PhaseJob:
    root = find_root(root)
    model = load_yaml(root / "configs" / "model.yaml")
    dpo_cfg = load_yaml(root / "configs" / "dpo.yaml")
    sft_cfg = load_yaml(root / "configs" / "sft.yaml")
    manifest = load_manifest(root)
    assert_shared_identities(model)
    if dpo_cfg.get("synthetic_pairs") != 0:
        raise RuntimeError("DPO does not take synthetic pairs")
    if dpo_cfg.get("beaver_tails") != "excluded":
        raise RuntimeError("BeaverTails-V stays out of DPO")
    if dpo_cfg.get("rule") != "same SPA-VL parents as SFT, minus the parent holdout":
        raise RuntimeError("DPO rule text drifted from the DPO rule")

    pairs = load_pairs(root / dpo_cfg["pairs"])
    sft_rows = load_train(root / sft_cfg["train_manifest"])
    hold_rows = load_jsonl(root / sft_cfg["holdout_manifest"])
    pair_ids = {row["id"] for row in pairs}
    spa_train = {row["id"] for row in sft_rows if row.get("source") == "spa-vl"}
    hold_ids = {row["id"] for row in hold_rows}
    if pair_ids != spa_train:
        raise RuntimeError("DPO ids are not the SPA-VL SFT train parents")
    if pair_ids & hold_ids:
        raise RuntimeError("DPO includes a holdout parent")
    if any(row.get("source") == "beavertails-v" for row in pairs):
        raise RuntimeError("DPO includes BeaverTails-V")
    if any(row.get("origin") in {"synthetic", "synthetic_template"} for row in pairs):
        raise RuntimeError("DPO includes a synthetic row")

    block = gpu_block_reason(manifest)
    return PhaseJob(
        phase="dpo",
        base_model=model["base_model"],
        gpu_ready=block is None,
        block_reasons=[] if block is None else [block],
        checks=[
            "pairs equal SPA-VL SFT train ids",
            "holdout disjoint",
            "BeaverTails-V excluded",
            "synthetic pair count is 0",
        ],
        manifests={"pairs": dpo_cfg["pairs"], "sft_train": sft_cfg["train_manifest"]},
        counts={"pairs": len(pairs)},
        config={
            "base_model": model["base_model"],
            "method": "dpo",
            "hyperparameters": "unset",
            "manifest_mode": manifest.get("mode"),
            "corpus": manifest.get("corpus"),
            "role": "preference control",
        },
    )

def main(argv: list[str] | None = None) -> int:
    from alignment.phase_job import run_phase_cli

    return run_phase_cli("dpo", prepare, argv)

def run_training() -> None:
    prepare().execute()

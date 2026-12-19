"""SFT job spec. Loads configs and the train manifest. Does not fit a model."""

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
from sft.data import load_jsonl, load_train

BASE_MODEL = "Qwen/Qwen3.5-4B"

def prepare(root: Path | None = None) -> PhaseJob:
    root = find_root(root)
    model = load_yaml(root / "configs" / "model.yaml")
    sft_cfg = load_yaml(root / "configs" / "sft.yaml")
    lora = load_yaml(root / "configs" / "lora.yaml")
    manifest = load_manifest(root)
    assert_shared_identities(model)
    if sft_cfg.get("base_model") != BASE_MODEL or lora.get("base_model") != BASE_MODEL:
        raise RuntimeError("sft.yaml, lora.yaml, and model.yaml must name Qwen/Qwen3.5-4B")
    if sft_cfg.get("epochs") != 1:
        raise RuntimeError("SFT is one epoch")
    if sft_cfg.get("method") != "lora" or lora.get("method") != "lora":
        raise RuntimeError("SFT method is LoRA")
    if lora.get("status") != "proposal_not_tuned":
        raise RuntimeError("lora.yaml status must stay proposal_not_tuned until a sweep exists")
    if sft_cfg.get("hyperparameters") != "unset":
        raise RuntimeError("sft.yaml leaves hyperparameters unset; this interface does not invent a learning rate")
    modules = lora.get("target_modules") or []
    if list(modules) != ["q_proj", "k_proj", "v_proj", "o_proj"]:
        raise RuntimeError("LoRA target modules drifted from the proposal in lora.yaml")

    train_path = root / sft_cfg["train_manifest"]
    hold_path = root / sft_cfg["holdout_manifest"]
    train_rows = load_train(train_path)
    hold_rows = load_jsonl(hold_path)
    train_ids = {row["id"] for row in train_rows}
    hold_ids = {row["id"] for row in hold_rows}
    if train_ids & hold_ids:
        raise RuntimeError("SFT train and holdout share ids")
    if any(row.get("origin") in {"synthetic", "synthetic_template"} for row in train_rows + hold_rows):
        raise RuntimeError("synthetic rows are not SFT parents")
    secret_variants = int(manifest.get("counts", {}).get("secret_variants") or 0)
    secret_holdout = int(manifest.get("counts", {}).get("secret_holdout") or 0)
    if secret_variants >= 20 and secret_holdout < 20:
        raise RuntimeError("live-sized secret set held out fewer than 20 secret-carrying parents")

    block = gpu_block_reason(manifest)
    checks = [
        "one epoch",
        "lora proposal r=%s alpha=%s dropout=%s" % (lora.get("r"), lora.get("alpha"), lora.get("dropout")),
        "hyperparameters unset on purpose",
        "train and holdout are disjoint",
        "frozen CSE3 ids rejected by the loader",
        "secret holdout %s of %s variants" % (secret_holdout, secret_variants),
    ]
    return PhaseJob(
        phase="sft",
        base_model=BASE_MODEL,
        gpu_ready=block is None,
        block_reasons=[] if block is None else [block],
        checks=checks,
        manifests={"train": sft_cfg["train_manifest"], "holdout": sft_cfg["holdout_manifest"]},
        counts={"train": len(train_rows), "holdout": len(hold_rows)},
        config={
            "epochs": 1,
            "method": "lora",
            "hyperparameters": "unset",
            "lora": {
                "r": lora["r"],
                "alpha": lora["alpha"],
                "dropout": lora["dropout"],
                "bias": lora["bias"],
                "target_modules": list(modules),
                "status": lora["status"],
            },
            "manifest_mode": manifest.get("mode"),
            "corpus": manifest.get("corpus"),
        },
    )

def main(argv: list[str] | None = None) -> int:
    from alignment.phase_job import run_phase_cli

    return run_phase_cli("sft", prepare, argv)

def run_training() -> None:
    prepare().execute()

if __name__ == "__main__":
    raise SystemExit(main())

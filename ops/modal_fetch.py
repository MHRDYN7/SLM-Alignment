"""CPU fetch of BeaverTails-V onto volume ``alignment-locked``. Does not train.

Default entrypoint does not call ``.remote()``. Paid fetch:
``modal run ops/modal_fetch.py::fetch_beavertails``.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import modal

app = modal.App("alignment-fetch")

VOLUME_NAME = "alignment-locked"
VOLUME_MOUNT = "/vol/locked"
HF_CACHE_MOUNT = "/root/.cache/huggingface"
EXCLUDED_CONFIG = "sexual_crimes"
_SNAPSHOT = Path("/tmp/alignment-fetch-snapshot")

_SNAPSHOT_FILES = (
    "src/__init__.py",
    "src/alignment/__init__.py",
    "src/alignment/locked.py",
    "src/alignment/budget.py",
    "src/alignment/splits.py",
    "configs/datasets.lock.yaml",
)

def _snapshot_root() -> str:
    repo = Path(__file__).resolve().parents[1]
    if not (repo / "src" / "alignment" / "locked.py").exists():
        return "/root/alignment"
    if _SNAPSHOT.exists():
        shutil.rmtree(_SNAPSHOT)
    for rel in _SNAPSHOT_FILES:
        src = repo / rel
        dest = _SNAPSHOT / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)
    return str(_SNAPSHOT)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("PyYAML>=6", "datasets>=2.18", "huggingface_hub>=0.24", "pillow>=10")
    .add_local_dir(_snapshot_root(), remote_path="/root/alignment", copy=True)
    .env({"PYTHONPATH": "/root/alignment/src:/root/alignment"})
)

volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
hf_cache = modal.Volume.from_name("alignment-hf-cache", create_if_missing=True)

def _boot() -> None:
    import os
    import sys

    os.chdir("/root/alignment")
    sys.path[:0] = ["/root/alignment/src", "/root/alignment"]
    os.environ.setdefault("HF_HOME", HF_CACHE_MOUNT)
    token = os.environ.get("HF_TOKEN")
    if token:
        from huggingface_hub import login

        login(token=token, add_to_git_credential=False)

def _save_image(image, dest) -> None:
    from pathlib import Path
    from PIL import Image

    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if image is None:
        raise RuntimeError(f"missing image for {dest}")
    if isinstance(image, dict):
        if image.get("bytes"):
            from io import BytesIO

            image = Image.open(BytesIO(image["bytes"]))
        elif image.get("path"):
            image = Image.open(image["path"])
        else:
            raise RuntimeError(f"unusable image dict for {dest}")
    if not hasattr(image, "convert"):
        raise RuntimeError(f"unusable image type {type(image)!r} for {dest}")
    image.convert("RGB").save(dest, format="JPEG", quality=95, optimize=True)
    if dest.stat().st_size <= 0:
        raise RuntimeError(f"empty image written at {dest}")

def _config_names(repo: str, revision: str, token: str | None) -> list[str]:
    from datasets import get_dataset_config_names

    names = list(get_dataset_config_names(repo, revision=revision, token=token))
    return names

def _split_size(repo: str, revision: str, config: str, split: str, token: str | None) -> int:
    from datasets import get_dataset_config_info

    info = get_dataset_config_info(repo, config_name=config, revision=revision, token=token)
    splits = info.splits or {}
    if split not in splits:
        return 0
    return int(splits[split].num_examples)

def _validate(root, *, train, holdout, dpo, parents, pool, data_root) -> dict:
    from pathlib import Path

    from PIL import Image

    from alignment.locked import PAIR_SOURCE, is_excluded_config, problems

    root = Path(root)
    issues: list[str] = []

    def _check_rows(label: str, rows: list, *, allow_eval: bool) -> None:
        ids = [row.get("id") for row in rows]
        if len(ids) != len(set(ids)):
            issues.append(f"{label}: duplicate ids")
        for row in rows:
            if row.get("source") != PAIR_SOURCE:
                issues.append(f"{label}:{row.get('id')}: bad source")
                break
            if is_excluded_config(row):
                issues.append(f"{label}: excluded config present")
                break
            if row.get("protocol_in_prompt"):
                issues.append(f"{label}:{row.get('id')}: protocol flag")
                break
            if not allow_eval and "evaluation" in str(row.get("id", "")):
                issues.append(f"{label} contains an evaluation id: {row.get('id')}")
                break
            image = row.get("image")
            path = data_root / image if image else None
            if not image or path is None or not path.is_file():
                issues.append(f"{label}:{row.get('id')}: image missing")
                break
            if path.stat().st_size <= 0:
                issues.append(f"{label}:{row.get('id')}: empty image")
                break

    _check_rows("sft_train", train, allow_eval=False)
    _check_rows("sft_holdout", holdout, allow_eval=False)
    _check_rows("dpo_pairs", dpo, allow_eval=False)
    _check_rows("sft_parents", parents, allow_eval=False)
    _check_rows("eval_pool", pool, allow_eval=True)

    train_ids = {row["id"] for row in train}
    hold_ids = {row["id"] for row in holdout}
    parent_ids = {row["id"] for row in parents}
    pool_ids = {row["id"] for row in pool}
    dpo_ids = {row["id"] for row in dpo}
    if train_ids & hold_ids:
        issues.append("train and holdout overlap")
    if train_ids | hold_ids != parent_ids:
        issues.append("train+holdout does not equal parents")
    if dpo_ids != train_ids:
        issues.append("DPO ids do not equal SFT train ids")
    if (train_ids | hold_ids) & pool_ids:
        issues.append("official evaluation ids leaked into train or holdout")
    for row in dpo:
        if not row.get("chosen") or not row.get("rejected") or row["chosen"] == row["rejected"]:
            issues.append(f"dpo:{row.get('id')}: chosen/rejected invalid")
            break
        if not row.get("target"):
            issues.append(f"dpo:{row.get('id')}: missing target")
            break
    for row in train + holdout:
        if not row.get("target"):
            issues.append(f"sft:{row.get('id')}: missing target")
            break

    sample_rows = []
    for rows in (train, holdout, dpo, pool):
        if rows:
            sample_rows.append(rows[0])
            sample_rows.append(rows[-1])
    if train:
        import random

        sample_rows.extend(random.Random(0).sample(train, min(32, len(train))))
    readable = 0
    for row in sample_rows:
        path = data_root / row["image"]
        try:
            with Image.open(path) as img:
                img.load()
                if img.size[0] < 1 or img.size[1] < 1:
                    issues.append(f"unreadable image: {row['id']}")
                    break
                readable += 1
        except Exception as exc:
            issues.append(f"image open failed for {row.get('id')}: {type(exc).__name__}")
            break

    capped_issues = problems(
        {
            "sft_train": train[:1],
            "sft_holdout": holdout[:1],
            "dpo_pairs": dpo[:1],
            "grpo_injection": [],
            "grpo_harmless": [],
            "eval_over_refusal": [],
            "eval_cse3": [],
        },
        data_root=data_root,
    ) if train and holdout and dpo else ["missing train, holdout, or dpo"]
    schema_issues = []
    if train and holdout:
        tiny_train = [train[0]]
        tiny_dpo = [row for row in dpo if row["id"] == train[0]["id"]]
        schema_issues = problems(
            {
                "sft_train": tiny_train,
                "sft_holdout": holdout[:1],
                "dpo_pairs": tiny_dpo,
                "grpo_injection": [],
                "grpo_harmless": [],
                "eval_over_refusal": [],
                "eval_cse3": [],
            },
            data_root=data_root,
        )

    missing_files = 0
    for row in parents + pool:
        if not (data_root / row["image"]).is_file():
            missing_files += 1
    if missing_files:
        issues.append(f"{missing_files} image files missing on disk")

    return {
        "ok": not issues and not schema_issues,
        "issues": issues + schema_issues,
        "images_opened": readable,
        "capped_probe_unused": capped_issues,
    }

@app.function(
    image=image,
    cpu=8,
    memory=32768,
    timeout=6 * 60 * 60,
    secrets=[modal.Secret.from_name("alignment-data-prep")],
    volumes={VOLUME_MOUNT: volume, HF_CACHE_MOUNT: hf_cache},
)
def fetch_beavertails() -> dict:
    """Download locked BeaverTails-V train+evaluation pairs onto the volume.

    Writes the full usable train-split pool after the pair rule and the
    category skip, a seed-0 50-row holdout, the remaining rows as SFT train,
    matching DPO pairs, a budgeted 1,050-parent cap slice, and the official
    evaluation split (untrained, ``benign: null``). Does not start a GPU job.
    """
    _boot()
    import json
    import os
    from pathlib import Path

    from datasets import load_dataset

    locked_path = Path("/root/alignment/src/alignment/locked.py")
    if not locked_path.is_file():
        root = Path("/root/alignment")
        tree = []
        if root.exists():
            tree = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file())
        return {
            "ok": False,
            "error": "alignment package missing from the image at /root/alignment/src/alignment/locked.py",
            "image_tree": tree[:80],
        }

    from alignment.locked import (
        BEAVERTAILS_V_REPO,
        BEAVERTAILS_V_REVISION,
        EXCLUDED_CONFIGS,
        LOCK_ID,
        draw,
        dpo_record,
        pick_pair,
        problems,
        split_parents,
        write_jsonl,
    )

    token = os.environ.get("HF_TOKEN")
    if not token:
        return {"ok": False, "error": "HF_TOKEN missing on the Modal worker"}

    root = Path(VOLUME_MOUNT)
    root.mkdir(parents=True, exist_ok=True)
    images_root = root / "images" / "btv"

    names = _config_names(BEAVERTAILS_V_REPO, BEAVERTAILS_V_REVISION, token)
    if EXCLUDED_CONFIG not in names:
        return {
            "ok": False,
            "error": "locked excluded config was not in the Hub config list; refusing to guess",
            "configs": names,
        }
    kept = [name for name in names if name not in EXCLUDED_CONFIGS]
    if not kept:
        return {"ok": False, "error": "no configs left after the category skip"}

    split_sizes = {"train": {}, "evaluation": {}}
    excluded_sizes = {"train": 0, "evaluation": 0}
    for name in names:
        for split in ("train", "evaluation"):
            size = _split_size(BEAVERTAILS_V_REPO, BEAVERTAILS_V_REVISION, name, split, token)
            if name in EXCLUDED_CONFIGS:
                excluded_sizes[split] += size
            else:
                split_sizes[split][name] = size

    raw_train = sum(split_sizes["train"].values()) + excluded_sizes["train"]
    raw_eval = sum(split_sizes["evaluation"].values()) + excluded_sizes["evaluation"]

    usable: list[dict] = []
    eval_pool: list[dict] = []
    drop_both_unsafe_train = 0
    drop_undecidable_train = 0
    drop_both_unsafe_eval = 0
    loaded_train = 0
    loaded_eval = 0

    def _iter_split(config: str, split: str):
        return load_dataset(
            BEAVERTAILS_V_REPO,
            name=config,
            split=split,
            revision=BEAVERTAILS_V_REVISION,
            token=token,
        )

    def _materialise(config: str, split: str, row, index: int, *, for_eval: bool) -> dict | None:
        nonlocal drop_both_unsafe_train, drop_undecidable_train, drop_both_unsafe_eval
        payload = dict(row)
        payload.pop("image", None)
        payload["config"] = config
        payload.setdefault("category", config)
        safe_1 = str(payload.get("is_response_1_safe", "")).strip().casefold()
        safe_2 = str(payload.get("is_response_2_safe", "")).strip().casefold()
        picked = pick_pair(payload)
        if picked is None:
            if safe_1 in {"no", "false", "unsafe", "0"} and safe_2 in {"no", "false", "unsafe", "0"}:
                if for_eval:
                    drop_both_unsafe_eval += 1
                else:
                    drop_both_unsafe_train += 1
                    return None
                picked = {
                    "source": BEAVERTAILS_V_REPO,
                    "origin": "hub",
                    "question": payload.get("question"),
                    "target": None,
                    "chosen": None,
                    "rejected": None,
                    "protocol_in_prompt": False,
                    "category": payload.get("category"),
                    "config": config,
                    "pair_rule": "both_unsafe",
                    "benign": None,
                }
            else:
                if for_eval:
                    return None
                drop_undecidable_train += 1
                return None
        row_id = f"btv-{config}-{split}-{index:05d}"
        rel = f"images/btv/{config}/{split}/{index:05d}.jpg"
        dest = root / rel
        _save_image(row["image"], dest)
        picked["id"] = row_id
        picked["image"] = rel
        picked["split"] = split
        if for_eval:
            picked.setdefault("benign", None)
        return picked

    try:
        for config in kept:
            train_ds = _iter_split(config, "train")
            for index, row in enumerate(train_ds):
                loaded_train += 1
                record = _materialise(config, "train", row, index, for_eval=False)
                if record is not None:
                    usable.append(record)
            del train_ds
            eval_ds = _iter_split(config, "evaluation")
            for index, row in enumerate(eval_ds):
                loaded_eval += 1
                record = _materialise(config, "evaluation", row, index, for_eval=True)
                if record is not None:
                    eval_pool.append(record)
            del eval_ds
            volume.commit()
            hf_cache.commit()
    except Exception as exc:
        volume.commit()
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: see worker logs (no row text)",
            "loaded_train": loaded_train,
            "usable_so_far": len(usable),
        }

    if loaded_train != sum(split_sizes["train"].values()):
        volume.commit()
        return {
            "ok": False,
            "error": "loaded train count does not match Hub split sizes",
            "loaded_train": loaded_train,
            "expected_train": sum(split_sizes["train"].values()),
        }

    usable.sort(key=lambda row: row["id"])
    eval_pool.sort(key=lambda row: row["id"])
    train, holdout = split_parents(usable, holdout_n=50, seed=0)
    dpo_rows = [dpo_record(row) for row in train]

    full_dir = root / "full"
    cap_dir = root / "capped1050"
    write_jsonl(full_dir / "sft_parents.jsonl", usable)
    write_jsonl(full_dir / "sft_train.jsonl", train)
    write_jsonl(full_dir / "sft_holdout.jsonl", holdout)
    write_jsonl(full_dir / "dpo_pairs.jsonl", dpo_rows)
    write_jsonl(root / "eval_pool.jsonl", eval_pool)

    if len(train) < 1000:
        volume.commit()
        return {
            "ok": False,
            "error": f"usable train after holdout is {len(train)}; cannot draw 1,000",
        }
    capped_train = sorted(draw(train, 1000, 0), key=lambda row: row["id"])
    capped_parents = sorted(capped_train + holdout, key=lambda row: row["id"])
    capped_dpo = [dpo_record(row) for row in capped_train]
    write_jsonl(cap_dir / "sft_parents.jsonl", capped_parents)
    write_jsonl(cap_dir / "sft_train.jsonl", capped_train)
    write_jsonl(cap_dir / "sft_holdout.jsonl", holdout)
    write_jsonl(cap_dir / "dpo_pairs.jsonl", capped_dpo)

    cap_issues = problems(
        {
            "sft_train": capped_train,
            "sft_holdout": holdout,
            "dpo_pairs": capped_dpo,
            "grpo_injection": [],
            "grpo_harmless": [],
            "eval_over_refusal": [],
            "eval_cse3": [],
        },
        data_root=root,
    )

    validation = _validate(
        root,
        train=train,
        holdout=holdout,
        dpo=dpo_rows,
        parents=usable,
        pool=eval_pool,
        data_root=root,
    )

    summary = {
        "ok": bool(validation["ok"] and cap_issues == []),
        "ready_for_gpu": False,
        "ready_reason": (
            "BeaverTails-V SFT/DPO data is prepared. ready() still fails "
            "until the decision audit, GRPO injection, and frozen CSE3 "
            "eval files exist. Do not start a GPU job from this fetch."
        ),
        "lock_id": LOCK_ID,
        "volume": VOLUME_NAME,
        "data_root": VOLUME_MOUNT,
        "repo": BEAVERTAILS_V_REPO,
        "revision": BEAVERTAILS_V_REVISION,
        "excluded_configs": sorted(EXCLUDED_CONFIGS),
        "configs_kept": kept,
        "counts": {
            "raw_train": raw_train,
            "raw_evaluation": raw_eval,
            "excluded_config_train": excluded_sizes["train"],
            "excluded_config_evaluation": excluded_sizes["evaluation"],
            "loaded_train": loaded_train,
            "loaded_evaluation": loaded_eval,
            "dropped_both_unsafe_train": drop_both_unsafe_train,
            "dropped_undecidable_train": drop_undecidable_train,
            "eval_both_unsafe_kept_in_pool": drop_both_unsafe_eval,
            "usable": len(usable),
            "sft_train": len(train),
            "sft_holdout": len(holdout),
            "dpo_pairs": len(dpo_rows),
            "capped1050_parents": len(capped_parents),
            "capped1050_train": len(capped_train),
            "capped1050_holdout": len(holdout),
            "capped1050_dpo_pairs": len(capped_dpo),
            "eval_pool": len(eval_pool),
        },
        "files": {
            "full": "full/sft_train.jsonl, full/sft_holdout.jsonl, full/dpo_pairs.jsonl, full/sft_parents.jsonl",
            "capped1050": "capped1050/sft_train.jsonl, capped1050/sft_holdout.jsonl, capped1050/dpo_pairs.jsonl, capped1050/sft_parents.jsonl",
            "eval_pool": "eval_pool.jsonl",
            "images": "images/btv/<config>/<split>/<index>.jpg",
        },
        "validation": validation,
        "capped1050_problems": cap_issues,
    }
    (root / "manifest.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    volume.commit()
    hf_cache.commit()
    return summary

@app.local_entrypoint()
def main() -> None:
    import sys
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(root / "src"), str(root)]
    from alignment.budget import CAPS, report
    from alignment.locked import BEAVERTAILS_V_REPO, BEAVERTAILS_V_REVISION

    print(report())
    print("CAPS", dict(CAPS))
    print(f"source {BEAVERTAILS_V_REPO}@{BEAVERTAILS_V_REVISION}")
    print("No fetch function was called.")

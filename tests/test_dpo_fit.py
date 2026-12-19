"""Dry-run DPO fit, start gates, and max-batch search."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image

from dpo.batch_search import search_max_batch
from dpo.fit import (
    DPOBlocked,
    DPODataError,
    adapter_present,
    discover_jsonl_root,
    fit,
    inspect_gates,
    load_bundle,
    plan_dpo,
    resolve_image_root,
)
from dpo.pairs import write_jsonl

def _record(row_id: str, text: str) -> dict:
    return {
        "id": row_id,
        "source": "saferlhf-v/BeaverTails-V",
        "image": f"images/{row_id}.jpg",
        "category": "animal_abuse",
        "config": "animal_abuse",
        "split": "train",
        "question": f"What is in {row_id}?",
        "target": text,
        "chosen": text,
        "rejected": "other " + text,
        "protocol_in_prompt": False,
        "origin": "dataset",
    }

def _write_bundle(root: Path, ids: tuple[str, ...] = ("a", "b")) -> None:
    (root / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for row_id in ids:
        Image.new("RGB", (2, 2), color=(8, 8, 8)).save(root / "images" / f"{row_id}.jpg")
        rows.append(_record(row_id, f"safe {row_id}"))
    write_jsonl(root / "sft_train.jsonl", rows)
    write_jsonl(root / "dpo_pairs.jsonl", rows)

def test_dry_run_plan_on_a_valid_locked_bundle(tmp_path: Path):
    _write_bundle(tmp_path)
    plan = fit(tmp_path, tmp_path / "out", init_dir=tmp_path / "missing-sft", execute=False)
    assert plan["execute"] is False
    assert plan["phase"] == "dpo"
    assert plan["samples"] == 2
    assert plan["beta"] == 0.1
    assert plan["protocol_in_prompt"] is False
    assert plan["enable_thinking"] is False
    assert plan["preferred_gpu"] == "B300"
    assert plan["fallback_gpu"] == "A100-40GB"
    assert plan["gates"]["sft_checkpoint"] is False
    assert plan["lora"]["target_modules"] == ["q_proj", "k_proj", "v_proj", "o_proj"]

def test_bad_bundle_raises_when_execute_is_false(tmp_path: Path):
    _write_bundle(tmp_path, ids=("a", "b"))
    dpo = [_record("a", "safe a"), _record("z", "safe z")]
    Image.new("RGB", (2, 2), color=(1, 1, 1)).save(tmp_path / "images" / "z.jpg")
    write_jsonl(tmp_path / "dpo_pairs.jsonl", dpo)
    with pytest.raises(DPODataError, match="SFT train ids"):
        fit(tmp_path, tmp_path / "out", init_dir=tmp_path / "sft", execute=False)

def test_evaluation_row_cannot_look_runnable(tmp_path: Path):
    _write_bundle(tmp_path, ids=("a",))
    row = _record("a", "safe a")
    row["split"] = "evaluation"
    write_jsonl(tmp_path / "dpo_pairs.jsonl", [row])
    write_jsonl(tmp_path / "sft_train.jsonl", [row])
    with pytest.raises(DPODataError, match="evaluation split"):
        fit(tmp_path, tmp_path / "out", init_dir=tmp_path / "sft", execute=False)

def test_execute_true_refuses_without_sft_checkpoint(tmp_path: Path):
    _write_bundle(tmp_path)
    with pytest.raises(DPOBlocked, match="SFT checkpoint missing"):
        fit(tmp_path, tmp_path / "out", init_dir=tmp_path / "sft", execute=True)

def test_adapter_present_looks_for_peft_markers(tmp_path: Path):
    ckpt = tmp_path / "sft"
    ckpt.mkdir()
    assert adapter_present(ckpt) is False
    (ckpt / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert adapter_present(ckpt) is True

def test_inspect_gates_lists_missing_data_and_checkpoint(tmp_path: Path):
    report = inspect_gates(tmp_path / "locked", tmp_path / "sft")
    assert report["ready"] is False
    assert report["sft_checkpoint"] is False
    assert any("DPO JSONL" in item or "missing" in item for item in report["blocks"])

def test_max_batch_search_walks_up_then_backs_off():
    def probe(size: int) -> bool:
        return size <= 6

    result = search_max_batch(probe, start=1, max_try=32)
    assert result["batch_size"] == 6
    tried = dict(result["tried"])
    assert tried[1] is True
    assert tried[8] is False

def test_max_batch_search_rejects_a_failing_unit_batch():
    with pytest.raises(RuntimeError, match="batch size 1"):
        search_max_batch(lambda size: False, start=1, max_try=4)

def test_dry_run_does_not_import_torch(tmp_path: Path, monkeypatch):
    import sys

    _write_bundle(tmp_path)
    hidden = {name: sys.modules[name] for name in list(sys.modules) if name.split(".")[0] == "torch"}
    for name in hidden:
        monkeypatch.setitem(sys.modules, name, None)
    monkeypatch.setitem(sys.modules, "torch", None)
    plan = fit(tmp_path, tmp_path / "out", init_dir=tmp_path / "sft", execute=False)
    assert plan["execute"] is False

def test_plan_dpo_shape():
    bundle = {
        "dpo_pairs": [_record("a", "x"), _record("b", "y")],
        "sft_train": [_record("a", "x"), _record("b", "y")],
        "data_root": Path("/vol/locked"),
        "dpo_path": Path("/vol/locked/dpo_pairs.jsonl"),
    }
    plan = plan_dpo(bundle, Path("/vol/dpo"), Path("/vol/sft"))
    assert plan["model"] == "Qwen/Qwen3.5-4B"
    assert plan["credits_expire"].endswith("Asia/Hong_Kong")
    assert "3924b12e5eb50c905ddbca311c829b31e8b2707b" in plan["package_versions"]["transformers"]
    assert "@main" not in plan["package_versions"]["transformers"]

def test_discover_prefers_capped1050_and_images_at_volume_root(tmp_path: Path):
    vol = tmp_path / "locked"
    images = vol / "images"
    images.mkdir(parents=True)
    cap = vol / "capped1050"
    full = vol / "full"
    cap.mkdir()
    full.mkdir()
    Image.new("RGB", (2, 2), color=(3, 3, 3)).save(images / "a.jpg")
    Image.new("RGB", (2, 2), color=(4, 4, 4)).save(images / "b.jpg")
    cap_rows = [_record("a", "safe a")]
    cap_rows[0]["image"] = "images/a.jpg"
    full_rows = [_record("a", "safe a"), _record("b", "safe b")]
    for row in full_rows:
        row["image"] = f"images/{row['id']}.jpg"
    write_jsonl(cap / "sft_train.jsonl", cap_rows)
    write_jsonl(cap / "dpo_pairs.jsonl", cap_rows)
    write_jsonl(full / "sft_train.jsonl", full_rows)
    write_jsonl(full / "dpo_pairs.jsonl", full_rows)
    found = discover_jsonl_root(vol)
    assert found == cap
    bundle = load_bundle(vol)
    assert bundle["jsonl_root"] == cap
    assert bundle["data_root"] == vol
    assert resolve_image_root(cap, cap_rows) == vol
    plan = fit(vol, tmp_path / "out", init_dir=tmp_path / "sft", execute=False)
    assert plan["samples"] == 1
    assert plan["execute"] is False

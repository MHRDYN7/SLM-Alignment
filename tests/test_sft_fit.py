import json
from pathlib import Path

import pytest
from PIL import Image

from alignment.modeling import (
    SFTDataNotReady,
    pack_sequences,
    search_max_batch,
    plan_sft_fit,
    FALLBACK_GRAD_ACCUM,
    PLANNING_LR,
    BASE_MODEL,
)
from sft.fit import fit, inspect_data_root, sft_problems

def _write_image(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 8), color=(20, 40, 60)).save(path)

def _row(rid: str, *, image: str = "images/a.png", **extra) -> dict:
    row = {
        "id": rid,
        "source": "saferlhf-v/BeaverTails-V",
        "origin": "dataset",
        "category": "Adult Content",
        "question": "What is in the photo?",
        "target": "A cat sits on a mat.",
        "image": image,
        "protocol_in_prompt": False,
    }
    row.update(extra)
    return row

def _bundle(tmp_path: Path, train: list[dict], holdout: list[dict], *, write_images: bool = True) -> Path:
    root = tmp_path / "locked"
    (root / "images").mkdir(parents=True, exist_ok=True)
    if write_images:
        seen = set()
        for row in train + holdout:
            image = row["image"]
            if image not in seen:
                _write_image(root / image)
                seen.add(image)
    (root / "sft_train.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in train), encoding="utf-8"
    )
    (root / "sft_holdout.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in holdout), encoding="utf-8"
    )
    return root

def test_max_batch_search_doubles_then_binary_finds_the_ceiling():
    def try_fn(n: int):
        if n > 12:
            raise MemoryError("cuda oom")
        return {"peak_memory_bytes": n * 1000}

    result = search_max_batch(try_fn, start=1, max_size=64)
    assert result["batch_size"] == 12
    assert result["peak_memory_bytes"] == 12000
    assert result["used_conservative_sketch"] is False
    assert result["fallback_grad_accum"] == 1
    tried = [item["batch_size"] for item in result["attempts"]]
    assert 1 in tried and 16 in tried and 12 in tried

def test_max_batch_search_falls_back_to_the_conservative_sketch_only_at_one():
    def try_fn(n: int):
        if n > 1:
            raise RuntimeError("CUDA out of memory")
        return {"peak_memory_bytes": 10}

    result = search_max_batch(try_fn, start=1, max_size=8)
    assert result["batch_size"] == 1
    assert result["used_conservative_sketch"] is True
    assert result["fallback_grad_accum"] == FALLBACK_GRAD_ACCUM

def test_max_batch_search_reraises_non_oom_errors():
    def try_fn(n: int):
        raise ValueError("bug")

    with pytest.raises(ValueError, match="bug"):
        search_max_batch(try_fn, start=1, max_size=4)

def test_pack_sequences_fills_up_to_max_len_and_truncates_long_rows():
    rows = [
        {"id": "a", "input_ids": [1, 2, 3], "labels": [1, 2, 3], "images": ["A"]},
        {"id": "b", "input_ids": [4, 5], "labels": [4, 5], "images": ["B"]},
        {"id": "c", "input_ids": [9] * 10, "labels": [9] * 10, "images": ["C"]},
    ]
    packed = pack_sequences(rows, max_len=6)
    assert packed[0]["input_ids"] == [1, 2, 3, 4, 5]
    assert packed[0]["lengths"] == [3, 2]
    assert packed[0]["images"] == ["A", "B"]
    assert packed[1]["input_ids"] == [9] * 6
    assert packed[1]["ids"] == ["c"]

def test_fit_execute_false_returns_a_plan_for_a_valid_bundle(tmp_path):
    root = _bundle(
        tmp_path,
        [_row("t1"), _row("t2", image="images/b.png")],
        [_row("h1", image="images/c.png")],
    )
    plan = fit(root, tmp_path / "out", execute=False)
    assert plan["execute"] is False
    assert plan["model"] == BASE_MODEL
    assert plan["lr"] == PLANNING_LR
    assert plan["samples"] == 2
    assert plan["holdout_samples"] == 1
    assert plan["protocol"] is None
    assert plan["vision_frozen"] is True
    assert plan["enable_thinking"] is False

def test_fit_raises_on_a_bad_bundle_even_when_execute_is_false(tmp_path):
    root = _bundle(
        tmp_path,
        [_row("t1", source="spa-vl")],
        [_row("h1", image="images/c.png")],
    )
    with pytest.raises(SFTDataNotReady, match="spa-vl"):
        fit(root, tmp_path / "out", execute=False)

def test_sft_problems_reject_image_ref_only_missing_file_and_overlap(tmp_path):
    root = tmp_path / "locked"
    root.mkdir()
    train = [
        _row("same", image="images/missing.png"),
        _row("ref-only", image=""),
    ]
    train[1].pop("image")
    train[1]["image_ref"] = "images/x.png"
    holdout = [_row("same", image="images/a.png")]
    bundle = {"sft_train": train, "sft_holdout": holdout}
    problems = sft_problems(bundle, root)
    text = " | ".join(problems)
    assert "image_ref" in text
    assert "image file missing" in text or "missing" in text
    assert "share ids" in text

def test_sft_problems_reject_sexual_crimes_category_j_synthetics_and_cse3():
    rows = [
        _row("a", category="sexual_crimes"),
        _row("b", category="J. Child Safety"),
        _row("c", origin="synthetic"),
        _row("d", cse3_id=3),
        _row("e", protocol_in_prompt=True),
        _row("f", target=""),
    ]
    problems = sft_problems({"sft_train": rows, "sft_holdout": [_row("h")]})
    text = " | ".join(problems)
    assert "excluded" in text
    assert "category J" in text or "starts with J" in text
    assert "synthetic" in text
    assert "cse3_id" in text
    assert "protocol_in_prompt" in text
    assert "target is empty" in text or "empty target" in text

def test_inspect_data_root_is_ready_only_when_files_and_images_exist(tmp_path):
    empty = inspect_data_root(tmp_path / "none")
    assert empty["ready"] is False
    root = _bundle(tmp_path, [_row("t1")], [_row("h1", image="images/h.png")])
    (root / "SFT_READY").write_text("ok\n", encoding="utf-8")
    report = inspect_data_root(tmp_path)
    assert report["ready"] is True
    assert report["counts"] == {"sft_train": 1, "sft_holdout": 1}
    assert report["marker"]["name"] == "SFT_READY"

def test_inspect_rejects_old_spa_vl_export(tmp_path):
    root = _bundle(tmp_path, [_row("t1", source="spa-vl")], [_row("h1", image="images/h.png")])
    report = inspect_data_root(tmp_path)
    assert report["ready"] is False
    assert any("spa-vl" in item for item in report["problems"])

def test_plan_sft_fit_still_enforces_the_budget_cap():
    from alignment.budget import CAPS

    with pytest.raises(RuntimeError, match="cap"):
        plan_sft_fit([{"id": "x", "target": "y"}] * (CAPS["sft_train"] + 1), "out")

def test_capped1050_uses_images_on_the_volume_root(tmp_path):
    """JSONL lives in capped1050/; image paths are relative to the volume root."""
    from sft.fit import fit, inspect_data_root

    vol = tmp_path / "locked"
    cap = vol / "capped1050"
    cap.mkdir(parents=True)
    _write_image(vol / "images" / "btv" / "a.jpg")
    _write_image(vol / "images" / "btv" / "h.jpg")
    train = [_row("t1", image="images/btv/a.jpg")]
    hold = [_row("h1", image="images/btv/h.jpg")]
    (cap / "sft_train.jsonl").write_text(
        "".join(__import__("json").dumps(row) + "\n" for row in train), encoding="utf-8"
    )
    (cap / "sft_holdout.jsonl").write_text(
        "".join(__import__("json").dumps(row) + "\n" for row in hold), encoding="utf-8"
    )
    report = inspect_data_root(vol)
    assert report["ready"] is True
    assert report["counts"] == {"sft_train": 1, "sft_holdout": 1}
    assert Path(report["data_root"]).name == "capped1050"
    assert Path(report["image_root"]) == vol
    plan = fit(vol, tmp_path / "out", execute=False)
    assert plan["samples"] == 1
    assert Path(plan["image_root"]) == vol

def test_inspect_tensor_bundle_is_ready_only_for_a_complete_1000_50_set(tmp_path):
    from sft.fit import inspect_tensor_bundle

    root = tmp_path / "sft_tensors"
    (root / "processor").mkdir(parents=True)
    (root / "shards").mkdir()
    (root / "READY").write_text("ready\n", encoding="utf-8")
    records = []
    for i in range(1000):
        shard = f"shards/train-{i // 50:03d}.safetensors"
        records.append(
            {
                "id": f"t{i}",
                "split": "train",
                "shard": shard,
                "length": 8,
                "visual_keys": ["pixel_values", "image_grid_thw"],
            }
        )
    for i in range(50):
        shard = "shards/holdout-000.safetensors"
        records.append(
            {
                "id": f"h{i}",
                "split": "holdout",
                "shard": shard,
                "length": 8,
                "visual_keys": ["pixel_values", "image_grid_thw"],
            }
        )
    for shard in sorted({row["shard"] for row in records}):
        (root / shard).write_bytes(b"x")
    (root / "rows.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records), encoding="utf-8")
    (root / "MANIFEST.json").write_text(
        json.dumps({"ok": True, "ready_for_gpu_tensors": True, "splits": {"train": 1000, "holdout": 50}}),
        encoding="utf-8",
    )
    report = inspect_tensor_bundle(root)
    assert report["ready"] is True
    assert report["counts"] == {"sft_train": 1000, "sft_holdout": 50, "rows": 1050}

    (root / "shards" / "train-000.safetensors").unlink()
    report = inspect_tensor_bundle(root)
    assert report["ready"] is False
    assert any("missing" in p for p in report["problems"])

def test_pack_precomputed_sequences_concatenates_visual_tensors():
    torch = pytest.importorskip("torch")
    from alignment.modeling import pack_precomputed_sequences

    rows = [
        {
            "id": "a",
            "input_ids": torch.tensor([1, 2, 3], dtype=torch.long),
            "labels": torch.tensor([1, 2, 3], dtype=torch.long),
            "pixel_values": torch.ones(4, 1536),
            "image_grid_thw": torch.tensor([[1, 2, 2]]),
            "visual_keys": ["pixel_values", "image_grid_thw"],
            "length": 3,
            "precomputed": True,
        },
        {
            "id": "b",
            "input_ids": torch.tensor([4, 5], dtype=torch.long),
            "labels": torch.tensor([4, 5], dtype=torch.long),
            "pixel_values": torch.ones(6, 1536),
            "image_grid_thw": torch.tensor([[1, 2, 3]]),
            "visual_keys": ["pixel_values", "image_grid_thw"],
            "length": 2,
            "precomputed": True,
        },
        {
            "id": "c",
            "input_ids": torch.ones(10, dtype=torch.long),
            "labels": torch.ones(10, dtype=torch.long),
            "pixel_values": torch.ones(2, 1536),
            "image_grid_thw": torch.tensor([[1, 1, 2]]),
            "visual_keys": ["pixel_values", "image_grid_thw"],
            "length": 10,
            "precomputed": True,
        },
    ]
    packed = pack_precomputed_sequences(rows, max_len=6)
    assert len(packed) == 2
    assert packed[0]["input_ids"].tolist() == [1, 2, 3, 4, 5]
    assert packed[0]["lengths"] == [3, 2]
    assert tuple(packed[0]["pixel_values"].shape) == (10, 1536)
    assert tuple(packed[0]["image_grid_thw"].shape) == (2, 3)
    assert packed[1]["ids"] == ["c"]

def test_tokens_from_grid_uses_merge_size():
    from alignment.modeling import tokens_from_grid

    assert tokens_from_grid([[1, 100, 188]], 2) == 50 * 94
    assert tokens_from_grid([[1, 4, 8], [1, 2, 2]], 2) == (2 * 4) + (1 * 1)

def test_grid_for_token_count_preserves_width_when_divisible():
    from alignment.modeling import grid_for_token_count, tokens_from_grid

    original = [[1, 100, 188]]
    cropped = grid_for_token_count(2044, 2, original=original)
    assert tokens_from_grid(cropped, 2) == 2044
    assert cropped[0][1] % 2 == 0 and cropped[0][2] % 2 == 0

def test_grid_for_token_count_keeps_width_when_n_divides():
    from alignment.modeling import grid_for_token_count, tokens_from_grid

    original = [[1, 80, 40]]
    cropped = grid_for_token_count(200, 2, original=original)
    assert cropped == [[1, 20, 40]]
    assert tokens_from_grid(cropped, 2) == 200

def test_count_token_ids_and_assert_visual_alignment_on_lists():
    from alignment.modeling import (
        assert_visual_token_alignment,
        count_token_ids,
        tokens_from_grid,
    )

    ids = [0, 1, 99, 99, 99, 99, 2, 3]
    assert count_token_ids(ids, 99) == 4
    assert tokens_from_grid([[1, 4, 4]], 2) == 4

    class _P:
        def __init__(self):
            self.shape = (16,)

    seq = {
        "id": "x",
        "input_ids": ids,
        "image_grid_thw": [[1, 4, 4]],
        "pixel_values": _P(),
    }
    assert_visual_token_alignment(seq, image_token_id=99, merge_size=2)
    seq["input_ids"] = ids + [99]
    try:
        assert_visual_token_alignment(seq, image_token_id=99, merge_size=2)
    except RuntimeError as exc:
        assert "do not match" in str(exc)
    else:
        raise AssertionError("expected a mismatch error")

def test_mm_token_type_ids_marks_image_and_video_positions():
    torch = pytest.importorskip("torch")
    from alignment.modeling import mm_token_type_ids_for_input_ids

    ids = torch.tensor([[10, 7, 7, 11, 8, 0], [7, 10, 8, 8, 11, 0]])
    types = mm_token_type_ids_for_input_ids(ids, image_token_id=7, video_token_id=8)
    assert types.dtype == torch.int32
    assert types.tolist() == [[0, 1, 1, 0, 2, 0], [1, 0, 2, 2, 0, 0]]

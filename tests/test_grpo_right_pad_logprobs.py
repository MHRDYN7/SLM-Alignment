"""CPU-only tests for the right-pad GRPO logprob forward (2026-12-14 NaN).

Left-pad logprob backward NaN'd 58/64 LoRA grads in the padded-pair probe
while a single unpadded sequence stayed finite. The logprob forward now
right-pads (generation still left-pads). These tests pin the index math
with pure python: no torch, no GPU, no Modal run. Importing the ops module
only constructs local Modal app/image objects.
"""

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("modal")

ROOT = Path(__file__).resolve().parents[1]

def _load_phase1():
    spec = importlib.util.spec_from_file_location(
        "phase1_right_pad_test", ROOT / "ops/modal_grpo_phase1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

phase1 = _load_phase1()
indices = phase1._completion_logprob_indices

def test_right_pad_indices_exact():
    got = indices([5, 3], [2, 2], 7, side="right")
    assert got == [
        (0, 4, 5), (0, 5, 6),
        (1, 2, 3), (1, 3, 4),
    ]

def test_right_pad_targets_are_the_completion_tokens():
    prompts = [[10, 11, 12, 13], [20, 21]]
    comps = [[30, 31, 32], [40]]
    full = [p + c for p, c in zip(prompts, comps)]
    max_len = max(len(row) for row in full)
    pad_id = 99
    rows = [row + [pad_id] * (max_len - len(row)) for row in full]
    masks = [[1] * len(row) + [0] * (max_len - len(row)) for row in full]
    got = indices([len(p) for p in prompts], [len(c) for c in comps],
                  max_len, side="right")
    assert [rows[r][t] for r, _p, t in got] == [30, 31, 32, 40]
    for r, pos, tgt in got:
        assert tgt == pos + 1
        assert masks[r][pos] == 1 and masks[r][tgt] == 1
        assert tgt < len(full[r])

def test_left_pad_offset_is_exactly_the_pad_width():
    prompt_lens, comp_lens, max_len = [5, 3, 4], [2, 2, 1], 7
    right = indices(prompt_lens, comp_lens, max_len, side="right")
    left = indices(prompt_lens, comp_lens, max_len, side="left")
    assert len(right) == len(left) == sum(comp_lens)
    for (r, rp, rt), (lr, lp, lt) in zip(right, left):
        pad = max_len - (prompt_lens[r] + comp_lens[r])
        assert lr == r and lp - rp == pad and lt - rt == pad

def test_unpadded_single_row_left_equals_right():
    assert indices([6], [3], 9, side="right") == indices([6], [3], 9, side="left")
    assert indices([6], [3], 9, side="right") == [(0, 5, 6), (0, 6, 7), (0, 7, 8)]

def test_zero_length_completion_contributes_nothing():
    got = indices([4, 3], [0, 2], 5, side="right")
    assert got == [(1, 2, 3), (1, 3, 4)]

def test_index_math_rejects_impossible_shapes():
    with pytest.raises(ValueError):
        indices([0], [1], 1, side="right")
    with pytest.raises(ValueError):
        indices([4], [2], 5, side="right")
    with pytest.raises(ValueError):
        indices([4], [1], 5, side="middle")

def test_logprob_forward_right_pads_generation_left_pads():
    src = (ROOT / "ops/modal_grpo_phase1.py").read_text(encoding="utf-8")
    chunk = src.split("def _forward_logprobs_chunk", 1)[1].split("\ndef ", 1)[0]
    assert "_right_pad_collate(full_feats" in chunk
    assert "_left_pad_collate" not in chunk
    assert 'side="right"' in chunk
    gen = src.split("def _generate_batch", 1)[1].split("\nclass ", 1)[0]
    assert "_left_pad_collate(features" in gen
    assert "_right_pad_collate" not in gen

def test_collate_pad_values_and_cat_keys_unchanged_by_side():
    src = (ROOT / "ops/modal_grpo_phase1.py").read_text(encoding="utf-8")
    collate = src.split("def _pad_collate", 1)[1].split("\ndef _left_pad_collate", 1)[0]
    assert 'pad_width = (pad, 0) if side == "left" else (0, pad)' in collate
    assert "value=pad_id" in collate
    assert collate.count("value=0") == 2
    assert "position_ids" not in collate.split('"""', 2)[-1]
    assert 'CAT_KEYS = ("pixel_values", "image_grid_thw")' in src

def test_nan_probe_exercises_and_reports_right_pad_pair():
    src = (ROOT / "ops/modal_nan_probe.py").read_text(encoding="utf-8")
    assert "_forward_logprobs_chunk" in src
    assert "logprob_padding=right" in src
    assert "padded_pair_trailing_pads" in src
    assert "row0_logp_max_abs_diff_single_vs_pair" in src
    assert "no padding" in src

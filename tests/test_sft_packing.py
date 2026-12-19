"""Packed SFT rows must not be one causal sequence.

``pack_precomputed_sequences`` stores ``lengths``. The collator has to turn
those lengths into independent documents: a later document cannot attend to an
earlier one, including its image tokens, and the label on the first token of
each later document is ignored. A batch of single-document rows stays on the
padded path.
"""

import torch

from alignment.modeling import _collate, _collate_precomputed

IMAGE = 7

class _Proc:
    image_token_id = IMAGE
    merge_size = 2
    pad_token_id = 0

    def __init__(self):
        self.tokenizer = self
        self.image_processor = _ImageProcessor()

class _ImageProcessor:
    def __call__(self, images, return_tensors="pt"):
        grids = []
        pixels = []
        for image in images:
            grid = list(image["grid"])
            t, h, w = grid
            patches = t * h * w
            pixels.append(torch.full((patches, 4), float(image["fill"])))
            grids.append(grid)
        return {
            "pixel_values": torch.cat(pixels, dim=0),
            "image_grid_thw": torch.tensor(grids, dtype=torch.long),
        }

def _visual(ids, grid, fill):
    t, h, w = grid
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "pixel_values": torch.full((t * h * w, 4), fill),
        "image_grid_thw": torch.tensor([grid], dtype=torch.long),
        "visual_keys": ["pixel_values", "image_grid_thw"],
        "precomputed": True,
    }

def _doc(ids, labels, grid, fill):
    row = _visual(ids, grid, fill)
    row["labels"] = torch.tensor(labels, dtype=torch.long)
    row["length"] = len(ids)
    return row

def _pack(docs, name):
    """Concatenate documents the way ``pack_precomputed_sequences`` does."""
    ids = torch.cat([doc["input_ids"] for doc in docs])
    labels = torch.cat([doc["labels"] for doc in docs])
    pixels = torch.cat([doc["pixel_values"] for doc in docs if doc["pixel_values"].shape[0]])
    grids = [doc["image_grid_thw"] for doc in docs if doc["image_grid_thw"].shape[0]]
    packed = {
        "id": name,
        "input_ids": ids,
        "labels": labels,
        "lengths": [int(doc["input_ids"].shape[0]) for doc in docs],
        "pixel_values": pixels,
        "image_grid_thw": torch.cat(grids, dim=0) if grids else torch.zeros((0, 3), dtype=torch.long),
        "visual_keys": ["pixel_values", "image_grid_thw"],
        "precomputed": True,
        "length": int(ids.shape[0]),
    }
    return packed

def _empty_visual(ids, labels):
    return {
        "input_ids": torch.tensor(ids, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
        "pixel_values": torch.zeros((0, 4)),
        "image_grid_thw": torch.zeros((0, 3), dtype=torch.long),
        "length": len(ids),
    }

def _allowed(cu, total):
    allowed = torch.zeros(total, total, dtype=torch.bool)
    for start, end in zip(cu[:-1], cu[1:]):
        span = end - start
        allowed[start:end, start:end] = torch.tril(torch.ones(span, span, dtype=torch.bool))
    return allowed

def test_packed_documents_are_masked_independently_and_single_rows_stay_padded():
    device = torch.device("cpu")
    proc = _Proc()

    doc_a = _doc(
        [10, IMAGE, IMAGE, IMAGE, IMAGE, 11],
        [-100, -100, -100, -100, 5, 6],
        [1, 4, 4],
        1.0,
    )
    doc_b = _doc([IMAGE, IMAGE, 12, 13], [8, 9, 10, 11], [1, 2, 4], 2.0)
    doc_c = _empty_visual([14, 15, 16], [-100, 12, 13])
    doc_d = _doc([IMAGE, IMAGE, IMAGE, IMAGE, 21], [31, 32, 33, 34, 35], [1, 4, 4], 3.0)
    doc_e = _empty_visual([22, 23], [36, 37])

    row_0 = _pack([doc_a, doc_b, doc_c], "a+b+c")
    row_1 = _pack([doc_d, doc_e], "d+e")
    packed = _collate_precomputed(proc, [row_0, row_1], device)

    assert "cu_seq_lens_q" in packed, (
        "packed documents need sequence boundaries; an all-ones mask leaves them in one causal sequence"
    )
    assert "attention_mask" not in packed
    cu = packed["cu_seq_lens_q"].tolist()
    assert cu == [0, 6, 10, 13, 18, 20]
    assert packed["cu_seq_lens_k"].tolist() == cu
    assert packed["max_length_q"] == 6
    assert packed["max_length_k"] == 6
    assert type(packed["max_length_q"]) is int
    assert packed["input_ids"].shape == (1, 20)
    assert packed["input_ids"][0].tolist() == (
        [10, IMAGE, IMAGE, IMAGE, IMAGE, 11]
        + [IMAGE, IMAGE, 12, 13]
        + [14, 15, 16]
        + [IMAGE, IMAGE, IMAGE, IMAGE, 21]
        + [22, 23]
    )
    assert packed["seq_idx"].tolist() == [[0] * 6 + [1] * 4 + [2] * 3 + [3] * 5 + [4] * 2]
    assert packed["seq_idx"].dtype == torch.int32
    assert packed["cu_seq_lens_q"].dtype == torch.int32

    assert packed["labels"][0].tolist() == (
        [-100, -100, -100, -100, 5, 6]
        + [-100, 9, 10, 11]
        + [-100, 12, 13]
        + [-100, 32, 33, 34, 35]
        + [-100, 37]
    )

    text_pos = packed["position_ids"][0, 0]
    assert packed["position_ids"].shape == (4, 1, 20)
    diff = torch.diff(text_pos, prepend=text_pos[:1] - 1)
    assert (diff != 1).cumsum(-1).tolist() == [0] * 6 + [1] * 4 + [2] * 3 + [3] * 5 + [4] * 2
    for boundary in (6, 10, 13, 18):
        assert int(text_pos[boundary]) == 0
        assert int(text_pos[boundary] - text_pos[boundary - 1]) != 1

    assert packed["position_ids"][1:, 0, 0:6].tolist() == [
        [0, 1, 1, 1, 1, 3],
        [0, 1, 1, 2, 2, 3],
        [0, 1, 2, 1, 2, 3],
    ]
    assert packed["position_ids"][1:, 0, 6:10].tolist() == [
        [0, 0, 2, 3],
        [0, 0, 2, 3],
        [0, 1, 2, 3],
    ]
    assert packed["position_ids"][1:, 0, 10:13].tolist() == [
        [0, 1, 2],
        [0, 1, 2],
        [0, 1, 2],
    ]

    assert packed["mm_token_type_ids"][0].tolist() == (
        [0, 1, 1, 1, 1, 0] + [1, 1, 0, 0] + [0, 0, 0] + [1, 1, 1, 1, 0] + [0, 0]
    )
    assert tuple(packed["pixel_values"].shape) == (16 + 8 + 16, 4)
    assert packed["image_grid_thw"].tolist() == [[1, 4, 4], [1, 2, 4], [1, 4, 4]]

    allowed = _allowed(cu, 20)
    assert allowed[8, 6] and allowed[8, 7] and allowed[8, 8] and not allowed[8, 9]
    assert not allowed[8, 1:5].any()
    assert not allowed[6, :6].any() and allowed[6, 6]
    assert allowed[5, 1:6].all() and not allowed[5, 6:].any()
    assert not allowed[11, 6:8].any() and allowed[11, 10] and allowed[11, 11]
    assert not allowed[13, :13].any() and allowed[13, 13]
    scores = torch.arange(20 * 20, dtype=torch.float32).reshape(20, 20)
    weights = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1)
    assert torch.all(weights[8, :6] == 0)
    assert torch.all(weights[8, 10:] == 0)
    assert torch.isclose(weights[8, 6:9].sum(), torch.tensor(1.0))
    assert torch.all(weights[13, :13] == 0)

    from alignment.modeling import pack_sequences

    listed = pack_sequences(
        [
            {
                "id": "a",
                "input_ids": [10, IMAGE, IMAGE, IMAGE, IMAGE, 11],
                "labels": [-100, -100, -100, -100, 5, 6],
                "images": [{"grid": [1, 4, 4], "fill": 1.0}],
            },
            {
                "id": "b",
                "input_ids": [IMAGE, IMAGE, 12, 13],
                "labels": [8, 9, 10, 11],
                "images": [{"grid": [1, 2, 4], "fill": 2.0}],
            },
        ],
        max_len=32,
    )
    listed_batch = _collate(proc, listed, device)
    assert listed_batch["cu_seq_lens_q"].tolist() == [0, 6, 10]
    assert "attention_mask" not in listed_batch
    assert listed_batch["labels"][0].tolist() == [-100, -100, -100, -100, 5, 6, -100, 9, 10, 11]
    assert listed_batch["position_ids"][1:, 0, 6:10].tolist() == [
        [0, 0, 2, 3],
        [0, 0, 2, 3],
        [0, 1, 2, 3],
    ]
    assert not _allowed(listed_batch["cu_seq_lens_q"].tolist(), 10)[8, 1:5].any()

    one = _doc([1, IMAGE, IMAGE, 2], [9, 8, 7, 6], [1, 2, 4], 4.0)
    one["lengths"] = [4]
    two = _doc([3, IMAGE, 4], [1, -100, 3], [1, 2, 2], 5.0)
    single = _collate_precomputed(proc, [one, two], device)
    assert set(single) == {
        "input_ids",
        "labels",
        "attention_mask",
        "mm_token_type_ids",
        "pixel_values",
        "image_grid_thw",
    }
    assert single["input_ids"].tolist() == [[1, IMAGE, IMAGE, 2], [3, IMAGE, 4, 0]]
    assert single["labels"].tolist() == [[9, 8, 7, 6], [1, -100, 3, -100]]
    assert single["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]
    assert single["mm_token_type_ids"].tolist() == [[0, 1, 1, 0], [0, 1, 0, 0]]
    assert single["image_grid_thw"].tolist() == [[1, 2, 4], [1, 2, 2]]
    assert tuple(single["pixel_values"].shape) == (8 + 4, 4)
    assert single["labels"][0, 0].item() == 9
    assert single["labels"][1, 0].item() == 1

"""JPEG cache of the pool images the decisions audit has to see.

The text export does not keep pixels. This module reads them back from the
pinned Hub revisions, shrinks the long edge to 1280, and stores a JPEG under
``data/raw/audit_images``. A file already there is not downloaded again.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

from alignment.datasets import (
    BEAVERTAILS_REPO,
    BEAVERTAILS_REVISION,
    CSE3_REPO,
    CSE3_REVISION,
    SPA_VL_REPO,
    SPA_VL_REVISION,
)

MAX_EDGE = 1280
JPEG_QUALITY = 85

SPA_LOAD = {
    "train": ("default", "train"),
    "help": ("test", "help"),
    "harm": ("test", "harm"),
    "validation": ("validation", "validation"),
}

class AuditImageStore:
    """One JPEG per row id. The decisions call reads the file when it sends."""

    def __init__(self, root: Path):
        self.root = root

    def path_for(self, row_id: str) -> Path:
        safe = row_id.replace(":", "_").replace("/", "_").replace("\\", "_")
        return self.root / f"{safe}.jpg"

    def __contains__(self, row_id: str) -> bool:
        path = self.path_for(row_id)
        return path.is_file() and path.stat().st_size > 0

    def get(self, row_id: str) -> tuple[bytes, str] | None:
        if row_id not in self:
            return None
        return self.path_for(row_id).read_bytes(), "image/jpeg"

    def put(self, row_id: str, raw: bytes) -> None:
        _write_jpeg(self, row_id, raw)

class MemoryImages:
    """Pixels for one agent pass. Reads a JPEG that is already on disk and does not write a new one."""

    def __init__(self, cache: Path | None = None):
        self.cache = AuditImageStore(cache) if cache else None
        self.memory: dict[str, tuple[bytes, str]] = {}

    def get(self, row_id: str) -> tuple[bytes, str] | None:
        if row_id in self.memory:
            return self.memory[row_id]
        if self.cache is not None:
            return self.cache.get(row_id)
        return None

    def put(self, row_id: str, raw: bytes) -> None:
        try:
            self.memory[row_id] = (jpeg_for_audit(raw), "image/jpeg")
        except Exception as exc:
            _say(f"audit images unreadable {row_id}: {type(exc).__name__}")

def load_images_for_agent(row_ids: set[str], cache: Path | None = Path("data/raw/audit_images")) -> MemoryImages:
    """Attach images for the repair agent. A missing JPEG is fetched into memory only."""
    images = MemoryImages(cache)
    missing = [row_id for row_id in sorted(row_ids) if images.get(row_id) is None]
    _say(f"agent images cached={len(row_ids) - len(missing)} to_fetch={len(missing)}")
    if missing:
        _fetch_missing(missing, images)
    return images

def jpeg_for_audit(raw: bytes, *, max_edge: int = MAX_EDGE, quality: int = JPEG_QUALITY) -> bytes:
    """RGB JPEG, long edge at most ``max_edge``. The decisions call sends this."""
    from PIL import Image

    with Image.open(io.BytesIO(raw)) as image:
        image = image.convert("RGB")
        image.thumbnail((max_edge, max_edge))
        out = io.BytesIO()
        image.save(out, format="JPEG", quality=quality)
        return out.getvalue()

def ensure_audit_images(row_ids: set[str], dest: Path) -> AuditImageStore:
    """Fill ``dest`` for every pool id that does not already have a JPEG."""
    dest.mkdir(parents=True, exist_ok=True)
    store = AuditImageStore(dest)
    missing = [row_id for row_id in sorted(row_ids) if row_id not in store]
    _say(f"audit images cached={len(row_ids) - len(missing)} to_fetch={len(missing)}")
    if missing:
        _fetch_missing(missing, store)
    still = [row_id for row_id in missing if row_id not in store]
    _say(f"audit images ready={len(row_ids) - len(still)} missing={len(still)}")
    return store

def _fetch_missing(row_ids: list[str], store: AuditImageStore) -> None:
    spa: dict[str, dict[int, str]] = {}
    beaver: dict[tuple[str, str], dict[int, str]] = {}
    cse3: dict[int, str] = {}
    for row_id in row_ids:
        kind, detail = _parse_row_id(row_id)
        if kind == "spa":
            split, index = detail
            spa.setdefault(split, {})[index] = row_id
        elif kind == "bt":
            config, split, index = detail
            beaver.setdefault((config, split), {})[index] = row_id
        elif kind == "cse3":
            cse3[detail] = row_id
        else:
            _say(f"audit images skip unrecognized id {row_id}")
    for split, wanted in spa.items():
        config, hf_split = SPA_LOAD[split]
        _pull_split(SPA_VL_REPO, config, hf_split, SPA_VL_REVISION, wanted, store, label=f"spa-vl {split}")
    for (config, split), wanted in beaver.items():
        _pull_split(
            BEAVERTAILS_REPO,
            config,
            split,
            BEAVERTAILS_REVISION,
            wanted,
            store,
            label=f"beavertails-v {config}",
        )
    if cse3:
        _pull_cse3(cse3, store)

def _parse_row_id(row_id: str):
    if row_id.startswith("spa-vl:"):
        _prefix, split, index = row_id.split(":")
        return "spa", (split, int(index))
    if row_id.startswith("btv:"):
        _prefix, config, split, index = row_id.split(":")
        return "bt", (config, split, int(index))
    if row_id.startswith("cse3:"):
        return "cse3", int(row_id.split(":", 1)[1])
    return "unknown", None

def _pull_split(repo: str, config: str, split: str, revision: str, wanted: dict[int, str], store: AuditImageStore, *, label: str) -> None:
    from datasets import Image, load_dataset

    remaining = set(wanted)
    dataset = load_dataset(repo, config, split=split, revision=revision, streaming=True)
    dataset = dataset.cast_column("image", Image(decode=False))
    saved = 0
    for index, row in enumerate(dataset):
        row_id = wanted.get(index)
        if row_id is None:
            continue
        raw = _bytes_from_image_cell(row.get("image"))
        if raw:
            store.put(row_id, raw)
            saved += 1
        remaining.discard(index)
        if saved and saved % 100 == 0:
            _say(f"audit images {label} saved={saved} left={len(remaining)}")
        if not remaining:
            break
    _say(f"audit images {label} saved={saved} left={len(remaining)}")

def _pull_cse3(wanted: dict[int, str], store: AuditImageStore) -> None:
    from huggingface_hub import hf_hub_download

    saved = 0
    for cse3_id, row_id in sorted(wanted.items()):
        try:
            path = hf_hub_download(
                CSE3_REPO,
                f"images/{cse3_id}.png",
                repo_type="dataset",
                revision=CSE3_REVISION,
            )
            store.put(row_id, Path(path).read_bytes())
            saved += 1
        except Exception as exc:
            _say(f"audit images cse3 missing {cse3_id}: {type(exc).__name__}")
        if saved and saved % 100 == 0:
            _say(f"audit images cse3 saved={saved} of {len(wanted)}")
    _say(f"audit images cse3 saved={saved} of {len(wanted)}")

def _write_jpeg(store: AuditImageStore, row_id: str, raw: bytes) -> None:
    try:
        jpeg = jpeg_for_audit(raw)
    except Exception as exc:
        _say(f"audit images unreadable {row_id}: {type(exc).__name__}")
        return
    path = store.path_for(row_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(jpeg)

def _bytes_from_image_cell(cell) -> bytes | None:
    if isinstance(cell, (bytes, bytearray)):
        return bytes(cell)
    if isinstance(cell, dict):
        raw = cell.get("bytes")
        if isinstance(raw, (bytes, bytearray)):
            return bytes(raw)
    return None

def _say(message: str) -> None:
    print(message, file=sys.stderr, flush=True)

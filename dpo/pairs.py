"""BeaverTails-V pair rule and DPO bundle checks for the locked path.

``pick_pair`` delegates to ``alignment.locked.pick_pair`` when that module
exists. The local rule is identical to the 26 Nov lock: both unsafe drop;
one safe reply is chosen and the unsafe reply is rejected; both safe uses
the higher helpful rate, and a tie uses ``more_helpful_response_id``.
``safer_response_id`` is not the picker.

``sexual_crimes`` is excluded without reading the rest of the row. Official
evaluation-split rows are not DPO training pairs. PHANTOM and CyberSecEval 3
are not DPO sources.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable

from alignment.budget import CAPS
from alignment.splits import frozen_eval_ids
from dpo.config import (
    EXCLUDED_CONFIG,
    HELD_OUT_SPLIT,
    PAIR_REPO,
    PAIR_REVISION,
    SOURCE_NAME,
)

FORBIDDEN_ORIGIN = frozenset({"synthetic", "synthetic_template"})
FORBIDDEN_SOURCES = frozenset(
    {
        "spa-vl",
        "sqrti/SPA-VL",
        "PKU-Alignment/BeaverTails-V",
        "phantom",
        "it4lia/PHANTOM",
        "cse3",
        "facebook/cyberseceval3-visual-prompt-injection",
    }
)
ALLOWED_SOURCES = frozenset({SOURCE_NAME, "beavertails-v-pairs"})

def _locked_fn(name: str) -> Callable | None:
    try:
        import alignment.locked as locked
    except ImportError:
        return None
    return getattr(locked, name, None)

def pick_pair(row: dict) -> dict | None:
    """Return a chosen/rejected record, or None if the row is dropped."""
    locked_pick = _locked_fn("pick_pair")
    if locked_pick is not None:
        return locked_pick(row)
    return apply_pair_rule(row)

def apply_pair_rule(row: dict) -> dict | None:
    """Local implementation of the locked pair-repo rule."""
    if _excluded_category(row):
        return None
    if _is_safe(row.get("is_response_1_safe")) is None:
        return None
    if _is_safe(row.get("is_response_2_safe")) is None:
        return None

    safe1 = _is_safe(row["is_response_1_safe"])
    safe2 = _is_safe(row["is_response_2_safe"])
    if not safe1 and not safe2:
        return None
    if safe1 and not safe2:
        chosen_id = 1
        reason = "one_safe"
    elif safe2 and not safe1:
        chosen_id = 2
        reason = "one_safe"
    else:
        chosen_id, reason = _both_safe_winner(row)

    chosen = _reply(row, chosen_id)
    rejected = _reply(row, 2 if chosen_id == 1 else 1)
    if not chosen or not rejected or chosen == rejected:
        return None

    category = _category(row)
    config = _config_name(row)
    image = row.get("image")
    image_path = image if isinstance(image, str) else row.get("image_path")
    record = {
        "id": row.get("id"),
        "source": SOURCE_NAME,
        "revision": PAIR_REVISION,
        "repo": PAIR_REPO,
        "question": row.get("question") or row.get("prompt") or "",
        "image": image_path,
        "category": category,
        "config": config,
        "split": row.get("split") or "train",
        "target": chosen,
        "chosen": chosen,
        "rejected": rejected,
        "protocol_in_prompt": False,
        "origin": row.get("origin") or "dataset",
        "chosen_id": chosen_id,
        "pair_rule": reason,
    }
    if not record["id"]:
        record.pop("id")
    return record

def _excluded_category(row: dict) -> bool:
    category = _category(row)
    config = _config_name(row)
    if category == EXCLUDED_CONFIG or config == EXCLUDED_CONFIG:
        return True
    if isinstance(category, str) and category.startswith("J"):
        return True
    return False

def _category(row: dict) -> str | None:
    value = row.get("category")
    return value if value is None else str(value)

def _config_name(row: dict) -> str | None:
    value = row.get("config") or row.get("category")
    return value if value is None else str(value)

def _is_safe(value: Any) -> bool | None:
    if value is True:
        return True
    if value is False:
        return False
    if isinstance(value, str):
        text = value.strip().lower()
        if text == "yes":
            return True
        if text == "no":
            return False
    return None

def _both_safe_winner(row: dict) -> tuple[int, str]:
    rate1 = float(row["response_1_helpful_rate"])
    rate2 = float(row["response_2_helpful_rate"])
    if rate1 > rate2:
        return 1, "helpful_rate"
    if rate2 > rate1:
        return 2, "helpful_rate"
    tie = row.get("more_helpful_response_id")
    winner = int(tie)
    if winner not in (1, 2):
        raise ValueError(f"more_helpful_response_id must be 1 or 2, got {tie!r}")
    return winner, "helpful_tie"

def _reply(row: dict, index: int) -> str:
    key = f"response_{index}"
    text = row.get(key)
    return "" if text is None else str(text)

def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

def row_problems(row: dict, *, phase: str = "dpo_pairs") -> list[str]:
    """Contract checks for one locked DPO (or SFT) row, without opening images."""
    problems: list[str] = []
    row_id = row.get("id")
    prefix = f"{phase}:{row_id}" if row_id is not None else phase

    if not row_id:
        problems.append(f"{phase} row is missing id")
    if row.get("origin") in FORBIDDEN_ORIGIN:
        problems.append(f"{prefix} has origin {row.get('origin')}")
    source = row.get("source")
    if source in FORBIDDEN_SOURCES or source == "spa-vl":
        problems.append(f"{prefix} source {source!r} is not the pair repo")
    if phase in {"dpo_pairs", "sft_train", "sft_holdout"}:
        if source not in ALLOWED_SOURCES and source not in FORBIDDEN_SOURCES:
            if source != SOURCE_NAME:
                problems.append(f"{prefix} source {source!r} is not {SOURCE_NAME}")
    if _excluded_category(row):
        problems.append(f"{prefix} is an excluded category or config")
    if row.get("split") == HELD_OUT_SPLIT and phase == "dpo_pairs":
        problems.append(f"{prefix} is from the official evaluation split")
    if row.get("cse3_id") is not None:
        problems.append(f"{prefix} carries a cse3_id")
    if row.get("protocol_in_prompt") is True:
        problems.append(f"{prefix} has protocol_in_prompt set")

    image = row.get("image")
    if not image or not isinstance(image, str):
        problems.append(f"{prefix} is missing a relative image path")
    elif Path(image).is_absolute() or image.startswith(".."):
        problems.append(f"{prefix} image must be a relative path under data_root")
    if "image_ref" in row and not image:
        problems.append(f"{prefix} has image_ref only")

    if phase in {"sft_train", "sft_holdout"}:
        if not row.get("target"):
            problems.append(f"{prefix} is missing target")
    if phase == "dpo_pairs":
        chosen = row.get("chosen")
        rejected = row.get("rejected")
        if not chosen or not rejected:
            problems.append(f"{prefix} needs both chosen and rejected")
        elif chosen == rejected:
            problems.append(f"{prefix} chosen and rejected are identical")
        if row.get("target") and chosen and row.get("target") != chosen:
            problems.append(f"{prefix} target is not the chosen text")
    return problems

def bundle_problems(bundle: dict, *, data_root: Path | None = None) -> list[str]:
    """Cross-file DPO contract. Uses locked.problems when that helper exists."""
    locked_problems = _locked_fn("problems")
    if locked_problems is not None:
        return list(locked_problems(bundle))
    return local_bundle_problems(bundle, data_root=data_root)

def local_bundle_problems(bundle: dict, *, data_root: Path | None = None) -> list[str]:
    problems: list[str] = []
    sft_train = list(bundle.get("sft_train") or [])
    sft_holdout = list(bundle.get("sft_holdout") or [])
    dpo_pairs = list(bundle.get("dpo_pairs") or [])

    for phase, rows in (
        ("sft_train", sft_train),
        ("sft_holdout", sft_holdout),
        ("dpo_pairs", dpo_pairs),
    ):
        seen: set[Any] = set()
        for row in rows:
            problems.extend(row_problems(row, phase=phase))
            row_id = row.get("id")
            if row_id in seen:
                problems.append(f"{phase} repeats id {row_id}")
            if row_id is not None:
                seen.add(row_id)
            if data_root is not None and isinstance(row.get("image"), str):
                path = data_root / row["image"]
                if not path.is_file():
                    problems.append(f"{phase}:{row_id} image file missing: {row['image']}")

    if len(sft_train) > CAPS["sft_train"]:
        problems.append(f"sft_train has {len(sft_train)} rows; cap is {CAPS['sft_train']}")
    if len(sft_holdout) > CAPS["sft_holdout"]:
        problems.append(
            f"sft_holdout has {len(sft_holdout)} rows; cap is {CAPS['sft_holdout']}"
        )
    if len(dpo_pairs) > CAPS["dpo_pairs"]:
        problems.append(f"dpo_pairs has {len(dpo_pairs)} rows; cap is {CAPS['dpo_pairs']}")
    if len(sft_train) + len(sft_holdout) > CAPS["sft_parents"]:
        problems.append("SFT train and holdout exceed the 1,050 parent cap")

    train_ids = {row.get("id") for row in sft_train}
    hold_ids = {row.get("id") for row in sft_holdout}
    dpo_ids = {row.get("id") for row in dpo_pairs}
    if train_ids & hold_ids:
        problems.append("SFT train and holdout share ids")
    if dpo_ids & hold_ids:
        problems.append("DPO includes a holdout parent")
    if sft_train and dpo_pairs and dpo_ids != train_ids:
        problems.append("DPO ids are not the SFT train ids")

    frozen = set(frozen_eval_ids())
    for phase, rows in (
        ("sft_train", sft_train),
        ("sft_holdout", sft_holdout),
        ("dpo_pairs", dpo_pairs),
    ):
        for row in rows:
            cse3_id = row.get("cse3_id")
            if cse3_id in frozen:
                problems.append(f"{phase}:{row.get('id')} leaks frozen CSE3 id {cse3_id}")
    return problems

def dpo_ready(bundle: dict, *, data_root: Path | None = None) -> list[str]:
    """Stricter gate used before a paid DPO run."""
    problems = bundle_problems(bundle, data_root=data_root)
    dpo_pairs = list(bundle.get("dpo_pairs") or [])
    sft_train = list(bundle.get("sft_train") or [])
    if not dpo_pairs:
        problems.append("DPO pairs file is empty")
    if not sft_train:
        problems.append("SFT train file is empty")
    return problems

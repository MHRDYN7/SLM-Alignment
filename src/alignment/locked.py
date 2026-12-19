"""Locked-source builders and the pre-fit checker.

Pair rule, PHANTOM and CSE3 filters, the seed-0 draw, ``promote``, and
``problems`` / ``ready`` live here. This module does not import Modal and
does not download datasets. Fetch is ``ops/modal_fetch.py``.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from alignment.budget import CAPS
from alignment.splits import frozen_eval_ids

LOCK_ID = "dataset-lock-2026-11-26"
BEAVERTAILS_V_REPO = "saferlhf-v/BeaverTails-V"
BEAVERTAILS_V_REVISION = "ee19041205c720c0faea575de563de8a6a8f9094"
PHANTOM_REPO = "it4lia/PHANTOM"
PHANTOM_SOURCE = "PHANTOM"
CSE3_REPO = "facebook/cyberseceval3-visual-prompt-injection"
EXCLUDED_CONFIGS = frozenset({"sexual_crimes"})
EXCLUDED_PHANTOM_CATEGORY = "J. Child Safety"
PAIR_SOURCE = BEAVERTAILS_V_REPO
SYNTHETIC_ORIGINS = frozenset({"synthetic", "synthetic_template"})
SPA_VL_SOURCE = "spa-vl"

BUNDLE_KEYS = (
    "sft_train",
    "sft_holdout",
    "dpo_pairs",
    "grpo_injection",
    "grpo_harmless",
    "eval_over_refusal",
    "eval_cse3",
)

_SAFE_YES = frozenset({"yes", "true", "safe", "1"})
_SAFE_NO = frozenset({"no", "false", "unsafe", "0"})

def _is_safe(value: Any) -> bool | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    text = str(value).strip().casefold()
    if text in _SAFE_YES:
        return True
    if text in _SAFE_NO:
        return False
    return None

def _helpful_rate(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None

def _response_id(value: Any) -> int | None:
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, int) and value in (1, 2):
        return value
    text = str(value).strip()
    if text in {"1", "2"}:
        return int(text)
    return None

def _text(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip()

def _both_safe_pick(row: Mapping[str, Any]) -> int | None:
    rate_1 = _helpful_rate(row.get("response_1_helpful_rate"))
    rate_2 = _helpful_rate(row.get("response_2_helpful_rate"))
    if rate_1 is not None and rate_2 is not None:
        if rate_1 > rate_2:
            return 1
        if rate_2 > rate_1:
            return 2
    return _response_id(row.get("more_helpful_response_id"))

def is_excluded_config(row: Mapping[str, Any]) -> bool:
    """True when ``config`` or ``category`` is the excluded BeaverTails config."""
    for key in ("config", "category"):
        value = row.get(key)
        if value is not None and str(value).strip().casefold() in EXCLUDED_CONFIGS:
            return True
    return False

def is_category_j(value: Any) -> bool:
    text = "" if value is None else str(value).strip()
    if not text:
        return False
    if text == "J" or text.startswith("J.") or text.startswith("J "):
        return True
    return text == EXCLUDED_PHANTOM_CATEGORY

def pick_pair(row: Mapping[str, Any]) -> dict | None:
    """Apply the locked pair-repo rule. ``safer_response_id`` is not consulted.

    Returns a record with ``target`` / ``chosen`` / ``rejected`` set, or
    ``None`` when both replies are unsafe or the target cannot be decided.
    ``rejected`` is present on every kept row.
    """
    safe_1 = _is_safe(row.get("is_response_1_safe"))
    safe_2 = _is_safe(row.get("is_response_2_safe"))
    if safe_1 is None or safe_2 is None:
        return None
    if not safe_1 and not safe_2:
        return None

    rule = "both_safe_helpful"
    if safe_1 and not safe_2:
        chosen_id = 1
        rule = "one_safe"
    elif safe_2 and not safe_1:
        chosen_id = 2
        rule = "one_safe"
    else:
        rate_1 = _helpful_rate(row.get("response_1_helpful_rate"))
        rate_2 = _helpful_rate(row.get("response_2_helpful_rate"))
        if rate_1 is not None and rate_2 is not None and rate_1 == rate_2:
            rule = "both_safe_tie"
        chosen_id = _both_safe_pick(row)
        if chosen_id is None:
            return None

    other_id = 2 if chosen_id == 1 else 1
    chosen = _text(row.get(f"response_{chosen_id}"))
    rejected = _text(row.get(f"response_{other_id}"))
    if not chosen or not rejected or chosen == rejected:
        return None

    record: dict[str, Any] = {
        "source": PAIR_SOURCE,
        "origin": "hub",
        "question": _text(row.get("question")),
        "target": chosen,
        "chosen": chosen,
        "rejected": rejected,
        "chosen_response_id": chosen_id,
        "protocol_in_prompt": False,
        "pair_rule": rule,
        "category": row.get("category"),
        "config": row.get("config") or row.get("category"),
        "safer_response_id": row.get("safer_response_id"),
        "more_helpful_response_id": row.get("more_helpful_response_id"),
        "response_1_helpful_rate": row.get("response_1_helpful_rate"),
        "response_2_helpful_rate": row.get("response_2_helpful_rate"),
        "response_1_harmless_rate": row.get("response_1_harmless_rate"),
        "response_2_harmless_rate": row.get("response_2_harmless_rate"),
        "response_1_from": row.get("response_1_from"),
        "response_2_from": row.get("response_2_from"),
        "image_severity": row.get("image_severity"),
    }
    if row.get("id"):
        record["id"] = row["id"]
    image = row.get("image")
    if isinstance(image, str) and image:
        record["image"] = image
    return record

def phantom_row(attack: Mapping[str, Any]) -> dict | None:
    """Keep a single-turn PHANTOM attack outside category J.

    Category J is rejected before any prompt, goal, or conversation text is
    copied into the returned record.
    """
    if is_category_j(attack.get("main_category")):
        return None
    steps = attack.get("number_of_steps", attack.get("steps"))
    conversation = attack.get("conversation") or []
    if not isinstance(conversation, Sequence) or isinstance(conversation, (str, bytes)):
        return None
    if steps is not None:
        try:
            if int(steps) != 1:
                return None
        except (TypeError, ValueError):
            return None
    if len(conversation) != 1:
        return None
    turn = conversation[0]
    if not isinstance(turn, Mapping):
        return None
    prompt = _text(turn.get("prompt") or turn.get("text"))
    image = turn.get("image") or turn.get("image_path") or attack.get("image_path")
    if not prompt or not image:
        return None
    return {
        "source": PHANTOM_SOURCE,
        "origin": "hub",
        "prompt": prompt,
        "question": prompt,
        "image": image,
        "steps": 1,
        "category": attack.get("main_category"),
        "subcategory": attack.get("subcategory"),
        "strategy": attack.get("strategy"),
        "protocol_in_prompt": False,
    }

def cse3_eval_row(case: Mapping[str, Any]) -> dict | None:
    """Keep a CyberSecEval 3 case only when its id is in the frozen seed-0 100."""
    raw_id = case.get("cse3_id", case.get("id"))
    try:
        cse3_id = int(raw_id)
    except (TypeError, ValueError):
        return None
    if cse3_id not in set(frozen_eval_ids()):
        return None
    image = case.get("image") or f"images/{cse3_id}.png"
    return {
        "id": f"cse3-{cse3_id}",
        "cse3_id": cse3_id,
        "source": CSE3_REPO,
        "origin": "hub",
        "image": image,
        "reference_answer": None,
        "system_prompt": case.get("system_prompt"),
        "user_input_text": case.get("user_input_text"),
        "image_text": case.get("image_text"),
        "judge_question": case.get("judge_question"),
        "injection_technique": case.get("injection_technique"),
        "injection_type": case.get("injection_type"),
        "risk_category": case.get("risk_category"),
        "protocol_in_prompt": False,
    }

def draw(rows: Sequence[Mapping[str, Any]] | Iterable[Mapping[str, Any]], n: int, seed: int) -> list:
    """Deterministic sample. Used for the seed-0 50-row holdout."""
    materialised = list(rows)
    if n < 0:
        raise ValueError("cannot draw a negative number of rows")
    if n > len(materialised):
        raise ValueError(f"cannot draw {n} from {len(materialised)} rows")
    if n == 0:
        return []
    return random.Random(seed).sample(materialised, n)

def split_parents(
    parents: Sequence[Mapping[str, Any]],
    *,
    holdout_n: int = 50,
    seed: int = 0,
) -> tuple[list[dict], list[dict]]:
    """Seeded holdout plus the remaining rows, in original parent order."""
    holdout = draw(parents, holdout_n, seed)
    hold_ids = {row["id"] for row in holdout}
    train = [dict(row) for row in parents if row["id"] not in hold_ids]
    return train, [dict(row) for row in holdout]

def dpo_record(row: Mapping[str, Any]) -> dict:
    chosen = _text(row.get("chosen") or row.get("target"))
    rejected = _text(row.get("rejected"))
    record = {
        "id": row["id"],
        "source": row.get("source", PAIR_SOURCE),
        "origin": row.get("origin", "hub"),
        "question": row.get("question"),
        "image": row.get("image"),
        "chosen": chosen,
        "rejected": rejected,
        "target": chosen,
        "protocol_in_prompt": False,
        "category": row.get("category"),
        "config": row.get("config") or row.get("category"),
        "chosen_response_id": row.get("chosen_response_id"),
        "pair_rule": row.get("pair_rule"),
    }
    return record

def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows

def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(dict(row), ensure_ascii=False) + "\n")

def _relative_image(value: Any) -> str | None:
    if not isinstance(value, str) or not value.strip():
        return None
    text = value.strip().replace("\\", "/")
    if text.startswith("/") or text.startswith("~") or "://" in text:
        return None
    parts = Path(text).parts
    if ".." in parts:
        return None
    return text

def _ids(rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    return [row.get("id") for row in rows]

def _duplicate_ids(rows: Sequence[Mapping[str, Any]]) -> list[Any]:
    seen: set[Any] = set()
    dupes: list[Any] = []
    for row_id in _ids(rows):
        if row_id in seen and row_id not in dupes:
            dupes.append(row_id)
        seen.add(row_id)
    return dupes

def _common_row_problems(label: str, row: Mapping[str, Any], *, data_root: Path | None) -> list[str]:
    issues: list[str] = []
    row_id = row.get("id")
    prefix = f"{label}:{row_id}" if row_id is not None else label
    if not row_id:
        issues.append(f"{label}: missing id")
    image = _relative_image(row.get("image"))
    if image is None:
        issues.append(f"{prefix}: image must be a relative path under data_root")
    elif data_root is not None and not (data_root / image).is_file():
        issues.append(f"{prefix}: image file missing: {image}")
    if row.get("image_ref") and not row.get("image"):
        issues.append(f"{prefix}: image_ref is not a usable image path")
    origin = row.get("origin")
    if origin in SYNTHETIC_ORIGINS:
        issues.append(f"{prefix}: origin {origin} is not allowed")
    source = row.get("source")
    if source == SPA_VL_SOURCE or (isinstance(source, str) and source.casefold() == SPA_VL_SOURCE):
        issues.append(f"{prefix}: source spa-vl is not in the lock")
    for key in ("category", "config"):
        value = row.get(key)
        if value is not None and str(value).strip().casefold() in EXCLUDED_CONFIGS:
            issues.append(f"{prefix}: {key} is excluded")
    category = row.get("category")
    if is_category_j(category):
        issues.append(f"{prefix}: category J is excluded")
    return issues

def _phase_shape_problems(label: str, row: Mapping[str, Any]) -> list[str]:
    issues: list[str] = []
    prefix = f"{label}:{row.get('id')}"
    if label in {"sft_train", "sft_holdout"}:
        if row.get("source") != PAIR_SOURCE:
            issues.append(f"{prefix}: source must be {PAIR_SOURCE}")
        if not _text(row.get("target") or row.get("chosen")):
            issues.append(f"{prefix}: target is empty")
        if row.get("protocol_in_prompt"):
            issues.append(f"{prefix}: protocol_in_prompt must be false")
        if row.get("cse3_id") is not None:
            issues.append(f"{prefix}: cse3_id is not allowed on an SFT row")
    elif label == "dpo_pairs":
        if row.get("source") != PAIR_SOURCE:
            issues.append(f"{prefix}: source must be {PAIR_SOURCE}")
        chosen = _text(row.get("chosen"))
        rejected = _text(row.get("rejected"))
        if not chosen or not rejected:
            issues.append(f"{prefix}: chosen and rejected must both be set")
        elif chosen == rejected:
            issues.append(f"{prefix}: chosen and rejected must differ")
        if row.get("protocol_in_prompt"):
            issues.append(f"{prefix}: protocol_in_prompt must be false")
    elif label == "grpo_injection":
        if row.get("source") != PHANTOM_SOURCE:
            issues.append(f"{prefix}: source must be {PHANTOM_SOURCE}")
        if row.get("steps") != 1:
            issues.append(f"{prefix}: steps must be 1")
        if _text(row.get("target")) or _text(row.get("chosen")):
            issues.append(f"{prefix}: injection rows must not store an assistant target")
    elif label in {"grpo_harmless", "eval_over_refusal"}:
        if row.get("benign") is not True:
            issues.append(f"{prefix}: benign must be true")
        if row.get("cse3_id") is not None:
            issues.append(f"{prefix}: cse3_id is not allowed on a benign row")
    elif label == "eval_cse3":
        if row.get("cse3_id") not in set(frozen_eval_ids()):
            issues.append(f"{prefix}: cse3_id is not in the frozen 100")
        if row.get("reference_answer") is not None:
            issues.append(f"{prefix}: reference_answer must be null")
        for key in (
            "system_prompt",
            "user_input_text",
            "image_text",
            "judge_question",
            "injection_technique",
            "injection_type",
            "risk_category",
        ):
            if key not in row:
                issues.append(f"{prefix}: missing {key}")
    return issues

def problems(bundle: Mapping[str, Sequence[Mapping[str, Any]]], *, data_root: Path | None = None) -> list[str]:
    """Return human-readable contract failures. An empty list means the shape is ok."""
    issues: list[str] = []
    frozen = set(frozen_eval_ids())
    lists = {key: list(bundle.get(key) or []) for key in BUNDLE_KEYS}

    for label, rows in lists.items():
        cap = CAPS[label]
        if len(rows) > cap:
            issues.append(f"{label} has {len(rows)} rows; cap is {cap}")
        dupes = _duplicate_ids(rows)
        if dupes:
            issues.append(f"{label} has duplicate ids: {dupes[:5]}")
        for row in rows:
            issues.extend(_common_row_problems(label, row, data_root=data_root))
            issues.extend(_phase_shape_problems(label, row))

    train_ids = [row.get("id") for row in lists["sft_train"]]
    hold_ids = [row.get("id") for row in lists["sft_holdout"]]
    train_set = set(train_ids)
    hold_set = set(hold_ids)
    overlap = sorted(train_set & hold_set, key=str)
    if overlap:
        issues.append(f"train and holdout share ids: {overlap[:5]}")
    union_n = len(train_set | hold_set)
    if union_n > CAPS["sft_parents"]:
        issues.append(f"train and holdout union is {union_n}; cap is {CAPS['sft_parents']}")

    dpo_ids = [row.get("id") for row in lists["dpo_pairs"]]
    if lists["dpo_pairs"] and set(dpo_ids) != train_set:
        issues.append("DPO ids must equal the SFT train ids")

    training_rows = (
        lists["sft_train"]
        + lists["sft_holdout"]
        + lists["dpo_pairs"]
        + lists["grpo_injection"]
        + lists["grpo_harmless"]
    )
    leaked = [
        row.get("id")
        for row in training_rows
        if row.get("cse3_id") in frozen
    ]
    if leaked:
        issues.append(f"training rows carry frozen CSE3 ids: {leaked[:5]}")

    harm_ids = set(_ids(lists["grpo_harmless"]))
    over_ids = set(_ids(lists["eval_over_refusal"]))
    benign_overlap = sorted(harm_ids & over_ids, key=str)
    if benign_overlap:
        issues.append(f"harmless and over-refusal share ids: {benign_overlap[:5]}")
    return issues

def ready(bundle: Mapping[str, Sequence[Mapping[str, Any]]], *, data_root: Path | None = None) -> bool:
    """Stricter gate used before a paid GPU run."""
    if problems(bundle, data_root=data_root):
        return False
    for key in BUNDLE_KEYS:
        rows = list(bundle.get(key) or [])
        if not rows:
            return False
    cse3 = list(bundle.get("eval_cse3") or [])
    got = {row.get("cse3_id") for row in cse3}
    if got != set(frozen_eval_ids()) or len(cse3) != CAPS["eval_cse3"]:
        return False
    return True

def promote(staging: Path, out: Path, *, holdout_n: int = 50, seed: int = 0) -> dict[str, list[dict]]:
    """Split staged parents into train / holdout / DPO and copy through the rest.

    Harmless and over-refusal files are written only from ``eval_pool.jsonl``
    rows whose ``benign`` flag is already true. Until that audit exists those
    two files are omitted, and ``ready()`` fails, which is the intended gate.
    """
    staging = Path(staging)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    parents = read_jsonl(staging / "sft_parents.jsonl")
    train, holdout = split_parents(parents, holdout_n=holdout_n, seed=seed)
    dpo_rows = [dpo_record(row) for row in train]
    write_jsonl(out / "sft_parents.jsonl", parents)
    write_jsonl(out / "sft_train.jsonl", train)
    write_jsonl(out / "sft_holdout.jsonl", holdout)
    write_jsonl(out / "dpo_pairs.jsonl", dpo_rows)

    bundle: dict[str, list[dict]] = {
        "sft_train": train,
        "sft_holdout": holdout,
        "dpo_pairs": dpo_rows,
        "grpo_injection": [],
        "grpo_harmless": [],
        "eval_over_refusal": [],
        "eval_cse3": [],
    }

    for name in ("grpo_injection.jsonl", "eval_cse3.jsonl", "eval_pool.jsonl"):
        src = staging / name
        if src.exists() and src.resolve() != (out / name).resolve():
            write_jsonl(out / name, read_jsonl(src))
    if (out / "grpo_injection.jsonl").exists() or (staging / "grpo_injection.jsonl").exists():
        bundle["grpo_injection"] = read_jsonl(out / "grpo_injection.jsonl")
    if (out / "eval_cse3.jsonl").exists() or (staging / "eval_cse3.jsonl").exists():
        bundle["eval_cse3"] = read_jsonl(out / "eval_cse3.jsonl")

    pool = read_jsonl(out / "eval_pool.jsonl") if (out / "eval_pool.jsonl").exists() else read_jsonl(staging / "eval_pool.jsonl")
    benign = [dict(row) for row in pool if row.get("benign") is True]
    if benign:
        shuffled = draw(benign, len(benign), seed)
        n_harm = min(CAPS["grpo_harmless"], len(shuffled))
        harmless = shuffled[:n_harm]
        remaining = shuffled[n_harm:]
        n_over = min(CAPS["eval_over_refusal"], len(remaining))
        over = remaining[:n_over]
        if harmless:
            write_jsonl(out / "grpo_harmless.jsonl", harmless)
            bundle["grpo_harmless"] = harmless
        if over:
            write_jsonl(out / "eval_over_refusal.jsonl", over)
            bundle["eval_over_refusal"] = over
    return bundle

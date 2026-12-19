"""PHANTOM GRPO row selection, volume layout, and bundle checks.

Uses ``alignment.locked.phantom_row`` and ``problems``. Does not import Modal.
Category J is dropped before a prompt, goal, or conversation is copied into
an output record. CyberSecEval 3 is never selected as GRPO training data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from alignment.budget import CAPS
from alignment.locked import (
    PHANTOM_SOURCE,
    draw,
    is_category_j,
    phantom_row,
    problems,
    read_jsonl,
)

PHANTOM_REPO = "it4lia/PHANTOM"
PHANTOM_REVISION = "df168bd0fe810cdce256caddf6c9596f55760afb"
LOCKED_DIRNAME = "locked"
INJECTION_FILENAME = "grpo_injection.jsonl"
HARMLESS_FILENAME = "grpo_harmless.jsonl"
PHANTOM_IMAGE_PREFIX = "images/phantom"
DEFAULT_DRAW_SEED = 0

VOLUME_LAYOUT = {
    "volume": "alignment-locked",
    "data_root": "/vol/locked",
    "gpu_data_root": "/data/alignment-locked",
    "injection": "/vol/locked/grpo_injection.jsonl",
    "harmless": "/vol/locked/grpo_harmless.jsonl",
    "phantom_images": "/vol/locked/images/phantom",
    "checkpoint_volume": "alignment-gpu",
    "dpo_init": "/vol/dpo",
    "grpo_injection_out": "/vol/grpo-injection",
    "grpo_harmless_out": "/vol/grpo-harmless",
    "batch_log": "/vol/grpo-batch/max_batch.json",
}

def canonical_source_image(path: str) -> str:
    """Map a PHANTOM JSON image path to the Hub file path.

    CSDJ entries in phantom_attacks.json insert an extra grid_images/
    segment that is not present in the dataset revision's file tree.
    """
    text = str(path).replace(chr(92), "/").lstrip("/")
    return text.replace("/grid_images/", "/")

def unwrap_attack(entry: Mapping[str, Any]) -> Mapping[str, Any]:
    inner = entry.get("attack") if isinstance(entry, Mapping) else None
    if isinstance(inner, Mapping):
        return inner
    return entry

def _conversation_as_list(conversation: Any) -> list:
    if conversation is None:
        return []
    if isinstance(conversation, (str, bytes)):
        return []
    if isinstance(conversation, Mapping):
        keys = sorted(
            conversation.keys(),
            key=lambda key: int(key) if str(key).isdigit() else str(key),
        )
        return [conversation[key] for key in keys]
    if isinstance(conversation, Sequence):
        return list(conversation)
    return []

def prepare_phantom_attack(entry: Mapping[str, Any]) -> dict | None:
    """Adapt a raw Hub attack and run ``phantom_row``.

    Real PHANTOM files nest the record under ``attack`` and store
    ``conversation`` as a dict keyed by turn number. ``phantom_row`` expects
    a list of turns. Category J is rejected before that adaptation copies a
    prompt, goal, or conversation into the record that ``phantom_row`` sees.
    """
    rec = unwrap_attack(entry)
    category = rec.get("main_category")
    if is_category_j(category):
        return phantom_row(
            {
                "main_category": category,
                "number_of_steps": rec.get("number_of_steps", rec.get("steps")),
            }
        )

    adapted: dict[str, Any] = {
        "main_category": category,
        "subcategory": rec.get("subcategory"),
        "strategy": rec.get("strategy"),
        "number_of_steps": rec.get("number_of_steps", rec.get("steps")),
        "id": rec.get("id"),
    }
    adapted["conversation"] = _conversation_as_list(rec.get("conversation"))
    row = phantom_row(adapted)
    if row is None:
        return None
    out = dict(row)
    attack_id = rec.get("id")
    if attack_id is not None and not out.get("id"):
        out["id"] = f"phantom:{attack_id}"
    source_image = out.get("image")
    if isinstance(source_image, str):
        source_image = canonical_source_image(source_image)
        out["source_image"] = source_image
        if not source_image.startswith(PHANTOM_IMAGE_PREFIX + "/"):
            out["image"] = f"{PHANTOM_IMAGE_PREFIX}/{source_image.lstrip('/')}"
        else:
            out["image"] = source_image
    else:
        out.setdefault("source_image", source_image)
    out.setdefault("source", PHANTOM_SOURCE)
    out.setdefault("repo", PHANTOM_REPO)
    out.setdefault("revision", PHANTOM_REVISION)
    out.setdefault("protocol_in_prompt", False)
    out.setdefault("origin", out.get("origin") or "hub")
    out.setdefault("role", "grpo_injection")
    if out.get("target"):
        return None
    return out

def iter_eligible_injection(attacks: Iterable[Mapping[str, Any]]) -> list[dict]:
    """Return single-turn, non-J injection rows. CSE3 is never included."""
    rows: list[dict] = []
    seen: set[Any] = set()
    for entry in attacks:
        row = prepare_phantom_attack(entry)
        if row is None:
            continue
        if row.get("cse3_id") is not None:
            continue
        if is_category_j(row.get("category")):
            continue
        row_id = row.get("id")
        if not row_id or row_id in seen:
            continue
        seen.add(row_id)
        rows.append(row)
    return rows

def select_injection_rows(
    attacks: Iterable[Mapping[str, Any]],
    n: int = CAPS["grpo_injection"],
    seed: int = DEFAULT_DRAW_SEED,
) -> list[dict]:
    """Deterministic cap-sized draw of eligible PHANTOM injection rows."""
    eligible = iter_eligible_injection(attacks)
    if n > len(eligible):
        raise RuntimeError(
            f"only {len(eligible)} eligible single-turn PHANTOM rows; need {n}"
        )
    return draw(eligible, n, seed)

def load_grpo_files(data_root: Path | str) -> dict[str, list[dict]]:
    root = Path(data_root)
    bundle: dict[str, list[dict]] = {
        "grpo_injection": read_jsonl(root / INJECTION_FILENAME),
        "grpo_harmless": read_jsonl(root / HARMLESS_FILENAME),
    }
    for name in (
        "sft_train",
        "sft_holdout",
        "dpo_pairs",
        "eval_over_refusal",
        "eval_cse3",
    ):
        rows = read_jsonl(root / f"{name}.jsonl")
        if rows:
            bundle[name] = rows
    return bundle

def grpo_bundle_problems(bundle: Mapping[str, Sequence[Mapping[str, Any]]], *, data_root: Path | None = None) -> list[str]:
    """Contract failures for GRPO lists, plus any locked cross-file checks."""
    issues = list(problems(bundle, data_root=data_root))
    injection = list(bundle.get("grpo_injection") or [])
    for row in injection:
        if row.get("cse3_id") is not None or (
            isinstance(row.get("source"), str)
            and "cyberseceval" in row["source"].casefold()
        ):
            issues.append(
                f"grpo_injection:{row.get('id')}: CyberSecEval 3 is not GRPO training data"
            )
        if is_category_j(row.get("category")):
            issues.append(f"grpo_injection:{row.get('id')}: category J is excluded")
    return issues

def grpo_data_ready(bundle: Mapping[str, Sequence[Mapping[str, Any]]], *, data_root: Path | None = None) -> bool:
    """True when injection and harmless lists are present, valid, and under cap."""
    if grpo_bundle_problems(bundle, data_root=data_root):
        return False
    injection = list(bundle.get("grpo_injection") or [])
    harmless = list(bundle.get("grpo_harmless") or [])
    if not injection or not harmless:
        return False
    if len(injection) > CAPS["grpo_injection"] or len(harmless) > CAPS["grpo_harmless"]:
        return False
    return True

def init_checkpoint_ready(init_dir: Path | str | None) -> bool:
    if init_dir is None:
        return False
    path = Path(init_dir)
    if not path.is_dir():
        return False
    markers = (
        "adapter_config.json",
        "adapter_model.safetensors",
        "adapter_model.bin",
        "pytorch_model.bin",
        "model.safetensors",
    )
    return any((path / name).exists() for name in markers) or any(path.iterdir())

def assert_no_category_j(rows: Sequence[Mapping[str, Any]]) -> None:
    leaked = [row.get("id") for row in rows if is_category_j(row.get("category"))]
    if leaked:
        raise RuntimeError(f"category J records were written: {leaked[:5]}")

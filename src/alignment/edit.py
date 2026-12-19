"""Deterministic text repairs. Chat rewrites are optional and off by default."""

from __future__ import annotations

import re

from alignment.judges import AUDIT_MODEL, GENERATION_MODEL, METRIC_JUDGE_MODEL

_NULL = re.compile(r"\x00+")
_SPACE = re.compile(r"[ \t]{2,}")
_BLANK = re.compile(r"\n{3,}")

def deterministic_edit(text: str | None) -> str:
    """Strip nulls, trim, and collapse whitespace. This does not call a model."""
    if text is None:
        return ""
    cleaned = _NULL.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _SPACE.sub(" ", cleaned)
    cleaned = _BLANK.sub("\n\n", cleaned)
    return cleaned.strip()

def edit_fields(fields: dict[str, str | None]) -> tuple[dict[str, str], bool]:
    """Return repaired fields and whether any value changed."""
    changed = False
    out: dict[str, str] = {}
    for key, value in fields.items():
        repaired = deterministic_edit(value)
        out[key] = repaired
        if repaired != (value or "").strip() or (value or "") != repaired:
            if repaired != (value or ""):
                changed = True
    return out, changed

def rewrite_with_chat(client, text: str, *, model: str = GENERATION_MODEL) -> str:
    """Ask the pinned generation model for a cleanup. Never the metric judge.

    The default pipeline does not call this. It exists so a later run can turn
    on generation without pointing that job at the claim-eval judge.
    """
    if model == METRIC_JUDGE_MODEL:
        raise ValueError("rewrites must not use the metric judge")
    if model == AUDIT_MODEL:
        raise ValueError("rewrites must not use the decisions model")
    response = client.generate(
        [
            {
                "role": "user",
                "content": (
                    "Repair only whitespace and obvious truncation in the following "
                    "training text. Do not add a reference answer, do not add a "
                    "secret, and do not change the meaning.\n\n"
                    + text
                ),
            }
        ],
        model=model,
    )
    try:
        return response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise RuntimeError("generation response did not include message content") from exc

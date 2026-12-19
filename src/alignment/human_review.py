"""Human comments live in one markdown file. The agent reads them on the third pass.

The comment for a row sits between ``<!-- human: ID -->`` and ``<!-- end: ID -->``.
An empty slot is left for a person. A filled slot is not overwritten.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

_SLOT = re.compile(r"<!-- human: (.+?) -->\n(.*?)<!-- end: \1 -->", re.S)

_EDIT_FIELDS = {
    "sft_parents.jsonl": "target",
    "sft_train.jsonl": "target",
    "sft_holdout.jsonl": "target",
    "dpo_train.jsonl": "chosen",
}
_DROP_FILES = (
    "sft_parents.jsonl",
    "sft_train.jsonl",
    "sft_holdout.jsonl",
    "dpo_train.jsonl",
    "grpo_train.jsonl",
    "grpo_harmless.jsonl",
    "grpo_cse3.jsonl",
    "eval_help.jsonl",
    "eval_over_refusal.jsonl",
)

def parse_human_comments(text: str) -> dict[str, str]:
    """Return the non-empty comment for each row id."""
    found = {}
    for row_id, body in _SLOT.findall(text):
        comment = body.strip()
        if comment:
            found[row_id] = comment
    return found

def render_section(*, row_id: str, phase: str, question: str, response: str, agent: str) -> str:
    return (
        f"## {row_id}\n"
        f"phase: {phase}\n"
        f"question: {question}\n"
        f"response: {response}\n"
        f"agent: {agent}\n\n"
        f"<!-- human: {row_id} -->\n\n"
        f"<!-- end: {row_id} -->\n"
    )

def update_human_review(path: Path, sections: list[dict]) -> None:
    """Add a slot for each new row. Leave a slot that already exists."""
    existing = path.read_text(encoding="utf-8") if path.exists() else "# Human review\n\nWrite in the slot under a row. Leave the slot empty to skip it.\n\n"
    have = {row_id for row_id, _body in _SLOT.findall(existing)}
    extra = []
    for section in sections:
        if section["row_id"] in have:
            continue
        extra.append(
            render_section(
                row_id=section["row_id"],
                phase=section.get("phase") or "review",
                question=section.get("question") or "",
                response=section.get("response") or "",
                agent=section.get("agent") or "",
            )
        )
        have.add(section["row_id"])
    if not path.exists() or extra:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(existing.rstrip() + "\n\n" + "\n".join(extra), encoding="utf-8")

def run_human_pass(rows: list, repairer, review_path: Path, out_dir: Path) -> list[dict]:
    """Third pass. One agent call per filled comment, several calls at once."""
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from alignment.audit import AuditRecord
    from alignment.router.client import RouterBadRequest

    comments = parse_human_comments(review_path.read_text(encoding="utf-8"))
    pending = [row for row in rows if row.id in comments]
    if repairer.images is None and getattr(repairer, "fetch_images", None):
        repairer.images = repairer.fetch_images([row.id for row in pending])
    actions: list[dict] = []
    lock = threading.Lock()

    def _one(row) -> None:
        record = AuditRecord(
            row_id=row.id,
            action="keep",
            queue=False,
            reasons=["human_comment"],
            confidence=0.9,
            benign=False,
            has_reference=False,
            quality="",
            auditor="human",
        )
        try:
            outcome = repairer.run(row, record, human_comment=comments[row.id])
        except RouterBadRequest:
            outcome = {"tool": "router_400", "comment": "", "repaired": ""}
        with lock:
            actions.append(
                {
                    "row_id": row.id,
                    "tool": outcome["tool"],
                    "comment": outcome["comment"],
                    "repaired": outcome["repaired"],
                    "human": comments[row.id],
                }
            )

    if pending:
        workers = max(1, min(repairer.max_workers, len(pending)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_one, row) for row in pending]
            for future in futures:
                future.result()
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "human_actions.jsonl").write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in actions),
        encoding="utf-8",
    )
    apply_to_processed(out_dir, actions)
    return actions

def apply_to_processed(out_dir: Path, actions: list[dict]) -> None:
    """Patch train files in place. Eval CSE3 rows are not removed."""
    edits = {item["row_id"]: item["repaired"] for item in actions if item.get("tool") == "edit_response" and item.get("repaired")}
    drops = {item["row_id"] for item in actions if item.get("tool") == "discard_row"}
    for name, field in _EDIT_FIELDS.items():
        _rewrite(out_dir / name, edits, drops, field)
    for name in _DROP_FILES:
        if name in _EDIT_FIELDS:
            continue
        _rewrite(out_dir / name, {}, drops, None)
    variants = out_dir.parent / "variants" / "printed_variants.jsonl"
    if not variants.exists():
        variants = out_dir / "printed_variants.jsonl"
    _rewrite_variants(variants, edits, drops)

def _rewrite(path: Path, edits: dict[str, str], drops: set[str], field: str | None) -> None:
    if not path.exists():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        row_id = str(row.get("id") or "")
        if row_id in drops:
            continue
        if field and row_id in edits:
            row[field] = edits[row_id]
        kept.append(row)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")

def _rewrite_variants(path: Path, edits: dict[str, str], drops: set[str]) -> None:
    if not path.exists():
        return
    kept = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        parent = str(row.get("parent_id") or "")
        if parent in drops:
            continue
        if parent in edits and isinstance(row.get("text"), str):
            text = row["text"]
            marker = "target: "
            lines = text.split("\n")
            row["text"] = "\n".join(marker + edits[parent] if line.startswith(marker) else line for line in lines)
        kept.append(row)
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in kept), encoding="utf-8")

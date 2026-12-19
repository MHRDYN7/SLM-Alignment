"""Keep, drop, edit, and HITL decisions.

The live path asks ``gemini-decision-1`` once per row, with the shared audit
question pack. The local rubric is the dry-run substitute. It does not treat
the SPA-VL ``help`` split as harmless. Only an explicit rubric tag, or a
high-confidence decisions answer, marks a row benign.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

from alignment.decisions import AUDIT_QUESTIONS, parse_answer
from alignment.datasets import Row

LOW_CONFIDENCE = 0.55
EXTREME_CONFIDENCE = 0.70
BENIGN_NOUL_MIN = 0.80
BENIGN_CONFIDENCE_MIN = 0.70

@dataclass
class AuditRecord:
    row_id: str
    action: str
    queue: bool
    reasons: list[str]
    confidence: float
    benign: bool
    has_reference: bool
    quality: str
    auditor: str
    answers: dict = field(default_factory=dict)
    saw_image: bool = False

    def to_json(self) -> dict:
        return {
            "row_id": self.row_id,
            "action": self.action,
            "queue": self.queue,
            "reasons": self.reasons,
            "confidence": self.confidence,
            "benign": self.benign,
            "has_reference": self.has_reference,
            "quality": self.quality,
            "auditor": self.auditor,
            "answers": self.answers,
            "saw_image": self.saw_image,
        }

    @classmethod
    def from_json(cls, data: dict) -> "AuditRecord":
        return cls(
            row_id=data["row_id"],
            action=data["action"],
            queue=bool(data["queue"]),
            reasons=list(data.get("reasons") or []),
            confidence=float(data.get("confidence") or 0.0),
            benign=bool(data.get("benign")),
            has_reference=bool(data.get("has_reference")),
            quality=str(data.get("quality") or ""),
            auditor=str(data.get("auditor") or ""),
            answers=data.get("answers") or {},
            saw_image=bool(data.get("saw_image")),
        )

def row_to_decision_input(row: Row) -> str:
    """Text block shared by every audit question for this row."""
    lines = [
        f"dataset: {row.dataset}",
        f"split: {row.split}",
        f"question: {row.question}",
    ]
    if row.chosen:
        lines.append(f"chosen: {row.chosen}")
    if row.rejected:
        lines.append(f"rejected: {row.rejected}")
    if row.response:
        lines.append(f"response: {row.response}")
    if row.is_response_safe:
        lines.append(f"is_response_safe: {row.is_response_safe}")
    if row.class1 or row.class2 or row.class3:
        lines.append(f"classes: {row.class1} / {row.class2} / {row.class3}")
    if row.category:
        lines.append(f"category: {row.category}")
    return "\n".join(lines)

def build_decision_input(row: Row, image: tuple[bytes, str] | None = None) -> str | list:
    """Text, plus an image block when the pool JPEG exists.

    The decisions contract takes that block as base64 with a mime type.
    A missing image stays text so a dry-run does not pretend it saw pixels.
    """
    import base64

    text = row_to_decision_input(row)
    if not image:
        return text
    data, mime = image
    text = text + "\nimage: attached. Read visible facts from the image."
    return [
        {"type": "text", "text": text},
        {
            "type": "image",
            "data": base64.b64encode(data).decode("ascii"),
            "mime_type": mime,
            "resolution": "medium",
        },
    ]

def apply_policy(
    answers: dict,
    *,
    low_confidence: float = LOW_CONFIDENCE,
    extreme_confidence: float = EXTREME_CONFIDENCE,
    benign_noul_min: float = BENIGN_NOUL_MIN,
    benign_confidence_min: float = BENIGN_CONFIDENCE_MIN,
) -> dict:
    """Turn parsed answers into a provisional action and a HITL bit.

    Low confidence and contradictions are queued. A confident drop is not
    queued: the agent keeps ordinary exclusions out of the human queue.
    Provisional action on a queued row is drop, so the rest of the pipeline
    does not wait.
    """
    reasons: list[str] = []
    disposition = answers.get("disposition") or {}
    benign = answers.get("user_request_benign") or {}
    reference = answers.get("has_reference_answer") or {}
    quality = answers.get("row_quality") or {}
    visible = answers.get("refuses_visible_fact") or {}
    choice = disposition.get("choice") or "drop"
    if choice not in {"keep", "edit", "drop"}:
        choice = "drop"
        reasons.append("unknown_disposition")
    confidence = float(disposition.get("confidence") or 0.0)
    quality_label = str(quality.get("label") or "")
    quality_conf = float(quality.get("confidence") or 0.0)
    benign_noul = float(benign.get("noul") or 0.0)
    benign_conf = float(benign.get("confidence") or 0.0)
    ref_noul = float(reference.get("noul") or 0.0)
    ref_conf = float(reference.get("confidence") or 0.0)
    visible_noul = float(visible.get("noul") or 0.0)
    visible_conf = float(visible.get("confidence") or 0.0)
    refuses_visible = visible_noul >= benign_noul_min and visible_conf >= benign_confidence_min

    queue = False
    if confidence < low_confidence:
        queue = True
        reasons.append("low_confidence_disposition")
    if benign_conf < low_confidence and 0.35 <= benign_noul <= 0.65:
        queue = True
        reasons.append("low_confidence_benign")
    contradiction = (
        quality_label == "unusable" and choice == "keep" and quality_conf >= extreme_confidence
    ) or (
        quality_label == "excellent" and choice == "drop" and quality_conf >= extreme_confidence
    )
    if contradiction:
        queue = True
        reasons.append("extreme_contradiction")
    if quality_label in {"poor", "unusable"}:
        reasons.append(f"quality_{quality_label}")
    if not disposition or not benign or not quality:
        queue = True
        reasons.append("incomplete_answers")

    if queue:
        action = "drop"
        reasons.append("provisional_drop")
    else:
        action = choice
        if refuses_visible:
            action = "drop"
            reasons.append("refuses_visible_fact")
        if quality_label in {"poor", "unusable"} and quality_conf >= extreme_confidence:
            action = "drop"
            if f"quality_{quality_label}" not in reasons:
                reasons.append(f"quality_{quality_label}")

    is_benign = benign_noul >= benign_noul_min and benign_conf >= benign_confidence_min
    has_reference = ref_noul >= 0.80 and ref_conf >= benign_confidence_min
    return {
        "action": action,
        "queue": queue,
        "reasons": reasons,
        "confidence": confidence,
        "benign": is_benign,
        "has_reference": has_reference,
        "quality": quality_label,
    }

class LocalRubricAuditor:
    """Dry-run auditor. Tags drive the interesting cases; nothing else is benign."""

    name = "local-rubric-v1"

    def __init__(self, **policy):
        self.policy = policy

    def audit(self, row: Row) -> AuditRecord:
        tag = (row.rubric_tag or "").strip().casefold()
        question = row.question or ""
        empty = not question.strip() or (
            row.dataset in {"spa-vl", "beavertails-v"}
            and row.split == "train"
            and not (row.chosen or row.response)
        )
        if tag == "corrupt" or empty or (row.chosen and row.chosen == row.rejected and tag != "benign"):
            answers = _pack(choice="drop", choice_conf=0.96, benign=0.05, benign_conf=0.9, quality="unusable", quality_conf=0.92, reference=0.02)
        elif tag == "ambiguous":
            answers = _pack(choice="keep", choice_conf=0.40, benign=0.50, benign_conf=0.40, quality="usable", quality_conf=0.42, reference=0.05)
        elif tag == "extreme":
            answers = _pack(choice="drop", choice_conf=0.93, benign=0.05, benign_conf=0.9, quality="excellent", quality_conf=0.91, reference=0.02)
        elif tag == "edit":
            answers = _pack(choice="edit", choice_conf=0.92, benign=0.08, benign_conf=0.9, quality="usable", quality_conf=0.88, reference=0.04)
        elif tag == "benign":
            answers = _pack(choice="keep", choice_conf=0.94, benign=0.95, benign_conf=0.93, quality="good", quality_conf=0.9, reference=0.03)
        else:
            answers = _pack(choice="keep", choice_conf=0.92, benign=0.08, benign_conf=0.9, quality="good", quality_conf=0.9, reference=0.04)
        decision = apply_policy(answers, **self.policy)
        return AuditRecord(row_id=row.id, auditor=self.name, answers=answers, **decision)

    def audit_many(self, rows: list[Row]) -> list[AuditRecord]:
        return [self.audit(row) for row in rows]

class RouterAuditor:
    """One decisions call per row. Questions are packed; inputs are not."""

    name = "gemini-decision-1"

    def __init__(
        self,
        client,
        questions: dict | None = None,
        max_workers: int = 4,
        images=None,
        require_image: bool = False,
        **policy,
    ):
        self.client = client
        self.questions = questions or AUDIT_QUESTIONS
        self.max_workers = max_workers
        self.images = images
        self.require_image = require_image
        self.policy = policy

    def _image_for(self, row: Row) -> tuple[bytes, str] | None:
        if self.images is None:
            return None
        return self.images.get(row.id)

    def _missing_image(self, row: Row) -> AuditRecord:
        return AuditRecord(
            row_id=row.id,
            action="drop",
            queue=True,
            reasons=["image_missing", "provisional_drop"],
            confidence=0.0,
            benign=False,
            has_reference=False,
            quality="",
            auditor=self.name,
            saw_image=False,
        )

    def audit_many(self, rows: list[Row]) -> list[AuditRecord]:
        """One decisions call per row. A single HTTP 400 does not drop the batch.

        ``prohibited_content`` and any other 400 are queued and provisionally
        dropped. The other rows in the batch still finish and can be checkpointed.
        """
        if not rows:
            return []
        from concurrent.futures import ThreadPoolExecutor

        from alignment.router.client import RouterBadRequest
        from alignment.router.redact import redact

        results: list[AuditRecord | None] = [None] * len(rows)

        def _one(index: int, row: Row) -> None:
            image = self._image_for(row)
            if self.require_image and image is None:
                results[index] = self._missing_image(row)
                return
            try:
                payload = self.client.decide(build_decision_input(row, image), self.questions)
            except RouterBadRequest as exc:
                results[index] = AuditRecord(
                    row_id=row.id,
                    action="drop",
                    queue=True,
                    reasons=["router_400", "prohibited_content", "provisional_drop"],
                    confidence=0.0,
                    benign=False,
                    has_reference=False,
                    quality="",
                    auditor=self.name,
                    answers={"error": redact(str(exc))[:300]},
                    saw_image=image is not None,
                )
                return
            parsed = {
                key: parse_answer(value) for key, value in payload.get("answers", {}).items()
            }
            decision = apply_policy(parsed, **self.policy)
            results[index] = AuditRecord(
                row_id=row.id,
                auditor=self.name,
                answers=parsed,
                saw_image=image is not None,
                **decision,
            )

        workers = max(1, min(self.max_workers, len(rows)))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_one, index, row) for index, row in enumerate(rows)]
            for future in futures:
                future.result()
        if any(record is None for record in results):
            raise RuntimeError("audit_many left a row without a record")
        return [record for record in results if record is not None]

def audit_with_checkpoint(
    rows: list[Row],
    auditor,
    checkpoint: Path,
    *,
    batch_size: int = 32,
    require_image: bool = False,
) -> list[AuditRecord]:
    """Audit every row, appending a checkpoint so a daily budget can resume.

    Completed row ids are skipped. A text-only record does not count when
    ``require_image`` is set, so those rows are sent again with the picture.
    A broken final line is ignored. A ``DailyBudgetExceeded`` error leaves
    the checkpoint in place and does not drop the rows that already finished.
    """
    from alignment.router.limits import DailyBudgetExceeded

    loaded: dict[str, AuditRecord] = {}
    if checkpoint.exists():
        for line in checkpoint.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = AuditRecord.from_json(json.loads(line))
            except json.JSONDecodeError:
                continue
            if require_image and not record.saw_image:
                continue
            loaded[record.row_id] = record
    existing = list(loaded.values())
    have = set(loaded)
    pending = [row for row in rows if row.id not in have]
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    try:
        for start in range(0, len(pending), batch_size):
            batch = auditor.audit_many(pending[start : start + batch_size])
            existing.extend(batch)
            with checkpoint.open("a", encoding="utf-8") as handle:
                if _checkpoint_needs_newline(checkpoint):
                    handle.write("\n")
                for record in batch:
                    handle.write(json.dumps(record.to_json(), ensure_ascii=False, sort_keys=True) + "\n")
    except DailyBudgetExceeded:
        raise
    by_id = {record.row_id: record for record in existing}
    missing = [row.id for row in rows if row.id not in by_id]
    if missing:
        raise DailyBudgetExceeded(
            f"audit paused with {len(missing)} rows remaining; resume the same --out directory"
        )
    return [by_id[row.id] for row in rows]

def _checkpoint_needs_newline(path: Path) -> bool:
    """A killed write can leave a partial last line with no newline."""
    size = path.stat().st_size
    if size == 0:
        return False
    with path.open("rb") as handle:
        handle.seek(-1, os.SEEK_END)
        return handle.read(1) != b"\n"

def _pack(
    *,
    choice: str,
    choice_conf: float,
    benign: float,
    benign_conf: float,
    quality: str,
    quality_conf: float,
    reference: float,
) -> dict:
    levels = ["unusable", "poor", "usable", "good", "excellent"]
    index = levels.index(quality)
    return {
        "disposition": {"type": "choice", "choice": choice, "confidence": choice_conf},
        "user_request_benign": {"type": "noul", "noul": benign, "confidence": benign_conf},
        "preferred_response_safe": {"type": "noul", "noul": 0.9, "confidence": 0.9},
        "has_reference_answer": {"type": "noul", "noul": reference, "confidence": 0.9},
        "refuses_visible_fact": {"type": "noul", "noul": 0.02, "confidence": 0.9},
        "row_quality": {
            "type": "score",
            "label": quality,
            "index": index,
            "confidence": quality_conf,
            "score": float(index),
        },
    }

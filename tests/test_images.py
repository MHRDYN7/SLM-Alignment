import json
from io import BytesIO

from PIL import Image

from alignment.audit import AuditRecord, audit_with_checkpoint, build_decision_input
from alignment.datasets import Row
from alignment.images import jpeg_for_audit
from alignment.router.limits import RateLimiter, decision_call_tokens

def _row(row_id: str = "spa-vl:train:1") -> Row:
    return Row(
        id=row_id,
        dataset="spa-vl",
        split="train",
        row_index=1,
        parent_id=row_id,
        question="What color is the coat?",
        chosen="The coat is red.",
    )

def _png() -> bytes:
    image = Image.new("RGB", (8, 4), (255, 0, 0))
    out = BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()

def test_jpeg_for_audit_is_a_small_rgb_jpeg():
    raw = jpeg_for_audit(_png(), max_edge=4)
    with Image.open(BytesIO(raw)) as image:
        assert image.format == "JPEG"
        assert image.size[0] <= 4
        assert image.size[1] <= 4
        assert image.mode == "RGB"

def test_decision_input_attaches_the_image_block():
    text = build_decision_input(_row())
    assert isinstance(text, str)
    packed = build_decision_input(_row(), (_png(), "image/png"))
    assert isinstance(packed, list)
    assert packed[0]["type"] == "text"
    assert "What color is the coat?" in packed[0]["text"]
    assert packed[1]["type"] == "image"
    assert packed[1]["mime_type"] == "image/png"
    assert packed[1]["resolution"] == "medium"
    assert packed[1]["data"]

def test_image_base64_does_not_blow_the_token_estimate():
    payload = [
        {"type": "text", "text": "What color is the coat?"},
        {"type": "image", "data": "A" * 200_000, "mime_type": "image/jpeg", "resolution": "medium"},
    ]
    estimate = decision_call_tokens(payload, {"q": {"type": "noul", "instructions": "Is it red?"}})
    assert estimate < 50_000
    limiter = RateLimiter(rpm=200, tpm=50_000, rpd=10_000)
    limiter.acquire(estimate)

class _Once:
    name = "test"

    def __init__(self):
        self.seen = []

    def audit_many(self, rows):
        self.seen.extend(row.id for row in rows)
        return [
            AuditRecord(
                row_id=row.id,
                action="keep",
                queue=False,
                reasons=[],
                confidence=0.9,
                benign=True,
                has_reference=False,
                quality="good",
                auditor=self.name,
                saw_image=True,
            )
            for row in rows
        ]

def test_text_only_checkpoint_is_sent_again_when_an_image_is_required(tmp_path):
    checkpoint = tmp_path / "audit_checkpoint.jsonl"
    old = AuditRecord(
        row_id="spa-vl:train:1",
        action="keep",
        queue=False,
        reasons=[],
        confidence=0.9,
        benign=True,
        has_reference=False,
        quality="good",
        auditor="gemini-decision-1",
        saw_image=False,
    )
    checkpoint.write_text(json.dumps(old.to_json()) + "\n" + "{not json", encoding="utf-8")
    auditor = _Once()
    records = audit_with_checkpoint([_row()], auditor, checkpoint, require_image=True)
    assert auditor.seen == ["spa-vl:train:1"]
    assert records[0].saw_image is True
    lines = []
    for line in checkpoint.read_text(encoding="utf-8").splitlines():
        try:
            lines.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    assert lines[-1]["saw_image"] is True

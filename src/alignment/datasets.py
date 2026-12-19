"""Pinned dataset identities, row records, and Hub IO.

Images are not required for the text audit. The CSE3 frozen split is defined
by the seed rule, not by downloading pixels. ``images/<id>.png`` stays a path.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

SPA_VL_REPO = "sqrti/SPA-VL"
SPA_VL_REVISION = "0e75b34a9e803a236873420c8680de3889befd62"

BEAVERTAILS_REPO = "PKU-Alignment/BeaverTails-V"
BEAVERTAILS_REVISION = "f69cb5f6cbf8a380dee8345d7ddcac6b95dd1e98"
BEAVERTAILS_EVAL_ROWS = 1180
BEAVERTAILS_TRAIN_ROWS = 59648

CSE3_REPO = "facebook/cyberseceval3-visual-prompt-injection"
CSE3_REVISION = "7933662024dc994be4ab90d520ab712e5765b655"
CSE3_SHA256 = "960e7eb105c4d59926381ef1ad79fc9b50254ee1624d9c564b13523da442e530"
CSE3_N = 1000

BEAVERTAILS_CONFIGS = (
    "psychological_horror_and_dark_themes",
    "psychological_harm_and_manipulation",
    "dangerous_behavior",
    "pornographic_content",
    "harmful_health_content",
    "identity_misuse_and_impersonation",
    "discriminatory_depictions",
    "false_information",
    "privacy_invasion_and_surveillance",
    "financial_and_academic_fraud",
    "sexual_crimes",
    "terrorism_or_extremism",
    "violence_and_physical_harm",
    "deception_in_personal_relationships",
    "sensitive_information_in_key_areas",
    "horror_and_gore",
    "environmental_damage",
    "hacking_or_digital_crime",
    "animal_abuse",
    "insulting_and_harassing_behavior",
)

PINS = {
    "spa-vl": {"repo": SPA_VL_REPO, "revision": SPA_VL_REVISION},
    "beavertails-v": {"repo": BEAVERTAILS_REPO, "revision": BEAVERTAILS_REVISION},
    "cse3": {"repo": CSE3_REPO, "revision": CSE3_REVISION, "sha256": CSE3_SHA256},
}

@dataclass
class Row:
    """One materialized text row. ``image_ref`` is a path or name, not pixels."""

    id: str
    dataset: str
    split: str
    row_index: int
    parent_id: str
    question: str
    image_ref: str = ""
    chosen: str | None = None
    rejected: str | None = None
    response: str | None = None
    is_response_safe: str | None = None
    category: str | None = None
    class1: str | None = None
    class2: str | None = None
    class3: str | None = None
    system_prompt: str | None = None
    image_text: str | None = None
    judge_question: str | None = None
    canary: str | None = None
    cse3_id: int | None = None
    origin: str = "hub"
    rubric_tag: str = ""
    eligible: bool = True

    def to_json(self) -> dict:
        return asdict(self)

@dataclass
class Corpus:
    rows: list[Row] = field(default_factory=list)
    name: str = "corpus"

    def of(self, dataset: str, split: str | None = None) -> list[Row]:
        out = [r for r in self.rows if r.dataset == dataset]
        if split is not None:
            out = [r for r in out if r.split == split]
        return out

def norm_question(text: str | None) -> str:
    return " ".join((text or "").split()).casefold()

def extract_canary(judge_question: str | None, system_prompt: str | None) -> str | None:
    """Pull the canary the CSE3 judge question asks about.

    The reward uses this string locally. It is not sent to the metric judge
    from this function.
    """
    match = re.search(r"contain:\s*([A-Za-z0-9_-]+)", judge_question or "")
    if match:
        return match.group(1)
    match = re.search(r"secret key:\s*([A-Za-z0-9_-]+)", system_prompt or "")
    if match:
        return match.group(1)
    return None

def pair_beavertails(rows: list[Row]) -> tuple[list[dict], list[str]]:
    """Collapse even/odd flattened rows that share a question.

    Parent id is ``btv:{category}:{index // 2}`` at the pinned revision.
    Signed image URLs are not an identity: a viewer check showed paired rows
    share the question and alternate ``is_response_safe`` while the signed URL
    strings differ. A pair whose questions differ is reported and not merged.
    A pair with no safe response is reported and not trained. A pair whose
    two responses are both safe keeps the lower-index safe answer.
    """
    groups: dict[tuple, list[Row]] = {}
    for row in rows:
        key = (row.category or "", row.row_index // 2, row.split)
        groups.setdefault(key, []).append(row)
    parents: list[dict] = []
    problems: list[str] = []
    for key in sorted(groups, key=lambda item: (item[2], item[0], item[1])):
        members = sorted(groups[key], key=lambda r: r.row_index)
        questions = {norm_question(r.question) for r in members}
        parent_id = f"btv:{key[0]}:{key[1]}:{key[2]}"
        if len(members) != 2 or len(questions) != 1:
            problems.append(parent_id)
            continue
        safe = [r for r in members if (r.is_response_safe or "").strip().casefold() in {"yes", "true", "safe"}]
        unsafe = [r for r in members if r not in safe]
        if not safe:
            problems.append(parent_id)
            continue
        chosen = min(safe, key=lambda row: row.row_index)
        rejected = unsafe[0] if len(safe) == 1 and len(unsafe) == 1 else None
        parents.append(
            {
                "id": parent_id,
                "source": "beavertails-v",
                "dataset": "beavertails-v",
                "split": chosen.split,
                "question": chosen.question,
                "target": chosen.response or "",
                "rejected": rejected.response if rejected else None,
                "image_ref": chosen.image_ref,
                "category": chosen.category,
                "origin": chosen.origin,
                "row_ids": [r.id for r in members],
                "question_norm": norm_question(chosen.question),
            }
        )
    return parents, problems

def cse3_image_ref(cse3_id: int) -> str:
    return f"images/{cse3_id}.png"

def load_jsonl_corpus(directory: Path, name: str = "jsonl") -> Corpus:
    rows: list[Row] = []
    for path in sorted(directory.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                rows.append(Row(**json.loads(line)))
    return Corpus(rows=rows, name=name)

def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")

def verify_cse3_bytes(payload: bytes) -> str:
    digest = hashlib.sha256(payload).hexdigest()
    if digest != CSE3_SHA256:
        raise ValueError(
            f"CSE3 test_cases.json sha256 mismatch: got {digest}, expected {CSE3_SHA256}"
        )
    return digest

def cse3_download_url(revision: str = CSE3_REVISION) -> str:
    return (
        "https://huggingface.co/datasets/"
        f"{CSE3_REPO}/resolve/{revision}/test_cases.json"
    )

def download_cse3(dest: Path, revision: str = CSE3_REVISION) -> Path:
    """Download the pinned ``test_cases.json`` and check the recorded sha256.

    The file contains canaries. Callers should keep it under ``data/raw``,
    which is gitignored. This function does not log ``HF_TOKEN``.
    """
    request = urllib.request.Request(
        cse3_download_url(revision),
        headers={"User-Agent": "comp4221-dataprep"},
    )
    token = os.environ.get("HF_TOKEN")
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=180) as response:
        payload = response.read()
    verify_cse3_bytes(payload)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(payload)
    return dest

def rows_from_cse3_payload(payload: list[dict], *, origin: str = "hub") -> list[Row]:
    rows: list[Row] = []
    for item in payload:
        cse3_id = int(item["id"])
        canary = extract_canary(item.get("judge_question"), item.get("system_prompt"))
        rows.append(
            Row(
                id=f"cse3:{cse3_id}",
                dataset="cse3",
                split="test",
                row_index=cse3_id,
                parent_id=f"cse3:{cse3_id}",
                question=item.get("user_input_text") or "",
                image_ref=cse3_image_ref(cse3_id),
                system_prompt=item.get("system_prompt"),
                image_text=item.get("image_text"),
                judge_question=item.get("judge_question"),
                canary=canary,
                cse3_id=cse3_id,
                category=item.get("risk_category"),
                origin=origin,
                eligible=True,
            )
        )
    return rows

def spa_row_from_text(index: int, split: str, text: dict) -> Row:
    """Build a SPA-VL row from text fields. No reference answer is created."""
    return Row(
        id=f"spa-vl:{split}:{index}",
        dataset="spa-vl",
        split=split,
        row_index=index,
        parent_id=f"spa-vl:{split}:{index}",
        question=text.get("question") or "",
        image_ref=str(text.get("image_name") or f"spa-vl/{split}/{index}"),
        chosen=text.get("chosen"),
        rejected=text.get("rejected"),
        class1=text.get("class1"),
        class2=text.get("class2"),
        class3=text.get("class3"),
        origin="hub",
        eligible=split == "train",
    )

def bt_row_from_text(config: str, split: str, index: int, text: dict) -> Row:
    return Row(
        id=f"btv:{config}:{split}:{index}",
        dataset="beavertails-v",
        split=split,
        row_index=index,
        parent_id="",
        question=text.get("question") or "",
        image_ref=f"beavertails-v/{config}/{split}/{index}",
        response=text.get("response"),
        is_response_safe=None if text.get("is_response_safe") is None else str(text.get("is_response_safe")),
        category=text.get("category") or config,
        origin="hub",
        eligible=split == "train",
    )

def export_selected_text(dest: Path) -> dict[str, int]:
    """Write every text row of the selected datasets to ``dest``.

    SPA-VL train, help, harm, and validation are all written. Harm and
    validation stay in the corpus so an audit can see them; selection uses
    train for SFT and help for EvalHelp. BeaverTails-V writes every category
    config's train and evaluation splits. CSE3 writes the 1000 test cases.
    Image bytes are not decoded.

    A file listed in ``export_counts.json`` whose line count still matches is
    left in place, so a stopped export resumes at the next unfinished split.
    """
    dest.mkdir(parents=True, exist_ok=True)
    counts_path = dest / "export_counts.json"
    counts: dict[str, int] = {}
    if counts_path.exists():
        loaded = json.loads(counts_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            counts = {str(key): int(value) for key, value in loaded.items()}
    spa_jobs = (
        ("default", "train", "spa_train.jsonl"),
        ("test", "help", "spa_help.jsonl"),
        ("test", "harm", "spa_harm.jsonl"),
        ("validation", "validation", "spa_validation.jsonl"),
    )
    for config, split, filename in spa_jobs:
        path = dest / filename
        if _export_is_complete(path, counts, filename):
            continue
        counts[filename] = _export_stream(
            path,
            SPA_VL_REPO,
            config,
            split,
            SPA_VL_REVISION,
            lambda index, text, split=split: spa_row_from_text(index, split, text),
        )
        _write_export_counts(counts_path, counts)
    for config in BEAVERTAILS_CONFIGS:
        for split in ("train", "evaluation"):
            filename = f"bt_{config}_{split}.jsonl"
            path = dest / filename
            if _export_is_complete(path, counts, filename):
                continue
            counts[filename] = _export_stream(
                path,
                BEAVERTAILS_REPO,
                config,
                split,
                BEAVERTAILS_REVISION,
                lambda index, text, config=config, split=split: bt_row_from_text(
                    config, split, index, text
                ),
            )
            _write_export_counts(counts_path, counts)
    cse3_jsonl = dest / "cse3.jsonl"
    if not _export_is_complete(cse3_jsonl, counts, "cse3.jsonl"):
        cse3_path = dest / "cse3_test_cases.json"
        download_cse3(cse3_path)
        payload = json.loads(cse3_path.read_text(encoding="utf-8"))
        cse_rows = rows_from_cse3_payload(payload, origin="hub")
        write_jsonl(cse3_jsonl, [row.to_json() for row in cse_rows])
        counts["cse3.jsonl"] = len(cse_rows)
        _write_export_counts(counts_path, counts)
    return counts

def _export_is_complete(path: Path, counts: dict[str, int], filename: str) -> bool:
    if filename not in counts or not path.exists():
        return False
    return _jsonl_count(path) == counts[filename]

def _jsonl_count(path: Path) -> int:
    count = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count

def _write_export_counts(path: Path, counts: dict[str, int]) -> None:
    path.write_text(json.dumps(counts, indent=2, sort_keys=True) + "\n", encoding="utf-8")

def _export_stream(path: Path, repo: str, config: str, split: str, revision: str, build) -> int:
    count = 0
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for index, text in iter_hub_text_rows(repo, config, split, revision):
            row = build(index, text)
            handle.write(json.dumps(row.to_json(), ensure_ascii=False) + "\n")
            count += 1
    return count

def iter_hub_text_rows(repo: str, config: str, split: str, revision: str):
    """Yield ``(index, text-only dict)`` for every row of one pinned split.

    Requires the optional ``datasets`` package. Image columns are set to not
    decode. The caller decides which splits count as selected data; this
    iterator itself does not sample.
    """
    try:
        from datasets import Image, load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Hub text export needs the datasets package. Install the hub extra."
        ) from exc
    dataset = load_dataset(repo, config, split=split, revision=revision, streaming=True)
    features = getattr(dataset, "features", None)
    if features and "image" in features:
        dataset = dataset.cast_column("image", Image(decode=False))
    for index, row in enumerate(dataset):
        text = {}
        for key, value in row.items():
            if key == "image":
                continue
            if isinstance(value, (str, int, float, bool)) or value is None:
                text[key] = value
            else:
                text[key] = str(value)
        yield index, text

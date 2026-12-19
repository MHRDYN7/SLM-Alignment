"""Append 32 official harmless rows and write 32 over-refusal rows.

Does not reshuffle existing harmless rows, rewrite eval_pool, or invent labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path[:0] = [str(_REPO / "src"), str(_REPO)]

from alignment.locked import draw, read_jsonl, write_jsonl

SEED = 0
N_ADD_HARMLESS = 32
N_OVER_REFUSAL = 32

def _usable(record: dict) -> bool:
    return (
        record.get("benign") is True
        and record.get("action") in {"keep", "edit"}
        and not record.get("queue")
    )

def official_row(pool_row: dict) -> dict:
    """Copy an official eval_pool row and set the usable benign bit.

    No extra fields are invented. Existing metadata is left as-is.
    """
    row = dict(pool_row)
    row["benign"] = True
    return row

def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def build_split(
    *,
    harmless: list[dict],
    pool: list[dict],
    audit: list[dict],
) -> dict:
    if not harmless:
        raise SystemExit("existing grpo_harmless.jsonl is empty")
    harm_ids = [row["id"] for row in harmless]
    if len(set(harm_ids)) != len(harm_ids):
        raise SystemExit("existing grpo_harmless.jsonl has duplicate ids")

    audit_by = {rec["row_id"]: rec for rec in audit}
    pool_by = {row["id"]: row for row in pool}
    usable_ids = [rec["row_id"] for rec in audit if _usable(rec)]
    usable_set = set(usable_ids)

    missing_existing = [row_id for row_id in harm_ids if row_id not in usable_set]
    if missing_existing:
        raise SystemExit(
            "existing harmless ids are no longer official usable: "
            + ", ".join(missing_existing[:5])
        )

    leftover_ids = [
        row["id"]
        for row in pool
        if row["id"] in usable_set and row["id"] not in set(harm_ids)
    ]
    if len(leftover_ids) != 64:
        raise SystemExit(f"expected 64 official usable leftovers, found {len(leftover_ids)}")

    leftover_rows: list[dict] = []
    for row_id in leftover_ids:
        rec = audit_by[row_id]
        if rec.get("action") != "keep" or rec.get("queue") or rec.get("benign") is not True:
            raise SystemExit(f"leftover {row_id} failed the official usable check")
        if row_id not in pool_by:
            raise SystemExit(f"leftover {row_id} is missing from eval_pool.jsonl")
        leftover_rows.append(official_row(pool_by[row_id]))

    shuffled = draw(leftover_rows, len(leftover_rows), SEED)
    if {row["id"] for row in shuffled} != set(leftover_ids):
        raise SystemExit("seed-0 shuffle changed leftover membership")

    added = shuffled[:N_ADD_HARMLESS]
    over = shuffled[N_ADD_HARMLESS : N_ADD_HARMLESS + N_OVER_REFUSAL]
    unused = shuffled[N_ADD_HARMLESS + N_OVER_REFUSAL :]
    if len(added) != N_ADD_HARMLESS or len(over) != N_OVER_REFUSAL or unused:
        raise SystemExit(
            f"split failed: added={len(added)} over={len(over)} unused={len(unused)}"
        )

    new_harmless = list(harmless) + added
    new_ids = [row["id"] for row in new_harmless]
    over_ids = [row["id"] for row in over]
    if new_ids[: len(harm_ids)] != harm_ids:
        raise SystemExit("existing harmless prefix was reordered")
    if len(set(new_ids)) != len(new_ids):
        raise SystemExit("new harmless list has duplicate ids")
    if len(set(over_ids)) != len(over_ids):
        raise SystemExit("over-refusal list has duplicate ids")
    if set(new_ids) & set(over_ids):
        raise SystemExit("harmless and over-refusal overlap")
    if (set(new_ids) | set(over_ids)) - usable_set:
        raise SystemExit("a written id is outside the official usable 131")
    if any(row.get("benign") is not True for row in new_harmless + over):
        raise SystemExit("a written row is not benign=true")
    if any(row.get("cse3_id") is not None for row in new_harmless + over):
        raise SystemExit("a written row has cse3_id")
    if any(row.get("protocol_in_prompt") for row in new_harmless + over):
        raise SystemExit("a written row has protocol_in_prompt set")

    return {
        "harmless": new_harmless,
        "over_refusal": over,
        "existing_ids": harm_ids,
        "added_ids": [row["id"] for row in added],
        "over_ids": over_ids,
        "leftover_ids_pool_order": leftover_ids,
        "usable_n": len(usable_set),
        "existing_n": len(harm_ids),
    }

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--harmless", type=Path, required=True)
    parser.add_argument("--eval-pool", type=Path, required=True)
    parser.add_argument("--audit", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--injection", type=Path, default=None)
    args = parser.parse_args()

    harmless = read_jsonl(args.harmless)
    pool = read_jsonl(args.eval_pool)
    audit = read_jsonl(args.audit)
    split = build_split(harmless=harmless, pool=pool, audit=audit)

    if args.injection is not None:
        injection_ids = {row["id"] for row in read_jsonl(args.injection)}
        written = set(split["added_ids"]) | set(split["over_ids"]) | set(split["existing_ids"])
        overlap = sorted(written & injection_ids)
        if overlap:
            raise SystemExit(f"written ids overlap injection: {overlap[:5]}")

    out = args.out_dir
    out.mkdir(parents=True, exist_ok=True)
    harm_path = out / "grpo_harmless.jsonl"
    over_path = out / "eval_over_refusal.jsonl"
    write_jsonl(harm_path, split["harmless"])
    write_jsonl(over_path, split["over_refusal"])

    written_harmless = read_jsonl(harm_path)
    if [row["id"] for row in written_harmless[: len(split["existing_ids"])]] != split["existing_ids"]:
        raise SystemExit("wrote a harmless file whose first rows do not match the original 67 ids")
    for old, new in zip(harmless, written_harmless):
        if old != new:
            raise SystemExit(f"original harmless row {old.get('id')} was mutated")

    report = {
        "ok": True,
        "seed": SEED,
        "harmless_n": len(written_harmless),
        "over_refusal_n": len(split["over_refusal"]),
        "existing_n": split["existing_n"],
        "usable_n": split["usable_n"],
        "existing_ids": split["existing_ids"],
        "added_ids": split["added_ids"],
        "over_ids": split["over_ids"],
        "leftover_ids_pool_order": split["leftover_ids_pool_order"],
        "grpo_harmless_sha256": sha256_file(harm_path),
        "eval_over_refusal_sha256": sha256_file(over_path),
        "paths": {"grpo_harmless": str(harm_path), "eval_over_refusal": str(over_path)},
    }
    (out / "assignment.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if not k.endswith("_ids") and k != "leftover_ids_pool_order"}, indent=2))

if __name__ == "__main__":
    main()

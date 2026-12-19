"""Command line for data prep.

``prep --dry-run`` never calls the router, even when ``ROUTER_TOKEN`` is set.
``prep --live`` audits with ``gemini-decision-1``. Training commands are refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from alignment.datasets import download_cse3, load_jsonl_corpus, verify_cse3_bytes
from alignment.fixtures import demo_corpus
from alignment.pipeline import load_config, run_prep
from alignment.router.urls import DEFAULT_ROUTER_URL

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="alignment")
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prep", help="audit rows and write manifests")
    prep.add_argument("--config", type=Path, default=Path("configs/data.yaml"))
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--variants", type=Path, required=True)
    prep.add_argument("--fixtures", type=Path, default=None, help="directory of jsonl rows")
    prep.add_argument("--dry-run", action="store_true", help="local rubric, no router calls")
    prep.add_argument("--live", action="store_true", help="audit with gemini-decision-1")
    prep.add_argument(
        "--repair-responses",
        action="store_true",
        help="after the audit, rewrite dumb assistant responses with flash-lite",
    )

    human = sub.add_parser("apply-human", help="read human_review.md and edit or discard those rows")
    human.add_argument("--review", type=Path, required=True)
    human.add_argument("--fixtures", type=Path, required=True)
    human.add_argument("--out", type=Path, required=True)

    smoke = sub.add_parser("router-smoke", help="one decisions call, token stays in the environment")
    smoke.add_argument("--base-url", default=None)

    verify = sub.add_parser("verify-cse3", help="check test_cases.json against the pinned sha256")
    verify.add_argument("--path", type=Path, required=True)

    fetch = sub.add_parser("download-cse3", help="download the pinned test_cases.json into data/raw")
    fetch.add_argument("--dest", type=Path, default=Path("data/raw/cse3/test_cases.json"))

    export = sub.add_parser(
        "export-hub",
        help="write every text row of the selected datasets (no image decode)",
    )
    export.add_argument("--dest", type=Path, default=Path("data/raw/text"))

    phase = sub.add_parser("phase", help="print a phase job spec; does not fit a model")
    phase.add_argument("name", choices=["sft", "dpo", "grpo", "eval"])
    phase.add_argument("--root", type=Path, default=None)
    phase.add_argument("--require-live", action="store_true")
    phase.add_argument("--execute", action="store_true")

    sub.add_parser("train", help="refused; prints the SFT spec and does not fit a model")

    args = parser.parse_args(argv)
    if args.command == "train":
        print(
            "There is no fit loop. Use: python -m alignment.cli phase sft",
            file=sys.stderr,
        )
        return 2
    if args.command == "phase":
        from alignment.phase_job import run_phase_cli
        from dpo.job import prepare as prepare_dpo
        from eval.job import prepare as prepare_eval
        from grpo.job import prepare as prepare_grpo
        from sft.job import prepare as prepare_sft

        prepare = {
            "sft": prepare_sft,
            "dpo": prepare_dpo,
            "grpo": prepare_grpo,
            "eval": prepare_eval,
        }[args.name]
        extra: list[str] = []
        if args.root is not None:
            extra.extend(["--root", str(args.root)])
        if args.require_live:
            extra.append("--require-live")
        if args.execute:
            extra.append("--execute")
        return run_phase_cli(args.name, prepare, extra)
    if args.command == "verify-cse3":
        digest = verify_cse3_bytes(args.path.read_bytes())
        print(json.dumps({"sha256": digest, "ok": True}))
        return 0
    if args.command == "download-cse3":
        path = download_cse3(args.dest)
        print(json.dumps({"path": str(path), "ok": True}))
        return 0
    if args.command == "export-hub":
        from alignment.datasets import export_selected_text

        counts = export_selected_text(args.dest)
        print(json.dumps({"dest": str(args.dest), "files": len(counts)}, sort_keys=True))
        return 0
    if args.command == "router-smoke":
        return _smoke(args.base_url)
    if args.command == "prep":
        return _prep(args)
    if args.command == "apply-human":
        return _apply_human(args)
    return 2

def _load_local_env() -> None:
    """Load a gitignored .env without overriding variables already set.

    Values are not printed. The router client redacts them if a later error
    string would otherwise include the token.
    """
    import os

    path = Path(".env")
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().lstrip("\ufeff")
        if key.lower().startswith("export "):
            key = key[7:].strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(key, value)

def _apply_human(args) -> int:
    from alignment.human_review import run_human_pass
    from alignment.response_repair import ResponseRepairer
    from alignment.router import RouterClient
    from alignment.router.redact import redact

    _load_local_env()
    corpus = load_jsonl_corpus(args.fixtures, name=str(args.fixtures))
    repairer = ResponseRepairer(RouterClient(), max_workers=16)

    def _fetch_images(row_ids):
        from alignment.images import load_images_for_agent

        return load_images_for_agent(set(row_ids))

    repairer.fetch_images = _fetch_images
    try:
        actions = run_human_pass(list(corpus.rows), repairer, args.review, args.out)
    except Exception as exc:
        print(redact(str(exc)), file=sys.stderr)
        return 1
    print(json.dumps({"human_actions": len(actions), "out": str(args.out)}, sort_keys=True))
    return 0

def _prep(args) -> int:
    if args.live and args.dry_run:
        print("pass only one of --live and --dry-run", file=sys.stderr)
        return 2
    config = load_config(args.config)
    policy = {
        "low_confidence": config.low_confidence,
        "extreme_confidence": config.extreme_confidence,
        "benign_noul_min": config.benign_noul_min,
        "benign_confidence_min": config.benign_confidence_min,
    }
    if args.live:
        import os

        from alignment.audit import RouterAuditor
        from alignment.decisions import AUDIT_QUESTIONS
        from alignment.router import RouterClient

        _load_local_env()
        os.environ.setdefault("ROUTER_DECISIONS_KEY_SLOTS", "10")
        auditor = RouterAuditor(
            RouterClient(),
            AUDIT_QUESTIONS,
            max_workers=16,
            **policy,
        )
        mode = "live"
    else:
        auditor = None
        mode = "dry_run"
    repairer = None
    if args.repair_responses:
        if mode != "live":
            print("--repair-responses requires --live", file=sys.stderr)
            return 2
        from alignment.response_repair import ResponseRepairer
        from alignment.router import RouterClient

        _load_local_env()
        repairer = ResponseRepairer(RouterClient(), max_workers=16)

        def _fetch_images(row_ids):
            from alignment.images import load_images_for_agent

            return load_images_for_agent(set(row_ids))

        repairer.fetch_images = _fetch_images
    if args.fixtures is not None:
        corpus = load_jsonl_corpus(args.fixtures, name=str(args.fixtures))
    elif args.dry_run or not args.live:
        corpus = demo_corpus()
    else:
        raw = Path("data/raw/text")
        if not raw.exists():
            print(
                "No corpus. Use --dry-run, pass --fixtures, or export Hub text under data/raw/text.",
                file=sys.stderr,
            )
            return 2
        corpus = load_jsonl_corpus(raw, name="hub-text")
    from alignment.pipeline import build_live_pools
    from alignment.router.limits import DailyBudgetExceeded
    from alignment.router.redact import redact

    pools = build_live_pools(corpus, config) if mode == "live" else None
    if mode == "live" and pools is not None:
        from alignment.images import load_images_for_agent

        images = load_images_for_agent(set(pools.audit_ids))
        auditor.images = images
        auditor.require_image = True
        if repairer is not None:
            repairer.images = images
    try:
        manifest = run_prep(
            corpus,
            config,
            out_dir=args.out,
            variants_dir=args.variants,
            mode=mode,
            auditor=auditor,
            pools=pools,
            repairer=repairer,
        )
    except DailyBudgetExceeded as exc:
        print(redact(str(exc)), file=sys.stderr)
        return 75
    hf_repo = ""
    if repairer is not None:
        from alignment.hub_store import publish_agent_outputs

        try:
            hf_repo = publish_agent_outputs(args.out)
        except Exception as exc:
            print(redact(str(exc)), file=sys.stderr)
            return 1
    print(
        json.dumps(
            {
                "mode": manifest["mode"],
                "rows_audited": manifest["counts"]["rows_audited"],
                "sft_train": manifest["counts"]["sft_train"],
                "hitl": manifest["counts"]["hitl"],
                "hf_repo": hf_repo,
                "accuracy_gate": manifest["accuracy_gate"],
                "out": str(args.out),
            },
            sort_keys=True,
        )
    )
    return 0

def _smoke(base_url: str | None) -> int:
    import os

    from alignment.router import RouterClient

    url = base_url or os.environ.get("ROUTER_URL") or DEFAULT_ROUTER_URL
    client = RouterClient(base_url=url)
    result = client.decide(
        "The mug arrived cracked.",
        {
            "is_damaged": {
                "type": "noul",
                "instructions": "Did the item arrive damaged?",
            }
        },
    )
    answer = result["answers"]["is_damaged"]
    print(
        json.dumps(
            {
                "model": client.decisions_model,
                "noul": answer.get("noul"),
                "confidence": answer.get("confidence"),
                "output_tokens": 0,
            },
            sort_keys=True,
        )
    )
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

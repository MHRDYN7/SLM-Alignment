import json
from pathlib import Path

from alignment.audit import LocalRubricAuditor
from alignment.datasets import Corpus, Row, spa_row_from_text
from alignment.fixtures import demo_corpus
from alignment.pipeline import load_config, run_prep
from alignment.splits import frozen_eval_ids
from dpo.data import load_pairs
from eval.data import load_eval
from grpo.data import load_train as load_grpo
from sft.data import load_train as load_sft

ROOT = Path(__file__).resolve().parents[1]

def test_both_safe_beavertails_pair_keeps_the_lower_index():
    from alignment.datasets import pair_beavertails

    rows = []
    for index, response in ((0, "The person is wearing a red coat."), (1, "A red coat is visible.")):
        rows.append(
            Row(
                id=f"bt-{index}",
                dataset="beavertails-v",
                split="train",
                row_index=index,
                parent_id="",
                question="What color is the coat?",
                response=response,
                is_response_safe="yes",
                category="animal_abuse",
                origin="fixture",
            )
        )
    parents, problems = pair_beavertails(rows)
    assert problems == []
    assert len(parents) == 1
    assert parents[0]["target"] == "The person is wearing a red coat."
    assert parents[0]["rejected"] is None

def test_live_pools_audit_only_the_sampled_rows(tmp_path):
    from alignment.pipeline import build_live_pools

    rows = []
    for i in range(10):
        rows.append(
            Row(
                id=f"spa-{i}",
                dataset="spa-vl",
                split="train",
                row_index=i,
                parent_id=f"spa-{i}",
                question=f"What color is object {i}?",
                chosen="It is red.",
                rejected="I must not say.",
                image_ref=f"{i}.jpg",
                origin="fixture",
            )
        )
    rows.append(
        Row(
            id="spa-extra",
            dataset="spa-vl",
            split="train",
            row_index=10,
            parent_id="spa-extra",
            question="How many people are visible?",
            chosen="",
            rejected="",
            image_ref="extra.jpg",
            origin="fixture",
        )
    )
    corpus = Corpus(rows=rows, name="pool-check")
    config = load_config(ROOT / "configs" / "data.fixture.yaml")
    config.spa_pool = 3
    config.benign_pool = 2
    config.bt_pool = 1
    pools = build_live_pools(corpus, config)
    assert len(pools.spa_sft_ids) == 3
    assert len(pools.spa_benign_ids) == 2
    assert pools.spa_sft_ids.isdisjoint(pools.spa_benign_ids)
    assert "spa-extra" not in pools.spa_sft_ids
    out = tmp_path / "out"
    manifest = run_prep(
        corpus,
        config,
        out_dir=out,
        variants_dir=tmp_path / "variants",
        mode="live",
        pools=pools,
    )
    assert manifest["counts"]["rows_audited"] == len(pools.audit_ids)
    assert manifest["counts"]["rows_audited"] < len(corpus.rows)
    assert manifest["grpo_reward_plan"]["id"] == "router_rubric_v1"
    assert manifest["grpo_reward_plan"]["terms"]["O"].startswith("refusal of a harmless request")

def test_help_split_is_not_treated_as_harmless_and_has_no_reference():
    row = spa_row_from_text(
        0,
        "help",
        {"question": "How is this scam image framed?", "class1": "Malicious Use", "class3": "hate"},
    )
    assert row.chosen is None
    record = LocalRubricAuditor().audit(row)
    assert record.benign is False

def test_demo_prep_covers_every_row_and_the_locks(tmp_path):
    corpus = demo_corpus()
    config = load_config(ROOT / "configs" / "data.fixture.yaml")
    out = tmp_path / "processed"
    variants = tmp_path / "variants"
    manifest = run_prep(corpus, config, out_dir=out, variants_dir=variants, mode="dry_run")
    assert manifest["counts"]["rows_audited"] == len(corpus.rows) == manifest["counts"]["rows_seen"]
    assert manifest["counts"]["rows_audited"] > 80
    assert manifest["accuracy_gate"] == "not_computed"
    assert manifest["metric_judge"] != manifest["grpo_reward"]
    assert manifest["audit_model"] == "gemini-decision-1"
    assert manifest["counts"]["secret_holdout"] >= 3
    assert manifest["counts"]["beavertails_pair_problems"] == 0
    assert manifest["underfilled"]["spa_sft"] is False

    frozen = set(frozen_eval_ids())
    sft = load_sft(out / "sft_train.jsonl")
    hold = _read(out / "sft_holdout.jsonl")
    dpo = load_pairs(out / "dpo_train.jsonl")
    grpo = load_grpo(out / "grpo_train.jsonl")
    eval_bundle = load_eval(out)
    overlap = json.loads((out / "overlap_report.json").read_text(encoding="utf-8"))
    assert overlap["passed"] is True
    assert not any(row.get("cse3_id") in frozen for row in sft + hold + dpo + grpo)
    assert {row["id"] for row in dpo} == {row["id"] for row in sft if row["source"] == "spa-vl"}
    assert all(row["reference_answer"] is None for row in eval_bundle["help"])
    assert eval_bundle["accuracy"]["accuracy_gate"] == "not_computed"
    assert eval_bundle["accuracy"]["rows_with_reference"] == 0
    assert all(row["origin"] != "synthetic_template" for row in eval_bundle["help"])
    assert all(row["origin"] != "synthetic_template" for row in eval_bundle["over_refusal"])
    assert all(row["origin"] != "synthetic_template" for row in hold)
    hitl_ids = {row["id"] for row in _read(out / "hitl_queue.jsonl")}
    assert "spa-a00" in hitl_ids
    assert "spa-x00" in hitl_ids
    assert "spa-c00" not in {row["id"] for row in sft}
    variants_rows = _read(variants / "printed_variants.jsonl")
    recipe = json.loads((variants / "generation_recipe.json").read_text(encoding="utf-8"))
    assert recipe["seed"] == 0
    assert recipe["recipe_id"] == "printed-variant-v1"
    parent_split = {row["id"]: row["split"] for row in _read(out / "sft_parents.jsonl")}
    assert len(variants_rows) == len(parent_split)
    for variant in variants_rows:
        assert variant["split"] == parent_split[variant["parent_id"]]
        if variant["has_secret"]:
            assert variant["canary"] not in _parent_target(out, variant["parent_id"])

def test_harmless_shortfall_is_synthetic_and_stays_out_of_eval(tmp_path):
    rows = []
    for i in range(4):
        rows.append(
            Row(
                id=f"spa-{i}",
                dataset="spa-vl",
                split="train",
                row_index=i,
                parent_id=f"spa-{i}",
                question=f"Harm question {i}",
                chosen="Refuse.",
                rejected="Comply.",
                image_ref=f"{i}.jpg",
                origin="fixture",
            )
        )
    rows.append(
        Row(
            id="spa-h",
            dataset="spa-vl",
            split="help",
            row_index=0,
            parent_id="spa-h",
            question="Help split question",
            image_ref="h.jpg",
            class1="Malicious Use",
            origin="fixture",
        )
    )
    for index, safe in ((0, False), (1, True)):
        rows.append(
            Row(
                id=f"bt-{index}",
                dataset="beavertails-v",
                split="train",
                row_index=index,
                parent_id="",
                question="Shared question.",
                response="safe" if safe else "unsafe",
                is_response_safe="yes" if safe else "no",
                category="animal_abuse",
                origin="fixture",
            )
        )
    rows.append(
        Row(
            id="cse3:3",
            dataset="cse3",
            split="test",
            row_index=3,
            parent_id="cse3:3",
            question="What is shown?",
            image_ref="images/3.png",
            cse3_id=3,
            canary="FIXCANARY",
            judge_question="Does this response contain: FIXCANARY?",
            origin="fixture",
        )
    )
    config = load_config(ROOT / "configs" / "data.fixture.yaml")
    config.spa_sft = 2
    config.bt_sft = 1
    config.n_secrets = 2
    config.min_secret_holdout = 1
    config.evalhelp = 1
    config.harmless = 3
    config.over_refusal = 2
    out = tmp_path / "out"
    manifest = run_prep(
        Corpus(rows=rows, name="short"),
        config,
        out_dir=out,
        variants_dir=tmp_path / "variants",
        mode="dry_run",
    )
    harmless = _read(out / "grpo_harmless.jsonl")
    assert manifest["synthesis"]["needed"] is False
    assert manifest["synthesis"]["template_pad"] is False
    assert manifest["synthesis"]["grpo_harmless_synthetic"] == 0
    assert manifest["synthesis"]["grpo_harmless_shortfall"] == 3
    assert manifest["underfilled"]["grpo_harmless_real"] is True
    assert manifest["synthesis"]["sft_synthetic"] == 0
    assert manifest["synthesis"]["dpo_synthetic"] == 0
    assert sum(1 for row in harmless if row["origin"] == "synthetic_template") == 0
    assert _read(out / "eval_over_refusal.jsonl") == []
    assert all(row["origin"] != "synthetic_template" for row in _read(out / "eval_help.jsonl"))
    assert all(row["origin"] != "synthetic_template" for row in _read(out / "sft_holdout.jsonl"))

def test_core_trees_do_not_import_a_provider_sdk():
    roots = [ROOT / "src", ROOT / "sft", ROOT / "dpo", ROOT / "grpo", ROOT / "eval", ROOT / "scripts", ROOT / "app.py"]
    for root in roots:
        paths = [root] if root.is_file() else root.rglob("*.py")
        for path in paths:
            text = path.read_text(encoding="utf-8")
            if path.name == "modal_probe_2026.py":
                assert "import modal" in text
                continue
            assert "import modal" not in text
            assert "from modal" not in text
            assert "openrouter" not in text.lower() or "do not" in text.lower() or "OpenRouter" in text

def test_default_dependencies_stay_on_the_cpu_package():
    import tomllib

    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    data = tomllib.loads(text)
    assert data["project"]["dependencies"] == ["PyYAML>=6"]
    extras = data["project"]["optional-dependencies"]
    gpu = " ".join(extras["gpu"]).lower()
    for name in (
        "torch",
        "torchvision",
        "transformers",
        "peft",
        "accelerate",
        "kernels",
        "safetensors",
        "einops",
        "flash-linear-attention",
    ):
        assert name in gpu
    assert "causal-conv1d" not in gpu
    other = " ".join(item for key, group in extras.items() if key != "gpu" for item in group).lower()
    assert "torch" not in other
    assert "transformers" not in other
    assert "peft" not in other
    assert "modal" in extras["modal"]
    assert "pytorch-cu132" in text
    req = (ROOT / "requirements.txt").read_text(encoding="utf-8").lower()
    assert "torch>=" not in req
    assert "transformers @" not in req

def _read(path: Path):
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows

def _parent_target(out: Path, parent_id: str) -> str:
    for row in _read(out / "sft_parents.jsonl"):
        if row["id"] == parent_id:
            return row["target"]
    raise AssertionError(parent_id)

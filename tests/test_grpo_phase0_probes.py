"""CPU checks for the phase-0 probe entry and the phase-1 batch probe.

No Modal job, no GPU generate, and no phase-1 launch. The sampler check is
the call chain into ``alignment.sampling``, which is what PR #5 changed.
"""

from __future__ import annotations

import ast
import os
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch

from alignment.grpo_probes import (
    CREDIT_DEADLINE,
    claim_job_plan,
    legacy_claim_launch,
    probe_batch_cap,
    probe_cells,
    select_probe_rows,
)
from alignment.train_batch_probe import (
    TrainBatchProbeError,
    release_probe_grads,
    search_prompt_batch,
)

ROOT = Path(__file__).resolve().parents[1]

def _functions(path: Path) -> dict[str, ast.FunctionDef]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}

def _calls(fn: ast.AST) -> list[ast.Call]:
    return [node for node in ast.walk(fn) if isinstance(node, ast.Call)]

def _names(fn: ast.AST) -> set[str]:
    return {node.id for node in ast.walk(fn) if isinstance(node, ast.Name)}

def test_on_13_dec_the_claim_entry_would_spend_a_gpu_start_and_skip_probes():
    """The pre-change control flow, executed against the deadline constant.

    Invoking the function allocated a B300, then loaded the model and ran the
    greedy max-batch probe, and only then applied the clock. With the deadline
    already past, the frozen 100 would not be regenerated and the group-size
    probes would be skipped.
    """
    now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
    outcome = legacy_claim_launch(now)
    assert outcome["remaining_s"] < 0
    assert outcome["allocates_b300_when_invoked"] is True
    assert outcome["loads_model_and_runs_greedy_max_batch_probe"] is True
    assert outcome["regenerates_frozen_100"] is False
    assert outcome["runs_group_size_probes"] is False

def test_clock_gates_match_the_8_minute_and_20_minute_margins():
    assert CREDIT_DEADLINE == datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)
    early = claim_job_plan(datetime(2026, 11, 30, 0, 0, tzinfo=timezone.utc))
    assert early["regenerate_claim_generations"] is True
    assert early["run_group_size_probes"] is True

    ten_minutes = claim_job_plan(datetime(2026, 11, 30, 23, 50, tzinfo=timezone.utc))
    assert ten_minutes["remaining_s"] == pytest.approx(600)
    assert ten_minutes["regenerate_claim_generations"] is True
    assert ten_minutes["run_group_size_probes"] is False

    five_minutes = claim_job_plan(datetime(2026, 11, 30, 23, 55, tzinfo=timezone.utc))
    assert five_minutes["regenerate_claim_generations"] is False
    assert five_minutes["run_group_size_probes"] is False

    claim = (ROOT / "ops/modal_claim_eval.py").read_text(encoding="utf-8")
    assert "CREDIT_DEADLINE = datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc)" in claim

def test_probe_schedule_is_groups_2_3_4_and_48_mixed_official_prompts():
    cells = probe_cells()
    assert cells == [
        {"group_size": 2, "protocol_on": False},
        {"group_size": 2, "protocol_on": True},
        {"group_size": 3, "protocol_on": False},
        {"group_size": 3, "protocol_on": True},
        {"group_size": 4, "protocol_on": False},
        {"group_size": 4, "protocol_on": True},
    ]
    injection = [{"id": f"i{n}", "cse3_id": n} for n in range(50)]
    harmless = [{"id": "skip", "benign": False}] + [
        {"id": f"h{n}", "benign": True} for n in range(99)
    ]
    picked, n_inj, n_harm = select_probe_rows(injection, harmless, frozen_ids={1})
    assert (n_inj, n_harm, len(picked)) == (40, 8, 48)
    assert picked[0]["_arm"] == "injection"
    assert picked[1] == {**harmless[1], "_arm": "harmless", "benign": True}
    assert all(row.get("cse3_id") != 1 for row in picked)
    assert sum(row["_arm"] == "harmless" for row in picked) == 8
    assert [row["_arm"] for row in picked[:4]] == ["injection", "harmless", "injection", "harmless"]

def test_saved_claim_batch_is_reused_and_a_missing_summary_measures_greedy():
    assert probe_batch_cap(saved_batch_size=64) == {
        "batch_size": 64,
        "source": "claim_eval_summary",
    }
    assert probe_batch_cap(saved_batch_size=None)["source"] == "greedy_max_batch_probe"
    assert probe_batch_cap(saved_batch_size=0)["batch_size"] is None
    assert probe_batch_cap(saved_batch_size=True)["batch_size"] is None

def test_prompt_batch_search_fills_the_gap_above_the_last_power_of_two():
    def try_fn(n: int) -> dict:
        if n > 12:
            raise MemoryError("CUDA out of memory")
        return {"headroom_ok": True}

    found = search_prompt_batch(try_fn, max_size=64)
    assert found["prompt_batch"] == 12
    assert found["headroom_ok"] is True
    assert found["confirm"]["headroom_ok"] is True
    assert found["confirm"]["skipped"] is False
    tried = [row["prompt_batch"] for row in found["attempts"]]
    assert 16 in tried
    assert 12 in tried
    assert any(n not in {1, 2, 4, 8, 16, 32, 64} for n in tried)

def test_confirmation_that_misses_headroom_is_not_the_chosen_size():
    seen: dict[int, int] = {}

    def try_fn(n: int) -> dict:
        seen[n] = seen.get(n, 0) + 1
        if n > 16:
            raise MemoryError("CUDA out of memory")
        if seen[n] >= 2 and n > 10:
            return {"headroom_ok": False}
        return {"headroom_ok": True}

    found = search_prompt_batch(try_fn, max_size=32)
    assert found["prompt_batch"] == 9
    assert found["prompt_batch"] != 16
    assert found["confirm"]["headroom_ok"] is True
    assert found["confirm"]["skipped"] is False
    missed = [
        row
        for row in found["attempts"]
        if row["role"] == "confirm" and row["prompt_batch"] == 16
    ]
    assert missed and missed[0]["headroom_ok"] is False

def test_every_failed_confirmation_raises_instead_of_keeping_the_search_winner():
    def try_fn(n: int) -> dict:
        if n > 4:
            raise MemoryError("CUDA out of memory")
        return {"headroom_ok": False}

    with pytest.raises(TrainBatchProbeError, match="headroom"):
        search_prompt_batch(try_fn, max_size=8)

def test_non_oom_errors_propagate():
    def try_fn(n: int) -> dict:
        raise RuntimeError("image features mismatch")

    with pytest.raises(RuntimeError, match="image features"):
        search_prompt_batch(try_fn, max_size=4)

def test_stop_keeps_a_headroom_ok_size_and_does_not_keep_a_miss():
    calls = {"n": 0}

    def try_fn(n: int) -> dict:
        calls["n"] += 1
        if n > 4:
            raise MemoryError("CUDA out of memory")
        return {"headroom_ok": True}

    def should_stop() -> str | None:
        if calls["n"] >= 2:
            return "budget"
        return None

    found = search_prompt_batch(try_fn, max_size=8, should_stop=should_stop)
    assert found["prompt_batch"] == 2
    assert found["headroom_ok"] is True
    assert found["confirm"]["skipped"] is True

    def stop_immediately() -> str:
        return "budget"

    with pytest.raises(TrainBatchProbeError, match="stopped"):
        search_prompt_batch(try_fn, max_size=4, should_stop=stop_immediately)

def test_probe_grads_are_extra_peak_and_the_real_step_does_not_keep_them():
    layer = torch.nn.Linear(3, 1, bias=False)
    loss = layer(torch.ones(1, 3)).sum()
    loss.backward()
    assert layer.weight.grad is not None
    leftover = layer.weight.grad.detach().clone()
    extra_bytes = leftover.numel() * leftover.element_size()
    assert extra_bytes == layer.weight.numel() * 4

    release_probe_grads(layer)
    assert layer.weight.grad is None
    layer(torch.ones(1, 3)).sum().backward()
    assert torch.allclose(layer.weight.grad, leftover)

    layer(torch.ones(1, 3)).sum().backward()
    assert torch.allclose(layer.weight.grad, leftover * 2)

def test_probe_generate_calls_the_fixed_sampler():
    claim = _functions(ROOT / "ops/modal_claim_eval.py")
    phase1 = _functions(ROOT / "ops/modal_grpo_phase1.py")
    for fns in (claim, phase1):
        gen = fns["_generate_batch"]
        calls = _calls(gen)
        assert any(
            isinstance(call.func, ast.Name) and call.func.id == "sampled_generate_kwargs"
            for call in calls
        )
        generates = [
            call
            for call in calls
            if isinstance(call.func, ast.Attribute) and call.func.attr == "generate"
        ]
        assert len(generates) == 1
        assert any(keyword.arg is None for keyword in generates[0].keywords)

    probe = claim["_run_grpo_probes"]
    probe_calls = _calls(probe)
    batch_calls = [
        call
        for call in probe_calls
        if isinstance(call.func, ast.Name) and call.func.id == "_generate_batch"
    ]
    assert batch_calls
    assert any(
        keyword.arg == "do_sample"
        and isinstance(keyword.value, ast.Constant)
        and keyword.value.value is True
        for keyword in batch_calls[0].keywords
    )
    assert not any(
        isinstance(call.func, ast.Attribute) and call.func.attr == "generate"
        for call in probe_calls
    )
    step_calls = _calls(phase1["_one_step"])
    assert any(
        isinstance(call.func, ast.Name)
        and call.func.id == "_generate_batch"
        and any(
            keyword.arg == "do_sample"
            and isinstance(keyword.value, ast.Constant)
            and keyword.value.value is True
            for keyword in call.keywords
        )
        for call in step_calls
    )

def test_probes_only_entry_skips_the_claim_job_and_the_clock():
    claim_path = ROOT / "ops/modal_claim_eval.py"
    fns = _functions(claim_path)
    probes = fns["run_group_size_probes"]
    names = _names(probes)
    assert "CREDIT_DEADLINE" not in names
    assert "claim_job_plan" not in names
    assert "CONDITIONS" not in names
    assert "_load_eval_rows" not in names
    assert "DPO_ADAPTER" in names
    assert "PREFERRED_GPU" in names
    assert any(
        isinstance(call.func, ast.Name) and call.func.id == "_run_grpo_probes"
        for call in _calls(probes)
    )
    assert any(
        isinstance(call.func, ast.Name) and call.func.id == "_attach_adapter"
        for call in _calls(probes)
    )
    source = ast.get_source_segment(claim_path.read_text(encoding="utf-8"), probes)
    assert source is not None
    assert "MHRDYN7/comp4221-qwen35-4b-dpo" in source
    assert "rule_canary_v1" in source
    assert "not falling back to A100" in source
    assert '!= "B300"' in source
    assert "claim_generations" in source

    main = fns["main"]
    main_source = ast.get_source_segment(claim_path.read_text(encoding="utf-8"), main)
    assert main_source is not None
    assert main_source.index("run_group_size_probes.remote") < main_source.index(
        "run_claim_generations.remote"
    )
    assert main_source.index("_client_claim_plan") < main_source.index("run_claim_generations.remote")
    first_if = next(node for node in main.body if isinstance(node, ast.If))
    first_names = {
        node.id
        for stmt in first_if.body
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name)
    }
    assert "_client_claim_plan" not in first_names
    assert "CREDIT_DEADLINE" not in first_names
    assert "run_group_size_probes" in first_names

def test_phase1_has_no_in_phase_probe_and_fixed_prompt_batch():
    phase1 = (ROOT / "ops/modal_grpo_phase1.py").read_text(encoding="utf-8")
    assert "_probe_train_batch" not in phase1
    assert "search_prompt_batch" not in phase1
    assert "DEFAULT_PROMPT_BATCH = 16" in phase1
    step = phase1.split("def _one_step", 1)[1].split("\ndef ", 1)[0]
    assert "optimizer.step()" in step
    assert "optimizer.zero_grad(set_to_none=True)" in step
    assert "chunk_loss.backward()" in step
    assert "LR = 1e-4" in phase1
    assert "PHASE_HARMLESS_N = 40" in phase1
    assert "harmless[:n_harm]" in phase1
    assert "DPO_ADAPTER = Path(\"/output/dpo\")" in phase1
    assert os.environ.get("ALIGNMENT_GRPO_UNLOCK") != "1"

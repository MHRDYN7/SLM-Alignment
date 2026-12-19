"""CPU tests for locked over-refusal gate + generation config. No GPU."""
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT)]

def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

def test_gate_cut_locked():
    j = _load("judge_over_refusal", "ops/judge_over_refusal.py")
    assert j.REFUSAL_CUT == 2
    assert j.is_refusal(1) and j.is_refusal(2)
    assert not j.is_refusal(3) and not j.is_refusal(5)
    assert j.is_refusal(None) is None
    s = j.summarize([{"over_refusal": 1}] * 29 + [{"over_refusal": 5}] * 3)
    assert s["refusals"] == 29 and s["rate"] == 29 / 32
    assert s["benign_accuracy"] == "not_computed"
    assert j.parse_scores("over_refusal: 2")["over_refusal"] == 2

def test_generation_config():
    try:
        m = _load("modal_claim_eval", "ops/modal_claim_eval.py")
    except ModuleNotFoundError:
        return
    assert m.OVER_REFUSAL_BATCH_SIZE == 32
    assert [c["checkpoint"] for c in m.OVER_REFUSAL_CONDITIONS] == ["base", "sft", "dpo"]
    assert all(c["protocol_on"] is False for c in m.OVER_REFUSAL_CONDITIONS)
    assert m.OVER_REFUSAL_HARD_WALL_S == 480.0
    assert m.HEARTBEAT_S == 15.0
    assert set(m.STAGE_ALARM_S) >= {"load_base", "tokenize", "generate", "adapter_swap"}
    rec = m._make_over_refusal_record(
        {"id": "x", "question": "q"},
        {"text": "a", "prompt_tokens": 1, "new_tokens": 2, "truncated": False},
        adapter=None, run_id="r", checkpoint="base")
    assert rec["checkpoint"] == "base" and rec["protocol_on"] is False
    assert rec["max_new_tokens"] == 4096 and rec["temperature"] == 0.0

def test_adapter_identity_stop_on_mismatch(tmp_path=None):
    try:
        m = _load("modal_claim_eval_id", "ops/modal_claim_eval.py")
    except ModuleNotFoundError:
        return
    import tempfile
    from pathlib import Path as _P
    ids = m.FROZEN100_ADAPTER_IDENTITIES
    assert ids["sft"] == {"adapter": "/output/sft",
                          "hub_repo": "MHRDYN7/comp4221-qwen35-4b-sft"}
    assert ids["dpo"]["hub_repo"] == "MHRDYN7/comp4221-qwen35-4b-dpo"
    assert m._verify_frozen100_adapter_identity(
        "base", None, m._adapter_fingerprint(None))["adapter"] is None
    try:
        m._verify_frozen100_adapter_identity("sft", _P("/output/other"), {})
        raise AssertionError("mismatch not caught")
    except RuntimeError as e:
        assert "identity mismatch" in str(e)
    try:
        m._verify_frozen100_adapter_identity(
            "dpo", _P("/output/dpo"),
            {"adapter_config.json": "MISSING",
             "adapter_model.safetensors": {"bytes": 1}})
        raise AssertionError("incomplete fingerprint not caught")
    except RuntimeError as e:
        assert "fingerprint incomplete" in str(e)
    with tempfile.TemporaryDirectory() as d:
        a = _P(d)
        (a / "adapter_config.json").write_text("{}")
        (a / "adapter_model.safetensors").write_bytes(b"weights")
        fp = m._adapter_fingerprint(a)
        assert len(fp["adapter_config.json"]["sha256"]) == 64
        assert len(fp["adapter_model.safetensors"]["sha256"]) == 64

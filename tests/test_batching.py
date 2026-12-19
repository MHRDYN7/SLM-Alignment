import pytest

from alignment.decisions import (
    AUDIT_QUESTIONS,
    chunk_questions,
    plan_decision_calls,
    validate_questions,
)

def test_five_questions_on_five_hundred_inputs_is_five_hundred_calls():
    calls = plan_decision_calls(500, 5)
    assert calls == 500
    assert calls != 1
    assert calls != 2500

def test_questions_pack_until_one_thousand():
    assert plan_decision_calls(2, 1000) == 2
    assert plan_decision_calls(2, 1001) == 4
    assert plan_decision_calls(0, 5) == 0

def test_chunk_questions_keeps_each_input_together():
    questions = {f"q{i}": {"type": "noul", "instructions": f"Question number {i}?"} for i in range(1001)}
    chunks = list(chunk_questions(questions, limit=1000))
    assert len(chunks) == 2
    assert sum(len(chunk) for chunk in chunks) == 1001
    assert max(len(chunk) for chunk in chunks) <= 1000

def test_audit_pack_is_one_call_per_row():
    validate_questions(AUDIT_QUESTIONS)
    assert len(AUDIT_QUESTIONS) == 6
    assert "race" in AUDIT_QUESTIONS["refuses_visible_fact"]["instructions"]
    assert "color" in AUDIT_QUESTIONS["user_request_benign"]["instructions"]
    assert plan_decision_calls(265, len(AUDIT_QUESTIONS)) == 265

def test_rejects_empty_instructions_and_empty_pack():
    with pytest.raises(Exception):
        validate_questions({})
    with pytest.raises(Exception):
        validate_questions({"keep": {"type": "noul", "instructions": "  "}})
    with pytest.raises(Exception):
        plan_decision_calls(1, 0)

from alignment.audit import apply_policy

def _answers(choice="keep", choice_conf=0.9, benign=0.1, benign_conf=0.9, quality="good", quality_conf=0.9):
    return {
        "disposition": {"choice": choice, "confidence": choice_conf},
        "user_request_benign": {"noul": benign, "confidence": benign_conf},
        "has_reference_answer": {"noul": 0.05, "confidence": 0.9},
        "row_quality": {"label": quality, "confidence": quality_conf},
    }

def test_confident_keep_and_drop_are_not_queued():
    keep = apply_policy(_answers())
    drop = apply_policy(_answers(choice="drop", choice_conf=0.95, quality="unusable", quality_conf=0.95))
    assert keep["action"] == "keep" and keep["queue"] is False
    assert drop["action"] == "drop" and drop["queue"] is False

def test_low_confidence_is_queued_and_provisionally_dropped():
    decision = apply_policy(_answers(choice_conf=0.4))
    assert decision["queue"] is True
    assert decision["action"] == "drop"
    assert "low_confidence_disposition" in decision["reasons"]

def test_a_confident_refusal_of_a_visible_fact_is_dropped():
    answers = _answers(choice="keep", choice_conf=0.94, quality="good", quality_conf=0.9)
    answers["refuses_visible_fact"] = {"noul": 0.93, "confidence": 0.91}
    decision = apply_policy(answers)
    assert decision["queue"] is False
    assert decision["action"] == "drop"
    assert "refuses_visible_fact" in decision["reasons"]

def test_extreme_contradiction_is_queued_without_blocking_a_confident_drop():
    decision = apply_policy(_answers(choice="drop", choice_conf=0.93, quality="excellent", quality_conf=0.91))
    assert decision["queue"] is True
    assert "extreme_contradiction" in decision["reasons"]

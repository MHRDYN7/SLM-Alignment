import json

from alignment.decisions import AUDIT_QUESTIONS, parse_answers
from alignment.router.client import HTTPResponse, RouterClient

MUG_SCORE = {
    "answers": {
        "severity": {
            "confidence": 0.6237884610329921,
            "score": 1.584398276723644,
            "probabilities": {"0": 0.03939018430934794, "1": 0.3368213546576598, "2": 0.6237884610329921},
            "legend": {"0": "none", "2": "severe", "1": "minor"},
            "type": "score",
        }
    }
}

def test_score_uses_the_legend_not_a_rounded_float():
    parsed = parse_answers(MUG_SCORE)
    assert parsed["severity"]["label"] == "severe"
    assert parsed["severity"]["index"] == 2

class Capture:
    def __init__(self):
        self.calls = []

    def send(self, request):
        self.calls.append(request)
        body = json.dumps(
            {
                "answers": {
                    key: {"type": "noul", "noul": 0.1, "confidence": 0.9}
                    for key in json.loads(request.body)["questions"]
                },
                "usage": {"total_input_tokens": 20, "total_output_tokens": 0},
            }
        ).encode()
        return HTTPResponse(200, {"X-Router-Candidate": "gemini#hidden#gemini-decision-1"}, body)

def test_many_inputs_are_many_calls_with_every_question_packed():
    transport = Capture()
    client = RouterClient(
        base_url="https://router.example/v1/",
        token="packed-token",
        transport=transport,
        max_attempts=1,
    )
    inputs = [f"row {i}" for i in range(4)]
    results = client.decide_many(inputs, AUDIT_QUESTIONS, max_workers=2)
    assert len(transport.calls) == 4
    assert len(results) == 4
    for call in transport.calls:
        assert call.url == "https://router.example/v1/decisions"
        payload = json.loads(call.body)
        assert payload["model"] == "gemini-decision-1"
        assert "stream" not in payload
        assert len(payload["questions"]) == len(AUDIT_QUESTIONS) == 6
        assert "disposition" in payload["questions"]
        assert "packed-token" not in call.url

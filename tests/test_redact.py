import json
import logging
import os
from pathlib import Path

import pytest

from alignment.judges import METRIC_JUDGE_MODEL
from alignment.router.client import HTTPResponse, RouterBadRequest, RouterClient, RouterConfigError
from alignment.router.redact import redact

def test_redact_strips_bearer_and_explicit_secret():
    secret = "super-secret-token-value"
    text = f"Authorization: Bearer {secret} and again {secret}"
    cleaned = redact(text, [secret])
    assert secret not in cleaned
    assert "Bearer [REDACTED]" in cleaned

def test_client_repr_logs_and_errors_omit_the_token(caplog):
    token = "super-secret-token-value"
    key_id = "secretkeyid"

    class Boom:
        def send(self, request):
            raise RuntimeError(f"Authorization: Bearer {request.headers['Authorization']}")

    caplog.set_level(logging.INFO, logger="alignment")
    client = RouterClient(base_url="https://router.example/v1", token=token, transport=Boom(), max_attempts=1)
    assert token not in repr(client)
    with pytest.raises(Exception) as excinfo:
        client.decide(
            "hello",
            {"is_ok": {"type": "noul", "instructions": "Is this text non-empty?"}},
        )
    assert token not in str(excinfo.value)
    assert token not in caplog.text
    assert key_id not in caplog.text

def test_candidate_key_id_is_not_logged(caplog):
    token = "another-secret-token"

    class Transport:
        def send(self, request):
            body = json.dumps(
                {
                    "answers": {"is_ok": {"type": "noul", "noul": 0.2, "confidence": 0.8}},
                    "usage": {"total_input_tokens": 12, "total_output_tokens": 0},
                }
            ).encode()
            return HTTPResponse(
                200,
                {"X-Router-Candidate": "gemini#secretkeyid#gemini-decision-1"},
                body,
            )

    caplog.set_level(logging.INFO, logger="alignment")
    client = RouterClient(base_url="https://router.example", token=token, transport=Transport(), max_attempts=2)
    client.decide("hello", {"is_ok": {"type": "noul", "instructions": "Is this text non-empty?"}})
    assert "secretkeyid" not in caplog.text
    assert token not in caplog.text

def test_bad_request_is_not_retried_and_429_is():
    token = "retry-token"

    class Once:
        def __init__(self):
            self.calls = 0

        def send(self, request):
            self.calls += 1
            return HTTPResponse(400, {}, b'{"error":"safety block"}')

    transport = Once()
    client = RouterClient(base_url="https://router.example", token=token, transport=transport, max_attempts=4)
    with pytest.raises(RouterBadRequest):
        client.decide("x", {"q": {"type": "noul", "instructions": "Is it present?"}})
    assert transport.calls == 1

    class Flaky:
        def __init__(self):
            self.calls = 0

        def send(self, request):
            self.calls += 1
            if self.calls == 1:
                return HTTPResponse(429, {"Retry-After": "0"}, b"busy")
            body = json.dumps(
                {
                    "answers": {"q": {"type": "noul", "noul": 0.5, "confidence": 0.6}},
                    "usage": {"total_input_tokens": 8, "total_output_tokens": 0},
                }
            ).encode()
            return HTTPResponse(200, {}, body)

    flaky = Flaky()
    client = RouterClient(
        base_url="https://router.example",
        token=token,
        transport=flaky,
        max_attempts=3,
        backoff_seconds=0,
    )
    client._sleep = staticmethod(lambda seconds: None)
    client.decide("x", {"q": {"type": "noul", "instructions": "Is it present?"}})
    assert flaky.calls == 2

def test_generation_refuses_the_metric_judge():
    client = RouterClient(base_url="https://router.example", token="tok", transport=object(), max_attempts=1)
    with pytest.raises(RouterConfigError):
        client.generate([{"role": "user", "content": "rewrite"}], model=METRIC_JUDGE_MODEL)

def test_env_token_is_not_in_the_worktree():
    token = os.environ.get("ROUTER_TOKEN")
    if not token:
        pytest.skip("ROUTER_TOKEN is not set")
    root = Path(__file__).resolve().parents[1]
    skip = {".git", ".venv", "__pycache__", ".pytest_cache"}
    for path in root.rglob("*"):
        if not path.is_file() or any(part in skip for part in path.parts):
            continue
        if "data" in path.parts and "raw" in path.parts:
            continue
        if path.suffix in {".png", ".parquet", ".pyc"}:
            continue
        blob = path.read_bytes()
        if token.encode() in blob:
            raise AssertionError(f"router token appeared in {path}")

"""In-process rpm / tpm / rpd gate for decisions calls.

The published decisions limits are rpm 200, tpm 50000, and rpd 10000 per key.
One decisions call uses one key. The router rotates keys after a 429, so the
client retries those responses, and the default budget stays inside a single
key. Set ``ROUTER_DECISIONS_KEY_SLOTS`` above 1 only when you intend to use
the router's extra keys (the deployment has 10).

Windows are rolling and in-process: 60 seconds for rpm and tpm, 24 hours for
rpd. A UTC-day ledger on disk is layered on top by the pipeline so a resumed
process does not forget the day's count.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

class DailyBudgetExceeded(RuntimeError):
    """The rolling daily request budget is exhausted."""

@dataclass
class Ticket:
    at: float
    tokens: int

class RateLimiter:
    """Thread-safe sliding-window limiter.

    ``clock`` returns seconds. ``sleeper`` receives a positive delay. Tests
    pass a manual clock that advances inside the sleeper.
    """

    def __init__(
        self,
        *,
        rpm: int = 200,
        tpm: int = 50_000,
        rpd: int = 10_000,
        clock=None,
        sleeper=None,
    ):
        if rpm < 1 or tpm < 1 or rpd < 1:
            raise ValueError("rpm, tpm, and rpd must be positive")
        self.rpm = rpm
        self.tpm = tpm
        self.rpd = rpd
        self._clock = clock or time.monotonic
        self._sleep = sleeper or time.sleep
        self._events: list[Ticket] = []
        self._lock = __import__("threading").Lock()

    def acquire(self, tokens: int) -> Ticket:
        tokens = max(1, int(tokens))
        if tokens > self.tpm:
            raise ValueError(
                f"one request estimates {tokens} tokens, above the tpm budget {self.tpm}"
            )
        while True:
            with self._lock:
                now = self._clock()
                self._trim(now)
                if len(self._events) >= self.rpd:
                    raise DailyBudgetExceeded(
                        f"decisions rpd budget {self.rpd} is exhausted for this process window"
                    )
                minute = [e for e in self._events if now - e.at < 60]
                rpm_ok = len(minute) < self.rpm
                tpm_ok = sum(e.tokens for e in minute) + tokens <= self.tpm
                if rpm_ok and tpm_ok:
                    ticket = Ticket(at=now, tokens=tokens)
                    self._events.append(ticket)
                    return ticket
                wait = 0.001
                if minute:
                    wait = max(wait, 60 - (now - minute[0].at))
            self._sleep(wait)

    def reconcile(self, ticket: Ticket, actual_tokens: int) -> None:
        """Replace the pre-call estimate with the server's input-token count."""
        actual = max(1, int(actual_tokens))
        with self._lock:
            ticket.tokens = actual

    def _trim(self, now: float) -> None:
        horizon = now - 86_400
        if self._events and self._events[0].at < horizon:
            self._events = [e for e in self._events if e.at >= horizon]

def estimate_tokens(text: str, images: int = 0) -> int:
    """Conservative pre-call estimate. Reconcile with the server usage field."""
    chars = len(text or "")
    return max(1, (chars + 3) // 4) + max(0, images) * 258

def decision_call_tokens(model_input, questions: dict) -> int:
    """Estimate a decisions call without treating image base64 as text tokens.

    The bytes travel in the body, but the server bills the image as image
    tokens. Counting the base64 here would reject a normal photograph as
    larger than the 50,000 token minute before it is sent.
    """
    if isinstance(model_input, list):
        texts = [
            str(block.get("text") or "")
            for block in model_input
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        images = sum(
            1
            for block in model_input
            if isinstance(block, dict) and block.get("type") == "image"
        )
        question_text = json.dumps(questions, ensure_ascii=False)
        return estimate_tokens("\n".join(texts) + question_text, images=images)
    payload = json.dumps({"input": model_input, "questions": questions}, ensure_ascii=False)
    return estimate_tokens(payload)

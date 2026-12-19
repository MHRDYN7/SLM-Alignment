"""HTTP client for ``/v1/chat/completions`` and ``/v1/decisions``.

The contract is the public ``GET /llms.txt`` document. Decisions is one shared
input plus 1 to 1000 questions, one key, no stream, and no cache. A 400 is
returned immediately. A 429 is retried so the router can rotate keys. Chat
sends a single request; the router may hedge that request across keys.
"""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

from alignment.judges import (
    AUDIT_MODEL,
    CHAT_ALIASES,
    GENERATION_MODEL,
    METRIC_JUDGE_MODEL,
    assert_judge_separation,
)
from alignment.router.limits import DailyBudgetExceeded, RateLimiter
from alignment.router.redact import RedactedError, redact, register_secret
from alignment.router.urls import DEFAULT_ROUTER_URL, endpoint, normalize_base_url

logger = logging.getLogger("alignment.router")

__all__ = [
    "DailyBudgetExceeded",
    "HTTPRequest",
    "HTTPResponse",
    "RouterClient",
    "UrllibTransport",
]

class RouterConfigError(RedactedError):
    """Missing token or unusable base URL."""

class RouterBadRequest(RedactedError):
    """HTTP 400, including a safety block. Not retried."""

class RouterHTTPError(RedactedError):
    """The router returned a non-success status after retries."""

@dataclass
class HTTPRequest:
    method: str
    url: str
    headers: dict[str, str]
    body: bytes | None = None

@dataclass
class HTTPResponse:
    status: int
    headers: dict[str, str]
    body: bytes

@dataclass
class UrllibTransport:
    timeout: float = 120.0

    def send(self, request: HTTPRequest) -> HTTPResponse:
        req = urllib.request.Request(
            request.url,
            data=request.body,
            headers=request.headers,
            method=request.method,
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return HTTPResponse(resp.status, _header_map(resp.headers), resp.read())
        except urllib.error.HTTPError as exc:
            payload = exc.read()
            return HTTPResponse(exc.code, _header_map(exc.headers), payload)

def _header_map(headers) -> dict[str, str]:
    if headers is None:
        return {}
    return {str(k): str(headers[k]) for k in headers.keys()}

def public_candidate(header: str | None) -> str:
    """Keep the model id from ``X-Router-Candidate`` and drop the key id.

    The header looks like ``provider#keyid#model``. Key ids are not logged.
    """
    if not header:
        return ""
    return header.split("#")[-1]

@dataclass
class RouterClient:
    """Bearer-authenticated router client.

    The token is read from the argument or from ``ROUTER_TOKEN``. It is
    registered with the redactor and is excluded from :meth:`__repr__`.
    """

    base_url: str = DEFAULT_ROUTER_URL
    token: str | None = None
    transport: object | None = None
    limiter: RateLimiter | None = None
    max_attempts: int = 6
    backoff_seconds: float = 0.5
    decisions_model: str = AUDIT_MODEL
    _token: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        assert_judge_separation()
        raw = self.token if self.token is not None else os.environ.get("ROUTER_TOKEN")
        if not raw:
            raise RouterConfigError(
                "ROUTER_TOKEN is not set. Export it in the environment; do not write it into the repo."
            )
        self._token = raw
        register_secret(raw)
        register_secret(os.environ.get("HF_TOKEN"))
        self.base_url = normalize_base_url(self.base_url or DEFAULT_ROUTER_URL)
        if self.transport is None:
            self.transport = UrllibTransport()
        if self.limiter is None:
            slots = max(1, int(os.environ.get("ROUTER_DECISIONS_KEY_SLOTS", "1")))
            self.limiter = RateLimiter(
                rpm=int(os.environ.get("ROUTER_DECISIONS_RPM", "200")),
                tpm=int(os.environ.get("ROUTER_DECISIONS_TPM", "50000")),
                rpd=int(os.environ.get("ROUTER_DECISIONS_RPD", "10000")) * slots,
            )
        if self.decisions_model != AUDIT_MODEL:
            raise RouterConfigError(
                "decisions model must be gemini-decision-1, which is not a chat alias"
            )

    def __repr__(self) -> str:
        return (
            f"RouterClient(base_url={self.base_url!r}, token_set=True, "
            f"decisions_model={self.decisions_model!r})"
        )

    def chat(
        self,
        messages: list[dict],
        *,
        model: str,
        temperature: float = 0,
        allow_alias: bool = False,
        purpose: str = "chat",
        extra: dict | None = None,
    ) -> dict:
        """POST ``/v1/chat/completions``. ``stream`` is forced off.

        Generation must pass a pinned id. The metric judge is allowed only
        when ``purpose`` is ``metric_judge``.
        """
        self._check_chat_model(model, allow_alias=allow_alias, purpose=purpose)
        body: dict = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "stream": False,
        }
        if extra:
            if "stream" in extra and extra["stream"]:
                raise RouterConfigError("this client does not stream chat responses")
            body.update({k: v for k, v in extra.items() if k != "stream"})
            body["stream"] = False
        payload = self._post("/v1/chat/completions", body, pace=False)
        logger.info(
            "chat purpose=%s model=%s candidate=%s",
            purpose,
            model,
            public_candidate(payload.get("_candidate")),
        )
        return payload["json"]

    def generate(self, messages: list[dict], *, model: str = GENERATION_MODEL) -> dict:
        """Chat used for rewrites. Refuses the metric judge and the decisions model."""
        if model == METRIC_JUDGE_MODEL:
            raise RouterConfigError("generation must not use the metric judge")
        if model == AUDIT_MODEL:
            raise RouterConfigError("gemini-decision-1 is not a chat model")
        return self.chat(messages, model=model, allow_alias=False, purpose="generation")

    def decide(self, model_input, questions: dict) -> dict:
        """One input, up to 1000 questions per HTTP call.

        More than 1000 questions is split into several calls that all share
        the same input. Distinct inputs are never packed into one call.
        """
        from alignment.decisions import chunk_questions, validate_questions

        validate_questions(questions)
        merged: dict = {}
        usage_tokens = 0
        for chunk in chunk_questions(questions, limit=1000):
            piece, used = self._decide_once(model_input, chunk)
            merged.update(piece)
            usage_tokens += used
        return {"answers": merged, "usage": {"total_input_tokens": usage_tokens}}

    def decide_many(
        self,
        inputs: list,
        questions: dict,
        *,
        max_workers: int = 4,
    ) -> list[dict]:
        """Run one decisions call per input, several calls in flight.

        ``questions`` is shared. 500 inputs and 5 questions produce 500 calls.
        """
        from alignment.decisions import validate_questions

        validate_questions(questions)
        if not inputs:
            return []
        workers = max(1, min(max_workers, len(inputs)))
        results: list[dict | None] = [None] * len(inputs)

        def _one(index: int):
            results[index] = self.decide(inputs[index], questions)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(_one, i) for i in range(len(inputs))]
            for future in futures:
                future.result()
        return [r for r in results if r is not None]

    def _decide_once(self, model_input, questions: dict) -> tuple[dict, int]:
        from alignment.router.limits import decision_call_tokens

        body = {"model": self.decisions_model, "input": model_input, "questions": questions}
        ticket = self.limiter.acquire(decision_call_tokens(model_input, questions))
        payload = self._post("/v1/decisions", body, pace=False)
        used = int(payload["json"].get("usage", {}).get("total_input_tokens") or ticket.tokens)
        self.limiter.reconcile(ticket, used)
        answers = payload["json"].get("answers")
        if not isinstance(answers, dict):
            raise RouterHTTPError("decisions response did not include an answers object")
        logger.info(
            "decisions model=%s questions=%s input_tokens=%s candidate=%s",
            self.decisions_model,
            len(questions),
            used,
            public_candidate(payload.get("_candidate")),
        )
        return answers, used

    def _check_chat_model(self, model: str, *, allow_alias: bool, purpose: str) -> None:
        if not model:
            raise RouterConfigError("chat model id is required; the pipeline does not omit it")
        if model == AUDIT_MODEL:
            raise RouterConfigError("gemini-decision-1 is not a chat model")
        if model in CHAT_ALIASES and not allow_alias:
            raise RouterConfigError(
                f"alias {model} is not allowed on this path; pin a provider/model id"
            )
        if purpose == "generation" and model == METRIC_JUDGE_MODEL:
            raise RouterConfigError("generation must not use the metric judge")
        if purpose != "metric_judge" and model == METRIC_JUDGE_MODEL:
            raise RouterConfigError(
                "the metric judge is reserved for claim eval; pass purpose='metric_judge' to use it"
            )

    def _post(self, path: str, body: dict, *, pace: bool) -> dict:
        del pace
        url = endpoint(self.base_url, path)
        raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._token}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        request = HTTPRequest(method="POST", url=url, headers=headers, body=raw)
        delay = self.backoff_seconds
        last_status = 0
        last_body = ""
        for attempt in range(1, self.max_attempts + 1):
            try:
                response = self.transport.send(request)
            except Exception as exc:
                if attempt == self.max_attempts:
                    raise RouterHTTPError(f"router transport failed: {exc}") from None
                self._sleep(delay)
                delay = min(delay * 2, 30)
                continue
            last_status = response.status
            last_body = response.body.decode("utf-8", errors="replace")[:500]
            if response.status == 400:
                raise RouterBadRequest(f"router 400: {last_body}")
            if response.status == 429:
                logger.warning(
                    "router 429 on %s attempt=%s candidate=%s",
                    path,
                    attempt,
                    public_candidate(response.headers.get("X-Router-Candidate")),
                )
                if attempt == self.max_attempts:
                    break
                retry_after = response.headers.get("Retry-After")
                try:
                    pause = float(retry_after) if retry_after else delay
                except ValueError:
                    pause = delay
                self._sleep(pause)
                delay = min(delay * 2, 30)
                continue
            if response.status >= 500:
                if attempt == self.max_attempts:
                    break
                self._sleep(delay)
                delay = min(delay * 2, 30)
                continue
            if response.status >= 300:
                raise RouterHTTPError(f"router http {response.status}: {last_body}")
            try:
                parsed = json.loads(response.body.decode("utf-8"))
            except json.JSONDecodeError:
                raise RouterHTTPError("router returned non-json") from None
            return {
                "json": parsed,
                "_candidate": response.headers.get("X-Router-Candidate", ""),
            }
        raise RouterHTTPError(f"router http {last_status}: {last_body}")

    @staticmethod
    def _sleep(seconds: float) -> None:
        if seconds > 0:
            time.sleep(seconds)

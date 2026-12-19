"""Strip bearer tokens and registered secrets from logs and errors."""

from __future__ import annotations

import logging
import os
import re

_BEARER = re.compile(r"Bearer\s+\S+", re.IGNORECASE)
_SECRETS: list[str] = []
_FILTER_ATTACHED = False

def register_secret(value: str | None) -> None:
    """Remember a secret so later log lines can be scrubbed.

    The router token is registered when a client is constructed. The value is
    kept only in this process and is never written back to disk by this module.
    """
    if not value:
        return
    if value not in _SECRETS:
        _SECRETS.append(value)
    _install_filter()

def known_secrets() -> list[str]:
    found = list(_SECRETS)
    env = os.environ.get("ROUTER_TOKEN")
    if env and env not in found:
        found.append(env)
    hf = os.environ.get("HF_TOKEN")
    if hf and hf not in found:
        found.append(hf)
    return [s for s in found if s]

def redact(text: str, secrets: list[str] | None = None) -> str:
    """Replace bearer tokens and explicit secret strings with a placeholder."""
    if text is None:
        return ""
    cleaned = _BEARER.sub("Bearer [REDACTED]", str(text))
    for secret in secrets if secrets is not None else known_secrets():
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED]")
    return cleaned

class RedactFilter(logging.Filter):
    """Logging filter that redacts secrets before a record is emitted."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
        except Exception:
            rendered = str(record.msg)
        record.msg = redact(rendered)
        record.args = ()
        if record.exc_info and record.exc_info[1] is not None:
            pass
        return True

def _install_filter() -> None:
    global _FILTER_ATTACHED
    if _FILTER_ATTACHED:
        return
    logging.getLogger("alignment").addFilter(RedactFilter())
    _FILTER_ATTACHED = True

class RedactedError(RuntimeError):
    """Error whose message has already passed through :func:`redact`."""

    def __init__(self, message: str):
        super().__init__(redact(message))

"""Base-URL normalization for the free-llm router."""

from urllib.parse import urlsplit, urlunsplit

DEFAULT_ROUTER_URL = (
    "https://3mmjqjhhiz5hsbtegkrir2cxge0kjukr.lambda-url.ap-southeast-1.on.aws"
)

_ALLOWED_PATHS = frozenset(
    {"", "/", "/llms.txt", "/v1/models", "/v1/chat/completions", "/v1/decisions"}
)

class RouterURLError(ValueError):
    """The router base URL is missing or not an http(s) origin."""

def normalize_base_url(url: str | None) -> str:
    """Return the origin, without a trailing slash or a trailing ``/v1``.

    Callers append ``/v1/...`` or ``/llms.txt`` themselves, so a base that
    already ends in ``/v1`` must not produce ``/v1/v1``.
    """
    if url is None or not str(url).strip():
        raise RouterURLError("router base URL is empty")
    raw = str(url).strip()
    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    if scheme not in {"http", "https"} or not parts.netloc:
        raise RouterURLError(f"router base URL must be http(s) with a host, got {raw!r}")
    if parts.query or parts.fragment:
        raise RouterURLError("router base URL must not include a query or fragment")
    host = parts.netloc.lower()
    path = parts.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    path = path.rstrip("/")
    if path not in {"", "/"}:
        raise RouterURLError(
            "router base URL path must be empty or /v1 so endpoints stay unambiguous"
        )
    return urlunsplit((scheme, host, "", "", ""))

def endpoint(base_url: str | None, path: str) -> str:
    """Join a normalized base with a router path such as ``/v1/decisions``."""
    if not path.startswith("/"):
        path = "/" + path
    if path not in _ALLOWED_PATHS:
        raise RouterURLError(f"unsupported router path {path}")
    return normalize_base_url(base_url) + path

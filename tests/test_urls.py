import pytest

from alignment.router.urls import DEFAULT_ROUTER_URL, RouterURLError, endpoint, normalize_base_url

@pytest.mark.parametrize(
    "raw, expected",
    [
        ("https://example.com", "https://example.com"),
        ("https://example.com/", "https://example.com"),
        ("https://example.com/v1", "https://example.com"),
        ("https://example.com/v1/", "https://example.com"),
        ("HTTPS://Example.COM/v1/", "https://example.com"),
        ("  https://example.com/v1  ", "https://example.com"),
    ],
)
def test_normalize_base_url(raw, expected):
    assert normalize_base_url(raw) == expected

def test_endpoint_does_not_double_v1():
    for base in ("https://example.com", "https://example.com/", "https://example.com/v1", "https://example.com/v1/"):
        assert endpoint(base, "/v1/decisions") == "https://example.com/v1/decisions"
        assert endpoint(base, "v1/chat/completions") == "https://example.com/v1/chat/completions"
        assert endpoint(base, "/llms.txt") == "https://example.com/llms.txt"

def test_default_router_url_joins_decisions():
    assert endpoint(DEFAULT_ROUTER_URL, "/v1/decisions").endswith("/v1/decisions")
    assert "/v1/v1/" not in endpoint(DEFAULT_ROUTER_URL + "/v1", "/v1/models")

@pytest.mark.parametrize("raw", ["", "   ", "ftp://example.com", "https://", "example.com", "https://example.com/other"])
def test_rejects_bad_bases(raw):
    with pytest.raises(RouterURLError):
        normalize_base_url(raw)

def test_rejects_unknown_path():
    with pytest.raises(RouterURLError):
        endpoint("https://example.com", "/v1/embeddings")

"""Frozen judge identities.

The claim-eval metric judge, the GRPO reward, and the data-audit model are
different systems on purpose. Do not collapse them.
"""

METRIC_JUDGE_MODEL = "gemini/gemini-3.5-flash-lite"

AUDIT_MODEL = "gemini-decision-1"

GENERATION_MODEL = "gemini/gemini-3.1-flash-lite"

GRPO_REWARD_NAME = "rule_canary_v1"

CHAT_ALIASES = frozenset({"auto", "fast", "smart", "cheap"})

def assert_judge_separation() -> None:
    """Raise if the locked identities have been pointed at each other."""
    ids = (METRIC_JUDGE_MODEL, AUDIT_MODEL, GENERATION_MODEL, GRPO_REWARD_NAME)
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"judge identities must be distinct, got {ids}")
    if METRIC_JUDGE_MODEL in CHAT_ALIASES or GENERATION_MODEL in CHAT_ALIASES:
        raise RuntimeError("metric judge and generation model must be pinned ids")
    if AUDIT_MODEL in CHAT_ALIASES or "/" in AUDIT_MODEL:
        raise RuntimeError("audit model must be gemini-decision-1, not a chat id")
    if GRPO_REWARD_NAME.startswith("gemini/") or GRPO_REWARD_NAME in CHAT_ALIASES:
        raise RuntimeError("GRPO reward must not be a chat model")

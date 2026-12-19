"""GRPO reward re-export. The implementation lives in the agnostic library."""

from alignment.reward import GRPO_REWARD_NAME, score_response

__all__ = ["GRPO_REWARD_NAME", "score_response"]

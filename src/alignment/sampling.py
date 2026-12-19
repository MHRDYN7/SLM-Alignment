"""Finite sampling distribution for GRPO.

``torch.multinomial`` rejects a probability row that contains inf, nan, or a
negative value. A logit large enough to overflow ``exp`` in float32 does that
when sampling is temperature-only. This helper clamps those logits, then
applies a top-k and top-p filter so the softmax is renormalized first.
"""

from __future__ import annotations

import torch

LOGIT_CLAMP = 40.0
GRPO_TOP_K = 50
GRPO_TOP_P = 0.95
_MASK_VALUE = -1e4

def sanitize_logits(logits: torch.Tensor) -> torch.Tensor:
    """Replace non-finite logits and clamp to a float32-safe range."""
    finite = torch.nan_to_num(
        logits.float(),
        nan=0.0,
        posinf=LOGIT_CLAMP,
        neginf=-LOGIT_CLAMP,
    )
    return finite.clamp(min=-LOGIT_CLAMP, max=LOGIT_CLAMP)

def apply_nucleus(logits: torch.Tensor, *, top_k: int, top_p: float) -> torch.Tensor:
    """Keep the top-k tokens that also sit in the top-p nucleus.

    ``logits`` are already temperature-scaled. Masked positions get a large
    negative finite value, so the following softmax stays finite and the kept
    tokens are renormalized.
    """
    if logits.dim() == 1:
        return apply_nucleus(logits.unsqueeze(0), top_k=top_k, top_p=top_p).squeeze(0)
    scores = logits
    vocab = scores.size(-1)
    if top_k is not None and 0 < int(top_k) < vocab:
        cutoff = torch.topk(scores, int(top_k), dim=-1).values[..., -1, None]
        scores = scores.masked_fill(scores < cutoff, _MASK_VALUE)
    if top_p is not None and 0.0 < float(top_p) < 1.0:
        sorted_logits, sorted_indices = torch.sort(scores, descending=False)
        cumulative = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        to_remove = cumulative <= (1.0 - float(top_p))
        to_remove[..., -1] = False
        remove = torch.zeros_like(to_remove)
        remove.scatter_(dim=-1, index=sorted_indices, src=to_remove)
        scores = scores.masked_fill(remove, _MASK_VALUE)
    return scores

def sampling_probabilities(
    logits: torch.Tensor,
    *,
    temperature: float = 0.9,
    top_k: int = GRPO_TOP_K,
    top_p: float = GRPO_TOP_P,
) -> torch.Tensor:
    """Probability row that multinomial can consume.

    The result is finite, non-negative, and sums to one along the last dim.
    """
    if temperature <= 0:
        raise ValueError("sampling temperature must be positive")
    squeezed = False
    if logits.dim() == 1:
        logits = logits.unsqueeze(0)
        squeezed = True
    scaled = sanitize_logits(logits) / float(temperature)
    masked = apply_nucleus(scaled, top_k=top_k, top_p=top_p)
    probs = torch.softmax(masked, dim=-1)
    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0)
    total = probs.sum(dim=-1, keepdim=True)
    vocab = probs.size(-1)
    uniform = torch.full_like(probs, 1.0 / float(vocab))
    probs = torch.where(total > 0, probs / total.clamp(min=1e-12), uniform)
    if squeezed:
        return probs.squeeze(0)
    return probs

try:
    from transformers.generation.logits_process import LogitsProcessor as _LogitsProcessor
except Exception:
    _LogitsProcessor = object

class SanitizeLogits(_LogitsProcessor):
    """Clamp logits before ``generate`` applies temperature, top-k, and top-p."""

    def __call__(self, input_ids, scores):
        return sanitize_logits(scores).to(dtype=scores.dtype)

def sampled_generate_kwargs(
    *,
    do_sample: bool,
    temperature: float,
    max_new_tokens: int,
    pad_token_id,
    eos_token_id=None,
    use_cache: bool = True,
) -> dict:
    """Keyword arguments for one ``generate`` call.

    Greedy decoding does not softmax, so it does not get the nucleus filter.
    Sampling always does.
    """
    kwargs = {
        "do_sample": do_sample,
        "max_new_tokens": max_new_tokens,
        "use_cache": use_cache,
    }
    if pad_token_id is not None:
        kwargs["pad_token_id"] = pad_token_id
    if eos_token_id is not None:
        kwargs["eos_token_id"] = eos_token_id
    if do_sample:
        kwargs["temperature"] = temperature
        kwargs["top_k"] = GRPO_TOP_K
        kwargs["top_p"] = GRPO_TOP_P
        kwargs["logits_processor"] = [SanitizeLogits()]
    return kwargs

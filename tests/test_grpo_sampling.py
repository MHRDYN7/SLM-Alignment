"""CPU checks for the GRPO sampling distribution."""

import math

import pytest
import torch

from alignment.grpo_loop import (
    GRPO_MAX_GRAD_NORM,
    clip_grpo_grad_norm,
    completion_token_mean,
    dropout_disabled,
    mean_schulman_k3,
    schulman_k3,
)
from alignment.sampling import (
    GRPO_TOP_K,
    GRPO_TOP_P,
    sampled_generate_kwargs,
    sampling_probabilities,
)

def test_overflow_logit_row_is_a_finite_distribution():
    huge = torch.tensor(100.0)
    assert not torch.isfinite(torch.exp(huge))
    assert math.exp(100.0) > 1e38
    logits = torch.tensor([100.0, 0.0, -100.0, float("nan"), float("inf")])
    probs = sampling_probabilities(logits, temperature=0.9, top_k=2, top_p=0.9)
    assert probs.shape == logits.shape
    assert torch.isfinite(probs).all()
    assert bool((probs >= 0).all())
    assert float(probs.sum()) == pytest.approx(1.0)

def test_sampling_kwargs_apply_nucleus_only_when_sampling():
    greedy = sampled_generate_kwargs(
        do_sample=False,
        temperature=0.0,
        max_new_tokens=8,
        pad_token_id=0,
    )
    assert "top_k" not in greedy
    assert "top_p" not in greedy
    assert "logits_processor" not in greedy
    sampled = sampled_generate_kwargs(
        do_sample=True,
        temperature=0.9,
        max_new_tokens=8,
        pad_token_id=0,
    )
    assert sampled["temperature"] == 0.9
    assert sampled["top_k"] == GRPO_TOP_K
    assert sampled["top_p"] == GRPO_TOP_P
    assert sampled["logits_processor"]

def test_k3_gradient_moves_log_prob_toward_the_reference():
    reference = torch.tensor(0.0)
    above = torch.tensor(1.0, requires_grad=True)
    schulman_k3(above, reference).backward()
    assert above.grad is not None
    assert float(above.grad) > 0

    below = torch.tensor(-1.0, requires_grad=True)
    schulman_k3(below, reference).backward()
    assert below.grad is not None
    assert float(below.grad) < 0

    equal = torch.tensor(0.0, requires_grad=True)
    schulman_k3(equal, reference).backward()
    assert equal.grad is not None
    assert float(equal.grad) == pytest.approx(0.0, abs=1e-6)

def test_completion_logprob_is_a_token_mean_and_k3_is_per_token():
    tokens = torch.tensor([1.0, 2.0, 3.0])
    assert float(completion_token_mean(tokens)) == pytest.approx(2.0)
    policy = torch.tensor([0.0, 2.0])
    reference = torch.tensor([0.0, 0.0])
    per_token = mean_schulman_k3(policy, reference)
    of_means = schulman_k3(completion_token_mean(policy), completion_token_mean(reference))
    assert float(per_token) > 0
    assert float(per_token) != pytest.approx(float(of_means))

def test_logprob_forward_runs_with_dropout_off():
    class Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.drop = torch.nn.Dropout(0.05)
            self.saw_training = None

        def forward(self, value):
            self.saw_training = self.training
            return self.drop(value)

    module = Probe()
    module.train()
    with dropout_disabled(module):
        module(torch.ones(4))
        assert module.saw_training is False
    assert module.training is True

def test_grpo_gradient_clip_uses_the_unit_ball():
    layer = torch.nn.Linear(4, 1, bias=False)
    layer.weight.grad = torch.ones_like(layer.weight) * 10
    raw = clip_grpo_grad_norm([layer.weight])
    assert raw > GRPO_MAX_GRAD_NORM
    assert float(layer.weight.grad.detach().norm()) == pytest.approx(GRPO_MAX_GRAD_NORM, abs=1e-4)

    layer.weight.grad = torch.ones_like(layer.weight) * 0.1
    small = clip_grpo_grad_norm([layer.weight])
    assert small < GRPO_MAX_GRAD_NORM
    assert float(layer.weight.grad.detach().norm()) == pytest.approx(small, abs=1e-4)

"""CPU checks for the DPO epoch gradient clip. No GPU and no fit."""

from __future__ import annotations

import pytest

def test_dpo_clip_logs_the_preclip_norm_and_caps_the_gradient():
    torch = pytest.importorskip("torch")
    from dpo.from_tensors import MAX_GRAD_NORM, _apply_dpo_grad_clip, _update_norm_log

    assert MAX_GRAD_NORM == 1.0
    layer = torch.nn.Linear(4, 1, bias=False)
    (layer.weight * 50).sum().backward()
    raw = float(layer.weight.grad.detach().norm())
    assert raw > MAX_GRAD_NORM

    logged = _apply_dpo_grad_clip([layer.weight])
    line = _update_norm_log(logged)

    assert logged == pytest.approx(raw)
    assert line == f"update_norm={raw:.4f}"
    assert line != f"update_norm={MAX_GRAD_NORM:.4f}"
    assert float(layer.weight.grad.detach().norm()) == pytest.approx(MAX_GRAD_NORM, abs=1e-4)

def test_dpo_clip_uses_the_global_norm_across_parameters():
    torch = pytest.importorskip("torch")
    from dpo.from_tensors import MAX_GRAD_NORM, _apply_dpo_grad_clip, _update_norm_log

    first = torch.nn.Parameter(torch.zeros(8))
    second = torch.nn.Parameter(torch.zeros(2))
    first.grad = torch.ones(8) * 10
    second.grad = torch.ones(2)
    raw = float(torch.norm(torch.stack([first.grad.norm(), second.grad.norm()])))
    assert raw > MAX_GRAD_NORM

    logged = _apply_dpo_grad_clip([first, second])
    clipped = float(torch.norm(torch.stack([first.grad.detach().norm(), second.grad.detach().norm()])))

    assert logged == pytest.approx(raw)
    assert _update_norm_log(logged) == f"update_norm={raw:.4f}"
    assert clipped == pytest.approx(MAX_GRAD_NORM, abs=1e-4)
    scale = MAX_GRAD_NORM / (raw + 1e-6)
    assert torch.allclose(first.grad, torch.ones(8) * 10 * scale, atol=1e-5)

def test_dpo_clip_leaves_a_sub_unit_gradient_unchanged():
    torch = pytest.importorskip("torch")
    from dpo.from_tensors import MAX_GRAD_NORM, _apply_dpo_grad_clip, _update_norm_log

    param = torch.nn.Parameter(torch.zeros(4))
    param.grad = torch.tensor([0.1, 0.0, 0.0, 0.0])
    before = param.grad.detach().clone()
    logged = _apply_dpo_grad_clip([param])

    assert logged == pytest.approx(float(before.norm()))
    assert logged < MAX_GRAD_NORM
    assert torch.allclose(param.grad, before)
    assert _update_norm_log(logged) == f"update_norm={float(before.norm()):.4f}"

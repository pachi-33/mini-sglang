from __future__ import annotations

import torch
import torch.nn.functional as F

from minisgl.layers.norm import RMSNormGated, RMSNormPlusOne, RMSNormPlusOneFused


def _plus_one_reference(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.float()
    return (
        xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps) * (1 + weight.float())
    ).to(x.dtype)


def test_plus_one_rmsnorm_matches_independent_reference() -> None:
    torch.manual_seed(7)
    x = torch.randn(5, 16, dtype=torch.float16)
    layer = RMSNormPlusOne(16, eps=1e-6)
    layer.weight = torch.randn(16, dtype=torch.float16)

    actual = layer.forward(x)
    expected = _plus_one_reference(x, layer.weight, layer.eps)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_plus_one_fused_residual_is_added_exactly_once() -> None:
    torch.manual_seed(11)
    x = torch.randn(3, 8, dtype=torch.float16)
    residual = torch.randn_like(x)
    layer = RMSNormPlusOneFused(8, eps=1e-6)
    layer.weight = torch.randn(8, dtype=torch.float16)

    actual, next_residual = layer.forward(x, residual)
    expected_residual = x + residual
    expected = _plus_one_reference(expected_residual, layer.weight, layer.eps)

    assert torch.equal(next_residual, expected_residual)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_gated_rmsnorm_matches_independent_reference() -> None:
    torch.manual_seed(13)
    x = torch.randn(7, 4, dtype=torch.float32)
    gate = torch.randn_like(x)
    layer = RMSNormGated(4, eps=1e-6)
    layer.weight = torch.randn(4, dtype=torch.float32)

    normalized = x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + layer.eps)
    expected = layer.weight * normalized * F.silu(gate)
    actual = layer.forward(x, gate)

    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)

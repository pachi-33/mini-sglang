from typing import Tuple

import torch
import torch.nn.functional as F

from .base import BaseOP


def _get_rmsnorm_impl():
    """Get rmsnorm implementation (always Triton, regardless of SM)."""
    from minisgl.kernel.triton.norm import rmsnorm

    return rmsnorm


def _get_fused_add_rmsnorm_impl():
    """Get fused_add_rmsnorm implementation (always Triton, regardless of SM)."""
    from minisgl.kernel.triton.norm import fused_add_rmsnorm

    return fused_add_rmsnorm


def _rmsnorm_plus_one(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5RMSNorm: output = rmsnorm(x) * (1 + w), computed in fp32."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())
    return out.to(x.dtype)


def _rmsnorm_gated(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    """Qwen3_5RMSNormGated: output = rmsnorm(x) * w * silu(z), computed in fp32."""
    input_dtype = x.dtype
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (w.float() * normed.to(input_dtype) * F.silu(z.float())).to(input_dtype)


class RMSNorm(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)
        self.rmsnorm = _get_rmsnorm_impl()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.rmsnorm(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        self.rmsnorm(x, self.weight, self.eps, out=x)


class RMSNormFused(BaseOP):
    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)
        self.rmsnorm = _get_rmsnorm_impl()
        self.fused_add_rmsnorm = _get_fused_add_rmsnorm_impl()

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self.rmsnorm(x, self.weight, self.eps), x
        self.fused_add_rmsnorm(x, residual, self.weight, self.eps)
        return x, residual


class RMSNormPlusOne(BaseOP):
    """Qwen3_5RMSNorm: output = rmsnorm(x) * (1 + w)."""

    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _rmsnorm_plus_one(x, self.weight, self.eps)

    def forward_inplace(self, x: torch.Tensor) -> None:
        """Normalize x in place (used for q/k head norms)."""
        x.copy_(_rmsnorm_plus_one(x, self.weight, self.eps))


class RMSNormPlusOneFused(BaseOP):
    """Fused (x + residual) -> rmsnorm(x + residual) * (1 + w); residual kept separate."""

    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return self._plus_one(x), x
        h = self._plus_one(x + residual)
        return h, x + residual

    def _plus_one(self, x: torch.Tensor) -> torch.Tensor:
        return _rmsnorm_plus_one(x, self.weight, self.eps)


class RMSNormGated(BaseOP):
    """Qwen3_5RMSNormGated: output = rmsnorm(x) * w * silu(z)."""

    def __init__(self, size: int, eps: float) -> None:
        self.eps = eps
        self.weight = torch.empty(size)

    def forward(self, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return _rmsnorm_gated(x, z, self.weight, self.eps)

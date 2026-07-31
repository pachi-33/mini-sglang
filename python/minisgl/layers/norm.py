from typing import Tuple

import torch

from .base import BaseOP


def _get_rmsnorm_impl():
    """Get rmsnorm implementation (always Triton, regardless of SM)."""
    from minisgl.kernel.triton.norm import rmsnorm

    return rmsnorm


def _get_fused_add_rmsnorm_impl():
    """Get fused_add_rmsnorm implementation (always Triton, regardless of SM)."""
    from minisgl.kernel.triton.norm import fused_add_rmsnorm

    return fused_add_rmsnorm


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

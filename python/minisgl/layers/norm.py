from typing import Tuple

import torch

from .base import BaseOP


def _flashinfer_supported() -> bool:
    """Check if FlashInfer is available and supports the current GPU (SM75+)."""
    try:
        cap = torch.cuda.get_device_capability()
        return cap[0] > 7 or (cap[0] == 7 and cap[1] >= 5)
    except Exception:
        return False


def _get_rmsnorm_impl():
    """Get rmsnorm implementation: prefer FlashInfer, fall back to Triton."""
    if _flashinfer_supported():
        from flashinfer import rmsnorm

        return rmsnorm
    from minisgl.kernel.triton.norm import rmsnorm

    return rmsnorm


def _get_fused_add_rmsnorm_impl():
    """Get fused_add_rmsnorm: prefer FlashInfer, fall back to Triton."""
    if _flashinfer_supported():
        from flashinfer import fused_add_rmsnorm

        return fused_add_rmsnorm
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

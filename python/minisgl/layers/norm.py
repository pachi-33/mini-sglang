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


def _ref_rmsnorm(x, weight, eps, out=None):
    """PyTorch reference RMSNorm implementation for SM70 fallback."""
    x_f = x.float()
    rms = torch.rsqrt((x_f * x_f).mean(dim=-1, keepdim=True) + eps)
    result = (x_f * rms * weight.float()).to(x.dtype)
    if out is not None:
        out.copy_(result)
        return out
    return result


def _ref_fused_add_rmsnorm(x, residual, weight, eps):
    """PyTorch reference fused_add_rmsnorm for SM70 fallback."""
    x_f = x.float()
    r_f = residual.float()
    new_r = x_f + r_f
    residual.copy_(new_r.to(residual.dtype))
    rms = torch.rsqrt((new_r * new_r).mean(dim=-1, keepdim=True) + eps)
    x.copy_((new_r * rms * weight.float()).to(x.dtype))


def _get_rmsnorm_impl():
    """Get rmsnorm implementation: prefer FlashInfer, fall back to PyTorch reference.

    The Triton RMSNorm kernel has subtle numerical precision issues on SM70 (V100)
    that compound through deep transformer layers, causing output corruption.
    PyTorch reference is used as fallback for SM70 instead of Triton.
    """
    if _flashinfer_supported():
        from flashinfer import rmsnorm

        return rmsnorm
    return _ref_rmsnorm


def _get_fused_add_rmsnorm_impl():
    """Get fused_add_rmsnorm: prefer FlashInfer, fall back to PyTorch reference.

    Same issue as _get_rmsnorm_impl: Triton kernel has precision issues on SM70.
    """
    if _flashinfer_supported():
        from flashinfer import fused_add_rmsnorm

        return fused_add_rmsnorm
    return _ref_fused_add_rmsnorm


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

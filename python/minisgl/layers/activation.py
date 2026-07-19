from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def _flashinfer_supported() -> bool:
    try:
        import torch

        cap = torch.cuda.get_device_capability()
        return cap[0] > 7 or (cap[0] == 7 and cap[1] >= 5)
    except Exception:
        return False


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    if _flashinfer_supported():
        from flashinfer import silu_and_mul

        return silu_and_mul(x, out=out)
    from minisgl.kernel.triton.activation import silu_and_mul

    return silu_and_mul(x, out=out)


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None):
    if _flashinfer_supported():
        from flashinfer import gelu_and_mul

        return gelu_and_mul(x, out=out)
    from minisgl.kernel.triton.activation import gelu_and_mul

    return gelu_and_mul(x, out=out)


__all__ = ["silu_and_mul", "gelu_and_mul"]

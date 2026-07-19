import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(
    X,  # (tokens, hidden_size)
    W,  # (hidden_size,)
    OUT,  # (tokens, hidden_size)
    stride_x,
    stride_out,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    X += row * stride_x
    OUT += row * stride_out

    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size

    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    # RMSNorm: x / sqrt(mean(x^2) + eps) * weight
    x_sq = x * x
    mean_sq = tl.sum(x_sq, axis=0) / hidden_size
    rrms = 1.0 / tl.sqrt(mean_sq + eps)

    out = (x * rrms * w).to(OUT.dtype.element_ty)
    tl.store(OUT + cols, out, mask=mask)


@triton.jit
def _fused_add_rmsnorm_kernel(
    X,  # (tokens, hidden_size) — in-place: becomes rmsnorm(x + residual)
    RES,  # (tokens, hidden_size) — in-place: becomes x + residual (old values)
    W,  # (hidden_size,)
    stride_x,
    stride_res,
    hidden_size: tl.constexpr,
    eps: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    X += row * stride_x
    RES += row * stride_res

    cols = tl.arange(0, BLOCK)
    mask = cols < hidden_size

    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.load(RES + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)

    # residual = x + residual (write back)
    new_r = x + r
    tl.store(RES + cols, new_r.to(RES.dtype.element_ty), mask=mask)

    # rmsnorm(new_r)
    x_sq = new_r * new_r
    mean_sq = tl.sum(x_sq, axis=0) / hidden_size
    rrms = 1.0 / tl.sqrt(mean_sq + eps)

    out = (new_r * rrms * w).to(X.dtype.element_ty)
    tl.store(X + cols, out, mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float, out: torch.Tensor | None = None) -> torch.Tensor:
    orig_shape = x.shape
    x_flat = x.reshape(-1, weight.shape[0])
    tokens, hidden_size = x_flat.shape
    BLOCK = triton.next_power_of_2(hidden_size)

    # Always use a contiguous copy of input to avoid in-place modification
    x_contig = x_flat.contiguous()

    if out is None:
        out = torch.empty_like(x_contig)
        _rmsnorm_kernel[(tokens,)](
            x_contig, weight, out,
            stride_x=x_contig.stride(0), stride_out=out.stride(0),
            hidden_size=hidden_size, eps=eps, BLOCK=BLOCK,
        )
        return out.reshape(orig_shape)

    # In-place mode: write to contiguous buffer, then copy to output
    result = torch.empty_like(x_contig)
    _rmsnorm_kernel[(tokens,)](
        x_contig, weight, result,
        stride_x=x_contig.stride(0), stride_out=result.stride(0),
        hidden_size=hidden_size, eps=eps, BLOCK=BLOCK,
    )
    # Copy back to original tensor, handling non-contiguous case
    out.copy_(result.reshape(orig_shape))
    return out


def fused_add_rmsnorm(x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor, eps: float) -> None:
    orig_shape = x.shape
    x_flat = x.reshape(-1, weight.shape[0])
    r_flat = residual.reshape(-1, weight.shape[0])
    tokens, hidden_size = x_flat.shape
    BLOCK = triton.next_power_of_2(hidden_size)

    # Ensure contiguous for kernel
    x_contig = x_flat.contiguous()
    r_contig = r_flat.contiguous()
    _fused_add_rmsnorm_kernel[(tokens,)](
        x_contig, r_contig, weight,
        stride_x=x_contig.stride(0), stride_res=r_contig.stride(0),
        hidden_size=hidden_size, eps=eps, BLOCK=BLOCK,
    )
    # Copy results back to original (possibly non-contiguous) tensors
    x.copy_(x_contig.reshape(orig_shape))
    residual.copy_(r_contig.reshape(orig_shape))

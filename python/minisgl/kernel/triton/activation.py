import torch
import triton
import triton.language as tl


@triton.jit
def _silu_and_mul_kernel(
    X,  # (tokens, 2*N)
    OUT,  # (tokens, N)
    stride_x,
    stride_out,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    X += row * stride_x
    OUT += row * stride_out

    cols = tl.arange(0, BLOCK)
    mask = cols < N

    a = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(X + N + cols, mask=mask, other=0.0).to(tl.float32)

    # silu(a) = a * sigmoid(a)
    silu_a = a * tl.sigmoid(a)
    out = (silu_a * b).to(OUT.dtype.element_ty)
    tl.store(OUT + cols, out, mask=mask)


@triton.jit
def _gelu_and_mul_kernel(
    X,  # (tokens, 2*N)
    OUT,  # (tokens, N)
    stride_x,
    stride_out,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    X += row * stride_x
    OUT += row * stride_out

    cols = tl.arange(0, BLOCK)
    mask = cols < N

    a = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    b = tl.load(X + N + cols, mask=mask, other=0.0).to(tl.float32)

    # gelu(a) = a * 0.5 * (1 + erf(a / sqrt(2)))
    # Use tanh approximation: gelu(a) ≈ 0.5 * a * (1 + tanh(sqrt(2/pi) * (a + 0.044715 * a^3)))
    c = 0.7978845608028654  # sqrt(2/pi)
    inner = c * (a + 0.044715 * a * a * a)
    # tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    exp_2x = tl.exp(2.0 * inner)
    tanh_val = (exp_2x - 1.0) / (exp_2x + 1.0)
    gelu_a = 0.5 * a * (1.0 + tanh_val)
    out = (gelu_a * b).to(OUT.dtype.element_ty)
    tl.store(OUT + cols, out, mask=mask)


def silu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    tokens, two_n = x.shape
    N = two_n // 2
    if out is None:
        out = torch.empty(tokens, N, device=x.device, dtype=x.dtype)
    BLOCK = triton.next_power_of_2(N)
    _silu_and_mul_kernel[(tokens,)](
        x, out,
        stride_x=x.stride(0), stride_out=out.stride(0),
        N=N, BLOCK=BLOCK,
    )
    return out


def gelu_and_mul(x: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    tokens, two_n = x.shape
    N = two_n // 2
    if out is None:
        out = torch.empty(tokens, N, device=x.device, dtype=x.dtype)
    BLOCK = triton.next_power_of_2(N)
    _gelu_and_mul_kernel[(tokens,)](
        x, out,
        stride_x=x.stride(0), stride_out=out.stride(0),
        N=N, BLOCK=BLOCK,
    )
    return out

from __future__ import annotations

from typing import NamedTuple

import torch
import triton
import triton.language as tl


_BITS = 4
_VALUES_PER_WORD = 32 // _BITS


class _DecodeConfig(NamedTuple):
    block_n: int
    num_warps: int
    split_k: int


# Offline-autotuned configurations for the seven W4A16 decode shapes. Entries
# are keyed by (compute capability major, minor, K, N). Measurements include
# the reduction kernel when split-K is greater than one.
_DECODE_CONFIGS: dict[tuple[int, int, int, int], _DecodeConfig] = {
    # Tesla V100 (SM70).
    (7, 0, 5120, 10240): _DecodeConfig(32, 1, 8),
    (7, 0, 5120, 6144): _DecodeConfig(32, 1, 8),
    (7, 0, 6144, 5120): _DecodeConfig(32, 1, 8),
    (7, 0, 5120, 17408): _DecodeConfig(32, 1, 4),
    (7, 0, 17408, 5120): _DecodeConfig(32, 1, 8),
    (7, 0, 5120, 12288): _DecodeConfig(32, 1, 4),
    (7, 0, 5120, 1024): _DecodeConfig(32, 2, 8),
    # GeForce RTX 4070 SUPER (SM89).
    (8, 9, 5120, 10240): _DecodeConfig(32, 1, 8),
    (8, 9, 5120, 6144): _DecodeConfig(64, 1, 8),
    (8, 9, 6144, 5120): _DecodeConfig(32, 1, 8),
    (8, 9, 5120, 17408): _DecodeConfig(32, 1, 4),
    (8, 9, 17408, 5120): _DecodeConfig(64, 1, 8),
    (8, 9, 5120, 12288): _DecodeConfig(64, 1, 2),
    (8, 9, 5120, 1024): _DecodeConfig(64, 1, 8),
}


@triton.jit
def _autoround_w4a16_gemv_kernel(
    x_ptr,
    qweight_ptr,
    qzeros_ptr,
    scales_ptr,
    output_ptr,
    stride_qweight_k,
    stride_qweight_n,
    stride_qzeros_g,
    stride_qzeros_n,
    stride_scales_g,
    stride_scales_n,
    K: tl.constexpr,
    N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Fused M=1 W4A16 GEMV for AutoRound's transposed GPTQ layout."""
    split_id = tl.program_id(1)
    output_offsets = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    output_mask = output_offsets < N
    accumulator = tl.zeros((BLOCK_N,), dtype=tl.float32)

    packed_columns: tl.constexpr = N // 8
    packed_rows_per_group: tl.constexpr = GROUP_SIZE // 8
    zero_nibble = output_offsets // packed_columns
    zero_column = output_offsets % packed_columns
    packed_row_offsets = tl.arange(0, packed_rows_per_group)

    k_per_split: tl.constexpr = K // SPLIT_K
    for local_group_start in tl.range(0, k_per_split, GROUP_SIZE):
        group_start = split_id * k_per_split + local_group_start
        group_index = group_start // GROUP_SIZE
        scale = tl.load(
            scales_ptr
            + group_index * stride_scales_g
            + output_offsets * stride_scales_n,
            mask=output_mask,
            other=0.0,
        ).to(tl.float32)
        packed_zero = tl.load(
            qzeros_ptr
            + group_index * stride_qzeros_g
            + zero_column * stride_qzeros_n,
            mask=output_mask,
            other=0,
        )
        zero = ((packed_zero >> (zero_nibble * 4)) & 0xF) + 1

        packed_rows = group_start // 8 + packed_row_offsets
        packed_weight = tl.load(
            qweight_ptr
            + packed_rows[:, None] * stride_qweight_k
            + output_offsets[None, :] * stride_qweight_n,
            mask=output_mask[None, :],
            other=0,
        )

        # Keep the packed tile in registers and consume all eight K values.
        for nibble in range(8):
            activation = tl.load(
                x_ptr + packed_rows * 8 + nibble
            ).to(tl.float32)
            quantized = (packed_weight >> (nibble * 4)) & 0xF
            weight = (quantized.to(tl.float32) - zero[None, :]) * scale[None, :]
            accumulator += tl.sum(activation[:, None] * weight, axis=0)

    tl.store(
        output_ptr + split_id * N + output_offsets,
        accumulator,
        mask=output_mask,
    )


@triton.jit
def _reduce_split_k_kernel(
    partials_ptr,
    output_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    """Reduce FP32 split-K partials and cast the final output to FP16."""
    output_offsets = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    split_offsets = tl.arange(0, SPLIT_K)
    partials = tl.load(
        partials_ptr + split_offsets[:, None] * N + output_offsets[None, :],
        mask=output_offsets[None, :] < N,
        other=0.0,
    )
    output = tl.sum(partials, axis=0)
    tl.store(
        output_ptr + output_offsets,
        output,
        mask=output_offsets < N,
    )


@triton.jit
def _autoround_w4a16_gemm_kernel(
    x_ptr,
    qweight_ptr,
    qzeros_ptr,
    scales_ptr,
    output_ptr,
    stride_x_m,
    stride_x_k,
    stride_qweight_k,
    stride_qweight_n,
    stride_qzeros_g,
    stride_qzeros_n,
    stride_scales_g,
    stride_scales_n,
    stride_output_m,
    stride_output_n,
    M: tl.constexpr,
    K: tl.constexpr,
    N: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Fused W4A16 GEMM used by prompt prefill and multi-token forwards."""
    program_id = tl.program_id(0)
    programs_m = tl.cdiv(M, BLOCK_M)
    programs_n = tl.cdiv(N, BLOCK_N)
    programs_per_group = GROUP_M * programs_n
    group_id = program_id // programs_per_group
    first_program_m = group_id * GROUP_M
    group_size_m = tl.minimum(programs_m - first_program_m, GROUP_M)
    program_m = first_program_m + (program_id % group_size_m)
    program_n = (program_id % programs_per_group) // group_size_m

    offsets_m = program_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offsets_n = program_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offsets_k = tl.arange(0, BLOCK_K)
    accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    packed_columns: tl.constexpr = N // 8
    zero_nibble = offsets_n // packed_columns
    zero_column = offsets_n % packed_columns

    for k_start in tl.range(0, K, BLOCK_K):
        k = k_start + offsets_k
        activation = tl.load(
            x_ptr
            + offsets_m[:, None] * stride_x_m
            + k[None, :] * stride_x_k,
            mask=(offsets_m[:, None] < M) & (k[None, :] < K),
            other=0.0,
        )

        packed_weight = tl.load(
            qweight_ptr
            + (k[:, None] // 8) * stride_qweight_k
            + offsets_n[None, :] * stride_qweight_n,
            mask=(k[:, None] < K) & (offsets_n[None, :] < N),
            other=0,
        )
        quantized = (
            packed_weight >> ((k[:, None] % 8) * 4)
        ) & 0xF

        group_index = k // GROUP_SIZE
        packed_zero = tl.load(
            qzeros_ptr
            + group_index[:, None] * stride_qzeros_g
            + zero_column[None, :] * stride_qzeros_n,
            mask=(k[:, None] < K) & (offsets_n[None, :] < N),
            other=0,
        )
        zero = (
            packed_zero >> (zero_nibble[None, :] * 4)
        ) & 0xF
        scale = tl.load(
            scales_ptr
            + group_index[:, None] * stride_scales_g
            + offsets_n[None, :] * stride_scales_n,
            mask=(k[:, None] < K) & (offsets_n[None, :] < N),
            other=0.0,
        )
        weight = (quantized.to(tl.float32) - (zero + 1)) * scale
        accumulator += tl.dot(activation, weight.to(tl.float16))

    tl.store(
        output_ptr
        + offsets_m[:, None] * stride_output_m
        + offsets_n[None, :] * stride_output_n,
        accumulator,
        mask=(offsets_m[:, None] < M) & (offsets_n[None, :] < N),
    )


def _fallback_decode_config(capability: tuple[int, int]) -> _DecodeConfig:
    block_n = 64 if capability[0] <= 7 else 128
    return _DecodeConfig(block_n=block_n, num_warps=4, split_k=1)


def _select_decode_config(
    capability: tuple[int, int], k: int, n: int
) -> _DecodeConfig:
    return _DECODE_CONFIGS.get(
        (capability[0], capability[1], k, n),
        _fallback_decode_config(capability),
    )


def _autoround_w4a16_decode(
    x_2d: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    output: torch.Tensor,
    group_size: int,
    config: _DecodeConfig,
) -> None:
    """Launch one configured decode GEMV, including split-K reduction."""
    k = x_2d.shape[1]
    n = qweight.shape[1]
    if (k // group_size) % config.split_k != 0:
        raise ValueError(
            f"split_k={config.split_k} must divide K/group_size={k // group_size}"
        )

    if config.split_k == 1:
        kernel_output = output
    else:
        kernel_output = torch.empty(
            (config.split_k, n), device=output.device, dtype=torch.float32
        )

    grid = (triton.cdiv(n, config.block_n), config.split_k)
    _autoround_w4a16_gemv_kernel[grid](
        x_2d,
        qweight,
        qzeros,
        scales,
        kernel_output,
        qweight.stride(0),
        qweight.stride(1),
        qzeros.stride(0),
        qzeros.stride(1),
        scales.stride(0),
        scales.stride(1),
        K=k,
        N=n,
        GROUP_SIZE=group_size,
        BLOCK_N=config.block_n,
        SPLIT_K=config.split_k,
        num_warps=config.num_warps,
    )

    if config.split_k > 1:
        reduction_warps = min(4, max(1, config.block_n // 32))
        _reduce_split_k_kernel[(triton.cdiv(n, config.block_n),)](
            kernel_output,
            output,
            N=n,
            BLOCK_N=config.block_n,
            SPLIT_K=config.split_k,
            num_warps=reduction_warps,
        )


def autoround_w4a16_matmul(
    x: torch.Tensor,
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    group_size: int = 128,
) -> torch.Tensor:
    """Multiply FP16 activations by packed AutoRound INT4 weights.

    The result is allocated in ``x.dtype``. No tensor proportional to the dense
    ``K * N`` dequantized weight is allocated.
    """
    if not x.is_cuda:
        raise ValueError("autoround_w4a16_matmul requires CUDA tensors")
    if x.dtype != torch.float16:
        raise ValueError(f"W4A16 requires float16 activations, got {x.dtype}")
    if qweight.dtype != torch.int32 or qzeros.dtype != torch.int32:
        raise ValueError("qweight and qzeros must have dtype torch.int32")
    if scales.dtype != torch.float16:
        raise ValueError("scales must have dtype torch.float16")
    if not (x.device == qweight.device == qzeros.device == scales.device):
        raise ValueError("activations and quantized weights must share one CUDA device")
    if x.ndim == 0:
        raise ValueError("activations must have at least one dimension")

    k = x.shape[-1]
    n = qweight.shape[1]
    if k % group_size != 0 or n % _VALUES_PER_WORD != 0:
        raise ValueError("K must be divisible by group_size and N must be divisible by 8")
    expected_shapes = (
        (k // _VALUES_PER_WORD, n),
        (k // group_size, n // _VALUES_PER_WORD),
        (k // group_size, n),
    )
    actual_shapes = (tuple(qweight.shape), tuple(qzeros.shape), tuple(scales.shape))
    if actual_shapes != expected_shapes:
        raise ValueError(
            "invalid AutoRound tensor shapes: "
            f"expected {expected_shapes}, got {actual_shapes}"
        )

    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    m = x_2d.shape[0]
    output = torch.empty((m, n), device=x.device, dtype=x.dtype)
    capability = torch.cuda.get_device_capability(x.device)

    if m == 1:
        config = _select_decode_config(capability, k, n)
        _autoround_w4a16_decode(
            x_2d,
            qweight,
            qzeros,
            scales,
            output,
            group_size,
            config,
        )
    else:
        block_m = 16 if m < 32 else 32
        block_n = 64 if capability[0] <= 7 else 128
        block_k = 32
        grid = (
            triton.cdiv(m, block_m) * triton.cdiv(n, block_n),
        )
        _autoround_w4a16_gemm_kernel[grid](
            x_2d,
            qweight,
            qzeros,
            scales,
            output,
            x_2d.stride(0),
            x_2d.stride(1),
            qweight.stride(0),
            qweight.stride(1),
            qzeros.stride(0),
            qzeros.stride(1),
            scales.stride(0),
            scales.stride(1),
            output.stride(0),
            output.stride(1),
            M=m,
            K=k,
            N=n,
            GROUP_SIZE=group_size,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            num_warps=4,
            num_stages=2,
        )

    return output.reshape(*x.shape[:-1], n)

import torch
import triton
import triton.language as tl


@triton.jit
def _apply_rope_kernel(
    Q,  # (tokens, num_heads * head_dim)
    K,  # (tokens, num_kv_heads * head_dim)
    POSITIONS,  # (tokens,) int32
    COS_SIN,  # (max_pos, rotary_dim) float32 — [cos | sin] concatenated
    stride_q,
    stride_k,
    stride_cos_sin,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    rotary_dim: tl.constexpr,
    BLOCK_HEADS: tl.constexpr,
):
    half_dim: tl.constexpr = rotary_dim // 2
    token_idx = tl.program_id(0)
    pos = tl.load(POSITIONS + token_idx)

    # Load cos and sin for this position
    cols = tl.arange(0, half_dim)
    cos = tl.load(COS_SIN + pos * stride_cos_sin + cols).to(tl.float32)
    sin = tl.load(COS_SIN + pos * stride_cos_sin + half_dim + cols).to(tl.float32)

    # Apply RoPE to query heads
    for h in range(0, num_heads, BLOCK_HEADS):
        head_offs = h + tl.arange(0, BLOCK_HEADS)
        head_mask = head_offs < num_heads
        base = head_offs * head_dim

        # First half: q[..., :half_dim]
        idx0 = base[:, None] + cols[None, :]
        q0 = tl.load(Q + token_idx * stride_q + idx0, mask=head_mask[:, None], other=0.0).to(tl.float32)
        # Second half: q[..., half_dim:head_dim]
        q1 = tl.load(Q + token_idx * stride_q + half_dim + idx0, mask=head_mask[:, None], other=0.0).to(tl.float32)

        # rotate_half: [-q1, q0]
        new_q0 = q0 * cos[None, :] - q1 * sin[None, :]
        new_q1 = q0 * sin[None, :] + q1 * cos[None, :]

        tl.store(Q + token_idx * stride_q + idx0, new_q0.to(Q.dtype.element_ty), mask=head_mask[:, None])
        tl.store(Q + token_idx * stride_q + half_dim + idx0, new_q1.to(Q.dtype.element_ty), mask=head_mask[:, None])

    # Apply RoPE to key heads
    for h in range(0, num_kv_heads, BLOCK_HEADS):
        head_offs = h + tl.arange(0, BLOCK_HEADS)
        head_mask = head_offs < num_kv_heads
        base = head_offs * head_dim

        idx0 = base[:, None] + cols[None, :]
        k0 = tl.load(K + token_idx * stride_k + idx0, mask=head_mask[:, None], other=0.0).to(tl.float32)
        k1 = tl.load(K + token_idx * stride_k + half_dim + idx0, mask=head_mask[:, None], other=0.0).to(tl.float32)

        new_k0 = k0 * cos[None, :] - k1 * sin[None, :]
        new_k1 = k0 * sin[None, :] + k1 * cos[None, :]

        tl.store(K + token_idx * stride_k + idx0, new_k0.to(K.dtype.element_ty), mask=head_mask[:, None])
        tl.store(K + token_idx * stride_k + half_dim + idx0, new_k1.to(K.dtype.element_ty), mask=head_mask[:, None])


def apply_rope_with_cos_sin_cache_inplace(
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor,
    head_size: int,
    rotary_dim: int,
    cos_sin_cache: torch.Tensor,
) -> None:
    tokens = positions.shape[0]
    num_qo_heads = query.shape[-1] // head_size
    num_kv_heads = key.shape[-1] // head_size

    BLOCK_HEADS = max(triton.next_power_of_2(max(num_qo_heads, num_kv_heads)), 1)

    _apply_rope_kernel[(tokens,)](
        query, key, positions, cos_sin_cache,
        stride_q=query.stride(0),
        stride_k=key.stride(0),
        stride_cos_sin=cos_sin_cache.stride(0),
        num_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_size,
        rotary_dim=rotary_dim,
        BLOCK_HEADS=BLOCK_HEADS,
    )

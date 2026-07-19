import torch
import triton
import triton.language as tl


@triton.jit
def _paged_attn_kernel(
    Q,  # (total_q, num_qo_heads, head_dim)
    K_CACHE,  # (num_pages, page_size, num_kv_heads, head_dim)
    V_CACHE,  # (num_pages, page_size, num_kv_heads, head_dim)
    PAGE_TABLE,  # (batch_size, max_pages_per_seq) int32
    CACHE_SEQLENS,  # (batch_size,) int32
    CU_SEQLENS_Q,  # (batch_size+1,) int32
    CU_SEQLENS_K,  # (batch_size+1,) int32
    Q_TO_REQ,  # (total_q,) int32 — maps each q token to its request index
    OUT,  # (total_q, num_qo_heads, head_dim)
    softmax_scale,
    head_dim: tl.constexpr,
    num_kv_heads: tl.constexpr,
    kv_group_size: tl.constexpr,
    BLOCK_K: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    NUM_K_BLOCKS,
    PAGE_SIZE: tl.constexpr,
    stride_q,
    stride_q_head,
    stride_k_page,
    stride_k_token,
    stride_k_head,
    stride_v_page,
    stride_v_token,
    stride_v_head,
    stride_pt,
    stride_out,
    stride_out_head,
):
    # Grid: (total_q * num_qo_heads,)
    pid = tl.program_id(0)
    num_qo_heads: tl.constexpr = num_kv_heads * kv_group_size

    q_token_global = pid // num_qo_heads
    q_head_idx = pid % num_qo_heads

    # Lookup request index
    req_idx = tl.load(Q_TO_REQ + q_token_global)

    # q position within this request
    q_start = tl.load(CU_SEQLENS_Q + req_idx)
    q_pos_in_req = q_token_global - q_start

    # KV info
    k_len = tl.load(CACHE_SEQLENS + req_idx)
    kv_head_idx = q_head_idx // kv_group_size

    # Causal mask
    extend_len = tl.load(CU_SEQLENS_Q + req_idx + 1) - q_start
    cached_len = k_len - extend_len
    causal_limit = k_len
    if IS_CAUSAL:
        causal_limit = cached_len + q_pos_in_req + 1

    # Load q vector
    cols = tl.arange(0, head_dim)
    q_vec = tl.load(
        Q + q_token_global * stride_q + q_head_idx * stride_q_head + cols,
        mask=cols < head_dim, other=0.0,
    ).to(tl.float32)

    # Online softmax
    m_prev = -float("inf")
    l_prev = 0.0
    acc = tl.zeros([head_dim], dtype=tl.float32)

    # Page table row for this request
    pt_row_start = req_idx * stride_pt

    for k_block_start in range(0, NUM_K_BLOCKS * BLOCK_K, BLOCK_K):
        k_offsets = k_block_start + tl.arange(0, BLOCK_K)
        k_mask = k_offsets < k_len

        if IS_CAUSAL:
            k_mask = k_mask & (k_offsets < causal_limit)

        # Load page indices (use safe address for masked positions)
        safe_offsets = tl.where(k_mask, k_offsets, 0)
        page_offsets = safe_offsets // PAGE_SIZE
        page_indices = tl.load(PAGE_TABLE + pt_row_start + page_offsets)
        safe_page_indices = tl.where(k_mask, page_indices, 0)

        # Compute token addresses: page_base + position_in_page
        k_base = safe_page_indices * stride_k_page + (safe_offsets % PAGE_SIZE) * stride_k_token + kv_head_idx * stride_k_head
        v_base = safe_page_indices * stride_v_page + (safe_offsets % PAGE_SIZE) * stride_v_token + kv_head_idx * stride_v_head

        k_vec = tl.load(K_CACHE + k_base[:, None] + cols[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)
        v_vec = tl.load(V_CACHE + v_base[:, None] + cols[None, :], mask=k_mask[:, None], other=0.0).to(tl.float32)

        # Scores
        scores = tl.sum(q_vec[None, :] * k_vec, axis=1) * softmax_scale
        scores = tl.where(k_mask, scores, -float("inf"))

        # Online softmax
        m_new = tl.maximum(m_prev, tl.max(scores, axis=0))
        # Skip block if all scores are -inf (m_new is still -inf)
        has_valid = m_new > -float("inf")
        if has_valid:
            exp_scores = tl.exp(scores - m_new)
            l_new = tl.exp(m_prev - m_new) * l_prev + tl.sum(exp_scores, axis=0)

            l_new_safe = tl.where(l_new == 0.0, 1.0, l_new)
            correction = l_prev * tl.exp(m_prev - m_new) / l_new_safe
            acc = acc * correction
            acc += tl.sum(exp_scores[:, None] * v_vec, axis=0) / l_new_safe

            m_prev = m_new
            l_prev = l_new

    tl.store(
        OUT + q_token_global * stride_out + q_head_idx * stride_out_head + cols,
        acc.to(OUT.dtype.element_ty),
        mask=cols < head_dim,
    )


def paged_attention_forward(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    page_table: torch.Tensor,
    cache_seqlens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    softmax_scale: float,
    causal: bool = True,
    q_to_req: torch.Tensor | None = None,
    max_seqlen_k: int | None = None,
) -> torch.Tensor:
    """Triton paged attention kernel."""
    total_q, num_qo_heads, head_dim = q.shape
    _, page_size, num_kv_heads, _ = k_cache.shape

    out = torch.empty_like(q)

    # Precompute q_token -> request index mapping if not provided
    if q_to_req is None:
        batch_size = cache_seqlens.shape[0]
        q_to_req = torch.empty(total_q, device=q.device, dtype=torch.int32)
        for b in range(batch_size):
            start = cu_seqlens_q[b].item()
            end = cu_seqlens_q[b + 1].item()
            q_to_req[start:end] = b

    grid = (total_q * num_qo_heads,)
    BLOCK_K = 64  # Optimized for V100: better L2 cache utilization
    kv_group_size = num_qo_heads // num_kv_heads
    # Use pre-computed max_seqlen_k to avoid GPU-CPU sync
    if max_seqlen_k is None:
        max_seqlen_k = int(cache_seqlens.max().item())
    NUM_K_BLOCKS = (max_seqlen_k + BLOCK_K - 1) // BLOCK_K

    _paged_attn_kernel[grid](
        q, k_cache, v_cache, page_table, cache_seqlens,
        cu_seqlens_q, cu_seqlens_k, q_to_req, out,
        softmax_scale=softmax_scale,
        head_dim=head_dim,
        num_kv_heads=num_kv_heads,
        kv_group_size=kv_group_size,
        BLOCK_K=BLOCK_K,
        IS_CAUSAL=causal,
        NUM_K_BLOCKS=NUM_K_BLOCKS,
        PAGE_SIZE=page_size,
        stride_q=q.stride(0),
        stride_q_head=q.stride(1),
        stride_k_page=k_cache.stride(0),
        stride_k_token=k_cache.stride(1),
        stride_k_head=k_cache.stride(2),
        stride_v_page=v_cache.stride(0),
        stride_v_token=v_cache.stride(1),
        stride_v_head=v_cache.stride(2),
        stride_pt=page_table.stride(0),
        stride_out=out.stride(0),
        stride_out_head=out.stride(1),
        num_warps=2,  # Optimized for V100
    )

    return out

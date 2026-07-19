"""Sampling kernels using PyTorch (Triton not needed for this low-frequency operation).

Sampling is called once per decode step, not per layer, so the overhead is negligible.
Using PyTorch ensures correctness and V100 compatibility.
"""

import torch


def softmax(logits: torch.Tensor, temperatures: torch.Tensor, enable_pdl: bool = False) -> torch.Tensor:
    """Temperature-scaled softmax.

    Args:
        logits: (batch_size, vocab_size) float32
        temperatures: (batch_size,) float32
    Returns:
        probs: (batch_size, vocab_size) float32
    """
    scaled = logits / temperatures.unsqueeze(-1)
    return torch.softmax(scaled, dim=-1)


def sampling_from_probs(probs: torch.Tensor) -> torch.Tensor:
    """Sample from probability distribution (multinomial).

    Args:
        probs: (batch_size, vocab_size) float32
    Returns:
        token_ids: (batch_size,) int32
    """
    return torch.multinomial(probs, num_samples=1).squeeze(-1).to(torch.int32)


def top_k_sampling_from_probs(probs: torch.Tensor, top_k: torch.Tensor) -> torch.Tensor:
    """Top-k sampling.

    Args:
        probs: (batch_size, vocab_size) float32
        top_k: (batch_size,) int32
    Returns:
        token_ids: (batch_size,) int32
    """
    batch_size = probs.shape[0]
    # Mask out tokens below top-k
    k_max = top_k.max().item()
    topk_vals, topk_idx = torch.topk(probs, k_max, dim=-1)
    # For each row, zero out everything except top-k, then sample
    mask = torch.zeros_like(probs, dtype=torch.bool)
    for b in range(batch_size):
        k = top_k[b].item()
        mask[b, topk_idx[b, :k]] = True
    probs_masked = probs * mask.float()
    probs_masked = probs_masked / probs_masked.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    return torch.multinomial(probs_masked, num_samples=1).squeeze(-1).to(torch.int32)


def top_p_sampling_from_probs(probs: torch.Tensor, top_p: torch.Tensor) -> torch.Tensor:
    """Top-p (nucleus) sampling.

    Args:
        probs: (batch_size, vocab_size) float32
        top_p: (batch_size,) float32
    Returns:
        token_ids: (batch_size,) int32
    """
    sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    # Mask tokens where cumulative probability exceeds top_p
    mask = cumsum - sorted_probs > top_p.unsqueeze(-1)
    sorted_probs[mask] = 0.0
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
    sampled_idx = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
    # Map back to original vocab indices
    return sorted_idx.gather(1, sampled_idx.unsqueeze(-1)).squeeze(-1).to(torch.int32)


def top_k_top_p_sampling_from_probs(
    probs: torch.Tensor, top_k: torch.Tensor, top_p: torch.Tensor
) -> torch.Tensor:
    """Combined top-k and top-p sampling.

    Args:
        probs: (batch_size, vocab_size) float32
        top_k: (batch_size,) int32
        top_p: (batch_size,) float32
    Returns:
        token_ids: (batch_size,) int32
    """
    batch_size = probs.shape[0]
    k_max = top_k.max().item()
    topk_vals, topk_idx = torch.topk(probs, k_max, dim=-1)

    # Apply top-p within top-k
    sorted_probs, sorted_order = torch.sort(topk_vals, descending=True, dim=-1)
    cumsum = torch.cumsum(sorted_probs, dim=-1)
    mask = cumsum - sorted_probs > top_p.unsqueeze(-1)
    sorted_probs[mask] = 0.0
    sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    sampled_local_idx = torch.multinomial(sorted_probs, num_samples=1).squeeze(-1)
    # Map: sorted_order -> local idx in topk -> original vocab idx
    sampled_topk_idx = sorted_order.gather(1, sampled_local_idx.unsqueeze(-1)).squeeze(-1)
    result = topk_idx.gather(1, sampled_topk_idx.unsqueeze(-1)).squeeze(-1)
    return result.to(torch.int32)

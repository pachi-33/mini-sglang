from __future__ import annotations

from typing import Tuple

import torch


def indexing(
    weights: torch.Tensor,
    indices: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    vocab_range: Tuple[int, int] | None = None,  # (start, length)
) -> torch.Tensor:
    if output is None:
        output = weights.new_empty(indices.shape[0], weights.shape[1])

    if vocab_range is not None:
        start, length = vocab_range
        local_indices = indices.to(torch.int64) - start
        mask = (local_indices >= 0) & (local_indices < length)
        safe_indices = local_indices.clamp(0, length - 1)
        output.zero_()
        output[mask] = weights[safe_indices[mask]]
    else:
        output[:] = weights[indices]
    return output

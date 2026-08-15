from __future__ import annotations

import torch


class LinearAttnStatePool:
    """
    Persistent per-request state pool for Qwen3.5 linear-attention
    (GatedDeltaNet) layers.

    Unlike the page-based KV cache used by full-attention layers, each
    linear-attention layer keeps two dense, per-request states that survive
    across decode steps:

      * conv_state  - last ``conv_kernel`` time-steps of the depthwise-conv
                      input. Shape (num_slots, num_layers, conv_dim, conv_kernel),
                      dtype fp16 (matches model dtype).
      * recur_state - the recurrent state of the gated delta rule. Shape
                      (num_slots, num_layers, num_v_heads, head_k_dim, head_v_dim),
                      dtype fp32 (the rule accumulates in fp32).

    ``layer_ids`` lists only the linear-attention layers in this stage (full-
    attention layers do not touch the pool), so no memory is wasted on them.
    Both states start ZERO for a fresh request and are indexed by the request's
    page-table row (table_idx, an int in [0, max_running_req]).
    """

    def __init__(
        self,
        num_slots: int,
        layer_ids: list[int],
        conv_dim: int,
        conv_kernel: int,
        num_v_heads: int,
        head_k_dim: int,
        head_v_dim: int,
        device,
    ) -> None:
        self._layer_ids = list(layer_ids)
        self._idx = {layer_id: i for i, layer_id in enumerate(self._layer_ids)}
        self._conv_state = torch.zeros(
            (num_slots, len(self._layer_ids), conv_dim, conv_kernel),
            device=device,
            dtype=torch.float16,
        )
        self._recur_state = torch.zeros(
            (num_slots, len(self._layer_ids), num_v_heads, head_k_dim, head_v_dim),
            device=device,
            dtype=torch.float32,
        )
        self._device = device

    def conv_state_of(self, layer_id: int) -> torch.Tensor:
        """(num_slots, conv_dim, conv_kernel) state for ``layer_id``."""
        return self._conv_state[:, self._idx[layer_id]]

    def recur_state_of(self, layer_id: int) -> torch.Tensor:
        """(num_slots, num_v_heads, head_k_dim, head_v_dim) state for ``layer_id``."""
        return self._recur_state[:, self._idx[layer_id]]

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._recur_state.dtype

    @property
    def num_layers(self) -> int:
        return len(self._layer_ids)

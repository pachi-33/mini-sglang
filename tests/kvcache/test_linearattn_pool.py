from __future__ import annotations

import pytest
import torch

from minisgl.kvcache.linearattn_pool import LinearAttnStatePool


def _make_pool() -> LinearAttnStatePool:
    return LinearAttnStatePool(
        num_slots=2,
        layer_ids=[1, 5],
        conv_dim=6,
        conv_kernel=4,
        num_v_heads=2,
        head_k_dim=3,
        head_v_dim=4,
        device=torch.device("cpu"),
    )


def test_linear_attention_pool_allocates_only_selected_layers() -> None:
    pool = _make_pool()

    assert pool.num_layers == 2
    assert pool.device == torch.device("cpu")
    assert pool.conv_state_of(1).shape == (2, 6, 4)
    assert pool.conv_state_of(5).shape == (2, 6, 4)
    assert pool.recur_state_of(1).shape == (2, 2, 3, 4)
    assert pool.recur_state_of(1).dtype == torch.float32
    assert torch.count_nonzero(pool.conv_state_of(1)) == 0
    assert torch.count_nonzero(pool.recur_state_of(5)) == 0


def test_linear_attention_pool_state_is_isolated_by_slot_and_layer() -> None:
    pool = _make_pool()
    pool.conv_state_of(1)[0].fill_(3)
    pool.recur_state_of(5)[1].fill_(7)

    assert torch.all(pool.conv_state_of(1)[0] == 3)
    assert torch.count_nonzero(pool.conv_state_of(1)[1]) == 0
    assert torch.count_nonzero(pool.conv_state_of(5)) == 0
    assert torch.all(pool.recur_state_of(5)[1] == 7)
    assert torch.count_nonzero(pool.recur_state_of(1)) == 0


def test_linear_attention_pool_rejects_non_local_layer() -> None:
    pool = _make_pool()
    with pytest.raises(KeyError):
        pool.recur_state_of(3)

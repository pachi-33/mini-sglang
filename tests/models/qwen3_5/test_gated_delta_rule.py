from __future__ import annotations

import torch

from minisgl.models.qwen3_next import torch_recurrent_gated_delta_rule


def test_recurrent_rule_can_resume_from_saved_state() -> None:
    torch.manual_seed(17)
    shape = (1, 9, 2, 4)
    query = torch.randn(shape)
    key = torch.randn(shape)
    value = torch.randn(shape)
    log_decay = -torch.rand(1, 9, 2)
    beta = torch.sigmoid(torch.randn(1, 9, 2))

    full, full_state = torch_recurrent_gated_delta_rule(
        query, key, value, log_decay, beta, None, True
    )
    left, left_state = torch_recurrent_gated_delta_rule(
        query[:, :4], key[:, :4], value[:, :4], log_decay[:, :4], beta[:, :4], None, True
    )
    right, split_state = torch_recurrent_gated_delta_rule(
        query[:, 4:],
        key[:, 4:],
        value[:, 4:],
        log_decay[:, 4:],
        beta[:, 4:],
        left_state,
        True,
    )

    torch.testing.assert_close(torch.cat([left, right], dim=1), full, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(split_state, full_state, rtol=1e-5, atol=1e-5)

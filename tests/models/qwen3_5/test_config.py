from __future__ import annotations

from types import SimpleNamespace

import pytest

from minisgl.models.config import ModelConfig


def _text_config(**overrides):
    values = dict(
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        hidden_size=64,
        vocab_size=128,
        intermediate_size=96,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        max_position_embeddings=4096,
        model_type="qwen3_5_text",
        architectures=["Qwen3_5ForConditionalGeneration"],
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        partial_rotary_factor=0.25,
        rope_parameters={"rope_theta": 10_000_000.0},
        linear_num_key_heads=3,
        linear_num_value_heads=6,
        linear_key_head_dim=8,
        linear_value_head_dim=12,
        linear_conv_kernel_dim=4,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def test_qwen35_config_preserves_layer_schedule_and_partial_rope() -> None:
    config = ModelConfig.from_hf(_text_config())

    assert config.is_qwen3_5
    assert config.layer_types == [
        "linear_attention",
        "linear_attention",
        "linear_attention",
        "full_attention",
    ]
    assert config.rotary_config.rotary_dim == 4
    assert config.rotary_config.base == 10_000_000.0


@pytest.mark.known_issue
@pytest.mark.xfail(
    reason=(
        "ModelConfig currently reads legacy num_k_heads names instead of "
        "official linear_* fields"
    ),
    strict=False,
)
def test_qwen35_config_reads_official_linear_attention_fields() -> None:
    config = ModelConfig.from_hf(_text_config())

    assert config.num_k_heads == 3
    assert config.num_v_heads == 6
    assert config.head_k_dim == 8
    assert config.head_v_dim == 12
    assert config.conv1d_kernel_size == 4

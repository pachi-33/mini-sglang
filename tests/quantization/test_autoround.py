from __future__ import annotations

import subprocess
import sys

import pytest
import torch

from minisgl.layers.linear import AutoRoundLinear


def test_importing_autoround_layer_does_not_initialize_cuda() -> None:
    script = """
import torch
assert not torch.cuda.is_initialized()
import minisgl.layers.linear
assert not torch.cuda.is_initialized()
"""
    subprocess.run([sys.executable, "-c", script], check=True, timeout=30)


def _pack_qweight(values: torch.Tensor) -> torch.Tensor:
    """Independent packer for eight K-axis INT4 values per int32."""
    assert values.ndim == 2 and values.shape[0] % 8 == 0
    packed = torch.zeros(values.shape[0] // 8, values.shape[1], dtype=torch.int64)
    for nibble in range(8):
        packed |= (values[nibble::8].to(torch.int64) & 0xF) << (4 * nibble)
    return packed.to(torch.int32)


def _pack_qzeros(zero_points: torch.Tensor) -> torch.Tensor:
    """Pack the checkpoint's transposed GPTQ zero layout independently.

    After unpacking, production transposes ``[group, out/8, nibble]`` to
    ``[group, nibble, out/8]`` before flattening. Therefore output ``o`` maps
    to ``nibble=o//(out/8)`` and packed column ``o%(out/8)``.
    """
    assert zero_points.ndim == 2 and zero_points.shape[1] % 8 == 0
    stored = zero_points.to(torch.int64) - 1
    packed = torch.zeros(zero_points.shape[0], zero_points.shape[1] // 8, dtype=torch.int64)
    packed_columns = packed.shape[1]
    for nibble in range(8):
        start = nibble * packed_columns
        packed |= (stored[:, start : start + packed_columns] & 0xF) << (4 * nibble)
    return packed.to(torch.int32)


def _make_layer() -> tuple[AutoRoundLinear, torch.Tensor]:
    in_features, out_features = 256, 16
    qvalues = (
        torch.arange(in_features * out_features, dtype=torch.int64).reshape(
            in_features, out_features
        )
        % 16
    )
    zero_points = (
        torch.arange((in_features // 128) * out_features, dtype=torch.int64).reshape(
            in_features // 128, out_features
        )
        % 16
    ) + 1
    scales = torch.linspace(
        0.03125,
        0.5,
        steps=(in_features // 128) * out_features,
        dtype=torch.float32,
    ).reshape(in_features // 128, out_features)

    layer = AutoRoundLinear(in_features, out_features)
    layer.qweight = _pack_qweight(qvalues)
    layer.qzeros = _pack_qzeros(zero_points)
    layer.scales = scales.to(torch.float16)

    expected = (
        scales.to(torch.float16).float().unsqueeze(1)
        * (
            qvalues.float().reshape(in_features // 128, 128, out_features)
            - zero_points.float().unsqueeze(1)
        )
    ).reshape(in_features, out_features)
    return layer, expected


def test_autoround_dequant_matches_independent_layout_oracle() -> None:
    layer, expected = _make_layer()
    actual = layer.dequant()

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float32
    assert actual.shape == (256, 16)


def test_autoround_unpack_handles_int32_sign_bit() -> None:
    values = torch.zeros(8, 8, dtype=torch.int64)
    values[7] = 15
    packed = _pack_qweight(values)

    assert torch.all(packed < 0)
    unpacked = torch.stack(
        [((packed >> (4 * nibble)) & 0xF) for nibble in range(8)], dim=1
    ).reshape_as(values)
    assert torch.equal(unpacked, values)


def test_autoround_forward_matches_dense_matmul() -> None:
    layer, weight = _make_layer()
    x = torch.linspace(-1, 1, steps=3 * 256, dtype=torch.float16).reshape(3, 256)

    actual = layer.forward(x)
    expected = (x.float() @ weight).to(x.dtype)

    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == torch.float16


@pytest.mark.parametrize("in_features,out_features", [(129, 8), (128, 10)])
def test_autoround_rejects_unsupported_dimensions(in_features: int, out_features: int) -> None:
    with pytest.raises(ValueError, match="divisible"):
        AutoRoundLinear(in_features, out_features)

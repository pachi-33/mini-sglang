from __future__ import annotations

import pytest
import torch

from minisgl.kernel.triton.quantized_matmul import (
    _DecodeConfig,
    _autoround_w4a16_decode,
    _select_decode_config,
)
from minisgl.layers.linear import AutoRoundLinear


pytestmark = pytest.mark.gpu


def _make_cuda_layer(
    in_features: int, out_features: int, device: torch.device
) -> AutoRoundLinear:
    generator = torch.Generator(device=device).manual_seed(20260815)
    layer = AutoRoundLinear(in_features, out_features)
    layer.qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features // 8, out_features),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    layer.qzeros = torch.randint(
        -(2**31),
        2**31 - 1,
        (in_features // 128, out_features // 8),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    layer.scales = torch.empty(
        (in_features // 128, out_features),
        dtype=torch.float16,
        device=device,
    ).uniform_(0.001, 0.01, generator=generator)
    return layer


@pytest.mark.parametrize("tokens", [1, 7])
def test_autoround_triton_matches_fp32_dequant_reference(tokens: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    device = torch.device("cuda")
    layer = _make_cuda_layer(256, 256, device)
    generator = torch.Generator(device=device).manual_seed(17)
    x = torch.randn(
        (tokens, 256), dtype=torch.float16, device=device, generator=generator
    )

    actual = layer.forward(x)
    expected = (x.float() @ layer.dequant()).to(x.dtype)

    if tokens == 1:
        torch.testing.assert_close(actual, expected, rtol=2e-3, atol=2e-2)
    else:
        # The prefill kernel dequantizes to FP16 before Tensor Core GEMM.
        torch.testing.assert_close(actual, expected, rtol=1e-2, atol=1e-1)


def test_autoround_decode_does_not_allocate_dense_weight() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    device = torch.device("cuda")
    in_features, out_features = 5120, 17408
    layer = _make_cuda_layer(in_features, out_features, device)
    x = torch.randn((1, in_features), dtype=torch.float16, device=device)

    # Compile and populate allocator caches before measuring the steady path.
    warmup = layer.forward(x)
    torch.cuda.synchronize(device)
    del warmup
    torch.cuda.reset_peak_memory_stats(device)
    allocated_before = torch.cuda.memory_allocated(device)

    output = layer.forward(x)
    torch.cuda.synchronize(device)
    peak_delta = torch.cuda.max_memory_allocated(device) - allocated_before

    dense_fp32_bytes = in_features * out_features * 4
    assert output.shape == (1, out_features)
    assert peak_delta < dense_fp32_bytes // 16


def test_autoround_split_k_matches_no_split() -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    device = torch.device("cuda")
    layer = _make_cuda_layer(512, 256, device)
    x = torch.randn((1, 512), dtype=torch.float16, device=device)
    no_split = torch.empty((1, 256), dtype=torch.float16, device=device)
    split = torch.empty_like(no_split)

    _autoround_w4a16_decode(
        x,
        layer.qweight,
        layer.qzeros,
        layer.scales,
        no_split,
        128,
        _DecodeConfig(block_n=64, num_warps=2, split_k=1),
    )
    _autoround_w4a16_decode(
        x,
        layer.qweight,
        layer.qzeros,
        layer.scales,
        split,
        128,
        _DecodeConfig(block_n=32, num_warps=1, split_k=4),
    )

    torch.testing.assert_close(split, no_split, rtol=2e-3, atol=2e-2)


@pytest.mark.parametrize(
    ("k", "n"),
    [
        (5120, 10240),
        (5120, 6144),
        (6144, 5120),
        (5120, 17408),
        (17408, 5120),
        (5120, 12288),
        (5120, 1024),
    ],
)
def test_target_decode_shapes_have_device_specific_configs(k: int, n: int) -> None:
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required")

    capability = torch.cuda.get_device_capability()
    if capability not in {(7, 0), (8, 9)}:
        pytest.skip(f"no fixed Qwen3.5/3.6 config for SM{capability[0]}{capability[1]}")
    assert _select_decode_config(capability, k, n).split_k > 1

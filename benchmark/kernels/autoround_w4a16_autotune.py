#!/usr/bin/env python3
"""Offline autotuner for the seven Qwen3.5/3.6 27B decode W4A16 shapes.

Run this script once per isolated GPU.  It measures the complete configured
path, including the FP32 reduction kernel when split-K is greater than one.
The winning values are intended to be reviewed and copied into
``_DECODE_CONFIGS``; production inference never autotunes at runtime.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch
import triton

from minisgl.kernel.triton.quantized_matmul import (
    _DecodeConfig,
    _autoround_w4a16_decode,
    _fallback_decode_config,
)


GROUP_SIZE = 128
DECODE_SHAPES = (
    (5120, 10240, "linear_attn.in_proj_qkv", 48),
    (5120, 6144, "linear_attn.in_proj_z", 48),
    (6144, 5120, "attention.out_proj", 64),
    (5120, 17408, "mlp.gate_proj/up_proj", 128),
    (17408, 5120, "mlp.down_proj", 64),
    (5120, 12288, "full_attn.q_proj", 16),
    (5120, 1024, "full_attn.k_proj/v_proj", 32),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--block-n", type=int, nargs="+", default=[32, 64, 128, 256])
    parser.add_argument("--num-warps", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--split-k", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument(
        "--shape",
        action="append",
        help="limit tuning to a repeatable KxN shape, for example 5120x1024",
    )
    parser.add_argument("--warmup-ms", type=int, default=100)
    parser.add_argument("--rep-ms", type=int, default=300)
    parser.add_argument("--json-out", type=Path, required=True)
    return parser.parse_args()


def _selected_shapes(requested: list[str] | None) -> list[tuple[int, int, str, int]]:
    if not requested:
        return list(DECODE_SHAPES)
    parsed = {tuple(int(value) for value in item.lower().split("x")) for item in requested}
    known = {(k, n) for k, n, _, _ in DECODE_SHAPES}
    unknown = parsed - known
    if unknown:
        raise ValueError(f"unknown decode shapes: {sorted(unknown)}")
    return [shape for shape in DECODE_SHAPES if shape[:2] in parsed]


def _make_inputs(k: int, n: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator(device=device).manual_seed(k * 100_000 + n)
    x = torch.randn((1, k), dtype=torch.float16, device=device, generator=generator)
    qweight = torch.randint(
        -(2**31),
        2**31 - 1,
        (k // 8, n),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    qzeros = torch.randint(
        -(2**31),
        2**31 - 1,
        (k // GROUP_SIZE, n // 8),
        dtype=torch.int32,
        device=device,
        generator=generator,
    )
    scales = torch.empty(
        (k // GROUP_SIZE, n), dtype=torch.float16, device=device
    ).uniform_(0.001, 0.01, generator=generator)
    output = torch.empty((1, n), dtype=torch.float16, device=device)
    return x, qweight, qzeros, scales, output


def _launch(inputs: tuple[torch.Tensor, ...], config: _DecodeConfig) -> None:
    x, qweight, qzeros, scales, output = inputs
    _autoround_w4a16_decode(
        x,
        qweight,
        qzeros,
        scales,
        output,
        GROUP_SIZE,
        config,
    )


def _candidate_configs(args: argparse.Namespace, k: int) -> list[_DecodeConfig]:
    group_count = k // GROUP_SIZE
    return [
        _DecodeConfig(block_n, num_warps, split_k)
        for block_n in args.block_n
        for num_warps in args.num_warps
        for split_k in args.split_k
        if group_count % split_k == 0
    ]


def _tune_shape(
    args: argparse.Namespace,
    capability: tuple[int, int],
    device: torch.device,
    shape: tuple[int, int, str, int],
) -> dict[str, Any]:
    k, n, operation, calls_per_forward = shape
    inputs = _make_inputs(k, n, device)
    baseline_config = _fallback_decode_config(capability)
    _launch(inputs, baseline_config)
    torch.cuda.synchronize(device)
    baseline_output = inputs[-1].clone()
    baseline_latency_ms = float(
        triton.testing.do_bench(
            lambda: _launch(inputs, baseline_config),
            warmup=args.warmup_ms,
            rep=args.rep_ms,
        )
    )
    baseline = {
        "block_n": baseline_config.block_n,
        "num_warps": baseline_config.num_warps,
        "split_k": baseline_config.split_k,
        "latency_ms": baseline_latency_ms,
    }

    candidates: list[dict[str, Any]] = []
    for config in _candidate_configs(args, k):
        record: dict[str, Any] = {
            "block_n": config.block_n,
            "num_warps": config.num_warps,
            "split_k": config.split_k,
        }
        try:
            _launch(inputs, config)
            torch.cuda.synchronize(device)
            torch.testing.assert_close(
                inputs[-1], baseline_output, rtol=2e-3, atol=2e-2
            )
            latency_ms = float(
                triton.testing.do_bench(
                    lambda: _launch(inputs, config),
                    warmup=args.warmup_ms,
                    rep=args.rep_ms,
                )
            )
            record["latency_ms"] = latency_ms
            print(
                f"{k}x{n} block_n={config.block_n:3d} "
                f"warps={config.num_warps} split_k={config.split_k} "
                f"{latency_ms:.6f} ms",
                flush=True,
            )
        except Exception as error:
            record["error"] = f"{type(error).__name__}: {error}"
            print(
                f"{k}x{n} block_n={config.block_n:3d} "
                f"warps={config.num_warps} split_k={config.split_k} FAILED: {error}",
                flush=True,
            )
        candidates.append(record)

    valid = [record for record in candidates if "latency_ms" in record]
    if not valid:
        raise RuntimeError(f"all configurations failed for {k}x{n}")
    best = min(valid, key=lambda record: record["latency_ms"])
    best = dict(best)
    best["speedup_vs_baseline"] = baseline["latency_ms"] / best["latency_ms"]
    print(
        f"BEST {k}x{n}: block_n={best['block_n']} warps={best['num_warps']} "
        f"split_k={best['split_k']} {best['latency_ms']:.6f} ms "
        f"({best['speedup_vs_baseline']:.3f}x)",
        flush=True,
    )
    del inputs, baseline_output
    torch.cuda.empty_cache()
    return {
        "k": k,
        "n": n,
        "operation": operation,
        "calls_per_model_forward": calls_per_forward,
        "baseline": baseline,
        "best": best,
        "candidates": candidates,
    }


def main() -> int:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required")
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)
    properties = torch.cuda.get_device_properties(device)
    capability = torch.cuda.get_device_capability(device)
    started = time.time()
    results = [
        _tune_shape(args, capability, device, shape)
        for shape in _selected_shapes(args.shape)
    ]
    report = {
        "schema_version": 1,
        "gpu": {
            "index": args.device,
            "name": properties.name,
            "compute_capability": list(capability),
        },
        "software": {
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "triton": triton.__version__,
        },
        "search_space": {
            "block_n": args.block_n,
            "num_warps": args.num_warps,
            "split_k": args.split_k,
            "warmup_ms": args.warmup_ms,
            "rep_ms": args.rep_ms,
        },
        "elapsed_s": time.time() - started,
        "results": results,
    }
    args.json_out.parent.mkdir(parents=True, exist_ok=True)
    args.json_out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"gpu": report["gpu"], "best": [r["best"] for r in results]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

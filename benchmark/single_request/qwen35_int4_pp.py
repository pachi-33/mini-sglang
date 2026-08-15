#!/usr/bin/env python3
"""Benchmark one request on the Qwen3.5/3.6 27B INT4 two-stage PP path.

This deliberately measures batch size one only.  It records model startup,
time to first token, end-to-end request time, every inter-token interval, and
steady-state decode throughput after an optional warmup prefix.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import platform
import socket
import statistics
import time
from pathlib import Path
from typing import Any

import torch
from minisgl.core import SamplingParams
from minisgl.distributed.pp import PPConfig, PPStage
from minisgl.llm import LLM

DEFAULT_PROMPT = (
    "Explain why fusing INT4 dequantization with matrix multiplication improves "
    "single-request language-model inference latency on memory-constrained GPUs."
)


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * percentile
    lower = math.floor(index)
    upper = math.ceil(index)
    if lower == upper:
        return ordered[lower]
    return ordered[lower] * (upper - index) + ordered[upper] * (index - lower)


def _free_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _gpu_inventory() -> list[dict[str, Any]]:
    result = []
    for index in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(index)
        result.append(
            {
                "index": index,
                "name": props.name,
                "compute_capability": f"{props.major}.{props.minor}",
                "total_memory_bytes": props.total_memory,
            }
        )
    return result


class TimedLLM(LLM):
    def __init__(self, *args, **kwargs) -> None:
        self.result_timestamps: list[float] = []
        super().__init__(*args, **kwargs)

    def offline_send_result(self, reply) -> None:
        now = time.perf_counter()
        self.result_timestamps.extend(now for msg in reply if msg.uid == 0)
        super().offline_send_result(reply)


def _build_prompt_ids(llm: LLM, text: str, target_tokens: int | None) -> list[int]:
    seed = llm.tokenizer.encode(text, add_special_tokens=False)
    if not seed:
        raise ValueError("prompt text encoded to zero tokens")
    if target_tokens is None:
        return list(seed)
    repeats = (target_tokens + len(seed) - 1) // len(seed)
    return list((seed * repeats)[:target_tokens])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.environ.get("MINISGL_QWEN35_INT4_PATH"),
        help="checkpoint path; defaults to MINISGL_QWEN35_INT4_PATH",
    )
    parser.add_argument("--prompt-text", default=DEFAULT_PROMPT)
    parser.add_argument(
        "--prompt-tokens",
        type=int,
        default=128,
        help="repeat/truncate the tokenized prompt to this length; use 0 for natural length",
    )
    parser.add_argument("--output-tokens", type=int, default=32)
    parser.add_argument("--decode-warmup-intervals", type=int, default=3)
    parser.add_argument("--stage-boundary", type=int, default=32)
    parser.add_argument("--num-layers", type=int, default=64)
    parser.add_argument("--num-pages", type=int, default=2048)
    parser.add_argument("--max-seq-len", type=int, default=4096)
    parser.add_argument("--max-extend-tokens", type=int, default=8192)
    parser.add_argument("--port", type=int, default=0)
    parser.add_argument("--json-out", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.model:
        raise SystemExit("--model or MINISGL_QWEN35_INT4_PATH is required")
    if torch.cuda.device_count() < 2:
        raise SystemExit("this benchmark requires two visible CUDA devices")
    if args.prompt_tokens < 0 or args.output_tokens < 2:
        raise SystemExit("prompt-tokens must be >= 0 and output-tokens must be >= 2")
    if not 0 < args.stage_boundary < args.num_layers:
        raise SystemExit("stage-boundary must be inside the model layer range")

    os.environ.setdefault("MINISGL_DISABLE_OVERLAP_SCHEDULING", "1")
    port = args.port or _free_tcp_port()
    pp_config = PPConfig(
        stages=[
            PPStage(gpu=0, layer_range=(0, args.stage_boundary)),
            PPStage(gpu=1, layer_range=(args.stage_boundary, args.num_layers)),
        ],
        distributed_addr=f"tcp://127.0.0.1:{port}",
    )

    init_started = time.perf_counter()
    llm = TimedLLM(
        args.model,
        dtype=torch.float16,
        pp_config=pp_config,
        cache_type="naive",
        max_running_req=1,
        num_page_override=args.num_pages,
        max_seq_len_override=args.max_seq_len,
        max_extend_tokens=args.max_extend_tokens,
    )
    model_init_s = time.perf_counter() - init_started
    target_prompt_tokens = args.prompt_tokens or None
    prompt_ids = _build_prompt_ids(llm, args.prompt_text, target_prompt_tokens)

    torch.cuda.reset_peak_memory_stats(llm.device)
    sampling = SamplingParams(
        temperature=0.0,
        top_p=1.0,
        ignore_eos=True,
        max_tokens=args.output_tokens,
    )
    request_started = time.perf_counter()
    output = llm.generate([prompt_ids], sampling)[0]
    generate_returned = time.perf_counter()

    timestamps = llm.result_timestamps
    if len(timestamps) != args.output_tokens:
        raise RuntimeError(
            f"expected {args.output_tokens} result timestamps, received {len(timestamps)}"
        )
    intervals = [right - left for left, right in zip(timestamps, timestamps[1:])]
    warmup = min(args.decode_warmup_intervals, len(intervals))
    steady = intervals[warmup:]
    first_result_s = timestamps[0] - request_started
    result_window_s = timestamps[-1] - timestamps[0]
    request_to_last_result_s = timestamps[-1] - request_started

    metrics = {
        "schema_version": 1,
        "environment": {
            "hostname": socket.gethostname(),
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpus": _gpu_inventory(),
        },
        "model": {
            "path": str(Path(args.model).resolve()),
            "dtype": "float16",
            "quantization": "AutoRound INT4",
            "quantized_linear_backend": "Triton fused W4A16",
        },
        "pipeline_parallel": {
            "stages": [
                {"gpu": 0, "layer_range": [0, args.stage_boundary]},
                {"gpu": 1, "layer_range": [args.stage_boundary, args.num_layers]},
            ],
            "transport": "gloo-host-staging",
            "distributed_addr": f"tcp://127.0.0.1:{port}",
        },
        "request": {
            "batch_size": 1,
            "input_tokens": len(prompt_ids),
            "output_tokens": len(output["token_ids"]),
            "ignore_eos": True,
            "cache_type": "naive",
            "max_running_requests": 1,
            "max_extend_tokens": args.max_extend_tokens,
            "num_pages": args.num_pages,
            "token_ids": output["token_ids"],
        },
        "timing": {
            "model_init_s": model_init_s,
            "ttft_s": first_result_s,
            "request_to_last_result_s": request_to_last_result_s,
            "generate_call_s": generate_returned - request_started,
            "decode_result_window_s": result_window_s,
            "inter_token_ms": [value * 1000 for value in intervals],
            "inter_token_p50_ms": statistics.median(intervals) * 1000,
            "inter_token_p95_ms": _percentile(intervals, 0.95) * 1000,
            "decode_tokens_per_s": len(intervals) / result_window_s,
            "steady_state_excluded_intervals": warmup,
            "steady_inter_token_p50_ms": (statistics.median(steady) * 1000 if steady else None),
            "steady_inter_token_p95_ms": (_percentile(steady, 0.95) * 1000 if steady else None),
            "steady_decode_tokens_per_s": (len(steady) / sum(steady) if steady else None),
            "output_tokens_per_s_including_ttft": (
                len(output["token_ids"]) / request_to_last_result_s
            ),
        },
        "memory": {
            "rank0_peak_allocated_bytes_during_request": torch.cuda.max_memory_allocated(llm.device)
        },
    }

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    timing = metrics["timing"]
    print(json.dumps(metrics, indent=2))
    print(
        "single-request benchmark: "
        f"TTFT={timing['ttft_s']:.3f}s, "
        f"decode={timing['decode_tokens_per_s']:.3f} tok/s, "
        f"steady={timing['steady_decode_tokens_per_s']:.3f} tok/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

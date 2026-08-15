# Qwen3.5/3.6 27B INT4 PP — shape-autotuned split-K decode

This follow-up measures the per-shape SM70/SM89 split-K configurations selected
by `benchmark/kernels/autoround_w4a16_autotune.py`. It is directly comparable
with the warm-cache fused W4A16 run at `fef4a3a`.

## Reproducibility

- Date: 2026-08-15 (Asia/Shanghai)
- Branch: `feat/qwen3.6-w4a16-triton`
- Untuned fused implementation: `fef4a3a`
- Autotuned implementation: `cf58d92`
- Checkpoint: `Qwen3.6-27B-int4-AutoRound_fp16`
- Python 3.12.13, PyTorch 2.9.1+cu128, CUDA 12.8, Triton 3.5.1
- GPU 0: NVIDIA GeForce RTX 4070 SUPER, SM89, 12,282 MiB
- GPU 1: Tesla V100-SXM2-16GB, SM70, 16,384 MiB
- PP stages: GPU 0 layers `[0, 32)`, GPU 1 layers `[32, 64)`
- Batch size one, 128 input tokens, 32 output tokens, greedy decoding,
  `ignore_eos=True`, naive cache, and `max_running_req=1`

Command:

```bash
export MINISGL_QWEN35_INT4_PATH=/home/yaozhenyang/huggingface/Qwen3.6-27B-int4-AutoRound_fp16
/home/yaozhenyang/downloads/yes/envs/minisglang/bin/python \
  benchmark/single_request/qwen35_int4_pp.py \
  --prompt-tokens 128 \
  --output-tokens 32 \
  --json-out /tmp/qwen35_int4_pp_w4a16_autotuned_warm_20260815.json
```

The reported comparison uses a second process run after Triton compilation
cache population, matching the previous warm-cache fused result.

## Results

| Metric | Fused, untuned | Fused, shape-autotuned | Change |
|---|---:|---:|---:|
| Model initialization | 8.221 s | 8.153 s | -0.8% |
| TTFT | 2.137 s | 2.086 s | 1.02x faster |
| Request start to last token | 6.399 s | 4.323 s | 1.48x faster |
| Full `generate()` call | 7.472 s | 5.395 s | 1.38x faster |
| Decode result window, 31 intervals | 4.262 s | 2.237 s | 1.90x faster |
| Decode throughput including first interval | 7.274 token/s | 13.856 token/s | 1.90x |
| Inter-token latency p50 | 128.036 ms | 61.911 ms | 2.07x lower |
| Steady decode throughput | 7.811 token/s | 16.108 token/s | 2.06x |
| Steady inter-token latency p50 | 128.030 ms | 61.892 ms | 2.07x lower |
| Steady inter-token latency p95 | 128.147 ms | 62.909 ms | 2.04x lower |
| Output throughput including TTFT | 5.001 token/s | 7.402 token/s | 1.48x |
| Rank-0 peak allocated memory | 8.891 GiB | 8.891 GiB | unchanged |

All 32 output token IDs are identical to both the untuned fused run and the
original unfused baseline. The real-model PP integration test also passes.

The first decode interval is still cold: 374.97 ms versus a 61.89 ms steady
median. Split-K itself is offline-autotuned; this remaining one-time cost is
CUDA module/kernel first-use setup in each freshly spawned PP worker, not
runtime configuration search.

## Interpretation

The isolated, call-count-weighted W4A16 microbenchmarks improved 2.618x on
SM89 and 4.076x on SM70. End-to-end decode improves 2.06x because quantized
Linear is no longer the only significant cost: GatedDelta/norm elementwise
kernels, launch gaps, the stage-1 LM head, and PP control remain unchanged.
The selected configurations and full microbenchmark table are recorded in
`benchmark/kernels/results/2026-08-15_qwen35_int4_decode_w4a16_autotune.md`.

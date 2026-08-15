# Qwen3.5/3.6 27B W4A16 decode autotune

This is an isolated M=1 kernel measurement for the seven quantized Linear
shapes used by the 64-layer model. It tunes the RTX 4070 SUPER and Tesla V100
separately. End-to-end latency is measured by the single-request benchmark.

## Method

- Commit before this change: `fef4a3a`
- PyTorch 2.9.1+cu128, CUDA 12.8, Triton 3.5.1
- Search: `BLOCK_N={32,64,128,256}`, `num_warps={1,2,4,8}`,
  `split-K={1,2,4,8}`
- Timing: 100 ms warmup and 300 ms measurement per candidate
- Every candidate was compared with the existing no-split output before timing
- Split-K measurements include allocation/launch of the FP32 partial buffer and
  the second reduction kernel

Commands:

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark/kernels/autoround_w4a16_autotune.py \
  --json-out /tmp/w4a16-autotune-4070s.json
CUDA_VISIBLE_DEVICES=1 python benchmark/kernels/autoround_w4a16_autotune.py \
  --json-out /tmp/w4a16-autotune-v100.json
```

## RTX 4070 SUPER (SM89)

| K x N | Calls/forward | Baseline ms | BLOCK_N | Warps | Split-K | Best ms | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5120 x 10240 | 48 | 0.214408 | 32 | 1 | 8 | 0.085575 | 2.506x |
| 5120 x 6144 | 48 | 0.151822 | 64 | 1 | 8 | 0.055508 | 2.735x |
| 6144 x 5120 | 64 | 0.175907 | 32 | 1 | 8 | 0.055009 | 3.198x |
| 5120 x 17408 | 128 | 0.268682 | 32 | 1 | 4 | 0.140777 | 1.909x |
| 17408 x 5120 | 64 | 0.497150 | 64 | 1 | 8 | 0.139719 | 3.558x |
| 5120 x 12288 | 16 | 0.204712 | 64 | 1 | 2 | 0.101900 | 2.009x |
| 5120 x 1024 | 32 | 0.160653 | 64 | 1 | 8 | 0.020011 | 8.028x |

Call-count-weighted W4A16 time is 103.462 ms before tuning and 39.525 ms
after tuning, a 2.618x isolated-kernel improvement.

## Tesla V100 (SM70)

| K x N | Calls/forward | Baseline ms | BLOCK_N | Warps | Split-K | Best ms | Speedup |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5120 x 10240 | 48 | 0.240430 | 32 | 1 | 8 | 0.059482 | 4.042x |
| 5120 x 6144 | 48 | 0.205660 | 32 | 1 | 8 | 0.045432 | 4.527x |
| 6144 x 5120 | 64 | 0.188659 | 32 | 1 | 8 | 0.047912 | 3.938x |
| 5120 x 17408 | 128 | 0.309498 | 32 | 1 | 4 | 0.091013 | 3.401x |
| 17408 x 5120 | 64 | 0.525120 | 32 | 1 | 8 | 0.106218 | 4.944x |
| 5120 x 12288 | 16 | 0.258415 | 32 | 1 | 4 | 0.071904 | 3.594x |
| 5120 x 1024 | 32 | 0.161394 | 32 | 2 | 8 | 0.023832 | 6.772x |

Call-count-weighted W4A16 time is 116.009 ms before tuning and 28.463 ms
after tuning, a 4.076x isolated-kernel improvement. V100 wins several of these
memory-bound shapes despite its older SM because its HBM2 bandwidth is much
higher than the 4070 SUPER's GDDR6X bandwidth.

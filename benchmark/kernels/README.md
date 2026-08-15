# Kernel microbenchmarks

This directory contains isolated kernel measurements. They do not replace the
end-to-end single-request benchmark in `benchmark/single_request/`.

`autoround_w4a16_autotune.py` searches `BLOCK_N`, `num_warps`, and split-K for
the seven fixed M=1 quantized-linear shapes in Qwen3.5/3.6 27B. Run it in a
fresh process with one visible GPU so Triton compiles for only that GPU's
architecture:

```bash
CUDA_VISIBLE_DEVICES=0 python benchmark/kernels/autoround_w4a16_autotune.py \
  --json-out /tmp/w4a16-autotune-gpu0.json
```

The script checks every candidate against the existing no-split kernel output
before timing it. Split-K timings include the second FP32 reduction kernel.
Runtime inference uses only reviewed configurations copied into the production
lookup table; it never performs online autotuning.

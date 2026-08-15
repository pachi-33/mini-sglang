# Qwen3.5/3.6 INT4 single-request benchmark

This directory measures only batch size one on the heterogeneous two-stage PP
deployment. It is intentionally separate from the existing throughput
benchmarks under `benchmark/offline` and `benchmark/online`.

The benchmark fixes the operational policy to the currently correct target
path:

- `cache_type=naive`
- `max_running_req=1`
- greedy decoding with `ignore_eos=True`
- GPU 0 owns layers `[0, 32)` and GPU 1 owns `[32, 64)` by default

It reports model initialization, TTFT, each inter-token latency, p50/p95 decode
latency, decode tokens/s, a steady-state value excluding the first three decode
intervals, and rank-0 peak allocated memory. Model loading is reported but is
not included in request latency.

Run the reproducible benchmark:

```bash
export MINISGL_QWEN35_INT4_PATH=/path/to/Qwen3.6-27B-int4-AutoRound_fp16
/path/to/minisglang/bin/python benchmark/single_request/qwen35_int4_pp.py \
  --prompt-tokens 128 \
  --output-tokens 32 \
  --json-out /tmp/qwen35_int4_pp.json
```

The JSON output is a raw machine-readable artifact and is ignored by Git.
Reviewed baseline and optimized numbers belong in `results/*.md`, including the commit,
hardware, software versions, exact command, and interpretation notes.

The opt-in real-model integration test invokes the same executable with the
short fixed `Hello` smoke case, so the benchmark and tested production path
cannot silently drift apart.

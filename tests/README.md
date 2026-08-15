# Test layout

- `quantization/`: checkpoint packing/dequantization contracts and fused CUDA
  quantized-kernel tests, independent of a particular model implementation.
- `models/qwen3_5/`: small CPU tests for Qwen3.5/3.6 hybrid-model math and
  configuration mapping.
- `kvcache/`: state-pool ownership and lifecycle primitives.
- `integration/qwen3_5/`: opt-in external-checkpoint and multi-GPU tests.
- `reference/`: diagnostic harnesses that pytest must not treat as oracles.

Fast target tests:

```bash
pytest -q tests/quantization tests/models/qwen3_5 tests/kvcache
```

The real 27B two-GPU smoke test is intentionally opt-in:

```bash
export MINISGL_QWEN35_INT4_PATH=/path/to/Qwen3.6-27B-int4-AutoRound_fp16
export MINISGL_RUN_27B_TESTS=1
pytest -q tests/integration/qwen3_5 -m model_27b
```

Tests marked `known_issue` are executable specifications for correctness gaps
found during baseline analysis. They are xfailed until the corresponding
production behavior is fixed. The costly real-model known-issue cases require
an additional explicit opt-in:

```bash
export MINISGL_RUN_KNOWN_ISSUE_TESTS=1
pytest -q tests/integration/qwen3_5 -m "model_27b and known_issue"
```

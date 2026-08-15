#!/usr/bin/env bash
# Launch the Qwen3.5/3.6 27B INT4 checkpoint in the single-request PP shell.
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/yaozhenyang/downloads/yes/envs/minisglang/bin/python}"
MODEL_PATH="${MINISGL_QWEN35_INT4_PATH:-/home/yaozhenyang/huggingface/Qwen3.6-27B-int4-AutoRound_fp16}"

exec "${PYTHON_BIN}" -m minisgl.shell \
    --model-path "${MODEL_PATH}" \
    --dtype float16 \
    --cache-type naive \
    --pp-stages "0:0-32,1:32-64" \
    --num-pages 2048

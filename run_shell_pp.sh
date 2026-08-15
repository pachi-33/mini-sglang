#!/usr/bin/env bash
# Launch Qwen3.6-27B-int4 in mini-sglang interactive shell, PP split over 2 GPUs.
set -e
PY=${PY:-/home/yaozhenyang/downloads/yes/envs/minisglang/bin/python}
exec "$PY" -m minisgl.shell \
    --model-path /home/yaozhenyang/huggingface/Qwen3.6-27B-int4-AutoRound_fp16 \
    --dtype float16 \
    --pp-stages "0:0-32,1:32-64" \
    --num-pages 2048

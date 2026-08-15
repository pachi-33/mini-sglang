#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PROFILE_DIR="${SCRIPT_DIR}/reports"

NSYS_BIN="${NSYS_BIN:-nsys}"
PYTHON_BIN="${PYTHON_BIN:-/home/yaozhenyang/downloads/yes/envs/minisglang/bin/python}"
MODEL_PATH="${MINISGL_QWEN35_INT4_PATH:-/home/yaozhenyang/huggingface/Qwen3.6-27B-int4-AutoRound_fp16}"
REPORT_BASENAME="${REPORT_BASENAME:-qwen35_pp_python_cuda_stack}"
PP_OUTPUT_JSON="${PP_OUTPUT_JSON:-${PROFILE_DIR}/${REPORT_BASENAME}_output.json}"
CUDA_BACKTRACE="${CUDA_BACKTRACE:-kernel:0}"
PYTHON_SAMPLING_FREQUENCY="${PYTHON_SAMPLING_FREQUENCY:-1000}"

REPORT_PATH="${PROFILE_DIR}/${REPORT_BASENAME}.nsys-rep"
SQLITE_PATH="${PROFILE_DIR}/${REPORT_BASENAME}.sqlite"

# Calling a conda environment's Python by absolute path does not activate the
# environment for subprocesses. mini-sglang's AOT extension build invokes
# `ninja`, so expose the environment's bin directory explicitly.
export PATH="$(dirname "${PYTHON_BIN}"):${PATH}"

mkdir -p "${PROFILE_DIR}"
cd "${PROJECT_ROOT}"

echo "Project:        ${PROJECT_ROOT}"
echo "Python:         ${PYTHON_BIN}"
echo "Nsight report:  ${REPORT_PATH}"
echo "SQLite export:  ${SQLITE_PATH}"
echo "CUDA trigger:   ${CUDA_BACKTRACE}"

"${NSYS_BIN}" profile \
  --trace=cuda,nvtx,osrt \
  --sample=process-tree \
  --backtrace=dwarf \
  --cudabacktrace="${CUDA_BACKTRACE}" \
  --python-backtrace=cuda \
  --python-sampling=true \
  --python-sampling-frequency="${PYTHON_SAMPLING_FREQUENCY}" \
  --wait=all \
  --force-overwrite=true \
  --output="${PROFILE_DIR}/${REPORT_BASENAME}" \
  "${PYTHON_BIN}" benchmark/single_request/qwen35_int4_pp.py \
    --model "${MODEL_PATH}" \
    --prompt-text "Hello" \
    --prompt-tokens 0 \
    --output-tokens 8 \
    --json-out "${PP_OUTPUT_JSON}"

# Python frame metadata lives in NVTX_EVENTS.jsonText. Nsight 2024.6 omits
# that payload from SQLite unless --include-json=true is specified explicitly.
"${NSYS_BIN}" export \
  --type=sqlite \
  --include-json=true \
  --force-overwrite=true \
  --output="${SQLITE_PATH}" \
  "${REPORT_PATH}"

echo
"${PYTHON_BIN}" "${SCRIPT_DIR}/trace_cuda_python.py" "${SQLITE_PATH}" summary

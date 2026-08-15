# Nsight Systems: CUDA activity to Python source

This directory contains a reproducible Nsight Systems 2024.6 workflow for the
two-GPU Qwen3.5 pipeline-parallel example in `test_qwen35_pp.py`.

The important relationship is:

```text
GPU kernel
  -- correlationId + decoded PID --> CUDA Runtime/Driver API
  -- exact globalTid + start ------> Python Backtrace on CUDA (NVTX JSON)
  -- StringIds lookup -------------> Python file:line:function
```

Periodic Python sampling is useful for CPU hotspots, but it cannot precisely
answer which Python call launched one particular CUDA operation.  The exact
link requires both `--cudabacktrace=...` and `--python-backtrace=cuda`.

## Generate the full two-GPU report

From the `mini-sglang` root:

```bash
bash profiling/python_cuda_stack/profile_qwen35_pp.sh
```

Defaults reproduce `--mode pp --prompt Hello` and use the `minisglang` Python.
The launcher also prepends that environment's `bin` directory to `PATH`, which
is required when mini-sglang invokes `ninja` to build an AOT extension.
Reports are written under `profiling/python_cuda_stack/reports/`:

- `qwen35_pp_python_cuda_stack.nsys-rep` — open this in Nsight Systems UI.
- `qwen35_pp_python_cuda_stack.sqlite` — queryable export with Python JSON.
- `qwen35_pp_python_cuda_stack_output.json` — model output.

Two reports have already been generated on this host:

- `qwen35_pp_python_cuda_stack.*` uses `kernel:0` and is the smaller report for
  following kernel launches to Python.
- `qwen35_pp_all_cuda_stack.*` uses `all:0` and additionally captures Python
  stacks for memcpy, synchronization, allocation, and other CUDA APIs.

See `REPORT_ANALYSIS.zh-CN.md` for measured coverage and concrete source-line
examples from both reports.

Useful environment overrides:

```bash
REPORT_BASENAME=experiment_02 \
PROMPT='Explain CUDA graphs' \
CUDA_BACKTRACE='kernel:1000' \
bash profiling/python_cuda_stack/profile_qwen35_pp.sh
```

`kernel:0` records Python stacks for kernel-launch APIs and gives the best
general teaching report, at noticeable overhead. `kernel:1000` ignores launch
APIs shorter than 1000 ns and makes a smaller report. `all:0` also triggers on
memory and synchronization APIs, but can be very large. On this host's Nsight
Systems 2024.6.2, neither trigger injects a stack for `cuLaunchKernelEx`; the
query tool reports that limitation instead of guessing a Python call site.

Nsight Systems 2024.6 accepts `--sample=process-tree`; it does **not** accept
`--sample=cpu`. CPU backtraces on this host use DWARF because LBR is unavailable.

## Query a Python stack

Set a short variable for the report:

```bash
DB=profiling/python_cuda_stack/reports/qwen35_pp_python_cuda_stack.sqlite
PYTHON=/home/yaozhenyang/downloads/yes/envs/minisglang/bin/python
```

Check that the expected data was captured:

```bash
$PYTHON profiling/python_cuda_stack/trace_cuda_python.py "$DB" summary
```

Start from the longest GPU kernels:

```bash
$PYTHON profiling/python_cuda_stack/trace_cuda_python.py "$DB" \
  kernel --sort duration --limit 5
```

Filter by a kernel or CUDA API substring:

```bash
$PYTHON profiling/python_cuda_stack/trace_cuda_python.py "$DB" \
  kernel --name matmul --limit 5

$PYTHON profiling/python_cuda_stack/trace_cuda_python.py "$DB" \
  api --name cudaLaunchKernel --sort start --limit 5
```

For the `all:0` report, this directly reveals the PP host-transfer call site:

```bash
DB=profiling/python_cuda_stack/reports/qwen35_pp_all_cuda_stack.sqlite
$PYTHON profiling/python_cuda_stack/trace_cuda_python.py "$DB" \
  api --name cudaMemcpyAsync --sort duration --limit 5
```

Each match prints the GPU/device/stream, kernel duration, correlated CUDA API,
exact timestamp match, nearest frame owned by this project, and the complete
Python stack in caller-to-API order. Add `--json` for machine-readable output.

## Why the explicit export step matters

In Nsight Systems 2024.6, Python stacks are exported in
`NVTX_EVENTS.jsonText`, under the JSON key `Python Backtrace on CUDA`. The
`File` and `Function` fields are IDs into `StringIds`; `Line` is the source
line number. A normal SQLite export omits the JSON payload, so always run:

```bash
nsys export \
  --type=sqlite \
  --include-json=true \
  --force-overwrite=true \
  --output=report.sqlite \
  report.nsys-rep
```

The query script uses the exact `globalTid + start` match first. This was
verified for every Python-on-CUDA event in the local smoke report. It then
guards the `correlationId` join with the decoded process ID, which matters for
the two PP worker processes because correlation IDs are process-local.

## Troubleshooting

Check whether Linux CPU sampling/backtraces are available:

```bash
nsys status --environment
```

If `summary` reports zero Python-on-CUDA backtraces, confirm that profiling used
all of `--sample=process-tree`, `--cudabacktrace=kernel:0`, and
`--python-backtrace=cuda`, then re-export with `--include-json=true`.

Keep the `.nsys-rep` as the primary artifact. The SQLite schema can change
between Nsight Systems versions and is best treated as a derived analysis file.

Reference: [Nsight Systems 2024.6 User Guide](https://docs.nvidia.com/nsight-systems/2024.6/UserGuide/index.html).

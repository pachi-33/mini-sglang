# Qwen3.5 两卡 PP：Python/CUDA 回溯实测

采集日期：2026-08-14  
Nsight Systems：2024.6.2  
环境：`minisglang`，GPU 0 = RTX 4070 SUPER，GPU 1 = Tesla V100 16GB

## 已生成的报告

| 报告 | 触发器 | `.nsys-rep` | SQLite | 用途 |
|---|---:|---:|---:|---|
| `qwen35_pp_python_cuda_stack` | `kernel:0` | 23 MB | 368 MB | 从大多数 GPU kernel 精确回溯到 Python |
| `qwen35_pp_all_cuda_stack` | `all:0` | 24 MB | 391 MB | 还可查询 memcpy、同步、分配等 CUDA API |

两次运行的输出相同：

```json
[[11, 271, 40, 1044, 4313, 310, 958, 279]]
```

两份 SQLite 均通过 `PRAGMA quick_check`；实际导出 schema 版本为 `3.16.1`。

这些报告位于 `profiling/python_cuda_stack/reports/`。`.nsys-rep` 用 Nsight
Systems UI 打开；SQLite 用本目录的 `trace_cuda_python.py` 查询。

## 覆盖率

`kernel:0` 报告：

- GPU kernel：120,643
- CUDA API 记录：254,355
- `Python Backtrace on CUDA`：120,387
- 完全相同 `globalTid + start` 匹配到 CUDA API：120,387 / 120,387
- 再经 `correlationId + PID` 匹配到 GPU kernel：120,387
- kernel 到 Python 的精确覆盖率：99.788%
- PP rank 0 / GPU 0：59,748 条；PP rank 1 / GPU 1：60,639 条

`all:0` 报告：

- CUDA API 记录：261,530
- Python-on-CUDA 回溯：127,565
- 比 `kernel:0` 多 7,178 条 API 回溯，主要来自 memcpy、同步与分配
- 精确连到 Python 的 GPU kernel 仍为 120,387

开启 Python backtrace 会产生明显开销，所以这些报告适合回答“是谁发起了
这个 CUDA 操作”，不应直接拿采集后的墙钟时间做最终性能对比。性能比较应再
生成一份不开 CUDA/Python backtrace 的低开销 Systems 报告。

## 关联方法

逻辑链路为：

```text
GPU kernel
  -- correlationId + PID --> CUDA Runtime/Driver API
  -- globalTid + start ---> NVTX_EVENTS 中的 Python Backtrace on CUDA
  -- StringIds -----------> file:line:function
```

PP 是多进程程序，`correlationId` 只在进程内可靠，因此必须同时比较 PID。
Nsight 的序列化 ID 可这样解 PID：

```python
pid = (global_id >> 24) & 0xFFFFFF
```

SQL 主干如下；JSON frame 的 `File` 和 `Function` 还需查 `StringIds` 解码：

```sql
SELECT
  k.rowid AS kernel_row,
  r.rowid AS cuda_api_row,
  api_name.value AS cuda_api,
  n.jsonText
FROM CUPTI_ACTIVITY_KIND_KERNEL AS k
JOIN CUPTI_ACTIVITY_KIND_RUNTIME AS r
  ON r.correlationId = k.correlationId
 AND ((r.globalTid >> 24) & 16777215)
     = ((k.globalPid >> 24) & 16777215)
JOIN NVTX_EVENTS AS n
  ON n.globalTid = r.globalTid
 AND n.start = r.start
LEFT JOIN StringIds AS api_name ON api_name.id = r.nameId
WHERE n.jsonText LIKE '%"Python Backtrace on CUDA"%';
```

SQLite 导出必须显式使用 `--include-json=true`；否则 `jsonText` 不包含 Python
frame，无法得到文件和行号。

## 已验证的源码链路

### GPU 0：量化权重反量化

最长样例之一：

```text
GPU kernel row 71353
  vectorized_elementwise_kernel, 3.250 ms, GPU 0
CUDA API row 153836
  cudaLaunchKernel, correlationId=475906
Python 最近项目 frame
  python/minisgl/layers/linear.py:71, dequant()
```

回溯的项目调用链为：

```text
test_qwen35_pp.py:69 run_mode
  -> scheduler.py:231 _forward
  -> engine.py:333 forward_batch
  -> models/pp.py:81 forward
  -> models/qwen3_next.py:354 forward
  -> models/qwen3_next.py:162 forward
  -> layers/linear.py:85 forward
  -> layers/linear.py:71 dequant
```

第 71 行是 `qweight` 的位移与掩码张量表达式，确实会发射该 elementwise
kernel。

### GPU 1：输出 embedding / linear

```text
GPU kernel row 120637
  Kernel2, 3.531 ms, GPU 1
CUDA API row 254300
  cuLaunchKernel, correlationId=783460
Python 最近项目 frame
  python/minisgl/layers/embedding.py:98, forward()
```

第 98 行是 `F.linear(x, module.weight, self.bias)`。

### PP 通信：GPU 到 host 的拷贝

在 `all:0` 报告中查询最长的 `cudaMemcpyAsync`：

```text
CUDA API row 118241
  cudaMemcpyAsync, 111.287 ms
Python 最近项目 frame
  python/minisgl/distributed/pp.py:113, send_hidden()
```

第 113 行是 `x_cpu = x.detach().cpu()`。这与代码注释中的 Gloo host 中转一致，
也是在密集 PP 时间轴中值得先看的一个具体锚点。

## 2024.6.2 的 `cuLaunchKernelEx` 限制

有 256 个 kernel 没有精确 Python 触发栈：

- `_paged_attn_kernel`：GPU 0 上 64 次，GPU 1 上 64 次
- `_apply_rope_kernel`：GPU 0 上 64 次，GPU 1 上 64 次

它们都通过 `cuLaunchKernelEx` 发射。检查两个报告后确认：即使用 `all:0`，
相应 API 的 `callchainId` 仍为空，也没有同时间戳的 `Python Backtrace on CUDA`
事件。因此不能用最近周期采样冒充精确调用点。查询器在过滤这些 kernel 时会
明确显示“API 没有 exact Python payload”。后续课程若要研究它们，可在项目的
attention/rope Python 入口加窄范围 NVTX 标记，再用时间包含关系定位；或者升级
Nsight Systems 后重新验证该 API 是否已支持触发回溯。

## 快速复现查询

```bash
cd /home/yaozhenyang/workspace/mini-sglang
PY=/home/yaozhenyang/downloads/yes/envs/minisglang/bin/python

DB=profiling/python_cuda_stack/reports/qwen35_pp_python_cuda_stack.sqlite
$PY profiling/python_cuda_stack/trace_cuda_python.py "$DB" summary
$PY profiling/python_cuda_stack/trace_cuda_python.py "$DB" \
  kernel --device 0 --sort duration --limit 3

DB=profiling/python_cuda_stack/reports/qwen35_pp_all_cuda_stack.sqlite
$PY profiling/python_cuda_stack/trace_cuda_python.py "$DB" \
  api --name cudaMemcpyAsync --sort duration --limit 3
$PY profiling/python_cuda_stack/trace_cuda_python.py "$DB" \
  kernel --name _paged_attn_kernel --limit 1
```

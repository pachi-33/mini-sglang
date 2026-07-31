# 流水线并行（Pipeline Parallelism）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把单卡装不下的模型按层切分到多张 GPU（每 GPU 一进程）跑推理，先保正确性再谈性能。

**Architecture:** 复制式调度 + gloo 点对点。每个 stage 进程跑完整 `Engine`+`Scheduler`，模型只实例化/加载本地层切片（其余权重停留 meta、零显存）。所有 stage 的调度状态（req、token_pool、page_table）靠确定性调度 + 广播保持逐位一致。每轮迭代集体顺序统一为 `[msg-broadcast] → [hidden send/recv] → [next_tokens-broadcast]`，无死锁。

**Tech Stack:** PyTorch `torch.distributed`（gloo 后端，控制面 `broadcast_object_list` / 张量面 `dist.send/recv`）、`multiprocessing("spawn")` 拉子进程、`torch_dtype(bf16)`。

## Global Constraints

- 分支 `feat/pp-int4`；每完成一个 task 提交一次。
- Python 包根目录：`python/minisgl`。
- PP 只用 **gloo**（禁 NCCL）；每个 stage 内部 `tp_info` 恒为 `(0,1)`（纯 PP，级内无 TP）。
- PP 强制 `cuda_graph_max_bs=0`、强制 `normal_loop`（禁 overlap scheduling）。
- PP 要求运行时**所有 stage 的 GPU 对所有进程同时可见**（`CUDA_VISIBLE_DEVICES` 不能只留一张）。
- `num_pages` 跨 stage 取 MIN（gloo allreduce），保证各 stage 页面索引一致。
- 验证判据（宽松）：greedy 短序列前 5 个 token 与单卡参考一致 + 输出非乱码 + 同一 PP 配置跑两遍完全一致。
- 单元测试必须 CPU-only（不下载模型、不碰 GPU）；唯一 GPU 测试是 e2e `test_pp_inference.py`（仓库根，不放进 `tests/`，避免被 pytest 自动收集）。
- 模型结构约束：所有已注册模型（Llama/Qwen2/Qwen3/Qwen3Moe/Mistral）结构一致——`model.embed_tokens` / `model.layers` (OPList) / `model.norm` / `lm_head`，residual stream 为 `(x, residual) = layer.forward(x, residual)`。本计划只依赖该公共结构，不改任何模型类。
- 不支持：dummy weight 之外的多轮 `generate()`（PP LLM 单实例单次 generate）；非离线（server）模式 PP；microbatch 流水重叠；级内 TP。

---

## Task 1: `distributed/pp.py` 配置结构 + 校验

**Files:**
- Create: `python/minisgl/distributed/pp.py`
- Test: `tests/core/test_pp_config.py`

**Interfaces:**
- Produces: `PPStage(gpu, layer_range)`、`PPConfig(stages, distributed_addr)`、`PPInfo(rank, size, stages, distributed_addr, gpu, layer_start, layer_end)`、`build_pp_info(pp_config, rank) -> PPInfo`、`validate_pp_info(pp_info, num_layers) -> None`。

- [ ] **Step 1: 写失败测试**

```python
# tests/core/test_pp_config.py
import pytest

from minisgl.distributed.pp import PPConfig, PPStage, build_pp_info, validate_pp_info


def _pp():
    return PPConfig(
        stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=1, layer_range=(14, 28))]
    )


def test_build_pp_info_roles():
    info0 = build_pp_info(_pp(), 0)
    info1 = build_pp_info(_pp(), 1)
    assert info0.is_first and not info0.is_last
    assert not info1.is_first and info1.is_last
    assert info0.num_local_layers == 14 and info1.num_local_layers == 14
    assert info0.gpu == 0 and info1.gpu == 1
    assert info0.prev_rank == -1 and info0.next_rank == 1
    assert info1.prev_rank == 0 and info1.next_rank == 2


def test_validate_ok():
    validate_pp_info(build_pp_info(_pp(), 0), 28)


def test_validate_noncontiguous():
    pp = PPConfig(stages=[PPStage(gpu=0, layer_range=(0, 10)), PPStage(gpu=1, layer_range=(11, 28))])
    with pytest.raises(AssertionError, match="contiguous"):
        build_pp_info(pp, 0)


def test_validate_wrong_coverage():
    pp = PPConfig(stages=[PPStage(gpu=0, layer_range=(0, 10)), PPStage(gpu=1, layer_range=(10, 20))])
    with pytest.raises(AssertionError, match="cover"):
        validate_pp_info(build_pp_info(pp, 0), 28)


def test_validate_dup_gpu():
    pp = PPConfig(stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=0, layer_range=(14, 28))])
    with pytest.raises(AssertionError, match="distinct"):
        build_pp_info(pp, 0)


def test_validate_empty_range():
    pp = PPConfig(stages=[PPStage(gpu=0, layer_range=(0, 0)), PPStage(gpu=1, layer_range=(0, 28))])
    with pytest.raises(AssertionError, match="non-empty"):
        build_pp_info(pp, 0)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/core/test_pp_config.py -v`
Expected: FAIL with `ModuleNotFoundError: minisgl.distributed.pp`

- [ ] **Step 3: 写最小实现**

```python
# python/minisgl/distributed/pp.py
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PPStage:
    gpu: int  # CUDA 设备号（相对 CUDA_VISIBLE_DEVICES）
    layer_range: tuple[int, int]  # 全局层区间 [start, end)


@dataclass(frozen=True)
class PPConfig:
    stages: list[PPStage]  # 至少 2 个 stage，layer_range 连续覆盖 [0, num_layers)
    distributed_addr: str = "tcp://127.0.0.1:2345"


@dataclass(frozen=True)
class PPInfo:
    rank: int
    size: int
    stages: tuple[PPStage, ...]
    distributed_addr: str
    gpu: int
    layer_start: int
    layer_end: int

    @property
    def num_local_layers(self) -> int:
        return self.layer_end - self.layer_start

    @property
    def is_first(self) -> bool:
        return self.rank == 0

    @property
    def is_last(self) -> bool:
        return self.rank == self.size - 1

    @property
    def next_rank(self) -> int:
        return self.rank + 1

    @property
    def prev_rank(self) -> int:
        return self.rank - 1


def build_pp_info(pp_config: PPConfig, rank: int) -> PPInfo:
    """结构校验 + 构造指定 rank 的 PPInfo。可在 spawn 子进程前调用，fail-fast。"""
    stages = pp_config.stages
    assert len(stages) >= 2, "PP requires at least 2 stages"
    boundaries = [0]
    gpus = []
    for stage in stages:
        ls, le = stage.layer_range
        assert ls < le, f"PP stage range must be non-empty: {stage.layer_range}"
        assert ls == boundaries[-1], (
            f"PP layer ranges must be contiguous: range {stage.layer_range} "
            f"does not start at {boundaries[-1]}"
        )
        boundaries.append(le)
        gpus.append(stage.gpu)
    assert len(gpus) == len(set(gpus)), f"PP GPU ids must be distinct, got {gpus}"
    assert 0 <= rank < len(stages), f"PP rank {rank} out of range"
    stage = stages[rank]
    return PPInfo(
        rank=rank,
        size=len(stages),
        stages=tuple(stages),
        distributed_addr=pp_config.distributed_addr,
        gpu=stage.gpu,
        layer_start=stage.layer_range[0],
        layer_end=stage.layer_range[1],
    )


def validate_pp_info(pp_info: PPInfo, num_layers: int) -> None:
    """完整覆盖校验，在 Engine 初始化时调用（此时 num_layers 已知）。"""
    last = pp_info.stages[-1].layer_range[1]
    assert last == num_layers, f"PP layer ranges must cover [0, {num_layers}), got {last}"
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/core/test_pp_config.py -v`
Expected: PASS (6 passed)

- [ ] **Step 5: 提交**

```bash
git add python/minisgl/distributed/pp.py tests/core/test_pp_config.py
git commit -m "feat(pp): add PPConfig/PPInfo config structures with validation"
```

---

## Task 2: `distributed/pp.py` 通信助手

**Files:**
- Modify: `python/minisgl/distributed/pp.py`
- Test: `tests/distributed/test_pp_comm.py`

**Interfaces:**
- Consumes: Task 1 的 `PPInfo`（本任务只用 `dist.get_rank`，与 PPInfo 无耦合）。
- Produces: `broadcast_msgs(msgs, src=0) -> list`、`broadcast_next_tokens(tokens, src) -> torch.Tensor`、`send_hidden(x, residual, dst)`、`recv_hidden(src, device, dtype) -> (x, residual)`。

> 关键约束：torch 2.9 的 `broadcast_object_list` 要求所有 rank 传入**等长列表**（非 src 会用空长度张量 broadcast，导致错位）。因此统一用「长度为 1 的 payload 列表」包裹，src 放真值、非 src 放 `[None]`。

- [ ] **Step 1: 写失败测试**

```python
# tests/distributed/test_pp_comm.py
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from minisgl.distributed.pp import broadcast_msgs, broadcast_next_tokens, recv_hidden, send_hidden


def _worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{init_file}")
    device = torch.device("cpu")
    if rank == 0:
        send_hidden(
            torch.ones(2, 3, dtype=torch.bfloat16),
            torch.zeros(2, 3, dtype=torch.bfloat16),
            dst=1,
        )
        msgs = broadcast_msgs(["a", "b"])
        toks = broadcast_next_tokens(None, src=1)
    else:
        x, residual = recv_hidden(0, device, torch.bfloat16)
        assert x.tolist() == [[1, 1, 1], [1, 1, 1]], f"x={x.tolist()}"
        assert residual.tolist() == [[0, 0, 0], [0, 0, 0]]
        msgs = broadcast_msgs(None)
        toks = broadcast_next_tokens(torch.tensor([7, 8], dtype=torch.int32), src=1)

    assert msgs == ["a", "b"], f"rank {rank} msgs={msgs}"
    assert toks.tolist() == [7, 8], f"rank {rank} toks={toks.tolist()}"
    dist.destroy_process_group()


def test_pp_comm_roundtrip(tmp_path):
    init_file = str(tmp_path / "pp_comm")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(r, init_file)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/distributed/test_pp_comm.py -v`
Expected: FAIL with `AttributeError: module 'minisgl.distributed.pp' has no attribute 'broadcast_msgs'`

- [ ] **Step 3: 写最小实现**

在 `python/minisgl/distributed/pp.py` 末尾追加：

```python
def broadcast_msgs(msgs: list | None, src: int = 0) -> list:
    """Rank `src` 广播一个消息列表；所有 rank 返回同一个列表。"""
    if dist.get_rank() == src:
        assert msgs is not None, "src rank must provide msgs"
        payload = [msgs]
        dist.broadcast_object_list(payload, src=src)
        return msgs
    payload = [None]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def broadcast_next_tokens(tokens: torch.Tensor | None, src: int) -> torch.Tensor:
    """Rank `src` 广播采样出的 next_tokens（CPU int32 张量）；所有 rank 拿到它。"""
    if dist.get_rank() == src:
        assert tokens is not None, "src rank must provide tokens"
        payload = [tokens]
        dist.broadcast_object_list(payload, src=src)
        return tokens
    payload = [None]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def send_hidden(x: torch.Tensor, residual: torch.Tensor, dst: int) -> None:
    """把 (x, residual) 隐层张量发给 dst。gloo send/recv 走 host 中转 = 简单 PCIe 通信。"""
    x_cpu = x.detach().cpu()
    residual_cpu = residual.detach().cpu()
    shape = torch.tensor([x_cpu.shape[0], x_cpu.shape[1]], dtype=torch.int64)
    dist.send(shape, dst=dst)
    dist.send(x_cpu, dst=dst)
    dist.send(residual_cpu, dst=dst)


def recv_hidden(
    src: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = torch.empty(2, dtype=torch.int64)
    dist.recv(shape, src=src)
    x_cpu = torch.empty(int(shape[0]), int(shape[1]), dtype=dtype)
    residual_cpu = torch.empty_like(x_cpu)
    dist.recv(x_cpu, src=src)
    dist.recv(residual_cpu, src=src)
    return x_cpu.to(device), residual_cpu.to(device)
```

同时在文件头部补 import：

```python
import torch
import torch.distributed as dist
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/distributed/test_pp_comm.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: 提交**

```bash
git add python/minisgl/distributed/pp.py tests/distributed/test_pp_comm.py
git commit -m "feat(pp): add gloo comm helpers (msg/token broadcast, hidden send-recv)"
```

---

## Task 3: KV cache 层偏移（`layer_offset`）

**Files:**
- Modify: `python/minisgl/kvcache/mha_pool.py`
- Modify: `python/minisgl/kvcache/__init__.py`
- Test: `tests/core/test_pp_kv_offset.py`

**Interfaces:**
- Consumes: 现有 `MHAKVCache`（`k_cache/v_cache/store_kv` 用**全局 layer_id**）、现有 `create_kvcache_pool`。
- Produces: `MHAKVCache(..., layer_offset=0)`（内部 `k_cache/index - layer_offset`）、`create_kvcache_pool(..., num_layers=None, layer_offset=0)`。

- [ ] **Step 1: 写失败测试**

```python
# tests/core/test_pp_kv_offset.py
import torch

from minisgl.distributed import set_tp_info
from minisgl.kvcache.mha_pool import MHAKVCache


def test_kv_layer_offset():
    set_tp_info(0, 1)
    pool = MHAKVCache(
        num_kv_heads=2,
        num_layers=2,  # 本地只存 2 层
        head_dim=4,
        num_pages=3,
        page_size=1,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        layer_offset=14,  # 本地层 0/1 对应全局层 14/15
    )
    # 全局 layer_id 14/15 应映射到本地 buffer 的 [0]/[1]
    assert pool.k_cache(14) is pool._k_buffer[0]
    assert pool.v_cache(15) is pool._v_buffer[1]
    # 全局 layer_id 不在本地范围必须抛 IndexError
    import pytest

    with pytest.raises(IndexError):
        pool.k_cache(16)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/core/test_pp_kv_offset.py -v`
Expected: FAIL with `TypeError: __init__() got an unexpected keyword argument 'layer_offset'`

- [ ] **Step 3: 写最小实现**

`python/minisgl/kvcache/mha_pool.py`：

```python
    def __init__(
        self,
        num_kv_heads: int,
        num_layers: int,
        head_dim: int,
        num_pages: int,
        page_size: int,
        dtype: torch.dtype,
        device: torch.device,
        layer_offset: int = 0,
    ) -> None:
        ...
        self._num_layers = num_layers
        self._layer_offset = layer_offset
        ...

    def k_cache(self, index: int) -> torch.Tensor:
        return self._k_buffer[index - self._layer_offset]

    def v_cache(self, index: int) -> torch.Tensor:
        return self._v_buffer[index - self._layer_offset]

    def store_kv(
        self, k: torch.Tensor, v: torch.Tensor, out_loc: torch.Tensor, layer_id: int
    ) -> None:
        from minisgl.kernel import store_cache

        store_cache(
            k_cache=self._k_buffer[layer_id - self._layer_offset].view(self._storage_shape),
            v_cache=self._v_buffer[layer_id - self._layer_offset].view(self._storage_shape),
            indices=out_loc,
            k=k,
            v=v,
        )
```

`python/minisgl/kvcache/__init__.py` 的 `create_kvcache_pool`：

```python
def create_kvcache_pool(
    model_config: ModelConfig,
    num_pages: int,
    page_size: int,
    dtype: torch.dtype,
    device: torch.device,
    num_layers: int | None = None,
    layer_offset: int = 0,
) -> BaseKVCachePool:
    from .mha_pool import MHAKVCache

    return MHAKVCache(
        num_kv_heads=model_config.num_kv_heads,
        num_pages=num_pages,
        page_size=page_size,
        num_layers=num_layers if num_layers is not None else model_config.num_layers,
        head_dim=model_config.head_dim,
        device=device,
        dtype=dtype,
        layer_offset=layer_offset,
    )
```

> 不改 `kvcache/base.py` 抽象接口：`BaseKVCachePool` 的 `k_cache/v_cache/store_kv` 签名不变。

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/core/test_pp_kv_offset.py -v`
Expected: PASS (1 passed)

- [ ] **Step 5: 回归——确认非 PP 路径不受影响**

Run: `python -m pytest tests/kernel/test_store.py tests/kernel/test_tensor.py -v`
Expected: PASS（不改默认行为：`layer_offset` 默认 0，`num_layers` 默认全层）

- [ ] **Step 6: 提交**

```bash
git add python/minisgl/kvcache/mha_pool.py python/minisgl/kvcache/__init__.py tests/core/test_pp_kv_offset.py
git commit -m "feat(pp): add layer_offset mapping to MHAKVCache for stage-local KV pools"
```

---

## Task 4: `load_weight` 加 `filter_fn` + 权重过滤与合并

**Files:**
- Modify: `python/minisgl/models/weight.py`
- Create: `python/minisgl/models/pp.py`（仅 `make_pp_key_filter` / `merge_pp_state_dict`；wrapper 在 Task 5）
- Test: `tests/kernel/test_pp_weight.py`

**Interfaces:**
- Consumes: 现有 `load_weight(model_path, device)` 流式迭代器、`BaseOP.state_dict()`（meta 形状）。
- Produces: `load_weight(model_path, device, *, filter_fn=None)`（在 `f.get_tensor` 之前过滤，非本地权重不落地显存）、`make_pp_key_filter(pp_info, tie_word_embeddings) -> Callable[[str], bool]`、`merge_pp_state_dict(full_state, local_weights, dtype) -> dict`。

> 关键：`BaseOP.load_state_dict` 是自定义的（无条件 `pop` 键、剩余键报错），所以 PP 加载 dict 必须包含**全部**模型键——本地键给真实张量，非本地键保留 meta 张量（零显存）。`ParallelLMHead` tied 时其 `state_dict()` 不产出 `lm_head.weight`（用 `model.embed_tokens.weight` 当 lm_head），故末级 tied 模型必须加载 `model.embed_tokens.weight`。

- [ ] **Step 1: 写失败测试**

```python
# tests/kernel/test_pp_weight.py
import json

import safetensors.torch
import torch

from minisgl.distributed import set_tp_info
from minisgl.models.pp import make_pp_key_filter, merge_pp_state_dict
from minisgl.models.weight import load_weight
from minisgl.distributed.pp import PPConfig, PPStage, build_pp_info


def _write_fake_model(tmp_path):
    """2 层非 tied 小模型：embed + layers0/1 + norm + lm_head。"""
    state = {
        "model.embed_tokens.weight": torch.randn(128, 64),
        "model.layers.0.self_attn.q_proj.weight": torch.randn(192, 64),
        "model.layers.0.self_attn.k_proj.weight": torch.randn(64, 64),
        "model.layers.0.self_attn.v_proj.weight": torch.randn(64, 64),
        "model.layers.0.self_attn.o_proj.weight": torch.randn(64, 64),
        "model.layers.0.mlp.gate_proj.weight": torch.randn(128, 64),
        "model.layers.0.mlp.up_proj.weight": torch.randn(128, 64),
        "model.layers.0.mlp.down_proj.weight": torch.randn(64, 128),
        "model.layers.1.self_attn.q_proj.weight": torch.randn(192, 64),
        "model.layers.1.self_attn.k_proj.weight": torch.randn(64, 64),
        "model.layers.1.self_attn.v_proj.weight": torch.randn(64, 64),
        "model.layers.1.self_attn.o_proj.weight": torch.randn(64, 64),
        "model.layers.1.mlp.gate_proj.weight": torch.randn(128, 64),
        "model.layers.1.mlp.up_proj.weight": torch.randn(128, 64),
        "model.layers.1.mlp.down_proj.weight": torch.randn(64, 128),
        "model.norm.weight": torch.randn(64),
        "lm_head.weight": torch.randn(128, 64),
    }
    safetensors.torch.save_file(state, str(tmp_path / "model.safetensors"))
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "hidden_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "intermediate_size": 128,
        "vocab_size": 128,
        "rms_norm_eps": 1e-5,
        "max_position_embeddings": 128,
        "rope_theta": 10000.0,
        "tie_word_embeddings": False,
        "hidden_act": "silu",
    }
    with open(tmp_path / "config.json", "w") as f:
        json.dump(cfg, f)


def _pp_info(rank, tie=False):
    pp = PPConfig(
        stages=[PPStage(gpu=0, layer_range=(0, 1)), PPStage(gpu=1, layer_range=(1, 2))],
        distributed_addr="tcp://127.0.0.1:2345",
    )
    return build_pp_info(pp, rank)


def test_filter_matches_local_layers_only():
    set_tp_info(0, 1)
    f = make_pp_key_filter(_pp_info(1), tie_word_embeddings=False)  # 末级：只 layer1 + norm + lm_head
    assert f("model.layers.1.self_attn.q_proj.weight")
    assert f("model.norm.weight")
    assert f("lm_head.weight")
    assert not f("model.layers.0.self_attn.q_proj.weight")
    assert not f("model.embed_tokens.weight")
    # 首级：embed + layer0，无 norm/lm_head
    f0 = make_pp_key_filter(_pp_info(0), tie_word_embeddings=False)
    assert f0("model.embed_tokens.weight")
    assert f0("model.layers.0.self_attn.q_proj.weight")
    assert not f0("model.norm.weight")
    assert not f0("lm_head.weight")


def test_filter_tied_last_stage_loads_embed():
    f = make_pp_key_filter(_pp_info(1), tie_word_embeddings=True)  # 末级 tied
    assert f("model.embed_tokens.weight")  # lm_head 用 tied embed 权重
    assert not f("lm_head.weight")  # tied 时 checkpoint 无 lm_head.weight


def test_load_weight_with_filter(tmp_path):
    set_tp_info(0, 1)
    _write_fake_model(tmp_path)
    pp_info = _pp_info(1)
    filt = make_pp_key_filter(pp_info, tie_word_embeddings=False)
    keys = {k for k, _ in load_weight(str(tmp_path), torch.device("cpu"), filter_fn=filt)}
    expected = {
        "model.layers.1.self_attn.qkv_proj.weight",
        "model.layers.1.self_attn.o_proj.weight",
        "model.layers.1.mlp.gate_up_proj.weight",
        "model.layers.1.mlp.down_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
    }
    assert keys == expected, f"got {keys}"


def test_merge_pp_state_dict():
    # full_state 是 meta 张量（正确形状），local 是真实张量；非 local 键保持 meta
    full = {
        "model.embed_tokens.weight": torch.empty(128, 64, device="meta"),
        "model.norm.weight": torch.empty(64, device="meta"),
        "lm_head.weight": torch.empty(128, 64, device="meta"),
    }
    local = {"model.norm.weight": torch.randn(64, dtype=torch.float32)}
    merged = merge_pp_state_dict(full, local, torch.bfloat16)
    assert merged["model.norm.weight"].device.type == "cpu"
    assert merged["model.norm.weight"].dtype == torch.bfloat16
    assert merged["model.embed_tokens.weight"].device.type == "meta"  # 零显存
    assert set(merged.keys()) == set(full.keys())
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/kernel/test_pp_weight.py -v`
Expected: FAIL with `ModuleNotFoundError: minisgl.models.pp`（以及 `load_weight` 尚未支持 `filter_fn`）

- [ ] **Step 3: 写最小实现**

`python/minisgl/models/weight.py` 修改 `load_weight` 签名与主循环（其余不动）：

```python
def load_weight(
    model_path: str,
    device: torch.device,
    *,
    filter_fn=None,
) -> Iterator[Tuple[str, torch.Tensor]]:
    """Streaming weight loader. Yields (name, tensor) pairs already sharded, merged,
    and on device. filter_fn(name) skips non-local keys before they touch device memory."""
    ...
    for file in tqdm(files, desc="Loading weights", disable=not tp_info.is_primary()):
        with safetensors.safe_open(file, framework="pt", device=str(device)) as f:
            for ckpt_name in f.keys():
                if ckpt_name.startswith(("vision_tower.", "multi_modal_projector.")):
                    continue
                name = ckpt_name.removeprefix("language_model.")
                if filter_fn is not None and not filter_fn(name):
                    continue
                raw = f.get_tensor(ckpt_name)
                tensor = _shard_tensor(name, raw, tp_info.rank, tp_info.size, config.num_kv_heads)
                del raw
                ...
```

> 注意把 `f.get_tensor` 的 key 保留为 `ckpt_name`（原 checkpoint key），`_shard_tensor`/merge 用去掉 `language_model.` 前缀后的 `name`——与现有逻辑等价。

`python/minisgl/models/pp.py`（wrapper 在 Task 5 追加）：

```python
from __future__ import annotations

import re
from typing import Callable, Dict

import torch

from minisgl.distributed.pp import PPInfo

_LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.")


def make_pp_key_filter(pp_info: PPInfo, tie_word_embeddings: bool) -> Callable[[str], bool]:
    """判定一个权重 key（load_weight 的运行时 key 形式）是否属于本 stage。"""
    ls, le = pp_info.layer_start, pp_info.layer_end

    def _is_local_layer(key: str) -> bool:
        m = _LAYER_KEY_RE.match(key)
        return m is not None and ls <= int(m.group(1)) < le

    def _is_role_key(key: str) -> bool:
        if key == "model.embed_tokens.weight":
            return pp_info.is_first or (pp_info.is_last and tie_word_embeddings)
        if key == "model.norm.weight":
            return pp_info.is_last
        if key == "lm_head.weight":
            return pp_info.is_last and not tie_word_embeddings
        return False

    return lambda key: _is_local_layer(key) or _is_role_key(key)


def merge_pp_state_dict(
    full_state: Dict[str, torch.Tensor],
    local_weights: Dict[str, torch.Tensor],
    dtype: torch.dtype,
) -> Dict[str, torch.Tensor]:
    """把 stage 本地真实权重合并进完整 meta state_dict。
    本地键换真实张量；其余键保持 meta（零显存）。返回的 dict 含全部模型键。"""
    result = dict(full_state)
    for key, tensor in local_weights.items():
        assert key in result, f"PP local key not in model state_dict: {key}"
        assert result[key].shape == tensor.shape, f"PP shape mismatch for {key}: {result[key].shape} vs {tensor.shape}"
        result[key] = tensor.to(dtype)
    return result
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/kernel/test_pp_weight.py -v`
Expected: PASS (5 passed)

- [ ] **Step 5: 提交**

```bash
git add python/minisgl/models/weight.py python/minisgl/models/pp.py tests/kernel/test_pp_weight.py
git commit -m "feat(pp): filter non-local weights in load_weight + key filter and state-dict merge"
```

---

## Task 5: `models/pp.py` PPModelWrapper（stage 感知 forward）

**Files:**
- Modify: `python/minisgl/models/pp.py`（追加 `PPModelWrapper`）
- Test: `tests/models/test_pp_wrapper.py`

**Interfaces:**
- Consumes: Task 1 `PPInfo`、Task 2 `send_hidden/recv_hidden`、Task 4 `models/pp.py` 既有函数、现有模型公共结构（`base.model.embed_tokens/layers/norm`、`base.lm_head`）。
- Produces: `PPModelWrapper(base_model, pp_info, device, dtype)`，`forward() -> torch.Tensor | None`（首级 embed+本地层→send；末级 recv+本地层→norm→lm_head→logits；中间 recv+本地层→send）。`state_dict/load_state_dict` 透传给 `base_model`（去掉 wrapper 前缀）。

- [ ] **Step 1: 写失败测试**

```python
# tests/models/test_pp_wrapper.py
import torch

from minisgl.distributed.pp import PPConfig, PPStage, build_pp_info
from minisgl.layers import BaseOP, OPList
from minisgl.models.base import BaseLLMModel
from minisgl.models.pp import PPModelWrapper


class _DummyOP(BaseOP):
    def __init__(self):
        self.weight = torch.empty(2)

    def forward(self, x=None, residual=None):
        return x, residual


class _DummyBody(BaseOP):
    def __init__(self):
        self.embed_tokens = _DummyOP()
        self.layers = OPList([_DummyOP() for _ in range(4)])
        self.norm = _DummyOP()

    def forward(self):
        return None


class _DummyModel(BaseLLMModel):
    def __init__(self):
        self.model = _DummyBody()
        self.lm_head = _DummyOP()

    def forward(self):
        return None


def _wrap(rank):
    pp = PPConfig(
        stages=[PPStage(gpu=0, layer_range=(0, 1)), PPStage(gpu=1, layer_range=(1, 3)),
                PPStage(gpu=2, layer_range=(3, 4))],
    )
    return PPModelWrapper(_DummyModel(), build_pp_info(pp, rank), torch.device("cpu"), torch.bfloat16)


def test_local_layers_slice():
    w = _wrap(1)  # 中间 stage：layer [1, 3)
    assert len(w._local_layers) == 2
    assert w.pp_info.is_first is False and w.pp_info.is_last is False


def test_state_dict_delegation_no_prefix():
    w = _wrap(0)
    base_keys = set(w.base_model.state_dict().keys())
    wrap_keys = set(w.state_dict().keys())
    assert base_keys == wrap_keys
    assert "model.layers.2.weight" in base_keys
    # 必须没有 wrapper 引入的 "base_model." 前缀
    assert not any(k.startswith("base_model.") for k in wrap_keys)


def test_load_state_dict_delegation():
    w = _wrap(1)
    sd = w.base_model.state_dict()
    w.load_state_dict(sd)  # 不抛错即通过（BaseOP.load_state_dict 对剩余键报错）
    assert all(k.startswith("model.") or k == "lm_head.weight" for k in sd)
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/models/test_pp_wrapper.py -v`
Expected: FAIL with `ImportError: cannot import name 'PPModelWrapper' from 'minisgl.models.pp'`

- [ ] **Step 3: 写最小实现**

在 `python/minisgl/models/pp.py` 末尾追加：

```python
from minisgl.models.base import BaseLLMModel


class PPModelWrapper(BaseLLMModel):
    """stage 感知包装：只跑本地层切片；首级 embed、末级 norm+lm_head。
    权重直接加载到 base_model（本 wrapper 不透传 load/state_dict 前缀）。"""

    def __init__(self, base_model: BaseLLMModel, pp_info: PPInfo, device: torch.device, dtype: torch.dtype):
        self.base_model = base_model
        self.pp_info = pp_info
        self.device = device
        self.dtype = dtype
        self._local_layers = base_model.model.layers.op_list[
            pp_info.layer_start : pp_info.layer_end
        ]

    def state_dict(self, *, prefix: str = "", result: Dict[str, torch.Tensor] | None = None):
        result = result if result is not None else {}
        self.base_model.state_dict(prefix=prefix, result=result)
        return result

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False):
        self.base_model.load_state_dict(state_dict, prefix=prefix, _internal=_internal)

    def forward(self) -> torch.Tensor | None:
        from minisgl.core import get_global_ctx
        from minisgl.distributed.pp import recv_hidden, send_hidden

        pp, base = self.pp_info, self.base_model
        if pp.is_first:
            x = base.model.embed_tokens.forward(get_global_ctx().batch.input_ids)
            residual: torch.Tensor | None = None
            for layer in self._local_layers:
                x, residual = layer.forward(x, residual)
            send_hidden(x, residual, dst=pp.next_rank)
            return None

        x, residual = recv_hidden(src=pp.prev_rank, device=self.device, dtype=self.dtype)
        for layer in self._local_layers:
            x, residual = layer.forward(x, residual)
        if pp.is_last:
            x = base.model.norm.forward(x, residual)[0]
            return base.lm_head.forward(x)
        send_hidden(x, residual, dst=pp.next_rank)
        return None
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/models/test_pp_wrapper.py -v`
Expected: PASS (3 passed)

- [ ] **Step 5: 提交**

```bash
git add python/minisgl/models/pp.py tests/models/test_pp_wrapper.py
git commit -m "feat(pp): add stage-aware PPModelWrapper for local layer forward"
```

---

## Task 6: `EngineConfig.pp_info` + Engine 初始化改造

**Files:**
- Modify: `python/minisgl/engine/config.py`
- Modify: `python/minisgl/engine/engine.py`
- Test: `tests/core/test_pp_config_flow.py`

**Interfaces:**
- Consumes: Task 1-5 全部产物。
- Produces: `EngineConfig.pp_info: PPInfo | None = None`、`EngineConfig.distributed_addr`（PP 时返回 `pp_info.distributed_addr`）；`Engine` 增加 `self.pp_info`；PP 分支的 `_init_communication`（gloo WORLD，rank=stage_id）、`_load_weight_state_dict`（filter+merge）、`_determine_num_pages`（本地层数 + MIN allreduce）、`_sync_get_memory`（跳过不平衡报错）、`_adjust_config`（强制关 CUDA graphs + 校验覆盖）、KV pool（本地层 + layer_offset）、`self.model = PPModelWrapper(...)`。

- [ ] **Step 1: 写失败测试**

```python
# tests/core/test_pp_config_flow.py
import torch

from minisgl.core import RequestAllFinished  # 先验证 Task 8 会把异常移到这里（本测试暂时注释）
from minisgl.distributed import DistributedInfo
from minisgl.distributed.pp import PPConfig, PPStage, build_pp_info
from minisgl.engine import EngineConfig
from minisgl.scheduler import SchedulerConfig


def test_engine_config_pp_addr():
    pp = PPConfig(
        stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=1, layer_range=(14, 28))],
        distributed_addr="tcp://127.0.0.1:2345",
    )
    cfg = SchedulerConfig(
        model_path="fake/model",
        tp_info=DistributedInfo(0, 1),
        dtype=torch.bfloat16,
        offline_mode=True,
        pp_info=build_pp_info(pp, 0),
    )
    assert cfg.pp_info is not None
    assert cfg.pp_info.gpu == 0
    assert cfg.distributed_addr == "tcp://127.0.0.1:2345"  # PP 用 pp_info 地址


def test_engine_config_default_addr():
    cfg = SchedulerConfig(model_path="fake/model", tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16)
    assert cfg.pp_info is None
    assert cfg.distributed_addr == "tcp://127.0.0.1:2333"  # 非 PP 保持原默认
```

> 先删掉 `from minisgl.core import RequestAllFinished` 这行（Task 8 才加），本测试先只测 config flow。

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/core/test_pp_config_flow.py -v`
Expected: FAIL with `TypeError: SchedulerConfig.__init__() got an unexpected keyword argument 'pp_info'`（和 `distributed_addr` 恒为 2333）

- [ ] **Step 3: 写最小实现**

`python/minisgl/engine/config.py`：

```python
if TYPE_CHECKING:
    from minisgl.distributed.pp import PPInfo
    from minisgl.models import ModelConfig

@dataclass(frozen=True)
class EngineConfig:
    ...
    num_page_override: int | None = None
    pp_info: "PPInfo | None" = None  # 新增：PP 模式时非 None

    @property
    def distributed_addr(self) -> str:
        if self.pp_info is not None:
            return self.pp_info.distributed_addr
        return "tcp://127.0.0.1:2333"
```

`python/minisgl/engine/engine.py`：

顶部 import 追加：

```python
from minisgl.distributed.pp import broadcast_next_tokens, validate_pp_info
from minisgl.models.pp import PPModelWrapper, make_pp_key_filter, merge_pp_state_dict
```

`__init__` 中：

```python
        self.pp_info = config.pp_info
        gpu_id = config.pp_info.gpu if config.pp_info is not None else config.tp_info.rank
        self.device = torch.device(f"cuda:{gpu_id}")
```

模型初始化块（替换原 `self.model = create_model(...)` + `load_state_dict` 两行）：

```python
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        self.base_model = self.model
        if config.pp_info is not None:
            self.model = PPModelWrapper(
                self.model, config.pp_info, device=self.device, dtype=self.dtype
            )
        self.base_model.load_state_dict(self._load_weight_state_dict(config))
```

KV cache 创建块（替换原 `create_kvcache_pool` 调用）：

```python
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=config.model_config,
            num_pages=self.num_pages + 1,  # +1 for dummy page
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
            **(
                {"num_layers": config.pp_info.num_local_layers, "layer_offset": config.pp_info.layer_start}
                if config.pp_info is not None
                else {}
            ),
        )
```

`_init_communication` 顶部加 PP 分支：

```python
    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.pp_info is not None:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.pp_info.rank,
                world_size=config.pp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            return tp_cpu_group
        ...原逻辑不变...
```

`_load_weight_state_dict` 加 PP 分支：

```python
    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
        if config.pp_info is not None:
            filter_fn = make_pp_key_filter(config.pp_info, config.model_config.tie_word_embeddings)
            if config.use_dummy_weight:
                local_weights = {
                    k: torch.randn_like(v, device=self.device)
                    for k, v in self.base_model.state_dict().items()
                    if filter_fn(k)
                }
            else:
                local_weights = dict(
                    load_weight(config.model_path, self.device, filter_fn=filter_fn)
                )
            return merge_pp_state_dict(self.base_model.state_dict(), local_weights, self.dtype)
        if config.use_dummy_weight:
            return {
                k: torch.randn_like(v, device=self.device)
                for k, v in self.model.state_dict().items()
            }
        else:
            return {k: v.to(self.dtype) for k, v in load_weight(config.model_path, self.device)}
```

`_determine_num_pages` 改本地层数 + MIN：

```python
        num_layers = (
            config.pp_info.num_local_layers
            if config.pp_info is not None
            else config.model_config.num_layers
        )
        cache_per_page = (
            2
            * config.model_config.head_dim
            * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
            * config.page_size
            * self.dtype.itemsize
            * num_layers
        )
        num_pages = config.num_page_override
        if num_pages is None:
            model_memory = old_free_memory - new_free_memory
            available_memory = int(config.memory_ratio * old_free_memory) - model_memory
            num_pages = available_memory // cache_per_page
        if config.pp_info is not None:
            pages_tensor = torch.tensor([num_pages], dtype=torch.int64, device="cpu")
            torch.distributed.all_reduce(
                pages_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
            )
            num_pages = int(pages_tensor.item())
```

`_sync_get_memory` 跳过不平衡报错：

```python
        if self.pp_info is None:
            if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
                logger.error(
                    f"Memory across TP ranks are imbalanced:"
                    f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
                )
                raise RuntimeError("Memory across TP ranks are imbalanced")
```

`_adjust_config` 加 PP 分支（放在 triton 分支之后）：

```python
    if config.pp_info is not None:
        override("cuda_graph_max_bs", 0)  # graph capture 不能横跨通信
        validate_pp_info(config.pp_info, config.model_config.num_layers)
```

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/core/test_pp_config_flow.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: 回归——非 PP 路径编译与单测不破**

Run: `python -c "import minisgl.engine, minisgl.llm, minisgl.scheduler"` 和 `python -m pytest tests/core tests/kernel/test_pp_weight.py -v`
Expected: 无 ImportError，单测 PASS

> Engine 的 GPU 初始化路径（`_init_communication`/`_determine_num_pages` 等）本 task 不在单测覆盖，交由 Task 9 e2e 全流程验证。

- [ ] **Step 6: 提交**

```bash
git add python/minisgl/engine/config.py python/minisgl/engine/engine.py tests/core/test_pp_config_flow.py
git commit -m "feat(pp): engine stage-aware init (gloo WORLD, local KV, weight filter, num_pages MIN)"
```

---

## Task 7: `Engine.forward_batch` PP 分支（采样 + next_tokens 广播）

**Files:**
- Modify: `python/minisgl/engine/engine.py`

**Interfaces:**
- Consumes: Task 6 的 `self.pp_info`、Task 2 的 `broadcast_next_tokens`、Task 5 的 wrapper（`self.model.forward()`）。
- Produces: `Engine.forward_batch` 在 PP 下按 stage 分支——末级正常 `sampler.sample` 后广播 `next_tokens_cpu`；非末级收广播、构造 `ForwardOutput`。

> 无独立单测（依赖 GPU + gloo），由 Task 9 e2e 验证；本 task 的「测试」是编译 + 逻辑走查。

- [ ] **Step 1: 改 `forward_batch`**

替换 `python/minisgl/engine/engine.py` 的 `forward_batch` 方法体（第 191-206 行区域）：

```python
    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        assert torch.cuda.current_stream() == self.stream
        with self.ctx.forward_batch(batch):
            if self.pp_info is not None:
                logits = self.model.forward()  # wrapper：首级/中间 send，末级返回 logits
            elif self.graph_runner.can_use_cuda_graph(batch):
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()

        for req in batch.reqs:
            req.complete_one()

        if self.pp_info is not None and not self.pp_info.is_last:
            # 非末级：参与 next_tokens 广播（阻塞收），拿到本批采样 token
            next_tokens_cpu = broadcast_next_tokens(None, src=self.pp_info.size - 1)
            next_tokens_gpu = next_tokens_cpu.to(self.device, non_blocking=True)
            copy_done_event = torch.cuda.Event()
            copy_done_event.record(self.stream)
        else:
            next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
            next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
            copy_done_event = torch.cuda.Event()
            copy_done_event.record(self.stream)
            if self.pp_info is not None:  # 末级：广播给所有 stage
                copy_done_event.synchronize()  # 异步 H2D 完成后再 pickle
                broadcast_next_tokens(next_tokens_cpu, src=self.pp_info.size - 1)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)
```

- [ ] **Step 2: 编译检查**

Run: `python -c "import minisgl.engine; print('ok')"`
Expected: 打印 `ok`

- [ ] **Step 3: 提交**

```bash
git add python/minisgl/engine/engine.py
git commit -m "feat(pp): stage-aware forward_batch with next_tokens broadcast"
```

---

## Task 8: Scheduler + LLM 接线（spawn/join、消息广播、RequestAllFinished 移位）

**Files:**
- Modify: `python/minisgl/core.py`（`RequestAllFinished` 移到这里，避免 llm↔scheduler 循环 import）
- Modify: `python/minisgl/scheduler/scheduler.py`
- Create: `python/minisgl/scheduler/pp.py`
- Modify: `python/minisgl/llm/llm.py`
- Test: `tests/core/test_pp_scheduler.py`

**Interfaces:**
- Consumes: Task 2 `broadcast_msgs`、Task 6 `Engine.pp_info`、Task 1 `build_pp_info`。
- Produces: `Scheduler.pp_rank0_receive_msg/pp_rankN_receive_msg/pp_rankN_send_result`、`run_forever` 在 PP 下强制 `normal_loop`、`scheduler/pp.py::pp_stage_main(config)`（子进程入口）、`LLM(model_path, pp_config=...)` spawn/join、`LLM.generate` PP 单次调用。

- [ ] **Step 1: 写失败测试**

```python
# tests/core/test_pp_scheduler.py
from minisgl.core import RequestAllFinished


def test_request_all_finished_moved_to_core():
    assert issubclass(RequestAllFinished, Exception)
    # llm.py 不再定义自己的 RequestAllFinished（由 e2e 保证行为）
    import minisgl.llm

    assert not hasattr(minisgl.llm, "RequestAllFinished")


def test_scheduler_imports_pp_comm():
    import minisgl.scheduler as sched

    assert hasattr(sched.Scheduler, "pp_rankN_send_result")
```

- [ ] **Step 2: 跑测试确认失败**

Run: `python -m pytest tests/core/test_pp_scheduler.py -v`
Expected: FAIL（`minisgl.core` 无 `RequestAllFinished`；`Scheduler` 无 `pp_rankN_send_result`）

- [ ] **Step 3: 写最小实现**

`python/minisgl/core.py`（在 `SamplingParams` 定义之前加）：

```python
class RequestAllFinished(Exception):
    pass
```

`python/minisgl/scheduler/scheduler.py`：

- import 改为 `from minisgl.core import Batch, Req, RequestAllFinished`，追加 `from minisgl.distributed.pp import broadcast_msgs`。
- `__init__` 末尾（`super().__init__(config, self.engine.tp_cpu_group)` 之后）加：

```python
        if self.engine.pp_info is not None:
            if self.engine.pp_info.is_first:
                self.receive_msg = self.pp_rank0_receive_msg
            else:
                self.receive_msg = self.pp_rankN_receive_msg
                self.send_result = self.pp_rankN_send_result  # 非首级不累积结果
```

- 新增方法：

```python
    def pp_rank0_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:
        try:
            msgs = self.offline_receive_msg(blocking=blocking)
        except RequestAllFinished:
            broadcast_msgs([ExitMsg()])  # 通知所有子 stage 退出，再继续抛异常
            raise
        broadcast_msgs(msgs)  # 每轮都广播（空列表也广播）＝消息同步 + 全流水线屏障
        return msgs

    def pp_rankN_receive_msg(self, blocking: bool = False) -> List[BaseBackendMsg]:
        return broadcast_msgs(None)

    def pp_rankN_send_result(self, reply: List[DetokenizeMsg]) -> None:
        pass  # 只有 rank0（LLM）累积 detokenize 结果
```

- `run_forever` 条件改为：

```python
        if ENV.DISABLE_OVERLAP_SCHEDULING or self.engine.pp_info is not None:
```

`python/minisgl/scheduler/pp.py`：

```python
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from minisgl.scheduler.config import SchedulerConfig


def pp_stage_main(config: "SchedulerConfig") -> None:
    from minisgl.scheduler import Scheduler

    sched = Scheduler(config)
    try:
        sched.run_forever()
    except KeyboardInterrupt:  # ExitMsg → _process_one_msg → KeyboardInterrupt
        pass
```

`python/minisgl/llm/llm.py`：

- import 改：`from minisgl.core import SamplingParams, RequestAllFinished`；追加 `from minisgl.utils import init_logger`、`from minisgl.distributed.pp import build_pp_info`。加 `logger = init_logger(__name__)`。
- **删除** 本文件的 `class RequestAllFinished` 定义。
- `__init__` 改为：

```python
    def __init__(self, model_path: str, dtype: torch.dtype = torch.bfloat16, pp_config=None, **kwargs):
        pp_info = build_pp_info(pp_config, 0) if pp_config is not None else None
        config = SchedulerConfig(
            model_path=model_path,
            tp_info=DistributedInfo(0, 1),
            dtype=dtype,
            offline_mode=True,
            pp_info=pp_info,
            **kwargs,
        )
        self.pp_children = _spawn_pp_stages(config, pp_config) if pp_config is not None else []
        super().__init__(config)
        self.pending_requests: List[Tuple[List[int] | str, SamplingParams]] = []
        self.status_map: Dict[int, RequestStatus] = {}
        self.counter = 0
```

- `generate` 的 try/except 改（`except RequestAllFinished: pass`），并在返回值前 join：

```python
        try:
            self.run_forever()
        except RequestAllFinished:
            pass
        if self.pp_children:
            for proc in self.pp_children:
                proc.join()
                if proc.exitcode != 0:
                    logger.error(f"PP stage process exited with code {proc.exitcode}")
        results: List[Dict[str, str | List[int]]] = []
        ...
```

- 模块级加 `_spawn_pp_stages`：

```python
def _spawn_pp_stages(config: SchedulerConfig, pp_config):
    import dataclasses
    import multiprocessing

    from minisgl.distributed.pp import build_pp_info
    from minisgl.scheduler.pp import pp_stage_main

    ctx = multiprocessing.get_context("spawn")
    procs = []
    for rank in range(1, len(pp_config.stages)):
        child_config = dataclasses.replace(config, pp_info=build_pp_info(pp_config, rank))
        proc = ctx.Process(target=pp_stage_main, args=(child_config,), daemon=False)
        proc.start()
        procs.append(proc)
    return procs
```

> 子进程必须在 rank0 的 `init_process_group`（gloo rendezvous server）之前 spawn，否则子进程连接不到 store。

- [ ] **Step 4: 跑测试确认通过**

Run: `python -m pytest tests/core/test_pp_scheduler.py -v`
Expected: PASS (2 passed)

- [ ] **Step 5: 编译检查 + 非 PP 回归**

Run: `python -c "import minisgl.llm, minisgl.scheduler.pp; print('ok')"` 和 `python -m pytest tests/core/test_scheduler.py -v`
Expected: 打印 `ok`；`test_scheduler.py` PASS（非 PP 离线调度路径不破）

- [ ] **Step 6: 提交**

```bash
git add python/minisgl/core.py python/minisgl/scheduler/scheduler.py python/minisgl/scheduler/pp.py python/minisgl/llm/llm.py tests/core/test_pp_scheduler.py
git commit -m "feat(pp): replicated scheduler overrides + process spawn/join + RequestAllFinished to core"
```

---

## Task 9: e2e 正确性 + 确定性测试

**Files:**
- Create: `test_pp_inference.py`（仓库根，**不进 `tests/`**）

**Interfaces:**
- Consumes: Task 1-8 全部。
- Produces: 可运行脚本 `python test_pp_inference.py`——依次跑「单卡参考 → PP 第 1 遍 → PP 第 2 遍」，校验前 5 token 一致 + 两遍一致 + 输出非乱码。

- [ ] **Step 1: 写测试脚本**

```python
# test_pp_inference.py
"""PP e2e：参考(单卡) vs PP(2 级) 前5token一致 + PP 两遍完全一致。

用法：python test_pp_inference.py
需要 gpu0 + gpu1 同时可见（PP 每进程一卡，不能只 CUDA_VISIBLE_DEVICES=1）。
子模式（--mode reference/pp）由驱动 subprocess 调用，隔离全局状态。
"""
import json
import os
import subprocess
import sys
import tempfile

import torch

from minisgl.core import SamplingParams
from minisgl.distributed.pp import PPConfig, PPStage
from minisgl.llm import LLM

MODEL = "Qwen/Qwen3-0.6B"  # 28 层，切 [0,14) + [14,28)
PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
    "The quick brown fox jumps over the",
]
MAX_TOKENS = 8
SP = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=MAX_TOKENS)

PP_CFG = PPConfig(
    stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=1, layer_range=(14, 28))],
    distributed_addr="tcp://127.0.0.1:2345",
)


def _run_one(mode: str, out_path: str) -> None:
    env = dict(os.environ)
    env["MINISGL_DISABLE_OVERLAP_SCHEDULING"] = "1"  # 参考也用 normal_loop，与 PP 对齐
    subprocess.run(
        [sys.executable, __file__, "--mode", mode, "--out", out_path],
        check=True,
        env=env,
    )


def run_mode(mode: str, out_path: str) -> None:
    if mode == "reference":
        llm = LLM(MODEL, dtype=torch.bfloat16)
    elif mode == "pp":
        llm = LLM(MODEL, dtype=torch.bfloat16, pp_config=PP_CFG)
    else:
        raise ValueError(mode)
    out = llm.generate(PROMPTS, SP)
    result = [r["token_ids"] for r in out]
    with open(out_path, "w") as f:
        json.dump(result, f)


def main_driver() -> int:
    with tempfile.TemporaryDirectory() as d:
        ref_path = os.path.join(d, "ref.json")
        pp1_path = os.path.join(d, "pp1.json")
        pp2_path = os.path.join(d, "pp2.json")
        _run_one("reference", ref_path)
        _run_one("pp", pp1_path)
        _run_one("pp", pp2_path)
        with open(ref_path) as f:
            ref = json.load(f)
        with open(pp1_path) as f:
            pp1 = json.load(f)
        with open(pp2_path) as f:
            pp2 = json.load(f)

        assert len(ref) == len(pp1) == len(PROMPTS), (len(ref), len(pp1))
        for i in range(len(PROMPTS)):
            assert ref[i][:5] == pp1[i][:5], (
                f"PP mismatch on prompt {i}:\n  ref={ref[i][:5]}\n  pp ={pp1[i][:5]}"
            )
            assert len(pp1[i]) == MAX_TOKENS, f"output truncated/garbled on prompt {i}"
            assert pp1[i] == pp2[i], f"PP determinism violated on prompt {i}"
        print("PP correctness PASS: first 5 tokens match reference, outputs non-truncated")
        print("PP determinism PASS: two PP runs are identical")
    return 0


if __name__ == "__main__":
    if "--mode" in sys.argv:
        mode = sys.argv[sys.argv.index("--mode") + 1]
        out = sys.argv[sys.argv.index("--out") + 1]
        run_mode(mode, out)
    else:
        sys.exit(main_driver())
```

- [ ] **Step 2: 跑 e2e**

Run: `python test_pp_inference.py`
Expected: 打印两行 PASS；进程退出码 0。

调试要点（如失败）：
- 参考 vs PP 不一致 → 先单独跑 `python test_pp_inference.py --mode pp --out /tmp/pp.json` 看是否乱码；再在 `run_mode("pp",...)` 后打印 `llm.engine.model._local_layers` 数量确认切片。
- 卡死 → 用 `ps aux | grep pp_stage_main` 检查子进程是否在 `init_process_group` 或某 broadcast 阻塞；检查各 stage 日志是否有 `Memory across TP ranks`（PP 已跳过该报错）。
- `spawn` 相关 → 确认入口受 `if __name__ == "__main__":` 保护（本脚本已满足）。

- [ ] **Step 3: 提交**

```bash
git add test_pp_inference.py
git commit -m "test(pp): e2e correctness vs single-GPU reference + determinism"
```

---

## Task 10: 收尾——清理与回归

**Files:**
- Modify: 无（若 e2e 暴露问题则回修）

- [ ] **Step 1: 全套单测回归（CPU-only，不下载模型）**

Run: `python -m pytest tests/ -v`
Expected: 全部 PASS；`tests/` 内无 GPU/下载依赖。

- [ ] **Step 2: 非 PP 回归（GPU0 单卡，Triton 后端）**

Run: `python test_pp_inference.py --mode reference --out /tmp/ref.json`（等价于跑一遍单卡推理）
Expected: 正常生成 `/tmp/ref.json`，无异常。

- [ ] **Step 3: 走查 git diff 范围**

Run: `git log --oneline -12 && git status`
Expected: 提交集中在 `distributed/pp.py`、`models/pp.py`、`scheduler/pp.py`、`engine/config.py`、`engine/engine.py`、`scheduler/scheduler.py`、`llm/llm.py`、`core.py`、`kvcache/*`、`models/weight.py` 与新增测试。

- [ ] **Step 4: 若 Task 9 发现 bug，在对应 task 文件内修复并重跑 e2e**

Run: `python test_pp_inference.py` 直至 PASS。

---

## 涉及文件总览

| 文件 | 改动 |
|---|---|
| `python/minisgl/distributed/pp.py` | **新增**：PPStage/PPConfig/PPInfo/build_pp_info/validate_pp_info + 通信助手 |
| `python/minisgl/models/pp.py` | **新增**：PPModelWrapper/make_pp_key_filter/merge_pp_state_dict |
| `python/minisgl/scheduler/pp.py` | **新增**：pp_stage_main（子进程入口） |
| `python/minisgl/models/weight.py` | `load_weight` 加 `filter_fn`（get_tensor 前过滤） |
| `python/minisgl/engine/config.py` | `EngineConfig.pp_info` 字段 + `distributed_addr` 属性 |
| `python/minisgl/engine/engine.py` | stage 感知 init（设备/通信/权重/KV/页面）、forward_batch PP 分支、_adjust_config |
| `python/minisgl/scheduler/scheduler.py` | PP receive/send 覆盖、run_forever 强制 normal_loop |
| `python/minisgl/llm/llm.py` | spawn/join 子进程、RequestAllFinished 改从 core 导入 |
| `python/minisgl/core.py` | `RequestAllFinished` 移入 |
| `python/minisgl/kvcache/mha_pool.py` | `layer_offset` 偏移映射 |
| `python/minisgl/kvcache/__init__.py` | `create_kvcache_pool` 加 num_layers/layer_offset |
| 测试 | `tests/core/test_pp_config.py`、`tests/distributed/test_pp_comm.py`、`tests/core/test_pp_kv_offset.py`、`tests/kernel/test_pp_weight.py`、`tests/models/test_pp_wrapper.py`、`tests/core/test_pp_config_flow.py`、`tests/core/test_pp_scheduler.py`、`test_pp_inference.py` |

## 范围外（v1 不做）

- microbatch 流水重叠（1F1B / GPipe schedule）
- 级内 TP（PP × TP 组合）
- 异步通信 / 多路缓冲
- 非离线（server）模式的 PP 接入
- PP LLM 实例的多轮 `generate()` 复用

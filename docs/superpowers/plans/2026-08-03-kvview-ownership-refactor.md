# KV 视图所有权重构（phase 2）实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 phase 1（T1-T10，HEAD `ace4e24`）之上，把 KV 记账逻辑从 scheduler 收进 engine 拥有的资源子系统：view 降格为纯宾语（ReqView/BatchView），管理动词收进 CacheManager + TokenPoolManager，调度器只驱动 RequestState 状态机（phase/chunk/budget/advance）。行为完全等价、逐步迁移。

**Architecture:** 采用增量重构：先落地新资源对象（TokenPoolManager、BatchView、RequestState）并配齐 CPU 单测；再把消费者（prefill 准入、scheduler 编排、decode 迁移、engine 推进）逐个迁移到新接口；最后收拢归属（managers + view 移入 engine）、净化编排（engine.prepare_batch）、删死代码。每个迁移点独立可测，现有测试全程保持绿色，GPU dummy e2e 重构前后逐 token 相等。

**Tech Stack:** Python / PyTorch / pytest（CPU 单测用 tvm-ffi 的 radix CPU kernel 与纯 torch，无需 GPU）。

## Global Constraints

- 纯重构：不改变调度语义、KV 缓存布局、缓存替换算法；每个阶段现有测试必须全绿。
- 新增代码沿用既有约定：CPU 单测复用 `tests/conftest.py::_reset_tp_info` 与各测试文件的 `reset_global_ctx` fixture 模式。
- `attention/fa.py` 对 view 的导入**必须放函数内**（`scheduler/__init__` → scheduler.py → engine → attention，模块级导入会成环）。
- `engine/view.py` 模块级只允许 import `minisgl.core` / `minisgl.kvcache` / `minisgl.utils` / `torch`（不 import scheduler/attention/engine，避免环）；`engine/cache.py`、`engine/token_pool.py` 同约束。
- 目标分支 `feat/pp-int4`，每次 commit 只包含当次任务的测试 + 源码；提交信息遵循仓库前缀风格（`feat(view)` / `refactor(view)` / `test(view)` / `chore(view)`）。

## 文件结构

| 文件 | 职责 | 创建/修改 |
|---|---|---|
| `python/minisgl/scheduler/token_pool.py` | TokenPoolManager：token_pool 张量 + table_idx 行池 + token 写入（`allocate_row`/`free_row`/`available_rows`/`write_token_slice`/`write_tokens`） | 创建（T1）→移入 engine（T5） |
| `python/minisgl/scheduler/cache.py` | CacheManager 增加 `write_page_slice`；`match_req`/`share_prefix`/`release` 消费 RequestState | 修改（T1/T4）→移入 engine（T5） |
| `python/minisgl/scheduler/view.py` | 剥离写动词（T1）；BatchView 纯派生（T2）；ReqView + RequestState 消费（T3/T4） | 修改（T1/T2/T3/T4）→移入 engine（T5） |
| `python/minisgl/scheduler/table.py` | TableManager（行池 + token_pool） | 删除（T1） |
| `python/minisgl/scheduler/prefill.py` | PrefillManager 基于 RequestState 的准入/chunk/预算状态机；删 ChunkedReq | 修改（T1/T4） |
| `python/minisgl/scheduler/decode.py` | DecodeManager 基于 RequestState；`filter_reqs` 做 phase 迁移 | 修改（T4） |
| `python/minisgl/scheduler/utils.py` | PendingReq / ScheduleResult | 删除（T4/T7） |
| `python/minisgl/scheduler/scheduler.py` | 挂 token_pool_manager/batch_view；`_forward` 驱动 advance + phase；`_process_last_data` 改 phase 检查 | 修改（T1/T2/T4/T5/T6） |
| `python/minisgl/core.py` | `Phase` 枚举 + `RequestState`（替换 `Req`）；`Batch.reqs` 改 List[RequestState] | 修改（T3/T4） |
| `python/minisgl/engine/engine.py` | 删 `forward_batch` 里的 `complete_one` 循环；owns managers/view/dummy RequestState；`prepare_batch` | 修改（T4/T5/T6） |
| `python/minisgl/engine/config.py` | `cache_type` 从 SchedulerConfig 上收（engine 拥有 CacheManager） | 修改（T5） |
| `tests/core/test_token_pool.py` | U3 TokenPoolManager | 创建（T1） |
| `tests/core/test_request_state.py` | U5 状态机、U6 物化时机 | 创建（T3） |
| `tests/core/test_view.py` | U1 ReqView 投影、U2 BatchView 派生（改写） | 修改（T1/T2/T3） |
| `tests/core/test_view_integration.py` | I1 驱动 RequestState | 修改（T4） |
| `tests/core/test_cache_req.py` | U5 改用 RequestState | 修改（T4） |
| `tests/core/test_cache_allocate.py` | 分配测试改用 RequestState | 修改（T4） |

---

### Task 1: TokenPoolManager 落地（行池 + token_pool + 写入）+ 剥离 view 写动词 + 删 TableManager

**Files:**
- Create: `python/minisgl/scheduler/token_pool.py`
- Modify: `python/minisgl/scheduler/cache.py`（加 `write_page_slice`）
- Modify: `python/minisgl/scheduler/view.py`（删 `write_token_slice`/`write_tokens`/`write_page_slice`）
- Modify: `python/minisgl/scheduler/prefill.py`（`table_manager` → `token_pool_manager`，写入走新对象）
- Modify: `python/minisgl/scheduler/scheduler.py`（构造/引用换新对象）
- Delete: `python/minisgl/scheduler/table.py`
- Test: `tests/core/test_token_pool.py`（U3）；改 `tests/core/test_view.py`、`tests/core/test_view_integration.py`

**Interfaces:**
- Produces: `TokenPoolManager(max_running_reqs, page_table)`，字段/方法：`token_pool: Tensor`（`zeros_like(page_table, int32)`）、`available_rows -> int`、`allocate_row() -> int`（LIFO）、`free_row(row) -> None`、`write_token_slice(row, start, src) -> None`（pin_memory copy）、`write_tokens(write_tuple, tokens) -> None`（高级索引 scatter）。`CacheManager.write_page_slice(table_idx, start, slots) -> None`。
- Consumes: 现有 `KVView` 读投影（`row_*`/`gather_*`）保持不变；`PrefillManager` 构造签名改 `(cache_manager, token_pool_manager, decode_manager, view)`。
- 行为等价：`TokenPoolManager` 完全继承 `TableManager` 的语义（`_free_slots` LIFO 行池、`token_pool` 同源），写入从 view 挪到 manager。

- [ ] **Step 1: Write the failing test**

创建 `tests/core/test_token_pool.py`：

```python
"""U3: TokenPoolManager —— 行池分配/回收/守恒 + token 写入。"""

from __future__ import annotations

import pytest
import torch

from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.token_pool import TokenPoolManager


def _make_tpm(max_rows: int = 4, max_seq: int = 16) -> TokenPoolManager:
    page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    return TokenPoolManager(max_rows, page_table)


class TestRowPool:
    def test_allocate_free_reuse(self):
        tpm = _make_tpm(3)
        assert tpm.available_rows == 3
        r0, r1 = tpm.allocate_row(), tpm.allocate_row()
        assert {r0, r1} <= {0, 1, 2} and r0 != r1
        assert tpm.available_rows == 1
        tpm.free_row(r0)
        assert tpm.available_rows == 2
        assert tpm.allocate_row() == r0  # LIFO 复用

    def test_exhaustion_rejects(self):
        tpm = _make_tpm(2)
        tpm.allocate_row()
        tpm.allocate_row()
        assert tpm.available_rows == 0
        with pytest.raises(IndexError):
            tpm.allocate_row()

    def test_token_pool_initialized_zero(self):
        tpm = _make_tpm(2, max_seq=8)
        assert tpm.token_pool.shape == (2, 8)
        assert tpm.token_pool.eq(0).all()


class TestTokenWrites:
    def test_write_token_slice(self):
        tpm = _make_tpm(2, max_seq=8)
        tpm.write_token_slice(0, 1, torch.tensor([10, 11], dtype=torch.int32))
        assert tpm.token_pool[0, 1:3].tolist() == [10, 11]

    def test_write_tokens_scatter(self):
        tpm = _make_tpm(2, max_seq=8)
        mapping = torch.tensor([0, 0], dtype=torch.int64)
        seq_lens = torch.tensor([4, 5], dtype=torch.int64)
        tpm.write_tokens((mapping, seq_lens), torch.tensor([100, 101], dtype=torch.int32))
        assert tpm.token_pool[0, 4].item() == 100
        assert tpm.token_pool[0, 5].item() == 101


class TestCacheWritePageSlice:
    def test_write_page_slice(self):
        page_table = torch.zeros((2, 8), dtype=torch.int32)
        cm = CacheManager(8, 1, page_table, type="radix")
        cm.write_page_slice(0, 1, torch.tensor([5, 6], dtype=torch.int32))
        assert page_table[0, 1:3].tolist() == [5, 6]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_token_pool.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'minisgl.scheduler.token_pool'`。

- [ ] **Step 3: Write minimal implementation**

创建 `python/minisgl/scheduler/token_pool.py`：

```python
"""TokenPoolManager：cache 无关的 token_pool 张量 + table_idx 行池 + token 写入。

承接原 TableManager 的职责（行池 + token_pool），并吸收原 KVView 的
write_token_slice / write_tokens。行容量与 KV 容量独立（max_running_reqs vs num_pages）。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

if TYPE_CHECKING:
    Indice2D = Tuple[torch.Tensor, torch.Tensor]


class TokenPoolManager:
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._free_rows = list(range(max_running_reqs))
        self.page_table = page_table
        # NOTE: dummy request also uses this pool to get the input ids, so we need
        # to make sure the token pool is initialized with valid values (token_id = 0).
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)

    @property
    def available_rows(self) -> int:
        return len(self._free_rows)

    def allocate_row(self) -> int:
        return self._free_rows.pop()

    def free_row(self, row: int) -> None:
        self._free_rows.append(row)

    def write_token_slice(self, row: int, start: int, src: torch.Tensor) -> None:
        self.token_pool[row, start : start + len(src)].copy_(
            src.pin_memory(), non_blocking=True
        )

    def write_tokens(self, write_tuple: "Indice2D", tokens: torch.Tensor) -> None:
        self.token_pool[write_tuple] = tokens
```

修改 `python/minisgl/scheduler/cache.py`，在 `CacheManager` 中追加 `write_page_slice`：

```python
    def write_page_slice(self, table_idx: int, start: int, slots: torch.Tensor) -> None:
        self.page_table[table_idx, start : start + len(slots)] = slots
```

修改 `python/minisgl/scheduler/view.py`，从 `KVView` 删除三个写方法（`write_token_slice`、`write_page_slice`、`write_tokens`）。删除后 `KVView` 只剩读投影（`row_slots`/`row_tokens`/`row_pages`）与批级装配（`build_*`/`gather_*`）。

修改 `python/minisgl/scheduler/prefill.py`：

1) import 改 `from .token_pool import TokenPoolManager`；`TYPE_CHECKING` 块内 `.table` → `.token_pool`。
2) `PrefillAdder` 字段 `table_manager: TableManager` → `token_pool_manager: TokenPoolManager`。
3) `_try_allocate_one` 内：`if self.table_manager.available_size == 0` → `if self.token_pool_manager.available_rows == 0`；`table_idx = self.table_manager.allocate()` → `table_idx = self.token_pool_manager.allocate_row()`；**三处 view 写入全部改走 manager**：
   - `self.view.write_token_slice(table_idx, 0, req.input_ids[:cached_len])` → `self.token_pool_manager.write_token_slice(table_idx, 0, req.input_ids[:cached_len])`；
   - `self.view.write_page_slice(table_idx, 0, handle.get_matched_indices())` → `self.cache_manager.write_page_slice(table_idx, 0, handle.get_matched_indices())`（写到 page_table）；
   - `_add_one_req` 内 `self.view.write_token_slice(table_idx, cached_len, pending_req.input_ids[_slice])` → `self.token_pool_manager.write_token_slice(table_idx, cached_len, pending_req.input_ids[_slice])`。
4) `PrefillManager` 字段 `table_manager` → `token_pool_manager`，构造传递同步改。

修改 `python/minisgl/scheduler/scheduler.py`：

1) import：`.table import TableManager` → `.token_pool import TokenPoolManager`。
2) `__init__`：`self.table_manager = TableManager(config.max_running_req, self.engine.page_table)` → `self.token_pool_manager = TokenPoolManager(config.max_running_req, self.engine.page_table)`；`self.view = KVView(self.engine.page_table, self.table_manager.token_pool, ...)` → `self.view = KVView(self.engine.page_table, self.token_pool_manager.token_pool, ...)`。
3) `PrefillManager` 构造第二个参数 `self.table_manager` → `self.token_pool_manager`。
4) `_free_req_resources`：`self.table_manager.free(req.table_idx)` → `self.token_pool_manager.free_row(req.table_idx)`。
5) `_forward`：`self.view.write_tokens(output_mapping, ...)` → `self.token_pool_manager.write_tokens(output_mapping, ...)`。

删除 `python/minisgl/scheduler/table.py`。

改写 `tests/core/test_view.py` 与 `tests/core/test_view_integration.py`：

1) `TableManager` 引用：import `from minisgl.scheduler.table import TableManager` → `from minisgl.scheduler.token_pool import TokenPoolManager`；`TableManager(max_rows, page_table)` → `TokenPoolManager(max_rows, page_table)`；`table.available_size` → `table.available_rows`（若测试用）；`table.allocate()` → `table.allocate_row()`。
2) `test_view_integration.py:58`：`view.write_tokens(write_tuple, out_ids)` → `tpm.write_tokens(write_tuple, out_ids)`（`_setup` 把 `table` 变量改名为 `tpm` 并返回；`view` 不再有 `write_tokens`）。
3) 删除两个只测 KVView 写动词的用例（写动词已移进 manager，覆盖由 `tests/core/test_token_pool.py` 承接）：
   - `TestKVViewRows.test_write_token_and_page_slice`（`view.write_token_slice`/`view.write_page_slice` 已从 KVView 删除）；
   - `TestGatherWrite.test_write_tokens`（`view.write_tokens` 已从 KVView 删除）。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_token_pool.py tests/core/test_view.py tests/core/test_view_integration.py tests/core/test_cache_req.py tests/core/test_cache_allocate.py -v`
Expected: PASS（含全部存量用例）。

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/token_pool.py python/minisgl/scheduler/cache.py python/minisgl/scheduler/view.py python/minisgl/scheduler/prefill.py python/minisgl/scheduler/scheduler.py python/minisgl/scheduler/table.py tests/core/test_token_pool.py tests/core/test_view.py tests/core/test_view_integration.py
git commit -m "feat(view): add TokenPoolManager (row pool + token writes), drop TableManager, strip write verbs from KVView"
```

---

### Task 2: BatchView 纯派生（positions/input_tuple/write_tuple/out_loc/input_ids）+ scheduler 装配迁移

**Files:**
- Modify: `python/minisgl/scheduler/view.py`（加 `BatchView`；`KVView` 只留 `row_*` 读投影）
- Modify: `python/minisgl/scheduler/scheduler.py`（`self.view` → `self.batch_view`；`_prepare_batch`/`_forward` 走 BatchView）
- Modify: `tests/core/test_view.py`（`TestBuilders`/`TestGatherWrite` 改用 BatchView）
- Modify: `tests/core/test_view_integration.py`（`build_*`/`gather_*` 改走 `batch_view`）

**Interfaces:**
- Produces: `BatchView(page_table, token_pool, page_size, kv_cache=None)`，方法：`positions(batch, device) -> Tensor`、`input_tuple(batch, device) -> Indice2D`、`write_tuple(batch, device) -> Indice2D`、`out_loc(input_tuple) -> Tensor`、`input_ids(input_tuple) -> Tensor`。语义与 phase 1 的 `KVView.build_positions/build_input_tuple/build_write_tuple/gather_out_loc/gather_input_ids` 完全一致。
- Consumes: 请求对象的读接口（`.cached_len`/`.device_len`/`.extend_len`/`.table_idx`/`.can_decode`）——`Req` 与 `RequestState` 均满足，本任务仍消费 `Req`。
- 注意：`write_tuple` 的第二个元素沿用 `-1 if not req.can_decode` 语义（chunked 请求占位），保持行为等价。

- [ ] **Step 1: Write the failing test**

改写 `tests/core/test_view.py` 的 `TestBuilders` 与 `TestGatherWrite`，使其基于 `BatchView`；同时改写 `tests/core/test_view_integration.py`：`_setup` 增加 `batch_view = BatchView(page_table, tpm.token_pool, page_size)` 并返回；`view.build_positions/build_input_tuple/build_write_tuple` → `batch_view.positions/input_tuple/write_tuple`；`view.gather_input_ids/gather_out_loc` → `batch_view.input_ids/out_loc`；`view.row_slots` 暂保留（KVView 到 T4 才删）：

```python
from minisgl.scheduler.view import BatchView, KVView, gather_attn_pieces, page_to_slot, slot_to_page


def _make_batch_view(page_size: int, max_rows: int = 4, max_seq: int = 16) -> BatchView:
    page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    token_pool = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    return BatchView(page_table, token_pool, page_size)


class TestGatherWrite:
    def test_gather_input_ids_and_out_loc(self):
        view = _make_batch_view(1, max_rows=2, max_seq=8)
        view.token_pool[0, :3] = torch.tensor([5, 6, 7], dtype=torch.int32)
        view.page_table[0, :3] = torch.tensor([0, 2, 4], dtype=torch.int32)
        mapping = torch.tensor([0, 0, 0], dtype=torch.int64)
        positions = torch.tensor([0, 1, 2], dtype=torch.int64)
        input_tuple = (mapping, positions)
        assert view.input_ids(input_tuple).tolist() == [5, 6, 7]
        assert view.out_loc(input_tuple).tolist() == [0, 2, 4]


class TestBuilders:
    def test_build_positions_prefill(self):
        view = _make_batch_view(1, max_rows=4, max_seq=16)
        req = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=1)
        pos = view.positions(_make_batch([req]), torch.device("cpu"))
        assert pos.tolist() == [1, 2, 3, 4]

    def test_build_input_tuple_decode_fast_path(self):
        view = _make_batch_view(1, max_rows=4, max_seq=16)
        reqs = [
            _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=4),
            _make_req(1, torch.arange(6, dtype=torch.int32), cached_len=5, table_idx=1),
        ]
        batch = _make_batch(reqs, phase="decode")
        batch.positions = view.positions(batch, torch.device("cpu"))
        mapping, positions = view.input_tuple(batch, torch.device("cpu"))
        assert mapping.tolist() == [0, 1]
        assert positions.tolist() == [4, 5]

    def test_build_write_tuple_chunked_uses_minus_one(self):
        view = _make_batch_view(1, max_rows=4, max_seq=16)
        dec = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=4)
        chunked = ChunkedReq(
            input_ids=torch.arange(5, dtype=torch.int32),
            table_idx=1,
            cached_len=1,
            output_len=3,
            uid=1,
            sampling_params=core.SamplingParams(max_tokens=3),
            cache_handle=NaiveCacheHandle(),
        )
        batch = _make_batch([dec, chunked])
        mapping, seq_lens = view.write_tuple(batch, torch.device("cpu"))
        assert mapping.tolist() == [0, 1]
        assert seq_lens.tolist() == [5, -1]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_view.py::TestBuilders tests/core/test_view.py::TestGatherWrite -v`
Expected: FAIL with `ImportError: cannot import name 'BatchView'`。

- [ ] **Step 3: Write minimal implementation**

在 `python/minisgl/scheduler/view.py` 中，把 `KVView` 的批级方法整体迁移到 `BatchView`（删除 `KVView.build_positions/build_input_tuple/build_write_tuple/gather_input_ids/gather_out_loc`，`KVView` 只保留 `row_slots/row_tokens/row_pages`）：

```python
class BatchView:
    """批级纯派生：从一组请求 + RequestState 派生 positions/input_tuple/write_tuple/out_loc/input_ids。

    纯读/展平，无任何写动词；engine-facing，对 scheduler 不透明。
    """
    def __init__(
        self,
        page_table: torch.Tensor,
        token_pool: torch.Tensor,
        page_size: int,
        kv_cache: BaseKVCachePool | None = None,
    ) -> None:
        self.page_table = page_table
        self.token_pool = token_pool
        self.page_size = page_size
        self.kv_cache = kv_cache

    # ---- 批级聚散（纯读）----
    def input_ids(self, input_tuple: Indice2D) -> torch.Tensor:
        return self.token_pool[input_tuple]

    def out_loc(self, input_tuple: Indice2D) -> torch.Tensor:
        return self.page_table[input_tuple]

    # ---- batch 构造（对应原 scheduler._make_* / KVView.build_*）----
    def positions(self, batch: Batch, device: torch.device) -> torch.Tensor:
        reqs = batch.padded_reqs
        # Fast path for decode: each req has extend_len == 1
        if all(r.extend_len == 1 for r in reqs):
            pos = torch.tensor([r.cached_len for r in reqs], dtype=torch.int32, pin_memory=True)
            return pos.to(device, non_blocking=True)
        needed_size = sum(r.extend_len for r in reqs)
        indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
        offset = 0
        for req in reqs:
            length = req.extend_len
            torch.arange(
                req.cached_len,
                req.device_len,
                dtype=torch.int32,
                out=indices_host[offset : offset + length],
            )
            offset += length
        return indices_host.to(device, non_blocking=True)

    def input_tuple(self, batch: Batch, device: torch.device) -> Indice2D:
        reqs = batch.padded_reqs
        positions = batch.positions.to(torch.int64)
        # Fast path for decode: each req has extend_len == 1
        if all(r.extend_len == 1 for r in reqs):
            mapping = torch.tensor([r.table_idx for r in reqs], dtype=torch.int64, pin_memory=True)
            return mapping.to(device, non_blocking=True), positions
        mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)
        offset = 0
        for req in reqs:
            length = req.extend_len
            mapping_host[offset : offset + length].fill_(req.table_idx)
            offset += length
        return mapping_host.to(device, non_blocking=True), positions

    def write_tuple(self, batch: Batch, device: torch.device) -> Indice2D:
        mapping_list = [req.table_idx for req in batch.reqs]
        mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)
        write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
        write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)
        return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)
```

（`TYPE_CHECKING` 块内补 `from minisgl.core import Batch`。）

修改 `python/minisgl/scheduler/scheduler.py`：

1) import：`.view import KVView` → `.view import BatchView`。
2) `__init__`：`self.view = KVView(...)` → `self.batch_view = BatchView(...)`（参数不变）；**同时把 `PrefillManager(self.cache_manager, self.token_pool_manager, self.decode_manager, self.view)` 的第 4 个参数 `self.view` → `self.batch_view`**（属性已改名，不更新会 AttributeError）。
3) `_prepare_batch`：

```python
    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        self.engine.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.reqs)
        batch.positions = self.batch_view.positions(batch, self.device)
        input_mapping = self.batch_view.input_tuple(batch, self.device)
        write_mapping = self.batch_view.write_tuple(batch, self.device)
        batch.out_loc = self.batch_view.out_loc(input_mapping)
        self.engine.ctx.attn_backend.prepare_metadata(batch)
        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )
```

4) `_forward` 第一行：`batch.input_ids = self.view.gather_input_ids(input_mapping)` → `batch.input_ids = self.batch_view.input_ids(input_mapping)`。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_view.py tests/core/test_view_integration.py tests/core/test_cache_allocate.py tests/core/test_cache_req.py -v`
Expected: PASS。再冒烟导入：

Run: `python -c "import minisgl.scheduler.scheduler" 2>&1 | tail -1`
Expected: 无输出（模块可导入）。

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/view.py python/minisgl/scheduler/scheduler.py tests/core/test_view.py
git commit -m "refactor(view): add BatchView pure batch derivation, route scheduler assembly through it"
```

---

### Task 3: RequestState + ReqView（additive）+ U5/U6 测试

**Files:**
- Modify: `python/minisgl/core.py`（加 `Phase` 枚举 + `RequestState` dataclass；`Req` 暂保留）
- Modify: `python/minisgl/scheduler/view.py`（加 `ReqView`；`KVView.row_*` 后续由 ReqView 取代）
- Create: `tests/core/test_request_state.py`（U5/U6）

**Interfaces:**
- Produces: `Phase(PENDING|PREFILL|DECODE|FINISHED)`；`RequestState(uid, tokens, sampling_params, output_len, *, phase, cached_len, device_len, max_device_len, chunked, view)`，属性/方法：`input_len`、`remain_len`、`extend_len`、`can_decode`（phase==DECODE 且 remain_len>0）、`input_ids`（=tokens 别名）、`table_idx`（→view.table_idx）、`budget`（=input_len-cached_len）、`advance()`、`append_host()`。`ReqView(table_idx, cache_handle, page_table, token_pool, page_size, kv_cache=None)`，方法 `token/slot/page`（纯投影，显式 lo/hi）。
- Consumes: 仅测试消费；scheduler 仍用 `Req`。
- 注意：`chunked` 标志是本批之后是否还需再准入（`chunk_size < remain_len`），由 PrefillManager 在准入时设置。

- [ ] **Step 1: Write the failing test**

创建 `tests/core/test_request_state.py`：

```python
"""U5: RequestState 状态机；U6: view 物化时机。"""

from __future__ import annotations

import torch

import minisgl.core as core
from minisgl.core import Phase, RequestState, SamplingParams
from minisgl.scheduler.view import ReqView


def _make_state(uid: int, input_len: int = 5, output_len: int = 3) -> RequestState:
    return RequestState(
        uid=uid,
        tokens=torch.arange(input_len, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=output_len),
        output_len=output_len,
    )


class TestStateMachine:
    def test_initial_pending(self):
        s = _make_state(0)
        assert s.phase == Phase.PENDING
        assert s.view is None
        assert s.cached_len == 0 and s.device_len == 0
        assert s.max_device_len == 5 + 3
        assert s.budget == 5

    def test_pending_to_prefill_to_decode(self):
        s = _make_state(0)
        # 准入：设 phase=PREFILL，device_len = 全 prompt 长（非 chunked）
        s.phase = Phase.PREFILL
        s.cached_len = 1  # 命中前缀 1
        s.device_len = 5  # 全 prompt 上设备
        s.chunked = False
        assert s.extend_len == 4
        assert not s.can_decode  # 仍在 prefill
        # 一轮 forward 后的 advance
        s.advance()
        assert s.cached_len == 5 and s.device_len == 6
        assert s.budget == 0  # prompt 全部算完
        # filter_reqs 的 phase 迁移
        s.phase = Phase.DECODE
        assert s.can_decode  # remain_len = 8 - 6 = 2 > 0

    def test_chunked_prefill_stays_out_of_decode(self):
        s = _make_state(0, input_len=20)
        s.phase = Phase.PREFILL
        s.cached_len = 0
        s.device_len = 8  # 第一个 chunk
        s.chunked = True
        s.advance()
        assert s.cached_len == 8 and s.device_len == 9
        assert s.budget == 12  # 20 - 8，仍有 prefill 工作
        # phase 仍 PREFILL：filter_reqs 不会放进 decode
        assert not s.can_decode

    def test_advance_invariant(self):
        s = _make_state(0, input_len=10, output_len=4)  # max_device_len = 14
        s.phase = Phase.PREFILL
        s.cached_len = 2
        s.device_len = 10
        for _ in range(4):  # 只能推进 4 轮 decode（remain_len = 14 - 10 = 4），advance 超过 max 会破坏不变量
            s.advance()
        assert s.cached_len <= s.device_len <= s.max_device_len
        assert s.cached_len == 10 and s.device_len == 14
        assert s.remain_len == 0  # 输出耗尽 → 下一轮 filter_reqs 会将其移除

    def test_finished_when_remain_exhausted(self):
        s = _make_state(0, input_len=3, output_len=2)
        s.phase = Phase.DECODE
        s.cached_len = 3
        s.device_len = 5  # max_device_len = 5
        assert not s.can_decode  # remain_len == 0 → finished
        s.phase = Phase.FINISHED


class TestViewMaterialization:
    def _make_view(self, page_size: int = 2, max_rows: int = 4, max_seq: int = 16) -> ReqView:
        page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
        token_pool = torch.zeros((max_rows, max_seq), dtype=torch.int32)
        page_table[1, :6] = torch.arange(6, dtype=torch.int32)
        token_pool[1, :6] = torch.arange(6, dtype=torch.int32) + 100
        return ReqView(1, None, page_table, token_pool, page_size)

    def test_token_slot_page_projection(self):
        view = self._make_view(page_size=2)
        assert view.token(0, 4).tolist() == [100, 101, 102, 103]
        assert view.slot(0, 4).tolist() == [0, 1, 2, 3]
        assert view.page(0, 4).tolist() == [0, 0, 1, 1]

    def test_no_side_effect(self):
        view = self._make_view(page_size=1)
        before_pt = view.page_table.clone()
        before_tp = view.token_pool.clone()
        _ = view.token(0, 6), view.slot(0, 6), view.page(0, 6)
        assert torch.equal(view.page_table, before_pt)
        assert torch.equal(view.token_pool, before_tp)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_request_state.py -v`
Expected: FAIL with `ImportError: cannot import name 'RequestState'`。

- [ ] **Step 3: Write minimal implementation**

修改 `python/minisgl/core.py`，在 `SamplingParams` 之后、`Req` 之前加入：

```python
from enum import Enum


class Phase(Enum):
    PENDING = 0
    PREFILL = 1
    DECODE = 2
    FINISHED = 3


@dataclass(eq=False)
class RequestState:
    """请求状态机（scheduler 拥有）。view 准入时物化；pending 请求 view=None。"""

    uid: int
    tokens: torch.Tensor  # host 侧序列（prompt + 已生成 token）
    sampling_params: SamplingParams
    output_len: int
    phase: Phase = Phase.PENDING
    cached_len: int = 0
    device_len: int = 0
    max_device_len: int = 0
    chunked: bool = False
    view: "ReqView | None" = None  # type: ignore[name-defined]

    def __post_init__(self) -> None:
        if self.max_device_len == 0:
            self.max_device_len = len(self.tokens) + self.output_len

    @property
    def input_len(self) -> int:
        return len(self.tokens)

    @property
    def remain_len(self) -> int:
        return self.max_device_len - self.device_len

    @property
    def extend_len(self) -> int:
        return self.device_len - self.cached_len

    @property
    def can_decode(self) -> bool:
        return self.phase == Phase.DECODE and self.remain_len > 0

    @property
    def input_ids(self) -> torch.Tensor:
        return self.tokens

    @property
    def table_idx(self) -> int:
        assert self.view is not None, "table_idx requires a materialized view"
        return self.view.table_idx

    @property
    def budget(self) -> int:
        """剩余待算 prompt token 数（= input_len - cached_len）。"""
        return self.input_len - self.cached_len

    def advance(self) -> None:
        """= 原 complete_one：边界推进（请求状态，无任何张量写入）。"""
        self.cached_len = self.device_len
        self.device_len += 1

    def append_host(self, next_token: torch.Tensor) -> None:
        self.tokens = torch.cat([self.tokens, next_token])
```

`TYPE_CHECKING` 块加 `from minisgl.scheduler.view import ReqView`（仅注解）。

修改 `python/minisgl/scheduler/view.py`，加 `ReqView`：

```python
class ReqView:
    """纯宾语：per-request 的 token/slot/page 投影。无任何管理动词，不持有请求边界。"""

    def __init__(
        self,
        table_idx: int,
        cache_handle: BaseCacheHandle | None,
        page_table: torch.Tensor,
        token_pool: torch.Tensor,
        page_size: int,
        kv_cache: BaseKVCachePool | None = None,
    ) -> None:
        self.table_idx = table_idx
        self.cache_handle = cache_handle
        self.page_table = page_table
        self.token_pool = token_pool
        self.page_size = page_size
        self.kv_cache = kv_cache

    def token(self, lo: int, hi: int) -> torch.Tensor:
        return self.token_pool[self.table_idx, lo:hi]

    def slot(self, lo: int, hi: int) -> torch.Tensor:
        return self.page_table[self.table_idx, lo:hi]

    def page(self, lo: int, hi: int) -> torch.Tensor:
        return slot_to_page(self.page_table[self.table_idx, lo:hi], self.page_size)
```

（`TYPE_CHECKING` 块内补 `from minisgl.kvcache import BaseCacheHandle`。）

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_request_state.py tests/core/test_view.py -v`
Expected: PASS。

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/core.py python/minisgl/scheduler/view.py tests/core/test_request_state.py
git commit -m "feat(view): add RequestState state machine + ReqView pure projections"
```

---

### Task 4: 切换到 RequestState（prefill/cache/scheduler/decode/engine）+ advance 挪到 _forward + 删 PendingReq/ChunkedReq（Req 保留到 T5）

**Files:**
- Modify: `python/minisgl/scheduler/prefill.py`（`PrefillManager` 基于 RequestState 的准入/chunk/预算；删 `ChunkedReq`）
- Modify: `python/minisgl/scheduler/cache.py`（`match_req`/`share_prefix`/`release` 消费 RequestState）
- Modify: `python/minisgl/scheduler/decode.py`（`filter_reqs` 做 phase 迁移；类型改 RequestState）
- Modify: `python/minisgl/scheduler/scheduler.py`（`_forward` 加 advance；`_process_last_data` 改 phase 检查；`_free_req_resources` 走 view）
- Modify: `python/minisgl/engine/engine.py`（`forward_batch` 删 `complete_one` 循环；`dummy_req` 改 RequestState）
- Modify: `python/minisgl/scheduler/view.py`（`BatchView` 内 `table_idx` 读属性兼容；删 `KVView`）
- Modify: `python/minisgl/core.py`（删 `Req`；`Batch.reqs` 类型改 `List[RequestState]`）
- Delete: `python/minisgl/scheduler/utils.py`
- Test: 改 `tests/core/test_view_integration.py`（I1）、`tests/core/test_cache_req.py`、`tests/core/test_cache_allocate.py`

**Interfaces:**
- Produces: `PrefillManager(cache_manager, token_pool_manager, decode_manager, batch_view)`，方法 `add_one_req(msg)`、`schedule_next_batch(prefill_budget) -> Batch | None`、`abort_req(uid)`；内部 `_admit`/`_resume_chunk`/`_write_chunk`。`DecodeManager.filter_reqs(reqs)` 内完成 PREFILL→DECODE 迁移。`CacheManager.share_prefix(state)`/`release(state)`/`match_req(state)` 消费 RequestState。`engine.forward_batch` 不再推进边界。
- Consumes: `RequestState`（T3）、`BatchView`（T2）、`TokenPoolManager`（T1）。
- 行为等价要点：`_forward` 中 `advance()` 每轮每请求恰好一次（替代原 `forward_batch` 里的 `complete_one`，时序仍满足 overlap 约束 §1.6）；`write_tuple` 用 `not req.chunked` 决定写位置（等价原 `ChunkedReq.can_decode == False`）。

- [ ] **Step 1: Write the failing test**

改写 `tests/core/test_cache_req.py` 的 `_make_req` 为 RequestState 构造（前置失败驱动）：

```python
import minisgl.core as core
from minisgl.core import Phase, RequestState, SamplingParams
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.view import ReqView


def _make_req(cm, page_table, uid, input_ids, cached_len, output_len=2):
    sampling = SamplingParams(max_tokens=output_len)
    handle = cm.match_req(RequestState(uid=uid, tokens=input_ids,
                                       sampling_params=sampling, output_len=output_len)).cuda_handle
    state = RequestState(
        uid=uid,
        tokens=input_ids,
        sampling_params=sampling,
        output_len=output_len,
        phase=Phase.PREFILL,
        cached_len=cached_len,
        device_len=len(input_ids),
        view=ReqView(uid, handle, page_table, cm.page_table, 1),
    )
    return state
```

并在每个用例调用处把 `cm.share_prefix(req)`/`cm.release(req)` 的 `req` 换成上面的 `state`（`req.cache_handle` → `req.view.cache_handle` 的断言相应改）。

`tests/core/test_cache_allocate.py` 的 `_make_req_for_allocate` 同样改（`allocate_paged` 只读 `cached_len/device_len/table_idx`；`table_idx` 走 view）：

```python
def _make_req_for_allocate(cm, uid, cached_len, device_len):
    input_ids = torch.arange(device_len, dtype=torch.int32)
    handle = (
        cm.prefix_cache.match_prefix(input_ids[: cached_len - 1]).cuda_handle
        if cached_len > 1
        else cm.prefix_cache.match_prefix(torch.empty(0, dtype=torch.int32)).cuda_handle
    )
    return RequestState(
        uid=uid,
        tokens=input_ids,
        sampling_params=core.SamplingParams(max_tokens=2),
        output_len=2,
        phase=Phase.PREFILL,
        cached_len=cached_len,
        device_len=device_len,
        view=ReqView(uid, handle, cm.page_table, cm.page_table, 1),
    )
```

改写 `tests/core/test_view_integration.py`（I1）为驱动 RequestState：`_setup` 返回 `(cm, tpm, decode, prefill, batch_view, page_table)`，`prefill.add_one_req(UserMsg(...))` 后 `batch.reqs[0]` 是 RequestState；`for r in batch.reqs: r.complete_one()` → `r.advance()`；`req2.complete_one()` → `req2.advance()`；`view.row_slots(req2, 0, cached)` → `req2.view.slot(0, cached)`；`req.cache_handle.cached_len` → `req.view.cache_handle.cached_len`。

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_cache_req.py tests/core/test_view_integration.py -v`
Expected: FAIL（`share_prefix`/`release` 仍消费 `Req`，断言在 RequestState 上失效）。

- [ ] **Step 3: Write minimal implementation**

**core.py**：`Batch.reqs` 注解改 `List[RequestState]`；`Batch.padded_reqs` 同理。保留 `SamplingParams`/`Context` 等。**`Req` dataclass 本任务保留**——`engine.dummy_req` 仍是 `Req`（T5 迁移 dummy 后才删）。

**cache.py**：

```python
from minisgl.core import Phase, RequestState

    def match_req(self, req: RequestState) -> MatchResult:
        input_len = req.input_len
        assert input_len > 0, "Input length must be greater than 0."
        return self.prefix_cache.match_prefix(req.input_ids[: input_len - 1])

    def share_prefix(self, req: RequestState) -> None:
        """prefill 完成后：已算前缀入树、去重、挂新 handle 并锁住（保留尾部私有槽位）。"""
        self._insert_shared_prefix(req, finished=False)

    def release(self, req: RequestState) -> None:
        """请求结束/中止：前缀入树、去重、释放尾部私有槽位（无 lock）。"""
        self._insert_shared_prefix(req, finished=True)

    def _insert_shared_prefix(self, req: RequestState, *, finished: bool) -> None:
        # ...（六区间注释保持）...
        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.view.cache_handle
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        self.unlock(old_handle)
        self._free(page_indices[old_handle.cached_len : cached_len])
        if finished:
            self._free(page_indices[new_handle.cached_len :])
        else:
            req.view.cache_handle = new_handle
            self.lock(new_handle)
```

（`allocate_paged` 不变——`req.table_idx` 现在是属性。）

**prefill.py**：删 `ChunkedReq`；`PrefillManager` 重写为 RequestState 状态机：

```python
@dataclass
class PrefillManager:
    cache_manager: CacheManager
    token_pool_manager: TokenPoolManager
    decode_manager: DecodeManager
    batch_view: BatchView
    pending_list: List[RequestState] = field(default_factory=list)

    def add_one_req(self, req: UserMsg) -> None:
        self.pending_list.append(
            RequestState(
                uid=req.uid,
                tokens=req.input_ids,
                sampling_params=req.sampling_params,
                output_len=req.sampling_params.max_tokens,
            )
        )

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        if len(self.pending_list) == 0:
            return None
        token_budget = prefill_budget
        reserved_size = self.decode_manager.inflight_tokens
        reqs: List[RequestState] = []
        chunked_list: List[RequestState] = []
        for state in self.pending_list:
            admitted = self._try_admit_or_resume(state, token_budget, reserved_size)
            if admitted is None:
                break
            token_budget -= admitted.extend_len
            reserved_size += admitted.budget + admitted.output_len
            if admitted.chunked:
                chunked_list.append(admitted)
            reqs.append(admitted)
        if len(reqs) == 0:
            return None
        self.pending_list = chunked_list + self.pending_list[len(reqs):]
        return Batch(reqs=reqs, phase="prefill")

    def _try_admit_or_resume(
        self, state: RequestState, token_budget: int, reserved_size: int
    ) -> RequestState | None:
        if token_budget <= 0:
            return None
        if state.phase == Phase.PENDING:
            return self._admit(state, token_budget, reserved_size)
        return self._resume_chunk(state, token_budget)

    def _admit(self, state, token_budget, reserved_size) -> RequestState | None:
        if self.token_pool_manager.available_rows == 0:
            return None
        handle = self.cache_manager.match_req(state).cuda_handle
        cached_len = handle.cached_len
        extend_len = state.input_len - cached_len
        estimated_len = extend_len + state.output_len
        if estimated_len + reserved_size > self.cache_manager.available_size:
            return None
        self.cache_manager.lock(handle)
        if estimated_len + reserved_size > self.cache_manager.available_size:
            self.cache_manager.unlock(handle)
            return None
        row = self.token_pool_manager.allocate_row()
        if cached_len > 0:  # NOTE: set the cached part
            self.token_pool_manager.write_token_slice(row, 0, state.tokens[:cached_len])
            self.cache_manager.write_page_slice(row, 0, handle.get_matched_indices())
        state.view = ReqView(row, handle, self.batch_view.page_table,
                             self.batch_view.token_pool, self.batch_view.page_size)
        return self._write_chunk(state, cached_len, token_budget)

    def _resume_chunk(self, state, token_budget) -> RequestState | None:
        return self._write_chunk(state, state.cached_len, token_budget)

    def _write_chunk(self, state, cached_len, token_budget) -> RequestState | None:
        remain_len = state.input_len - cached_len
        chunk_size = min(token_budget, remain_len)
        state.phase = Phase.PREFILL
        state.chunked = chunk_size < remain_len
        state.cached_len = cached_len
        state.device_len = cached_len + chunk_size
        # NOTE: update the tokens ids only; new pages will be allocated in the scheduler
        _slice = slice(cached_len, cached_len + chunk_size)
        self.token_pool_manager.write_token_slice(state.table_idx, cached_len, state.tokens[_slice])
        return state

    def abort_req(self, uid: int) -> RequestState | None:
        for i, state in enumerate(self.pending_list):
            if state.uid == uid:
                self.pending_list.pop(i)
                return state if state.view is not None else None
        return None

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0
```

删除 `PrefillAdder`、`ChunkedReq`；import 删 `Req`，补 `Phase, RequestState`。

**decode.py**：

```python
from minisgl.core import Batch, Phase, RequestState

@dataclass
class DecodeManager:
    page_size: int
    running_reqs: Set[RequestState] = field(default_factory=set)

    def filter_reqs(self, reqs: Iterable[RequestState]) -> None:
        # phase 迁移：prefill 完成（budget<=0）→ DECODE；decode 耗尽 remain_len 自动被筛除
        for req in reqs:
            if req.phase == Phase.PREFILL and req.budget <= 0:
                req.phase = Phase.DECODE
        union = self.running_reqs.union(reqs)
        self.running_reqs = {req for req in union if req.phase == Phase.DECODE and req.can_decode}

    def remove_req(self, req: RequestState) -> None:
        self.running_reqs.discard(req)

    def abort_req(self, uid: int) -> RequestState | None:
        for req in self.running_reqs:
            if req.uid == uid:
                self.running_reqs.remove(req)
                return req
        return None

    @property
    def inflight_tokens(self) -> int:
        tokens_reserved = (self.page_size - 1) * len(self.running_reqs)  # 1 page reserved
        return sum(req.remain_len for req in self.running_reqs) + tokens_reserved
```

**scheduler.py**：

1) `_forward`：

```python
    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch, sample_args, input_mapping, output_mapping = forward_input
        batch.input_ids = self.batch_view.input_ids(input_mapping)
        forward_output = self.engine.forward_batch(batch, sample_args)
        self.token_pool_manager.write_tokens(output_mapping, forward_output.next_tokens_gpu)
        for req in batch.reqs:  # 边界推进每轮恰好一次，先于下一轮 _prepare_batch
            req.advance()
        self.decode_manager.filter_reqs(batch.reqs)
        return forward_output
```

2) `_process_last_data`：`if isinstance(req, ChunkedReq): continue` → `if req.phase == Phase.PREFILL: continue`（import 删 `ChunkedReq`）。`new_finished_reqs: Set[Req]` → `Set[RequestState]`；`__init__` 的 `self.finished_reqs: Set[Req]` → `Set[RequestState]`（两个集合现在存 RequestState，避免 T5 删 `Req` 后留下陈旧注解）。

3) `_free_req_resources`：

```python
    def _free_req_resources(self, req: RequestState) -> None:
        self.token_pool_manager.free_row(req.table_idx)
        self.cache_manager.release(req)
```

4) 顶部 import：`from minisgl.core import Batch, RequestState`（删 `Req`）；`.view import BatchView` 不变。

**engine.py**：`forward_batch` 删除：

```python
        for req in batch.reqs:
            req.complete_one()
```

（`RequestState` 的 `advance` 已在 scheduler._forward 驱动。）

**view.py**：删除 `KVView`（`row_*` 已由 `ReqView` 取代，`build_*`/`gather_*` 已由 `BatchView` 取代）；`BatchView` 的 `write_tuple` 中 `req.can_decode` 改用 `not req.chunked`（语义等价，见 Interfaces 说明）。

**utils.py**：删除整个文件（`PendingReq`/`ScheduleResult` 均无消费方）。

**tests/core/test_view.py**：`TestKVViewRows` 改基于 `ReqView`（见 T3 的 `TestViewMaterialization` 模式）；`_make_req` 改构造 RequestState；删 `TestPrefillWrite` 中 `batch.reqs[0].table_idx` 断言 → `batch.reqs[0].view.table_idx`。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/ -v`
Expected: PASS（含改写的 I1、U5、分配/缓存测试）。再冒烟：

Run: `python -c "import minisgl.scheduler.scheduler; import minisgl.engine.engine" 2>&1 | tail -1`
Expected: 无输出。

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/core.py python/minisgl/scheduler/prefill.py python/minisgl/scheduler/cache.py python/minisgl/scheduler/decode.py python/minisgl/scheduler/scheduler.py python/minisgl/scheduler/view.py python/minisgl/scheduler/utils.py python/minisgl/engine/engine.py tests/core/test_cache_req.py tests/core/test_view_integration.py tests/core/test_view.py tests/core/test_cache_allocate.py
git commit -m "refactor(view): switch scheduler/engine to RequestState, advance in _forward, phase transitions in filter_reqs"
```

---

### Task 5: 归属收拢——managers + view 移入 engine

**Files:**
- Move: `python/minisgl/scheduler/view.py` → `python/minisgl/engine/view.py`
- Move: `python/minisgl/scheduler/cache.py` → `python/minisgl/engine/cache.py`
- Move: `python/minisgl/scheduler/token_pool.py` → `python/minisgl/engine/token_pool.py`
- Modify: `python/minisgl/engine/engine.py`（构造 `token_pool_manager`/`cache_manager`/`batch_view`/`dummy_req(RequestState)`）
- Modify: `python/minisgl/engine/config.py`（`cache_type` 上收为 EngineConfig 字段）
- Modify: `python/minisgl/scheduler/scheduler.py`（引用 `self.engine.*`）
- Modify: `python/minisgl/scheduler/prefill.py`（import 路径改 engine；`PrefillManager` 收 engine 对象）
- Modify: `python/minisgl/attention/fa.py`（函数内 import 改 `minisgl.engine.view`）
- Test: 改 `tests/core/*` 的 import 路径

**Interfaces:**
- Produces: `Engine` 暴露 `token_pool_manager`、`cache_manager`、`batch_view`；`engine.dummy_req` 为 RequestState（view 指向 dummy 行）；`SchedulerConfig.cache_type` 删除（EngineConfig 拥有）。
- Consumes: 全部 consumer 改从 `self.engine.*` 取。
- 导入约束：`engine/view.py` 只 import core/kvcache/utils/torch；`engine/cache.py`、`engine/token_pool.py` 同；`fa.py` 对 `engine.view` 的 import 保持函数内。

- [ ] **Step 1: Write the failing test**

`tests/core/test_token_pool.py`、`tests/core/test_cache_req.py`、`tests/core/test_cache_allocate.py`、`tests/core/test_view.py`、`tests/core/test_view_integration.py` 顶部 import 改：

```python
from minisgl.engine.cache import CacheManager
from minisgl.engine.token_pool import TokenPoolManager
from minisgl.engine.view import BatchView, ReqView, gather_attn_pieces, page_to_slot, slot_to_page
```

（并把 `minisgl.scheduler.cache` / `scheduler.view` / `scheduler.token_pool` 的 import 全部替换。）

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_token_pool.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'minisgl.engine.token_pool'`。

- [ ] **Step 3: Write minimal implementation**

1) `git mv` 三个文件：

```bash
git mv python/minisgl/scheduler/view.py python/minisgl/engine/view.py
git mv python/minisgl/scheduler/cache.py python/minisgl/engine/cache.py
git mv python/minisgl/scheduler/token_pool.py python/minisgl/engine/token_pool.py
```

2) `engine/view.py` 内部：`BatchView`/`ReqView`/模块函数不动（模块级 import 仅 core/kvcache/utils/torch）。`engine/cache.py`、`engine/token_pool.py` 同理（各自 import 改为 `from .view import ...` / `from minisgl.core import ...`）。

3) `engine/engine.py` 在 `page_table` 创建后、attention backend 初始化前插入：

```python
        # ======================= KV 资源管理器（engine 拥有） ========================
        self.token_pool_manager = TokenPoolManager(config.max_running_req, self.page_table)
        self.cache_manager = CacheManager(
            self.num_pages, config.page_size, self.page_table, config.cache_type
        )
        self.batch_view = BatchView(
            self.page_table,
            self.token_pool_manager.token_pool,
            config.page_size,
            kv_cache=self.kv_cache,
        )
```

（import：`from .cache import CacheManager`、`from .token_pool import TokenPoolManager`、`from .view import BatchView`。）

4) `engine/engine.py` 的 `dummy_req`：

```python
        self.dummy_req = RequestState(
            uid=-1,
            tokens=torch.tensor([0], dtype=torch.int32, device="cpu"),
            sampling_params=None,  # type: ignore
            output_len=1,
            phase=Phase.DECODE,
            device_len=1,
            max_device_len=1,
            view=ReqView(
                config.max_running_req,
                None,
                self.page_table,
                self.token_pool_manager.token_pool,
                config.page_size,
            ),
        )
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page
```

5) `engine/config.py`：`EngineConfig` 加 `cache_type: str = "radix"`；`SchedulerConfig` 删 `cache_type` 字段。

6) `scheduler/scheduler.py` `__init__` 删除本地构造，改引用 engine 对象：

```python
        self.cache_manager = self.engine.cache_manager
        self.token_pool_manager = self.engine.token_pool_manager
        self.batch_view = self.engine.batch_view
        self.decode_manager = DecodeManager(config.page_size)
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.token_pool_manager, self.decode_manager, self.batch_view
        )
```

（删 `.cache import CacheManager`、`.token_pool import TokenPoolManager`、`.view import BatchView` 的本地 import。）

7) `scheduler/prefill.py` import：`from .view import ...` → `from minisgl.engine.view import BatchView`；`TYPE_CHECKING` 块内 `.cache`/`.token_pool` → `minisgl.engine.cache`/`minisgl.engine.token_pool`。

8) `attention/fa.py`：`from minisgl.scheduler.view import gather_attn_pieces` → `from minisgl.engine.view import gather_attn_pieces`。

9) `engine/engine.py` import：`from minisgl.core import Batch, Context, Req, set_global_ctx` → `from minisgl.core import Batch, Context, Phase, RequestState, set_global_ctx`；`from .view import BatchView` 补 `ReqView`（`BatchView, ReqView`）。

10) 删除 `python/minisgl/core.py` 的 `Req` dataclass——此时唯一消费方 `engine.dummy_req` 已迁移到 RequestState，测试全用 RequestState。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/ -v`
Expected: PASS。再冒烟导入（确认无环）：

Run: `python -c "import minisgl.scheduler.scheduler; import minisgl.engine.engine; import minisgl.attention.fa" 2>&1 | tail -1`
Expected: 无输出。

- [ ] **Step 5: Commit**

```bash
git add -A python/minisgl/engine/view.py python/minisgl/engine/cache.py python/minisgl/engine/token_pool.py python/minisgl/engine/engine.py python/minisgl/engine/config.py python/minisgl/scheduler/scheduler.py python/minisgl/scheduler/prefill.py python/minisgl/attention/fa.py python/minisgl/core.py tests/core/
git commit -m "refactor(view): move managers + views under engine ownership"
```

---

### Task 6: 编排净化——engine.prepare_batch，scheduler 只指挥

**Files:**
- Modify: `python/minisgl/engine/engine.py`（加 `prepare_batch(batch) -> ForwardInput`）
- Modify: `python/minisgl/scheduler/scheduler.py`（`_prepare_batch` 委托 engine；`_forward` 走 engine 高层命令）

**Interfaces:**
- Produces: `Engine.prepare_batch(batch) -> ForwardInput`（pad_batch + allocate_paged + BatchView 派生 + prepare_metadata + sampler.prepare）。
- Consumes: `Engine.forward_batch`、`Engine.token_pool_manager.write_tokens`。
- 目标：scheduler 不再裸调 `view.build_*/gather_*` / `cache_manager.allocate_paged`。

- [ ] **Step 1: Write the failing test**

本任务为编排重构（无新行为）。验证手段 = 存量测试全绿 + 断言 scheduler 不再裸调旧接口。在 `tests/core/test_view_integration.py` 末尾追加契约测试：

```python
def test_scheduler_no_bare_view_calls():
    import inspect
    import minisgl.scheduler.scheduler as sched

    src = inspect.getsource(sched.Scheduler._prepare_batch) + inspect.getsource(sched.Scheduler._forward)
    for forbidden in (".view.build_", ".batch_view.positions", ".cache_manager.allocate_paged"):
        assert forbidden not in src, f"scheduler 仍裸调 {forbidden}"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_view_integration.py::test_scheduler_no_bare_view_calls -v`
Expected: FAIL（当前 `_prepare_batch` 仍裸调 `batch_view.positions` 与 `cache_manager.allocate_paged`）。

- [ ] **Step 3: Write minimal implementation**

`engine/engine.py` 加：

```python
    def prepare_batch(self, batch: Batch) -> "ForwardInput":
        """engine 拥有的批级装配：pad + 分配 + BatchView 派生 + 元数据 + 采样参数。"""
        self.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.reqs)
        batch.positions = self.batch_view.positions(batch, self.device)
        input_mapping = self.batch_view.input_tuple(batch, self.device)
        write_mapping = self.batch_view.write_tuple(batch, self.device)
        batch.out_loc = self.batch_view.out_loc(input_mapping)
        batch.input_ids = self.batch_view.input_ids(input_mapping)  # 原 scheduler._forward 的 gather 收进 engine
        self.ctx.attn_backend.prepare_metadata(batch)
        return ForwardInput(
            batch=batch,
            sample_args=self.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )
```

`ForwardInput` 移到 `engine/engine.py` 导出（或保留在 scheduler.py 由 engine 引用——推荐：把 `ForwardInput` 移到 `engine/engine.py`，scheduler 从 engine 导入）。

`scheduler/scheduler.py`：

```python
    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        return self.engine.prepare_batch(batch)

    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch, sample_args, input_mapping, output_mapping = forward_input
        forward_output = self.engine.forward_batch(batch, sample_args)
        self.engine.token_pool_manager.write_tokens(output_mapping, forward_output.next_tokens_gpu)
        for req in batch.reqs:
            req.advance()
        self.decode_manager.filter_reqs(batch.reqs)
        return forward_output
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/ -v`
Expected: PASS（含契约测试）。

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/engine/engine.py python/minisgl/scheduler/scheduler.py tests/core/test_view_integration.py
git commit -m "refactor(view): orchestrate batch preparation inside Engine.prepare_batch"
```

---

### Task 7: 收尾——死代码扫描 + 全量回归 + 覆盖检查 + GPU e2e golden

**Files:**
- Modify: 视 grep 结果而定（预期无源码改动，仅确认）。

**Interfaces:**
- 无。验证 `Req` / `PendingReq` / `ChunkedReq` / `KVView` / `TableManager` / `complete_one` / 旧 `view.write_*` / `build_*` / `gather_*` 无残留。

- [ ] **Step 1: 死代码扫描**

```bash
grep -rn "TableManager\|KVView\|ChunkedReq\|PendingReq\|complete_one\|scheduler.view\|scheduler.cache\|scheduler.token_pool\|_make_positions\|write_token_slice\|build_positions" python/minisgl tests || echo "CLEAN"
```

Expected: `CLEAN`（或无输出）。若命中，删除对应残留（注意 `TokenPoolManager.write_token_slice` 是新的合法方法，排除它；`BatchView.positions` 是新的合法方法，排除它）。

- [ ] **Step 2: 全量 CPU 回归**

```bash
python -m pytest tests/core/ -v 2>&1 | tail -20
```

Expected: 全部 PASS。

- [ ] **Step 3: 覆盖检查**

```bash
python -m pytest tests/core/ --cov=minisgl.engine.view --cov=minisgl.engine.cache --cov=minisgl.engine.token_pool --cov=minisgl.core -v 2>&1 | tail -20
```

Expected: view.py / token_pool.py 覆盖率接近满；cache.py 新分支（share_prefix/release 消费 RequestState）被 U5 覆盖。

- [ ] **Step 4: GPU e2e 等价性（I2/I3/I4）**

前置：重构前已留存 golden（若未留存，先在 T1 之前跑一次留存）：

```bash
python test_pp_inference.py 2>&1 | tee /tmp/kvview_pre_refactor.log
python test_pp_server.py 2>&1 | tee /tmp/kvview_server_pre_refactor.log
```

重构后重跑并比对：

```bash
python test_pp_inference.py 2>&1 | tee /tmp/kvview_post_refactor.log
python test_pp_server.py 2>&1 | tee /tmp/kvview_server_post_refactor.log
```

Expected: 与重构前逐 token 一致（greedy 确定性，`torch.manual_seed(42)`）。再跑前缀共享 + chunked 专项（参照 phase 1 的 T9 Step 3 一次性脚本），断言 `OK` 且输出一致。

- [ ] **Step 5: 确认无回归提交**

```bash
git status --short
git log --oneline -10
```

Expected: 工作区干净；log 显示 T1-T6 的提交链。整支 review 通过后走 `superpowers:finishing-a-development-branch` 合入。

---

## 自审记录（写作时执行）

- **Spec 覆盖**：
  - §2.1 ReqView 纯投影 → T3（U1/`TestViewMaterialization`）。
  - §2.2 BatchView 纯派生 → T2（U2）。
  - §2.3 CacheManager（cache 相关，消费请求边界）→ T4（share_prefix/release 读 `req.cached_len`）。
  - §2.4 TokenPoolManager（cache 无关）→ T1（U3）。
  - §2.5 RequestState 状态机 → T3/T4（U5）。
  - §2.6 物化时机 + view⇔handle⇔row 同生共死 → T3/T4（U6；准入时 allocate_row + 建 view，结束 release + free_row）。
  - §2.7 advance 调用点 → T4（scheduler._forward；engine.forward_batch 删 complete_one）。
  - §3 迁移地图全部行 → T1-T6 逐项落实。
  - §4 T1-T7 分期 → T1-T7（本计划 T1=spec T1、T2=spec T2、T3=spec T3 前半、T4=spec T3 后半+T4、T5=spec T5、T6=spec T6、T7=spec T7）。
  - §6.2 U1-U6 → T1（U3）、T2（U2）、T3（U1/U5/U6）、T4（U5 集成）。§6.3 I1-I5 → T4（I1 改写）+T7（GPU golden）。
  - §6.1 因子矩阵（未物化/已物化、行池压力、advance 每轮一次）→ U5/U6/T4（`_forward` 循环）+ T7（契约测试）。
- **占位符扫描**：无 TBD/TODO/“类似 Task N”；所有代码步骤含完整代码。T7 Step 1 的“视 grep 而定”是删除动作本身，非占位。
- **类型/签名一致性**：
  - `TokenPoolManager(max_running_reqs, page_table)` 与 `allocate_row/free_row/available_rows/write_token_slice/write_tokens` 在 T1 定义、T4-T6 使用一致。
  - `BatchView(page_table, token_pool, page_size, kv_cache=None)` 与 `positions/input_tuple/write_tuple/out_loc/input_ids` 在 T2 定义、T4-T6 使用一致。
  - `RequestState(uid, tokens, sampling_params, output_len, *, ...)` 与 `budget/advance/can_decode/table_idx` 在 T3 定义、T4 全链路使用一致。
  - `ReqView(table_idx, cache_handle, page_table, token_pool, page_size, kv_cache=None)` 在 T3 定义、T4/T5 使用一致。
  - `PrefillManager(cache_manager, token_pool_manager, decode_manager, batch_view)` 构造顺序 T1→T4→T6 保持一致。
  - `write_tuple` 中 `not req.chunked`（T4）等价原 `ChunkedReq.can_decode == False`，与 `can_decode = phase==DECODE and remain_len>0`（T3）不冲突——写位置判定用 chunked，finished 判定用 can_decode。
  - `DecodeManager.filter_reqs(reqs)` 的 PREFILL→DECODE 迁移（T4）依赖 `budget` 属性（T3），一致。

### 复核修正（dispatch 前，对照源码逐文件核对）

- **T1 prefill.py**：`_try_allocate_one` 共有**三处** view 写入（两处 `write_token_slice` + 一处 `write_page_slice`@prefill.py:63），`write_page_slice` 需改走 `cache_manager.write_page_slice`——原文只列了两处 token 写，已补。
- **T1 test_view.py**：删除 `TestKVViewRows.test_write_token_and_page_slice` 与 `TestGatherWrite.test_write_tokens`（写动词已从 KVView 删除，覆盖由 `test_token_pool.py` 承接）。
- **T1 test_view_integration.py:58**：`view.write_tokens(write_tuple, out_ids)` → `tpm.write_tokens(...)`（T1 起 KVView 无 `write_tokens`）。
- **T2 test_view_integration.py**：KVView 删 `build_*`/`gather_*` 后，I1 的 `view.build_positions/build_input_tuple/build_write_tuple/gather_input_ids/gather_out_loc` 改走 `batch_view.positions/input_tuple/write_tuple/input_ids/out_loc`（`row_slots` 保留到 T4）。
- **T3 test_advance_invariant**：推进 4 轮而非 5 轮——`max_device_len=14`，第 5 轮会把 `device_len` 推到 15 破坏 `device_len ≤ max_device_len` 不变量（真实流程中 `filter_reqs` 会在 remain_len=0 时移除请求）。
- **T4/T5 Req 删除时机**：`Req` 不能在本任务删——`engine.dummy_req` 仍是 `Req`（其 RequestState 迁移在 T5）。改为 T4 保留 `Req`、T5 迁完 dummy 后删。
- **T4 test_cache_allocate.py**：`_make_req_for_allocate` 改用 RequestState（`table_idx` 走 `ReqView`，补了具体代码）。
- **T4 scheduler.py**：`finished_reqs`/`new_finished_reqs` 注解 `Set[Req]` → `Set[RequestState]`（防 T5 删 `Req` 后留陈旧注解）。
- **T6 engine.prepare_batch**：`batch.input_ids` 的 gather 原在 `scheduler._forward`，T6 后挪进 `prepare_batch`——已并入代码块（原文字说明与代码块不一致）。
- **T2 scheduler.py __init__**：`self.view` → `self.batch_view` 时 `PrefillManager(...)` 第 4 个参数 `self.view` → `self.batch_view`（scheduler.py:71-73，属性改名后必须同步，否则 AttributeError）。

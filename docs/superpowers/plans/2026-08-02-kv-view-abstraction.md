# KV 视图抽象重构 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把分散在 `page_table` / `token_pool` / `kv_cache` 三结构里的"请求占用缓存"状态收拢为「主视图 `<req, list<slot>>` + 3 辅视图」的统一抽象，行为完全等价、逐步迁移。

**Architecture:** 采用分期策略 A（增量薄层）：新建 `scheduler/view.py`（纯函数 + `KVView` 门面），先以零行为变化落地并配齐 CPU 单测；再逐个把消费者（cache 分配、scheduler 聚散、prefill 写入、fa 元数据、cache_req 生命周期）迁移到视图接口；每个迁移点独立可测，现有测试全程保持绿色。最终用 CPU 集成驱动 + GPU dummy 端到端验证等价性。

**Tech Stack:** Python / PyTorch / pytest（CPU 单测用 tvm-ffi 的 radix CPU kernel 与纯 torch 的 `store_cache`，无需 GPU）。

## Global Constraints

- 纯重构：不改变调度语义、KV 缓存布局、不引入新 kernel；每个阶段现有测试必须全绿。
- 新增代码必须与现有约定一致：CPU 单测沿用 `tests/conftest.py::_reset_tp_info` 与 `test_cache_allocate.py::reset_global_ctx` fixture 模式。
- `fa.py` 对 `scheduler.view` 的导入**必须放函数内**（`scheduler/__init__` 会先拉入 scheduler.py→engine→attention，模块级导入会成环）。
- `view.py` 模块级只允许 import `minisgl.utils` / `minisgl.core` / `torch`（不 import scheduler/attention/engine，避免环）。
- 目标分支 `feat/pp-int4`，每次 commit 只包含当次任务的测试 + 源码。
- 提交信息遵循仓库前缀风格：`test(view): ...` / `refactor(view): ...` / `feat(view): ...`。

## 文件结构

| 文件 | 职责 | 创建/修改 |
|---|---|---|
| `python/minisgl/scheduler/view.py` | 模块级纯函数（slot↔page、write_page_table、gather_attn_pieces）+ `KVView` 门面（row 切片、gather/write、batch 构造） | 创建（T1/T2/T6） |
| `tests/core/test_view.py` | U1 算术转换、U2 聚合/构造/metadata 分支 | 创建（T1/T2/T6） |
| `python/minisgl/scheduler/cache.py` | `allocate_paged` 改用视图函数；`cache_req` 拆 `share_prefix`/`release` | 修改（T3/T7） |
| `tests/core/test_cache_allocate.py` | 补充 U4（新接口下的分配一致性） | 修改（T3） |
| `python/minisgl/scheduler/scheduler.py` | 挂 `self.view`；`_forward`/`_prepare_batch` 走视图；删 `_make_*` | 修改（T4） |
| `python/minisgl/scheduler/prefill.py` | `PrefillManager`/`PrefillAdder` 挂 view；token/page 写入走视图 | 修改（T5） |
| `python/minisgl/attention/fa.py` | `prepare_metadata` 改为消费 `gather_attn_pieces` | 修改（T6） |
| `tests/core/test_cache_req.py` | U5 六区间（share_prefix/release） | 创建（T7） |
| `tests/core/test_view_integration.py` | I1 CPU 进程内集成驱动 | 创建（T8） |
| 现有 GPU 端到端测试 | I2/I3/I4 前后等价验证 | 运行（T9） |

---

### Task 1: 视图层落地（算术转换 + 切片 + 聚散）+ U1/U2 测试

**Files:**
- Create: `python/minisgl/scheduler/view.py`
- Create: `tests/core/test_view.py`

**Interfaces:**
- Produces: 模块级函数 `slot_to_page(slots, page_size) -> Tensor`、`page_to_slot(pages, page_size) -> Tensor`、`write_page_table(page_table, allocated, allocation_info, page_size) -> None`；类 `KVView(page_table, token_pool, page_size, kv_cache=None)`，方法 `row_slots/row_tokens/row_pages/write_token_slice/write_page_slice/gather_input_ids/gather_out_loc/write_tokens`；`Indice2D = Tuple[Tensor, Tensor]`。
- Consumes: `minisgl.utils.div_ceil`（仅在 write_page_table 用不到的存量语义，本任务 view.py 不需要 div_ceil，为 P1 的 `write_page_table` 保留 import 时注意）。

- [ ] **Step 1: Write the failing test**

创建 `tests/core/test_view.py`：

```python
from __future__ import annotations

import torch

import minisgl.core as core
from minisgl.kvcache.naive_cache import NaiveCacheHandle
from minisgl.scheduler.view import KVView, page_to_slot, slot_to_page


def _make_view(page_size: int, max_rows: int = 4, max_seq: int = 16) -> KVView:
    page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    token_pool = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    return KVView(page_table, token_pool, page_size)


def _make_req(uid: int, input_ids: torch.Tensor, cached_len: int, output_len: int = 3,
              table_idx: int | None = None) -> core.Req:
    return core.Req(
        input_ids=input_ids,
        table_idx=table_idx if table_idx is not None else uid,
        cached_len=cached_len,
        output_len=output_len,
        uid=uid,
        sampling_params=core.SamplingParams(max_tokens=output_len),
        cache_handle=NaiveCacheHandle(),
    )


class TestSlotPageConversion:
    def test_slot_to_page_page_size_1(self):
        slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        assert torch.equal(slot_to_page(slots, 1), slots)

    def test_slot_to_page_page_size_4(self):
        slots = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
        assert torch.equal(slot_to_page(slots, 4), torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]))

    def test_page_to_slot_page_size_1_identity(self):
        pages = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        assert torch.equal(page_to_slot(pages, 1), pages)

    def test_page_to_slot_page_size_4_expand(self):
        pages = torch.tensor([0, 4, 8], dtype=torch.int32)
        assert torch.equal(
            page_to_slot(pages, 4),
            torch.arange(12, dtype=torch.int32),
        )

    def test_slot_page_roundtrip(self):
        page_size = 4
        slots = torch.arange(16, dtype=torch.int32)
        back = page_to_slot(slot_to_page(slots, page_size) * page_size, page_size)
        assert torch.equal(back, slots)


class TestKVViewRows:
    def test_row_slots_and_row_pages(self):
        view = _make_view(4, max_rows=2, max_seq=16)
        view.page_table[0, :8] = torch.arange(8, dtype=torch.int32)
        req = _make_req(0, torch.arange(9, dtype=torch.int32), cached_len=1)
        assert view.row_slots(req, 0, 8).tolist() == list(range(8))
        assert view.row_pages(req, 0, 8).tolist() == [0, 0, 0, 0, 1, 1, 1, 1]

    def test_write_token_and_page_slice(self):
        view = _make_view(1, max_rows=2, max_seq=8)
        view.write_token_slice(0, 1, torch.tensor([10, 11], dtype=torch.int32))
        view.write_page_slice(0, 1, torch.tensor([5, 6], dtype=torch.int32))
        assert view.token_pool[0, 1:3].tolist() == [10, 11]
        assert view.page_table[0, 1:3].tolist() == [5, 6]


class TestGatherWrite:
    def test_gather_input_ids_and_out_loc(self):
        view = _make_view(1, max_rows=2, max_seq=8)
        view.token_pool[0, :3] = torch.tensor([5, 6, 7], dtype=torch.int32)
        view.page_table[0, :3] = torch.tensor([0, 2, 4], dtype=torch.int32)
        mapping = torch.tensor([0, 0, 0], dtype=torch.int64)
        positions = torch.tensor([0, 1, 2], dtype=torch.int64)
        input_tuple = (mapping, positions)
        assert view.gather_input_ids(input_tuple).tolist() == [5, 6, 7]
        assert view.gather_out_loc(input_tuple).tolist() == [0, 2, 4]

    def test_write_tokens(self):
        view = _make_view(1, max_rows=2, max_seq=8)
        mapping = torch.tensor([0, 0], dtype=torch.int64)
        seq_lens = torch.tensor([4, 5], dtype=torch.int64)
        view.write_tokens((mapping, seq_lens), torch.tensor([100, 101], dtype=torch.int32))
        assert view.token_pool[0, 4].item() == 100
        assert view.token_pool[0, 5].item() == 101
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_view.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'minisgl.scheduler.view'`

- [ ] **Step 3: Write minimal implementation**

创建 `python/minisgl/scheduler/view.py`：

```python
"""KV 缓存视图抽象（approach A：薄层包裹现有张量）。

- 主视图: page_table 行 = <req, list<slot_index>>（扁平 slot 序号）
- 辅1:    token_pool 行 = 请求的 token id（与 radix 匹配 key 同源）
- 辅2:    slot // page_size = 页号
- 辅3:    kv_cache = 物理 KV 张量

模块级纯函数供 cache.py / fa.py 等无类实例处调用；KVView 是统一门面。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

if TYPE_CHECKING:
    from minisgl.core import Req
    from minisgl.kvcache import BaseKVCachePool

Indice2D = Tuple[torch.Tensor, torch.Tensor]


def slot_to_page(slots: torch.Tensor, page_size: int) -> torch.Tensor:
    return slots // page_size


def page_to_slot(pages: torch.Tensor, page_size: int) -> torch.Tensor:
    if page_size == 1:
        return pages
    offsets = torch.arange(page_size, device=pages.device, dtype=torch.int32)
    return (pages.unsqueeze(1) + offsets).flatten()


class KVView:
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

    # ---- 主视图 / 辅1 / 辅2 切片 ----
    def row_slots(self, req: Req, lo: int, hi: int) -> torch.Tensor:
        return self.page_table[req.table_idx, lo:hi]

    def row_tokens(self, req: Req, lo: int, hi: int) -> torch.Tensor:
        return self.token_pool[req.table_idx, lo:hi]

    def row_pages(self, req: Req, lo: int, hi: int) -> torch.Tensor:
        return slot_to_page(self.page_table[req.table_idx, lo:hi], self.page_size)

    # ---- 写入 ----
    def write_token_slice(self, table_idx: int, start: int, src: torch.Tensor) -> None:
        self.token_pool[table_idx, start : start + len(src)].copy_(
            src.pin_memory(), non_blocking=True
        )

    def write_page_slice(self, table_idx: int, start: int, slots: torch.Tensor) -> None:
        self.page_table[table_idx, start : start + len(slots)] = slots

    # ---- 批量聚散 ----
    def gather_input_ids(self, input_tuple: Indice2D) -> torch.Tensor:
        return self.token_pool[input_tuple]

    def gather_out_loc(self, input_tuple: Indice2D) -> torch.Tensor:
        return self.page_table[input_tuple]

    def write_tokens(self, write_tuple: Indice2D, tokens: torch.Tensor) -> None:
        self.token_pool[write_tuple] = tokens
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_view.py -v`
Expected: PASS（全部用例）

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/view.py tests/core/test_view.py
git commit -m "feat(view): add KVView facade with slot/page/token conversions and gather/write ops"
```

---

### Task 2: batch 构造器（positions / input_tuple / write_tuple）+ U2 测试

**Files:**
- Modify: `python/minisgl/scheduler/view.py`（给 `KVView` 加三个构造方法）
- Modify: `tests/core/test_view.py`（加 builder 测试）

**Interfaces:**
- Consumes: `KVView`（T1）、`core.Batch`、`core.Req`。
- Produces: `KVView.build_positions(batch, device) -> Tensor`、`KVView.build_input_tuple(batch, device) -> Indice2D`、`KVView.build_write_tuple(batch, device) -> Indice2D`。语义与 `scheduler._make_positions/_make_input_tuple/_make_write_tuple` 完全一致。

- [ ] **Step 1: Write the failing test**

追加到 `tests/core/test_view.py`：

```python
from minisgl.scheduler.prefill import ChunkedReq


def _make_batch(view: KVView, reqs, phase: str = "prefill") -> core.Batch:
    batch = core.Batch(reqs=reqs, phase=phase)
    batch.padded_reqs = reqs
    return batch


class TestBuilders:
    def test_build_positions_prefill(self):
        view = _make_view(1, max_rows=4, max_seq=16)
        req = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=1)
        pos = view.build_positions(_make_batch(view, [req]), torch.device("cpu"))
        assert pos.tolist() == [1, 2, 3, 4]

    def test_build_input_tuple_decode_fast_path(self):
        view = _make_view(1, max_rows=4, max_seq=16)
        reqs = [
            _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=4),
            _make_req(1, torch.arange(6, dtype=torch.int32), cached_len=5, table_idx=1),
        ]
        batch = _make_batch(view, reqs, phase="decode")
        batch.positions = view.build_positions(batch, torch.device("cpu"))
        mapping, positions = view.build_input_tuple(batch, torch.device("cpu"))
        assert mapping.tolist() == [0, 1]
        assert positions.tolist() == [4, 5]

    def test_build_write_tuple_chunked_uses_minus_one(self):
        view = _make_view(1, max_rows=4, max_seq=16)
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
        batch = _make_batch(view, [dec, chunked])
        mapping, seq_lens = view.build_write_tuple(batch, torch.device("cpu"))
        assert mapping.tolist() == [0, 1]
        assert seq_lens.tolist() == [5, -1]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_view.py::TestBuilders -v`
Expected: FAIL with `AttributeError: 'KVView' object has no attribute 'build_positions'`

- [ ] **Step 3: Write minimal implementation**

在 `python/minisgl/scheduler/view.py` 的 `KVView` 中追加（同时把模块级 import 补上 `List` 与 `TYPE_CHECKING` 下的 `Batch`）：

```python
    # ---- batch 构造（对应原 scheduler._make_*）----
    def build_positions(self, batch: Batch, device: torch.device) -> torch.Tensor:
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

    def build_input_tuple(self, batch: Batch, device: torch.device) -> Indice2D:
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

    def build_write_tuple(self, batch: Batch, device: torch.device) -> Indice2D:
        mapping_list = [req.table_idx for req in batch.reqs]
        mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)
        write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
        write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)
        return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)
```

并把文件头部 `from typing import TYPE_CHECKING, Tuple` 改为 `from typing import TYPE_CHECKING, List, Tuple`，`TYPE_CHECKING` 块内加 `from minisgl.core import Batch, Req`。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_view.py -v`
Expected: PASS（全部用例）

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/view.py tests/core/test_view.py
git commit -m "feat(view): add batch builder methods (positions/input/write tuples)"
```

---

### Task 3: 迁移缓存分配（allocate_paged 走视图函数）+ U4 测试

**Files:**
- Modify: `python/minisgl/scheduler/cache.py`（`allocate_paged` 改用 `page_to_slot` / `write_page_table`；删 `_page_to_token` 与 `_write_page_table`）
- Modify: `tests/core/test_cache_allocate.py`（补 U4 新接口一致性用例）

**Interfaces:**
- Consumes: `view.page_to_slot(pages, page_size)`、`view.write_page_table(page_table, allocated, allocation_info, page_size)`。
- Produces: `CacheManager.allocate_paged(reqs)` 行为等价；删除 `CacheManager._page_to_token`、`CacheManager._write_page_table`。
- 注意：`page_to_slot(pages, page_size)` 直接用 `pages.device` 取设备，与现 `_page_to_token` 用 `self.device` 等价（pages 就在 cache 设备上）。

- [ ] **Step 1: Write the failing test**

在 `tests/core/test_cache_allocate.py` 末尾追加（先证明删除旧私有方法后原测试应仍通过，这是删除驱动）：

```python
def test_allocate_uses_view_functions(page_size: int = 4, num_pages: int = 4):
    """allocate_paged 迁移后行为必须与旧 _write_page_table 一致。"""
    cm = _make_cache_manager(num_pages, page_size)
    reqs = [_make_req_for_allocate(cm, 0, cached_len=2, device_len=6)]
    cm.allocate_paged(reqs)
    row = cm.page_table[0, :6]
    # cached_len=2 起分配：页1 起，到 ceil(6/4)=2 页 → 2 页槽位（页对齐）
    assert len(row) == 6
    assert (row[2:6] % page_size == 0).all()
    assert not hasattr(cm, "_page_to_token")
    assert not hasattr(cm, "_write_page_table")
```

（`_make_req_for_allocate` 辅助函数：构造带 `table_idx` 的 `Req`，见 Step 3。）

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_cache_allocate.py -v`
Expected: 新用例 FAIL（`hasattr` 断言失败——旧方法还在），存量用例 PASS。

- [ ] **Step 3: Write minimal implementation**

修改 `python/minisgl/scheduler/cache.py`：

```python
from minisgl.utils import div_ceil

from .view import page_to_slot, write_page_table  # 新增 import
```

把 `allocate_paged` 改为：

```python
    def allocate_paged(self, reqs: List[Req]) -> None:
        needed_pages = 0
        allocation_info: List[Tuple[int, int, int]] = []
        for req in reqs:
            first_page = div_ceil(req.cached_len, self.page_size)
            last_page = div_ceil(req.device_len, self.page_size)
            if last_page > first_page:
                needed_pages += last_page - first_page
                allocation_info.append((req.table_idx, first_page, last_page))
        if needed_pages > 0:
            allocated = page_to_slot(self._allocate(needed_pages), self.page_size)
            write_page_table(self.page_table, allocated, allocation_info, self.page_size)
```

删除 `_page_to_token`（原 119-124 行）与 `_write_page_table`（原 127-146 行）两个方法/函数。

在 `tests/core/test_cache_allocate.py` 顶部追加辅助函数（Step 1 的用例引用它）：

```python
def _make_req_for_allocate(cm, uid: int, cached_len: int, device_len: int):
    input_ids = torch.arange(device_len, dtype=torch.int32)
    return core.Req(
        input_ids=input_ids,
        table_idx=uid,
        cached_len=cached_len,
        output_len=2,
        uid=uid,
        sampling_params=core.SamplingParams(max_tokens=2),
        cache_handle=cm.prefix_cache.match_prefix(input_ids[: cached_len - 1]).cuda_handle
        if cached_len > 1
        else cm.prefix_cache.match_prefix(torch.empty(0, dtype=torch.int32)).cuda_handle,
    )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_cache_allocate.py tests/core/test_view.py -v`
Expected: PASS（含全部存量用例）

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/cache.py tests/core/test_cache_allocate.py
git commit -m "refactor(view): route CacheManager.allocate_paged through view functions, drop _page_to_token/_write_page_table"
```

---

### Task 4: 迁移 Scheduler（挂 view，_forward/_prepare_batch 走视图）+ 删 _make_*

**Files:**
- Modify: `python/minisgl/scheduler/scheduler.py`

**Interfaces:**
- Consumes: `KVView`（T1/T2 的全部方法）。
- Produces: `Scheduler.view`；`_forward` 用 `view.gather_input_ids / view.write_tokens / view.gather_out_loc`；`_prepare_batch` 用 `view.build_positions / build_input_tuple / build_write_tuple`；删除模块函数 `_make_positions / _make_input_tuple / _make_write_tuple`。

- [ ] **Step 1: Write the failing test**

本任务没有新行为，验证手段 = 存量测试全绿 + 删除旧函数后无引用错误。先写一个"断言新路径被调用"的最小契约测试（防止未来回退到裸张量）：

在 `tests/core/test_view.py` 追加：

```python
def test_scheduler_module_no_longer_exports_make_helpers():
    import minisgl.scheduler.scheduler as sched
    assert not hasattr(sched, "_make_positions")
    assert not hasattr(sched, "_make_input_tuple")
    assert not hasattr(sched, "_make_write_tuple")
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_view.py::test_scheduler_module_no_longer_exports_make_helpers -v`
Expected: FAIL（三个 helper 还在）。

- [ ] **Step 3: Write minimal implementation**

修改 `python/minisgl/scheduler/scheduler.py`：

1) 顶部 import 改为：

```python
from .table import TableManager
from .view import KVView
```

2) `__init__` 中，在 `cache_manager` 构造之后、`prefill_manager` 构造之前插入：

```python
        self.view = KVView(
            self.engine.page_table,
            self.table_manager.token_pool,
            config.page_size,
            kv_cache=self.engine.kv_cache,
        )
```

3) `_prepare_batch` 改为：

```python
    def _prepare_batch(self, batch: Batch) -> ForwardInput:
        self.engine.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.reqs)
        batch.positions = self.view.build_positions(batch, self.device)
        input_mapping = self.view.build_input_tuple(batch, self.device)
        write_mapping = self.view.build_write_tuple(batch, self.device)
        batch.out_loc = self.view.gather_out_loc(input_mapping)
        self.engine.ctx.attn_backend.prepare_metadata(batch)
        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )
```

4) `_forward` 改为：

```python
    def _forward(self, forward_input: ForwardInput) -> ForwardOutput:
        batch, sample_args, input_mapping, output_mapping = forward_input
        batch.input_ids = self.view.gather_input_ids(input_mapping)
        forward_output = self.engine.forward_batch(batch, sample_args)
        self.view.write_tokens(output_mapping, forward_output.next_tokens_gpu)
        self.decode_manager.filter_reqs(forward_input.batch.reqs)
        return forward_output
```

5) 删除模块级 `_make_positions`（原 264-282）、`_make_input_tuple`（原 285-298）、`_make_write_tuple`（原 301-306）三个函数。

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_view.py -v`
Expected: PASS。然后跑一次轻量 CPU 冒烟（确认模块可导入、无 NameError）：

Run: `python -c "import minisgl.scheduler.scheduler" 2>&1 | tail -1`
Expected: 无输出（导入成功，不触发 CUDA，因为 Scheduler 只在实例化时建 Engine）。

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/scheduler.py tests/core/test_view.py
git commit -m "refactor(view): route Scheduler forward/prepare through KVView, drop _make_* helpers"
```

---

### Task 5: 迁移 prefill 写入（view 传入 PrefillManager/PrefillAdder）

**Files:**
- Modify: `python/minisgl/scheduler/prefill.py`
- Modify: `python/minisgl/scheduler/scheduler.py`（`PrefillManager` 构造传 view）

**Interfaces:**
- Consumes: `KVView.write_token_slice(table_idx, start, src)`、`KVView.write_page_slice(table_idx, start, slots)`（T1）。
- Produces: `PrefillManager(cache_manager, table_manager, decode_manager, view)`；`PrefillAdder` 增加 `view` 字段；`_try_allocate_one` / `_add_one_req` 的 token/page 写入改走视图。

- [ ] **Step 1: Write the failing test**

行为等价任务，验证 = 后续 T8 集成驱动 + 存量预填充测试。这里先加一个 prefill 写入正确性的 CPU 单测（复用 T8 会重复，故此处只测 `_add_one_req` 的 token 写入）：

在 `tests/core/test_view.py` 追加：

```python
import pytest
import minisgl.scheduler.cache as cache_mod


class TestPrefillWrite:
    @pytest.fixture(autouse=True)
    def _reset_ctx(self):
        old_ctx = core._GLOBAL_CTX
        core._GLOBAL_CTX = None
        yield
        core._GLOBAL_CTX = old_ctx

    def test_add_one_req_writes_token_slice_via_view(self):
        ctx = core.Context(page_size=1)
        core.set_global_ctx(ctx)
        page_table = torch.zeros((2, 16), dtype=torch.int32)
        table = TableManager(2, page_table)
        cm = CacheManager(8, 1, page_table, type="radix")
        view = KVView(page_table, table.token_pool, 1)
        decode = DecodeManager(1)
        prefill = PrefillManager(cm, table, decode, view)
        prefill.add_one_req(UserMsg(uid=0, input_ids=torch.arange(5, dtype=torch.int32),
                                    sampling_params=core.SamplingParams(max_tokens=3)))
        batch = prefill.schedule_next_batch(prefill_budget=8192)
        assert batch is not None
        # token_pool 第 0 行前 5 个 == 提示 token（由 _add_one_req 经 view.write_token_slice 写入）
        assert table.token_pool[0, :5].tolist() == [0, 1, 2, 3, 4]
```

所需 import：`from minisgl.scheduler.cache import CacheManager`、`from minisgl.scheduler.decode import DecodeManager`、`from minisgl.scheduler.prefill import PrefillManager`、`from minisgl.scheduler.table import TableManager`、`from minisgl.message import UserMsg`。

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_view.py::TestPrefillWrite -v`
Expected: FAIL（`PreﬁllManager.__init__` 不接受 `view` 参数）。

- [ ] **Step 3: Write minimal implementation**

修改 `python/minisgl/scheduler/prefill.py`：

1) `PrefillAdder` 加字段并替换两处写入：

```python
@dataclass
class PrefillAdder:
    token_budget: int
    reserved_size: int
    cache_manager: CacheManager
    table_manager: TableManager
    view: KVView
```

`_try_allocate_one` 中 `if cached_len > 0:` 块改为：

```python
        if cached_len > 0:  # NOTE: set the cached part
            self.view.write_token_slice(table_idx, 0, req.input_ids[:cached_len])
            self.view.write_page_slice(table_idx, 0, handle.get_matched_indices())
```

`_add_one_req` 中（原 79-81 行）：

```python
        # NOTE: update the tokens ids only; new pages will be allocated in the scheduler
        _slice = slice(cached_len, cached_len + chunk_size)
        self.view.write_token_slice(table_idx, cached_len, pending_req.input_ids[_slice])
```

2) `PrefillManager` 加字段并在 `schedule_next_batch` 里传入：

```python
@dataclass
class PrefillManager:
    cache_manager: CacheManager
    table_manager: TableManager
    decode_manager: DecodeManager
    view: KVView
    pending_list: List[PendingReq] = field(default_factory=list)
```

```python
        adder = PrefillAdder(
            token_budget=prefill_budget,
            reserved_size=self.decode_manager.inflight_tokens,
            cache_manager=self.cache_manager,
            table_manager=self.table_manager,
            view=self.view,
        )
```

3) import 补 `from .view import KVView`，`TYPE_CHECKING` 块内加 `from .view import KVView`（dataclass 注解用）。

修改 `python/minisgl/scheduler/scheduler.py` `__init__` 的 `PrefillManager` 构造：

```python
        self.prefill_manager = PrefillManager(
            self.cache_manager, self.table_manager, self.decode_manager, self.view
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_view.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/prefill.py python/minisgl/scheduler/scheduler.py tests/core/test_view.py
git commit -m "refactor(view): route prefill token/page writes through KVView"
```

---

### Task 6: 注意力元数据（gather_attn_pieces 进视图，fa 变薄适配器）+ U2 分支测试

**Files:**
- Modify: `python/minisgl/scheduler/view.py`（加 `AttnPieces` 与 `gather_attn_pieces`）
- Modify: `python/minisgl/attention/fa.py`（`prepare_metadata` 消费 pieces）
- Modify: `tests/core/test_view.py`（加 metadata 分支测试）

**Interfaces:**
- Produces: `gather_attn_pieces(reqs, page_table, page_size, device) -> AttnPieces`，其中 `AttnPieces = NamedTuple(cu_seqlens_q, cu_seqlens_k, cache_seqlens, max_seqlen_q, max_seqlen_k, page_table)`。三个 `cu_seqlens_q` 分支逻辑从 fa 迁入视图（max_seqlen_q==1 → arange；全零 cached_lens → cu_q=cu_k；否则 cumsum(seqlens_q)）。
- `fa.prepare_metadata` 变薄：只组装 `FAMetadata`。**导入必须函数内延迟**（防环）。

- [ ] **Step 1: Write the failing test**

追加到 `tests/core/test_view.py`：

```python
from minisgl.scheduler.view import gather_attn_pieces


class TestAttnPieces:
    def _setup(self):
        view = _make_view(2, max_rows=2, max_seq=16)
        view.page_table[0, :8] = torch.arange(8, dtype=torch.int32)
        return view

    def test_decode_max_seqlen_q_1_uses_arange(self):
        view = self._setup()
        req = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=4)  # extend_len == 1
        pieces = gather_attn_pieces([req], view.page_table, 2, torch.device("cpu"))
        assert pieces.max_seqlen_q == 1
        assert pieces.cu_seqlens_q.tolist() == [0, 1]
        assert pieces.cu_seqlens_k.tolist() == [0, 5]
        assert pieces.cache_seqlens.tolist() == [5]

    def test_prefill_no_cache_hit_cu_q_equals_cu_k(self):
        view = self._setup()
        req = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=0)
        pieces = gather_attn_pieces([req], view.page_table, 2, torch.device("cpu"))
        assert pieces.cu_seqlens_q.tolist() == pieces.cu_seqlens_k.tolist() == [0, 5]

    def test_prefill_partial_hit_page_table_sliced(self):
        view = self._setup()
        req = _make_req(0, torch.arange(7, dtype=torch.int32), cached_len=2)
        pieces = gather_attn_pieces([req], view.page_table, 2, torch.device("cpu"))
        assert pieces.cu_seqlens_q.tolist() == [0, 5]
        assert pieces.cu_seqlens_k.tolist() == [0, 7]
        # 原 fa: page_table[0, :7:2] = [0,2,4,6] 再 //2 = [0,1,2,3]
        assert pieces.page_table.tolist() == [[0, 1, 2, 3]]
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_view.py::TestAttnPieces -v`
Expected: FAIL with `ImportError`（`gather_attn_pieces` 未定义）。

- [ ] **Step 3: Write minimal implementation**

`python/minisgl/scheduler/view.py` 追加：

```python
class AttnPieces(NamedTuple):
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cache_seqlens: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    page_table: torch.Tensor


def gather_attn_pieces(
    reqs: List[Req],
    page_table: torch.Tensor,
    page_size: int,
    device: torch.device,
) -> AttnPieces:
    seqlens_q = [req.extend_len for req in reqs]
    seqlens_k = [req.device_len for req in reqs]
    cached_lens = [req.cached_len for req in reqs]
    max_seqlen_k = max(seqlens_k)
    max_seqlen_q = max(seqlens_q)
    CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
    cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS).to(device, non_blocking=True)
    cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0).to(
        device, non_blocking=True
    )
    if max_seqlen_q == 1:
        cu_seqlens_q = torch.arange(0, len(reqs) + 1, device=device, dtype=torch.int32)
    elif all(l == 0 for l in cached_lens):  # prefill with no cache hit
        cu_seqlens_q = cu_seqlens_k
    else:  # normal extend prefill, with partial cache hit
        cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0).to(
            device, non_blocking=True
        )
    new_page_table = torch.stack(
        [page_table[req.table_idx, : max_seqlen_k : page_size] for req in reqs]
    )
    if page_size > 1:
        new_page_table.div_(page_size, rounding_mode="floor")
    return AttnPieces(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cache_seqlens=cache_seqlens,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_table=new_page_table,
    )
```

头部 `from typing import ...` 改为 `from typing import TYPE_CHECKING, List, NamedTuple, Tuple`。

`python/minisgl/attention/fa.py` 的 `prepare_metadata` 改为（注意函数内延迟 import，防止 `scheduler/__init__` 成环）：

```python
    def prepare_metadata(self, batch: Batch) -> None:
        from minisgl.scheduler.view import gather_attn_pieces

        reqs = batch.padded_reqs
        pieces = gather_attn_pieces(
            reqs, get_global_ctx().page_table, self.page_size, self.kvcache.device
        )
        batch.attn_metadata = FAMetadata(
            cu_seqlens_k=pieces.cu_seqlens_k,
            cu_seqlens_q=pieces.cu_seqlens_q,
            cache_seqlens=pieces.cache_seqlens,
            max_seqlen_k=pieces.max_seqlen_k,
            max_seqlen_q=pieces.max_seqlen_q,
            page_table=pieces.page_table,
        )
```

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_view.py -v`
Expected: PASS。再冒烟导入：

Run: `python -c "import minisgl.attention.fa" 2>&1 | tail -1`
Expected: 无输出。

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/view.py python/minisgl/attention/fa.py tests/core/test_view.py
git commit -m "refactor(view): move attention metadata derivation into gather_attn_pieces"
```

---

### Task 7: 拆 cache_req → share_prefix / release + U5 六区间测试

**Files:**
- Modify: `python/minisgl/scheduler/cache.py`
- Modify: `python/minisgl/scheduler/scheduler.py`（两个调用点改新方法名）
- Create: `tests/core/test_cache_req.py`（U5）

**Interfaces:**
- Consumes: `CacheManager.prefix_cache`、`Req.cache_handle`。
- Produces: `CacheManager.share_prefix(req)`（prefill 完成、运行中：入树+去重+换 handle+lock）、`CacheManager.release(req)`（请求结束：入树+去重+释放尾部+unlock），内部共用一个 `_insert_shared_prefix(req, *, finished)`；删除 `cache_req`。
- 语义：`share_prefix(req)` == 旧 `cache_req(req, finished=False)`；`release(req)` == 旧 `cache_req(req, finished=True)`。

- [ ] **Step 1: Write the failing test**

创建 `tests/core/test_cache_req.py`：

```python
"""U5: share_prefix / release 六区间行为。"""

from __future__ import annotations

import pytest
import torch

import minisgl.core as core
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.utils import PendingReq


@pytest.fixture(autouse=True)
def reset_global_ctx():
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _make_cm(page_size: int, num_pages: int = 8, max_rows: int = 2, max_seq: int = 16):
    ctx = core.Context(page_size=page_size)
    core.set_global_ctx(ctx)
    page_table = torch.full((max_rows, max_seq), -1, dtype=torch.int32)
    return CacheManager(num_pages, page_size, page_table, type="radix"), page_table


def _make_req(cm, uid, input_ids, cached_len, output_len=2):
    sampling = core.SamplingParams(max_tokens=output_len)
    handle = cm.match_req(PendingReq(uid, input_ids, sampling)).cuda_handle
    return core.Req(
        input_ids=input_ids,
        table_idx=uid,
        cached_len=cached_len,
        output_len=output_len,
        uid=uid,
        sampling_params=sampling,
        cache_handle=handle,
    )


class TestSharePrefixRunning:
    def test_rehandle_and_lock(self):
        cm, page_table = _make_cm(page_size=1)
        req = _make_req(cm, 0, torch.arange(5, dtype=torch.int32), cached_len=4)
        page_table[0, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        old_handle = req.cache_handle
        cm.share_prefix(req)
        assert req.cache_handle is not old_handle
        assert cm.prefix_cache.size_info.protected_size == 4  # 新 handle 被锁

    def test_frees_duplicate_slots(self):
        cm, page_table = _make_cm(page_size=1)
        req = _make_req(cm, 0, torch.arange(5, dtype=torch.int32), cached_len=4)
        page_table[0, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        # 另一请求已缓存同一 4-token 前缀 → [0,1,2,3] 是重复槽位
        cm.prefix_cache.insert_prefix(
            torch.arange(4, dtype=torch.int32),
            torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        )
        before = len(cm.free_slots)
        cm.share_prefix(req)
        assert len(cm.free_slots) == before + 4  # 重复槽位被释放


class TestReleaseFinished:
    def test_frees_tail_and_makes_evictable(self):
        cm, page_table = _make_cm(page_size=2)
        req = _make_req(cm, 0, torch.arange(6, dtype=torch.int32), cached_len=5)
        page_table[0, :5] = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
        before = len(cm.free_slots)
        cm.release(req)
        # insert_len = align_down(5, 2) = 4；尾部 [4] 释放
        assert len(cm.free_slots) == before + 1
        assert cm.prefix_cache.size_info.evictable_size == 4
        assert cm.prefix_cache.size_info.protected_size == 0

    def test_release_then_integrity(self):
        cm, page_table = _make_cm(page_size=2, num_pages=8)
        req = _make_req(cm, 0, torch.arange(6, dtype=torch.int32), cached_len=5)
        page_table[0, :5] = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
        cm.release(req)
        cm.check_integrity()  # free + evictable == num_pages
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_cache_req.py -v`
Expected: FAIL with `AttributeError: 'CacheManager' object has no attribute 'share_prefix'`

- [ ] **Step 3: Write minimal implementation**

`python/minisgl/scheduler/cache.py`：把 `cache_req` 替换为：

```python
    def share_prefix(self, req: Req) -> None:
        """prefill 完成后：已算前缀入树、去重、挂新 handle 并锁住（保留尾部私有槽位）。"""
        self._insert_shared_prefix(req, finished=False)

    def release(self, req: Req) -> None:
        """请求结束/中止：前缀入树、去重、释放尾部私有槽位（无 lock）。"""
        self._insert_shared_prefix(req, finished=True)

    def _insert_shared_prefix(self, req: Req, *, finished: bool) -> None:
        # ==================================== valid cache region ====================================
        # [0, req.cached_len)                       This part is valid for attention kernel read/write.
        # [0, old_handle.cached_len)                This part is in the prefix cache before prefill.
        # [old_handle.cached_len, req.cached_len)   This part is allocated by cache manager for this request.
        # ================================== allocated cache region ==================================
        # [old_handle.cached_len, cached_len)       This part was not in the prefix cache when prefill,
        #                                           but later cached by other requests.
        #                                           We must free them to avoid memory leak.
        # [cached_len, new_handle.cached_len)       This part is newly inserted into the prefix cache.
        # [new_handle.cached_len, req.cached_len)   This part is tailing part that can not inserted into the prefix cache.
        #                                           We should free it if the request has finished.
        insert_ids = req.input_ids[: req.cached_len]
        page_indices = self.page_table[req.table_idx, : req.cached_len]
        old_handle = req.cache_handle
        cached_len, new_handle = self.prefix_cache.insert_prefix(insert_ids, page_indices)
        # unlock until all operations on handle is done
        self.unlock(old_handle)
        # this part is already in the prefix cache, free it
        self._free(page_indices[old_handle.cached_len : cached_len])
        if finished:  # this tail part should be freed
            self._free(page_indices[new_handle.cached_len :])
        else:  # keep the tail part, update the handle
            req.cache_handle = new_handle
            self.lock(new_handle)
```

`python/minisgl/scheduler/scheduler.py` 两个调用点改名：
- `_process_last_data`（原 192 行）：`self.cache_manager.cache_req(req, finished=False)` → `self.cache_manager.share_prefix(req)`
- `_free_req_resources`（原 230 行）：`self.cache_manager.cache_req(req, finished=True)` → `self.cache_manager.release(req)`

- [ ] **Step 4: Run test to verify it passes**

Run: `python -m pytest tests/core/test_cache_req.py tests/core/test_cache_allocate.py -v`
Expected: PASS

- [ ] **Step 5: Commit**

```bash
git add python/minisgl/scheduler/cache.py python/minisgl/scheduler/scheduler.py tests/core/test_cache_req.py
git commit -m "refactor(view): split CacheManager.cache_req into share_prefix/release"
```

---

### Task 8: I1 CPU 进程内集成驱动

**Files:**
- Create: `tests/core/test_view_integration.py`

**Interfaces:**
- Consumes: T1-T7 的全部接口（`KVView`、`PrefillManager`、`CacheManager.share_prefix/release`、`TableManager`、`DecodeManager`、`UserMsg`、`gather_attn_pieces`）。
- 断言：提示 token 被正确 gather、out_loc 落在分配槽位内、全命中共享、结束路径账本守恒、`check_integrity` 通过。

- [ ] **Step 1: Write the failing test**

创建 `tests/core/test_view_integration.py`：

```python
"""I1: CPU 进程内集成驱动 —— 无 GPU 跑通 调度→分配→元数据→共享→回收 主路径。"""

from __future__ import annotations

import pytest
import torch

import minisgl.core as core
from minisgl.core import Context, SamplingParams
from minisgl.message import UserMsg
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import PrefillManager
from minisgl.scheduler.table import TableManager
from minisgl.scheduler.view import KVView


@pytest.fixture(autouse=True)
def reset_global_ctx():
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _setup(page_size: int, num_pages: int = 8, max_rows: int = 2, max_seq: int = 16):
    ctx = Context(page_size=page_size)
    core.set_global_ctx(ctx)
    page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    table = TableManager(max_rows, page_table)
    cm = CacheManager(num_pages, page_size, page_table, type="radix")
    decode = DecodeManager(page_size)
    view = KVView(page_table, table.token_pool, page_size)
    prefill = PrefillManager(cm, table, decode, view)
    return cm, table, decode, prefill, view, page_table


def test_prefill_to_share_to_match_roundtrip():
    page_size, num_pages, max_seq = 1, 8, 16
    cm, table, decode, prefill, view, page_table = _setup(page_size, num_pages, max_seq=max_seq)
    ids = torch.arange(5, dtype=torch.int32)

    # ---- req0: 首次 prefill ----
    prefill.add_one_req(UserMsg(uid=0, input_ids=ids, sampling_params=SamplingParams(max_tokens=3)))
    batch = prefill.schedule_next_batch(prefill_budget=8192)
    assert batch is not None and batch.is_prefill
    req = batch.reqs[0]

    cm.allocate_paged(batch.reqs)
    batch.positions = view.build_positions(batch, torch.device("cpu"))
    input_tuple = view.build_input_tuple(batch, torch.device("cpu"))
    write_tuple = view.build_write_tuple(batch, torch.device("cpu"))

    input_ids = view.gather_input_ids(input_tuple)
    out_loc = view.gather_out_loc(input_tuple)
    assert torch.equal(input_ids, ids)
    assert len(out_loc) == 5
    assert (out_loc >= 0).all() and (out_loc < num_pages * page_size).all()

    for r in batch.reqs:  # 模拟 forward 后的推进
        r.complete_one()
    assert req.cached_len == 5 and req.device_len == 6
    cm.share_prefix(req)  # 运行中：前缀入树 + 锁

    # ---- req1: 共享同一前缀，应全命中 ----
    prefill.add_one_req(UserMsg(uid=1, input_ids=ids, sampling_params=SamplingParams(max_tokens=3)))
    batch2 = prefill.schedule_next_batch(prefill_budget=8192)
    assert batch2 is not None
    req2 = batch2.reqs[0]
    # match_req 匹配 input_ids[:input_len-1] = 前 4 token
    assert req2.cache_handle.cached_len == 4
    assert req2.extend_len == 1  # 只需算第 5 个 token

    cm.allocate_paged(batch2.reqs)
    matched = req2.cache_handle.get_matched_indices()
    assert torch.equal(view.row_slots(req2, 0, 4), matched)  # 命中段复制进 req2 行

    # ---- 结束路径：释放尾部、回收、账本守恒 ----
    cm.release(req2)
    cm.check_integrity()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/core/test_view_integration.py -v`
Expected: 若前序任务完成则 PASS；未完成时 FAIL（导入错 / 断言错）。本任务在 T7 之后实现，直接以 PASS 为目标。

- [ ] **Step 3: 确认实现（前序任务已提供全部接口，无需新源码）**

若 Step 2 失败，排查顺序：(a) `PrefillManager` 是否已收 `view` 参数（T5）；(b) `CacheManager.share_prefix/release` 是否存在（T7）；(c) `get_matched_indices` 是否返回与 page_table 同设备张量（CPU 测试下均为 CPU）。

- [ ] **Step 4: Run full CPU suite**

Run: `python -m pytest tests/core/ -v`
Expected: PASS（含 test_cache_allocate、test_view、test_cache_req、test_view_integration）

- [ ] **Step 5: Commit**

```bash
git add tests/core/test_view_integration.py
git commit -m "test(view): CPU in-process integration driver (I1)"
```

---

### Task 9: GPU 端到端等价性（I2/I3/I4）

**Files:**
- 无新文件。运行现有 GPU 测试 + 前后对比。

**Interfaces:**
- 无新接口。验证重构前后（以 T4/T6/T7 为分界）生成结果逐 token 一致。

- [ ] **Step 1: 记录重构前的 golden（重构尚未开始前应已跑过）**

前置条件：在动代码前已用本仓库 GPU 端到端跑通并留存输出。若未留存，先跑一次并保存：

```bash
python test_pp_inference.py 2>&1 | tee /tmp/kv_view_pre_refactor.log
python test_pp_server.py 2>&1 | tee /tmp/kv_view_server_pre_refactor.log
```

Expected: 正常推理、greedy 输出合理、非乱码；文件留存。

- [ ] **Step 2: 重构完成后重跑并比对**

```bash
python test_pp_inference.py 2>&1 | tee /tmp/kv_view_post_refactor.log
python test_pp_server.py 2>&1 | tee /tmp/kv_view_server_post_refactor.log
```

Expected: 与 `/tmp/kv_view_pre_refactor.log` 逐 token 一致（greedy 确定性，`torch.manual_seed(42)`）。

- [ ] **Step 3: 前缀共享 + chunked resume 专项（I3/I4）**

跑一个双请求共享前缀 + 一个超长（多 chunk）请求的脚本，断言与单请求基线一致（脚本放在 `tests/core/` 外，作为一次性验证；示例片段）：

```python
# /tmp/kv_view_prefix_chunk_check.py —— 一次性验证脚本，不入库
from minisgl.llm import LLM
llm = LLM("meta-llama/Llama-3.1-8B-Instruct", use_dummy_weight=True)
shared = "The quick brown fox jumps over the lazy dog. "
a = llm.generate([shared + "First prompt."], max_tokens=32)
b = llm.generate([shared + "Second prompt."], max_tokens=32)
long_prompt = shared * 300  # ~3900 token，触发 chunk
c = llm.generate([long_prompt], max_tokens=16)
print("OK")
```

Run: `python /tmp/kv_view_prefix_chunk_check.py`
Expected: `OK`，无异常；对比重构前后输出一致。

- [ ] **Step 4: 记录结果**

把两次 log 的差异写到计划执行记录（无差异即通过）。若出现差异，用 `superpowers:systematic-debugging` 定位，回退对应任务。

- [ ] **Step 5: Commit**

```bash
git add -A  # 仅当有残留脚本/改动；正常情况无新提交
git commit -m "test(view): record GPU e2e equality across view refactor"
```

---

### Task 10: 清理（P5）——删死代码 + 全量回归

**Files:**
- Modify: 视 grep 结果而定（预期无源码改动，仅确认）。

**Interfaces:**
- 无。验证 `cache_req` / `_make_*` / `_page_to_token` / `_write_page_table` 已无引用。

- [ ] **Step 1: 死代码扫描**

```bash
grep -rn "cache_req\|_make_positions\|_make_input_tuple\|_make_write_tuple\|_page_to_token\|_write_page_table" python/minisgl tests || echo "CLEAN"
```

Expected: `CLEAN`（或无输出）。若命中，删除对应残留。

- [ ] **Step 2: 全量回归**

```bash
python -m pytest tests/ -v 2>&1 | tail -20
```

Expected: 全部 PASS（GPU 相关用例需 GPU 环境；CPU 用例全绿）。

- [ ] **Step 3: 覆盖检查**

```bash
python -m pytest tests/core/test_view.py tests/core/test_cache_req.py tests/core/test_view_integration.py --cov=minisgl.scheduler.view --cov=minisgl.scheduler.cache -v 2>&1 | tail -15
```

Expected: view.py 覆盖率接近 100%（纯函数 + 门面），cache.py 新分支（share_prefix/release）被 U5 覆盖。

- [ ] **Step 4: 确认无回归提交**

```bash
git status --short
git log --oneline -8
```

Expected: 工作区干净（或只有预期的未提交文件）；log 显示 T1-T9 的提交链。

- [ ] **Step 5: Commit（如 Step 1 有删除）**

```bash
git add -u && git commit -m "chore(view): remove dead helpers after view refactor"
```

---

## 自审记录（写作时执行）

- **Spec 覆盖**：设计文档 §2 视图抽象（T1/T2）、§1.5 分配迁移（T3）、§1.6+§3 P2 调度/prefill（T4/T5）、§1.6 P3 元数据（T6）、§1.4 P4 cache_req 拆解（T7）、§6.3 I1（T8）、§6.3 I2/I3/I4（T9）、§4 P5 清理（T10）、§6.2 U1-U7（T1/T2/T3/T6/T7 内）。所有因子矩阵项在 U1/U2/U5/I1 中有映射。**无缺项**。
- **占位符扫描**：无 TBD/TODO；所有改动步骤均含完整代码。唯一"根据 grep 结果而定"的 T10 Step 1 是删除动作本身，非占位。
- **类型一致性**：`Indice2D`、`KVView` 方法签名、`AttnPieces` 字段在 T1→T8 间一致；`share_prefix(req)`/`release(req)` 在 T7 定义、T8 使用一致；`gather_attn_pieces(reqs, page_table, page_size, device)` 在 T6 定义、T6/T8 使用一致。`PrefillManager(cm, table, decode, view)` 构造顺序 T5 定义、T8 使用一致。

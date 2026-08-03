# KV 视图所有权重构设计（phase 2）

日期：2026-08-03
分支：`feat/pp-int4`
范围：视图所有权（engine 拥有）+ view 纯宾语化 + 资源 manager 拆分（CacheManager / TokenPoolManager）+ 请求状态机（RequestState）
测试：文档内设计方案（单元测试 + 集成测试，沿用 phase 1 的因子矩阵与驱动）

## 目标

在 phase 1（主视图 + 3 辅视图抽象，T1-T10，HEAD `ace4e24`）之上，解决"当前实现还是让人一眼看不懂"的根源：**KV 记账逻辑仍散落在 scheduler 里，`KVView` 只是薄门面，`Req` 背着 `table_idx`/`cache_handle`/`cached_len`**。本次重构：

1. **view 降格为纯宾语**——只有读取投影，无任何管理动词；
2. **管理动词收进两个资源 manager**——`CacheManager`（cache 相关）+ `TokenPoolManager`（cache 无关，替代 TableManager）；
3. **调度器只管理请求状态机**——prefill / decode / chunk / 预算，全部作为 `RequestState` 的状态迁移。

让 scheduler 从"req_id + token_ids"出发，经过 engine 拥有的 KV 子系统，直接看到可被 token / slot / page / kv 四视图理解的一个序列。**正确性等价、行为不变**，每个迁移点独立可验证。

## 已确认的关键决策

| 决策 | 结论 |
|---|---|
| 重构性质 | 纯重构：正确性等价，不改调度语义与缓存布局 |
| view 定位 | **纯宾语**：无任何管理动词（分配/释放/写入/推进边界），只有读取投影 |
| 资源 manager | 拆两个：**CacheManager**（cache 相关）+ **TokenPoolManager**（cache 无关，替代 TableManager） |
| 归属 | 资源 manager + view 张量 + ReqView/BatchView → **engine**；RequestState + PrefillManager/DecodeManager → **scheduler** |
| `max_running_reqs` | config 常量，非状态；engine 定尺寸，scheduler 查 `available_rows` 执行并发上限 |
| view 物化时机 | **准入时**（非收到时）；pending 请求 `RequestState(view=None)`；不变量：view ⇔ cache-handle ⇔ row 同生共死 |
| 边界推进 `advance` | = 原 `complete_one`；是**请求状态**（scheduler）而非 cache 状态；调用点挪到 `scheduler._forward` |
| 行池归属 | `table_idx` 行池归 cache 无关 manager；行容量与 KV 容量独立（`max_running_reqs` vs `num_pages`） |
| 分期策略 | A：增量薄层，T1-T7 逐步迁移，每阶段测试全绿 |

## 1. 现状：本次要解决的差距

phase 1 之后的 view 是"薄门面"，真正的记账逻辑还在它外面、由 scheduler 裸调。逐点列出：

### 1.1 view 不纯：三合一

`KVView`（view.py:56-139）同时干三件事：

- 读投影：`row_slots/row_tokens/row_pages`（view.py:70-77）；
- **写张量**：`write_token_slice/write_page_slice/write_tokens`（view.py:80-87, 95-97）——这些是管理动词，不该在 view 上；
- **批级装配**：`build_positions/build_input_tuple/build_write_tuple`（view.py:99-139）。

### 1.2 管理逻辑散在 scheduler 里

scheduler 亲手做 KV 管理：

- `cache_manager.allocate_paged(batch.reqs)`（scheduler.py:240）；
- `cache_manager.share_prefix(req)`（scheduler.py:198）；
- `cache_manager.release(req)` + `table_manager.free(req.table_idx)`（scheduler.py:234-236）；
- `view.build_*/gather_out_loc`（scheduler.py:241-244）、`gather_input_ids/write_tokens`（scheduler.py:263-265）。

### 1.3 请求对象背着 KV 内部坐标

`Req`（core.py:34-41）带 `table_idx`、`cache_handle`、`cached_len`——调度器手里的"请求"本身就是 KV 坐标 + radix 凭证的载体。调度器理应只从 `req_id + token_ids` 出发。

### 1.4 没有显式请求状态机

phase 隐式（请求在哪个 manager 的队列里就是哪阶段）；chunk 状态在 `PendingReq.chunked_req`（utils.py:19）；预算散在 `Scheduler.prefill_budget`、`PrefillAdder.token_budget/reserved_size`（prefill.py:36-38）、`DecodeManager.inflight_tokens`（decode.py:27-30）。

### 1.5 TableManager 是杂烩且名不副实

`table.py` 里 `_max_running_reqs`（请求容量配置）、`_free_slots`（table_idx 行池）、`page_table`（主视图引用）、`token_pool`（辅1 张量）四种不同性质的东西混在一起，唯一的管理动作只有 `allocate/free` 行。"Table"没说是哪张表、干什么的。

### 1.6 必须保留的隐藏约束：`complete_one` 时序

`complete_one` 现在在 `engine.forward_batch`（engine.py:272-273）里、model forward 之后同步执行。overlap 模式下：

```
round N:   schedule(N) → forward(N)[推进] → process(N-1)
round N+1: schedule(N+1)  ← 必须看到 round N 的推进结果
```

`schedule(N+1)` 用 `cached_len` 算 positions/out_loc（view.py:99-117）。所以边界推进必须在 forward 路径内、先于下一轮 `_prepare_batch`，**不能**挪进晚一轮的 `_process_last_data`。

## 2. 目标设计

```
┌────────────────────────────── engine（KV 子系统）─────────────────────────────┐
│  张量: page_table（主视图）、token_pool（辅1）、kv_cache（辅3）                 │
│                                                                              │
│  ┌───────────── CacheManager ──────────┐   ┌──────── TokenPoolManager ──────┐ │
│  │ cache 相关：页对齐 free_slots(容量)、│   │ cache 无关：token_pool 张量 +    │ │
│  │ radix 前缀缓存、page_table(slot 寻址)│   │ table_idx 行池。allocate_row/   │ │
│  │ match/lock/unlock/allocate_paged/   │   │ free_row/write_tokens/          │ │
│  │ write_matched/share_prefix/release/ │   │ available_rows                  │ │
│  │ available_size                      │   │                                │ │
│  └────────────┬─────────────────────────┘   └────────────┬──────────────────┘ │
│               └──────────── ReqView / BatchView ────────┘                     │
│                纯宾语：token/slot/page/kv 投影 + 批级派生，无动词               │
└──────────────────────────────┬────────────────────────────────────────────────┘
                               │ 只暴露：view 投影 + 两个查询
┌──────────────────────────────▼──────────────────────── scheduler ─────────────┐
│  RequestState：phase/chunked/budget/tokens/cached_len/device_len/view         │
│  PrefillManager / DecodeManager：准入、chunk、预算、选批（策略）               │
│  SchedulerIOMixin：传输                                                      │
└────────────────────────────────────────────────────────────────────────────────┘
```

### 2.1 ReqView（engine，纯宾语）

```python
class ReqView:
    table_idx: int                 # 视图表行身份（调度器不可见）
    _page_table / _token_pool / _kv_cache / page_size   # 张量引用

    # 只读投影（显式范围；不持有边界）
    def token(self, lo, hi): return self._token_pool[self.table_idx, lo:hi]
    def slot(self, lo, hi):  return self._page_table[self.table_idx, lo:hi]
    def page(self, lo, hi):  return slot_to_page(self.slot(lo, hi), self.page_size)
    def kv(self, lo, hi):    return self._kv_cache[self.slot(lo, hi)]   # 概念投影
```

### 2.2 BatchView（engine，纯派生）

从一组 ReqView + RequestState 派生：`positions`、`input_tuple`、`write_tuple`、`out_loc`、`input_ids`、`attn_pieces`。全是纯读/展平，替代现在 view.py:99-139 的 `build_*` 与 `gather_attn_pieces`（view.py:151-188）。engine-facing，对 scheduler 不透明。

### 2.3 CacheManager（cache 相关）

- 拥有：页对齐 `free_slots`（KV 容量）、radix `prefix_cache`、`page_table`（slot 寻址）。
- 动词：`match`（含 lock）、`lock/unlock`、`allocate_paged`、`write_matched`、`share_prefix`、`release`、`available_size`、`check_integrity`、`lazy_free_region`。
- **不拥有请求边界**：`share_prefix`/`release` 读取 `RequestState.cached_len` 等作为输入。

### 2.4 TokenPoolManager（cache 无关）

- 拥有：`token_pool` 张量、`table_idx` 行池（按 `max_running_reqs` 定尺寸）。
- 动词：`allocate_row`/`free_row`、`write_tokens(row, lo, tokens)`、`available_rows`。
- 承接原 TableManager 的角色，吸收 view.py 的 `write_token_slice` / `write_tokens`。

### 2.5 RequestState（scheduler）

```python
@dataclass
class RequestState:
    uid: int
    tokens: torch.Tensor           # host 侧序列
    sampling_params
    phase: PENDING | PREFILL | DECODE | FINISHED
    chunked: bool
    budget: int                    # 剩余 token 预算
    cached_len: int                # 请求进度（已算边界）
    device_len: int
    max_device_len: int
    view: ReqView | None           # 准入时物化

    def advance(self):             # = 原 complete_one
        self.cached_len = self.device_len
        self.device_len += 1
```

### 2.6 物化时机与不变量

- **准入时物化**：pending 请求 `view=None`；准入时 `row = token_pool_manager.allocate_row()` → 写匹配前缀 token/slot → 分配新页 → `state.view = ReqView(...)`。
- 不变量：**view ⇔ cache-handle ⇔ row 同生共死**（有 view 就意味着可能有 cache）。三者准入时一起产生，请求结束（release + free_row）一起销毁。
- 边界：`cached_len ≤ device_len ≤ max_device_len`；`handle.cached_len ≤ req.cached_len`。
- `available_rows`（行池）与 `available_size`（KV）是两条独立资源账本，各自守恒。

### 2.7 `advance` 的调用点

`engine.forward_batch` 里删除 `for req: req.complete_one()`（engine.py:272-273），在 `scheduler._forward` 里执行 `for req: req.advance()`。时序仍满足 §1.6（`_forward` 在 forward 返回后立即执行、先于下一轮 schedule）；sampler 不依赖 `cached_len`（已核实 sample.py）。

## 3. 受影响流程（迁移地图）

| 现状 | 位置 | 目标 | 任务 |
|---|---|---|---|
| `view.write_token_slice/write_page_slice/write_tokens` | view.py:80-87, 95-97 | 拆进 TokenPoolManager / CacheManager | T1 |
| `view.build_positions/build_input_tuple/build_write_tuple` | view.py:99-139 | BatchView 纯派生 | T2 |
| `view.gather_input_ids/gather_out_loc` | view.py:89-94 | BatchView | T2 |
| `gather_attn_pieces` | view.py:151-188 | BatchView.attn_pieces | T2 |
| `Req`（table_idx/cache_handle/cached_len） | core.py:34-41 | RequestState + ReqView | T3 |
| `PendingReq.chunked_req` | utils.py:19 | RequestState.chunked | T3 |
| `PrefillAdder` 准入/chunk/预算 | prefill.py:36-114 | PrefillManager 策略 + RequestState 迁移 | T3 |
| `complete_one` | core.py:57-59, engine.py:272-273 | RequestState.advance()，调用点 → scheduler._forward | T4 |
| `decode_manager.filter_reqs` | scheduler.py:266 | phase 迁移（→DECODE / FINISHED） | T4 |
| `cache_manager.allocate_paged` 等裸调 | scheduler.py:240/198/234-236 | 收进 manager 高层命令 | T5-T6 |
| `TableManager` | table.py | → TokenPoolManager（cache 无关） | T5 |
| `max_running_reqs` | table.py:5 / engine.py:90 | engine 配置；scheduler 查 available_rows | T5 |

## 4. 分期重构策略（T1-T7）

**原则**：每阶段结束现有测试全绿；每阶段只动一个消费者，行为等价。

- **T1 拆分 view**：`KVView` 只留读投影，改名 `ReqView`；`write_*` 拆进 TokenPoolManager（token 写）与 CacheManager（page_table 写）。
- **T2 批级装配下沉**：`build_*`/`gather_*`/`gather_attn_pieces` → `BatchView` 纯派生；`_prepare_batch` 只剩 pad_batch + BatchView + prepare_metadata。
- **T3 请求状态机**：引入 `RequestState`（phase/chunk/budget/progress/view），替换 `Req` 的调度面与 `PendingReq`/`ChunkedReq`；`PrefillAdder` 逻辑并入 PrefillManager + 状态迁移。
- **T4 边界推进归属**：`complete_one` → `RequestState.advance()`，调用点从 engine.forward_batch 挪到 scheduler._forward；`filter_reqs` → phase 迁移。
- **T5 归属收拢**：view/ReqView/BatchView 移入 `engine/view.py`；CacheManager/TokenPoolManager 由 engine 持有并暴露；`max_running_reqs` 定为 engine 配置。
- **T6 编排净化**：scheduler 不再裸调 `view.build_*/gather_*/write_*` / `cache_manager.allocate_paged`；只指挥 manager 高层命令 + 驱动 RequestState。
- **T7 收尾**：死代码扫描（旧 `Req` 字段、`PendingReq`、view 写/build 方法、`_make_*` helper）、更新 spec、整支 review。

**验收**：全量单测 + CPU 集成驱动 + GPU dummy e2e 前后逐 token 相等（golden）。

## 5. 不变量与正确性约束

沿用 phase 1 的不变量（页对齐、槽位至多一所有者、共享入树去重、内存账本、cached_len 链条），新增：

- view ⇔ cache-handle ⇔ row 同生共死（准入时一起产生，结束一起销毁）。
- `available_rows`（TokenPoolManager）与 `available_size`（CacheManager）两条资源账本各自守恒。
- 边界推进（advance）是请求状态迁移（scheduler 层），不产生任何张量写入。

## 6. 测试设计

### 6.1 因子矩阵（在 phase 1 基础上扩展）

| 新增因子 | 取值 | 说明 |
|---|---|---|
| 请求表示 | 未物化（pending，view=None）/ 已物化（准入后） | 物化时机正确性 |
| 行池压力 | 有 / 无 | `available_rows` 耗尽时准入拒绝，不饿死活跃请求 |
| advance 位置 | 每轮恰好一次（scheduler._forward） | 边界推进不重不漏 |

### 6.2 单元测试（CPU）

**U1 ReqView 纯投影**：token/slot/page/kv 对给定范围切片正确；`page_size=1` 与 `>1` 均覆盖；**无副作用**（调用后各张量不变）。

**U2 BatchView 派生**：positions/input_tuple/write_tuple/out_loc/input_ids/attn_pieces 与手算一致；`_prepare_batch` 语义等价。

**U3 TokenPoolManager**：allocate_row/free_row 复用、`available_rows` 账本守恒、耗尽时拒绝；`write_tokens` 写对 (row, lo) 位置。

**U4 CacheManager 动词不变**：match/allocate_paged/share_prefix/release 行为与 phase 1 等价，但边界来自 RequestState（作为输入而非内部状态）。

**U5 RequestState 状态机**：PENDING→PREFILL→DECODE→FINISHED 全迁移；chunked 边界（`chunk_size == remain_len` vs `<`）；advance 后 `cached_len ≤ device_len ≤ max_device_len`。

**U6 物化时机**：pending 请求 view=None；准入后 view/handle/row 同时产生；结束后同时销毁；`available_rows` 守恒。

### 6.3 集成测试

沿用 phase 1 的 I1-I5（CPU 进程内驱动、GPU dummy 端到端 golden、前缀共享、chunked resume、PP 切片），驱动循环改为驱动 RequestState 状态机。

### 6.4 非功能性注意事项

- 单元测试全部 CPU，不依赖 GPU/权重下载；GPU e2e 才用 dummy weight。
- 确定性：固定 seed + greedy 采样。
- 复用现有 fixture：`tests/conftest.py::_reset_tp_info`、`test_cache_allocate.py::reset_global_ctx`。

## 7. 迁移验收标准

1. 现有测试（test_cache_allocate.py、调度测试、PP 测试）在 T1-T7 每阶段后全绿。
2. 新增单测 U1-U6 覆盖扩展因子矩阵。
3. CPU 集成驱动每轮 `check_integrity` + `available_rows` 守恒通过。
4. GPU e2e 重构前后输出逐 token 相等（golden）。

## 8. 决策记录

- **view = 纯宾语**：管理接口必须放 manager，view 只有读投影。理由：让调度器只见 view、不见管理逻辑；这是本次重构的第一原则。
- **两个资源 manager 按 cache 相关性拆分**：CacheManager（cache 相关）+ TokenPoolManager（cache 无关）。行容量与 KV 容量维度独立（`max_running_reqs` vs `num_pages`），耦合在一个类里会误导读者以为 token_pool 与 cache 相关。
- **`max_running_reqs` 是 config 常量，非请求状态**：engine 定尺寸，scheduler 查 `available_rows` 执行并发上限，不重复持有（行池是唯一真相源）。"并发上限是请求域概念"这一合理内核通过行池归属 cache 无关 manager 来体现。
- **准入时物化 view**："有 view 就意味着可能有 cache"——pending 请求不占行、不占 cache；避免收到即分配导致的行池被 pending 突发占满而饿死活跃请求。
- **advance 是请求状态**：`cached_len`/`device_len` 是请求进度（已算多少、当前多长），属于 scheduler 的 RequestState；CacheManager 的 share_prefix/release 只是读取它，读的人不等于拥有的人。调用点从 engine.forward_batch 挪到 scheduler._forward 以满足"请求状态迁移收在 scheduler 层"。

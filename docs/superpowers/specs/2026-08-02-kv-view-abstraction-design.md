# KV 缓存视图抽象重构设计

日期：2026-08-02
分支：`feat/pp-int4`
范围：视图抽象（主视图 + 3 辅视图）+ 相关重构点
测试：文档内设计方案（单元测试 + 集成测试）

## 目标

把"一个请求占用了哪些 KV 缓存"从分散在 `page_table` / `token_pool` / `kv_cache` 三个隐式耦合结构里的状态，收拢为一个**主视图 + 3 个功能视图**的统一抽象。目标是**正确性等价、行为不变**的重构：不改调度语义、不改 KV 缓存布局、不引入新 kernel。每个迁移点独立可验证，全程有测试兜底。

## 已确认的关键决策

| 决策 | 结论 |
|---|---|
| 重构性质 | 纯重构：正确性等价，不改变调度语义与缓存布局 |
| 目标形态 | 主视图 `<req, list<slot_index>>` + 辅1 token_ids + 辅2 page + 辅3 kvcache tensor |
| 分期策略 | **A：增量薄层**（View 类包裹现有张量，逐个迁移消费者） |
| 转换层级 | 算术转换 / 批量聚合 / 内容搜索+锁，三层分开 |
| `cache_req` 粒度 | 保持 prefill 完成时一次性入树，**不做逐 chunk 入树**（理由见 §8） |
| 两边界 | `req.cached_len`（计算边界）与 `handle.cached_len`（可共享边界）分开维护 |
| 测试策略 | 因子矩阵 + 单元测试（CPU，无 GPU）+ 集成测试（CPU 驱动 + GPU dummy 端到端） |

## 1. 现状：重构点清单

当前"请求占用缓存"的状态被拆散在多处，跨结构转换全部手写。

### 1.1 三结构并行、无统一归属

- `page_table`（`engine.py:90`）：全局 `(max_running_req + 1, aligned_max_seq_len)` int32，**存扁平 slot 序号**（不是页号），强制按 `page_size = 1` 处理（`core.py:108` 注释）。`+1` 行是 dummy 请求，指向 dummy 页（`engine.py:110-119`）。
- `token_pool`（`table.py:11`）：与 page_table 同形，存 device 侧 token id；与 radix 匹配所用的 host 侧 `input_ids`（`cache.py:30`）同源，是它的设备镜像。
- `kv_cache`（`mha_pool.py:29`）：物理 `(2, num_layers, num_pages, page_size, local_kv_heads, head_dim)`，`store_kv` 按扁平 out_loc 写入（`mha_pool.py:47-58`）。

三者之间没有任何显式映射结构，跨结构的转换散落在各调用点。

### 1.2 `page_size` 双义

全局 page_table 把 page_size 当 1，真实 KV pool 用 `config.page_size`。每跨一次边界都要手写转换：

- `div_ceil(req.cached_len, page_size)` 算页数（`cache.py:46`）；
- `page_table[req.table_idx, :max_seqlen_k:page_size]` 切片再 `div_` 出 FA 要的页号表（`fa.py:93-97`）；
- `_page_to_token` 把页号展开成连续 token 槽位（`cache.py:119-124`）。

这个双义是所有 `page_size` 相关 bug 的温床。

### 1.3 两套 cached_len

- `req.cached_len`：**计算边界**，本次 forward 已算出 KV 的 token 数，由 `complete_one()`（`core.py:57-59`）在每次 forward 后推进。
- `handle.cached_len`：**可共享边界**，这段内容真的在 radix 树里、别的请求能按 token 匹配到。

两者之间 `[handle.cached_len, req.cached_len)` 是请求的私有槽位（已算未入树）。`cache_req`（`cache.py:55-79`）用六行注释描述六个区间，逻辑脆弱且无测试覆盖。

### 1.4 `cache_req` 一个函数做四件事

`cache_req(req, finished)` 一次性承担：unlock 旧 handle + `insert_prefix` + 释放 `[old_handle.cached_len, cached_len)` 重复槽位 + （finished ? 释放尾部 : 换 handle 并 lock）。finished/not-finished 两条生命线差异巨大，重构时必然拆开。

### 1.5 分配逻辑零散

`allocate_paged`（`cache.py:42-53`）→ `_write_page_table`（`cache.py:127-146`）→ `_page_to_token`（`cache.py:119-124`）拼装 `allocation_info` 做 page→token 展开；同时 prefill（`prefill.py:57-63, 79-81`）和 scheduler（`scheduler.py:257-259`）各自维护一份 token 写入。同一份"写入视图"的逻辑散落三处。

### 1.6 注意力元数据是硬编码视图

`FAMetadata`（`fa.py:22-34, 67-105`）本质就是"批量聚合视图"（cu_seqlens、cache_seqlens、page_table 切片），但直接切全局 page_table，没走任何抽象。新增 backend（fi/trtllm）时这段逻辑要重写。

### 1.7 chunked prefill resume 耦合

`_add_one_req`（`prefill.py:65-90`）切 `input_ids`、直接写 token_pool、共享 `cache_handle`，边界推进依赖 `complete_one` 的隐式副作用（`engine.py:272-273`）。resume 的正确性靠"cached_len 已被推进"这个隐形约定。

### 1.8 PP stage 本地化

`fa.py` 切 stage 内 page_table，`kv_cache` 用 `layer_offset/num_local_layers`（`engine.py:79-84`）。视图抽象必须**保持 stage 本地**，不能引入跨 stage 的全局表。

## 2. 目标设计：主视图 + 3 辅视图

```
                    ┌─────────────────────────────┐
                    │ 主视图 <req, list<slot>>     │  每个 token 位置一个物理 KV 槽位
                    └───────┬───────────────┬─────┘
        算术转换             │ 内容搜索+锁    │ 批量聚合
         slot↔page↔token    │ (radix 匹配)   │ (per-req → 打包张量)
        ┌───────────┐   ┌───▼─────────┐  ┌──▼──────────────┐
        │ 辅1 token │   │ radix handle │  │ FAMetadata      │
        │ ids 视图  │   │ (refcount)   │  │ cu_seqlens/     │
        └─────┬─────┘   └───┬─────────┘  │ page_table 等    │
              │             │            └────────┬─────────┘
              └─────────────┴─────────────────────┘
                    ┌──────▼──────────┐
                    │ 辅3 kvcache     │  物理张量，所有视图最终寻址的数据
                    │ tensor 视图     │
                    └─────────────────┘
```

### 2.1 主视图

`<req, list<slot_index>>`：请求在每一 token 位置上占用的物理 KV 槽位。本质上就是现在 `page_table` 行存的东西，但升格为**带所有者的第一类结构**：owner 是 `Req`，增删改走统一接口，而非散落的张量操作。

### 2.2 三个辅视图

| 辅视图 | 内容 | 消费方 |
|---|---|---|
| 辅1 token_ids | 请求的 token id（device token pool 的那一段），与 radix 匹配 key（host 侧 `input_ids`）同源 | `_forward` 取 input_ids、radix `match_prefix` |
| 辅2 page | `slot // page_size` 的页号序列 | FA 的 page_table 输入、物理页分配粒度、evict 粒度 |
| 辅3 kvcache tensor | `(num_pages*page_size, n_kv_heads, head_dim)` 物理张量（按层） | attention forward 读写 |

### 2.3 CRUD 与生命周期接口（草案签名）

```python
class View:
    page_table: torch.Tensor     # (max_rows, max_seq) 扁平 slot 序号
    token_pool: torch.Tensor     # (max_rows, max_seq) token id
    kv_cache: BaseKVCachePool    # 只引用，不拥有

    # ---- 算术转换（纯函数，无状态）----
    def slot_to_page(self, slots) -> torch.Tensor      # slots // page_size
    def page_to_slot(self, pages) -> torch.Tensor      # 展开成连续槽位
    def row_slots(self, req, lo, hi) -> torch.Tensor   # 主视图切片
    def row_tokens(self, req, lo, hi) -> torch.Tensor  # 辅1切片
    def row_pages(self, req, lo, hi) -> torch.Tensor   # 辅2切片

    # ---- CRUD / 生命周期 ----
    def alloc_row(self) -> int                          # 拿一个 table 行
    def alloc_slots(self, req, n_pages) -> None         # 按 extend 扩物理页 + 写 page_table
    def write_tokens(self, req, ids, start) -> None     # 写 token_pool
    def advance(self, req) -> None                      # complete_one 语义
    def share_prefix(self, req, handle) -> None         # 匹配 → 复制 matched indices 入 page_table + lock
    def release(self, req) -> torch.Tensor              # refcount--，返回可回收槽位

    # ---- 批量聚合 ----
    def gather_input_ids(self, batch) -> torch.Tensor
    def gather_positions(self, batch) -> torch.Tensor
    def gather_out_loc(self, batch) -> torch.Tensor
    def build_attn_metadata(self, batch) -> BaseAttnMetadata
```

### 2.4 三种转换层级

1. **算术转换**（slot ↔ page ↔ token）：纯函数、无状态、可穷举测试。是所有跨结构操作的地基。
2. **批量聚合**（每请求视图 → 打包张量）：`gather_*` 与 `build_attn_metadata`，替代现在的 `_make_positions/_make_input_tuple/_make_write_tuple`（`scheduler.py:264-306`）与 `fa.prepare_metadata`（`fa.py:67-105`）。
3. **内容搜索 + 锁**（token 前缀 → 匹配槽位 + 带 refcount 的 handle）：radix 的 `match_prefix` / `insert_prefix`，返回 handle 而不是裸索引，调用方负责 lock（`base.py:67-135` 已定义契约）。

### 2.5 必须保持的不变量

- 物理页按 `page_size` 对齐分配（`cache.py:16` 的 `free_slots` 页对齐约束）。
- 任意时刻每个槽位至多一个所有者（free / 私有 / 树内）。
- 共享入树后去重：`[old_handle.cached_len, cached_len)` 的重复槽位必须释放（防泄漏，`cache.py:74`）。
- 内存账本：`available_size = evictable_size + free_slots * page_size`（`cache.py:33-34`）。
- cached_len 链条：`handle.cached_len ≤ req.cached_len ≤ req.device_len ≤ max_device_len`。

## 3. 受影响流程（逐点迁移）

| 现状 | 位置 | 目标 View 接口 | 阶段 |
|---|---|---|---|
| `token_pool[input_mapping]` / `[output_mapping]` 读写 | `scheduler.py:257-259` | `gather_input_ids` / `gather_write_mapping` 写 | P2 |
| `_make_positions/_make_input_tuple` + `batch.out_loc` | `scheduler.py:238, 264-298` | `gather_positions/gather_token_mapping/gather_out_loc` | P2 |
| `_make_write_tuple` | `scheduler.py:301-306` | `gather_write_mapping` | P2 |
| `allocate_paged` / `_write_page_table` / `_page_to_token` | `cache.py:42-53, 119-146` | `alloc_slots` + 算术转换 | P1 |
| prefill 的 token/匹配复制 | `prefill.py:56-63, 79-81` | `write_tokens` / `share_prefix` | P2 |
| `cache_req` 六区间 | `cache.py:55-79` | `share_prefix` + `release` 拆分 | P4 |
| `FAMetadata` 构造 | `fa.py:67-105` | `build_attn_metadata` | P3 |
| decode 记账 | `decode.py:28-30` | 主视图统计 | P2 |
| PP 层切片 | `fa.py:93-97` / `engine.py:79-84` | 视图保持 stage 本地 | P5 |

## 4. 分期重构策略（选 A：增量薄层）

**原则**：每个阶段结束，现有测试必须全绿；每个阶段只动一个消费者，行为等价。

- **P0 建 View 层（纯新增，零行为变化）**：新建 `View` 类包裹 `page_table` / `token_pool` / `kv_cache` 引用，实现算术转换与批量聚合的纯函数。此时无人调用，只写测试。现有代码原样保留。
- **P1 迁移缓存分配**：`allocate_paged` / `_write_page_table` / `_page_to_token` 内部改用 `alloc_slots` + 算术转换。跑现有 `tests/core/test_cache_allocate.py`。
- **P2 迁移 scheduler 与 prefill 的视图读写**：`_forward` 的 token_pool 读写、`_make_*` 三个 helper、prefill 的 token/匹配复制、decode 记账，全部走 View。跑调度相关测试。
- **P3 迁移注意力元数据**：`fa.prepare_metadata` 改调 `build_attn_metadata`，`FAMetadata` 数据不变。跑 CPU 集成驱动与 GPU e2e。
- **P4 拆解 `cache_req`**：按 §8 决策拆成 `share_prefix` + `release`，六区间逻辑显式化。补六区间单测。
- **P5 清理**：若可行，消除 `page_size=1` 特殊约定；删除 `_page_to_token` 等冗余 helper；确认 PP stage 本地化语义。

**验收**：全量单元测试 + CPU 集成驱动 + GPU dummy 端到端在重构前后输出逐 token 相等（golden）。

## 5. 不变量与正确性约束

见 §2.5。重构期间所有分配、共享、释放路径都必须满足这些不变量；`check_integrity`（`cache.py:81-91`）在 CPU 集成驱动里每轮调用。

## 6. 测试设计

### 6.1 测试因子矩阵

| 因子 | 取值 | 说明 |
|---|---|---|
| `page_size` | 1, 2, 4, 8 | 1 与 >1 走不同转换路径（`fa.py` 的 `div_`、`_page_to_token`） |
| 前缀命中 | 未命中 / 部分命中 / 全命中 | `match_prefix` 的三种结果 |
| chunked | 是 / 否 | 最后一 chunk 边界（`is_chunked = chunk_size < remain_len`） |
| `cache_req.finished` | 是 / 否 | 尾部释放 vs 换 handle+lock |
| refcount 状态 | free / 私有 / 树内锁定 / 树内可逐出 | 锁与 evict 的前提状态 |
| 触发 evict | 有 / 无 | `_allocate` 在 free 耗尽时 evict |
| 两边界 gap | 0 / 部分 / 全量 | `handle.cached_len` 与 `req.cached_len` 的差 |
| 批次类型 + cached_len 分布 | prefill / decode；全部为 0 / 部分 >0 | 决定 `cu_seqlens` 分支（`fa.py:84-90`） |
| PP | 单 stage / 多 stage | `layer_offset` 切片正确性 |

### 6.2 单元测试（CPU，无 GPU）

沿用 `tests/core/test_cache_allocate.py` 的模式（`reset_global_ctx` fixture + CPU radix cache，`tests/conftest.py` 已提供 `_reset_tp_info`）。

**U1 算术转换往返**：`slot_to_page ∘ page_to_slot` 恒等；`row_slots/row_tokens/row_pages` 切片正确；`page_size=1` 与 `>1` 均覆盖。

**U2 批量聚合**：`gather_input_ids/gather_positions/gather_token_mapping/gather_write_mapping/gather_out_loc` 与手算结果一致；`build_attn_metadata` 覆盖 `fa.py:84-90` 三个分支（max_seqlen_q==1、全零 cached_len、部分命中）。

**U3 RadixPrefixCache 状态机**：`insert_prefix`/`match_prefix`/`lock_handle(unlock=False/True)` 的 refcount 迁移（0→1→0）；`split_at` 正确切分并保留子节点 value；`get_matched_indices` 从根到叶顺序拼接；LRU timestamp 更新；`evict` 只逐出 `ref_count==0` 的叶节点且返回的槽位不重叠。

**U4 `allocate_paged`**：页对齐、无重叠、free 耗尽时 evict 路径（扩展现有 `test_cache_allocate.py` 的用例到新接口）。

**U5 `cache_req` 六区间**：①重复槽位去重（`[old_handle.cached_len, cached_len)` 释放）；②finished 时尾部释放（`[new_handle.cached_len, req.cached_len)`）；③not-finished 时换 handle + lock 保留尾部；④available_size 账本守恒（`evictable + free*page_size`）。

**U6 `_add_one_req` chunk 边界**：`chunk_size == remain_len`（最后一 chunk → 普通 Req）vs `<`（→ ChunkedReq）；`token_budget` 与 `reserved_size` 记账；ChunkedReq `can_decode == False`（`prefill.py:28`）。

**U7 Req 不变量**：`complete_one` 推进后 `cached_len ≤ device_len ≤ max_device_len`；`append_host` 只作用于可 decode 请求。

### 6.3 集成测试

**I1 CPU 进程内驱动（无 GPU）**：构造 CPU `Context`（CPU page_table + CPU radix + 假的 `MHAKVCache`），用一个确定性假 forward（如 `next_token = input_ids[-1] + 1 mod V`），驱动 `schedule_next_batch → _prepare_batch → 假 forward → _process_last_data` 循环。每轮断言：KV 写入预期槽位、`out_loc` 与主视图一致、前缀共享命中（第二个同前缀请求 match）、finished 请求槽位回收、`check_integrity` 通过。

**I2 GPU dummy-weight 端到端**（沿用 `test_pp_inference.py` 模式）：`LLM(use_dummy_weight=True)`，greedy 采样，重构前后生成结果逐 token 相等（存 golden 文件）。

**I3 前缀共享端到端**：两个请求共享长前缀，断言第二个请求命中缓存且结果与不共享时一致。

**I4 chunked resume 端到端**：长请求分多轮 chunk prefill，输出与单次 prefill 完全一致。

**I5 PP 切片**：`layer_offset` 下 `build_attn_metadata` 的 page_table 切片正确（多 stage 与单 stage 的 KV 布局一致）。

### 6.4 非功能性注意事项

- 单元测试全部 CPU，不依赖 GPU/权重下载；GPU e2e 才用 dummy weight。
- 确定性：固定 seed + greedy 采样。
- 复用现有 fixture：`tests/conftest.py::_reset_tp_info`、`test_cache_allocate.py::reset_global_ctx`。
- 覆盖目标：算术转换、`cache_req` 各分支、`allocate_paged`、radix 状态机、`build_attn_metadata` 分支。

## 7. 迁移验收标准

1. 现有测试（`test_cache_allocate.py`、调度测试、PP 测试）在 P1-P5 每阶段后全绿。
2. 新增单测 U1-U7 覆盖 §6.1 因子矩阵的每个组合。
3. CPU 集成驱动 I1 每轮 `check_integrity` 通过。
4. GPU e2e I2 重构前后输出逐 token 相等。

## 8. 决策记录：为什么 cache_req 不做逐 chunk 入树

讨论中确认：`cache_req` 保持"prefill 完成时一次性入树"（`scheduler.py:192`，`finished=False`），**不做逐 chunk 入树**。理由：

1. 不插树数据也可用——KV 已存在请求私有槽位，靠主视图可寻址；`req.cached_len` 已记录计算边界。radix 的唯一价值（跨请求共享 + 可 evict）在请求 prefill 进行中都不适用。
2. 内存账本无收益——请求存活期其槽位既不 evictable 也不算 free；入树 + lock 后仍不可 evict。
3. 树维护成本——逐 chunk 插会造成中间节点碎片、反复 lock/unlock/去重。
4. 收益窗口近零——FIFO + prefill-first 下，能命中局部前缀的请求恰好被堵在长请求后面。

`req.cached_len` 与 `handle.cached_len` 两个数因此分开维护：可共享边界只在有意义的时间点收敛到计算边界。

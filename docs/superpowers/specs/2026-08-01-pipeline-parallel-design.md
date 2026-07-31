# 简单流水线并行（Pipeline Parallelism）设计

日期：2026-08-01
分支：`feat/pp-int4`

## 目标

**容量优先**：把单卡装不下的模型拆到多张 GPU 上运行。正确性优先，性能其次。v1 不做 microbatch 重叠、不做异步流水，全部同步锁步。

## 已确认的关键决策

| 决策 | 结论 |
|---|---|
| 目标 | 容量：模型太大单卡装不下 |
| 流水线级数 | 通用 N 级线性链（配置指定），用现有 gpu0/gpu1 两卡验证 |
| 每级并行度 | 纯 PP，每级恰好一张 GPU，不做级内 TP |
| 启动方式 | 单入口自动拉起：主进程 = stage0，`multiprocessing` spawn 其余 stage |
| 调度模型 | **复制式调度**：每个 stage 跑完整 Scheduler，确定性锁步 |
| 通信 | gloo：控制面 broadcast_object_list / 张量面相邻 stage send-recv |
| 同步 | 同步锁步，阻塞式 recv 即同步信号 |
| 验证判据 | 宽松：greedy 短序列前 K 个 token 一致 + 输出非乱码 + 跑两遍完全一致 |

## 架构

**复制式调度 + gloo 点对点，同步锁步流水线。**

每个 stage 是一个独立进程，跑一份完整的 `Engine` + `Scheduler`，但模型只实例化/加载本地层切片。所有 stage 的调度状态（req 集合、token_pool、page_table）通过确定性调度 + 消息广播保持逐位一致。

数据流（每轮迭代）：

```
stage0:  embed(input_ids) → layers[0:L0) ──send(x,residual)──▶ stage1
stage1:  ──recv(x,residual)──▶ layers[L0:L1) ──send(x,residual)──▶ ... ──▶ stageN-1
stageN-1:──recv(x,residual)──▶ layers[Lm:end) → norm → lm_head → sample
                    └── broadcast(next_tokens) 回所有 stage ──▶ 更新 req/token_pool
```

## 1. 配置结构

```python
@dataclass(frozen=True)
class PPStage:
    gpu: int                        # CUDA 设备号（相对 CUDA_VISIBLE_DEVICES）
    layer_range: tuple[int, int]    # 全局层区间 [start, end)，连续覆盖 [0, num_layers)

@dataclass(frozen=True)
class PPConfig:
    stages: list[PPStage]           # 至少 2 个 stage
    distributed_addr: str = "tcp://127.0.0.1:2345"  # 可配置，避开写死的 2333
```

语义：**stage0 恒为首级（embed）**、**最后一个 stage 恒为末级（norm + lm_head + 采样）**、中间 stage 纯算层。layer_range 必须连续覆盖 `[0, num_layers)`，GPU 号必须互不相同。

调用方式：

```python
llm = LLM("Qwen/Qwen3-0.6B", pp_config=PPConfig(stages=[
    PPStage(gpu=0, layer_range=(0, 14)),
    PPStage(gpu=1, layer_range=(14, 28)),
]))
```

## 2. 进程拓扑与启动

- 主进程 = stage0。`LLM` 检测到 `pp_config` 时，用 `multiprocessing.get_context("spawn")` 拉起 stage1..N-1 子进程。
- 每个进程（含主进程）初始化一个 **gloo 进程组**：`rank = stage_id`、`world_size = N`、地址用 `PPConfig.distributed_addr`。gloo rendezvous 本身就是启动屏障。
- 设备号取 `PPStage.gpu`（不是 rank）。
- 子进程 entry：`pp_stage_main(config, stage_id)`——构造 `Scheduler` + 跑 `run_forever()`。
- 生命周期：rank0 的 `generate()` 结束 → `broadcast_object_list([ExitMsg])` → 各 stage 收到后按现有 `ExitMsg→KeyboardInterrupt` 机制退出 → rank0 `join` 子进程并检查 returncode。
- **注意**：PP 要求运行时所有 stage 的 GPU 同时可见（不能只 `CUDA_VISIBLE_DEVICES=1`）。`PPStage.gpu` 是相对可见设备集的索引。

## 3. 模型切片与权重加载

- 每个 stage **完整模型照常建在 meta**（现有 `with torch.device("meta")` 路径不变），`load_state_dict(strict=False)` 只喂**本地层 + 角色相关**权重；非本地参数停留 meta（零显存）。
- 权重过滤复用流式 `load_weight`（它本来就是迭代器）：按 key 过滤——
  - `model.layers.{i}.*` 中 `i ∈ [layer_start, layer_end)`
  - 首级追加 `model.embed_tokens.*`
  - 末级追加 `model.norm.*` + `lm_head.*`
  - **tie_word_embeddings**：末级若 tied，`lm_head` 即 `embed_tokens.weight`，故末级**也要加载 embed_tokens 权重**（不做 embedding，仅作 tied lm_head 用）
- 新增 `PPModelWrapper`（`models/pp.py`），stage 感知 forward：
  - 首级：`x = embed(input_ids)` → 本地层（residual 流）→ send
  - 中间：recv → 本地层 → send
  - 末级：recv → 本地层 → `norm` → `lm_head` → 返回 logits
- 不需要改任何模型类（Qwen3/llama/mistral/qwen2/qwen3_moe 结构一致：embed、layers、norm、lm_head）。

## 4. KV cache 切片

- 每 stage 的 KV pool 只分配 `num_local_layers` 层；`_determine_num_pages` 的 `cache_per_page` 按本地层数算。
- attention 传**全局 layer_id**，故 KV pool 记录 `layer_offset = layer_start`，`k_cache(global_id)` / `store_kv(..., global_id)` 内部减 offset——**模型和 attention 代码零改动**。
- `num_pages` 取全 stage **最小值**（gloo allreduce MIN），保证所有 stage 页面索引一致（同一 token 的 KV 在各级同页面号）。
- 跳过现有"跨 rank 显存不平衡报错"检查——异构卡（12GB/16GB）本来就不同，MIN 已自然处理。

## 5. 通信协议（每轮迭代）

所有 stage 按**相同的集体操作顺序**锁步：

1. **消息广播**：rank0 的 `receive_msg()` 拿到新请求（可能为空）→ `broadcast_object_list` 广播给所有 stage；其他 stage 阻塞收。**rank0 每轮都广播（哪怕空列表）**——既是消息同步也是全流水线屏障，保证调度状态一致。
2. **调度**：各 stage 独立 `_schedule_next_batch()`（确定性 → 相同 batch）。
3. **张量前向**（相邻 stage 点对点，链状无环）：先传 int64 shape 头（recv 缓冲需预分配），再传 `(x, residual)` 两个 `[B*S, H]` 张量。
4. **next_tokens 广播**：末级 `sampler.sample()` 后 `dist.broadcast(next_tokens, src=last)` 给所有 stage。
5. **结果处理**：所有 stage 用相同 next_tokens 更新 req 状态、token_pool、释放 KV 页面。

集体顺序统一为 `[msg-broadcast] → [next_tokens-broadcast]`，无死锁。

gloo 的 send/recv 传 CUDA 张量内部走 host 中转（device→host→PCIe→host→device），即"简单 PCIe 通信"，对 4070+V100 异构卡最稳（P2P 多半不可用）。

## 6. Engine / Scheduler 改造

- `engine.forward_batch` 按 stage 分支：末级正常采样；非末级 `model.forward()` 返回 None → 阻塞收 next_tokens 广播 → 构造 ForwardOutput。
- **强制关 CUDA graphs**（`cuda_graph_max_bs=0`；graph capture 不能横跨通信）。
- **强制 `normal_loop`**（禁用 overlap scheduling；锁步下重叠会引入跨 stage 竞态）。
- `_init_communication`：PP 模式只建一个 gloo WORLD 组（N 个 stage），跳过 pynccl/TP；`set_tp_info(0,1)` 不变。
- 设备号从 `PPStage.gpu` 取，不用 rank。
- `_sync_get_memory`：保留跨 stage MIN allreduce 取页面数，跳过不平衡报错。
- `Scheduler.receive_msg` 是唯一消息流改动点：rank0 原样（offline 读 pending_requests），其他 stage 换成"收 rank0 广播"。

## 7. 验证方案

1. **正确性（宽松判据）**：Qwen3-0.6B，2 级 PP（gpu0 `[0,14)` + gpu1 `[14,28)`），与单卡参考比较：greedy 短序列**前 5 个 token** 与参考逐位一致 + 输出非乱码。
2. **确定性**：同一 PP 配置跑两遍 → 输出完全一致。
3. **容量**：跑一个单卡放不下的层分配，确认每卡只持有本地层权重。
4. **回归**：非 PP 路径（现有 `LLM` 调用）不受影响。

## 涉及文件（预估）

| 文件 | 改动 |
|---|---|
| `python/minisgl/distributed/pp.py` | **新增**：PPConfig/PPStage/PPInfo、通信助手（shape 头 send/recv、广播） |
| `python/minisgl/models/pp.py` | **新增**：PPModelWrapper、权重过滤、stage 角色判定 |
| `python/minisgl/engine/config.py` | 加 `pp_config` 字段到 EngineConfig |
| `python/minisgl/engine/engine.py` | stage 感知 init（设备/通信/KV）、forward_batch 分支、关 graphs |
| `python/minisgl/llm/llm.py` | spawn/join 子进程、ExitMsg 广播 |
| `python/minisgl/scheduler/scheduler.py` | receive_msg 替换（非 rank0）、强制 normal_loop |
| `python/minisgl/kvcache/mha_pool.py` | `layer_offset` 偏移映射 |
| 测试脚本 | 2 级 PP 正确性 + 确定性验证 |

## 范围外（v1 不做）

- microbatch 流水重叠（1F1B / GPipe schedule）
- 级内 TP（PP × TP 组合）
- 异步通信 / 多路缓冲
- 非离线（server）模式的 PP 接入

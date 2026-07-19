# V100 适配计划：用 Triton 替换 FlashInfer / sgl_kernel 算子

## Context

V100 是 SM70 (Volta) 架构。mini-sglang 中两个外部算子库都不支持 SM70：
- **FlashInfer**：要求 SM75+（使用了 CUTLASS DSL）
- **sgl_kernel.flash_attn**（Flash Attention 3）：要求 SM80+（`is_fa3_supported()` 明确检查 `device_capability[0] == 8 or 9`）

需要用 Triton（已验证在 V100 上可用，版本 3.5.1）重写**所有**依赖这两个库的算子。

## 需要替换的算子总览（共 11 个 API，5 个类别）

### 第零组：Attention（核心，每层调用 1 次）— 最高复杂度
**当前依赖**: `sgl_kernel.flash_attn.flash_attn_with_kvcache` (FA3, SM80+)
**文件**: `python/minisgl/attention/fa.py` 中的 `_fa_sgl_impl()`

这是整个推理流程的核心算子。需要实现一个完整的 **Paged KV Cache Attention** Triton kernel。

接口参考（来自 `fa.py` 的 `_fa_sgl_impl`）：
```python
flash_attn_with_kvcache(
    q,              # (total_q_tokens, num_qo_heads, head_dim)
    k_cache,        # (num_pages, page_size, num_kv_heads, head_dim)
    v_cache,        # (num_pages, page_size, num_kv_heads, head_dim)
    page_table,     # (batch_size, max_pages_per_seq) int32
    cache_seqlens,  # (batch_size,) int32 — 每个请求的 KV 总长度
    cu_seqlens_q,   # (batch_size+1,) int32 — Q 的累积长度
    cu_seqlens_k,   # (batch_size+1,) int32 — K 的累积长度
    max_seqlen_q,   # int
    softmax_scale,  # float = head_dim ** -0.5
    causal=True,
)
```

功能要求：
- **Paged attention**：通过 `page_table` 间接寻址 KV cache
- **Variable-length**：通过 `cu_seqlens_q/k` 支持不同长度的请求组成一个 batch
- **GQA**：支持 `num_qo_heads > num_kv_heads`（如 Qwen3-0.6B: 32 qo_heads, 8 kv_heads）
- **Causal mask**：prefill 时需要因果掩码；decode 时 q_len=1 自动无掩码
- **Prefill + Decode**：同一 kernel 处理两种模式

### 第一组：RMSNorm（每层调用 2 次）
**当前依赖**: `flashinfer.rmsnorm`, `flashinfer.fused_add_rmsnorm`
**文件**: `python/minisgl/layers/norm.py`

| API | 说明 |
|-----|------|
| `rmsnorm(x, weight, eps, out=None)` | 标准 RMSNorm |
| `fused_add_rmsnorm(x, residual, weight, eps)` | 融合 residual add + RMSNorm（原地操作） |

调用位置：每个 decoder layer 的 `input_layernorm`、`post_attention_layernorm`，以及最终 `norm`。
- 输入：`(tokens, hidden_size)`，dtype=fp16/bf16
- weight：`(hidden_size,)`

### 第二组：Activation（每层调用 1 次）
**当前依赖**: `flashinfer.silu_and_mul`, `flashinfer.gelu_and_mul`
**文件**: `python/minisgl/layers/activation.py`

| API | 说明 |
|-----|------|
| `silu_and_mul(x, out=None)` | SiLU(x[:, :N]) * x[:, N:] |
| `gelu_and_mul(x, out=None)` | GELU(x[:, :N]) * x[:, N:] |

调用位置：`GatedMLP.forward()` 中的 `act_fn`。
- 输入：`(tokens, 2 * intermediate_size)` → 输出：`(tokens, intermediate_size)`

### 第三组：RoPE（每层调用 1 次）
**当前依赖**: `flashinfer.apply_rope_with_cos_sin_cache_inplace`
**文件**: `python/minisgl/layers/rotary.py`

| API | 说明 |
|-----|------|
| `apply_rope_with_cos_sin_cache_inplace` | 原地应用旋转位置编码 |

调用位置：`AttentionLayer.forward()` 中对 Q、K 的 RoPE。
- positions: `(tokens,)` int32
- query: `(tokens, num_qo_heads * head_dim)` 原地修改
- key: `(tokens, num_kv_heads * head_dim)` 原地修改
- cos_sin_cache: `(max_position, rotary_dim)` float32
- head_size: 64/128/256/512

### 第四组：Sampling（每 decode step 调用 1 次）
**当前依赖**: `flashinfer.sampling.*`
**文件**: `python/minisgl/engine/sample.py`

| API | 说明 |
|-----|------|
| `softmax(logits, temperatures)` | 温度缩放 softmax |
| `sampling_from_probs(probs)` | 从概率分布采样 |
| `top_k_sampling_from_probs(probs, top_k)` | top-k 采样 |
| `top_p_sampling_from_probs(probs, top_p)` | top-p (nucleus) 采样 |
| `top_k_top_p_sampling_from_probs(probs, top_k, top_p)` | 组合 top-k + top-p |

调用位置：`Sampler.sample()`，仅 decode 阶段。
- logits/probs: `(batch_size, vocab_size)` float32
- temperatures/top_k/top_p: `(batch_size,)`

## 实现方案

### 新建文件（5 个）

1. **`python/minisgl/attention/triton_backend.py`** — Triton Attention Backend
   - `TritonAttnMetadata`（类似 `FAMetadata`，使用 GPU tensor）
   - `TritonBackend(BaseAttnBackend)`（实现全部 5 个抽象方法）
   - `_triton_attn_impl()` — 调用 Triton kernel 的封装函数

2. **`python/minisgl/kernel/triton/attention.py`** — Triton Paged Attention Kernel
   - `paged_attention_forward()` — 主入口函数
   - `@triton.jit _paged_attn_kernel` — 核心 kernel
     - 每个 program 处理一个 (request, q_head) 对
     - 通过 page_table 间接读取 KV cache
     - 支持 GQA（多个 q_head 映射同一 kv_head）
     - causal mask（prefill 时）
     - online softmax（避免全量 QK^T 的内存开销）

3. **`python/minisgl/kernel/triton/norm.py`** — Triton RMSNorm kernel
   - `rmsnorm(x, weight, eps, out=None) -> Tensor`
   - `fused_add_rmsnorm(x, residual, weight, eps) -> None`

4. **`python/minisgl/kernel/triton/activation.py`** — Triton SiLU/GELU + mul kernel
   - `silu_and_mul(x, out=None) -> Tensor`
   - `gelu_and_mul(x, out=None) -> Tensor`

5. **`python/minisgl/kernel/triton/rotary.py`** — Triton RoPE kernel
   - `apply_rope_with_cos_sin_cache_inplace(positions, query, key, head_size, cos_sin_cache) -> None`

6. **`python/minisgl/kernel/triton/sampling.py`** — Triton sampling kernel
   - `softmax_with_temperature(logits, temperatures) -> Tensor`
   - `sampling_from_probs(probs) -> Tensor`
   - `top_k_sampling_from_probs(probs, top_k) -> Tensor`
   - `top_p_sampling_from_probs(probs, top_p) -> Tensor`
   - `top_k_top_p_sampling_from_probs(probs, top_k, top_p) -> Tensor`

### 修改文件（7 个）

7. **`python/minisgl/attention/__init__.py`** — 注册 `"triton"` backend
   ```python
   @SUPPORTED_ATTENTION_BACKENDS.register("triton")
   def create_triton_backend(config):
       from .triton_backend import TritonBackend
       return TritonBackend(config)
   ```

8. **`python/minisgl/engine/engine.py`** — 修改 auto-select 逻辑
   - SM70 (V100): 选择 `"triton"` backend
   - SM75-SM79: 选择 `"fi"` (FlashInfer 支持 SM75+)
   - SM80+: 保持现有逻辑

9. **`python/minisgl/layers/norm.py`** — 将 `from flashinfer import rmsnorm` 替换为 Triton 版本
10. **`python/minisgl/layers/activation.py`** — 将 `from flashinfer import silu_and_mul` 替换为 Triton 版本
11. **`python/minisgl/layers/rotary.py`** — 将 `from flashinfer import apply_rope_with_cos_sin_cache_inplace` 替换为 Triton 版本
12. **`python/minisgl/engine/sample.py`** — 将 `import flashinfer.sampling` 替换为 Triton 版本
13. **`python/minisgl/kernel/utils.py`** — 修复 TVM FFI 的 `nvidia-smi` 架构检测问题

### 不需要修改的部分

- **Embedding**：使用自研 TVM FFI kernel（`index.cu`），不依赖 FlashInfer。只需修复架构检测。
- **Linear layers**：使用 `torch.nn.functional.linear`，不依赖 FlashInfer。
- **KV cache / Page table / Scheduler**：不涉及 FlashInfer。
- **MoE kernels**：Triton 已实现（`kernel/triton/fused_moe.py`），不依赖 FlashInfer。

## Kernel 实现细节

### Attention Triton Kernel（最复杂）

采用 **online softmax** 策略，避免将完整的 QK^T 矩阵物化到内存：

```
每个 program 处理一个 (request_idx, q_head_idx) 对：

1. 确定映射：
   - kv_head_idx = q_head_idx // (num_qo_heads // num_kv_heads)  (GQA 映射)
   - q_start = cu_seqlens_q[request_idx]
   - q_end = cu_seqlens_q[request_idx + 1]
   - k_len = cache_seqlens[request_idx]

2. 遍历 q tokens（q_start 到 q_end）：
   对每个 q token:
     a. 加载 q[q_pos, q_head_idx, :] → q_vec (head_dim)
     b. 初始化 online softmax: m_prev = -inf, l_prev = 0, acc = zeros(head_dim)

     c. 遍历 k positions（0 到 k_len），按 BLOCK_K 分块：
        - 通过 page_table[request_idx, k_pos] 获取物理位置
        - 加载 k_cache[phys_pos, kv_head_idx, :] → k_vec
        - 计算 score = dot(q_vec, k_vec) * softmax_scale
        - 如果 causal 且 k_pos > q_pos + cached_len: score = -inf
        - Online softmax 更新：
          m_new = max(m_prev, score)
          l_new = l_prev * exp(m_prev - m_new) + exp(score - m_new)
          acc = acc * (l_prev * exp(m_prev - m_new) / l_new) + exp(score - m_new) / l_new * v_vec
          m_prev = m_new, l_prev = l_new

     d. 输出 out[q_pos, q_head_idx, :] = acc
```

关键优化：
- 每个 program 处理一个 (request, head) 对，最大化并行度
- Online softmax 避免物化完整的 attention score 矩阵
- page_table 间接寻址支持 paged KV cache
- GQA 通过 `kv_head_idx = q_head_idx // group_size` 映射

### RMSNorm Triton kernel
```
每个 program 处理一行 (token)：
1. 加载 weight 向量
2. 计算 sum(x^2) / hidden_size + eps
3. 计算 rsqrt
4. 输出 x * rsqrt * weight
block_size = next_power_of_2(hidden_size)
```

### fused_add_rmsnorm Triton kernel
```
每个 program 处理一行：
1. 加载 x 和 residual
2. residual = x + residual (原地写回)
3. 计算 rmsnorm(residual) 写入 x
```

### SiLU_and_mul Triton kernel
```
每个 program 处理一行：
1. 加载 x[:, :N] 和 x[:, N:]
2. silu(a) = a * sigmoid(a)
3. 输出 silu(a) * b
```

### RoPE Triton kernel
```
每个 program 处理一个 (token, head) 对：
1. 加载 positions[token] → pos
2. 从 cos_sin_cache[pos] 加载 cos, sin
3. 对 head_dim 维度应用旋转：q' = q * cos + rotate_half(q) * sin
```

### Sampling Triton kernels
- softmax_with_temperature: 标准 softmax + 温度缩放，每行一个 program
- sampling_from_probs: CDF 采样，每行一个 program
- top_k: 部分排序 + 采样
- top_p: 累积概率截断 + 采样

## 改动规模评估

| 类别 | 新增代码量 | 新建文件 | 修改文件 | 复杂度 |
|------|-----------|---------|---------|--------|
| **Attention kernel** | **~300 行** | **2** | **2** | **高** |
| RMSNorm kernels | ~80 行 | 1 | 1 | 中 |
| Activation kernels | ~60 行 | 1 | 1 | 低 |
| RoPE kernel | ~80 行 | 1 | 1 | 中 |
| Sampling kernels | ~200 行 | 1 | 1 | 中-高 |
| Engine 配置修改 | ~15 行 | 0 | 2 | 低 |
| TVM FFI 架构修复 | ~5 行 | 0 | 1 | 低 |
| **总计** | **~740 行新代码** | **6 新建** | **9 修改** | |

## 实现顺序建议

1. **TVM FFI 架构修复**（`kernel/utils.py`）— 解决编译问题，让自研 kernel 能在 V100 上运行
2. **RMSNorm**（`kernel/triton/norm.py` + `layers/norm.py`）— 最基础，每层都用
3. **Activation**（`kernel/triton/activation.py` + `layers/activation.py`）— 简单，快速验证
4. **RoPE**（`kernel/triton/rotary.py` + `layers/rotary.py`）— 每层都用
5. **Attention kernel**（`kernel/triton/attention.py` + `attention/triton_backend.py` + `attention/__init__.py`）— 最复杂，核心功能
6. **Sampling**（`kernel/triton/sampling.py` + `engine/sample.py`）— 仅 decode 使用
7. **Engine 配置**（`engine/engine.py`）— 最后调整 auto-select

## 验证方案

1. **单元测试**：用 `CUDA_VISIBLE_DEVICES=1 TVM_FFI_CUDA_ARCH_LIST="7.0"` 启动 shell 模式
2. **功能验证**：发送简单 prompt 验证推理结果正确
3. **性能对比**：与 RTX 4070 SUPER (FlashInfer) 对比推理速度
4. **回归测试**：确保 RTX 4070 SUPER 上的行为不受影响（FlashInfer 路径不变）

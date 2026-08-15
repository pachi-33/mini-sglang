from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch
import torch.nn.functional as F
from minisgl.core import get_global_ctx
from minisgl.layers import (
    BaseOP,
    LinearReplicated,
    OPList,
    ParallelLMHead,
    RMSNormGated,
    RMSNormPlusOne,
    RMSNormPlusOneFused,
    VocabParallelEmbedding,
    get_rope,
)
from minisgl.layers.linear import AutoRoundLinear

from .base import BaseLLMModel

if TYPE_CHECKING:
    from .config import ModelConfig


# ---------------------------------------------------------------------------
# GatedDeltaNet rule functions, copied VERBATIM from the reference harness
# (ref_qwen3_5.py). Input convention: query/key/value as (B, T, H, D), g/beta
# as (B, T, H) with B=1. They l2norm per-head internally and transpose to
# (B, H, T, D). Return core_attn_out (B, T, H, V) in query.dtype and
# last_recurrent_state (B, H, K, V) fp32.
# ---------------------------------------------------------------------------


def l2norm(x: torch.Tensor, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def torch_recurrent_gated_delta_rule(query, key, value, g, beta, initial_state, output_final_state):
    initial_dtype = query.dtype
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale
    core_attn_out = torch.zeros(
        batch_size, num_heads, sequence_length, v_head_dim, dtype=value.dtype, device=value.device
    )
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    for i in range(sequence_length):
        q_t, k_t, v_t = query[:, :, i], key[:, :, i], value[:, :, i]
        g_t = g[:, :, i].exp().unsqueeze(-1).unsqueeze(-1)
        beta_t = beta[:, :, i].unsqueeze(-1)
        last_recurrent_state = last_recurrent_state * g_t
        kv_mem = (last_recurrent_state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta_t
        last_recurrent_state = last_recurrent_state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_attn_out[:, :, i] = (last_recurrent_state * q_t.unsqueeze(-1)).sum(dim=-2)
    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


def torch_chunk_gated_delta_rule(query, key, value, g, beta, chunk_size=64, initial_state=None,
                                 output_final_state=False):
    initial_dtype = query.dtype
    query = l2norm(query, dim=-1, eps=1e-6)
    key = l2norm(key, dim=-1, eps=1e-6)
    query, key, value, beta, g = [
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    ]
    batch_size, num_heads, sequence_length, k_head_dim = key.shape
    v_head_dim = value.shape[-1]
    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    query = F.pad(query, (0, 0, 0, pad_size))
    key = F.pad(key, (0, 0, 0, pad_size))
    value = F.pad(value, (0, 0, 0, pad_size))
    beta = F.pad(beta, (0, pad_size))
    g = F.pad(g, (0, pad_size))
    total_sequence_length = sequence_length + pad_size
    scale = 1 / (query.shape[-1] ** 0.5)
    query = query * scale

    v_beta = value * beta.unsqueeze(-1)
    k_beta = key * beta.unsqueeze(-1)
    query, key, value, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], -1, chunk_size, x.shape[-1]) for x in (query, key, value, k_beta, v_beta)
    ]
    g = g.reshape(g.shape[0], g.shape[1], -1, chunk_size)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=0)

    g = g.cumsum(dim=-1)
    decay_mask = ((g.unsqueeze(-1) - g.unsqueeze(-2)).tril().exp().float()).tril()
    attn = -((k_beta @ key.transpose(-1, -2)) * decay_mask).masked_fill(mask, 0)
    for i in range(1, chunk_size):
        row = attn[..., i, :i].clone()
        sub = attn[..., :i, :i].clone()
        attn[..., i, :i] = row + (row.unsqueeze(-1) * sub).sum(-2)
    attn = attn + torch.eye(chunk_size, dtype=attn.dtype, device=attn.device)
    value = attn @ v_beta
    k_cumdecay = attn @ (k_beta * g.exp().unsqueeze(-1))
    last_recurrent_state = (
        torch.zeros(batch_size, num_heads, k_head_dim, v_head_dim, dtype=value.dtype, device=value.device)
        if initial_state is None
        else initial_state.to(value)
    )
    core_attn_out = torch.zeros_like(value)
    mask = torch.triu(torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=query.device), diagonal=1)
    for i in range(0, total_sequence_length // chunk_size):
        q_i, k_i, v_i = query[:, :, i], key[:, :, i], value[:, :, i]
        attn = q_i @ k_i.transpose(-1, -2) * decay_mask[:, :, i]
        v_prime = (k_cumdecay[:, :, i]) @ last_recurrent_state
        v_new = v_i - v_prime
        attn_inter = (q_i * g[:, :, i, :, None].exp()) @ last_recurrent_state
        core_attn_out[:, :, i] = attn_inter + attn @ v_new
        last_recurrent_state = (
            last_recurrent_state * g[:, :, i, -1, None, None].exp()
            + (k_i * (g[:, :, i, -1, None] - g[:, :, i]).exp()[..., None]).transpose(-1, -2) @ v_new
        )
    if not output_final_state:
        last_recurrent_state = None
    core_attn_out = core_attn_out.reshape(core_attn_out.shape[0], core_attn_out.shape[1], -1, core_attn_out.shape[-1])
    core_attn_out = core_attn_out[:, :, :sequence_length]
    core_attn_out = core_attn_out.transpose(1, 2).contiguous().to(initial_dtype)
    return core_attn_out, last_recurrent_state


# ---------------------------------------------------------------------------
# Qwen3.5 GatedDeltaNet depthwise conv1d helper.
# ---------------------------------------------------------------------------


class _Qwen3Conv1d(BaseOP):
    """Depthwise conv1d over the concatenated (k | k | v) mixed projection."""

    def __init__(self, conv_dim: int, conv_kernel: int):
        self.conv_dim = conv_dim
        self.conv_kernel = conv_kernel
        self.weight = torch.empty(conv_dim, 1, conv_kernel)

    def forward(self, x: torch.Tensor, padding: int) -> torch.Tensor:
        return F.conv1d(x, self.weight, padding=padding, groups=self.conv_dim)


class Qwen3NextMLP(BaseOP):
    def __init__(self, config: ModelConfig):
        self.gate_proj = AutoRoundLinear(config.hidden_size, config.intermediate_size)
        self.up_proj = AutoRoundLinear(config.hidden_size, config.intermediate_size)
        self.down_proj = AutoRoundLinear(config.intermediate_size, config.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj.forward(
            F.silu(self.gate_proj.forward(x)) * self.up_proj.forward(x)
        )


class Qwen3NextLinearAttn(BaseOP):
    """Qwen3.5 linear-attention layer (GatedDeltaNet)."""

    def __init__(self, config: ModelConfig, layer_id: int):
        self.layer_id = layer_id
        self.num_k_heads = config.num_k_heads
        self.num_v_heads = config.num_v_heads
        self.head_k_dim = config.head_k_dim
        self.head_v_dim = config.head_v_dim
        self.key_dim = config.num_k_heads * config.head_k_dim
        self.value_dim = config.num_v_heads * config.head_v_dim
        self.conv_dim = self.key_dim * 2 + self.value_dim
        self.conv_kernel = config.conv1d_kernel_size
        self.hidden = config.hidden_size

        self.in_proj_qkv = AutoRoundLinear(config.hidden_size, self.conv_dim)
        self.in_proj_z = AutoRoundLinear(config.hidden_size, self.value_dim)
        self.in_proj_b = LinearReplicated(config.hidden_size, config.num_v_heads, has_bias=False)
        self.in_proj_a = LinearReplicated(config.hidden_size, config.num_v_heads, has_bias=False)
        self.out_proj = AutoRoundLinear(self.value_dim, config.hidden_size)
        self.norm = RMSNormGated(config.head_v_dim, eps=config.rms_norm_eps)
        self.conv1d = _Qwen3Conv1d(self.conv_dim, self.conv_kernel)
        self.A_log = torch.empty(config.num_v_heads)
        self.dt_bias = torch.empty(config.num_v_heads)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        batch = ctx.batch
        pool = ctx.gated_delta_state
        assert pool is not None, "linear-attention requires ctx.gated_delta_state pool"

        metadata = batch.attn_metadata
        cu = metadata.cu_seqlens_q
        reqs = batch.padded_reqs
        is_decode = batch.is_decode

        conv_pool = pool.conv_state_of(self.layer_id)
        recur_pool = pool.recur_state_of(self.layer_id)

        out = torch.empty_like(x)
        for b in range(len(reqs)):
            lo = int(cu[b])
            hi = int(cu[b + 1])
            if lo == hi:
                continue
            seq_len = hi - lo
            slot = reqs[b].table_idx

            xs = x[lo:hi]

            mixed = self.in_proj_qkv.forward(xs)  # (seq, conv_dim)
            z = self.in_proj_z.forward(xs).reshape(seq_len, self.num_v_heads, self.head_v_dim)
            bv = self.in_proj_b.forward(xs)  # (seq, num_v_heads)
            av = self.in_proj_a.forward(xs)  # (seq, num_v_heads)
            beta = torch.sigmoid(bv)
            g = -self.A_log.float().exp() * F.softplus(av.float() + self.dt_bias)

            mt = mixed.transpose(0, 1)  # (conv_dim, seq)
            cst = conv_pool[slot]  # (conv_dim, conv_kernel)
            if is_decode:
                mt2 = torch.cat([cst, mt], dim=-1)
                conv_pool[slot].copy_(mt2[:, -self.conv_kernel :])
                o_conv = self.conv1d.forward(mt2.unsqueeze(0), padding=0)
                mt = F.silu(o_conv[:, :, -seq_len:]).squeeze(0)  # (conv_dim, seq)
            else:
                new_state = F.pad(mt, (self.conv_kernel - seq_len, 0))
                conv_pool[slot].copy_(new_state[:, : self.conv_kernel])
                o_conv = self.conv1d.forward(mt.unsqueeze(0), padding=self.conv_kernel - 1)
                mt = F.silu(o_conv[:, :, :seq_len]).squeeze(0)  # (conv_dim, seq)

            mt = mt.transpose(0, 1)  # (seq, conv_dim)
            query, key, value = torch.split(
                mt, [self.key_dim, self.key_dim, self.value_dim], dim=-1
            )
            query = query.reshape(seq_len, self.num_k_heads, self.head_k_dim)
            key = key.reshape(seq_len, self.num_k_heads, self.head_k_dim)
            value = value.reshape(seq_len, self.num_v_heads, self.head_v_dim)
            rep = self.num_v_heads // self.num_k_heads
            if rep > 1:
                query = query.repeat_interleave(rep, dim=1)
                key = key.repeat_interleave(rep, dim=1)

            # build (B=1, T, H, D) / (B=1, T, H) inputs for the rule
            q4 = query.unsqueeze(0)
            k4 = key.unsqueeze(0)
            v4 = value.unsqueeze(0)
            g4 = g.unsqueeze(0)
            bt4 = beta.unsqueeze(0)
            if is_decode:
                core, last = torch_recurrent_gated_delta_rule(
                    q4, k4, v4, g4, bt4,
                    initial_state=recur_pool[slot].unsqueeze(0),
                    output_final_state=True,
                )
            else:
                core, last = torch_chunk_gated_delta_rule(
                    q4, k4, v4, g4, bt4,
                    initial_state=None,
                    output_final_state=True,
                )
            recur_pool[slot].copy_(last[0])

            core = core.reshape(-1, self.head_v_dim)
            z = z.reshape(-1, self.head_v_dim)
            core = self.norm.forward(core, z)  # (seq * num_v_heads, head_v_dim)
            core = core.reshape(seq_len, self.value_dim)
            out[lo:hi] = self.out_proj.forward(core)
        return out


class Qwen3NextAttention(BaseOP):
    """Qwen3.5 full-attention layer (with output gate and per-head q/k norms)."""

    def __init__(self, config: ModelConfig, layer_id: int):
        self.layer_id = layer_id
        self.num_qo_heads = config.num_qo_heads
        self.num_kv_heads = config.num_kv_heads
        self.head_dim = config.head_dim

        self.q_proj = AutoRoundLinear(config.hidden_size, config.num_qo_heads * config.head_dim * 2)
        self.k_proj = AutoRoundLinear(config.hidden_size, config.num_kv_heads * config.head_dim)
        self.v_proj = AutoRoundLinear(config.hidden_size, config.num_kv_heads * config.head_dim)
        self.o_proj = AutoRoundLinear(config.num_qo_heads * config.head_dim, config.hidden_size)

        self.q_norm = RMSNormPlusOne(config.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNormPlusOne(config.head_dim, eps=config.rms_norm_eps)
        self.rotary = get_rope(
            head_dim=config.head_dim,
            rotary_dim=config.rotary_config.rotary_dim,
            max_position=config.rotary_config.max_position,
            base=config.rotary_config.base,
            rope_scaling=tuple(config.rotary_config.scaling.items())
            if config.rotary_config.scaling
            else None,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ctx = get_global_ctx()
        T = x.shape[0]
        # The checkpoint q_proj packs [q | gate] per head (interleaved), matching
        # the harness view (1, T, num_heads, head_dim*2) + chunk(2, dim=-1).
        qkv = self.q_proj.forward(x).view(T, self.num_qo_heads, self.head_dim * 2)
        q, gate = torch.chunk(qkv, 2, dim=-1)  # each (T, qo_heads, head_dim)
        k = self.k_proj.forward(x).view(T, self.num_kv_heads, self.head_dim)
        v = self.v_proj.forward(x).view(T, self.num_kv_heads, self.head_dim)

        self.q_norm.forward_inplace(q)
        self.k_norm.forward_inplace(k)

        # Rope and the KV store expect flat (T, num_heads * head_dim) inputs;
        # the attention backend takes q as 3D but k/v flat.
        q_flat = q.reshape(T, self.num_qo_heads * self.head_dim)
        k_flat = k.reshape(T, self.num_kv_heads * self.head_dim)
        v_flat = v.reshape(T, self.num_kv_heads * self.head_dim)
        q_flat, k_flat = self.rotary.forward(ctx.batch.positions, q_flat, k_flat)  # partial rope
        o = ctx.attn_backend.forward(
            q_flat.reshape(T, self.num_qo_heads, self.head_dim), k_flat, v_flat, self.layer_id, ctx.batch
        )  # (T, qo, head)
        o = (o * torch.sigmoid(gate)).view(T, self.num_qo_heads * self.head_dim)
        return self.o_proj.forward(o)


class Qwen3NextDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        self.layer_type = config.layer_types[layer_id]
        self.input_layernorm = RMSNormPlusOneFused(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNormPlusOneFused(
            config.hidden_size, eps=config.rms_norm_eps
        )
        self.mlp = Qwen3NextMLP(config)
        if self.layer_type == "linear_attention":
            self.linear_attn = Qwen3NextLinearAttn(config, layer_id)
        elif self.layer_type == "full_attention":
            self.self_attn = Qwen3NextAttention(config, layer_id)
        else:
            raise ValueError(self.layer_type)

    def forward(
        self, x: torch.Tensor, residual: torch.Tensor | None = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        x, residual = self.input_layernorm.forward(x, residual)
        x = (
            self.linear_attn.forward(x)
            if self.layer_type == "linear_attention"
            else self.self_attn.forward(x)
        )
        x, residual = self.post_attention_layernorm.forward(x, residual)
        x = self.mlp.forward(x)
        return x, residual


class Qwen3NextModel(BaseOP):
    def __init__(self, config: ModelConfig):
        self.embed_tokens = VocabParallelEmbedding(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
        )
        self.layers = OPList(
            [Qwen3NextDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)]
        )
        self.norm = RMSNormPlusOneFused(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens.forward(input_ids)
        residual: torch.Tensor | None = None
        for layer in self.layers.op_list:
            x, residual = layer.forward(x, residual)
        return self.norm.forward(x, residual)[0]


class Qwen3NextForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = Qwen3NextModel(config)
        self.lm_head = ParallelLMHead(
            num_embeddings=config.vocab_size,
            embedding_dim=config.hidden_size,
            tie_word_embeddings=False,
            tied_embedding=None,
        )
        super().__init__()

    def forward(self) -> torch.Tensor:
        output = self.model.forward(get_global_ctx().batch.input_ids)
        logits = self.lm_head.forward(output)
        return logits


__all__ = [
    "Qwen3NextForCausalLM",
    "Qwen3NextModel",
    "Qwen3NextDecoderLayer",
    "Qwen3NextLinearAttn",
    "Qwen3NextAttention",
    "Qwen3NextMLP",
    "torch_recurrent_gated_delta_rule",
    "torch_chunk_gated_delta_rule",
    "l2norm",
]

"""Reference harness for Qwen3.6-27B-int4 (AutoRound auto-gptq layout).

Loads the quantized safetensors, dequantizes INT4 weights with the confirmed
auto-round formula w[i,o] = scales[i//128,o] * (q(i,o) - (zeros(o)+1)), and runs
a pure-torch port of the Qwen3_5 text-LM forward (GatedDeltaNet + full attention)
to produce ground-truth generated tokens. Used as the baseline for mini-sglang.

Usage:  python ref_qwen3_5.py [--prompt "..." ] [--max-new-tokens 20] [--cuda N]
"""

import argparse
import glob
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from tokenizers import Tokenizer

MODEL_DIR = "/home/yaozhenyang/huggingface/Qwen3.6-27B-int4-AutoRound_fp16"

# ---------------- architecture constants (from text_config) ----------------
HIDDEN = 5120
N_LAYERS = 64
N_HEADS = 24
N_KV_HEADS = 4
HEAD_DIM = 256
INTER = 17408
VOCAB = 248320
EPS = 1e-6
ROPE_THETA = 10000000.0
ROTARY_DIM = 64  # int(HEAD_DIM * partial_rotary_factor=0.25)

NUM_K_HEADS = 16
NUM_V_HEADS = 48
HEAD_K_DIM = 128
HEAD_V_DIM = 128
CONV_KERNEL = 4
CONV_DIM = NUM_K_HEADS * HEAD_K_DIM * 2 + NUM_V_HEADS * HEAD_V_DIM  # 10240
KEY_DIM = NUM_K_HEADS * HEAD_K_DIM  # 2048
VALUE_DIM = NUM_V_HEADS * HEAD_V_DIM  # 6144

LAYER_TYPES = (
    ["linear_attention"] * 3 + ["full_attention"]
) * 16  # full-attn at idx 3,7,...,63

GROUP = 128
BITS = 4


class LazyWeights:
    """逐 key 懒加载：磁盘 15.6GB 打包权重不常驻 RAM，取单个张量时读一次。

    `__getitem__` 每次从 safetensors 文件读取并 `torch.from_numpy`（零拷贝包
    装 numpy buffer）；调用方 `.to(device)` 后本对象即释放，峰值内存只含当前
    层的打包权重 + 反量化临时量。所有 shard 的 file handle 保持打开（mmap）。
    """

    def __init__(self):
        self._shards = [
            safe_open(f, framework="numpy")
            for f in sorted(glob.glob(os.path.join(MODEL_DIR, "model-*.safetensors")))
        ]
        self._loc = {}
        for so in self._shards:
            for k in so.keys():
                assert k not in self._loc, f"duplicate key across shards: {k}"
                self._loc[k] = so

    def __len__(self):
        return len(self._loc)

    def __getitem__(self, key: str) -> torch.Tensor:
        return torch.from_numpy(self._loc[key].get_tensor(key))


def load_all():
    return LazyWeights()


def dequant(qweight: torch.Tensor, qzeros: torch.Tensor, scales: torch.Tensor):
    """auto-round / auto-gptq transposed INT4 -> fp16 W[in, out].

    Layout: qweight (in/8, out) int32 packs in-rows in groups of 8; qzeros
    (in/group, out/8) packs out-column zero-points in groups of 8.
    Dequant: w[i,o] = scales[i//group,o] * (q(i,o) - (zeros(o)+1)).
    """
    d = qweight.device
    out_size = qweight.shape[1]
    in_size = qweight.shape[0] * (32 // BITS)
    in_groups = in_size // GROUP

    # q_int: (in/8, out, 8) -> interleaved to (in, out)
    q_int = (
        (qweight.unsqueeze(2) >> (BITS * torch.arange(8, device=d)))
        & ((1 << BITS) - 1)
    ).transpose(1, 2).reshape(in_size, out_size).float()
    # zeros: (in/group, out/8, 8) -> (in/group, out)
    zeros = (
        (qzeros.unsqueeze(2) >> (BITS * torch.arange(8, device=d)))
        & ((1 << BITS) - 1)
    ).transpose(1, 2).reshape(in_groups, out_size).float()

    # fp32 dequant (matches mini-sglang AutoRoundLinear): keep maximal precision.
    w = (
        scales.float().unsqueeze(1)
        * (q_int.reshape(in_groups, GROUP, out_size) - (zeros.unsqueeze(1) + 1))
    ).reshape(in_size, out_size)
    return w


class QuantLinear:
    """x @ W with W stored as [in, out] fp32 (auto-round forward layout).

    forward mirrors mini-sglang AutoRoundLinear: fp32 matmul, output cast back to
    the input dtype.
    """

    def __init__(self, w: torch.Tensor):
        self.w = w

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return (x.float() @ self.w).to(x.dtype)


def make_qlinear(weights, prefix, device):
    return QuantLinear(
        dequant(
            weights[prefix + ".qweight"].to(device=device, dtype=torch.int32),
            weights[prefix + ".qzeros"].to(device=device, dtype=torch.int32),
            weights[prefix + ".scales"].to(device=device),
        )
    )


def rmsnorm_plus_one(x: torch.Tensor, w: torch.Tensor, eps=EPS) -> torch.Tensor:
    """Qwen3_5RMSNorm: output = rmsnorm(x) * (1 + w)."""
    xf = x.float()
    out = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * (1.0 + w.float())
    return out.to(x.dtype)


def rmsnorm_gated(x: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps=EPS) -> torch.Tensor:
    """Qwen3_5RMSNormGated: output = rmsnorm(x) * w * silu(z)."""
    input_dtype = x.dtype
    xf = x.float()
    normed = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (w.float() * normed.to(input_dtype) * F.silu(z.float())).to(input_dtype)


def l2norm(x: torch.Tensor, dim=-1, eps=1e-6):
    return x * torch.rsqrt((x * x).sum(dim=dim, keepdim=True) + eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_partial(q, k, cos, sin):
    """Rotate only the first ROTARY_DIM dims of q/k (partial RoPE).

    Computes in fp32 (fp32 cos/sin) and casts the rotated half back to q.dtype,
    mirroring the triton kernel (compute fp32, store fp16). The pass-through
    [ROTARY_DIM:] half is left untouched in its original dtype.
    """
    cos = cos.unsqueeze(0).unsqueeze(0)
    sin = sin.unsqueeze(0).unsqueeze(0)
    q_rot, q_pass = q[..., :ROTARY_DIM], q[..., ROTARY_DIM:]
    k_rot, k_pass = k[..., :ROTARY_DIM], k[..., ROTARY_DIM:]
    q_embed = (q_rot.float() * cos + rotate_half(q_rot).float() * sin).to(q.dtype)
    k_embed = (k_rot.float() * cos + rotate_half(k_rot).float() * sin).to(k.dtype)
    return torch.cat([q_embed, q_pass], dim=-1), torch.cat([k_embed, k_pass], dim=-1)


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


def rope(positions: torch.Tensor) -> tuple:
    """positions: (seq,) long -> cos/sin of shape (seq, ROTARY_DIM)."""
    d = positions.device
    inv_freq = (1.0 / (ROPE_THETA ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM))).to(d)
    freqs = positions.float().unsqueeze(1) * inv_freq.unsqueeze(0)  # (seq, 32)
    emb = torch.cat((freqs, freqs), dim=-1)  # (seq, 64)
    # fp32 cos/sin (matches mini-sglang's fp32 rotary cache)
    return emb.cos(), emb.sin()


class ReferenceModel:
    def __init__(self, weights, device):
        self.weights = weights  # packed weights stay on CPU (too large for GPU)
        self.device = device
        self.embed = weights["model.language_model.embed_tokens.weight"].to(device)  # (V, 5120)
        self.lm_head = weights["lm_head.weight"].to(device)  # (V, 5120), separate (untied)
        self.final_norm_w = weights["model.language_model.norm.weight"].to(device)

        # precompute inv_freq (matches Qwen3_5TextRotaryEmbedding)
        self.inv_freq = (1.0 / (ROPE_THETA ** (torch.arange(0, ROTARY_DIM, 2, dtype=torch.float32) / ROTARY_DIM))).to(device)

    def _build_layer(self, i):
        """Dequantize layer i's weights on-device. Caller frees the returned dict."""
        w = self.weights
        base = f"model.language_model.layers.{i}"
        layer = {
            "input_norm_w": w[f"{base}.input_layernorm.weight"].to(self.device),
            "post_norm_w": w[f"{base}.post_attention_layernorm.weight"].to(self.device),
        }
        layer["mlp"] = (
            make_qlinear(w, f"{base}.mlp.gate_proj", self.device),
            make_qlinear(w, f"{base}.mlp.up_proj", self.device),
            make_qlinear(w, f"{base}.mlp.down_proj", self.device),
        )
        if LAYER_TYPES[i] == "linear_attention":
            lb = f"{base}.linear_attn"
            layer["kind"] = "linear"
            layer["conv_w"] = w[f"{lb}.conv1d.weight"].to(self.device)
            layer["in_qkv"] = make_qlinear(w, f"{lb}.in_proj_qkv", self.device)
            layer["in_z"] = make_qlinear(w, f"{lb}.in_proj_z", self.device)
            layer["in_b"] = w[f"{lb}.in_proj_b.weight"].to(self.device)  # fp16
            layer["in_a"] = w[f"{lb}.in_proj_a.weight"].to(self.device)  # fp16
            layer["out"] = make_qlinear(w, f"{lb}.out_proj", self.device)
            layer["norm_w"] = w[f"{lb}.norm.weight"].to(self.device)
            layer["A_log"] = w[f"{lb}.A_log"].to(self.device)
            layer["dt_bias"] = w[f"{lb}.dt_bias"].to(self.device)
        else:
            ab = f"{base}.self_attn"
            layer["kind"] = "full"
            layer["q_proj"] = make_qlinear(w, f"{ab}.q_proj", self.device)
            layer["k_proj"] = make_qlinear(w, f"{ab}.k_proj", self.device)
            layer["v_proj"] = make_qlinear(w, f"{ab}.v_proj", self.device)
            layer["o_proj"] = make_qlinear(w, f"{ab}.o_proj", self.device)
            layer["q_norm_w"] = w[f"{ab}.q_norm.weight"].to(self.device)
            layer["k_norm_w"] = w[f"{ab}.k_norm.weight"].to(self.device)
        return layer

    def reset_states(self):
        d = self.device
        self.conv_state = {i: torch.zeros(1, CONV_DIM, CONV_KERNEL, dtype=torch.float16, device=d)
                           for i in range(N_LAYERS)}
        self.recur_state = {i: torch.zeros(1, NUM_V_HEADS, HEAD_K_DIM, HEAD_V_DIM, dtype=torch.float32, device=d)
                            for i in range(N_LAYERS)}
        self.kv_cache = {}
        for i in range(N_LAYERS):
            if LAYER_TYPES[i] == "full_attention":
                self.kv_cache[i] = (
                    torch.zeros(1, N_KV_HEADS, 0, HEAD_DIM, dtype=torch.float16, device=d),
                    torch.zeros(1, N_KV_HEADS, 0, HEAD_DIM, dtype=torch.float16, device=d),
                )

    def _dbg(self, tag, t):
        t = t.float()
        print(f"    [dbg {tag}] shape={tuple(t.shape)} rms={t.pow(2).mean().sqrt().item():.4f} "
              f"absmax={t.abs().max().item():.4f}")

    def _linear_forward(self, L, x, i, seq_len, is_decode, positions):
        """L is the built layer dict; i passed only for state lookup."""
        dd = getattr(self, "dbg_detail", False) and i == getattr(self, "dbg_layer", 0)
        if dd:
            self._dbg("lin in", x)
        mixed_qkv = L["in_qkv"](x).transpose(1, 2)  # (1, CONV_DIM, seq)
        z = L["in_z"](x).reshape(1, seq_len, NUM_V_HEADS, HEAD_V_DIM)

        # b/a: (1, seq, 48)
        b = F.linear(x, L["in_b"])
        a = F.linear(x, L["in_a"])

        if is_decode:
            conv_state = self.conv_state[i]
            state_len = conv_state.shape[-1]
            mixed_qkv_new = torch.cat([conv_state, mixed_qkv], dim=-1).to(L["conv_w"].dtype)
            conv_state.copy_(mixed_qkv_new[:, :, -state_len:])
            out = F.conv1d(mixed_qkv_new, L["conv_w"], padding=0, groups=CONV_DIM)
            mixed_qkv = F.silu(out[:, :, -seq_len:]).to(mixed_qkv.dtype)
        else:
            new_state = F.pad(mixed_qkv, (CONV_KERNEL - seq_len, 0))
            self.conv_state[i].copy_(new_state[:, :, :CONV_KERNEL])
            out = F.conv1d(mixed_qkv, L["conv_w"], padding=CONV_KERNEL - 1, groups=CONV_DIM)
            mixed_qkv = F.silu(out[:, :, :seq_len])

        mixed_qkv = mixed_qkv.transpose(1, 2)  # (1, seq, CONV_DIM)
        query, key, value = torch.split(mixed_qkv, [KEY_DIM, KEY_DIM, VALUE_DIM], dim=-1)
        query = query.reshape(1, seq_len, -1, HEAD_K_DIM)
        key = key.reshape(1, seq_len, -1, HEAD_K_DIM)
        value = value.reshape(1, seq_len, -1, HEAD_V_DIM)

        beta = b.sigmoid()  # (1, seq, 48)
        g = -L["A_log"].float().exp() * F.softplus(a.float() + L["dt_bias"])  # (1, seq, 48)

        query = query.repeat_interleave(NUM_V_HEADS // NUM_K_HEADS, dim=2)
        key = key.repeat_interleave(NUM_V_HEADS // NUM_K_HEADS, dim=2)

        if dd:
            self._dbg("z", z); self._dbg("q", query); self._dbg("k", key)
            self._dbg("v", value); self._dbg("beta", beta); self._dbg("g", g)

        if is_decode:
            core, last = torch_recurrent_gated_delta_rule(
                query, key, value, g, beta,
                initial_state=self.recur_state[i], output_final_state=True,
            )
        else:
            core, last = torch_chunk_gated_delta_rule(
                query, key, value, g, beta,
                initial_state=None, output_final_state=True,
            )
        self.recur_state[i].copy_(last)

        if dd:
            self._dbg("core pre-norm", core)
        core = core.reshape(-1, HEAD_V_DIM)
        z = z.reshape(-1, HEAD_V_DIM)
        core = rmsnorm_gated(core, z, L["norm_w"])
        if dd:
            self._dbg("core post-norm", core)
        core = core.reshape(1, seq_len, -1)
        out = L["out"](core)
        if dd:
            self._dbg("lin out", out)
        return out

    def _full_forward(self, L, x, i, positions):
        dd = getattr(self, "dbg_detail", False) and i == getattr(self, "dbg_layer", 0)
        if dd:
            self._dbg("full in", x)
        q = L["q_proj"](x).view(1, x.shape[1], -1, HEAD_DIM * 2)
        q, gate = torch.chunk(q, 2, dim=-1)
        gate = gate.reshape(1, x.shape[1], -1)
        q = rmsnorm_plus_one(q, L["q_norm_w"]).transpose(1, 2)
        k = rmsnorm_plus_one(L["k_proj"](x).view(1, x.shape[1], -1, HEAD_DIM), L["k_norm_w"]).transpose(1, 2)
        v = L["v_proj"](x).view(1, x.shape[1], -1, HEAD_DIM).transpose(1, 2)
        if dd:
            self._dbg("q", q); self._dbg("k", k); self._dbg("v", v); self._dbg("gate", gate)

        cos, sin = rope(positions)
        q, k = apply_rotary_partial(q, k, cos, sin)

        k_prev, v_prev = self.kv_cache[i]
        k_full = torch.cat([k_prev, k], dim=2)
        v_full = torch.cat([v_prev, v], dim=2)
        self.kv_cache[i] = (k_full, v_full)

        # manual GQA: expand 4 kv heads -> 24 q heads
        rep = N_HEADS // N_KV_HEADS
        k_full = k_full.repeat_interleave(rep, dim=1)
        v_full = v_full.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=True)
        if dd:
            self._dbg("attn", attn)
        attn = attn.transpose(1, 2).contiguous().reshape(1, x.shape[1], -1)
        gate_fn = getattr(self, "gate_fn", torch.sigmoid)
        attn = (attn * gate_fn(gate.float())).to(attn.dtype)
        if dd:
            self._dbg("attn gated", attn)
        out = L["o_proj"](attn)
        if dd:
            self._dbg("full out", out)
        return out

    def forward(self, input_ids: torch.Tensor, positions: torch.Tensor, is_decode: bool):
        """input_ids (1, seq) -> logits (1, seq, VOCAB)."""
        x = self.embed[input_ids]  # (1, seq, HIDDEN)
        seq_len = x.shape[1]
        dd0 = getattr(self, "dbg_detail", False)
        if dd0 and 0 == getattr(self, "dbg_layer", 0):
            self._dbg("embed", x)
        for i in range(N_LAYERS):
            L = self._build_layer(i)
            residual = x
            h = rmsnorm_plus_one(x, L["input_norm_w"])
            if dd0 and i == getattr(self, "dbg_layer", 0):
                self._dbg("input_norm", h)
            if L["kind"] == "linear":
                h = self._linear_forward(L, h, i, seq_len, is_decode, positions)
            else:
                h = self._full_forward(L, h, i, positions)
            x = residual + h
            if dd0 and i == getattr(self, "dbg_layer", 0):
                self._dbg("after attn", x)
            residual = x
            h = rmsnorm_plus_one(x, L["post_norm_w"])
            g, u, d = L["mlp"]
            if dd0 and i == getattr(self, "dbg_layer", 0):
                gg = g(h); uu = u(h)
                self._dbg("mlp gate", gg); self._dbg("mlp up", uu)
                self._dbg("mlp gate*up", F.silu(gg) * uu)
                hh = d(F.silu(gg) * uu)
                self._dbg("mlp down", hh)
                x = residual + hh
            else:
                h = d(F.silu(g(h)) * u(h))
                x = residual + h
            del L
            if getattr(self, "rec_hiddens", None) is not None:
                self.rec_hiddens.append(x[0].float().cpu())
            if getattr(self, "dbg", False) and i < 8:
                print(f"  [dbg] layer {i} hidden RMS={x.float().pow(2).mean().sqrt().item():.4f} "
                      f"absmax={x.float().abs().max().item():.4f}")
        if getattr(self, "dbg", False):
            print(f"  [dbg] pre-final-norm hidden RMS={x.float().pow(2).mean().sqrt().item():.4f}")
        if getattr(self, "final_std", False):
            xf = x.float()
            x = (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + EPS) * self.final_norm_w.float()).to(x.dtype)
        else:
            x = rmsnorm_plus_one(x, self.final_norm_w)
        if getattr(self, "rec_hiddens", None) is not None:
            self.rec_hiddens.append(x[0].float().cpu())  # post-final-norm hidden
        logits = x @ self.lm_head.t()
        if getattr(self, "dbg", False):
            lrms = logits[0, -1].float().pow(2).mean().sqrt().item()
            print(f"  [dbg] logits RMS={lrms:.4f} max={logits[0,-1].float().max().item():.4f}")
        return logits  # (1, seq, VOCAB)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=str, default="介绍一下量子计算")
    ap.add_argument("--max-new-tokens", type=int, default=20)
    ap.add_argument("--cuda", type=int, default=0)
    ap.add_argument("--seed-tokens", type=int, default=0)
    ap.add_argument("--final-std", action="store_true", help="final norm uses standard (x*w), not (1+w)")
    ap.add_argument("--topk", type=int, default=1, help="print top-k tokens each step")
    ap.add_argument("--dbg-layer", type=int, default=-1, help="print detailed intermediate stats for this layer")
    ap.add_argument("--gate", type=str, default="sigmoid", choices=["sigmoid", "swish"],
                    help="full-attention output gate function")
    ap.add_argument("--out", type=str, default=None,
                    help="write prompt tokens + generated token ids to this JSON file")
    args = ap.parse_args()

    device = torch.device(f"cuda:{args.cuda}")
    tok = Tokenizer.from_file(os.path.join(MODEL_DIR, "tokenizer.json"))
    weights = load_all()
    print(f"loaded {len(weights)} tensors")

    t0 = time.time()
    model = ReferenceModel(weights, device)
    model.final_std = args.final_std
    model.dbg = True
    model.dbg_detail = args.dbg_layer >= 0
    model.dbg_layer = args.dbg_layer
    model.gate_fn = torch.sigmoid if args.gate == "sigmoid" else F.silu
    print(f"model built in {time.time()-t0:.1f}s")
    del weights  # free CPU copy
    torch.cuda.empty_cache()

    eos_id = tok.token_to_id("<|im_end|>")
    ids = tok.encode(args.prompt).ids
    if args.seed_tokens > 0:
        ids = ids[:args.seed_tokens]
    print("prompt:", tok.decode(ids))
    ids_t = torch.tensor([ids], dtype=torch.long, device=device)
    print("prompt tokens:", ids)

    model.reset_states()

    # ---- prefill ----
    positions = torch.arange(ids_t.shape[1], dtype=torch.long, device=device)
    t0 = time.time()
    with torch.no_grad():
        logits = model.forward(ids_t, positions, is_decode=False)
    torch.cuda.synchronize(device)
    print(f"prefill {ids_t.shape[1]} tokens in {time.time()-t0:.2f}s, logits shape {tuple(logits.shape)}")
    print("last-token logit mean/std:", float(logits[0, -1].float().mean()), float(logits[0, -1].float().std()))

    def show_topk(log, k):
        probs = torch.softmax(log.float(), dim=-1)
        topv, topi = probs.topk(k)
        return ", ".join(f"{t}({p:.3f})" for t, p in zip(topi.tolist(), topv.tolist()))

    next_id = int(logits[0, -1].argmax())
    gen_ids = [next_id]
    print("first gen token:", next_id, repr(tok.decode([next_id])))
    if args.topk > 1:
        print("  top-k:", show_topk(logits[0, -1], args.topk))

    # ---- decode ----
    for step in range(1, args.max_new_tokens):
        pos = torch.tensor([ids_t.shape[1] + step - 1], dtype=torch.long, device=device)
        last = torch.tensor([[gen_ids[-1]]], dtype=torch.long, device=device)
        with torch.no_grad():
            logits = model.forward(last, pos, is_decode=True)
        nid = int(logits[0, -1].argmax())
        if args.topk > 1:
            print(f"step {step}: top-k:", show_topk(logits[0, -1], args.topk))
        gen_ids.append(nid)
        if nid == eos_id:
            break

    print("--- generated ---")
    print(tok.decode(gen_ids))

    if args.out:
        import json
        with open(args.out, "w") as f:
            json.dump({"prompt_tokens": ids, "gen_ids": gen_ids}, f)


if __name__ == "__main__":
    main()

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

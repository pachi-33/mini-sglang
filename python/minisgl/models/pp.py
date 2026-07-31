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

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
        result[key] = tensor.to(dtype) if tensor.dtype.is_floating_point else tensor
    return result

from minisgl.models.base import BaseLLMModel
from minisgl.models.qwen3 import Qwen3ForCausalLM


class PPModelWrapper(BaseLLMModel):
    """stage 感知包装：只跑本地层切片；首级 embed、末级 norm+lm_head。
    权重直接加载到 base_model（本 wrapper 不透传 load/state_dict 前缀）。"""

    def __init__(self, base_model: Qwen3ForCausalLM, pp_info: PPInfo, device: torch.device, dtype: torch.dtype):
        self.base_model = base_model
        self.pp_info = pp_info
        self.device = device
        self.dtype = dtype
        self._local_layers = base_model.model.layers.op_list[
            pp_info.layer_start : pp_info.layer_end
        ]

    def state_dict(self, *, prefix: str = "", result: Dict[str, torch.Tensor] | None = None):
        result = result if result is not None else {}
        self.base_model.state_dict(prefix=prefix, result=result)
        return result

    def load_state_dict(self, state_dict, *, prefix: str = "", _internal: bool = False):
        self.base_model.load_state_dict(state_dict, prefix=prefix, _internal=_internal)

    def forward(self) -> torch.Tensor | None:
        from minisgl.core import get_global_ctx
        from minisgl.distributed.pp import recv_hidden, send_hidden

        pp, base = self.pp_info, self.base_model
        if pp.is_first:
            x = base.model.embed_tokens.forward(get_global_ctx().batch.input_ids)
            residual: torch.Tensor | None = None
            for layer in self._local_layers:
                x, residual = layer.forward(x, residual)
            send_hidden(x, residual, dst=pp.next_rank)
            return None

        x, residual = recv_hidden(src=pp.prev_rank, device=self.device, dtype=self.dtype)
        for layer in self._local_layers:
            x, residual = layer.forward(x, residual)
        if pp.is_last:
            x = base.model.norm.forward(x, residual)[0]
            return base.lm_head.forward(x)
        send_hidden(x, residual, dst=pp.next_rank)
        return None

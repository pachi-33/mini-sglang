import torch

from minisgl.distributed.pp import PPConfig, PPStage, build_pp_info
from minisgl.layers import BaseOP, OPList
from minisgl.models.base import BaseLLMModel
from minisgl.models.pp import PPModelWrapper


class _DummyOP(BaseOP):
    def __init__(self):
        self.weight = torch.empty(2)

    def forward(self, x=None, residual=None):
        return x, residual


class _DummyBody(BaseOP):
    def __init__(self):
        self.embed_tokens = _DummyOP()
        self.layers = OPList([_DummyOP() for _ in range(4)])
        self.norm = _DummyOP()

    def forward(self):
        return None


class _DummyModel(BaseLLMModel):
    def __init__(self):
        self.model = _DummyBody()
        self.lm_head = _DummyOP()

    def forward(self):
        return None


def _wrap(rank):
    pp = PPConfig(
        stages=[PPStage(gpu=0, layer_range=(0, 1)), PPStage(gpu=1, layer_range=(1, 3)),
                PPStage(gpu=2, layer_range=(3, 4))],
    )
    return PPModelWrapper(_DummyModel(), build_pp_info(pp, rank), torch.device("cpu"), torch.bfloat16)


def test_local_layers_slice():
    w = _wrap(1)  # 中间 stage：layer [1, 3)
    assert len(w._local_layers) == 2
    assert w.pp_info.is_first is False and w.pp_info.is_last is False


def test_state_dict_delegation_no_prefix():
    w = _wrap(0)
    base_keys = set(w.base_model.state_dict().keys())
    wrap_keys = set(w.state_dict().keys())
    assert base_keys == wrap_keys
    assert "model.layers.2.weight" in base_keys
    # 必须没有 wrapper 引入的 "base_model." 前缀
    assert not any(k.startswith("base_model.") for k in wrap_keys)


def test_load_state_dict_delegation():
    w = _wrap(1)
    sd = w.base_model.state_dict()
    w.load_state_dict(sd)  # 不抛错即通过（BaseOP.load_state_dict 对剩余键报错）
    assert all(k.startswith("model.") or k == "lm_head.weight" for k in sd)

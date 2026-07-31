import torch

from minisgl.distributed import DistributedInfo
from minisgl.distributed.pp import PPConfig, PPStage, build_pp_info
from minisgl.engine import EngineConfig
from minisgl.scheduler import SchedulerConfig


def test_engine_config_pp_addr():
    pp = PPConfig(
        stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=1, layer_range=(14, 28))],
        distributed_addr="tcp://127.0.0.1:2345",
    )
    cfg = SchedulerConfig(
        model_path="fake/model",
        tp_info=DistributedInfo(0, 1),
        dtype=torch.bfloat16,
        offline_mode=True,
        pp_info=build_pp_info(pp, 0),
    )
    assert cfg.pp_info is not None
    assert cfg.pp_info.gpu == 0
    assert cfg.distributed_addr == "tcp://127.0.0.1:2345"  # PP 用 pp_info 地址


def test_engine_config_default_addr():
    cfg = SchedulerConfig(model_path="fake/model", tp_info=DistributedInfo(0, 1), dtype=torch.bfloat16)
    assert cfg.pp_info is None
    assert cfg.distributed_addr == "tcp://127.0.0.1:2333"  # 非 PP 保持原默认

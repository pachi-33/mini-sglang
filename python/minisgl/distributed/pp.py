from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PPStage:
    gpu: int  # CUDA 设备号（相对 CUDA_VISIBLE_DEVICES）
    layer_range: tuple[int, int]  # 全局层区间 [start, end)


@dataclass(frozen=True)
class PPConfig:
    stages: list[PPStage]  # 至少 2 个 stage，layer_range 连续覆盖 [0, num_layers)
    distributed_addr: str = "tcp://127.0.0.1:2345"


@dataclass(frozen=True)
class PPInfo:
    rank: int
    size: int
    stages: tuple[PPStage, ...]
    distributed_addr: str
    gpu: int
    layer_start: int
    layer_end: int

    @property
    def num_local_layers(self) -> int:
        return self.layer_end - self.layer_start

    @property
    def is_first(self) -> bool:
        return self.rank == 0

    @property
    def is_last(self) -> bool:
        return self.rank == self.size - 1

    @property
    def next_rank(self) -> int:
        return self.rank + 1

    @property
    def prev_rank(self) -> int:
        return self.rank - 1


def build_pp_info(pp_config: PPConfig, rank: int) -> PPInfo:
    """结构校验 + 构造指定 rank 的 PPInfo。可在 spawn 子进程前调用，fail-fast。"""
    stages = pp_config.stages
    assert len(stages) >= 2, "PP requires at least 2 stages"
    boundaries = [0]
    gpus = []
    for stage in stages:
        ls, le = stage.layer_range
        assert ls < le, f"PP stage range must be non-empty: {stage.layer_range}"
        assert ls == boundaries[-1], (
            f"PP layer ranges must be contiguous: range {stage.layer_range} "
            f"does not start at {boundaries[-1]}"
        )
        boundaries.append(le)
        gpus.append(stage.gpu)
    assert len(gpus) == len(set(gpus)), f"PP GPU ids must be distinct, got {gpus}"
    assert 0 <= rank < len(stages), f"PP rank {rank} out of range"
    stage = stages[rank]
    return PPInfo(
        rank=rank,
        size=len(stages),
        stages=tuple(stages),
        distributed_addr=pp_config.distributed_addr,
        gpu=stage.gpu,
        layer_start=stage.layer_range[0],
        layer_end=stage.layer_range[1],
    )


def validate_pp_info(pp_info: PPInfo, num_layers: int) -> None:
    """完整覆盖校验，在 Engine 初始化时调用（此时 num_layers 已知）。"""
    last = pp_info.stages[-1].layer_range[1]
    assert last == num_layers, f"PP layer ranges must cover [0, {num_layers}), got {last}"

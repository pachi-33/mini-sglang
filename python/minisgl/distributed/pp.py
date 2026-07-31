from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.distributed as dist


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


def broadcast_msgs(msgs: list | None, src: int = 0) -> list:
    """Rank `src` 广播一个消息列表；所有 rank 返回同一个列表。"""
    if dist.get_rank() == src:
        assert msgs is not None, "src rank must provide msgs"
        payload = [msgs]
        dist.broadcast_object_list(payload, src=src)
        return msgs
    payload = [None]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def broadcast_next_tokens(tokens: torch.Tensor | None, src: int) -> torch.Tensor:
    """Rank `src` 广播采样出的 next_tokens（CPU int32 张量）；所有 rank 拿到它。"""
    if dist.get_rank() == src:
        assert tokens is not None, "src rank must provide tokens"
        payload = [tokens]
        dist.broadcast_object_list(payload, src=src)
        return tokens
    payload = [None]
    dist.broadcast_object_list(payload, src=src)
    return payload[0]


def send_hidden(x: torch.Tensor, residual: torch.Tensor, dst: int) -> None:
    """把 (x, residual) 隐层张量发给 dst。gloo send/recv 走 host 中转 = 简单 PCIe 通信。"""
    x_cpu = x.detach().cpu()
    residual_cpu = residual.detach().cpu()
    shape = torch.tensor([x_cpu.shape[0], x_cpu.shape[1]], dtype=torch.int64)
    dist.send(shape, dst=dst)
    dist.send(x_cpu, dst=dst)
    dist.send(residual_cpu, dst=dst)


def recv_hidden(
    src: int, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    shape = torch.empty(2, dtype=torch.int64)
    dist.recv(shape, src=src)
    x_cpu = torch.empty(int(shape[0]), int(shape[1]), dtype=dtype)
    residual_cpu = torch.empty_like(x_cpu)
    dist.recv(x_cpu, src=src)
    dist.recv(residual_cpu, src=src)
    return x_cpu.to(device), residual_cpu.to(device)

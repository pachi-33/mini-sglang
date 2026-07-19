from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, List

import torch
from minisgl.core import Batch, get_global_ctx

from .base import BaseAttnBackend, BaseAttnMetadata
from .utils import BaseCaptureData

if TYPE_CHECKING:
    from minisgl.models import ModelConfig


@dataclass
class TritonCaptureData(BaseCaptureData):
    pass


@dataclass
class TritonMetadata(BaseAttnMetadata):
    cu_seqlens_k: torch.Tensor
    cu_seqlens_q: torch.Tensor
    cache_seqlens: torch.Tensor
    max_seqlen_k: int
    max_seqlen_q: int
    page_table: torch.Tensor
    q_to_req: torch.Tensor | None = None

    def get_last_indices(self, bs: int) -> torch.Tensor:
        return self.cu_seqlens_q[1 : 1 + bs] - 1


class TritonBackend(BaseAttnBackend):
    def __init__(self, config: ModelConfig):
        ctx = get_global_ctx()
        self.config = config
        self.kvcache = ctx.kv_cache
        self.page_size = ctx.page_size
        self.capture: TritonCaptureData | None = None
        # Disable CUDA graphs for Triton backend — Triton kernels may have
        # issues with masked loads during graph replay on older GPUs (V100).
        self.max_graph_bs = 0
        self.capture_bs: List[int] = []
        self.scale = config.head_dim**-0.5

    def forward(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, layer_id: int, batch: Batch
    ) -> torch.Tensor:
        from minisgl.kernel.triton.attention import paged_attention_forward

        metadata = batch.attn_metadata
        assert isinstance(metadata, TritonMetadata)
        self.kvcache.store_kv(k, v, batch.out_loc, layer_id)
        return paged_attention_forward(
            q=q,
            k_cache=self.kvcache.k_cache(layer_id),
            v_cache=self.kvcache.v_cache(layer_id),
            page_table=metadata.page_table,
            cache_seqlens=metadata.cache_seqlens,
            cu_seqlens_q=metadata.cu_seqlens_q,
            cu_seqlens_k=metadata.cu_seqlens_k,
            max_seqlen_q=metadata.max_seqlen_q,
            softmax_scale=self.scale,
            causal=True,
            q_to_req=metadata.q_to_req,
            max_seqlen_k=metadata.max_seqlen_k,
        )

    def prepare_metadata(self, batch: Batch) -> None:
        reqs = batch.padded_reqs
        padded_size = len(reqs)
        device = self.kvcache.device
        CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}

        # Batch-collect seqlens on CPU first (avoids per-req GPU sync)
        seqlens_k_cpu = torch.tensor([req.device_len for req in reqs], **CPU_KWARGS)
        seqlens_q = [req.extend_len for req in reqs]
        cached_lens = [req.cached_len for req in reqs]
        max_seqlen_k = int(seqlens_k_cpu.max().item())
        max_seqlen_q = max(seqlens_q)

        # Transfer to GPU and compute cumulative sums on device
        cache_seqlens = seqlens_k_cpu.to(device, non_blocking=True)
        cu_seqlens_k = torch.zeros(padded_size + 1, device=device, dtype=torch.int32)
        cu_seqlens_k[1:] = cache_seqlens.cumsum(dim=0)

        if max_seqlen_q == 1:
            cu_seqlens_q = torch.arange(0, padded_size + 1, device=device, dtype=torch.int32)
        elif all(l == 0 for l in cached_lens):
            cu_seqlens_q = cu_seqlens_k
        else:
            cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0)
            cu_seqlens_q = cu_seqlens_q.to(device, non_blocking=True)

        # Build page table on GPU (pre-allocate + copy slices)
        page_table = get_global_ctx().page_table
        page_size = self.page_size
        max_pages = (max_seqlen_k + page_size - 1) // page_size
        new_page_table = torch.empty(padded_size, max_pages, device=device, dtype=torch.int32)
        for i, req in enumerate(reqs):
            new_page_table[i, :max_pages] = page_table[
                req.table_idx, : max_pages * page_size : page_size
            ]
        if page_size > 1:
            new_page_table.div_(page_size, rounding_mode="floor")

        # Build q_to_req mapping (fast path for decode: all extend_len == 1)
        if max_seqlen_q == 1:
            q_to_req = torch.arange(padded_size, device=device, dtype=torch.int32)
        else:
            total_q = int(cu_seqlens_q[-1].item())
            q_to_req = torch.empty(total_q, device=device, dtype=torch.int32)
            for b in range(padded_size):
                start = int(cu_seqlens_q[b].item())
                end = int(cu_seqlens_q[b + 1].item())
                q_to_req[start:end] = b

        batch.attn_metadata = TritonMetadata(
            cu_seqlens_k=cu_seqlens_k,
            cu_seqlens_q=cu_seqlens_q,
            cache_seqlens=cache_seqlens,
            max_seqlen_k=max_seqlen_k,
            max_seqlen_q=max_seqlen_q,
            page_table=new_page_table,
            q_to_req=q_to_req,
        )

    def init_capture_graph(self, max_seq_len: int, bs_list: List[int]) -> None:
        assert self.capture is None
        max_bs = max(bs_list)
        capture = TritonCaptureData.create(max_bs, max_seq_len // self.page_size, self.kvcache.device)
        self.max_graph_bs = max_bs
        self.capture = capture
        self.capture_bs = sorted(bs_list)

    def prepare_for_capture(self, batch: Batch) -> None:
        assert (bs := batch.size) in self.capture_bs and self.capture
        capture = self.capture
        # For decode: each request has 1 q token, so q_to_req = [0, 1, ..., bs-1]
        q_to_req = torch.arange(bs, device=capture.seq_lens.device, dtype=torch.int32)
        metadata = TritonMetadata(
            cu_seqlens_k=capture.cu_seqlens_k[: bs + 1],
            cu_seqlens_q=capture.cu_seqlens_q[: bs + 1],
            cache_seqlens=capture.seq_lens[:bs],
            max_seqlen_k=capture.page_table.size(1) * self.page_size,
            max_seqlen_q=1,
            page_table=capture.page_table[:bs, :],
            q_to_req=q_to_req,
        )
        batch.attn_metadata = metadata

    def prepare_for_replay(self, batch: Batch) -> None:
        metadata, bs = batch.attn_metadata, batch.padded_size
        assert isinstance(metadata, TritonMetadata)
        assert self.capture is not None and bs in self.capture_bs
        table_len = metadata.page_table.size(1)
        self.capture.cu_seqlens_k[: bs + 1].copy_(metadata.cu_seqlens_k)
        self.capture.seq_lens[:bs].copy_(metadata.cache_seqlens)
        self.capture.page_table[:bs, :table_len].copy_(metadata.page_table)

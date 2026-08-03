"""KV 缓存视图抽象（approach A：薄层包裹现有张量）。

- 主视图: page_table 行 = <req, list<slot_index>>（扁平 slot 序号）
- 辅1:    token_pool 行 = 请求的 token id（与 radix 匹配 key 同源）
- 辅2:    slot // page_size = 页号
- 辅3:    kv_cache = 物理 KV 张量

模块级纯函数供 cache.py / fa.py 等无类实例处调用；KVView 是统一门面。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, List, NamedTuple, Tuple

import torch

if TYPE_CHECKING:
    from minisgl.core import Batch, Req
    from minisgl.kvcache import BaseCacheHandle, BaseKVCachePool

Indice2D = Tuple[torch.Tensor, torch.Tensor]


def slot_to_page(slots: torch.Tensor, page_size: int) -> torch.Tensor:
    return slots // page_size


def page_to_slot(pages: torch.Tensor, page_size: int) -> torch.Tensor:
    if page_size == 1:
        return pages
    offsets = torch.arange(page_size, device=pages.device, dtype=torch.int32)
    return (pages.unsqueeze(1) + offsets).flatten()


def write_page_table(
    page_table: torch.Tensor,
    allocated: torch.Tensor,
    allocation_info: List[Tuple[int, int, int]],
    page_size: int,
) -> None:
    needed_tokens = len(allocated)
    table_idx_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    positions_host = torch.empty(needed_tokens, dtype=torch.int64, pin_memory=True)
    offset = 0
    for table_idx, first_page, last_page in allocation_info:
        first_pos, last_pos = first_page * page_size, last_page * page_size
        length = last_pos - first_pos
        table_idx_host[offset : offset + length].fill_(table_idx)
        torch.arange(first_pos, last_pos, out=positions_host[offset : offset + length])
        offset += length
    assert offset == needed_tokens, "Mismatch in allocated tokens and filled tokens."
    table_idxs = table_idx_host.to(page_table.device, non_blocking=True)
    offsets = positions_host.to(page_table.device, non_blocking=True)
    page_table[table_idxs, offsets] = allocated


class KVView:
    def __init__(
        self,
        page_table: torch.Tensor,
        token_pool: torch.Tensor,
        page_size: int,
        kv_cache: BaseKVCachePool | None = None,
    ) -> None:
        self.page_table = page_table
        self.token_pool = token_pool
        self.page_size = page_size
        self.kv_cache = kv_cache

    # ---- 主视图 / 辅1 / 辅2 切片 ----
    def row_slots(self, req: Req, lo: int, hi: int) -> torch.Tensor:
        return self.page_table[req.table_idx, lo:hi]

    def row_tokens(self, req: Req, lo: int, hi: int) -> torch.Tensor:
        return self.token_pool[req.table_idx, lo:hi]

    def row_pages(self, req: Req, lo: int, hi: int) -> torch.Tensor:
        return slot_to_page(self.page_table[req.table_idx, lo:hi], self.page_size)


class BatchView:
    """批级纯派生：从一组请求 + RequestState 派生 positions/input_tuple/write_tuple/out_loc/input_ids。

    纯读/展平，无任何写动词；engine-facing，对 scheduler 不透明。
    """

    def __init__(
        self,
        page_table: torch.Tensor,
        token_pool: torch.Tensor,
        page_size: int,
        kv_cache: BaseKVCachePool | None = None,
    ) -> None:
        self.page_table = page_table
        self.token_pool = token_pool
        self.page_size = page_size
        self.kv_cache = kv_cache

    # ---- 批级聚散（纯读）----
    def input_ids(self, input_tuple: Indice2D) -> torch.Tensor:
        return self.token_pool[input_tuple]

    def out_loc(self, input_tuple: Indice2D) -> torch.Tensor:
        return self.page_table[input_tuple]

    # ---- batch 构造（对应原 scheduler._make_* / KVView.build_*）----
    def positions(self, batch: Batch, device: torch.device) -> torch.Tensor:
        reqs = batch.padded_reqs
        # Fast path for decode: each req has extend_len == 1
        if all(r.extend_len == 1 for r in reqs):
            pos = torch.tensor([r.cached_len for r in reqs], dtype=torch.int32, pin_memory=True)
            return pos.to(device, non_blocking=True)
        needed_size = sum(r.extend_len for r in reqs)
        indices_host = torch.empty(needed_size, dtype=torch.int32, pin_memory=True)
        offset = 0
        for req in reqs:
            length = req.extend_len
            torch.arange(
                req.cached_len,
                req.device_len,
                dtype=torch.int32,
                out=indices_host[offset : offset + length],
            )
            offset += length
        return indices_host.to(device, non_blocking=True)

    def input_tuple(self, batch: Batch, device: torch.device) -> Indice2D:
        reqs = batch.padded_reqs
        positions = batch.positions.to(torch.int64)
        # Fast path for decode: each req has extend_len == 1
        if all(r.extend_len == 1 for r in reqs):
            mapping = torch.tensor([r.table_idx for r in reqs], dtype=torch.int64, pin_memory=True)
            return mapping.to(device, non_blocking=True), positions
        mapping_host = torch.empty(len(batch.positions), dtype=torch.int64, pin_memory=True)
        offset = 0
        for req in reqs:
            length = req.extend_len
            mapping_host[offset : offset + length].fill_(req.table_idx)
            offset += length
        return mapping_host.to(device, non_blocking=True), positions

    def write_tuple(self, batch: Batch, device: torch.device) -> Indice2D:
        mapping_list = [req.table_idx for req in batch.reqs]
        mapping_host = torch.tensor(mapping_list, dtype=torch.int64, pin_memory=True)
        write_list = [(req.device_len if req.can_decode else -1) for req in batch.reqs]
        write_host = torch.tensor(write_list, dtype=torch.int64, pin_memory=True)
        return mapping_host.to(device, non_blocking=True), write_host.to(device, non_blocking=True)


class ReqView:
    """纯宾语：per-request 的 token/slot/page 投影。无任何管理动词，不持有请求边界。"""

    def __init__(
        self,
        table_idx: int,
        cache_handle: BaseCacheHandle | None,
        page_table: torch.Tensor,
        token_pool: torch.Tensor,
        page_size: int,
        kv_cache: BaseKVCachePool | None = None,
    ) -> None:
        self.table_idx = table_idx
        self.cache_handle = cache_handle
        self.page_table = page_table
        self.token_pool = token_pool
        self.page_size = page_size
        self.kv_cache = kv_cache

    def token(self, lo: int, hi: int) -> torch.Tensor:
        return self.token_pool[self.table_idx, lo:hi]

    def slot(self, lo: int, hi: int) -> torch.Tensor:
        return self.page_table[self.table_idx, lo:hi]

    def page(self, lo: int, hi: int) -> torch.Tensor:
        return slot_to_page(self.page_table[self.table_idx, lo:hi], self.page_size)


class AttnPieces(NamedTuple):
    cu_seqlens_q: torch.Tensor
    cu_seqlens_k: torch.Tensor
    cache_seqlens: torch.Tensor
    max_seqlen_q: int
    max_seqlen_k: int
    page_table: torch.Tensor


def gather_attn_pieces(
    reqs: List[Req],
    page_table: torch.Tensor,
    page_size: int,
    device: torch.device,
) -> AttnPieces:
    seqlens_q = [req.extend_len for req in reqs]
    seqlens_k = [req.device_len for req in reqs]
    cached_lens = [req.cached_len for req in reqs]
    max_seqlen_k = max(seqlens_k)
    max_seqlen_q = max(seqlens_q)
    CPU_KWARGS = {"device": "cpu", "dtype": torch.int32, "pin_memory": True}
    cache_seqlens = torch.tensor(seqlens_k, **CPU_KWARGS).to(device, non_blocking=True)
    cu_seqlens_k = torch.tensor([0] + seqlens_k, **CPU_KWARGS).cumsum_(dim=0).to(
        device, non_blocking=True
    )
    if max_seqlen_q == 1:
        cu_seqlens_q = torch.arange(0, len(reqs) + 1, device=device, dtype=torch.int32)
    elif all(l == 0 for l in cached_lens):  # prefill with no cache hit
        cu_seqlens_q = cu_seqlens_k
    else:  # normal extend prefill, with partial cache hit
        cu_seqlens_q = torch.tensor([0] + seqlens_q, **CPU_KWARGS).cumsum_(dim=0).to(
            device, non_blocking=True
        )
    # NOTE: global page table treat page_size = 1, we need slice
    new_page_table = torch.stack(
        [page_table[req.table_idx, : max_seqlen_k : page_size] for req in reqs]
    )
    if page_size > 1:
        new_page_table.div_(page_size, rounding_mode="floor")
    return AttnPieces(
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        cache_seqlens=cache_seqlens,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        page_table=new_page_table,
    )

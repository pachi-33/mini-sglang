"""KV 缓存视图抽象（approach A：薄层包裹现有张量）。

- 主视图: page_table 行 = <req, list<slot_index>>（扁平 slot 序号）
- 辅1:    token_pool 行 = 请求的 token id（与 radix 匹配 key 同源）
- 辅2:    slot // page_size = 页号
- 辅3:    kv_cache = 物理 KV 张量

模块级纯函数供 cache.py / fa.py 等无类实例处调用；KVView 是统一门面。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

if TYPE_CHECKING:
    from minisgl.core import Req
    from minisgl.kvcache import BaseKVCachePool

Indice2D = Tuple[torch.Tensor, torch.Tensor]


def slot_to_page(slots: torch.Tensor, page_size: int) -> torch.Tensor:
    return slots // page_size


def page_to_slot(pages: torch.Tensor, page_size: int) -> torch.Tensor:
    if page_size == 1:
        return pages
    offsets = torch.arange(page_size, device=pages.device, dtype=torch.int32)
    return (pages.unsqueeze(1) + offsets).flatten()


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

    # ---- 写入 ----
    def write_token_slice(self, table_idx: int, start: int, src: torch.Tensor) -> None:
        self.token_pool[table_idx, start : start + len(src)].copy_(
            src.pin_memory(), non_blocking=True
        )

    def write_page_slice(self, table_idx: int, start: int, slots: torch.Tensor) -> None:
        self.page_table[table_idx, start : start + len(slots)] = slots

    # ---- 批量聚散 ----
    def gather_input_ids(self, input_tuple: Indice2D) -> torch.Tensor:
        return self.token_pool[input_tuple]

    def gather_out_loc(self, input_tuple: Indice2D) -> torch.Tensor:
        return self.page_table[input_tuple]

    def write_tokens(self, write_tuple: Indice2D, tokens: torch.Tensor) -> None:
        self.token_pool[write_tuple] = tokens

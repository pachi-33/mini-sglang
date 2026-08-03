"""TokenPoolManager：cache 无关的 token_pool 张量 + table_idx 行池 + token 写入。

承接原 TableManager 的职责（行池 + token_pool），并吸收原 KVView 的
write_token_slice / write_tokens。行容量与 KV 容量独立（max_running_reqs vs num_pages）。
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Tuple

import torch

if TYPE_CHECKING:
    Indice2D = Tuple[torch.Tensor, torch.Tensor]


class TokenPoolManager:
    def __init__(self, max_running_reqs: int, page_table: torch.Tensor) -> None:
        self._free_rows = list(range(max_running_reqs))
        self.page_table = page_table
        # NOTE: dummy request also uses this pool to get the input ids, so we need
        # to make sure the token pool is initialized with valid values (token_id = 0).
        self.token_pool = torch.zeros_like(page_table, dtype=torch.int32)

    @property
    def available_rows(self) -> int:
        return len(self._free_rows)

    def allocate_row(self) -> int:
        return self._free_rows.pop()

    def free_row(self, row: int) -> None:
        self._free_rows.append(row)

    def write_token_slice(self, row: int, start: int, src: torch.Tensor) -> None:
        self.token_pool[row, start : start + len(src)].copy_(
            src.pin_memory(), non_blocking=True
        )

    def write_tokens(self, write_tuple: "Indice2D", tokens: torch.Tensor) -> None:
        self.token_pool[write_tuple] = tokens

"""U3: TokenPoolManager —— 行池分配/回收/守恒 + token 写入。"""

from __future__ import annotations

import pytest
import torch

import minisgl.core as core
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.token_pool import TokenPoolManager


@pytest.fixture(autouse=True)
def reset_global_ctx():
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _make_tpm(max_rows: int = 4, max_seq: int = 16) -> TokenPoolManager:
    page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    return TokenPoolManager(max_rows, page_table)


class TestRowPool:
    def test_allocate_free_reuse(self):
        tpm = _make_tpm(3)
        assert tpm.available_rows == 3
        r0, r1 = tpm.allocate_row(), tpm.allocate_row()
        assert {r0, r1} <= {0, 1, 2} and r0 != r1
        assert tpm.available_rows == 1
        tpm.free_row(r0)
        assert tpm.available_rows == 2
        assert tpm.allocate_row() == r0  # LIFO 复用

    def test_exhaustion_rejects(self):
        tpm = _make_tpm(2)
        tpm.allocate_row()
        tpm.allocate_row()
        assert tpm.available_rows == 0
        with pytest.raises(IndexError):
            tpm.allocate_row()

    def test_token_pool_initialized_zero(self):
        tpm = _make_tpm(2, max_seq=8)
        assert tpm.token_pool.shape == (2, 8)
        assert tpm.token_pool.eq(0).all()


class TestTokenWrites:
    def test_write_token_slice(self):
        tpm = _make_tpm(2, max_seq=8)
        tpm.write_token_slice(0, 1, torch.tensor([10, 11], dtype=torch.int32))
        assert tpm.token_pool[0, 1:3].tolist() == [10, 11]

    def test_write_tokens_scatter(self):
        tpm = _make_tpm(2, max_seq=8)
        mapping = torch.tensor([0, 0], dtype=torch.int64)
        seq_lens = torch.tensor([4, 5], dtype=torch.int64)
        tpm.write_tokens((mapping, seq_lens), torch.tensor([100, 101], dtype=torch.int32))
        assert tpm.token_pool[0, 4].item() == 100
        assert tpm.token_pool[0, 5].item() == 101


class TestCacheWritePageSlice:
    def test_write_page_slice(self):
        ctx = core.Context(page_size=1)
        core.set_global_ctx(ctx)
        page_table = torch.zeros((2, 8), dtype=torch.int32)
        cm = CacheManager(8, 1, page_table, type="radix")
        cm.write_page_slice(0, 1, torch.tensor([5, 6], dtype=torch.int32))
        assert page_table[0, 1:3].tolist() == [5, 6]

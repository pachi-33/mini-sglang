"""U5: share_prefix / release 六区间行为。"""

from __future__ import annotations

import pytest
import torch

import minisgl.core as core
from minisgl.core import Phase, RequestState, SamplingParams
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.view import ReqView


@pytest.fixture(autouse=True)
def reset_global_ctx():
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _make_cm(page_size: int, num_pages: int = 8, max_rows: int = 2, max_seq: int = 16):
    ctx = core.Context(page_size=page_size)
    core.set_global_ctx(ctx)
    page_table = torch.full((max_rows, max_seq), -1, dtype=torch.int32)
    return CacheManager(num_pages, page_size, page_table, type="radix"), page_table


def _make_req(cm, page_table, uid, input_ids, cached_len, output_len=2):
    sampling = SamplingParams(max_tokens=output_len)
    handle = cm.match_req(RequestState(uid=uid, tokens=input_ids,
                                       sampling_params=sampling, output_len=output_len)).cuda_handle
    state = RequestState(
        uid=uid,
        tokens=input_ids,
        sampling_params=sampling,
        output_len=output_len,
        phase=Phase.PREFILL,
        cached_len=cached_len,
        device_len=len(input_ids),
        view=ReqView(uid, handle, page_table, cm.page_table, 1),
    )
    return state


class TestSharePrefixRunning:
    def test_rehandle_and_lock(self):
        cm, page_table = _make_cm(page_size=1)
        req = _make_req(cm, page_table, 0, torch.arange(5, dtype=torch.int32), cached_len=4)
        page_table[0, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        old_handle = req.view.cache_handle
        cm.share_prefix(req)
        assert req.view.cache_handle is not old_handle
        assert cm.prefix_cache.size_info.protected_size == 4  # 新 handle 被锁

    def test_frees_duplicate_slots(self):
        cm, page_table = _make_cm(page_size=1)
        req = _make_req(cm, page_table, 0, torch.arange(5, dtype=torch.int32), cached_len=4)
        page_table[0, :4] = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        # 另一请求已缓存同一 4-token 前缀 → [0,1,2,3] 是重复槽位
        cm.prefix_cache.insert_prefix(
            torch.arange(4, dtype=torch.int32),
            torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        )
        before = len(cm.free_slots)
        cm.share_prefix(req)
        assert len(cm.free_slots) == before + 4  # 重复槽位被释放


class TestReleaseFinished:
    def test_frees_tail_and_makes_evictable(self):
        cm, page_table = _make_cm(page_size=2)
        req = _make_req(cm, page_table, 0, torch.arange(6, dtype=torch.int32), cached_len=5)
        page_table[0, :5] = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
        before = len(cm.free_slots)
        cm.release(req)
        # insert_len = align_down(5, 2) = 4；尾部 [4] 释放
        assert len(cm.free_slots) == before + 1
        assert cm.prefix_cache.size_info.evictable_size == 4
        assert cm.prefix_cache.size_info.protected_size == 0

    def test_release_then_integrity(self):
        cm, page_table = _make_cm(page_size=2, num_pages=8)
        req = _make_req(cm, page_table, 0, torch.arange(6, dtype=torch.int32), cached_len=5)
        # 模拟真实分配：槽 0-4（页 0/1/2）已从 free_slots 弹出给该请求
        cm.free_slots = cm.free_slots[3:]
        page_table[0, :5] = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32)
        cm.release(req)
        cm.check_integrity()  # free + evictable == num_pages

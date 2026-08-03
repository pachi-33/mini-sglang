"""I1: CPU 进程内集成驱动 —— 无 GPU 跑通 调度→分配→元数据→共享→回收 主路径。"""

from __future__ import annotations

import pytest
import torch

import minisgl.core as core
from minisgl.core import Context, SamplingParams
from minisgl.message import UserMsg
from minisgl.engine.cache import CacheManager
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import PrefillManager
from minisgl.engine.token_pool import TokenPoolManager
from minisgl.engine.view import BatchView


@pytest.fixture(autouse=True)
def reset_global_ctx():
    old_ctx = core._GLOBAL_CTX
    core._GLOBAL_CTX = None
    yield
    core._GLOBAL_CTX = old_ctx


def _setup(page_size: int, num_pages: int = 8, max_rows: int = 2, max_seq: int = 16):
    ctx = Context(page_size=page_size)
    core.set_global_ctx(ctx)
    page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    tpm = TokenPoolManager(max_rows, page_table)
    cm = CacheManager(num_pages, page_size, page_table, type="radix")
    decode = DecodeManager(page_size)
    batch_view = BatchView(page_table, tpm.token_pool, page_size)
    prefill = PrefillManager(cm, tpm, decode, batch_view)
    return cm, tpm, decode, prefill, batch_view, page_table


def test_prefill_to_share_to_match_roundtrip():
    page_size, num_pages, max_seq = 1, 16, 16
    cm, tpm, decode, prefill, batch_view, page_table = _setup(
        page_size, num_pages, max_seq=max_seq
    )
    ids = torch.arange(5, dtype=torch.int32)

    # ---- req0: 首次 prefill ----
    prefill.add_one_req(UserMsg(uid=0, input_ids=ids, sampling_params=SamplingParams(max_tokens=3)))
    batch = prefill.schedule_next_batch(prefill_budget=8192)
    assert batch is not None and batch.is_prefill
    batch.padded_reqs = batch.reqs  # CPU 驱动无 GPU engine，手动设置
    req = batch.reqs[0]

    cm.allocate_paged(batch.reqs)
    batch.positions = batch_view.positions(batch, torch.device("cpu"))
    input_tuple = batch_view.input_tuple(batch, torch.device("cpu"))
    write_tuple = batch_view.write_tuple(batch, torch.device("cpu"))

    # write_tuple 描述 prefill 输出 token 的落盘位置（(table_idx, device_len)），
    # 写入后再从同一位置读回应等值，验证 write_tokens / input_ids 往返一致。
    out_ids = torch.arange(len(write_tuple[0]), dtype=torch.int32) + 100
    tpm.write_tokens(write_tuple, out_ids)
    assert torch.equal(batch_view.input_ids(write_tuple), out_ids)

    input_ids = batch_view.input_ids(input_tuple)
    out_loc = batch_view.out_loc(input_tuple)
    assert torch.equal(input_ids, ids)
    assert len(out_loc) == 5
    assert (out_loc >= 0).all() and (out_loc < num_pages * page_size).all()

    for r in batch.reqs:  # 模拟 forward 后的推进
        r.advance()
    assert req.cached_len == 5 and req.device_len == 6
    cm.share_prefix(req)  # 运行中：前缀入树 + 锁

    # ---- req1: 共享同一前缀，应全命中 ----
    prefill.add_one_req(UserMsg(uid=1, input_ids=ids, sampling_params=SamplingParams(max_tokens=3)))
    batch2 = prefill.schedule_next_batch(prefill_budget=8192)
    assert batch2 is not None
    batch2.padded_reqs = batch2.reqs
    req2 = batch2.reqs[0]
    # match_req 匹配 input_ids[:input_len-1] = 前 4 token
    assert req2.view.cache_handle.cached_len == 4
    assert req2.extend_len == 1  # 只需算第 5 个 token

    cm.allocate_paged(batch2.reqs)
    matched = req2.view.cache_handle.get_matched_indices()
    cached = req2.view.cache_handle.cached_len
    assert torch.equal(req2.view.slot(0, cached), matched[:cached])  # 命中段复制进 req2 行

    # ---- 结束路径：释放尾部、回收、账本守恒 ----
    req2.advance()  # 推进一次，使 extend token 槽位进入 cached 区域
    cm.release(req2)
    cm.check_integrity()


def test_scheduler_no_bare_view_calls():
    import inspect
    import minisgl.scheduler.scheduler as sched

    src = inspect.getsource(sched.Scheduler._prepare_batch) + inspect.getsource(sched.Scheduler._forward)
    for forbidden in (".view.build_", ".batch_view.positions", ".cache_manager.allocate_paged"):
        assert forbidden not in src, f"scheduler 仍裸调 {forbidden}"

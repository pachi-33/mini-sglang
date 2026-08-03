"""U5: RequestState 状态机；U6: view 物化时机。"""

from __future__ import annotations

import torch

import minisgl.core as core
from minisgl.core import Phase, RequestState, SamplingParams
from minisgl.scheduler.view import ReqView


def _make_state(uid: int, input_len: int = 5, output_len: int = 3) -> RequestState:
    return RequestState(
        uid=uid,
        tokens=torch.arange(input_len, dtype=torch.int32),
        sampling_params=SamplingParams(max_tokens=output_len),
        output_len=output_len,
    )


class TestStateMachine:
    def test_initial_pending(self):
        s = _make_state(0)
        assert s.phase == Phase.PENDING
        assert s.view is None
        assert s.cached_len == 0 and s.device_len == 0
        assert s.max_device_len == 5 + 3
        assert s.budget == 5

    def test_pending_to_prefill_to_decode(self):
        s = _make_state(0)
        # 准入：设 phase=PREFILL，device_len = 全 prompt 长（非 chunked）
        s.phase = Phase.PREFILL
        s.cached_len = 1  # 命中前缀 1
        s.device_len = 5  # 全 prompt 上设备
        s.chunked = False
        assert s.extend_len == 4
        assert not s.can_decode  # 仍在 prefill
        # 一轮 forward 后的 advance
        s.advance()
        assert s.cached_len == 5 and s.device_len == 6
        assert s.budget == 0  # prompt 全部算完
        # filter_reqs 的 phase 迁移
        s.phase = Phase.DECODE
        assert s.can_decode  # remain_len = 8 - 6 = 2 > 0

    def test_chunked_prefill_stays_out_of_decode(self):
        s = _make_state(0, input_len=20)
        s.phase = Phase.PREFILL
        s.cached_len = 0
        s.device_len = 8  # 第一个 chunk
        s.chunked = True
        s.advance()
        assert s.cached_len == 8 and s.device_len == 9
        assert s.budget == 12  # 20 - 8，仍有 prefill 工作
        # phase 仍 PREFILL：filter_reqs 不会放进 decode
        assert not s.can_decode

    def test_advance_invariant(self):
        s = _make_state(0, input_len=10, output_len=4)  # max_device_len = 14
        s.phase = Phase.PREFILL
        s.cached_len = 2
        s.device_len = 10
        for _ in range(4):  # 只能推进 4 轮 decode（remain_len = 14 - 10 = 4），advance 超过 max 会破坏不变量
            s.advance()
        assert s.cached_len <= s.device_len <= s.max_device_len
        # advance() == complete_one：每轮 cached_len 追上 device_len，再 +1
        # （2,10) -> (10,11) -> (11,12) -> (12,13) -> (13,14)
        assert s.cached_len == 13 and s.device_len == 14
        assert s.remain_len == 0  # 输出耗尽 → 下一轮 filter_reqs 会将其移除

    def test_finished_when_remain_exhausted(self):
        s = _make_state(0, input_len=3, output_len=2)
        s.phase = Phase.DECODE
        s.cached_len = 3
        s.device_len = 5  # max_device_len = 5
        assert not s.can_decode  # remain_len == 0 → finished
        s.phase = Phase.FINISHED


class TestViewMaterialization:
    def _make_view(self, page_size: int = 2, max_rows: int = 4, max_seq: int = 16) -> ReqView:
        page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
        token_pool = torch.zeros((max_rows, max_seq), dtype=torch.int32)
        page_table[1, :6] = torch.arange(6, dtype=torch.int32)
        token_pool[1, :6] = torch.arange(6, dtype=torch.int32) + 100
        return ReqView(1, None, page_table, token_pool, page_size)

    def test_token_slot_page_projection(self):
        view = self._make_view(page_size=2)
        assert view.token(0, 4).tolist() == [100, 101, 102, 103]
        assert view.slot(0, 4).tolist() == [0, 1, 2, 3]
        assert view.page(0, 4).tolist() == [0, 0, 1, 1]

    def test_no_side_effect(self):
        view = self._make_view(page_size=1)
        before_pt = view.page_table.clone()
        before_tp = view.token_pool.clone()
        _ = view.token(0, 6), view.slot(0, 6), view.page(0, 6)
        assert torch.equal(view.page_table, before_pt)
        assert torch.equal(view.token_pool, before_tp)

from __future__ import annotations

import pytest
import torch

import minisgl.core as core
from minisgl.kvcache.naive_cache import NaiveCacheHandle
from minisgl.message import UserMsg
from minisgl.scheduler.cache import CacheManager
from minisgl.scheduler.decode import DecodeManager
from minisgl.scheduler.prefill import ChunkedReq, PrefillManager
from minisgl.scheduler.table import TableManager
from minisgl.scheduler.view import KVView, gather_attn_pieces, page_to_slot, slot_to_page


def _make_view(page_size: int, max_rows: int = 4, max_seq: int = 16) -> KVView:
    page_table = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    token_pool = torch.zeros((max_rows, max_seq), dtype=torch.int32)
    return KVView(page_table, token_pool, page_size)


def _make_req(uid: int, input_ids: torch.Tensor, cached_len: int, output_len: int = 3,
              table_idx: int | None = None) -> core.Req:
    return core.Req(
        input_ids=input_ids,
        table_idx=table_idx if table_idx is not None else uid,
        cached_len=cached_len,
        output_len=output_len,
        uid=uid,
        sampling_params=core.SamplingParams(max_tokens=output_len),
        cache_handle=NaiveCacheHandle(),
    )


class TestSlotPageConversion:
    def test_slot_to_page_page_size_1(self):
        slots = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        assert torch.equal(slot_to_page(slots, 1), slots)

    def test_slot_to_page_page_size_4(self):
        slots = torch.tensor([0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int32)
        assert torch.equal(slot_to_page(slots, 4), torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]))

    def test_page_to_slot_page_size_1_identity(self):
        pages = torch.tensor([0, 1, 2, 3], dtype=torch.int32)
        assert torch.equal(page_to_slot(pages, 1), pages)

    def test_page_to_slot_page_size_4_expand(self):
        pages = torch.tensor([0, 4, 8], dtype=torch.int32)
        assert torch.equal(
            page_to_slot(pages, 4),
            torch.arange(12, dtype=torch.int32),
        )

    def test_slot_page_roundtrip(self):
        page_size = 4
        slots = torch.arange(16, dtype=torch.int32)
        pages = torch.unique(slot_to_page(slots, page_size))
        back = page_to_slot(pages * page_size, page_size)
        assert torch.equal(back, slots)


class TestKVViewRows:
    def test_row_slots_and_row_pages(self):
        view = _make_view(4, max_rows=2, max_seq=16)
        view.page_table[0, :8] = torch.arange(8, dtype=torch.int32)
        req = _make_req(0, torch.arange(9, dtype=torch.int32), cached_len=1)
        assert view.row_slots(req, 0, 8).tolist() == list(range(8))
        assert view.row_pages(req, 0, 8).tolist() == [0, 0, 0, 0, 1, 1, 1, 1]

    def test_row_tokens(self):
        view = _make_view(4, max_rows=2, max_seq=16)
        view.token_pool[0, :8] = torch.arange(8, dtype=torch.int32) + 100
        req = _make_req(0, torch.arange(9, dtype=torch.int32), cached_len=1)
        assert view.row_tokens(req, 0, 8).tolist() == list(range(100, 108))

    def test_write_token_and_page_slice(self):
        view = _make_view(1, max_rows=2, max_seq=8)
        view.write_token_slice(0, 1, torch.tensor([10, 11], dtype=torch.int32))
        view.write_page_slice(0, 1, torch.tensor([5, 6], dtype=torch.int32))
        assert view.token_pool[0, 1:3].tolist() == [10, 11]
        assert view.page_table[0, 1:3].tolist() == [5, 6]


class TestGatherWrite:
    def test_gather_input_ids_and_out_loc(self):
        view = _make_view(1, max_rows=2, max_seq=8)
        view.token_pool[0, :3] = torch.tensor([5, 6, 7], dtype=torch.int32)
        view.page_table[0, :3] = torch.tensor([0, 2, 4], dtype=torch.int32)
        mapping = torch.tensor([0, 0, 0], dtype=torch.int64)
        positions = torch.tensor([0, 1, 2], dtype=torch.int64)
        input_tuple = (mapping, positions)
        assert view.gather_input_ids(input_tuple).tolist() == [5, 6, 7]
        assert view.gather_out_loc(input_tuple).tolist() == [0, 2, 4]

    def test_write_tokens(self):
        view = _make_view(1, max_rows=2, max_seq=8)
        mapping = torch.tensor([0, 0], dtype=torch.int64)
        seq_lens = torch.tensor([4, 5], dtype=torch.int64)
        view.write_tokens((mapping, seq_lens), torch.tensor([100, 101], dtype=torch.int32))
        assert view.token_pool[0, 4].item() == 100
        assert view.token_pool[0, 5].item() == 101


def _make_batch(reqs, phase: str = "prefill") -> core.Batch:
    batch = core.Batch(reqs=reqs, phase=phase)
    batch.padded_reqs = reqs
    return batch


class TestBuilders:
    def test_build_positions_prefill(self):
        view = _make_view(1, max_rows=4, max_seq=16)
        req = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=1)
        pos = view.build_positions(_make_batch([req]), torch.device("cpu"))
        assert pos.tolist() == [1, 2, 3, 4]

    def test_build_input_tuple_decode_fast_path(self):
        view = _make_view(1, max_rows=4, max_seq=16)
        reqs = [
            _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=4),
            _make_req(1, torch.arange(6, dtype=torch.int32), cached_len=5, table_idx=1),
        ]
        batch = _make_batch(reqs, phase="decode")
        batch.positions = view.build_positions(batch, torch.device("cpu"))
        mapping, positions = view.build_input_tuple(batch, torch.device("cpu"))
        assert mapping.tolist() == [0, 1]
        assert positions.tolist() == [4, 5]

    def test_build_write_tuple_chunked_uses_minus_one(self):
        view = _make_view(1, max_rows=4, max_seq=16)
        dec = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=4)
        chunked = ChunkedReq(
            input_ids=torch.arange(5, dtype=torch.int32),
            table_idx=1,
            cached_len=1,
            output_len=3,
            uid=1,
            sampling_params=core.SamplingParams(max_tokens=3),
            cache_handle=NaiveCacheHandle(),
        )
        batch = _make_batch([dec, chunked])
        mapping, seq_lens = view.build_write_tuple(batch, torch.device("cpu"))
        assert mapping.tolist() == [0, 1]
        assert seq_lens.tolist() == [5, -1]


def test_scheduler_module_no_longer_exports_make_helpers():
    import minisgl.scheduler.scheduler as sched
    assert not hasattr(sched, "_make_positions")
    assert not hasattr(sched, "_make_input_tuple")
    assert not hasattr(sched, "_make_write_tuple")


class TestPrefillWrite:
    @pytest.fixture(autouse=True)
    def _reset_ctx(self):
        old_ctx = core._GLOBAL_CTX
        core._GLOBAL_CTX = None
        yield
        core._GLOBAL_CTX = old_ctx

    def test_add_one_req_writes_token_slice_via_view(self):
        ctx = core.Context(page_size=1)
        core.set_global_ctx(ctx)
        page_table = torch.zeros((2, 16), dtype=torch.int32)
        table = TableManager(2, page_table)
        cm = CacheManager(8, 1, page_table, type="radix")
        view = KVView(page_table, table.token_pool, 1)
        decode = DecodeManager(1)
        prefill = PrefillManager(cm, table, decode, view)
        prefill.add_one_req(UserMsg(uid=0, input_ids=torch.arange(5, dtype=torch.int32),
                                    sampling_params=core.SamplingParams(max_tokens=3)))
        batch = prefill.schedule_next_batch(prefill_budget=8192)
        assert batch is not None
        # TableManager.allocate() pops from the end, so the first allocation is row 1.
        table_idx = batch.reqs[0].table_idx
        # token_pool 该行前 5 个 == 提示 token（由 _add_one_req 经 view.write_token_slice 写入）
        assert table.token_pool[table_idx, :5].tolist() == [0, 1, 2, 3, 4]


class TestAttnPieces:
    def _setup(self):
        view = _make_view(2, max_rows=2, max_seq=16)
        view.page_table[0, :8] = torch.arange(8, dtype=torch.int32)
        return view

    def test_decode_max_seqlen_q_1_uses_arange(self):
        view = self._setup()
        req = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=4)  # extend_len == 1
        pieces = gather_attn_pieces([req], view.page_table, 2, torch.device("cpu"))
        assert pieces.max_seqlen_q == 1
        assert pieces.cu_seqlens_q.tolist() == [0, 1]
        assert pieces.cu_seqlens_k.tolist() == [0, 5]
        assert pieces.cache_seqlens.tolist() == [5]

    def test_prefill_no_cache_hit_cu_q_equals_cu_k(self):
        view = self._setup()
        req = _make_req(0, torch.arange(5, dtype=torch.int32), cached_len=0)
        pieces = gather_attn_pieces([req], view.page_table, 2, torch.device("cpu"))
        assert pieces.cu_seqlens_q.tolist() == pieces.cu_seqlens_k.tolist() == [0, 5]

    def test_prefill_partial_hit_page_table_sliced(self):
        view = self._setup()
        req = _make_req(0, torch.arange(7, dtype=torch.int32), cached_len=2)
        pieces = gather_attn_pieces([req], view.page_table, 2, torch.device("cpu"))
        assert pieces.cu_seqlens_q.tolist() == [0, 5]
        assert pieces.cu_seqlens_k.tolist() == [0, 7]
        # 原 fa: page_table[0, :7:2] = [0,2,4,6] 再 //2 = [0,1,2,3]
        assert pieces.page_table.tolist() == [[0, 1, 2, 3]]

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, List

import torch
from minisgl.core import Batch, Phase, RequestState
from minisgl.utils import init_logger

from minisgl.engine.view import BatchView, ReqView

if TYPE_CHECKING:
    from minisgl.message import UserMsg

    from minisgl.engine.cache import CacheManager
    from .decode import DecodeManager
    from minisgl.engine.token_pool import TokenPoolManager

logger = init_logger(__name__)


@dataclass
class PrefillManager:
    cache_manager: CacheManager
    token_pool_manager: TokenPoolManager
    decode_manager: DecodeManager
    batch_view: BatchView
    pending_list: List[RequestState] = field(default_factory=list)

    def add_one_req(self, req: UserMsg) -> None:
        self.pending_list.append(
            RequestState(
                uid=req.uid,
                tokens=req.input_ids,
                sampling_params=req.sampling_params,
                output_len=req.sampling_params.max_tokens,
            )
        )

    def schedule_next_batch(self, prefill_budget: int) -> Batch | None:
        if len(self.pending_list) == 0:
            return None
        token_budget = prefill_budget
        reserved_size = self.decode_manager.inflight_tokens
        reqs: List[RequestState] = []
        chunked_list: List[RequestState] = []
        for state in self.pending_list:
            admitted = self._try_admit_or_resume(state, token_budget, reserved_size)
            if admitted is None:
                break
            token_budget -= admitted.extend_len
            reserved_size += admitted.budget + admitted.output_len
            if admitted.chunked:
                chunked_list.append(admitted)
            reqs.append(admitted)
        if len(reqs) == 0:
            return None
        self.pending_list = chunked_list + self.pending_list[len(reqs):]
        return Batch(reqs=reqs, phase="prefill")

    def _try_admit_or_resume(
        self, state: RequestState, token_budget: int, reserved_size: int
    ) -> RequestState | None:
        if token_budget <= 0:
            return None
        if state.phase == Phase.PENDING:
            return self._admit(state, token_budget, reserved_size)
        return self._resume_chunk(state, token_budget)

    def _admit(self, state, token_budget, reserved_size) -> RequestState | None:
        if self.token_pool_manager.available_rows == 0:
            return None
        handle = self.cache_manager.match_req(state).cuda_handle
        cached_len = handle.cached_len
        extend_len = state.input_len - cached_len
        estimated_len = extend_len + state.output_len
        if estimated_len + reserved_size > self.cache_manager.available_size:
            return None
        self.cache_manager.lock(handle)
        if estimated_len + reserved_size > self.cache_manager.available_size:
            self.cache_manager.unlock(handle)
            return None
        row = self.token_pool_manager.allocate_row()
        if cached_len > 0:  # NOTE: set the cached part
            self.token_pool_manager.write_token_slice(row, 0, state.tokens[:cached_len])
            self.cache_manager.write_page_slice(row, 0, handle.get_matched_indices())
        state.view = ReqView(row, handle, self.batch_view.page_table,
                             self.batch_view.token_pool, self.batch_view.page_size)
        return self._write_chunk(state, cached_len, token_budget)

    def _resume_chunk(self, state, token_budget) -> RequestState | None:
        return self._write_chunk(state, state.cached_len, token_budget)

    def _write_chunk(self, state, cached_len, token_budget) -> RequestState | None:
        remain_len = state.input_len - cached_len
        chunk_size = min(token_budget, remain_len)
        state.phase = Phase.PREFILL
        state.chunked = chunk_size < remain_len
        state.cached_len = cached_len
        state.device_len = cached_len + chunk_size
        # NOTE: update the tokens ids only; new pages will be allocated in the scheduler
        _slice = slice(cached_len, cached_len + chunk_size)
        self.token_pool_manager.write_token_slice(state.table_idx, cached_len, state.tokens[_slice])
        return state

    def abort_req(self, uid: int) -> RequestState | None:
        for i, state in enumerate(self.pending_list):
            if state.uid == uid:
                self.pending_list.pop(i)
                return state if state.view is not None else None
        return None

    @property
    def runnable(self) -> bool:
        return len(self.pending_list) > 0

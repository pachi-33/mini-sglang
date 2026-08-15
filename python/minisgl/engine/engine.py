from __future__ import annotations

from datetime import timedelta
from typing import Any, Dict, NamedTuple, Tuple, TypeAlias

import torch
from minisgl.attention import create_attention_backend
from minisgl.core import Batch, Context, Phase, RequestState, set_global_ctx
from minisgl.distributed import (
    destroy_distributed,
    enable_pynccl_distributed,
    set_pp_info,
    set_tp_info,
)
from minisgl.distributed.pp import broadcast_next_tokens, validate_pp_info
from minisgl.kvcache import create_kvcache_pool, create_linearattn_pool
from minisgl.layers import set_rope_device
from minisgl.models import create_model, load_weight
from minisgl.models.pp import PPModelWrapper, make_pp_key_filter, merge_pp_state_dict
from minisgl.moe import create_moe_backend
from minisgl.utils import div_even, init_logger, is_sm90_supported, is_sm100_supported, torch_dtype

from .cache import CacheManager
from .config import EngineConfig
from .graph import GraphRunner, get_free_memory, mem_GB
from .sample import BatchSamplingArgs, Sampler
from .token_pool import TokenPoolManager
from .view import BatchView, ReqView

logger = init_logger(__name__)


class ForwardOutput(NamedTuple):
    next_tokens_gpu: torch.Tensor
    next_tokens_cpu: torch.Tensor
    copy_done_event: torch.cuda.Event


Indice2D: TypeAlias = Tuple[torch.Tensor, torch.Tensor]


# For overlap scheduling, we also need to cache some other data to avoid IMA
class ForwardInput(NamedTuple):
    batch: Batch
    sample_args: BatchSamplingArgs
    input_tuple: Indice2D  # (token_mapping, positions) （所属req位置，page slot ids）
    write_tuple: Indice2D  # (req_mapping, seq_lens or -1)


class Engine:
    def __init__(self, config: EngineConfig):
        assert not torch.cuda.is_initialized()
        set_tp_info(rank=config.tp_info.rank, size=config.tp_info.size)
        _adjust_config(config)

        self.pp_info = config.pp_info
        if config.pp_info is not None:
            set_pp_info(config.pp_info.rank, config.pp_info.size)
        gpu_id = config.pp_info.gpu if config.pp_info is not None else config.tp_info.rank
        self.device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(self.device)
        torch.manual_seed(42)
        self.stream = torch.cuda.Stream()
        torch.cuda.set_stream(self.stream)
        self.dtype = config.dtype
        self.ctx = Context(config.page_size)
        set_global_ctx(self.ctx)

        self.tp_cpu_group = self._init_communication(config)
        init_free_memory = self._sync_get_memory()[1]
        logger.info_rank0(f"Free memory before loading model: {mem_GB(init_free_memory)}")

        # ======================= Model initialization ========================
        set_rope_device(self.device)
        with torch.device("meta"), torch_dtype(config.dtype):
            self.model = create_model(config.model_config)
        self.base_model = self.model
        if config.pp_info is not None:
            self.model = PPModelWrapper(
                self.model, config.pp_info, device=self.device, dtype=self.dtype
            )
        self.base_model.load_state_dict(self._load_weight_state_dict(config))

        # ======================= KV cache initialization ========================
        self.num_pages = self._determine_num_pages(init_free_memory, config)
        num_tokens = self.num_pages * config.page_size
        self.ctx.kv_cache = self.kv_cache = create_kvcache_pool(
            model_config=config.model_config,
            num_pages=self.num_pages + 1,  # +1 for dummy page
            page_size=config.page_size,
            device=self.device,
            dtype=self.dtype,
            **(
                {"num_layers": config.pp_info.num_local_layers, "layer_offset": config.pp_info.layer_start}
                if config.pp_info is not None
                else {}
            ),
        )
        if config.model_config.is_qwen3_5:
            # Qwen3.5 linear-attention (GatedDeltaNet) layers keep a per-request
            # conv_state (fp16) + recur_state (fp32) instead of paged KV. One slot
            # per page-table row, so request i's state lives at table_idx == i.
            self.ctx.gated_delta_state = create_linearattn_pool(
                model_config=config.model_config,
                num_slots=config.max_running_req + 1,  # +1 for dummy request
                device=self.device,
                **(
                    {"num_layers": config.pp_info.num_local_layers, "layer_offset": config.pp_info.layer_start}
                    if config.pp_info is not None
                    else {}
                ),
            )

        # ======================= Page table initialization ========================
        # NOTE: 1. aligned to 128 bytes; 2. store raw locations instead of pages
        self.max_seq_len = min(config.max_seq_len, num_tokens)
        aligned_max_seq_len = _align_up_32(self.max_seq_len)
        self.ctx.page_table = self.page_table = torch.zeros(  # + 1 for dummy request
            (config.max_running_req + 1, aligned_max_seq_len),
            dtype=torch.int32,
            device=self.device,
        )

        # ======================= KV 资源管理器（engine 拥有） ========================
        self.token_pool_manager = TokenPoolManager(config.max_running_req, self.page_table)
        self.cache_manager = CacheManager(
            self.num_pages, config.page_size, self.page_table, config.cache_type
        )
        self.batch_view = BatchView(
            self.page_table,
            self.token_pool_manager.token_pool,
            config.page_size,
            kv_cache=self.kv_cache,
        )

        # ======================= Attention & MoE backend initialization ========================
        self.ctx.attn_backend = self.attn_backend = create_attention_backend(
            config.attention_backend, config.model_config
        )
        if config.model_config.is_moe:
            self.ctx.moe_backend = self.moe_backend = create_moe_backend(config.moe_backend)

        # ======================= Sampler initialization ========================
        self.sampler = Sampler(self.device, config.model_config.vocab_size)

        post_free_memory = self._sync_get_memory()[0]
        logger.info_rank0(f"Free memory after initialization: {mem_GB(post_free_memory)}")

        # ======================= Graph capture initialization ========================
        self.dummy_req = RequestState(
            uid=-1,
            tokens=torch.tensor([0], dtype=torch.int32, device="cpu"),
            sampling_params=None,  # type: ignore
            output_len=1,
            phase=Phase.DECODE,
            device_len=1,
            max_device_len=1,
            view=ReqView(
                config.max_running_req,
                None,
                self.page_table,
                self.token_pool_manager.token_pool,
                config.page_size,
            ),
        )
        self.page_table[self.dummy_req.table_idx].fill_(num_tokens)  # point to dummy page
        self.graph_runner = GraphRunner(
            stream=self.stream,
            device=self.device,
            model=self.model,
            attn_backend=self.attn_backend,
            cuda_graph_bs=config.cuda_graph_bs,
            cuda_graph_max_bs=config.cuda_graph_max_bs,
            free_memory=init_free_memory,
            max_seq_len=aligned_max_seq_len,
            vocab_size=config.model_config.vocab_size,
            dummy_req=self.dummy_req,
        )

    def _init_communication(self, config: EngineConfig) -> torch.distributed.ProcessGroup:
        if config.pp_info is not None:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.pp_info.rank,
                world_size=config.pp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            return tp_cpu_group
        if config.tp_info.size == 1 or config.use_pynccl:
            torch.distributed.init_process_group(
                backend="gloo",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.group.WORLD
            assert tp_cpu_group is not None
            max_bytes = (
                config.max_forward_len * config.model_config.hidden_size * self.dtype.itemsize
            )
            enable_pynccl_distributed(config.tp_info, tp_cpu_group, max_bytes)
        else:
            torch.distributed.init_process_group(
                backend="nccl",
                rank=config.tp_info.rank,
                world_size=config.tp_info.size,
                timeout=timedelta(seconds=config.distributed_timeout),
                init_method=config.distributed_addr,
            )
            tp_cpu_group = torch.distributed.new_group(backend="gloo")
            assert tp_cpu_group is not None
        return tp_cpu_group

    def _load_weight_state_dict(self, config: EngineConfig) -> Dict[str, torch.Tensor]:
        if config.pp_info is not None:
            filter_fn = make_pp_key_filter(config.pp_info, config.model_config.tie_word_embeddings)
            if config.use_dummy_weight:
                local_weights = {
                    k: torch.randn_like(v, device=self.device)
                    for k, v in self.base_model.state_dict().items()
                    if filter_fn(k)
                }
            else:
                local_weights = dict(
                    load_weight(config.model_path, self.device, filter_fn=filter_fn)
                )
            return merge_pp_state_dict(self.base_model.state_dict(), local_weights, self.dtype)
        if config.use_dummy_weight:
            return {
                k: torch.randn_like(v, device=self.device)
                for k, v in self.model.state_dict().items()
            }
        else:
            return {
                k: (v.to(self.dtype) if v.dtype.is_floating_point else v)
                for k, v in load_weight(config.model_path, self.device)
            }

    def _determine_num_pages(self, old_free_memory: int, config: EngineConfig) -> int:
        if config.pp_info is not None:
            # PP: size each stage's KV cache from ITS OWN GPU's free memory so a
            # smaller stage doesn't OOM; the MIN all_reduce below then makes every
            # stage agree on the smallest page count.
            torch.cuda.synchronize(self.device)
            torch.cuda.empty_cache()
            new_free_memory = get_free_memory(self.device)
            old_free_memory = new_free_memory
        else:
            new_free_memory = self._sync_get_memory()[1]
        num_layers = (
            config.pp_info.num_local_layers
            if config.pp_info is not None
            else config.model_config.num_layers
        )
        cache_per_page = (
            2  # key + value
            * config.model_config.head_dim
            * div_even(config.model_config.num_kv_heads, config.tp_info.size, allow_replicate=True)
            * config.page_size
            * self.dtype.itemsize
            * num_layers
        )
        num_pages = config.num_page_override
        if num_pages is None:
            model_memory = old_free_memory - new_free_memory
            available_memory = int(config.memory_ratio * old_free_memory) - model_memory
            num_pages = available_memory // cache_per_page
        if config.pp_info is not None:
            pages_tensor = torch.tensor([num_pages], dtype=torch.int64, device="cpu")
            torch.distributed.all_reduce(
                pages_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
            )
            num_pages = int(pages_tensor.item())

        assert num_pages > 1, "Not enough memory for KV cache, try reducing --num-pages"
        num_tokens = num_pages * config.page_size
        real_kv_size = num_pages * cache_per_page
        logger.info(f"Allocating {num_tokens} tokens for KV cache, K + V = {mem_GB(real_kv_size)}")
        return num_pages

    def _sync_get_memory(self) -> Tuple[int, int]:
        """Get the min and max free memory across TP ranks.

        In PP each stage reports ITS OWN free memory (cross-stage min/max would
        be misleading on heterogeneous GPUs), and the imbalance check is skipped.
        """
        torch.cuda.synchronize(self.device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        free_memory = get_free_memory(self.device)
        if self.pp_info is not None:
            return free_memory, free_memory
        free_mem_tensor = torch.tensor([free_memory, -free_memory], device="cpu", dtype=torch.int64)
        torch.distributed.all_reduce(
            free_mem_tensor, op=torch.distributed.ReduceOp.MIN, group=self.tp_cpu_group
        )
        min_free_memory = int(free_mem_tensor[0].item())
        max_free_memory = -int(free_mem_tensor[1].item())
        if max_free_memory - min_free_memory > 2 * 1024 * 1024 * 1024:
            logger.error(
                f"Memory across TP ranks are imbalanced:"
                f" min {mem_GB(min_free_memory)}, max {mem_GB(max_free_memory)}"
            )
            raise RuntimeError("Memory across TP ranks are imbalanced")

        return min_free_memory, max_free_memory

    def prepare_batch(self, batch: Batch) -> "ForwardInput":
        """engine 拥有的批级装配：pad + 分配 + BatchView 派生 + 元数据 + 采样参数。"""
        self.graph_runner.pad_batch(batch)
        self.cache_manager.allocate_paged(batch.reqs)
        batch.positions = self.batch_view.positions(batch, self.device)
        input_mapping = self.batch_view.input_tuple(batch, self.device)
        write_mapping = self.batch_view.write_tuple(batch, self.device)
        batch.out_loc = self.batch_view.out_loc(input_mapping)
        batch.input_ids = self.batch_view.input_ids(input_mapping)  # 原 scheduler._forward 的 gather 收进 engine
        self.ctx.attn_backend.prepare_metadata(batch)
        return ForwardInput(
            batch=batch,
            sample_args=self.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )

    def forward_batch(self, batch: Batch, args: BatchSamplingArgs) -> ForwardOutput:
        assert torch.cuda.current_stream() == self.stream
        with self.ctx.forward_batch(batch):
            if self.pp_info is not None:
                logits = self.model.forward()  # wrapper：首级/中间 send，末级返回 logits
            elif self.graph_runner.can_use_cuda_graph(batch):
                logits = self.graph_runner.replay(batch)
            else:
                logits = self.model.forward()

        if self.pp_info is not None and not self.pp_info.is_last:
            # 非末级：参与 next_tokens 广播（阻塞收），拿到本批采样 token
            next_tokens_cpu = broadcast_next_tokens(None, src=self.pp_info.size - 1)
            next_tokens_gpu = next_tokens_cpu.to(self.device, non_blocking=True)
            copy_done_event = torch.cuda.Event()
            copy_done_event.record(self.stream)
        else:
            next_tokens_gpu = self.sampler.sample(logits[: batch.size], args).to(torch.int32)
            next_tokens_cpu = next_tokens_gpu.to("cpu", non_blocking=True)
            copy_done_event = torch.cuda.Event()
            copy_done_event.record(self.stream)
            if self.pp_info is not None:  # 末级：广播给所有 stage
                copy_done_event.synchronize()  # 异步 H2D 完成后再 pickle
                broadcast_next_tokens(next_tokens_cpu, src=self.pp_info.size - 1)
        return ForwardOutput(next_tokens_gpu, next_tokens_cpu, copy_done_event)

    def shutdown(self) -> None:
        self.graph_runner.destroy_cuda_graphs()
        torch.distributed.destroy_process_group()
        destroy_distributed()


def _align_up_32(num: int) -> int:
    return (num + 31) // 32 * 32


def _adjust_config(config: EngineConfig):
    def override(attr: str, value: Any):  # this is dangerous, use with caution
        object.__setattr__(config, attr, value)

    if config.attention_backend == "auto":
        cap = torch.cuda.get_device_capability()
        backend = "triton"
        override("attention_backend", backend)
        logger.info_rank0(f"Auto-selected attention backend: {config.attention_backend}")

    if "trtllm" in config.attention_backend and config.page_size not in [16, 32, 64]:
        override("page_size", 64)

    # Triton backend does not support CUDA graphs (masked loads cause issues on V100)
    if config.attention_backend == "triton":
        override("cuda_graph_max_bs", 0)

    if config.pp_info is not None:
        override("cuda_graph_max_bs", 0)  # graph capture 不能横跨通信
        validate_pp_info(config.pp_info, config.model_config.num_layers)

    if config.model_config.is_moe and config.moe_backend == "auto":
        override("moe_backend", "fused")
        logger.info_rank0(f"Auto-selected MoE backend: {config.moe_backend}")

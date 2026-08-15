from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from minisgl.utils import Registry

if TYPE_CHECKING:
    import torch
    from minisgl.models import ModelConfig

from .base import (
    BaseCacheHandle,
    BaseKVCachePool,
    BasePrefixCache,
    MatchResult,
    SizeInfo,
)
from .linearattn_pool import LinearAttnStatePool


class CacheManagerCreator(Protocol):
    def __call__(self, device: torch.device) -> BasePrefixCache: ...


SUPPORTED_CACHE_MANAGER = Registry[CacheManagerCreator]("Cache Manager")


def create_kvcache_pool(
    model_config: ModelConfig,
    num_pages: int,
    page_size: int,
    dtype: torch.dtype,
    device: torch.device,
    num_layers: int | None = None,
    layer_offset: int = 0,
) -> BaseKVCachePool:
    from .mha_pool import MHAKVCache  # TODO: support other variants (e.g. MLA)

    return MHAKVCache(
        num_kv_heads=model_config.num_kv_heads,
        num_pages=num_pages,
        page_size=page_size,
        num_layers=num_layers if num_layers is not None else model_config.num_layers,
        head_dim=model_config.head_dim,
        device=device,
        dtype=dtype,
        layer_offset=layer_offset,
    )


def create_linearattn_pool(
    model_config: ModelConfig,
    num_slots: int,
    device: torch.device,
    *,
    num_layers: int | None = None,
    layer_offset: int = 0,
) -> "LinearAttnStatePool":
    from .linearattn_pool import LinearAttnStatePool  # avoid circular imports

    # Allocate state only for the stage's linear-attention layers. Full-attn
    # layers never touch the pool, so storing slots for them wastes GPU memory
    # (each slot x layer recur_state is 3MB fp32).
    layer_types = model_config.layer_types
    if layer_types:
        layer_ids = [i for i, t in enumerate(layer_types) if t == "linear_attention"]
    else:  # defensive fallback: no schedule -> treat every layer as linear
        layer_ids = list(range(model_config.num_layers))
    if num_layers is not None:
        layer_ids = [
            i for i in layer_ids if layer_offset <= i < layer_offset + num_layers
        ]

    return LinearAttnStatePool(
        num_slots=num_slots,
        layer_ids=layer_ids,
        conv_dim=model_config.num_k_heads * model_config.head_k_dim * 2
        + model_config.num_v_heads * model_config.head_v_dim,
        conv_kernel=model_config.conv1d_kernel_size,
        num_v_heads=model_config.num_v_heads,
        head_k_dim=model_config.head_k_dim,
        head_v_dim=model_config.head_v_dim,
        device=device,
    )


@SUPPORTED_CACHE_MANAGER.register("naive")
def create_naive_cache(device: torch.device):
    from .naive_cache import NaivePrefixCache

    return NaivePrefixCache(device=device)


@SUPPORTED_CACHE_MANAGER.register("radix")
def create_radix_cache(device: torch.device):
    from .radix_cache import RadixPrefixCache

    return RadixPrefixCache(device=device)


def create_prefix_cache(device: torch.device, type: str) -> BasePrefixCache:
    return SUPPORTED_CACHE_MANAGER[type](device)


__all__ = [
    "create_kvcache_pool",
    "create_linearattn_pool",
    "create_prefix_cache",
    "LinearAttnStatePool",
    "BaseKVCachePool",
    "BaseCacheHandle",
    "BasePrefixCache",
    "SizeInfo",
    "MatchResult",
    "SUPPORTED_CACHE_MANAGER",
]

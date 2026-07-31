import torch

from minisgl.distributed import set_tp_info
from minisgl.kvcache.mha_pool import MHAKVCache


def test_kv_layer_offset():
    set_tp_info(0, 1)
    pool = MHAKVCache(
        num_kv_heads=2,
        num_layers=2,  # 本地只存 2 层
        head_dim=4,
        num_pages=3,
        page_size=1,
        dtype=torch.bfloat16,
        device=torch.device("cpu"),
        layer_offset=14,  # 本地层 0/1 对应全局层 14/15
    )
    # 全局 layer_id 14/15 应映射到本地 buffer 的 [0]/[1]（同一底层存储）
    assert pool.k_cache(14).data_ptr() == pool._k_buffer[0].data_ptr()
    assert pool.v_cache(15).data_ptr() == pool._v_buffer[1].data_ptr()
    # 全局 layer_id 不在本地范围必须抛 IndexError
    import pytest

    with pytest.raises(IndexError):
        pool.k_cache(16)

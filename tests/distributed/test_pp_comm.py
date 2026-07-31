# tests/distributed/test_pp_comm.py
import os
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from minisgl.distributed.pp import broadcast_msgs, broadcast_next_tokens, recv_hidden, send_hidden


def _worker(rank: int, init_file: str) -> None:
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=f"file://{init_file}")
    device = torch.device("cpu")
    if rank == 0:
        send_hidden(
            torch.ones(2, 3, dtype=torch.bfloat16),
            torch.zeros(2, 3, dtype=torch.bfloat16),
            dst=1,
        )
        msgs = broadcast_msgs(["a", "b"])
        toks = broadcast_next_tokens(None, src=1)
    else:
        x, residual = recv_hidden(0, device, torch.bfloat16)
        assert x.tolist() == [[1, 1, 1], [1, 1, 1]], f"x={x.tolist()}"
        assert residual.tolist() == [[0, 0, 0], [0, 0, 0]]
        msgs = broadcast_msgs(None)
        toks = broadcast_next_tokens(torch.tensor([7, 8], dtype=torch.int32), src=1)

    assert msgs == ["a", "b"], f"rank {rank} msgs={msgs}"
    assert toks.tolist() == [7, 8], f"rank {rank} toks={toks.tolist()}"
    dist.destroy_process_group()


def test_pp_comm_roundtrip(tmp_path):
    init_file = str(tmp_path / "pp_comm")
    ctx = mp.get_context("spawn")
    procs = [ctx.Process(target=_worker, args=(r, init_file)) for r in range(2)]
    for p in procs:
        p.start()
    for p in procs:
        p.join()
    assert all(p.exitcode == 0 for p in procs), [p.exitcode for p in procs]

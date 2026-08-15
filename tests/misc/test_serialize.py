from __future__ import annotations

from dataclasses import dataclass
from typing import List

import torch
from minisgl.core import SamplingParams
from minisgl.message import BatchBackendMsg, UserMsg
from minisgl.message.utils import deserialize_type, serialize_type
from minisgl.utils import call_if_main, init_logger

logger = init_logger(__name__)


@dataclass
class A:
    x: int
    y: str
    z: List["A"]
    w: torch.Tensor


@call_if_main(__name__)
def test_serialize_deserialize() -> None:
    tensor = torch.tensor([1, 2, 3], dtype=torch.int32)
    value = A(10, "hello", [A(20, "world", [], tensor)], tensor)
    restored = deserialize_type({"A": A}, serialize_type(value))

    assert restored.x == value.x
    assert restored.y == value.y
    assert restored.z[0].x == value.z[0].x
    assert torch.equal(restored.w, value.w)

    message = BatchBackendMsg([UserMsg(uid=0, input_ids=tensor, sampling_params=SamplingParams())])
    decoded = message.decoder(message.encoder())
    assert decoded.data[0].uid == 0
    assert torch.equal(decoded.data[0].input_ids, tensor)

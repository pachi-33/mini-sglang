# test_pp_inference.py
"""PP e2e：参考(单卡) vs PP(2 级) 前5token一致 + PP 两遍完全一致。

用法：python test_pp_inference.py
需要 gpu0 + gpu1 同时可见（PP 每进程一卡，不能只 CUDA_VISIBLE_DEVICES=1）。
子模式（--mode reference/pp）由驱动 subprocess 调用，隔离全局状态。
"""
import json
import os
import subprocess
import sys
import tempfile

import torch

from minisgl.core import SamplingParams
from minisgl.distributed.pp import PPConfig, PPStage
from minisgl.llm import LLM

MODEL = "Qwen/Qwen3-0.6B"  # 28 层，切 [0,14) + [14,28)
PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
    "The quick brown fox jumps over the",
]
MAX_TOKENS = 8
SP = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=MAX_TOKENS)

PP_CFG = PPConfig(
    stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=1, layer_range=(14, 28))],
    distributed_addr="tcp://127.0.0.1:2345",
)


def _run_one(mode: str, out_path: str) -> None:
    env = dict(os.environ)
    env["MINISGL_DISABLE_OVERLAP_SCHEDULING"] = "1"  # 参考也用 normal_loop，与 PP 对齐
    subprocess.run(
        [sys.executable, __file__, "--mode", mode, "--out", out_path],
        check=True,
        env=env,
    )


def run_mode(mode: str, out_path: str) -> None:
    if mode == "reference":
        llm = LLM(MODEL, dtype=torch.bfloat16)
    elif mode == "pp":
        llm = LLM(MODEL, dtype=torch.bfloat16, pp_config=PP_CFG)
    else:
        raise ValueError(mode)
    out = llm.generate(PROMPTS, SP)
    result = [r["token_ids"] for r in out]
    with open(out_path, "w") as f:
        json.dump(result, f)


def main_driver() -> int:
    with tempfile.TemporaryDirectory() as d:
        ref_path = os.path.join(d, "ref.json")
        pp1_path = os.path.join(d, "pp1.json")
        pp2_path = os.path.join(d, "pp2.json")
        _run_one("reference", ref_path)
        _run_one("pp", pp1_path)
        _run_one("pp", pp2_path)
        with open(ref_path) as f:
            ref = json.load(f)
        with open(pp1_path) as f:
            pp1 = json.load(f)
        with open(pp2_path) as f:
            pp2 = json.load(f)

        assert len(ref) == len(pp1) == len(PROMPTS), (len(ref), len(pp1))
        for i in range(len(PROMPTS)):
            assert ref[i][:5] == pp1[i][:5], (
                f"PP mismatch on prompt {i}:\n  ref={ref[i][:5]}\n  pp ={pp1[i][:5]}"
            )
            assert len(pp1[i]) == MAX_TOKENS, f"output truncated/garbled on prompt {i}"
            assert pp1[i] == pp2[i], f"PP determinism violated on prompt {i}"
        print("PP correctness PASS: first 5 tokens match reference, outputs non-truncated")
        print("PP determinism PASS: two PP runs are identical")
    return 0


if __name__ == "__main__":
    if "--mode" in sys.argv:
        mode = sys.argv[sys.argv.index("--mode") + 1]
        out = sys.argv[sys.argv.index("--out") + 1]
        run_mode(mode, out)
    else:
        sys.exit(main_driver())

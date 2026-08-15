# test_qwen35_pp.py
"""Qwen3.6-27B-int4 PP e2e：参考(harness, 单卡) vs PP(2 级) 前 N token 一致 + PP 确定性。

用法：python test_qwen35_pp.py
需要 gpu0 + gpu1 同时可见（PP 每进程一卡）。参考 harness 运行在 cuda:0，
与 PP 顺序执行（不能并发共享 gpu0 显存）。
子模式（--mode reference/pp）由驱动 subprocess 调用，隔离全局状态。

参考 = ref_qwen3_5.py（逐层反量化，fp16 权重 matmul）。
mini-sglang PP = dtype fp16，[0,32)+[32,64) 两阶段。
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

MODEL = "/home/yaozhenyang/huggingface/Qwen3.6-27B-int4-AutoRound_fp16"
HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ref_qwen3_5.py")
PROMPTS = ["Hello"]
MAX_TOKENS = 8
SP = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=MAX_TOKENS)

PP_CFG = PPConfig(
    stages=[PPStage(gpu=0, layer_range=(0, 32)), PPStage(gpu=1, layer_range=(32, 64))],
    distributed_addr="tcp://127.0.0.1:2345",
)


def _run_one(cmd: list[str], out_path: str) -> None:
    env = dict(os.environ)
    env["MINISGL_DISABLE_OVERLAP_SCHEDULING"] = "1"  # 参考也用 normal_loop，与 PP 对齐
    subprocess.run(cmd, check=True, env=env)


def run_mode(mode: str, prompt: str, out_path: str) -> None:
    if mode == "reference":
        _run_one(
            [
                sys.executable,
                HARNESS,
                "--prompt",
                prompt,
                "--max-new-tokens",
                str(MAX_TOKENS),
                "--cuda",
                "0",
                "--out",
                out_path,
            ],
            out_path,
        )
    elif mode == "pp":
        # 27B int4 的线性注意力 recur_state 每 (slot, layer) 占 3MB fp32，
        # 默认 max_running_req=256 会要 ~24GB —— 本机单卡装不下，e2e 用小并发。
        llm = LLM(
            MODEL,
            dtype=torch.float16,
            pp_config=PP_CFG,
            max_running_req=4,
            num_page_override=2048,
        )
        out = llm.generate([prompt], SP)
        result = [out[0]["token_ids"]]
        with open(out_path, "w") as f:
            json.dump(result, f)
    else:
        raise ValueError(mode)


def main_driver() -> int:
    with tempfile.TemporaryDirectory() as d:
        ref_path = os.path.join(d, "ref.json")
        pp1_path = os.path.join(d, "pp1.json")
        pp2_path = os.path.join(d, "pp2.json")
        prompt = PROMPTS[0]
        # -- reference (harness on cuda:0) --
        subprocess.run(
            [sys.executable, __file__, "--mode", "reference", "--prompt", prompt, "--out", ref_path],
            check=True,
        )
        with open(ref_path) as f:
            ref = json.load(f)["gen_ids"]
        # -- pp x2 --
        subprocess.run(
            [sys.executable, __file__, "--mode", "pp", "--prompt", prompt, "--out", pp1_path],
            check=True,
        )
        subprocess.run(
            [sys.executable, __file__, "--mode", "pp", "--prompt", prompt, "--out", pp2_path],
            check=True,
        )
        with open(pp1_path) as f:
            pp1 = json.load(f)[0]
        with open(pp2_path) as f:
            pp2 = json.load(f)[0]

        print(f"ref : {ref}")
        print(f"pp1 : {pp1}")
        print(f"pp2 : {pp2}")
        n = min(len(ref), len(pp1), MAX_TOKENS)
        assert n > 0, "no generated tokens"
        assert ref[:n] == pp1[:n], (
            f"PP mismatch:\n  ref={ref[:n]}\n  pp ={pp1[:n]}"
        )
        assert pp1 == pp2, f"PP determinism violated:\n  pp1={pp1}\n  pp2={pp2}"
        print(f"PP correctness PASS: first {n} tokens match reference")
        print("PP determinism PASS: two PP runs are identical")
    return 0


if __name__ == "__main__":
    if "--mode" in sys.argv:
        mode = sys.argv[sys.argv.index("--mode") + 1]
        prompt = sys.argv[sys.argv.index("--prompt") + 1]
        out = sys.argv[sys.argv.index("--out") + 1]
        run_mode(mode, prompt, out)
    else:
        sys.exit(main_driver())

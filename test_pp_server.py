# test_pp_server.py
"""PP server e2e：PP server（--pp-stages）输出与单卡参考一致 + 多轮可用 + 同 prompt 重复请求确定性一致。

用法：python test_pp_server.py
需要 gpu0 + gpu1 同时可见。子模式（--mode reference/server）由驱动 subprocess 调用。
"""
import json
import os
import signal
import subprocess
import sys
import tempfile
import time

import httpx
import torch

from minisgl.core import SamplingParams
from minisgl.llm import LLM

MODEL = "Qwen/Qwen3-0.6B"  # 28 层，切 [0,14) + [14,28)
PROMPTS = [
    "Hello, my name is",
    "The capital of France is",
    "The quick brown fox jumps over the",
]
MAX_TOKENS = 8
PP_CFG = "0:0-14,1:14-28"
PORT = 19200


def run_reference(out_path: str) -> None:
    llm = LLM(MODEL, dtype=torch.bfloat16)
    sp = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=MAX_TOKENS)
    out = llm.generate(PROMPTS, sp)
    texts = [r["text"] for r in out]
    with open(out_path, "w") as f:
        json.dump(texts, f)


def _generate_http(prompt: str, port: int) -> str:
    with httpx.Client(timeout=120) as client:
        with client.stream(
            "POST",
            f"http://127.0.0.1:{port}/generate",
            json={"prompt": prompt, "max_tokens": MAX_TOKENS},
        ) as resp:
            text = ""
            for line in resp.iter_lines():
                if not line or not line.startswith("data: "):
                    continue
                payload = line[6:]
                if payload == "[DONE]":
                    break
                text += payload
            return text


def run_pp_server(out_path: str) -> None:
    cmd = [
        sys.executable, "-m", "minisgl",
        "--model", MODEL,
        "--pp-stages", PP_CFG,
        "--port", str(PORT),
    ]
    proc = subprocess.Popen(
        cmd,
        start_new_session=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        for _ in range(180):  # 等 server ready（模型加载 + gloo rendezvous）
            try:
                with httpx.Client(timeout=2) as client:
                    client.get(f"http://127.0.0.1:{PORT}/v1")
                break
            except Exception:
                time.sleep(1)
        else:
            raise RuntimeError("PP server did not become ready")

        texts = [_generate_http(p, PORT) for p in PROMPTS]  # 多轮顺序请求
        texts.append(_generate_http(PROMPTS[0], PORT))  # 重复请求 → 确定性
        with open(out_path, "w") as f:
            json.dump(texts, f)
    finally:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except ProcessLookupError:
            pass


def main_driver() -> int:
    with tempfile.TemporaryDirectory() as d:
        ref_path = os.path.join(d, "ref.json")
        pp_path = os.path.join(d, "pp.json")
        subprocess.run(
            [sys.executable, __file__, "--mode", "reference", "--out", ref_path], check=True
        )
        subprocess.run(
            [sys.executable, __file__, "--mode", "server", "--out", pp_path], check=True
        )
        ref = json.load(open(ref_path))
        pp = json.load(open(pp_path))
        assert len(ref) == len(PROMPTS) == 3
        assert len(pp) == len(PROMPTS) + 1, f"expected 4 server outputs, got {len(pp)}"
        for i in range(len(PROMPTS)):
            assert ref[i] == pp[i], f"prompt {i} mismatch:\n  ref={ref[i]!r}\n  pp ={pp[i]!r}"
            assert len(pp[i]) > 0, f"empty output on prompt {i}"
        assert pp[3] == pp[0], f"determinism violated: repeat of prompt 0 differs"
        print("PP server correctness PASS: server text == single-GPU reference for all prompts")
        print("PP server multi-round PASS: sequential requests served by one server")
        print("PP server determinism PASS: repeat request identical")
    return 0


if __name__ == "__main__":
    if "--mode" in sys.argv:
        mode = sys.argv[sys.argv.index("--mode") + 1]
        out = sys.argv[sys.argv.index("--out") + 1]
        if mode == "reference":
            run_reference(out)
        elif mode == "server":
            run_pp_server(out)
        else:
            raise ValueError(mode)
    else:
        sys.exit(main_driver())

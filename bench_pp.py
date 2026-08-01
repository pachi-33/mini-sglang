"""PP token throughput benchmark: prefill + decode under pipeline parallel.

用法：python bench_pp.py   （需要 gpu0 + gpu1 同时可见）
模型：Qwen/Qwen3-0.6B，28 层切 [0,14) + [14,28)。
对照：同 prompt 单卡（gpu0）decode 吞吐。

每个 phase 跑在独立子进程（LLM 单实例单次 generate，隔离全局状态）。
"""
import json
import subprocess
import sys
import time

import torch

from minisgl.core import SamplingParams
from minisgl.distributed.pp import PPConfig, PPStage
from minisgl.llm import LLM

MODEL = "Qwen/Qwen3-0.6B"
DTYPE = torch.bfloat16
PP_CFG = PPConfig(
    stages=[PPStage(gpu=0, layer_range=(0, 14)), PPStage(gpu=1, layer_range=(14, 28))],
)

BASE = "The capital of France is Paris. The quick brown fox jumps over the lazy dog."
PREFILL_PROMPTS = [BASE * 10] * 8  # ~8 × ~150 tokens
DECODE_PROMPT = BASE * 2           # ~30 tokens
BATCH_PROMPTS = [BASE * 2] * 8     # 8 个并发请求（批量 decode）


def phase_prefill() -> None:
    llm = LLM(MODEL, dtype=DTYPE, pp_config=PP_CFG)
    n_in = sum(len(llm.tokenizer.encode(p)) for p in PREFILL_PROMPTS)
    sp = SamplingParams(temperature=0.0, max_tokens=1)
    t0 = time.time()
    out = llm.generate(PREFILL_PROMPTS, sp)
    dt = time.time() - t0
    n_out = sum(len(r["token_ids"]) for r in out)
    print(json.dumps({"phase": "prefill", "n_in": n_in, "n_out": n_out, "sec": dt,
                      "tps": n_in / dt, "batch": len(PREFILL_PROMPTS)}))


def phase_decode(pp: bool) -> None:
    kwargs = {"pp_config": PP_CFG} if pp else {}
    llm = LLM(MODEL, dtype=DTYPE, **kwargs)
    n_in = len(llm.tokenizer.encode(DECODE_PROMPT))
    sp = SamplingParams(temperature=0.0, max_tokens=256)
    t0 = time.time()
    out = llm.generate([DECODE_PROMPT], sp)
    dt = time.time() - t0
    n_out = len(out[0]["token_ids"])
    print(json.dumps({"phase": "decode_pp" if pp else "decode_1gpu", "n_in": n_in,
                      "n_out": n_out, "sec": dt, "tps": n_out / dt}))


def phase_decode_batch(pp: bool) -> None:
    """批量并发请求的聚合 decode 吞吐（与单卡 2000+ tok/s 的测量口径一致）。"""
    kwargs = {"pp_config": PP_CFG} if pp else {}
    llm = LLM(MODEL, dtype=DTYPE, **kwargs)
    sp = SamplingParams(temperature=0.0, max_tokens=128)
    t0 = time.time()
    out = llm.generate(BATCH_PROMPTS, sp)
    dt = time.time() - t0
    n_out = sum(len(r["token_ids"]) for r in out)
    print(json.dumps({"phase": "decode_batch_pp" if pp else "decode_batch_1gpu",
                      "n_out": n_out, "sec": dt, "tps": n_out / dt,
                      "batch": len(BATCH_PROMPTS)}))


def main() -> None:
    if "--phase" in sys.argv:
        ph = sys.argv[sys.argv.index("--phase") + 1]
        {"prefill": phase_prefill,
         "decode_pp": lambda: phase_decode(True),
         "decode_1gpu": lambda: phase_decode(False),
         "decode_batch_pp": lambda: phase_decode_batch(True),
         "decode_batch_1gpu": lambda: phase_decode_batch(False)}[ph]()
    else:
        results = []
        for ph in ["prefill", "decode_pp", "decode_1gpu",
                   "decode_batch_pp", "decode_batch_1gpu"]:
            r = subprocess.run([sys.executable, __file__, "--phase", ph],
                               capture_output=True, text=True)
            if r.returncode != 0:
                print(f"phase {ph} FAILED rc={r.returncode}")
                print(r.stdout[-2000:])
                print(r.stderr[-2000:])
                sys.exit(1)
            results.append(json.loads(r.stdout.strip().splitlines()[-1]))
        for res in results:
            print(json.dumps(res))


if __name__ == "__main__":
    main()

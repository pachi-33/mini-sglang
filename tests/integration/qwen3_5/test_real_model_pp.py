from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[3]
BENCHMARK = PROJECT_ROOT / "benchmark/single_request/qwen35_int4_pp.py"
EXPECTED_HELLO_TOKENS = [11, 271, 40, 1044, 4313, 310, 958, 279]
DEFAULT_CHUNK_PROMPT = (
    "Test whether Qwen hybrid linear-attention state is preserved when one "
    "single-user prompt is split into multiple prefill chunks."
)


def _require_real_model(*, known_issue: bool = False) -> str:
    if os.environ.get("MINISGL_RUN_27B_TESTS") != "1":
        pytest.skip("set MINISGL_RUN_27B_TESTS=1 to load the external 27B checkpoint")
    if known_issue and os.environ.get("MINISGL_RUN_KNOWN_ISSUE_TESTS") != "1":
        pytest.skip("set MINISGL_RUN_KNOWN_ISSUE_TESTS=1 for the costly known-issue run")
    model_path = os.environ.get("MINISGL_QWEN35_INT4_PATH")
    if not model_path:
        pytest.skip("MINISGL_QWEN35_INT4_PATH is not set")
    if torch.cuda.device_count() < 2:
        pytest.skip("two visible CUDA devices are required")
    return model_path


def _run_benchmark(
    tmp_path: Path,
    model_path: str,
    *,
    name: str,
    prompt_text: str,
    prompt_tokens: int,
    output_tokens: int,
    max_extend_tokens: int = 8192,
) -> dict:
    output_path = tmp_path / f"{name}.json"
    command = [
        sys.executable,
        str(BENCHMARK),
        "--model",
        model_path,
        "--prompt-text",
        prompt_text,
        "--prompt-tokens",
        str(prompt_tokens),
        "--output-tokens",
        str(output_tokens),
        "--max-extend-tokens",
        str(max_extend_tokens),
        "--decode-warmup-intervals",
        "1",
        "--json-out",
        str(output_path),
    ]
    subprocess.run(command, cwd=PROJECT_ROOT, check=True, timeout=1200)
    return json.loads(output_path.read_text(encoding="utf-8"))


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.model_27b
def test_real_qwen35_int4_two_stage_pp_smoke(tmp_path: Path) -> None:
    model_path = _require_real_model()
    result = _run_benchmark(
        tmp_path,
        model_path,
        name="smoke",
        prompt_text="Hello",
        prompt_tokens=0,
        output_tokens=8,
    )
    assert result["request"]["batch_size"] == 1
    assert result["request"]["cache_type"] == "naive"
    assert result["request"]["max_running_requests"] == 1
    assert result["request"]["output_tokens"] == 8
    assert result["request"]["token_ids"] == EXPECTED_HELLO_TOKENS
    assert result["timing"]["ttft_s"] > 0
    assert result["timing"]["decode_tokens_per_s"] > 0


@pytest.mark.gpu
@pytest.mark.multi_gpu
@pytest.mark.model_27b
@pytest.mark.known_issue
@pytest.mark.xfail(
    reason="Qwen3.5 chunked prefill does not restore conv/recurrent state between chunks",
    strict=False,
)
def test_real_qwen35_chunked_prefill_matches_unchunked(tmp_path: Path) -> None:
    model_path = _require_real_model(known_issue=True)
    common = dict(
        tmp_path=tmp_path,
        model_path=model_path,
        prompt_text=DEFAULT_CHUNK_PROMPT,
        prompt_tokens=65,
        output_tokens=8,
    )
    unchunked = _run_benchmark(name="unchunked", max_extend_tokens=8192, **common)
    chunked = _run_benchmark(name="chunked", max_extend_tokens=32, **common)

    assert chunked["request"]["token_ids"] == unchunked["request"]["token_ids"]

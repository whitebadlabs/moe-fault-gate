# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carmen Lok
"""GPU gate test, standalone version of the vLLM PR test.

Boots OLMoE-1B-7B in vLLM for each candidate, scores it against the stored
BF16 reference and checks all four signals against their bands. Needs a CUDA
GPU (about 20 GB free) and a vLLM build with `prompt_logprob_token_ids`.
Set GPU_MEMORY_UTILIZATION (default 0.8) to change the engine's memory share.
"""

import gc
import json
import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

torch = pytest.importorskip("torch")
pytest.importorskip("vllm")
if not torch.cuda.is_available():
    pytest.skip("needs a CUDA GPU", allow_module_level=True)

from kl_gate_utils import (  # noqa: E402
    gate_failures,
    load_reference,
    row_metrics,
    score_candidate,
    summarize,
)

DATA = Path(__file__).resolve().parents[1] / "data"
GATE = json.loads((DATA / "olmoe_kl_gate.json").read_text())


def _shutdown(llm) -> None:
    """Release the engine's GPU memory before the next candidate boots."""
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception as e:  # cleanup below still runs
        print(f"engine shutdown raised {e!r}; GPU memory may not be freed")


@pytest.mark.parametrize("quantization", list(GATE["candidates"]))
def test_moe_quant_kl_gate(quantization: str) -> None:
    from vllm import LLM

    band = GATE["candidates"][quantization]
    if band.get("requires_deep_gemm_e8m0"):
        from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

        if not is_deep_gemm_e8m0_used():
            pytest.skip(f"{quantization} needs DeepGEMM with E8M0 scales on this GPU.")
    ref = load_reference(DATA / GATE["reference"])
    llm = LLM(
        GATE["model"],
        quantization=None if quantization == "bf16" else quantization,
        max_model_len=1024,
        max_logprobs=ref["topk_ids"].shape[1] + 1,
        enforce_eager=True,
        seed=0,
        gpu_memory_utilization=float(os.environ.get("GPU_MEMORY_UTILIZATION", "0.8")),
        **band["engine_args"],
    )
    try:
        cand = score_candidate(llm, ref)
    finally:
        _shutdown(llm)
        del llm
        gc.collect()
        from vllm.distributed.parallel_state import cleanup_dist_env_and_memory

        cleanup_dist_env_and_memory()
    bad = ~np.isfinite(cand)
    assert not bad.any(), f"{quantization}: {int(bad.sum())} non-finite logprobs"
    got = summarize(row_metrics(ref, cand), ref["chunk_lens"] - 1)
    failed = gate_failures(got, band)
    shown = {s: tuple(round(x, 6) for x in v) for s, v in failed.items()}
    assert not failed, f"{quantization}: (got, expected, band) {shown}"

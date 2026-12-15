# moe-fault-gate

Inject known faults into an FP8 Mixture-of-Experts model in vLLM, and check
whether a KL-based logprob gate catches them without flagging harmless runs.

This is the standalone version of the test I proposed in
[vLLM PR #74068](https://github.com/vllm-project/vllm/pull/74068) (closed,
not merged), plus the fault-injection driver I used to calibrate it.

## What it does

1. A frozen token set (64 chunks of 128 tokens, 8,128 scored rows; vLLM docs
   and Python source, stored as token ids) is scored teacher-forced by
   `allenai/OLMoE-1B-7B-0125-Instruct` in BF16. The reference keeps the top-16
   token ids and their logprobs for every row (`data/olmoe_kl_gate_ref.npz`,
   467 KB).
2. A candidate (BF16, online FP8, or online FP8 per-block) is scored at
   exactly those 16 ids plus the true next token, using vLLM's
   `prompt_logprob_token_ids`.
3. Four signals are computed against the reference:
   - `kl`: mean KL(ref || cand) over the top-16 plus one tail bucket
   - `dnll`: mean change in NLL of the true next token
   - `top1_flip_within_ref_topk`: how often the reference top-1 loses first
     place among the reference top-16
   - `kl_p99`: 99th percentile of the per-row KL
4. Each signal must stay inside a two-sided band around its stored expected
   value (`data/olmoe_kl_gate.json`).

### Bands

For each candidate the band is

```
band = max(3 x median paired SE, 1.5 x largest |delta|)
```

over known-good variants of the same config: same-process repeat, restart,
`max_num_seqs=1`, reversed chunk order, `max_num_batched_tokens=256`, CUDA
graphs, and FlashInfer attention. Deltas are paired against the base run; SEs
come from a chunk-level bootstrap. The band is two-sided because some real
faults move dNLL down while KL goes up.

### Faults

All faults go into the live FP8 model through `LLM.apply_model`. Each is
scored, then the original tensors are copied back, and the restore is checked
to be bit-identical.

| kind | what changes | strengths |
|---|---|---|
| scale | FP8 w2 (down-projection) weight scales of every expert in every layer, multiplied | x1.01, x1.05, x1.2 |
| drop | w2 weight scales of N random experts per layer set to zero | 1, 4, 16 experts |
| router | Gaussian noise added to the router (gate) weights, std = s x the weight std | 0.02, 0.1, 0.5 |

## Results (from the PR, plus an H100 re-check of the final PR head)

- Bands calibrated on an NVIDIA GB10 (SM121).
- GB10 and RTX PRO 6000 Blackwell (SM120): 0/24 false flags over the
  known-good runs (8 per candidate), 7/9 faults caught.
- L4 (sm_89), BF16 and FP8 only: 0/16 false flags, the same 7/9 caught.
- H100 (sm_90), at the final PR head: 0/8 false flags per candidate, 7/9
  caught; the largest share of a band used by a known-good run was 66%.
- Missed on every GPU: router noise 0.02 x std and w2 scale x1.01. Both move
  KL less than a harmless batching change does, so they sit inside the noise
  floor by construction.
- FP8 per-block expected values belong to one kernel path (DeepGEMM linears
  and MoE with E8M0 scales). On other paths they land 1 to 5 bands off, so
  that candidate pins `moe_backend=deep_gemm` and is skipped where DeepGEMM
  E8M0 is not in use.

## Layout

```
kl_gate_utils.py        scoring, metrics, bands (from the PR)
fault_gate.py           score a config, inject faults, recompute bands
data/olmoe_kl_gate.json expected values + bands per candidate (from the PR)
data/olmoe_kl_gate_ref.npz  BF16 top-16 reference (from the PR)
tests/                  CPU tests (metrics, gate, faults) + GPU gate test
```

## Run it

Needs one CUDA GPU with about 20 GB free and a vLLM build that has
`SamplingParams.prompt_logprob_token_ids` (the results used the nightly
`0.35.0rc1.dev879+g926d5b192`, torch 2.14.0+cu130).

```bash
pip install -r requirements.txt

# CPU tests (no GPU; vLLM not needed)
pytest tests/test_kl_gate_utils.py tests/test_faults.py

# Gate test for all three candidates (GPU)
pytest tests/test_gate_gpu.py

# FP8 candidate + the 9 faults
python fault_gate.py score --quant fp8 --faults

# Recalibrate bands for one candidate on your GPU
python fault_gate.py score --quant fp8 --out runs/fp8_base.npz
python fault_gate.py score --quant fp8 --out runs/fp8_bs1.npz --max-num-seqs 1
python fault_gate.py score --quant fp8 --out runs/fp8_rev.npz --reverse-order
python fault_gate.py score --quant fp8 --out runs/fp8_mnbt.npz --max-num-batched-tokens 256
python fault_gate.py score --quant fp8 --out runs/fp8_graph.npz --cuda-graphs
python fault_gate.py score --quant fp8 --out runs/fp8_fi.npz --attn FLASHINFER
python fault_gate.py score --quant fp8 --out runs/fp8_restart.npz
# (the PR's bands also included a same-process repeat, which is bit-identical
# to base and does not change the band)
python fault_gate.py bands --base runs/fp8_base.npz runs/fp8_{bs1,rev,mnbt,graph,fi,restart}.npz
```

`fault_gate.py` sets `VLLM_ENABLE_V1_MULTIPROCESSING=0` so the engine runs in
the same process and `apply_model` reaches the live weights.

## Limitations

- One small MoE model (OLMoE, 64 experts, 8 active) and one 8K-token eval set.
- Bands are per quantization scheme and, for FP8 per-block, per kernel path.
  Each new scheme or backend needs its own calibration.
- The two weakest faults are below the noise floor. A tighter floor would need
  more tokens or a less noisy reference, not a smaller band.
- The GPU test and the fault driver in this repo were not re-run after being
  separated from the vLLM tree; the CPU tests were. The scoring code is the
  PR's.

## Differences from the PR files

- `kl_gate_utils.py`: vLLM is imported inside the two scoring functions, so
  the metric code and CPU tests work without vLLM. No other change.
- `tests/test_kl_gate_utils.py`: imports `kl_gate_utils` as a top-level module
  instead of a relative import. No other change.
- `tests/test_gate_gpu.py` builds `vllm.LLM` directly instead of using vLLM's
  test fixtures, and shuts the engine down between candidates.
  `GPU_MEMORY_UTILIZATION` (default 0.8) sets the engine's memory share.
- `fault_gate.py` is new here; the PR did not include the calibration script.

## Notes

AI assistance was used for the prototype, the calibration runs and this
write-up. I reviewed the code and ran the tests.

Contact: Carmen Lok, lok@whitebad.com

Licensed under Apache-2.0, the same license as vLLM.

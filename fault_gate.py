# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Carmen Lok
"""Controlled fault injection + KL gate scoring for an FP8 MoE model in vLLM.

Scores OLMoE-1B-7B (BF16, FP8, or FP8 per-block, quantized online by vLLM)
teacher-forced on a frozen token set against a stored BF16 reference, and
checks four signals against calibrated bands (see kl_gate_utils.py):

    kl                         mean KL(ref || cand) over the ref top-16 + tail
    dnll                       mean NLL change of the true next token
    top1_flip_within_ref_topk  rate at which the ref top-1 loses first place
    kl_p99                     99th percentile of the per-row KL

Subcommands
-----------
score   Boot one configuration, score it, print the gate verdict, and
        optionally save the [rows, k + 1] candidate logprobs (--out).
        With --faults (fp8 only) it also injects nine known weight faults
        one at a time into the live model, scores each, restores the weights,
        and checks that the restore is bit-identical.
bands   Recompute expected values and bands from saved runs: expected = the
        base run; band per signal = max(3 x median paired SE,
        1.5 x largest |delta|) over the known-good runs (paired against base).
build-ref
        Build a new BF16 reference from a directory of text files. Not needed
        for the shipped reference, which stores its token ids.

Faults (all on the FP8 candidate; each restored after scoring)
------
scale   multiply the FP8 w2 (down-projection) weight scales of every expert in
        every MoE layer by 1.01, 1.05 or 1.2
drop    zero the w2 weight scales of 1, 4 or 16 random experts per layer
        (the expert's output becomes zero)
router  add Gaussian noise of 0.02, 0.1 or 0.5 x the weight std to the router
        (gate) weights of every layer

Example
-------
    python fault_gate.py score --quant fp8 --faults
    python fault_gate.py score --quant fp8 --out runs/fp8_base.npz
    python fault_gate.py score --quant fp8 --cuda-graphs --out runs/fp8_graph.npz
    python fault_gate.py bands --base runs/fp8_base.npz runs/fp8_graph.npz ...
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

import kl_gate_utils as G

# Faults are applied through LLM.apply_model, which must reach the live model
# weights. Run the engine in-process so the model object is in this process.
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

HERE = Path(__file__).resolve().parent
DEFAULT_GATE = HERE / "data" / "olmoe_kl_gate.json"

# kind -> strengths. scale: factor - 1; drop: experts per layer;
# router: noise std as a fraction of the router weight std.
FAULTS = {
    "scale": [0.01, 0.05, 0.2],
    "drop": [1, 4, 16],
    "router": [0.02, 0.1, 0.5],
}
_SAVED = "_kl_gate_fault_saved"


# --------------------------------------------------------------------------
# Fault injection. These run inside the model process via LLM.apply_model.
# The original tensors are kept on the model object, so the restore does not
# depend on any state in the caller.
# --------------------------------------------------------------------------
def make_fault(kind: str, strength: float, seed: int = 0):
    """Return fn(model) -> number of tensor elements/experts/layers touched."""
    if kind not in FAULTS:
        raise ValueError(f"unknown fault kind {kind!r}")

    def fn(model):
        import torch

        if getattr(model, _SAVED, None):
            raise RuntimeError("a fault is already applied; restore it first")
        saved = {}
        g = torch.Generator().manual_seed(seed)
        hits = 0
        for name, p in model.named_parameters():
            if kind in ("scale", "drop") and name.endswith("w2_weight_scale"):
                saved[name] = p.data.clone()
                if kind == "scale":
                    # Per-tensor FP8: one scale per expert, so this rescales
                    # the down-projection output of every expert.
                    p.data.mul_(1.0 + strength)
                    hits += p.numel()
                else:
                    # Dim 0 is the expert index. A zero scale zeroes the
                    # expert's output, as if the expert were missing.
                    e = torch.randperm(p.shape[0], generator=g)[: int(strength)]
                    p.data[e.to(p.device)] = 0
                    hits += len(e)
            elif kind == "router" and name.endswith("mlp.gate.weight"):
                saved[name] = p.data.clone()
                noise = torch.randn(p.shape, generator=g).to(p.device)
                std = p.data.float().std()
                p.data.add_((noise * std * strength).to(p.dtype))
                hits += 1
        setattr(model, _SAVED, saved)
        return hits

    return fn


def restore_fault(model):
    """Copy the saved tensors back; return (n restored, all bit-identical)."""
    import torch

    saved = getattr(model, _SAVED, None) or {}
    params = dict(model.named_parameters())
    for name, v in saved.items():
        params[name].data.copy_(v)
    same = all(torch.equal(params[n].data, v) for n, v in saved.items())
    setattr(model, _SAVED, {})
    return len(saved), same


# --------------------------------------------------------------------------
# Scoring helpers
# --------------------------------------------------------------------------
def boot(args, gate: dict, k: int):
    from vllm import LLM

    band = gate["candidates"][args.quant]
    kw = dict(
        model=gate["model"],
        max_model_len=1024,
        max_logprobs=k + 1,
        enforce_eager=not args.cuda_graphs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=0,
        **band.get("engine_args", {}),
    )
    if args.quant != "bf16":
        kw["quantization"] = args.quant
    if args.attn:
        kw["attention_backend"] = args.attn
    if args.moe_backend:
        kw["moe_backend"] = args.moe_backend
    if args.max_num_seqs:
        kw["max_num_seqs"] = args.max_num_seqs
    if args.max_num_batched_tokens:
        kw["max_num_batched_tokens"] = args.max_num_batched_tokens
    if band.get("requires_deep_gemm_e8m0"):
        try:
            from vllm.utils.deep_gemm import is_deep_gemm_e8m0_used

            if not is_deep_gemm_e8m0_used():
                print(
                    f"WARNING: {args.quant} bands are for DeepGEMM with E8M0 "
                    "scales, which is not in use here; expect a flag.",
                    file=sys.stderr,
                )
        except ImportError:
            pass
    print("engine args:", json.dumps({k: v for k, v in kw.items() if k != "model"}))
    return LLM(**kw)


def evaluate(ref, cand, band) -> tuple[dict, dict]:
    if not np.isfinite(cand).all():
        bad = int((~np.isfinite(cand)).sum())
        return {}, {"non_finite_logprobs": (bad, 0, 0)}
    got = G.summarize(G.row_metrics(ref, cand), ref["chunk_lens"] - 1)
    return got, G.gate_failures(got, band)


def report(tag, got, failed, band):
    if not got:
        print(f"{tag:22s} FLAG  {failed}")
        return
    parts = []
    for s in G.SIGNALS:
        use = abs(got[s] - band["expected"][s]) / band["threshold"][s]
        parts.append(f"{s} {got[s]:.5f} ({100 * use:.0f}% of band)")
    verdict = "FLAG " + ",".join(sorted(failed)) if failed else "ok"
    print(f"{tag:22s} {verdict:40s} " + "  ".join(parts))


def cmd_score(args):
    gate = json.loads(Path(args.gate).read_text())
    ref = G.load_reference(Path(args.gate).parent / gate["reference"])
    k = ref["topk_ids"].shape[1]
    band = gate["candidates"][args.quant]
    if args.faults and args.quant != "fp8":
        sys.exit("--faults needs --quant fp8 (it edits the per-tensor w2 scales)")

    t0 = time.time()
    llm = boot(args, gate, k)
    print(f"boot {time.time() - t0:.1f}s")
    n = len(ref["chunk_lens"])
    order = list(range(n))[::-1] if args.reverse_order else None

    t0 = time.time()
    clean = G.score_candidate(llm, ref, order)
    print(f"score {time.time() - t0:.1f}s, {len(clean)} rows")
    got, failed = evaluate(ref, clean, band)
    report(f"{args.quant}", got, failed, band)
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        np.savez(args.out, cand=clean)
    if not args.faults:
        return 1 if failed else 0

    crow = ref["chunk_lens"] - 1
    clean_rows = G.row_metrics(ref, clean)
    caught = 0
    for kind, strengths in FAULTS.items():
        for s in strengths:
            hits = llm.apply_model(make_fault(kind, s))[0]
            if hits == 0:
                sys.exit(f"fault {kind} {s} matched no parameters")
            cand = G.score_candidate(llm, ref, order)
            n_restored, same = llm.apply_model(restore_fault)[0]
            if not same:
                sys.exit(f"restore after {kind} {s} was not bit-identical")
            got, failed = evaluate(ref, cand, band)
            caught += bool(failed)
            report(f"fault {kind} {s}", got, failed, band)
            if got:
                d = G.paired_delta(G.row_metrics(ref, cand), clean_rows, crow)
                dkl, se = d["kl"]
                z = dkl / se if se else float("inf")
                print(f"{'':22s} paired dKL vs clean {dkl:+.5f} (z {z:+.1f}); "
                      f"restored {n_restored} tensors, bit-identical")
            if args.out:
                stem = Path(args.out).with_suffix("")
                np.savez(f"{stem}_fault_{kind}_{s}.npz", cand=cand)
    after = G.score_candidate(llm, ref, order)
    print(f"faults caught {caught}/9; logprobs after all restores identical "
          f"to the clean pass: {np.array_equal(after, clean)}")
    return 0


def cmd_bands(args):
    gate = json.loads(Path(args.gate).read_text())
    ref = G.load_reference(Path(args.gate).parent / gate["reference"])
    crow = ref["chunk_lens"] - 1
    base_rows = G.row_metrics(ref, np.load(args.base)["cand"])
    pairs = [
        G.paired_delta(G.row_metrics(ref, np.load(f)["cand"]), base_rows, crow)
        for f in args.known_good
    ]
    m = G.summarize(base_rows, crow)
    out = {
        "known_good_pairs": len(pairs),
        "expected": {s: round(m[s], 6) for s in G.SIGNALS},
        "threshold": {s: round(v, 6) for s, v in G.gate_threshold(pairs).items()},
    }
    print(json.dumps(out, indent=2))


def cmd_build_ref(args):
    """Build a BF16 top-k reference: chunks of CHUNK tokens from text files."""
    from vllm import LLM

    gate = json.loads(Path(args.gate).read_text())
    llm = LLM(model=gate["model"], max_model_len=1024, max_logprobs=args.k + 1,
              enforce_eager=True, seed=0, gpu_memory_utilization=args.gpu_memory_utilization,
              **gate["candidates"]["bf16"].get("engine_args", {}))
    tok = llm.get_tokenizer()
    chunks = []
    for pattern in args.glob:
        files = sorted(Path(args.source_dir).glob(pattern))
        cands = []
        for f in files:
            ids = tok(f.read_text(errors="ignore"), add_special_tokens=False).input_ids
            if len(ids) >= args.chunk + 64:
                mid = (len(ids) - args.chunk) // 2  # middle of the file
                cands.append(ids[mid : mid + args.chunk])
        if len(cands) < args.per_glob:
            sys.exit(f"{pattern}: only {len(cands)} files are long enough")
        step = len(cands) / args.per_glob  # evenly spaced over sorted files
        chunks += [cands[int(i * step)] for i in range(args.per_glob)]
    ref = G.score_reference(llm, chunks, args.k)
    ref["topk_logprobs"] = ref["topk_logprobs"].astype(np.float16)
    np.savez_compressed(args.out, **ref)
    print(f"wrote {args.out}: {len(chunks)} chunks, {len(ref['target_logprobs'])} rows")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--gate", default=str(DEFAULT_GATE), help="bands JSON")
    p.add_argument("--gpu-memory-utilization", type=float, default=0.9)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("score", help="score one configuration (+ faults)")
    s.add_argument("--quant", default="fp8", choices=["bf16", "fp8", "fp8_per_block"])
    s.add_argument("--faults", action="store_true", help="inject the 9 faults (fp8)")
    s.add_argument("--out", help="save candidate logprobs to this .npz")
    # Known-good variants used for calibration:
    s.add_argument("--cuda-graphs", action="store_true", help="disable eager mode")
    s.add_argument("--attn", help="attention backend, e.g. FLASHINFER")
    s.add_argument("--moe-backend", help="override the JSON moe_backend")
    s.add_argument("--max-num-seqs", type=int, default=0)
    s.add_argument("--max-num-batched-tokens", type=int, default=0)
    s.add_argument("--reverse-order", action="store_true", help="submit chunks reversed")

    b = sub.add_parser("bands", help="recompute expected values and bands")
    b.add_argument("--base", required=True, help="base run .npz")
    b.add_argument("known_good", nargs="+", help="known-good variant .npz files")

    r = sub.add_parser("build-ref", help="build a new BF16 reference")
    r.add_argument("--source-dir", required=True)
    r.add_argument("--glob", nargs="+", default=["docs/**/*.md", "vllm/**/*.py"])
    r.add_argument("--per-glob", type=int, default=32)
    r.add_argument("--chunk", type=int, default=128)
    r.add_argument("--k", type=int, default=16)
    r.add_argument("--out", required=True)

    args = p.parse_args()
    fn = {"score": cmd_score, "bands": cmd_bands, "build-ref": cmd_build_ref}[args.cmd]
    sys.exit(fn(args) or 0)


if __name__ == "__main__":
    main()

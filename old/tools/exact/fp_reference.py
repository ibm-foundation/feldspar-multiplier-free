#!/usr/bin/env python3
"""Floating-point reference nll for the trained model on the SAME token slice
the exact-profile forward uses. The exact-inference profile scores nll on the
first N positions of tools/fixtures/token_ids_mup.npz['eval'] as ONE
sequence (loss over targets 1..N-1); to quantify the exact-profile-vs-fp gap
honestly the fp model must be scored on the identical short prefix (short
context -> higher mean loss; NOT comparable to 512-window numbers).

  python fp_reference.py --model example-org/dense-model \
      --ids tools/fixtures/token_ids_mup.npz --positions 32 [--dtype float32]

Prints the fp nll at the profile's slice, plus a few context lengths so the
short-context effect is visible and the model's sanity is confirmed (the long
window should approach the head-rate fp reference ~2.31).
"""
import argparse, os, sys, time
import numpy as np, torch


def seq_nll(model, ids, dev):
    """nll/token over targets 1..T-1 for a single sequence, matching the
    exact-profile forward's definition (log_softmax, mean over next tokens)."""
    t = torch.tensor(ids, dtype=torch.long, device=dev)[None, :]
    with torch.no_grad():
        lg = model(t).logits[0].double()            # [T, V]
    lp = torch.log_softmax(lg, -1)
    T = len(ids)
    return float(-lp[torch.arange(T - 1), t[0, 1:]].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="example-org/dense-model")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--positions", type=int, default=32)
    ap.add_argument("--dtype", default="float32", choices=["float32", "float64", "bfloat16"])
    ap.add_argument("--split", default="eval", help="fixture key (eval | eval_holdout)")
    ap.add_argument("--windows", type=int, default=0, help="score N windows of 512 as the protocol does (0 = the prefix sweep)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dt = getattr(torch, a.dtype)
    t0 = time.time()
    _fx = np.load(a.ids)
    ev = _fx[a.split].astype(np.int64)
    print(f"[split] {a.split} ({len(ev)} tokens)", flush=True)
    from transformers import AutoModelForCausalLM
    print(f"[load] {a.model} dtype={a.dtype} on {dev}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dt).to(dev).eval()
    print(f"[load] done {time.time()-t0:.0f}s", flush=True)
    # headline: the profile's exact slice
    n = a.positions
    nll_n = seq_nll(model, ev[:n], dev)
    print(f"=== fp reference ({a.model}, dtype {a.dtype}) ===", flush=True)
    print(f"  eval[:{n}] as one sequence: fp nll/tok = {nll_n:.4f}   "
          f"[compare directly to exact-profile on the same {n} positions]", flush=True)
    if a.windows:
        per = [seq_nll(model, ev[w * 512:(w + 1) * 512 + 1], dev) for w in range(a.windows)]
        import statistics as _st
        print(f"  PROTOCOL {a.windows}x512 on '{a.split}': fp nll/tok = {sum(per)/len(per):.4f} "
              f"(s.e.m. {_st.stdev(per)/len(per)**0.5:.4f})", flush=True)
        return
    # context-length sweep (same prefix, growing length) — shows short-context effect
    for L in [n, 64, 128, 256, 512]:
        if L == n or L > len(ev):
            continue
        print(f"  eval[:{L}] as one sequence: fp nll/tok = {seq_nll(model, ev[:L], dev):.4f}", flush=True)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

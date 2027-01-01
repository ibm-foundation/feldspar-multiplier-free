#!/usr/bin/env python3
"""Evaluate an EXACT-PROFILE fsc container over the standard windows with the
exact profile's TORCH MIRROR on the GPU (tools/exact/profile_torch.py: op for
op the served forward — folded weights, rope table / rotors, base-2 softmax,
pinned Newton reciprocal/rsqrt, exact-SiLU form; float64; agrees with the
exact engine to ~1e-14 relative on the fixtures, NOT bit-exact — declared).
Prints nll/tok in nats and bits, per window, mean and s.e.m.

  python profile_eval_gpu.py --container DIR --ids tools/fixtures/token_ids_mup.npz [--ctx 512] [--windows 31]
"""
import argparse, math, os, sys, time
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from profile_torch import ProfileTorch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=0, help="0 = all non-overlapping windows in the eval ids")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    t0 = time.time()
    fwd, params, side = ProfileTorch.from_container(a.container, device=a.device)
    print(f"container decoded in {time.time()-t0:.0f}s: {len(params)} coded tensors, {len(side)} side tensors, device {a.device}, position={fwd.position}", flush=True)
    ids = np.load(a.ids)["eval"].astype(np.int64)
    n = (len(ids) - 1) // a.ctx
    if a.windows: n = min(n, a.windows)
    per = []
    with torch.no_grad():
        for w in range(n):
            seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=a.device)
            nll = float(fwd.nll(params, side, seq))
            per.append(nll)
            print(f"  window {w+1}/{n}: nll {nll:.4f} nats ({nll/math.log(2):.4f} bits)  [{time.time()-t0:.0f}s]", flush=True)
    per = np.array(per)
    mean = per.mean(); sem = per.std(ddof=1) / math.sqrt(len(per)) if len(per) > 1 else float("nan")
    print(f"EXACT-PROFILE (torch mirror, {a.device}, float64) nll/tok = {mean:.4f} nats = {mean/math.log(2):.4f} bits "
          f"over {len(per)} windows x ctx {a.ctx} (s.e.m. {sem:.4f})  [measured; forward = spec v4.5 exact profile op for op; "
          f"arithmetic = float64 mirror of the pinned procedures, ~1e-14 relative from the exact engine — NOT bit-exact]", flush=True)
    print("PER-WINDOW " + " ".join(f"{x:.5f}" for x in per), flush=True)

if __name__ == "__main__":
    main()

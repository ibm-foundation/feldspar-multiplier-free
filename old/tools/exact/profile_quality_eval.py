#!/usr/bin/env python3
"""Exact-profile QUALITY number on the standard wt2-test protocol (31 windows x
512, MuP tokenizer) — the float64 mirror of the served forward (op for op:
folded weights, rope table, base-2 softmax, pinned Newton recip/rsqrt, exact
SiLU; agrees with the fixed i128 engine to ~1e-14, confirmed bit-close at 4dp
on eval[:32]). Loads the cached decoded weights (float32, proven to match the
engine to 4dp) so no 45-min re-decode. Reports mean nll, s.e.m., and Δ vs the
fp32 reference, matching the head-rate table.

  python profile_quality_eval.py --container DIR --cache DIR --ids IDS.npz [--fp 2.3071] [--windows 31]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from fspec3.container import iter_coded, read_side
from fspec3.fastenc import decode_tensor_mixed
DT = torch.float64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--cache", default=None, help="decoded-weights cache (float32); decode if absent")
    ap.add_argument("--ids", required=True)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=0, help="0 = all non-overlapping windows")
    ap.add_argument("--fp", type=float, default=None, help="fp32 reference nll for Delta")
    ap.add_argument("--overlay", default=None,
                    help="dir of reseed .npz (key 'w') / settle .npy overlays applied over the cache — "
                         "lets a gated artifact be scored WITHOUT writing the container")
    ap.add_argument("--split", default="eval",
                    help="fixture key to score: 'eval' (the gate's own 31x512 protocol) or "
                         "'eval_holdout' (disjoint windows, never used by any accept/reject gate — "
                         "the de-biased number after gated sweeps)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    c = read_side(a.container)
    params = {}
    if a.cache and os.path.exists(os.path.join(a.cache, "_done")):
        print(f"[decode] cache {a.cache}", flush=True)
        for f in os.listdir(a.cache):
            if f.endswith(".npy"):
                params[f[:-4].replace("__", "/")] = torch.from_numpy(
                    np.ascontiguousarray(np.load(os.path.join(a.cache, f)).astype(np.float64))).to(dev)
    else:
        if a.cache: os.makedirs(a.cache, exist_ok=True)
        for i, (name, rows, rc, menu) in enumerate(iter_coded(a.container), 1):
            W = decode_tensor_mixed(rows, rc, menu); del rows
            if f"{name}.perm" in c.i32:
                perm = c.i32[f"{name}.perm"].astype(np.int64); Wu = np.empty_like(W); Wu[:, perm] = W; W = Wu
            if a.cache: np.save(os.path.join(a.cache, name.replace("/", "__") + ".npy"), W.astype(np.float32))
            params[name] = torch.tensor(W, dtype=DT, device=dev); del W
            if i % 40 == 0: print(f"[decode] {i} tensors {time.time()-t0:.0f}s", flush=True)
        if a.cache: open(os.path.join(a.cache, "_done"), "w").write("ok")
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    if a.overlay:
        n_ov = 0
        for f in sorted(os.listdir(a.overlay)):
            name = f.rsplit(".", 1)[0].replace("__", "/")
            if f.endswith(".npz") and name in params:
                params[name] = torch.from_numpy(np.load(os.path.join(a.overlay, f))["w"].astype(np.float64)).to(dev); n_ov += 1
            elif f.endswith(".npy") and name in side:
                side[name] = torch.from_numpy(np.load(os.path.join(a.overlay, f)).astype(np.float64)).to(dev); n_ov += 1
        print(f"[overlay] {n_ov} tensors from {a.overlay}", flush=True)
    print(f"[load] {len(params)} coded, {len(side)} side, {time.time()-t0:.0f}s", flush=True)
    fwd = ProfileTorch(arch, device=dev)
    _fx = np.load(a.ids)
    assert a.split in _fx, f"fixture has no '{a.split}' (keys: {sorted(_fx.files)})"
    ids = _fx[a.split].astype(np.int64)
    print(f"[split] scoring '{a.split}' ({len(ids)} tokens)", flush=True)
    n = (len(ids) - 1) // a.ctx
    if a.windows: n = min(n, a.windows)
    per = []
    with torch.no_grad():
        for w in range(n):
            seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
            nll = float(fwd.nll(params, side, seq)); per.append(nll)
            print(f"  window {w+1}/{n}: nll {nll:.4f} ({nll/math.log(2):.4f} bits)  [{time.time()-t0:.0f}s]", flush=True)
    per = np.array(per)
    mean = per.mean(); sem = per.std(ddof=1) / math.sqrt(len(per)) if len(per) > 1 else float("nan")
    dtxt = f", Δfp {mean - a.fp:+.4f}" if a.fp else ""
    print(f"EXACT-PROFILE (torch mirror, float64) nll/tok = {mean:.4f} nats = {mean/math.log(2):.4f} bits "
          f"over {len(per)} windows x ctx {a.ctx} (s.e.m. {sem:.4f}){dtxt}  [measured; spec v4.5 exact profile; "
          f"attention IN-CODEC exact base-2 softmax — NOT weights-only]", flush=True)


if __name__ == "__main__":
    main()

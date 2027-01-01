#!/usr/bin/env python3
"""Screen MIXED per-tensor rate allocations at a target bpw (David 2026-08-19:
"educated guess on the allocation of C2 vs C3 vs C4 per tensor"). Each tensor
is encoded FROM THE FOLDED FP WEIGHTS at its assigned class (no double
quantization), the side dyads are taken from the container, and the whole
allocation is scored by ONE exact eval on the full protocol.

Allocation rule (the educated guess): per-tensor cost of dropping to C2 is
measured (the rate-walk map, 8-window probes); cost of an intermediate class
is interpolated linearly in class index and EXTRAPOLATED below C2 (C1/C0 were
never measured — declared as a guess, which the exact eval then judges). Each
tensor takes argmin_c [cost(c) + lam*bits(c)]; lam is bisected to hit the
target bpw. Uniform-class bpw anchors are the measured all-C4/C3/C2 artifacts
(4.005 / 3.505 / 3.005), i.e. 0.5 bpw per class step.

  python mixed_alloc_eval.py --container DIR --cache DIR --ids IDS.npz \
      --snapshot SNAP --map-json MAP --target 3.0 [--split eval]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from profile_sensitivity_map import quantize_gpu, cb_torch
from head_recode import load_cached
from fspec3.container import read_side
DT = torch.float64
LN2 = math.log(2.0)
CLASSES = ["C0", "C1", "C2", "C3", "C4"]
BITS = {c: 2.005 + 0.5 * i for i, c in enumerate(CLASSES)}     # measured anchors at C2/C3/C4


def fold_of(name, res_mult, head_fold):
    if name.endswith(("q_proj", "gate_proj")): return 1.0 / LN2
    if name.endswith("up_proj"): return LN2
    if name.endswith(("o_proj", "down_proj")): return res_mult
    if name == "lm_head": return head_fold
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True); ap.add_argument("--snapshot", required=True)
    ap.add_argument("--map-json", required=True)
    ap.add_argument("--target", type=float, required=True, help="target artifact bpw")
    ap.add_argument("--floor", default="C1", choices=CLASSES, help="lowest class the allocator may use")
    ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--windows", type=int, default=31)
    ap.add_argument("--split", default="eval"); ap.add_argument("--fp", type=float, default=2.3071)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    res_mult = float(hf.get("residual_multiplier", 1.0)); ls = float(hf.get("logits_scaling", 1.0))
    head_fold = 1.0 if abs(math.log2(ls) - round(math.log2(ls))) < 1e-9 else 1.0 / ls
    c = read_side(a.container)
    perms = {k[:-5]: v.astype(np.int64) for k, v in c.i32.items() if k.endswith(".perm")}
    params = load_cached(a.cache, dev)                      # for shapes + untouched tensors
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    fwd = ProfileTorch(arch, device=dev)
    _fx = np.load(a.ids); ids = _fx[a.split].astype(np.int64)
    nwin = min((len(ids) - 1) // a.ctx, a.windows)
    idxm = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    handles = {}
    def fp_w(name):
        k = ("lm_head.weight" if name == "lm_head" else "model." + name + ".weight")
        if k not in idxm and name == "lm_head": k = "model.embed_tokens.weight"
        f = idxm[k]
        if f not in handles: handles[f] = safe_open(os.path.join(a.snapshot, f), framework="pt")
        return handles[f].get_tensor(k).to(torch.float64)

    # measured C4->C2 cost per tensor (0 where unmeasured, e.g. embed/head groups)
    cost_c2 = {}
    for p in json.load(open(a.map_json)):
        if p["rc"] == "C2":
            cost_c2[p["name"]] = max(p["cost"], 0.0)
    npar = {k: v.numel() for k, v in params.items()}
    tot = sum(npar.values())
    lo_i = CLASSES.index(a.floor)

    def cost_of(name, ci):
        """interpolate/extrapolate the measured C4->C2 cost linearly in class index"""
        return cost_c2.get(name, 0.0) * (4 - ci) / 2.0

    def alloc_for(lam):
        al = {}
        for k in params:
            best, bc = None, None
            for ci in range(lo_i, 5):
                v = cost_of(k, ci) + lam * BITS[CLASSES[ci]] * npar[k] / tot
                if best is None or v < best: best, bc = v, CLASSES[ci]
            al[k] = bc
        bpw = sum(BITS[al[k]] * npar[k] for k in params) / tot
        return al, bpw

    lo, hi = 1e-6, 1e3
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        al, bpw = alloc_for(mid)
        if bpw > a.target: lo = mid
        else: hi = mid
    al, bpw = alloc_for(hi)
    from collections import Counter
    print(f"[alloc] target {a.target} -> bpw {bpw:.3f}; classes {dict(Counter(al.values()))}", flush=True)
    for k in sorted(params, key=lambda k: -npar[k])[:6]:
        print(f"    {k:34s} {npar[k]/1e6:6.1f}M -> {al[k]}", flush=True)

    vals_by = {cn: cb_torch(cn, dev) for cn in set(al.values())}
    for k in params:
        Wf = (fp_w(k) * fold_of(k, res_mult, head_fold)).to(dev)
        p = perms.get(k)
        Wp = Wf[:, torch.tensor(p, device=dev)] if p is not None else Wf
        Q = quantize_gpu(Wp.float(), vals_by[al[k]]).to(DT)
        if p is not None:
            Qf = torch.empty_like(Q); Qf[:, torch.tensor(p, device=dev)] = Q; Q = Qf
        params[k] = Q
    print(f"[encode] {len(params)} tensors from folded fp at their classes  {time.time()-t0:.0f}s", flush=True)
    per = []
    with torch.no_grad():
        for w in range(nwin):
            seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
            per.append(float(fwd.nll(params, side, seq)))
    m = float(np.mean(per)); sem = float(np.std(per, ddof=1) / math.sqrt(len(per)))
    print(f"=== MIXED ALLOC target {a.target} (floor {a.floor}): bpw {bpw:.3f}  nll {m:.4f} "
          f"(sem {sem:.4f})  Δfp {m - a.fp:+.4f}  [split {a.split}; plain argmin from folded fp, "
          f"side dyads from the container = NOT re-settled] ===", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"target": a.target, "floor": a.floor, "bpw": bpw, "nll": m, "alloc": al}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

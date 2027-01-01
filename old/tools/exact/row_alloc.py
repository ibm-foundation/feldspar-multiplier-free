#!/usr/bin/env python3
"""PER-ROW variable-rate allocation (David 2026-08-19: "this is about
accommodating outliers"). Rows are the unit the codec already supports — the
stream stores a class per row (RowEncoding.rc, decode_tensor_mixed) — so no
format change. A small fraction of rows carry the heavy tail (pythia-70m
prior: top-1% of qkv rows carried 31% of a codebook doubling's gain); give
those rows C4 and drop the flat bulk to C1/C0 at the same total bits.

Pass 1: per row, per class, the exact coding error from the FOLDED FP weights
        (the codec's own objective), on GPU.
Pass 2: one GLOBAL lambda (bisected to the bpw target) assigns every row
        argmin_c [err(row,c) + lam*bits(c)*cols]; rows are re-encoded at their
        class and assembled.
Then ONE exact eval on the full protocol judges the allocation.

Bits: log2(|codebook|)/4 per weight (C0 1.90 .. C4 3.90), matching the measured
uniform anchors (all-C2 3.005 / all-C3 3.505 / all-C4 4.005 bpw).

  python row_alloc.py --container DIR --cache DIR --ids IDS.npz --snapshot SNAP \
      --target 3.0 [--classes C1,C2,C3,C4] [--split eval] [--out J]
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
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--classes", default="C1,C2,C3,C4")
    ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--windows", type=int, default=31)
    ap.add_argument("--split", default="eval"); ap.add_argument("--fp", type=float, default=2.3071)
    ap.add_argument("--out", default=None)
    ap.add_argument("--err-cache", default=None,
                    help="npz of per-row per-class coding errors: load if present, else compute and save. "
                         "Pass 1 is target-INDEPENDENT (~75 min), so every later bpw target is near-instant.")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    CL = a.classes.split(",")
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    res_mult = float(hf.get("residual_multiplier", 1.0)); ls = float(hf.get("logits_scaling", 1.0))
    head_fold = 1.0 if abs(math.log2(ls) - round(math.log2(ls))) < 1e-9 else 1.0 / ls
    c = read_side(a.container)
    perms = {k[:-5]: v.astype(np.int64) for k, v in c.i32.items() if k.endswith(".perm")}
    params = load_cached(a.cache, dev)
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

    vals = {cn: cb_torch(cn, dev) for cn in CL}
    BITS_W = {cn: math.log2(vals[cn].shape[0]) / 4.0 for cn in CL}
    print(f"[bits/weight] " + "  ".join(f"{cn} {BITS_W[cn]:.2f}" for cn in CL), flush=True)

    names = sorted(params.keys())
    err = {}                                  # name -> (R, len(CL)) float32 cpu
    cols = {}
    if a.err_cache and os.path.exists(a.err_cache):
        z = np.load(a.err_cache, allow_pickle=False)
        assert list(z["classes"]) == CL, f"cache classes {list(z['classes'])} != {CL}"
        for name in names:
            err[name] = torch.from_numpy(z["e:" + name]); cols[name] = int(z["c:" + name])
        print(f"[pass1] loaded from {a.err_cache}  {time.time()-t0:.0f}s", flush=True)
        names_todo = []
    else:
        names_todo = names
    print(f"=== pass 1: per-row coding error, {len(names_todo)} tensors x {len(CL)} classes ===", flush=True)
    for i, name in enumerate(names_todo, 1):
        Wf = (fp_w(name) * fold_of(name, res_mult, head_fold)).to(dev)
        p = perms.get(name)
        Wp = Wf[:, torch.tensor(p, device=dev)] if p is not None else Wf
        cols[name] = Wp.shape[1]
        e = torch.empty((Wp.shape[0], len(CL)), dtype=torch.float32, device=dev)
        W32 = Wp.float()
        for j, cn in enumerate(CL):
            Q = quantize_gpu(W32, vals[cn])
            e[:, j] = ((W32 - Q) ** 2).sum(1)
            del Q
        err[name] = e.cpu(); del Wf, Wp, W32, e
        if i % 40 == 0: print(f"  [pass1] {i}/{len(names_todo)}  {time.time()-t0:.0f}s", flush=True)
    if a.err_cache and names_todo:
        os.makedirs(os.path.dirname(a.err_cache) or ".", exist_ok=True)
        np.savez(a.err_cache, classes=np.array(CL),
                 **{("e:" + n): err[n].numpy() for n in names},
                 **{("c:" + n): np.array(cols[n]) for n in names})
        print(f"[pass1] saved -> {a.err_cache}", flush=True)

    tot_w = sum(err[n].shape[0] * cols[n] for n in names)
    def assign(lam):
        alloc, bits = {}, 0.0
        for n in names:
            e = err[n]                                        # (R, K)
            cst = e + lam * torch.tensor([BITS_W[cn] * cols[n] for cn in CL])[None, :]
            k = cst.argmin(1)
            alloc[n] = k
            bits += sum(float((k == j).sum()) * BITS_W[CL[j]] * cols[n] for j in range(len(CL)))
        return alloc, bits / tot_w
    lo, hi = 1e-12, 1e6
    for _ in range(50):
        mid = math.sqrt(lo * hi)
        _, bpw = assign(mid)
        if bpw > a.target: lo = mid
        else: hi = mid
    alloc, bpw = assign(hi)
    frac = {cn: 0 for cn in CL}
    for n in names:
        for j, cn in enumerate(CL): frac[cn] += int((alloc[n] == j).sum())
    nrow = sum(err[n].shape[0] for n in names)
    print(f"[alloc] target {a.target} -> bpw {bpw:.3f}; rows per class: "
          + "  ".join(f"{cn} {frac[cn]} ({100.0*frac[cn]/nrow:.1f}%)" for cn in CL), flush=True)

    print(f"=== pass 2: assemble rows at their classes ===", flush=True)
    for i, name in enumerate(names, 1):
        Wf = (fp_w(name) * fold_of(name, res_mult, head_fold)).to(dev)
        p = perms.get(name)
        Wp = Wf[:, torch.tensor(p, device=dev)] if p is not None else Wf
        W32 = Wp.float(); Q = torch.empty_like(W32)
        k = alloc[name].to(dev)
        for j, cn in enumerate(CL):
            m = (k == j)
            if m.any(): Q[m] = quantize_gpu(W32[m], vals[cn])
        Qd = Q.to(DT)
        if p is not None:
            Qf = torch.empty_like(Qd); Qf[:, torch.tensor(p, device=dev)] = Qd; Qd = Qf
        params[name] = Qd
        del Wf, Wp, W32, Q
        if i % 40 == 0: print(f"  [pass2] {i}/{len(names)}  {time.time()-t0:.0f}s", flush=True)

    per = []
    with torch.no_grad():
        for w in range(nwin):
            seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
            per.append(float(fwd.nll(params, side, seq)))
    m = float(np.mean(per)); sem = float(np.std(per, ddof=1) / math.sqrt(len(per)))
    print(f"=== PER-ROW ALLOC target {a.target} classes {a.classes}: bpw {bpw:.3f}  nll {m:.4f} "
          f"(sem {sem:.4f})  Δfp {m - a.fp:+.4f}  [split {a.split}; plain argmin from folded fp; "
          f"side dyads from the container, NOT re-settled] ===", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"target": a.target, "classes": CL, "bpw": bpw, "nll": m,
                   "rows_per_class": {cn: frac[cn] for cn in CL}, "n_rows": nrow}, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

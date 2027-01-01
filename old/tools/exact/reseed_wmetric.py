#!/usr/bin/env python3
"""Multi-candidate per-tensor coding selected by the WEIGHT METRIC (David
2026-08-20: "are we overlooking multi seed, but weight metric?").

The reseed sweep generated K codings per tensor and accepted on the TRUE LOSS
over the eval slice: that inflated 4x by selection (-0.046 claimed, -0.0095
real) and degraded out of domain. This runs the same candidate set but selects
by the calibration objective — the activation-weighted reconstruction error
sum_r sum_i (w_ri - q_ri)^2 E[x_i^2] — which is the category that has
generalised (the head recode, fitted to exactly this, gained on BOTH slices).

No eval slice is consulted anywhere in the selection, so there is no selection
exposure to correct for: the artifact is scored once, at the end, on both
slices.

  python reseed_wmetric.py --container DIR --cache DIR --snapshot SNAP \
      --asq ASQ.npz --out DIR [--cands 4] [--swap-frac 0.1]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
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
    ap.add_argument("--snapshot", required=True); ap.add_argument("--asq", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rc", default="C4")
    ap.add_argument("--cands", type=int, default=4)
    ap.add_argument("--swap-frac", type=float, default=0.1)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    res_mult = float(hf.get("residual_multiplier", 1.0)); ls = float(hf.get("logits_scaling", 1.0))
    head_fold = 1.0 if abs(math.log2(ls) - round(math.log2(ls))) < 1e-9 else 1.0 / ls
    c = read_side(a.container)
    perms = {k[:-5]: v.astype(np.int64) for k, v in c.i32.items() if k.endswith(".perm")}
    params = load_cached(a.cache, dev)
    z = np.load(a.asq)
    asq = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
    idxm = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    handles = {}
    def fp_w(name):
        k = ("lm_head.weight" if name == "lm_head" else "model." + name + ".weight")
        if k not in idxm and name == "lm_head": k = "model.embed_tokens.weight"
        f = idxm[k]
        if f not in handles: handles[f] = safe_open(os.path.join(a.snapshot, f), framework="pt")
        return handles[f].get_tensor(k).to(torch.float64)

    vals = cb_torch(a.rc, dev)
    names = sorted(params.keys())
    picked = {}
    n_written = 0
    print(f"=== {len(names)} tensors x {a.cands} candidates, selected by the WEIGHT METRIC "
          f"(no eval slice consulted) ===", flush=True)
    for i, name in enumerate(names, 1):
        Wf = (fp_w(name) * fold_of(name, res_mult, head_fold)).to(dev)
        C = Wf.shape[1]
        p0 = perms.get(name)
        cands = [("stored-perm", p0), ("identity", None)]
        while len(cands) < a.cands:
            pp = (p0.copy() if p0 is not None else np.arange(C))
            nsw = max(2, int(a.swap_frac * C) // 2) * 2
            sel = rng.choice(C, size=nsw, replace=False)
            pp[sel] = pp[np.roll(sel, nsw // 2)]
            cands.append((f"perturb{len(cands)-1}", pp))
        w = asq.get(name)
        if w is None or w.numel() != C:
            w = torch.ones(C, dtype=DT, device=dev)
        # the artifact's CURRENT coding is candidate 0: keep it unless a
        # candidate strictly beats it on the metric
        cur = params[name]
        best_err = float((((Wf - cur) ** 2) * w[None, :]).sum())
        best_tag, best_Q = "artifact", None
        for tag, p in cands:
            pt = torch.tensor(p, device=dev) if p is not None else None
            Wp = Wf[:, pt] if p is not None else Wf
            wp = (w[pt] if p is not None else w).float()
            Q = quantize_gpu(Wp.float(), vals)
            e = float((((Wp.float() - Q) ** 2) * wp[None, :]).sum())
            if e < best_err:
                Qd = Q.to(DT)
                if p is not None:
                    Qf = torch.empty_like(Qd); Qf[:, pt] = Qd; Qd = Qf
                best_err, best_tag, best_Q = e, tag, Qd
            del Q
        if best_Q is not None:
            np.savez(os.path.join(a.out, name.replace("/", "__") + ".npz"),
                     w=best_Q.float().cpu().numpy(), tag=best_tag)
            n_written += 1
        picked[name] = best_tag
        del Wf
        if i % 40 == 0: print(f"  [{i}/{len(names)}] {n_written} replaced  {time.time()-t0:.0f}s", flush=True)
    from collections import Counter
    print(f"=== SELECTED BY WEIGHT METRIC: {n_written}/{len(names)} tensors replaced; "
          f"tags {dict(Counter(picked.values()))} ===", flush=True)
    json.dump(picked, open(os.path.join(a.out, "picked.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

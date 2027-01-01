#!/usr/bin/env python3
"""Weight-level PTQ, exact-gated (David 2026-08-19: reshuffle dimensions /
multiple candidate shuffle seeds). For each target tensor, generate K candidate
codings from the FOLDED fp weights — the stored permutation re-encoded, the
identity permutation, and perturbations of the stored permutation (a fraction
of columns swapped) — and ACCEPT a candidate only if the JOINT exact eval on
the full protocol improves. The joint gate is what makes this immune to the
composition wall that killed blind recoding (+0.070/+0.138); the record perm
search's MSE proxy measured NEUTRAL on MuP (base4id −0.008±0.007), so the
candidates are resolved on the true loss instead.

Declared: side dyads (incl. settled ones) held fixed during the probe — an
accepted weight change invalidates them to first order, so the pipeline order
is reseed -> re-settle. Accepted tensors are saved (values + perm + e/idx) for
the container write; the artifact is untouched by this probe.

  python tensor_reseed.py --container DIR --cache DIR --ids IDS.npz \
      --snapshot SNAP --out DIR [--targets down12] [--cands 4] [--windows 31]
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


def fold_of(name, res_mult):
    if name.endswith(("q_proj", "gate_proj")): return 1.0 / LN2
    if name.endswith("up_proj"): return LN2
    if name.endswith(("o_proj", "down_proj")): return res_mult
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True); ap.add_argument("--snapshot", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--targets", default="down12",
                    help="down12 = the 12 highest-sensitivity mlp cells from the map json; "
                         "or a comma list of tensor names")
    ap.add_argument("--map-json", default=None, help="rate-walk map json for ranking (targets=down12)")
    ap.add_argument("--cands", type=int, default=4)
    ap.add_argument("--swap-frac", type=float, default=0.1)
    ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--windows", type=int, default=31)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    res_mult = float(hf.get("residual_multiplier", 1.0))
    c = read_side(a.container)
    perms = {k[:-5]: v.astype(np.int64) for k, v in c.i32.items() if k.endswith(".perm")}
    params = load_cached(a.cache, dev)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    fwd = ProfileTorch(arch, device=dev)
    ids = np.load(a.ids)["eval"].astype(np.int64)
    nwin = min((len(ids) - 1) // a.ctx, a.windows)
    vals = cb_torch("C4", dev)
    idxm = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    handles = {}
    def fp_w(name):
        k = "model." + name + ".weight"; f = idxm[k]
        if f not in handles: handles[f] = safe_open(os.path.join(a.snapshot, f), framework="pt")
        return handles[f].get_tensor(k).to(torch.float64)

    def eval_nll():
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        return float(np.mean(per))

    if a.targets == "all":
        mj = json.load(open(a.map_json))
        cells = [p for p in mj if p["rc"] == "C2" and p["name"].startswith("layers.")]
        cells.sort(key=lambda p: -p["cost"])
        targets = [p["name"] for p in cells]
    elif a.targets == "down12":
        mj = json.load(open(a.map_json))
        mlp = [p for p in mj if p["rc"] == "C2" and ".mlp." in p["name"]]
        mlp.sort(key=lambda p: -p["cost"])
        targets = [p["name"] for p in mlp[:12]]
    else:
        targets = a.targets.split(",")
    print(f"[targets] {len(targets)}: {targets}", flush=True)

    base = eval_nll()
    print(f"[start] joint nll {base:.4f}  {time.time()-t0:.0f}s", flush=True)
    cur = base
    accepted = {}
    for name in targets:
        Wf = (fp_w(name) * fold_of(name, res_mult)).to(dev)
        C = Wf.shape[1]
        p0 = perms.get(name)
        cands = [("stored-perm", p0), ("identity", None)]
        while len(cands) < a.cands:
            pp = (p0.copy() if p0 is not None else np.arange(C))
            nsw = max(2, int(a.swap_frac * C) // 2) * 2
            sel = rng.choice(C, size=nsw, replace=False)
            pp[sel] = pp[np.roll(sel, nsw // 2)]                 # swap pairs
            cands.append((f"perturb{len(cands)-1}", pp))
        savedw = params[name]
        best_m, best_tag, best_state = cur, None, None
        for tag, p in cands:
            Wp = Wf[:, torch.tensor(p, device=dev)] if p is not None else Wf
            Qp, e_rows = quantize_gpu(Wp.float(), vals, return_e=True)
            Qp = Qp.to(DT)
            if p is not None:
                Q = torch.empty_like(Qp); Q[:, torch.tensor(p, device=dev)] = Qp
            else:
                Q = Qp
            params[name] = Q
            m = eval_nll()
            mark = ""
            if m < best_m - 1e-4:
                best_m, best_tag = m, tag
                best_state = (Q, p, e_rows.cpu().numpy())
                mark = "  <- best"
            print(f"  {name} [{tag:12s}]: joint {m:.4f} (Δ {m - cur:+.4f}){mark}  {time.time()-t0:.0f}s", flush=True)
            params[name] = savedw
        if best_state is not None:
            Q, p, e_ = best_state
            params[name] = Q; cur = best_m
            accepted[name] = best_tag
            np.savez(os.path.join(a.out, name.replace("/", "__") + ".npz"),
                     w=Q.float().cpu().numpy(), perm=(p if p is not None else np.arange(C)), e=e_, tag=best_tag)
            print(f"[ACCEPT] {name} <- {best_tag}: joint {cur:.4f}  (running Δ {cur - base:+.4f})", flush=True)
    print(f"=== RESEED END: {len(accepted)} of {len(targets)} accepted; joint {base:.4f} -> {cur:.4f} "
          f"(Δ {cur - base:+.4f}); {'RE-SETTLE OWED on accepted tensors' if accepted else 'no change'} ===", flush=True)
    json.dump(accepted, open(os.path.join(a.out, "accepted.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

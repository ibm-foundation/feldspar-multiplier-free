#!/usr/bin/env python3
"""EXACT per-group rate-sensitivity map of the exact-profile artifact (spec
v4.5). For each tensor group (q/k/v/o/gate/up/down/embed/head), re-encode that
group's SERVED (folded, C4-decoded) values at a lower rate class with the plain
GPU argmin (identity permutation, searched row exponent — the same objective
for every group, so the ranking is fair; declared: no Cholesky propagation, no
perm search, and the source is the C4-decoded values, not the original fp —
double quantization, second-order at C4→C2). Substitute one group at a time and
score the exact-profile float64 mirror on the full standard protocol. The delta
per cell is the marginal cost of dropping that group C4→C2 — the rate-
allocation quantity, measurable exactly because the served forward is
bit-reproducible (zero eval noise floor).

  python profile_sensitivity_map.py --container DIR --cache DIR --ids IDS.npz \
      [--rc C2] [--ctx 512] [--windows 31] [--fp 2.3071]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from fspec3.container import read_side
DT = torch.float64

GROUPS = ["embed_tokens", "lm_head", "self_attn.q_proj", "self_attn.k_proj",
          "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
          "mlp.up_proj", "mlp.down_proj"]


def cb_torch(rc_name, dev):
    from fspec3.fastenc_torch import _cb
    vals, _ = _cb(rc_name, 0, dev, torch.float32)
    return vals


def quantize_gpu(W, vals, e_search=range(-4, 2), return_e=False):
    """encode_tensor_torch's argmin, returning DEQUANTIZED values (float32,
    same device): per-row exact argmin over chunk codewords with searched row
    exponent; first-minimum tie rule (torch.min), identity permutation.
    return_e=True: also return the per-row exponents (int64)."""
    dev = W.device
    n2 = (vals * vals).sum(dim=1)
    R, C = W.shape
    n = C // 4
    ncodes = vals.shape[0]
    row_block = max(1, min(R, (1 << 28) // max(1, n * ncodes)))
    out = torch.empty_like(W)
    e_out = torch.empty(R, dtype=torch.int64, device=dev) if return_e else None
    for r0 in range(0, R, row_block):
        blk = W[r0:r0 + row_block]
        B = blk.shape[0]
        chunks = blk.reshape(B, n, 4)
        rms = blk.pow(2).mean(dim=1).sqrt().clamp_min(1e-30)
        e0 = torch.round(torch.log2(rms)).to(torch.int64)
        e0l = e0.tolist()
        cands = sorted({v + de for v in e0l for de in e_search})
        dots = torch.einsum("bnc,kc->bnk", chunks, vals)
        best_cost = torch.full((B,), float("inf"), device=dev)
        best_e = torch.zeros(B, dtype=torch.int64, device=dev)
        best_idx = torch.zeros((B, n), dtype=torch.int64, device=dev)
        for ec in cands:
            s = float(2.0 ** ec)
            cost = (s * s) * n2.view(1, 1, -1) - (2.0 * s) * dots
            mins, idx = cost.min(dim=2)
            row_cost = mins.sum(dim=1)
            valid = torch.tensor([ec in {v + de for de in e_search} for v in e0l], device=dev)
            row_cost = torch.where(valid, row_cost, torch.full_like(row_cost, float("inf")))
            better = row_cost < best_cost
            best_cost = torch.where(better, row_cost, best_cost)
            best_e = torch.where(better, torch.full_like(best_e, ec), best_e)
            best_idx[better] = idx[better]
        q = vals[best_idx].reshape(B, C) * (2.0 ** best_e.to(torch.float32))[:, None]
        out[r0:r0 + B] = q
        if return_e:
            e_out[r0:r0 + B] = best_e
    return (out, e_out) if return_e else out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--rc", default="C2")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=31)
    ap.add_argument("--fp", type=float, default=2.3071)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    c = read_side(a.container)
    assert os.path.exists(os.path.join(a.cache, "_done")), "decode cache required"
    params = {}
    for f in os.listdir(a.cache):
        if f.endswith(".npy"):
            params[f[:-4].replace("__", "/")] = torch.from_numpy(
                np.ascontiguousarray(np.load(os.path.join(a.cache, f)).astype(np.float64))).to(dev)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    print(f"[load] {len(params)} tensors {time.time()-t0:.0f}s", flush=True)
    fwd = ProfileTorch(arch, device=dev)
    ids = np.load(a.ids)["eval"].astype(np.int64)
    nwin = min((len(ids) - 1) // a.ctx, a.windows)

    def eval_nll():
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        per = np.array(per)
        return per.mean(), (per.std(ddof=1) / math.sqrt(len(per)) if len(per) > 1 else float("nan"))

    base, bsem = eval_nll()
    print(f"[baseline C4] nll {base:.4f} (sem {bsem:.4f})  Δfp {base - a.fp:+.4f}  {time.time()-t0:.0f}s", flush=True)
    vals = cb_torch(a.rc, dev)
    print(f"[{a.rc}] codebook {vals.shape[0]} codes; groups swap C4->{a.rc} one at a time; "
          f"plain argmin, identity perm, source = served C4 values (declared)", flush=True)
    print(f"=== SENSITIVITY MAP (exact-profile mirror, {nwin}x{a.ctx} windows; fp ref {a.fp}) ===", flush=True)
    results = []
    for g in GROUPS:
        names = [k for k in params if (g in ("embed_tokens", "lm_head") and k == g) or
                 (g not in ("embed_tokens", "lm_head") and k.endswith(g))]
        if not names:
            print(f"  {g:22s}: NO TENSORS", flush=True); continue
        saved = {}
        npar = 0
        for k in names:
            saved[k] = params[k]
            W32 = params[k].to(torch.float32)
            params[k] = quantize_gpu(W32, vals).to(DT)
            npar += params[k].numel()
            del W32
        m, sem = eval_nll()
        results.append((g, m - base, sem, npar, len(names)))
        print(f"  {g:22s}: nll {m:.4f}  Δ vs C4 {m - base:+.4f} (sem {sem:.4f})  "
              f"[{len(names)} tensors, {npar/1e6:.0f}M params]  {time.time()-t0:.0f}s", flush=True)
        for k, v in saved.items():
            params[k] = v
        del saved
        torch.cuda.empty_cache() if dev == "cuda" else None
    print("=== RANKED (least sensitive first — drop these to " + a.rc + " first) ===", flush=True)
    for g, d, sem, npar, nt in sorted(results, key=lambda r: r[1]):
        print(f"  {g:22s}  Δ {d:+.4f} ± {sem:.4f}   {npar/1e6:6.0f}M params   Δ/Gparam {d/ (npar/1e9):+8.4f}", flush=True)


if __name__ == "__main__":
    main()

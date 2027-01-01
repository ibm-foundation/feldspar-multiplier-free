#!/usr/bin/env python3
"""Recode the lm_head with the record recipe's machinery — the one tensor the
converter codes with the PLAIN argmin (no Hessian, no propagation; it owns
+0.027 of the +0.101 gap, fp-restore map 2026-08-19). Three treatments, each
scored EXACTLY by the served forward's mirror on the full protocol:

  plain   — current artifact head (baseline, from the container cache)
  actw    — argmin under diag(E[x^2]) of the head's true served input
            (final-norm output xf, computed through the C4 mirror on the
            calibration split), no propagation
  record  — actw metric + GPTQ block propagation (upper-Cholesky of H^-1,
            P2_PROP=chol form), 4-column codec chunks, natural order

Declared: per-row exponent fixed from the plain argmin (no e re-search under
propagation); identity chunk order (no perm search); head coded from the
FOLDED fp weights (x 1/logits_scaling), matching the export.

  python head_recode.py --container DIR --cache DIR --ids IDS.npz \
      --snapshot HF_SNAPSHOT [--rc C4] [--damp 0.01] [--windows 31] [--out DIR]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from profile_sensitivity_map import quantize_gpu, cb_torch
from fspec3.container import read_side
DT = torch.float64


def load_cached(cache, dev):
    params = {}
    for f in os.listdir(cache):
        if f.endswith(".npy"):
            params[f[:-4].replace("__", "/")] = torch.from_numpy(
                np.ascontiguousarray(np.load(os.path.join(cache, f)).astype(np.float64))).to(dev)
    return params


def head_input_hessian(fwd, params, side, ids_cal, ctx, dev):
    """H = E[xf xf^T] and E[xf^2] of the head's SERVED input: the final-norm
    output of the C4 mirror (sequential-calibration principle: the head is
    coded against the quantized trunk it will actually see)."""
    D = params["lm_head"].shape[1]
    H = torch.zeros(D, D, dtype=DT, device=dev)
    n = 0
    nw = len(ids_cal) // ctx
    with torch.no_grad():
        for w in range(nw):
            seq = torch.tensor(ids_cal[w * ctx:(w + 1) * ctx], device=dev)
            _, hidden = fwd(params, side, seq, return_hidden=True)
            xf = fwd.rmsnorm(hidden[-1], side["norm.weight"].to(DT))
            H += xf.T @ xf
            n += xf.shape[0]
            del hidden, xf
    return H / n, n


def gptq_recode(W, vals, e_rows, H, damp, propagate, progress=None, return_idx=False):
    """Block-GPTQ over 4-column codec chunks, natural order. W: (R, C) float64
    (folded fp head). vals: (ncodes, 4) fp32. e_rows: (R,) int64. Returns the
    dequantized head (R, C) float64 (with the per-chunk codeword indices
    (R, C/4) int32 when return_idx). Metric = diag(E[x^2]) (record default
    P2_BLOCK_METRIC=diag); propagation = upper-Cholesky of H^-1 (P2_PROP=chol)."""
    dev = W.device
    R, C = W.shape
    wgt = H.diagonal().clone().float()                    # E[x^2] per column
    Hd = H.double().clone()
    Hd[torch.arange(C), torch.arange(C)] += damp * Hd.diagonal().mean() + 1e-8
    L = torch.linalg.cholesky(Hd)
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True) if propagate else None
    Wk = W.clone()                                        # propagated working copy
    Q = torch.empty_like(W)
    idx_all = torch.empty((R, C // 4), dtype=torch.int32, device=dev) if return_idx else None
    s_rows = torch.pow(2.0, e_rows.to(torch.float32)).to(dev)      # (R,)
    ncodes = vals.shape[0]
    rb = max(1, (1 << 28) // ncodes)
    for c0 in range(0, C, 4):
        sl = slice(c0, c0 + 4)
        vM = vals * wgt[sl][None, :]                       # diag metric
        n2 = (vals * vM).sum(1)                            # (ncodes,)
        WB = Wk[:, sl].float()                             # (R, 4)
        idx = torch.empty(R, dtype=torch.int64, device=dev)
        for r0 in range(0, R, rb):
            z = WB[r0:r0 + rb] @ vM.T                      # (rb, ncodes)
            s = s_rows[r0:r0 + rb, None]
            cost = (s * s) * n2[None, :] - 2.0 * s * z
            idx[r0:r0 + rb] = cost.argmin(dim=1)
        QB = (vals[idx] * s_rows[:, None]).double()        # (R, 4)
        Q[:, sl] = QB
        if return_idx:
            idx_all[:, c0 // 4] = idx.to(torch.int32)
        if propagate and c0 + 4 < C:
            err = Wk[:, sl] - QB                           # (R, 4)
            Ub = U[sl, sl]
            rest = slice(c0 + 4, C)
            Wk[:, rest] -= (err @ torch.linalg.inv(Ub)) @ U[sl, rest]
        if progress and (c0 // 4) % 80 == 0:
            progress(c0 // 4, C // 4)
    return (Q, idx_all) if return_idx else Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--rc", default="C4")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=31)
    ap.add_argument("--fp", type=float, default=2.3071)
    ap.add_argument("--out", default=None, help="save accepted head values (npy) here")
    ap.add_argument("--record-only", action="store_true",
                    help="skip actw; save (e, idx) symbol streams for the container write")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    ls = float(hf.get("logits_scaling", 1.0))
    head_fold = 1.0 if abs(math.log2(ls) - round(math.log2(ls))) < 1e-9 else 1.0 / ls
    c = read_side(a.container)
    params = load_cached(a.cache, dev)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    fwd = ProfileTorch(arch, device=dev)
    data = np.load(a.ids)
    ids_ev = data["eval"].astype(np.int64)
    ids_cal = data["calib"].astype(np.int64)
    nwin = min((len(ids_ev) - 1) // a.ctx, a.windows)

    def eval_nll():
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids_ev[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        per = np.array(per)
        return per.mean(), per.std(ddof=1) / math.sqrt(len(per))

    base, bsem = eval_nll()
    print(f"[plain (artifact)] nll {base:.4f} (sem {bsem:.4f})  Δfp {base - a.fp:+.4f}  {time.time()-t0:.0f}s", flush=True)

    # the head's true served input statistics, through the C4 trunk
    H, ntok = head_input_hessian(fwd, params, side, ids_cal, a.ctx, dev)
    print(f"[calib] H over {ntok} served final-norm outputs  {time.time()-t0:.0f}s", flush=True)

    # folded fp head + per-row exponents from the plain argmin
    idx = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    k = "lm_head.weight" if "lm_head.weight" in idx else "model.embed_tokens.weight"
    with safe_open(os.path.join(a.snapshot, idx[k]), framework="pt") as f:
        Wfp = (f.get_tensor(k).to(torch.float64) * head_fold).to(dev)
    vals = cb_torch(a.rc, dev)
    # per-row exponents from the plain argmin (the encoder's own e-search),
    # held FIXED through the propagation (declared)
    _, best_e = quantize_gpu(Wfp.float(), vals, return_e=True)
    print(f"[e-rows] plain argmin exponents fixed  {time.time()-t0:.0f}s", flush=True)

    results = {}
    treatments = (("record", True),) if a.record_only else (("actw", False), ("record", True))
    for label, propagate in treatments:
        out = gptq_recode(Wfp, vals, best_e, H, a.damp, propagate, return_idx=(label == "record"),
                          progress=lambda i, n: print(f"  [{label}] block {i}/{n} {time.time()-t0:.0f}s", flush=True))
        Q, idx_all = out if label == "record" else (out, None)
        saved = params["lm_head"]
        params["lm_head"] = Q
        m, sem = eval_nll()
        results[label] = (m, sem)
        print(f"[{label:6s}] nll {m:.4f} (sem {sem:.4f})  Δfp {m - a.fp:+.4f}  vs plain {m - base:+.4f}  {time.time()-t0:.0f}s", flush=True)
        if a.out and label == "record":
            os.makedirs(a.out, exist_ok=True)
            np.save(os.path.join(a.out, "lm_head_record.npy"), Q.float().cpu().numpy())
            np.savez(os.path.join(a.out, "lm_head_record_rows.npz"),
                     e=best_e.cpu().numpy().astype(np.int64),
                     idx=idx_all.cpu().numpy(), rc=a.rc)
            print(f"[rows] saved e+idx for the container write  {time.time()-t0:.0f}s", flush=True)
        params["lm_head"] = saved
    best = min(results, key=lambda k_: results[k_][0])
    m, _ = results[best]
    verdict = "ACCEPT" if m < base - 1e-4 else "REJECT (no exact improvement)"
    print(f"=== VERDICT: plain {base:.4f} -> best '{best}' {m:.4f} ({m - base:+.4f}); fp-head bound 2.3814; {verdict} ===", flush=True)


if __name__ == "__main__":
    main()

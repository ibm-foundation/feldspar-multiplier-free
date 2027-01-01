#!/usr/bin/env python3
"""Decisive precision-vs-structure split for the exact-profile model — CPU
only, no transformers, no GPU. Runs the profile forward TWICE on the coded
container: once with the pinned limited-precision procedures (the served
model), once in 'ideal' mode (same structure — base-2 softmax, rope table,
exact-SiLU form, folds — but full-precision reciprocal/rsqrt/exp2). Compares
their nll to the conversion job's recorded fp number (the trained model).

  ideal ≈ trained, pinned worse  -> the pinned 48-bit procedures are too coarse
  ideal ≈ pinned ≈ bad           -> the structure (softmax base / rope / silu) diverges

  python profile_precision_test.py --container DIR --positions 32 [--cache DIR] [--ids NPZ]
"""
import argparse, json, os, sys, time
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
    ap.add_argument("--positions", type=int, default=32)
    ap.add_argument("--cache", default=None)
    ap.add_argument("--ids", default=None, help="npz with 'eval'; default = sequential tokens 0..T-1")
    a = ap.parse_args()
    dev = "cpu"; t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    c = read_side(a.container)
    params = {}
    if a.cache and os.path.exists(os.path.join(a.cache, "_done")):
        print(f"[decode] cache {a.cache}", flush=True)
        for f in os.listdir(a.cache):
            if f.endswith(".npy"):
                params[f[:-4].replace("__", "/")] = torch.from_numpy(np.ascontiguousarray(np.load(os.path.join(a.cache, f)).astype(np.float64)))
    else:
        if a.cache: os.makedirs(a.cache, exist_ok=True)
        for i, (name, rows, rc, menu) in enumerate(iter_coded(a.container), 1):
            W = decode_tensor_mixed(rows, rc, menu); del rows
            if f"{name}.perm" in c.i32:
                perm = c.i32[f"{name}.perm"].astype(np.int64); Wu = np.empty_like(W); Wu[:, perm] = W; W = Wu
            if a.cache: np.save(os.path.join(a.cache, name.replace("/", "__") + ".npy"), W.astype(np.float32))
            params[name] = torch.tensor(W, dtype=DT); del W
            if i % 40 == 0: print(f"[decode] {i} tensors {time.time()-t0:.0f}s", flush=True)
        if a.cache: open(os.path.join(a.cache, "_done"), "w").write("ok")
    print(f"[decode] done {time.time()-t0:.0f}s, {len(params)} tensors", flush=True)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    if a.ids:
        ids_all = torch.tensor(np.load(a.ids)["eval"][:a.positions].astype(np.int64))
    else:
        ids_all = torch.arange(a.positions)
    fwd = ProfileTorch(arch, device=dev)
    def run():
        with torch.no_grad(): lg = fwd(params, side, ids_all)
        lp = torch.log_softmax(lg.double(), -1)
        return float(-lp[torch.arange(a.positions-1), ids_all[1:]].mean()), lg
    fwd.ideal = False; nll_p, lg_p = run(); print(f"[pinned/stored-table]  nll {nll_p:.4f}  {time.time()-t0:.0f}s", flush=True)
    fwd.ideal = True;  nll_i, lg_i = run(); print(f"[ideal /stored-table]  nll {nll_i:.4f}  {time.time()-t0:.0f}s", flush=True)
    # --- corrected-table proof (spec v4.5 §12 path c) --------------------------
    # The stored rope_cs was written by the buggy export (numerator/4096 assumed
    # den==4096; reduced Fractions -> cos(0)=1 stored as 1/4096). Rebuild the
    # table the way the FIXED export does (float() of the reduced Fraction) and
    # feed it through the identical pinned-table application. If nll drops from
    # ~9.7 to ~3.4, the one-line export fix is proven end-to-end on the real 3B.
    from fspec3 import profile as P
    from fractions import Fraction as Fr
    DH = fwd.DH
    npos = side["rope_cs"].numel() // ((DH // 2) * 2)
    theta = float(arch.get("rope_theta", 10000.0)); th = Fr(str(theta))
    tab = P.rope_table(th.numerator, th.denominator, DH, npos, 12)
    fixed = np.zeros((npos * (DH // 2) * 2,), np.float32)
    for pp in range(npos):
        for i in range(DH // 2):
            c_, s_ = tab[pp][i]
            fixed[(pp * (DH // 2) + i) * 2] = np.float32(float(c_))
            fixed[(pp * (DH // 2) + i) * 2 + 1] = np.float32(float(s_))
    stored = side["rope_cs"]
    side["rope_cs"] = torch.tensor(fixed.astype(np.float64), dtype=DT)
    fwd.ideal = False; fwd.exact_rope = False
    nll_fx, _ = run()
    print(f"[pinned/FIXED-table (float() export)]  nll {nll_fx:.4f}  {time.time()-t0:.0f}s", flush=True)
    side["rope_cs"] = stored
    # cross-check: exact cos/sin at the same 12 bits (structure-independent) ----
    fwd.exact_rope = True; fwd.rope_fr = 12
    nll_ex, _ = run(); print(f"[exact cos/sin @ f_r=12 (cross-check)] nll {nll_ex:.4f}", flush=True)
    fwd.exact_rope = False; fwd.rope_fr = None
    # The invariant: the FIXED rope table reaches the ideal-rope (exact cos/sin)
    # target. Report the stored table's state separately — it is either already
    # correct (artifact patched) or still buggy (needs patch_rope_cs).
    fixed_ok = abs(nll_fx - nll_ex) < 1e-3
    stored_ok = abs(nll_p - nll_ex) < 1e-3
    stored_state = ("stored table ALREADY CORRECT (artifact patched)" if stored_ok
                    else f"stored table BUGGY ({nll_p:.4f}) — run tools/ptq/patch_rope_cs.py")
    print(f"=== VERDICT: FIXED-table {nll_fx:.4f} vs ideal-rope target {nll_ex:.4f} -> "
          f"fix {'CONFIRMED' if fixed_ok else 'NOT confirmed'}; {stored_state} ===", flush=True)

if __name__ == "__main__":
    main()

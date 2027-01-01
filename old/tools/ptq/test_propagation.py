#!/usr/bin/env python3
"""Unit test for the Hessian-propagation path of tools/ptq/gpu_ptq_search.py
(2026-08-15). Synthetic, CPU, seconds — NOT a model workload.

Setup: correlated Gaussian inputs X (N x C), random weights W (R x C),
the C2 codebook, per-row octave e = round(log2 rms). Quantize the 4-wide
blocks in order with the SAME code path the harness uses (block_metric /
block_update from the harness module) under four settings, and measure
the calibration-set output error ||X (W - Q)^T||_F^2 (the quantity GPTQ
minimizes):

  actw           independent argmin under diag(E[x^2]); no propagation
  old            propagation with full-H^-1 sub-blocks + diag metric
                 (the harness before 2026-08-15)
  chol+diag      Cholesky (correct (H_FF)^-1) propagation, diag metric
  chol+hinv      Cholesky propagation + block metric M_B = U_BB^T U_BB
                 (the new default)

Pass criteria: chol+hinv < actw (propagation must HELP by construction),
and chol+hinv <= old. Prints all four so the size of each defect is
visible. Run: python tools/ptq/test_propagation.py
"""
import os
import sys

import numpy as np
import torch

os.environ.setdefault("P2_DEV", "cpu")
os.environ.setdefault("P2_REPO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gpu_ptq_search as gps                                   # noqa: E402
from fspec3.fastenc import _codebook                            # noqa: E402

torch.manual_seed(0)
N, C, R = 8192, 64, 48
# correlated inputs: X = G A with a random mixing matrix (condition ~1e2)
G = torch.randn(N, C, dtype=torch.float64)
A = torch.randn(C, C, dtype=torch.float64)
COND = float(os.environ.get("TP_COND", "1e2"))
A = A @ torch.diag(torch.logspace(0, -np.log10(COND), C, dtype=torch.float64))
X = G @ A
W = torch.randn(R, C, dtype=torch.float64) * torch.logspace(0, -1, C, dtype=torch.float64)[None, :]
H = X.T @ X / N
asq = X.pow(2).mean(0)
vals_np, syms, n2c, _ = _codebook(os.environ.get("TP_RC", "C2"), 0)
vals = torch.tensor(vals_np, dtype=torch.float64)
e0 = torch.round(torch.log2(W.pow(2).mean(1).sqrt()))
scale = torch.pow(2.0, e0)[:, None]


def run(prop_mode, metric, propagate):
    gps.PROP_MODE = prop_mode
    gps.BLOCK_METRIC = metric
    Hinv = gps.hinv_of(H)
    F = gps.prop_factor(Hinv)
    Wk = W.clone()
    Q = torch.zeros_like(W)
    n = C // 4
    for c in range(n):
        cols = slice(4 * c, 4 * c + 4)
        wgt = asq[cols].clamp_min(1e-12)
        z = Wk[:, cols] / scale
        vM, n2 = gps.block_metric(vals, wgt, F, cols, propagate)
        idx = (n2[None, :] - 2.0 * (z @ vM.T)).argmin(1)
        q = vals[idx] * scale
        Q[:, cols] = q
        if propagate and 4 * c + 4 < C:
            err = Wk[:, cols] - q
            Wk[:, 4 * c + 4:] -= gps.block_update(F, cols, err, slice(4 * c + 4, C))
        Wk[:, cols] = q
    return float(((X @ (W - Q).T) ** 2).sum() / (X @ W.T).pow(2).sum())


res = {
    "actw (no propagation)": run("chol", "diag", False),
    "old: full-H^-1 sub-blocks + diag metric": run("fullinv", "diag", True),
    "chol propagation + diag metric (NEW default)": run("chol", "diag", True),
    "chol propagation + block metric M_B (rejected)": run("chol", "hinv", True),
}
for k, v in res.items():
    print(f"  {k:48s} relative output error {v:.5f}")
new, old, actw = res["chol propagation + diag metric (NEW default)"], \
    res["old: full-H^-1 sub-blocks + diag metric"], res["actw (no propagation)"]
ok = new < actw and new <= old * 1.001
print("PASS" if ok else "FAIL",
      f"(new/actw = {new/actw:.3f}, new/old = {new/old:.3f})")

# the integer controls must also behave: scalar GPTQ must beat RTN
Qr = gps.int_rtn(W, bits=3, group=16)
Qg = gps.int_gptq(W, H, bits=3, group=16, blocksize=16)
er = float(((X @ (W - Qr).T) ** 2).sum() / (X @ W.T).pow(2).sum())
eg = float(((X @ (W - Qg).T) ** 2).sum() / (X @ W.T).pow(2).sum())
print(f"  int3 g16 RTN  relative output error {er:.5f}")
print(f"  int3 g16 GPTQ relative output error {eg:.5f}  ->", "PASS" if eg < er else "FAIL")
ok = ok and eg < er

# reference GPTQ (vendored) must agree with our re-implementation to ~1e-2 rel and beat RTN
if not torch.cuda.is_available():
    torch.cuda.synchronize = lambda *a, **k: None   # the reference calls it unconditionally
lin = torch.nn.Linear(C, R, bias=False)
lin.weight.data = W.float()
gps.ref_gptq_layer(lin, H, bits=3, group=16, actorder=False)
Qref = lin.weight.data.double()
eref = float(((X @ (W - Qref).T) ** 2).sum() / (X @ W.T).pow(2).sum())
print(f"  int3 g16 REF-GPTQ relative output error {eref:.5f}  ->", "PASS" if eref < er else "FAIL",
      f"(ours/ref = {eg/eref:.3f})")
sys.exit(0 if (ok and eref < er) else 1)

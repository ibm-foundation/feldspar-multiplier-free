#!/usr/bin/env python3
"""Format-level self-test for the arm-a4 §12 softmax. No model, no
tokenizer, no corpus — tiny synthetic tensors on CPU, safe to run on the
laptop (see the no-model-workloads rule).

Checks the properties §12 actually asserts:
  * the 1/ln2 export fold makes base-2 softmax distribution-identical
    to the checkpoint's base-e softmax;
  * windowed truncation error stays under the spec's N*2^-S bound;
  * the exact-integer numerator/denominator and the declared
    round-to-nearest-even reciprocal are bit-reproducible;
  * table lookup is exact (no interpolation) and dropped contributions
    really are dropped.

Run: P8_DEV=cpu python3 test_softmax_b2.py
"""
import math
import os
import sys

os.environ.setdefault("P8_DEV", "cpu")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np   # noqa: E402
import torch         # noqa: E402

import attn_incodec as A   # noqa: E402

FAIL = []


def check(name, cond, detail=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name}"
          f"{'  ' + detail if detail else ''}")
    if not cond:
        FAIL.append(name)


def ref_softmax2(s, valid):
    """Reference base-2 softmax in float64, no windowing."""
    s = np.where(valid, s, -np.inf)
    m = s.max(-1, keepdims=True)
    e = np.where(valid, np.exp2(s - m), 0.0)
    return e / e.sum(-1, keepdims=True)


def main():
    torch.manual_seed(0)
    print(f"config: S={A.S_SPAN} f_s={A.F_S} f_t={A.F_T} K_P={A.K_P} "
          f"recip={A.RECIP} dev={A.DEV}")

    # --- table ---
    T = A.exp_table()
    print("\n[table]")
    check("2^f_s entries", T.numel() == (1 << A.F_S), f"{T.numel()}")
    check("T[0] == 2^f_t", int(T[0]) == (1 << A.F_T), f"{int(T[0])}")
    check("monotone decreasing",
          bool((T[1:] <= T[:-1]).all()))
    check("T[-1] >= 2^(f_t-1)", int(T[-1]) >= (1 << (A.F_T - 1)),
          f"{int(T[-1])}")

    # --- rne_div against exact round-half-even ---
    print("\n[reciprocal: intdiv_rne]")
    num = torch.randint(0, 1 << 30, (4096,), dtype=torch.int64)
    den = torch.randint(1, 1 << 15, (4096,), dtype=torch.int64)
    got = A.rne_div(num, den)
    from fractions import Fraction
    want = torch.tensor(
        [round(Fraction(int(a), int(b))) for a, b in zip(num, den)],
        dtype=torch.int64)
    check("matches exact round-half-even on 4096 random pairs",
          bool((got == want).all()),
          f"{int((got != want).sum())} mismatches")
    # explicit ties (n/d = k + 1/2)
    tden = torch.tensor([2, 2, 4, 4, 6, 6], dtype=torch.int64)
    tnum = torch.tensor([1, 3, 2, 6, 3, 9], dtype=torch.int64)
    tgot = A.rne_div(tnum, tden)
    twant = torch.tensor([0, 2, 0, 2, 0, 2], dtype=torch.int64)
    check("ties round to even", bool((tgot == twant).all()),
          f"got {tgot.tolist()}")

    # --- base fold: base-e checkpoint served by base-2 softmax ---
    print("\n[base-2 export fold]")
    s = np.random.RandomState(1).randn(3, 64).astype(np.float64) * 4
    pe = np.exp(s - s.max(-1, keepdims=True))
    pe /= pe.sum(-1, keepdims=True)
    p2 = ref_softmax2(s * A.LN2_INV, np.ones_like(s, bool))
    check("softmax_e(s) == softmax_2(s/ln2)",
          float(np.abs(pe - p2).max()) < 1e-12,
          f"max|d| = {np.abs(pe - p2).max():.3e}")

    # --- windowed integer softmax vs reference ---
    print("\n[windowed integer evaluation]")
    B, N = 5, 128
    sc = torch.randn(B, N, dtype=torch.float32) * 3.0
    valid = torch.ones(B, N, dtype=torch.bool)
    valid[:, -7:] = False                    # exercise masking
    p_fx = A.softmax_b2_windowed(sc, valid)
    p = p_fx.double() / (1 << A.K_P)

    check("masked positions are exactly zero",
          bool((p_fx[~valid] == 0).all()))
    check("probabilities sum to 1 within reciprocal rounding",
          float((p.sum(-1) - 1.0).abs().max()) < 1e-6,
          f"max|sum-1| = {float((p.sum(-1)-1.0).abs().max()):.3e}")

    ref = ref_softmax2(sc.double().numpy(), valid.numpy())
    err = float(np.abs(p.numpy() - ref).sum(-1).max())
    bound = N * 2.0 ** -A.S_SPAN
    check("total mass error under the spec N*2^-S bound",
          err < bound, f"err {err:.3e} < bound {bound:.3e}")

    # --- windowing really drops ---
    print("\n[windowing]")
    old = A.S_SPAN
    A.S_SPAN = 2
    sharp = torch.zeros(1, 16)
    sharp[0, 0] = 10.0                       # others are 10 below max
    pf = A.softmax_b2_windowed(sharp, torch.ones(1, 16, dtype=torch.bool))
    check("contributions below s_max - S are dropped",
          int((pf[0, 1:] != 0).sum()) == 0,
          f"{int((pf[0,1:] != 0).sum())} survivors")
    A.S_SPAN = old

    # --- determinism ---
    print("\n[reproducibility]")
    a = A.softmax_b2_windowed(sc, valid)
    b = A.softmax_b2_windowed(sc, valid)
    check("bit-identical across repeated evaluation",
          bool((a == b).all()))

    # --- grid: scores are snapped once, never re-rounded coarser ---
    print("\n[score grid]")
    g = torch.tensor([[0.0, 2.0 ** -A.F_S, 2.0 ** -(A.F_S + 3)]])
    pg = A.softmax_b2_windowed(g, torch.ones(1, 3, dtype=torch.bool))
    check("one f_s-grid step is resolved (not collapsed)",
          int(pg[0, 0]) != int(pg[0, 1]),
          f"{int(pg[0,0])} vs {int(pg[0,1])}")

    print(f"\n{'ALL PASS' if not FAIL else 'FAILURES: ' + ', '.join(FAIL)}")
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())

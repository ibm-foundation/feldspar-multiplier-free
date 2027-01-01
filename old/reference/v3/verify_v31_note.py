#!/usr/bin/env python3
"""Independent verification of the v3.1 change-note measurements
(feldspar-spec-v3_1-change-note-2026-08-09, received via David as a
transfer artifact from another session).

Cross-session protocol: we do not act on the other session's numbers;
this script re-derives them with THIS line's arithmetic conventions
(fspec3 doubled-int digit extraction, vectorized) and a DIFFERENT seed,
so agreement is two decorrelated implementations, not a re-run.

Claims checked (uniform-input MC, nearest-codeword storage, N=200k):
  1. truncation-served penalty vs matched-volume Voronoi: ~2.7-3.5 dB
  2. bias share of served MSE: ~12-39%, largest at j=1
  3. bias closed form c_j = sum_{k<j} beta^k dbar, dbar=(1/2,1/4,1/4,0)
  4. penalty after bias removal: ~1.3-2.3 dB

Runtime: ~30 s single core. Prints a table in the note's format.
"""
import math

import numpy as np

BETA_F = np.array([-1.0, -1.0, 0.0, 0.0])
BETAINV_F = np.array([-0.5, 0.5, 0.0, 0.0])       # beta^-1 = bbar/2
BBAR_D = (-2, 2, 0, 0)
DIG_D = np.array([[0, 0, 0, 0], [2, 0, 0, 0],
                  [1, 1, 1, 1], [1, 1, 1, -1]], dtype=np.int64)
DBAR = DIG_D.astype(float).mean(axis=0) / 2.0      # digit mean, true coords


def qmul(a, b):
    """Quaternion product, broadcasting; last axis = coords."""
    a0, a1, a2, a3 = (a[..., i] for i in range(4))
    b0, b1, b2, b3 = (b[..., i] for i in range(4))
    return np.stack([a0*b0 - a1*b1 - a2*b2 - a3*b3,
                     a0*b1 + a1*b0 + a2*b3 - a3*b2,
                     a0*b2 - a1*b3 + a2*b0 + a3*b1,
                     a0*b3 + a1*b2 - a2*b1 + a3*b0], axis=-1)


def nearest_h_doubled(x):
    """Nearest Hurwitz point, doubled int64 coords (two-grid compare)."""
    r1 = np.round(x)
    r2 = np.round(x - 0.5) + 0.5
    d1 = ((x - r1) ** 2).sum(-1)
    d2 = ((x - r2) ** 2).sum(-1)
    pick = (d1 <= d2)[..., None]
    return (2 * np.where(pick, r1, r2)).astype(np.int64)


def peel_digit(q_d):
    """One greedy digit off each doubled-int row: (codes, quotients).
    Vectorized port of fspec3.numeral.extract_digit; asserts existence
    and uniqueness (G1) across the batch."""
    n = len(q_d)
    codes = np.full(n, -1, dtype=np.int64)
    quot = np.zeros_like(q_d)
    bbar = np.array(BBAR_D, dtype=np.int64)
    for c in range(4):
        m = qmul(bbar, q_d - DIG_D[c])
        div4 = (m % 4 == 0).all(-1)
        h = m >> 2
        par = (h & 1)
        hur = (par == par[:, :1]).all(-1)
        hit = div4 & hur
        assert not (hit & (codes >= 0)).any(), "digit not unique"
        codes = np.where(hit, c, codes)
        quot = np.where(hit[:, None], h, quot)
    assert (codes >= 0).all(), "no digit found"
    return codes, quot


def main(n=200_000, seed=31_2026):
    rng = np.random.default_rng(seed)               # NOT the note's seed
    X = rng.uniform(-40, 40, (n, 4))
    Q = nearest_h_doubled(X)

    print("dbar =", DBAR, "(note claims [0.5 0.25 0.25 0.])")
    q = Q.copy()
    suf = np.zeros((n, 4))                          # true coords, exact
    pw = np.array([1.0, 0.0, 0.0, 0.0])
    c_j = np.zeros(4)
    hdr = ("j  mse_trunc  mse_voronoi  penalty_dB  bias_share  "
           "after_bias_dB  c_j_closed_form")
    print(hdr)
    for j in (1, 2, 3, 4):
        codes, q = peel_digit(q)
        suf = suf + qmul(pw, DIG_D[codes].astype(float) / 2.0)
        c_j = c_j + qmul(pw, DBAR)
        pw = qmul(BETA_F, pw)

        served = Q / 2.0 - suf                      # truncated value
        et = X - served
        mse_t = float((et ** 2).sum(-1).mean())
        emp_bias = et.mean(0)
        bias_share = float((emp_bias ** 2).sum()) / mse_t
        mse_c = float(((et - c_j) ** 2).sum(-1).mean())

        z = X.copy()
        for _ in range(j):
            z = qmul(BETAINV_F, z)
        r = nearest_h_doubled(z) / 2.0
        for _ in range(j):
            r = qmul(BETA_F, r)
        mse_v = float(((X - r) ** 2).sum(-1).mean())

        closed_ok = np.allclose(emp_bias, c_j, atol=0.02)
        print(f"{j}  {mse_t:9.4f}  {mse_v:11.4f}  "
              f"{10*math.log10(mse_t/mse_v):10.2f}  {bias_share:10.1%}  "
              f"{10*math.log10(mse_c/mse_v):13.2f}  "
              f"{np.round(c_j, 4)} empirical-match={closed_ok}")
        assert closed_ok, "closed-form bias does not match empirical mean"


if __name__ == "__main__":
    main()

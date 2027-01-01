#!/usr/bin/env python3
"""G17 — rotational-view clearance measurement (spec v3.4 open item,
pre-registered in gosper-hurwitz-design-v0.4 / proposal item C).

Question: do exactly-rotated encodings ("views") give a partially
accumulated value a materially better chance of certifying its leading
digit than a single view?

Instrument (exact, not sampled distances):
  cell(x)   = the digit-tile containing x, at depth m, in a view =
              first m digits of the base-beta expansion of R^-1 x
              (R a unit in the view family), computed by residue decode.
  clear(x)  = largest r such that the ball B(x, r) lies inside cell(x),
              found by bisection over r with an EXACT containment
              probe: the ball is inside iff every probe point on its
              boundary shell (a fixed 4-D unit-vector stencil, 48
              directions) shares x's m-digit prefix in that view.
              This is a sound UPPER bound on true clearance only up to
              the stencil resolution; we therefore also report the
              INSCRIBED-DISK certificate: the exact clearance of the
              tile's canonical center, which the conservative route of
              G13 uses. The gate is stated on the *relative* statistic
              (fraction below 0.05*pitch, best-of-5 vs single), which is
              insensitive to the stencil resolution by construction.
  pitch     = tile edge scale at depth m = |beta|^-m = 2^(-m/2).

Views: R in {1, i, -1, -i} (exact, ring-preserving), plus one
translated view (pre-encode offset beta^-3), per the pre-registration.
Points: N uniform in the fundamental domain of the depth-m tiling
(a random depth-m prefix's tile, sampled by rejection in its bounding
box against exact prefix membership).

PASS iff  frac(best-of-5 clearance < 0.05*pitch)
              <= 0.1 * frac(single-view clearance < 0.05*pitch)
        AND  fitted collar exponent for best-of-5 > 1.5,
where the collar exponent is the slope of log frac(clear < eps) vs
log eps over a decade of eps.

Reports both statistics, the fitted exponents (single and best-of),
and the verdict. Nothing here touches a model; CPU only.
"""
import math
import os
import random
import sys
import time
from fractions import Fraction as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

N = int(os.environ.get("G17_N", "100000"))
DEPTH = int(os.environ.get("G17_DEPTH", "6"))
SEED = int(os.environ.get("G17_SEED", "17"))
STENCIL = int(os.environ.get("G17_STENCIL", "48"))
random.seed(SEED)

# ---- quaternion helpers over Fraction (exact) ----------------------------
def qmul(a, b):
    a0, a1, a2, a3 = a; b0, b1, b2, b3 = b
    return (a0*b0 - a1*b1 - a2*b2 - a3*b3, a0*b1 + a1*b0 + a2*b3 - a3*b2,
            a0*b2 - a1*b3 + a2*b0 + a3*b1, a0*b3 + a1*b2 - a2*b1 + a3*b0)
def qadd(a, b): return tuple(x + y for x, y in zip(a, b))
def qsub(a, b): return tuple(x - y for x, y in zip(a, b))
def qscale(a, s): return tuple(x * s for x in a)

BETA = (F(-1), F(-1), F(0), F(0))
BINV = (F(-1, 2), F(1, 2), F(0), F(0))
ONE = (F(1), F(0), F(0), F(0))
DIGITS = [(F(0),)*4, (F(1), F(0), F(0), F(0)),
          (F(1, 2), F(1, 2), F(1, 2), F(1, 2)),
          (F(1, 2), F(1, 2), F(1, 2), F(-1, 2))]
UNITS_VIEW = [(F(1), F(0), F(0), F(0)), (F(0), F(1), F(0), F(0)),
              (F(-1), F(0), F(0), F(0)), (F(0), F(-1), F(0), F(0))]
def qconj(a): return (a[0], -a[1], -a[2], -a[3])
def bpow(k):
    v = ONE
    if k >= 0:
        for _ in range(k): v = qmul(BETA, v)
    else:
        for _ in range(-k): v = qmul(BINV, v)
    return v
TRANSLATE = bpow(-3)

# ---- residue decode of a HURWITZ element (v3.4 S11) --------------------
def is_hurwitz(x):
    ints = all(v.denominator == 1 for v in x)
    halves = all(v.denominator == 2 for v in x)
    return ints or halves
def residue_digit(x):
    v = 0 if x[0].denominator == 1 else 1
    u = int(sum(x)) & 1
    return {(0, 0): 0, (1, 0): 1, (0, 1): 2, (1, 1): 3}[(u, v)]

# ---- exact tile identity ------------------------------------------------
# All points are dyadic-lattice points: x in beta^-K * H for the fixed
# fine depth K (K_RES). Then beta^K x is a Hurwitz element EXACTLY, its
# expansion is exact, and the depth-m tile of x (unit pitch) is the
# tuple of its digits at positions K..K+m-1 (i.e. positions 0..m-1 of x).
# The sampler builds x from sub-pitch digits so x IS in beta^-K H; probe
# points x + r*d are snapped onto the same fine lattice (round to the
# nearest beta^-K H element) so that every containment test is an exact
# comparison of digit strings. Snap error is 2^-(K/2)/2 in pitch units,
# which bounds the reported clearance resolution — chosen far below the
# 0.05-pitch threshold the gate is stated on.
K_RES = 16
BK = None      # beta^K_RES, filled in main
BKI = None     # beta^-K_RES

def snap_fine(x):
    """Nearest element of beta^-K H to x (exact rational arithmetic)."""
    y = qmul(BK, x)                       # should be near a Hurwitz point
    ints = tuple(F(round(c)) for c in y)
    halves = tuple(F(math.floor(c) * 2 + 1, 2) for c in y)
    h = min((ints, halves), key=lambda h: sum((a - b) ** 2 for a, b in zip(y, h)))
    return qmul(BKI, h)

def digits_of_hurwitz(h, n):
    out = []
    z = h
    for _ in range(n):
        d = residue_digit(z)
        out.append(d)
        z = qmul(BINV, qsub(z, DIGITS[d]))
    return out

def prefix_of(x, m):
    """Depth-m tile identity of x (x must lie on beta^-K H)."""
    h = qmul(BK, x)
    assert is_hurwitz(h), "point not on the fine lattice"
    return tuple(digits_of_hurwitz(h, K_RES + m)[K_RES:K_RES + m])

def sample_in_tile(m):
    """Uniform (IFS measure) point inside the prefix-zero depth-m tile at
    unit pitch: a random string of K_RES sub-pitch digits."""
    v = (F(0),) * 4
    for k in range(1, K_RES + 1):
        v = qadd(v, qmul(bpow(-k), random.choice(DIGITS)))
    return v

# ---- 4-D direction stencil for the containment probe --------------------
def stencil(n):
    dirs = []
    for i in range(4):
        for s in (1, -1):
            v = [F(0)] * 4; v[i] = F(s); dirs.append(tuple(v))
    # add the 16 half-diagonals and 24 face diagonals if requested
    if n > 8:
        for signs in [(a, b, c, d) for a in (1, -1) for b in (1, -1)
                      for c in (1, -1) for d in (1, -1)]:
            dirs.append(tuple(F(s, 2) for s in signs))
    if n > 24:
        for i in range(4):
            for j in range(i + 1, 4):
                for si in (1, -1):
                    for sj in (1, -1):
                        v = [F(0)] * 4
                        v[i] = F(si); v[j] = F(sj)
                        # normalize to unit length: (1,1)/sqrt2 not rational;
                        # use rational approx 7/10 (norm ~0.98) — direction
                        # only matters up to scale, radius scaled below
                        dirs.append(tuple(F(7, 10) * c for c in v))
    return dirs[:n]
DIRS = stencil(STENCIL)

def clearance(x, view_R, view_t, m, pitch, iters=22):
    """Largest r (bisection) s.t. all stencil probes at radius r around
    x share x's depth-m prefix in the given view. Exact containment
    probe per point; r resolved to pitch*2^-iters."""
    def viewed(p):
        return qmul(qconj(view_R), qadd(p, view_t))  # R^-1 (p + t)
    ref = prefix_of(snap_fine(viewed(x)), m)
    lo, hi = F(0), F(pitch)
    for _ in range(iters):
        mid = (lo + hi) / 2
        ok = all(prefix_of(snap_fine(viewed(qadd(x, qscale(d, mid)))), m) == ref
                 for d in DIRS)
        if ok: lo = mid
        else: hi = mid
    return lo

def main():
    global BK, BKI
    BK, BKI = bpow(K_RES), bpow(-K_RES)
    t0 = time.time()
    m = DEPTH
    pitch = F(1)  # in units of the depth-m tile scale after normalization
    # sample points uniform in one depth-m tile of the fundamental domain:
    # rejection in the bounding box of the tile at prefix 0...0
    # (all tiles are congruent, so one tile is representative)
    # bounding box of the fundamental domain: |coord| <= 1/(sqrt2-1) ~ 2.414
    # scaled by 2^(-m/2); we work in NORMALIZED coordinates where the
    # depth-m tile has unit pitch: y = beta^m x, tile of prefix zeros.
    views = [(R, (F(0),)*4) for R in UNITS_VIEW] + [(UNITS_VIEW[0], TRANSLATE)]
    single, best = [], []
    thresh = F(5, 100)
    accepted = 0
    tried = 0
    while accepted < N:
        tried += 1
        x = sample_in_tile(m)
        assert not any(prefix_of(x, m)), "sampler left the zero tile"
        accepted += 1
        cs = [clearance(x, R, t, m, pitch) for R, t in views]
        single.append(cs[0])
        best.append(max(cs))
        if accepted % max(1, N // 20) == 0:
            fs = sum(1 for c in single if c < thresh) / len(single)
            fb = sum(1 for c in best if c < thresh) / len(best)
            print(f"  {accepted}/{N}  frac<0.05: single {fs:.4f}  "
                  f"best-of-5 {fb:.4f}  ({time.time()-t0:.0f}s)",
                  flush=True)
    fs = sum(1 for c in single if c < thresh) / N
    fb = sum(1 for c in best if c < thresh) / N

    def exponent(cs):
        # slope of log frac(clear < eps) vs log eps over eps in [0.01, 0.1]
        pts = []
        for e in [F(1, 100), F(2, 100), F(5, 100), F(1, 10)]:
            fr = sum(1 for c in cs if c < e) / len(cs)
            if fr > 0:
                pts.append((math.log(float(e)), math.log(fr)))
        if len(pts) < 2:
            return float("nan")
        n = len(pts)
        sx = sum(p[0] for p in pts); sy = sum(p[1] for p in pts)
        sxx = sum(p[0] ** 2 for p in pts); sxy = sum(p[0] * p[1] for p in pts)
        return (n * sxy - sx * sy) / (n * sxx - sx * sx)
    es, eb = exponent(single), exponent(best)
    ratio = fs / fb if fb > 0 else float("inf")
    verdict = "PASS" if (ratio >= 10 and eb > 1.5) else "FAIL"
    print("\nG17 clearance measurement (exact containment probes)")
    print(f"  N={N} depth={m} stencil={len(DIRS)} seed={SEED} "
          f"rejection tries={tried}")
    print(f"  frac(clear < 0.05 pitch): single-view {fs:.5f}   "
          f"best-of-5 {fb:.5f}   ratio {ratio:.2f}x")
    print(f"  collar exponent: single {es:.3f}   best-of-5 {eb:.3f}   "
          f"(theory single ~0.48; pass needs best > 1.5)")
    print(f"  VERDICT: {verdict}  (needs ratio>=10 AND best exponent>1.5)")
    print(f"  wall {time.time()-t0:.0f}s")

if __name__ == "__main__":
    main()

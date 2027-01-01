"""Adjacency stencil of the base-beta Hurwitz tiling (codec spec v3.4
census, `reference/gosper/stencil_census.py`: exactly 86 offsets), and the
codebook neighbour tables it induces — the drift engine's MOVE ALPHABET
(flow/DRIFT-ENGINE-SPEC.md §3, v3 design).

A class-Ck codeword is V = beta^t (beta^T u + sum_k beta^k d_k) times 2^o;
its cell at the finest digit (d_0, weight beta^0) is one tile of the
numeral system at unit scale, placed by its integer part. Two cells are
face-adjacent iff their integer parts differ by a stencil offset n (a
Hurwitz quaternion, Nrd(n) <= 5). So the neighbours of codeword k are the
codewords whose value differs from v_k by 2^o * beta^t * n for some n in
the stencil — an exact set lookup, no metric. Table per class:
nbr[k, 0:86] = neighbour indices (or -1). Neighbours across octave/twist
frames appear whenever the value coincidence is exact (it is a value hash).
"""
import os
from fractions import Fraction as F
from itertools import product

import numpy as np

_CACHE = {}


def _qmul(a, b):
    a0, a1, a2, a3 = a; b0, b1, b2, b3 = b
    return (a0*b0-a1*b1-a2*b2-a3*b3, a0*b1+a1*b0+a2*b3-a3*b2,
            a0*b2-a1*b3+a2*b0+a3*b1, a0*b3+a1*b2-a2*b1+a3*b0)


def stencil_offsets():
    """The 86 contact offsets n (as float 4-vectors, true coordinates) of
    the 4D Hurwitz base-beta tiling — the census of stencil_census.py."""
    if "N" in _CACHE:
        return _CACHE["N"]
    BETA = (F(-1), F(-1), F(0), F(0))
    D = [(F(0),)*4, (F(1), F(0), F(0), F(0)),
         (F(1, 2), F(1, 2), F(1, 2), F(1, 2)), (F(1, 2), F(1, 2), F(1, 2), F(-1, 2))]
    DELTA = {tuple(x - y for x, y in zip(a, b)) for a in D for b in D}
    pts = []
    for v in product(range(-3, 4), repeat=4):
        q = tuple(F(x) for x in v)
        if q != (F(0),)*4 and sum(x*x for x in q) <= 5:
            pts.append(q)
    Rh = [F(k, 2) for k in range(-5, 6, 2)]
    for v in product(Rh, repeat=4):
        if sum(x*x for x in v) <= 5:
            pts.append(v)
    S = set(pts)
    while True:
        S2 = set()
        for n in S:
            bn = _qmul(BETA, n)
            for d in DELTA:
                m = tuple(x - y for x, y in zip(bn, d))
                if all(x == 0 for x in m) or m in S:
                    S2.add(n); break
        if S2 == S:
            break
        S = S2
    N = np.array(sorted([tuple(float(x) for x in n) for n in S]), dtype=np.float64)
    assert len(N) == 86, f"stencil census gave {len(N)} offsets, expected 86 (spec v3.4)"
    _CACHE["N"] = N
    return N


def _beta_pow(t):
    """beta^t as a 4x4 left-multiplication matrix on true coordinates."""
    b = np.array([-1.0, -1.0, 0.0, 0.0])
    M = np.eye(4)
    def L(q):
        a, b_, c, d = q
        return np.array([[a, -b_, -c, -d], [b_, a, -d, c], [c, d, a, -b_], [d, -c, b_, a]])
    for _ in range(t):
        M = L(b) @ M
    return M


def neighbour_table(rc_name, menu_id=0, max_nbr=86):
    """(nbr int64 [K, max_nbr] with -1 padding, counts [K]) for a class's
    codebook as enumerated by fspec3 (same index order as _codebook)."""
    key = (rc_name, menu_id)
    if key in _CACHE:
        return _CACHE[key]
    from fspec3.fastenc import _codebook
    from fspec3.rateclass import CLASSES
    vals, syms, _, _ = _codebook(rc_name, menu_id)
    if CLASSES[rc_name].ternary:
        # Ternary tensor-class profile: the Hurwitz tiling stencil is the
        # WRONG alphabet here (a plane-2 edit moves ONE coordinate by 1/2,
        # which is not a Hurwitz offset). The proposal's move menu is
        # "per-plane trit edits": one weight of the chunk changes one trit
        # by +-1 (staying NAF), i.e. the value moves by +-2^(1-k) on one
        # coordinate. Exact set lookup on the same value hash.
        keyof = lambda v: tuple(int(round(x)) for x in v * 32.0)
        index = {keyof(v): i for i, v in enumerate(vals)}
        d = CLASSES[rc_name].depth
        K = len(vals)
        max_t = 8 * d
        nbr = -np.ones((K, max_t), dtype=np.int64)
        counts = np.zeros(K, dtype=np.int64)
        for i, v in enumerate(vals):
            c = 0
            for coord in range(4):
                for k in range(1, d + 1):
                    for sgn in (+1.0, -1.0):
                        off = np.zeros(4)
                        off[coord] = sgn * 2.0 ** (1 - k)
                        j = index.get(keyof(v + off))
                        if j is not None and j != i:
                            nbr[i, c] = j
                            c += 1
            counts[i] = c
        _CACHE[key] = (nbr, counts)
        return nbr, counts
    N = stencil_offsets()
    # exact value hash: values are (doubled integers)/2 * 2^o, o <= 3 -> *32 integer
    keyof = lambda v: tuple(int(round(x)) for x in v * 32.0)
    index = {keyof(v): i for i, v in enumerate(vals)}
    K = len(vals)
    nbr = -np.ones((K, max_nbr), dtype=np.int64)
    counts = np.zeros(K, dtype=np.int64)
    Bt = {0: _beta_pow(0), 1: _beta_pow(1)}
    for i, (o, cw) in enumerate(syms):
        if cw is None:                      # ZERO: neighbours = the smallest cells around the origin
            offs = N * 1.0
        else:
            offs = (Bt[cw.t] @ N.T).T * (2.0 ** o)
        c = 0
        for off in offs:
            j = index.get(keyof(vals[i] + off))
            if j is not None and j != i:
                if c < max_nbr:
                    nbr[i, c] = j
                c += 1
        counts[i] = c
    _CACHE[key] = (nbr, counts)
    return nbr, counts


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
    N = stencil_offsets()
    print(f"stencil: {len(N)} offsets; norms:", sorted(set(int(round((N*N).sum(1)[i])) for i in range(len(N)))))
    for rc in ("C0", "C1", "C2", "C3", "C4"):
        nbr, cnt = neighbour_table(rc)
        print(f"{rc}: {len(cnt)} codewords; neighbours per codeword min/median/max = "
              f"{cnt.min()}/{int(np.median(cnt))}/{cnt.max()}; isolated = {(cnt == 0).sum()}")

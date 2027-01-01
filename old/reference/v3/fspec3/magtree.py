"""mag_field = tree (spec v4.10 §7, DRAFT-NORMATIVE): the tiny-float
4-ary magnitude tree. Reference implementation + the A1 exactness
machinery. Ingest origin: spherical-arc note 2026-09-05 (campaign 006,
ledger D13); repo-wins adaptations noted inline.

A row w (n = 4m) is stored as root scalar s, per-chunk lattice point
q_i (direction, carrying its own integer norm), and per-level node
entries; decode of chunk i multiplies s by the product of its
ancestors' tiny-float entries and q_i. Tiny float = odd mantissa in
{1,3,5,7} times 2^k, k in [-2, 2]: one add + one shift.

Exact integer decode: node exponents can be negative, so the
hierarchical accumulation is computed with all node factors lifted by
2^(2L) (L = number of levels; every lift is then a LEFT shift —
exact), and the caller divides by the single global power of two at
the end. gate_a1() proves the lifted integer path equals the exact
rational product on random rows.
"""
import itertools
from fractions import Fraction

import numpy as np

MANTISSAS = (1, 3, 5, 7)
EXP_RANGE = range(-2, 3)
BAND = 0.125          # admissible-pattern norm band, +/- 1/8 octave


def tiny_float_values():
    return sorted({o * 2.0 ** k for o in MANTISSAS for k in EXP_RANGE})


def admissible_patterns(k, band=BAND):
    """All k-tuples over the tiny-float set, deduped up to scale,
    norm within +/-band octave of a pow2, that power folded in."""
    V = tiny_float_values()
    seen, pats = set(), []
    for tup in itertools.product(V, repeat=k):
        a = np.array(tup)
        ln = np.log2(np.linalg.norm(a))
        if abs(ln - round(ln)) > band:
            continue
        a = a * 2.0 ** (-round(ln))          # norm in [2^-1/8, 2^1/8]
        key = tuple(np.round(a / a.max(), 12))
        if key in seen:
            continue
        seen.add(key)
        # every entry must still be a representable tiny float
        ok = True
        for x in a:
            m, e = _mant_exp(x)
            if m is None:
                ok = False
                break
        if ok:
            pats.append(a)
    return np.array(pats)


def _mant_exp(x):
    """x -> (odd mantissa, exponent) or (None, None) if not tiny-float."""
    if x <= 0:
        return None, None
    for o in MANTISSAS:
        e = np.log2(x / o)
        if abs(e - round(e)) < 1e-9 and int(round(e)) in EXP_RANGE:
            return o, int(round(e))
    return None, None


def spherical_lloyd(targets, size, iters=25, seed=0):
    rng = np.random.default_rng(seed)
    t = targets / np.linalg.norm(targets, axis=-1, keepdims=True)
    C = t[rng.choice(len(t), size=min(size, len(t)), replace=False)]
    for _ in range(iters):
        a = np.argmax(t @ C.T, axis=-1)
        for j in range(len(C)):
            sel = t[a == j]
            if len(sel):
                v = sel.sum(0)
                C[j] = v / np.linalg.norm(v)
    return C


def fit_codebook(targets, size, k):
    P = admissible_patterns(k)
    Pn = P / np.linalg.norm(P, axis=-1, keepdims=True)
    C = spherical_lloyd(targets, size)
    j = np.unique(np.argmax(C @ Pn.T, axis=-1))
    return P[j], Pn[j]


def ball_points(M=22):
    """Hurwitz lattice ball: all integer and all half-integer 4-vectors
    with 0 < |q|^2 <= M (doubled coordinates internally: integers with
    all-same parity, squared doubled-norm <= 4M)."""
    pts = []
    r = int(np.ceil(2 * np.sqrt(M)))
    for c in itertools.product(range(-r, r + 1), repeat=4):
        if c == (0, 0, 0, 0):
            continue
        par = {x & 1 for x in c}
        if len(par) != 1:
            continue
        n2 = sum(x * x for x in c)
        if n2 <= 4 * M:
            pts.append(c)
    return np.array(pts, dtype=np.int64)      # DOUBLED coordinates


def encode(W, M=22, schedule=(6, 5, 4, 4, 3)):
    """Direction-first + closed-loop tree (note §4.3). Returns
    (s, qidx, nodes, ball) with nodes = [(idx_array, patterns)]."""
    W = np.asarray(W, dtype=np.float64)
    r, n = W.shape
    m = n // 4
    ball = ball_points(M)
    balln = ball / np.linalg.norm(ball, axis=-1, keepdims=True)
    C = W.reshape(r, m, 4)
    c = np.linalg.norm(C, axis=-1)
    qidx = np.argmax((C / np.maximum(c[..., None], 1e-300)) @ balln.T, -1)
    qn = np.linalg.norm(ball[qidx], axis=-1) / 2.0   # doubled coords
    mult = np.ones((r, m))
    nodes, b, lvl = [], 1, 0
    while b < m:
        nb = m // b
        if nb % 2 != 0:
            break              # odd group count: tree terminates; the
                               # root scalar absorbs the remainder
                               # (mup m=640 reduces 640/160/40/10/5)
        k = 4 if nb % 4 == 0 else 2
        T = np.sqrt((c ** 2).reshape(r, nb, b).sum(-1))
        R = np.sqrt(((qn * mult) ** 2).reshape(r, nb, b).sum(-1))
        tgt = (T / np.maximum(R, 1e-300)).reshape(r, nb // k, k)
        tgtu = tgt / np.maximum(np.linalg.norm(tgt, axis=-1, keepdims=True), 1e-300)
        bits = schedule[min(lvl, len(schedule) - 1)]
        P, Pn = fit_codebook(tgtu.reshape(-1, k), 2 ** bits, k)
        idx = np.argmax(tgtu.reshape(-1, k) @ Pn.T, -1).reshape(r, nb // k)
        nodes.append((idx, P))
        mult = mult * np.repeat(P[idx].reshape(r, nb), b, axis=1)
        b *= k
        lvl += 1
    dec = (ball[qidx] / 2.0) * mult[..., None]
    s = np.linalg.norm(W, axis=-1) / np.maximum(
        np.linalg.norm(dec.reshape(r, n), axis=-1), 1e-300)
    return s, qidx, nodes, ball


def decode(s, qidx, nodes, ball):
    r, m = qidx.shape
    mult = np.ones((r, m))
    b = 1
    for idx, P in nodes:
        k = P.shape[1]
        nb = m // b
        mult = mult * np.repeat(P[idx].reshape(r, nb), b, axis=1)
        b *= k
    return s[:, None, None] * (ball[qidx] / 2.0) * mult[..., None]


def gemv_row_exact(a, qrow, nodes_row, s_frac, ball):
    """Exact rational GEMV for ONE row: activations a (integers),
    hierarchical accumulation with Fraction arithmetic. Reference for
    A1's integer path."""
    m = len(qrow)
    p = [Fraction(int(np.dot(a[4 * i:4 * i + 4], ball[qrow[i]])), 2)
         for i in range(m)]
    S = p
    for idx_row, P in nodes_row:
        k = P.shape[1]
        out = []
        for J in range(len(S) // k):
            tot = Fraction(0)
            for t in range(k):
                o, e = _mant_exp(P[idx_row[J]][t])
                f = Fraction(o) * Fraction(2) ** e
                tot += f * S[k * J + t]
            out.append(tot)
        S = out
    return s_frac * S[0]


def gemv_row_int(a, qrow, nodes_row, ball):
    """Lifted INTEGER hierarchical accumulation: every tiny-float
    multiply is shifts+adds after lifting each level by 2^2 (the
    exponent floor), so all arithmetic is exact int. Returns
    (integer, lift) with value = integer / 2^lift (excludes s)."""
    m = len(qrow)
    p = [int(np.dot(a[4 * i:4 * i + 4], ball[qrow[i]])) for i in range(m)]
    lift = 1                                   # doubled ball coords
    S = p
    for idx_row, P in nodes_row:
        k = P.shape[1]
        out = []
        for J in range(len(S) // k):
            tot = 0
            for t in range(k):
                o, e = _mant_exp(P[idx_row[J]][t])
                x = S[k * J + t]
                y = x if o == 1 else (x + (x << 1) if o == 3 else
                                      (x + (x << 2) if o == 5 else (x << 3) - x))
                tot += y << (e + 2)            # lift by 2^2 per level
            out.append(tot)
        S = out
        lift += 2
    return S[0], lift


def delete_level(nodes, level):
    """Serving: replace a level's entries by the uniform pattern."""
    out = []
    for li, (idx, P) in enumerate(nodes):
        if li == level:
            k = P.shape[1]
            uni = np.full((1, k), 1.0 / 2.0 if k == 4 else 2.0 ** -0.5)
            out.append((np.zeros_like(idx), uni))
        else:
            out.append((idx, P))
    return out

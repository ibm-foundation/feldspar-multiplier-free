#!/usr/bin/env python3
"""
run_gb1.py — GB1 enumeration probes + notebook B1 factorization corpus +
reference execution demo for the Feldspar exact Boolean execution model.
Writes feldspar-boolean-lab-notebook.md.
"""
import random
import statistics
import time
from collections import Counter

from feldspar_boolean import (
    LABELS, ELT, ENC, CONJ, V24, V48, ZERO, ONE,
    qmul, qconj, qshift, qnorm, is_hurwitz,
    label_mul, factorize, rho_is_skeleton, rho_width,
    row_gemv, row_gemv_direct,
)

SEED = 20260716
rng = random.Random(SEED)
report = {}

# ---------------------------------------------------------------------------
# GB1a: index algebra closure, all 48x48 products
# ---------------------------------------------------------------------------
n_ok = 0
shifts = Counter()
for L1 in LABELS:
    for L2 in LABELS:
        lab, k = label_mul(L1, L2)
        assert qmul(ELT[L1], ELT[L2]) == qshift(ELT[lab], k)
        shifts[k] += 1
        n_ok += 1
report["gb1a"] = (n_ok, dict(shifts))

# ---------------------------------------------------------------------------
# GB1b: conjugation as a label involution, zero exponent effect
# ---------------------------------------------------------------------------
for lab in LABELS:
    assert CONJ[CONJ[lab]] == lab            # involution
    assert CONJ[lab][0] == lab[0]            # fixes each shell setwise
    # zero exponent effect: image is exactly a V48 element (no 2^k), by ENC
report["gb1b"] = 48

# ---------------------------------------------------------------------------
# GB1c: Re-class structure + all 2304 conjugate-products through the algebra
# ---------------------------------------------------------------------------
# magnitude class of Re is a function of (o,t,p) alone; sign is s XOR g(o,t,p)
mag_by_otp = {}
sign_by_otp = {}
for (o, s, p, t), x in ELT.items():
    re_d = x[0]                               # doubled Re in {0,+-1,+-2}
    key = (o, t, p)
    mag = abs(re_d)
    if key in mag_by_otp:
        assert mag_by_otp[key] == mag, "magnitude class depends on s"
    else:
        mag_by_otp[key] = mag
    if mag:
        g = (1 if re_d < 0 else 0) ^ s
        if key in sign_by_otp:
            assert sign_by_otp[key] == g, "sign correction not s-consistent"
        else:
            sign_by_otp[key] = g

n_cp = 0
for L1 in LABELS:
    for L2 in LABELS:
        lab, k = label_mul(CONJ[L1], L2)
        pred_re = ELT[lab][0] << k
        assert pred_re == qmul(qconj(ELT[L1]), ELT[L2])[0]
        n_cp += 1
report["gb1c_products"] = n_cp
report["mag_classes"] = sorted(set(mag_by_otp.values()))

# ---------------------------------------------------------------------------
# GB1c': F2 formulas — ANF with don't-care search
# variables x = (o, t1, t0, p1, p0), index = o<<4 | t1<<3 | t0<<2 | p1<<1 | p0
# don't-cares: t1t0 == 11 (invalid trit), plus zero-class points for the sign bit
# ---------------------------------------------------------------------------
NV = 5
NPTS = 1 << NV
MASK0 = []
for i in range(NV):
    m = 0
    for x in range(NPTS):
        if not (x >> i) & 1:
            m |= 1 << x
    MASK0.append(m)
FULL = (1 << NPTS) - 1


def anf(tt):
    f = tt
    for i in range(NV):
        f ^= ((f & MASK0[i]) << (1 << i)) & FULL
    return f


def gate_cost(a):
    terms, ands = 0, 0
    m = a
    while m:
        j = (m & -m).bit_length() - 1
        deg = bin(j).count("1")
        ands += max(deg - 1, 0)
        terms += 1
        m &= m - 1
    xors = max(terms - 1, 0)
    return terms, ands + xors


def idx(o, t, p):
    return (o << 4) | (t << 3) | (p << 0) if False else (o << 4) | ((t >> 1) << 3) | ((t & 1) << 2) | ((p >> 1) << 1) | (p & 1)


def best_anf(defined):
    """defined: dict idx -> bit. Brute-force all don't-care fills, minimize gates."""
    base = 0
    dcs = []
    for x in range(NPTS):
        if x in defined:
            if defined[x]:
                base |= 1 << x
        else:
            dcs.append(x)
    best = None
    for mask in range(1 << len(dcs)):
        tt = base
        mm = mask
        for pos in dcs:
            if mm & 1:
                tt |= 1 << pos
            mm >>= 1
        a = anf(tt)
        terms, gates = gate_cost(a)
        if best is None or gates < best[1]:
            best = (terms, gates, a)
    return best


defined_one = {}
defined_zero = {}
defined_half = {}
defined_sign = {}
for (o, t, p), mag in mag_by_otp.items():
    x = idx(o, t, p)
    defined_one[x] = 1 if mag == 2 else 0     # |Re| = 1  (doubled 2)
    defined_zero[x] = 1 if mag == 0 else 0
    defined_half[x] = 1 if mag == 1 else 0    # |Re| = 1/2 (doubled 1)
    if mag:
        defined_sign[x] = sign_by_otp[(o, t, p)]

t0 = time.time()
r_one = best_anf(defined_one)      # 8 don't-cares -> 256 fills
r_zero = best_anf(defined_zero)
r_half = best_anf(defined_half)
r_sign = best_anf(defined_sign)    # 8 + 9 = 17 don't-cares -> 131072 fills
report["anf"] = {
    "is_one_direct": r_one[:2], "is_zero": r_zero[:2], "is_half": r_half[:2],
    "sign_g": r_sign[:2], "search_s": round(time.time() - t0, 1),
}

# ---------------------------------------------------------------------------
# GB1c'': conjugation — affine realization over F2?
# label bits y = (o, t1, t0, p1, p0, s); try all 24 injective trit encodings
# ---------------------------------------------------------------------------
def solve_affine(pairs, nb):
    """Solve y_j = m_j . x  (+) c_j per output bit; return True if consistent."""
    for j in range(nb):
        rows = []
        for xv, yv in pairs:
            row = [(xv >> b) & 1 for b in range(nb)] + [1, (yv >> j) & 1]
            rows.append(row)
        ncol = nb + 1
        r = 0
        for c in range(ncol):
            piv = next((i for i in range(r, len(rows)) if rows[i][c]), None)
            if piv is None:
                continue
            rows[r], rows[piv] = rows[piv], rows[r]
            for i in range(len(rows)):
                if i != r and rows[i][c]:
                    rows[i] = [a ^ b for a, b in zip(rows[i], rows[r])]
            r += 1
        if any(all(v == 0 for v in row[:-1]) and row[-1] for row in rows):
            return False
    return True


from itertools import permutations
affine_enc = None
codes4 = [0, 1, 2, 3]
for enc3 in permutations(codes4, 3):
    tmap = {0: enc3[0], 1: enc3[1], 2: enc3[2]}
    for enc4 in permutations(codes4):
        pmap = {0: enc4[0], 1: enc4[1], 2: enc4[2], 3: enc4[3]}

        def pack(lab, tmap=tmap, pmap=pmap):
            o, s, p, t = lab
            tt, pp = tmap[t], pmap[p]
            return (o << 5) | (((tt >> 1) & 1) << 4) | ((tt & 1) << 3) | (((pp >> 1) & 1) << 2) | ((pp & 1) << 1) | s

        pairs = [(pack(lab), pack(CONJ[lab])) for lab in LABELS]
        if solve_affine(pairs, 6):
            affine_enc = (enc3, enc4)
            break
    if affine_enc:
        break
report["conj_affine"] = affine_enc

# if no affine realization, bound the ANF cost of the conjugation bits instead
conj_anf_cost = None
if affine_enc is None:
    NV6, NP6 = 6, 64
    M06 = []
    for i in range(NV6):
        m = 0
        for x in range(NP6):
            if not (x >> i) & 1:
                m |= 1 << x
        M06.append(m)
    F6 = (1 << NP6) - 1

    def anf6(tt):
        f = tt
        for i in range(NV6):
            f ^= ((f & M06[i]) << (1 << i)) & F6
        return f

    def pack6(lab):
        o, s, p, t = lab
        return (o << 5) | (((t >> 1) & 1) << 4) | ((t & 1) << 3) | (((p >> 1) & 1) << 2) | ((p & 1) << 1) | s

    defined = {pack6(lab): pack6(CONJ[lab]) for lab in LABELS}
    dcs = [x for x in range(NP6) if x not in defined]
    total = 0
    per_bit = []
    for j in range(NV6):
        best = None
        for mask in range(1 << len(dcs)):
            tt = 0
            for x, y in defined.items():
                if (y >> j) & 1:
                    tt |= 1 << x
            mm = mask
            for pos in dcs:
                if mm & 1:
                    tt |= 1 << pos
                mm >>= 1
            terms, gates = gate_cost(anf6(tt))
            if best is None or gates < best[1]:
                best = (terms, gates)
        per_bit.append(best)
        total += best[1]
    conj_anf_cost = (per_bit, total)
report["conj_anf"] = conj_anf_cost

# ---------------------------------------------------------------------------
# Notebook B1: factorization corpus — 2000 random composites, 2–64 summands,
# mixed dyadic scales, exact reconstruction + in-order sigma-division
# ---------------------------------------------------------------------------
N_CORPUS = 2000
vals, widths, skel = [], [], 0
resampled = 0
t0 = time.time()
for _ in range(N_CORPUS):
    while True:
        n_terms = rng.randint(2, 64)
        h = ZERO
        for _ in range(n_terms):
            lab = LABELS[rng.randrange(48)]
            e = rng.randint(0, 5)
            h = tuple(a + b for a, b in zip(h, qshift(ELT[lab], e)))
        if h != ZERO:
            break
        resampled += 1
    assert is_hurwitz(h)
    a = 0
    n = qnorm(h)
    while n % 2 == 0:
        n //= 2
        a += 1
    t, vlab, rho = factorize(h)          # asserts exact reconstruction internally
    assert qshift(qmul(ELT[vlab], rho), t) == h
    vals.append(a)
    widths.append(rho_width(rho))
    if rho_is_skeleton(rho):
        skel += 1
corpus_s = time.time() - t0
report["b1"] = {
    "n": N_CORPUS, "resampled_zero": resampled,
    "val_p50": statistics.median(vals),
    "val_hist": dict(sorted(Counter(vals).items())),
    "w_p50": statistics.median(widths), "w_max": max(widths),
    "w_hist": dict(sorted(Counter(widths).items())),
    "skeleton": skel, "s": round(corpus_s, 1),
}

# ---------------------------------------------------------------------------
# B2: reference execution demo — two-path GEMV vs. exact arithmetic,
# then write-side lossless re-factorization of the produced activations
# ---------------------------------------------------------------------------
N_CHUNKS, N_ROWS = 64, 16
acts = []
for _ in range(N_CHUNKS):
    while True:
        h = ZERO
        for _ in range(rng.randint(2, 8)):
            lab = LABELS[rng.randrange(48)]
            h = tuple(a + b for a, b in zip(h, qshift(ELT[lab], rng.randint(0, 3))))
        if h != ZERO:
            break
    acts.append(factorize(h))

rows_ok = 0
outs = []
for _ in range(N_ROWS):
    w_labels = [LABELS[rng.randrange(48)] for _ in range(N_CHUNKS)]
    kws = [rng.randint(0, 3) for _ in range(N_CHUNKS)]
    q_two = row_gemv(acts, w_labels, kws)
    q_dir = row_gemv_direct(acts, w_labels, kws)
    assert q_two == q_dir
    rows_ok += 1
    outs.append(q_two)

# write side: chunk the 16 row outputs (quarter units) into 4 quaternions,
# base exponent -2, and re-factorize losslessly
write_side = []
for c in range(0, N_ROWS, 4):
    qv = outs[c:c + 4]
    if all(v == 0 for v in qv):
        write_side.append(("zero-mask",))
        continue
    h = tuple(2 * v for v in qv)          # doubled coords of integer quaternion
    t, vlab, rho = factorize(h, e0=-2)
    Xd = qshift(qmul(ELT[vlab], rho), t + 2)   # 2^{t+2} v rho == integer quaternion
    assert Xd == tuple(2 * v for v in qv)
    write_side.append((t, vlab, rho_width(rho)))
report["b2"] = {"rows_exact": rows_ok, "n_chunks": N_CHUNKS,
                "act_widths": sorted(Counter(rho_width(a[2]) for a in acts).items()),
                "write_side": write_side}

# ---------------------------------------------------------------------------
# Print + notebook
# ---------------------------------------------------------------------------
print("GB1a index algebra:", report["gb1a"])
print("GB1b conjugation involution:", report["gb1b"], "/48")
print("GB1c conjugate-products:", report["gb1c_products"], "/2304  mag classes:", report["mag_classes"])
print("ANF:", report["anf"])
print("conj affine encoding:", report["conj_affine"], " conj ANF:", report["conj_anf"])
print("B1:", report["b1"])
print("B2:", report["b2"]["rows_exact"], "/", N_ROWS, "rows exact;",
      "write-side:", report["b2"]["write_side"])

import json
with open("/path/to/feldspar/report.json", "w") as f:
    json.dump({k: str(v) for k, v in report.items()}, f, indent=1)

"""Base-beta^2 carry-save compressor — exact reference and table generator.

Implements ingest/base-beta2-carry-save-handoff.md against the fspec3
Hurwitz arithmetic (spec v4.4 vocabulary; the handoff's `.fsq` is `.fs3`
here, and the arithmetic is quaternionic, not complex — beta = -(1+i)
with Nrd 2, so beta^2 = 2i, |beta^2| = 2).

Design criterion (handoff §2, only-if proven by triangle inequality +
closure): a positionwise r:(r-1) same-alphabet compressor needs
r <= 1 + |base|. In base beta (|beta| = sqrt 2) only r = 2 exists — no
reduction, dead. In base beta^2 (|2i| = 2) r = 3 is admissible, and
sufficiency for the concrete alphabet is established here by EXHAUSTIVE
check, never by the continuous relaxation.

Alphabet: Hurwitz points with Nrd <= 4 (expected 169 = 1+24+24+96+24).
Pitfalls encoded as hard rules (handoff §6):
  1. every map lattice-point -> index is asserted injective on its full
     domain at construction time;
  2. the alphabet is never resized without re-running the full
     exhaustive check (the check IS this module's selftest).

Subcommands:
  selftest   alphabet + table + literal 169^3 closure check + CPU
             accumulator/resolve identity + §8 feldspar digit check
  header     emit runtime/kernels/csa-metal/csa_table.h (GENERATED)

Everything before header emission is exact integer arithmetic in doubled
coordinates; no floats touch any value.
"""
import itertools
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "v3"))
from fspec3.hurwitz import (qmul, hmul, hadd, hsub, hneg, nrd, is_hurwitz,
                            ZERO_D, BETA_D)
from fspec3.units import UNITS_D
from fspec3.codeword import Codeword, value_d
from fspec3.numeral import DIGITS_D

# beta^2 in doubled coordinates: hmul(BETA_D, BETA_D) = (0,4,0,0)/2 -> 2i.
BETA2_D = hmul(BETA_D, BETA_D)
assert BETA2_D == (0, 4, 0, 0), BETA2_D  # doubled(2i)

MAX_NRD = 4  # alphabet shell bound; NEVER change without re-running selftest


def alphabet():
    """All Hurwitz points with Nrd <= MAX_NRD, in a fixed canonical order.

    Doubled coordinates in [-4, 4]; all-even or all-odd (Hurwitz).
    Sorted by (nrd, tuple) so index 0 is ZERO and shells are contiguous.
    """
    pts = []
    for a in itertools.product(range(-4, 5), repeat=4):
        if not is_hurwitz(a):
            continue
        s = a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3]
        if s <= 4 * MAX_NRD:
            pts.append(tuple(a))
    pts.sort(key=lambda p: (nrd(p), p))
    return tuple(pts)


ALPHA = alphabet()
INDEX = {p: i for i, p in enumerate(ALPHA)}
assert len(INDEX) == len(ALPHA), "point->index not injective"  # pitfall 1


def shell_counts():
    counts = {}
    for p in ALPHA:
        counts[nrd(p)] = counts.get(nrd(p), 0) + 1
    return counts


def beta2_mul(x):
    """Left-multiply by beta^2 = 2i, exact, doubled coords."""
    return hmul(BETA2_D, x)


def beta2_divide(x):
    """Exact left-division by 2i: return h with x = 2i * h, or None.

    2i^-1 = -i/2; h = (-i/2) x. In doubled coords: qmul(doubled(-i), x)
    gives 4*(-i x); need /4 integral and Hurwitz.
    """
    m = qmul((0, -2, 0, 0), x)   # 4 * (-i * x/2) ... see: doubled args -> 2*(a*b)
    # qmul of doubled tuples = 4*(a*b) undoubled = 2*doubled(a*b); here we
    # want doubled((-i/2)*x) = qmul(doubled(-i), doubled(x))/2 / 2.
    if m[0] % 4 or m[1] % 4 or m[2] % 4 or m[3] % 4:
        return None
    h = (m[0] // 4, m[1] // 4, m[2] // 4, m[3] // 4)
    return h if is_hurwitz(h) else None


def build_table():
    """(s, c) decomposition v = s + 2i*c for every v in ALPHA+ALPHA+ALPHA.

    Deterministic choice: minimize (nrd(c), nrd(s), index(s)) — small
    carries first. Returns dict v -> (s_idx, c_idx). Closure holds iff
    every distinct triple sum decomposes; the literal 169^3 sweep in
    selftest() re-checks via this same dict.
    """
    # Distinct sums of three alphabet points.
    pair = set()
    for a in ALPHA:
        for b in ALPHA:
            pair.add(hadd(a, b))
    sums = set()
    for p in pair:
        for c in ALPHA:
            sums.add(hadd(p, c))
    table = {}
    misses = []
    for v in sums:
        best = None
        for s_idx, s in enumerate(ALPHA):
            c = beta2_divide(hsub(v, s))
            if c is None or c not in INDEX:
                continue
            key = (nrd(c), nrd(s), s_idx)
            if best is None or key < best[0]:
                best = (key, s_idx, INDEX[c])
        if best is None:
            misses.append(v)
        else:
            table[v] = (best[1], best[2])
    return table, sorted(sums, key=lambda p: (nrd(p), p)), misses


# ---------------------------------------------------------------------------
# CPU reference: streaming carry-save accumulator over base-beta^2 strings.
# A digit string is a tuple of alphabet indices, position 0 = finest;
# value = sum_k (2i)^k d_k with the base power multiplying from the LEFT.

def string_value(digits):
    acc = ZERO_D
    for idx in reversed(digits):
        acc = hadd(beta2_mul(acc), ALPHA[idx])
    return acc


def compress3to2(S, C, T, table):
    """One positionwise pass: (S, C, T) -> (S', C'), value-preserving.

    All three inputs and both outputs are equal-length strings of
    alphabet indices. C' position k+1 receives the carry from position k;
    the top position must produce a ZERO carry (caller guarantees
    headroom) — asserted, never dropped.
    """
    L = len(S)
    assert len(C) == L and len(T) == L
    Sp = [0] * L
    Cp = [0] * L
    zero_idx = INDEX[ZERO_D]
    for k in range(L):
        v = hadd(hadd(ALPHA[S[k]], ALPHA[C[k]]), ALPHA[T[k]])
        s_idx, c_idx = table[v]
        Sp[k] = s_idx
        if k + 1 < L:
            Cp[k + 1] = c_idx
        else:
            assert c_idx == zero_idx, "carry out of top position: no headroom"
    return tuple(Sp), tuple(Cp)


def resolve(S, C):
    """(S, C) -> exact value. The compressor writes each carry into
    position k+1 of C', so C is stored already-shifted: the value is
    plainly value(S) + value(C), no extra base shift."""
    return hadd(string_value(S), string_value(C))


def accumulate(terms, table, L):
    """Stream terms (digit strings, length L) through the accumulator."""
    S = tuple([INDEX[ZERO_D]] * L)
    C = tuple([INDEX[ZERO_D]] * L)
    for T in terms:
        S, C = compress3to2(S, C, T, table)
    return S, C


# ---------------------------------------------------------------------------
# Complex-half factorization. A quaternion x = z1 + z2*j splits into two
# complex components; left-multiplication by 2i (the base) and addition
# both act componentwise, so the compressor factors into two independent
# complex base-2i compressors IF the half-alphabet closes. Half-alphabet
# B' = half-Gaussian points (both coords even or both odd, doubled) with
# |z|^2 <= MAX_NRD — the projection bound implied by the joint alphabet.
# Closure is NOT monotone in alphabet size (pitfall 2): checked
# exhaustively below, never assumed.

def half_alphabet():
    pts = []
    for a in itertools.product(range(-4, 5), repeat=2):
        if (a[0] & 1) != (a[1] & 1):
            continue
        if a[0]*a[0] + a[1]*a[1] <= 4 * MAX_NRD:
            pts.append((a[0], a[1]))
    pts.sort(key=lambda p: (p[0]*p[0] + p[1]*p[1], p))
    return tuple(pts)


HALPHA = half_alphabet()
HINDEX = {p: i for i, p in enumerate(HALPHA)}
assert len(HINDEX) == len(HALPHA)                            # pitfall 1


def half_div2i(z):
    """Exact division by 2i on doubled complex coords.

    Doubled tuple (a,b) denotes (a+bi)/2; dividing the value by 2i
    multiplies the doubled tuple by -i and halves it: (a,b) -> (b//2, -a//2),
    defined only when a, b are both even. Lattice membership (equal
    parity) and the norm bound are the caller's HINDEX check.
    """
    a, b = z
    if a % 2 or b % 2:
        return None
    return (b // 2, -(a // 2))


def build_half_table():
    """(s, c) with v = s + 2i*c for every distinct sum of three B' points."""
    sums = set()
    for x in HALPHA:
        for y in HALPHA:
            for z in HALPHA:
                sums.add((x[0]+y[0]+z[0], x[1]+y[1]+z[1]))
    table = {}
    misses = []
    for v in sums:
        best = None
        for s_idx, s in enumerate(HALPHA):
            d = (v[0]-s[0], v[1]-s[1])
            c = half_div2i(d)
            if c is None or c not in HINDEX:
                continue
            key = (c[0]*c[0]+c[1]*c[1], s[0]*s[0]+s[1]*s[1], s_idx)
            if best is None or key < best[0]:
                best = (key, s_idx, HINDEX[c])
        if best is None:
            misses.append(v)
        else:
            table[v] = (best[1], best[2])
    return table, sorted(sums), misses


def split_halves(p):
    """Doubled quaternion (a0,a1,a2,a3) -> doubled complex pair.

    x = (a0 + a1 i)/2 + ((a2 + a3 i)/2) j: z1 = (a0,a1), z2 = (a2,a3).
    """
    return (p[0], p[1]), (p[2], p[3])


def join_halves(z1, z2):
    return (z1[0], z1[1], z2[0], z2[1])


# ---------------------------------------------------------------------------
# §8 feldspar digit compatibility (handoff hypothesis — verified here).

def feldspar_digit_check():
    """(1) every C0 two-shell codeword value is a single alphabet digit;
    (2) 2 = -i * beta^2 exactly, so x2 = one beta^2 shift + unit rotation;
    (3) right-multiplying any alphabet digit by any of the 24 units (and
        left-multiplying, both orders appear in term generation) stays in
        the alphabet.  Returns list of failures (empty = pass)."""
    fails = []
    for t in (0, 1):
        for u in range(24):
            v = value_d(Codeword(t, u))
            if v not in INDEX:
                fails.append(("codeword", t, u, v))
    two = (4, 0, 0, 0)                       # doubled(2)
    neg_i = (0, -2, 0, 0)                    # doubled(-i)
    if hmul(neg_i, BETA2_D) != two:
        fails.append(("identity", "2 != -i*beta^2"))
    for p in ALPHA:
        for u_d in UNITS_D:
            if hmul(p, u_d) not in INDEX or hmul(u_d, p) not in INDEX:
                fails.append(("unit-closure", p, u_d))
    return fails


# ---------------------------------------------------------------------------

def selftest():
    import random
    import numpy as np
    rng = random.Random(20260821)
    ok = True

    counts = shell_counts()
    print(f"alphabet: {len(ALPHA)} points, shells {counts}")
    ok &= len(ALPHA) == 169
    ok &= counts == {0: 1, 1: 24, 2: 24, 3: 96, 4: 24}

    table, sums, misses = build_table()
    print(f"distinct 3-digit sums: {len(sums)}; undecomposable: {len(misses)}")
    ok &= not misses

    # Literal exhaustive sweep over all 169^3 triples (handoff §4.1),
    # vectorized: every triple sum must be a table key and the table's
    # (s, c) must reconstruct it exactly.
    A = np.array(ALPHA, dtype=np.int32)                       # 169 x 4
    tri = (A[:, None, None, :] + A[None, :, None, :] + A[None, None, :, :])
    tri = tri.reshape(-1, 4)                                  # 169^3 x 4
    key = ((tri[:, 0] + 12) * 25**3 + (tri[:, 1] + 12) * 25**2
           + (tri[:, 2] + 12) * 25 + (tri[:, 3] + 12))
    tkey = {}
    for v, (si, ci) in table.items():
        k = (v[0]+12)*25**3 + (v[1]+12)*25**2 + (v[2]+12)*25 + (v[3]+12)
        assert k not in tkey, "packed key not injective"       # pitfall 1
        s, c = ALPHA[si], ALPHA[ci]
        r = hadd(s, beta2_mul(c))
        assert r == v, (v, s, c)
        tkey[k] = True
    covered = np.fromiter((k in tkey for k in np.unique(key)), dtype=bool)
    n_triples = len(ALPHA) ** 3
    print(f"exhaustive closure: {n_triples} triples, "
          f"{np.unique(key).size} distinct sums, all covered: {covered.all()}")
    ok &= bool(covered.all())

    # Streaming accumulator vs exact big-int sum, random strings.
    L, N = 28, 96
    for trial in range(20):
        terms = [tuple(rng.randrange(len(ALPHA)) for _ in range(L - 12))
                 + (INDEX[ZERO_D],) * 12 for _ in range(N)]    # 12 headroom
        S, C = accumulate(terms, table, L)
        want = ZERO_D
        for T in terms:
            want = hadd(want, string_value(T))
        got = resolve(S, C)
        if got != want:
            print(f"accumulator MISMATCH trial {trial}")
            ok = False
    print(f"accumulator identity: 20 trials x {N} terms x depth {L}: "
          f"{'PASS' if ok else 'FAIL'}")

    fails = feldspar_digit_check()
    print(f"feldspar §8 digit compatibility: "
          f"{'PASS' if not fails else fails[:4]}")
    ok &= not fails

    # Complex-half factorization: half-alphabet closure (exhaustive, its
    # own check — pitfall 2), every joint digit splits into half-alphabet
    # members, and the factorized accumulator resolves to the same exact
    # value as the joint one.
    htable, hsums, hmisses = build_half_table()
    print(f"half-alphabet: {len(HALPHA)} points; distinct 3-sums "
          f"{len(hsums)}; undecomposable: {len(hmisses)}")
    ok &= not hmisses
    split_ok = all(h in HINDEX for p in ALPHA for h in split_halves(p))
    print(f"every joint digit splits into half-alphabet points: {split_ok}")
    ok &= split_ok
    for v, (si, ci) in htable.items():
        s, c = HALPHA[si], HALPHA[ci]
        assert (s[0] - 2*c[1], s[1] + 2*c[0]) == v, (v, s, c)  # v = s + 2i*c

    def half_compress(S, C, T):
        L = len(S)
        Sp, Cp = [0]*L, [0]*L
        z = HINDEX[(0, 0)]
        for k in range(L):
            a, b, t = HALPHA[S[k]], HALPHA[C[k]], HALPHA[T[k]]
            v = (a[0]+b[0]+t[0], a[1]+b[1]+t[1])
            si, ci = htable[v]
            Sp[k] = si
            if k + 1 < L:
                Cp[k+1] = ci
            else:
                assert ci == z, "half carry out of top"
        return tuple(Sp), tuple(Cp)

    def half_value(digits):
        # value = sum (2i)^k d_k on doubled complex coords, Horner.
        acc = (0, 0)
        for idx in reversed(digits):
            a, b = acc
            acc = (-2*b, 2*a)                    # *2i on doubled coords
            d = HALPHA[idx]
            acc = (acc[0]+d[0], acc[1]+d[1])
        return acc

    hmis = 0
    for trial in range(20):
        terms = [tuple(rng.randrange(len(ALPHA)) for _ in range(L - 12))
                 + (INDEX[ZERO_D],) * 12 for _ in range(N)]
        S, C = accumulate(terms, table, L)
        want = resolve(S, C)
        h1 = h2 = (tuple([HINDEX[(0, 0)]]*L),) * 2
        S1 = C1 = tuple([HINDEX[(0, 0)]]*L)
        S2 = C2 = tuple([HINDEX[(0, 0)]]*L)
        for T in terms:
            T1 = tuple(HINDEX[split_halves(ALPHA[i])[0]] for i in T)
            T2 = tuple(HINDEX[split_halves(ALPHA[i])[1]] for i in T)
            S1, C1 = half_compress(S1, C1, T1)
            S2, C2 = half_compress(S2, C2, T2)
        z1 = tuple(x + y for x, y in zip(half_value(S1), half_value(C1)))
        z2 = tuple(x + y for x, y in zip(half_value(S2), half_value(C2)))
        if join_halves(z1, z2) != want:
            hmis += 1
    print(f"factorized accumulator == joint accumulator: 20 trials: "
          f"{'PASS' if hmis == 0 else f'{hmis} MISMATCH'}")
    ok &= hmis == 0

    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def gen_header(path):
    """Emit the GENERATED kernel table header (never hand-edited).

    Contents: the 25-point half-alphabet and 169-point joint alphabet
    (doubled int8 coords), the dense per-half compressor table over the
    3-digit sum box [-12,12]^2 (s and c as separate byte tables, 0xFF
    marks unreachable slots), the C0- weight relabel table
    RELAB[u][d] = half-index of z1(d * conj(unit_u)), the octave
    rotation table ROT[p][h] = half-index of (-i)^p * h, float value
    tables for the float-collapse comparand, and a small golden fixture
    (x digit strings, weight bytes, exact expected z1 accumulator values
    as doubled int64 pairs) tying Python, C, and Metal together.
    """
    from fspec3.hurwitz import hconj
    import random
    rng = random.Random(20260821)

    htable, _, hmisses = build_half_table()
    assert not hmisses
    table_s = [0xFF] * 625
    table_c = [0xFF] * 625
    for v, (si, ci) in htable.items():
        idx = (v[0] + 12) * 25 + (v[1] + 12)
        assert table_s[idx] == 0xFF                       # pitfall 1
        table_s[idx], table_c[idx] = si, ci

    relab = [[HINDEX[split_halves(hmul(d, hconj(UNITS_D[u])))[0]]
              for d in ALPHA] for u in range(24)]
    # (-i)^p on a half digit, doubled complex coords: *( -i ) = (a,b)->(b,-a)
    rot = []
    cur = list(range(len(HALPHA)))
    for p in range(4):
        rot.append(tuple(cur))
        cur = [HINDEX[(HALPHA[h][1], -HALPHA[h][0])] for h in cur]

    # Golden fixture: k terms x L positions, m outputs, C0- weights
    # (unit u, octave o, or ZERO), e = 0. Expected z1 accumulator value
    # per output, exact: sum_j 2^{o_j} * z1(x_j * conj(u_j)).
    GK, GM, GL = 12, 6, 16
    xdig = [[rng.randrange(169) for _ in range(GL - 6)] + [0] * 6
            for _ in range(GK)]
    wbyte = [[(31 if rng.random() < 0.2 else rng.randrange(24))
              | (rng.randrange(4) << 5) for _ in range(GK)]
             for _ in range(GM)]
    expect = []
    for i in range(GM):
        acc = (0, 0)
        for j in range(GK):
            u = wbyte[i][j] & 31
            if u == 31:
                continue
            o = (wbyte[i][j] >> 5) & 3
            xv = string_value(tuple(xdig[j]))
            z1 = split_halves(hmul(xv, hconj(UNITS_D[u])))[0]
            acc = (acc[0] + (z1[0] << o), acc[1] + (z1[1] << o))
        expect.append(acc)

    with open(path, "w") as f:
        w = f.write
        w("/* GENERATED by reference/gosper/csa_beta2.py header — do not"
          " edit.\n * Base-beta^2 (=2i) carry-save compressor tables,"
          " spec v4.4 arithmetic.\n * Alphabet: Hurwitz Nrd<=4 (169);"
          " per-half |z|^2<=4 (25). Closure of both\n * alphabets is"
          " checked EXHAUSTIVELY by `csa_beta2.py selftest`; regenerate\n"
          " * and re-run that selftest before any change here. */\n")
        w("#pragma once\n#include <stdint.h>\n\n")
        w(f"#define CSA_NHALF {len(HALPHA)}\n")
        w(f"#define CSA_NJOINT {len(ALPHA)}\n")
        w("#define CSA_ZERO_HALF %d\n" % HINDEX[(0, 0)])
        w("#define CSA_ZERO_JOINT %d\n" % INDEX[ZERO_D])
        w("#define CSA_WZERO 31\n\n")

        def arr(name, vals, ctype="uint8_t", per=16, fmt="%d"):
            w(f"static const {ctype} {name}[{len(vals)}] = {{\n")
            for s in range(0, len(vals), per):
                w("  " + ",".join(fmt % v for v in vals[s:s+per]) + ",\n")
            w("};\n\n")

        arr("csa_half_pts", [c for p in HALPHA for c in p], "int8_t")
        arr("csa_joint_pts", [c for p in ALPHA for c in p], "int8_t")
        arr("csa_half_s", table_s)
        arr("csa_half_c", table_c)
        arr("csa_relab_z1", [v for row in relab for v in row])
        arr("csa_rot", [v for row in rot for v in row])
        arr("csa_joint_val", [c / 2.0 for p in ALPHA for c in p],
            "float", 8, "%.1ff")
        arr("csa_unit_conj_val",
            [c / 2.0 for u in range(24) for c in hconj(UNITS_D[u])],
            "float", 8, "%.1ff")
        w(f"#define CSA_GOLD_K {GK}\n#define CSA_GOLD_M {GM}\n"
          f"#define CSA_GOLD_L {GL}\n\n")
        arr("csa_gold_x", [d for col in xdig for d in col])
        arr("csa_gold_w", [b for row in wbyte for b in row])
        arr("csa_gold_z1", [c for p in expect for c in p], "int64_t")
    n = os.path.getsize(path)
    print(f"wrote {path} ({n} bytes); compressor table 1250 B, "
          f"relabel {24*169} B, rot {4*25} B")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "selftest"
    if cmd == "selftest":
        sys.exit(selftest())
    if cmd == "header":
        out = (sys.argv[2] if len(sys.argv) > 2 else
               os.path.join(os.path.dirname(__file__), "..", "..",
                            "runtime", "kernels", "csa-metal",
                            "csa_table.h"))
        gen_header(out)
        sys.exit(0)
    print(f"unknown command {cmd}", file=sys.stderr)
    sys.exit(2)

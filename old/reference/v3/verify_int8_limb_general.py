#!/usr/bin/env python3
"""Prove the GENERAL na x nb int8-limb decomposition (the span->pass
schedule the AMX attention kernel is built on; extends the fixed-size
proofs in verify_int8_limb_gemm.py / verify_int8_limb_qkav.py).

An operand spanning 8*n bits (signed) splits little-endian at radix
2^8 into n limbs: limbs 0..n-2 UNSIGNED u8, top limb SIGNED s8
(exactly the AMX tdpbuud/usd/sud/ssd operand classes):

    v = sum_i L_i * 2^(8i),  L_i in [0,255] for i<n-1, L_top in [-128,127]

Identity: for a with na limbs and b with nb limbs,

    sum_k a_k*b_k = sum_{i,j} P_ij << 8(i+j),
    P_ij = sum_k A_i[k]*B_j[k]

with each P_ij exact in int32 for contractions K <= 2^15 (worst pass
u8*u8 <= 65025 < 2^16), recombination exact in i128 for na,nb <= 4
(top shift 8*6=48, |P| < 2^31 -> < 2^79).

Also proves the radix-15 balanced-plane decomposition used by the
comparison baseline (planes in [-2^14, 2^14), top plane the signed
remainder) recombines exactly at shifts 15(i+j).
"""
import random
import sys


def split8(v, n):
    limbs = []
    t = v
    for _ in range(n - 1):
        limbs.append(t & 0xFF)
        t >>= 8
    assert -128 <= t <= 127, (v, n, t)
    limbs.append(t)
    for l in limbs[:-1]:
        assert 0 <= l <= 255
    assert sum(l << (8 * i) for i, l in enumerate(limbs)) == v
    return limbs


def split15(v, p):
    planes = []
    t = v
    for _ in range(p - 1):
        l = ((t + (1 << 14)) & ((1 << 15) - 1)) - (1 << 14)
        planes.append(l)
        t = (t - l) >> 15
    assert -(1 << 14) <= t < (1 << 14), (v, p, t)
    planes.append(t)
    assert sum(l << (15 * i) for i, l in enumerate(planes)) == v
    return planes


def main():
    rng = random.Random(0x6E2)
    for na in (2, 3, 4):
        for nb in (2, 3, 4):
            lo_a, hi_a = -(1 << (8 * na - 1)), (1 << (8 * na - 1)) - 1
            lo_b, hi_b = -(1 << (8 * nb - 1)), (1 << (8 * nb - 1)) - 1
            # plane counts: minimal p such that the top plane's signed
            # remainder fits (by trial — authoritative, not formulaic)
            pa = split15_min(lo_a, hi_a)
            pb = split15_min(lo_b, hi_b)
            for trial in range(60):
                K = 128 if trial % 2 else 4096
                if trial == 0:
                    av = [lo_a] * K
                    bv = [lo_b] * K
                else:
                    av = [rng.randint(lo_a, hi_a) for _ in range(K)]
                    bv = [rng.randint(lo_b, hi_b) for _ in range(K)]
                ref = sum(a * b for a, b in zip(av, bv))
                # radix-8 limb passes
                P = [[0] * nb for _ in range(na)]
                for a, b in zip(av, bv):
                    la, lb = split8(a, na), split8(b, nb)
                    for i in range(na):
                        for j in range(nb):
                            P[i][j] += la[i] * lb[j]
                for row in P:
                    for v in row:
                        assert -(1 << 31) <= v < (1 << 31), (na, nb, K, v)
                got = sum(P[i][j] << (8 * (i + j))
                          for i in range(na) for j in range(nb))
                assert got == ref, (na, nb, trial)
                # radix-15 plane passes (baseline scheme)
                Q = [[0] * pb for _ in range(pa)]
                for a, b in zip(av, bv):
                    qa, qb = split15(a, pa), split15(b, pb)
                    for i in range(pa):
                        for j in range(pb):
                            Q[i][j] += qa[i] * qb[j]
                got15 = sum(Q[i][j] << (15 * (i + j))
                            for i in range(pa) for j in range(pb))
                assert got15 == ref, (na, nb, trial, "radix15")
    print("general na x nb limb identity verified: na,nb in {2,3,4}, "
          "radix-8 (u8-low/s8-top) and radix-15 balanced planes, "
          "K=128/4096, max-magnitude cases included, int32 pass bounds "
          "held, 0 mismatches")
    return 0


def split15_min(lo, hi):
    p = 1
    while True:
        try:
            split15(lo, p); split15(hi, p)
            return p
        except AssertionError:
            p += 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Prove the TWO-SIDED int8-limb decomposition for AMX attention
GEMMs (QK^T and AV at prefill), extending verify_int8_limb_gemm.py.

Difference from the weight case: BOTH operands are runtime data
(activations q/k, softmax weights p, values v) — no prepare-time
balanced weight split. AMX supplies all four signedness combinations
(tdpbuud, tdpbusd, tdpbsud, tdpbssd), so each side splits into an
UNSIGNED low byte and a signed high part:

  a(int16) = ah*2^8 + al   al u8, ah s8
  b(int16) = bh*2^8 + bl   bl u8, bh s8
  sum a*b = P(al,bl) + (P(al,bh) + P(ah,bl))<<8 + P(ah,bh)<<16
  -> 4 tile passes (uu, us, su, ss), shifts 0/8/8/16.

24-bit A-side (softmax weights aligned wider than int16):
  p(int24) = p2*2^16 + p1*2^8 + p0   p0,p1 u8, p2 s8
  sum p*b = P(p0,bl) + (P(p0,bh)+P(p1,bl))<<8
            + (P(p1,bh)+P(p2,bl))<<16 + P(p2,bh)<<24
  -> 6 tile passes.

Per-pass int32 bound: u8*u8 <= 65025 < 2^16, so any contraction up to
2^15 elements is exact in the int32 tile accumulators (QK contracts
over head_dim 64/128; AV over seq <= 4096 — both far inside).
Recombination exact in int64.
"""
import random
import sys

I16_MIN, I16_MAX = -(1 << 15), (1 << 15) - 1
I24_MIN, I24_MAX = -(1 << 23), (1 << 23) - 1


def split16(v):
    lo = v & 0xFF
    hi = (v - lo) >> 8
    assert 0 <= lo <= 255 and -128 <= hi <= 127 and hi * 256 + lo == v, v
    return hi, lo


def split24(v):
    p0 = v & 0xFF
    p1 = (v >> 8) & 0xFF
    p2 = (v - p1 * 256 - p0) >> 16
    assert 0 <= p0 <= 255 and 0 <= p1 <= 255 and -128 <= p2 <= 127, v
    assert p2 * 65536 + p1 * 256 + p0 == v, v
    return p2, p1, p0


def main():
    # exhaustive range checks on both domains' edges + full int16
    for v in range(I16_MIN, I16_MAX + 1):
        split16(v)
    rng = random.Random(0xA77)
    for v in [I24_MIN, I24_MIN + 1, -1, 0, 1, I24_MAX - 1, I24_MAX] + \
             [rng.randint(I24_MIN, I24_MAX) for _ in range(1 << 16)]:
        split24(v)

    # 4-pass identity, int16 x int16 (QK case), contraction 128 and 4096
    for trial in range(200):
        n = 128 if trial % 2 else 4096
        if trial == 0:
            av = [I16_MIN] * n
            bv = [I16_MIN] * n
        else:
            av = [rng.randint(I16_MIN, I16_MAX) for _ in range(n)]
            bv = [rng.randint(I16_MIN, I16_MAX) for _ in range(n)]
        ref = sum(a * b for a, b in zip(av, bv))
        p = [0, 0, 0, 0]  # uu, us, su, ss
        for a, b in zip(av, bv):
            ah, al = split16(a)
            bh, bl = split16(b)
            p[0] += al * bl
            p[1] += al * bh
            p[2] += ah * bl
            p[3] += ah * bh
        for v in p:
            assert -(1 << 31) <= v < (1 << 31), (trial, v)
        got = p[0] + ((p[1] + p[2]) << 8) + (p[3] << 16)
        assert got == ref, (trial, got, ref)

    # 6-pass identity, int24 x int16 (AV case, wide softmax weights)
    for trial in range(200):
        n = 4096
        if trial == 0:
            av = [I24_MIN] * n
            bv = [I16_MIN] * n
        else:
            av = [rng.randint(I24_MIN, I24_MAX) for _ in range(n)]
            bv = [rng.randint(I16_MIN, I16_MAX) for _ in range(n)]
        ref = sum(a * b for a, b in zip(av, bv))
        q = [0] * 6  # p0bl, p0bh, p1bl, p1bh, p2bl, p2bh
        for a, b in zip(av, bv):
            p2, p1, p0 = split24(a)
            bh, bl = split16(b)
            q[0] += p0 * bl
            q[1] += p0 * bh
            q[2] += p1 * bl
            q[3] += p1 * bh
            q[4] += p2 * bl
            q[5] += p2 * bh
        for v in q:
            assert -(1 << 31) <= v < (1 << 31), (trial, v)
        got = q[0] + ((q[1] + q[2]) << 8) + ((q[3] + q[4]) << 16) \
              + (q[5] << 24)
        assert got == ref, (trial, got, ref)

    print("two-sided int8-limb identities verified: int16 split "
          "exhaustive, 65543 int24 splits, 200 QK dots (4-pass, "
          "n=128/4096) + 200 AV dots (6-pass int24xint16, n=4096), "
          "max-magnitude cases included, all int32 pass bounds held, "
          "0 mismatches")
    return 0


if __name__ == "__main__":
    sys.exit(main())

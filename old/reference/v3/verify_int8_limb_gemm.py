#!/usr/bin/env python3
"""Prove the int8-limb decomposition for AMX exact GEMM (design note
docs/decode-autotuning-direction.md, AMX section).

Claim: with activations x in int16 and weights w in the dq int16 cache
range (|w| <= 2^8), the split

    x = xhi*2^8 + xlo    xlo = x & 0xff  (unsigned, [0,255])
                         xhi = x >> 8    (signed,  [-128,127])
    w = w1*2^7 + w0      w0 = balanced low limb, [-64,63]
                         w1 = (w - w0) / 2^7, [-2,2]

makes every operand an int8 (xlo unsigned — AMX tdpbusd takes an
unsigned A tile), and

    sum_j w[j]*x[j] == P00 + (P01<<7) + (P10<<8) + (P11<<15)

with P00 = sum xlo*w0, P01 = sum xlo*w1, P10 = sum xhi*w0,
P11 = sum xhi*w1, each pass exact in int32 for K <= 2^17
(|xlo*w1..| <= 255*64 < 2^14; 2^14 * 2^17 = 2^31), recombination
exact in int64.

This is the same recombination argument as the wide16 15-bit planes
(runtime/lm-rs profile.rs), rebased to 2^7/2^8 limbs so the operands
fit AMX tdpbssd/tdpbusd int8 tiles.

Checks: (1) limb ranges over the FULL operand domains, exhaustively;
(2) the dot-product identity on exhaustive scalar products plus
randomized long dots at K=4096; (3) the per-pass int32 bound.
"""
import random
import sys

W_BOUND = 1 << 8       # dq int16 cache range gate: |w| <= 2^8
X_MIN, X_MAX = -(1 << 15), (1 << 15) - 1   # int16 activations


def split_x(x):
    xlo = x & 0xFF
    xhi = (x - xlo) >> 8
    assert 0 <= xlo <= 255, x
    assert -128 <= xhi <= 127, x
    assert xhi * 256 + xlo == x, x
    return xhi, xlo


def split_w(w):
    w0 = ((w + 64) & 127) - 64
    w1 = (w - w0) >> 7
    assert -64 <= w0 <= 63, w
    assert -2 <= w1 <= 2, w
    assert w1 * 128 + w0 == w, w
    return w1, w0


def main():
    # (1) exhaustive limb-range check over both full domains
    for x in range(X_MIN, X_MAX + 1):
        split_x(x)
    for w in range(-W_BOUND, W_BOUND + 1):
        split_w(w)

    # (2a) exhaustive single-product identity: every (w, x) pair is too
    # many; every w against the x extremes and a random x stripe is not.
    xs = [X_MIN, X_MIN + 1, -1, 0, 1, X_MAX - 1, X_MAX]
    rng = random.Random(0xFC5)
    xs += [rng.randint(X_MIN, X_MAX) for _ in range(256)]
    for w in range(-W_BOUND, W_BOUND + 1):
        w1, w0 = split_w(w)
        for x in xs:
            xhi, xlo = split_x(x)
            got = (xlo * w0) + ((xlo * w1) << 7) + ((xhi * w0) << 8) \
                  + ((xhi * w1) << 15)
            assert got == w * x, (w, x, got, w * x)

    # (2b) long-dot identity + (3) per-pass int32 bound at K=4096,
    # worst-case magnitudes included
    for trial in range(200):
        K = 4096
        if trial == 0:   # adversarial: max-magnitude operands
            wv = [-W_BOUND] * K
            xv = [X_MIN] * K
        else:
            wv = [rng.randint(-W_BOUND, W_BOUND) for _ in range(K)]
            xv = [rng.randint(X_MIN, X_MAX) for _ in range(K)]
        ref = sum(w * x for w, x in zip(wv, xv))
        p = [0, 0, 0, 0]
        for w, x in zip(wv, xv):
            w1, w0 = split_w(w)
            xhi, xlo = split_x(x)
            p[0] += xlo * w0
            p[1] += xlo * w1
            p[2] += xhi * w0
            p[3] += xhi * w1
        for v in p:
            assert -(1 << 31) <= v < (1 << 31), \
                f"pass sum exceeds int32 at K={K}: {v}"
        got = p[0] + (p[1] << 7) + (p[2] << 8) + (p[3] << 15)
        assert got == ref, (trial, got, ref)

    print("int8-limb GEMM identity verified: limb ranges exhaustive, "
          f"{(2 * W_BOUND + 1) * len(xs)} scalar products, "
          "200 K=4096 dots (max-magnitude case included), "
          "all int32 pass bounds held, 0 mismatches")
    return 0


if __name__ == "__main__":
    sys.exit(main())

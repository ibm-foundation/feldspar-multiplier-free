#!/usr/bin/env python3
"""D-great-3 gate 1: which fcs rate classes lower EXACTLY into GPU
hardware formats (per-VALUE representability, codebook math only).

A codebook value v = odd * 2^e (all values are exact dyadics). A
format with m explicit mantissa bits represents v exactly iff
odd < 2^(m+1) (and the exponent lands in range after per-block scale
folding — scales are per-row pow2, which fold exactly). NVFP4's E2M1
magnitude set is {1,3}*2^e over a 4-octave window (odd=1: e in
[-1,2]; odd=3: e in [-1,1]) per shared block scale, so E2M1
exactness is additionally CONDITIONAL on the realized octave spread
inside each 16-value block — the per-value census here is the
necessary condition; the realized-block census over an actual
container is the sufficient one (gate 1b, run on served artifacts).

Measured result (2026-09-05, this script, menu 0 codebooks):

  class  codes  distinct|v|  max-odd  E2M1-odds  fp8-E4M3  fp16
  C0-       97         5        1       YES        YES     YES
  C0       193         5        1       YES        YES     YES
  C1       769        11        3       YES        YES     YES
  C2      3073        20        7       no         YES     YES
  C3     12289        27        9       no         YES     YES
  C4     49153        42       15       no         YES     YES

Read-off: EVERY class's value set fits fp8 E4M3 exactly (max odd part
15 = E4M3's significand ceiling); the deep classes C0-/C0/C1 are
NVFP4-shaped ({1,3} odd parts). Value-exactness does NOT by itself
make the matmul bit-exact: products are exact small dyadics, but
accumulation must satisfy the spec's declared reduction semantics
(the v4.8 glue-sum / integer-accumulate question) — fp32-accumulate
MMA is exact only under realized-magnitude bounds, checked per
tensor.
"""
import sys
from fractions import Fraction

import numpy as np

sys.path.insert(0, "reference/v3")
from fspec3.fastenc import _codebook  # noqa: E402


def odd_exp(v):
    f = Fraction(v).limit_denominator(1 << 60)
    assert float(f) == v, v
    num, den = abs(f.numerator), f.denominator
    e = 0
    while num % 2 == 0:
        num //= 2
        e += 1
    while den % 2 == 0:
        den //= 2
        e -= 1
    assert den == 1, v
    return num, e


def main():
    for rc in ["C0-", "C0", "C1", "C2", "C3", "C4"]:
        vals, syms, n2, d0 = _codebook(rc, 0)
        flat = np.unique(np.abs(vals.ravel()))
        flat = flat[flat > 0]
        odds, exps = set(), set()
        for v in flat:
            o, e = odd_exp(float(v))
            odds.add(o)
            exps.add(e)
        print(f"{rc:4} codes={len(vals):6d} distinct|v|={len(flat):4d} "
              f"max-odd={max(odds):6d} exp-spread={max(exps)-min(exps)} "
              f"E2M1-odds={'YES' if odds <= {1, 3} else 'no'} "
              f"fp8E4M3={'YES' if max(odds) < 16 else 'no'} "
              f"bf16={'YES' if max(odds) < 256 else 'no'} "
              f"fp16={'YES' if max(odds) < 2048 else 'no'}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Codeword-for-codeword cross-check of the Rust exact-argmin encoder
(runtime/lm-rs/coded) against the reference fspec3.encode.encode_rows.

  cargo run --release --example enc_dump [N] | /usr/bin/python3 xcheck_fspec3.py

Exit 0 iff every (row exponent, per-chunk symbol) agrees. Ties are broken
by the same first-index rule on the same enumeration order, in f64 on
both sides, so agreement is expected to be exact; a mismatch is a defect
in one encoder or a floating-point tie the two summation orders resolve
differently — either way it is printed, never averaged away.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "..", "reference", "v3"))
import numpy as np                                   # noqa: E402
from fspec3.encode import encode_rows                # noqa: E402
from fspec3.codeword import ZERO                     # noqa: E402

n = bad = 0
for line in sys.stdin:
    cls, e_rs, xs, ss = line.rstrip("\n").split("\t")
    x = np.array([float(v) for v in xs.split()], dtype=np.float64)
    row = encode_rows(x[None, :], cls)[0]
    ref = []
    for o, cw in row.syms:
        if cw is ZERO:
            ref.append("Z")
        else:
            ref.append(f"{o},{cw.t},{cw.u},{''.join(str(c) for c in cw.tail)}")
    n += 1
    if int(e_rs) != row.e or ref != ss.split():
        bad += 1
        print(f"MISMATCH {cls}: rust e={e_rs} {ss} | fspec3 e={row.e} {' '.join(ref)}")
print(f"{n} vectors, {bad} mismatches ({'EXACT' if bad == 0 else 'DIFFER'})")
sys.exit(1 if bad or n == 0 else 0)

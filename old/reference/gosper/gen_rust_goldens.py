#!/usr/bin/env python3
"""Goldens for the Rust Gosper port (runtime/lm-rs/coded/src/gosper.rs),
generated from THIS engine's semantics (encode/decode/add_digit_serial),
never hand-written. TSV, one case per line:
  enc <a0> <a1> <a2> <a3> <digits LSD-first as indices>      (Hurwitz element, doubled coords)
  add <a0..a3> <b0..b3> <digits of a+b LSD-first>
  mul <u-index 0..23> <a0..a3> <digits of unit_u * a>         (units in the spec Appendix A order = UNITS_D)
"""
import os, random, sys
from fractions import Fraction as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gosper_engine import encode, add_digit_serial, qmul
random.seed(2026)
# spec Appendix A unit order (matches fcs_coded_attn::UNITS_D)
U = []
for i in range(4):
    for s in (1, -1):
        e = [F(0)] * 4; e[i] = F(s); U.append(tuple(e))
from itertools import product as ip
for sg in ip((1, -1), repeat=4):
    U.append(tuple(F(s, 2) for s in sg))

def hur(lo=-20, hi=20):
    half = random.random() < .5
    c = [F(random.randint(lo, hi)) for _ in range(4)]
    return tuple(x + F(1, 2) for x in c) if half else tuple(c)

def dbl(x): return [int(2 * v) for v in x]

out = []
for _ in range(300):
    a = hur(); out.append("enc\t" + "\t".join(map(str, dbl(a))) + "\t" + ",".join(map(str, encode(a))))
for _ in range(300):
    a, b = hur(), hur()
    s, _ = add_digit_serial(encode(a), encode(b))
    out.append("add\t" + "\t".join(map(str, dbl(a) + dbl(b))) + "\t" + ",".join(map(str, s)))
for _ in range(300):
    a = hur(); ui = random.randrange(24)
    out.append(f"mul\t{ui}\t" + "\t".join(map(str, dbl(a))) + "\t" + ",".join(map(str, encode(qmul(U[ui], a)))))
open(sys.argv[1], "w").write("\n".join(out) + "\n")
print(f"wrote {len(out)} cases to {sys.argv[1]}")

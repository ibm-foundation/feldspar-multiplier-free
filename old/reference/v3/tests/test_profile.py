"""Exact-inference profile procedures (spec v4.5 §12) — generating reference.

Regression guard for the RoPE table export bug: rope_table returns REDUCED
Python Fractions (cos(0)=Fraction(1,1)), so flattening as numerator/2^f_r
assumed den==2^f_r and wrote cos(0)=1 as 1/4096 — zeroing the identity
rotation at position 0 and scoring random nll on the 3B. The correct flatten
is float(Fraction), which honors the reduced denominator. This test pins that.
"""
import math
from fractions import Fraction

from fspec3 import profile as P


def _flatten_fixed(tab, dh, npos):
    """The FIXED export: float() of the reduced Fraction (gpu_ptq_search)."""
    out = []
    for pp in range(npos):
        for i in range(dh // 2):
            c_, s_ = tab[pp][i]
            out.append(float(c_))
            out.append(float(s_))
    return out


def _flatten_buggy(tab, dh, npos, f_r):
    """The OLD buggy export: numerator/2^f_r (assumed den==2^f_r)."""
    q = float(1 << f_r)
    out = []
    for pp in range(npos):
        for i in range(dh // 2):
            c_, s_ = tab[pp][i]
            out.append(c_.numerator / q)
            out.append(s_.numerator / q)
    return out


def test_rope_position0_is_identity():
    """Position 0: every pair is cos=1, sin=0 (the identity rotation)."""
    tab = P.rope_table(10000000, 1, 64, 4, 12)
    for i in range(32):
        c_, s_ = tab[0][i]
        assert float(c_) == 1.0, f"pair {i}: cos(0) must be 1.0, got {float(c_)}"
        assert float(s_) == 0.0, f"pair {i}: sin(0) must be 0.0, got {float(s_)}"


def test_rope_export_flatten_matches_exact_quantized():
    """The fixed flatten reproduces round(cos/sin * 2^f_r)/2^f_r everywhere."""
    theta, dh, npos, f_r = 10000000, 64, 512, 12
    tab = P.rope_table(theta, 1, dh, npos, f_r)
    flat = _flatten_fixed(tab, dh, npos)
    q = 1 << f_r
    for pp in range(npos):
        for i in range(dh // 2):
            ang = pp * theta ** (-2.0 * i / dh)
            ec = round(math.cos(ang) * q) / q
            es = round(math.sin(ang) * q) / q
            base = (pp * (dh // 2) + i) * 2
            assert abs(flat[base] - ec) <= 1.0 / q, f"cos p{pp} i{i}"
            assert abs(flat[base + 1] - es) <= 1.0 / q, f"sin p{pp} i{i}"


def test_buggy_export_would_corrupt_identity():
    """Documents the defect: numerator/2^f_r writes cos(0)=1 as 1/4096."""
    tab = P.rope_table(10000000, 1, 64, 4, 12)
    buggy = _flatten_buggy(tab, 64, 4, 12)
    assert buggy[0] == 1.0 / 4096.0     # cos(0) mangled by the reduced Fraction
    fixed = _flatten_fixed(tab, 64, 4)
    assert fixed[0] == 1.0              # the fix restores it


# --- fixed-width dyadic arithmetic (spec v4.5 §12/§13) ----------------------

def test_dy_add_cross_scale_keeps_finer_operand():
    """Dy.add must align at hi-(PREC+2), not hi-2: a fine operand added to a
    coarse one keeps its bits. The `hi-2` typo floored 0.9 to 0.75."""
    x = P.Dy(round(-0.1 * (1 << 20)), -20)     # ~ -0.1
    f = x.sub(P.Dy(x.floor_int(), 0))          # -0.1 - (-1) = 0.9
    val = f.m * 2.0 ** f.e
    assert abs(val - 0.9) < 1e-6, f"x - floor(x) should be 0.9, got {val}"


def test_pinned_exp2_accuracy():
    """The pinned base-2 exponential is correct across the range softmax
    (exp2(s-max), s-max<=0) and silu (exp2(-u)) use — to the constant width,
    ~1e-10, NOT the 15% the hi-2 add bug produced at small |x|."""
    worst = 0.0
    for xi in [-40, -5, -1, -0.5, -0.1, -0.01, -0.001, 0, 0.1, 0.5, 0.9, 3.0]:
        x = P.Dy(round(xi * (1 << 30)), -30)
        got = P.exp2(x)
        rel = abs(got.m * 2.0 ** got.e - 2.0 ** xi) / max(2.0 ** xi, 1e-300)
        worst = max(worst, rel)
    assert worst < 1e-8, f"pinned exp2 worst relative error {worst:.2e}"

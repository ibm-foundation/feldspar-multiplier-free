"""The radix-beta numeral system (spec v3.0 §2): digit extraction, the
address map A, and the activation-side butterfly ladder.

Left convention: x = d + beta*h, base powers multiply digits from the left,
so x = sum_k beta^k d_k with d_0 the finest digit (least significant, first
in every digit-string tuple used in this package).
"""
from .hurwitz import (qmul, hmul, hsub, is_hurwitz, BETA_D, BBAR_D, ZERO_D)
from .units import UNITS_D

# Digit set D, spec v3.0 §2, indexed by 2-bit code 00/01/10/11.
# delta_10 and delta_11 are unit-table indices 8 and 9 (Appendix A).
DIGITS_D = ((0, 0, 0, 0),      # 00: 0
            (2, 0, 0, 0),      # 01: 1
            (1, 1, 1, 1),      # 10: (1+i+j+k)/2
            (1, 1, 1, -1))     # 11: (1+i+j-k)/2
assert DIGITS_D[2] == UNITS_D[8] and DIGITS_D[3] == UNITS_D[9]

# Termination guard: string length grows as log_sqrt2 |x| + O(1); 27 digits
# covers coordinate magnitude 500 (G1 gate note). 64 is generous for any
# operand this package handles; hitting it is a bug, not an input problem.
MAX_DIGITS = 64


def extract_digit(a):
    """Return (code, h) with a = d_code + beta*h, h in H.

    D is a complete residue system for H/betaH (G1), so exactly one digit
    admits an integral quotient; we assert that uniqueness on every call.
    """
    found = None
    for code, d in enumerate(DIGITS_D):
        m = qmul(BBAR_D, hsub(a, d))     # 4*(beta^-1 (x-d)) in doubled coords
        if m[0] % 4 or m[1] % 4 or m[2] % 4 or m[3] % 4:
            continue
        h = (m[0] // 4, m[1] // 4, m[2] // 4, m[3] // 4)
        if is_hurwitz(h):
            assert found is None, f"digit not unique for {a}"
            found = (code, h)
    assert found is not None, f"no digit for {a} — not in H?"
    return found


def address(a):
    """Greedy expansion A(x): tuple of digit codes, finest first (spec §3).

    This is the canonical positional address for sort/trie/bound purposes;
    it MAY be computed on demand and is never part of the serialized stream.
    """
    codes = []
    while a != ZERO_D:
        code, a = extract_digit(a)
        codes.append(code)
        assert len(codes) <= MAX_DIGITS, "greedy expansion did not terminate"
    return tuple(codes)


def value_from_address(codes):
    """Inverse of address(): sum_k beta^k d_{codes[k]} by left-convention Horner."""
    acc = ZERO_D
    for code in reversed(codes):
        acc = tuple(x + y for x, y in zip(DIGITS_D[code], hmul(BETA_D, acc)))
    return acc


def bbar_butterfly(y):
    """One ladder level on an activation block: bbar*y = (-1+i)*y.

    Two adds and two subtracts on coordinate pairs (spec §2, "the
    butterfly"); y is a plain integer (or float) 4-sequence, NOT doubled.
    """
    y0, y1, y2, y3 = y
    return (-(y0 + y1), y0 - y1, -(y2 + y3), y2 - y3)


def ladder(x, depth):
    """Ladder levels x^(m) = bbar^m x for m = 0..depth inclusive (spec §8)."""
    levels = [tuple(x)]
    for _ in range(depth):
        levels.append(bbar_butterfly(levels[-1]))
    return levels

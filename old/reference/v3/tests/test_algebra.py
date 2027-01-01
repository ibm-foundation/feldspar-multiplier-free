"""Algebraic identities the datapath rests on (spec v3.0 §2, §8)."""
import random

from fspec3 import (BETA_D, BBAR_D, qmul, hmul, hconj, nrd, hadd,
                    DIGITS_D, extract_digit, bbar_butterfly, ladder,
                    UNITS_D)
from fspec3.hurwitz import ZERO_D


def test_beta_constants():
    assert nrd(BETA_D) == 2
    assert hconj(BETA_D) == BBAR_D
    assert hmul(BETA_D, BETA_D) == (0, 4, 0, 0)     # beta^2 = 2i


def _rand_h(rng, mag=100):
    par = rng.choice((0, 1))
    return tuple(2 * rng.randint(-mag, mag) + par for _ in range(4))


def test_butterfly_is_bbar_multiplication():
    rng = random.Random(1)
    for _ in range(200):
        y = tuple(rng.randint(-1000, 1000) for _ in range(4))
        assert bbar_butterfly(y) == qmul((-1, 1, 0, 0), y)


def test_adjoint_identity():
    """<beta^k c, x> = <c, bbar^k x>: weight-side base powers move to the
    activation ladder (spec §2). Doubled weight coords make both sides
    2*<.,.>, exactly comparable in ints."""
    rng = random.Random(2)
    for _ in range(100):
        c = _rand_h(rng)
        x = tuple(rng.randint(-1000, 1000) for _ in range(4))
        depth = rng.randint(0, 6)
        lad = ladder(x, depth)
        bc = c
        for _ in range(depth):
            bc = hmul(BETA_D, bc)
        lhs = sum(p * q for p, q in zip(bc, x))
        rhs = sum(p * q for p, q in zip(c, lad[depth]))
        assert lhs == rhs


def test_digit_unique_and_recomposes():
    rng = random.Random(3)
    for _ in range(300):
        a = _rand_h(rng)
        code, h = extract_digit(a)      # asserts uniqueness internally
        assert hadd(DIGITS_D[code], hmul(BETA_D, h)) == a


def test_digit_codes_match_unit_table():
    assert DIGITS_D[0] == ZERO_D
    assert DIGITS_D[1] == (2, 0, 0, 0)
    assert DIGITS_D[2] == UNITS_D[8]
    assert DIGITS_D[3] == UNITS_D[9]

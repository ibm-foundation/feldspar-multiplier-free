"""Codeword form and the §6 rate table, asserted against the spec."""
import random
from itertools import product

from fspec3 import (CLASSES, Codeword, ZERO, code_count, bits_per_weight,
                    fixed_bits_per_weight, enumerate_codebook, value_d,
                    hmul, hadd, BETA_D)
from fspec3.units import UNITS_D
from fspec3.numeral import DIGITS_D
from fspec3.hurwitz import ZERO_D


def test_code_counts():
    assert code_count(CLASSES["C0-"]) == 97
    assert code_count(CLASSES["C0"]) == 193
    assert code_count(CLASSES["C1"]) == 769
    assert code_count(CLASSES["C2"]) == 3073
    assert code_count(CLASSES["C1g"]) == 193   # per-chunk free symbols
    assert code_count(CLASSES["C2g"]) == 769


def test_rate_table_matches_spec():
    table = {"C0-": (1.65, 1.75), "C0": (1.90, 2.00), "C1g": (2.15, 2.25),
             "C1": (2.40, 2.50), "C2g": (2.65, 2.75), "C2": (2.90, 3.00)}
    for name, (bpw, fixed) in table.items():
        rc = CLASSES[name]
        assert round(bits_per_weight(rc), 2) == bpw, name
        assert fixed_bits_per_weight(rc) == fixed, name


def test_c0_codebook_distinct():
    vals, syms = enumerate_codebook(CLASSES["C0"])
    assert len(syms) == 193
    seen = {tuple(v) for v in vals}
    assert len(seen) == 193            # 8 distinct radial shells x 24 dirs


def _direct_value(t, u, tail):
    """V = beta^t (beta^T u + sum beta^k d_k), computed the long way."""
    T = len(tail)
    acc = UNITS_D[u]
    for _ in range(T):
        acc = hmul(BETA_D, acc)
    for k, code in enumerate(tail):
        term = DIGITS_D[code]
        for _ in range(k):
            term = hmul(BETA_D, term)
        acc = hadd(acc, term)
    for _ in range(t):
        acc = hmul(BETA_D, acc)
    return acc


def test_value_map_against_direct_formula():
    rng = random.Random(7)
    for _ in range(200):
        t = rng.randint(0, 1)
        u = rng.randint(0, 23)
        tail = tuple(rng.randint(0, 3) for _ in range(rng.randint(0, 3)))
        assert value_d(Codeword(t, u, tail)) == _direct_value(t, u, tail)


def test_truncation_drops_finest_contributions():
    rng = random.Random(8)
    for _ in range(100):
        t = rng.randint(0, 1)
        u = rng.randint(0, 23)
        tail = tuple(rng.randint(0, 3) for _ in range(2))
        for m in range(3):
            kept = tuple(0 if k < m else c for k, c in enumerate(tail))
            assert value_d(Codeword(t, u, tail), drop=m) == \
                _direct_value(t, u, kept)


def test_zero_symbol():
    assert value_d(ZERO) == ZERO_D

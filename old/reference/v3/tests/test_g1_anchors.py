"""Re-verification of the G1 gate anchors (gate note 2026-08-09) against
this implementation: invariant-ball census, exact round-trips, and the
unit expansion length multiset. These are anchors, not the proof — the
proof is the exhaustive cycle search recorded in the gate note.
"""
import random
from collections import Counter
from itertools import product

from fspec3 import (UNITS_D, address, value_from_address, is_hurwitz, nrd)


def _ball(nmax):
    """All x in H with Nrd(x) <= nmax, via doubled coords."""
    lim = int((4 * nmax) ** 0.5)
    out = []
    for a in product(range(-lim, lim + 1), repeat=4):
        if is_hurwitz(a) and sum(c * c for c in a) <= 4 * nmax:
            out.append(a)
    return out


def test_invariant_ball_census():
    ball = _ball(8)
    assert len(ball) == 625            # sanity anchor printed by g1 scripts
    for a in ball:
        codes = _rt(a)                 # terminates (guarded) and round-trips


def _rt(a):
    codes = address(a)
    assert value_from_address(codes) == a
    return codes


def test_random_roundtrips_exact():
    rng = random.Random(20260809)
    for _ in range(500):
        par = rng.choice((0, 1))
        a = tuple(2 * rng.randint(-500, 500) + par for _ in range(4))
        codes = _rt(a)
        assert len(codes) <= 27        # gate note: max 27 at coord mag 500


def test_unit_expansion_length_multiset():
    lengths = Counter(len(address(u)) for u in UNITS_D)
    assert lengths == {1: 3, 2: 6, 3: 7, 4: 1, 5: 4, 6: 2, 7: 1}
    # heads are not size-uniform as digit strings -> symbolic 5-bit head in
    # the stream, positional address on demand (spec §3)

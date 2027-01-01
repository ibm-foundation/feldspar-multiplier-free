"""Canonical unit table, spec v3.0 Appendix A.

Indices 0-7: +-1, +-i, +-j, +-k in the order 1, -1, i, -i, j, -j, k, -k.
Indices 8-23: (1/2)(+-1 +-i +-j +-k) in lexicographic sign order
(++++), (+++-), ..., (----).  delta_10 = index 8, delta_11 = index 9.
Doubled coordinates throughout.
"""
from itertools import product

_AXES = []
for c in range(4):
    for s in (2, -2):
        v = [0, 0, 0, 0]
        v[c] = s
        _AXES.append(tuple(v))

_HALF = [tuple(s) for s in product((1, -1), repeat=4)]

UNITS_D = tuple(_AXES + _HALF)
assert len(UNITS_D) == 24
assert UNITS_D[8] == (1, 1, 1, 1) and UNITS_D[9] == (1, 1, 1, -1)

_INDEX = {u: idx for idx, u in enumerate(UNITS_D)}


def unit_index(a):
    """Index of a doubled tuple in the canonical table, or None."""
    return _INDEX.get(tuple(a))

"""Chunk codeword form (spec v3.0 §3).

A codeword is ZERO or (t, u, d_{T-1}...d_0): twist t in {0,1}, head unit u
(index into the canonical 24-unit table), and T tail digit codes stored
finest-first in `tail` (tail[0] = d_0 = the finest digit).

    V(t,u,d) = beta^t ( beta^T u + sum_{k=0}^{T-1} beta^k d_k )  in H.

The head is symbolic (5-bit unit index); the positional address is the
greedy expansion of the value, computed on demand (numeral.address).
"""
from dataclasses import dataclass

from .hurwitz import hmul, hadd, BETA_D, ZERO_D
from .units import UNITS_D
from .numeral import DIGITS_D, address

ZERO = None  # the reserved ZERO symbol; a codeword is `ZERO` or a Codeword


@dataclass(frozen=True)
class Codeword:
    t: int                 # twist, 0 or 1
    u: int                 # unit index, 0..23 (Appendix A order)
    tail: tuple = ()       # T digit codes, finest first

    def __post_init__(self):
        assert self.t in (0, 1)
        assert 0 <= self.u < 24
        assert all(c in (0, 1, 2, 3) for c in self.tail)


def value_d(cw, drop=0):
    """Doubled-coordinate value of a codeword; ZERO -> 0.

    drop=m evaluates the suffix-truncated word (the m finest tail digits
    removed, spec §6): dropped digits contribute nothing, surviving symbols
    keep their positions — truncation never re-encodes.
    """
    if cw is ZERO:
        return ZERO_D
    acc = UNITS_D[cw.u]
    for k in range(len(cw.tail) - 1, -1, -1):
        acc = hmul(BETA_D, acc)
        if k >= drop:
            acc = hadd(acc, DIGITS_D[cw.tail[k]])
    for _ in range(cw.t):
        acc = hmul(BETA_D, acc)
    return acc


def value_f(cw, drop=0):
    """Float 4-vector value (true, un-doubled coordinates).

    A ternary-profile chunk (ternary.TritChunk) carries its own plane
    ladder: `drop` removes its m finest planes, same prefix semantics."""
    if cw is not ZERO and not isinstance(cw, Codeword):
        return cw.value_f(drop)
    a = value_d(cw, drop)
    return (a[0] / 2.0, a[1] / 2.0, a[2] / 2.0, a[3] / 2.0)


def codeword_address(cw):
    """The address map A applied to the codeword's value (spec §3)."""
    return address(value_d(cw))

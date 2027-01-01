"""Rate classes (spec v3.0 §6) and support-class menus (§7).

The octave is a per-chunk 2-bit symbol drawn from the row's 4-octave menu
anchored at the row exponent e: we store octave o in {0..3} per chunk, and
the denotation of a stored chunk is 2^(e+o) V. Normative in spec v4.4 §4
(landed there from implementation reading R1, which spec/registry.md had
carried since v3.0 — the §6 code counts, e.g. C0 = 193 = 48 two-shell
points x 4 octaves + ZERO, only close under this reading). v4.4 §4 also
gives the canonical scale split: encoders SHOULD emit min live o = 0.
"""
import math
from dataclasses import dataclass

N_OCTAVES = 4          # default octave menu of the tensor class (§5)


@dataclass(frozen=True)
class RateClass:
    name: str
    twist_free: bool    # twist menu: t fixed to 0, or free (§6)
    T: int              # tail length
    glue: bool          # E8 glue on chunk pairs (2m, 2m+1)
    # Ternary tensor-class profile (ternary.py; design note
    # docs/feldspar-ternary-profile-design-v0_1.md): family "ternary"
    # classes are depth-d NAF trit planes; twist/tail/glue do not apply
    # and are pinned False/0/False. Hurwitz classes leave the defaults.
    family: str = "hurwitz"
    depth: int = 0

    @property
    def ternary(self):
        return self.family == "ternary"


CLASSES = {
    "C0-": RateClass("C0-", False, 0, False),
    "C0":  RateClass("C0",  True,  0, False),
    "C1g": RateClass("C1g", True,  1, True),
    "C1":  RateClass("C1",  True,  1, False),
    "C2g": RateClass("C2g", True,  2, True),
    "C2":  RateClass("C2",  True,  2, False),
    # v4.1: the ladder extended upward per §6 ("classes extend upward by
    # appending digits"); ids 6..9 appended so every earlier stream's
    # class byte is unchanged.
    "C3g": RateClass("C3g", True,  3, True),
    "C3":  RateClass("C3",  True,  3, False),
    "C4g": RateClass("C4g", True,  4, True),
    "C4":  RateClass("C4",  True,  4, False),
    # Ternary tensor-class profile (proposal v0.1, 2026-08-19): ids 10, 11
    # appended per the v4.1 precedent. T1 = plain ternary (one sign/base
    # plane), T2 = one half-pitch refinement plane appended. Per-row class
    # byte (R4) = per-row depth class = the rate-matching axis.
    "T1":  RateClass("T1", False, 0, False, family="ternary", depth=1),
    "T2":  RateClass("T2", False, 0, False, family="ternary", depth=2),
}
CLASS_IDS = {name: i for i, name in enumerate(CLASSES)}  # serialization ids
HURWITZ_CLASSES = [n for n, rc in CLASSES.items() if not rc.ternary]
TERNARY_CLASSES = [n for n, rc in CLASSES.items() if rc.ternary]


def _free_tail(rc):
    """Tail digits carried per chunk (the glued finest digit is shared)."""
    return rc.T - (1 if rc.glue else 0)


def code_count(rc, n_units=24):
    """Per-chunk code count including ZERO and the octave menu (§6 counts).

    For glue classes this counts the per-chunk free symbols only; the
    shared glue digit is accounted separately in bits_per_weight.
    Ternary classes: the 4-fold product of the depth-d NAF value set.
    """
    if rc.ternary:
        from .ternary import naf_value_count
        return naf_value_count(rc.depth) ** 4
    twists = 2 if rc.twist_free else 1
    return twists * n_units * N_OCTAVES * (4 ** _free_tail(rc)) + 1


def bits_per_weight(rc, n_units=24):
    """log2 code count per chunk over 4 weights, plus half the 2-bit glue
    digit per chunk where glue is on (serialized once per pair).
    Ternary: log2 of the per-weight NAF value set (enumerative figure)."""
    bits = math.log2(code_count(rc, n_units))
    if rc.glue:
        bits += 1.0
    return bits / 4.0


def fixed_bits_per_weight(rc, n_units=24):
    """Serialized fixed-width fallback figure (§6, parenthesized column).
    Ternary: the plane payload, 1.6 bits per weight per plane."""
    if rc.ternary:
        from .ternary import payload_bits_per_weight
        return payload_bits_per_weight(rc.depth)
    bits = math.ceil(math.log2(code_count(rc, n_units)))
    if rc.glue:
        bits += 1.0
    return bits / 4.0


# Support classes (§7): a menu is a sub-menu of the Appendix A unit table
# plus a ZERO policy. Encoders MUST NOT delete individual codewords outside
# menu structure. id -> (name, unit index tuple, zero allowed).
MENUS = {
    0: ("full24+zero", tuple(range(24)), True),
    1: ("full24",      tuple(range(24)), False),
    2: ("cross8+zero", tuple(range(8)),  True),
    3: ("cross8",      tuple(range(8)),  False),
}

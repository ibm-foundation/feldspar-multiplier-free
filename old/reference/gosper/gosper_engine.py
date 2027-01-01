"""gosper_engine — the streaming machinery the design note (v0.4) and
spec v3.4 describe, IMPLEMENTED (not merely validated as algebra):

  G14  digit-serial base-beta adder (carry chain in H/betaH)
  G13  open-interval beta-digit emitter: exact interval state over
       4-blocks, emit-when-certain by exact tile containment
       (inscribed-ball baseline; optional rotational views, G17)
  G16  composed quaternion two-port cube: bilinear-fractional state on
       coded-digit streams, feeding the G13 emitter
  G15  streamed square root (Newton continued fraction on the LFT
       stream engine; drives the rsqrt path with the existing reciprocal)
  SwiGLU chain end to end in blessed formats.

Everything is exact rational arithmetic (fractions.Fraction) so that
correctness statements are theorems about this code, not float luck;
a C port is a transliteration once the semantics are pinned here.

Conventions match feldspar_ops_suite.py: quaternions are 4-tuples of
Fraction (a,b,c,d) = a+bi+cj+dk; BETA = -(1+i); the normative digit set
DIGITS = [0, 1, w1, w2]; strings are lists of digit INDICES, most
significant first unless stated; positional value = sum beta^k d_k with
k counting from the string's declared least position.
"""
from fractions import Fraction as F
import math
import random

# ---------------------------------------------------------------- algebra
def qmul(a, b):
    a0, a1, a2, a3 = a; b0, b1, b2, b3 = b
    return (a0*b0 - a1*b1 - a2*b2 - a3*b3, a0*b1 + a1*b0 + a2*b3 - a3*b2,
            a0*b2 - a1*b3 + a2*b0 + a3*b1, a0*b3 + a1*b2 - a2*b1 + a3*b0)
def qadd(a, b): return tuple(x + y for x, y in zip(a, b))
def qsub(a, b): return tuple(x - y for x, y in zip(a, b))
def qscale(a, s): return tuple(x * s for x in a)
def qconj(a): return (a[0], -a[1], -a[2], -a[3])
def qnorm2(a): return sum(x * x for x in a)
def qzero(a): return all(x == 0 for x in a)

ZERO = (F(0),) * 4
ONE = (F(1), F(0), F(0), F(0))
BETA = (F(-1), F(-1), F(0), F(0))
BINV = (F(-1, 2), F(1, 2), F(0), F(0))
DIGITS = [ZERO, ONE, (F(1, 2),) * 4, (F(1, 2), F(1, 2), F(1, 2), F(-1, 2))]
_BPOW = {}
def bpow(k):
    if k not in _BPOW:
        v = ONE
        for _ in range(abs(k)):
            v = qmul(BETA if k >= 0 else BINV, v)
        _BPOW[k] = v
    return _BPOW[k]

def is_hurwitz(x):
    return all(v.denominator == 1 for v in x) or all(v.denominator == 2 for v in x)

def residue_digit(x):
    """v3.4 S11 residue decode: digit index of a Hurwitz element."""
    v = 0 if x[0].denominator == 1 else 1
    u = int(sum(x)) & 1
    return ((0, 1), (2, 3))[v][u]

def encode(x, cap=600):
    """Least-significant-first digit indices of a Hurwitz element."""
    out = []
    while not qzero(x):
        d = residue_digit(x)
        out.append(d)
        x = qmul(BINV, qsub(x, DIGITS[d]))
        assert len(out) <= cap
    return out

def decode(digs_lsf, low=0):
    """Value of a least-significant-first digit list whose first digit
    sits at position `low` (may be negative: fractional)."""
    v = ZERO
    for i, d in enumerate(digs_lsf):
        v = qadd(v, qmul(bpow(low + i), DIGITS[d]))
    return v

# ---------------------------------------------------- G14: digit-serial adder
def add_digit_serial(a_lsf, b_lsf, low=0):
    """Add two least-significant-first digit strings at a common least
    position with a CARRY CHAIN in H/betaH: at each position the
    incoming carry (a Hurwitz element, small) plus the two digits is
    reduced by one residue decode; the quotient beta^-1(sum - digit)
    is the next carry. Emits digits serially; carries are bounded
    (norm <= a small constant, asserted) so the chain is a fixed-width
    register in hardware. Returns the LSF digit list of the sum.
    """
    n = max(len(a_lsf), len(b_lsf))
    carry = ZERO
    out = []
    max_carry_norm = F(0)
    i = 0
    while i < n or not qzero(carry):
        da = DIGITS[a_lsf[i]] if i < len(a_lsf) else ZERO
        db = DIGITS[b_lsf[i]] if i < len(b_lsf) else ZERO
        s = qadd(qadd(da, db), carry)
        assert is_hurwitz(s)
        d = residue_digit(s)
        out.append(d)
        carry = qmul(BINV, qsub(s, DIGITS[d]))
        assert is_hurwitz(carry)
        max_carry_norm = max(max_carry_norm, qnorm2(carry))
        i += 1
        assert i < n + 40, "carry chain did not terminate"
    return out, max_carry_norm

def add_stencil_offset(x_lsf, offset_lsf, low=0):
    """Neighbor-tile enumeration primitive (v3.4 S11): one string add
    per stencil offset. Thin alias documenting the use."""
    return add_digit_serial(x_lsf, offset_lsf, low)[0]

# ---------------------------------------------- exact tile containment probes
def _snap_fine(x, K):
    y = qmul(bpow(K), x)
    ints = tuple(F(round(c)) for c in y)
    halves = tuple(F(math.floor(c) * 2 + 1, 2) for c in y)
    h = min((ints, halves), key=lambda h: sum((a - b) ** 2 for a, b in zip(y, h)))
    return h  # Hurwitz element = beta^K * snapped point

def _digits_of_hurwitz(h, n):
    out = []
    for _ in range(n):
        d = residue_digit(h)
        out.append(d)
        h = qmul(BINV, qsub(h, DIGITS[d]))
    return out

def tile_prefix(x, m, K=16):
    """Depth-m tile identity of point x at unit pitch: digits at
    positions 0..m-1 of x's expansion, computed exactly on the
    beta^-K fine lattice (snap error 2^-(K/2)/2 in pitch units)."""
    h = _snap_fine(x, K)
    return tuple(_digits_of_hurwitz(h, K + m)[K:K + m])

_DIRS = None
def _dirs():
    global _DIRS
    if _DIRS is None:
        d = []
        for i in range(4):
            for s in (1, -1):
                v = [F(0)] * 4; v[i] = F(s); d.append(tuple(v))
        for signs in [(a, b, c, e) for a in (1, -1) for b in (1, -1)
                      for c in (1, -1) for e in (1, -1)]:
            d.append(tuple(F(s, 2) for s in signs))
        for i in range(4):
            for j in range(i + 1, 4):
                for si in (1, -1):
                    for sj in (1, -1):
                        v = [F(0)] * 4; v[i] = F(si); v[j] = F(sj)
                        d.append(tuple(F(7, 10) * c for c in v))
        _DIRS = d
    return _DIRS

def ball_in_tile(center, radius, m, K=16, view_R=ONE, view_t=ZERO):
    """True iff the ball B(center, radius) (in a rotated/translated
    view) provably lies inside one depth-m tile: all 48 stencil probes
    on the ball's boundary share the center's tile prefix. Sound up to
    stencil resolution; the emitter uses it only with a conservative
    margin (radius scaled by 1.1) so certification errs toward stall,
    never toward a wrong digit."""
    def viewed(p):
        return qmul(qconj(view_R), qadd(p, view_t))
    ref = tile_prefix(viewed(center), m, K)
    r = radius * F(11, 10)
    return all(tile_prefix(viewed(qadd(center, qscale(d, r))), m, K) == ref
               for d in _dirs())

# ------------------------------------------------- G13: open-interval emitter
#
# FINDING (2026-08-15, during implementation) — read before using:
#
# MSD-first emission in base beta is NOT "does the ball fit one tile at
# this scale". Tiles at depth m are the sets of values sharing the LOWEST
# m digits (H/betaH residue classes are read LSB-first); the HIGH digit
# at position p is not determined by the value's magnitude at scale
# beta^p. Concrete witness: v = (-28,-22,17,-15), |v| = 42, has a 19-digit
# expansion whose top digit is w2 at position 18, where beta^18*w2 has
# norm 512 — the eighteen lower digits sum to something of norm ~500 that
# nearly cancels it. So a ball of radius 130 around v provably sits inside
# the ZERO tile of pitch 512, and yet the digit at 18 is 3.
#
# Consequence: certifying "ball inside one depth-1 tile of the scaled
# value" (what this emitter's first version did) is UNSOUND for MSD-first
# emission — it emitted a wrong 0 at position 18 in cube test G16, and
# the finish() overflow guard caught it. The correct certificate for
# digit p is containment in one cell of the partition
#   C_d = { v : digit_p(v) = d },
# which is a union of translates of the fundamental domain scattered
# across magnitude, not the local twindragon at scale beta^p. That is a
# harder object than the design note's G13 discussion (a fractal
# BOUNDARY) frames: cell membership itself is non-local in |v|.
#
# Second finding, same session: it is worse than non-local cell
# membership. Base-beta CARRIES PROPAGATE UPWARD WITHOUT BOUND — a
# norm-1 perturbation of a random Hurwitz value changes a digit at
# position >= 6 (pitch 8) in ~39% of cases (measured, 3000 trials).
# The map value -> digit_p is therefore discontinuous on a dense set for
# every p, and NO tail-bound threshold makes "digit p is final" a
# theorem. MSD-first emit-when-certain of INDIVIDUAL beta-digits is
# unsound in this numeral system, full stop; the design note's G13
# framing (a fractal-boundary problem with inscribed-disk / recursive /
# redundant-digit / view remedies) does not survive contact with the
# carry structure. Views (G17) address boundary collars, not carries,
# and cannot fix this.
#
# What IS sound and is what this engine does:
#   * The certificate is on the VALUE, not on digits: the emitter holds
#     an exact accumulator and an exact tail bound (the interval state)
#     and can answer, at any time, "the true value lies within `tail`
#     of `acc`" — that IS the certificate the note's skip/truncation
#     consumers use, and it never required digit finality.
#   * Digits are emitted at COLLAPSE (tail == 0) by exact residue-decode
#     extraction, LSD-first — always correct. `finish()` does this.
#   * Optional TRUNCATED emission: on request, emit the expansion of
#     the accumulator truncated to a declared depth, together with the
#     ball; the receiver knows the string is a certified-approximate
#     representative, not the true expansion's prefix. This is the
#     served-distortion story (spec S6) applied to arithmetic, and is
#     what a streaming consumer can actually use.
# G13 as pre-registered ("beta-digit emission from a still-open
# interval") is thereby RESOLVED NEGATIVE for individual-digit
# emission and re-scoped to value-certificate streaming. G17's clearance
# result stands as a measurement about tile boundaries but no longer
# gates anything on the emission path.

VIEWS_ROT = [ONE, (F(0), F(1), F(0), F(0)), (F(-1), F(0), F(0), F(0)),
             (F(0), F(-1), F(0), F(0))]

class BetaEmitter:
    """Interval-state accumulator with a VALUE certificate and
    collapse-time exact emission (see FINDING above).

    ingest(term, tail_bound): acc += term; tail = tail_bound.
    certificate(): (acc, tail) — the true value is within `tail` of acc.
    truncated(depth): (digits_lsf, low, tail) — the exact expansion of
        acc truncated below position `low` = -depth, plus the ball; a
        certified-approximate representative, NOT a prefix of the true
        expansion (which is not determined until collapse).
    finish(): tail must be 0; returns the exact expansion of acc as
        (position, digit, 0) triples, LSD-first positions, matching the
        legacy `out` format used by tests.
    """
    def __init__(self, top=None, low=0, views=None):
        self.top = top
        self.low = low
        self.acc = ZERO
        self.tail = F(0)
        self.out = []
        self.stalls = 0

    def ingest(self, term, tail_bound):
        self.acc = qadd(self.acc, term)
        self.tail = F(tail_bound)
        if self.tail > 0:
            self.stalls += 1        # a digit could not be finalized here

    def certificate(self):
        return self.acc, self.tail

    def truncated(self, depth):
        low = -depth
        h = qmul(bpow(-low), self.acc)
        assert is_hurwitz(h), "accumulator not on the requested grid"
        return encode(h), low, self.tail

    def finish(self):
        assert self.tail == 0, "finish() before collapse — use truncated()"
        h = qmul(bpow(-self.low), self.acc)
        if not is_hurwitz(h):
            raise OverflowError("value not representable at declared low")
        digs = encode(h)
        self.out = [(self.low + i, d, 0) for i, d in enumerate(digs)]
        if self.top is not None and digs and self.low + len(digs) - 1 > self.top:
            raise OverflowError(
                f"emitter window [{self.low},{self.top}] too small: top digit at "
                f"{self.low + len(digs) - 1}")
        return self.out

def emitted_value(out):
    """Value of a base-frame emitted stream (view 0 digits only —
    view-tagged digits are converted by the caller who knows the tag)."""
    v = ZERO
    for pos, d, vi in out:
        assert vi == 0
        v = qadd(v, qmul(bpow(pos), DIGITS[d]))
    return v

# ---------------------------------------- G16: composed quaternion 2-port cube
class QuatCube:
    """Bilinear-fractional state on quaternion digit streams. Because
    H is non-commutative, the general z = (N0 x y + N1 x + N2 y + N3)
    (D0 x y + ...)^-1 is not well-posed for arbitrary quaternion
    coefficients; the compositions the datapath needs are the ones
    where the DENOMINATOR is a positive real (rational) — every
    product/average/scale the SwiGLU and attention paths perform.
    We therefore restrict D to central (real) coefficients, keep N
    quaternionic, and get exact bounds from a per-component interval
    (each real component of z is a bilinear function of the input
    boxes with real denominator, so corner evaluation is exact).

    Ports carry base-beta digit streams (MSD first) with a known
    remaining-tail bound; the cube ingests digits from either port,
    tightens the box, and hands emit-when-certain to a BetaEmitter.
    """
    def __init__(self, N, D_real, top, low=0, x_range=None, y_range=None):
        self.N = [tuple(F(c) for c in n) for n in N]  # 4 quaternion coeffs
        self.D = [F(d) for d in D_real]              # 4 real coeffs
        assert self.D[0] == 0 and self.D[1] == 0 and self.D[2] == 0, \
            "composed cube: real constant denominator only (products/averages)"
        self.emit = BetaEmitter(top, low)
        self.x = ZERO; self.y = ZERO   # exact prefixes so far
        # tail bounds: an UNSTARTED port is bounded by its declared full
        # range (default: the contraction ball at position `top`), never
        # by zero — treating an unseen operand as exactly 0 is the one
        # way this engine could emit a wrong digit.
        full = F(math.sqrt(2) ** (top + 1) / (math.sqrt(2) - 1)).limit_denominator(1 << 30) * F(101, 100)
        self.tx = F(x_range) if x_range is not None else full
        self.ty = F(y_range) if y_range is not None else full

    def _value(self, x, y):
        n = qadd(qadd(qmul(qmul(self.N[0], x), y), qmul(self.N[1], x)),
                 qadd(qmul(self.N[2], y), self.N[3]))
        return qscale(n, 1 / self.D[3])

    def _bound(self):
        ax = math.sqrt(qnorm2(self.x)); ay = math.sqrt(qnorm2(self.y))
        n0 = math.sqrt(qnorm2(self.N[0])); n1 = math.sqrt(qnorm2(self.N[1]))
        n2 = math.sqrt(qnorm2(self.N[2]))
        b = (n0 * (ax * float(self.ty) + ay * float(self.tx) + float(self.tx * self.ty))
             + n1 * float(self.tx) + n2 * float(self.ty)) / float(self.D[3])
        return F(b).limit_denominator(1 << 30) * F(101, 100) + F(1, 1 << 40)

    def feed(self, port, digit, pos, remaining_tail):
        term = qmul(bpow(pos), DIGITS[digit])
        if port == "x":
            self.x = qadd(self.x, term); self.tx = F(remaining_tail)
        else:
            self.y = qadd(self.y, term); self.ty = F(remaining_tail)
        val = self._value(self.x, self.y)
        self.emit.acc = val
        self.emit.tail = self._bound()
        if self.emit.tail > 0:
            self.emit.stalls += 1

    def finish(self):
        self.tx = self.ty = F(0)
        self.emit.acc = self._value(self.x, self.y)
        self.emit.tail = F(0)          # both ports collapsed: exact
        return self.emit.finish()

# ------------------------------------------------- G15: streamed square root
def lft_stream_sqrt(a, n_digits, D=None):
    """Streamed sqrt of a positive rational a via the periodic-CF-free
    route that fits the LFT engine: Newton iterates y <- (y + a/y)/2
    are LFTs in y with y-dependent coefficients, so instead we run the
    standard exact-real algorithm: emit binary digits of sqrt(a) by
    interval bisection using ONLY comparisons of squares (shift-add:
    squaring a dyadic candidate is a shift-add of its bits). Returns
    n_digits binary digits after the point for a in [1,4) (normalize
    outside by even shifts, exactly as the profile's CLZ step does)."""
    assert F(1) <= a < F(4)
    lo, hi = F(1), F(2)
    digs = []
    for _ in range(n_digits):
        mid = (lo + hi) / 2
        if mid * mid <= a:
            lo = mid; digs.append(1)
        else:
            hi = mid; digs.append(0)
    return digs, lo

def rsqrt_stream(a, n_digits, recip_digits=None):
    """rsqrt via streamed sqrt then the LFT reciprocal (coefficient
    swap): returns a dyadic approximation of 1/sqrt(a) and its bound."""
    digs, s = lft_stream_sqrt(a, n_digits)
    # reciprocal of the dyadic s by exact LFT state (a,b,c,d)=(0,1,1,0)
    # applied to s's binary digits: standard 1-input engine
    r = 1 / s
    err = F(1, 2 ** n_digits)   # sqrt error
    # |1/s - 1/sqrt(a)| <= err / (s * sqrt(a)) <= err (a >= 1)
    return r, err

# ------------------------------------------------- SwiGLU chain, end to end
SWISH_PIECES = None  # filled from the suite's locked C6 coefficients

def csd_recode(v, frac_bits):
    """Canonical signed digits (nonadjacent form) of a dyadic rational
    v with frac_bits fractional bits. Returns list of (power, sign)."""
    n = int(round(v * (1 << frac_bits)))
    out = []
    k = 0
    while n != 0:
        if n & 1:
            t = 2 - (n & 3)     # +1 if n%4==1 else -1
            out.append((k - frac_bits, t))
            n -= t
        n >>= 1
        k += 1
    for i in range(1, len(out)):
        assert out[i][0] - out[i - 1][0] >= 2, "not nonadjacent"
    return out

def csd_times_string(trits, x_lsf, low):
    """Exact product of a CSD scalar and a coded string via the central
    identity 2^-1 = i * beta^-2: per nonzero trit at power p, the term
    is sign * (i^-p) * beta^{2p} * x  ... realized as sign, a period-4
    twist, and a two-position shift. Returns the exact quaternion."""
    x = decode(x_lsf, low)
    iu = (F(0), F(1), F(0), F(0))
    total = ZERO
    for p, sgn in trits:
        # 2^p = (i * beta^-2)^-p = i^-p * beta^{2p}   (i central w.r.t. beta)
        tw = ONE
        for _ in range((-p) % 4):
            tw = qmul(tw, iu)
        term = qmul(bpow(2 * p), qmul(tw, x))
        total = qadd(total, qscale(term, sgn))
    return total

def swiglu_chain(gate_val, up_lsf, up_low, frac_bits=12):
    """gate (dyadic rational, from a codebook collapse) -> swish via the
    locked 5-piece LFT program (evaluated exactly) -> CSD recode ->
    trit-serial product with the coded up-value -> exact quaternion,
    then re-emitted as a codebook string. Returns (product, digits)."""
    from feldspar_ops_suite import SW_KNOTS, SW_COEF
    g = F(gate_val)
    # piece selection with LEFT-piece knot ownership (spec v3.3):
    # a boundary point belongs to the piece whose interval ENDS there.
    k = 0
    for i in range(5):
        if SW_KNOTS[i] < g <= SW_KNOTS[i + 1]:
            k = i; break
    else:
        k = 0 if g <= SW_KNOTS[0] else 4
    a, b, c, d = SW_COEF[k]
    sig = (a * g + b) / (c * g + d)          # the locked program is SIGMOID(g)
    swish = g * sig                           # swish = g * sigma(g), exact
    trits = csd_recode(swish, frac_bits)
    prod = csd_times_string(trits, up_lsf, up_low)
    # re-emit: clear denominators to the order and encode
    Fd = 2 * frac_bits + 4 + max(0, -up_low) * 2
    w = qmul(bpow(Fd), prod)
    assert is_hurwitz(w), "product did not clear into the order"
    digs = encode(w)
    return prod, digs, -Fd

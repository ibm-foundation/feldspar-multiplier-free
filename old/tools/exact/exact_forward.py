#!/usr/bin/env python3
"""EXACT forward pass — no floating point anywhere in the arithmetic.

The generating implementation of the "numbers never leave the code" model:
every value in the network is carried as a VALUE CERTIFICATE (spec v4.4
§11 G13, conformant output (a)): an exact dyadic accumulator plus an exact
tail bound — i.e. a closed interval [lo, hi] of dyadic rationals with
big-integer mantissas and a shared binary exponent. Nothing is snapped,
placed on a grid, or rounded to a float. Concretely:

  * WEIGHTS: coded tensors decoded EXACTLY (fspec3.codeword.value_d in
    doubled Hurwitz coordinates x 2^(e+o-1)) — embedding tables included
    (container format fsc 2 codes them; a lookup is a row decode); side
    tensors (norm gains, router, sinks) are kind `dyad` — (int32 mantissa,
    int8 exponent) per element, read AS IS, no conversion. Legacy fs3c 1
    fp32 sidecars are read as the exact dyadics they are (an f32 IS a
    dyadic; frexp is not fp arithmetic) and reported as legacy.
  * LINEAR ALGEBRA (GEMV, residual adds, RoPE mixes, scores, AV): exact
    dyadic; the only reduction is an OUTWARD rounding of both endpoints to
    the working precision P — a certified truncation whose ball is kept.
  * IRRATIONAL SCALAR FUNCTIONS (rsqrt for RMSNorm, exp for softmax/SiLU/
    sinks, ln for the nll, cos/sin for RoPE, ln(theta), pi): rigorous
    enclosures computed in integer arithmetic (Taylor with Lagrange
    remainder, isqrt, atanh series, Machin pi), i.e. exact real
    arithmetic in the Gosper sense: the interval is the value, and it is
    refined by re-running at higher P until every DECISION the forward
    makes (MoE top-k, argmax) is certified and the requested output
    precision is met. G15 (rsqrt) is closed computationally here by isqrt.
  * DECISIONS (top-k, argmax) are made only when the intervals separate;
    an overlap raises NeedPrecision and the pass reruns at 2P.

"Coded residual / coded KV": every activation endpoint is a dyadic 4-vector
in H[1/2] = H[1/beta], which IS a finite beta-adic Hurwitz string (spec §3,
fspec3.numeral: B1/B2 round trip; 2^e is a string shift + unit twist, B4).
`beta_string_check` proves it on the final hidden state by round-tripping
through fspec3.numeral.address. The KV cache holds those vectors, never a
rate-class placement of them (which was the runtime snap).

What this is NOT: fast. It is the reference the engine must match. The
fp32 engine is an APPROXIMATION of this pass; `--logits DUMP` reports how
far each fp32 logit sits from the certified interval, and the interval
widths (the certificate).

  /usr/bin/python3 tools/exact/exact_forward.py --container DIR \
      [--logits fc_dump.f32] [--positions 6] [--precision 96] [--nll-bits 30]
"""
import argparse
import json
import math
import os
import sys
from math import isqrt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "reference", "v3"))
from fspec3.container import read_container_ex         # noqa: E402
from fspec3.codeword import value_d, ZERO              # noqa: E402
from fspec3 import numeral                             # noqa: E402
from fspec3.numeral import address, value_from_address  # noqa: E402
from fspec3.hurwitz import hmul                        # noqa: E402

# A P-bit mantissa is a ~2P-digit beta string (|beta| = sqrt 2); the
# reference's termination guard was sized for weights, not for exact
# residuals. Raise it: length is still asserted finite by the round trip.
numeral.MAX_DIGITS = 1 << 16

FORBID_FLOAT_ARITH = True   # every float that enters is converted exactly


class NeedPrecision(Exception):
    """A decision could not be certified at the current precision."""


# ---------------------------------------------------------------- dyadic

def dy_from_float(x):
    """EXACT conversion of a Python float (an f32/f64 value) to (m, e)."""
    if x == 0.0:
        return 0, 0
    m, e = math.frexp(x)                 # x = m * 2^e, 0.5 <= |m| < 1, exact
    m = int(m * (1 << 53))               # exact: m has <= 53 significant bits
    return m, e - 53


def rat_from_json_text(text, key, default):
    """The arch record's decimal literal for `key` as an EXACT Fraction
    (0.22 is 11/50, not the f64 the JSON parser would hand back)."""
    from fractions import Fraction
    import re
    m = re.search(r'"%s"\s*:\s*(-?[0-9][0-9.eE+-]*)' % re.escape(key), text)
    if not m:
        return default
    return Fraction(m.group(1))


def rat_iv(fr, Q):
    """Fraction -> scalar interval enclosure at 2^-Q."""
    n, d = fr.numerator, fr.denominator
    return IV([floor_div(n << Q, d)], [ceil_div(n << Q, d)], -Q)


def dy_norm(m, e):
    if m == 0:
        return 0, 0
    while m % 2 == 0:
        m //= 2
        e += 1
    return m, e


def floor_div(a, b):
    return a // b                        # Python floors toward -inf


def ceil_div(a, b):
    return -((-a) // b)


def shr_floor(m, s):
    return m >> s if s >= 0 else m << -s


def shr_ceil(m, s):
    return -((-m) >> s) if s >= 0 else m << -s


# ------------------------------------------------------ interval vectors

class IV:
    """A vector of closed dyadic intervals: [lo_i, hi_i] * 2^e, big ints."""
    __slots__ = ("lo", "hi", "e")

    def __init__(self, lo, hi, e):
        self.lo, self.hi, self.e = lo, hi, e

    @staticmethod
    def exact(ms, e):
        return IV(list(ms), list(ms), e)

    @staticmethod
    def zeros(n):
        return IV([0] * n, [0] * n, 0)

    def __len__(self):
        return len(self.lo)

    def rounded(self, P):
        """Outward rounding of both endpoints to P mantissa bits: the ONE
        certified truncation this file performs; the ball is kept."""
        mx = 0
        for a, b in zip(self.lo, self.hi):
            mx = max(mx, abs(a), abs(b))
        s = mx.bit_length() - P
        if s <= 0:
            return self
        return IV([a >> s for a in self.lo], [-((-b) >> s) for b in self.hi], self.e + s)

    def align(self, e):
        """Re-express at a SMALLER-or-equal exponent e (exact, shifts left)."""
        s = self.e - e
        assert s >= 0
        if s == 0:
            return self
        return IV([a << s for a in self.lo], [b << s for b in self.hi], e)

    def add(self, o, P):
        e = min(self.e, o.e)
        a, b = self.align(e), o.align(e)
        return IV([x + y for x, y in zip(a.lo, b.lo)],
                  [x + y for x, y in zip(a.hi, b.hi)], e).rounded(P)

    def scale_exact(self, m, e, P):
        """Multiply by the exact dyadic m*2^e."""
        if m >= 0:
            return IV([a * m for a in self.lo], [b * m for b in self.hi], self.e + e).rounded(P)
        return IV([b * m for b in self.hi], [a * m for a in self.lo], self.e + e).rounded(P)

    def mul(self, o, P):
        """Elementwise interval product."""
        lo, hi = [], []
        for a, b, c, d in zip(self.lo, self.hi, o.lo, o.hi):
            p = (a * c, a * d, b * c, b * d)
            lo.append(min(p))
            hi.append(max(p))
        return IV(lo, hi, self.e + o.e).rounded(P)

    def slice(self, i, j):
        return IV(self.lo[i:j], self.hi[i:j], self.e)

    def concat(self, o):
        e = min(self.e, o.e)
        a, b = self.align(e), o.align(e)
        return IV(a.lo + b.lo, a.hi + b.hi, e)

    def sq_sum(self, P):
        """Sum of squares as a scalar IV (sign-aware squares)."""
        lo = hi = 0
        for a, b in zip(self.lo, self.hi):
            if a >= 0:
                lo += a * a; hi += b * b
            elif b <= 0:
                lo += b * b; hi += a * a
            else:
                hi += max(a * a, b * b)
        return IV([lo], [hi], 2 * self.e).rounded(P)

    def width_bits(self):
        w = max((b - a) for a, b in zip(self.lo, self.hi)) if self.lo else 0
        return (w.bit_length() + self.e) if w else -10**9


def gemv(Wm, We, x, P):
    """W (exact int matrix, scaled 2^We) times interval vector x."""
    lo, hi = [], []
    xl, xh = x.lo, x.hi
    for row in Wm:
        sl = sh = 0
        for w, a, b in zip(row, xl, xh):
            if w > 0:
                sl += w * a; sh += w * b
            elif w < 0:
                sl += w * b; sh += w * a
        lo.append(sl); hi.append(sh)
    return IV(lo, hi, We + x.e).rounded(P)


def dot(a, b, P):
    """Interval inner product (exact products, exact sum, one rounding)."""
    m = a.mul(b, 10**9)                  # no rounding inside
    return IV([sum(m.lo)], [sum(m.hi)], m.e).rounded(P)


def divsh(num, den, sh):
    """(floor, ceil) of num * 2^sh / den for den > 0."""
    if sh >= 0:
        return floor_div(num << sh, den), ceil_div(num << sh, den)
    d = den << -sh
    return floor_div(num, d), ceil_div(num, d)


# ---------------------------------------- rigorous scalar transcendentals
# All work in FIXED POINT at scale 2^-Q on ints; return (lo, hi) ints.

def _exp_fixed(m, e, Q):
    """Enclosure of exp(m*2^e) as (lo, hi) at scale 2^-Q, m any sign."""
    if m == 0:
        return (1 << Q, 1 << Q)
    xbits = e + m.bit_length()          # |x| < 2^xbits
    k = max(0, xbits + 1)               # |t| = |x|/2^k <= 1/2
    te = e - k                          # t = m * 2^te
    QQ = Q + 2 * k + 48
    # Taylor S_N = sum t^n/n! at scale 2^QQ with floor/ceil per term
    lo = hi = 1 << QQ
    tp_num, tp_e = 1, 0                 # t^n = tp_num * 2^tp_e (exact)
    fact = 1
    n = 0
    while True:
        n += 1
        tp_num *= m; tp_e += te; fact *= n
        # term = tp_num * 2^tp_e / fact at scale 2^QQ, exact floor/ceil
        f_, c_ = divsh(tp_num, fact, QQ + tp_e)
        lo += f_; hi += c_
        if max(abs(f_), abs(c_)) < 4 or n > 400:
            break
    # Lagrange remainder: |R| <= 2 |t|^(n+1)/(n+1)!  (|t| <= 1/2)
    tp_num *= m; tp_e += te; fact *= (n + 1)
    rem = 2 * divsh(abs(tp_num), fact, QQ + tp_e)[1] + 2
    lo -= rem; hi += rem
    # square k times (values positive)
    for _ in range(k):
        lo = (lo * lo) >> QQ
        hi = ceil_div(hi * hi, 1 << QQ)
    # rescale to Q
    s = QQ - Q
    return (lo >> s, ceil_div(hi, 1 << s))


def _sqrt_fixed(m, e, Q):
    """Enclosure of sqrt(m*2^e), m > 0, as (lo, hi) at scale 2^-Q."""
    # sqrt(m 2^e) 2^Q = sqrt(m 2^(e+2Q)); make the exponent even
    ee = e + 2 * Q
    if ee % 2:
        m <<= 1; ee -= 1
    v = m << ee if ee >= 0 else None
    if v is None:
        # ee negative and even: sqrt(m / 2^-ee) = isqrt(m) / 2^(-ee/2)
        r = isqrt(m)
        s = -ee // 2
        return (r >> s, ceil_div(r + 1, 1 << s))
    r = isqrt(v)
    return (r, r + 1)


def _recip_fixed(lo, hi, e, Q):
    """1/x for x in [lo,hi]*2^e, lo > 0, as (lo, hi) at scale 2^-Q."""
    if lo <= 0:
        raise NeedPrecision("reciprocal of an interval touching 0")
    # 1/(x) = 2^-e / m ; at scale 2^-Q: 2^(Q-e)/m
    sh = Q - e
    if sh >= 0:
        return (floor_div(1 << sh, hi), ceil_div(1 << sh, lo))
    return (floor_div(1, hi << -sh), ceil_div(1, lo << -sh))


def _atanh_fixed(ulo, uhi, Q):
    """2*atanh(u) for u in [ulo,uhi]*2^-Q, 0 <= u <= 1/2. Returns fixed
    (lo, hi) at 2^-Q. Series 2*sum u^(2n+1)/(2n+1); tail <= u^(2N+3)/(1-u^2)."""
    lo = hi = 0
    pl, ph = ulo, uhi                       # u^(2n+1)
    n = 0
    while True:
        lo += floor_div(pl, 2 * n + 1); hi += ceil_div(ph, 2 * n + 1)
        pl = (pl * ulo * ulo) >> (2 * Q)
        ph = ceil_div(ph * uhi * uhi, 1 << (2 * Q))
        n += 1
        if ph < 2 * (2 * n + 1) or n > 4 * Q:
            break
    # tail bound: sum_{k>=n} u^(2k+1)/(2k+1) <= ph/(1-u^2) <= 2*ph  (u<=1/2)
    hi += 2 * ph + 1
    return (2 * lo, 2 * hi)


def _ln_fixed(m, e, Q):
    """Enclosure of ln(m*2^e), m > 0, as (lo, hi) at 2^-Q."""
    # write m*2^e = f * 2^t, f in [1, 2)
    b = m.bit_length()
    t = e + b - 1
    # f = m / 2^(b-1); u = (f-1)/(f+1) = (m - 2^(b-1)) / (m + 2^(b-1))
    num = m - (1 << (b - 1)); den = m + (1 << (b - 1))
    ulo = floor_div(num << Q, den); uhi = ceil_div(num << Q, den)
    lf = _atanh_fixed(ulo, uhi, Q)
    l2 = LN2_FIXED(Q)
    if t >= 0:
        return (lf[0] + t * l2[0], lf[1] + t * l2[1])
    return (lf[0] + t * l2[1], lf[1] + t * l2[0])


_LN2 = {}


def LN2_FIXED(Q):
    if Q not in _LN2:
        # ln 2 = 2 atanh(1/3)
        _LN2[Q] = _atanh_fixed(floor_div(1 << Q, 3), ceil_div(1 << Q, 3), Q)
    return _LN2[Q]


_PI = {}


def PI_FIXED(Q):
    """pi = 16 atan(1/5) - 4 atan(1/239) (Machin), alternating remainders."""
    if Q in _PI:
        return _PI[Q]
    QQ = Q + 16

    def atan_inv(n):
        lo = hi = 0
        p = (1 << QQ) // n           # 1/n
        k = 0
        term = p
        while term:
            t = term // (2 * k + 1)
            if k % 2 == 0:
                lo += t; hi += t + 1
            else:
                lo -= t + 1; hi -= t
            p = p // (n * n)
            term = p
            k += 1
        return (lo - 1, hi + 1)     # alternating series: bracketed by partial sums

    a5, a239 = atan_inv(5), atan_inv(239)
    lo = 16 * a5[0] - 4 * a239[1]; hi = 16 * a5[1] - 4 * a239[0]
    _PI[Q] = (lo >> (QQ - Q), ceil_div(hi, 1 << (QQ - Q)))
    return _PI[Q]


def _cos_sin_fixed(m, e, Q):
    """Enclosures of cos and sin of the dyadic m*2^e at scale 2^-Q, via
    reduction by 2*pi and Taylor with Lagrange remainder."""
    QQ = Q + 32
    x = m << (QQ + e) if QQ + e >= 0 else m >> (-(QQ + e))   # x at 2^-QQ (floor)
    xl, xh = x, x + (0 if QQ + e >= 0 else 1)
    pl, ph = PI_FIXED(QQ)
    # k = round(x / 2pi)
    k = floor_div(x + pl, 2 * pl)   # approximate quotient using pi lo (fine: k exact int)
    # r = x - 2 pi k  (interval, widens by k*(ph-pl)*2)
    if k >= 0:
        rl = xl - 2 * k * ph; rh = xh - 2 * k * pl
    else:
        rl = xl - 2 * k * pl; rh = xh - 2 * k * ph
    # Taylor at both endpoints, Lipschitz-1 widen by half width — simpler:
    # evaluate at rl and rh and take hull, plus remainder.
    def taylor(r):
        # r fixed at 2^-QQ (r = R/2^QQ exactly). Term n = r^n/n! at scale
        # 2^-QQ = R^n / (n! 2^(QQ(n-1))), EXACT big-int floor/ceil.
        c_lo = c_hi = 1 << QQ
        s_lo = s_hi = r
        pw = r                      # R^n
        fact = 1
        n = 1
        while True:
            n += 1
            pw *= r; fact *= n
            f_, c_ = divsh(pw, fact, -QQ * (n - 1))
            sign = (-1) ** (n // 2)
            tl, th = (f_, c_) if sign > 0 else (-c_, -f_)
            if n % 2 == 0:
                c_lo += tl; c_hi += th
            else:
                s_lo += tl; s_hi += th
            if max(abs(f_), abs(c_)) < 2 and n > 8:
                break
        # Lagrange remainder |r|^(n+1)/(n+1)!  (|f^(k)| <= 1)
        rem = divsh(abs(pw * r), fact * (n + 1), -QQ * n)[1] + 2
        return (c_lo - rem, c_hi + rem, s_lo - rem, s_hi + rem)

    a = taylor(rl); b = taylor(rh)
    w = rh - rl                    # widen by the interval width (Lipschitz 1)
    cl = min(a[0], b[0]) - w; ch = max(a[1], b[1]) + w
    sl = min(a[2], b[2]) - w; sh = max(a[3], b[3]) + w
    s = QQ - Q
    return ((cl >> s, ceil_div(ch, 1 << s)), (sl >> s, ceil_div(sh, 1 << s)))


def apply_scalar(fn, x, Q, P):
    """Apply a monotone-or-enclosing scalar enclosure fn(m,e,Q)->(lo,hi)
    to every element of IV x, evaluating at both endpoints and hulling."""
    lo, hi = [], []
    for a, b in zip(x.lo, x.hi):
        ra = fn(a, x.e, Q); rb = fn(b, x.e, Q)
        lo.append(min(ra[0], rb[0])); hi.append(max(ra[1], rb[1]))
    return IV(lo, hi, -Q).rounded(P)


def iv_exp(x, Q, P):
    return apply_scalar(_exp_fixed, x, Q, P)


def iv_recip(x, Q, P):
    lo, hi = [], []
    for a, b in zip(x.lo, x.hi):
        r = _recip_fixed(a, b, x.e, Q)
        lo.append(r[0]); hi.append(r[1])
    return IV(lo, hi, -Q).rounded(P)


def iv_rsqrt_scalar(x, Q, P):
    """1/sqrt(x) for a positive scalar IV."""
    a, b = x.lo[0], x.hi[0]
    if a <= 0:
        raise NeedPrecision("rsqrt of an interval touching 0")
    s_lo = _sqrt_fixed(a, x.e, Q)[0]     # <= sqrt(lo)
    s_hi = _sqrt_fixed(b, x.e, Q)[1]     # >= sqrt(hi)
    r = _recip_fixed(s_lo, s_hi, -Q, Q)  # [1/s_hi, 1/s_lo]
    return IV([r[0]], [r[1]], -Q).rounded(P)


def iv_ln_scalar(x, Q, P):
    a, b = x.lo[0], x.hi[0]
    if a <= 0:
        raise NeedPrecision("ln of an interval touching 0")
    lo = _ln_fixed(a, x.e, Q)[0]; hi = _ln_fixed(b, x.e, Q)[1]
    return IV([lo], [hi], -Q).rounded(P)


def iv_silu(x, Q, P):
    """x * sigmoid(x) = x / (1 + exp(-x))."""
    ex = iv_exp(x.scale_exact(-1, 0, P), Q, P)
    den = ex.add(IV.exact([1] * len(x), 0), P)
    return x.mul(iv_recip(den, Q, P), P)


def iv_cmp_gt(a, b):
    """True if a > b certified, False if a < b certified, else NeedPrecision.
    a, b are scalar IVs."""
    e = min(a.e, b.e)
    A, B = a.align(e), b.align(e)
    if A.lo[0] > B.hi[0]:
        return True
    if A.hi[0] < B.lo[0]:
        return False
    raise NeedPrecision("comparison not separable")


# -------------------------------------------------------------- container

def exact_matrix(rows, perm, out_cols):
    """Coded rows -> (int matrix in MODEL column order, exponent)."""
    ents = []                          # per row: list of (m, e) per element
    emin = None
    for row in rows:
        vals = []
        for o, cw in row.syms:
            v = value_d(cw) if cw is not ZERO else (0, 0, 0, 0)
            ex = row.e + o - 1
            for c in v:
                if c:
                    vals.append((c, ex))
                    emin = ex if emin is None else min(emin, ex)
                else:
                    vals.append((0, 0))
        ents.append(vals)
    if emin is None:
        emin = 0
    M = []
    for vals in ents:
        r = [0] * out_cols
        for j, (c, ex) in enumerate(vals):
            col = int(perm[j]) if perm is not None else j
            r[col] = c << (ex - emin) if c else 0
        M.append(r)
    return M, emin


def _align(flat, shape):
    """[(m, e)] per element -> (int matrix at a common exponent, exponent),
    EXACT (left shifts only)."""
    emin = min((e for m, e in flat if m), default=0)
    ints = [m << (e - emin) if m else 0 for m, e in flat]
    if len(shape) == 1:
        return ints, emin
    r, c = shape
    return [ints[i * c:(i + 1) * c] for i in range(r)], emin


def exact_dyad_matrix(d):
    """Container kind `dyad` (int32 mantissa, int8 exponent per element) ->
    (int matrix, exponent). No conversion at all: the artifact IS dyadic."""
    m, e = d
    flat = [(int(a), int(b)) for a, b in zip(m.reshape(-1), e.reshape(-1))]
    return _align(flat, m.shape)


def exact_fp_matrix(arr):
    """LEGACY (fs3c 1) fp32 sidecar -> (int matrix, exponent), EXACT: an f32
    IS a dyadic; frexp reads it without arithmetic."""
    flat = [dy_from_float(float(v)) for v in arr.reshape(-1)]
    return _align(flat, arr.shape)


class ExactContainer:
    """The artifact read EXACTLY: coded tensors from their symbols (embedding
    tables included — fsc 2 codes them), `dyad` side tensors as the dyadics
    they are, `i32` perms as ints. Legacy fs3c 1 fp32 sidecars are read via
    frexp (exact) and reported as legacy."""

    def __init__(self, path):
        c = read_container_ex(path)
        self.legacy = c.legacy
        if c.legacy:
            print("container: LEGACY fs3c 1 (fp32 sidecars) — read-only; "
                  "the exact read of an f32 is still exact", flush=True)
        self.dyad = c.dyad
        self.fp32 = c.fp32           # legacy only
        self.i32 = c.i32
        self.W = {}
        self._coded = c.coded            # raw coded rows (the profile builds per-row matrices from these)
        for name, (rows, rc, menu) in c.coded.items():
            perm = c.i32.get(name + ".perm")
            if perm is None and c.legacy:
                p = c.fp32.get(name + ".perm")
                perm = None if p is None else p.astype(np.int64)
            self.W[name] = exact_matrix(rows, perm, 4 * len(rows[0].syms))

    def _side(self, name):
        if name in self.dyad:
            return exact_dyad_matrix(self.dyad[name])
        if name in self.fp32:
            return exact_fp_matrix(self.fp32[name])
        raise KeyError(f"container has no side tensor {name!r}")

    def mat(self, name):
        if name in self.W:
            return self.W[name]
        return self._side(name)

    def vec_iv(self, name):
        ints, e = self._side(name)
        return IV.exact(ints, e)

    def has(self, name):
        return name in self.W or name in self.dyad or name in self.fp32


# ---------------------------------------------------------------- forward

def rms_norm(x, g, eps_iv, Q, P):
    n = len(x)
    ms = x.sq_sum(P).scale_exact(1, 0, P)
    # mean: divide by n exactly? n may not be a power of 2 -> interval div
    ms = IV([floor_div(ms.lo[0] << Q, n)], [ceil_div(ms.hi[0] << Q, n)], ms.e - Q).rounded(P)
    ms = ms.add(eps_iv, P)
    r = iv_rsqrt_scalar(ms, Q, P)
    xr = IV([a * r.lo[0] if a >= 0 else a * r.hi[0] for a in x.lo],
            [b * r.hi[0] if b >= 0 else b * r.lo[0] for b in x.hi], x.e + r.e).rounded(P)
    return xr.mul(g, P)


def rope(v, nheads, dh, pos, cs_tab, P):
    """HF half-split RoPE with the (cos, sin) enclosures for this pos."""
    half = dh // 2
    out = None
    for h in range(nheads):
        a = v.slice(h * dh, h * dh + half)
        b = v.slice(h * dh + half, (h + 1) * dh)
        c, s = cs_tab
        ac = a.mul(c, P); bs = b.mul(s, P); bc = b.mul(c, P); as_ = a.mul(s, P)
        first = ac.add(bs.scale_exact(-1, 0, P), P)
        second = bc.add(as_, P)
        blk = first.concat(second)
        out = blk if out is None else out.concat(blk)
    return out


def softmax_iv(scores, Q, P):
    """Returns (weights IV over the given scores, den IV, ex IV) — softmax
    with an arbitrary exact shift (cancels), rigorous."""
    # shift by the max upper bound (any dyadic shift is exact & cancels)
    e = scores.e
    c = max(scores.hi)
    sh = IV([a - c for a in scores.lo], [b - c for b in scores.hi], e)
    ex = iv_exp(sh, Q, P)
    den = IV([sum(ex.lo)], [sum(ex.hi)], ex.e).rounded(P)
    rd = iv_recip(den, Q, P)
    w = IV([a * rd.lo[0] for a in ex.lo], [b * rd.hi[0] for b in ex.hi], ex.e + rd.e).rounded(P)
    return w, den, ex


def forward(C, cfg, tokens, P, Q, text=""):
    from fractions import Fraction
    D, H, KVH = cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"]
    DH = cfg.get("head_dim", D // H)
    L, V = cfg["num_hidden_layers"], cfg["vocab_size"]
    # constants: EXACT rationals from the record's decimal text
    eps_iv = rat_iv(rat_from_json_text(text, "rms_norm_eps", Fraction(1, 100000)), Q)
    theta_fr = rat_from_json_text(text, "rope_theta", Fraction(10000))
    emb_m_iv = rat_iv(rat_from_json_text(text, "embedding_multiplier", Fraction(1)), Q)
    res_m_iv = rat_iv(rat_from_json_text(text, "residual_multiplier", Fraction(1)), Q)
    log_s_fr = rat_from_json_text(text, "logits_scaling", Fraction(1))
    inv_log_s_iv = rat_iv(1 / log_s_fr, Q)
    am = rat_from_json_text(text, "attention_multiplier", None)
    attn_m_iv = rat_iv(am, Q) if am is not None else \
        iv_rsqrt_scalar(IV.exact([DH], 0), Q, P)          # 1/sqrt(DH), enclosed
    n_exp = cfg.get("num_local_experts", 0)
    top_k = cfg.get("num_experts_per_tok", 0)
    sh_ff = cfg.get("shared_intermediate_size", 0)
    window = cfg.get("sliding_window", 0)
    sliding = cfg.get("layer_sliding", [1] * L if window else [0] * L)
    sinks_on = bool(cfg.get("attention_sinks", False))
    grp = H // KVH

    embM, embE = C.mat("embed_tokens")
    headM, headE = C.mat("lm_head") if C.has("lm_head") else (embM, embE)
    norm_f = C.vec_iv("norm.weight")

    # RoPE angle enclosures: theta_i = exp(-(2i/DH) ln theta); ang = pos*theta_i
    _n, _d = theta_fr.numerator, theta_fr.denominator   # ln(n/d) = ln n - ln d
    _ln_n, _ln_d = _ln_fixed(_n, 0, Q), _ln_fixed(_d, 0, Q)
    lnth = (_ln_n[0] - _ln_d[1], _ln_n[1] - _ln_d[0])
    half = DH // 2
    freq = []                                 # per i: IV scalar theta_i
    for i in range(half):
        # -(2i/DH) * ln(theta): exact rational times interval
        num = -2 * i
        lo = min(floor_div(num * lnth[0], DH), floor_div(num * lnth[1], DH))
        hi = max(ceil_div(num * lnth[0], DH), ceil_div(num * lnth[1], DH))
        freq.append(iv_exp(IV([lo], [hi], -Q), Q, P))

    def cos_sin(pos):
        cl, ch, sl, shh = [], [], [], []
        for f in freq:
            a = f.scale_exact(pos, 0, P)     # angle interval
            best_c = (None, None); best_s = (None, None)
            for m in (a.lo[0], a.hi[0]):
                (c0, c1), (s0, s1) = _cos_sin_fixed(m, a.e, Q)
                best_c = (c0 if best_c[0] is None else min(best_c[0], c0),
                          c1 if best_c[1] is None else max(best_c[1], c1))
                best_s = (s0 if best_s[0] is None else min(best_s[0], s0),
                          s1 if best_s[1] is None else max(best_s[1], s1))
            # widen by the angle interval width (Lipschitz 1)
            d = a.hi[0] - a.lo[0]
            s_ = a.e + Q
            w = (d << s_) if s_ >= 0 else ((d >> -s_) + 1)
            cl.append(best_c[0] - w); ch.append(best_c[1] + w)
            sl.append(best_s[0] - w); shh.append(best_s[1] + w)
        return (IV(cl, ch, -Q).rounded(P), IV(sl, shh, -Q).rounded(P))

    kc = [[None] * len(tokens) for _ in range(L)]
    vc = [[None] * len(tokens) for _ in range(L)]
    out = []
    for pos, tok in enumerate(tokens):
        h = IV.exact(embM[tok], embE).mul(IV([emb_m_iv.lo[0]] * D, [emb_m_iv.hi[0]] * D, emb_m_iv.e), P)
        cs = cos_sin(pos)
        for l in range(L):
            p = f"layers.{l}."
            xn = rms_norm(h, C.vec_iv(p + "input_layernorm.weight"), eps_iv, Q, P)
            q = gemv(*C.mat(p + "self_attn.q_proj"), xn, P)
            k = gemv(*C.mat(p + "self_attn.k_proj"), xn, P)
            v = gemv(*C.mat(p + "self_attn.v_proj"), xn, P)
            q = rope(q, H, DH, pos, cs, P)
            k = rope(k, KVH, DH, pos, cs, P)
            kc[l][pos] = k; vc[l][pos] = v          # exact-interval KV cache
            lo_t = max(0, pos - window + 1) if (window and sliding[l]) else 0
            att = None
            for hh in range(H):
                kv = hh // grp
                qh = q.slice(hh * DH, (hh + 1) * DH)
                sc_lo, sc_hi, sc_e = [], [], None
                svals = []
                for t in range(lo_t, pos + 1):
                    kh = kc[l][t].slice(kv * DH, (kv + 1) * DH)
                    d = dot(qh, kh, P).mul(attn_m_iv, P)
                    svals.append(d)
                e = min(s.e for s in svals)
                S = IV([s.align(e).lo[0] for s in svals], [s.align(e).hi[0] for s in svals], e)
                w, den, ex = softmax_iv(S, Q, P)
                o = IV.zeros(DH)
                for j, t in enumerate(range(lo_t, pos + 1)):
                    vh = vc[l][t].slice(kv * DH, (kv + 1) * DH)
                    wj = IV([w.lo[j]], [w.hi[j]], w.e)
                    o = o.add(vh.mul(IV([w.lo[j]] * DH, [w.hi[j]] * DH, w.e), P), P)
                if sinks_on:
                    # gate = den / (den + exp(sink - c)) with c the softmax shift:
                    # sigmoid(lse - sink) = 1/(1 + e^{sink}/e^{lse}); e^{lse} = e^{c} den
                    sink = C.vec_iv(p + "self_attn.sinks").slice(hh, hh + 1)
                    c = max(S.hi)
                    sc_ = sink.add(IV([-c], [-c], S.e), P)
                    es = iv_exp(sc_, Q, P)
                    g = den.mul(iv_recip(den.add(es, P), Q, P), P)
                    o = o.mul(IV([g.lo[0]] * DH, [g.hi[0]] * DH, g.e), P)
                att = o if att is None else att.concat(o)
            ao = gemv(*C.mat(p + "self_attn.o_proj"), att, P)
            h = h.add(ao.mul(IV([res_m_iv.lo[0]] * D, [res_m_iv.hi[0]] * D, res_m_iv.e), P), P)

            xn = rms_norm(h, C.vec_iv(p + "post_attention_layernorm.weight"), eps_iv, Q, P)
            if n_exp:
                rl = gemv(*C.mat(p + "block_sparse_moe.router"), xn, P)
                # top-k by certified comparison (stable: lower index wins ties
                # only if separable — an exact tie raises NeedPrecision forever;
                # random weights make that measure-zero)
                order = list(range(n_exp))
                # selection sort with certified compares
                sel = []
                rem = order[:]
                for _ in range(top_k):
                    best = rem[0]
                    for c_ in rem[1:]:
                        if iv_cmp_gt(IV([rl.lo[c_]], [rl.hi[c_]], rl.e),
                                     IV([rl.lo[best]], [rl.hi[best]], rl.e)):
                            best = c_
                    sel.append(best); rem.remove(best)
                S = IV([rl.lo[i] for i in sel], [rl.hi[i] for i in sel], rl.e)
                g, _, _ = softmax_iv(S, Q, P)
                mlp = IV.zeros(D)
                for gi, ei in enumerate(sel):
                    q_ = p + f"block_sparse_moe.experts.{ei}."
                    a_ = iv_silu(gemv(*C.mat(q_ + "gate_proj"), xn, P), Q, P)
                    b_ = gemv(*C.mat(q_ + "up_proj"), xn, P)
                    d_ = gemv(*C.mat(q_ + "down_proj"), a_.mul(b_, P), P)
                    mlp = mlp.add(d_.mul(IV([g.lo[gi]] * D, [g.hi[gi]] * D, g.e), P), P)
                if sh_ff:
                    q_ = p + "shared_mlp."
                    a_ = iv_silu(gemv(*C.mat(q_ + "gate_proj"), xn, P), Q, P)
                    b_ = gemv(*C.mat(q_ + "up_proj"), xn, P)
                    mlp = mlp.add(gemv(*C.mat(q_ + "down_proj"), a_.mul(b_, P), P), P)
            else:
                a_ = iv_silu(gemv(*C.mat(p + "mlp.gate_proj"), xn, P), Q, P)
                b_ = gemv(*C.mat(p + "mlp.up_proj"), xn, P)
                mlp = gemv(*C.mat(p + "mlp.down_proj"), a_.mul(b_, P), P)
            h = h.add(mlp.mul(IV([res_m_iv.lo[0]] * D, [res_m_iv.hi[0]] * D, res_m_iv.e), P), P)

        xf = rms_norm(h, norm_f, eps_iv, Q, P)
        lg = gemv(headM, headE, xf, P)
        # / logits_scaling: exact rational reciprocal, enclosed
        lg = lg.mul(IV([inv_log_s_iv.lo[0]] * V, [inv_log_s_iv.hi[0]] * V, inv_log_s_iv.e), P)
        out.append((lg, h))
    return out


def certified_argmax(lg):
    """Index of the certified maximum, or NeedPrecision."""
    best = 0
    for i in range(1, len(lg)):
        if iv_cmp_gt(IV([lg.lo[i]], [lg.hi[i]], lg.e), IV([lg.lo[best]], [lg.hi[best]], lg.e)):
            best = i
    # certify: best.lo > every other hi
    for i in range(len(lg)):
        if i != best and not lg.lo[best] > lg.hi[i]:
            raise NeedPrecision("argmax not certified")
    return best


def nll_iv(lg, target, Q, P):
    """-log softmax(lg)[target] as an interval."""
    w, den, ex = softmax_iv(lg, Q, P)
    # -log p_t = -(lg_t - c) + ln(den), with c the same shift used inside:
    c = max(lg.hi)
    lt = IV([lg.lo[target] - c], [lg.hi[target] - c], lg.e)
    ln_den = iv_ln_scalar(den, Q, P)
    return ln_den.add(lt.scale_exact(-1, 0, P), P)


def beta_string_check(h):
    """Prove the residual is a beta-adic Hurwitz string: each 4-block
    endpoint (an integer 4-vector M times 2^e) round-trips through
    fspec3.numeral.address exactly. 2^e = i^e beta^{2e} (beta^2 = 2i), so
    the string of M*2^e is the string of M*i^{-e}... shifted 2e positions
    (B4); we check the integer part M*i^{|e|} (e<0) or M*(−i)^e (e>=0)."""
    e = h.e
    checked = 0
    for c in range(0, len(h) - 3, 4):
        for side in (h.lo, h.hi):
            M = tuple(side[c:c + 4])
            # rotate by the exact unit i^(-e) so that M*2^e = (M i^{-e}) beta^{2e}
            u = (0, 1, 0, 0) if e < 0 else (0, -1, 0, 0)     # i or -i (true coords)
            ud = tuple(2 * x for x in u)                      # doubled
            Md = tuple(2 * x for x in M)                      # doubled coords
            for _ in range(abs(e)):
                Md = hmul(Md, ud)
            digs = address(Md)
            assert tuple(value_from_address(digs)) == Md
            checked += 1
    return checked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--logits", help="fp32 engine dump (FC_DUMP_LOGITS) to compare against")
    ap.add_argument("--positions", type=int, default=6)
    ap.add_argument("--precision", type=int, default=96, help="starting mantissa bits P")
    ap.add_argument("--nll-bits", type=int, default=30, help="required nll certificate: width < 2^-bits")
    ap.add_argument("--max-precision", type=int, default=1024)
    ap.add_argument("--exact-dump", help="FC_EXACT_DUMP file from the Rust exact core: "
                    "certified intervals as decimals; checked to INTERSECT ours (exact vs exact)")
    args = ap.parse_args()

    arch_text = open(os.path.join(args.container, "arch.json")).read()
    cfg = json.loads(arch_text)
    V = cfg["vocab_size"]
    tokens = [t % V for t in range(args.positions)]
    C = ExactContainer(args.container)

    P = args.precision
    while True:
        Q = P + 32
        try:
            res = forward(C, cfg, tokens, P, Q, arch_text)
            am = [certified_argmax(lg) for lg, _ in res]
            nlls = [nll_iv(res[i][0], tokens[i + 1], Q, P) for i in range(len(res) - 1)]
            wide = [n for n in nlls if (n.hi[0] - n.lo[0]).bit_length() + n.e > -args.nll_bits]
            if wide:
                raise NeedPrecision(f"nll width > 2^-{args.nll_bits}")
            break
        except NeedPrecision as ex:
            print(f"P={P}: {ex} — refining to P={2 * P}")
            P *= 2
            if P > args.max_precision:
                print("FAIL: precision cap reached without a certificate")
                return 2

    print(f"exact forward: arch {cfg.get('arch')}  positions {len(tokens)}  vocab {V}  "
          f"precision P={P} bits (certified)  NO FLOATING POINT in the arithmetic")
    maxw = max(lg.width_bits() for lg, _ in res)
    print(f"logit certificate: max interval width 2^{maxw}")
    for i, (a, n) in enumerate(zip(am, nlls)):
        lo = n.lo[0] * 2.0 ** n.e; hi = n.hi[0] * 2.0 ** n.e     # DISPLAY ONLY
        print(f"  pos {i}: argmax {a} (certified)   nll(next) in [{lo:.12f}, {hi:.12f}]")
    print(f"  pos {len(am)-1}: argmax {am[-1]} (certified)")
    checked = beta_string_check(res[-1][1])
    print(f"coded residual: final hidden state, {checked} 4-block endpoints round-trip as "
          f"beta-adic Hurwitz strings (fspec3.numeral.address) — exact")

    if args.exact_dump:
        from fractions import Fraction
        got = {}
        for ln in open(args.exact_dump):
            ps, i, lo, hi = ln.rstrip("\n").split("\t")
            got[(int(ps), int(i))] = (Fraction(lo), Fraction(hi))
        n = disjoint = 0
        worst_gap = Fraction(0)
        for pi, (lg, _) in enumerate(res):
            for t in range(V):
                if (pi, t) not in got:
                    continue
                n += 1
                olo, ohi = got[(pi, t)]
                mlo = Fraction(lg.lo[t]) * Fraction(2) ** lg.e
                mhi = Fraction(lg.hi[t]) * Fraction(2) ** lg.e
                if ohi < mlo or olo > mhi:
                    disjoint += 1
                    worst_gap = max(worst_gap, mlo - ohi, olo - mhi)
        print(f"EXACT vs EXACT (Rust core intervals vs this reference): {n} logits compared, "
              f"{disjoint} disjoint (must be 0: both certify the same true value)"
              + (f"; worst gap {float(worst_gap):.3e}" if disjoint else ""))
        if disjoint:
            return 3
    if args.logits:
        import numpy as np
        got = np.fromfile(args.logits, dtype=np.float32).reshape(-1, V)
        worst = 0.0; inside = 0; total = 0
        for i, (lg, _) in enumerate(res):
            if i >= got.shape[0]:
                break
            for t in range(V):
                m, e = dy_from_float(float(got[i, t]))     # exact
                # distance of the fp32 value from the interval, in units of 2^lg.e
                s = e - lg.e
                fm = m << s if s >= 0 else None
                total += 1
                if fm is None:
                    # fp value finer than the interval exponent: compare at e
                    lo = lg.lo[t] << -s; hi = lg.hi[t] << -s
                    d = 0 if lo <= m <= hi else min(abs(m - lo), abs(m - hi)) * 2.0 ** e
                else:
                    d = 0 if lg.lo[t] <= fm <= lg.hi[t] else \
                        min(abs(fm - lg.lo[t]), abs(fm - lg.hi[t])) * 2.0 ** lg.e
                if d == 0:
                    inside += 1
                worst = max(worst, d)
            scale = max(abs(float(x)) for x in got[i])
        print(f"engine dump vs exact: {inside}/{total} logits inside the certified interval; "
              f"max distance outside {worst:.3e} (abs) — this is that engine's error, "
              f"measured against the exact value")
        fam = [int(np.argmax(got[i])) for i in range(min(len(res), got.shape[0]))]
        print(f"argmax agreement engine vs exact: {sum(int(a == b) for a, b in zip(fam, am))}/{len(fam)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

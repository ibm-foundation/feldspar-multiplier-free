"""Rigorous integer enclosures of exp, ln, pi, cos, sin (no floating point) —
copied from tools/exact/exact_forward.py (the certified-interval exact
reference) so the reference PACKAGE can generate its own pinned constants
(spec v4.5 Appendix B / §12 path (c) rope table) at export time. Every
function returns (lo, hi) integers at scale 2^-Q enclosing the true value.
Not a serving path: constant generation only.
"""
def floor_div(a, b):
    return a // b                        # Python floors toward -inf


def ceil_div(a, b):
    return -((-a) // b)


def shr_floor(m, s):
    return m >> s if s >= 0 else m << -s


def shr_ceil(m, s):
    return -((-m) >> s) if s >= 0 else m << -s


# ------------------------------------------------------ interval vectors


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

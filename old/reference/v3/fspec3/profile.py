from fractions import Fraction as F
from math import isqrt

from .hurwitz import qmul, hmul
from .units import UNITS_D

# ------------------------------------------------- the pinned-width dyadic
PREC = 62           # significant bits kept by every operation (i128 mul needs 2P < 127)
W_ACC = 48          # accumulator width (fractional bits) for the Newton procedures
SEED_WIDTH = 16     # seed-table entry width (fractional bits)
EXP2_WIDTH = 40     # width of the constants c_k
EXP2_K = 64         # number of constants c_1..c_K


class Dy:
    """A dyadic m·2^e at PINNED WIDTH: |m| < 2^PREC after every operation.
    The renormalization is an arithmetic shift right (floor toward −∞) —
    pinned, part of each operation's definition, exactly like the Newton
    procedures' trunc_W. Mirrors runtime/lm-rs/coded/src/profile.rs::Dy
    bit for bit (that agreement is the G10 gate)."""
    __slots__ = ("m", "e")

    def __init__(self, m=0, e=0, renorm=True):
        self.m = int(m); self.e = int(e)
        if renorm:
            self._renorm()

    def _renorm(self):
        if self.m == 0:
            self.e = 0
            return
        b = self.m.bit_length() if self.m > 0 else (-self.m).bit_length()
        # bit_length of |m| … but Rust uses 128 - leading_zeros(|m|), same thing
        if b > PREC:
            sft = b - PREC
            self.m >>= sft            # Python >> on negatives floors — same as Rust arithmetic shift
            self.e += sft

    @staticmethod
    def raw(m, e):
        d = Dy.__new__(Dy); d.m = int(m); d.e = int(e); d._renorm(); return d

    @staticmethod
    def int_(v):
        return Dy(v, 0)

    def is_zero(self):
        return self.m == 0

    def neg(self):
        return Dy(-self.m, self.e)

    def add(self, o):
        if self.m == 0:
            return o
        if o.m == 0:
            return self
        hi = max(self.e, o.e)
        e0 = hi - (PREC + 2)             # guard = PREC+2 (was a stray `2`: dropped the finer
                                         # operand on cross-scale adds, corrupting exp2/softmax/silu)
        sa, sb = self.e - e0, o.e - e0
        ma = (self.m << sa) if sa >= 0 else (self.m >> -sa)
        mb = (o.m << sb) if sb >= 0 else (o.m >> -sb)
        return Dy(ma + mb, e0)

    def sub(self, o):
        return self.add(o.neg())

    def mul(self, o):
        return Dy(self.m * o.m, self.e + o.e)

    def shl(self, k):
        return Dy(self.m, self.e + k, renorm=False)

    def trunc(self, w):
        t = -w
        if self.e >= t:
            return self
        return Dy(self.m >> (t - self.e), t, renorm=False)

    def floor_int(self):
        return (self.m << self.e) if self.e >= 0 else (self.m >> -self.e)

    def norm(self):
        if self.m == 0:
            return (0, 0)
        m, e = self.m, self.e
        while m % 2 == 0:
            m >>= 1; e += 1
        return (m, e)

    def cmp(self, o):
        a, b = self, o
        hi = max(a.e, b.e); e0 = hi - 2
        sa, sb = a.e - e0, b.e - e0
        ma = (a.m << sa) if sa >= 0 else (a.m >> -sa)
        mb = (b.m << sb) if sb >= 0 else (b.m >> -sb)
        return (ma > mb) - (ma < mb)

    def __lt__(self, o): return self.cmp(o) < 0
    def __gt__(self, o): return self.cmp(o) > 0
    def __eq__(self, o): return isinstance(o, Dy) and self.norm() == o.norm()
    def __hash__(self): return hash(self.norm())
    def approx(self):
        import math
        return math.ldexp(float(self.m >> max(0, self.m.bit_length() - 53)),
                          self.e + max(0, self.m.bit_length() - 53)) if self.m else 0.0
    def __repr__(self):
        m, e = self.norm(); return f"Dy({m}·2^{e})"


def dy_from_fraction(f):
    """An exact dyadic Fraction -> Dy at the pinned width."""
    d = f.denominator
    assert d & (d - 1) == 0, "not dyadic"
    return Dy(f.numerator, -(d.bit_length() - 1))





def _iroot2k(k, bits):
    """floor(2^{2^-k} · 2^bits) exactly, by k iterated integer square roots
    with guard bits: r_0 = 2·2^G, r_{i+1} = isqrt(r_i · 2^G) … done at high
    precision then truncated."""
    G = bits + 64
    r = 2 << G                      # 2 · 2^G  (represents 2 at scale 2^G)
    for _ in range(k):
        r = isqrt(r << G)           # sqrt(r/2^G) · 2^G
    # r ≈ 2^{2^-k} · 2^G (floor-ish); take bits
    return r >> (G - bits)


def exp2_constants(K=EXP2_K, width=EXP2_WIDTH):
    """c_k ≈ 2^{2^-k} at `width` fractional bits, k = 1..K (Appendix B)."""
    out = []
    for k in range(1, K + 1):
        v = _iroot2k(k, width + 8)          # floor(2^{2^-k} · 2^{width+8})
        c = (v + (1 << 7)) >> 8             # round to nearest at `width`
        out.append(Dy(c, -width))
    return out


_C = None


def _consts():
    global _C
    if _C is None:
        _C = exp2_constants()
    return _C


def exp2(x, W=W_ACC, consts=None):
    """2^x for an exact dyadic x: 2^n · Π c_k over the set fractional bits,
    the running product truncated to the declared accumulator width W after
    each factor (trunc_W = floor to W fractional bits — the op's own width,
    exactly as the Newton procedures; the EXPONENT x is never rounded, so no
    activation is requantized). Fractional bits beyond K use c_K (part of
    the definition, stated). Pinned 2026-08-18 (David: "pin it")."""
    consts = consts or _consts()
    n = x.floor_int()
    f = x.sub(Dy(n, 0))                       # in [0,1)
    r = Dy(1, 0)
    if not f.is_zero():
        fm, fe = f.norm()
        m = max(0, -fe)
        for k in range(1, m + 1):
            if (fm >> (m - k)) & 1:
                r = r.mul(consts[min(k, len(consts)) - 1]).trunc(W)
    return r.shl(n)


def recip_seed_table(width=SEED_WIDTH):
    """RECIP_SEED[j] = round(2^S / (1 + (j+½)/256)) / 2^S, j = 0..255."""
    S = width
    out = []
    for j in range(256):
        num = 512 << S
        den = 512 + 2 * j + 1
        out.append(Dy((2 * num + den) // (2 * den), -S))    # round(2^S·512/(512+2j+1))
    return out


def rsqrt_seed_table(width=SEED_WIDTH):
    """RSQRT_SEED[j] = round(2^S / sqrt((j+½)/64)) / 2^S, j = 64..255 (entries
    0..63 unused = 0). sqrt exact via isqrt at guard precision."""
    S = width
    out = [Dy(0, 0)] * 64
    G = 2 * S + 40
    for j in range(64, 256):
        # 1/sqrt(v), v = (j+½)/64 = (2j+1)/128 : 2^S/sqrt(v) = 2^S · sqrt(128/(2j+1))
        num = 128 << (2 * G)
        r = isqrt(num // (2 * j + 1))         # floor(sqrt(128/(2j+1)) · 2^G)
        v = (r << S) >> G                     # · 2^S / 2^G  (floor)
        # nearest: check the half
        v2 = ((r << (S + 1)) >> G)
        if v2 & 1:
            v += 1
        out.append(Dy(v, -S))
    return out


_RS = None
_RR = None


def _seeds():
    global _RS, _RR
    if _RS is None:
        _RS = rsqrt_seed_table()
        _RR = recip_seed_table()
    return _RS, _RR


def recip(d, W=W_ACC):
    """Pinned Newton reciprocal of a positive dyadic (pinned width)."""
    assert d.m > 0, "recip of non-positive"
    e = d.m.bit_length() - 1 + d.e
    dp = Dy(d.m, d.e - e, renorm=False)
    j = min(255, max(0, dp.sub(Dy(1, 0)).mul(Dy(256, 0)).floor_int()))
    y = _seeds()[1][j]
    two = Dy(2, 0)
    for _ in range(2):
        t = dp.mul(y).trunc(W)
        y = y.mul(two.sub(t)).trunc(W)
    return y.shl(-e)


def rsqrt(v, W=W_ACC):
    """Pinned reciprocal square root of a positive dyadic (pinned width)."""
    assert v.m > 0, "rsqrt of non-positive"
    b = v.m.bit_length() - 1 + v.e
    k = b // 2 if b >= 0 else -((-b + 1) // 2)      # floor division (div_euclid)
    k = b // 2 if b >= 0 else (b - 1) // 2 + (1 if (b % 2 == 0) else 0)
    k = (b - (b % 2 if b % 2 >= 0 else b % 2 + 2)) // 2 if False else (b // 2 if b % 2 == 0 or b > 0 else (b - 1) // 2 + 1)
    k = b >> 1 if b >= 0 else -((-b + 1) >> 1)
    k = (b // 2) if b >= 0 else -((-b + 1) // 2)
    import math as _m
    k = _m.floor(b / 2)
    vp = Dy(v.m, v.e - 2 * k, renorm=False)
    j = min(255, max(64, vp.mul(Dy(64, 0)).floor_int()))
    y = _seeds()[0][j]
    three = Dy(3, 0)
    for _ in range(2):
        y2 = y.mul(y).trunc(W)
        t = vp.mul(y2).trunc(W)
        y = y.mul(three.sub(t)).trunc(W).shl(-1)
    return y.shl(-k)


def softmax2(scores, W=W_ACC):
    """Base-2 softmax over pinned-width dyadic scores."""
    m = scores[0]
    for s in scores[1:]:
        if s.cmp(m) > 0:
            m = s
    nums = [exp2(s.sub(m), W) for s in scores]
    Z = nums[0]
    for n in nums[1:]:
        Z = Z.add(n)
    r = recip(Z, W)
    return [n.mul(r) for n in nums]


def silu2(u, W=W_ACC):
    """Served gate φ(u) = u · σ2(u), σ2 = recip(1 + 2^-u); u folded."""
    return u.mul(recip(Dy(1, 0).add(exp2(u.neg(), W)), W))


def unit_power(gen, p):
    """ρ^p as a unit index (24-cell product table); orders divide 12."""
    r = 0
    for _ in range(p % 12):
        r = _unit_index(hmul(UNITS_D[r], UNITS_D[gen]))
    return r


def _unit_index(u):
    for i, w in enumerate(UNITS_D):
        if tuple(w) == tuple(u):
            return i
    raise ValueError("not a unit")


def rotor_apply(gen, p, chunk):
    """LEFT-multiply a pinned-width dyadic chunk quaternion by ρ^p (exact
    products at the pinned width). Unit coords are 0, ±1, ±½ = ±2,±1 doubled."""
    u = UNITS_D[unit_power(gen, p)]
    a = [Dy(c, -1) for c in u]
    b = list(chunk)
    return (a[0].mul(b[0]).sub(a[1].mul(b[1])).sub(a[2].mul(b[2])).sub(a[3].mul(b[3])),
            a[0].mul(b[1]).add(a[1].mul(b[0])).add(a[2].mul(b[3])).sub(a[3].mul(b[2])),
            a[0].mul(b[2]).sub(a[1].mul(b[3])).add(a[2].mul(b[0])).add(a[3].mul(b[1])),
            a[0].mul(b[3]).add(a[1].mul(b[2])).sub(a[2].mul(b[1])).add(a[3].mul(b[0])))


# ---------------------------------------------------- §12 path (c): rope table
def rope_table(theta_num, theta_den, dh, npos, f_r=12):
    """The pinned rotary constants for a RoPE-trained checkpoint (spec v4.5
    §12 path (c)): for position p and pair i (< dh/2), c = round(cos(θ)·2^f_r)
    /2^f_r, s = round(sin(θ)·2^f_r)/2^f_r with θ = p · Θ^(−2i/dh), Θ =
    theta_num/theta_den. Correctly rounded from rigorous integer enclosures
    (fspec3.enclose): the enclosure at Q bits is tightened until it fits
    inside one rounding cell (a tie is impossible for irrational values).
    Returns [p][i] -> (c, s) Fractions (dyadic). Generated at EXPORT and
    stored in the container as the dyad tensor `rope_cs`."""
    from . import enclose as E
    Q = f_r + 40
    while True:
        ln_n = E._ln_fixed(theta_num, 0, Q); ln_d = E._ln_fixed(theta_den, 0, Q)
        lnth = (ln_n[0] - ln_d[1], ln_n[1] - ln_d[0])
        ok = True
        out = []
        for p in range(npos):
            row = []
            for i in range(dh // 2):
                num = -2 * i
                xlo = min(E.floor_div(num * lnth[0], dh), E.floor_div(num * lnth[1], dh))
                xhi = max(E.ceil_div(num * lnth[0], dh), E.ceil_div(num * lnth[1], dh))
                (tl, _), (_, th) = E._exp_fixed(xlo, -Q, Q), E._exp_fixed(xhi, -Q, Q)
                al, ah = tl * p, th * p                       # angle at 2^-Q
                (c0, c1), (s0, s1) = E._cos_sin_fixed(al, -Q, Q)
                (c2, c3), (s2, s3) = E._cos_sin_fixed(ah, -Q, Q)
                w = ah - al
                cl, ch = min(c0, c2) - w, max(c1, c3) + w
                sl, sh = min(s0, s2) - w, max(s1, s3) + w
                def rnd(lo, hi):
                    sh_ = Q - f_r
                    rlo = (lo + (1 << (sh_ - 1))) >> sh_
                    rhi = (hi + (1 << (sh_ - 1))) >> sh_
                    return rlo if rlo == rhi else None
                c = rnd(cl, ch); s = rnd(sl, sh)
                if c is None or s is None:
                    ok = False; break
                row.append((F(c, 1 << f_r), F(s, 1 << f_r)))
            if not ok:
                break
            out.append(row)
        if ok:
            return out
        Q += 32
        assert Q < f_r + 400, "rope_table: enclosure will not tighten"


def rope_pair(a, b, c, s):
    """Rotate-half pair with pinned (c, s): exact products."""
    return a * c - b * s, b * c + a * s

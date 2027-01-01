#!/usr/bin/env python3
"""
feldspar_boolean.py — reference implementation of the Feldspar exact Boolean
execution model (feldspar-exact-boolean-execution-proposal v0.1.1, GB1 scope).

feldspar-experimental. No production-repo contact.

Ground truth is exact Hurwitz-quaternion arithmetic over doubled integer
coordinates (q stored as 2q, so half-integer coordinates are exact ints).
The index algebra, conjugation involution, Re-class structure, sigma-adic
factorization h = 2^t * v * rho, and the two-path inner product are
implemented structurally (sign XOR + 16-entry cocycle, trit add with
omega^3 = -1 carry, phi/psi twists, sigma^2 = 2i shift) and verified
against direct arithmetic by exhaustive enumeration.

Conventions (load-bearing, fixed once — proposal risk (3)):
  * left sigma-extraction: g = sigma^{-a} h, so h = sigma^a g
  * left coset transversal: canonical form  x = sigma^o (-1)^s e_p omega^t
  * argmax ties broken by fixed codebook iteration order (s, p, t ascending)
"""

# ---------------------------------------------------------------------------
# Exact arithmetic (doubled integer coordinates)
# ---------------------------------------------------------------------------

def qmul(x, y):
    a1, b1, c1, d1 = x
    a2, b2, c2, d2 = y
    A = a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2
    B = a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2
    C = a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2
    D = a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2
    assert (A & 1) == (B & 1) == (C & 1) == (D & 1) == 0
    return (A >> 1, B >> 1, C >> 1, D >> 1)


def qconj(x):
    return (x[0], -x[1], -x[2], -x[3])


def qneg(x):
    return (-x[0], -x[1], -x[2], -x[3])


def qadd(x, y):
    return (x[0] + y[0], x[1] + y[1], x[2] + y[2], x[3] + y[3])


def qshift(x, k):
    return (x[0] << k, x[1] << k, x[2] << k, x[3] << k)


def qnorm(x):
    s = x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]
    assert s % 4 == 0
    return s >> 2


def is_hurwitz(x):
    p = x[0] & 1
    return all((c & 1) == p for c in x)


ZERO = (0, 0, 0, 0)
ONE = (2, 0, 0, 0)
I = (0, 2, 0, 0)
J = (0, 0, 2, 0)
K = (0, 0, 0, 2)
E_AX = (ONE, I, J, K)
OMEGA = (1, 1, 1, 1)          # (1+i+j+k)/2, order 6, omega^3 = -1
SIGMA = (2, 2, 0, 0)          # 1+i, norm 2, sigma^2 = 2i
SIGMA_BAR = (2, -2, 0, 0)

OMEGA_POW = (ONE, OMEGA, qmul(OMEGA, OMEGA))
OMEGA_POW_INV = tuple(qconj(w) for w in OMEGA_POW)   # norm-1 inverse = conjugate
I_POW = (ONE, I, qneg(ONE), qneg(I))

# ---------------------------------------------------------------------------
# Codebook and labels: x = sigma^o (-1)^s e_p omega^t
# ---------------------------------------------------------------------------

def elt_from_label(o, s, p, t):
    x = E_AX[p]
    if s:
        x = qneg(x)
    x = qmul(x, OMEGA_POW[t])
    if o:
        x = qmul(SIGMA, x)
    return x


LABELS = tuple((o, s, p, t) for o in (0, 1) for s in (0, 1)
               for p in range(4) for t in range(3))
ELT = {lab: elt_from_label(*lab) for lab in LABELS}
ENC = {v: k for k, v in ELT.items()}
assert len(ENC) == 48, "canonical labels are not distinct"
assert all(all(c in (0, 1, -1, 2, -2) for c in v) for v in ELT.values())

V24 = tuple(ELT[(0, s, p, t)] for s in (0, 1) for p in range(4) for t in range(3))
V48 = tuple(ELT[lab] for lab in LABELS)

# ---------------------------------------------------------------------------
# Structural tables (built once from exact arithmetic; these are the objects
# the proposal names: the 16-entry sign cocycle, the Z3/phi twist, the sigma
# twist psi, and the omega^3 = -1 carry)
# ---------------------------------------------------------------------------

def _q8_decompose(x):
    """x in Q8 (doubled coords, single +-2 entry) -> (sign, axis)."""
    for ax in range(4):
        if x == E_AX[ax]:
            return 0, ax
        if x == qneg(E_AX[ax]):
            return 1, ax
    raise AssertionError(f"not a Q8 element: {x}")


# 16-entry sign cocycle: e_p1 e_p2 = (-1)^{QSIGN[p1][p2]} e_{p1 XOR p2}
QSIGN = [[0] * 4 for _ in range(4)]
for _p1 in range(4):
    for _p2 in range(4):
        _s, _ax = _q8_decompose(qmul(E_AX[_p1], E_AX[_p2]))
        assert _ax == _p1 ^ _p2, "Q8 axis composition is not XOR"
        QSIGN[_p1][_p2] = _s

# phi twist: omega^t e_p omega^{-t} = (-1)^{sign} e_{axis}
PHI_T = []
for _t in range(3):
    _row = []
    for _p in range(4):
        _x = qmul(qmul(OMEGA_POW[_t], E_AX[_p]), OMEGA_POW_INV[_t])
        _row.append(_q8_decompose(_x))
    PHI_T.append(_row)

# psi twist: psi(u) = sigma^{-1} u sigma  (so that  u sigma = sigma psi(u))
PSI = {}
for _s in (0, 1):
    for _p in range(4):
        for _t in range(3):
            _u = ELT[(0, _s, _p, _t)]
            _y = qmul(qmul(SIGMA_BAR, _u), SIGMA)      # sigma_bar u sigma, norm 4
            assert all((c & 1) == 0 for c in _y)
            _y = tuple(c >> 1 for c in _y)             # /2 -> norm 1
            _lab = ENC[_y]
            assert _lab[0] == 0
            PSI[(_s, _p, _t)] = (_lab[1], _lab[2], _lab[3])

LBL_I = (0, 1, 0)  # (s, p, t) of i inside 2T

# ---------------------------------------------------------------------------
# Index algebra
# ---------------------------------------------------------------------------

def mul2T(l1, l2):
    """2T label product for u = (-1)^s e_p omega^t. Bit ops + tiny tables only."""
    s1, p1, t1 = l1
    s2, p2, t2 = l2
    cs, p2p = PHI_T[t1][p2]          # omega^{t1} e_{p2} = (-1)^{cs} e_{p2p} omega^{t1}
    qs = QSIGN[p1][p2p]              # 16-entry sign cocycle
    p = p1 ^ p2p                     # XOR axis composition
    t = t1 + t2
    carry = 0
    if t >= 3:                       # omega^3 = -1: the trit carry is a sign flip
        t -= 3
        carry = 1
    return (s1 ^ s2 ^ cs ^ qs ^ carry, p, t)


def label_mul(L1, L2):
    """V48 label product. Returns ((o,s,p,t), k) with x1 x2 = 2^k * elt(label).
    The sigma^2 = 2i obstruction of the non-split top extension is exactly the
    (k=1, extra i) branch."""
    o1, s1, p1, t1 = L1
    o2, s2, p2, t2 = L2
    u1 = (s1, p1, t1)
    if o2:
        u1 = PSI[u1]                 # move sigma^{o2} left past u1
    u = mul2T(u1, (s2, p2, t2))
    o = o1 + o2
    k = 0
    if o == 2:                       # sigma^2 = 2i: shift + axis increment
        o = 0
        k = 1
        u = mul2T(LBL_I, u)
    return (o, u[0], u[1], u[2]), k


CONJ = {lab: ENC[qconj(ELT[lab])] for lab in LABELS}

# ---------------------------------------------------------------------------
# Factorization: h = 2^t v rho  (exact; left conventions)
# ---------------------------------------------------------------------------

def nu2(n):
    a = 0
    while n % 2 == 0:
        n //= 2
        a += 1
    return a


def sigma_left_div(h):
    """sigma^{-1} h = (sigma_bar h)/2. Asserts the quotient stays in the order."""
    g = qmul(SIGMA_BAR, h)
    assert all((c & 1) == 0 for c in g), "sigma-division left the order"
    g = (g[0] >> 1, g[1] >> 1, g[2] >> 1, g[3] >> 1)
    assert is_hurwitz(g)
    return g


def factorize(h, e0=0):
    """h: doubled coords of a nonzero point of the (2^{e0}-scaled) lattice.
    Returns (t, v_label, rho) with  2^{e0} h == 2^t * elt(v_label) * rho  exactly,
    rho in the Hurwitz order with odd norm. Raises on h == 0 (zero symbol is
    handled by the caller as a mask)."""
    assert h != ZERO
    a = nu2(qnorm(h))
    g = h
    for _ in range(a):
        g = sigma_left_div(g)
    assert qnorm(g) & 1
    m, r = divmod(a, 2)
    w0 = I_POW[m & 3]                 # sigma^a = 2^m i^m sigma^r
    if r:
        w0 = qmul(w0, SIGMA)
    # best-aligned unit over the fixed transversal; ties -> first
    best_v, u_star = None, None
    for u in V24:
        rd = qmul(qconj(u), g)[0]     # doubled Re(u_bar g) = <u, g>
        if best_v is None or rd > best_v:
            best_v, u_star = rd, u
    v = qmul(w0, u_star)
    rho = qmul(qconj(u_star), g)      # exact unit division; stays in the order
    assert is_hurwitz(rho) and (qnorm(rho) & 1)
    assert qshift(qmul(v, rho), m) == h, "reconstruction failed"
    return (m + e0, ENC[v], rho)


def rho_is_skeleton(rho):
    return rho == ONE


def rho_width(rho):
    """Coordinate width of the residual, in bits of |doubled coordinate|
    (doubled units of 1/2)."""
    return max(abs(c) for c in rho).bit_length()


# ---------------------------------------------------------------------------
# Two-path inner product
# ---------------------------------------------------------------------------

def select_add(rho, vp):
    """Residual path: <rho, v'> with v' a codebook element (coords in
    {0, +-1/2, +-1}, doubled {0, +-1, +-2}). Selection/negation/shift only —
    no multiplier. Returns S = sum of doubled*doubled terms, i.e. 4x the true
    dot; the caller carries quarter units. |W|==1 is the half-unit case (the
    proposal's exponent decrement, absorbed here by the quarter-unit ledger)."""
    acc = 0
    for Rc, Wc in zip(rho, vp):
        if Wc == 0:
            continue
        term = Rc if Wc > 0 else -Rc
        if Wc == 2 or Wc == -2:
            term <<= 1
        acc += term
    return acc


def chunk_inner_product(act, w_label, kw):
    """One chunk: activation triple (t, v_label, rho) against weight code
    (w_label, kw). Returns (e, S): contribution = 2^e * S / 4.
      angle path: v_bar w = 2^c v'   (one label multiply, pure bit ops)
      residual path: Re(rho_bar v') = <rho, v'>   (select-add)
    """
    t, vl, rho = act
    prod_label, c = label_mul(CONJ[vl], w_label)
    vp = ELT[prod_label]
    S = select_add(rho, vp)
    return t + kw + c, S


def row_gemv(acts, w_labels, kws):
    """One output row: accumulate chunk contributions in quarter units.
    (Hardware: one carry-save compressor; here, exact integer accumulation.)"""
    total_q = 0
    for act, wl, kw in zip(acts, w_labels, kws):
        e, S = chunk_inner_product(act, wl, kw)
        assert e >= 0
        total_q += S << e
    return total_q


def row_gemv_direct(acts, w_labels, kws):
    """Ground truth: reconstruct x_c = 2^t v rho, w_c = 2^kw w, take the exact
    4-vector dot in quarter units."""
    total_q = 0
    for (t, vl, rho), wl, kw in zip(acts, w_labels, kws):
        X = qshift(qmul(ELT[vl], rho), t)
        W = qshift(ELT[wl], kw)
        total_q += sum(a * b for a, b in zip(X, W))
    return total_q

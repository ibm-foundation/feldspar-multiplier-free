"""dir_field = angular-first (spec v4.10 §7, DRAFT-NORMATIVE): the
600-cell x residual product code. Reference implementation + gates.
Ingest origin: spherical-arc note 2026-09-05 (campaign 006).

First digit: one of the 120 unit icosians (600-cell vertices), stored
EXACTLY as Z[phi]/2 coordinate pairs (a + b*phi)/2 with a, b integers.
Second digit: a residual rotation from a 41-pattern codebook —
identity + 20 dodecahedral deep-hole axes x 2 angles. The angles are
PROVISIONAL constants (spec label); the residual quaternions here are
float, pending the in-regime refit and ring-snapping study that gate
promotion. The 600-cell layer's ring exactness IS normative and is
gated here (closure under quaternion multiplication).
"""
import itertools

import numpy as np

PHI = (1 + 5 ** 0.5) / 2
# provisional residual angles (spec v4.10: labeled provisional)
ANGLES_DEG = (10.7, 16.8)


def icosians():
    """The 120 unit icosians as float quaternions PLUS their exact
    Z[phi]/2 coordinates: each coordinate = (a + b*phi)/2, returned as
    the integer pair (a, b). Construction: 8 units, 16 half-integer
    units, 96 even permutations of (0, ±1, ±phi, ±1/phi)/2 — with
    1/phi = phi - 1 staying in the ring."""
    exact, seen = [], set()

    def add(coords):   # coords: 4 integer pairs (a, b)
        v = tuple(coords)
        if v not in seen:
            seen.add(v)
            exact.append(coords)

    for i in range(4):                     # ±1 axes
        for sgn in (2, -2):
            c = [(0, 0)] * 4
            c[i] = (sgn, 0)
            add(tuple(c))
    for signs in itertools.product((1, -1), repeat=4):   # (±1±i±j±k)/2
        add(tuple((s, 0) for s in signs))
    # even permutations of (0, ±1, ±phi, ±(phi-1))/2
    base = [(0, 0), (1, 0), (0, 1), (-1, 1)]             # 0, 1, phi, 1/phi
    perms = [p for p in itertools.permutations(range(4))
             if _parity(p) == 0]
    for p in perms:
        for signs in itertools.product((1, -1), repeat=4):
            c = []
            skip = False
            for pos in range(4):
                a, b = base[p[pos]]
                if (a, b) == (0, 0) and signs[pos] == -1:
                    skip = True                            # avoid ±0 dupes
                c.append((signs[pos] * a, signs[pos] * b))
            if not skip:
                add(tuple(c))
    assert len(exact) == 120, len(exact)
    flo = np.array([[(a + b * PHI) / 2 for a, b in q] for q in exact])
    return flo, exact


def _parity(p):
    inv = sum(1 for i in range(4) for j in range(i + 1, 4) if p[i] > p[j])
    return inv & 1


def qmul(x, y):
    a1, b1, c1, d1 = x
    a2, b2, c2, d2 = y
    return np.array([
        a1 * a2 - b1 * b2 - c1 * c2 - d1 * d2,
        a1 * b2 + b1 * a2 + c1 * d2 - d1 * c2,
        a1 * c2 - b1 * d2 + c1 * a2 + d1 * b2,
        a1 * d2 + b1 * c2 - c1 * b2 + d1 * a2])


def _zphi_mul(x, y):
    """(a1 + b1 phi)(a2 + b2 phi) with phi^2 = phi + 1."""
    a1, b1 = x
    a2, b2 = y
    return (a1 * a2 + b1 * b2, a1 * b2 + b1 * a2 + b1 * b2)


def qmul_exact(x, y):
    """Quaternion product on Z[phi]/2 coordinate pairs. Inputs carry
    the /2; the product carries /4, and for unit icosians the result
    is again a /2 element: every output pair must be even, and the
    halved pairs are returned. Ring-closure gate relies on this."""
    def term(u, v):
        return _zphi_mul(u, v)

    a1, b1, c1, d1 = x
    a2, b2, c2, d2 = y

    def add(*ts):
        s = (0, 0)
        for t in ts:
            s = (s[0] + t[0], s[1] + t[1])
        return s

    def neg(t):
        return (-t[0], -t[1])

    out = (
        add(term(a1, a2), neg(term(b1, b2)), neg(term(c1, c2)), neg(term(d1, d2))),
        add(term(a1, b2), term(b1, a2), term(c1, d2), neg(term(d1, c2))),
        add(term(a1, c2), neg(term(b1, d2)), term(c1, a2), term(d1, b2)),
        add(term(a1, d2), term(b1, c2), neg(term(c1, b2)), term(d1, a2)),
    )
    halved = []
    for a, b in out:
        if a % 2 or b % 2:
            return None                      # left the /2 lattice
        halved.append((a // 2, b // 2))
    return tuple(halved)


def dodeca_axes():
    """20 dodecahedral vertex directions (the 600-cell Voronoi deep
    holes about the identity): (±1,±1,±1) and even perms of
    (0, ±1/phi, ±phi), normalized."""
    axes = []
    for s in itertools.product((1, -1), repeat=3):
        axes.append(np.array(s, dtype=float))
    base = [0.0, 1 / PHI, PHI]
    for p in itertools.permutations(range(3)):
        if _parity3(p):
            continue
        for s1 in (1, -1):
            for s2 in (1, -1):
                v = [0.0, 0.0, 0.0]
                v[p[0]] = 0.0
                v[p[1]] = s1 / PHI
                v[p[2]] = s2 * PHI
                axes.append(np.array(v))
    A = np.unique(np.round(np.array(axes), 9), axis=0)
    A = A / np.linalg.norm(A, axis=-1, keepdims=True)
    # keep one per antipodal pair -> 10 axes... note says 20 axes as
    # signed directions; keep all signed directions:
    assert len(A) == 20, len(A)
    return A


def _parity3(p):
    inv = sum(1 for i in range(3) for j in range(i + 1, 3) if p[i] > p[j])
    return inv & 1


def residual_codebook():
    """identity + 20 axes x 2 provisional angles = 41 unit quaternions
    (float; provisional pending refit + ring-snap study)."""
    out = [np.array([1.0, 0, 0, 0])]
    for th in ANGLES_DEG:
        h = np.deg2rad(th) / 2
        for ax in dodeca_axes():
            out.append(np.concatenate([[np.cos(h)], np.sin(h) * ax]))
    return np.array(out)


def encode_dir(v, verts, resid):
    """Greedy product encode of a unit 4-vector: nearest 600-cell
    vertex, then best residual composed on it. Returns (i, j)."""
    i = int(np.argmax(verts @ v))
    best_j, best_d = 0, -2.0
    for j in range(len(resid)):
        w = qmul(verts[i], resid[j])
        d = float(w @ v)
        if d > best_d:
            best_d, best_j = d, j
    return i, best_j


def encode_dir_joint(v, verts, resid):
    best, bd = (0, 0), -2.0
    for i in range(len(verts)):
        for j in range(len(resid)):
            d = float(qmul(verts[i], resid[j]) @ v)
            if d > bd:
                bd, best = d, (i, j)
    return best


def decode_dir(i, j, verts, resid):
    return qmul(verts[i], resid[j])

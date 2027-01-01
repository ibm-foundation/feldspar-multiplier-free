"""Exact Hurwitz-order arithmetic (spec v3.0 §2).

Elements of the Hurwitz order H are stored in DOUBLED integer coordinates:
x = (a0 + a1*i + a2*j + a3*k)/2 as the tuple (a0,a1,a2,a3), all four even
(integer point) or all four odd (half-integer point). All arithmetic is
exact over Python ints; nothing here touches floats.
"""

ZERO_D = (0, 0, 0, 0)
ONE_D = (2, 0, 0, 0)
BETA_D = (-2, -2, 0, 0)   # beta = -(1+i), Nrd 2  (spec v3.0 §2)
BBAR_D = (-2, 2, 0, 0)    # conj(beta) = -1+i; beta^-1 = bbar/2


def qmul(a, b):
    """Plain quaternion product of two integer 4-tuples (no halving)."""
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return (a0*b0 - a1*b1 - a2*b2 - a3*b3,
            a0*b1 + a1*b0 + a2*b3 - a3*b2,
            a0*b2 - a1*b3 + a2*b0 + a3*b1,
            a0*b3 + a1*b2 - a2*b1 + a3*b0)


def hmul(a, b):
    """Product in doubled coordinates: doubled(x*y) from doubled(x), doubled(y)."""
    p = qmul(a, b)
    assert all(c % 2 == 0 for c in p), (a, b, p)
    return (p[0] // 2, p[1] // 2, p[2] // 2, p[3] // 2)


def hconj(a):
    return (a[0], -a[1], -a[2], -a[3])


def hneg(a):
    return (-a[0], -a[1], -a[2], -a[3])


def hadd(a, b):
    return (a[0]+b[0], a[1]+b[1], a[2]+b[2], a[3]+b[3])


def hsub(a, b):
    return (a[0]-b[0], a[1]-b[1], a[2]-b[2], a[3]-b[3])


def nrd(a):
    """Reduced norm; an integer for every element of H."""
    s = a[0]*a[0] + a[1]*a[1] + a[2]*a[2] + a[3]*a[3]
    assert s % 4 == 0, a
    return s // 4


def is_hurwitz(a):
    """Doubled tuple denotes an element of H: all even or all odd."""
    p = a[0] & 1
    return (a[1] & 1) == p and (a[2] & 1) == p and (a[3] & 1) == p

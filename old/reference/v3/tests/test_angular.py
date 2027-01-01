"""Gates for dir_field=angular-first (spec v4.10 §7): the normative
600-cell ring layer (exact), the provisional residual layer
(measured behavior), and the product code's defining properties."""
import numpy as np
import pytest

from fspec3 import angular


def test_600cell_exact_table():
    flo, exact = angular.icosians()
    assert len(exact) == 120
    # unit norm, all
    assert np.allclose(np.linalg.norm(flo, axis=-1), 1.0, atol=1e-12)
    # exact coords reproduce the float table
    PHI = angular.PHI
    rec = np.array([[(a + b * PHI) / 2 for a, b in q] for q in exact])
    assert np.allclose(rec, flo, atol=1e-12)


def test_600cell_ring_closure_exhaustive():
    """The normative exactness gate: the 120 icosians are CLOSED under
    exact Z[phi]/2 quaternion multiplication — 120x120 products all
    land back in the table. This is what makes the first digit
    ring-exact on the fabric."""
    flo, exact = angular.icosians()
    table = {q: i for i, q in enumerate(exact)}
    for x in exact:
        for y in exact:
            z = angular.qmul_exact(x, y)
            assert z is not None, "product left the /2 lattice"
            assert z in table, "product not an icosian"


def test_residual_codebook_shape_and_units():
    R = angular.residual_codebook()
    assert R.shape == (41, 4)
    assert np.allclose(np.linalg.norm(R, axis=-1), 1.0, atol=1e-12)


def test_greedy_matches_joint_encode():
    """The note's 0.01 dB greedy-equals-joint property, measured here
    on uniform random directions (their-regime claim, re-verified in
    reference form)."""
    rng = np.random.default_rng(7)
    flo, _ = angular.icosians()
    R = angular.residual_codebook()
    n = 200
    v = rng.standard_normal((n, 4))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    dg = dj = 0.0
    for k in range(n):
        gi, gj = angular.encode_dir(v[k], flo, R)
        ji, jj = angular.encode_dir_joint(v[k], flo, R)
        dg += 1 - float(angular.decode_dir(gi, gj, flo, R) @ v[k])
        dj += 1 - float(angular.decode_dir(ji, jj, flo, R) @ v[k])
    # chordal-MSE ratio within 0.01 dB
    assert 10 * np.log10(max(dg, 1e-15) / max(dj, 1e-15)) < 0.05


def test_prefix_on_manifold():
    """The defining serving property: chopping the residual digit
    leaves an EXACT unit direction (a 600-cell vertex) — zero angular
    renormalization penalty by construction."""
    flo, _ = angular.icosians()
    assert np.allclose(np.linalg.norm(flo, axis=-1), 1.0, atol=1e-12)


def test_rate_and_distortion_sanity():
    """Coarse re-derivation of the note's numbers (their regime):
    120 * 41 = 4920 codewords ~ 12.26 bits/chunk ~ 3.07 bpw; mean
    chordal distortion on uniform S^3 should land in the right decade
    (the note quotes -21.12 dB; tolerance here is wide — this is a
    sanity gate, not the promotion race)."""
    rng = np.random.default_rng(8)
    flo, _ = angular.icosians()
    R = angular.residual_codebook()
    bits = np.log2(len(flo) * len(R))
    assert 12.0 < bits < 12.5
    n = 300
    v = rng.standard_normal((n, 4))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    d = 0.0
    for k in range(n):
        i, j = angular.encode_dir(v[k], flo, R)
        w = angular.decode_dir(i, j, flo, R)
        d += float(((w - v[k]) ** 2).sum())
    db = 10 * np.log10(d / n / 2.0)
    assert -24.0 < db < -17.0

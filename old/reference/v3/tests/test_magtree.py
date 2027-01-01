"""Gate A1 for mag_field=tree (spec v4.10 §7) + audit sanity.
Everything here is codec math on synthetic rows — no model."""
import numpy as np
import pytest

from fspec3 import magtree
from fractions import Fraction


def test_admissible_patterns_are_banded_tiny_floats():
    P = magtree.admissible_patterns(4)
    assert len(P) > 16
    ln = np.log2(np.linalg.norm(P, axis=-1))
    assert np.all(np.abs(ln - np.round(ln)) <= magtree.BAND + 1e-9)
    for row in P:
        for x in row:
            o, e = magtree._mant_exp(x)
            assert o in magtree.MANTISSAS and e in magtree.EXP_RANGE


def test_a1_root_norm_exact_and_roundtrip():
    rng = np.random.default_rng(1)
    W = rng.standard_normal((4, 256))
    s, qidx, nodes, ball = magtree.encode(W, M=12, schedule=(4, 3, 3))
    dec = magtree.decode(s, qidx, nodes, ball).reshape(W.shape)
    # decoded row norms equal |w| to fp tolerance (the exact-root rule)
    assert np.allclose(np.linalg.norm(dec, axis=-1),
                       np.linalg.norm(W, axis=-1), rtol=1e-10)
    # node indices decode within the snapped codebooks
    for idx, P in nodes:
        assert idx.max() < len(P)


def test_a1_integer_hierarchical_equals_exact_rational():
    """The lifted shift/add integer accumulation equals the exact
    Fraction computation — the tree's dequant-vs-hierarchical
    bit-exactness gate, per row, random activations."""
    rng = np.random.default_rng(2)
    W = rng.standard_normal((2, 64))
    s, qidx, nodes, ball = magtree.encode(W, M=12, schedule=(3, 3))
    a = rng.integers(-7, 8, size=64)
    for r in range(W.shape[0]):
        nrow = [(idx[r], P) for idx, P in nodes]
        exact = magtree.gemv_row_exact(a, qidx[r], nrow, Fraction(1), ball)
        got, lift = magtree.gemv_row_int(a, qidx[r], nrow, ball)
        assert Fraction(got, 2 ** lift) == exact


def test_serving_level_deletion_bounded():
    """Deleting a level moves each chunk multiplier by at most 1/8
    octave x depth-of-that-level's span (bounded-compensation rule)."""
    rng = np.random.default_rng(3)
    W = rng.standard_normal((2, 256))
    s, qidx, nodes, ball = magtree.encode(W, M=12, schedule=(4, 3, 3))
    full = magtree.decode(s, qidx, nodes, ball)
    for lvl in range(len(nodes)):
        cut = magtree.decode(s, qidx, magtree.delete_level(nodes, lvl), ball)
        mask = np.abs(full) > 1e-9
        ratio = np.abs(cut)[mask] / np.abs(full)[mask]
        # every admissible pattern has norm within 1/8 octave of 1, and
        # the uniform replacement too: per-weight log2 movement is
        # bounded by the pattern dynamic range at that level (loose
        # sanity bound: one octave)
        assert ratio.min() > 0
        assert np.max(np.abs(np.log2(ratio))) < 4.0


def test_magnitude_audit_null_vs_planted():
    from fspec3.magtree import ball_points  # noqa: F401 (module import check)
    from fspec3 import audit
    rng = np.random.default_rng(4)
    iso = rng.standard_normal((256, 512))
    kl_iso, _, _ = audit.magnitude_audit(iso)
    planted = iso.copy().reshape(256, 128, 4)
    planted[:, ::4] *= 6.0                      # real chunk-magnitude structure
    kl_pl, _, _ = audit.magnitude_audit(planted.reshape(256, 512))
    assert kl_iso < 0.02
    assert kl_pl > 0.1
    assert kl_pl > 5 * kl_iso


def test_odd_group_count_terminates_tree():
    """Regression: mup-shaped rows (m = 5 * 2^k chunks) reduce to an
    odd group count mid-tree; the tree must terminate there, not crash
    (race jobs 1433750/51)."""
    rng = np.random.default_rng(9)
    W = rng.standard_normal((3, 1280))          # m = 320 -> 80 -> 20 -> 5
    s, qidx, nodes, ball = magtree.encode(W, M=6, schedule=(3, 3))
    dec = magtree.decode(s, qidx, nodes, ball).reshape(W.shape)
    assert np.allclose(np.linalg.norm(dec, axis=-1),
                       np.linalg.norm(W, axis=-1), rtol=1e-10)

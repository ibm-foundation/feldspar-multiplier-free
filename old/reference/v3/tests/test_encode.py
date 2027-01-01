"""Quantizer, glue, truncation/promotion, and .fs3 stream round-trips."""
import numpy as np
import pytest

from fspec3 import (ATTN_NONE, CLASSES, ZERO, encode_rows, decode_rows,
                    write_fs3, read_fs3, value_f)
from fspec3.numeral import DIGITS_D
from fspec3.hurwitz import hmul, BETA_D

RNG = np.random.default_rng(20260809)
W = RNG.normal(0, 0.05, size=(12, 64))     # 12 rows x 16 chunks


def _mse(rows):
    return float(((decode_rows(rows) - W) ** 2).mean())


def test_stream_roundtrip_all_classes():
    for name in CLASSES:
        rows = encode_rows(W, name)
        blob = write_fs3(rows, name, attn=ATTN_NONE)
        rows2, name2, menu2, attn2 = read_fs3(blob)
        assert attn2 == ATTN_NONE
        assert name2 == name and menu2 == 0
        for a, b in zip(rows, rows2):
            assert a.e == b.e and a.syms == b.syms
        assert np.array_equal(decode_rows(rows), decode_rows(rows2))


def test_mse_monotone_in_rate():
    order = ["C0-", "C0", "C1g", "C1", "C2g", "C2"]   # by bits/weight
    mses = [_mse(encode_rows(W, n)) for n in order]
    for lo, hi, a, b in zip(order, order[1:], mses, mses[1:]):
        assert b <= a * 1.02, (lo, hi, a, b)
    # ~3 dB per half bit/weight is the design slope; just require real gain
    assert mses[-1] < 0.5 * mses[0]


def test_glue_congruence():
    rows = encode_rows(W, "C1g")
    for row in rows:
        for m in range(0, len(row.syms), 2):
            (_, a), (_, b) = row.syms[m], row.syms[m + 1]
            if a is not ZERO and b is not ZERO:
                assert a.tail[0] == b.tail[0]


def test_glue_never_beats_unglued_same_T():
    # C1's codebook is C1g without the shared-digit constraint, so an
    # exact encoder can only do better without glue.
    assert _mse(encode_rows(W, "C1")) <= _mse(encode_rows(W, "C1g")) + 1e-12


def test_truncation_monotone():
    rows = encode_rows(W, "C2")
    errs = [float(((decode_rows(rows, drop=m) - W) ** 2).mean())
            for m in range(3)]
    assert errs[0] <= errs[1] <= errs[2]


def test_promotion_is_prefix_restoration():
    """Append-only invariant (spec §6, framing §6): promotion from the
    drop-m view to drop-(m-1) adds exactly the stored digit's positional
    contribution 2^(e+o) beta^(t+m-1) d_{m-1}; surviving symbols are
    untouched. Dyadic values, so float comparison is exact."""
    rows = encode_rows(W, "C2")
    checked = 0
    for row in rows:
        for o, cw in row.syms:
            if cw is ZERO:
                continue
            for m in (1, 2):
                coarse = np.array(value_f(cw, drop=m))
                fine = np.array(value_f(cw, drop=m - 1))
                term = DIGITS_D[cw.tail[m - 1]]
                for _ in range(cw.t + m - 1):
                    term = hmul(BETA_D, term)
                delta = np.array(term) / 2.0
                assert np.array_equal(fine - coarse, delta)
                checked += 1
    assert checked > 100


def test_centroid_term():
    """v3.1-note E2, independently verified (verify_v31_note.py): the
    dropped-suffix bias is exactly-known and serve-time removable."""
    from fspec3.encode import CENTROID
    # closed forms quoted in the change note
    assert np.array_equal(CENTROID[0][1], [0.5, 0.25, 0.25, 0.0])
    assert np.array_equal(CENTROID[1][1], [-0.25, -0.75, -0.25, -0.25])
    rng = np.random.default_rng(11)
    U = rng.uniform(-1.0, 1.0, (16, 64))
    rows = encode_rows(U, "C2")
    assert np.array_equal(decode_rows(rows), decode_rows(rows, centroid=True))
    for m in (1, 2):
        raw = float(((decode_rows(rows, drop=m) - U) ** 2).mean())
        cor = float(((decode_rows(rows, drop=m, centroid=True) - U) ** 2)
                    .mean())
        assert cor < raw, (m, raw, cor)


def test_fixed_e_and_menu():
    rows = encode_rows(W, "C0", menu_id=2, e=-4)      # cross8+zero
    for row in rows:
        assert row.e == -4
        for _, cw in row.syms:
            assert cw is ZERO or cw.u < 8
    with pytest.raises(TypeError):
        write_fs3(rows, "C0", menu_id=2)          # no attn declaration
    blob = write_fs3(rows, "C0", attn=ATTN_NONE, menu_id=2)
    rows2, _, menu, _ = read_fs3(blob)
    assert menu == 2
    assert np.array_equal(decode_rows(rows), decode_rows(rows2))


def test_canonical_scale_split_is_exact_and_canonical():
    """Spec v4.4 §4: the (e, o) relabeling is value-preserving, and the
    searched-exponent path emits the canonical representative."""
    from fspec3 import canonicalize_row
    from fspec3.encode import RowEncoding

    # narrow-band rows: live octaves sit above 0, so canonicalization
    # actually has work to do (wide rows already span the full menu).
    rng = np.random.default_rng(4242)
    N = rng.normal(0, 1.0, size=(24, 32))

    for rc in ("C0", "C1", "C2"):
        rows = encode_rows(N, rc)
        for row in rows:
            live = [o for (o, cw) in row.syms if cw is not ZERO]
            assert not live or min(live) == 0, \
                f"{rc}: searched-e path left a non-canonical split"
            if not live:
                assert row.e == 0, "all-ZERO row must pin e = 0"

    # every feasible split decodes identically to the canonical one
    for rc in ("C0", "C2"):
        rows = encode_rows(N, rc, e=-3)          # pinned e: uncanonicalized
        ref = decode_rows(rows)
        canon = [canonicalize_row(r) for r in rows]
        assert np.array_equal(decode_rows(canon), ref)
        for r0, r1 in zip(rows, canon):
            # relabeling only: head unit, twist, tail digits untouched
            assert [cw for (_, cw) in r0.syms] == [cw for (_, cw) in r1.syms]
            for (o0, cw), (o1, _) in zip(r0.syms, r1.syms):
                if cw is not ZERO:
                    assert r0.e + o0 == r1.e + o1

    # explicitly pinned e is honored exactly
    for row in encode_rows(N, "C0", e=-3):
        assert row.e == -3

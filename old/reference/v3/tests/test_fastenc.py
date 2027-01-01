"""Fast encoder must reproduce the exhaustive reference's objective
value exactly (up to fp reassociation) for every class."""
import numpy as np

from fspec3 import CLASSES, encode_rows, decode_rows
from fspec3.fastenc import decode_tensor, encode_tensor

RNG = np.random.default_rng(99)
W = RNG.normal(0, 0.05, size=(10, 32))


def _sse(rows):
    return float(((decode_rows(rows) - W) ** 2).sum())


def test_fastenc_matches_reference_cost():
    for name in CLASSES:
        ref = encode_rows(W, name)
        fast = encode_tensor(W, name, row_block=4)
        a, b = _sse(ref), _sse(fast)
        assert abs(a - b) <= 1e-9 * max(1.0, a), (name, a, b)
        assert [r.e for r in ref] == [r.e for r in fast], name


def test_fastenc_fixed_e():
    ref = encode_rows(W, "C1", e=-4)
    fast = encode_tensor(W, "C1", e=-4)
    assert abs(_sse(ref) - _sse(fast)) <= 1e-9
    for r in fast:
        assert r.e == -4


def test_decode_tensor_matches_reference_serving():
    rows = encode_tensor(W, "C2")
    for drop in (0, 1, 2):
        for cent in (False, True):
            ref = decode_rows(rows, drop=drop, centroid=cent)
            fast = np.vstack([decode_tensor(rows, "C2", drop=drop,
                                            centroid=cent)])
            assert np.array_equal(ref, fast), (drop, cent)


def test_fastenc_glue_congruence():
    rows = encode_tensor(W, "C2g", row_block=3)
    for row in rows:
        for m in range(0, len(row.syms), 2):
            (_, a), (_, b) = row.syms[m], row.syms[m + 1]
            if a is not None and b is not None:
                assert a.tail[0] == b.tail[0]

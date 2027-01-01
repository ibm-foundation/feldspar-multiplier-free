"""Ternary tensor-class profile (ternary.py) — gate G-T1, reference half:
pack/unpack and stream round-trip identity on the full depth ladder,
NAF canonical form, chunk codebook, prefix truncation, rate figures, and
the container manifest carrying the new class ids unchanged."""
import math
from itertools import product

import numpy as np
import pytest

from fspec3 import (ATTN_NONE, CLASSES, TERNARY_CLASSES,
                    encode_rows, decode_rows, write_fs3, read_fs3,
                    enumerate_codebook, bits_per_weight,
                    fixed_bits_per_weight, code_count, value_f)
from fspec3.ternary import (TritChunk, to_naf, is_naf, naf_strings,
                            pack_trits, unpack_trits, value_of, value2_of,
                            enumerate_ternary_codebook, packed_row_bytes,
                            effective_bpw, MAX_TRIT_BYTE)
from fspec3.fastenc import encode_tensor, decode_tensor, decode_tensor_mixed
from fspec3.rateclass import CLASS_IDS as _IDS

RNG = np.random.default_rng(20260819)
W = RNG.normal(0, 0.05, size=(12, 64))     # 12 rows x 16 chunks


def test_class_ids_appended_not_renumbered():
    assert _IDS["T1"] == 10 and _IDS["T2"] == 11
    assert [_IDS[n] for n in ("C0-", "C0", "C1g", "C1", "C2g", "C2",
                              "C3g", "C3", "C4g", "C4")] == list(range(10))
    assert TERNARY_CLASSES == ["T1", "T2"]
    for n in TERNARY_CLASSES:
        rc = CLASSES[n]
        assert rc.ternary and not rc.glue and rc.T == 0 and not rc.twist_free


def test_naf_is_canonical_and_bounded_carry():
    # every redundant depth-d string whose value fits maps to exactly one
    # NAF string of the same depth and value; the ones that do not fit are
    # refused, never rounded (proposal risk 3)
    for d in (1, 2, 3, 4):
        naf = set(naf_strings(d))
        vals = {}
        for s in product((-1, 0, 1), repeat=d):
            try:
                c = to_naf(s)
            except ValueError:
                # only strings whose value has a longer NAF may fail
                v = value_of(s)
                assert all(abs(value_of(n) - v) > 1e-12 for n in naf)
                continue
            assert c in naf and value_of(c) == value_of(s)
            vals.setdefault(value_of(c), set()).add(c)
        assert all(len(v) == 1 for v in vals.values())   # unique per value
        assert len(vals) == len(naf)
    # the depth-2 value set is the five values the design note states
    assert sorted(value_of(s) for s in naf_strings(2)) == [-1, -.5, 0, .5, 1]
    with pytest.raises(ValueError):
        to_naf((1, 1))            # 3/2 needs three planes
    assert to_naf((1, -1)) == (0, 1)


def test_pack_unpack_identity_and_invalid_byte():
    for n in (0, 1, 4, 5, 6, 64, 1023):
        trits = [int(t) for t in RNG.integers(-1, 2, size=n)]
        b = pack_trits(trits)
        assert len(b) == packed_row_bytes(n)
        assert all(x <= MAX_TRIT_BYTE for x in b)
        assert unpack_trits(b, n) == trits
    with pytest.raises(ValueError):
        unpack_trits(bytes([243]), 5)


def test_chunk_codebook_shape_and_values():
    for d, m in ((1, 3), (2, 5)):
        vals, syms = enumerate_ternary_codebook(d)
        assert vals.shape == (m ** 4, 4) and len(syms) == m ** 4
        assert len({tuple(v) for v in vals}) == m ** 4        # distinct
        assert all(o == 0 and isinstance(ch, TritChunk) and ch.depth == d
                   for o, ch in syms)
        rc = CLASSES[f"T{d}"]
        v2, s2 = enumerate_codebook(rc)
        assert np.array_equal(v2, vals) and s2 == syms
        assert code_count(rc) == m ** 4
        # doubled integer convention agrees with the float value
        for _, ch in syms:
            assert tuple(2 * x for x in ch.value_f()) == ch.value2()


def test_stream_roundtrip_depth_ladder_and_mixed_rows():
    for name in TERNARY_CLASSES:
        rows = encode_rows(W, name)
        blob = write_fs3(rows, name, attn=ATTN_NONE)
        rows2, name2, menu2, attn2 = read_fs3(blob)
        assert (name2, menu2, attn2) == (name, 0, ATTN_NONE)
        for a, b in zip(rows, rows2):
            assert a.e == b.e and a.syms == b.syms and a.rc == b.rc
        assert np.array_equal(decode_rows(rows), decode_rows(rows2))
        # size = header + per-row (2 + depth * padded plane bytes)
        d = CLASSES[name].depth
        hdr = 4 + 4 + 5 + len(ATTN_NONE.note.encode()) + 8
        assert len(blob) == hdr + W.shape[0] * (2 + d * packed_row_bytes(64))
    # per-row depth mixing (the rate-matching axis): T2 default, some T1
    rows = []
    for r in range(W.shape[0]):
        cn = "T1" if r % 3 == 0 else "T2"
        rr = encode_rows(W[r:r + 1], cn)[0]
        rr.rc = cn if cn != "T2" else None
        rows.append(rr)
    blob = write_fs3(rows, "T2", attn=ATTN_NONE)
    rows2, name2, _, _ = read_fs3(blob)
    assert name2 == "T2"
    for a, b in zip(rows, rows2):
        assert a.e == b.e and a.syms == b.syms and a.rc == b.rc
    n_t1 = sum(1 for r in range(W.shape[0]) if r % 3 == 0)
    hdr = 4 + 4 + 5 + len(ATTN_NONE.note.encode()) + 8
    assert len(blob) == hdr + W.shape[0] * 2 + \
        (W.shape[0] + (W.shape[0] - n_t1)) * packed_row_bytes(64)
    assert np.array_equal(decode_tensor_mixed(rows2, "T2"), decode_rows(rows))


def test_one_family_per_stream():
    rows = encode_rows(W, "T1")
    bad = encode_rows(W[:1], "C0")[0]
    bad.rc = "C0"
    with pytest.raises(AssertionError):
        write_fs3(rows[:-1] + [bad], "T1", attn=ATTN_NONE)
    rows = encode_rows(W, "C0")
    bad = encode_rows(W[:1], "T1")[0]
    bad.rc = "T1"
    with pytest.raises(AssertionError):
        write_fs3(rows[:-1] + [bad], "C0", attn=ATTN_NONE)


def test_prefix_truncation_is_plane_drop():
    rows = encode_rows(W, "T2")
    full = decode_rows(rows)
    coarse = decode_rows(rows, drop=1)
    # dropping the refinement plane leaves plane-1 values only: every
    # coarse value is 0 or +-2^e, and the difference is exactly the
    # dropped plane's contribution
    checked = 0
    for row, cf, cc in zip(rows, full, coarse):
        s = 2.0 ** row.e
        for i, (_, ch) in enumerate(row.syms):
            for j in range(4):
                t1, t2 = ch.trits[j]
                assert cc[4 * i + j] == t1 * s
                assert cf[4 * i + j] - cc[4 * i + j] == t2 * s / 2
                checked += 1
    assert checked == W.size
    e0 = float(((full - W) ** 2).mean())
    e1 = float(((coarse - W) ** 2).mean())
    assert e0 <= e1
    # value_f dispatch for a chunk goes through the plane ladder
    _, ch = rows[0].syms[0]
    assert value_f(ch, drop=1) == ch.value_f(1)


def test_depth_ladder_is_monotone():
    m1 = float(((decode_rows(encode_rows(W, "T1")) - W) ** 2).mean())
    m2 = float(((decode_rows(encode_rows(W, "T2")) - W) ** 2).mean())
    assert m2 <= m1
    # Recorded, not asserted (a synthetic-Gaussian SSE anchor, weights only,
    # 12x64, exact nearest per row scale — NOT a model result): on this
    # fixture T1 (payload 1.6 bpw) lands at LOWER SSE than C0- (1.65 bpw
    # enumerative), 5.0e-4 vs 6.1e-4. The verdict on the codes belongs to
    # the pre-registered gates, not to this test.
    m0 = float(((decode_rows(encode_rows(W, "C0-")) - W) ** 2).mean())
    print(f"SSE anchor 12x64 Gaussian: T1 {m1:.3e}  T2 {m2:.3e}  C0- {m0:.3e}")


def test_fast_encoder_matches_reference_on_ternary():
    for name in TERNARY_CLASSES:
        ref = encode_rows(W, name)
        fast = encode_tensor(W, name, row_block=4)
        a = float(((decode_rows(ref) - W) ** 2).sum())
        b = float(((decode_rows(fast) - W) ** 2).sum())
        assert abs(a - b) <= 1e-9 * max(1.0, a), (name, a, b)
        assert [r.e for r in ref] == [r.e for r in fast]
        for drop in (0, 1):
            assert np.array_equal(decode_rows(fast, drop=drop),
                                  decode_tensor(fast, name, drop=drop))


def test_rate_figures():
    assert round(bits_per_weight(CLASSES["T1"]), 3) == round(math.log2(3), 3)
    assert round(bits_per_weight(CLASSES["T2"]), 3) == round(math.log2(5), 3)
    assert fixed_bits_per_weight(CLASSES["T1"]) == 1.6
    assert fixed_bits_per_weight(CLASSES["T2"]) == 3.2
    # proposal sec 2.2 figures at row width 2048: ~1.61 / ~3.21
    assert round(effective_bpw(1, 2048), 2) == 1.61
    assert round(effective_bpw(2, 2048), 2) == 3.21


def test_container_manifest_carries_ternary_class(tmp_path):
    from fspec3 import write_container, read_container
    rows = encode_rows(W, "T2")
    write_container(str(tmp_path / "c"), {"w": (rows, "T2", 0)}, {},
                    attn=ATTN_NONE)
    coded, fp, attn = read_container(str(tmp_path / "c"))
    rows2, rc, menu = coded["w"]
    assert rc == "T2" and menu == 0
    assert np.array_equal(decode_rows(rows2), decode_rows(rows))
    man = (tmp_path / "c" / "manifest.tsv").read_text()
    assert "\tT2\t0" in man

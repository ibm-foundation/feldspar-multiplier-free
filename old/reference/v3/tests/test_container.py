"""fsc container format 2: no floating point in the artifact.

Round trip: coded + dyad + i32 write/read; dyad is the exact dyadic each
f32 is (bitwise round trip); floats given to the writer come back
identical; `.perm` given as floats is refused; legacy `fs3c 1` (fp32
sidecars) reads read-only and is reported legacy; an `fp32` line inside an
`fsc 2` manifest is refused; denormal f32 is refused (not flushed).
"""
import os
import shutil
import tempfile

import numpy as np
import pytest

from fspec3.conformance import AttnTreatment
from fspec3.container import (write_container, read_container,
                              read_container_ex, read_header,
                              f32_to_dyad, dyad_to_f32, Dyad, KINDS,
                              CONTAINER_TAG, CONTAINER_VERSION)
from fspec3.fastenc import encode_tensor

ATTN = AttnTreatment("fp32", "fp32", "fp32", False,
                     "container unit test: attention not exercised")


def _tmp():
    return tempfile.mkdtemp(prefix="fsc-test-")


def test_f32_dyad_roundtrip_bitwise():
    rng = np.random.default_rng(1)
    a = np.concatenate([rng.standard_normal(4096).astype(np.float32) * 1e-3,
                        np.array([0.0, -0.0, 1.0, -1.0, 0.22, 12.0,
                                  3.4028235e38, 1.1754944e-38, -2.0 ** -100],
                                 np.float32)])
    d = f32_to_dyad(a)
    assert isinstance(d, Dyad)
    assert np.all((d.m % 2 != 0) | (d.m == 0))          # canonical
    assert np.all(d.e[d.m == 0] == 0)
    b = dyad_to_f32(d)
    assert np.array_equal(a, b)                          # value-equal
    nz = a != 0
    assert np.array_equal(a.view(np.uint32)[nz], b.view(np.uint32)[nz])


def test_denormal_refused_not_flushed():
    with pytest.raises(ValueError):
        f32_to_dyad(np.array([1e-45], np.float32))
    with pytest.raises(ValueError):
        f32_to_dyad(np.array([np.inf], np.float32))


def test_write_read_fsc2_kinds():
    rng = np.random.default_rng(2)
    W = rng.standard_normal((8, 16)).astype(np.float32) * 0.05
    rows = encode_tensor(W, "C2")
    side = {
        "w.perm": rng.permutation(16).astype(np.int32),
        "norm.weight": (1 + 0.02 * rng.standard_normal(16)).astype(np.float32),
        "router": rng.standard_normal((4, 16)).astype(np.float32),
        "flag": np.ones(1, np.int32),
        "gain2": Dyad(np.array([3, -5, 0]), np.array([-2, 4, 0])),
    }
    d = _tmp()
    try:
        write_container(d, {"w": (rows, "C2", 0)}, side, attn=ATTN)
        lines = open(os.path.join(d, "manifest.tsv")).read().splitlines()
        assert lines[0] == f"{CONTAINER_TAG}\t{CONTAINER_VERSION}"
        kinds = {ln.split("\t")[0] for ln in lines[1:]}
        assert kinds <= set(KINDS)
        assert "fp32" not in kinds
        assert not os.path.exists(os.path.join(d, "fp"))
        c = read_container_ex(d)
        assert not c.legacy and c.tag == "fsc" and c.version == 2
        assert set(c.coded) == {"w"}
        assert set(c.i32) == {"w.perm", "flag"}
        assert set(c.dyad) == {"norm.weight", "router", "gain2"}
        assert np.array_equal(c.i32["w.perm"], side["w.perm"])
        assert np.array_equal(dyad_to_f32(c.dyad["norm.weight"]), side["norm.weight"])
        assert np.array_equal(dyad_to_f32(c.dyad["router"]), side["router"])
        assert c.dyad["router"].shape == (4, 16)
        assert np.array_equal(c.dyad["gain2"].m, [3, -5, 0])
        assert np.array_equal(c.dyad["gain2"].e, [-2, 4, 0])
        # compatibility view
        coded, s2, attn = read_container(d)
        assert s2["w.perm"].dtype == np.int32
        assert s2["norm.weight"].dtype == np.float32
        assert np.array_equal(s2["norm.weight"], side["norm.weight"])
        assert attn.note == ATTN.note
    finally:
        shutil.rmtree(d)


def test_perm_as_float_refused():
    d = _tmp()
    try:
        with pytest.raises(TypeError):
            write_container(d, {}, {"x.perm": np.arange(4, dtype=np.float32)}, attn=ATTN)
    finally:
        shutil.rmtree(d)


def _write_legacy(d, fp):
    os.makedirs(os.path.join(d, "fp"))
    lines = ["fs3c\t1", "attn\t5\t5\t5\t0\tlegacy test"]
    for k, v in fp.items():
        v.astype(np.float32).tofile(os.path.join(d, "fp", k + ".f32"))
        d1 = v.shape[1] if v.ndim == 2 else 0
        lines.append(f"fp32\t{k}\tfp/{k}.f32\t{v.shape[0]}\t{d1}")
    open(os.path.join(d, "manifest.tsv"), "w").write("\n".join(lines) + "\n")


def test_legacy_fs3c1_reads_readonly_and_reports_legacy():
    d = _tmp()
    try:
        _write_legacy(d, {"g": np.array([1.5, -0.25], np.float32),
                          "p.perm": np.array([1.0, 0.0], np.float32)})
        assert read_header(d) == ("fs3c", 1, True)
        c = read_container_ex(d)
        assert c.legacy and set(c.fp32) == {"g", "p.perm"}
        with pytest.raises(ValueError):
            read_container_ex(d, allow_legacy=False)
    finally:
        shutil.rmtree(d)


def test_fp32_inside_fsc2_refused():
    d = _tmp()
    try:
        write_container(d, {}, {"g": np.array([1.0], np.float32)}, attn=ATTN)
        with open(os.path.join(d, "manifest.tsv"), "a") as f:
            f.write("fp32\tbad\tfp/bad.f32\t1\t0\n")
        with pytest.raises(ValueError):
            read_container_ex(d)
    finally:
        shutil.rmtree(d)


def test_unknown_header_refused():
    d = _tmp()
    try:
        # version 3 became KNOWN at spec v4.10 (variant containers);
        # the unknown-version refusal property is tested at 9
        open(os.path.join(d, "manifest.tsv"), "w").write("fsc\t9\n")
        with pytest.raises(ValueError):
            read_header(d)
    finally:
        shutil.rmtree(d)

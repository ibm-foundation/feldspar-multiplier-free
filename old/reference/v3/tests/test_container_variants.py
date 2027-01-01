"""Container serialization gates for the v4.10 declared variants:
round-trip fidelity, version gating, and refusal semantics."""
import numpy as np
import pytest

from fspec3 import container, magtree, angular
from fspec3.conformance import AttnTreatment


def _attn():
    try:
        return AttnTreatment.fp32_all("variant round-trip test")
    except AttributeError:
        from fspec3.conformance import attn_from_codes
        return attn_from_codes(5, 5, 5, 0, "variant round-trip test")


def _tree_payload():
    rng = np.random.default_rng(11)
    W = rng.standard_normal((3, 64))
    s, qidx, nodes, ball = magtree.encode(W, M=12, schedule=(3, 3))
    return nodes


def test_magtree_round_trip(tmp_path):
    nodes = _tree_payload()
    p = str(tmp_path / "c.fsc")
    container.write_container(p, {}, {}, attn=_attn(),
                              magtree={"blk.w": nodes})
    tag, ver, legacy = container.read_header(p)
    assert ver == container.VARIANT_VERSION and not legacy
    c = container.read_container_ex(p)
    got = c.magtree["blk.w"]
    assert len(got) == len(nodes)
    for (gi, gp), (ni, npat) in zip(got, nodes):
        assert np.array_equal(gi, ni)
        assert np.allclose(gp, npat)


def test_angular_round_trip(tmp_path):
    rng = np.random.default_rng(12)
    flo, _ = angular.icosians()
    R = angular.residual_codebook()
    v = rng.standard_normal((17, 4))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    enc = [angular.encode_dir(x, flo, R) for x in v]
    iarr = np.array([e[0] for e in enc])
    jarr = np.array([e[1] for e in enc])
    p = str(tmp_path / "c.fsc")
    container.write_container(p, {}, {}, attn=_attn(),
                              angular={"blk.q": (iarr, jarr)})
    c = container.read_container_ex(p)
    gi, gj, angles = c.angular["blk.q"]
    assert np.array_equal(gi, iarr) and np.array_equal(gj, jarr)
    assert angles == angular.ANGLES_DEG  # artifact self-describes codebook


def test_plain_container_stays_version_2(tmp_path):
    p = str(tmp_path / "c.fsc")
    container.write_container(p, {}, {}, attn=_attn())
    tag, ver, legacy = container.read_header(p)
    assert ver == container.CONTAINER_VERSION


def test_variant_kind_refused_in_v2_manifest(tmp_path):
    """A hand-doctored v2 manifest carrying a variant kind must be
    REFUSED — never silently decoded as the incumbent subset."""
    import os
    p = str(tmp_path / "c.fsc")
    container.write_container(p, {}, {}, attn=_attn(),
                              magtree={"blk.w": _tree_payload()})
    man = os.path.join(p, "manifest.tsv")
    lines = open(man).read().split("\n")
    lines[0] = f"{container.CONTAINER_TAG}\t{container.CONTAINER_VERSION}"
    open(man, "w").write("\n".join(lines))
    with pytest.raises(ValueError, match="not allowed"):
        container.read_container_ex(p)


def test_unknown_version_refused(tmp_path):
    import os
    p = str(tmp_path / "c.fsc")
    container.write_container(p, {}, {}, attn=_attn())
    man = os.path.join(p, "manifest.tsv")
    lines = open(man).read().split("\n")
    lines[0] = f"{container.CONTAINER_TAG}\t9"
    open(man, "w").write("\n".join(lines))
    with pytest.raises(ValueError):
        container.read_header(p)

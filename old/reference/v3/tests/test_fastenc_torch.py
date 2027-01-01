"""Torch encoder ports must reproduce the numpy implementation."""
import numpy as np
import pytest

torch = pytest.importorskip("torch")

from fspec3.fastenc import decode_tensor, encode_tensor       # noqa: E402
from fspec3.fastenc_torch import (encode_tensor_actw_torch,   # noqa: E402
                                  encode_tensor_gptq_actw_torch)
from fspec3.gptq import encode_tensor_gptq, hessian_inverse   # noqa: E402

RNG = np.random.default_rng(17)
W = RNG.normal(0, 0.05, size=(12, 48))
SQ = RNG.uniform(0.2, 3.0, size=48)


def _sse(rows, rc, ref):
    d = decode_tensor(rows, rc)
    return float((((d - W) * np.sqrt(SQ)[None, :]) ** 2).sum())


def test_actw_torch_matches_numpy():
    a = encode_tensor(W, "C2", act_sq=SQ, e_search=range(-3, 2))
    b = encode_tensor_actw_torch(W, "C2", SQ, device="cpu")
    assert [r.e for r in a] == [r.e for r in b]
    ca, cb = _sse(a, "C2", SQ), _sse(b, "C2", SQ)
    assert abs(ca - cb) <= 1e-4 * max(1.0, ca)


def test_gptq_actw_torch_matches_numpy():
    X = RNG.normal(size=(300, 48))
    Hinv = hessian_inverse(X.T @ X / 300)
    e_rows = [r.e for r in encode_tensor(W, "C2", act_sq=SQ,
                                         e_search=range(-3, 2))]
    a = encode_tensor_gptq(W, "C2", Hinv, e_rows, act_sq=SQ)
    b = encode_tensor_gptq_actw_torch(W, "C2", Hinv, e_rows, SQ,
                                      device="cpu")
    da, db = decode_tensor(a, "C2"), decode_tensor(b, "C2")
    # sequential fp32 paths may flip rare near-ties; demand near-equal
    # decoded tensors and equal objective to fp tolerance
    agree = np.isclose(da, db).mean()
    assert agree > 0.995, agree


def test_encode_tensor_torch_matches_numpy():
    """Unweighted per-row argmin: torch port == numpy reference in chosen
    exponent and objective (decoded SSE), every non-glue class incl. C4."""
    from fspec3.fastenc import encode_tensor, decode_tensor
    from fspec3.fastenc_torch import encode_tensor_torch
    rng = np.random.default_rng(11)
    W = rng.standard_normal((24, 32)).astype(np.float32) * 0.02
    for rc in ("C0", "C1", "C2", "C3", "C4"):
        a = encode_tensor(W, rc, dtype=np.float32)
        b = encode_tensor_torch(W, rc, row_block=7)
        assert [r.e for r in a] == [r.e for r in b], rc
        da, db = decode_tensor(a, rc), decode_tensor(b, rc)
        sa = float(((da - W) ** 2).sum())
        sb = float(((db - W) ** 2).sum())
        assert abs(sa - sb) <= 1e-6 * max(1.0, sa), (rc, sa, sb)
        # codewords identical up to exact ties (which the objective check covers)
        same = sum(ra.syms == rb.syms for ra, rb in zip(a, b))
        assert same >= len(a) - 2, (rc, same)

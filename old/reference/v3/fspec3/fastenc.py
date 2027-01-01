"""Fast batched PTQ encoder — same objective, same codebook, same
answer as the exhaustive reference (encode.py), vectorized for
checkpoint-scale tensors.

Distance decomposition: |z - c|^2 = |z|^2 - 2<z,c> + |c|^2, so the
argmin over the codebook needs one (chunks x 4) @ (4 x ncodes) GEMM per
e-candidate plus the precomputed |c|^2 row. Ties can fall differently
than the reference under fp reassociation, so equivalence is asserted
on COST (within fp epsilon), not on symbol identity; tests do both
where exact ties don't occur.

Encoder strategy is non-normative (spec §10): any stream this produces
is valid; the exhaustive encoder remains the ground truth it is checked
against.
"""
import numpy as np

from .codeword import value_f
from .encode import (CENTROID, RowEncoding, canonicalize_row,
                     enumerate_codebook)
from .rateclass import CLASSES

_CB_CACHE = {}
_DEC_CACHE = {}


def decode_tensor_mixed(rows, default_rc, menu_id=0, drop=0, centroid=False):
    """Decode rows that may carry per-row classes (R4).

    drop / centroid (D-great-5, 2026-09-06): truncation-serving support
    on the mixed path — drop the m finest tail digits at serve time
    (the spec's normative degraded operating point), optionally adding
    the exactly-known centroid bias correction. Lets the serving mirror
    express truncation-demotion, not just re-encode demotion."""
    out = np.empty((len(rows), 4 * len(rows[0].syms)))
    groups = {}
    for i, row in enumerate(rows):
        groups.setdefault(row.rc or default_rc, []).append(i)
    for cn, idxs in groups.items():
        sub = decode_tensor([rows[i] for i in idxs], cn, menu_id,
                            drop=drop, centroid=centroid)
        for j, i in enumerate(idxs):
            out[i] = sub[j]
    return out


def decode_tensor(rows, rc_name, menu_id=0, drop=0, centroid=False):
    """Vectorized decode of a RowEncoding list to (R, 4N) float64.
    Identical values to encode.decode_rows (dyadic, exact), including
    truncation-serving (drop) and the v3.1 centroid term."""
    key = (rc_name, menu_id, drop, centroid)
    if key not in _DEC_CACHE:
        _, syms, _, _ = _codebook(rc_name, menu_id)
        vals = np.zeros((len(syms), 4))
        for i, (o, cw) in enumerate(syms):
            if cw is None:
                continue
            v = np.array(value_f(cw, drop))
            if centroid:
                j = min(drop, len(cw.tail))
                if j:
                    v = v + CENTROID[cw.t][j]
            vals[i] = v * (2.0 ** o)
        _DEC_CACHE[key] = ({s: i for i, s in enumerate(syms)}, vals)
    index, vals = _DEC_CACHE[key]
    out = np.empty((len(rows), 4 * len(rows[0].syms)))
    for r, row in enumerate(rows):
        idx = np.fromiter((index[s] for s in row.syms), dtype=np.int64,
                          count=len(row.syms))
        out[r] = (vals[idx] * (2.0 ** row.e)).reshape(-1)
    return out


def _codebook(rc_name, menu_id):
    key = (rc_name, menu_id)
    if key not in _CB_CACHE:
        rc = CLASSES[rc_name]
        vals, syms = enumerate_codebook(rc, menu_id)
        vals = np.ascontiguousarray(vals, dtype=np.float64)
        n2 = (vals * vals).sum(1)
        d0 = np.array([-1 if cw is None or not cw.tail else cw.tail[0]
                       for _, cw in syms])
        _CB_CACHE[key] = (vals, syms, n2, d0)
    return _CB_CACHE[key]


def _row_costs_at_e(chunks, vals, n2, scale):
    """Per-chunk best-cost and argmin at one scale, batched.
    Returns (idx (N,), cost (N,)) where cost omits the |z|^2 constant."""
    dots = chunks @ (vals.T * scale)           # (N, ncodes)
    cost = (scale * scale) * n2[None, :] - 2.0 * dots
    idx = np.argmin(cost, axis=1)
    return idx, cost


def _glue_reduce(cost, d0, zero_ok):
    """Joint pair choice under the shared-finest-digit constraint.
    cost: (N, ncodes) for one row; returns per-chunk chosen indices."""
    n = cost.shape[0]
    out = np.empty(n, dtype=np.int64)
    best_g_idx = np.empty((4, n), dtype=np.int64)
    best_g_cost = np.empty((4, n))
    for g in range(4):
        m = np.where(d0[None, :] == g, cost, np.inf)
        best_g_idx[g] = np.argmin(m, axis=1)
        best_g_cost[g] = m[np.arange(n), best_g_idx[g]]
    uncond_idx = np.argmin(cost, axis=1)
    uncond = cost[np.arange(n), uncond_idx]
    for a in range(0, n, 2):
        b = a + 1
        pair = best_g_cost[:, a] + best_g_cost[:, b]
        g = int(np.argmin(pair))
        c_best, ia, ib = pair[g], best_g_idx[g, a], best_g_idx[g, b]
        if zero_ok:
            if cost[a, 0] + uncond[b] < c_best:
                c_best, ia, ib = cost[a, 0] + uncond[b], 0, uncond_idx[b]
            if uncond[a] + cost[b, 0] < c_best:
                c_best, ia, ib = uncond[a] + cost[b, 0], uncond_idx[a], 0
        out[a], out[b] = ia, ib
    return out


def encode_tensor(W, rc_name, menu_id=0, e=None, e_search=range(-4, 2),
                  row_block=256, progress=None, dtype=np.float64,
                  act_sq=None):
    """Vectorized equivalent of encode.encode_rows for large tensors.

    W: (R, 4N). Returns list[RowEncoding]. e semantics match
    encode_rows: None searches e0+e_search per row (e0 from row RMS);
    an int fixes it globally.

    dtype=np.float32 halves GEMM cost (tie-order may differ from the
    float64 reference on exactly-degenerate distances; objective value
    unchanged to fp precision).

    act_sq: optional per-input-channel activation second moments
    E[x_i^2], shape (4N,). When given, the objective becomes the
    activation-weighted error sum_i E[x_i^2] (w_i - what_i)^2 — the
    diagonal-Hessian proxy for output error. Weighted mode requires a
    non-glue class (PTQ path); the codebook argmin is then per chunk
    COLUMN (weights differ by column), still fully batched.
    """
    if act_sq is not None:
        return _encode_tensor_weighted(W, rc_name, menu_id, e, e_search,
                                       act_sq, dtype, progress)
    rc = CLASSES[rc_name]
    W = np.asarray(W, dtype=dtype)
    R, C = W.shape
    assert C % 4 == 0
    n = C // 4
    if rc.glue:
        assert n % 2 == 0
    vals, syms, n2, d0 = _codebook(rc_name, menu_id)
    vals = vals.astype(dtype)
    n2 = n2.astype(dtype)
    zero_ok = syms[0][1] is None
    rows = []
    for r0 in range(0, R, row_block):
        blk = W[r0:r0 + row_block]
        chunks = blk.reshape(-1, 4)                     # (B*n, 4)
        if e is None:
            rms = np.maximum(
                np.sqrt((blk * blk).mean(axis=1)), 1e-30)
            e0 = np.round(np.log2(rms)).astype(int)     # (B,)
            cands = sorted({int(v) + de for v in e0 for de in e_search})
        else:
            cands = [int(e)]
            e0 = None
        best_cost = None
        best_idx = None
        best_e = None
        for ec in cands:
            scale = float(2.0 ** ec)
            if not rc.glue:
                idx, cost = _row_costs_at_e(chunks, vals, n2, scale)
                chosen = idx
                ccost = cost[np.arange(len(idx)), idx]
            else:
                _, cost = _row_costs_at_e(chunks, vals, n2, scale)
                chosen = np.empty(len(chunks), dtype=np.int64)
                ccost = np.empty(len(chunks))
                for b in range(len(blk)):
                    s = slice(b * n, (b + 1) * n)
                    chosen[s] = _glue_reduce(cost[s], d0, zero_ok)
                    ccost[s] = cost[s][np.arange(n), chosen[s]]
            row_cost = ccost.reshape(len(blk), n).sum(axis=1)
            if e is None:
                # a candidate only competes for rows whose menu it fits
                valid = np.array([ec in {int(v) + de for de in e_search}
                                  for v in e0])
                row_cost = np.where(valid, row_cost, np.inf)
            if best_cost is None:
                best_cost = row_cost.copy()
                best_idx = chosen.reshape(len(blk), n).copy()
                best_e = np.full(len(blk), ec)
            else:
                better = row_cost < best_cost
                best_cost = np.where(better, row_cost, best_cost)
                best_e = np.where(better, ec, best_e)
                bi = chosen.reshape(len(blk), n)
                best_idx[better] = bi[better]
        for b in range(len(blk)):
            enc = RowEncoding(e=int(best_e[b]),
                              syms=[syms[i] for i in best_idx[b]])
            rows.append(enc if e is not None else canonicalize_row(enc))
        if progress:
            progress(min(r0 + row_block, R), R)
    return rows


def _encode_tensor_weighted(W, rc_name, menu_id, e, e_search, act_sq,
                            dtype, progress):
    """Activation-weighted exact-argmin encode, batched per chunk
    column (each column has its own diagonal weights)."""
    rc = CLASSES[rc_name]
    assert not rc.glue, "weighted PTQ path supports non-glue classes"
    W = np.asarray(W, dtype=dtype)
    R, C = W.shape
    n = C // 4
    vals, syms, _, _ = _codebook(rc_name, menu_id)
    vals = vals.astype(dtype)
    sq = np.asarray(act_sq, dtype=dtype).reshape(n, 4)
    sq = np.maximum(sq, np.float64(1e-12).astype(dtype))
    if e is None:
        rms = np.maximum(np.sqrt((W * W).mean(axis=1)), 1e-30)
        e0 = np.round(np.log2(rms)).astype(int)
        cands = sorted({int(v) + de for v in e0 for de in e_search})
    else:
        cands = [int(e)]
        e0 = None
    best_cost = np.full(R, np.inf)
    best_e = np.zeros(R, dtype=int)
    best_idx = np.zeros((R, n), dtype=np.int64)
    Wc = W.reshape(R, n, 4)
    # per-column weighted codebook norms: (n, ncodes)
    wn2 = sq @ (vals * vals).T
    for ec in cands:
        scale = dtype(2.0 ** ec)
        cost_rows = np.zeros(R, dtype=dtype)
        idx_rows = np.empty((R, n), dtype=np.int64)
        for c in range(n):
            zw = Wc[:, c, :] * sq[c]                    # (R,4)
            cost = (scale * scale) * wn2[c][None, :] \
                - 2.0 * scale * (zw @ vals.T)           # (R,ncodes)
            idx = np.argmin(cost, axis=1)
            idx_rows[:, c] = idx
            cost_rows += cost[np.arange(R), idx]
        if e0 is not None:
            valid = np.array([ec in {int(v) + de for de in e_search}
                              for v in e0])
            cost_rows = np.where(valid, cost_rows, np.inf)
        better = cost_rows < best_cost
        best_cost = np.where(better, cost_rows, best_cost)
        best_e = np.where(better, ec, best_e)
        best_idx[better] = idx_rows[better]
        if progress:
            progress(cands.index(ec) + 1, len(cands))
    out = [RowEncoding(e=int(best_e[r]), syms=[syms[i] for i in best_idx[r]])
           for r in range(R)]
    return out if e is not None else [canonicalize_row(x) for x in out]

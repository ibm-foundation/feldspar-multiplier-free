"""Torch port of the winning PTQ encoder paths (actw, gptq-actw) for
GPU-resident conversion — the cluster has no CPU-only nodes, so the
encoder itself must keep a GPU busy (the cluster gotchas, 2026-08-09).

Device-agnostic (cuda / mps / cpu). Verified against the numpy
implementation locally (tests/test_fastenc_torch.py): identical chosen
exponents and objective cost to fp32 tolerance. numpy fastenc remains
the reference; this is the scale vehicle.
"""
import numpy as np
import torch

from .encode import RowEncoding, canonicalize_row
from .fastenc import _codebook


def _cb(rc_name, menu_id, device, dtype):
    vals_np, syms, _, _ = _codebook(rc_name, menu_id)
    vals = torch.tensor(vals_np, device=device, dtype=dtype)
    return vals, syms


@torch.no_grad()
def encode_tensor_actw_torch(W, rc_name, act_sq, menu_id=0,
                             e_search=range(-3, 2), device=None,
                             dtype=torch.float32):
    """Activation-weighted exact argmin, all-columns batched on GPU.
    W: (R, C) array-like; act_sq: (C,). Returns list[RowEncoding]."""
    device = device or ("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available()
                        else "cpu")
    vals, syms = _cb(rc_name, menu_id, device, dtype)
    W = torch.as_tensor(np.asarray(W), device=device, dtype=dtype)
    R, C = W.shape
    n = C // 4
    sq = torch.as_tensor(np.asarray(act_sq), device=device,
                         dtype=dtype).clamp_min(1e-12).view(n, 4)
    rms = W.pow(2).mean(dim=1).sqrt().clamp_min(1e-30)
    e0 = torch.round(torch.log2(rms)).to(torch.int64)
    cands = sorted({int(v) + de for v in e0.tolist() for de in e_search})
    Wc = W.view(R, n, 4)
    wn2 = sq @ (vals * vals).T                     # (n, ncodes)
    zw = Wc * sq.unsqueeze(0)                      # (R, n, 4)
    dots = torch.einsum("rnc,kc->rnk", zw, vals)   # (R, n, ncodes)
    best_cost = torch.full((R,), float("inf"), device=device,
                           dtype=dtype)
    best_e = torch.zeros(R, dtype=torch.int64, device=device)
    best_idx = torch.zeros((R, n), dtype=torch.int64, device=device)
    for ec in cands:
        s = float(2.0 ** ec)
        cost = (s * s) * wn2.unsqueeze(0) - 2.0 * s * dots
        mins, idx = cost.min(dim=2)                # (R, n)
        row_cost = mins.sum(dim=1)
        valid = torch.tensor(
            [ec in {int(v) + de for de in e_search} for v in e0.tolist()],
            device=device)
        row_cost = torch.where(valid, row_cost,
                               torch.full_like(row_cost, float("inf")))
        better = row_cost < best_cost
        best_cost = torch.where(better, row_cost, best_cost)
        best_e = torch.where(better, torch.full_like(best_e, ec), best_e)
        best_idx[better] = idx[better]
    best_e = best_e.cpu().numpy()
    best_idx = best_idx.cpu().numpy()
    return [canonicalize_row(RowEncoding(e=int(best_e[r]),
                                         syms=[syms[i] for i in best_idx[r]]))
            for r in range(R)]


@torch.no_grad()
def encode_tensor_gptq_actw_torch(W, rc_name, Hinv, e_rows, act_sq,
                                  menu_id=0, device=None,
                                  dtype=torch.float32):
    """GPU port of the gptq-actw hybrid: sequential 4-column blocks,
    actw-weighted joint codeword argmin, Hessian error propagation."""
    device = device or ("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available()
                        else "cpu")
    vals, syms = _cb(rc_name, menu_id, device, dtype)
    Wk = torch.as_tensor(np.asarray(W), device=device,
                         dtype=torch.float32).clone()
    Hinv = torch.as_tensor(np.asarray(Hinv), device=device,
                           dtype=torch.float32)
    sq = torch.as_tensor(np.asarray(act_sq), device=device,
                         dtype=torch.float32).clamp_min(1e-12)
    R, C = Wk.shape
    n = C // 4
    scale = torch.pow(
        2.0, torch.as_tensor(e_rows, device=device,
                             dtype=torch.float32)).unsqueeze(1)
    idx_all = torch.empty((R, n), dtype=torch.int64, device=device)
    for c in range(n):
        cols = slice(4 * c, 4 * c + 4)
        Hb = Hinv[cols, cols]
        wgt = sq[cols]
        z = Wk[:, cols] / scale
        vw = vals * wgt.unsqueeze(0)
        cost = (vals * vw).sum(1).unsqueeze(0) - 2.0 * (z @ vw.T)
        idx = cost.argmin(dim=1)
        idx_all[:, c] = idx
        Q = vals[idx] * scale
        err = Wk[:, cols] - Q
        E = err @ torch.linalg.inv(Hb)
        if 4 * c + 4 < C:
            Wk[:, 4 * c + 4:] -= E @ Hinv[cols, 4 * c + 4:]
        Wk[:, cols] = Q
    e_rows = np.asarray(e_rows)
    idx_all = idx_all.cpu().numpy()
    # e_rows is caller-pinned, so it is honored exactly: no canonical
    # scale split here (spec v4.4 §4 is a SHOULD, and the split is
    # value-neutral either way).
    return [RowEncoding(e=int(e_rows[r]),
                        syms=[syms[i] for i in idx_all[r]])
            for r in range(R)]


@torch.no_grad()
def encode_tensor_torch(W, rc_name, menu_id=0, e_search=range(-4, 2),
                        device=None, dtype=torch.float32, row_block=None,
                        progress=None):
    """GPU port of fastenc.encode_tensor for NON-GLUE classes: the plain
    per-row exact argmin with searched row exponent (e0 = round(log2 rms)
    + e_search, a candidate competes only for rows whose menu it fits),
    same objective, same tie rule (first minimum), same canonicalize_row.
    Row-blocked so the (B, n, ncodes) distance tensor stays inside memory
    at C4 (49 153 codes): this is what makes a 49k×2560 embedding/head
    table encodable at C4 at all (RECIPE-OF-RECORD item 30: the numpy
    path did not finish gpt2's 50k×768 at C4 in 5 h on the CPU).
    Checked against fastenc.encode_tensor in tests/test_fastenc_torch.py:
    identical exponents and objective cost (fp32 tolerance)."""
    from .fastenc import CLASSES
    rc = CLASSES[rc_name]
    assert not rc.glue, "encode_tensor_torch: glue classes take the numpy path"
    device = device or ("cuda" if torch.cuda.is_available() else
                        "mps" if torch.backends.mps.is_available()
                        else "cpu")
    vals, syms = _cb(rc_name, menu_id, device, dtype)
    ncodes = vals.shape[0]
    n2 = (vals * vals).sum(dim=1)                  # (ncodes,)
    W = torch.as_tensor(np.asarray(W), device=device, dtype=dtype)
    R, C = W.shape
    n = C // 4
    if row_block is None:
        # ~1 GiB of (B, n, ncodes) fp32 per block
        row_block = max(1, min(R, (1 << 28) // max(1, n * ncodes)))
    out = []
    for r0 in range(0, R, row_block):
        blk = W[r0:r0 + row_block]                 # (B, C)
        B = blk.shape[0]
        chunks = blk.reshape(B, n, 4)
        rms = blk.pow(2).mean(dim=1).sqrt().clamp_min(1e-30)
        e0 = torch.round(torch.log2(rms)).to(torch.int64)      # (B,)
        e0l = e0.tolist()
        cands = sorted({v + de for v in e0l for de in e_search})
        dots = torch.einsum("bnc,kc->bnk", chunks, vals)         # (B, n, ncodes)
        best_cost = torch.full((B,), float("inf"), device=device, dtype=dtype)
        best_e = torch.zeros(B, dtype=torch.int64, device=device)
        best_idx = torch.zeros((B, n), dtype=torch.int64, device=device)
        for ec in cands:
            s = float(2.0 ** ec)
            cost = (s * s) * n2.view(1, 1, -1) - (2.0 * s) * dots
            mins, idx = cost.min(dim=2)                          # (B, n)
            row_cost = mins.sum(dim=1)
            valid = torch.tensor([ec in {v + de for de in e_search} for v in e0l],
                                 device=device)
            row_cost = torch.where(valid, row_cost, torch.full_like(row_cost, float("inf")))
            better = row_cost < best_cost
            best_cost = torch.where(better, row_cost, best_cost)
            best_e = torch.where(better, torch.full_like(best_e, ec), best_e)
            best_idx[better] = idx[better]
        be = best_e.cpu().numpy()
        bi = best_idx.cpu().numpy()
        for b in range(B):
            out.append(canonicalize_row(RowEncoding(e=int(be[b]),
                                                    syms=[syms[i] for i in bi[b]])))
        if progress:
            progress(min(r0 + row_block, R), R)
    return out

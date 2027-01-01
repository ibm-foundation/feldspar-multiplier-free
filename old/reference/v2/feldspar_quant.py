#!/usr/bin/env python3
"""
feldspar_quant.py — post-training quantization to the Feldspar raw code format.

Weights: each 4-coordinate chunk -> s * 2^(k-8) * u, u in V48, k in [0,15].
Raw record: 10 bits/chunk (6-bit label code | 4-bit exponent) = 2.5 bpw,
bit-packed little-endian in .fs files with a small header + fp32 scale.
Optional sigma-delta error feedback along the input dimension.

Activations: fixed-point rounding onto the integer lattice (a sublattice of
the Hurwitz order) at an int8-matched step, then EXACT representation as
(t, v_bar, rho) via vectorized sigma-adic factorization; truncation frontier:
  b = inf : exact (lossless given the grid; identical error to unclamped int8)
  b = 1,2,4: keep b MSBs of the residual coordinates (companding emulation;
             proper companding is the further factorization of rho — this
             coordinate MSB-keep is a quality emulation, stated once)
  b = 0   : direct nearest-codebook quantization of the chunk (the deployable
            skeleton operating point; distinct from truncating the exact form)
"""
import sys
import numpy as np
sys.path.insert(0, "/path/to/feldspar")
from feldspar_boolean import LABELS, ELT, CONJ

def _pack(lab):
    o, s, p, t = lab
    return (o << 5) | (s << 4) | (p << 2) | t

CODES = np.array([_pack(l) for l in LABELS], dtype=np.uint8)          # 48
CB_D = np.array([ELT[l] for l in LABELS], dtype=np.int64)             # doubled
CB = CB_D.astype(np.float64) / 2.0                                    # float coords
CB_N = (CB * CB).sum(1)                                               # 1.0 / 2.0
CONJ_OF = np.zeros(64, dtype=np.uint8)
for l in LABELS:
    CONJ_OF[_pack(l)] = _pack(CONJ[l])
CODE_TO_ROW = {int(c): i for i, c in enumerate(CODES)}
# 64-entry decode table: invalid codes (t-field == 3) are the zero symbol and
# decode to the null coordinate, matching the C engine's FS_ELT[64]. The
# canonical zero record is (label=3, kexp=0).
ZERO_CODE = 3
CB64 = np.zeros((64, 4))
for _i, _c in enumerate(CODES):
    CB64[int(_c)] = CB[_i]
# coords -> code lookup (doubled coords in {-2..2})
_H = np.full(5 ** 4, 255, dtype=np.uint8)
for i, l in enumerate(LABELS):
    d = ELT[l]
    _H[(d[0]+2) + 5*(d[1]+2) + 25*(d[2]+2) + 125*(d[3]+2)] = _pack(l)

KBIAS = 8

# ---------------------------------------------------------------------------
# weight quantization
# ---------------------------------------------------------------------------
BOOK_ROWS = {
    "V48": np.arange(48),
    "V24": np.array([i for i, l in enumerate(LABELS) if l[0] == 0]),
    "Q8":  np.array([i for i, l in enumerate(LABELS) if l[0] == 0 and l[3] == 0]),
}
BOOK_BITS = {"V48": np.log2(48), "V24": np.log2(24), "Q8": 3.0}

def _quant_chunks(ch, s, book="V48", cb=None):
    """ch: [N,4] float chunks. Returns (u_idx GLOBAL rows, k, recon, err).
    cb: optional (coords[N,4] float, norms[N]) custom codebook (e.g. shell
    ladders); overrides book."""
    if cb is not None:
        CBb, CBn = cb
        rows = np.arange(len(CBb))
    else:
        rows = BOOK_ROWS[book]
        CBb, CBn = CB[rows], CB_N[rows]
    s_arr = np.asarray(s, dtype=np.float64)
    if len(ch) * len(CBb) > 40_000_000:              # block to bound memory
        outs = [_quant_chunks(ch[i:i+16384],
                              s_arr[i:i+16384] if s_arr.ndim else s, book, cb)
                for i in range(0, len(ch), 16384)]
        u = np.concatenate([o[0] for o in outs])
        k = np.concatenate([o[1] for o in outs])
        rec = np.concatenate([o[2] for o in outs])
        return u, k, rec, float(sum(o[3] for o in outs))
    sdiv = s_arr[:, None] if s_arr.ndim else s_arr
    w = (ch / sdiv).astype(np.float32)
    CBb32 = CBb.astype(np.float32); CBn32 = CBn.astype(np.float32)
    dots = w @ CBb32.T
    cstar = dots / CBn32
    valid = cstar > 1e-12
    lc = np.where(valid, np.log2(np.maximum(cstar, 1e-12)), 0.0)
    best_err = np.full(len(ch), np.inf)
    best_u = np.zeros(len(ch), dtype=np.int64)
    best_k = np.zeros(len(ch), dtype=np.int64)
    wn = (w * w).sum(1)
    for kk in (np.floor(lc), np.ceil(lc)):
        k = np.clip(kk, -KBIAS, 15 - KBIAS)
        c = np.exp2(k)
        err = wn[:, None] - 2 * c.astype(np.float32) * dots + (c * c).astype(np.float32) * CBn32[None, :]
        err = np.where(valid, err, np.inf)
        u = err.argmin(1)
        e = err[np.arange(len(ch)), u]
        upd = e < best_err
        best_err = np.where(upd, e, best_err)
        best_u = np.where(upd, u, best_u)
        best_k = np.where(upd, k[np.arange(len(ch)), u], best_k)
    zero = wn == 0
    best_u = rows[best_u]
    CBfull = CBb if cb is not None else CB
    recon = (np.exp2(best_k)[:, None] * CBfull[best_u]) * (sdiv if s_arr.ndim else s)
    recon[zero] = 0.0                                  # zero chunks -> zero
    return best_u, (best_k + KBIAS).astype(np.uint8), recon, float(((recon - ch) ** 2).sum())

def quantize_weight(W, error_feedback=False, stages=1, book="V48", fixed_scales=None):
    """W: [out, in] float. Returns dict with labels[stages,out,nc],
    kexp[stages,out,nc], scales[stages], dequantized What, mse.
    stages>1 = RVQ: each stage quantizes the residual of the previous.
    fixed_scales: per-stage scales to reuse (skips the search) — the frozen-scale
    refresh mode that removes the scale-snap discontinuity under weight drift."""
    out, din = W.shape
    nc = din // 4
    if stages > 1:
        target = W.copy()
        labs, kexps, scales = [], [], []
        recon_tot = np.zeros_like(W)
        for st in range(stages):
            fs = None if fixed_scales is None else [fixed_scales[st]]
            q = quantize_weight(target, error_feedback=error_feedback and st == 0, stages=1,
                                book=book, fixed_scales=fs)
            labs.append(q["labels"][0]); kexps.append(q["kexp"][0]); scales.append(q["scales"][0])
            recon_tot += q["What"].astype(np.float64)
            target = W - recon_tot
        return dict(labels=np.stack(labs), kexp=np.stack(kexps),
                    scales=np.array(scales), What=recon_tot.astype(np.float32),
                    mse=float(((recon_tot - W) ** 2).mean()))
    ch_all = W.reshape(out * nc, 4)
    if fixed_scales is not None:
        s = float(fixed_scales[0])
    else:
        s0 = np.median(np.linalg.norm(ch_all, axis=1)) + 1e-12
        best = None
        for j in range(-4, 5):
            s = s0 * 2 ** (j / 2)
            _, _, _, e = _quant_chunks(ch_all, s, book)
            if best is None or e < best[0]:
                best = (e, s)
        s = best[1]
    if not error_feedback:
        u, k, recon, e = _quant_chunks(ch_all, s, book)
    else:
        chs = W.reshape(out, nc, 4)
        u = np.zeros((out, nc), dtype=np.int64)
        k = np.zeros((out, nc), dtype=np.uint8)
        recon = np.zeros_like(chs)
        carry = np.zeros((out, 4))
        for j in range(nc):                        # sigma-delta along the row
            tgt = chs[:, j] + carry
            uj, kj, rj, _ = _quant_chunks(tgt, s, book)
            u[:, j], k[:, j], recon[:, j] = uj, kj, rj
            carry = tgt - rj
        u = u.reshape(-1); k = k.reshape(-1); recon = recon.reshape(-1, 4)
        e = float(((recon - ch_all) ** 2).sum())
    # zero chunks -> the canonical zero record (label=ZERO_CODE, kexp=0), so
    # the write/read roundtrip is bit-exact (readers decode t=3 codes to the
    # null coordinate; see CB64)
    codes = CODES[u].copy()
    kexp = k.copy()
    zero = (recon.reshape(-1, 4) == 0).all(1)
    codes[zero] = ZERO_CODE
    kexp[zero] = 0
    return dict(labels=codes.reshape(out, nc)[None], kexp=kexp.reshape(out, nc)[None],
                scales=np.array([s]), What=recon.reshape(out, din).astype(np.float32),
                mse=e / W.size, book=book, bpw=(BOOK_BITS[book] + 4) / 4)

# ---------------------------------------------------------------------------
# raw .fs format
# ---------------------------------------------------------------------------
def fs_write(path, q, shape):
    stg = q["labels"].shape[0]
    lab = q["labels"].reshape(-1).astype(np.uint16)
    k = q["kexp"].reshape(-1).astype(np.uint16)
    rec = (lab | (k << 6)).astype(np.uint16)       # 10-bit records
    bits = np.unpackbits(rec.view(np.uint8).reshape(-1, 2), axis=1,
                         bitorder="little")[:, :16][:, :10].reshape(-1)
    payload = np.packbits(bits, bitorder="little")
    with open(path, "wb") as f:
        f.write(b"FS01")
        np.array([len(shape)] + list(shape) + [10, stg], dtype=np.int32).tofile(f)
        np.asarray(q["scales"], dtype=np.float32).tofile(f)
        payload.tofile(f)

def fs_read(path):
    with open(path, "rb") as f:
        assert f.read(4) == b"FS01"
        nd = int(np.fromfile(f, np.int32, 1)[0])
        shape = tuple(np.fromfile(f, np.int32, nd))
        rb = int(np.fromfile(f, np.int32, 1)[0]); assert rb == 10
        stg = int(np.fromfile(f, np.int32, 1)[0])
        scales = np.fromfile(f, np.float32, stg).astype(np.float64)
        payload = np.fromfile(f, np.uint8)
    n = stg * shape[0] * (shape[1] // 4)
    bits = np.unpackbits(payload, bitorder="little")[: n * 10].reshape(n, 10)
    full = np.zeros((n, 16), dtype=np.uint8)
    full[:, :10] = bits
    rec = np.packbits(full, axis=1, bitorder="little").view(np.uint16).reshape(-1)
    labels = (rec & 63).astype(np.uint8).reshape(stg, shape[0], -1)
    kexp = (rec >> 6).astype(np.uint8).reshape(stg, shape[0], -1)
    What = np.zeros(shape, dtype=np.float64)
    for st in range(stg):
        # CB64 decodes invalid codes (t-field == 3, the zero symbol) to the
        # null coordinate, so zero/pruned chunks reconstruct as exactly zero
        What += ((np.exp2(kexp[st].reshape(-1).astype(np.float64) - KBIAS)[:, None]
                  * CB64[labels[st].reshape(-1)]) * scales[st]).reshape(shape)
    return dict(labels=labels, kexp=kexp, scales=scales,
                What=What.astype(np.float32))

# ---------------------------------------------------------------------------
# vectorized exact factorization on the integer lattice
# ---------------------------------------------------------------------------
def _hmul(x, y):
    """doubled-coordinate quaternion product, vectorized int64 [N,4]x[N,4]."""
    a1, b1, c1, d1 = x[:, 0], x[:, 1], x[:, 2], x[:, 3]
    a2, b2, c2, d2 = y[:, 0], y[:, 1], y[:, 2], y[:, 3]
    return np.stack([
        a1*a2 - b1*b2 - c1*c2 - d1*d2,
        a1*b2 + b1*a2 + c1*d2 - d1*c2,
        a1*c2 - b1*d2 + c1*a2 + d1*b2,
        a1*d2 + b1*c2 - c1*b2 + d1*a2], 1) >> 1

_V24_ROWS = np.array([i for i, l in enumerate(LABELS) if l[0] == 0])
_U24_D = CB_D[_V24_ROWS]
_IP = np.array([[2,0,0,0],[0,2,0,0],[-2,0,0,0],[0,-2,0,0]], dtype=np.int64)
_SIG = np.array([2,2,0,0], dtype=np.int64)
_SIGB = np.array([2,-2,0,0], dtype=np.int64)

def factorize_chunks(Q):
    """Q: [N,4] int64 integer-coordinate chunks (nonzero rows handled; zero rows
    returned as t=0, v=+1, rho=0). Returns t[N], vcode[N], rho_dbl[N,4] with
    2*Q == 2^t * v * rho exactly (doubled algebra)."""
    N = len(Q)
    D = (2 * Q).astype(np.int64)
    nz = np.any(D != 0, axis=1)
    norm = (D * D).sum(1) >> 2
    a = np.zeros(N, dtype=np.int64)
    v = norm.copy()
    act = nz.copy()
    while True:
        m = act & (v > 0) & ((v & 1) == 0)
        if not m.any():
            break
        v[m] >>= 1
        a[m] += 1
    g = D.copy()
    rem = a.copy()
    sb = np.broadcast_to(_SIGB, (N, 4))
    while True:
        m = rem > 0
        if not m.any():
            break
        gm = _hmul(sb[m], g[m])
        assert not (gm & 1).any(), "sigma-division left the order"
        g[m] = gm >> 1
        rem[m] -= 1
    m2, r = a >> 1, a & 1
    w0 = _IP[(m2 & 3)]
    rr = r.astype(bool)
    if rr.any():
        w0 = w0.copy()
        w0[rr] = _hmul(w0[rr], np.broadcast_to(_SIG, (int(rr.sum()), 4)))
    dots = g @ _U24_D.T                            # 4x true <u,g>, order-fixed
    bu = dots.argmax(1)
    ue = _U24_D[bu]
    uc = ue * np.array([1, -1, -1, -1])
    rho = _hmul(uc, g)
    vD = _hmul(w0, ue)
    idx = (vD[:, 0]+2) + 5*(vD[:, 1]+2) + 25*(vD[:, 2]+2) + 125*(vD[:, 3]+2)
    vcode = _H[idx]
    assert not (vcode[nz] == 255).any()
    t = m2
    # zero rows -> zero symbol
    vcode = np.where(nz, vcode, 0)
    rho[~nz] = 0
    t = np.where(nz, t, 0)
    return t, vcode, rho

def reconstruct_chunks(t, vcode, rho_dbl, trunc_b=None):
    """float chunk values 2^t * v * rho (true coords). trunc_b: None=exact,
    int>=1: keep b MSBs of residual coords, 0: skeleton (rho -> 1)."""
    rows = np.array([CODE_TO_ROW.get(int(c), 0) for c in vcode])
    vD = CB_D[rows]
    R = rho_dbl.copy()
    nz = np.any(R != 0, axis=1)
    if trunc_b == 0:
        R = np.where(nz[:, None], np.array([2, 0, 0, 0], dtype=np.int64), R)
    elif trunc_b is not None:
        w = np.zeros(len(R), dtype=np.int64)
        mx = np.abs(R).max(1)
        m = mx > 0
        w[m] = np.floor(np.log2(mx[m])).astype(np.int64) + 1
        sh = np.maximum(w - trunc_b, 0)
        half = np.where(sh > 0, 1 << np.maximum(sh - 1, 0), 0)
        R = ((R + np.sign(R) * half[:, None]) >> sh[:, None]) << sh[:, None]
        # keep odd norm validity loosely: if truncation zeroed rho, fall back
        z = ~np.any(R != 0, axis=1) & nz
        R[z] = np.array([2, 0, 0, 0], dtype=np.int64)
    prod = _hmul(vD, R).astype(np.float64) / 2.0
    return prod * np.exp2(t.astype(np.float64))[:, None]

def rho_width(rho_dbl):
    mx = np.abs(rho_dbl).max(1)
    w = np.zeros(len(rho_dbl), dtype=np.int64)
    m = mx > 0
    w[m] = np.floor(np.log2(mx[m])).astype(np.int64) + 1
    return w

def is_skeleton(rho_dbl):
    return (rho_dbl[:, 0] == 2) & (rho_dbl[:, 1] == 0) & (rho_dbl[:, 2] == 0) & (rho_dbl[:, 3] == 0)


def build_shell_codebook(norms):
    """All Hurwitz lattice points with squared norm in `norms` (small set).
    Returns (coords float [M,4], sqnorms float [M]). These are exactly the
    points 2^0 * v * rho with v in V48 and rho on odd shells dividing the norm
    — the multiplicative residual ladder realized as a flat VQ codebook.
    Norm-n coordinates stay in half-integer steps: still select-shift-add."""
    mx = int(np.ceil(2 * np.sqrt(max(norms))))
    r = np.arange(-mx, mx + 1)
    G = np.stack(np.meshgrid(r, r, r, r, indexing="ij"), -1).reshape(-1, 4)  # doubled
    par = (G & 1)
    hur = (par == par[:, :1]).all(1)
    G = G[hur]
    n4 = (G * G).sum(1)
    keep = np.isin(n4, [4 * n for n in norms])
    D = G[keep]
    return D.astype(np.float64) / 2.0, (D * D).sum(1) / 4.0

SHELL_LADDERS = {
    "L1": [1, 2],                # = V48 (5.58 bits)
    "L3": [1, 2, 3, 6],          # + norm-3 orbits          (~7.9 bits)
    "L5": [1, 2, 3, 5, 6, 10],   # + norm-5 orbits          (~9.0 bits)
    "L9": [1, 2, 3, 5, 6, 9, 10, 18],  # + norm-9           (~10.2 bits)
}


def quantize_weight_rows(W, kbits=3, gbits=4, stages=1):
    """Per-row scale variant: s_r = 2^{k_r} * gamma_r with k_r dyadic (native:
    shift alignment) and gamma_r in [1,2) snapped to a 2^gbits log grid (runs at
    the S7 elementwise boundary, one multiply per row OUTPUT, amortized).
    Per-chunk exponents become narrow offsets in [-2^{kbits-1}, 2^{kbits-1}-1].
    Rate: (log2(48)+kbits)/4 bpw + (4+gbits)/din per-row overhead."""
    out, din = W.shape
    nc = din // 4
    if stages > 1:
        target = W.copy(); recon_tot = np.zeros_like(W); parts = []
        for st in range(stages):
            q = quantize_weight_rows(target, kbits=kbits, gbits=gbits, stages=1)
            parts.append(q); recon_tot += q["What"].astype(np.float64)
            target = W - recon_tot
        return dict(stages=parts, What=recon_tot.astype(np.float32),
                    mse=float(((recon_tot - W) ** 2).mean()),
                    bpw=parts[0]["bpw"] * stages)
    ch = W.reshape(out, nc, 4)
    klo, khi = -(1 << (kbits - 1)), (1 << (kbits - 1)) - 1
    nrm = np.linalg.norm(ch, axis=2)
    s0 = np.median(nrm, axis=1) + 1e-12                 # per-row anchor
    # per-row scale search (5 half-octave candidates), then snap to grid
    best_err = np.full(out, np.inf); best_s = s0.copy()
    for j in range(-2, 3):
        s_r = s0 * 2.0 ** (j / 2)
        sc = np.repeat(s_r, nc)
        _, k, rec, _ = _quant_chunks(ch.reshape(-1, 4), sc)
        ko = k.astype(np.int64) - KBIAS
        # clamp preview: chunks outside the narrow window cost extra error
        bad = (ko < klo) | (ko > khi)
        err = ((rec - ch.reshape(-1, 4)) ** 2).sum(1)
        err = err + bad * (ch.reshape(-1, 4) ** 2).sum(1)   # penalize clip
        err_r = err.reshape(out, nc).sum(1)
        upd = err_r < best_err
        best_err = np.where(upd, err_r, best_err)
        best_s = np.where(upd, s_r, best_s)
    # snap: k_r dyadic + gamma on 2^gbits log grid
    k_r = np.floor(np.log2(best_s)).astype(np.int64)
    gam = best_s / np.exp2(k_r)
    g = np.clip(np.round(np.log2(gam) * (1 << gbits)), 0, (1 << gbits) - 1)
    s_snap = np.exp2(k_r) * np.exp2(g / (1 << gbits))
    # final quantize at snapped scales with narrow k window
    sc = np.repeat(s_snap, nc)
    u, k, rec, _ = _quant_chunks(ch.reshape(-1, 4), sc)
    ko = np.clip(k.astype(np.int64) - KBIAS, klo, khi)
    recon = (np.exp2(ko.astype(np.float64))[:, None] * CB[u]) * sc[:, None]
    zero = (ch.reshape(-1, 4) ** 2).sum(1) == 0
    recon[zero] = 0.0
    What = recon.reshape(out, din)
    codes = CODES[u].copy()
    codes[zero] = ZERO_CODE        # canonical zero record
    ko[zero] = 0
    koff = ko.reshape(out, nc)
    return dict(labels=codes.reshape(out, nc), koff=koff,
                k_row=k_r, gamma_code=g.astype(np.uint8),
                What=What.astype(np.float32),
                mse=float(((What - W) ** 2).mean()),
                bpw=(np.log2(48) + kbits) / 4 + (4 + gbits) / din,
                k_spread=float(np.mean(np.abs(koff))),
                clip_frac=float(np.mean((k.astype(np.int64) - KBIAS) != ko)))

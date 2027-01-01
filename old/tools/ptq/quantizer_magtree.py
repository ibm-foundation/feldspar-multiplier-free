"""mag_field=tree challenger encoder for the P2_QUANTIZER hook
(gpu_ptq_search.py; contract at the QUANTIZERS definition). D13's fair
A2 race: same settled weights, same codebook DIRECTIONS as the
incumbent, only the MAGNITUDE field swapped — flat octaves out,
closed-loop tiny-float tree (spec v4.11 §7, draft-normative) in.

Decode semantics this encoder targets (and the container reader +
scorer must reproduce): chunk_i = vals[sym_i] * 2^e_row * tree_mult_i
* s_row, with tree levels serialized via container v3's magtree
variant, per-row root scale s as the exact-dyadic side tensor
"<name>.tree_scale" (float64 IS a dyadic rational — written exactly),
and the direction symbols riding the UNCHANGED coded stream ("q_i the
chunk's coded lattice point carrying its own integer norm", §7).

Env: MT_SCHEDULE (default "3,3,2,2") — per-level node codebook bits.
Accounting: tree/scales bpw computed here; direction bytes are the
stream's own (measured at serialization — the honest number is the
container's, printed by the harness).
"""
import os
import sys
import zlib

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "reference", "v3"))
from fspec3 import magtree                      # noqa: E402
from fspec3.encode import RowEncoding           # noqa: E402
from fspec3.fastenc import _codebook            # noqa: E402

SCHEDULE = tuple(int(x) for x in
                 os.environ.get("MT_SCHEDULE", "3,3,2,2").split(","))


def tree_bits_per_row(schedule, m):
    """Serialized tree bits for one row of m chunks (index bits only;
    per-level codebooks are shared side info, counted separately)."""
    total, b, lvl = 0.0, 1, 0
    while b < m:
        nb = m // b
        if nb % 2 != 0:
            break
        k = 4 if nb % 4 == 0 else 2
        bits = schedule[min(lvl, len(schedule) - 1)]
        total += bits * (nb // k)
        b *= k
        lvl += 1
    return total


def encode_rows(name, W_settled, asq, ctx):
    W = W_settled if torch.is_tensor(W_settled) else torch.tensor(W_settled)
    dev = W.device
    W = W.to(torch.float64)
    R, C = W.shape
    m = C // 4
    e = np.asarray(ctx["e_rows"], dtype=np.int64)
    scale = torch.tensor(2.0, dtype=torch.float64, device=dev) ** \
        torch.tensor(e, dtype=torch.float64, device=dev)

    # Per-row codebooks: on RD runs the harness hands us the incumbent
    # allocator's per-row class assignment + class codebooks, so the
    # challenger's direction bits land exactly where the incumbent's
    # did (matched bytes at the allocator level). Non-RD: one book.
    rc_row = ctx.get("row_class")
    books = ctx.get("class_books")
    base = _codebook(ctx["RC"], ctx["MENU"])
    if rc_row is None:
        row_books = {None: (base[0], base[1], np.arange(R))}
    else:
        rc_arr = np.asarray(rc_row)
        row_books = {}
        for cn in sorted(set(rc_row)):
            v_np, sy = (base[0], base[1]) if cn == ctx["RC"] else books[cn]
            row_books[cn] = (v_np, sy, np.nonzero(rc_arr == cn)[0])

    Ch = W.reshape(R, m, 4)
    c = Ch.norm(dim=-1)                                       # (R, m)
    Cu = Ch / c.clamp_min(1e-300)[..., None]
    idx = torch.empty(R, m, dtype=torch.long, device=dev)
    qn = torch.empty(R, m, dtype=torch.float64, device=dev)
    row_syms = [None] * R
    row_rc = [None] * R
    for cn, (v_np, sy, rows_sel) in row_books.items():
        vals = torch.tensor(v_np, dtype=torch.float64, device=dev)
        vnorm = vals.norm(dim=1)
        n2 = vnorm ** 2
        rs = torch.tensor(rows_sel, dtype=torch.long, device=dev)
        # JOINT nearest-codeword at the ROW scale (the incumbent's own
        # argmin form): the codeword NORM carries per-chunk octave
        # structure — the tree CANNOT (admissible patterns are norm-banded
        # to +-1/8 octave/level by design; measured: cosine-only selection
        # + tree-carried scales scored near chance, +8.74 [1441507], and
        # the synthetic split probe localized the mass to exactly this).
        # Block budget caps the (rows, m, ncodes) fp64 cost tensor ~0.5 GB
        # (the old 2^24//ncodes formula ignored m and OOM'd, job 1440048).
        step = max(1, (1 << 26) // max(m * len(v_np), 1))
        for i in range(0, len(rows_sel), step):
            sel = rs[i:i + step]
            sc_b = scale[sel][:, None, None]                    # (B,1,1)
            cost = (sc_b ** 2) * n2[None, None, :] \
                - 2.0 * sc_b * (Ch[sel] @ vals.T)
            idx[sel] = cost.argmin(-1)
            del cost
        qn[rs] = vnorm[idx[rs]]
        for r in rows_sel:
            row_syms[r] = sy
            row_rc[r] = None if (cn is None or cn == ctx["RC"]) else cn

    # closed-loop tree over chunk norms: targets are the residual ratio
    # after directions * per-row 2^e (exactly the racer's loop, but the
    # directions come from the incumbent codebooks, per-row class)
    qn = qn * scale[:, None]                                  # (R, m)
    mult = torch.ones(R, m, dtype=torch.float64, device=dev)
    levels, b, lvl = [], 1, 0
    while b < m:
        nb = m // b
        if nb % 2 != 0:
            break              # odd group count: tree terminates (root absorbs)
        k = 4 if nb % 4 == 0 else 2
        T = (c ** 2).reshape(R, nb, b).sum(-1).sqrt()
        Q = ((qn * mult) ** 2).reshape(R, nb, b).sum(-1).sqrt().clamp_min(1e-300)
        tgt = (T / Q).reshape(R, nb // k, k)
        tgtu = (tgt / tgt.norm(dim=-1, keepdim=True).clamp_min(1e-300)) \
            .reshape(-1, k)
        bits = SCHEDULE[min(lvl, len(SCHEDULE) - 1)]
        g = torch.Generator(device="cpu").manual_seed(
            (zlib.crc32(name.encode()) & 0x7FFFFFFF) + lvl)  # stable across processes (str hash is salted)
        sub = tgtu[torch.randperm(len(tgtu), generator=g)[:4096].to(dev)].cpu().numpy()
        P, Pn = magtree.fit_codebook(sub, 2 ** bits, k)
        Pt = torch.tensor(P, dtype=torch.float64, device=dev)
        Pnt = torch.tensor(Pn, dtype=torch.float64, device=dev)
        node_idx = (tgtu @ Pnt.T).argmax(-1).reshape(R, nb // k)
        levels.append((node_idx.cpu().numpy().astype(np.int64), P))
        mult = mult * Pt[node_idx].reshape(R, nb).repeat_interleave(b, dim=1)
        b *= k
        lvl += 1

    # root scale: chunks live on disjoint coordinates, so the decoded row
    # norm is sqrt(sum |chunk|^2) with |chunk| = |vals[idx]| * 2^e * mult
    dec_norm = (qn * mult).norm(dim=1)
    s = (W.norm(dim=1) / dec_norm.clamp_min(1e-300)).cpu().numpy()
    # snap the root scale to f32 so the container side dyad round-trips
    # bit-exactly (side() reads back as f32); 2^-24 relative, declared
    s = s.astype(np.float32).astype(np.float64)

    idx_np = idx.cpu().numpy()
    rows_enc = [RowEncoding(e=int(e[r]),
                            syms=[row_syms[r][i] for i in idx_np[r]],
                            rc=row_rc[r])
                for r in range(R)]
    t_bits = tree_bits_per_row(SCHEDULE, m) * R
    cb_bits = sum(len(P) * P.shape[1] * 5 for _, P in levels)  # 2+3 bits/entry
    accounting = {
        "quantizer": "magtree",
        "schedule": list(SCHEDULE),
        "levels": len(levels),
        "tree_bpw": (t_bits + cb_bits) / (R * C),
        "scales_bpw": 64.0 / C,
        "directions_note": "stream-measured; incumbent codebook, unchanged",
        "_magtree_levels": levels,               # payload -> write_container(magtree=)
        "_tree_scale": s,                        # payload -> side dyad <name>.tree_scale
    }
    return rows_enc, accounting


def register(registry):
    registry["magtree"] = encode_rows

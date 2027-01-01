"""Chunk-adapted GPTQ for the positional codec: sequential 4-column
blocks, joint codeword choice per chunk, error propagated into the
not-yet-quantized columns through the calibration Hessian.

Standard GPTQ, block size 4, with the scalar quantizer replaced by the
exact codebook argmin under the block's inverse-Hessian diagonal
weighting. H = X^T X over calibration activations (damped); Hinv via
Cholesky. Row scale e is fixed per row up front (from a cheap weighted
pre-pass) — the sequential pass cannot re-search it.

Objective preserved end-to-end: minimize output-error proxy
||(W - Q) X||^2, which is what "final checkpoint quality" cares about.
"""
import numpy as np

from .encode import RowEncoding
from .fastenc import _codebook


def hessian_inverse(H, damp_frac=0.01):
    """Damped inverse via Cholesky, GPTQ-style."""
    H = H.astype(np.float64).copy()
    d = np.mean(np.diag(H))
    H[np.diag_indices_from(H)] += damp_frac * d + 1e-8
    L = np.linalg.cholesky(H)
    Hinv = np.linalg.inv(L.T) @ np.linalg.inv(L)
    return Hinv


def prune_then_permute(W, Hinv, act_sq, row_sample=2048, cand=128,
                       seed=7, prune_ratio=None, noise_rc="C0",
                       noise_gamma=1.0):
    """David's golden-recipe order: prune FIRST, then permute.

    Stage 1 — unstructured 50%-per-row prune by weighted saliency
    (w^2 E[x^2]), SparseGPT-style column sweep with error propagation
    into later columns.
    Stage 2 — a permutation PACKING THE SURVIVORS: greedy chunk
    assembly choosing 4 columns at a time to minimize per-row live
    counts exceeding 2 (the codebook's 2-sparse stratum capacity),
    scored on a row subsample.

    Returns (W_pruned_permuted, perm, mask_permuted)."""
    rng = np.random.default_rng(seed)
    W = W.astype(np.float64).copy()
    R, C = W.shape
    sal = (W * W) * np.maximum(act_sq, 1e-12)[None, :]
    if prune_ratio is not None:                      # legacy fixed ratio
        thresh = np.quantile(sal, prune_ratio, axis=1, keepdims=True)
    else:
        # natural importance threshold (David): ZERO is a codeword, so
        # prune exactly what sits below the codebook's own noise floor —
        # the per-coordinate weighted residual energy of a cheap trial
        # encode of this tensor at the operating rate. The ratio is an
        # OUTPUT, not a knob.
        from .fastenc import _codebook
        vals, _, n2c, _ = _codebook(noise_rc, 0)
        rs = rng.choice(R, size=min(256, R), replace=False)
        Ws = W[rs]
        rms = np.maximum(np.sqrt((Ws * Ws).mean(axis=1)), 1e-30)
        sc = np.power(2.0, np.round(np.log2(rms)) - 2.0)[:, None]
        sq = np.maximum(act_sq, 1e-12)
        Z = (Ws / sc).reshape(-1, 4)
        idx = np.argmin(n2c[None, :] - 2.0 * (Z @ vals.T), axis=1)
        resid = ((Z - vals[idx]) * np.repeat(sc, C // 4, axis=0)) ** 2
        floor = float((resid.reshape(len(rs), C)
                       * sq[None, :]).mean())        # per-coord energy
        thresh = noise_gamma * floor
    keep = sal > thresh
    for c in range(C):
        pruned = ~keep[:, c]
        if not pruned.any():
            continue
        err = np.where(pruned, W[:, c], 0.0) / max(Hinv[c, c], 1e-12)
        if c + 1 < C:
            W[:, c + 1:] -= np.outer(err, Hinv[c, c + 1:])
        W[pruned, c] = 0.0
    rows = rng.choice(R, size=min(row_sample, R), replace=False)
    live = keep[rows].astype(np.float64)             # (S, C)
    remaining = list(np.argsort(-live.sum(axis=0)))
    perm = []
    while remaining:
        seed_c = remaining.pop(0)
        group = [seed_c]
        v = live[:, seed_c].copy()
        for _ in range(min(3, len(remaining))):
            pool = remaining if len(remaining) <= cand else \
                [remaining[i] for i in
                 rng.choice(len(remaining), cand, replace=False)]
            cols = live[:, pool]                     # (S, |pool|)
            over = np.maximum(v[:, None] + cols - 2.0, 0.0).sum(axis=0)
            pick = pool[int(np.argmin(over))]
            group.append(pick)
            v += live[:, pick]
            remaining.remove(pick)
        perm.extend(group)
    perm = np.array(perm, dtype=np.int64)
    return W[:, perm], perm, keep[:, perm]


def support_bits(rc_name, menu_id, sample_costs, target_bits=None):
    """Per-code bit costs from the empirical STRATUM distribution
    (support size 0/1/2/4 — the codebook has no 3-stratum): a free-pass
    histogram over sample argmins gives stratum probabilities; codes
    price at -log2(p_stratum / |stratum|). Flexible 1-/2-/4-support
    allocation then falls out of the lambda-weighted argmin."""
    from .fastenc import _codebook
    vals, _, _, _ = _codebook(rc_name, menu_id)
    supp = (np.abs(vals) > 1e-12).sum(axis=1)        # 0,1,2,4 per code
    idx = np.argmin(sample_costs, axis=1)
    bits = np.empty(len(vals))
    for s in np.unique(supp):
        m = supp == s
        p = max((supp[idx] == s).mean(), 1e-4)
        bits[m] = -np.log2(p / m.sum())
    return bits


def permute_search(Wp, keep, act_sq, rc_name, menu_id=0, K=64,
                   row_sample=512, greedy_perm=None, seed=11,
                   uniform_w=0.15):
    """David's move: after pruning, try many stratum-respecting shuffles
    and keep the one with the LEAST HEALING TO DO — scored as the total
    activation-weighted masked-argmin cost (2-live cap) of the packed
    survivors on a row sample. Candidates: random independent shuffles
    of the mostly-live and mostly-dead column halves slotted into the
    (keep,keep,prune,prune) template, plus the greedy packing as
    candidate 0. Returns the winning permutation."""
    from .fastenc import _codebook
    rng = np.random.default_rng(seed)
    vals, _, _, _ = _codebook(rc_name, menu_id)
    support = (np.abs(vals) > 1e-12)
    allowed = np.zeros((16, len(vals)), dtype=bool)
    for p in range(16):
        pat = np.array([(p >> i) & 1 for i in range(4)], dtype=bool)
        allowed[p] = ~(support & ~pat[None, :]).any(axis=1)
    R, C = Wp.shape
    rows = rng.choice(R, size=min(row_sample, R), replace=False)
    Ws = Wp[rows]
    sqs = np.maximum(act_sq, 1e-12)
    rms = np.maximum(np.sqrt((Ws * Ws).mean(axis=1)), 1e-30)
    scale = np.power(2.0, np.round(np.log2(rms)) - 2.0)[:, None]
    live_frac = keep[rows].mean(axis=0)
    order = np.argsort(-live_frac, kind="stable")
    half = C // 2
    keeps0, prunes0 = order[:half], order[half:]

    # permutation-invariant part of the weighted error, to keep the
    # healing score positive so the uniformity factor scales sanely
    const = float(((Ws / scale) ** 2 * sqs[None, :]).sum())

    def score(perm):
        Zw = (Ws[:, perm] / scale) * sqs[perm][None, :]
        Z = Zw.reshape(-1, C // 4, 4)
        sal = (Ws[:, perm] ** 2 * sqs[perm][None, :]).reshape(
            -1, C // 4, 4)
        top2 = np.argsort(-sal, axis=2)[:, :, :2]
        pbits = (1 << top2[:, :, 0]) | (1 << top2[:, :, 1])
        cost = np.einsum("snc,kc->snk", Z, vals)
        n2w = np.einsum("nc,kc->nk", sqs[perm].reshape(C // 4, 4),
                        vals * vals)
        full = n2w[None, :, :] - 2.0 * cost
        full = np.where(allowed[pbits], full, np.inf)
        healing = const + float(full.min(axis=2).sum())
        # secondary objective (David): roughly uniform chunk mass per
        # row, so every chunk sits inside the 4-octave row menu
        m = sal.sum(axis=2)                         # (S, n) chunk mass
        cv2 = float((m.var(axis=1)
                     / (m.mean(axis=1) ** 2 + 1e-30)).mean())
        return healing * (1.0 + uniform_w * cv2)

    def template(kp, pr):
        perm = np.empty(C, dtype=np.int64)
        perm[0::4] = kp[0::2]
        perm[1::4] = kp[1::2]
        perm[2::4] = pr[0::2]
        perm[3::4] = pr[1::2]
        return perm

    def balanced(kp, pr):
        """big-with-small pairing: equalizes chunk masses."""
        perm = np.empty(C, dtype=np.int64)
        perm[0::4] = kp[:half // 2]
        perm[1::4] = kp[::-1][:half // 2]
        perm[2::4] = pr[:half // 2]
        perm[3::4] = pr[::-1][:half // 2]
        return perm

    cands = []
    if greedy_perm is not None:
        cands.append(np.asarray(greedy_perm))
    cands.append(template(keeps0, prunes0))
    cands.append(balanced(keeps0, prunes0))
    for i in range(K):
        kp = rng.permutation(keeps0)
        pr = rng.permutation(prunes0)
        cands.append(template(kp, pr) if i % 2 == 0
                     else balanced(np.sort(kp)[::-1], pr))
    scores = [score(p) for p in cands]
    order_s = np.argsort(scores)
    seeds = [cands[i].copy() for i in order_s[:4]]   # multi-start

    # ---- search the space hard: sampled steepest-descent 2-opt ----
    # (swap columns between chunks, slot-respecting; the score is
    # delta-updatable so proposals are near-free)
    def chunk_costs(perm):
        Zw = (Ws[:, perm] / scale) * sqs[perm][None, :]
        Z = Zw.reshape(-1, C // 4, 4)
        sal = (Ws[:, perm] ** 2 * sqs[perm][None, :]).reshape(
            -1, C // 4, 4)
        top2 = np.argsort(-sal, axis=2)[:, :, :2]
        pbits = (1 << top2[:, :, 0]) | (1 << top2[:, :, 1])
        n2w = np.einsum("nc,kc->nk", sqs[perm].reshape(C // 4, 4),
                        vals * vals)
        full = n2w[None, :, :] - 2.0 * np.einsum("snc,kc->snk", Z, vals)
        full = np.where(allowed[pbits], full, np.inf)
        return full.min(axis=2), sal.sum(axis=2)      # (S,n), (S,n)

    n = C // 4

    def descend(best, rounds):
        cc, mass = chunk_costs(best)
        cur = const + float(cc.sum())
        cur_cv2 = float((mass.var(axis=1)
                         / (mass.mean(axis=1) ** 2 + 1e-30)).mean())
        cur_score = cur * (1.0 + uniform_w * cur_cv2)
        stall = 0
        for _ in range(rounds):
            prop = rng.integers(0, C, size=(256, 2))
            # slot-respecting: keep-slots with keep-slots, prune with prune
            ok = ((prop[:, 0] % 4 < 2) == (prop[:, 1] % 4 < 2)) & \
                 (prop[:, 0] // 4 != prop[:, 1] // 4)
            prop = prop[ok]
            best_gain, best_swap = 0.0, None
            for a, b in prop:
                ca, cb = a // 4, b // 4
                colsA = best[4 * ca:4 * ca + 4].copy()
                colsB = best[4 * cb:4 * cb + 4].copy()
                colsA[a % 4], colsB[b % 4] = best[b], best[a]
                cols = np.concatenate([colsA, colsB])     # 8 columns
                Wsub = Ws[:, cols]                        # (S, 8)
                sq8 = sqs[cols]
                Z = ((Wsub / scale) * sq8[None, :]).reshape(-1, 2, 4)
                sal = (Wsub ** 2 * sq8[None, :]).reshape(-1, 2, 4)
                top2 = np.argsort(-sal, axis=2)[:, :, :2]
                pbits = (1 << top2[:, :, 0]) | (1 << top2[:, :, 1])
                n2w = np.einsum("nc,kc->nk", sq8.reshape(2, 4),
                                vals * vals)
                full = n2w[None] - 2.0 * np.einsum("snc,kc->snk", Z,
                                                   vals)
                full = np.where(allowed[pbits], full, np.inf)
                nc = full.min(axis=2)
                nm = sal.sum(axis=2)
                sel = [ca, cb]
                d_cost = float((nc - cc[:, sel]).sum())
                m2 = mass.copy()
                m2[:, sel] = nm
                cv2 = float((m2.var(axis=1)
                             / (m2.mean(axis=1) ** 2 + 1e-30)).mean())
                new_score = (cur + d_cost) * (1.0 + uniform_w * cv2)
                gain = cur_score - new_score
                if gain > best_gain:
                    best_gain, best_swap = gain, (a, b, nc, nm, d_cost,
                                                  cv2)
            if best_swap is None:
                stall += 1
                if stall >= 3:
                    break
                continue
            stall = 0
            a, b, nc, nm, d_cost, cv2 = best_swap
            best[a], best[b] = best[b], best[a]
            cc[:, [a // 4, b // 4]] = nc
            mass[:, [a // 4, b // 4]] = nm
            cur += d_cost
            cur_cv2 = cv2
            cur_score = cur * (1.0 + uniform_w * cur_cv2)
        return best, cur_score

    results = [descend(s, 400) for s in seeds]
    final_scores = [r[1] for r in results]
    winner = results[int(np.argmin(final_scores))][0]
    scores.extend(final_scores)
    return winner, scores


def encode_tensor_gptq(W, rc_name, Hinv, e_rows, menu_id=0,
                       prune_live=None, act_sq=None, rd_lambda=0.0,
                       code_bits=None):
    """W: (R, C); Hinv: (C, C); e_rows: per-row scale exponents (fixed).
    Returns list[RowEncoding]. Non-glue classes only.

    prune_live=k fuses gold-recipe prune-to-codebook-support into the
    sequential pass (SparseGPT+GPTQ): per chunk and row, keep the k
    highest-saliency coordinates (w^2 / [H^-1]_ii), restrict the
    codeword argmin to codes supported inside that pattern, and
    propagate the combined prune+quantize error. k=2 is the gold
    frontier (the 2-sparse stratum = the twist-1 shell; 3-live is
    dominated because no 3-sparse stratum exists)."""
    vals, syms, _, _ = _codebook(rc_name, menu_id)
    R, C = W.shape
    n = C // 4
    Wk = W.astype(np.float64).copy()
    scale = np.power(2.0, np.asarray(e_rows, dtype=np.float64))[:, None]
    idx_all = np.empty((R, n), dtype=np.int64)
    if prune_live is not None:
        support = (np.abs(vals) > 1e-12)            # (ncodes,4)
        # allowed[pattern_bits, code]: code support subset of pattern
        allowed = np.zeros((16, len(vals)), dtype=bool)
        for p in range(16):
            pat = np.array([(p >> i) & 1 for i in range(4)], dtype=bool)
            allowed[p] = ~(support & ~pat[None, :]).any(axis=1)
    for c in range(n):
        cols = slice(4 * c, 4 * c + 4)
        Hb = Hinv[cols, cols]                       # (4,4)
        # per-coordinate weights for the joint 4-dim codeword argmin:
        # default GPTQ-style 1/diag(Hinv) block; act_sq (E[x^2]) override
        # measured stronger on this codebook (hybrid recipe)
        if act_sq is not None:
            wgt = np.maximum(act_sq[4 * c:4 * c + 4], 1e-12)
        else:
            wgt = 1.0 / np.maximum(np.diag(Hb), 1e-12)  # (4,)
        z = Wk[:, cols] / scale                     # (R,4) in code units
        vw = vals * wgt[None, :]                    # (ncodes,4)
        cost = (vals * vw).sum(1)[None, :] - 2.0 * (z @ vw.T)
        if prune_live is not None:
            sal = (Wk[:, cols] ** 2) * wgt[None, :]  # (R,4) saliency
            keep = np.argsort(-sal, axis=1)[:, :prune_live]
            pbits = np.zeros(R, dtype=np.int64)
            for j in range(prune_live):
                pbits |= 1 << keep[:, j]
            cost = np.where(allowed[pbits], cost, np.inf)
        if rd_lambda > 0.0 and code_bits is not None:
            cost = cost + rd_lambda * code_bits[None, :]
        idx = np.argmin(cost, axis=1)
        idx_all[:, c] = idx
        Q = vals[idx] * scale                       # (R,4) weight units
        err = Wk[:, cols] - Q
        # propagate into remaining columns: E = err @ inv(Hb); then
        # W[:, later] -= E @ Hinv[block, later]
        E = err @ np.linalg.inv(Hb)
        rest = slice(4 * c + 4, C)
        if rest.start < C:
            Wk[:, rest] -= E @ Hinv[cols, rest]
        Wk[:, cols] = Q
    return [RowEncoding(e=int(e_rows[r]),
                        syms=[syms[i] for i in idx_all[r]])
            for r in range(R)]

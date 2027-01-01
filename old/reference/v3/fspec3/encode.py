"""Quantization machinery for spec v3.0: per-row scale, exact nearest-code
search by exhaustive enumeration, E8 glue joint choice, and promotion.

The reference encoder brute-forces the per-class codebook (<= 3073 codes
per chunk at C2), which is exact and vectorized but makes no speed claims;
spec §10 makes encoder strategy non-normative — any stream satisfying
§3-§7 is valid. Coarse-to-fine search over the address trie is the fast
path and belongs to a later optimization pass, not this reference.

No error feedback here yet: carry-form accumulation is open item G5 and
lands at the engine layer when it lands.
"""
from dataclasses import dataclass
from itertools import product

import numpy as np

from .codeword import Codeword, ZERO, value_f
from .numeral import DIGITS_D
from .rateclass import CLASSES, MENUS, N_OCTAVES


def enumerate_codebook(rc, menu_id=0):
    """All per-chunk symbols of a rate class under a support menu.

    Returns (vals, syms): vals is (n,4) float64 with the octave folded in
    (row of vals = 2^o * V), syms[i] = (o, codeword) with codeword ZERO or
    a Codeword. ZERO, when the menu allows it, is index 0.

    Ternary classes (ternary.py): the 4-fold product of the depth-d NAF
    value set, syms = (0, TritChunk); menus do not apply (menu_id must be
    0) and there is no ZERO symbol distinct from the all-zero chunk.
    """
    if rc.ternary:
        assert menu_id == 0, "support menus do not apply to ternary classes"
        from .ternary import enumerate_ternary_codebook
        return enumerate_ternary_codebook(rc.depth)
    _, units, zero_ok = MENUS[menu_id]
    syms = []
    if zero_ok:
        syms.append((0, ZERO))
    twists = (0, 1) if rc.twist_free else (0,)
    for o in range(N_OCTAVES):
        for t in twists:
            for u in units:
                for tail in product((0, 1, 2, 3), repeat=rc.T):
                    syms.append((o, Codeword(t, u, tail)))
    vals = np.zeros((len(syms), 4))
    for i, (o, cw) in enumerate(syms):
        if cw is not ZERO:
            vals[i] = np.array(value_f(cw)) * (2.0 ** o)
    return vals, syms


@dataclass
class RowEncoding:
    e: int              # row scale exponent; chunk denotation is 2^(e+o) V
    syms: list          # per chunk: (o, Codeword-or-ZERO)
    rc: str = None      # per-row rate class (R4, spec §5); None = the
                        # stream/tensor default class


def canonicalize_row(enc):
    """Canonical scale split (spec v4.4 §4, a SHOULD).

    e and o enter the denotation 2^(e+o) V only through their sum, so
    e -> e+d, o -> o-d over live chunks is exactly value-preserving for
    d in [max o - 3, min o]. Emit the representative d = min live o, so
    min live o == 0; an all-ZERO row (whose e is unobservable) carries
    e = 0. Head unit, twist, and tail digits are untouched: this is a
    relabeling, never a re-encode. ZERO chunks carry no octave field
    (§5) and are left alone.
    """
    live = [o for (o, cw) in enc.syms if cw is not ZERO]
    if not live:
        return RowEncoding(e=0, syms=list(enc.syms), rc=enc.rc)
    d = min(live)
    if d == 0:
        return enc
    return RowEncoding(
        e=enc.e + d,
        syms=[(o - d, cw) if cw is not ZERO else (o, cw)
              for (o, cw) in enc.syms],
        rc=enc.rc)


def _nearest(chunks, vals, scale):
    """(N,4) chunks vs (n,4) codebook at scale: per-chunk argmin and SSE."""
    d = chunks[:, None, :] - scale * vals[None, :, :]
    sse = np.einsum("ncd,ncd->nc", d, d)
    idx = np.argmin(sse, axis=1)
    return idx, sse


def _encode_row_at_e(chunks, rc, vals, syms, e):
    scale = 2.0 ** e
    idx, sse = _nearest(chunks, vals, scale)
    if not rc.glue:
        return [syms[i] for i in idx], float(sse[np.arange(len(idx)), idx].sum())

    # E8 glue (§6): chunks 2m,2m+1 share the position-0 tail digit; a pair
    # containing ZERO carries no glue digit and decodes independently.
    d0 = np.array([-1 if cw is ZERO else cw.tail[0] for _, cw in syms])
    has_zero = d0[0] == -1 and syms[0][1] is ZERO
    out, total = [], 0.0
    for m in range(0, len(chunks), 2):
        a, b = sse[m], sse[m + 1]
        best = None
        for g in range(4):
            sel = d0 == g
            ia = np.argmin(np.where(sel, a, np.inf))
            ib = np.argmin(np.where(sel, b, np.inf))
            c = a[ia] + b[ib]
            if best is None or c < best[0]:
                best = (c, ia, ib)
        if has_zero:
            ia, ib = np.argmin(a), np.argmin(b)
            for c, pa, pb in ((a[0] + b[ib], 0, ib), (a[ia] + b[0], ia, 0)):
                if c < best[0]:
                    best = (c, pa, pb)
        out += [syms[best[1]], syms[best[2]]]
        total += float(best[0])
    return out, total


def encode_rows(W, rc_name, menu_id=0, e=None, e_search=range(-4, 2)):
    """Quantize W (R, 4N) to per-row encodings. e=None searches the row
    exponent over e0+e_search where e0 anchors the octave menu to the row
    RMS, and the result is put in the canonical scale split of spec v4.4
    §4 (min live o == 0), so the stream is a function of the weights and
    not of search order. An explicitly given e (int or per-row sequence)
    is honored exactly and left uncanonicalized: pinning the exponent is
    a deliberate choice, and the split is value-neutral either way."""
    rc = CLASSES[rc_name]
    W = np.asarray(W, dtype=np.float64)
    R, C = W.shape
    assert C % 4 == 0
    if rc.glue:
        assert (C // 4) % 2 == 0, "glue topology needs an even chunk count"
    vals, syms = enumerate_codebook(rc, menu_id)
    rows = []
    for r in range(R):
        chunks = W[r].reshape(-1, 4)
        if e is None:
            rms = max(float(np.sqrt((chunks ** 2).mean())), 1e-30)
            e0 = int(np.round(np.log2(rms)))
            cands = [e0 + de for de in e_search]
        else:
            cands = [e if np.isscalar(e) else e[r]]
        best = None
        for ec in cands:
            s, cost = _encode_row_at_e(chunks, rc, vals, syms, ec)
            if best is None or cost < best[0]:
                best = (cost, ec, s)
        enc = RowEncoding(e=best[1], syms=best[2])
        rows.append(enc if e is not None else canonicalize_row(enc))
    return rows


def _qmulf(a, b):
    a0, a1, a2, a3 = a
    b0, b1, b2, b3 = b
    return np.array([a0*b0 - a1*b1 - a2*b2 - a3*b3,
                     a0*b1 + a1*b0 + a2*b3 - a3*b2,
                     a0*b2 - a1*b3 + a2*b0 + a3*b1,
                     a0*b3 + a1*b2 - a2*b1 + a3*b0])


def _centroid_table(jmax=8):
    """centroid_term(t, j) = beta^t c_j, the expected dropped-suffix value
    for j dropped digits (v3.1 change note, edit E2; independently
    verified by verify_v31_note.py). c_j = sum_{k<j} beta^k dbar with
    dbar the digit-set mean (1/2, 1/4, 1/4, 0). All entries dyadic, so
    the correction is shift-add in an integer datapath; here exact
    floats. Serve-time only — never folded into stored strings."""
    beta = np.array([-1.0, -1.0, 0.0, 0.0])
    dbar = np.array(DIGITS_D, dtype=float).mean(axis=0) / 2.0
    c = np.zeros(4)
    pw = np.array([1.0, 0.0, 0.0, 0.0])
    tab = {0: [np.zeros(4)], 1: [np.zeros(4)]}
    for _ in range(jmax):
        c = c + _qmulf(pw, dbar)
        pw = _qmulf(beta, pw)
        tab[0].append(c.copy())
        tab[1].append(_qmulf(beta, c))
    return tab


CENTROID = _centroid_table()


def decode_rows(rows, drop=0, centroid=False):
    """Rows -> float array; drop truncates the m finest tail digits of
    every chunk (spec §6 degraded operating point), never re-encoding.

    centroid=True adds the expected dropped-suffix value 2^(e+o) β^t c_j
    per truncated chunk (v3.1-note E2): removes the exactly-known bias of
    truncation-serving (~1.3-2.0 dB of the served penalty on uniform
    inputs). Valid in both serving modes; a no-op at drop=0."""
    out = []
    for row in rows:
        vs = []
        for o, cw in row.syms:
            v = np.array(value_f(cw, drop)) * (2.0 ** (row.e + o))
            if centroid and cw is not ZERO:
                j = min(drop, len(cw.tail))
                if j:
                    v = v + CENTROID[cw.t][j] * (2.0 ** (row.e + o))
            vs.append(v)
        out.append(np.concatenate(vs))
    return np.array(out)


# Promotion (spec §6, framing §6) is PREFIX semantics: the stored string is
# the full-depth object; every degraded operating point is a suffix
# truncation of it (decode_rows drop=m), and promotion restores already-
# stored finest digits (drop m -> m-1). Appending a digit at a position the
# stored string never had is NOT an operation this codec defines: one
# position down is a factor beta, and beta^2 = 2i, so such a move would
# smuggle an i-rotation the tail digits cannot absorb. Encode at the
# deepest class you will ever serve; serve shallower classes as prefixes.

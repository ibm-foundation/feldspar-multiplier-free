#!/usr/bin/env python3
"""008 — all-in-codebook PTQ eval: coded embeddings + spec-§8 attention.

Loads the record container, then per P8_ARM:
  a1   coded wte/wpe (C2, per-row e menu), attention fp32
  a2   a1 + coded K per (position, head) vector; Q,V exact-int (§1)
  a2v  a1 + coded K AND coded V (ordering control vs a2)
  a3   a2 + pow2 attention weights (§8.4 shift-add semantics)
  a4   a2v + the §12 integer-profile softmax: base-2 windowed sum on
       the dyadic score grid, exact-integer numerator/denominator, one
       declared reciprocal per (token, head). Replaces a3's reliance
       on the §8.5 softmax EXCLUSION with actual §12 semantics.

Arithmetic is fp32 torch over exactly-representable coded values —
a bit-faithful simulation of the integer datapath (G10 owns the real
one). For a4 the softmax accumulators are exact int64 and the AV
accumulation is float64 (every operand exactly representable). Softmax
fp32 excluded per §8.5 in a1-a3, declared. Operand encoder: exact
argmin over the declared e menu (§10 duty).

a4 conformance note: §12-§15 are DRAFT-NORMATIVE in v3.2 and the
Appendix C tables are NOT ISSUED, so this arm MUST NOT and does not
claim the integer inference profile. Its 2^f fractional table is
generated here from the reference construction and declared
PROVISIONAL; the profile claim waits on Appendix C + a G10 bit-identity
demonstration.
"""
import math
import os
import sys
import time

import numpy as np
import torch

REPO = os.environ.get("P8_REPO",
                      "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))

from fspec3.container import read_container   # noqa: E402
from fspec3.fastenc import _codebook          # noqa: E402
from fspec3.fastenc import decode_tensor_mixed  # noqa: E402

DEV = os.environ.get("P8_DEV", "cuda")
ARM = os.environ.get("P8_ARM", "a1")
MODEL = os.environ.get("P8_MODEL", "gpt2")
CONTAINER = os.environ.get("P8_CONTAINER", "")
CTX = int(os.environ.get("P8_CTX", "512"))
EVAL_TOKENS = int(os.environ.get("P8_EVAL_TOKENS", "16384"))
KV_RC = os.environ.get("P8_KV_RC", "C2")
EMB_RC = os.environ.get("P8_EMB_RC", "C2")
POW2_FLOOR = 2.0 ** int(os.environ.get("P8_POW2_FLOOR", "-16"))

# --- a4: spec v3.2 §12 integer-profile softmax parameters (declared) ---
S_SPAN = int(os.environ.get("P8_S", "16"))      # window span S (§12)
F_S = int(os.environ.get("P8_FS", "8"))         # score-grid fraction f_s
F_T = int(os.environ.get("P8_FT", "20"))        # exp table value fraction
K_P = int(os.environ.get("P8_KP", "24"))        # probability fraction bits
RECIP = os.environ.get("P8_RECIP", "intdiv_rne")
FOLD = os.environ.get("P8_FOLD", "recode")      # recode | scale
LN2_INV = 1.0 / math.log(2.0)

IDS = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "..", "fixtures", "token_ids.npz"))
EVAL = IDS["eval"][:EVAL_TOKENS].astype(np.int64)

_VALS = {}


def vals_of(rc):
    if rc not in _VALS:
        v, _, _, _ = _codebook(rc, 0)
        _VALS[rc] = torch.tensor(v, device=DEV, dtype=torch.float32)
    return _VALS[rc]


def code_rows(W, rc, e_menu=(-3, -2, -1, 0, 1)):
    """Exact argmin encode of (R, C) rows: per-row e over the declared
    menu, per-chunk symbol from the rc codebook. Row-blocked: the full
    (R, n, K) cost tensor is never materialized."""
    vals = vals_of(rc)
    R, C = W.shape
    n = C // 4
    n2 = (vals * vals).sum(1)
    out = torch.empty_like(W)
    blk = max(1, (1 << 27) // (n * len(vals)))
    for r0 in range(0, R, blk):
        Wb = W[r0:r0 + blk]
        Rb = len(Wb)
        rms = Wb.pow(2).mean(1).sqrt().clamp_min(1e-30)
        e0 = torch.round(torch.log2(rms))
        z = Wb.reshape(Rb, n, 4)
        best_cost = torch.full((Rb,), float("inf"), device=DEV)
        best_dec = torch.empty_like(Wb)
        for de in e_menu:
            scale = (2.0 ** (e0 + de)).clamp(2.0 ** -30, 2.0 ** 30)
            zz = z / scale[:, None, None]
            cost = n2[None, None, :] - 2.0 * torch.einsum(
                "rnc,kc->rnk", zz, vals)
            idx = cost.argmin(2)
            dec = (vals[idx] * scale[:, None, None]).reshape(Rb, C)
            c = (dec - Wb).pow(2).sum(1)
            better = c < best_cost
            best_cost = torch.where(better, c, best_cost)
            best_dec[better] = dec[better]
        out[r0:r0 + blk] = best_dec
    return out


def nll(model, ids):
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - CTX, CTX):
            w = torch.tensor(ids[i:i + CTX], device=DEV)[None]
            out = model(w, labels=w)
            tot += float(out.loss) * (CTX - 1)
            n += CTX - 1
    return tot / n


def dyadize(a, bits=16):
    """int16 x 2^s dyadic sidecar, matching the 002 container rule."""
    m = float(a.abs().max())
    if m == 0.0:
        return a
    step = 2.0 ** math.ceil(math.log2(m / (2 ** (bits - 1) - 1)))
    return torch.round(a / step) * step


def fold_query_ln2(tr, rc):
    """§12/§13 export fold: 1/ln2 into the QUERY projection.

    Applied in the export path over decoded values and then re-coded, so
    the served query operand stays on the codebook and no runtime
    multiply exists. It is NEVER written back to the source checkpoint —
    a folded checkpoint is wrong for any layer still serving in fp.

    Deviation, declared: the record container coded c_attn with per-row
    rate classes (R4); the re-code after the fold uses the single class
    `rc`. The fold+re-code is a second quantization of an already-coded
    tensor, so arm a4 carries its cost; FOLD=scale is the control that
    isolates §12 softmax semantics from it. The production fix is an
    encoder-side fold in 002 (fold before the FIRST coding pass).
    """
    n = 0
    with torch.no_grad():
        for blk in tr.h:
            c = blk.attn.c_attn
            E = c.weight.shape[0]                   # Conv1D: (in, 3*in)
            Wq = (c.weight[:, :E].T * LN2_INV).contiguous()
            c.weight.data[:, :E] = code_rows(Wq, rc).T
            if c.bias is not None:
                c.bias.data[:E] = dyadize(c.bias.data[:E] * LN2_INV)
            n += 1
    return n


_EXP_TABLE = {}


def exp_table():
    """PROVISIONAL 2^f-entry base-2 exponential fractional table (§12).

    T[j] = round(2^(-j/2^F_S) * 2^F_T), an F_T-fraction fixed-point value
    for the fractional part of a negative base-2 exponent. Generated from
    the reference construction, NOT hand-transcribed. Appendix C is
    unissued (§16), so this table carries no conformance claim.

    Table lookup is exact: scores live on the 2^-F_S grid, so the
    fractional part of s_max - s indexes an entry directly. No
    interpolation ever occurs (§14 forbids it).
    """
    key = (F_S, F_T)
    if key not in _EXP_TABLE:
        j = np.arange(1 << F_S, dtype=np.float64)
        t = np.rint(np.exp2(-j / (1 << F_S)) * (1 << F_T)).astype(np.int64)
        _EXP_TABLE[key] = torch.tensor(t, device=DEV, dtype=torch.int64)
    return _EXP_TABLE[key]


def rne_div(num, den):
    """Integer division with round-to-nearest-even — a §12 declared
    conformant reciprocal mode. Exactly reproducible, no fp division."""
    q = torch.div(num, den, rounding_mode="floor")
    r = num - q * den
    two_r = r << 1
    up = two_r > den
    tie = two_r == den
    return q + up.to(q.dtype) + (tie & (q & 1).bool()).to(q.dtype)


def softmax_b2_windowed(scores, valid):
    """§12 base-2 windowed softmax, exact-integer evaluation.

    scores: fp32 logits ALREADY carrying the 1/ln2 base fold, on the
    declared score grid. valid: bool mask of in-context positions.

    Returns fixed-point probabilities with K_P fraction bits (int64) —
    the caller applies them to V and rescales by 2^-K_P.

    (1) snap to the declared grid 2^-F_S -- the grid the integer
        datapath produces; scores are never rounded off it afterwards.
    (2) exact subtraction from the row maximum.
    (3) 2^(s-smax) = left barrel shift by (S - integer part) applied to
        the F_T-fraction table entry for the fractional part.
    (4) numerator and denominator accumulate as exact int64.
    (5) one declared reciprocal per (token, head).
    """
    neg = torch.finfo(scores.dtype).min / 4
    s_fx = torch.round(scores.clamp_min(neg).double()
                       * (1 << F_S)).to(torch.int64)
    s_fx = torch.where(valid, s_fx, torch.full_like(s_fx, -(1 << 62)))
    s_max = s_fx.max(dim=-1, keepdim=True).values

    u = (s_max - s_fx).clamp_min(0)                  # >= 0, grid units
    keep = valid & (u <= (S_SPAN << F_S))
    u = torch.where(keep, u, torch.zeros_like(u))
    i = u >> F_S                                     # integer part
    j = u & ((1 << F_S) - 1)                         # fractional part

    num = exp_table()[j] << (S_SPAN - i)             # exact, F_T frac
    num = torch.where(keep, num, torch.zeros_like(num))
    den = num.sum(dim=-1, keepdim=True).clamp_min(1)

    if RECIP != "intdiv_rne":
        raise SystemExit(f"undeclared reciprocal mode {RECIP!r}")
    return rne_div(num << K_P, den)


def patch_attention(model, code_k, code_v, pow2_a, b2_softmax=False):
    """Register a custom attention implementation carrying the §8
    operand treatment, and point the model at it."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def coded_heads(x, rc):
        # x: (B, H, T, D) -> encode each (position, head) vector
        B, H, T, D = x.shape
        flat = x.permute(0, 2, 1, 3).reshape(B * T * H, D)
        dec = code_rows(flat, rc)
        return dec.reshape(B, T, H, D).permute(0, 2, 1, 3)

    def fcs_attn(module, query, key, value, attention_mask,
                 scaling=None, dropout=0.0, **kw):
        if scaling is None:
            scaling = query.size(-1) ** -0.5
        if code_k:
            key = coded_heads(key, KV_RC)
        if code_v:
            value = coded_heads(value, KV_RC)
        s = torch.matmul(query, key.transpose(-1, -2)) * scaling
        if b2_softmax:
            # §12: base-2 windowed softmax on the dyadic score grid.
            # The 1/ln2 base fold is already in the query operand
            # (FOLD=recode) or applied here as the fp control
            # (FOLD=scale); it is never written to the checkpoint.
            if FOLD == "scale":
                s = s * LN2_INV
            if attention_mask is not None:
                valid = attention_mask > (
                    torch.finfo(attention_mask.dtype).min / 2)
                valid = valid.expand_as(s)
            else:
                valid = torch.ones_like(s, dtype=torch.bool)
            p_fx = softmax_b2_windowed(s, valid)
            out = torch.matmul(p_fx.double(), value.double())
            out = (out * (2.0 ** -K_P)).to(value.dtype)
            return out.transpose(1, 2), p_fx
        if attention_mask is not None:
            s = s + attention_mask
        w = torch.nn.functional.softmax(s, dim=-1)
        if pow2_a:
            # nearest pow2 in log2; floor -> 0; NO renormalization.
            #
            # torch.exp2 on CUDA is BROKEN in this environment (torch
            # 2.13+cu126 on H100 nodes): it raises
            # "CUDA driver error: invalid argument" at launch. That is
            # what killed jobs 775922 and 776640 -- not the tensor
            # shape and not the fused where, both of which were ruled
            # out by 776640 failing at the exp2 itself under
            # CUDA_LAUNCH_BLOCKING=1 while arm a4 (torch.round on CUDA,
            # exp2 only on CPU via numpy) completed on the same node.
            #
            # ldexp is the correct op anyway: the exponent is already an
            # integer here, so this is a pure exponent write -- the
            # shift §8.4 mandates -- with no transcendental on the path.
            keep = w > POW2_FLOOR
            lw = torch.log2(torch.where(keep, w, torch.ones_like(w)))
            p2 = torch.ldexp(torch.ones_like(lw),
                             torch.round(lw).to(torch.int32))
            w = torch.where(keep, p2, torch.zeros_like(w))
        return torch.matmul(w, value).transpose(1, 2), w

    ALL_ATTENTION_FUNCTIONS["fcs_incodec"] = fcs_attn
    model.set_attn_implementation("fcs_incodec")
    return model.config.num_hidden_layers


def main():
    t0 = time.time()
    if not CONTAINER:
        raise SystemExit("P8_CONTAINER is required")
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float32,
        attn_implementation="eager").to(DEV)
    model.eval()

    coded, fp, attn = read_container(CONTAINER)   # fsc 2 native; legacy fs3c 1 read-only
    # side tensors (biases/norms; legacy fp32 embeds) then coded weights
    helper = (".perm", ".had4", ".gauge", ".diag_e")
    tr = model.transformer
    for key, val in fp.items():
        if key.endswith(helper):
            continue
        mod = model if key == "lm_head" else tr
        for part in key.split("."):
            mod = mod[int(part)] if part.isdigit() else getattr(mod,
                                                                part)
        p = mod if torch.is_tensor(mod) else mod.weight
        p.data = torch.tensor(val, dtype=torch.float32, device=DEV)
    if "lm_head" in coded or "lm_head" in fp:
        # untied head in the container: break the HF tie before wte lands
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    for name, (rows, rc_name, menu) in coded.items():
        W = decode_tensor_mixed(rows, rc_name, menu)
        if f"{name}.perm" in fp:
            perm = fp[f"{name}.perm"].astype(np.int64)
            Wu = np.empty_like(W)
            Wu[:, perm] = W
            W = Wu
        if name in ("wte", "wpe", "lm_head"):
            # fsc 2: embedding tables / head are coded (rows, D), model
            # orientation — not Conv1D
            tgt = model.lm_head if name == "lm_head" else getattr(tr, name)
            tgt.weight.data = torch.tensor(W, dtype=torch.float32, device=DEV)
            continue
        mod = tr
        for part in name.split("."):
            mod = mod[int(part)] if part.isdigit() else getattr(mod,
                                                                part)
        mod.weight.data = torch.tensor(W.T, dtype=torch.float32,
                                       device=DEV)

    q0 = nll(model, EVAL)
    print(f"baseline (record container) nll/tok = {q0:.4f}  "
          f"[must match artifact]", flush=True)

    # A1: coded embeddings (all arms include this).
    # EMB_SCOPE decomposes the tied-embedding matrix, because wte is
    # BOTH the input embedding and (tied) the output head, and those two
    # roles have wildly different sensitivity:
    #   both      wte + wpe            (the a1 of record)
    #   wte       wte only
    #   wpe       wpe only
    #   input     wte coded for INPUT only; lm_head kept fp at the
    #             original weights (unties, isolating the head's role)
    scope = os.environ.get("P8_EMB_SCOPE", "both")
    with torch.no_grad():
        if scope == "input":
            import torch.nn as nn
            head = nn.Linear(tr.wte.weight.shape[1],
                             tr.wte.weight.shape[0], bias=False).to(DEV)
            head.weight.data = tr.wte.weight.detach().clone()
            model.lm_head = head
        targets = {"both": (tr.wte, tr.wpe), "wte": (tr.wte,),
                   "wpe": (tr.wpe,), "input": (tr.wte,)}[scope]
        for emb in targets:
            emb.weight.data = code_rows(emb.weight.detach(), EMB_RC)
    q1 = nll(model, EVAL)
    print(f"a1 coded-embeds ({EMB_RC}, scope={scope}) nll/tok = "
          f"{q1:.4f}  delta-vs-record = {q1-q0:+.4f}  [measured]",
          flush=True)

    if ARM != "a1":
        code_k = True
        code_v = ARM in ("a2v", "a4")
        pow2_a = (ARM == "a3")
        b2 = (ARM == "a4")
        if b2 and FOLD == "recode":
            nf = fold_query_ln2(tr, os.environ.get("P8_FOLD_RC", EMB_RC))
            qf = nll(model, EVAL)
            print(f"a4 fold-only (1/ln2 into query, re-coded "
                  f"{os.environ.get('P8_FOLD_RC', EMB_RC)}, base-e "
                  f"softmax still) nll/tok = {qf:.4f}  "
                  f"delta-vs-a1 = {qf-q1:+.4f}  [measured, {nf} blocks; "
                  f"isolates the re-code cost of the export fold]",
                  flush=True)
        n = patch_attention(model, code_k, code_v, pow2_a, b2)
        q2 = nll(model, EVAL)
        if b2:
            amode = f", softmax base-2 windowed S={S_SPAN} f_s={F_S}"
        elif pow2_a:
            amode = ", A pow2"
        else:
            amode = ", A fp32"
        print(f"{ARM} attn(K coded {KV_RC}"
              f"{', V coded' if code_v else ', V exact-int'}"
              f"{amode}) "
              f"nll/tok = {q2:.4f}  delta-vs-a1 = {q2-q1:+.4f}  "
              f"delta-vs-record = {q2-q0:+.4f}  "
              f"[measured, {n} blocks patched]", flush=True)

    decl = (f"operand encoder = exact argmin over e menu [-3..1]; "
            f"Q,V exact-int transport (S1) unless coded; "
            f"norms/biases dyadic int16x2^s; datapath = fp32 torch "
            f"simulation over exact coded values")
    if ARM == "a4":
        decl += (
            f"; SOFTMAX = spec v3.2 S12 base-2 windowed sum, NOT the "
            f"S8.5 exclusion: score-grid fraction f_s={F_S}, span "
            f"S={S_SPAN}, table 2^{F_S} entries with f={F_T} fraction "
            f"bits (PROVISIONAL -- Appendix C unissued), numerator and "
            f"denominator exact int64 anchored at the row maximum "
            f"(batch max == final anchor, no intermediate "
            f"renormalization truncation), reciprocal mode = {RECIP} "
            f"with K_P={K_P} fraction bits, AV accumulation float64; "
            f"base fold = 1/ln2 into the query projection at export "
            f"(mode={FOLD}), never written to the checkpoint; position "
            f"treatment = learned-at-embedding-boundary (GPT-2 wpe, "
            f"itself coded by a1); coded K and V per S12. "
            f"PROFILE NOT CLAIMED (S12-S15 draft-normative, G10 "
            f"bit-identity demonstration outstanding)")
    else:
        decl += "; softmax fp32 EXCLUDED (S8.5)"
    print(f"done in {time.time()-t0:.0f}s; declarations: {decl}",
          flush=True)


if __name__ == "__main__":
    main()

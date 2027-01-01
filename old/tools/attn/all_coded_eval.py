#!/usr/bin/env python3
"""ALL-CODED eval of an fsc 2 container on a Llama/MuP-family HF model.

"All coded" means every number that enters a multiply is on the codebook:
  * weights   — every matmul weight, from the container's coded streams
  * tables    — embed_tokens and the (untied) lm_head, coded tensors
  * Q, K, V   — every (position, head) vector placed on the codebook at
                class AC_RC (spec v4.4 §8.1 operand encoding, both score
                operands coded = the conjugated-form score); the query
                carries the 1/ln2 base fold BEFORE coding, so no fp
                multiply sits between the score and the softmax
  * attention weights — the §12-style base-2 windowed softmax evaluated in
                EXACT INTEGERS on the dyadic score grid (numerator /
                denominator int64, ONE declared RNE reciprocal per (token,
                head)); probabilities are K_P-bit fixed point (dyadic);
                the AV product accumulates in float64 over exactly
                representable dyadics (a bit-faithful simulation of the
                integer datapath — every operand exact, no rounding)
Side tensors (norm gains, biases) are the container's exact dyads.

What is NOT on the codebook here, said plainly: the activation GLUE
between coded operations — RMSNorm, RoPE rotation, SiLU/gating, residual
adds, the muP scalars — runs in fp32 torch, i.e. this is the
weights+attention claim class of the spec with fp glue, NOT the exact
model (LM_IMPL=rust FC_EXACT=1 is that; it does not serve a 3B model
yet). The multiplier-free claim is NOT made (torch simulation).

The score scale: MuP's attention_multiplier is 2^-7 (exact shift);
Llama's 1/sqrt(dh) is fp32 — reported per model.

Env: AC_CONTAINER (fsc dir), AC_MODEL (HF id), AC_IDS (fixture npz in
tools/fixtures), AC_RC (operand class, default C2), AC_CTX (512),
AC_REPO. Prints, in one job and on the same 31 windows:
  fp32 reference nll (everything fp)                        [measured]
  artifact, attention fp32 (must equal the producing job)   [measured]
  ALL-CODED nll (this run's number)                         [measured]
"""
import math
import os
import sys
import time

import numpy as np
import torch

REPO = os.environ.get("AC_REPO", os.environ.get("P8_REPO",
                      "/path/to/checkpoints/feldspar-multiplier-free"))
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
sys.path.insert(0, os.path.join(REPO, "tools", "attn"))
os.environ.setdefault("P8_DEV", os.environ.get("AC_DEV", "cuda"))
os.environ.setdefault("P8_REPO", REPO)

from fspec3.container import read_container_ex          # noqa: E402
from fspec3.fastenc import decode_tensor_mixed          # noqa: E402
import attn_incodec as ai                               # noqa: E402  (code_rows, softmax_b2_windowed, table params)

DEV = os.environ.get("AC_DEV", "cuda")
MODEL = os.environ["AC_MODEL"]
CONTAINER = os.environ["AC_CONTAINER"]
RC = os.environ.get("AC_RC", "C2")
CTX = int(os.environ.get("AC_CTX", "512"))
_ids = os.environ.get("AC_IDS", "token_ids_mup.npz")
IDS = np.load(_ids if os.path.isabs(_ids) else os.path.join(REPO, "tools", "fixtures", _ids))
EVAL = IDS["eval"].tolist()
LN2_INV = 1.0 / math.log(2.0)


def nll(model, ids, ctx=CTX):
    tot, n = 0.0, 0
    per = []
    with torch.no_grad():
        for i in range(0, len(ids) - ctx, ctx):
            w = torch.tensor(ids[i:i + ctx], device=DEV)[None]
            out = model(w, labels=w)
            per.append(float(out.loss))
            tot += float(out.loss) * (ctx - 1)
            n += ctx - 1
    per = np.array(per)
    return tot / n, per


def resolve(root, key):
    mod = root
    for part in key.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def install_container(model, path):
    """Coded weights + tables + exact-dyad side tensors into the HF model."""
    c = read_container_ex(path)
    if c.legacy:
        raise SystemExit("legacy fs3c 1 container: this eval takes fsc 2 (no fp32) only")
    print(f"container {path}: fsc 2, {len(c.coded)} coded, {len(c.dyad)} dyad, "
          f"{len(c.i32)} i32, no fp32; attn record: {c.attn.note[:120]}...", flush=True)
    root = model.model
    side = c.side()
    helper = (".perm", ".had4", ".gauge", ".diag_e")
    if "lm_head" in c.coded:
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    for key, val in side.items():
        if key.endswith(helper):
            continue
        t = torch.tensor(val, dtype=torch.float32, device=DEV)
        mod = resolve(root, key)
        if mod is None:                       # centering bias materialized by the producer
            parent, _, leaf = key.rpartition(".")
            setattr(resolve(root, parent) if parent else root, leaf, torch.nn.Parameter(t))
            continue
        p = mod if torch.is_tensor(mod) else mod.weight
        p.data = t
    for name, (rows, rc_name, menu) in c.coded.items():
        W = decode_tensor_mixed(rows, rc_name, menu)
        if f"{name}.perm" in c.i32:
            perm = c.i32[f"{name}.perm"].astype(np.int64)
            Wu = np.empty_like(W)
            Wu[:, perm] = W
            W = Wu
        mod = model.lm_head if name == "lm_head" else resolve(root, name)
        mod.weight.data = torch.tensor(W, dtype=torch.float32, device=DEV)
        del W
    return c


def patch_all_coded(model):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    def coded_heads(x):
        B, H, T, D = x.shape
        flat = x.permute(0, 2, 1, 3).reshape(B * T * H, D)
        dec = ai.code_rows(flat, RC)
        return dec.reshape(B, T, H, D).permute(0, 2, 1, 3)

    def fcs_all_coded(module, query, key, value, attention_mask,
                      scaling=None, dropout=0.0, **kw):
        if scaling is None:
            scaling = query.size(-1) ** -0.5
        # base fold 1/ln2 into the QUERY before it is coded: the coded
        # operand carries it, the score needs no fp multiply for the base
        q = coded_heads(query * LN2_INV)
        k = coded_heads(key)                                  # coded ONCE per KV head, then shared (GQA)
        v = coded_heads(value)
        rep = q.shape[1] // k.shape[1]
        if rep > 1:
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        s = torch.matmul(q, k.transpose(-1, -2)) * scaling   # exact products; scaling = 2^-7 on MuP
        if attention_mask is not None:
            valid = attention_mask > (torch.finfo(attention_mask.dtype).min / 2)
            valid = valid.expand_as(s)
        else:
            T = s.shape[-1]
            valid = torch.ones_like(s, dtype=torch.bool).tril()
        p_fx = ai.softmax_b2_windowed(s, valid)                # int64, K_P fraction bits
        out = torch.matmul(p_fx.double(), v.double())          # exact over dyadics
        out = (out * (2.0 ** -ai.K_P)).to(value.dtype)
        return out.transpose(1, 2), None

    ALL_ATTENTION_FUNCTIONS["fcs_all_coded"] = fcs_all_coded
    model.set_attn_implementation("fcs_all_coded")


def main():
    t0 = time.time()
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32,
                                                 attn_implementation="eager").to(DEV)
    model.eval()
    fp, fp_w = nll(model, EVAL)
    print(f"fp32 reference nll/tok = {fp:.4f}  [measured, {len(fp_w)} windows]", flush=True)

    c = install_container(model, CONTAINER)
    q, q_w = nll(model, EVAL)
    print(f"artifact (weights+tables coded, ATTENTION fp32) nll/tok = {q:.4f}  "
          f"delta-vs-fp = {q-fp:+.4f}  [measured; must equal the producing job at 4dp]", flush=True)

    patch_all_coded(model)
    a, a_w = nll(model, EVAL)
    d = a_w - q_w
    sem = float(d.std(ddof=1) / math.sqrt(len(d))) if len(d) > 1 else float("nan")
    cfg = model.config
    scale_note = (f"attention_multiplier={getattr(cfg, 'attention_multiplier', None)}"
                  if getattr(cfg, "attention_multiplier", None) is not None
                  else "1/sqrt(head_dim) fp32")
    print(f"ALL-CODED (weights, tables, Q/K/V operands {RC}, base-2 integer softmax "
          f"S={ai.S_SPAN} f_s={ai.F_S} f_t={ai.F_T} K_P={ai.K_P}, AV exact over dyadics) "
          f"nll/tok = {a:.4f}  delta-vs-fp = {a-fp:+.4f}  delta-vs-artifact-fp32-attn = {a-q:+.4f} "
          f"(paired s.e.m. {sem:.4f} over {len(d)} windows)  [measured]", flush=True)
    print(f"declaration: weights+attention class; operands Q,K,V coded {RC} per (position, head) "
          f"vector, exact argmin over e menu [-3..1]; score scale {scale_note}; softmax integer "
          f"(base-2 windowed, RNE reciprocal, PROVISIONAL table — profile NOT claimed); side "
          f"tensors exact dyad; GLUE (RMSNorm, RoPE, SiLU, residual, muP scalars) fp32 torch "
          f"— NOT the exact model; multiplier-free NOT claimed (torch simulation over exact values)",
          flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

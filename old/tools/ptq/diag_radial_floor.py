#!/usr/bin/env python3
"""Audit item 16 diagnostic: does the codebook's radial FLOOR (smallest
nonzero codeword = radius 1 in row-scale units; tail digits only refine
UPWARD) bind on real transformer weights?

For every coded tensor of a model, in the row-scale frame the encoder
actually picks (per-row e from the same searched menu as the harness),
report:
  - fraction of 4-chunks with |w|/2^e < 1  (below the smallest nonzero
    code: forced to ZERO or over-shot to a unit — the "gap")
  - fraction with |w|/2^e > top of the octave menu (clipped)
  - column-outlier ratio: 99.9th pct of column RMS / median column RMS
  - per-row dynamic range: max chunk norm / median chunk norm (median row)
and, from a real encoding at C2 and C4, the fraction of chunks that
actually became ZERO. If the gap fraction is large and rate-invariant
(C2 ~= C4), the radial floor is the high-rate quality floor and the fix
is outlier-aware scaling, not more digits.

Env: DR_MODEL, DR_OUT. Cluster job (weights only, no forward).
"""
import json
import os
import sys

import numpy as np
import torch

REPO = os.environ.get("P2_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
from fspec3.fastenc import _codebook, encode_tensor  # noqa: E402

MODEL = os.environ["DR_MODEL"]
OUT = os.environ.get("DR_OUT", ".")
os.makedirs(OUT, exist_ok=True)

from transformers import AutoModelForCausalLM  # noqa: E402
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
def coded_mats(model):
    """(name, module) for every coded weight matmul; conv1d flag."""
    if hasattr(model, "transformer"):
        tr = model.transformer; out = []
        for i, blk in enumerate(tr.h):
            out += [(f"h.{i}.attn.c_attn", blk.attn.c_attn), (f"h.{i}.attn.c_proj", blk.attn.c_proj),
                    (f"h.{i}.mlp.c_fc", blk.mlp.c_fc), (f"h.{i}.mlp.c_proj", blk.mlp.c_proj)]
        return out, True
    tr = model.model; out = []
    for i, blk in enumerate(tr.layers):
        out += [(f"layers.{i}.self_attn.{k}", getattr(blk.self_attn, k)) for k in ("q_proj", "k_proj", "v_proj", "o_proj")]
        out += [(f"layers.{i}.mlp.{k}", getattr(blk.mlp, k)) for k in ("gate_proj", "up_proj", "down_proj")]
    return out, False
mats, conv1d = coded_mats(model)

TOP = {}
for rc in ("C0", "C2", "C4"):
    vals, _, _, _ = _codebook(rc, 0)
    r = np.sqrt((vals[1:] ** 2).sum(1))
    TOP[rc] = float(r.max())

rows_out = []
agg = {"gap_e0": [], "gap_best": [], "clip_best": [], "outlier": [], "dyn": [], "zero_c2": [], "zero_c4": []}
for name, mod in mats:
    W = mod.weight.detach().double().numpy()
    if conv1d:
        W = W.T
    R, C = W.shape
    n = C // 4
    ch = W.reshape(R, n, 4)
    cn = np.sqrt((ch * ch).sum(2))                        # (R, n) chunk norms
    rms = np.sqrt((W * W).mean(1)).clip(1e-30)
    e0 = np.round(np.log2(rms))
    # the encoder's actual per-row e: search e0+[-3,1] minimizing the
    # UNWEIGHTED argmin cost at C2 (proxy for the harness's weighted one)
    vals, _, n2, _ = _codebook("C2", 0)
    best_e = e0.copy(); best_cost = np.full(R, np.inf)
    for de in range(-3, 2):
        sc = 2.0 ** (e0 + de)
        Z = (ch / sc[:, None, None]).reshape(-1, 4)
        cost = (n2[None, :] - 2.0 * (Z @ vals.T)).min(1).reshape(R, n)
        c = (cost * (sc ** 2)[:, None]).sum(1)
        better = c < best_cost
        best_cost = np.where(better, c, best_cost); best_e = np.where(better, e0 + de, best_e)
    ratio_e0 = cn / (2.0 ** e0)[:, None]
    ratio_be = cn / (2.0 ** best_e)[:, None]
    gap_e0 = float((ratio_e0 < 1.0).mean())
    gap_be = float((ratio_be < 1.0).mean())
    clip_be = float((ratio_be > TOP["C2"]).mean())
    col_rms = np.sqrt((W * W).mean(0))
    outlier = float(np.percentile(col_rms, 99.9) / np.median(col_rms))
    dyn = float(np.median(cn.max(1) / np.median(cn, axis=1).clip(1e-30)))
    # actual ZERO fraction from a real encode at C2 and C4 (unweighted, e searched)
    zf = {}
    for rc in ("C2", "C4"):
        rows = encode_tensor(W, rc, dtype=np.float32)
        z = sum(1 for r in rows for (o, cw) in r.syms if cw is None)
        zf[rc] = z / (R * n)
    rows_out.append({"tensor": name, "shape": [R, C], "gap_e0": gap_e0, "gap_at_searched_e": gap_be,
                     "clip_at_searched_e": clip_be, "col_outlier_p999_over_median": outlier,
                     "row_dynamic_range_median": dyn, "zero_frac_C2": zf["C2"], "zero_frac_C4": zf["C4"]})
    for k, v in (("gap_e0", gap_e0), ("gap_best", gap_be), ("clip_best", clip_be), ("outlier", outlier),
                 ("dyn", dyn), ("zero_c2", zf["C2"]), ("zero_c4", zf["C4"])):
        agg[k].append(v)
    print(f"{name:34s} gap@e0 {gap_e0:5.1%}  gap@e* {gap_be:5.1%}  clip {clip_be:5.1%}  "
          f"col-outlier {outlier:6.1f}x  rowdyn {dyn:5.1f}x  ZERO C2 {zf['C2']:5.1%} C4 {zf['C4']:5.1%}", flush=True)

summ = {k: {"mean": float(np.mean(v)), "max": float(np.max(v))} for k, v in agg.items()}
print("\nSUMMARY", MODEL)
for k, v in summ.items():
    print(f"  {k:10s} mean {v['mean']:.4f}  max {v['max']:.4f}")
json.dump({"model": MODEL, "tensors": rows_out, "summary": summ},
          open(os.path.join(OUT, f"radial_floor_{MODEL.replace('/', '-')}.json"), "w"), indent=1)

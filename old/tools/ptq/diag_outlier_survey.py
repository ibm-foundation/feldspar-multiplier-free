#!/usr/bin/env python3
"""Outlier survey (weights + activations) for the codec's scale hierarchy.

GPU-resident successor of diag_radial_floor.py (audit item 16), which was
CPU-numpy and cannot survive the idle-GPU reaper on 3B-8B models (C4 has
49153 codewords; an 8B down_proj is 13M 4-chunks). Same questions, same
row-scale frame the reference encoder picks, plus the outlier statistics
the audit did not collect. Everything is reported per coded tensor and
aggregated per tensor family.

Weight side (per tensor, per-row exponent e* searched exactly as
fspec3.fastenc.encode_tensor does — unweighted argmin cost, e0 + [-4, 1],
independently at C0 / C2 / C4):
  gap@e0, gap@e*   fraction of 4-chunks with |w|/2^e < 1 (below the smallest
                   nonzero codeword: forced to ZERO or over-shot to a unit)
  clip@e*(class)   fraction of chunks whose norm exceeds the top of that
                   class's radial menu (C0 11.3, C2 40.8, C4 94.0 units)
  ZERO(class)      fraction of chunks the real argmin sends to ZERO
  col-outlier      p99.9(col RMS)/median(col RMS) and max/median  (input-
                   channel outliers — what per-row scale CANNOT absorb;
                   only the per-chunk octave and the chunk permutation can)
  row-outlier      max(row RMS)/median(row RMS)  (absorbed by per-row e)
  rowdyn           median over rows of max chunk norm / median chunk norm
                   (what the 2-bit per-chunk octave, 8x range, must absorb)
  in-row spike     median and p99 over rows of max|w|/row RMS
  kurtosis         excess kurtosis of the tensor; max|w|/RMS; ppm > 6 RMS

Activation side (optional, DR_IDS = token fixture with a 'calib' array;
16 x 512-token sequences through the bf16 model, hooks on every coded
matmul input): per input channel RMS and max|x|; reported as
  act-outlier      p99.9(ch RMS)/median, max/median
  n_out10          number of channels with RMS > 10x median (SmoothQuant's
                   "outlier channel" count)
  act-max/rms      max|x| over all tokens+channels / overall RMS (massive
                   activation indicator)
  aw-col-outlier   p99.9/median of sqrt(E[x^2]) * col RMS  (the column
                   importance the activation-weighted encoder actually
                   sees — this is the number that says whether the codec's
                   objective is dominated by a few channels)

Env: DR_MODEL (HF id or local path), DR_OUT, DR_IDS (optional), DR_SEQS
(default 16), DR_BLOCK (chunks per GPU cost block, default 32768).
Cluster job: one GPU; weights-only stats never leave the GPU.
JSON is rewritten after every tensor so a partial run is usable; a
per-tensor line is printed and flushed as it completes.
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

REPO = os.environ.get("P2_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
from fspec3.fastenc import _codebook  # noqa: E402

MODEL = os.environ["DR_MODEL"]
OUT = os.environ.get("DR_OUT", ".")
IDS = os.environ.get("DR_IDS", "")
SEQS = int(os.environ.get("DR_SEQS", "16"))
BLOCK = int(os.environ.get("DR_BLOCK", "32768"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True)
tag = MODEL.rstrip("/").replace("/", "-")
out_path = os.path.join(OUT, f"outlier_survey_{tag}.json")

from transformers import AutoModelForCausalLM  # noqa: E402
t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.bfloat16,
                                             low_cpu_mem_usage=True)
model.eval()
print(f"loaded {MODEL} in {time.time()-t0:.0f}s  dev={DEV}", flush=True)


def coded_mats(model):
    """(name, module, family) for every coded weight matmul; conv1d flag."""
    if hasattr(model, "transformer"):
        tr = model.transformer; out = []
        for i, blk in enumerate(tr.h):
            out += [(f"h.{i}.attn.c_attn", blk.attn.c_attn, "attn.c_attn"),
                    (f"h.{i}.attn.c_proj", blk.attn.c_proj, "attn.c_proj"),
                    (f"h.{i}.mlp.c_fc", blk.mlp.c_fc, "mlp.c_fc"),
                    (f"h.{i}.mlp.c_proj", blk.mlp.c_proj, "mlp.c_proj")]
        return out, True
    tr = model.model; out = []
    for i, blk in enumerate(tr.layers):
        out += [(f"layers.{i}.self_attn.{k}", getattr(blk.self_attn, k), f"self_attn.{k}")
                for k in ("q_proj", "k_proj", "v_proj", "o_proj")]
        out += [(f"layers.{i}.mlp.{k}", getattr(blk.mlp, k), f"mlp.{k}")
                for k in ("gate_proj", "up_proj", "down_proj")]
    return out, False


mats, conv1d = coded_mats(model)
print(f"{len(mats)} coded tensors", flush=True)

# ---- optional activation pass -------------------------------------------
act = {}   # name -> (sumsq (C,), maxabs (C,), count)
if IDS:
    ids = np.load(IDS)["calib"]
    model.to(DEV)

    def hook(name):
        def fn(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).float()
            if name not in act:
                act[name] = [torch.zeros(x.shape[1], device=DEV, dtype=torch.float64),
                             torch.zeros(x.shape[1], device=DEV), 0]
            s = act[name]
            s[0] += (x.double() ** 2).sum(0)
            s[1] = torch.maximum(s[1], x.abs().amax(0))
            s[2] += x.shape[0]
        return fn
    hs = [mod.register_forward_hook(hook(name)) for name, mod, _ in mats]
    n = 0
    with torch.no_grad():
        for i in range(0, len(ids) - 512, 512):
            model(torch.tensor(ids[i:i + 512], device=DEV)[None])
            n += 1
            if n >= SEQS:
                break
    for h in hs:
        h.remove()
    print(f"activation pass: {n} x 512 tokens in {time.time()-t0:.0f}s", flush=True)

# ---- codebooks on GPU ---------------------------------------------------
CB = {}
for rc in ("C0", "C2", "C4"):
    vals, _, n2, _ = _codebook(rc, 0)
    v = torch.tensor(vals, dtype=torch.float32, device=DEV)
    CB[rc] = (v, torch.tensor(n2, dtype=torch.float32, device=DEV),
              float(np.sqrt((vals[1:] ** 2).sum(1)).max()))


def row_search(ch, e0, rc, des=range(-4, 2)):
    """Per-row e search identical to encode_tensor (unweighted, non-glue):
    returns best_e (R,), zero fraction (chunks), and per-row min cost."""
    R, n, _ = ch.shape
    vals, n2, _top = CB[rc]
    best_cost = torch.full((R,), float("inf"), device=DEV)
    best_e = e0.clone()
    best_zero = torch.zeros(R, device=DEV)
    ones = torch.ones(R, device=DEV)
    for de in des:
        e = e0 + de
        s = torch.ldexp(ones, e.int())                    # 2^e (exp2 is broken on BV CUDA)
        Z = (ch / s[:, None, None]).reshape(-1, 4)
        mn = torch.empty(Z.shape[0], device=DEV)
        zero = torch.empty(Z.shape[0], device=DEV, dtype=torch.bool)
        for a in range(0, Z.shape[0], BLOCK):
            zb = Z[a:a + BLOCK]
            cost = n2[None, :] - 2.0 * (zb @ vals.T)      # (B, K), omits |z|^2
            m, idx = cost.min(1)
            mn[a:a + BLOCK] = m
            zero[a:a + BLOCK] = idx == 0
        row_cost = (mn.view(R, n) * (s * s)[:, None]).sum(1)   # weight units, const omitted
        better = row_cost < best_cost
        best_cost = torch.where(better, row_cost, best_cost)
        best_e = torch.where(better, e, best_e)
        best_zero = torch.where(better, zero.view(R, n).float().mean(1), best_zero)
    return best_e, float(best_zero.mean()), best_cost


def q(x, p):
    return float(torch.quantile(x, p)) if x.numel() < 16_000_000 else float(np.percentile(x.cpu().numpy(), 100 * p))


rows_out = []
keys = ["gap_e0", "gap_eC2", "clip_C0", "clip_C2", "clip_C4", "zero_C0", "zero_C2", "zero_C4",
        "col_outlier_p999", "col_outlier_max", "row_outlier_max", "rowdyn_med", "rowdyn_p99",
        "spike_med", "spike_p99", "kurtosis", "maxabs_over_rms", "ppm_gt6rms",
        "act_outlier_p999", "act_outlier_max", "act_n_out10", "act_max_over_rms", "aw_col_outlier_p999"]
fam = {}
for name, mod, family in mats:
    tt = time.time()
    with torch.no_grad():
        W = mod.weight.detach().to(DEV, torch.float32)
        if conv1d:
            W = W.T.contiguous()
        R, C = W.shape
        n = C // 4
        ch = W.view(R, n, 4)
        cn = ch.norm(dim=2)                                    # (R, n)
        rrms = W.pow(2).mean(1).sqrt().clamp_min(1e-30)
        e0 = torch.round(torch.log2(rrms))
        s0 = torch.ldexp(torch.ones_like(e0), e0.int())
        gap_e0 = float((cn / s0[:, None] < 1.0).float().mean())
        rec = {"tensor": name, "family": family, "shape": [R, C]}
        for rc in ("C0", "C2", "C4"):
            be, zf, _ = row_search(ch, e0, rc)
            sb = torch.ldexp(torch.ones_like(be), be.int())
            ratio = cn / sb[:, None]
            rec[f"clip_{rc}"] = float((ratio > CB[rc][2]).float().mean())
            rec[f"zero_{rc}"] = zf
            if rc == "C2":
                rec["gap_eC2"] = float((ratio < 1.0).float().mean())
                rec["e_star_minus_e0_mean"] = float((be - e0).mean())
        rec["gap_e0"] = gap_e0
        col_rms = W.pow(2).mean(0).sqrt()
        med_c = col_rms.median()
        rec["col_outlier_p999"] = float(q(col_rms, 0.999) / med_c)
        rec["col_outlier_max"] = float(col_rms.max() / med_c)
        rec["row_outlier_max"] = float(rrms.max() / rrms.median())
        dyn = cn.amax(1) / cn.median(1).values.clamp_min(1e-30)
        rec["rowdyn_med"] = float(dyn.median()); rec["rowdyn_p99"] = q(dyn, 0.99)
        spike = W.abs().amax(1) / rrms
        rec["spike_med"] = float(spike.median()); rec["spike_p99"] = q(spike, 0.99)
        rms = W.pow(2).mean().sqrt()
        z = W / rms
        rec["kurtosis"] = float((z ** 4).mean() - 3.0)
        rec["maxabs_over_rms"] = float(z.abs().max())
        rec["ppm_gt6rms"] = float((z.abs() > 6).float().mean() * 1e6)
        if name in act:
            ssq, mx, cnt = act[name]
            arms = (ssq / cnt).sqrt().float()
            med_a = arms.median()
            rec["act_outlier_p999"] = float(q(arms, 0.999) / med_a)
            rec["act_outlier_max"] = float(arms.max() / med_a)
            rec["act_n_out10"] = int((arms > 10 * med_a).sum())
            rec["act_max_over_rms"] = float(mx.max() / (ssq.sum() / (cnt * C)).sqrt())
            aw = arms * col_rms
            rec["aw_col_outlier_p999"] = float(q(aw, 0.999) / aw.median())
        del W, ch, cn, z
    rows_out.append(rec)
    fam.setdefault(family, []).append(rec)
    a = (f"  act p99.9 {rec['act_outlier_p999']:6.1f}x max {rec['act_outlier_max']:7.1f}x n>10x {rec['act_n_out10']:4d} "
         f"max/rms {rec['act_max_over_rms']:6.1f} aw-col {rec['aw_col_outlier_p999']:6.1f}x" if name in act else "")
    print(f"{name:32s} gap@e0 {gap_e0:5.1%} gap@e*C2 {rec['gap_eC2']:5.1%} clip C0/C2/C4 "
          f"{rec['clip_C0']:5.1%}/{rec['clip_C2']:5.1%}/{rec['clip_C4']:5.1%} ZERO C0/C2/C4 "
          f"{rec['zero_C0']:5.1%}/{rec['zero_C2']:5.1%}/{rec['zero_C4']:5.1%} col-out p99.9 "
          f"{rec['col_outlier_p999']:5.1f}x max {rec['col_outlier_max']:6.1f}x rowdyn {rec['rowdyn_med']:5.1f}x "
          f"spike {rec['spike_med']:4.1f}/{rec['spike_p99']:5.1f} kurt {rec['kurtosis']:6.1f}{a}  [{time.time()-tt:.1f}s]",
          flush=True)
    summ = {k: {"mean": float(np.mean([r[k] for r in rows_out if k in r])),
                "max": float(np.max([r[k] for r in rows_out if k in r]))}
            for k in keys if any(k in r for r in rows_out)}
    fsum = {f: {k: float(np.mean([r[k] for r in rs if k in r])) for k in keys if any(k in r for r in rs)}
            for f, rs in fam.items()}
    json.dump({"model": MODEL, "n_tensors_done": len(rows_out), "n_tensors": len(mats),
               "act_seqs": SEQS if IDS else 0, "tensors": rows_out, "summary": summ,
               "by_family_mean": fsum}, open(out_path, "w"), indent=1)

print(f"\nSUMMARY {MODEL}  ({len(rows_out)}/{len(mats)} tensors, {time.time()-t0:.0f}s)")
for k, v in summ.items():
    print(f"  {k:22s} mean {v['mean']:10.4f}  max {v['max']:10.4f}")
print("\nBY FAMILY (mean)")
hdr = ["clip_C0", "zero_C2", "col_outlier_p999", "col_outlier_max", "rowdyn_med", "kurtosis",
       "act_outlier_p999", "act_n_out10", "act_max_over_rms", "aw_col_outlier_p999"]
print(f"  {'family':22s}" + "".join(f"{h:>20s}" for h in hdr))
for f, d in fsum.items():
    print(f"  {f:22s}" + "".join(f"{d.get(h, float('nan')):20.3f}" for h in hdr))
print("DONE", flush=True)

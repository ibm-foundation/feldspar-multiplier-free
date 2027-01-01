#!/usr/bin/env python3
"""Step-0 of outlier-survey-001: statistics of the ATTENTION OPERANDS
(q, k pre/post RoPE, v; per head) and the RMSNorm-gain vs residual-stream
split of the attention-input outliers found by diag_outlier_survey.py.

Why: the survey hooked matmul INPUTS. The attention-in-codec path (spec
§8.3: per-position, per-head exponent; 4-chunk codewords with a 2-bit
octave) codes q/k/v themselves, so what matters there is the shape of
each head vector per token, not the residual stream. And whether the
33-39x input-channel spread is the RMSNorm gain (a per-channel constant,
foldable/rebalanceable) or the stream itself decides the remedy.

Per layer, per operand in {q_pre, q_post, k_pre, k_post, v}, per head:
  dim_spread     within-head per-dim RMS over tokens: max/median  (mean and
                 max over heads) — a dim 30x its neighbours forces the
                 4-chunk octave and crushes the other 3 dims
  chunkdyn       per token: max 4-chunk norm / median 4-chunk norm inside
                 the head vector (median and p99 over tokens x heads) —
                 what the 2-bit per-chunk octave (8x) must absorb
  top1_frac      per token: energy fraction in the largest dim (median,
                 p99) — angular concentration (open item G7)
  tok_norm_dyn   per head: max over tokens of |vector| / median (max over
                 heads) — sink tokens; what the per-position exponent
                 absorbs
Per layer, norm split at input_layernorm (-> q/k/v) and
post_attention_layernorm (-> gate/up): gain |g| p99.9/median & max/median;
activation channel RMS with gain (as surveyed) and divided by |g|
(the stream itself), same ratios; and, for the top-16 hot channels,
median of |g|/median|g| (how much of the hot channel is gain).

Env: DR_MODEL, DR_OUT, DR_IDS (fixture with 'calib'), DR_SEQS (16).
One GPU, ~minutes. MuP/llama family (model.model.layers[i]).
"""
import json
import os
import sys
import time

import numpy as np
import torch

MODEL = os.environ["DR_MODEL"]
OUT = os.environ.get("DR_OUT", ".")
IDS = os.environ["DR_IDS"]
SEQS = int(os.environ.get("DR_SEQS", "16"))
DEV = "cuda"
os.makedirs(OUT, exist_ok=True)
tag = MODEL.rstrip("/").replace("/", "-")

from transformers import AutoModelForCausalLM  # noqa: E402
import transformers.models.mup.modeling_mup as mg  # noqa: E402

t0 = time.time()
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, low_cpu_mem_usage=True).to(DEV).eval()
layers = model.model.layers
L = len(layers)
cfg = model.config
H, HKV = cfg.num_attention_heads, cfg.num_key_value_heads
D = cfg.hidden_size // H
print(f"loaded {MODEL} L={L} H={H} HKV={HKV} D={D} in {time.time()-t0:.0f}s", flush=True)

# ---- accumulators -------------------------------------------------------
ops = ("q_pre", "q_post", "k_pre", "k_post", "v")
sumsq = {op: [None] * L for op in ops}          # (heads, D) float64
per_tok = {op: [[] for _ in range(L)] for op in ops}   # list of (chunkdyn, top1, norm) tensors (T*heads, 3)
act_in = {"attn": [None] * L, "mlp": [None] * L}       # channel sumsq at norm outputs
count = {"tok": 0}


def record(op, li, x):
    """x: (B, heads, T, D) float32."""
    x = x.float()
    B, h, T, d = x.shape
    ss = (x.double() ** 2).sum((0, 2))                     # (h, D)
    sumsq[op][li] = ss if sumsq[op][li] is None else sumsq[op][li] + ss
    v = x.permute(0, 2, 1, 3).reshape(-1, h, d)            # (B*T, h, D)
    cn = v.reshape(v.shape[0], h, d // 4, 4).norm(dim=3)   # (BT, h, D/4)
    chunkdyn = cn.amax(2) / cn.median(2).values.clamp_min(1e-30)
    top1 = (v ** 2).amax(2) / (v ** 2).sum(2).clamp_min(1e-30)
    nrm = v.norm(dim=2)
    per_tok[op][li].append(torch.stack([chunkdyn, top1, nrm], 2).cpu())   # (BT, h, 3)


state = {"layer": 0}
orig_rope = mg.apply_rotary_pos_emb


def patched_rope(q, k, cos, sin, *a, **kw):
    qe, ke = orig_rope(q, k, cos, sin, *a, **kw)
    li = state["layer"]
    record("q_pre", li, q); record("k_pre", li, k)
    record("q_post", li, qe); record("k_post", li, ke)
    state["layer"] = (li + 1) % L
    return qe, ke


mg.apply_rotary_pos_emb = patched_rope


def v_hook(li):
    def fn(mod, inp, out):
        B, T, _ = out.shape
        record("v", li, out.detach().view(B, T, HKV, D).permute(0, 2, 1, 3))
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
        s = (x ** 2).sum(0)
        act_in["attn"][li] = s if act_in["attn"][li] is None else act_in["attn"][li] + s
    return fn


def mlp_hook(li):
    def fn(mod, inp, out):
        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).double()
        s = (x ** 2).sum(0)
        act_in["mlp"][li] = s if act_in["mlp"][li] is None else act_in["mlp"][li] + s
    return fn


hs = []
for i, blk in enumerate(layers):
    hs.append(blk.self_attn.v_proj.register_forward_hook(v_hook(i)))
    hs.append(blk.mlp.up_proj.register_forward_hook(mlp_hook(i)))

ids = np.load(IDS)["calib"]
n = 0
with torch.no_grad():
    for i in range(0, len(ids) - 512, 512):
        model(torch.tensor(ids[i:i + 512], device=DEV)[None])
        n += 1
        count["tok"] += 512
        if n >= SEQS:
            break
for h in hs:
    h.remove()
assert sumsq["q_post"][0] is not None, "RoPE patch did not fire — check transformers' modeling_mup"
print(f"activation pass: {n} x 512 tokens, {time.time()-t0:.0f}s", flush=True)


def q(x, p):
    return float(torch.quantile(x.float().flatten(), p))


rows = []
for li in range(L):
    rec = {"layer": li}
    for op in ops:
        ss = sumsq[op][li]
        rms = (ss / count["tok"]).sqrt()                          # (h, D)
        spread = rms.amax(1) / rms.median(1).values
        pt = torch.cat(per_tok[op][li], 0)                        # (N, h, 3)
        tn = pt[:, :, 2]
        tok_dyn = tn.amax(0) / tn.median(0).values
        rec[op] = {"dim_spread_mean": float(spread.mean()), "dim_spread_max": float(spread.max()),
                   "chunkdyn_med": q(pt[:, :, 0], 0.5), "chunkdyn_p99": q(pt[:, :, 0], 0.99),
                   "top1_med": q(pt[:, :, 1], 0.5), "top1_p99": q(pt[:, :, 1], 0.99),
                   "tok_norm_dyn_max": float(tok_dyn.max()), "tok_norm_dyn_med": float(tok_dyn.median())}
    for site, norm in (("attn", layers[li].input_layernorm), ("mlp", layers[li].post_attention_layernorm)):
        g = norm.weight.detach().float().abs()
        a = (act_in[site][li] / count["tok"]).sqrt().float()
        s = a / g.clamp_min(1e-12)
        top = torch.topk(a, 16).indices
        rec[f"norm_{site}"] = {
            "gain_p999_over_med": float(q(g, 0.999) / g.median()), "gain_max_over_med": float(g.max() / g.median()),
            "act_p999_over_med": float(q(a, 0.999) / a.median()), "act_max_over_med": float(a.max() / a.median()),
            "stream_p999_over_med": float(q(s, 0.999) / s.median()), "stream_max_over_med": float(s.max() / s.median()),
            "hot16_gain_over_med": float((g[top] / g.median()).median()),
            "hot16_stream_over_med": float((s[top] / s.median()).median())}
    rows.append(rec)
    kp, qp, vv, na = rec["k_post"], rec["q_post"], rec["v"], rec["norm_attn"]
    print(f"L{li:2d} k_post dimspread {kp['dim_spread_mean']:5.1f}/{kp['dim_spread_max']:5.1f} chunkdyn {kp['chunkdyn_med']:4.1f}/{kp['chunkdyn_p99']:5.1f} "
          f"top1 {kp['top1_med']:.2f}/{kp['top1_p99']:.2f} tokdyn {kp['tok_norm_dyn_max']:5.1f} | q_post dimspread {qp['dim_spread_mean']:5.1f} "
          f"chunkdyn {qp['chunkdyn_med']:4.1f} top1 {qp['top1_med']:.2f} | v dimspread {vv['dim_spread_mean']:5.1f} chunkdyn {vv['chunkdyn_med']:4.1f} "
          f"tokdyn {vv['tok_norm_dyn_max']:5.1f} | norm_attn gain {na['gain_p999_over_med']:5.1f}x act {na['act_p999_over_med']:5.1f}x "
          f"stream {na['stream_p999_over_med']:5.1f}x hot16 gain {na['hot16_gain_over_med']:4.1f}x stream {na['hot16_stream_over_med']:5.1f}x", flush=True)

summ = {}
for op in ops:
    summ[op] = {k: {"med": float(np.median([r[op][k] for r in rows])), "max": float(np.max([r[op][k] for r in rows]))}
                for k in rows[0][op]}
for site in ("norm_attn", "norm_mlp"):
    summ[site] = {k: {"med": float(np.median([r[site][k] for r in rows])), "max": float(np.max([r[site][k] for r in rows]))}
                  for k in rows[0][site]}
json.dump({"model": MODEL, "L": L, "H": H, "HKV": HKV, "D": D, "tokens": count["tok"], "layers": rows, "summary": summ},
          open(os.path.join(OUT, f"attn_operands_{tag}.json"), "w"), indent=1)
print(f"\nSUMMARY {MODEL} (median over layers / max over layers)")
for op, d in summ.items():
    print(f"  {op:10s} " + "  ".join(f"{k} {v['med']:.2f}/{v['max']:.2f}" for k, v in d.items()))
print("DONE", flush=True)

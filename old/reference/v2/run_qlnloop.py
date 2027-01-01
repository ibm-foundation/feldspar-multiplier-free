#!/usr/bin/env python3
"""run_qlnloop.py — train with QLN in the loop (power-of-two sigma, detached
rounding), then export to the full format (snapped embeddings, folded RVQ2-rows
linears, boundary-mean accounting) and heal. Question: does in-loop training
close the +0.10 sigma-wobble gap that post-hoc healing could not?"""
import sys, json, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/path/to/feldspar")
sys.path.insert(0, "/path/to/feldspar/gb2")
import feldspar_quant as qq
from gpt_common import GPT, get_batch

torch.manual_seed(20260719)
torch.set_num_threads(1)
BATCH = 16
ck = torch.load("tiny_gpt.pt", map_location="cpu", weights_only=False)
CFG = ck["cfg"]

class QLNTrain(nn.Module):
    """Standard LN with sigma snapped to the nearest power of two (detached)."""
    def __init__(s, d):
        super().__init__()
        s.weight = nn.Parameter(torch.ones(d))
        s.bias = nn.Parameter(torch.zeros(d))
    def forward(s, x):
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        k = torch.round(torch.log2(torch.sqrt(var + 1e-5))).detach()
        return s.weight * ((x - mu) * torch.exp2(-k)) + s.bias

@torch.no_grad()
def val_loss(m, iters=12):
    m.eval(); torch.manual_seed(1234)
    tot = 0.0
    for _ in range(iters):
        x, y = get_batch("val", BATCH, CFG["T"])
        _, l = m(x, y)
        tot += l.item()
    m.train()
    return tot / iters

# ---- phase 1: fine-tune with QLN in the loop --------------------------------
m = GPT(CFG); m.load_state_dict(ck["model"])
for b in m.blocks:
    for attr in ("ln1", "ln2"):
        old = getattr(b, attr)
        q = QLNTrain(CFG["d"])
        q.weight.data, q.bias.data = old.weight.data.clone(), old.bias.data.clone()
        setattr(b, attr, q)
v0 = val_loss(m)
print(f"QLN swap, no training: {v0:.4f}  (fp32/std-LN base 2.1057)", flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.01)
m.train()
t0 = time.time()
for st in range(1, 1201):
    x, y = get_batch("train", BATCH, CFG["T"])
    _, ce = m(x, y)
    opt.zero_grad(set_to_none=True); ce.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    if st % 300 == 0:
        print(f"loop step {st}: val {val_loss(m, 8):.4f} ({(time.time()-t0)/st:.2f}s/st)", flush=True)
v_loop = val_loss(m)
print(f"QLN-in-loop trained: {v_loop:.4f}", flush=True)
torch.save({"model": m.state_dict(), "cfg": CFG}, "tiny_gpt_qln.pt")

# ---- phase 2: export to full format and heal --------------------------------
def snap_table(W):
    return qq.quantize_weight_rows(W.numpy().astype(np.float64), kbits=3, gbits=0, stages=2)

qt, qp = snap_table(m.tok.weight.data), snap_table(m.pos.weight.data)
TOK, POS = torch.from_numpy(qt["What"]).float(), torch.from_numpy(qp["What"]).float()

# stream widths with the retrained, re-snapped tables (boundary-mean accounting:
# the lattice path carries raw tok+pos)
@torch.no_grad()
def stream_stats():
    torch.manual_seed(4321)
    x, _ = get_batch("val", BATCH, CFG["T"])
    X = TOK[x] + POS[torch.arange(CFG["T"])][None]
    v = X.reshape(-1, 4).numpy().astype(np.float64)
    g = 2.0 ** np.floor(np.log2(np.abs(v[v != 0]).min()))
    for _ in range(30):
        r = v / g
        if np.abs(r - np.round(r)).max() < 1e-6:
            break
        g /= 2
    Q = np.round(v / g).astype(np.int64)
    t, vc, rho = qq.factorize_chunks(Q)
    nz = np.any(rho != 0, axis=1)
    w = qq.rho_width(rho[nz])
    return float(w.mean()), float(np.median(w))

sw, sp = stream_stats()
print(f"qkv-0 lattice-path widths (boundary-mean form): brho {sw:.2f} p50 {sp:.0f}", flush=True)

class QLNExact(nn.Module):
    """Deployed form: exact mean (boundary rank-one equivalent) + pow2 shift.
    gamma/beta folded into the consumer; module carries no affine."""
    def forward(s, x):
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        k = torch.round(torch.log2(torch.sqrt(var + 1e-5)))
        return (x - mu) * torch.exp2(-k)

class FrozenLinear(nn.Module):
    def __init__(s, W, bias=None, train_bias=False):
        super().__init__()
        s.register_buffer("W", W)
        if bias is not None and train_bias:
            s.b = nn.Parameter(bias.clone())
        elif bias is not None:
            s.register_buffer("b", bias.clone())
        else:
            s.b = None
    def forward(s, x):
        y = F.linear(x, s.W)
        return y if s.b is None else y + s.b

def quantize_lin(W):
    return torch.from_numpy(qq.quantize_weight_rows(
        W.numpy().astype(np.float64), kbits=2, gbits=4, stages=2)["What"])

def build_frozen(train_bias):
    e = GPT(CFG); e.load_state_dict(m.state_dict(), strict=False)
    # restore trained QLN affines for folding
    for li, b in enumerate(e.blocks):
        src = m.blocks[li]
        for nm, lnattr in (("qkv", "ln1"), ("up", "ln2")):
            gam = getattr(src, lnattr).weight.data
            bet = getattr(src, lnattr).bias.data
            W = getattr(src, nm).weight.data
            Wf = W * gam[None, :]
            bias = W @ bet
            setattr(b, nm, FrozenLinear(quantize_lin(Wf), bias, train_bias))
        for nm in ("proj", "down"):
            setattr(b, nm, FrozenLinear(quantize_lin(getattr(src, nm).weight.data)))
        b.ln1, b.ln2 = QLNExact(), QLNExact()
    e.tok.weight.data, e.pos.weight.data = TOK.clone(), POS.clone()
    e.tok.weight.requires_grad_(False); e.pos.weight.requires_grad_(False)
    e.lnf.load_state_dict(m.lnf.state_dict())
    e.head.load_state_dict(m.head.state_dict())
    return e

e = build_frozen(train_bias=False)
v_pre = val_loss(e)
print(f"full format, pre-heal: {v_pre:.4f}", flush=True)
e = build_frozen(train_bias=True)
opt = torch.optim.AdamW([p for p in e.parameters() if p.requires_grad], lr=3e-4)
e.train()
for st in range(1, 401):
    x, y = get_batch("train", BATCH, CFG["T"])
    _, ce = e(x, y)
    opt.zero_grad(set_to_none=True); ce.backward()
    torch.nn.utils.clip_grad_norm_([p for p in e.parameters() if p.requires_grad], 1.0)
    opt.step()
v_post = val_loss(e)
print(f"full format, healed: {v_post:.4f}  (B8 comparison: 2.2589; std-LN frozen healed: 2.1236)", flush=True)

json.dump({"qln_swap": v0, "qln_loop": v_loop, "stream": [sw, sp],
           "frozen_pre": v_pre, "frozen_post": v_post},
          open("qlnloop_results.json", "w"), indent=1)
torch.save(e.state_dict(), "tiny_gpt_qln_format.pt")
print("DONE", flush=True)

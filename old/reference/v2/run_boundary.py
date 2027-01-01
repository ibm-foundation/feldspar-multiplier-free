#!/usr/bin/env python3
"""run_boundary.py — push the lattice property through attention and the MLP
nonlinearity. QAttn: softmax weights snapped to powers of two with shift-only
sum normalization (STE) — mixing becomes shift-and-add over lattice values.
GELU -> ReLU (exact on the integer sublattice, homogeneous under the QLN
shift). Train all three in the loop, export to the full format, then probe
every linear input for (a) surviving exact dyadic grid, (b) residual widths."""
import sys, json, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/path/to/feldspar")
sys.path.insert(0, "/path/to/feldspar/gb2")
import feldspar_quant as qq
from gpt_common import GPT, Block, get_batch

torch.manual_seed(20260719)
torch.set_num_threads(1)
BATCH = 16
ck = torch.load("tiny_gpt.pt", map_location="cpu", weights_only=False)
CFG = ck["cfg"]

def dyadic_attn(att):
    ah = torch.exp2(torch.round(torch.log2(att.clamp(min=2.0 ** -12))))
    ah = torch.where(att < 2.0 ** -9, torch.zeros_like(ah), ah)
    ssum = ah.sum(-1, keepdim=True).clamp(min=2.0 ** -12)
    ah = ah * torch.exp2(-torch.round(torch.log2(ssum)))
    return att + (ah - att).detach()                 # STE

class QBlock(Block):
    def forward(s, x):
        B, T, d = x.shape
        h = s.ln1(x)
        q, k, v = s.qkv(h).split(d, dim=2)
        q = q.view(B, T, s.nh, -1).transpose(1, 2)
        k = k.view(B, T, s.nh, -1).transpose(1, 2)
        v = v.view(B, T, s.nh, -1).transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(q.size(-1))
        att = att.masked_fill(s.mask[:, :, :T, :T] == 0, float("-inf")).softmax(-1)
        att = dyadic_attn(att)
        x = x + s.drop(s.proj((att @ v).transpose(1, 2).reshape(B, T, d)))
        x = x + s.drop(s.down(F.relu(s.up(s.ln2(x)))))
        return x

class QLNTrain(nn.Module):
    def __init__(s, d):
        super().__init__()
        s.weight = nn.Parameter(torch.ones(d))
        s.bias = nn.Parameter(torch.zeros(d))
    def forward(s, x):
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        kk = torch.round(torch.log2(torch.sqrt(var + 1e-5))).detach()
        return s.weight * ((x - mu) * torch.exp2(-kk)) + s.bias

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

# ---- phase 1: in-loop training ----------------------------------------------
m = GPT(CFG); m.load_state_dict(ck["model"])
for b in m.blocks:
    b.__class__ = QBlock
    for attr in ("ln1", "ln2"):
        old = getattr(b, attr)
        qn = QLNTrain(CFG["d"])
        qn.weight.data, qn.bias.data = old.weight.data.clone(), old.bias.data.clone()
        setattr(b, attr, qn)
v0 = val_loss(m)
print(f"QLN+QAttn+ReLU swap, untrained: {v0:.4f}  (fp32 base 2.1057)", flush=True)
opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.01)
m.train()
t0 = time.time()
for st in range(1, 1501):
    x, y = get_batch("train", BATCH, CFG["T"])
    _, ce = m(x, y)
    opt.zero_grad(set_to_none=True); ce.backward()
    torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
    opt.step()
    if st % 300 == 0:
        print(f"loop {st}: val {val_loss(m, 8):.4f} ({(time.time()-t0)/st:.2f}s/st)", flush=True)
v_loop = val_loss(m)
print(f"in-loop trained: {v_loop:.4f}", flush=True)
torch.save({"model": m.state_dict(), "cfg": CFG}, "tiny_gpt_boundary.pt")

# ---- phase 2: format export -------------------------------------------------
def snap_table(W):
    return qq.quantize_weight_rows(W.numpy().astype(np.float64), kbits=3, gbits=0, stages=2)

qt, qp = snap_table(m.tok.weight.data), snap_table(m.pos.weight.data)
TOK, POS = torch.from_numpy(qt["What"]).float(), torch.from_numpy(qp["What"]).float()

class QLNExact(nn.Module):
    def forward(s, x):
        mu = x.mean(-1, keepdim=True)
        var = x.var(-1, unbiased=False, keepdim=True)
        kk = torch.round(torch.log2(torch.sqrt(var + 1e-5)))
        return (x - mu) * torch.exp2(-kk)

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
    e = GPT(CFG)
    for li, b in enumerate(e.blocks):
        b.__class__ = QBlock
        src = m.blocks[li]
        for nm, lnattr in (("qkv", "ln1"), ("up", "ln2")):
            gam = getattr(src, lnattr).weight.data
            bet = getattr(src, lnattr).bias.data
            W = getattr(src, nm).weight.data
            setattr(b, nm, FrozenLinear(quantize_lin(W * gam[None, :]), W @ bet, train_bias))
        for nm in ("proj", "down"):
            setattr(b, nm, FrozenLinear(quantize_lin(getattr(src, nm).weight.data)))
        b.ln1, b.ln2 = QLNExact(), QLNExact()
    e.tok.weight.data, e.pos.weight.data = TOK.clone(), POS.clone()
    e.tok.weight.requires_grad_(False); e.pos.weight.requires_grad_(False)
    e.lnf.load_state_dict(m.lnf.state_dict())
    e.head.load_state_dict(m.head.state_dict())
    return e

e = build_frozen(False)
print(f"full format, pre-heal: {val_loss(e):.4f}", flush=True)
e = build_frozen(True)
opt = torch.optim.AdamW([p for p in e.parameters() if p.requires_grad], lr=3e-4)
e.train()
for st in range(1, 401):
    x, y = get_batch("train", BATCH, CFG["T"])
    _, ce = e(x, y)
    opt.zero_grad(set_to_none=True); ce.backward()
    torch.nn.utils.clip_grad_norm_([p for p in e.parameters() if p.requires_grad], 1.0)
    opt.step()
v_post = val_loss(e)
print(f"full format, healed: {v_post:.4f}  (B9 ref 2.1188; fp32 2.1057)", flush=True)

# ---- phase 3: per-layer lattice survival + widths ---------------------------
@torch.no_grad()
def probe(mm):
    torch.manual_seed(4321)
    grabbed = {}
    hooks = []
    for li, b in enumerate(mm.blocks):
        for nm in ("qkv", "proj", "up", "down"):
            n = f"L{li}.{nm}"
            hooks.append(getattr(b, nm).register_forward_hook(
                lambda mo, i, o, n=n: grabbed.update({n: i[0].detach()})))
    x, _ = get_batch("val", BATCH, CFG["T"])
    mm.eval(); mm(x); mm.train()
    for h in hooks: h.remove()
    out = {}
    for n, xx in sorted(grabbed.items()):
        v = xx.reshape(-1, 4).numpy().astype(np.float64)
        nzv = np.abs(v[v != 0])
        exact = False
        if len(nzv):
            g = 2.0 ** np.floor(np.log2(nzv.min()))
            for _ in range(40):
                r = v / g
                if np.abs(r - np.round(r)).max() < 1e-3:
                    exact = True
                    break
                g /= 2.0
                if nzv.max() / g > 2 ** 40:
                    break
        if not exact:
            g = np.quantile(np.abs(v), 0.999) / 127.0
        Q = np.round(v / g).astype(np.int64)
        t, vc, rho = qq.factorize_chunks(Q)
        nz = np.any(rho != 0, axis=1)
        w = qq.rho_width(rho[nz])
        out[n] = dict(lattice=exact, brho=float(w.mean()), p50=float(np.median(w)))
        print(f"  {n}: {'LATTICE' if exact else 'grid   '} brho {w.mean():.2f} p50 {np.median(w):.0f}", flush=True)
    return out

print("per-linear-input probe (format model):", flush=True)
widths = probe(e)
json.dump({"untrained_swap": v0, "in_loop": v_loop,
           "frozen_post": v_post, "widths": widths},
          open("boundary_results.json", "w"), indent=1, default=float)
torch.save(e.state_dict(), "tiny_gpt_boundary_format.pt")
print("DONE", flush=True)

#!/usr/bin/env python3
"""run_qln.py — lattice-preserving LayerNorm (QLN): rounded-mean subtract +
power-of-two sigma shift, with gamma folded into the consumer's columns
(exact: linear consumer) and beta folded into a per-row output bias
(accumulator initialization). Measures residual widths at the linear inputs —
the open gate's measurement point — and the quality cost of the sigma wobble."""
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

def fresh():
    m = GPT(CFG); m.load_state_dict(ck["model"]); return m

# ---- snapped embedding tables (lattice-valid, from B7 config) ---------------
def snap_table(W):
    return qq.quantize_weight_rows(W.numpy().astype(np.float64), kbits=3, gbits=0, stages=2)

m0 = fresh()
qt, qp = snap_table(m0.tok.weight.data), snap_table(m0.pos.weight.data)
TOK, POS = torch.from_numpy(qt["What"]).float(), torch.from_numpy(qp["What"]).float()

def native_grid(*tabs):
    vals = np.concatenate([np.abs(t.numpy().reshape(-1)) for t in tabs])
    vals = vals[vals > 0]
    g = 2.0 ** np.floor(np.log2(vals.min()))
    for _ in range(30):                              # descend to the true quantum
        r = vals / g
        if np.abs(r - np.round(r)).max() < 1e-6:
            return g
        g /= 2.0
    raise AssertionError("no dyadic quantum found")

G0 = native_grid(TOK, POS)

class QLN(nn.Module):
    """(x - round_g(mu)) >> ceil-round(log2 sigma). gamma/beta are folded into
    the consumer, so this module carries no affine. grid=None -> exact mean
    (off-lattice streams, deeper blocks)."""
    def __init__(s, grid=None, tap=None):
        super().__init__()
        s.grid, s.tap = grid, tap
    def forward(s, x):
        mu = x.mean(-1, keepdim=True)
        if s.grid is not None:
            mu = torch.round(mu / s.grid) * s.grid
        xc = x - mu
        if s.tap is not None and s.grid is not None:
            s.tap.append(xc.detach())
        var = x.var(-1, unbiased=False, keepdim=True)
        k = torch.round(torch.log2(torch.sqrt(var + 1e-5)))
        return xc * torch.exp2(-k)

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

def build(cfg_qln, train_bias=False):
    m = fresh()
    m.tok.weight.data, m.pos.weight.data = TOK.clone(), POS.clone()
    m.tok.weight.requires_grad_(False); m.pos.weight.requires_grad_(False)
    taps = {}
    for li, b in enumerate(m.blocks):
        for nm in ("qkv", "proj", "up", "down"):
            W = getattr(b, nm).weight.data
            if cfg_qln and nm in ("qkv", "up"):
                ln = b.ln1 if nm == "qkv" else b.ln2
                gam, bet = ln.weight.data, ln.bias.data
                Wf = W * gam[None, :]                # exact gamma fold
                bias = W @ bet                       # exact beta fold
                setattr(b, nm, FrozenLinear(quantize_lin(Wf), bias, train_bias))
            else:
                setattr(b, nm, FrozenLinear(quantize_lin(W)))
        if cfg_qln:
            tap = [] if li == 0 else None
            if li == 0:
                taps["qkv0"] = tap
            b.ln1 = QLN(grid=G0 if li == 0 else None, tap=tap)
            b.ln2 = QLN(grid=None)
    return m, taps

# ---- residual widths at linear inputs ---------------------------------------
@torch.no_grad()
def probe_widths(m, taps):
    torch.manual_seed(4321)
    grabbed = {}
    hooks = []
    for li, b in enumerate(m.blocks):
        for nm in ("qkv", "up"):
            n = f"L{li}.{nm}"
            hooks.append(getattr(b, nm).register_forward_hook(
                lambda mo, i, o, n=n: grabbed.update({n: i[0].detach()})))
    x, _ = get_batch("val", BATCH, CFG["T"])
    m.eval(); m(x); m.train()
    for h in hooks: h.remove()
    out = {}
    for n, xx in grabbed.items():
        if n == "L0.qkv" and taps.get("qkv0"):
            # exact native-grid integers, pre-shift (width is shift-invariant)
            Q = torch.round(taps["qkv0"][0] / G0).to(torch.int64).reshape(-1, 4).numpy()
            err = (taps["qkv0"][0] / G0 - torch.round(taps["qkv0"][0] / G0)).abs().max().item()
            assert err < 1e-4, f"native grid broken: {err}"
        else:
            v = xx.reshape(-1, 4).numpy().astype(np.float64)
            st = np.quantile(np.abs(v), 0.999) / 127.0
            Q = np.round(v / st).astype(np.int64)
        t, vc, rho = qq.factorize_chunks(Q)
        nz = np.any(rho != 0, axis=1)
        w = qq.rho_width(rho[nz])
        out[n] = (float(w.mean()), float(np.median(w)),
                  float(1 - qq.is_skeleton(rho[nz]).mean()))
    return out

R = {}
# (b) snapped embeddings + standard LN + quantized linears
mb, _ = build(cfg_qln=False)
R["stdLN_val"] = val_loss(mb)
R["stdLN_widths"] = probe_widths(mb, {})
print(f"std LN:  val {R['stdLN_val']:.4f}", flush=True)
for n, (wm, wp, oc) in sorted(R["stdLN_widths"].items()):
    print(f"  {n}: brho {wm:.2f} p50 {wp:.0f} occ {oc:.3f}", flush=True)

# (c) snapped embeddings + QLN + folded quantized linears
mc, taps = build(cfg_qln=True)
R["qln_val_preheal"] = val_loss(mc)
R["qln_widths"] = probe_widths(mc, taps)
print(f"QLN pre-heal: val {R['qln_val_preheal']:.4f}", flush=True)
for n, (wm, wp, oc) in sorted(R["qln_widths"].items()):
    print(f"  {n}: brho {wm:.2f} p50 {wp:.0f} occ {oc:.3f}", flush=True)

# heal: biases + lnf + head
mc, taps = build(cfg_qln=True, train_bias=True)
opt = torch.optim.AdamW([p for p in mc.parameters() if p.requires_grad], lr=3e-4)
mc.train()
for st in range(1, 601):
    x, y = get_batch("train", BATCH, CFG["T"])
    _, ce = mc(x, y)
    opt.zero_grad(set_to_none=True); ce.backward()
    torch.nn.utils.clip_grad_norm_([p for p in mc.parameters() if p.requires_grad], 1.0)
    opt.step()
    if st % 300 == 0:
        print(f"heal {st}: val {val_loss(mc, 8):.4f}", flush=True)
R["qln_val_healed"] = val_loss(mc)
ntr = sum(p.numel() for p in mc.parameters() if p.requires_grad)
print(f"QLN healed: val {R['qln_val_healed']:.4f} ({ntr/1e3:.1f}k trainable)", flush=True)
json.dump(R, open("qln_results.json", "w"), indent=1, default=float)
print("DONE", flush=True)

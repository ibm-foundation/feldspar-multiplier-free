#!/usr/bin/env python3
"""qat_tiny.py — GB2 QAT side (definitive): fine-tune with
(a) TRUE STE feldspar RVQ2 weights: quantized every forward in torch at FROZEN
    per-stage scales (no lazy-refresh shock — see notebook: coarse-VQ STE
    refresh instability), trainable Wlat underneath;
(b) masked, scale-free codebook-commitment regularizer on linear inputs
    (relative distortion of chunks above rounding noise) — the differentiable
    surrogate for "penalize rho != 1".
Probes two lambdas for 250 steps, continues the better one for 600, saves
tiny_gpt_qat.pt with final quantized weights baked in."""
import sys, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/path/to/feldspar")
sys.path.insert(0, "/path/to/feldspar/gb2")
import feldspar_quant as qq
from gpt_common import GPT, get_batch

torch.manual_seed(20260716)
torch.set_num_threads(1)

ck = torch.load("tiny_gpt.pt", map_location="cpu", weights_only=False)
CFG = ck["cfg"]
BATCH = 16
CB_T = torch.tensor(qq.CB, dtype=torch.float32)
CBN_T = torch.tensor(qq.CB_N, dtype=torch.float32)

def _nearest(ch):
    """ch: [N,4] scaled chunks -> (recon [N,4], relerr not computed)."""
    dots = ch @ CB_T.T
    cst = (dots / CBN_T).clamp(min=2.0 ** -9)
    lc = torch.log2(cst)
    wn = (ch * ch).sum(1)
    best_e = torch.full((ch.shape[0],), float("inf"))
    best_r = torch.zeros_like(ch)
    for kk in (torch.floor(lc), torch.ceil(lc)):
        k = kk.clamp(-8, 7)
        c = torch.exp2(k)
        err = wn[:, None] - 2 * c * dots + c * c * CBN_T[None, :]
        u = err.argmin(1)
        e = err[torch.arange(len(ch)), u]
        rec = torch.exp2(k[torch.arange(len(ch)), u])[:, None] * CB_T[u]
        upd = e < best_e
        best_r = torch.where(upd[:, None], rec, best_r)
        best_e = torch.minimum(best_e, e)
    return best_r

def cb_target(xc):
    with torch.no_grad():
        t = _nearest(xc)
        t[(xc * xc).sum(1) < 2.0 ** -16] = 0.0
    return t

def tq_stage(W, sc):
    with torch.no_grad():
        rec = _nearest((W / sc).reshape(-1, 4))
    return (rec * sc).reshape(W.shape)

class QATLinear(nn.Module):
    REG = []
    def __init__(s, name, W0, step):
        super().__init__()
        s.name, s.step = name, step
        q = qq.quantize_weight(W0.numpy().astype(np.float64), stages=2)
        s.s1, s.s2 = float(q["scales"][0]), float(q["scales"][1])
        s.Wlat = nn.Parameter(W0.clone())
    def quantized(s):
        q1 = tq_stage(s.Wlat, s.s1)
        return q1 + tq_stage(s.Wlat - q1, s.s2)
    def forward(s, x):
        xc = (x / s.step).reshape(-1, 4)
        if s.training:                                   # stochastic 1/8 subsample
            off = int(torch.randint(0, 8, (1,)))
            xs = xc[off::8]
            wn = (xs * xs).sum(1)
            m = wn > 4.0                                 # above rounding noise only
            if int(m.sum()) > 0:
                xs = xs[m]
                tgt = cb_target(xs)
                QATLinear.REG.append((((xs - tgt) ** 2).sum(1) / (xs * xs).sum(1)).mean())
        Wq = s.quantized()
        return F.linear(x, s.Wlat + (Wq - s.Wlat).detach())   # true STE

def build_model():
    m = GPT(CFG); m.load_state_dict(ck["model"]); m.train()
    return m

# activation grid steps (int8-matched) calibrated on the base model
base = build_model(); base.eval()
capt, hooks = {}, []
for li, b in enumerate(base.blocks):
    for nm in ("qkv", "proj", "up", "down"):
        n = f"L{li}.{nm}"
        hooks.append(getattr(b, nm).register_forward_hook(
            lambda mo, i, o, n=n: capt.setdefault(n, []).append(i[0].detach().abs().reshape(-1))))
with torch.no_grad():
    torch.manual_seed(99)
    for _ in range(4):
        x, y = get_batch("train", BATCH, CFG["T"]); base(x, y)
for h in hooks: h.remove()
STEPS_A = {n: float(torch.quantile(torch.cat(capt[n])[:200000], 0.999)) / 127.0 for n in capt}

def qatify(m):
    lins = []
    for li, b in enumerate(m.blocks):
        for nm in ("qkv", "proj", "up", "down"):
            n = f"L{li}.{nm}"
            ql = QATLinear(n, getattr(b, nm).weight.data, STEPS_A[n])
            setattr(b, nm, ql); lins.append(ql)
    return lins

@torch.no_grad()
def val_ce(m, iters=8):
    m.eval(); torch.manual_seed(1234)
    tot = 0.0
    for _ in range(iters):
        x, y = get_batch("val", BATCH, CFG["T"])
        QATLinear.REG.clear()
        _, l = m(x, y); tot += l.item()
    m.train(); QATLinear.REG.clear()
    return tot / iters

@torch.no_grad()
def occ_probe(m):
    m.eval(); torch.manual_seed(4321)
    x, y = get_batch("val", BATCH, CFG["T"])
    grabbed, hs = {}, []
    for li, nm in ((0, "qkv"), (2, "up")):
        mod = getattr(m.blocks[li], nm)
        hs.append(mod.register_forward_hook(
            lambda mo, i, o, k=f"L{li}.{nm}", st=mod.step: grabbed.update({k: (i[0].detach(), st)})))
    QATLinear.REG.clear(); m(x, y); QATLinear.REG.clear()
    for h in hs: h.remove()
    occs, ws = [], []
    for k, (xx, st) in grabbed.items():
        Q = torch.round(xx / st).to(torch.int64).reshape(-1, 4).numpy()
        t, vc, rho = qq.factorize_chunks(Q)
        nz = np.any(rho != 0, axis=1)
        occs.append(1 - qq.is_skeleton(rho[nz]).mean())
        ws.append(qq.rho_width(rho[nz]).mean())
    m.train()
    return float(np.mean(occs)), float(np.mean(ws))

def run(lam, steps, model=None, lins=None, tag=""):
    if model is None:
        model = build_model(); lins = qatify(model)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    t0 = time.time()
    for st in range(1, steps + 1):
        x, y = get_batch("train", BATCH, CFG["T"])
        QATLinear.REG.clear()
        _, ce = model(x, y)
        reg = torch.stack(QATLinear.REG).mean()
        loss = ce + lam * reg
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if st % 100 == 0 or st == steps:
            occ, w = occ_probe(model)
            print(f"[{tag}lam={lam}] step {st:4d} ce {ce.item():.4f} reg {reg.item():.4f} "
                  f"valce {val_ce(model):.4f} occ {occ:.4f} brho {w:.2f} ({(time.time()-t0)/st:.2f}s/st)", flush=True)
    return model, lins

m0 = build_model(); l0 = qatify(m0)
occ0, w0 = occ_probe(m0)
ce0 = val_ce(m0)
print(f"pre-QAT probe: occ {occ0:.4f} brho {w0:.2f}  val(ce,Wq) {ce0:.4f}", flush=True)

probes = {}
for lam in (0.3, 1.0):
    m, l = run(lam, 250, tag="probe ")
    probes[lam] = (occ_probe(m), val_ce(m), m, l)
    print(f"probe lam={lam}: occ {probes[lam][0][0]:.4f} brho {probes[lam][0][1]:.2f} valce {probes[lam][1]:.4f}", flush=True)

cands = [(lam, p) for lam, p in probes.items() if p[1] - ce0 < 0.08]
if not cands:
    cands = [min(probes.items(), key=lambda kv: kv[0])]
lam_star, pick = min(cands, key=lambda kv: kv[1][0][1])
print(f"chosen lambda = {lam_star}", flush=True)
model, lins = run(lam_star, 600, model=pick[2], lins=pick[3], tag="final ")

occf, wf = occ_probe(model)
print(f"post-QAT probe: occ {occf:.4f} brho {wf:.2f}  valce {val_ce(model, 30):.4f}", flush=True)

m_out = build_model()
for li, b in enumerate(m_out.blocks):
    for nm in ("qkv", "proj", "up", "down"):
        src = getattr(model.blocks[li], nm)
        getattr(b, nm).weight.data = src.quantized().clone()
torch.save({"model": m_out.state_dict(), "cfg": CFG, "lam": lam_star,
            "steps_a": STEPS_A}, "tiny_gpt_qat.pt")
print("saved tiny_gpt_qat.pt", flush=True)

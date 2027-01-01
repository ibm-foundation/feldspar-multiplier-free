#!/usr/bin/env python3
"""run_embed.py — snap tok+pos embeddings to the codebook (dyadic row scales
only: lattice-valid), freeze them with the RVQ2-rows quantized linears, and
heal the remaining parameters (LayerNorms + head) toward the frozen targets."""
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
    m = GPT(CFG); m.load_state_dict(ck["model"])
    return m

# ---- quantize embeddings: dyadic-only row scales (gbits=0), RVQ2, kb=3 ------
def snap_table(W):
    return qq.quantize_weight_rows(W.numpy().astype(np.float64),
                                   kbits=3, gbits=0, stages=2)

m = fresh()
qt = snap_table(m.tok.weight.data)
qp = snap_table(m.pos.weight.data)
emb_bpw = qt["bpw"]
print(f"embedding tables snapped: {emb_bpw:.2f} bpw (dyadic-only, lattice-valid, RVQ2)", flush=True)

# ---- occupancy of the block-0 residual stream (tok+pos), before vs after ----
@torch.no_grad()
def stream_stats(tokW, posW):
    torch.manual_seed(4321)
    x, _ = get_batch("val", BATCH, CFG["T"])
    X = tokW[x] + posW[torch.arange(CFG["T"])][None]
    # snapped tables are exact dyadic lattice points at a known grid: use the
    # finest dyadic scale present so integer rounding is exact for them
    v = X.reshape(-1, 4).numpy().astype(np.float64)
    st = np.abs(v).max() / 30000.0
    g = np.exp2(np.round(np.log2(st)))                  # dyadic grid
    Q = np.round(v / g).astype(np.int64)
    t, vc, rho = qq.factorize_chunks(Q)
    nz = np.any(rho != 0, axis=1)
    occ = 1 - qq.is_skeleton(rho[nz]).mean()
    w = qq.rho_width(rho[nz])
    return float(occ), float(w.mean()), float(np.median(w))

o0, w0, p0 = stream_stats(m.tok.weight.data, m.pos.weight.data)
o1, w1, p1 = stream_stats(torch.from_numpy(qt["What"]).float(), torch.from_numpy(qp["What"]).float())
print(f"block-0 stream: fp32 occ {o0:.4f} brho {w0:.2f} p50 {p0:.0f}  ->  snapped occ {o1:.4f} brho {w1:.2f} p50 {p1:.0f}", flush=True)

# ---- ablation: embeddings snapped alone (everything else fp32) --------------
m = fresh()
m.tok.weight.data = torch.from_numpy(qt["What"]).float()
m.pos.weight.data = torch.from_numpy(qp["What"]).float()
v_embonly = val_loss(m)
print(f"embeddings snapped alone: {v_embonly:.4f}  (fp32 base 2.1057)", flush=True)

# ---- full frozen config: snapped embeddings + RVQ2-rows linears -------------
class FrozenLinear(nn.Module):
    def __init__(s, W):
        super().__init__()
        s.register_buffer("W", W)
    def forward(s, x):
        return F.linear(x, s.W)

def build_frozen():
    m = fresh()
    for li, b in enumerate(m.blocks):
        for nm in ("qkv", "proj", "up", "down"):
            q = qq.quantize_weight_rows(getattr(b, nm).weight.data.numpy().astype(np.float64),
                                        kbits=2, gbits=4, stages=2)
            setattr(b, nm, FrozenLinear(torch.from_numpy(q["What"])))
    m.tok.weight.data = torch.from_numpy(qt["What"]).float()
    m.pos.weight.data = torch.from_numpy(qp["What"]).float()
    m.tok.weight.requires_grad_(False)
    m.pos.weight.requires_grad_(False)
    return m

m = build_frozen()
v_before = val_loss(m)
ntrain = sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f"all frozen, pre-heal: {v_before:.4f}  (trainable {ntrain/1e3:.1f}k params)", flush=True)

# ---- heal ------------------------------------------------------------------
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],
                        lr=3e-4, weight_decay=0.0)
m.train()
t0 = time.time()
for st in range(1, 801):
    x, y = get_batch("train", BATCH, CFG["T"])
    _, ce = m(x, y)
    opt.zero_grad(set_to_none=True)
    ce.backward()
    torch.nn.utils.clip_grad_norm_([p for p in m.parameters() if p.requires_grad], 1.0)
    opt.step()
    if st % 200 == 0:
        print(f"heal step {st}: train ce {ce.item():.4f}  val {val_loss(m, 8):.4f} ({(time.time()-t0)/st:.2f}s/st)", flush=True)
v_after = val_loss(m)
print(f"all frozen, post-heal: {v_after:.4f}", flush=True)

json.dump({"emb_bpw": emb_bpw, "emb_only": v_embonly,
           "frozen_pre": v_before, "frozen_post": v_after,
           "stream": {"fp32": [o0, w0, p0], "snapped": [o1, w1, p1]},
           "trainable_params": ntrain},
          open("embed_results.json", "w"), indent=1)
torch.save(m.state_dict(), "tiny_gpt_lattice.pt")
print("DONE", flush=True)

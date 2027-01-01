#!/usr/bin/env python3
"""run_gb2b.py — GB2 before/after: activation frontier on the base (PTQ) and
QAT checkpoints, with the shell-ladder companding encoder (proper multiplicative
residual ladder) replacing the MSB-truncation emulation, plus residual stats."""
import sys, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/path/to/feldspar")
sys.path.insert(0, "/path/to/feldspar/gb2")
import feldspar_quant as qq
from gpt_common import GPT, get_batch

torch.manual_seed(7)
torch.set_num_threads(1)
BATCH = 16

ck0 = torch.load("tiny_gpt.pt", map_location="cpu", weights_only=False)
ckq = torch.load("tiny_gpt_qat.pt", map_location="cpu", weights_only=False)
CFG = ck0["cfg"]

@torch.no_grad()
def val_loss(m, iters):
    torch.manual_seed(1234)
    tot = 0.0
    for _ in range(iters):
        x, y = get_batch("val", BATCH, CFG["T"])
        _, l = m(x, y)
        tot += l.item()
    return tot / iters

SHELLS = {name: qq.build_shell_codebook(norms) for name, norms in qq.SHELL_LADDERS.items()}
BITS = {"int8": 32.0, "int4": 16.0, "binf": None,
        "b4": 5.585 + 3 + 16, "b2": 5.585 + 3 + 8,
        "L1": np.log2(48) + 4, "L3": np.log2(240) + 4,
        "L5": np.log2(528) + 4, "L9": np.log2(1152) + 4}

class QLinear(nn.Module):
    def __init__(s, What, mode, step, stats=None):
        super().__init__()
        s.mode, s.step, s.stats = mode, step, stats
        s.register_buffer("W", torch.from_numpy(What) if isinstance(What, np.ndarray) else What)
    def forward(s, x):
        st = s.step
        if s.mode == "fp":
            xq = x
        elif s.mode.startswith("int"):
            bits = int(s.mode[3:]); q = 2 ** (bits - 1) - 1
            xq = (x / st).round().clamp(-q, q) * st
        elif s.mode.startswith("L"):
            sh = x.shape
            Q = torch.round(x / st).to(torch.int64).reshape(-1, 4).numpy().astype(np.float64)
            nrm = np.linalg.norm(Q, axis=1)
            s0 = np.median(nrm[nrm > 0]) + 1e-9
            rec = np.empty_like(Q)
            SLAB = 32768                               # bound [slab, |CB|] temporaries
            for i in range(0, len(Q), SLAB):
                sl = slice(i, i + SLAB)
                _, _, r, _ = qq._quant_chunks(Q[sl], s0, cb=SHELLS[s.mode])
                rec[sl] = r
            xq = torch.from_numpy((rec.reshape(-1) * st).astype(np.float32)).reshape(sh)
        else:
            sh = x.shape
            Q = torch.round(x / st).to(torch.int64).reshape(-1, 4).numpy()
            t, vc, rho = qq.factorize_chunks(Q)
            if s.stats is not None:
                nz = np.any(rho != 0, axis=1)
                s.stats["w"].append(qq.rho_width(rho[nz]))
                s.stats["skel"] += int(qq.is_skeleton(rho[nz]).sum())
                s.stats["n"] += int(nz.sum())
            b = None if s.mode == "binf" else int(s.mode[1:])
            xh = qq.reconstruct_chunks(t, vc, rho, trunc_b=b)
            xq = torch.from_numpy((xh.reshape(-1) * st).astype(np.float32)).reshape(sh)
        return F.linear(xq, s.W)

def calibrate(model):
    capt, hooks = {}, []
    for li, b in enumerate(model.blocks):
        for nm in ("qkv", "proj", "up", "down"):
            n = f"L{li}.{nm}"
            hooks.append(getattr(b, nm).register_forward_hook(
                lambda mo, i, o, n=n: capt.setdefault(n, []).append(i[0].detach().abs().reshape(-1))))
    with torch.no_grad():
        torch.manual_seed(99)
        for _ in range(4):
            x, y = get_batch("train", BATCH, CFG["T"]); model(x, y)
    for h in hooks: h.remove()
    return {n: float(torch.quantile(torch.cat(capt[n])[:200000], 0.999)) / 127.0 for n in capt}

def frontier(tag, sd, Wmap, steps):
    print(f"--- {tag} ---", flush=True)
    out = {}
    for mode in ("int8", "binf", "L9", "L5", "L3", "L1"):
        m = GPT(CFG); m.load_state_dict(sd); m.eval()
        stats = dict(w=[], skel=0, n=0) if mode == "binf" else None
        for li, b in enumerate(m.blocks):
            for nm in ("qkv", "proj", "up", "down"):
                n = f"L{li}.{nm}"
                setattr(b, nm, QLinear(Wmap[n], mode, steps[n], stats))
        out[mode] = val_loss(m, 4 if mode.startswith("L") else 12)
        extra = ""
        if stats:
            wall = np.concatenate(stats["w"])
            occ = 1 - stats["skel"] / max(stats["n"], 1)
            out["_stats"] = dict(occupancy=float(occ), mean_brho=float(wall.mean()),
                                 p50=float(np.median(wall)),
                                 traffic=float(5.585 + 3 + 4 * wall.mean()))
            extra = (f"  [occ={occ:.4f} brho={wall.mean():.2f} p50={np.median(wall):.0f} "
                     f"traffic={out['_stats']['traffic']:.1f}b/ch]")
        bl = BITS[mode]
        print(f"{tag} {mode:5s} ({'exact' if bl is None else f'{bl:4.1f}b/ch'}): {out[mode]:.4f}{extra}", flush=True)
    return out

R = {}

# BEFORE: base checkpoint, freshly quantized RVQ2 weights
m0 = GPT(CFG); m0.load_state_dict(ck0["model"]); m0.eval()
steps0 = calibrate(m0)
W0 = {}
for li, b in enumerate(m0.blocks):
    for nm in ("qkv", "proj", "up", "down"):
        n = f"L{li}.{nm}"
        W0[n] = qq.quantize_weight(getattr(b, nm).weight.data.numpy().astype(np.float64), stages=2)["What"]
R["before"] = frontier("PRE-QAT ", ck0["model"], W0, steps0)

# AFTER: QAT checkpoint (RVQ2 weights baked in), its own calibration scales
mq = GPT(CFG); mq.load_state_dict(ckq["model"]); mq.eval()
stepsq = {k: v for k, v in ckq["steps_a"].items()}     # same grid as QAT saw
Wq = {}
for li, b in enumerate(mq.blocks):
    for nm in ("qkv", "proj", "up", "down"):
        Wq[f"L{li}.{nm}"] = getattr(mq.blocks[li], nm).weight.data.clone()
R["after"] = frontier("POST-QAT", ckq["model"], Wq, stepsq)

json.dump(R, open("gb2b_results.json", "w"), indent=1, default=float)
print("wrote gb2b_results.json", flush=True)

#!/usr/bin/env python3
"""finish_post.py — POST-QAT shell-ladder points (L9/L5/L3/L1) only."""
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
ckq = torch.load("tiny_gpt_qat.pt", map_location="cpu", weights_only=False)
CFG = ckq["cfg"]
SHELLS = {n: qq.build_shell_codebook(v) for n, v in qq.SHELL_LADDERS.items()}
BITS = {"L1": np.log2(48) + 4, "L3": np.log2(240) + 4,
        "L5": np.log2(528) + 4, "L9": np.log2(1152) + 4}

class QL(nn.Module):
    def __init__(s, W, mode, step):
        super().__init__()
        s.mode, s.step = mode, step
        s.register_buffer("W", W)
    def forward(s, x):
        sh = x.shape
        Q = torch.round(x / s.step).to(torch.int64).reshape(-1, 4).numpy().astype(np.float64)
        nrm = np.linalg.norm(Q, axis=1)
        s0 = np.median(nrm[nrm > 0]) + 1e-9
        _, _, rec, _ = qq._quant_chunks(Q, s0, cb=SHELLS[s.mode])
        xq = torch.from_numpy((rec.reshape(-1) * s.step).astype(np.float32)).reshape(sh)
        return F.linear(xq, s.W)

@torch.no_grad()
def val_loss(m, iters=4):
    torch.manual_seed(1234)
    tot = 0.0
    for _ in range(iters):
        x, y = get_batch("val", BATCH, CFG["T"])
        _, l = m(x, y)
        tot += l.item()
    return tot / iters

out = {}
for mode in ("L9", "L5", "L3", "L1"):
    m = GPT(CFG); m.load_state_dict(ckq["model"]); m.eval()
    for li, b in enumerate(m.blocks):
        for nm in ("qkv", "proj", "up", "down"):
            W = getattr(b, nm).weight.data.clone()
            setattr(b, nm, QL(W, mode, ckq["steps_a"][f"L{li}.{nm}"]))
    out[mode] = val_loss(m)
    print(f"POST-QAT {mode} ({BITS[mode]:4.1f}b/ch): {out[mode]:.4f}", flush=True)
json.dump(out, open("post_ladder.json", "w"), indent=1)
print("DONE", flush=True)

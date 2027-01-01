#!/usr/bin/env python3
"""run_rowscale.py — per-row scale quantizer on the sandbox model (weight-only)."""
import sys, json
import numpy as np
import torch

sys.path.insert(0, "/path/to/feldspar")
sys.path.insert(0, "/path/to/feldspar/gb2")
import feldspar_quant as qq
from gpt_common import GPT, get_batch

torch.manual_seed(7)
torch.set_num_threads(1)
BATCH = 16
ck = torch.load("tiny_gpt.pt", map_location="cpu", weights_only=False)
CFG = ck["cfg"]
model = GPT(CFG); model.load_state_dict(ck["model"]); model.eval()

@torch.no_grad()
def val_loss(m, iters=12):
    torch.manual_seed(1234)
    tot = 0.0
    for _ in range(iters):
        x, y = get_batch("val", BATCH, CFG["T"])
        _, l = m(x, y)
        tot += l.item()
    return tot / iters

LIN = [(f"L{li}.{nm}", getattr(b, nm)) for li, b in enumerate(model.blocks)
       for nm in ("qkv", "proj", "up", "down")]
orig = {n: m.weight.data.clone() for n, m in LIN}

def apply_q(fn):
    for n, m in LIN:
        m.weight.data = torch.from_numpy(fn(n))

R = {"fp32": val_loss(model)}
print(f"fp32: {R['fp32']:.4f}", flush=True)

configs = [("rows kb=4 s1", dict(kbits=4, stages=1)),
           ("rows kb=3 s1", dict(kbits=3, stages=1)),
           ("rows kb=2 s1", dict(kbits=2, stages=1)),
           ("rows kb=3 s2", dict(kbits=3, stages=2)),
           ("rows kb=2 s2", dict(kbits=2, stages=2))]
for tag, kw in configs:
    qd, bpws, spreads, clips = {}, [], [], []
    for n, _ in LIN:
        q = qq.quantize_weight_rows(orig[n].numpy().astype(np.float64), **kw)
        qd[n] = q["What"]
        bpws.append(q["bpw"])
        if "k_spread" in q:
            spreads.append(q["k_spread"]); clips.append(q["clip_frac"])
        elif "stages" in q:
            spreads.append(q["stages"][0]["k_spread"]); clips.append(q["stages"][0]["clip_frac"])
    apply_q(lambda n: qd[n])
    R[tag] = val_loss(model)
    print(f"{tag}: {R[tag]:.4f} @ {np.mean(bpws):.2f} bpw  (kspread {np.mean(spreads):.2f}, clip {np.mean(clips):.4f})", flush=True)

R["ref"] = {"flat RTN 2.40bpw": 2.3869, "flat RVQ2 4.79bpw": 2.1184,
            "V24 2.15bpw": 2.5408, "int4 4bpw": 2.1050, "int3 3bpw": 2.1222}
json.dump(R, open("rowscale_results.json", "w"), indent=1)
print("DONE", flush=True)

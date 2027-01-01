#!/usr/bin/env python3
"""run_gb2.py — GB2 (pre-QAT side) on the trained sandbox transformer:
weight-only ladder, raw-format round trip, reference cross-check, sensitivity-
driven mixed-book allocation at flat rate, and the W+A truncation frontier
with residual statistics."""
import sys, json, os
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

ck = torch.load("tiny_gpt.pt", map_location="cpu", weights_only=False)
CFG = ck["cfg"]
model = GPT(CFG); model.load_state_dict(ck["model"]); model.eval()
BATCH = 16
print(f"loaded tiny_gpt.pt (trained val {ck['val']:.4f})", flush=True)

@torch.no_grad()
def val_loss(m, iters=30):
    torch.manual_seed(1234)
    tot = 0.0
    for _ in range(iters):
        x, y = get_batch("val", BATCH, CFG["T"])
        _, l = m(x, y)
        tot += l.item()
    return tot / iters

LIN = []
for li, b in enumerate(model.blocks):
    for nm in ("qkv", "proj", "up", "down"):
        LIN.append((f"L{li}.{nm}", getattr(b, nm)))
orig = {n: m.weight.data.clone() for n, m in LIN}
sizes = {n: m.weight.numel() for n, m in LIN}
tot_w = sum(sizes.values())

def set_w(fn):
    for n, m in LIN:
        m.weight.data = fn(n)

def int_rtn(W, bits):
    q = 2 ** (bits - 1) - 1
    s = W.abs().amax(1, keepdim=True) / q
    return (W / s).round().clamp(-q, q) * s

R = {}
base = val_loss(model)
R["fp32"] = base
print(f"fp32 baseline: {base:.4f}", flush=True)

# ---- weight-only ladder -----------------------------------------------------
QD = {}
for cfg_name, kw in (("qz-RTN 2.40bpw", dict()),
                     ("qz-EF 2.40bpw", dict(error_feedback=True)),
                     ("qz-RVQ2 4.79bpw", dict(stages=2)),
                     ("qz-V24 2.15bpw", dict(book="V24")),
                     ("qz-Q8 1.75bpw", dict(book="Q8"))):
    QD[cfg_name] = {n: qq.quantize_weight(orig[n].numpy().astype(np.float64), **kw) for n, _ in LIN}
    set_w(lambda n, c=cfg_name: torch.from_numpy(QD[c][n]["What"]))
    R[f"W {cfg_name}"] = val_loss(model)
    print(f"W {cfg_name}: {R[f'W {cfg_name}']:.4f}", flush=True)
for bits in (8, 4, 3):
    set_w(lambda n, b=bits: int_rtn(orig[n], b))
    R[f"W int{bits} {bits}.00bpw"] = val_loss(model)
    print(f"W int{bits}: {R[f'W int{bits} {bits}.00bpw']:.4f}", flush=True)

# ---- raw format round trip + reference cross-check --------------------------
n0 = "L0.qkv"
qq.fs_write("L0.qkv.fs", QD["qz-RVQ2 4.79bpw"][n0], tuple(orig[n0].shape))
rt = qq.fs_read("L0.qkv.fs")
assert (rt["labels"] == QD["qz-RVQ2 4.79bpw"][n0]["labels"]).all()
assert np.allclose(rt["What"], QD["qz-RVQ2 4.79bpw"][n0]["What"], atol=0)
sz = os.path.getsize("L0.qkv.fs")
print(f".fs round-trip bit-identical ({sz}B for {orig[n0].numel()}w = {8*sz/orig[n0].numel():.2f} bpw stored, 2 stages)", flush=True)

from feldspar_boolean import row_gemv, LABELS as LAB48, CONJ as CONJ48
PK = {qq._pack(l): l for l in LAB48}
Wq = QD["qz-RTN 2.40bpw"][n0]
rng = np.random.default_rng(3)
xf = rng.normal(size=CFG["d"]) * 0.5
step = np.abs(xf).max() / 100.0
Q = np.round(xf / step).astype(np.int64).reshape(-1, 4)
t, vc, rho = qq.factorize_chunks(Q)
acts_c = [(int(t[i]), PK[int(vc[i])], tuple(int(x) for x in rho[i])) for i in range(len(Q))]  # row_gemv conjugates internally
xhat = qq.reconstruct_chunks(t, vc, rho).reshape(-1)
assert np.all(xhat == Q.reshape(-1)), "lattice reconstruction not exact"
ok = 0
for r in range(8):
    wl = [PK[int(c)] for c in Wq["labels"][0][r]]
    kws = [int(k) for k in Wq["kexp"][0][r]]
    got = row_gemv(acts_c, wl, kws) / 4.0            # exact integer path
    wrow = (np.exp2(Wq["kexp"][0][r].astype(np.float64))[:, None] *          # raw exponents
            qq.CB[[qq.CODE_TO_ROW[int(c)] for c in Wq["labels"][0][r]]]).reshape(-1)
    want = float((Q.reshape(-1).astype(np.float64) * wrow).sum())
    assert got == want, (r, got, want)
    ok += 1
print(f"cross-check vs verified reference GEMV: {ok}/8 rows exact", flush=True)

# ---- sensitivity probe + mixed-book allocation at flat rate ------------------
sens = {}
for n, _ in LIN:
    set_w(lambda m: orig[m])
    set_w_one = orig.copy()
    set_w(lambda m, n=n: torch.from_numpy(QD["qz-V24 2.15bpw"][m]["What"]) if m == n else orig[m])
    sens[n] = val_loss(model, 6) - base
order = sorted(sens, key=sens.get)                   # ascending sensitivity
print("sensitivity (V24 downgrade dloss): " +
      "  ".join(f"{n}:{sens[n]:+.4f}" for n in order), flush=True)

flat_bits = 9.585                                    # V48+4 per chunk
budget = flat_bits * tot_w / 4
assign = {n: "qz-RTN 2.40bpw" for n, _ in LIN}
bits_of = {"qz-V24 2.15bpw": 8.585, "qz-RTN 2.40bpw": 9.585, "qz-RVQ2 4.79bpw": 19.17}
def total_bits():
    return sum(bits_of[assign[n]] * sizes[n] / 4 for n, _ in LIN)
di = 0
for n in reversed(order):                            # promote most sensitive
    assign[n] = "qz-RVQ2 4.79bpw"
    while total_bits() > budget and di < len(order):
        cand = order[di]; di += 1
        if assign[cand] == "qz-RTN 2.40bpw":
            assign[cand] = "qz-V24 2.15bpw"
    if total_bits() > budget:                        # cannot pay: revert, stop
        assign[n] = "qz-RTN 2.40bpw"
        break
mix_bpw = total_bits() / tot_w
set_w(lambda n: torch.from_numpy(QD[assign[n]][n]["What"]))
R[f"W mixed-book {mix_bpw:.2f}bpw"] = val_loss(model)
nv24 = sum(1 for n in assign if assign[n].startswith("qz-V24"))
nrvq = sum(1 for n in assign if assign[n].startswith("qz-RVQ2"))
print(f"W mixed-book ({nrvq} RVQ2 / {16-nv24-nrvq} V48 / {nv24} V24, {mix_bpw:.2f} bpw): "
      f"{R[f'W mixed-book {mix_bpw:.2f}bpw']:.4f}", flush=True)
R["_mix"] = {n: assign[n] for n, _ in LIN}

# ---- W+A frontier ------------------------------------------------------------
class QLinear(nn.Module):
    def __init__(s, name, What, mode, step, stats):
        super().__init__()
        s.name, s.mode, s.step, s.stats = name, mode, step, stats
        s.register_buffer("W", torch.from_numpy(What))
    def forward(s, x):
        st = s.step
        if s.mode.startswith("int"):
            bits = int(s.mode[3:]); q = 2 ** (bits - 1) - 1
            xq = (x / st).round().clamp(-q, q) * st
        else:
            sh = x.shape
            Q = torch.round(x / st).to(torch.int64).reshape(-1, 4).numpy()
            if s.mode == "b0":
                nrm = np.linalg.norm(Q.astype(np.float64), axis=1)
                s0 = np.median(nrm[nrm > 0]) + 1e-9
                _, _, rec, _ = qq._quant_chunks(Q.astype(np.float64), s0)
                xh = rec
            else:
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

# calibrate steps (int8-matched grid)
capt, hooks = {}, []
set_w(lambda n: orig[n])
for n, m in LIN:
    hooks.append(m.register_forward_hook(lambda mo, i, o, n=n: capt.setdefault(n, []).append(i[0].detach().abs().reshape(-1))))
with torch.no_grad():
    torch.manual_seed(99)
    for _ in range(4):
        x, y = get_batch("train", BATCH, CFG["T"]); model(x, y)
for h in hooks: h.remove()
steps = {n: float(torch.quantile(torch.cat(capt[n])[:200000], 0.999)) / 127.0 for n, _ in LIN}

def build(mode, stats=None):
    m2 = GPT(CFG); m2.load_state_dict(ck["model"]); m2.eval()
    for li, b in enumerate(m2.blocks):
        for nm in ("qkv", "proj", "up", "down"):
            n = f"L{li}.{nm}"
            setattr(b, nm, QLinear(n, QD["qz-RVQ2 4.79bpw"][n]["What"], mode, steps[n], stats))
    return m2

for mode, tag in (("int8", "A int8"), ("int4", "A int4"), ("binf", "A lattice b=inf"),
                  ("b4", "A companded b=4"), ("b2", "A companded b=2"),
                  ("b1", "A companded b=1"), ("b0", "A skeleton b=0")):
    stats = dict(w=[], skel=0, n=0) if mode == "binf" else None
    R[f"WqzRVQ2 + {tag}"] = val_loss(build(mode, stats), 12)
    extra = ""
    if stats:
        wall = np.concatenate(stats["w"])
        occ = 1 - stats["skel"] / max(stats["n"], 1)
        R["_actstats"] = dict(occupancy=float(occ), mean_brho=float(wall.mean()),
                              p50=float(np.median(wall)), p90=float(np.percentile(wall, 90)),
                              traffic_bits_chunk=float(5.585 + 3 + 4 * wall.mean()))
        extra = f"  [occ={occ:.3f} mean_brho={wall.mean():.2f} p50={np.median(wall):.0f} traffic={R['_actstats']['traffic_bits_chunk']:.1f}b/ch vs int8 32]"
    print(f"WqzRVQ2 + {tag}: {R[f'WqzRVQ2 + {tag}']:.4f}{extra}", flush=True)

json.dump(R, open("gb2_results.json", "w"), indent=1)
print("wrote gb2_results.json", flush=True)

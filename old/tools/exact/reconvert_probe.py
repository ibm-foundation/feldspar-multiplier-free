#!/usr/bin/env python3
"""Bug-vs-transient probe for the sequential re-conversion: substitute ONLY the
first N recoded layers (from the reconvert checkpoints) into the banked
artifact and score the exact-profile mirror. A single recoded layer should be
~neutral-or-better in isolation (its calibration saw the true served trunk);
if it is clearly harmful, the recode is buggy and the run should be killed.

  python reconvert_probe.py --container DIR --cache DIR --ids IDS.npz --work DIR --layers 1
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from head_recode import load_cached
from fspec3.container import read_side
DT = torch.float64
TYPES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=31)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    c = read_side(a.container)
    params = load_cached(a.cache, dev)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    fwd = ProfileTorch(arch, device=dev)
    ids = np.load(a.ids)["eval"].astype(np.int64)
    nwin = min((len(ids) - 1) // a.ctx, a.windows)

    def eval_nll():
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        return float(np.mean(per))

    base = eval_nll()
    print(f"[banked artifact] nll {base:.4f}  {time.time()-t0:.0f}s", flush=True)
    for li in range(a.layers):
        ck = os.path.join(a.work, f"layer_{li:02d}.npz")
        z = np.load(ck)
        for tn in TYPES:
            params[f"layers.{li}.{tn}"] = torch.from_numpy(z[tn + ".w"].astype(np.float64)).to(dev)
            bk = f"layers.{li}.{tn}.bias"
            if tn + ".b" in z and bk in side:
                side[bk] = torch.from_numpy(z[tn + ".b"].astype(np.float64)).to(dev)
        m = eval_nll()
        print(f"[+layer {li} recoded] nll {m:.4f}  Δ vs banked {m - base:+.4f}  {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

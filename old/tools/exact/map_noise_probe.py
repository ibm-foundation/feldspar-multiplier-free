#!/usr/bin/env python3
"""Diagnose the rate-walk map: why did 135 single-cell C3/C2 probes on 8
windows show NEGATIVE cost (additive pred -0.22) when the joint swap cost
+0.26? Measures, on the banked artifact:
  (1) determinism: same cell probed 3x  (must be identical to the bit)
  (2) null probe: swap a cell for ITSELF (must be exactly 0)
  (3) a few cells' Δ at 8 vs 31 windows (is 8-window Δ a biased estimator?)
  (4) the DOUBLE-quantization check: C2 of the served C4 values vs C2 of the
      folded fp weights for one cell — if they differ a lot, the map's
      upper-bound story is wrong in a specific way.
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from profile_sensitivity_map import quantize_gpu, cb_torch
from head_recode import load_cached
from fspec3.container import read_side
DT = torch.float64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--snapshot", required=True)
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

    def eval_nll(nwin):
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids[w * 512:(w + 1) * 512 + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        return float(np.mean(per)), per

    vals2 = cb_torch("C2", dev)
    b8, _ = eval_nll(8); b31, _ = eval_nll(31)
    print(f"[base] 8w {b8:.6f}  31w {b31:.6f}", flush=True)
    cell = "layers.20.mlp.gate_proj"
    # (1) determinism
    ds = []
    for r in range(3):
        sv = params[cell]; params[cell] = quantize_gpu(sv.to(torch.float32), vals2).to(DT)
        m, _ = eval_nll(8); ds.append(m - b8); params[cell] = sv
    print(f"[determinism] {cell} C2 x3 on 8w: Δ = {ds}  identical: {len(set(ds)) == 1}", flush=True)
    # (2) null probe
    sv = params[cell]; params[cell] = sv.clone(); m, _ = eval_nll(8); params[cell] = sv
    print(f"[null] swap-for-self Δ = {m - b8:+.8f} (must be 0)", flush=True)
    # (3) 8 vs 31 windows on several cells
    for cell in ["embed_tokens", "layers.0.self_attn.o_proj", "layers.20.mlp.gate_proj",
                 "layers.39.mlp.down_proj", "layers.10.self_attn.q_proj"]:
        sv = params[cell]; params[cell] = quantize_gpu(sv.to(torch.float32), vals2).to(DT)
        m8, _ = eval_nll(8); m31, _ = eval_nll(31); params[cell] = sv
        print(f"[8 vs 31] {cell:30s} C2: Δ8 {m8 - b8:+.5f}   Δ31 {m31 - b31:+.5f}", flush=True)
    # (4) double quantization vs fp-source for one cell
    hf = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    cell = "layers.20.mlp.gate_proj"; k = "model." + cell + ".weight"
    with safe_open(os.path.join(a.snapshot, hf[k]), framework="pt") as f:
        Wf = f.get_tensor(k).to(torch.float64).to(dev) * (1.0 / math.log(2.0))   # gate fold
    perm = c.i32.get(cell + ".perm")
    Wfp = Wf[:, torch.tensor(perm.astype(np.int64), device=dev)] if perm is not None else Wf
    q_fp = quantize_gpu(Wfp.float(), vals2)
    if perm is not None:
        Q = torch.empty_like(q_fp); Q[:, torch.tensor(perm.astype(np.int64), device=dev)] = q_fp; q_fp = Q
    sv = params[cell]
    params[cell] = q_fp.to(DT); m_fp, _ = eval_nll(31)
    params[cell] = quantize_gpu(sv.to(torch.float32), vals2).to(DT); m_dq, _ = eval_nll(31)
    params[cell] = sv
    print(f"[double-quant] {cell} C2: from fp Δ31 {m_fp - b31:+.5f}   from served-C4 Δ31 {m_dq - b31:+.5f}", flush=True)
    print(f"[done] {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

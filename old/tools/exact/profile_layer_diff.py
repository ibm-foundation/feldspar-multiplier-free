#!/usr/bin/env python3
"""Localize where the exact-profile forward diverges from the SAME coded
weights unfolded into the ordinary fp model, on the real container. Decodes
the container ONCE (folded), builds the fp model by unfolding, runs both, and
reports per-layer residual-stream divergence + the decisive logit correlation
and nll. The first non-final layer with large divergence is the broken op.

  python profile_layer_diff.py --container DIR --positions 16
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from fspec3.container import iter_coded, read_side
from fspec3.fastenc import decode_tensor_mixed

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--positions", type=int, default=16)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--cache", default=None, help="dir to save/load decoded FOLDED weights (fp32 .npy) so the ~45-min decode happens once")
    a = ap.parse_args()
    dev, DT = a.device, torch.float64
    t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json"))); prof = arch["profile"]
    RES = float(prof["folds"]["o_proj"].split("=")[1])
    HF_LS = 10.0 if prof["folds"].get("lm_head","").startswith("1/logits") else None
    def foldof(name):
        if name.endswith(("q_proj","gate_proj")): return 1/math.log(2)
        if name.endswith("up_proj"): return math.log(2)
        if name.endswith(("o_proj","down_proj")): return RES
        return 1.0
    # decode ONCE -> folded params (as ProfileTorch wants) + side; cache to disk
    c = read_side(a.container)
    params = {}
    cache_ok = a.cache and os.path.exists(os.path.join(a.cache, "_done"))
    if cache_ok:
        print(f"[decode] loading cached folded weights from {a.cache}", flush=True)
        for f in os.listdir(a.cache):
            if f.endswith(".npy"):
                name = f[:-4].replace("__", "/")
                params[name] = torch.from_numpy(np.load(os.path.join(a.cache, f), mmap_mode="r").astype(np.float64)).to(dev)
    else:
        if a.cache: os.makedirs(a.cache, exist_ok=True)
        for i, (name, rows, rc, menu) in enumerate(iter_coded(a.container), 1):
            W = decode_tensor_mixed(rows, rc, menu); del rows
            if f"{name}.perm" in c.i32:
                perm = c.i32[f"{name}.perm"].astype(np.int64); Wu = np.empty_like(W); Wu[:, perm] = W; W = Wu
            if a.cache: np.save(os.path.join(a.cache, name.replace("/", "__") + ".npy"), W.astype(np.float32))
            params[name] = torch.tensor(W, dtype=DT, device=dev); del W
            if i % 40 == 0: print(f"[decode] {i} tensors {time.time()-t0:.0f}s", flush=True)
        if a.cache: open(os.path.join(a.cache, "_done"), "w").write("ok")
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT, device=dev)
            for k, v in c.side().items() if not k.endswith((".perm",".gauge",".diag_e",".had4"))}
    print(f"[decode] done {time.time()-t0:.0f}s", flush=True)
    # build the ordinary fp model by UNFOLDING the same tensors
    from transformers import AutoModelForCausalLM
    hf = prof.get("hf", "example-org/dense-model")
    m = AutoModelForCausalLM.from_pretrained(hf, dtype=DT).to(dev); m.eval(); root = m.model
    def resolve(r, k):
        mod = r
        for p in k.split("."): mod = mod[int(p)] if p.isdigit() else getattr(mod, p)
        return mod
    sqD = math.sqrt(arch["hidden_size"])
    for name, W in params.items():
        if name == "lm_head": m.lm_head.weight.data = (W * (HF_LS or 1.0)).clone()
        elif name == "embed_tokens": root.embed_tokens.weight.data = W.clone()
        else: resolve(root, name).weight.data = (W / foldof(name)).clone()
    for k, v in side.items():
        if k in ("rope_cs",): continue
        val = v.clone()
        if k.endswith("norm.weight") or k.endswith("layernorm.weight"): val = val / sqD
        if k.endswith(".bias"):
            par = resolve(root, k[:-5]); val = val / foldof(k[:-5])
            if getattr(par, "bias", None) is None: par.bias = torch.nn.Parameter(torch.zeros(len(val), dtype=DT, device=dev))
            par.bias.data = val; continue
        resolve(root, k).data = val
    ids = torch.arange(a.positions, device=dev)
    with torch.no_grad():
        out = m(ids[None], output_hidden_states=True); lg_hf = out.logits[0]
        hf_hidden = [h[0] for h in out.hidden_states[1:]]
    fwd = ProfileTorch(arch, device=dev)
    with torch.no_grad():
        lg_p, pf_hidden = fwd(params, side, ids, return_hidden=True)
        fwd.ideal = True
        lg_i = fwd(params, side, ids)          # same structure, full-precision procedures
        fwd.ideal = False
    def nll(lg):
        lp = torch.log_softmax(lg.double(), -1); return float(-lp[torch.arange(a.positions-1), ids[1:]].mean())
    corr = float(torch.corrcoef(torch.stack([lg_p.flatten(), lg_hf.double().flatten()]))[0,1])
    am = float((lg_p.argmax(-1) == lg_hf.argmax(-1)).float().mean())
    corr_i = float(torch.corrcoef(torch.stack([lg_i.flatten(), lg_hf.double().flatten()]))[0,1])
    print("=== DECISIVE: profile vs unfolded-HF on the real model ===", flush=True)
    print(f"  nll  unfolded-HF {nll(lg_hf):.4f}   profile(pinned) {nll(lg_p):.4f}   profile(ideal-precision) {nll(lg_i):.4f}", flush=True)
    print(f"  corr vs HF:  pinned {corr:.4f}   ideal {corr_i:.4f}   |  argmax(pinned) {am:.2f}", flush=True)
    print("  -> ideal≈HF but pinned≠HF: the 48-bit pinned procedures are too coarse. ideal≠HF too: the STRUCTURE (base-2 softmax / rope table / silu form) diverges.", flush=True)
    print("layer-by-layer residual divergence (last layer is a norm artifact):", flush=True)
    for li, (pa, hb) in enumerate(zip(pf_hidden, hf_hidden)):
        rel = float((pa - hb.double()).abs().max() / hb.double().abs().max())
        cos = float(torch.nn.functional.cosine_similarity(pa.flatten()[None], hb.double().flatten()[None]))
        tag = "  <-- first big divergence" if rel > 1e-2 and li < len(pf_hidden)-1 else ""
        print(f"  layer {li:2d}: rel {rel:.2e}  cos {cos:.6f}  |pf| {float(pa.abs().max()):.3g} |hf| {float(hb.abs().max()):.3g}{tag}", flush=True)

if __name__ == "__main__":
    main()

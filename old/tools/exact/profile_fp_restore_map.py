#!/usr/bin/env python3
"""EXACT decomposition of the coded artifact's quality gap by group. For each
tensor group, restore the group's FOLDED FP weights (the export's exact fold
factors: q/gate x 1/ln2, up x ln2, o/down x residual_multiplier, head x
1/logits_scaling when not a power of two, k/v/embed raw) into the served
exact-profile forward, zero those tensors' .bias dyads (mup is a no-bias
arch: the stored biases are purely the centering compensation for the coding
error being removed), and score the mirror on the full protocol. The recovery
per cell decomposes the C4-vs-fp gap exactly (zero eval noise floor). The
final cell restores ALL groups: the profile forward at zero weight
quantization — the structural cost of the profile itself vs the fp forward.

  python profile_fp_restore_map.py --container DIR --cache DIR --ids IDS.npz \
      --snapshot HF_SNAPSHOT_DIR [--ctx 512] [--windows 31] [--fp 2.3071]
"""
import argparse, glob, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from fspec3.container import read_side
DT = torch.float64

GROUPS = ["embed_tokens", "lm_head", "self_attn.q_proj", "self_attn.k_proj",
          "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj",
          "mlp.up_proj", "mlp.down_proj"]


def hf_key(name):
    return ("lm_head.weight" if name == "lm_head" else
            "model." + name + ".weight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--snapshot", required=True, help="HF snapshot dir (config.json + safetensors)")
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=31)
    ap.add_argument("--fp", type=float, default=2.3071)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    res_mult = float(hf.get("residual_multiplier", 1.0))
    ls = float(hf.get("logits_scaling", 1.0))
    head_fold = 1.0 if abs(math.log2(ls) - round(math.log2(ls))) < 1e-9 else 1.0 / ls
    LN2 = math.log(2.0)
    def fold_of(name):
        if name.endswith("q_proj") or name.endswith("gate_proj"): return 1.0 / LN2
        if name.endswith("up_proj"): return LN2
        if name.endswith("o_proj") or name.endswith("down_proj"): return res_mult
        if name == "lm_head": return head_fold
        return 1.0
    print(f"[folds] res_mult={res_mult} logits_scaling={ls} head_fold={head_fold}", flush=True)

    # fp shards: name -> (file, ) via the index
    idx = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    handles = {}
    def fp_weight(name):
        k = hf_key(name)
        if k not in idx and name == "lm_head":
            k = hf_key("embed_tokens")            # tied fallback
        f = idx[k]
        if f not in handles:
            handles[f] = safe_open(os.path.join(a.snapshot, f), framework="pt")
        return handles[f].get_tensor(k)

    c = read_side(a.container)
    assert os.path.exists(os.path.join(a.cache, "_done")), "decode cache required"
    params = {}
    for f in os.listdir(a.cache):
        if f.endswith(".npy"):
            params[f[:-4].replace("__", "/")] = torch.from_numpy(
                np.ascontiguousarray(np.load(os.path.join(a.cache, f)).astype(np.float64))).to(dev)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    print(f"[load] {len(params)} coded, {len(side)} side, {time.time()-t0:.0f}s", flush=True)
    fwd = ProfileTorch(arch, device=dev)
    ids = np.load(a.ids)["eval"].astype(np.int64)
    nwin = min((len(ids) - 1) // a.ctx, a.windows)

    def eval_nll():
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        per = np.array(per)
        return per.mean(), (per.std(ddof=1) / math.sqrt(len(per)) if len(per) > 1 else float("nan"))

    def swap_group(g):
        """Restore group g to folded fp; returns saved state for undo."""
        names = [k for k in params if (g in ("embed_tokens", "lm_head") and k == g) or
                 (g not in ("embed_tokens", "lm_head") and k.endswith(g))]
        saved_w = {k: params[k] for k in names}
        saved_b = {}
        for k in names:
            W = fp_weight(k).to(torch.float64) * fold_of(k)
            params[k] = W.to(dev)
            bk = k + ".bias"
            if bk in side:                          # centering compensation for the
                saved_b[bk] = side[bk]              # removed coding error -> zero it
                side[bk] = torch.zeros_like(side[bk])
        return names, saved_w, saved_b

    def unswap(saved_w, saved_b):
        for k, v in saved_w.items(): params[k] = v
        for k, v in saved_b.items(): side[k] = v

    base, bsem = eval_nll()
    print(f"[baseline C4] nll {base:.4f} (sem {bsem:.4f})  Δfp {base - a.fp:+.4f}  {time.time()-t0:.0f}s", flush=True)
    print(f"=== FP-RESTORE MAP (exact-profile mirror, {nwin}x{a.ctx}; fp-torch ref {a.fp}) ===", flush=True)
    results = []
    for g in GROUPS:
        names, sw, sb = swap_group(g)
        if not names:
            print(f"  {g:22s}: NO TENSORS", flush=True); continue
        m, sem = eval_nll()
        results.append((g, base - m, sem))
        print(f"  {g:22s}: nll {m:.4f}  recovery {base - m:+.4f} (sem {sem:.4f})  "
              f"[{len(names)} tensors]  {time.time()-t0:.0f}s", flush=True)
        unswap(sw, sb)
        if dev == "cuda": torch.cuda.empty_cache()
    # ALL restored: the profile's structural cost at zero weight quantization
    allsaved = []
    for g in GROUPS:
        names, sw, sb = swap_group(g)
        allsaved.append((sw, sb))
    m, sem = eval_nll()
    print(f"  ALL groups fp        : nll {m:.4f}  (sem {sem:.4f})  = profile structural cost vs fp-torch: "
          f"{m - a.fp:+.4f}  {time.time()-t0:.0f}s", flush=True)
    for sw, sb in reversed(allsaved): unswap(sw, sb)
    print(f"=== RANKED recovery (largest owners of the +{base - a.fp:.4f} gap first) ===", flush=True)
    for g, r, sem in sorted(results, key=lambda x: -x[1]):
        print(f"  {g:22s}  recovery {r:+.4f} ± {sem:.4f}", flush=True)


if __name__ == "__main__":
    main()

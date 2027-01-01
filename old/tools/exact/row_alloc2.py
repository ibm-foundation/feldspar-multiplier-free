#!/usr/bin/env python3
"""PER-ROW variable-rate allocation, v2 — built to the gold-pipeline recipe
(docs/feldspar-gold-pipeline-methods-v0_1_0.tex), after v1 failed by ignoring it.

v1's two defects, both named in that document:
  * it ranked rows by UNWEIGHTED squared error. The calibration objective is
    the layerwise output-matching one, ||(W-Q) X||^2 — separable over rows,
    with the input second moments coupling the columns. Unweighted error
    demotes rows feeding high-energy channels.  -> v2 weights by diag E[x^2]
    of the tensor's SERVED input (collected through the exact-profile mirror).
  * it scored allocations BEFORE healing, with side dyads still fitted to the
    old codes. The document's rule, "adopted after being burned once": every
    convert-time variant is scored AFTER healing, never on the calibration
    objective.  -> v2 writes a weight cache and the job heals (side_settle)
    before any number is quoted.

Also heeded: per-row *scale* search overfits the proxy there (36% objective
gain, worse end-to-end), so scales stay as the encoder's own per-row choice;
only the CLASS is allocated here.

  python row_alloc2.py --container DIR --cache DIR --ids IDS.npz --snapshot SNAP \
      --target 3.0 --out-cache DIR [--classes C0,C1,C2,C3,C4] [--calib-windows 8]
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
LN2 = math.log(2.0)
TYPES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
         "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def fold_of(name, res_mult, head_fold):
    if name.endswith(("q_proj", "gate_proj")): return 1.0 / LN2
    if name.endswith("up_proj"): return LN2
    if name.endswith(("o_proj", "down_proj")): return res_mult
    if name == "lm_head": return head_fold
    return 1.0


def collect_asq(fwd, params, side, ids_cal, ctx, dev, nwin):
    """diag E[x^2] of every coded matmul's SERVED input, one pass through the
    exact-profile mirror on the current (C4) trunk. Sequential re-collection
    per layer is the document's ideal; one pass on the served trunk is the
    approximation here — declared."""
    asq = {}
    def add(name, x):
        s = (x * x).sum(0)
        asq[name] = s if name not in asq else asq[name] + s
    grp = fwd.H // fwd.KVH
    n = 0
    with torch.no_grad():
        for w in range(nwin):
            seq = torch.tensor(ids_cal[w * ctx:(w + 1) * ctx], device=dev)
            T = seq.shape[0]; n += T
            h = params["embed_tokens"][seq].to(DT) * fwd.emb_m
            add("embed_tokens", torch.ones(1, params["embed_tokens"].shape[1], dtype=DT, device=dev))
            causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))
            for li in range(fwd.L):
                p = f"layers.{li}."
                def lin(nm, x):
                    y = x @ params[p + nm].to(DT).T
                    b = side.get(p + nm + ".bias")
                    return y if b is None else y + b.to(DT)
                xn = fwd.rmsnorm(h, side[p + "input_layernorm.weight"].to(DT))
                for tn in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"): add(p + tn, xn)
                q = fwd.position_op(lin("self_attn.q_proj", xn), fwd.H, 0, side)
                k = fwd.position_op(lin("self_attn.k_proj", xn), fwd.KVH, 0, side)
                v = lin("self_attn.v_proj", xn)
                qh = q.reshape(T, fwd.H, fwd.DH).transpose(0, 1)
                kh = k.reshape(T, fwd.KVH, fwd.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
                vh = v.reshape(T, fwd.KVH, fwd.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
                s = (qh @ kh.transpose(-1, -2)) * fwd.a_scale
                o = (fwd.softmax2(s, causal[None]) @ vh).transpose(0, 1).reshape(T, -1)
                add(p + "self_attn.o_proj", o)
                h = h + lin("self_attn.o_proj", o)
                xn2 = fwd.rmsnorm(h, side[p + "post_attention_layernorm.weight"].to(DT))
                add(p + "mlp.gate_proj", xn2); add(p + "mlp.up_proj", xn2)
                d = fwd.silu2(lin("mlp.gate_proj", xn2)) * lin("mlp.up_proj", xn2)
                add(p + "mlp.down_proj", d)
                h = h + lin("mlp.down_proj", d)
            xf = fwd.rmsnorm(h, side["norm.weight"].to(DT))
            add("lm_head", xf)
    return {k: (v / max(n, 1)).clamp_min(1e-30) for k, v in asq.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True); ap.add_argument("--snapshot", required=True)
    ap.add_argument("--target", type=float, required=True)
    ap.add_argument("--out-cache", required=True, help="weight cache dir for the healed eval")
    ap.add_argument("--classes", default="C0,C1,C2,C3,C4")
    ap.add_argument("--calib-windows", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--asq-cache", default=None)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    CL = a.classes.split(",")
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    res_mult = float(hf.get("residual_multiplier", 1.0)); ls = float(hf.get("logits_scaling", 1.0))
    head_fold = 1.0 if abs(math.log2(ls) - round(math.log2(ls))) < 1e-9 else 1.0 / ls
    c = read_side(a.container)
    perms = {k[:-5]: v.astype(np.int64) for k, v in c.i32.items() if k.endswith(".perm")}
    params = load_cached(a.cache, dev)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    fwd = ProfileTorch(arch, device=dev)
    ids_cal = np.load(a.ids)["calib"].astype(np.int64)
    idxm = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    handles = {}
    def fp_w(name):
        k = ("lm_head.weight" if name == "lm_head" else "model." + name + ".weight")
        if k not in idxm and name == "lm_head": k = "model.embed_tokens.weight"
        f = idxm[k]
        if f not in handles: handles[f] = safe_open(os.path.join(a.snapshot, f), framework="pt")
        return handles[f].get_tensor(k).to(torch.float64)

    nwc = min(a.calib_windows, len(ids_cal) // a.ctx)
    asq = None
    if a.asq_cache and os.path.exists(a.asq_cache):
        try:
            z = np.load(a.asq_cache)
            asq = {k: torch.from_numpy(z[k]).to(dev) for k in z.files}
            print(f"[asq] loaded {len(asq)} from {a.asq_cache}  {time.time()-t0:.0f}s", flush=True)
        except Exception as e:
            print(f"[asq] cache unreadable ({type(e).__name__}); recomputing", flush=True)
            asq = None
    if asq is None:
        print(f"=== diag E[x^2] of every served input ({nwc} calib windows) ===", flush=True)
        asq = collect_asq(fwd, params, side, ids_cal, a.ctx, dev, nwc)
        if a.asq_cache:                                    # atomic: temp + rename (a
            tmp = a.asq_cache + f".tmp{os.getpid()}"        # concurrent reader must not
            np.savez(tmp, **{k: v.cpu().numpy() for k, v in asq.items()})   # see a partial file
            os.replace(tmp, a.asq_cache)
        print(f"[asq] {len(asq)} tensors  {time.time()-t0:.0f}s", flush=True)

    vals = {cn: cb_torch(cn, dev) for cn in CL}
    BITS_W = {cn: math.log2(vals[cn].shape[0]) / 4.0 for cn in CL}
    names = sorted(params.keys())
    err, cols = {}, {}
    print(f"=== pass 1: H-WEIGHTED per-row error, {len(names)} tensors x {len(CL)} classes ===", flush=True)
    for i, name in enumerate(names, 1):
        Wf = (fp_w(name) * fold_of(name, res_mult, head_fold)).to(dev)
        p = perms.get(name)
        pt = torch.tensor(p, device=dev) if p is not None else None
        Wp = Wf[:, pt] if p is not None else Wf
        cols[name] = Wp.shape[1]
        w = asq.get(name)
        if w is None or w.numel() != Wf.shape[1]:
            w = torch.ones(Wf.shape[1], dtype=DT, device=dev)          # embed lookup: no matmul input
        wp = (w[pt] if p is not None else w).float()                    # weight in the coded frame
        W32 = Wp.float()
        e = torch.empty((W32.shape[0], len(CL)), dtype=torch.float32, device=dev)
        for j, cn in enumerate(CL):
            Q = quantize_gpu(W32, vals[cn])
            e[:, j] = (((W32 - Q) ** 2) * wp[None, :]).sum(1)           # the calibration objective
            del Q
        err[name] = e.cpu(); del Wf, Wp, W32, e
        if i % 40 == 0: print(f"  [pass1] {i}/{len(names)}  {time.time()-t0:.0f}s", flush=True)

    tot_w = sum(err[n].shape[0] * cols[n] for n in names)
    def assign(lam):
        al, bits = {}, 0.0
        for n in names:
            cst = err[n] + lam * torch.tensor([BITS_W[cn] * cols[n] for cn in CL])[None, :]
            k = cst.argmin(1); al[n] = k
            bits += sum(float((k == j).sum()) * BITS_W[CL[j]] * cols[n] for j in range(len(CL)))
        return al, bits / tot_w
    lo, hi = 1e-18, 1e9
    for _ in range(60):
        mid = math.sqrt(lo * hi)
        _, bpw = assign(mid)
        if bpw > a.target: lo = mid
        else: hi = mid
    alloc, bpw = assign(hi)
    frac = {cn: 0 for cn in CL}
    for n in names:
        for j, cn in enumerate(CL): frac[cn] += int((alloc[n] == j).sum())
    nrow = sum(err[n].shape[0] for n in names)
    print(f"[alloc] target {a.target} -> bpw {bpw:.3f}; rows per class: "
          + "  ".join(f"{cn} {100.0*frac[cn]/nrow:.1f}%" for cn in CL), flush=True)

    os.makedirs(a.out_cache, exist_ok=True)
    print(f"=== pass 2: encode at assigned classes -> {a.out_cache} ===", flush=True)
    for i, name in enumerate(names, 1):
        Wf = (fp_w(name) * fold_of(name, res_mult, head_fold)).to(dev)
        p = perms.get(name)
        pt = torch.tensor(p, device=dev) if p is not None else None
        Wp = Wf[:, pt] if p is not None else Wf
        W32 = Wp.float(); Q = torch.empty_like(W32)
        k = alloc[name].to(dev)
        for j, cn in enumerate(CL):
            m = (k == j)
            if m.any(): Q[m] = quantize_gpu(W32[m], vals[cn])
        if p is not None:
            Qf = torch.empty_like(Q); Qf[:, pt] = Q; Q = Qf
        np.save(os.path.join(a.out_cache, name.replace("/", "__") + ".npy"), Q.cpu().numpy())
        del Wf, Wp, W32, Q
        if i % 40 == 0: print(f"  [pass2] {i}/{len(names)}  {time.time()-t0:.0f}s", flush=True)
    open(os.path.join(a.out_cache, "_done"), "w").write("ok")
    json.dump({"target": a.target, "bpw": bpw, "classes": CL,
               "rows_pct": {cn: 100.0 * frac[cn] / nrow for cn in CL}},
              open(os.path.join(a.out_cache, "alloc.json"), "w"), indent=1)
    print(f"=== ALLOC WRITTEN: bpw {bpw:.3f} -> {a.out_cache}. Score only AFTER healing "
          f"(gold-pipeline rule); the job runs side_settle next. ===", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Sequential SERVED-calibration re-conversion of the layer tensors (spec
v4.5 exact profile). The head arm proved the artifact's gap is mostly
calibration/machinery, not rate: recoding the head against its true served
input closed 79% of its debt. This applies the same treatment to all 280
layer tensors: process layers in order; for layer i, capture each matmul's
input statistics THROUGH the exact-profile mirror with layers < i already
recoded (sequential-GPTQ principle, but through the served forward instead of
the fp model); recode each tensor from its FOLDED fp weights with the record
machinery (diag(E[x^2]) metric + chol-of-H^-1 block propagation, per-row e
from the plain argmin) IN THE STORED PERMUTATION FRAME (the container's .perm
stays valid); recompute the centering bias db = (W - Q) @ E[x]; carry the
recoded layer's outputs forward. Final exact eval on the full protocol.

Checkpointed per layer to --work (resume-safe). Declared: e fixed from plain
argmin; chunk order = the stored permutation (no new perm search).

  python layer_reconvert.py --container DIR --cache DIR --ids IDS.npz \
      --snapshot SNAP --work DIR [--windows 31] [--fp 2.3071]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from profile_sensitivity_map import quantize_gpu, cb_torch
from head_recode import gptq_recode, load_cached
from fspec3.container import read_side
DT = torch.float64
LN2 = math.log(2.0)

TENSORS = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
           "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def fold_of(name, res_mult):
    if name.endswith("q_proj") or name.endswith("gate_proj"): return 1.0 / LN2
    if name.endswith("up_proj"): return LN2
    if name.endswith("o_proj") or name.endswith("down_proj"): return res_mult
    return 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--snapshot", required=True)
    ap.add_argument("--work", required=True)
    ap.add_argument("--rc", default="C4")
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--windows", type=int, default=31)
    ap.add_argument("--fp", type=float, default=2.3071)
    ap.add_argument("--mode", default="record", choices=["record", "plain"],
                    help="record = served-H + chol propagation (REJECTED +0.070, job 1024656: "
                         "layer Hessians are near-singular, cond 1e12-1e18, propagation compounds); "
                         "plain = Hessian-free argmin from folded fp, the winning single-layer arm "
                         "(damp probe 1026014: -0.0019/layer vs record +0.0000)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    os.makedirs(a.work, exist_ok=True)
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    res_mult = float(hf.get("residual_multiplier", 1.0))
    c = read_side(a.container)
    perms = {k[:-5]: v.astype(np.int64) for k, v in c.i32.items() if k.endswith(".perm")}
    params = load_cached(a.cache, dev)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    fwd = ProfileTorch(arch, device=dev)
    data = np.load(a.ids)
    ids_ev = data["eval"].astype(np.int64)
    ids_cal = data["calib"].astype(np.int64)
    nwin = min((len(ids_ev) - 1) // a.ctx, a.windows)
    vals = cb_torch(a.rc, dev)

    idxfile = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    handles = {}
    def fp_w(name):
        k = "model." + name + ".weight"
        f = idxfile[k]
        if f not in handles:
            handles[f] = safe_open(os.path.join(a.snapshot, f), framework="pt")
        return handles[f].get_tensor(k).to(torch.float64)

    def eval_nll():
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids_ev[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        per = np.array(per)
        return per.mean(), per.std(ddof=1) / math.sqrt(len(per))

    base, bsem = eval_nll()
    print(f"[baseline artifact] nll {base:.4f} (sem {bsem:.4f})  Δfp {base - a.fp:+.4f}  {time.time()-t0:.0f}s", flush=True)

    # calib hidden states through the (progressively recoded) served forward
    ncal = len(ids_cal) // a.ctx
    seqs = [torch.tensor(ids_cal[w * a.ctx:(w + 1) * a.ctx], device=dev) for w in range(ncal)]
    E = params["embed_tokens"]
    hs = [E[s].to(DT) * fwd.emb_m for s in seqs]           # per-window [T, D]
    grp = fwd.H // fwd.KVH
    causal = torch.tril(torch.ones(a.ctx, a.ctx, dtype=torch.bool, device=dev))

    def stats(xs):
        Dm = xs[0].shape[1]
        H = torch.zeros(Dm, Dm, dtype=DT, device=dev)
        mu = torch.zeros(Dm, dtype=DT, device=dev)
        n = 0
        for x in xs:
            H += x.T @ x; mu += x.sum(0); n += x.shape[0]
        return H / n, mu / n

    def recode(name, H, mu):
        """Record-machinery recode of `name` from folded fp, in the stored
        perm frame; installs values + centering bias; returns (e, idx)."""
        Wf = fp_w(name).to(dev) * fold_of(name, res_mult)
        p = perms.get(name)
        Wp = Wf[:, p] if p is not None else Wf
        Hp = H[p][:, p] if p is not None else H
        _, e_rows = quantize_gpu(Wp.float(), vals, return_e=True)
        if a.mode == "plain":
            # Hessian-free: identity metric, no propagation (the winning arm)
            Qp, idx = gptq_recode(Wp, vals, e_rows, torch.eye(Wp.shape[1], dtype=DT, device=dev),
                                  a.damp, False, return_idx=True)
        else:
            Qp, idx = gptq_recode(Wp, vals, e_rows, Hp, a.damp, True, return_idx=True)
        Q = torch.empty_like(Qp)
        if p is not None:
            Q[:, torch.tensor(p, device=dev)] = Qp
        else:
            Q = Qp
        params[name] = Q
        bk = name + ".bias"
        if bk in side:
            side[bk] = ((Wf - Q) @ mu).to(DT)               # centering, folded frame
        return e_rows.cpu().numpy().astype(np.int64), idx.cpu().numpy()

    for li in range(fwd.L):
        pfx = f"layers.{li}."
        ck = os.path.join(a.work, f"layer_{li:02d}.npz")
        if os.path.exists(ck):
            z = np.load(ck)
            for tn in TENSORS:
                params[pfx + tn] = torch.from_numpy(z[tn + ".w"].astype(np.float64)).to(dev)
                bk = pfx + tn + ".bias"
                if bk in side: side[bk] = torch.from_numpy(z[tn + ".b"].astype(np.float64)).to(dev)
            print(f"[layer {li}] restored from checkpoint  {time.time()-t0:.0f}s", flush=True)
        else:
            def lin(name, x):
                y = x @ params[pfx + name].to(DT).T
                b = side.get(pfx + name + ".bias")
                return y if b is None else y + b.to(DT)
            xns = [fwd.rmsnorm(h, side[pfx + "input_layernorm.weight"].to(DT)) for h in hs]
            Hx, mux = stats(xns)
            saved = {}
            for tn in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
                saved[tn] = recode(pfx + tn, Hx, mux)
            # attention with the recoded q/k/v -> o input
            oins = []
            for xn in xns:
                T = xn.shape[0]
                q = fwd.position_op(lin("self_attn.q_proj", xn), fwd.H, 0, side)
                kk = fwd.position_op(lin("self_attn.k_proj", xn), fwd.KVH, 0, side)
                v = lin("self_attn.v_proj", xn)
                qh = q.reshape(T, fwd.H, fwd.DH).transpose(0, 1)
                kh = kk.reshape(T, fwd.KVH, fwd.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
                vh = v.reshape(T, fwd.KVH, fwd.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
                s = (qh @ kh.transpose(-1, -2)) * fwd.a_scale
                w = fwd.softmax2(s, causal[None, :T, :T])
                oins.append((w @ vh).transpose(0, 1).reshape(T, -1))
            Ho, muo = stats(oins)
            saved["self_attn.o_proj"] = recode(pfx + "self_attn.o_proj", Ho, muo)
            hs = [h + lin("self_attn.o_proj", o) for h, o in zip(hs, oins)]
            del oins, xns
            xn2s = [fwd.rmsnorm(h, side[pfx + "post_attention_layernorm.weight"].to(DT)) for h in hs]
            H2, mu2 = stats(xn2s)
            saved["mlp.gate_proj"] = recode(pfx + "mlp.gate_proj", H2, mu2)
            saved["mlp.up_proj"] = recode(pfx + "mlp.up_proj", H2, mu2)
            dins = [fwd.silu2(lin("mlp.gate_proj", x)) * lin("mlp.up_proj", x) for x in xn2s]
            Hd, mud = stats(dins)
            saved["mlp.down_proj"] = recode(pfx + "mlp.down_proj", Hd, mud)
            hs = [h + lin("mlp.down_proj", d) for h, d in zip(hs, dins)]
            del dins, xn2s
            out = {}
            for tn in TENSORS:
                e_, i_ = saved[tn]
                out[tn + ".w"] = params[pfx + tn].float().cpu().numpy()
                out[tn + ".e"] = e_; out[tn + ".i"] = i_
                bk = pfx + tn + ".bias"
                if bk in side: out[tn + ".b"] = side[bk].float().cpu().numpy()
            np.savez(ck, **out)
            print(f"[layer {li}] recoded + checkpointed  {time.time()-t0:.0f}s", flush=True)
            if (li + 1) % 10 == 0:
                m, sem = eval_nll()
                print(f"[best-to-date after layer {li}] nll {m:.4f} (sem {sem:.4f})  Δfp {m - a.fp:+.4f}", flush=True)
            continue
        # checkpointed layer: still advance hidden states with the loaded weights
        def lin2(name, x):
            y = x @ params[pfx + name].to(DT).T
            b = side.get(pfx + name + ".bias")
            return y if b is None else y + b.to(DT)
        new_hs = []
        for h in hs:
            T = h.shape[0]
            xn = fwd.rmsnorm(h, side[pfx + "input_layernorm.weight"].to(DT))
            q = fwd.position_op(lin2("self_attn.q_proj", xn), fwd.H, 0, side)
            kk = fwd.position_op(lin2("self_attn.k_proj", xn), fwd.KVH, 0, side)
            v = lin2("self_attn.v_proj", xn)
            qh = q.reshape(T, fwd.H, fwd.DH).transpose(0, 1)
            kh = kk.reshape(T, fwd.KVH, fwd.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
            vh = v.reshape(T, fwd.KVH, fwd.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
            s = (qh @ kh.transpose(-1, -2)) * fwd.a_scale
            w = fwd.softmax2(s, causal[None, :T, :T])
            o = (w @ vh).transpose(0, 1).reshape(T, -1)
            h = h + lin2("self_attn.o_proj", o)
            xn2 = fwd.rmsnorm(h, side[pfx + "post_attention_layernorm.weight"].to(DT))
            h = h + lin2("mlp.down_proj", fwd.silu2(lin2("mlp.gate_proj", xn2)) * lin2("mlp.up_proj", xn2))
            new_hs.append(h)
        hs = new_hs

    m, sem = eval_nll()
    print(f"=== RECONVERTED (all {fwd.L} layers, served calibration): nll {m:.4f} (sem {sem:.4f})  "
          f"Δfp {m - a.fp:+.4f}  vs artifact {m - base:+.4f}  "
          f"{'ACCEPT' if m < base - 1e-4 else 'REJECT'} ===", flush=True)


if __name__ == "__main__":
    main()

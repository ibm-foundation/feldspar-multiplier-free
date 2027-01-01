#!/usr/bin/env python3
"""Why did the layer re-conversion REJECT (+0.070) when the identical machinery
gained −0.021 on the head? Single-layer arms on the banked artifact, each
exact-gated on 31 windows:

  served-H  x damp {0.01, 0.05, 0.2, 1.0}  — is it the damping on ill-
                                             conditioned layer inputs?
  served-H  actw (no propagation)           — is PROPAGATION the culprit?
  served-H  diag-damp (per-column)          — the converter's P2_DAMP=diag mode
  identity-H (plain argmin from folded fp)   — no Hessian at all: is my recode
                                             path itself OK? (should ≈ artifact)
  (fp-model-statistics arm NOT RUN: the converter's fp-calibrated artifact IS
   that result, +0.10; identity-H isolates the recode path on its own.)

Controls let us read it: if identity-H ≈ artifact but served-H hurts at every
damp, the served statistics are the problem (not damping); if higher damp
fixes it, it was conditioning; if identity-H itself hurts, the recode path
(perm frame / fold / bias) has a bug. cond(H) per tensor is printed.

  python reconvert_damp_probe.py --container DIR --cache DIR --ids IDS.npz \
      --snapshot SNAP --layer 2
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
TYPES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]


def fold_of(name, res_mult):
    if name.endswith("q_proj") or name.endswith("gate_proj"): return 1.0 / LN2
    if name.endswith("up_proj"): return LN2
    if name.endswith("o_proj") or name.endswith("down_proj"): return res_mult
    return 1.0


def gptq(W, vals, e_rows, H, damp, propagate, diag_damp=False):
    dev = W.device; R, C = W.shape
    wgt = H.diagonal().clone().float()
    Hd = H.double().clone()
    if diag_damp:
        Hd[torch.arange(C), torch.arange(C)] += damp * Hd.diagonal() + 1e-8
    else:
        Hd[torch.arange(C), torch.arange(C)] += damp * Hd.diagonal().mean() + 1e-8
    U = None
    if propagate:
        L = torch.linalg.cholesky(Hd); Hinv = torch.cholesky_inverse(L)
        U = torch.linalg.cholesky(Hinv, upper=True)
    Wk = W.clone(); Q = torch.empty_like(W)
    s_rows = torch.pow(2.0, e_rows.to(torch.float32)).to(dev)
    rb = max(1, (1 << 28) // vals.shape[0])
    for c0 in range(0, C, 4):
        sl = slice(c0, c0 + 4)
        vM = vals * wgt[sl][None, :]; n2 = (vals * vM).sum(1)
        WB = Wk[:, sl].float()
        idx = torch.empty(R, dtype=torch.int64, device=dev)
        for r0 in range(0, R, rb):
            z = WB[r0:r0 + rb] @ vM.T; s = s_rows[r0:r0 + rb, None]
            idx[r0:r0 + rb] = ((s * s) * n2[None, :] - 2.0 * s * z).argmin(dim=1)
        QB = (vals[idx] * s_rows[:, None]).double(); Q[:, sl] = QB
        if propagate and c0 + 4 < C:
            err = Wk[:, sl] - QB; Ub = U[sl, sl]
            Wk[:, c0 + 4:] -= (err @ torch.linalg.inv(Ub)) @ U[sl, c0 + 4:]
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True); ap.add_argument("--snapshot", required=True)
    ap.add_argument("--layer", type=int, default=2)
    ap.add_argument("--ctx", type=int, default=512); ap.add_argument("--windows", type=int, default=31)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    hf = json.load(open(os.path.join(a.snapshot, "config.json")))
    res_mult = float(hf.get("residual_multiplier", 1.0))
    c = read_side(a.container)
    perms = {k[:-5]: v.astype(np.int64) for k, v in c.i32.items() if k.endswith(".perm")}
    params = load_cached(a.cache, dev)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    fwd = ProfileTorch(arch, device=dev)
    data = np.load(a.ids); ids_ev = data["eval"].astype(np.int64); ids_cal = data["calib"].astype(np.int64)
    nwin = min((len(ids_ev) - 1) // a.ctx, a.windows)
    vals = cb_torch("C4", dev)
    idxf = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
    from safetensors import safe_open
    handles = {}
    def fp_w(name):
        k = "model." + name + ".weight"; f = idxf[k]
        if f not in handles: handles[f] = safe_open(os.path.join(a.snapshot, f), framework="pt")
        return handles[f].get_tensor(k).to(torch.float64)

    def eval_nll():
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids_ev[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        return float(np.mean(per))

    base = eval_nll()
    print(f"[banked artifact] nll {base:.4f}  {time.time()-t0:.0f}s", flush=True)
    li = a.layer; pfx = f"layers.{li}."
    orig_w = {pfx + tn: params[pfx + tn] for tn in TYPES}
    orig_b = {pfx + tn + ".bias": side[pfx + tn + ".bias"] for tn in TYPES if pfx + tn + ".bias" in side}

    # --- input statistics for layer li: SERVED (through the C4 mirror) and FP (fp model)
    def layer_inputs():
        """Returns dict type -> (H, mu) for the 7 matmuls of layer li, collected
        THROUGH the served C4 mirror on the calib split. (fp-model statistics
        arm: NOT RUN in this probe — the identity-H control already isolates
        the recode path, and the converter's fp-calibrated artifact IS the
        fp-H result at +0.10.)"""
        ncal = len(ids_cal) // a.ctx
        acc = {}
        def add(tn, x):
            if tn not in acc:
                acc[tn] = [torch.zeros(x.shape[1], x.shape[1], dtype=DT, device=dev),
                           torch.zeros(x.shape[1], dtype=DT, device=dev), 0]
            acc[tn][0] += x.T @ x; acc[tn][1] += x.sum(0); acc[tn][2] += x.shape[0]
        grp = fwd.H // fwd.KVH
        with torch.no_grad():
            for w in range(ncal):
                seq = torch.tensor(ids_cal[w * a.ctx:(w + 1) * a.ctx], device=dev)
                _, hidden = fwd(params, side, seq, return_hidden=True)
                h = hidden[li - 1] if li > 0 else params["embed_tokens"][seq].to(DT) * fwd.emb_m
                T = h.shape[0]
                xn = fwd.rmsnorm(h, side[pfx + "input_layernorm.weight"].to(DT))
                for tn in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"): add(tn, xn)
                def lin(name, x):
                    y = x @ params[pfx + name].to(DT).T; b = side.get(pfx + name + ".bias")
                    return y if b is None else y + b.to(DT)
                q = fwd.position_op(lin("self_attn.q_proj", xn), fwd.H, 0, side)
                kk = fwd.position_op(lin("self_attn.k_proj", xn), fwd.KVH, 0, side)
                v = lin("self_attn.v_proj", xn)
                qh = q.reshape(T, fwd.H, fwd.DH).transpose(0, 1)
                kh = kk.reshape(T, fwd.KVH, fwd.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
                vh = v.reshape(T, fwd.KVH, fwd.DH).transpose(0, 1).repeat_interleave(grp, dim=0)
                causal = torch.tril(torch.ones(T, T, dtype=torch.bool, device=dev))
                s = (qh @ kh.transpose(-1, -2)) * fwd.a_scale
                o = (fwd.softmax2(s, causal[None]) @ vh).transpose(0, 1).reshape(T, -1)
                add("self_attn.o_proj", o)
                h2 = h + lin("self_attn.o_proj", o)
                xn2 = fwd.rmsnorm(h2, side[pfx + "post_attention_layernorm.weight"].to(DT))
                add("mlp.gate_proj", xn2); add("mlp.up_proj", xn2)
                d = fwd.silu2(lin("mlp.gate_proj", xn2)) * lin("mlp.up_proj", xn2)
                add("mlp.down_proj", d)
                del hidden
        return {tn: (acc[tn][0] / acc[tn][2], acc[tn][1] / acc[tn][2]) for tn in TYPES}

    served = layer_inputs()
    print(f"[served-H] collected for layer {li}  {time.time()-t0:.0f}s", flush=True)
    cond = {tn: float(torch.linalg.cond(served[tn][0])) for tn in TYPES}
    print("[cond(H)] " + "  ".join(f"{tn.split('.')[-1]}={cond[tn]:.1e}" for tn in TYPES), flush=True)

    def recode_layer(Hmu, damp, propagate, diag_damp=False, identity=False):
        for tn in TYPES:
            name = pfx + tn
            Wf = fp_w(name).to(dev) * fold_of(name, res_mult)
            p = perms.get(name)
            Wp = Wf[:, torch.tensor(p, device=dev)] if p is not None else Wf
            H, mu = Hmu[tn]
            Hp = H[p][:, p] if p is not None else H
            if identity:
                Hp = torch.eye(Hp.shape[0], dtype=DT, device=dev)
            _, e_rows = quantize_gpu(Wp.float(), vals, return_e=True)
            Qp = gptq(Wp, vals, e_rows, Hp, damp, propagate, diag_damp)
            if p is not None:
                Q = torch.empty_like(Qp); Q[:, torch.tensor(p, device=dev)] = Qp
            else:
                Q = Qp
            params[name] = Q
            bk = name + ".bias"
            if bk in side: side[bk] = ((Wf - Q) @ mu).to(DT)

    def restore():
        for k, v in orig_w.items(): params[k] = v
        for k, v in orig_b.items(): side[k] = v

    arms = [("identity-H plain (control: recode path)", dict(damp=0.01, propagate=False, identity=True)),
            ("served-H actw (no propagation)", dict(damp=0.01, propagate=False)),
            ("served-H record damp=0.01 (the REJECTED setting)", dict(damp=0.01, propagate=True)),
            ("served-H record damp=0.05", dict(damp=0.05, propagate=True)),
            ("served-H record damp=0.2", dict(damp=0.2, propagate=True)),
            ("served-H record damp=1.0", dict(damp=1.0, propagate=True)),
            ("served-H record diag-damp 0.01", dict(damp=0.01, propagate=True, diag_damp=True))]
    print(f"=== layer {li} single-layer arms (exact, {nwin} windows; artifact {base:.4f}) ===", flush=True)
    for label, kw in arms:
        recode_layer(served, **kw)
        m = eval_nll(); restore()
        print(f"  {label:48s}: nll {m:.4f}  Δ vs artifact {m - base:+.4f}  {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

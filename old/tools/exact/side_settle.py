#!/usr/bin/env python3
"""Gradient settling of the ZERO-RATE side parameters through the exact-profile
mirror — the cheapest "gradient instead of GPTQ" arm. All codes are FROZEN
(bpw unchanged, the artifact's coded streams untouched); only the exact-dyad
side tensors are trainable: RMSNorm gains (input_layernorm, post_attention_
layernorm, final norm) and the per-matmul centering biases. These are served
EXACTLY as dyads, so whatever the optimizer finds is what the engine runs
(after a final dyad round: float32 -> exact dyadic, a ~1e-7 relative
perturbation, declared). Objective = true next-token nll through the mirror
(STE through the pinned truncations). Train on the CALIB split; the exact
gate is the held-out 31x512 EVAL protocol (best-to-date printed every eval).

Why this first: GPTQ's Hessian propagation is a local proxy that cannot see
cross-layer interaction (the reconvert arms composed to +0.07/+0.14); a true-
loss gradient through the exact forward can. The side tensors are the
zero-cost knobs (cf. the fp-restore "ALL groups fp" = +0.0008: the profile's
structure is free, so any gain here is pure weight-error compensation).

  python side_settle.py --container DIR --cache DIR --ids IDS.npz --out DIR \
      [--steps 400] [--lr 2e-3] [--batch 4] [--ctx 512] [--eval-every 50]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from head_recode import load_cached
from fspec3.container import read_side, f32_to_dyad, dyad_to_f32
DT = torch.float64


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True); ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=400); ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--batch", type=int, default=4); ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--eval-every", type=int, default=50); ap.add_argument("--windows", type=int, default=31)
    ap.add_argument("--fp", type=float, default=2.3071)
    ap.add_argument("--train", default="gains,biases",
                    help="groups to settle: gains,biases (side dyads) and/or exponents (per-row scale "
                         "2^delta on every coded tensor's rows; delta real during training, ROUNDED to an "
                         "integer at the end = exact e+round(delta), zero rate cost)")
    ap.add_argument("--lr-exp", type=float, default=None, help="lr for row log2-scale deltas; default lr/4")
    ap.add_argument("--cosine", action="store_true", help="cosine lr schedule (default: constant + guard-halving)")
    ap.add_argument("--train-dtype", default="float32", choices=["float64", "float32", "bfloat16"],
                    help="mirror precision for the TRAINING forward/backward (surrogate; the exact gate is "
                         "always the float64 mirror on the held-out protocol). David: no reason for fp64 here.")
    ap.add_argument("--lr-gains", type=float, default=None,
                    help="lr for RMSNorm gains (multiplicative, globally coupled -> much smaller); default lr/10")
    ap.add_argument("--weights", default="cache", choices=["cache", "fp"],
                    help="fp = the FP-WEIGHT CONTROL (folded fp weights, coding-error biases zeroed, "
                         "start = the ALL-restored 2.3079): settling it measures the domain-adaptation "
                         "share; quantized+settle vs fp+settle is the honest fidelity gap")
    ap.add_argument("--snapshot", default=None, help="HF snapshot dir (required for --weights fp)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"; t0 = time.time()
    torch.manual_seed(0); np.random.seed(0)
    os.makedirs(a.out, exist_ok=True)
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    c = read_side(a.container)
    params = load_cached(a.cache, dev)
    if a.weights == "fp":
        import glob as _g, math as _m
        from safetensors import safe_open
        hf = json.load(open(os.path.join(a.snapshot, "config.json")))
        res_mult = float(hf.get("residual_multiplier", 1.0)); ls = float(hf.get("logits_scaling", 1.0))
        head_fold = 1.0 if abs(_m.log2(ls) - round(_m.log2(ls))) < 1e-9 else 1.0 / ls
        LN2_ = _m.log(2.0)
        def fold_of(n):
            if n.endswith(("q_proj", "gate_proj")): return 1.0 / LN2_
            if n.endswith("up_proj"): return LN2_
            if n.endswith(("o_proj", "down_proj")): return res_mult
            if n == "lm_head": return head_fold
            return 1.0
        idxm = json.load(open(os.path.join(a.snapshot, "model.safetensors.index.json")))["weight_map"]
        hs = {}
        for name in list(params.keys()):
            k = ("lm_head.weight" if name == "lm_head" else "model." + name + ".weight")
            if k not in idxm and name == "lm_head": k = "model.embed_tokens.weight"
            fpath = idxm[k]
            if fpath not in hs: hs[fpath] = safe_open(os.path.join(a.snapshot, fpath), framework="pt")
            params[name] = (hs[fpath].get_tensor(k).to(torch.float64) * fold_of(name)).to(dev)
        print("[weights] FP CONTROL: folded fp weights; coding-error biases will be zeroed", flush=True)
    for v in params.values(): v.requires_grad_(False)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    if a.weights == "fp":
        for k in list(side.keys()):
            if k.endswith(".bias"):
                side[k] = torch.zeros_like(side[k])
    groups = set(a.train.split(","))
    # item-2 levers (2026-08-19): NEW zero-rate dyad side tensors, neutral init
    # (start eval provably unchanged); mirror-only juice probes, engine owed.
    L = arch["num_hidden_layers"]
    if "headbias" in groups:
        side["lm_head.bias"] = torch.zeros(params["lm_head"].shape[0], dtype=DT, device=dev)
    if "indiag" in groups:
        for li in range(L):
            for tn in ("self_attn.o_proj", "mlp.down_proj"):
                k = f"layers.{li}.{tn}.indiag"
                side[k] = torch.ones(params[f"layers.{li}.{tn}"].shape[1], dtype=DT, device=dev)
    trainable = []
    for k, v in side.items():
        is_gain = k.endswith("norm.weight") or k.endswith("layernorm.weight")
        is_bias = k.endswith(".bias") and k != "lm_head.bias"
        is_hb = (k == "lm_head.bias")
        is_ind = k.endswith(".indiag")
        if ((is_gain and "gains" in groups) or (is_bias and "biases" in groups)
                or (is_hb and "headbias" in groups) or (is_ind and "indiag" in groups)):
            side[k] = v.clone().requires_grad_(True); trainable.append(k)
    ntr = sum(side[k].numel() for k in trainable)
    # --- row-exponent settling: row r of tensor `name` scaled by 2^delta[name][r],
    # delta real, init 0, applied as a per-row OUTPUT scale in the mirror (exactly
    # equal to scaling the weight row). The row denotation is 2^(e+o)·V, so the
    # final e' = e + round(delta) is exactly representable at zero rate cost.
    exp_keys = []
    deltas = {}
    if "exponents" in groups:
        for name in list(params.keys()):
            deltas[name] = torch.zeros(params[name].shape[0], dtype=DT, device=dev, requires_grad=True)
            exp_keys.append(name)
        nexp = sum(d.numel() for d in deltas.values())
        print(f"[setup] + {len(exp_keys)} coded tensors' row exponents settling ({nexp/1e6:.2f}M deltas, init 0); "
              f"applied as per-row OUTPUT scales in the mirror (O(R) memory, no weight copy)", flush=True)

    def row_scale():
        """{name: 2^delta} for the mirror's row_scale hook (None if not settling exponents)."""
        if not exp_keys:
            return None
        return {name: torch.pow(2.0, deltas[name]) for name in exp_keys}

    print(f"[setup] {len(trainable)} trainable side tensors ({ntr/1e6:.2f}M params: {a.train}); "
          f"codes FROZEN; device {dev}  {time.time()-t0:.0f}s", flush=True)
    fwd = ProfileTorch(arch, device=dev)                                   # EXACT GATE: float64
    tdt = getattr(torch, a.train_dtype)
    fwd_tr = ProfileTorch(arch, device=dev, dtype=tdt)                     # training surrogate
    # training-precision copies of the frozen weights (the float64 set stays for the gate)
    params_tr = {k: v.to(tdt) for k, v in params.items()} if tdt != DT else params
    print(f"[dtype] eval gate float64; training mirror {a.train_dtype}"
          + ("" if tdt == DT else f" ({sum(v.numel() for v in params_tr.values())/1e9:.2f}B weights cast)"), flush=True)
    data = np.load(a.ids)
    ids_ev = data["eval"].astype(np.int64)
    # training stream: the wt2 TRAIN split when the fixture carries one (the
    # calib floor at 8192 tokens is a DATA floor candidate — settle v4 saw each
    # window ~12x); else the calib split. The held-out gate is always `eval`.
    key = "train" if "train" in data else "calib"
    ids_cal = data[key].astype(np.int64)
    print(f"[data] training stream = '{key}' ({len(ids_cal)} tokens); gate = eval 31x512", flush=True)
    nwin = min((len(ids_ev) - 1) // a.ctx, a.windows)
    ncal = (len(ids_cal) - 1) // a.ctx

    def eval_nll():
        per = []
        with torch.no_grad():
            rs = row_scale()
            for w in range(nwin):
                seq = torch.tensor(ids_ev[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq, row_scale=rs)))
        per = np.array(per)
        return per.mean(), per.std(ddof=1) / math.sqrt(len(per))

    base, bsem = eval_nll()
    print(f"[start] eval nll {base:.4f} (sem {bsem:.4f})  Δfp {base - a.fp:+.4f}  {time.time()-t0:.0f}s", flush=True)
    lr_g = a.lr_gains if a.lr_gains is not None else a.lr / 10.0
    gain_keys = [k for k in trainable if k.endswith(("norm.weight", "layernorm.weight", ".indiag"))]
    bias_keys = [k for k in trainable if k.endswith(".bias")]           # incl. lm_head.bias
    lr_e = a.lr_exp if a.lr_exp is not None else a.lr / 4.0
    groups_opt = []
    if gain_keys: groups_opt.append({"params": [side[k] for k in gain_keys], "lr": lr_g})
    if bias_keys: groups_opt.append({"params": [side[k] for k in bias_keys], "lr": a.lr})
    if exp_keys:  groups_opt.append({"params": [deltas[k] for k in exp_keys], "lr": lr_e})
    opt = torch.optim.Adam(groups_opt)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.steps) if a.cosine
             else torch.optim.lr_scheduler.LambdaLR(opt, lambda _: 1.0))   # constant: the guard halves on overshoot
    all_train = [side[k] for k in trainable] + [deltas[k] for k in exp_keys]
    print(f"[opt] Adam: gains lr {lr_g:.1e} ({len(gain_keys)}), biases lr {a.lr:.1e} ({len(bias_keys)}), "
          f"row-exponent deltas lr {lr_e:.1e} ({len(exp_keys)}); divergence guard: revert to best + halve lr if eval > start", flush=True)
    def snapshot():
        s = {k: side[k].detach().clone() for k in trainable}
        s.update({("delta:" + k): deltas[k].detach().clone() for k in exp_keys})
        return s
    def restore_snap(s):
        with torch.no_grad():
            for k in trainable: side[k].copy_(s[k])
            for k in exp_keys: deltas[k].copy_(s["delta:" + k])
    best = base; best_state = snapshot(); best_step = 0
    rng = np.random.default_rng(0)
    for step in range(1, a.steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(a.batch):
            w = int(rng.integers(0, ncal))
            seq = torch.tensor(ids_cal[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
            loss = fwd_tr.nll(params_tr, side, seq, row_scale=row_scale()) / a.batch
            loss.backward(); loss_acc += float(loss)
        torch.nn.utils.clip_grad_norm_(all_train, 1.0)
        opt.step(); sched.step()
        if step % 10 == 0:
            print(f"  step {step}/{a.steps} train nll {loss_acc:.4f}  lr {sched.get_last_lr()[0]:.2e}  {time.time()-t0:.0f}s", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            m, sem = eval_nll()
            tag = ""
            if m < best:
                best, best_step = m, step
                best_state = snapshot(); tag = "  <- best"
            dmax = max((float(deltas[k].detach().abs().max()) for k in exp_keys), default=0.0)
            print(f"[eval step {step}] nll {m:.4f} (sem {sem:.4f})  Δfp {m - a.fp:+.4f}  vs start {m - base:+.4f}  "
                  f"best-to-date {best:.4f} @ {best_step}{'  max|delta| %.3f' % dmax if exp_keys else ''}{tag}", flush=True)
            if m > best + 1e-4:                       # guard: overshoot past best-to-date
                restore_snap(best_state)
                for g in opt.param_groups: g["lr"] *= 0.5
                sched.base_lrs = [b * 0.5 for b in sched.base_lrs]   # else LambdaLR restores the old lr next step
                opt.state.clear()
                lrs = ", ".join("%.1e" % g["lr"] for g in opt.param_groups)
                print(f"  [guard] eval worse than best: reverted to best (@{best_step}), lr halved -> {lrs}", flush=True)
    # final: round best to what the engine serves and re-score.
    #   side dyads: float32 -> exact dyadic.  row exponents: delta -> round(delta)
    #   integer (exact e' = e + round(delta); the rounded rescale is a pure
    #   power-of-two shift of the stored row, value-preserving by the format).
    restore_snap(best_state)
    if exp_keys:
        with torch.no_grad():
            nz = 0
            for k in exp_keys:
                r = torch.round(deltas[k]); nz += int((r != 0).sum()); deltas[k].copy_(r)
                np.save(os.path.join(a.out, k.replace("/", "__") + ".row_e_delta.npy"), r.cpu().numpy().astype(np.int64))
        print(f"[round] row-exponent deltas rounded to integers: {nz} rows change e (of {sum(d.numel() for d in deltas.values())})", flush=True)
        m_real, _ = eval_nll()  # eval_nll applies the ROUNDED deltas via row_scale
        print(f"[round] nll with integer row deltas (pre side-dyad round): {m_real:.4f}", flush=True)
    for k in trainable:
        f32 = best_state[k].float().cpu().numpy()
        # fsc 2 refuses denormal f32 (no flush-to-zero in the format); a settled
        # value below the normal floor is flushed to exactly 0 here, declared
        tiny = (np.abs(f32) < np.finfo(np.float32).tiny) & (f32 != 0)
        if tiny.any():
            print(f"  [dyad] {k}: {int(tiny.sum())} denormal value(s) flushed to 0", flush=True)
            f32 = np.where(tiny, np.float32(0), f32)
        d = f32_to_dyad(f32)
        side[k] = torch.tensor(dyad_to_f32(d).astype(np.float64), dtype=DT).to(dev)
        np.save(os.path.join(a.out, k.replace("/", "__") + ".npy"), f32)
    m, sem = eval_nll()
    verdict = "ACCEPT" if m < base - 1e-4 else "REJECT"
    print(f"=== SIDE-SETTLE ({a.train}, codes frozen, bpw unchanged): start {base:.4f} -> dyad-rounded best {m:.4f} "
          f"(Δfp {m - a.fp:+.4f}; gain {m - base:+.4f}; best fp {best:.4f} @ step {best_step}); {verdict} ===", flush=True)
    json.dump({"start": base, "best_f32": best, "best_step": best_step, "final_dyad": m,
               "train": a.train, "steps": a.steps, "lr": a.lr}, open(os.path.join(a.out, "result.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""PTQ conversion: HF gpt2 (124M) -> fsc 2 container (no fp32).

Coded: the four matmul weight families per block (attn c_attn, attn
c_proj, mlp c_fc, mlp c_proj), rows = output channels, chunks of 4
along the input dim (HF Conv1D stores (in, out); we code W = weight.T);
PLUS the token table `wte` (--embed-rc, default C2), the position table
`wpe` (--pos-rc, default C4; talk-session-001, measured) and the head as
its own coded tensor `lm_head` (--head-rc, default C4; the tie is a
training choice — see gpu_ptq_search.py for the head-class rationale).
Side tensors — all LayerNorms, all biases — are stored as kind `dyad`
(the exact dyadic each f32 is, lossless); permutations / the had4 flag as
kind `i32`. Nothing in the artifact is fp32. Attention math itself is
fp32 torch in the companion eval — declared in the container's mandatory
attention record; the multiplier-free claim covers nothing here (PTQ
quality artifact, not a datapath).

Usage:
  python convert_gpt2.py --out DIR [--rate-class C2] [--model gpt2]
ETA: ~10-20 min on M3 CPU at C2 (85M coded params, exact-objective
batched encoder).
"""
import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from fspec3.conformance import AttnTreatment          # noqa: E402
from fspec3.container import write_container          # noqa: E402
from fspec3.fastenc import encode_tensor, decode_tensor  # noqa: E402

ATTN = AttnTreatment(
    "fp32", "fp32", "fp32", False,
    "PTQ artifact: attention/matmul MATH is fp32 torch in eval; matmul "
    "WEIGHTS + wte/wpe/lm_head coded; norms/biases exact dyad; container "
    "fsc 2, no fp32")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rate-class", default="C2")
    ap.add_argument("--embed-rc", default="C2", help="token table wte class")
    ap.add_argument("--pos-rc", default="C4", help="position table wpe class")
    ap.add_argument("--head-rc", default="C4",
                    help="lm_head class (own coded tensor; untied from wte)")
    ap.add_argument("--model", default="gpt2")
    ap.add_argument("--perm-search", type=int, default=0,
                    help="p2p recipes: try K random stratum-respecting "
                    "shuffles after pruning, keep the one with least "
                    "healing to do (sampled masked-argmin cost); greedy "
                    "packing competes as candidate 0")
    ap.add_argument("--target-bits", type=float, default=7.6,
                    help="p2p-flex: target mean bits/chunk for the "
                    "flexible 1-/2-/4-support RD allocation (entropy "
                    "accounting; serialized fixed-width unchanged)")
    ap.add_argument("--calib", help="calib_gpt2.py npz (recipes beyond "
                    "plain nearest)")
    ap.add_argument("--shuffle", default="none",
                    choices=["none", "actmag", "rand", "had4", "bimodal"],
                    help="chunk-assignment axis (gold-pipeline open "
                    "item: regime re-test at real scale). actmag: sort "
                    "input dims by calibrated E[x^2] before chunking; "
                    "rand: random permutation control (seeded); had4: "
                    "per-chunk 4-point Hadamard rotation (orthogonal, "
                    "adds/shifts only on a datapath). All exactness-"
                    "preserving; eval inverts. actmag/had4 need --calib.")
    ap.add_argument("--recipe", default="nearest",
                    choices=["nearest", "actw", "gptq", "gptq-actw",
                             "gptq-prune2", "p2p", "p2p-flex"],
                    help="nearest: unweighted exact argmin; actw: "
                    "activation-weighted diagonal objective; gptq: "
                    "chunk-adapted GPTQ with Hessian error propagation; "
                    "gptq-prune2: + gold-recipe prune-to-support "
                    "(2-live per chunk, SparseGPT-fused)")
    args = ap.parse_args()
    calib = np.load(args.calib) if args.calib else None
    if args.recipe != "nearest":
        assert calib is not None, f"--recipe {args.recipe} needs --calib"

    import torch
    from transformers import GPT2LMHeadModel
    model = GPT2LMHeadModel.from_pretrained(args.model)
    model.eval()
    tr = model.transformer

    coded, fp = {}, {}
    # embedding tables + head: CODED tensors (fsc 2 stores no fp32). Plain
    # argmin, e searched — embedding rows have no activations to weight by.
    for key, W, rc in (("wte", tr.wte.weight, args.embed_rc),
                       ("wpe", tr.wpe.weight, args.pos_rc),
                       ("lm_head", model.lm_head.weight, args.head_rc)):
        rows = encode_tensor(W.detach().numpy().astype(np.float64), rc)
        coded[key] = (rows, rc, 0)
        print(f"{key} coded at {rc}", flush=True)
    fp["ln_f.weight"] = tr.ln_f.weight.detach().numpy()
    fp["ln_f.bias"] = tr.ln_f.bias.detach().numpy()

    mats = []
    for i, blk in enumerate(tr.h):
        for tag, mod in (("attn.c_attn", blk.attn.c_attn),
                         ("attn.c_proj", blk.attn.c_proj),
                         ("mlp.c_fc", blk.mlp.c_fc),
                         ("mlp.c_proj", blk.mlp.c_proj)):
            mats.append((f"h.{i}.{tag}", mod))
        for tag, t in (("ln_1.weight", blk.ln_1.weight),
                       ("ln_1.bias", blk.ln_1.bias),
                       ("ln_2.weight", blk.ln_2.weight),
                       ("ln_2.bias", blk.ln_2.bias)):
            fp[f"h.{i}.{tag}"] = t.detach().numpy()

    t0 = time.time()
    total_params = 0
    total_err = 0.0
    total_ref = 0.0
    perms = {}
    for n, (name, mod) in enumerate(mats):
        W = mod.weight.detach().numpy().T.astype(np.float64)  # (out, in)
        fp[f"{name}.bias"] = mod.bias.detach().numpy()
        if args.shuffle == "actmag":
            assert calib is not None, "--shuffle actmag needs --calib"
            perm = np.argsort(-calib[f"{name}.act_sq"], kind="stable")
            perms[name] = perm
            W = W[:, perm]
        elif args.shuffle == "rand":
            perm = np.random.default_rng(0xC4).permutation(W.shape[1])
            perms[name] = perm
            W = W[:, perm]
        elif args.shuffle == "bimodal":
            # permutation matched to prune-2: chunk = 2 high-saliency
            # keeps + 2 low-saliency prunes, so pruned mass hits its
            # lower bound (sum of the 2n globally smallest columns);
            # keeps/prunes each magnitude-sorted so pairs share octaves
            assert calib is not None, "--shuffle bimodal needs --calib"
            s = calib[f"{name}.act_sq"] * (W ** 2).sum(axis=0)
            order = np.argsort(-s, kind="stable")
            half = W.shape[1] // 2
            keeps, prunes = order[:half], order[half:]
            perm = np.empty(W.shape[1], dtype=np.int64)
            perm[0::4] = keeps[0::2]
            perm[1::4] = keeps[1::2]
            perm[2::4] = prunes[0::2]
            perm[3::4] = prunes[1::2]
            perms[name] = perm
            W = W[:, perm]
        elif args.shuffle == "had4":
            # x' = H x per 4-chunk (H = H4/2 orthogonal): encode W H^T,
            # serve (decoded) H — exact; on a datapath H is adds+shift
            H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1],
                           [1, 1, -1, -1], [1, -1, -1, 1]]) / 2.0
            nb = W.shape[1] // 4
            W = (W.reshape(-1, nb, 4) @ H4.T).reshape(W.shape)
            fp[f"{name}.had4"] = np.ones(1, np.int32)     # flag, kind i32
        nchunks = W.shape[1] // 4
        row_block = max(1, 8192 // nchunks)
        asq_full = calib[f"{name}.act_sq"] if calib is not None else None
        if name in perms:
            asq_full = asq_full[perms[name]]
        elif args.shuffle == "had4" and asq_full is not None:
            # rotated activations: E[x'^2] = diag(H Sigma H^T) per block
            H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1],
                           [1, 1, -1, -1], [1, -1, -1, 1]]) / 2.0
            Hc = calib[f"{name}.H"].astype(np.float64)
            out_sq = np.empty_like(asq_full)
            for b in range(W.shape[1] // 4):
                s = slice(4 * b, 4 * b + 4)
                out_sq[s] = np.diag(H4 @ Hc[s, s] @ H4.T)
            asq_full = out_sq
        if args.recipe == "nearest":
            rows = encode_tensor(W, args.rate_class, row_block=row_block)
        elif args.recipe == "actw":
            rows = encode_tensor(W, args.rate_class,
                                 e_search=range(-3, 2), act_sq=asq_full)
        elif args.recipe in ("p2p", "p2p-flex"):
            # prune FIRST (feedback), THEN permute to pack survivors,
            # then quantize — hard 2-sparse stratum (p2p) or flexible
            # 1-/2-/4-support RD allocation (p2p-flex, golden order +
            # David's flexible-strata extension)
            from fspec3.fastenc import _codebook
            from fspec3.gptq import (encode_tensor_gptq, hessian_inverse,
                                     prune_then_permute, support_bits)
            assert args.shuffle == "none", "p2p owns its permutation"
            Hinv0 = hessian_inverse(calib[f"{name}.H"])
            Wp0, gperm, keepm = prune_then_permute(W, Hinv0, asq_full)
            if args.perm_search > 0:
                from fspec3.gptq import permute_search
                inv = np.empty_like(gperm)
                inv[gperm] = np.arange(len(gperm))
                Wu, keep_u = Wp0[:, inv], keepm[:, inv]
                perm, sc = permute_search(Wu, keep_u, asq_full,
                                          args.rate_class,
                                          K=args.perm_search,
                                          greedy_perm=gperm)
                Wp = Wu[:, perm]
                print(f"    perm-search: best {min(sc):.4g} vs "
                      f"greedy {sc[0]:.4g} over {len(sc)} candidates")
            else:
                Wp, perm = Wp0, gperm
            perms[name] = perm
            asq_p = asq_full[perm]
            Hinv_p = hessian_inverse(
                calib[f"{name}.H"][np.ix_(perm, perm)])
            pre = encode_tensor(Wp, args.rate_class,
                                e_search=range(-3, 2), act_sq=asq_p)
            e_rows = [r.e for r in pre]
            if args.recipe == "p2p":
                rows = encode_tensor_gptq(Wp, args.rate_class, Hinv_p,
                                          e_rows, prune_live=2,
                                          act_sq=asq_p)
            else:
                vals, _, n2c, _ = _codebook(args.rate_class, 0)
                sub = Wp[:256] / (2.0 ** np.median(e_rows))
                zc = sub.reshape(-1, 4)
                cb = support_bits(args.rate_class, 0,
                                  n2c[None, :] - 2.0 * (zc @ vals.T))
                # calibrate lambda to the target mean bits/chunk on the
                # sample, then run the full sequential pass once
                med = float(np.median(np.abs(asq_p)))
                lam_grid = [0.0] + [med * 10.0 ** g
                                    for g in range(-7, -1)]
                best_lam = 0.0
                for lam in lam_grid:
                    idx = np.argmin(
                        n2c[None, :] - 2.0 * (zc @ vals.T)
                        + lam * cb[None, :], axis=1)
                    if cb[idx].mean() <= args.target_bits:
                        best_lam = lam
                        break
                rows = encode_tensor_gptq(Wp, args.rate_class, Hinv_p,
                                          e_rows, act_sq=asq_p,
                                          rd_lambda=best_lam,
                                          code_bits=cb)
            fp[f"{name}.perm"] = perm.astype(np.int32)      # kind i32
            W = Wp   # rel-mse report is vs pruned target, noted
        else:  # gptq / gptq-actw / gptq-prune2
            from fspec3.gptq import encode_tensor_gptq, hessian_inverse
            pre = encode_tensor(W, args.rate_class,
                                e_search=range(-3, 2), act_sq=asq_full)
            e_rows = [r.e for r in pre]
            H = calib[f"{name}.H"]
            if name in perms:
                H = H[np.ix_(perms[name], perms[name])]
            Hinv = hessian_inverse(H)
            live = 2 if args.recipe == "gptq-prune2" else None
            asq = asq_full \
                if args.recipe in ("gptq-actw", "gptq-prune2") else None
            rows = encode_tensor_gptq(W, args.rate_class, Hinv, e_rows,
                                      prune_live=live, act_sq=asq)
        coded[name] = (rows, args.rate_class, 0)
        if name in perms:
            fp[f"{name}.perm"] = perms[name].astype(np.int32)   # kind i32
        dec = decode_tensor(rows, args.rate_class)
        err = float(((dec - W) ** 2).sum())
        ref = float((W ** 2).sum())
        total_err += err
        total_ref += ref
        total_params += W.size
        print(f"[{n+1}/{len(mats)}] {name} {W.shape} "
              f"rel-mse={err/ref:.3e} ({time.time()-t0:.0f}s)",
              flush=True)

    from fspec3 import provenance as _pv
    repo = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
    prov = _pv.collect(repo, "tools/ptq/convert_gpt2.py",
                       {k: v for k, v in vars(args).items() if k != "out"},
                       model=args.model)
    # fsc 2: floats in `fp` -> exact dyad (lossless), ints -> i32; no fp32
    write_container(args.out, coded, fp, attn=ATTN, provenance=prov)
    dt = time.time() - t0
    sbytes = sum(os.path.getsize(os.path.join(args.out, "streams", f))
                 for f in os.listdir(os.path.join(args.out, "streams")))
    print(f"done: {len(mats)} coded tensors, {total_params/1e6:.1f}M "
          f"coded params, overall rel-mse={total_err/total_ref:.3e}, "
          f"streams {sbytes/1e6:.1f} MB "
          f"({8*sbytes/total_params:.2f} bits/weight serialized), "
          f"{dt:.0f}s")


if __name__ == "__main__":
    main()

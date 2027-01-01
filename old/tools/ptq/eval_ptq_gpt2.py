#!/usr/bin/env python3
"""PTQ quality eval: gpt2-124M, wikitext-2-raw TEST split, mean nll per
predicted token over non-overlapping 512-token windows, fp32 CPU torch.

Both the fp reference and the quantized model run in one process on the
same windows, so the delta is exact. Result tuple per the reporting
rules: (fs3-3.1, ptq-fastenc, <class> weight-matmuls-only, gpt2-124M,
M3-CPU, measured). Attention treatment comes from the container's
mandatory declaration and is printed with the result.

Usage: python eval_ptq_gpt2.py --container DIR [--tokens 16384]
"""
import argparse
import glob
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from fspec3.container import read_container           # noqa: E402
from fspec3.fastenc import decode_tensor_mixed        # noqa: E402

WT2 = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/"
    "*/wikitext-2-raw-v1/test-00000-of-00001.parquet"))


def nll(model, ids, ctx):
    import torch
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - ctx, ctx):
            w = torch.tensor(ids[i:i + ctx])[None]
            out = model(w, labels=w)
            ntok = ctx - 1
            tot += float(out.loss) * ntok
            n += ntok
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--model", default="gpt2")
    args = ap.parse_args()

    import pyarrow.parquet as pq
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    text = "\n\n".join(
        t for t in pq.read_table(WT2[0]).column("text").to_pylist()
        if t.strip())
    tok = GPT2TokenizerFast.from_pretrained(args.model)
    ids = tok(text).input_ids[:args.tokens]
    print(f"eval: wikitext-2-raw test, {len(ids)} tokens, "
          f"ctx {args.ctx}, non-overlapping")

    model = GPT2LMHeadModel.from_pretrained(args.model)
    model.eval()
    base = nll(model, ids, args.ctx)
    print(f"fp32 reference nll/tok = {base:.4f}   [measured]")

    coded, fp, attn = read_container(args.container)
    print("container attn:", attn.describe())
    sbytes = 0
    nparams = 0
    if "lm_head" in coded and model.lm_head.weight.data_ptr() == \
            model.transformer.wte.weight.data_ptr():
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())
    for name, (rows, rc_name, menu) in coded.items():
        W = decode_tensor_mixed(rows, rc_name, menu)
        if f"{name}.perm" in fp:      # column shuffle: inverse-permute
            perm = fp[f"{name}.perm"].astype(np.int64)
            Wu = np.empty_like(W)
            Wu[:, perm] = W
            W = Wu
        if f"{name}.had4" in fp:      # rotated encode: serve W' H
            H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1],
                           [1, 1, -1, -1], [1, -1, -1, 1]]) / 2.0
            nb = W.shape[1] // 4
            W = (W.reshape(-1, nb, 4) @ H4).reshape(W.shape)
        if name in ("wte", "wpe", "lm_head"):
            # fsc 2: embedding tables and the head are CODED tensors, stored
            # (rows, D) in model orientation — not Conv1D. An untied coded
            # head means the HF tie must be broken before wte is installed.
            if name == "lm_head":
                model.lm_head.weight = torch.nn.Parameter(
                    torch.tensor(W, dtype=torch.float32))
            else:
                getattr(model.transformer, name).weight.data = \
                    torch.tensor(W, dtype=torch.float32)
            nparams += W.size
            continue
        mod = model.transformer
        for part in name.split(".")[:-1]:
            mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
        mod = getattr(mod, name.split(".")[-1])
        assert tuple(mod.weight.shape) == (W.shape[1], W.shape[0])
        mod.weight.data = torch.tensor(W.T, dtype=torch.float32)
        nparams += W.size
    # fp sidecars that ARE model params (biases incl. centering
    # correction, layernorm weights/biases — dyadized in DYAD
    # containers) must be applied, not just the coded weights;
    # .perm/.had4/.gauge/.diag_e are decode helpers, consumed above.
    helper_suffixes = (".perm", ".had4", ".gauge", ".diag_e")
    for key, val in fp.items():
        if key.endswith(helper_suffixes):
            if key.endswith((".gauge", ".diag_e")):
                raise SystemExit(f"container carries {key}: this eval "
                                 "does not implement that transform")
            continue
        mod = model.transformer
        for part in key.split(".")[:-1]:
            mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
        param = getattr(mod, key.split(".")[-1])
        if not torch.is_tensor(param):     # bare module key (wte, wpe)
            param = param.weight
        assert tuple(param.shape) == val.shape, key
        param.data = torch.tensor(val, dtype=torch.float32)
    for f in glob.glob(os.path.join(args.container, "streams", "*.fs3")):
        sbytes += os.path.getsize(f)
    q = nll(model, ids, args.ctx)
    rc = next(iter(coded.values()))[1]
    print(f"quantized nll/tok = {q:.4f}   [measured]")
    print(f"delta = +{q - base:.4f} nats/tok")
    print(f"result tuple: (fs3-3.1, ptq-fastenc, {rc} "
          f"weight-matmuls-only + fp32-attn-math (declared), gpt2-124M "
          f"wikitext2-test nll ctx{args.ctx}, M3-CPU, measured); "
          f"{8*sbytes/nparams:.2f} bits/weight serialized over "
          f"{nparams/1e6:.1f}M coded params")


if __name__ == "__main__":
    main()

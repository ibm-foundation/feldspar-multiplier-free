#!/usr/bin/env python3
"""Calibration statistics for gpt2 PTQ: per-input-channel E[x^2] and
full H = X^T X for each of the 48 coded matmuls, from wikitext-2-raw
TRAIN tokens (never the test split the quality protocol uses).

Usage: python calib_gpt2.py --out calib.npz [--tokens 8192]
"""
import argparse
import glob
import os
import sys

import numpy as np

WT2_TRAIN = glob.glob(os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots/"
    "*/wikitext-2-raw-v1/train-00000-of-00001.parquet"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--tokens", type=int, default=8192)
    ap.add_argument("--ctx", type=int, default=512)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    text = "\n\n".join(
        t for t in pq.read_table(WT2_TRAIN[0]).column("text").to_pylist()
        if t.strip())
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = tok(text).input_ids[:args.tokens]
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    stats = {}

    def hook(name):
        def fn(mod, inp, out):
            x = inp[0].detach().reshape(-1, inp[0].shape[-1]).numpy()
            x = x.astype(np.float64)
            if name not in stats:
                C = x.shape[1]
                stats[name] = [np.zeros(C), np.zeros((C, C)), 0]
            s = stats[name]
            s[0] += (x * x).sum(0)
            s[1] += x.T @ x
            s[2] += x.shape[0]
        return fn

    handles = []
    for i, blk in enumerate(model.transformer.h):
        for tag, mod in (("attn.c_attn", blk.attn.c_attn),
                         ("attn.c_proj", blk.attn.c_proj),
                         ("mlp.c_fc", blk.mlp.c_fc),
                         ("mlp.c_proj", blk.mlp.c_proj)):
            handles.append(mod.register_forward_hook(hook(f"h.{i}.{tag}")))

    with torch.no_grad():
        for i in range(0, len(ids) - args.ctx, args.ctx):
            model(torch.tensor(ids[i:i + args.ctx])[None])
    for h in handles:
        h.remove()

    out = {}
    for name, (sq, H, ntok) in stats.items():
        out[f"{name}.act_sq"] = (sq / ntok).astype(np.float32)
        out[f"{name}.H"] = (H / ntok).astype(np.float32)
    np.savez_compressed(args.out, **out)
    print(f"wrote {args.out}: {len(stats)} modules, "
          f"{next(iter(stats.values()))[2]} calibration rows "
          f"({args.tokens} tokens, wikitext-2-raw TRAIN)")


if __name__ == "__main__":
    main()

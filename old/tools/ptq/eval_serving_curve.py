#!/usr/bin/env python3
"""Experiment spec-v3-positional-001: the full PTQ serving-curve table
in one process — direct C0/C1/C2 encodes, truncation-served C2 at
drop=1/2 with and without the centroid term, weight-space MSEs, and
wikitext-2 nll for every variant on identical windows.

Usage:
  python eval_serving_curve.py --c2 DIR --c1 DIR --c0 DIR
Protocol identical to eval_ptq_gpt2.py (leaderboard D).
"""
import argparse
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from fspec3.container import read_container           # noqa: E402
from fspec3.fastenc import decode_tensor              # noqa: E402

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
            tot += float(out.loss) * (ctx - 1)
            n += ctx - 1
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--c2", required=True)
    ap.add_argument("--c1", required=True)
    ap.add_argument("--c0", required=True)
    ap.add_argument("--tokens", type=int, default=16384)
    ap.add_argument("--ctx", type=int, default=512)
    args = ap.parse_args()

    import pyarrow.parquet as pq
    import torch
    from transformers import GPT2LMHeadModel, GPT2TokenizerFast

    text = "\n\n".join(
        t for t in pq.read_table(WT2[0]).column("text").to_pylist()
        if t.strip())
    tok = GPT2TokenizerFast.from_pretrained("gpt2")
    ids = tok(text).input_ids[:args.tokens]
    model = GPT2LMHeadModel.from_pretrained("gpt2")
    model.eval()

    fp_weights = {}
    containers = {"C2": read_container(args.c2),
                  "C1": read_container(args.c1),
                  "C0": read_container(args.c0)}

    def modules(names):
        for name in names:
            mod = model.transformer
            for part in name.split(".")[:-1]:
                mod = mod[int(part)] if part.isdigit() \
                    else getattr(mod, part)
            yield name, getattr(mod, name.split(".")[-1])

    cnames = list(containers["C2"][0].keys())
    for name, mod in modules(cnames):
        fp_weights[name] = mod.weight.data.clone()

    def apply(variant):
        """variant: (container key, drop, centroid). Returns weight MSE
        stats and patches the model."""
        ckey, drop, cent = variant
        coded, _, _ = containers[ckey]
        err = ref = 0.0
        for name, mod in modules(cnames):
            rows, rc_name, menu = coded[name]
            W = decode_tensor(rows, rc_name, menu, drop=drop,
                              centroid=cent)
            fpW = fp_weights[name].numpy().T.astype(np.float64)
            err += float(((W - fpW) ** 2).sum())
            ref += float((fpW ** 2).sum())
            mod.weight.data = torch.tensor(W.T, dtype=torch.float32)
        return err / ref

    def restore():
        for name, mod in modules(cnames):
            mod.weight.data = fp_weights[name].clone()

    base = nll(model, ids, args.ctx)
    print(f"fp32 reference nll/tok = {base:.4f}   [measured]")
    print(f"{'variant':34s} {'rel-wMSE':>10s} {'wMSE dB vs':>11s} "
          f"{'nll':>8s} {'dnll':>8s}")

    variants = [
        ("direct C2", ("C2", 0, False), None),
        ("direct C1", ("C1", 0, False), None),
        ("direct C0", ("C0", 0, False), None),
        ("C2 served drop=1 (C1-rate)", ("C2", 1, False), "direct C1"),
        ("C2 served drop=1 + centroid", ("C2", 1, True), "direct C1"),
        ("C2 served drop=2 (C0-rate)", ("C2", 2, False), "direct C0"),
        ("C2 served drop=2 + centroid", ("C2", 2, True), "direct C0"),
    ]
    wmse = {}
    for label, v, comp in variants:
        m = apply(v)
        wmse[label] = m
        q = nll(model, ids, args.ctx)
        db = (f"{10*math.log10(m/wmse[comp]):+7.2f}dB" if comp
              else "     ref")
        print(f"{label:34s} {m:10.3e} {db:>11s} {q:8.4f} "
              f"{q-base:+8.4f}   [measured]")
        restore()


if __name__ == "__main__":
    main()

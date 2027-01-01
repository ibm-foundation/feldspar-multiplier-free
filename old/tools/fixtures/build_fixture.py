#!/usr/bin/env python3
"""Build a wikitext-2 token fixture for a given tokenizer (same protocol
as every eval on the leaderboard: TEST eval 16384 tokens; TRAIN calib
65536 tokens = 128 x 512 sequences (audit fix 2, was 8192/16 seqs — too few
for a 1536-wide Hessian); plus the full TRAIN stream for QAT). Run on the cluster,
not the laptop.  Usage: build_fixture.py <hf-model-id> <out.npz>"""
import sys
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

model, out = sys.argv[1], sys.argv[2]
tok = AutoTokenizer.from_pretrained(model)
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
def txt(split):
    return "\n\n".join(t for t in ds[split]["text"] if t.strip())
train = tok(txt("train")).input_ids
test = tok(txt("test")).input_ids
# audit fix 15: calibration sequences STRIDED across the train split (128
# windows of 512 spread evenly), not the first 65536 tokens (which are a
# handful of long articles). Deterministic, no overlap with test.
n_win, ctx = 128, 512
stride = (len(train) - ctx) // n_win
calib = np.concatenate([np.array(train[i*stride:i*stride+ctx], dtype=np.int32) for i in range(n_win)])
np.savez(out, calib=calib,
         eval=np.array(test[:16384], dtype=np.int32),
         train=np.array(train, dtype=np.int32))
print(f"{model}: calib {len(calib)} (128 strided seqs), eval 16384, train {len(train)} -> {out}")

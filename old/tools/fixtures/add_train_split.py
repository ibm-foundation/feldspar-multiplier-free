#!/usr/bin/env python3
"""Add the wikitext-2 TRAIN stream to an existing fixture WITHOUT touching its
calib/eval slices (every leaderboard number depends on `eval` being
byte-identical). Writes <out.npz> with the original calib + eval and a new
`train` key. Asserts the original eval equals the tokenizer's test prefix
(same tokenizer/protocol) before writing. Cluster, not laptop.

  add_train_split.py <hf-model-id> <in.npz> <out.npz>
"""
import sys
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

model, inp, out = sys.argv[1], sys.argv[2], sys.argv[3]
d = np.load(inp)
# offline: load the tokenizer from the LOCAL snapshot dir when given (repo-id
# resolution hits the Hub API even with the files cached)
import os, glob
tok_src = model
hf_home = os.environ.get("HF_HOME")
if hf_home:
    snaps = glob.glob(os.path.join(hf_home, "hub", "models--" + model.replace("/", "--"), "snapshots", "*"))
    if snaps:
        tok_src = snaps[0]
tok = AutoTokenizer.from_pretrained(tok_src)
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
def txt(split):
    return "\n\n".join(t for t in ds[split]["text"] if t.strip())
test = np.array(tok(txt("test")).input_ids[:16384], dtype=np.int32)
assert np.array_equal(test, d["eval"]), "eval slice does not reproduce — tokenizer/protocol mismatch; refusing"
train = np.array(tok(txt("train")).input_ids, dtype=np.int32)
np.savez(out, calib=d["calib"], eval=d["eval"], train=train)
print(f"{model}: calib {len(d['calib'])} (unchanged), eval 16384 (byte-identical, verified), train {len(train)} -> {out}")

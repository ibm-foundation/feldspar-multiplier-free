#!/usr/bin/env python3
"""Add a HELD-OUT eval slice to a fixture: wikitext-2 TEST tokens AFTER the
16384 the standard protocol uses. Needed because the exact gate (rate walk,
reseed, settle) accepts/rejects on the same 31x512 windows we report — with
~100+ gated decisions that is mild selection pressure on the eval set, so the
reported gain is an upper bound. Scoring the final artifact on `eval_holdout`
(never used by any gate) gives the honest number.

Preserves calib/eval/train byte-identically; only ADDS `eval_holdout`.

  add_holdout_slice.py <hf-model-id> <in.npz> <out.npz> [n_tokens=16384]
"""
import os, glob, sys
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

model, inp, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
d = np.load(inp)
tok_src = model
hf_home = os.environ.get("HF_HOME")
if hf_home:
    snaps = glob.glob(os.path.join(hf_home, "hub", "models--" + model.replace("/", "--"), "snapshots", "*"))
    if snaps:
        tok_src = snaps[0]
tok = AutoTokenizer.from_pretrained(tok_src)
ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1")
test = tok("\n\n".join(t for t in ds["test"]["text"] if t.strip())).input_ids
assert np.array_equal(np.array(test[:16384], dtype=np.int32), d["eval"]), \
    "eval prefix does not reproduce — tokenizer/protocol mismatch; refusing"
hold = np.array(test[16384:16384 + n], dtype=np.int32)
assert len(hold) >= 512 * 8, f"only {len(hold)} held-out tokens available ({len(hold)//512} windows)"
keep = {k: d[k] for k in d.files}
keep["eval_holdout"] = hold
np.savez(out, **keep)
print(f"{model}: kept {sorted(d.files)} byte-identical; + eval_holdout {len(hold)} tokens "
      f"({len(hold)//512} windows of 512, disjoint from the gate) -> {out}")

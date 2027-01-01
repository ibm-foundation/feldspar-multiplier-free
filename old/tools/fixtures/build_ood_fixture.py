#!/usr/bin/env python3
"""Build an OUT-OF-DOMAIN eval fixture from the repository's own source text
(C / Rust / Python source + the spec LaTeX) — deterministic, offline, and as
unlike Wikipedia prose as anything available on disk.

Why: the settle trains on wikitext-2 train and is scored on wikitext-2 test.
That shows sample generalization, NOT domain generalization — a settle that
learned "this is wikitext" would look identical. Scoring the settled and
unsettled artifacts on this corpus (against its OWN fp reference) separates
error compensation from domain adaptation.

  build_ood_fixture.py <hf-model-id> <repo-root> <out.npz> [n_tokens=16384]
"""
import os, glob, sys
import numpy as np
from transformers import AutoTokenizer

model, root, out = sys.argv[1], sys.argv[2], sys.argv[3]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 16384
tok_src = model
hf_home = os.environ.get("HF_HOME")
if hf_home:
    snaps = glob.glob(os.path.join(hf_home, "hub", "models--" + model.replace("/", "--"), "snapshots", "*"))
    if snaps:
        tok_src = snaps[0]
tok = AutoTokenizer.from_pretrained(tok_src)

pats = ["runtime/**/*.c", "runtime/**/*.h", "runtime/**/*.rs",
        "reference/v3/fspec3/*.py", "tools/**/*.py", "spec/*.tex"]
files = sorted({p for pat in pats for p in glob.glob(os.path.join(root, pat), recursive=True)})
assert files, "no source files found"
buf, ntok = [], 0
used = 0
for p in files:
    try:
        t = open(p, encoding="utf-8", errors="ignore").read()
    except Exception:
        continue
    if len(t.strip()) < 200:
        continue
    buf.append(t); used += 1
    ntok += len(t) // 3                      # rough char->token estimate
    if ntok > n * 2:
        break
ids = tok("\n\n".join(buf)).input_ids
assert len(ids) >= n, f"only {len(ids)} tokens from {used} files"
ev = np.array(ids[:n], dtype=np.int32)
np.savez(out, eval_ood=ev)
print(f"{model}: OOD fixture from {used} repo source files -> eval_ood {len(ev)} tokens "
      f"({len(ev)//512} windows of 512) -> {out}")

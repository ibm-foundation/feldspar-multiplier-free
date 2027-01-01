"""Score exact-profile containers on the gate slice AND the repo-source
OOD slice (deep-qat 003: the domain-generalization gate on the QAT gains).

QAT trains on wikitext-train and evals on wikitext — the 2026-08-19
settling episode proved that pattern can flatter: gains that are domain
adaptation evaporate (or invert) out of domain. Every QAT artifact is
therefore scored here on BOTH slices before any number is quoted:

  gate — the harness eval slice (token_ids_mup_train.npz "eval",
         16384 tokens, fp32 ref 2.3071). Doubles as the PROTOCOL CHECK:
         the score must reproduce the artifact's in-job number at ~4dp,
         or the OOD number is not trusted (and is labelled so).
  ood  — repo-source out-of-domain (token_ids_mup_ood.npz
         "eval_ood", 31x512, fp32 ref 2.4394; build_ood_fixture.py).

Evals through the float64 profile mirror (ProfileTorch.from_container:
streaming decode, the measured 1.9e-14 mirror). Window weighting copies
the QAT harness exactly (sum nll*CTX / sum CTX).

Env: SC_CONTAINERS (colon-separated container paths or globs),
SC_REPO. 1 GPU; ~55 min per container (parse-dominated).
"""
import glob as _glob
import os
import sys
import time

import numpy as np
import torch

REPO = os.environ.get("SC_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
sys.path.insert(0, os.path.join(REPO, "tools", "exact"))
from profile_torch import ProfileTorch          # noqa: E402

CTX = 512
DEV = "cuda"
FP = {"gate": 2.3071, "ood": 2.4394}

_gate = np.load(os.path.join(REPO, "tools", "fixtures", "token_ids_mup_train.npz"))
_ood = np.load(os.path.join(REPO, "tools", "fixtures", "token_ids_mup_ood.npz"))
SLICES = {"gate": _gate["eval"][:16384].astype(np.int64),
          "ood": _ood["eval_ood"][:31 * CTX].astype(np.int64)}


def score(mirror, params, side, ids):
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - CTX, CTX):
            seq = torch.tensor(ids[i:i + CTX], device=DEV)
            tot += float(mirror.nll(params, side, seq)) * CTX
            n += CTX
    return tot / n


paths = []
for pat in os.environ["SC_CONTAINERS"].split(":"):
    hits = sorted(_glob.glob(pat))
    assert hits, f"no container matches {pat}"
    paths.append(hits[-1])          # newest on ties (timestamped run dirs)

for path in paths:
    t0 = time.time()
    print(f"=== {path}", flush=True)
    mirror, params, side = ProfileTorch.from_container(path, device=DEV)
    for name, ids in SLICES.items():
        q = score(mirror, params, side, ids)
        print(f"  [{name}] nll/tok = {q:.4f}  delta-fp = {q - FP[name]:+.4f}  "
              f"(fp {FP[name]})", flush=True)
    del mirror, params, side
    torch.cuda.empty_cache()
    print(f"  ({time.time()-t0:.0f}s)", flush=True)
print("done", flush=True)

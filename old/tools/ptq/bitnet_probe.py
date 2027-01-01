"""VOID PROTOCOL — DO NOT RUN AS-IS (D13 diagnosis, 2026-09-05):
this probe substitutes raw-base-derived weights into a settled
free-descent ensemble (incumbent container embeds/head/sides), which
the identity test [job 1436494] proved damages quality (+0.97) with NO
codec involved. Any score it produces is not a codec verdict. Fair
version: mount the challenger encoder inside gpu_ptq_search.py so it
inherits settling. Kept for the record."""
"""BitNet-convention ternary probe (ternary-race 004, amended read):
the conventional-recipe bar that decides "earns its keep", and the
instrument that prices the codec's power-of-two scale restriction.

Recipe under test (the BitNet b1.58 convention, conversion setting):
per-row scale s = mean|w| over the row (continuous), ternarize
t = clip(round(w / s), -1, 1). Two variants evaluated:
  cont  — s as-is: INSTRUMENT ONLY (not serializable in the format;
          the upper bound of this recipe family)
  pow2  — s snapped to the nearest power of two: serializable as T1.
The cont-vs-pow2 gap prices the format's pow2 restriction; pow2 vs the
transplant arm (profT1, job 1100478) prices the record recipe's
threshold/argmin choices for ternary.

Protocol match with profT1: matmul weights = ternarized FOLDED fp
(folds read from the banked container's arch.json profile block and
applied to the fp32 checkpoint exactly as the converter does); embeds,
head and side tensors decoded from the same banked container (C2
embeds / C4 head — the deep-ladder protocol); eval through the float64
mirror on the gate slice (fp 2.3071) and the repo-source out-of-domain
slice (fp 2.4394). Attention datapath fp32 as declared everywhere in
this section — weights-only claim class.

Env: BP_CONTAINER (source for arch/embeds/head/sides; default prof4),
BP_REPO. 1 GPU; ~2 h (model load + 4 evals).
"""
import glob
import json
import os
import sys

import numpy as np
import torch

REPO = os.environ.get("BP_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
sys.path.insert(0, os.path.join(REPO, "tools", "exact"))
from profile_torch import ProfileTorch          # noqa: E402

CONT = os.environ.get("BP_CONTAINER",
    "/path/to/checkpoints/head-rate/example-org/dense-model/prof4/*.fsc")
CONT = sorted(glob.glob(CONT))[-1]
CTX = 512
DEV = "cuda"
FP = {"gate": 2.3071, "ood": 2.4394}

_gate = np.load(os.path.join(REPO, "tools", "fixtures", "token_ids_mup_train.npz"))
_ood = np.load(os.path.join(REPO, "tools", "fixtures", "token_ids_mup_ood.npz"))
SLICES = {"gate": _gate["eval"][:16384].astype(np.int64),
          "ood": _ood["eval_ood"][:31 * CTX].astype(np.int64)}

print(f"[probe] container basis: {CONT}", flush=True)
mirror, params, side = ProfileTorch.from_container(CONT, device=DEV)
# params now holds the CODED weights decoded (folds already inside them, as
# exported). For the probe we need the FOLDED FP weights: re-derive them from
# the fp32 checkpoint by applying the container's fold spec.
arch = json.load(open(os.path.join(CONT, "arch.json")))
folds = arch["profile"]["folds"]

from transformers import AutoModelForCausalLM   # noqa: E402
hf = AutoModelForCausalLM.from_pretrained("example-org/dense-model",
                                          dtype=torch.float32)
D = hf.config.hidden_size
FOLD_VAL = {"1/ln2": 1.0 / np.log(2.0), "ln2": float(np.log(2.0)),
            "sqrt(D)": float(np.sqrt(D))}


def fold_factor(key):
    for suffix, spec in folds.items():
        if key.endswith(suffix):
            if spec in FOLD_VAL:
                return FOLD_VAL[spec]
            if spec.startswith("residual_multiplier="):
                return float(spec.split("=")[1])
            if spec.startswith("1/logits_scaling"):
                return 1.0 / float(spec.split("=")[1])
    return 1.0


EMBED_KEYS = ("embed_tokens", "lm_head", "wte", "wpe")
matmul_names = [n for n in params if n not in EMBED_KEYS]
fp_folded = {}
for name in matmul_names:
    # locate the HF parameter for this coded tensor name
    obj = hf.model
    for part in name.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    w = obj.weight.detach().to(torch.float64)
    fp_folded[name] = w * fold_factor(name)
print(f"[probe] folded fp weights for {len(fp_folded)} matmul tensors", flush=True)


def ternarize(w, snap_pow2):
    s = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12)   # per-row absmean
    if snap_pow2:
        s = torch.pow(2.0, torch.round(torch.log2(s)))
    t = torch.clamp(torch.round(w / s), -1.0, 1.0)
    return t * s


def score(ids):
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - CTX, CTX):
            seq = torch.tensor(ids[i:i + CTX], device=DEV)
            tot += float(mirror.nll(params, side, seq)) * CTX
            n += CTX
    return tot / n


for variant, snap in (("cont", False), ("pow2", True)):
    for name in matmul_names:
        params[name] = ternarize(fp_folded[name].to(DEV), snap).to(params[name].dtype)
    for sl, ids in SLICES.items():
        q = score(ids)
        tag = "INSTRUMENT-ONLY (scale not serializable)" if variant == "cont" else "serializable-as-T1"
        print(f"RESULT bitnet-{variant} [{sl}] nll/tok = {q:.4f}  "
              f"delta-fp = {q - FP[sl]:+.4f}  ({tag})", flush=True)
print("done", flush=True)

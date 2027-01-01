"""VOID PROTOCOL — DO NOT RUN AS-IS (D13 diagnosis, 2026-09-05):
this probe substitutes raw-base-derived weights into a settled
free-descent ensemble (incumbent container embeds/head/sides), which
the identity test [job 1436494] proved damages quality (+0.97) with NO
codec involved. Any score it produces is not a codec verdict. Fair
version: mount the challenger encoder inside gpu_ptq_search.py so it
inherits settling. Kept for the record."""
"""Lattice scale-restriction probe (the BitNet lesson generalized to the
codec): what does the power-of-two row scale cost the Hurwitz classes?
Same folded weights and protocol basis as bitnet_probe.py; quantizer =
plain nearest-codeword at uniform C2, two scale variants:
  cont — per-row scale optimized continuously (Lloyd alternation:
         assign, then s = <w,q>/<q,q>, 3 rounds). INSTRUMENT ONLY.
  pow2 — the same init snapped to the nearest power of two, one
         assignment pass (the serializable convention).
Both variants use NO Hessian propagation and NO permutation search, so
the gap isolates the SCALE restriction, not the recipe.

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
from fspec3.fastenc import _codebook            # noqa: E402
_CVALS = torch.tensor(_codebook("C2", 0)[0], dtype=torch.float64)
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


VALS = None      # set on first use (moved to DEV)


def _assign(z):  # z: (R, n, 4) scaled chunks -> nearest C2 codeword values
    global VALS
    if VALS is None:
        VALS = _CVALS.to(z.device)
    n2 = (VALS * VALS).sum(1)
    R = z.shape[0]
    out = torch.empty_like(z)
    blk = max(1, (1 << 26) // max(1, z.shape[1] * VALS.shape[0]))
    for r0 in range(0, R, blk):
        cost = n2[None, None, :] - 2.0 * torch.einsum("rnc,kc->rnk", z[r0:r0+blk], VALS)
        out[r0:r0+blk] = VALS[cost.argmin(2)]
    return out


def ternarize(w, snap_pow2):   # name kept for the driver loop; this is C2 coding
    R, C = w.shape
    z = w.reshape(R, C // 4, 4)
    s = w.abs().mean(dim=1, keepdim=True).clamp_min(1e-12).reshape(R, 1, 1) * 2.0
    if snap_pow2:
        # BUDGET-MATCHED (snug review): projected Lloyd — same 3 rounds as
        # the continuous variant, scale snapped to pow2 after each rescale,
        # so the measured delta isolates continuous-vs-pow2 rather than
        # optimized-vs-unoptimized.
        s = torch.pow(2.0, torch.round(torch.log2(s)))
        for _ in range(3):
            q = _assign(z / s)
            num = (z * q).sum(dim=(1, 2), keepdim=True)
            den = (q * q).sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
            s = s * (num / den).clamp(0.25, 4.0)
            s = torch.pow(2.0, torch.round(torch.log2(s)))
        q = _assign(z / s) * s
        return q.reshape(R, C)
    for _ in range(3):                     # Lloyd: assign, then rescale
        q = _assign(z / s)
        num = (z * q).sum(dim=(1, 2), keepdim=True)
        den = (q * q).sum(dim=(1, 2), keepdim=True).clamp_min(1e-12)
        s = s * (num / den).clamp(0.25, 4.0)
    q = _assign(z / s) * s
    return q.reshape(R, C)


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
        tag = ("NOT STORABLE in the format - diagnostic ceiling (continuous scale)" if variant == "cont" else "storable (power-of-two scale)")
        print(f"RESULT c2scale-{variant} [{sl}] nll/tok = {q:.4f}  "
              f"delta-fp = {q - FP[sl]:+.4f}  ({tag})", flush=True)
print("done", flush=True)

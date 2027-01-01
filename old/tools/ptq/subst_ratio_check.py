"""The Tern-prescribed ratio check (004 owed item, now blocking TWO
probes): does the probe-side fold pipeline (HF fp32 x arch.json folds)
reproduce the container-decoded weights? Compares ONE tensor per fold
class: median/p05/p95 elementwise ratio decoded/folded (model frame).
Median ~1 everywhere = substitution frame is right and the impossible
probe scores need another cause; systematic offsets name the defect.
Env: SR_CONTAINER. 1 GPU, ~45 min (container load dominates)."""
import glob
import json
import os
import sys

import numpy as np
import torch

REPO = os.environ.get("SR_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
sys.path.insert(0, os.path.join(REPO, "tools", "exact"))
from profile_torch import ProfileTorch  # noqa: E402

CONT = sorted(glob.glob(os.environ.get(
    "SR_CONTAINER",
    "/path/to/checkpoints/head-rate/example-org/dense-model/rdprof19/*.fsc")))[-1]
mirror, params, side = ProfileTorch.from_container(CONT, device="cpu")
arch = json.load(open(os.path.join(CONT, "arch.json")))
folds = arch["profile"]["folds"]

from transformers import AutoModelForCausalLM  # noqa: E402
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


picks = {}
for name in params:
    for suf in ("q_proj", "up_proj", "o_proj", "down_proj", "gate_proj",
                "k_proj", "v_proj"):
        if name.endswith(suf) and suf not in picks:
            picks[suf] = name
for suf, name in sorted(picks.items()):
    obj = hf.model
    for part in name.split("."):
        obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
    w = obj.weight.detach().to(torch.float64) * fold_factor(name)
    dec = params[name].to(torch.float64)
    mask = w.abs() > 1e-6
    r = (dec[mask] / w[mask]).numpy()
    print(f"RATIO {suf} ({name}): median {np.median(r):+.4f}  "
          f"p05 {np.percentile(r, 5):+.4f}  p95 {np.percentile(r, 95):+.4f}  "
          f"fold={fold_factor(name):.4f}  |dec|med {float(dec.abs().median()):.4g} "
          f"|fold(w)|med {float(w.abs().median()):.4g}", flush=True)
print("done", flush=True)

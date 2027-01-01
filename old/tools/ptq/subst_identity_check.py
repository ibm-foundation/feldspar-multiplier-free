"""Identity-substitution probe: replace the mirror's container-decoded
matmul params with the probe-side folded HF fp32 weights, UNQUANTIZED
(no codec anywhere). Splits the two-probe mystery (bitnet +26, magtree
race +17.5): score ~= fp (gate 2.3071) => substitution protocol sound,
suspect the encoders; garbage => the protocol/frame itself is broken.
Env: SI_CONTAINER. 1 GPU, ~50 min (loads dominate)."""
import glob
import json
import os
import sys

import numpy as np
import torch

REPO = os.environ.get("SI_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
sys.path.insert(0, os.path.join(REPO, "tools", "exact"))
from profile_torch import ProfileTorch  # noqa: E402

CONT = sorted(glob.glob(os.environ.get(
    "SI_CONTAINER",
    "/path/to/checkpoints/head-rate/example-org/dense-model/rdprof19/*.fsc")))[-1]
CTX = 512
FP_GATE = 2.3071
ids = np.load(os.path.join(REPO, "tools", "fixtures",
                           "token_ids_mup_train.npz"))["eval"][:16384].astype(np.int64)

mirror, params, side = ProfileTorch.from_container(CONT, device="cuda")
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


EMBED_KEYS = ("embed_tokens", "lm_head", "wte", "wpe")
with torch.no_grad():
    for name in [n for n in params if n not in EMBED_KEYS]:
        obj = hf.model
        for part in name.split("."):
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        params[name] = (obj.weight.detach().to(torch.float32)
                        * fold_factor(name)).to("cuda", params[name].dtype)
del hf
torch.cuda.empty_cache()

tot, n = 0.0, 0
with torch.no_grad():
    for i in range(0, len(ids) - CTX, CTX):
        seq = torch.tensor(ids[i:i + CTX], device="cuda")
        tot += float(mirror.nll(params, side, seq)) * CTX
        n += CTX
q = tot / n
print(f"RESULT identity-subst [gate] nll/tok = {q:.4f}  delta-fp = "
      f"{q - FP_GATE:+.4f}  [path: mirror-score] (UNQUANTIZED folded HF "
      f"fp32 substituted for all matmul params; embeds/head/sides from "
      f"container — a clean protocol test, no codec anywhere)", flush=True)
print("done", flush=True)

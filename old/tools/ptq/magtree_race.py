"""VOID PROTOCOL — DO NOT RUN AS-IS (D13 diagnosis, 2026-09-05):
this probe substitutes raw-base-derived weights into a settled
free-descent ensemble (incumbent container embeds/head/sides), which
the identity test [job 1436494] proved damages quality (+0.97) with NO
codec involved. Any score it produces is not a codec verdict. Fair
version: mount the challenger encoder inside gpu_ptq_search.py so it
inherits settling. Kept for the record."""
"""A2 race arm for mag_field=tree (spec v4.10, ledger D13, campaign
006): tree-encode the 3B's folded fp matmul weights on GPU at a
serialized rate at-or-under the incumbent's, decode, and score through
the standard mirror protocol (gate + OOD; embeds/head/sides from the
incumbent banked container — the bitnet_probe protocol, so ONLY the
matmul storage format differs).

Rates are reported per the note's rule: directions / tree / scales
bpw separately, plus the incumbent target. Direction ball size is
auto-chosen so total <= target (conservative-fair matched bytes).

Env: MR_CONTAINER (incumbent .fsc; sides/embeds/head + arch folds),
MR_TARGET_BPW (default 2.211), MR_SCHEDULE (default "3,3,2,2"),
MR_REPO. 1 GPU; encoder is chunked torch matmul argmax + closed-loop
tree per tensor.
"""
import glob
import json
import os
import sys

import numpy as np
import torch

REPO = os.environ.get("MR_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
sys.path.insert(0, os.path.join(REPO, "tools", "exact"))
from profile_torch import ProfileTorch          # noqa: E402
from fspec3 import magtree                       # noqa: E402

CONT = sorted(glob.glob(os.environ.get(
    "MR_CONTAINER",
    "/path/to/checkpoints/head-rate/example-org/dense-model/rdprof19/*.fsc")))[-1]
TARGET = float(os.environ.get("MR_TARGET_BPW", "2.211"))
SCHEDULE = tuple(int(x) for x in os.environ.get("MR_SCHEDULE", "3,3,2,2").split(","))
CTX = 512
DEV = "cuda"
FP = {"gate": 2.3071, "ood": 2.4394}

_gate = np.load(os.path.join(REPO, "tools", "fixtures", "token_ids_mup_train.npz"))
_ood = np.load(os.path.join(REPO, "tools", "fixtures", "token_ids_mup_ood.npz"))
SLICES = {"gate": _gate["eval"][:16384].astype(np.int64),
          "ood": _ood["eval_ood"][:31 * CTX].astype(np.int64)}

print(f"[race] incumbent container: {CONT}  target {TARGET} bpw", flush=True)
mirror, params, side = ProfileTorch.from_container(CONT, device=DEV)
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


def pick_ball(target_dir_bits):
    """Largest Hurwitz ball whose index cost fits target_dir_bits."""
    best = None
    for M in (2, 3, 4, 5, 6, 8, 10, 12, 16, 22):
        pts = magtree.ball_points(M)
        bits = int(np.ceil(np.log2(len(pts))))
        if bits <= target_dir_bits:
            best = (M, pts, bits)
    return best


def tree_bpw(schedule, m):
    total, b, lvl = 0.0, 1, 0
    while b < m:
        nb = m // b
        if nb % 2 != 0:
            break
        k = 4 if nb % 4 == 0 else 2
        bits = schedule[min(lvl, len(schedule) - 1)]
        total += bits / (4 * b * k)
        b *= k
        lvl += 1
    return total


EMBED_KEYS = ("embed_tokens", "lm_head", "wte", "wpe")
matmul_names = [n for n in params if n not in EMBED_KEYS]

# rate plan: scales ~ 8 bits/row over row length; tree per schedule;
# directions get the remainder.
name0 = matmul_names[0]
n0 = params[name0].shape[1] if params[name0].dim() == 2 else 512
t_bpw = tree_bpw(SCHEDULE, max(n0 // 4, 1))
scale_bpw = 8.0 / 512.0
dir_bits = int((TARGET - t_bpw - scale_bpw) * 4)
M, ball_np, dbits = pick_ball(dir_bits)
# spend leftover budget on the node schedule, level-first (level-1 bit
# costs 1/16 bpw, level-2 1/64): matched-bytes should mean MATCHED
SCHEDULE = list(SCHEDULE)
_lvl_cost = [1.0 / 16, 1.0 / 64, 1.0 / 256, 1.0 / 1024]
while True:
    left = TARGET - (dbits / 4 + tree_bpw(tuple(SCHEDULE), max(n0 // 4, 1)) + scale_bpw)
    for li, cst in enumerate(_lvl_cost):
        if li < len(SCHEDULE) and left >= cst and SCHEDULE[li] < 8:
            SCHEDULE[li] += 1
            break
    else:
        break
SCHEDULE = tuple(SCHEDULE)
t_bpw = tree_bpw(SCHEDULE, max(n0 // 4, 1))
ball = torch.tensor(ball_np, dtype=torch.float32, device=DEV)
balln = ball / ball.norm(dim=-1, keepdim=True)
print(f"[race] plan: directions ball M={M} ({len(ball_np)} pts, {dbits} b/chunk "
      f"= {dbits/4:.3f} bpw) + tree {t_bpw:.3f} bpw + scales {scale_bpw:.3f} "
      f"= {dbits/4 + t_bpw + scale_bpw:.3f} bpw (target {TARGET})", flush=True)


def encode_tensor(w):
    """GPU tree encode of one folded fp tensor. Returns decoded weights
    and (r, m) chunk count for rate accounting."""
    r, n = w.shape
    m = n // 4
    C = w.reshape(r, m, 4)
    c = C.norm(dim=-1)
    # chunked direction argmax
    qidx = torch.empty(r, m, dtype=torch.long, device=DEV)
    step = max(1, (1 << 22) // len(ball_np))
    Cu = C / c.clamp_min(1e-30)[..., None]
    for i in range(0, r, step):
        qidx[i:i + step] = (Cu[i:i + step] @ balln.T).argmax(-1)
    q = ball[qidx] / 2.0
    qn = q.norm(dim=-1)
    mult = torch.ones(r, m, device=DEV)
    b, lvl = 1, 0
    while b < m:
        nb = m // b
        if nb % 2 != 0:
            break              # odd group count: tree terminates (root absorbs)
        k = 4 if nb % 4 == 0 else 2
        T = (c ** 2).reshape(r, nb, b).sum(-1).sqrt()
        R = ((qn * mult) ** 2).reshape(r, nb, b).sum(-1).sqrt().clamp_min(1e-30)
        tgt = (T / R).reshape(r, nb // k, k)
        tgtu = (tgt / tgt.norm(dim=-1, keepdim=True).clamp_min(1e-30)).reshape(-1, k)
        bits = SCHEDULE[min(lvl, len(SCHEDULE) - 1)]
        P, Pn = magtree.fit_codebook(tgtu[torch.randperm(len(tgtu))[:4096].cpu()]
                                     .cpu().numpy(), 2 ** bits, k)
        Pt = torch.tensor(P, dtype=torch.float32, device=DEV)
        Pnt = torch.tensor(Pn, dtype=torch.float32, device=DEV)
        idx = (tgtu @ Pnt.T).argmax(-1)
        mult = mult * Pt[idx].reshape(r, nb).repeat_interleave(b, dim=1)
        b *= k
        lvl += 1
    dec = q * mult[..., None]
    dn = dec.reshape(r, n).norm(dim=-1).clamp_min(1e-30)
    s = w.norm(dim=-1) / dn
    return (s[:, None, None] * dec).reshape(r, n)


with torch.no_grad():
    for i, name in enumerate(matmul_names):
        obj = hf.model
        for part in name.split("."):
            obj = obj[int(part)] if part.isdigit() else getattr(obj, part)
        w = (obj.weight.detach().to(torch.float32) * fold_factor(name)).to(DEV)
        params[name] = encode_tensor(w).to(params[name].dtype)
        if i % 25 == 0:
            print(f"[race] encoded {i}/{len(matmul_names)}", flush=True)
del hf
torch.cuda.empty_cache()


def score(ids):
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - CTX, CTX):
            seq = torch.tensor(ids[i:i + CTX], device=DEV)
            tot += float(mirror.nll(params, side, seq)) * CTX
            n += CTX
    return tot / n


for sl, ids in SLICES.items():
    q = score(ids)
    print(f"RESULT magtree-race [{sl}] nll/tok = {q:.4f}  delta-fp = "
          f"{q - FP[sl]:+.4f}  [path: mirror-score] "
          f"(directions {dbits/4:.3f} + tree {t_bpw:.3f} + scales "
          f"{scale_bpw:.3f} bpw, target {TARGET}; embeds/head/sides from "
          f"incumbent container)", flush=True)
print("done", flush=True)

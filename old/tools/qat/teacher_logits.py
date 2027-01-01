"""Precompute fp32-teacher soft targets for in-codec QAT distillation.

The KD recovery channel (ingest 2026-08-21 "pruning, support, and rate
allocation", item 4): every QAT arm distills from the UNQUANTIZED fp32
model so pruning damage and codebook damage recover through the same
channel. This job runs the plain HF fp32 forward (the teacher is a
training signal, not a conformance surface — declared) over an EXPLICIT
window schedule and stores per position the top-K teacher logits + the
full-vocab logsumexp, so the truncated teacher distribution is exactly
normalized (top-K mass exact, remainder lumped in one bucket).

The schedule replaces the harness's per-rank RNG batches: training rank r
at step s consumes global windows ((s-1)*WORLD + r)*BATCH + b, so any run
with WORLD*BATCH <= the layout used here replays the same data with or
without KD.

Output (dir TL_OUT): schedule.npy int64 [W] window starts;
topk_idx.npy int32 [W,511,K]; topk_val.npy fp16 [W,511,K];
logz.npy fp32 [W,511]; meta.json.
Env: TL_MODEL, TL_IDS (fixture), TL_OUT, TL_WINDOWS (default 40000),
TL_K (128), TL_BS (8), TL_SEED (777). 1 GPU, ~30-60 min compute.
"""
import json
import os
import sys
import time

import numpy as np
import torch

MODEL = os.environ.get("TL_MODEL", "example-org/dense-model")
REPO = os.environ.get("TL_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
IDS_NAME = os.environ.get("TL_IDS", "token_ids_mup_train.npz")
OUT = os.environ["TL_OUT"]
W = int(os.environ.get("TL_WINDOWS", "40000"))
K = int(os.environ.get("TL_K", "128"))
BS = int(os.environ.get("TL_BS", "8"))
SEED = int(os.environ.get("TL_SEED", "777"))
CTX = 512
DEV = "cuda"

ids_np = np.load(os.path.join(REPO, "tools", "fixtures", IDS_NAME))
TRAIN = ids_np["train"].astype(np.int64)

os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(SEED)
starts = rng.integers(0, len(TRAIN) - CTX - 1, size=W).astype(np.int64)
np.save(os.path.join(OUT, "schedule.npy"), starts)

idx_mm = np.lib.format.open_memmap(os.path.join(OUT, "topk_idx.npy"), mode="w+",
                                   dtype=np.int32, shape=(W, CTX - 1, K))
val_mm = np.lib.format.open_memmap(os.path.join(OUT, "topk_val.npy"), mode="w+",
                                   dtype=np.float16, shape=(W, CTX - 1, K))
logz_mm = np.lib.format.open_memmap(os.path.join(OUT, "logz.npy"), mode="w+",
                                    dtype=np.float32, shape=(W, CTX - 1))

from transformers import AutoModelForCausalLM  # noqa: E402
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).to(DEV)
model.eval()

t0 = time.time()
with torch.no_grad():
    for w0 in range(0, W, BS):
        wb = starts[w0:w0 + BS]
        ids = torch.tensor(np.stack([TRAIN[s:s + CTX] for s in wb]), device=DEV)
        lg = model(ids[:, :-1]).logits.float()          # [B, 511, V]: position t predicts token t+1
        logz = torch.logsumexp(lg, dim=-1)
        tv, ti = torch.topk(lg, K, dim=-1)
        b = len(wb)
        idx_mm[w0:w0 + b] = ti.cpu().numpy().astype(np.int32)
        val_mm[w0:w0 + b] = tv.cpu().numpy().astype(np.float16)
        logz_mm[w0:w0 + b] = logz.cpu().numpy().astype(np.float32)
        if (w0 // BS) % 200 == 0:
            done = w0 + b
            r = done / max(1e-9, time.time() - t0)
            print(f"[teacher] {done}/{W} windows  {r:.1f} w/s  eta {int((W-done)/max(r,1e-9))}s", flush=True)

for m in (idx_mm, val_mm, logz_mm):
    m.flush()
json.dump({"model": MODEL, "ids": IDS_NAME, "windows": W, "k": K, "ctx": CTX,
           "seed": SEED, "note": "teacher = plain HF fp32 forward (training signal, "
           "not a conformance surface); topk exact-normalized via full-vocab logz"},
          open(os.path.join(OUT, "meta.json"), "w"), indent=1)
print(f"[teacher] done: {W} windows, K={K}, {time.time()-t0:.0f}s -> {OUT}", flush=True)

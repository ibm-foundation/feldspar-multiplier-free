#!/usr/bin/env python3
"""006 — independent verification of a serialized mup fsc container.

Reads the container BACK FROM DISK (no state carried over from the run
that produced it), rebuilds the model from the decoded streams + side
tensors, and re-evaluates nll on the same fixture. The printed number
must equal the producing job's `quantized nll/tok` exactly at 4dp;
anything else is a serialization defect.

FORMAT GATE (2026-08-17): the manifest header must be `fsc 2` and the
kind census must be a subset of {coded, dyad, i32, attn, prov}. Any
`fp32` line in an fsc 2 container is REFUSED (exit 2) — no floating
point in artifacts. A legacy `fs3c 1` container is accepted READ-ONLY,
reported as LEGACY, and its fp32 sidecars are applied as before; the
gate is what `--census-only` runs without a model or GPU.

This is the artifact check, not a re-run of the search: nothing here
re-encodes, re-prunes, or re-searches. It only decodes.

Cluster job only (3B model), except --census-only. Env:
  V6_CONTAINER  path to the container dir
  V6_MODEL      HF id (default example-org/dense-model)
  V6_IDS        fixture npz basename in the 002 dir
  V6_EXPECT     expected nll (compared at 4dp; 0 = report only)
"""
import os
import sys
import time

import numpy as np

REPO = os.environ.get("V6_REPO",
                      "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))

from fspec3.container import iter_coded, read_side, KINDS  # noqa: E402
from fspec3.fastenc import decode_tensor_mixed    # noqa: E402
# 2026-09-05 (Great): format_gate no longer materializes the whole
# container (read_container_ex holds every row as Python objects —
# ~150 GB-class at 3.66B params — and for EXACT-PROFILE containers the
# verify short-circuits without ever using them: all of the cost, none
# of the use). Census now comes from the manifest; the non-profile
# rebuild streams tensors one at a time via iter_coded — same decoder,
# same per-tensor order and numbers, a fraction of the memory/time.

DEV = os.environ.get("V6_DEV", "cuda")
MODEL = os.environ.get("V6_MODEL", "example-org/dense-model")
CONTAINER = os.environ["V6_CONTAINER"]
CTX = int(os.environ.get("V6_CTX", "512"))
EXPECT = float(os.environ.get("V6_EXPECT", "0"))

HELPER = (".perm", ".had4", ".gauge", ".diag_e")
NOT_PARAMS = ("rope_cs",)          # pinned constants stored as dyads: not model parameters


def format_gate(path):
    """Read the manifest header + kind census (manifest-only: nothing is
    decoded or materialized here). Raises SystemExit(2) on refusal.
    Returns the kind census Counter."""
    with open(os.path.join(path, "manifest.tsv")) as f:
        lines = [ln.rstrip("\n") for ln in f if ln.strip()]
    head = lines[0].split("\t")
    kinds = [ln.split("\t")[0] for ln in lines[1:]]
    from collections import Counter
    census = Counter(kinds)
    print(f"container header: {' '.join(head)}; kind census: "
          + " ".join(f"{k}={v}" for k, v in sorted(census.items())), flush=True)
    if head[:2] == ["fsc", "2"]:
        bad = sorted(set(kinds) - set(KINDS))
        if bad:
            print(f"REFUSED: fsc 2 container carries kind(s) {bad} — an fsc 2 "
                  f"artifact holds no floating point (allowed: {' '.join(KINDS)})",
                  flush=True)
            raise SystemExit(2)
        print("format: fsc 2 OK (no fp32; kinds coded/dyad/i32 only)", flush=True)
    elif head[:2] == ["fs3c", "1"]:
        print(f"format: LEGACY fs3c 1 (fp32 sidecars: {census.get('fp32', 0)}) — "
              "read-only support; not a producible artifact", flush=True)
    else:
        print(f"REFUSED: unknown container header {head!r}", flush=True)
        raise SystemExit(2)
    return census


def nll(model, ids, ctx=CTX):
    import torch
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(ids) - ctx, ctx):
            w = torch.tensor(ids[i:i + ctx], device=DEV)[None]
            out = model(w, labels=w)
            tot += float(out.loss) * (ctx - 1)
            n += ctx - 1
    return tot / n


def resolve(root, key):
    mod = root
    for part in key.split("."):
        mod = mod[int(part)] if part.isdigit() else getattr(mod, part)
    return mod


def main():
    t0 = time.time()
    if "--census-only" in sys.argv:
        census = format_gate(CONTAINER)
        c = read_side(CONTAINER)              # side/attn only — cheap
        from fspec3 import read_provenance, provenance as _pv
        print(_pv.summary(read_provenance(CONTAINER)), flush=True)
        print(f"container: {census.get('coded', 0)} coded, {len(c.dyad)} dyad, "
              f"{len(c.i32)} i32"
              f"{', ' + str(len(c.fp32)) + ' LEGACY fp32' if c.fp32 else ''}; "
              f"attn: {c.attn}", flush=True)
        return
    import torch                        # the census gate needs no torch
    IDS = np.load(os.path.join(
        REPO, "tools", "fixtures",
        os.environ.get("V6_IDS", "token_ids_mup.npz")))
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.float32).to(DEV)
    model.eval()
    root = model.model                       # mup/llama family
    conv1d = False                           # nn.Linear: weights are (out, in)

    eids = IDS["eval"].tolist()
    fp_nll = nll(model, eids)
    print(f"fp32 reference nll/tok = {fp_nll:.4f}  [measured, "
          f"re-derived in this job]", flush=True)

    census = format_gate(CONTAINER)
    if os.path.exists(os.path.join(CONTAINER, "arch.json")) and \
            '"profile"' in open(os.path.join(CONTAINER, "arch.json")).read():
        print("EXACT-PROFILE container (arch.json profile block): the torch re-evaluation is NOT "
              "meaningful for it (weights carry export folds); format gate passed above — the "
              "artifact check for the profile is LM_IMPL=rust FC_EXACT=profile against "
              "tools/exact/profile_forward.py (bit-identity)", flush=True)
        return
    c = read_side(CONTAINER)                  # dyad/i32/attn — cheap
    fp, attn = c.side(), c.attn
    from fspec3 import read_provenance, provenance as _pv
    print(_pv.summary(read_provenance(CONTAINER)), flush=True)
    print(f"container: {census.get('coded', 0)} coded tensors, {len(c.dyad)} dyad, "
          f"{len(c.i32)} i32{', ' + str(len(c.fp32)) + ' LEGACY fp32' if c.fp32 else ''}",
          flush=True)
    print(f"container attn note: {attn}", flush=True)
    with open(os.path.join(CONTAINER, "manifest.tsv")) as _f:
        coded_names = {ln.split("\t")[1] for ln in list(_f)[1:]
                       if ln.split("\t")[0] == "coded"}
    if "lm_head" in coded_names or "lm_head" in fp:
        # untied head in the container: break the HF tie before the coded
        # embedding table is installed (else it would overwrite the head)
        model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())

    n_fp, n_made = 0, 0
    for key, val in fp.items():
        if key.endswith(HELPER) or key in NOT_PARAMS:
            continue
        t = torch.tensor(val, dtype=torch.float32, device=DEV)
        mod = model.lm_head if key == "lm_head" else resolve(root, key)
        if mod is None:
            # MuP has no biases, but 002's centering correction
            # MATERIALIZES one and stores it as a dyadic sidecar. A
            # reader rebuilding from the container alone therefore has
            # no slot to write into -- the Parameter must be created.
            # This is a real container/reader contract point, not a
            # quirk of this script: an arch-generic reader must create
            # sidecar params the base architecture does not define.
            parent, _, leaf = key.rpartition(".")
            setattr(resolve(root, parent) if parent else root, leaf,
                    torch.nn.Parameter(t))
            n_made += 1
            n_fp += 1
            continue
        p = mod if torch.is_tensor(mod) else mod.weight
        p.data = t
        n_fp += 1
    if n_made:
        print(f"materialized {n_made} sidecar params absent from the "
              f"base architecture (centering biases)", flush=True)

    n_coded = 0
    for name, rows, rc_name, menu in iter_coded(CONTAINER):   # streaming: one tensor at a time
        W = decode_tensor_mixed(rows, rc_name, menu)
        del rows
        if f"{name}.perm" in fp:
            perm = fp[f"{name}.perm"].astype(np.int64)
            Wu = np.empty_like(W)
            Wu[:, perm] = W
            W = Wu
        # embedding tables / head are coded (rows, D) in model orientation
        mod = model.lm_head if name == "lm_head" else resolve(root, name)
        mod.weight.data = torch.tensor(
            W.T if (conv1d and name not in ("embed_tokens", "lm_head")) else W,
            dtype=torch.float32, device=DEV)
        n_coded += 1
        del W
    print(f"applied {n_fp} side tensors + {n_coded} coded tensors",
          flush=True)

    q = nll(model, eids)
    print(f"VERIFY container nll/tok = {q:.4f}  delta-vs-fp = "
          f"{q-fp_nll:+.4f}  [measured, decoded from disk]", flush=True)

    if EXPECT > 0:
        ok = f"{q:.4f}" == f"{EXPECT:.4f}"
        print(f"VERDICT: {'EXACT MATCH' if ok else 'MISMATCH'} vs "
              f"producing job {EXPECT:.4f} (got {q:.4f}, "
              f"diff {q-EXPECT:+.6f})", flush=True)
        if not ok:
            print("SERIALIZATION DEFECT: container does not reproduce "
                  "the producing job's number", flush=True)
    print(f"done in {time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()

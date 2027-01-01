#!/usr/bin/env python3
"""Score models on Hay's Q-BANK-1 (dense-model) with his exact metrics.

Purpose: direct fcs-vs-NVFP4 comparison against the already-measured
ground truth in larql-feldspar sources/qbank_ground_truth.csv (Chris
Hay's 15-candidate sweep), and the D-great-1 tail-criteria evidence.
The metric block is a verbatim port of his harness (larql
bench/prompts/quality-bank-1/run_bank.py cmd_compare/cmd_report):

  - distributions at EVERY position i (prediction after ids[0..i]);
    positions = total ids = 1622 on this fixture (parity asserted at
    fixture build; re-asserted here).
  - KL(ref||cand) in BITS (his convention: nats / ln 2), float64
    softmax with eps 1e-12.
  - dNLL in BITS (log2), gold = next token, last position excluded.
  - flips = argmax(ref logits) != argmax(cand logits); high-margin
    flips = flips where the ref top-1/top-2 probability margin >= 0.01.
  - top5_overlap = mean |top5(ref) ∩ top5(cand)| / 5 on raw logits.
  - percentiles via np.percentile (his q()).

Cross-harness caveat (state wherever results are quoted): his
reference is BF16 through his Metal engine; ours is an HF forward
(QB_REF_DTYPE) / the float64 profile mirror on H100. Same weights,
same token streams, same reference semantics; not the same kernels.
The execution-floor arm (compare QB_HF_DTYPE=float32 vs a bf16
reference, or the profile mirror on unquantized weights) bounds what
the harness difference alone contributes.

Modes (QB_MODE):
  reference  QB_MODEL (default example-org/dense-model) forwarded
             at QB_REF_DTYPE (default bfloat16); logits saved f32 per
             entry under QB_OUT/ref/.
  compare    candidate vs saved reference. Candidate is ONE of:
               QB_CONTAINER  an exact-profile fsc container, decoded
                             through ProfileTorch (float64 mirror);
               QB_HF_DTYPE   an HF forward at this dtype (floor arms).
             Writes QB_OUT/compare-<QB_LABEL>.json, appends a row to
             QB_OUT/results.csv (his CSV columns), prints his report.

Env: QB_FIXTURE (default tools/fixtures/qbank1_dense_3b.json,
resolved against QB_REPO), QB_REPO, QB_OUT, QB_MODEL, QB_REF_DTYPE,
QB_MODE, QB_CONTAINER, QB_HF_DTYPE, QB_LABEL, QB_DEV.
1 GPU. Container arm is parse-dominated (~55 min, score_container
precedent); forwards are seconds.
"""
import csv
import json
import os
import sys
import time

import numpy as np
import torch

REPO = os.environ.get("QB_REPO",
                      "/path/to/checkpoints/feldspar-multiplier-free")
sys.path.insert(0, os.path.join(REPO, "reference", "v3"))
sys.path.insert(0, os.path.join(REPO, "tools", "exact"))

DEV = os.environ.get("QB_DEV", "cuda")
MODEL = os.environ.get("QB_MODEL", "example-org/dense-model")
# Hub revision pin (peer review F4, Sleepy 2026-09-05): hub drift would
# silently change what the fixture's parity assertion means. Pinned to
# the snapshot current at fixture build (lastModified 2026-05-04,
# predates Hay's recorded runs).
REVISION = os.environ.get("QB_REVISION",
                          "c0650403e44e78ec0262dab1c90914c65b196c4e")
FIXTURE = os.environ.get("QB_FIXTURE",
                         os.path.join(REPO, "tools", "fixtures",
                                      "qbank1_dense_3b.json"))
OUT = os.environ["QB_OUT"]
EXPECT_POSITIONS = 1622

CSV_COLS = ["label", "positions", "payload_bytes", "kl_mean", "kl_p50",
            "kl_p95", "kl_p99", "kl_max", "dnll_mean", "flips",
            "flips_high_margin", "top5_overlap"]


def load_fixture():
    fx = json.load(open(FIXTURE))
    total = sum(len(e["ids"]) for e in fx["entries"])
    assert total == EXPECT_POSITIONS, \
        f"fixture parity FAILED: {total} != {EXPECT_POSITIONS}"
    # Harness-crossing guard (peer review F2, Sleepy 2026-09-05): the
    # base-model harnesses (score_container.py) hardcode base's fp
    # constants; this one derives its own reference. Refuse a model the
    # fixture was not built for rather than silently crossing.
    assert MODEL == fx["model"], \
        f"fixture is for {fx['model']}, QB_MODEL is {MODEL}"
    return fx


def hf_logits(entries, dtype):
    """HF forward; logits [n, V] float32 per entry (his dump precision)."""
    from transformers import AutoModelForCausalLM
    dt = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, torch_dtype=dt).to(DEV).eval()
    out = {}
    with torch.no_grad():
        for e in entries:
            ids = torch.tensor(e["ids"], device=DEV)[None]
            lg = model(ids).logits[0]
            out[e["id"]] = lg.float().cpu().numpy()
    del model
    torch.cuda.empty_cache()
    return out


def container_logits(entries, path):
    from profile_torch import ProfileTorch
    t0 = time.time()
    # D-great-5: truncation-served operating points. QB_DROP_MAP =
    # "down_proj:1;o_proj:1" drops that many finest tail digits per
    # matching role at serve time; QB_CENTROID=1 adds the bias term.
    drop_map = {k: int(v) for k, v in
                (kv.split(":") for kv in
                 os.environ.get("QB_DROP_MAP", "").replace(";", ",").split(",") if kv)}
    centroid = os.environ.get("QB_CENTROID", "0") == "1"
    mirror, params, side = ProfileTorch.from_container(
        path, device=DEV, drop_map=drop_map, centroid=centroid)
    print(f"[container] decoded in {time.time()-t0:.0f}s", flush=True)
    out = {}
    with torch.no_grad():
        for e in entries:
            ids = torch.tensor(e["ids"], device=DEV)
            out[e["id"]] = mirror(params, side, ids).float().cpu().numpy()
    del mirror, params, side
    torch.cuda.empty_cache()
    return out


def dir_bytes(path):
    tot = 0
    for root, _, files in os.walk(path):
        tot += sum(os.path.getsize(os.path.join(root, f)) for f in files)
    return tot


def softmax_rows(x):
    x = x - x.max(1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(1, keepdims=True)


def q(a, p):
    return float(np.percentile(a, p)) if len(a) else float("nan")


def compare(entries, ref, cand, label, payload_bytes):
    rows = []
    for e in entries:
        r = ref[e["id"]].astype(np.float64)
        c = cand[e["id"]].astype(np.float64)
        n = len(e["ids"])
        assert r.shape == c.shape == (n, r.shape[1]), \
            f"{e['id']}: shape mismatch {r.shape} vs {c.shape}"
        P, Q = softmax_rows(r), softmax_rows(c)
        eps = 1e-12
        kl = (P * (np.log(P + eps) - np.log(Q + eps))).sum(1) / np.log(2)
        srt = np.sort(P, 1)
        margin = srt[:, -1] - srt[:, -2]
        a1, b1 = r.argmax(1), c.argmax(1)
        t5r = np.argsort(-r, 1)[:, :5]
        t5c = np.argsort(-c, 1)[:, :5]
        ov = np.array([len(set(t5r[j]) & set(t5c[j])) / 5 for j in range(n)])
        nxt = e["ids"][1:]
        m = len(nxt)
        dnll = np.array([-np.log2(Q[j, nxt[j]] + eps) + np.log2(P[j, nxt[j]] + eps)
                         for j in range(m)])
        for j in range(n):
            rows.append({"id": e["id"], "category": e["category"], "pos": j,
                         "kl": float(kl[j]), "margin": float(margin[j]),
                         "flip": bool(a1[j] != b1[j]), "top5": float(ov[j]),
                         "dnll": float(dnll[j]) if j < m else None})
    kl = np.array([r["kl"] for r in rows])
    flips = np.array([r["flip"] for r in rows])
    mar = np.array([r["margin"] for r in rows])
    top5 = np.array([r["top5"] for r in rows])
    dnll = np.array([r["dnll"] for r in rows if r["dnll"] is not None])
    fm = mar[flips] if flips.any() else np.array([])
    hi_flips = int((fm >= 0.01).sum()) if len(fm) else 0
    summary = {
        "label": label, "positions": len(rows),
        "payload_bytes": payload_bytes,
        "kl_mean": float(kl.mean()), "kl_p50": q(kl, 50),
        "kl_p95": q(kl, 95), "kl_p99": q(kl, 99), "kl_max": float(kl.max()),
        "dnll_mean": float(dnll.mean()), "flips": int(flips.sum()),
        "flips_high_margin": hi_flips,
        "top5_overlap": float(top5.mean()),
        "by_category": {},
    }
    for cat in sorted({r["category"] for r in rows}):
        sel = [r for r in rows if r["category"] == cat]
        summary["by_category"][cat] = {
            "positions": len(sel),
            "kl_mean": float(np.mean([r["kl"] for r in sel])),
            "flips": int(sum(r["flip"] for r in sel))}
    return rows, summary


def report(s):
    print(f"\nQ-BANK-1 — {s['label']}  (KL/dNLL in BITS, Hay's protocol)")
    print("=" * 66)
    print(f"  positions              {s['positions']:,}")
    print(f"  payload bytes          {s['payload_bytes']:,}")
    print("  KL bits/token          mean {:.5f}  median {:.5f}".format(
        s["kl_mean"], s["kl_p50"]))
    print("                         p95  {:.5f}  p99 {:.5f}  max {:.5f}".format(
        s["kl_p95"], s["kl_p99"], s["kl_max"]))
    print("  dNLL bits mean         {:+.5f}".format(s["dnll_mean"]))
    print("  top-1 flips            {}  (high-margin {})".format(
        s["flips"], s["flips_high_margin"]))
    print("  top-5 overlap          {:.2f}%".format(100 * s["top5_overlap"]))
    print("  by category" + " " * 12 + "positions      KL mean    flips")
    for c, v in s["by_category"].items():
        print(f"    {c:<20} {v['positions']:>9,}  {v['kl_mean']:>11.5f}"
              f"  {v['flips']:>7}")
    sys.stdout.flush()


def main():
    fx = load_fixture()
    entries = fx["entries"]
    os.makedirs(OUT, exist_ok=True)
    mode = os.environ["QB_MODE"]
    if mode == "reference":
        dt = os.environ.get("QB_REF_DTYPE", "bfloat16")
        t0 = time.time()
        ref = hf_logits(entries, dt)
        refdir = os.path.join(OUT, "ref")
        os.makedirs(refdir, exist_ok=True)
        for k, v in ref.items():
            np.save(os.path.join(refdir, f"{k}.npy"), v)
        json.dump({"model": MODEL, "dtype": dt,
                   "fixture_sha_note": FIXTURE,
                   "positions": sum(len(e["ids"]) for e in entries)},
                  open(os.path.join(refdir, "meta.json"), "w"), indent=1)
        print(f"banked {len(ref)} reference entries ({dt}) -> {refdir} "
              f"in {time.time()-t0:.0f}s", flush=True)
    elif mode == "compare":
        label = os.environ["QB_LABEL"]
        refdir = os.path.join(OUT, "ref")
        meta = json.load(open(os.path.join(refdir, "meta.json")))
        ref = {e["id"]: np.load(os.path.join(refdir, f"{e['id']}.npy"))
               for e in entries}
        if "QB_CONTAINER" in os.environ:
            path = os.environ["QB_CONTAINER"]
            cand = container_logits(entries, path)
            payload = dir_bytes(path)
        else:
            dt = os.environ["QB_HF_DTYPE"]
            cand = hf_logits(entries, dt)
            payload = 0
        rows, summary = compare(entries, ref, cand, label, payload)
        summary["reference"] = meta
        json.dump({"summary": summary, "rows": rows},
                  open(os.path.join(OUT, f"compare-{label}.json"), "w"))
        csv_path = os.path.join(OUT, "results.csv")
        new = not os.path.exists(csv_path)
        with open(csv_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(summary)
        report(summary)
    else:
        raise SystemExit(f"unknown QB_MODE {mode}")


if __name__ == "__main__":
    main()

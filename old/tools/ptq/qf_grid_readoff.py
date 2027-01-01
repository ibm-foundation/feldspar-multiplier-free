#!/usr/bin/env python3
"""Read the quality-first rate grid off the job logs (stdlib only; run on
the cluster login node or on pulled-back logs).

  python qf_grid_readoff.py <logs_dir> [budget=0.05]

Prints one row per (model, algorithm, rate point): serialized bpw
(primary), coded bpw, quantized nll, delta vs fp32, s.e.m., status; then
the operating point per model = the LOWEST serialized bpw whose delta is
inside the budget, and the best delta seen (ceiling) if none is.
Every row is a measured cell of the weights-only claim class (attention
fp32) with embeddings coded C2, head int16 dyadic — as printed by the
harness itself; this script only tabulates.
"""
import glob
import os
import re
import sys

logs = sys.argv[1]
budget = float(sys.argv[2]) if len(sys.argv) > 2 else 0.05

rows = []
for f in sorted(glob.glob(os.path.join(logs, sys.argv[3] if len(sys.argv) > 3 else "qf-*-*.out"))):
    base = os.path.basename(f)
    m = re.match(r"qf2?-([gs])-(actw|recordC|record)-([^-]+(?:-emb[^-]+)?)-(\d+)\.out", base)
    if not m:
        continue
    model = {"g": "gpt2-124M", "s": "SmolLM2-135M"}[m.group(1)]
    algo, point, job = m.group(2), m.group(3), m.group(4)
    txt = open(f, errors="replace").read()
    fp = re.search(r"^fp32 reference nll/tok = ([\d.]+)", txt, re.M)
    q = re.search(r"^dyadic-sidecar nll/tok = ([\d.]+)", txt, re.M)
    q0 = re.search(r"^quantized nll/tok = ([\d.]+)\s+delta = ([+-][\d.]+)\s+\(s\.e\.m\. ([\d.]+)", txt, re.M)
    ser = re.search(r"^serialized rate = ([\d.]+) bpw", txt, re.M)
    coded = re.findall(r"mean-bpw=([\d.]+)", txt)
    if fp is None:
        status = "not-run (no fp line)"
    elif ser is None:
        status = "running/failed (no serialized line)"
    else:
        status = "measured"
    rows.append(dict(model=model, algo=algo, point=point, job=job,
                     fp=float(fp.group(1)) if fp else None,
                     nll=float(q.group(1)) if q else (float(q0.group(1)) if q0 else None),
                     sem=float(q0.group(3)) if q0 else None,
                     ser=float(ser.group(1)) if ser else None,
                     coded=(sum(map(float, coded)) / len(coded)) if coded else None,
                     status=status))

print(f"{'model':13s} {'algo':6s} {'point':12s} {'job':7s} {'ser bpw':>8s} {'coded':>6s} {'nll':>8s} {'delta':>8s} {'sem':>6s}  status")
for r in sorted(rows, key=lambda r: (r["model"], r["ser"] or 99, r["algo"])):
    d = (r["nll"] - r["fp"]) if (r["nll"] is not None and r["fp"] is not None) else None
    def fmt(v, spec):
        return format(v, spec) if v is not None else "-"
    print(f"{r['model']:13s} {r['algo']:6s} {r['point']:12s} {r['job']:7s} "
          f"{fmt(r['ser'], '.3f'):>8s} {fmt(r['coded'], '.2f'):>6s} "
          f"{fmt(r['nll'], '.4f'):>8s} {fmt(d, '+.4f'):>8s} "
          f"{fmt(r['sem'], '.3f'):>6s}  {r['status']}")

print(f"\nOperating points (budget delta <= {budget} nats, ptq-lossless):")
for model in sorted({r["model"] for r in rows}):
    meas = [r for r in rows if r["model"] == model and r["status"] == "measured"]
    ok = [r for r in meas if r["nll"] - r["fp"] <= budget]
    if ok:
        b = min(ok, key=lambda r: r["ser"])
        print(f"  {model}: {b['ser']:.3f} serialized bpw ({b['algo']} {b['point']}, delta {b['nll']-b['fp']:+.4f})")
    elif meas:
        b = min(meas, key=lambda r: r["nll"])
        print(f"  {model}: NOT MET at any grid point; best delta {b['nll']-b['fp']:+.4f} at {b['ser']:.3f} bpw ({b['algo']} {b['point']}) — codec/model finding at this ladder")
    else:
        print(f"  {model}: no measured cells yet")

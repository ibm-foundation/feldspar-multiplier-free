#!/usr/bin/env python3
"""Quality-first rate solve (David's rule, 2026-08-15): declare a quality
budget, find the LOWEST coded rate that meets it.

Operating points:
  ptq-lossless   delta_nll <= B (default 0.05 nats over fp32 on the
                 standard wikitext eval — inside eval noise)
  qat-start      delta_nll <= B_qat (a pre-registered QAT-healable band)

Procedure (each step is one full run of the record-recipe pipeline,
tools/ptq/gpu_ptq_search.py, driven by a GLOBAL lambda = one price of
bits across the whole model, so per-row classes still float freely):
  1. Ceiling check: run at the RD ladder's maximum rate (every row at the top class, C4 in v4.1,
     ~3.90 coded bpw). If even that misses the budget, STOP and report
     "not achievable at these classes" — a finding about the codec/model
     pair, not a row to polish.
  2. Bisect log(lambda) between the ceiling and a low-rate floor until
     the highest lambda (lowest rate) inside the budget is found to the
     requested rate resolution.
Reports: fp32 nll, the achieved (rate, delta) at every probe, and the
final operating point. Every probe's container is kept so the chosen
one is a real artifact.

Env: QF_MODEL, QF_IDS (fixture), QF_BUDGET (nats), QF_POINT
(ptq-lossless|qat-start), QF_OUT, QF_STEPS (bisection steps, default 6),
plus the record-recipe P2_* knobs which are set here.
"""
import json
import math
import os
import subprocess
import sys
import time

REPO = os.environ.get("P2_REPO", "/path/to/checkpoints/feldspar-multiplier-free")
MODEL = os.environ["QF_MODEL"]
IDS = os.environ["QF_IDS"]
BUDGET = float(os.environ.get("QF_BUDGET", "0.05"))
POINT = os.environ.get("QF_POINT", "ptq-lossless")
OUT = os.environ.get("QF_OUT", ".")
STEPS = int(os.environ.get("QF_STEPS", "6"))
PY = sys.executable

os.makedirs(OUT, exist_ok=True)


def run_probe_algo(tag, extra_env, algo):
    """One full conversion under a named algorithm; (fp, q, bpw) or None."""
    e = dict(extra_env); e["P2_ALGO"] = algo
    return _run_probe(f"{tag}-{algo}", e)


def run_probe(tag, extra_env):
    """Probe BOTH algorithms at this lambda (plain actw and the record
    recipe) and return the better one; the log records both. Every
    quality claim carries its algorithm — the record recipe is the
    low-rate winner and actw the high-rate winner (leaderboard 1/1b),
    so a rate solve must not commit to either a priori."""
    algos = os.environ.get("QF_ALGOS", "actw,record").split(",")
    best = None
    for a in algos:
        r = run_probe_algo(tag, extra_env, a)
        if r is None:
            continue
        if best is None or r[1] < best[1]:
            best = (r[0], r[1], r[2], a)
    if best is None:
        return None
    print(f"  probe {tag}: BEST = {best[3]}  bpw {best[2]:.3f}  delta {best[1]-best[0]:+.4f}", flush=True)
    return best[0], best[1], best[2]


def _run_probe(tag, extra_env):
    """One full conversion; returns (fp_nll, q_nll, coded_bpw)."""
    env = dict(os.environ)
    env.update({
        "P2_REPO": REPO, "P2_MODEL": MODEL, "P2_IDS": IDS,
        "P2_RECIPE": "free", "P2_SEARCH": "descent", "P2_SCOREW": "imp",
        "P2_CENTER": "1", "P2_DYAD": "1", "P2_RD": "1",
        "P2_PROPOSALS": os.environ.get("QF_PROPOSALS", "1000000"),
        "P2_GAMMA": "1.0", "P2_RC": "C0",
        "P2_OUT": os.path.join(OUT, tag),
    })
    env.update(extra_env)
    t0 = time.time()
    p = subprocess.run([PY, os.path.join(REPO, "tools/ptq/gpu_ptq_search.py")],
                       env=env, capture_output=True, text=True)
    log = p.stdout + p.stderr
    with open(os.path.join(OUT, f"{tag}.log"), "w") as f:
        f.write(log)
    fp = q = None
    bpws = []
    for line in log.splitlines():
        if line.startswith("fp32 reference nll/tok"):
            fp = float(line.split("=")[1].split()[0])
        if line.startswith("dyadic-sidecar nll/tok"):
            q = float(line.split("=")[1].split()[0])
        if "mean-bpw=" in line:
            bpws.append(float(line.split("mean-bpw=")[1].split()[0]))
    if p.returncode or fp is None or q is None:
        print(f"  probe {tag} FAILED (rc {p.returncode}); tail:\n" +
              "\n".join(log.splitlines()[-8:]), flush=True)
        return None
    bpw = sum(bpws) / len(bpws) if bpws else float("nan")
    print(f"  probe {tag}: coded bpw {bpw:.3f}  nll {q:.4f}  delta {q-fp:+.4f}  "
          f"({time.time()-t0:.0f}s)", flush=True)
    return fp, q, bpw


def main():
    print(f"quality-first solve: {MODEL}  point={POINT}  budget={BUDGET} nats", flush=True)
    results = []
    # 0. algorithm regression anchor (gpt2 only): plain actw at fixed C2 must
    # reproduce leaderboard row 1 (3.9781 nll) to ~1e-3, or the actw path
    # in this harness is not the algorithm it claims to be.
    if MODEL == "gpt2" and os.environ.get("QF_ANCHOR", "1") == "1":
        r = _run_probe("anchor-actw-C2", {"P2_ALGO": "actw", "P2_RD": "0", "P2_RC": "C2",
                                          "P2_CENTER": "0", "P2_DYAD": "0"})
        if r:
            print(f"  ANCHOR: actw fixed-C2 nll {r[1]:.4f} vs leaderboard-1 3.9781 "
                  f"(delta {r[1]-3.9781:+.4f}) — {'OK' if abs(r[1]-3.9781) < 0.01 else 'MISMATCH: investigate before trusting actw probes'}",
                  flush=True)
    # 1. ceiling: every row at C2 via a tiny lambda (bits ~free)
    r = run_probe("ceiling-top", {"P2_RD_TARGET": "0", "P2_RD_LAMBDA": "1e-9"})
    if r is None:
        sys.exit(1)
    fp, q, bpw = r
    results.append(("ceiling", 1e-9, bpw, q - fp))
    if q - fp > BUDGET:
        verdict = {"model": MODEL, "point": POINT, "budget": BUDGET, "fp_nll": fp,
                   "verdict": "NOT ACHIEVABLE at the RD ladder ceiling (all rows at the top class)",
                   "ceiling_bpw": bpw, "ceiling_delta": q - fp, "probes": results}
        print(f"VERDICT: {verdict['verdict']}: delta {q-fp:+.4f} at {bpw:.3f} bpw "
              f"exceeds budget {BUDGET}. This is a codec/model finding, not a row.", flush=True)
        json.dump(verdict, open(os.path.join(OUT, "verdict.json"), "w"), indent=1)
        return
    # 2. bisect log-lambda: low lambda = high rate (inside budget), high lambda = low rate
    # find a lambda that FAILS the budget to bracket
    lam_ok, lam_bad = 1e-9, None
    lam = 1e-3
    for _ in range(8):
        r = run_probe(f"bracket-{lam:.1e}", {"P2_RD_TARGET": "0", "P2_RD_LAMBDA": str(lam)})
        if r is None:
            sys.exit(1)
        fp, q, bpw = r
        results.append(("bracket", lam, bpw, q - fp))
        if q - fp > BUDGET:
            lam_bad = lam
            break
        lam_ok = lam
        lam *= 10
    if lam_bad is None:
        print("VERDICT: budget met at every rate probed down to lambda 1e5 — floor of the ladder", flush=True)
        lam_bad = lam
    best = None
    for i in range(STEPS):
        lam = math.sqrt(lam_ok * lam_bad)
        r = run_probe(f"bisect{i}-{lam:.2e}", {"P2_RD_TARGET": "0", "P2_RD_LAMBDA": str(lam)})
        if r is None:
            sys.exit(1)
        fp, q, bpw = r
        results.append(("bisect", lam, bpw, q - fp))
        if q - fp <= BUDGET:
            lam_ok = lam
            best = (lam, bpw, q, q - fp)
        else:
            lam_bad = lam
    if best is None:
        # the ok bracket endpoint is the answer
        cands = [x for x in results if x[3] <= BUDGET]
        cands.sort(key=lambda x: x[2])
        lam, bpw, d = cands[0][1], cands[0][2], cands[0][3]
        best = (lam, bpw, fp + d, d)
    verdict = {"model": MODEL, "point": POINT, "budget": BUDGET, "fp_nll": fp,
               "verdict": "ACHIEVED", "lambda": best[0], "coded_bpw": best[1],
               "nll": best[2], "delta": best[3], "probes": results}
    print(f"VERDICT: {POINT} met at coded bpw {best[1]:.3f} (nll {best[2]:.4f}, "
          f"delta {best[3]:+.4f} <= {BUDGET}); lambda {best[0]:.3e}", flush=True)
    json.dump(verdict, open(os.path.join(OUT, "verdict.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

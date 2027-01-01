#!/usr/bin/env python3
"""Fractional-Depth Audit — implementation of the pre-registered
measurement spec (ingest 2026-08-15, "Fractional-Depth Audit — Measurement
Spec v0.1"; filed at docs/fractional-depth-audit-spec-v0_1.pdf).

Question it answers: can the drift engine's float accumulator be replaced
by a radix-beta digit string of FIXED fractional depth d? A string
accumulator loses any increment smaller than half its bottom digit, so the
design stands or falls on the dynamic-range span of per-chunk gradient
displacement increments, measured in digits (log-sqrt2 units) relative to
the lattice pitch p at the working depth:

    r(delta) = log_sqrt2(|delta| / p)      (r = 0: one cell; r = -d: bottom digit)
    rounds to zero at depth d  iff  |delta| < p * sqrt2^(-d) / 2

Outputs (spec S2): (1) depth budget = span r_p99 - r_p1 (p5-p95 alongside),
pooled and per-chunk-percentile; (2) loss at d in {8,16,24,32}: fraction of
increments rounding to zero and fraction of gradient MASS lost; (3) span
drift: (1)-(2) on the first and last quartile of steps; (4) stranded-chunk
fraction over a trailing window: emission proxy, sign-consistency rho,
plateau magnitude, classification stranded / quantization-floor / converged.

Pre-registered reading (spec S3): span < 20 digits -> fixed-depth string
accumulator sufficient; 20-30 -> per-chunk exponent (shared shift) needed;
> 30 -> continued-logarithm treatment, shelve. Secondary: mass loss at the
chosen depth < 1% early AND late; stranded > 10% -> per-chunk gain arm
before any global learning-rate change.

Runner-agnostic: the ONE seam is load_increments() (# ADAPT). It must
yield (delta, pitch): delta an array [steps, chunks] of per-step per-chunk
displacement increments (signed scalars or magnitudes; sign is used only
for output 4), pitch a scalar or [chunks] array of lattice pitch at the
working depth. Record WHICH quantity was hooked (spec S4).

    python fractional_depth_audit.py --selftest        # synthetic lognormal spans
    python fractional_depth_audit.py <path.npz>        # npz with 'delta' [, 'pitch']
This is a CPU statistics pass over an existing run's log; no training.
"""
import argparse
import json
import math
import sys

import numpy as np

LOG_SQRT2 = math.log(math.sqrt(2.0))
DEPTHS = (8, 16, 24, 32)


def load_increments(path):                                     # ADAPT
    """Default adapter: an .npz with 'delta' [steps, chunks] and optional
    'pitch' (scalar or [chunks]) and 'hooked' (string: what quantity was
    logged). For this repo's QAT harness (tools/qat/qat_incodec.py, STE
    mode) the file is written by P7_LOG_INCREMENTS=<path>: delta = the
    per-step change of the shadow fp weights summed per 4-chunk as a
    displacement vector norm, pitch = the row's 2^e (the argmin cell size
    at the frozen class)."""
    z = np.load(path, allow_pickle=True)
    delta = np.asarray(z["delta"], dtype=np.float64)
    pitch = np.asarray(z["pitch"], dtype=np.float64) if "pitch" in z else np.array(1.0)
    hooked = str(z["hooked"]) if "hooked" in z else "unrecorded (ADAPT should state it)"
    return delta, pitch, hooked


def r_digits(delta, pitch):
    mag = np.abs(delta) / pitch
    with np.errstate(divide="ignore"):
        return np.log(mag) / LOG_SQRT2


def depth_budget(r):
    r = r[np.isfinite(r)]
    p = np.percentile(r, [1, 5, 95, 99])
    return {"p1": p[0], "p5": p[1], "p95": p[2], "p99": p[3],
            "span_p1_p99": p[3] - p[0], "span_p5_p95": p[2] - p[1]}


def loss_at_depths(delta, pitch):
    mag = np.abs(delta) / pitch
    total = mag.sum()
    out = {}
    for d in DEPTHS:
        half_ulp = (math.sqrt(2.0) ** (-d)) / 2.0
        lost = mag < half_ulp
        out[d] = {"frac_count_zeroed": float(lost.mean()),
                  "frac_mass_lost": float(mag[lost].sum() / total) if total > 0 else 0.0}
    return out


def stranded(delta, pitch, window_frac=0.25):
    steps = delta.shape[0]
    w = delta[int(steps * (1 - window_frac)):]
    if not np.iscomplexobj(w) and (w >= 0).all():
        signed = False
    else:
        signed = True
    s = w.sum(0)
    a = np.abs(w).sum(0)
    rho = np.where(a > 0, np.abs(s) / np.maximum(a, 1e-300), 0.0)
    plateau = np.abs(s) / pitch
    # emission proxy: running |sum| ever >= pitch inside the window
    run = np.abs(np.cumsum(w, axis=0)) / pitch
    emitted = (run >= 1.0).any(0)
    non = ~emitted
    hi = rho > 0.5
    near = plateau > 0.25
    cls = {
        "emitting": float(emitted.mean()),
        "stranded (rho high, plateau near a cell)": float((non & hi & near).mean()),
        "quantization floor (rho high, plateau << cell)": float((non & hi & ~near).mean()),
        "converged (rho low)": float((non & ~hi).mean()),
    }
    return {"window_steps": int(w.shape[0]), "sign_available": signed,
            "rho_median": float(np.median(rho)), "plateau_median_cells": float(np.median(plateau)),
            "classes": cls}


def stranded_vec(vec, pitch, window_frac=0.25):
    """Output 4 for VECTOR increments: rho = |sum vec| / sum |vec| (ramp -> 1,
    random walk -> ~0), plateau = |sum vec| / pitch, emission proxy = running
    |sum| ever >= pitch inside the window."""
    steps = vec.shape[0]
    w = vec[int(steps * (1 - window_frac)):]
    s = w.sum(0)                                   # (chunks, v)
    a = np.linalg.norm(w, axis=2).sum(0)           # (chunks,)
    rho = np.where(a > 0, np.linalg.norm(s, axis=1) / np.maximum(a, 1e-300), 0.0)
    plateau = np.linalg.norm(s, axis=1) / pitch
    run = np.linalg.norm(np.cumsum(w, axis=0), axis=2) / pitch[None, :]
    emitted = (run >= 1.0).any(0)
    non = ~emitted
    hi = rho > 0.5
    near = plateau > 0.25
    return {"window_steps": int(w.shape[0]), "sign_available": True,
            "rho_median": float(np.median(rho)), "plateau_median_cells": float(np.median(plateau)),
            "classes": {
                "emitting": float(emitted.mean()),
                "stranded (rho high, plateau near a cell)": float((non & hi & near).mean()),
                "quantization floor (rho high, plateau << cell)": float((non & hi & ~near).mean()),
                "converged (rho low)": float((non & ~hi).mean())}}


def audit(delta, pitch, hooked="?"):
    delta = np.asarray(delta, dtype=np.float64)
    vec = None
    if delta.ndim == 3:                     # VECTOR increments [steps, chunks, v]
        vec = delta
        delta = np.linalg.norm(vec, axis=2)   # magnitudes for outputs 1-3
    if delta.ndim != 2:
        raise ValueError("delta must be [steps, chunks] or [steps, chunks, v]")
    pitch = np.broadcast_to(np.asarray(pitch, dtype=np.float64), (delta.shape[1],))
    r = r_digits(delta, pitch[None, :])
    steps = delta.shape[0]
    q1, q4 = slice(0, steps // 4), slice(steps - steps // 4, steps)
    per_chunk_p = np.nanpercentile(np.where(np.isfinite(r), r, np.nan), [1, 99], axis=0)
    out = {
        "hooked_quantity": hooked,
        "shape": {"steps": steps, "chunks": delta.shape[1]},
        "1_depth_budget_pooled": depth_budget(r),
        "1_depth_budget_per_chunk_percentile": {
            "median_chunk_span_p1_p99": float(np.nanmedian(per_chunk_p[1] - per_chunk_p[0])),
            "p90_chunk_span_p1_p99": float(np.nanpercentile(per_chunk_p[1] - per_chunk_p[0], 90))},
        "2_loss_at_depths": loss_at_depths(delta, pitch[None, :]),
        "3_span_drift": {
            "first_quartile": {"budget": depth_budget(r[q1]), "loss": loss_at_depths(delta[q1], pitch[None, :])},
            "last_quartile": {"budget": depth_budget(r[q4]), "loss": loss_at_depths(delta[q4], pitch[None, :])}},
        "4_stranded": stranded_vec(vec, pitch) if vec is not None else stranded(delta, pitch[None, :]),
    }
    span = out["1_depth_budget_pooled"]["span_p1_p99"]
    if span < 20:
        verdict = "FIXED-DEPTH string accumulator sufficient (span < 20 digits)"
    elif span <= 30:
        verdict = "per-chunk exponent tracking required (span 20-30 digits): one shared shift per chunk"
    else:
        verdict = "SHELVE: span > 30 digits needs the continued-logarithm treatment"
    chosen = next((d for d in DEPTHS if out["2_loss_at_depths"][d]["frac_mass_lost"] < 0.01), None)
    out["verdict"] = {
        "span_p1_p99_digits": span, "primary": verdict,
        "smallest_depth_with_mass_loss_below_1pct": chosen,
        "mass_loss_ok_early_and_late_at_that_depth":
            (chosen is not None and
             out["3_span_drift"]["first_quartile"]["loss"][chosen]["frac_mass_lost"] < 0.01 and
             out["3_span_drift"]["last_quartile"]["loss"][chosen]["frac_mass_lost"] < 0.01),
        "stranded_gt_10pct": out["4_stranded"]["classes"]["stranded (rho high, plateau near a cell)"] > 0.10,
    }
    return out


def selftest():
    """Synthetic: lognormal increments with KNOWN spans; the measured
    p1-p99 span must match the analytic one (2*2.326*sigma/ln sqrt2)."""
    rng = np.random.default_rng(0)
    ok = True
    for sigma_digits in (4.0, 8.0, 12.0):     # per-side sigma in digits
        sigma = sigma_digits * LOG_SQRT2
        steps, chunks = 2000, 512
        mag = np.exp(rng.normal(-10 * LOG_SQRT2, sigma, size=(steps, chunks)))
        sign = rng.choice([-1.0, 1.0], size=(steps, chunks))
        # a 5% ramp population (stranded proxy) with consistent sign
        ramp = rng.random(chunks) < 0.05
        sign[:, ramp] = 1.0
        mag[:, ramp] = np.exp(-11 * LOG_SQRT2)   # tiny consistent steps
        res = audit(sign * mag, 1.0, hooked="selftest lognormal")
        expect = 2 * 2.326 * sigma_digits
        got = res["1_depth_budget_pooled"]["span_p1_p99"]
        rel = abs(got - expect) / expect
        print(f"  sigma {sigma_digits:4.1f} digits: expected span {expect:6.2f}  measured {got:6.2f}  "
              f"({rel:.1%})  verdict: {res['verdict']['primary']}")
        ok = ok and rel < 0.08
    print("SELFTEST", "PASS" if ok else "FAIL")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("path", nargs="?")
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--json", help="write full results here")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.path:
        ap.error("path or --selftest")
    delta, pitch, hooked = load_increments(a.path)
    res = audit(delta, pitch, hooked)
    print(json.dumps(res, indent=1, default=float))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()

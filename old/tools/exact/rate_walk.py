#!/usr/bin/env python3
"""Loss-guided variable-rate walk (spec v4.5 exact profile). Quality-first:
declare an nll budget over the starting artifact, then greedily drop
per-(layer, type) cells to lower rate classes, cheapest measured-cost-per-bit
first, each ACCEPT gated by the exact joint eval on the full protocol. Stops
when no candidate fits the remaining budget. Output: the (bpw, nll) frontier
and the final allocation (json) for a record-machinery re-conversion at the
chosen classes.

Phases:
  map  — per-cell probe: swap ONE cell to C3/C2 (plain argmin from the current
         served values, declared upper bound), Δnll on --map-windows windows.
         Ordering only.
  walk — greedy: try cells by measured cost-per-saved-bit; accept iff the JOINT
         nll (full --windows protocol) stays within budget; frontier printed
         at every accept (best-to-date, greppable).

  python rate_walk.py --container DIR --cache DIR --ids IDS.npz --budget 0.01 \
      [--overlay RECONVERT_WORK] [--map-windows 8] [--windows 31] [--fp 2.3071]
"""
import argparse, json, math, os, sys, time
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from profile_torch import ProfileTorch
from profile_sensitivity_map import quantize_gpu, cb_torch
from head_recode import load_cached
from fspec3.container import read_side
DT = torch.float64
TYPES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
STEP_BITS = {"C3": 0.5, "C2": 1.0}      # serialized bits/weight saved vs C4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--container", required=True)
    ap.add_argument("--cache", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--budget", type=float, required=True,
                    help="nll allowance over the starting artifact (nats); the walk runs to this limit")
    ap.add_argument("--tiers", default=None,
                    help="comma-separated nll thresholds (<= budget); the frontier snapshot at each is saved "
                         "(e.g. '0.01,0.02,0.04' = effectively-lossless / accepted-degradation / speculative-QAT). "
                         "Declared: a tier snapshot is the loose walk's prefix, not a dedicated tight walk")
    ap.add_argument("--overlay", default=None, help="layer_reconvert work dir (use its recoded values)")
    ap.add_argument("--map-windows", type=int, default=8)
    ap.add_argument("--windows", type=int, default=31)
    ap.add_argument("--ctx", type=int, default=512)
    ap.add_argument("--fp", type=float, default=2.3071)
    ap.add_argument("--out", default=None, help="write the accepted allocation json here")
    ap.add_argument("--map-cache", default=None,
                    help="json path: load the per-cell map if present, else compute and save it")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    arch = json.load(open(os.path.join(a.container, "arch.json")))
    c = read_side(a.container)
    params = load_cached(a.cache, dev)
    if a.overlay:
        for f in sorted(os.listdir(a.overlay)):
            if f.startswith("layer_") and f.endswith(".npz"):
                li = int(f[6:8]); z = np.load(os.path.join(a.overlay, f))
                for tn in TYPES:
                    if tn + ".w" in z:
                        params[f"layers.{li}.{tn}"] = torch.from_numpy(z[tn + ".w"].astype(np.float64)).to(dev)
        print(f"[overlay] reconvert values loaded from {a.overlay}", flush=True)
    side = {k: torch.tensor(np.asarray(v, np.float64), dtype=DT).to(dev) for k, v in c.side().items()
            if not k.endswith((".perm", ".gauge", ".diag_e", ".had4"))}
    if a.overlay:                                     # overlay biases too
        for f in sorted(os.listdir(a.overlay)):
            if f.startswith("layer_") and f.endswith(".npz"):
                li = int(f[6:8]); z = np.load(os.path.join(a.overlay, f))
                for tn in TYPES:
                    bk = f"layers.{li}.{tn}.bias"
                    if tn + ".b" in z and bk in side:
                        side[bk] = torch.from_numpy(z[tn + ".b"].astype(np.float64)).to(dev)
    fwd = ProfileTorch(arch, device=dev)
    ids = np.load(a.ids)["eval"].astype(np.int64)
    total_params = sum(v.numel() for v in params.values())

    def eval_nll(nwin):
        per = []
        with torch.no_grad():
            for w in range(nwin):
                seq = torch.tensor(ids[w * a.ctx:(w + 1) * a.ctx + 1], device=dev)
                per.append(float(fwd.nll(params, side, seq)))
        return float(np.mean(per))

    base_full = eval_nll(a.windows)
    base_map = eval_nll(a.map_windows)
    print(f"[start] nll {base_full:.4f} ({a.windows}w)  Δfp {base_full - a.fp:+.4f}  "
          f"budget +{a.budget}  4.005 bpw  {time.time()-t0:.0f}s", flush=True)

    cells = [("embed_tokens", None)] + [(f"layers.{li}.{tn}", None) for li in range(fwd.L) for tn in TYPES]
    vals_by_rc = {rc: cb_torch(rc, dev) for rc in ("C3", "C2")}

    def qval(name, rc):
        # no cache: holding every cell's quantized copy would be ~2 extra
        # models; the argmin re-encode of one tensor is seconds
        return quantize_gpu(params[name].to(torch.float32), vals_by_rc[rc]).to(DT)

    # --- map phase: single-cell probe costs on the map windows ---------------
    probes = None
    if a.map_cache and os.path.exists(a.map_cache):
        probes = json.load(open(a.map_cache))
        print(f"=== MAP loaded from {a.map_cache} ({len(probes)} probes) ===", flush=True)
    else:
        print(f"=== MAP ({len(cells)} cells x C3/C2, {a.map_windows} windows each) ===", flush=True)
        probes = []
        for i, (name, _) in enumerate(cells):
            npar = params[name].numel()
            for rc in ("C3", "C2"):
                savedw = params[name]
                params[name] = qval(name, rc)
                d = eval_nll(a.map_windows) - base_map
                params[name] = savedw
                bits = STEP_BITS[rc] * npar / total_params
                probes.append({"name": name, "rc": rc, "cost": d, "bits": bits,
                               "eff": d / bits if bits > 0 else float("inf")})
            if (i + 1) % 40 == 0:
                print(f"  [map] {i+1}/{len(cells)} cells  {time.time()-t0:.0f}s", flush=True)
        if a.map_cache:
            os.makedirs(os.path.dirname(a.map_cache) or ".", exist_ok=True)
            json.dump(probes, open(a.map_cache, "w"))
            print(f"[map] saved -> {a.map_cache}", flush=True)
    # Ordering rule (map-noise probe 2026-08-19, job 1025991): single-cell
    # costs below ~0.002 are NOT resolvable against the winner's-curse
    # selection bias at fine grain (135 cells with tiny/negative probe costs
    # composed to +0.26 joint, not the −0.22 additivity predicted). So for
    # ORDERING, floor |cost| at COST_FLOOR: cells at/below the floor rank by
    # bits saved (cheapest-per-bit = most bits), genuinely costly cells rank
    # by measured cost-per-bit. The exact joint gate in the walk decides.
    COST_FLOOR = 0.002
    for p in probes:
        p["eff"] = (max(p["cost"], COST_FLOOR)) / p["bits"] if p["bits"] > 0 else float("inf")
    probes.sort(key=lambda p: p["eff"])

    # --- λ-sweep (Lagrangian / budget-term-in-loss form, David 2026-08-19):
    # each cell independently picks argmin_class(cost + λ·bits) from the map;
    # one JOINT verification eval per λ. First-order (additivity assumed for
    # the allocation; the verify eval is exact and joint). Reported alongside
    # the greedy walk — the two should trace the same frontier.
    by_cell = {}
    for p in probes:
        by_cell.setdefault(p["name"], {})[p["rc"]] = p
    # DEMOTED (job 1025331): at 282-cell grain additivity FAILS (pred −0.22,
    # measured +0.26) — the λ allocation is NOT a valid allocator here; kept
    # as a 2-point additivity CHECK only. The greedy exact-gated walk decides.
    lam_report = []
    for lam in (0.2, 0.8):
        chosen = {}
        pred = 0.0; bits_saved = 0.0
        for name, opts in by_cell.items():
            best_rc, best_v = None, 0.0                      # staying C4 = 0
            for rc, p in opts.items():
                v = p["cost"] - lam * p["bits"]              # negative = worth it
                if v < best_v:
                    best_rc, best_v = rc, v
            if best_rc:
                chosen[name] = best_rc
                pred += opts[best_rc]["cost"]; bits_saved += opts[best_rc]["bits"]
        saved_state = {}
        for name, rc in chosen.items():
            saved_state[name] = params[name]
            params[name] = qval(name, rc)
        m = eval_nll(a.windows)
        for name, w in saved_state.items():
            params[name] = w
        lam_report.append((lam, m, 4.005 - bits_saved, len(chosen), pred))
        print(f"[λ={lam:4.2f}] joint nll {m:.4f} (Δstart {m - base_full:+.4f}; additive pred {pred:+.4f})  "
              f"bpw {4.005 - bits_saved:.3f}  {len(chosen)} cells  {time.time()-t0:.0f}s", flush=True)

    # --- walk phase: greedy, exact-gated on the full protocol ----------------
    print(f"=== WALK (greedy by floored cost/bit; accept iff JOINT nll <= start + {a.budget}; "
          f"the exact joint gate is the ONLY accept mechanism) ===", flush=True)
    alloc = {}                                       # name -> rc (accepted)
    bpw = 4.005
    cur = base_full
    limit = base_full + a.budget
    tiers = sorted(float(t) for t in a.tiers.split(",")) if a.tiers else []
    tier_snap = {}                                   # threshold -> snapshot dict
    rejects_in_row = 0
    PATIENCE = 40                                     # stop after this many consecutive rejects
    for p in probes:
        name, rc = p["name"], p["rc"]
        if alloc.get(name) == "C2" or (alloc.get(name) == "C3" and rc == "C3"):
            continue                                  # already at or below
        if cur + max(p["cost"], 0.0) > limit + 0.02:  # skip clearly-hopeless probes
            continue
        if rejects_in_row >= PATIENCE:
            print(f"[stop] {PATIENCE} consecutive rejects — frontier exhausted at this budget", flush=True)
            break
        savedw = params[name]
        params[name] = qval(name, rc)
        m = eval_nll(a.windows)
        if m <= limit:
            prev = alloc.get(name)
            alloc[name] = rc
            bpw -= p["bits"] - (STEP_BITS[prev] * params[name].numel() / total_params if prev else 0.0)
            cur = m
            print(f"[accept] {name} -> {rc}  nll {m:.4f} (Δstart {m - base_full:+.4f})  "
                  f"bpw {bpw:.3f}  {time.time()-t0:.0f}s", flush=True)
            rejects_in_row = 0
            for th in tiers:                          # last state within each tier
                if m <= base_full + th:
                    tier_snap[th] = {"nll": m, "bpw": bpw, "alloc": dict(alloc)}
        else:
            params[name] = savedw
            rejects_in_row += 1
            print(f"[reject] {name} -> {rc}  joint nll {m:.4f} > {limit:.4f}", flush=True)
    print(f"=== FRONTIER END: nll {cur:.4f} (Δfp {cur - a.fp:+.4f}, Δstart {cur - base_full:+.4f})  "
          f"bpw {bpw:.3f} (from 4.005)  {len(alloc)} cells dropped ===", flush=True)
    for th in tiers:
        s = tier_snap.get(th)
        if s:
            print(f"[tier +{th:.3f}] nll {s['nll']:.4f} (Δfp {s['nll'] - a.fp:+.4f})  bpw {s['bpw']:.3f}  "
                  f"{len(s['alloc'])} cells  [snapshot of the loose walk, declared]", flush=True)
        else:
            print(f"[tier +{th:.3f}] no accepted state within this tier", flush=True)
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump({"budget": a.budget, "base_nll": base_full, "final_nll": cur, "bpw": bpw,
                   "alloc": alloc,
                   "tiers": {str(th): tier_snap.get(th) for th in tiers}},
                  open(a.out, "w"), indent=1)
        print(f"[alloc] {a.out}", flush=True)


if __name__ == "__main__":
    main()

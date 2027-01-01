#!/usr/bin/env python3
"""RD class census for the 006 dense-model PTQ arms.

Parses a 002-harness stdout log and aggregates the per-tensor RD record
(lambda at the achieved mean bpw, plus the C0-/C0/C1/C2 class histogram)
by tensor family. Answers pre-registered E2: is gate_proj the most
rate-hungry family?

Rate-hunger metric: the EMERGENT bpw a family is allocated when rate is
free (the e arm). That is the direct, unit-free answer to "which family
wants the most bits", and it is the metric E2 is judged on.

Lambda is reported but is NOT comparable across families. In the target
arm it is bisected per tensor to hit a fixed bpw, so it carries the
units of that tensor's own distortion scale; in the emergent arm it is a
per-tensor heuristic (half the median per-bit marginal gain). Ranking
families by lambda therefore ranks their error magnitudes, not their
rate appetite -- the two orderings genuinely disagree here, and bpw is
the one that answers the question.

Text-log parsing only; no model, no torch. Safe to run locally.
"""

import argparse
import re
import statistics
from collections import defaultdict

HEADER = re.compile(r"^\[(\d+)/(\d+)\]\s+(\S+)\s+pruned\s+([\d.]+)%")
RDLINE = re.compile(
    r"^\s*RD: lam=([\d.eE+-]+)\s+mean-bpw=([\d.]+)\s+classes=(\S+)"
)

FAMILIES = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
]


def family_of(name: str) -> str:
    for fam in FAMILIES:
        if name.endswith(fam):
            return fam
    return "other:" + name


def parse(path):
    """Yield (tensor, lam, bpw, {class: count}) in log order."""
    recs = []
    pending = None
    with open(path) as fh:
        for line in fh:
            m = HEADER.match(line)
            if m:
                pending = m.group(3)
                continue
            m = RDLINE.match(line)
            if m and pending is not None:
                classes = {}
                for part in m.group(3).split(","):
                    k, _, v = part.partition(":")
                    classes[k] = int(v)
                recs.append((pending, float(m.group(1)), float(m.group(2)), classes))
                pending = None
    return recs


def census(recs):
    by_fam = defaultdict(list)
    for name, lam, bpw, classes in recs:
        by_fam[family_of(name)].append((name, lam, bpw, classes))

    rows = []
    for fam, items in by_fam.items():
        lams = [it[1] for it in items]
        tot = defaultdict(int)
        for it in items:
            for k, v in it[3].items():
                tot[k] += v
        n_rows = sum(tot.values())
        rows.append(
            {
                "family": fam,
                "n": len(items),
                "lam_med": statistics.median(lams),
                "lam_mean": statistics.fmean(lams),
                "lam_min": min(lams),
                "lam_max": max(lams),
                "bpw_mean": statistics.fmean([it[2] for it in items]),
                "c2_share": tot["C2"] / n_rows if n_rows else float("nan"),
                "c0m_share": tot["C0-"] / n_rows if n_rows else float("nan"),
                # ternary tensor-class profile rows (per-row depth class)
                "t2_share": tot["T2"] / n_rows if n_rows else float("nan"),
                "rows": n_rows,
            }
        )
    rows.sort(key=lambda r: r["bpw_mean"], reverse=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+", help="002-harness stdout log(s)")
    args = ap.parse_args()

    for path in args.logs:
        recs = parse(path)
        print(f"\n=== {path}  ({len(recs)} coded tensors) ===")
        rows = census(recs)
        print(
            f"{'family':<20} {'n':>4} {'lam_med':>9} {'lam_mean':>9} "
            f"{'lam_min':>8} {'lam_max':>8} {'bpw':>6} {'C2%':>7} {'C0-%':>7} {'T2%':>7}"
        )
        for r in rows:
            print(
                f"{r['family']:<20} {r['n']:>4} {r['lam_med']:>9.3f} "
                f"{r['lam_mean']:>9.3f} {r['lam_min']:>8.3f} {r['lam_max']:>8.3f} "
                f"{r['bpw_mean']:>6.3f} {100*r['c2_share']:>6.2f}% "
                f"{100*r['c0m_share']:>6.2f}% {100*r['t2_share']:>6.2f}%"
            )
        if rows:
            spread = rows[0]["bpw_mean"] - rows[-1]["bpw_mean"]
            print(f"\n  E2 check (metric: emergent bpw): most rate-hungry "
                  f"= {rows[0]['family']} at {rows[0]['bpw_mean']:.3f} bpw; "
                  f"family spread {spread:.3f} bpw")
            gate = next(
                (r for r in rows if r["family"] == "mlp.gate_proj"), None)
            if gate:
                rank = [r["family"] for r in rows].index("mlp.gate_proj") + 1
                gap = rows[0]["bpw_mean"] - gate["bpw_mean"]
                print(f"  gate_proj rank {rank}/{len(rows)} at "
                      f"{gate['bpw_mean']:.3f} bpw ({gap:+.3f} vs top)")
            by_lam = sorted(rows, key=lambda r: r["lam_med"], reverse=True)
            print(f"  (lambda ordering, NOT comparable across families: "
                  f"{by_lam[0]['family']} first)")


if __name__ == "__main__":
    main()

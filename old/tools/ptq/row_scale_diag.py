#!/usr/bin/env python3
"""Static 'which rows want to move?' diagnostic from a container.

Per coded row: octave occupancy of its LIVE chunks (0..3 inside the
row's menu), the ZERO fraction reported separately, the occupied octave
span, and saturation flags.

  python row_scale_diag.py <container.fsc> [--fp <model.safetensors>]

Defect record (2026-08-17). The first version of this tool lumped
octave 0 together with ZERO in one 'bottom-heavy' flag:

    if o[0] + o[4] > 0.5: bot += 1

so a healthy row with many small-but-live chunks at the bottom octave
was flagged identically to a row that had been mostly zeroed, and the
flag count was little more than a restatement of the ZERO fraction.
That is how audit item 32 came to read '1023/1024 rows bottom-saturated'
on gpt2 `wpe` as a mis-scaling. It is not one: with the source weights
attached, the 63% of chunks that decode to ZERO carry only 6% of the
tensor's squared error (they are genuinely near-zero weights), the
per-row exponent search is NOT boundary-limited (widening its menu from
e0+{-4..+1} to e0+{-12..+1} changes nothing at all), and forcing the
exponent lower makes SSE 11x worse because the large chunks then clip.
Measured cost of coding wpe at all: +0.0211 nats (experiment 008, PASS).

The lesson the tool now encodes: a ZERO fraction is NOT a materiality
signal on its own. Pass --fp to get one — the share of squared error
that actually sits in the zeroed chunks.
"""
import argparse
import collections
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "..", "..", "reference", "v3"))
from fspec3.container import read_container          # noqa: E402
from fspec3.fastenc import decode_tensor             # noqa: E402


def occupancy(rows):
    """(mean live-octave occupancy, ZERO fraction, span histogram, flags)."""
    occ = np.zeros(4)
    zfrac, spans = [], collections.Counter()
    flags = collections.Counter()
    for r in rows:
        live = [o for (o, cw) in r.syms if cw is not None]
        zfrac.append(1.0 - len(live) / len(r.syms))
        if not live:
            flags["all-dead"] += 1      # no live chunk, so no span
            continue
        h = np.bincount(live, minlength=4).astype(float)
        h /= h.sum()
        occ += h
        spans[max(live) - min(live)] += 1
        if h[3] > 0.5:
            flags["top-pinned"] += 1
        if h[0] > 0.5:
            flags["bottom-heavy"] += 1
        if zfrac[-1] > 0.5:
            flags["mostly-dead"] += 1
    live_rows = max(1, len(rows) - flags["all-dead"])
    return occ / live_rows, float(np.mean(zfrac)), spans, flags


def zero_error_share(rows, rc, W):
    """Share of squared error carried by chunks that decoded to ZERO,
    and SSE / tensor energy. The materiality signal a container alone
    cannot provide."""
    D = decode_tensor(rows, rc)
    if D.shape != W.shape:
        return None
    err = ((D - W) ** 2)
    sse = float(err.sum())
    energy = float((W * W).sum())
    R, C = W.shape
    Z = np.array([[cw is None for (_, cw) in r.syms] for r in rows])
    chunk_err = err.reshape(R, C // 4, 4).sum(axis=2)
    share = float(chunk_err[Z].sum()) / sse if sse > 0 else 0.0
    return sse, sse / max(energy, 1e-30), share


def match_source(store, name, shape):
    """Find the source tensor for a coded name, trying the bare name and
    name+'.weight', in stored and transposed orientation. Shape decides,
    so this works for both Conv1D (stored (in,out)) and Linear."""
    for key in (name, f"{name}.weight"):
        if key not in store:
            continue
        A = np.asarray(store[key], dtype=np.float64)
        if A.shape == shape:
            return A
        if A.T.shape == shape:
            return A.T.copy()
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("container")
    ap.add_argument("--fp", help="safetensors/npz of the ORIGINAL weights; "
                    "enables the error-share columns")
    args = ap.parse_args()

    coded, _, _ = read_container(args.container)
    store = {}
    if args.fp:
        if args.fp.endswith(".npz"):
            store = dict(np.load(args.fp))
        else:
            from safetensors import safe_open
            with safe_open(args.fp, framework="np") as f:
                store = {k: f.get_tensor(k) for k in f.keys()}

    nrows = sum(len(r) for r, _, _ in coded.values())
    print(f"{os.path.basename(args.container)}: {nrows} coded rows, "
          f"{len(coded)} tensors")
    if not store:
        print("NOTE: no --fp given. A ZERO fraction on its own is NOT a "
              "materiality signal — a row of genuinely near-zero weights "
              "and a row destroyed by window underflow look identical "
              "here. Pass --fp for the error share.")

    tot = collections.Counter()
    print(f"\n{'tensor':<28}{'rows':>6}{'cls':>5}{'ZERO':>7}"
          f"{'occupancy o0..o3':>26}{'span':>6}"
          + (f"{'SSE/energy':>12}{'err in ZEROs':>14}" if store else ""))
    for name, (rows, rc, _menu) in coded.items():
        occ, zf, spans, flags = occupancy(rows)
        tot.update(flags)
        tot["rows"] += len(rows)
        # modal occupied span over rows that have any live chunk
        span = str(max(spans, key=lambda k: spans[k])) if spans else "-"
        line = (f"{name:<28}{len(rows):>6}{rc:>5}{zf:>7.1%}"
                f"{str(np.round(occ, 2)):>26}{span:>6}")
        if store:
            W = match_source(store, name, (len(rows), 4 * len(rows[0].syms)))
            if W is None:
                line += f"{'source?':>12}{'-':>14}"
            else:
                r = zero_error_share(rows, rc, W)
                line += f"{r[1]:>12.4f}{r[2]:>14.1%}"
        print(line)

    print(f"\nflags over {tot['rows']} rows "
          f"(each counted independently — they are NOT alternatives):")
    for k, msg in (("top-pinned", ">50% of LIVE chunks at octave 3 — the row "
                                  "is against the top of its menu"),
                   ("bottom-heavy", ">50% of LIVE chunks at octave 0 — the "
                                    "row uses only the bottom octave"),
                   ("mostly-dead", ">50% of chunks ZERO — materiality "
                                   "UNKNOWN without --fp"),
                   ("all-dead", "every chunk ZERO")):
        print(f"  {k:<14}{tot[k]:>6} ({tot[k]/max(1,tot['rows']):>5.1%})  {msg}")


if __name__ == "__main__":
    main()

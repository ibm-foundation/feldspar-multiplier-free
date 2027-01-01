"""Support-cardinality census of a coded artifact (ingest 2026-08-21,
"pruning, support, and rate allocation" item 2).

Hypothesis under test: without a support constraint, the encoder's error
feedback assigns chunks to support patterns the codebook represents badly.
v3 sharpens this: the Appendix A unit table is 8 axis units (1-sparse) +
16 half-units (4-dense) — NO 2- or 3-sparse stratum — and the deep classes
C0-/C0 carry no tail digits, so a deep codeword is exactly unit x octave:
only 1-sparse and 4-dense chunk shapes are expressible at all.

This census reads the QAT decode cache (qatcache npz, tools/qat) — no
stream parse — and reports, per tensor class and aggregate:
  - leading-unit split: axis (1-sparse) vs dense (4-dense) vs ZERO
  - value-support split: nnz of the actual codeword value (tails included,
    so C1+ codewords can be intermediate)
Falsifier (per the note): if chunks sit overwhelmingly on expressible
shapes, the missing-stratum concern closes for this vehicle.

Usage: python support_census.py <qatcache.npz> [more...]
CPU, seconds per artifact (bincount over the cached index arrays).
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "reference", "v3"))
from fspec3.fastenc import _codebook            # noqa: E402
from fspec3.stream import CLASS_IDS             # noqa: E402

CNAME = {v: k for k, v in CLASS_IDS.items()}


def census(path):
    print(f"=== {os.path.basename(path)}")
    z = np.load(path, mmap_mode="r", allow_pickle=False)
    names = [str(x) for x in z["__names__"]]
    agg = {}                                    # (class) -> np bincount over nnz 0..4
    tot_chunks = 0
    for name in names:
        cls = np.asarray(z[name + ":c"])
        idx = np.asarray(z[name + ":i"])
        menu = int(z[name + ":m"][1])
        for cid in np.unique(cls):
            cn = CNAME[int(cid)]
            vals, _, _, _ = _codebook(cn, menu)
            nnz_of_code = (np.abs(np.asarray(vals)) > 1e-12).sum(1)   # (K,) in 0..4; ZERO -> 0
            rows = idx[cls == cid]
            h = np.bincount(nnz_of_code[rows.ravel()], minlength=5)
            key = cn
            agg[key] = agg.get(key, np.zeros(5, np.int64)) + h
            tot_chunks += rows.size
    print(f"  {tot_chunks/1e6:.0f}M chunks; value-support histogram (nnz of codeword):")
    grand = np.zeros(5, np.int64)
    for cn in sorted(agg):
        h = agg[cn]; n = h.sum(); grand += h
        pct = ", ".join(f"{k}-sparse {100.0*h[k]/n:.1f}%" for k in range(5) if h[k])
        print(f"    {cn:4s} ({n/1e6:7.1f}M): {pct}")
    n = grand.sum()
    print("  ALL : " + ", ".join(f"nnz={k}: {100.0*grand[k]/n:.2f}%" for k in range(5)))
    print("  read: mass at nnz=2/3 is only expressible via tail digits (C1+) or "
          "misfit (C0-/C0 have no tails) — the missing-stratum signature; "
          "mass concentrated at nnz∈{0,1,4} means the geometry fits this vehicle.")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        census(p)

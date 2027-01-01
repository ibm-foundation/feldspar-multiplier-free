"""How much of a per-row rate-class assignment does the row exponent explain?

Feasibility gate for TAG-FREE per-row allocation (deep-rate 002): a decoder
can see a row's dyadic exponent BEFORE its symbols, so a per-tensor
exponent->class map could replace the stored 8-bit-per-row class tag. That
map can only reproduce assignments that are a function of the exponent —
this script measures, on a per-row (RDMODE) container, how close the free
assignment already is to one.

Per coded tensor and in aggregate:
  - rows, distinct exponents, distinct classes
  - agreement: fraction of rows whose class equals the majority class of
    their exponent bin (= accuracy of the BEST per-tensor e->class map)
  - H(class|e) in bits/row (residual tag information a map cannot carry)
  - payload shift if every row were forced to its bin's majority class
    (rate movement of the constraint; distortion cost is NOT measured here
    — that needs the allocator's cost matrix, priced in a search re-run)

Usage: python rd_tagfree_analysis.py <container.fsc> [more containers...]
CPU only; runtime is dominated by the stream decode (~30-60 min per 3B
container, single-threaded).
"""
import math
import os
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "reference", "v3"))
from fspec3.container import iter_coded            # noqa: E402

# per-chunk payload widths by class, codeword payload only (matches the
# RDMODE ladder table in gpu_ptq_search.py; /4 -> bpw). Ternary
# tensor-class profile entries (T1/T2 = 4*log2 3, 4*log2 5) so a ternary
# container analyzes instead of KeyError-ing (sleepy-clarke review).
RD_BITS = {"C0-": 6.60, "C0": 7.59, "C1": 9.59, "C2": 11.59, "C3": 13.59, "C4": 15.59,
           "T1": 6.34, "T2": 9.29}


def analyze(path):
    print(f"=== {path}")
    tot_rows = tot_agree = 0
    tot_h = 0.0                      # sum over rows of H(class|e) contribution
    tot_bits = tot_bits_forced = 0.0
    for name, rows, rc_default, _menu in iter_coded(path):
        by_e = defaultdict(Counter)  # e -> Counter(class)
        for r in rows:
            by_e[r.e][r.rc or rc_default] += 1
        # payload shift below weights RD_BITS (per chunk) per ROW: exact for
        # the relative % since every row in a tensor has the same chunk count
        n = sum(sum(c.values()) for c in by_e.values())
        classes = Counter()
        agree = 0
        h = 0.0
        bits = bits_forced = 0.0
        for e, cnt in by_e.items():
            maj, majn = cnt.most_common(1)[0]
            agree += majn
            ne = sum(cnt.values())
            for cls, k in cnt.items():
                classes[cls] += k
                p = k / ne
                h += -k * math.log2(p)                     # ne * H contribution
                bits += k * RD_BITS[cls]
                bits_forced += k * RD_BITS[maj]
        if len(classes) > 1:                               # mixed tensors only in the detail
            print(f"  {name}: rows {n}, e-bins {len(by_e)}, classes {dict(classes)}, "
                  f"agree {agree/n:.3f}, H(class|e) {h/n:.3f} b/row, "
                  f"forced-map payload shift {(bits_forced-bits)/bits*100:+.2f}%")
        tot_rows += n
        tot_agree += agree
        tot_h += h
        tot_bits += bits
        tot_bits_forced += bits_forced
    print(f"  AGGREGATE: rows {tot_rows}, agree {tot_agree/tot_rows:.4f}, "
          f"H(class|e) {tot_h/tot_rows:.4f} b/row (stored tag: 8 b/row), "
          f"forced-map payload shift {(tot_bits_forced-tot_bits)/tot_bits*100:+.3f}%")
    print(f"  read: agree near 1 and shift near 0 -> a per-tensor e->class map "
          f"reproduces the free assignment and tag-free is near-free; "
          f"low agree -> the tag carries real information beyond the exponent.")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        analyze(p)

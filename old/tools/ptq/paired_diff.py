#!/usr/bin/env python3
"""Paired comparison of two harness runs from their PER-WINDOW lines:
  python paired_diff.py <logA> <logB> [key=dyadic|quantized]
Prints mean(A-B) over eval windows and its s.e.m. (paired), plus each
run's own delta vs fp32. A and B must share the eval windows (they do:
same fixture, same ctx)."""
import json, re, sys
def load(f):
    txt = open(f, errors="replace").read()
    m = re.search(r"^PER-WINDOW (\{.*\})$", txt, re.M)
    d = json.loads(m.group(1))
    q = d.get("dyadic") or d.get("quantized")
    return d["fp32"], q
fa, qa = load(sys.argv[1]); fb, qb = load(sys.argv[2])
assert len(qa) == len(qb) == len(fa)
import statistics as st
da = [x - y for x, y in zip(qa, fa)]; db = [x - y for x, y in zip(qb, fb)]
diff = [x - y for x, y in zip(qa, qb)]
n = len(diff)
print(f"A: delta {st.mean(da):+.4f}   B: delta {st.mean(db):+.4f}   A-B: {st.mean(diff):+.4f} +- {st.stdev(diff)/n**0.5:.4f} (paired s.e.m., n={n})")

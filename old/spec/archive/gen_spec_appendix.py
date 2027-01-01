#!/usr/bin/env python3
"""Generate spec Appendix A/B data from the normative reference implementation.

Outputs label_table.json + example.json/.fs into the directory given as
argv[1]; the tables in feldspar-codec-spec-v2.md Appendix A/B were produced
from (and are checked against) these. Run with the repo venv python.
"""
import sys, json, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code", "core"))
import numpy as np
from feldspar_boolean import LABELS, ELT, CONJ
import feldspar_quant as qq

def pack(lab):
    o, s, p, t = lab
    return (o << 5) | (s << 4) | (p << 2) | t

# ---- Appendix A: the 48-label codebook -------------------------------------
rows = []
for lab in LABELS:
    o, s, p, t = lab
    code = pack(lab)
    d = ELT[lab]
    true = tuple(c / 2 for c in d)
    def fmt(x):
        return f"{int(x)}" if x == int(x) else ("1/2" if x == 0.5 else "-1/2")
    rows.append({
        "code": code,
        "bits": f"{code:06b}",
        "ospt": f"({o},{s},{p},{t})",
        "doubled": str(tuple(d)),
        "true": "(" + ", ".join(fmt(c) for c in true) + ")",
        "conj": pack(CONJ[lab]),
    })
json.dump(rows, open(sys.argv[1] + "/label_table.json", "w"), indent=0)

# ---- Appendix B: worked .fs example ----------------------------------------
# 1 row x 8 cols = 2 chunks; single stage; fixed scale 1.0 so records are
# fully determined by the chunk values.
W = np.array([[1.0, 0.0, 0.0, 0.0,        # exactly 2^0 * (+1)  -> e_0, k=8
               0.25, 0.25, 0.25, 0.25]])  # exactly 2^-1 * omega -> (1,1,1,1)/2
q = qq.quantize_weight(W, error_feedback=False, stages=1, fixed_scales=[1.0])
buf_path = sys.argv[1] + "/example.fs"
qq.fs_write(buf_path, q, list(W.shape))
raw = open(buf_path, "rb").read()
r = qq.fs_read(buf_path)
ex = {
    "W": W.tolist(),
    "labels": q["labels"].tolist(),
    "kexp": q["kexp"].tolist(),
    "scales": [float(s) for s in q["scales"]],
    "What": q["What"].tolist(),
    "roundtrip_What": r["What"].tolist(),
    "file_hex": raw.hex(),
    "file_len": len(raw),
}
# decode the two 10-bit records by hand to confirm the packing statement
lab0 = int(q["labels"][0, 0, 0]); k0 = int(q["kexp"][0, 0, 0])
lab1 = int(q["labels"][0, 0, 1]); k1 = int(q["kexp"][0, 0, 1])
rec0 = lab0 | (k0 << 6); rec1 = lab1 | (k1 << 6)
nd = len(W.shape)
payload = raw[4 + 4*(3+nd) + 4*1:]  # magic + (nd+3) int32 header + S fp32 scales
bits = []
for byte in payload:
    for i in range(8):
        bits.append((byte >> i) & 1)
def bits_to_int(bs):
    return sum(b << i for i, b in enumerate(bs))
assert bits_to_int(bits[0:10]) == rec0 and bits_to_int(bits[10:20]) == rec1
ex["rec0"] = rec0; ex["rec1"] = rec1
ex["payload_hex"] = payload.hex()
json.dump(ex, open(sys.argv[1] + "/example.json", "w"), indent=1)
print("labels:", q["labels"], "kexp:", q["kexp"], "scale:", q["scales"])
print("recon exact:", np.allclose(q["What"], W), np.allclose(r["What"], W))
print("file bytes:", len(raw), raw.hex())

# ---- sec 7.5 QK identity check (coded-coded inner product) ------------------
# S_qk = (2 * Re_dbl(conj(rho1) * ELT[L'] * rho2)) << (t1+t2+c) == 4*<Q1,Q2>
import random
from feldspar_boolean import factorize, label_mul, qmul, qconj
random.seed(7)
checked = 0
for _ in range(2000):
    Q1 = tuple(random.randint(-9, 9) for _ in range(4))
    Q2 = tuple(random.randint(-9, 9) for _ in range(4))
    if Q1 == (0, 0, 0, 0) or Q2 == (0, 0, 0, 0):
        continue
    D1, D2 = tuple(2 * c for c in Q1), tuple(2 * c for c in Q2)
    t1, v1, r1 = factorize(D1)
    t2, v2, r2 = factorize(D2)
    Lp, c = label_mul(CONJ[v1], v2)
    S = qmul(qmul(qconj(r1), ELT[Lp]), r2)[0] << 1
    assert (S << (t1 + t2 + c)) == sum(a * b for a, b in zip(D1, D2))
    checked += 1
print(f"sec 7.5 QK identity: verified on {checked} random chunk pairs")

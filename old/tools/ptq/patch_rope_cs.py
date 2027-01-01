#!/usr/bin/env python3
"""Surgically rebuild the `rope_cs` dyad in an exact-profile container.

The RoPE table export (gpu_ptq_search P2_PROFILE, fixed in this commit) wrote
`numerator/4096` for each entry, assuming the reduced Fraction's denominator is
always 4096 — so cos(0)=Fraction(1,1) was stored as 1/4096, zeroing the identity
rotation. Every other tensor in the container is correct, so re-exporting the
whole 3B is wasteful: this rewrites ONLY dyad/rope_cs.dyad with float() of the
reduced Fraction. Same entry count -> same file bytes -> manifest unchanged. The
result is bit-identical to what the fixed export would produce.

  python patch_rope_cs.py CONTAINER.fsc            # patch in place (backs up)
  python patch_rope_cs.py CONTAINER.fsc --check     # report only, no write
"""
import argparse, json, os, shutil, sys
from fractions import Fraction
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from fspec3 import profile as P
from fspec3.container import _read_dyad, _write_dyad, f32_to_dyad, dyad_to_f32


def rope_cs_dims(cdir):
    """(dh, npos) for rope_cs, from arch.json + the stored file length."""
    arch = json.load(open(os.path.join(cdir, "arch.json")))
    dh = arch.get("head_dim") or arch["hidden_size"] // arch["num_attention_heads"]
    theta = float(arch.get("rope_theta", 10000.0))
    path = os.path.join(cdir, "dyad", "rope_cs.dyad")
    n = os.path.getsize(path) // 5            # 5 bytes/entry (int32 m + int8 e)
    per = (dh // 2) * 2
    assert n % per == 0, f"rope_cs length {n} not a multiple of {per}"
    return dh, theta, n // per


def build_fixed(dh, theta, npos, f_r=12):
    th = Fraction(str(theta))
    tab = P.rope_table(th.numerator, th.denominator, dh, npos, f_r)
    cs = np.zeros((npos * (dh // 2) * 2,), np.float32)
    for pp in range(npos):
        for i in range(dh // 2):
            c_, s_ = tab[pp][i]
            cs[(pp * (dh // 2) + i) * 2] = np.float32(float(c_))
            cs[(pp * (dh // 2) + i) * 2 + 1] = np.float32(float(s_))
    return cs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("container", help="path to the .fsc container directory")
    ap.add_argument("--check", action="store_true", help="report only, do not write")
    a = ap.parse_args()
    cdir = a.container
    path = os.path.join(cdir, "dyad", "rope_cs.dyad")
    dh, theta, npos = rope_cs_dims(cdir)
    n = npos * (dh // 2) * 2
    old = dyad_to_f32(_read_dyad(path, n))
    fixed = build_fixed(dh, theta, npos)
    # position 0, pair 0 is the identity: cos=1, sin=0
    c00_old, s00_old = float(old[0]), float(old[1])
    c00_new, s00_new = float(fixed[0]), float(fixed[1])
    changed = int(np.count_nonzero(old != fixed))
    print(f"container {cdir}")
    print(f"  dh={dh} theta={theta} npos={npos}  rope_cs entries={n}")
    print(f"  pos0 pair0: stored (cos {c00_old}, sin {s00_old}) -> fixed (cos {c00_new}, sin {s00_new})")
    print(f"  entries changed: {changed}/{n}")
    if a.check:
        print("  --check: no write"); return 0
    if changed == 0:
        print("  already correct: nothing to write"); return 0
    bak = path + ".buggy.bak"
    if not os.path.exists(bak):
        shutil.copy2(path, bak); print(f"  backed up buggy table -> {bak}")
    d = f32_to_dyad(fixed)                     # asserts exact f32 round-trip
    _write_dyad(path, d)
    # self-check: read back, must equal the fixed f32 and match rope_table exactly
    rb = dyad_to_f32(_read_dyad(path, n))
    assert np.array_equal(rb, fixed), "readback != fixed"
    assert float(rb[0]) == 1.0 and float(rb[1]) == 0.0, "pos0 not identity after write"
    print(f"  WROTE rope_cs.dyad ({os.path.getsize(path)} bytes, unchanged size); readback verified")
    return 0


if __name__ == "__main__":
    sys.exit(main())

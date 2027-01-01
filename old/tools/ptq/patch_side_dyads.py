#!/usr/bin/env python3
"""Surgically write settled side dyads (side_settle.py output: one <name>.npy
per tensor, float32) into an exact-profile container. Each tensor keeps its
dims, so the manifest is untouched; every written dyad is backed up and read
back bit-equal. Refuses a tensor whose npy shape differs from the manifest.

  python patch_side_dyads.py CONTAINER.fsc SETTLE_OUT_DIR [--check]
"""
import argparse, os, re, shutil, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from fspec3.container import _read_dyad, _write_dyad, f32_to_dyad, dyad_to_f32


def _safe(name):
    return re.sub(r"[^0-9A-Za-z_]", "_", name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("container"); ap.add_argument("settle_dir")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    man = {}
    for line in open(os.path.join(a.container, "manifest.tsv")):
        f = line.rstrip("\n").split("\t")
        if f[0] == "dyad":
            _, name, rel, d0, d1 = f[:5]
            man[name] = (rel, int(d0), int(d1))
    files = [f for f in os.listdir(a.settle_dir) if f.endswith(".npy") and not f.endswith(".row_e_delta.npy")]
    print(f"{len(files)} settled side tensors in {a.settle_dir}", flush=True)
    n_written = 0; n_changed_vals = 0
    for f in sorted(files):
        name = f[:-4].replace("__", "/")
        if name not in man:
            print(f"  SKIP {name}: not a dyad in the manifest"); continue
        rel, d0, d1 = man[name]
        n = d0 * (d1 if d1 else 1)
        new = np.load(os.path.join(a.settle_dir, f)).astype(np.float32).reshape(-1)
        assert new.size == n, f"{name}: npy {new.size} vs manifest {n}"
        path = os.path.join(a.container, rel)
        old = dyad_to_f32(_read_dyad(path, n))
        ch = int(np.count_nonzero(old != new)); n_changed_vals += ch
        if a.check:
            print(f"  {name}: {ch}/{n} values change  (max|Δ| {np.abs(old-new).max():.3e})"); continue
        bak = path + ".presettle.bak"
        if not os.path.exists(bak):
            shutil.copy2(path, bak)
        _write_dyad(path, f32_to_dyad(new))
        rb = dyad_to_f32(_read_dyad(path, n))
        assert np.array_equal(rb, new), f"{name}: readback != settled"
        n_written += 1
    if a.check:
        print(f"--check: {n_changed_vals} values would change across {len(files)} tensors; no write"); return 0
    print(f"WROTE {n_written} side dyads ({n_changed_vals} values changed); every readback bit-equal; "
          f"backups *.presettle.bak; manifest untouched", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

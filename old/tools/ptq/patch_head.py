#!/usr/bin/env python3
"""Surgically replace the lm_head coded stream in an exact-profile container
with the record-machinery recode (head_recode.py --record-only output: the
(e, idx) rows npz + the accepted dequantized values npy). Same rows/cols/
class/menu -> the manifest line is untouched. Backs up the old stream, decodes
the WRITTEN stream back from disk and asserts bit-equality with the accepted
values, and refreshes the decode cache's lm_head.npy so cached evals see the
new head.

  python patch_head.py CONTAINER.fsc ROWS.npz VALUES.npy [--cache DIR] [--check]
"""
import argparse, os, shutil, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "reference", "v3"))
from fspec3.container import read_side
from fspec3.stream import write_fs3, read_fs3
from fspec3.encode import RowEncoding, canonicalize_row
from fspec3.fastenc import decode_tensor, _codebook


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("container")
    ap.add_argument("rows_npz")
    ap.add_argument("values_npy")
    ap.add_argument("--cache", default=None)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    z = np.load(a.rows_npz, allow_pickle=False)
    e, idx, rc = z["e"], z["idx"], str(z["rc"])
    vals_ref = np.load(a.values_npy).astype(np.float64)
    R, nch = idx.shape
    # manifest line for lm_head (must match; unchanged)
    man = os.path.join(a.container, "manifest.tsv")
    line = [l for l in open(man) if l.startswith("coded\tlm_head\t")]
    assert len(line) == 1, "lm_head coded line not found"
    _, _, rel, rows_n, cols_n, klass, menu = line[0].rstrip("\n").split("\t")
    assert int(rows_n) == R and int(cols_n) == 4 * nch and klass == rc, \
        f"manifest ({rows_n}x{cols_n} {klass}) vs recode ({R}x{4*nch} {rc})"
    menu = int(menu)
    _, syms, _, _ = _codebook(rc, menu)
    print(f"lm_head: {R}x{4*nch} {rc} menu {menu}; building rows…", flush=True)
    rows = [canonicalize_row(RowEncoding(e=int(e[r]), syms=[syms[i] for i in idx[r]]))
            for r in range(R)]
    # value check BEFORE writing: rows must decode to the accepted values
    dec = np.asarray(decode_tensor(rows, rc, menu), np.float64)
    assert dec.shape == vals_ref.shape
    m = np.abs(dec - vals_ref).max()
    print(f"rows decode vs accepted values: max |Δ| = {m}", flush=True)
    assert m == 0.0, "rows do not reproduce the accepted head values"
    if a.check:
        print("--check: no write"); return 0
    c = read_side(a.container)
    blob = write_fs3(rows, rc, attn=c.attn, menu_id=menu)
    path = os.path.join(a.container, rel)
    bak = path + ".plain.bak"
    if not os.path.exists(bak):
        shutil.copy2(path, bak); print(f"backed up plain head -> {bak}", flush=True)
    with open(path, "wb") as f:
        f.write(blob)
    # from-disk verify: read the stream back, decode, compare
    with open(path, "rb") as f:
        rows2, rc2, menu2, _ = read_fs3(f.read())
    assert rc2 == rc and menu2 == menu and len(rows2) == R
    dec2 = np.asarray(decode_tensor(rows2, rc, menu), np.float64)
    assert np.array_equal(dec2, vals_ref), "from-disk decode != accepted values"
    print(f"WROTE {rel} ({len(blob)} bytes); from-disk decode verified bit-equal", flush=True)
    if a.cache:
        np.save(os.path.join(a.cache, "lm_head.npy"), vals_ref.astype(np.float32))
        print(f"decode cache refreshed: {a.cache}/lm_head.npy", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

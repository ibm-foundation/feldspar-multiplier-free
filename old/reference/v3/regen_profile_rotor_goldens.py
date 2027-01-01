#!/usr/bin/env python3
"""Regenerate runtime/lm-rs/coded/tests/profile_rotor_goldens.tsv from the fixed
reference. rotor_apply (quaternion mul+add) and softmax2 (exp2+recip+add) both
go through Dy.add, so their pinned outputs changed with the guard fix. Inputs
(g,p for rotor; the fixed chunk; the score lists for softmax) are preserved;
only the output columns are recomputed. unit_power is add-free but recomputed
for consistency.

  python regen_profile_rotor_goldens.py [--check]
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fspec3 import profile as P

TSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "..", "runtime", "lm-rs", "coded", "tests", "profile_rotor_goldens.tsv")
# the fixed chunk the Rust test rotates (tests/profile_rotor.rs)
CH = [P.Dy(3, -2), P.Dy(-5, -3), P.Dy(7, -1), P.Dy(-1, -4)]


def me(d):
    m, e = d.norm()
    return f"{m}\t{-e}"


def main():
    check = "--check" in sys.argv
    out, changed = [], 0
    for line in open(TSV):
        s = line.rstrip("\n")
        if not s:
            out.append(s); continue
        f = s.split("\t")
        if f[0] == "rotor":
            g, p = int(f[1]), int(f[2])
            r = P.rotor_apply(g, p, CH)
            up = P.unit_power(g, p)
            new = "\t".join(["rotor", f[1], f[2]] + [me(r[i]) for i in range(4)] + [str(up)])
        else:  # softmax
            sc = [P.Dy(int(n), -int(d)) for n, d in (t.split("/") for t in f[1].split(","))]
            w = P.softmax2(sc)
            new = "\t".join([f[0], f[1]] + [me(wi) for wi in w])
        if new != s:
            changed += 1
            if check:
                print(f"  {f[0]} {f[1]} {f[2] if f[0]=='rotor' else ''}")
        out.append(new)
    print(f"{changed} rows changed" + (" (--check: no write)" if check else ""))
    if not check and changed:
        open(TSV, "w").write("\n".join(out) + "\n")
        print(f"wrote {TSV}")


if __name__ == "__main__":
    main()

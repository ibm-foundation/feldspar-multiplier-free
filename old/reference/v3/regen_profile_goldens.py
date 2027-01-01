#!/usr/bin/env python3
"""Regenerate runtime/lm-rs/coded/tests/profile_goldens.tsv from the reference
procedures in fspec3.profile. Constants (c) and seeds (r/s) do not use add and
are unchanged; the procedure rows (recip/rsqrt/exp2/silu2) go through Dy.add
(x-floor(x), 2-dp*y, 1+exp2(-u)) and are recomputed with the fixed guard.

Row format (tab): the want columns store (m, -e) of the NORMALIZED output, so
the Rust `dy(m,e)->Dy{m,-e}` reads back the same value. Only the two want
columns of procedure rows change; inputs and c/r/s rows are preserved verbatim.

  python regen_profile_goldens.py            # rewrite in place
  python regen_profile_goldens.py --check    # report changed rows, no write
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fspec3 import profile as P

TSV = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "..", "..", "runtime", "lm-rs", "coded", "tests", "profile_goldens.tsv")
PROC = {"recip": P.recip, "rsqrt": P.rsqrt, "exp2": P.exp2, "silu2": P.silu2}


def main():
    check = "--check" in sys.argv
    out, changed = [], 0
    for line in open(TSV):
        s = line.rstrip("\n")
        if not s:
            out.append(s); continue
        f = s.split("\t")
        if f[0] in PROC:
            x = P.Dy(int(f[1]), int(f[2]))
            y = PROC[f[0]](x)
            m, e = y.norm()                       # (odd mantissa, exponent)
            new = f"{f[0]}\t{f[1]}\t{f[2]}\t{m}\t{-e}"
            if new != s:
                changed += 1
                if check:
                    print(f"  {f[0]}({f[1]}*2^{f[2]}): {f[3]},{f[4]} -> {m},{-e}")
            out.append(new)
        else:
            out.append(s)                          # c / r / s rows verbatim
    print(f"{changed} procedure rows changed" + (" (--check: no write)" if check else ""))
    if not check and changed:
        open(TSV, "w").write("\n".join(out) + "\n")
        print(f"wrote {TSV}")


if __name__ == "__main__":
    main()

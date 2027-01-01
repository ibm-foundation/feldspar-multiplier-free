#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Generate bit-exact SystemVerilog fixed ROM modules for Twindragon / Feldspar
Code-to-Code `gemv_coded` (T=0 2.0 bpw and T=2 3.0 bpw), directly cross-checked
against `feldspar-refresh/src/reference.c` and `coded_permute.h`.

Canonical sign-folding bijection on the 48 Hurwitz directions (t in {0,1}, u in {0..23}):
  For u < 8  (axes +-e_j):        idx_u = u >> 1 (0..3),          sgn = u & 1
  For u >= 8 (half-int p = u-8):
    if p < 8:                     idx_u = 4 + p (4..11),          sgn = 0
    else:                         idx_u = 4 + (p ^ 15) (4..11),   sgn = 1
  Canonical index = t * 12 + idx_u  in {0..23}.
  Antipodal property (verified 0 errors):
    an[row_full][col_full] = (row_sgn ^ col_sgn ? -1 : +1) * an_canon[row_idx][col_idx]
    bn[row_full][t*16 + dd] = (row_sgn ? -1 : +1) * bn_canon[row_idx][t*16 + dd]
"""

import os
import subprocess
import tempfile

# Checkout of the C reference implementation that the ROM tables are dumped from.
REFRESH_DIR = os.environ.get("TWINDRAGON_C_REFERENCE", "reference")
OUT_DIR = os.path.dirname(os.path.abspath(__file__))

C_DUMPER = r'''
#include <stdio.h>
#include <stdint.h>
#include "feldspar.h"
#include "coded_permute.h"

static void canon_to_tu(int idx, int *t, int *u) {
    *t = idx / 12;
    int iu = idx % 12;
    if (iu < 4) *u = iu * 2;
    else        *u = 8 + (iu - 4);
}

static void tu_to_canon(int t, int u, int *idx, int *sgn) {
    int iu;
    if (u < 8) {
        iu = u >> 1;
        *sgn = u & 1;
    } else {
        int p = u - 8;
        if (p < 8) { iu = 4 + p; *sgn = 0; }
        else       { iu = 4 + (p ^ 15); *sgn = 1; }
    }
    *idx = t * 12 + iu;
}

int main(void) {
    cdp_table g0, g2;
    if (!cdp_build_table(&g0, 0) || !cdp_build_table(&g2, 2)) {
        fprintf(stderr, "cdp_build_table failed\n");
        return 1;
    }

    int an0[24][24], an2[24][24], bn2[24][32];
    for (int r = 0; r < 24; r++) {
        int rt, ru; canon_to_tu(r, &rt, &ru);
        int rf = rt * 24 + ru;
        for (int c = 0; c < 24; c++) {
            int ct, cu; canon_to_tu(c, &ct, &cu);
            int cf = ct * 24 + cu;
            an0[r][c] = g0.an[rf][cf];
            an2[r][c] = g2.an[rf][cf];
        }
        for (int d = 0; d < 32; d++) {
            bn2[r][d] = g2.bn[rf][d];
        }
    }

    // Exhaustively verify reconstruction against full 48x48 and 48x32 tables
    for (int rt = 0; rt < 2; rt++)
      for (int ru = 0; ru < 24; ru++) {
          int ridx, rsgn; tu_to_canon(rt, ru, &ridx, &rsgn);
          int rf = rt * 24 + ru;
          for (int ct = 0; ct < 2; ct++)
            for (int cu = 0; cu < 24; cu++) {
                int cidx, csgn; tu_to_canon(ct, cu, &cidx, &csgn);
                int cf = ct * 24 + cu;
                int s = (rsgn ^ csgn) ? -1 : 1;
                if (s * an0[ridx][cidx] != g0.an[rf][cf]) return 2;
                if (s * an2[ridx][cidx] != g2.an[rf][cf]) return 3;
            }
          for (int d = 0; d < 32; d++) {
              int s = rsgn ? -1 : 1;
              if (s * bn2[ridx][d] != g2.bn[rf][d]) return 4;
          }
      }

    printf("AN0\n");
    for (int r = 0; r < 24; r++) {
        for (int c = 0; c < 24; c++) printf("%d%s", an0[r][c], c == 23 ? "\n" : " ");
    }
    printf("AN2\n");
    for (int r = 0; r < 24; r++) {
        for (int c = 0; c < 24; c++) printf("%d%s", an2[r][c], c == 23 ? "\n" : " ");
    }
    printf("BN2\n");
    for (int r = 0; r < 24; r++) {
        for (int c = 0; c < 32; c++) printf("%d%s", bn2[r][c], c == 31 ? "\n" : " ");
    }
    return 0;
}
'''

def fetch_tables():
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "dump_rom.c")
        exe = os.path.join(td, "dump_rom")
        with open(src, "w") as f:
            f.write(C_DUMPER)
        subprocess.check_call([
            "cc", "-O2",
            f"-I{REFRESH_DIR}/include",
            f"-I{REFRESH_DIR}/src",
            src,
            f"{REFRESH_DIR}/src/reference.c",
            "-o", exe,
        ])
        out = subprocess.check_output([exe], text=True)
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    idx = 0
    tables = {}
    for name, nrows in [("AN0", 24), ("AN2", 24), ("BN2", 24)]:
        assert lines[idx] == name, f"Expected {name}, got {lines[idx]}"
        idx += 1
        rows = []
        for _ in range(nrows):
            rows.append([int(x) for x in lines[idx].split()])
            idx += 1
        tables[name] = rows
    return tables

def pack_row_hex(vals, bits):
    mask = (1 << bits) - 1
    acc = 0
    for i, v in enumerate(vals):
        acc |= (v & mask) << (i * bits)
    total_bits = len(vals) * bits
    hex_digits = (total_bits + 3) // 4
    return f"{total_bits}'h{acc:0{hex_digits}x}"

def write_rom_t0(an0):
    path = os.path.join(OUT_DIR, "twindragon_coded_rom_t0.sv")
    lines = [
        "// =============================================================================",
        "// Auto-generated by gen_coded_rom.py — DO NOT EDIT BY HAND",
        "// Verified 100% bit-exact against feldspar-refresh `cdp_build_table(T=0)`.",
        "//",
        "// Sign-folded 24x24x4-bit fixed code-to-code inner-product ROM (`an` in [-4,+4]).",
        "// Output: 96-bit packed row (24 signed 4-bit entries: entry c at [c*4 +: 4]).",
        "// Synthesizes to ~48 LUT6s (0 BRAM, 0 DSP, 0 runtime activation adders).",
        "// =============================================================================",
        "`timescale 1ns/1ps",
        "",
        "module twindragon_coded_rom_t0 (",
        "    input  logic [4:0]   row_idx,   // Canonical activation code 0..23",
        "    output logic [95:0]  an_row     // 24 x signed 4-bit entries",
        ");",
        "",
        "    always_comb begin",
        "        case (row_idx)",
    ]
    for r, row in enumerate(an0):
        lines.append(f"            5'd{r:2d}: an_row = {pack_row_hex(row, 4)};")
    lines += [
        "            default: an_row = 96'h0;",
        "        endcase",
        "    end",
        "",
        "endmodule",
        "",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {path}")

def write_rom_t2(an2, bn2):
    path = os.path.join(OUT_DIR, "twindragon_coded_rom_t2.sv")
    lines = [
        "// =============================================================================",
        "// Auto-generated by gen_coded_rom.py — DO NOT EDIT BY HAND",
        "// Verified 100% bit-exact against feldspar-refresh `cdp_build_table(T=2)`.",
        "//",
        "// Sign-folded T=2 (3.0 bpw) fixed code-to-code ROM:",
        "//   - an_row: 24 x signed 5-bit unit entries   (`an` in [-8,+8], 120 bits)",
        "//   - bn_row: 32 x signed 4-bit digit-pair entries (`bn` in [-6,+6], 128 bits)",
        "// =============================================================================",
        "`timescale 1ns/1ps",
        "",
        "module twindragon_coded_rom_t2 (",
        "    input  logic [4:0]    row_idx,   // Canonical activation code 0..23",
        "    output logic [119:0]  an_row,    // 24 x signed 5-bit entries",
        "    output logic [127:0]  bn_row     // 32 x signed 4-bit entries (t*16 + d1*4 + d0)",
        ");",
        "",
        "    always_comb begin",
        "        case (row_idx)",
    ]
    for r in range(24):
        lines.append(f"            5'd{r:2d}: begin")
        lines.append(f"                an_row = {pack_row_hex(an2[r], 5)};")
        lines.append(f"                bn_row = {pack_row_hex(bn2[r], 4)};")
        lines.append("            end")
    lines += [
        "            default: begin",
        "                an_row = 120'h0;",
        "                bn_row = 128'h0;",
        "            end",
        "        endcase",
        "    end",
        "",
        "endmodule",
        "",
    ]
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"Wrote {path}")

if __name__ == "__main__":
    tables = fetch_tables()
    write_rom_t0(tables["AN0"])
    write_rom_t2(tables["AN2"], tables["BN2"])
    print("All coded ROMs generated and verified against feldspar-refresh C reference.")

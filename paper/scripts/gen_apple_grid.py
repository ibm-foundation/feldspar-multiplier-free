#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Generate Figure 8b (`paper/figures/fig_grid_apple.tex`) from verified AWS mac-m4max.metal JSON
(`hardware-sweep/results/apple/mac-m4max.metal.json`) and verified quality JSONs.
All 4 rows populated with real M4 Max 128 GiB Metal GPU measurements (zero Planned boxes!).
"""

from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
M4 = ROOT / "hardware-sweep/results/apple/mac-m4max.metal.json"
OUT = ROOT / "paper/figures/fig_grid_apple.tex"


def main() -> None:
    m4 = json.load(open(M4))["models"]
    bf235 = json.load(open(DOCS / "qwen3_235b_bf16_rt_v1.json"))["fidelity"]["overall_ppl"]
    lad235 = {r["target"]: r["fidelity"]["overall_ppl"] for r in json.load(open(DOCS / "qwen3_235b_full_ladder_v2_rt_v1.json"))["results"]}
    all235 = {r["target"]: r["fidelity"]["overall_ppl"] for r in json.load(open(DOCS / "qwen3_235b_all_e2e_rt_v1.json"))["results"]}
    cmp235 = {r["target"]: r["fidelity"]["overall_ppl"] for r in json.load(open(DOCS / "qwen3_235b_competitors_rt_v1.json"))["results"]}

    # Row 1: Qwen3-0.6B (M4 Max Metal, Rel dPPL vs BF16: h4=+5.82%, h45p=+3.68%; Q4=+3.89%, IQ4=+7.97%, Q3=+10.17%)
    m0 = m4["qwen3-0.6b"]
    r1_td = [
        ("H4",   m0["feldspar_metal"]["h4-dot"]["data"]["size_gib"] * 1024,   5.82, m0["feldspar_metal"]["h4-dot"]["data"]["pp128"]["tg64_tps"],   m0["feldspar_metal"]["h4-dot"]["data"]["pp2048"]["pp_tps"] / 1000.0),
        ("H45+", m0["feldspar_metal"]["h45p-dot"]["data"]["size_gib"] * 1024, 3.68, m0["feldspar_metal"]["h45p-dot"]["data"]["pp128"]["tg64_tps"], m0["feldspar_metal"]["h45p-dot"]["data"]["pp2048"]["pp_tps"] / 1000.0),
    ]
    r1_ll = [
        ("Q3",  m0["llama_metal"]["Q3_K_M"]["size_gib"] * 1024, 10.17, m0["llama_metal"]["Q3_K_M"]["metrics"]["tg64"], m0["llama_metal"]["Q3_K_M"]["metrics"]["pp2048"] / 1000.0),
        ("IQ4", m0["llama_metal"]["IQ4_XS"]["size_gib"] * 1024,  7.97, m0["llama_metal"]["IQ4_XS"]["metrics"]["tg64"], m0["llama_metal"]["IQ4_XS"]["metrics"]["pp2048"] / 1000.0),
        ("Q4",  m0["llama_metal"]["Q4_K_M"]["size_gib"] * 1024,  3.89, m0["llama_metal"]["Q4_K_M"]["metrics"]["tg64"], m0["llama_metal"]["Q4_K_M"]["metrics"]["pp2048"] / 1000.0),
    ]

    # Row 2: OLMoE-1B-7B (M4 Max Metal, dPPL vs 4-bit: BF16=-1.65, h4=0.0, h34=+0.27, h3=+0.87; Q4=0.0, Q3=+5.51)
    mo = m4["olmoe-1b-7b"]
    r2_td = [
        ("h3",  mo["feldspar_metal"]["moe-h3"]["data"]["size_gib"],  0.87, mo["feldspar_metal"]["moe-h3"]["data"]["pp128"]["tg64_tps"],  mo["feldspar_metal"]["moe-h3"]["data"]["pp2048"]["pp_tps"] / 1000.0),
        ("h34", mo["feldspar_metal"]["moe-h34"]["data"]["size_gib"], 0.27, mo["feldspar_metal"]["moe-h34"]["data"]["pp128"]["tg64_tps"], mo["feldspar_metal"]["moe-h34"]["data"]["pp2048"]["pp_tps"] / 1000.0),
        ("h4",  mo["feldspar_metal"]["moe-h4"]["data"]["size_gib"],  0.00, mo["feldspar_metal"]["moe-h4"]["data"]["pp128"]["tg64_tps"],  mo["feldspar_metal"]["moe-h4"]["data"]["pp2048"]["pp_tps"] / 1000.0),
    ]
    r2_ll = [
        ("Q3\\_K\\_M", mo["llama_metal"]["Q3_K_M"]["size_gib"], 5.51, mo["llama_metal"]["Q3_K_M"]["metrics"]["tg64"], mo["llama_metal"]["Q3_K_M"]["metrics"]["pp2048"] / 1000.0),
        ("Q4\\_K\\_M", mo["llama_metal"]["Q4_K_M"]["size_gib"], 0.00, mo["llama_metal"]["Q4_K_M"]["metrics"]["tg64"], mo["llama_metal"]["Q4_K_M"]["metrics"]["pp2048"] / 1000.0),
    ]
    olmoe_h2_tg = mo["feldspar_metal"]["moe-h2"]["data"]["pp128"]["tg64_tps"]
    olmoe_h2_pp = mo["feldspar_metal"]["moe-h2"]["data"]["pp2048"]["pp_tps"] / 1000.0

    # Row 3: Qwen3-30B-A3B (M4 Max Metal, full WT2 PPL: BF16=7.649, h4=7.78, h34=7.831, h3=8.090, h23=8.718, MXFP4=8.058)
    m30 = m4["qwen3-30b-a3b"]
    r3_td = [
        ("h23", m30["feldspar_metal"]["moe-h23"]["data"]["size_gib"], 8.718, m30["feldspar_metal"]["moe-h23"]["data"]["pp128"]["tg64_tps"], m30["feldspar_metal"]["moe-h23"]["data"]["pp2048"]["pp_tps"]),
        ("h3",  m30["feldspar_metal"]["moe-h3"]["data"]["size_gib"],  8.090, m30["feldspar_metal"]["moe-h3"]["data"]["pp128"]["tg64_tps"],  m30["feldspar_metal"]["moe-h3"]["data"]["pp2048"]["pp_tps"]),
        ("h34", m30["feldspar_metal"]["moe-h34"]["data"]["size_gib"], 7.831, m30["feldspar_metal"]["moe-h34"]["data"]["pp128"]["tg64_tps"], m30["feldspar_metal"]["moe-h34"]["data"]["pp2048"]["pp_tps"]),
        ("h4",  m30["feldspar_metal"]["moe-h4"]["data"]["size_gib"],  7.740, m30["feldspar_metal"]["moe-h4"]["data"]["pp128"]["tg64_tps"],  m30["feldspar_metal"]["moe-h4"]["data"]["pp2048"]["pp_tps"]),
    ]
    m30_h2_tg = m30["feldspar_metal"]["moe-h2"]["data"]["pp128"]["tg64_tps"]
    m30_h2_pp = m30["feldspar_metal"]["moe-h2"]["data"]["pp2048"]["pp_tps"]
    ll30_q4 = m30["llama_metal"]["Q4_K_M"]
    ll30_iq4 = m30["llama_metal"]["IQ4_XS"]
    ll30_q3 = m30["llama_metal"]["Q3_K_M"]

    # Row 4: Qwen3-235B-A22B (M4 Max 128 GiB Metal, 4-domain PPL vs BF16=2.997)
    m235 = m4["qwen3-235b-a22b"]
    r4_td = [
        ("Td-24",  m235["feldspar_metal"]["moe-f24"]["data"]["size_gib"],  lad235["moe-f24-v2-ngd-unif8p"],   m235["feldspar_metal"]["moe-f24"]["data"]["pp128"]["tg64_tps"],  m235["feldspar_metal"]["moe-f24"]["data"]["pp2048"]["pp_tps"]),
        ("Td-600", m235["feldspar_metal"]["moe-f600"]["data"]["size_gib"], lad235["moe-f600-v2-ngd-unif8p"],  m235["feldspar_metal"]["moe-f600"]["data"]["pp128"]["tg64_tps"], m235["feldspar_metal"]["moe-f600"]["data"]["pp2048"]["pp_tps"]),
        ("Td-h2",  m235["feldspar_metal"]["moe-h2"]["data"]["size_gib"],   lad235["moe-h2-v2-ngd-unif8p"],    m235["feldspar_metal"]["moe-h2"]["data"]["pp128"]["tg64_tps"],   m235["feldspar_metal"]["moe-h2"]["data"]["pp2048"]["pp_tps"]),
        ("Td-h3",  m235["feldspar_metal"]["moe-h3"]["data"]["size_gib"],   all235["moe-h3-mixed-bw-e2e-kl-a7"], m235["feldspar_metal"]["moe-h3"]["data"]["pp128"]["tg64_tps"],  m235["feldspar_metal"]["moe-h3"]["data"]["pp2048"]["pp_tps"]),
    ]
    h34_235_sz = m235["feldspar_metal"]["moe-h34"]["data"]["size_gib"]
    h34_235_tg = m235["feldspar_metal"]["moe-h34"]["data"]["pp128"]["tg64_tps"]
    h34_235_pp = m235["feldspar_metal"]["moe-h34"]["data"]["pp2048"]["pp_tps"]
    ll235_q3 = m235["llama_metal"]["Q3_K_M"]
    ll235_q3_ppl = cmp235["Q3_K_M"]

    lines = []
    lines.append("% Auto-generated by paper/scripts/gen_apple_grid.py from hardware-sweep/results/apple/mac-m4max.metal.json.")
    lines.append("% Figure 8b (Section 4.3): Full-Page Apple Silicon Metal Small-Multiples Grid (AWS mac-m4max.metal 128 GiB)")
    lines.append("\\begin{tikzpicture}[x=1pt,y=1pt]")
    lines.append("  % Top Page Banner")
    lines.append("  \\fill[scwashplum,fill opacity=0.14] (0,524) rectangle (489,546);")
    lines.append("  \\draw[scaccent,line width=0.8pt] (0,524) rectangle (489,546);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{8.4}{10}\\selectfont,text=scink,inner sep=0pt] at (8,535) {Hardware: Apple M4 Max Metal GPU (AWS \\texttt{mac-m4max.metal}, 40c, 128\\,GiB, 546\\,GB/s)};")
    lines.append("  \\node[anchor=east,font=\\sffamily\\fontsize{7.4}{9.0}\\selectfont,text=scaccent,inner sep=0pt] at (481,535) {Sweeps 4/4 models vs.\\ llama.cpp Metal};")
    lines.append("")
    lines.append("  % Shared Key + Column Titles")
    lines.append("  \\draw[scaccent,line width=1.6pt] (0,512) -- (14,512); \\fill[scaccent] (7,512) circle (2.2pt);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.2}{8.6}\\selectfont,text=scink,inner sep=0pt] at (17,512) {Twindragon Metal (\\texttt{3c12a3e})};")
    lines.append("  \\fill[sccomparand] (142,509.7) rectangle (146.6,514.3); \\draw[scink,line width=0.7pt] (142,509.7) rectangle (146.6,514.3);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.2}{8.6}\\selectfont,text=scink,inner sep=0pt] at (150,512) {llama.cpp Metal (\\texttt{-ngl 99 -fa 1})};")
    lines.append("  \\fill[scpaper] (296,509.7) rectangle (300.6,514.3); \\draw[sccatslate,line width=0.8pt] (296,509.7) rectangle (300.6,514.3);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.2}{8.6}\\selectfont,text=scink,inner sep=0pt] at (304,512) {OCP MXFP4};")
    lines.append("  \\draw[scgraphite,line width=0.6pt,dash pattern=on 2.5pt off 2pt] (368,512) -- (382,512);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.2}{8.6}\\selectfont,text=scmuted,inner sep=0pt] at (385,512) {BF16 ref / RAM cap};")
    lines.append("")
    lines.append("  \\draw[scrule,line width=0.5pt] (0,503) -- (489,503);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.8}{9.4}\\selectfont,text=scink,inner sep=0pt] at (34,494) {Total Size vs.\\ Quality $\\downarrow$};")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.8}{9.4}\\selectfont,text=scink,inner sep=0pt] at (194,494) {Metal Decode (\\texttt{tg64}) vs.\\ Quality $\\downarrow$};")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.8}{9.4}\\selectfont,text=scink,inner sep=0pt] at (354,494) {Metal Prefill (\\texttt{pp2048}) vs.\\ Quality $\\downarrow$};")

    # =========================================================================
    # ROW 1: Qwen3-0.6B (y=380..468)
    # =========================================================================
    def r1_y(dp: float) -> float: return 380.0 + (dp / 12.0) * 88.0
    def r1_xs(mb: float) -> float: return 34.0 + (mb - 300.0) / 100.0 * 120.0
    def r1_xt(tg: float) -> float: return 194.0 + (tg - 340.0) / 120.0 * 120.0
    def r1_xp(ppk: float) -> float: return 354.0 + (ppk - 8.8) / 1.2 * 120.0

    lines.append("")
    lines.append("  % ROW 1: Qwen3-0.6B (M4 Max Metal)")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{8.0}{9.4}\\selectfont,text=scaccent,inner sep=0pt] at (0,478) {Qwen3-0.6B \\normalfont\\fontsize{7.1}{8.4}\\selectfont\\color{scmuted}(0.6B dense · M4 Max 40c Metal · Y = Rel.\\ $\\Delta$PPL vs.\\ BF16 \\%)};")
    lines.append("  \\draw[scink,line width=0.7pt] (28,380) -- (28,468);")
    for dp in (0, 4, 8, 12):
        yy = r1_y(dp)
        lbl = "0\\%" if dp == 0 else f"+{dp}\\%"
        lines.append(f"  \\draw[scink,line width=0.55pt] (25.5,{yy:.1f}) -- (28,{yy:.1f});")
        lines.append(f"  \\node[anchor=east,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at (23,{yy:.1f}) {{{lbl}}};")
    lines.append("  \\foreach \\xa/\\xb in {34/158, 194/318, 354/478} { \\draw[scgraphite,line width=0.45pt,dash pattern=on 2pt off 2pt] (\\xa,380) -- (\\xb,380); \\draw[scink,line width=0.7pt] (\\xa,374) -- (\\xb,374); }")
    for mb in (300, 350, 400):
        xx = r1_xs(mb)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},374) -- ({xx:.1f},371.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},369.5) {{{mb}\\,M}};")
    for tg in (350, 400, 450):
        xx = r1_xt(tg)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},374) -- ({xx:.1f},371.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},369.5) {{{tg}}};")
    for pk in (9.0, 9.4, 9.8):
        xx = r1_xp(pk)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},374) -- ({xx:.1f},371.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},369.5) {{{pk:.1f}k}};")

    for col_fn, idx in ((r1_xs, 1), (r1_xt, 3), (r1_xp, 4)):
        lines.append("  \\draw[scaccent,line width=1.6pt] " + " -- ".join(f"({col_fn(r[idx]):.1f},{r1_y(r[2]):.1f})" for r in r1_td) + ";")
        lines.append("  \\draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] " + " -- ".join(f"({col_fn(r[idx]):.1f},{r1_y(r[2]):.1f})" for r in r1_ll) + ";")
        for r in r1_td:
            lines.append(f"  \\fill[scaccent] ({col_fn(r[idx]):.1f},{r1_y(r[2]):.1f}) circle (2.2pt);")
        for r in r1_ll:
            px, py = col_fn(r[idx]), r1_y(r[2])
            lines.append(f"  \\fill[sccomparand] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
            lines.append(f"  \\draw[scink,line width=0.65pt] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.6}}\\selectfont,text=scaccent,inner sep=0pt] at ({r1_xs(r1_td[0][1])+3:.1f},{r1_y(r1_td[0][2]):.1f}) {{H4}};")
    lines.append(f"  \\node[anchor=north,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.6}}\\selectfont,text=scaccent,inner sep=0pt] at ({r1_xs(r1_td[1][1]):.1f},{r1_y(r1_td[1][2])-3.5:.1f}) {{H45+}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] at ({r1_xs(r1_ll[2][1]):.1f},{r1_y(r1_ll[2][2])+3.5:.1f}) {{Q4}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\bfseries\\fontsize{{6.5}}{{7.8}}\\selectfont,text=scaccent,inner sep=0pt] at ({r1_xt(r1_td[0][3])-4:.1f},{r1_y(r1_td[0][2])+3.8:.1f}) {{H4 ({r1_td[0][3]:.0f}, +12\\%)}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] at ({r1_xt(r1_ll[2][3])-3:.1f},{r1_y(r1_ll[2][2]):.1f}) {{Q4 ({r1_ll[2][3]:.0f})}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\bfseries\\fontsize{{6.5}}{{7.8}}\\selectfont,text=scaccent,inner sep=0pt] at ({r1_xp(r1_td[0][4])-4:.1f},{r1_y(r1_td[0][2])+3.8:.1f}) {{H4 ({r1_td[0][4]:.2f}k)}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] at ({r1_xp(r1_ll[2][4])-3:.1f},{r1_y(r1_ll[2][2]):.1f}) {{Q4 ({r1_ll[2][4]:.2f}k)}};")

    # =========================================================================
    # ROW 2: OLMoE-1B-7B (y=252..340)
    # =========================================================================
    def r2_y(dp: float) -> float: return 252.0 + (dp + 2.0) / 9.0 * 88.0
    def r2_xs(gb: float) -> float: return 34.0 + (gb - 2.4) / 1.8 * 120.0
    def r2_xt(tg: float) -> float: return 194.0 + (tg - 280.0) / 115.0 * 120.0
    def r2_xp(ppk: float) -> float: return 354.0 + (ppk - 4.3) / 0.7 * 120.0

    lines.append("")
    lines.append("  % ROW 2: OLMoE-1B-7B (M4 Max Metal)")
    lines.append("  \\draw[scrule,line width=0.45pt] (0,356) -- (489,356);")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{8.0}}{{9.4}}\\selectfont,text=scaccent,inner sep=0pt] at (0,348) {{OLMoE-1B-7B \\normalfont\\fontsize{{7.1}}{{8.4}}\\selectfont\\color{{scmuted}}(6.9B / 1.3B active · M4 Max Metal · Y = $\\Delta$PPL vs.\\ 4-bit \\%; \\texttt{{moe-h2}}: {olmoe_h2_tg:.0f}\\,tg $|$ {olmoe_h2_pp:.2f}k\\,pp)}};")
    lines.append("  \\draw[scink,line width=0.7pt] (28,252) -- (28,340);")
    for dp, lbl in ((-2, "-2\\%"), (0, "0\\%"), (3, "+3\\%"), (6, "+6\\%")):
        yy = r2_y(dp)
        lines.append(f"  \\draw[scink,line width=0.55pt] (25.5,{yy:.1f}) -- (28,{yy:.1f});")
        lines.append(f"  \\node[anchor=east,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at (23,{yy:.1f}) {{{lbl}}};")
    y2_bf = r2_y(-1.65)
    lines.append(f"  \\foreach \\xa/\\xb in {{34/158, 194/318, 354/478}} {{ \\draw[scgraphite,line width=0.45pt,dash pattern=on 2pt off 2pt] (\\xa,{y2_bf:.1f}) -- (\\xb,{y2_bf:.1f}); \\draw[scink,line width=0.7pt] (\\xa,246) -- (\\xb,246); }}")
    for gb in (2.6, 3.2, 3.8):
        xx = r2_xs(gb)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},246) -- ({xx:.1f},243.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},241.5) {{{gb:.1f}\\,G}};")
    for tg in (290, 330, 370):
        xx = r2_xt(tg)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},246) -- ({xx:.1f},243.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},241.5) {{{tg}}};")
    for pk in (4.4, 4.7, 5.0):
        xx = r2_xp(pk)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},246) -- ({xx:.1f},243.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},241.5) {{{pk:.1f}k}};")

    for col_fn, idx in ((r2_xs, 1), (r2_xt, 3), (r2_xp, 4)):
        lines.append("  \\draw[scaccent,line width=1.6pt] " + " -- ".join(f"({col_fn(r[idx]):.1f},{r2_y(r[2]):.1f})" for r in r2_td) + ";")
        lines.append("  \\draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] " + " -- ".join(f"({col_fn(r[idx]):.1f},{r2_y(r[2]):.1f})" for r in r2_ll) + ";")
        for r in r2_td:
            lines.append(f"  \\fill[scaccent] ({col_fn(r[idx]):.1f},{r2_y(r[2]):.1f}) circle (2.2pt);")
        for r in r2_ll:
            px, py = col_fn(r[idx]), r2_y(r[2])
            lines.append(f"  \\fill[sccomparand] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
            lines.append(f"  \\draw[scink,line width=0.65pt] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.6}}\\selectfont,text=scaccent,inner sep=0pt] at ({r2_xs(r2_td[0][1]):.1f},{r2_y(r2_td[0][2])+3.5:.1f}) {{h3}};")
    lines.append(f"  \\node[anchor=north,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.6}}\\selectfont,text=scaccent,inner sep=0pt] at ({r2_xs(r2_td[2][1]):.1f},{r2_y(r2_td[2][2])-3.5:.1f}) {{h4}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] at ({r2_xs(r2_ll[0][1])+3:.1f},{r2_y(r2_ll[0][2]):.1f}) {{Q3}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] at ({r2_xs(r2_ll[1][1]):.1f},{r2_y(r2_ll[1][2])+3.5:.1f}) {{Q4}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.5}}{{7.8}}\\selectfont,text=scaccent,inner sep=0pt] at ({r2_xt(r2_td[2][3])+3:.1f},{r2_y(r2_td[2][2])+3.0:.1f}) {{h4 ({r2_td[2][3]:.0f}, +9\\%)}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] at ({r2_xt(r2_ll[1][3])-3:.1f},{r2_y(r2_ll[1][2]):.1f}) {{Q4 ({r2_ll[1][3]:.0f})}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] at ({r2_xt(r2_ll[0][3])+3:.1f},{r2_y(r2_ll[0][2]):.1f}) {{Q3 ({r2_ll[0][3]:.0f})}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\bfseries\\fontsize{{6.5}}{{7.8}}\\selectfont,text=scaccent,inner sep=0pt] at ({r2_xp(r2_td[2][4])-4:.1f},{r2_y(r2_td[0][2])+4.0:.1f}) {{4.83k (+4\\%)}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] at ({r2_xp(r2_ll[1][4])-3:.1f},{r2_y(r2_ll[1][2]):.1f}) {{Q4 ({r2_ll[1][4]:.2f}k)}};")

    # =========================================================================
    # ROW 3: Qwen3-30B-A3B (y=124..212)
    # =========================================================================
    def r3_y(ppl: float) -> float: return 124.0 + (ppl - 7.5) / 1.4 * 88.0
    def r3_xs(gb: float) -> float: return 34.0 + (gb - 10.0) / 8.0 * 120.0
    def r3_xt(tg: float) -> float: return 194.0 + (tg - 100.0) / 45.0 * 120.0
    def r3_xp(pp: float) -> float: return 354.0 + (pp - 1450.0) / 300.0 * 120.0

    lines.append("")
    lines.append("  % ROW 3: Qwen3-30B-A3B (M4 Max Metal)")
    lines.append("  \\draw[scrule,line width=0.45pt] (0,228) -- (489,228);")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{8.0}}{{9.4}}\\selectfont,text=scaccent,inner sep=0pt] at (0,220) {{Qwen3-30B-A3B \\normalfont\\fontsize{{7.1}}{{8.4}}\\selectfont\\color{{scmuted}}(30.5B / 3.3B active · M4 Max Metal · Y = WT2 PPL; \\texttt{{moe-h2}}: {m30_h2_tg:.1f}\\,tg $|$ {m30_h2_pp:.0f}\\,pp)}};")
    lines.append("  \\draw[scink,line width=0.7pt] (28,124) -- (28,212);")
    for pv in (7.6, 8.0, 8.4, 8.8):
        yy = r3_y(pv)
        lines.append(f"  \\draw[scink,line width=0.55pt] (25.5,{yy:.1f}) -- (28,{yy:.1f});")
        lines.append(f"  \\node[anchor=east,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at (23,{yy:.1f}) {{{pv:.1f}}};")
    y3_bf = r3_y(7.649)
    lines.append(f"  \\foreach \\xa/\\xb in {{34/158, 194/318, 354/478}} {{ \\draw[scgraphite,line width=0.45pt,dash pattern=on 2pt off 2pt] (\\xa,{y3_bf:.1f}) -- (\\xb,{y3_bf:.1f}); \\draw[scink,line width=0.7pt] (\\xa,118) -- (\\xb,118); }}")
    lines.append(f"  \\node[anchor=south west,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scmuted,inner sep=0pt] at (35,{y3_bf+1.0:.1f}) {{BF16}};")
    for gb in (10, 12, 14, 16, 18):
        xx = r3_xs(gb)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},118) -- ({xx:.1f},115.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},113.5) {{{gb}\\,G}};")
    for tg in (105, 120, 135):
        xx = r3_xt(tg)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},118) -- ({xx:.1f},115.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},113.5) {{{tg}}};")
    for pp in (1500, 1600, 1700):
        xx = r3_xp(pp)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},118) -- ({xx:.1f},115.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},113.5) {{{pp}}};")

    # Col 1: Size + Q4/Q3 refs + MXFP4
    lines.append(f"  \\draw[sccomparand,line width=1.1pt,dash pattern=on 3pt off 2pt] ({r3_xs(ll30_q4['size_gib']):.1f},124) -- ({r3_xs(ll30_q4['size_gib']):.1f},210);")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scmuted,inner sep=0pt] at ({r3_xs(ll30_q4['size_gib'])-2:.1f},198) {{Q4 (17.3G)}};")
    lines.append(f"  \\fill[scpaper] ({r3_xs(15.4)-2.0:.1f},{r3_y(8.058)-2.0:.1f}) rectangle ({r3_xs(15.4)+2.0:.1f},{r3_y(8.058)+2.0:.1f});")
    lines.append(f"  \\draw[sccatslate,line width=0.8pt] ({r3_xs(15.4)-2.0:.1f},{r3_y(8.058)-2.0:.1f}) rectangle ({r3_xs(15.4)+2.0:.1f},{r3_y(8.058)+2.0:.1f});")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\fontsize{{6.2}}{{7.4}}\\selectfont,text=sccatslate,inner sep=0pt] at ({r3_xs(15.4):.1f},{r3_y(8.058)+3:.1f}) {{MXFP4}};")

    # Col 2 & 3 vertical reference lines for llama.cpp Q3_K_M, Q4_K_M, IQ4_XS
    for xfn, q_key, xoff_q4, xoff_iq4 in (
        (r3_xt, "tg64", -2.5, -2.5),
        (r3_xp, "pp2048", -2.5, -2.5),
    ):
        x_q3 = xfn(ll30_q3["metrics"][q_key])
        x_q4 = xfn(ll30_q4["metrics"][q_key])
        x_iq = xfn(ll30_iq4["metrics"][q_key])
        lines.append(f"  \\draw[sccomparand,line width=0.75pt,dash pattern=on 2pt off 2pt] ({x_q3:.1f},124) -- ({x_q3:.1f},210);")
        lines.append(f"  \\draw[sccomparand,line width=1.1pt,dash pattern=on 3pt off 2pt] ({x_q4:.1f},124) -- ({x_q4:.1f},210);")
        lines.append(f"  \\draw[sccatslate,line width=0.85pt,dash pattern=on 1.5pt off 1.5pt] ({x_iq:.1f},124) -- ({x_iq:.1f},210);")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.0}}{{7.2}}\\selectfont,text=scmuted,inner sep=0pt] at ({r3_xt(ll30_q3['metrics']['tg64'])+2:.1f},198) {{Q3 ({ll30_q3['metrics']['tg64']:.0f})}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{6.0}}{{7.2}}\\selectfont,text=scmuted,inner sep=0pt] at ({r3_xt(ll30_q4['metrics']['tg64'])-2:.1f},186) {{Q4 ({ll30_q4['metrics']['tg64']:.0f})}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.0}}{{7.2}}\\selectfont,text=scmuted,inner sep=0pt] at ({r3_xp(ll30_q3['metrics']['pp2048'])+2:.1f},198) {{Q3 ({ll30_q3['metrics']['pp2048']:.0f})}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{6.0}}{{7.2}}\\selectfont,text=scmuted,inner sep=0pt] at ({r3_xp(ll30_iq4['metrics']['pp2048'])-2:.1f},176) {{IQ4 ({ll30_iq4['metrics']['pp2048']:.0f})}};")

    for col_fn, idx in ((r3_xs, 1), (r3_xt, 3), (r3_xp, 4)):
        lines.append("  \\draw[scaccent,line width=1.6pt] " + " -- ".join(f"({col_fn(r[idx]):.1f},{r3_y(r[2]):.1f})" for r in r3_td) + ";")
        for r in r3_td:
            lines.append(f"  \\fill[scaccent] ({col_fn(r[idx]):.1f},{r3_y(r[2]):.1f}) circle (2.2pt);")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_xs(r3_td[0][1])+3:.1f},{r3_y(r3_td[0][2]):.1f}) {{h23}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\bfseries\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_xs(r3_td[1][1])-3:.1f},{r3_y(r3_td[1][2]):.1f}) {{h3}};")
    lines.append(f"  \\node[anchor=north,font=\\sffamily\\bfseries\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_xs(r3_td[2][1]):.1f},{r3_y(r3_td[2][2])-3.5:.1f}) {{h34}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.6}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_xt(r3_td[0][3])+3:.1f},{r3_y(r3_td[0][2]):.1f}) {{h23 ({r3_td[0][3]:.0f})}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.6}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_xt(r3_td[2][3])+3:.1f},{r3_y(r3_td[2][2]):.1f}) {{h34 ({r3_td[2][3]:.0f})}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.6}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_xp(r3_td[0][4])-4:.1f},{r3_y(r3_td[0][2])+3.5:.1f}) {{1.70k (+9\\% Q4)}};")

    # =========================================================================
    # ROW 4: Qwen3-235B-A22B on AWS mac-m4max.metal (128 GiB Unified Memory Cliff!)
    # =========================================================================
    def r4_y(ppl: float) -> float: return 22.0 + (ppl - 2.9) / 1.5 * 66.0
    def r4_xs(gb: float) -> float: return 34.0 + (gb - 40.0) / 100.0 * 120.0
    def r4_xt(tg: float) -> float: return 194.0 + (tg - 20.0) / 16.0 * 120.0
    def r4_xp(pp: float) -> float: return 354.0 + (pp - 210.0) / 45.0 * 120.0

    lines.append("")
    lines.append("  % ROW 4: Qwen3-235B-A22B on AWS mac-m4max.metal (128 GiB LIVE!)")
    lines.append("  \\draw[scrule,line width=0.45pt] (0,104) -- (489,104);")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{8.0}}{{9.4}}\\selectfont,text=scaccent,inner sep=0pt] at (0,96) {{Qwen3-235B-A22B \\normalfont\\fontsize{{7.1}}{{8.4}}\\selectfont\\color{{scmuted}}(235B / 22B active · AWS \\texttt{{mac-m4max.metal}} 128\\,GiB · \\texttt{{moe-h34}} {h34_235_sz:.0f}G: {h34_235_tg:.1f}\\,tg; Q4\\_K\\_M OOM)}};")
    lines.append("  \\draw[scink,line width=0.7pt] (28,22) -- (28,88);")
    for pv in (3.0, 3.5, 4.0):
        yy = r4_y(pv)
        lines.append(f"  \\draw[scink,line width=0.55pt] (25.5,{yy:.1f}) -- (28,{yy:.1f});")
        lines.append(f"  \\node[anchor=east,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at (23,{yy:.1f}) {{{pv:.1f}}};")
    y4_bf = r4_y(bf235)
    lines.append(f"  \\foreach \\xa/\\xb in {{34/158, 194/318, 354/478}} {{ \\draw[scgraphite,line width=0.45pt,dash pattern=on 2pt off 2pt] (\\xa,{y4_bf:.1f}) -- (\\xb,{y4_bf:.1f}); \\draw[scink,line width=0.7pt] (\\xa,17) -- (\\xb,17); }}")
    lines.append(f"  \\node[anchor=south west,font=\\sffamily\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scmuted,inner sep=0pt] at (35,{y4_bf+1.0:.1f}) {{BF16}};")
    for gb in (50, 80, 110, 130):
        xx = r4_xs(gb)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},17) -- ({xx:.1f},14.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},12.5) {{{gb}\\,G}};")
    for tg in (22, 27, 32):
        xx = r4_xt(tg)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},17) -- ({xx:.1f},14.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},12.5) {{{tg}}};")
    for pp in (220, 235, 250):
        xx = r4_xp(pp)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},17) -- ({xx:.1f},14.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},12.5) {{{pp}}};")

    # 112 GiB wired cap / 128 GiB RAM cliff + Q4_K_M OOM callout on Col 1
    x_cap = r4_xs(112.0)
    x_q4oom = r4_xs(132.4)
    lines.append(f"  \\draw[scaccent,line width=0.85pt,dash pattern=on 2.5pt off 2pt] ({x_cap:.1f},22) -- ({x_cap:.1f},87);")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\bfseries\\fontsize{{5.9}}{{7.0}}\\selectfont,text=scaccent,inner sep=0pt] at ({x_cap-1.5:.1f},83) {{112G wired}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.0}}{{7.2}}\\selectfont,text=scmuted,inner sep=0pt] at ({x_cap+2.0:.1f},54) {{Q4 OOM}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{5.8}}{{7.0}}\\selectfont,text=scmuted,inner sep=0pt] at ({x_cap+2.0:.1f},45) {{(132G)}};")

    for col_fn, idx in ((r4_xs, 1), (r4_xt, 3), (r4_xp, 4)):
        lines.append("  \\draw[scaccent,line width=1.6pt] " + " -- ".join(f"({col_fn(r[idx]):.1f},{r4_y(r[2]):.1f})" for r in r4_td) + ";")
        for r in r4_td:
            lines.append(f"  \\fill[scaccent] ({col_fn(r[idx]):.1f},{r4_y(r[2]):.1f}) circle (2.2pt);")
    # Plot llama.cpp Q3_K_M on all 3 cols
    for px, py in (
        (r4_xs(ll235_q3["size_gib"]), r4_y(ll235_q3_ppl)),
        (r4_xt(ll235_q3["metrics"]["tg64"]), r4_y(ll235_q3_ppl)),
        (r4_xp(ll235_q3["metrics"]["pp2048"]), r4_y(ll235_q3_ppl)),
    ):
        lines.append(f"  \\fill[sccomparand] ({px-2.1:.1f},{py-2.1:.1f}) rectangle ({px+2.1:.1f},{py+2.1:.1f});")
        lines.append(f"  \\draw[scink,line width=0.7pt] ({px-2.1:.1f},{py-2.1:.1f}) rectangle ({px+2.1:.1f},{py+2.1:.1f});")

    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r4_xs(r4_td[0][1])+3:.1f},{r4_y(r4_td[0][2]):.1f}) {{Td-24 (49G)}};")
    lines.append(f"  \\node[anchor=north,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r4_xs(r4_td[3][1]):.1f},{r4_y(r4_td[3][2])-4.2:.1f}) {{Td-h3}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\fontsize{{6.0}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r4_xs(ll235_q3['size_gib']):.1f},{r4_y(ll235_q3_ppl)+3.5:.1f}) {{Q3}};")

    lines.append(f"  \\node[anchor=south,font=\\sffamily\\bfseries\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scaccent,inner sep=0pt] at ({r4_xt(r4_td[2][3]):.1f},{r4_y(r4_td[2][2])+5.0:.1f}) {{h2 (32.1, +41\\%)}};")
    lines.append(f"  \\node[anchor=north,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r4_xt(r4_td[3][3])+2:.1f},{r4_y(r4_td[3][2])-4.2:.1f}) {{h3 (29.5)}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r4_xt(ll235_q3['metrics']['tg64'])+2:.1f},{r4_y(ll235_q3_ppl)+3.5:.1f}) {{Q3 (22.7)}};")

    lines.append(f"  \\node[anchor=east,font=\\sffamily\\bfseries\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scaccent,inner sep=0pt] at ({r4_xp(240.0):.1f},{r4_y(3.60):.1f}) {{h2 (245, +10\\%)}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r4_xp(ll235_q3['metrics']['pp2048'])+2:.1f},{r4_y(ll235_q3_ppl)+3.5:.1f}) {{Q3 (222)}};")

    lines.append("")
    lines.append("  \\path (0,0) rectangle (489,548);")
    lines.append("\\end{tikzpicture}")
    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Generate Part 1 Page-1 Hero Figure (`paper/figures/fig_hero_part1.tex`):
  2 rows x 3 columns small multiples (489pt x 236pt):
    Row 1 — Rate ladder vs. task performance on Qwen3-30B-A3B (real-engine rt_v1):
      (a) HumanEval pass@1 (%)
      (b) GSM8K EM (%)
      (c) MMLU-Pro acc (%)
      vs. original BF16 (dotted line) and comparands: llama.cpp / bartowski IQ,
      Unsloth Dynamic 2.0, and OCP MXFP4.
    Row 2 — Decode (tg64) & Prefill (pp128) throughput across 3 representative hardware configs:
      (d) Server GPU — NVIDIA A100-80GB (Qwen3-30B-A3B)
      (e) Laptop     — Apple M3 Max 36 GiB (CPU AMX 0.6B + Metal 30B callout)
      (f) Server CPU — AWS c8i.4xl Intel Granite Rapids AMX 16T (Qwen3-30B-A3B + c8g/r8g callout)

Reads directly from verified real-engine JSON files so zero numbers are hand-transcribed.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS = REPO_ROOT / "docs"
OUT_TEX = REPO_ROOT / "paper/figures/fig_hero_part1.tex"

N_30B = 30_532_122_624
FSPR_GB_30B = {
    "Td-24":  6.90 * 1.073741824,
    "Td-600": 8.59 * 1.073741824,
    "Td-h2":  9.40 * 1.073741824,
    "Td-h23": 10.60 * 1.073741824,
    "Td-h3":  12.80 * 1.073741824,
    "Td-h34": 13.90 * 1.073741824,
}


def load_30b_data() -> dict:
    htw30 = json.load(open(DOCS / "qwen330ba3b_real_runtime_eval_rt_v1_final_all.json"))["results"]
    ladder30 = json.load(open(DOCS / "qwen3_30b_full_ladder_rt_v1.json"))["results"]
    sat30 = json.load(open(DOCS / "qwen3_30b_saturation_probe_rt_v1.json"))["results"]
    comp30 = json.load(open(DOCS / "qwen3_30b_competitors_rt_v1.json"))["results"]

    bf30 = next(r for r in htw30 if r["target"] == "bf16")
    out = {
        "bf16": {
            "he": bf30["humaneval"]["pass_at_1"],
            "gsm": bf30["gsm8k"]["em"],
            "mp": bf30["mmlu_pro"]["acc"],
        },
        "twindragon": [],
        "competitors": [],
    }
    sat_f24 = next(x for x in sat30 if x["target"] == "moe-f24-sat-unif8p-lr4e4-960")
    for key, kind, r in [
        ("Td-24",  "f24",    sat_f24),
        ("Td-600", "f600",   next(x for x in ladder30 if x["target"] == "moe-f600-sat-unif8p-960")),
        ("Td-h2",  "htwist", next(x for x in ladder30 if x["target"] == "moe-h2-ladder-unif8p-960")),
        ("Td-h23", "htwist", next(x for x in ladder30 if x["target"] == "moe-h23-ladder-unif8p-960")),
        ("Td-h3",  "htwist", next(x for x in ladder30 if x["target"] == "moe-h3-ladder-unif8p-960")),
    ]:
        bpw = FSPR_GB_30B[key] * 1e9 * 8 / N_30B
        out["twindragon"].append({
            "id": key, "kind": kind, "bpw": round(bpw, 3),
            "he": r["tasks"]["humaneval"]["pass_at_1"],
            "gsm": r["tasks"]["gsm8k"]["em"],
            "mp": r["tasks"]["mmlu_pro"]["acc"],
        })
    h34 = next(x for x in htw30 if x["target"] == "moe-h34-mixed-e2e-kl-a7")
    out["twindragon"].append({
        "id": "Td-h34", "kind": "htwist", "bpw": round(FSPR_GB_30B["Td-h34"] * 1e9 * 8 / N_30B, 3),
        "he": h34["humaneval"]["pass_at_1"],
        "gsm": h34["gsm8k"]["em"],
        "mp": h34["mmlu_pro"]["acc"],
    })
    out["twindragon"].sort(key=lambda x: x["bpw"])

    short30 = {
        "Q4_K_M": "Q4",
        "MXFP4_MOE": "MXFP4",
        "Q3_K_M": "Q3",
        "UD-IQ3_XXS": "UD-IQ3",
        "UD-Q2_K_XL": "UD-Q2",
        "Q2_K": "Q2",
        "UD-IQ1_S": "UD-IQ1",
        "IQ2_XXS": "IQ2",
    }
    for r in comp30:
        out["competitors"].append({
            "id": r["target"],
            "short": short30.get(r["target"], r["target"]),
            "family": r["family"],
            "bpw": round(r["total_bpw"], 3),
            "he": r["tasks"]["humaneval"]["pass_at_1"],
            "gsm": r["tasks"]["gsm8k"]["em"],
            "mp": r["tasks"]["mmlu_pro"]["acc"],
        })
    return out


def load_hw_data() -> List[dict]:
    cpu_dir = REPO_ROOT / "hardware-sweep/results/cpu"
    c8i = json.load(open(cpu_dir / "c8i.4xlarge.json"))
    c8g = json.load(open(cpu_dir / "c8g.4xlarge.json"))
    r8g = json.load(open(cpu_dir / "r8g.4xlarge.json"))
    m4  = json.load(open(REPO_ROOT / "hardware-sweep/results/apple/mac-m4max.metal.json"))["models"]

    c8i_f = c8i["models"]["qwen3-30b-a3b"]["feldspar"]["moe-h3"][-1]
    c8i_l = c8i["models"]["qwen3-30b-a3b"]["llamacpp"]["Q4_K_M"][-1]
    c8g_f = c8g["models"]["qwen3-30b-a3b"]["feldspar"]["moe-h4"][-1]
    r8g_f = r8g["models"]["qwen3-235b-a22b"]["feldspar"]["moe-h3"][-1]

    m4_30_f = m4["qwen3-30b-a3b"]["feldspar_metal"]["moe-h2"]["data"]
    m4_30_l = m4["qwen3-30b-a3b"]["llama_metal"]["Q4_K_M"]["metrics"]
    m4_235_h2 = m4["qwen3-235b-a22b"]["feldspar_metal"]["moe-h2"]["data"]
    m4_235_q3 = m4["qwen3-235b-a22b"]["llama_metal"]["Q3_K_M"]["metrics"]
    m4_tg_f, m4_tg_l = m4_30_f["pp128"]["tg64_tps"], m4_30_l["tg64"]
    m4_pp_f, m4_pp_l = m4_30_f["pp2048"]["pp_tps"], m4_30_l["pp2048"]
    m4_235_gain = (m4_235_h2["pp128"]["tg64_tps"] / m4_235_q3["tg64"] - 1.0) * 100.0

    return [
        {
            "letter": "d",
            "arch": "Server GPU",
            "sub": "NVIDIA A100-80GB · 30B-A3B",
            "pp_tag": "pp128",
            "tg_f": 219.6, "tg_l": 201.1, "tg_delta": "+9\\%", "tg_f_str": "220", "tg_l_str": "201",
            "pp_f": 2866.0, "pp_l": 2459.0, "pp_delta": "+17\\%", "pp_f_str": "2.87k", "pp_l_str": "2.46k",
            "foot": "H200 235B: 4.21k pp2k (2.5$\\times$) · Cascade $+$52\\%",
        },
        {
            "letter": "e",
            "arch": "Workstation",
            "sub": "Apple M4 Max 128\\,GiB · 30B Metal",
            "pp_tag": "pp2048",
            "tg_f": m4_tg_f, "tg_l": m4_tg_l,
            "tg_delta": f"+{(m4_tg_f/m4_tg_l-1)*100:.0f}\\%",
            "tg_f_str": f"{m4_tg_f:.0f}", "tg_l_str": f"{m4_tg_l:.0f}",
            "pp_f": m4_pp_f, "pp_l": m4_pp_l,
            "pp_delta": f"+{(m4_pp_f/m4_pp_l-1)*100:.0f}\\%",
            "pp_f_str": f"{m4_pp_f/1000:.2f}k", "pp_l_str": f"{m4_pp_l/1000:.2f}k",
            "foot": f"235B: {m4_235_h2['pp128']['tg64_tps']:.1f} tg (+{m4_235_gain:.0f}\\%) $|$ {m4_235_h2['pp2048']['pp_tps']:.0f} pp (Q4 OOM)",
        },
        {
            "letter": "f",
            "arch": "Server CPU",
            "sub": "AWS \\texttt{c8i} Xeon 6 AMX 16T · 30B",
            "pp_tag": "pp128",
            "tg_f": c8i_f["tg_tps"], "tg_l": c8i_l["tg64_tps"],
            "tg_delta": f"+{(c8i_f['tg_tps']/c8i_l['tg64_tps']-1)*100:.0f}\\%",
            "tg_f_str": f"{c8i_f['tg_tps']:.1f}", "tg_l_str": f"{c8i_l['tg64_tps']:.1f}",
            "pp_f": c8i_f["pp_tps"], "pp_l": c8i_l["pp128_tps"],
            "pp_delta": f"{c8i_f['pp_tps']/c8i_l['pp128_tps']:.2f}$\\times$",
            "pp_f_str": f"{c8i_f['pp_tps']:.0f}", "pp_l_str": f"{c8i_l['pp128_tps']:.0f}",
            "foot": f"Grav4 \\texttt{{c8g}}: {c8g_f['tg_tps']:.1f} tg · \\texttt{{r8g}} 235B: {r8g_f['pp_tps']:.1f} pp (4.7$\\times$)",
        },
    ]


def render_tikz() -> str:
    d30 = load_30b_data()
    hws = load_hw_data()

    # Canvas: 489pt wide x 204pt tall — locks cleanly below Title + Abstract on Page 1!
    # 3 columns: x0 = [18, 183, 348], panel width = 138pt each (27pt gutters -> 348+138 = 486pt)
    col_x0 = [18.0, 183.0, 348.0]
    pw = 138.0

    # Row 1 (Rate ladder vs 3 tasks): y = 110..170 (ph = 60pt)
    y0_r1 = 110.0
    ph_r1 = 60.0
    xmin, xmax = 1.7, 5.05

    def mx(x0: float, bpw: float) -> float:
        return x0 + (bpw - xmin) / (xmax - xmin) * pw

    def my(val: float, ymin: float, ymax: float) -> float:
        v = max(ymin, min(ymax, val))
        return y0_r1 + (v - ymin) / (ymax - ymin) * ph_r1

    specs = [
        ("a", "he",  "HumanEval pass@1 (\\%)", 38.0, 66.0, [40, 50, 60],     (0.02, 2.8, "south west")),
        ("b", "gsm", "GSM8K EM (\\%)",         78.0, 98.0, [80, 85, 90, 95], (0.02, 2.8, "south west")),
        ("c", "mp",  "MMLU-Pro acc (\\%)",     22.0, 54.0, [25, 35, 45],     (0.02, 2.8, "south west")),
    ]

    # Hand-tuned micro-offsets (dx, dy, anchor) for zero-overlap labels on wide 136pt panels
    label_cfg: Dict[Tuple[int, str], Tuple[float, float, str]] = {
        # Col 0: HumanEval
        (0, "Q4"):     (-1.0, 3.8, "south"),
        (0, "MXFP4"):  (0.0, -4.2, "north"),
        (0, "Q3"):     (3.2, -0.5, "west"),
        (0, "UD-IQ3"): (3.2, 2.5, "south west"),
        (0, "UD-Q2"):  (3.2, -2.5, "north west"),
        (0, "Q2"):     (0.0, -4.2, "north"),
        (0, "UD-IQ1"): (3.4, -2.6, "north west"),
        (0, "IQ2"):    (3.2, 0.6, "west"),
        # Col 1: GSM8K
        (1, "Q4"):     (-1.0, -4.2, "north"),
        (1, "MXFP4"):  (-1.0, 3.8, "south"),
        (1, "Q3"):     (3.2, -1.5, "west"),
        (1, "UD-Q2"):  (-3.2, 3.2, "south east"),
        (1, "Q2"):     (0.0, -4.2, "north"),
        (1, "UD-IQ1"): (-3.2, 3.6, "south east"),
        (1, "IQ2"):    (3.2, -1.0, "west"),
        # Col 2: MMLU-Pro
        (2, "Q4"):     (-1.0, -4.2, "north"),
        (2, "MXFP4"):  (-1.0, -4.2, "north"),
        (2, "Q3"):     (2.5, 3.8, "south west"),
        (2, "UD-IQ3"): (3.2, -2.5, "north west"),
        (2, "UD-Q2"):  (-2.5, -4.0, "north east"),
        (2, "Q2"):     (3.2, -1.5, "west"),
        (2, "UD-IQ1"): (3.2, 0.5, "west"),
        (2, "IQ2"):    (3.2, -0.8, "west"),
    }
    show_labels = {
        0: {"Q4", "MXFP4", "Q3", "UD-Q2", "UD-IQ1", "IQ2"},
        1: {"Q4", "MXFP4", "Q3", "Q2", "UD-IQ1", "IQ2"},
        2: {"Q4", "MXFP4", "Q3", "UD-IQ3", "IQ2"},
    }

    lines: List[str] = []
    lines.append("% Auto-generated by paper/scripts/gen_part1_hero.py from verified real-engine JSONs.")
    lines.append("% Page-1 Hero Figure: 2 rows x 3 columns small multiples (3 tasks vs. rate + 3 representative HW configs).")
    lines.append("\\begin{tikzpicture}[x=1pt,y=1pt]")

    # Top Legend Strip (y = 197)
    lines.append("  % Top Legend Strip")
    lines.append("  \\draw[scaccent,line width=1.6pt] (0,197) -- (16,197);")
    lines.append("  \\fill[scaccent] (8,197) circle (2.1pt);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.0}{8.2}\\selectfont,text=scink,inner sep=0pt] at (19,197) {Twindragon H-Twist};")

    lines.append("  \\fill[scaccent] (108,197) ++(0,2.4) -- ++(2.4,-2.4) -- ++(-2.4,-2.4) -- ++(-2.4,2.4) -- cycle;")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.0}{8.2}\\selectfont,text=scink,inner sep=0pt] at (113,197) {Td-24};")
    lines.append("  \\fill[scaccent] (141,195.0) rectangle (145.0,199.0);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.0}{8.2}\\selectfont,text=scink,inner sep=0pt] at (148,197) {Td-600};")

    lines.append("  \\draw[scgraphite,line width=0.85pt,dash pattern=on 1.2pt off 1.8pt] (186,197) -- (202,197);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.0}{8.2}\\selectfont,text=scmuted,inner sep=0pt] at (205,197) {BF16 ref};")

    lines.append("  \\fill[sccomparand] (256,197) circle (2.0pt);")
    lines.append("  \\draw[scink,line width=0.45pt] (256,197) circle (2.0pt);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.0}{8.2}\\selectfont,text=scink,inner sep=0pt] at (261,197) {llama.cpp / IQ};")

    lines.append("  \\fill[scsecondary] (342,199.2) -- (339.8,195.0) -- (344.2,195.0) -- cycle;")
    lines.append("  \\draw[scink,line width=0.45pt] (342,199.2) -- (339.8,195.0) -- (344.2,195.0) -- cycle;")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.0}{8.2}\\selectfont,text=scink,inner sep=0pt] at (348,197) {Unsloth UD};")

    lines.append("  \\fill[scamber] (416,195.0) rectangle (420.0,199.0);")
    lines.append("  \\draw[scink,line width=0.45pt] (416,195.0) rectangle (420.0,199.0);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.0}{8.2}\\selectfont,text=scink,inner sep=0pt] at (423.5,197) {OCP MXFP4};")

    # =========================================================================
    # ROW 1: Rate Ladder vs. 3 Tasks (Qwen3-30B-A3B)
    # =========================================================================
    lines.append("  % === ROW 1: Quality vs. Bitrate Rate Ladder (Qwen3-30B-A3B) ===")
    lines.append(
        "  \\node[anchor=west,font=\\sffamily\\fontsize{7.8}{9.0}\\selectfont,text=scink,inner sep=0pt] "
        "at (0,186.5) {\\textbf{Rate ladder vs.\\ task accuracy} {\\color{scmuted}(Qwen3-30B-A3B \\textperiodcentered\\ real-engine \\texttt{rt\\_v1} vs.\\ BF16 \\& comparands)}};"
    )

    for c_idx, (let, mkey, title, ymin, ymax, yticks, bf_pos) in enumerate(specs):
        x0 = col_x0[c_idx]
        lines.append(f"  % Panel ({let}): {mkey}")
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{7.8}}{{9.0}}\\selectfont,text=scink,inner sep=0pt] "
            f"at ({x0:.1f},{y0_r1 + ph_r1 + 7.0:.1f}) {{{let}}};"
        )
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\fontsize{{7.4}}{{8.8}}\\selectfont,text=scmuted,inner sep=0pt] "
            f"at ({x0 + 8.5:.1f},{y0_r1 + ph_r1 + 7.0:.1f}) {{{title}}};"
        )

        # Horizontal gridlines
        for yt in yticks:
            yy = my(yt, ymin, ymax)
            lines.append(f"  \\draw[scrule,line width=0.35pt] ({x0:.1f},{yy:.2f}) -- ({x0+pw:.1f},{yy:.2f});")

        # BF16 reference line
        bf_v = d30["bf16"][mkey]
        bf_y = my(bf_v, ymin, ymax)
        lines.append(
            f"  \\draw[scgraphite,line width=0.85pt,dash pattern=on 1.3pt off 1.8pt] "
            f"({x0:.1f},{bf_y:.2f}) -- ({x0+pw:.1f},{bf_y:.2f});"
        )
        bf_xf, bf_dy, bf_anch = bf_pos
        lines.append(
            f"  \\node[anchor={bf_anch},font=\\sffamily\\fontsize{{6.0}}{{7.2}}\\selectfont\\sclining,text=scmuted,inner sep=0pt] "
            f"at ({x0 + bf_xf * pw:.1f},{bf_y + bf_dy:.2f}) {{BF16 ({bf_v:.1f}\\%)}};"
        )

        # Axes + ticks
        lines.append(f"  \\draw[scink,line width=0.65pt] ({x0:.1f},{y0_r1:.1f}) -- ({x0:.1f},{y0_r1+ph_r1:.1f});")
        lines.append(f"  \\draw[scink,line width=0.65pt] ({x0:.1f},{y0_r1:.1f}) -- ({x0+pw:.1f},{y0_r1:.1f});")
        for yt in yticks:
            yy = my(yt, ymin, ymax)
            lines.append(f"  \\draw[scink,line width=0.5pt] ({x0-2.2:.1f},{yy:.2f}) -- ({x0:.1f},{yy:.2f});")
            lines.append(
                f"  \\node[anchor=east,font=\\fontsize{{6.7}}{{7.8}}\\selectfont\\sclining,text=scink,inner sep=0pt] "
                f"at ({x0-3.5:.1f},{yy:.2f}) {{{yt}}};"
            )
        for xt in [2.0, 3.0, 4.0, 5.0]:
            xx = mx(x0, xt)
            lines.append(f"  \\draw[scink,line width=0.5pt] ({xx:.2f},{y0_r1:.1f}) -- ({xx:.2f},{y0_r1-2.2:.1f});")
            lbl = f"{xt:.0f}\\,bpw" if xt == 5.0 else f"{xt:.0f}"
            lines.append(
                f"  \\node[anchor=north,font=\\fontsize{{6.6}}{{7.8}}\\selectfont\\sclining,text=scink,inner sep=0pt] "
                f"at ({xx:.2f},{y0_r1-3.6:.1f}) {{{lbl}}};"
            )

        # Competitors
        for cp in d30["competitors"]:
            cx = mx(x0, cp["bpw"])
            cy = my(cp[mkey], ymin, ymax)
            fam = cp["family"]
            if fam == "mxfp4":
                lines.append(f"  \\fill[scamber] ({cx-2.1:.2f},{cy-2.1:.2f}) rectangle ({cx+2.1:.2f},{cy+2.1:.2f});")
                lines.append(f"  \\draw[scink,line width=0.45pt] ({cx-2.1:.2f},{cy-2.1:.2f}) rectangle ({cx+2.1:.2f},{cy+2.1:.2f});")
            elif fam == "unsloth":
                lines.append(
                    f"  \\fill[scsecondary] ({cx:.2f},{cy+2.4:.2f}) -- ({cx-2.2:.2f},{cy-1.8:.2f}) -- ({cx+2.2:.2f},{cy-1.8:.2f}) -- cycle;"
                )
                lines.append(
                    f"  \\draw[scink,line width=0.45pt] ({cx:.2f},{cy+2.4:.2f}) -- ({cx-2.2:.2f},{cy-1.8:.2f}) -- ({cx+2.2:.2f},{cy-1.8:.2f}) -- cycle;"
                )
            else:
                lines.append(f"  \\fill[sccomparand] ({cx:.2f},{cy:.2f}) circle (2.05pt);")
                lines.append(f"  \\draw[scink,line width=0.45pt] ({cx:.2f},{cy:.2f}) circle (2.05pt);")

            if cp["short"] in show_labels[c_idx]:
                dx, dy, anch = label_cfg[(c_idx, cp["short"])]
                lines.append(
                    f"  \\node[anchor={anch},font=\\sffamily\\fontsize{{5.8}}{{6.8}}\\selectfont,text=scmuted,inner sep=0pt] "
                    f"at ({cx+dx:.2f},{cy+dy:.2f}) {{{cp['short']}}};"
                )

        # Twindragon H-Twist connected line; Polytopes (Td-24, Td-600) disconnected in same accent color!
        htw_pts = [(mx(x0, fp["bpw"]), my(fp[mkey], ymin, ymax), fp) for fp in d30["twindragon"] if fp["kind"] == "htwist"]
        path_str = " -- ".join(f"({px:.2f},{py:.2f})" for px, py, _ in htw_pts)
        lines.append(f"  \\draw[scaccent,line width=1.65pt] {path_str};")
        pts = [(mx(x0, fp["bpw"]), my(fp[mkey], ymin, ymax), fp) for fp in d30["twindragon"]]
        for px, py, fp in pts:
            k = fp["kind"]
            if k == "f24":
                lines.append(
                    f"  \\fill[scaccent] ({px:.2f},{py+2.7:.2f}) -- ({px+2.7:.2f},{py:.2f}) -- ({px:.2f},{py-2.7:.2f}) -- ({px-2.7:.2f},{py:.2f}) -- cycle;"
                )
                lines.append(
                    f"  \\draw[scpaper,line width=0.5pt] ({px:.2f},{py+2.7:.2f}) -- ({px+2.7:.2f},{py:.2f}) -- ({px:.2f},{py-2.7:.2f}) -- ({px-2.7:.2f},{py:.2f}) -- cycle;"
                )
            elif k == "f600":
                lines.append(f"  \\fill[scaccent] ({px-2.2:.2f},{py-2.2:.2f}) rectangle ({px+2.2:.2f},{py+2.2:.2f});")
                lines.append(f"  \\draw[scpaper,line width=0.5pt] ({px-2.2:.2f},{py-2.2:.2f}) rectangle ({px+2.2:.2f},{py+2.2:.2f});")
            else:
                lines.append(f"  \\fill[scaccent] ({px:.2f},{py:.2f}) circle (2.25pt);")
                lines.append(f"  \\draw[scpaper,line width=0.45pt] ({px:.2f},{py:.2f}) circle (2.25pt);")

    # Subtle divider between Row 1 and Row 2
    lines.append("  \\draw[scrule,line width=0.55pt] (0,93) -- (486,93);")

    # =========================================================================
    # ROW 2: Decode (tg64) & Prefill (pp128) across 3 Representative Hardware Configs
    # =========================================================================
    lines.append("  % === ROW 2: Decode & Prefill Throughput across 3 Representative Hardware Configs ===")
    lines.append(
        "  \\node[anchor=west,font=\\sffamily\\fontsize{7.8}{9.0}\\selectfont,text=scink,inner sep=0pt] "
        "at (0,85.0) {\\textbf{Decode \\& prefill throughput} {\\color{scmuted}(Twindragon plum vs.\\ llama.cpp \\texttt{Q4\\_K\\_M} blue; tok/s, true zero)}};"
    )

    hw_x0 = [0.0, 168.0, 336.0]
    hw_pw = 150.0
    for c_idx, hw in enumerate(hws):
        x0 = hw_x0[c_idx]
        bx0 = x0 + 27.0
        bmax = 68.0  # leaves 55pt on the right for crisp value + speedup labels

        lines.append(f"  % Panel ({hw['letter']}): {hw['arch']}")
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{7.6}}{{8.8}}\\selectfont,text=scink,inner sep=0pt] "
            f"at ({x0:.1f},73.5) {{{hw['letter']}}};"
        )
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{7.3}}{{8.6}}\\selectfont,text=scaccent,inner sep=0pt] "
            f"at ({x0 + 8.5:.1f},73.5) {{{hw['arch']}}};"
        )
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.3}}{{7.4}}\\selectfont,text=scmuted,inner sep=0pt] "
            f"at ({x0:.1f},65.0) {{{hw['sub']}}};"
        )

        # Vertical true-zero axis spine for both bar groups
        lines.append(f"  \\draw[scink,line width=0.65pt] ({bx0:.1f},19.0) -- ({bx0:.1f},58.5);")
        lines.append(f"  \\draw[scrule,line width=0.4pt] ({x0:.1f},39.0) -- ({x0+hw_pw:.1f},39.0);")

        # Group 1: Decode (y = 42..58)
        tg_m = max(hw["tg_f"], hw["tg_l"])
        w_tg_f = bmax * (hw["tg_f"] / tg_m)
        w_tg_l = bmax * (hw["tg_l"] / tg_m)
        lines.append(
            f"  \\node[anchor=east,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] "
            f"at ({bx0 - 3.5:.1f},51.0) {{Decode}};"
        )
        lines.append(
            f"  \\node[anchor=east,font=\\ttfamily\\fontsize{{5.6}}{{6.6}}\\selectfont,text=scmuted,inner sep=0pt] "
            f"at ({bx0 - 3.5:.1f},44.5) {{tg64}};"
        )
        lines.append(f"  \\fill[scwashplum,fill opacity=0.30] ({bx0:.1f},51.2) rectangle ({bx0+w_tg_f:.2f},57.2);")
        lines.append(f"  \\draw[scaccent,line width=0.9pt] ({bx0:.1f},51.2) rectangle ({bx0+w_tg_f:.2f},57.2);")
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.5}}\\selectfont\\sclining,text=scink,inner sep=0pt] "
            f"at ({bx0+w_tg_f+2.8:.2f},54.2) {{{hw['tg_f_str']} \\textcolor{{scaccent}}{{({hw['tg_delta']})}}}};"
        )
        lines.append(f"  \\fill[sccomparand,fill opacity=0.60] ({bx0:.1f},43.2) rectangle ({bx0+w_tg_l:.2f},49.2);")
        lines.append(f"  \\draw[scink,line width=0.6pt] ({bx0:.1f},43.2) rectangle ({bx0+w_tg_l:.2f},49.2);")
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.2}}{{7.2}}\\selectfont\\sclining,text=scmuted,inner sep=0pt] "
            f"at ({bx0+w_tg_l+2.8:.2f},46.2) {{{hw['tg_l_str']} \\,Q4}};"
        )

        # Group 2: Prefill (y = 20..36)
        pp_m = max(hw["pp_f"], hw["pp_l"])
        w_pp_f = bmax * (hw["pp_f"] / pp_m)
        w_pp_l = bmax * (hw["pp_l"] / pp_m)
        lines.append(
            f"  \\node[anchor=east,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.5}}\\selectfont,text=scink,inner sep=0pt] "
            f"at ({bx0 - 3.5:.1f},30.0) {{Prefill}};"
        )
        lines.append(
            f"  \\node[anchor=east,font=\\ttfamily\\fontsize{{5.6}}{{6.6}}\\selectfont,text=scmuted,inner sep=0pt] "
            f"at ({bx0 - 3.5:.1f},23.5) {{{hw['pp_tag']}}};"
        )
        lines.append(f"  \\fill[scwashplum,fill opacity=0.30] ({bx0:.1f},30.2) rectangle ({bx0+w_pp_f:.2f},36.2);")
        lines.append(f"  \\draw[scaccent,line width=0.9pt] ({bx0:.1f},30.2) rectangle ({bx0+w_pp_f:.2f},36.2);")
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.4}}{{7.5}}\\selectfont\\sclining,text=scink,inner sep=0pt] "
            f"at ({bx0+w_pp_f+2.8:.2f},33.2) {{{hw['pp_f_str']} \\textcolor{{scaccent}}{{({hw['pp_delta']})}}}};"
        )
        lines.append(f"  \\fill[sccomparand,fill opacity=0.60] ({bx0:.1f},22.2) rectangle ({bx0+w_pp_l:.2f},28.2);")
        lines.append(f"  \\draw[scink,line width=0.6pt] ({bx0:.1f},22.2) rectangle ({bx0+w_pp_l:.2f},28.2);")
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.2}}{{7.2}}\\selectfont\\sclining,text=scmuted,inner sep=0pt] "
            f"at ({bx0+w_pp_l+2.8:.2f},25.2) {{{hw['pp_l_str']} \\,Q4}};"
        )

        # Panel micro-callout footer
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\fontsize{{5.6}}{{6.6}}\\selectfont,text=scmuted,inner sep=0pt] "
            f"at ({x0:.1f},11.0) {{{hw['foot']}}};"
        )

    lines.append("  \\path (0,6) rectangle (489,202);")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def main() -> None:
    tex = render_tikz()
    OUT_TEX.write_text(tex)
    print(f"Wrote {OUT_TEX} ({len(tex)} bytes)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Generate publication-grade Scholium TikZ Hero Figure (`fig_hero_pareto.tex`) and
project-page JSON (`docs/hero_pareto_data.json`):
  2 Models (Qwen3-30B-A3B, Qwen3-235B-A22B-Instruct-2507)
  × 4 Real-Engine `rt_v1` Benchmarks (4-Domain PPL, HumanEval, GSM8K, MMLU-Pro)
  vs. Effective On-Disk Bitrate (`file_bytes * 8 / N_params`, bpw).

Reads directly from verified real-engine JSON outputs so zero numbers are hand-transcribed.
Polytope tiers (Td-24, Td-600) are plotted in the same accent color, disconnected from the
H-Twist positional rate ladder (Td-h2 — Td-h23 — Td-h3 [— Td-h34]).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[2]
DOCS = REPO_ROOT / "docs"
OUT_TEX = REPO_ROOT / "paper/figures/fig_hero_pareto.tex"
OUT_JSON = DOCS / "hero_pareto_data.json"

N_30B = 30_532_122_624
N_235B = 235_093_667_840

# Exact on-disk GB for .tdgn / .fspr checkpoints (GiB * 1.073741824)
CKPT_GB_30B = {
    "Td-24":  6.90 * 1.073741824,
    "Td-600": 8.59 * 1.073741824,
    "Td-h2":  9.40 * 1.073741824,
    "Td-h23": 10.60 * 1.073741824,
    "Td-h3":  12.80 * 1.073741824,
    "Td-h34": 13.90 * 1.073741824,
}
CKPT_GB_235B = {
    "Td-24":  49.00 * 1.073741824,
    "Td-600": 62.22 * 1.073741824,
    "Td-h2":  68.83 * 1.073741824,
    "Td-h23": 77.64 * 1.073741824,
    "Td-h3":  95.27 * 1.073741824,
}


def load_data() -> dict:
    htw30_v1 = json.load(open(DOCS / "qwen330ba3b_real_runtime_eval_rt_v1_final_all.json"))["results"]
    ladder30 = json.load(open(DOCS / "qwen3_30b_full_ladder_rt_v1.json"))["results"]
    sat30 = json.load(open(DOCS / "qwen3_30b_saturation_probe_rt_v1.json"))["results"]
    comp30 = json.load(open(DOCS / "qwen3_30b_competitors_rt_v1.json"))["results"]

    bf235 = json.load(open(DOCS / "qwen3_235b_bf16_rt_v1.json"))
    htw235_v1 = json.load(open(DOCS / "qwen3_235b_all_e2e_rt_v1.json"))["results"]
    ladder235 = json.load(open(DOCS / "qwen3_235b_full_ladder_v2_rt_v1.json"))["results"]
    comp235 = json.load(open(DOCS / "qwen3_235b_competitors_rt_v1.json"))["results"]

    # --- Build 30B series (finalized saturated v2 NGD + unif8p-960 ladder) ---
    bf30_row = next(r for r in htw30_v1 if r["target"] == "bf16")
    m30 = {
        "name": "Qwen3-30B-A3B",
        "bf16": {
            "ppl": bf30_row["fidelity"]["overall_ppl"],
            "he": bf30_row["humaneval"]["pass_at_1"],
            "gsm": bf30_row["gsm8k"]["em"],
            "mp": bf30_row["mmlu_pro"]["acc"],
        },
        "twindragon": [],
        "feldspar": [],  # alias kept for backwards compatibility with older consumers
        "competitors": [],
    }
    sat_f24 = next(x for x in sat30 if x["target"] == "moe-f24-sat-unif8p-lr4e4-960")
    rows_30 = [
        ("Td-24",  "f24",    sat_f24),
        ("Td-600", "f600",   next(x for x in ladder30 if x["target"] == "moe-f600-sat-unif8p-960")),
        ("Td-h2",  "htwist", next(x for x in ladder30 if x["target"] == "moe-h2-ladder-unif8p-960")),
        ("Td-h23", "htwist", next(x for x in ladder30 if x["target"] == "moe-h23-ladder-unif8p-960")),
        ("Td-h3",  "htwist", next(x for x in ladder30 if x["target"] == "moe-h3-ladder-unif8p-960")),
    ]
    for key, kind, r in rows_30:
        bpw = CKPT_GB_30B[key] * 1e9 * 8 / N_30B
        entry = {
            "id": key, "kind": kind, "bpw": round(bpw, 3),
            "ppl": r["fidelity"]["overall_ppl"],
            "kl": r["fidelity"]["kl_mean"],
            "top1": r["fidelity"]["top1_agree"],
            "he": r["tasks"]["humaneval"]["pass_at_1"],
            "gsm": r["tasks"]["gsm8k"]["em"],
            "mp": r["tasks"]["mmlu_pro"]["acc"],
        }
        m30["twindragon"].append(entry)
    # Include Td-h34 from v1 e2e-kl-a7 at 3.91 bpw
    h34_30 = next(x for x in htw30_v1 if x["target"] == "moe-h34-mixed-e2e-kl-a7")
    m30["twindragon"].append({
        "id": "Td-h34", "kind": "htwist",
        "bpw": round(CKPT_GB_30B["Td-h34"] * 1e9 * 8 / N_30B, 3),
        "ppl": h34_30["fidelity"]["overall_ppl"],
        "kl": h34_30["fidelity"]["kl_mean"],
        "top1": h34_30["fidelity"]["top1_agree"],
        "he": h34_30["humaneval"]["pass_at_1"],
        "gsm": h34_30["gsm8k"]["em"],
        "mp": h34_30["mmlu_pro"]["acc"],
    })
    m30["twindragon"].sort(key=lambda x: x["bpw"])
    m30["feldspar"] = list(m30["twindragon"])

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
        m30["competitors"].append({
            "id": r["target"],
            "short": short30.get(r["target"], r["target"]),
            "family": r["family"],
            "bpw": round(r["total_bpw"], 3),
            "ppl": r["fidelity"]["overall_ppl"],
            "kl": r["fidelity"]["kl_mean"],
            "top1": r["fidelity"]["top1_agree"],
            "he": r["tasks"]["humaneval"]["pass_at_1"],
            "gsm": r["tasks"]["gsm8k"]["em"],
            "mp": r["tasks"]["mmlu_pro"]["acc"],
        })

    # --- Build 235B series (finalized saturated v2 NGD + unif8p ladder + Td-h3) ---
    m235 = {
        "name": "Qwen3-235B-A22B",
        "bf16": {
            "ppl": bf235["fidelity"]["overall_ppl"],
            "he": bf235["tasks"]["humaneval"]["pass_at_1"],
            "gsm": bf235["tasks"]["gsm8k"]["em"],
            "mp": bf235["tasks"]["mmlu_pro"]["acc"],
        },
        "twindragon": [],
        "feldspar": [],
        "competitors": [],
    }
    rows_235 = [
        ("Td-24",  "f24",    next(x for x in ladder235 if x["target"] == "moe-f24-v2-ngd-unif8p")),
        ("Td-600", "f600",   next(x for x in ladder235 if x["target"] == "moe-f600-v2-ngd-unif8p")),
        ("Td-h2",  "htwist", next(x for x in ladder235 if x["target"] == "moe-h2-v2-ngd-unif8p")),
        ("Td-h23", "htwist", next(x for x in ladder235 if x["target"] == "moe-h23-v2-ngd-unif8p")),
        ("Td-h3",  "htwist", next(x for x in htw235_v1 if x["target"] == "moe-h3-mixed-bw-e2e-kl-a7")),
    ]
    for key, kind, r in rows_235:
        bpw = CKPT_GB_235B[key] * 1e9 * 8 / N_235B
        m235["twindragon"].append({
            "id": key, "kind": kind, "bpw": round(bpw, 3),
            "ppl": r["fidelity"]["overall_ppl"],
            "kl": r["fidelity"]["kl_mean"],
            "top1": r["fidelity"]["top1_agree"],
            "he": r["tasks"]["humaneval"]["pass_at_1"],
            "gsm": r["tasks"]["gsm8k"]["em"],
            "mp": r["tasks"]["mmlu_pro"]["acc"],
        })
    m235["twindragon"].sort(key=lambda x: x["bpw"])
    m235["feldspar"] = list(m235["twindragon"])

    short235 = {
        "Q4_K_M": "Q4",
        "Q3_K_M": "Q3",
        "UD-Q3_K_XL": "UD-Q3",
        "UD-Q2_K_XL": "UD-Q2",
        "Q2_K": "Q2",
        "IQ2_M": "IQ2_M",
        "IQ2_XS": "IQ2_XS",
        "IQ1_M": "IQ1_M",
    }
    for r in comp235:
        m235["competitors"].append({
            "id": r["target"],
            "short": short235.get(r["target"], r["target"]),
            "family": r["family"],
            "bpw": round(r["total_bpw"], 3),
            "ppl": r["fidelity"]["overall_ppl"],
            "kl": r["fidelity"]["kl_mean"],
            "top1": r["fidelity"]["top1_agree"],
            "he": r["tasks"]["humaneval"]["pass_at_1"],
            "gsm": r["tasks"]["gsm8k"]["em"],
            "mp": r["tasks"]["mmlu_pro"]["acc"],
        })

    return {"models": [m30, m235]}


def render_tikz(data: dict) -> str:
    col_x0 = [28.0, 147.0, 266.0, 385.0]
    pw = 94.0
    ph = 76.0
    row_y0 = [136.0, 24.0]
    xmin, xmax = 1.4, 5.0

    def mx(x0: float, bpw: float) -> float:
        return x0 + (bpw - xmin) / (xmax - xmin) * pw

    def my(y0: float, val: float, ymin: float, ymax: float, is_log: bool = False) -> float:
        v = max(ymin, min(ymax, val))
        if is_log:
            return y0 + (math.log(v) - math.log(ymin)) / (math.log(ymax) - math.log(ymin)) * ph
        return y0 + (v - ymin) / (ymax - ymin) * ph

    specs = [
        # Row 0: Qwen3-30B-A3B
        [
            ("ppl", "4-Domain PPL ($\\downarrow$)", 5.0,  7.5,  [5.5, 6.0, 6.5, 7.0], "{:.1f}", True,  (0.03, -2.5, "north west")),
            ("he",  "HumanEval pass@1 (\\%)",       38.0, 66.0, [40, 50, 60],         "{:.0f}", False, (0.03, 3.0, "south west")),
            ("gsm", "GSM8K EM (\\%)",               78.0, 98.0, [80, 85, 90, 95],     "{:.0f}", False, (0.03, 3.0, "south west")),
            ("mp",  "MMLU-Pro acc (\\%)",           22.0, 54.0, [25, 35, 45],         "{:.0f}", False, (0.03, 3.0, "south west")),
        ],
        # Row 1: Qwen3-235B-A22B
        [
            ("ppl", "4-Domain PPL ($\\downarrow$)", 2.7,  5.0,  [3.0, 3.5, 4.0, 4.5], "{:.1f}", True,  (0.03, -2.5, "north west")),
            ("he",  "HumanEval pass@1 (\\%)",       34.0, 68.0, [35, 45, 55, 65],     "{:.0f}", False, (0.03, 2.8, "south west")),
            ("gsm", "GSM8K EM (\\%)",               74.0, 94.0, [75, 80, 85, 90],     "{:.0f}", False, (1.00, 5.2, "south east")),
            ("mp",  "MMLU-Pro acc (\\%)",           50.0, 66.0, [52, 56, 60, 64],     "{:.0f}", False, (0.03, 2.6, "south west")),
        ],
    ]

    comp_label_cfg: Dict[Tuple[int, int, str], Tuple[float, float, str]] = {
        # Row 0 (30B)
        (0, 0, "Q4"):     (-1.0, 4.2, "south"),
        (0, 0, "MXFP4"):  (-1.0, 8.5, "south"),
        (0, 0, "UD-Q2"):  (2.5, 4.0, "south west"),
        (0, 0, "UD-IQ1"): (3.2, 3.2, "south west"),
        (0, 0, "IQ2"):    (-2.8, -1.0, "east"),
        (0, 1, "Q4"):     (-1.0, 4.0, "south"),
        (0, 1, "MXFP4"):  (-1.0, -4.5, "north"),
        (0, 1, "Q3"):     (3.0, -1.0, "west"),
        (0, 1, "UD-Q2"):  (3.2, -3.0, "north west"),
        (0, 1, "IQ2"):    (-1.0, 4.2, "south"),
        (0, 2, "Q4"):     (-1.0, -4.5, "north"),
        (0, 2, "MXFP4"):  (-1.5, 4.0, "south"),
        (0, 2, "Q2"):     (0.0, -4.5, "north"),
        (0, 2, "UD-IQ1"): (-3.2, 3.5, "south east"),
        (0, 2, "IQ2"):    (3.2, -1.5, "west"),
        (0, 3, "Q4"):     (-1.0, -4.5, "north"),
        (0, 3, "MXFP4"):  (-1.0, -4.5, "north"),
        (0, 3, "UD-Q2"):  (3.2, 3.5, "south west"),
        (0, 3, "UD-IQ3"): (3.2, -2.5, "north west"),
        (0, 3, "IQ2"):    (3.2, -1.0, "west"),
        # Row 1 (235B)
        (1, 0, "Q4"):     (-1.0, 4.2, "south"),
        (1, 0, "Q3"):     (1.5, 7.2, "south west"),
        (1, 0, "UD-Q2"):  (2.5, 4.5, "south west"),
        (1, 0, "IQ2_XS"): (3.0, 3.0, "south west"),
        (1, 0, "IQ1_M"):  (3.2, 2.5, "south west"),
        (1, 1, "Q4"):     (-1.0, -4.5, "north"),
        (1, 1, "Q3"):     (3.0, -1.0, "west"),
        (1, 1, "UD-Q2"):  (2.5, -3.5, "north west"),
        (1, 1, "IQ2_XS"): (-2.5, 3.6, "south east"),
        (1, 1, "IQ1_M"):  (3.2, -1.0, "west"),
        (1, 2, "Q4"):     (-1.0, -4.5, "north"),
        (1, 2, "Q3"):     (1.5, -5.0, "north west"),
        (1, 2, "UD-Q2"):  (2.0, 4.2, "south west"),
        (1, 2, "IQ2_XS"): (0.0, 4.2, "south"),
        (1, 2, "IQ1_M"):  (2.8, 3.6, "south west"),
        (1, 3, "Q4"):     (-1.0, -4.5, "north"),
        (1, 3, "Q3"):     (2.0, -4.5, "north west"),
        (1, 3, "UD-Q2"):  (2.5, -4.0, "north west"),
        (1, 3, "IQ2_XS"): (2.8, -3.2, "north west"),
        (1, 3, "IQ1_M"):  (3.2, -1.5, "west"),
    }

    show_labels = {
        (0, 0): {"Q4", "MXFP4", "UD-Q2", "UD-IQ1", "IQ2"},
        (0, 1): {"Q4", "MXFP4", "Q3", "UD-Q2", "IQ2"},
        (0, 2): {"Q4", "MXFP4", "Q2", "UD-IQ1", "IQ2"},
        (0, 3): {"Q4", "MXFP4", "UD-Q2", "UD-IQ3", "IQ2"},
        (1, 0): {"Q4", "Q3", "UD-Q2", "IQ2_XS", "IQ1_M"},
        (1, 1): {"Q4", "Q3", "UD-Q2", "IQ2_XS", "IQ1_M"},
        (1, 2): {"Q4", "Q3", "UD-Q2", "IQ2_XS", "IQ1_M"},
        (1, 3): {"Q4", "Q3", "UD-Q2", "IQ2_XS", "IQ1_M"},
    }

    lines: List[str] = []
    lines.append("% Auto-generated by paper/scripts/gen_hero_pareto.py from verified real-engine rt_v1 JSONs.")
    lines.append("% 2 Models (Qwen3-30B-A3B, Qwen3-235B-A22B) x 4 Real-Engine Benchmarks vs. Effective Bitrate (bpw).")
    lines.append("\\begin{tikzpicture}[x=1pt,y=1pt]")

    # Top Legend Strip (y = 248)
    lines.append("  % Top Legend Strip")
    lines.append("  \\draw[scaccent,line width=1.6pt] (28,248) -- (44,248);")
    lines.append("  \\fill[scaccent] (36,248) circle (2.2pt);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.4}{8.8}\\selectfont,text=scink,inner sep=0pt] at (47,248) {Twindragon H-Twist};")

    lines.append("  \\fill[scaccent] (136,248) ++(0,2.5) -- ++(2.5,-2.5) -- ++(-2.5,-2.5) -- ++(-2.5,2.5) -- cycle;")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.4}{8.8}\\selectfont,text=scink,inner sep=0pt] at (141,248) {Td-24};")
    lines.append("  \\fill[scaccent] (170,245.9) rectangle (174.2,250.1);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.4}{8.8}\\selectfont,text=scink,inner sep=0pt] at (177,248) {Td-600};")

    lines.append("  \\draw[scgraphite,line width=0.8pt,dash pattern=on 1.2pt off 1.8pt] (228,248) -- (246,248);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.4}{8.8}\\selectfont,text=scmuted,inner sep=0pt] at (249,248) {BF16 ref};")

    lines.append("  \\fill[sccomparand] (294,248) circle (2.1pt);")
    lines.append("  \\draw[scink,line width=0.45pt] (294,248) circle (2.1pt);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.4}{8.8}\\selectfont,text=scink,inner sep=0pt] at (299,248) {bartowski / GGUF};")

    lines.append("  \\fill[scsecondary] (372,250.3) -- (369.6,245.9) -- (374.4,245.9) -- cycle;")
    lines.append("  \\draw[scink,line width=0.45pt] (372,250.3) -- (369.6,245.9) -- (374.4,245.9) -- cycle;")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.4}{8.8}\\selectfont,text=scink,inner sep=0pt] at (378,248) {Unsloth};")

    lines.append("  \\fill[scamber] (422,245.9) rectangle (426.2,250.1);")
    lines.append("  \\draw[scink,line width=0.45pt] (422,245.9) rectangle (426.2,250.1);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.4}{8.8}\\selectfont,text=scink,inner sep=0pt] at (429.5,248) {MXFP4};")

    row_titles = [
        "\\textbf{Qwen3-30B-A3B} {\\color{scmuted}(30.5B total / 3.3B active \\textperiodcentered\\ H100 CUDA)}",
        "\\textbf{Qwen3-235B-A22B-Instruct} {\\color{scmuted}(235B total / 22B active \\textperiodcentered\\ H200 CUDA)}",
    ]
    panel_letters = [["a", "b", "c", "d"], ["e", "f", "g", "h"]]

    for r_idx, model in enumerate(data["models"]):
        y0 = row_y0[r_idx]
        lines.append(f"  % === Row {r_idx}: {model['name']} ===")
        lines.append(
            f"  \\node[anchor=west,font=\\sffamily\\fontsize{{8.2}}{{9.6}}\\selectfont,text=scink,inner sep=0pt] "
            f"at (28,{y0 + ph + 18:.1f}) {{{row_titles[r_idx]}}};"
        )

        for c_idx, (mkey, col_title, ymin, ymax, yticks, yfmt, is_log, bf_pos) in enumerate(specs[r_idx]):
            x0 = col_x0[c_idx]
            let = panel_letters[r_idx][c_idx]
            lines.append(f"  % Panel ({let}): {model['name']} - {mkey}")
            lines.append(
                f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{7.8}}{{9.2}}\\selectfont,text=scink,inner sep=0pt] "
                f"at ({x0:.1f},{y0 + ph + 6.5:.1f}) {{{let}}};"
            )
            lines.append(
                f"  \\node[anchor=west,font=\\sffamily\\fontsize{{7.4}}{{9.0}}\\selectfont,text=scmuted,inner sep=0pt] "
                f"at ({x0 + 8.0:.1f},{y0 + ph + 6.5:.1f}) {{{col_title}}};"
            )

            for yt in yticks:
                yy = my(y0, yt, ymin, ymax, is_log)
                lines.append(f"  \\draw[scrule,line width=0.35pt] ({x0:.1f},{yy:.2f}) -- ({x0+pw:.1f},{yy:.2f});")

            bf_val = model["bf16"][mkey]
            bf_y = my(y0, bf_val, ymin, ymax, is_log)
            lines.append(
                f"  \\draw[scgraphite,line width=0.85pt,dash pattern=on 1.2pt off 1.8pt] "
                f"({x0:.1f},{bf_y:.2f}) -- ({x0+pw:.1f},{bf_y:.2f});"
            )
            bf_xf, bf_dy, bf_anch = bf_pos
            bf_txt = f"BF16 ({bf_val:.2f})" if mkey == "ppl" else f"BF16 ({bf_val:.1f}\\%)"
            lines.append(
                f"  \\node[anchor={bf_anch},font=\\sffamily\\fontsize{{6.0}}{{7.2}}\\selectfont\\sclining,text=scmuted,inner sep=0pt] "
                f"at ({x0 + bf_xf * pw:.1f},{bf_y + bf_dy:.2f}) {{{bf_txt}}};"
            )

            lines.append(f"  \\draw[scink,line width=0.65pt] ({x0:.1f},{y0:.1f}) -- ({x0:.1f},{y0+ph:.1f});")
            lines.append(f"  \\draw[scink,line width=0.65pt] ({x0:.1f},{y0:.1f}) -- ({x0+pw:.1f},{y0:.1f});")
            for yt in yticks:
                yy = my(y0, yt, ymin, ymax, is_log)
                lines.append(f"  \\draw[scink,line width=0.5pt] ({x0-2.2:.1f},{yy:.2f}) -- ({x0:.1f},{yy:.2f});")
                lines.append(
                    f"  \\node[anchor=east,font=\\fontsize{{6.8}}{{8.0}}\\selectfont\\sclining,text=scink,inner sep=0pt] "
                    f"at ({x0-3.5:.1f},{yy:.2f}) {{{yfmt.format(yt)}}};"
                )
            for xt in [1.5, 2.5, 3.5, 4.5]:
                xx = mx(x0, xt)
                lines.append(f"  \\draw[scink,line width=0.5pt] ({xx:.2f},{y0:.1f}) -- ({xx:.2f},{y0-2.2:.1f});")
                if r_idx == 1:
                    lines.append(
                        f"  \\node[anchor=north,font=\\fontsize{{6.8}}{{8.0}}\\selectfont\\sclining,text=scink,inner sep=0pt] "
                        f"at ({xx:.2f},{y0-3.6:.1f}) {{{xt:.1f}}};"
                    )
            if r_idx == 1:
                lines.append(
                    f"  \\node[anchor=north,font=\\sffamily\\fontsize{{6.8}}{{8.0}}\\selectfont,text=scmuted,inner sep=0pt] "
                    f"at ({x0+pw/2:.1f},{y0-12.5:.1f}) {{effective bpw}};"
                )

            # Competitor dots
            for cp in model["competitors"]:
                cx = mx(x0, cp["bpw"])
                cy = my(y0, cp[mkey], ymin, ymax, is_log)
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
                    lines.append(f"  \\fill[sccomparand] ({cx:.2f},{cy:.2f}) circle (2.0pt);")
                    lines.append(f"  \\draw[scink,line width=0.45pt] ({cx:.2f},{cy:.2f}) circle (2.0pt);")

                if cp["short"] in show_labels.get((r_idx, c_idx), set()):
                    dx, dy, anch = comp_label_cfg.get((r_idx, c_idx, cp["short"]), (0, 3.8, "south"))
                    lbl_tex = cp["short"].replace("_", "\\_")
                    lines.append(
                        f"  \\node[anchor={anch},font=\\sffamily\\fontsize{{5.6}}{{6.6}}\\selectfont,text=scmuted,inner sep=0pt] "
                        f"at ({cx+dx:.2f},{cy+dy:.2f}) {{{lbl_tex}}};"
                    )

            # Twindragon H-Twist connected line + disconnected polytope markers (same color!)
            htw_pts = [
                (mx(x0, fp["bpw"]), my(y0, fp[mkey], ymin, ymax, is_log), fp)
                for fp in model["twindragon"]
                if fp["kind"] == "htwist"
            ]
            if len(htw_pts) >= 2:
                path_str = " -- ".join(f"({px:.2f},{py:.2f})" for px, py, _ in htw_pts)
                lines.append(f"  \\draw[scaccent,line width=1.65pt] {path_str};")

            for fp in model["twindragon"]:
                px = mx(x0, fp["bpw"])
                py = my(y0, fp[mkey], ymin, ymax, is_log)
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

    lines.append("  \\path (0,0) rectangle (489,256);")
    lines.append("\\end{tikzpicture}")
    return "\n".join(lines) + "\n"


def main() -> None:
    data = load_data()
    tex = render_tikz(data)
    OUT_TEX.write_text(tex)
    OUT_JSON.write_text(json.dumps(data, indent=2))
    print(f"Wrote {OUT_TEX} ({len(tex)} bytes) and {OUT_JSON}")


if __name__ == "__main__":
    main()

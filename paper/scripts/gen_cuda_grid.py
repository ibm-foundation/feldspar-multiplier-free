#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Generate Figure 8a (`paper/figures/fig_grid_cuda.tex`) from verified JSONs:
  Row 1: OLMoE-1B-7B (A100-80GB Size, Decode tg64, Prefill pp128 vs. dPPL)
  Row 2: Qwen3-30B-A3B (A100-80GB Size, Decode tg64, Prefill pp128 vs. WT2 PPL)
  Row 3: Qwen3-235B-A22B (1x H200-141GB full 5-rate ladder Td-24..Td-h3 vs. llama.cpp
         IQ1_M/IQ2_XS/Q2_K/Q3_K_M, with 80 GiB H100 single-GPU cliff on Col 1)
  Row 4: Multi-GPU Batched Serving (S1: L4/A100/L40S/H100 B=1..32) &
         2-Level Tensor Core Cascade Attention (S2: 30B & 235B at P=16,384 vs. vLLM APC on H200)
"""

from __future__ import annotations
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DOCS = ROOT / "docs"
OUT = ROOT / "paper/figures/fig_grid_cuda.tex"


def main() -> None:
    h200 = json.load(open(DOCS / "h200_235b_bench.json"))
    s1 = json.load(open(DOCS / "scenarios_s1_gpu.json"))
    s2 = json.load(open(DOCS / "scenarios_s2_cascade.json"))
    bf235 = json.load(open(DOCS / "qwen3_235b_bf16_rt_v1.json"))["fidelity"]["overall_ppl"]
    lad235 = {r["target"]: r["fidelity"]["overall_ppl"] for r in json.load(open(DOCS / "qwen3_235b_full_ladder_v2_rt_v1.json"))["results"]}
    all235 = {r["target"]: r["fidelity"]["overall_ppl"] for r in json.load(open(DOCS / "qwen3_235b_all_e2e_rt_v1.json"))["results"]}
    cmp235 = {r["target"]: r["fidelity"]["overall_ppl"] for r in json.load(open(DOCS / "qwen3_235b_competitors_rt_v1.json"))["results"]}

    f_rows = {r["label"]: r for r in h200["feldspar"]["rows"]}
    l_rows = {r["label"]: r for r in h200["llamacpp"]["rows"]}

    # Row 3 data: 235B Twindragon 5-rate ladder + llama.cpp comparands
    td_235 = [
        ("Td-24",  f_rows["moe-f24"]["size_gib"],  lad235["moe-f24-v2-ngd-unif8p"],  f_rows["moe-f24"]["pp512"]["decode_wall_tps"],  f_rows["moe-f24"]["pp2048"]["prefill_tps"] / 1000.0),
        ("Td-600", f_rows["moe-f600"]["size_gib"], lad235["moe-f600-v2-ngd-unif8p"], f_rows["moe-f600"]["pp512"]["decode_wall_tps"], f_rows["moe-f600"]["pp2048"]["prefill_tps"] / 1000.0),
        ("Td-h2",  f_rows["moe-h2"]["size_gib"],   lad235["moe-h2-v2-ngd-unif8p"],   f_rows["moe-h2"]["pp512"]["decode_wall_tps"],   f_rows["moe-h2"]["pp2048"]["prefill_tps"] / 1000.0),
        ("Td-h23", f_rows["moe-h23"]["size_gib"],  lad235["moe-h23-v2-ngd-unif8p"],  f_rows["moe-h23"]["pp512"]["decode_wall_tps"],  f_rows["moe-h23"]["pp2048"]["prefill_tps"] / 1000.0),
        ("Td-h3",  f_rows["moe-h3"]["size_gib"],   all235["moe-h3-mixed-bw-e2e-kl-a7"], f_rows["moe-h3"]["pp512"]["decode_wall_tps"], f_rows["moe-h3"]["pp2048"]["prefill_tps"] / 1000.0),
    ]
    ll_235 = [
        ("IQ1\\_M",  l_rows["IQ1_M"]["size_gib"],  cmp235["IQ1_M"],  l_rows["IQ1_M"]["tg64"],  l_rows["IQ1_M"]["pp2048"] / 1000.0),
        ("IQ2\\_XS", l_rows["IQ2_XS"]["size_gib"], cmp235["IQ2_XS"], l_rows["IQ2_XS"]["tg64"], l_rows["IQ2_XS"]["pp2048"] / 1000.0),
        ("Q2\\_K",   l_rows["Q2_K"]["size_gib"],   cmp235["Q2_K"],   l_rows["Q2_K"]["tg64"],   l_rows["Q2_K"]["pp2048"] / 1000.0),
        ("Q3\\_K\\_M", l_rows["Q3_K_M"]["size_gib"], cmp235["Q3_K_M"], l_rows["Q3_K_M"]["tg64"], l_rows["Q3_K_M"]["pp2048"] / 1000.0),
    ]

    # Row 3 coordinate mappers (y=130..210, PPL 2.9..4.6 -> lower is better at bottom)
    def r3_y(ppl: float) -> float:
        return 130.0 + (ppl - 2.9) / (4.6 - 2.9) * 80.0

    def r3_x_sz(gb: float) -> float:
        return 34.0 + (gb - 40.0) / (115.0 - 40.0) * 120.0

    def r3_x_tg(tg: float) -> float:
        return 194.0 + (tg - 85.0) / (115.0 - 85.0) * 120.0

    def r3_x_pp(ppk: float) -> float:
        return 354.0 + (ppk - 0.5) / (4.5 - 0.5) * 120.0

    # Row 4 data:
    # Col 1: S1 Batched scaling (Qwen3-30B-A3B moe-h3) across L4, A100, L40S, H100 (B=1,8,16,32)
    def get_s1_30b(gpu: str):
        row = next(r for r in s1[gpu]["rows"] if r["model"] == "Qwen3-30B-A3B" and r["label"] == "moe-h3")
        b = row["batched"]
        return [
            row["pp128"]["tg64_tps"],
            b["b8"]["diverse"]["decode_agg_tps"],
            b["b16"]["diverse"]["decode_agg_tps"],
            b["b32"]["diverse"]["decode_agg_tps"],
        ]

    s1_h100 = get_s1_30b("H100")
    s1_l40s = get_s1_30b("L40S")
    s1_a100 = get_s1_30b("A100-80GB")
    s1_l4   = get_s1_30b("L4")

    # Col 2: S2 Cascade Attention 30B at P=16,384 (B=8,16,32,64): Twindragon H100 vs vLLM APC H200
    f_h100_30 = next(r for r in s2["feldspar_h100"]["rows"] if r["model"] == "Qwen3-30B-A3B")["cascade"]["P16384"]
    v_h200_30_fp8 = next(r for r in s2["vllm_apc_h200"]["rows"] if r["model"] == "Qwen3-30B-A3B" and r["precision"] == "FP8")["cascade"]["P16384"]
    v_h200_30_mx4 = next(r for r in s2["vllm_apc_h200"]["rows"] if r["model"] == "Qwen3-30B-A3B" and r["precision"] == "MXFP4")["cascade"]["P16384"]

    # Col 3: S2 Cascade Attention 235B at P=16,384 (B=8,16,32,64): Twindragon H100 (f600, f24) vs vLLM AWQ-W4A16 H200
    f_h100_235_f600 = next(r for r in s2["feldspar_h100"]["rows"] if r["model"] == "Qwen3-235B-A22B" and r["label"] == "moe-f600")["cascade"]["P16384"]
    f_h100_235_f24  = next(r for r in s2["feldspar_h100"]["rows"] if r["model"] == "Qwen3-235B-A22B" and r["label"] == "moe-f24")["cascade"]["P16384"]
    v_h200_235_awq  = next(r for r in s2["vllm_apc_h200"]["rows"] if r["model"] == "Qwen3-235B-A22B")["cascade"]["P16384"]

    lines = []
    lines.append("% Auto-generated by paper/scripts/gen_cuda_grid.py from verified JSONs.")
    lines.append("% Figure 8a (Section 4.3): Full-Page NVIDIA CUDA Small-Multiples Grid (4 rows x 3 columns)")
    lines.append("\\begin{tikzpicture}[x=1pt,y=1pt]")
    lines.append("  % Top Page Banner")
    lines.append("  \\fill[scwashplum,fill opacity=0.14] (0,524) rectangle (489,546);")
    lines.append("  \\draw[scaccent,line width=0.8pt] (0,524) rectangle (489,546);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{8.4}{10}\\selectfont,text=scink,inner sep=0pt] at (8,535) {Hardware: NVIDIA CUDA (L4, L40S, A100-80GB, H100-80GB, H200-141GB)};")
    lines.append("  \\node[anchor=east,font=\\sffamily\\fontsize{7.4}{9.0}\\selectfont,text=scaccent,inner sep=0pt] at (481,535) {Verified real CUDA engine vs.\\ llama.cpp \\& vLLM APC};")
    lines.append("")
    lines.append("  % Shared Key + Column Titles")
    lines.append("  \\draw[scaccent,line width=1.6pt] (0,512) -- (14,512); \\fill[scaccent] (7,512) circle (2.2pt);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.1}{8.5}\\selectfont,text=scink,inner sep=0pt] at (17,512) {Twindragon CUDA};")
    lines.append("  \\fill[sccomparand] (104,509.7) rectangle (108.6,514.3); \\draw[scink,line width=0.7pt] (104,509.7) rectangle (108.6,514.3);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.1}{8.5}\\selectfont,text=scink,inner sep=0pt] at (112,512) {llama.cpp CUDA / vLLM APC};")
    lines.append("  \\fill[scpaper] (240,509.7) rectangle (244.6,514.3); \\draw[sccatslate,line width=0.8pt] (240,509.7) rectangle (244.6,514.3);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.1}{8.5}\\selectfont,text=scink,inner sep=0pt] at (248,512) {OCP MXFP4};")
    lines.append("  \\draw[scgraphite,line width=0.6pt,dash pattern=on 2.5pt off 2pt] (312,512) -- (326,512);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{7.1}{8.5}\\selectfont,text=scmuted,inner sep=0pt] at (329,512) {BF16 ref / VRAM cap};")
    lines.append("")
    lines.append("  \\draw[scrule,line width=0.5pt] (0,503) -- (489,503);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.8}{9.4}\\selectfont,text=scink,inner sep=0pt] at (34,494) {Size (GiB) vs.\\ Quality $\\downarrow$};")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.8}{9.4}\\selectfont,text=scink,inner sep=0pt] at (194,494) {Decode (\\texttt{tg64}, tok/s) vs.\\ Quality $\\downarrow$};")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{7.8}{9.4}\\selectfont,text=scink,inner sep=0pt] at (354,494) {Prefill (k\\,tok/s) vs.\\ Quality $\\downarrow$};")

    # Rows 1 & 2 (preserved exact verified A100 panels)
    lines.append(r"""
  % =========================================================================
  % ROW 1: OLMoE-1B-7B (A100-80GB, y=384..468)
  % =========================================================================
  \node[anchor=west,font=\sffamily\bfseries\fontsize{8.0}{9.4}\selectfont,text=scaccent,inner sep=0pt] at (0,478) {OLMoE-1B-7B \normalfont\fontsize{7.1}{8.4}\selectfont\color{scmuted}(6.9B / 1.3B active · A100-80GB · Y = $\Delta$PPL vs.\ 4-bit \%; lower better)};
  \draw[scink,line width=0.7pt] (28,384) -- (28,468);
  \foreach \y/\lbl in {384/-2\%, 402.7/0\%, 430.7/+3\%, 458.7/+6\%} {
    \draw[scink,line width=0.55pt] (25.5,\y) -- (28,\y);
    \node[anchor=east,font=\fontsize{7.0}{8.2}\selectfont\sclining,text=scink,inner sep=0pt] at (23,\y) {\lbl};
  }
  \foreach \xa/\xb in {34/158, 194/318, 354/478} {
    \draw[scgraphite,line width=0.45pt,dash pattern=on 2pt off 2pt] (\xa,387.3) -- (\xb,387.3);
    \draw[scink,line width=0.7pt] (\xa,378) -- (\xb,378);
  }
  \node[anchor=south west,font=\sffamily\fontsize{6.4}{7.6}\selectfont,text=scmuted,inner sep=0pt] at (35,388.3) {BF16};
  \foreach \x/\lbl in {34/2.2, 82/3.0, 142/4.0} {
    \draw[scink,line width=0.55pt] (\x,378) -- (\x,375.5);
    \node[anchor=north,font=\fontsize{7.0}{8.2}\selectfont\sclining,text=scink,inner sep=0pt] at (\x,373.5) {\lbl\,GiB};
  }
  \draw[scaccent,line width=1.6pt] (80.2,410.8) -- (95.2,405.2) -- (125.2,402.7);
  \foreach \px/\py in {80.2/410.8, 95.2/405.2, 125.2/402.7} { \fill[scaccent] (\px,\py) circle (2.3pt); }
  \draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] (88.6,454.1) -- (137.2,402.7);
  \foreach \px/\py in {88.6/454.1, 137.2/402.7} {
    \fill[sccomparand] (\px-2.1,\py-2.1) rectangle (\px+2.1,\py+2.1);
    \draw[scink,line width=0.7pt] (\px-2.1,\py-2.1) rectangle (\px+2.1,\py+2.1);
  }
  \node[anchor=east,font=\sffamily\bfseries\fontsize{6.7}{8}\selectfont,text=scaccent,inner sep=0pt] at (76,412) {h3};
  \node[anchor=south,font=\sffamily\fontsize{6.7}{8}\selectfont,text=scaccent,inner sep=0pt] at (125,406) {h4};
  \node[anchor=west,font=\sffamily\fontsize{6.6}{8}\selectfont,text=scink,inner sep=0pt] at (93,454) {Q3\_K\_M};
  \node[anchor=north,font=\sffamily\fontsize{6.6}{8}\selectfont,text=scink,inner sep=0pt] at (141,398) {Q4\_K\_M};

  \foreach \x/\lbl in {194/500, 254/550, 314/600} {
    \draw[scink,line width=0.55pt] (\x,378) -- (\x,375.5);
    \node[anchor=north,font=\fontsize{7.0}{8.2}\selectfont\sclining,text=scink,inner sep=0pt] at (\x,373.5) {\lbl};
  }
  \draw[scaccent,line width=1.6pt] (264.1,410.8) -- (270.1,405.2) -- (275.1,402.7);
  \foreach \px/\py in {264.1/410.8, 270.1/405.2, 275.1/402.7} { \fill[scaccent] (\px,\py) circle (2.3pt); }
  \draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] (224.7,454.1) -- (243.7,402.7);
  \foreach \px/\py in {224.7/454.1, 243.7/402.7} {
    \fill[sccomparand] (\px-2.1,\py-2.1) rectangle (\px+2.1,\py+2.1);
    \draw[scink,line width=0.7pt] (\px-2.1,\py-2.1) rectangle (\px+2.1,\py+2.1);
  }
  \node[anchor=west,font=\sffamily\bfseries\fontsize{6.7}{8}\selectfont,text=scaccent,inner sep=0pt] at (279,404) {h4 (568)};
  \node[anchor=west,font=\sffamily\fontsize{6.6}{8}\selectfont,text=scink,inner sep=0pt] at (229,454) {Q3\_K\_M};
  \node[anchor=east,font=\sffamily\fontsize{6.6}{8}\selectfont,text=scink,inner sep=0pt] at (239,400) {Q4\_K\_M};

  \foreach \x/\lbl in {354/4k, 402/8k, 450/12k, 474/14k} {
    \draw[scink,line width=0.55pt] (\x,378) -- (\x,375.5);
    \node[anchor=north,font=\fontsize{7.0}{8.2}\selectfont\sclining,text=scink,inner sep=0pt] at (\x,373.5) {\lbl};
  }
  \draw[scaccent,line width=1.6pt] (445.0,410.8) -- (446.5,405.2) -- (452.0,402.7);
  \foreach \px/\py in {445.0/410.8, 446.5/405.2, 452.0/402.7} { \fill[scaccent] (\px,\py) circle (2.3pt); }
  \draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] (379.6,454.1) -- (380.5,402.7);
  \foreach \px/\py in {379.6/454.1, 380.5/402.7} {
    \fill[sccomparand] (\px-2.1,\py-2.1) rectangle (\px+2.1,\py+2.1);
    \draw[scink,line width=0.7pt] (\px-2.1,\py-2.1) rectangle (\px+2.1,\py+2.1);
  }
  \node[anchor=south,font=\sffamily\bfseries\fontsize{6.7}{8}\selectfont,text=scaccent,inner sep=0pt] at (450,415) {12.2k (2.0$\times$)};
  \node[anchor=west,font=\sffamily\fontsize{6.6}{8}\selectfont,text=scink,inner sep=0pt] at (385,454) {Q3\_K\_M};
  \node[anchor=west,font=\sffamily\fontsize{6.6}{8}\selectfont,text=scink,inner sep=0pt] at (385,402) {Q4 (6.2k)};

  % =========================================================================
  % ROW 2: Qwen3-30B-A3B (A100-80GB, y=258..342)
  % =========================================================================
  \draw[scrule,line width=0.45pt] (0,358) -- (489,358);
  \node[anchor=west,font=\sffamily\bfseries\fontsize{8.0}{9.4}\selectfont,text=scaccent,inner sep=0pt] at (0,350) {Qwen3-30B-A3B \normalfont\fontsize{7.1}{8.4}\selectfont\color{scmuted}(30.5B / 3.3B active · A100-80GB · Y = full WikiText-2 PPL; lower better)};
  \draw[scink,line width=0.7pt] (28,258) -- (28,342);
  \foreach \y/\lbl in {264.0/7.6, 288.0/8.0, 312.0/8.4, 336.0/8.8} {
    \draw[scink,line width=0.55pt] (25.5,\y) -- (28,\y);
    \node[anchor=east,font=\fontsize{7.0}{8.2}\selectfont\sclining,text=scink,inner sep=0pt] at (23,\y) {\lbl};
  }
  \foreach \xa/\xb in {34/158, 194/318, 354/478} {
    \draw[scgraphite,line width=0.45pt,dash pattern=on 2pt off 2pt] (\xa,266.9) -- (\xb,266.9);
    \draw[scink,line width=0.7pt] (\xa,252) -- (\xb,252);
  }
  \node[anchor=south west,font=\sffamily\fontsize{6.4}{7.6}\selectfont,text=scmuted,inner sep=0pt] at (35,268.0) {BF16};
  \foreach \x/\lbl in {34/10, 64/12, 94/14, 124/16, 154/18} {
    \draw[scink,line width=0.55pt] (\x,252) -- (\x,249.5);
    \node[anchor=north,font=\fontsize{7.0}{8.2}\selectfont\sclining,text=scink,inner sep=0pt] at (\x,247.5) {\lbl\,GiB};
  }
  \draw[sccomparand,line width=1.1pt,dash pattern=on 3pt off 2pt] (143.2,258) -- (143.2,340);
  \node[anchor=east,font=\sffamily\fontsize{6.3}{7.5}\selectfont,text=scmuted,inner sep=0pt] at (140,326) {Q4\_K\_M (17.3G)};
  \draw[scaccent,line width=1.6pt] (42.4,331.1) -- (76.2,293.4) -- (93.0,277.9);
  \foreach \px/\py in {42.4/331.1, 76.2/293.4, 93.0/277.9} { \fill[scaccent] (\px,\py) circle (2.3pt); }
  \fill[scpaper] (112.9,289.4) rectangle (117.1,293.6); \draw[sccatslate,line width=0.85pt] (112.9,289.4) rectangle (117.1,293.6);
  \node[anchor=south,font=\sffamily\fontsize{6.5}{7.8}\selectfont,text=sccatslate,inner sep=0pt] at (115,296) {MXFP4};
  \node[anchor=west,font=\sffamily\bfseries\fontsize{6.6}{8}\selectfont,text=scaccent,inner sep=0pt] at (46,331) {h23};
  \node[anchor=east,font=\sffamily\bfseries\fontsize{6.6}{8}\selectfont,text=scaccent,inner sep=0pt] at (72,293) {h3};
  \node[anchor=west,font=\sffamily\bfseries\fontsize{6.6}{8}\selectfont,text=scaccent,inner sep=0pt] at (96,277) {h34};

  \foreach \x/\lbl in {194/180, 242/200, 290/220, 314/230} {
    \draw[scink,line width=0.55pt] (\x,252) -- (\x,249.5);
    \node[anchor=north,font=\fontsize{7.0}{8.2}\selectfont\sclining,text=scink,inner sep=0pt] at (\x,247.5) {\lbl};
  }
  \draw[sccomparand,line width=1.1pt,dash pattern=on 3pt off 2pt] (244.6,258) -- (244.6,340);
  \draw[sccomparand,line width=0.75pt,dash pattern=on 2pt off 2pt] (213.2,258) -- (213.2,340);
  \node[anchor=east,font=\sffamily\fontsize{6.3}{7.5}\selectfont,text=scmuted,inner sep=0pt] at (242,326) {Q4 (201)};
  \node[anchor=west,font=\sffamily\fontsize{6.2}{7.4}\selectfont,text=scmuted,inner sep=0pt] at (215,278) {Q3};
  \draw[scaccent,line width=1.6pt] (288.1,331.1) -- (278.7,293.4) -- (285.0,277.9);
  \foreach \px/\py in {288.1/331.1, 278.7/293.4, 285.0/277.9} { \fill[scaccent] (\px,\py) circle (2.3pt); }
  \node[anchor=west,font=\sffamily\bfseries\fontsize{6.6}{8}\selectfont,text=scaccent,inner sep=0pt] at (289,278) {h34 (218)};
  \node[anchor=west,font=\sffamily\fontsize{6.4}{7.6}\selectfont,text=scaccent,inner sep=0pt] at (291,331) {h23};

  \foreach \x/\lbl in {354/1.8k, 394/2.2k, 434/2.6k, 474/3.0k} {
    \draw[scink,line width=0.55pt] (\x,252) -- (\x,249.5);
    \node[anchor=north,font=\fontsize{7.0}{8.2}\selectfont\sclining,text=scink,inner sep=0pt] at (\x,247.5) {\lbl};
  }
  \draw[sccomparand,line width=1.1pt,dash pattern=on 3pt off 2pt] (420.0,258) -- (420.0,340);
  \draw[sccomparand,line width=0.75pt,dash pattern=on 2pt off 2pt] (373.0,258) -- (373.0,340);
  \node[anchor=east,font=\sffamily\fontsize{6.3}{7.5}\selectfont,text=scmuted,inner sep=0pt] at (417,326) {Q4 (2.46k)};
  \node[anchor=west,font=\sffamily\fontsize{6.2}{7.4}\selectfont,text=scmuted,inner sep=0pt] at (375,278) {Q3};
  \draw[scaccent,line width=1.6pt] (461.0,331.1) -- (444.0,293.4) -- (446.0,277.9);
  \foreach \px/\py in {461.0/331.1, 444.0/293.4, 446.0/277.9} { \fill[scaccent] (\px,\py) circle (2.3pt); }
  \node[anchor=west,font=\sffamily\bfseries\fontsize{6.6}{8}\selectfont,text=scaccent,inner sep=0pt] at (450,278) {2.72k};
  \node[anchor=east,font=\sffamily\fontsize{6.4}{7.6}\selectfont,text=scaccent,inner sep=0pt] at (457,331) {h23 (2.87k)};
""")

    # =========================================================================
    # ROW 3: Qwen3-235B-A22B on 1x H200-141GB (y=130..210)
    # =========================================================================
    lines.append("  % =========================================================================")
    lines.append("  % ROW 3: Qwen3-235B-A22B on 1x H200-141GB (y=130..210)")
    lines.append("  % =========================================================================")
    lines.append("  \\draw[scrule,line width=0.45pt] (0,232) -- (489,232);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{8.0}{9.4}\\selectfont,text=scaccent,inner sep=0pt] at (0,224) {Qwen3-235B-A22B \\normalfont\\fontsize{7.1}{8.4}\\selectfont\\color{scmuted}(235B / 22B active · 1$\\times$ H200-141GB · Y = 4-domain PPL; Col 3 = \\texttt{pp2048})};")
    lines.append("  \\draw[scink,line width=0.7pt] (28,130) -- (28,210);")
    for pv in (3.0, 3.5, 4.0, 4.5):
        yy = r3_y(pv)
        lines.append(f"  \\draw[scink,line width=0.55pt] (25.5,{yy:.1f}) -- (28,{yy:.1f});")
        lines.append(f"  \\node[anchor=east,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at (23,{yy:.1f}) {{{pv:.1f}}};")
    y_bf = r3_y(bf235)
    lines.append(f"  \\foreach \\xa/\\xb in {{34/158, 194/318, 354/478}} {{")
    lines.append(f"    \\draw[scgraphite,line width=0.45pt,dash pattern=on 2pt off 2pt] (\\xa,{y_bf:.1f}) -- (\\xb,{y_bf:.1f});")
    lines.append(f"    \\draw[scink,line width=0.7pt] (\\xa,124) -- (\\xb,124);")
    lines.append(f"  }}")
    lines.append(f"  \\node[anchor=south west,font=\\sffamily\\fontsize{{6.3}}{{7.5}}\\selectfont,text=scmuted,inner sep=0pt] at (35,{y_bf+1.0:.1f}) {{BF16 ({bf235:.2f})}};")

    # Col 1: Size 40..115 GiB + 80 GiB H100 single-GPU cliff
    for gb in (45, 65, 85, 105):
        xx = r3_x_sz(gb)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},124) -- ({xx:.1f},121.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},119.5) {{{gb}\\,G}};")
    x_h100 = r3_x_sz(80.0)
    lines.append(f"  \\draw[scaccent,line width=0.8pt,dash pattern=on 2.5pt off 2pt] ({x_h100:.1f},130) -- ({x_h100:.1f},208);")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scaccent,inner sep=0pt] at ({x_h100+2.5:.1f},203) {{80G H100}};")
    # Plot curves Col 1
    pts_td1 = " -- ".join(f"({r3_x_sz(sz):.1f},{r3_y(ppl):.1f})" for _, sz, ppl, _, _ in td_235)
    pts_ll1 = " -- ".join(f"({r3_x_sz(sz):.1f},{r3_y(ppl):.1f})" for _, sz, ppl, _, _ in ll_235)
    lines.append(f"  \\draw[scaccent,line width=1.6pt] {pts_td1};")
    lines.append(f"  \\draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] {pts_ll1};")
    for lbl, sz, ppl, _, _ in td_235:
        lines.append(f"  \\fill[scaccent] ({r3_x_sz(sz):.1f},{r3_y(ppl):.1f}) circle (2.2pt);")
    for lbl, sz, ppl, _, _ in ll_235:
        px, py = r3_x_sz(sz), r3_y(ppl)
        lines.append(f"  \\fill[sccomparand] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
        lines.append(f"  \\draw[scink,line width=0.65pt] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_x_sz(49.0)-2.5:.1f},{r3_y(4.245)-2:.1f}) {{Td-24}};")
    lines.append(f"  \\node[anchor=north,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_x_sz(95.27):.1f},{r3_y(3.111)-3.5:.1f}) {{Td-h3}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r3_x_sz(49.57)+3.0:.1f},{r3_y(4.459):.1f}) {{IQ1\\_M}};")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r3_x_sz(104.72):.1f},{r3_y(3.131)+3.5:.1f}) {{Q3}};")

    # Col 2: H200 Decode tg64 (85..115 tok/s)
    for tg in (90, 100, 110):
        xx = r3_x_tg(tg)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},124) -- ({xx:.1f},121.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},119.5) {{{tg}}};")
    pts_td2 = " -- ".join(f"({r3_x_tg(tg):.1f},{r3_y(ppl):.1f})" for _, _, ppl, tg, _ in td_235)
    pts_ll2 = " -- ".join(f"({r3_x_tg(tg):.1f},{r3_y(ppl):.1f})" for _, _, ppl, tg, _ in ll_235)
    lines.append(f"  \\draw[scaccent,line width=1.6pt] {pts_td2};")
    lines.append(f"  \\draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] {pts_ll2};")
    for _, _, ppl, tg, _ in td_235:
        lines.append(f"  \\fill[scaccent] ({r3_x_tg(tg):.1f},{r3_y(ppl):.1f}) circle (2.2pt);")
    for _, _, ppl, tg, _ in ll_235:
        px, py = r3_x_tg(tg), r3_y(ppl)
        lines.append(f"  \\fill[sccomparand] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
        lines.append(f"  \\draw[scink,line width=0.65pt] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
    lines.append(f"  \\node[anchor=south,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_x_tg(107.5)-1:.1f},{r3_y(4.245)+3.5:.1f}) {{Td-24 (108)}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_x_tg(106.3)+3:.1f},{r3_y(3.575):.1f}) {{600}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r3_x_tg(92.4)-3:.1f},{r3_y(3.804):.1f}) {{IQ2}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r3_x_tg(103.5)+3:.1f},{r3_y(3.131):.1f}) {{Q3}};")

    # Col 3: H200 Prefill pp2048 (0.5..4.5 k tok/s) — MASSIVE 2.2x-4.5x WIN!
    for ppk in (1, 2, 3, 4):
        xx = r3_x_pp(ppk)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},124) -- ({xx:.1f},121.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{7.0}}{{8.2}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},119.5) {{{ppk}k}};")
    pts_td3 = " -- ".join(f"({r3_x_pp(pp):.1f},{r3_y(ppl):.1f})" for _, _, ppl, _, pp in td_235)
    pts_ll3 = " -- ".join(f"({r3_x_pp(pp):.1f},{r3_y(ppl):.1f})" for _, _, ppl, _, pp in ll_235)
    lines.append(f"  \\draw[scaccent,line width=1.6pt] {pts_td3};")
    lines.append(f"  \\draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] {pts_ll3};")
    for _, _, ppl, _, pp in td_235:
        lines.append(f"  \\fill[scaccent] ({r3_x_pp(pp):.1f},{r3_y(ppl):.1f}) circle (2.2pt);")
    for _, _, ppl, _, pp in ll_235:
        px, py = r3_x_pp(pp), r3_y(ppl)
        lines.append(f"  \\fill[sccomparand] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
        lines.append(f"  \\draw[scink,line width=0.65pt] ({px-2.0:.1f},{py-2.0:.1f}) rectangle ({px+2.0:.1f},{py+2.0:.1f});")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_x_pp(4.208)-3:.1f},{r3_y(3.575)+5:.1f}) {{Td-600 (4.21k)}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\bfseries\\fontsize{{6.2}}{{7.4}}\\selectfont,text=scaccent,inner sep=0pt] at ({r3_x_pp(3.638)-3:.1f},{r3_y(3.111)+2:.1f}) {{2.2$\\times$}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r3_x_pp(0.882)+3:.1f},{r3_y(4.459):.1f}) {{IQ1 (0.88k)}};")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\fontsize{{6.1}}{{7.2}}\\selectfont,text=scink,inner sep=0pt] at ({r3_x_pp(1.636)+3:.1f},{r3_y(3.131)+2:.1f}) {{Q3 (1.64k)}};")

    # =========================================================================
    # ROW 4: Multi-GPU Batched Serving (S1) & Cascade Attention P=16k (S2) (y=24..98)
    # =========================================================================
    lines.append("  % =========================================================================")
    lines.append("  % ROW 4: Batched Serving (S1) & Cascade Attention P=16k (S2) (y=24..98)")
    lines.append("  % =========================================================================")
    lines.append("  \\draw[scrule,line width=0.45pt] (0,108) -- (489,108);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{8.0}{9.4}\\selectfont,text=scaccent,inner sep=0pt] at (0,100) {Batched Serving \\& Cascade Attention \\normalfont\\fontsize{7.1}{8.4}\\selectfont\\color{scmuted}(aggregate decode tok/s $\\uparrow$; S1 4-GPU scaling + S2 $P{=}16{,}384$ vs.\\ vLLM APC on H200)};")

    # Col 1: S1 30B moe-h3 B=1,8,16,32 across H100, L40S, A100, L4 (y=24..84, 0..5.6k)
    def c1_x(idx: int) -> float:
        return 34.0 + idx * 40.0
    def c1_y(tps: float) -> float:
        return 24.0 + (tps / 5600.0) * 60.0
    lines.append("  \\draw[scink,line width=0.7pt] (28,24) -- (28,84);")
    lines.append("  \\draw[scink,line width=0.7pt] (34,20) -- (158,20);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{6.6}{7.8}\\selectfont,text=scink,inner sep=0pt] at (34,90) {(a) 30B \\texttt{moe-h3} Batched (\\texttt{diverse})};")
    for tv in (0, 2000, 4000):
        yy = c1_y(tv)
        lines.append(f"  \\draw[scink,line width=0.55pt] (25.5,{yy:.1f}) -- (28,{yy:.1f});")
        lines.append(f"  \\node[anchor=east,font=\\fontsize{{6.8}}{{8.0}}\\selectfont\\sclining,text=scink,inner sep=0pt] at (23,{yy:.1f}) {{{tv//1000}k}};")
    for idx, bl in enumerate(("B1", "B8", "B16", "B32")):
        xx = c1_x(idx)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},20) -- ({xx:.1f},17.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{6.8}}{{8.0}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},15.8) {{{bl}}};")
    c1_legend = [
        (s1_h100, "scaccent,line width=1.6pt",  f"H100: {s1_h100[-1]/1000:.2f}k", 81.5),
        (s1_l40s, "scsecondary,line width=1.2pt", f"L40S: {s1_l40s[-1]/1000:.2f}k", 73.5),
        (s1_a100, "sccatslate,line width=1.0pt", f"A100: {s1_a100[-1]/1000:.2f}k", 65.5),
        (s1_l4,   "scmuted,line width=0.9pt,dash pattern=on 2pt off 1.5pt", f"L4: {s1_l4[-1]/1000:.2f}k", 57.5),
    ]
    for vals, style, lbl, ly in c1_legend:
        pts = " -- ".join(f"({c1_x(i):.1f},{c1_y(v):.1f})" for i, v in enumerate(vals))
        lines.append(f"  \\draw[{style}] {pts};")
        col = style.split(",")[0]
        for i, v in enumerate(vals):
            lines.append(f"  \\fill[{col}] ({c1_x(i):.1f},{c1_y(v):.1f}) circle (1.7pt);")
        lines.append(f"  \\draw[{style}] (36,{ly:.1f}) -- (44,{ly:.1f});")
        lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{5.7}}{{6.8}}\\selectfont,text={col},inner sep=0pt] at (46.5,{ly:.1f}) {{{lbl}}};")

    # Col 2: S2 Cascade Attention 30B P=16,384 (B=8,16,32,64): Twindragon H100 vs vLLM APC H200
    def c2_x(idx: int) -> float:
        return 194.0 + idx * 40.0
    def c2_y(tps: float) -> float:
        return 24.0 + (tps / 5200.0) * 60.0
    lines.append("  \\draw[scink,line width=0.7pt] (188,24) -- (188,84);")
    lines.append("  \\draw[scink,line width=0.7pt] (194,20) -- (318,20);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{6.6}{7.8}\\selectfont,text=scink,inner sep=0pt] at (194,90) {(b) Cascade 30B $P{=}16\\text{k}$ (H100 vs.\\ H200)};")
    for tv in (0, 2000, 4000):
        yy = c2_y(tv)
        lines.append(f"  \\draw[scink,line width=0.55pt] (185.5,{yy:.1f}) -- (188,{yy:.1f});")
        lines.append(f"  \\node[anchor=east,font=\\fontsize{{6.8}}{{8.0}}\\selectfont\\sclining,text=scink,inner sep=0pt] at (183,{yy:.1f}) {{{tv//1000}k}};")
    for idx, bl in enumerate(("B8", "B16", "B32", "B64")):
        xx = c2_x(idx)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},20) -- ({xx:.1f},17.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{6.8}}{{8.0}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},15.8) {{{bl}}};")
    td30_div = [f_h100_30[k]["diverse"]["decode_agg_tps"] for k in ("b8", "b16", "b32", "b64")]
    v30_fp8  = [v_h200_30_fp8[k]["decode_agg_tps"] for k in ("b8", "b16", "b32", "b64")]
    lines.append("  \\draw[scaccent,line width=1.6pt] " + " -- ".join(f"({c2_x(i):.1f},{c2_y(v):.1f})" for i, v in enumerate(td30_div)) + ";")
    for i, v in enumerate(td30_div):
        lines.append(f"  \\fill[scaccent] ({c2_x(i):.1f},{c2_y(v):.1f}) circle (2.0pt);")
    lines.append("  \\draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] " + " -- ".join(f"({c2_x(i):.1f},{c2_y(v):.1f})" for i, v in enumerate(v30_fp8)) + ";")
    for i, v in enumerate(v30_fp8):
        px, py = c2_x(i), c2_y(v)
        lines.append(f"  \\fill[sccomparand] ({px-1.8:.1f},{py-1.8:.1f}) rectangle ({px+1.8:.1f},{py+1.8:.1f});")
        lines.append(f"  \\draw[scink,line width=0.6pt] ({px-1.8:.1f},{py-1.8:.1f}) rectangle ({px+1.8:.1f},{py+1.8:.1f});")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.0}}{{7.2}}\\selectfont,text=scaccent,inner sep=0pt] at (196,80.5) {{Td H100: {td30_div[-1]/1000:.2f}k (+52\\%)}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{5.9}}{{7.0}}\\selectfont,text=scink,inner sep=0pt] at (316,32.0) {{vLLM H200: {v30_fp8[-1]/1000:.2f}k}};")

    # Col 3: S2 Cascade Attention 235B P=16,384 (B=8,16,32,64): Twindragon 1x H100 vs vLLM AWQ-W4A16 1x H200
    def c3_x(idx: int) -> float:
        return 354.0 + idx * 40.0
    def c3_y(tps: float) -> float:
        return 24.0 + (tps / 1100.0) * 60.0
    lines.append("  \\draw[scink,line width=0.7pt] (348,24) -- (348,84);")
    lines.append("  \\draw[scink,line width=0.7pt] (354,20) -- (478,20);")
    lines.append("  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{6.6}{7.8}\\selectfont,text=scink,inner sep=0pt] at (354,90) {(c) Cascade 235B $P{=}16\\text{k}$ (1$\\times$H100 vs.\\ H200)};")
    for tv in (0, 500, 1000):
        yy = c3_y(tv)
        lines.append(f"  \\draw[scink,line width=0.55pt] (345.5,{yy:.1f}) -- (348,{yy:.1f});")
        lines.append(f"  \\node[anchor=east,font=\\fontsize{{6.8}}{{8.0}}\\selectfont\\sclining,text=scink,inner sep=0pt] at (343,{yy:.1f}) {{{tv}}};")
    for idx, bl in enumerate(("B8", "B16", "B32", "B64")):
        xx = c3_x(idx)
        lines.append(f"  \\draw[scink,line width=0.55pt] ({xx:.1f},20) -- ({xx:.1f},17.5);")
        lines.append(f"  \\node[anchor=north,font=\\fontsize{{6.8}}{{8.0}}\\selectfont\\sclining,text=scink,inner sep=0pt] at ({xx:.1f},15.8) {{{bl}}};")
    td235_f600 = [f_h100_235_f600[k]["diverse"]["decode_agg_tps"] for k in ("b8", "b16", "b32", "b64")]
    v235_awq   = [v_h200_235_awq[k]["decode_agg_tps"] for k in ("b8", "b16", "b32", "b64")]
    lines.append("  \\draw[scaccent,line width=1.6pt] " + " -- ".join(f"({c3_x(i):.1f},{c3_y(v):.1f})" for i, v in enumerate(td235_f600)) + ";")
    for i, v in enumerate(td235_f600):
        lines.append(f"  \\fill[scaccent] ({c3_x(i):.1f},{c3_y(v):.1f}) circle (2.0pt);")
    lines.append("  \\draw[sccatslate,line width=1.0pt,dash pattern=on 2.5pt off 2pt] " + " -- ".join(f"({c3_x(i):.1f},{c3_y(v):.1f})" for i, v in enumerate(v235_awq)) + ";")
    for i, v in enumerate(v235_awq):
        px, py = c3_x(i), c3_y(v)
        lines.append(f"  \\fill[sccomparand] ({px-1.8:.1f},{py-1.8:.1f}) rectangle ({px+1.8:.1f},{py+1.8:.1f});")
        lines.append(f"  \\draw[scink,line width=0.6pt] ({px-1.8:.1f},{py-1.8:.1f}) rectangle ({px+1.8:.1f},{py+1.8:.1f});")
    lines.append(f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{6.0}}{{7.2}}\\selectfont,text=scaccent,inner sep=0pt] at (356,80.5) {{Td-600 1$\\times$H100: {td235_f600[-1]:.0f}}};")
    lines.append(f"  \\node[anchor=east,font=\\sffamily\\fontsize{{5.9}}{{7.0}}\\selectfont,text=scink,inner sep=0pt] at (476,32.0) {{vLLM H200: {v235_awq[-1]:.0f} (OOM H100)}};")

    lines.append("")
    lines.append("  \\node[anchor=west,font=\\sffamily\\fontsize{6.8}{8.2}\\selectfont,text=scmuted,inner sep=0pt] at (0,5) {Rows 1--3: lower-right is Pareto-optimal. Row 4: higher is better; Twindragon 1$\\times$H100 beats vLLM APC on 1$\\times$H200 ($+$52\\% on 30B, fits 235B where vLLM OOMs).};")
    lines.append("  \\path (0,0) rectangle (489,548);")
    lines.append("\\end{tikzpicture}")

    OUT.write_text("\n".join(lines) + "\n")
    print(f"Wrote {OUT} ({len(lines)} lines)")


if __name__ == "__main__":
    main()

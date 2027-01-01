#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Generate publication-grade yoked small multiples: Speed vs. Quality vs. Size.

Reads canonical verified JSONs directly from docs/ and hardware-sweep/ and renders
a 5-row x 2-column yoked small-multiples figure (Qwen3-30B-A3B | Qwen3-235B-A22B)
sharing an identical checkpoint-size (GiB) horizontal axis down each column, with
aligned effective bits-per-weight (bpw) top rulers and hardware memory-cliff markers.

Rows (all oriented so UP = BETTER):
  1. Fidelity (KL vs. BF16, inverted log axis)
  2. Downstream Code (MBPP+ pass@1, %)
  3. Server CPU Decode (AMD EPYC Zen 5 96 vCPU, tok/s)
  4. Apple Silicon Decode (Mac Studio M4 Max 128 GiB Metal, tok/s)
  5. Data Center GPU Decode (H100 80 GB / H200 141 GB, tok/s)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
HW = REPO / "hardware-sweep" / "results"
OUT_DIR = REPO / "paper" / "figures"

# Tufte / Scholium palette matching paper/scripts/td_style.py
PLUM = "#5B2A6E"
BLUE = "#89B0D4"
INK = "#1B1D23"
MUTED = "#5A5F6A"
RULE = "#D6D9DF"
CLIFF = "#B45309"
OOM_RED = "#C81E1E"


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def best_cpu_tg(runs: list) -> Optional[float]:
    ok = [r for r in runs if isinstance(r, dict) and r.get("ok")]
    if not ok:
        return None
    return max(float(r.get("tg_tps") or r.get("tg64_tps") or r.get("tg32_tps") or 0.0) for r in ok)


def build_datasets() -> Tuple[List[dict], List[dict], dict, dict]:
    hero = {m["name"]: m for m in load_json(DOCS / "hero_pareto_data.json")["models"]}
    rt30 = {r["id"]: r for r in load_json(DOCS / "qwen3_30b_rt_v2.json")["results"]}
    rt235 = {r["id"]: r for r in load_json(DOCS / "qwen3_235b_rt_v2.json")["results"]}
    m4 = load_json(HW / "apple" / "mac-m4max.metal.json")["models"]
    r8a = load_json(HW / "cpu" / "r8a.24xlarge.json")["models"]
    r8a_poly = load_json(HW / "cpu_polytope" / "r8a.24xlarge.json")["models"]
    s1 = load_json(DOCS / "scenarios_s1_gpu.json")
    mxfp4_h100 = load_json(DOCS / "h100_mxfp4_bench.json")
    h200_235 = load_json(DOCS / "h200_235b_bench.json")
    vllm = load_json(DOCS / "vllm_gpu_sweep.json")

    def best_poly(model_key: str, prof: str) -> Optional[float]:
        threads = r8a_poly[model_key][prof]["threads"]
        return max(float(v["decode_tps"]) for v in threads.values() if isinstance(v, dict) and "decode_tps" in v)

    # Index S1 GPU speeds
    s1_h100_30 = {r["label"]: float(r["pp128"]["tg64_tps"]) for r in s1["H100"]["rows"] if r["model"] == "Qwen3-30B-A3B"}
    s1_h200_235 = {r["label"]: float(r["pp128"]["tg64_tps"]) for r in s1["H200"]["rows"] if r["model"] == "Qwen3-235B-A22B"}
    lcpp_h100_30 = {r["checkpoint"]: float(r["fa1"]["tg64_tps"]) for r in mxfp4_h100["llamacpp"]["rows"] if r["model"] == "Qwen3-30B-A3B"}
    lcpp_h200_235 = {r["label"]: float(r["tg64"]) for r in h200_235["llamacpp"]["rows"]}
    vllm_h100_30 = {r["precision"]: (float(r["size_gib"]), float(r["pp128"]["tg64_tps"])) for r in vllm["H100"]["rows"] if r["model"] == "Qwen3-30B-A3B"}
    vllm_h200_235 = {r["precision"]: (float(r["size_gib"]), float(r["pp128"]["tg64_tps"])) for r in vllm["H200"]["rows"] if r["model"] == "Qwen3-235B-A22B"}

    # --- Qwen3-30B-A3B ---
    h30_td = {r["id"]: r for r in hero["Qwen3-30B-A3B"]["twindragon"]}
    h30_cp = {r["id"]: r for r in hero["Qwen3-30B-A3B"]["competitors"]}
    m4_30 = m4["qwen3-30b-a3b"]
    cpu_30 = r8a["qwen3-30b-a3b"]

    pts30 = [
        # Twindragon
        dict(id="Td-24", fam="td", sh="^", gib=float(m4_30["feldspar_metal"]["moe-f24"]["data"]["size_gib"]),
             kl=h30_td["Td-24"]["kl"], mbpp=rt30["Td-24"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=best_poly("qwen3-30b-a3b", "Td-24"), mac=float(m4_30["feldspar_metal"]["moe-f24"]["data"]["pp128"]["tg64_tps"]), gpu=None),
        dict(id="Td-600", fam="td", sh="D", gib=float(m4_30["feldspar_metal"]["moe-f600"]["data"]["size_gib"]),
             kl=h30_td["Td-600"]["kl"], mbpp=rt30["Td-600"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=best_poly("qwen3-30b-a3b", "Td-600"), mac=float(m4_30["feldspar_metal"]["moe-f600"]["data"]["pp128"]["tg64_tps"]), gpu=283.8),
        dict(id="Td-h2", fam="td", sh="o", gib=float(m4_30["feldspar_metal"]["moe-h2"]["data"]["size_gib"]),
             kl=h30_td["Td-h2"]["kl"], mbpp=rt30["Td-h2"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=None, mac=float(m4_30["feldspar_metal"]["moe-h2"]["data"]["pp128"]["tg64_tps"]), gpu=312.0),
        dict(id="Td-h23", fam="td", sh="o", gib=float(m4_30["feldspar_metal"]["moe-h23"]["data"]["size_gib"]),
             kl=h30_td["Td-h23"]["kl"], mbpp=rt30["Td-h23"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=None, mac=float(m4_30["feldspar_metal"]["moe-h23"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h100_30["moe-h23"]),
        dict(id="Td-h3", fam="td", sh="o", gib=float(m4_30["feldspar_metal"]["moe-h3"]["data"]["size_gib"]),
             kl=h30_td["Td-h3"]["kl"], mbpp=rt30["Td-h3"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=best_cpu_tg(cpu_30["feldspar"]["moe-h3"]), mac=float(m4_30["feldspar_metal"]["moe-h3"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h100_30["moe-h3"]),
        dict(id="Td-h34", fam="td", sh="o", gib=float(m4_30["feldspar_metal"]["moe-h34"]["data"]["size_gib"]),
             kl=h30_td["Td-h34"]["kl"], mbpp=None,
             cpu=best_cpu_tg(cpu_30["feldspar"]["moe-h34"]), mac=float(m4_30["feldspar_metal"]["moe-h34"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h100_30["moe-h34"]),
        dict(id="Td-h4", fam="td", sh="o", gib=float(m4_30["feldspar_metal"]["moe-h4"]["data"]["size_gib"]),
             kl=None, mbpp=None,
             cpu=best_cpu_tg(cpu_30["feldspar"]["moe-h4"]), mac=float(m4_30["feldspar_metal"]["moe-h4"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h100_30["moe-h4"]),
        # Competitors
        dict(id="IQ2_XXS", fam="comp", sh="^", gib=7.59, kl=h30_cp["IQ2_XXS"]["kl"], mbpp=rt30["IQ2_XXS"]["summary"]["mbpp_plus"]["pass_at_1"], cpu=None, mac=None, gpu=None),
        dict(id="UD-IQ1_S", fam="comp", sh="s", gib=8.42, kl=h30_cp["UD-IQ1_S"]["kl"], mbpp=None, cpu=None, mac=None, gpu=None),
        dict(id="Q2_K", fam="comp", sh="o", gib=10.49, kl=h30_cp["Q2_K"]["kl"], mbpp=None, cpu=None, mac=None, gpu=None),
        dict(id="UD-Q2_K_XL", fam="comp", sh="s", gib=11.00, kl=h30_cp["UD-Q2_K_XL"]["kl"], mbpp=rt30["UD-Q2_K_XL"]["summary"]["mbpp_plus"]["pass_at_1"], cpu=None, mac=None, gpu=None),
        dict(id="UD-IQ3_XXS", fam="comp", sh="s", gib=12.00, kl=h30_cp["UD-IQ3_XXS"]["kl"], mbpp=None, cpu=None, mac=None, gpu=None),
        dict(id="Q3_K_M", fam="comp", sh="o", gib=13.70, kl=h30_cp["Q3_K_M"]["kl"], mbpp=None,
             cpu=best_cpu_tg(cpu_30["llamacpp"]["Q3_K_M"]), mac=float(m4_30["llama_metal"]["Q3_K_M"]["metrics"]["tg64"]), gpu=lcpp_h100_30["Qwen3-30B-A3B-Q3_K_M.gguf"]),
        dict(id="IQ4_XS", fam="comp", sh="o", gib=15.25, kl=None, mbpp=None,
             cpu=best_cpu_tg(cpu_30["llamacpp"]["IQ4_XS"]), mac=float(m4_30["llama_metal"]["IQ4_XS"]["metrics"]["tg64"]), gpu=lcpp_h100_30["Qwen3-30B-A3B-IQ4_XS.gguf"]),
        dict(id="vLLM W4A16", fam="comp", sh="s", gib=vllm_h100_30["W4A16-Marlin"][0], kl=None, mbpp=None, cpu=None, mac=None, gpu=vllm_h100_30["W4A16-Marlin"][1]),
        dict(id="MXFP4", fam="comp", sh="x", gib=15.91, kl=h30_cp["MXFP4_MOE"]["kl"], mbpp=rt30["MXFP4_MOE"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=None, mac=None, gpu=lcpp_h100_30["Qwen3-30B-A3B-MXFP4_MOE.gguf"]),
        dict(id="mlx 4b", fam="comp", sh="D", gib=16.00, kl=None, mbpp=None, cpu=None, mac=float(m4_30["mlx_lm"]["runs"]["pp128"]["tg64_tps"]), gpu=None),
        dict(id="vLLM MXFP4", fam="comp", sh="s", gib=vllm_h100_30["MXFP4"][0], kl=None, mbpp=None, cpu=None, mac=None, gpu=vllm_h100_30["MXFP4"][1]),
        dict(id="Q4_K_M", fam="comp", sh="o", gib=17.28, kl=h30_cp["Q4_K_M"]["kl"], mbpp=rt30["Q4_K_M"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=best_cpu_tg(cpu_30["llamacpp"]["Q4_K_M"]), mac=float(m4_30["llama_metal"]["Q4_K_M"]["metrics"]["tg64"]), gpu=lcpp_h100_30["Qwen3-30B-A3B-Q4_K_M.gguf"]),
    ]

    # --- Qwen3-235B-A22B ---
    h235_td = {r["id"]: r for r in hero["Qwen3-235B-A22B"]["twindragon"]}
    h235_cp = {r["id"]: r for r in hero["Qwen3-235B-A22B"]["competitors"]}
    m4_235 = m4["qwen3-235b-a22b"]
    cpu_235 = r8a["qwen3-235b-a22b"]

    pts235 = [
        # Twindragon
        dict(id="Td-24", fam="td", sh="^", gib=float(m4_235["feldspar_metal"]["moe-f24"]["data"]["size_gib"]),
             kl=h235_td["Td-24"]["kl"], mbpp=rt235["Td-24"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=best_poly("qwen3-235b-a22b", "Td-24"), mac=float(m4_235["feldspar_metal"]["moe-f24"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h200_235["moe-f24"]),
        dict(id="Td-600", fam="td", sh="D", gib=float(m4_235["feldspar_metal"]["moe-f600"]["data"]["size_gib"]),
             kl=h235_td["Td-600"]["kl"], mbpp=rt235["Td-600"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=best_poly("qwen3-235b-a22b", "Td-600"), mac=float(m4_235["feldspar_metal"]["moe-f600"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h200_235["moe-f600"]),
        dict(id="Td-h2", fam="td", sh="o", gib=float(m4_235["feldspar_metal"]["moe-h2"]["data"]["size_gib"]),
             kl=h235_td["Td-h2"]["kl"], mbpp=rt235["Td-h2"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=None, mac=float(m4_235["feldspar_metal"]["moe-h2"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h200_235["moe-h2"]),
        dict(id="Td-h23", fam="td", sh="o", gib=77.64,
             kl=h235_td["Td-h23"]["kl"], mbpp=rt235["Td-h23"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=None, mac=None, gpu=s1_h200_235["moe-h23"]),
        dict(id="Td-h3", fam="td", sh="o", gib=float(m4_235["feldspar_metal"]["moe-h3"]["data"]["size_gib"]),
             kl=h235_td["Td-h3"]["kl"], mbpp=rt235["Td-h3"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=best_cpu_tg(cpu_235["feldspar"]["moe-h3"]), mac=float(m4_235["feldspar_metal"]["moe-h3"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h200_235["moe-h3"]),
        dict(id="Td-h34", fam="td", sh="o", gib=float(m4_235["feldspar_metal"]["moe-h34"]["data"]["size_gib"]),
             kl=None, mbpp=None,
             cpu=best_cpu_tg(cpu_235["feldspar"]["moe-h34"]), mac=float(m4_235["feldspar_metal"]["moe-h34"]["data"]["pp128"]["tg64_tps"]), gpu=None),
        # Competitors
        dict(id="IQ1_M", fam="comp", sh="^", gib=49.57, kl=h235_cp["IQ1_M"]["kl"], mbpp=rt235["IQ1_M"]["summary"]["mbpp_plus"]["pass_at_1"], cpu=None, mac=None, gpu=lcpp_h200_235["IQ1_M"]),
        dict(id="IQ2_XS", fam="comp", sh="^", gib=61.11, kl=h235_cp["IQ2_XS"]["kl"], mbpp=rt235["IQ2_XS"]["summary"]["mbpp_plus"]["pass_at_1"], cpu=None, mac=None, gpu=lcpp_h200_235["IQ2_XS"]),
        dict(id="IQ2_M", fam="comp", sh="^", gib=73.16, kl=h235_cp["IQ2_M"]["kl"], mbpp=None, cpu=None, mac=None, gpu=None),
        dict(id="Q2_K", fam="comp", sh="o", gib=79.81, kl=h235_cp["Q2_K"]["kl"], mbpp=None, cpu=None, mac=None, gpu=lcpp_h200_235["Q2_K"]),
        dict(id="UD-Q2_K_XL", fam="comp", sh="s", gib=82.67, kl=h235_cp["UD-Q2_K_XL"]["kl"], mbpp=rt235["UD-Q2_K_XL"]["summary"]["mbpp_plus"]["pass_at_1"], cpu=None, mac=None, gpu=None),
        dict(id="mlx 3b", fam="comp", sh="D", gib=95.79, kl=None, mbpp=None, cpu=None, mac=float(m4_235["mlx_lm"]["runs"]["pp128"]["tg64_tps"]), gpu=None),
        dict(id="UD-Q3_K_XL", fam="comp", sh="s", gib=97.00, kl=h235_cp["UD-Q3_K_XL"]["kl"], mbpp=None, cpu=None, mac=None, gpu=None),
        dict(id="Q3_K_M", fam="comp", sh="o", gib=104.73, kl=h235_cp["Q3_K_M"]["kl"], mbpp=None,
             cpu=best_cpu_tg(cpu_235["llamacpp"]["Q3_K_M"]), mac=float(m4_235["llama_metal"]["Q3_K_M"]["metrics"]["tg64"]), gpu=lcpp_h200_235["Q3_K_M"]),
        dict(id="vLLM W4A16", fam="comp", sh="s", gib=vllm_h200_235["W4A16-Marlin"][0], kl=None, mbpp=None, cpu=None, mac=None, gpu=vllm_h200_235["W4A16-Marlin"][1]),
        dict(id="vLLM MXFP4", fam="comp", sh="x", gib=vllm_h200_235["MXFP4"][0], kl=None, mbpp=None, cpu=None, mac=None, gpu=vllm_h200_235["MXFP4"][1]),
        dict(id="Q4_K_M", fam="comp", sh="o", gib=132.39, kl=h235_cp["Q4_K_M"]["kl"], mbpp=rt235["Q4_K_M"]["summary"]["mbpp_plus"]["pass_at_1"],
             cpu=best_cpu_tg(cpu_235["llamacpp"]["Q4_K_M"]), mac="OOM", gpu=None),
    ]

    bf16_30 = {"mbpp": float(rt30["BF16"]["summary"]["mbpp_plus"]["pass_at_1"])}
    bf16_235 = {"mbpp": float(rt235["BF16"]["summary"]["mbpp_plus"]["pass_at_1"])}
    return pts30, pts235, bf16_30, bf16_235


def style_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(MUTED)
    ax.spines["left"].set_linewidth(0.8)
    ax.spines["bottom"].set_color(MUTED)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=INK, labelsize=8.5, length=3.5, width=0.8)
    ax.grid(axis="y", color=RULE, linewidth=0.55, alpha=0.8)
    ax.set_axisbelow(True)


def annotate_pt(ax, x, y, text, dx, dy, color, bold=False, ha="left", va="center"):
    ax.annotate(
        text,
        xy=(x, y),
        xytext=(dx, dy),
        textcoords="offset points",
        fontsize=7.6,
        fontweight="bold" if bold else "normal",
        color=color,
        ha=ha,
        va=va,
    )


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pts30, pts235, bf16_30, bf16_235 = build_datasets()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "axes.edgecolor": MUTED,
        "text.color": INK,
    })

    fig, axes = plt.subplots(
        5, 2, figsize=(11.8, 12.0), dpi=300,
        gridspec_kw={"hspace": 0.36, "wspace": 0.19}
    )

    cols = [
        dict(
            c=0, title="Qwen3-30B-A3B (30.5B / 3.3B active MoE)",
            pts=pts30, bf16=bf16_30, xlim=(5.6, 18.2), xticks=[6, 8, 10, 12, 14, 16, 18],
            bpw_scale=0.28134,
            cliffs=[(16.0, "16 GiB", [0, 1, 2, 3, 4], "--", "right")],
            gpu_title="GPU Decode: H100 80 GB (tok/s)",
            ylims={"kl": (0.42, 0.015), "mbpp": (65.0, 77.5), "cpu": (65, 174), "mac": (98, 146), "gpu": (195, 372)},
        ),
        dict(
            c=1, title="Qwen3-235B-A22B (235B / 22B active MoE)",
            pts=pts235, bf16=bf16_235, xlim=(44.0, 139.0), xticks=[50, 65, 80, 95, 110, 125],
            bpw_scale=0.03654,
            cliffs=[(80.0, "80 GiB H100", [0, 1, 2, 3, 4], "-", "left"), (112.0, "112 GiB Metal", [3], "--", "left"), (128.0, "128 GiB RAM", [0, 1, 2, 4], "--", "right")],
            gpu_title="GPU Decode: H200 141 GB (≤80 GiB fits 1× H100)",
            ylims={"kl": (0.72, 0.022), "mbpp": (42.0, 85.0), "cpu": (18, 33.8), "mac": (19.5, 36.0), "gpu": (80, 112)},
        ),
    ]

    row_defs = [
        ("kl",   "Fidelity: KL vs. BF16 (nats, up = better)"),
        ("mbpp", "Code: MBPP+ pass@1 (%)"),
        ("cpu",  "Server CPU: AMD Zen 5 96 vCPU (tok/s)"),
        ("mac",  "Apple Silicon: M4 Max 128 GiB Metal (tok/s)"),
        ("gpu",  None),
    ]

    # Hand-tuned clean label offsets (dx, dy, ha) keyed by (col, row_key, id)
    LABELS: Dict[Tuple[int, str, str], Tuple[float, float, str]] = {
        # Col 0 (30B)
        (0, "kl", "Td-24"): (-2, 8, "left"),
        (0, "kl", "Td-600"): (-5, 7, "right"),
        (0, "kl", "Td-h23"): (-5, 7, "right"),
        (0, "kl", "Td-h3"): (-5, 7, "right"),
        (0, "kl", "IQ2_XXS"): (6, -8, "left"),
        (0, "kl", "UD-Q2_K_XL"): (5, -8, "left"),
        (0, "kl", "Q3_K_M"): (5, -8, "left"),
        (0, "kl", "MXFP4"): (-6, -8, "right"),
        (0, "kl", "Q4_K_M"): (-3, -10, "center"),

        (0, "mbpp", "Td-24"): (0, 8, "left"),
        (0, "mbpp", "Td-600"): (-5, 6, "right"),
        (0, "mbpp", "Td-h23"): (-4, -10, "right"),
        (0, "mbpp", "Td-h3"): (0, -10, "center"),
        (0, "mbpp", "IQ2_XXS"): (6, -5, "left"),
        (0, "mbpp", "UD-Q2_K_XL"): (0, 7, "center"),
        (0, "mbpp", "MXFP4"): (-6, -9, "right"),
        (0, "mbpp", "Q4_K_M"): (0, -10, "center"),

        (0, "cpu", "Td-24"): (5, 5, "left"),
        (0, "cpu", "Td-600"): (6, -7, "left"),
        (0, "cpu", "Td-h3"): (-5, 5, "right"),
        (0, "cpu", "Td-h4"): (5, 6, "left"),
        (0, "cpu", "Q3_K_M"): (-6, -7, "right"),
        (0, "cpu", "IQ4_XS"): (6, 5, "left"),
        (0, "cpu", "Q4_K_M"): (-6, -7, "right"),

        (0, "mac", "Td-24"): (5, -8, "left"),
        (0, "mac", "Td-h2"): (5, 5, "left"),
        (0, "mac", "Td-h23"): (5, 5, "left"),
        (0, "mac", "Td-h3"): (-5, -8, "right"),
        (0, "mac", "Td-h4"): (5, 7, "left"),
        (0, "mac", "Q3_K_M"): (6, -4, "left"),
        (0, "mac", "mlx 4b"): (-5, 7, "right"),
        (0, "mac", "Q4_K_M"): (-3, -10, "center"),

        (0, "gpu", "Td-600"): (6, -7, "left"),
        (0, "gpu", "Td-h2"): (-5, 6, "right"),
        (0, "gpu", "Td-h23"): (-5, 7, "right"),
        (0, "gpu", "Td-h3"): (-5, -10, "right"),
        (0, "gpu", "Td-h4"): (5, 7, "left"),
        (0, "gpu", "Q3_K_M"): (4, 8, "left"),
        (0, "gpu", "vLLM W4A16"): (-6, 4, "right"),
        (0, "gpu", "vLLM MXFP4"): (6, -4, "left"),
        (0, "gpu", "Q4_K_M"): (-5, 5, "right"),

        # Col 1 (235B)
        (1, "kl", "Td-24"): (-2, 8, "left"),
        (1, "kl", "Td-600"): (-5, 7, "right"),
        (1, "kl", "Td-h2"): (6, -8, "left"),
        (1, "kl", "Td-h23"): (-5, 7, "right"),
        (1, "kl", "Td-h3"): (-5, 7, "right"),
        (1, "kl", "IQ1_M"): (6, -7, "left"),
        (1, "kl", "IQ2_XS"): (6, -8, "left"),
        (1, "kl", "UD-Q2_K_XL"): (6, -7, "left"),
        (1, "kl", "Q3_K_M"): (6, -7, "left"),
        (1, "kl", "Q4_K_M"): (-3, -10, "center"),

        (1, "mbpp", "Td-24"): (0, -10, "center"),
        (1, "mbpp", "Td-600"): (-6, 7, "right"),
        (1, "mbpp", "Td-h2"): (3, -10, "left"),
        (1, "mbpp", "Td-h3"): (-4, -10, "right"),
        (1, "mbpp", "IQ1_M"): (6, 2, "left"),
        (1, "mbpp", "IQ2_XS"): (6, -3, "left"),
        (1, "mbpp", "UD-Q2_K_XL"): (5, 7, "left"),
        (1, "mbpp", "Q4_K_M"): (-2, -10, "center"),

        (1, "cpu", "Td-24"): (5, 5, "left"),
        (1, "cpu", "Td-600"): (6, -8, "left"),
        (1, "cpu", "Td-h3"): (-5, 5, "right"),
        (1, "cpu", "Td-h34"): (5, 5, "left"),
        (1, "cpu", "Q3_K_M"): (5, -6, "left"),
        (1, "cpu", "Q4_K_M"): (-2, 8, "center"),

        (1, "mac", "Td-24"): (5, 5, "left"),
        (1, "mac", "Td-600"): (6, -8, "left"),
        (1, "mac", "Td-h2"): (-5, 5, "right"),
        (1, "mac", "Td-h3"): (-5, -8, "right"),
        (1, "mac", "mlx 3b"): (5, 4, "left"),
        (1, "mac", "Q3_K_M"): (5, -5, "left"),

        (1, "gpu", "Td-24"): (-2, 7, "left"),
        (1, "gpu", "Td-600"): (5, 6, "left"),
        (1, "gpu", "Td-h2"): (-6, -8, "right"),
        (1, "gpu", "Td-h23"): (-6, -8, "right"),
        (1, "gpu", "Td-h3"): (-5, -9, "right"),
        (1, "gpu", "IQ1_M"): (6, -7, "left"),
        (1, "gpu", "IQ2_XS"): (6, -6, "left"),
        (1, "gpu", "Q2_K"): (5, 5, "left"),
        (1, "gpu", "Q3_K_M"): (5, 5, "left"),
        (1, "gpu", "vLLM W4A16"): (5, 5, "left"),
        (1, "gpu", "vLLM MXFP4"): (-5, 5, "right"),
    }

    for col in cols:
        c = col["c"]
        for r, (rkey, rtitle) in enumerate(row_defs):
            ax = axes[r, c]
            style_ax(ax)
            ax.set_xlim(*col["xlim"])
            ax.set_xticks(col["xticks"])
            if r < 4:
                ax.set_xticklabels([])
                ax.spines["bottom"].set_visible(False)
                ax.tick_params(axis="x", length=0)
            else:
                ax.set_xlabel("Total Checkpoint Size on Disk (GiB)", fontsize=9.5, color=INK, labelpad=6)

            if r == 0:
                ax.text(0.0, 1.32, col["title"], transform=ax.transAxes, fontsize=11.0, fontweight="bold", color=INK, va="bottom", ha="left")
                # Top aligned bpw ruler sitting cleanly between column title and panel subtitle
                ax_top = ax.twiny()
                ax_top.set_xlim(col["xlim"][0] * col["bpw_scale"], col["xlim"][1] * col["bpw_scale"])
                ax_top.set_xticks([2, 3, 4, 5])
                ax_top.set_xticklabels(["2 bpw", "3 bpw", "4 bpw", "5 bpw"], fontsize=8.0, color=MUTED)
                ax_top.spines["top"].set_position(("outward", 15))
                ax_top.spines["top"].set_color(RULE)
                ax_top.spines["right"].set_visible(False)
                ax_top.spines["left"].set_visible(False)
                ax_top.spines["bottom"].set_visible(False)
                ax_top.tick_params(axis="x", length=3, colors=MUTED, pad=2)

            panel_lbl = col["gpu_title"] if rkey == "gpu" else rtitle
            ax.text(0.0, 1.03, panel_lbl, transform=ax.transAxes, fontsize=8.8, fontweight="bold", color=INK, va="bottom")

            if rkey == "kl":
                ax.set_yscale("log")
                ax.set_ylim(*col["ylims"]["kl"])
                ticks = [0.02, 0.05, 0.10, 0.20, 0.35] if c == 0 else [0.03, 0.08, 0.18, 0.35, 0.55]
                ax.set_yticks(ticks)
                ax.set_yticklabels([f"{t:.2f}" for t in ticks])
                ax.minorticks_off()
            else:
                ax.set_ylim(*col["ylims"][rkey])

            # BF16 reference line on MBPP+
            if rkey == "mbpp":
                bf = col["bf16"]["mbpp"]
                ax.axhline(bf, color=MUTED, linestyle="--", linewidth=0.9, alpha=0.75)
                x_bf = 15.6 if c == 0 else 125.5
                ax.text(x_bf, bf + 0.5, f"BF16 {bf:.1f}%", fontsize=7.6, color=MUTED, ha="right", va="bottom")

            # Hardware memory cliffs
            for cx, clbl, crows, cls, ha in col["cliffs"]:
                if r in crows:
                    ax.axvline(cx, color=CLIFF, linestyle=cls, linewidth=1.0, alpha=0.78)
                    if r == min(crows):
                        dx_data = -0.014 * (col["xlim"][1] - col["xlim"][0]) if ha == "right" else 0.014 * (col["xlim"][1] - col["xlim"][0])
                        if rkey == "kl":
                            y_pos = col["ylims"][rkey][1] * 1.24
                        else:
                            y_pos = col["ylims"][rkey][1] - 0.06 * (col["ylims"][rkey][1] - col["ylims"][rkey][0])
                        ax.text(cx + dx_data, y_pos, clbl, fontsize=7.5, fontweight="bold", color=CLIFF, ha=ha, va="top")

            # Twindragon trend line
            td_pts = sorted([p for p in col["pts"] if p["fam"] == "td" and isinstance(p[rkey], (int, float))], key=lambda p: p["gib"])
            if len(td_pts) >= 2:
                ax.plot([p["gib"] for p in td_pts], [p[rkey] for p in td_pts], color=PLUM, linewidth=1.75, zorder=3)

            # Plot markers
            for p in sorted(col["pts"], key=lambda x: x["fam"] == "td"):
                val = p[rkey]
                if val == "OOM":
                    ylo = col["ylims"][rkey][0]
                    ax.text(p["gib"], ylo + 1.3, "× OOM", fontsize=7.8, fontweight="bold", color=OOM_RED, ha="center", va="bottom")
                    ax.text(p["gib"], ylo + 3.6, p["id"], fontsize=7.2, color=MUTED, ha="center", va="bottom")
                    continue
                if not isinstance(val, (int, float)):
                    continue
                is_td = p["fam"] == "td"
                if p["sh"] == "x":
                    ax.scatter([p["gib"]], [val], marker="x", s=44, linewidths=1.6, color=PLUM if is_td else INK, zorder=5 if is_td else 4)
                else:
                    ax.scatter(
                        [p["gib"]], [val], marker=p["sh"], s=44 if is_td else 38,
                        facecolor=PLUM if is_td else BLUE,
                        edgecolor="white" if is_td else INK,
                        linewidths=0.85, zorder=5 if is_td else 4,
                    )

                key = (c, rkey, p["id"])
                if key in LABELS:
                    dx, dy, ha = LABELS[key]
                    annotate_pt(ax, p["gib"], val, p["id"], dx, dy, PLUM if is_td else MUTED, bold=is_td, ha=ha)

    # Legend at top
    handles = [
        Line2D([0], [0], marker="o", color=PLUM, markerfacecolor=PLUM, markeredgecolor="white", markersize=6.5, linewidth=1.8, label="Twindragon H-Twist"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=PLUM, markeredgecolor="white", markersize=6.5, label="Td-24"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PLUM, markeredgecolor="white", markersize=6.0, label="Td-600"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor=INK, markersize=6.0, label="llama.cpp"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=BLUE, markeredgecolor=INK, markersize=6.0, label="Unsloth / vLLM"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=BLUE, markeredgecolor=INK, markersize=6.0, label="bartowski"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=BLUE, markeredgecolor=INK, markersize=5.8, label="mlx-lm"),
        Line2D([0], [0], marker="x", color="none", markeredgecolor=INK, markersize=6.5, markeredgewidth=1.6, label="MXFP4"),
    ]
    fig.suptitle(
        "Speed vs. Quality vs. Checkpoint Size — Multi-Hardware Yoked Small Multiples",
        x=0.055, y=0.985, ha="left", fontsize=13.0, fontweight="bold", color=INK
    )
    fig.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0.05, 0.962),
        ncol=8, frameon=False, fontsize=8.0, handletextpad=0.35, columnspacing=0.95
    )

    fig.subplots_adjust(left=0.065, right=0.985, top=0.855, bottom=0.055)
    png_path = OUT_DIR / "speed_quality_size_multiples.png"
    svg_path = OUT_DIR / "speed_quality_size_multiples.svg"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    print(f"Saved {png_path} and {svg_path}")


if __name__ == "__main__":
    main()

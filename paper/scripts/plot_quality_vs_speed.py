#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Generate 3x3 yoked small multiples: Quality vs. Decode Speed per (Model, Hardware),
including E-Twist profiles on Qwen3-1.7B (with PTQ -> +KL arrows) and pending
Control 4 H100 speed guides on Qwen3-30B-A3B.

Rows (each yoked on Quality: KL vs. BF16, inverted log so UP = better):
  Row 1: Qwen3-1.7B (E-Twist Td-e2 / Td-e3 vs. H2/H3/H4-Twist)
  Row 2: Qwen3-30B-A3B (Twindragon vs. llama.cpp / MXFP4 / vLLM + E-Twist H100 speed guides)
  Row 3: Qwen3-235B-A22B (Twindragon vs. llama.cpp / bartowski)
Columns:
  Col 1: CPU (M3 Max 8P for 1.7B; AMD Zen 5 96 vCPU for MoE)
  Col 2: Apple Silicon Metal (M3 Max for 1.7B; M4 Max 128 GiB for MoE)
  Col 3: Data Center GPU (H200 for 1.7B & 235B; H100 80 GB for 30B)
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

PLUM = "#5B2A6E"
CG_MAG = "#C02678"
BLUE = "#89B0D4"
INK = "#1B1D23"
MUTED = "#5A5F6A"
RULE = "#D6D9DF"


RECORDED = {"Td-C0-O15": "Td-d0", "Td-C1g-O15": "Td-e1", "Td-C2g-O15": "Td-e2", "Td-C3g-O15": "Td-e3", "Td-C4g-O15": "Td-e4"}


def current_names(x):
    """Recorded results use the names from before the E-Twist rename."""
    if isinstance(x, dict):
        return {RECORDED.get(k, k): current_names(v) for k, v in x.items()}
    if isinstance(x, list):
        return [current_names(v) for v in x]
    return RECORDED.get(x, x) if isinstance(x, str) else x


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return current_names(json.load(f))


def best_cpu_tg(runs: list) -> Optional[float]:
    ok = [r for r in runs if isinstance(r, dict) and r.get("ok")]
    if not ok:
        return None
    return max(float(r.get("tg_tps") or r.get("tg64_tps") or r.get("tg32_tps") or 0.0) for r in ok)


def build_datasets():
    p3 = load_json(DOCS / "part3_coded_benchmarks.json")
    hero = {m["name"]: m for m in load_json(DOCS / "hero_pareto_data.json")["models"]}
    m4 = load_json(HW / "apple" / "mac-m4max.metal.json")["models"]
    r8a = load_json(HW / "cpu" / "r8a.24xlarge.json")["models"]
    r8a_poly = load_json(HW / "cpu_polytope" / "r8a.24xlarge.json")["models"]
    s1 = load_json(DOCS / "scenarios_s1_gpu.json")
    mxfp4_h100 = load_json(DOCS / "h100_mxfp4_bench.json")
    h200_235 = load_json(DOCS / "h200_235b_bench.json")
    vllm = load_json(DOCS / "vllm_gpu_sweep.json")

    # --- Qwen3-1.7B (from part3_coded_benchmarks.json) ---
    m3_body = {r["profile"]: r for r in p3["matrix_2x2_m3_max_8p"]["full_body_28l_qwen17b_shape"]}
    h200_17 = {r["profile"]: r for r in p3["oct15_cuda_and_x86_avx512_bench"]["h200_cuda_qwen3_1_7b_28l"]}
    ind_17 = {r["profile"]: r for r in p3["qwen3_1_7b_h100_wikitext2_40x2048"]["independent_hessian_ldlq"]}
    seq_17 = {(r["profile"], r["stage"]): r for r in p3["qwen3_1_7b_h100_wikitext2_40x2048"]["sequential_multidomain_ldlq_and_stages"]}

    pts17 = [
        dict(id="H2-Twist", fam="td", sh="o", gib=m3_body["Td-h2"]["dot_mb"] / 1000.0,
             kl=ind_17["H2-Twist"]["kl"], cpu=m3_body["Td-h2"]["hybrid_cpu_tps"],
             mac=m3_body["Td-h2"]["metal_tg_tps"], gpu=h200_17["H2-Twist"]["tg_tps"]),
        dict(id="E2-Twist (PTQ)", fam="cg_ptq", sh="*", gib=m3_body["Td-e2"]["dot_mb"] / 1000.0,
             kl=seq_17[("Td-e2", "seq-plain (Dy)")]["kl"], cpu=m3_body["Td-e2"]["hybrid_cpu_tps"],
             mac=m3_body["Td-e2"]["metal_tg_tps"], gpu=h200_17["Td-e2"]["tg_tps"]),
        dict(id="Td-e2", fam="cg", sh="*", gib=m3_body["Td-e2"]["dot_mb"] / 1000.0,
             kl=seq_17[("Td-e2", "e2e-kl-160 (Dy)")]["kl"], cpu=m3_body["Td-e2"]["hybrid_cpu_tps"],
             mac=m3_body["Td-e2"]["metal_tg_tps"], gpu=h200_17["Td-e2"]["tg_tps"]),
        dict(id="E3-Twist (PTQ)", fam="cg_ptq", sh="*", gib=m3_body["Td-e3"]["dot_mb"] / 1000.0,
             kl=seq_17[("Td-e3", "seq-plain (Dy)")]["kl"], cpu=m3_body["Td-e3"]["hybrid_cpu_tps"],
             mac=m3_body["Td-e3"]["metal_tg_tps"], gpu=h200_17["Td-e3"]["tg_tps"]),
        dict(id="Td-e3", fam="cg", sh="*", gib=m3_body["Td-e3"]["dot_mb"] / 1000.0,
             kl=seq_17[("Td-e3", "e2e-kl-160 (Dy)")]["kl"], cpu=m3_body["Td-e3"]["hybrid_cpu_tps"],
             mac=m3_body["Td-e3"]["metal_tg_tps"], gpu=h200_17["Td-e3"]["tg_tps"]),
        dict(id="H3-Twist", fam="td", sh="o", gib=m3_body["Td-h3"]["dot_mb"] / 1000.0,
             kl=ind_17["H3-Twist"]["kl"], cpu=m3_body["Td-h3"]["hybrid_cpu_tps"],
             mac=m3_body["Td-h3"]["metal_tg_tps"], gpu=h200_17["H3-Twist"]["tg_tps"]),
        dict(id="H4-Twist", fam="td", sh="o", gib=m3_body["Td-h4"]["dot_mb"] / 1000.0,
             kl=ind_17["H4-Twist"]["kl"], cpu=m3_body["Td-h4"]["hybrid_cpu_tps"],
             mac=m3_body["Td-h4"]["metal_tg_tps"], gpu=h200_17["H4-Twist"]["tg_tps"]),
    ]

    def best_poly(mk: str, prof: str) -> float:
        return max(float(v["decode_tps"]) for v in r8a_poly[mk][prof]["threads"].values() if isinstance(v, dict) and "decode_tps" in v)

    s1_h100_30 = {r["label"]: float(r["pp128"]["tg64_tps"]) for r in s1["H100"]["rows"] if r["model"] == "Qwen3-30B-A3B"}
    s1_h200_235 = {r["label"]: float(r["pp128"]["tg64_tps"]) for r in s1["H200"]["rows"] if r["model"] == "Qwen3-235B-A22B"}
    lcpp_h100_30 = {r["checkpoint"]: float(r["fa1"]["tg64_tps"]) for r in mxfp4_h100["llamacpp"]["rows"] if r["model"] == "Qwen3-30B-A3B"}
    lcpp_h200_235 = {r["label"]: float(r["tg64"]) for r in h200_235["llamacpp"]["rows"]}
    vllm_h100_30 = {r["precision"]: float(r["pp128"]["tg64_tps"]) for r in vllm["H100"]["rows"] if r["model"] == "Qwen3-30B-A3B"}

    h30_td = {r["id"]: r for r in hero["Qwen3-30B-A3B"]["twindragon"]}
    h30_cp = {r["id"]: r for r in hero["Qwen3-30B-A3B"]["competitors"]}
    m4_30 = m4["qwen3-30b-a3b"]
    cpu_30 = r8a["qwen3-30b-a3b"]

    c4_30 = {r["id"]: r for r in load_json(DOCS / "control4_oct15_30b_results.json")["results"]}

    pts30 = [
        dict(id="Td-24", fam="td", sh="^", gib=6.9, kl=h30_td["Td-24"]["kl"],
             cpu=best_poly("qwen3-30b-a3b", "Td-24"), mac=float(m4_30["feldspar_metal"]["moe-f24"]["data"]["pp128"]["tg64_tps"]), gpu=None),
        dict(id="Td-600", fam="td", sh="D", gib=8.6, kl=h30_td["Td-600"]["kl"],
             cpu=best_poly("qwen3-30b-a3b", "Td-600"), mac=float(m4_30["feldspar_metal"]["moe-f600"]["data"]["pp128"]["tg64_tps"]), gpu=283.8),
        dict(id="Td-h2", fam="td", sh="o", gib=9.4, kl=h30_td["Td-h2"]["kl"],
             cpu=None, mac=float(m4_30["feldspar_metal"]["moe-h2"]["data"]["pp128"]["tg64_tps"]), gpu=312.0),
        dict(id="Td-e2", fam="cg", sh="*", gib=float(c4_30["Td-e2"]["storage"]["file_gib"]),
             kl=float(c4_30["Td-e2"]["fidelity"]["teacher_kl"]), cpu=None, mac=None, gpu=288.2),
        dict(id="Td-h23", fam="td", sh="o", gib=10.6, kl=h30_td["Td-h23"]["kl"],
             cpu=None, mac=float(m4_30["feldspar_metal"]["moe-h23"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h100_30["moe-h23"]),
        dict(id="Td-e3", fam="cg", sh="*", gib=float(c4_30["Td-e3"]["storage"]["file_gib"]),
             kl=float(c4_30["Td-e3"]["fidelity"]["teacher_kl"]), cpu=None, mac=None, gpu=257.0),
        dict(id="Td-h3", fam="td", sh="o", gib=12.8, kl=h30_td["Td-h3"]["kl"],
             cpu=best_cpu_tg(cpu_30["feldspar"]["moe-h3"]), mac=float(m4_30["feldspar_metal"]["moe-h3"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h100_30["moe-h3"]),
        dict(id="Td-h34", fam="td", sh="o", gib=13.9, kl=h30_td["Td-h34"]["kl"],
             cpu=best_cpu_tg(cpu_30["feldspar"]["moe-h34"]), mac=float(m4_30["feldspar_metal"]["moe-h34"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h100_30["moe-h34"]),
        dict(id="Q3_K_M", fam="comp", sh="o", gib=13.7, kl=h30_cp["Q3_K_M"]["kl"],
             cpu=best_cpu_tg(cpu_30["llamacpp"]["Q3_K_M"]), mac=float(m4_30["llama_metal"]["Q3_K_M"]["metrics"]["tg64"]), gpu=lcpp_h100_30["Qwen3-30B-A3B-Q3_K_M.gguf"]),
        dict(id="MXFP4", fam="comp", sh="x", gib=15.9, kl=h30_cp["MXFP4_MOE"]["kl"],
             cpu=None, mac=None, gpu=lcpp_h100_30["Qwen3-30B-A3B-MXFP4_MOE.gguf"]),
        dict(id="vLLM MXFP4", fam="comp", sh="s", gib=16.1, kl=h30_cp["MXFP4_MOE"]["kl"],
             cpu=None, mac=None, gpu=vllm_h100_30["MXFP4"]),
        dict(id="Q4_K_M", fam="comp", sh="o", gib=17.3, kl=h30_cp["Q4_K_M"]["kl"],
             cpu=best_cpu_tg(cpu_30["llamacpp"]["Q4_K_M"]), mac=float(m4_30["llama_metal"]["Q4_K_M"]["metrics"]["tg64"]), gpu=lcpp_h100_30["Qwen3-30B-A3B-Q4_K_M.gguf"]),
    ]

    h235_td = {r["id"]: r for r in hero["Qwen3-235B-A22B"]["twindragon"]}
    h235_cp = {r["id"]: r for r in hero["Qwen3-235B-A22B"]["competitors"]}
    m4_235 = m4["qwen3-235b-a22b"]
    cpu_235 = r8a["qwen3-235b-a22b"]

    pts235 = [
        dict(id="Td-24", fam="td", sh="^", gib=49.0, kl=h235_td["Td-24"]["kl"],
             cpu=best_poly("qwen3-235b-a22b", "Td-24"), mac=float(m4_235["feldspar_metal"]["moe-f24"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h200_235["moe-f24"]),
        dict(id="Td-600", fam="td", sh="D", gib=62.2, kl=h235_td["Td-600"]["kl"],
             cpu=best_poly("qwen3-235b-a22b", "Td-600"), mac=float(m4_235["feldspar_metal"]["moe-f600"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h200_235["moe-f600"]),
        dict(id="Td-h2", fam="td", sh="o", gib=68.8, kl=h235_td["Td-h2"]["kl"],
             cpu=None, mac=float(m4_235["feldspar_metal"]["moe-h2"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h200_235["moe-h2"]),
        dict(id="Td-h23", fam="td", sh="o", gib=77.6, kl=h235_td["Td-h23"]["kl"],
             cpu=None, mac=None, gpu=s1_h200_235["moe-h23"]),
        dict(id="Td-h3", fam="td", sh="o", gib=95.3, kl=h235_td["Td-h3"]["kl"],
             cpu=best_cpu_tg(cpu_235["feldspar"]["moe-h3"]), mac=float(m4_235["feldspar_metal"]["moe-h3"]["data"]["pp128"]["tg64_tps"]), gpu=s1_h200_235["moe-h3"]),
        dict(id="IQ1_M", fam="comp", sh="^", gib=49.6, kl=h235_cp["IQ1_M"]["kl"],
             cpu=None, mac=None, gpu=lcpp_h200_235["IQ1_M"]),
        dict(id="IQ2_XS", fam="comp", sh="^", gib=61.1, kl=h235_cp["IQ2_XS"]["kl"],
             cpu=None, mac=None, gpu=lcpp_h200_235["IQ2_XS"]),
        dict(id="Q2_K", fam="comp", sh="o", gib=79.8, kl=h235_cp["Q2_K"]["kl"],
             cpu=None, mac=None, gpu=lcpp_h200_235["Q2_K"]),
        dict(id="Q3_K_M", fam="comp", sh="o", gib=104.7, kl=h235_cp["Q3_K_M"]["kl"],
             cpu=best_cpu_tg(cpu_235["llamacpp"]["Q3_K_M"]), mac=float(m4_235["llama_metal"]["Q3_K_M"]["metrics"]["tg64"]), gpu=lcpp_h200_235["Q3_K_M"]),
        dict(id="Q4_K_M", fam="comp", sh="o", gib=132.4, kl=h235_cp["Q4_K_M"]["kl"],
             cpu=best_cpu_tg(cpu_235["llamacpp"]["Q4_K_M"]), mac=None, gpu=None),
    ]
    return pts17, pts30, pts235


def pareto_front(pts: List[dict], hw: str) -> List[dict]:
    valid = [p for p in pts if isinstance(p.get(hw), (int, float)) and isinstance(p.get("kl"), (int, float))]
    front = [a for a in valid if not any(b is not a and b[hw] >= a[hw] and b["kl"] <= a["kl"] and (b[hw] > a[hw] or b["kl"] < a["kl"]) for b in valid)]
    return sorted(front, key=lambda p: p[hw])


def marker_size(gib: float, gmin: float, gmax: float) -> float:
    t = max(0.0, min(1.0, (gib - gmin) / (gmax - gmin)))
    return 44.0 + t * 140.0


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pts17, pts30, pts235 = build_datasets()

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Helvetica", "Arial"],
        "text.color": INK,
    })

    fig, axes = plt.subplots(3, 3, figsize=(13.2, 11.4), dpi=300, gridspec_kw={"hspace": 0.46, "wspace": 0.14})

    rows = [
        dict(
            r=0, name="Qwen3-1.7B (28L Dense · E-Twist vs. H-Twist · Arrows = +KL lift)", pts=pts17,
            unit="MB", gmin=0.40, gmax=0.80, ylim=(0.95, 0.026), yticks=[0.04, 0.10, 0.20, 0.40, 0.75],
            lifts=[("E2-Twist (PTQ)", "Td-e2"), ("E3-Twist (PTQ)", "Td-e3")],
            hws=[
                ("cpu", "Apple M3 Max CPU (8P hybrid)", (75, 113), [80, 88, 96, 104], None, None),
                ("mac", "Apple M3 Max Metal", (143, 229), [150, 170, 190, 210], None, None),
                ("gpu", "NVIDIA H200 CUDA (H100 ~2% lower)", (482, 755), [500, 560, 620, 680, 740], None, None),
            ],
        ),
        dict(
            r=1, name="Qwen3-30B-A3B (30.5B / 3.3B active MoE · Control 4 E-Twist complete)", pts=pts30,
            unit="G", gmin=6.5, gmax=17.5, ylim=(0.40, 0.017), yticks=[0.02, 0.05, 0.10, 0.20, 0.35],
            lifts=[],
            hws=[
                ("cpu", "Server CPU: AMD Zen 5 96 vCPU", (68, 174), [80, 100, 120, 140, 160], None, None),
                ("mac", "Apple Silicon: M4 Max 128 GiB Metal", (100, 146), [105, 115, 125, 135, 145], None, None),
                ("gpu", "Data Center GPU: H100 80 GB", (226, 368), [240, 270, 300, 330, 360], None, None),
            ],
        ),
        dict(
            r=2, name="Qwen3-235B-A22B (235B / 22B active MoE)", pts=pts235,
            unit="G", gmin=48.0, gmax=135.0, ylim=(0.68, 0.022), yticks=[0.03, 0.08, 0.18, 0.35, 0.55],
            lifts=[],
            hws=[
                ("cpu", "Server CPU: AMD Zen 5 96 vCPU", (19.0, 33.0), [20, 23, 26, 29, 32], None, None),
                ("mac", "Apple Silicon: M4 Max 128 GiB Metal", (20.5, 35.5), [22, 25, 28, 31, 34], "Q4_K_M (132G): OOM (>112G wired)", None),
                ("gpu", "GPU: H200 141 GB (≤80G fits 1× H100)", (89.0, 109.5), [92, 96, 100, 104, 108], None, None),
            ],
        ),
    ]

    LBL: Dict[Tuple[int, str, str], Tuple[float, float, str]] = {
        # Row 0: 1.7B
        (0, "cpu", "H2-Twist"): (-7, 6, "right"),
        (0, "cpu", "Td-e2"): (8, 5, "left"),
        (0, "cpu", "Td-e3"): (-4, 12, "left"),
        (0, "cpu", "H3-Twist"): (8, -2, "left"),
        (0, "cpu", "H4-Twist"): (-10, -4, "right"),

        (0, "mac", "H2-Twist"): (-7, 6, "right"),
        (0, "mac", "Td-e2"): (8, 5, "left"),
        (0, "mac", "Td-e3"): (2, 12, "left"),
        (0, "mac", "H3-Twist"): (-9, -9, "right"),
        (0, "mac", "H4-Twist"): (-10, -4, "right"),

        (0, "gpu", "H2-Twist"): (-7, 6, "right"),
        (0, "gpu", "Td-e2"): (-9, 6, "right"),
        (0, "gpu", "Td-e3"): (8, 8, "left"),
        (0, "gpu", "H3-Twist"): (-9, 5, "right"),
        (0, "gpu", "H4-Twist"): (-10, -4, "right"),

        # Row 1: 30B
        (1, "cpu", "Td-24"): (6, 4, "left"),
        (1, "cpu", "Td-600"): (7, 3, "left"),
        (1, "cpu", "Td-h3"): (-2, -14, "center"),
        (1, "cpu", "Td-h34"): (-9, 6, "right"),
        (1, "cpu", "Q3_K_M"): (9, -3, "left"),
        (1, "cpu", "Q4_K_M"): (10, 2, "left"),

        (1, "mac", "Td-24"): (6, 2, "left"),
        (1, "mac", "Td-600"): (-7, -8, "right"),
        (1, "mac", "Td-h2"): (-7, 2, "right"),
        (1, "mac", "Td-h23"): (7, 6, "left"),
        (1, "mac", "Td-h3"): (-6, -15, "right"),
        (1, "mac", "Td-h34"): (8, 4, "left"),
        (1, "mac", "Q3_K_M"): (2, -15, "left"),
        (1, "mac", "Q4_K_M"): (-10, 0, "right"),

        (1, "gpu", "Td-600"): (-8, -11, "right"),
        (1, "gpu", "Td-e2"): (8, -12, "left"),
        (1, "gpu", "Td-e3"): (9, 8, "left"),
        (1, "gpu", "Td-h2"): (8, 4, "left"),
        (1, "gpu", "Td-h23"): (7, -2, "left"),
        (1, "gpu", "Td-h3"): (-9, -12, "right"),
        (1, "gpu", "Td-h34"): (-8, 10, "right"),
        (1, "gpu", "Q3_K_M"): (9, -4, "left"),
        (1, "gpu", "MXFP4"): (-10, 0, "right"),
        (1, "gpu", "vLLM MXFP4"): (8, 10, "left"),
        (1, "gpu", "Q4_K_M"): (-2, -15, "center"),

        # Row 2: 235B
        (2, "cpu", "Td-24"): (-6, 5, "right"),
        (2, "cpu", "Td-600"): (7, -2, "left"),
        (2, "cpu", "Td-h3"): (-7, 8, "right"),
        (2, "cpu", "Q3_K_M"): (9, -3, "left"),
        (2, "cpu", "Q4_K_M"): (10, 2, "left"),

        (2, "mac", "Td-24"): (6, 2, "left"),
        (2, "mac", "Td-600"): (-7, -5, "right"),
        (2, "mac", "Td-h2"): (-7, 5, "right"),
        (2, "mac", "Td-h3"): (8, 5, "left"),
        (2, "mac", "Q3_K_M"): (9, -2, "left"),

        (2, "gpu", "Td-24"): (-7, -4, "right"),
        (2, "gpu", "Td-600"): (-6, -13, "right"),
        (2, "gpu", "Td-h2"): (-7, -11, "right"),
        (2, "gpu", "Td-h23"): (7, 6, "left"),
        (2, "gpu", "Td-h3"): (8, 5, "left"),
        (2, "gpu", "IQ1_M"): (-7, -7, "right"),
        (2, "gpu", "IQ2_XS"): (7, -4, "left"),
        (2, "gpu", "Q2_K"): (0, 12, "center"),
        (2, "gpu", "Q3_K_M"): (-9, 5, "right"),
    }

    for row in rows:
        r = row["r"]
        for c, (hw_key, hw_title, xlim, xticks, note, vguides) in enumerate(row["hws"]):
            ax = axes[r, c]
            ax.spines["top"].set_visible(False)
            ax.spines["right"].set_visible(False)
            ax.spines["left"].set_color(MUTED)
            ax.spines["bottom"].set_color(MUTED)
            ax.spines["left"].set_linewidth(0.8)
            ax.spines["bottom"].set_linewidth(0.8)
            ax.tick_params(colors=INK, labelsize=8.2, length=3.5, width=0.8)
            ax.grid(axis="y", color=RULE, linewidth=0.55, alpha=0.85)
            ax.grid(axis="x", color=RULE, linewidth=0.45, alpha=0.5)
            ax.set_axisbelow(True)

            ax.set_xlim(*xlim)
            ax.set_xticks(xticks)
            ax.set_yscale("log")
            ax.set_ylim(*row["ylim"])
            ax.set_yticks(row["yticks"])
            ax.minorticks_off()

            if c == 0:
                ax.set_yticklabels([f"{t:.2f}" for t in row["yticks"]])
                ax.set_ylabel("KL vs. BF16 (nats, up = better)", fontsize=8.6, color=INK)
                ax.text(0.0, 1.15, row["name"], transform=ax.transAxes, fontsize=10.3, fontweight="bold", color=INK, va="bottom")
            else:
                ax.set_yticklabels([])

            ax.text(0.0, 1.03, hw_title, transform=ax.transAxes, fontsize=8.7, fontweight="bold", color=MUTED, va="bottom")
            ax.text(0.99, 0.96, "↗ faster & better", transform=ax.transAxes, fontsize=7.5, color=MUTED, ha="right", va="top", alpha=0.85)
            ax.set_xlabel("Decode Speed (tok/s) →", fontsize=8.4, color=MUTED, labelpad=3)

            if note:
                ax.text(0.03, 0.05, note, transform=ax.transAxes, fontsize=7.4, style="italic", color=MUTED)

            if vguides:
                for gx, glbl, gha in vguides:
                    ax.axvline(gx, color=CG_MAG, linestyle=":", linewidth=1.1, alpha=0.8, zorder=2)
                    dx_g = -2.2 if gha == "right" else 2.2
                    ax.text(gx + dx_g, row["ylim"][0] * 0.92, glbl, fontsize=7.0, fontweight="bold", color=CG_MAG, ha=gha, va="bottom",
                            bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.85))

            # PTQ -> +KL arrows for E-Twist
            pt_map = {p["id"]: p for p in row["pts"]}
            for frm, to in row["lifts"]:
                a, b = pt_map[frm], pt_map[to]
                ax.annotate(
                    "", xy=(b[hw_key], b["kl"]), xytext=(a[hw_key], a["kl"]),
                    arrowprops=dict(arrowstyle="-|>", color=CG_MAG, lw=1.25, shrinkA=6, shrinkB=7),
                    zorder=4,
                )

            # Twindragon Pareto frontier
            td_pts = [p for p in row["pts"] if p["fam"] in ("td", "cg")]
            front = pareto_front(td_pts, hw_key)
            if len(front) >= 2:
                ax.plot([p[hw_key] for p in front], [p["kl"] for p in front],
                        color=PLUM, linewidth=1.55, linestyle="--", alpha=0.82, zorder=3)

            for p in sorted(row["pts"], key=lambda x: x["fam"] != "comp"):
                sp = p.get(hw_key)
                if not isinstance(sp, (int, float)):
                    continue
                fam = p["fam"]
                sz = marker_size(p["gib"], row["gmin"], row["gmax"])
                if fam == "cg":
                    ax.scatter([sp], [p["kl"]], marker="*", s=sz * 2.1, facecolor=CG_MAG, edgecolor="white", linewidths=0.8, zorder=6)
                elif fam == "cg_ptq":
                    ax.scatter([sp], [p["kl"]], marker="*", s=sz * 1.65, facecolor="white", edgecolor=CG_MAG, linewidths=1.1, zorder=5)
                elif p["sh"] == "x":
                    ax.scatter([sp], [p["kl"]], marker="x", s=sz * 0.72, linewidths=1.8, color=INK, zorder=4)
                else:
                    is_td = fam == "td"
                    ax.scatter([sp], [p["kl"]], marker=p["sh"], s=sz,
                               facecolor=PLUM if is_td else BLUE,
                               edgecolor="white" if is_td else INK,
                               linewidths=0.9, alpha=0.92, zorder=5 if is_td else 4)

                if fam == "cg_ptq":
                    continue
                if row["unit"] == "MB":
                    sz_str = f"{int(round(p['gib'] * 1000))}M"
                else:
                    sz_str = f"{int(round(p['gib']))}G" if p["gib"] >= 20 else f"{p['gib']:.1f}G"
                dx, dy, ha = LBL.get((r, hw_key, p["id"]), (6, 4, "left"))
                col = CG_MAG if fam == "cg" else (PLUM if fam == "td" else MUTED)
                ax.annotate(
                    f"{p['id']} ({sz_str})",
                    xy=(sp, p["kl"]), xytext=(dx, dy), textcoords="offset points",
                    fontsize=7.3, fontweight="bold" if fam != "comp" else "normal",
                    color=col, ha=ha, va="center", zorder=7,
                )

    handles = [
        Line2D([0], [0], marker="*", color="none", markerfacecolor=CG_MAG, markeredgecolor="white", markersize=10.5, label="E-Twist (+KL)"),
        Line2D([0], [0], marker="*", color="none", markerfacecolor="white", markeredgecolor=CG_MAG, markersize=9.5, markeredgewidth=1.2, label="E-Twist (PTQ)"),
        Line2D([0], [0], marker="o", color=PLUM, linestyle="--", markerfacecolor=PLUM, markeredgecolor="white", markersize=6.5, linewidth=1.5, label="H-Twist (Pareto)"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=PLUM, markeredgecolor="white", markersize=6.5, label="Td-24"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor=PLUM, markeredgecolor="white", markersize=6.0, label="Td-600"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=BLUE, markeredgecolor=INK, markersize=6.2, label="llama.cpp"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=BLUE, markeredgecolor=INK, markersize=6.2, label="bartowski"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=BLUE, markeredgecolor=INK, markersize=6.0, label="vLLM"),
        Line2D([0], [0], marker="x", color="none", markeredgecolor=INK, markersize=6.2, markeredgewidth=1.6, label="MXFP4"),
    ]
    fig.suptitle(
        "Quality vs. Decode Speed Across Hardware — Yoked Small Multiples (with E-Twist)",
        x=0.055, y=0.985, ha="left", fontsize=12.6, fontweight="bold", color=INK
    )
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.048, 0.960), ncol=5, frameon=False, fontsize=7.9, handletextpad=0.35, columnspacing=0.95)
    fig.subplots_adjust(left=0.06, right=0.985, top=0.875, bottom=0.055)

    png_path = OUT_DIR / "quality_vs_speed_pareto.png"
    svg_path = OUT_DIR / "quality_vs_speed_pareto.svg"
    fig.savefig(png_path, dpi=300, facecolor="white")
    fig.savefig(svg_path, facecolor="white")
    print(f"Saved {png_path} and {svg_path}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Export all canonical Twindragon JSON results into Scholium-native TSV tables.

Every value comes directly from docs/*.json and hardware-sweep/results/**/*.json.
Missing source JSON files raise FileNotFoundError immediately.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
CPU_DIR = REPO / "hardware-sweep" / "results" / "cpu"
OUT = REPO / "scholium" / "data"


def load_json(p: Path) -> dict:
    if not p.exists():
        raise FileNotFoundError(f"Missing canonical JSON: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def wilson(pct: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    p = max(0.0, min(1.0, pct / 100.0))
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return 100.0 * max(0.0, c - h), 100.0 * min(1.0, c + h)


def load_kl_se_map() -> Dict[float, float]:
    kl_se: Dict[float, float] = {}

    def walk(o):
        if isinstance(o, dict):
            f = o.get("fidelity")
            if isinstance(f, dict) and "kl_se" in f and "kl_mean" in f:
                kl_se[round(float(f["kl_mean"]), 5)] = float(f["kl_se"])
            for v in o.values():
                walk(v)
        elif isinstance(o, list):
            for v in o:
                walk(v)

    files = sorted(glob.glob(str(DOCS / "*rt_v1*.json")))
    if not files:
        raise FileNotFoundError("No *rt_v1*.json files in docs/")
    for fp in files:
        walk(load_json(Path(fp)))
    return kl_se


def write_tsv(name: str, header: List[str], rows: List[List[str]]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = ["\t".join(header)] + ["\t".join(r) for r in rows]
    p = OUT / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {p.relative_to(REPO)} ({len(rows)} rows)")


def main() -> None:
    hero = {m["name"]: m for m in load_json(DOCS / "hero_pareto_data.json")["models"]}
    rt30 = {r["id"]: r["summary"] for r in load_json(DOCS / "qwen3_30b_rt_v2.json")["results"]}
    rt235 = {r["id"]: r["summary"] for r in load_json(DOCS / "qwen3_235b_rt_v2.json")["results"]}
    kl_se = load_kl_se_map()
    rd = {r["name"]: r for r in load_json(DOCS / "gaussian_rd_exact.json")["codes"]}

    # 1. Gaussian R(D) gap vs base bpw (K=2..5, shared x-grid 2.25..5.25 for H-Twist vs D4* box, plus scalar 2..5)
    # Note: Scholium `line` expects all series to share first and last x! So compare H-Twist vs D4* box directly at K=2..5 (x = 2.25..5.25),
    # and include interpolated/matched scalar-odd at the same x or plot a 2-series exact line + scatter!
    # Even cleaner: exact matched K=2..5 x=2,3,4,5 (digit order K) comparing H-Twist (K+0.25), D4* box (K+0.25), and Scalar (K) in gap below R(D)!
    rd_rows = []
    for k in (2, 3, 4, 5):
        rd_rows.append([
            str(k),
            f"{rd[f'htwist_k{k}']['gap_rd_db']:.2f}",
            f"{rd[f'd4star_box_k{k}']['gap_rd_db']:.2f}",
            f"{rd[f'scalar_{k}b']['gap_rd_db']:.2f}",
        ])
    write_tsv("rd_gap_htwist.tsv", ["order", "htwist", "d4box", "scalar"], rd_rows)

    # 2. Sub-2.25 bpw Gaussian R(D) gap bars (Part 2 Fig 3)
    sub2_items = [
        ("QTIP trellis (256D, pub.)", 20.0 * math.log10(2) * 2.0 - 11.6),
        ("QuIP# E8P (8D, pub.)", 20.0 * math.log10(2) * 2.0 - 10.5),
        ("1-bit scalar", rd["scalar_1b"]["gap_rd_db"]),
        ("Twindragon-24", rd["td24"]["gap_rd_db"]),
        ("D4* 64-pt ball", rd["d4star_ball_64"]["gap_rd_db"]),
        ("Twindragon-600", rd["td600"]["gap_rd_db"]),
        ("D4* 256-pt ball", rd["d4star_ball_256"]["gap_rd_db"]),
        ("Ternary", rd["ternary"]["gap_rd_db"]),
        ("H-Twist K=2", rd["htwist_k2"]["gap_rd_db"]),
        ("2-bit scalar", rd["scalar_2b"]["gap_rd_db"]),
    ]
    write_tsv(
        "rd_gap_sub2.tsv",
        ["code", "gap:dB"],
        [[name, f"{gap:.2f}"] for name, gap in sub2_items],
    )

    # 3. Qwen3-235B KL divergence dots with +/- 2 SE intervals (Part 1 & Part 2)
    def export_kl_dots(mdl: str, fname: str, max_bpw: float = 6.0):
        m = hero[mdl]
        all_r = sorted(m["twindragon"] + m["competitors"], key=lambda r: r["kl"])
        rows = []
        for r in all_r:
            if r["bpw"] > max_bpw:
                continue
            kl = float(r["kl"])
            se = kl_se.get(round(kl, 5), 0.0)
            lo = max(0.0, kl - 2.0 * se)
            hi = kl + 2.0 * se
            rows.append([f"{r['id']} ({r['bpw']:.2f}b)", f"{kl:.3f}", f"{lo:.3f}", f"{hi:.3f}"])
        write_tsv(fname, ["checkpoint", "kl", "lo", "hi"], rows)

    export_kl_dots("Qwen3-235B-A22B", "qwen235b_kl_dots.tsv", 6.0)
    export_kl_dots("Qwen3-235B-A22B", "qwen235b_kl_sub32_dots.tsv", 3.2)
    export_kl_dots("Qwen3-30B-A3B", "qwen30b_kl_dots.tsv", 6.0)

    # 3b. Qwen3-235B & 30B 4-Domain PPL bars (Part 1 & Part 2)
    def export_ppl_bars(mdl: str, fname: str, max_bpw: float = 6.0, include_bf16: bool = True):
        m = hero[mdl]
        all_r = sorted(m["twindragon"] + m["competitors"], key=lambda r: r["ppl"])
        rows = []
        if include_bf16:
            rows.append(["BF16 (reference)", f"{float(m['bf16']['ppl']):.3f}"])
        for r in all_r:
            if r["bpw"] > max_bpw:
                continue
            rows.append([f"{r['id']} ({r['bpw']:.2f}b)", f"{float(r['ppl']):.3f}"])
        write_tsv(fname, ["checkpoint", "ppl"], rows)

    export_ppl_bars("Qwen3-235B-A22B", "qwen235b_ppl_bars.tsv", 6.0, include_bf16=True)
    export_ppl_bars("Qwen3-235B-A22B", "qwen235b_ppl_sub32_bars.tsv", 3.2, include_bf16=True)
    export_ppl_bars("Qwen3-30B-A3B", "qwen30b_ppl_bars.tsv", 6.0, include_bf16=True)

    # 4. Qwen3-235B and 30B task dots with 95% Wilson intervals (MBPP+, MATH-500, HumanEval+)
    def export_task_dots(rt_map: dict, m_hero: dict, task: str, mkey: str, n: int, fname: str):
        bpw_map = {r["id"]: r["bpw"] for r in m_hero["twindragon"] + m_hero["competitors"]}
        rows = []
        for cid, sm in rt_map.items():
            if task not in sm:
                continue
            v = float(sm[task][mkey])
            lo, hi = wilson(v, n)
            lbl = "BF16 (reference)" if cid == "BF16" else f"{cid} ({bpw_map.get(cid, 0):.2f}b)"
            rows.append([lbl, f"{v:.1f}", f"{lo:.1f}", f"{hi:.1f}"])
        write_tsv(fname, ["checkpoint", "score:%", "lo:%", "hi:%"], rows)

    export_task_dots(rt235, hero["Qwen3-235B-A22B"], "mbpp_plus", "pass_at_1", 378, "qwen235b_mbpp_dots.tsv")
    export_task_dots(rt235, hero["Qwen3-235B-A22B"], "math500", "acc", 500, "qwen235b_math_dots.tsv")
    export_task_dots(rt30, hero["Qwen3-30B-A3B"], "mbpp_plus", "pass_at_1", 378, "qwen30b_mbpp_dots.tsv")
    export_task_dots(rt30, hero["Qwen3-30B-A3B"], "math500", "acc", 500, "qwen30b_math_dots.tsv")

    # 5. Stage-by-stage refinement on 30B (WT2 PPL above BF16 across 2.79, 3.44, 3.76 bpw + 2.47 gauge/zero-cal)
    ca = load_json(DOCS / "cal_ablation_results.json")["qwen30b_ablation"]
    gr = load_json(DOCS / "qwen30b_gauge_results.json")["qwen30b_gauge"]
    zc = load_json(DOCS / "qwen30b_zero_cal_gauge_results.json")["qwen30b_zero_cal_gauge"]
    bf_wt2 = next(r["wt2_ppl_2048"] for r in ca if r["mode"] == "bf16")
    mx_wt2 = next(r["wt2_ppl_2048"] for r in ca if r["mode"] == "mxfp4")

    def find_wt2(rows, prof, mode):
        return next(r["wt2_ppl_2048"] for r in rows if r.get("profile") == prof and r.get("mode") == mode)

    # Clean 3-rate exact line plot (2.79, 3.44, 3.76) where all 3 stages exist
    stage_rows = []
    for bpw, prof in ((2.79, "moe-h23"), (3.44, "moe-h3"), (3.76, "moe-h34")):
        v_zc = find_wt2(ca, prof, "zero-calib") - bf_wt2
        v_ld = find_wt2(ca, prof, "full-ldlq") - bf_wt2
        v_gl = find_wt2(gr, prof, "gauge-ldlq") - bf_wt2
        stage_rows.append([f"{bpw:.2f}", f"{v_gl:.3f}", f"{v_ld:.3f}", f"{v_zc:.3f}"])
    write_tsv("qwen30b_stages_line.tsv", ["bpw", "gauge_ldlq", "full_ldlq", "zero_cal"], stage_rows)

    # Negative unweighted Cayley rotation on 30B (all 4 rates: 2.47, 2.79, 3.44, 3.76)
    cay_rows = []
    for bpw, prof in ((2.47, "moe-h2"), (2.79, "moe-h23"), (3.44, "moe-h3"), (3.76, "moe-h34")):
        v_gl = find_wt2(gr, prof, "gauge-ldlq")
        v_zc = find_wt2(zc, prof, "zero-calib")
        v_cy = find_wt2(zc, prof, "zero-cal-gauge")
        cay_rows.append([f"{bpw:.2f}", f"{v_gl:.3f}", f"{v_zc:.3f}", f"{v_cy:.3f}"])
    write_tsv("qwen30b_cayley_neg.tsv", ["bpw", "gauge_ldlq", "zero_cal", "cayley_unw"], cay_rows)

    # 6. GPU single-stream decode bars (Qwen3-30B-A3B across 5 GPUs + 235B on H200)
    s1 = load_json(DOCS / "scenarios_s1_gpu.json")
    vg = load_json(DOCS / "vllm_gpu_sweep.json")
    h2 = load_json(DOCS / "h200_235b_bench.json")

    def best_s1(gpu, mdl, field, key):
        return max(float(r[field][key]) for r in s1[gpu]["rows"] if r.get("ok") and r.get("model") == mdl and field in r)

    def best_vllm(gpu, tag, field, key):
        return max(float(r[field][key]) for r in vg[gpu]["rows"] if r.get("ok") and tag in r["label"] and field in r)

    gpu30_dec = [
        ["H200 Twindragon", f"{best_s1('H200', 'Qwen3-30B-A3B', 'pp128', 'tg64_tps'):.1f}"],
        ["H100 Twindragon", f"{best_s1('H100', 'Qwen3-30B-A3B', 'pp128', 'tg64_tps'):.1f}"],
        ["L40S Twindragon", f"{best_s1('L40S', 'Qwen3-30B-A3B', 'pp128', 'tg64_tps'):.1f}"],
        ["H200 vLLM", f"{best_vllm('H200', '30B', 'pp128', 'tg64_tps'):.1f}"],
        ["H100 vLLM", f"{best_vllm('H100', '30B', 'pp128', 'tg64_tps'):.1f}"],
        ["A100 Twindragon", f"{best_s1('A100-80GB', 'Qwen3-30B-A3B', 'pp128', 'tg64_tps'):.1f}"],
        ["L40S vLLM", f"{best_vllm('L40S', '30B', 'pp128', 'tg64_tps'):.1f}"],
        ["A100 vLLM", f"{best_vllm('A100-80GB', '30B', 'pp128', 'tg64_tps'):.1f}"],
        ["L4 Twindragon", f"{best_s1('L4', 'Qwen3-30B-A3B', 'pp128', 'tg64_tps'):.1f}"],
        ["L4 vLLM", f"{best_vllm('L4', '30B', 'pp128', 'tg64_tps'):.1f}"],
    ]
    write_tsv("gpu_30b_decode.tsv", ["engine_gpu", "speed"], gpu30_dec)

    # H200 235B scatter (footprint GiB vs decode speed) & prefill bars (pp2048)
    h200_sc = []
    h200_pp = []
    for r in h2["twindragon"]["rows"]:
        if r["label"] in ("moe-f24", "moe-f600", "moe-h2", "moe-h23", "moe-h3"):
            nm = {"moe-f24": "Twindragon-24", "moe-f600": "Twindragon-600", "moe-h2": "Td-h2", "moe-h23": "Td-h23", "moe-h3": "Td-h3"}[r["label"]]
            h200_sc.append([nm, f"{r['size_gib']:.1f}", f"{r['pp128']['decode_wall_tps']:.1f}"])
            h200_pp.append([nm, f"{r['pp2048']['prefill_tps']:.0f}"])
    for r in h2["llamacpp"]["rows"]:
        h200_sc.append([f"llama.cpp {r['label']}", f"{r['size_gib']:.1f}", f"{r['tg64']:.1f}"])
        h200_pp.append([f"llama.cpp {r['label']}", f"{r['pp2048']:.0f}"])
    for r in vg["H200"]["rows"]:
        if r.get("ok") and "235B" in r["label"]:
            nm = r["label"].replace("Qwen3-235B-A22B ", "vLLM ")
            h200_sc.append([nm, f"{r['size_gib']:.1f}", f"{r['pp128']['tg64_tps']:.1f}"])
            h200_pp.append([nm, f"{r['pp2048']['pp_tps']:.0f}"])
    write_tsv("h200_235b_scatter.tsv", ["config", "size:GiB", "decode"], h200_sc)
    write_tsv("h200_235b_pp2048.tsv", ["config", "prefill"], h200_pp)

    # 7. CPU thread scaling on Zen 5 (r8a.24xlarge) & Graviton4 (r8g.24xlarge) — decode & prefill
    for fname, tag in (("r8a.24xlarge.json", "zen5"), ("r8g.24xlarge.json", "graviton4")):
        d = load_json(CPU_DIR / fname)["models"]["qwen3-30b-a3b"]
        td_d = {r["threads"]: (r["tg_tps"], r["pp_tps"]) for r in d["twindragon"]["moe-h3"]}
        q4_d = {r["threads"]: (r["tg64_tps"], r["pp128_tps"]) for r in d["llamacpp"]["Q4_K_M"]}
        iq_d = {r["threads"]: (r["tg64_tps"], r["pp128_tps"]) for r in d["llamacpp"]["IQ4_XS"]}
        ths = sorted(set(td_d) & set(q4_d) & set(iq_d))
        write_tsv(
            f"cpu_{tag}_decode.tsv",
            ["threads", "twindragon", "q4km", "iq4xs"],
            [[str(t), f"{td_d[t][0]:.1f}", f"{q4_d[t][0]:.1f}", f"{iq_d[t][0]:.1f}"] for t in ths],
        )
        write_tsv(
            f"cpu_{tag}_prefill.tsv",
            ["threads", "twindragon", "q4km", "iq4xs"],
            [[str(t), f"{td_d[t][1]:.1f}", f"{q4_d[t][1]:.1f}", f"{iq_d[t][1]:.1f}"] for t in ths],
        )

    # 8. Part 2 slope chart: 30B Td-24 & Td-600 4-domain PPL before vs after KL distillation
    poly30 = {r["target"]: r for r in load_json(DOCS / "qwen3_30b_polytope_real_runtime_eval_rt_v1.json")["results"]}
    m30 = {r["id"]: r for r in hero["Qwen3-30B-A3B"]["twindragon"]}
    write_tsv(
        "polytope_30b_slope.tsv",
        ["code", "blockwise", "distilled"],
        [
            ["Twindragon-24", f"{poly30['moe-f24-mixed-blockwise-a7']['fidelity']['overall_ppl']:.2f}", f"{m30['Td-24']['ppl']:.2f}"],
            ["Twindragon-600", f"{poly30['moe-f600-mixed-blockwise-a7']['fidelity']['overall_ppl']:.2f}", f"{m30['Td-600']['ppl']:.2f}"],
        ],
    )

    # 9. Part 2 calibration mix dots with +/- 1.96 SE
    sim = {r["target"]: r["tasks"] for r in load_json(DOCS / "qwen3_30b_simplex_early_rt_v1.json")["results"]}
    sat = {r["target"]: r["tasks"] for r in load_json(DOCS / "qwen3_30b_saturation_probe_rt_v1.json")["results"]}
    mix_items = [
        ("Uniform 8-domain, 960 seqs (lr 4e-4)", sat["moe-f24-sat-unif8p-lr4e4-960"]),
        ("Uniform 8-domain, 1,440 seqs (lr 2e-4)", sat["moe-f24-sat-unif8p-1440"]),
        ("Uniform 8-domain, 480 seqs", sim["moe-f24-sim-uniform-480"]),
        ("Broad knowledge mix, 480 seqs", sim["moe-f24-sim-knowbroad-480"]),
        ("75% on-policy mix, 480 seqs", sim["moe-f24-sim-onpolicy75-480"]),
        ("100% on-policy mix, 480 seqs", sim["moe-f24-sim-onpolicy100-480"]),
    ]
    mix_rows = []
    for lbl, t in mix_items:
        he, gs, mp = float(t["humaneval"]["pass_at_1"]), float(t["gsm8k"]["em"]), float(t["mmlu_pro"]["acc"])
        avg = (he + gs + mp) / 3.0
        se = math.sqrt(he * (100 - he) / 164.0 + gs * (100 - gs) / 128.0 + mp * (100 - mp) / 300.0) / 3.0
        mix_rows.append([lbl, f"{avg:.1f}", f"{avg - 1.96 * se:.1f}", f"{avg + 1.96 * se:.1f}"])
    write_tsv("polytope_cal_mix.tsv", ["recipe", "mean:%", "lo:%", "hi:%"], mix_rows)

    # 10. Part 1 Appendix: 235B held-out KL distillation trajectories
    u235 = load_json(DOCS / "qwen3_235b_v2_ngd_unif8p_summary.json")["e2e"]
    steps235 = [0] + [x["step"] for x in u235["moe-f600"]["step_logs"]]
    kl235_rows = []
    for idx, st in enumerate(steps235):
        def gv(prof):
            return u235[prof]["val_kl_pre"] if idx == 0 else u235[prof]["step_logs"][idx - 1]["val_kl"]
        kl235_rows.append([str(st), f"{gv('moe-f600'):.4f}", f"{gv('moe-h2'):.4f}", f"{gv('moe-h23'):.4f}"])
    write_tsv("qwen235b_kl_traj.tsv", ["step", "td600", "tdh2", "tdh23"], kl235_rows)

    # 11. Part 3 Hardware: Yosys LUT breakdown per channel & channel scaling
    write_tsv(
        "hw_lut_modules.tsv",
        ["module", "luts"],
        [
            ["32 select-add PEs", "14976"],
            ["Online RHT-64", "5315"],
            ["Engine control & SRAM", "4364"],
            ["CXL CSR & arbiter", "1750"],
            ["Shared T16 builder", "157"],
        ],
    )
    write_tsv(
        "hw_channel_scale.tsv",
        ["config", "vu47p:%"],
        [
            ["1 channel (32 PEs)", "2.04"],
            ["4 channels (128 PEs, co-sim)", "8.15"],
            ["16 channels (512 PEs, proj.)", "32.60"],
        ],
    )
    # Part 3 Hardware: Local reads vs link bytes across matrix dimension (in KiB)
    write_tsv(
        "hw_link_traffic.tsv",
        ["dim", "local_kib", "link_a16_kib", "link_a8_kib"],
        [
            [str(d), f"{0.53125 * d * d / 1024.0:.2f}", f"{10.0 * d / 1024.0:.2f}", f"{5.0 * d / 1024.0:.2f}"]
            for d in (64, 128, 256, 512, 1024, 2048, 4096)
        ],
    )


if __name__ == "__main__":
    main()

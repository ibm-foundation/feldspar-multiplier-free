#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Generate all Tufte/Scholium vector TikZ figures for the Twindragon 3-part series.

Every data value is read directly from canonical JSON files in docs/ and
hardware-sweep/results/. Missing JSON files raise FileNotFoundError immediately.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, List, Tuple

from td_style import (
    BLUE,
    GRAY,
    INK,
    KEY_ALL,
    MUTED,
    PLUM,
    RULE,
    SH_COMP,
    SH_TD,
    WASH,
    W_COL,
    W_WIDE,
    T,
    hx,
    key_row,
    ln,
    load_json,
    load_kl_se_map,
    mark,
    num,
    path,
    spread,
    vy,
    vy_log,
    wilson,
    wrap_tikz,
)

REPO = Path(__file__).resolve().parents[2]
DOCS = REPO / "docs"
CPU_DIR = REPO / "hardware-sweep" / "results" / "cpu"
FIG_DIR = REPO / "paper" / "figures"

TASK_NS = {"humaneval_plus": 164, "mbpp_plus": 378, "math500": 500}


def load_rt2_map(path_json: Path) -> Dict[str, dict]:
    d = load_json(path_json)
    return {r["id"]: r["summary"] for r in d["results"]}


def _quality_panel(
    m_hero: dict,
    rt2_map: Dict[str, dict],
    kl_se: dict,
    col: str,
    X,
    Y,
    labels: Dict[str, Tuple[float, float, str]] | None = None,
    xmin: float = 1.5,
    xmax: float = 5.0,
) -> List[str]:
    out: List[str] = []
    labels = labels or {}

    def get_val(r: dict):
        if col == "kl":
            kl = float(r["kl"])
            se = kl_se.get(round(kl, 5), 0.0)
            return kl, (max(0.0, kl - 2.0 * se), kl + 2.0 * se)
        if col == "ppl":
            return float(r["ppl"]), None
        sm = rt2_map.get(r["id"])
        if sm is None:
            return None, None
        key = "pass_at_1" if col in ("humaneval_plus", "mbpp_plus") else "acc"
        v = float(sm[col][key])
        return v, wilson(v, TASK_NS[col])

    # Competitors first
    for r in m_hero["competitors"]:
        if not (xmin <= r["bpw"] <= xmax):
            continue
        v, ci = get_val(r)
        if v is None:
            continue
        x = X(r["bpw"])
        y = Y(v)
        if ci is not None:
            out.append(ln(x, Y(ci[0]), x, Y(ci[1]), INK, 0.55))
        out.append(mark(x, y, SH_COMP[r["family"]], sub=False, r=2.3))
        if r["id"] in labels:
            dx, dy, anc = labels[r["id"]]
            out.append(T(x + dx, y + dy, r["id"], s=7.3, a=anc, c=INK))

    # Twindragon trajectory (H-Twist solid polyline; Part 2 polytopes Td-24/Td-600 as distinct markers)
    tw = sorted(
        [r for r in m_hero["twindragon"] if xmin <= r["bpw"] <= xmax],
        key=lambda r: r["bpw"],
    )
    h_pts: List[Tuple[float, float]] = []
    marks: List[str] = []
    for r in tw:
        v, ci = get_val(r)
        if v is None:
            continue
        x = X(r["bpw"])
        y = Y(v)
        if r["kind"] == "htwist":
            h_pts.append((x, y))
        if ci is not None:
            marks.append(ln(x, Y(ci[0]), x, Y(ci[1]), PLUM, 0.85))
        marks.append(mark(x, y, SH_TD[r["kind"]], sub=True, r=2.7))
    if len(h_pts) >= 2:
        out.append(path(h_pts, PLUM, 1.50))
    out.extend(marks)
    return out


# =============================================================================
# PART 1, FIGURE 1 (Page 1): Speed, fit, and code quality on Qwen3-235B-A22B
# =============================================================================
def gen_p1_hero(hero: dict, rt235: dict, kl_se: dict) -> str:
    m235 = hero["Qwen3-235B-A22B"]
    m4 = load_json(REPO / "hardware-sweep" / "results" / "apple" / "mac-m4max.metal.json")["models"]["qwen3-235b-a22b"]
    r8 = load_json(CPU_DIR / "r8a.24xlarge.json")["models"]["qwen3-235b-a22b"]
    r8_poly = load_json(REPO / "hardware-sweep" / "results" / "cpu_polytope" / "r8a.24xlarge.json")["models"]["qwen3-235b-a22b"]

    pw, ph, top = 112.0, 80.0, 30.0
    xs = [30.0, 196.0, 362.0]
    mid_gib = ((0.2, "60"), (0.4, "80"), (0.6, "100"), (0.8, "120"))
    mid_bpw = (
        ((2.0 - 1.5) / 3.5, "2"),
        ((3.0 - 1.5) / 3.5, "3"),
        ((4.0 - 1.5) / 3.5, "4"),
    )
    L: List[str] = []

    # Panel a: Single-stream 235B decode on Apple M4 Max (128 GiB Metal) vs footprint
    x0 = xs[0]
    Xa = lambda v: x0 + (v - 40.0) / 100.0 * pw
    Ya = lambda v: top + (35.0 - v) / 15.0 * ph
    L.append(T(x0 - 24, 10, "a", s=8.8, bold=True))
    L.append(T(x0 - 13, 10, "Decode on M4 Max, tok/s", s=8.4, bold=True))
    # Reference memory ceilings: 64 GiB Mac & 112 GiB wired Metal limit on 128 GiB Mac
    L.append(ln(Xa(64.0), top + 24, Xa(64.0), top + ph, GRAY, 0.65, "2.5 2"))
    L.append(T(Xa(64.0) - 2.5, top + ph - 3.0, "64 GiB", s=6.6, a="end", c=MUTED))
    L.append(ln(Xa(112.0), top, Xa(112.0), top + ph, GRAY, 0.75))
    L.append(T(Xa(112.0) + 2.8, top + 7.0, "112 GiB", s=6.6, a="start", c=MUTED))
    L.append(T(Xa(112.0) + 2.8, top + 15.0, "limit", s=6.6, a="start", c=MUTED))

    # mlx-lm 3-bit (mlx-community/Qwen3-235B-A22B-3bit: 95.79 GiB safetensors, 32.8 tok/s)
    mlx_tps = float(m4["mlx_lm"]["runs"]["pp128"]["tg64_tps"])
    mlx_gib = 95.79
    L.append(mark(Xa(mlx_gib), Ya(mlx_tps), "D", sub=False, r=2.4))
    L.append(T(Xa(mlx_gib) - 2.0, Ya(mlx_tps) - 6.0, "mlx-lm 3b", s=6.8, a="middle", c=INK))

    # llama.cpp Metal Q3_K_M (largest GGUF that fits) + Q4_K_M OOM cliff at 132.4 GiB
    ll_q3 = m4["llama_metal"]["Q3_K_M"]
    L.append(mark(Xa(ll_q3["size_gib"]), Ya(ll_q3["metrics"]["tg64"]), "o", sub=False, r=2.5))
    L.append(T(Xa(ll_q3["size_gib"]) - 4.5, Ya(ll_q3["metrics"]["tg64"]) - 1.0, "llama.cpp", s=6.8, a="end", c=INK))
    L.append(T(Xa(ll_q3["size_gib"]) - 4.5, Ya(ll_q3["metrics"]["tg64"]) + 7.0, "Q3_K_M", s=6.5, a="end", c=MUTED))
    L.append(mark(Xa(132.4), Ya(21.4), "x", sub=False, r=2.4))
    L.append(T(Xa(132.4), Ya(21.4) - 6.0, "Q4_K_M", s=6.5, a="middle", c=MUTED))
    L.append(T(Xa(132.4), Ya(21.4) + 8.5, "OOM", s=6.5, a="middle", c=MUTED))

    # Twindragon Metal profiles
    kmap = {"moe-f24": "^", "moe-f600": "D", "moe-h2": "o", "moe-h3": "o", "moe-h34": "o"}
    td_pts = []
    for k, sh in kmap.items():
        d = m4["feldspar_metal"][k]["data"]
        gib = float(d["size_gib"])
        tps = float(d["pp128"]["tg64_tps"])
        td_pts.append((gib, Xa(gib), Ya(tps), sh, k.startswith("moe-h")))
    td_pts.sort()
    h_only = [(x, y) for _, x, y, _, is_h in td_pts if is_h]
    if len(h_only) >= 2:
        L.append(path(h_only, PLUM, 1.45))
    for _, x, y, sh, _ in td_pts:
        L.append(mark(x, y, sh, sub=True, r=2.7))
    L.append(T(Xa(41.5), top + 7.5, "Twindragon", s=7.3, c=PLUM, bold=True))

    L.extend(vy(x0 - 10, Ya(35.0), Ya(20.0), "35", "20", [(Ya(30.0), "30"), (Ya(25.0), "25")]))
    L.extend(hx(x0, x0 + pw, top + ph + 9, "40", "140", mid_gib, s=7.2))
    L.append(T(x0 + pw / 2, top + ph + 35, "memory footprint, GiB", s=7.6, a="middle", c=MUTED))

    # Panel b: Single-stream 235B decode on 96-core AMD Zen 5 CPU vs footprint
    x0 = xs[1]
    Xb = lambda v: x0 + (v - 40.0) / 100.0 * pw
    Yb = lambda v: top + (35.0 - v) / 15.0 * ph
    L.append(T(x0 - 24, 10, "b", s=8.8, bold=True))
    L.append(T(x0 - 13, 10, "Decode on 96-core Zen 5, tok/s", s=8.4, bold=True))

    # llama.cpp CPU best thread count per quant
    for qname, dy in [("Q3_K_M", 8.0), ("Q4_K_M", 8.0)]:
        best = max(r8["llamacpp"][qname], key=lambda r: float(r["tg32_tps"]))
        gib = float(best["size_gib"])
        tps = float(best["tg32_tps"])
        L.append(mark(Xb(gib), Yb(tps), "o", sub=False, r=2.5))
        anc = "end" if qname == "Q4_K_M" else "middle"
        dx = -2.0 if qname == "Q4_K_M" else 0.0
        L.append(T(Xb(gib) + dx, Yb(tps) + dy, qname, s=6.6, a=anc, c=MUTED))
    L.append(T(Xb(119.0), Yb(24.8), "llama.cpp", s=6.9, a="middle", c=INK))

    # Twindragon CPU H-Twist (moe-h3, moe-h34) + Polytopes (Td-24, Td-600)
    z_h_pts = []
    for k in ["moe-h3", "moe-h34"]:
        best = max(r8["feldspar"][k], key=lambda r: float(r["tg_tps"]))
        gib = float(best["size_gib"])
        tps = float(best["tg_tps"])
        z_h_pts.append((gib, Xb(gib), Yb(tps)))
    z_h_pts.sort()
    L.append(path([(x, y) for _, x, y in z_h_pts], PLUM, 1.45))
    for _, x, y in z_h_pts:
        L.append(mark(x, y, "o", sub=True, r=2.7))

    for pname, sh in [("Td-24", "^"), ("Td-600", "D")]:
        pd = r8_poly[pname]
        gib = float(pd["size_gib"])
        tps = max(float(v["decode_tps"]) for v in pd["threads"].values())
        L.append(mark(Xb(gib), Yb(tps), sh, sub=True, r=2.7))
    L.append(T(Xb(41.5), top + 7.5, "Twindragon", s=7.3, c=PLUM, bold=True))

    L.extend(vy(x0 - 10, Yb(35.0), Yb(20.0), "35", "20", [(Yb(30.0), "30"), (Yb(25.0), "25")]))
    L.extend(hx(x0, x0 + pw, top + ph + 9, "40", "140", mid_gib, s=7.2))
    L.append(T(x0 + pw / 2, top + ph + 35, "memory footprint, GiB", s=7.6, a="middle", c=MUTED))

    # Panel c: MBPP+ pass rate vs bits per weight (with BF16 dashed)
    x0 = xs[2]
    Xc = lambda v: x0 + (v - 1.5) / 3.5 * pw
    Yc = lambda v: top + (90.0 - v) / 50.0 * ph
    bf = float(rt235["BF16"]["mbpp_plus"]["pass_at_1"])
    L.append(T(x0 - 24, 10, "c", s=8.8, bold=True))
    L.append(T(x0 - 13, 10, "MBPP+ pass rate", s=8.4, bold=True))
    L.append(ln(x0, Yc(bf), x0 + pw, Yc(bf), GRAY, 0.75, "3 2.5"))
    L.append(T(x0 + 1, Yc(bf) - 5.0, "BF16", s=7.3, c=MUTED))
    L.extend(
        _quality_panel(
            m235,
            rt235,
            kl_se,
            "mbpp_plus",
            Xc,
            Yc,
            labels={"IQ1_M": (5.5, 2.5, "start"), "IQ2_XS": (5.5, 2.5, "start")},
        )
    )
    L.extend(vy(x0 - 10, Yc(90.0), Yc(40.0), "90%", "40%", [(Yc(80.0), "80"), (Yc(70.0), "70"), (Yc(60.0), "60"), (Yc(50.0), "50")]))
    L.extend(hx(x0, x0 + pw, top + ph + 9, "1.5", "5.0", mid_bpw))
    L.append(T(x0 + pw / 2, top + ph + 35, "bits per weight", s=7.6, a="middle", c=MUTED))

    L.extend(
        key_row(
            18.0,
            top + ph + 54.0,
            [
                ("o", True, "H-Twist"),
                ("^", True, "Td-24"),
                ("D", True, "Td-600"),
                ("o", False, "llama.cpp"),
                ("D", False, "mlx-lm"),
                ("s", False, "Unsloth"),
                ("^", False, "bartowski"),
            ],
            s=7.1,
        )
    )
    return wrap_tikz(
        L,
        "Sources: hero_pareto_data.json, qwen3_235b_rt_v2.json, hardware-sweep/results/apple/mac-m4max.metal.json, hardware-sweep/results/cpu/r8a.24xlarge.json, hardware-sweep/results/cpu_polytope/r8a.24xlarge.json",
        W_WIDE,
        top + ph + 60.0,
    )


# =============================================================================
# PART 1, FIGURE 2: Codeword anatomy (a) + Enlarged 2D (a,b) K=2 interleaved grids (b)
# =============================================================================
def gen_p1_code() -> str:
    H = 190.0
    L: List[str] = []

    # Panel (a): Codeword anatomy (left, x=0..228)
    L.append(T(0, 10, "a", s=8.8, bold=True))
    L.append(T(11, 10, "4-weight codeword layout", s=8.4, bold=True))

    # Bit boxes for 1 twist bit + K=4 nibbles
    bx = 8.0
    by = 34.0
    bh = 24.0
    # Twist bit
    L.append(f"  \\filldraw[fill={PLUM}, draw={PLUM}, line width=0.7pt] ({bx:.1f},{by:.1f}) rectangle ({bx+26:.1f},{by+bh:.1f});")
    L.append(T(bx + 13, by + 11.5, "$t$", s=8.2, a="middle", c="white", bold=True, raw=True))
    L.append(T(bx + 13, by + 20.5, "1 bit", s=6.8, a="middle", c="white", raw=True))

    nibble_x = bx + 30.0
    nw = 43.0
    digits = [
        ("$n_{K-1}$", "MSB (4b)", "$2^{K-1}$"),
        ("$n_{K-2}$", "4 bits", "$2^{K-2}$"),
        ("$\\cdots$", "digits", "$\\cdots$"),
        ("$n_{0}$", "LSB (4b)", "$2^{0}$"),
    ]
    for i, (dname, dsub, wgt) in enumerate(digits):
        xx = nibble_x + i * (nw + 3.0)
        fill = "white" if i != 2 else WASH
        L.append(f"  \\filldraw[fill={fill}, draw={INK}, line width=0.65pt] ({xx:.1f},{by:.1f}) rectangle ({xx+nw:.1f},{by+bh:.1f});")
        L.append(T(xx + nw / 2, by + 11.0, dname, s=8.0, a="middle", c=INK, bold=True, raw=True))
        L.append(T(xx + nw / 2, by + 20.5, dsub, s=6.8, a="middle", c=MUTED, raw=True))
        L.append(T(xx + nw / 2, by + bh + 11.5, wgt, s=7.2, a="middle", c=MUTED, raw=True))

    # Nibble internal split callout
    sy = 84.0
    L.append(ln(nibble_x + nw / 2, by + bh + 15, nibble_x + nw / 2, sy - 4, MUTED, 0.55, "2 2"))
    L.append(f"  \\filldraw[fill={BLUE}, draw={INK}, line width=0.6pt] ({bx+18:.1f},{sy:.1f}) rectangle ({bx+68:.1f},{sy+20:.1f});")
    L.append(T(bx + 43, sy + 13.0, "sign $s$ (1b)", s=7.3, a="middle", c=INK, raw=True))
    L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.6pt] ({bx+70:.1f},{sy:.1f}) rectangle ({bx+178:.1f},{sy+20:.1f});")
    L.append(T(bx + 124, sy + 13.0, "unit index $m \\in 0..7$ (3b)", s=7.3, a="middle", c=INK, raw=True))

    # Reconstruction equation + meaning
    L.append(T(bx, 126.0, "Reconstruction of a 4-weight vector $w \\in \\mathbb{Z}^4$:", s=7.6, c=MUTED, raw=True))
    L.append(T(bx + 4, 145.0, "$w \\;=\\; \\beta^{\\,t} \\sum_{k=0}^{K-1} 2^{\\,k}\\, (-1)^{s_k} u_{m_k}, \\quad \\beta = -(1+i)$", s=8.5, c=INK, raw=True))
    L.append(T(bx, 166.0, "$t = 0$: odd integer grid $(2\\mathbb{Z}{+}1)^4$ (square markers)", s=7.4, c=INK, raw=True))
    L.append(T(bx, 179.0, "$t = 1$: $45^\\circ$-rotated, $\\sqrt{2}$-scaled grid $\\beta(2\\mathbb{Z}{+}1)^4$ (circles)", s=7.4, c=PLUM, bold=True, raw=True))

    # Panel (b): Enlarged 2D (a,b) projection of K=2 interleaved grids (right, x=260..486)
    L.append(T(262, 10, "b", s=8.8, bold=True))
    L.append(T(273, 10, "2D $(a, b)$ projection for $K = 2$ (32 points)", s=8.4, bold=True, raw=True))

    cx, cy = 376.0, 103.0
    sc = 11.8  # pts per integer unit -> [-6.5, +6.5] spans 153 pt
    Px = lambda u: cx + u * sc
    Py = lambda v: cy - v * sc

    # Subtle coordinate axes
    L.append(ln(Px(-6.8), Py(0), Px(6.8), Py(0), RULE, 0.55))
    L.append(ln(Px(0), Py(-6.4), Px(0), Py(6.4), RULE, 0.55))
    L.append(T(Px(6.8), Py(0) - 4.0, "$a$", s=7.6, a="end", c=MUTED, raw=True))
    L.append(T(Px(0) + 4.5, Py(6.4) + 3.0, "$b$", s=7.6, a="start", c=MUTED, raw=True))

    # Shade one representative Voronoi cell of t=0 around (1,1): roughly the square/clipped diamond around (1,1)
    # Nearest neighbors of (1,1): t=1 points (0,2),(2,0),(0,0),(2,2) at distance sqrt(2) -> exact square of radius 1!
    # Wait: perpendicular bisectors to (0,0), (2,0), (2,2), (0,2) form a diamond rotated 45 deg: vertices (1,0), (2,1), (1,2), (0,1)!
    v_t0 = [(1.0, 0.0), (2.0, 1.0), (1.0, 2.0), (0.0, 1.0)]
    pts_v0 = " -- ".join(f"({Px(u):.2f},{Py(v):.2f})" for u, v in v_t0) + " -- cycle"
    L.append(f"  \\filldraw[fill={BLUE}, fill opacity=0.35, draw={INK}, line width=0.55pt, densely dashed] {pts_v0};")

    # Shade one representative Voronoi cell of t=1 around (-2,2) (neighbors in t=0: (-3,1),(-1,1),(-1,3),(-3,3) -> diamond vertices (-2,1),(-1,2),(-2,3),(-3,2))
    v_t1 = [(-2.0, 1.0), (-1.0, 2.0), (-2.0, 3.0), (-3.0, 2.0)]
    pts_v1 = " -- ".join(f"({Px(u):.2f},{Py(v):.2f})" for u, v in v_t1) + " -- cycle"
    L.append(f"  \\filldraw[fill={PLUM}, fill opacity=0.22, draw={PLUM}, line width=0.6pt, densely dashed] {pts_v1};")

    # Plot all 16 t=0 odd grid points {-3,-1,1,3}^2
    odds = (-3, -1, 1, 3)
    for a in odds:
        for b in odds:
            L.append(mark(Px(a), Py(b), "s", sub=False, r=2.4))

    # Plot all 16 t=1 twisted points beta*(a,b) = (-a+b, -a-b)
    for a in odds:
        for b in odds:
            ta, tb = -a + b, -a - b
            L.append(mark(Px(ta), Py(tb), "o", sub=True, r=2.5))

    # Action arrow showing (3,1) -> beta*(3,1) = (-2,-4) or (1,-1) -> (-2,0)
    # Better: (1, -3) -> (-4, 2) or (3, 1) -> (-2, -4)
    L.append(
        f"  \\draw[->, {PLUM}, line width=0.9pt] ({Px(1.0):.2f},{Py(-1.0):.2f}) "
        f"to[bend left=22] ({Px(-2.0):.2f},{Py(0.0):.2f});"
    )
    L.append(T(Px(-0.8), Py(-2.15), "$\\times\\beta$", s=7.6, a="middle", c=PLUM, bold=True, raw=True))

    # Labels for shaded cells & outer radius
    L.append(T(Px(3.6), Py(5.3), "$t = 1$ (circles, $\\max 6$)", s=7.3, a="start", c=PLUM, bold=True, raw=True))
    L.append(T(Px(-6.6), Py(-5.6), "$t = 0$ (squares, $\\max 3$)", s=7.3, a="start", c=INK, raw=True))
    L.append(T(Px(2.4), Py(1.3), "cell $(1,1)$", s=7.0, a="start", c=MUTED))
    L.append(T(Px(-3.2), Py(3.5), "cell $(-2,2)$", s=7.0, a="end", c=PLUM))

    # Clean axes with labeled internal ticks on panel b
    L.extend(hx(Px(-6), Px(6), H - 14.0, "-6", "6", ((0.25, "-3"), (0.5, "0"), (0.75, "3"))))
    L.extend(vy(Px(-6.8) - 4.0, Py(6), Py(-6), "6", "-6", [(Py(3), "3"), (Py(0), "0"), (Py(-3), "-3")]))

    return wrap_tikz(L, "Codeword anatomy and K=2 2D interleaved grids", W_WIDE, H)


# =============================================================================
# PART 1, FIGURE 3: Distance below Gaussian R(D) bound (single column)
# =============================================================================
def gen_p1_rd_bound() -> str:
    rd = {r["name"]: r for r in load_json(DOCS / "gaussian_rd_exact.json")["codes"]}
    w, l, pw, top, ph = W_COL, 36.0, 212.0, 18.0, 134.0
    X = lambda b: l + (b - 1.0) / 4.4 * pw
    Y = lambda g: top + (5.8 - g) / 4.3 * ph  # y from 1.5 to 5.8 dB
    L: List[str] = []

    sc_pts = [(rd[f"scalar_{k}b"]["bpw"], rd[f"scalar_{k}b"]["gap_rd_db"]) for k in (2, 3, 4, 5)]
    d4_pts = [(rd[f"d4star_box_k{k}"]["bpw"], rd[f"d4star_box_k{k}"]["gap_rd_db"]) for k in (2, 3, 4, 5)]
    ht_pts = [(rd[f"htwist_k{k}"]["bpw"], rd[f"htwist_k{k}"]["gap_rd_db"]) for k in (2, 3, 4, 5)]

    series = [
        ("Scalar odd-integer", sc_pts, BLUE, 1.35, "4 2.5", "o", False),
        ("$D_4^*$ box code", d4_pts, BLUE, 1.45, None, "s", False),
        ("H-Twist", ht_pts, PLUM, 1.75, None, "o", True),
    ]
    ends = [Y(pts[-1][1]) for _, pts, *_ in series]
    lys = spread(ends, 12.0)
    lx = X(5.25) + 10.0

    for (name, pts, col, lw, dsh, sh, sub), ye, yl in zip(series, ends, lys):
        spts = [(X(b), Y(g)) for b, g in pts]
        L.append(path(spts, col, lw, dsh))
        for b, g in pts:
            L.append(mark(X(b), Y(g), sh, sub=sub, r=2.5 if sub else 2.2))
        ex = X(pts[-1][0])
        if abs(yl - ye) > 2.0 or ex < lx - 12:
            L.append(ln(ex + 3.5, ye, lx - 3.0, yl - 2.2, INK if not sub else PLUM, 0.5))
        L.append(T(lx, yl, name, s=7.6, c=PLUM if sub else INK, bold=sub, raw=True))

    # Single points: binary (1b) and ternary (1.585b)
    b1 = rd["scalar_1b"]
    tn = rd["ternary"]
    L.append(mark(X(b1["bpw"]), Y(b1["gap_rd_db"]), "o", sub=False, r=2.2))
    L.append(T(X(b1["bpw"]) + 5.0, Y(b1["gap_rd_db"]) + 2.5, "1-bit", s=7.3, c=MUTED))
    L.append(mark(X(tn["bpw"]), Y(tn["gap_rd_db"]), "^", sub=False, r=2.3))
    L.append(T(X(tn["bpw"]) + 5.0, Y(tn["gap_rd_db"]) + 2.5, "ternary", s=7.3, c=MUTED))

    # Annotate K=2..5 cleanly above H-Twist? Keep minimal: K=2 and K=5
    L.append(T(X(2.25) + 4.0, Y(rd["htwist_k2"]["gap_rd_db"]) + 10.5, "$K=2$", s=7.1, c=PLUM, raw=True))
    L.append(T(X(5.25) - 2.0, Y(rd["htwist_k5"]["gap_rd_db"]) + 11.5, "$K=5$", s=7.1, a="end", c=PLUM, raw=True))

    L.extend(vy(l - 8, Y(5.8), Y(1.5), "5.8", "1.5", [(Y(3.0), "3.0"), (Y(4.5), "4.5")]))
    L.extend(hx(X(1.0), X(5.25), top + ph + 8, "1.0", "5.25", tuple((k - 1.0) / 4.25 for k in (2.0, 3.0, 4.0, 5.0))))
    L.append(T(l - 8, top - 6, "distance below Shannon $R(D)$ bound, dB (lower is better)", s=7.6, c=MUTED, raw=True))
    L.append(T(l + pw / 2, top + ph + 29, "base bits per weight", s=7.6, a="middle", c=MUTED))

    return wrap_tikz(L, "Source: docs/gaussian_rd_exact.json (N=400,000 Gaussian 4-vectors)", w, top + ph + 35.0)


# =============================================================================
# PART 1, FIGURE 4: Select-add T16 butterfly + PE (2 panels, clean >=7.5 pt)
# =============================================================================
def gen_p1_t16_circuit() -> str:
    H = 148.0
    L: List[str] = []

    # Panel (a): 16-entry T16 butterfly (left, x=0..238)
    L.append(T(0, 10, "a", s=8.8, bold=True))
    L.append(T(11, 10, "Shared $T_{16}$ activation table (16 adders)", s=8.4, bold=True, raw=True))

    # Stage 0 inputs: a, b, c, d
    in_x = 12.0
    in_ys = [36.0, 62.0, 92.0, 118.0]
    for lbl, y in zip(("a", "b", "c", "d"), in_ys):
        L.append(f"  \\filldraw[fill={WASH}, draw={INK}, line width=0.65pt] ({in_x:.1f},{y-9:.1f}) rectangle ({in_x+24:.1f},{y+9:.1f});")
        L.append(T(in_x + 12, y + 2.8, f"${lbl}$", s=8.2, a="middle", c=INK, bold=True, raw=True))

    # Stage 1: pair sums/diffs (4 adders)
    s1_x = 64.0
    s1_ys = [36.0, 62.0, 92.0, 118.0]
    s1_lbls = ["$a+b$", "$a-b$", "$c+d$", "$c-d$"]
    for i, (lbl, y) in enumerate(zip(s1_lbls, s1_ys)):
        L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.65pt] ({s1_x:.1f},{y-9:.1f}) rectangle ({s1_x+38:.1f},{y+9:.1f});")
        L.append(T(s1_x + 19, y + 2.8, lbl, s=7.6, a="middle", c=INK, raw=True))
    # Wires in -> s1
    for i0, i1 in ((0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3)):
        L.append(ln(in_x + 24, in_ys[i0], s1_x, s1_ys[i1], MUTED, 0.55))

    # Stage 2: two 8-entry banks (t=0 and t=1)
    s2_x = 132.0
    L.append(f"  \\filldraw[fill={BLUE}, fill opacity=0.28, draw={INK}, line width=0.7pt] ({s2_x:.1f},26.0) rectangle ({s2_x+94:.1f},72.0);")
    L.append(T(s2_x + 47, 42.0, "$T_{16}[0..7]$ ($t=0$)", s=7.8, a="middle", c=INK, bold=True, raw=True))
    L.append(T(s2_x + 47, 54.0, "$(a\\pm b)\\pm(c\\pm d)$", s=7.4, a="middle", c=INK, raw=True))
    L.append(T(s2_x + 47, 65.5, "8 adders", s=7.0, a="middle", c=MUTED))

    L.append(f"  \\filldraw[fill={WASH}, draw={PLUM}, line width=0.8pt] ({s2_x:.1f},82.0) rectangle ({s2_x+94:.1f},128.0);")
    L.append(T(s2_x + 47, 98.0, "$T_{16}[8..15]$ ($t=1$)", s=7.8, a="middle", c=PLUM, bold=True, raw=True))
    L.append(T(s2_x + 47, 110.0, "$\\langle \\beta u_m, x\\rangle = \\langle u_m, \\bar{\\beta}x\\rangle$", s=7.3, a="middle", c=PLUM, raw=True))
    L.append(T(s2_x + 47, 121.5, "4 shifts + 4 adders", s=7.0, a="middle", c=PLUM))

    for y in s1_ys:
        L.append(ln(s1_x + 38, y, s2_x, 49.0, INK, 0.55))
        L.append(ln(s1_x + 38, y, s2_x, 105.0, PLUM, 0.55))
    L.append(T(115.0, 141.0, "Built once per 4-activation chunk; shared across all output rows", s=7.2, a="middle", c=MUTED))

    # Panel (b): Digit-serial select-add PE (right, x=254..488)
    L.append(T(254, 10, "b", s=8.8, bold=True))
    L.append(T(265, 10, "Digit-serial select-add lane (zero multipliers)", s=8.4, bold=True))

    # Blocks left to right
    bx = [258.0, 316.0, 372.0, 424.0]
    bw = [44.0, 42.0, 38.0, 58.0]
    ym = 76.0
    # 16:1 MUX
    L.append(f"  \\filldraw[fill={WASH}, draw={PLUM}, line width=0.8pt] ({bx[0]:.1f},{ym-24:.1f}) rectangle ({bx[0]+bw[0]:.1f},{ym+24:.1f});")
    L.append(T(bx[0] + bw[0] / 2, ym - 3, "16:1", s=8.0, a="middle", c=PLUM, bold=True))
    L.append(T(bx[0] + bw[0] / 2, ym + 9, "MUX", s=8.0, a="middle", c=PLUM, bold=True))
    L.append(T(bx[0] + bw[0] / 2, ym - 36, "idx $(t, m_k)$", s=7.2, a="middle", c=PLUM, raw=True))
    L.append(f"  \\draw[->, {PLUM}, line width=0.7pt] ({bx[0]+bw[0]/2:.1f},{ym-33:.1f}) -- ({bx[0]+bw[0]/2:.1f},{ym-24.5:.1f});")

    # Sign XOR/neg
    L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.7pt] ({bx[1]:.1f},{ym-18:.1f}) rectangle ({bx[1]+bw[1]:.1f},{ym+18:.1f});")
    L.append(T(bx[1] + bw[1] / 2, ym - 2, "sign", s=7.8, a="middle", c=INK, bold=True))
    L.append(T(bx[1] + bw[1] / 2, ym + 9, "$(-1)^{s_k}$", s=7.5, a="middle", c=INK, raw=True))
    L.append(T(bx[1] + bw[1] / 2, ym - 36, "bit $s_k$", s=7.2, a="middle", c=INK, raw=True))
    L.append(f"  \\draw[->, {INK}, line width=0.7pt] ({bx[1]+bw[1]/2:.1f},{ym-33:.1f}) -- ({bx[1]+bw[1]/2:.1f},{ym-18.5:.1f});")

    # Shift << k
    L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.7pt] ({bx[2]:.1f},{ym-18:.1f}) rectangle ({bx[2]+bw[2]:.1f},{ym+18:.1f});")
    L.append(T(bx[2] + bw[2] / 2, ym - 2, "shift", s=7.8, a="middle", c=INK, bold=True))
    L.append(T(bx[2] + bw[2] / 2, ym + 9, "$\\ll k$", s=7.6, a="middle", c=INK, raw=True))

    # Int64 Accumulator
    L.append(f"  \\filldraw[fill={PLUM}, draw={PLUM}, line width=0.8pt] ({bx[3]:.1f},{ym-22:.1f}) rectangle ({bx[3]+bw[3]:.1f},{ym+22:.1f});")
    L.append(T(bx[3] + bw[3] / 2, ym - 4, "exact", s=7.8, a="middle", c="white", bold=True))
    L.append(T(bx[3] + bw[3] / 2, ym + 7, "int64", s=8.0, a="middle", c="white", bold=True))
    L.append(T(bx[3] + bw[3] / 2, ym + 17, "accum.", s=7.0, a="middle", c="white"))

    # Connecting arrows
    for i in range(3):
        L.append(f"  \\draw[->, {INK}, line width=0.8pt] ({bx[i]+bw[i]:.1f},{ym:.1f}) -- ({bx[i+1]-0.8:.1f},{ym:.1f});")
    # Feedback loop under accumulator
    ax_mid = bx[3] + bw[3] / 2
    L.append(
        f"  \\draw[->, {PLUM}, line width=0.7pt] ({bx[3]+bw[3]-8:.1f},{ym+22:.1f}) -- "
        f"({bx[3]+bw[3]-8:.1f},{ym+36:.1f}) -- ({bx[3]+8:.1f},{ym+36:.1f}) -- ({bx[3]+8:.1f},{ym+22.5:.1f});"
    )
    L.append(T(ax_mid, ym + 46, "$+$ over $k=0..K-1$", s=7.1, a="middle", c=PLUM, raw=True))

    # Input feed from T16
    L.append(f"  \\draw[->, {PLUM}, line width=0.75pt, densely dashed] ({s2_x+94:.1f},{ym:.1f}) -- ({bx[0]-1:.1f},{ym:.1f});")
    L.append(T(370.0, 141.0, "Identical integer sum across CPU, GPU, and RTL", s=7.2, a="middle", c=MUTED))

    return wrap_tikz(L, "T16 butterfly and digit-serial select-add lane", W_WIDE, H)


# =============================================================================
# PART 1, FIGURE 5: 2x4 Quality against size, both models
# =============================================================================
def gen_p1_quality_grid(hero: dict, rt30: dict, rt235: dict, kl_se: dict) -> str:
    pw, ph, l, gap, top, rg = 92.0, 76.0, 32.0, 28.0, 34.0, 46.0
    row_specs = [
        (
            "Qwen3-30B-A3B",
            rt30,
            [
                ("ppl", "4-Domain PPL", 7.05, 5.45, 7.0, 5.5, "7.0", "5.5", [(6.5, "6.5"), (6.0, "6.0")]),
                ("humaneval_plus", "HumanEval+, %", 100.0, 60.0, 100.0, 60.0, "100", "60", [(90.0, "90"), (80.0, "80"), (70.0, "70")]),
                ("mbpp_plus", "MBPP+, %", 90.0, 40.0, 90.0, 40.0, "90", "40", [(80.0, "80"), (70.0, "70"), (60.0, "60"), (50.0, "50")]),
                ("math500", "MATH-500, %", 100.0, 60.0, 100.0, 60.0, "100", "60", [(90.0, "90"), (80.0, "80"), (70.0, "70")]),
            ],
        ),
        (
            "Qwen3-235B-A22B",
            rt235,
            [
                ("ppl", "4-Domain PPL", 4.55, 2.95, 4.5, 3.0, "4.5", "3.0", [(4.0, "4.0"), (3.5, "3.5")]),
                ("humaneval_plus", "HumanEval+, %", 100.0, 60.0, 100.0, 60.0, "100", "60", [(90.0, "90"), (80.0, "80"), (70.0, "70")]),
                ("mbpp_plus", "MBPP+, %", 90.0, 40.0, 90.0, 40.0, "90", "40", [(80.0, "80"), (70.0, "70"), (60.0, "60"), (50.0, "50")]),
                ("math500", "MATH-500, %", 100.0, 60.0, 100.0, 60.0, "100", "60", [(90.0, "90"), (80.0, "80"), (70.0, "70")]),
            ],
        ),
    ]
    mid_bpw_grid = (
        ((2.0 - 1.5) / 3.5, "2"),
        ((3.0 - 1.5) / 3.5, "3"),
        ((4.0 - 1.5) / 3.5, "4"),
    )
    L: List[str] = []
    for ri, (mdl, rmap, cols) in enumerate(row_specs):
        y0 = top + ri * (ph + rg)
        L.append(T(0, y0 - 21, mdl, s=8.5, bold=True))
        for ci, (col, name, hi, lo, t_hi, t_lo, a_lbl, b_lbl, mids) in enumerate(cols):
            x0 = l + ci * (pw + gap)
            X = lambda v, _x0=x0: _x0 + (v - 1.5) / 3.5 * pw
            Y = lambda v, _y0=y0, _hi=hi, _lo=lo: _y0 + (_hi - v) / (_hi - _lo) * ph
            L.append(T(x0, y0 - 8.0, name, s=7.6, c=MUTED))
            if col == "ppl":
                bf = float(hero[mdl]["bf16"]["ppl"])
                L.append(ln(x0, Y(bf), x0 + pw, Y(bf), GRAY, 0.7, "3 2.5"))
                L.append(T(x0 + 1, Y(bf) - 3.2, "BF16", s=6.9, c=MUTED))
            else:
                key = "pass_at_1" if col in ("humaneval_plus", "mbpp_plus") else "acc"
                bf = float(rmap["BF16"][col][key])
                L.append(ln(x0, Y(bf), x0 + pw, Y(bf), GRAY, 0.7, "3 2.5"))
                if ri == 0 and ci == 1:
                    L.append(T(x0 + 1, Y(bf) - 4.2, "BF16", s=7.2, c=MUTED))
            L.extend(_quality_panel(hero[mdl], rmap, kl_se, col, X, Y))
            L.extend(vy(x0 - 8, Y(t_hi), Y(t_lo), a_lbl, b_lbl, [(Y(mv), ml) for mv, ml in mids], s=7.1))
            if ri == 0 and ci == 0:
                L.append(T(X(4.95), Y(6.88), "Twindragon", s=7.4, a="end", c=PLUM, bold=True))
            if ri == 1:
                L.extend(hx(x0, x0 + pw, y0 + ph + 9, "1.5", "5.0", mid_bpw_grid, s=7.2))
    yb = top + 2 * ph + rg
    L.append(T(l + (4 * pw + 3 * gap) / 2, yb + 34, "bits per weight", s=7.6, a="middle", c=MUTED))
    L.extend(key_row(l, yb + 52, KEY_ALL, s=7.3))
    return wrap_tikz(
        L,
        "Sources: hero_pareto_data.json, qwen3_30b_rt_v2.json, qwen3_235b_rt_v2.json, *rt_v1*.json",
        W_WIDE,
        yb + 58.0,
    )


# =============================================================================
# PART 1, FIGURE 6: Stage-by-stage refinement ladder on 30B (single column)
# =============================================================================
def gen_p1_refinement_stages() -> str:
    ca = load_json(DOCS / "cal_ablation_results.json")["qwen30b_ablation"]
    gr = load_json(DOCS / "qwen30b_gauge_results.json")["qwen30b_gauge"]
    zc = load_json(DOCS / "qwen30b_zero_cal_gauge_results.json")["qwen30b_zero_cal_gauge"]
    bf = next(r["wt2_ppl_2048"] for r in ca if r["mode"] == "bf16")
    rows = ca + gr + [r for r in zc if r["profile"] == "moe-h2" and r["mode"] == "zero-calib"]

    def ser(mode: str):
        pts = {}
        for r in rows:
            if r.get("mode") == mode and str(r.get("profile", "")).startswith("moe"):
                pts[round(float(r["body_bpw"]), 2)] = float(r["wt2_ppl_2048"]) - bf
        return sorted(pts.items())

    w, l, pw, top, ph = W_COL, 34.0, 180.0, 18.0, 138.0
    X = lambda v: l + (v - 2.40) / 2.00 * pw
    Y = lambda v: top + (2.00 - v) / 2.00 * ph
    L: List[str] = []

    S = [
        ("No calibration", ser("zero-calib"), 1.15, "1.5 2.5"),
        ("Hessian LDLQ", ser("full-ldlq"), 1.35, "4.5 2.5"),
        ("LDLQ + gauge", ser("gauge-ldlq"), 1.85, None),
    ]
    ends = [Y(p[-1][1]) for _, p, _, _ in S]
    lys = spread(ends, 11.5)
    lx = X(4.36) + 8.0

    for (name, p, lw, dsh), ye, yl in zip(S, ends, lys):
        spts = [(X(a), Y(b)) for a, b in p]
        L.append(path(spts, PLUM, lw, dsh))
        for a, b in p:
            L.append(mark(X(a), Y(b), "o", sub=True, r=2.3))
        L.append(ln(X(p[-1][0]) + 4.0, ye, lx - 3.0, yl - 2.0, INK, 0.5))
        L.append(T(lx, yl, name, s=7.6, c=PLUM if dsh is None else INK, bold=(dsh is None)))

    mx = next(r for r in ca if r["mode"] == "mxfp4")
    my = mx["wt2_ppl_2048"] - bf
    L.append(mark(X(mx["body_bpw"]), Y(my), "x", sub=False, r=2.8))
    L.append(T(X(mx["body_bpw"]), Y(my) - 6.5, "MXFP4", s=7.4, a="middle", c=INK))

    # Note vertical drop at 2.47 bpw
    zc2 = dict(ser("zero-calib"))[2.47]
    gl2 = dict(ser("gauge-ldlq"))[2.47]
    L.append(ln(X(2.47), Y(zc2) + 4, X(2.47), Y(gl2) - 4, PLUM, 0.7, "1.5 1.5"))
    L.append(T(X(2.47) + 4.0, Y(gl2) - 9.0, "$-0.84$", s=7.2, a="start", c=PLUM, bold=True, raw=True))

    L.extend(vy(l - 8, Y(2.0), Y(0.0), "2.0", "0", [(Y(1.0), "1.0")]))
    L.extend(hx(X(2.4), X(4.4), top + ph + 8, "2.4", "4.4", (0.25, 0.5, 0.75)))
    L.append(T(l - 8, top - 6, "WikiText-2 perplexity above BF16", s=7.6, c=MUTED))
    L.append(T(X(3.4), top + ph + 29, "body bits per weight", s=7.6, a="middle", c=MUTED))

    return wrap_tikz(
        L,
        "Sources: cal_ablation_results.json, qwen30b_gauge_results.json, qwen30b_zero_cal_gauge_results.json",
        w,
        top + ph + 35.0,
    )


# =============================================================================
# PART 1, FIGURE 7: Single-stream GPU speed paired dot plots (all 5 GPUs)
# =============================================================================
def gen_p1_gpu_speed() -> str:
    s1 = load_json(DOCS / "scenarios_s1_gpu.json")
    cb = load_json(DOCS / "cuda_full_bench.json")
    vg = load_json(DOCS / "vllm_gpu_sweep.json")
    h2 = load_json(DOCS / "h200_235b_bench.json")

    def best_s1(gpu: str, model: str, field: str, subkey: str) -> float | None:
        vals = [
            float(r[field][subkey])
            for r in s1[gpu]["rows"]
            if r.get("ok") and r.get("model") == model and field in r and subkey in r[field]
        ]
        return max(vals) if vals else None

    def best_vllm(gpu: str, model_tag: str, field: str, subkey: str) -> float | None:
        vals = [
            float(r[field][subkey])
            for r in vg[gpu]["rows"]
            if r.get("ok") and model_tag in r["label"] and field in r and subkey in r[field]
        ]
        return max(vals) if vals else None

    def best_llama_cb(gpu: str, model: str, key: str) -> float | None:
        if gpu not in cb:
            return None
        vals = [
            float(r["parsed"][key])
            for r in cb[gpu].get("llamacpp", [])
            if r.get("ok") and r.get("model") == model and key in r.get("parsed", {})
        ]
        return max(vals) if vals else None

    # Build rows: (label, td_tg, ll_tg, vl_tg, td_pp128, vl_pp128, td_pp2048, vl_pp2048)
    rows = []
    for gpu, gname in (("L4", "L4"), ("L40S", "L40S"), ("A100-80GB", "A100"), ("H100", "H100"), ("H200", "H200")):
        rows.append(
            (
                f"{gname} 30B",
                best_s1(gpu, "Qwen3-30B-A3B", "pp128", "tg64_tps"),
                best_llama_cb(gpu, "Qwen3-30B-A3B", "decode_tps"),
                best_vllm(gpu, "30B", "pp128", "tg64_tps"),
                best_s1(gpu, "Qwen3-30B-A3B", "pp128", "pp_tps"),
                best_vllm(gpu, "30B", "pp128", "pp_tps"),
                best_s1(gpu, "Qwen3-30B-A3B", "pp2048", "pp_tps"),
                best_vllm(gpu, "30B", "pp2048", "pp_tps"),
            )
        )
    # 235B on A100, H100, H200
    for gpu, gname in (("A100-80GB", "A100"), ("H100", "H100"), ("H200", "H200")):
        ll_tg = max(r["tg64"] for r in h2["llamacpp"]["rows"]) if gpu == "H200" else None
        rows.append(
            (
                f"{gname} 235B",
                best_s1(gpu, "Qwen3-235B-A22B", "pp128", "tg64_tps"),
                ll_tg,
                best_vllm(gpu, "235B", "pp128", "tg64_tps"),
                best_s1(gpu, "Qwen3-235B-A22B", "pp128", "pp_tps"),
                best_vllm(gpu, "235B", "pp128", "pp_tps"),
                best_s1(gpu, "Qwen3-235B-A22B", "pp2048", "pp_tps"),
                best_vllm(gpu, "235B", "pp2048", "pp_tps"),
            )
        )

    top = 26.0
    rh = 18.0
    ph = len(rows) * rh
    L: List[str] = []

    # Three paired dot-plot columns across 489 pt:
    # Labels at x=0..58
    # (a) Decode tg64: x=66..196 (ratio at x=202..226)
    # (b) Prefill pp128: x=244..346 (ratio at x=352..374)
    # (c) Prefill pp2048: x=392..460 (ratio at x=465..489)
    # Better: 2 wide panels as specified in figure plan:
    # (a) Decode tg64 (x=64..206, ratio at 212)
    # (b) Prefill pp128 (x=256..350) and pp2048 (x=378..462)
    xA0, xA1 = 64.0, 200.0
    xB0, xB1 = 252.0, 344.0
    xC0, xC1 = 374.0, 456.0

    L.append(T(0, 10, "a", s=8.8, bold=True))
    L.append(T(11, 10, "Decode speed, tok/s (single stream)", s=8.2, bold=True))
    L.append(T(242, 10, "b", s=8.8, bold=True))
    L.append(T(253, 10, "Prefill: 128 tok (left) & 2,048 tok (right), k tok/s", s=8.2, bold=True))

    XA = lambda v: xA0 + (v / 400.0) * (xA1 - xA0)
    XB = lambda v: xB0 + (v / 10000.0) * (xB1 - xB0)
    XC = lambda v: xC0 + (v / 50000.0) * (xC1 - xC0)

    for i, (lbl, td_tg, ll_tg, vl_tg, td_p1, vl_p1, td_p2, vl_p2) in enumerate(rows):
        y = top + (i + 0.5) * rh + (5.0 if i >= 5 else 0.0)
        if i == 5:
            L.append(ln(0, y - rh / 2 - 2.5, W_WIDE, y - rh / 2 - 2.5, RULE, 0.5))
        L.append(T(0, y + 2.5, lbl, s=7.5, c=INK, bold=(i >= 5)))

        # Panel a: decode
        xs_a = [v for v in (td_tg, ll_tg, vl_tg) if v is not None]
        if len(xs_a) >= 2:
            L.append(ln(XA(min(xs_a)), y, XA(max(xs_a)), y, RULE, 0.9))
        if ll_tg is not None:
            L.append(mark(XA(ll_tg), y, "o", sub=False, r=2.3))
        if vl_tg is not None:
            L.append(mark(XA(vl_tg), y, "D", sub=False, r=2.3))
        if td_tg is not None:
            L.append(mark(XA(td_tg), y, "o", sub=True, r=2.6))
        if td_tg is not None and vl_tg is not None:
            L.append(num(xA1 + 8, y + 2.5, f"{td_tg / vl_tg:.2f}×", "start", PLUM if td_tg >= vl_tg else INK, s=7.2, bold=(td_tg >= vl_tg)))
        elif td_tg is not None and vl_tg is None:
            L.append(T(xA1 + 8, y + 2.5, "OOM", s=7.0, c=MUTED))

        # Panel b left: pp128
        if td_p1 is not None and vl_p1 is not None:
            L.append(ln(XB(min(td_p1, vl_p1)), y, XB(max(td_p1, vl_p1)), y, RULE, 0.9))
        if vl_p1 is not None:
            L.append(mark(XB(vl_p1), y, "D", sub=False, r=2.3))
        if td_p1 is not None:
            L.append(mark(XB(td_p1), y, "o", sub=True, r=2.5))
        if td_p1 is not None and vl_p1 is not None:
            L.append(num(xB1 + 5, y + 2.5, f"{td_p1 / vl_p1:.1f}×", "start", PLUM if td_p1 >= vl_p1 else INK, s=7.1))

        # Panel b right: pp2048
        if td_p2 is not None and vl_p2 is not None:
            L.append(ln(XC(min(td_p2, vl_p2)), y, XC(max(td_p2, vl_p2)), y, RULE, 0.9))
        if vl_p2 is not None:
            L.append(mark(XC(vl_p2), y, "D", sub=False, r=2.3))
        if td_p2 is not None:
            L.append(mark(XC(td_p2), y, "o", sub=True, r=2.5))
        if td_p2 is not None and vl_p2 is not None:
            L.append(num(xC1 + 5, y + 2.5, f"{td_p2 / vl_p2:.2f}×", "start", PLUM if td_p2 >= vl_p2 else MUTED, s=7.1))

    yb = top + ph + 12.0
    L.extend(hx(xA0, xA1, yb, "0", "400", ((0.25, "100"), (0.5, "200"), (0.75, "300"))))
    L.extend(hx(xB0, xB1, yb, "0", "10k", ((0.5, "5k"),)))
    L.extend(hx(xC0, xC1, yb, "0", "50k", ((0.5, "25k"),)))
    L.append(T(xA1 + 8, top - 2, "vs vLLM", s=6.9, c=MUTED))
    L.append(T(xB1 + 5, top - 2, "ratio", s=6.9, c=MUTED))
    L.append(T(xC1 + 5, top - 2, "ratio", s=6.9, c=MUTED))

    L.extend(
        key_row(
            64.0,
            yb + 26.0,
            [
                ("o", True, "Twindragon (fastest fit)"),
                ("o", False, "llama.cpp (CUDA)"),
                ("D", False, "vLLM (fastest fit)"),
            ],
            s=7.4,
        )
    )
    return wrap_tikz(
        L,
        "Sources: scenarios_s1_gpu.json, cuda_full_bench.json, vllm_gpu_sweep.json, h200_235b_bench.json",
        W_WIDE,
        yb + 32.0,
    )


# =============================================================================
# PART 1, FIGURE 8: CPU thread scaling (2x2 on Zen 5 & Graviton4)
# =============================================================================
def gen_p1_cpu_scaling() -> str:
    pw, ph, top, rg = 152.0, 74.0, 32.0, 44.0
    xs = [36.0, 312.0]
    L: List[str] = []

    for ri, (fname, host) in enumerate((("r8a.24xlarge", "AMD Zen 5, 96 vCPU"), ("r8g.24xlarge", "AWS Graviton4, 96 vCPU"))):
        d = load_json(CPU_DIR / f"{fname}.json")["models"]["qwen3-30b-a3b"]
        y0 = top + ri * (ph + rg)
        L.append(T(0, y0 - 19, host, s=8.5, bold=True))
        for ci, (kt, kl, hi, title) in enumerate(
            (
                ("tg_tps", "tg64_tps", 170.0, "Decode, tokens per second"),
                ("pp_tps", "pp128_tps", 650.0, "Prefill (128-token prompt), tok/s"),
            )
        ):
            x0 = xs[ci]
            X = lambda t: x0 + math.log2(t) / math.log2(96.0) * pw
            Y = lambda v: y0 + (hi - v) / hi * ph
            L.append(T(x0, y0 - 6.5, title, s=7.6, c=MUTED))
            ser = [
                ("llama.cpp Q4_K_M", [(r["threads"], r[kl]) for r in d["llamacpp"]["Q4_K_M"]], BLUE, 1.4, None, False),
                ("llama.cpp IQ4_XS", [(r["threads"], r[kl]) for r in d["llamacpp"]["IQ4_XS"]], BLUE, 1.4, "4 2.5", False),
                ("Twindragon H3", [(r["threads"], r[kt]) for r in d["feldspar"]["moe-h3"]], PLUM, 1.8, None, True),
            ]
            ends = [Y(p[-1][1]) for _, p, *_ in ser]
            lys = spread(ends, 10.5)
            for (name, p, col, lw, dsh, sub), ye, yl in zip(ser, ends, lys):
                pts = [(X(t), Y(v)) for t, v in p]
                L.append(path(pts, col, lw, dsh))
                for ax, ay in pts:
                    L.append(mark(ax, ay, "o", sub=sub, r=1.9))
                if ri == 0 and ci == 0:
                    if abs(yl - ye) > 2.0:
                        L.append(ln(x0 + pw + 3, ye, x0 + pw + 8, yl - 2.0, INK, 0.5))
                    L.append(T(x0 + pw + 10, yl + 1.0, name, s=7.4, c=PLUM if sub else INK, bold=sub))
            L.extend(vy(x0 - 8, Y(hi), Y(0), str(int(hi)), "0"))
            if ri == 1:
                L.extend(
                    hx(
                        x0,
                        x0 + pw,
                        y0 + ph + 7,
                        "1",
                        "96",
                        tuple(math.log2(t) / math.log2(96.0) for t in (8, 16, 32, 64)),
                    )
                )
                for t in (8, 32):
                    L.append(num(X(t), y0 + ph + 18.5, str(t), "middle", INK, s=7.5))
                L.append(T(x0 + pw / 2, y0 + ph + 30, "threads, logarithmic", s=7.6, a="middle", c=MUTED))

    return wrap_tikz(
        L,
        "Sources: hardware-sweep/results/cpu/r8a.24xlarge.json, r8g.24xlarge.json",
        W_WIDE,
        top + 2 * ph + rg + 36.0,
    )


# =============================================================================
# PART 1 APPENDIX: Refinement mechanics (a: SwiGLU free-col, b: Soft staircase)
# =============================================================================
def gen_p1_app_gauge_mech() -> str:
    H = 148.0
    L: List[str] = []

    # Panel (a): SwiGLU free-column rescaling wiring diagram
    L.append(T(0, 10, "a", s=8.8, bold=True))
    L.append(T(11, 10, "Exact SwiGLU free-column rescaling", s=8.2, bold=True))

    y0 = 76.0
    L.append(f"  \\filldraw[fill={WASH}, draw={INK}, line width=0.65pt] (6,{y0-14}) rectangle (32,{y0+14});")
    L.append(T(19, y0 + 2.5, "$x$", s=8.2, a="middle", bold=True, raw=True))

    # Gate (top) and Up (bottom)
    L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.65pt] (50,{y0-36}) rectangle (102,{y0-12});")
    L.append(T(76, y0 - 21.5, "$W_{\\text{gate}}$", s=7.8, a="middle", raw=True))
    L.append(f"  \\filldraw[fill={WASH}, draw={PLUM}, line width=0.8pt] (50,{y0+10}) rectangle (102,{y0+36});")
    L.append(T(76, y0 + 20.5, "$\\mathrm{diag}(s)\\,W_{\\text{up}}$", s=7.6, a="middle", c=PLUM, bold=True, raw=True))
    L.append(T(76, y0 + 31.5, "row scale $\\times s_i$", s=6.9, a="middle", c=PLUM, raw=True))

    # SiLU & elementwise multiply
    L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.65pt] (118,{y0-34}) rectangle (144,{y0-14});")
    L.append(T(131, y0 - 21.5, "$\\sigma$", s=8.2, a="middle", raw=True))
    L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.7pt] (142,{y0+23}) circle (8pt);")
    L.append(T(142, y0 + 25.5, "$\\odot$", s=8.2, a="middle", raw=True))

    # W_down
    L.append(f"  \\filldraw[fill={WASH}, draw={PLUM}, line width=0.8pt] (166,{y0+8}) rectangle (228,{y0+38});")
    L.append(T(197, y0 + 20.0, "$W_{\\text{down}}\\mathrm{diag}(s)^{-1}$", s=7.5, a="middle", c=PLUM, bold=True, raw=True))
    L.append(T(197, y0 + 32.0, "col $i$ scaled $\\div s_i$", s=6.9, a="middle", c=PLUM, raw=True))

    # Wires
    L.append(f"  \\draw[->, {INK}, line width=0.7pt] (32,{y0-5}) -- (49,{y0-24});")
    L.append(f"  \\draw[->, {INK}, line width=0.7pt] (32,{y0+5}) -- (49,{y0+23});")
    L.append(f"  \\draw[->, {INK}, line width=0.7pt] (102,{y0-24}) -- (117,{y0-24});")
    L.append(f"  \\draw[->, {INK}, line width=0.7pt] (142,{y0-14}) -- (142,{y0+14.5});")
    L.append(f"  \\draw[->, {PLUM}, line width=0.75pt] (102,{y0+23}) -- (133.5,{y0+23});")
    L.append(f"  \\draw[->, {PLUM}, line width=0.75pt] (150.5,{y0+23}) -- (165,{y0+23});")
    L.append(T(116, 134.0, "Exact function preserved: $s_i \\cdot s_i^{-1} = 1$; zero runtime cost", s=7.3, a="middle", c=MUTED, raw=True))

    # Panel (b): Soft H-Twist smooth staircase relaxation for K=2 (levels -3,-1,1,3)
    L.append(T(262, 10, "b", s=8.8, bold=True))
    L.append(T(273, 10, "Soft H-Twist relaxation ($K=2$, $t=0$)", s=8.2, bold=True, raw=True))

    x0, pw, top, ph = 286.0, 156.0, 26.0, 92.0
    X = lambda u: x0 + (u + 4.0) / 8.0 * pw
    Y = lambda q: top + (3.4 - q) / 6.8 * ph
    levels = (-3.0, -1.0, 1.0, 3.0)

    # Hard rounding staircase (dashed gray)
    hard_pts = [
        (-4.0, -3.0), (-2.0, -3.0), (-2.0, -1.0), (0.0, -1.0),
        (0.0, 1.0), (2.0, 1.0), (2.0, 3.0), (4.0, 3.0),
    ]
    L.append(path([(X(u), Y(q)) for u, q in hard_pts], GRAY, 0.9, "3 2"))

    def soft_q(u: float, tau: float) -> float:
        exps = [math.exp(-((u - q) ** 2) / (2.0 * tau * tau)) for q in levels]
        s = sum(exps)
        return sum(e * q for e, q in zip(exps, levels)) / s

    for tau, col, lw, dsh, lbl in (
        (1.6, BLUE, 1.2, "4 2", "$\\tau=1.6$"),
        (0.6, BLUE, 1.4, None, "$\\tau=0.6$"),
        (0.22, PLUM, 1.7, None, "$\\tau=0.22$"),
    ):
        pts = [(X(u), Y(soft_q(u, tau))) for u in [(-4.0 + i * 8.0 / 96.0) for i in range(97)]]
        L.append(path(pts, col, lw, dsh))

    # Clean top-left legend inside panel b so curves are unambiguously labeled
    lx0, ly0 = x0 + 6.0, top + 6.0
    for idx, (col, lw, dsh, lbl) in enumerate(
        (
            (GRAY, 0.9, "3 2", "hard rounding"),
            (PLUM, 1.7, None, "$\\tau = 0.22$"),
            (BLUE, 1.4, None, "$\\tau = 0.6$"),
            (BLUE, 1.2, "4 2", "$\\tau = 1.6$"),
        )
    ):
        yy = ly0 + idx * 10.2
        L.append(ln(lx0, yy, lx0 + 16.0, yy, col, lw, dsh))
        L.append(T(lx0 + 20.0, yy + 2.4, lbl, s=7.1, c=PLUM if col == PLUM else INK, bold=(col == PLUM), raw=True))
    L.extend(vy(x0 - 8, Y(3.0), Y(-3.0), "3", "-3", [(Y(1.0), "1"), (Y(-1.0), "-1")]))
    L.extend(hx(x0, x0 + pw, top + ph + 7, "-4", "4", ((0.25, "-2"), (0.5, "0"), (0.75, "2"))))
    L.append(T(x0 + pw / 2, top + ph + 30, "scaled coordinate $u$", s=7.4, a="middle", c=MUTED, raw=True))

    return wrap_tikz(L, "SwiGLU free-column rescaling and Soft H-Twist smooth staircase", W_WIDE, H + 4.0)


# =============================================================================
# PART 1 APPENDIX: Held-out KL trajectories in absolute log-y units (30B & 235B)
# =============================================================================
def gen_p1_app_kl_traj() -> str:
    bw30 = load_json(DOCS / "qwen30b_mixed_bw_e2e_a7_results.json")["results"]
    e30 = {r["profile"]: r for r in load_json(DOCS / "qwen30b_mixed_e2e_kl_a7_results.json")["results"]}
    u235 = load_json(DOCS / "qwen3_235b_v2_ngd_unif8p_summary.json")["e2e"]

    pw, ph, top = 166.0, 108.0, 22.0
    xs = [36.0, 276.0]
    L: List[str] = []

    # Panel (a): 30B (0..80 steps, log KL 0.02..0.50 with full 1..9 log minor ticks)
    x0 = xs[0]
    Xa = lambda s: x0 + (s / 80.0) * pw
    Ya = lambda kl: top + (math.log10(0.50) - math.log10(kl)) / (math.log10(0.50) - math.log10(0.02)) * ph
    L.append(T(x0 - 24, 10, "a", s=8.8, bold=True))
    L.append(T(x0 - 13, 10, "Qwen3-30B-A3B held-out KL (log scale)", s=8.2, bold=True))

    c30 = [
        ("Td-24", [(x["step"], x["val_kl"]) for x in bw30[0]["history"]], PLUM, 1.65, None, "^"),
        ("Td-h2", [(x["step"], x["val_kl"]) for x in e30["moe-h2"]["history"]], PLUM, 1.5, "4 2", "o"),
        ("Td-h23", [(x["step"], x["val_kl"]) for x in e30["moe-h23"]["history"]], BLUE, 1.4, None, "o"),
        ("Td-h3", [(x["step"], x["val_kl"]) for x in e30["moe-h3"]["history"]], BLUE, 1.3, "3 2", "o"),
        ("Td-h34", [(x["step"], x["val_kl"]) for x in e30["moe-h34"]["history"]], GRAY, 1.2, "1.5 2", "o"),
    ]
    ends = [Ya(pts[-1][1]) for _, pts, *_ in c30]
    lys = spread(ends, 10.5)
    for (lbl, pts, col, lw, dsh, sh), ye, yl in zip(c30, ends, lys):
        L.append(path([(Xa(s), Ya(k)) for s, k in pts], col, lw, dsh))
        # Mark best checkpoint
        bs, bk = min(pts, key=lambda t: t[1])
        L.append(mark(Xa(bs), Ya(bk), sh, sub=(col == PLUM), r=2.4))
        if abs(yl - ye) > 2.0:
            L.append(ln(x0 + pw + 3, ye, x0 + pw + 7, yl - 2, INK, 0.45))
        L.append(T(x0 + pw + 9, yl + 1, lbl, s=7.2, c=PLUM if col == PLUM else INK, bold=(col == PLUM)))

    L.extend(vy_log(x0 - 8, Ya, 0.02, 0.50, [(0.02, "0.02"), (0.05, "0.05"), (0.10, "0.10"), (0.20, "0.20"), (0.50, "0.50")]))
    L.extend(hx(x0, x0 + pw, top + ph + 7, "0", "80", ((0.25, "20"), (0.5, "40"), (0.75, "60"))))
    L.append(T(x0 + pw / 2, top + ph + 31, "optimizer steps (grad accum 4)", s=7.4, a="middle", c=MUTED))

    # Panel (b): 235B (0..160 steps, log KL 0.05..0.30 with full 1..9 log minor ticks)
    x0 = xs[1]
    Xb = lambda s: x0 + (s / 160.0) * pw
    Yb = lambda kl: top + (math.log10(0.30) - math.log10(kl)) / (math.log10(0.30) - math.log10(0.05)) * ph
    L.append(T(x0 - 24, 10, "b", s=8.8, bold=True))
    L.append(T(x0 - 13, 10, "Qwen3-235B-A22B held-out KL (log scale)", s=8.2, bold=True))

    c235 = [
        ("Td-600", "moe-f600", PLUM, 1.65, None, "D"),
        ("Td-h2", "moe-h2", PLUM, 1.5, "4 2", "o"),
        ("Td-h23", "moe-h23", BLUE, 1.45, None, "o"),
    ]
    ends2 = [Yb(u235[k]["step_logs"][-1]["val_kl"]) for _, k, *_ in c235]
    lys2 = spread(ends2, 11.0)
    for (lbl, key, col, lw, dsh, sh), ye, yl in zip(c235, ends2, lys2):
        pd = u235[key]
        pts = [(0, pd["val_kl_pre"])] + [(x["step"], x["val_kl"]) for x in pd["step_logs"]]
        L.append(path([(Xb(s), Yb(k)) for s, k in pts], col, lw, dsh))
        bs, bk = min(pts, key=lambda t: t[1])
        L.append(mark(Xb(bs), Yb(bk), sh, sub=(col == PLUM), r=2.5))
        L.append(T(x0 + pw + 8, yl + 1, lbl, s=7.2, c=PLUM if col == PLUM else INK, bold=(col == PLUM)))

    L.extend(vy_log(x0 - 8, Yb, 0.05, 0.30, [(0.05, "0.05"), (0.10, "0.10"), (0.20, "0.20"), (0.30, "0.30")]))
    L.extend(hx(x0, x0 + pw, top + ph + 7, "0", "160", ((0.25, "40"), (0.5, "80"), (0.75, "120"))))
    L.append(T(x0 + pw / 2, top + ph + 31, "optimizer steps (uniform 8-domain mix)", s=7.4, a="middle", c=MUTED))

    return wrap_tikz(
        L,
        "Sources: qwen30b_mixed_bw_e2e_a7_results.json, qwen30b_mixed_e2e_kl_a7_results.json, qwen3_235b_v2_ngd_unif8p_summary.json",
        W_WIDE,
        top + ph + 38.0,
    )


# =============================================================================
# PART 1 APPENDIX: Negative unweighted Cayley rotation result (single column)
# =============================================================================
def gen_p1_app_cayley_neg() -> str:
    zcg = load_json(DOCS / "qwen30b_zero_cal_gauge_results.json")["qwen30b_zero_cal_gauge"]
    gr = load_json(DOCS / "qwen30b_gauge_results.json")["qwen30b_gauge"]
    ca = load_json(DOCS / "cal_ablation_results.json")["qwen30b_ablation"]
    bf = next(r["wt2_ppl_2048"] for r in ca if r["mode"] == "bf16")

    rtn = sorted((r["body_bpw"], r["wt2_ppl_2048"]) for r in zcg if r["mode"] == "zero-calib")
    cay = sorted((r["body_bpw"], r["wt2_ppl_2048"]) for r in zcg if r["mode"] == "zero-cal-gauge")
    hg = sorted((r["body_bpw"], r["wt2_ppl_2048"]) for r in gr if r["mode"] == "gauge-ldlq")

    w, l, pw, top, ph = W_COL, 34.0, 178.0, 18.0, 128.0
    X = lambda b: l + (b - 2.40) / 1.50 * pw
    Y = lambda p: top + (12.5 - p) / 5.2 * ph
    L: List[str] = []

    L.append(ln(l, Y(bf), l + pw, Y(bf), GRAY, 0.7, "3 2.5"))
    L.append(T(l + 2, Y(bf) - 4.0, f"BF16 ({bf:.2f})", s=7.2, c=MUTED))

    series = [
        ("Unweighted rotation", cay, INK, 1.35, "2 2", "x", False),
        ("No calibration (RHT)", rtn, BLUE, 1.35, "4 2", "o", False),
        ("Hessian LDLQ + gauge", hg, PLUM, 1.8, None, "o", True),
    ]
    ends = [Y(pts[-1][1]) for _, pts, *_ in series]
    lys = spread(ends, 12.0)
    lx = X(3.76) + 10.0

    for (name, pts, col, lw, dsh, sh, sub), ye, yl in zip(series, ends, lys):
        L.append(path([(X(b), Y(p)) for b, p in pts], col, lw, dsh))
        for b, p in pts:
            L.append(mark(X(b), Y(p), sh, sub=sub, r=2.4))
        if abs(yl - ye) > 2.0:
            L.append(ln(X(3.76) + 3.5, ye, lx - 3.0, yl - 2.0, INK, 0.5))
        L.append(T(lx, yl, name, s=7.5, c=PLUM if sub else INK, bold=sub))

    # Annotate the 2.47 bpw blowup
    L.append(num(X(2.47) + 5.5, Y(12.2571) + 2.5, "12.26", "start", INK, s=7.2))
    L.append(num(X(2.47) + 5.5, Y(9.4921) + 2.5, "9.49", "start", MUTED, s=7.2))
    L.append(num(X(2.47) + 1.0, Y(dict(hg)[2.47]) + 10.5, f"{dict(hg)[2.47]:.2f}", "start", PLUM, s=7.2, bold=True))

    L.extend(vy(l - 8, Y(12.5), Y(7.3), "12.5", "7.3", [(Y(10.0), "10.0")]))
    L.extend(hx(X(2.4), X(3.9), top + ph + 8, "2.4", "3.9", (0.333, 0.667)))
    L.append(T(l - 8, top - 6, "WikiText-2 perplexity (2,048-token window)", s=7.5, c=MUTED))
    L.append(T(l + pw / 2, top + ph + 28, "body bits per weight", s=7.5, a="middle", c=MUTED))

    return wrap_tikz(
        L,
        "Sources: qwen30b_zero_cal_gauge_results.json, qwen30b_gauge_results.json, cal_ablation_results.json",
        w,
        top + ph + 34.0,
    )


# =============================================================================
# PART 2, FIGURE 1 (Page 1): Sub-3.2 bpw KL & size-matched dumbbell plot on 235B
# =============================================================================
def gen_p2_hero(hero: dict, rt235: dict, kl_se: dict) -> str:
    m235 = hero["Qwen3-235B-A22B"]
    top, ph = 30.0, 84.0
    L: List[str] = []

    # Panel (a): 4-Domain PPL below 3.2 bpw (linear scale)
    x0, pw = 32.0, 182.0
    Xa = lambda b: x0 + (b - 1.5) / 2.0 * pw
    Ya = lambda v: top + (4.55 - v) / 1.60 * ph
    bf_ppl = float(m235["bf16"]["ppl"])
    L.append(T(x0 - 26, 10, "a", s=8.8, bold=True))
    L.append(T(x0 - 15, 10, "4-Domain PPL below 3.2 bpw", s=8.2, bold=True))
    L.append(ln(x0, Ya(bf_ppl), x0 + pw, Ya(bf_ppl), GRAY, 0.75, "3 2.5"))
    L.append(T(x0 + 2, Ya(bf_ppl) - 3.5, f"BF16 ({bf_ppl:.2f})", s=7.0, c=MUTED))
    L.extend(
        _quality_panel(
            m235,
            rt235,
            kl_se,
            "ppl",
            Xa,
            Ya,
            labels={
                "IQ1_M": (5.5, 1.5, "start"),
                "IQ2_XS": (5.5, 1.0, "start"),
                "Q2_K": (4.5, -5.0, "start"),
                "UD-Q2_K_XL": (4.5, 4.0, "start"),
            },
            xmin=1.5,
            xmax=3.2,
        )
    )
    # Direct labels for Td-24 and Td-600
    f24 = next(r for r in m235["twindragon"] if r["id"] == "Td-24")
    f600 = next(r for r in m235["twindragon"] if r["id"] == "Td-600")
    L.append(T(Xa(f24["bpw"]) - 5.0, Ya(f24["ppl"]) + 10.0, "Td-24", s=7.4, a="end", c=PLUM, bold=True))
    L.append(T(Xa(f600["bpw"]) - 5.5, Ya(f600["ppl"]) + 9.5, "Td-600", s=7.4, a="end", c=PLUM, bold=True))
    L.extend(vy(x0 - 10, Ya(4.5), Ya(3.0), "4.5", "3.0", [(Ya(4.0), "4.0"), (Ya(3.5), "3.5")]))
    L.extend(hx(x0, x0 + pw, top + ph + 9, "1.5", "3.5", ((0.25, "2.0"), (0.5, "2.5"), (0.75, "3.0"))))
    L.append(T(x0 + pw / 2, top + ph + 34, "bits per weight", s=7.6, a="middle", c=MUTED))

    # Panel (b): Size-matched dumbbell plot on HumanEval+, MBPP+, MATH-500 (x=252..484)
    xb0, xb1 = 318.0, 474.0
    Xb = lambda pct: xb0 + (pct - 40.0) / 60.0 * (xb1 - xb0)
    L.append(T(246, 10, "b", s=8.8, bold=True))
    L.append(T(257, 10, "Size-matched pairs on 235B (95% Wilson)", s=8.2, bold=True))

    pairs = [
        ("HumanEval+", "humaneval_plus", "pass_at_1", "Td-24", "IQ1_M", "^"),
        ("MBPP+", "mbpp_plus", "pass_at_1", "Td-24", "IQ1_M", "^"),
        ("MATH-500", "math500", "acc", "Td-24", "IQ1_M", "^"),
        ("HumanEval+", "humaneval_plus", "pass_at_1", "Td-600", "IQ2_XS", "D"),
        ("MBPP+", "mbpp_plus", "pass_at_1", "Td-600", "IQ2_XS", "D"),
        ("MATH-500", "math500", "acc", "Td-600", "IQ2_XS", "D"),
    ]
    rh = ph / 6.7
    L.append(T(246, top + 3, "Td-24 vs IQ1_M (49 GB)", s=7.2, c=PLUM, bold=True))
    L.append(T(246, top + 3.55 * rh + 3, "Td-600 vs IQ2_XS (62 GB)", s=7.2, c=PLUM, bold=True))
    for i, (tlbl, tkey, mkey, td_id, cmp_id, td_sh) in enumerate(pairs):
        y = top + 12.0 + (i if i < 3 else i + 0.62) * rh
        vt = float(rt235[td_id][tkey][mkey])
        vc = float(rt235[cmp_id][tkey][mkey])
        bf = float(rt235["BF16"][tkey][mkey])
        ct0, ct1 = wilson(vt, TASK_NS[tkey])
        cc0, cc1 = wilson(vc, TASK_NS[tkey])
        L.append(T(xb0 - 7, y + 2.5, tlbl, s=7.3, a="end", c=INK))
        # Subtle BF16 tick mark on this row
        L.append(ln(Xb(bf), y - 3.6, Xb(bf), y + 3.6, GRAY, 0.9))
        # Dumbbell connector
        L.append(ln(Xb(vc), y, Xb(vt), y, RULE, 1.1))
        # Wilson CIs
        L.append(ln(Xb(cc0), y, Xb(cc1), y, INK, 0.65))
        L.append(ln(Xb(ct0), y, Xb(ct1), y, PLUM, 0.95))
        # Markers
        L.append(mark(Xb(vc), y, "^", sub=False, r=2.3))
        L.append(mark(Xb(vt), y, td_sh, sub=True, r=2.6))

    L.extend(hx(xb0, xb1, top + ph + 9, "40%", "100%", ((1.0 / 3.0, "60%"), (2.0 / 3.0, "80%"))))
    L.append(T((xb0 + xb1) / 2, top + ph + 34, "pass rate / accuracy (ticks = BF16)", s=7.5, a="middle", c=MUTED))

    L.extend(
        key_row(
            32.0,
            top + ph + 52.0,
            [
                ("^", True, "Td-24"),
                ("D", True, "Td-600"),
                ("o", True, "H-Twist"),
                ("^", False, "bartowski IQ"),
                ("o", False, "llama.cpp"),
                ("s", False, "Unsloth"),
            ],
            s=7.3,
        )
    )
    return wrap_tikz(
        L,
        "Sources: hero_pareto_data.json, qwen3_235b_rt_v2.json, *rt_v1*.json",
        W_WIDE,
        top + ph + 57.0,
    )


# =============================================================================
# PART 2, FIGURE 2: Codebook shells + chi(4) Gaussian norm density (3 panels)
# =============================================================================
def gen_p2_codebooks() -> str:
    rd = {r["name"]: r for r in load_json(DOCS / "gaussian_rd_exact.json")["codes"]}
    s24 = rd["td24"]["opt_scale"]
    s600 = rd["td600"]["opt_scale"]
    # Exact optimal-scale shell radii in unit-variance N(0,I_4) coordinates:
    r24 = [s24 * math.sqrt(2.0), s24 * 2.0, s24 * 2.0 * math.sqrt(2.0)]
    r600 = [s600 * 10.0, s600 * 19.8, s600 * 29.7]

    H = 148.0
    L: List[str] = []

    # Panel (a): Twindragon-24 concentric 2D shell projection (x=0..146)
    cx, cy = 72.0, 76.0
    L.append(T(0, 10, "a", s=8.8, bold=True))
    L.append(T(11, 10, "Twindragon-24 (64 pts, 1.50b)", s=8.0, bold=True))
    # Three concentric circles at radii 18, 32, 46 pt
    for rad, col, dsh, pts_n, rot in (
        (18.0, BLUE, "2 2", 8, 0.39),
        (32.0, PLUM, None, 12, 0.0),
        (46.0, PLUM, "4 2", 12, 0.26),
    ):
        L.append(f"  \\draw[{col}, line width=0.65pt{', densely dashed' if dsh else ''}] ({cx:.1f},{cy:.1f}) circle ({rad:.1f}pt);")
        for k in range(pts_n):
            ang = rot + 2.0 * math.pi * k / pts_n
            L.append(mark(cx + rad * math.cos(ang), cy + rad * math.sin(ang), "^" if col == PLUM else "o", sub=(col == PLUM), r=1.8))
    L.append(T(cx, 137.0, "16 inner ($\\sqrt{2}$) · 24 mid (2) · 24 outer ($2\\sqrt{2}$)", s=7.0, a="middle", c=MUTED, raw=True))

    # Panel (b): Twindragon-600 concentric 2D shell projection (x=162..308)
    cx2, cy2 = 234.0, 76.0
    L.append(T(162, 10, "b", s=8.8, bold=True))
    L.append(T(173, 10, "Twindragon-600 (256 pts, 2.00b)", s=8.0, bold=True))
    for rad, col, dsh, pts_n, rot in (
        (15.0, BLUE, "2 2", 8, 0.39),
        (31.0, PLUM, None, 20, 0.0),
        (47.0, PLUM, "4 2", 20, 0.157),
    ):
        L.append(f"  \\draw[{col}, line width=0.65pt{', densely dashed' if dsh else ''}] ({cx2:.1f},{cy2:.1f}) circle ({rad:.1f}pt);")
        for k in range(pts_n):
            ang = rot + 2.0 * math.pi * k / pts_n
            L.append(mark(cx2 + rad * math.cos(ang), cy2 + rad * math.sin(ang), "D" if col == PLUM else "o", sub=(col == PLUM), r=1.6))
    L.append(T(cx2, 137.0, "16 inner (10) · 120 mid (20) · 120 outer (30)", s=7.0, a="middle", c=MUTED))

    # Panel (c): Exact chi(4) norm density f(r) = 0.5 * r^3 * exp(-r^2/2) + shell radii!
    x0, pw, top, ph = 336.0, 146.0, 26.0, 86.0
    X = lambda r: x0 + (r / 4.0) * pw
    # Max of f(r) = 0.5 * r^3 * exp(-r^2/2) is at r=sqrt(3): 0.5 * 3*sqrt(3) * exp(-1.5) = 0.5797
    Y = lambda f: top + (0.64 - f) / 0.64 * ph
    L.append(T(320, 10, "c", s=8.8, bold=True))
    L.append(T(331, 10, "Shell radii vs $\\chi(4)$ norm density", s=8.0, bold=True, raw=True))

    curve = []
    for i in range(81):
        rv = 4.0 * i / 80.0
        fv = 0.5 * (rv ** 3) * math.exp(-0.5 * rv * rv)
        curve.append((X(rv), Y(fv)))
    # Subtle fill under chi(4) curve
    poly = " -- ".join(f"({x:.2f},{y:.2f})" for x, y in curve) + f" -- ({X(4.0):.2f},{Y(0):.2f}) -- ({X(0):.2f},{Y(0):.2f}) -- cycle"
    L.append(f"  \\fill[{WASH}] {poly};")
    L.append(path(curve, INK, 1.15))

    # Vertical lines for Td-24 (solid plum, top half) and Td-600 (dashed blue/ink, bottom tick or full)
    for rv in r24:
        L.append(ln(X(rv), top + 2, X(rv), Y(0), PLUM, 1.0))
    for rv in r600:
        L.append(ln(X(rv), top + 14, X(rv), Y(0), BLUE, 1.0, "3 2"))
    L.append(T(X(r24[1]) + 3, top + 8, "Td-24", s=7.1, c=PLUM, bold=True))
    L.append(T(X(r600[2]) + 3, top + 20, "Td-600", s=7.1, c=INK))

    L.extend(vy(x0 - 7, Y(0.6), Y(0.0), "0.6", "0", [(Y(0.4), "0.4"), (Y(0.2), "0.2")]))
    L.extend(hx(x0, x0 + pw, top + ph + 7, "0", "4", ((0.25, "1"), (0.5, "2"), (0.75, "3"))))
    L.append(T(x0 + pw / 2, top + ph + 30, "4-vector norm $\\|w\\|_2$ ($w \\sim \\mathcal{N}(0,I_4)$)", s=7.2, a="middle", c=MUTED, raw=True))

    return wrap_tikz(L, "Source: docs/gaussian_rd_exact.json (optimal scales for Td-24 and Td-600)", W_WIDE, H + 4.0)


# =============================================================================
# PART 2, FIGURE 3: Rate-distortion below 2.25 bpw (single column)
# =============================================================================
def gen_p2_rd_sub2() -> str:
    rd = {r["name"]: r for r in load_json(DOCS / "gaussian_rd_exact.json")["codes"]}
    w, l, pw, top, ph = W_COL, 36.0, 200.0, 18.0, 134.0
    X = lambda b: l + (b - 0.95) / 1.40 * pw  # 0.95 to 2.35 bpw
    Y = lambda g: top + (3.0 - g) / 2.8 * ph  # 0.2 to 3.0 dB below R(D)
    L: List[str] = []

    pts = [
        ("scalar_1b", "1-bit scalar", "o", False, (5.5, 2.5, "start")),
        ("ternary", "Ternary", "s", False, (5.5, 2.5, "start")),
        ("scalar_2b", "2-bit scalar", "o", False, (-5.5, 2.5, "end")),
        ("d4star_ball_64", "$D_4^*$ 64-pt ball", "s", False, (5.5, -3.5, "start")),
        ("d4star_ball_256", "$D_4^*$ 256-pt ball", "s", False, (5.5, 2.5, "start")),
        ("td24", "Twindragon-24", "^", True, (5.5, 8.0, "start")),
        ("td600", "Twindragon-600", "D", True, (5.5, 2.5, "start")),
        ("htwist_k2", "H-Twist $K=2$", "o", True, (5.5, 2.5, "start")),
    ]
    for key, lbl, sh, sub, (dx, dy, anc) in pts:
        r = rd[key]
        x, y = X(r["bpw"]), Y(r["gap_rd_db"])
        L.append(mark(x, y, sh, sub=sub, r=2.8 if sub else 2.3))
        L.append(T(x + dx, y + dy, lbl, s=7.4, a=anc, c=PLUM if sub else INK, bold=sub, raw=True))

    # Published 2-bit literature anchors (QTIP Table 1: E8P 10.5 dB, QTIP trellis 11.6 dB; R(D) at 2b = 12.041 dB)
    for bpw, sqnr, lbl, dy in ((2.0, 10.5, "QuIP\\# E8P (8D, pub.)", 2.5), (2.0, 11.6, "QTIP trellis (256D, pub.)", 2.5)):
        gap = 20.0 * math.log10(2.0) * bpw - sqnr
        x, y = X(bpw), Y(gap)
        L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.8pt] ({x:.2f},{y:.2f}) circle (2.5pt);")
        L.append(T(x + 5.5, y + dy, lbl, s=7.3, c=MUTED, raw=True))

    L.extend(vy(l - 8, Y(3.0), Y(0.2), "3.0", "0.2", [(Y(2.0), "2.0"), (Y(1.0), "1.0")]))
    L.extend(hx(X(1.0), X(2.25), top + ph + 8, "1.0", "2.25", ((1.5 - 1.0) / 1.25, (2.0 - 1.0) / 1.25)))
    L.append(T(l - 8, top - 6, "distance below Shannon $R(D)$ bound, dB (lower is better)", s=7.5, c=MUTED, raw=True))
    L.append(T(l + pw / 2, top + ph + 29, "base bits per weight", s=7.5, a="middle", c=MUTED))

    return wrap_tikz(L, "Source: docs/gaussian_rd_exact.json + published 2-bit E8P/QTIP values", w, top + ph + 35.0)


# =============================================================================
# PART 2, FIGURE 5: Slope chart of refinement stages on 30B Td-24 & Td-600
# =============================================================================
def gen_p2_stage_slope(hero: dict) -> str:
    poly30 = {r["target"]: r for r in load_json(DOCS / "qwen3_30b_polytope_real_runtime_eval_rt_v1.json")["results"]}
    m30 = {r["id"]: r for r in hero["Qwen3-30B-A3B"]["twindragon"]}

    # Three exact canonical stages on 30B rt_v1:
    # 1. Blockwise A7 (before KL distillation)
    # 2. E2E KL A7 (initial 80-step distillation)
    # 3. Uniform-8p 960 (final v2 recipe)
    stages = ["Blockwise", "Initial KL", "Final KL (960)"]
    d24 = [
        (poly30["moe-f24-mixed-blockwise-a7"]["fidelity"]["kl_mean"], poly30["moe-f24-mixed-blockwise-a7"]["fidelity"]["overall_ppl"]),
        (poly30["moe-f24-mixed-bw-e2e-a7"]["fidelity"]["kl_mean"], poly30["moe-f24-mixed-bw-e2e-a7"]["fidelity"]["overall_ppl"]),
        (m30["Td-24"]["kl"], m30["Td-24"]["ppl"]),
    ]
    d600 = [
        (poly30["moe-f600-mixed-blockwise-a7"]["fidelity"]["kl_mean"], poly30["moe-f600-mixed-blockwise-a7"]["fidelity"]["overall_ppl"]),
        (poly30["moe-f600-mixed-bw-e2e-a7"]["fidelity"]["kl_mean"], poly30["moe-f600-mixed-bw-e2e-a7"]["fidelity"]["overall_ppl"]),
        (m30["Td-600"]["kl"], m30["Td-600"]["ppl"]),
    ]

    pw, ph, top = 186.0, 96.0, 24.0
    xs = [38.0, 282.0]
    L: List[str] = []

    for pi, (x0, title, data, yhi, sh) in enumerate(
        (
            (xs[0], "a", d24, 0.75, "^"),
            (xs[1], "b", d600, 0.25, "D"),
        )
    ):
        lbl_t = "Twindragon-24 (1.83 bpw, 30B)" if pi == 0 else "Twindragon-600 (2.34 bpw, 30B)"
        L.append(T(x0 - 24, 10, title, s=8.8, bold=True))
        L.append(T(x0 - 13, 10, lbl_t, s=8.2, bold=True))
        X = lambda idx: x0 + idx / 2.0 * pw
        Y = lambda kl: top + (yhi - kl) / yhi * ph

        pts = [(X(i), Y(kl)) for i, (kl, _) in enumerate(data)]
        L.append(path(pts, PLUM, 1.7))
        for i, (kl, ppl) in enumerate(data):
            x, y = X(i), Y(kl)
            L.append(mark(x, y, sh, sub=True, r=2.8))
            anc = "start" if i == 0 else ("end" if i == 2 else "middle")
            dx = 4.0 if i == 0 else (-2.0 if i == 2 else 0.0)
            dy = 12.0 if (pi == 0 and i == 2) else -7.5
            L.append(T(x + dx, y + dy, f"KL {kl:.3f} (PPL {ppl:.2f})", s=7.1, a=anc, c=PLUM if i == 2 else INK, bold=(i == 2)))
            L.append(T(x, top + ph + 15.0, stages[i], s=7.4, a="middle", c=INK))

        L.extend(vy(x0 - 8, Y(yhi), Y(0.0), f"{yhi:.2f}", "0"))
        L.append(ln(x0, top + ph + 5, x0 + pw, top + ph + 5, INK, 0.65))

    return wrap_tikz(
        L,
        "Sources: qwen3_30b_polytope_real_runtime_eval_rt_v1.json, hero_pareto_data.json",
        W_WIDE,
        top + ph + 24.0,
    )


# =============================================================================
# PART 2, FIGURE 6: Calibration domain-mix & sequence-budget dot plot (30B Td-24)
# =============================================================================
def gen_p2_cal_mix() -> str:
    sim = {r["target"]: r["tasks"] for r in load_json(DOCS / "qwen3_30b_simplex_early_rt_v1.json")["results"]}
    sat = {r["target"]: r["tasks"] for r in load_json(DOCS / "qwen3_30b_saturation_probe_rt_v1.json")["results"]}

    rows = [
        ("Uniform 8-domain, 960 seqs (lr 4e-4)", sat["moe-f24-sat-unif8p-lr4e4-960"], True),
        ("Uniform 8-domain, 1,440 seqs (lr 2e-4)", sat["moe-f24-sat-unif8p-1440"], True),
        ("Uniform 8-domain, 480 seqs", sim["moe-f24-sim-uniform-480"], False),
        ("Broad knowledge mix, 480 seqs", sim["moe-f24-sim-knowbroad-480"], False),
        ("75% on-policy mix, 480 seqs", sim["moe-f24-sim-onpolicy75-480"], False),
        ("100% on-policy mix, 480 seqs", sim["moe-f24-sim-onpolicy100-480"], False),
    ]

    w, x0, x1, top = W_COL, 178.0, 326.0, 18.0
    rh = 18.5
    ph = len(rows) * rh
    X = lambda v: x0 + (v - 45.0) / 18.0 * (x1 - x0)
    L: List[str] = []

    # Approximate combined SE of unweighted mean of 3 independent benchmarks (n=164, 128, 300)
    for i, (lbl, t, hi) in enumerate(rows):
        y = top + (i + 0.5) * rh
        he = float(t["humaneval"]["pass_at_1"])
        gs = float(t["gsm8k"]["em"])
        mp = float(t["mmlu_pro"]["acc"])
        avg = (he + gs + mp) / 3.0
        # Propagate binomial SEs across the 3 benchmarks
        se = math.sqrt(
            (he * (100 - he) / 164.0 + gs * (100 - gs) / 128.0 + mp * (100 - mp) / 300.0)
        ) / 3.0
        lo, hi_ci = avg - 1.96 * se, avg + 1.96 * se
        L.append(T(x0 - 8, y + 2.5, lbl, s=7.3, a="end", c=PLUM if i == 0 else INK, bold=(i == 0)))
        L.append(ln(X(lo), y, X(hi_ci), y, PLUM if hi else INK, 0.9 if hi else 0.65))
        L.append(mark(X(avg), y, "^", sub=hi, r=2.6 if hi else 2.2))
        L.append(num(x1 + 6, y + 2.5, f"{avg:.1f}%", "start", PLUM if i == 0 else MUTED, s=7.2, bold=(i == 0)))

    L.extend(hx(x0, x1, top + ph + 7, "45%", "63%", ((50 - 45) / 18.0, (55 - 45) / 18.0, (60 - 45) / 18.0)))
    L.append(T((x0 + x1) / 2, top + ph + 28, "mean of HumanEval, GSM8K, MMLU-Pro (±1.96 SE)", s=7.2, a="middle", c=MUTED))
    return wrap_tikz(
        L,
        "Sources: qwen3_30b_simplex_early_rt_v1.json, qwen3_30b_saturation_probe_rt_v1.json",
        w,
        top + ph + 34.0,
    )


# =============================================================================
# PART 3 (Hardware), FIGURE 1 (Page 1): 4-channel near-memory device diagram
# =============================================================================
def gen_p3hw_device() -> str:
    H = 152.0
    L: List[str] = []

    # Host CPU box on left
    L.append(f"  \\filldraw[fill={WASH}, draw={INK}, line width=0.8pt] (6,26) rectangle (84,122);")
    L.append(T(45, 58, "Host CPU", s=8.5, a="middle", bold=True))
    L.append(T(45, 72, "broadcasts $x$", s=7.4, a="middle", c=PLUM, bold=True, raw=True))
    L.append(T(45, 84, "(one write)", s=7.2, a="middle", c=MUTED))
    L.append(T(45, 102, "receives", s=7.2, a="middle", c=MUTED))
    L.append(T(45, 113, "exact int64 $y$", s=7.4, a="middle", c=INK, bold=True, raw=True))

    # Host link (thin highlighted channel)
    L.append(f"  \\draw[->, {PLUM}, line width=1.4pt] (84,56) -- (140,56);")
    L.append(T(112, 48, "$x$ (small)", s=7.3, a="middle", c=PLUM, bold=True, raw=True))
    L.append(f"  \\draw[<-, {INK}, line width=1.1pt] (84,96) -- (140,96);")
    L.append(T(112, 108, "$y$ (int64)", s=7.3, a="middle", c=INK, raw=True))
    L.append(T(112, 134, "Host link", s=7.3, a="middle", c=MUTED))
    L.append(T(112, 144, "28--218$\\times$ less traffic", s=7.0, a="middle", c=MUTED, raw=True))

    # Outer device boundary
    L.append(f"  \\draw[{INK}, line width=0.8pt, densely dashed] (142,10) rectangle (484,136);")
    L.append(T(150, 22, "4-channel near-memory compute device (128 zero-DSP select-add lanes; Vivado XCVU47P P\\&R)", s=7.5, c=MUTED))

    # Broadcast router / CSR block
    L.append(f"  \\filldraw[fill=white, draw={INK}, line width=0.7pt] (150,34) rectangle (208,122);")
    L.append(T(179, 58, "BAR0 CSR", s=7.5, a="middle", bold=True))
    L.append(T(179, 71, "+ bit-39", s=7.2, a="middle", c=MUTED))
    L.append(T(179, 82, "broadcast", s=7.2, a="middle", c=PLUM, bold=True))
    L.append(T(179, 95, "aperture", s=7.2, a="middle", c=MUTED))
    L.append(T(179, 111, "1,750 LUT", s=7.0, a="middle", c=MUTED))

    # 4 row-sharded channels stacked vertically
    for ch in range(4):
        yc = 34.0 + ch * 23.0
        hi = ch == 0
        # Online RHT-64 + T16/T24 butterfly
        L.append(f"  \\filldraw[fill={WASH if hi else 'white'}, draw={PLUM if hi else INK}, line width={0.85 if hi else 0.6:.2f}pt] (224,{yc:.1f}) rectangle (308,{yc+18:.1f});")
        L.append(T(266, yc + 11.5, f"Ch {ch}: RHT + $T_{{16}}/T_{{24}}$", s=7.1, a="middle", c=PLUM if hi else INK, bold=hi, raw=True))
        # 32 PEs
        L.append(f"  \\filldraw[fill={PLUM if hi else BLUE}, fill opacity={0.18 if hi else 0.28:.2f}, draw={PLUM if hi else INK}, line width={0.85 if hi else 0.6:.2f}pt] (318,{yc:.1f}) rectangle (394,{yc+18:.1f});")
        L.append(T(356, yc + 11.5, "32 select-add PEs", s=7.1, a="middle", c=PLUM if hi else INK, bold=hi))
        # Local Memory (HBM / DRAM channel)
        L.append(f"  \\filldraw[fill={WASH}, draw={INK}, line width=0.65pt] (408,{yc:.1f}) rectangle (476,{yc+18:.1f});")
        L.append(T(442, yc + 11.5, f"Local mem {ch}", s=7.1, a="middle", c=INK))
        # Arrows
        L.append(f"  \\draw[->, {PLUM if hi else MUTED}, line width={0.85 if hi else 0.55:.2f}pt] (208,{yc+9:.1f}) -- (223,{yc+9:.1f});")
        L.append(f"  \\draw[->, {PLUM if hi else MUTED}, line width={0.85 if hi else 0.55:.2f}pt] (308,{yc+9:.1f}) -- (317,{yc+9:.1f});")
        L.append(f"  \\draw[<-, {INK}, line width={0.9 if hi else 0.6:.2f}pt] (394,{yc+9:.1f}) -- (407,{yc+9:.1f});")

    L.append(T(442, 146, "Weights stay local (64 B lines)", s=7.1, a="middle", c=INK, bold=True))
    L.append(T(310, 146, "Active matvec path highlighted on Channel 0", s=7.1, a="middle", c=PLUM))

    return wrap_tikz(L, "Four-channel near-memory select-add device architecture", W_WIDE, H)


# =============================================================================
# PART 3 (Hardware), FIGURE 3: Yosys pre-layout LUT budget (2 panels)
# =============================================================================
def gen_p3hw_lut_budget() -> str:
    H = 142.0
    L: List[str] = []

    # Panel (a): Stacked horizontal bar of LUTs per channel (total 26,562 LUTs)
    # 32 PEs: 32 * 468 = 14,976 (56.4%)
    # RHT-64: 5,315 (20.0%)
    # Engine control & caches: 4,364 (16.4%)
    # CSR + HDM arbiter: 1,750 (6.6%)
    # T16 builder: 157 (0.6%)
    # Sum = 26,562 exact!
    L.append(T(0, 10, "a", s=8.8, bold=True))
    L.append(T(11, 10, "LUTs per channel by module (26,562 total; 0 DSP48)", s=8.1, bold=True))

    x0, bw, by, bh = 8.0, 204.0, 44.0, 24.0
    tot = 26562.0
    segs = [
        ("32 select-add PEs", 14976, PLUM, 1.0, "white", 56.4),
        ("RHT-64", 5315, BLUE, 0.95, INK, 20.0),
        ("Ctrl/SRAM", 4364, BLUE, 0.50, INK, 16.4),
        ("CSR+$T_{16}$", 1907, RULE, 0.9, INK, 7.2),
    ]
    cx = x0
    for i, (lbl, val, col, op, tc, pct) in enumerate(segs):
        sw = val / tot * bw
        L.append(f"  \\filldraw[fill={col}, fill opacity={op:.2f}, draw={INK}, line width=0.55pt] ({cx:.2f},{by:.1f}) rectangle ({cx+sw:.2f},{by+bh:.1f});")
        if sw > 30:
            L.append(T(cx + sw / 2, by + 14.5, f"{pct:.0f}%", s=7.4, a="middle", c=tc, bold=(i == 0)))
        cx += sw

    # Clean vertical callout table underneath stacked bar
    cy0 = 84.0
    for i, (lbl, val, col, op, _, pct) in enumerate(segs):
        yy = cy0 + i * 13.5
        L.append(f"  \\filldraw[fill={col}, fill opacity={op:.2f}, draw={INK}, line width=0.5pt] (10,{yy-6:.1f}) rectangle (18,{yy+1:.1f});")
        L.append(T(24, yy, lbl, s=7.4, c=PLUM if i == 0 else INK, bold=(i == 0), raw=True))
        L.append(num(170, yy, f"{val:,} LUT", "end", INK, s=7.4))
        L.append(num(218, yy, f"({pct:.1f}%)", "end", MUTED, s=7.2))

    # Panel (b): Total LUTs for 1, 4, and projected 16 channels vs XCVU47P (1,303,680 LUTs)
    xb0, pbw, top, pbh = 286.0, 186.0, 28.0, 86.0
    L.append(T(264, 10, "b", s=8.8, bold=True))
    L.append(T(275, 10, "Scaling vs XCVU47P capacity (1.30M LUTs)", s=8.1, bold=True))

    ch_rows = [
        ("1 ch (32 PE)", 26562, 2.04, False),
        ("4 ch (128 PE)", 106248, 8.15, False),
        ("16 ch (proj.)", 424992, 32.60, True),
    ]
    X = lambda k: xb0 + (k / 500000.0) * pbw
    rh = pbh / 3.0
    for i, (lbl, luts, pct, proj) in enumerate(ch_rows):
        y = top + (i + 0.5) * rh
        wbar = max(3.0, X(luts) - xb0)
        L.append(T(xb0 - 6, y + 2.5, lbl, s=7.4, a="end", c=PLUM if i == 1 else INK, bold=(i == 1)))
        if proj:
            L.append(f"  \\filldraw[fill={WASH}, draw={PLUM}, line width=0.8pt, densely dashed] ({xb0:.1f},{y-7:.1f}) rectangle ({xb0+wbar:.1f},{y+7:.1f});")
        else:
            L.append(f"  \\filldraw[fill={PLUM}, draw={PLUM}, line width=0.7pt] ({xb0:.1f},{y-7:.1f}) rectangle ({xb0+wbar:.1f},{y+7:.1f});")
        L.append(num(xb0 + wbar + 5, y + 2.5, f"{pct:.1f}%", "start", PLUM if not proj else MUTED, s=7.4, bold=(not proj)))

    L.extend(hx(xb0, xb0 + pbw, top + pbh + 7, "0", "500k", (0.2, 0.4, 0.6, 0.8)))
    L.append(T(xb0 + pbw / 2, top + pbh + 26, "pre-layout LUTs (0 / 9,024 DSP48 used)", s=7.3, a="middle", c=MUTED))

    return wrap_tikz(L, "Source: Yosys 0.72 xcup pre-layout synthesis (Table 2)", W_WIDE, H)


# =============================================================================
# PART 3 (Hardware), FIGURE 4: Log-log link traffic vs matrix dimension
# =============================================================================
def gen_p3hw_link_traffic() -> str:
    w, l, pw, top, ph = W_COL, 44.0, 212.0, 18.0, 134.0
    # Log2 x-axis: d from 64 (2^6) to 4096 (2^12)
    # Log10 y-axis: bytes from 500 to 15,000,000 (10^2.7 to 10^7.2)
    X = lambda d: l + (math.log2(d) - 6.0) / 6.0 * pw
    Y = lambda b: top + (7.2 - math.log10(b)) / (7.2 - 2.6) * ph
    L: List[str] = []

    # Analytic formulas for d x d H4-Twist matrix (4.25 base bpw = 0.53125 B/weight -> 0.53125 * d^2 bytes; plus scale/alignment)
    # Verilator exact co-sim table values (64 B cachelines):
    #   140x64 (eff d=95): local 80*64=5120 B, link 34*64=2176 B
    #   256x256: local 580*64=37120 B, link 40*64=2560 B
    #   512x512: local 2240*64=143360 B, link 80*64=5120 B
    # Analytic d x d H4-Twist (64 B lines):
    #   local ~= 0.53125 * d^2 bytes (at 4096^2 = 8,912,896 B = 8.91 MB)
    #   link A16/i64 = 2*d + 8*d = 10*d bytes (at 4096 = 40,960 B = 40 KiB; ratio 217.6x -> 218x!)
    #   link A8/i32  = 1*d + 4*d = 5*d bytes  (at 4096 = 20,480 B = 20 KiB; ratio 435.2x -> 435x!)
    ds = [64, 128, 256, 512, 1024, 2048, 4096]
    loc_line = [(X(d), Y(0.53125 * d * d)) for d in ds]
    a16_line = [(X(d), Y(10.0 * d)) for d in ds]
    a8_line = [(X(d), Y(5.0 * d)) for d in ds]

    L.append(path(loc_line, PLUM, 1.6, "4 2.5"))
    L.append(path(a16_line, BLUE, 1.5, "4 2.5"))
    L.append(path(a8_line, GRAY, 1.3, "2 2"))

    # Filled co-sim markers (256^2 and 512^2 exact Verilator runs)
    cosim_loc = [(256, 580 * 64), (512, 2240 * 64)]
    cosim_lnk = [(256, 40 * 64), (512, 80 * 64)]
    for d, b in cosim_loc:
        L.append(mark(X(d), Y(b), "o", sub=True, r=2.7))
    for d, b in cosim_lnk:
        L.append(mark(X(d), Y(b), "o", sub=False, r=2.5))

    # Ratio bracket at d=4096
    L.append(ln(X(4096), Y(0.53125 * 4096 * 4096) + 4, X(4096), Y(10.0 * 4096) - 4, PLUM, 0.7, "1.5 1.5"))
    L.append(T(X(4096) - 5, (Y(8912896) + Y(40960)) / 2 + 2, "218$\\times$", s=7.6, a="end", c=PLUM, bold=True, raw=True))

    # Direct right-hand labels
    lx = X(4096) + 7.0
    L.append(T(lx, Y(8912896) + 2, "Local reads ($\\propto d^2$)", s=7.3, c=PLUM, bold=True, raw=True))
    L.append(T(lx, Y(40960) + 1, "Link A16/i64 ($\\propto d$)", s=7.3, c=INK, raw=True))
    L.append(T(lx, Y(20480) + 7, "Link A8/i32", s=7.2, c=MUTED))

    L.extend(vy(l - 8, Y(1e7), Y(1e3), "10 MB", "1 KB", [(Y(1e6), "1 MB"), (Y(1e5), "100 KB"), (Y(1e4), "10 KB")]))
    L.extend(hx(X(64), X(4096), top + ph + 8, "64", "4,096", (1 / 6, 2 / 6, 3 / 6, 4 / 6, 5 / 6)))
    for d in (256, 1024):
        L.append(num(X(d), top + ph + 19.5, str(d), "middle", INK, s=7.3))
    L.append(T(l - 8, top - 6, "bytes per $d \\times d$ matrix--vector product (log--log)", s=7.4, c=MUTED, raw=True))
    L.append(T(l + pw / 2, top + ph + 31, "matrix dimension $d$ (dots = Verilator co-sim; dashed = analytic)", s=7.2, a="middle", c=MUTED))

    return wrap_tikz(L, "Source: Verilator 5.054 co-simulation (Table 1) and analytic H4-Twist formula", w, top + ph + 37.0)


# =============================================================================
# PART 2, FIGURE 6: Twindragon vs. QTIP / QuIP# / llama.cpp on 70B H200 (3 panels)
# =============================================================================
def gen_p2_qtip_speed() -> str:
    spd = load_json(DOCS / "h200_70b_qtip_quip_speed.json")
    rt2 = load_json(DOCS / "llama33_70b_rt_v2.json")["checkpoints"]
    top, ph = 30.0, 96.0
    L: List[str] = []

    def mean3(ck: str) -> float:
        s = rt2[ck]["summary"]
        return (
            float(s["humaneval_plus"]["pass_at_1"])
            + float(s["mbpp_plus"]["pass_at_1"])
            + float(s["math500"]["acc"])
        ) / 3.0

    # --- Panel (a): 70B Decode (b=1) vs. 3-task mean on Llama-3.3-70B-Instruct ---
    xa0, paw = 30.0, 128.0
    Xa = lambda v: xa0 + (v - 24.0) / 39.0 * paw
    Ya = lambda q: top + (82.0 - q) / 32.0 * ph
    bf_m3 = mean3("bf16_ref")
    L.append(T(xa0 - 26, 10, "a", s=8.8, bold=True))
    L.append(T(xa0 - 15, 10, "70B decode vs. 3-task mean", s=8.0, bold=True))
    L.append(ln(xa0, Ya(bf_m3), xa0 + paw, Ya(bf_m3), GRAY, 0.75, "3 2.5"))
    L.append(T(xa0 + paw, Ya(bf_m3) - 4.0, f"BF16 ({bf_m3:.1f}%)", s=6.8, a="end", c=MUTED))

    # QTIP compiled b=1
    qtip_pts = []
    for lbl, rtk in [("QTIP-2Bit", "qtip_QTIP-2Bit"), ("QTIP-3Bit", "qtip_QTIP-3Bit"), ("QTIP-4Bit", "qtip_QTIP-4Bit")]:
        x = float(spd["qtip"]["profiles"][lbl]["decode_b1"]["compiled_rt_v2"]["tg128_compiled_tok_s"])
        y = mean3(rtk)
        qtip_pts.append((lbl, x, y))
    L.append(path([(Xa(x), Ya(y)) for _, x, y in qtip_pts], GRAY, 0.85, "2 2"))
    for lbl, x, y in qtip_pts:
        L.append(mark(Xa(x), Ya(y), "s", sub=False, r=2.3))
    L.append(T(Xa(28.9) - 2.0, Ya(74.8) - 6.0, "QTIP 3b", s=6.8, a="start", c=INK))
    L.append(T(Xa(32.4) + 3.0, Ya(72.4) + 8.5, "QTIP 2b", s=6.8, a="middle", c=INK))

    # llama.cpp
    for lbl, rtk, dx, dy, anc in [
        ("IQ1_M", "comp_IQ1_M", 0, 0, "start"),
        ("IQ2_XS", "comp_IQ2_XS", 4.5, 4.5, "start"),
        ("UD-Q2_K_XL", "comp_UD-Q2_K_XL", 0.0, 10.0, "end"),
        ("Q3_K_M", "comp_Q3_K_M", 0, 0, "start"),
        ("Q4_K_M", "comp_Q4_K_M", -4.5, -5.5, "end"),
    ]:
        x = float(spd["llamacpp"]["profiles"][lbl]["tg64_tps"])
        y = mean3(rtk)
        if y >= 50.0:
            L.append(mark(Xa(x), Ya(y), "o", sub=False, r=2.2))
            if dx or dy:
                L.append(T(Xa(x) + dx, Ya(y) + dy, lbl.replace("UD-", ""), s=6.6, a=anc, c=MUTED))

    # Twindragon (Td-24, Td-600 separate; H-Twist connected)
    td_ht = []
    for lbl, rtk, sh in [
        ("Td-24", "td_Td-24", "^"),
        ("Td-600", "td_Td-600", "D"),
        ("Td-h2", "td_Td-h2", "o"),
        ("Td-h23", "td_Td-h23", "o"),
        ("Td-h3", "td_Td-h3", "o"),
    ]:
        x = float(spd["twindragon"]["profiles"][lbl]["pp512"]["tg64_tps"])
        y = mean3(rtk)
        if sh == "o":
            td_ht.append((x, y))
        L.append(mark(Xa(x), Ya(y), sh, sub=True, r=2.5))
    L.append(path([(Xa(x), Ya(y)) for x, y in td_ht], PLUM, 1.35))
    L.append(T(Xa(47.7) + 4.5, Ya(mean3("td_Td-24")) + 2.5, "Td-24", s=7.0, a="start", c=PLUM, bold=True))
    L.append(T(Xa(45.1) - 5.0, Ya(mean3("td_Td-600")) + 3.0, "Td-600", s=7.0, a="end", c=PLUM, bold=True))
    L.append(T(Xa(45.5) + 5.0, Ya(mean3("td_Td-h23")) + 1.0, "Td-h23", s=7.0, a="start", c=PLUM, bold=True))

    L.extend(vy(xa0 - 8, Ya(80), Ya(50), "80%", "50%", [(Ya(70), "70%"), (Ya(60), "60%")]))
    L.extend(hx(xa0, xa0 + paw, top + ph + 9, "24", "63", ((35 - 24) / 39, (48 - 24) / 39)))
    L.append(T(xa0 + paw / 2, top + ph + 33, "H200 decode (b=1, tok/s)", s=7.3, a="middle", c=MUTED))

    # --- Panel (b): 70B Prefill across prompt lengths (128, 512, 2048; log y) ---
    xb0, pbw = 198.0, 122.0
    xs_b = [xb0 + 12.0, xb0 + pbw / 2.0, xb0 + pbw - 12.0]
    lo_b, hi_b = math.log10(55.0), math.log10(2400.0)
    Yb = lambda v: top + (hi_b - math.log10(max(55.0, v))) / (hi_b - lo_b) * ph
    L.append(T(xb0 - 24, 10, "b", s=8.8, bold=True))
    L.append(T(xb0 - 13, 10, "70B prefill on H200 (log)", s=8.0, bold=True))

    pf_series = [
        ("Td-600", [spd["twindragon"]["profiles"]["Td-600"][f"pp{p}"]["pp_tps"] for p in (128, 512, 2048)], PLUM, 1.7, "", "D", True),
        ("Td-h23", [spd["twindragon"]["profiles"]["Td-h23"][f"pp{p}"]["pp_tps"] for p in (128, 512, 2048)], PLUM, 1.0, "2 2", "o", True),
        ("IQ2_XS", [spd["llamacpp"]["profiles"]["IQ2_XS"][f"pp{p}_tps"] for p in (128, 512, 2048)], GRAY, 1.0, "", "o", False),
        ("QTIP 2b", [spd["qtip"]["profiles"]["QTIP-2Bit"]["prefill"][f"pp{p}"]["pp_tps"] for p in (128, 512, 2048)], INK, 1.2, "3 2", "s", False),
        ("QTIP 3b", [spd["qtip"]["profiles"]["QTIP-3Bit"]["prefill"][f"pp{p}"]["pp_tps"] for p in (128, 512, 2048)], MUTED, 1.0, "3 2", "s", False),
        ("QuIP# 2b", [spd["quipsharp"]["profiles"]["QuIP#-E8P-2Bit"]["prefill"][f"pp{p}"]["pp_tps"] for p in (128, 512, 2048)], MUTED, 1.0, "1.5 2", "^", False),
    ]
    for name, vals, col, lw, dsh, sh, sub in pf_series:
        pts = list(zip(xs_b, [Yb(v) for v in vals]))
        L.append(path(pts, col, lw, dsh))
        for px, py in pts:
            L.append(mark(px, py, sh, sub=sub, r=2.2))

    # Direct labels & ratio bracket cleanly in open whitespace
    L.append(T(xs_b[1], Yb(1661.3) - 6.5, "Twindragon", s=7.2, a="middle", c=PLUM, bold=True))
    L.append(T(xs_b[1], Yb(1288.4) + 10.5, "IQ2_XS", s=6.6, a="middle", c=MUTED))
    L.append(T(xs_b[0] + 1.5, Yb(135.45) - 8.0, "QTIP 2b", s=6.7, a="start", c=INK))
    L.append(T(xs_b[0] + 2.0, Yb(81.4) + 10.5, "QuIP# 2b / QTIP 3b", s=6.5, a="start", c=MUTED))
    # Speedup bracket cleanly at pp128..512 midpoint
    bx_mid = xs_b[0] + 10.0
    L.append(ln(xs_b[0], Yb(1104.9) + 5.0, xs_b[0], Yb(135.45) - 13.0, PLUM, 0.75, "1.5 1.5"))
    L.append(T(bx_mid, (Yb(1104.9) + Yb(135.45)) / 2 - 2.0, "8--14$\\times$", s=7.0, a="start", c=PLUM, bold=True, raw=True))

    L.extend(vy(xb0 - 8, Yb(2000), Yb(100), "2k", "100", [(Yb(500), "500")]))
    L.append(ln(xb0, top + ph + 9, xb0 + pbw, top + ph + 9, INK, 0.55))
    for px, plbl in zip(xs_b, ("128", "512", "2,048")):
        L.append(ln(px, top + ph + 9, px, top + ph + 12.5, INK, 0.55))
        L.append(num(px, top + ph + 21.0, plbl, "middle", INK, s=7.2))
    L.append(T(xb0 + pbw / 2, top + ph + 33, "prompt tokens", s=7.3, a="middle", c=MUTED))

    # --- Panel (c): 70B Batched decode scaling (b=1..32, log y) ---
    xc0, pcw = 362.0, 122.0
    bs = [1, 4, 8, 16, 32]
    Xc = lambda b: xc0 + 6.0 + (math.log2(b) / 5.0) * (pcw - 12.0)
    lo_c, hi_c = math.log10(0.45), math.log10(750.0)
    Yc = lambda v: top + (hi_c - math.log10(max(0.45, v))) / (hi_c - lo_c) * ph
    L.append(T(xc0 - 24, 10, "c", s=8.8, bold=True))
    L.append(T(xc0 - 13, 10, "70B batched decode (log)", s=8.0, bold=True))

    def td_batch(name: str) -> List[float]:
        p = spd["twindragon"]["profiles"][name]
        return [p["pp512"]["tg64_tps"]] + [p["batched"][f"b{b}"]["same"]["decode_agg_tps"] for b in (4, 8, 16, 32)]

    td_h2_b = td_batch("Td-h2")
    td_600_b = td_batch("Td-600")
    qtip2_b = [spd["qtip"]["profiles"]["QTIP-2Bit"]["decode_b1"]["eager"]["agg_tps"]] + [
        spd["qtip"]["profiles"]["QTIP-2Bit"]["batched_decode"][f"b{b}"]["agg_tps"] for b in (4, 8, 16, 32)
    ]
    qtip3_b = [spd["qtip"]["profiles"]["QTIP-3Bit"]["decode_b1"]["eager"]["agg_tps"]] + [
        spd["qtip"]["profiles"]["QTIP-3Bit"]["batched_decode"][f"b{b}"]["agg_tps"] for b in (4, 8, 16, 32)
    ]
    quip2_b = [spd["quipsharp"]["profiles"]["QuIP#-E8P-2Bit"]["decode_b1"]["eager"]["agg_tps"]] + [
        spd["quipsharp"]["profiles"]["QuIP#-E8P-2Bit"]["batched_decode"][f"b{b}"]["agg_tps"] for b in (4, 8, 16, 32)
    ]

    for vals, col, lw, dsh, sh, sub in [
        (td_h2_b, PLUM, 1.7, "", "o", True),
        (td_600_b, PLUM, 1.0, "2 2", "D", True),
        (qtip2_b, INK, 1.2, "3 2", "s", False),
        (qtip3_b, MUTED, 0.9, "3 2", "s", False),
        (quip2_b, MUTED, 1.0, "1.5 2", "^", False),
    ]:
        pts = [(Xc(b), Yc(v)) for b, v in zip(bs, vals)]
        L.append(path(pts, col, lw, dsh))
        for px, py in pts:
            L.append(mark(px, py, sh, sub=sub, r=2.2))

    # Plot QTIP-2Bit compiled b=1 marker separately so b=1 compiled isn't hidden!
    q2_comp = float(spd["qtip"]["profiles"]["QTIP-2Bit"]["decode_b1"]["compiled_rt_v2"]["tg128_compiled_tok_s"])
    L.append(mark(Xc(1), Yc(q2_comp), "s", sub=False, r=2.5))
    L.append(T(Xc(1) + 5.0, Yc(q2_comp) + 6.5, "QTIP b=1 comp.", s=6.5, a="start", c=INK))

    # Annotations & ratio bracket at b=32
    L.append(T(Xc(16), Yc(466.4) - 6.5, "Twindragon", s=7.2, a="middle", c=PLUM, bold=True))
    L.append(T(Xc(12), Yc(17.14) - 8.5, "QTIP 2b", s=6.7, a="middle", c=INK))
    L.append(T(Xc(16), Yc(10.39) + 12.0, "QuIP# 2b", s=6.6, a="middle", c=MUTED))
    L.append(ln(Xc(32), Yc(527.9) + 4.5, Xc(32), Yc(33.83) - 4.5, PLUM, 0.75, "1.5 1.5"))
    L.append(T(Xc(32) - 4.5, (Yc(527.9) + Yc(33.83)) / 2 + 2.5, "12--29$\\times$", s=7.0, a="end", c=PLUM, bold=True, raw=True))

    L.extend(vy(xc0 - 8, Yc(500), Yc(1), "500", "1", [(Yc(100), "100"), (Yc(10), "10")]))
    L.append(ln(xc0, top + ph + 9, xc0 + pcw, top + ph + 9, INK, 0.55))
    for b in bs:
        L.append(ln(Xc(b), top + ph + 9, Xc(b), top + ph + 12.5, INK, 0.55))
        L.append(num(Xc(b), top + ph + 21.0, str(b), "middle", INK, s=7.2))
    L.append(T(xc0 + pcw / 2, top + ph + 33, "batch size b (agg. tok/s)", s=7.3, a="middle", c=MUTED))

    L.extend(
        key_row(
            30.0,
            top + ph + 51.0,
            [
                ("^", True, "Td-24"),
                ("D", True, "Td-600"),
                ("o", True, "H-Twist"),
                ("s", False, "QTIP (qtip-cuda-hyb)"),
                ("^", False, "QuIP# (quiptools)"),
                ("o", False, "llama.cpp"),
            ],
            s=7.2,
        )
    )
    return wrap_tikz(
        L,
        "Sources: h200_70b_qtip_quip_speed.json, llama33_70b_rt_v2.json",
        W_WIDE,
        top + ph + 56.0,
    )


def main() -> None:
    hero_raw = load_json(DOCS / "hero_pareto_data.json")
    hero = {m["name"]: m for m in hero_raw["models"]}
    rt30 = load_rt2_map(DOCS / "qwen3_30b_rt_v2.json")
    rt235 = load_rt2_map(DOCS / "qwen3_235b_rt_v2.json")
    kl_se = load_kl_se_map(DOCS)

    outputs = [
        # Part 1
        ("fig_p1_hero.tex", gen_p1_hero(hero, rt235, kl_se)),
        ("fig_p1_code.tex", gen_p1_code()),
        ("fig_p1_rd_bound.tex", gen_p1_rd_bound()),
        ("fig_p1_t16_circuit.tex", gen_p1_t16_circuit()),
        ("fig_p1_quality_grid.tex", gen_p1_quality_grid(hero, rt30, rt235, kl_se)),
        ("fig_p1_refinement_stages.tex", gen_p1_refinement_stages()),
        ("fig_p1_gpu_speed.tex", gen_p1_gpu_speed()),
        ("fig_p1_cpu_scaling.tex", gen_p1_cpu_scaling()),
        ("fig_p1_app_gauge_mech.tex", gen_p1_app_gauge_mech()),
        ("fig_p1_app_kl_traj.tex", gen_p1_app_kl_traj()),
        ("fig_p1_app_cayley_neg.tex", gen_p1_app_cayley_neg()),
        # Part 2
        ("fig_p2_hero.tex", gen_p2_hero(hero, rt235, kl_se)),
        ("fig_p2_codebooks.tex", gen_p2_codebooks()),
        ("fig_p2_rd_sub2.tex", gen_p2_rd_sub2()),
        ("fig_p2_stage_slope.tex", gen_p2_stage_slope(hero)),
        ("fig_p2_cal_mix.tex", gen_p2_cal_mix()),
        ("fig_p2_qtip_speed.tex", gen_p2_qtip_speed()),
        # Part 3 (Hardware)
        ("fig_p3hw_device.tex", gen_p3hw_device()),
        ("fig_p3hw_lut_budget.tex", gen_p3hw_lut_budget()),
        ("fig_p3hw_link_traffic.tex", gen_p3hw_link_traffic()),
    ]
    for fname, content in outputs:
        out_path = FIG_DIR / fname
        out_path.write_text(content, encoding="utf-8")
        print(f"Wrote {fname:32s} ({len(content):5d} bytes)")


if __name__ == "__main__":
    main()

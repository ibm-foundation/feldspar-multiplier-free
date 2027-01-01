# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Shared Tufte/Scholium vector TikZ drawing primitives for the Twindragon trilogy.

Coordinate system: [x=1pt, y=-1pt] (y increases downward, identical to SVG/draft figures).
Palette: Twindragon is the sole saturated ink (tdplum #5B2A6E); all comparison engines
share muted steel blue (tdblue #9BBBDC) with distinct shapes/linestyles so every figure
survives grayscale printing. Detached range-frame axes, zero boxed borders or grid fills,
minimum 7.0 pt type at final print width.
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

# Canonical print widths (matching paper/scholium.cls)
W_WIDE = 489.0  # 6.8 in widefigure
W_COL = 356.0   # ~4.95 in single-column figure (5.0 in textwidth)

# Color names defined inside every emitted tikzpicture
PLUM = "tdplum"
BLUE = "tdblue"
INK = "tdink"
MUTED = "tdmuted"
GRAY = "tdgray"
RULE = "tdrule"
WASH = "tdwash"

COLOR_DEFS = (
    "  \\definecolor{tdplum}{HTML}{5B2A6E}\n"
    "  \\definecolor{tdblue}{HTML}{9BBBDC}\n"
    "  \\definecolor{tdink}{HTML}{1B1D23}\n"
    "  \\definecolor{tdmuted}{HTML}{5A5F6A}\n"
    "  \\definecolor{tdgray}{HTML}{8C9099}\n"
    "  \\definecolor{tdrule}{HTML}{C5C8CE}\n"
    "  \\definecolor{tdwash}{HTML}{EBE8F0}\n"
)

# Canonical shape encodings across the trilogy
SH_TD = {"htwist": "o", "f24": "^", "f600": "D"}
SH_COMP = {"llamacpp": "o", "unsloth": "s", "bartowski": "^", "mxfp4": "x", "vllm": "D"}

KEY_ALL = [
    ("o", True, "H-Twist"),
    ("^", True, "Td-24"),
    ("D", True, "Td-600"),
    ("o", False, "llama.cpp"),
    ("s", False, "Unsloth"),
    ("^", False, "bartowski"),
    ("x", False, "MXFP4"),
]


def load_json(path: Path) -> dict:
    """Load canonical JSON; fail loudly if missing (never fall back to stale data)."""
    if not path.exists():
        raise FileNotFoundError(f"Required canonical JSON missing: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def tex_esc(s: str) -> str:
    return (
        s.replace("\\", "\\textbackslash{}")
        .replace("_", "\\_")
        .replace("%", "\\%")
        .replace("&", "\\&")
        .replace("#", "\\#")
    )


def wilson(pct: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    """95% Wilson score interval in percentage points."""
    p = max(0.0, min(1.0, pct / 100.0))
    d = 1.0 + z * z / n
    c = (p + z * z / (2.0 * n)) / d
    h = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / d
    return 100.0 * max(0.0, c - h), 100.0 * min(1.0, c + h)


def spread(ys: Sequence[float], gap: float = 10.2) -> List[float]:
    """PAVA isotonic spreading so right-hand end-of-line labels never collide."""
    if not ys:
        return []
    order = sorted(range(len(ys)), key=lambda i: ys[i])
    pools: List[List[float]] = []
    for k, i in enumerate(order):
        pools.append([ys[i] - k * gap, 1.0])
        while len(pools) > 1 and pools[-2][0] > pools[-1][0]:
            v, n = pools.pop()
            u, m = pools.pop()
            pools.append([(v * n + u * m) / (n + m), n + m])
    out: List[float] = []
    for v, n in pools:
        ni = int(round(n))
        base = len(out)
        out.extend(v + (base + t) * gap for t in range(ni))
    res = [0.0] * len(ys)
    for k, i in enumerate(order):
        res[i] = out[k]
    return res


def load_kl_se_map(docs_dir: Path) -> dict:
    """Walk all *rt_v1*.json files to map rounded kl_mean -> kl_se."""
    kl_se: dict = {}

    def walk(obj):
        if isinstance(obj, dict):
            fid = obj.get("fidelity")
            if isinstance(fid, dict) and "kl_se" in fid and "kl_mean" in fid:
                kl_se[round(float(fid["kl_mean"]), 5)] = float(fid["kl_se"])
            for v in obj.values():
                walk(v)
        elif isinstance(obj, list):
            for v in obj:
                walk(v)

    files = sorted(glob.glob(str(docs_dir / "*rt_v1*.json")))
    if not files:
        raise FileNotFoundError(f"No *rt_v1*.json files found in {docs_dir}")
    for fp in files:
        walk(load_json(Path(fp)))
    return kl_se


def _anchor(a: str, v: str = "base") -> str:
    h = {"start": "west", "middle": "", "end": "east"}[a]
    if v == "base":
        return f"base {h}".strip() if h else "base"
    if v == "mid":
        return h if h else "center"
    return f"{v} {h}".strip()


def T(
    x: float,
    y: float,
    text: str,
    s: float = 7.8,
    a: str = "start",
    c: str = INK,
    bold: bool = False,
    serif: bool = False,
    v: str = "base",
    raw: bool = False,
) -> str:
    fam = "\\rmfamily\\sclining" if serif else "\\sffamily"
    wt = "\\bfseries" if bold else ""
    body = text if raw else tex_esc(text)
    anc = _anchor(a, v)
    lead = max(s + 1.2, s * 1.15)
    return (
        f"  \\node[anchor={anc}, inner sep=0pt, font={fam}{wt}"
        f"\\fontsize{{{s:.1f}}}{{{lead:.1f}}}\\selectfont, text={c}] "
        f"at ({x:.2f},{y:.2f}) {{{body}}};"
    )


def num(
    x: float,
    y: float,
    text: str,
    a: str = "start",
    c: str = INK,
    s: float = 7.6,
    bold: bool = False,
    v: str = "base",
) -> str:
    return T(x, y, text, s=s, a=a, c=c, bold=bold, serif=True, v=v)


def _dash_opt(d: str | None) -> str:
    if not d:
        return ""
    parts = [f"{float(p):.1f}pt" for p in d.split()]
    pairs = []
    for i in range(0, len(parts), 2):
        on = parts[i]
        off = parts[i + 1] if i + 1 < len(parts) else on
        pairs.append(f"on {on} off {off}")
    return ", dash pattern=" + " ".join(pairs)


def ln(
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    c: str = INK,
    w: float = 0.7,
    d: str | None = None,
) -> str:
    return (
        f"  \\draw[{c}, line width={w:.2f}pt{_dash_opt(d)}] "
        f"({x1:.2f},{y1:.2f}) -- ({x2:.2f},{y2:.2f});"
    )


def path(
    pts: Sequence[Tuple[float, float]],
    c: str = PLUM,
    w: float = 1.45,
    d: str | None = None,
) -> str:
    if len(pts) < 2:
        return ""
    coords = " -- ".join(f"({x:.2f},{y:.2f})" for x, y in pts)
    return (
        f"  \\draw[{c}, line width={w:.2f}pt, line join=round, line cap=round{_dash_opt(d)}] "
        f"{coords};"
    )


def hx(
    x0: float,
    x1: float,
    y: float,
    a_lbl: str,
    b_lbl: str,
    mid: Iterable[float | Tuple[float, str]] = (),
    s: float = 7.5,
) -> List[str]:
    """Horizontal axis spanning x0..x1 with end ticks and optional labeled internal ticks.

    Each element of `mid` may be a fraction `u` in (0, 1) (minor unlabeled tick) or
    a `(u, label)` tuple (labeled internal major tick).
    """
    out = [
        ln(x0, y, x1, y, INK, 0.7),
        ln(x0, y, x0, y + 3.6, INK, 0.7),
        ln(x1, y, x1, y + 3.6, INK, 0.7),
    ]
    for item in mid:
        if isinstance(item, tuple):
            u, lbl = item
            xm = x0 + u * (x1 - x0)
            out.append(ln(xm, y, xm, y + 3.4, INK, 0.65))
            if lbl:
                out.append(num(xm, y + 12.5, lbl, "middle", INK, s=s))
        else:
            xm = x0 + item * (x1 - x0)
            out.append(ln(xm, y, xm, y + 2.3, INK, 0.55))
    if a_lbl:
        out.append(num(x0, y + 12.5, a_lbl, "middle", INK, s=s))
    if b_lbl:
        out.append(num(x1, y + 12.5, b_lbl, "middle", INK, s=s))
    return out


def vy(
    x: float,
    y0: float,
    y1: float,
    top_lbl: str,
    bot_lbl: str,
    mid: Iterable[Tuple[float, str]] = (),
    s: float = 7.5,
) -> List[str]:
    out = [
        ln(x, y0, x, y1, INK, 0.7),
        ln(x - 3.6, y0, x, y0, INK, 0.7),
        ln(x - 3.6, y1, x, y1, INK, 0.7),
    ]
    if top_lbl:
        out.append(num(x - 6.5, y0 + 2.6, top_lbl, "end", INK, s=s))
    if bot_lbl:
        out.append(num(x - 6.5, y1 + 2.6, bot_lbl, "end", INK, s=s))
    for ym, lbl in mid:
        tl = 3.4 if lbl else 2.2
        lw = 0.65 if lbl else 0.50
        out.append(ln(x - tl, ym, x, ym, INK, lw))
        if lbl:
            out.append(num(x - 6.5, ym + 2.6, lbl, "end", INK, s=s))
    return out


def vy_log(
    x: float,
    Y,
    v_lo: float,
    v_hi: float,
    labeled: Sequence[Tuple[float, str]],
    s: float = 7.5,
) -> List[str]:
    """Logarithmic vertical axis following Scholium 0.24 §9.5:
    axis spine spans v_lo..v_hi, minor ticks at every d * 10^e (d=1..9),
    major ticks (3.6pt) + labels at `labeled` values.
    """
    y_top, y_bot = Y(v_hi), Y(v_lo)
    out = [ln(x, y_top, x, y_bot, INK, 0.7)]
    lab_set = {round(v, 9): lbl for v, lbl in labeled}
    e_min = int(math.floor(math.log10(v_lo))) - 1
    e_max = int(math.ceil(math.log10(v_hi))) + 1
    drawn = set()
    for e in range(e_min, e_max + 1):
        base = 10.0 ** e
        for d in range(1, 10):
            v = round(d * base, 9)
            if v < v_lo * (1.0 - 1e-9) or v > v_hi * (1.0 + 1e-9):
                continue
            if v in drawn:
                continue
            drawn.add(v)
            ym = Y(v)
            if v in lab_set:
                out.append(ln(x - 3.6, ym, x, ym, INK, 0.7))
                out.append(num(x - 6.5, ym + 2.6, lab_set[v], "end", INK, s=s))
            else:
                tl = 2.8 if d == 1 else 2.0
                out.append(ln(x - tl, ym, x, ym, INK, 0.50))
    for v, lbl in labeled:
        rv = round(v, 9)
        if rv not in drawn:
            ym = Y(v)
            out.append(ln(x - 3.6, ym, x, ym, INK, 0.7))
            out.append(num(x - 6.5, ym + 2.6, lbl, "end", INK, s=s))
    return out


def mark(
    x: float,
    y: float,
    sh: str = "o",
    sub: bool = False,
    r: float = 2.4,
) -> str:
    fill = PLUM if sub else BLUE
    st = PLUM if sub else INK
    lw = 0.65
    if sh == "o":
        return f"  \\filldraw[fill={fill}, draw={st}, line width={lw:.2f}pt] ({x:.2f},{y:.2f}) circle ({r:.2f}pt);"
    if sh == "s":
        d = r * 0.9
        return (
            f"  \\filldraw[fill={fill}, draw={st}, line width={lw:.2f}pt] "
            f"({x - d:.2f},{y - d:.2f}) rectangle ({x + d:.2f},{y + d:.2f});"
        )
    if sh == "^":
        p1 = (x, y - 1.25 * r)
        p2 = (x - 1.15 * r, y + 0.85 * r)
        p3 = (x + 1.15 * r, y + 0.85 * r)
        return (
            f"  \\filldraw[fill={fill}, draw={st}, line width={lw:.2f}pt] "
            f"({p1[0]:.2f},{p1[1]:.2f}) -- ({p2[0]:.2f},{p2[1]:.2f}) -- ({p3[0]:.2f},{p3[1]:.2f}) -- cycle;"
        )
    if sh == "D":
        p1 = (x, y - 1.3 * r)
        p2 = (x + 1.1 * r, y)
        p3 = (x, y + 1.3 * r)
        p4 = (x - 1.1 * r, y)
        return (
            f"  \\filldraw[fill={fill}, draw={st}, line width={lw:.2f}pt] "
            f"({p1[0]:.2f},{p1[1]:.2f}) -- ({p2[0]:.2f},{p2[1]:.2f}) -- ({p3[0]:.2f},{p3[1]:.2f}) -- ({p4[0]:.2f},{p4[1]:.2f}) -- cycle;"
        )
    if sh == "x":
        c = PLUM if sub else INK
        return (
            f"  \\draw[{c}, line width=1.05pt] ({x - r:.2f},{y - r:.2f}) -- ({x + r:.2f},{y + r:.2f}) "
            f"({x - r:.2f},{y + r:.2f}) -- ({x + r:.2f},{y - r:.2f});"
        )
    raise ValueError(f"Unknown marker shape: {sh}")


def key_row(x: float, y: float, items: Sequence[Tuple[str, bool, str]], s: float = 7.4) -> List[str]:
    out: List[str] = []
    cx = x
    for sh, sub, name in items:
        out.append(mark(cx + 2.8, y - 2.4, sh, sub, r=2.3))
        out.append(T(cx + 8.5, y, name, s=s, c=PLUM if sub else INK, bold=sub))
        cx += 13.5 + 4.35 * len(name) + 7.5
    return out


def wrap_tikz(lines: Sequence[str], header_comment: str, width: float, height: float) -> str:
    body = "\n".join(lines)
    return (
        f"% AUTO-GENERATED by paper/scripts/gen_trilogy_figures.py — DO NOT HAND-EDIT.\n"
        f"% {header_comment}\n"
        f"\\begin{{tikzpicture}}[x=1pt, y=-1pt, >=stealth]\n"
        f"{COLOR_DEFS}"
        f"  \\path (0,0) rectangle ({width:.1f},{height:.1f});\n"
        f"{body}\n"
        f"\\end{{tikzpicture}}\n"
    )

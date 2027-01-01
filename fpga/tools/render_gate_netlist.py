#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Renders real synthesized Xilinx UltraScale+ gate-level netlists from Yosys JSON
(`netlist_t16_a8.json`, `netlist_pe_a8.json`) strictly in the Scholium design
language (`scholium.cls`):
  - Ground: scpaper (#F5F5F1), zero framing boxes, zero rounded pills
  - 3-ink hierarchy:
      * LUT2..6 (select-add logic): scaccent (#5B2A6E) / scwashplum (#763E94)
      * CARRY4  (linear carry chain): scsecondary (#3F7366)
      * FDCE    (64-bit i64 regs): sccatslate (#1D4A86)
      * INV     (inverters): scgraphite (#8C9099)
  - Hairline rules: scink (#1B1D23), scrule (#C5C8CE), scgraphite (#8C9099)
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict, deque
from pathlib import Path
from typing import Dict, List, Set, Tuple

# Authentic scholium.cls palette
SC_PAPER    = "#F5F5F1"
SC_INK      = "#1B1D23"
SC_MUTED    = "#5A5F6A"
SC_RULE     = "#C5C8CE"
SC_GRAPHITE = "#8C9099"
SC_ACCENT   = "#5B2A6E"
SC_PLUM     = "#763E94"
SC_SLATE    = "#1D4A86"
SC_COMP     = "#9BBBDC"
SC_SAGE     = "#3F7366"

NODE_STYLE = {
    "LUT2":   (SC_PLUM,     0.42, SC_ACCENT, 0.7),
    "LUT3":   (SC_PLUM,     0.58, SC_ACCENT, 0.75),
    "LUT4":   (SC_PLUM,     0.74, SC_ACCENT, 0.8),
    "LUT5":   (SC_ACCENT,   0.88, SC_ACCENT, 0.85),
    "LUT6":   (SC_ACCENT,   1.00, SC_INK,    0.8),
    "CARRY4": (SC_SAGE,     0.92, SC_INK,    0.65),
    "FDCE":   (SC_SLATE,    0.92, SC_INK,    0.65),
    "INV":    (SC_GRAPHITE, 0.70, SC_MUTED,  0.6),
}


def extract_graph(json_path: Path, top_module: str):
    raw = json.loads(json_path.read_text())
    mod = raw["modules"][top_module]
    cells = mod["cells"]

    keep_types = {"LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6", "INV", "CARRY4", "FDCE", "FDPE", "FDRE", "FDSE"}
    node_ids: List[str] = []
    node_meta: Dict[str, dict] = {}
    bit_driver: Dict[int, str] = {}

    for cname, cinfo in cells.items():
        ctype = cinfo["type"]
        if ctype not in keep_types:
            continue
        cid = f"n{len(node_ids)}"
        node_ids.append(cid)
        pdirs = cinfo.get("port_directions", {})
        conns = cinfo.get("connections", {})
        in_bits, out_bits = [], []
        for pname, bits in conns.items():
            d = pdirs.get(pname, "input")
            int_bits = [b for b in bits if isinstance(b, int)]
            if d == "output":
                out_bits.extend(int_bits)
                for b in int_bits:
                    bit_driver[b] = cid
            else:
                if ctype.startswith("FD") and pname in ("C", "CLR", "PRE", "R", "S", "CE"):
                    continue
                in_bits.extend(int_bits)
        node_meta[cid] = {"id": cid, "type": ctype, "in_bits": in_bits, "is_ff": ctype.startswith("FD")}

    edges_set: Set[Tuple[str, str]] = set()
    adj: Dict[str, List[str]] = defaultdict(list)
    radj: Dict[str, List[str]] = defaultdict(list)

    for vid in node_ids:
        for b in node_meta[vid]["in_bits"]:
            uid = bit_driver.get(b)
            if uid is None or uid == vid or node_meta[uid]["is_ff"]:
                continue
            if (uid, vid) not in edges_set:
                edges_set.add((uid, vid))
                adj[uid].append(vid)
                radj[vid].append(uid)

    indeg = {u: len(radj[u]) for u in node_ids}
    depth = {u: 0 for u in node_ids}
    q = deque([u for u in node_ids if indeg[u] == 0])
    while q:
        u = q.popleft()
        for v in adj[u]:
            depth[v] = max(depth[v], depth[u] + 1)
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)

    max_comb = max((depth[u] for u in node_ids if not node_meta[u]["is_ff"]), default=0)
    has_ff = any(node_meta[u]["is_ff"] for u in node_ids)
    for u in node_ids:
        if node_meta[u]["is_ff"]:
            depth[u] = max_comb + 1

    num_layers = (max_comb + 2) if has_ff else (max_comb + 1)
    layers: List[List[str]] = [[] for _ in range(num_layers)]
    for u in node_ids:
        layers[depth[u]].append(u)
    for l in range(num_layers):
        layers[l].sort(key=lambda u: (node_meta[u]["type"], u))

    pos = {u: idx for l in range(num_layers) for idx, u in enumerate(layers[l])}
    for _ in range(6):
        for l in range(1, num_layers):
            layers[l].sort(key=lambda u: sum(pos[p] for p in radj[u]) / len(radj[u]) if radj[u] else pos[u])
            for idx, u in enumerate(layers[l]):
                pos[u] = idx
        for l in range(num_layers - 2, -1, -1):
            layers[l].sort(key=lambda u: sum(pos[s] for s in adj[u]) / len(adj[u]) if adj[u] else pos[u])
            for idx, u in enumerate(layers[l]):
                pos[u] = idx

    W, H = 980.0, 440.0
    pad_x, pad_top, pad_bot = 32.0, 34.0, 34.0
    usable_w = W - 2 * pad_x
    usable_h = H - pad_top - pad_bot

    nodes_out = []
    for l, layer in enumerate(layers):
        x = pad_x + (usable_w * l / max(1, num_layers - 1))
        n_l = len(layer)
        for i, u in enumerate(layer):
            y = pad_top + usable_h * ((i + 0.5) / max(1, n_l))
            nodes_out.append({"id": u, "t": node_meta[u]["type"], "l": l, "x": round(x, 1), "y": round(y, 1)})

    return {
        "module": top_module,
        "width": W,
        "height": H,
        "num_layers": num_layers,
        "num_nodes": len(nodes_out),
        "num_edges": len(edges_set),
        "counts": dict(sorted(Counter(node_meta[u]["type"] for u in node_ids).items())),
        "nodes": nodes_out,
        "edges": [[u, v] for (u, v) in sorted(edges_set)],
    }


def write_scholium_svg(graph: dict, out_path: Path, panel_letter: str, descriptor: str) -> None:
    W, H = int(graph["width"]), int(graph["height"])
    node_map = {n["id"]: n for n in graph["nodes"]}
    c = graph["counts"]
    lut_tot = sum(c.get(k, 0) for k in ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6"))

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
        f'  <rect width="{W}" height="{H}" fill="{SC_PAPER}"/>',
        # Authentic Scholium panel header: bold sans letter (no comma) + muted sans descriptor, NO box!
        f'  <text x="12" y="18" font-family="Hanken Grotesk, system-ui, -apple-system, sans-serif" font-size="13" font-weight="700" fill="{SC_INK}">{panel_letter}</text>',
        f'  <text x="27" y="18" font-family="Hanken Grotesk, system-ui, -apple-system, sans-serif" font-size="12.5" fill="{SC_MUTED}">{descriptor}</text>',
        f'  <text x="{W-12}" y="18" text-anchor="end" font-family="CommitMono, ui-monospace, Menlo, monospace" font-size="11.5" fill="{SC_MUTED}">{lut_tot} LUT · {c.get("CARRY4",0)} CARRY4 · {c.get("FDCE",0)} FDCE · <tspan fill="{SC_ACCENT}" font-weight="700">0 DSP48</tspan></text>',
    ]

    # Quiet dashed graphite layer ticks (matching fig_throughput.tex)
    for l in range(graph["num_layers"]):
        x = 32.0 + ((W - 64.0) * l / max(1, graph["num_layers"] - 1))
        lines.append(f'  <line x1="{x:.1f}" y1="30" x2="{x:.1f}" y2="{H-26}" stroke="{SC_GRAPHITE}" stroke-opacity="0.35" stroke-width="0.55" stroke-dasharray="2 2.5"/>')
        if graph["num_layers"] <= 10 or l % 3 == 0 or l == graph["num_layers"] - 1:
            lbl = "FF" if (l == graph["num_layers"] - 1 and "FDCE" in c) else f"L{l}"
            lines.append(f'  <text x="{x:.1f}" y="{H-10}" text-anchor="middle" font-family="Hanken Grotesk, system-ui, sans-serif" font-size="10.5" fill="{SC_MUTED}">{lbl}</text>')

    # Hairline nets
    lines.append(f'  <g fill="none" stroke="{SC_INK}" stroke-opacity="0.14" stroke-width="0.65">')
    for u, v in graph["edges"]:
        nu, nv = node_map[u], node_map[v]
        dx = (nv["x"] - nu["x"]) * 0.45
        lines.append(f'    <path d="M{nu["x"]},{nu["y"]} C{nu["x"]+dx:.1f},{nu["y"]} {nv["x"]-dx:.1f},{nv["y"]} {nv["x"]},{nv["y"]}"/>')
    lines.append('  </g>')

    # Gate primitives: sharp squares for CARRY4/FDCE, crisp circles for LUTs
    lines.append('  <g>')
    r = 2.7 if graph["num_nodes"] > 400 else 3.6
    for n in graph["nodes"]:
        fill, op, stk, sw = NODE_STYLE.get(n["t"], (SC_GRAPHITE, 0.7, SC_INK, 0.6))
        if n["t"] in ("CARRY4", "FDCE"):
            lines.append(f'    <rect x="{n["x"]-r:.1f}" y="{n["y"]-r:.1f}" width="{2*r:.1f}" height="{2*r:.1f}" fill="{fill}" fill-opacity="{op}" stroke="{stk}" stroke-width="{sw}"/>')
        else:
            lines.append(f'    <circle cx="{n["x"]}" cy="{n["y"]}" r="{r:.1f}" fill="{fill}" fill-opacity="{op}" stroke="{stk}" stroke-width="{sw}"/>')
    lines.append('  </g>')

    # Bottom hairline axis rule
    lines.append(f'  <line x1="12" y1="{H-24}" x2="{W-12}" y2="{H-24}" stroke="{SC_RULE}" stroke-width="0.6"/>')
    lines.append('</svg>')
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))


def write_scholium_tikz_appendix(g_t16: dict, g_pe: dict, out_path: Path) -> None:
    """Emit a native 489pt Scholium widefigure TikZ source with both Yosys gate graphs."""
    tex: List[str] = [
        "% Appendix Figure: Post-synthesis Xilinx UltraScale+ gate graphs from Yosys 0.72",
        "% Generated verbatim from netlist_t16_a8.json & netlist_pe_a8.json (synth_xilinx -family xcup -noiopad).",
        "% Exact 489pt (6.8in) Scholium widefigure, zero background gridlines, 3-ink hierarchy.",
        r"\begin{tikzpicture}[x=1pt,y=1pt]",
    ]

    def emit_panel(
        g: dict,
        letter: str,
        title: str,
        y_hdr: float,
        y_bot: float,
        y_top: float,
        y_axis: float,
        r_pt: float,
        edge_op: float,
        edge_lw: float,
    ) -> None:
        c = g["counts"]
        lut_tot = sum(c.get(k, 0) for k in ("LUT1", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6"))
        summary_parts = [f"{lut_tot}\\,LUT", f"{c.get('CARRY4', 0)}\\,CARRY4"]
        if c.get("FDCE", 0):
            summary_parts.append(f"{c['FDCE']}\\,FDCE")
        if c.get("INV", 0):
            summary_parts.append(f"{c['INV']}\\,INV")
        summary_str = " · ".join(summary_parts)

        tex.append(
            f"  \\node[anchor=west,font=\\sffamily\\bfseries\\fontsize{{9.0}}{{10.5}}\\selectfont,text=scink,inner sep=0pt] at (0,{y_hdr:.1f}) {{{letter}}};"
        )
        tex.append(
            f"  \\node[anchor=west,font=\\sffamily\\fontsize{{8.3}}{{10.0}}\\selectfont,text=scmuted,inner sep=0pt] at (10,{y_hdr:.1f}) {{{title}}};"
        )
        tex.append(
            f"  \\node[anchor=east,font=\\sffamily\\fontsize{{7.2}}{{8.6}}\\selectfont\\sclining,text=scmuted,inner sep=0pt] at (489,{y_hdr:.1f}) {{{summary_str} · \\textcolor{{scaccent}}{{\\textbf{{0\\,DSP48}}}}}};"
        )

        # Map original graph coords (x in [32, 948], y in [34, 406]) -> TikZ (x in [10, 479], y in [y_bot, y_top])
        x0_s, x1_s = 32.0, 948.0
        y0_s, y1_s = 34.0, 406.0
        tx0, tx1 = 10.0, 479.0

        def map_pt(nx: float, ny: float) -> Tuple[float, float]:
            tx = tx0 + (nx - x0_s) / (x1_s - x0_s) * (tx1 - tx0)
            # Invert Y so SVG top maps to TikZ top
            ty = y_top - (ny - y0_s) / (y1_s - y0_s) * (y_top - y_bot)
            return tx, ty

        nmap = {n["id"]: map_pt(n["x"], n["y"]) for n in g["nodes"]}

        # Detached range-frame depth axis (no background gridlines)
        nl = g["num_layers"]
        tex.append(f"  \\draw[scink,line width=0.7pt] ({tx0:.1f},{y_axis:.1f}) -- ({tx1:.1f},{y_axis:.1f});")
        tex.append(f"  \\draw[scink,line width=0.7pt] ({tx0:.1f},{y_axis:.1f}) -- ({tx0:.1f},{y_axis-3.2:.1f});")
        tex.append(f"  \\draw[scink,line width=0.7pt] ({tx1:.1f},{y_axis:.1f}) -- ({tx1:.1f},{y_axis-3.2:.1f});")
        for l in range(nl):
            lx = tx0 + (tx1 - tx0) * l / max(1, nl - 1)
            if 0 < l < nl - 1:
                if nl <= 10 or l % 3 == 0:
                    tex.append(f"  \\draw[scink,line width=0.5pt] ({lx:.1f},{y_axis:.1f}) -- ({lx:.1f},{y_axis-1.8:.1f});")
            if nl <= 10 or l % 3 == 0 or l == nl - 1:
                lbl = "FF" if (l == nl - 1 and c.get("FDCE", 0) > 0) else f"L{l}"
                tex.append(
                    f"  \\node[anchor=north,font=\\sffamily\\fontsize{{6.6}}{{7.8}}\\selectfont\\sclining,text=scmuted,inner sep=0pt] at ({lx:.1f},{y_axis-4.5:.1f}) {{{lbl}}};"
                )

        # Hairline Bézier nets batched inside a scope
        tex.append(f"  \\begin{{scope}}[scink,opacity={edge_op:.2f},line width={edge_lw:.2f}pt]")
        for u, v in g["edges"]:
            ux, uy = nmap[u]
            vx, vy = nmap[v]
            dx = (vx - ux) * 0.45
            tex.append(
                f"    \\draw ({ux:.1f},{uy:.1f}) .. controls ({ux+dx:.1f},{uy:.1f}) and ({vx-dx:.1f},{vy:.1f}) .. ({vx:.1f},{vy:.1f});"
            )
        tex.append("  \\end{scope}")

        # Gate primitives grouped by type for crispness and fast XeLaTeX compilation
        by_type: Dict[str, List[Tuple[float, float]]] = defaultdict(list)
        for n in g["nodes"]:
            by_type[n["t"]].append(nmap[n["id"]])

        style_tikz = {
            "INV":    ("circle", "scgraphite", 0.70, "scmuted",  0.30),
            "LUT2":   ("circle", "scwashplum", 0.42, "scaccent", 0.35),
            "LUT3":   ("circle", "scwashplum", 0.58, "scaccent", 0.35),
            "LUT4":   ("circle", "scwashplum", 0.74, "scaccent", 0.35),
            "LUT5":   ("circle", "scaccent",   0.88, "scaccent", 0.38),
            "LUT6":   ("circle", "scaccent",   1.00, "scink",    0.38),
            "CARRY4": ("square", "scsecondary", 0.92, "scink",   0.32),
            "FDCE":   ("square", "sccatslate",  0.92, "scink",   0.32),
        }
        for t in ("INV", "LUT2", "LUT3", "LUT4", "LUT5", "LUT6", "CARRY4", "FDCE"):
            pts = by_type.get(t)
            if not pts:
                continue
            shape, fillc, op, stkc, sw = style_tikz[t]
            tex.append(
                f"  \\begin{{scope}}[fill={fillc},fill opacity={op:.2f},draw={stkc},line width={sw:.2f}pt]"
            )
            if shape == "square":
                for px, py in pts:
                    tex.append(
                        f"    \\filldraw ({px-r_pt:.1f},{py-r_pt:.1f}) rectangle ({px+r_pt:.1f},{py+r_pt:.1f});"
                    )
            else:
                for px, py in pts:
                    tex.append(f"    \\filldraw ({px:.1f},{py:.1f}) circle ({r_pt:.2f}pt);")
            tex.append("  \\end{scope}")

    emit_panel(
        g_t16,
        letter="a",
        title=r"Shared $T_{16}$ generator (\texttt{twindragon\_t16\_builder}, 266 cells, 6 levels)",
        y_hdr=312.0,
        y_bot=192.0,
        y_top=300.0,
        y_axis=184.0,
        r_pt=1.55,
        edge_op=0.14,
        edge_lw=0.28,
    )

    tex.append(r"  \draw[scrule,line width=0.5pt] (0,167) -- (489,167);")

    emit_panel(
        g_pe,
        letter="b",
        title=r"Single H-Twist select-add PE (\texttt{twindragon\_htwist\_pe}, 565 cells, 28 levels to 64-bit \texttt{acc})",
        y_hdr=156.0,
        y_bot=36.0,
        y_top=144.0,
        y_axis=28.0,
        r_pt=1.12,
        edge_op=0.11,
        edge_lw=0.22,
    )

    # Compact unboxed Scholium key along bottom (y = 5.5)
    tex.extend([
        r"  % Inline Scholium key (unboxed)",
        r"  \filldraw[fill=scwashplum,fill opacity=0.68,draw=scaccent,line width=0.4pt] (3,5.5) circle (2.0pt);",
        r"  \node[anchor=west,font=\sffamily\fontsize{7.2}{8.6}\selectfont,text=scink,inner sep=0pt] at (8,5.5) {\texttt{LUT2}--\texttt{LUT6} (select-add logic)};",
        r"  \filldraw[fill=scsecondary,fill opacity=0.92,draw=scink,line width=0.4pt] (126,3.5) rectangle (130,7.5);",
        r"  \node[anchor=west,font=\sffamily\fontsize{7.2}{8.6}\selectfont,text=scink,inner sep=0pt] at (134,5.5) {\texttt{CARRY4} (linear carry chain)};",
        r"  \filldraw[fill=sccatslate,fill opacity=0.92,draw=scink,line width=0.4pt] (247,3.5) rectangle (251,7.5);",
        r"  \node[anchor=west,font=\sffamily\fontsize{7.2}{8.6}\selectfont,text=scink,inner sep=0pt] at (255,5.5) {\texttt{FDCE} (64-bit \texttt{i64} register wall)};",
        r"  \filldraw[fill=scgraphite,fill opacity=0.70,draw=scmuted,line width=0.35pt] (381,5.5) circle (1.8pt);",
        r"  \node[anchor=west,font=\sffamily\fontsize{7.2}{8.6}\selectfont,text=scmuted,inner sep=0pt] at (386,5.5) {\texttt{INV}};",
        r"  \node[anchor=east,font=\sffamily\bfseries\fontsize{7.2}{8.6}\selectfont,text=scaccent,inner sep=0pt] at (489,5.5) {0\,\texttt{DSP48} blocks inferred};",
        r"  \path (0,0) rectangle (489,318);",
        r"\end{tikzpicture}",
    ])

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(tex) + "\n")


def main():
    fpga = Path(__file__).resolve().parent.parent
    g_t16 = extract_graph(fpga / "build/netlist_t16_a8.json", "twindragon_t16_builder")
    g_pe  = extract_graph(fpga / "build/netlist_pe_a8.json",  "twindragon_htwist_pe")

    write_scholium_svg(g_t16, fpga / "figures/fig_gate_t16_a8.svg", "a", "Shared T16 generator (twindragon_t16_builder, 6 logic levels)")
    write_scholium_svg(g_pe,  fpga / "figures/fig_gate_pe_a8.svg",  "b", "Single H-Twist select-add lane (twindragon_htwist_pe, 28 levels to 64-bit acc)")
    write_scholium_tikz_appendix(g_t16, g_pe, fpga / "figures/fig_appendix_fpga_gates.tex")

    types = ["LUT2", "LUT3", "LUT4", "LUT5", "LUT6", "CARRY4", "FDCE", "INV"]
    t2i = {t: i for i, t in enumerate(types)}
    def pack(g):
        id2i = {n["id"]: i for i, n in enumerate(g["nodes"])}
        return {
            "m": g["module"], "nl": g["num_layers"], "c": g["counts"],
            "n": [[t2i.get(n["t"], 0), n["l"], int(round(n["x"])), int(round(n["y"]))] for n in g["nodes"]],
            "e": [[id2i[u], id2i[v]] for u, v in g["edges"]],
        }
    (fpga / "build/gate_packed.json").write_text(json.dumps({"T": types, "t16": pack(g_t16), "pe": pack(g_pe)}, separators=(",", ":")))
    print("Regenerated authentic Scholium gate SVGs, native TikZ appendix figure & packed JSON.")


if __name__ == "__main__":
    main()

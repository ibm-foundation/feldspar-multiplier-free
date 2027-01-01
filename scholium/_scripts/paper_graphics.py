#!/usr/bin/env python3
"""Put a graphic for each paper on docs/papers.html, in place of a picture of its first page.

Every graphic is computed from what the paper describes and uses the colors of the site.
Usage: python3 scholium/_scripts/paper_graphics.py
"""
import itertools, math, pathlib, re

PAGE = pathlib.Path(__file__).resolve().parents[2] / "docs/papers.html"
PLUM, BLUE, INK = "var(--accent)", "var(--comparand)", "var(--ink)"
f = lambda v: f"{v:.2f}".rstrip("0").rstrip(".").replace("-0", "0") if abs(v) < .005 else f"{v:.2f}".rstrip("0").rstrip(".")


def svg(label, body):
    return (f'<svg class="fig" viewBox="-100 -100 200 200" style="display:block;width:100%;max-width:15rem;height:auto;margin:0" '
            f'role="img" aria-label="{label}">{body}</svg>')


def htwist():
    """One complex coordinate of the H2-Twist code: the grid of odd numbers, and the same grid times -(1+i)."""
    odd = [-3, -1, 1, 3]
    a = [complex(x, y) for x in odd for y in odd]
    b = [-(1 + 1j) * z for z in a]
    k = 15.2
    def lines(turn, color):
        d = ""
        for v in odd:
            for p, q in ((complex(-3, v), complex(3, v)), (complex(v, -3), complex(v, 3))):
                p, q = p * turn * k, q * turn * k
                d += f"M{f(p.real)} {f(-p.imag)}L{f(q.real)} {f(-q.imag)}"
        return f'<path d="{d}" fill="none" stroke="{color}" stroke-width="1" opacity=".55"/>'
    dots = lambda pts, color, r: "".join(f'<circle cx="{f(z.real*k)}" cy="{f(-z.imag*k)}" r="{r}"/>' for z in pts).join((f'<g fill="{color}">', "</g>"))
    return svg("Two square grids of points, one turned by 45 degrees and larger by the square root of two",
               lines(-(1 + 1j), BLUE) + lines(1, PLUM) + dots(b, BLUE, 4.2) + dots(a, PLUM, 4.2))


def polytope():
    """The 600-cell, seen along the axis on which its 120 corners fall on four rings of thirty."""
    g = (1 + 5 ** .5) / 2
    vs = {tuple(s * 2 if i == j else 0 for i in range(4)) for j in range(4) for s in (1, -1)}
    vs |= set(itertools.product((1, -1), repeat=4))
    for p in itertools.permutations(range(4)):
        if sum(p[i] > p[j] for i in range(4) for j in range(i + 1, 4)) % 2 == 0:
            for s in itertools.product((1, -1), repeat=3):
                base = (s[0] * g, s[1], s[2] / g, 0)
                vs.add(tuple(base[p[i]] for i in range(4)))
    vs = sorted(vs); assert len(vs) == 120
    dot = lambda u, v: sum(x * y for x, y in zip(u, v))
    edges = [(i, j) for i in range(120) for j in range(i) if abs(dot(vs[i], vs[j]) - 2 * g) < 1e-9]; assert len(edges) == 720
    # an element of order 30: the product of the four mirrors of a simple system; its slow plane is the view
    import numpy as np
    roots = [np.array(v) / 2 for v in vs]
    w = np.array([1, .1372, .0191, .00257]); pos = [r for r in roots if r @ w > 0]
    simple = [r for r in pos if not any(any(np.allclose(r, c * p + d * q) for c in (1, g) for d in (1, g) if (c, d) != (0, 0)) for p, q in itertools.combinations(pos, 2)
              if not (np.allclose(p, r) or np.allclose(q, r)))]
    assert len(simple) == 4, len(simple)
    M = np.eye(4)
    for r in simple: M = M @ (np.eye(4) - 2 * np.outer(r, r))
    val, vec = np.linalg.eig(M)
    i = int(np.argmin(np.abs(val - np.exp(2j * math.pi / 30)))); assert abs(val[i] - np.exp(2j * math.pi / 30)) < 1e-9
    e = vec[:, i]; x, y = e.real / np.linalg.norm(e.real), e.imag / np.linalg.norm(e.imag)
    P = [(r @ x, r @ y) for r in roots]; R = max(math.hypot(*p) for p in P); P = [(a / R * 94, b / R * 94) for a, b in P]
    rad = [math.hypot(*p) for p in P]; rings = sorted({round(r, 3) for r in rad}); assert len(rings) == 4, rings
    groups = {}
    for a, b in edges: groups.setdefault(rad[a] + rad[b] > 105, []).append((a, b))
    out = ""
    for big, es in sorted(groups.items()):
        out += f'<path d="{"".join(f"M{f(P[a][0])} {f(P[a][1])}L{f(P[b][0])} {f(P[b][1])}" for a, b in es)}" fill="none" stroke="{BLUE if big else PLUM}" stroke-width=".45" opacity=".75"/>'
    out += f'<g fill="{PLUM}">' + "".join(f'<circle cx="{f(a)}" cy="{f(b)}" r="1.7"/>' for a, b in P) + "</g>"
    return svg("The 600-cell in projection: 120 points on four rings, joined by 720 lines", out)


def dragon():
    """All sums of 12 digits 0 or 1 in base -(1+i): the twindragon. The two leading digits say which of four copies a point is in."""
    n, base = 12, -(1 + 1j)
    cells = {}
    for m in range(1 << n):
        z = sum(base ** k for k in range(n) if m >> k & 1); cells[(round(z.real), round(z.imag))] = m >> (n - 2)
    assert len(cells) == 1 << n
    turn = 1 / base ** n
    xs = [complex(a + u, b + v) * turn for a, b in cells for u in (0, 1) for v in (0, 1)]
    x0, x1, y0, y1 = min(z.real for z in xs), max(z.real for z in xs), min(z.imag for z in xs), max(z.imag for z in xs)
    k = 190 / max(x1 - x0, y1 - y0); mid = complex(x0 + x1, y0 + y1) / 2
    def spot(p): z = (complex(*p) * turn - mid) * k; return f"{f(z.real)} {f(-z.imag)}"
    out = ""
    for part, (color, op) in enumerate(((PLUM, 1), (PLUM, .55), (BLUE, 1), (BLUE, .55))):
        nxt = {}
        for (a, b), m in cells.items():
            if m != part: continue
            for p, q, nb in (((a, b), (a + 1, b), (a, b - 1)), ((a + 1, b), (a + 1, b + 1), (a + 1, b)), ((a + 1, b + 1), (a, b + 1), (a, b + 1)), ((a, b + 1), (a, b), (a - 1, b))):
                if cells.get(nb) != part: nxt.setdefault(p, []).append(q)
        d = ""
        while nxt:
            start = p = next(iter(nxt)); path = [p]; old = None
            while True:
                q = nxt[p].pop(0)
                if not nxt[p]: del nxt[p]
                if q == start: break
                step = (q[0] - p[0], q[1] - p[1])
                if step == old: path[-1] = q
                else: path.append(q)
                old, p = step, q
            d += "M" + "L".join(spot(p) for p in path) + "Z"
        out += f'<path d="{d}" fill="{color}" opacity="{op}" fill-rule="evenodd"/>'
    return svg("The twindragon, a fractal shape, in four smaller copies of itself", out)


def adders():
    """Sixteen signed sums of four inputs: two numbers make four sums, and a pair of those makes one entry of the table."""
    X = (-84, -14, 84)
    col = lambda n, x, h: [(x, -h + 2 * h * i / (n - 1)) for i in range(n)]
    ins, mid, out = col(4, X[0], 66), col(8, X[1], 84), col(16, X[2], 90)
    def wire(p, q): h = (q[0] - p[0]) / 2; return f"M{f(p[0])} {f(p[1])}C{f(p[0]+h)} {f(p[1])} {f(q[0]-h)} {f(q[1])} {f(q[0])} {f(q[1])}"
    up = "".join(wire(ins[i], mid[m]) for i in (0, 1) for m in range(4)) + "".join(wire(mid[m], out[4 * m + j]) for m in range(4) for j in range(4))
    lo = "".join(wire(ins[i], mid[m]) for i in (2, 3) for m in range(4, 8)) + "".join(wire(mid[4 + j], out[4 * m + j]) for m in range(4) for j in range(4))
    dots = lambda ps, r, c: f'<g fill="{c}">' + "".join(f'<circle cx="{f(x)}" cy="{f(y)}" r="{r}"/>' for x, y in ps) + "</g>"
    body = "".join(f'<path d="{d}" fill="none" stroke="{c}" stroke-width="1" opacity=".8"/>' for d, c in ((lo, BLUE), (up, PLUM)))
    return svg("A network of adders: four inputs, eight sums of two, and sixteen sums of four",
               body + dots(ins[:2] + mid[:4], 4.2, PLUM) + dots(ins[2:] + mid[4:], 4.2, BLUE) + dots(out, 3.2, INK))


s = PAGE.read_text()
art = [htwist(), polytope(), dragon(), adders()]
pics = list(re.finditer(r'<div class="pic">.*?</figure>\n</div>', s, re.S)); assert len(pics) == 4
for m, a in reversed(list(zip(pics, art))):
    s = s[:m.start()] + f'<div class="pic"><figure class="">\n{a}\n</figure>\n</div>' + s[m.end():]
while '<symbol id="sheet-' in s:  # the pictures of the first pages, and letters that only they used
    i = s.index('<symbol id="sheet-'); s = s[:i] + s[s.index("</symbol>", i) + 9:]
used = set(re.findall(r'href="#([\w-]+)"', s))
def drop(m): return m[0] if m[1] in used else ""
s = re.sub(r'<(?:path|symbol) id="(g\d+-\d+)"[^>]*(?:/>|>.*?</symbol>)', drop, s)
PAGE.write_text(s); print(len(s), [len(a) for a in art])

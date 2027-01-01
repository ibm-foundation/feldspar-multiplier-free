#!/usr/bin/env python3
"""Draw the small figures of README.md into docs/readme, light and dark.

GitHub does not load fonts for an SVG, so all text is written as outlines.
Usage: python3 scholium/_scripts/readme_figures.py SCHOLIUM FONT_FOLDER
"""
import html, pathlib, re, subprocess, sys
from fontTools.ttLib import TTFont
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen

ROOT = pathlib.Path(__file__).resolve().parents[2]
SRC, OUT, WIDTH = ROOT / "scholium/readme-figures.dj", ROOT / "docs/readme", 300
engine, fonts = sys.argv[1], pathlib.Path(sys.argv[2])


def load(name, feature=None):
    font = TTFont(fonts / name)
    subs = {}
    if feature:
        gsub = font["GSUB"].table
        for rec in gsub.FeatureList.FeatureRecord:
            if rec.FeatureTag == feature:
                for i in rec.Feature.LookupListIndex:
                    for st in gsub.LookupList.Lookup[i].SubTable:
                        subs.update(getattr(getattr(st, "ExtSubTable", st), "mapping", {}))
    return font, font.getGlyphSet(), font.getBestCmap(), subs


FACES = {"Hanken Grotesk": load("HankenGrotesk-400.ttf"), "Libertinus Serif": load("LibertinusSerif-Regular.otf", "onum")}


def outline(m):
    at = dict(re.findall(r'([\w-]+)="([^"]*)"', m[1]))
    font, glyphs, cmap, subs = FACES[at["font-family"].strip("'")]
    k = float(at["font-size"]) / font["head"].unitsPerEm
    names = [subs.get(cmap[ord(c)], cmap[ord(c)]) for c in html.unescape(re.sub(r"<[^>]+>", "", m[2])).strip()]
    width = sum(glyphs[n].width for n in names) * k
    x = float(at["x"]) - {"start": 0, "middle": width / 2, "end": width}[at.get("text-anchor", "start")]
    pen = SVGPathPen(glyphs, ntos=lambda v: f"{v:.2f}".rstrip("0").rstrip("."))
    for n in names:
        glyphs[n].draw(TransformPen(pen, (k, 0, 0, -k, x, float(at["y"]))))
        x += glyphs[n].width * k
    return f'<path d="{pen.getCommands()}" fill="{at["fill"]}"/>'


OUT.mkdir(exist_ok=True)
for name in re.findall(r"^\{#(\w+)\}$", SRC.read_text(), re.M):
    for dark in (False, True):
        f = OUT / f"{name}{'-dark' if dark else ''}.svg"
        subprocess.run([engine, "draw", str(SRC), "--figure", name, "--width", str(WIDTH), "--out", str(f)] + ["--dark"] * dark, check=True)
        s = re.sub(r"<text\b([^>]*)>(.*?)</text>", outline, f.read_text(), flags=re.S)
        s = re.sub(r'(width|height)="([\d.]+)pt"', r'\1="\2"', s)
        if dark:  # the page on GitHub is darker than the engine's own
            s = re.sub(r"(--wash-\w+:rgba\(\d+,\d+,\d+,)0\.1\d\)", r"\g<1>0.45)", s)
        f.write_text(s)

#!/usr/bin/env python3
"""Build docs/feldspar-codec-spec-v2.pdf from docs/feldspar-codec-spec-v2.md.

The markdown file is the source of record; this script renders it as a
formal specification PDF (title block, table of contents, numbered pages,
tables, code blocks). Pure stdlib + reportlab; macOS system fonts.

    python3 docs/build_spec_pdf.py [in.md] [out.pdf]
"""
import os
import re
import sys

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import inch
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (BaseDocTemplate, CondPageBreak, Frame,
                                KeepTogether, PageBreak, PageTemplate,
                                Paragraph, Spacer, Table, TableStyle)
from reportlab.platypus.tableofcontents import TableOfContents

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "feldspar-codec-spec-v2.md")
OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "feldspar-codec-spec-v2.pdf")

# ---- fonts ------------------------------------------------------------------
FONTS = {
    "Body":     ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", None),
    "BodyBold": ("/System/Library/Fonts/Supplemental/Arial Bold.ttf", None),
    "BodyIt":   ("/System/Library/Fonts/Supplemental/Arial Italic.ttf", None),
    "Mono":     ("/System/Library/Fonts/Menlo.ttc", 0),
    "MonoBold": ("/System/Library/Fonts/Menlo.ttc", 1),
}
for name, (path, idx) in FONTS.items():
    if idx is None:
        pdfmetrics.registerFont(TTFont(name, path))
    else:
        pdfmetrics.registerFont(TTFont(name, path, subfontIndex=idx))
pdfmetrics.registerFontFamily("Body", normal="Body", bold="BodyBold",
                              italic="BodyIt", boldItalic="BodyBold")


def audit_coverage(text):
    """Fail loudly if any character lacks a glyph in the fonts that render it."""
    missing = {}
    for fname in ("Body", "BodyBold", "Mono"):
        cmap = pdfmetrics.getFont(fname).face.charToGlyph
        for ch in sorted(set(text)):
            if ch in "\n\r\t" or ord(ch) < 32:
                continue
            if ord(ch) not in cmap:
                missing.setdefault(fname, []).append(f"U+{ord(ch):04X} {ch!r}")
    return missing


# ---- styles -----------------------------------------------------------------
S = dict(
    Title=ParagraphStyle("Title", fontName="BodyBold", fontSize=20, leading=24,
                         spaceAfter=6),
    Meta=ParagraphStyle("Meta", fontName="Body", fontSize=10, leading=14,
                        textColor=colors.HexColor("#444444"), spaceAfter=14),
    H1=ParagraphStyle("H1", fontName="BodyBold", fontSize=14, leading=18,
                      spaceBefore=18, spaceAfter=6,
                      textColor=colors.HexColor("#111111")),
    H2=ParagraphStyle("H2", fontName="BodyBold", fontSize=11.5, leading=15,
                      spaceBefore=12, spaceAfter=4),
    Body=ParagraphStyle("Body", fontName="Body", fontSize=9.5, leading=13.5,
                        spaceAfter=6),
    Bullet=ParagraphStyle("Bullet", fontName="Body", fontSize=9.5,
                          leading=13.5, leftIndent=16, bulletIndent=6,
                          spaceAfter=3),
    NumItem=ParagraphStyle("NumItem", fontName="Body", fontSize=9.5,
                           leading=13.5, leftIndent=18, spaceAfter=3),
    Code=ParagraphStyle("Code", fontName="Mono", fontSize=8.2, leading=11,
                        backColor=colors.HexColor("#F4F4F2"),
                        borderPadding=6, leftIndent=8, rightIndent=8,
                        spaceBefore=4, spaceAfter=8),
    TCell=ParagraphStyle("TCell", fontName="Body", fontSize=8.4, leading=11),
    TCellMono=ParagraphStyle("TCellMono", fontName="Mono", fontSize=7.8,
                             leading=10.5),
    THead=ParagraphStyle("THead", fontName="BodyBold", fontSize=8.4,
                         leading=11),
    TOCH1=ParagraphStyle("TOCH1", fontName="Body", fontSize=9.5, leading=14,
                         leftIndent=6),
    TOCH2=ParagraphStyle("TOCH2", fontName="Body", fontSize=8.8, leading=12,
                         leftIndent=22, textColor=colors.HexColor("#333333")),
)

USABLE = letter[0] - 2 * 0.9 * inch


def esc(t):
    return t.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def inline(t):
    """Markdown inline -> reportlab intra-paragraph markup."""
    t = esc(t)
    t = re.sub(r"`([^`]+)`",
               r'<font face="Mono" size="8.2" backColor="#F4F4F2">\1</font>', t)
    t = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", t)
    t = re.sub(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])", r"<i>\1</i>", t)
    t = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (<i>\2</i>)", t)
    return t


class SpecDoc(BaseDocTemplate):
    def afterFlowable(self, fl):
        if isinstance(fl, Paragraph) and fl.style.name in ("H1", "H2"):
            level = 0 if fl.style.name == "H1" else 1
            text = fl.getPlainText()
            key = re.sub(r"\W+", "-", text)[:60]
            self.canv.bookmarkPage(key)
            self.notify("TOCEntry", (level, text, self.page, key))


def page_decor(canv, doc):
    canv.saveState()
    canv.setFont("Body", 7.5)
    canv.setFillColor(colors.HexColor("#666666"))
    canv.drawString(0.9 * inch, 0.55 * inch,
                    "Feldspar Codec Specification · fsm-2 · v2.1")
    canv.drawRightString(letter[0] - 0.9 * inch, 0.55 * inch,
                         f"Page {doc.page}")
    canv.restoreState()


def make_table(header, rows, mono_cols=()):
    ncol = len(header)
    data = [[Paragraph(inline(h), S["THead"]) for h in header]]
    for r in rows:
        cells = []
        for j, c in enumerate(r):
            style = S["TCellMono"] if j in mono_cols else S["TCell"]
            cells.append(Paragraph(inline(c), style))
        data.append(cells)
    # width proportional to the longest cell text per column, but never
    # narrower than the longest unbreakable word (identifiers must not
    # split mid-word)
    def longest_word(j):
        words = []
        for r in [header] + rows:
            if j < len(r):
                words += re.split(r"[\s/]+", re.sub(r"[`*]", "", r[j]))
        return max((len(w) for w in words), default=1)
    lens = [max(len(header[j]), *(len(r[j]) for r in rows)) if rows
            else len(header[j]) for j in range(ncol)]
    total = sum(lens)
    minw = [max(0.55 * inch, longest_word(j) * 5.0 + 10) for j in range(ncol)]
    widths = [max(minw[j], USABLE * lens[j] / total) for j in range(ncol)]
    over = sum(widths) - USABLE
    if over > 0:
        slack = [max(widths[j] - minw[j], 0) for j in range(ncol)]
        tslack = sum(slack) or 1
        widths = [widths[j] - over * slack[j] / tslack for j in range(ncol)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#BBBBBB")),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#E9E9E6")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#F7F7F5")]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("TOPPADDING", (0, 0), (-1, -1), 2.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def parse(md):
    story = []
    lines = md.split("\n")
    i = 0
    first_h1 = True
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("```") or (ln.startswith("    ") and ln.strip()):
            # code block (fenced or indented)
            block = []
            if ln.startswith("```"):
                i += 1
                while i < len(lines) and not lines[i].startswith("```"):
                    block.append(lines[i]); i += 1
                i += 1
            else:
                while i < len(lines) and (lines[i].startswith("    ")
                                          or not lines[i].strip()):
                    if not lines[i].strip() and (i + 1 == len(lines) or
                                                 not lines[i + 1].startswith("    ")):
                        break
                    block.append(lines[i][4:] if lines[i].startswith("    ")
                                 else ""); i += 1
            while block and not block[-1].strip():
                block.pop()
            txt = "<br/>".join(esc(b).replace(" ", "&nbsp;") for b in block)
            story.append(Paragraph(txt, S["Code"]))
            continue
        if ln.startswith("|") and i + 1 < len(lines) and \
           re.match(r"^\|[\s:|-]+\|?\s*$", lines[i + 1]):
            header = [c.strip() for c in ln.strip().strip("|").split("|")]
            i += 2
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in
                             lines[i].strip().strip("|").split("|")])
                i += 1
            mono = tuple(j for j in range(len(header))
                         if all(re.fullmatch(r"[0-9()\s,/x*+-]*", r[j]) and
                                any(ch.isdigit() for ch in r[j])
                                for r in rows if j < len(r) and r[j]))
            story.append(make_table(header, rows, mono_cols=mono))
            story.append(Spacer(1, 6))
            continue
        if ln.startswith("# "):
            if first_h1:
                story.append(Paragraph(inline(ln[2:]), S["Title"]))
                first_h1 = False
            else:
                # never orphan a heading at the bottom of a page: break
                # early unless the heading plus ~3 body lines still fit
                story.append(CondPageBreak(1.05 * inch))
                story.append(Paragraph(inline(ln[2:]), S["H1"]))
            i += 1
            continue
        if ln.startswith("## "):
            story.append(CondPageBreak(1.05 * inch))
            story.append(Paragraph(inline(ln[3:]), S["H1"]))
            i += 1
            continue
        if ln.startswith("### "):
            story.append(CondPageBreak(0.9 * inch))
            story.append(Paragraph(inline(ln[4:]), S["H2"]))
            i += 1
            continue
        if re.match(r"^\s*[-*] ", ln):
            item = [re.sub(r"^\s*[-*] ", "", ln)]
            i += 1
            while i < len(lines) and re.match(r"^\s{2,}\S", lines[i]) and \
                    not re.match(r"^\s*[-*] ", lines[i]):
                item.append(lines[i].strip()); i += 1
            story.append(Paragraph(inline(" ".join(item)), S["Bullet"],
                                   bulletText="•"))
            continue
        m = re.match(r"^(\d+)\. ", ln)
        if m:
            item = [ln[m.end():]]
            i += 1
            while i < len(lines) and re.match(r"^\s{2,}\S", lines[i]) and \
                    not re.match(r"^\s*(\d+\.|[-*]) ", lines[i]):
                item.append(lines[i].strip()); i += 1
            story.append(Paragraph(f"<b>{m.group(1)}.</b> " +
                                   inline(" ".join(item)), S["NumItem"]))
            continue
        if ln.startswith("Document:"):
            story.append(Paragraph(inline(ln), S["Meta"]))
            i += 1
            continue
        if not ln.strip():
            i += 1
            continue
        # paragraph: join soft-wrapped lines
        para = [ln]
        i += 1
        while i < len(lines) and lines[i].strip() and \
                not re.match(r"^(#|\||```|    |\s*[-*] |\d+\. )", lines[i]):
            para.append(lines[i]); i += 1
        story.append(Paragraph(inline(" ".join(para)), S["Body"]))
    return story


def main():
    md = open(SRC).read()
    missing = audit_coverage(md)
    if missing:
        for f, chars in missing.items():
            print(f"FONT COVERAGE {f}: missing {chars}")
        sys.exit(1)

    doc = SpecDoc(OUT, pagesize=letter,
                  leftMargin=0.9 * inch, rightMargin=0.9 * inch,
                  topMargin=0.8 * inch, bottomMargin=0.85 * inch,
                  title="Feldspar Codec Specification (fsm-2) v2.1",
                  author="feldspar-multiplier-free")
    frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height,
                  id="main")
    doc.addPageTemplates([PageTemplate(id="page", frames=[frame],
                                       onPage=page_decor)])

    body = parse(md)
    toc = TableOfContents()
    toc.levelStyles = [S["TOCH1"], S["TOCH2"]]
    # title block (first Title + Meta), then TOC, then the rest
    head, rest = body[:2], body[2:]
    story = head + [Spacer(1, 10),
                    Paragraph("Contents", S["H1"]), toc, PageBreak()] + rest
    doc.multiBuild(story)
    print(f"wrote {OUT} ({os.path.getsize(OUT)} bytes, {doc.page} pages)")


if __name__ == "__main__":
    main()

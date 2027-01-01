#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""Render native Scholium engine figures as transparent, cropped vector PDFs for arXiv LaTeX.

Uses `scholium pages` (embedded Libertinus Serif + Hanken Grotesk subsets),
strips the full-page paper rectangle on Page 2 so the vector figure has a
transparent background, extracts Page 2 via Ghostscript pdfwrite, and crops
tightly with `pdfcrop --margins 2`.
"""
import pathlib
import re
import subprocess
import tempfile
import zlib

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA = REPO / "scholium" / "data"
OUT = REPO / "paper" / "figures"
SCHOLIUM = pathlib.Path.home() / ".cache/scholium/current/scholium"
PDFCROP = "/Library/TeX/texbin/pdfcrop"
GS = "/opt/homebrew/bin/gs"


def tsv(name: str) -> str:
    return (DATA / name).read_text().strip()


FIGURES = {
    "sc_p1_rd_htwist": f"""{{#rd-htwist}}
``` figure
line rd-htwist-data
x order "digit order K"
y "gap below Shannon bound, dB"
subject htwist "H-Twist" "H-Twist"
target d4box "D4* box code" "D4* box"
comparand scalar "Scalar odd-int" "Scalar"
wash htwist d4box
```

{{#rd-htwist-data}}
``` tsv
{tsv('rd_gap_htwist.tsv')}
```
""",
    "sc_p1_stages": f"""{{#stages-fig}}
``` figure
line stages-data
x bpw "body bits per weight"
y "WikiText-2 PPL above BF16"
subject gauge_ldlq "LDLQ + gauge" "Gauge"
target full_ldlq "Hessian full-LDLQ" "LDLQ"
comparand zero_cal "No calibration" "No cal"
level 0.409 "OCP MXFP4 (4.25b)"
wash gauge_ldlq full_ldlq
```

{{#stages-data}}
``` tsv
{tsv('qwen30b_stages_line.tsv')}
```
""",
    "sc_p1_cayley_neg": f"""{{#cayley-neg}}
``` figure
line cayley-data
x bpw "body bits per weight"
y "WikiText-2 perplexity"
subject gauge_ldlq "Hessian LDLQ + gauge" "Gauge"
target zero_cal "No calibration (RHT)" "No cal"
comparand cayley_unw "Unweighted Cayley" "Cayley"
level 7.649 "BF16"
wash gauge_ldlq cayley_unw
```

{{#cayley-data}}
``` tsv
{tsv('qwen30b_cayley_neg.tsv')}
```
""",
    "sc_p2_rd_sub2": f"""{{#rd-sub2 .wide}}
``` figure
bars rd-sub2-data
name code
value gap "gap below Shannon bound"
first least
subject "Twindragon-24" "Td-24"
subject "Twindragon-600" "Td-600"
target "2-bit scalar" "2b scalar"
```

{{#rd-sub2-data}}
``` tsv
{tsv('rd_gap_sub2.tsv')}
```
""",
    "sc_p2_poly_slope": f"""{{#poly-slope}}
``` figure
slope poly-slope-data
from blockwise "Blockwise"
to distilled "Distilled"
y "4-domain perplexity"
name code
subject "Twindragon-24" "Td-24"
```

{{#poly-slope-data}}
``` tsv
{tsv('polytope_30b_slope.tsv')}
```
""",
    "sc_p2_cal_mix": f"""{{#cal-mix .wide}}
``` figure
dots cal-mix-data
name recipe
value mean "3-task mean accuracy"
from lo to hi
spread "+/- 1.96 SE"
first greatest
subject "Uniform 8-domain, 960 seqs (lr 4e-4)" "Unif8, 960"
subject "Uniform 8-domain, 1,440 seqs (lr 2e-4)" "Unif8, 1440"
target "Uniform 8-domain, 480 seqs" "Unif8, 480"
short "Broad knowledge mix, 480 seqs" "Broad, 480"
short "75% on-policy mix, 480 seqs" "75% on-pol."
short "100% on-policy mix, 480 seqs" "100% on-pol."
```

{{#cal-mix-data}}
``` tsv
{tsv('polytope_cal_mix.tsv')}
```
""",
    "sc_p3_nmp_flow": """{#nmp-flow .wide}
``` diagram
flow
lane "Host"
  outside host "Host CPU" "broadcasts x once"
lane "Near-memory (128 PEs)"
  do csr "BAR0 CSR & broadcast" "1,750 LUT"
  do rht "Online RHT-64" "7 cycles, 0 DSP"
  do tbl "Shared T16/T24 butterfly" "20 adders, 162 LUT"
  do pe "32 select-add PEs / ch" "exact int64 accum."
  store mem "Local HBM / DRAM" "64 B cachelines"
host > csr "x"
csr > rht > tbl > pe
pe > host "int64 result y"
mem > pe "local weights"
main host csr rht tbl pe
mark tbl pe
```
""",
    "sc_p3_hw_link": f"""{{#hw-link}}
``` figure
line hw-link-data
x dim "matrix dimension d"
y "traffic per matvec, KiB"
subject local_kib "Local memory reads" "Local"
target link_a16_kib "Host link (A16/i64)" "Link A16"
comparand link_a8_kib "Host link (A8/i32)" "Link A8"
wash local_kib link_a16_kib
```

{{#hw-link-data}}
``` tsv
{tsv('hw_link_traffic.tsv')}
```
""",
    "sc_p3_hw_stage": f"""{{#hw-luts .held}}
``` figure
bars hw-luts-data
name module
value luts "pre-layout LUTs per channel"
first greatest
subject "32 select-add PEs" "32 PEs"
```

{{#hw-luts-data}}
``` tsv
{tsv('hw_lut_modules.tsv')}
```

{{#hw-scale .held}}
``` figure
bars hw-scale-data
name config
value vu47p "share of XCVU47P LUTs"
first least
subject "4 channels (128 PEs, co-sim)" "4 channels (128 PEs)"
```

{{#hw-scale-data}}
``` tsv
{tsv('hw_channel_scale.tsv')}
```

{{#hw-stage .wide .fresh}}
``` stage
together hw-luts hw-scale
order hw-luts hw-scale
panel hw-luts "LUTs per channel by module"
panel hw-scale "Share of XCVU47P capacity"
```
""",
    "sc_p3_octave_ablation": f"""{{#p3-oct}}
``` figure
line p3-oct-data
x tail "tail length T"
y "W-SQNR vs. rate-matched H-Twist, dB"
subject oct15_fixed "Oct1.5 (120h) fixed bpw" "Oct1.5 fixed"
target oct15_enum "Oct1.5 (120h) enum bpw" "Oct1.5 enum"
comparand oct2_fixed "Original Oct2 (192h) fixed" "Oct2 fixed"
level 0.0 "H-Twist baseline"
wash oct15_fixed oct2_fixed
points
```

{{#p3-oct-data}}
``` tsv
{tsv('p3_octave_ablation.tsv')}
```
""",
    "sc_p3_emit_sqnr": f"""{{#p3-emit}}
``` figure
line p3-emit-data
x terms "emitted terms per 4-element chunk"
y "SQNR vs. exact FP32, dB"
subject c4g "Td-C4g-I8 (3.75b)" "C4g-I8"
target act "Activation only (~8 dB/term)" "Act only"
comparand c3g "Td-C3g (3.25b)" "C3g"
comparand c2g "Td-C2g (2.75b)" "C2g"
comparand c0 "Td-C0 (2.00b)" "C0"
points
```

{{#p3-emit-data}}
``` tsv
{tsv('p3_emit_sqnr.tsv')}
```
""",
    "sc_p3_2x2_speed": f"""{{#p3-cpu-bars .held}}
``` figure
bars p3-cpu-data
name profile
value tps "0-float NEON body decode, tok/s"
first greatest
subject "Td-24 (1.62b)" "Td-24"
subject "Td-C0-O15 (1.88b)" "C0-O15"
subject "Td-C2g-O15 (2.62b)" "C2g-O15"
subject "Td-C3g-O15 (3.12b)" "C3g-O15"
target "Td-h2 (2.38b)" "Td-h2"
```

{{#p3-cpu-data}}
``` tsv
{tsv('p3_2x2_coded_cpu.tsv')}
```

{{#p3-gpu-bars .held}}
``` figure
bars p3-gpu-data
name profile
value tps "Hybrid Metal GPU decode, tok/s"
first greatest
subject "Td-24 (1.62b)" "Td-24"
subject "Td-C2g-O15 (2.62b)" "C2g-O15"
subject "Td-C3g-O15 (3.12b)" "C3g-O15"
target "Td-h2 (2.38b)" "Td-h2"
```

{{#p3-gpu-data}}
``` tsv
{tsv('p3_2x2_metal_gpu.tsv')}
```

{{#p3-speed-stage .wide .fresh}}
``` stage
together p3-cpu-bars p3-gpu-bars
order p3-cpu-bars p3-gpu-bars
panel p3-cpu-bars "0-float NEON CPU (2 terms/ch, 0 floats)"
panel p3-gpu-bars "Hybrid FP + Metal GPU (bit-packed)"
```
""",
    "sc_p3_qwen17b_ladder": f"""{{#p3-qwen .wide}}
``` figure
bars p3-qwen-data
name config
value ppl "WikiText-2 perplexity (40 x 2048)"
first least
subject "Td-C3g-O15 E2E-KL (3.12b)" "C3g-O15 KL"
subject "Td-C2g-O15 E2E-KL (2.62b)" "C2g-O15 KL"
subject "Td-C4g-O15 Pow2 (3.56b)" "C4g-O15 Pow2"
target "BF16 reference (16.0b)" "BF16"
```

{{#p3-qwen-data}}
``` tsv
{tsv('p3_qwen17b_stages.tsv')}
```
""",
}


def strip_paper_rect(pdf_bytes: bytes) -> bytes:
    """Remove `0 0 612 792 re f` full-page paper background from compressed streams."""
    pattern = re.compile(
        rb'(/Filter\s*/FlateDecode\s*/Length\s+)(\d+)(\s*>>\s*stream\r?\n)(.*?)(\r?\nendstream)',
        re.S,
    )

    def repl(m: re.Match) -> bytes:
        raw = m.group(4)
        try:
            dec = zlib.decompress(raw)
        except Exception:
            return m.group(0)
        if b"0 0 612 792 re f" not in dec:
            return m.group(0)
        new_dec = dec.replace(b"0 0 612 792 re f", b"")
        new_raw = zlib.compress(new_dec)
        return (
            m.group(1)
            + str(len(new_raw)).encode("ascii")
            + m.group(3)
            + new_raw
            + m.group(5)
        )

    # Note: changing byte lengths shifts xref offsets, which gs repairs cleanly
    # when rewriting Page 2 via -sDEVICE=pdfwrite.
    return pattern.sub(repl, pdf_bytes)


def build_one(name: str, body: str) -> None:
    with tempfile.TemporaryDirectory() as td:
        t = pathlib.Path(td)
        dj_path = t / f"{name}.dj"
        pdf_raw = t / f"{name}_raw.pdf"
        pdf_nobg = t / f"{name}_nobg.pdf"
        pdf_p2 = t / f"{name}_p2.pdf"
        out_pdf = OUT / f"{name}.pdf"

        if "{.fresh}" in body or ".fresh}" in body:
            dj_path.write_text('{contents="no"}\n# _\n\n' + body)
        else:
            dj_path.write_text('{contents="no"}\n# _\n\n{.fresh}\n' + body)
        subprocess.run(
            [str(SCHOLIUM), "pages", str(dj_path), "--out", str(pdf_raw)],
            check=True,
            capture_output=True,
        )
        pdf_nobg.write_bytes(strip_paper_rect(pdf_raw.read_bytes()))
        # Extract Page 2 cleanly and rebuild xref table via Ghostscript
        subprocess.run(
            [
                GS,
                "-q",
                "-dNOPAUSE",
                "-dBATCH",
                "-sDEVICE=pdfwrite",
                "-dFirstPage=2",
                "-dLastPage=2",
                f"-sOutputFile={pdf_p2}",
                str(pdf_nobg),
            ],
            check=True,
        )
        # Crop tightly around vector ink
        subprocess.run(
            [PDFCROP, "--margins", "2", str(pdf_p2), str(out_pdf)],
            check=True,
            capture_output=True,
        )
        # Report final bbox
        bbox = subprocess.check_output(
            [GS, "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=bbox", str(out_pdf)],
            stderr=subprocess.STDOUT,
            text=True,
        ).splitlines()[0]
        print(f"OK  {out_pdf.name:24s} {out_pdf.stat().st_size:7d} B  {bbox}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, body in FIGURES.items():
        build_one(name, body)


if __name__ == "__main__":
    main()

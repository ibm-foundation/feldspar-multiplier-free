#!/bin/sh
# Build the v3 spec PDF from its source of record (the .tex in this
# directory). Mirrors build_spec_pdf.py's role for the v2 md spec.
# Requires tectonic (brew install tectonic).
set -e
cd "$(dirname "$0")"
# Reproducible build: tectonic otherwise stamps the PDF with the wall
# clock, so every rebuild produced a different sha256 and the pin in
# reference/v3/fspec3/__init__.py could not be verified by rebuilding —
# it only certified the committed file. Pinned to the spec's own date;
# bump it with the version, as part of the keeper rule.
SOURCE_DATE_EPOCH=1789257600          # 2026-09-13, v4.11.2
export SOURCE_DATE_EPOCH
tectonic feldspar-codec-spec-v4.11.2.tex
echo "rebuilt feldspar-codec-spec-v4.11.2.pdf — update the sha256 pins in"
echo "reference/v3/fspec3/__init__.py in the same commit as any tex change"

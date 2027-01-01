#!/bin/sh
# track-spec.sh — record and verify which spec revision the paper is
# written against.
#
#   tools/track-spec.sh          verify SPEC-PIN.md against the in-repo spec
#   tools/track-spec.sh sync     re-pin to the current spec and rewrite
#                                refs/SPEC-PIN.md
#
# Monorepo note (2026-08-12): paper/ was vendored into
# feldspar-multiplier-free, so the spec is in THIS repo at spec/ and the
# old refs/ copies were duplication. They are gone; refs/ now holds only
# SPEC-PIN.md, which records the pinned revision and its hashes. Cite
# ../spec/ directly.
set -eu

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PIN_FILE="$(dirname "$0")/../refs/SPEC-PIN.md"
SPEC_TEX="$(ls "$ROOT"/spec/feldspar-codec-spec-v*.tex | head -1)"
SPEC_PDF="${SPEC_TEX%.tex}.pdf"
SPEC_VER="$(basename "$SPEC_TEX" .tex | sed 's/feldspar-codec-spec-v//')"
COMMIT="$(git -C "$ROOT" rev-parse HEAD)"

sha() { shasum -a 256 "$1" | awk '{print $1}'; }

if [ "${1:-check}" = "sync" ]; then
  {
    echo "# SPEC-PIN — which spec revision the paper is written against"
    echo
    echo "Source of record: \`spec/\` in this repository (monorepo since"
    echo "2026-08-12; the former refs/ copies were duplication and were"
    echo "removed). Cite \`../spec/\` directly; this file records the"
    echo "revision the current paper and exposition text was written"
    echo "against, so a reader can tell whether the prose has drifted."
    echo
    echo "- pinned spec version: \`$SPEC_VER\`"
    echo "- pinned commit: \`$COMMIT\`"
    echo "- pinned at: $(date +%Y-%m-%d)"
    echo
    echo "| file | sha256 |"
    echo "|---|---|"
    echo "| $(basename "$SPEC_TEX") | \`$(sha "$SPEC_TEX")\` |"
    echo "| $(basename "$SPEC_PDF") | \`$(sha "$SPEC_PDF")\` |"
    echo
    echo "Superseded revisions live in \`spec/archive/\`; the"
    echo "implementation/conformance registry is \`spec/registry.md\`."
  } > "$PIN_FILE"
  echo "re-pinned to spec v$SPEC_VER @ $COMMIT"
  exit 0
fi

want="$(grep -o '`[0-9a-f]\{64\}`' "$PIN_FILE" | head -1 | tr -d '`')"
got="$(sha "$SPEC_TEX")"
if [ "$want" = "$got" ]; then
  echo "spec-check: OK (paper pinned to v$SPEC_VER, hash matches)"
else
  echo "spec-check: STALE — spec/ has moved since the paper was pinned."
  echo "  pinned: $want"
  echo "  actual: $got  ($(basename "$SPEC_TEX"))"
  echo "  Review the prose for drift, then: tools/track-spec.sh sync"
  exit 1
fi

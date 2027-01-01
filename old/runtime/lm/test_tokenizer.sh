#!/bin/sh
# Tokenizer check: the C tokenizer vs the AUTHORITATIVE `tokenizers`
# library, exact ids, on every tokenizer.json found in the local HF cache.
#
# The goldens do NOT come from anything in this repository. A tokenizer
# checked against another implementation I also wrote proves only that I
# made the same mistake twice; a tokenizer that is merely self-consistent
# silently shifts every id, and every downstream number with it.
#
# Needs the real library. Create it once:
#   python3 -m venv /tmp/tokvenv && /tmp/tokvenv/bin/pip install tokenizers
#   TOK_PYTHON=/tmp/tokvenv/bin/python sh runtime/lm/test_tokenizer.sh
#
# Without it the script SKIPS and says so — it never falls back to weaker
# evidence and calls it a pass.
set -e
cd "$(dirname "$0")/../.."
WORK="${1:-${TMPDIR:-/tmp}/lm-tok}"
PY="${PYTHON:-/usr/bin/python3}"
TOK_PY="${TOK_PYTHON:-}"

if [ -z "$TOK_PY" ] || ! "$TOK_PY" -c "import tokenizers" 2>/dev/null; then
  echo "SKIP: no interpreter with the authoritative \`tokenizers\` library."
  echo "      Set TOK_PYTHON to one (see the header). Not treating this as"
  echo "      a pass: without it there are no goldens to check against."
  exit 77
fi

mkdir -p "$WORK"
cc -O2 -std=c11 -Wall -Wextra -o "$WORK/tok_test" \
   runtime/lm/tests/tok_test.c runtime/lm/tok.c

# Every model whose tokenizer the engines might serve. Missing ones are
# reported, not silently dropped, so a shrinking corpus is visible.
MODELS="example-org/dense-model
example-org/dense-model
HuggingFaceTB/SmolLM2-135M
gpt2"

fails=0
tested=0
for m in $MODELS; do
  d="$WORK/$(echo "$m" | tr / -)"
  if ! "$PY" tools/ptq/make_tokenizer.py --model "$m" --out "$d" \
        --goldens --golden-python "$TOK_PY" >"$WORK/conv.log" 2>&1; then
    echo "-- $m: not available locally or unsupported"
    sed 's/^/     /' "$WORK/conv.log" | tail -3
    continue
  fi
  tested=$((tested + 1))
  echo "-- $m"
  if "$WORK/tok_test" "$d" | sed 's/^/     /'; then :; else fails=$((fails + 1)); fi
done

echo
if [ "$tested" -eq 0 ]; then
  echo "no tokenizers tested — vacuous, treating as failure"
  exit 1
fi
if [ "$fails" -ne 0 ]; then
  echo "TOKENIZER FAILURES: $fails of $tested"
  exit 1
fi
echo "$tested tokenizers: exact id match against the authoritative library"

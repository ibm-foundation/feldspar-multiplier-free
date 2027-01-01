#!/bin/sh
# Threading contract: thread count changes SPEED, never the answer.
#
# Each row of a coded GEMV is accumulated by exactly one thread, in
# exactly the order the single-threaded path uses, so results must be
# bit-identical for every thread count. That is the same shape of
# guarantee the kernel choice already has, and it is checked the same way
# — by comparing dumps byte for byte, not by a tolerance.
#
# The arithmetic half (row splitting is exact) is checked without threads
# in the kernel harness, T4. This is the concurrency half: disjoint
# ranges, per-thread scratch, shared read-only state.
#
#   sh runtime/lm/test_threads.sh [workdir]
set -e
cd "$(dirname "$0")/../.."
WORK="${1:-${TMPDIR:-/tmp}/lm-threads}"
PY="${PYTHON:-/usr/bin/python3}"
TOKENS=8
THREADS="1 2 3 5 8 16"

FAMILIES="llama:llama mup-dense:mup mup-moe:mup mup-moe-swa:mup"
mkdir -p "$WORK"
fails=0

for pair in $FAMILIES; do
  arch=${pair%%:*}
  cand=${pair##*:}
  dir="$WORK/$arch"
  "$PY" tools/ptq/make_test_container.py --out "$dir" --arch "$arch" \
        --mixed-classes >/dev/null
  make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL=rust \
       fc_bench >/dev/null 2>&1

  # A small model would keep every GEMV under the parallel threshold and
  # the test would pass without a single thread ever running. Force the
  # threshold to zero so the threaded path is actually exercised.
  base=""
  for n in $THREADS; do
    out="$WORK/$arch.t$n"
    FC_THREADS="$n" FC_PAR_MIN_ROWS=0 FC_KERNEL=lut \
      FC_DUMP_LOGITS="$out" FC_DUMP_TOKENS=$TOKENS \
      runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1
    if [ -z "$base" ]; then base="$out"; continue; fi
    if cmp -s "$base" "$out"; then
      echo "  $arch: $n threads bit-identical to 1"
    else
      echo "  $arch: $n threads DIFFER from 1"
      fails=$((fails + 1))
    fi
  done
done

echo
if [ "$fails" -ne 0 ]; then
  echo "THREADING DIVERGENCES: $fails"
  exit 1
fi
echo "thread count does not change a single logit bit, on any family"

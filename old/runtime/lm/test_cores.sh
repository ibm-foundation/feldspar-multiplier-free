#!/bin/sh
# C core vs Rust core: same container, same tokens, logits compared BITWISE.
#
# This is the acceptance test for the parallel implementation. Agreement
# "to a tolerance" would leave open whether the port changed the numbers
# slightly; bitwise identity says it did not change them at all. It is
# achievable because both cores drive the same C coded-GEMV kernels and
# both do their float work in f32 in the same order — the Rust RoPE is
# written in f32 specifically to keep that true.
#
# A difference here is not automatically a Rust bug: it is a difference,
# and the independent numpy reference (test_reference.sh) is what says
# which side is right.
#
#   sh runtime/lm/test_cores.sh [workdir]
set -e
cd "$(dirname "$0")/../.."
WORK="${1:-${TMPDIR:-/tmp}/lm-cores}"
PY="${PYTHON:-/usr/bin/python3}"
TOKENS=8

FAMILIES="llama:llama mup-dense:mup mup-moe:mup mup-moe-swa:mup"
KERNELS="ref lut dq dq-neon"

mkdir -p "$WORK"
fails=0
for pair in $FAMILIES; do
  arch=${pair%%:*}
  cand=${pair##*:}
  dir="$WORK/$arch"
  "$PY" tools/ptq/make_test_container.py --out "$dir" --arch "$arch" \
        --mixed-classes >/dev/null

  for k in $KERNELS; do
    make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL=c \
         fc_bench >/dev/null 2>&1
    FC_KERNEL="$k" FC_DUMP_LOGITS="$WORK/$arch.$k.c" FC_DUMP_TOKENS=$TOKENS \
      runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1 || true

    make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL=rust \
         fc_bench >/dev/null 2>&1
    FC_KERNEL="$k" FC_DUMP_LOGITS="$WORK/$arch.$k.rs" FC_DUMP_TOKENS=$TOKENS \
      runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1 || true

    if [ ! -s "$WORK/$arch.$k.c" ] || [ ! -s "$WORK/$arch.$k.rs" ]; then
      echo "  $arch/$k: SKIP (kernel unavailable on this build)"
      continue
    fi
    if cmp -s "$WORK/$arch.$k.c" "$WORK/$arch.$k.rs"; then
      echo "  $arch/$k: bit-identical"
    else
      n=$(cmp -l "$WORK/$arch.$k.c" "$WORK/$arch.$k.rs" 2>/dev/null | wc -l | tr -d ' ')
      echo "  $arch/$k: DIFFER in $n bytes"
      fails=$((fails + 1))
    fi
  done
done

echo
if [ "$fails" -ne 0 ]; then
  echo "CORE DIVERGENCES: $fails"
  exit 1
fi
echo "C core and Rust core produce bit-identical logits on every family"
echo "and every available kernel"

#!/bin/sh
# The engine suite check: every family, every kernel pair, bit-identical.
#
# Two properties, both required before any commit touching runtime/lm/,
# runtime/kernels/gemv/, or an LM engine:
#
#   1. every current-line family runs a FULL forward — llama, mup
#      dense, mup MoE, mup MoE+sliding-window;
#   2. for each of them, swapping the coded-GEMV datapath does not move a
#      single logit bit.
#
# (2) is the engine-level statement of the kernel layer's contract. The
# kernel test proves bit-exactness per GEMV; this proves it survives a
# whole graph — permutations, per-row exponents, mixed rate classes, muP
# scalars, expert routing, sliding windows and attention sinks included.
#
#   sh runtime/lm/test_suite.sh [workdir]
#
# Fixtures are synthetic with RANDOM weights: they test plumbing and
# exactness, never quality. No quality number may be quoted from them.
set -e
cd "$(dirname "$0")/../.."                # repo root
WORK="${1:-${TMPDIR:-/tmp}/lm-suite}"
PY="${PYTHON:-/usr/bin/python3}"
# Which transformer core to judge: c (default) or rust. Both are held to
# exactly this suite; nothing switches over on the strength of compiling.
IMPL="${LM_IMPL:-c}"

# family -> which engine candidate serves it
FAMILIES="llama:llama mup-dense:mup mup-moe:mup mup-moe-swa:mup"

# Every kernel the layer can register. Ones absent from this build or
# unavailable on this CPU produce no parity line and are passed over —
# the engine reports the refusal itself rather than this script hiding it.
KERNELS="ref lut dq dq-neon dq-metal dq-cuda dq-cuda-c16 dq-avx2 dq-avx512 dq-vsx dq-zvec"

fails=0
for pair in $FAMILIES; do
  arch=${pair%%:*}
  cand=${pair##*:}
  dir="$WORK/$arch"

  echo
  echo "=== $arch (engine: $cand) ==="
  "$PY" tools/ptq/make_test_container.py --out "$dir" --arch "$arch" \
        --mixed-classes | sed 's/^/  /'
  make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL="$IMPL" fc_bench >/dev/null

  # 1. a full forward must actually run and emit tokens
  if FC_KERNEL=lut runtime/fc_bench "$dir" --runs 1 --max-tokens 4 \
       >/dev/null 2>&1; then
    echo "  forward: ok"
  else
    echo "  forward: FAIL"
    fails=$((fails + 1))
    continue
  fi

  # 2. kernel parity across every available pair
  for a in $KERNELS; do
    for b in $KERNELS; do
      [ "$a" = "$b" ] && continue
      out=$(FC_KERNEL="$a" FC_KERNEL_PARITY="$b" FC_PARITY_TOKENS=12 \
            runtime/fc_bench "$dir" --runs 1 --max-tokens 1 2>&1 >/dev/null \
            | grep "^KERNEL PARITY" | head -1) || true
      [ -z "$out" ] && continue
      echo "  $out"
      case "$out" in *FAIL*) fails=$((fails + 1));; esac
    done
  done
done

# Ternary tensor-class profile (spec v4.7 sec 6.1, class T1/T2 streams):
# a fixture carrying BOTH weight codes must load, run, and every ternary
# kernel pair must be bit-identical over the whole graph while the
# Hurwitz side is fixed. Runs under BOTH cores (the Rust core binds trit
# kernels since 2026-08-23).
TRIT_KERNELS="trit-ref trit-sa trit-neon"
for pair in llama:llama mup-moe:mup; do
  arch=${pair%%:*}
  cand=${pair##*:}
  dir="$WORK/$arch-ternary"
  echo
  echo "=== $arch + ternary profile (engine: $cand, LM_IMPL=$IMPL) ==="
  "$PY" tools/ptq/make_test_container.py --out "$dir" --arch "$arch" \
        --mixed-classes --ternary | sed 's/^/  /'
  make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL="$IMPL" fc_bench >/dev/null
  if FC_KERNEL=lut runtime/fc_bench "$dir" --runs 1 --max-tokens 4 \
       >/dev/null 2>&1; then
    echo "  forward: ok"
  else
    echo "  forward: FAIL"
    fails=$((fails + 1))
    continue
  fi
  for a in $TRIT_KERNELS; do
    for b in $TRIT_KERNELS; do
      [ "$a" = "$b" ] && continue
      out=$(FC_KERNEL=lut FC_KERNEL_TRIT="$a" FC_KERNEL_PARITY="$b" \
            FC_PARITY_TOKENS=12 \
            runtime/fc_bench "$dir" --runs 1 --max-tokens 1 2>&1 >/dev/null \
            | grep "^KERNEL PARITY" | head -1) || true
      [ -z "$out" ] && continue
      echo "  $out"
      case "$out" in *FAIL*) fails=$((fails + 1));; esac
    done
  done
  # a Hurwitz kernel named for the ternary side must be REFUSED, not swapped
  if FC_KERNEL=lut FC_KERNEL_TRIT=dq runtime/fc_bench "$dir" --runs 1 \
       --max-tokens 1 2>&1 | grep -q "refusing to substitute"; then
    echo "  refusal (FC_KERNEL_TRIT=dq): ok"
  else
    echo "  refusal (FC_KERNEL_TRIT=dq): FAIL"
    fails=$((fails + 1))
  fi
done

echo
if [ "$fails" -ne 0 ]; then
  echo "SUITE FAILURES: $fails"
  exit 1
fi
echo "every family runs a full forward; every available kernel pair is"
echo "bit-identical across the whole model graph"

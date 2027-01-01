#!/bin/sh
# Cross-implementation check: the C engine vs an INDEPENDENT numpy
# reference (tools/ptq/ref_forward.py), for every family.
#
# This is the check kernel parity cannot be. Parity compares the engine to
# itself, so it is blind to a muP scalar applied in the wrong place, MoE
# gating softmaxed before top-k instead of after, an off-by-one sliding
# window, or a sink taking the unmasked log-sum-exp — all of which are
# bit-identical across kernels and wrong in every one of them.
#
# It is NOT a bit-exactness check: fp32 engine vs float64 reference differ
# in the last bits by construction. It is a STRUCTURAL check, and the
# report prints the margin so the gap between fp noise and the tolerance
# is visible rather than assumed.
#
#   sh runtime/lm/test_reference.sh [workdir]
set -e
cd "$(dirname "$0")/../.."
WORK="${1:-${TMPDIR:-/tmp}/lm-ref}"
PY="${PYTHON:-/usr/bin/python3}"
# Which transformer core to judge: c (default) or rust. Both are held to
# exactly this suite; nothing switches over on the strength of compiling.
IMPL="${LM_IMPL:-c}"
TOKENS=6

FAMILIES="llama:llama mup-dense:mup mup-moe:mup mup-moe-swa:mup"

fails=0
for pair in $FAMILIES; do
  arch=${pair%%:*}
  cand=${pair##*:}
  dir="$WORK/$arch"
  dump="$WORK/$arch.f32"

  echo
  echo "=== $arch ==="
  "$PY" tools/ptq/make_test_container.py --out "$dir" --arch "$arch" \
        --mixed-classes >/dev/null
  make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL="$IMPL" fc_bench >/dev/null

  # Dump under a DEQUANT kernel where available: if the two kernel
  # families ever disagreed, this would catch it from the other side too.
  FC_KERNEL=auto FC_DUMP_LOGITS="$dump" FC_DUMP_TOKENS=$TOKENS \
    runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1

  # NOTE: no pipe here. Piping into sed would mask python's exit status
  # behind sed's, so every family would "pass" — which is exactly what
  # this script did on its first run, while two families were failing.
  out=$("$PY" tools/ptq/ref_forward.py --container "$dir" --logits "$dump") \
    && rc=0 || rc=$?
  echo "$out" | sed 's/^/  /'
  [ "$rc" -eq 0 ] || fails=$((fails + 1))

  # Spec §8 coded attention (Rust core only): the same independent
  # reference, now reproducing the coded variant with fspec3's OWN
  # encoder (tools/ptq/ref_forward.py --attn coded). This is the
  # end-to-end check the integer identities cannot give: right operand
  # encoded, right cache slot, right window, muP scalar and sink gate in
  # the right place.
  if [ "$IMPL" = "rust" ]; then
    cdump="$WORK/$arch.coded.f32"
    FC_ATTN=coded FC_KERNEL=auto FC_DUMP_LOGITS="$cdump" FC_DUMP_TOKENS=$TOKENS \
      runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1
    out=$("$PY" tools/ptq/ref_forward.py --container "$dir" --logits "$cdump" \
          --attn coded) && rc=0 || rc=$?
    echo "$out" | sed 's/^/  [coded] /'
    [ "$rc" -eq 0 ] || fails=$((fails + 1))
  fi
done

# A check that cannot fail is not a check. Prove the comparison has teeth
# by perturbing a scalar the engine reads and requiring a failure.

# Ternary tensor-class profile (spec v4.7 sec 6.1): a fixture carrying
# both weight codes, against the same independent Python reference (which
# decodes the T1/T2 tensors through fspec3's own plane ladder). Both cores.
if true; then
  arch=llama; dir="$WORK/llama-ternary"; dump="$WORK/llama-ternary.f32"
  echo
  echo "=== $arch + ternary profile ==="
  "$PY" tools/ptq/make_test_container.py --out "$dir" --arch "$arch" \
        --mixed-classes --ternary >/dev/null
  make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE=llama LM_IMPL="$IMPL" fc_bench >/dev/null
  FC_KERNEL=auto FC_DUMP_LOGITS="$dump" FC_DUMP_TOKENS=$TOKENS \
    runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1
  out=$("$PY" tools/ptq/ref_forward.py --container "$dir" --logits "$dump") \
    && rc=0 || rc=$?
  echo "$out" | sed 's/^/  /'
  [ "$rc" -eq 0 ] || fails=$((fails + 1))
fi

echo
echo "=== negative control (mup-dense, structural) ==="
out=$("$PY" tools/ptq/ref_forward.py --container "$WORK/mup-dense" \
      --logits "$WORK/mup-dense.f32" \
      --negative-control attn-mult) && rc=0 || rc=$?
echo "$out" | sed 's/^/  /'
[ "$rc" -eq 0 ] || fails=$((fails + 1))

# And the coded check must be able to fail: the fp32 reference against
# the coded engine dump is a different claim class and MUST disagree.
if [ "$IMPL" = "rust" ]; then
  echo
  echo "=== negative control (coded engine dump vs fp32 reference) ==="
  out=$("$PY" tools/ptq/ref_forward.py --container "$WORK/mup-dense" \
        --logits "$WORK/mup-dense.coded.f32") && rc=0 || rc=$?
  if [ "$rc" -eq 0 ]; then
    echo "  FAIL: fp32 reference agreed with the coded engine — the coded check cannot see its own path"
    fails=$((fails + 1))
  else
    echo "$out" | grep -E "relative|argmax" | sed 's/^/  /'
    echo "  fp32 reference correctly DISAGREES with the coded engine: the coded check has teeth"
  fi
fi

echo
if [ "$fails" -ne 0 ]; then
  echo "REFERENCE FAILURES: $fails"
  exit 1
fi
echo "every family agrees with the independent reference"

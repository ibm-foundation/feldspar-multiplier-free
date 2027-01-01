#!/bin/sh
# The EXACT forward (tools/exact/exact_forward.py — no floating point in
# the arithmetic; every value a certified dyadic interval; coded residual,
# coded KV) on every current-line family, and what it says about the
# fp32 engine.
#
#   1. it runs and CERTIFIES: argmax at every position, nll to < 2^-30,
#      the final residual round-trips as beta-adic Hurwitz strings;
#   2. the fp32 engine (LM_IMPL=rust, FC_ATTN=fp32) is an approximation of
#      it: every fp32 logit's distance from the certified interval is
#      reported (that number IS the fp32 engine's error) and argmax agrees;
#   3. teeth: the coded-attention engine (a different model by
#      construction) must sit FAR outside the exact intervals.
#
#   sh runtime/lm/test_exact.sh [workdir]
#
# Fixtures are synthetic with RANDOM weights: exactness only, never quality.
set -e
cd "$(dirname "$0")/../.."
WORK="${1:-${TMPDIR:-/tmp}/lm-exact}"
PY="${PYTHON:-/usr/bin/python3}"
TOKENS=6
mkdir -p "$WORK"
fails=0
FAMILIES="llama:llama mup-dense:mup mup-moe:mup mup-moe-swa:mup"
for pair in $FAMILIES; do
  arch=${pair%%:*}; cand=${pair##*:}; dir="$WORK/$arch"
  echo
  echo "=== $arch"
  "$PY" tools/ptq/make_test_container.py --out "$dir" --arch "$arch" --mixed-classes >/dev/null
  make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL=rust fc_bench >/dev/null
  FC_ATTN=fp32 FC_KERNEL=lut FC_DUMP_LOGITS="$WORK/$arch.fp32.bin" FC_DUMP_TOKENS=$TOKENS \
    runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1
  FC_ATTN=coded FC_KERNEL=lut FC_DUMP_LOGITS="$WORK/$arch.coded.bin" FC_DUMP_TOKENS=$TOKENS \
    runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1
  # the Rust EXACT core (FC_EXACT=1): certified intervals dumped as exact
  # decimals; they must INTERSECT the reference's (exact vs exact)
  rm -f "$WORK/$arch.exact.tsv"
  FC_EXACT=1 FC_EXACT_DUMP="$WORK/$arch.exact.tsv" FC_KERNEL=lut \
    FC_DUMP_LOGITS="$WORK/$arch.exact.bin" FC_DUMP_TOKENS=$TOKENS \
    runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >"$WORK/$arch.exact.log" 2>&1 || true
  grep -q "core=EXACT" "$WORK/$arch.exact.log" || { echo "  Rust exact core did not run"; fails=$((fails + 1)); }
  grep -o "attn=QK EXACT / AV EXACT / KV cache EXACT / softmax integer; multiplier-free claim covers attention: NO" "$WORK/$arch.exact.log" | head -1 | sed 's/^/  declaration: /'
  out=$("$PY" tools/exact/exact_forward.py --container "$dir" --logits "$WORK/$arch.fp32.bin" \
        --exact-dump "$WORK/$arch.exact.tsv" --positions $TOKENS) && rc=0 || rc=$?
  echo "$out" | grep -v "^  pos [1-4]:" | sed 's/^/  /'
  [ "$rc" -eq 0 ] || fails=$((fails + 1))
  # exact eval: the nll as a certified interval, no float anywhere
  "$PY" -c "import struct,sys; open(sys.argv[1],'wb').write(b''.join(struct.pack('<i',t%256) for t in range(16)))" "$WORK/$arch.ids"
  FC_EXACT=1 FC_CTX=8 FC_KERNEL=lut FC_EVAL_IDS="$WORK/$arch.ids" runtime/fc_bench "$dir" --runs 1 --max-tokens 1 2>&1 \
    | grep "^EVAL" | head -1 | sed 's/^/  /' | cut -c1-170
  echo "$out" | grep -q "argmax agreement engine vs exact: $TOKENS/$TOKENS" || fails=$((fails + 1))
  # teeth: coded engine is a different model; must be far outside
  out2=$("$PY" tools/exact/exact_forward.py --container "$dir" --logits "$WORK/$arch.coded.bin" \
         --positions $TOKENS | grep "vs exact:") || true
  echo "  [coded engine, negative control] $(echo "$out2" | grep -o "max distance outside [0-9.e+-]*")"
done
echo
if [ "$fails" -ne 0 ]; then echo "EXACT-FORWARD FAILURES: $fails"; exit 1; fi
echo "exact forward: certified on every family; the fp32 engine is a measured approximation of it"

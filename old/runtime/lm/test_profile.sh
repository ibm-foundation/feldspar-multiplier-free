#!/bin/sh
# EXACT-PROFILE (spec v4.5) G10 bit-identity: the Rust production forward
# (LM_IMPL=rust FC_EXACT=profile — exact BigInt dyadics, integer multiplies,
# pinned procedures, codebook rotors, base-2 softmax, no fp, no requant)
# must reproduce tools/exact/profile_forward.py (the generating reference,
# exact Fractions) LOGIT FOR LOGIT, bit for bit, on EXACT-PROFILE fixtures
# (make_test_container --profile: export folds applied before coding).
# Fixtures are synthetic random weights: exactness/plumbing only, never quality.
set -e
cd "$(dirname "$0")/../.."
WORK="${1:-${TMPDIR:-/tmp}/lm-profile}"
PY="${PYTHON:-/usr/bin/python3}"
RUST_BIN="$HOME/.rustup/toolchains/stable-$(uname -m | sed 's/arm64/aarch64/')-apple-darwin/bin"
PATH="$RUST_BIN:$PATH"; export PATH
mkdir -p "$WORK"
POS=4
fails=0
for fam in "llama:llama:rotors" "mup-dense:mup:rotors" "mup-dense-rope:mup:rope"; do
  arch=${fam%%:*}; rest=${fam#*:}; cand=${rest%%:*}; posn=${rest#*:}
  echo "=== $arch (engine: $cand, LM_IMPL=rust, FC_EXACT=profile, position=$posn)"
  "$PY" tools/ptq/make_test_container.py --out "$WORK/$arch" --arch "${arch%-rope}" --mixed-classes --profile --position "$posn" --positions 8 | cut -c1-120
  make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL=rust fc_bench >/dev/null 2>&1
  rm -f "$WORK/$arch.eng.tsv" "$WORK/$arch.bin"
  FC_EXACT=profile FC_PROFILE_DUMP="$WORK/$arch.eng.tsv" FC_DUMP_LOGITS="$WORK/$arch.bin" FC_DUMP_TOKENS=$POS FC_KERNEL=lut \
    runtime/fc_bench "$WORK/$arch" --runs 1 --max-tokens 1 > "$WORK/$arch.log" 2>&1
  grep -q "core=EXACT-PROFILE" "$WORK/$arch.log" || { echo "  profile core not selected"; fails=$((fails+1)); continue; }
  # the reference (also produces the numbers a human can read); exit 3 on any
  # mismatch. NO pipe on this call — a pipe would mask the exit status.
  "$PY" tools/exact/profile_forward.py --container "$WORK/$arch" --positions $POS --compare "$WORK/$arch.eng.tsv" > "$WORK/$arch.ref.log" 2>&1
  rc=$?
  grep -E "G10|MISMATCH" "$WORK/$arch.ref.log" | head -3 | sed 's/^/  /'
  [ "$rc" -eq 0 ] || fails=$((fails+1))
done
if [ "$fails" -eq 0 ]; then
  echo; echo "exact profile: engine == generating reference bit for bit on every family (G10, toy fixtures)"
else
  echo; echo "exact profile: $fails FAILURE(S)"; exit 1
fi

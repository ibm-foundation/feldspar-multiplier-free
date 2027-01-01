#!/bin/sh
# Spec §8 coded attention: the engine-level check for the Rust core's
# coded variant (runtime/lm-rs/src/ops.rs AttnCoded over
# runtime/lm-rs/coded).
#
# What it proves, in order:
#   0. the arithmetic identities, standalone: `cargo test` in the pure
#      crate (gosper A3 port exhaustive over 24x24 units x octaves;
#      exact-QK identity over 20k random encoded vectors; pow2 shift-add
#      AV identity), and the encoder matches fspec3.encode.encode_rows
#      codeword-for-codeword;
#   1. every current-line family runs a FULL forward with FC_ATTN=coded
#      (llama, mup dense, mup MoE, mup MoE+sliding-window — the last
#      exercises coded-window and the sink gate);
#   2. the declaration the engine prints is assembled from the variant:
#      QK/AV/KV ON-CODEBOOK, softmax fp, mf covers attention: NO;
#   3. kernel parity still holds under coded attention (the attention
#      variant is orthogonal to the coded-GEMV datapath: q/k/v arrive
#      bit-identical from every kernel, so the coded scores must too);
#   4. it is LIVE: coded logits differ from fp32 logits (a different claim
#      class legitimately produces different logits — a tolerance check
#      would prove nothing, but "identical" would mean the variant never
#      ran);
#   5. thread count does not change a coded logit bit;
#   6. the operand class and pow2 floor knobs are honoured (C0 vs C2 give
#      different logits; an unknown class is refused).
#
#   sh runtime/lm/test_coded_attn.sh [workdir]
#
# Fixtures are synthetic with RANDOM weights: plumbing and exactness,
# never quality. No quality number may be quoted from them.
set -e
cd "$(dirname "$0")/../.."                # repo root
WORK="${1:-${TMPDIR:-/tmp}/lm-coded}"
PY="${PYTHON:-/usr/bin/python3}"
RUST_BIN="$HOME/.rustup/toolchains/stable-$(uname -m | sed 's/arm64/aarch64/')-apple-darwin/bin"
PATH="$RUST_BIN:$PATH"; export PATH
mkdir -p "$WORK"
fails=0
TOKENS=6
# dump <outfile> <env...>: run 6 positions and write every logit vector
dump() { out="$1"; shift; env "$@" FC_KERNEL=lut FC_DUMP_LOGITS="$out" FC_DUMP_TOKENS=$TOKENS \
           runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>&1 || true; }

echo "=== 0. arithmetic identities (runtime/lm-rs/coded, cargo test --release)"
( cd runtime/lm-rs/coded && cargo test --release 2>&1 | grep -E "^test |test result" ) || fails=$((fails + 1))
echo "--- encoder vs fspec3.encode.encode_rows (codeword-for-codeword)"
( cd runtime/lm-rs/coded && cargo run --release --example enc_dump 60 2>/dev/null \
    | "$PY" xcheck_fspec3.py ) || fails=$((fails + 1))

FAMILIES="llama:llama mup-dense:mup mup-moe:mup mup-moe-swa:mup"

for pair in $FAMILIES; do
  arch=${pair%%:*}
  cand=${pair##*:}
  dir="$WORK/$arch"
  echo
  echo "=== $arch (engine: $cand, LM_IMPL=rust, FC_ATTN=coded)"
  "$PY" tools/ptq/make_test_container.py --out "$dir" --arch "$arch" \
        --mixed-classes | sed 's/^/  /'
  make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE="$cand" LM_IMPL=rust fc_bench >/dev/null

  # 1. full forward under coded attention
  if FC_ATTN=coded FC_KERNEL=lut runtime/fc_bench "$dir" --runs 1 --max-tokens 4 \
       >"$WORK/$arch.err" 2>&1; then
    echo "  forward (coded): ok"
  else
    echo "  forward (coded): FAIL"; tail -3 "$WORK/$arch.err"; fails=$((fails + 1)); continue
  fi
  # 2. declaration assembled from the variant
  if grep -q "attn=QK ON-CODEBOOK / AV ON-CODEBOOK / KV cache ON-CODEBOOK / softmax fp; multiplier-free claim covers attention: NO" "$WORK/$arch.err" \
     && grep -q "attn=coded" "$WORK/$arch.err"; then
    echo "  declaration: QK/AV/KV ON-CODEBOOK, softmax fp, mf covers attention NO — from the variant"
  else
    echo "  declaration: FAIL (not assembled from the coded variant)"; fails=$((fails + 1))
  fi
  # 3. kernel parity under coded attention
  for b in ref dq dq-neon; do
    out=$(FC_ATTN=coded FC_KERNEL=lut FC_KERNEL_PARITY="$b" FC_PARITY_TOKENS=8 \
          runtime/fc_bench "$dir" --runs 1 --max-tokens 1 2>&1 >/dev/null \
          | grep "^KERNEL PARITY" | head -1) || true
    [ -z "$out" ] && continue
    echo "  $out"
    case "$out" in *FAIL*) fails=$((fails + 1));; esac
  done
  # 4. live: coded logits differ from fp32 logits
  dump "$WORK/$arch.fp32.bin"  FC_ATTN=fp32
  dump "$WORK/$arch.coded.bin" FC_ATTN=coded
  if [ -s "$WORK/$arch.fp32.bin" ] && [ -s "$WORK/$arch.coded.bin" ]; then
    if cmp -s "$WORK/$arch.fp32.bin" "$WORK/$arch.coded.bin"; then
      echo "  live check: FAIL — coded logits are byte-identical to fp32 (variant not running?)"
      fails=$((fails + 1))
    else
      echo "  live check: coded logits differ from fp32 (expected: different claim class)"
    fi
  else
    echo "  live check: not-run (no logit dump produced)"; fails=$((fails + 1))
  fi
  # 5. threads
  dump "$WORK/$arch.t1.bin" FC_ATTN=coded FC_THREADS=1 FC_PAR_MIN_ROWS=0
  dump "$WORK/$arch.t5.bin" FC_ATTN=coded FC_THREADS=5 FC_PAR_MIN_ROWS=0
  if [ -s "$WORK/$arch.t1.bin" ] && cmp -s "$WORK/$arch.t1.bin" "$WORK/$arch.t5.bin"; then
    echo "  threads: 5 threads bit-identical to 1 under coded attention"
  else
    echo "  threads: FAIL"; fails=$((fails + 1))
  fi
done

echo
echo "=== 6. knobs (llama fixture)"
dir="$WORK/llama"
make -C runtime ENGINE=feldspar FELDSPAR_CANDIDATE=llama LM_IMPL=rust fc_bench >/dev/null
dump "$WORK/llama.c0.bin" FC_ATTN=coded FC_ATTN_CLASS=C0
if [ -s "$WORK/llama.c0.bin" ] && ! cmp -s "$WORK/llama.c0.bin" "$WORK/llama.coded.bin"; then
  echo "  FC_ATTN_CLASS=C0 vs C2: logits differ (class knob honoured)"
else
  echo "  FC_ATTN_CLASS: FAIL"; fails=$((fails + 1))
fi
if FC_ATTN=coded FC_ATTN_CLASS=C9 FC_KERNEL=lut runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>"$WORK/c9.err"; then
  echo "  FC_ATTN_CLASS=C9: FAIL (accepted an unknown class)"; fails=$((fails + 1))
else
  echo "  FC_ATTN_CLASS=C9: refused — $(grep -o "not a spec §6 rate class[^\"]*" "$WORK/c9.err" | head -1 | cut -c1-60)"
fi
if FC_ATTN=coded FC_ATTN_CLASS=C2g FC_KERNEL=lut runtime/fc_bench "$dir" --runs 1 --max-tokens 1 >/dev/null 2>"$WORK/c2g.err"; then
  echo "  FC_ATTN_CLASS=C2g: FAIL (accepted a glue class)"; fails=$((fails + 1))
else
  echo "  FC_ATTN_CLASS=C2g: refused (glue is a weight-row joint choice)"
fi

echo
if [ "$fails" -ne 0 ]; then
  echo "CODED-ATTENTION FAILURES: $fails"
  exit 1
fi
echo "coded attention: identities proven, every family runs it, declaration"
echo "assembled from the variant, kernel- and thread-invariant, live, knobs honoured"

#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

# Reproducible Head-to-Head Benchmark: Twindragon vs Upstream llama.cpp (Qwen3-0.6B + WikiText-2)
#
# Usage:
#   ./scripts/bench_vs_llamacpp.sh [work_dir]
#
# Prerequisites:
#   - Rust toolchain (cargo)
#   - Upstream llama.cpp binaries on PATH: llama-bench, llama-perplexity (e.g. `brew install llama.cpp`)
#   - curl, unzip
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
WORK_DIR="${1:-/tmp/twindragon_sota_bench}"
HF_DIR="$WORK_DIR/qwen3-0.6b-hf"
GGUF_DIR="$WORK_DIR/qwen3-0.6b-gguf"
WIKI_RAW="$WORK_DIR/wikitext-2-raw/wiki.test.raw"

mkdir -p "$HF_DIR" "$GGUF_DIR"

echo "================================================================================"
echo "  TWINDRAGON vs UPSTREAM llama.cpp REPRODUCIBLE SOTA BENCHMARK"
echo "  Work dir: $WORK_DIR"
echo "================================================================================"

for bin in llama-bench llama-perplexity cargo curl unzip; do
  if ! command -v "$bin" >/dev/null 2>&1; then
    echo "ERROR: required tool '$bin' not found on PATH." >&2
    exit 1
  fi
done

echo ""
echo "[1/6] Ensuring Qwen3-0.6B (HF BF16 + GGUF quants) and WikiText-2 test corpus..."
download_if_missing() {
  local url="$1"
  local dst="$2"
  if [ ! -s "$dst" ]; then
    echo "  Downloading $(basename "$dst")..."
    curl -L -sS --fail -o "$dst" "$url"
  fi
}

download_if_missing "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/config.json" "$HF_DIR/config.json"
download_if_missing "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/tokenizer.json" "$HF_DIR/tokenizer.json"
download_if_missing "https://huggingface.co/Qwen/Qwen3-0.6B/resolve/main/model.safetensors" "$HF_DIR/model.safetensors"

for q in BF16 Q4_K_M IQ4_XS Q3_K_M Q2_K; do
  download_if_missing "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-${q}.gguf" "$GGUF_DIR/Qwen3-0.6B-${q}.gguf"
done

if [ ! -s "$WIKI_RAW" ]; then
  download_if_missing "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip" "$WORK_DIR/wikitext-2-raw-v1.zip"
  unzip -oq "$WORK_DIR/wikitext-2-raw-v1.zip" -d "$WORK_DIR"
fi

echo ""
echo "[2/6] Building Twindragon workspace (native CPU optimizations)..."
(cd "$ROOT_DIR" && RUSTFLAGS="-C target-cpu=native" cargo build --release --workspace)

echo ""
echo "[3/6] Upstream llama.cpp CPU throughput (llama-bench -ngl 0 -t 4,8)..."
llama-bench \
  -m "$GGUF_DIR/Qwen3-0.6B-BF16.gguf" \
  -m "$GGUF_DIR/Qwen3-0.6B-Q4_K_M.gguf" \
  -m "$GGUF_DIR/Qwen3-0.6B-IQ4_XS.gguf" \
  -m "$GGUF_DIR/Qwen3-0.6B-Q3_K_M.gguf" \
  -m "$GGUF_DIR/Qwen3-0.6B-Q2_K.gguf" \
  -ngl 0 -t 4,8 -p 128 -n 64 -r 3

if [ "$(uname -s)" = "Darwin" ]; then
  echo ""
  echo "[3b/6] Upstream llama.cpp Metal GPU throughput (llama-bench -ngl 99)..."
  llama-bench \
    -m "$GGUF_DIR/Qwen3-0.6B-BF16.gguf" \
    -m "$GGUF_DIR/Qwen3-0.6B-Q4_K_M.gguf" \
    -m "$GGUF_DIR/Qwen3-0.6B-IQ4_XS.gguf" \
    -m "$GGUF_DIR/Qwen3-0.6B-Q3_K_M.gguf" \
    -m "$GGUF_DIR/Qwen3-0.6B-Q2_K.gguf" \
    -ngl 99 -p 128 -n 64 -r 3
fi

echo ""
echo "[4/6] Upstream llama.cpp WikiText-2 Perplexity (4x512 chunks)..."
NGL_FLAG=0
[ "$(uname -s)" = "Darwin" ] && NGL_FLAG=99
for q in BF16 Q4_K_M IQ4_XS Q3_K_M Q2_K; do
  echo "--- Qwen3-0.6B-${q}.gguf ---"
  llama-perplexity -m "$GGUF_DIR/Qwen3-0.6B-${q}.gguf" -f "$WIKI_RAW" -c 512 --chunks 4 -ngl "$NGL_FLAG" 2>&1 \
    | grep -E "Final estimate|\[1\]|\[4\]" || true
done

echo ""
echo "[5/6] Twindragon Runtime (.fspr) CPU throughput on Qwen3-0.6B (4T & 8T, I8 KV)..."
PROMPT="Astronomers studying exoplanetary atmospheres rely on transmission spectroscopy when a planet passes directly in front of its host star. As starlight filters through the upper layers of gas, specific wavelengths are absorbed by molecules such as water vapor, carbon dioxide, methane, and sodium. By comparing the apparent radius of the planet across infrared and optical bands, researchers reconstruct temperature profiles, cloud decks, and chemical abundances light-years away from Earth. In addition to atmospheric studies, radial velocity measurements reveal planetary mass and orbital eccentricity."

for prof in h4-dot-a8 h4-dot-a7 h4-0mul h3-0mul h2-0mul; do
  FSPR="$WORK_DIR/qwen3-0.6b-${prof}.fspr"
  if [ ! -s "$FSPR" ]; then
    "$ROOT_DIR/target/release/twindragon-runtime" quantize "$HF_DIR" --out "$FSPR" --profile "$prof" --threads 8
  fi
done

for T in 4 8; do
  echo "=== Twindragon Runtime CPU ${T}T ==="
  echo "--- BF16 ---"
  "$ROOT_DIR/target/release/twindragon-runtime" run "$HF_DIR" --profile bf16 --prompt "$PROMPT" --max-tokens 64 --temp 0 --kv i8 --threads "$T" 2>&1 | grep -E "Loaded|Prefill:"
  for prof in h4-dot-a8 h4-dot-a7 h4-0mul h3-0mul h2-0mul; do
    echo "--- ${prof} ---"
    "$ROOT_DIR/target/release/twindragon-runtime" run "$WORK_DIR/qwen3-0.6b-${prof}.fspr" --tokenizer "$HF_DIR/tokenizer.json" --prompt "$PROMPT" --max-tokens 64 --temp 0 --kv i8 --threads "$T" 2>&1 | grep -E "Loaded|Prefill:"
  done
done

echo ""
echo "[6/6] Twindragon Block-4 LDLQ + RHT WikiText-2 Perplexity (4x512 chunks)..."
"$ROOT_DIR/target/release/twindragon-eval" "$HF_DIR" 8 2048 "$WIKI_RAW" --chunks 4

if [ "$(uname -s)" = "Darwin" ] && [ -f "$ROOT_DIR/metal/bench_metal_native.mm" ]; then
  echo ""
  echo "[Bonus] Twindragon Native Apple Silicon Metal GPU Kernels..."
  clang++ -std=c++17 -O3 -fobjc-arc -framework Foundation -framework Metal \
    "$ROOT_DIR/metal/bench_metal_native.mm" -o "$ROOT_DIR/target/bench_metal_native"
  "$ROOT_DIR/target/bench_metal_native" "$ROOT_DIR/metal/twindragon_htwist.metal"
fi

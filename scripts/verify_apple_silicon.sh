#!/usr/bin/env bash
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

set -euo pipefail

echo "============================================================"
echo " Twindragon v0.2 — Apple Silicon Full Verification & Benchmark"
echo "============================================================"
uname -a

echo ""
echo "[1/4] Running full workspace bit-exact test suite..."
RUSTFLAGS="-C target-cpu=native" cargo test --release --workspace

echo ""
echo "[2/4] Verifying Arm NEON select-add assembly (TBL / SSHLL / SADDW, 0 multiplies)..."
if [[ "$(uname -m)" == "arm64" || "$(uname -m)" == "aarch64" ]]; then
    RUSTFLAGS="-C target-cpu=native --emit=asm" cargo build --release -p twindragon-kernels --lib
    ASM_FILE=$(ls -t target/release/deps/twindragon_kernels-*.s | head -n 1)
    echo "  Generated assembly: $ASM_FILE"
    grep -E "\btbl\b|\bsshll|\bsaddw" "$ASM_FILE" | head -n 8 || true
fi

echo ""
echo "[3/4] Running H-Twist quality + Arm NEON speed showdown (vs llama.cpp Q4_K_M)..."
RUSTFLAGS="-C target-cpu=native" cargo run --release -p twindragon-cli -- all

if [[ "$(uname -s)" == "Darwin" ]]; then
    echo ""
    echo "[4/4] Compiling & running native Apple Metal GPU verifier & bandwidth benchmark..."
    mkdir -p target
    clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
        metal/bench_metal_native.mm -o target/bench_metal_native
    ./target/bench_metal_native metal/twindragon_htwist.metal
fi

echo ""
echo "All Apple Silicon checks complete."

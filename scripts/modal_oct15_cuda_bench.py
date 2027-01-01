#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
NVIDIA H100 CUDA Parity & Full-Model Speed Benchmark for Bit-Packed Oct1.5 (`Td-C2g-O15`, `Td-C3g-O15`)
vs `F600`, `H2-Twist`, `H3-Twist`, and `H4-Twist`.

Compiles `twindragon-runtime` with `cuda/twindragon_cuda_rt.cu` on NVIDIA H100 (`sm_90`),
verifies 100% CPU-vs-CUDA parity (Dense, MoE, MMA prefill, and 0-bit-mismatch `det_mode=2`),
and benchmarks full-model Dense (`Qwen3-1.7B` 28L) and MoE (`Qwen3-30B-A3B` 48L est) tok/s!

Usage:
  uvx modal run scripts/modal_oct15_cuda_bench.py
"""
from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-oct15-cuda-bench"
REPO_ROOT = Path(__file__).resolve().parent.parent

cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("build-essential", "curl", "ca-certificates")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
    })
    .add_local_file(str(REPO_ROOT / "Cargo.toml"), remote_path="/workspace/twindragon/Cargo.toml")
    .add_local_file(str(REPO_ROOT / "Cargo.lock"), remote_path="/workspace/twindragon/Cargo.lock")
    .add_local_dir(str(REPO_ROOT / "crates"), remote_path="/workspace/twindragon/crates")
    .add_local_dir(str(REPO_ROOT / "cuda"), remote_path="/workspace/twindragon/cuda")
    .add_local_dir(str(REPO_ROOT / "metal"), remote_path="/workspace/twindragon/metal")
)

app = modal.App(APP_NAME, image=cuda_image)


@app.function(gpu="H100", memory=32 * 1024, timeout=1800)
def run_h100_oct15_cuda_bench() -> dict:
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    print(f"[H100 Oct1.5 CUDA Bench] GPU: {smi}", flush=True)

    env = os.environ.copy()
    env["TWINDRAGON_CUDA_ARCH"] = "sm_90"

    t_cpu0 = time.time()
    p_cpu = subprocess.run(
        [
            "cargo", "test", "--release", "-p", "twindragon-kernels", "--lib",
            "test_oct15_c2g_c3g_cpu_parity", "--", "--nocapture",
        ],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    print(f"\n=== 0a. x86_64 AVX2/AVX-512 KERNEL PARITY (rc={p_cpu.returncode}, {time.time() - t_cpu0:.1f}s) ===", flush=True)
    print(p_cpu.stdout, flush=True)
    print(p_cpu.stderr, flush=True)
    if p_cpu.returncode != 0:
        return {"ok": False, "stage": "x86_parity", "rc": p_cpu.returncode}

    t_cpu1 = time.time()
    p_cpub = subprocess.run(
        [
            "cargo", "test", "--release", "-p", "twindragon-kernels", "--lib",
            "bench_oct15_cpu_ab_4096", "--", "--ignored", "--nocapture",
        ],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    print(f"\n=== 0b. x86_64 AVX2/AVX-512 4096x4096 CPU BENCH (rc={p_cpub.returncode}, {time.time() - t_cpu1:.1f}s) ===", flush=True)
    print(p_cpub.stdout, flush=True)
    print(p_cpub.stderr, flush=True)

    t0 = time.time()
    p_parity = subprocess.run(
        [
            "cargo", "test", "--release", "-p", "twindragon-runtime", "--lib",
            "verify_oct15", "--", "--nocapture",
        ],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    t_par = time.time() - t0
    print(f"\n=== 1. CPU vs CUDA H100 PARITY + GGUF/FSPR ROUNDTRIP (rc={p_parity.returncode}, {t_par:.1f}s) ===", flush=True)
    print(p_parity.stdout, flush=True)
    print(p_parity.stderr, flush=True)
    if p_parity.returncode != 0:
        return {"ok": False, "stage": "parity", "rc": p_parity.returncode}

    t1 = time.time()
    p_bench = subprocess.run(
        [
            "cargo", "test", "--release", "-p", "twindragon-runtime", "--lib",
            "bench_oct15_c2g_c3g_vs_htwist_local_mac", "--", "--ignored", "--nocapture",
        ],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    t_b = time.time() - t1
    print(f"\n=== 2. NVIDIA H100 CUDA FULL-MODEL BENCHMARK (rc={p_bench.returncode}, {t_b:.1f}s) ===", flush=True)
    print(p_bench.stdout, flush=True)
    print(p_bench.stderr, flush=True)
    return {"ok": p_bench.returncode == 0, "gpu": smi, "parity_s": round(t_par, 1), "bench_s": round(t_b, 1)}


@app.local_entrypoint()
def main():
    res = run_h100_oct15_cuda_bench.remote()
    print("\nFINAL RESULT:", res, flush=True)

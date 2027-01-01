#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Parallel 5-GPU NVIDIA CUDA Kernel Verification & HBM Bandwidth Sweep on Modal.

Compiles and runs `cuda/verify_htwist.cu` across:
  - L4 (Ada, 24 GB, 300 GB/s)
  - A10G (Ampere, 24 GB, 600 GB/s)
  - L40S (Ada, 48 GB, 864 GB/s)
  - A100-80GB (Ampere, 80 GB, 2,039 GB/s)
  - H100 (Hopper, 80 GB, 3,350 GB/s)

Also lists cached `.fspr` checkpoints in the `feldspar-moe-cache` volume.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import modal

APP_NAME = "twindragon-cuda-kernel-sweep"
VOLUME_NAME = "feldspar-moe-cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .add_local_dir(str(REPO_ROOT / "cuda"), remote_path="/workspace/cuda")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _run_verify_and_bench(gpu_label: str) -> dict:
    # Query exact GPU name & memory bandwidth via nvidia-smi
    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()

    # Compile with native arch for this exact GPU
    build = subprocess.run(
        [
            "nvcc",
            "-O3",
            "-std=c++17",
            "-arch=native",
            "/workspace/cuda/verify_htwist.cu",
            "-o",
            "/tmp/verify_htwist",
        ],
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        return {
            "gpu": gpu_label,
            "smi": smi,
            "ok": False,
            "stage": "compile",
            "stdout": build.stdout,
            "stderr": build.stderr,
        }

    run = subprocess.run(
        ["/tmp/verify_htwist"],
        capture_output=True,
        text=True,
    )
    return {
        "gpu": gpu_label,
        "smi": smi,
        "ok": run.returncode == 0,
        "stage": "run",
        "stdout": run.stdout,
        "stderr": run.stderr,
    }


@app.function(image=cuda_image, gpu="L4", timeout=300, volumes={"/cache": vol})
def bench_l4() -> dict:
    res = _run_verify_and_bench("L4")
    # Also inventory /cache once so we know what .fspr/.gguf/hf files are already cached
    inv = {}
    for sub in ["", "fspr", "gguf", "hf_home"]:
        p = Path("/cache") / sub
        if p.exists():
            inv[sub or "/"] = sorted(x.name for x in p.iterdir())[:40]
    res["cache_inventory"] = inv
    return res


@app.function(image=cuda_image, gpu="A10G", timeout=300)
def bench_a10g() -> dict:
    return _run_verify_and_bench("A10G")


@app.function(image=cuda_image, gpu="L40S", timeout=300)
def bench_l40s() -> dict:
    return _run_verify_and_bench("L40S")


@app.function(image=cuda_image, gpu="A100-80GB", timeout=300)
def bench_a100() -> dict:
    return _run_verify_and_bench("A100-80GB")


@app.function(image=cuda_image, gpu="H100", timeout=300)
def bench_h100() -> dict:
    return _run_verify_and_bench("H100")


@app.local_entrypoint()
def main():
    handles = [
        ("L4", bench_l4.spawn()),
        ("A10G", bench_a10g.spawn()),
        ("L40S", bench_l40s.spawn()),
        ("A100-80GB", bench_a100.spawn()),
        ("H100", bench_h100.spawn()),
    ]
    results = []
    for label, h in handles:
        res = h.get()
        results.append(res)
        print("=" * 78)
        print(f"GPU: {label} | {res.get('smi', '')} | ok={res.get('ok')}")
        print(res.get("stdout", ""))
        if res.get("stderr"):
            print("STDERR:", res["stderr"])
        if "cache_inventory" in res:
            print("CACHE INVENTORY:", json.dumps(res["cache_inventory"], indent=2))

    out_path = REPO_ROOT / "docs" / "cuda_kernel_sweep.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full sweep JSON -> {out_path}")

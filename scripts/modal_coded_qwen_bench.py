#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Twindragon 100% End-to-End In-Codebook (`Fspec3` + 0-mul `CodedPermuteMatrix` + exact `Dy`)
Benchmark Suite on Modal.com (`feldspar-moe-cache`).

Runs in parallel across Modal containers:
  1. Full end-to-end 100% in-codebook `Qwen/Qwen3-1.7B` (`/cache/hf/qwen3-1.7b`, already cached!)
     across `td-c0`, `td-c2g`, `td-c3g`, `td-c4g-i8` vs exact BF16 on WikiText-2
     (`/cache/wikitext-2-raw/wiki.test.raw`):
       - Exact WikiText-2 NLL / PPL, KL(BF16 || Coded), Top-1 agreement
       - Side-by-side greedy text generation (BF16 vs 100% zero-float in-codebook)
       - Saves reusable `.fsc3` checkpoints to `/cache/fsc3/` for M3 Max NEON benchmarking!
  2. Real `Qwen/Qwen3-30B-A3B` (`/cache/hf/qwen3-30b-a3b` + `/cache/hessians/qwen3-30b-a3b_mixed_128x2048`)
     layer & expert `Fspec3` profile ladder (`Td-C0`..`Td-C4g-I8`, 4-state DP E8-glue Block-4 LDLQ).

Usage:
  uvx modal run scripts/modal_coded_qwen_bench.py --profiles td-c0,td-c2g,td-c3g,td-c4g-i8
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-coded-qwen-bench"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

rust_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("build-essential", "curl", "ca-certificates", "pkg-config")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
    })
    .add_local_file(str(REPO_ROOT / "Cargo.toml"), remote_path="/workspace/twindragon/Cargo.toml", copy=True)
    .add_local_file(str(REPO_ROOT / "Cargo.lock"), remote_path="/workspace/twindragon/Cargo.lock", copy=True)
    .add_local_dir(str(REPO_ROOT / "crates"), remote_path="/workspace/twindragon/crates", copy=True)
    .add_local_dir(str(REPO_ROOT / "cuda"), remote_path="/workspace/twindragon/cuda", copy=True)
    .add_local_dir(str(REPO_ROOT / "metal"), remote_path="/workspace/twindragon/metal", copy=True)
    .run_commands(
        "cd /workspace/twindragon && "
        "cargo test --release -p twindragon-core --lib coded_ops && "
        "cargo test --release -p twindragon-ptq --lib fspec3_ptq && "
        "cargo test --release -p twindragon-runtime --lib coded_ && "
        "cargo build --release -p twindragon-runtime --bin twindragon-runtime && "
        "cp /workspace/twindragon/target/release/twindragon-runtime /usr/local/bin/twindragon-runtime",
    )
)

app = modal.App(APP_NAME, image=rust_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _run(cmd: list[str]) -> str:
    print(f"$ {' '.join(cmd)}", flush=True)
    t0 = time.time()
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    lines = []
    assert p.stdout is not None
    for line in p.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = p.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed ({rc}) after {time.time() - t0:.1f}s: {' '.join(cmd)}")
    return "".join(lines)


@app.function(
    volumes={CACHE_DIR: vol},
    cpu=32.0,
    memory=64 * 1024,
    timeout=3600,
)
def run_qwen3_1_7b_profile(
    profile: str,
    use_gptq: bool = True,
    terms: int = 3,
    kv_tail: int = 2,
    calib_tokens: int = 384,
    eval_tokens: int = 192,
    gen_tokens: int = 32,
    force_requant: bool = False,
) -> dict:
    hf_dir = f"{CACHE_DIR}/hf/qwen3-1.7b"
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    out_dir = f"{CACHE_DIR}/fsc3"
    os.makedirs(out_dir, exist_ok=True)
    tag = "ldlq" if use_gptq else "rtn"
    fsc3_path = f"{out_dir}/qwen3-1.7b-{profile}-{tag}.fsc3"

    threads = min(32, os.cpu_count() or 16)
    t_quant = 0.0
    if force_requant or not os.path.exists(fsc3_path):
        t0 = time.time()
        q_cmd = [
            "/usr/local/bin/twindragon-runtime",
            "coded-quantize",
            hf_dir,
            "--out",
            fsc3_path,
            "--profile",
            profile,
            "--kv-tail",
            str(kv_tail),
            "--terms",
            str(terms),
            "--calib-tokens",
            str(calib_tokens),
            "--threads",
            str(threads),
        ]
        if not use_gptq:
            q_cmd.append("--no-gptq")
        _run(q_cmd)
        t_quant = time.time() - t0
        vol.commit()

    b_cmd = [
        "/usr/local/bin/twindragon-runtime",
        "coded-bench",
        fsc3_path,
        "--ref-hf",
        hf_dir,
        "--terms",
        str(terms),
        "--kv-tail",
        str(kv_tail),
        "--eval-file",
        wt_path,
        "--eval-tokens",
        str(eval_tokens),
        "--gen",
        str(gen_tokens),
        "--diag",
        "--threads",
        str(threads),
        "--prompt",
        "The Hurwitz integers form a four-dimensional lattice in quaternion space, and in neural network quantization",
    ]
    out = _run(b_cmd)
    size_mb = os.path.getsize(fsc3_path) / (1024.0 * 1024.0)
    return {
        "profile": profile,
        "tag": tag,
        "terms": terms,
        "kv_tail": kv_tail,
        "fsc3_path": fsc3_path,
        "size_mb": round(size_mb, 1),
        "quant_s": round(t_quant, 1),
        "output": out,
    }


@app.local_entrypoint()
def main(
    profiles: str = "td-c0,td-c2g,td-c3g,td-c4g-i8",
    use_gptq: bool = True,
    terms: int = 3,
    kv_tail: int = 2,
    calib_tokens: int = 512,
    eval_tokens: int = 192,
    gen_tokens: int = 32,
    force_requant: bool = False,
):
    prof_list = [p.strip() for p in profiles.split(",") if p.strip()]
    print(f"Launching {len(prof_list)} parallel Modal jobs for Qwen3-1.7B: {prof_list} (gptq={use_gptq}, terms={terms}, kv_tail={kv_tail})")

    # Run all profiles in parallel across Modal containers!
    handles = [
        run_qwen3_1_7b_profile.spawn(
            profile=p,
            use_gptq=use_gptq,
            terms=(2 if p == "td-c0" else (4 if "c4" in p else terms)),
            kv_tail=(0 if p == "td-c0" else kv_tail),
            calib_tokens=calib_tokens,
            eval_tokens=eval_tokens,
            gen_tokens=gen_tokens,
            force_requant=force_requant,
        )
        for p in prof_list
    ]
    results = [h.get() for h in handles]
    print("\n" + "=" * 96)
    print("  SUMMARY — Qwen3-1.7B 100% END-TO-END IN-CODEBOOK (Modal, WikiText-2 vs Exact BF16)")
    print("=" * 96)
    for r in results:
        print(f"\n--- {r['profile']} ({r['tag']}, terms={r['terms']}, kv_tail={r['kv_tail']}, {r['size_mb']} MB, quant={r['quant_s']}s) ---")
        for line in r["output"].splitlines():
            if any(k in line for k in ("BF16  ", "In-Codebook:", "Coded :", "Body:")):
                print(line)

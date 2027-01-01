#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Scenario S1: 5-GPU Interactive & Small-Batch (b = 1, 4, 8, 16, 32) Serving Sweep
across L4, L40S, A100-80GB, H100-80GB, and H200-141GB (head-to-head vs docs/vllm_gpu_sweep.json).

Uses single-load `twindragon-runtime bench-gpu` so each checkpoint is uploaded ONCE per GPU
(5-10x faster than reloading per prompt/batch!). Also benchmarks Qwen3-235B-A22B (moe-f24 49 GiB,
moe-f600 62 GiB, moe-h2 69 GiB) on a SINGLE 80 GB A100/H100 where every vLLM 235B config OOMs.

Modes:
  --mode profile : Fast H200 parity test + batched decode stage profiling (b=8,16,32 @128 & @2048)
                   on Qwen3-30B-A3B (moe-h3) and Qwen3-235B-A22B (moe-f600, moe-h3).
  --mode full    : Parallel 5-GPU sweep (L4, L40S, A100-80GB, H100, H200) writing docs/scenarios_s1_gpu.json.

Usage:
  uvx modal run scripts/modal_scenarios_s1.py --mode profile
  uvx modal run scripts/modal_scenarios_s1.py --mode full --out-json docs/scenarios_s1_gpu.json
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-scenarios-s1"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

twindragon_cuda_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("build-essential", "curl", "ca-certificates", "pkg-config")
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
    })
    .add_local_file(str(REPO_ROOT / "Cargo.toml"), remote_path="/workspace/twindragon/Cargo.toml")
    .add_local_dir(str(REPO_ROOT / "crates"), remote_path="/workspace/twindragon/crates")
    .add_local_dir(str(REPO_ROOT / "cuda"), remote_path="/workspace/twindragon/cuda")
    .add_local_dir(str(REPO_ROOT / "metal"), remote_path="/workspace/twindragon/metal")
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _gpu_info() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


def _build_twindragon(arch: str) -> float:
    env = os.environ.copy()
    env["TWINDRAGON_CUDA_ARCH"] = arch
    t0 = time.time()
    p = subprocess.run(
        ["cargo", "build", "--release", "-p", "twindragon-runtime"],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    dt = round(time.time() - t0, 1)
    if p.returncode != 0:
        print("BUILD STDOUT:\n", p.stdout[-4000:], flush=True)
        print("BUILD STDERR:\n", p.stderr[-4000:], flush=True)
        raise RuntimeError(f"cargo build failed (rc={p.returncode})")
    print(f"Built twindragon-runtime ({arch}) in {dt}s", flush=True)
    return dt


def _run_cuda_tests(arch: str) -> bool:
    env = os.environ.copy()
    env["TWINDRAGON_CUDA_ARCH"] = arch
    p = subprocess.run(
        [
            "cargo", "test", "--release", "-p", "twindragon-runtime", "--lib",
            "--", "--test-threads=1", "--nocapture",
            "verify_moe_f24_and_f600_cpu_and_gpu_parity",
            "verify_moe_h1_and_h12_cpu_and_gpu_parity",
            "verify_metal_gpu_vs_cpu_moe_parity",
            "verify_gpu_imma64_polytope_and_eval_probe_parity",
        ],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    print("CUDA PARITY TESTS:\n" + p.stdout[-3000:], flush=True)
    if p.returncode != 0:
        print("TEST STDERR:\n" + p.stderr[-3000:], flush=True)
        raise RuntimeError(f"CUDA parity tests failed (rc={p.returncode})")
    return True


def _find_tokenizer(model_key: str) -> str:
    if model_key == "olmoe":
        cands = [
            f"{CACHE_DIR}/hf/olmoe/tokenizer.json",
            f"{CACHE_DIR}/hf/OLMoE-1B-7B-0924/tokenizer.json",
        ]
        pat = "models--allenai--OLMoE*"
    elif model_key == "qwen3-30b":
        cands = [
            f"{CACHE_DIR}/hf/qwen3-30b-a3b/tokenizer.json",
            f"{CACHE_DIR}/hf/Qwen3-30B-A3B/tokenizer.json",
        ]
        pat = "models--Qwen--Qwen3-30B-A3B*"
    else:
        cands = [
            f"{CACHE_DIR}/hf/qwen3-235b-a22b-instruct-2507/tokenizer.json",
            f"{CACHE_DIR}/hf/Qwen3-235B-A22B-Instruct-2507/tokenizer.json",
        ]
        pat = "models--Qwen--Qwen3-235B*"

    for c in cands:
        if os.path.exists(c):
            return c
    for root in [Path(f"{CACHE_DIR}/hf_home/hub"), Path(f"{CACHE_DIR}/hf"), Path(CACHE_DIR)]:
        if root.exists():
            for d in root.glob(pat):
                for tok in d.rglob("tokenizer.json"):
                    return str(tok)
    for tok in Path(CACHE_DIR).rglob("tokenizer.json"):
        s = str(tok).lower().replace("-", "")
        if model_key == "olmoe" and "olmoe" in s:
            return str(tok)
        if model_key == "qwen3-30b" and "30b" in s:
            return str(tok)
        if model_key == "qwen3-235b" and "235b" in s:
            return str(tok)
    raise FileNotFoundError(f"tokenizer.json not found for {model_key}")


def _run_bench_gpu(
    model_name: str,
    label: str,
    fspr_path: str,
    tok_path: str,
    pp_lens: str,
    batches: str,
    batch_ctx: str = "128",
    reps: int = 3,
    kv: str = "f16",
    profile_batch: bool = False,
) -> dict:
    bin_path = "/workspace/twindragon/target/release/twindragon-runtime"
    cmd = [
        bin_path, "bench-gpu", fspr_path,
        "--tokenizer", tok_path,
        "--pp-lens", pp_lens,
        "--batches", batches,
        "--batch-ctx", batch_ctx,
        "--gen", "64",
        "--reps", str(reps),
        "--kv", kv,
        "--max-seq", "4096",
    ]
    env = os.environ.copy()
    if profile_batch:
        env["TWINDRAGON_CUDA_PROFILE_BATCH"] = "1"
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=1800)
    elapsed = round(time.time() - t0, 1)
    if p.stderr:
        print(f"--- [{model_name} {label}] ({elapsed}s, rc={p.returncode}) ---\n{p.stderr.strip()}", flush=True)
    parsed = None
    for line in reversed(p.stdout.splitlines()):
        if line.startswith("BENCH_GPU_JSON:"):
            parsed = json.loads(line[len("BENCH_GPU_JSON:"):])
            break
    if parsed is None:
        return {
            "model": model_name,
            "label": label,
            "checkpoint": os.path.basename(fspr_path),
            "ok": False,
            "elapsed_s": elapsed,
            "error": (p.stderr or p.stdout)[-1200:],
        }
    parsed["model"] = model_name
    parsed["label"] = label
    parsed["checkpoint"] = os.path.basename(fspr_path)
    parsed["ok"] = True
    parsed["elapsed_s"] = elapsed
    if profile_batch:
        parsed["profile_lines"] = [
            ln.strip() for ln in p.stderr.splitlines() if "PROFILE" in ln or "LMHead" in ln
        ]
    return parsed


def _build_specs_for_gpu(gpu_label: str) -> list[dict]:
    fspr = Path(f"{CACHE_DIR}/fspr")
    specs: list[dict] = []

    def add(model_name: str, model_key: str, label: str, fname: str, batches: str, batch_ctx: str = "128"):
        fp = fspr / fname
        if fp.exists():
            specs.append({
                "model": model_name,
                "model_key": model_key,
                "label": label,
                "path": str(fp),
                "batches": batches,
                "batch_ctx": batch_ctx,
            })

    # OLMoE-1B-7B (~2-4 GiB -> fits all 5 GPUs easily at b=4,8,16,32!)
    for lbl, fn in [
        ("moe-h4", "olmoe-moe-h4.fspr"),
        ("moe-h3", "olmoe-moe-h3-full-ldlq.fspr"),
        ("moe-h23", "olmoe-moe-h23-full-ldlq.fspr"),
    ]:
        add("OLMoE-1B-7B", "olmoe", lbl, fn, "4,8,16,32")

    # Qwen3-30B-A3B (~11-16 GiB -> fits all 5 GPUs; on 24GB L4, b=4,8,16,32 fits cleanly with FP16 KV!)
    for lbl, fn in [
        ("moe-h4", "qwen3-30b-a3b-moe-h4.fspr"),
        ("moe-h34", "qwen3-30b-a3b-moe-h34.fspr"),
        ("moe-h3", "qwen3-30b-a3b-moe-h3-full-ldlq.fspr"),
        ("moe-h23", "qwen3-30b-a3b-moe-h23-full-ldlq.fspr"),
    ]:
        add("Qwen3-30B-A3B", "qwen3-30b", lbl, fn, "4,8,16,32", "128,2048" if gpu_label == "H200" else "128")

    # Qwen3-235B-A22B:
    # - On 80 GB A100/H100: moe-f24 (49 GiB), moe-f600 (62 GiB), moe-h2 (69 GiB) ALL FIT!
    #   (Every single vLLM 235B config OOMs on 80 GB GPUs!)
    # - On 141 GB H200: full ladder + b=4,8,16,32 (at @128 and @2048!)
    m235 = "qwen3-235b-a22b-instruct-2507"
    if gpu_label in ("A100-80GB", "H100"):
        for lbl, fn, bs in [
            ("moe-f24", f"{m235}-moe-f24-mixed-bw-e2e-kl-a7.fspr", "4,8,16,32"),
            ("moe-f600", f"{m235}-moe-f600-mixed-bw-e2e-kl-a7.fspr", "4,8,16,32"),
            ("moe-h2", f"{m235}-moe-h2-mixed-bw-e2e-kl-a7.fspr", "4,8,16"),
        ]:
            add("Qwen3-235B-A22B", "qwen3-235b", lbl, fn, bs)
    elif gpu_label == "H200":
        for lbl, fn in [
            ("moe-h3", f"{m235}-moe-h3-mixed-bw-e2e-kl-a7.fspr"),
            ("moe-h23", f"{m235}-moe-h23-mixed-bw-e2e-kl-a7.fspr"),
            ("moe-h2", f"{m235}-moe-h2-mixed-bw-e2e-kl-a7.fspr"),
            ("moe-f600", f"{m235}-moe-f600-mixed-bw-e2e-kl-a7.fspr"),
            ("moe-f24", f"{m235}-moe-f24-mixed-bw-e2e-kl-a7.fspr"),
        ]:
            add("Qwen3-235B-A22B", "qwen3-235b", lbl, fn, "4,8,16,32", "128,2048")

    return specs


def _run_gpu_tier(gpu_label: str, arch: str, reps: int = 3) -> dict:
    try:
        vol.reload()
    except Exception:
        pass
    smi = _gpu_info()
    print(f"=== [{gpu_label}] {smi} ===", flush=True)
    build_s = _build_twindragon(arch)
    specs = _build_specs_for_gpu(gpu_label)
    print(f"[{gpu_label}] Running {len(specs)} checkpoints...", flush=True)
    tok_cache: dict[str, str] = {}
    rows = []
    for sp in specs:
        mk = sp["model_key"]
        if mk not in tok_cache:
            tok_cache[mk] = _find_tokenizer(mk)
        res = _run_bench_gpu(
            sp["model"], sp["label"], sp["path"], tok_cache[mk],
            pp_lens="128,512,2048",
            batches=sp["batches"],
            batch_ctx=sp["batch_ctx"],
            reps=reps,
        )
        res["gpu"] = gpu_label
        rows.append(res)
    return {"gpu": gpu_label, "arch": arch, "smi": smi, "build_s": build_s, "rows": rows}


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=1800)
def profile_batched_h200() -> dict:
    try:
        vol.reload()
    except Exception:
        pass
    smi = _gpu_info()
    print(f"=== [PROFILE H200] {smi} ===", flush=True)
    build_s = _build_twindragon("sm_90")
    _run_cuda_tests("sm_90")

    fspr = Path(f"{CACHE_DIR}/fspr")
    avail = sorted(p.name for p in fspr.glob("*.fspr"))
    print(f"Cached .fspr checkpoints ({len(avail)}): {avail[:25]}", flush=True)

    rows = []
    # 1. Qwen3-30B-A3B moe-h3 (fast 15 GiB load)
    tok30 = _find_tokenizer("qwen3-30b")
    p30 = fspr / "qwen3-30b-a3b-moe-h3-full-ldlq.fspr"
    if p30.exists():
        rows.append(_run_bench_gpu(
            "Qwen3-30B-A3B", "moe-h3", str(p30), tok30,
            pp_lens="128,512,2048", batches="4,8,16,32", batch_ctx="128,2048",
            reps=2, profile_batch=True,
        ))
    # 2. Qwen3-235B-A22B moe-f600 (62 GiB) for fast batched decode profile verification
    tok235 = _find_tokenizer("qwen3-235b")
    m235 = "qwen3-235b-a22b-instruct-2507"
    for lbl in ["moe-f600"]:
        p235 = fspr / f"{m235}-{lbl}-mixed-bw-e2e-kl-a7.fspr"
        if p235.exists():
            rows.append(_run_bench_gpu(
                "Qwen3-235B-A22B", lbl, str(p235), tok235,
                pp_lens="128,2048", batches="4,8,16,32", batch_ctx="128,2048",
                reps=2, profile_batch=True,
            ))
    return {"gpu": "H200", "smi": smi, "build_s": build_s, "rows": rows}


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="L4", memory=32 * 1024, timeout=2400)
def sweep_l4() -> dict:
    return _run_gpu_tier("L4", "sm_89", reps=3)


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="L40S", memory=64 * 1024, timeout=2400)
def sweep_l40s() -> dict:
    return _run_gpu_tier("L40S", "sm_89", reps=3)


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="A100-80GB", memory=128 * 1024, timeout=3600)
def sweep_a100() -> dict:
    return _run_gpu_tier("A100-80GB", "sm_80", reps=3)


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=128 * 1024, timeout=3600)
def sweep_h100() -> dict:
    return _run_gpu_tier("H100", "sm_90", reps=3)


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=3600)
def sweep_h200() -> dict:
    return _run_gpu_tier("H200", "sm_90", reps=3)


@app.local_entrypoint()
def main(mode: str = "profile", out_json: str = ""):
    if mode == "profile":
        res = profile_batched_h200.remote()
        if out_json:
            Path(out_json).write_text(json.dumps(res, indent=2) + "\n")
            print(f"Saved profile results to {out_json}")
        return

    if mode == "full":
        handles = {
            "L4": sweep_l4.spawn(),
            "L40S": sweep_l40s.spawn(),
            "A100-80GB": sweep_a100.spawn(),
            "H100": sweep_h100.spawn(),
            "H200": sweep_h200.spawn(),
        }
        out = {}
        for k, h in handles.items():
            out[k] = h.get()
            print(f"=== Completed {k}: {len(out[k].get('rows', []))} checkpoints ===", flush=True)
        target = out_json or str(REPO_ROOT / "docs/scenarios_s1_gpu.json")
        Path(target).write_text(json.dumps(out, indent=2) + "\n")
        print(f"Saved 5-GPU Scenario S1 results to {target}")
        return

    raise ValueError(f"Unknown mode: {mode}")

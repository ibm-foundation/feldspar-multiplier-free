#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Full-Model NVIDIA CUDA Verification & Head-to-Head Benchmark Suite on Modal.

Uses two fast prebuilt/lightweight Modal images (no 40-minute llama.cpp CMake build!):
  1. `twindragon_cuda_image`: `nvidia/cuda:12.6.3-devel-ubuntu22.04` + Rust (`rustup minimal`)
     -> compiles `twindragon-runtime` with native CUDA (`cuda/twindragon_cuda_rt.cu`),
        runs full `cargo test --release -p twindragon-runtime --lib` CPU-vs-CUDA parity suite,
        and benchmarks `OLMoE-1B-7B` & `Qwen3-30B-A3B` `.fspr` checkpoints on L4, L40S, A100-80GB, H100.
  2. `llamacpp_cuda_image`: official prebuilt `ghcr.io/ggml-org/llama.cpp:full-cuda`
     -> benchmarks `llama-bench -ngl 99 -p 128 -n 64` on the exact same GPUs and `/cache/gguf/` models.

Usage:
  uvx modal run scripts/modal_cuda_full_bench.py --mode test
  uvx modal run scripts/modal_cuda_full_bench.py --mode all
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-cuda-full-bench"
VOLUME_NAME = "feldspar-moe-cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

twindragon_cuda_image = (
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

llamacpp_cuda_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:full-cuda",
        add_python="3.12",
    )
    .entrypoint([])
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

PROMPT_128 = (
    "The quaternion number system extends the complex numbers to four dimensions, "
    "introduced by William Rowan Hamilton in 1843. Every unit quaternion represents a "
    "three-dimensional rotation, and the Hurwitz integers form a maximal order whose "
    "24 units give the vertices of the 24-cell in four-dimensional Euclidean space. "
    "In modern neural network quantization, structured four-dimensional lattices reduce "
    "quantization distortion significantly compared to independent scalar rounding while "
    "enabling fast integer dot products on both CPUs and GPUs. Explain the geometric "
    "relationship between the D4 root lattice, the Hurwitz integer ring, and efficient "
    "low-bit matrix multiplication in transformer inference:"
)


def _gpu_info() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _build_twindragon(arch: str) -> tuple[bool, str]:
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
    dt = time.time() - t0
    out = f"[cargo build -p twindragon-runtime arch={arch} in {dt:.1f}s rc={p.returncode}]\n{p.stdout}\n{p.stderr}"
    return p.returncode == 0, out


def _find_tokenizer(model_key: str) -> str | None:
    if model_key == "olmoe":
        candidates = ["/cache/hf/olmoe/tokenizer.json", "/cache/hf/OLMoE-1B-7B-0924/tokenizer.json"]
        hub_pattern = "models--allenai--OLMoE*"
    else:
        candidates = ["/cache/hf/qwen3-30b-a3b/tokenizer.json", "/cache/hf/Qwen3-30B-A3B/tokenizer.json"]
        hub_pattern = "models--Qwen--Qwen3-30B-A3B*"

    for c in candidates:
        if os.path.exists(c):
            return c
    hub = Path("/cache/hf_home/hub")
    if hub.exists():
        for d in hub.glob(hub_pattern):
            for tok in d.rglob("tokenizer.json"):
                return str(tok)
    for tok in Path("/cache").rglob("tokenizer.json"):
        if model_key.replace("-", "") in str(tok).lower().replace("-", ""):
            return str(tok)
    return None


def _run_twindragon_bench(fspr_path: str, tok_path: str, max_tokens: int = 64) -> dict:
    bin_path = "/workspace/twindragon/target/release/twindragon-runtime"
    cmd = [
        bin_path,
        "run",
        fspr_path,
        "--gpu",
        "--warmup",
        "--temp",
        "0",
        "--max-tokens",
        str(max_tokens),
        "--max-seq",
        "1024",
        "--tokenizer",
        tok_path,
        "--prompt",
        PROMPT_128,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    stderr = p.stderr
    m = re.search(
        r"Prefill:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s;\s*([\d.]+)\s*ms GPU\)\s*\|\s*"
        r"Decode:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s wall;\s*([\d.]+)\s*ms GPU kernel\s*/\s*([\d.]+)\s*ms wall\)",
        stderr,
    )
    parsed = {}
    if m:
        gpu_ms = float(m.group(6))
        parsed = {
            "prompt_toks": int(m.group(1)),
            "prefill_tps": float(m.group(2)),
            "prefill_gpu_ms": float(m.group(3)),
            "decode_toks": int(m.group(4)),
            "decode_wall_tps": float(m.group(5)),
            "decode_gpu_ms": gpu_ms,
            "decode_gpu_tps": round((1000.0 / gpu_ms), 1) if gpu_ms > 0 else 0.0,
            "decode_wall_ms": float(m.group(7)),
        }
    return {
        "checkpoint": os.path.basename(fspr_path),
        "size_gb": round(os.path.getsize(fspr_path) / (1024**3), 2),
        "ok": p.returncode == 0,
        "parsed": parsed,
        "sample_text": p.stdout[len(PROMPT_128):len(PROMPT_128) + 220].strip() if p.returncode == 0 else "",
        "stderr_tail": "\n".join(stderr.splitlines()[-10:]),
    }


def _bench_twindragon_on_gpu(gpu_label: str, arch: str, run_tests: bool = False) -> dict:
    smi = _gpu_info()
    ok, build_log = _build_twindragon(arch)
    res: dict = {"gpu": gpu_label, "arch": arch, "smi": smi, "build_ok": ok}
    if not ok:
        res["build_log"] = build_log
        return res

    if run_tests:
        env = os.environ.copy()
        env["TWINDRAGON_CUDA_ARCH"] = arch
        tp = subprocess.run(
            ["cargo", "test", "--release", "-p", "twindragon-runtime", "--lib"],
            cwd="/workspace/twindragon",
            env=env,
            capture_output=True,
            text=True,
        )
        res["tests_ok"] = tp.returncode == 0
        res["tests_stdout"] = tp.stdout
        res["tests_stderr"] = tp.stderr

    olmoe_tok = _find_tokenizer("olmoe")
    qwen_tok = _find_tokenizer("qwen3-30b-a3b")
    res["tokenizers"] = {"olmoe": olmoe_tok, "qwen3-30b-a3b": qwen_tok}

    twindragon_results = []
    fspr_dir = Path("/cache/fspr")
    olmoe_fsprs = [
        "olmoe-moe-h4.fspr",
        "olmoe-moe-h34.fspr",
        "olmoe-moe-h3-full-ldlq.fspr",
        "olmoe-moe-h23-full-ldlq.fspr",
    ]
    qwen_fsprs = [
        "qwen3-30b-a3b-moe-h4.fspr",
        "qwen3-30b-a3b-moe-h34.fspr",
        "qwen3-30b-a3b-moe-h3-full-ldlq.fspr",
        "qwen3-30b-a3b-moe-h23-full-ldlq.fspr",
    ]
    if olmoe_tok:
        for fn in olmoe_fsprs:
            fp = fspr_dir / fn
            if fp.exists():
                twindragon_results.append({"model": "OLMoE-1B-7B", **_run_twindragon_bench(str(fp), olmoe_tok)})
    if qwen_tok:
        for fn in qwen_fsprs:
            fp = fspr_dir / fn
            if fp.exists():
                twindragon_results.append({"model": "Qwen3-30B-A3B", **_run_twindragon_bench(str(fp), qwen_tok)})

    res["feldspar"] = twindragon_results
    return res


def _bench_llamacpp_on_gpu(gpu_label: str) -> dict:
    smi = _gpu_info()
    # Locate llama-bench inside official ghcr.io/ggml-org/llama.cpp:full-cuda image
    bench_bin = None
    for cand in ["/app/llama-bench", "/usr/local/bin/llama-bench", "/llama-bench"]:
        if os.path.exists(cand):
            bench_bin = cand
            break
    if not bench_bin:
        w = subprocess.run(["which", "llama-bench"], capture_output=True, text=True)
        if w.returncode == 0:
            bench_bin = w.stdout.strip()
    if not bench_bin:
        return {"gpu": gpu_label, "smi": smi, "ok": False, "error": "llama-bench not found in container"}

    rows = []
    for model_name, sub in [("OLMoE-1B-7B", "olmoe"), ("Qwen3-30B-A3B", "qwen3-30b-a3b")]:
        gdir = Path("/cache/gguf") / sub
        if not gdir.exists():
            continue
        for gf in sorted(gdir.glob("*.gguf")):
            cmd = [bench_bin, "-m", str(gf), "-ngl", "99", "-p", "128", "-n", "64", "-r", "3", "-o", "json"]
            p = subprocess.run(cmd, capture_output=True, text=True)
            parsed = {}
            if p.returncode == 0:
                try:
                    data = json.loads(p.stdout)
                    for r in data:
                        if r.get("n_prompt", 0) > 0 and r.get("n_gen", 0) == 0:
                            parsed["prefill_tps"] = round(float(r.get("avg_ts", 0.0)), 1)
                        elif r.get("n_gen", 0) > 0 and r.get("n_prompt", 0) == 0:
                            parsed["decode_tps"] = round(float(r.get("avg_ts", 0.0)), 1)
                except Exception as e:
                    parsed["parse_err"] = str(e)
            rows.append({
                "model": model_name,
                "checkpoint": gf.name,
                "size_gb": round(gf.stat().st_size / (1024**3), 2),
                "ok": p.returncode == 0,
                "parsed": parsed,
                "stderr_tail": "\n".join(p.stderr.splitlines()[-6:]) if p.returncode != 0 else "",
            })
    return {"gpu": gpu_label, "smi": smi, "ok": True, "llamacpp": rows}


@app.function(image=twindragon_cuda_image, gpu="L4", timeout=900, volumes={"/cache": vol})
def twindragon_l4(run_tests: bool = False) -> dict:
    return _bench_twindragon_on_gpu("L4", "sm_89", run_tests=run_tests)


@app.function(image=twindragon_cuda_image, gpu="L40S", timeout=900, volumes={"/cache": vol})
def twindragon_l40s(run_tests: bool = True) -> dict:
    return _bench_twindragon_on_gpu("L40S", "sm_89", run_tests=run_tests)


@app.function(image=twindragon_cuda_image, gpu="A100-80GB", timeout=900, volumes={"/cache": vol})
def twindragon_a100(run_tests: bool = False) -> dict:
    return _bench_twindragon_on_gpu("A100-80GB", "sm_80", run_tests=run_tests)


@app.function(image=twindragon_cuda_image, gpu="H100", timeout=900, volumes={"/cache": vol})
def twindragon_h100(run_tests: bool = False) -> dict:
    return _bench_twindragon_on_gpu("H100", "sm_90", run_tests=run_tests)


@app.function(image=llamacpp_cuda_image, gpu="L4", timeout=900, volumes={"/cache": vol})
def llamacpp_l4() -> dict:
    return _bench_llamacpp_on_gpu("L4")


@app.function(image=llamacpp_cuda_image, gpu="L40S", timeout=900, volumes={"/cache": vol})
def llamacpp_l40s() -> dict:
    return _bench_llamacpp_on_gpu("L40S")


@app.function(image=llamacpp_cuda_image, gpu="A100-80GB", timeout=900, volumes={"/cache": vol})
def llamacpp_a100() -> dict:
    return _bench_llamacpp_on_gpu("A100-80GB")


@app.function(image=llamacpp_cuda_image, gpu="H100", timeout=900, volumes={"/cache": vol})
def llamacpp_h100() -> dict:
    return _bench_llamacpp_on_gpu("H100")


@app.local_entrypoint()
def main(mode: str = "all"):
    if mode == "test":
        r = twindragon_l40s.remote(run_tests=True)
        print(f"GPU: L40S | {r.get('smi')} | build_ok={r.get('build_ok')} | tests_ok={r.get('tests_ok')}")
        if not r.get("build_ok"):
            print(r.get("build_log", ""))
            return
        print(r.get("tests_stdout", ""))
        if not r.get("tests_ok"):
            print(r.get("tests_stderr", ""))
        for row in r.get("feldspar", []):
            p = row.get("parsed", {})
            print(
                f"  {row['model']:14s} | {row['checkpoint']:36s} ({row['size_gb']:5.2f} GiB) | "
                f"pp={p.get('prefill_tps', 0):7.1f} t/s | "
                f"tg={p.get('decode_wall_tps', 0):6.1f} t/s wall ({p.get('decode_gpu_tps', 0):6.1f} GPU, {p.get('decode_gpu_ms', 0):.2f} ms)"
            )
            if row.get("sample_text"):
                print(f"    sample: {row['sample_text'][:110]!r}")
        return

    # Fan out Twindragon CUDA containers in parallel (and optionally llama.cpp CUDA unless --mode twindragon)
    f_handles = [
        ("L4", twindragon_l4.spawn(run_tests=False)),
        ("L40S", twindragon_l40s.spawn(run_tests=True)),
        ("A100-80GB", twindragon_a100.spawn(run_tests=False)),
        ("H100", twindragon_h100.spawn(run_tests=False)),
    ]
    l_handles = []
    if mode != "feldspar":
        l_handles = [
            ("L4", llamacpp_l4.spawn()),
            ("L40S", llamacpp_l40s.spawn()),
            ("A100-80GB", llamacpp_a100.spawn()),
            ("H100", llamacpp_h100.spawn()),
        ]

    out_path = REPO_ROOT / "docs" / "cuda_full_bench.json"
    prev = json.loads(out_path.read_text()) if (mode == "feldspar" and out_path.exists()) else {}

    merged = {}
    for label, h in f_handles:
        r = h.get()
        merged[label] = r
        if mode == "feldspar" and label in prev:
            merged[label]["llamacpp_meta"] = prev[label].get("llamacpp_meta", {})
            merged[label]["llamacpp"] = prev[label].get("llamacpp", [])
    for label, h in l_handles:
        r = h.get()
        merged[label]["llamacpp_meta"] = {"ok": r.get("ok"), "error": r.get("error")}
        merged[label]["llamacpp"] = r.get("llamacpp", [])

    for label in ["L4", "L40S", "A100-80GB", "H100"]:
        r = merged[label]
        print("=" * 94)
        print(f"GPU: {label} | {r.get('smi')} | build_ok={r.get('build_ok')} | tests_ok={r.get('tests_ok')}")
        if not r.get("build_ok"):
            print(r.get("build_log", ""))
            continue
        if r.get("tests_stdout"):
            print(r["tests_stdout"])
        print("--- Twindragon CUDA ---")
        for row in r.get("feldspar", []):
            p = row.get("parsed", {})
            print(
                f"  {row['model']:14s} | {row['checkpoint']:36s} ({row['size_gb']:5.2f} GiB) | "
                f"pp={p.get('prefill_tps', 0):7.1f} t/s | "
                f"tg={p.get('decode_wall_tps', 0):6.1f} t/s wall ({p.get('decode_gpu_tps', 0):6.1f} GPU, {p.get('decode_gpu_ms', 0):.2f} ms)"
            )
            if row.get("sample_text"):
                print(f"    sample: {row['sample_text'][:100]!r}")
        print("--- llama.cpp CUDA (-ngl 99) ---")
        for row in r.get("llamacpp", []):
            p = row.get("parsed", {})
            print(
                f"  {row['model']:14s} | {row['checkpoint']:36s} ({row['size_gb']:5.2f} GiB) | "
                f"pp128={p.get('prefill_tps', 0):7.1f} t/s | tg64={p.get('decode_tps', 0):6.1f} t/s"
            )

    out_path = REPO_ROOT / "docs" / "cuda_full_bench.json"
    out_path.write_text(json.dumps(merged, indent=2))
    print(f"\nSaved full NVIDIA CUDA benchmark JSON -> {out_path}")

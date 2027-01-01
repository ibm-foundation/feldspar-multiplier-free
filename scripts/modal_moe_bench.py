#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Twindragon MoE Scale-Up & Head-to-Head Benchmark Harness on Modal.com.

Supports:
  - allenai/OLMoE-1B-7B-0924 (6.9B total / 1.3B active, 64 experts, top-8)
  - Qwen/Qwen3-30B-A3B       (30.5B total / 3.3B active, 128 experts, top-8)
  - Qwen/Qwen3-235B-A22B     (235B total / 22B active, 128 experts, top-8)

Usage:
  uvx modal run scripts/modal_moe_bench.py --model olmoe --profiles moe-h4,moe-h34,moe-h3
  uvx modal run scripts/modal_moe_bench.py --model qwen3-30b-a3b --profiles moe-h4,moe-h34
  uvx modal volume get feldspar-moe-cache /fspr/qwen3-30b-a3b-moe-h4.fspr ./
"""

import os
import subprocess
import time
from pathlib import Path
import modal

APP_NAME = "twindragon-moe-scale"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"

MODELS = {
    "olmoe": {
        "hf_repo": "allenai/OLMoE-1B-7B-0924",
        "gguf_repo": "allenai/OLMoE-1B-7B-0924-GGUF",
        "gguf_quants": ["q4_k_m", "q3_k_m", "q2_k"],
        "eval_bf16": True,
    },
    "qwen3-30b-a3b": {
        "hf_repo": "Qwen/Qwen3-30B-A3B",
        "gguf_repo": "unsloth/Qwen3-30B-A3B-GGUF",
        "gguf_quants": ["q4_k_m", "iq4_xs", "q3_k_m"],
        "eval_bf16": False,
    },
    "qwen2-57b-a14b": {
        "hf_repo": "Qwen/Qwen2-57B-A14B",
        "gguf_repo": "bartowski/Qwen2-57B-A14B-GGUF",
        "gguf_quants": ["q4_k_m", "iq4_xs", "q3_k_m"],
        "eval_bf16": False,
    },
}

REPO_ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install(
        "build-essential",
        "cmake",
        "curl",
        "git",
        "pkg-config",
        "unzip",
        "libcurl4-openssl-dev",
        "libopenblas-dev",
    )
    .pip_install("huggingface_hub[hf_transfer]")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable",
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp && "
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DLLAMA_CURL=OFF && "
        "cmake --build /opt/llama.cpp/build --target llama-bench llama-perplexity -j$(nproc)",
    )
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/workspace/twindragon",
        ignore=["target", ".git", ".DS_Store", "**/.DS_Store", "*.fspr", "*.gguf", "*.safetensors"],
    )
)

app = modal.App(APP_NAME, image=image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def run_cmd(cmd: list[str], cwd: str | None = None, env: dict | None = None) -> str:
    print(f"$ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env, text=True, capture_output=True)
    if proc.stdout:
        print(proc.stdout, flush=True)
    if proc.stderr:
        print(proc.stderr, flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc.stdout + "\n" + proc.stderr


def ensure_wikitext2() -> str:
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    if not os.path.exists(wt_path):
        os.makedirs(CACHE_DIR, exist_ok=True)
        zip_path = f"{CACHE_DIR}/wikitext-2-raw-v1.zip"
        run_cmd([
            "curl", "-L", "-o", zip_path,
            "https://huggingface.co/datasets/ggml-org/ci/resolve/main/wikitext-2-raw-v1.zip",
        ])
        run_cmd(["unzip", "-o", zip_path, "-d", CACHE_DIR])
    return wt_path


@app.function(
    volumes={CACHE_DIR: vol},
    cpu=16.0,
    memory=64 * 1024,
    timeout=3600,
)
def run_moe_suite(
    model_key: str = "olmoe",
    profiles: str = "moe-h4,moe-h34,moe-h3",
    chunks: int = 4,
    skip_llamacpp: bool = False,
    force_requant: bool = False,
) -> dict:
    from huggingface_hub import hf_hub_download, snapshot_download

    if model_key not in MODELS:
        raise ValueError(f"Unknown model_key '{model_key}' (choose from {list(MODELS)})")
    spec = MODELS[model_key]
    threads = min(16, os.cpu_count() or 8)

    env = os.environ.copy()
    env["PATH"] = f"/root/.cargo/bin:{env.get('PATH', '')}"
    env["RUSTFLAGS"] = "-C target-cpu=native"
    env["TWINDRAGON_USE_OPENBLAS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = str(threads)

    # 1. Build twindragon-runtime with native AVX2/AVX-512 + OpenBLAS on Modal CPU
    run_cmd(["cargo", "build", "--release", "-p", "twindragon-runtime"], cwd="/workspace/twindragon", env=env)
    fspr_bin = "/workspace/twindragon/target/release/twindragon-runtime"

    # 2. Download HF BF16 model + WikiText-2 into persistent Modal Volume
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    os.makedirs(hf_dir, exist_ok=True)
    print(f"Syncing {spec['hf_repo']} -> {hf_dir} ...", flush=True)
    snapshot_download(
        repo_id=spec["hf_repo"],
        local_dir=hf_dir,
        allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
    )
    wt_path = ensure_wikitext2()
    vol.commit()

    fspr_dir = f"{CACHE_DIR}/fspr"
    os.makedirs(fspr_dir, exist_ok=True)
    results = {"model": model_key, "hf_repo": spec["hf_repo"], "bf16_ref": "", "feldspar": [], "llamacpp": []}

    if spec.get("eval_bf16", False):
        bf16_ppl = run_cmd(
            [
                fspr_bin, "ppl", hf_dir,
                "--profile", "bf16",
                "--corpus", wt_path,
                "--chunks", str(chunks),
                "--threads", str(threads),
            ],
            env=env,
        )
        results["bf16_ref"] = bf16_ppl.strip().splitlines()[-1] if bf16_ppl.strip() else ""

    prompt = (
        "In modern sparse Mixture-of-Experts transformer architectures, each feed-forward block replaces "
        "a single dense multilayer perceptron with a learned gating router that selects the top k experts "
        "per token from a pool of dozens or hundreds of specialized sub-networks. This conditional computation "
        "decouples total model parameter count from per-token floating-point operations, allowing a "
        "seven-billion or thirty-billion parameter model to activate only one to three billion parameters "
        "per generated token. However, during autoregressive decoding on edge and workstation hardware, "
        "memory bandwidth becomes the dominant bottleneck because every routed expert must be streamed "
        "from unified memory into compute registers for each token. Explain how Hurwitz quaternion lattice "
        "quantization reduces DRAM traffic for sparse experts:"
    )

    # 3. Quantize + evaluate each requested Twindragon MoE profile (streaming layer-by-layer!)
    for prof in [p.strip() for p in profiles.split(",") if p.strip()]:
        out_fspr = f"{fspr_dir}/{model_key}-{prof}.fspr"
        if force_requant or not os.path.exists(out_fspr):
            t0 = time.time()
            run_cmd(
                [fspr_bin, "quantize", hf_dir, "--out", out_fspr, "--profile", prof, "--threads", str(threads)],
                env=env,
            )
            print(f"Quantized {prof} in {time.time() - t0:.1f}s", flush=True)
            vol.commit()

        size_mb = os.path.getsize(out_fspr) / (1024 * 1024)
        ppl_out = run_cmd(
            [
                fspr_bin, "ppl", out_fspr,
                "--tokenizer", f"{hf_dir}/tokenizer.json",
                "--corpus", wt_path,
                "--chunks", str(chunks),
                "--threads", str(threads),
            ],
            env=env,
        )
        run_out = run_cmd(
            [
                fspr_bin, "run", out_fspr,
                "--tokenizer", f"{hf_dir}/tokenizer.json",
                "--prompt", prompt,
                "--max-tokens", "64",
                "--temp", "0",
                "--kv", "i8",
                "--threads", str(threads),
            ],
            env=env,
        )
        results["feldspar"].append({
            "profile": prof,
            "file": out_fspr,
            "size_mb": round(size_mb, 1),
            "ppl_log": ppl_out.strip().splitlines()[-1] if ppl_out.strip() else "",
            "run_log": [ln for ln in run_out.splitlines() if "Prefill:" in ln or "Loaded" in ln],
        })

    # 4. Head-to-head llama.cpp MoE baseline on the exact same Modal CPU
    if not skip_llamacpp:
        from huggingface_hub import HfApi
        gguf_dir = f"{CACHE_DIR}/gguf/{model_key}"
        os.makedirs(gguf_dir, exist_ok=True)
        repo_files = [f for f in HfApi().list_repo_files(spec["gguf_repo"]) if f.lower().endswith(".gguf")]
        selected = []
        for q in spec["gguf_quants"]:
            matches = [f for f in repo_files if q in f.lower() and "00001-of-" not in f.lower()]
            if matches:
                selected.append(matches[0])
        print(f"Selected GGUFs from {spec['gguf_repo']}: {selected}", flush=True)
        for gfile in selected:
            local_g = hf_hub_download(
                repo_id=spec["gguf_repo"],
                filename=gfile,
                local_dir=gguf_dir,
            )
            vol.commit()
            size_mb = os.path.getsize(local_g) / (1024 * 1024)
            ppl_out = run_cmd([
                "/opt/llama.cpp/build/bin/llama-perplexity",
                "-m", local_g,
                "-f", wt_path,
                "--chunks", str(chunks),
                "-c", "512",
                "-t", str(threads),
            ])
            bench_out = run_cmd([
                "/opt/llama.cpp/build/bin/llama-bench",
                "-m", local_g,
                "-p", "128",
                "-n", "64",
                "-t", str(threads),
                "-r", "2",
            ])
            results["llamacpp"].append({
                "file": gfile,
                "size_mb": round(size_mb, 1),
                "ppl_tail": [ln for ln in ppl_out.splitlines() if "Final estimate" in ln or "PPL" in ln][-3:],
                "bench_tail": bench_out.strip().splitlines()[-5:],
            })

    return results


@app.function(
    volumes={CACHE_DIR: vol},
    cpu=16.0,
    memory=64 * 1024,
    timeout=1800,
)
def run_diag_and_llamacpp(model_key: str = "olmoe", chunks: int = 4) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    spec = MODELS[model_key]
    threads = min(16, os.cpu_count() or 8)
    env = os.environ.copy()
    env["PATH"] = f"/root/.cargo/bin:{env.get('PATH', '')}"
    env["RUSTFLAGS"] = "-C target-cpu=native"
    env["TWINDRAGON_USE_OPENBLAS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = str(threads)

    run_cmd(["cargo", "build", "--release", "-p", "twindragon-runtime"], cwd="/workspace/twindragon", env=env)
    fspr_bin = "/workspace/twindragon/target/release/twindragon-runtime"

    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    wt_path = ensure_wikitext2()
    results = {"diag": "", "moe_h3_ppl": "", "llamacpp": []}

    h4_path = f"{CACHE_DIR}/fspr/{model_key}-moe-h4.fspr"
    if os.path.exists(h4_path):
        results["diag"] = run_cmd([
            fspr_bin, "diag", hf_dir, h4_path,
            "--corpus", wt_path,
            "--tokenizer", f"{hf_dir}/tokenizer.json",
        ], env=env)
    return results

    gguf_dir = f"{CACHE_DIR}/gguf/{model_key}"
    os.makedirs(gguf_dir, exist_ok=True)
    repo_files = [f for f in HfApi().list_repo_files(spec["gguf_repo"]) if f.lower().endswith(".gguf")]
    selected = []
    for q in spec["gguf_quants"]:
        matches = [f for f in repo_files if q in f.lower() and "00001-of-" not in f.lower()]
        if matches:
            selected.append(matches[0])
    print(f"Selected GGUFs from {spec['gguf_repo']}: {selected}", flush=True)
    for gfile in selected:
        local_g = hf_hub_download(repo_id=spec["gguf_repo"], filename=gfile, local_dir=gguf_dir)
        vol.commit()
        size_mb = os.path.getsize(local_g) / (1024 * 1024)
        ppl_out = run_cmd([
            "/opt/llama.cpp/build/bin/llama-perplexity",
            "-m", local_g, "-f", wt_path, "--chunks", str(chunks), "-c", "512", "-t", str(threads),
        ])
        bench_out = run_cmd([
            "/opt/llama.cpp/build/bin/llama-bench",
            "-m", local_g, "-p", "128", "-n", "64", "-t", str(threads), "-r", "2",
        ])
        results["llamacpp"].append({
            "file": gfile,
            "size_mb": round(size_mb, 1),
            "ppl_tail": [ln for ln in ppl_out.splitlines() if "Final estimate" in ln or "PPL" in ln][-3:],
            "bench_tail": bench_out.strip().splitlines()[-5:],
        })
    return results


@app.local_entrypoint()
def main(
    model: str = "olmoe",
    profiles: str = "moe-h4,moe-h34,moe-h3",
    chunks: int = 4,
    skip_llamacpp: bool = False,
    diag_only: bool = False,
    force_requant: bool = False,
):
    import json
    if diag_only:
        res = run_diag_and_llamacpp.remote(model_key=model, chunks=chunks)
    else:
        res = run_moe_suite.remote(
            model_key=model,
            profiles=profiles,
            chunks=chunks,
            skip_llamacpp=skip_llamacpp,
            force_requant=force_requant,
        )
    print("\n=== MODAL MoE BENCHMARK SUMMARY ===")
    print(json.dumps(res, indent=2))

#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
NVIDIA H200-141GB Profiling & Full Bitrate-Ladder Benchmark for Qwen3-235B-A22B-Instruct-2507.

Modes:
  --mode profile   : Fast H200 profiling run (moe-h3, moe-h2, moe-f600, moe-f24) at pp128, pp512,
                     pp2048 + tg64 with TWINDRAGON_CUDA_PROFILE=1 per-stage GPU ms breakdown.
  --mode full      : Full 7-rate Twindragon ladder (h3, h23, h2, h12, h1, f600, f24) at pp128, pp512,
                     pp2048, tg64 + optional llama.cpp H200 comparison.

Usage:
  uvx modal run scripts/modal_h200_235b_bench.py --mode profile
  uvx modal run scripts/modal_h200_235b_bench.py --mode full --with-llama
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-h200-235b-bench"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MODEL_KEY = "qwen3-235b-a22b-instruct-2507"
REPO_ROOT = Path(__file__).resolve().parent.parent

twindragon_h200_image = (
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

llamacpp_h200_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:full-cuda",
        add_python="3.12",
    )
    .entrypoint([])
    .pip_install("huggingface_hub>=0.25.0", "hf_transfer")
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
    })
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)

PROMPT_BASE = (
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

PROMPT_128 = PROMPT_BASE
PROMPT_512 = " ".join([f"Part {i}: {PROMPT_BASE}" for i in range(1, 5)])
PROMPT_2048 = " ".join([f"Section {i}: {PROMPT_BASE}" for i in range(1, 16)])

# All 7 cached 235B real-engine .fspr checkpoints on feldspar-moe-cache:/fspr
CHECKPOINTS_ALL = [
    ("moe-h3", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-h3-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-h23", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-h23-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-h2", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-h2-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-f600", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-f600-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-h12", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-h12-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-f24", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-f24-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-h1", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-h1-mixed-bw-e2e-kl-a7.fspr"),
]

CHECKPOINTS_PROFILE = [
    ("moe-h3", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-h3-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-h2", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-h2-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-f600", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-f600-mixed-bw-e2e-kl-a7.fspr"),
    ("moe-f24", f"{CACHE_DIR}/fspr/{MODEL_KEY}-moe-f24-mixed-bw-e2e-kl-a7.fspr"),
]


def _parse_twindragon_run(out: str) -> dict:
    info: dict = {}
    m_pf = re.search(
        r"Prefill:\s+(\d+)\s+tok\s+\(([\d.]+)\s+tok/s;\s+([\d.]+)\s+ms\s+GPU\)",
        out,
    )
    if m_pf:
        info["prompt_toks"] = int(m_pf.group(1))
        info["prefill_tps"] = float(m_pf.group(2))
        info["prefill_gpu_ms"] = float(m_pf.group(3))
        info["prefill_gpu_tps"] = round(int(m_pf.group(1)) / (float(m_pf.group(3)) / 1000.0), 1)
    m_tg = re.search(
        r"Decode:\s+(\d+)\s+tok\s+\(([\d.]+)\s+tok/s\s+wall;\s+([\d.]+)\s+ms\s+GPU\s+kernel\s+/\s+([\d.]+)\s+ms\s+wall\)",
        out,
    )
    if m_tg:
        info["decode_toks"] = int(m_tg.group(1))
        info["decode_wall_tps"] = float(m_tg.group(2))
        info["decode_gpu_ms"] = float(m_tg.group(3))
        info["decode_gpu_tps"] = round(1000.0 / float(m_tg.group(3)), 1) if float(m_tg.group(3)) > 0 else None
    prof_lines = [ln.strip() for ln in out.splitlines() if "PROFILE" in ln or "Stage" in ln or "QKV" in ln]
    if prof_lines:
        info["profile_lines"] = prof_lines[-12:]
    return info


@app.function(
    image=twindragon_h200_image,
    volumes={CACHE_DIR: vol},
    gpu="H200",
    memory=192 * 1024,
    timeout=3600,
)
def bench_twindragon_235b_h200(mode: str = "profile", run_tests: bool = True) -> dict:
    try:
        vol.reload()
    except Exception:
        pass

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    print(f"=== H200 GPU: {smi} ===", flush=True)

    env = os.environ.copy()
    env["TWINDRAGON_CUDA_ARCH"] = "sm_90"
    t_b0 = time.time()
    build = subprocess.run(
        ["cargo", "build", "--release", "-p", "twindragon-runtime"],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    if build.returncode != 0:
        print("BUILD STDOUT:\n", build.stdout[-4000:], flush=True)
        print("BUILD STDERR:\n", build.stderr[-4000:], flush=True)
        raise RuntimeError(f"cargo build failed ({build.returncode})")
    build_s = round(time.time() - t_b0, 1)
    print(f"Built twindragon-runtime (sm_90) in {build_s}s", flush=True)
    if mode == "profile":
        ptx = subprocess.run(
            [
                "nvcc", "-std=c++17", "-O3", "-arch=sm_90", "--ptxas-options=-v",
                "-c", "/workspace/twindragon/cuda/twindragon_cuda_rt.cu", "-o", "/tmp/ptx_check.o",
            ],
            capture_output=True, text=True,
        )
        lines = ptx.stderr.splitlines()
        hot = ("matmat_64x64", "moe_matmat_imma64", "moe_gate_up_silu_imma64", "flash_attn_prefill", "router_gemm")
        keep = []
        for idx_l, ln in enumerate(lines):
            if "Compiling entry function" in ln and any(h in ln for h in hot):
                keep.append(ln)
                for j in range(1, 4):
                    if idx_l + j < len(lines) and ("registers" in lines[idx_l + j] or "spill" in lines[idx_l + j] or "smem" in lines[idx_l + j] or "stack" in lines[idx_l + j]):
                        keep.append("  " + lines[idx_l + j].strip())
        if keep:
            print("PTXAS REGISTER/SMEM SUMMARY:\n" + "\n".join(keep[:90]), flush=True)

    test_ok = True
    if run_tests:
        t_res = subprocess.run(
            [
                "cargo", "test", "--release", "-p", "twindragon-runtime", "--lib",
                "--", "verify_moe_f24_and_f600_cpu_and_gpu_parity",
                "verify_moe_h1_and_h12_cpu_and_gpu_parity",
                "verify_metal_gpu_vs_cpu_moe_parity",
                "verify_gpu_imma64_polytope_and_eval_probe_parity",
                "--", "--test-threads=1",
            ],
            cwd="/workspace/twindragon",
            env=env,
            capture_output=True,
            text=True,
        )
        print("CUDA PARITY TESTS:\n", t_res.stdout[-2500:], flush=True)
        if t_res.returncode != 0:
            print("TEST STDERR:\n", t_res.stderr[-2500:], flush=True)
            test_ok = False
            raise RuntimeError("CUDA parity tests failed!")

    tok_path = f"{CACHE_DIR}/hf/{MODEL_KEY}/tokenizer.json"
    bin_path = "/workspace/twindragon/target/release/twindragon-runtime"
    ckpts = CHECKPOINTS_PROFILE if mode == "profile" else CHECKPOINTS_ALL
    prompts = [("pp128", PROMPT_128, 256), ("pp512", PROMPT_512, 1024), ("pp2048", PROMPT_2048, 2560)]

    rows = []
    for label, fspr_path in ckpts:
        if not os.path.exists(fspr_path):
            print(f"[SKIP] missing {fspr_path}", flush=True)
            continue
        size_gib = round(os.path.getsize(fspr_path) / (1024**3), 2)
        row = {"label": label, "checkpoint": os.path.basename(fspr_path), "size_gib": size_gib}
        print(f"\n=== [{label}] ({size_gib} GiB) ===", flush=True)
        for ptag, prompt, max_seq in prompts:
            run_env = env.copy()
            if mode == "profile":
                run_env["TWINDRAGON_CUDA_PROFILE"] = "1"
                run_env["TWINDRAGON_CUDA_PROFILE_DECODE"] = "1"
            cmd = [
                bin_path, "run", fspr_path,
                "--gpu", "--warmup", "--temp", "0",
                "--max-tokens", "64", "--max-seq", str(max_seq),
                "--tokenizer", tok_path,
                "--prompt", prompt,
            ]
            res = subprocess.run(cmd, env=run_env, capture_output=True, text=True)
            combined = res.stdout + "\n" + res.stderr
            parsed = _parse_twindragon_run(combined)
            row[ptag] = parsed
            if res.returncode != 0:
                row[ptag]["error"] = combined[-1000:]
                print(f"  {ptag} ERROR: {combined[-500:]}", flush=True)
            else:
                print(
                    f"  {ptag}: pp={parsed.get('prefill_tps')} tok/s (gpu={parsed.get('prefill_gpu_tps')}, {parsed.get('prompt_toks')}t) | "
                    f"tg={parsed.get('decode_wall_tps')} tok/s (gpu={parsed.get('decode_gpu_tps')})",
                    flush=True,
                )
                for pl in parsed.get("profile_lines", []):
                    print(f"    {pl}", flush=True)

        # Quick 1-chunk EVAL_PROBE timing test on real ref probes if available
        ref_dir = Path(CACHE_DIR) / "eval_rt_v1" / MODEL_KEY / "bf16_ref_kv_f16_c4"
        ref_bin = ref_dir / "wikitext2_00.bin"
        if ref_bin.exists():
            import struct
            raw_hdr = ref_bin.read_bytes()[:8]
            ref_count, ref_topk = struct.unpack("<II", raw_hdr)
            n_toks = max(512, ref_count + 256)
            score_start = (n_toks - 1) - ref_count
            toks_str = " ".join(str(100 + (k % 5000)) for k in range(n_toks))
            p = subprocess.Popen(
                [bin_path, "eval-worker", fspr_path, "--kv", "f16", "--max-seq", str(n_toks + 64), "--threads", "16", "--gpu"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            )
            ready = p.stdout.readline().strip()
            t_ep = time.time()
            try:
                p.stdin.write(f"EVAL_PROBE {ref_bin} - {score_start} {toks_str}\n")
                p.stdin.flush()
                resp = p.stdout.readline().strip()
                ep_s = round(time.time() - t_ep, 3)
                p.stdin.write("QUIT\n")
                p.stdin.flush()
            except BrokenPipeError:
                resp = "BROKEN_PIPE: " + p.stderr.read()[-500:]
                ep_s = round(time.time() - t_ep, 3)
            p.wait(timeout=30)
            row["eval_probe_1chunk_s"] = ep_s
            row["eval_probe_resp"] = resp[:120]
            print(f"  EVAL_PROBE ({n_toks} tok, {ref_count} scored, topk={ref_topk}): {ep_s}s ({round(n_toks/max(ep_s,1e-6),1)} tok/s) | {resp[:80]}", flush=True)

        rows.append(row)

    return {"gpu": smi, "build_s": build_s, "test_ok": test_ok, "mode": mode, "rows": rows}


@app.function(
    image=llamacpp_h200_image,
    volumes={CACHE_DIR: vol},
    gpu="H200",
    memory=192 * 1024,
    timeout=3600,
)
def bench_llamacpp_235b_h200() -> dict:
    from huggingface_hub import snapshot_download

    try:
        vol.reload()
    except Exception:
        pass

    smi = subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()
    print(f"=== llama.cpp H200 GPU: {smi} ===", flush=True)

    import shutil
    llama_bench_bin = (
        shutil.which("llama-bench")
        or ("/app/llama-bench" if os.path.exists("/app/llama-bench") else None)
    )
    if not llama_bench_bin:
        find_res = subprocess.run(["find", "/", "-name", "llama-bench", "-type", "f"], capture_output=True, text=True)
        cands = [p.strip() for p in find_res.stdout.splitlines() if p.strip()]
        llama_bench_bin = cands[0] if cands else "llama-bench"
    print(f"=== Using llama-bench: {llama_bench_bin} ===", flush=True)
    llama_env = os.environ.copy()
    lb_dir = os.path.dirname(llama_bench_bin)
    if lb_dir:
        llama_env["LD_LIBRARY_PATH"] = f"{lb_dir}:{llama_env.get('LD_LIBRARY_PATH', '')}"

    targets = [
        ("Q3_K_M", "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "Q3_K_M"),
        ("Q2_K", "unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "Q2_K"),
        ("IQ2_XS", "bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ2_XS"),
        ("IQ1_M", "bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ1_M"),
    ]
    rows = []
    for label, repo, subdir in targets:
        local_dir = snapshot_download(
            repo_id=repo,
            allow_patterns=[f"{subdir}/*.gguf"],
            cache_dir=f"{CACHE_DIR}/hf_home/hub",
        )
        ggufs = sorted(Path(local_dir, subdir).glob("*.gguf"))
        if not ggufs:
            print(f"[SKIP] no gguf for {label}", flush=True)
            continue
        first_gguf = str(ggufs[0])
        total_gib = round(sum(p.stat().st_size for p in ggufs) / (1024**3), 2)
        cmd = [
            llama_bench_bin, "-m", first_gguf, "-ngl", "99", "-fa", "1",
            "-p", "128,512,2048", "-n", "64", "-r", "2", "-o", "json",
        ]
        res = subprocess.run(cmd, env=llama_env, capture_output=True, text=True)
        row = {"label": label, "size_gib": total_gib, "ok": res.returncode == 0}
        if res.returncode == 0:
            data = json.loads(res.stdout)
            for item in data:
                if item.get("n_prompt", 0) > 0:
                    row[f"pp{item['n_prompt']}"] = round(item["avg_ts"], 1)
                elif item.get("n_gen", 0) > 0:
                    row[f"tg{item['n_gen']}"] = round(item["avg_ts"], 1)
            print(f"  llama.cpp {label} ({total_gib} GiB): {row}", flush=True)
        else:
            row["error"] = (res.stdout + "\n" + res.stderr)[-800:]
            print(f"  llama.cpp {label} ERROR: {row['error']}", flush=True)
        rows.append(row)
    return {"gpu": smi, "rows": rows}


@app.local_entrypoint()
def main(mode: str = "profile", with_llama: bool = False, out_json: str = ""):
    if with_llama:
        f_call = bench_twindragon_235b_h200.spawn(mode=mode)
        l_call = bench_llamacpp_235b_h200.spawn()
        result = {"feldspar": f_call.get(), "llamacpp": l_call.get()}
    else:
        result = {"feldspar": bench_twindragon_235b_h200.remote(mode=mode)}
    if out_json:
        Path(out_json).write_text(json.dumps(result, indent=2) + "\n")
        print(f"Saved results to {out_json}")
    else:
        print(json.dumps(result, indent=2))

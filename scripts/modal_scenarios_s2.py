#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Scenario S2: Long Shared-Prefix & Best-of-N / Agentic Rollouts (2-Level Cascade Attention)
across P in {4096, 8192, 16384} and b in {8, 16, 32, 64}.

Compares:
  1. Twindragon 2-Level Cascade Attention (1x prefix prefill + b-fold KV dedup + 4-req x gqa_group tiled prefix S1)
     on 1x H200-141GB (Qwen3-30B-A3B moe-h3; Qwen3-235B-A22B moe-f24, moe-f600, moe-h3)
     and 1x H100-80GB (Qwen3-30B-A3B moe-h3; Qwen3-235B-A22B moe-f24, moe-f600).
  2. Twindragon Unshared Batched Attention (same checkpoints, separate KV per slot) showing speedup & OOM wall.
  3. vLLM with Automatic Prefix Caching ON (`enable_prefix_caching=True`) on 1x H200-141GB
     (Qwen3-30B-A3B FP8, W4A16-Marlin, MXFP4; Qwen3-235B-A22B W4A16-AWQ, MXFP4).

Modes:
  --mode profile : Fast H200 CUDA parity test (incl. Cascade P=128 b=4 exact parity) + Cascade stage profiling.
  --mode full    : Parallel H200 Twindragon + H100 Twindragon + H200 vLLM APC sweep -> docs/scenarios_s2_cascade.json.

Usage:
  uvx modal run scripts/modal_scenarios_s2.py --mode profile
  uvx modal run scripts/modal_scenarios_s2.py --mode full --out-json docs/scenarios_s2_cascade.json
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-scenarios-s2"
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

vllm_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install("vllm", "huggingface_hub", "hf_transfer")
    .env({
        "HF_HOME": "/tmp/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_LOGGING_LEVEL": "WARNING",
        "TOKENIZERS_PARALLELISM": "false",
    })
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
    print("CUDA PARITY TESTS:\n" + p.stdout[-3500:], flush=True)
    if p.returncode != 0:
        print("TEST STDERR:\n" + p.stderr[-3500:], flush=True)
        raise RuntimeError(f"CUDA parity tests failed (rc={p.returncode})")
    return True


def _find_tokenizer(model_key: str) -> str:
    if model_key == "qwen3-30b":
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
    *,
    pp_lens: str = "",
    batches: str = "8,16,32,64",
    batch_ctx: str = "",
    shared_prefixes: str = "4096,8192,16384",
    reps: int = 3,
    max_seq: int = 17000,
    kv: str = "f16",
    profile_batch: bool = False,
    no_diverse: bool = False,
) -> dict:
    bin_path = "/workspace/twindragon/target/release/twindragon-runtime"
    cmd = [
        bin_path, "bench-gpu", fspr_path,
        "--tokenizer", tok_path,
        "--pp-lens", pp_lens,
        "--batches", batches,
        "--batch-ctx", batch_ctx,
        "--shared-prefixes", shared_prefixes,
        "--gen", "64",
        "--reps", str(reps),
        "--kv", kv,
        "--max-seq", str(max_seq),
    ]
    if no_diverse:
        cmd.append("--no-diverse")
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


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=1800)
def profile_cascade_h200() -> dict:
    try:
        vol.reload()
    except Exception:
        pass
    smi = _gpu_info()
    print(f"=== [S2 PROFILE H200] {smi} ===", flush=True)
    build_s = _build_twindragon("sm_90")
    _run_cuda_tests("sm_90")

    fspr = Path(f"{CACHE_DIR}/fspr")
    m235 = "qwen3-235b-a22b-instruct-2507"
    tok30 = _find_tokenizer("qwen3-30b")
    tok235 = _find_tokenizer("qwen3-235b")

    rows = []
    # 1. Qwen3-30B-A3B moe-h3: Cascade P=4096,8192,16384 (b=8,16,32,64)
    rows.append(_run_bench_gpu(
        "Qwen3-30B-A3B", "moe-h3-cascade", str(fspr / "qwen3-30b-a3b-moe-h3-full-ldlq.fspr"), tok30,
        batches="8,16,32,64", batch_ctx="", shared_prefixes="4096,8192,16384", reps=2, profile_batch=True, no_diverse=True,
    ))
    # 2. Qwen3-235B-A22B moe-f600: Cascade P=4096,8192,16384 (b=8,16,32,64)
    rows.append(_run_bench_gpu(
        "Qwen3-235B-A22B", "moe-f600-cascade", str(fspr / f"{m235}-moe-f600-mixed-bw-e2e-kl-a7.fspr"), tok235,
        batches="8,16,32,64", batch_ctx="", shared_prefixes="4096,8192,16384", reps=2, profile_batch=True, no_diverse=True,
    ))
    return {"mode": "profile", "gpu": "H200", "smi": smi, "build_s": build_s, "rows": rows}


def _run_twindragon_s2_tier(gpu_label: str, arch: str, reps: int = 3) -> dict:
    try:
        vol.reload()
    except Exception:
        pass
    smi = _gpu_info()
    print(f"=== [S2 TWINDRAGON {gpu_label}] {smi} ===", flush=True)
    build_s = _build_twindragon(arch)
    fspr = Path(f"{CACHE_DIR}/fspr")
    m235 = "qwen3-235b-a22b-instruct-2507"
    tok30 = _find_tokenizer("qwen3-30b")
    tok235 = _find_tokenizer("qwen3-235b")

    rows = []
    # Qwen3-30B-A3B moe-h3: Cascade (4k, 8k, 16k x b=8,16,32,64) + Unshared (4k, 8k x b=8,16,32)
    r30 = _run_bench_gpu(
        "Qwen3-30B-A3B", "moe-h3", str(fspr / "qwen3-30b-a3b-moe-h3-full-ldlq.fspr"), tok30,
        batches="8,16,32,64", batch_ctx="", shared_prefixes="4096,8192,16384", reps=reps,
    )
    r30_u = _run_bench_gpu(
        "Qwen3-30B-A3B", "moe-h3-unshared", str(fspr / "qwen3-30b-a3b-moe-h3-full-ldlq.fspr"), tok30,
        batches="8,16,32", batch_ctx="4096,8192", shared_prefixes="", reps=2, no_diverse=True,
    )
    r30["unshared"] = r30_u.get("batched", {})
    r30["gpu"] = gpu_label
    rows.append(r30)

    if gpu_label == "H200":
        specs_235 = [
            ("moe-f24", f"{m235}-moe-f24-mixed-bw-e2e-kl-a7.fspr", "8,16,32", "4096,8192"),
            ("moe-f600", f"{m235}-moe-f600-mixed-bw-e2e-kl-a7.fspr", "8,16,32", "4096,8192"),
            ("moe-h3", f"{m235}-moe-h3-mixed-bw-e2e-kl-a7.fspr", "8,16,32", "4096"),
        ]
    else:
        # H100-80GB: 235B moe-f24 (49 GiB) and moe-f600 (62 GiB) fit with Cascade Attention up to P=16384, b=64!
        specs_235 = [
            ("moe-f24", f"{m235}-moe-f24-mixed-bw-e2e-kl-a7.fspr", "8,16", "4096"),
            ("moe-f600", f"{m235}-moe-f600-mixed-bw-e2e-kl-a7.fspr", "8", "4096"),
        ]

    for lbl, fname, u_batches, u_ctx in specs_235:
        fpath = str(fspr / fname)
        rc = _run_bench_gpu(
            "Qwen3-235B-A22B", lbl, fpath, tok235,
            batches="8,16,32,64", batch_ctx="", shared_prefixes="4096,8192,16384", reps=reps,
        )
        ru = _run_bench_gpu(
            "Qwen3-235B-A22B", f"{lbl}-unshared", fpath, tok235,
            batches=u_batches, batch_ctx=u_ctx, shared_prefixes="", reps=2, no_diverse=True,
        )
        rc["unshared"] = ru.get("batched", {})
        if not ru.get("ok"):
            rc["unshared_error"] = ru.get("error", "")[:300]
        rc["gpu"] = gpu_label
        rows.append(rc)

    return {"engine": "feldspar", "gpu": gpu_label, "arch": arch, "smi": smi, "build_s": build_s, "rows": rows}


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=64 * 1024, timeout=3600)
def run_twindragon_h200(reps: int = 3) -> dict:
    return _run_twindragon_s2_tier("H200", "sm_90", reps=reps)


@app.function(image=twindragon_cuda_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=3600)
def run_twindragon_h100(reps: int = 3) -> dict:
    return _run_twindragon_s2_tier("H100", "sm_90", reps=reps)


# Isolated vLLM Automatic Prefix Caching (APC) runner
VLLM_APC_CHILD = r'''
import json, os, statistics, subprocess, sys, time
import torch
import vllm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

spec = json.loads(sys.argv[1])
base_text = sys.argv[2]

def gpu_mem_used_gib():
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        return round(float(out) / 1024.0, 2)
    except Exception:
        return 0.0

model_path = spec["repo_id"]
for cand in spec.get("local_candidates", []):
    if os.path.isdir(cand) and os.path.exists(os.path.join(cand, "config.json")):
        if any(f.endswith(".safetensors") for f in os.listdir(cand)):
            model_path = cand
            break

kwargs = dict(
    model=model_path,
    tensor_parallel_size=1,
    max_model_len=spec.get("max_model_len", 17408),
    gpu_memory_utilization=spec.get("gpu_mem_util", 0.92),
    max_num_seqs=spec.get("max_num_seqs", 64),
    trust_remote_code=True,
    enable_prefix_caching=True,
)
if spec.get("dtype"):
    kwargs["dtype"] = spec["dtype"]
if spec.get("quantization"):
    kwargs["quantization"] = spec["quantization"]

t_load0 = time.time()
llm = LLM(**kwargs)
load_s = round(time.time() - t_load0, 1)
vram_gib = gpu_mem_used_gib()
tok = llm.get_tokenizer()

base_ids = tok.encode(base_text, add_special_tokens=False)
if not base_ids:
    base_ids = [100, 101, 102, 103]

def make_prefix(plen):
    ids = []
    while len(ids) < plen:
        ids.extend(base_ids)
    return ids[:plen]

def run_gen(prompts, max_tokens):
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, outs

# Warmup
run_gen([TokensPrompt(prompt_token_ids=make_prefix(128))], 8)

cascade = {}
for plen in spec.get("prefixes", [4096, 8192, 16384]):
    p_ids = make_prefix(plen)
    # Prime prefix cache with 1x prefill
    dt_pf, _ = run_gen([TokensPrompt(prompt_token_ids=p_ids)], 1)
    p_entry = {
        "prefix_prefill_tps": round(plen / max(dt_pf, 1e-6), 1),
        "prefix_prefill_ms": round(dt_pf * 1e3, 2),
    }
    for bsz in spec.get("batches", [8, 16, 32, 64]):
        try:
            # Share exact P-token prefix; append 1 distinct token per rollout so trajectories diverge (matches Twindragon diverse)
            ps = [
                TokensPrompt(prompt_token_ids=p_ids + [base_ids[(s * 17 + 3) % len(base_ids)]])
                for s in range(bsz)
            ]
            # Warmup APC hit + CUDA graphs
            run_gen(ps, 4)
            t1 = statistics.median([run_gen(ps, 1)[0] for _ in range(3)])
            t65 = statistics.median([run_gen(ps, 65)[0] for _ in range(3)])
            dt_dec = max(t65 - t1, 1e-6)
            p_entry[f"b{bsz}"] = {
                "decode_agg_tps": round((bsz * 64.0) / dt_dec, 1),
                "decode_per_req_tps": round(64.0 / dt_dec, 1),
                "step_wall_ms": round((dt_dec / 64.0) * 1e3, 2),
                "t1_ms": round(t1 * 1e3, 2),
            }
        except Exception as e:
            p_entry[f"b{bsz}"] = {"error": str(e)[:250]}
    cascade[f"P{plen}"] = p_entry

res = {
    "engine": "vllm-apc",
    "model": spec["model"],
    "precision": spec["precision"],
    "label": spec["label"],
    "repo_id": spec["repo_id"],
    "size_gib": spec.get("size_gib"),
    "vllm_version": getattr(vllm, "__version__", "unknown"),
    "ok": True,
    "load_s": load_s,
    "vram_used_gib": vram_gib,
    "cascade": cascade,
}
print("RESULT_JSON:" + json.dumps(res), flush=True)
'''

PROMPT_BASE = (
    "The quaternion number system extends the complex numbers to four dimensions, "
    "introduced by William Rowan Hamilton in 1843. Every unit quaternion represents a "
    "three-dimensional rotation, and the Hurwitz integers form a maximal order whose "
    "24 units give the vertices of the 24-cell in four-dimensional Euclidean space. "
    "In modern neural network quantization, structured four-dimensional lattices reduce "
    "quantization distortion significantly compared to independent scalar rounding while "
    "enabling fast integer dot products on both CPUs and GPUs. Explain the geometric "
    "relationship between the D4 root lattice, the Hurwitz integer ring, and efficient "
    "low-bit matrix multiplication in transformer inference: "
)


@app.function(image=vllm_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=3600)
def run_vllm_apc_h200() -> dict:
    smi = _gpu_info()
    print(f"=== [S2 vLLM-APC H200] {smi} ===", flush=True)
    specs = [
        {
            "model": "Qwen3-30B-A3B",
            "precision": "FP8",
            "label": "Qwen3-30B-A3B FP8 (APC)",
            "repo_id": "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
            "size_gib": 29.03,
            "max_model_len": 17408,
            "gpu_mem_util": 0.90,
            "max_num_seqs": 64,
        },
        {
            "model": "Qwen3-30B-A3B",
            "precision": "W4A16-Marlin",
            "label": "Qwen3-30B-A3B W4A16 (APC)",
            "repo_id": "RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16",
            "size_gib": 15.53,
            "max_model_len": 17408,
            "gpu_mem_util": 0.90,
            "max_num_seqs": 64,
        },
        {
            "model": "Qwen3-30B-A3B",
            "precision": "MXFP4",
            "label": "Qwen3-30B-A3B MXFP4 (APC)",
            "repo_id": "IteraCompute/Qwen3-30B-A3B-MXFP4",
            "size_gib": 16.0,
            "max_model_len": 17408,
            "gpu_mem_util": 0.90,
            "max_num_seqs": 64,
        },
        {
            "model": "Qwen3-235B-A22B",
            "precision": "W4A16-AWQ",
            "label": "Qwen3-235B-A22B AWQ-W4A16 (APC)",
            "repo_id": "QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ",
            "size_gib": 115.6,
            "max_model_len": 17408,
            "gpu_mem_util": 0.94,
            "max_num_seqs": 64,
        },
        {
            "model": "Qwen3-235B-A22B",
            "precision": "MXFP4",
            "label": "Qwen3-235B-A22B MXFP4 (APC)",
            "repo_id": "amd/Qwen3-235B-A22B-Instruct-2507-MXFP4",
            "size_gib": 118.0,
            "max_model_len": 17408,
            "gpu_mem_util": 0.94,
            "max_num_seqs": 64,
        },
    ]

    rows = []
    for sp in specs:
        print(f"[vLLM-APC H200] Starting {sp['label']}...", flush=True)
        t0 = time.time()
        try:
            p = subprocess.run(
                [sys.executable, "-c", VLLM_APC_CHILD, json.dumps(sp), PROMPT_BASE],
                capture_output=True, text=True, timeout=1800,
            )
            stdout_txt, stderr_txt = p.stdout, p.stderr
        except subprocess.TimeoutExpired as e:
            stdout_txt = (e.stdout or b"").decode("utf-8", "ignore") if isinstance(e.stdout, bytes) else (e.stdout or "")
            stderr_txt = f"Timed out after 1800s\n" + ((e.stderr or b"").decode("utf-8", "ignore") if isinstance(e.stderr, bytes) else (e.stderr or ""))
        res = None
        for line in reversed(stdout_txt.splitlines()):
            if line.startswith("RESULT_JSON:"):
                res = json.loads(line[len("RESULT_JSON:"):])
                break
        if res is None:
            err = (stderr_txt or stdout_txt)[-1800:]
            res = {
                "engine": "vllm-apc",
                "model": sp["model"],
                "precision": sp["precision"],
                "label": sp["label"],
                "repo_id": sp["repo_id"],
                "size_gib": sp.get("size_gib"),
                "ok": False,
                "elapsed_s": round(time.time() - t0, 1),
                "error": err,
            }
            print(f"[vLLM-APC H200] FAILED {sp['label']}: {err.splitlines()[-1] if err else 'unknown'}", flush=True)
        else:
            res["gpu"] = "H200"
            res["smi"] = smi
            for pk, pv in res.get("cascade", {}).items():
                b_str = " ".join(
                    f"{bk}={bv.get('decode_agg_tps', 'ERR')}"
                    for bk, bv in pv.items() if bk.startswith("b")
                )
                print(f"[vLLM-APC H200] {sp['label']:32s} {pk}: {b_str}", flush=True)
        rows.append(res)
        for sub in ["/tmp/hf_home/hub", "/tmp/hf_home/xet"]:
            shutil.rmtree(sub, ignore_errors=True)

    return {"engine": "vllm-apc", "gpu": "H200", "smi": smi, "rows": rows}


@app.local_entrypoint()
def main(
    mode: str = "profile",
    out_json: str = "docs/scenarios_s2_cascade.json",
    reps: int = 3,
):
    if mode == "profile":
        res = profile_cascade_h200.remote()
        print("\n=== S2 PROFILE SUMMARY ===", flush=True)
        for r in res["rows"]:
            print(f"\n[{r['model']} {r['label']}] ok={r.get('ok')} load={r.get('load_s')}s", flush=True)
            for pk, pv in r.get("cascade", {}).items():
                b_str = " | ".join(
                    f"{bk}:{pv[bk]['same']['decode_agg_tps']:.1f} ({pv[bk]['same']['step_gpu_ms']:.2f}ms)"
                    for bk in ("b8", "b16", "b32", "b64") if bk in pv
                )
                print(f"  {pk} (pf={pv.get('prefix_prefill_tps')}): {b_str}", flush=True)
            for bk, bv in r.get("batched", {}).items():
                if "same" in bv:
                    print(f"  unshared {bk}: {bv['same']['decode_agg_tps']:.1f} ({bv['same']['step_gpu_ms']:.2f}ms)", flush=True)
            for ln in r.get("profile_lines", [])[:16]:
                print("    " + ln, flush=True)
        return

    print("=== Launching Scenario S2 (H200 Twindragon + H100 Twindragon + H200 vLLM-APC) in parallel ===", flush=True)
    h_f200 = run_twindragon_h200.spawn(reps=reps)
    h_f100 = run_twindragon_h100.spawn(reps=reps)
    h_v200 = run_vllm_apc_h200.spawn()

    res_f200 = h_f200.get()
    res_f100 = h_f100.get()
    res_v200 = h_v200.get()

    payload = {
        "benchmark": "scenarios_s2_cascade_attention",
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reps": reps,
        "twindragon_h200": res_f200,
        "feldspar_h100": res_f100,
        "vllm_apc_h200": res_v200,
    }
    out_path = REPO_ROOT / out_json
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"\nSaved Scenario S2 results to {out_path}", flush=True)

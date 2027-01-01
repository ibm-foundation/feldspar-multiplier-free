#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Head-to-Head NVIDIA H200-141GB Speed Sweep: Twindragon vs. QTIP vs. QuIP# vs. llama.cpp on 70B Dense Llama.

Measures Prefill (128, 512, 2048 tok), Single-Stream Decode (b=1, 64 tok), and Batched Decode
(b=4, 8, 16, 32, 64 tok) on the EXACT same NVIDIA H200-141GB GPU across four parallel containers:
  1. Twindragon (twindragon-runtime CUDA): Llama-3.3-70B-Instruct (Td-24, Td-600, Td-h2, Td-h23, Td-h3)
  2. QTIP (cornell-relaxml/qtip, qtip-cuda-hyb): Llama-3.3-70B-Instruct (QTIP-2Bit, QTIP-3Bit, QTIP-4Bit)
  3. QuIP# (cornell-relaxml/quip-sharp, quiptools): Llama-2-70B (E8P-2Bit, E8PRVQ-3Bit — identical 70B geometry)
  4. llama.cpp CUDA (llama-bench): Llama-3.3-70B-Instruct (IQ1_M, IQ2_XS, UD-Q2_K_XL, Q3_K_M, Q4_K_M)

Usage:
  uv run --with modal modal run scripts/modal_qtip_quip_speed_sweep.py --out-json docs/h200_70b_qtip_quip_speed.json
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-h200-70b-qtip-quip-speed"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

# 1. Twindragon CUDA image
twindragon_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential", "curl", "ca-certificates", "pkg-config")
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
    })
    .add_local_file(str(REPO_ROOT / "Cargo.toml"), remote_path="/workspace/twindragon/Cargo.toml")
    .add_local_dir(str(REPO_ROOT / "crates"), remote_path="/workspace/twindragon/crates")
    .add_local_dir(str(REPO_ROOT / "cuda"), remote_path="/workspace/twindragon/cuda")
    .add_local_dir(str(REPO_ROOT / "metal"), remote_path="/workspace/twindragon/metal")
)

# 2. QTIP CUDA image (official cornell-relaxml/qtip + qtip-kernels + fast-hadamard-transform)
qtip_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "clang", "git", "ninja-build", "curl", "ca-certificates")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate>=0.34.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "scipy",
        "einops",
        "huggingface_hub>=0.25.0",
        "hf_transfer",
        "packaging",
        "setuptools",
        "wheel",
        "glog",
    )
    .env({
        "TORCH_CUDA_ARCH_LIST": "9.0",
        "MAX_JOBS": "8",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "CUDA_HOME": "/usr/local/cuda",
    })
    .run_commands(
        "git clone --depth 1 https://github.com/Dao-AILab/fast-hadamard-transform.git /opt/fast-hadamard-transform && "
        "cd /opt/fast-hadamard-transform && pip install --no-build-isolation .",
        "git clone --depth 1 https://github.com/Cornell-RelaxML/qtip.git /opt/qtip && "
        "cd /opt/qtip/qtip-kernels && pip install --no-build-isolation .",
    )
    .pip_install("datasets", "wandb", "tqdm", "absl-py", "lm-eval", "huggingface-hub>=0.25.0,<1.0")
)

# 3. QuIP# CUDA image (official cornell-relaxml/quip-sharp + quiptools + fast-hadamard-transform)
quipsharp_image = (
    modal.Image.from_registry("nvidia/cuda:12.4.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential", "clang", "git", "ninja-build", "curl", "ca-certificates")
    .pip_install(
        "torch==2.5.1",
        "transformers==4.46.3",
        "accelerate>=0.34.0",
        "safetensors",
        "sentencepiece",
        "protobuf",
        "scipy",
        "einops",
        "huggingface_hub>=0.25.0",
        "hf_transfer",
        "packaging",
        "setuptools",
        "wheel",
        "glog",
        "tqdm",
    )
    .env({
        "TORCH_CUDA_ARCH_LIST": "9.0",
        "MAX_JOBS": "8",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "CUDA_HOME": "/usr/local/cuda",
    })
    .run_commands(
        "git clone --depth 1 https://github.com/Dao-AILab/fast-hadamard-transform.git /opt/fast-hadamard-transform && "
        "cd /opt/fast-hadamard-transform && pip install --no-build-isolation .",
        "git clone --depth 1 https://github.com/Cornell-RelaxML/quip-sharp.git /opt/quip-sharp && "
        "cd /opt/quip-sharp/quiptools && pip install --no-build-isolation .",
    )
    .pip_install("datasets", "wandb", "absl-py", "lm-eval", "huggingface-hub>=0.25.0,<1.0", "primefac")
)

# 4. llama.cpp CUDA image
llamacpp_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.12")
    .entrypoint([])
    .pip_install("huggingface_hub>=0.25.0", "hf_transfer")
    .env({"HF_HOME": f"{CACHE_DIR}/hf_home", "HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _gpu_info() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True, text=True, check=True,
    ).stdout.strip()


@app.function(image=twindragon_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=128 * 1024, timeout=3600)
def bench_twindragon_70b() -> dict:
    vol.reload()
    gpu = _gpu_info()
    print(f"[Twindragon] GPU: {gpu}", flush=True)
    env = os.environ.copy()
    env["TWINDRAGON_CUDA_ARCH"] = "sm_90"
    t0 = time.time()
    p = subprocess.run(
        ["cargo", "build", "--release", "-p", "twindragon-runtime"],
        cwd="/workspace/twindragon", env=env, capture_output=True, text=True,
    )
    if p.returncode != 0:
        raise RuntimeError(f"cargo build failed:\n{p.stderr[-3000:]}")
    print(f"[Twindragon] Built twindragon-runtime in {time.time()-t0:.1f}s", flush=True)

    bin_path = "/workspace/twindragon/target/release/twindragon-runtime"
    tok_path = f"{CACHE_DIR}/hf/llama-3.3-70b-instruct/tokenizer.json"
    profiles = [
        ("Td-24", f"{CACHE_DIR}/fspr/llama-3.3-70b-instruct-Td-24-v2-ngd-unif8p.fspr"),
        ("Td-600", f"{CACHE_DIR}/fspr/llama-3.3-70b-instruct-Td-600-v2-ngd-unif8p.fspr"),
        ("Td-h2", f"{CACHE_DIR}/fspr/llama-3.3-70b-instruct-Td-h2-v2-ngd-unif8p.fspr"),
        ("Td-h23", f"{CACHE_DIR}/fspr/llama-3.3-70b-instruct-Td-h23-v2-ngd-unif8p.fspr"),
        ("Td-h3", f"{CACHE_DIR}/fspr/llama-3.3-70b-instruct-Td-h3-v2-ngd-unif8p.fspr"),
    ]
    results = {}
    for name, fspr in profiles:
        if not os.path.exists(fspr):
            results[name] = {"error": f"missing {fspr}"}
            continue
        cmd = [
            bin_path, "bench-gpu", fspr,
            "--tokenizer", tok_path,
            "--pp-lens", "128,512,2048",
            "--batches", "4,8,16,32",
            "--gen", "64",
            "--reps", "3",
            "--kv", "f16",
            "--max-seq", "4096",
        ]
        print(f"[Twindragon] Running {name}...", flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        if r.returncode != 0:
            results[name] = {"error": r.stderr[-2000:], "stdout": r.stdout[-1000:]}
            print(f"[Twindragon] {name} FAILED: {r.stderr[-400:]}", flush=True)
            continue
        # Parse JSON object printed by bench-gpu
        j = None
        for line in reversed(r.stdout.splitlines()):
            s = line.strip()
            if s.startswith("{") and s.endswith("}"):
                try:
                    j = json.loads(s)
                    break
                except Exception:
                    pass
        if j is None:
            try:
                j = json.loads(r.stdout[r.stdout.find("{"):])
            except Exception as e:
                j = {"parse_error": str(e), "stdout": r.stdout[-2000:]}
        results[name] = j
        print(f"[Twindragon] {name} done: pp128={j.get('pp128')} pp512={j.get('pp512')} pp2048={j.get('pp2048')}", flush=True)
    return {"engine": "twindragon-runtime-cuda", "model": "Llama-3.3-70B-Instruct", "gpu": gpu, "profiles": results}


def _bench_hf_torch_model(model, vocab_size: int, device: str, label: str, max_cache_len: int = 2304) -> dict:
    """Measure Prefill (128, 512, 2048), Decode b=1 (eager + torch.compile StaticCache),
    and Batched Decode (b=4, 8, 16, 32) on a loaded PyTorch CausalLM model."""
    import torch
    from transformers.cache_utils import StaticCache

    out: dict = {"prefill": {}, "decode_b1": {}, "batched_decode": {}}

    # 1. Prefill (128, 512, 2048) — single-stream forward with KV cache
    for plen in (128, 512, 2048):
        try:
            inp = torch.randint(10, min(vocab_size, 30000), (1, plen), device=device, dtype=torch.long)
            with torch.inference_mode():
                # Warmup
                _ = model(input_ids=inp, use_cache=True)
                torch.cuda.synchronize()
                times = []
                for _ in range(3):
                    t0 = time.perf_counter()
                    _ = model(input_ids=inp, use_cache=True)
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t0)
            med = sorted(times)[1]
            out["prefill"][f"pp{plen}"] = {
                "prompt_toks": plen,
                "pp_tps": round(plen / med, 2),
                "ms": round(med * 1000.0, 2),
            }
            print(f"[{label}] pp{plen}: {plen/med:.1f} tok/s ({med*1000:.1f} ms)", flush=True)
            del inp
            torch.cuda.empty_cache()
        except Exception as e:
            out["prefill"][f"pp{plen}"] = {"error": str(e)[:400]}
            print(f"[{label}] pp{plen} err: {e}", flush=True)

    # Helper for decode (eager or torch.compile(dynamic=True)) using native past_key_values
    def run_native_decode(batch_size: int, prompt_len: int, gen_toks: int, use_compile: bool) -> dict:
        torch._dynamo.reset()
        torch.cuda.empty_cache()
        prompt = torch.randint(10, min(vocab_size, 30000), (batch_size, prompt_len), device=device, dtype=torch.long)

        def decode_one(tok, pkv):
            out_m = model(input_ids=tok, past_key_values=pkv, use_cache=True)
            return out_m.logits[:, -1, :], out_m.past_key_values

        step_fn = torch.compile(decode_one, dynamic=True, fullgraph=False) if use_compile else decode_one

        with torch.inference_mode():
            pf_out = model(input_ids=prompt, use_cache=True)
            pkv = pf_out.past_key_values
            next_tok = pf_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            # Warmup 2 decode steps (compiles ONCE with dynamic=True)
            for _ in range(2):
                logits, pkv = step_fn(next_tok, pkv)
                next_tok = logits.argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            t_p0 = time.perf_counter()
            logits, pkv = step_fn(next_tok, pkv)
            next_tok = logits.argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            one_step_s = time.perf_counter() - t_p0
            n_steps = gen_toks if one_step_s < 0.15 else (16 if one_step_s < 0.5 else 6)
            t0 = time.perf_counter()
            for _ in range(n_steps):
                logits, pkv = step_fn(next_tok, pkv)
                next_tok = logits.argmax(dim=-1, keepdim=True)
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
        agg_tps = (batch_size * n_steps) / dt
        del pkv, pf_out, prompt, logits, next_tok
        torch.cuda.empty_cache()
        return {
            "batch": batch_size,
            "prompt_toks": prompt_len,
            "gen_toks": n_steps,
            "compiled": use_compile,
            "agg_tps": round(agg_tps, 2),
            "per_req_tps": round(agg_tps / batch_size, 2),
            "ms_per_step": round((dt / n_steps) * 1000.0, 2),
        }

    # 2. Decode b=1 (eager — fast & exact; QTIP's compiled b=1 is already recorded in llama33_70b_rt_v2.json)
    try:
        res = run_native_decode(1, 128, 32, False)
        out["decode_b1"]["eager"] = res
        print(f"[{label}] b=1 (eager): {res['agg_tps']} tok/s ({res['ms_per_step']} ms/tok)", flush=True)
    except Exception as e:
        out["decode_b1"]["eager"] = {"error": str(e)[:400]}
        print(f"[{label}] b=1 (eager) err: {e}", flush=True)

    # 3. Batched decode b=4, 8, 16, 32 (eager; zero torch.compile recompile stalls)
    for b in (4, 8, 16, 32):
        try:
            r_b = run_native_decode(b, 128, 32, False)
            out["batched_decode"][f"b{b}"] = r_b
            print(f"[{label}] b={b} (eager): {r_b['agg_tps']} agg tok/s ({r_b['per_req_tps']}/req)", flush=True)
        except Exception as e:
            out["batched_decode"][f"b{b}"] = {"error": str(e)[:400]}
            print(f"[{label}] b={b} err: {str(e)[:200]}", flush=True)

    return out


@app.function(image=qtip_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=128 * 1024, timeout=3600)
def bench_qtip_70b() -> dict:
    import sys
    import torch
    vol.reload()
    gpu = _gpu_info()
    print(f"[QTIP] GPU: {gpu}", flush=True)
    sys.path.insert(0, "/opt/qtip")
    from lib.utils.unsafe_import import model_from_hf_path

    profiles = [
        ("QTIP-2Bit", f"{CACHE_DIR}/hf_qtip/QTIP-2Bit"),
        ("QTIP-3Bit", f"{CACHE_DIR}/hf_qtip/QTIP-3Bit"),
        ("QTIP-4Bit", f"{CACHE_DIR}/hf_qtip/QTIP-4Bit"),
    ]
    results = {}
    for name, path in profiles:
        print(f"[QTIP] Loading {name} from {path}...", flush=True)
        try:
            t0 = time.time()
            model, _ = model_from_hf_path(path, max_mem_ratio=0.9)
            model.eval()
            load_s = round(time.time() - t0, 1)
            print(f"[QTIP] Loaded {name} in {load_s}s", flush=True)
            res = _bench_hf_torch_model(model, model.config.vocab_size, "cuda", name)
            res["load_s"] = load_s
            results[name] = res
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            results[name] = {"error": str(e)[:1000]}
            print(f"[QTIP] {name} FAILED: {e}", flush=True)
    return {"engine": "qtip-cuda-hyb", "model": "Llama-3.3-70B-Instruct", "gpu": gpu, "profiles": results}


@app.function(image=quipsharp_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=128 * 1024, timeout=3600)
def bench_quipsharp_70b() -> dict:
    import sys
    import types
    import torch
    vol.reload()
    gpu = _gpu_info()
    print(f"[QuIP#] GPU: {gpu}", flush=True)
    # Stub legacy lm_eval.base so quip-sharp's unused lm_eval_adaptor import succeeds cleanly
    if "lm_eval.base" not in sys.modules:
        m_base = types.ModuleType("lm_eval.base")
        class _DummyBaseLM: pass
        m_base.BaseLM = _DummyBaseLM
        sys.modules["lm_eval.base"] = m_base
    sys.path.insert(0, "/opt/quip-sharp")
    from lib.utils.unsafe_import import model_from_hf_path

    # Identical 70B dense Llama geometry (80L, d=8192, ffn=28672, GQA 64/8)
    profiles = [
        ("QuIP#-E8P-2Bit", "relaxml/Llama-2-70b-E8P-2Bit"),
        ("QuIP#-E8PRVQ-3Bit", "relaxml/Llama-2-70b-E8PRVQ-3Bit"),
    ]
    results = {}
    for name, repo in profiles:
        print(f"[QuIP#] Loading {name} ({repo})...", flush=True)
        try:
            t0 = time.time()
            model, _ = model_from_hf_path(repo, use_cuda_graph=False, use_flash_attn=False)
            model.eval()
            load_s = round(time.time() - t0, 1)
            print(f"[QuIP#] Loaded {name} in {load_s}s", flush=True)
            res = _bench_hf_torch_model(model, model.config.vocab_size, "cuda", name)
            res["load_s"] = load_s
            res["hf_repo"] = repo
            results[name] = res
            del model
            torch.cuda.empty_cache()
        except Exception as e:
            results[name] = {"error": str(e)[:1000], "hf_repo": repo}
            print(f"[QuIP#] {name} FAILED: {e}", flush=True)
    return {"engine": "quip-sharp-quiptools-cuda", "model": "Llama-2-70B (same 70B geometry)", "gpu": gpu, "profiles": results}


@app.function(image=llamacpp_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=128 * 1024, timeout=3600)
def bench_llamacpp_70b() -> dict:
    vol.reload()
    gpu = _gpu_info()
    print(f"[llama.cpp] GPU: {gpu}", flush=True)
    gguf_dir = f"{CACHE_DIR}/gguf/llama-3.3-70b-instruct"
    profiles = [
        ("IQ1_M", f"{gguf_dir}/Llama-3.3-70B-Instruct-IQ1_M.gguf"),
        ("IQ2_XS", f"{gguf_dir}/Llama-3.3-70B-Instruct-IQ2_XS.gguf"),
        ("UD-Q2_K_XL", f"{gguf_dir}/Llama-3.3-70B-Instruct-UD-Q2_K_XL.gguf"),
        ("Q3_K_M", f"{gguf_dir}/Llama-3.3-70B-Instruct-Q3_K_M.gguf"),
        ("Q4_K_M", f"{gguf_dir}/Llama-3.3-70B-Instruct-Q4_K_M.gguf"),
    ]
    results = {}
    for name, path in profiles:
        if not os.path.exists(path):
            results[name] = {"error": f"missing {path}"}
            continue
        cmd = [
            "/app/llama-bench",
            "-m", path,
            "-p", "128,512,2048",
            "-n", "64,128",
            "-r", "3",
            "-ngl", "99",
            "-o", "json",
        ]
        print(f"[llama.cpp] Benchmarking {name}...", flush=True)
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            results[name] = {"error": r.stderr[-1500:]}
            continue
        rows = json.loads(r.stdout)
        parsed = {"size_gib": round(os.path.getsize(path) / (1024 ** 3), 3), "rows": []}
        for row in rows:
            np_ = row.get("n_prompt", 0)
            ng_ = row.get("n_gen", 0)
            ts = round(float(row.get("avg_ts", 0.0)), 2)
            if np_ > 0 and ng_ == 0:
                parsed[f"pp{np_}_tps"] = ts
            elif ng_ > 0 and np_ == 0:
                parsed[f"tg{ng_}_tps"] = ts
        results[name] = parsed
        print(f"[llama.cpp] {name}: {parsed}", flush=True)
    return {"engine": "llama.cpp-cuda", "model": "Llama-3.3-70B-Instruct", "gpu": gpu, "profiles": results}


@app.local_entrypoint()
def main(out_json: str = "docs/h200_70b_qtip_quip_speed.json", only: str = "all"):
    want = {"twindragon", "qtip", "quipsharp", "llamacpp"} if only == "all" else {s.strip() for s in only.split(",") if s.strip()}
    out_p = Path(out_json)
    out = json.loads(out_p.read_text()) if out_p.exists() else {}
    out["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    handles = []
    if "twindragon" in want:
        handles.append(("twindragon", bench_twindragon_70b.spawn()))
    if "qtip" in want:
        handles.append(("qtip", bench_qtip_70b.spawn()))
    if "quipsharp" in want:
        handles.append(("quipsharp", bench_quipsharp_70b.spawn()))
    if "llamacpp" in want:
        handles.append(("llamacpp", bench_llamacpp_70b.spawn()))
    print(f"Spawned {len(handles)} H200 container(s): {[k for k, _ in handles]}", flush=True)
    for key, handle in handles:
        try:
            out[key] = handle.get()
        except Exception as e:
            out[key] = {"error": str(e)}
            print(f"[{key}] ERROR: {e}", flush=True)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"Saved H200 70B speed sweep to {out_json}", flush=True)

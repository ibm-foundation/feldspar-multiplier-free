#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
NVIDIA H100-80GB Head-to-Head Benchmark: Twindragon CUDA vs. OCP MXFP4 (llama.cpp MXFP4_MOE & vLLM MXFP4 / FP8).

Fans out 3 H100 containers in parallel:
  1. `h100_twindragon`: Native Twindragon CUDA (main) on OLMoE-1B-7B & Qwen3-30B-A3B
     across moe-h4, moe-h34, moe-h3-full-ldlq, moe-h23-full-ldlq at both pp128+tg64 and pp2048+tg64.
  2. `h100_llamacpp_mxfp4`: Official `ghcr.io/ggml-org/llama.cpp:full-cuda`:
     - Quantizes cached BF16 HF weights (/cache/hf/olmoe & /cache/hf/qwen3-30b-a3b) to upstream
       `MXFP4_MOE` GGUFs (cached on /cache/gguf/ for instant reuse).
     - Benchmarks `MXFP4_MOE` + existing `Q4_K_M` / `IQ4_XS` / `Q3_K_M` at pp128, pp2048, tg64 (-ngl 99 -fa 1).
  3. `h100_vllm_mxfp4`: Official `vllm/vllm-openai:latest` on H100:
     - Benchmarks `Qwen3-30B-A3B` in OCP `MXFP4` (`IteraCompute/Qwen3-30B-A3B-MXFP4`,
       `dtometzki/Qwen3-30B-A3B-MXFP4A16`) + native Hopper `FP8` (`Qwen/Qwen3-30B-A3B-FP8`).
     - Measures exact b=1 pp128/pp2048 prefill & pure tg64 decode, plus b=8 and b=32 batched throughput.

Usage:
  uvx modal run scripts/modal_h100_mxfp4_bench.py
"""

from __future__ import annotations

import json
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-h100-mxfp4-bench"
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

llamacpp_mxfp4_image = (
    modal.Image.from_registry(
        "ghcr.io/ggml-org/llama.cpp:full-cuda",
        add_python="3.12",
    )
    .entrypoint([])
    .apt_install("git", "ca-certificates")
    .pip_install(
        "numpy<2",
        "safetensors",
        "transformers>=4.51",
        "sentencepiece",
        "protobuf",
        "gguf",
        "huggingface_hub",
    )
    .run_commands(
        "pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu",
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama-scripts",
    )
    .env({
        "PYTHONPATH": "/opt/llama-scripts/gguf-py",
        "HF_HOME": "/cache/hf_home",
    })
)

vllm_h100_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install("vllm", "huggingface_hub", "hf_transfer")
    .env({
        "HF_HOME": "/tmp/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_LOGGING_LEVEL": "INFO",
        "TOKENIZERS_PARALLELISM": "false",
    })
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

# ~2048 tokens of technical prose for compute-bound Tensor Core prefill benchmarking
PROMPT_2048 = " ".join(
    [
        f"Section {i}: {PROMPT_128}"
        for i in range(1, 16)
    ]
) + " Summarize the key architectural implications in detail:"


def _gpu_info() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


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
    return None


def _run_twindragon_single(fspr_path: str, tok_path: str, prompt: str, max_seq: int, max_tokens: int = 64) -> dict:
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
        str(max_seq),
        "--tokenizer",
        tok_path,
        "--prompt",
        prompt,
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
        "ok": p.returncode == 0,
        "parsed": parsed,
        "sample_text": p.stdout[len(prompt):len(prompt) + 180].strip() if p.returncode == 0 else "",
        "stderr_tail": "\n".join(stderr.splitlines()[-8:]),
    }


def _run_twindragon_batched(fspr_path: str, tok_path: str, prompt: str, batch_size: int, max_seq: int = 512, max_tokens: int = 64) -> dict:
    bin_path = "/workspace/twindragon/target/release/twindragon-runtime"
    cmd = [
        bin_path,
        "run",
        fspr_path,
        "--gpu",
        "--warmup",
        "--temp",
        "0",
        "--batch",
        str(batch_size),
        "--max-tokens",
        str(max_tokens),
        "--max-seq",
        str(max_seq),
        "--tokenizer",
        tok_path,
        "--prompt",
        prompt,
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    stderr = p.stderr
    m = re.search(
        r"batch=(\d+)\s*\|\s*Prefill:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s;\s*([\d.]+)\s*ms GPU\)\s*\|\s*"
        r"Decode:\s*(\d+)\s*tok\s*\(([\d.]+)\s*tok/s agg;\s*([\d.]+)\s*tok/s/req;\s*([\d.]+)\s*ms GPU\s*/\s*([\d.]+)\s*ms wall\)",
        stderr,
    )
    parsed = {}
    if m:
        gpu_ms = float(m.group(8))
        bsz = int(m.group(1))
        parsed = {
            "batch": bsz,
            "prefill_toks": int(m.group(2)),
            "prefill_agg_tps": float(m.group(3)),
            "prefill_gpu_ms": float(m.group(4)),
            "decode_toks": int(m.group(5)),
            "decode_agg_tps": float(m.group(6)),
            "decode_per_req_tps": float(m.group(7)),
            "decode_gpu_ms": gpu_ms,
            "decode_gpu_agg_tps": round((1000.0 * bsz / gpu_ms), 1) if gpu_ms > 0 else 0.0,
            "decode_wall_ms": float(m.group(9)),
        }
    return {
        "ok": p.returncode == 0,
        "parsed": parsed,
        "stderr_tail": "\n".join(stderr.splitlines()[-6:]),
    }


@app.function(image=twindragon_cuda_image, gpu="H100", timeout=1200, volumes={"/cache": vol})
def h100_twindragon() -> dict:
    smi = _gpu_info()
    env = os.environ.copy()
    env["TWINDRAGON_CUDA_ARCH"] = "sm_90"
    t0 = time.time()
    bp = subprocess.run(
        ["cargo", "build", "--release", "-p", "twindragon-runtime"],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    build_s = round(time.time() - t0, 1)
    if bp.returncode != 0:
        return {"gpu": "H100", "smi": smi, "build_ok": False, "build_s": build_s, "build_err": bp.stderr[-3000:]}

    tp = subprocess.run(
        ["cargo", "test", "--release", "-p", "twindragon-runtime", "--lib", "metal_gpu"],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    tp2 = subprocess.run(
        ["cargo", "test", "--release", "-p", "twindragon-runtime", "--lib", "verify_llama3_rope_scaling"],
        cwd="/workspace/twindragon",
        env=env,
        capture_output=True,
        text=True,
    )
    print(f"[Twindragon H100 GPU tests] rc1={tp.returncode} rc2={tp2.returncode}\n{tp.stdout}\n{tp2.stdout}", flush=True)
    if tp.returncode != 0 or tp2.returncode != 0:
        return {"gpu": "H100", "smi": smi, "build_ok": True, "build_s": build_s, "tests_ok": False, "tests_stdout": tp.stdout + tp2.stdout, "tests_stderr": (tp.stderr + tp2.stderr)[-2500:]}

    olmoe_tok = _find_tokenizer("olmoe")
    qwen_tok = _find_tokenizer("qwen3-30b-a3b")
    fspr_dir = Path("/cache/fspr")

    jobs = [
        ("OLMoE-1B-7B", olmoe_tok, [
            "olmoe-moe-h4.fspr",
            "olmoe-moe-h34.fspr",
            "olmoe-moe-h3-full-ldlq.fspr",
            "olmoe-moe-h23-full-ldlq.fspr",
        ]),
        ("Qwen3-30B-A3B", qwen_tok, [
            "qwen3-30b-a3b-moe-h4.fspr",
            "qwen3-30b-a3b-moe-h34.fspr",
            "qwen3-30b-a3b-moe-h3-full-ldlq.fspr",
            "qwen3-30b-a3b-moe-h23-full-ldlq.fspr",
        ]),
    ]

    rows = []
    for model_name, tok_path, files in jobs:
        if not tok_path:
            continue
        for fn in files:
            fp = fspr_dir / fn
            if not fp.exists():
                continue
            r128 = _run_twindragon_single(str(fp), tok_path, PROMPT_128, max_seq=1024, max_tokens=64)
            r2048 = _run_twindragon_single(str(fp), tok_path, PROMPT_2048, max_seq=2560, max_tokens=64)
            rb8 = _run_twindragon_batched(str(fp), tok_path, PROMPT_128, batch_size=8, max_seq=512, max_tokens=64)
            rb32 = _run_twindragon_batched(str(fp), tok_path, PROMPT_128, batch_size=32, max_seq=512, max_tokens=64)
            rows.append({
                "model": model_name,
                "checkpoint": fn,
                "size_gib": round(fp.stat().st_size / (1024**3), 2),
                "pp128": r128,
                "pp2048": r2048,
                "b8": rb8,
                "b32": rb32,
            })
            print(
                f"[Twindragon H100] {model_name:14s} {fn:34s} | "
                f"pp128={r128['parsed'].get('prefill_tps', 0):8.1f} | "
                f"pp2048={r2048['parsed'].get('prefill_tps', 0):8.1f} | "
                f"tg64={r128['parsed'].get('decode_wall_tps', 0):6.1f} | "
                f"b8={rb8['parsed'].get('decode_agg_tps', 0):7.1f} | "
                f"b32={rb32['parsed'].get('decode_agg_tps', 0):7.1f}",
                flush=True,
            )

    return {"gpu": "H100", "smi": smi, "build_ok": True, "build_s": build_s, "rows": rows}


def _find_llama_bin(name: str) -> str | None:
    for cand in [f"/app/{name}", f"/usr/local/bin/{name}", f"/{name}"]:
        if os.path.exists(cand):
            return cand
    return shutil.which(name)


def _ensure_mxfp4_gguf(hf_dir: str, out_gguf: Path, quant_bin: str) -> tuple[bool, str]:
    if out_gguf.exists() and out_gguf.stat().st_size > 1_000_000_000:
        return True, f"cached ({out_gguf.stat().st_size / (1024**3):.2f} GiB)"
    out_gguf.parent.mkdir(parents=True, exist_ok=True)
    tmp_bf16 = Path(f"/tmp/{out_gguf.stem}-bf16.gguf")
    try:
        t0 = time.time()
        print(f"[llama.cpp] Converting {hf_dir} -> {tmp_bf16} (BF16)...", flush=True)
        p1 = subprocess.run(
            ["python3", "/opt/llama-scripts/convert_hf_to_gguf.py", hf_dir, "--outtype", "bf16", "--outfile", str(tmp_bf16)],
            capture_output=True,
            text=True,
        )
        if p1.returncode != 0:
            return False, f"convert_hf_to_gguf failed (rc={p1.returncode}): {p1.stderr[-1500:]}"
        dt1 = time.time() - t0
        print(f"[llama.cpp] Converted in {dt1:.1f}s. Quantizing to MXFP4_MOE -> {out_gguf}...", flush=True)
        t1 = time.time()
        p2 = subprocess.run(
            [quant_bin, str(tmp_bf16), str(out_gguf), "MXFP4_MOE"],
            capture_output=True,
            text=True,
        )
        if p2.returncode != 0:
            return False, f"llama-quantize MXFP4_MOE failed (rc={p2.returncode}): {p2.stderr[-1500:]}"
        dt2 = time.time() - t1
        sz = out_gguf.stat().st_size / (1024**3)
        print(f"[llama.cpp] Quantized MXFP4_MOE in {dt2:.1f}s -> {sz:.2f} GiB", flush=True)
        return True, f"built in {dt1:.0f}s+{dt2:.0f}s ({sz:.2f} GiB)"
    finally:
        if tmp_bf16.exists():
            tmp_bf16.unlink()


@app.function(
    image=llamacpp_mxfp4_image,
    gpu="H100",
    memory=98304,
    cpu=16.0,
    timeout=1800,
    volumes={"/cache": vol},
)
def h100_llamacpp_mxfp4() -> dict:
    smi = _gpu_info()
    bench_bin = _find_llama_bin("llama-bench")
    quant_bin = _find_llama_bin("llama-quantize")
    if not bench_bin or not quant_bin:
        return {"gpu": "H100", "smi": smi, "ok": False, "error": f"bench={bench_bin} quant={quant_bin}"}

    # Verify version / MXFP4_MOE support
    ver = subprocess.run([bench_bin, "--version"], capture_output=True, text=True)
    version_str = (ver.stdout + ver.stderr).strip().splitlines()[0] if (ver.stdout or ver.stderr) else "unknown"

    prep = {}
    targets = [
        ("OLMoE-1B-7B", "/cache/hf/olmoe", Path("/cache/gguf/olmoe/olmoe-1b-7b-0924-mxfp4_moe.gguf")),
        ("Qwen3-30B-A3B", "/cache/hf/qwen3-30b-a3b", Path("/cache/gguf/qwen3-30b-a3b/Qwen3-30B-A3B-MXFP4_MOE.gguf")),
    ]
    built_any = False
    for name, hf_dir, out_gguf in targets:
        existed = out_gguf.exists()
        ok, msg = _ensure_mxfp4_gguf(hf_dir, out_gguf, quant_bin)
        prep[name] = {"ok": ok, "msg": msg, "path": str(out_gguf)}
        if ok and not existed:
            built_any = True
    if built_any:
        vol.commit()

    rows = []
    for model_name, sub in [("OLMoE-1B-7B", "olmoe"), ("Qwen3-30B-A3B", "qwen3-30b-a3b")]:
        gdir = Path("/cache/gguf") / sub
        if not gdir.exists():
            continue
        for gf in sorted(gdir.glob("*.gguf")):
            # Run with Flash Attention ON (-fa 1) and test pp128, pp2048, tg64
            parsed_by_fa = {}
            for fa in [1, 0]:
                cmd = [
                    bench_bin,
                    "-m", str(gf),
                    "-ngl", "99",
                    "-fa", str(fa),
                    "-p", "128,2048",
                    "-n", "64",
                    "-r", "3",
                    "-o", "json",
                ]
                p = subprocess.run(cmd, capture_output=True, text=True)
                parsed = {}
                if p.returncode == 0:
                    try:
                        data = json.loads(p.stdout)
                        for r in data:
                            np_ = r.get("n_prompt", 0)
                            ng_ = r.get("n_gen", 0)
                            ts = round(float(r.get("avg_ts", 0.0)), 1)
                            if np_ == 128 and ng_ == 0:
                                parsed["pp128_tps"] = ts
                            elif np_ == 2048 and ng_ == 0:
                                parsed["pp2048_tps"] = ts
                            elif np_ == 0 and ng_ == 64:
                                parsed["tg64_tps"] = ts
                    except Exception as e:
                        parsed["parse_err"] = str(e)
                else:
                    parsed["err"] = "\n".join(p.stderr.splitlines()[-5:])
                parsed_by_fa[f"fa{fa}"] = parsed

            rows.append({
                "model": model_name,
                "checkpoint": gf.name,
                "size_gib": round(gf.stat().st_size / (1024**3), 2),
                "fa1": parsed_by_fa["fa1"],
                "fa0": parsed_by_fa["fa0"],
            })
            f1 = parsed_by_fa["fa1"]
            print(
                f"[llama.cpp H100 fa=1] {model_name:14s} {gf.name:36s} ({gf.stat().st_size/(1024**3):5.2f} GiB) | "
                f"pp128={f1.get('pp128_tps', 0):8.1f} | pp2048={f1.get('pp2048_tps', 0):8.1f} | tg64={f1.get('tg64_tps', 0):6.1f}",
                flush=True,
            )

    return {"gpu": "H100", "smi": smi, "version": version_str, "prep": prep, "ok": True, "rows": rows}


def _bench_one_vllm_model(repo_id: str, label: str, extra_kwargs: dict | None = None) -> dict:
    import gc
    import torch
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    t_load0 = time.time()
    kwargs = dict(
        model=repo_id,
        tensor_parallel_size=1,
        max_model_len=4096,
        gpu_memory_utilization=0.88,
        trust_remote_code=True,
        enable_prefix_caching=False,
    )
    if extra_kwargs:
        kwargs.update(extra_kwargs)

    print(f"[vLLM H100] Loading {label} ({repo_id})...", flush=True)
    llm = LLM(**kwargs)
    load_s = round(time.time() - t_load0, 1)
    tok = llm.get_tokenizer()

    ids_128 = tok.encode(PROMPT_128, add_special_tokens=True)
    # Build exact 128-token and 2048-token prompts for exact apples-to-apples pp128 / pp2048
    ids_128 = (ids_128 * 3)[:128]
    ids_2048 = tok.encode(PROMPT_2048, add_special_tokens=True)
    while len(ids_2048) < 2048:
        ids_2048 = ids_2048 + ids_128
    ids_2048 = ids_2048[:2048]

    def _run_gen(prompts, max_tokens: int):
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        outs = llm.generate(prompts, sp, use_tqdm=False)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        return dt, outs

    # Warmup (CUDA graph + Triton/Marlin JIT)
    _run_gen([TokensPrompt(prompt_token_ids=ids_128)], 16)
    _run_gen([TokensPrompt(prompt_token_ids=ids_2048)], 4)
    _run_gen([TokensPrompt(prompt_token_ids=ids_128)] * 8, 8)
    _run_gen([TokensPrompt(prompt_token_ids=ids_128)] * 32, 8)

    # b=1 pp128 & tg64 (steady-state differential: t(65) - t(1) isolates 64 pure decode steps!)
    t_pp128 = [_run_gen([TokensPrompt(prompt_token_ids=ids_128)], 1)[0] for _ in range(5)]
    t_128_65 = []
    sample_text = ""
    for _ in range(5):
        dt, outs = _run_gen([TokensPrompt(prompt_token_ids=ids_128)], 65)
        t_128_65.append(dt)
        if not sample_text:
            sample_text = outs[0].outputs[0].text[:180].strip()

    med_pp128 = statistics.median(t_pp128)
    med_128_65 = statistics.median(t_128_65)
    pure_tg64_s = max(med_128_65 - med_pp128, 1e-6)

    # b=1 pp2048 & tg64
    t_pp2048 = [_run_gen([TokensPrompt(prompt_token_ids=ids_2048)], 1)[0] for _ in range(5)]
    t_2048_65 = [_run_gen([TokensPrompt(prompt_token_ids=ids_2048)], 65)[0] for _ in range(3)]
    med_pp2048 = statistics.median(t_pp2048)
    med_2048_65 = statistics.median(t_2048_65)
    pure_tg64_2048_s = max(med_2048_65 - med_pp2048, 1e-6)

    # Batched b=8 and b=32 (pp128 -> tg64)
    batched = {}
    for bsz in [8, 32]:
        ps = [TokensPrompt(prompt_token_ids=ids_128)] * bsz
        t1 = statistics.median([_run_gen(ps, 1)[0] for _ in range(3)])
        t65 = statistics.median([_run_gen(ps, 65)[0] for _ in range(3)])
        dt_dec = max(t65 - t1, 1e-6)
        batched[f"b{bsz}"] = {
            "prefill_agg_tps": round((bsz * 128) / t1, 1),
            "decode_agg_tps": round((bsz * 64) / dt_dec, 1),
            "decode_per_req_tps": round(64.0 / dt_dec, 1),
            "t_pp_ms": round(t1 * 1e3, 2),
            "t_dec_ms": round(dt_dec * 1e3, 2),
        }

    # Check actual VRAM used by weights + runtime
    mem_gib = round(torch.cuda.memory_allocated() / (1024**3), 2)
    mem_res_gib = round(torch.cuda.memory_reserved() / (1024**3), 2)

    res = {
        "label": label,
        "repo_id": repo_id,
        "vllm_version": getattr(vllm, "__version__", "unknown"),
        "ok": True,
        "load_s": load_s,
        "cuda_alloc_gib": mem_gib,
        "cuda_reserved_gib": mem_res_gib,
        "b1_pp128_tps": round(128.0 / med_pp128, 1),
        "b1_pp128_ms": round(med_pp128 * 1e3, 2),
        "b1_tg64_tps": round(64.0 / pure_tg64_s, 1),
        "b1_tg64_ms_per_tok": round((pure_tg64_s / 64.0) * 1e3, 2),
        "b1_pp2048_tps": round(2048.0 / med_pp2048, 1),
        "b1_pp2048_ms": round(med_pp2048 * 1e3, 2),
        "b1_tg64_at_2048_tps": round(64.0 / pure_tg64_2048_s, 1),
        "batched": batched,
        "sample_text": sample_text,
    }
    print(
        f"[vLLM H100] {label:28s} | b=1 pp128={res['b1_pp128_tps']:7.1f} pp2048={res['b1_pp2048_tps']:8.1f} "
        f"tg64={res['b1_tg64_tps']:6.1f} | b=32 pp={batched['b32']['prefill_agg_tps']:8.1f} tg={batched['b32']['decode_agg_tps']:7.1f}",
        flush=True,
    )

    # Tear down cleanly before next model
    del llm
    gc.collect()
    torch.cuda.empty_cache()
    time.sleep(2)
    return res


@app.function(image=vllm_h100_image, gpu="H100", memory=65536, timeout=1800)
def h100_vllm_one(label: str, repo_id: str) -> dict:
    smi = _gpu_info()
    import vllm

    vllm_ver = getattr(vllm, "__version__", "unknown")
    print(f"[vLLM H100] {smi} | vLLM {vllm_ver} | target={label} ({repo_id})", flush=True)
    try:
        r = _bench_one_vllm_model(repo_id, label, {})
        r["smi"] = smi
        return r
    except Exception as e:
        err_msg = f"{type(e).__name__}: {e}"
        print(f"[vLLM H100] FAILED {label} ({repo_id}): {err_msg}", flush=True)
        return {
            "label": label,
            "repo_id": repo_id,
            "vllm_version": vllm_ver,
            "smi": smi,
            "ok": False,
            "error": err_msg[:2500],
        }


@app.function(image=twindragon_cuda_image, gpu="H100", timeout=600, volumes={"/cache": vol})
def h100_profile() -> str:
    env = os.environ.copy()
    env["TWINDRAGON_CUDA_ARCH"] = "sm_90"
    bp = subprocess.run(["cargo", "build", "--release", "-p", "twindragon-runtime"], cwd="/workspace/twindragon", env=env, capture_output=True, text=True)
    if bp.returncode != 0:
        return bp.stderr[-2000:]
    tp = subprocess.run(["cargo", "test", "--release", "-p", "twindragon-runtime", "--lib", "metal_gpu"], cwd="/workspace/twindragon", env=env, capture_output=True, text=True)
    if tp.returncode != 0:
        return f"GPU TESTS FAILED:\n{tp.stdout}\n{tp.stderr}"
    env_prof = env.copy()
    env_prof["TWINDRAGON_CUDA_PROFILE"] = "1"
    out_lines = [f"=== GPU TESTS OK ===\n{tp.stdout.strip()}"]
    for name, fspr, tok_key in [
        ("OLMoE h34", "/cache/fspr/olmoe-moe-h34.fspr", "olmoe"),
        ("Qwen3 h34", "/cache/fspr/qwen3-30b-a3b-moe-h34.fspr", "qwen3-30b-a3b"),
    ]:
        tok = _find_tokenizer(tok_key)
        p = subprocess.run(
            ["/workspace/twindragon/target/release/twindragon-runtime", "run", fspr, "--gpu", "--warmup", "--temp", "0", "--max-tokens", "16", "--max-seq", "2560", "--tokenizer", tok, "--prompt", PROMPT_2048],
            env=env_prof, capture_output=True, text=True,
        )
        out_lines.append(f"=== {name} pp2048 ===\n{p.stderr}")
        p128 = subprocess.run(
            ["/workspace/twindragon/target/release/twindragon-runtime", "run", fspr, "--gpu", "--warmup", "--temp", "0", "--max-tokens", "16", "--max-seq", "1024", "--tokenizer", tok, "--prompt", PROMPT_128],
            env=env_prof, capture_output=True, text=True,
        )
        out_lines.append(f"=== {name} pp128 ===\n{p128.stderr}")
        for bsz in [8, 32]:
            env_b = env.copy()
            env_b["TWINDRAGON_CUDA_PROFILE_BATCH"] = "1"
            pb = subprocess.run(
                ["/workspace/twindragon/target/release/twindragon-runtime", "run", fspr, "--gpu", "--warmup", "--temp", "0", "--batch", str(bsz), "--max-tokens", "64", "--max-seq", "512", "--tokenizer", tok, "--prompt", PROMPT_128],
                env=env_b, capture_output=True, text=True,
            )
            out_lines.append(f"=== {name} b={bsz} ===\n{pb.stderr}")
    return "\n".join(out_lines)


@app.local_entrypoint()
def main(only: str = "all"):
    if only == "profile":
        print(h100_profile.remote())
        return
    out_path = REPO_ROOT / "docs" / "h100_mxfp4_bench.json"
    prev = json.loads(out_path.read_text()) if out_path.exists() else {}

    if only == "feldspar":
        print("Running H100 Twindragon CUDA container only (preserving llama.cpp + vLLM results)...", flush=True)
        res = {
            "feldspar": h100_twindragon.remote(),
            "llamacpp": prev.get("llamacpp", {}),
            "vllm": prev.get("vllm", {}),
        }
    else:
        print("Launching 5 parallel H100 containers: Twindragon CUDA, llama.cpp MXFP4_MOE, and 3× vLLM (MXFP4, MXFP4A16, FP8)...", flush=True)
        h_f = h100_twindragon.spawn()
        h_l = h100_llamacpp_mxfp4.spawn()
        vllm_specs = [
            ("Qwen3-30B-A3B MXFP4 (IteraCompute)", "IteraCompute/Qwen3-30B-A3B-MXFP4"),
            ("Qwen3-30B-A3B MXFP4A16 (compressed-tensors)", "dtometzki/Qwen3-30B-A3B-MXFP4A16"),
            ("Qwen3-30B-A3B FP8 (Hopper native)", "Qwen/Qwen3-30B-A3B-FP8"),
        ]
        h_vs = [(lbl, h100_vllm_one.spawn(lbl, repo)) for lbl, repo in vllm_specs]

        res = {
            "feldspar": h_f.get(),
            "llamacpp": h_l.get(),
            "vllm": {"gpu": "H100", "rows": [h.get() for _, h in h_vs]},
        }

    out_path.write_text(json.dumps(res, indent=2))

    print("\n" + "=" * 100)
    print("H100-80GB HEAD-TO-HEAD SUMMARY: TWINDRAGON vs. MXFP4 (llama.cpp MXFP4_MOE & vLLM MXFP4/FP8)")
    print("=" * 100)

    print("\n--- Twindragon CUDA (H100, sm_90) ---")
    for r in res["feldspar"].get("rows", []):
        p128 = r["pp128"].get("parsed", {})
        p2048 = r["pp2048"].get("parsed", {})
        pb8 = r.get("b8", {}).get("parsed", {})
        pb32 = r.get("b32", {}).get("parsed", {})
        print(
            f"  {r['model']:14s} | {r['checkpoint']:34s} ({r['size_gib']:5.2f} GiB) | "
            f"pp128={p128.get('prefill_tps', 0):8.1f} | pp2048={p2048.get('prefill_tps', 0):8.1f} | "
            f"tg64={p128.get('decode_wall_tps', 0):6.1f} (@2k:{p2048.get('decode_wall_tps', 0):5.1f}) | "
            f"b8={pb8.get('decode_agg_tps', 0):7.1f} | b32={pb32.get('decode_agg_tps', 0):7.1f}"
        )

    print("\n--- llama.cpp CUDA (H100, -ngl 99 -fa 1) ---")
    print("  prep:", res["llamacpp"].get("prep"))
    for r in res["llamacpp"].get("rows", []):
        f1 = r.get("fa1", {})
        f0 = r.get("fa0", {})
        print(
            f"  {r['model']:14s} | {r['checkpoint']:36s} ({r['size_gib']:5.2f} GiB) | "
            f"pp128={f1.get('pp128_tps', 0):8.1f} (fa0:{f0.get('pp128_tps', 0):7.1f}) | "
            f"pp2048={f1.get('pp2048_tps', 0):8.1f} (fa0:{f0.get('pp2048_tps', 0):7.1f}) | "
            f"tg64={f1.get('tg64_tps', 0):6.1f} (fa0:{f0.get('tg64_tps', 0):6.1f})"
        )

    print("\n--- vLLM (H100, sm_90) ---")
    for r in res["vllm"].get("rows", []):
        if not r.get("ok"):
            print(f"  FAILED {r['label']} ({r['repo_id']}): {r.get('error', '')[:200]}")
            continue
        b8 = r["batched"]["b8"]
        b32 = r["batched"]["b32"]
        print(
            f"  {r['label']:42s} | b=1 pp128={r['b1_pp128_tps']:7.1f} pp2048={r['b1_pp2048_tps']:8.1f} "
            f"tg64={r['b1_tg64_tps']:6.1f} (@2k:{r['b1_tg64_at_2048_tps']:6.1f}) | "
            f"b=8 pp={b8['prefill_agg_tps']:8.1f} tg={b8['decode_agg_tps']:7.1f} | "
            f"b=32 pp={b32['prefill_agg_tps']:8.1f} tg={b32['decode_agg_tps']:7.1f}"
        )

    print(f"\nSaved H100 MXFP4 benchmark JSON -> {out_path}")

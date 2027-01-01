#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Apples-to-Apples Real-Engine Competitor Evaluation Suite (`rt_v1`) on Modal H100!

Compiles `llama-eval-worker` against upstream `llama.cpp` CUDA (`sm_90`), implementing
the EXACT stdin/stdout `READY / EVAL_PROBE / LOGLIK / GEN / QUIT` protocol of
`twindragon-runtime eval-worker`, and evaluates official Unsloth / bartowski GGUFs +
OCP `MXFP4_MOE` through the EXACT SAME `twindragon_eval_driver.py` harness:
  - 4-domain held-out PPL + exact KL/Top-1/Top-5 vs cached BF16 reference probes
  - Executed HumanEval (164 problems) + live CUDA decode tok/s
  - Generative 3-shot CoT GSM8K (128 problems) + live CUDA decode tok/s
  - KV-cached MMLU-Pro (300 questions)

Usage:
  uvx modal run --detach scripts/modal_eval_competitors_rt_v1.py \
    --targets MXFP4_MOE,Q4_K_M,Q3_K_M,UD-IQ3_XXS,UD-Q2_K_XL,Q2_K,UD-IQ1_S,IQ2_XXS
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Tuple

import modal

APP_NAME = "twindragon-qwen30b-competitor-rt-v1"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MODEL_KEY = "qwen3-30b-a3b"
N_PARAMS_30B = 30_532_122_624
SUITE_VERSION = "rt_v1"
REPO_ROOT = Path(__file__).resolve().parent.parent

# target -> (hf_repo_or_local, filename, display_label, family)
COMPETITORS_30B: Dict[str, Tuple[str, str, str, str]] = {
    "MXFP4_MOE": ("local", "Qwen3-30B-A3B-MXFP4_MOE.gguf", "OCP MXFP4 (MoE)", "mxfp4"),
    "Q4_K_M": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf", "llama.cpp Q4_K_M", "llamacpp"),
    "Q3_K_M": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q3_K_M.gguf", "llama.cpp Q3_K_M", "llamacpp"),
    "UD-IQ3_XXS": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ3_XXS.gguf", "Unsloth UD-IQ3_XXS", "unsloth"),
    "UD-Q2_K_XL": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-Q2_K_XL.gguf", "Unsloth UD-Q2_K_XL", "unsloth"),
    "Q2_K": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q2_K.gguf", "llama.cpp Q2_K", "llamacpp"),
    "UD-IQ1_S": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-IQ1_S.gguf", "Unsloth UD-IQ1_S", "unsloth"),
    "IQ2_XXS": ("bartowski/Qwen_Qwen3-30B-A3B-GGUF", "Qwen_Qwen3-30B-A3B-IQ2_XXS.gguf", "bartowski IQ2_XXS", "bartowski"),
}

llama_eval_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("build-essential", "cmake", "git", "curl", "ca-certificates", "pkg-config", "libcurl4-openssl-dev")
    .pip_install(
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
    )
    .run_commands(
        "git clone --depth 1 https://github.com/ggml-org/llama.cpp /opt/llama.cpp",
        "cmake -S /opt/llama.cpp -B /opt/llama.cpp/build "
        "-DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=90 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF "
        "-DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_TOOLS=OFF -DBUILD_SHARED_LIBS=ON -DCMAKE_BUILD_TYPE=Release",
        "cmake --build /opt/llama.cpp/build --target llama -j$(nproc)",
    )
    .add_local_file(
        str(REPO_ROOT / "scripts" / "llama_eval_worker.cpp"),
        remote_path="/opt/llama_eval_worker.cpp",
        copy=True,
    )
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .run_commands(
        "g++ -O3 -std=c++17 /opt/llama_eval_worker.cpp "
        "-I/opt/llama.cpp/include -I/opt/llama.cpp/ggml/include "
        "-L/opt/llama.cpp/build/bin -L/opt/llama.cpp/build/src -L/opt/llama.cpp/build/ggml/src "
        "-Wl,-rpath,/opt/llama.cpp/build/bin:/opt/llama.cpp/build/src:/opt/llama.cpp/build/ggml/src "
        "-Wl,-rpath-link,/usr/local/cuda/lib64/stubs -Wl,--allow-shlib-undefined "
        "-lllama -lggml -lpthread -o /usr/local/bin/llama-eval-worker",
    )
    .env({
        "LD_LIBRARY_PATH": "/opt/llama.cpp/build/bin:/opt/llama.cpp/build/src:/opt/llama.cpp/build/ggml/src:/usr/local/cuda/lib64",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

app = modal.App(APP_NAME, image=llama_eval_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=7200)
def eval_competitor_30b_cuda(
    target: str,
    run_tasks: bool = True,
    gsm8k_limit: int = 128,
    mmlu_limit: int = 300,
    chunks_per_domain: int = 4,
    force: bool = False,
) -> dict:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import (
        TwindragonRuntimeWorker,
        build_multidomain_probe_chunks,
        eval_gsm8k_gen,
        eval_humaneval,
        eval_mmlu_pro,
        eval_multidomain_fidelity,
    )

    if target not in COMPETITORS_30B:
        raise ValueError(f"Unknown target {target!r}; choose from {list(COMPETITORS_30B)}")
    hf_repo, filename, display_label, family = COMPETITORS_30B[target]

    try:
        vol.reload()
    except Exception:
        pass

    out_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / f"comp_{target}" / "kv_f16"
    res_file = out_dir / "full_cuda_eval.json"
    if (not force) and res_file.exists():
        cached = json.loads(res_file.read_text())
        if (not run_tasks) or (cached.get("tasks") and "humaneval" in cached["tasks"]):
            print(f"[cache hit] {target} -> PPL={cached['fidelity']['overall_ppl']} KL={cached['fidelity']['kl_mean']}", flush=True)
            return cached

    gguf_dir = Path(CACHE_DIR) / "gguf" / MODEL_KEY
    gguf_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = gguf_dir / filename
    if not gguf_path.exists():
        if hf_repo == "local":
            raise FileNotFoundError(f"Expected local cached GGUF at {gguf_path}")
        print(f"[{target}] Downloading {hf_repo}/{filename} -> {gguf_path}...", flush=True)
        dl = hf_hub_download(
            repo_id=hf_repo,
            filename=filename,
            local_dir=str(gguf_dir),
            local_dir_use_symlinks=False,
        )
        gguf_path = Path(dl)
        vol.commit()

    file_bytes = gguf_path.stat().st_size
    file_gb = round(file_bytes / 1e9, 3)
    file_gib = round(file_bytes / (1024**3), 3)
    total_bpw = round(file_bytes * 8.0 / N_PARAMS_30B, 4)

    ref_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / f"bf16_ref_kv_f16_c{chunks_per_domain}"
    if not (ref_dir / "wikitext2_00.bin").exists():
        raise FileNotFoundError(f"Missing BF16 ref probes in {ref_dir}")

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    chunks = build_multidomain_probe_chunks(
        tok,
        wikitext_path=wt_path if os.path.exists(wt_path) else None,
        chunks_per_domain=chunks_per_domain,
        ctx=512,
    )

    t0 = time.time()
    print(f"[{target}] Starting real-engine llama.cpp CUDA eval-worker ({file_gb:.2f} GB, {total_bpw:.3f} total bpw)...", flush=True)
    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/llama-eval-worker",
        str(gguf_path),
        profile="gguf",
        kv="f16",
        max_seq=2048,
        threads=8,
        gpu=True,
    )
    try:
        t_fid = time.time()
        fid = eval_multidomain_fidelity(
            worker, chunks, ref_dir=ref_dir, kl_out_dir=out_dir / "kl_vecs", is_bf16_ref=False, topk=128
        )
        fid["target"] = target
        fid["body_bpw"] = round(worker.body_bpw, 4)
        fid["body_mb"] = round(worker.body_mb, 1)
        fid["total_bpw"] = total_bpw
        fid["file_gb"] = file_gb
        fid["file_gib"] = file_gib
        fid["kv"] = "f16"
        fid["elapsed_s"] = round(time.time() - t_fid, 1)
        print(
            f"[{target}] REAL llama.cpp CUDA Fidelity ({fid['elapsed_s']}s, {total_bpw:.3f} total bpw, {file_gb:.2f} GB): "
            f"overall PPL={fid['overall_ppl']} WT2={fid['per_domain']['wikitext2']['ppl']} "
            f"C4={fid['per_domain']['c4_val']['ppl']} GSM={fid['per_domain']['gsm8k_text']['ppl']} "
            f"Code={fid['per_domain']['mbpp_code']['ppl']} | KL={fid['kl_mean']} "
            f"Top1={fid['top1_agree']}% Top5={fid['top5_agree']}%",
            flush=True,
        )

        tasks_out: Dict[str, dict] = {}
        if run_tasks:
            t_he = time.time()
            he = eval_humaneval(worker, tok, max_tokens=256, shard_idx=0, num_shards=1)
            he["elapsed_s"] = round(time.time() - t_he, 1)
            tasks_out["humaneval"] = he
            print(
                f"[{target}] HumanEval ({he['elapsed_s']}s): {he['passed']}/{he['n']} "
                f"({he['pass_at_1']}%, loops={he.get('loop_count', 0)}, dec={he['decode_tok_s']} tok/s)",
                flush=True,
            )

            t_gsm = time.time()
            gsm = eval_gsm8k_gen(worker, tok, limit=gsm8k_limit, max_tokens=224, shard_idx=0, num_shards=1)
            gsm["elapsed_s"] = round(time.time() - t_gsm, 1)
            tasks_out["gsm8k"] = gsm
            print(
                f"[{target}] GSM8K ({gsm['elapsed_s']}s): {gsm['correct']}/{gsm['n']} "
                f"({gsm['em']}%, loops={gsm.get('loop_count', 0)}, dec={gsm['decode_tok_s']} tok/s)",
                flush=True,
            )

            t_mp = time.time()
            mp = eval_mmlu_pro(worker, tok, limit=mmlu_limit, shard_idx=0, num_shards=1)
            mp["elapsed_s"] = round(time.time() - t_mp, 1)
            tasks_out["mmlu_pro"] = mp
            print(
                f"[{target}] MMLU-Pro ({mp['elapsed_s']}s): {mp['correct']}/{mp['n']} ({mp['acc']}%)",
                flush=True,
            )
    finally:
        worker.close()

    res = {
        "target": target,
        "label": display_label,
        "family": family,
        "hf_repo": hf_repo,
        "filename": filename,
        "file_gb": file_gb,
        "file_gib": file_gib,
        "total_bpw": total_bpw,
        "body_bpw": round(worker.body_bpw, 4),
        "kv": "f16",
        "backend": "llama.cpp-cuda-h100",
        "fidelity": fid,
        "tasks": tasks_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


N_PARAMS_235B = 235_093_667_840
COMPETITORS_235B: Dict[str, Tuple[str, str, str, str]] = {
    "Q4_K_M": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "Q4_K_M", "llama.cpp Q4_K_M", "llamacpp"),
    "Q3_K_M": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "Q3_K_M", "llama.cpp Q3_K_M", "llamacpp"),
    "UD-Q3_K_XL": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "UD-Q3_K_XL", "Unsloth UD-Q3_K_XL", "unsloth"),
    "UD-Q2_K_XL": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "UD-Q2_K_XL", "Unsloth UD-Q2_K_XL", "unsloth"),
    "Q2_K": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "Q2_K", "llama.cpp Q2_K", "llamacpp"),
    "IQ2_M": ("bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ2_M", "bartowski IQ2_M", "bartowski"),
    "IQ2_XS": ("bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ2_XS", "bartowski IQ2_XS", "bartowski"),
    "IQ1_M": ("bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ1_M", "bartowski IQ1_M", "bartowski"),
}


@app.function(volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=7200)
def eval_competitor_235b_cuda(
    target: str,
    run_tasks: bool = True,
    gsm8k_limit: int = 128,
    mmlu_limit: int = 300,
    chunks_per_domain: int = 4,
    force: bool = False,
) -> dict:
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import (
        TwindragonRuntimeWorker,
        build_multidomain_probe_chunks,
        eval_gsm8k_gen,
        eval_humaneval,
        eval_mmlu_pro,
        eval_multidomain_fidelity,
    )

    model_key = "qwen3-235b-a22b-instruct-2507"
    if target not in COMPETITORS_235B:
        raise ValueError(f"Unknown 235B target {target!r}; choose from {list(COMPETITORS_235B)}")
    hf_repo, subdir, display_label, family = COMPETITORS_235B[target]

    try:
        vol.reload()
    except Exception:
        pass

    out_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key / f"comp_{target}" / "kv_f16"
    res_file = out_dir / "full_cuda_eval.json"
    if (not force) and res_file.exists():
        cached = json.loads(res_file.read_text())
        if (not run_tasks) or (cached.get("tasks") and "humaneval" in cached["tasks"]):
            print(f"[cache hit] 235B {target} -> PPL={cached['fidelity']['overall_ppl']} KL={cached['fidelity']['kl_mean']}", flush=True)
            return cached

    # Download sharded GGUF to local ephemeral /tmp (fast NVMe, keeps Modal Volume clean)
    tmp_dir = Path(f"/tmp/gguf_235b_{target}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    print(f"[235B {target}] Downloading {hf_repo}/{subdir}/*.gguf -> {tmp_dir}...", flush=True)
    t_dl = time.time()
    snapshot_download(
        repo_id=hf_repo,
        allow_patterns=[f"{subdir}/*.gguf"],
        local_dir=str(tmp_dir),
    )
    shards = sorted((tmp_dir / subdir).glob("*.gguf"))
    if not shards:
        raise FileNotFoundError(f"No GGUF shards found under {tmp_dir / subdir}")
    file_bytes = sum(s.stat().st_size for s in shards)
    file_gb = round(file_bytes / 1e9, 3)
    file_gib = round(file_bytes / (1024**3), 3)
    total_bpw = round(file_bytes * 8.0 / N_PARAMS_235B, 4)
    print(f"[235B {target}] Downloaded {len(shards)} shards ({file_gb:.2f} GB, {total_bpw:.3f} bpw) in {time.time()-t_dl:.1f}s", flush=True)

    ref_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key / f"bf16_ref_kv_f16_c{chunks_per_domain}"
    if not (ref_dir / "wikitext2_00.bin").exists():
        raise FileNotFoundError(f"Missing 235B BF16 ref probes in {ref_dir}")

    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    chunks = build_multidomain_probe_chunks(
        tok,
        wikitext_path=wt_path if os.path.exists(wt_path) else None,
        chunks_per_domain=chunks_per_domain,
        ctx=512,
    )

    t0 = time.time()
    print(f"[235B {target}] Starting real-engine llama.cpp CUDA eval-worker on H200 ({file_gb:.2f} GB)...", flush=True)
    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/llama-eval-worker",
        str(shards[0]),
        profile="gguf",
        kv="f16",
        max_seq=2048,
        threads=16,
        gpu=True,
    )
    try:
        t_fid = time.time()
        fid = eval_multidomain_fidelity(
            worker, chunks, ref_dir=ref_dir, kl_out_dir=out_dir / "kl_vecs", is_bf16_ref=False, topk=128
        )
        fid["target"] = target
        fid["body_bpw"] = round(worker.body_bpw, 4)
        fid["body_mb"] = round(worker.body_mb, 1)
        fid["total_bpw"] = total_bpw
        fid["file_gb"] = file_gb
        fid["file_gib"] = file_gib
        fid["kv"] = "f16"
        fid["elapsed_s"] = round(time.time() - t_fid, 1)
        print(
            f"[235B {target}] REAL llama.cpp H200 Fidelity ({fid['elapsed_s']}s, {total_bpw:.3f} bpw, {file_gb:.2f} GB): "
            f"overall PPL={fid['overall_ppl']} WT2={fid['per_domain']['wikitext2']['ppl']} "
            f"C4={fid['per_domain']['c4_val']['ppl']} GSM={fid['per_domain']['gsm8k_text']['ppl']} "
            f"Code={fid['per_domain']['mbpp_code']['ppl']} | KL={fid['kl_mean']} "
            f"Top1={fid['top1_agree']}% Top5={fid['top5_agree']}%",
            flush=True,
        )

        tasks_out: Dict[str, dict] = {}
        if run_tasks:
            t_he = time.time()
            he = eval_humaneval(worker, tok, max_tokens=256, shard_idx=0, num_shards=1)
            he["elapsed_s"] = round(time.time() - t_he, 1)
            tasks_out["humaneval"] = he
            print(
                f"[235B {target}] HumanEval ({he['elapsed_s']}s): {he['passed']}/{he['n']} "
                f"({he['pass_at_1']}%, loops={he.get('loop_count', 0)})",
                flush=True,
            )

            t_gsm = time.time()
            gsm = eval_gsm8k_gen(worker, tok, limit=gsm8k_limit, max_tokens=224, shard_idx=0, num_shards=1)
            gsm["elapsed_s"] = round(time.time() - t_gsm, 1)
            tasks_out["gsm8k"] = gsm
            print(
                f"[235B {target}] GSM8K ({gsm['elapsed_s']}s): {gsm['correct']}/{gsm['n']} "
                f"({gsm['em']}%, loops={gsm.get('loop_count', 0)})",
                flush=True,
            )

            t_mp = time.time()
            mp = eval_mmlu_pro(worker, tok, limit=mmlu_limit, shard_idx=0, num_shards=1)
            mp["elapsed_s"] = round(time.time() - t_mp, 1)
            tasks_out["mmlu_pro"] = mp
            print(
                f"[235B {target}] MMLU-Pro ({mp['elapsed_s']}s): {mp['correct']}/{mp['n']} ({mp['acc']}%)",
                flush=True,
            )
    finally:
        worker.close()

    res = {
        "target": target,
        "label": display_label,
        "family": family,
        "hf_repo": hf_repo,
        "subdir": subdir,
        "file_gb": file_gb,
        "file_gib": file_gib,
        "total_bpw": total_bpw,
        "body_bpw": round(worker.body_bpw, 4),
        "kv": "f16",
        "backend": "llama.cpp-cuda-h200",
        "fidelity": fid,
        "tasks": tasks_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.function(volumes={CACHE_DIR: vol}, gpu="H200:2", memory=256 * 1024, timeout=7200)
def eval_competitor_235b_2gpu_cuda(
    target: str,
    run_tasks: bool = True,
    gsm8k_limit: int = 128,
    mmlu_limit: int = 300,
    chunks_per_domain: int = 4,
    force: bool = False,
) -> dict:
    return eval_competitor_235b_cuda.local(
        target,
        run_tasks=run_tasks,
        gsm8k_limit=gsm8k_limit,
        mmlu_limit=mmlu_limit,
        chunks_per_domain=chunks_per_domain,
        force=force,
    )


@app.local_entrypoint()
def main(
    model: str = "30b",
    targets: str = "MXFP4_MOE,Q4_K_M,Q3_K_M,UD-IQ3_XXS,UD-Q2_K_XL,Q2_K,UD-IQ1_S,IQ2_XXS",
    run_tasks: bool = True,
    force: bool = False,
):
    target_list = [t.strip() for t in targets.split(",") if t.strip()]
    if model == "235b":
        print(f"=== Launching parallel H200 CUDA 235B competitor rt_v1 eval for {target_list} ===", flush=True)
        handles = {
            t: (
                eval_competitor_235b_2gpu_cuda.spawn(t, run_tasks=run_tasks, force=force)
                if t == "Q4_K_M"
                else eval_competitor_235b_cuda.spawn(t, run_tasks=run_tasks, force=force)
            )
            for t in target_list
        }
        results = [handles[t].get() for t in target_list]
        out_path = REPO_ROOT / "docs" / "qwen3_235b_competitors_rt_v1.json"
        payload = {
            "model": "qwen3-235b-a22b-instruct-2507",
            "suite_version": SUITE_VERSION,
            "engine": "llama.cpp CUDA H200 (exact rt_v1 eval-worker protocol)",
            "results": results,
        }
    else:
        print(f"=== Launching parallel H100 CUDA competitor rt_v1 eval for {target_list} ===", flush=True)
        handles = {t: eval_competitor_30b_cuda.spawn(t, run_tasks=run_tasks, force=force) for t in target_list}
        results = [handles[t].get() for t in target_list]
        out_path = REPO_ROOT / "docs" / "qwen3_30b_competitors_rt_v1.json"
        payload = {
            "model": MODEL_KEY,
            "suite_version": SUITE_VERSION,
            "engine": "llama.cpp CUDA H100 (exact rt_v1 eval-worker protocol)",
            "results": results,
        }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        prev = json.loads(out_path.read_text())
        by_t = {r["target"]: r for r in prev.get("results", [])}
        for r in results:
            by_t[r["target"]] = r
        order = list(COMPETITORS_235B.keys()) if model == "235b" else list(COMPETITORS_30B.keys())
        payload["results"] = [by_t[t] for t in order if t in by_t]
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved competitor {model} rt_v1 eval results -> {out_path}", flush=True)

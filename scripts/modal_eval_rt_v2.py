#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Stage 1 Modal Orchestrator for Twindragon `rt_v2` Evaluation Suite:
  - EvalPlus HumanEval+ (164, chat-templated)
  - EvalPlus MBPP+      (378, chat-templated)
  - MATH-500            (500, CoT max_tokens=8192)
  - GPQA-Diamond        (198, CoT max_tokens=8192)
  - SimpleQA            (500 stratified factual recall)
  - RULER Long-Context  (4K / 8K / 16K x 36 probes = 108 probes)

Runs identically across:
  1. Twindragon real CUDA engine (`twindragon-runtime eval-worker --gpu --max-seq 17408`)
  2. llama.cpp real CUDA engine (`llama-eval-worker --gpu --max-seq 17408`)
  3. Exact BF16 reference (`vLLM` greedy temperature=0, `max_model_len=17408`)

Usage:
  uvx modal run --detach scripts/modal_eval_rt_v2.py --model 30b
  uvx modal run --detach scripts/modal_eval_rt_v2.py --model 235b
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import modal

APP_NAME = "twindragon-eval-rt-v2"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
SUITE_VERSION = "rt_v2"
MAX_SEQ_V2 = 17408  # Fits 16K RULER prompts + generation cleanly
REPO_ROOT = Path(__file__).resolve().parent.parent

# Finalized Twindragon checkpoints already cached on `/cache/fspr/`
TWINDRAGON_30B: Dict[str, str] = {
    "Td-24": "moe-f24-sat-unif8p-lr4e4-960",
    "Td-600": "moe-f600-sat-unif8p-960",
    "Td-h2": "moe-h2-ladder-unif8p-960",
    "Td-h23": "moe-h23-ladder-unif8p-960",
    "Td-h3": "moe-h3-ladder-unif8p-960",
}

TWINDRAGON_235B: Dict[str, str] = {
    "Td-24": "moe-f24-v2-ngd-unif8p",
    "Td-600": "moe-f600-v2-ngd-unif8p",
    "Td-h2": "moe-h2-v2-ngd-unif8p",
    "Td-h23": "moe-h23-v2-ngd-unif8p",
    "Td-h3": "moe-h3-mixed-bw-e2e-kl-a7",
}

COMPETITORS_30B: Dict[str, Tuple[str, str, str]] = {
    "Q4_K_M": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-Q4_K_M.gguf", "llamacpp"),
    "MXFP4_MOE": ("local", "Qwen3-30B-A3B-MXFP4_MOE.gguf", "mxfp4"),
    "UD-Q2_K_XL": ("unsloth/Qwen3-30B-A3B-GGUF", "Qwen3-30B-A3B-UD-Q2_K_XL.gguf", "unsloth"),
    "IQ2_XXS": ("bartowski/Qwen_Qwen3-30B-A3B-GGUF", "Qwen_Qwen3-30B-A3B-IQ2_XXS.gguf", "bartowski"),
}

COMPETITORS_235B: Dict[str, Tuple[str, str, str]] = {
    "Q4_K_M": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "Q4_K_M", "llamacpp"),
    "UD-Q2_K_XL": ("unsloth/Qwen3-235B-A22B-Instruct-2507-GGUF", "UD-Q2_K_XL", "unsloth"),
    "IQ2_XS": ("bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ2_XS", "bartowski"),
    "IQ1_M": ("bartowski/Qwen_Qwen3-235B-A22B-Instruct-2507-GGUF", "Qwen_Qwen3-235B-A22B-Instruct-2507-IQ1_M", "bartowski"),
}

# 1. Twindragon Rust+CUDA Image
twindragon_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential", "curl", "ca-certificates", "pkg-config")
    .pip_install(
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "sympy",
        "antlr4-python3-runtime==4.11.1",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
    )
    .run_commands("curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal")
    .env({
        "PATH": "/root/.cargo/bin:/usr/local/cuda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
        "LD_LIBRARY_PATH": "/usr/local/cuda/lib64",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_file(str(REPO_ROOT / "Cargo.toml"), remote_path="/workspace/twindragon/Cargo.toml", copy=True)
    .add_local_file(str(REPO_ROOT / "Cargo.lock"), remote_path="/workspace/twindragon/Cargo.lock", copy=True)
    .add_local_dir(str(REPO_ROOT / "crates"), remote_path="/workspace/twindragon/crates", copy=True)
    .add_local_dir(str(REPO_ROOT / "cuda"), remote_path="/workspace/twindragon/cuda", copy=True)
    .add_local_dir(str(REPO_ROOT / "metal"), remote_path="/workspace/twindragon/metal", copy=True)
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .run_commands(
        "cd /workspace/twindragon && TWINDRAGON_CUDA_ARCH=sm_90 cargo build --release -p twindragon-runtime && "
        "cp /workspace/twindragon/target/release/twindragon-runtime /usr/local/bin/twindragon-runtime",
    )
    .pip_install("jinja2")
)

# 2. llama.cpp Prebuilt CUDA Eval Image (zero 45-min CMake build!)
llama_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.12")
    .entrypoint([])
    .pip_install(
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "sympy",
        "antlr4-python3-runtime==4.11.1",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
        "hf_transfer>=0.1.8",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .pip_install("jinja2")
)

# 3. vLLM BF16 Reference Image
vllm_image = (
    modal.Image.from_registry("nvidia/cuda:12.8.0-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install("vllm", "datasets>=2.21.0", "transformers>=4.51.0", "numpy>=1.26.0", "sympy", "antlr4-python3-runtime==4.11.1")
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_LOGGING_LEVEL": "WARNING",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _summarize_tasks(tasks_dict: Dict[str, dict]) -> dict:
    s = {}
    for k, v in tasks_dict.items():
        if k in ("humaneval_plus", "mbpp_plus"):
            s[k] = {"pass_at_1": v["pass_at_1"], "passed": v["passed"], "n": v["n"], "loops": v.get("loop_count", 0)}
        elif k == "ruler_longctx":
            s[k] = {"acc": v["acc"], "by_length": v["by_length"], "by_subtask": v["by_subtask"]}
        else:
            s[k] = {"acc": v["acc"], "correct": v["correct"], "n": v["n"], "se": v.get("se")}
    return s


def _run_twindragon_worker(model_key: str, label: str, suffix: str, tasks: List[str], force: bool) -> dict:
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import TwindragonRuntimeWorker
    from twindragon_rt_v2 import make_worker_gen_fn, run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    fspr_path = f"{CACHE_DIR}/fspr/{model_key}-{suffix}.fspr"
    if not os.path.exists(fspr_path):
        raise FileNotFoundError(f"Missing checkpoint: {fspr_path}")

    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    cache_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key / f"td_{label}"

    t0 = time.time()
    print(f"[{model_key} {label}] Starting Twindragon CUDA eval-worker (max_seq={MAX_SEQ_V2})...", flush=True)
    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/twindragon-runtime",
        fspr_path,
        profile="bf16",
        kv="f16",
        max_seq=MAX_SEQ_V2,
        threads=16,
        gpu=True,
    )
    try:
        res_tasks = run_rt_v2_suite(
            lambda tname: make_worker_gen_fn(worker, progress_label=f"{model_key}/{label}/{tname}"),
            tok,
            cache_dir,
            tasks=tasks,
            force=force,
            commit_fn=vol.commit,
        )
    finally:
        worker.close()

    out = {
        "model": model_key,
        "id": label,
        "target": suffix,
        "family": "twindragon",
        "body_bpw": round(worker.body_bpw, 4),
        "body_mb": round(worker.body_mb, 1),
        "summary": _summarize_tasks(res_tasks),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cache_dir / "summary.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.function(image=twindragon_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=14400)
def eval_td_30b(label: str, suffix: str, tasks: List[str], force: bool = False) -> dict:
    return _run_twindragon_worker("qwen3-30b-a3b", label, suffix, tasks, force)


@app.function(image=twindragon_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=21600)
def eval_td_235b(label: str, suffix: str, tasks: List[str], force: bool = False) -> dict:
    return _run_twindragon_worker("qwen3-235b-a22b-instruct-2507", label, suffix, tasks, force)


def _run_llama_worker(model_key: str, comp_id: str, gguf_path: str, family: str, tasks: List[str], force: bool) -> dict:
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_rt_v2 import LlamaServerWorker, make_worker_gen_fn, run_rt_v2_suite

    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    cache_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key / f"comp_{comp_id}"

    t0 = time.time()
    print(f"[{model_key} {comp_id}] Starting llama-server CUDA (max_seq={MAX_SEQ_V2})...", flush=True)
    worker = LlamaServerWorker(
        gguf_path,
        tokenizer=tok,
        max_seq=MAX_SEQ_V2,
        threads=16,
    )
    try:
        res_tasks = run_rt_v2_suite(
            lambda tname: make_worker_gen_fn(worker, progress_label=f"{model_key}/{comp_id}/{tname}"),
            tok,
            cache_dir,
            tasks=tasks,
            force=force,
            commit_fn=vol.commit,
        )
    finally:
        worker.close()

    out = {
        "model": model_key,
        "id": comp_id,
        "target": comp_id,
        "family": family,
        "body_bpw": round(worker.body_bpw, 4),
        "body_mb": round(worker.body_mb, 1),
        "summary": _summarize_tasks(res_tasks),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cache_dir / "summary.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.function(image=llama_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=14400)
def eval_comp_30b(comp_id: str, tasks: List[str], force: bool = False) -> dict:
    from huggingface_hub import hf_hub_download

    try:
        vol.reload()
    except Exception:
        pass
    hf_repo, filename, family = COMPETITORS_30B[comp_id]
    gguf_dir = Path(CACHE_DIR) / "gguf" / "qwen3-30b-a3b"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    gguf_path = gguf_dir / filename
    if not gguf_path.exists():
        dl = hf_hub_download(repo_id=hf_repo, filename=filename, local_dir=str(gguf_dir), local_dir_use_symlinks=False)
        gguf_path = Path(dl)
        vol.commit()
    return _run_llama_worker("qwen3-30b-a3b", comp_id, str(gguf_path), family, tasks, force)


def _eval_comp_235b_impl(comp_id: str, tasks: List[str], force: bool = False) -> dict:
    from huggingface_hub import snapshot_download

    try:
        vol.reload()
    except Exception:
        pass
    hf_repo, subdir, family = COMPETITORS_235B[comp_id]
    tmp_dir = Path(f"/tmp/gguf_235b_{comp_id}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=hf_repo, allow_patterns=[f"{subdir}/*.gguf"], local_dir=str(tmp_dir))
    shards = sorted((tmp_dir / subdir).glob("*.gguf"))
    if not shards:
        raise FileNotFoundError(f"No shards in {tmp_dir / subdir}")
    return _run_llama_worker("qwen3-235b-a22b-instruct-2507", comp_id, str(shards[0]), family, tasks, force)


@app.function(image=llama_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=21600)
def eval_comp_235b(comp_id: str, tasks: List[str], force: bool = False) -> dict:
    return _eval_comp_235b_impl(comp_id, tasks, force)


@app.function(image=llama_image, volumes={CACHE_DIR: vol}, gpu="H200:2", memory=256 * 1024, timeout=21600)
def eval_comp_235b_2gpu(comp_id: str, tasks: List[str], force: bool = False) -> dict:
    return _eval_comp_235b_impl(comp_id, tasks, force)


def _run_bf16_vllm_impl(model_key: str, tp: int, tasks: List[str], force: bool) -> dict:
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_rt_v2 import run_rt_v2_suite

    try:
        vol.reload()
    except Exception:
        pass

    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    cache_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / model_key / "bf16_ref"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    t0 = time.time()
    print(f"[{model_key} BF16 vLLM] Loading {hf_dir} (TP={tp}, max_model_len={MAX_SEQ_V2})...", flush=True)
    llm = LLM(
        model=hf_dir,
        dtype="bfloat16",
        tensor_parallel_size=tp,
        max_model_len=MAX_SEQ_V2,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.92,
    )

    def make_vllm_gen(tname: str):
        def _gen_batch(prompt_ids_list, max_tokens, eos_ids):
            t_s = time.time()
            reqs = [{"prompt_token_ids": pids} for pids in prompt_ids_list]
            outs = llm.generate(reqs, SamplingParams(temperature=0.0, max_tokens=max_tokens, stop_token_ids=eos_ids))
            tot_ms = (time.time() - t_s) * 1000.0
            per_ms = tot_ms / max(len(outs), 1)
            res = []
            for o in outs:
                gids = list(o.outputs[0].token_ids)
                if gids and gids[-1] in eos_ids:
                    gids = gids[:-1]
                res.append((gids, per_ms * 0.25, per_ms * 0.75))
            return res
        return _gen_batch

    res_tasks = run_rt_v2_suite(make_vllm_gen, tok, cache_dir, tasks=tasks, force=force, commit_fn=vol.commit)
    out = {
        "model": model_key,
        "id": "BF16",
        "target": "bf16",
        "family": "bf16",
        "body_bpw": 16.0,
        "summary": _summarize_tasks(res_tasks),
        "elapsed_s": round(time.time() - t0, 1),
    }
    (cache_dir / "summary.json").write_text(json.dumps(out, indent=2))
    vol.commit()
    return out


@app.function(image=vllm_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=7200)
def eval_bf16_30b(tasks: List[str], force: bool = False) -> dict:
    return _run_bf16_vllm_impl("qwen3-30b-a3b", tp=1, tasks=tasks, force=force)


@app.function(image=vllm_image, volumes={CACHE_DIR: vol}, gpu="H200:4", memory=256 * 1024, timeout=7200)
def eval_bf16_235b(tasks: List[str], force: bool = False) -> dict:
    return _run_bf16_vllm_impl("qwen3-235b-a22b-instruct-2507", tp=4, tasks=tasks, force=force)


@app.local_entrypoint()
def main(
    model: str = "30b",
    tasks: str = "humaneval_plus,mbpp_plus,math500,gpqa_diamond,simpleqa,ruler_longctx",
    include_bf16: bool = True,
    include_td: bool = True,
    include_comp: bool = True,
    td_only: str = "",
    comp_only: str = "",
    custom_td: str = "",
    force: bool = False,
):
    task_list = [t.strip() for t in tasks.split(",") if t.strip()]
    handles = []

    if model == "30b":
        model_key = "qwen3-30b-a3b"
        if custom_td:
            for spec in custom_td.split(","):
                if ":" in spec:
                    lbl, suf = spec.split(":", 1)
                    handles.append((lbl.strip(), eval_td_30b.spawn(lbl.strip(), suf.strip(), task_list, force=force)))
        else:
            if include_bf16:
                handles.append(("BF16", eval_bf16_30b.spawn(task_list, force=force)))
            if include_td:
                sel = [x.strip() for x in td_only.split(",") if x.strip()] if td_only else list(TWINDRAGON_30B.keys())
                for lbl in sel:
                    handles.append((lbl, eval_td_30b.spawn(lbl, TWINDRAGON_30B[lbl], task_list, force=force)))
            if include_comp:
                sel = [x.strip() for x in comp_only.split(",") if x.strip()] if comp_only else list(COMPETITORS_30B.keys())
                for cid in sel:
                    handles.append((cid, eval_comp_30b.spawn(cid, task_list, force=force)))
        out_path = REPO_ROOT / "docs" / "qwen3_30b_rt_v2.json"
    elif model == "235b":
        model_key = "qwen3-235b-a22b-instruct-2507"
        if include_bf16:
            handles.append(("BF16", eval_bf16_235b.spawn(task_list, force=force)))
        if include_td:
            sel = [x.strip() for x in td_only.split(",") if x.strip()] if td_only else list(TWINDRAGON_235B.keys())
            for lbl in sel:
                handles.append((lbl, eval_td_235b.spawn(lbl, TWINDRAGON_235B[lbl], task_list, force=force)))
        if include_comp:
            sel = [x.strip() for x in comp_only.split(",") if x.strip()] if comp_only else list(COMPETITORS_235B.keys())
            for cid in sel:
                fn = eval_comp_235b_2gpu if cid == "Q4_K_M" else eval_comp_235b
                handles.append((cid, fn.spawn(cid, task_list, force=force)))
        out_path = REPO_ROOT / "docs" / "qwen3_235b_rt_v2.json"
    else:
        raise ValueError(f"Unknown model={model!r}; expected '30b' or '235b'")

    print(f"=== Spawned {len(handles)} parallel Modal rt_v2 jobs for {model_key}: {[h[0] for h in handles]} ===", flush=True)
    results = []
    failed = []
    for name, h in handles:
        try:
            r = h.get()
            results.append(r)
            print(f"=== FINISHED {model_key} {name} ({r.get('elapsed_s')}s) -> {json.dumps(r['summary'])} ===", flush=True)
        except Exception as e:
            failed.append((name, str(e)))
            print(f"!!! FAILED {model_key} {name}: {e}", flush=True)

    # Merge into local JSON
    prev_by_id = {}
    if out_path.exists():
        try:
            for item in json.loads(out_path.read_text()).get("results", []):
                prev_by_id[item["id"]] = item
        except Exception:
            pass
    for r in results:
        rid = r["id"]
        if rid in prev_by_id and isinstance(prev_by_id[rid].get("summary"), dict):
            merged_summary = dict(prev_by_id[rid]["summary"])
            merged_summary.update(r.get("summary", {}))
            r_merged = dict(prev_by_id[rid])
            r_merged.update(r)
            r_merged["summary"] = merged_summary
            prev_by_id[rid] = r_merged
        else:
            prev_by_id[rid] = r
    payload = {
        "model": model_key,
        "suite_version": SUITE_VERSION,
        "tasks": task_list,
        "results": list(prev_by_id.values()),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved {model_key} rt_v2 results -> {out_path}", flush=True)

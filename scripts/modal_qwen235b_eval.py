#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Real-Engine CUDA Evaluation Suite for `Qwen/Qwen3-235B-A22B-Instruct-2507` on Modal H200-141GB!

Compiles the ACTUAL Rust+CUDA `twindragon-runtime` binary (`eval-worker --gpu`) and runs:
  1. 4-domain held-out PPL + exact KL/Top-1/Top-5 vs the cached BF16 reference probes
     (WikiText-2, C4 val, GSM8K text, MBPP code)
  2. Execution-verified coding (`HumanEval`, 164 problems)
  3. Generative 3-shot CoT math (`GSM8K`, 128 problems)
  4. Hard 10-choice reasoning (`MMLU-Pro`, 300 questions, GPU KV-prefix cached!)

Both `moe-h23` (~81 GB) and `moe-h3` (~95 GB) fit completely inside a single H200-141GB GPU!

Usage:
  uvx modal run --detach scripts/modal_qwen235b_eval.py \
    --targets moe-h23-mixed-blockwise-a7,moe-h23-mixed-bw-e2e-kl-a7,moe-h3-mixed-blockwise-a7,moe-h3-mixed-bw-e2e-kl-a7
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List

import modal

APP_NAME = "twindragon-qwen235b-eval"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MODEL_KEY = "qwen3-235b-a22b-instruct-2507"
SUITE_VERSION = "rt_v1"
REPO_ROOT = Path(__file__).resolve().parent.parent

cuda_eval_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.6.3-devel-ubuntu22.04",
        add_python="3.12",
    )
    .apt_install("build-essential", "curl", "ca-certificates", "pkg-config")
    .pip_install(
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
    )
    .run_commands(
        "curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal",
    )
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
)

app = modal.App(APP_NAME, image=cuda_eval_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={CACHE_DIR: vol}, gpu="H200", memory=192 * 1024, timeout=14400)
def eval_235b_target_cuda(
    target: str,
    run_tasks: bool = True,
    humaneval_limit: int = 164,
    gsm8k_limit: int = 128,
    mmlu_limit: int = 300,
    chunks_per_domain: int = 4,
    force: bool = False,
) -> dict:
    """Run full real-engine CUDA evaluation for one 235B `.fspr` checkpoint on 1x H200-141GB."""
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

    try:
        vol.reload()
    except Exception:
        pass

    out_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / target / "kv_f16"
    res_file = out_dir / "full_cuda_eval.json"
    if (not force) and res_file.exists():
        cached = json.loads(res_file.read_text())
        print(f"[cache hit] {target} -> PPL={cached['fidelity']['overall_ppl']} KL={cached['fidelity']['kl_mean']}", flush=True)
        return cached

    fspr_path = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{target}.fspr"
    if not os.path.exists(fspr_path):
        raise FileNotFoundError(f"Missing .fspr checkpoint: {fspr_path}")

    ref_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / f"bf16_ref_kv_f16_c{chunks_per_domain}"
    if not (ref_dir / "wikitext2_00.bin").exists():
        raise FileNotFoundError(f"Missing BF16 ref probes in {ref_dir}; run Stage 0 first")

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    chunks = build_multidomain_probe_chunks(
        tok, wikitext_path=wt_path if os.path.exists(wt_path) else None,
        chunks_per_domain=chunks_per_domain, ctx=512,
    )

    t0 = time.time()
    print(f"[{target}] Starting real-engine CUDA eval-worker on H200-141GB...", flush=True)
    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/twindragon-runtime",
        fspr_path,
        profile="bf16",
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
        fid["body_bpw"] = worker.body_bpw
        fid["body_mb"] = worker.body_mb
        fid["kv"] = "f16"
        fid["elapsed_s"] = round(time.time() - t_fid, 1)
        print(
            f"[{target}] REAL CUDA Fidelity ({fid['elapsed_s']}s): "
            f"overall PPL={fid['overall_ppl']} WT2={fid['per_domain']['wikitext2']['ppl']} "
            f"C4={fid['per_domain']['c4_val']['ppl']} GSM={fid['per_domain']['gsm8k_text']['ppl']} "
            f"Code={fid['per_domain']['mbpp_code']['ppl']} | KL={fid['kl_mean']:.5f} "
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
                f"({he['pass_at_1']}%, dec={he['decode_tok_s']} tok/s)",
                flush=True,
            )

            t_gsm = time.time()
            gsm = eval_gsm8k_gen(worker, tok, limit=gsm8k_limit, max_tokens=224, shard_idx=0, num_shards=1)
            gsm["elapsed_s"] = round(time.time() - t_gsm, 1)
            tasks_out["gsm8k"] = gsm
            print(
                f"[{target}] GSM8K ({gsm['elapsed_s']}s): {gsm['correct']}/{gsm['n']} "
                f"({gsm['em']}%, dec={gsm['decode_tok_s']} tok/s)",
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
        "kv": "f16",
        "backend": "twindragon-runtime-cuda-h200",
        "fidelity": fid,
        "tasks": tasks_out,
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.local_entrypoint()
def main(
    targets: str = "moe-h23-mixed-blockwise-a7,moe-h23-mixed-bw-e2e-kl-a7,moe-h3-mixed-blockwise-a7,moe-h3-mixed-bw-e2e-kl-a7",
    run_tasks: bool = True,
    force: bool = False,
    out_name: str = f"qwen3_235b_real_runtime_eval_{SUITE_VERSION}.json",
):
    target_list = [t.strip() for t in targets.split(",") if t.strip()]
    print(f"=== Launching parallel H200 CUDA real-engine eval for {target_list} ===", flush=True)
    handles = {t: eval_235b_target_cuda.spawn(t, run_tasks=run_tasks, force=force) for t in target_list}
    results = [handles[t].get() for t in target_list]

    out_path = REPO_ROOT / "docs" / out_name
    out_path.parent.mkdir(parents=True, exist_ok=True)
    merged: Dict[str, dict] = {}
    if out_path.exists():
        try:
            for r in json.loads(out_path.read_text()).get("results", []):
                if "target" in r:
                    merged[r["target"]] = r
        except Exception:
            pass
    for r in results:
        merged[r["target"]] = r
    payload = {
        "model": MODEL_KEY,
        "suite_version": SUITE_VERSION,
        "engine": "twindragon-runtime eval-worker --gpu (CUDA H200)",
        "results": list(merged.values()),
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"Saved real-engine 235B eval results -> {out_path}", flush=True)

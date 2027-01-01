#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Targeted verification controls for external review items 2, 5, and 8:
  1. Item 2 (SimpleQA Hessian-only vs E2E-KL ablation):
     Score SimpleQA (n=500) on pre-distillation Hessian-only (blockwise) Td-h23
     checkpoints for Llama-3.3-70B-Instruct and Qwen3-235B-A22B-Instruct-2507.
  2. Item 8 (BF16 GGUF cross-engine KL control):
     Convert cached Qwen3-30B-A3B BF16 HF weights to a BF16 GGUF and evaluate
     4-domain KL via llama-eval-worker against the cached Twindragon BF16 probe.
  3. Item 5 (Meta-Llama-3-8B clean GGUF perplexity check):
     Convert NousResearch/Meta-Llama-3-8B to GGUF (Q4_K_M, Q3_K_M) using current
     llama.cpp (with fixed Llama-3 BPE pre-tokenizer) and measure both strided
     and non-overlapping ctx=4096 WikiText-2 PPL.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict

import modal

APP_NAME = "twindragon-review-controls"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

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

llama_control_image = (
    modal.Image.from_registry("ghcr.io/ggml-org/llama.cpp:full-cuda", add_python="3.12")
    .entrypoint([])
    .apt_install("g++", "git", "ca-certificates")
    .pip_install(
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
        "huggingface_hub>=0.25.0",
        "gguf",
        "torch",
        "safetensors",
    )
    .add_local_file(
        str(REPO_ROOT / "scripts" / "llama_eval_worker.cpp"),
        remote_path="/opt/llama_eval_worker.cpp",
        copy=True,
    )
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
    .run_commands(
        "set -e; "
        "VER_HASH=$(/app/llama-quantize --version 2>&1 | grep -oE '\\([0-9a-f]{7,}\\)' | tr -d '()' | head -n1 || true); "
        "echo \"Detected llama.cpp commit: $VER_HASH\"; "
        "git clone --filter=blob:none https://github.com/ggml-org/llama.cpp /opt/llama.cpp; "
        "if [ -n \"$VER_HASH\" ]; then git -C /opt/llama.cpp checkout \"$VER_HASH\" || true; fi; "
        "g++ -O3 -std=c++17 /opt/llama_eval_worker.cpp "
        "-I/opt/llama.cpp/include -I/opt/llama.cpp/ggml/include "
        "-L/app -Wl,-rpath,/app -Wl,--allow-shlib-undefined "
        "-lllama -lggml -lpthread -o /usr/local/bin/llama-eval-worker",
    )
    .env({
        "LD_LIBRARY_PATH": "/app:/usr/local/cuda/lib64",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
)

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(image=twindragon_image, volumes={CACHE_DIR: vol}, gpu="H200", memory=128 * 1024, timeout=3600)
def eval_hessian_only_simpleqa(model_key: str, fspr_name: str, label: str) -> dict:
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import TwindragonRuntimeWorker
    from twindragon_rt_v2 import eval_simpleqa, make_worker_gen_fn

    fspr_path = f"{CACHE_DIR}/fspr/{fspr_name}"
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    assert os.path.exists(fspr_path), f"Missing {fspr_path}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    t0 = time.time()
    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/twindragon-runtime",
        fspr_path,
        profile="bf16",
        kv="f16",
        max_seq=4096,
        threads=16,
        gpu=True,
    )
    try:
        gen_batch = make_worker_gen_fn(worker)
        res = eval_simpleqa(gen_batch, tok, limit=500, max_tokens=64)
    finally:
        worker.close()
    return {
        "label": label,
        "model_key": model_key,
        "checkpoint": fspr_name,
        "acc": res["acc"],
        "correct": res["correct"],
        "n": res["n"],
        "se": res.get("se"),
        "elapsed_s": round(time.time() - t0, 1),
    }


@app.function(image=llama_control_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=128 * 1024, timeout=3600)
def eval_bf16_gguf_kl_control() -> dict:
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import (
        TwindragonRuntimeWorker,
        build_multidomain_probe_chunks,
        eval_multidomain_fidelity,
    )

    hf_dir = f"{CACHE_DIR}/hf/qwen3-30b-a3b"
    ref_dir = Path(CACHE_DIR) / "eval_rt_v1" / "qwen3-30b-a3b" / "bf16_ref_kv_f16_c4"
    assert (ref_dir / "wikitext2_00.bin").exists(), f"Missing BF16 ref probes in {ref_dir}"
    gguf_path = "/tmp/qwen3-30b-a3b-bf16.gguf"

    t0 = time.time()
    print("[BF16 GGUF] Converting HF Qwen3-30B-A3B -> BF16 GGUF...", flush=True)
    subprocess.run(
        ["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", hf_dir, "--outtype", "bf16", "--outfile", gguf_path],
        check=True,
    )
    size_gib = os.path.getsize(gguf_path) / (1024 ** 3)
    print(f"[BF16 GGUF] Converted ({size_gib:.2f} GiB) in {time.time() - t0:.1f}s", flush=True)

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    chunks_by_dom = build_multidomain_probe_chunks(
        tok,
        wikitext_path=wt_path if os.path.exists(wt_path) else None,
        chunks_per_domain=4,
        ctx=512,
    )

    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/llama-eval-worker",
        gguf_path,
        profile="gguf",
        kv="f16",
        max_seq=2048,
        threads=8,
        gpu=True,
    )
    try:
        fid = eval_multidomain_fidelity(
            worker,
            chunks_by_dom,
            ref_dir=ref_dir,
            kl_out_dir=None,
            is_bf16_ref=False,
            topk=128,
        )
    finally:
        worker.close()

    return {
        "model": "qwen3-30b-a3b",
        "control": "llama.cpp BF16 GGUF vs Twindragon BF16 probe",
        "size_gib": round(size_gib, 3),
        "fidelity": fid,
        "elapsed_s": round(time.time() - t0, 1),
    }


@app.function(image=llama_control_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=3600)
def eval_llama3_8b_clean_gguf() -> dict:
    import math
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import TwindragonRuntimeWorker

    t0 = time.time()
    hf_dir = "/tmp/meta-llama-3-8b"
    snapshot_download("NousResearch/Meta-Llama-3-8B", local_dir=hf_dir)
    f16_gguf = "/tmp/llama3-8b-f16.gguf"
    subprocess.run(
        ["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", hf_dir, "--outtype", "f16", "--outfile", f16_gguf],
        check=True,
    )
    # Prepare WikiText-2 raw test file for llama-perplexity and exact token ids for non-overlapping ctx=4096
    wt2_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    if not os.path.exists(wt2_path):
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
        wt2_path = "/tmp/wiki.test.raw"
        Path(wt2_path).write_text(text, encoding="utf-8")
    else:
        text = Path(wt2_path).read_text(encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    all_ids = tok.encode(text, add_special_tokens=False)
    bos = tok.bos_token_id
    ctx = 4096
    n_chunks = len(all_ids) // ctx

    results: Dict[str, dict] = {}
    for qname, qtype in [("F16", None), ("Q4_K_M", "Q4_K_M"), ("Q3_K_M", "Q3_K_M")]:
        gpath = f16_gguf if qtype is None else f"/tmp/llama3-8b-{qtype}.gguf"
        if qtype is not None:
            subprocess.run(["/app/llama-quantize", f16_gguf, gpath, qtype], check=True)
        size_gib = os.path.getsize(gpath) / (1024 ** 3)

        # 1. Exact non-overlapping ctx=4096 via llama-eval-worker LOGLIK
        worker = TwindragonRuntimeWorker(
            "/usr/local/bin/llama-eval-worker",
            gpath,
            profile="gguf",
            kv="f16",
            max_seq=ctx + 16,
            threads=16,
            gpu=True,
        )
        total_nll = 0.0
        total_toks = 0
        try:
            for ci in range(n_chunks):
                chunk = all_ids[ci * ctx : (ci + 1) * ctx]
                tot_lp, _ = worker.loglik(chunk[:1], chunk[1:])
                total_nll += -float(tot_lp)
                total_toks += len(chunk) - 1
        finally:
            worker.close()
        nonov_ppl = math.exp(total_nll / max(1, total_toks))

        # 2. Strided llama-perplexity (ctx=4096)
        p_out = subprocess.check_output(
            [
                "/app/llama-perplexity",
                "-m", gpath, "-f", wt2_path, "-c", "4096", "-ngl", "99",
            ],
            stderr=subprocess.STDOUT,
            text=True,
        )
        strided_ppl = None
        for line in reversed(p_out.splitlines()):
            if "Final estimate: PPL =" in line:
                strided_ppl = float(line.split("PPL =")[1].strip().split()[0])
                break

        results[qname] = {
            "size_gib": round(size_gib, 3),
            "wt2_ctx4096_nonoverlap_ppl": round(nonov_ppl, 4),
            "wt2_ctx4096_nonoverlap_tokens": total_toks,
            "wt2_ctx4096_strided_ppl": strided_ppl,
        }
        print(f"[Llama-3-8B {qname}] {results[qname]}", flush=True)

    return {"model": "NousResearch/Meta-Llama-3-8B", "results": results, "elapsed_s": round(time.time() - t0, 1)}


@app.function(image=twindragon_image, cpu=8.0, memory=16 * 1024, timeout=900)
def run_x86_workspace_tests() -> dict:
    """Run full `cargo test --release --workspace` on a CPU-only x86_64 host (AVX-512 if present)."""
    t0 = time.time()
    cpu_flags = ""
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("flags"):
                cpu_flags = line.split(":", 1)[1].strip()
                break
    except Exception:
        pass
    p = subprocess.run(
        ["cargo", "test", "--release", "--workspace"],
        cwd="/workspace/twindragon",
        capture_output=True,
        text=True,
    )
    return {
        "returncode": p.returncode,
        "has_avx512vnni": "avx512_vnni" in cpu_flags.split(),
        "has_avx512bw": "avx512bw" in cpu_flags.split(),
        "has_avx2": "avx2" in cpu_flags.split(),
        "elapsed_s": round(time.time() - t0, 1),
        "stdout_tail": p.stdout[-4000:],
        "stderr_tail": p.stderr[-2000:],
    }


@app.function(image=llama_control_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=3600)
def eval_dense_gguf_clean(hf_repo: str) -> dict:
    import math
    from datasets import load_dataset
    from huggingface_hub import snapshot_download
    from transformers import AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import TwindragonRuntimeWorker

    t0 = time.time()
    slug = hf_repo.split("/")[-1].lower()
    hf_dir = f"/tmp/{slug}"
    snapshot_download(hf_repo, local_dir=hf_dir)
    f16_gguf = f"/tmp/{slug}-f16.gguf"
    subprocess.run(
        ["python3", "/opt/llama.cpp/convert_hf_to_gguf.py", hf_dir, "--outtype", "f16", "--outfile", f16_gguf],
        check=True,
    )
    wt2_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    if not os.path.exists(wt2_path):
        ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        text = "\n\n".join(ds["text"])
        wt2_path = "/tmp/wiki.test.raw"
        Path(wt2_path).write_text(text, encoding="utf-8")
    else:
        text = Path(wt2_path).read_text(encoding="utf-8")

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    all_ids = tok.encode(text, add_special_tokens=False)
    ctx = 4096
    n_chunks = len(all_ids) // ctx

    results: Dict[str, dict] = {}
    for qname, qtype in [("F16", None), ("Q4_K_M", "Q4_K_M"), ("Q3_K_M", "Q3_K_M")]:
        gpath = f16_gguf if qtype is None else f"/tmp/{slug}-{qtype}.gguf"
        if qtype is not None:
            subprocess.run(["/app/llama-quantize", f16_gguf, gpath, qtype], check=True)
        size_gib = os.path.getsize(gpath) / (1024 ** 3)

        worker = TwindragonRuntimeWorker(
            "/usr/local/bin/llama-eval-worker",
            gpath,
            profile="gguf",
            kv="f16",
            max_seq=ctx + 16,
            threads=16,
            gpu=True,
        )
        total_nll = 0.0
        total_toks = 0
        try:
            for ci in range(n_chunks):
                chunk = all_ids[ci * ctx : (ci + 1) * ctx]
                tot_lp, _ = worker.loglik(chunk[:1], chunk[1:])
                total_nll += -float(tot_lp)
                total_toks += len(chunk) - 1
        finally:
            worker.close()
        nonov_ppl = math.exp(total_nll / max(1, total_toks))

        p_out = subprocess.check_output(
            ["/app/llama-perplexity", "-m", gpath, "-f", wt2_path, "-c", "4096", "-ngl", "99"],
            stderr=subprocess.STDOUT,
            text=True,
        )
        strided_ppl = None
        for line in reversed(p_out.splitlines()):
            if "Final estimate: PPL =" in line:
                strided_ppl = float(line.split("PPL =")[1].strip().split()[0])
                break

        results[qname] = {
            "size_gib": round(size_gib, 3),
            "wt2_ctx4096_nonoverlap_ppl": round(nonov_ppl, 4),
            "wt2_ctx4096_nonoverlap_tokens": total_toks,
            "wt2_ctx4096_strided_ppl": strided_ppl,
        }
        print(f"[{hf_repo} {qname}] {results[qname]}", flush=True)

    return {"model": hf_repo, "results": results, "elapsed_s": round(time.time() - t0, 1)}


@app.local_entrypoint()
def main(mode: str = "all"):
    if mode == "x86_test":
        res = run_x86_workspace_tests.remote()
        out_path = REPO_ROOT / "docs" / "review_controls_ae3dd83.json"
        out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        out["x86_cpu_workspace_tests"] = res
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(res, indent=2))
        return
    if mode == "followup":
        f_x86 = run_x86_workspace_tests.spawn()
        f_l2 = eval_dense_gguf_clean.spawn("NousResearch/Llama-2-7b-hf")
        f_l31 = eval_dense_gguf_clean.spawn("unsloth/Meta-Llama-3.1-8B-Instruct")
        out_path = REPO_ROOT / "docs" / "review_controls_ae3dd83.json"
        out = json.loads(out_path.read_text(encoding="utf-8")) if out_path.exists() else {}
        for key, fut in [
            ("x86_cpu_workspace_tests", f_x86),
            ("llama2_7b_clean_gguf", f_l2),
            ("llama31_8b_inst_clean_gguf", f_l31),
        ]:
            try:
                out[key] = fut.get()
            except Exception as e:
                out[key] = {"error": repr(e)}
                print(f"[ERROR] {key}: {e!r}", flush=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(f"Updated {out_path}")
        print(json.dumps({k: out[k] for k in ["x86_cpu_workspace_tests", "llama2_7b_clean_gguf", "llama31_8b_inst_clean_gguf"]}, indent=2))
        return
    f_70b = eval_hessian_only_simpleqa.spawn(
        "llama-3.3-70b-instruct",
        "llama-3.3-70b-instruct-Td-h23-v2-ngd-blockwise.fspr",
        "Llama-3.3-70B Td-h23 (Hessian-only blockwise)",
    )
    f_235b = eval_hessian_only_simpleqa.spawn(
        "qwen3-235b-a22b-instruct-2507",
        "qwen3-235b-a22b-instruct-2507-moe-h23-v2-ngd-blockwise.fspr",
        "Qwen3-235B Td-h23 (Hessian-only blockwise)",
    )
    f_bf16 = eval_bf16_gguf_kl_control.spawn()
    f_l3 = eval_llama3_8b_clean_gguf.spawn()

    out = {}
    for key, fut in [
        ("simpleqa_hessian_only_70b", f_70b),
        ("simpleqa_hessian_only_235b", f_235b),
        ("bf16_gguf_kl_control_30b", f_bf16),
        ("llama3_8b_clean_gguf", f_l3),
    ]:
        try:
            out[key] = fut.get()
        except Exception as e:
            out[key] = {"error": repr(e)}
            print(f"[ERROR] {key}: {e!r}", flush=True)
    out_path = REPO_ROOT / "docs" / "review_controls_ae3dd83.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(out, indent=2))

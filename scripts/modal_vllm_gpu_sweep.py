#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Multi-GPU vLLM Baseline Sweep across all 5 GPU hardware tiers (L4, L40S, A100-80GB, H100, H200).

Benchmarks vLLM (BF16, FP8, W4A16-Marlin, MXFP4) across:
  - OLMoE-1B-7B (BF16 on all 5 GPUs)
  - Qwen3-30B-A3B (BF16 on A100/H100/H200; FP8 on L40S/A100/H100/H200; W4A16 & MXFP4 on all 5 GPUs)
  - Qwen3-235B-A22B-Instruct-2507 (W4A16 AWQ-Marlin, W4A16 compressed-tensors, MXFP4 on 1x H200;
    BF16/FP8 OOM on 1x H200 and all 235B vLLM configs OOM on <=80 GB GPUs)

Each model runs in an isolated child process so GPU VRAM and EngineCore state tear down 100% cleanly
between runs, and HF cache in /tmp/hf_home is wiped after each model to stay within container disk.

Usage:
  uvx modal run scripts/modal_vllm_gpu_sweep.py
  uvx modal run scripts/modal_vllm_gpu_sweep.py --out-json docs/vllm_gpu_sweep.json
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

APP_NAME = "twindragon-vllm-gpu-sweep"
VOLUME_NAME = "feldspar-moe-cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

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
PROMPT_512 = " ".join([f"Part {i}: {PROMPT_128}" for i in range(1, 5)])
PROMPT_2048 = " ".join([f"Section {i}: {PROMPT_128}" for i in range(1, 16)])

# Isolated single-model runner script executed in a fresh Python subprocess per model.
CHILD_RUNNER = r'''
import json, os, statistics, subprocess, sys, time
import torch
import vllm
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

spec = json.loads(sys.argv[1])
prompts_cfg = json.loads(sys.argv[2])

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
        # Check safetensors actually exist in the cached dir
        if any(f.endswith(".safetensors") for f in os.listdir(cand)):
            model_path = cand
            break

kwargs = dict(
    model=model_path,
    tensor_parallel_size=1,
    max_model_len=spec.get("max_model_len", 4096),
    gpu_memory_utilization=spec.get("gpu_mem_util", 0.90),
    max_num_seqs=spec.get("max_num_seqs", 32),
    trust_remote_code=True,
    enable_prefix_caching=False,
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
def build_ids(text, target_len):
    ids = tok.encode(text, add_special_tokens=True)
    while len(ids) < target_len:
        ids = ids + tok.encode(prompts_cfg["p128"], add_special_tokens=False)
    return ids[:target_len]

ids_128 = build_ids(prompts_cfg["p128"], 128)
ids_512 = build_ids(prompts_cfg["p512"], 512)
ids_2048 = build_ids(prompts_cfg["p2048"], 2048)

def run_gen(prompts, max_tokens):
    sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, ignore_eos=True)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    outs = llm.generate(prompts, sp, use_tqdm=False)
    torch.cuda.synchronize()
    return time.perf_counter() - t0, outs

# Warmup (CUDA graphs + Triton/Marlin JIT)
run_gen([TokensPrompt(prompt_token_ids=ids_128)], 16)
run_gen([TokensPrompt(prompt_token_ids=ids_512)], 4)
run_gen([TokensPrompt(prompt_token_ids=ids_2048)], 4)

def bench_b1(ids, n_tok, n_pp=5, n_tg=4):
    t1s = [run_gen([TokensPrompt(prompt_token_ids=ids)], 1)[0] for _ in range(n_pp)]
    t65s = []
    txt = ""
    for _ in range(n_tg):
        dt, outs = run_gen([TokensPrompt(prompt_token_ids=ids)], 65)
        t65s.append(dt)
        if not txt:
            txt = outs[0].outputs[0].text[:160].strip()
    med_pp = statistics.median(t1s)
    med_65 = statistics.median(t65s)
    pure_tg64 = max(med_65 - med_pp, 1e-6)
    return {
        "pp_tps": round(n_tok / med_pp, 1),
        "pp_ms": round(med_pp * 1e3, 2),
        "tg64_tps": round(64.0 / pure_tg64, 1),
        "tg64_ms_per_tok": round((pure_tg64 / 64.0) * 1e3, 2),
    }, txt

r128, sample_text = bench_b1(ids_128, 128, n_pp=5, n_tg=5)
r512, _ = bench_b1(ids_512, 512, n_pp=5, n_tg=4)
r2048, _ = bench_b1(ids_2048, 2048, n_pp=4, n_tg=3)

batched = {}
if spec.get("run_batched", True):
    for bsz in spec.get("batch_sizes", [8, 16, 32]):
        try:
            ps = [TokensPrompt(prompt_token_ids=ids_128)] * bsz
            run_gen(ps, 4)
            t1 = statistics.median([run_gen(ps, 1)[0] for _ in range(3)])
            t65 = statistics.median([run_gen(ps, 65)[0] for _ in range(3)])
            dt_dec = max(t65 - t1, 1e-6)
            batched[f"b{bsz}"] = {
                "prefill_agg_tps": round((bsz * 128) / t1, 1),
                "decode_agg_tps": round((bsz * 64) / dt_dec, 1),
                "decode_per_req_tps": round(64.0 / dt_dec, 1),
            }
        except Exception as e:
            batched[f"b{bsz}"] = {"error": str(e)[:200]}

res = {
    "model": spec["model"],
    "precision": spec["precision"],
    "label": spec["label"],
    "repo_id": spec["repo_id"],
    "loaded_from": model_path,
    "size_gib": spec.get("size_gib"),
    "vllm_version": getattr(vllm, "__version__", "unknown"),
    "ok": True,
    "load_s": load_s,
    "vram_used_gib": vram_gib,
    "pp128": r128,
    "pp512": r512,
    "pp2048": r2048,
    "batched": batched,
    "sample_text": sample_text,
}
print("RESULT_JSON:" + json.dumps(res), flush=True)
'''


def _gpu_info() -> str:
    return subprocess.run(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()


def _run_specs_on_gpu(gpu_label: str, specs: list[dict]) -> dict:
    smi = _gpu_info()
    print(f"=== [{gpu_label}] {smi} | {len(specs)} vLLM configs ===", flush=True)
    prompts_json = json.dumps({"p128": PROMPT_128, "p512": PROMPT_512, "p2048": PROMPT_2048})
    rows = []

    for spec in specs:
        print(f"[{gpu_label}] Starting {spec['label']} ({spec['repo_id']})...", flush=True)
        t0 = time.time()
        p = subprocess.run(
            [sys.executable, "-c", CHILD_RUNNER, json.dumps(spec), prompts_json],
            capture_output=True,
            text=True,
            timeout=1500,
        )
        res = None
        for line in reversed(p.stdout.splitlines()):
            if line.startswith("RESULT_JSON:"):
                res = json.loads(line[len("RESULT_JSON:"):])
                break
        if res is None:
            err = (p.stderr or p.stdout)[-1800:]
            res = {
                "model": spec["model"],
                "precision": spec["precision"],
                "label": spec["label"],
                "repo_id": spec["repo_id"],
                "size_gib": spec.get("size_gib"),
                "ok": False,
                "elapsed_s": round(time.time() - t0, 1),
                "error": err,
            }
            print(f"[{gpu_label}] FAILED {spec['label']}: {err.splitlines()[-1] if err else 'unknown'}", flush=True)
        else:
            res["gpu"] = gpu_label
            res["smi"] = smi
            p128 = res["pp128"]
            p512 = res["pp512"]
            p2048 = res["pp2048"]
            b8 = res.get("batched", {}).get("b8", {})
            b16 = res.get("batched", {}).get("b16", {})
            b32 = res.get("batched", {}).get("b32", {})
            print(
                f"[{gpu_label}] {spec['label']:32s} ({res['vram_used_gib']:5.1f} GiB VRAM) | "
                f"pp128={p128['pp_tps']:8.1f} pp512={p512['pp_tps']:8.1f} pp2048={p2048['pp_tps']:8.1f} | "
                f"tg64={p128['tg64_tps']:6.1f} (@2k:{p2048['tg64_tps']:5.1f}) | "
                f"b8={b8.get('decode_agg_tps', 0):6.1f} b16={b16.get('decode_agg_tps', 0):6.1f} b32={b32.get('decode_agg_tps', 0):7.1f}",
                flush=True,
            )
        rows.append(res)

        # Clean /tmp/hf_home between models to prevent container disk exhaustion (esp. 235B)
        for sub in ["/tmp/hf_home/hub", "/tmp/hf_home/xet"]:
            shutil.rmtree(sub, ignore_errors=True)

    return {"gpu": gpu_label, "smi": smi, "rows": rows}


# --- Model Specs ---
SPEC_OLMOE_BF16 = {
    "model": "OLMoE-1B-7B",
    "precision": "BF16",
    "label": "OLMoE-1B-7B BF16",
    "repo_id": "allenai/OLMoE-1B-7B-0924",
    "local_candidates": ["/cache/hf/olmoe", "/cache/hf/OLMoE-1B-7B-0924"],
    "size_gib": 12.89,
    "dtype": "bfloat16",
    "max_model_len": 4096,
    "gpu_mem_util": 0.88,
    "max_num_seqs": 32,
}

SPEC_30B_BF16 = {
    "model": "Qwen3-30B-A3B",
    "precision": "BF16",
    "label": "Qwen3-30B-A3B BF16",
    "repo_id": "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "local_candidates": ["/cache/hf/qwen3-30b-a3b", "/cache/hf/Qwen3-30B-A3B"],
    "size_gib": 56.87,
    "dtype": "bfloat16",
    "max_model_len": 4096,
    "gpu_mem_util": 0.90,
    "max_num_seqs": 32,
}

SPEC_30B_FP8 = {
    "model": "Qwen3-30B-A3B",
    "precision": "FP8",
    "label": "Qwen3-30B-A3B FP8",
    "repo_id": "Qwen/Qwen3-30B-A3B-Instruct-2507-FP8",
    "size_gib": 29.03,
    "max_model_len": 4096,
    "gpu_mem_util": 0.88,
    "max_num_seqs": 32,
}

SPEC_30B_W4A16 = {
    "model": "Qwen3-30B-A3B",
    "precision": "W4A16-Marlin",
    "label": "Qwen3-30B-A3B W4A16 (Marlin)",
    "repo_id": "RedHatAI/Qwen3-30B-A3B-Instruct-2507-quantized.w4a16",
    "size_gib": 15.53,
    "max_model_len": 4096,
    "gpu_mem_util": 0.90,
    "max_num_seqs": 32,
}

SPEC_30B_MXFP4 = {
    "model": "Qwen3-30B-A3B",
    "precision": "MXFP4",
    "label": "Qwen3-30B-A3B MXFP4",
    "repo_id": "IteraCompute/Qwen3-30B-A3B-MXFP4",
    "size_gib": 16.05,
    "max_model_len": 4096,
    "gpu_mem_util": 0.90,
    "max_num_seqs": 32,
}

SPEC_235B_AWQ = {
    "model": "Qwen3-235B-A22B",
    "precision": "W4A16-AWQ",
    "label": "Qwen3-235B-A22B AWQ-W4A16",
    "repo_id": "QuantTrio/Qwen3-235B-A22B-Instruct-2507-AWQ",
    "size_gib": 115.55,
    "max_model_len": 4096,
    "gpu_mem_util": 0.92,
    "max_num_seqs": 32,
    "batch_sizes": [8, 16],
}

SPEC_235B_W4A16 = {
    "model": "Qwen3-235B-A22B",
    "precision": "W4A16-Marlin",
    "label": "Qwen3-235B-A22B W4A16 (CT)",
    "repo_id": "chriswritescode/Qwen3-235B-A22B-Instruct-2507-INT4-W4A16",
    "size_gib": 114.70,
    "max_model_len": 4096,
    "gpu_mem_util": 0.92,
    "max_num_seqs": 32,
    "batch_sizes": [8, 16],
}

SPEC_235B_MXFP4 = {
    "model": "Qwen3-235B-A22B",
    "precision": "MXFP4",
    "label": "Qwen3-235B-A22B MXFP4",
    "repo_id": "intel-ai/Qwen3-235B-A22B-Instruct-2507-MXFP4",
    "size_gib": 122.95,
    "max_model_len": 4096,
    "gpu_mem_util": 0.94,
    "max_num_seqs": 16,
    "batch_sizes": [8, 16],
}


@app.function(image=vllm_image, gpu="L4", memory=65536, timeout=2400, volumes={"/cache": vol})
def bench_l4() -> dict:
    # 24 GB VRAM: OLMoE BF16 + Qwen3-30B W4A16 & MXFP4 (30B FP8/BF16 & 235B OOM)
    l4_w4 = {**SPEC_30B_W4A16, "max_num_seqs": 16, "batch_sizes": [8, 16]}
    l4_mx = {**SPEC_30B_MXFP4, "max_num_seqs": 16, "batch_sizes": [8, 16]}
    return _run_specs_on_gpu("L4", [SPEC_OLMOE_BF16, l4_w4, l4_mx])


@app.function(image=vllm_image, gpu="L40S", memory=65536, timeout=2400, volumes={"/cache": vol})
def bench_l40s() -> dict:
    # 48 GB VRAM: OLMoE BF16 + Qwen3-30B FP8, W4A16, MXFP4 (30B BF16 & 235B OOM)
    return _run_specs_on_gpu("L40S", [SPEC_OLMOE_BF16, SPEC_30B_FP8, SPEC_30B_W4A16, SPEC_30B_MXFP4])


@app.function(image=vllm_image, gpu="A100-80GB", memory=65536, timeout=2400, volumes={"/cache": vol})
def bench_a100() -> dict:
    # 80 GB VRAM: OLMoE BF16 + Qwen3-30B BF16, FP8, W4A16, MXFP4 (235B OOM)
    return _run_specs_on_gpu(
        "A100-80GB",
        [SPEC_OLMOE_BF16, SPEC_30B_BF16, SPEC_30B_FP8, SPEC_30B_W4A16, SPEC_30B_MXFP4],
    )


@app.function(image=vllm_image, gpu="H100", memory=65536, timeout=2400, volumes={"/cache": vol})
def bench_h100() -> dict:
    # 80 GB VRAM: OLMoE BF16 + Qwen3-30B BF16, FP8, W4A16, MXFP4 (235B OOM)
    return _run_specs_on_gpu(
        "H100",
        [SPEC_OLMOE_BF16, SPEC_30B_BF16, SPEC_30B_FP8, SPEC_30B_W4A16, SPEC_30B_MXFP4],
    )


@app.function(image=vllm_image, gpu="H200", memory=65536, timeout=2400, volumes={"/cache": vol})
def bench_h200_small() -> dict:
    # 141 GB VRAM: OLMoE BF16 + Qwen3-30B BF16, FP8, W4A16, MXFP4
    return _run_specs_on_gpu(
        "H200",
        [SPEC_OLMOE_BF16, SPEC_30B_BF16, SPEC_30B_FP8, SPEC_30B_W4A16, SPEC_30B_MXFP4],
    )


@app.function(
    image=vllm_image,
    gpu="H200",
    memory=131072,
    ephemeral_disk=524288,
    timeout=3600,
    volumes={"/cache": vol},
)
def bench_h200_235b() -> dict:
    # 141 GB VRAM: Qwen3-235B-A22B W4A16 (AWQ & CT-Marlin) & MXFP4 (FP8/BF16 OOM on 1x H200)
    return _run_specs_on_gpu(
        "H200",
        [SPEC_235B_AWQ, SPEC_235B_W4A16, SPEC_235B_MXFP4],
    )


@app.local_entrypoint()
def main(out_json: str = "docs/vllm_gpu_sweep.json"):
    print("Launching 6 parallel vLLM GPU workers (L4, L40S, A100-80GB, H100, H200-small, H200-235B)...", flush=True)
    h_l4 = bench_l4.spawn()
    h_l40s = bench_l40s.spawn()
    h_a100 = bench_a100.spawn()
    h_h100 = bench_h100.spawn()
    h_h200_s = bench_h200_small.spawn()
    h_h200_b = bench_h200_235b.spawn()

    res_l4 = h_l4.get()
    res_l40s = h_l40s.get()
    res_a100 = h_a100.get()
    res_h100 = h_h100.get()
    res_h200_s = h_h200_s.get()
    res_h200_b = h_h200_b.get()

    merged = {
        "L4": res_l4,
        "L40S": res_l40s,
        "A100-80GB": res_a100,
        "H100": res_h100,
        "H200": {
            "gpu": "H200",
            "smi": res_h200_s.get("smi") or res_h200_b.get("smi"),
            "rows": res_h200_s.get("rows", []) + res_h200_b.get("rows", []),
        },
        "oom_notes": {
            "L4_24GB": ["Qwen3-30B-A3B FP8 (29 GiB)", "Qwen3-30B-A3B BF16 (57 GiB)", "Qwen3-235B-A22B (all >=115 GiB)"],
            "L40S_48GB": ["Qwen3-30B-A3B BF16 (57 GiB)", "Qwen3-235B-A22B (all >=115 GiB)"],
            "A100_80GB": ["Qwen3-235B-A22B (all >=115 GiB)"],
            "H100_80GB": ["Qwen3-235B-A22B (all >=115 GiB)"],
            "H200_141GB": ["Qwen3-235B-A22B FP8 (~220 GiB)", "Qwen3-235B-A22B BF16 (~440 GiB)"],
        },
    }

    out_path = Path(out_json)
    if not out_path.is_absolute():
        out_path = REPO_ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(merged, indent=2) + "\n")
    print(f"\nSaved vLLM multi-GPU sweep -> {out_path}", flush=True)

    print("\n" + "=" * 115)
    print("MULTI-GPU vLLM BASELINE SUMMARY (b=1 pp128 / pp512 / pp2048 | tg64 @128 / @2048 | b=32 tg)")
    print("=" * 115)
    for gname in ["L4", "L40S", "A100-80GB", "H100", "H200"]:
        g = merged[gname]
        print(f"\n--- {gname} ({g.get('smi', '')}) ---")
        for r in g.get("rows", []):
            if not r.get("ok"):
                err_line = (r.get("error") or "").strip().splitlines()[-1] if r.get("error") else "ERR"
                print(f"  {r['label']:32s} | FAILED: {err_line[:90]}")
                continue
            p128 = r["pp128"]
            p512 = r["pp512"]
            p2048 = r["pp2048"]
            b8 = r.get("batched", {}).get("b8", {})
            b16 = r.get("batched", {}).get("b16", {})
            b32 = r.get("batched", {}).get("b32", {})
            b_parts = []
            for k, bd in [("b8", b8), ("b16", b16), ("b32", b32)]:
                if "decode_agg_tps" in bd:
                    b_parts.append(f"{k}={bd['decode_agg_tps']:.1f}")
            b_str = " ".join(b_parts) if b_parts else "—"
            print(
                f"  {r['label']:32s} ({r['vram_used_gib']:5.1f} GiB) | "
                f"pp: {p128['pp_tps']:7.1f} / {p512['pp_tps']:7.1f} / {p2048['pp_tps']:8.1f} | "
                f"tg64: {p128['tg64_tps']:6.1f} (@2k:{p2048['tg64_tps']:5.1f}) | {b_str}"
            )

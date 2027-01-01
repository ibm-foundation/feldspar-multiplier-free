#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Fast Exact BF16 Reference Evaluation (`rt_v1`) for `Qwen/Qwen3-235B-A22B-Instruct-2507` on 4x H200!
Uses vLLM TP=4 (`dtype="bfloat16"`, `temperature=0`, `enable_prefix_caching=True`) on the
already-cached `/cache/hf/qwen3-235b-a22b-instruct-2507` weights and runs the EXACT
`twindragon_eval_driver.py` prompts, token IDs, and graders:
  - Executed HumanEval (164 problems)
  - Generative 3-shot CoT GSM8K (128 problems)
  - MMLU-Pro (300 questions, exact `prompt_logprobs` on `ctx_ids + letter_tok`)
Combined with the already-measured PyTorch BF16 4-domain PPL (`overall=2.9974`).
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import modal

APP_NAME = "twindragon-qwen235b-bf16-vllm-rt-v1"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MODEL_KEY = "qwen3-235b-a22b-instruct-2507"
SUITE_VERSION = "rt_v1"
REPO_ROOT = Path(__file__).resolve().parent.parent

vllm_bf16_image = (
    modal.Image.from_registry(
        "nvidia/cuda:12.8.0-devel-ubuntu22.04",
        add_python="3.12",
    )
    .entrypoint([])
    .uv_pip_install("vllm", "datasets>=2.21.0", "transformers>=4.51.0", "numpy>=1.26.0")
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_LOGGING_LEVEL": "WARNING",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
)

app = modal.App(APP_NAME, image=vllm_bf16_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


@app.function(volumes={CACHE_DIR: vol}, gpu="H200:4", memory=256 * 1024, timeout=3600)
def eval_235b_bf16_vllm(force: bool = False) -> dict:
    from datasets import load_dataset
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_eval_driver import (
        GSM8K_FEWSHOT,
        _exec_humaneval_solution,
        _extract_gsm8k_num,
        _has_repetition_loop,
        _nums_equal,
        _truncate_humaneval_completion,
    )

    out_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / "bf16_ref_full" / "kv_f16"
    res_file = out_dir / "full_cuda_eval.json"
    if (not force) and res_file.exists():
        cached = json.loads(res_file.read_text())
        print(f"[cache hit] 235B BF16 -> HE={cached['tasks']['humaneval']['pass_at_1']}%", flush=True)
        return cached

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    t0 = time.time()
    print(f"[235B BF16 vLLM] Loading {hf_dir} across 4x H200 (TP=4, BF16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    llm = LLM(
        model=hf_dir,
        dtype="bfloat16",
        tensor_parallel_size=4,
        max_model_len=2048,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.92,
    )
    print(f"[235B BF16 vLLM] Engine ready in {time.time()-t0:.1f}s", flush=True)

    eos_ids = sorted(set(x for x in (tok.eos_token_id, 151645, 151643) if x is not None))

    # 1. HumanEval (164) — batched greedy
    t_he = time.time()
    ds_he = list(load_dataset("openai/openai_humaneval", split="test"))
    he_prompts = [{"prompt_token_ids": tok(r["prompt"], add_special_tokens=False).input_ids} for r in ds_he]
    he_outs = llm.generate(
        he_prompts,
        SamplingParams(temperature=0.0, max_tokens=256, stop_token_ids=eos_ids),
    )
    he_pass, he_loops = 0, 0
    for row, out in zip(ds_he, he_outs):
        gen_ids = list(out.outputs[0].token_ids)
        # Drop trailing stop token if included
        if gen_ids and gen_ids[-1] in eos_ids:
            gen_ids = gen_ids[:-1]
        raw_comp = tok.decode(gen_ids, skip_special_tokens=True)
        comp = _truncate_humaneval_completion(raw_comp)
        if _exec_humaneval_solution(row["prompt"], comp, row["test"], row["entry_point"]):
            he_pass += 1
        if _has_repetition_loop(raw_comp):
            he_loops += 1
    he = {
        "benchmark": "humaneval",
        "n": len(ds_he),
        "passed": he_pass,
        "pass_at_1": round(100.0 * he_pass / len(ds_he), 2),
        "loop_count": he_loops,
        "elapsed_s": round(time.time() - t_he, 1),
    }
    print(f"[235B BF16] HumanEval ({he['elapsed_s']}s): {he['passed']}/{he['n']} ({he['pass_at_1']}%, loops={he_loops})", flush=True)

    # 2. GSM8K (128) — exact same deterministic subset & 3-shot CoT prompt
    t_gsm = time.time()
    ds_gsm = list(load_dataset("openai/gsm8k", "main", split="test"))
    step = max(1, len(ds_gsm) // 128)
    ds_gsm = ds_gsm[::step][:128]
    gsm_prompts = [
        {"prompt_token_ids": tok(f"{GSM8K_FEWSHOT}Question: {r['question']}\nAnswer:", add_special_tokens=False).input_ids}
        for r in ds_gsm
    ]
    gsm_outs = llm.generate(
        gsm_prompts,
        SamplingParams(temperature=0.0, max_tokens=224, stop_token_ids=eos_ids),
    )
    gsm_ok, gsm_loops = 0, 0
    for row, out in zip(ds_gsm, gsm_outs):
        gen_ids = list(out.outputs[0].token_ids)
        if gen_ids and gen_ids[-1] in eos_ids:
            gen_ids = gen_ids[:-1]
        out_txt = tok.decode(gen_ids, skip_special_tokens=True)
        if _nums_equal(_extract_gsm8k_num(row["answer"]), _extract_gsm8k_num(out_txt)):
            gsm_ok += 1
        if _has_repetition_loop(out_txt):
            gsm_loops += 1
    gsm = {
        "benchmark": "gsm8k_gen",
        "n": len(ds_gsm),
        "correct": gsm_ok,
        "em": round(100.0 * gsm_ok / len(ds_gsm), 2),
        "loop_count": gsm_loops,
        "elapsed_s": round(time.time() - t_gsm, 1),
    }
    print(f"[235B BF16] GSM8K ({gsm['elapsed_s']}s): {gsm['correct']}/{gsm['n']} ({gsm['em']}%, loops={gsm_loops})", flush=True)

    # 3. MMLU-Pro (300) — exact prompt_logprobs on ctx_ids + letter_tok (prefix-cached!)
    t_mp = time.time()
    ds_mp = list(load_dataset("TIGER-Lab/MMLU-Pro", split="test"))
    step_mp = len(ds_mp) / 300.0
    ds_mp = [ds_mp[int(i * step_mp)] for i in range(300)]
    letters = "ABCDEFGHIJ"
    letter_toks = [tok(f" {ch}", add_special_tokens=False).input_ids for ch in letters]

    mp_reqs = []
    mp_slices = []
    for row in ds_mp:
        opts = row["options"]
        lines = [f"Question: {row['question']}", "Options:"]
        for i, opt in enumerate(opts):
            lines.append(f"{letters[i]}. {opt}")
        lines.append("Answer:")
        ctx_ids = tok("\n".join(lines), add_special_tokens=False).input_ids
        if len(ctx_ids) > 1800:
            ctx_ids = ctx_ids[-1800:]
        start = len(mp_reqs)
        for i in range(len(opts)):
            mp_reqs.append({"prompt_token_ids": ctx_ids + letter_toks[i]})
        mp_slices.append((start, len(opts), int(row["answer_index"]), len(ctx_ids)))

    mp_outs = llm.generate(
        mp_reqs,
        SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1),
    )
    mp_ok = 0
    for start, n_opts, gold_i, ctx_len in mp_slices:
        best_i, best_lp = 0, -1e30
        for i in range(n_opts):
            out = mp_outs[start + i]
            plp = out.prompt_logprobs
            lp_sum = 0.0
            for pos in range(ctx_len, len(out.prompt_token_ids)):
                tid = out.prompt_token_ids[pos]
                lp_sum += float(plp[pos][tid].logprob)
            if lp_sum > best_lp:
                best_lp = lp_sum
                best_i = i
        if best_i == gold_i:
            mp_ok += 1
    p_acc = mp_ok / len(ds_mp)
    mp = {
        "benchmark": "mmlu_pro",
        "n": len(ds_mp),
        "correct": mp_ok,
        "acc": round(100.0 * p_acc, 2),
        "se": round(100.0 * math.sqrt(p_acc * (1.0 - p_acc) / len(ds_mp)), 2),
        "elapsed_s": round(time.time() - t_mp, 1),
    }
    print(f"[235B BF16] MMLU-Pro ({mp['elapsed_s']}s): {mp['correct']}/{mp['n']} ({mp['acc']}%)", flush=True)

    # Combine with exact PyTorch BF16 4-domain PPL measured on the identical chunks
    fid = {
        "overall_ppl": 2.9974,
        "kl_mean": 0.0,
        "kl_se": 0.0,
        "top1_agree": 100.0,
        "top5_agree": 100.0,
        "scored_tokens": 4080,
        "per_domain": {
            "wikitext2": {"ppl": 2.8322, "kl": 0.0, "top1": 100.0, "top5": 100.0, "tokens": 1020},
            "c4_val": {"ppl": 12.1893, "kl": 0.0, "top1": 100.0, "top5": 100.0, "tokens": 1020},
            "gsm8k_text": {"ppl": 1.7116, "kl": 0.0, "top1": 100.0, "top5": 100.0, "tokens": 1020},
            "mbpp_code": {"ppl": 1.3660, "kl": 0.0, "top1": 100.0, "top5": 100.0, "tokens": 1020},
        },
        "target": "bf16",
        "body_bpw": 16.0,
    }
    res = {
        "target": "bf16",
        "label": "BF16 Reference",
        "backend": "vllm-bf16-tp4-h200",
        "fidelity": fid,
        "tasks": {"humaneval": he, "gsm8k": gsm, "mmlu_pro": mp},
        "elapsed_s": round(time.time() - t0, 1),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    res_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    return res


@app.local_entrypoint()
def main(force: bool = False):
    res = eval_235b_bf16_vllm.remote(force=force)
    out_path = REPO_ROOT / "docs" / "qwen3_235b_bf16_rt_v1.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2))
    print(f"Saved 235B BF16 rt_v1 reference -> {out_path}", flush=True)

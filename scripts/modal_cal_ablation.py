#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Massively Parallel Modal GPU Calibration & Ablation Harness for Twindragon MoE.

Executes Stages 0, 1, and 2 across parallel Modal GPUs (L40S 48GB / A100-80GB):
  - Stage 0: Stream out-of-distribution C4 calibration tokens (`128 x 2048 = 262K tok`)
             layer-by-layer to collect exact per-expert Hessians `H_e = (1/n_e) X_e^T X_e`,
             diagonal activation energies `d_e`, and expert hit-count coverage stats.
  - Stage 1: Fan out 4 calibration regimes in parallel across GPUs on `OLMoE-1B-7B`:
               1. `bf16` & `mxfp4` references
               2. `zero-calib` (current Twindragon RHT-64 + RTN)
               3. `imatrix-scale` (diagonal imatrix scale search, no RHT) &
                  `imatrix-ldlq` (O(d) diagonal D -> H_rot = R D R^T Block-4 LDLQ)
               4. `full-ldlq` (empirical-Bayes shrunk H_e -> R H_e R^T Block-4 LDLQ)
             Evaluates WikiText-2 PPL + EleutherAI `lm-eval` (`arc_challenge,hellaswag,piqa,winogrande`)
             and exports winning calibrated `.fspr` v3 checkpoints to Modal Volume `/cache/fspr/`!
  - Stage 2: Parallel Modal A100-80GB run on `Qwen/Qwen3-30B-A3B` (48L, 128 experts, top-8):
             Collects C4 Hessians + runs `full-ldlq` & `imatrix-ldlq` across `moe-h3`, `moe-h34`,
             and `moe-h23`, evaluates WikiText-2 PPL + `lm-eval`, and exports `.fspr` v3 checkpoints!

Usage:
  uvx modal run scripts/modal_cal_ablation.py --stage all
  uvx modal run scripts/modal_cal_ablation.py --stage olmoe
  uvx modal run scripts/modal_cal_ablation.py --stage qwen30b
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-moe-cal-ablation"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"

REPO_ROOT = Path(__file__).resolve().parent.parent

MODELS = {
    "olmoe": {
        "hf_repo": "allenai/OLMoE-1B-7B-0924",
        "num_experts": 64,
        "top_k": 8,
        "norm_topk_prob": False,
        "default_eps": 1e-5,
        "gpu": "L40S",
    },
    "qwen3-30b-a3b": {
        "hf_repo": "Qwen/Qwen3-30B-A3B",
        "num_experts": 128,
        "top_k": 8,
        "norm_topk_prob": True,
        "default_eps": 1e-6,
        "gpu": "A100-80GB",
    },
}

# Profile spec: (attn_k, lm_head_k, expert_gu_k, expert_down_k, expert_gs)
PROFILES = {
    "moe-h4":     (5, 5, 4, 4, 128),
    "moe-h34":    (5, 5, 3, 4, 128),
    "moe-h3":     (5, 5, 3, 3, 128),
    "moe-h3-g32": (5, 5, 3, 3, 32),
    "moe-h23":    (5, 5, 2, 3, 128),
    "moe-h2":     (5, 5, 2, 2, 128),
}

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4.0",
        "transformers>=4.51.0",
        "accelerate>=0.34.0",
        "datasets>=2.21.0",
        "safetensors>=0.4.5",
        "numpy>=1.26.0",
        "huggingface_hub[hf_transfer]>=0.25.0",
        "lm-eval>=0.4.5",
        "sentencepiece",
        "protobuf",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(
        str(REPO_ROOT / "python"),
        remote_path="/workspace/python",
        ignore=["__pycache__", "*.pyc", ".DS_Store"],
    )
)

app = modal.App(APP_NAME, image=gpu_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _ensure_hf_model(model_key: str) -> str:
    from huggingface_hub import snapshot_download

    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    if not os.path.exists(f"{hf_dir}/config.json"):
        os.makedirs(hf_dir, exist_ok=True)
        snapshot_download(
            repo_id=MODELS[model_key]["hf_repo"],
            local_dir=hf_dir,
            allow_patterns=["*.json", "*.safetensors", "tokenizer*"],
        )
        vol.commit()
    return hf_dir


def _load_c4_calibration(tokenizer, n_samples: int, seqlen: int) -> List["torch.Tensor"]:
    """Stream non-WikiText C4 (en) calibration text -> zero leakage into WikiText-2 test!"""
    import torch
    from datasets import load_dataset

    tokens: List[int] = []
    need = n_samples * seqlen
    try:
        ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
        for row in ds:
            txt = row.get("text", "")
            if len(txt) < 200:
                continue
            ids = tokenizer(txt, add_special_tokens=False).input_ids
            tokens.extend(ids)
            if len(tokens) >= need:
                break
    except Exception as e:
        print(f"[warn] C4 streaming unavailable ({e}); falling back to wikitext-2 train", flush=True)
        ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
        text = "\n\n".join(t for t in ds["text"] if t.strip())
        tokens = tokenizer(text, add_special_tokens=False).input_ids[:need]

    t = torch.tensor(tokens[:need], dtype=torch.long)
    actual = t.numel() // seqlen
    return [t[i * seqlen : (i + 1) * seqlen].unsqueeze(0) for i in range(actual)]


def _format_chat_turn(user_msg: str, asst_msg: str) -> str:
    return (
        f"<|im_start|>user\n{user_msg.strip()}<|im_end|>\n"
        f"<|im_start|>assistant\n{asst_msg.strip()}<|im_end|>\n"
    )


def _load_mixed_calibration(tokenizer, n_samples: int, seqlen: int) -> Tuple[List["torch.Tensor"], dict]:
    """
    Balanced 4-pillar calibration mix (train splits ONLY -> zero overlap with any eval split!):
      - 25% General English prose:  allenai/c4 (train)
      - 25% Multi-language code:    nampdn-ai/tiny-codes (train) [fallback: python_code_instructions_18k]
      - 25% Long-chain reasoning:   open-thoughts/OpenThoughts-114k (train, Qwen3 <think> chat format)
                                    [fallback: Bespokelabs/Bespoke-Stratos-17k]
      - 12.5% Math CoT:             meta-math/MetaMathQA (train) [fallback: openai/gsm8k train]
      - 12.5% Multi-turn chat/STEM: HuggingFaceH4/ultrachat_200k (train_sft, Qwen3 chat format)
    """
    import torch
    from datasets import load_dataset

    def collect_slice(name: str, target_toks: int, loaders) -> Tuple[List[int], str]:
        for src_name, fn in loaders:
            toks: List[int] = []
            try:
                for txt in fn():
                    if not txt or len(txt) < 80:
                        continue
                    ids = tokenizer(txt, add_special_tokens=False).input_ids
                    if not ids:
                        continue
                    toks.extend(ids)
                    if len(toks) >= target_toks:
                        return toks[:target_toks], src_name
                if len(toks) >= target_toks // 2:
                    return toks[:target_toks], src_name
            except Exception as e:
                print(f"[warn] mixed cal slice '{name}' source '{src_name}' failed: {e}", flush=True)
        raise RuntimeError(f"All calibration sources failed for slice '{name}'")

    def iter_c4():
        ds = load_dataset("allenai/c4", "en", split="train", streaming=True)
        for row in ds:
            txt = row.get("text", "")
            if len(txt) >= 200:
                yield txt

    def iter_tiny_codes():
        ds = load_dataset("nampdn-ai/tiny-codes", split="train", streaming=True)
        for row in ds:
            prompt = row.get("prompt", "")
            resp = row.get("response", "")
            if prompt and resp:
                yield f"# {prompt}\n{resp}\n\n"

    def iter_py_code_fallback():
        ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True)
        for row in ds:
            inst = row.get("instruction", "")
            out = row.get("output", "")
            if inst and out:
                yield f"# {inst}\n{out}\n\n"

    def iter_openthoughts():
        ds = load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True)
        for row in ds:
            convs = row.get("conversations") or []
            if len(convs) >= 2:
                u = convs[0].get("value", "")
                a = convs[1].get("value", "")
                # Normalize OpenThoughts <|begin_of_thought|> tags to Qwen3 native <think> tags
                a = a.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
                a = a.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
                if u and a:
                    yield _format_chat_turn(u, a)

    def iter_stratos_fallback():
        ds = load_dataset("Bespokelabs/Bespoke-Stratos-17k", split="train", streaming=True)
        for row in ds:
            convs = row.get("conversations") or []
            if len(convs) >= 2:
                u = convs[0].get("value", "")
                a = convs[1].get("value", "")
                a = a.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
                a = a.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
                if u and a:
                    yield _format_chat_turn(u, a)

    def iter_metamath():
        ds = load_dataset("meta-math/MetaMathQA", split="train", streaming=True)
        for row in ds:
            q = row.get("query", "")
            r = row.get("response", "")
            if q and r:
                yield _format_chat_turn(q, r)

    def iter_gsm8k_train_fallback():
        ds = load_dataset("openai/gsm8k", "main", split="train")
        for row in ds:
            yield f"Question: {row['question']}\nAnswer: {row['answer']}\n\n"

    def iter_ultrachat():
        ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True)
        for row in ds:
            msgs = row.get("messages") or []
            if len(msgs) >= 2:
                parts = []
                for m in msgs[:4]:
                    role = m.get("role", "user")
                    content = m.get("content", "")
                    if content:
                        parts.append(f"<|im_start|>{role}\n{content.strip()}<|im_end|>\n")
                if parts:
                    yield "".join(parts)

    n_prose = n_samples // 4
    n_code = n_samples // 4
    n_reason = n_samples // 4
    n_math = (n_samples - n_prose - n_code - n_reason) // 2
    n_chat = n_samples - n_prose - n_code - n_reason - n_math

    plan = [
        ("prose", n_prose, [("allenai/c4:train", iter_c4)]),
        ("code", n_code, [
            ("nampdn-ai/tiny-codes:train", iter_tiny_codes),
            ("iamtarun/python_code_instructions_18k_alpaca:train", iter_py_code_fallback),
        ]),
        ("reasoning", n_reason, [
            ("open-thoughts/OpenThoughts-114k:train", iter_openthoughts),
            ("Bespokelabs/Bespoke-Stratos-17k:train", iter_stratos_fallback),
            ("openai/gsm8k:train", iter_gsm8k_train_fallback),
        ]),
        ("math", n_math, [
            ("meta-math/MetaMathQA:train", iter_metamath),
            ("openai/gsm8k:train", iter_gsm8k_train_fallback),
        ]),
        ("chat", n_chat, [
            ("HuggingFaceH4/ultrachat_200k:train_sft", iter_ultrachat),
            ("allenai/c4:train", iter_c4),
        ]),
    ]

    batches: List["torch.Tensor"] = []
    manifest: Dict[str, dict] = {}
    for slice_name, n_s, loaders in plan:
        if n_s <= 0:
            continue
        toks, src = collect_slice(slice_name, n_s * seqlen, loaders)
        t = torch.tensor(toks, dtype=torch.long)
        actual = t.numel() // seqlen
        for i in range(actual):
            batches.append(t[i * seqlen : (i + 1) * seqlen].unsqueeze(0))
        manifest[slice_name] = {"source": src, "samples": actual, "tokens": actual * seqlen}
        print(f"  [mixed-cal] {slice_name:10s}: {actual:3d} x {seqlen} tok from {src}", flush=True)

    return batches, manifest


def _load_wt2_test_text() -> str:
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    if os.path.exists(wt_path):
        return Path(wt_path).read_text(encoding="utf-8")
    from datasets import load_dataset

    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    return "\n\n".join(ds["text"])


def _eval_wt2_sliding(model, tokenizer, device: str, seqlen: int = 2048, stride: int = 512) -> float:
    """Standard sliding-window WikiText-2 test PPL (matches GPTQ/QuIP#/QTIP literature)."""
    import torch

    text = _load_wt2_test_text()
    input_ids = tokenizer(text, return_tensors="pt").input_ids[0]
    n_tokens = input_ids.numel()

    nll_sum = 0.0
    n_eval = 0
    prev_end = 0
    with torch.no_grad():
        for begin in range(0, n_tokens, stride):
            end = min(begin + seqlen, n_tokens)
            trg_len = end - prev_end
            chunk = input_ids[begin:end].unsqueeze(0).to(device)
            labels = chunk.clone()
            labels[:, :-trg_len] = -100
            out = model(chunk, labels=labels, use_cache=False)
            valid = trg_len - (1 if begin == 0 else 0)
            nll_sum += float(out.loss.item()) * valid
            n_eval += valid
            prev_end = end
            if end == n_tokens:
                break
    return math.exp(nll_sum / max(n_eval, 1))


def _eval_wt2_4x512(model, tokenizer, device: str, chunks: int = 4, ctx: int = 512) -> float:
    """4x512 WikiText-2 test PPL (matches `twindragon-runtime ppl` & `llama-perplexity --chunks 4`)."""
    import torch

    text = _load_wt2_test_text()
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    nll_sum = 0.0
    n_eval = 0
    with torch.no_grad():
        for c in range(chunks):
            chunk = ids[c * ctx : (c + 1) * ctx].unsqueeze(0).to(device)
            labels = chunk.clone()
            labels[:, : ctx // 2] = -100
            out = model(chunk, labels=labels, use_cache=False)
            valid = ctx - ctx // 2 - 1
            nll_sum += float(out.loss.item()) * valid
            n_eval += valid
    return math.exp(nll_sum / max(n_eval, 1))


def _to_dev(obj, dev):
    import torch
    if torch.is_tensor(obj):
        return obj.to(dev)
    if isinstance(obj, tuple):
        return tuple(_to_dev(x, dev) for x in obj)
    if isinstance(obj, list):
        return [_to_dev(x, dev) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_dev(v, dev) for k, v in obj.items()}
    return obj


def _run_lmeval(model, tokenizer, tasks: List[str], batch_size: int = 8, limit: Optional[int] = None) -> Dict[str, float]:
    import lm_eval
    from lm_eval.models.huggingface import HFLM

    lm = HFLM(pretrained=model, tokenizer=tokenizer, batch_size=batch_size)
    res = lm_eval.simple_evaluate(
        model=lm,
        tasks=tasks,
        limit=limit,
        log_samples=False,
    )
    out: Dict[str, float] = {}
    res_map = res.get("results", {}) if isinstance(res, dict) else getattr(res, "results", {})
    for task, metrics in res_map.items():
        for key in ("acc_norm,none", "acc,none", "exact_match,strict-match"):
            if key in metrics:
                out[task] = round(float(metrics[key]) * 100.0, 2)
                break
    return out


def _quantize_imatrix_scale_torch(
    weight: "torch.Tensor",
    diag_imp: "torch.Tensor",
    k_bits: int,
    group_size: int = 128,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    Pure diagonal `imatrix` weighted group-scale search WITHOUT RHT (no LDLQ).
    Minimizes `sum_j diag_imp[j] * (w_j - s * q_j)^2` on the odd Hurwitz lattice.
    """
    import torch

    sys.path.insert(0, "/workspace/python")
    from twindragon_htwist import _quantize_euclidean_torch

    rows, cols = weight.shape
    chunks = cols // 4
    num_groups = cols // group_size
    wf = weight.to(torch.float32)
    imp = torch.clamp(diag_imp.to(device=weight.device, dtype=torch.float32), min=1e-8)

    wg = wf.reshape(rows, num_groups, group_size)
    ig = imp.reshape(1, num_groups, group_size).expand(rows, -1, -1)
    wg_flat = wg.reshape(rows * num_groups, group_size)
    ig_flat = ig.reshape(rows * num_groups, group_size)
    wg4 = wg_flat.reshape(rows * num_groups, group_size // 4, 4)
    ig4 = ig_flat.reshape(rows * num_groups, group_size // 4, 4)

    rms = torch.sqrt(torch.mean(wg_flat * wg_flat, dim=-1))
    dead = rms < 1e-15
    max_odd = float((1 << k_bits) - 1)
    s0 = torch.where(dead, torch.zeros_like(rms), rms / (max_odd * 0.42))

    best_scale = s0.clone()
    best_err = torch.full_like(s0, float("inf"))
    for mult in (0.55, 0.68, 0.80, 0.92, 1.05, 1.20, 1.38, 1.60):
        s = s0 * mult
        inv_s = torch.where(s > 1e-15, 1.0 / torch.clamp(s, min=1e-15), torch.zeros_like(s))
        _, _, q = _quantize_euclidean_torch(wg4 * inv_s[:, None, None], k_bits)
        num = torch.sum(ig4 * wg4 * q, dim=(1, 2))
        den = torch.sum(ig4 * q * q, dim=(1, 2))
        valid = (~dead) & (den > 1e-12) & (num > 0.0)
        s_opt = torch.where(
            valid,
            torch.clamp((num / torch.clamp(den, min=1e-12)).to(torch.float16).to(torch.float32), min=1e-7),
            s,
        )
        err = torch.sum(ig4 * (wg4 - q * s_opt[:, None, None]) ** 2, dim=(1, 2))
        better = valid & (err < best_err)
        best_err = torch.where(better, err, best_err)
        best_scale = torch.where(better, s_opt, best_scale)

    gscales = torch.where(dead, torch.zeros_like(best_scale), best_scale).reshape(rows, num_groups)
    sc_c = gscales.repeat_interleave(group_size // 4, dim=1)
    inv_sc_c = torch.where(sc_c > 1e-15, 1.0 / torch.clamp(sc_c, min=1e-15), torch.zeros_like(sc_c))
    q_out, tw_out, wq = _quantize_euclidean_torch(wf.reshape(rows, chunks, 4) * inv_sc_c.unsqueeze(-1), k_bits)
    w_deq = (wq * sc_c.unsqueeze(-1)).reshape(rows, cols).to(weight.dtype)
    return q_out, tw_out, gscales, w_deq


def _collect_hessians_impl(
    model_key: str, cal_samples: int, cal_seqlen: int, cal_mix: str = "c4"
) -> dict:
    """Core Stage 0 implementation: layer-by-layer calibration Hessian + expert hit-count collection."""
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_dir = _ensure_hf_model(model_key)
    out_dir = Path(CACHE_DIR) / "hessians" / f"{model_key}_{cal_mix}_{cal_samples}x{cal_seqlen}"
    stats_file = out_dir / "coverage_stats.json"
    if stats_file.exists():
        print(f"[cache hit] Hessians already cached at {out_dir}", flush=True)
        return json.loads(stats_file.read_text())

    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    cal_manifest: dict = {"prose": {"source": "allenai/c4:train", "samples": cal_samples}}
    if cal_mix == "mixed":
        cal_batches, cal_manifest = _load_mixed_calibration(tokenizer, cal_samples, cal_seqlen)
    elif cal_mix == "c4":
        cal_batches = _load_c4_calibration(tokenizer, cal_samples, cal_seqlen)
    else:
        raise ValueError(f"Unknown cal_mix: {cal_mix!r} (expected 'c4' or 'mixed')")
    print(
        f"Loaded {len(cal_batches)} {cal_mix} cal batches x {cal_seqlen} tok = "
        f"{len(cal_batches)*cal_seqlen:,} tok",
        flush=True,
    )

    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(
        hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    model.eval()
    layers = model.model.layers
    n_layers = len(layers)
    n_exp = MODELS[model_key]["num_experts"]
    d = model.config.hidden_size

    # Capture inputs entering layer 0
    captured: List[Tuple[tuple, dict]] = []

    class Catcher(torch.nn.Module):
        def forward(self, *a, **kw):
            captured.append((_to_dev(a, "cpu"), _to_dev(kw, "cpu")))
            raise ValueError("stop")

    model.model.embed_tokens.to(device)
    if hasattr(model.model, "rotary_emb"):
        model.model.rotary_emb.to(device)
    orig0 = layers[0]
    layers[0] = Catcher()
    with torch.no_grad():
        for b in cal_batches:
            try:
                model(b.to(device), use_cache=False)
            except ValueError:
                pass
    layers[0] = orig0
    model.model.embed_tokens.to("cpu")
    torch.cuda.empty_cache()

    layer_cov = []
    all_min, all_p5, all_med, all_max = [], [], [], []
    zero_experts_total = 0

    for l in range(n_layers):
        tl = time.time()
        layer = layers[l].to(device)
        experts_mod = layer.mlp.experts
        fused_experts = hasattr(experts_mod, "gate_up_proj") and hasattr(experts_mod, "down_proj")
        e_inter = int(experts_mod.intermediate_dim) if fused_experts else int(experts_mod[0].gate_proj.out_features)
        q_dim = layer.self_attn.o_proj.in_features

        h_attn = torch.zeros((d, d), device=device, dtype=torch.float32)
        n_attn = 0
        h_o = torch.zeros((q_dim, q_dim), device=device, dtype=torch.float32)
        n_o = 0
        h_gu = torch.zeros((n_exp, d, d), device=device, dtype=torch.float32)
        h_dn = torch.zeros((n_exp, e_inter, e_inter), device=device, dtype=torch.float32)
        n_gu = np.zeros(n_exp, dtype=np.int64)
        n_dn = np.zeros(n_exp, dtype=np.int64)

        handles = []

        def _hook_attn(_m, inp, _out):
            nonlocal n_attn
            x = inp[0].detach().reshape(-1, d).to(torch.float32)
            h_attn.addmm_(x.T, x)
            n_attn += x.shape[0]

        def _hook_o(_m, inp, _out):
            nonlocal n_o
            x = inp[0].detach().reshape(-1, q_dim).to(torch.float32)
            h_o.addmm_(x.T, x)
            n_o += x.shape[0]

        handles.append(layer.self_attn.q_proj.register_forward_hook(_hook_attn))
        handles.append(layer.self_attn.o_proj.register_forward_hook(_hook_o))

        if fused_experts:
            # transformers>=5 fused 3D OlmoeExperts / Qwen3MoeExperts:
            # forward(hidden_states: [N, d], top_k_index: [N, K], top_k_weights: [N, K])
            def _hook_fused_experts(mod, inp):
                hidden_states, top_k_index = inp[0].detach(), inp[1].detach()
                expert_mask = torch.nn.functional.one_hot(top_k_index, num_classes=n_exp + 1)
                expert_mask = expert_mask.permute(2, 1, 0)  # [E+1, K, N]
                expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()
                for e_t in expert_hit:
                    e_idx = int(e_t[0].item())
                    if e_idx >= n_exp:
                        continue
                    _pos, tok_idx = torch.where(expert_mask[e_idx])
                    if tok_idx.numel() == 0:
                        continue
                    x_e = hidden_states[tok_idx]
                    xf = x_e.to(torch.float32)
                    h_gu[e_idx].addmm_(xf.T, xf)
                    n_gu[e_idx] += xf.shape[0]
                    gate, up = torch.nn.functional.linear(x_e, mod.gate_up_proj[e_idx]).chunk(2, dim=-1)
                    act = (mod.act_fn(gate) * up).to(torch.float32)
                    h_dn[e_idx].addmm_(act.T, act)
                    n_dn[e_idx] += act.shape[0]

            handles.append(experts_mod.register_forward_pre_hook(_hook_fused_experts))
        else:
            for e in range(n_exp):
                def _mk_gu(idx: int):
                    def _h(_m, inp, _out):
                        x = inp[0].detach().reshape(-1, d).to(torch.float32)
                        if x.shape[0] > 0:
                            h_gu[idx].addmm_(x.T, x)
                            n_gu[idx] += x.shape[0]
                    return _h

                def _mk_dn(idx: int):
                    def _h(_m, inp, _out):
                        x = inp[0].detach().reshape(-1, e_inter).to(torch.float32)
                        if x.shape[0] > 0:
                            h_dn[idx].addmm_(x.T, x)
                            n_dn[idx] += x.shape[0]
                    return _h

                handles.append(experts_mod[e].gate_proj.register_forward_hook(_mk_gu(e)))
                handles.append(experts_mod[e].down_proj.register_forward_hook(_mk_dn(e)))

        next_cap = []
        with torch.no_grad():
            for a_cpu, kw_cpu in captured:
                a_dev = _to_dev(a_cpu, device)
                kw_dev = _to_dev(kw_cpu, device)
                out = layer(*a_dev, **kw_dev)
                h_out = out[0] if isinstance(out, tuple) else out
                next_cap.append(((h_out.detach().cpu(),) + a_cpu[1:], kw_cpu))

        for h in handles:
            h.remove()
        captured = next_cap

        # Normalize & save layer Hessians in fp16 (+ exact fp32 diagonals & hit counts)
        h_attn_norm = h_attn / max(n_attn, 1)
        h_o_norm = h_o / max(n_o, 1)
        d_attn = torch.diag(h_attn_norm).cpu()
        d_o = torch.diag(h_o_norm).cpu()

        # Layer-average expert Hessians (weighted by total routed tokens) for empirical-Bayes shrinkage
        tot_gu = max(int(n_gu.sum()), 1)
        tot_dn = max(int(n_dn.sum()), 1)
        h_gu_mean = (h_gu.sum(dim=0) / float(tot_gu)).cpu()
        h_dn_mean = (h_dn.sum(dim=0) / float(tot_dn)).cpu()

        for e in range(n_exp):
            if n_gu[e] > 0:
                h_gu[e].div_(float(n_gu[e]))
            if n_dn[e] > 0:
                h_dn[e].div_(float(n_dn[e]))

        d_gu = torch.diagonal(h_gu, dim1=1, dim2=2).cpu()  # [E, d]
        d_dn = torch.diagonal(h_dn, dim1=1, dim2=2).cpu()  # [E, e_inter]

        torch.save({
            "h_attn": h_attn_norm.to(torch.float16).cpu(),
            "h_o": h_o_norm.to(torch.float16).cpu(),
            "d_attn": d_attn,
            "d_o": d_o,
            "h_gu": h_gu.to(torch.float16).cpu(),
            "h_dn": h_dn.to(torch.float16).cpu(),
            "h_gu_mean": h_gu_mean.to(torch.float16),
            "h_dn_mean": h_dn_mean.to(torch.float16),
            "d_gu": d_gu,
            "d_dn": d_dn,
            "n_gu": n_gu.tolist(),
            "n_dn": n_dn.tolist(),
        }, out_dir / f"layer_{l:02d}.pt")

        mn, p5, med, mx = int(n_gu.min()), int(np.percentile(n_gu, 5)), int(np.median(n_gu)), int(n_gu.max())
        zeros = int((n_gu == 0).sum())
        zero_experts_total += zeros
        all_min.append(mn); all_p5.append(p5); all_med.append(med); all_max.append(mx)
        layer_cov.append({"layer": l, "min": mn, "p5": p5, "median": med, "max": mx, "zeros": zeros})
        print(
            f"  [Stage 0] {model_key} L{l:02d}/{n_layers-1}: hits min={mn} p5={p5} med={med} max={mx} zeros={zeros} ({time.time()-tl:.1f}s)",
            flush=True,
        )

        layer.to("cpu")
        del h_attn, h_o, h_gu, h_dn
        torch.cuda.empty_cache()

    stats = {
        "model": model_key,
        "cal_mix": cal_mix,
        "cal_manifest": cal_manifest,
        "cal_samples": len(cal_batches),
        "cal_seqlen": cal_seqlen,
        "total_tokens": len(cal_batches) * cal_seqlen,
        "elapsed_s": round(time.time() - t0, 1),
        "min_hits_overall": min(all_min),
        "p5_hits_median": int(np.median(all_p5)),
        "median_hits_overall": int(np.median(all_med)),
        "max_hits_overall": max(all_max),
        "zero_hit_experts": zero_experts_total,
        "hessian_dir": str(out_dir),
    }
    stats_file.write_text(json.dumps(stats, indent=2))
    vol.commit()
    return stats


def _eval_cal_cell_impl(
    model_key: str,
    mode: str,
    profile: str,
    hessian_dir: str,
    shrinkage_tau: float = 256.0,
    damp_ratio: float = 0.05,
    run_lmeval: bool = True,
    lmeval_limit: Optional[int] = None,
    export_tdgn: bool = False,
    cal_tag: str = "",
) -> dict:
    """Quantize one (model, mode, profile) cell on GPU, eval WT2 + lm-eval, optionally export .fspr v3."""
    import shutil
    import numpy as np
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace/python")
    from export_tdgn import FsprV3StreamingWriter, f32_to_bf16_u16
    from twindragon_htwist import (
        apply_column_gauge_to_downstream_batch_torch,
        compute_free_column_gauge_batch_torch,
        compute_gqa_vo_column_gauge_torch,
        generate_rht_signs_np,
        hadamard_matrix_np,
        optimize_global_residual_gauge_zero_cal_torch,
        optimize_gqa_vo_gauge_zero_cal_torch,
        optimize_swiglu_column_gauge_zero_cal_batch_torch,
        prepare_hessian_batch_torch,
        prepare_hessian_torch,
        quantize_htwist_batch_torch,
        quantize_htwist_torch,
        quantize_mxfp4_torch,
    )

    t0 = time.time()
    try:
        vol.reload()
    except Exception as e:
        print(f"[warn] vol.reload() skipped: {e}", flush=True)
    tag_suffix = f"__{cal_tag}" if cal_tag else ""
    fspr_tag = f"-{cal_tag}" if cal_tag else ""
    cell_cache = Path(CACHE_DIR) / "cal_results" / f"{model_key}__{profile}{tag_suffix}__{mode}.json"
    if cell_cache.exists():
        cached = json.loads(cell_cache.read_text())
        if (not export_tdgn) or (cached.get("fspr_path") and os.path.exists(cached["fspr_path"])):
            print(f"[cache hit] {model_key} {profile} {mode} -> WT2={cached['wt2_ppl_2048']}", flush=True)
            return cached

    hf_dir = _ensure_hf_model(model_key)
    device = torch.device("cuda")
    tokenizer = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    model = AutoModelForCausalLM.from_pretrained(
        hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    model.eval()
    cfg = model.config
    layers = model.model.layers
    n_layers = len(layers)
    n_exp = MODELS[model_key]["num_experts"]
    top_k = MODELS[model_key]["top_k"]
    norm_topk = bool(getattr(cfg, "norm_topk_prob", MODELS[model_key]["norm_topk_prob"]))
    experts0 = layers[0].mlp.experts
    fused_experts = hasattr(experts0, "gate_up_proj") and hasattr(experts0, "down_proj")
    moe_inter = int(
        getattr(cfg, "moe_intermediate_size", None)
        or (experts0.intermediate_dim if fused_experts else experts0[0].gate_proj.out_features)
    )
    rope_theta = float(
        getattr(cfg, "rope_theta", None)
        or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 10000.0)
    )

    writer: Optional[FsprV3StreamingWriter] = None
    fspr_out_path = ""
    fspr_tmp_path = ""
    q_global: Optional[torch.Tensor] = None
    zero_cal_gauge_stats: dict = {}

    if mode == "zero-cal-gauge":
        # Phase 1: 100% Data-Free Global Residual-Stream Orthogonal Gauge Q ∈ O(d)!
        # Exact functional invariance: folds RMSNorms to 1.0 and transforms h -> Q h.
        attn_k, head_k, exp_gu_k, exp_dn_k, exp_gs = PROFILES[profile]
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        if not tie_emb:
            h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)
            sample_layers = list(range(0, n_layers, max(1, n_layers // 12)))[:12]
            in_samples = []
            out_samples = []
            for sl in sample_layers:
                lay = layers[sl]
                bs_l = (sl + 1) * 1009
                g_in = lay.input_layernorm.weight.data.to(device=device, dtype=torch.float32)
                g_post = lay.post_attention_layernorm.weight.data.to(device=device, dtype=torch.float32)
                s_qkv = torch.from_numpy(generate_rht_signs_np(cfg.hidden_size, bs_l + 1)).to(device=device, dtype=torch.float32)
                wq_f = lay.self_attn.q_proj.weight.data.to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)
                in_samples.append((wq_f, attn_k, 128, s_qkv, 64, h64))
                s_o = torch.from_numpy(generate_rht_signs_np(lay.self_attn.o_proj.weight.shape[1], bs_l + 4)).to(device=device, dtype=torch.float32)
                wo_f = lay.self_attn.o_proj.weight.data.to(device=device, dtype=torch.float32)
                out_samples.append((wo_f, attn_k, 128, s_o, 64, h64))
                s_gu = torch.from_numpy(generate_rht_signs_np(cfg.hidden_size, bs_l + 5)).to(device=device, dtype=torch.float32)
                if fused_experts:
                    w_gu_s = lay.mlp.experts.gate_up_proj.data[:2].to(device=device, dtype=torch.float32).reshape(-1, cfg.hidden_size) * g_post.unsqueeze(0)
                    in_samples.append((w_gu_s, exp_gu_k, exp_gs, s_gu, 64, h64))
                    s_dn0 = torch.from_numpy(generate_rht_signs_np(moe_inter, bs_l + 100)).to(device=device, dtype=torch.float32)
                    w_dn_s = lay.mlp.experts.down_proj.data[0].to(device=device, dtype=torch.float32)
                    out_samples.append((w_dn_s, exp_dn_k, exp_gs, s_dn0, 64, h64))
            q_global, q_stats = optimize_global_residual_gauge_zero_cal_torch(
                in_samples, out_samples, cfg.hidden_size, steps=24, lr=0.35, seed=20260401
            )
            zero_cal_gauge_stats["global_q"] = q_stats
            print(
                f"  [{model_key} {profile} zero-cal-gauge] Global Q∈O({cfg.hidden_size}): "
                f"MSE id={q_stats['mse_identity']:.3e} -> had={q_stats['mse_hadamard']:.3e} -> "
                f"cayley={q_stats['mse_best']:.3e} (gain vs id: {q_stats['rel_gain_vs_id_pct']:+.2f}%, "
                f"ortho_err={q_stats['ortho_err']:.1e})",
                flush=True,
            )
            del in_samples, out_samples
            # Apply exact global Q to embed_tokens & folded (model.norm -> lm_head)
            g_fin = model.model.norm.weight.data.to(device=device, dtype=torch.float32)
            lm_rot = (model.lm_head.weight.data.to(device=device, dtype=torch.float32) * g_fin.unsqueeze(0)) @ q_global.T
            model.lm_head.weight.data.copy_(lm_rot.to(model.lm_head.weight.dtype).cpu())
            model.model.norm.weight.data.fill_(1.0)
            emb_rot = model.model.embed_tokens.weight.data.to(device=device, dtype=torch.float32) @ q_global.T
            model.model.embed_tokens.weight.data.copy_(emb_rot.to(model.model.embed_tokens.weight.dtype).cpu())
            del lm_rot, emb_rot
            torch.cuda.empty_cache()

    if mode not in ("bf16", "mxfp4"):
        attn_k, head_k, exp_gu_k, exp_dn_k, exp_gs = PROFILES[profile]
        if export_tdgn:
            fspr_out_path = f"{CACHE_DIR}/fspr/{model_key}-{profile}{fspr_tag}-{mode}.fspr"
            fspr_tmp_path = f"/tmp/{model_key}-{profile}{fspr_tag}-{mode}.fspr"
            writer = FsprV3StreamingWriter(fspr_tmp_path)
            # Quantize lm_head (no RHT so tied embeddings stay <1us lookup)
            head_w = model.lm_head.weight.data.to(device)
            res_head = quantize_htwist_torch(
                head_w, k_bits=head_k, group_size=128, rht_block_size=0, rht_seed=0,
                prepared_h=None, compute_dtype=torch.float32, return_packed=True,
            )
            model.lm_head.weight.data.copy_(torch.from_numpy(res_head.w_dequant).to(model.lm_head.weight.dtype))
            tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
            emb_u16 = None if tie_emb else f32_to_bf16_u16(model.model.embed_tokens.weight.data.to(torch.float32).cpu().numpy())
            head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
            writer.write_header(
                hidden_size=cfg.hidden_size,
                intermediate_size=cfg.intermediate_size,
                num_hidden_layers=n_layers,
                num_attention_heads=cfg.num_attention_heads,
                num_key_value_heads=cfg.num_key_value_heads,
                head_dim=head_dim,
                vocab_size=cfg.vocab_size,
                rms_norm_eps=float(getattr(cfg, "rms_norm_eps", MODELS[model_key]["default_eps"])),
                rope_theta=rope_theta,
                tie_word_embeddings=tie_emb,
                num_experts=n_exp,
                num_experts_per_tok=top_k,
                moe_intermediate_size=moe_inter,
                norm_topk_prob=norm_topk,
                embed_bf16_u16=emb_u16,
                lm_head_q={
                    "q_odd": res_head.q_odd,
                    "twists": res_head.twists,
                    "group_scales": res_head.group_scales,
                    "k_bits": head_k,
                    "group_size": 128,
                    "rht_signs": None,
                    "rht_block_size": 0,
                    "qmax": 63,
                },
                final_norm_f32=model.model.norm.weight.data.to(torch.float32).cpu().numpy(),
            )
            del head_w, res_head

    total_w = 0
    total_bits = 0.0

    if mode != "bf16":
        for l in range(n_layers):
            tl = time.time()
            layer = layers[l].to(device)
            base_seed = (l + 1) * 1009

            if mode == "mxfp4":
                for proj in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj, layer.self_attn.o_proj):
                    proj.weight.data.copy_(quantize_mxfp4_torch(proj.weight.data, 32))
                    total_w += proj.weight.numel(); total_bits += proj.weight.numel() * 4.25
                if fused_experts:
                    exps = layer.mlp.experts
                    for e in range(n_exp):
                        exps.gate_up_proj.data[e].copy_(quantize_mxfp4_torch(exps.gate_up_proj.data[e], 32))
                        exps.down_proj.data[e].copy_(quantize_mxfp4_torch(exps.down_proj.data[e], 32))
                    n_ew = exps.gate_up_proj.numel() + exps.down_proj.numel()
                    total_w += n_ew; total_bits += n_ew * 4.25
                else:
                    for e in range(n_exp):
                        exp = layer.mlp.experts[e]
                        for proj in (exp.gate_proj, exp.up_proj, exp.down_proj):
                            proj.weight.data.copy_(quantize_mxfp4_torch(proj.weight.data, 32))
                            total_w += proj.weight.numel(); total_bits += proj.weight.numel() * 4.25
                layer.to("cpu")
                continue

            attn_k, head_k, exp_gu_k, exp_dn_k, exp_gs = PROFILES[profile]
            is_gauge = mode in ("gauge-ldlq", "gauge-tr-ldlq", "gauge-v2-cd")
            is_gauge_v2 = mode == "gauge-v2-cd"
            # Bitwidth-adaptive A7-safe free-column gauge ratio (prevents A7 activation range blowup on H3/H4!)
            vo_max_ratio = (1.6 if attn_k >= 3 else 2.4) if is_gauge_v2 else 4.0
            ffn_max_ratio = (1.6 if exp_dn_k >= 3 else 2.5) if is_gauge_v2 else 4.0
            gauge_refine_cfg = (
                {
                    "steps": 100 if is_gauge_v2 else 30,
                    "mode": "trust_region_null" if mode == "gauge-tr-ldlq" else "unprojected",
                    "mu_ratio": 0.10,
                    "prox_lambda": 0.15 if mode == "gauge-tr-ldlq" else 0.0,
                    "refine_scales_h": True,
                    "scale_update_every": 25 if is_gauge_v2 else 15,
                    "cd_sweeps": 2 if is_gauge_v2 else 0,
                }
                if is_gauge
                else None
            )
            hdata = None
            if mode in ("imatrix-scale", "imatrix-ldlq", "full-ldlq", "gauge-ldlq", "gauge-tr-ldlq", "gauge-v2-cd"):
                hdata = torch.load(Path(hessian_dir) / f"layer_{l:02d}.pt", map_location=device, weights_only=False)

            def _make_prep(h_mat: Optional[torch.Tensor], diag_v: Optional[torch.Tensor], seed: int) -> Optional[dict]:
                if mode == "zero-calib":
                    return None
                if mode == "imatrix-ldlq":
                    assert diag_v is not None
                    h_d = torch.diag(torch.clamp(diag_v.to(torch.float32), min=1e-8))
                    return prepare_hessian_torch(h_d, rht_block_size=64, rht_seed=seed, damp_ratio=damp_ratio, compute_dtype=torch.float32)
                if mode in ("full-ldlq", "gauge-ldlq", "gauge-tr-ldlq", "gauge-v2-cd"):
                    assert h_mat is not None
                    hm = h_mat.to(torch.float32)
                    hm = 0.5 * (hm + hm.T)
                    return prepare_hessian_torch(hm, rht_block_size=64, rht_seed=seed, damp_ratio=damp_ratio, compute_dtype=torch.float32)
                return None

            def _quant_pack(
                w_t: torch.Tensor,
                k_b: int,
                gs: int,
                seed: int,
                prep: Optional[dict],
                diag_v: Optional[torch.Tensor],
                g_ref: Optional[dict] = None,
            ) -> Tuple[Optional[dict], torch.Tensor]:
                nonlocal total_w, total_bits
                r_n, c_n = w_t.shape
                total_w += r_n * c_n
                total_bits += r_n * c_n * (k_b + 0.25 + 16.0 / gs)
                need_pack = writer is not None
                if mode == "imatrix-scale":
                    q_o, tw_o, gsc, w_deq = _quantize_imatrix_scale_torch(w_t, diag_v, k_b, gs)
                    pack = (
                        {
                            "q_odd": q_o.cpu().numpy(),
                            "twists": tw_o.cpu().numpy(),
                            "group_scales": gsc.cpu().numpy(),
                            "k_bits": k_b,
                            "group_size": gs,
                            "rht_signs": None,
                            "rht_block_size": 0,
                            "qmax": 63,
                        }
                        if need_pack
                        else None
                    )
                    return pack, w_deq
                res = quantize_htwist_torch(
                    w_t, k_bits=k_b, group_size=gs, rht_block_size=64, rht_seed=seed,
                    prepared_h=prep, compute_dtype=torch.float32, return_packed=need_pack,
                    gauge_refine=g_ref,
                )
                pack = (
                    {
                        "q_odd": res.q_odd,
                        "twists": res.twists,
                        "group_scales": res.group_scales,
                        "k_bits": k_b,
                        "group_size": gs,
                        "rht_signs": res.rht_signs,
                        "rht_block_size": 64,
                        "qmax": 63,
                    }
                    if need_pack
                    else None
                )
                return pack, torch.from_numpy(res.w_dequant).to(device=w_t.device, dtype=w_t.dtype)

            # 0) Zero-Calibration Architectural Gauge Transform (100% data-free exact functional invariance!)
            if mode == "zero-cal-gauge" and q_global is not None:
                qt = q_global.T
                g_in = layer.input_layernorm.weight.data.to(torch.float32)
                for p_in in (layer.self_attn.q_proj, layer.self_attn.k_proj, layer.self_attn.v_proj):
                    wf = (p_in.weight.data.to(torch.float32) * g_in.unsqueeze(0)) @ qt
                    p_in.weight.data.copy_(wf.to(p_in.weight.dtype))
                layer.input_layernorm.weight.data.fill_(1.0)
                wo_rot = q_global @ layer.self_attn.o_proj.weight.data.to(torch.float32)
                layer.self_attn.o_proj.weight.data.copy_(wo_rot.to(layer.self_attn.o_proj.weight.dtype))

                g_post = layer.post_attention_layernorm.weight.data.to(torch.float32)
                rw = (layer.mlp.gate.weight.data.to(torch.float32) * g_post.unsqueeze(0)) @ qt
                layer.mlp.gate.weight.data.copy_(rw.to(layer.mlp.gate.weight.dtype))
                if fused_experts:
                    exps_m = layer.mlp.experts
                    for e0_r in range(0, n_exp, 32):
                        e1_r = min(e0_r + 32, n_exp)
                        gu_r = (exps_m.gate_up_proj.data[e0_r:e1_r].to(torch.float32) * g_post.view(1, 1, -1)) @ qt
                        exps_m.gate_up_proj.data[e0_r:e1_r].copy_(gu_r.to(exps_m.gate_up_proj.dtype))
                        dn_r = torch.matmul(q_global.unsqueeze(0), exps_m.down_proj.data[e0_r:e1_r].to(torch.float32))
                        exps_m.down_proj.data[e0_r:e1_r].copy_(dn_r.to(exps_m.down_proj.dtype))
                else:
                    for e_idx in range(n_exp):
                        exp_m = layer.mlp.experts[e_idx]
                        for p_e in (exp_m.gate_proj, exp_m.up_proj):
                            wf = (p_e.weight.data.to(torch.float32) * g_post.unsqueeze(0)) @ qt
                            p_e.weight.data.copy_(wf.to(p_e.weight.dtype))
                        dn_r = q_global @ exp_m.down_proj.weight.data.to(torch.float32)
                        exp_m.down_proj.weight.data.copy_(dn_r.to(exp_m.down_proj.weight.dtype))
                layer.post_attention_layernorm.weight.data.fill_(1.0)

            # 1) Attention Q/K/V + O (with Exact GQA Gauge on v_proj <-> o_proj!)
            wq, wk, wv = layer.self_attn.q_proj.weight.data, layer.self_attn.k_proj.weight.data, layer.self_attn.v_proj.weight.data
            wo = layer.self_attn.o_proj.weight.data
            h_o_cur = hdata["h_o"].to(torch.float32) if hdata is not None else None
            if mode == "zero-cal-gauge":
                n_q_h = int(cfg.num_attention_heads)
                n_kv_h = int(cfg.num_key_value_heads)
                hd_a = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q_h))
                h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)
                s_qkv_t = torch.from_numpy(generate_rht_signs_np(wq.shape[1], base_seed + 1)).to(device=device, dtype=torch.float32)
                s_o_t = torch.from_numpy(generate_rht_signs_np(wo.shape[1], base_seed + 4)).to(device=device, dtype=torch.float32)
                wv_work, wo_work, _, _ = optimize_gqa_vo_gauge_zero_cal_torch(
                    wv, wo, n_q_h, n_kv_h, hd_a,
                    k_bits=attn_k, group_size=128,
                    rht_v=(s_qkv_t, 64, h64), rht_o=(s_o_t, 64, h64),
                    steps=16, lr_ortho=0.30, lr_scale=0.12, max_ratio=2.0, seed=base_seed + 77,
                )
            elif is_gauge and h_o_cur is not None:
                n_q_h = int(cfg.num_attention_heads)
                n_kv_h = int(cfg.num_key_value_heads)
                hd_a = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q_h))
                s_v, s_o = compute_gqa_vo_column_gauge_torch(
                    wo, h_o_cur, n_q_h, n_kv_h, hd_a, alpha=0.5, max_ratio=vo_max_ratio
                )
                wv_work = (wv.to(torch.float32) * s_v.unsqueeze(-1)).to(wv.dtype)
                wo_work = (wo.to(torch.float32) / s_o.unsqueeze(0)).to(wo.dtype)
                h_o_cur = h_o_cur * s_o.unsqueeze(1) * s_o.unsqueeze(0)
            else:
                wv_work = wv
                wo_work = wo

            prep_attn = _make_prep(
                hdata["h_attn"] if hdata else None,
                hdata["d_attn"] if hdata else None,
                base_seed + 1,
            )
            rq, rk, rv = wq.shape[0], wk.shape[0], wv_work.shape[0]
            qkv_pack, qkv_deq = _quant_pack(
                torch.cat([wq, wk, wv_work], dim=0), attn_k, 128, base_seed + 1,
                prep_attn, hdata["d_attn"] if hdata else None, g_ref=gauge_refine_cfg,
            )
            wq.copy_(qkv_deq[:rq]); wk.copy_(qkv_deq[rq : rq + rk]); wv.copy_(qkv_deq[rq + rk :])
            def _slice_pack(pk: Optional[dict], r0: int, r1: int) -> Optional[dict]:
                if pk is None:
                    return None
                return {
                    **pk,
                    "q_odd": pk["q_odd"][r0:r1],
                    "twists": pk["twists"][r0:r1],
                    "group_scales": pk["group_scales"][r0:r1],
                }
            q_pk = _slice_pack(qkv_pack, 0, rq)
            k_pk = _slice_pack(qkv_pack, rq, rq + rk)
            v_pk = _slice_pack(qkv_pack, rq + rk, rq + rk + rv)

            # 2) Attention O projection
            prep_o = _make_prep(
                h_o_cur,
                hdata["d_o"] if hdata else None,
                base_seed + 4,
            )
            o_pk, o_deq = _quant_pack(
                wo_work, attn_k, 128, base_seed + 4,
                prep_o, hdata["d_o"] if hdata else None, g_ref=gauge_refine_cfg,
            )
            wo.copy_(o_deq)

            # 3) Routed MoE Experts with empirical-Bayes shrinkage toward layer-mean Hessian!
            exp_packs = []
            h_gu_mean = hdata["h_gu_mean"].to(torch.float32) if hdata else None
            h_dn_mean = hdata["h_dn_mean"].to(torch.float32) if hdata else None
            d_gu_mean = torch.diag(h_gu_mean) if h_gu_mean is not None else None
            d_dn_mean = torch.diag(h_dn_mean) if h_dn_mean is not None else None

            exps_mod = layer.mlp.experts
            if mode == "zero-cal-gauge" and fused_experts:
                # Phase 3: 100% Data-Free Batched SwiGLU Free-Column Gauge (up_proj <-> down_proj)
                # + fast zero-calibration H-Twist quantization across all 128 MoE experts!
                ri = int(exps_mod.intermediate_dim)
                h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)
                exp_bsz = 32
                for e0 in range(0, n_exp, exp_bsz):
                    e1 = min(e0 + exp_bsz, n_exp)
                    w_dn_b = exps_mod.down_proj.data[e0:e1]
                    # Use shared representative RHT-64 for fast batched column-gauge optimization
                    s_dn_rep = torch.from_numpy(generate_rht_signs_np(ri, base_seed + 100 + e0)).to(device=device, dtype=torch.float32)
                    s_ffn_b = optimize_swiglu_column_gauge_zero_cal_batch_torch(
                        w_dn_b, k_bits=exp_dn_k, group_size=exp_gs,
                        rht_signs_t=s_dn_rep, rht_block_size=64, h_mat=h64,
                        max_ratio=2.0, steps=10, lr=0.12,
                    )
                    for idx_b, e in enumerate(range(e0, e1)):
                        sf = s_ffn_b[idx_b]
                        gu_w = exps_mod.gate_up_proj.data[e].clone()
                        gu_w[ri:, :] = (gu_w[ri:, :].to(torch.float32) * sf.unsqueeze(-1)).to(gu_w.dtype)
                        dn_w = (exps_mod.down_proj.data[e].to(torch.float32) / sf.unsqueeze(0)).to(w_dn_b.dtype)

                        gu_pk, gu_deq = _quant_pack(gu_w, exp_gu_k, exp_gs, base_seed + 5, None, None)
                        exps_mod.gate_up_proj.data[e].copy_(gu_deq)
                        dn_pk, dn_deq = _quant_pack(dn_w, exp_dn_k, exp_gs, base_seed + 100 + e, None, None)
                        exps_mod.down_proj.data[e].copy_(dn_deq)
                        if writer is not None:
                            exp_packs.append((_slice_pack(gu_pk, 0, ri), _slice_pack(gu_pk, ri, 2 * ri), dn_pk))
            elif mode in ("imatrix-ldlq", "full-ldlq", "gauge-ldlq", "gauge-tr-ldlq", "gauge-v2-cd") and fused_experts:
                # Batched GPU Block-4 LDLQ (+ Exact SwiGLU Column Gauge + Soft H-Twist Refiner + Exact 4D CD!)
                exp_bsz = 16 if model_key == "olmoe" else 32
                ri = int(exps_mod.intermediate_dim)
                need_pack = writer is not None
                for e0 in range(0, n_exp, exp_bsz):
                    e1 = min(e0 + exp_bsz, n_exp)
                    bsz = e1 - e0
                    ng_t = torch.tensor(hdata["n_gu"][e0:e1], device=device, dtype=torch.float32)
                    nd_t = torch.tensor(hdata["n_dn"][e0:e1], device=device, dtype=torch.float32)
                    wg_eb = ng_t / (ng_t + shrinkage_tau)
                    wd_eb = nd_t / (nd_t + shrinkage_tau)
                    if mode in ("full-ldlq", "gauge-ldlq", "gauge-tr-ldlq", "gauge-v2-cd"):
                        h_gu_b = wg_eb.view(bsz, 1, 1) * hdata["h_gu"][e0:e1].to(torch.float32) + (1.0 - wg_eb.view(bsz, 1, 1)) * h_gu_mean.unsqueeze(0)
                        h_dn_b = wd_eb.view(bsz, 1, 1) * hdata["h_dn"][e0:e1].to(torch.float32) + (1.0 - wd_eb.view(bsz, 1, 1)) * h_dn_mean.unsqueeze(0)
                    else:
                        d_gu_b = wg_eb.view(bsz, 1) * hdata["d_gu"][e0:e1].to(torch.float32) + (1.0 - wg_eb.view(bsz, 1)) * d_gu_mean.unsqueeze(0)
                        d_dn_b = wd_eb.view(bsz, 1) * hdata["d_dn"][e0:e1].to(torch.float32) + (1.0 - wd_eb.view(bsz, 1)) * d_dn_mean.unsqueeze(0)
                        h_gu_b = torch.diag_embed(torch.clamp(d_gu_b, min=1e-8))
                        h_dn_b = torch.diag_embed(torch.clamp(d_dn_b, min=1e-8))

                    w_gu_b = exps_mod.gate_up_proj.data[e0:e1]
                    w_dn_b = exps_mod.down_proj.data[e0:e1]
                    if is_gauge:
                        # Exact SwiGLU Free-Column Gauge across all B experts simultaneously:
                        # up_proj[e, i, :] *= s[e, i] (FREE in row scales!), down_proj[e, :, i] /= s[e, i]!
                        s_ffn_b = compute_free_column_gauge_batch_torch(w_dn_b, h_dn_b, alpha=0.5, max_ratio=ffn_max_ratio)
                        w_gu_work = w_gu_b.clone()
                        w_gu_work[:, ri:, :] = (w_gu_work[:, ri:, :].to(torch.float32) * s_ffn_b.unsqueeze(-1)).to(w_gu_b.dtype)
                        w_dn_work, h_dn_b = apply_column_gauge_to_downstream_batch_torch(w_dn_b, h_dn_b, s_ffn_b)
                    else:
                        w_gu_work = w_gu_b
                        w_dn_work = w_dn_b

                    # Gate+Up batch (all share base_seed + 5!)
                    prep_gu_b = prepare_hessian_batch_torch(
                        h_gu_b, rht_block_size=64, rht_seeds=[base_seed + 5] * bsz,
                        damp_ratio=damp_ratio, compute_dtype=torch.float32,
                    )
                    res_gu_list = quantize_htwist_batch_torch(
                        w_gu_work, prep_gu_b, k_bits=exp_gu_k, group_size=exp_gs,
                        compute_dtype=torch.float32, return_packed=need_pack,
                        gauge_refine=gauge_refine_cfg,
                    )
                    gu_deq_b = torch.stack(
                        [torch.from_numpy(r.w_dequant) for r in res_gu_list], dim=0
                    ).to(device=device, dtype=w_gu_b.dtype)
                    exps_mod.gate_up_proj.data[e0:e1].copy_(gu_deq_b)
                    n_gu_w = w_gu_b.numel()
                    total_w += n_gu_w
                    total_bits += n_gu_w * (exp_gu_k + 0.25 + 16.0 / exp_gs)
                    del prep_gu_b, h_gu_b, gu_deq_b, w_gu_work

                    # Down batch (per-expert RHT seed base_seed + 100 + e!)
                    prep_dn_b = prepare_hessian_batch_torch(
                        h_dn_b, rht_block_size=64, rht_seeds=[base_seed + 100 + e for e in range(e0, e1)],
                        damp_ratio=damp_ratio, compute_dtype=torch.float32,
                    )
                    res_dn_list = quantize_htwist_batch_torch(
                        w_dn_work, prep_dn_b, k_bits=exp_dn_k, group_size=exp_gs,
                        compute_dtype=torch.float32, return_packed=need_pack,
                        gauge_refine=gauge_refine_cfg,
                    )
                    dn_deq_b = torch.stack(
                        [torch.from_numpy(r.w_dequant) for r in res_dn_list], dim=0
                    ).to(device=device, dtype=w_dn_b.dtype)
                    exps_mod.down_proj.data[e0:e1].copy_(dn_deq_b)
                    n_dn_w = w_dn_b.numel()
                    total_w += n_dn_w
                    total_bits += n_dn_w * (exp_dn_k + 0.25 + 16.0 / exp_gs)
                    del prep_dn_b, h_dn_b, dn_deq_b, w_dn_work

                    if writer is not None:
                        for r_gu, r_dn in zip(res_gu_list, res_dn_list):
                            gu_pk = {
                                "q_odd": r_gu.q_odd,
                                "twists": r_gu.twists,
                                "group_scales": r_gu.group_scales,
                                "k_bits": exp_gu_k,
                                "group_size": exp_gs,
                                "rht_signs": r_gu.rht_signs,
                                "rht_block_size": 64,
                                "qmax": 63,
                            }
                            dn_pk = {
                                "q_odd": r_dn.q_odd,
                                "twists": r_dn.twists,
                                "group_scales": r_dn.group_scales,
                                "k_bits": exp_dn_k,
                                "group_size": exp_gs,
                                "rht_signs": r_dn.rht_signs,
                                "rht_block_size": 64,
                                "qmax": 63,
                            }
                            exp_packs.append((_slice_pack(gu_pk, 0, ri), _slice_pack(gu_pk, ri, 2 * ri), dn_pk))
            else:
                for e in range(n_exp):
                    # Empirical-Bayes shrunk H_gu[e] & H_dn[e]
                    h_gu_e = d_gu_e = h_dn_e = d_dn_e = None
                    if hdata is not None:
                        ng = float(hdata["n_gu"][e])
                        nd = float(hdata["n_dn"][e])
                        wg_eb = ng / (ng + shrinkage_tau) if (ng + shrinkage_tau) > 0 else 0.0
                        wd_eb = nd / (nd + shrinkage_tau) if (nd + shrinkage_tau) > 0 else 0.0
                        if mode == "full-ldlq":
                            h_gu_e = wg_eb * hdata["h_gu"][e].to(torch.float32) + (1.0 - wg_eb) * h_gu_mean
                            h_dn_e = wd_eb * hdata["h_dn"][e].to(torch.float32) + (1.0 - wd_eb) * h_dn_mean
                        else:
                            d_gu_e = wg_eb * hdata["d_gu"][e].to(torch.float32) + (1.0 - wg_eb) * d_gu_mean
                            d_dn_e = wd_eb * hdata["d_dn"][e].to(torch.float32) + (1.0 - wd_eb) * d_dn_mean

                    # Gate + Up share ONE RHT seed (`base_seed + 5`, matching Metal GPU MoE!) and ONE Hessian!
                    prep_gu = _make_prep(h_gu_e, d_gu_e, base_seed + 5)
                    if fused_experts:
                        ri = int(exps_mod.intermediate_dim)
                        gu_pk, gu_deq = _quant_pack(
                            exps_mod.gate_up_proj.data[e], exp_gu_k, exp_gs, base_seed + 5, prep_gu, d_gu_e,
                        )
                        exps_mod.gate_up_proj.data[e].copy_(gu_deq)

                        prep_dn = _make_prep(h_dn_e, d_dn_e, base_seed + 100 + e)
                        dn_pk, dn_deq = _quant_pack(
                            exps_mod.down_proj.data[e], exp_dn_k, exp_gs, base_seed + 100 + e, prep_dn, d_dn_e,
                        )
                        exps_mod.down_proj.data[e].copy_(dn_deq)
                    else:
                        exp = exps_mod[e]
                        wg_w, wu_w = exp.gate_proj.weight.data, exp.up_proj.weight.data
                        ri = wg_w.shape[0]
                        gu_pk, gu_deq = _quant_pack(
                            torch.cat([wg_w, wu_w], dim=0), exp_gu_k, exp_gs, base_seed + 5, prep_gu, d_gu_e,
                        )
                        wg_w.copy_(gu_deq[:ri]); wu_w.copy_(gu_deq[ri:])

                        prep_dn = _make_prep(h_dn_e, d_dn_e, base_seed + 100 + e)
                        dn_pk, dn_deq = _quant_pack(
                            exp.down_proj.weight.data, exp_dn_k, exp_gs, base_seed + 100 + e, prep_dn, d_dn_e,
                        )
                        exp.down_proj.weight.data.copy_(dn_deq)

                    if writer is not None:
                        exp_packs.append((_slice_pack(gu_pk, 0, ri), _slice_pack(gu_pk, ri, 2 * ri), dn_pk))

            if writer is not None:
                qn = layer.self_attn.q_norm.weight.data.to(torch.float32).cpu().numpy() if hasattr(layer.self_attn, "q_norm") and layer.self_attn.q_norm is not None else None
                kn = layer.self_attn.k_norm.weight.data.to(torch.float32).cpu().numpy() if hasattr(layer.self_attn, "k_norm") and layer.self_attn.k_norm is not None else None
                writer.write_moe_layer(
                    input_norm=layer.input_layernorm.weight.data.to(torch.float32).cpu().numpy(),
                    post_attn_norm=layer.post_attention_layernorm.weight.data.to(torch.float32).cpu().numpy(),
                    q_norm=qn,
                    k_norm=kn,
                    q_proj=q_pk,
                    k_proj=k_pk,
                    v_proj=v_pk,
                    o_proj=o_pk,
                    num_experts=n_exp,
                    top_k=top_k,
                    norm_topk_prob=norm_topk,
                    router_gate_f32=layer.mlp.gate.weight.data.to(torch.float32).cpu().numpy(),
                    experts=exp_packs,
                )

            layer.to("cpu")
            del hdata
            torch.cuda.empty_cache()
            if l == 0 or (l + 1) % 8 == 0 or l == n_layers - 1:
                print(f"  [{model_key} {profile} {mode}] quantized L{l+1}/{n_layers} ({time.time()-tl:.1f}s/L)", flush=True)

        if writer is not None:
            writer.close()
            Path(fspr_out_path).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fspr_tmp_path, fspr_out_path)
            os.remove(fspr_tmp_path)
            vol.commit()
            print(f"  Exported native .fspr v3 -> {fspr_out_path} ({os.path.getsize(fspr_out_path)/(1024**3):.2f} GiB)", flush=True)

    qt_s = time.time() - t0
    torch.cuda.empty_cache()
    model.to(device)
    ppl_2048 = _eval_wt2_sliding(model, tokenizer, "cuda", seqlen=2048, stride=512)
    ppl_4x512 = _eval_wt2_4x512(model, tokenizer, "cuda", chunks=4, ctx=512)
    print(f"  => [{model_key} {profile} {mode}] WT2(2048)={ppl_2048:.4f} | WT2(4x512)={ppl_4x512:.4f} (qt={qt_s:.1f}s)", flush=True)

    lmeval_scores = {}
    if run_lmeval:
        torch.cuda.empty_cache()
        bs = 16 if model_key == "olmoe" else 2
        lmeval_scores = _run_lmeval(
            model, tokenizer,
            tasks=["arc_challenge", "hellaswag", "piqa", "winogrande"],
            batch_size=bs,
            limit=lmeval_limit,
        )
        print(f"  => [{model_key} {profile} {mode}] lm-eval={lmeval_scores}", flush=True)

    bpw = (total_bits / total_w) if total_w > 0 else 16.0
    result = {
        "model": model_key,
        "profile": profile,
        "mode": mode,
        "body_bpw": round(bpw, 2),
        "wt2_ppl_2048": round(ppl_2048, 4),
        "wt2_ppl_4x512": round(ppl_4x512, 4),
        "lm_eval": lmeval_scores,
        "quant_s": round(qt_s, 1),
        "fspr_path": fspr_out_path,
    }
    cell_cache.parent.mkdir(parents=True, exist_ok=True)
    cell_cache.write_text(json.dumps(result, indent=2))
    vol.commit()
    return result


@app.function(volumes={CACHE_DIR: vol}, gpu="L40S", memory=64 * 1024, timeout=3600)
def stage0_olmoe(cal_samples: int = 128, cal_seqlen: int = 2048, cal_mix: str = "c4") -> dict:
    return _collect_hessians_impl("olmoe", cal_samples, cal_seqlen, cal_mix=cal_mix)


@app.function(volumes={CACHE_DIR: vol}, gpu="L40S", memory=64 * 1024, timeout=3600)
def eval_olmoe_cell(
    mode: str, profile: str, hessian_dir: str,
    run_lmeval: bool = True, export_tdgn: bool = False, cal_tag: str = "",
) -> dict:
    return _eval_cal_cell_impl(
        "olmoe", mode, profile, hessian_dir,
        shrinkage_tau=256.0, damp_ratio=0.05,
        run_lmeval=run_lmeval, lmeval_limit=300, export_tdgn=export_tdgn, cal_tag=cal_tag,
    )


@app.function(volumes={CACHE_DIR: vol}, gpu="A100-80GB", memory=96 * 1024, timeout=7200)
def stage0_qwen30b(cal_samples: int = 128, cal_seqlen: int = 2048, cal_mix: str = "c4") -> dict:
    return _collect_hessians_impl("qwen3-30b-a3b", cal_samples, cal_seqlen, cal_mix=cal_mix)


@app.function(volumes={CACHE_DIR: vol}, gpu="A100-80GB", memory=96 * 1024, timeout=7200)
def eval_qwen30b_cell(
    mode: str, profile: str, hessian_dir: str,
    run_lmeval: bool = True, export_tdgn: bool = False, cal_tag: str = "",
) -> dict:
    return _eval_cal_cell_impl(
        "qwen3-30b-a3b", mode, profile, hessian_dir,
        shrinkage_tau=256.0, damp_ratio=0.05,
        run_lmeval=run_lmeval, lmeval_limit=300, export_tdgn=export_tdgn, cal_tag=cal_tag,
    )


@app.local_entrypoint()
def main(stage: str = "all", cal_samples: int = 128, cal_seqlen: int = 2048, cal_mix: str = "c4"):
    results: Dict[str, object] = {}

    if stage == "qwen30b-gauge-v2":
        # Track A: Deep Converged Gauge Descent v2 (100-step Soft H-Twist + 4 exact GxG H-scale solves
        # + 2-sweep Exact Discrete 4D Hurwitz CD polish + A7-safe adaptive column gauge!) on cached mixed Hessians!
        qwen_cov = stage0_qwen30b.remote(cal_samples, cal_seqlen, "mixed")
        qhdir = qwen_cov["hessian_dir"]
        calls = [
            eval_qwen30b_cell.spawn("gauge-v2-cd", "moe-h34", qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("gauge-v2-cd", "moe-h3",  qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("gauge-v2-cd", "moe-h23", qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("gauge-v2-cd", "moe-h2",  qhdir, False, True, "mixed"),
        ]
        rows = [c.get() for c in calls]
        results = {"stage0_qwen30b_mixed": qwen_cov, "qwen30b_gauge_v2_cd": rows}
        print("\n=== QWEN3-30B-A3B GAUGE-V2-CD RESULTS ===\n" + json.dumps(rows, indent=2), flush=True)
        out_json = REPO_ROOT / "docs" / "qwen30b_gauge_v2_cd_results.json"
        out_json.write_text(json.dumps(results, indent=2))
        print(f"\nSaved gauge-v2-cd manifest -> {out_json}", flush=True)
        return

    if stage == "qwen30b-zero-cal-gauge":
        # 100% DATA-FREE Architectural Gauge Descent (zero Hessians, zero calibration tokens!):
        # Global Q ∈ O(2048) + per-KV-head R_{l,h} ∈ O(128) + GQA & SwiGLU free-column gauges
        # + plain zero-calib baselines exported to native .fspr v3 for real-engine evaluation!
        calls = [
            eval_qwen30b_cell.spawn("zero-calib",     "moe-h34", "", False, True),
            eval_qwen30b_cell.spawn("zero-cal-gauge", "moe-h34", "", False, True),
            eval_qwen30b_cell.spawn("zero-calib",     "moe-h3",  "", False, True),
            eval_qwen30b_cell.spawn("zero-cal-gauge", "moe-h3",  "", False, True),
            eval_qwen30b_cell.spawn("zero-calib",     "moe-h23", "", False, True),
            eval_qwen30b_cell.spawn("zero-cal-gauge", "moe-h23", "", False, True),
            eval_qwen30b_cell.spawn("zero-calib",     "moe-h2",  "", False, True),
            eval_qwen30b_cell.spawn("zero-cal-gauge", "moe-h2",  "", False, True),
        ]
        rows = [c.get() for c in calls]
        results = {"qwen30b_zero_cal_gauge": rows}
        print("\n=== QWEN3-30B-A3B ZERO-CALIBRATION ARCHITECTURAL GAUGE DESCENT ===\n"
              + json.dumps(rows, indent=2), flush=True)
        out_json = REPO_ROOT / "docs" / "qwen30b_zero_cal_gauge_results.json"
        out_json.write_text(json.dumps(results, indent=2))
        print(f"\nSaved zero-cal-gauge summary -> {out_json}", flush=True)
        return

    if stage == "qwen30b-mixed":
        # Balanced 4-pillar calibration (25% C4 prose + 25% code + 25% OpenThoughts <think> reasoning
        # + 12.5% MetaMathQA + 12.5% UltraChat) -> quantize & export .fspr v3 for real-engine eval!
        qwen_cov = stage0_qwen30b.remote(cal_samples, cal_seqlen, "mixed")
        qhdir = qwen_cov["hessian_dir"]
        print("\n=== STAGE 0 QWEN3-30B-A3B MIXED (PROSE+CODE+REASONING+MATH/CHAT) HESSIANS ===\n"
              + json.dumps(qwen_cov, indent=2), flush=True)
        calls = [
            eval_qwen30b_cell.spawn("full-ldlq",  "moe-h34", qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("gauge-ldlq", "moe-h34", qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("full-ldlq",  "moe-h3",  qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("gauge-ldlq", "moe-h3",  qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("full-ldlq",  "moe-h23", qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("gauge-ldlq", "moe-h23", qhdir, False, True, "mixed"),
            eval_qwen30b_cell.spawn("gauge-ldlq", "moe-h2",  qhdir, False, True, "mixed"),
        ]
        rows = [c.get() for c in calls]
        results = {"stage0_qwen30b_mixed": qwen_cov, "qwen30b_mixed": rows}
        print("\n=== QWEN3-30B-A3B MIXED-CAL EXPORT COMPLETE ===\n" + json.dumps(rows, indent=2), flush=True)
        out_json = REPO_ROOT / "docs" / "qwen30b_mixed_cal_results.json"
        out_json.write_text(json.dumps(results, indent=2))
        print(f"\nSaved mixed-cal quantization manifest -> {out_json}", flush=True)
        return

    if stage == "qwen30b-gauge":
        # Fast-path: use cached C4 Hessians on Modal Volume `/cache/hessians/qwen3-30b-a3b_c4_128x2048`
        # and fan out Exact Free-Column Gauge + Block-4 LDLQ + Soft H-Twist Refiner across A100-80GB GPUs!
        qwen_cov = stage0_qwen30b.remote(cal_samples, cal_seqlen, cal_mix)
        qhdir = qwen_cov["hessian_dir"]
        cal_tag = "" if cal_mix == "c4" else cal_mix
        print("\n=== STAGE 0 QWEN3-30B-A3B HESSIANS ===\n" + json.dumps(qwen_cov, indent=2), flush=True)
        gauge_calls = [
            eval_qwen30b_cell.spawn("gauge-ldlq", "moe-h34", qhdir, True, True, cal_tag),
            eval_qwen30b_cell.spawn("gauge-ldlq", "moe-h3",  qhdir, True, True, cal_tag),
            eval_qwen30b_cell.spawn("gauge-ldlq", "moe-h23", qhdir, True, True, cal_tag),
            eval_qwen30b_cell.spawn("gauge-ldlq", "moe-h2",  qhdir, True, True, cal_tag),
        ]
        gauge_rows = [c.get() for c in gauge_calls]
        results = {"stage0_qwen30b": qwen_cov, "qwen30b_gauge": gauge_rows}
        print("\n=== QWEN3-30B-A3B GAUGE DESCENT RESULTS ===\n" + json.dumps(gauge_rows, indent=2), flush=True)
        out_json = REPO_ROOT / "docs" / "qwen30b_gauge_results.json"
        out_json.write_text(json.dumps(results, indent=2))
        print(f"\nSaved Qwen3-30B-A3B Gauge Descent summary -> {out_json}", flush=True)
        return

    # Launch Stage 0 Hessian collection for OLMoE & Qwen3-30B-A3B AND OLMoE reference baselines IN PARALLEL!
    olmoe_h_call = stage0_olmoe.spawn(cal_samples, cal_seqlen) if stage in ("all", "olmoe") else None
    qwen_h_call = stage0_qwen30b.spawn(cal_samples, cal_seqlen) if stage in ("all", "qwen30b") else None

    olmoe_ref_calls = []
    if stage in ("all", "olmoe"):
        # Reference + zero-calib cells don't even need Hessians -> start IMMEDIATELY in parallel!
        for mode, prof in [
            ("bf16", "bf16"),
            ("mxfp4", "mxfp4"),
            ("zero-calib", "moe-h34"),
            ("zero-calib", "moe-h3"),
            ("zero-calib", "moe-h23"),
        ]:
            olmoe_ref_calls.append(eval_olmoe_cell.spawn(mode, prof, "", True, False))

    qwen_ref_calls = []
    if stage in ("all", "qwen30b"):
        qwen_ref_calls.append(eval_qwen30b_cell.spawn("bf16", "bf16", "", True, False))
        qwen_ref_calls.append(eval_qwen30b_cell.spawn("mxfp4", "mxfp4", "", True, False))
        qwen_ref_calls.append(eval_qwen30b_cell.spawn("zero-calib", "moe-h34", "", True, False))
        qwen_ref_calls.append(eval_qwen30b_cell.spawn("zero-calib", "moe-h3", "", True, False))
        qwen_ref_calls.append(eval_qwen30b_cell.spawn("zero-calib", "moe-h23", "", True, False))

    # As soon as OLMoE Stage 0 finishes (~2 min), immediately fan out ALL calibrated OLMoE cells in parallel!
    olmoe_cal_calls = []
    if olmoe_h_call is not None:
        olmoe_cov = olmoe_h_call.get()
        results["stage0_olmoe"] = olmoe_cov
        print("\n=== STAGE 0 OLMoE COVERAGE ===\n" + json.dumps(olmoe_cov, indent=2), flush=True)
        hdir = olmoe_cov["hessian_dir"]
        for mode, prof, exp in [
            ("imatrix-scale", "moe-h3",  False),
            ("imatrix-scale", "moe-h23", False),
            ("imatrix-ldlq",  "moe-h3",  False),
            ("imatrix-ldlq",  "moe-h23", False),
            ("full-ldlq",     "moe-h4",  False),
            ("full-ldlq",     "moe-h34", True),
            ("full-ldlq",     "moe-h3",  True),
            ("full-ldlq",     "moe-h23", True),
            ("full-ldlq",     "moe-h2",  True),
        ]:
            olmoe_cal_calls.append(eval_olmoe_cell.spawn(mode, prof, hdir, True, exp))

    # As soon as Qwen3-30B-A3B Stage 0 finishes, immediately fan out calibrated 30B cells in parallel!
    qwen_cal_calls = []
    if qwen_h_call is not None:
        qwen_cov = qwen_h_call.get()
        results["stage0_qwen30b"] = qwen_cov
        print("\n=== STAGE 0 QWEN3-30B-A3B COVERAGE ===\n" + json.dumps(qwen_cov, indent=2), flush=True)
        qhdir = qwen_cov["hessian_dir"]
        for mode, prof, exp in [
            ("imatrix-ldlq", "moe-h3",  False),
            ("full-ldlq",    "moe-h34", True),
            ("full-ldlq",    "moe-h3",  True),
            ("full-ldlq",    "moe-h23", True),
        ]:
            qwen_cal_calls.append(eval_qwen30b_cell.spawn(mode, prof, qhdir, True, exp))

    if olmoe_ref_calls or olmoe_cal_calls:
        olmoe_rows = [c.get() for c in olmoe_ref_calls] + [c.get() for c in olmoe_cal_calls]
        results["olmoe_ablation"] = olmoe_rows
        print("\n=== STAGE 1 OLMoE ABLATION RESULTS ===\n" + json.dumps(olmoe_rows, indent=2), flush=True)

    if qwen_ref_calls or qwen_cal_calls:
        qwen_rows = [c.get() for c in qwen_ref_calls] + [c.get() for c in qwen_cal_calls]
        results["qwen30b_ablation"] = qwen_rows
        print("\n=== STAGE 2 QWEN3-30B-A3B RESULTS ===\n" + json.dumps(qwen_rows, indent=2), flush=True)

    out_json = REPO_ROOT / "docs" / "cal_ablation_results.json"
    out_json.write_text(json.dumps(results, indent=2))
    print(f"\nSaved complete calibration ablation summary -> {out_json}", flush=True)

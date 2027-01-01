#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Best-Recipe End-to-End Polytope & H-Twist Fleet ("All Ships") on Modal H100s
for `Qwen/Qwen3-30B-A3B` -> native `.fspr` v3 + Real-Engine CUDA `rt_v1` Eval!

Combines every high-leverage quality upgrade we identified:
  1. **6-Pillar Strictly Leak-Free Calibration Corpus (`512 x 2048`)** with TWO domain mixes:
     - `mix_bal`:  20% FineWeb-Edu STEM, 15% C4 prose, 20% Python+Multi-lang Code,
                   15% OpenThoughts `<think>` reasoning, 15% MetaMathQA, 15% UltraChat+SciQ
     - `mix_stem`: 25% FineWeb-Edu STEM, 10% C4 prose, 25% Code, 20% Reasoning, 15% Math, 5% Chat/SciQ
  2. **Stage 1: 2x Deeper Hessians (`256 x 2048` = 524K tok) + Pure Null-Space Fiber Gauge Descent
     (`flow_polytope_null_gauge_batch_torch`) + 3-Sweep Exact 4D CD + Blockwise Real-A7 FT (80 steps)**
     - Strictly separates 32 unseen held-out val seqs (`0..31`) from Stage 1 (`32..287`) & Stage 2 (`32..511`).
  3. **Stage 2: Strictly 1-Epoch Unseen E2E Teacher KL (`480` unique seqs x `1024`, 120 steps x grad_accum=4)**
     - Eliminates the 4.5x-5x train/val memorization gap of 120-seq multi-epoch training!
     - Sweeps temperature-scaled dark-knowledge KL (`T=1.0` vs `T=1.5` with Hinton `T^2` scaling)
       + L2 log-scale regularization (`wd_scale`), always early-stopping on exact `T=1.0` 32-seq val KL!
  4. **Stage 3: Automatic Real-Engine CUDA `twindragon-runtime eval-worker --gpu` (`rt_v1`)**
     - Compiles the updated `__ldg` CUDA binary and evaluates every ship on 4-domain PPL/KL/Top1/Top5,
       HumanEval-164, GSM8K-128, and MMLU-Pro-300!

Usage:
  uvx modal run --detach scripts/modal_best_recipe_sweep.py
"""

from __future__ import annotations

import json
import math
import os
import shutil
import struct
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-best-recipe-sweep-30b"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
MODEL_KEY = "qwen3-30b-a3b"
SUITE_VERSION = "rt_v1"
REPO_ROOT = Path(__file__).resolve().parent.parent

PROFILES: Dict[str, Tuple[int, int, int, int, int]] = {
    "moe-f24":  (5, 5, 24, 24, 128),
    "moe-f600": (5, 5, 60, 60, 128),
    "moe-h2":   (5, 5,  2,  2, 128),
}

MIX_WEIGHTS: Dict[str, Tuple[float, float, float, float, float, float]] = {
    # (fineweb_edu, c4, code, reasoning, math, chat_sci)
    "mix_bal":  (0.20, 0.15, 0.20, 0.15, 0.15, 0.15),
    "mix_stem": (0.25, 0.10, 0.25, 0.20, 0.15, 0.05),
}

gpu_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "datasets>=2.21.0",
        "accelerate>=1.0.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/python")
)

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

app = modal.App(APP_NAME, image=gpu_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ============================================================================
# Stage 0: Build 6-Pillar Strictly Leak-Free Corpus + Multi-Temp Teacher Probes
# ============================================================================

def _build_6pillar_tokens_internal(
    hf_dir: str, mix_name: str, n_samples: int = 512, seqlen: int = 2048
) -> Path:
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    cache_pt = Path(CACHE_DIR) / f"cal6p_{mix_name}_qwen3_{n_samples}x{seqlen}.pt"
    if cache_pt.exists():
        print(f"[cache hit] 6-pillar tokens already at {cache_pt}", flush=True)
        return cache_pt

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    def fmt_chat(u: str, a: str) -> str:
        return f"<|im_start|>user\n{u.strip()}<|im_end|>\n<|im_start|>assistant\n{a.strip()}<|im_end|>\n"

    def collect(name: str, need_toks: int, loaders) -> List[int]:
        out: List[int] = []
        for src, fn in loaders:
            try:
                for txt in fn():
                    if not txt or len(txt) < 80:
                        continue
                    ids = tok(txt, add_special_tokens=False).input_ids
                    if ids:
                        out.extend(ids)
                    if len(out) >= need_toks:
                        print(f"  [6p-{mix_name}] {name:12s}: {need_toks:,} tok (src={src})", flush=True)
                        return out[:need_toks]
            except Exception as e:
                print(f"  [warn] {name} source {src} failed: {e}", flush=True)
        if len(out) >= need_toks:
            return out[:need_toks]
        raise RuntimeError(f"Failed to load 6-pillar slice {name}: got {len(out)}/{need_toks}")

    def iter_fineweb_edu():
        for r in load_dataset("HuggingFaceFW/fineweb-edu", "sample-10BT", split="train", streaming=True):
            t = r.get("text", "")
            if len(t) >= 300:
                yield t

    def iter_c4():
        for r in load_dataset("allenai/c4", "en", split="train", streaming=True):
            t = r.get("text", "")
            if len(t) >= 250:
                yield t

    def iter_evol_code():
        for r in load_dataset("nickrosh/Evol-Instruct-Code-80k-v1", split="train", streaming=True):
            i, o = r.get("instruction", ""), r.get("output", "")
            if i and o:
                yield fmt_chat(i, o)

    def iter_py_code():
        for r in load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train", streaming=True):
            i, o = r.get("instruction", ""), r.get("output", "")
            if i and o:
                yield f"# {i}\n{o}\n\n"

    def iter_openthoughts():
        for r in load_dataset("open-thoughts/OpenThoughts-114k", split="train", streaming=True):
            c = r.get("conversations") or []
            if len(c) >= 2:
                u, a = c[0].get("value", ""), c[1].get("value", "")
                a = a.replace("<|begin_of_thought|>", "<think>").replace("<|end_of_thought|>", "</think>")
                a = a.replace("<|begin_of_solution|>", "").replace("<|end_of_solution|>", "")
                if u and a:
                    yield fmt_chat(u, a)

    def iter_metamath():
        for r in load_dataset("meta-math/MetaMathQA", split="train", streaming=True):
            q, a = r.get("query", ""), r.get("response", "")
            if q and a:
                yield fmt_chat(q, a)

    def iter_sciq_and_chat():
        # Interleave SciQ textbook science QA + UltraChat multi-turn dialogue!
        try:
            it_sci = iter(load_dataset("allenai/sciq", split="train", streaming=True))
        except Exception:
            it_sci = iter([])
        it_chat = iter(load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True))
        while True:
            got = False
            try:
                r = next(it_sci)
                q = r.get("question", "")
                ans = r.get("correct_answer", "")
                sup = r.get("support", "")
                if q and ans:
                    body = f"{sup.strip()}\n\nAnswer: {ans.strip()}" if sup else f"Answer: {ans.strip()}"
                    yield fmt_chat(q, body)
                    got = True
            except StopIteration:
                pass
            try:
                r = next(it_chat)
                ms = r.get("messages") or []
                if len(ms) >= 2:
                    yield "".join(
                        f"<|im_start|>{m.get('role','user')}\n{m.get('content','').strip()}<|im_end|>\n"
                        for m in ms[:4] if m.get("content")
                    )
                    got = True
            except StopIteration:
                pass
            if not got:
                break

    w = MIX_WEIGHTS[mix_name]
    counts = [int(round(n_samples * x)) for x in w[:-1]]
    counts.append(n_samples - sum(counts))
    slices = [
        ("fineweb_edu", counts[0], [("fineweb-edu", iter_fineweb_edu), ("c4-fb", iter_c4)]),
        ("c4_prose",    counts[1], [("allenai/c4", iter_c4)]),
        ("code",        counts[2], [("evol-code", iter_evol_code), ("py-alpaca", iter_py_code)]),
        ("reasoning",   counts[3], [("OpenThoughts-114k", iter_openthoughts)]),
        ("math",        counts[4], [("MetaMathQA", iter_metamath)]),
        ("chat_sci",    counts[5], [("SciQ+UltraChat", iter_sciq_and_chat)]),
    ]
    seqs = []
    for nm, cnt, loaders in slices:
        ids = collect(nm, cnt * seqlen, loaders)
        seqs.append(torch.tensor(ids, dtype=torch.long).view(cnt, seqlen))
    all_t = torch.cat(seqs, dim=0)  # [n_samples, seqlen]

    # Interleave domains evenly so BOTH val (`0..31`) and every training batch are domain-balanced!
    offsets = []
    acc = 0
    for cnt in counts:
        offsets.append(acc)
        acc += cnt
    perm: List[int] = []
    for step in range(max(counts)):
        for off, cnt in zip(offsets, counts):
            if step < cnt:
                perm.append(off + step)
    all_t = all_t[perm].contiguous()
    torch.save(all_t, cache_pt)
    vol.commit()
    print(f"[6p-{mix_name}] Saved {all_t.shape} -> {cache_pt}", flush=True)
    return cache_pt


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=3600)
def prepare_6pillar_corpus_and_teacher(
    mix_name: str,
    n_seq: int = 512,
    seqlen_e2e: int = 1024,
    topk: int = 64,
) -> Tuple[str, str]:
    """Build `512 x 2048` 6-pillar tokens + `512 x 1024` multi-temperature BF16 teacher probes."""
    import torch
    from transformers import AutoModelForCausalLM

    try:
        vol.reload()
    except Exception:
        pass

    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    tok_pt = _build_6pillar_tokens_internal(hf_dir, mix_name, n_samples=n_seq, seqlen=2048)

    teacher_pt = Path(CACHE_DIR) / f"e2e_teacher_6p_{mix_name}_{MODEL_KEY}_{n_seq}x{seqlen_e2e}_k{topk}_mt.pt"
    if teacher_pt.exists():
        print(f"[cache hit] Multi-temp teacher probes already at {teacher_pt}", flush=True)
        return str(tok_pt), str(teacher_pt)

    cal_ids = torch.load(tok_pt, weights_only=True)[:, :seqlen_e2e].contiguous()
    t0 = time.time()
    print(f"[Teacher 6p-{mix_name}] Loading BF16 {hf_dir} onto H100...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, device_map="cuda")
    model.eval()

    top_ids = torch.empty((n_seq, seqlen_e2e, topk), dtype=torch.int32)
    top_logits = torch.empty((n_seq, seqlen_e2e, topk), dtype=torch.float16)
    lse_10 = torch.empty((n_seq, seqlen_e2e), dtype=torch.float32)
    lse_15 = torch.empty((n_seq, seqlen_e2e), dtype=torch.float32)

    with torch.no_grad():
        for i in range(0, n_seq, 4):
            x = cal_ids[i : i + 4].cuda()
            logits = model(input_ids=x, use_cache=False).logits.to(torch.float32)  # [B, S, V]
            tl, ti = torch.topk(logits, k=topk, dim=-1)
            l10 = torch.logsumexp(logits, dim=-1)
            l15 = torch.logsumexp(logits / 1.5, dim=-1)
            top_ids[i : i + 4] = ti.to(torch.int32).cpu()
            top_logits[i : i + 4] = tl.to(torch.float16).cpu()
            lse_10[i : i + 4] = l10.cpu()
            lse_15[i : i + 4] = l15.cpu()
            if (i + 4) % 64 == 0 or (i + 4) >= n_seq:
                print(f"  [Teacher 6p-{mix_name}] {min(i+4, n_seq)}/{n_seq} seqs ({time.time()-t0:.1f}s)", flush=True)

    torch.save(
        {
            "input_ids": cal_ids,
            "top_ids": top_ids,
            "top_logits": top_logits,
            "lse_10": lse_10,
            "lse_15": lse_15,
        },
        teacher_pt,
    )
    vol.commit()
    print(
        f"[Teacher 6p-{mix_name}] Saved {teacher_pt} "
        f"({teacher_pt.stat().st_size / (1024**2):.1f} MB) in {time.time()-t0:.1f}s",
        flush=True,
    )
    return str(tok_pt), str(teacher_pt)


# ============================================================================
# Stage 1: 2x Deeper Hessians + Null-Space Polytope Gauge Descent + Blockwise A7
# ============================================================================

@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=14400)
def run_stage1_best_recipe_30b(
    profile: str,
    mix_name: str,
    tok_pt: str,
    stage1_tag: str,
    poly_mu_ratio: float = 0.02,
    gd_steps: int = 60,
    cd_sweeps: int = 3,
    ft_steps: int = 80,
    n_hess_seq: int = 256,
    force: bool = False,
) -> dict:
    """
    Upgraded Stage 1 on 1x H100:
      - 256x2048 (524K tokens!) sequential A7 student Hessians (16 held-out val seqs `0..15`,
        256 train seqs `32..287` — zero overlap with Stage 2's 32-seq val set `0..31`!).
      - Pure Null-Space Fiber Gauge Descent (`flow_polytope_null_gauge_batch_torch`) for F24/F600
        and deep Gauge Descent v2 for H2, plus 3-sweep exact 4D CD + free column gauges.
      - Blockwise Real-A7 Functional Alignment (80 steps, strictly val-MSE guarded).
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM

    sys.path.insert(0, "/workspace/python")
    from export_tdgn import FsprV3StreamingWriter, f32_to_bf16_u16
    from twindragon_htwist import (
        _mul_beta_torch,
        apply_column_gauge_to_downstream_batch_torch,
        compute_free_column_gauge_batch_torch,
        compute_gqa_vo_column_gauge_torch,
        fp16_round_ste_torch,
        hadamard_matrix_np,
        prepare_hessian_batch_torch,
        prepare_hessian_torch,
        quantize_act_a7_rht_ste_torch,
        quantize_htwist_batch_torch,
        quantize_htwist_torch,
    )
    from twindragon_polytope import get_polytope_lut_torch, quantize_polytope_batch_torch

    try:
        vol.reload()
    except Exception:
        pass

    fspr_out_path = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{stage1_tag}.fspr"
    meta_out_path = Path(CACHE_DIR) / "cal_results" / f"{MODEL_KEY}__{profile}__{stage1_tag}.json"
    if (not force) and os.path.exists(fspr_out_path) and meta_out_path.exists():
        cached = json.loads(meta_out_path.read_text())
        print(f"[cache hit] Stage 1 {profile}/{stage1_tag} already at {fspr_out_path}", flush=True)
        return cached

    t_start = time.time()
    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"

    # Reserve `0..15` (subset of `0..31` unseen val) for Stage 1 val guard, `32..32+n_hess_seq` for Hessians/FT!
    all_ids = torch.load(tok_pt, weights_only=True)  # [512, 2048]
    n_val = 16
    val_slice = all_ids[0:n_val]
    train_slice = all_ids[32 : 32 + n_hess_seq]
    cal_ids = torch.cat([val_slice, train_slice], dim=0).contiguous()  # [16 + 256, 2048]
    n_seq, seqlen = cal_ids.shape
    val_idx = list(range(0, n_val))
    train_idx = list(range(n_val, n_seq))

    print(
        f"[{profile} {stage1_tag}] Loading BF16 {hf_dir} | {n_hess_seq}x{seqlen} ({n_hess_seq*seqlen:,} train tok) "
        f"+ {n_val} val | gd={gd_steps} mu={poly_mu_ratio} cd={cd_sweeps} ft={ft_steps}",
        flush=True,
    )
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16, low_cpu_mem_usage=True)
    model.eval()
    cfg = model.config
    layers = model.model.layers
    n_layers = len(layers)
    d = int(cfg.hidden_size)
    n_q_h = int(cfg.num_attention_heads)
    n_kv_h = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", d // n_q_h))
    n_exp = int(cfg.num_experts)
    top_k = int(cfg.num_experts_per_tok)
    norm_topk = bool(getattr(cfg, "norm_topk_prob", True))
    eps = float(getattr(cfg, "rms_norm_eps", 1e-6))
    rope_theta = float(
        getattr(cfg, "rope_theta", None)
        or (getattr(cfg, "rope_parameters", None) or {}).get("rope_theta", 1_000_000.0)
    )
    experts0 = layers[0].mlp.experts
    moe_inter = int(getattr(cfg, "moe_intermediate_size", experts0.intermediate_dim))
    attn_k, head_k, exp_gu_k, exp_dn_k, exp_gs = PROFILES[profile]
    vo_max_ratio = 1.6 if (3 <= attn_k <= 5) else 2.4
    ffn_max_ratio = 1.6 if (3 <= exp_dn_k <= 5) else 2.5

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    pos_t = torch.arange(seqlen, device=device, dtype=torch.float32)
    freqs = torch.outer(pos_t, inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    rope_cos = emb_f.cos().view(1, 1, seqlen, hd)
    rope_sin = emb_f.sin().view(1, 1, seqlen, hd)
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)

    def apply_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + eps)) * w

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        half = hd // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * rope_cos + rot * rope_sin

    with torch.no_grad():
        emb_mod = model.model.embed_tokens.to(device)
        hidden_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        for i in range(0, n_seq, 4):
            hidden_bf16[i : i + 4] = emb_mod(cal_ids[i : i + 4].to(device)).cpu()
        emb_mod.to("cpu")
    hidden_quant = hidden_bf16.clone()

    fspr_tmp_path = f"/tmp/{MODEL_KEY}-{profile}-{stage1_tag}.fspr"
    writer = FsprV3StreamingWriter(fspr_tmp_path)
    with torch.no_grad():
        head_w = model.lm_head.weight.data.to(device)
        res_head = quantize_htwist_torch(
            head_w, k_bits=head_k, group_size=128, rht_block_size=0, rht_seed=0,
            prepared_h=None, compute_dtype=torch.float32, return_packed=True,
        )
        tie_emb = bool(getattr(cfg, "tie_word_embeddings", False))
        emb_u16 = None if tie_emb else f32_to_bf16_u16(
            model.model.embed_tokens.weight.data.to(torch.float32).cpu().numpy()
        )
        writer.write_header(
            hidden_size=d,
            intermediate_size=int(cfg.intermediate_size),
            num_hidden_layers=n_layers,
            num_attention_heads=n_q_h,
            num_key_value_heads=n_kv_h,
            head_dim=hd,
            vocab_size=int(cfg.vocab_size),
            rms_norm_eps=eps,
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

    pos_ids_1 = torch.arange(seqlen, device=device).unsqueeze(0)
    rotary_emb = model.model.rotary_emb.to(device)
    with torch.no_grad():
        hf_pos_emb = rotary_emb(torch.empty((1, seqlen, d), device=device, dtype=torch.bfloat16), pos_ids_1)

    def decode_pack_i8(pk: dict) -> torch.Tensor:
        kb = pk["k_bits"]
        if kb in (24, 60):
            lut = get_polytope_lut_torch(kb, device, dtype=torch.int8)
            idx_t = torch.from_numpy(pk["indices"]).to(device=device, dtype=torch.long)
            return lut[idx_t].reshape(pk["indices"].shape[0], -1)
        qt = torch.from_numpy(pk["q_odd"]).to(device=device, dtype=torch.int32)
        twt = torch.from_numpy(pk["twists"]).to(device=device, dtype=torch.uint8)
        wq = torch.where(twt.unsqueeze(-1) == 1, _mul_beta_torch(qt.to(torch.float32)), qt.to(torch.float32))
        return wq.reshape(pk["q_odd"].shape[0], -1).round().to(torch.int8)

    def _slice_pack(pk: dict, r0: int, r1: int) -> dict:
        if pk["k_bits"] in (24, 60):
            return {**pk, "indices": pk["indices"][r0:r1], "group_scales": pk["group_scales"][r0:r1]}
        return {**pk, "q_odd": pk["q_odd"][r0:r1], "twists": pk["twists"][r0:r1], "group_scales": pk["group_scales"][r0:r1]}

    layer_logs = []
    shrinkage_tau = 256.0
    damp_ratio = 0.05
    gauge_cfg = {
        "steps": gd_steps,
        "mode": "unprojected",
        "refine_scales_h": True,
        "scale_update_every": max(20, gd_steps // 4),
        "cd_sweeps": cd_sweeps,
    }
    poly_gauge_cfg = {
        **gauge_cfg,
        "poly_mu_ratio": poly_mu_ratio,
        "poly_lr": 0.50,
    }

    for l in range(n_layers):
        tl = time.time()
        layer = layers[l].to(device)
        base_seed = (l + 1) * 1009

        target_out_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        target_router_bf16 = torch.empty((n_seq, seqlen, n_exp), dtype=torch.bfloat16)

        h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
        h_o = torch.zeros((n_q_h * hd, n_q_h * hd), device=device, dtype=torch.float64)
        h_gu = torch.zeros((n_exp, d, d), device=device, dtype=torch.float64)
        h_dn = torch.zeros((n_exp, moe_inter, moe_inter), device=device, dtype=torch.float64)
        n_attn = 0
        n_gu = [0] * n_exp
        n_dn = [0] * n_exp

        w_in_norm = layer.input_layernorm.weight.data.to(torch.float32)
        w_post_norm = layer.post_attention_layernorm.weight.data.to(torch.float32)
        w_q_norm = layer.self_attn.q_norm.weight.data.to(torch.float32)
        w_k_norm = layer.self_attn.k_norm.weight.data.to(torch.float32)
        w_router = layer.mlp.gate.weight.data.to(torch.float32)
        exps_mod = layer.mlp.experts
        ri = int(exps_mod.intermediate_dim)

        with torch.no_grad():
            for i in range(0, n_seq, 2):
                xb = hidden_bf16[i : i + 2].to(device)
                bsz_i = xb.shape[0]
                pe = (hf_pos_emb[0].expand(bsz_i, -1, -1), hf_pos_emb[1].expand(bsz_i, -1, -1))
                res_a = layer.self_attn(
                    hidden_states=layer.input_layernorm(xb),
                    position_embeddings=pe,
                    attention_mask=None,
                )[0]
                h_mid = xb + res_a
                xn_mid = layer.post_attention_layernorm(h_mid)
                r_log = F.linear(xn_mid.to(torch.float32), w_router)
                target_router_bf16[i : i + 2] = r_log.to(torch.bfloat16).cpu()
                mlp_out = layer.mlp(xn_mid)
                if isinstance(mlp_out, tuple):
                    mlp_out = mlp_out[0]
                target_out_bf16[i : i + 2] = (h_mid + mlp_out).cpu()

            for i in train_idx:
                xq = hidden_quant[i : i + 1].to(device)
                xn = apply_rms_norm(xq, w_in_norm)
                xf2 = xn.reshape(-1, d).to(torch.float64)
                h_attn.addmm_(xf2.T, xf2)
                n_attn += xf2.shape[0]

                q_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.q_proj.weight.data).view(1, seqlen, n_q_h, hd)
                k_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.k_proj.weight.data).view(1, seqlen, n_kv_h, hd)
                v_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.v_proj.weight.data).view(1, seqlen, n_kv_h, hd)
                q_s = apply_rope(apply_rms_norm(q_s, w_q_norm).transpose(1, 2))
                k_s = apply_rope(apply_rms_norm(k_s, w_k_norm).transpose(1, 2))
                v_s = v_s.to(torch.float32).transpose(1, 2)
                attn_s = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True, enable_gqa=True)
                o_in = attn_s.transpose(1, 2).reshape(seqlen, n_q_h * hd).to(torch.float64)
                h_o.addmm_(o_in.T, o_in)

                h_mid = xq.to(torch.float32) + F.linear(
                    o_in.to(torch.bfloat16), layer.self_attn.o_proj.weight.data
                ).view(1, seqlen, d).to(torch.float32)
                xn_m = apply_rms_norm(h_mid, w_post_norm).reshape(seqlen, d)
                r_log = F.linear(xn_m, w_router)
                probs = F.softmax(r_log, dim=-1)
                _, top_idx = torch.topk(probs, k=top_k, dim=-1)

                for e in range(n_exp):
                    mask_e = (top_idx == e).any(dim=-1)
                    cnt_e = int(mask_e.sum().item())
                    if cnt_e == 0:
                        continue
                    xe = xn_m[mask_e]
                    xe64 = xe.to(torch.float64)
                    h_gu[e].addmm_(xe64.T, xe64)
                    n_gu[e] += cnt_e
                    gu_out = F.linear(xe.to(torch.bfloat16), exps_mod.gate_up_proj.data[e]).to(torch.float32)
                    mid_e = F.silu(gu_out[:, :ri]) * gu_out[:, ri:]
                    m64 = mid_e.to(torch.float64)
                    h_dn[e].addmm_(m64.T, m64)
                    n_dn[e] += cnt_e

            h_attn = (h_attn / max(n_attn, 1)).to(torch.float32)
            h_o = (h_o / max(n_attn, 1)).to(torch.float32)
            h_gu_f = torch.zeros((n_exp, d, d), device=device, dtype=torch.float32)
            h_dn_f = torch.zeros((n_exp, moe_inter, moe_inter), device=device, dtype=torch.float32)
            h_gu_mean = (h_gu.sum(dim=0) / max(sum(n_gu), 1)).to(torch.float32)
            h_dn_mean = (h_dn.sum(dim=0) / max(sum(n_dn), 1)).to(torch.float32)
            for e in range(n_exp):
                if n_gu[e] > 0:
                    h_gu_f[e] = (h_gu[e] / n_gu[e]).to(torch.float32)
                if n_dn[e] > 0:
                    h_dn_f[e] = (h_dn[e] / n_dn[e]).to(torch.float32)
            del h_gu, h_dn

            wq = layer.self_attn.q_proj.weight.data
            wk = layer.self_attn.k_proj.weight.data
            wv = layer.self_attn.v_proj.weight.data
            wo = layer.self_attn.o_proj.weight.data

            s_v, s_o = compute_gqa_vo_column_gauge_torch(
                wo, h_o, n_q_h, n_kv_h, hd, alpha=0.5, max_ratio=vo_max_ratio
            )
            wv_work = (wv.to(torch.float32) * s_v.unsqueeze(-1)).to(wv.dtype)
            wo_work = (wo.to(torch.float32) / s_o.unsqueeze(0)).to(wo.dtype)
            h_o_cur = h_o * s_o.unsqueeze(1) * s_o.unsqueeze(0)

            prep_attn = prepare_hessian_torch(
                0.5 * (h_attn + h_attn.T), rht_block_size=64, rht_seed=base_seed + 1,
                damp_ratio=damp_ratio, compute_dtype=torch.float32,
            )
            rq, rk, rv = wq.shape[0], wk.shape[0], wv_work.shape[0]
            res_qkv = quantize_htwist_torch(
                torch.cat([wq, wk, wv_work], dim=0), k_bits=attn_k, group_size=128,
                rht_block_size=64, rht_seed=base_seed + 1, prepared_h=prep_attn,
                compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
            )
            qkv_pk = {
                "q_odd": res_qkv.q_odd, "twists": res_qkv.twists, "group_scales": res_qkv.group_scales,
                "k_bits": attn_k, "group_size": 128, "rht_signs": res_qkv.rht_signs,
                "rht_block_size": 64, "qmax": 63,
            }
            q_pk = _slice_pack(qkv_pk, 0, rq)
            k_pk = _slice_pack(qkv_pk, rq, rq + rk)
            v_pk = _slice_pack(qkv_pk, rq + rk, rq + rk + rv)

            prep_o = prepare_hessian_torch(
                0.5 * (h_o_cur + h_o_cur.T), rht_block_size=64, rht_seed=base_seed + 4,
                damp_ratio=damp_ratio, compute_dtype=torch.float32,
            )
            res_o = quantize_htwist_torch(
                wo_work, k_bits=attn_k, group_size=128, rht_block_size=64, rht_seed=base_seed + 4,
                prepared_h=prep_o, compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
            )
            o_pk = {
                "q_odd": res_o.q_odd, "twists": res_o.twists, "group_scales": res_o.group_scales,
                "k_bits": attn_k, "group_size": 128, "rht_signs": res_o.rht_signs,
                "rht_block_size": 64, "qmax": 63,
            }
            del prep_attn, prep_o, res_qkv, res_o

            exp_packs: List[Tuple[dict, dict, dict]] = []
            for e0 in range(0, n_exp, 32):
                e1 = min(e0 + 32, n_exp)
                bsz = e1 - e0
                ng_t = torch.tensor(n_gu[e0:e1], device=device, dtype=torch.float32)
                nd_t = torch.tensor(n_dn[e0:e1], device=device, dtype=torch.float32)
                wg_eb = ng_t / (ng_t + shrinkage_tau)
                wd_eb = nd_t / (nd_t + shrinkage_tau)
                h_gu_b = wg_eb.view(bsz, 1, 1) * h_gu_f[e0:e1] + (1.0 - wg_eb.view(bsz, 1, 1)) * h_gu_mean.unsqueeze(0)
                h_dn_b = wd_eb.view(bsz, 1, 1) * h_dn_f[e0:e1] + (1.0 - wd_eb.view(bsz, 1, 1)) * h_dn_mean.unsqueeze(0)

                w_gu_b = exps_mod.gate_up_proj.data[e0:e1]
                w_dn_b = exps_mod.down_proj.data[e0:e1]
                s_ffn_b = compute_free_column_gauge_batch_torch(w_dn_b, h_dn_b, alpha=0.5, max_ratio=ffn_max_ratio)
                w_gu_work = w_gu_b.clone()
                w_gu_work[:, ri:, :] = (w_gu_work[:, ri:, :].to(torch.float32) * s_ffn_b.unsqueeze(-1)).to(w_gu_b.dtype)
                w_dn_work, h_dn_b = apply_column_gauge_to_downstream_batch_torch(w_dn_b, h_dn_b, s_ffn_b)

                prep_gu_b = prepare_hessian_batch_torch(
                    h_gu_b, rht_block_size=64, rht_seeds=[base_seed + 5] * bsz,
                    damp_ratio=damp_ratio, compute_dtype=torch.float32,
                )
                if exp_gu_k in (24, 60):
                    res_gu_list = quantize_polytope_batch_torch(
                        w_gu_work, prep_gu_b, k_bits=exp_gu_k, group_size=exp_gs,
                        cd_sweeps=cd_sweeps, gauge_refine=poly_gauge_cfg,
                    )
                else:
                    res_gu_list = quantize_htwist_batch_torch(
                        w_gu_work, prep_gu_b, k_bits=exp_gu_k, group_size=exp_gs,
                        compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
                    )
                del prep_gu_b, h_gu_b, w_gu_work

                prep_dn_b = prepare_hessian_batch_torch(
                    h_dn_b, rht_block_size=64, rht_seeds=[base_seed + 100 + e for e in range(e0, e1)],
                    damp_ratio=damp_ratio, compute_dtype=torch.float32,
                )
                if exp_dn_k in (24, 60):
                    res_dn_list = quantize_polytope_batch_torch(
                        w_dn_work, prep_dn_b, k_bits=exp_dn_k, group_size=exp_gs,
                        cd_sweeps=cd_sweeps, gauge_refine=poly_gauge_cfg,
                    )
                else:
                    res_dn_list = quantize_htwist_batch_torch(
                        w_dn_work, prep_dn_b, k_bits=exp_dn_k, group_size=exp_gs,
                        compute_dtype=torch.float32, return_packed=True, gauge_refine=gauge_cfg,
                    )
                del prep_dn_b, h_dn_b, w_dn_work

                for r_gu, r_dn in zip(res_gu_list, res_dn_list):
                    if exp_gu_k in (24, 60):
                        gu_pk = {
                            "indices": r_gu.indices, "group_scales": r_gu.group_scales,
                            "k_bits": exp_gu_k, "group_size": exp_gs, "rht_signs": r_gu.rht_signs,
                            "rht_block_size": 64, "qmax": 63,
                        }
                    else:
                        gu_pk = {
                            "q_odd": r_gu.q_odd, "twists": r_gu.twists, "group_scales": r_gu.group_scales,
                            "k_bits": exp_gu_k, "group_size": exp_gs, "rht_signs": r_gu.rht_signs,
                            "rht_block_size": 64, "qmax": 63,
                        }
                    if exp_dn_k in (24, 60):
                        dn_pk = {
                            "indices": r_dn.indices, "group_scales": r_dn.group_scales,
                            "k_bits": exp_dn_k, "group_size": exp_gs, "rht_signs": r_dn.rht_signs,
                            "rht_block_size": 64, "qmax": 63,
                        }
                    else:
                        dn_pk = {
                            "q_odd": r_dn.q_odd, "twists": r_dn.twists, "group_scales": r_dn.group_scales,
                            "k_bits": exp_dn_k, "group_size": exp_gs, "rht_signs": r_dn.rht_signs,
                            "rht_block_size": 64, "qmax": 63,
                        }
                    exp_packs.append((_slice_pack(gu_pk, 0, ri), _slice_pack(gu_pk, ri, 2 * ri), dn_pk))
            del h_attn, h_o, h_o_cur, h_gu_f, h_dn_f, h_gu_mean, h_dn_mean

        # Blockwise Real-A7 Functional Alignment
        wint_q = decode_pack_i8(q_pk)
        wint_k = decode_pack_i8(k_pk)
        wint_v = decode_pack_i8(v_pk)
        wint_o = decode_pack_i8(o_pk)
        wint_g = torch.stack([decode_pack_i8(ep[0]) for ep in exp_packs], dim=0)
        wint_u = torch.stack([decode_pack_i8(ep[1]) for ep in exp_packs], dim=0)
        wint_d = torch.stack([decode_pack_i8(ep[2]) for ep in exp_packs], dim=0)

        s_qkv_rht = torch.from_numpy(q_pk["rht_signs"]).to(device=device, dtype=torch.float32)
        s_o_rht = torch.from_numpy(o_pk["rht_signs"]).to(device=device, dtype=torch.float32)
        s_gu_rht = torch.from_numpy(exp_packs[0][0]["rht_signs"]).to(device=device, dtype=torch.float32)
        s_dn_rht = [torch.from_numpy(ep[2]["rht_signs"]).to(device=device, dtype=torch.float32) for ep in exp_packs]

        sc_q0 = torch.from_numpy(q_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_k0 = torch.from_numpy(k_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_v0 = torch.from_numpy(v_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_o0 = torch.from_numpy(o_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_g0 = torch.stack([torch.from_numpy(ep[0]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)
        sc_u0 = torch.stack([torch.from_numpy(ep[1]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)
        sc_d0 = torch.stack([torch.from_numpy(ep[2]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)

        dl_q = nn.Parameter(torch.zeros_like(sc_q0))
        dl_k = nn.Parameter(torch.zeros_like(sc_k0))
        dl_v = nn.Parameter(torch.zeros_like(sc_v0))
        dl_o = nn.Parameter(torch.zeros_like(sc_o0))
        dl_g = nn.Parameter(torch.zeros_like(sc_g0))
        dl_u = nn.Parameter(torch.zeros_like(sc_u0))
        dl_d = nn.Parameter(torch.zeros_like(sc_d0))

        p_in_norm = nn.Parameter(w_in_norm.clone())
        p_post_norm = nn.Parameter(w_post_norm.clone())
        p_q_norm = nn.Parameter(w_q_norm.clone())
        p_k_norm = nn.Parameter(w_k_norm.clone())
        p_router = nn.Parameter(w_router.clone())

        def eff_scale(base_sc: torch.Tensor, dl: torch.Tensor) -> torch.Tensor:
            mult = torch.exp(torch.clamp(dl, -0.45, 0.45))
            return fp16_round_ste_torch(base_sc * mult)

        def lin_a7(x_rot_q: torch.Tensor, wint_i8: torch.Tensor, sc: torch.Tensor, gs: int) -> torch.Tensor:
            w_eff = wint_i8.to(torch.float32) * sc.repeat_interleave(gs, dim=-1)
            return F.linear(x_rot_q, w_eff)

        def forward_student_a7(x_in: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            bsz_s = x_in.shape[0]
            xn = apply_rms_norm(x_in, p_in_norm)
            xn_q = quantize_act_a7_rht_ste_torch(xn, s_qkv_rht, 64, h64, 128, qmax=63)
            q_out = lin_a7(xn_q, wint_q, eff_scale(sc_q0, dl_q), 128).view(bsz_s, seqlen, n_q_h, hd)
            k_out = lin_a7(xn_q, wint_k, eff_scale(sc_k0, dl_k), 128).view(bsz_s, seqlen, n_kv_h, hd)
            v_out = lin_a7(xn_q, wint_v, eff_scale(sc_v0, dl_v), 128).view(bsz_s, seqlen, n_kv_h, hd)

            q_out = apply_rope(apply_rms_norm(q_out, p_q_norm).transpose(1, 2))
            k_out = apply_rope(apply_rms_norm(k_out, p_k_norm).transpose(1, 2))
            v_out = v_out.transpose(1, 2)
            k_f16 = k_out + (k_out.to(torch.float16).to(torch.float32) - k_out).detach()
            v_f16 = v_out + (v_out.to(torch.float16).to(torch.float32) - v_out).detach()
            attn = F.scaled_dot_product_attention(q_out, k_f16, v_f16, is_causal=True, enable_gqa=True)
            attn_flat = attn.transpose(1, 2).reshape(bsz_s, seqlen, n_q_h * hd)
            o_q = quantize_act_a7_rht_ste_torch(attn_flat, s_o_rht, 64, h64, 128, qmax=63)
            h_mid = x_in.to(torch.float32) + lin_a7(o_q, wint_o, eff_scale(sc_o0, dl_o), 128)

            xn_m = apply_rms_norm(h_mid, p_post_norm).reshape(-1, d)
            r_log = F.linear(xn_m, p_router)
            probs = F.softmax(r_log, dim=-1)
            top_w, top_idx = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk:
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            xn_m_q = quantize_act_a7_rht_ste_torch(xn_m, s_gu_rht, 64, h64, exp_gs, qmax=63)
            sc_g_eff = eff_scale(sc_g0, dl_g)
            sc_u_eff = eff_scale(sc_u0, dl_u)
            sc_d_eff = eff_scale(sc_d0, dl_d)

            mlp_out = torch.zeros_like(xn_m)
            flat_exp = top_idx.reshape(-1)
            flat_tok = torch.arange(xn_m.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
            flat_w = top_w.reshape(-1)
            order_e = torch.argsort(flat_exp)
            exp_sorted = flat_exp[order_e]
            tok_sorted = flat_tok[order_e]
            w_sorted = flat_w[order_e]
            counts_e = torch.bincount(exp_sorted, minlength=n_exp).cpu().tolist()
            off = 0
            for e, cnt in enumerate(counts_e):
                if cnt == 0:
                    continue
                t_idx = tok_sorted[off : off + cnt]
                tw_e = w_sorted[off : off + cnt].unsqueeze(-1)
                off += cnt
                xe_q = xn_m_q.index_select(0, t_idx)
                ge = lin_a7(xe_q, wint_g[e], sc_g_eff[e], exp_gs)
                ue = lin_a7(xe_q, wint_u[e], sc_u_eff[e], exp_gs)
                mid_e = F.silu(ge) * ue
                mid_q = quantize_act_a7_rht_ste_torch(mid_e, s_dn_rht[e], 64, h64, exp_gs, qmax=63)
                de = lin_a7(mid_q, wint_d[e], sc_d_eff[e], exp_gs)
                mlp_out.index_add_(0, t_idx, de * tw_e)

            y_out = h_mid + mlp_out.view(bsz_s, seqlen, d)
            return y_out, r_log.view(bsz_s, seqlen, n_exp)

        @torch.no_grad()
        def eval_val_rel_mse() -> float:
            num = 0.0
            den = 0.0
            for vi in range(0, len(val_idx), 2):
                idxs = val_idx[vi : vi + 2]
                xv = hidden_quant[idxs].to(device)
                yv = target_out_bf16[idxs].to(device=device, dtype=torch.float32)
                pred, _ = forward_student_a7(xv)
                diff = pred - yv
                num += float((diff * diff).sum().item())
                den += float((yv * yv).sum().item())
            return num / max(den, 1e-12)

        val_pre = eval_val_rel_mse()
        best_val = val_pre
        best_state = {
            "dl_q": dl_q.data.clone(), "dl_k": dl_k.data.clone(), "dl_v": dl_v.data.clone(), "dl_o": dl_o.data.clone(),
            "dl_g": dl_g.data.clone(), "dl_u": dl_u.data.clone(), "dl_d": dl_d.data.clone(),
            "in_n": p_in_norm.data.clone(), "post_n": p_post_norm.data.clone(),
            "q_n": p_q_norm.data.clone(), "k_n": p_k_norm.data.clone(), "router": p_router.data.clone(),
        }

        if ft_steps > 0:
            opt = torch.optim.AdamW(
                [
                    {"params": [dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d], "lr": 3e-3, "weight_decay": 1e-3},
                    {"params": [p_in_norm, p_post_norm, p_q_norm, p_k_norm], "lr": 1e-3, "weight_decay": 0.0},
                    {"params": [p_router], "lr": 3e-4, "weight_decay": 0.0},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ft_steps, eta_min=1e-4)
            rng_ft = np.random.default_rng(base_seed + 999)
            for st in range(ft_steps):
                b_pick = rng_ft.choice(train_idx, size=2, replace=False).tolist()
                xb = hidden_quant[b_pick].to(device)
                yb = target_out_bf16[b_pick].to(device=device, dtype=torch.float32)
                rb = target_router_bf16[b_pick].to(device=device, dtype=torch.float32)

                opt.zero_grad(set_to_none=True)
                pred, r_pred = forward_student_a7(xb)
                mse_loss = F.mse_loss(pred, yb) / (yb.pow(2).mean().clamp(min=1e-6))
                p_t = F.softmax(rb, dim=-1)
                lp_s = F.log_softmax(r_pred, dim=-1)
                r_kl = F.kl_div(lp_s, p_t, reduction="batchmean") / float(seqlen)
                loss = mse_loss + 0.02 * r_kl
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    [dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d, p_in_norm, p_post_norm, p_q_norm, p_k_norm, p_router],
                    1.0,
                )
                opt.step()
                sched.step()

                if (st + 1) % 20 == 0 or (st + 1) == ft_steps:
                    v_now = eval_val_rel_mse()
                    if v_now < best_val:
                        best_val = v_now
                        best_state = {
                            "dl_q": dl_q.data.clone(), "dl_k": dl_k.data.clone(), "dl_v": dl_v.data.clone(), "dl_o": dl_o.data.clone(),
                            "dl_g": dl_g.data.clone(), "dl_u": dl_u.data.clone(), "dl_d": dl_d.data.clone(),
                            "in_n": p_in_norm.data.clone(), "post_n": p_post_norm.data.clone(),
                            "q_n": p_q_norm.data.clone(), "k_n": p_k_norm.data.clone(), "router": p_router.data.clone(),
                        }

        dl_q.data.copy_(best_state["dl_q"]); dl_k.data.copy_(best_state["dl_k"])
        dl_v.data.copy_(best_state["dl_v"]); dl_o.data.copy_(best_state["dl_o"])
        dl_g.data.copy_(best_state["dl_g"]); dl_u.data.copy_(best_state["dl_u"]); dl_d.data.copy_(best_state["dl_d"])
        p_in_norm.data.copy_(best_state["in_n"]); p_post_norm.data.copy_(best_state["post_n"])
        p_q_norm.data.copy_(best_state["q_n"]); p_k_norm.data.copy_(best_state["k_n"])
        p_router.data.copy_(best_state["router"])

        next_hidden_quant = torch.empty_like(hidden_quant)
        with torch.no_grad():
            for i in range(0, n_seq, 2):
                pred_i, _ = forward_student_a7(hidden_quant[i : i + 2].to(device))
                next_hidden_quant[i : i + 2] = pred_i.to(torch.bfloat16).cpu()

            q_pk["group_scales"] = eff_scale(sc_q0, dl_q).to(torch.float16).to(torch.float32).cpu().numpy()
            k_pk["group_scales"] = eff_scale(sc_k0, dl_k).to(torch.float16).to(torch.float32).cpu().numpy()
            v_pk["group_scales"] = eff_scale(sc_v0, dl_v).to(torch.float16).to(torch.float32).cpu().numpy()
            o_pk["group_scales"] = eff_scale(sc_o0, dl_o).to(torch.float16).to(torch.float32).cpu().numpy()
            sc_g_fin = eff_scale(sc_g0, dl_g).to(torch.float16).to(torch.float32).cpu().numpy()
            sc_u_fin = eff_scale(sc_u0, dl_u).to(torch.float16).to(torch.float32).cpu().numpy()
            sc_d_fin = eff_scale(sc_d0, dl_d).to(torch.float16).to(torch.float32).cpu().numpy()
            for e in range(n_exp):
                exp_packs[e][0]["group_scales"] = sc_g_fin[e]
                exp_packs[e][1]["group_scales"] = sc_u_fin[e]
                exp_packs[e][2]["group_scales"] = sc_d_fin[e]

            writer.write_moe_layer(
                input_norm=p_in_norm.detach().cpu().numpy(),
                post_attn_norm=p_post_norm.detach().cpu().numpy(),
                q_norm=p_q_norm.detach().cpu().numpy(),
                k_norm=p_k_norm.detach().cpu().numpy(),
                q_proj=q_pk,
                k_proj=k_pk,
                v_proj=v_pk,
                o_proj=o_pk,
                num_experts=n_exp,
                top_k=top_k,
                norm_topk_prob=norm_topk,
                router_gate_f32=p_router.detach().cpu().numpy(),
                experts=exp_packs,
            )

        hidden_bf16 = target_out_bf16
        hidden_quant = next_hidden_quant
        layer.to("cpu")
        del target_router_bf16, wint_q, wint_k, wint_v, wint_o, wint_g, wint_u, wint_d, exp_packs
        torch.cuda.empty_cache()

        gain_pct = 100.0 * (val_pre - best_val) / max(val_pre, 1e-12)
        layer_logs.append({"layer": l, "val_mse_pre": round(val_pre, 6), "val_mse_post": round(best_val, 6), "gain_pct": round(gain_pct, 2)})
        if l == 0 or (l + 1) % 6 == 0 or l == n_layers - 1:
            print(
                f"  [{profile} {stage1_tag}] L{l+1:02d}/{n_layers}: val_rel_MSE "
                f"{val_pre:.5f} -> {best_val:.5f} ({gain_pct:+.1f}%) [{time.time()-tl:.1f}s]",
                flush=True,
            )

    writer.close()
    Path(fspr_out_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fspr_tmp_path, fspr_out_path)
    os.remove(fspr_tmp_path)

    res = {
        "model": MODEL_KEY,
        "profile": profile,
        "mix": mix_name,
        "stage1_tag": stage1_tag,
        "poly_mu_ratio": poly_mu_ratio,
        "gd_steps": gd_steps,
        "cd_sweeps": cd_sweeps,
        "ft_steps": ft_steps,
        "n_hess_seq": n_hess_seq,
        "elapsed_s": round(time.time() - t_start, 1),
        "mean_block_gain_pct": round(float(np.mean([x["gain_pct"] for x in layer_logs])), 2),
        "final_layer_rel_mse": layer_logs[-1]["val_mse_post"],
        "fspr_path": fspr_out_path,
        "fspr_gib": round(os.path.getsize(fspr_out_path) / (1024**3), 2),
    }
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(
        f"[{profile} {stage1_tag}] STAGE 1 DONE in {res['elapsed_s']}s | final L48 rel_MSE={res['final_layer_rel_mse']:.5f} "
        f"| {res['fspr_gib']} GiB -> {fspr_out_path}",
        flush=True,
    )
    return res


# ============================================================================
# Stage 2: Strictly 1-Epoch Unseen E2E Teacher KL (480 unique seqs + 32 val!)
# ============================================================================

@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=10800)
def run_stage2_e2e_best_recipe_30b(
    profile: str,
    teacher_pt: str,
    src_suffix: str,
    out_suffix: str,
    temp: float = 1.0,
    wd_scale: float = 1e-3,
    lr_scale: float = 2.0e-4,
    lr_norm: float = 5.0e-5,
    lr_router: float = 2.0e-5,
    steps: int = 120,
    grad_accum: int = 4,
    warmup_steps: int = 12,
    force: bool = False,
) -> dict:
    """
    Strictly 1-epoch unseen E2E KL distillation (`480` unique train seqs = `120 x 4`, `32` held-out val seqs),
    supporting Hinton `T^2` temperature-scaled KL (`T=1.0` or `T=1.5`) + L2 scale regularization `wd_scale`,
    always early-stopping on exact `T=1.0` 32-seq held-out validation KL!
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from torch.utils.checkpoint import checkpoint

    sys.path.insert(0, "/workspace/python")
    from export_tdgn import FSPR_MAGIC_V3, TAG_HTWIST_DOT, TAG_MLP_MOE, _read_exact, unpack_htwist_dot_np
    from twindragon_htwist import (
        _mul_beta_torch,
        fp16_round_ste_torch,
        hadamard_matrix_np,
        quantize_act_a7_rht_ste_torch,
    )
    from twindragon_polytope import unpack_polytope_dot_torch

    try:
        vol.reload()
    except Exception:
        pass

    src_fspr = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{src_suffix}.fspr"
    out_fspr = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{profile}-{out_suffix}.fspr"
    meta_file = Path(CACHE_DIR) / "cal_results" / f"{MODEL_KEY}__{profile}__{out_suffix}.json"
    if (not force) and os.path.exists(out_fspr) and meta_file.exists():
        cached = json.loads(meta_file.read_text())
        print(f"[cache hit] Stage 2 {profile}/{out_suffix} already at {out_fspr}", flush=True)
        return cached
    if not os.path.exists(src_fspr):
        raise FileNotFoundError(f"Missing Stage 1 .fspr: {src_fspr}")

    t_start = time.time()
    device = torch.device("cuda")
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)

    td = torch.load(teacher_pt, weights_only=True)
    cal_ids = td["input_ids"]       # [512, 1024]
    top_ids = td["top_ids"]         # [512, 1024, 64]
    top_logits = td["top_logits"]   # [512, 1024, 64] fp16
    lse_10 = td["lse_10"]           # [512, 1024] fp32
    lse_15 = td["lse_15"]           # [512, 1024] fp32
    n_seq, seqlen = cal_ids.shape
    val_idx = list(range(0, 32))
    train_idx = list(range(32, n_seq))  # 480 strictly unique sequences -> 120 steps * 4 = 1.0 epoch!
    assert len(train_idx) >= steps * grad_accum, f"Need {steps*grad_accum} train seqs, have {len(train_idx)}"
    assert temp in (1.0, 1.5), f"Supported temps are 1.0 or 1.5, got {temp}"

    patch_offsets: Dict[str, Tuple[int, int, str]] = {}

    def read_f32_tracked(f, key: str) -> torch.Tensor:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        off = f.tell()
        arr = np.frombuffer(_read_exact(f, n * 4), dtype="<f4").copy()
        patch_offsets[key] = (off, n, "f32")
        return torch.from_numpy(arr).to(device=device, dtype=torch.float32)

    def read_u16_raw(f) -> np.ndarray:
        (n,) = struct.unpack("<Q", _read_exact(f, 8))
        return np.frombuffer(_read_exact(f, n * 2), dtype="<u2").copy()

    def read_lin_tracked(f, key: str) -> dict:
        hdr_fmt = "<BiIIIBIIIIQIQ"
        hdr = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        (
            tag, qmax, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride,
            group_chunks, num_groups, _packed_bytes, rht_bs, data_len,
        ) = hdr
        assert tag == TAG_HTWIST_DOT
        data_bytes = _read_exact(f, data_len)
        (sc_len,) = struct.unpack("<Q", _read_exact(f, 8))
        sc_off = f.tell()
        sc_f16 = np.frombuffer(_read_exact(f, sc_len * 2), dtype="<f2").reshape(rows, num_groups).copy()
        patch_offsets[key] = (sc_off, sc_len, "f16")
        (has_rht,) = struct.unpack("<B", _read_exact(f, 1))
        rht_s = None
        if has_rht:
            (s_len,) = struct.unpack("<Q", _read_exact(f, 8))
            rht_s = torch.from_numpy(np.frombuffer(_read_exact(f, s_len), dtype=np.int8).copy()).to(
                device=device, dtype=torch.float32
            )
        if k_bits in (24, 60):
            packed_t = torch.frombuffer(bytearray(data_bytes), dtype=torch.uint8).to(device)
            wint_i8 = unpack_polytope_dot_torch(packed_t, rows, chunks, k_bits, dtype=torch.int8)
            del packed_t
        else:
            q_odd, tw = unpack_htwist_dot_np(data_bytes, rows, chunks, num_blocks, k_bits, qs_bytes, block_stride)
            qt = torch.from_numpy(q_odd).to(device=device, dtype=torch.float32)
            twt = torch.from_numpy(tw).to(device=device, dtype=torch.uint8)
            wq = torch.where(twt.unsqueeze(-1) == 1, _mul_beta_torch(qt), qt)
            wint_i8 = wq.reshape(rows, chunks * 4).round().to(torch.int8)
            del qt, twt, wq
        return {
            "wint": wint_i8,
            "sc0": torch.from_numpy(sc_f16.astype(np.float32)).to(device=device, dtype=torch.float32),
            "gs": group_chunks * 4,
            "rht_signs": rht_s,
            "rht_bs": rht_bs,
            "qmax": qmax,
        }

    print(
        f"[{profile} {out_suffix}] Unpacking {src_fspr} | T={temp} wd={wd_scale} "
        f"lr=({lr_scale},{lr_norm},{lr_router}) 1-epoch ({steps}x{grad_accum}=480 seqs, 32 val)",
        flush=True,
    )
    layers_data = []
    with open(src_fspr, "rb") as f:
        magic = _read_exact(f, 8)
        assert magic == FSPR_MAGIC_V3
        hdr_fmt = "<IIIIIIIfdBIIIB"
        (
            d, _inter, n_layers, n_q_h, n_kv_h, hd, vocab, eps, rope_theta,
            tie_emb, n_exp, top_k, moe_inter, norm_topk,
        ) = struct.unpack(hdr_fmt, _read_exact(f, struct.calcsize(hdr_fmt)))
        (has_emb,) = struct.unpack("<B", _read_exact(f, 1))
        assert has_emb == 1 and tie_emb == 0
        emb_u16 = read_u16_raw(f).reshape(vocab, d)
        embed_bf16 = torch.from_numpy(emb_u16.view(np.int16)).view(torch.bfloat16).to(device=device)
        lm_head = read_lin_tracked(f, "lm_head")
        final_norm = read_f32_tracked(f, "final_norm")

        for l in range(n_layers):
            in_n = read_f32_tracked(f, f"L{l}.in_norm")
            post_n = read_f32_tracked(f, f"L{l}.post_norm")
            (has_qn,) = struct.unpack("<B", _read_exact(f, 1))
            q_n = read_f32_tracked(f, f"L{l}.q_norm") if has_qn else None
            (has_kn,) = struct.unpack("<B", _read_exact(f, 1))
            k_n = read_f32_tracked(f, f"L{l}.k_norm") if has_kn else None

            q_p = read_lin_tracked(f, f"L{l}.q")
            k_p = read_lin_tracked(f, f"L{l}.k")
            v_p = read_lin_tracked(f, f"L{l}.v")
            o_p = read_lin_tracked(f, f"L{l}.o")

            (mlp_tag, n_exp_l, _tk, _ntk) = struct.unpack("<BIIB", _read_exact(f, 10))
            assert mlp_tag == TAG_MLP_MOE and n_exp_l == n_exp
            router = read_f32_tracked(f, f"L{l}.router").view(n_exp, d)

            eg_w, eg_s, eu_w, eu_s, ed_w, ed_s, ed_rht = [], [], [], [], [], [], []
            gu_rht = None
            exp_gs = 128
            for e in range(n_exp):
                eg = read_lin_tracked(f, f"L{l}.E{e}.g")
                eu = read_lin_tracked(f, f"L{l}.E{e}.u")
                ed = read_lin_tracked(f, f"L{l}.E{e}.d")
                if e == 0:
                    gu_rht = eg["rht_signs"]
                    exp_gs = eg["gs"]
                eg_w.append(eg["wint"]); eg_s.append(eg["sc0"])
                eu_w.append(eu["wint"]); eu_s.append(eu["sc0"])
                ed_w.append(ed["wint"]); ed_s.append(ed["sc0"])
                ed_rht.append(ed["rht_signs"])

            (has_sh,) = struct.unpack("<B", _read_exact(f, 1)); assert has_sh == 0
            (has_shg,) = struct.unpack("<B", _read_exact(f, 1)); assert has_shg == 0

            layers_data.append({
                "in_norm": in_n, "post_norm": post_n, "q_norm": q_n, "k_norm": k_n,
                "q": q_p, "k": k_p, "v": v_p, "o": o_p, "router": router,
                "eg_w": torch.stack(eg_w, dim=0), "eg_s0": torch.stack(eg_s, dim=0),
                "eu_w": torch.stack(eu_w, dim=0), "eu_s0": torch.stack(eu_s, dim=0),
                "ed_w": torch.stack(ed_w, dim=0), "ed_s0": torch.stack(ed_s, dim=0),
                "gu_rht": gu_rht, "ed_rht": ed_rht, "exp_gs": exp_gs,
            })

    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    pos_t = torch.arange(seqlen, device=device, dtype=torch.float32)
    freqs = torch.outer(pos_t, inv_freq)
    emb_f = torch.cat([freqs, freqs], dim=-1)
    rope_cos = emb_f.cos().view(1, 1, seqlen, hd)
    rope_sin = emb_f.sin().view(1, 1, seqlen, hd)

    def apply_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)) * w

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        half = hd // 2
        return x * rope_cos + torch.cat([-x[..., half:], x[..., :half]], dim=-1) * rope_sin

    def eff_sc(s0: torch.Tensor, dl: torch.Tensor) -> torch.Tensor:
        return fp16_round_ste_torch(s0 * torch.exp(torch.clamp(dl, -0.50, 0.50)))

    def lin_a7(x_rot_q: torch.Tensor, wint_i8: torch.Tensor, sc: torch.Tensor, gs: int) -> torch.Tensor:
        return F.linear(x_rot_q, wint_i8.to(torch.float32) * sc.repeat_interleave(gs, dim=-1))

    scale_params, norm_params, router_params = [], [], []
    p_final_norm = nn.Parameter(final_norm.clone()); norm_params.append(p_final_norm)
    p_dl_head = nn.Parameter(torch.zeros_like(lm_head["sc0"])); scale_params.append(p_dl_head)

    layer_params = []
    for l in range(n_layers):
        ld = layers_data[l]
        lp = {
            "in_norm": nn.Parameter(ld["in_norm"].clone()),
            "post_norm": nn.Parameter(ld["post_norm"].clone()),
            "q_norm": nn.Parameter(ld["q_norm"].clone()),
            "k_norm": nn.Parameter(ld["k_norm"].clone()),
            "router": nn.Parameter(ld["router"].clone()),
            "dl_q": nn.Parameter(torch.zeros_like(ld["q"]["sc0"])),
            "dl_k": nn.Parameter(torch.zeros_like(ld["k"]["sc0"])),
            "dl_v": nn.Parameter(torch.zeros_like(ld["v"]["sc0"])),
            "dl_o": nn.Parameter(torch.zeros_like(ld["o"]["sc0"])),
            "dl_g": nn.Parameter(torch.zeros_like(ld["eg_s0"])),
            "dl_u": nn.Parameter(torch.zeros_like(ld["eu_s0"])),
            "dl_d": nn.Parameter(torch.zeros_like(ld["ed_s0"])),
        }
        norm_params.extend([lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"]])
        router_params.append(lp["router"])
        scale_params.extend([lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"]])
        layer_params.append(lp)

    def make_layer_fn(l: int):
        ld = layers_data[l]
        exp_gs = ld["exp_gs"]

        def _fwd(h_in, in_n, post_n, q_n, k_n, router, dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d):
            bsz = h_in.shape[0]
            xn = apply_rms_norm(h_in, in_n)
            xn_q = quantize_act_a7_rht_ste_torch(xn, ld["q"]["rht_signs"], 64, h64, 128, qmax=63)
            q_o = lin_a7(xn_q, ld["q"]["wint"], eff_sc(ld["q"]["sc0"], dl_q), 128).view(bsz, seqlen, n_q_h, hd)
            k_o = lin_a7(xn_q, ld["k"]["wint"], eff_sc(ld["k"]["sc0"], dl_k), 128).view(bsz, seqlen, n_kv_h, hd)
            v_o = lin_a7(xn_q, ld["v"]["wint"], eff_sc(ld["v"]["sc0"], dl_v), 128).view(bsz, seqlen, n_kv_h, hd)
            q_o = apply_rope(apply_rms_norm(q_o, q_n).transpose(1, 2))
            k_o = apply_rope(apply_rms_norm(k_o, k_n).transpose(1, 2))
            v_o = v_o.transpose(1, 2)
            k_f16 = k_o + (k_o.to(torch.float16).to(torch.float32) - k_o).detach()
            v_f16 = v_o + (v_o.to(torch.float16).to(torch.float32) - v_o).detach()
            attn = F.scaled_dot_product_attention(q_o, k_f16, v_f16, is_causal=True, enable_gqa=True)
            o_q = quantize_act_a7_rht_ste_torch(
                attn.transpose(1, 2).reshape(bsz, seqlen, n_q_h * hd), ld["o"]["rht_signs"], 64, h64, 128, qmax=63
            )
            h_mid = h_in + lin_a7(o_q, ld["o"]["wint"], eff_sc(ld["o"]["sc0"], dl_o), 128)

            xn_m = apply_rms_norm(h_mid, post_n).reshape(-1, d)
            r_log = F.linear(xn_m, router)
            probs = F.softmax(r_log, dim=-1)
            top_w, top_idx = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk:
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            xn_mq = quantize_act_a7_rht_ste_torch(xn_m, ld["gu_rht"], 64, h64, exp_gs, qmax=63)
            sg = eff_sc(ld["eg_s0"], dl_g)
            su = eff_sc(ld["eu_s0"], dl_u)
            sd = eff_sc(ld["ed_s0"], dl_d)

            mlp_out = torch.zeros_like(xn_m)
            flat_e = top_idx.reshape(-1)
            flat_t = torch.arange(xn_m.shape[0], device=device).unsqueeze(1).expand(-1, top_k).reshape(-1)
            flat_w = top_w.reshape(-1)
            order = torch.argsort(flat_e)
            es, ts, ws = flat_e[order], flat_t[order], flat_w[order]
            cnts = torch.bincount(es, minlength=n_exp).cpu().tolist()
            off = 0
            for e, cnt in enumerate(cnts):
                if cnt == 0:
                    continue
                ti = ts[off : off + cnt]
                we = ws[off : off + cnt].unsqueeze(-1)
                off += cnt
                xeq = xn_mq.index_select(0, ti)
                ge = lin_a7(xeq, ld["eg_w"][e], sg[e], exp_gs)
                ue = lin_a7(xeq, ld["eu_w"][e], su[e], exp_gs)
                me = F.silu(ge) * ue
                mq = quantize_act_a7_rht_ste_torch(me, ld["ed_rht"][e], 64, h64, exp_gs, qmax=63)
                de = lin_a7(mq, ld["ed_w"][e], sd[e], exp_gs)
                mlp_out.index_add_(0, ti, de * we)
            return h_mid + mlp_out.view(bsz, seqlen, d)

        return _fwd

    layer_fns = [make_layer_fn(l) for l in range(n_layers)]

    def forward_kl(seq_idx: int, use_ckpt: bool, kl_temp: float = 1.0) -> torch.Tensor:
        ids = cal_ids[seq_idx : seq_idx + 1].to(device)
        h = F.embedding(ids, embed_bf16).to(torch.float32)
        for l in range(n_layers):
            lp = layer_params[l]
            args = (
                h, lp["in_norm"], lp["post_norm"], lp["q_norm"], lp["k_norm"], lp["router"],
                lp["dl_q"], lp["dl_k"], lp["dl_v"], lp["dl_o"], lp["dl_g"], lp["dl_u"], lp["dl_d"],
            )
            h = checkpoint(layer_fns[l], *args, use_reentrant=False) if use_ckpt else layer_fns[l](*args)

        hn = apply_rms_norm(h, p_final_norm)
        hn_q = quantize_act_a7_rht_ste_torch(hn, lm_head["rht_signs"], lm_head["rht_bs"], h64, lm_head["gs"], qmax=63)
        logits = lin_a7(hn_q, lm_head["wint"], eff_sc(lm_head["sc0"], p_dl_head), lm_head["gs"])
        log_probs = F.log_softmax(logits / kl_temp, dim=-1)

        t_ids = top_ids[seq_idx : seq_idx + 1].to(device=device, dtype=torch.long)
        t_log = top_logits[seq_idx : seq_idx + 1].to(device=device, dtype=torch.float32)
        t_lse = (lse_15 if kl_temp > 1.2 else lse_10)[seq_idx : seq_idx + 1].to(device=device, dtype=torch.float32)
        t_lp = (t_log / kl_temp) - t_lse.unsqueeze(-1)
        t_p = torch.exp(t_lp).clamp(min=1e-9)
        t_tail = (1.0 - t_p.sum(dim=-1)).clamp(min=1e-7)

        q_lp = torch.gather(log_probs, dim=-1, index=t_ids)
        q_tail = (1.0 - torch.exp(q_lp).sum(dim=-1)).clamp(min=1e-7)

        kl_top = torch.sum(t_p * (t_lp - q_lp), dim=-1)
        kl_tail = t_tail * (torch.log(t_tail) - torch.log(q_tail))
        return (kl_top + kl_tail).mean() * (kl_temp * kl_temp)

    @torch.no_grad()
    def eval_val_kl_t10() -> float:
        tot = 0.0
        for vi in val_idx:
            tot += float(forward_kl(vi, use_ckpt=False, kl_temp=1.0).item())
        return tot / len(val_idx)

    val_kl_0 = eval_val_kl_t10()
    best_val_kl = val_kl_0
    print(f"[{profile} {out_suffix}] Initial 32-seq unseen val KL (T=1.0) = {val_kl_0:.5f}", flush=True)

    def snapshot_state() -> dict:
        st = {"final_norm": p_final_norm.data.detach().cpu().clone(), "dl_head": p_dl_head.data.detach().cpu().clone()}
        for l in range(n_layers):
            st[l] = {k: v.data.detach().cpu().clone() for k, v in layer_params[l].items()}
        return st

    best_state = snapshot_state()

    opt = torch.optim.AdamW(
        [
            {"params": scale_params, "lr": lr_scale, "weight_decay": wd_scale},
            {"params": norm_params, "lr": lr_norm, "weight_decay": 0.0},
            {"params": router_params, "lr": lr_router, "weight_decay": 0.0},
        ]
    )

    def lr_lambda(step_idx: int) -> float:
        if step_idx < warmup_steps:
            return float(step_idx + 1) / float(max(warmup_steps, 1))
        prog = float(step_idx - warmup_steps) / float(max(steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    all_params = scale_params + norm_params + router_params

    # Strictly 1-epoch deterministic shuffle of the 480 unique sequences!
    rng = np.random.default_rng(20261224)
    order_seq = rng.permutation(train_idx).tolist()

    history = [{"step": 0, "val_kl": round(val_kl_0, 5)}]
    for st in range(1, steps + 1):
        t_st = time.time()
        opt.zero_grad(set_to_none=True)
        picks = order_seq[(st - 1) * grad_accum : st * grad_accum]
        tr_kl = 0.0
        for idx_s in picks:
            loss = forward_kl(idx_s, use_ckpt=True, kl_temp=temp) / float(grad_accum)
            loss.backward()
            tr_kl += float(loss.item())
        torch.nn.utils.clip_grad_norm_(all_params, 0.5)
        opt.step()
        sched.step()

        if st % 20 == 0 or st == steps:
            vkl = eval_val_kl_t10()
            rel = 100.0 * (vkl - val_kl_0) / max(val_kl_0, 1e-12)
            if vkl < best_val_kl:
                best_val_kl = vkl
                best_state = snapshot_state()
                mark = " *BEST*"
            else:
                mark = ""
            history.append({"step": st, "train_loss": round(tr_kl, 5), "val_kl": round(vkl, 5)})
            print(
                f"  [{profile} {out_suffix}] step {st:3d}/{steps}: train={tr_kl:.5f} "
                f"val_KL={vkl:.5f} ({rel:+.2f}%) [{time.time()-t_st:.1f}s/st]{mark}",
                flush=True,
            )

    tmp_fspr = f"/tmp/{MODEL_KEY}-{profile}-{out_suffix}.fspr"
    shutil.copy2(src_fspr, tmp_fspr)
    with open(tmp_fspr, "r+b") as f:
        def write_patch(key: str, tensor_cpu: torch.Tensor) -> None:
            off, n_el, dt = patch_offsets[key]
            f.seek(off)
            if dt == "f32":
                arr = tensor_cpu.reshape(-1).to(torch.float32).numpy().astype("<f4")
            else:
                arr = tensor_cpu.reshape(-1).to(torch.float16).numpy().astype("<f2")
            assert arr.size == n_el
            f.write(arr.tobytes())

        write_patch("final_norm", best_state["final_norm"])
        sc_head_new = (lm_head["sc0"].cpu() * torch.exp(torch.clamp(best_state["dl_head"], -0.50, 0.50))).clamp(min=1e-7)
        write_patch("lm_head", sc_head_new)

        for l in range(n_layers):
            ld = layers_data[l]
            bs = best_state[l]
            write_patch(f"L{l}.in_norm", bs["in_norm"])
            write_patch(f"L{l}.post_norm", bs["post_norm"])
            write_patch(f"L{l}.q_norm", bs["q_norm"])
            write_patch(f"L{l}.k_norm", bs["k_norm"])
            write_patch(f"L{l}.router", bs["router"])
            for nm in ("q", "k", "v", "o"):
                sc_new = (ld[nm]["sc0"].cpu() * torch.exp(torch.clamp(bs[f"dl_{nm}"], -0.50, 0.50))).clamp(min=1e-7)
                write_patch(f"L{l}.{nm}", sc_new)
            sg_new = (ld["eg_s0"].cpu() * torch.exp(torch.clamp(bs["dl_g"], -0.50, 0.50))).clamp(min=1e-7)
            su_new = (ld["eu_s0"].cpu() * torch.exp(torch.clamp(bs["dl_u"], -0.50, 0.50))).clamp(min=1e-7)
            sd_new = (ld["ed_s0"].cpu() * torch.exp(torch.clamp(bs["dl_d"], -0.50, 0.50))).clamp(min=1e-7)
            for e in range(n_exp):
                write_patch(f"L{l}.E{e}.g", sg_new[e])
                write_patch(f"L{l}.E{e}.u", su_new[e])
                write_patch(f"L{l}.E{e}.d", sd_new[e])
        f.flush()

    Path(out_fspr).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tmp_fspr, out_fspr)
    os.remove(tmp_fspr)

    gain_pct = 100.0 * (val_kl_0 - best_val_kl) / max(val_kl_0, 1e-12)
    res = {
        "model": MODEL_KEY,
        "profile": profile,
        "src_suffix": src_suffix,
        "out_suffix": out_suffix,
        "target": f"{profile}-{out_suffix}",
        "temp": temp,
        "wd_scale": wd_scale,
        "lr_scale": lr_scale,
        "val_kl_before": round(val_kl_0, 5),
        "val_kl_after": round(best_val_kl, 5),
        "val_kl_reduction_pct": round(gain_pct, 2),
        "elapsed_s": round(time.time() - t_start, 1),
        "out_fspr": out_fspr,
        "history": history,
    }
    meta_file.parent.mkdir(parents=True, exist_ok=True)
    meta_file.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(
        f"[{profile} {out_suffix}] STAGE 2 DONE in {res['elapsed_s']}s | 32-seq unseen val KL: "
        f"{val_kl_0:.5f} -> {best_val_kl:.5f} ({-gain_pct:+.2f}%)",
        flush=True,
    )
    return res


# ============================================================================
# Stage 3: Automatic Real-Engine CUDA H100 `rt_v1` Evaluation!
# ============================================================================

@app.function(image=cuda_eval_image, volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=7200)
def eval_30b_ship_cuda(
    target: str,
    gsm8k_limit: int = 128,
    mmlu_limit: int = 300,
    chunks_per_domain: int = 4,
    force: bool = False,
) -> dict:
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
        print(f"[cache hit] CUDA rt_v1 {target} -> PPL={cached['fidelity']['overall_ppl']} KL={cached['fidelity']['kl_mean']}", flush=True)
        return cached

    fspr_path = f"{CACHE_DIR}/fspr/{MODEL_KEY}-{target}.fspr"
    if not os.path.exists(fspr_path):
        raise FileNotFoundError(f"Missing .fspr checkpoint: {fspr_path}")

    ref_dir = Path(CACHE_DIR) / f"eval_{SUITE_VERSION}" / MODEL_KEY / f"bf16_ref_kv_f16_c{chunks_per_domain}"
    hf_dir = f"{CACHE_DIR}/hf/{MODEL_KEY}"
    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    chunks = build_multidomain_probe_chunks(
        tok, wikitext_path=wt_path if os.path.exists(wt_path) else None,
        chunks_per_domain=chunks_per_domain, ctx=512,
    )

    t0 = time.time()
    print(f"[{target}] Starting real-engine CUDA H100 eval-worker...", flush=True)
    worker = TwindragonRuntimeWorker(
        "/usr/local/bin/twindragon-runtime", fspr_path, profile="bf16", kv="f16", max_seq=2048, threads=16, gpu=True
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

        t_he = time.time()
        he = eval_humaneval(worker, tok, max_tokens=256, shard_idx=0, num_shards=1)
        he["elapsed_s"] = round(time.time() - t_he, 1)

        t_gsm = time.time()
        gsm = eval_gsm8k_gen(worker, tok, limit=gsm8k_limit, max_tokens=224, shard_idx=0, num_shards=1)
        gsm["elapsed_s"] = round(time.time() - t_gsm, 1)

        t_mp = time.time()
        mp = eval_mmlu_pro(worker, tok, limit=mmlu_limit, shard_idx=0, num_shards=1)
        mp["elapsed_s"] = round(time.time() - t_mp, 1)

        print(
            f"[{target}] DONE ({time.time()-t0:.1f}s) | {worker.body_bpw:.3f} bpw | "
            f"PPL={fid['overall_ppl']} KL={fid['kl_mean']:.5f} Top1={fid['top1_agree']}% | "
            f"HE={he['pass_at_1']}% GSM={gsm['em']}% MMLU-Pro={mp['acc']}% | "
            f"dec={he['decode_tok_s']}/{gsm['decode_tok_s']} tok/s",
            flush=True,
        )
    finally:
        worker.close()

    res = {
        "target": target,
        "kv": "f16",
        "backend": "twindragon-runtime-cuda-h100",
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
    print("=== LAUNCHING ALL SHIPS: 30B BEST-RECIPE NULL-SPACE GAUGE DESCENT + 6-PILLAR 1-EPOCH E2E FLEET ===", flush=True)

    # Stage 0: Build BOTH 6-pillar corpora + multi-temperature BF16 teacher probes in parallel (2x H100)
    h_prep = {
        "mix_bal":  prepare_6pillar_corpus_and_teacher.spawn("mix_bal", 512, 1024, 64),
        "mix_stem": prepare_6pillar_corpus_and_teacher.spawn("mix_stem", 512, 1024, 64),
    }
    prep = {k: v.get() for k, v in h_prep.items()}
    print(f"Stage 0 complete: {prep}", flush=True)

    # Stage 1: 5x H100 in parallel (F24 bal/stem, F600 bal/stem, H2 bal)
    stage1_specs = [
        ("moe-f24",  "mix_bal",  "v2-bal-ngd",  0.020, 60, 3, 80),
        ("moe-f24",  "mix_stem", "v2-stem-ngd", 0.015, 60, 3, 80),
        ("moe-f600", "mix_bal",  "v2-bal-ngd",  0.020, 60, 3, 80),
        ("moe-f600", "mix_stem", "v2-stem-ngd", 0.015, 60, 3, 80),
        ("moe-h2",   "mix_bal",  "v2-bal-ngd",  0.020, 100, 3, 80),
    ]
    h_s1 = {}
    for prof, mix, tag, mu, gd, cd, ft in stage1_specs:
        tok_pt, _ = prep[mix]
        h_s1[(prof, tag)] = run_stage1_best_recipe_30b.spawn(
            prof, mix, tok_pt, tag, mu, gd, cd, ft, 256, force
        )
    s1_results = {k: v.get() for k, v in h_s1.items()}
    print("=== Stage 1 COMPLETE across all 5 ships ===", flush=True)

    # Stage 2: 8x H100 in parallel (strictly 1-epoch 480 unseen seqs, T=1.0 vs T=1.5, bal vs stem)
    stage2_specs = [
        # (profile, mix, src_tag, out_suffix, temp, wd_scale, lr_scale, lr_norm, lr_router)
        ("moe-f24",  "mix_bal",  "v2-bal-ngd",  "v2-bal-ngd-e2e-t10",  1.0, 1e-3, 2.5e-4, 6e-5, 2.5e-5),
        ("moe-f24",  "mix_bal",  "v2-bal-ngd",  "v2-bal-ngd-e2e-t15",  1.5, 2e-3, 3.0e-4, 7e-5, 3.0e-5),
        ("moe-f24",  "mix_stem", "v2-stem-ngd", "v2-stem-ngd-e2e-t10", 1.0, 1e-3, 2.5e-4, 6e-5, 2.5e-5),
        ("moe-f600", "mix_bal",  "v2-bal-ngd",  "v2-bal-ngd-e2e-t10",  1.0, 1e-3, 1.5e-4, 4e-5, 1.5e-5),
        ("moe-f600", "mix_bal",  "v2-bal-ngd",  "v2-bal-ngd-e2e-t15",  1.5, 2e-3, 2.0e-4, 5e-5, 2.0e-5),
        ("moe-f600", "mix_stem", "v2-stem-ngd", "v2-stem-ngd-e2e-t10", 1.0, 1e-3, 1.5e-4, 4e-5, 1.5e-5),
        ("moe-h2",   "mix_bal",  "v2-bal-ngd",  "v2-bal-ngd-e2e-t10",  1.0, 1e-3, 1.5e-4, 4e-5, 1.5e-5),
        ("moe-h2",   "mix_bal",  "v2-bal-ngd",  "v2-bal-ngd-e2e-t15",  1.5, 2e-3, 2.0e-4, 5e-5, 2.0e-5),
    ]
    h_s2 = {}
    for prof, mix, src_tag, out_suf, temp, wd, lrs, lrn, lrr in stage2_specs:
        _, teacher_pt = prep[mix]
        h_s2[f"{prof}-{out_suf}"] = run_stage2_e2e_best_recipe_30b.spawn(
            prof, teacher_pt, src_tag, out_suf, temp, wd, lrs, lrn, lrr, 120, 4, 12, force
        )
    s2_results = {k: v.get() for k, v in h_s2.items()}
    print("=== Stage 2 COMPLETE across all 8 ships ===", flush=True)

    # Stage 3: 8x H100 in parallel — exact real-engine CUDA `rt_v1` evaluation!
    h_s3 = {tgt: eval_30b_ship_cuda.spawn(tgt, 128, 300, 4, force) for tgt in s2_results}
    s3_results = [h_s3[tgt].get() for tgt in s2_results]

    out_path = REPO_ROOT / "docs" / f"qwen3_30b_best_recipe_sweep_{SUITE_VERSION}.json"
    payload = {
        "model": MODEL_KEY,
        "suite_version": SUITE_VERSION,
        "engine": "twindragon-runtime eval-worker --gpu (CUDA H100 __ldg)",
        "stage1": list(s1_results.values()),
        "stage2": list(s2_results.values()),
        "results": s3_results,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\n=== ALL 8 SHIPS FINISHED & SAVED -> {out_path} ===", flush=True)

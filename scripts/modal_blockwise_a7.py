#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Track B: Sequential Error-Compensated Blockwise A7-Aware Gauge Descent v2 + Exact 4D CD
on Modal H100-80GB GPUs for `Qwen/Qwen3-30B-A3B` -> native `.fspr` v3 checkpoints!

Combines ALL THREE highest-leverage quantization improvements simultaneously:
  1. **Error-Compensated Sequential Propagation (Real A7 Student Trajectory):**
     Each layer `l` collects fresh Hessians from the ACTUAL `A7`-quantized outputs `X_l^quant`
     of layers `0..l-1` (compensating accumulated drift across all 48 layers!) on our balanced
     4-pillar mixed corpus (25% C4 prose, 25% Python code, 25% OpenThoughts `<think>` reasoning,
     12.5% MetaMathQA, 12.5% UltraChat — train splits only, zero eval leakage!).
  2. **Deep Converged Gauge Descent v2 + Exact 4D Hurwitz CD Polish:**
     Bitwidth-adaptive `A7`-safe free-column gauges (`1.6` for H3/H4, `2.5` for H2/H23)
     -> Block-4 LDLQ -> 80-step annealed Soft `H-Twist` (4 exact GxG H-scale solves)
     -> 2 full sweeps of Exact Discrete 4D Hurwitz Coordinate Descent directly on `e^T H_reg e`.
  3. **Blockwise Real-`A7` Functional Alignment (AdamW on Continuous `.fspr` Parameters):**
     With discrete integer Hurwitz codes fixed, refines EVERY FP16 `group_scale` (with FP16 STE),
     FP32 `input_layernorm` / `post_attention_layernorm` / `q_norm` / `k_norm`, and FP32 `router_gate`
     directly against exact BF16 teacher block outputs `Y_l^BF16` + teacher router KL, with
     EXACT `twindragon-runtime` online RHT-64 + `A7` (`qmax=63`) integer activations in the loop!
     Strictly accepts per-layer refinement ONLY if held-out validation block MSE improves!

Zero `.fspr` v3 format changes: exported checkpoints load bit-for-bit in `twindragon-runtime`!

Usage:
  uvx modal run scripts/modal_blockwise_a7.py --profiles moe-h2,moe-h23,moe-h3,moe-h34
"""

from __future__ import annotations

import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-blockwise-a7-gauge"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

PROFILES: Dict[str, Tuple[int, int, int, int, int]] = {
    # profile -> (attn_k, head_k, expert_gate_up_k, expert_down_k, expert_group_size)
    "moe-h34":  (5, 5, 3, 4, 128),
    "moe-h3":   (5, 5, 3, 3, 128),
    "moe-h23":  (5, 5, 2, 3, 128),
    "moe-h2":   (5, 5, 2, 2, 128),
    "moe-f600": (5, 5, 60, 60, 128),
    "moe-f24":  (5, 5, 24, 24, 128),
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

app = modal.App(APP_NAME, image=gpu_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _load_or_build_mixed_tokens(hf_dir: str, n_samples: int = 128, seqlen: int = 2048):
    """Cache exact mixed (prose + code + <think> reasoning + math + chat) token IDs on volume."""
    import torch
    from datasets import load_dataset
    from transformers import AutoTokenizer

    cache_pt = Path(CACHE_DIR) / f"mixed_cal_tokens_qwen3_{n_samples}x{seqlen}.pt"
    if cache_pt.exists():
        print(f"[cache hit] Loaded mixed cal tokens from {cache_pt}", flush=True)
        return torch.load(cache_pt, weights_only=True)

    tok = AutoTokenizer.from_pretrained(hf_dir, use_fast=True)

    def fmt_chat(u: str, a: str) -> str:
        return f"<|im_start|>user\n{u.strip()}<|im_end|>\n<|im_start|>assistant\n{a.strip()}<|im_end|>\n"

    def collect(name: str, need_toks: int, loaders) -> List[int]:
        for src, fn in loaders:
            out: List[int] = []
            try:
                for txt in fn():
                    if not txt or len(txt) < 80:
                        continue
                    ids = tok(txt, add_special_tokens=False).input_ids
                    if ids:
                        out.extend(ids)
                    if len(out) >= need_toks:
                        print(f"  [mixed-toks] {name:10s}: {need_toks:,} tok from {src}", flush=True)
                        return out[:need_toks]
            except Exception as e:
                print(f"  [warn] {name} source {src} failed: {e}", flush=True)
        raise RuntimeError(f"Failed to load mixed calibration slice {name}")

    def iter_c4():
        for r in load_dataset("allenai/c4", "en", split="train", streaming=True):
            t = r.get("text", "")
            if len(t) >= 200:
                yield t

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

    def iter_ultrachat():
        for r in load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft", streaming=True):
            ms = r.get("messages") or []
            if len(ms) >= 2:
                yield "".join(f"<|im_start|>{m.get('role','user')}\n{m.get('content','').strip()}<|im_end|>\n" for m in ms[:4] if m.get("content"))

    n_p = n_samples // 4
    n_c = n_samples // 4
    n_r = n_samples // 4
    n_m = (n_samples - n_p - n_c - n_r) // 2
    n_ch = n_samples - n_p - n_c - n_r - n_m

    slices = [
        ("prose", n_p, [("allenai/c4:train", iter_c4)]),
        ("code", n_c, [("iamtarun/python_code_instructions_18k_alpaca:train", iter_py_code)]),
        ("reasoning", n_r, [("open-thoughts/OpenThoughts-114k:train", iter_openthoughts)]),
        ("math", n_m, [("meta-math/MetaMathQA:train", iter_metamath)]),
        ("chat", n_ch, [("HuggingFaceH4/ultrachat_200k:train_sft", iter_ultrachat)]),
    ]
    seqs = []
    for nm, cnt, loaders in slices:
        ids = collect(nm, cnt * seqlen, loaders)
        t = torch.tensor(ids, dtype=torch.long).view(cnt, seqlen)
        seqs.append(t)
    # Interleave domains evenly across the 128 sequences so train/val splits are perfectly balanced!
    all_t = torch.cat(seqs, dim=0)  # [128, seqlen]
    # Deterministic domain-interleaved permutation
    perm = []
    offsets = [0, n_p, n_p + n_c, n_p + n_c + n_r, n_p + n_c + n_r + n_m]
    counts = [n_p, n_c, n_r, n_m, n_ch]
    for step in range(max(counts)):
        for off, cnt in zip(offsets, counts):
            if step < cnt:
                perm.append(off + step)
    all_t = all_t[perm].contiguous()
    torch.save(all_t, cache_pt)
    vol.commit()
    return all_t


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=96 * 1024, timeout=10800)
def run_blockwise_a7_qwen30b(
    profile: str,
    cal_samples: int = 128,
    cal_seqlen: int = 2048,
    gd_steps: int = 80,
    cd_sweeps: int = 2,
    ft_steps: int = 80,
    force: bool = False,
) -> dict:
    """
    Sequential error-compensated Blockwise A7-Aware Gauge Descent v2 + Exact 4D CD +
    Differentiable Continuous `.fspr` Refinement on 1x H100-80GB for `Qwen/Qwen3-30B-A3B`.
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
        generate_rht_signs_np,
        hadamard_matrix_np,
        prepare_hessian_batch_torch,
        prepare_hessian_torch,
        quantize_act_a7_rht_ste_torch,
        quantize_htwist_batch_torch,
        quantize_htwist_torch,
    )

    try:
        vol.reload()
    except Exception:
        pass

    model_key = "qwen3-30b-a3b"
    fspr_out_path = f"{CACHE_DIR}/fspr/{model_key}-{profile}-mixed-blockwise-a7.fspr"
    meta_out_path = Path(CACHE_DIR) / "cal_results" / f"{model_key}__{profile}__mixed__blockwise-a7.json"
    if (not force) and os.path.exists(fspr_out_path) and meta_out_path.exists():
        cached = json.loads(meta_out_path.read_text())
        print(f"[cache hit] {profile} blockwise-a7 already exists at {fspr_out_path}", flush=True)
        return cached

    t_start = time.time()
    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/{model_key}"
    cal_ids = _load_or_build_mixed_tokens(hf_dir, cal_samples, cal_seqlen)  # [128, 2048]
    n_seq, seqlen = cal_ids.shape
    n_val = 8  # First 8 domain-interleaved sequences (prose+code+reasoning+math+chat) held out for strict val!
    val_idx = list(range(0, n_val))
    train_idx = list(range(n_val, n_seq))

    print(f"[{profile} blockwise-a7] Loading HF BF16 model from {hf_dir}...", flush=True)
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

    # Precompute exact RoPE cos/sin tables [1, 1, seqlen, hd] for fast exact GQA attention
    inv_freq = 1.0 / (rope_theta ** (torch.arange(0, hd, 2, device=device, dtype=torch.float32) / float(hd)))
    pos_t = torch.arange(seqlen, device=device, dtype=torch.float32)
    freqs = torch.outer(pos_t, inv_freq)  # [seqlen, hd/2]
    emb_f = torch.cat([freqs, freqs], dim=-1)  # [seqlen, hd]
    rope_cos = emb_f.cos().view(1, 1, seqlen, hd)
    rope_sin = emb_f.sin().view(1, 1, seqlen, hd)
    h64 = torch.from_numpy(hadamard_matrix_np(64)).to(device=device, dtype=torch.float32)

    def apply_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        xf = x.to(torch.float32)
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + eps)) * w

    def apply_rope(x: torch.Tensor) -> torch.Tensor:
        # x: [B, H, S, hd]
        half = hd // 2
        x1, x2 = x[..., :half], x[..., half:]
        rot = torch.cat([-x2, x1], dim=-1)
        return x * rope_cos + rot * rope_sin

    # Initial embeddings on CPU [128, 2048, 2048] bf16 (~1.07 GB each)
    with torch.no_grad():
        emb_mod = model.model.embed_tokens.to(device)
        hidden_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        for i in range(0, n_seq, 4):
            hidden_bf16[i : i + 4] = emb_mod(cal_ids[i : i + 4].to(device)).cpu()
        emb_mod.to("cpu")
    hidden_quant = hidden_bf16.clone()

    # Quantize lm_head & write .fspr v3 header
    fspr_tmp_path = f"/tmp/{model_key}-{profile}-mixed-blockwise-a7.fspr"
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

    # Position IDs & RoPE embeddings for HF teacher layer forward
    pos_ids_1 = torch.arange(seqlen, device=device).unsqueeze(0)
    rotary_emb = model.model.rotary_emb.to(device)
    with torch.no_grad():
        hf_pos_emb = rotary_emb(torch.empty((1, seqlen, d), device=device, dtype=torch.bfloat16), pos_ids_1)

    from twindragon_polytope import get_polytope_lut_torch, quantize_polytope_batch_torch

    def decode_pack_i8(pk: dict) -> torch.Tensor:
        """Decode packed H-Twist or Polytope dict into exact integer lattice matrix [rows, cols] in int8 on GPU."""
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
            return {
                **pk,
                "indices": pk["indices"][r0:r1],
                "group_scales": pk["group_scales"][r0:r1],
            }
        return {
            **pk,
            "q_odd": pk["q_odd"][r0:r1],
            "twists": pk["twists"][r0:r1],
            "group_scales": pk["group_scales"][r0:r1],
        }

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

    for l in range(n_layers):
        tl = time.time()
        layer = layers[l].to(device)
        base_seed = (l + 1) * 1009

        # ------------------------------------------------------------------
        # Step 1: Exact BF16 Teacher Outputs + Sequential Student Hessians!
        # ------------------------------------------------------------------
        target_out_bf16 = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        target_router_bf16 = torch.empty((n_seq, seqlen, n_exp), dtype=torch.bfloat16)

        h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
        h_o = torch.zeros((n_q_h * hd, n_q_h * hd), device=device, dtype=torch.float64)
        h_gu = torch.zeros((n_exp, d, d), device=device, dtype=torch.float64)
        h_dn = torch.zeros((n_exp, moe_inter, moe_inter), device=device, dtype=torch.float64)
        n_attn = 0
        n_gu = [0] * n_exp
        n_dn = [0] * n_exp

        # Extract BF16 weights for fast manual student-Hessian forward + teacher targets
        w_in_norm = layer.input_layernorm.weight.data.to(torch.float32)
        w_post_norm = layer.post_attention_layernorm.weight.data.to(torch.float32)
        w_q_norm = layer.self_attn.q_norm.weight.data.to(torch.float32)
        w_k_norm = layer.self_attn.k_norm.weight.data.to(torch.float32)
        w_router = layer.mlp.gate.weight.data.to(torch.float32)
        exps_mod = layer.mlp.experts
        ri = int(exps_mod.intermediate_dim)

        with torch.no_grad():
            # 1a) Teacher BF16 targets on hidden_bf16
            for i in range(0, n_seq, 2):
                xb = hidden_bf16[i : i + 2].to(device)
                bsz_i = xb.shape[0]
                pe = (hf_pos_emb[0].expand(bsz_i, -1, -1), hf_pos_emb[1].expand(bsz_i, -1, -1))
                # Capture teacher router logits right after attention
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

            # 1b) Sequential Student Hessians on ACTUAL A7-quantized inputs `hidden_quant`!
            # Use training sequences ONLY (train_idx) so val sequences stay 100% unseen!
            for i in train_idx:
                xq = hidden_quant[i : i + 1].to(device)  # [1, S, d]
                xn = apply_rms_norm(xq, w_in_norm)
                xf2 = xn.reshape(-1, d).to(torch.float64)
                h_attn.addmm_(xf2.T, xf2)
                n_attn += xf2.shape[0]

                # Exact attention to get o_proj input
                q_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.q_proj.weight.data).view(1, seqlen, n_q_h, hd)
                k_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.k_proj.weight.data).view(1, seqlen, n_kv_h, hd)
                v_s = F.linear(xn.to(torch.bfloat16), layer.self_attn.v_proj.weight.data).view(1, seqlen, n_kv_h, hd)
                q_s = apply_rope(apply_rms_norm(q_s, w_q_norm).transpose(1, 2))
                k_s = apply_rope(apply_rms_norm(k_s, w_k_norm).transpose(1, 2))
                v_s = v_s.to(torch.float32).transpose(1, 2)
                attn_s = F.scaled_dot_product_attention(q_s, k_s, v_s, is_causal=True, enable_gqa=True)
                o_in = attn_s.transpose(1, 2).reshape(seqlen, n_q_h * hd).to(torch.float64)
                h_o.addmm_(o_in.T, o_in)

                h_mid = xq.to(torch.float32) + F.linear(o_in.to(torch.bfloat16), layer.self_attn.o_proj.weight.data).view(1, seqlen, d).to(torch.float32)
                xn_m = apply_rms_norm(h_mid, w_post_norm).reshape(seqlen, d)
                r_log = F.linear(xn_m, w_router)
                probs = F.softmax(r_log, dim=-1)
                _, top_idx = torch.topk(probs, k=top_k, dim=-1)  # [S, top_k]

                for e in range(n_exp):
                    mask_e = (top_idx == e).any(dim=-1)
                    cnt_e = int(mask_e.sum().item())
                    if cnt_e == 0:
                        continue
                    xe = xn_m[mask_e]  # [cnt, d]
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
            gu_tot = sum(n_gu)
            dn_tot = sum(n_dn)
            h_gu_mean = (h_gu.sum(dim=0) / max(gu_tot, 1)).to(torch.float32)
            h_dn_mean = (h_dn.sum(dim=0) / max(dn_tot, 1)).to(torch.float32)
            for e in range(n_exp):
                if n_gu[e] > 0:
                    h_gu_f[e] = (h_gu[e] / n_gu[e]).to(torch.float32)
                if n_dn[e] > 0:
                    h_dn_f[e] = (h_dn[e] / n_dn[e]).to(torch.float32)
            del h_gu, h_dn

        # ------------------------------------------------------------------
        # Step 2: Gauge Descent v2 + 2-Sweep Exact Discrete 4D Hurwitz CD
        # ------------------------------------------------------------------
        with torch.no_grad():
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
                        cd_sweeps=cd_sweeps, gauge_refine=gauge_cfg,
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
                        cd_sweeps=cd_sweeps, gauge_refine=gauge_cfg,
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

        # ------------------------------------------------------------------
        # Step 3: Blockwise Real-`A7` Functional Alignment of Continuous `.fspr` Params!
        # (Fixed integer Hurwitz/Polytope codes; tunes FP16 group_scales + FP32 norms + FP32 router!)
        # ------------------------------------------------------------------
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

        # Store initial continuous params for strict monotonic revert if val MSE does not improve
        sc_q0 = torch.from_numpy(q_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_k0 = torch.from_numpy(k_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_v0 = torch.from_numpy(v_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_o0 = torch.from_numpy(o_pk["group_scales"]).to(device=device, dtype=torch.float32)
        sc_g0 = torch.stack([torch.from_numpy(ep[0]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)
        sc_u0 = torch.stack([torch.from_numpy(ep[1]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)
        sc_d0 = torch.stack([torch.from_numpy(ep[2]["group_scales"]) for ep in exp_packs], dim=0).to(device=device, dtype=torch.float32)

        # Optimize multiplicative log-adjustments `delta_log` clamped to [-0.45, +0.45] (~[0.64x, 1.57x])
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
            # x_in: [B, S, d]
            bsz_s = x_in.shape[0]
            xn = apply_rms_norm(x_in, p_in_norm)
            xn_q = quantize_act_a7_rht_ste_torch(xn, s_qkv_rht, 64, h64, 128, qmax=63)
            q_out = lin_a7(xn_q, wint_q, eff_scale(sc_q0, dl_q), 128).view(bsz_s, seqlen, n_q_h, hd)
            k_out = lin_a7(xn_q, wint_k, eff_scale(sc_k0, dl_k), 128).view(bsz_s, seqlen, n_kv_h, hd)
            v_out = lin_a7(xn_q, wint_v, eff_scale(sc_v0, dl_v), 128).view(bsz_s, seqlen, n_kv_h, hd)

            q_out = apply_rope(apply_rms_norm(q_out, p_q_norm).transpose(1, 2))
            k_out = apply_rope(apply_rms_norm(k_out, p_k_norm).transpose(1, 2))
            v_out = v_out.transpose(1, 2)
            # Match real runtime F16 KV precision!
            k_f16 = k_out + (k_out.to(torch.float16).to(torch.float32) - k_out).detach()
            v_f16 = v_out + (v_out.to(torch.float16).to(torch.float32) - v_out).detach()
            attn = F.scaled_dot_product_attention(q_out, k_f16, v_f16, is_causal=True, enable_gqa=True)
            attn_flat = attn.transpose(1, 2).reshape(bsz_s, seqlen, n_q_h * hd)
            o_q = quantize_act_a7_rht_ste_torch(attn_flat, s_o_rht, 64, h64, 128, qmax=63)
            h_mid = x_in.to(torch.float32) + lin_a7(o_q, wint_o, eff_scale(sc_o0, dl_o), 128)

            xn_m = apply_rms_norm(h_mid, p_post_norm).reshape(-1, d)  # [T, d]
            r_log = F.linear(xn_m, p_router)
            probs = F.softmax(r_log, dim=-1)
            top_w, top_idx = torch.topk(probs, k=top_k, dim=-1)
            if norm_topk:
                top_w = top_w / top_w.sum(dim=-1, keepdim=True).clamp(min=1e-12)

            # Shared RHT + A7 quantization across all routed experts for gate_proj & up_proj!
            xn_m_q = quantize_act_a7_rht_ste_torch(xn_m, s_gu_rht, 64, h64, exp_gs, qmax=63)
            sc_g_eff = eff_scale(sc_g0, dl_g)
            sc_u_eff = eff_scale(sc_u0, dl_u)
            sc_d_eff = eff_scale(sc_d0, dl_d)

            mlp_out = torch.zeros_like(xn_m)
            # Flatten routing assignments and bucket by expert for fast sparse GPU execution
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
                    {"params": [dl_q, dl_k, dl_v, dl_o, dl_g, dl_u, dl_d], "lr": 3e-3, "weight_decay": 1e-4},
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
                # Teacher router KL alignment keeps sparse MoE routing locked to BF16!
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

        # Restore strictly best validation parameters!
        dl_q.data.copy_(best_state["dl_q"]); dl_k.data.copy_(best_state["dl_k"])
        dl_v.data.copy_(best_state["dl_v"]); dl_o.data.copy_(best_state["dl_o"])
        dl_g.data.copy_(best_state["dl_g"]); dl_u.data.copy_(best_state["dl_u"]); dl_d.data.copy_(best_state["dl_d"])
        p_in_norm.data.copy_(best_state["in_n"]); p_post_norm.data.copy_(best_state["post_n"])
        p_q_norm.data.copy_(best_state["q_n"]); p_k_norm.data.copy_(best_state["k_n"])
        p_router.data.copy_(best_state["router"])

        # ------------------------------------------------------------------
        # Step 4: Propagate REAL A7 Student Trajectory + Stream `.fspr` Layer!
        # ------------------------------------------------------------------
        next_hidden_quant = torch.empty_like(hidden_quant)
        with torch.no_grad():
            for i in range(0, n_seq, 2):
                pred_i, _ = forward_student_a7(hidden_quant[i : i + 2].to(device))
                next_hidden_quant[i : i + 2] = pred_i.to(torch.bfloat16).cpu()

            # Write exact FP16-rounded scales back into packs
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
        if l == 0 or (l + 1) % 4 == 0 or l == n_layers - 1:
            print(
                f"  [{profile} blockwise-a7] L{l+1:02d}/{n_layers}: val_rel_MSE "
                f"{val_pre:.5f} -> {best_val:.5f} ({gain_pct:+.1f}%) [{time.time()-tl:.1f}s]",
                flush=True,
            )

    writer.close()
    Path(fspr_out_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(fspr_tmp_path, fspr_out_path)
    os.remove(fspr_tmp_path)

    res = {
        "model": model_key,
        "profile": profile,
        "mode": "mixed-blockwise-a7",
        "gd_steps": gd_steps,
        "cd_sweeps": cd_sweeps,
        "ft_steps": ft_steps,
        "elapsed_s": round(time.time() - t_start, 1),
        "mean_block_gain_pct": round(float(np.mean([x["gain_pct"] for x in layer_logs])), 2),
        "final_layer_rel_mse": layer_logs[-1]["val_mse_post"],
        "fspr_path": fspr_out_path,
        "fspr_gib": round(os.path.getsize(fspr_out_path) / (1024**3), 2),
        "layers": layer_logs,
    }
    meta_out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_out_path.write_text(json.dumps(res, indent=2))
    vol.commit()
    print(
        f"[{profile} blockwise-a7] DONE in {res['elapsed_s']}s | mean block MSE gain: "
        f"{res['mean_block_gain_pct']:+.2f}% | exported -> {fspr_out_path} ({res['fspr_gib']} GiB)",
        flush=True,
    )
    return res


@app.local_entrypoint()
def main(
    profiles: str = "moe-h2,moe-h23,moe-h3,moe-h34",
    gd_steps: int = 80,
    cd_sweeps: int = 2,
    ft_steps: int = 80,
    force: bool = False,
):
    prof_list = [p.strip() for p in profiles.split(",") if p.strip()]
    print(f"=== TRACK B: BLOCKWISE A7-AWARE GAUGE DESCENT v2 + EXACT 4D CD ({prof_list}) ===", flush=True)
    calls = [
        run_blockwise_a7_qwen30b.spawn(p, 128, 2048, gd_steps, cd_sweeps, ft_steps, force)
        for p in prof_list
    ]
    rows = [c.get() for c in calls]
    out_json = REPO_ROOT / "docs" / "qwen30b_blockwise_a7_results.json"
    out_json.write_text(json.dumps({"qwen30b_blockwise_a7": rows}, indent=2))
    print(f"\nSaved Track B manifest -> {out_json}", flush=True)

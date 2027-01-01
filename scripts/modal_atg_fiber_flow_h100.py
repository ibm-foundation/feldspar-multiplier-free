#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Full Hessian-Free ATG Functional-Fiber Flow vs. Plain STE-QAT vs. Hessian Seq-LDLQ SOTA
on `Qwen/Qwen3-1.7B` (`Td-C2g-O15` 2.625 bpw FP16-G128 & 2.56 bpw strict 0-mul `GroupPow2` `2^e`).

ZERO Hessians, ZERO Cholesky, ZERO LDLQ!

Compares head-to-head (exact same 240 steps, exact same 2x1024 tokens/step, exact same LRs):
  - Cond A (Plain STE-QAT Baseline): Fixed canonical RHT-64 + latent fiber dW + G128 scales
    under global Forward-KL `KL(p_BF16 || p_Q)` with live every-step E8-glued Oct1.5 snapping.
  - Cond B (Full Hessian-Free ATG Functional-Fiber Flow):
    Exact Architectural Gauge G_arch (SO(2048) residual + 224x SO(128) V<->O + exact diagonal
    RMSNorm_in, RMSNorm_post, Up<->Down) + latent KL-flat fiber dW + G128 scales under global
    Forward-KL with live every-step exact-gauge E8-glued Oct1.5 snapping!

Both compared directly against Hessian Seq-LDLQ + Scales-Only KL SOTA:
  WT2 = 15.432 (KL = 0.3150, Top-1 = 78.2%) | Held-out val6d = 6.862 (Top-1 = 84.7%).

Usage:
  uvx modal run scripts/modal_atg_fiber_flow_h100.py --profile c2g-o15 --modes fp16,pow2
"""

from __future__ import annotations

import math
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-atg-fiber-flow-h100"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

TD_RHT64_SIGN_MASK = 0x3C3C_EC1B_44E6_3FFA

h100_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
    )
    .env({
        "HF_HOME": f"{CACHE_DIR}/hf_home",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    })
)

app = modal.App(APP_NAME, image=h100_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ============================================================================
# Fast Batched Exact Oct1.5 E8-Glued Codebook & Projection (~1.2s / 1.7B model)
# ============================================================================

def _build_units_24_and_digits():
    units = [
        (2, 0, 0, 0), (0, 2, 0, 0), (0, 0, 2, 0), (0, 0, 0, 2),
        (1, 1, 1, 1), (1, 1, 1, -1), (1, 1, -1, 1), (1, 1, -1, -1),
        (1, -1, 1, 1), (1, -1, 1, -1), (1, -1, -1, 1), (1, -1, -1, -1),
        (-2, 0, 0, 0), (0, -2, 0, 0), (0, 0, -2, 0), (0, 0, 0, -2),
        (-1, -1, -1, -1), (-1, -1, -1, 1), (-1, -1, 1, -1), (-1, -1, 1, 1),
        (-1, 1, -1, -1), (-1, 1, -1, 1), (-1, 1, 1, -1), (-1, 1, 1, 1),
    ]
    digits = [
        (0, 0, 0, 0),
        (2, 0, 0, 0),
        (1, 1, 1, 1),
        (1, 1, 1, -1),
    ]
    return units, digits


def _mul_beta_pow(q, p):
    for _ in range(p):
        a, b, c, d = q
        q = (-a + b, -a - b, -c + d, -c - d)
    return q


def build_oct15_codebook_gpu(tail_len: int, device):
    """Build exact 4-bucket deduplicated E8-glued Oct1.5 codebook padded into single [4, M, 4] tensor."""
    import torch

    units, digits = _build_units_24_and_digits()
    seen = [set() for _ in range(4)]
    b_vecs = [[] for _ in range(4)]
    for b in range(4):
        seen[b].add((0, 0, 0, 0))
        b_vecs[b].append((0.0, 0.0, 0.0, 0.0))

    hi_combos = 1 << (2 * max(tail_len - 1, 0))
    for octave in range(3):
        for twist in range(2):
            if octave == 2 and twist == 1:
                continue
            for unit in range(24):
                lead = _mul_beta_pow(units[unit], twist + tail_len)
                for d0 in range(4):
                    t0 = _mul_beta_pow(digits[d0], twist) if d0 != 0 else (0, 0, 0, 0)
                    for hi in range(hi_combos):
                        acc = [lead[k] + t0[k] for k in range(4)]
                        for k in range(1, tail_len):
                            dk = (hi >> (2 * (k - 1))) & 3
                            if dk != 0:
                                tk = _mul_beta_pow(digits[dk], twist + k)
                                acc[0] += tk[0]; acc[1] += tk[1]; acc[2] += tk[2]; acc[3] += tk[3]
                        w = tuple(v << octave for v in acc)
                        if w not in seen[d0]:
                            seen[d0].add(w)
                            b_vecs[d0].append(tuple(float(v) for v in w))

    max_m = max(len(v) for v in b_vecs)
    vecs_pad = torch.zeros((4, max_m, 4), device=device, dtype=torch.float32)
    norms_pad = torch.full((4, max_m), 1e4, device=device, dtype=torch.float32)
    for b in range(4):
        v = torch.tensor(b_vecs[b], device=device, dtype=torch.float32)
        m = v.shape[0]
        vecs_pad[b, :m] = v
        norms_pad[b, :m] = (v * v).sum(dim=-1)

    vecs_i8 = vecs_pad.to(torch.int8).contiguous()                    # [4, M, 4] int8 exact!
    vecs_f16_t = vecs_pad.to(torch.float16).transpose(1, 2).contiguous()  # [4, 4, M] fp16
    norms_f16 = norms_pad.to(torch.float16).contiguous()              # [4, M] fp16
    max_rad = float(vecs_pad.abs().max().item())
    return vecs_pad, norms_pad, vecs_i8, vecs_f16_t, norms_f16, max_rad


def _hadamard_torch(n: int, device) -> "torch.Tensor":
    import numpy as np
    import torch
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return torch.tensor(h / math.sqrt(n), device=device, dtype=torch.float32)


def _rht64_signs_torch(cols: int, device) -> "torch.Tensor":
    import torch
    s = [(-1.0 if ((TD_RHT64_SIGN_MASK >> (j & 63)) & 1) else 1.0) for j in range(cols)]
    return torch.tensor(s, device=device, dtype=torch.float32)


def _apply_rht64_rows(w: "torch.Tensor", signs: "torch.Tensor", h64: "torch.Tensor") -> "torch.Tensor":
    r, c = w.shape
    return ((w * signs.unsqueeze(0)).view(r, c // 64, 64) @ h64.T).reshape(r, c)


def _apply_rht64_inv_rows(w: "torch.Tensor", signs: "torch.Tensor", h64: "torch.Tensor") -> "torch.Tensor":
    r, c = w.shape
    return ((w.view(r, c // 64, 64) @ h64).reshape(r, c)) * signs.unsqueeze(0)


def _snap_pow2(s: "torch.Tensor") -> "torch.Tensor":
    import torch
    return torch.pow(2.0, torch.round(torch.log2(torch.clamp(s, min=1e-12))))


def _round_fp16(s: "torch.Tensor") -> "torch.Tensor":
    import torch
    return torch.clamp(s, min=1e-7).to(torch.float16).to(torch.float32)


def fast_snap_oct15_e8_i8(
    u: "torch.Tensor",   # [R, C] fp32
    scales: "torch.Tensor",  # [R, G] fp32 (already rounded to fp16 or pow2)
    cb_tuple,
    group_size: int = 128,
) -> "torch.Tensor":
    """
    Ultra-fast batched E8-glued Oct1.5 nearest neighbor returning exact `int8` [R, C]!
    Uses a single batched FP16 TensorCore matmul across all 4 glue buckets simultaneously.
    """
    import torch

    vecs_pad, norms_pad, vecs_i8, vecs_f16_t, norms_f16, _ = cb_tuple
    rows, cols = u.shape
    ng = cols // group_size
    n_pairs = cols // 8
    max_m = vecs_pad.shape[1]

    with torch.no_grad():
        u_scaled = (u.view(rows, ng, group_size) / scales.unsqueeze(-1)).reshape(rows, n_pairs, 2, 4)
        q_out = torch.empty((rows, cols), device=u.device, dtype=torch.int8)
        # Process up to 1024 rows at once (for C2g M=481, 1024*768*481*2B = 756 MB peak, 1 kernel!)
        row_bs = 1024 if (max_m <= 600 and cols <= 2048) else (512 if max_m <= 600 else 128)
        use_fp16 = (max_m <= 2048) and (float(u_scaled.abs().max().item()) < 80.0)

        for r0 in range(0, rows, row_bs):
            r1 = min(r0 + row_bs, rows)
            rb = r1 - r0
            ta = u_scaled[r0:r1, :, 0, :].reshape(-1, 4)  # [N, 4]
            tb = u_scaled[r0:r1, :, 1, :].reshape(-1, 4)  # [N, 4]
            n_tot = ta.shape[0]

            if use_fp16:
                ta16 = ta.to(torch.float16)
                tb16 = tb.to(torch.float16)
                # [4, N, M] = norms[4, 1, M] - 2 * ([4, N, 4] @ [4, 4, M])
                # Loop 4 buckets into compact [4, N] best indices (avoids 4x giant [4, N, M] allocation!)
                best_cost = torch.full((n_tot,), float("inf"), device=u.device, dtype=torch.float32)
                best_b = torch.zeros((n_tot,), device=u.device, dtype=torch.long)
                best_ia = torch.zeros((n_tot,), device=u.device, dtype=torch.long)
                best_ib = torch.zeros((n_tot,), device=u.device, dtype=torch.long)
                for b in range(4):
                    sa = torch.addmm(norms_f16[b].unsqueeze(0).expand(n_tot, -1), ta16, vecs_f16_t[b], beta=1.0, alpha=-2.0)
                    sb = torch.addmm(norms_f16[b].unsqueeze(0).expand(n_tot, -1), tb16, vecs_f16_t[b], beta=1.0, alpha=-2.0)
                    ia = sa.argmin(dim=-1)
                    ib = sb.argmin(dim=-1)
                    qa = vecs_pad[b][ia]
                    qb = vecs_pad[b][ib]
                    cost = (ta - qa).pow(2).sum(dim=-1) + (tb - qb).pow(2).sum(dim=-1)
                    better = cost < best_cost
                    best_cost = torch.where(better, cost, best_cost)
                    best_b = torch.where(better, b, best_b)
                    best_ia = torch.where(better, ia, best_ia)
                    best_ib = torch.where(better, ib, best_ib)
            else:
                best_cost = torch.full((n_tot,), float("inf"), device=u.device, dtype=torch.float32)
                best_b = torch.zeros((n_tot,), device=u.device, dtype=torch.long)
                best_ia = torch.zeros((n_tot,), device=u.device, dtype=torch.long)
                best_ib = torch.zeros((n_tot,), device=u.device, dtype=torch.long)
                for b in range(4):
                    sa = torch.addmm(norms_pad[b].unsqueeze(0).expand(n_tot, -1), ta, vecs_pad[b].T, beta=1.0, alpha=-2.0)
                    sb = torch.addmm(norms_pad[b].unsqueeze(0).expand(n_tot, -1), tb, vecs_pad[b].T, beta=1.0, alpha=-2.0)
                    ia = sa.argmin(dim=-1)
                    ib = sb.argmin(dim=-1)
                    qa = vecs_pad[b][ia]
                    qb = vecs_pad[b][ib]
                    cost = (ta - qa).pow(2).sum(dim=-1) + (tb - qb).pow(2).sum(dim=-1)
                    better = cost < best_cost
                    best_cost = torch.where(better, cost, best_cost)
                    best_b = torch.where(better, b, best_b)
                    best_ia = torch.where(better, ia, best_ia)
                    best_ib = torch.where(better, ib, best_ib)

            qa_i8 = vecs_i8[best_b, best_ia]  # [N, 4] int8
            qb_i8 = vecs_i8[best_b, best_ib]  # [N, 4] int8
            q_out[r0:r1] = torch.stack([qa_i8, qb_i8], dim=1).reshape(rb, cols)
        return q_out


def init_oct15_e8_rtn(
    u: "torch.Tensor",
    cb_tuple,
    group_size: int = 128,
    pow2_scales: bool = False,
    n_iters: int = 2,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Returns (q_int_i8 [R, C], scales_fp32 [R, G])."""
    import torch
    with torch.no_grad():
        rows, cols = u.shape
        ng = cols // group_size
        u_g = u.view(rows, ng, group_size)
        max_rad = cb_tuple[5]
        rms = u_g.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
        scales = (rms / (max_rad * 0.27)).clamp(min=1e-7)
        scales = _snap_pow2(scales) if pow2_scales else _round_fp16(scales)
        for _ in range(n_iters):
            qi = fast_snap_oct15_e8_i8(u, scales, cb_tuple, group_size)
            qf = qi.float().view(rows, ng, group_size)
            s_opt = ((u_g * qf).sum(dim=-1) / (qf * qf).sum(dim=-1).clamp(min=1e-12)).clamp(min=1e-7)
            scales = _snap_pow2(s_opt) if pow2_scales else _round_fp16(s_opt)
        qi = fast_snap_oct15_e8_i8(u, scales, cb_tuple, group_size)
        return qi, scales


def cayley_so(raw_m: "torch.Tensor", r0: "torch.Tensor") -> "torch.Tensor":
    import torch
    a = 0.5 * (raw_m - raw_m.transpose(-1, -2))
    eye = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    if a.ndim == 3:
        eye = eye.unsqueeze(0)
    return torch.linalg.solve(eye - a, (eye + a) @ r0)


# ============================================================================
# Shared Eval Helpers (Exact match to modal_atg_oct15_h100.py: BF16 15.138 / 7.171)
# ============================================================================

def load_wt2_and_cal6p(tokenizer):
    import torch
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    wt_text = Path(wt_path).read_text(encoding="utf-8")
    wt_flat = tokenizer(wt_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_eval = min(40, len(wt_flat) // 2048)
    wt2_ids = wt_flat[: n_eval * 2048].view(n_eval, 2048).contiguous()

    cal_path = f"{CACHE_DIR}/cal6p_mix_bal_qwen3_512x2048.pt"
    raw_cal = torch.load(cal_path, map_location="cpu", weights_only=False)
    if isinstance(raw_cal, dict):
        raw_cal = raw_cal.get("input_ids", raw_cal.get("ids", next(iter(raw_cal.values()))))
    train_pool = raw_cal[:448, :1024].to(torch.long).contiguous()
    val_pool = raw_cal[448:480, :1024].to(torch.long).contiguous()
    return wt2_ids, train_pool, val_pool


def eval_ppl_kl_top1(model, tokens_cpu, device, teacher=None, kl_chunks: int = 8):
    import torch
    import torch.nn.functional as F

    n_chunks = tokens_cpu.shape[0]
    total_nll, total_kl, total_kl_toks, total_top1, total_toks = 0.0, 0.0, 0, 0, 0
    with torch.no_grad():
        for i in range(n_chunks):
            inp = tokens_cpu[i:i + 1].to(device)
            logits = model(inp).logits[:, :-1, :].float()
            targets = inp[:, 1:]
            total_nll += float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum").item())
            nt = int(targets.numel())
            total_toks += nt
            if teacher is not None:
                ref = teacher(inp).logits[:, :-1, :].float()
                total_top1 += int((logits.argmax(dim=-1) == ref.argmax(dim=-1)).sum().item())
                if i < kl_chunks:
                    log_p = F.log_softmax(ref, dim=-1)
                    p = log_p.exp()
                    log_q = F.log_softmax(logits, dim=-1)
                    total_kl += float((p * (log_p - log_q)).sum(dim=-1).sum().item())
                    total_kl_toks += nt
    ppl = math.exp(total_nll / max(total_toks, 1))
    if teacher is None:
        return ppl
    return ppl, total_kl / max(total_kl_toks, 1), 100.0 * total_top1 / max(total_toks, 1)


# ============================================================================
# Unified Runner: Cond A (Plain STE-QAT + RHT-64) vs Cond B (Full ATG Functional-Fiber Flow)
# ============================================================================

def run_hessian_free_flow(
    model,
    teacher,
    pristine_sd: dict,
    cb_tuple,
    train_pool_cpu: "torch.Tensor",
    val_pool_cpu: "torch.Tensor",
    wt2_ids_cpu: "torch.Tensor",
    use_arch_gauge: bool,
    pow2_scales: bool,
    group_size: int = 128,
    steps: int = 160,
    freeze_after: int = 120,
    lr_dw: float = 5e-5,
    lr_scale: float = 3e-2,
    lr_m_res: float = 1.5e-4,
    lr_m_v: float = 6e-4,
    lr_diag: float = 1.5e-2,
) -> dict:
    """
    Runs 100% Hessian-free, LDLQ-free global Forward-KL flow:
      - `use_arch_gauge=False` (Cond A): Plain STE-QAT (fixed RHT-64 + latent dW + scales)
      - `use_arch_gauge=True`  (Cond B): Full ATG Functional-Fiber Flow
                                         (Exact G_arch + latent KL-flat fiber dW + scales)
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = next(model.parameters()).device
    model.load_state_dict(pristine_sd, strict=True)
    # Untie lm_head cleanly
    if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
        model.lm_head.weight = nn.Parameter(model.lm_head.weight.detach().clone())

    cfg = model.config
    L = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    n_q = int(cfg.num_attention_heads)
    n_kv = int(cfg.num_key_value_heads)
    n_rep = n_q // n_kv
    hd = int(getattr(cfg, "head_dim", d // n_q))
    inter = int(cfg.intermediate_size)
    names = ("q", "k", "v", "o", "gate", "up", "down")
    h64 = _hadamard_torch(64, device)
    signs_map = {
        d: _rht64_signs_torch(d, device),
        inter: _rht64_signs_torch(inter, device),
    }

    # Frozen base weights in BF16 (only 2.8 GB!)
    embed_base = model.model.embed_tokens.weight.detach().to(device=device, dtype=torch.bfloat16).clone()
    final_gamma = model.model.norm.weight.detach().to(device=device, dtype=torch.float32).clone()
    lm_head_base = (model.lm_head.weight.detach().to(device=device, dtype=torch.float32) * final_gamma.unsqueeze(0)).to(torch.bfloat16).clone()

    base_w: List[Dict[str, torch.Tensor]] = []
    for l in range(L):
        blk = model.model.layers[l]
        g_in = blk.input_layernorm.weight.detach().to(device=device, dtype=torch.float32)
        g_post = blk.post_attention_layernorm.weight.detach().to(device=device, dtype=torch.float32)
        if use_arch_gauge:
            # Exact unit-RMSNorm folding so R_res commutes 100% exactly with RMSNorm!
            base_w.append({
                "q": (blk.self_attn.q_proj.weight.detach().float() * g_in.unsqueeze(0)).to(torch.bfloat16).clone(),
                "k": (blk.self_attn.k_proj.weight.detach().float() * g_in.unsqueeze(0)).to(torch.bfloat16).clone(),
                "v": (blk.self_attn.v_proj.weight.detach().float() * g_in.unsqueeze(0)).to(torch.bfloat16).clone(),
                "o": blk.self_attn.o_proj.weight.detach().to(torch.bfloat16).clone(),
                "gate": (blk.mlp.gate_proj.weight.detach().float() * g_post.unsqueeze(0)).to(torch.bfloat16).clone(),
                "up": (blk.mlp.up_proj.weight.detach().float() * g_post.unsqueeze(0)).to(torch.bfloat16).clone(),
                "down": blk.mlp.down_proj.weight.detach().to(torch.bfloat16).clone(),
            })
        else:
            # Standard fixed RHT-64 coordinates (keep original RMSNorm weights untouched & frozen!)
            base_w.append({
                "q": _apply_rht64_rows(blk.self_attn.q_proj.weight.detach().float(), signs_map[d], h64).to(torch.bfloat16).clone(),
                "k": _apply_rht64_rows(blk.self_attn.k_proj.weight.detach().float(), signs_map[d], h64).to(torch.bfloat16).clone(),
                "v": _apply_rht64_rows(blk.self_attn.v_proj.weight.detach().float(), signs_map[d], h64).to(torch.bfloat16).clone(),
                "o": _apply_rht64_rows(blk.self_attn.o_proj.weight.detach().float(), signs_map[d], h64).to(torch.bfloat16).clone(),
                "gate": _apply_rht64_rows(blk.mlp.gate_proj.weight.detach().float(), signs_map[d], h64).to(torch.bfloat16).clone(),
                "up": _apply_rht64_rows(blk.mlp.up_proj.weight.detach().float(), signs_map[d], h64).to(torch.bfloat16).clone(),
                "down": _apply_rht64_rows(blk.mlp.down_proj.weight.detach().float(), signs_map[inter], h64).to(torch.bfloat16).clone(),
            })

    # Exact G_arch parameters (only used when use_arch_gauge=True)
    if use_arch_gauge:
        gen = torch.Generator(device="cpu").manual_seed(20260417)
        s_res = (torch.randint(0, 2, (d,), generator=gen).float() * 2.0 - 1.0).to(device)
        r0_res = _hadamard_torch(d, device) * s_res.unsqueeze(0)
        h128 = _hadamard_torch(hd, device)
        s_v = (torch.randint(0, 2, (L, n_kv, hd), generator=gen).float() * 2.0 - 1.0).to(device)
        r0_v = h128.view(1, 1, hd, hd) * s_v.unsqueeze(-2)

        m_res = nn.Parameter(torch.zeros((d, d), device=device, dtype=torch.float32))
        m_v = nn.Parameter(torch.zeros((L, n_kv, hd, hd), device=device, dtype=torch.float32))
        u_in = nn.Parameter(torch.zeros((L, d), device=device, dtype=torch.float32))
        u_post = nn.Parameter(torch.zeros((L, d), device=device, dtype=torch.float32))
        u_up = nn.Parameter(torch.zeros((L, inter), device=device, dtype=torch.float32))
    else:
        r0_res = r0_v = m_res = m_v = u_in = u_post = u_up = None

    # Latent KL-flat fiber parameters dW (FP32, initialized at 0!) + exact int8 q_ints + log_scales
    dw_list: List[Dict[str, nn.Parameter]] = []
    q_ints: List[Dict[str, torch.Tensor]] = []
    log_scales: List[Dict[str, nn.Parameter]] = []

    def compute_u(l: int, name: str, r_res, r_res_t, r_v_l, include_dw: bool = True):
        bw = base_w[l][name].float()
        if use_arch_gauge:
            if name in ("q", "k"):
                d_in = torch.exp(u_in[l].clamp(-2.5, 2.5))
                u = (bw @ r_res_t) * d_in.unsqueeze(0)
            elif name == "v":
                d_in = torch.exp(u_in[l].clamp(-2.5, 2.5))
                v_tmp = (bw @ r_res_t) * d_in.unsqueeze(0)
                u = torch.einsum("hij,hjk->hik", r_v_l, v_tmp.view(n_kv, hd, d)).reshape(n_kv * hd, d)
            elif name == "o":
                o_tmp = r_res @ bw
                u = torch.einsum("ohgj,hkj->ohgk", o_tmp.view(d, n_kv, n_rep, hd), r_v_l).reshape(d, n_q * hd)
            elif name == "gate":
                d_post = torch.exp(u_post[l].clamp(-2.5, 2.5))
                u = (bw @ r_res_t) * d_post.unsqueeze(0)
            elif name == "up":
                d_post = torch.exp(u_post[l].clamp(-2.5, 2.5))
                d_up = torch.exp(u_up[l].clamp(-2.5, 2.5))
                u = ((bw @ r_res_t) * d_post.unsqueeze(0)) / d_up.unsqueeze(1)
            else:  # down
                d_up = torch.exp(u_up[l].clamp(-2.5, 2.5))
                u = _apply_rht64_rows((r_res @ bw) * d_up.unsqueeze(0), signs_map[inter], h64)
        else:
            u = bw
        if include_dw:
            u = u + dw_list[l][name]
        return u

    # Initialize q_ints (int8!) and scales cleanly at step 0
    with torch.no_grad():
        r_res0 = r0_res if use_arch_gauge else None
        r_res0_t = r0_res.T if use_arch_gauge else None
        for l in range(L):
            dw_l, qi_l, ls_l = {}, {}, {}
            for name in names:
                bw_shape = base_w[l][name].shape
                dw_l[name] = nn.Parameter(torch.zeros(bw_shape, device=device, dtype=torch.float32))
            dw_list.append(dw_l)
            for name in names:
                u0 = compute_u(l, name, r_res0, r_res0_t, r0_v[l] if use_arch_gauge else None, include_dw=False)
                qi, sc = init_oct15_e8_rtn(u0, cb_tuple, group_size=group_size, pow2_scales=pow2_scales, n_iters=2)
                qi_l[name] = qi
                ls_l[name] = nn.Parameter(torch.log(sc.clamp(min=1e-7)))
            q_ints.append(qi_l)
            log_scales.append(ls_l)

    dw_params = [dw_list[l][name] for l in range(L) for name in names]
    scale_params = [log_scales[l][name] for l in range(L) for name in names]

    # Bind lazy checkpoint-safe wrapper modules
    live = {"r_res": None, "r_res_t": None, "r_v": None, "train_fiber": False}

    class FiberLinear(nn.Module):
        def __init__(self, layer_idx: int, proj_name: str):
            super().__init__()
            self.l = layer_idx
            self.name = proj_name

        def forward(self, x):
            l, name = self.l, self.name
            qi = q_ints[l][name]
            rows, cols = qi.shape
            ng = cols // group_size
            s_raw = torch.exp(log_scales[l][name].clamp(-16.0, 4.0))
            s_q = _snap_pow2(s_raw) if pow2_scales else _round_fp16(s_raw)
            s_eff = s_raw + (s_q - s_raw).detach()
            w_q = (qi.float().view(rows, ng, group_size) * s_eff.unsqueeze(-1)).reshape(rows, cols)

            if live["train_fiber"]:
                u = compute_u(l, name, live["r_res"], live["r_res_t"], live["r_v"][l] if use_arch_gauge else None, include_dw=True)
                w_ste = w_q + (u - u.detach())
            else:
                w_ste = w_q

            if (not use_arch_gauge) or (name == "down"):
                w_ste = _apply_rht64_inv_rows(w_ste, signs_map[cols], h64)
            return F.linear(x, w_ste.to(x.dtype))

    class ArchRmsNorm(nn.Module):
        def __init__(self, orig_eps: float, kind: str, layer_idx: int = -1):
            super().__init__()
            self.eps = orig_eps
            self.kind = kind
            self.l = layer_idx

        def forward(self, x):
            xf = x.float()
            inv_rms = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
            if self.kind == "final":
                return (xf * inv_rms).to(x.dtype)
            u_vec = u_in[self.l] if self.kind == "in" else u_post[self.l]
            u_use = u_vec if live["train_fiber"] else u_vec.detach()
            return (xf * inv_rms * torch.exp(-u_use.clamp(-2.5, 2.5))).to(x.dtype)

    class ArchEmbed(nn.Module):
        def forward(self, ids):
            e = F.embedding(ids, embed_base).float()
            return (e @ live["r_res_t"]).to(torch.bfloat16)

    class ArchLmHead(nn.Module):
        def forward(self, x):
            x_orig = (x.float() @ live["r_res"]).to(x.dtype)
            return F.linear(x_orig, lm_head_base.to(x.dtype))

    if use_arch_gauge:
        model.model.embed_tokens = ArchEmbed()
        model.model.norm = ArchRmsNorm(float(getattr(model.model.norm, "variance_epsilon", 1e-6)), "final")
        model.lm_head = ArchLmHead()

    for l in range(L):
        blk = model.model.layers[l]
        if use_arch_gauge:
            blk.input_layernorm = ArchRmsNorm(float(getattr(blk.input_layernorm, "variance_epsilon", 1e-6)), "in", l)
            blk.post_attention_layernorm = ArchRmsNorm(float(getattr(blk.post_attention_layernorm, "variance_epsilon", 1e-6)), "post", l)
        blk.self_attn.q_proj = FiberLinear(l, "q")
        blk.self_attn.k_proj = FiberLinear(l, "k")
        blk.self_attn.v_proj = FiberLinear(l, "v")
        blk.self_attn.o_proj = FiberLinear(l, "o")
        blk.mlp.gate_proj = FiberLinear(l, "gate")
        blk.mlp.up_proj = FiberLinear(l, "up")
        blk.mlp.down_proj = FiberLinear(l, "down")

    def prep_state(train_fiber: bool):
        if use_arch_gauge:
            r_res = cayley_so(m_res if train_fiber else m_res.detach(), r0_res)
            r_v = cayley_so(
                (m_v if train_fiber else m_v.detach()).view(L * n_kv, hd, hd),
                r0_v.view(L * n_kv, hd, hd),
            ).view(L, n_kv, hd, hd)
            live["r_res"] = r_res
            live["r_res_t"] = r_res.T
            live["r_v"] = r_v
        live["train_fiber"] = train_fiber

    def snap_all_live() -> Tuple[float, float]:
        with torch.no_grad():
            prep_state(train_fiber=False)
            flips, tot_p = 0, 0
            sum_sig, sum_err = 0.0, 0.0
            for l in range(L):
                rv_l = live["r_v"][l] if use_arch_gauge else None
                for name in names:
                    u = compute_u(l, name, live["r_res"], live["r_res_t"], rv_l, include_dw=True)
                    rows, cols = u.shape
                    ng = cols // group_size
                    s_raw = torch.exp(log_scales[l][name].detach().clamp(-16.0, 4.0))
                    s = _snap_pow2(s_raw) if pow2_scales else _round_fp16(s_raw)
                    new_qi = fast_snap_oct15_e8_i8(u, s, cb_tuple, group_size)
                    diff_p = (new_qi != q_ints[l][name]).view(rows, -1, 8).any(dim=-1)
                    flips += int(diff_p.sum().item())
                    tot_p += int(diff_p.numel())
                    q_ints[l][name].copy_(new_qi)
                    wh = (new_qi.float().view(rows, ng, group_size) * s.unsqueeze(-1)).reshape(rows, cols)
                    sum_sig += float(u.pow(2).sum().item())
                    sum_err += float((u - wh).pow(2).sum().item())
            return 100.0 * flips / max(tot_p, 1), 10.0 * math.log10(max(sum_sig, 1e-12) / max(sum_err, 1e-12))

    def eval_val_kl():
        was_tr = model.training
        model.train(False)
        with torch.no_grad():
            prep_state(train_fiber=False)
            tot_kl, tot_t = 0.0, 0
            for i in range(val_pool_cpu.shape[0]):
                inp = val_pool_cpu[i:i + 1].to(device)
                logits = model(inp).logits[:, :-1, :].float()
                ref = teacher(inp).logits[:, :-1, :].float()
                log_p = F.log_softmax(ref, dim=-1)
                p = log_p.exp()
                log_q = F.log_softmax(logits, dim=-1)
                tot_kl += float((p * (log_p - log_q)).sum(dim=-1).sum().item())
                tot_t += int(inp.shape[1] - 1)
        model.train(was_tr)
        return tot_kl / max(tot_t, 1)

    tag = "ATG-FIBER (G_arch+dW)" if use_arch_gauge else "PLAIN-QAT (RHT64+dW)"
    val_kl0 = eval_val_kl()
    print(f"  [{tag} step   0/{steps}] val_KL = {val_kl0:.5f} | GPU={torch.cuda.memory_allocated()/1e9:.1f} GB", flush=True)

    param_groups = [
        {"params": scale_params, "lr": lr_scale, "base_lr": lr_scale, "kind": "scale"},
        {"params": dw_params, "lr": 0.0, "base_lr": lr_dw, "kind": "dw"},
    ]
    gauge_clip_params = []
    if use_arch_gauge:
        param_groups += [
            {"params": [m_res], "lr": lr_m_res, "base_lr": lr_m_res, "kind": "gauge"},
            {"params": [m_v], "lr": lr_m_v, "base_lr": lr_m_v, "kind": "gauge"},
            {"params": [u_in, u_post, u_up], "lr": lr_diag, "base_lr": lr_diag, "kind": "gauge"},
        ]
        gauge_clip_params = [m_res, m_v, u_in, u_post, u_up]

    opt = torch.optim.Adam(param_groups)

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train(True)
    n_train = train_pool_cpu.shape[0]
    t0 = time.time()

    for step in range(1, steps + 1):
        # Smooth schedule: warm up dW over steps 1..15 while scales & G_arch kill initial outlier spike,
        # then cosine decay cleanly!
        cos_f = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - 1) / max(steps - 1, 1)))
        dw_warm = min(1.0, step / 15.0)
        for pg in opt.param_groups:
            if pg["kind"] == "dw":
                pg["lr"] = pg["base_lr"] * dw_warm * cos_f if step <= freeze_after else 0.0
            elif pg["kind"] == "gauge":
                pg["lr"] = pg["base_lr"] * cos_f if step <= freeze_after else 0.0
            else:
                pg["lr"] = pg["base_lr"] * cos_f

        train_fiber = (step <= freeze_after)
        if train_fiber and step > 1:
            flip_pct, sqnr_now = snap_all_live()
            if step % 20 == 0 or step == freeze_after:
                print(
                    f"    [{tag} Snap @ step {step:3d}] crossings={flip_pct:5.2f}% | "
                    f"W-SQNR={sqnr_now:.3f} dB | GPU={torch.cuda.memory_allocated()/1e9:.1f} GB",
                    flush=True,
                )

        opt.zero_grad()
        kl_acc = 0.0
        for mb in range(2):
            idx = ((step - 1) * 2 + mb) % n_train
            prep_state(train_fiber=train_fiber)
            inp = train_pool_cpu[idx:idx + 1].to(device)
            logits = model(inp).logits[:, :-1, :].float()
            with torch.no_grad():
                ref = teacher(inp).logits[:, :-1, :].float()
                log_p = F.log_softmax(ref, dim=-1)
                p = log_p.exp()
            log_q = F.log_softmax(logits, dim=-1)
            kl = (p * (log_p - log_q)).sum(dim=-1).mean()
            (kl * 0.5).backward()
            kl_acc += float(kl.item()) * 0.5

        # CRITICAL: Separate per-group gradient clipping so 1.4B dW norm NEVER crushes scales or G_arch!
        torch.nn.utils.clip_grad_norm_(scale_params, 1.0)
        if train_fiber:
            torch.nn.utils.clip_grad_norm_(dw_params, 1.0)
            if gauge_clip_params:
                torch.nn.utils.clip_grad_norm_(gauge_clip_params, 1.0)
        opt.step()

        if step == freeze_after:
            flip_pct, sqnr_now = snap_all_live()
            print(
                f"    [{tag} FREEZE Snap @ step {step:3d}] crossings={flip_pct:5.2f}% | W-SQNR={sqnr_now:.3f} dB",
                flush=True,
            )

        if step % 20 == 0 or step == steps:
            vkl = eval_val_kl()
            rel = 100.0 * (vkl - val_kl0) / max(val_kl0, 1e-12)
            print(
                f"  [{tag} step {step:3d}/{steps}] train_KL={kl_acc:.5f} | val_KL={vkl:.5f} ({rel:+.1f}%) | "
                f"GPU={torch.cuda.memory_allocated()/1e9:.1f} GB | {time.time() - t0:.1f}s",
                flush=True,
            )

    model.train(False)
    model.gradient_checkpointing_disable()
    prep_state(train_fiber=False)

    wt2_ppl, wt2_kl, wt2_t1 = eval_ppl_kl_top1(model, wt2_ids_cpu, device, teacher=teacher, kl_chunks=8)
    v6d_ppl, v6d_kl, v6d_t1 = eval_ppl_kl_top1(model, val_pool_cpu, device, teacher=teacher, kl_chunks=8)
    elapsed = time.time() - t0
    print(
        f"[FINAL {tag}] WT2={wt2_ppl:.3f} KL={wt2_kl:.4f} Top1={wt2_t1:.1f}% | "
        f"val6d={v6d_ppl:.3f} val_KL={v6d_kl:.4f} Top1={v6d_t1:.1f}% | {elapsed:.1f}s",
        flush=True,
    )
    del opt, dw_list, dw_params, log_scales, scale_params, q_ints, base_w
    torch.cuda.empty_cache()
    return dict(
        tag=tag, wt2=wt2_ppl, kl=wt2_kl, top1=wt2_t1,
        v6d=v6d_ppl, v6d_kl=v6d_kl, vt1=v6d_t1, elapsed=round(elapsed, 1),
    )


@app.function(
    gpu="H100",
    memory=64 * 1024,
    timeout=3600,
    volumes={CACHE_DIR: vol},
)
def run_atg_fiber_experiment_1_7b(
    profile: str = "c2g-o15",
    pow2_scales: bool = False,
    steps: int = 160,
    freeze_after: int = 120,
) -> dict:
    import copy
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    tail_len = {"c2g-o15": 2, "c3g-o15": 3}[profile]
    mode_tag = "GroupPow2 (2^e 0-mul, 2.56 bpw)" if pow2_scales else "FP16-G128 (2.625 bpw)"
    print(f"=== FULL HESSIAN-FREE ATG FUNCTIONAL-FIBER FLOW | {profile} | {mode_tag} ===", flush=True)

    hf_dir = f"{CACHE_DIR}/hf/qwen3-1.7b"
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16).to(device)
    model.eval()
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    wt2_ids, train_pool, val_pool = load_wt2_and_cal6p(tok)
    bf16_wt2 = eval_ppl_kl_top1(model, wt2_ids, device, teacher=None)
    bf16_v6d = eval_ppl_kl_top1(model, val_pool, device, teacher=None)
    print(f"[BF16 Ref] WT2 PPL = {bf16_wt2:.3f} | Held-out val6d PPL = {bf16_v6d:.3f}", flush=True)

    cb_tuple = build_oct15_codebook_gpu(tail_len, device)
    pristine_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # 1. Cond B FIRST: Full Hessian-Free ATG Functional-Fiber Flow (Exact G_arch + latent dW + scales)
    res_atg = run_hessian_free_flow(
        model, teacher, pristine_sd, cb_tuple, train_pool, val_pool, wt2_ids,
        use_arch_gauge=True, pow2_scales=pow2_scales, steps=steps, freeze_after=freeze_after,
    )

    # Reload pristine HF model cleanly before Cond A (since model modules were replaced)
    del model
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.bfloat16).to(device)
    model.eval()

    # 2. Cond A: Plain STE-QAT Baseline (Fixed RHT-64 + latent dW + scales, NO G_arch!)
    res_qat = run_hessian_free_flow(
        model, teacher, pristine_sd, cb_tuple, train_pool, val_pool, wt2_ids,
        use_arch_gauge=False, pow2_scales=pow2_scales, steps=steps, freeze_after=freeze_after,
    )

    return dict(
        profile=profile, mode=mode_tag, bf16_wt2=bf16_wt2, bf16_v6d=bf16_v6d,
        atg_fiber=res_atg, plain_qat=res_qat,
    )


@app.local_entrypoint()
def main(
    profile: str = "c2g-o15",
    modes: str = "fp16,pow2",
    steps: int = 160,
    freeze_after: int = 120,
):
    mode_list = [m.strip().lower() for m in modes.split(",") if m.strip()]
    handles = [
        (m, run_atg_fiber_experiment_1_7b.spawn(profile=profile, pow2_scales=(m == "pow2"), steps=steps, freeze_after=freeze_after))
        for m in mode_list
    ]

    print("\n" + "=" * 116)
    print(f"  FULL HESSIAN-FREE ATG FUNCTIONAL-FIBER FLOW vs PLAIN STE-QAT — Qwen3-1.7B ({profile}, ZERO HESSIANS, ZERO LDLQ!)")
    print("=" * 116)
    for m, h in handles:
        r = h.get()
        bw, bv = r["bf16_wt2"], r["bf16_v6d"]
        print(f"\n--- {r['profile']} | {r['mode']} (BF16 WT2={bw:.3f}, val6d={bv:.3f}) ---")
        for key in ("plain_qat", "atg_fiber"):
            v = r[key]
            print(
                f"  {v['tag']:24s} | WT2={v['wt2']:6.3f} (Δ={v['wt2'] - bw:+6.3f}) KL={v['kl']:.4f} Top1={v['top1']:4.1f}% | "
                f"val6d={v['v6d']:5.3f} (Δ={v['v6d'] - bv:+6.3f}) Top1={v['vt1']:4.1f}% | {v['elapsed']:.0f}s"
            )

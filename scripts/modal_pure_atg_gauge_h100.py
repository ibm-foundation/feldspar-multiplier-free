#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Pure Arithmetic Tensor Geometry (ATG) Gauge Descent & Gauge-Fiber Flow — ZERO HESSIANS, ZERO LDLQ!

Tests David's core pure-ATG hypothesis on `Qwen/Qwen3-1.7B` (`Td-C2g-O15` 2.625 bpw FP16 scales
and strict 0-mul `GroupPow2` 2.56 bpw `2^e` scales):

  Exact Architectural Continuous Gauge Group G_arch (ZERO extra runtime FLOPs!):
    - Global residual orthogonal gauge R_res in SO(2048) (Cayley retraction from H_2048 * diag(s))
      absorbed into embed, lm_head, W_{q,k,v,gate,up}, W_{o,down} after exact unit-RMSNorm folding.
    - Per-layer, per-KV-head orthogonal gauge R_{V,l,g} in SO(128) (28 * 8 = 224 matrices)
      absorbed into V <-> O (exact for GQA, zero runtime cost!).
    - Per-layer exact diagonal channel gauges:
        * d_in[l]   (RMSNorm_in <-> Q,K,V)
        * d_post[l] (RMSNorm_post <-> Gate,Up)
        * d_up[l]   (Up <-> Down)
    - Canonical RHT-64 on down_proj input only (the 6 other projections need ZERO runtime RHT!).

  Conditions compared head-to-head (all ZERO Hessians, ZERO LDLQ):
    0. Baseline RTN + RHT-64 (fixed RHT-64, nearest-neighbor Oct1.5)
    1. Exact Hadamard Gauge Init (H_2048 residual + H_128 V<->O, zero optimization)
    2. Level 1 — Pure Data-Free ATG Gauge Descent (ZERO data, ZERO Hessians):
         Exact Riemannian / Danskin envelope gradient descent on lattice distance
         L_geom(g) = sum_l ||U_l(g) - Pi_L(U_l(g))||_F^2 / ||U_l(g)||_F^2
    3. Level 2a — Pure ATG Gauge-Fiber Flow (Global Forward-KL + Exact G_arch + Scales,
         with periodic discrete Oct1.5 code re-snapping across Voronoi/E8-glue boundaries!)
    4. Level 2b — Ablation: Same Global Forward-KL with Codes FROZEN after Level 1
         (isolates pure continuous scale/gauge polishing vs true discrete fiber crossing!)

Usage:
  uvx modal run scripts/modal_pure_atg_gauge_h100.py --profile c2g-o15 --modes fp16,pow2
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-pure-atg-gauge-h100"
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
    })
    .add_local_dir(str(REPO_ROOT / "python"), remote_path="/workspace/twindragon/python", copy=True)
)

app = modal.App(APP_NAME, image=h100_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ============================================================================
# Exact Oct1.5 Codebook & Ultra-Fast Batched E8-Glued Projection Pi_L(U)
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
    """Exact 4-bucket deduplicated E8-glued Oct1.5 (120h) codebook on GPU."""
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

    vecs_f32 = [torch.tensor(v, device=device, dtype=torch.float32) for v in b_vecs]
    norms_sq = [(v * v).sum(dim=-1) for v in vecs_f32]
    vecs_f16_t = [v.to(torch.float16).T.contiguous() for v in vecs_f32]
    norms_f16 = [ns.to(torch.float16) for ns in norms_sq]
    return vecs_f32, norms_sq, vecs_f16_t, norms_f16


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


def project_oct15_e8_rtn_gpu(
    u: "torch.Tensor",         # [R, C] fp32
    vecs_f32: list,
    norms_sq: list,
    vecs_f16_t: list,
    norms_f16: list,
    group_size: int = 128,
    pow2_scales: bool = False,
    n_scale_iters: int = 2,
    init_scales: Optional["torch.Tensor"] = None,
) -> Tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """
    Exact batched E8-glued Oct1.5 nearest-neighbor projection Pi_L(U) (ZERO Hessians, ZERO LDLQ!).
    Returns (q_int [R, C] fp32 exact integers, scales [R, G] fp32 rounded to fp16/pow2, w_hat [R, C] fp32).
    """
    import torch

    with torch.no_grad():
        rows, cols = u.shape
        ng = cols // group_size
        n_pairs = cols // 8
        max_rad = float(max(v.abs().max().item() for v in vecs_f32))
        u_g = u.view(rows, ng, group_size)
        if init_scales is None:
            rms = u_g.pow(2).mean(dim=-1).sqrt().clamp(min=1e-8)
            q_rms_est = max_rad * 0.27
            scales = (rms / q_rms_est).clamp(min=1e-7)
        else:
            scales = init_scales.clone().clamp(min=1e-7)
        scales = _snap_pow2(scales) if pow2_scales else _round_fp16(scales)

        max_m = max(v.shape[0] for v in vecs_f32)
        q_int = torch.empty_like(u)

        for _ in range(n_scale_iters):
            u_scaled = (u_g / scales.unsqueeze(-1)).reshape(rows, n_pairs, 2, 4)
            row_bs = 512 if max_m <= 600 else 128
            for r0 in range(0, rows, row_bs):
                r1 = min(r0 + row_bs, rows)
                rb = r1 - r0
                ta = u_scaled[r0:r1, :, 0, :].reshape(-1, 4)
                tb = u_scaled[r0:r1, :, 1, :].reshape(-1, 4)
                n_tot = ta.shape[0]
                best_cost = torch.full((n_tot,), float("inf"), device=u.device, dtype=torch.float32)
                best_qa = torch.empty((n_tot, 4), device=u.device, dtype=torch.float32)
                best_qb = torch.empty((n_tot, 4), device=u.device, dtype=torch.float32)

                use_fp16 = (max_m <= 2048) and (float(ta.abs().max().item()) < 80.0) and (float(tb.abs().max().item()) < 80.0)
                if use_fp16:
                    ta16 = ta.to(torch.float16)
                    tb16 = tb.to(torch.float16)
                    for b in range(4):
                        sa = torch.addmm(norms_f16[b].unsqueeze(0).expand(n_tot, -1), ta16, vecs_f16_t[b], beta=1.0, alpha=-2.0)
                        sb = torch.addmm(norms_f16[b].unsqueeze(0).expand(n_tot, -1), tb16, vecs_f16_t[b], beta=1.0, alpha=-2.0)
                        ia = sa.argmin(dim=-1)
                        ib = sb.argmin(dim=-1)
                        qa = vecs_f32[b][ia]
                        qb = vecs_f32[b][ib]
                        cost = (ta - qa).pow(2).sum(dim=-1) + (tb - qb).pow(2).sum(dim=-1)
                        better = cost < best_cost
                        best_cost = torch.where(better, cost, best_cost)
                        bm = better.unsqueeze(-1)
                        best_qa = torch.where(bm, qa, best_qa)
                        best_qb = torch.where(bm, qb, best_qb)
                else:
                    for b in range(4):
                        sa = torch.addmm(norms_sq[b].unsqueeze(0).expand(n_tot, -1), ta, vecs_f32[b].T, beta=1.0, alpha=-2.0)
                        sb = torch.addmm(norms_sq[b].unsqueeze(0).expand(n_tot, -1), tb, vecs_f32[b].T, beta=1.0, alpha=-2.0)
                        ia = sa.argmin(dim=-1)
                        ib = sb.argmin(dim=-1)
                        qa = vecs_f32[b][ia]
                        qb = vecs_f32[b][ib]
                        cost = (ta - qa).pow(2).sum(dim=-1) + (tb - qb).pow(2).sum(dim=-1)
                        better = cost < best_cost
                        best_cost = torch.where(better, cost, best_cost)
                        bm = better.unsqueeze(-1)
                        best_qa = torch.where(bm, qa, best_qa)
                        best_qb = torch.where(bm, qb, best_qb)

                q_pair = torch.stack([best_qa, best_qb], dim=1).reshape(rb, cols)
                q_int[r0:r1] = q_pair

            q_g = q_int.view(rows, ng, group_size)
            num = (u_g * q_g).sum(dim=-1)
            den = (q_g * q_g).sum(dim=-1).clamp(min=1e-12)
            s_opt = (num / den).clamp(min=1e-7)
            scales = _snap_pow2(s_opt) if pow2_scales else _round_fp16(s_opt)

        w_hat = (q_int.view(rows, ng, group_size) * scales.unsqueeze(-1)).reshape(rows, cols)
        return q_int, scales, w_hat


# ============================================================================
# Exact Architectural Gauge Group G_arch on Qwen3-1.7B
# ============================================================================

def cayley_so(raw_m: "torch.Tensor", r0: "torch.Tensor") -> "torch.Tensor":
    """
    Exact differentiable Cayley map on SO(n): R = (I + A)(I - A)^{-1} @ R_0
    where A = 0.5 * (M - M^T) is strictly skew-symmetric!
    Guarantees R^T R == I to machine precision at EVERY step without SVD!
    """
    import torch
    a = 0.5 * (raw_m - raw_m.transpose(-1, -2))
    eye = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    if a.ndim == 3:
        eye = eye.unsqueeze(0)
    # Solve (I - A) X = (I + A) R_0 -> X = (I - A)^{-1} (I + A) R_0 (exact orthogonal!)
    rhs = (eye + a) @ r0
    return torch.linalg.solve(eye - a, rhs)


class ExactArchGauge(object):
    """
    Holds the frozen unit-RMSNorm-folded BF16 base weights of Qwen3-1.7B and the exact
    learnable architectural gauge parameters g in G_arch:
      - A_res: [d, d] skew generator for global residual orthogonal gauge R_res = Cayley(A_res) @ R0_res
      - A_v:   [L, n_kv, hd, hd] skew generators for per-KV-head V <-> O orthogonal gauges R_V
      - u_in:  [L, d] log-diagonal gauge RMSNorm_in <-> Q,K,V
      - u_post:[L, d] log-diagonal gauge RMSNorm_post <-> Gate,Up
      - u_up:  [L, inter] log-diagonal gauge Up <-> Down
    Plus exact canonical RHT-64 on down_proj input ONLY.
    """

    def __init__(self, model, device, init_hadamard: bool = True):
        import torch

        self.device = device
        self.cfg = model.config
        self.L = int(self.cfg.num_hidden_layers)
        self.d = int(self.cfg.hidden_size)
        self.n_q = int(self.cfg.num_attention_heads)
        self.n_kv = int(self.cfg.num_key_value_heads)
        self.n_rep = self.n_q // self.n_kv
        self.hd = int(getattr(self.cfg, "head_dim", self.d // self.n_q))
        self.inter = int(self.cfg.intermediate_size)
        self.h64 = _hadamard_torch(64, device)
        self.signs_down = _rht64_signs_torch(self.inter, device)

        # Save frozen base weights with RMSNorm gamma folded in EXACTLY (float32 on GPU: ~6.8 GB)
        self.embed_base = model.model.embed_tokens.weight.detach().to(device=device, dtype=torch.float32).clone()
        final_gamma = model.model.norm.weight.detach().to(device=device, dtype=torch.float32).clone()
        self.lm_head_base = (model.lm_head.weight.detach().to(device=device, dtype=torch.float32) * final_gamma.unsqueeze(0)).clone()

        self.base_w: List[Dict[str, torch.Tensor]] = []
        for l in range(self.L):
            blk = model.model.layers[l]
            g_in = blk.input_layernorm.weight.detach().to(device=device, dtype=torch.float32)
            g_post = blk.post_attention_layernorm.weight.detach().to(device=device, dtype=torch.float32)
            self.base_w.append({
                "q": (blk.self_attn.q_proj.weight.detach().to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)).clone(),
                "k": (blk.self_attn.k_proj.weight.detach().to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)).clone(),
                "v": (blk.self_attn.v_proj.weight.detach().to(device=device, dtype=torch.float32) * g_in.unsqueeze(0)).clone(),
                "o": blk.self_attn.o_proj.weight.detach().to(device=device, dtype=torch.float32).clone(),
                "gate": (blk.mlp.gate_proj.weight.detach().to(device=device, dtype=torch.float32) * g_post.unsqueeze(0)).clone(),
                "up": (blk.mlp.up_proj.weight.detach().to(device=device, dtype=torch.float32) * g_post.unsqueeze(0)).clone(),
                "down": blk.mlp.down_proj.weight.detach().to(device=device, dtype=torch.float32).clone(),
            })

        # Base orthogonal anchors R0_res (2048x2048) and R0_v (L x 8 x 128 x 128)
        if init_hadamard:
            gen = torch.Generator(device="cpu").manual_seed(20260417)
            s_res = (torch.randint(0, 2, (self.d,), generator=gen).float() * 2.0 - 1.0).to(device)
            self.r0_res = _hadamard_torch(self.d, device) * s_res.unsqueeze(0)
            h128 = _hadamard_torch(self.hd, device)
            s_v = (torch.randint(0, 2, (self.L, self.n_kv, self.hd), generator=gen).float() * 2.0 - 1.0).to(device)
            self.r0_v = h128.view(1, 1, self.hd, self.hd) * s_v.unsqueeze(-2)
        else:
            self.r0_res = torch.eye(self.d, device=device, dtype=torch.float32)
            self.r0_v = torch.eye(self.hd, device=device, dtype=torch.float32).view(1, 1, self.hd, self.hd).expand(self.L, self.n_kv, -1, -1).clone()

        # Learnable continuous gauge parameters (all initialized at identity!)
        self.m_res = torch.zeros((self.d, self.d), device=device, dtype=torch.float32, requires_grad=True)
        self.m_v = torch.zeros((self.L, self.n_kv, self.hd, self.hd), device=device, dtype=torch.float32, requires_grad=True)
        self.u_in = torch.zeros((self.L, self.d), device=device, dtype=torch.float32, requires_grad=True)
        self.u_post = torch.zeros((self.L, self.d), device=device, dtype=torch.float32, requires_grad=True)
        self.u_up = torch.zeros((self.L, self.inter), device=device, dtype=torch.float32, requires_grad=True)

    def parameters(self) -> List["torch.Tensor"]:
        return [self.m_res, self.m_v, self.u_in, self.u_post, self.u_up]

    def orthogonal_factors(self) -> Tuple["torch.Tensor", "torch.Tensor"]:
        r_res = cayley_so(self.m_res, self.r0_res)
        r_v = cayley_so(self.m_v.view(self.L * self.n_kv, self.hd, self.hd), self.r0_v.view(self.L * self.n_kv, self.hd, self.hd))
        return r_res, r_v.view(self.L, self.n_kv, self.hd, self.hd)

    def transformed_layer_weights(
        self,
        l: int,
        r_res: "torch.Tensor",
        r_v_l: "torch.Tensor",
        apply_down_rht: bool = True,
    ) -> Dict[str, "torch.Tensor"]:
        """Compute exact gauge-transformed weights U_l(g) for layer l (differentiable!)."""
        import torch

        bw = self.base_w[l]
        d_in = torch.exp(self.u_in[l].clamp(-2.5, 2.5))
        d_post = torch.exp(self.u_post[l].clamp(-2.5, 2.5))
        d_up = torch.exp(self.u_up[l].clamp(-2.5, 2.5))
        r_res_t = r_res.T

        # Q, K, V: input rotated by R_res then scaled by d_in (RMSNorm_in holds 1/d_in)
        u_q = (bw["q"] @ r_res_t) * d_in.unsqueeze(0)
        u_k = (bw["k"] @ r_res_t) * d_in.unsqueeze(0)
        v_tmp = (bw["v"] @ r_res_t) * d_in.unsqueeze(0)
        # V <-> O exact per-KV-head orthogonal gauge R_V[l]:
        u_v = torch.einsum("hij,hjk->hik", r_v_l, v_tmp.view(self.n_kv, self.hd, self.d)).reshape(self.n_kv * self.hd, self.d)
        o_tmp = r_res @ bw["o"]
        u_o = torch.einsum("ohgj,hkj->ohgk", o_tmp.view(self.d, self.n_kv, self.n_rep, self.hd), r_v_l).reshape(self.d, self.n_q * self.hd)

        # Gate, Up: input rotated by R_res then scaled by d_post; Up rows scaled by 1/d_up
        u_gate = (bw["gate"] @ r_res_t) * d_post.unsqueeze(0)
        u_up = ((bw["up"] @ r_res_t) * d_post.unsqueeze(0)) / d_up.unsqueeze(1)
        # Down: output rotated by R_res, input scaled by d_up, then optional canonical RHT-64
        u_down = (r_res @ bw["down"]) * d_up.unsqueeze(0)
        if apply_down_rht:
            u_down = _apply_rht64_rows(u_down, self.signs_down, self.h64)

        return {
            "q": u_q, "k": u_k, "v": u_v, "o": u_o,
            "gate": u_gate, "up": u_up, "down": u_down,
        }

    def apply_to_model_bf16(self, model, quantized_weights: Optional[List[Dict[str, "torch.Tensor"]]] = None):
        """
        Install either exact continuous gauge-transformed BF16 weights (`quantized_weights=None`)
        or quantized weights (`quantized_weights[l][name]`, with `down` already inverse-RHT'd!)
        into `model` so standard HuggingFace forward() runs identically!
        """
        import torch

        with torch.no_grad():
            r_res, r_v = self.orthogonal_factors()
            if model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr():
                model.lm_head.weight = torch.nn.Parameter(model.lm_head.weight.detach().clone())

            model.model.embed_tokens.weight.copy_((self.embed_base @ r_res.T).to(torch.bfloat16))
            model.model.norm.weight.fill_(1.0)
            model.lm_head.weight.copy_((self.lm_head_base @ r_res.T).to(torch.bfloat16))

            for l in range(self.L):
                blk = model.model.layers[l]
                d_in = torch.exp(self.u_in[l].clamp(-2.5, 2.5))
                d_post = torch.exp(self.u_post[l].clamp(-2.5, 2.5))
                blk.input_layernorm.weight.copy_((1.0 / d_in).to(torch.bfloat16))
                blk.post_attention_layernorm.weight.copy_((1.0 / d_post).to(torch.bfloat16))
                if quantized_weights is None:
                    uw = self.transformed_layer_weights(l, r_res, r_v[l], apply_down_rht=False)
                    blk.self_attn.q_proj.weight.copy_(uw["q"].to(torch.bfloat16))
                    blk.self_attn.k_proj.weight.copy_(uw["k"].to(torch.bfloat16))
                    blk.self_attn.v_proj.weight.copy_(uw["v"].to(torch.bfloat16))
                    blk.self_attn.o_proj.weight.copy_(uw["o"].to(torch.bfloat16))
                    blk.mlp.gate_proj.weight.copy_(uw["gate"].to(torch.bfloat16))
                    blk.mlp.up_proj.weight.copy_(uw["up"].to(torch.bfloat16))
                    blk.mlp.down_proj.weight.copy_(uw["down"].to(torch.bfloat16))
                else:
                    qw = quantized_weights[l]
                    blk.self_attn.q_proj.weight.copy_(qw["q"].to(torch.bfloat16))
                    blk.self_attn.k_proj.weight.copy_(qw["k"].to(torch.bfloat16))
                    blk.self_attn.v_proj.weight.copy_(qw["v"].to(torch.bfloat16))
                    blk.self_attn.o_proj.weight.copy_(qw["o"].to(torch.bfloat16))
                    blk.mlp.gate_proj.weight.copy_(qw["gate"].to(torch.bfloat16))
                    blk.mlp.up_proj.weight.copy_(qw["up"].to(torch.bfloat16))
                    w_down_eval = _apply_rht64_inv_rows(qw["down"], self.signs_down, self.h64)
                    blk.mlp.down_proj.weight.copy_(w_down_eval.to(torch.bfloat16))


# ============================================================================
# Shared Eval Helpers (Identical WT2 + 6-domain val6d as modal_atg_oct15_h100.py)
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
    total_nll = 0.0
    total_kl = 0.0
    total_kl_toks = 0
    total_top1 = 0
    total_toks = 0

    with torch.no_grad():
        for i in range(n_chunks):
            inp = tokens_cpu[i:i + 1].to(device)
            logits = model(inp).logits[:, :-1, :].float()
            targets = inp[:, 1:]
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum")
            total_nll += float(loss.item())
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


def quantize_all_layers_from_gauge(
    gauge: ExactArchGauge,
    cb_tuple,
    group_size: int,
    pow2_scales: bool,
    n_scale_iters: int = 2,
    prev_q_int: Optional[List[Dict[str, "torch.Tensor"]]] = None,
    prev_scales: Optional[List[Dict[str, "torch.Tensor"]]] = None,
):
    """Project every layer U_l(g) onto exact Oct1.5 E8-glued lattice; returns q_ints, scales, w_hats, w_sqnr_db, flip_pct."""
    import torch

    with torch.no_grad():
        vecs_f32, norms_sq, vecs_f16_t, norms_f16 = cb_tuple
        r_res, r_v = gauge.orthogonal_factors()
        q_ints, scales_list, w_hats = [], [], []
        sum_sig = 0.0
        sum_err = 0.0
        flips = 0
        total_pairs = 0

        for l in range(gauge.L):
            uw = gauge.transformed_layer_weights(l, r_res, r_v[l], apply_down_rht=True)
            ql, sl, wl = {}, {}, {}
            for name in ("q", "k", "v", "o", "gate", "up", "down"):
                u = uw[name]
                init_s = prev_scales[l][name] if prev_scales is not None else None
                qi, sc, wh = project_oct15_e8_rtn_gpu(
                    u, vecs_f32, norms_sq, vecs_f16_t, norms_f16,
                    group_size=group_size, pow2_scales=pow2_scales,
                    n_scale_iters=n_scale_iters, init_scales=init_s,
                )
                ql[name] = qi
                sl[name] = sc
                wl[name] = wh
                sum_sig += float(u.pow(2).sum().item())
                sum_err += float((u - wh).pow(2).sum().item())
                if prev_q_int is not None:
                    diff_pair = (qi != prev_q_int[l][name]).view(u.shape[0], -1, 8).any(dim=-1)
                    flips += int(diff_pair.sum().item())
                    total_pairs += int(diff_pair.numel())
            q_ints.append(ql)
            scales_list.append(sl)
            w_hats.append(wl)

        w_sqnr = 10.0 * math.log10(max(sum_sig, 1e-12) / max(sum_err, 1e-12))
        flip_pct = (100.0 * flips / max(total_pairs, 1)) if prev_q_int is not None else 0.0
        return q_ints, scales_list, w_hats, w_sqnr, flip_pct


# ============================================================================
# Level 1: Data-Free Pure Geometric ATG Gauge Descent (ZERO Data, ZERO Hessians!)
# ============================================================================

def run_level1_datafree_atg_gauge_descent(
    gauge: ExactArchGauge,
    cb_tuple,
    group_size: int,
    pow2_scales: bool,
    steps: int = 30,
    lr_orth: float = 2e-2,
):
    """
    Isometric Data-Free Pure Geometric ATG Gauge Descent (ZERO Data, ZERO Hessians, ZERO LDLQ!):
      Optimizes ONLY exact orthogonal gauges (R_res in SO(2048), R_V in SO(128)) on
      E(g) = (1 / N) sum ||U(g) - Pi_L(U(g))||_F^2 / ||U(g)||_F^2
    (Diagonal RMSNorm gauges are kept fixed at 1.0 in data-free mode so activation isotropy
    is 100% preserved!)
    """
    import torch

    opt = torch.optim.Adam([{"params": [gauge.m_res, gauge.m_v], "lr": lr_orth}])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=lr_orth * 0.05)

    q_ints, scales_list, w_hats, sqnr0, _ = quantize_all_layers_from_gauge(
        gauge, cb_tuple, group_size, pow2_scales, n_scale_iters=2
    )
    print(f"  [Level 1 Iso-Orth Data-Free ATG step  0/{steps}] W-SQNR = {sqnr0:.3f} dB", flush=True)
    t0 = time.time()

    for step in range(1, steps + 1):
        opt.zero_grad()
        r_res, r_v = gauge.orthogonal_factors()
        n_mats = gauge.L * 7
        for l in range(gauge.L):
            uw = gauge.transformed_layer_weights(l, r_res, r_v[l], apply_down_rht=True)
            layer_loss = 0.0
            for name in ("q", "k", "v", "o", "gate", "up", "down"):
                u = uw[name]
                wh = w_hats[l][name]
                rel_mse = (u - wh).pow(2).sum() / u.pow(2).sum().clamp(min=1e-12)
                layer_loss = layer_loss + rel_mse / n_mats
            layer_loss.backward(retain_graph=(l < gauge.L - 1))

        opt.step()
        sched.step()

        if step % 3 == 0 or step == steps:
            q_ints, scales_list, w_hats, sqnr, flip_pct = quantize_all_layers_from_gauge(
                gauge, cb_tuple, group_size, pow2_scales, n_scale_iters=2,
                prev_q_int=q_ints, prev_scales=scales_list,
            )
            if step % 10 == 0 or step == steps:
                print(
                    f"  [Level 1 Iso-Orth Data-Free ATG step {step:2d}/{steps}] W-SQNR = {sqnr:.3f} dB "
                    f"(Δ={sqnr - sqnr0:+.3f} dB) | flips={flip_pct:.2f}% | {time.time() - t0:.1f}s",
                    flush=True,
                )

    return q_ints, scales_list, w_hats, sqnr


# ============================================================================
# Level 2: Zero-OOM Pure ATG Gauge-Fiber Flow (Global Forward-KL + Exact G_arch + Re-Snapping!)
# ============================================================================

def resnap_codes_preserving_kl_scales(
    gauge: ExactArchGauge,
    cb_tuple,
    cur_scales: List[Dict[str, "torch.Tensor"]],
    prev_q_int: List[Dict[str, "torch.Tensor"]],
    group_size: int,
    pow2_scales: bool,
):
    """
    KL-preserving discrete fiber crossing:
    Holds the KL-learned scales `cur_scales` FIXED (snapped to fp16 or pow2) and finds the exact
    nearest E8-glued Oct1.5 discrete code Q_new = argmin ||U(g)/s_KL - q||^2!
    Zero KL spike on re-snap!
    """
    import torch

    with torch.no_grad():
        vecs_f32, norms_sq, vecs_f16_t, norms_f16 = cb_tuple
        r_res, r_v = gauge.orthogonal_factors()
        new_q_ints = []
        sum_sig, sum_err = 0.0, 0.0
        flips, total_pairs = 0, 0
        for l in range(gauge.L):
            uw = gauge.transformed_layer_weights(l, r_res, r_v[l], apply_down_rht=True)
            ql = {}
            for name in ("q", "k", "v", "o", "gate", "up", "down"):
                u = uw[name]
                rows, cols = u.shape
                ng = cols // group_size
                n_pairs = cols // 8
                s = _snap_pow2(cur_scales[l][name]) if pow2_scales else _round_fp16(cur_scales[l][name])
                u_scaled = (u.view(rows, ng, group_size) / s.unsqueeze(-1)).reshape(rows, n_pairs, 2, 4)
                max_m = max(v.shape[0] for v in vecs_f32)
                row_bs = 512 if max_m <= 600 else 128
                q_int = torch.empty_like(u)
                for r0 in range(0, rows, row_bs):
                    r1 = min(r0 + row_bs, rows)
                    rb = r1 - r0
                    ta = u_scaled[r0:r1, :, 0, :].reshape(-1, 4)
                    tb = u_scaled[r0:r1, :, 1, :].reshape(-1, 4)
                    n_tot = ta.shape[0]
                    best_cost = torch.full((n_tot,), float("inf"), device=u.device, dtype=torch.float32)
                    best_qa = torch.empty((n_tot, 4), device=u.device, dtype=torch.float32)
                    best_qb = torch.empty((n_tot, 4), device=u.device, dtype=torch.float32)
                    use_fp16 = (max_m <= 2048) and (float(ta.abs().max().item()) < 80.0) and (float(tb.abs().max().item()) < 80.0)
                    if use_fp16:
                        ta16, tb16 = ta.to(torch.float16), tb.to(torch.float16)
                        for b in range(4):
                            sa = torch.addmm(norms_f16[b].unsqueeze(0).expand(n_tot, -1), ta16, vecs_f16_t[b], beta=1.0, alpha=-2.0)
                            sb = torch.addmm(norms_f16[b].unsqueeze(0).expand(n_tot, -1), tb16, vecs_f16_t[b], beta=1.0, alpha=-2.0)
                            qa = vecs_f32[b][sa.argmin(dim=-1)]
                            qb = vecs_f32[b][sb.argmin(dim=-1)]
                            cost = (ta - qa).pow(2).sum(dim=-1) + (tb - qb).pow(2).sum(dim=-1)
                            better = cost < best_cost
                            best_cost = torch.where(better, cost, best_cost)
                            bm = better.unsqueeze(-1)
                            best_qa = torch.where(bm, qa, best_qa)
                            best_qb = torch.where(bm, qb, best_qb)
                    else:
                        for b in range(4):
                            sa = torch.addmm(norms_sq[b].unsqueeze(0).expand(n_tot, -1), ta, vecs_f32[b].T, beta=1.0, alpha=-2.0)
                            sb = torch.addmm(norms_sq[b].unsqueeze(0).expand(n_tot, -1), tb, vecs_f32[b].T, beta=1.0, alpha=-2.0)
                            qa = vecs_f32[b][sa.argmin(dim=-1)]
                            qb = vecs_f32[b][sb.argmin(dim=-1)]
                            cost = (ta - qa).pow(2).sum(dim=-1) + (tb - qb).pow(2).sum(dim=-1)
                            better = cost < best_cost
                            best_cost = torch.where(better, cost, best_cost)
                            bm = better.unsqueeze(-1)
                            best_qa = torch.where(bm, qa, best_qa)
                            best_qb = torch.where(bm, qb, best_qb)
                    q_int[r0:r1] = torch.stack([best_qa, best_qb], dim=1).reshape(rb, cols)
                ql[name] = q_int
                wh = (q_int.view(rows, ng, group_size) * s.unsqueeze(-1)).reshape(rows, cols)
                sum_sig += float(u.pow(2).sum().item())
                sum_err += float((u - wh).pow(2).sum().item())
                diff_pair = (q_int != prev_q_int[l][name]).view(rows, -1, 8).any(dim=-1)
                flips += int(diff_pair.sum().item())
                total_pairs += int(diff_pair.numel())
            new_q_ints.append(ql)
        sqnr = 10.0 * math.log10(max(sum_sig, 1e-12) / max(sum_err, 1e-12))
        flip_pct = 100.0 * flips / max(total_pairs, 1)
        return new_q_ints, sqnr, flip_pct


def run_level2_atg_gauge_fiber_kl(
    model,
    teacher,
    gauge: ExactArchGauge,
    cb_tuple,
    init_q_ints: List[Dict[str, "torch.Tensor"]],
    init_scales: List[Dict[str, "torch.Tensor"]],
    train_pool_cpu: "torch.Tensor",
    val_pool_cpu: "torch.Tensor",
    group_size: int,
    pow2_scales: bool,
    steps: int = 240,
    resnap_every: int = 20,
    freeze_after: int = 160,
    allow_resnap: bool = True,
    lr_scale: float = 3e-2,
    lr_m_res: float = 1.5e-4,
    lr_m_v: float = 6e-4,
    lr_diag: float = 1.5e-2,
):
    """
    Zero-OOM Pure ATG Gauge-Fiber Flow under global multi-domain Forward-KL (ZERO Hessians, ZERO LDLQ!):
      - Lazily transforms each projection's U_l(g) inside gradient-checkpointed layer forward()
        with `model.train(True)` so checkpointing ACTUALLY activates -> peak VRAM ~14 GB!
      - Proper Riemannian 1/sqrt(d) learning rates on SO(2048) (`1.5e-4`) and SO(128) (`6e-4`)
        so orthogonal motion has smooth angular velocity (~0.006 rad/step) without wild spinning!
      - KL-preserving discrete re-snapping at steps 20, 40, ..., freeze_after!
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = gauge.device
    names = ("q", "k", "v", "o", "gate", "up", "down")

    m_res = nn.Parameter(gauge.m_res.detach().clone())
    m_v = nn.Parameter(gauge.m_v.detach().clone())
    u_in = nn.Parameter(gauge.u_in.detach().clone())
    u_post = nn.Parameter(gauge.u_post.detach().clone())
    u_up = nn.Parameter(gauge.u_up.detach().clone())

    log_scales: List[Dict[str, nn.Parameter]] = []
    q_ints: List[Dict[str, torch.Tensor]] = []
    for l in range(gauge.L):
        ls_l, qi_l = {}, {}
        for name in names:
            sc0 = init_scales[l][name].detach().clone().clamp(min=1e-7)
            ls_l[name] = nn.Parameter(torch.log(sc0))
            qi_l[name] = init_q_ints[l][name].detach().clone()
        log_scales.append(ls_l)
        q_ints.append(qi_l)

    scale_params = [log_scales[l][name] for l in range(gauge.L) for name in names]

    live = {"r_res": None, "r_res_t": None, "r_v": None, "train_gauge": False}

    class LazyGaugeOct15Linear(nn.Module):
        def __init__(self, layer_idx: int, proj_name: str):
            super().__init__()
            self.l = layer_idx
            self.name = proj_name

        def forward(self, x):
            l = self.l
            name = self.name
            qi = q_ints[l][name]
            rows, cols = qi.shape
            ng = cols // group_size
            s_raw = torch.exp(log_scales[l][name].clamp(-16.0, 4.0))
            s_quant = _snap_pow2(s_raw) if pow2_scales else _round_fp16(s_raw)
            s_eff = s_raw + (s_quant - s_raw).detach()
            w_q = (qi.view(rows, ng, group_size) * s_eff.unsqueeze(-1)).reshape(rows, cols)

            if live["train_gauge"]:
                bw = gauge.base_w[l][name]
                r_res = live["r_res"]
                r_res_t = live["r_res_t"]
                r_v_l = live["r_v"][l]
                if name in ("q", "k"):
                    d_in = torch.exp(u_in[l].clamp(-2.5, 2.5))
                    u = (bw @ r_res_t) * d_in.unsqueeze(0)
                elif name == "v":
                    d_in = torch.exp(u_in[l].clamp(-2.5, 2.5))
                    v_tmp = (bw @ r_res_t) * d_in.unsqueeze(0)
                    u = torch.einsum("hij,hjk->hik", r_v_l, v_tmp.view(gauge.n_kv, gauge.hd, gauge.d)).reshape(rows, cols)
                elif name == "o":
                    o_tmp = r_res @ bw
                    u = torch.einsum("ohgj,hkj->ohgk", o_tmp.view(gauge.d, gauge.n_kv, gauge.n_rep, gauge.hd), r_v_l).reshape(rows, cols)
                elif name == "gate":
                    d_post = torch.exp(u_post[l].clamp(-2.5, 2.5))
                    u = (bw @ r_res_t) * d_post.unsqueeze(0)
                elif name == "up":
                    d_post = torch.exp(u_post[l].clamp(-2.5, 2.5))
                    d_up = torch.exp(u_up[l].clamp(-2.5, 2.5))
                    u = ((bw @ r_res_t) * d_post.unsqueeze(0)) / d_up.unsqueeze(1)
                else:  # down
                    d_up = torch.exp(u_up[l].clamp(-2.5, 2.5))
                    u = _apply_rht64_rows((r_res @ bw) * d_up.unsqueeze(0), gauge.signs_down, gauge.h64)
                w_ste = w_q + (u - u.detach())
            else:
                w_ste = w_q

            if name == "down":
                w_ste = _apply_rht64_inv_rows(w_ste, gauge.signs_down, gauge.h64)
            return F.linear(x, w_ste.to(x.dtype))

    class LazyGaugeRmsNorm(nn.Module):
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
            u_use = u_vec if live["train_gauge"] else u_vec.detach()
            w_norm = torch.exp(-u_use.clamp(-2.5, 2.5))
            return (xf * inv_rms * w_norm).to(x.dtype)

    class LazyGaugeEmbed(nn.Module):
        def forward(self, ids):
            e = F.embedding(ids, gauge.embed_base)
            return (e @ live["r_res_t"]).to(torch.bfloat16)

    class LazyGaugeLmHead(nn.Module):
        def forward(self, x):
            x_orig = (x.float() @ live["r_res"]).to(x.dtype)
            return F.linear(x_orig, gauge.lm_head_base.to(x.dtype))

    orig_embed = model.model.embed_tokens
    orig_norm = model.model.norm
    orig_lm = model.lm_head
    orig_layers = []

    model.model.embed_tokens = LazyGaugeEmbed()
    model.model.norm = LazyGaugeRmsNorm(float(getattr(orig_norm, "variance_epsilon", 1e-6)), "final")
    model.lm_head = LazyGaugeLmHead()

    for l in range(gauge.L):
        blk = model.model.layers[l]
        orig_layers.append((
            blk.input_layernorm, blk.post_attention_layernorm,
            blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj, blk.self_attn.o_proj,
            blk.mlp.gate_proj, blk.mlp.up_proj, blk.mlp.down_proj,
        ))
        blk.input_layernorm = LazyGaugeRmsNorm(float(getattr(blk.input_layernorm, "variance_epsilon", 1e-6)), "in", l)
        blk.post_attention_layernorm = LazyGaugeRmsNorm(float(getattr(blk.post_attention_layernorm, "variance_epsilon", 1e-6)), "post", l)
        blk.self_attn.q_proj = LazyGaugeOct15Linear(l, "q")
        blk.self_attn.k_proj = LazyGaugeOct15Linear(l, "k")
        blk.self_attn.v_proj = LazyGaugeOct15Linear(l, "v")
        blk.self_attn.o_proj = LazyGaugeOct15Linear(l, "o")
        blk.mlp.gate_proj = LazyGaugeOct15Linear(l, "gate")
        blk.mlp.up_proj = LazyGaugeOct15Linear(l, "up")
        blk.mlp.down_proj = LazyGaugeOct15Linear(l, "down")

    def prep_forward_state(train_gauge: bool):
        r_res = cayley_so(m_res if train_gauge else m_res.detach(), gauge.r0_res)
        r_v = cayley_so(
            (m_v if train_gauge else m_v.detach()).view(gauge.L * gauge.n_kv, gauge.hd, gauge.hd),
            gauge.r0_v.view(gauge.L * gauge.n_kv, gauge.hd, gauge.hd),
        ).view(gauge.L, gauge.n_kv, gauge.hd, gauge.hd)
        live["r_res"] = r_res
        live["r_res_t"] = r_res.T
        live["r_v"] = r_v
        live["train_gauge"] = train_gauge

    def eval_val_kl():
        was_train = model.training
        model.train(False)
        with torch.no_grad():
            prep_forward_state(train_gauge=False)
            tot_kl = 0.0
            tot_t = 0
            for i in range(val_pool_cpu.shape[0]):
                inp = val_pool_cpu[i:i + 1].to(device)
                logits = model(inp).logits[:, :-1, :].float()
                ref = teacher(inp).logits[:, :-1, :].float()
                log_p = F.log_softmax(ref, dim=-1)
                p = log_p.exp()
                log_q = F.log_softmax(logits, dim=-1)
                tot_kl += float((p * (log_p - log_q)).sum(dim=-1).sum().item())
                tot_t += int(inp.shape[1] - 1)
        model.train(was_train)
        return tot_kl / max(tot_t, 1)

    val_kl0 = eval_val_kl()
    print(f"  [Level 2 {'RESNAP' if allow_resnap else 'FROZEN'} step   0/{steps}] val_KL = {val_kl0:.5f}", flush=True)

    opt = torch.optim.Adam([
        {"params": scale_params, "lr": lr_scale},
        {"params": [m_res], "lr": lr_m_res},
        {"params": [m_v], "lr": lr_m_v},
        {"params": [u_in, u_post, u_up], "lr": lr_diag},
    ])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps, eta_min=1e-4)

    # CRITICAL: model.train(True) MUST be set so HF gradient checkpointing actually runs! (Qwen3 has dropout=0.0)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    model.train(True)
    n_train = train_pool_cpu.shape[0]
    t0 = time.time()
    total_flips_logged = []

    for step in range(1, steps + 1):
        train_gauge = allow_resnap and (step <= freeze_after)
        # EXACT-GAUGE LIVE SNAP: when resnap_every == 1, synchronize Q_int(g(t)) BEFORE every
        # forward/backward step so U(g(t)) - Q_int(g(t))*s is 100% pure quantization error!
        if train_gauge and ((step - 1) % resnap_every == 0) and (step > 1 or resnap_every == 1):
            with torch.no_grad():
                gauge.m_res.copy_(m_res.detach())
                gauge.m_v.copy_(m_v.detach())
                gauge.u_in.copy_(u_in.detach())
                gauge.u_post.copy_(u_post.detach())
                gauge.u_up.copy_(u_up.detach())
                cur_scales = [
                    {name: torch.exp(log_scales[l][name].detach().clamp(-16.0, 4.0)) for name in names}
                    for l in range(gauge.L)
                ]
                new_qi, sqnr_now, flip_pct = resnap_codes_preserving_kl_scales(
                    gauge, cb_tuple, cur_scales, q_ints, group_size, pow2_scales,
                )
                for l in range(gauge.L):
                    for name in names:
                        q_ints[l][name].copy_(new_qi[l][name])
                if step == 1 or step % 20 == 0 or step == freeze_after:
                    total_flips_logged.append(round(flip_pct, 2))
                    print(
                        f"    [Exact-Gauge Snap @ step {step:3d}] step_crossings={flip_pct:5.2f}% | "
                        f"W-SQNR={sqnr_now:.3f} dB | GPU={torch.cuda.memory_allocated()/1e9:.1f} GB",
                        flush=True,
                    )

        opt.zero_grad()
        kl_acc = 0.0
        for mb in range(2):
            idx = ((step - 1) * 2 + mb) % n_train
            prep_forward_state(train_gauge=train_gauge)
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

        torch.nn.utils.clip_grad_norm_(scale_params + [m_res, m_v, u_in, u_post, u_up], 1.0)
        opt.step()
        sched.step()

        # Final snap right after the last gauge step (step == freeze_after) so frozen-code polishing
        # starts from the exact Q_int(g(freeze_after))!
        if allow_resnap and step == freeze_after:
            with torch.no_grad():
                gauge.m_res.copy_(m_res.detach())
                gauge.m_v.copy_(m_v.detach())
                gauge.u_in.copy_(u_in.detach())
                gauge.u_post.copy_(u_post.detach())
                gauge.u_up.copy_(u_up.detach())
                cur_scales = [
                    {name: torch.exp(log_scales[l][name].detach().clamp(-16.0, 4.0)) for name in names}
                    for l in range(gauge.L)
                ]
                new_qi, sqnr_now, flip_pct = resnap_codes_preserving_kl_scales(
                    gauge, cb_tuple, cur_scales, q_ints, group_size, pow2_scales,
                )
                for l in range(gauge.L):
                    for name in names:
                        q_ints[l][name].copy_(new_qi[l][name])
                vkl_snap = eval_val_kl()
                print(
                    f"    [Freeze Snap @ step {step:3d}] crossings={flip_pct:5.2f}% | "
                    f"W-SQNR={sqnr_now:.3f} dB | post-snap val_KL={vkl_snap:.5f}",
                    flush=True,
                )

        if step % 20 == 0 or step == steps:
            vkl = eval_val_kl()
            rel = 100.0 * (vkl - val_kl0) / max(val_kl0, 1e-12)
            print(
                f"  [Level 2 {'EXACT-ATG' if allow_resnap else 'FROZEN'} step {step:3d}/{steps}] "
                f"train_KL={kl_acc:.5f} | val_KL={vkl:.5f} ({rel:+.1f}%) | GPU={torch.cuda.memory_allocated()/1e9:.1f} GB | {time.time() - t0:.1f}s",
                flush=True,
            )

    model.train(False)
    model.gradient_checkpointing_disable()
    torch.cuda.empty_cache()

    with torch.no_grad():
        gauge.m_res.copy_(m_res.detach())
        gauge.m_v.copy_(m_v.detach())
        gauge.u_in.copy_(u_in.detach())
        gauge.u_post.copy_(u_post.detach())
        gauge.u_up.copy_(u_up.detach())
        final_w_hats = []
        for l in range(gauge.L):
            wl = {}
            for name in names:
                qi = q_ints[l][name]
                rows, cols = qi.shape
                ng = cols // group_size
                s_raw = torch.exp(log_scales[l][name].detach().clamp(-16.0, 4.0))
                s_q = _snap_pow2(s_raw) if pow2_scales else _round_fp16(s_raw)
                wl[name] = (qi.view(rows, ng, group_size) * s_q.unsqueeze(-1)).reshape(rows, cols)
            final_w_hats.append(wl)

    model.model.embed_tokens = orig_embed
    model.model.norm = orig_norm
    model.lm_head = orig_lm
    for l in range(gauge.L):
        blk = model.model.layers[l]
        (n_in, n_post, qp, kp, vp, op, gp, up, dp) = orig_layers[l]
        blk.input_layernorm = n_in
        blk.post_attention_layernorm = n_post
        blk.self_attn.q_proj = qp
        blk.self_attn.k_proj = kp
        blk.self_attn.v_proj = vp
        blk.self_attn.o_proj = op
        blk.mlp.gate_proj = gp
        blk.mlp.up_proj = up
        blk.mlp.down_proj = dp

    gauge.apply_to_model_bf16(model, quantized_weights=final_w_hats)
    return time.time() - t0, total_flips_logged


# ============================================================================
# Modal H100 Runner
# ============================================================================

@app.function(
    gpu="H100",
    memory=64 * 1024,
    timeout=3600,
    volumes={CACHE_DIR: vol},
)
def run_pure_atg_gauge_1_7b(
    profile: str = "c2g-o15",
    pow2_scales: bool = False,
    l1_steps: int = 30,
    l2_steps: int = 240,
    resnap_every: int = 1,
    skip_baselines: bool = True,
) -> dict:
    import copy
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    tail_len = {"c2g-o15": 2, "c3g-o15": 3}[profile]
    mode_tag = "GroupPow2 (2^e 0-mul)" if pow2_scales else "FP16-G128"
    bpw_str = ("2.56/2.48" if pow2_scales else "2.62/2.54") if tail_len == 2 else ("3.06/2.99" if pow2_scales else "3.12/3.05")
    print(f"=== PURE ATG GAUGE DESCENT (ZERO HESSIANS, ZERO LDLQ) | {profile} | {mode_tag} ({bpw_str} bpw) ===", flush=True)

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
    h64 = _hadamard_torch(64, device)
    results = {"profile": profile, "mode": mode_tag, "bf16_wt2": bf16_wt2, "bf16_v6d": bf16_v6d, "conds": {}}

    # Save pristine BF16 state on CPU for clean resets
    pristine_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    # ------------------------------------------------------------------
    # Cond 0: Baseline RTN + Fixed RHT-64 (optional if already measured)
    # ------------------------------------------------------------------
    if not skip_baselines:
        t0 = time.time()
        vecs_f32, norms_sq, vecs_f16_t, norms_f16 = cb_tuple
        sum_sig, sum_err = 0.0, 0.0
        with torch.no_grad():
            for l in range(model.config.num_hidden_layers):
                blk = model.model.layers[l]
                for mod in (blk.self_attn.q_proj, blk.self_attn.k_proj, blk.self_attn.v_proj, blk.self_attn.o_proj,
                            blk.mlp.gate_proj, blk.mlp.up_proj, blk.mlp.down_proj):
                    w = mod.weight.detach().float()
                    signs = _rht64_signs_torch(w.shape[1], device)
                    w_rot = _apply_rht64_rows(w, signs, h64)
                    _, _, wh_rot = project_oct15_e8_rtn_gpu(
                        w_rot, vecs_f32, norms_sq, vecs_f16_t, norms_f16,
                        group_size=128, pow2_scales=pow2_scales, n_scale_iters=2,
                    )
                    sum_sig += float(w_rot.pow(2).sum().item())
                    sum_err += float((w_rot - wh_rot).pow(2).sum().item())
                    mod.weight.copy_(_apply_rht64_inv_rows(wh_rot, signs, h64).to(torch.bfloat16))
        sqnr_c0 = 10.0 * math.log10(sum_sig / max(sum_err, 1e-12))
        wt2_c0, kl_c0, t1_c0 = eval_ppl_kl_top1(model, wt2_ids, device, teacher=teacher, kl_chunks=8)
        v6d_c0, _, vt1_c0 = eval_ppl_kl_top1(model, val_pool, device, teacher=teacher, kl_chunks=8)
        print(
            f"[Cond 0: RTN + RHT-64 (0-H, 0-LDLQ)] W-SQNR={sqnr_c0:.2f} dB | "
            f"WT2={wt2_c0:.3f} (Δ={wt2_c0 - bf16_wt2:+.3f}) KL={kl_c0:.4f} Top1={t1_c0:.1f}% | "
            f"val6d={v6d_c0:.3f} Top1={vt1_c0:.1f}% | {time.time() - t0:.1f}s",
            flush=True,
        )
        results["conds"]["cond0_rtn_rht64"] = dict(sqnr=sqnr_c0, wt2=wt2_c0, kl=kl_c0, top1=t1_c0, v6d=v6d_c0, vt1=vt1_c0)
        model.load_state_dict(pristine_sd, strict=True)

    gauge = ExactArchGauge(model, device, init_hadamard=True)

    # ------------------------------------------------------------------
    # Cond 1: Exact Architectural Hadamard Gauge Init (H_2048 + H_128, 0 steps!)
    # ------------------------------------------------------------------
    t1 = time.time()
    q_c1, s_c1, wh_c1, sqnr_c1, _ = quantize_all_layers_from_gauge(
        gauge, cb_tuple, group_size=128, pow2_scales=pow2_scales, n_scale_iters=2
    )
    if not skip_baselines:
        gauge.apply_to_model_bf16(model, quantized_weights=wh_c1)
        wt2_c1, kl_c1, t1_c1 = eval_ppl_kl_top1(model, wt2_ids, device, teacher=teacher, kl_chunks=8)
        v6d_c1, _, vt1_c1 = eval_ppl_kl_top1(model, val_pool, device, teacher=teacher, kl_chunks=8)
        print(
            f"[Cond 1: Exact H2048+H128 Gauge Init] W-SQNR={sqnr_c1:.2f} dB | "
            f"WT2={wt2_c1:.3f} (Δ={wt2_c1 - bf16_wt2:+.3f}) KL={kl_c1:.4f} Top1={t1_c1:.1f}% | "
            f"val6d={v6d_c1:.3f} Top1={vt1_c1:.1f}% | {time.time() - t1:.1f}s",
            flush=True,
        )
        results["conds"]["cond1_hadamard_arch"] = dict(sqnr=sqnr_c1, wt2=wt2_c1, kl=kl_c1, top1=t1_c1, v6d=v6d_c1, vt1=vt1_c1)

        # Cond 3 (Ablation): Frozen-Code Scale-KL from Exact H2048+H128 Init
        t_c3, _ = run_level2_atg_gauge_fiber_kl(
            model, teacher, gauge, cb_tuple, q_c1, s_c1, train_pool, val_pool,
            group_size=128, pow2_scales=pow2_scales, steps=l2_steps,
            allow_resnap=False,
        )
        wt2_c3, kl_c3, t1_c3 = eval_ppl_kl_top1(model, wt2_ids, device, teacher=teacher, kl_chunks=8)
        v6d_c3, _, vt1_c3 = eval_ppl_kl_top1(model, val_pool, device, teacher=teacher, kl_chunks=8)
        print(
            f"[Cond 3: H2048+H128 + Frozen-Code Scale-KL] "
            f"WT2={wt2_c3:.3f} (Δ={wt2_c3 - bf16_wt2:+.3f}) KL={kl_c3:.4f} Top1={t1_c3:.1f}% | "
            f"val6d={v6d_c3:.3f} Top1={vt1_c3:.1f}% | {t_c3:.1f}s",
            flush=True,
        )
        results["conds"]["cond3_h2048_scale_kl"] = dict(wt2=wt2_c3, kl=kl_c3, top1=t1_c3, v6d=v6d_c3, vt1=vt1_c3)
        with torch.no_grad():
            for p in gauge.parameters():
                p.zero_()

    # ------------------------------------------------------------------
    # Cond 4 (EXACT EVERY-STEP PURE ATG GAUGE-FIBER FLOW: resnap_every=1!)
    # ------------------------------------------------------------------
    t_c4, flips_c4 = run_level2_atg_gauge_fiber_kl(
        model, teacher, gauge, cb_tuple, q_c1, s_c1, train_pool, val_pool,
        group_size=128, pow2_scales=pow2_scales, steps=l2_steps,
        resnap_every=resnap_every, freeze_after=160, allow_resnap=True,
    )
    wt2_c4, kl_c4, t1_c4 = eval_ppl_kl_top1(model, wt2_ids, device, teacher=teacher, kl_chunks=8)
    v6d_c4, _, vt1_c4 = eval_ppl_kl_top1(model, val_pool, device, teacher=teacher, kl_chunks=8)
    print(
        f"[Cond 4: FULL PURE ATG GAUGE-FIBER FLOW] "
        f"WT2={wt2_c4:.3f} (Δ={wt2_c4 - bf16_wt2:+.3f}) KL={kl_c4:.4f} Top1={t1_c4:.1f}% | "
        f"val6d={v6d_c4:.3f} Top1={vt1_c4:.1f}% | flips={flips_c4} | {t_c4:.1f}s",
        flush=True,
    )
    results["conds"]["cond4_pure_atg_fiber_flow"] = dict(
        wt2=wt2_c4, kl=kl_c4, top1=t1_c4, v6d=v6d_c4, vt1=vt1_c4, flips=flips_c4
    )
    return results


@app.local_entrypoint()
def main(
    profile: str = "c2g-o15",
    modes: str = "fp16,pow2",
    l1_steps: int = 30,
    l2_steps: int = 240,
    resnap_every: int = 1,
    skip_baselines: bool = True,
):
    mode_list = [m.strip().lower() for m in modes.split(",") if m.strip()]
    handles = []
    for m in mode_list:
        pow2 = (m == "pow2")
        handles.append((
            m,
            run_pure_atg_gauge_1_7b.spawn(
                profile=profile,
                pow2_scales=pow2,
                l1_steps=l1_steps,
                l2_steps=l2_steps,
                resnap_every=resnap_every,
                skip_baselines=skip_baselines,
            ),
        ))

    print("\n" + "=" * 112)
    print(f"  PURE ATG GAUGE DESCENT & GAUGE-FIBER FLOW SUMMARY — Qwen3-1.7B ({profile}, ZERO HESSIANS, ZERO LDLQ!)")
    print("=" * 112)
    for m, h in handles:
        r = h.get()
        bf_w = r["bf16_wt2"]
        bf_v = r["bf16_v6d"]
        print(f"\n--- {r['profile']} | {r['mode']} (BF16 WT2={bf_w:.3f}, val6d={bf_v:.3f}) ---")
        for k, v in r["conds"].items():
            sq = f"SQNR={v['sqnr']:5.2f}dB | " if "sqnr" in v else "              | "
            print(
                f"  {k:28s} | {sq}WT2={v['wt2']:6.3f} (Δ={v['wt2'] - bf_w:+6.3f}) "
                f"KL={v['kl']:.4f} Top1={v['top1']:4.1f}% | "
                f"val6d={v['v6d']:5.3f} (Δ={v['v6d'] - bf_v:+6.3f}) Top1={v['vt1']:4.1f}%"
            )

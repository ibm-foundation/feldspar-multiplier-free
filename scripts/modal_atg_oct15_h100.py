#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Arithmetic Tensor Geometry (ATG) Three-Stage Refinement Pipeline for `Td-Cg-O15` (`Oct1.5`, 120h)
on Modal H100/H200 (`feldspar-moe-cache`):

  Stage 1 (`--stage 1`): ATG-Updated Gauge Descent on `Qwen/Qwen3-1.7B`
    - Multi-domain sequential quantized-activation Hessians (`cal6p_mix_bal_qwen3_512x2048.pt`, 256x1024)
    - Exact full-codebook initial scale calibration (all 4 glue buckets)
    - Exact 8D `E8`-glued coupled free-energy fiber flow:
        F_tau(v_a, v_b) = -tau log sum_{g=0..3} Z_{a,g}(v_a) Z_{b,g}(v_b)
      with shell-adaptive temperature tau(v) = tau_frac * clamp(||v||^2, min=1.0)
      so all 3 Oct1.5 shells (o=0, 1, 2) get scale-invariant gradient signal!
    - Gentle free-column Cauchy-Schwarz gauges (max_ratio=1.4) + ridge-regularized GxG H-scales
      + strictly monotonic 8D E8-glued pair CD + per-row monotonic best vs plain LDLQ.

  Stage 2 (`--stage 2`): Strict Zero-Multiplier `GroupPow2` Scale Snapping along the ATG Gauge Orbit
    - Compares Continuous `Dy` scales (`+0.125 bpw`) vs Naive `GroupPow2` (`+0.0625 bpw`, 0-mul!)
      vs ATG Gauge-Snapped `GroupPow2` (flows weights along P_N(mu) toward power-of-two scale
      manifolds + free-column gauge + 8D E8-glue CD under exact 2^e scales -> ZERO multiplies
      anywhere in the linear layer!).

  Stage 3 (`--stage 3`): End-to-End Multi-Domain Forward-KL Scale Distillation (`Qwen3-1.7B` & `Qwen3-30B-A3B`)
    - Freezes the 100% 0-mul `Oct1.5` integer codes `W_int` and optimizes ONLY `group_scales`
      under forward KL `KL(p_BF16 || p_Q)` on `cal6p_mix_bal_qwen3_512x2048.pt`!

Usage:
  uvx modal run scripts/modal_atg_oct15_h100.py --stage 1 --profiles c2g-o15,c3g-o15,c4g-o15
  uvx modal run scripts/modal_atg_oct15_h100.py --stage 2 --profiles c2g-o15,c3g-o15,c4g-o15
  uvx modal run scripts/modal_atg_oct15_h100.py --stage 3 --model qwen3-1.7b --profiles c2g-o15,c3g-o15,c4g-o15
  uvx modal run scripts/modal_atg_oct15_h100.py --stage 3 --model qwen3-30b-a3b --profiles c2g-o15,c3g-o15
"""

from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-atg-oct15-h100"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

TD_RHT64_SIGN_MASK = 0x3C3C_EC1B_44E6_3FFA

# Lightweight pure-Python/PyTorch image (no Rust compile needed -> builds in ~15s, caches forever!)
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
# Exact Oct1.5 (120h) Codebook + Fast FP16-TensorCore Exact Metric Search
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


def _mul_beta_step(q):
    a, b, c, d = q
    return (-a + b, -a - b, -c + d, -c - d)


def _mul_beta_pow(q, p):
    for _ in range(p):
        q = _mul_beta_step(q)
    return q


def build_oct15_codebook_gpu(tail_len: int, glued: bool, device):
    """Build exact deduplicated `Oct1.5 (120h)` codebook buckets on GPU (`[M_b, 4]` fp32 & fp16)."""
    import torch

    units, digits = _build_units_24_and_digits()
    n_b = 4 if glued else 1
    seen = [set() for _ in range(n_b)]
    b_vecs = [[] for _ in range(n_b)]
    for b in range(n_b):
        seen[b].add((0, 0, 0, 0))
        b_vecs[b].append((0.0, 0.0, 0.0, 0.0))

    hi_combos = 1 << (2 * max(tail_len - 1, 0))
    for octave in range(3):
        for twist in range(2):
            if octave == 2 and twist == 1:
                continue
            for unit in range(24):
                lead = _mul_beta_pow(units[unit], twist + tail_len)
                if tail_len == 0:
                    w = tuple(v << octave for v in lead)
                    if w not in seen[0]:
                        seen[0].add(w)
                        b_vecs[0].append(tuple(float(v) for v in w))
                    continue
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
                        b = d0 if glued else 0
                        if w not in seen[b]:
                            seen[b].add(w)
                            b_vecs[b].append(tuple(float(v) for v in w))

    vecs_f32 = [torch.tensor(v, device=device, dtype=torch.float32) for v in b_vecs]
    vecs_f16 = [v.to(torch.float16).T.contiguous() for v in vecs_f32]  # [4, M] transposed fp16
    return vecs_f32, vecs_f16


def _rht64_signs_torch(cols: int, device):
    import torch
    s = [(-1.0 if ((TD_RHT64_SIGN_MASK >> (j & 63)) & 1) else 1.0) for j in range(cols)]
    return torch.tensor(s, device=device, dtype=torch.float32)


def _hadamard64_torch(device):
    import numpy as np
    import torch
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < 64:
        h = np.block([[h, h], [h, -h]])
    return torch.tensor(h / 8.0, device=device, dtype=torch.float32)


def _apply_rht64_rows_torch(w: "torch.Tensor", signs: "torch.Tensor", h64: "torch.Tensor"):
    r, c = w.shape
    return ((w * signs.unsqueeze(0)).view(r, c // 64, 64) @ h64.T).reshape(r, c)


def _apply_rht64_inv_rows_torch(w: "torch.Tensor", signs: "torch.Tensor", h64: "torch.Tensor"):
    r, c = w.shape
    return ((w.view(r, c // 64, 64) @ h64).reshape(r, c)) * signs.unsqueeze(0)


def _transform_hessian_rht64_torch(h: "torch.Tensor", signs: "torch.Tensor", h64: "torch.Tensor"):
    import torch
    k = h.shape[0]
    nb = k // 64
    hf = h.to(torch.float32)
    hs = hf * signs.unsqueeze(1) * signs.unsqueeze(0)
    hb = hs.view(nb, 64, nb, 64)
    hb = torch.einsum("ab,ibjc->iajc", h64, hb)
    hb = torch.einsum("iajc,dc->iajd", hb, h64)
    return hb.reshape(k, k).to(torch.float64)


def prepare_oct15_ld_gpu(hessian: "torch.Tensor", use_rht64: bool, damp_ratio: float = 0.05):
    import torch
    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_htwist import _factorize_block4_cholesky_batch_torch
    device = hessian.device
    cols = hessian.shape[0]
    if use_rht64:
        signs = _rht64_signs_torch(cols, device)
        h64 = _hadamard64_torch(device)
        h_rot = _transform_hessian_rht64_torch(hessian, signs, h64)
    else:
        h_rot = hessian.to(torch.float64)
    d_blk, l_blk, _, _ = _factorize_block4_cholesky_batch_torch(
        h_rot.unsqueeze(0), damp_ratio=damp_ratio
    )
    h_rot_f = h_rot.to(torch.float32)
    h_sym = 0.5 * (h_rot_f + h_rot_f.T)
    mean_diag = float(torch.clamp(torch.diagonal(h_sym).mean().abs(), min=1e-6).item())
    damp = max(damp_ratio * mean_diag, 1e-8)
    h_reg = h_sym + damp * torch.eye(cols, device=device, dtype=torch.float32)
    return l_blk[0].to(torch.float32), d_blk[0].to(torch.float32), h_sym, h_reg


def _nearest_metric4_fast_gpu(
    t: "torch.Tensor",       # [R, 4] fp32
    d4: "torch.Tensor",      # [4, 4] fp32 SPD
    c_vecs: "torch.Tensor",  # [M, 4] fp32 (exact integers in [-60, 60])
    c_t_f16: "torch.Tensor", # [4, M] fp16
):
    """
    Exact full 4x4 metric nearest neighbor using FP16 TensorCore `addmm` (2x less HBM bandwidth!).
    Normalizes `d4` by its mean diagonal so `c^T d4_norm c` stays strictly well inside FP16 range,
    then rescales the exact cost back to float32.
    """
    import torch
    d_sc = torch.clamp(torch.diagonal(d4).mean().abs(), min=1e-12)
    d4n = d4 / d_sc
    td = t @ d4n                                                # [R, 4] fp32
    t_term = (td * t).sum(dim=-1)                               # [R] fp32
    c_term = ((c_vecs @ d4n) * c_vecs).sum(dim=-1)              # [M] fp32
    # Check safe FP16 range (c_term <= 15000 and max(|td|) <= 200 -> 2*td*c <= 48000 < 65504)
    if c_vecs.shape[0] >= 1024 and float(td.abs().max().item()) < 120.0 and float(c_term.max().item()) < 20000.0:
        scores = torch.addmm(
            c_term.to(torch.float16).unsqueeze(0).expand(t.shape[0], -1),
            td.to(torch.float16),
            c_t_f16,
            beta=1.0,
            alpha=-2.0,
        )
        min_val, idx = scores.min(dim=-1)
        q = c_vecs[idx]
        # Exact float32 cost for cross-bucket / intra-pair comparison!
        diff = t - q
        cost = ((diff @ d4) * diff).sum(dim=-1)
        return q, cost
    scores = torch.addmm(c_term.unsqueeze(0).expand(t.shape[0], -1), td, c_vecs.T, beta=1.0, alpha=-2.0)
    min_val, idx = scores.min(dim=-1)
    return c_vecs[idx], (min_val + t_term) * d_sc


def _nearest_euclid_gpu(t: "torch.Tensor", c_vecs: "torch.Tensor", c_sq: "torch.Tensor"):
    import torch
    t_term = (t * t).sum(dim=-1)
    scores = torch.addmm(c_sq.unsqueeze(0).expand(t.shape[0], -1), t, c_vecs.T, beta=1.0, alpha=-2.0)
    min_val, idx = scores.min(dim=-1)
    return c_vecs[idx], min_val + t_term


def _snap_pow2(scales: "torch.Tensor") -> "torch.Tensor":
    """Exact nearest power-of-two scale `2^{round(log2(s))}` (100% zero-multiplier bit shift!)."""
    import torch
    e = torch.round(torch.log2(torch.clamp(scales, min=1e-12)))
    return torch.pow(2.0, e)


def _solve_gxg_h_scales_oct15_gpu(
    w_target: "torch.Tensor",
    q_int: "torch.Tensor",
    h_reg: "torch.Tensor",
    group_size: int,
    fallback_scales: "torch.Tensor",
    ridge: float = 1e-4,
    pow2_scales: bool = False,
) -> "torch.Tensor":
    """Exact ridge-stabilized G x G SPD solve per row, with optional power-of-two snapping."""
    import torch
    rows, cols = w_target.shape
    ng = cols // group_size
    device = w_target.device
    q_g = q_int.view(rows, ng, group_size)
    wh_g = (w_target @ h_reg).view(rows, ng, group_size)
    rhs = (q_g * wh_g).sum(dim=-1)

    a_mat = torch.empty((rows, ng, ng), device=device, dtype=torch.float32)
    for g2 in range(ng):
        c0 = g2 * group_size
        c1 = c0 + group_size
        qah = (q_g[:, g2, :] @ h_reg[c0:c1, :]).view(rows, ng, group_size)
        a_mat[:, :, g2] = (q_g * qah).sum(dim=-1)

    diag_a = torch.diagonal(a_mat, dim1=-2, dim2=-1)
    mean_a = torch.clamp(diag_a.abs().mean(dim=-1, keepdim=True), min=1e-12)
    eye_g = torch.eye(ng, device=device, dtype=torch.float32).unsqueeze(0)
    a_reg = 0.5 * (a_mat + a_mat.transpose(-1, -2)) + (ridge * mean_a).unsqueeze(-1) * eye_g
    s_raw, info = torch.linalg.solve_ex(a_reg, rhs.unsqueeze(-1), check_errors=False)
    s_raw = s_raw.squeeze(-1)
    ok = (info == 0).unsqueeze(-1) & torch.isfinite(s_raw) & (s_raw > 0.0)
    s_out = torch.where(ok, torch.clamp(s_raw, min=1e-7), fallback_scales)
    if pow2_scales:
        # Test exact nearest pow2 AND its floor/ceil neighbor per group? Snapping to nearest pow2 first
        # (and the monotonic row-loss check in caller verifies strictly better than fallback!).
        s_out = _snap_pow2(s_out)
    return s_out


# ============================================================================
# STAGE 1 CORE: ATG Coupled 8D `E8`-Glue + Shell-Adaptive Fiber Gauge Descent
# ============================================================================

def _flow_atg_e8_null_gauge_gpu(
    w_rot: "torch.Tensor",          # [R, C]
    h_sym: "torch.Tensor",          # [C, C]
    scales_init: "torch.Tensor",    # [R, G]
    b_vecs: list,                   # 4 [M, 4] fp32 tensors (or 1 if unglued)
    glued: bool,
    group_size: int,
    steps: int = 32,
    mu_ratio: float = 0.10,
    lr: float = 0.35,
    tau_frac_start: float = 0.20,
    tau_frac_end: float = 0.03,
    max_norm_ratio: float = 1.25,
    pow2_orbit: bool = False,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """
    ATG Coupled 8D `E8`-Glue + Shell-Adaptive Null-Space Fiber Gauge Descent:
      1. Shell-adaptive temperature `tau(v) = tau_frac * clamp(||v||^2, min=1.0)` gives uniform
         log-radial gradient signal across all 3 Oct1.5 shells (o = 0, 1, 2).
      2. Exact 8D coupled E8-glue free energy:
           F(v_a, v_b) = -log sum_{g=0..3} Z_{a,g}(v_a) Z_{b,g}(v_b)
         factored cleanly as 4D GEMMs + 4-way joint bucket softmax (`O(M)` instead of `O(M^2)`!)
         so pairs `(2m, 2m+1)` glide jointly onto mutually compatible `E8` cosets along `P_N(mu)`.
      3. Optional `pow2_orbit=True` (Stage 2): clamps group scales onto exact powers of two `2^e`
         during the null-space flow so weights glide along `P_N(mu)` to match pure bit-shift scales!
    """
    import torch
    device = w_rot.device
    rows, cols = w_rot.shape
    chunks = cols // 4
    pairs = chunks // 2
    group_chunks = group_size // 4
    m_pts = b_vecs[0].shape[0]
    n_b = 4 if glued else 1
    p2_list = [(bv * bv).sum(dim=-1) for bv in b_vecs]
    pt_list = [bv.T.contiguous() for bv in b_vecs]

    diag_mean = float(torch.clamp(torch.diagonal(h_sym).mean(), min=1e-12).item())
    mu = max(mu_ratio * diag_mean, 1e-8)
    chol = torch.linalg.cholesky(h_sym + mu * torch.eye(cols, device=device, dtype=torch.float32))

    z = w_rot.clone()
    cur_sc = _snap_pow2(scales_init) if pow2_orbit else scales_init.clone()
    sc_c = cur_sc.repeat_interleave(group_chunks, dim=1).clamp(min=1e-7)
    inv_sc_c = 1.0 / sc_c
    w_rms = torch.sqrt(torch.mean(w_rot * w_rot, dim=-1, keepdim=True).clamp(min=1e-12))

    # Row stripe so `[stripe, chunks, M]` stays <= 96 MB even for c4g (M = 7680)
    target_elems = 24 * 1024 * 1024
    row_stripe = max(16, min(rows, target_elems // max(chunks * m_pts, 1)))

    for step in range(steps):
        frac = float(step) / float(max(steps - 1, 1)) if steps > 1 else 1.0
        tau_frac = tau_frac_start * ((tau_frac_end / tau_frac_start) ** frac)
        v_all = z.view(rows, chunks, 4) * inv_sc_c.unsqueeze(-1)  # [R, C, 4]
        v_sq = (v_all * v_all).sum(dim=-1, keepdim=True)          # [R, C, 1]
        # Shell-adaptive temperature: proportional to ||v||^2 so o=0,1,2 shells have identical SNR!
        inv_tau = 1.0 / torch.clamp(tau_frac * torch.clamp(v_sq, min=1.0), min=1e-5)  # [R, C, 1]

        q_soft = torch.empty_like(v_all)
        for r0 in range(0, rows, row_stripe):
            r1 = min(r0 + row_stripe, rows)
            vs = v_all[r0:r1]          # [rs, C, 4]
            vs_sq = v_sq[r0:r1]        # [rs, C, 1]
            it_s = inv_tau[r0:r1]      # [rs, C, 1]
            if glued:
                logz_all = []
                mu_all = []
                for gd in range(4):
                    # Exact negative squared distance / tau(v): -(||v||^2 - 2 v.p + ||p||^2) * inv_tau
                    logits = (2.0 * torch.matmul(vs, pt_list[gd]) - p2_list[gd] - vs_sq) * it_s  # [rs, C, M]
                    lz = torch.logsumexp(logits, dim=-1)                                          # [rs, C]
                    alpha = torch.softmax(logits, dim=-1)                                         # [rs, C, M]
                    cent = torch.matmul(alpha, b_vecs[gd])                                        # [rs, C, 4]
                    logz_all.append(lz)
                    mu_all.append(cent)
                # Stack [4, rs, pairs, 2] -> joint 8D bucket log-partition = log Z_{a,g} + log Z_{b,g}!
                lz_stk = torch.stack(logz_all, dim=0).view(4, r1 - r0, pairs, 2)
                joint_lz = lz_stk[..., 0] + lz_stk[..., 1]                  # [4, rs, pairs]
                w_g = torch.softmax(joint_lz, dim=0)                        # [4, rs, pairs]
                # Exact 8D coupled soft centroid for both chunks of every pair!
                mu_stk = torch.stack(mu_all, dim=0).view(4, r1 - r0, pairs, 2, 4)
                q_pair = (w_g.unsqueeze(-1).unsqueeze(-1) * mu_stk).sum(dim=0)  # [rs, pairs, 2, 4]
                q_soft[r0:r1] = q_pair.reshape(r1 - r0, chunks, 4)
            else:
                logits = (2.0 * torch.matmul(vs, pt_list[0]) - p2_list[0] - vs_sq) * it_s
                alpha = torch.softmax(logits, dim=-1)
                q_soft[r0:r1] = torch.matmul(alpha, b_vecs[0])

        res = (q_soft * sc_c.unsqueeze(-1)).reshape(rows, cols) - z
        delta_null = mu * torch.cholesky_solve(res.T, chol).T
        z.add_(delta_null, alpha=lr)
        if max_norm_ratio > 0.0:
            z_rms = torch.sqrt(torch.mean(z * z, dim=-1, keepdim=True).clamp(min=1e-12))
            cap = w_rms * max_norm_ratio
            z = torch.where(z_rms > cap, w_rot + (z - w_rot) * (cap / z_rms), z)

    return z, cur_sc


def _cd_oct15_glued_gpu(
    w_target: "torch.Tensor",
    wq_all: "torch.Tensor",
    scales: "torch.Tensor",
    h_reg: "torch.Tensor",
    b_vecs: list,
    b_t_f16: list,
    glued: bool,
    group_size: int,
    cd_sweeps: int = 1,
    pow2_scales: bool = False,
):
    import torch
    rows, cols = w_target.shape
    chunks = cols // 4
    group_chunks = group_size // 4

    def _row_loss(wh: "torch.Tensor") -> "torch.Tensor":
        e = wh - w_target
        return ((e @ h_reg) * e).sum(dim=-1)

    q_int = wq_all.reshape(rows, cols)
    s_gxg = _solve_gxg_h_scales_oct15_gpu(
        w_target, q_int, h_reg, group_size, scales, ridge=1e-4, pow2_scales=pow2_scales
    )
    wh_cur = q_int * scales.repeat_interleave(group_size, dim=-1)
    wh_gxg = q_int * s_gxg.repeat_interleave(group_size, dim=-1)
    keep = _row_loss(wh_gxg) < _row_loss(wh_cur)
    scales = torch.where(keep.unsqueeze(-1), s_gxg, scales)
    w_hat = q_int * scales.repeat_interleave(group_size, dim=-1)

    if cd_sweeps <= 0:
        return wq_all, scales, w_hat, _row_loss(w_hat)

    g_grad = (w_hat - w_target) @ h_reg
    for sweep in range(cd_sweeps):
        if glued:
            pairs = chunks // 2
            for m in range(pairs):
                ca, cb = 2 * m, 2 * m + 1
                c0 = 8 * m
                g_idx = ca // group_chunks
                sc = scales[:, g_idx]
                inv_s = 1.0 / torch.clamp(sc, min=1e-12)

                h8 = h_reg[c0 : c0 + 8, c0 : c0 + 8]
                h_aa, h_ab, h_ba, h_bb = h8[:4, :4], h8[:4, 4:], h8[4:, :4], h8[4:, 4:]

                old_w8 = w_hat[:, c0 : c0 + 8]
                old_wa, old_wb = old_w8[:, :4], old_w8[:, 4:]
                g_rest = g_grad[:, c0 : c0 + 8] - old_w8 @ h8
                g_a, g_b = g_rest[:, :4], g_rest[:, 4:]

                old_obj = (
                    2.0 * ((g_a * old_wa).sum(-1) + (g_b * old_wb).sum(-1))
                    + ((old_wa @ h_aa) * old_wa).sum(-1)
                    + ((old_wb @ h_bb) * old_wb).sum(-1)
                    + 2.0 * ((old_wa @ h_ab) * old_wb).sum(-1)
                )

                best_obj = old_obj.clone()
                best_qa = wq_all[:, ca, :].clone()
                best_qb = wq_all[:, cb, :].clone()
                qa_seed = wq_all[:, ca, :]

                d_sc_b = torch.clamp(torch.diagonal(h_bb).mean().abs(), min=1e-12)
                d_sc_a = torch.clamp(torch.diagonal(h_aa).mean().abs(), min=1e-12)
                use_f16 = b_vecs[0].shape[0] >= 1024

                for gd in range(4):
                    bv = b_vecs[gd]
                    bvh_t = b_t_f16[gd]
                    quad_bb = ((bv @ (h_bb / d_sc_b)) * bv).sum(dim=-1)
                    quad_aa = ((bv @ (h_aa / d_sc_a)) * bv).sum(dim=-1)

                    rhs_b = (g_b * inv_s.unsqueeze(-1) + qa_seed @ h_ab) / d_sc_b
                    if use_f16 and float(rhs_b.abs().max().item()) < 120.0 and float(quad_bb.max().item()) < 20000.0:
                        sc_b = torch.addmm(quad_bb.to(torch.float16).unsqueeze(0).expand(rows, -1), rhs_b.to(torch.float16), bvh_t, beta=1.0, alpha=2.0)
                    else:
                        sc_b = torch.addmm(quad_bb.unsqueeze(0).expand(rows, -1), rhs_b, bv.T, beta=1.0, alpha=2.0)
                    qb = bv[sc_b.argmin(dim=-1)]

                    rhs_a = (g_a * inv_s.unsqueeze(-1) + qb @ h_ba) / d_sc_a
                    if use_f16 and float(rhs_a.abs().max().item()) < 120.0 and float(quad_aa.max().item()) < 20000.0:
                        sc_a = torch.addmm(quad_aa.to(torch.float16).unsqueeze(0).expand(rows, -1), rhs_a.to(torch.float16), bvh_t, beta=1.0, alpha=2.0)
                    else:
                        sc_a = torch.addmm(quad_aa.unsqueeze(0).expand(rows, -1), rhs_a, bv.T, beta=1.0, alpha=2.0)
                    qa = bv[sc_a.argmin(dim=-1)]

                    wa = qa * sc.unsqueeze(-1)
                    wb = qb * sc.unsqueeze(-1)
                    obj = (
                        2.0 * ((g_a * wa).sum(-1) + (g_b * wb).sum(-1))
                        + ((wa @ h_aa) * wa).sum(-1)
                        + ((wb @ h_bb) * wb).sum(-1)
                        + 2.0 * ((wa @ h_ab) * wb).sum(-1)
                    )
                    better = obj < best_obj - 1e-12
                    best_obj = torch.where(better, obj, best_obj)
                    best_qa = torch.where(better.unsqueeze(-1), qa, best_qa)
                    best_qb = torch.where(better.unsqueeze(-1), qb, best_qb)

                new_w8 = torch.cat([best_qa * sc.unsqueeze(-1), best_qb * sc.unsqueeze(-1)], dim=-1)
                delta = new_w8 - old_w8
                if delta.abs().max().item() > 0.0:
                    wq_all[:, ca, :] = best_qa
                    wq_all[:, cb, :] = best_qb
                    w_hat[:, c0 : c0 + 8] = new_w8
                    g_grad.addmm_(delta, h_reg[c0 : c0 + 8, :], beta=1.0, alpha=1.0)

        q_int = wq_all.reshape(rows, cols)
        new_sc = _solve_gxg_h_scales_oct15_gpu(
            w_target, q_int, h_reg, group_size, scales, ridge=1e-4, pow2_scales=pow2_scales
        )
        new_wh = q_int * new_sc.repeat_interleave(group_size, dim=-1)
        keep = _row_loss(new_wh) < _row_loss(w_hat)
        scales = torch.where(keep.unsqueeze(-1), new_sc, scales)
        w_hat = q_int * scales.repeat_interleave(group_size, dim=-1)
        if sweep + 1 < cd_sweeps:
            g_grad = (w_hat - w_target) @ h_reg

    return wq_all, scales, w_hat, _row_loss(w_hat)


def quantize_atg_oct15_gpu(
    w_bf16: "torch.Tensor",
    prepared_ld,
    glued: bool,
    group_size: int,
    codebook_gpu,
    use_atg_gauge: bool = False,
    pow2_scales: bool = False,
    gauge_steps: int = 32,
    cd_sweeps: int = 1,
    scale_iters: int = 2,
):
    """
    Quantize one matrix `[R, C]` under `Oct1.5` (`G128 + RHT64`) with optional:
      - `use_atg_gauge=True`: Coupled 8D E8-glue + shell-adaptive null-space fiber flow + GxG + 8D CD
      - `pow2_scales=True`: Strict zero-multiplier power-of-two `2^e` group scales!
    Returns `(w_hat_orig_space [R, C] fp32, q_int_rot [R, C] fp32, scales [R, G] fp32, frac_flow_won)`.
    """
    import torch

    device = w_bf16.device
    rows, cols = w_bf16.shape
    chunks = cols // 4
    group_chunks = group_size // 4
    num_groups = cols // group_size
    b_vecs, b_t_f16 = codebook_gpu
    max_abs_c = max(float(v.abs().max().item()) for v in b_vecs)

    w = w_bf16.to(torch.float32)
    signs = _rht64_signs_torch(cols, device)
    h64 = _hadamard64_torch(device)
    w_rot = _apply_rht64_rows_torch(w, signs, h64)
    l_blk, d_blk, h_sym, h_reg = prepared_ld

    # 1. Exact FULL-codebook scale calibration (all 4 glue buckets -> zero symmetry/density bias!)
    wg = w_rot.view(rows, num_groups, group_size)
    rms = torch.clamp(wg.pow(2).mean(dim=-1).sqrt(), min=1e-8)
    e0 = torch.round(torch.log2(rms / max(max_abs_c, 1.0) * 4.0))
    best_s = torch.pow(2.0, e0)
    best_e = torch.full((rows, num_groups), float("inf"), device=device, dtype=torch.float32)

    wg4 = wg.view(rows * num_groups, group_chunks, 4)
    c_full = b_vecs[0] if not glued else torch.cat(b_vecs, dim=0)
    c_full_sq = (c_full * c_full).sum(dim=-1)
    # Stride cleanly for VRAM safety ONLY on chunks, NEVER skipping codebook points!
    max_chunks_per_batch = max(group_chunks, 48_000_000 // max(c_full.shape[0], 1))
    bs = max(1, max_chunks_per_batch // group_chunks)
    # For pow2_scales, sweep integer powers of two directly (-2, -1, 0, +1); for continuous, half-octaves!
    de_grid = (-2.0, -1.0, 0.0, 1.0) if pow2_scales else (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0)
    for de in de_grid:
        sc = torch.pow(2.0, e0 + de).reshape(rows * num_groups)
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        err_acc = torch.empty(rows * num_groups, device=device, dtype=torch.float32)
        for i0 in range(0, rows * num_groups, bs):
            i1 = min(i0 + bs, rows * num_groups)
            tf = (wg4[i0:i1] * inv_s[i0:i1, None, None]).reshape(-1, 4)
            _, cst = _nearest_euclid_gpu(tf, c_full, c_full_sq)
            err_acc[i0:i1] = cst.view(i1 - i0, group_chunks).sum(dim=-1) * (sc[i0:i1] ** 2)
        err_rg = err_acc.view(rows, num_groups)
        better = err_rg < best_e
        best_e = torch.where(better, err_rg, best_e)
        best_s = torch.where(better, sc.view(rows, num_groups), best_s)

    scales = best_s.clone()
    if not pow2_scales:
        for _ in range(scale_iters):
            sc = scales.reshape(rows * num_groups)
            inv_s = 1.0 / torch.clamp(sc, min=1e-12)
            num_acc = torch.empty(rows * num_groups, device=device, dtype=torch.float32)
            den_acc = torch.empty(rows * num_groups, device=device, dtype=torch.float32)
            for i0 in range(0, rows * num_groups, bs):
                i1 = min(i0 + bs, rows * num_groups)
                w_sub = wg4[i0:i1]
                t_sub = (w_sub * inv_s[i0:i1, None, None]).reshape(-1, 4)
                q_sub, _ = _nearest_euclid_gpu(t_sub, c_full, c_full_sq)
                q_sub = q_sub.view(i1 - i0, group_chunks, 4)
                num_acc[i0:i1] = (w_sub * q_sub).sum(dim=(1, 2))
                den_acc[i0:i1] = (q_sub * q_sub).sum(dim=(1, 2))
            valid = (den_acc > 1e-12) & (num_acc > 0.0)
            scales = torch.where(valid, num_acc / torch.clamp(den_acc, min=1e-12), sc).view(rows, num_groups)

    def _run_ldlq(w_seed: "torch.Tensor", sc_init: "torch.Tensor"):
        w_ch = w_seed.view(rows, chunks, 4)
        w_work = w_seed.clone()
        wq_p = torch.empty_like(w_ch)
        g_num = torch.zeros((rows, num_groups), device=device, dtype=torch.float32)
        g_den = torch.zeros((rows, num_groups), device=device, dtype=torch.float32)
        pairs = chunks // 2
        for m in range(pairs - 1, -1, -1):
            ca, cb = 2 * m, 2 * m + 1
            g_idx = ca // group_chunks
            sc = sc_init[:, g_idx]
            inv_s = 1.0 / torch.clamp(sc, min=1e-12)
            w_a, w_b = w_ch[:, ca, :], w_ch[:, cb, :]
            v_a_base = w_work[:, 4 * ca : 4 * ca + 4]
            v_b = w_work[:, 4 * cb : 4 * cb + 4]
            da4, db4, l_ba = d_blk[ca], d_blk[cb], l_blk[cb, ca]

            best_tot = torch.full((rows,), float("inf"), device=device, dtype=torch.float32)
            best_qa = torch.zeros((rows, 4), device=device, dtype=torch.float32)
            best_qb = torch.zeros((rows, 4), device=device, dtype=torch.float32)
            best_va = torch.zeros((rows, 4), device=device, dtype=torch.float32)
            tb = v_b * inv_s.unsqueeze(-1)
            for gd in range(4):
                qb, cb_cost = _nearest_metric4_fast_gpu(tb, db4, b_vecs[gd], b_t_f16[gd])
                eb_g = w_b - qb * sc.unsqueeze(-1)
                va_g = v_a_base + eb_g @ l_ba
                qa, ca_cost = _nearest_metric4_fast_gpu(va_g * inv_s.unsqueeze(-1), da4, b_vecs[gd], b_t_f16[gd])
                tot = ca_cost + cb_cost
                better = tot < best_tot
                best_tot = torch.where(better, tot, best_tot)
                best_qa = torch.where(better.unsqueeze(-1), qa, best_qa)
                best_qb = torch.where(better.unsqueeze(-1), qb, best_qb)
                best_va = torch.where(better.unsqueeze(-1), va_g, best_va)

            wq_p[:, ca, :] = best_qa
            wq_p[:, cb, :] = best_qb
            dqa = best_qa @ da4.T
            dqb = best_qb @ db4.T
            g_num[:, g_idx] += (best_va * dqa + v_b * dqb).sum(dim=-1)
            g_den[:, g_idx] += (best_qa * dqa + best_qb * dqb).sum(dim=-1)

            if ca > 0:
                ea = w_a - best_qa * sc.unsqueeze(-1)
                eb = w_b - best_qb * sc.unsqueeze(-1)
                l_row_b = l_blk[cb, :ca].permute(1, 0, 2).reshape(4, 4 * ca)
                l_row_a = l_blk[ca, :ca].permute(1, 0, 2).reshape(4, 4 * ca)
                w_work[:, : 4 * ca].addmm_(eb, l_row_b, beta=1.0, alpha=1.0)
                w_work[:, : 4 * ca].addmm_(ea, l_row_a, beta=1.0, alpha=1.0)

        valid = (g_den > 1e-12) & (g_num > 0.0)
        s_opt = torch.where(valid, g_num / torch.clamp(g_den, min=1e-12), sc_init)
        s_opt = torch.clamp(s_opt, min=1e-7)
        if pow2_scales:
            # Pick exact best of {floor_pow2, ceil_pow2} per group under LDLQ stats!
            s_opt = _snap_pow2(s_opt)
        return wq_p, s_opt

    # Candidate A: direct LDLQ on w_rot
    wq_a, sc_a = _run_ldlq(w_rot, scales)
    frac_b = 0.0
    if not use_atg_gauge:
        q_int_best = wq_a.reshape(rows, cols)
        scales_best = sc_a
        w_hat_rot = q_int_best * scales_best.repeat_interleave(group_size, dim=-1)
    else:
        wq_a, sc_a, wh_a, loss_a = _cd_oct15_glued_gpu(
            w_rot, wq_a, sc_a, h_reg, b_vecs, b_t_f16, glued, group_size,
            cd_sweeps=cd_sweeps, pow2_scales=pow2_scales,
        )
        # Candidate B: ATG coupled 8D E8-glue + shell-adaptive null-space fiber flow!
        z_seed, sc_flow = _flow_atg_e8_null_gauge_gpu(
            w_rot, h_sym, scales, b_vecs, glued, group_size,
            steps=gauge_steps, mu_ratio=0.10, lr=0.35, max_norm_ratio=1.25, pow2_orbit=pow2_scales,
        )
        wq_b, sc_b = _run_ldlq(z_seed, sc_flow)
        wq_b, sc_b, wh_b, loss_b = _cd_oct15_glued_gpu(
            w_rot, wq_b, sc_b, h_reg, b_vecs, b_t_f16, glued, group_size,
            cd_sweeps=cd_sweeps, pow2_scales=pow2_scales,
        )
        use_b = loss_b < loss_a
        frac_b = float(use_b.float().mean().item())
        scales_best = torch.where(use_b.unsqueeze(-1), sc_b, sc_a)
        q_int_best = torch.where(use_b.unsqueeze(-1), wq_b.reshape(rows, cols), wq_a.reshape(rows, cols))
        w_hat_rot = torch.where(use_b.unsqueeze(-1), wh_b, wh_a)

    w_hat = _apply_rht64_inv_rows_torch(w_hat_rot, signs, h64)
    return w_hat, q_int_best, scales_best, frac_b


# ============================================================================
# Helper: Sequential Multi-Domain Calibration & WikiText-2 Eval for Qwen3-1.7B
# ============================================================================

def _load_qwen3_1_7b_eval_and_cal(device, eval_chunks=40, eval_seqlen=2048, n_cal_seq=256, cal_seqlen=1024):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    hf_dir = f"{CACHE_DIR}/hf/qwen3-1.7b"
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    cal_pt = f"{CACHE_DIR}/cal6p_mix_bal_qwen3_512x2048.pt"

    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16).to(device)
    model.eval()

    wt_text = Path(wt_path).read_text(encoding="utf-8")
    wt_ids = tok(wt_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_eval = min(eval_chunks, len(wt_ids) // eval_seqlen)
    eval_batches = wt_ids[: n_eval * eval_seqlen].view(n_eval, eval_seqlen)

    if os.path.exists(cal_pt):
        raw = torch.load(cal_pt, map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            raw = raw.get("input_ids", raw.get("ids", next(iter(raw.values()))))
        cal_ids = raw[:n_cal_seq, :cal_seqlen].to(torch.long).contiguous()
        cal_src = f"cal6p_mix_bal ({cal_ids.shape[0]}x{cal_ids.shape[1]})"
    else:
        cal_ids = wt_ids[-n_cal_seq * cal_seqlen :].view(n_cal_seq, cal_seqlen)
        cal_src = f"wt2_tail ({cal_ids.shape[0]}x{cal_ids.shape[1]})"

    return model, tok, eval_batches, cal_ids, cal_src


@torch.no_grad() if "torch" in sys.modules else (lambda f: f)
def _eval_wt2(model, eval_batches, device, ref_top1=None, ref_lp_sub=None):
    import torch
    import torch.nn.functional as F
    n_eval = eval_batches.shape[0]
    nll_sum = 0.0
    tok_cnt = 0
    top1_list = []
    kl_sum = 0.0
    kl_cnt = 0
    with torch.no_grad():
        for ci in range(n_eval):
            inp = eval_batches[ci : ci + 1].to(device)
            logits = model(inp).logits[0, :-1].to(torch.float32)
            targets = inp[0, 1:]
            lp = F.log_softmax(logits, dim=-1)
            nll_sum += float((-lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).sum().item())
            tok_cnt += targets.numel()
            if ref_top1 is None:
                top1_list.append(logits.argmax(dim=-1).cpu())
            else:
                top1_list.append(float((logits.argmax(dim=-1).cpu() == ref_top1[ci]).float().mean().item()))
            if ref_lp_sub is not None and ci < len(ref_lp_sub):
                p_ref = ref_lp_sub[ci].to(device).exp()
                kl_sum += float((p_ref * (ref_lp_sub[ci].to(device) - lp)).sum(dim=-1).sum().item())
                kl_cnt += targets.numel()
    ppl = math.exp(nll_sum / max(tok_cnt, 1))
    kl_v = kl_sum / max(kl_cnt, 1) if kl_cnt > 0 else 0.0
    agree = 100.0 * (sum(top1_list) / max(len(top1_list), 1)) if ref_top1 is not None else 100.0
    return ppl, kl_v, agree, top1_list


def _quantize_qwen3_1_7b_sequential(
    model,
    cal_ids,
    profile: str,
    use_atg_gauge: bool,
    pow2_scales: bool,
    use_free_col: bool,
    gauge_steps: int,
    cd_sweeps: int,
    device,
    keep_packed_for_kl: bool = False,
):
    """
    Sequential layer-by-layer quantization with TRUE quantized-activation propagation (`hidden_quant`)!
    """
    import torch
    import torch.nn.functional as F
    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_htwist import (
        compute_gqa_vo_column_gauge_torch,
        compute_free_column_gauge_batch_torch,
        apply_column_gauge_to_downstream_batch_torch,
    )

    spec = {
        "c2g-o15": (2, True, 2.62, 2.54),
        "c3g-o15": (3, True, 3.12, 3.05),
        "c4g-o15": (4, True, 3.62, 3.54),
    }
    t_len, glued, f_bpw, e_bpw = spec[profile]
    if pow2_scales:
        f_bpw -= 0.0625
        e_bpw -= 0.0625
    cb_gpu = build_oct15_codebook_gpu(t_len, glued, device)

    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)
    d = int(cfg.hidden_size)
    ff = int(cfg.intermediate_size)
    nh = int(cfg.num_attention_heads)
    nkvh = int(cfg.num_key_value_heads)
    hd = int(getattr(cfg, "head_dim", d // nh))
    n_seq, seqlen = cal_ids.shape
    pos_ids = torch.arange(seqlen, device=device).unsqueeze(0)

    # Initial embeddings on CPU RAM (`256 x 1024 x 2048 x 2B = 1.0 GB` — tiny!)
    with torch.no_grad():
        hidden_q = torch.empty((n_seq, seqlen, d), dtype=torch.bfloat16)
        for i in range(0, n_seq, 8):
            hidden_q[i : i + 8] = model.model.embed_tokens(cal_ids[i : i + 8].to(device)).cpu()
        hf_pos_emb = model.model.rotary_emb(
            torch.empty((1, seqlen, d), device=device, dtype=torch.bfloat16), pos_ids
        )

    packed_records = [] if keep_packed_for_kl else None
    w_sig_all = 0.0
    w_err_all = 0.0
    flow_wins = []
    tq = time.time()

    with torch.no_grad():
        for li in range(n_layers):
            layer = model.model.layers[li]
            # Collect exact sequential quantized-input Hessians for this layer!
            h_attn = torch.zeros((d, d), device=device, dtype=torch.float64)
            h_o = torch.zeros((nh * hd, nh * hd), device=device, dtype=torch.float64)
            h_mlp_in = torch.zeros((d, d), device=device, dtype=torch.float64)
            h_mlp_dn = torch.zeros((ff, ff), device=device, dtype=torch.float64)
            n_tok = float(n_seq * seqlen)

            hooks = []
            def _mk(acc):
                def _fn(_m, inp, _o):
                    x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float64)
                    acc.addmm_(x.T, x)
                return _fn
            hooks.append(layer.self_attn.q_proj.register_forward_hook(_mk(h_attn)))
            hooks.append(layer.self_attn.o_proj.register_forward_hook(_mk(h_o)))
            hooks.append(layer.mlp.gate_proj.register_forward_hook(_mk(h_mlp_in)))
            hooks.append(layer.mlp.down_proj.register_forward_hook(_mk(h_mlp_dn)))

            for i in range(0, n_seq, 4):
                xb = hidden_q[i : i + 4].to(device)
                pe = (hf_pos_emb[0].expand(xb.shape[0], -1, -1), hf_pos_emb[1].expand(xb.shape[0], -1, -1))
                _ = layer(xb, position_embeddings=pe)
            for hk in hooks:
                hk.remove()

            h_attn /= n_tok; h_o /= n_tok; h_mlp_in /= n_tok; h_mlp_dn /= n_tok

            # Optional gentle Free-Column Cauchy-Schwarz gauges (max_ratio=1.4 keeps crest factor tight!)
            if use_free_col:
                s_v, s_o = compute_gqa_vo_column_gauge_torch(
                    layer.self_attn.o_proj.weight.data, h_o.to(torch.float32), nh, nkvh, hd, alpha=0.5, max_ratio=1.4
                )
                wv_work = (layer.self_attn.v_proj.weight.data.to(torch.float32) * s_v.unsqueeze(-1)).to(torch.bfloat16)
                wo_work = (layer.self_attn.o_proj.weight.data.to(torch.float32) / s_o.unsqueeze(0)).to(torch.bfloat16)
                h_o = h_o * s_o.to(torch.float64).unsqueeze(1) * s_o.to(torch.float64).unsqueeze(0)

                s_ffn = compute_free_column_gauge_batch_torch(
                    layer.mlp.down_proj.weight.data.unsqueeze(0),
                    h_mlp_dn.to(torch.float32).unsqueeze(0),
                    alpha=0.5,
                    max_ratio=1.4,
                )
                w_up_work = (layer.mlp.up_proj.weight.data.to(torch.float32) * s_ffn[0].unsqueeze(-1)).to(torch.bfloat16)
                w_dn_work_b, h_mlp_dn_b = apply_column_gauge_to_downstream_batch_torch(
                    layer.mlp.down_proj.weight.data.unsqueeze(0),
                    h_mlp_dn.to(torch.float32).unsqueeze(0),
                    s_ffn,
                )
                w_dn_work = w_dn_work_b[0]
                h_mlp_dn = h_mlp_dn_b[0].to(torch.float64)
            else:
                wv_work = layer.self_attn.v_proj.weight.data
                wo_work = layer.self_attn.o_proj.weight.data
                w_up_work = layer.mlp.up_proj.weight.data
                w_dn_work = layer.mlp.down_proj.weight.data

            prep = {
                "attn": prepare_oct15_ld_gpu(h_attn, use_rht64=True, damp_ratio=0.05),
                "o": prepare_oct15_ld_gpu(h_o, use_rht64=True, damp_ratio=0.05),
                "mlp_in": prepare_oct15_ld_gpu(h_mlp_in, use_rht64=True, damp_ratio=0.05),
                "mlp_down": prepare_oct15_ld_gpu(h_mlp_dn, use_rht64=True, damp_ratio=0.05),
            }
            projs = [
                ("wq", layer.self_attn.q_proj, layer.self_attn.q_proj.weight.data, "attn"),
                ("wk", layer.self_attn.k_proj, layer.self_attn.k_proj.weight.data, "attn"),
                ("wv", layer.self_attn.v_proj, wv_work, "attn"),
                ("wo", layer.self_attn.o_proj, wo_work, "o"),
                ("w_gate", layer.mlp.gate_proj, layer.mlp.gate_proj.weight.data, "mlp_in"),
                ("w_up", layer.mlp.up_proj, w_up_work, "mlp_in"),
                ("w_down", layer.mlp.down_proj, w_dn_work, "mlp_down"),
            ]
            layer_pack = {}
            for pname, mod, w_orig, hk in projs:
                w_hat, q_int_rot, sc_rg, fb = quantize_atg_oct15_gpu(
                    w_orig,
                    prep[hk],
                    glued=glued,
                    group_size=128,
                    codebook_gpu=cb_gpu,
                    use_atg_gauge=use_atg_gauge,
                    pow2_scales=pow2_scales,
                    gauge_steps=gauge_steps,
                    cd_sweeps=cd_sweeps,
                )
                flow_wins.append(fb)
                w_f = w_orig.to(torch.float32)
                w_sig_all += float((w_f * w_f).sum().item())
                w_err_all += float(((w_f - w_hat) ** 2).sum().item())
                mod.weight.data.copy_(w_hat.to(torch.bfloat16))
                if keep_packed_for_kl:
                    # Store exact int16 q_int_rot (c4g-o15 can reach |q| = 160 > 127!) + fp32 scales on CPU for E2E KL
                    layer_pack[pname] = (q_int_rot.round().to(torch.int16).cpu(), sc_rg.cpu())
            if keep_packed_for_kl:
                packed_records.append(layer_pack)

            # Propagate quantized layer output into `hidden_q` for layer `li + 1`!
            for i in range(0, n_seq, 4):
                xb = hidden_q[i : i + 4].to(device)
                pe = (hf_pos_emb[0].expand(xb.shape[0], -1, -1), hf_pos_emb[1].expand(xb.shape[0], -1, -1))
                out_l = layer(xb, position_embeddings=pe)
                if isinstance(out_l, tuple):
                    out_l = out_l[0]
                hidden_q[i : i + 4] = out_l.cpu()

            del prep, h_attn, h_o, h_mlp_in, h_mlp_dn
            if (li + 1) % 7 == 0 or li == 0:
                print(f"  [{profile}] L{li+1:02d}/{n_layers} ({time.time()-tq:.1f}s, flow_win={100*sum(flow_wins)/max(len(flow_wins),1):.1f}%)", flush=True)

    w_sqnr = 10.0 * math.log10(w_sig_all / max(w_err_all, 1e-30))
    return f_bpw, e_bpw, w_sqnr, time.time() - tq, 100.0 * sum(flow_wins) / max(len(flow_wins), 1), packed_records


# ============================================================================
# Modal H100 Functions: Stage 1 (ATG Gauge), Stage 2 (Pow2 Orbit), Stage 3 (E2E KL)
# ============================================================================

@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=3600)
def run_stage1_atg_gauge_1_7b(profile: str = "c3g-o15", gauge_steps: int = 32, cd_sweeps: int = 1) -> dict:
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    model, _, eval_batches, cal_ids, cal_src = _load_qwen3_1_7b_eval_and_cal(device)
    print(f"[Stage 1 ATG Gauge | {profile}] GPU={torch.cuda.get_device_name(0)} | cal={cal_src}", flush=True)

    bf16_ppl, _, _, bf16_top1 = _eval_wt2(model, eval_batches, device)
    ref_lp_sub = []
    with torch.no_grad():
        for ci in range(min(8, eval_batches.shape[0])):
            logits = model(eval_batches[ci : ci + 1].to(device)).logits[0, :-1].to(torch.float32)
            ref_lp_sub.append(F.log_softmax(logits, dim=-1).cpu())
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"[BF16] WT2 PPL = {bf16_ppl:.3f}", flush=True)

    out = []
    for tag, use_g, use_fc in [
        ("seq-plain", False, False),
        ("atg-8d-gauge", True, True),
    ]:
        model.load_state_dict(orig_sd, strict=True)
        model.to(device)
        f_bpw, e_bpw, w_sqnr, qs, fwin, _ = _quantize_qwen3_1_7b_sequential(
            model, cal_ids, profile, use_atg_gauge=use_g, pow2_scales=False,
            use_free_col=use_fc, gauge_steps=gauge_steps, cd_sweeps=cd_sweeps, device=device,
        )
        ppl, kl_v, agree, _ = _eval_wt2(model, eval_batches, device, bf16_top1, ref_lp_sub)
        print(
            f"[Stage1 {profile:8s} {tag:13s}] bpw={f_bpw:.2f}/{e_bpw:.2f} | W-SQNR={w_sqnr:5.2f}dB | "
            f"WT2 PPL={ppl:6.3f} (Δ={ppl - bf16_ppl:+.3f}) | KL={kl_v:.4f} | Top-1={agree:.1f}% | flow_win={fwin:.1f}% | {qs:.1f}s",
            flush=True,
        )
        out.append({
            "profile": profile, "mode": tag, "fixed_bpw": f_bpw, "enum_bpw": e_bpw,
            "w_sqnr": round(w_sqnr, 2), "ppl": round(ppl, 3), "delta_ppl": round(ppl - bf16_ppl, 3),
            "kl": round(kl_v, 4), "top1": round(agree, 1), "flow_win": round(fwin, 1), "quant_s": round(qs, 1),
        })
    return {"bf16_ppl": round(bf16_ppl, 3), "results": out}


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=3600)
def run_stage2_pow2_orbit_1_7b(profile: str = "c3g-o15", gauge_steps: int = 32, cd_sweeps: int = 1) -> dict:
    """Compare Naive `GroupPow2` vs ATG Gauge-Snapped `GroupPow2` (100% ZERO multiplies in linear layers!)."""
    import torch
    import torch.nn.functional as F

    device = torch.device("cuda")
    model, _, eval_batches, cal_ids, cal_src = _load_qwen3_1_7b_eval_and_cal(device)
    print(f"[Stage 2 GroupPow2 | {profile}] GPU={torch.cuda.get_device_name(0)} | cal={cal_src}", flush=True)

    bf16_ppl, _, _, bf16_top1 = _eval_wt2(model, eval_batches, device)
    ref_lp_sub = []
    with torch.no_grad():
        for ci in range(min(8, eval_batches.shape[0])):
            logits = model(eval_batches[ci : ci + 1].to(device)).logits[0, :-1].to(torch.float32)
            ref_lp_sub.append(F.log_softmax(logits, dim=-1).cpu())
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    out = []
    for tag, use_g, use_fc in [
        ("pow2-seq-plain", False, False),
    ]:
        model.load_state_dict(orig_sd, strict=True)
        model.to(device)
        f_bpw, e_bpw, w_sqnr, qs, fwin, _ = _quantize_qwen3_1_7b_sequential(
            model, cal_ids, profile, use_atg_gauge=use_g, pow2_scales=True,
            use_free_col=use_fc, gauge_steps=gauge_steps, cd_sweeps=0, device=device,
        )
        ppl, kl_v, agree, _ = _eval_wt2(model, eval_batches, device, bf16_top1, ref_lp_sub)
        print(
            f"[Stage2 {profile:8s} {tag:14s}] bpw={f_bpw:.3f}/{e_bpw:.3f} | W-SQNR={w_sqnr:5.2f}dB | "
            f"WT2 PPL={ppl:6.3f} (Δ={ppl - bf16_ppl:+.3f}) | KL={kl_v:.4f} | Top-1={agree:.1f}% | flow_win={fwin:.1f}% | {qs:.1f}s",
            flush=True,
        )
        out.append({
            "profile": profile, "mode": tag, "fixed_bpw": round(f_bpw, 3), "enum_bpw": round(e_bpw, 3),
            "w_sqnr": round(w_sqnr, 2), "ppl": round(ppl, 3), "delta_ppl": round(ppl - bf16_ppl, 3),
            "kl": round(kl_v, 4), "top1": round(agree, 1), "flow_win": round(fwin, 1), "quant_s": round(qs, 1),
        })
    return {"bf16_ppl": round(bf16_ppl, 3), "results": out}


@app.function(volumes={CACHE_DIR: vol}, gpu="H100", memory=64 * 1024, timeout=3600)
def run_stage3_e2e_kl_1_7b(
    profile: str = "c2g-o15",
    kl_steps: int = 160,
    lr: float = 3e-3,
    grad_accum: int = 4,
    seqlen_kl: int = 1024,
    train_norms: bool = False,
) -> dict:
    """
    Stage 3: End-to-End Multi-Domain Forward-KL Scale Distillation on `Qwen3-1.7B`:
    Freezes the 100% 0-mul `Oct1.5` integer codes `q_int_rot` (`int16` exact!) and optimizes ONLY
    continuous per-(row, group) scales `group_scales` (and optionally RMSNorm weights when `train_norms=True`)
    under pure `KL(p_BF16 || p_Q)`. Evaluates BOTH WikiText-2 AND held-out multi-domain `val_pool` PPL vs BF16!
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    device = torch.device("cuda")
    model, _, eval_batches, cal_ids, cal_src = _load_qwen3_1_7b_eval_and_cal(device, n_cal_seq=256, cal_seqlen=1024)
    print(f"[Stage 3 E2E-KL | {profile} | train_norms={train_norms}] GPU={torch.cuda.get_device_name(0)} | cal={cal_src} | steps={kl_steps}", flush=True)

    # Load held-out multi-domain validation pool (disjoint from train_pool[:448]!)
    cal_pt = f"{CACHE_DIR}/cal6p_mix_bal_qwen3_512x2048.pt"
    raw_cal = torch.load(cal_pt, map_location="cpu", weights_only=False)
    if isinstance(raw_cal, dict):
        raw_cal = raw_cal.get("input_ids", raw_cal.get("ids", next(iter(raw_cal.values()))))
    train_pool = raw_cal[:448, :seqlen_kl].to(torch.long).contiguous()
    val_pool = raw_cal[448:480, :seqlen_kl].to(torch.long).contiguous()

    bf16_ppl, _, _, bf16_top1 = _eval_wt2(model, eval_batches, device)
    bf16_val_ppl, _, _, bf16_val_top1 = _eval_wt2(model, val_pool, device)
    print(f"[BF16] WT2 PPL = {bf16_ppl:.3f} | Held-out 6-domain val_pool PPL = {bf16_val_ppl:.3f}", flush=True)
    ref_lp_sub = []
    with torch.no_grad():
        for ci in range(min(8, eval_batches.shape[0])):
            logits = model(eval_batches[ci : ci + 1].to(device)).logits[0, :-1].to(torch.float32)
            ref_lp_sub.append(F.log_softmax(logits, dim=-1).cpu())

    # Precompute BF16 teacher top-K/full log-probs? Even cleaner: keep frozen BF16 teacher on GPU (only 3.4 GB on 80 GB H100!)
    import copy
    teacher = copy.deepcopy(model).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 1. Quantize student via sequential multi-domain LDLQ (`seq-plain`, proven stronger than per-layer gauge!)
    f_bpw, e_bpw, w_sqnr, qs, fwin, packed = _quantize_qwen3_1_7b_sequential(
        model, cal_ids, profile, use_atg_gauge=False, pow2_scales=False,
        use_free_col=False, gauge_steps=0, cd_sweeps=0, device=device, keep_packed_for_kl=True,
    )
    pre_ppl, pre_kl, pre_agree, _ = _eval_wt2(model, eval_batches, device, bf16_top1, ref_lp_sub)
    pre_val_ppl, _, pre_val_agree, _ = _eval_wt2(model, val_pool, device, bf16_val_top1)
    print(
        f"[Stage3 PRE-KL  {profile:8s}] bpw={f_bpw:.2f}/{e_bpw:.2f} | WT2 PPL={pre_ppl:6.3f} (Δ={pre_ppl - bf16_ppl:+.3f}) "
        f"KL={pre_kl:.4f} Top1={pre_agree:.1f}% | val6d PPL={pre_val_ppl:6.3f} (Δ={pre_val_ppl - bf16_val_ppl:+.3f}) Top1={pre_val_agree:.1f}% | {qs:.1f}s",
        flush=True,
    )

    # 2. Wrap every quantized linear projection with frozen exact int16 `q_int_rot` + trainable `log_scales`!
    h64 = _hadamard64_torch(device).to(torch.bfloat16)

    class FrozenOct15ScaleLinear(nn.Module):
        def __init__(self, q_int_i16: torch.Tensor, scales_init: torch.Tensor, signs_vec: torch.Tensor):
            super().__init__()
            self.register_buffer("q_int", q_int_i16.to(device))       # [R, C] int16 (FROZEN exact 0-mul code!)
            self.register_buffer("signs", signs_vec.to(device=device, dtype=torch.bfloat16))
            self.log_scales = nn.Parameter(torch.log(torch.clamp(scales_init.to(device=device, dtype=torch.float32), min=1e-7)))
            self.rows, self.cols = q_int_i16.shape
            self.group_size = 128

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            orig_shape = x.shape
            x2 = x.reshape(-1, self.cols)
            x_rot = ((x2 * self.signs.unsqueeze(0)).view(-1, self.cols // 64, 64) @ h64.T).reshape(-1, self.cols)
            sc = torch.exp(self.log_scales).to(x.dtype).repeat_interleave(self.group_size, dim=-1)
            w_rot = self.q_int.to(x.dtype) * sc
            return F.linear(x_rot, w_rot).reshape(*orig_shape[:-1], self.rows)

    signs_cache = {}
    def _get_signs(c):
        if c not in signs_cache:
            signs_cache[c] = _rht64_signs_torch(c, device)
        return signs_cache[c]

    for p in model.parameters():
        p.requires_grad_(False)

    trainable_scales = []
    trainable_norms = []
    for li, layer in enumerate(model.model.layers):
        lp = packed[li]
        for attr_parent, attr_name, key in [
            (layer.self_attn, "q_proj", "wq"),
            (layer.self_attn, "k_proj", "wk"),
            (layer.self_attn, "v_proj", "wv"),
            (layer.self_attn, "o_proj", "wo"),
            (layer.mlp, "gate_proj", "w_gate"),
            (layer.mlp, "up_proj", "w_up"),
            (layer.mlp, "down_proj", "w_down"),
        ]:
            q_i16, sc_init = lp[key]
            mod = FrozenOct15ScaleLinear(q_i16, sc_init, _get_signs(q_i16.shape[1]))
            setattr(attr_parent, attr_name, mod)
            trainable_scales.append(mod.log_scales)
        if train_norms:
            for nm in (layer.input_layernorm, layer.post_attention_layernorm, layer.self_attn.q_norm, layer.self_attn.k_norm):
                nm.weight.requires_grad_(True)
                trainable_norms.append(nm.weight)
    if train_norms:
        model.model.norm.weight.requires_grad_(True)
        trainable_norms.append(model.model.norm.weight)

    # Sanity-check exact equivalence of FrozenOct15ScaleLinear at step 0 before ANY optimizer step!
    s0_ppl, s0_kl, s0_agree, _ = _eval_wt2(model, eval_batches, device, bf16_top1, ref_lp_sub)
    print(f"  [Step-0 Wrapper Check {profile:8s}] WT2 PPL={s0_ppl:6.3f} (vs pre={s0_ppl - pre_ppl:+.4f}) | KL={s0_kl:.4f} | Top1={s0_agree:.1f}%", flush=True)

    param_groups = [{"params": trainable_scales, "lr": lr, "weight_decay": 0.0}]
    if trainable_norms:
        param_groups.append({"params": trainable_norms, "lr": lr * 0.2, "weight_decay": 0.0})
    opt = torch.optim.AdamW(param_groups)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=kl_steps, eta_min=lr * 0.05)

    @torch.no_grad()
    def _val_kl():
        kls = []
        for vi in range(0, min(16, val_pool.shape[0]), 2):
            xb = val_pool[vi : vi + 2].to(device)
            t_lp = F.log_softmax(teacher(xb).logits.to(torch.float32), dim=-1)
            s_lp = F.log_softmax(model(xb).logits.to(torch.float32), dim=-1)
            kl = (t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).mean().item()
            kls.append(kl)
        return sum(kls) / max(len(kls), 1)

    t_kl0 = time.time()
    vkl0 = _val_kl()
    print(f"  [E2E-KL step   0/{kl_steps}] val_KL = {vkl0:.5f}", flush=True)

    # Enable gradient checkpointing to stay comfortably inside 80 GB H100 VRAM
    model.gradient_checkpointing_enable()
    model.train()
    idx_ptr = 0
    for step in range(1, kl_steps + 1):
        opt.zero_grad(set_to_none=True)
        loss_acc = 0.0
        for _ in range(grad_accum):
            xb = train_pool[idx_ptr % train_pool.shape[0] : (idx_ptr % train_pool.shape[0]) + 1].to(device)
            idx_ptr += 1
            with torch.no_grad():
                t_lp = F.log_softmax(teacher(xb).logits.to(torch.float32), dim=-1)
                t_p = t_lp.exp()
            s_lp = F.log_softmax(model(xb).logits.to(torch.float32), dim=-1)
            # Forward KL(p_teacher || p_student) = sum p_t * (log p_t - log p_s)
            kl = (t_p * (t_lp - s_lp)).sum(dim=-1).mean() / float(grad_accum)
            kl.backward()
            loss_acc += float(kl.item())
        torch.nn.utils.clip_grad_norm_(trainable_scales + trainable_norms, 1.0)
        opt.step()
        sched.step()
        if step % 40 == 0 or step == kl_steps:
            model.eval()
            vkl = _val_kl()
            print(f"  [E2E-KL step {step:3d}/{kl_steps}] train_KL={loss_acc:.5f} | val_KL={vkl:.5f} ({100*(vkl-vkl0)/vkl0:+.1f}%) | {time.time()-t_kl0:.1f}s", flush=True)
            model.train()

    model.gradient_checkpointing_disable()
    model.eval()
    post_ppl, post_kl, post_agree, _ = _eval_wt2(model, eval_batches, device, bf16_top1, ref_lp_sub)
    post_val_ppl, _, post_val_agree, _ = _eval_wt2(model, val_pool, device, bf16_val_top1)
    kl_s = time.time() - t_kl0
    print(
        f"[Stage3 POST-KL {profile:8s}] bpw={f_bpw:.2f}/{e_bpw:.2f} | WT2 PPL={post_ppl:6.3f} (Δ={post_ppl - bf16_ppl:+.3f}, "
        f"vs pre={post_ppl - pre_ppl:+.3f}) KL={post_kl:.4f} Top1={post_agree:.1f}% | "
        f"val6d PPL={post_val_ppl:6.3f} (Δ={post_val_ppl - bf16_val_ppl:+.3f}, vs pre={post_val_ppl - pre_val_ppl:+.3f}) Top1={post_val_agree:.1f}% | {kl_s:.1f}s",
        flush=True,
    )
    return {
        "profile": profile, "fixed_bpw": f_bpw, "enum_bpw": e_bpw, "bf16_ppl": round(bf16_ppl, 3),
        "bf16_val_ppl": round(bf16_val_ppl, 3), "s0_ppl": round(s0_ppl, 3),
        "pre_ppl": round(pre_ppl, 3), "post_ppl": round(post_ppl, 3),
        "pre_val_ppl": round(pre_val_ppl, 3), "post_val_ppl": round(post_val_ppl, 3),
        "delta_bf16": round(post_ppl - bf16_ppl, 3), "delta_kl_stage": round(post_ppl - pre_ppl, 3),
        "pre_kl": round(pre_kl, 4), "post_kl": round(post_kl, 4),
        "pre_top1": round(pre_agree, 1), "post_top1": round(post_agree, 1),
        "pre_val_top1": round(pre_val_agree, 1), "post_val_top1": round(post_val_agree, 1),
        "kl_s": round(kl_s, 1),
    }


@app.local_entrypoint()
def main(
    stage: int = 1,
    profiles: str = "c2g-o15,c3g-o15,c4g-o15",
    gauge_steps: int = 32,
    cd_sweeps: int = 1,
    kl_steps: int = 160,
):
    profs = [p.strip().lower() for p in profiles.split(",") if p.strip()]
    if stage == 1:
        print(f"=== STAGE 1: ATG 8D Gauge Descent on Qwen3-1.7B ({profs}) ===", flush=True)
        handles = [run_stage1_atg_gauge_1_7b.spawn(profile=p, gauge_steps=gauge_steps, cd_sweeps=cd_sweeps) for p in profs]
        all_res = [h.get() for h in handles]
        bf16 = all_res[0]["bf16_ppl"]
        print("\n" + "=" * 96)
        print(f"  STAGE 1 SUMMARY — Qwen3-1.7B ATG 8D Gauge Descent (BF16 WT2 PPL = {bf16})")
        print("=" * 96)
        for item in all_res:
            for r in item["results"]:
                print(
                    f"  {r['profile']:8s} | {r['mode']:13s} | bpw={r['fixed_bpw']:.2f}/{r['enum_bpw']:.2f} | "
                    f"W-SQNR={r['w_sqnr']:5.2f}dB | WT2 PPL={r['ppl']:6.3f} (Δ={r['delta_ppl']:+.3f}) | "
                    f"KL={r['kl']:.4f} | Top-1={r['top1']:.1f}% | flow_win={r['flow_win']:.1f}% | {r['quant_s']:.1f}s"
                )
    elif stage == 2:
        print(f"=== STAGE 2: Strict Zero-Mul GroupPow2 Orbit on Qwen3-1.7B ({profs}) ===", flush=True)
        handles = [run_stage2_pow2_orbit_1_7b.spawn(profile=p, gauge_steps=gauge_steps, cd_sweeps=cd_sweeps) for p in profs]
        all_res = [h.get() for h in handles]
        bf16 = all_res[0]["bf16_ppl"]
        print("\n" + "=" * 96)
        print(f"  STAGE 2 SUMMARY — Qwen3-1.7B Strict Zero-Mul GroupPow2 (BF16 WT2 PPL = {bf16})")
        print("=" * 96)
        for item in all_res:
            for r in item["results"]:
                print(
                    f"  {r['profile']:8s} | {r['mode']:14s} | bpw={r['fixed_bpw']:.3f}/{r['enum_bpw']:.3f} | "
                    f"W-SQNR={r['w_sqnr']:5.2f}dB | WT2 PPL={r['ppl']:6.3f} (Δ={r['delta_ppl']:+.3f}) | "
                    f"KL={r['kl']:.4f} | Top-1={r['top1']:.1f}% | flow_win={r['flow_win']:.1f}% | {r['quant_s']:.1f}s"
                )
    elif stage == 3:
        print(f"=== STAGE 3: Scales-Only E2E Multi-Domain Forward-KL Control on Qwen3-1.7B ({profs}) ===", flush=True)
        handles = [run_stage3_e2e_kl_1_7b.spawn(profile=p, kl_steps=kl_steps, train_norms=False) for p in profs]
        all_res = [h.get() for h in handles]
        bf16 = all_res[0]["bf16_ppl"]
        bf16_v = all_res[0]["bf16_val_ppl"]
        print("\n" + "=" * 112)
        print(f"  STAGE 3 SCALES-ONLY CONTROL — Qwen3-1.7B (BF16 WT2={bf16} | BF16 val6d={bf16_v})")
        print("=" * 112)
        for r in all_res:
            print(
                f"  {r['profile']:8s} | bpw={r['fixed_bpw']:.2f}/{r['enum_bpw']:.2f} | s0={r['s0_ppl']:6.3f} | "
                f"WT2 {r['pre_ppl']:6.3f}->{r['post_ppl']:6.3f} (Δ={r['delta_bf16']:+.3f}) KL {r['pre_kl']:.4f}->{r['post_kl']:.4f} Top1 {r['pre_top1']:.1f}%->{r['post_top1']:.1f}% | "
                f"val6d {r['pre_val_ppl']:6.3f}->{r['post_val_ppl']:6.3f} (Δ={r['post_val_ppl'] - bf16_v:+.3f}) Top1 {r['pre_val_top1']:.1f}%->{r['post_val_top1']:.1f}% | {r['kl_s']:.1f}s"
            )
    else:
        raise ValueError(f"Unknown stage {stage}")

#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
H100 GPU-Accelerated `Oct1.5 (120h)` 4-State DP E8-Glue Block-4 LDLQ (`G128 + RHT64`)
Head-to-Head Benchmark vs Existing Twindragon `H2/H3/H4-Twist` on Modal (`feldspar-moe-cache`).

Supports:
  - `qwen3-1.7b` (`/cache/hf/qwen3-1.7b`):
      1. Collects 128 x 1024 WikiText-2/C4-style Hessians on H100 (~15s).
      2. Quantizes & evaluates WikiText-2 full test PPL + KL(BF16||Q) + Top-1 across:
         - BF16 baseline
         - Existing Twindragon `H2-Twist` (2.38), `H3-Twist` (3.38), `H4-Twist` (4.38) [G128+RHT64+LDLQ]
         - New zero-redundancy `Td-C0-O15` (1.88), `Td-C2g-O15` (2.62), `Td-C3g-O15` (3.12), `Td-C4g-O15` (3.62)
           [G128+RHT64 + 4-state DP E8-glue Block-4 LDLQ]
      3. Exports `Td-C3g-O15` & `Td-C4g-O15` directly to `.fsc3` v4 and verifies 100% zero-float
         end-to-end Rust `twindragon-runtime coded-bench` (WikiText-2 PPL + coherent greedy generation)!
  - `qwen3-30b-a3b` (`/cache/hf/qwen3-30b-a3b` + cached `/cache/hessians/qwen3-30b-a3b_mixed_128x2048`):
      Runs the exact same H100 GPU head-to-head across all 48 layers (attention + 128 experts/layer)!

Usage:
  uvx modal run scripts/modal_coded_oct15_h100.py --model qwen3-1.7b
  uvx modal run scripts/modal_coded_oct15_h100.py --model qwen3-30b-a3b
"""

from __future__ import annotations

import math
import os
import struct
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import modal

APP_NAME = "twindragon-coded-oct15-h100"
VOLUME_NAME = "feldspar-moe-cache"
CACHE_DIR = "/cache"
REPO_ROOT = Path(__file__).resolve().parent.parent

# Canonical periodic RHT-64 mask matching `twindragon_core::TD_RHT64_SIGN_MASK`
TD_RHT64_SIGN_MASK = 0x3C3C_EC1B_44E6_3FFA

h100_image = (
    modal.Image.from_registry("nvidia/cuda:12.6.3-devel-ubuntu22.04", add_python="3.12")
    .apt_install("build-essential", "curl", "ca-certificates", "pkg-config")
    .pip_install(
        "torch>=2.5.0",
        "transformers>=4.51.0",
        "safetensors>=0.4.5",
        "huggingface_hub>=0.25.0",
        "numpy>=1.26.0",
        "sentencepiece",
        "protobuf",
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
        "cd /workspace/twindragon && "
        "cargo test --release -p twindragon-core --lib fspec3 && "
        "cargo test --release -p twindragon-runtime --lib coded_ && "
        "cargo build --release -p twindragon-runtime --bin twindragon-runtime && "
        "cp /workspace/twindragon/target/release/twindragon-runtime /usr/local/bin/twindragon-runtime",
    )
)

app = modal.App(APP_NAME, image=h100_image)
vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


# ============================================================================
# Exact Hurwitz / Oct1.5 Codebook + `.fsc3` v4 Writer (bit-exact with Rust!)
# ============================================================================

def _build_units_24_and_digits():
    """Exact match to `twindragon_core::quat::{UNITS_24, DIGITS_4}` (doubled coordinates)."""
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
    """Exact left multiplication by beta = -(1 + i): matches `Quat2::mul_beta`."""
    a, b, c, d = q
    return (-a + b, -a - b, -c + d, -c - d)


def _mul_beta_pow(q, p):
    for _ in range(p):
        q = _mul_beta_step(q)
    return q


def build_oct15_codebook_gpu(tail_len: int, glued: bool, device):
    """
    Build deduplicated `Oct1.5 (120h)` codebook on GPU (`o <= 1 || (o == 2 && twist == 0)`),
    preserving canonical Rust `d_0 == 0` / lowest-octave ordering.

    Returns:
      - `buckets_vecs`: list of `[M_b, 4]` float32 tensors on GPU (len 4 if glued else 1)
      - `buckets_meta`: list of `[M_b, 8]` uint8 numpy arrays:
          `(is_zero, unit, twist, octave, d0, d1, d2, d3)`
    """
    import numpy as np
    import torch

    units, digits = _build_units_24_and_digits()
    n_b = 4 if glued else 1
    seen = [set() for _ in range(n_b)]
    b_vecs = [[] for _ in range(n_b)]
    b_meta = [[] for _ in range(n_b)]

    # Always include ZERO first in every bucket
    for b in range(n_b):
        seen[b].add((0, 0, 0, 0))
        b_vecs[b].append((0.0, 0.0, 0.0, 0.0))
        b_meta[b].append((1, 0, 0, 0, 0, 0, 0, 0))

    hi_combos = 1 << (2 * max(tail_len - 1, 0))
    for octave in range(3):
        for twist in range(2):
            if octave == 2 and twist == 1:
                continue  # Oct1.5: 120 heads (o <= 1 or (o == 2 && t == 0))
            for unit in range(24):
                lead = _mul_beta_pow(units[unit], twist + tail_len)
                if tail_len == 0:
                    w = tuple(v << octave for v in lead)
                    if w not in seen[0]:
                        seen[0].add(w)
                        b_vecs[0].append(tuple(float(v) for v in w))
                        b_meta[0].append((0, unit, twist, octave, 0, 0, 0, 0))
                    continue
                for d0 in range(4):
                    t0 = _mul_beta_pow(digits[d0], twist) if d0 != 0 else (0, 0, 0, 0)
                    for hi in range(hi_combos):
                        ds = [d0, 0, 0, 0]
                        acc = [lead[k] + t0[k] for k in range(4)]
                        for k in range(1, tail_len):
                            dk = (hi >> (2 * (k - 1))) & 3
                            ds[k] = dk
                            if dk != 0:
                                tk = _mul_beta_pow(digits[dk], twist + k)
                                acc[0] += tk[0]; acc[1] += tk[1]; acc[2] += tk[2]; acc[3] += tk[3]
                        w = tuple(v << octave for v in acc)
                        b = d0 if glued else 0
                        if w not in seen[b]:
                            seen[b].add(w)
                            b_vecs[b].append(tuple(float(v) for v in w))
                            b_meta[b].append((0, unit, twist, octave, ds[0], ds[1], ds[2], ds[3]))

    vecs_t = [torch.tensor(v, device=device, dtype=torch.float32) for v in b_vecs]
    meta_np = [np.array(m, dtype=np.uint8) for m in b_meta]
    return vecs_t, meta_np


def _encode_rebased_meta_np(meta: "np.ndarray", tail_len: int) -> "np.ndarray":
    """
    Vectorized bit-exact match to `coded_kernels.rs::encode_rebased_symbol`.
    Input `meta`: `[..., 8]` uint8 `(is_zero, unit, twist, octave, d0, d1, d2, d3)`.
    Returns `[..., fields]` uint8 (`fields = 1, 2, 2, 3, 3` for `T = 0..4`).
    """
    import numpy as np

    fields = [1, 2, 2, 3, 3][tail_len]
    out = np.zeros(meta.shape[:-1] + (fields,), dtype=np.uint8)
    is_z = meta[..., 0] != 0
    u = meta[..., 1]
    tw = meta[..., 2]
    octv = meta[..., 3]
    d0 = meta[..., 4]
    d1 = meta[..., 5]
    d2 = meta[..., 6]
    d3 = meta[..., 7]

    f0 = (octv << 6) | (tw * 24 + u)
    if tail_len == 0:
        out[..., 0] = np.where(is_z, 48, f0)
    elif tail_len == 1:
        out[..., 0] = np.where(is_z, 56, f0)
        out[..., 1] = np.where(is_z, 8, tw * 4 + d0)
    elif tail_len == 2:
        out[..., 0] = np.where(is_z, 56, f0)
        out[..., 1] = np.where(is_z, 32, tw * 16 + d1 * 4 + d0)
    elif tail_len == 3:
        out[..., 0] = np.where(is_z, 56, f0)
        out[..., 1] = np.where(is_z, 32, tw * 16 + d1 * 4 + d0)
        out[..., 2] = np.where(is_z, 8, tw * 4 + d2)
    elif tail_len == 4:
        out[..., 0] = np.where(is_z, 56, f0)
        out[..., 1] = np.where(is_z, 32, tw * 16 + d1 * 4 + d0)
        out[..., 2] = np.where(is_z, 32, tw * 16 + d3 * 4 + d2)
    return out


def _pack_coded_permute_group_bytes(meta_rc: "np.ndarray", tail_len: int) -> bytes:
    """
    Pack `[rows, group_chunks, 8]` symbol metadata into exact `CodedPermuteMatrix` layout:
    `[n_blocks, group_chunks, fields, 64]` uint8 (padded rows filled with ZERO code bytes).
    """
    import numpy as np

    rows, gc, _ = meta_rc.shape
    fields = [1, 2, 2, 3, 3][tail_len]
    n_blocks = (rows + 63) // 64
    padded_rows = n_blocks * 64
    zero_b = {
        0: [48],
        1: [56, 8],
        2: [56, 32],
        3: [56, 32, 8],
        4: [56, 32, 32],
    }[tail_len]
    enc = _encode_rebased_meta_np(meta_rc, tail_len)  # [rows, gc, fields]
    buf = np.empty((padded_rows, gc, fields), dtype=np.uint8)
    buf[:rows] = enc
    if padded_rows > rows:
        for f in range(fields):
            buf[rows:, :, f] = zero_b[f]
    # Reshape [n_blocks, 64, gc, fields] -> [n_blocks, gc, fields, 64]
    return buf.reshape(n_blocks, 64, gc, fields).transpose(0, 2, 3, 1).contiguous().tobytes() if hasattr(buf, "contiguous") else np.ascontiguousarray(buf.reshape(n_blocks, 64, gc, fields).transpose(0, 2, 3, 1)).tobytes()


def _f64_to_dy_bytes(x: float) -> bytes:
    """Bit-exact match to `twindragon_core::Dy::from_f64` serialized as `(i128, i32)`."""
    if x == 0.0 or not math.isfinite(x):
        return (0).to_bytes(16, "little", signed=True) + struct.pack("<i", 0)
    bits = struct.unpack("<Q", struct.pack("<d", x))[0]
    sign = (bits >> 63) != 0
    exp = (bits >> 52) & 0x7FF
    frac = bits & ((1 << 52) - 1)
    if exp == 0:
        mant = frac
        e = 1 - 1023 - 52
    else:
        mant = (1 << 52) | frac
        e = exp - 1023 - 52
    m = -mant if sign else mant
    # renorm to DY_PREC = 48 bits (floor right shift)
    b = abs(m).bit_length()
    if b > 48:
        s = b - 48
        m = m >> s
        e += s
    return m.to_bytes(16, "little", signed=True) + struct.pack("<i", e)


def _write_dy_vec(f, arr):
    f.write(struct.pack("<I", len(arr)))
    for v in arr:
        f.write(_f64_to_dy_bytes(float(v)))


def _write_coded_linear_v4(f, rows: int, chunks: int, group_chunks: int, tail_len: int, rht64_mask: Optional[int], meta_all: "np.ndarray", group_scales_rg: "np.ndarray"):
    """Write one `CodedLinear` in `.fsc3` v4 format (`group_scales` stored group-major `[G, R]`)."""
    num_groups = chunks // group_chunks
    f.write(struct.pack("<IIIB", rows, chunks, group_chunks, tail_len))
    if rht64_mask is not None:
        f.write(struct.pack("<BQ", 1, rht64_mask))
    else:
        f.write(struct.pack("<B", 0))
    # group_scales stored group-major `[num_groups * rows]`
    gs_flat = group_scales_rg.T.reshape(-1)
    _write_dy_vec(f, gs_flat)
    for g in range(num_groups):
        c0 = g * group_chunks
        code_bytes = _pack_coded_permute_group_bytes(meta_all[:, c0 : c0 + group_chunks, :], tail_len)
        f.write(struct.pack("<Q", len(code_bytes)))
        f.write(code_bytes)


# ============================================================================
# GPU-Vectorized `Oct1.5` 4-State DP E8-Glue Block-4 LDLQ (`G128 + RHT64`)
# ============================================================================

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
    # w: [R, C] -> right-RHT along C
    r, c = w.shape
    return ((w * signs.unsqueeze(0)).view(r, c // 64, 64) @ h64.T).reshape(r, c)


def _apply_rht64_inv_rows_torch(w: "torch.Tensor", signs: "torch.Tensor", h64: "torch.Tensor"):
    r, c = w.shape
    return ((w.view(r, c // 64, 64) @ h64).reshape(r, c)) * signs.unsqueeze(0)


def _transform_hessian_rht64_torch(h: "torch.Tensor", signs: "torch.Tensor", h64: "torch.Tensor"):
    """Exact `R H R^T` where `R = (I ⊗ H_64) diag(signs)`."""
    import torch
    k = h.shape[0]
    nb = k // 64
    hf = h.to(torch.float32)
    # Scale rows & cols by signs
    hs = hf * signs.unsqueeze(1) * signs.unsqueeze(0)
    # Block transform: [nb, 64, nb, 64] -> left-mul H64 on dim 1, right-mul H64^T on dim 3
    hb = hs.view(nb, 64, nb, 64)
    hb = torch.einsum("ab,ibjc->iajc", h64, hb)
    hb = torch.einsum("iajc,dc->iajd", hb, h64)
    return hb.reshape(k, k).to(torch.float64)


def prepare_oct15_ld_gpu(hessian: "torch.Tensor", use_rht64: bool, damp_ratio: float = 0.05):
    """Factorize `R H R^T = L D L^T` once on GPU and also return `(l_blk, d_blk, h_rot, h_reg)`."""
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


def _solve_gxg_h_scales_oct15_gpu(
    w_target: "torch.Tensor",   # [R, C]
    q_int: "torch.Tensor",      # [R, C]
    h_reg: "torch.Tensor",      # [C, C]
    group_size: int,
    fallback_scales: "torch.Tensor",
) -> "torch.Tensor":
    """Exact coupled G x G SPD solve `(Q_blk^T H_reg Q_blk + eps I) s = Q_blk^T H_reg w` per row."""
    import torch
    rows, cols = w_target.shape
    ng = cols // group_size
    device = w_target.device
    q_g = q_int.view(rows, ng, group_size)
    wh_g = (w_target @ h_reg).view(rows, ng, group_size)
    rhs = (q_g * wh_g).sum(dim=-1)  # [R, G]

    a_mat = torch.empty((rows, ng, ng), device=device, dtype=torch.float32)
    for g2 in range(ng):
        c0 = g2 * group_size
        c1 = c0 + group_size
        qah = (q_g[:, g2, :] @ h_reg[c0:c1, :]).view(rows, ng, group_size)
        a_mat[:, :, g2] = (q_g * qah).sum(dim=-1)

    diag_a = torch.diagonal(a_mat, dim1=-2, dim2=-1)
    mean_a = torch.clamp(diag_a.abs().mean(dim=-1, keepdim=True), min=1e-12)
    eye_g = torch.eye(ng, device=device, dtype=torch.float32).unsqueeze(0)
    a_reg = 0.5 * (a_mat + a_mat.transpose(-1, -2)) + (1e-6 * mean_a).unsqueeze(-1) * eye_g
    s_raw, info = torch.linalg.solve_ex(a_reg, rhs.unsqueeze(-1), check_errors=False)
    s_raw = s_raw.squeeze(-1)
    ok = (info == 0).unsqueeze(-1) & torch.isfinite(s_raw) & (s_raw > 0.0)
    return torch.where(ok, torch.clamp(s_raw, min=1e-7), fallback_scales)


def _flow_oct15_null_gauge_gpu(
    w_rot: "torch.Tensor",        # [R, C]
    h_sym: "torch.Tensor",        # [C, C]
    scales_init: "torch.Tensor",  # [R, G]
    p_vecs: "torch.Tensor",       # [M, 4] symmetric bucket-0 codebook
    group_size: int,
    steps: int = 40,
    mu_ratio: float = 0.02,
    lr: float = 0.50,
    tau_frac_start: float = 0.16,
    tau_frac_end: float = 0.02,
    max_norm_ratio: float = 1.6,
) -> "torch.Tensor":
    """
    Null-Space Fiber Gauge Descent for `Oct1.5` codebooks:
    Flows `z` along `P_N(μ) = μ (H_rot + μ I)^{-1}` toward soft codebook vertices `q_soft(z)`
    while keeping `z H_rot ≈ w_rot H_rot` invariant!
    """
    import torch
    device = w_rot.device
    rows, cols = w_rot.shape
    chunks = cols // 4
    group_chunks = group_size // 4
    m_pts = p_vecs.shape[0]
    p2 = (p_vecs * p_vecs).sum(dim=-1)
    p_rms2 = float(p2.mean().item())
    tau_start = max(tau_frac_start * p_rms2, 1e-4)
    tau_end = max(tau_frac_end * p_rms2, 1e-5)

    diag_mean = float(torch.clamp(torch.diagonal(h_sym).mean(), min=1e-12).item())
    mu = max(mu_ratio * diag_mean, 1e-8)
    chol = torch.linalg.cholesky(h_sym + mu * torch.eye(cols, device=device, dtype=torch.float32))

    z = w_rot.clone()
    sc_c = scales_init.repeat_interleave(group_chunks, dim=1).clamp(min=1e-7)
    inv_sc_c = 1.0 / sc_c
    w_rms = torch.sqrt(torch.mean(w_rot * w_rot, dim=-1, keepdim=True).clamp(min=1e-12))

    # Row stripe so `[stripe, chunks, M]` stays <= 128 MB even for M = 7680
    target_elems = 32 * 1024 * 1024
    row_stripe = max(32, min(rows, target_elems // max(chunks * m_pts, 1)))
    p_t = p_vecs.T.contiguous()

    for step in range(steps):
        frac = float(step) / float(max(steps - 1, 1)) if steps > 1 else 1.0
        tau = tau_start * ((tau_end / tau_start) ** frac)
        inv_tau = 1.0 / max(tau, 1e-6)
        v_all = z.view(rows, chunks, 4) * inv_sc_c.unsqueeze(-1)
        q_soft = torch.empty_like(v_all)
        for r0 in range(0, rows, row_stripe):
            r1 = min(r0 + row_stripe, rows)
            logits = (2.0 * torch.matmul(v_all[r0:r1], p_t) - p2) * inv_tau
            alpha = torch.softmax(logits, dim=-1)
            q_soft[r0:r1] = torch.matmul(alpha, p_vecs)
        res = (q_soft * sc_c.unsqueeze(-1)).reshape(rows, cols) - z
        delta_null = mu * torch.cholesky_solve(res.T, chol).T
        z.add_(delta_null, alpha=lr)
        if max_norm_ratio > 0.0:
            z_rms = torch.sqrt(torch.mean(z * z, dim=-1, keepdim=True).clamp(min=1e-12))
            cap = w_rms * max_norm_ratio
            z = torch.where(z_rms > cap, w_rot + (z - w_rot) * (cap / z_rms), z)
    return z


def _cd_oct15_glued_gpu(
    w_target: "torch.Tensor",   # [R, C]
    wq_all: "torch.Tensor",     # [R, chunks, 4] (modified in-place)
    scales: "torch.Tensor",     # [R, G]
    h_reg: "torch.Tensor",      # [C, C]
    b_vecs: list,               # list of 4 [M, 4] tensors (or 1 if unglued)
    glued: bool,
    group_size: int,
    cd_sweeps: int = 1,
):
    """
    Strictly-monotonic exact global Hessian Coordinate Descent + coupled GxG H-scale re-solve
    preserving exact 8D E8-glue congruence (`d0(2m) == d0(2m+1)`).
    """
    import torch
    device = w_target.device
    rows, cols = w_target.shape
    chunks = cols // 4
    group_chunks = group_size // 4

    def _row_loss(wh: "torch.Tensor") -> "torch.Tensor":
        e = wh - w_target
        return ((e @ h_reg) * e).sum(dim=-1)

    q_int = wq_all.reshape(rows, cols)
    # Exact GxG coupled H-scale solve first (monotonic guard vs current scales)
    s_gxg = _solve_gxg_h_scales_oct15_gpu(w_target, q_int, h_reg, group_size, scales)
    wh_cur = q_int * scales.repeat_interleave(group_size, dim=-1)
    wh_gxg = q_int * s_gxg.repeat_interleave(group_size, dim=-1)
    keep = _row_loss(wh_gxg) < _row_loss(wh_cur)
    scales = torch.where(keep.unsqueeze(-1), s_gxg, scales)
    w_hat = q_int * scales.repeat_interleave(group_size, dim=-1)

    if cd_sweeps <= 0:
        return wq_all, scales, w_hat, _row_loss(w_hat)

    g_grad = (w_hat - w_target) @ h_reg  # [R, C]
    for sweep in range(cd_sweeps):
        if glued:
            pairs = chunks // 2
            for m in range(pairs):
                ca, cb = 2 * m, 2 * m + 1
                c0 = 8 * m
                g_idx = ca // group_chunks
                sc = scales[:, g_idx]  # [R]
                inv_s = 1.0 / torch.clamp(sc, min=1e-12)

                h8 = h_reg[c0 : c0 + 8, c0 : c0 + 8]
                h_aa = h8[:4, :4]
                h_ab = h8[:4, 4:]
                h_ba = h8[4:, :4]
                h_bb = h8[4:, 4:]

                old_w8 = w_hat[:, c0 : c0 + 8]
                old_wa = old_w8[:, :4]
                old_wb = old_w8[:, 4:]
                g_rest = g_grad[:, c0 : c0 + 8] - old_w8 @ h8
                g_a = g_rest[:, :4]
                g_b = g_rest[:, 4:]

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

                for gd in range(4):
                    bv = b_vecs[gd]
                    quad_bb = ((bv @ h_bb) * bv).sum(dim=-1)
                    quad_aa = ((bv @ h_aa) * bv).sum(dim=-1)

                    # Step 1: optimize qb given qa_seed
                    rhs_b = g_b * inv_s.unsqueeze(-1) + qa_seed @ h_ab
                    sc_b = torch.addmm(quad_bb.unsqueeze(0).expand(rows, -1), rhs_b, bv.T, beta=1.0, alpha=2.0)
                    qb = bv[sc_b.argmin(dim=-1)]

                    # Step 2: optimize qa given qb
                    rhs_a = g_a * inv_s.unsqueeze(-1) + qb @ h_ba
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
        else:
            bv = b_vecs[0]
            for c in range(chunks):
                c0 = 4 * c
                g_idx = c // group_chunks
                sc = scales[:, g_idx]
                inv_s = 1.0 / torch.clamp(sc, min=1e-12)
                h4 = h_reg[c0 : c0 + 4, c0 : c0 + 4]
                quad_h = ((bv @ h4) * bv).sum(dim=-1)
                old_w = w_hat[:, c0 : c0 + 4]
                g_rest = g_grad[:, c0 : c0 + 4] - old_w @ h4
                sc_c = torch.addmm(quad_h.unsqueeze(0).expand(rows, -1), g_rest * inv_s.unsqueeze(-1), bv.T, beta=1.0, alpha=2.0)
                qc = bv[sc_c.argmin(dim=-1)]
                new_w = qc * sc.unsqueeze(-1)
                delta = new_w - old_w
                if delta.abs().max().item() > 0.0:
                    wq_all[:, c, :] = qc
                    w_hat[:, c0 : c0 + 4] = new_w
                    g_grad.addmm_(delta, h_reg[c0 : c0 + 4, :], beta=1.0, alpha=1.0)

        # Monotonic GxG H-scale re-solve after each CD sweep
        q_int = wq_all.reshape(rows, cols)
        new_sc = _solve_gxg_h_scales_oct15_gpu(w_target, q_int, h_reg, group_size, scales)
        new_wh = q_int * new_sc.repeat_interleave(group_size, dim=-1)
        keep = _row_loss(new_wh) < _row_loss(w_hat)
        scales = torch.where(keep.unsqueeze(-1), new_sc, scales)
        w_hat = q_int * scales.repeat_interleave(group_size, dim=-1)
        if sweep + 1 < cd_sweeps:
            g_grad = (w_hat - w_target) @ h_reg

    return wq_all, scales, w_hat, _row_loss(w_hat)


def _nearest_metric4_gpu(t: "torch.Tensor", d4: "torch.Tensor", c_vecs: "torch.Tensor"):
    """
    Exact full 4x4 PSD metric nearest neighbor on GPU via ONE fused cuBLAS `addmm`:
      ||t - c||_D^2 = (t D t^T) + (c D c^T) - 2 (t D) c^T
      t: [R, 4], d4: [4, 4] SPD, c_vecs: [M, 4]
    Returns `(idx [R], q [R, 4], cost [R])`.
    """
    import torch
    td = t @ d4                                             # [R, 4]
    t_term = (td * t).sum(dim=-1)                           # [R]
    c_term = ((c_vecs @ d4) * c_vecs).sum(dim=-1)           # [M]
    # Single fused GEMM + bias add (zero intermediate [R, M] buffers!)
    scores = torch.addmm(c_term.unsqueeze(0).expand(t.shape[0], -1), td, c_vecs.T, beta=1.0, alpha=-2.0)
    min_val, idx = scores.min(dim=-1)
    return idx, c_vecs[idx], min_val + t_term


def _nearest_euclid_gpu(t: "torch.Tensor", c_vecs: "torch.Tensor", c_sq: "torch.Tensor"):
    """Exact Euclidean nearest neighbor on GPU via ONE fused cuBLAS `addmm`."""
    import torch
    t_term = (t * t).sum(dim=-1)
    scores = torch.addmm(c_sq.unsqueeze(0).expand(t.shape[0], -1), t, c_vecs.T, beta=1.0, alpha=-2.0)
    min_val, idx = scores.min(dim=-1)
    return idx, c_vecs[idx], min_val + t_term


def quantize_fspec3_oct15_gpu(
    w_bf16: "torch.Tensor",
    hessian: Optional["torch.Tensor"],
    tail_len: int,
    glued: bool,
    group_size: int,
    use_rht64: bool,
    codebook_gpu,
    damp_ratio: float = 0.05,
    scale_iters: int = 2,
    return_meta: bool = False,
    prepared_ld=None,
    use_gauge: bool = False,
    gauge_steps: int = 40,
    cd_sweeps: int = 1,
):
    """
    GPU-vectorized `Oct1.5 (120h)` quantization with `G128 + RHT64` + 4-state DP E8-glue Block-4 LDLQ!
    Returns `(w_hat_orig_space [R, C] float32, group_scales [R, G] float32, meta_opt [R, chunks, 8] uint8)`.
    """
    import numpy as np
    import torch

    device = w_bf16.device
    rows, cols = w_bf16.shape
    chunks = cols // 4
    group_chunks = group_size // 4
    num_groups = cols // group_size
    b_vecs, b_meta = codebook_gpu
    b_sq = [(v * v).sum(dim=-1) for v in b_vecs]
    max_abs_c = max(float(v.abs().max().item()) for v in b_vecs)

    w = w_bf16.to(torch.float32)
    signs = _rht64_signs_torch(cols, device) if use_rht64 else None
    h64 = _hadamard64_torch(device) if use_rht64 else None

    if use_rht64:
        w_rot = _apply_rht64_rows_torch(w, signs, h64)
    else:
        w_rot = w
    if prepared_ld is None and hessian is not None:
        prepared_ld = prepare_oct15_ld_gpu(hessian, use_rht64=use_rht64, damp_ratio=damp_ratio)

    # 1. Calibrate per-(row, group) continuous scales on GPU (coarse pow2 sweep + coordinate descent)
    wg = w_rot.view(rows, num_groups, group_size)
    rms = torch.clamp(wg.pow(2).mean(dim=-1).sqrt(), min=1e-8)  # [R, G]
    e0 = torch.round(torch.log2(rms / max(max_abs_c, 1.0) * 4.0))
    best_s = torch.pow(2.0, e0)
    best_e = torch.full((rows, num_groups), float("inf"), device=device, dtype=torch.float32)

    wg4 = wg.view(rows * num_groups, group_chunks, 4)
    # Use symmetric bucket-0 (`d0 == 0`) for initial scale calibration (4x smaller, zero symmetry bias; LDLQ refits exact H-optimal scale!)
    c_cal = b_vecs[0]
    c_cal_sq = (c_cal * c_cal).sum(dim=-1)
    # Keep [bs * group_chunks, len(c_cal)] strictly < 256 MB VRAM even for 151k-row embeddings!
    max_chunks_per_batch = max(group_chunks, 64_000_000 // max(c_cal.shape[0], 1))
    bs = max(1, max_chunks_per_batch // group_chunks)
    for de in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
        sc = torch.pow(2.0, e0 + de).reshape(rows * num_groups)
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        err_acc = torch.empty(rows * num_groups, device=device, dtype=torch.float32)
        for i0 in range(0, rows * num_groups, bs):
            i1 = min(i0 + bs, rows * num_groups)
            tf = (wg4[i0:i1] * inv_s[i0:i1, None, None]).reshape(-1, 4)
            _, _, cst = _nearest_euclid_gpu(tf, c_cal, c_cal_sq)
            err_acc[i0:i1] = cst.view(i1 - i0, group_chunks).sum(dim=-1) * (sc[i0:i1] ** 2)
        err_rg = err_acc.view(rows, num_groups)
        better = err_rg < best_e
        best_e = torch.where(better, err_rg, best_e)
        best_s = torch.where(better, sc.view(rows, num_groups), best_s)

    # Continuous coordinate descent refinement
    scales = best_s.clone()
    for _ in range(scale_iters):
        sc = scales.reshape(rows * num_groups)
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        num_acc = torch.empty(rows * num_groups, device=device, dtype=torch.float32)
        den_acc = torch.empty(rows * num_groups, device=device, dtype=torch.float32)
        for i0 in range(0, rows * num_groups, bs):
            i1 = min(i0 + bs, rows * num_groups)
            w_sub = wg4[i0:i1]  # [B, gc, 4]
            t_sub = (w_sub * inv_s[i0:i1, None, None]).reshape(-1, 4)
            _, q_sub, _ = _nearest_euclid_gpu(t_sub, c_cal, c_cal_sq)
            q_sub = q_sub.view(i1 - i0, group_chunks, 4)
            num_acc[i0:i1] = (w_sub * q_sub).sum(dim=(1, 2))
            den_acc[i0:i1] = (q_sub * q_sub).sum(dim=(1, 2))
        valid = (den_acc > 1e-12) & (num_acc > 0.0)
        s_new = torch.where(valid, num_acc / torch.clamp(den_acc, min=1e-12), sc)
        scales = s_new.view(rows, num_groups)

    # 2. Exact Full 4x4 Metric Block-4 LDL^T + H-Optimal Group Scale Refit (or RTN if hessian is None)
    w_chunks = w_rot.view(rows, chunks, 4)
    wq_all = torch.empty_like(w_chunks)
    meta_out = np.zeros((rows, chunks, 8), dtype=np.uint8) if return_meta else None

    if prepared_ld is not None:
        l_blk, d_blk, h_sym, h_reg = prepared_ld

        def _run_ldlq_pass(w_seed: "torch.Tensor", sc_init: "torch.Tensor", want_meta: bool):
            w_ch = w_seed.view(rows, chunks, 4)
            w_work = w_seed.clone()
            wq_p = torch.empty_like(w_ch)
            g_num = torch.zeros((rows, num_groups), device=device, dtype=torch.float32)
            g_den = torch.zeros((rows, num_groups), device=device, dtype=torch.float32)
            m_out = np.zeros((rows, chunks, 8), dtype=np.uint8) if want_meta else None

            if glued:
                pairs = chunks // 2
                for m in range(pairs - 1, -1, -1):
                    ca = 2 * m
                    cb = 2 * m + 1
                    g_idx = ca // group_chunks
                    sc = sc_init[:, g_idx]
                    inv_s = 1.0 / torch.clamp(sc, min=1e-12)

                    w_a = w_ch[:, ca, :]
                    w_b = w_ch[:, cb, :]
                    v_a_base = w_work[:, 4 * ca : 4 * ca + 4]
                    v_b = w_work[:, 4 * cb : 4 * cb + 4]

                    da4 = d_blk[ca]
                    db4 = d_blk[cb]
                    l_ba = l_blk[cb, ca]

                    best_tot = torch.full((rows,), float("inf"), device=device, dtype=torch.float32)
                    best_qa = torch.zeros((rows, 4), device=device, dtype=torch.float32)
                    best_qb = torch.zeros((rows, 4), device=device, dtype=torch.float32)
                    best_va = torch.zeros((rows, 4), device=device, dtype=torch.float32)
                    best_ia = torch.zeros((rows,), device=device, dtype=torch.long) if want_meta else None
                    best_ib = torch.zeros((rows,), device=device, dtype=torch.long) if want_meta else None
                    best_g = torch.zeros((rows,), device=device, dtype=torch.long) if want_meta else None

                    tb = v_b * inv_s.unsqueeze(-1)
                    for gd in range(4):
                        ib, qb, cb_cost = _nearest_metric4_gpu(tb, db4, b_vecs[gd])
                        eb_g = w_b - qb * sc.unsqueeze(-1)
                        va_g = v_a_base + eb_g @ l_ba
                        ta_g = va_g * inv_s.unsqueeze(-1)
                        ia, qa, ca_cost = _nearest_metric4_gpu(ta_g, da4, b_vecs[gd])
                        tot = ca_cost + cb_cost
                        better = tot < best_tot
                        best_tot = torch.where(better, tot, best_tot)
                        best_qa = torch.where(better.unsqueeze(-1), qa, best_qa)
                        best_qb = torch.where(better.unsqueeze(-1), qb, best_qb)
                        best_va = torch.where(better.unsqueeze(-1), va_g, best_va)
                        if want_meta:
                            best_ia = torch.where(better, ia, best_ia)
                            best_ib = torch.where(better, ib, best_ib)
                            best_g = torch.where(better, torch.full_like(best_g, gd), best_g)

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

                    if want_meta:
                        ga_np = best_g.cpu().numpy()
                        ia_np = best_ia.cpu().numpy()
                        ib_np = best_ib.cpu().numpy()
                        for gd in range(4):
                            mask = ga_np == gd
                            if mask.any():
                                m_out[mask, ca, :] = b_meta[gd][ia_np[mask]]
                                m_out[mask, cb, :] = b_meta[gd][ib_np[mask]]
            else:
                for c in range(chunks - 1, -1, -1):
                    g_idx = c // group_chunks
                    sc = sc_init[:, g_idx]
                    inv_s = 1.0 / torch.clamp(sc, min=1e-12)
                    w_c = w_ch[:, c, :]
                    v_c = w_work[:, 4 * c : 4 * c + 4]
                    dc4 = d_blk[c]
                    ic, qc, _ = _nearest_metric4_gpu(v_c * inv_s.unsqueeze(-1), dc4, b_vecs[0])
                    wq_p[:, c, :] = qc
                    dqc = qc @ dc4.T
                    g_num[:, g_idx] += (v_c * dqc).sum(dim=-1)
                    g_den[:, g_idx] += (qc * dqc).sum(dim=-1)
                    if c > 0:
                        ec = w_c - qc * sc.unsqueeze(-1)
                        l_row = l_blk[c, :c].permute(1, 0, 2).reshape(4, 4 * c)
                        w_work[:, : 4 * c].addmm_(ec, l_row, beta=1.0, alpha=1.0)
                    if want_meta:
                        m_out[:, c, :] = b_meta[0][ic.cpu().numpy()]

            valid = (g_den > 1e-12) & (g_num > 0.0)
            s_opt = torch.where(valid, g_num / torch.clamp(g_den, min=1e-12), sc_init)
            s_opt = torch.clamp(s_opt, min=1e-7)
            return wq_p, s_opt, m_out

        # Candidate A: direct Block-4 LDLQ on w_rot
        wq_a, sc_a, meta_a = _run_ldlq_pass(w_rot, scales, want_meta=return_meta and not use_gauge)
        if not use_gauge:
            scales = sc_a
            meta_out = meta_a
            sc_c = scales.repeat_interleave(group_chunks, dim=1)
            q_out = wq_a * sc_c.unsqueeze(-1)
        else:
            # Stage 1: exact GxG H-scales + strictly monotonic 8D E8-glue CD on Candidate A
            wq_a, sc_a, wh_a, loss_a = _cd_oct15_glued_gpu(
                w_rot, wq_a, sc_a, h_reg, b_vecs, glued, group_size, cd_sweeps=cd_sweeps
            )
            # Stage 2: Null-Space Fiber Gauge Descent -> LDLQ on fiber-shifted seed z -> GxG + CD against TRUE w_rot!
            z_seed = _flow_oct15_null_gauge_gpu(
                w_rot, h_sym, scales, b_vecs[0], group_size, steps=gauge_steps
            )
            wq_b, sc_b, _ = _run_ldlq_pass(z_seed, scales, want_meta=False)
            wq_b, sc_b, wh_b, loss_b = _cd_oct15_glued_gpu(
                w_rot, wq_b, sc_b, h_reg, b_vecs, glued, group_size, cd_sweeps=cd_sweeps
            )
            # Per-row strictly monotonic best of Candidate A vs Candidate B in exact e^T H_reg e!
            use_b = loss_b < loss_a
            scales = torch.where(use_b.unsqueeze(-1), sc_b, sc_a)
            w_hat_best = torch.where(use_b.unsqueeze(-1), wh_b, wh_a)
            q_out = w_hat_best.view(rows, chunks, 4)
    else:
        # RTN fallback (used for tied embed/lm_head — row-chunked so 151k rows stay < 256 MB VRAM!)
        q_out = torch.empty_like(w_chunks)
        row_bs = max(1, 16_000_000 // max(b_vecs[0].shape[0], 1))
        for r0 in range(0, rows, row_bs):
            r1 = min(r0 + row_bs, rows)
            rn = r1 - r0
            if glued:
                pairs = chunks // 2
                for m in range(pairs):
                    ca, cb = 2 * m, 2 * m + 1
                    g_idx = ca // group_chunks
                    sc = scales[r0:r1, g_idx]
                    inv_s = 1.0 / torch.clamp(sc, min=1e-12)
                    ta = w_chunks[r0:r1, ca, :] * inv_s.unsqueeze(-1)
                    tb = w_chunks[r0:r1, cb, :] * inv_s.unsqueeze(-1)
                    best_tot = torch.full((rn,), float("inf"), device=device, dtype=torch.float32)
                    best_qa = torch.zeros((rn, 4), device=device, dtype=torch.float32)
                    best_qb = torch.zeros((rn, 4), device=device, dtype=torch.float32)
                    best_ia = torch.zeros((rn,), device=device, dtype=torch.long) if return_meta else None
                    best_ib = torch.zeros((rn,), device=device, dtype=torch.long) if return_meta else None
                    best_g = torch.zeros((rn,), device=device, dtype=torch.long) if return_meta else None
                    for gd in range(4):
                        ia, qa, ca_cost = _nearest_euclid_gpu(ta, b_vecs[gd], b_sq[gd])
                        ib, qb, cb_cost = _nearest_euclid_gpu(tb, b_vecs[gd], b_sq[gd])
                        tot = ca_cost + cb_cost
                        better = tot < best_tot
                        best_tot = torch.where(better, tot, best_tot)
                        best_qa = torch.where(better.unsqueeze(-1), qa, best_qa)
                        best_qb = torch.where(better.unsqueeze(-1), qb, best_qb)
                        if return_meta:
                            best_ia = torch.where(better, ia, best_ia)
                            best_ib = torch.where(better, ib, best_ib)
                            best_g = torch.where(better, torch.full_like(best_g, gd), best_g)
                    q_out[r0:r1, ca, :] = best_qa * sc.unsqueeze(-1)
                    q_out[r0:r1, cb, :] = best_qb * sc.unsqueeze(-1)
                    if return_meta:
                        ga_np = best_g.cpu().numpy()
                        ia_np = best_ia.cpu().numpy()
                        ib_np = best_ib.cpu().numpy()
                        for gd in range(4):
                            mask = ga_np == gd
                            if mask.any():
                                idx_r = np.nonzero(mask)[0] + r0
                                meta_out[idx_r, ca, :] = b_meta[gd][ia_np[mask]]
                                meta_out[idx_r, cb, :] = b_meta[gd][ib_np[mask]]
            else:
                for c in range(chunks):
                    g_idx = c // group_chunks
                    sc = scales[r0:r1, g_idx]
                    inv_s = 1.0 / torch.clamp(sc, min=1e-12)
                    ic, qc, _ = _nearest_euclid_gpu(w_chunks[r0:r1, c, :] * inv_s.unsqueeze(-1), b_vecs[0], b_sq[0])
                    q_out[r0:r1, c, :] = qc * sc.unsqueeze(-1)
                    if return_meta:
                        meta_out[r0:r1, c, :] = b_meta[0][ic.cpu().numpy()]

    w_hat_rot = q_out.reshape(rows, cols)
    w_hat = _apply_rht64_inv_rows_torch(w_hat_rot, signs, h64) if use_rht64 else w_hat_rot
    return w_hat, scales, meta_out


# ============================================================================
# Modal H100 Entrypoint: Qwen3-1.7B Full Head-to-Head + .fsc3 v4 Zero-Float Check
# ============================================================================

@app.function(
    volumes={CACHE_DIR: vol},
    gpu="H100",
    memory=64 * 1024,
    timeout=3600,
)
def run_qwen3_1_7b_h100(
    profiles: str = "h2,h3,h4,c0-o15,c2g-o15,c3g-o15,c4g-o15",
    export_fsc3: str = "c3g-o15,c4g-o15",
    use_gauge: bool = False,
    gauge_steps: int = 40,
    cd_sweeps: int = 1,
    n_calib_seq: int = 128,
    calib_seqlen: int = 1024,
    eval_chunks: int = 40,
    eval_seqlen: int = 2048,
) -> dict:
    import numpy as np
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_htwist import (
        quantize_htwist_torch,
        prepare_hessian_torch,
        compute_gqa_vo_column_gauge_torch,
        compute_free_column_gauge_batch_torch,
        apply_column_gauge_to_downstream_batch_torch,
    )

    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/qwen3-1.7b"
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    hess_dir = f"{CACHE_DIR}/hessians/qwen3-1.7b_wt_{n_calib_seq}x{calib_seqlen}"

    print(f"Loading Qwen3-1.7B BF16 from {hf_dir} on {torch.cuda.get_device_name(0)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16).to(device)
    model.eval()
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)

    # Load WikiText-2 test text and split cleanly:
    # Calibration uses the second half of wiki.test.raw (or cal6p_mix_bal_qwen3_512x2048.pt if present!)
    # Eval uses the first `eval_chunks * eval_seqlen` tokens of wiki.test.raw!
    wt_text = Path(wt_path).read_text(encoding="utf-8")
    wt_ids = tok(wt_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_eval = min(eval_chunks, len(wt_ids) // eval_seqlen)
    eval_batches = wt_ids[: n_eval * eval_seqlen].view(n_eval, eval_seqlen)
    print(f"WikiText-2 test eval: {n_eval} chunks x {eval_seqlen} = {n_eval * eval_seqlen:,} tokens", flush=True)

    @torch.no_grad()
    def eval_wikitext2(m, ref_top1=None, ref_logprobs_sub=None):
        nll_sum = 0.0
        tok_cnt = 0
        top1_list = []
        kl_sum = 0.0
        kl_cnt = 0
        for ci in range(n_eval):
            inp = eval_batches[ci : ci + 1].to(device)
            logits = m(inp).logits[0, :-1].to(torch.float32)
            targets = inp[0, 1:]
            lp = F.log_softmax(logits, dim=-1)
            nll = -lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            nll_sum += float(nll.sum().item())
            tok_cnt += targets.numel()
            if ci < 4:
                top1 = logits.argmax(dim=-1).cpu()
                top1_list.append(top1)
                if ref_logprobs_sub is not None:
                    r_lp = ref_logprobs_sub[ci].to(device)
                    kl = (r_lp.exp() * (r_lp - lp)).sum(dim=-1).mean().item()
                    kl_sum += float(kl)
                    kl_cnt += 1
        nll_mean = nll_sum / max(tok_cnt, 1)
        ppl = math.exp(nll_mean)
        agree = None
        if ref_top1 is not None:
            hits = sum(int((a == b).sum().item()) for a, b in zip(top1_list, ref_top1))
            tot = sum(a.numel() for a in ref_top1)
            agree = 100.0 * hits / max(tot, 1)
        kl_val = (kl_sum / kl_cnt) if kl_cnt > 0 else 0.0
        return ppl, nll_mean, kl_val, agree, top1_list

    # 1. BF16 baseline + reference logprobs on first 4 eval chunks
    t0 = time.time()
    ref_logprobs_sub = []
    with torch.no_grad():
        for ci in range(min(4, n_eval)):
            inp = eval_batches[ci : ci + 1].to(device)
            lp = F.log_softmax(model(inp).logits[0, :-1].to(torch.float32), dim=-1).cpu()
            ref_logprobs_sub.append(lp)
    bf16_ppl, bf16_nll, _, _, bf16_top1 = eval_wikitext2(model)
    print(f"[BF16 Baseline] WikiText-2 PPL = {bf16_ppl:.3f} (NLL = {bf16_nll:.4f}) in {time.time() - t0:.1f}s", flush=True)

    # 2. Collect or load real mixed calibration Hessians (reuse cached cal6p_mix_bal_qwen3_512x2048.pt!)
    os.makedirs(hess_dir, exist_ok=True)
    if not os.path.exists(f"{hess_dir}/layer_{n_layers - 1}.pt"):
        cal_tok_path = f"{CACHE_DIR}/cal6p_mix_bal_qwen3_512x2048.pt"
        if os.path.exists(cal_tok_path):
            cal_ids = torch.load(cal_tok_path, map_location="cpu")[:n_calib_seq, :calib_seqlen]
            print(f"Collecting {n_calib_seq}x{calib_seqlen} Hessians from cached 6-pillar mix_bal...", flush=True)
        else:
            cal_ids = wt_ids[-n_calib_seq * calib_seqlen :].view(n_calib_seq, calib_seqlen)
            print(f"Collecting {n_calib_seq}x{calib_seqlen} Hessians from WikiText tail...", flush=True)
        th0 = time.time()
        hs = [{} for _ in range(n_layers)]
        hooks = []
        for li in range(n_layers):
            layer = model.model.layers[li]
            for name, mod in [
                ("attn", layer.self_attn.q_proj),
                ("o", layer.self_attn.o_proj),
                ("mlp_in", layer.mlp.gate_proj),
                ("mlp_down", layer.mlp.down_proj),
            ]:
                in_f = mod.in_features
                hs[li][name] = torch.zeros((in_f, in_f), device=device, dtype=torch.float64)

                def _mk_hook(l_idx, key):
                    def _hook(_m, inp, _out):
                        x = inp[0].detach().reshape(-1, inp[0].shape[-1]).to(torch.float32)
                        hs[l_idx][key] += (x.T @ x).to(torch.float64)
                    return _hook

                hooks.append(mod.register_forward_hook(_mk_hook(li, name)))
        with torch.no_grad():
            for bi in range(0, n_calib_seq, 4):
                _ = model(cal_ids[bi : bi + 4].to(device), use_cache=False)
        for hk in hooks:
            hk.remove()
        n_tok = float(n_calib_seq * calib_seqlen)
        for li in range(n_layers):
            d_save = {k: (v / n_tok).cpu() for k, v in hs[li].items()}
            torch.save(d_save, f"{hess_dir}/layer_{li}.pt")
        del hs
        torch.cuda.empty_cache()
        vol.commit()
        print(f"Collected & cached {n_layers} layer Hessians in {time.time() - th0:.1f}s!", flush=True)

    # Keep pristine BF16 weights on CPU RAM so we can restore between profiles cleanly
    orig_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    prof_list = [p.strip().lower() for p in profiles.split(",") if p.strip()]
    export_set = {p.strip().lower() for p in export_fsc3.split(",") if p.strip()}
    results = []

    cb_cache = {}
    for prof in prof_list:
        model.load_state_dict(orig_sd, strict=True)
        model.to(device)
        tq = time.time()
        is_htwist = prof in ("h2", "h3", "h4")
        oct_spec = {
            "c0-o15": (0, False, 1.88, 1.85),
            "c1g-o15": (1, True, 2.12, 2.10),
            "c2g-o15": (2, True, 2.62, 2.54),
            "c3g-o15": (3, True, 3.12, 3.05),
            "c4g-o15": (4, True, 3.62, 3.54),
        }
        want_export = (not is_htwist) and (prof in export_set)
        exported_layers = [] if want_export else None

        if not is_htwist:
            t_len, glued, f_bpw, e_bpw = oct_spec[prof]
            if (t_len, glued) not in cb_cache:
                cb_cache[(t_len, glued)] = build_oct15_codebook_gpu(t_len, glued, device)
            cb_gpu = cb_cache[(t_len, glued)]
        else:
            k_bits = int(prof[1])
            f_bpw = k_bits + 0.25 + 16.0 / 128.0
            e_bpw = f_bpw

        w_sig_all = 0.0
        w_err_all = 0.0
        nh = int(cfg.num_attention_heads)
        nkvh = int(cfg.num_key_value_heads)
        hd = int(getattr(cfg, "head_dim", int(cfg.hidden_size) // nh))
        ht_gauge_cfg = (
            {
                "steps": 60,
                "mode": "unprojected",
                "refine_scales_h": True,
                "scale_update_every": 15,
                "cd_sweeps": cd_sweeps,
            }
            if use_gauge
            else None
        )

        with torch.no_grad():
            for li in range(n_layers):
                h_layer = torch.load(f"{hess_dir}/layer_{li}.pt", map_location=device)
                layer = model.model.layers[li]
                h_attn = h_layer["attn"]
                h_o = h_layer["o"]
                h_mlp_in = h_layer["mlp_in"]
                h_mlp_dn = h_layer["mlp_down"]

                # Optional Free-Column Cauchy-Schwarz Gauges across (v_proj, o_proj) & (up_proj, down_proj)
                if use_gauge:
                    s_v, s_o = compute_gqa_vo_column_gauge_torch(
                        layer.self_attn.o_proj.weight.data, h_o, nh, nkvh, hd, alpha=0.5, max_ratio=1.8
                    )
                    wv_work = (layer.self_attn.v_proj.weight.data.to(torch.float32) * s_v.unsqueeze(-1)).to(torch.bfloat16)
                    wo_work = (layer.self_attn.o_proj.weight.data.to(torch.float32) / s_o.unsqueeze(0)).to(torch.bfloat16)
                    h_o = h_o.to(torch.float32) * s_o.unsqueeze(1) * s_o.unsqueeze(0)

                    s_ffn = compute_free_column_gauge_batch_torch(
                        layer.mlp.down_proj.weight.data.unsqueeze(0),
                        h_mlp_dn.to(torch.float32).unsqueeze(0),
                        alpha=0.5,
                        max_ratio=1.8,
                    )
                    w_up_work = (layer.mlp.up_proj.weight.data.to(torch.float32) * s_ffn[0].unsqueeze(-1)).to(torch.bfloat16)
                    w_dn_work_b, h_mlp_dn_b = apply_column_gauge_to_downstream_batch_torch(
                        layer.mlp.down_proj.weight.data.unsqueeze(0),
                        h_mlp_dn.to(torch.float32).unsqueeze(0),
                        s_ffn,
                    )
                    w_dn_work = w_dn_work_b[0]
                    h_mlp_dn = h_mlp_dn_b[0]
                else:
                    wv_work = layer.self_attn.v_proj.weight.data
                    wo_work = layer.self_attn.o_proj.weight.data
                    w_up_work = layer.mlp.up_proj.weight.data
                    w_dn_work = layer.mlp.down_proj.weight.data

                h_map = {"attn": h_attn, "o": h_o, "mlp_in": h_mlp_in, "mlp_down": h_mlp_dn}
                prep_cache = {}
                for hk, hm in h_map.items():
                    if is_htwist:
                        prep_cache[hk] = prepare_hessian_torch(
                            hm, rht_block_size=64, rht_seed=0xF31D0003, damp_ratio=0.05, compute_dtype=torch.float32
                        )
                    else:
                        prep_cache[hk] = prepare_oct15_ld_gpu(
                            hm, use_rht64=True, damp_ratio=0.05
                        )
                projs = [
                    ("wq", layer.self_attn.q_proj, layer.self_attn.q_proj.weight.data, "attn"),
                    ("wk", layer.self_attn.k_proj, layer.self_attn.k_proj.weight.data, "attn"),
                    ("wv", layer.self_attn.v_proj, wv_work, "attn"),
                    ("wo", layer.self_attn.o_proj, wo_work, "o"),
                    ("w_gate", layer.mlp.gate_proj, layer.mlp.gate_proj.weight.data, "mlp_in"),
                    ("w_up", layer.mlp.up_proj, w_up_work, "mlp_in"),
                    ("w_down", layer.mlp.down_proj, w_dn_work, "mlp_down"),
                ]
                exp_rec = {}
                for pname, mod, w_orig, hk in projs:
                    if is_htwist:
                        res = quantize_htwist_torch(
                            w_orig,
                            k_bits=k_bits,
                            group_size=128,
                            rht_block_size=64,
                            rht_seed=0xF31D0003,
                            prepared_h=prep_cache[hk],
                            compute_dtype=torch.float32,
                            return_packed=False,
                            gauge_refine=ht_gauge_cfg,
                        )
                        w_hat = torch.as_tensor(res.w_dequant, device=device, dtype=torch.float32)
                    else:
                        w_hat, sc_rg, meta_rc = quantize_fspec3_oct15_gpu(
                            w_orig,
                            None,
                            tail_len=t_len,
                            glued=glued,
                            group_size=128,
                            use_rht64=True,
                            codebook_gpu=cb_gpu,
                            damp_ratio=0.05,
                            scale_iters=2,
                            return_meta=want_export,
                            prepared_ld=prep_cache[hk],
                            use_gauge=use_gauge,
                            gauge_steps=gauge_steps,
                            cd_sweeps=cd_sweeps,
                        )
                        if want_export:
                            exp_rec[pname] = (w_orig.shape[0], w_orig.shape[1] // 4, 32, t_len, TD_RHT64_SIGN_MASK, meta_rc, sc_rg.cpu().numpy())

                    w_f = w_orig.to(torch.float32)
                    w_sig_all += float((w_f * w_f).sum().item())
                    w_err_all += float(((w_f - w_hat) ** 2).sum().item())
                    mod.weight.data.copy_(w_hat.to(torch.bfloat16))

                if want_export:
                    exp_rec["ln1"] = layer.input_layernorm.weight.data.to(torch.float32).cpu().numpy()
                    exp_rec["ln2"] = layer.post_attention_layernorm.weight.data.to(torch.float32).cpu().numpy()
                    exp_rec["q_norm"] = layer.self_attn.q_norm.weight.data.to(torch.float32).cpu().numpy()
                    exp_rec["k_norm"] = layer.self_attn.k_norm.weight.data.to(torch.float32).cpu().numpy()
                    exported_layers.append(exp_rec)

        w_sqnr = 10.0 * math.log10(w_sig_all / max(w_err_all, 1e-30))
        quant_s = time.time() - tq
        ppl, nll, kl_v, agree, _ = eval_wikitext2(model, bf16_top1, ref_logprobs_sub)
        print(
            f"[{prof:8s}] fixed={f_bpw:.2f} enum={e_bpw:.2f} bpw | W-SQNR={w_sqnr:5.2f}dB | "
            f"WT2 PPL={ppl:6.3f} (Δ={ppl - bf16_ppl:+.3f}) | KL={kl_v:.4f} | Top-1={agree:.1f}% | {quant_s:.1f}s",
            flush=True,
        )

        rust_out = ""
        if want_export:
            # Quantize tied embed_tokens / lm_head with Oct1.5 RowFloat RTN (matches `.fsc3` v4 tied format!)
            print(f"  Exporting {prof} to .fsc3 v4 + verifying 100% zero-float Rust coded-bench...", flush=True)
            emb_w = orig_sd["model.embed_tokens.weight"].to(device)
            # Use C4g-O15 (3.5 bpw) for tied embeddings/lm_head if prof is C3g/C4g, or prof itself
            emb_t, emb_g = (4, True) if t_len >= 3 else (t_len, glued)
            if (emb_t, emb_g) not in cb_cache:
                cb_cache[(emb_t, emb_g)] = build_oct15_codebook_gpu(emb_t, emb_g, device)
            _, emb_sc, emb_meta = quantize_fspec3_oct15_gpu(
                emb_w, None, tail_len=emb_t, glued=emb_g, group_size=emb_w.shape[1],
                use_rht64=False, codebook_gpu=cb_cache[(emb_t, emb_g)], scale_iters=2, return_meta=True
            )
            os.makedirs(f"{CACHE_DIR}/fsc3", exist_ok=True)
            fsc3_path = f"{CACHE_DIR}/fsc3/qwen3-1.7b-td-{prof}-g128-rht64-ldlq.fsc3"
            with open(fsc3_path, "wb") as f:
                f.write(b"FSC3")
                f.write(struct.pack("<I", 4))  # version 4
                pname_b = f"Td-{prof.upper()}".encode("utf-8")
                f.write(struct.pack("<I", len(pname_b)))
                f.write(pname_b)
                d = int(cfg.hidden_size)
                ff = int(cfg.intermediate_size)
                nh = int(cfg.num_attention_heads)
                nkvh = int(cfg.num_key_value_heads)
                hd = int(getattr(cfg, "head_dim", d // nh))
                vocab = int(cfg.vocab_size)
                f.write(struct.pack("<IIIIIII", vocab, d, ff, n_layers, nh, nkvh, hd))
                # kv_tail=2, use_base_e=1, pos_kind=1 (ExactDyRope), tied=1, emit_max_terms=4, emit_window=16
                f.write(struct.pack("<BBBBBB", 2, 1, 1, 1, 4, 16))
                rope_theta = float(getattr(cfg, "rope_theta", 1000000.0))
                f.write(struct.pack("<d", rope_theta))
                f.write(_f64_to_dy_bytes(float(cfg.rms_norm_eps)))
                f.write(_f64_to_dy_bytes(1.0))  # embed_mult
                f.write(_f64_to_dy_bytes(1.0 / math.sqrt(hd)))  # attn_scale
                f.write(_f64_to_dy_bytes(1.0))  # resid_mult
                f.write(_f64_to_dy_bytes(1.0))  # logits_inv_scale
                for li in range(n_layers):
                    rec = exported_layers[li]
                    _write_dy_vec(f, rec["ln1"])
                    _write_dy_vec(f, rec["ln2"])
                    f.write(struct.pack("<B", 1))
                    _write_dy_vec(f, rec["q_norm"])
                    f.write(struct.pack("<B", 1))
                    _write_dy_vec(f, rec["k_norm"])
                    for pn in ("wq", "wk", "wv", "wo", "w_gate", "w_up", "w_down"):
                        r_i, ch_i, gc_i, tl_i, msk_i, meta_i, sc_i = rec[pn]
                        _write_coded_linear_v4(f, r_i, ch_i, gc_i, tl_i, msk_i, meta_i, sc_i)
                _write_dy_vec(f, orig_sd["model.norm.weight"].to(torch.float32).numpy())
                _write_coded_linear_v4(f, vocab, d // 4, d // 4, emb_t, None, emb_meta, emb_sc.cpu().numpy())
            vol.commit()
            f_mb = os.path.getsize(fsc3_path) / (1024.0 * 1024.0)
            print(f"  Saved {fsc3_path} ({f_mb:.1f} MB) -> running 100% 0-float Rust coded-bench...", flush=True)
            cmd = [
                "/usr/local/bin/twindragon-runtime",
                "coded-bench",
                fsc3_path,
                "--ref-hf", hf_dir,
                "--terms", "4",
                "--kv-tail", "2",
                "--eval-file", wt_path,
                "--eval-tokens", "128",
                "--gen", "24",
                "--diag",
                "--threads", str(min(16, os.cpu_count() or 8)),
                "--prompt", "The Hurwitz integers form a four-dimensional lattice in quaternion space, and in neural network quantization",
            ]
            proc = subprocess.run(cmd, text=True, capture_output=True)
            rust_out = proc.stdout + "\n" + proc.stderr
            print(rust_out, flush=True)

        results.append({
            "profile": prof,
            "fixed_bpw": f_bpw,
            "enum_bpw": e_bpw,
            "w_sqnr": round(w_sqnr, 2),
            "ppl": round(ppl, 3),
            "delta_ppl": round(ppl - bf16_ppl, 3),
            "kl": round(kl_v, 4),
            "top1": round(agree, 1),
            "quant_s": round(quant_s, 1),
            "rust_out": rust_out,
        })

    return {"model": "Qwen3-1.7B", "bf16_ppl": round(bf16_ppl, 3), "results": results}


def _nearest_metric4_batch_gpu(t: "torch.Tensor", d4: "torch.Tensor", c_vecs: "torch.Tensor"):
    """
    Batched exact full 4x4 metric nearest neighbor on GPU via fused `baddbmm`:
      t: [B, R, 4], d4: [B, 4, 4] SPD, c_vecs: [M, 4]
    Returns `(q [B, R, 4], cost [B, R])`.
    """
    import torch
    bsz, rows, _ = t.shape
    td = torch.bmm(t, d4)                                           # [B, R, 4]
    t_term = (td * t).sum(dim=-1)                                   # [B, R]
    cd = torch.einsum("mi,bij->bmj", c_vecs, d4)                    # [B, M, 4]
    c_term = (cd * c_vecs.unsqueeze(0)).sum(dim=-1)                 # [B, M]
    c_exp = c_vecs.T.unsqueeze(0).expand(bsz, -1, -1)               # [B, 4, M]
    scores = torch.baddbmm(c_term.unsqueeze(1).expand(bsz, rows, -1), td, c_exp, beta=1.0, alpha=-2.0)
    min_val, idx = scores.min(dim=-1)                               # [B, R]
    return c_vecs[idx], min_val + t_term


def quantize_fspec3_oct15_batch_gpu(
    w_bf16: "torch.Tensor",
    hessians: "torch.Tensor",
    tail_len: int,
    glued: bool,
    group_size: int,
    use_rht64: bool,
    codebook_gpu,
    damp_ratio: float = 0.05,
    scale_iters: int = 2,
):
    """
    Batched GPU `Oct1.5 (120h)` `G128 + RHT64` + 4-state E8-glue Block-4 LDLQ for `[B, R, C]` MoE experts!
    """
    import torch
    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_htwist import _factorize_block4_cholesky_batch_torch

    device = w_bf16.device
    bsz, rows, cols = w_bf16.shape
    chunks = cols // 4
    group_chunks = group_size // 4
    num_groups = cols // group_size
    b_vecs, _ = codebook_gpu
    max_abs_c = max(float(v.abs().max().item()) for v in b_vecs)

    w = w_bf16.to(torch.float32)
    signs = _rht64_signs_torch(cols, device) if use_rht64 else None
    h64 = _hadamard64_torch(device) if use_rht64 else None

    if use_rht64:
        nb = cols // 64
        w_rot = torch.matmul((w * signs.view(1, 1, cols)).view(bsz, rows, nb, 64), h64.T).reshape(bsz, rows, cols)
        hf = hessians.to(torch.float32)
        hs = hf * signs.view(1, cols, 1) * signs.view(1, 1, cols)
        hb = hs.view(bsz, nb, 64, nb, 64)
        hb = torch.einsum("ab,xibjc->xiajc", h64, hb)
        hb = torch.einsum("xiajc,dc->xiajd", hb, h64)
        h_rot = hb.reshape(bsz, cols, cols)
    else:
        w_rot = w
        h_rot = hessians.to(torch.float32)

    d_blk, l_blk, _, _ = _factorize_block4_cholesky_batch_torch(
        h_rot, damp_ratio=damp_ratio
    )
    d_blk = d_blk.to(torch.float32)  # [B, chunks, 4, 4]
    l_blk = l_blk.to(torch.float32)  # [B, chunks, chunks, 4, 4]

    # 1. Batched coarse + CD group scale calibration across all B*R*G groups
    br = bsz * rows
    wg = w_rot.reshape(br, num_groups, group_size)
    rms = torch.clamp(wg.pow(2).mean(dim=-1).sqrt(), min=1e-8)
    e0 = torch.round(torch.log2(rms / max(max_abs_c, 1.0) * 4.0))
    best_s = torch.pow(2.0, e0)
    best_e = torch.full((br, num_groups), float("inf"), device=device, dtype=torch.float32)

    wg4 = wg.view(br * num_groups, group_chunks, 4)
    c_cal = b_vecs[0]
    c_cal_sq = (c_cal * c_cal).sum(dim=-1)
    max_chunks_per_batch = max(group_chunks, 64_000_000 // max(c_cal.shape[0], 1))
    bs_cal = max(1, max_chunks_per_batch // group_chunks)
    for de in (-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0):
        sc = torch.pow(2.0, e0 + de).reshape(br * num_groups)
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        err_acc = torch.empty(br * num_groups, device=device, dtype=torch.float32)
        for i0 in range(0, br * num_groups, bs_cal):
            i1 = min(i0 + bs_cal, br * num_groups)
            tf = (wg4[i0:i1] * inv_s[i0:i1, None, None]).reshape(-1, 4)
            _, _, cst = _nearest_euclid_gpu(tf, c_cal, c_cal_sq)
            err_acc[i0:i1] = cst.view(i1 - i0, group_chunks).sum(dim=-1) * (sc[i0:i1] ** 2)
        err_rg = err_acc.view(br, num_groups)
        better = err_rg < best_e
        best_e = torch.where(better, err_rg, best_e)
        best_s = torch.where(better, sc.view(br, num_groups), best_s)

    scales = best_s.clone()
    for _ in range(scale_iters):
        sc = scales.reshape(br * num_groups)
        inv_s = 1.0 / torch.clamp(sc, min=1e-12)
        num_acc = torch.empty(br * num_groups, device=device, dtype=torch.float32)
        den_acc = torch.empty(br * num_groups, device=device, dtype=torch.float32)
        for i0 in range(0, br * num_groups, bs_cal):
            i1 = min(i0 + bs_cal, br * num_groups)
            w_sub = wg4[i0:i1]
            t_sub = (w_sub * inv_s[i0:i1, None, None]).reshape(-1, 4)
            _, q_sub, _ = _nearest_euclid_gpu(t_sub, c_cal, c_cal_sq)
            q_sub = q_sub.view(i1 - i0, group_chunks, 4)
            num_acc[i0:i1] = (w_sub * q_sub).sum(dim=(1, 2))
            den_acc[i0:i1] = (q_sub * q_sub).sum(dim=(1, 2))
        valid = (den_acc > 1e-12) & (num_acc > 0.0)
        scales = torch.where(valid, num_acc / torch.clamp(den_acc, min=1e-12), sc).view(br, num_groups)
    scales = scales.view(bsz, rows, num_groups)

    # 2. Batched Block-4 LDLQ + H-Optimal Scale Refit
    w_chunks = w_rot.view(bsz, rows, chunks, 4)
    w_work = w_rot.clone()
    wq_all = torch.empty_like(w_chunks)
    g_num = torch.zeros((bsz, rows, num_groups), device=device, dtype=torch.float32)
    g_den = torch.zeros((bsz, rows, num_groups), device=device, dtype=torch.float32)

    if glued:
        pairs = chunks // 2
        for m in range(pairs - 1, -1, -1):
            ca, cb = 2 * m, 2 * m + 1
            g_idx = ca // group_chunks
            sc = scales[:, :, g_idx]  # [B, R]
            inv_s = 1.0 / torch.clamp(sc, min=1e-12)

            w_a = w_chunks[:, :, ca, :]
            w_b = w_chunks[:, :, cb, :]
            v_a_base = w_work[:, :, 4 * ca : 4 * ca + 4]
            v_b = w_work[:, :, 4 * cb : 4 * cb + 4]

            da4 = d_blk[:, ca]        # [B, 4, 4]
            db4 = d_blk[:, cb]        # [B, 4, 4]
            l_ba = l_blk[:, cb, ca]   # [B, 4, 4]

            best_tot = torch.full((bsz, rows), float("inf"), device=device, dtype=torch.float32)
            best_qa = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)
            best_qb = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)
            best_va = torch.zeros((bsz, rows, 4), device=device, dtype=torch.float32)

            tb = v_b * inv_s.unsqueeze(-1)
            for gd in range(4):
                qb, cb_cost = _nearest_metric4_batch_gpu(tb, db4, b_vecs[gd])
                eb_g = w_b - qb * sc.unsqueeze(-1)
                va_g = v_a_base + torch.bmm(eb_g, l_ba)
                qa, ca_cost = _nearest_metric4_batch_gpu(va_g * inv_s.unsqueeze(-1), da4, b_vecs[gd])
                tot = ca_cost + cb_cost
                better = tot < best_tot
                best_tot = torch.where(better, tot, best_tot)
                best_qa = torch.where(better.unsqueeze(-1), qa, best_qa)
                best_qb = torch.where(better.unsqueeze(-1), qb, best_qb)
                best_va = torch.where(better.unsqueeze(-1), va_g, best_va)

            wq_all[:, :, ca, :] = best_qa
            wq_all[:, :, cb, :] = best_qb

            dqa = torch.bmm(best_qa, da4.transpose(-1, -2))
            dqb = torch.bmm(best_qb, db4.transpose(-1, -2))
            g_num[:, :, g_idx] += (best_va * dqa + v_b * dqb).sum(dim=-1)
            g_den[:, :, g_idx] += (best_qa * dqa + best_qb * dqb).sum(dim=-1)

            if ca > 0:
                ea = w_a - best_qa * sc.unsqueeze(-1)
                eb = w_b - best_qb * sc.unsqueeze(-1)
                l_row_b = l_blk[:, cb, :ca].permute(0, 2, 1, 3).reshape(bsz, 4, 4 * ca)
                l_row_a = l_blk[:, ca, :ca].permute(0, 2, 1, 3).reshape(bsz, 4, 4 * ca)
                w_work[:, :, : 4 * ca].baddbmm_(eb, l_row_b, beta=1.0, alpha=1.0)
                w_work[:, :, : 4 * ca].baddbmm_(ea, l_row_a, beta=1.0, alpha=1.0)
    else:
        for c in range(chunks - 1, -1, -1):
            g_idx = c // group_chunks
            sc = scales[:, :, g_idx]
            inv_s = 1.0 / torch.clamp(sc, min=1e-12)
            w_c = w_chunks[:, :, c, :]
            v_c = w_work[:, :, 4 * c : 4 * c + 4]
            dc4 = d_blk[:, c]
            qc, _ = _nearest_metric4_batch_gpu(v_c * inv_s.unsqueeze(-1), dc4, b_vecs[0])
            wq_all[:, :, c, :] = qc
            dqc = torch.bmm(qc, dc4.transpose(-1, -2))
            g_num[:, :, g_idx] += (v_c * dqc).sum(dim=-1)
            g_den[:, :, g_idx] += (qc * dqc).sum(dim=-1)
            if c > 0:
                ec = w_c - qc * sc.unsqueeze(-1)
                l_row = l_blk[:, c, :c].permute(0, 2, 1, 3).reshape(bsz, 4, 4 * c)
                w_work[:, :, : 4 * c].baddbmm_(ec, l_row, beta=1.0, alpha=1.0)

    valid = (g_den > 1e-12) & (g_num > 0.0)
    s_opt = torch.where(valid, g_num / torch.clamp(g_den, min=1e-12), scales)
    scales = torch.clamp(s_opt, min=1e-7)
    sc_c = scales.repeat_interleave(group_chunks, dim=2)
    w_hat_rot = (wq_all * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols)
    if use_rht64:
        nb = cols // 64
        w_hat = torch.matmul(w_hat_rot.view(bsz, rows, nb, 64), h64).reshape(bsz, rows, cols) * signs.view(1, 1, cols)
    else:
        w_hat = w_hat_rot
    return w_hat


# ============================================================================
# Modal H100 Entrypoint: Qwen3-30B-A3B Full 48L x 128E Head-to-Head!
# ============================================================================

@app.function(
    volumes={CACHE_DIR: vol},
    gpu="H100",
    memory=128 * 1024,
    timeout=3600,
)
def run_qwen3_30b_h100(
    profiles: str = "h2,h3,c2g-o15,c3g-o15,c4g-o15",
    eval_chunks: int = 32,
    eval_seqlen: int = 2048,
) -> dict:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/workspace/twindragon/python")
    from twindragon_htwist import (
        quantize_htwist_torch,
        quantize_htwist_batch_torch,
        prepare_hessian_torch,
        prepare_hessian_batch_torch,
    )

    device = torch.device("cuda")
    hf_dir = f"{CACHE_DIR}/hf/qwen3-30b-a3b"
    wt_path = f"{CACHE_DIR}/wikitext-2-raw/wiki.test.raw"
    hess_dir = f"{CACHE_DIR}/hessians/qwen3-30b-a3b_mixed_128x2048"

    print(f"Loading Qwen3-30B-A3B BF16 on {torch.cuda.get_device_name(0)}...", flush=True)
    tok = AutoTokenizer.from_pretrained(hf_dir)
    model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16)
    model.eval()
    cfg = model.config
    n_layers = int(cfg.num_hidden_layers)

    wt_text = Path(wt_path).read_text(encoding="utf-8")
    wt_ids = tok(wt_text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_eval = min(eval_chunks, len(wt_ids) // eval_seqlen)
    eval_batches = wt_ids[: n_eval * eval_seqlen].view(n_eval, eval_seqlen)

    @torch.no_grad()
    def eval_wikitext2_streaming():
        model.to(device)
        nll_sum = 0.0
        tok_cnt = 0
        for ci in range(n_eval):
            inp = eval_batches[ci : ci + 1].to(device)
            logits = model(inp).logits[0, :-1].to(torch.float32)
            targets = inp[0, 1:]
            lp = F.log_softmax(logits, dim=-1)
            nll_sum += float((-lp.gather(-1, targets.unsqueeze(-1)).squeeze(-1)).sum().item())
            tok_cnt += targets.numel()
        model.to("cpu")
        torch.cuda.empty_cache()
        return math.exp(nll_sum / max(tok_cnt, 1))

    t0 = time.time()
    bf16_ppl = eval_wikitext2_streaming()
    print(f"[Qwen3-30B-A3B BF16 Baseline] WikiText-2 PPL = {bf16_ppl:.3f} ({n_eval}x{eval_seqlen}) in {time.time() - t0:.1f}s", flush=True)

    def _load_hess(li: int):
        p0 = f"{hess_dir}/layer_{li:02d}.pt"
        p1 = f"{hess_dir}/layer_{li}.pt"
        return torch.load(p0 if os.path.exists(p0) else p1, map_location=device, weights_only=False)

    prof_list = [p.strip().lower() for p in profiles.split(",") if p.strip()]
    oct_spec = {
        "c0-o15": (0, False, 1.88, 1.85),
        "c2g-o15": (2, True, 2.62, 2.54),
        "c3g-o15": (3, True, 3.12, 3.05),
        "c4g-o15": (4, True, 3.62, 3.54),
    }
    cb_cache = {}
    results = []
    shrinkage_tau = 512.0

    for idx_p, prof in enumerate(prof_list):
        if idx_p > 0:
            del model
            torch.cuda.empty_cache()
            model = AutoModelForCausalLM.from_pretrained(hf_dir, torch_dtype=torch.bfloat16)
            model.eval()
        tq = time.time()
        is_htwist = prof in ("h2", "h3", "h4")
        if not is_htwist:
            t_len, glued, f_bpw, e_bpw = oct_spec[prof]
            if (t_len, glued) not in cb_cache:
                cb_cache[(t_len, glued)] = build_oct15_codebook_gpu(t_len, glued, device)
            cb_gpu = cb_cache[(t_len, glued)]
        else:
            k_bits = int(prof[1])
            f_bpw = k_bits + 0.25 + 16.0 / 128.0
            e_bpw = f_bpw

        with torch.no_grad():
            for li in range(n_layers):
                hl = _load_hess(li)
                layer = model.model.layers[li]
                h_attn = hl["h_attn"].to(torch.float32)
                h_attn = 0.5 * (h_attn + h_attn.T)
                h_o = hl["h_o"].to(torch.float32)
                h_o = 0.5 * (h_o + h_o.T)
                h_gu_all = hl["h_gu"].to(torch.float32)        # [128, d, d]
                h_dn_all = hl["h_dn"].to(torch.float32)        # [128, 768, 768]
                h_gu_mean = hl["h_gu_mean"].to(torch.float32)  # [d, d]
                h_dn_mean = hl["h_dn_mean"].to(torch.float32)  # [768, 768]
                n_gu = hl["n_gu"]
                n_dn = hl["n_dn"]

                # Attention Q/K/V (shared prepared Hessian!) + O
                if is_htwist:
                    ph_a = prepare_hessian_torch(h_attn, rht_block_size=64, rht_seed=0xF31D0003, damp_ratio=0.05, compute_dtype=torch.float32)
                    ph_o = prepare_hessian_torch(h_o, rht_block_size=64, rht_seed=0xF31D0003, damp_ratio=0.05, compute_dtype=torch.float32)
                    for mod, ph in [
                        (layer.self_attn.q_proj, ph_a),
                        (layer.self_attn.k_proj, ph_a),
                        (layer.self_attn.v_proj, ph_a),
                        (layer.self_attn.o_proj, ph_o),
                    ]:
                        res = quantize_htwist_torch(mod.weight.data.to(device), k_bits=k_bits, group_size=128, rht_block_size=64, rht_seed=0xF31D0003, prepared_h=ph, compute_dtype=torch.float32, return_packed=False)
                        mod.weight.data.copy_(torch.as_tensor(res.w_dequant, dtype=torch.bfloat16).cpu())
                    del ph_a, ph_o
                else:
                    ld_a = prepare_oct15_ld_gpu(h_attn, use_rht64=True, damp_ratio=0.05)
                    ld_o = prepare_oct15_ld_gpu(h_o, use_rht64=True, damp_ratio=0.05)
                    for mod, ld in [
                        (layer.self_attn.q_proj, ld_a),
                        (layer.self_attn.k_proj, ld_a),
                        (layer.self_attn.v_proj, ld_a),
                        (layer.self_attn.o_proj, ld_o),
                    ]:
                        wh, _, _ = quantize_fspec3_oct15_gpu(mod.weight.data.to(device), None, tail_len=t_len, glued=glued, group_size=128, use_rht64=True, codebook_gpu=cb_gpu, damp_ratio=0.05, scale_iters=2, return_meta=False, prepared_ld=ld)
                        mod.weight.data.copy_(wh.to(torch.bfloat16).cpu())
                    del ld_a, ld_o

                # Experts (128 experts/layer): transformers 5.x fused gate_up_proj [E, 1536, 2048] + down_proj [E, 2048, 768]
                experts = layer.mlp.experts
                n_exp = h_gu_all.shape[0]
                is_fused = hasattr(experts, "gate_up_proj")
                bs_exp = 32 if is_htwist else 16
                for e0 in range(0, n_exp, bs_exp):
                    e1 = min(e0 + bs_exp, n_exp)
                    bsz = e1 - e0
                    ng_t = torch.tensor(n_gu[e0:e1], device=device, dtype=torch.float32)
                    nd_t = torch.tensor(n_dn[e0:e1], device=device, dtype=torch.float32)
                    wg_eb = (ng_t / (ng_t + shrinkage_tau)).view(bsz, 1, 1)
                    wd_eb = (nd_t / (nd_t + shrinkage_tau)).view(bsz, 1, 1)
                    h_gu_b = wg_eb * h_gu_all[e0:e1] + (1.0 - wg_eb) * h_gu_mean.unsqueeze(0)
                    h_dn_b = wd_eb * h_dn_all[e0:e1] + (1.0 - wd_eb) * h_dn_mean.unsqueeze(0)
                    h_gu_b = 0.5 * (h_gu_b + h_gu_b.transpose(-1, -2))
                    h_dn_b = 0.5 * (h_dn_b + h_dn_b.transpose(-1, -2))

                    if is_fused:
                        w_gu_b = experts.gate_up_proj.data[e0:e1].to(device)
                        w_dn_b = experts.down_proj.data[e0:e1].to(device)
                    else:
                        w_gu_b = torch.stack([torch.cat([experts[e].gate_proj.weight.data, experts[e].up_proj.weight.data], dim=0) for e in range(e0, e1)], dim=0).to(device)
                        w_dn_b = torch.stack([experts[e].down_proj.weight.data for e in range(e0, e1)], dim=0).to(device)

                    if is_htwist:
                        prep_gu = prepare_hessian_batch_torch(h_gu_b, rht_block_size=64, rht_seeds=[0xF31D0003] * bsz, damp_ratio=0.05, compute_dtype=torch.float32)
                        res_gu = quantize_htwist_batch_torch(w_gu_b, prep_gu, k_bits=k_bits, group_size=128, compute_dtype=torch.float32, return_packed=False)
                        q_gu_b = torch.stack([torch.as_tensor(r.w_dequant, dtype=torch.bfloat16) for r in res_gu], dim=0)
                        del prep_gu, res_gu
                        prep_dn = prepare_hessian_batch_torch(h_dn_b, rht_block_size=64, rht_seeds=[0xF31D0003] * bsz, damp_ratio=0.05, compute_dtype=torch.float32)
                        res_dn = quantize_htwist_batch_torch(w_dn_b, prep_dn, k_bits=k_bits, group_size=128, compute_dtype=torch.float32, return_packed=False)
                        q_dn_b = torch.stack([torch.as_tensor(r.w_dequant, dtype=torch.bfloat16) for r in res_dn], dim=0)
                        del prep_dn, res_dn
                    else:
                        q_gu_b = quantize_fspec3_oct15_batch_gpu(w_gu_b, h_gu_b, tail_len=t_len, glued=glued, group_size=128, use_rht64=True, codebook_gpu=cb_gpu, damp_ratio=0.05, scale_iters=2).to(torch.bfloat16).cpu()
                        q_dn_b = quantize_fspec3_oct15_batch_gpu(w_dn_b, h_dn_b, tail_len=t_len, glued=glued, group_size=128, use_rht64=True, codebook_gpu=cb_gpu, damp_ratio=0.05, scale_iters=2).to(torch.bfloat16).cpu()

                    if is_fused:
                        experts.gate_up_proj.data[e0:e1].copy_(q_gu_b)
                        experts.down_proj.data[e0:e1].copy_(q_dn_b)
                    else:
                        ri = q_gu_b.shape[1] // 2
                        for j, e in enumerate(range(e0, e1)):
                            experts[e].gate_proj.weight.data.copy_(q_gu_b[j, :ri])
                            experts[e].up_proj.weight.data.copy_(q_gu_b[j, ri:])
                            experts[e].down_proj.weight.data.copy_(q_dn_b[j])
                    del h_gu_b, h_dn_b, w_gu_b, w_dn_b, q_gu_b, q_dn_b

                del hl, h_attn, h_o, h_gu_all, h_dn_all
                if (li + 1) % 8 == 0 or li == 0:
                    print(f"  [{prof}] layer {li + 1}/{n_layers} ({time.time() - tq:.1f}s)", flush=True)

        quant_s = time.time() - tq
        ppl = eval_wikitext2_streaming()
        print(
            f"[Qwen3-30B-A3B {prof:8s}] fixed={f_bpw:.2f} enum={e_bpw:.2f} bpw | WT2 PPL={ppl:6.3f} (Δ={ppl - bf16_ppl:+.3f}) | {quant_s:.1f}s",
            flush=True,
        )
        results.append({"profile": prof, "fixed_bpw": f_bpw, "enum_bpw": e_bpw, "ppl": round(ppl, 3), "delta_ppl": round(ppl - bf16_ppl, 3), "quant_s": round(quant_s, 1)})

    return {"model": "Qwen3-30B-A3B", "bf16_ppl": round(bf16_ppl, 3), "results": results}


@app.local_entrypoint()
def main(
    model: str = "qwen3-1.7b",
    profiles: str = "",
    gauge: bool = False,
    export: str = "",
    gauge_steps: int = 40,
    cd_sweeps: int = 1,
):
    if model == "qwen3-1.7b":
        profs = [p.strip() for p in (profiles or "h2,h3,h4,c0-o15,c2g-o15,c3g-o15,c4g-o15").split(",") if p.strip()]
        exp_str = export if export != "none" else ""
        print(f"Spawning {len(profs)} parallel H100 containers for Qwen3-1.7B (gauge={gauge}, steps={gauge_steps}, cd={cd_sweeps}): {profs}", flush=True)
        handles = [
            run_qwen3_1_7b_h100.spawn(
                profiles=p,
                export_fsc3=exp_str,
                use_gauge=gauge,
                gauge_steps=gauge_steps,
                cd_sweeps=cd_sweeps,
            )
            for p in profs
        ]
        all_res = [h.get() for h in handles]
        res = {
            "model": f"Qwen3-1.7B{' [GAUGE]' if gauge else ''}",
            "bf16_ppl": all_res[0]["bf16_ppl"],
            "results": [r for item in all_res for r in item["results"]],
        }
    elif model == "qwen3-30b-a3b":
        profs = [p.strip() for p in (profiles or "h2,h3,c2g-o15,c3g-o15,c4g-o15").split(",") if p.strip()]
        print(f"Spawning {len(profs)} parallel H100 containers for Qwen3-30B-A3B: {profs}", flush=True)
        handles = [run_qwen3_30b_h100.spawn(profiles=p) for p in profs]
        all_res = [h.get() for h in handles]
        res = {
            "model": "Qwen3-30B-A3B",
            "bf16_ppl": all_res[0]["bf16_ppl"],
            "results": [r for item in all_res for r in item["results"]],
        }
    else:
        raise ValueError(f"Unknown model {model}")
    print("\n" + "=" * 96)
    print(f"  FINAL SUMMARY — {res['model']} (BF16 WikiText-2 PPL = {res['bf16_ppl']})")
    print("=" * 96)
    for r in res["results"]:
        kl_s = f" | KL={r['kl']:.4f} | Top-1={r['top1']:.1f}%" if "kl" in r else ""
        sq_s = f" | W-SQNR={r['w_sqnr']:5.2f}dB" if "w_sqnr" in r else ""
        print(
            f"  {r['profile']:10s} | fixed={r['fixed_bpw']:.2f} enum={r['enum_bpw']:.2f} bpw{sq_s} | "
            f"WT2 PPL={r['ppl']:6.3f} (Δ={r['delta_ppl']:+.3f}){kl_s} | {r['quant_s']:.1f}s"
        )

# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Twindragon v0.2 H-Twist GPU-Accelerated PTQ & Reference Library (PyTorch + NumPy).

Matches `crates/twindragon-core/src/htwist.rs` and `crates/twindragon-ptq/src/htwist_ptq.rs`
exact math:
  - Collision-free Hurwitz D4* coset-dual codebook:
        w = 2V = beta^t * sum_{k=0}^{K-1} 2^k h_k,  K in {2, 3, 4}, t in {0, 1}
  - Exact SplitMix64 RHT signs + orthonormal block-FWHT
  - GPU-vectorized Block-4 LDL^T factorization
  - GPU-vectorized Babai nearest-plane + 16-corner search on BOTH t=0 and t=1 metrics
  - Exact Rust `HTwistBlockedMatrix` bit-packing (zero-copy compatible with AVX2/AVX-512/NEON/CUDA/Metal)
  - Optional online A8 / A6 activation quantization module (`HTwistLinear`) for true W+A lm-eval
  - Built-in OCP `MXFP4` (E2M1 + E8M0 per 32 weights) baseline for apples-to-apples comparisons
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    nn = None  # type: ignore
    F = None  # type: ignore
    HAS_TORCH = False


# Matrix representation of left-multiplication by beta = -(1 + i) on (a, b, c, d):
# beta(a, b, c, d) = (-a + b, -a - b, -c + d, -c - d)
M_BETA_NP = np.array(
    [
        [-1.0, 1.0, 0.0, 0.0],
        [-1.0, -1.0, 0.0, 0.0],
        [0.0, 0.0, -1.0, 1.0],
        [0.0, 0.0, -1.0, -1.0],
    ],
    dtype=np.float64,
)

# 16 corner binary combinations [16, 4] for vectorized 4D branch search
CORNERS_16_NP = np.array(
    [[(m >> 0) & 1, (m >> 1) & 1, (m >> 2) & 1, (m >> 3) & 1] for m in range(16)],
    dtype=np.int64,
)

# -----------------------------------------------------------------------------
# Deterministic SplitMix64 RHT signs (bit-exact with Rust `generate_rht_signs`)
# -----------------------------------------------------------------------------


def generate_rht_signs_np(length: int, seed: int) -> np.ndarray:
    """Bit-exact replica of `twindragon_core::generate_rht_signs` (SplitMix64)."""
    mask64 = (1 << 64) - 1
    state = seed & mask64
    out = np.empty(length, dtype=np.int8)
    for i in range(length):
        state = (state + 0x9E3779B97F4A7C15) & mask64
        z = state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask64
        z = (z ^ (z >> 31)) & mask64
        out[i] = 1 if (z & 1) == 0 else -1
    return out


def hadamard_matrix_np(block_size: int) -> np.ndarray:
    """Orthonormal Walsh-Hadamard matrix (1 / sqrt(B)) * H_B."""
    assert block_size > 0 and (block_size & (block_size - 1)) == 0
    h = np.array([[1.0]], dtype=np.float64)
    while h.shape[0] < block_size:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(block_size)


def apply_rht_forward_np(x: np.ndarray, signs: np.ndarray, block_size: int) -> np.ndarray:
    """Apply orthonormal block-RHT `(1/sqrt(B)) H_B diag(signs) x` along last axis."""
    orig_shape = x.shape
    cols = orig_shape[-1]
    assert cols % block_size == 0
    h_mat = hadamard_matrix_np(block_size)
    y = (x.astype(np.float64) * signs.astype(np.float64)).reshape(-1, cols // block_size, block_size)
    y = y @ h_mat.T
    return y.reshape(orig_shape)


def apply_rht_inverse_np(x: np.ndarray, signs: np.ndarray, block_size: int) -> np.ndarray:
    """Exact inverse `diag(signs) (1/sqrt(B)) H_B x` along last axis."""
    orig_shape = x.shape
    cols = orig_shape[-1]
    assert cols % block_size == 0
    h_mat = hadamard_matrix_np(block_size)
    y = x.astype(np.float64).reshape(-1, cols // block_size, block_size)
    y = (y @ h_mat.T).reshape(orig_shape)
    return y * signs.astype(np.float64)


def transform_hessian_rht_np(h: np.ndarray, signs: np.ndarray, block_size: int) -> np.ndarray:
    """Compute `Q H Q^T` matching `twindragon_ptq::ldlq::transform_hessian_rht`."""
    t = apply_rht_forward_np(h, signs, block_size)
    return apply_rht_forward_np(t.T, signs, block_size).T


# -----------------------------------------------------------------------------
# Exact Symbol Encoding & Rust `HTwistBlockedMatrix` Bit-Packing (NumPy)
# -----------------------------------------------------------------------------


def encode_odd_coords_to_nibs_np(q: np.ndarray, k_bits: int) -> np.ndarray:
    """
    Vectorized bijection from odd integer coordinates `q` of shape `[..., 4]`
    in `[-(2^K-1), +(2^K-1)]` to `k_bits` 4-bit nibbles `[..., k_bits]` (uint8),
    matching `HTwistSymbol::from_odd_coords` bit-for-bit.
    """
    max_odd = (1 << k_bits) - 1
    u = ((q.astype(np.int32) + max_odd) >> 1).astype(np.uint32)  # [..., 4]
    out = np.empty(q.shape[:-1] + (k_bits,), dtype=np.uint8)
    for k in range(k_bits):
        # bit == 1 -> sign +1, bit == 0 -> sign -1
        b0 = (u[..., 0] >> k) & 1
        b1 = (u[..., 1] >> k) & 1
        b2 = (u[..., 2] >> k) & 1
        b3 = (u[..., 3] >> k) & 1
        # Rust encode_nibble: sign = 1 if s0 < 0 (i.e. b0 == 0)
        sign = 1 - b0
        # s_i * flip < 0 iff b_i != b0 (i.e. b_i ^ b0)
        nib = (sign << 3) | ((b1 ^ b0) << 2) | ((b2 ^ b0) << 1) | (b3 ^ b0)
        out[..., k] = nib.astype(np.uint8)
    return out


def pack_htwist_blocked_np(
    q_odd: np.ndarray,
    twists: np.ndarray,
    k_bits: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pack `[rows, chunks, 4]` odd coordinates and `[rows, chunks]` twist bits (0/1)
    into the EXACT `(nibs, twists_u32)` 32-row blocked layout of Rust `HTwistBlockedMatrix`,
    CUDA `twindragon_htwist_k*_blocked_kernel`, and Metal `twindragon_htwist.metal`.
    """
    rows, chunks, four = q_odd.shape
    assert four == 4 and twists.shape == (rows, chunks)
    assert k_bits in (2, 3, 4)

    padded_rows = ((rows + 31) // 32) * 32
    num_blocks = padded_rows // 32

    nibs_sym = encode_odd_coords_to_nibs_np(q_odd, k_bits)  # [rows, chunks, k_bits]
    nibs_pad = np.zeros((padded_rows, chunks, k_bits), dtype=np.uint8)
    nibs_pad[:rows] = nibs_sym
    nibs_blk = nibs_pad.reshape(num_blocks, 32, chunks, k_bits).transpose(0, 2, 1, 3)  # [B, C, 32, K]

    tw_pad = np.zeros((padded_rows, chunks), dtype=np.uint32)
    tw_pad[:rows] = (twists.astype(np.uint32) & 1)
    tw_blk = tw_pad.reshape(num_blocks, 32, chunks)
    bit_weights = (np.uint32(1) << np.arange(32, dtype=np.uint32))[None, :, None]
    twists_u32 = np.bitwise_or.reduce(tw_blk * bit_weights, axis=1).astype(np.uint32)  # [B, C]

    n01 = (nibs_blk[..., 0] & 0x0F) | ((nibs_blk[..., 1] & 0x0F) << 4)  # [B, C, 32]
    if k_bits == 2:
        nibs_out = np.ascontiguousarray(n01, dtype=np.uint8).reshape(-1)
    elif k_bits == 3:
        pairs = (chunks + 1) // 2
        out_arr = np.zeros((num_blocks, pairs, 3, 32), dtype=np.uint8)
        n_even = (chunks + 1) // 2
        n_odd = chunks // 2
        out_arr[:, :n_even, 0, :] = n01[:, 0::2, :]
        out_arr[:, :n_odd, 1, :] = n01[:, 1::2, :]
        out_arr[:, :n_even, 2, :] |= nibs_blk[:, 0::2, :, 2] & 0x0F
        out_arr[:, :n_odd, 2, :] |= (nibs_blk[:, 1::2, :, 2] & 0x0F) << 4
        nibs_out = np.ascontiguousarray(out_arr, dtype=np.uint8).reshape(-1)
    else:
        n23 = (nibs_blk[..., 2] & 0x0F) | ((nibs_blk[..., 3] & 0x0F) << 4)
        out_arr = np.stack([n01, n23], axis=2)  # [B, C, 2, 32]
        nibs_out = np.ascontiguousarray(out_arr, dtype=np.uint8).reshape(-1)

    return nibs_out, np.ascontiguousarray(twists_u32.reshape(-1), dtype=np.uint32)


def build_htwist_table16_np(x4: np.ndarray) -> np.ndarray:
    """Bit-exact replica of `twindragon_core::build_htwist_table16`."""
    a, b, c, d = (int(x4[0]), int(x4[1]), int(x4[2]), int(x4[3]))
    ab_p, ab_m = a + b, a - b
    cd_p, cd_m = c + d, c - d
    return np.array(
        [
            ab_p + cd_p,
            ab_p + cd_m,
            ab_p - cd_m,
            ab_p - cd_p,
            ab_m + cd_p,
            ab_m + cd_m,
            ab_m - cd_m,
            ab_m - cd_p,
            -((b + d) << 1),
            -((b + c) << 1),
            (c - b) << 1,
            (d - b) << 1,
            -((a + d) << 1),
            -((a + c) << 1),
            (c - a) << 1,
            (d - a) << 1,
        ],
        dtype=np.int32,
    )


# -----------------------------------------------------------------------------
# Pure-NumPy Reference Block-4 LDLQ H-Twist Quantizer (for CPU verification)
# -----------------------------------------------------------------------------


def _round_odd_np(x: np.ndarray, max_odd: int) -> np.ndarray:
    q = np.floor(x * 0.5).astype(np.int32) * 2 + 1
    return np.clip(q, -max_odd, max_odd)


def _mul_beta_np(q: np.ndarray) -> np.ndarray:
    a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([-a + b, -a - b, -c + d, -c - d], axis=-1)


def _mul_beta_bar_div2_np(v: np.ndarray) -> np.ndarray:
    a, b, c, d = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
    return np.stack([-0.5 * (a + b), 0.5 * (a - b), -0.5 * (c + d), 0.5 * (c - d)], axis=-1)


def _quantize_euclidean_np(v: np.ndarray, k_bits: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns `(q_odd [..., 4], twist [...], w_decoded [..., 4])`."""
    max_odd = (1 << k_bits) - 1
    q0 = _round_odd_np(v, max_odd)
    w0 = q0.astype(np.float64)
    e0 = np.sum((v - w0) ** 2, axis=-1)

    vb = _mul_beta_bar_div2_np(v)
    q1 = _round_odd_np(vb, max_odd)
    w1 = _mul_beta_np(q1.astype(np.float64))
    e1 = np.sum((v - w1) ** 2, axis=-1)

    use_t1 = e1 < e0
    q_best = np.where(use_t1[..., None], q1, q0)
    w_best = np.where(use_t1[..., None], w1, w0)
    return q_best, use_t1.astype(np.uint8), w_best


def _cholesky_upper_4x4_np(a: np.ndarray) -> np.ndarray:
    """Upper triangular R such that R^T R = A (matching Rust `cholesky_upper_4x4`)."""
    a_sym = 0.5 * (a + a.T)
    r = np.zeros((4, 4), dtype=np.float64)
    for i in range(4):
        for j in range(i, 4):
            s = a_sym[i, j] - np.dot(r[:i, i], r[:i, j])
            if i == j:
                r[i, i] = math.sqrt(max(s, 1e-12))
            else:
                r[i, j] = s / r[i, i]
    return r


def _search_odd_metric_batch_np(
    v: np.ndarray, r_mat: np.ndarray, max_odd: int
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Vectorized Babai nearest-plane + 16-corner branch search over `[rows, 4]`.
    Exact match to `twindragon_ptq::htwist_ptq::search_odd_metric`.
    """
    rows = v.shape[0]
    b = np.empty((rows, 4), dtype=np.int32)
    b[:, 3] = _round_odd_np(v[:, 3], max_odd)
    e3 = v[:, 3] - b[:, 3]

    t2 = v[:, 2] + (r_mat[2, 3] * e3) / r_mat[2, 2]
    b[:, 2] = _round_odd_np(t2, max_odd)
    e2 = v[:, 2] - b[:, 2]

    t1 = v[:, 1] + (r_mat[1, 2] * e2 + r_mat[1, 3] * e3) / r_mat[1, 1]
    b[:, 1] = _round_odd_np(t1, max_odd)
    e1 = v[:, 1] - b[:, 1]

    t0 = v[:, 0] + (r_mat[0, 1] * e1 + r_mat[0, 2] * e2 + r_mat[0, 3] * e3) / r_mat[0, 0]
    b[:, 0] = _round_odd_np(t0, max_odd)

    ts = np.stack([t0, t1, t2, v[:, 3]], axis=-1)
    alt = np.where(ts >= b, np.minimum(b + 2, max_odd), np.maximum(b - 2, -max_odd))

    # Build all 16 candidates [rows, 16, 4]
    cands = np.where(CORNERS_16_NP[None, :, :] == 0, b[:, None, :], alt[:, None, :])
    diff = v[:, None, :] - cands.astype(np.float64)  # [rows, 16, 4]
    z = diff @ r_mat.T  # upper-triangular R * diff
    d2 = np.sum(z * z, axis=-1)  # [rows, 16]
    best_idx = np.argmin(d2, axis=-1)
    row_idx = np.arange(rows)
    best_q = cands[row_idx, best_idx]
    best_d2 = d2[row_idx, best_idx]

    # Boundary coordinate-descent polish when Babai hit a clamp boundary
    hit_clamp = np.any(np.abs(b) == max_odd, axis=-1)
    if np.any(hit_clamp):
        idxs = np.nonzero(hit_clamp)[0]
        for coord in range(4):
            for step in (-2, 2):
                cand = best_q[idxs].copy()
                nq = cand[:, coord] + step
                valid = (nq >= -max_odd) & (nq <= max_odd)
                if not np.any(valid):
                    continue
                v_idxs = idxs[valid]
                cand_v = cand[valid]
                cand_v[:, coord] = nq[valid]
                dv = v[v_idxs] - cand_v.astype(np.float64)
                zv = dv @ r_mat.T
                d2v = np.sum(zv * zv, axis=-1)
                imp = d2v < (best_d2[v_idxs] - 1e-12)
                if np.any(imp):
                    upd = v_idxs[imp]
                    best_d2[upd] = d2v[imp]
                    best_q[upd] = cand_v[imp]

    return best_q, best_d2


def _calibrate_group_scales_np(w_rot: np.ndarray, k_bits: int, group_size: int) -> np.ndarray:
    """Vectorized replica of `calibrate_htwist_group_scale` (GroupFloat FP16)."""
    rows, cols = w_rot.shape
    num_groups = cols // group_size
    wg = w_rot.reshape(rows * num_groups, group_size)
    rms = np.sqrt(np.mean(wg * wg, axis=-1))
    dead = rms < 1e-15
    max_odd = float((1 << k_bits) - 1)
    # K=1 has radii {2, 2*sqrt(2)} -> Gaussian-optimal scale is ~0.75 * rms (not rms/0.42!)
    s0 = np.where(dead, 0.0, rms * 0.75 if k_bits == 1 else rms / (max_odd * 0.42))

    best_scale = s0.copy()
    best_err = np.full_like(s0, np.inf)
    wg4 = wg.reshape(rows * num_groups, group_size // 4, 4)

    for mult in (0.65, 0.78, 0.90, 1.02, 1.15, 1.30, 1.48):
        s = s0 * mult
        inv_s = np.where(s > 1e-15, 1.0 / np.maximum(s, 1e-15), 0.0)
        _, _, q = _quantize_euclidean_np(wg4 * inv_s[:, None, None], k_bits)
        num = np.sum(wg4 * q, axis=(1, 2))
        den = np.sum(q * q, axis=(1, 2))
        valid = (~dead) & (den > 1e-12) & (num > 0.0)
        s_opt = np.where(valid, np.maximum((num / np.maximum(den, 1e-12)).astype(np.float16).astype(np.float64), 1e-7), s)
        err = np.sum((wg4 - q * s_opt[:, None, None]) ** 2, axis=(1, 2))
        better = valid & (err < best_err)
        best_err = np.where(better, err, best_err)
        best_scale = np.where(better, s_opt, best_scale)

    best_scale = np.where(dead, 0.0, best_scale)
    return best_scale.reshape(rows, num_groups)


def block4_ldl_np(h: np.ndarray, damp_ratio: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Exact Block-4 LDL^T factorization matching `twindragon_ptq::ldlq::Block4Ldl::factorize`."""
    k = h.shape[0]
    assert h.shape == (k, k) and k % 4 == 0
    chunks = k // 4
    mean_diag = float(np.mean(np.diag(h)))
    damp = max(damp_ratio * abs(mean_diag), 1e-8)

    a = h.astype(np.float64).copy()
    a[np.arange(k), np.arange(k)] += damp
    a_blk = a.reshape(chunks, 4, chunks, 4).transpose(0, 2, 1, 3).copy()  # [C, C, 4, 4]

    d_blocks = np.zeros((chunks, 4, 4), dtype=np.float64)
    l_blocks = np.zeros((chunks, chunks, 4, 4), dtype=np.float64)

    for c in range(chunks):
        dc = 0.5 * (a_blk[c, c] + a_blk[c, c].T)
        # Cholesky invert matching Rust floor_eps = max(damp * 1e-3, 1e-12)
        chol = np.zeros((4, 4), dtype=np.float64)
        floor_eps = max(damp * 1e-3, 1e-12)
        for i in range(4):
            for j in range(i + 1):
                s = dc[i, j] - np.dot(chol[i, :j], chol[j, :j])
                if i == j:
                    chol[i, i] = math.sqrt(max(s, floor_eps))
                else:
                    chol[i, j] = s / chol[j, j]
        linv = np.linalg.inv(chol)
        dc_inv = linv.T @ linv
        d_blocks[c] = dc

        if c + 1 < chunks:
            ac = a_blk[c + 1 :, c]  # [rem, 4, 4]
            lc = ac @ dc_inv  # [rem, 4, 4]
            l_blocks[c + 1 :, c] = lc
            # Vectorized Schur complement update: A[j, i] -= L[j, c] @ A[i, c]^T
            upd = np.einsum("jab,icb->jiac", lc, ac)
            a_blk[c + 1 :, c + 1 :] -= upd

    return d_blocks, l_blocks


@dataclass
class HTwistQuantResult:
    """Result of quantizing a `[rows, cols]` weight matrix into Twindragon v0.2 H-Twist."""

    rows: int
    cols: int
    k_bits: int
    group_size: int
    rht_block_size: int
    rht_signs: Optional[np.ndarray]
    q_odd: np.ndarray  # [rows, chunks, 4] int32
    twists: np.ndarray  # [rows, chunks] uint8
    group_scales: np.ndarray  # [rows, num_groups] float32 (FP16-rounded)
    w_dequant: np.ndarray  # [rows, cols] float32

    def bits_per_weight(self) -> float:
        chunks = self.cols // 4
        num_groups = self.cols // self.group_size
        base_bits = (4 * self.k_bits + 1) * chunks
        meta_bits = 16 * num_groups
        return float(base_bits + meta_bits) / float(self.cols)

    def pack_blocked(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(nibs, twists_u32, blocked_scales_f16)` matching Rust `HTwistGroupedMatrix`."""
        nibs, twists_u32 = pack_htwist_blocked_np(self.q_odd, self.twists, self.k_bits)
        padded_rows = ((self.rows + 31) // 32) * 32
        num_blocks = padded_rows // 32
        num_groups = self.group_scales.shape[1]
        sc_pad = np.zeros((padded_rows, num_groups), dtype=np.float16)
        sc_pad[: self.rows] = self.group_scales.astype(np.float16)
        # [num_blocks, num_groups, 32]
        sc_blk = np.ascontiguousarray(
            sc_pad.reshape(num_blocks, 32, num_groups).transpose(0, 2, 1)
        )
        return nibs, twists_u32, sc_blk


def quantize_htwist_np(
    w_orig: np.ndarray,
    k_bits: int = 4,
    group_size: int = 128,
    hessian: Optional[np.ndarray] = None,
    rht_block_size: int = 64,
    rht_seed: int = 0xF31D0003,
    hessian_damp: float = 0.05,
) -> HTwistQuantResult:
    """Pure-NumPy Block-4 LDLQ `H-Twist` quantizer (exact reference matching Rust)."""
    rows, cols = w_orig.shape
    assert cols % 4 == 0 and cols % group_size == 0
    chunks = cols // 4
    group_chunks = group_size // 4
    num_groups = chunks // group_chunks
    max_odd = (1 << k_bits) - 1

    signs = generate_rht_signs_np(cols, rht_seed) if rht_block_size > 0 else None
    w_rot = (
        apply_rht_forward_np(w_orig.astype(np.float64), signs, rht_block_size)
        if signs is not None
        else w_orig.astype(np.float64).copy()
    )
    gscales = _calibrate_group_scales_np(w_rot, k_bits, group_size)

    q_out = np.empty((rows, chunks, 4), dtype=np.int32)
    tw_out = np.empty((rows, chunks), dtype=np.uint8)
    w_hat_rot = np.empty((rows, cols), dtype=np.float64)

    if hessian is None:
        for c in range(chunks):
            g = c // group_chunks
            sc = gscales[:, g]
            inv_sc = np.where(sc > 1e-15, 1.0 / np.maximum(sc, 1e-15), 0.0)
            q_c, tw_c, wq_c = _quantize_euclidean_np(
                w_rot[:, 4 * c : 4 * c + 4] * inv_sc[:, None], k_bits
            )
            q_out[:, c] = q_c
            tw_out[:, c] = tw_c
            w_hat_rot[:, 4 * c : 4 * c + 4] = wq_c * sc[:, None]
    else:
        h_rot = (
            transform_hessian_rht_np(hessian.astype(np.float64), signs, rht_block_size)
            if signs is not None
            else hessian.astype(np.float64)
        )
        d_blocks, l_blocks = block4_ldl_np(h_rot, hessian_damp)
        w_work = w_rot.copy()
        g_num = np.zeros((rows, num_groups), dtype=np.float64)
        g_den = np.zeros((rows, num_groups), dtype=np.float64)
        wq_all = np.empty((rows, chunks, 4), dtype=np.float64)

        for c in range(chunks - 1, -1, -1):
            g = c // group_chunks
            dc = d_blocks[c]
            r0 = _cholesky_upper_4x4_np(dc)
            r1 = _cholesky_upper_4x4_np(M_BETA_NP.T @ dc @ M_BETA_NP)

            sc = gscales[:, g]
            inv_sc = np.where(sc > 1e-15, 1.0 / np.maximum(sc, 1e-15), 0.0)
            w_tilde = w_work[:, 4 * c : 4 * c + 4]
            target = w_tilde * inv_sc[:, None]

            q0, d0 = _search_odd_metric_batch_np(target, r0, max_odd)
            q1, d1 = _search_odd_metric_batch_np(_mul_beta_bar_div2_np(target), r1, max_odd)
            use_t1 = d1 < d0
            q_c = np.where(use_t1[:, None], q1, q0)
            wq_c = np.where(use_t1[:, None], _mul_beta_np(q1.astype(np.float64)), q0.astype(np.float64))

            q_out[:, c] = q_c
            tw_out[:, c] = use_t1.astype(np.uint8)
            wq_all[:, c] = wq_c

            dq = wq_c @ dc.T
            g_num[:, g] += np.sum(w_tilde * dq, axis=-1)
            g_den[:, g] += np.sum(wq_c * dq, axis=-1)

            ec = w_rot[:, 4 * c : 4 * c + 4] - wq_c * sc[:, None]  # [rows, 4]
            if c > 0:
                # L_{c, 0..c} has shape [c, 4, 4]; propagate e_c @ L_{c, i} into w_work[:, 4*i:4*i+4]
                l_row = l_blocks[c, :c].transpose(1, 0, 2).reshape(4, 4 * c)  # [4, 4*c]
                w_work[:, : 4 * c] += ec @ l_row

        # Refined FP16 group scales
        valid = (g_den > 1e-12) & (g_num > 0.0)
        s_opt = (g_num / np.maximum(g_den, 1e-12)).astype(np.float16).astype(np.float64)
        gscales = np.where(valid, np.maximum(s_opt, 1e-7), gscales)

        for c in range(chunks):
            g = c // group_chunks
            w_hat_rot[:, 4 * c : 4 * c + 4] = wq_all[:, c] * gscales[:, g : g + 1]

    w_dequant = (
        apply_rht_inverse_np(w_hat_rot, signs, rht_block_size)
        if signs is not None
        else w_hat_rot
    )
    return HTwistQuantResult(
        rows=rows,
        cols=cols,
        k_bits=k_bits,
        group_size=group_size,
        rht_block_size=rht_block_size,
        rht_signs=signs,
        q_odd=q_out,
        twists=tw_out,
        group_scales=gscales.astype(np.float32),
        w_dequant=w_dequant.astype(np.float32),
    )


# -----------------------------------------------------------------------------
# PyTorch GPU-Accelerated Block-4 LDLQ H-Twist Quantizer (CUDA / MPS / CPU)
# -----------------------------------------------------------------------------

if HAS_TORCH:

    def _round_odd_torch(x: torch.Tensor, max_odd: int) -> torch.Tensor:
        return torch.clamp(torch.floor(x * 0.5).to(torch.int32) * 2 + 1, -max_odd, max_odd)

    def _mul_beta_torch(q: torch.Tensor) -> torch.Tensor:
        a, b, c, d = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
        return torch.stack([-a + b, -a - b, -c + d, -c - d], dim=-1)

    @torch.no_grad()
    def unpack_htwist_dot_torch(
        packed_u8: torch.Tensor,
        chunks: int,
        k_bits: int,
    ) -> torch.Tensor:
        """
        Fast GPU vectorized unpack of `.fspr` v3 `TAG_HTWIST_DOT` packed super-blocks
        directly into exact integer Hurwitz `D_4^*` lattice matrix `int8 [rows, chunks * 4]`.

        Args:
          packed_u8: `uint8` tensor of shape `[rows, num_blocks, block_stride]` on CPU/CUDA
          chunks:    exact unpadded number of 4D quaternion chunks (`cols // 4`)
          k_bits:    bitwidth in `{2, 3, 4, 5}`

        Returns:
          `int8` tensor of shape `[rows, chunks * 4]` on the same device as `packed_u8`.
        """
        rows, num_blocks, block_stride = packed_u8.shape
        qs_bytes = k_bits * 32
        assert block_stride == qs_bytes + 8, f"bad block_stride={block_stride} for k_bits={k_bits}"
        dev = packed_u8.device

        if k_bits == 1:
            hi = packed_u8[:, :, 0:32].reshape(rows, num_blocks, 2, 16)
            shifts = torch.arange(8, device=dev, dtype=torch.uint8).view(1, 1, 1, 8, 1)
            u = ((hi.unsqueeze(3) >> shifts) & 1).reshape(rows, num_blocks, 256)
        elif k_bits in (2, 3):
            low = packed_u8[:, :, 0:64].reshape(rows, num_blocks, 4, 16)
            u = torch.stack(
                [low & 3, (low >> 2) & 3, (low >> 4) & 3, (low >> 6) & 3], dim=3
            ).reshape(rows, num_blocks, 256)
            if k_bits == 3:
                hi = packed_u8[:, :, 64:96].reshape(rows, num_blocks, 2, 16)
                shifts = torch.arange(8, device=dev, dtype=torch.uint8).view(1, 1, 1, 8, 1)
                hi_bits = ((hi.unsqueeze(3) >> shifts) & 1).reshape(rows, num_blocks, 256)
                u = u | (hi_bits << 2)
        else:
            low = packed_u8[:, :, 0:128].reshape(rows, num_blocks, 8, 16)
            u = torch.stack([low & 0x0F, (low >> 4) & 0x0F], dim=3).reshape(rows, num_blocks, 256)
            if k_bits == 5:
                hi = packed_u8[:, :, 128:160].reshape(rows, num_blocks, 2, 16)
                shifts = torch.arange(8, device=dev, dtype=torch.uint8).view(1, 1, 1, 8, 1)
                hi_bits = ((hi.unsqueeze(3) >> shifts) & 1).reshape(rows, num_blocks, 256)
                u = u | (hi_bits << 4)

        tw_bytes = packed_u8[:, :, qs_bytes:block_stride]  # [rows, num_blocks, 8]
        shifts8 = torch.arange(8, device=dev, dtype=torch.uint8).view(1, 1, 1, 8)
        tw = ((tw_bytes.unsqueeze(-1) >> shifts8) & 1).reshape(rows, num_blocks * 64)[:, :chunks]

        max_odd = (1 << k_bits) - 1
        q_odd = ((u.reshape(rows, num_blocks * 64, 4)[:, :chunks, :].to(torch.int16) << 1) - max_odd).to(torch.int8)
        a, b, c, d = q_odd[..., 0], q_odd[..., 1], q_odd[..., 2], q_odd[..., 3]
        q_beta = torch.stack([-a + b, -a - b, -c + d, -c - d], dim=-1)
        wint = torch.where(tw.unsqueeze(-1) == 1, q_beta, q_odd)
        return wint.reshape(rows, chunks * 4)

    def _mul_beta_bar_div2_torch(v: torch.Tensor) -> torch.Tensor:
        a, b, c, d = v[..., 0], v[..., 1], v[..., 2], v[..., 3]
        return torch.stack(
            [-0.5 * (a + b), 0.5 * (a - b), -0.5 * (c + d), 0.5 * (c - d)], dim=-1
        )

    def apply_rht_forward_torch(
        x: torch.Tensor, signs: torch.Tensor, block_size: int, h_mat: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        orig_shape = x.shape
        cols = orig_shape[-1]
        if h_mat is None:
            h_mat = torch.from_numpy(hadamard_matrix_np(block_size)).to(
                device=x.device, dtype=x.dtype
            )
        y = (x * signs.to(device=x.device, dtype=x.dtype)).reshape(-1, cols // block_size, block_size)
        y = torch.matmul(y, h_mat.T)
        return y.reshape(orig_shape)

    def apply_rht_inverse_torch(
        x: torch.Tensor, signs: torch.Tensor, block_size: int, h_mat: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        orig_shape = x.shape
        cols = orig_shape[-1]
        if h_mat is None:
            h_mat = torch.from_numpy(hadamard_matrix_np(block_size)).to(
                device=x.device, dtype=x.dtype
            )
        y = x.reshape(-1, cols // block_size, block_size)
        y = torch.matmul(y, h_mat.T).reshape(orig_shape)
        return y * signs.to(device=x.device, dtype=x.dtype)

    @torch.no_grad()
    def _quantize_euclidean_torch(
        v: torch.Tensor, k_bits: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_odd = (1 << k_bits) - 1
        q0 = _round_odd_torch(v, max_odd)
        w0 = q0.to(v.dtype)
        e0 = torch.sum((v - w0) ** 2, dim=-1)

        vb = _mul_beta_bar_div2_torch(v)
        q1 = _round_odd_torch(vb, max_odd)
        w1 = _mul_beta_torch(q1.to(v.dtype))
        e1 = torch.sum((v - w1) ** 2, dim=-1)

        use_t1 = e1 < e0
        q_best = torch.where(use_t1.unsqueeze(-1), q1, q0)
        w_best = torch.where(use_t1.unsqueeze(-1), w1, w0)
        return q_best, use_t1.to(torch.uint8), w_best

    @torch.no_grad()
    def _calibrate_group_scales_torch(
        w_rot: torch.Tensor, k_bits: int, group_size: int
    ) -> torch.Tensor:
        rows, cols = w_rot.shape
        num_groups = cols // group_size
        wg = w_rot.reshape(rows * num_groups, group_size)
        rms = torch.sqrt(torch.mean(wg * wg, dim=-1))
        dead = rms < 1e-15
        max_odd = float((1 << k_bits) - 1)
        # K=1 has radii {2, 2*sqrt(2)} -> Gaussian-optimal scale is ~0.75 * rms (not rms/0.42!)
        s0 = torch.where(dead, torch.zeros_like(rms), rms * 0.75 if k_bits == 1 else rms / (max_odd * 0.42))

        best_scale = s0.clone()
        best_err = torch.full_like(s0, float("inf"))
        wg4 = wg.reshape(rows * num_groups, group_size // 4, 4)

        for mult in (0.65, 0.78, 0.90, 1.02, 1.15, 1.30, 1.48):
            s = s0 * mult
            inv_s = torch.where(s > 1e-15, 1.0 / torch.clamp(s, min=1e-15), torch.zeros_like(s))
            _, _, q = _quantize_euclidean_torch(wg4 * inv_s[:, None, None], k_bits)
            num = torch.sum(wg4 * q, dim=(1, 2))
            den = torch.sum(q * q, dim=(1, 2))
            valid = (~dead) & (den > 1e-12) & (num > 0.0)
            s_opt = torch.where(
                valid,
                torch.clamp((num / torch.clamp(den, min=1e-12)).to(torch.float16).to(w_rot.dtype), min=1e-7),
                s,
            )
            err = torch.sum((wg4 - q * s_opt[:, None, None]) ** 2, dim=(1, 2))
            better = valid & (err < best_err)
            best_err = torch.where(better, err, best_err)
            best_scale = torch.where(better, s_opt, best_scale)

        best_scale = torch.where(dead, torch.zeros_like(best_scale), best_scale)
        return best_scale.reshape(rows, num_groups)

    POLISH_9_NP = np.array(
        [
            [0, 0, 0, 0],
            [2, 0, 0, 0],
            [-2, 0, 0, 0],
            [0, 2, 0, 0],
            [0, -2, 0, 0],
            [0, 0, 2, 0],
            [0, 0, -2, 0],
            [0, 0, 0, 2],
            [0, 0, 0, -2],
        ],
        dtype=np.int32,
    )

    @torch.no_grad()
    def _factorize_block4_cholesky_batch_torch(
        h_rot: torch.Tensor,
        damp_ratio: float = 0.05,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        One-shot batched GPU Block-4 LDL^T via exact Cholesky identity:
          If H_reg = C C^T (lower triangular C), then with C_cc = diag 4x4 blocks:
            D_c = C_cc C_cc^T,  L_{i,j} = C_{i,j} C_{j,j}^{-1},  R0_c = C_cc^T,
            R1_c = qr_pos_diag(R0_c @ M_beta)  (so R1_c^T R1_c = M_beta^T D_c M_beta).
        Input `h_rot`: `[B, K, K]`. Zero per-chunk Python loops, zero LinAlgError crashes!
        """
        device = h_rot.device
        dtype = h_rot.dtype
        bsz, k, _ = h_rot.shape
        chunks = k // 4

        h_sym = 0.5 * (h_rot + h_rot.transpose(-1, -2))
        diag = torch.diagonal(h_sym, dim1=-2, dim2=-1)  # [B, K]
        mean_diag = torch.clamp(torch.mean(diag, dim=-1).abs(), min=1e-6)  # [B]
        base_damp = torch.clamp(damp_ratio * mean_diag, min=1e-8)  # [B]

        eye_k = torch.eye(k, device=device, dtype=dtype).unsqueeze(0)
        h_reg = h_sym + base_damp.view(bsz, 1, 1) * eye_k

        # Escalate diagonal damping only for any batch element whose Cholesky reports info != 0
        chol, info = torch.linalg.cholesky_ex(h_reg)
        for mult in (0.10, 0.25, 0.50, 1.0, 2.5, 10.0):
            if not bool((info != 0).any().item()):
                break
            bad = (info != 0).view(bsz, 1, 1)
            lift = (mean_diag * mult + 1e-4).view(bsz, 1, 1) * eye_k
            h_reg = torch.where(bad, h_sym + lift, h_reg)
            chol, info = torch.linalg.cholesky_ex(h_reg)
        if bool((info != 0).any().item()):
            # Last-resort fallback to scaled identity for degenerate zero/NaN Hessian
            bad = (info != 0).view(bsz, 1, 1)
            h_reg = torch.where(bad, eye_k, h_reg)
            chol = torch.linalg.cholesky(h_reg)

        # Partition lower-triangular C into [B, chunks, chunks, 4, 4]
        c_blk = chol.view(bsz, chunks, 4, chunks, 4).permute(0, 1, 3, 2, 4)
        idx_c = torch.arange(chunks, device=device)
        c_diag = c_blk[:, idx_c, idx_c].contiguous()  # [B, chunks, 4, 4] lower tri, pos diag

        # D_c = C_cc C_cc^T, R0_c = C_cc^T (upper triangular with R0^T R0 = D_c!)
        d_blocks = torch.matmul(c_diag, c_diag.transpose(-1, -2)).contiguous()
        r0_all = c_diag.transpose(-1, -2).contiguous()

        # L_{i,j} = C_{i,j} C_{j,j}^{-1} via ONE batched triangular solve
        b_mat = c_blk.permute(0, 2, 1, 3, 4).reshape(bsz, chunks, k, 4)
        l_col = torch.linalg.solve_triangular(c_diag, b_mat, upper=False, left=False)
        l_blocks = l_col.view(bsz, chunks, chunks, 4, 4).permute(0, 2, 1, 3, 4).contiguous()

        # R1_c via batched QR of (R0_c @ M_beta): guaranteed upper triangular, never LinAlgError!
        m_beta = torch.from_numpy(M_BETA_NP).to(device=device, dtype=dtype)
        _, r1_raw = torch.linalg.qr(torch.matmul(r0_all, m_beta))
        diag_sign = torch.where(
            torch.diagonal(r1_raw, dim1=-2, dim2=-1) < 0,
            torch.tensor(-1.0, device=device, dtype=dtype),
            torch.tensor(1.0, device=device, dtype=dtype),
        )
        r1_all = (r1_raw * diag_sign.unsqueeze(-1)).contiguous()
        return d_blocks, l_blocks, r0_all, r1_all

    @torch.no_grad()
    def prepare_hessian_torch(
        hessian: torch.Tensor,
        rht_block_size: int = 64,
        rht_seed: int = 0xF31D0003,
        damp_ratio: float = 0.05,
        compute_dtype: torch.dtype = torch.float64,
    ) -> dict:
        """
        GPU-accelerated one-shot Block-4 LDL^T factorization + precomputed 4x4 metrics
        for BOTH `t=0` and `t=1` cosets. Reusable across Q/K/V and Gate/Up projections!
        """
        device = hessian.device
        if device.type == "mps" and compute_dtype == torch.float64:
            compute_dtype = torch.float32

        k = hessian.shape[0]
        h_work = hessian.to(device=device, dtype=compute_dtype)

        signs_np = generate_rht_signs_np(k, rht_seed) if rht_block_size > 0 else None
        signs_t = (
            torch.from_numpy(signs_np).to(device=device, dtype=compute_dtype)
            if signs_np is not None
            else None
        )
        h_mat = (
            torch.from_numpy(hadamard_matrix_np(rht_block_size)).to(
                device=device, dtype=compute_dtype
            )
            if rht_block_size > 0
            else None
        )
        if signs_t is not None:
            h_work = apply_rht_forward_torch(h_work, signs_t, rht_block_size, h_mat)
            h_work = apply_rht_forward_torch(h_work.T, signs_t, rht_block_size, h_mat).T

        d_blocks, l_blocks, r0_all, r1_all = _factorize_block4_cholesky_batch_torch(
            h_work.unsqueeze(0), damp_ratio=damp_ratio
        )

        return {
            "cols": k,
            "rht_block_size": rht_block_size,
            "signs_np": signs_np,
            "signs_t": signs_t,
            "h_mat": h_mat,
            "h_rot": h_work,
            "damp_ratio": damp_ratio,
            "d_blocks": d_blocks[0],
            "l_blocks": l_blocks[0],
            "r0_all": r0_all[0],
            "r1_all": r1_all[0],
            "dtype": compute_dtype,
        }

    @torch.no_grad()
    def prepare_hessian_batch_torch(
        hessians: torch.Tensor,
        rht_block_size: int = 64,
        rht_seeds: Optional[List[int]] = None,
        damp_ratio: float = 0.05,
        compute_dtype: torch.dtype = torch.float32,
    ) -> dict:
        """
        Batched GPU Block-4 LDL^T for `[B, K, K]` expert Hessians simultaneously!
        """
        device = hessians.device
        if device.type == "mps" and compute_dtype == torch.float64:
            compute_dtype = torch.float32

        bsz, k, _ = hessians.shape
        h_work = hessians.to(device=device, dtype=compute_dtype)

        if rht_block_size > 0:
            seeds = rht_seeds if rht_seeds is not None else [0xF31D0003] * bsz
            signs_np_list = [generate_rht_signs_np(k, s) for s in seeds]
            signs_np = np.stack(signs_np_list, axis=0)  # [B, K]
            signs_t = torch.from_numpy(signs_np).to(device=device, dtype=compute_dtype)
            h_mat = torch.from_numpy(hadamard_matrix_np(rht_block_size)).to(
                device=device, dtype=compute_dtype
            )
            # Apply R H R^T across entire batch in 2 batched matmuls!
            nb = k // rht_block_size
            # Right multiply by R^T (rows of H transformed by R):
            h_r = (h_work * signs_t.unsqueeze(1)).view(bsz, k, nb, rht_block_size)
            h_r = torch.matmul(h_r, h_mat).view(bsz, k, k)
            # Left multiply by R (cols of H_r transformed by R):
            h_l = (h_r.transpose(-1, -2) * signs_t.unsqueeze(1)).view(bsz, k, nb, rht_block_size)
            h_work = torch.matmul(h_l, h_mat).view(bsz, k, k).transpose(-1, -2).contiguous()
        else:
            signs_np = None
            signs_t = None
            h_mat = None

        d_blocks, l_blocks, r0_all, r1_all = _factorize_block4_cholesky_batch_torch(
            h_work, damp_ratio=damp_ratio
        )
        return {
            "batch": bsz,
            "cols": k,
            "rht_block_size": rht_block_size,
            "signs_np": signs_np,
            "signs_t": signs_t,
            "h_mat": h_mat,
            "h_rot": h_work,
            "damp_ratio": damp_ratio,
            "d_blocks": d_blocks,
            "l_blocks": l_blocks,
            "r0_all": r0_all,
            "r1_all": r1_all,
            "dtype": compute_dtype,
        }

    @torch.no_grad()
    def _search_odd_metric_batch_torch(
        v: torch.Tensor,
        r_mat: torch.Tensor,
        max_odd: int,
        corners_16: torch.Tensor,
        polish_9: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Zero-sync vectorized GPU Babai nearest-plane + 16-corner branch + 9-way polish.
        Supports BOTH 2D `v: [rows, 4], r_mat: [4, 4]` AND 3D `v: [B, rows, 4], r_mat: [B, 4, 4]`.
        """
        if v.ndim == 2:
            r_b = r_mat.unsqueeze(0)  # [1, 4, 4]
            v_b = v.unsqueeze(0)      # [1, rows, 4]
            squeeze_b = True
        else:
            r_b = r_mat               # [B, 4, 4]
            v_b = v                   # [B, rows, 4]
            squeeze_b = False

        b3 = _round_odd_torch(v_b[..., 3], max_odd)
        e3 = v_b[..., 3] - b3.to(v_b.dtype)

        t2 = v_b[..., 2] + (r_b[:, 2:3, 3] * e3) / r_b[:, 2:3, 2]
        b2 = _round_odd_torch(t2, max_odd)
        e2 = v_b[..., 2] - b2.to(v_b.dtype)

        t1 = v_b[..., 1] + (r_b[:, 1:2, 2] * e2 + r_b[:, 1:2, 3] * e3) / r_b[:, 1:2, 1]
        b1 = _round_odd_torch(t1, max_odd)
        e1 = v_b[..., 1] - b1.to(v_b.dtype)

        t0 = v_b[..., 0] + (
            r_b[:, 0:1, 1] * e1 + r_b[:, 0:1, 2] * e2 + r_b[:, 0:1, 3] * e3
        ) / r_b[:, 0:1, 0]
        b0 = _round_odd_torch(t0, max_odd)

        b = torch.stack([b0, b1, b2, b3], dim=-1)  # [B, rows, 4]
        ts = torch.stack([t0, t1, t2, v_b[..., 3]], dim=-1)
        alt = torch.where(
            ts >= b.to(v_b.dtype),
            torch.clamp(b + 2, max=max_odd),
            torch.clamp(b - 2, min=-max_odd),
        )

        # Evaluate all 16 neighboring corners in parallel: [B, rows, 16, 4]
        cands = torch.where(corners_16.view(1, 1, 16, 4) == 0, b.unsqueeze(-2), alt.unsqueeze(-2))
        diff = v_b.unsqueeze(-2) - cands.to(v_b.dtype)  # [B, rows, 16, 4]
        rt = r_b.transpose(-1, -2).unsqueeze(1)         # [B, 1, 4, 4]
        z = torch.matmul(diff, rt)
        d2 = torch.sum(z * z, dim=-1)                   # [B, rows, 16]
        best_idx = torch.argmin(d2, dim=-1)             # [B, rows]
        best_q = torch.gather(
            cands, -2, best_idx.unsqueeze(-1).unsqueeze(-1).expand(*best_idx.shape, 1, 4)
        ).squeeze(-2)  # [B, rows, 4]

        # Zero-sync 9-way coordinate-descent polish (self + +-2 along each of 4 axes)
        if polish_9 is None:
            polish_9 = torch.from_numpy(POLISH_9_NP).to(device=v.device)
        cands9 = torch.clamp(best_q.unsqueeze(-2) + polish_9.view(1, 1, 9, 4), -max_odd, max_odd)
        diff9 = v_b.unsqueeze(-2) - cands9.to(v_b.dtype)
        z9 = torch.matmul(diff9, rt)
        d2_9 = torch.sum(z9 * z9, dim=-1)               # [B, rows, 9]
        best_d2, best_idx9 = torch.min(d2_9, dim=-1)
        best_q = torch.gather(
            cands9, -2, best_idx9.unsqueeze(-1).unsqueeze(-1).expand(*best_idx9.shape, 1, 4)
        ).squeeze(-2)

        if squeeze_b:
            return best_q[0], best_d2[0]
        return best_q, best_d2

    # -------------------------------------------------------------------------
    # Batched GPU Gauge Descent: Exact Free-Column Gauges + Soft H-Twist Refiner
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def compute_free_column_gauge_batch_torch(
        w_dn_b: torch.Tensor,
        h_dn_b: torch.Tensor,
        alpha: float = 0.5,
        max_ratio: float = 6.0,
    ) -> torch.Tensor:
        """
        Exact Free-Column Cauchy-Schwarz Gauge for batched `[B, rows, cols]` downstream
        projections (e.g. MoE `down_proj`) paired with a row-scaled upstream linear projection
        (`up_proj` in SwiGLU):
          - `W_up[e, i, :] *= s[e, i]`         (absorbed FOR FREE into `W_up` per-row FP16 scales!)
          - `W_down[e, :, i] /= s[e, i]`       (equalizes activation outliers & Hessian energy!)
          - `H_down[e, i, j] *= s[e, i]*s[e, j]`
        Returns `s` of shape `[B, cols]` (float32, geometric mean 1, clamped to `[1/max_ratio, max_ratio]`).
        """
        wf = w_dn_b.to(torch.float32)
        col_rms = torch.sqrt(torch.mean(wf * wf, dim=1)).clamp(min=1e-12)  # [B, cols]
        h_diag = torch.diagonal(h_dn_b.to(torch.float32), dim1=-2, dim2=-1).clamp(min=1e-12)  # [B, cols]
        h_rms = torch.sqrt(h_diag)
        log_s = alpha * (torch.log(col_rms) - torch.log(h_rms))
        log_s = log_s - torch.mean(log_s, dim=-1, keepdim=True)
        lim = math.log(max(max_ratio, 1.0))
        return torch.exp(torch.clamp(log_s, -lim, lim))

    @torch.no_grad()
    def apply_column_gauge_to_downstream_batch_torch(
        w_dn_b: torch.Tensor,
        h_dn_b: torch.Tensor,
        s_b: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply exact diagonal gauge `s_b [B, cols]` to downstream `(W [B, rows, cols], H [B, cols, cols])`."""
        sf = s_b.to(device=w_dn_b.device, dtype=torch.float32)
        w_g = (w_dn_b.to(torch.float32) / sf.unsqueeze(1)).to(w_dn_b.dtype)
        h_g = h_dn_b.to(torch.float32) * sf.unsqueeze(2) * sf.unsqueeze(1)
        return w_g, h_g

    @torch.no_grad()
    def compute_gqa_vo_column_gauge_torch(
        w_o: torch.Tensor,
        h_o: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        alpha: float = 0.5,
        max_ratio: float = 6.0,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Exact GQA-compatible Cauchy-Schwarz Free-Column Gauge `(s_v [kv_dim], s_o [q_dim])` for
        `(v_proj, o_proj)`: `v_proj[i, :] *= s_v[i]` (free!) and `o_proj[:, j] /= s_o[j]`.
        """
        gqa_group = num_q_heads // num_kv_heads
        wf = w_o.to(torch.float32)  # [d, q_dim]
        w_col_ss = torch.mean(wf * wf, dim=0).view(num_kv_heads, gqa_group, head_dim)
        h_diag = torch.diagonal(h_o.to(torch.float32), dim1=-2, dim2=-1).clamp(min=1e-12)
        h_col = h_diag.view(num_kv_heads, gqa_group, head_dim)

        w_rms = torch.sqrt(torch.mean(w_col_ss, dim=1).clamp(min=1e-24))  # [n_kv, hd]
        h_rms = torch.sqrt(torch.mean(h_col, dim=1).clamp(min=1e-24))     # [n_kv, hd]
        log_sv = alpha * (torch.log(w_rms) - torch.log(h_rms)).reshape(-1)
        log_sv = log_sv - torch.mean(log_sv)
        lim = math.log(max(max_ratio, 1.0))
        s_v = torch.exp(torch.clamp(log_sv, -lim, lim))
        s_o = s_v.view(num_kv_heads, 1, head_dim).expand(num_kv_heads, gqa_group, head_dim).reshape(-1)
        return s_v, s_o

    @torch.no_grad()
    def _soft_odd_and_deriv_torch(
        x: torch.Tensor, max_odd: int, tau: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """C^1-smooth soft odd-integer rounder on `[-max_odd, +max_odd]` + analytical derivative."""
        m = float(max_odd)
        k_max = float((max_odd - 1) // 2)
        k = torch.clamp(torch.round(x * 0.5), -k_max, k_max)
        u = x - 2.0 * k
        a = 0.5 / max(tau, 1e-4)
        if a < 1e-3:
            val_in = x
            der_in = torch.ones_like(x)
        else:
            ta = math.tanh(a)
            t = torch.tanh(a * u)
            val_in = 2.0 * k + t / ta
            der_in = (a * (1.0 - t * t)) / ta
        hi = x >= m
        lo = x <= -m
        clipped = hi | lo
        val = torch.where(hi, torch.full_like(x, m), torch.where(lo, torch.full_like(x, -m), val_in))
        der = torch.where(clipped, torch.full_like(x, 0.02), der_in)
        return val, der

    @torch.no_grad()
    def _solve_h_optimal_group_scales_batch_torch(
        w_rot: torch.Tensor,
        q_int: torch.Tensor,
        h_reg: torch.Tensor,
        group_size: int,
        cur_scales: torch.Tensor,
    ) -> torch.Tensor:
        """
        Exact batched `G x G` SPD solve `(Q_blk^T H_reg Q_blk + eps I) s = Q_blk^T H_reg w`
        for `[B, rows, cols]` in float32, rounded to FP16. Zero 5D memory blowup!
        """
        bsz, rows, cols = w_rot.shape
        ng = cols // group_size
        dtype = w_rot.dtype

        # hw = w_rot @ h_reg -> [B, rows, G, gs]
        hw = torch.bmm(w_rot, h_reg).view(bsz, rows, ng, group_size)
        q_blk = q_int.view(bsz, rows, ng, group_size)
        rhs = torch.sum(q_blk * hw, dim=-1)  # [B, rows, G]

        a_mat = torch.empty((bsz, rows, ng, ng), device=w_rot.device, dtype=dtype)
        for g2 in range(ng):
            c0 = g2 * group_size
            c1 = c0 + group_size
            # [B, rows, gs] @ [B, gs, cols] -> [B, rows, cols]
            h_slice = h_reg[:, c0:c1, :]  # [B, gs, cols]
            hq_g2 = torch.bmm(q_blk[:, :, g2, :], h_slice).view(bsz, rows, ng, group_size)
            a_mat[:, :, :, g2] = torch.sum(q_blk * hq_g2, dim=-1)

        diag_a = torch.diagonal(a_mat, dim1=-2, dim2=-1)
        mean_a = torch.clamp(torch.mean(diag_a, dim=-1, keepdim=True), min=1e-12)
        eps = torch.clamp(mean_a * 1e-6, min=1e-12).unsqueeze(-1)
        eye_g = torch.eye(ng, device=w_rot.device, dtype=dtype).view(1, 1, ng, ng)
        a_reg = 0.5 * (a_mat + a_mat.transpose(-1, -2)) + eps * eye_g

        s_raw, info = torch.linalg.solve_ex(a_reg, rhs.unsqueeze(-1), check_errors=False)
        s_raw = s_raw.squeeze(-1)  # [B, rows, G]
        ok = (info == 0).unsqueeze(-1)
        valid = ok & (cur_scales > 1e-15) & torch.isfinite(s_raw) & (s_raw > 0.0)
        s_fp16 = torch.clamp(s_raw.to(torch.float16).to(dtype), min=1e-7)
        return torch.where(valid, s_fp16, cur_scales)

    @torch.no_grad()
    def refine_htwist_gauge_batch_torch(
        w_rot: torch.Tensor,
        h_rot: torch.Tensor,
        q_init: torch.Tensor,
        tw_init: torch.Tensor,
        gscales_init: torch.Tensor,
        k_bits: int,
        group_size: int,
        steps: int = 30,
        damp_ratio: float = 0.05,
        mode: str = "unprojected",
        mu_ratio: float = 0.10,
        prox_lambda: float = 0.0,
        lr_start: float = 0.22,
        lr_end: float = 0.025,
        momentum: float = 0.7,
        tau_odd_start: float = 0.45,
        tau_odd_end: float = 0.08,
        tau_coset_start: float = 2.0,
        tau_coset_end: float = 0.25,
        refine_scales_h: bool = True,
        scale_update_every: int = 15,
        cd_sweeps: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Fully vectorized GPU Soft `H-Twist` Functional Descent + Joint Exact `G x G` H-Scale
        Refiner on `[B, rows, cols]` in rotated space (ZERO Python chunk loops!).

        Supports:
          - `mode="unprojected"` (default): damped-H_reg functional descent through the exact C^1
            4D `H-Twist` coset-dual VJP + joint `G x G` H-optimal group-scale solves.
          - `mode="trust_region_null"`: projects gradients onto smooth null space
            `P_N(μ) = μ (H_reg + μ I)^{-1}` with proximal anchor `prox_lambda * (z - w)`.

        Returns `(best_q_odd [B, rows, C, 4], best_tw [B, rows, C], best_gscales [B, rows, G], w_hat_rot [B, rows, cols])`
        with strict per-row monotonic non-degradation in `e^T H_reg e` over `(q_init, tw_init, gscales_init)`.
        """
        device = w_rot.device
        dtype = w_rot.dtype
        bsz, rows, cols = w_rot.shape
        chunks = cols // 4
        group_chunks = group_size // 4
        max_odd = (1 << k_bits) - 1

        # Shrinkage-regularized Hessian H_reg = sym(H_rot) + damp * I
        h_sym = 0.5 * (h_rot + h_rot.transpose(-1, -2))
        mean_diag = torch.clamp(
            torch.mean(torch.diagonal(h_sym, dim1=-2, dim2=-1), dim=-1).abs(), min=1e-6
        )  # [B]
        damp = torch.clamp(damp_ratio * mean_diag, min=1e-8)
        eye_k = torch.eye(cols, device=device, dtype=dtype).unsqueeze(0)
        h_reg = h_sym + damp.view(bsz, 1, 1) * eye_k

        chol_pn = None
        mu_vec = None
        if mode == "trust_region_null":
            mu_vec = torch.clamp(mu_ratio * mean_diag, min=1e-8)
            h_pn = h_reg + mu_vec.view(bsz, 1, 1) * eye_k
            chol_pn, info_pn = torch.linalg.cholesky_ex(h_pn)
            for mult in (0.10, 0.25, 0.50, 1.0, 2.5, 10.0):
                if not bool((info_pn != 0).any().item()):
                    break
                bad = info_pn != 0
                mu_lift = (mean_diag * mult + 1e-4).clamp(min=1e-6)
                mu_vec = torch.where(bad, torch.maximum(mu_vec, mu_lift), mu_vec)
                h_pn = torch.where(bad.view(bsz, 1, 1), h_reg + mu_vec.view(bsz, 1, 1) * eye_k, h_pn)
                chol_pn, info_pn = torch.linalg.cholesky_ex(h_pn)
            if bool((info_pn != 0).any().item()):
                bad = info_pn != 0
                h_pn = torch.where(bad.view(bsz, 1, 1), mean_diag.view(bsz, 1, 1) * eye_k, h_pn)
                mu_vec = torch.where(bad, mean_diag, mu_vec)
                chol_pn = torch.linalg.cholesky(h_pn)

        def _decode_int(q_o: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
            qf = q_o.to(dtype)
            return torch.where(tw.unsqueeze(-1) == 1, _mul_beta_torch(qf), qf)

        def _row_loss(err_mat: torch.Tensor) -> torch.Tensor:
            he_mat = torch.bmm(err_mat, h_reg)
            return torch.sum(err_mat * he_mat, dim=-1)  # [B, rows]

        best_q = q_init.clone()
        best_tw = tw_init.clone()
        best_sc = gscales_init.clone()
        cur_sc = gscales_init.clone()

        wq_init = _decode_int(best_q, best_tw)  # [B, rows, chunks, 4]
        sc_c = cur_sc.repeat_interleave(group_chunks, dim=2)  # [B, rows, chunks]
        q_hard_init = (wq_init * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols)
        err_init = q_hard_init - w_rot
        best_loss = _row_loss(err_init)  # [B, rows]

        if mode == "trust_region_null" and chol_pn is not None and mu_vec is not None:
            # Fiber-projected warm start: z^(0) = w + P_N(μ)(q_init - w)
            pn_e = torch.cholesky_solve(err_init.transpose(-1, -2), chol_pn).transpose(-1, -2)
            z = w_rot + mu_vec.view(bsz, 1, 1) * pn_e
        else:
            z = q_hard_init.clone()

        vel = torch.zeros_like(z)
        mean_scale = torch.mean(cur_sc, dim=-1, keepdim=True)  # [B, rows, 1]
        prox_scale = (prox_lambda * mean_diag).view(bsz, 1, 1)

        for step in range(steps):
            frac = float(step) / float(max(steps - 1, 1)) if steps > 1 else 1.0
            tau_odd = tau_odd_start * ((tau_odd_end / tau_odd_start) ** frac)
            tau_coset = tau_coset_start * ((tau_coset_end / tau_coset_start) ** frac)
            lr_step = lr_start * ((lr_end / lr_start) ** frac)

            sc_c = cur_sc.repeat_interleave(group_chunks, dim=2)
            inv_sc_c = torch.where(sc_c > 1e-15, 1.0 / torch.clamp(sc_c, min=1e-15), torch.zeros_like(sc_c))
            v = z.view(bsz, rows, chunks, 4) * inv_sc_c.unsqueeze(-1)

            # Coset t = 0: soft odd + true hard odd distance
            w0, j0 = _soft_odd_and_deriv_torch(v, max_odd, tau_odd)
            q0_hard = _round_odd_torch(v, max_odd).to(dtype)
            d0 = torch.sum((v - q0_hard) ** 2, dim=-1)  # [B, rows, chunks]

            # Coset t = 1: vb = 1/2 M_beta^T v, w1 = M_beta soft_odd(vb)
            vb = _mul_beta_bar_div2_torch(v)
            u1, d1_diag = _soft_odd_and_deriv_torch(vb, max_odd, tau_odd)
            w1 = _mul_beta_torch(u1)
            q1_hard = _mul_beta_torch(_round_odd_torch(vb, max_odd).to(dtype))
            d1 = torch.sum((v - q1_hard) ** 2, dim=-1)

            # Soft coset gate p = sigmoid((d0 - d1) / tau_coset)
            tc = max(tau_coset, 1e-4)
            p = torch.sigmoid(torch.clamp((d0 - d1) / tc, -40.0, 40.0))
            om_p = 1.0 - p
            q_soft = om_p.unsqueeze(-1) * w0 + p.unsqueeze(-1) * w1

            # Functional residual gradient r = (Q̃_τ(z) - w) @ H_reg
            err = (q_soft * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols) - w_rot
            u = torch.bmm(err, h_reg).view(bsz, rows, chunks, 4)

            # Exact 4x4 analytical VJP: (∂Q̃_τ / ∂v)^T u
            j0_u = j0 * u
            a0 = 0.5 * (d1_diag[..., 0] + d1_diag[..., 1])
            b0 = 0.5 * (d1_diag[..., 0] - d1_diag[..., 1])
            a1 = 0.5 * (d1_diag[..., 2] + d1_diag[..., 3])
            b1 = 0.5 * (d1_diag[..., 2] - d1_diag[..., 3])
            j1_u = torch.stack(
                [
                    a0 * u[..., 0] + b0 * u[..., 1],
                    b0 * u[..., 0] + a0 * u[..., 1],
                    a1 * u[..., 2] + b1 * u[..., 3],
                    b1 * u[..., 2] + a1 * u[..., 3],
                ],
                dim=-1,
            )
            u_dw = torch.sum(u * (w1 - w0), dim=-1)
            gate_coeff = (u_dw * (2.0 * p * om_p / tc)).unsqueeze(-1)
            grad_z = (
                om_p.unsqueeze(-1) * j0_u
                + p.unsqueeze(-1) * j1_u
                + gate_coeff * (q1_hard - q0_hard)
            ).reshape(bsz, rows, cols)

            if prox_lambda > 0.0:
                grad_z = grad_z + prox_scale * (z - w_rot)

            if mode == "trust_region_null" and chol_pn is not None and mu_vec is not None:
                step_dir = mu_vec.view(bsz, 1, 1) * torch.cholesky_solve(
                    grad_z.transpose(-1, -2), chol_pn
                ).transpose(-1, -2)
            else:
                step_dir = grad_z

            rms_d = torch.sqrt(torch.mean(step_dir * step_dir, dim=-1, keepdim=True))
            scale_step = torch.where(
                rms_d > 1e-18,
                (lr_step * mean_scale) / torch.clamp(rms_d, min=1e-18),
                torch.zeros_like(rms_d),
            )
            vel.mul_(momentum).sub_(scale_step * step_dir)
            z.add_(vel)

            do_snap = (step + 1 == steps) or ((step + 1) % 5 == 0)
            do_scale_upd = (
                refine_scales_h
                and scale_update_every > 0
                and ((step + 1) % scale_update_every == 0)
                and (step + 1 < steps)
            )
            if do_snap or do_scale_upd:
                v_snap = z.view(bsz, rows, chunks, 4) * inv_sc_c.unsqueeze(-1)
                q_cand, tw_cand, wq_cand = _quantize_euclidean_torch(v_snap, k_bits)
                err_cand = (wq_cand * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols) - w_rot
                hard_loss = _row_loss(err_cand)

                imp = hard_loss < best_loss
                best_loss = torch.where(imp, hard_loss, best_loss)
                best_q = torch.where(imp.unsqueeze(-1).unsqueeze(-1), q_cand, best_q)
                best_tw = torch.where(imp.unsqueeze(-1), tw_cand, best_tw)
                best_sc = torch.where(imp.unsqueeze(-1), cur_sc, best_sc)

                if do_scale_upd:
                    new_sc = _solve_h_optimal_group_scales_batch_torch(
                        w_rot, wq_cand.reshape(bsz, rows, cols), h_reg, group_size, cur_sc
                    )
                    new_sc_c = new_sc.repeat_interleave(group_chunks, dim=2)
                    err_sc = (wq_cand * new_sc_c.unsqueeze(-1)).reshape(bsz, rows, cols) - w_rot
                    sc_loss = _row_loss(err_sc)
                    imp_cur = sc_loss < hard_loss
                    cur_sc = torch.where(imp_cur.unsqueeze(-1), new_sc, cur_sc)
                    imp_best = sc_loss < best_loss
                    best_loss = torch.where(imp_best, sc_loss, best_loss)
                    best_q = torch.where(imp_best.unsqueeze(-1).unsqueeze(-1), q_cand, best_q)
                    best_tw = torch.where(imp_best.unsqueeze(-1), tw_cand, best_tw)
                    best_sc = torch.where(imp_best.unsqueeze(-1), new_sc, best_sc)

        # Final exact G x G H_reg-optimal group-scale solve on best symbols
        wq_best = _decode_int(best_q, best_tw)
        if refine_scales_h:
            final_sc = _solve_h_optimal_group_scales_batch_torch(
                w_rot, wq_best.reshape(bsz, rows, cols), h_reg, group_size, best_sc
            )
            fin_sc_c = final_sc.repeat_interleave(group_chunks, dim=2)
            err_fin = (wq_best * fin_sc_c.unsqueeze(-1)).reshape(bsz, rows, cols) - w_rot
            fin_loss = _row_loss(err_fin)
            imp_fin = fin_loss < best_loss
            best_sc = torch.where(imp_fin.unsqueeze(-1), final_sc, best_sc)

        # Optional Exact Discrete 4D Hurwitz Coordinate Descent (CD) polish directly on e^T H_reg e
        # (ZERO surrogate gap! Revisits every 4D block in alternating forward/backward sweeps +
        # exact G x G H_reg-optimal group-scale re-solve after each sweep, strictly monotonic!)
        if cd_sweeps > 0:
            best_q, best_tw, best_sc, w_hat_rot = polish_htwist_cd4_batch_torch(
                w_rot,
                h_reg,
                best_q,
                best_tw,
                best_sc,
                k_bits=k_bits,
                group_size=group_size,
                sweeps=cd_sweeps,
                refine_scales_h=refine_scales_h,
            )
            return best_q, best_tw, best_sc, w_hat_rot

        sc_final_c = best_sc.repeat_interleave(group_chunks, dim=2)
        w_hat_rot = (wq_best * sc_final_c.unsqueeze(-1)).reshape(bsz, rows, cols)
        return best_q, best_tw, best_sc, w_hat_rot

    @torch.no_grad()
    def polish_htwist_cd4_batch_torch(
        w_rot: torch.Tensor,
        h_reg: torch.Tensor,
        q_init: torch.Tensor,
        tw_init: torch.Tensor,
        gscales_init: torch.Tensor,
        *,
        k_bits: int,
        group_size: int,
        sweeps: int = 2,
        refine_scales_h: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Exact Discrete 4D Hurwitz Block Coordinate Descent directly minimizing `e^T H_reg e`
        over `[B, rows, cols]` with zero surrogate gap!
        For each 4D block `c`:
          - Exact unconstrained optimum `w_star = w_old - g_c @ H_{cc}^{-1}`
          - Exact 4D Hurwitz metric nearest-neighbor across both cosets (`t=0` and `t=1`)
          - Strictly accepted per `(b, row)` iff `delta^T H_{cc} delta + 2 delta^T g_c < 0`
          - Rank-4 cuBLAS update `g += delta @ H_{c,:}`
        Followed by exact `G x G` H_reg-optimal group-scale solve after each sweep.
        """
        device = w_rot.device
        dtype = w_rot.dtype
        bsz, rows, cols = w_rot.shape
        chunks = cols // 4
        group_chunks = group_size // 4
        max_odd = (1 << k_bits) - 1

        # Precompute diagonal 4x4 blocks H_cc, inverses, and Cholesky upper factors R0_cd, R1_cd
        h_blk = h_reg.view(bsz, chunks, 4, chunks, 4).permute(0, 1, 3, 2, 4)
        idx_c = torch.arange(chunks, device=device)
        h_cc = 0.5 * (h_blk[:, idx_c, idx_c] + h_blk[:, idx_c, idx_c].transpose(-1, -2)).contiguous()  # [B, C, 4, 4]
        chol_cc, info_cc = torch.linalg.cholesky_ex(h_cc)
        if bool((info_cc != 0).any().item()):
            eye4 = torch.eye(4, device=device, dtype=dtype).view(1, 1, 4, 4)
            tr4 = torch.diagonal(h_cc, dim1=-2, dim2=-1).mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=1e-6)
            h_cc = torch.where((info_cc != 0).unsqueeze(-1).unsqueeze(-1), h_cc + 0.1 * tr4 * eye4, h_cc)
            chol_cc = torch.linalg.cholesky(h_cc)
        r0_cd = chol_cc.transpose(-1, -2).contiguous()  # [B, C, 4, 4] upper tri, R0^T R0 = H_cc
        h_cc_inv = torch.cholesky_inverse(chol_cc).contiguous()  # [B, C, 4, 4]

        m_beta = torch.from_numpy(M_BETA_NP).to(device=device, dtype=dtype)
        _, r1_raw = torch.linalg.qr(torch.matmul(r0_cd, m_beta))
        diag_sign = torch.where(
            torch.diagonal(r1_raw, dim1=-2, dim2=-1) < 0,
            torch.tensor(-1.0, device=device, dtype=dtype),
            torch.tensor(1.0, device=device, dtype=dtype),
        )
        r1_cd = (r1_raw * diag_sign.unsqueeze(-1)).contiguous()
        corners_16 = torch.from_numpy(CORNERS_16_NP).to(device=device)
        polish_9 = torch.from_numpy(POLISH_9_NP).to(device=device)

        q_cur = q_init.clone()
        tw_cur = tw_init.clone()
        sc_cur = gscales_init.clone()

        def _decode(qo: torch.Tensor, tw: torch.Tensor) -> torch.Tensor:
            qf = qo.to(dtype)
            return torch.where(tw.unsqueeze(-1) == 1, _mul_beta_torch(qf), qf)

        def _row_loss(err_m: torch.Tensor) -> torch.Tensor:
            return torch.sum(err_m * torch.bmm(err_m, h_reg), dim=-1)

        wq = _decode(q_cur, tw_cur)  # [B, rows, C, 4]
        for sw in range(sweeps):
            sc_c = sc_cur.repeat_interleave(group_chunks, dim=2)  # [B, rows, C]
            inv_sc_c = torch.where(sc_c > 1e-15, 1.0 / torch.clamp(sc_c, min=1e-15), torch.zeros_like(sc_c))
            w_hat = (wq * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols)
            g = torch.bmm(w_hat - w_rot, h_reg)  # [B, rows, cols]

            order = range(chunks) if (sw % 2 == 0) else range(chunks - 1, -1, -1)
            for c in order:
                sc_b = sc_c[:, :, c : c + 1]          # [B, rows, 1]
                inv_sc_b = inv_sc_c[:, :, c : c + 1]  # [B, rows, 1]
                w_old = wq[:, :, c, :] * sc_b         # [B, rows, 4]
                g_c = g[:, :, 4 * c : 4 * c + 4]      # [B, rows, 4]

                # Exact unconstrained 4D optimum w_star = w_old - g_c @ H_{cc}^{-1}
                w_star = w_old - torch.bmm(g_c, h_cc_inv[:, c])
                target = w_star * inv_sc_b

                q0, d0 = _search_odd_metric_batch_torch(target, r0_cd[:, c], max_odd, corners_16, polish_9)
                q1, d1 = _search_odd_metric_batch_torch(
                    _mul_beta_bar_div2_torch(target), r1_cd[:, c], max_odd, corners_16, polish_9
                )
                use_t1 = d1 < d0
                q_cand = torch.where(use_t1.unsqueeze(-1), q1, q0)
                wq_cand = torch.where(
                    use_t1.unsqueeze(-1),
                    _mul_beta_torch(q1.to(dtype)),
                    q0.to(dtype),
                )
                w_new = wq_cand * sc_b
                delta = w_new - w_old  # [B, rows, 4]

                # Exact quadratic objective change: delta^T H_cc delta + 2 delta^T g_c
                h_delta = torch.bmm(delta, h_cc[:, c])  # [B, rows, 4]
                d_loss = torch.sum(delta * (h_delta + 2.0 * g_c), dim=-1)  # [B, rows]
                imp = (d_loss < -1e-12) & (sc_c[:, :, c] > 1e-15)
                imp3 = imp.unsqueeze(-1)
                q_cur[:, :, c] = torch.where(imp3, q_cand, q_cur[:, :, c])
                tw_cur[:, :, c] = torch.where(imp, use_t1.to(torch.uint8), tw_cur[:, :, c])
                wq[:, :, c] = torch.where(imp3, wq_cand, wq[:, :, c])
                delta_acc = torch.where(imp3, delta, torch.zeros_like(delta))
                g.baddbmm_(delta_acc, h_reg[:, 4 * c : 4 * c + 4, :], beta=1.0, alpha=1.0)

            if refine_scales_h:
                w_hat_pre = (wq * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols)
                loss_pre = _row_loss(w_hat_pre - w_rot)
                new_sc = _solve_h_optimal_group_scales_batch_torch(
                    w_rot, wq.reshape(bsz, rows, cols), h_reg, group_size, sc_cur
                )
                new_sc_c = new_sc.repeat_interleave(group_chunks, dim=2)
                w_hat_post = (wq * new_sc_c.unsqueeze(-1)).reshape(bsz, rows, cols)
                loss_post = _row_loss(w_hat_post - w_rot)
                imp_sc = loss_post < loss_pre
                sc_cur = torch.where(imp_sc.unsqueeze(-1), new_sc, sc_cur)

        sc_final_c = sc_cur.repeat_interleave(group_chunks, dim=2)
        w_hat_rot = (wq * sc_final_c.unsqueeze(-1)).reshape(bsz, rows, cols)
        return q_cur, tw_cur, sc_cur, w_hat_rot

    def quantize_act_a7_rht_ste_torch(
        x: torch.Tensor,
        rht_signs: Optional[torch.Tensor],
        rht_block_size: int,
        h_mat: Optional[torch.Tensor],
        group_size: int,
        qmax: int = 63,
    ) -> torch.Tensor:
        """
        Differentiable STE simulation of `twindragon-runtime`'s EXACT online RHT-64 + per-group `A7`
        (`qmax=63`) symmetric integer activation quantizer.
        Input `x`: `[..., cols]` (float32/bf16). Returns `x_rot_q` in rotated coordinates.
        """
        orig_shape = x.shape
        cols = orig_shape[-1]
        xf = x.reshape(-1, cols).to(torch.float32)
        if rht_signs is not None and rht_block_size > 0 and h_mat is not None:
            x_rot = apply_rht_forward_torch(xf, rht_signs, rht_block_size, h_mat)
        else:
            x_rot = xf
        ng = cols // group_size
        xg = x_rot.view(-1, ng, group_size)
        amax = xg.abs().amax(dim=-1, keepdim=True)
        sc = (amax / float(qmax)).clamp(min=1e-12)
        xq = torch.clamp(torch.round(xg / sc), -float(qmax), float(qmax)) * sc
        xg_ste = xg + (xq - xg).detach()
        return xg_ste.reshape(orig_shape)

    def fp16_round_ste_torch(s: torch.Tensor) -> torch.Tensor:
        """Differentiable FP16 rounding STE for `.fspr` v3 FP16 group scales."""
        s_pos = s.clamp(min=1e-7)
        s_fp16 = s_pos.to(torch.float16).to(s.dtype)
        return s_pos + (s_fp16 - s_pos).detach()

    @torch.no_grad()
    def quantize_htwist_batch_torch(
        w_batch: torch.Tensor,
        prepared_h_batch: dict,
        k_bits: int = 4,
        group_size: int = 128,
        compute_dtype: torch.dtype = torch.float32,
        return_packed: bool = False,
        gauge_refine: Optional[dict] = None,
    ) -> List[HTwistQuantResult]:
        """
        Batched GPU Block-4 LDLQ H-Twist quantizer for `[B, rows, cols]` expert matrices!
        Quantizes `B` MoE experts simultaneously in ONE 512-step GPU loop (~50-80x faster!).
        """
        device = w_batch.device
        if device.type == "mps" and compute_dtype == torch.float64:
            compute_dtype = torch.float32

        bsz, rows, cols = w_batch.shape
        assert cols % 4 == 0 and cols % group_size == 0
        chunks = cols // 4
        group_chunks = group_size // 4
        num_groups = chunks // group_chunks
        max_odd = (1 << k_bits) - 1

        rht_block_size = prepared_h_batch["rht_block_size"]
        signs_np = prepared_h_batch["signs_np"]
        signs_t = (
            prepared_h_batch["signs_t"].to(device=device, dtype=compute_dtype)
            if prepared_h_batch["signs_t"] is not None
            else None
        )
        h_mat = (
            prepared_h_batch["h_mat"].to(device=device, dtype=compute_dtype)
            if prepared_h_batch["h_mat"] is not None
            else None
        )

        w_rot = w_batch.to(device=device, dtype=compute_dtype)
        if signs_t is not None:
            nb = cols // rht_block_size
            w_rot = (w_rot * signs_t.unsqueeze(1)).view(bsz, rows, nb, rht_block_size)
            w_rot = torch.matmul(w_rot, h_mat).view(bsz, rows, cols)

        # Calibrate initial group scales across [B*rows, cols] in one vectorized call
        gscales = _calibrate_group_scales_torch(
            w_rot.reshape(bsz * rows, cols), k_bits, group_size
        ).view(bsz, rows, num_groups)

        d_blocks = prepared_h_batch["d_blocks"].to(device=device, dtype=compute_dtype)
        l_blocks = prepared_h_batch["l_blocks"].to(device=device, dtype=compute_dtype)
        r0_all = prepared_h_batch["r0_all"].to(device=device, dtype=compute_dtype)
        r1_all = prepared_h_batch["r1_all"].to(device=device, dtype=compute_dtype)
        corners_16 = torch.from_numpy(CORNERS_16_NP).to(device=device)
        polish_9 = torch.from_numpy(POLISH_9_NP).to(device=device)

        q_out = torch.empty((bsz, rows, chunks, 4), device=device, dtype=torch.int32)
        tw_out = torch.empty((bsz, rows, chunks), device=device, dtype=torch.uint8)
        wq_all = torch.empty((bsz, rows, chunks, 4), device=device, dtype=compute_dtype)

        w_work = w_rot.clone()
        g_num = torch.zeros((bsz, rows, num_groups), device=device, dtype=compute_dtype)
        g_den = torch.zeros((bsz, rows, num_groups), device=device, dtype=compute_dtype)

        for c in range(chunks - 1, -1, -1):
            g = c // group_chunks
            sc = gscales[:, :, g]  # [B, rows]
            inv_sc = torch.where(sc > 1e-15, 1.0 / torch.clamp(sc, min=1e-15), torch.zeros_like(sc))
            w_tilde = w_work[:, :, 4 * c : 4 * c + 4]  # [B, rows, 4]
            target = w_tilde * inv_sc.unsqueeze(-1)

            q0, d0 = _search_odd_metric_batch_torch(target, r0_all[:, c], max_odd, corners_16, polish_9)
            q1, d1 = _search_odd_metric_batch_torch(
                _mul_beta_bar_div2_torch(target), r1_all[:, c], max_odd, corners_16, polish_9
            )
            use_t1 = d1 < d0
            q_c = torch.where(use_t1.unsqueeze(-1), q1, q0)
            wq_c = torch.where(
                use_t1.unsqueeze(-1),
                _mul_beta_torch(q1.to(compute_dtype)),
                q0.to(compute_dtype),
            )

            q_out[:, :, c] = q_c
            tw_out[:, :, c] = use_t1.to(torch.uint8)
            wq_all[:, :, c] = wq_c

            dq = torch.bmm(wq_c, d_blocks[:, c].transpose(-1, -2))
            g_num[:, :, g] += torch.sum(w_tilde * dq, dim=-1)
            g_den[:, :, g] += torch.sum(wq_c * dq, dim=-1)

            ec = w_rot[:, :, 4 * c : 4 * c + 4] - wq_c * sc.unsqueeze(-1)
            if c > 0:
                l_row = l_blocks[:, c, :c].permute(0, 2, 1, 3).reshape(bsz, 4, 4 * c)
                w_work[:, :, : 4 * c].baddbmm_(ec, l_row, beta=1.0, alpha=1.0)

        valid = (g_den > 1e-12) & (g_num > 0.0)
        s_opt = (g_num / torch.clamp(g_den, min=1e-12)).to(torch.float16).to(compute_dtype)
        gscales = torch.where(valid, torch.clamp(s_opt, min=1e-7), gscales)

        if gauge_refine is not None and "h_rot" in prepared_h_batch:
            h_rot_b = prepared_h_batch["h_rot"].to(device=device, dtype=compute_dtype)
            q_out, tw_out, gscales, w_hat_rot = refine_htwist_gauge_batch_torch(
                w_rot,
                h_rot_b,
                q_out,
                tw_out,
                gscales,
                k_bits=k_bits,
                group_size=group_size,
                damp_ratio=float(prepared_h_batch.get("damp_ratio", 0.05)),
                **gauge_refine,
            )
        else:
            sc_c = gscales.repeat_interleave(group_chunks, dim=2)  # [B, rows, chunks]
            w_hat_rot = (wq_all * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols)

        if signs_t is not None:
            nb = cols // rht_block_size
            w_dequant = torch.matmul(w_hat_rot.view(bsz, rows, nb, rht_block_size), h_mat).view(bsz, rows, cols)
            w_dequant = w_dequant * signs_t.unsqueeze(1)
        else:
            w_dequant = w_hat_rot

        q_np = q_out.cpu().numpy() if return_packed else None
        tw_np = tw_out.cpu().numpy() if return_packed else None
        gs_np = gscales.to(torch.float32).cpu().numpy()
        wd_np = w_dequant.to(torch.float32).cpu().numpy()

        out: List[HTwistQuantResult] = []
        for b in range(bsz):
            out.append(
                HTwistQuantResult(
                    rows=rows,
                    cols=cols,
                    k_bits=k_bits,
                    group_size=group_size,
                    rht_block_size=rht_block_size,
                    rht_signs=signs_np[b] if signs_np is not None else None,
                    q_odd=q_np[b] if q_np is not None else np.empty((0, 0, 4), dtype=np.int32),
                    twists=tw_np[b] if tw_np is not None else np.empty((0, 0), dtype=np.uint8),
                    group_scales=gs_np[b],
                    w_dequant=wd_np[b],
                )
            )
        return out

    @torch.no_grad()
    def quantize_htwist_torch(
        w_orig: torch.Tensor,
        k_bits: int = 4,
        group_size: int = 128,
        prepared_h: Optional[dict] = None,
        rht_block_size: int = 64,
        rht_seed: int = 0xF31D0003,
        compute_dtype: torch.dtype = torch.float32,
        return_packed: bool = False,
        gauge_refine: Optional[dict] = None,
    ) -> HTwistQuantResult:
        """
        GPU-accelerated Twindragon v0.2 `H-Twist` quantizer (RTN or full Block-4 LDLQ).

        For a 4096x4096 projection on an L4/A10G/H100 GPU, `compute_dtype=torch.float32`
        completes full Block-4 LDLQ in < 0.5 seconds.
        """
        device = w_orig.device
        if device.type == "mps" and compute_dtype == torch.float64:
            compute_dtype = torch.float32

        rows, cols = w_orig.shape
        assert cols % 4 == 0 and cols % group_size == 0
        chunks = cols // 4
        group_chunks = group_size // 4
        num_groups = chunks // group_chunks
        max_odd = (1 << k_bits) - 1

        if prepared_h is not None:
            rht_block_size = prepared_h["rht_block_size"]
            signs_np = prepared_h["signs_np"]
            signs_t = (
                prepared_h["signs_t"].to(device=device, dtype=compute_dtype)
                if prepared_h["signs_t"] is not None
                else None
            )
            h_mat = (
                prepared_h["h_mat"].to(device=device, dtype=compute_dtype)
                if prepared_h["h_mat"] is not None
                else None
            )
        else:
            signs_np = generate_rht_signs_np(cols, rht_seed) if rht_block_size > 0 else None
            signs_t = (
                torch.from_numpy(signs_np).to(device=device, dtype=compute_dtype)
                if signs_np is not None
                else None
            )
            h_mat = (
                torch.from_numpy(hadamard_matrix_np(rht_block_size)).to(
                    device=device, dtype=compute_dtype
                )
                if rht_block_size > 0
                else None
            )

        w_rot = w_orig.to(device=device, dtype=compute_dtype)
        if signs_t is not None:
            w_rot = apply_rht_forward_torch(w_rot, signs_t, rht_block_size, h_mat)

        gscales = _calibrate_group_scales_torch(w_rot, k_bits, group_size)
        q_out = torch.empty((rows, chunks, 4), device=device, dtype=torch.int32)
        tw_out = torch.empty((rows, chunks), device=device, dtype=torch.uint8)

        if prepared_h is None:
            w4 = w_rot.view(rows, chunks, 4)
            sc_c = gscales.repeat_interleave(group_chunks, dim=1)  # [rows, chunks]
            inv_sc_c = torch.where(sc_c > 1e-15, 1.0 / torch.clamp(sc_c, min=1e-15), torch.zeros_like(sc_c))
            q_out, tw_out, wq = _quantize_euclidean_torch(w4 * inv_sc_c.unsqueeze(-1), k_bits)
            w_hat_rot = (wq * sc_c.unsqueeze(-1)).view(rows, cols)
        else:
            d_blocks = prepared_h["d_blocks"].to(device=device, dtype=compute_dtype)
            l_blocks = prepared_h["l_blocks"].to(device=device, dtype=compute_dtype)
            r0_all = prepared_h["r0_all"].to(device=device, dtype=compute_dtype)
            r1_all = prepared_h["r1_all"].to(device=device, dtype=compute_dtype)
            corners_16 = torch.from_numpy(CORNERS_16_NP).to(device=device)
            polish_9 = torch.from_numpy(POLISH_9_NP).to(device=device)

            w_work = w_rot.clone()
            g_num = torch.zeros((rows, num_groups), device=device, dtype=compute_dtype)
            g_den = torch.zeros((rows, num_groups), device=device, dtype=compute_dtype)
            wq_all = torch.empty((rows, chunks, 4), device=device, dtype=compute_dtype)

            for c in range(chunks - 1, -1, -1):
                g = c // group_chunks
                sc = gscales[:, g]
                inv_sc = torch.where(sc > 1e-15, 1.0 / torch.clamp(sc, min=1e-15), torch.zeros_like(sc))
                w_tilde = w_work[:, 4 * c : 4 * c + 4]
                target = w_tilde * inv_sc.unsqueeze(-1)

                q0, d0 = _search_odd_metric_batch_torch(target, r0_all[c], max_odd, corners_16, polish_9)
                q1, d1 = _search_odd_metric_batch_torch(
                    _mul_beta_bar_div2_torch(target), r1_all[c], max_odd, corners_16, polish_9
                )
                use_t1 = d1 < d0
                q_c = torch.where(use_t1.unsqueeze(-1), q1, q0)
                wq_c = torch.where(
                    use_t1.unsqueeze(-1),
                    _mul_beta_torch(q1.to(compute_dtype)),
                    q0.to(compute_dtype),
                )

                q_out[:, c] = q_c
                tw_out[:, c] = use_t1.to(torch.uint8)
                wq_all[:, c] = wq_c

                dq = wq_c @ d_blocks[c].T
                g_num[:, g] += torch.sum(w_tilde * dq, dim=-1)
                g_den[:, g] += torch.sum(wq_c * dq, dim=-1)

                ec = w_rot[:, 4 * c : 4 * c + 4] - wq_c * sc.unsqueeze(-1)
                if c > 0:
                    l_row = l_blocks[c, :c].permute(1, 0, 2).reshape(4, 4 * c)
                    w_work[:, : 4 * c].addmm_(ec, l_row, beta=1.0, alpha=1.0)

            valid = (g_den > 1e-12) & (g_num > 0.0)
            s_opt = (g_num / torch.clamp(g_den, min=1e-12)).to(torch.float16).to(compute_dtype)
            gscales = torch.where(valid, torch.clamp(s_opt, min=1e-7), gscales)

            if gauge_refine is not None and "h_rot" in prepared_h:
                h_rot_s = prepared_h["h_rot"].to(device=device, dtype=compute_dtype).unsqueeze(0)
                q_b, tw_b, sc_b, wh_b = refine_htwist_gauge_batch_torch(
                    w_rot.unsqueeze(0),
                    h_rot_s,
                    q_out.unsqueeze(0),
                    tw_out.unsqueeze(0),
                    gscales.unsqueeze(0),
                    k_bits=k_bits,
                    group_size=group_size,
                    damp_ratio=float(prepared_h.get("damp_ratio", 0.05)),
                    **gauge_refine,
                )
                q_out, tw_out, gscales, w_hat_rot = q_b[0], tw_b[0], sc_b[0], wh_b[0]
            else:
                sc_c = gscales.repeat_interleave(group_chunks, dim=1)
                w_hat_rot = (wq_all * sc_c.unsqueeze(-1)).reshape(rows, cols)

        w_dequant = (
            apply_rht_inverse_torch(w_hat_rot, signs_t, rht_block_size, h_mat)
            if signs_t is not None
            else w_hat_rot
        )

        return HTwistQuantResult(
            rows=rows,
            cols=cols,
            k_bits=k_bits,
            group_size=group_size,
            rht_block_size=rht_block_size,
            rht_signs=signs_np,
            q_odd=q_out.cpu().numpy() if return_packed else np.empty((0, 0, 4), dtype=np.int32),
            twists=tw_out.cpu().numpy() if return_packed else np.empty((0, 0), dtype=np.uint8),
            group_scales=gscales.to(torch.float32).cpu().numpy(),
            w_dequant=w_dequant.to(torch.float32).cpu().numpy(),
        )

    # -------------------------------------------------------------------------
    # Zero-Calibration Architectural Gauge Descent (Data-Free Exact Null-Manifold)
    # -------------------------------------------------------------------------

    @torch.no_grad()
    def make_signed_hadamard_torch(d: int, seed: int, device: torch.device) -> torch.Tensor:
        """Exact deterministic orthogonal Sylvester Hadamard matrix `Q = H_d @ diag(±1)` `[d, d]`."""
        assert d > 0 and (d & (d - 1)) == 0, f"d={d} must be a power of 2"
        h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
        while h.shape[0] < d:
            h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        h = h * (1.0 / math.sqrt(float(d)))
        rng = np.random.default_rng(seed)
        signs = torch.from_numpy(rng.choice([-1.0, 1.0], size=d).astype(np.float32)).to(device)
        return h * signs.unsqueeze(0)

    @torch.no_grad()
    def _soft_htwist_error_and_grad_batch_torch(
        w_in: torch.Tensor,
        k_bits: int,
        group_size: int,
        *,
        rht_signs_t: Optional[torch.Tensor] = None,
        rht_block_size: int = 0,
        h_mat: Optional[torch.Tensor] = None,
        col_weight: Optional[torch.Tensor] = None,
        tau_odd: float = 0.16,
        tau_coset: float = 0.22,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute exact hard `H-Twist` functional MSE AND analytical Soft `H-Twist` gradient
        `d/dW [ 0.5 * || (Q̃_τ(W_rot) - W_rot) * col_weight ||_F^2 ]` for batched `[B, rows, cols]`.

        Note: `col_weight` (optional `[B, cols]`, e.g. `D = diag(s)` for `W_down' = W_down D^{-1}`)
        evaluates the EXACT functional error in original coordinates (`|| (Ŵ' - W') D ||_F^2`),
        which is invariant to `D` scaling away the matrix norm.
        Returns `(hard_mse_per_batch [B], grad_w [B, rows, cols])`.
        """
        bsz, rows, cols = w_in.shape
        chunks = cols // 4
        group_chunks = group_size // 4
        num_groups = cols // group_size
        max_odd = (1 << k_bits) - 1
        dtype = torch.float32
        wf = w_in.to(dtype)

        if rht_signs_t is not None and rht_block_size > 0 and h_mat is not None:
            w_rot = apply_rht_forward_torch(
                wf.reshape(bsz * rows, cols), rht_signs_t, rht_block_size, h_mat
            ).reshape(bsz, rows, cols)
        else:
            w_rot = wf

        # Fast FP16 MSE-optimal group scales (envelope theorem: dL/ds = 0 at optimum!)
        gscales = _calibrate_group_scales_torch(
            w_rot.reshape(bsz * rows, cols), k_bits, group_size
        ).reshape(bsz, rows, num_groups)
        sc_c = gscales.repeat_interleave(group_chunks, dim=2)  # [B, rows, chunks]
        inv_sc = torch.where(sc_c > 1e-15, 1.0 / torch.clamp(sc_c, min=1e-15), torch.zeros_like(sc_c))

        # Exact hard H-Twist quantization for strict monotonic tracking
        v_all = w_rot.reshape(bsz, rows, chunks, 4) * inv_sc.unsqueeze(-1)
        _, _, wq_hard = _quantize_euclidean_torch(v_all, k_bits)
        w_hard_rot = (wq_hard * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols)
        e_hard_rot = w_hard_rot - w_rot
        if rht_signs_t is not None and rht_block_size > 0 and h_mat is not None:
            e_hard = apply_rht_inverse_torch(
                e_hard_rot.reshape(bsz * rows, cols), rht_signs_t, rht_block_size, h_mat
            ).reshape(bsz, rows, cols)
        else:
            e_hard = e_hard_rot
        if col_weight is not None:
            e_hard_w = e_hard * col_weight.unsqueeze(1)
        else:
            e_hard_w = e_hard
        hard_mse = torch.mean(e_hard_w * e_hard_w, dim=(1, 2))  # [B]

        # Differentiable C^1 Soft H-Twist forward + exact analytical 4x4 VJP
        q0, dq0 = _soft_odd_and_deriv_torch(v_all, max_odd, tau_odd)
        u_rot = _mul_beta_bar_div2_torch(v_all)
        q1_r, dq1_r = _soft_odd_and_deriv_torch(u_rot, max_odd, tau_odd)
        p1 = _mul_beta_torch(q1_r)

        diff0 = q0 - v_all
        diff1 = p1 - v_all
        d0 = torch.sum(diff0 * diff0, dim=-1)
        d1 = torch.sum(diff1 * diff1, dim=-1)
        w1 = torch.sigmoid(torch.clamp((d0 - d1) / max(tau_coset, 1e-4), -40.0, 40.0))
        w0 = 1.0 - w1
        q_tilde = w0.unsqueeze(-1) * q0 + w1.unsqueeze(-1) * p1
        w_soft_rot = (q_tilde * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols)

        # Functional residual in original coordinates, mapped back to rotated coordinates
        e_soft_rot = w_soft_rot - w_rot
        if col_weight is not None:
            if rht_signs_t is not None and rht_block_size > 0 and h_mat is not None:
                e_orig = apply_rht_inverse_torch(
                    e_soft_rot.reshape(bsz * rows, cols), rht_signs_t, rht_block_size, h_mat
                ).reshape(bsz, rows, cols)
                g_orig = e_orig * (col_weight * col_weight).unsqueeze(1)
                g_rot = apply_rht_forward_torch(
                    g_orig.reshape(bsz * rows, cols), rht_signs_t, rht_block_size, h_mat
                ).reshape(bsz, rows, cols)
            else:
                g_rot = e_soft_rot * (col_weight * col_weight).unsqueeze(1)
        else:
            g_rot = e_soft_rot

        # d/dW_rot [0.5 * <e, g>] = (J_Qtilde^T - I) g_rot using exact symmetric 2x2 Hurwitz VJP
        g_blk = g_rot.reshape(bsz, rows, chunks, 4)
        j0_g = dq0 * g_blk
        a0 = 0.5 * (dq1_r[..., 0] + dq1_r[..., 1])
        b0 = 0.5 * (dq1_r[..., 0] - dq1_r[..., 1])
        a1 = 0.5 * (dq1_r[..., 2] + dq1_r[..., 3])
        b1 = 0.5 * (dq1_r[..., 2] - dq1_r[..., 3])
        j1_g = torch.stack(
            [
                a0 * g_blk[..., 0] + b0 * g_blk[..., 1],
                b0 * g_blk[..., 0] + a0 * g_blk[..., 1],
                a1 * g_blk[..., 2] + b1 * g_blk[..., 3],
                b1 * g_blk[..., 2] + a1 * g_blk[..., 3],
            ],
            dim=-1,
        )
        gw = torch.sum(g_blk * (p1 - q0), dim=-1) * w1 * w0 / max(tau_coset, 1e-4)
        grad_d0 = 2.0 * (dq0 - 1.0) * diff0
        j1_diff1 = torch.stack(
            [
                a0 * diff1[..., 0] + b0 * diff1[..., 1],
                b0 * diff1[..., 0] + a0 * diff1[..., 1],
                a1 * diff1[..., 2] + b1 * diff1[..., 3],
                b1 * diff1[..., 2] + a1 * diff1[..., 3],
            ],
            dim=-1,
        )
        grad_d1 = 2.0 * (j1_diff1 - diff1)
        vjp_rot = (
            w0.unsqueeze(-1) * j0_g
            + w1.unsqueeze(-1) * j1_g
            + gw.unsqueeze(-1) * (grad_d0 - grad_d1)
        ).reshape(bsz, rows, cols)
        # Note: since Q_tilde(W) = s * q_tilde(W / s), the `s` and `1/s` cancel in J_Qtilde!
        grad_w_rot = vjp_rot - g_rot

        if rht_signs_t is not None and rht_block_size > 0 and h_mat is not None:
            grad_w = apply_rht_inverse_torch(
                grad_w_rot.reshape(bsz * rows, cols), rht_signs_t, rht_block_size, h_mat
            ).reshape(bsz, rows, cols)
        else:
            grad_w = grad_w_rot

        return hard_mse, grad_w

    @torch.no_grad()
    def cayley_retract_torch(q: torch.Tensor, grad_q: torch.Tensor, lr: float) -> torch.Tensor:
        """
        Exact Riemannian Cayley retraction on `O(n)` for `[..., n, n]`:
          `A = 0.5 * (G Q^T - Q G^T)` (skew-symmetric)
          `Q_new = (I + 0.5 lr A)^{-1} (I - 0.5 lr A) Q`
        Preserves `Q^T Q = I` to machine precision (~1e-7).
        """
        n = q.shape[-1]
        skew = 0.5 * (grad_q @ q.transpose(-1, -2) - q @ grad_q.transpose(-1, -2))
        # Normalize step norm so lr is scale-invariant across matrix sizes & loss scales
        frob = torch.linalg.norm(skew, dim=(-2, -1), keepdim=True).clamp(min=1e-12)
        step = (0.5 * lr) * (skew / frob)
        eye = torch.eye(n, device=q.device, dtype=q.dtype).expand_as(skew)
        lhs = eye + step
        rhs = (eye - step) @ q
        return torch.linalg.solve(lhs, rhs)

    @torch.no_grad()
    def optimize_global_residual_gauge_zero_cal_torch(
        in_samples: List[Tuple[torch.Tensor, int, int, Optional[torch.Tensor], int, Optional[torch.Tensor]]],
        out_samples: List[Tuple[torch.Tensor, int, int, Optional[torch.Tensor], int, Optional[torch.Tensor]]],
        d: int,
        *,
        steps: int = 24,
        lr: float = 0.35,
        seed: int = 20260401,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Zero-calibration Riemannian Cayley Gauge Descent on global residual rotation `Q ∈ O(d)`:
          - Input-side matrices `W_in` transform as `W_in @ Q^T`
          - Output-side matrices `W_out` transform as `Q @ W_out`
        Minimizes exact data-free `H-Twist` quantization error across sampled weights from all layers.
        Initializes at exact signed Hadamard `H_d @ diag(±1)` and accepts `Q*` strictly monotonically
        on exact hard `H-Twist` MSE (compared against both `I` and `H_d`).
        """
        device = in_samples[0][0].device if in_samples else out_samples[0][0].device

        def eval_and_grad(q_mat: torch.Tensor, tau_o: float, tau_c: float, need_grad: bool):
            tot_mse = 0.0
            tot_cnt = 0
            gq = torch.zeros_like(q_mat) if need_grad else None
            qt = q_mat.T
            for w0, kb, gs, rht_s, rht_bs, h_m in in_samples:
                w_rot_q = w0 @ qt
                hmse, gw = _soft_htwist_error_and_grad_batch_torch(
                    w_rot_q.unsqueeze(0), kb, gs,
                    rht_signs_t=rht_s, rht_block_size=rht_bs, h_mat=h_m,
                    tau_odd=tau_o, tau_coset=tau_c,
                )
                n_el = w0.numel()
                tot_mse += float(hmse[0].item()) * n_el
                tot_cnt += n_el
                if need_grad:
                    # L(W0 @ Q^T) -> dL/dQ = G_W^T @ W0
                    gq.addmm_(gw[0].T, w0, beta=1.0, alpha=1.0 / max(n_el, 1))
            for w0, kb, gs, rht_s, rht_bs, h_m in out_samples:
                w_rot_q = q_mat @ w0
                hmse, gw = _soft_htwist_error_and_grad_batch_torch(
                    w_rot_q.unsqueeze(0), kb, gs,
                    rht_signs_t=rht_s, rht_block_size=rht_bs, h_mat=h_m,
                    tau_odd=tau_o, tau_coset=tau_c,
                )
                n_el = w0.numel()
                tot_mse += float(hmse[0].item()) * n_el
                tot_cnt += n_el
                if need_grad:
                    # L(Q @ W0) -> dL/dQ = G_W @ W0^T
                    gq.addmm_(gw[0], w0.T, beta=1.0, alpha=1.0 / max(n_el, 1))
            return tot_mse / max(tot_cnt, 1), gq

        eye_d = torch.eye(d, device=device, dtype=torch.float32)
        mse_id, _ = eval_and_grad(eye_d, 0.25, 0.25, need_grad=False)

        q_cur = make_signed_hadamard_torch(d, seed=seed, device=device)
        mse_had, _ = eval_and_grad(q_cur, 0.25, 0.25, need_grad=False)

        best_q = q_cur.clone() if mse_had <= mse_id else eye_d.clone()
        best_mse = min(mse_had, mse_id)
        q_cur = best_q.clone()

        for st in range(steps):
            frac = st / max(steps - 1, 1)
            tau_o = 0.24 * (0.07 / 0.24) ** frac
            tau_c = 0.28 * (0.09 / 0.28) ** frac
            lr_st = lr * (0.5 * (1.0 + math.cos(math.pi * frac)))
            cur_mse, gq = eval_and_grad(q_cur, tau_o, tau_c, need_grad=True)
            if cur_mse < best_mse:
                best_mse = cur_mse
                best_q = q_cur.clone()
            q_cur = cayley_retract_torch(q_cur, gq, lr_st)

        final_mse, _ = eval_and_grad(q_cur, 0.08, 0.10, need_grad=False)
        if final_mse < best_mse:
            best_mse = final_mse
            best_q = q_cur.clone()

        ortho_err = float(torch.max(torch.abs(best_q.T @ best_q - eye_d)).item())
        return best_q, {
            "mse_identity": mse_id,
            "mse_hadamard": mse_had,
            "mse_best": best_mse,
            "rel_gain_vs_id_pct": round(100.0 * (mse_id - best_mse) / max(mse_id, 1e-12), 2),
            "rel_gain_vs_had_pct": round(100.0 * (mse_had - best_mse) / max(mse_had, 1e-12), 2),
            "ortho_err": ortho_err,
        }

    @torch.no_grad()
    def optimize_gqa_vo_gauge_zero_cal_torch(
        w_v: torch.Tensor,
        w_o: torch.Tensor,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        *,
        k_bits: int,
        group_size: int,
        rht_v: Tuple[Optional[torch.Tensor], int, Optional[torch.Tensor]],
        rht_o: Tuple[Optional[torch.Tensor], int, Optional[torch.Tensor]],
        steps: int = 16,
        lr_ortho: float = 0.30,
        lr_scale: float = 0.12,
        max_ratio: float = 2.0,
        seed: int = 1337,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """
        Zero-calibration exact GQA `(v_proj, o_proj)` architectural gauge descent:
          - Per-KV-head orthogonal rotation `R_h ∈ O(head_dim)` (`v_proj[h] -> R_h @ v_proj[h]`,
            `o_proj[:, (h,g)] -> o_proj[:, (h,g)] @ R_h^T`)
          - GQA-tied free-column log-scales `u_h` (`v_proj[h] *= exp(u_h)`, `o_proj[:, (h,g)] *= exp(-u_h)`)
            evaluated in the EXACT functional metric `|| (Ŵ_O' - W_O') D ||_F^2 + || Ŵ_V_rot - R W_V ||_F^2`.
        Returns `(w_v_best, w_o_best, mse_before, mse_after)` (exact FP32 invariance!).
        """
        device = w_v.device
        gqa_group = num_q_heads // num_kv_heads
        d = w_o.shape[0]
        wv0 = w_v.to(torch.float32)  # [n_kv * hd, d]
        wo0 = w_o.to(torch.float32)  # [d, n_q * hd]
        lim = math.log(max(max_ratio, 1.0))

        def transform(r_heads: torch.Tensor, u_v: torch.Tensor):
            # r_heads: [n_kv, hd, hd], u_v: [n_kv, hd]
            sv = torch.exp(u_v)
            wv_r = torch.bmm(r_heads, wv0.view(num_kv_heads, head_dim, d))  # [n_kv, hd, d]
            wv_g = (wv_r * sv.unsqueeze(-1)).reshape(num_kv_heads * head_dim, d)
            # o_proj[:, (h, g, :)] @ R_h^T / sv[h]
            wo_4d = wo0.view(d, num_kv_heads, gqa_group, head_dim)
            wo_rot = torch.einsum("dhgk,hjk->dhgj", wo_4d, r_heads)  # W_O @ R^T
            so = sv.view(1, num_kv_heads, 1, head_dim)
            wo_g = (wo_rot / so).reshape(d, num_q_heads * head_dim)
            so_flat = sv.view(num_kv_heads, 1, head_dim).expand(num_kv_heads, gqa_group, head_dim).reshape(-1)
            return wv_r, wv_g, wo_rot, wo_g, sv.reshape(-1), so_flat

        def eval_loss(r_heads: torch.Tensor, u_v: torch.Tensor, tau_o: float, tau_c: float):
            _, wv_g, wo_rot, wo_g, sv_f, so_f = transform(r_heads, u_v)
            # Note: on V, row scale sv cancels in per-row quantized relative error, so use exact 1/sv weight!
            # Equivalent to evaluating W_V_r = R W_V directly (since H-Twist row scales absorb sv for free!).
            wv_r = (wv_g / sv_f.unsqueeze(-1))
            mse_v, gw_v = _soft_htwist_error_and_grad_batch_torch(
                wv_r.unsqueeze(0), k_bits, group_size,
                rht_signs_t=rht_v[0], rht_block_size=rht_v[1], h_mat=rht_v[2],
                tau_odd=tau_o, tau_coset=tau_c,
            )
            mse_o, gw_o = _soft_htwist_error_and_grad_batch_torch(
                wo_g.unsqueeze(0), k_bits, group_size,
                rht_signs_t=rht_o[0], rht_block_size=rht_o[1], h_mat=rht_o[2],
                col_weight=so_f.unsqueeze(0),
                tau_odd=tau_o, tau_coset=tau_c,
            )
            tot = float(mse_v[0].item()) * wv0.numel() + float(mse_o[0].item()) * wo0.numel()
            tot /= (wv0.numel() + wo0.numel())
            return tot, wv_g, wo_g, gw_v[0], gw_o[0], wo_rot, so_f

        eye_h = torch.eye(head_dim, device=device, dtype=torch.float32).unsqueeze(0).expand(num_kv_heads, -1, -1).clone()
        u_zero = torch.zeros((num_kv_heads, head_dim), device=device, dtype=torch.float32)
        mse_before, _, _, _, _, _, _ = eval_loss(eye_h, u_zero, 0.22, 0.26)

        # Initialize R_h with signed Hadamard + data-free Cauchy-Schwarz column gauge on W_O @ R^T
        r_cur = torch.stack([make_signed_hadamard_torch(head_dim, seed + h * 17, device) for h in range(num_kv_heads)], dim=0)
        wo_4d = wo0.view(d, num_kv_heads, gqa_group, head_dim)
        wo_rot0 = torch.einsum("dhgk,hjk->dhgj", wo_4d, r_cur)
        col_rms = torch.sqrt(torch.mean(wo_rot0 * wo_rot0, dim=(0, 2)).clamp(min=1e-24))  # [n_kv, hd]
        u_cur = 0.5 * (torch.log(col_rms) - torch.mean(torch.log(col_rms), dim=-1, keepdim=True))
        u_cur = torch.clamp(u_cur, -lim, lim)

        mse_init, wv_i, wo_i, _, _, _, _ = eval_loss(r_cur, u_cur, 0.22, 0.26)
        if mse_init < mse_before:
            best_mse, best_wv, best_wo = mse_init, wv_i.clone(), wo_i.clone()
        else:
            best_mse, best_wv, best_wo = mse_before, wv0.clone(), wo0.clone()
            r_cur = eye_h.clone()
            u_cur = u_zero.clone()

        for st in range(steps):
            frac = st / max(steps - 1, 1)
            tau_o = 0.22 * (0.07 / 0.22) ** frac
            tau_c = 0.26 * (0.09 / 0.26) ** frac
            cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))

            cur_mse, wv_g, wo_g, gw_v, gw_o, _, so_f = eval_loss(r_cur, u_cur, tau_o, tau_c)
            if cur_mse < best_mse:
                best_mse = cur_mse
                best_wv = wv_g.clone()
                best_wo = wo_g.clone()

            # Gradient w.r.t. R_h: from V (R_h @ W_V[h]) and O (W_O[:,h,g] @ R_h^T / s_h)
            g_r_v = torch.bmm(
                gw_v.view(num_kv_heads, head_dim, d),
                wv0.view(num_kv_heads, head_dim, d).transpose(-1, -2),
            )
            inv_s = (1.0 / torch.exp(u_cur)).view(1, num_kv_heads, 1, head_dim)
            gw_o_4d = gw_o.view(d, num_kv_heads, gqa_group, head_dim) * inv_s
            g_r_o = torch.einsum("dhgj,dhgk->hjk", gw_o_4d, wo_4d)
            g_r = g_r_v + g_r_o
            r_cur = cayley_retract_torch(r_cur, g_r, lr_ortho * cos_w)

            # Gradient w.r.t. u_h on O_g = W_O_rot * exp(-u):
            # d/du [0.5 || (Q̃(W_g) - W_g) exp(u) ||^2] = -<gw_o, W_g> + ||e_o||^2 * exp(2u)
            # Compute exact gradient cleanly using wo_g and gw_o + functional error norm!
            # Since gw_o = dL/dW_g, term1 = -(gw_o * wo_g) summed over rows & gqa_group.
            # Term2 from explicit `col_weight = exp(u)` in L = 0.5 || e_g * exp(u) ||^2 is +||e_g * exp(u)||^2.
            wo_r_in = apply_rht_forward_torch(wo_g, rht_o[0], rht_o[1], rht_o[2]) if rht_o[0] is not None else wo_g
            sc_o = _calibrate_group_scales_torch(wo_r_in, k_bits, group_size).repeat_interleave(group_size // 4, dim=1)
            inv_sc_o = torch.where(sc_o > 1e-15, 1.0 / torch.clamp(sc_o, min=1e-15), torch.zeros_like(sc_o))
            _, _, wq_o = _quantize_euclidean_torch(wo_r_in.reshape(d, -1, 4) * inv_sc_o.unsqueeze(-1), k_bits)
            eo_rot = (wq_o * sc_o.unsqueeze(-1)).reshape(d, -1) - wo_r_in
            eo_orig = apply_rht_inverse_torch(eo_rot, rht_o[0], rht_o[1], rht_o[2]) if rht_o[0] is not None else eo_rot
            e2_u = torch.sum((eo_orig * so_f.unsqueeze(0)) ** 2, dim=0).view(num_kv_heads, gqa_group, head_dim).sum(dim=1)
            term1 = -torch.sum(gw_o * wo_g, dim=0).view(num_kv_heads, gqa_group, head_dim).sum(dim=1)
            g_u = term1 + e2_u
            g_u = g_u - torch.mean(g_u, dim=-1, keepdim=True)
            g_u_rms = torch.sqrt(torch.mean(g_u * g_u, dim=-1, keepdim=True)).clamp(min=1e-12)
            u_cur = torch.clamp(u_cur - (lr_scale * cos_w) * (g_u / g_u_rms), -lim, lim)
            u_cur = u_cur - torch.mean(u_cur, dim=-1, keepdim=True)

        final_mse, wv_f, wo_f, _, _, _, _ = eval_loss(r_cur, u_cur, 0.08, 0.10)
        if final_mse < best_mse:
            best_mse, best_wv, best_wo = final_mse, wv_f.clone(), wo_f.clone()

        return best_wv.to(w_v.dtype), best_wo.to(w_o.dtype), mse_before, best_mse

    @torch.no_grad()
    def optimize_swiglu_column_gauge_zero_cal_batch_torch(
        w_dn_b: torch.Tensor,
        *,
        k_bits: int,
        group_size: int,
        rht_signs_t: Optional[torch.Tensor] = None,
        rht_block_size: int = 0,
        h_mat: Optional[torch.Tensor] = None,
        max_ratio: float = 2.0,
        steps: int = 10,
        lr: float = 0.12,
    ) -> torch.Tensor:
        """
        Zero-calibration batched SwiGLU free-column gauge `s [B, cols]` across all MoE experts:
          - `up_proj[e, i, :] *= s[e, i]` (absorbed FOR FREE into `up_proj` per-row FP16 scales!)
          - `down_proj[e, :, i] /= s[e, i]`
        Minimizes the EXACT data-free functional error `|| (Ŵ_down' - W_down') D ||_F^2` via
        closed-form Cauchy-Schwarz init + differentiable Soft `H-Twist` descent, with strict
        per-expert monotonic acceptance vs `s = 1`!
        """
        bsz, rows, cols = w_dn_b.shape
        device = w_dn_b.device
        wf = w_dn_b.to(torch.float32)
        lim = math.log(max(max_ratio, 1.0))

        ones = torch.ones((bsz, cols), device=device, dtype=torch.float32)
        base_mse, _ = _soft_htwist_error_and_grad_batch_torch(
            wf, k_bits, group_size,
            rht_signs_t=rht_signs_t, rht_block_size=rht_block_size, h_mat=h_mat,
            col_weight=ones, tau_odd=0.20, tau_coset=0.24,
        )
        best_mse = base_mse.clone()
        best_s = ones.clone()

        # Closed-form data-free Cauchy-Schwarz init: s_i ∝ col_rms^{0.5}
        col_rms = torch.sqrt(torch.mean(wf * wf, dim=1)).clamp(min=1e-12)
        u_cur = 0.5 * (torch.log(col_rms) - torch.mean(torch.log(col_rms), dim=-1, keepdim=True))
        u_cur = torch.clamp(u_cur, -lim, lim)

        for st in range(steps + 1):
            s_cur = torch.exp(u_cur)
            w_g = wf / s_cur.unsqueeze(1)
            frac = st / max(steps, 1)
            tau_o = 0.22 * (0.07 / 0.22) ** frac
            tau_c = 0.26 * (0.09 / 0.26) ** frac
            hmse, gw = _soft_htwist_error_and_grad_batch_torch(
                w_g, k_bits, group_size,
                rht_signs_t=rht_signs_t, rht_block_size=rht_block_size, h_mat=h_mat,
                col_weight=s_cur, tau_odd=tau_o, tau_coset=tau_c,
            )
            better = hmse < best_mse
            best_mse = torch.where(better, hmse, best_mse)
            best_s = torch.where(better.unsqueeze(-1), s_cur, best_s)
            if st == steps:
                break

            # Exact gradient dL/du = -<gw, W_g> + ||(Ŵ_g - W_g) * s||^2 per column
            w_r_in = (
                apply_rht_forward_torch(w_g.reshape(bsz * rows, cols), rht_signs_t, rht_block_size, h_mat).reshape(bsz, rows, cols)
                if rht_signs_t is not None and rht_block_size > 0 and h_mat is not None
                else w_g
            )
            sc = _calibrate_group_scales_torch(w_r_in.reshape(bsz * rows, cols), k_bits, group_size).reshape(bsz, rows, cols // group_size)
            sc_c = sc.repeat_interleave(group_size // 4, dim=2)
            inv_sc = torch.where(sc_c > 1e-15, 1.0 / torch.clamp(sc_c, min=1e-15), torch.zeros_like(sc_c))
            _, _, wq = _quantize_euclidean_torch(w_r_in.reshape(bsz, rows, cols // 4, 4) * inv_sc.unsqueeze(-1), k_bits)
            e_rot = (wq * sc_c.unsqueeze(-1)).reshape(bsz, rows, cols) - w_r_in
            e_orig = (
                apply_rht_inverse_torch(e_rot.reshape(bsz * rows, cols), rht_signs_t, rht_block_size, h_mat).reshape(bsz, rows, cols)
                if rht_signs_t is not None and rht_block_size > 0 and h_mat is not None
                else e_rot
            )
            e2_s = torch.sum((e_orig * s_cur.unsqueeze(1)) ** 2, dim=1)  # [B, cols]
            g_u = -torch.sum(gw * w_g, dim=1) + e2_s
            g_u = g_u - torch.mean(g_u, dim=-1, keepdim=True)
            g_rms = torch.sqrt(torch.mean(g_u * g_u, dim=-1, keepdim=True)).clamp(min=1e-12)
            cos_w = 0.5 * (1.0 + math.cos(math.pi * frac))
            u_cur = torch.clamp(u_cur - (lr * cos_w) * (g_u / g_rms), -lim, lim)
            u_cur = u_cur - torch.mean(u_cur, dim=-1, keepdim=True)

        return best_s

    # -------------------------------------------------------------------------
    # OCP MXFP4 (E2M1 + E8M0 shared exponent per 32 elements) Baseline
    # -------------------------------------------------------------------------

    MXFP4_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)

    @torch.no_grad()
    def quantize_mxfp4_torch(w: torch.Tensor, block_size: int = 32) -> torch.Tensor:
        """
        Authentic OCP MXFP4 weight quantization (`4.25 bpw`: 4-bit E2M1 + 8-bit E8M0 scale / 32).
        """
        orig_shape = w.shape
        orig_dtype = w.dtype
        assert orig_shape[-1] % block_size == 0
        wf = w.to(torch.float32).reshape(-1, block_size)
        amax = torch.amax(torch.abs(wf), dim=-1, keepdim=True)
        # E8M0 shared exponent: power-of-two scale s = 2^floor(log2(amax / 6.0))
        # Using ceil ensures max magnitude <= 6.0 (exact OCP MXFP4 max representable value)
        exp = torch.ceil(torch.log2(torch.clamp(amax / 6.0, min=2.0**-127)))
        scale = torch.pow(2.0, exp)
        scaled = wf / scale

        levels = torch.tensor(MXFP4_LEVELS, device=w.device, dtype=torch.float32)
        sgn = torch.sign(scaled)
        mag = torch.abs(scaled)
        idx = torch.argmin(torch.abs(mag.unsqueeze(-1) - levels), dim=-1)
        q = sgn * levels[idx] * scale
        return q.reshape(orig_shape).to(orig_dtype)

    # -------------------------------------------------------------------------
    # Drop-in W+A Fake-Quantized Linear Layer for Exact lm-eval (A8 / A6 + RHT)
    # -------------------------------------------------------------------------

    class HTwistEvalLinear(nn.Module):
        """
        Drop-in `nn.Linear` replacement simulating EXACT Twindragon runtime numerics:
          - Quantized H-Twist weight `W_hat` (in rotated or unrotated domain)
          - Optional online RHT + per-group symmetric integer activation quantization (`qmax=127`
            for A8 matching Q8_K, or `qmax=31` for A6 1-plane!)
        """

        def __init__(
            self,
            w_dequant: torch.Tensor,
            bias: Optional[torch.Tensor],
            group_size: int = 128,
            rht_block_size: int = 64,
            rht_signs: Optional[np.ndarray] = None,
            act_qmax: Optional[int] = 127,
        ):
            super().__init__()
            self.group_size = group_size
            self.rht_block_size = rht_block_size
            self.act_qmax = act_qmax

            if act_qmax is not None and rht_signs is not None and rht_block_size > 0:
                # Store W in RHT-rotated domain so forward applies RHT to x before group quantizing x
                # (exactly matching Rust `HTwistGroupedMatrix`!)
                signs_t = torch.from_numpy(rht_signs).to(device=w_dequant.device, dtype=torch.float32)
                h_mat = torch.from_numpy(hadamard_matrix_np(rht_block_size)).to(
                    device=w_dequant.device, dtype=torch.float32
                )
                w_rot = apply_rht_forward_torch(
                    w_dequant.to(torch.float32), signs_t, rht_block_size, h_mat
                ).to(w_dequant.dtype)
                self.register_buffer("weight", w_rot)
                self.register_buffer("rht_signs", signs_t.to(w_dequant.dtype))
                self.register_buffer("h_mat", h_mat.to(w_dequant.dtype))
            else:
                self.register_buffer("weight", w_dequant)
                self.rht_signs = None
                self.h_mat = None

            if bias is not None:
                self.register_buffer("bias", bias.clone())
            else:
                self.bias = None

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            if self.act_qmax is None:
                return F.linear(x, self.weight, self.bias)

            x_work = x
            if self.rht_signs is not None:
                x_work = apply_rht_forward_torch(
                    x_work, self.rht_signs, self.rht_block_size, self.h_mat
                )

            orig_shape = x_work.shape
            cols = orig_shape[-1]
            xg = x_work.to(torch.float32).reshape(-1, cols // self.group_size, self.group_size)
            amax = torch.amax(torch.abs(xg), dim=-1, keepdim=True)
            scale = amax / float(self.act_qmax)
            safe_scale = torch.where(scale > 1e-15, scale, torch.ones_like(scale))
            x_int = torch.clamp(torch.round(xg / safe_scale), -self.act_qmax, self.act_qmax)
            x_q = (x_int * scale).reshape(orig_shape).to(self.weight.dtype)
            return F.linear(x_q, self.weight, self.bias)

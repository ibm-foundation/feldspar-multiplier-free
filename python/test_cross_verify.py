#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Cross-verification suite for `python/twindragon_htwist.py`:
  1. SplitMix64 RHT sign determinism & block-FWHT exact orthogonality
  2. Block-4 LDL^T exact Hessian reconstruction
  3. Zero-copy `HTwistBlockedMatrix` packing + T16 select-add bit-exact int64 matvec (K=2,3,4)
  4. Full Block-4 LDLQ H-Twist PTQ (RTN vs LDLQ+RHT SQNR verification)
  5. Optional PyTorch vs NumPy equivalence check (when `torch` is installed)
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import twindragon_htwist as fh  # noqa: E402


def verify_rht() -> None:
    signs = fh.generate_rht_signs_np(256, 0xF31D0003)
    assert set(np.unique(signs)).issubset({-1, 1})
    rng = np.random.default_rng(12345)
    x = rng.standard_normal((16, 256))
    y = fh.apply_rht_forward_np(x, signs, 64)
    x_rec = fh.apply_rht_inverse_np(y, signs, 64)
    err = float(np.max(np.abs(x - x_rec)))
    assert err < 1e-12, f"RHT roundtrip error {err}"
    # Check norm preservation
    norm_err = float(np.max(np.abs(np.sum(x * x, axis=-1) - np.sum(y * y, axis=-1))))
    assert norm_err < 1e-11, f"RHT norm error {norm_err}"
    print(f"[PASS] RHT orthogonality & SplitMix64 signs (max err={err:.2e})")


def verify_block4_ldl() -> None:
    rng = np.random.default_rng(2026)
    k = 64
    a = rng.standard_normal((128, k))
    h = (a.T @ a) / 128.0
    damp_ratio = 0.05
    d_blocks, l_blocks = fh.block4_ldl_np(h, damp_ratio=damp_ratio)
    chunks = k // 4

    # Reconstruct L D L^T
    l_mat = np.eye(k, dtype=np.float64)
    d_mat = np.zeros((k, k), dtype=np.float64)
    for c in range(chunks):
        d_mat[4 * c : 4 * c + 4, 4 * c : 4 * c + 4] = d_blocks[c]
        for j in range(c + 1, chunks):
            l_mat[4 * j : 4 * j + 4, 4 * c : 4 * c + 4] = l_blocks[j, c]

    h_damp = h.copy()
    damp = max(damp_ratio * abs(float(np.mean(np.diag(h)))), 1e-8)
    h_damp[np.arange(k), np.arange(k)] += damp
    recon = l_mat @ d_mat @ l_mat.T
    err = float(np.max(np.abs(recon - h_damp)))
    assert err < 1e-10, f"Block-4 LDL^T reconstruction error {err}"
    print(f"[PASS] Block-4 LDL^T exact reconstruction (max err={err:.2e})")


def verify_blocked_packing_and_t16_bit_exact() -> None:
    rng = np.random.default_rng(777)
    for k_bits in (2, 3, 4):
        max_odd = (1 << k_bits) - 1
        levels = 1 << k_bits
        for rows, chunks in ((17, 13), (32, 64), (65, 37)):
            u = rng.integers(0, levels, size=(rows, chunks, 4), dtype=np.int32)
            q_odd = 2 * u - max_odd
            twists = rng.integers(0, 2, size=(rows, chunks), dtype=np.uint8)
            x = rng.integers(-32767, 32768, size=(chunks, 4), dtype=np.int32)

            # Direct decoded integer weights w = beta^t * q_odd
            w_direct = np.where(
                twists[..., None] == 1,
                fh._mul_beta_np(q_odd.astype(np.int64)),
                q_odd.astype(np.int64),
            )
            ref = np.sum(w_direct * x[None, :, :].astype(np.int64), axis=(1, 2))

            # Pack into exact Rust HTwistBlockedMatrix layout & evaluate via T16 select-add
            nibs, twists_u32 = fh.pack_htwist_blocked_np(q_odd, twists, k_bits)
            t16_all = np.stack([fh.build_htwist_table16_np(x[c]) for c in range(chunks)], axis=0)
            planes = chunks if k_bits == 2 else (((chunks + 1) // 2) * 3 if k_bits == 3 else chunks * 2)

            out = np.zeros(rows, dtype=np.int64)
            for r in range(rows):
                b = r >> 5
                lane = r & 31
                nib_blk = b * planes * 32
                tw_blk = b * chunks
                acc = np.int64(0)
                for c in range(chunks):
                    tw_off = int(((twists_u32[tw_blk + c] >> lane) & 1) << 3)
                    if k_bits == 2:
                        n01 = int(nibs[nib_blk + c * 32 + lane])
                        ns = (n01 & 0xF, n01 >> 4)
                    elif k_bits == 3:
                        pair = c >> 1
                        is_odd = c & 1
                        p_off = nib_blk + pair * 3 * 32
                        n01 = int(nibs[p_off + is_odd * 32 + lane])
                        n2p = int(nibs[p_off + 2 * 32 + lane])
                        n2 = (n2p >> 4) if is_odd else (n2p & 0xF)
                        ns = (n01 & 0xF, n01 >> 4, n2)
                    else:
                        n01 = int(nibs[nib_blk + (2 * c) * 32 + lane])
                        n23 = int(nibs[nib_blk + (2 * c + 1) * 32 + lane])
                        ns = (n01 & 0xF, n01 >> 4, n23 & 0xF, n23 >> 4)
                    t16 = t16_all[c]
                    for ki, nib in enumerate(ns):
                        raw = int(t16[tw_off | (nib & 7)])
                        val = -raw if (nib & 8) else raw
                        acc += np.int64(val) << ki
                out[r] = acc

            assert np.array_equal(out, ref), f"Bit-exact mismatch K={k_bits} {rows}x{chunks}"
    print("[PASS] HTwistBlockedMatrix packing + T16 select-add bit-exact int64 (K=2,3,4)")


def verify_ptq_sqnr() -> None:
    rng = np.random.default_rng(42)
    rows, cols = 64, 128
    # Synthetic correlated activation Hessian + heavy-tailed weights
    x_cal = rng.standard_normal((256, cols))
    x_cal[:, ::16] *= 4.0
    h = (x_cal.T @ x_cal) / 256.0
    w = rng.standard_normal((rows, cols)) * 0.02

    def h_sqnr(w_orig: np.ndarray, w_hat: np.ndarray) -> float:
        diff = w_orig - w_hat
        sig = float(np.sum((w_orig @ h) * w_orig))
        err = float(np.sum((diff @ h) * diff))
        return 10.0 * math.log10(sig / max(err, 1e-30))

    for k_bits, min_db in ((2, 12.0), (3, 18.0), (4, 24.0)):
        res_rtn = fh.quantize_htwist_np(w, k_bits=k_bits, group_size=64, hessian=None, rht_block_size=64)
        res_ldlq = fh.quantize_htwist_np(w, k_bits=k_bits, group_size=64, hessian=h, rht_block_size=64)
        db_rtn = h_sqnr(w, res_rtn.w_dequant.astype(np.float64))
        db_ldlq = h_sqnr(w, res_ldlq.w_dequant.astype(np.float64))
        assert db_ldlq > db_rtn, f"LDLQ ({db_ldlq:.2f} dB) should beat RTN ({db_rtn:.2f} dB) at K={k_bits}"
        assert db_ldlq > min_db, f"Unexpectedly low H-SQNR {db_ldlq:.2f} dB at K={k_bits}"
        print(
            f"[PASS] H{k_bits}-Twist PTQ ({res_ldlq.bits_per_weight():.2f} bpw): "
            f"RTN={db_rtn:.2f} dB -> Block-4 LDLQ+RHT={db_ldlq:.2f} dB (+{db_ldlq - db_rtn:.2f} dB)"
        )

        if fh.HAS_TORCH:
            import torch

            w_t = torch.from_numpy(w)
            h_t = torch.from_numpy(h)
            prep = fh.prepare_hessian_torch(h_t, rht_block_size=64, rht_seed=0xF31D0003, damp_ratio=0.05)
            res_t = fh.quantize_htwist_torch(
                w_t, k_bits=k_bits, group_size=64, prepared_h=prep, compute_dtype=torch.float64, return_packed=True
            )
            diff = float(np.max(np.abs(res_t.w_dequant - res_ldlq.w_dequant)))
            assert diff < 1e-5, f"Torch vs NumPy diff {diff}"
            print(f"[PASS] PyTorch vs NumPy H{k_bits}-Twist LDLQ exact match (max diff={diff:.2e})")


def verify_dot_packing_roundtrip() -> None:
    from export_tdgn import pack_htwist_dot_np

    rng = np.random.default_rng(999)
    for k_bits in (2, 3, 4, 5):
        max_odd = (1 << k_bits) - 1
        levels = 1 << k_bits
        for rows, chunks in ((17, 64), (32, 128), (9, 37)):
            u = rng.integers(0, levels, size=(rows, chunks, 4), dtype=np.int32)
            q_odd = 2 * u - max_odd
            twists = rng.integers(0, 2, size=(rows, chunks), dtype=np.uint8)
            raw, num_blocks, qs_b, stride = pack_htwist_dot_np(q_odd, twists, k_bits)
            buf = np.frombuffer(raw, dtype=np.uint8).reshape(rows, num_blocks, stride)
            for r in range(rows):
                for b in range(num_blocks):
                    blk = buf[r, b]
                    qs = blk[:qs_b]
                    tw_u64 = int.from_bytes(blk[qs_b:stride].tobytes(), "little")
                    u_dec = np.zeros(256, dtype=np.int32)
                    if k_bits in (2, 3):
                        for g in range(4):
                            for i in range(16):
                                byte = int(qs[g * 16 + i])
                                u_dec[g * 64 + i] = byte & 3
                                u_dec[g * 64 + 16 + i] = (byte >> 2) & 3
                                u_dec[g * 64 + 32 + i] = (byte >> 4) & 3
                                u_dec[g * 64 + 48 + i] = (byte >> 6) & 3
                        if k_bits == 3:
                            for h in range(2):
                                for i in range(16):
                                    byte = int(qs[64 + h * 16 + i])
                                    for p in range(8):
                                        u_dec[h * 128 + p * 16 + i] |= ((byte >> p) & 1) << 2
                    else:
                        for g in range(8):
                            for i in range(16):
                                byte = int(qs[g * 16 + i])
                                u_dec[g * 32 + i] = byte & 0xF
                                u_dec[g * 32 + 16 + i] = (byte >> 4) & 0xF
                        if k_bits == 5:
                            for h in range(2):
                                for i in range(16):
                                    byte = int(qs[128 + h * 16 + i])
                                    for p in range(8):
                                        u_dec[h * 128 + p * 16 + i] |= ((byte >> p) & 1) << 4
                    for c in range(64):
                        gc = b * 64 + c
                        if gc < chunks:
                            assert ((tw_u64 >> c) & 1) == twists[r, gc]
                            assert np.array_equal(u_dec[4 * c : 4 * c + 4], u[r, gc])
    print("[PASS] HTwistDotMatrix 256-weight super-block packing bit-exact (K=2,3,4,5)")


if __name__ == "__main__":
    verify_rht()
    verify_block4_ldl()
    verify_blocked_packing_and_t16_bit_exact()
    verify_dot_packing_roundtrip()
    verify_ptq_sqnr()
    print("\nAll Twindragon Python cross-verification checks passed!")

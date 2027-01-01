// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Bit-exact multiplier-free Arm NEON (`aarch64`) kernels for Twindragon v0.2 `H-Twist` (`K ∈ {2, 3, 4}`).
//!
//! Optimized for Apple Silicon (M1–M4) and AArch64 servers:
//! - **Signed `T32` 2-register LUT (`vqtbl2q_s8` / `vqtbl2q_u8`)**: packs `[+T16[0..8], -T16[0..8]]`
//!   and `[+T16[8..16], -T16[8..16]]` so every nibble lookup resolves twist, magnitude, AND sign in
//!   2 NEON instructions (`vorrq_u8` + `vqtbl2q`), eliminating per-nibble `vtstq`/`vnegq`/`vbslq`.
//! - **Fused widen-and-shift**: uses `vaddw_s8`/`vaddw_high_s8` (`saddw`/`saddw2`) for `k = 0` and
//!   `vshll_n_s8`/`vshll_high_n_s8` (`sshll`/`sshll2`) for `k = 1..3` in `mode 0` (`A6 1p`).
//! - **64-row register-resident tiling**: processes two 32-row blocks simultaneously per chunk so
//!   `T32` tables are loaded ONCE across 64 rows, keeping all 64 `i16` accumulators live in 8 NEON
//!   registers (`v0..v31`) and saturating Apple Silicon's 4 parallel SIMD pipes.
//! - **ZERO vector multiply instructions** in the select-add core, bit-exact `i64` output!

#![cfg(target_arch = "aarch64")]

use std::arch::aarch64::*;

use crate::htwist::{
    build_htwist_tile_planes, prepare_grouped_planes, HTwistBlockedMatrix, HTwistGroupedMatrix,
    HTwistPlanes16, TILE_CHUNKS,
};

/// Pre-expanded 32-entry signed lookup tables for one chunk on Arm NEON (`vqtbl2q`).
/// Index `idx = nib | (twist << 4) ∈ 0..32`:
/// - `0..8`:   `+T16[0..8]`  (twist = 0, sign = +)
/// - `8..16`:  `-T16[0..8]`  (twist = 0, sign = -)
/// - `16..24`: `+T16[8..16]` (twist = 1, sign = +)
/// - `24..32`: `-T16[8..16]` (twist = 1, sign = -)
#[derive(Copy, Clone, Default)]
#[repr(align(32))]
struct NeonT32 {
    /// Low byte plane `[0..16]` = twist 0 (+/-), `[16..32]` = twist 1 (+/-).
    lo: [u8; 32],
    /// High byte plane (used in modes 1 & 2, where `|T16| <= 32767`).
    hi: [u8; 32],
}

/// Build `NeonT32` tables for every chunk once per matvec (amortized across all row blocks).
fn build_neon_t32(all_planes: &[HTwistPlanes16]) -> Vec<NeonT32> {
    let mut out = vec![NeonT32::default(); all_planes.len()];
    for (dst, p) in out.iter_mut().zip(all_planes.iter()) {
        for i in 0..8 {
            let v0 = ((p.b0[i] as u16) | ((p.b1[i] as u16) << 8)) as i16;
            let nv0 = v0.wrapping_neg();
            dst.lo[i] = v0 as u8;
            dst.hi[i] = (v0 >> 8) as u8;
            dst.lo[8 + i] = nv0 as u8;
            dst.hi[8 + i] = (nv0 >> 8) as u8;

            let v1 = ((p.b0[8 + i] as u16) | ((p.b1[8 + i] as u16) << 8)) as i16;
            let nv1 = v1.wrapping_neg();
            dst.lo[16 + i] = v1 as u8;
            dst.hi[16 + i] = (v1 >> 8) as u8;
            dst.lo[24 + i] = nv1 as u8;
            dst.hi[24 + i] = (nv1 >> 8) as u8;
        }
    }
    out
}

/// Single-threaded Arm NEON bit-exact `H-Twist` matvec (`K ∈ {2, 3, 4}`).
pub fn matvec_htwist_neon(mat: &HTwistBlockedMatrix, x: &[i32], out: &mut [i64]) {
    matvec_htwist_neon_par(mat, x, out, 1);
}

/// Multi-threaded Arm NEON bit-exact `H-Twist` matvec (`K ∈ {2, 3, 4}`).
pub fn matvec_htwist_neon_par(
    mat: &HTwistBlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);

    let num_tiles = (mat.chunks + TILE_CHUNKS - 1) / TILE_CHUNKS;
    let mut all_planes = vec![HTwistPlanes16::default(); mat.chunks];
    let mut tile_modes = Vec::with_capacity(num_tiles);
    let mut c0 = 0;
    while c0 < mat.chunks {
        let len = (mat.chunks - c0).min(TILE_CHUNKS);
        let mode = build_htwist_tile_planes(x, c0, len, &mut all_planes[c0..c0 + len]);
        tile_modes.push(mode);
        c0 += len;
    }
    let neon_t32 = build_neon_t32(&all_planes);

    let total_blocks = mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
    if threads == 1 {
        unsafe {
            match mat.k_bits {
                2 => matvec_htwist_neon_worker::<2>(
                    mat, &all_planes, &neon_t32, &tile_modes, out, 0, total_blocks, 0,
                ),
                3 => matvec_htwist_neon_worker::<3>(
                    mat, &all_planes, &neon_t32, &tile_modes, out, 0, total_blocks, 0,
                ),
                4 => matvec_htwist_neon_worker::<4>(
                    mat, &all_planes, &neon_t32, &tile_modes, out, 0, total_blocks, 0,
                ),
                _ => unreachable!(),
            }
        }
        return;
    }

    // Align per-thread splits to pairs of 32-row blocks (64 rows) whenever possible
    let align = if total_blocks >= threads * 2 { 64 } else { 32 };
    crate::pool::parallel_for_mut(out, align, threads, |r0, r1, out_chunk| unsafe {
        let b0 = r0 / 32;
        let b1 = ((r1 + 31) / 32).min(total_blocks);
        match mat.k_bits {
            2 => matvec_htwist_neon_worker::<2>(
                mat, &all_planes, &neon_t32, &tile_modes, out_chunk, b0, b1, r0,
            ),
            3 => matvec_htwist_neon_worker::<3>(
                mat, &all_planes, &neon_t32, &tile_modes, out_chunk, b0, b1, r0,
            ),
            4 => matvec_htwist_neon_worker::<4>(
                mat, &all_planes, &neon_t32, &tile_modes, out_chunk, b0, b1, r0,
            ),
            _ => unreachable!(),
        }
    });
}

/// Expand a 32-bit twist mask into two 16-byte vectors where byte `r` is `flag` (`0x10` for `T32`
/// or `0x08` for `T16`) if bit `r` is set, else `0x00`.
#[inline(always)]
unsafe fn expand_twist_mask32(
    tw32: u32,
    byte_sel_lo: uint8x16_t,
    byte_sel_hi: uint8x16_t,
    bit_mask: uint8x16_t,
    flag: uint8x16_t,
) -> (uint8x16_t, uint8x16_t) {
    let v = vreinterpretq_u8_u32(vdupq_n_u32(tw32));
    let s0 = vqtbl1q_u8(v, byte_sel_lo);
    let s1 = vqtbl1q_u8(v, byte_sel_hi);
    (
        vandq_u8(vtstq_u8(s0, bit_mask), flag),
        vandq_u8(vtstq_u8(s1, bit_mask), flag),
    )
}

/// Load nibble planes for 16 rows (`half_off` = 0 or 16).
#[inline(always)]
unsafe fn load_chunk_nibs_16<const K: usize>(
    nib_blk: *const u8,
    c: usize,
    half_off: usize,
    mask_nib: uint8x16_t,
) -> [uint8x16_t; 4] {
    let z = vdupq_n_u8(0);
    match K {
        2 => {
            let n01 = vld1q_u8(nib_blk.add(c * 32 + half_off));
            [vandq_u8(n01, mask_nib), vshrq_n_u8::<4>(n01), z, z]
        }
        3 => {
            let pair = c >> 1;
            let is_odd = c & 1;
            let p_off = pair * 3 * 32 + half_off;
            let n01 = vld1q_u8(nib_blk.add(p_off + is_odd * 32));
            let n2p = vld1q_u8(nib_blk.add(p_off + 2 * 32));
            let n2 = if is_odd == 0 {
                vandq_u8(n2p, mask_nib)
            } else {
                vshrq_n_u8::<4>(n2p)
            };
            [vandq_u8(n01, mask_nib), vshrq_n_u8::<4>(n01), n2, z]
        }
        4 => {
            let n01 = vld1q_u8(nib_blk.add((2 * c) * 32 + half_off));
            let n23 = vld1q_u8(nib_blk.add((2 * c + 1) * 32 + half_off));
            [
                vandq_u8(n01, mask_nib),
                vshrq_n_u8::<4>(n01),
                vandq_u8(n23, mask_nib),
                vshrq_n_u8::<4>(n23),
            ]
        }
        _ => unreachable!(),
    }
}

/// Mode 0 (`|T16| <= 127`, 1-plane `i8` -> `i16` accumulators) for 16 rows using signed `T32`.
/// Uses `vqtbl2q_s8` + `vaddw_s8`/`vshll_n_s8` — ZERO multiplies, ZERO branchless sign negates!
#[inline(always)]
unsafe fn accum_chunk_mode0_16<const K: usize>(
    nib_blk: *const u8,
    c: usize,
    half_off: usize,
    tw16: uint8x16_t,
    t32: int8x16x2_t,
    mask_nib: uint8x16_t,
    a_lo: &mut int16x8_t,
    a_hi: &mut int16x8_t,
) {
    let ns = load_chunk_nibs_16::<K>(nib_blk, c, half_off, mask_nib);
    let s0 = vqtbl2q_s8(t32, vorrq_u8(ns[0], tw16));
    let mut lo = vaddw_s8(*a_lo, vget_low_s8(s0));
    let mut hi = vaddw_high_s8(*a_hi, s0);

    let s1 = vqtbl2q_s8(t32, vorrq_u8(ns[1], tw16));
    lo = vaddq_s16(lo, vshll_n_s8::<1>(vget_low_s8(s1)));
    hi = vaddq_s16(hi, vshll_high_n_s8::<1>(s1));

    if K >= 3 {
        let s2 = vqtbl2q_s8(t32, vorrq_u8(ns[2], tw16));
        lo = vaddq_s16(lo, vshll_n_s8::<2>(vget_low_s8(s2)));
        hi = vaddq_s16(hi, vshll_high_n_s8::<2>(s2));
    }
    if K == 4 {
        let s3 = vqtbl2q_s8(t32, vorrq_u8(ns[3], tw16));
        lo = vaddq_s16(lo, vshll_n_s8::<3>(vget_low_s8(s3)));
        hi = vaddq_s16(hi, vshll_high_n_s8::<3>(s3));
    }
    *a_lo = lo;
    *a_hi = hi;
}

/// Signed `T32` 2-plane `i16` lookup for 16 rows (5 instructions, zero sign-negate overhead).
#[inline(always)]
unsafe fn lookup_nib_2p_t32_16(
    nib: uint8x16_t,
    tw16: uint8x16_t,
    t32_lo: uint8x16x2_t,
    t32_hi: uint8x16x2_t,
) -> (int16x8_t, int16x8_t) {
    let idx = vorrq_u8(nib, tw16);
    let b0 = vqtbl2q_u8(t32_lo, idx);
    let b1 = vqtbl2q_u8(t32_hi, idx);
    (
        vreinterpretq_s16_u8(vzip1q_u8(b0, b1)),
        vreinterpretq_s16_u8(vzip2q_u8(b0, b1)),
    )
}

/// Mode 1 (`|T16| <= 512`, 2-plane `i16` -> `i16` accumulators) for 16 rows using signed `T32`.
#[inline(always)]
unsafe fn accum_chunk_mode1_16<const K: usize>(
    nib_blk: *const u8,
    c: usize,
    half_off: usize,
    tw16: uint8x16_t,
    t32_lo: uint8x16x2_t,
    t32_hi: uint8x16x2_t,
    mask_nib: uint8x16_t,
    a_lo: &mut int16x8_t,
    a_hi: &mut int16x8_t,
) {
    let ns = load_chunk_nibs_16::<K>(nib_blk, c, half_off, mask_nib);
    let (l0, h0) = lookup_nib_2p_t32_16(ns[0], tw16, t32_lo, t32_hi);
    let (l1, h1) = lookup_nib_2p_t32_16(ns[1], tw16, t32_lo, t32_hi);
    let mut sl = vaddq_s16(l0, vshlq_n_s16::<1>(l1));
    let mut sh = vaddq_s16(h0, vshlq_n_s16::<1>(h1));
    if K >= 3 {
        let (l2, h2) = lookup_nib_2p_t32_16(ns[2], tw16, t32_lo, t32_hi);
        sl = vaddq_s16(sl, vshlq_n_s16::<2>(l2));
        sh = vaddq_s16(sh, vshlq_n_s16::<2>(h2));
    }
    if K == 4 {
        let (l3, h3) = lookup_nib_2p_t32_16(ns[3], tw16, t32_lo, t32_hi);
        sl = vaddq_s16(sl, vshlq_n_s16::<3>(l3));
        sh = vaddq_s16(sh, vshlq_n_s16::<3>(h3));
    }
    *a_lo = vaddq_s16(*a_lo, sl);
    *a_hi = vaddq_s16(*a_hi, sh);
}

/// Mode 2 (`|T16| <= 32767`, 2-plane `i16` -> `i32` accumulators) for 16 rows using signed `T32`.
#[inline(always)]
unsafe fn accum_chunk_mode2_16<const K: usize>(
    nib_blk: *const u8,
    c: usize,
    half_off: usize,
    tw16: uint8x16_t,
    t32_lo: uint8x16x2_t,
    t32_hi: uint8x16x2_t,
    mask_nib: uint8x16_t,
    dst32: *mut i32,
) {
    let ns = load_chunk_nibs_16::<K>(nib_blk, c, half_off, mask_nib);
    let mut acc0 = vld1q_s32(dst32);
    let mut acc1 = vld1q_s32(dst32.add(4));
    let mut acc2 = vld1q_s32(dst32.add(8));
    let mut acc3 = vld1q_s32(dst32.add(12));

    let (l0, h0) = lookup_nib_2p_t32_16(ns[0], tw16, t32_lo, t32_hi);
    acc0 = vaddw_s16(acc0, vget_low_s16(l0));
    acc1 = vaddw_high_s16(acc1, l0);
    acc2 = vaddw_s16(acc2, vget_low_s16(h0));
    acc3 = vaddw_high_s16(acc3, h0);

    let (l1, h1) = lookup_nib_2p_t32_16(ns[1], tw16, t32_lo, t32_hi);
    acc0 = vaddq_s32(acc0, vshll_n_s16::<1>(vget_low_s16(l1)));
    acc1 = vaddq_s32(acc1, vshll_high_n_s16::<1>(l1));
    acc2 = vaddq_s32(acc2, vshll_n_s16::<1>(vget_low_s16(h1)));
    acc3 = vaddq_s32(acc3, vshll_high_n_s16::<1>(h1));

    if K >= 3 {
        let (l2, h2) = lookup_nib_2p_t32_16(ns[2], tw16, t32_lo, t32_hi);
        acc0 = vaddq_s32(acc0, vshll_n_s16::<2>(vget_low_s16(l2)));
        acc1 = vaddq_s32(acc1, vshll_high_n_s16::<2>(l2));
        acc2 = vaddq_s32(acc2, vshll_n_s16::<2>(vget_low_s16(h2)));
        acc3 = vaddq_s32(acc3, vshll_high_n_s16::<2>(h2));
    }
    if K == 4 {
        let (l3, h3) = lookup_nib_2p_t32_16(ns[3], tw16, t32_lo, t32_hi);
        acc0 = vaddq_s32(acc0, vshll_n_s16::<3>(vget_low_s16(l3)));
        acc1 = vaddq_s32(acc1, vshll_high_n_s16::<3>(l3));
        acc2 = vaddq_s32(acc2, vshll_n_s16::<3>(vget_low_s16(h3)));
        acc3 = vaddq_s32(acc3, vshll_high_n_s16::<3>(h3));
    }

    vst1q_s32(dst32, acc0);
    vst1q_s32(dst32.add(4), acc1);
    vst1q_s32(dst32.add(8), acc2);
    vst1q_s32(dst32.add(12), acc3);
}

/// 3-plane `i24` -> four `int32x4_t` lookup for 16 rows (full 15-bit+ activation range).
#[inline(always)]
unsafe fn lookup_nib_3p_i32_16(
    nib: uint8x16_t,
    tw8: uint8x16_t,
    t0: uint8x16_t,
    t1: uint8x16_t,
    t2: uint8x16_t,
    mask7: uint8x16_t,
    mask8: uint8x16_t,
) -> (int32x4_t, int32x4_t, int32x4_t, int32x4_t) {
    let idx = vorrq_u8(vandq_u8(nib, mask7), tw8);
    let b0 = vqtbl1q_u8(t0, idx);
    let b1 = vqtbl1q_u8(t1, idx);
    let b2 = vreinterpretq_s8_u8(vqtbl1q_u8(t2, idx));
    let is_neg = vreinterpretq_s8_u8(vtstq_u8(nib, mask8));

    let b0_lo16 = vmovl_u8(vget_low_u8(b0));
    let b0_hi16 = vmovl_high_u8(b0);
    let b1_lo16 = vmovl_u8(vget_low_u8(b1));
    let b1_hi16 = vmovl_high_u8(b1);
    let b2_lo16 = vmovl_s8(vget_low_s8(b2));
    let b2_hi16 = vmovl_high_s8(b2);
    let ng_lo16 = vmovl_s8(vget_low_s8(is_neg));
    let ng_hi16 = vmovl_high_s8(is_neg);

    let assemble = |p0: uint32x4_t, p1: uint32x4_t, p2: int32x4_t, ng: int32x4_t| -> int32x4_t {
        let low16 = vreinterpretq_s32_u32(vorrq_u32(p0, vshlq_n_u32::<8>(p1)));
        let raw = vorrq_s32(low16, vshlq_n_s32::<16>(p2));
        vbslq_s32(vreinterpretq_u32_s32(ng), vnegq_s32(raw), raw)
    };

    let d0 = assemble(
        vmovl_u16(vget_low_u16(b0_lo16)),
        vmovl_u16(vget_low_u16(b1_lo16)),
        vmovl_s16(vget_low_s16(b2_lo16)),
        vmovl_s16(vget_low_s16(ng_lo16)),
    );
    let d1 = assemble(
        vmovl_high_u16(b0_lo16),
        vmovl_high_u16(b1_lo16),
        vmovl_high_s16(b2_lo16),
        vmovl_high_s16(ng_lo16),
    );
    let d2 = assemble(
        vmovl_u16(vget_low_u16(b0_hi16)),
        vmovl_u16(vget_low_u16(b1_hi16)),
        vmovl_s16(vget_low_s16(b2_hi16)),
        vmovl_s16(vget_low_s16(ng_hi16)),
    );
    let d3 = assemble(
        vmovl_high_u16(b0_hi16),
        vmovl_high_u16(b1_hi16),
        vmovl_high_s16(b2_hi16),
        vmovl_high_s16(ng_hi16),
    );
    (d0, d1, d2, d3)
}

#[inline(always)]
unsafe fn flush_i16x8_to_i32(dst: *mut i32, v: int16x8_t) {
    let a0 = vaddw_s16(vld1q_s32(dst), vget_low_s16(v));
    let a1 = vaddw_high_s16(vld1q_s32(dst.add(4)), v);
    vst1q_s32(dst, a0);
    vst1q_s32(dst.add(4), a1);
}

/// Accumulate a tile `[c0..c0+len]` into `out32[0..64]` for TWO adjacent 32-row blocks simultaneously!
/// Loads `T32` ONCE per chunk across all 64 rows, holding 8 `int16x8_t` accumulators live in registers.
#[inline(always)]
unsafe fn accum_tile_64<const K: usize>(
    nib_blk0: *const u8,
    tw_blk0: *const u32,
    nib_blk1: *const u8,
    tw_blk1: *const u32,
    all_planes: &[HTwistPlanes16],
    neon_t32: &[NeonT32],
    c0: usize,
    len: usize,
    mode: u8,
    byte_sel_lo: uint8x16_t,
    byte_sel_hi: uint8x16_t,
    bit_mask: uint8x16_t,
    mask_nib: uint8x16_t,
    mask7: uint8x16_t,
    mask8: uint8x16_t,
    mask16: uint8x16_t,
    out32: &mut [i32; 64],
) {
    *out32 = [0i32; 64];
    let dst = out32.as_mut_ptr();

    let batch_m0: usize = match K {
        2 => 64, // 64 * 3 * 127 = 24,384 <= 32,767
        3 => 32, // 32 * 7 * 127 = 28,448 <= 32,767
        _ => 16, // 16 * 15 * 127 = 30,480 <= 32,767
    };
    let batch_m1: usize = match K {
        2 => 16, // 16 * 3 * 512 = 24,576 <= 32,767
        3 => 8,  //  8 * 7 * 512 = 28,672 <= 32,767
        _ => 4,  //  4 * 15 * 512 = 30,720 <= 32,767
    };

    match mode {
        0 => {
            let mut k = 0usize;
            while k < len {
                let sub = (len - k).min(batch_m0);
                // All 64 rows live in 8 NEON `int16x8_t` registers!
                let mut a0 = vdupq_n_s16(0);
                let mut a1 = vdupq_n_s16(0);
                let mut a2 = vdupq_n_s16(0);
                let mut a3 = vdupq_n_s16(0);
                let mut a4 = vdupq_n_s16(0);
                let mut a5 = vdupq_n_s16(0);
                let mut a6 = vdupq_n_s16(0);
                let mut a7 = vdupq_n_s16(0);

                for j in 0..sub {
                    let c = c0 + k + j;
                    let pt = neon_t32.get_unchecked(c).lo.as_ptr() as *const i8;
                    let t32 = int8x16x2_t(vld1q_s8(pt), vld1q_s8(pt.add(16)));

                    let (tw00, tw01) = expand_twist_mask32(
                        *tw_blk0.add(c),
                        byte_sel_lo,
                        byte_sel_hi,
                        bit_mask,
                        mask16,
                    );
                    accum_chunk_mode0_16::<K>(nib_blk0, c, 0, tw00, t32, mask_nib, &mut a0, &mut a1);
                    accum_chunk_mode0_16::<K>(nib_blk0, c, 16, tw01, t32, mask_nib, &mut a2, &mut a3);

                    let (tw10, tw11) = expand_twist_mask32(
                        *tw_blk1.add(c),
                        byte_sel_lo,
                        byte_sel_hi,
                        bit_mask,
                        mask16,
                    );
                    accum_chunk_mode0_16::<K>(nib_blk1, c, 0, tw10, t32, mask_nib, &mut a4, &mut a5);
                    accum_chunk_mode0_16::<K>(nib_blk1, c, 16, tw11, t32, mask_nib, &mut a6, &mut a7);
                }

                flush_i16x8_to_i32(dst, a0);
                flush_i16x8_to_i32(dst.add(8), a1);
                flush_i16x8_to_i32(dst.add(16), a2);
                flush_i16x8_to_i32(dst.add(24), a3);
                flush_i16x8_to_i32(dst.add(32), a4);
                flush_i16x8_to_i32(dst.add(40), a5);
                flush_i16x8_to_i32(dst.add(48), a6);
                flush_i16x8_to_i32(dst.add(56), a7);
                k += sub;
            }
        }
        1 => {
            let mut k = 0usize;
            while k < len {
                let sub = (len - k).min(batch_m1);
                let mut a0 = vdupq_n_s16(0);
                let mut a1 = vdupq_n_s16(0);
                let mut a2 = vdupq_n_s16(0);
                let mut a3 = vdupq_n_s16(0);
                let mut a4 = vdupq_n_s16(0);
                let mut a5 = vdupq_n_s16(0);
                let mut a6 = vdupq_n_s16(0);
                let mut a7 = vdupq_n_s16(0);

                for j in 0..sub {
                    let c = c0 + k + j;
                    let pt = neon_t32.get_unchecked(c);
                    let t32_lo = uint8x16x2_t(
                        vld1q_u8(pt.lo.as_ptr()),
                        vld1q_u8(pt.lo.as_ptr().add(16)),
                    );
                    let t32_hi = uint8x16x2_t(
                        vld1q_u8(pt.hi.as_ptr()),
                        vld1q_u8(pt.hi.as_ptr().add(16)),
                    );

                    let (tw00, tw01) = expand_twist_mask32(
                        *tw_blk0.add(c),
                        byte_sel_lo,
                        byte_sel_hi,
                        bit_mask,
                        mask16,
                    );
                    accum_chunk_mode1_16::<K>(
                        nib_blk0, c, 0, tw00, t32_lo, t32_hi, mask_nib, &mut a0, &mut a1,
                    );
                    accum_chunk_mode1_16::<K>(
                        nib_blk0, c, 16, tw01, t32_lo, t32_hi, mask_nib, &mut a2, &mut a3,
                    );

                    let (tw10, tw11) = expand_twist_mask32(
                        *tw_blk1.add(c),
                        byte_sel_lo,
                        byte_sel_hi,
                        bit_mask,
                        mask16,
                    );
                    accum_chunk_mode1_16::<K>(
                        nib_blk1, c, 0, tw10, t32_lo, t32_hi, mask_nib, &mut a4, &mut a5,
                    );
                    accum_chunk_mode1_16::<K>(
                        nib_blk1, c, 16, tw11, t32_lo, t32_hi, mask_nib, &mut a6, &mut a7,
                    );
                }

                flush_i16x8_to_i32(dst, a0);
                flush_i16x8_to_i32(dst.add(8), a1);
                flush_i16x8_to_i32(dst.add(16), a2);
                flush_i16x8_to_i32(dst.add(24), a3);
                flush_i16x8_to_i32(dst.add(32), a4);
                flush_i16x8_to_i32(dst.add(40), a5);
                flush_i16x8_to_i32(dst.add(48), a6);
                flush_i16x8_to_i32(dst.add(56), a7);
                k += sub;
            }
        }
        2 => {
            for k in 0..len {
                let c = c0 + k;
                let pt = neon_t32.get_unchecked(c);
                let t32_lo = uint8x16x2_t(
                    vld1q_u8(pt.lo.as_ptr()),
                    vld1q_u8(pt.lo.as_ptr().add(16)),
                );
                let t32_hi = uint8x16x2_t(
                    vld1q_u8(pt.hi.as_ptr()),
                    vld1q_u8(pt.hi.as_ptr().add(16)),
                );
                let (tw00, tw01) = expand_twist_mask32(
                    *tw_blk0.add(c),
                    byte_sel_lo,
                    byte_sel_hi,
                    bit_mask,
                    mask16,
                );
                accum_chunk_mode2_16::<K>(nib_blk0, c, 0, tw00, t32_lo, t32_hi, mask_nib, dst);
                accum_chunk_mode2_16::<K>(nib_blk0, c, 16, tw01, t32_lo, t32_hi, mask_nib, dst.add(16));

                let (tw10, tw11) = expand_twist_mask32(
                    *tw_blk1.add(c),
                    byte_sel_lo,
                    byte_sel_hi,
                    bit_mask,
                    mask16,
                );
                accum_chunk_mode2_16::<K>(nib_blk1, c, 0, tw10, t32_lo, t32_hi, mask_nib, dst.add(32));
                accum_chunk_mode2_16::<K>(nib_blk1, c, 16, tw11, t32_lo, t32_hi, mask_nib, dst.add(48));
            }
        }
        _ => {
            let mut b0 = [0i32; 32];
            let mut b1 = [0i32; 32];
            accum_tile_32::<K>(
                nib_blk0, tw_blk0, all_planes, neon_t32, c0, len, mode,
                byte_sel_lo, byte_sel_hi, bit_mask, mask_nib, mask7, mask8, mask16, &mut b0,
            );
            accum_tile_32::<K>(
                nib_blk1, tw_blk1, all_planes, neon_t32, c0, len, mode,
                byte_sel_lo, byte_sel_hi, bit_mask, mask_nib, mask7, mask8, mask16, &mut b1,
            );
            out32[0..32].copy_from_slice(&b0);
            out32[32..64].copy_from_slice(&b1);
        }
    }
}

/// Accumulate a tile `[c0..c0+len]` into `out32[0..32]` for a single 32-row block.
#[inline(always)]
unsafe fn accum_tile_32<const K: usize>(
    nib_blk: *const u8,
    tw_blk: *const u32,
    all_planes: &[HTwistPlanes16],
    neon_t32: &[NeonT32],
    c0: usize,
    len: usize,
    mode: u8,
    byte_sel_lo: uint8x16_t,
    byte_sel_hi: uint8x16_t,
    bit_mask: uint8x16_t,
    mask_nib: uint8x16_t,
    mask7: uint8x16_t,
    mask8: uint8x16_t,
    mask16: uint8x16_t,
    out32: &mut [i32; 32],
) {
    *out32 = [0i32; 32];
    let dst = out32.as_mut_ptr();

    let batch_m0: usize = match K {
        2 => 64,
        3 => 32,
        _ => 16,
    };
    let batch_m1: usize = match K {
        2 => 16,
        3 => 8,
        _ => 4,
    };

    match mode {
        0 => {
            let mut k = 0usize;
            while k < len {
                let sub = (len - k).min(batch_m0);
                let mut a0 = vdupq_n_s16(0);
                let mut a1 = vdupq_n_s16(0);
                let mut a2 = vdupq_n_s16(0);
                let mut a3 = vdupq_n_s16(0);

                for j in 0..sub {
                    let c = c0 + k + j;
                    let pt = neon_t32.get_unchecked(c).lo.as_ptr() as *const i8;
                    let t32 = int8x16x2_t(vld1q_s8(pt), vld1q_s8(pt.add(16)));
                    let (tw0, tw1) = expand_twist_mask32(
                        *tw_blk.add(c),
                        byte_sel_lo,
                        byte_sel_hi,
                        bit_mask,
                        mask16,
                    );
                    accum_chunk_mode0_16::<K>(nib_blk, c, 0, tw0, t32, mask_nib, &mut a0, &mut a1);
                    accum_chunk_mode0_16::<K>(nib_blk, c, 16, tw1, t32, mask_nib, &mut a2, &mut a3);
                }
                flush_i16x8_to_i32(dst, a0);
                flush_i16x8_to_i32(dst.add(8), a1);
                flush_i16x8_to_i32(dst.add(16), a2);
                flush_i16x8_to_i32(dst.add(24), a3);
                k += sub;
            }
        }
        1 => {
            let mut k = 0usize;
            while k < len {
                let sub = (len - k).min(batch_m1);
                let mut a0 = vdupq_n_s16(0);
                let mut a1 = vdupq_n_s16(0);
                let mut a2 = vdupq_n_s16(0);
                let mut a3 = vdupq_n_s16(0);

                for j in 0..sub {
                    let c = c0 + k + j;
                    let pt = neon_t32.get_unchecked(c);
                    let t32_lo = uint8x16x2_t(
                        vld1q_u8(pt.lo.as_ptr()),
                        vld1q_u8(pt.lo.as_ptr().add(16)),
                    );
                    let t32_hi = uint8x16x2_t(
                        vld1q_u8(pt.hi.as_ptr()),
                        vld1q_u8(pt.hi.as_ptr().add(16)),
                    );
                    let (tw0, tw1) = expand_twist_mask32(
                        *tw_blk.add(c),
                        byte_sel_lo,
                        byte_sel_hi,
                        bit_mask,
                        mask16,
                    );
                    accum_chunk_mode1_16::<K>(
                        nib_blk, c, 0, tw0, t32_lo, t32_hi, mask_nib, &mut a0, &mut a1,
                    );
                    accum_chunk_mode1_16::<K>(
                        nib_blk, c, 16, tw1, t32_lo, t32_hi, mask_nib, &mut a2, &mut a3,
                    );
                }
                flush_i16x8_to_i32(dst, a0);
                flush_i16x8_to_i32(dst.add(8), a1);
                flush_i16x8_to_i32(dst.add(16), a2);
                flush_i16x8_to_i32(dst.add(24), a3);
                k += sub;
            }
        }
        2 => {
            for k in 0..len {
                let c = c0 + k;
                let pt = neon_t32.get_unchecked(c);
                let t32_lo = uint8x16x2_t(
                    vld1q_u8(pt.lo.as_ptr()),
                    vld1q_u8(pt.lo.as_ptr().add(16)),
                );
                let t32_hi = uint8x16x2_t(
                    vld1q_u8(pt.hi.as_ptr()),
                    vld1q_u8(pt.hi.as_ptr().add(16)),
                );
                let (tw0, tw1) = expand_twist_mask32(
                    *tw_blk.add(c),
                    byte_sel_lo,
                    byte_sel_hi,
                    bit_mask,
                    mask16,
                );
                accum_chunk_mode2_16::<K>(nib_blk, c, 0, tw0, t32_lo, t32_hi, mask_nib, dst);
                accum_chunk_mode2_16::<K>(nib_blk, c, 16, tw1, t32_lo, t32_hi, mask_nib, dst.add(16));
            }
        }
        _ => {
            for half in 0..2 {
                let half_off = half * 16;
                let mut acc0 = vdupq_n_s32(0);
                let mut acc1 = vdupq_n_s32(0);
                let mut acc2 = vdupq_n_s32(0);
                let mut acc3 = vdupq_n_s32(0);
                let bsel = if half == 0 { byte_sel_lo } else { byte_sel_hi };
                for k in 0..len {
                    let c = c0 + k;
                    let p = all_planes.get_unchecked(c);
                    let t0 = vld1q_u8(p.b0.as_ptr());
                    let t1 = vld1q_u8(p.b1.as_ptr());
                    let t2 = vld1q_u8(p.b2.as_ptr());
                    let v = vreinterpretq_u8_u32(vdupq_n_u32(*tw_blk.add(c)));
                    let tw8 = vandq_u8(vtstq_u8(vqtbl1q_u8(v, bsel), bit_mask), mask8);
                    let ns = load_chunk_nibs_16::<K>(nib_blk, c, half_off, mask_nib);

                    let (d0, d1, d2, d3) =
                        lookup_nib_3p_i32_16(ns[0], tw8, t0, t1, t2, mask7, mask8);
                    acc0 = vaddq_s32(acc0, d0);
                    acc1 = vaddq_s32(acc1, d1);
                    acc2 = vaddq_s32(acc2, d2);
                    acc3 = vaddq_s32(acc3, d3);

                    let (d0, d1, d2, d3) =
                        lookup_nib_3p_i32_16(ns[1], tw8, t0, t1, t2, mask7, mask8);
                    acc0 = vaddq_s32(acc0, vshlq_n_s32::<1>(d0));
                    acc1 = vaddq_s32(acc1, vshlq_n_s32::<1>(d1));
                    acc2 = vaddq_s32(acc2, vshlq_n_s32::<1>(d2));
                    acc3 = vaddq_s32(acc3, vshlq_n_s32::<1>(d3));

                    if K >= 3 {
                        let (d0, d1, d2, d3) =
                            lookup_nib_3p_i32_16(ns[2], tw8, t0, t1, t2, mask7, mask8);
                        acc0 = vaddq_s32(acc0, vshlq_n_s32::<2>(d0));
                        acc1 = vaddq_s32(acc1, vshlq_n_s32::<2>(d1));
                        acc2 = vaddq_s32(acc2, vshlq_n_s32::<2>(d2));
                        acc3 = vaddq_s32(acc3, vshlq_n_s32::<2>(d3));
                    }
                    if K == 4 {
                        let (d0, d1, d2, d3) =
                            lookup_nib_3p_i32_16(ns[3], tw8, t0, t1, t2, mask7, mask8);
                        acc0 = vaddq_s32(acc0, vshlq_n_s32::<3>(d0));
                        acc1 = vaddq_s32(acc1, vshlq_n_s32::<3>(d1));
                        acc2 = vaddq_s32(acc2, vshlq_n_s32::<3>(d2));
                        acc3 = vaddq_s32(acc3, vshlq_n_s32::<3>(d3));
                    }
                }
                let p = dst.add(half_off);
                vst1q_s32(p, acc0);
                vst1q_s32(p.add(4), acc1);
                vst1q_s32(p.add(8), acc2);
                vst1q_s32(p.add(12), acc3);
            }
        }
    }
}

unsafe fn matvec_htwist_neon_worker<const K: usize>(
    mat: &HTwistBlockedMatrix,
    all_planes: &[HTwistPlanes16],
    neon_t32: &[NeonT32],
    tile_modes: &[u8],
    out_slice: &mut [i64],
    blk_start: usize,
    blk_end: usize,
    r_offset: usize,
) {
    let mask_nib = vdupq_n_u8(0x0F);
    let mask7 = vdupq_n_u8(0x07);
    let mask8 = vdupq_n_u8(0x08);
    let mask16 = vdupq_n_u8(0x10);
    let byte_sel_lo_arr: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    let byte_sel_hi_arr: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let bit_mask_arr: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let byte_sel_lo = vld1q_u8(byte_sel_lo_arr.as_ptr());
    let byte_sel_hi = vld1q_u8(byte_sel_hi_arr.as_ptr());
    let bit_mask = vld1q_u8(bit_mask_arr.as_ptr());

    let nib_planes_per_block = HTwistBlockedMatrix::nib_planes_per_block(mat.chunks, K as u8);
    let nib_stride = nib_planes_per_block * 32;

    let mut b = blk_start;
    while b + 1 < blk_end {
        let r_base = b * 32;
        let nib_blk0 = mat.nibs.as_ptr().add(b * nib_stride);
        let tw_blk0 = mat.twists.as_ptr().add(b * mat.chunks);
        let nib_blk1 = mat.nibs.as_ptr().add((b + 1) * nib_stride);
        let tw_blk1 = mat.twists.as_ptr().add((b + 1) * mat.chunks);

        let mut acc64 = [0i64; 64];
        let mut tile32 = [0i32; 64];
        let mut c0 = 0usize;
        let mut tile_idx = 0usize;
        while c0 < mat.chunks {
            let len = (mat.chunks - c0).min(TILE_CHUNKS);
            let mode = tile_modes[tile_idx];
            tile_idx += 1;

            accum_tile_64::<K>(
                nib_blk0, tw_blk0, nib_blk1, tw_blk1, all_planes, neon_t32, c0, len, mode,
                byte_sel_lo, byte_sel_hi, bit_mask, mask_nib, mask7, mask8, mask16, &mut tile32,
            );
            for i in 0..64 {
                acc64[i] += tile32[i] as i64;
            }
            c0 += len;
        }

        let valid = (mat.rows - r_base).min(64);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&acc64[..valid]);
        b += 2;
    }

    if b < blk_end {
        let r_base = b * 32;
        let nib_blk = mat.nibs.as_ptr().add(b * nib_stride);
        let tw_blk = mat.twists.as_ptr().add(b * mat.chunks);
        let mut acc64 = [0i64; 32];
        let mut tile32 = [0i32; 32];
        let mut c0 = 0usize;
        let mut tile_idx = 0usize;
        while c0 < mat.chunks {
            let len = (mat.chunks - c0).min(TILE_CHUNKS);
            let mode = tile_modes[tile_idx];
            tile_idx += 1;
            accum_tile_32::<K>(
                nib_blk, tw_blk, all_planes, neon_t32, c0, len, mode,
                byte_sel_lo, byte_sel_hi, bit_mask, mask_nib, mask7, mask8, mask16, &mut tile32,
            );
            for i in 0..32 {
                acc64[i] += tile32[i] as i64;
            }
            c0 += len;
        }

        let valid = (mat.rows - r_base).min(32);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&acc64[..valid]);
    }
}

/// Real LLM Arm NEON matvec `out = W_htwist * x_f32` with optional online RHT and per-group FP16 flush.
pub fn matvec_htwist_grouped_neon_par(
    layer: &HTwistGroupedMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    assert_eq!(x_f32.len(), cols);
    assert_eq!(out.len(), layer.mat.rows);
    assert!(layer.group_chunks <= TILE_CHUNKS, "group_chunks must be <= 64");

    let (all_planes, group_modes, x_scales) = prepare_grouped_planes(layer, x_f32, qmax);
    let neon_t32 = build_neon_t32(&all_planes);

    let total_blocks = layer.mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
    if threads == 1 {
        unsafe {
            match layer.mat.k_bits {
                2 => matvec_htwist_grouped_neon_worker::<2>(
                    layer, &all_planes, &neon_t32, &group_modes, &x_scales, out, 0, total_blocks, 0,
                ),
                3 => matvec_htwist_grouped_neon_worker::<3>(
                    layer, &all_planes, &neon_t32, &group_modes, &x_scales, out, 0, total_blocks, 0,
                ),
                4 => matvec_htwist_grouped_neon_worker::<4>(
                    layer, &all_planes, &neon_t32, &group_modes, &x_scales, out, 0, total_blocks, 0,
                ),
                _ => unreachable!(),
            }
        }
        return;
    }

    let align = if total_blocks >= threads * 2 { 64 } else { 32 };
    crate::pool::parallel_for_mut(out, align, threads, |r0, r1, out_chunk| unsafe {
        let b0 = r0 / 32;
        let b1 = ((r1 + 31) / 32).min(total_blocks);
        match layer.mat.k_bits {
            2 => matvec_htwist_grouped_neon_worker::<2>(
                layer, &all_planes, &neon_t32, &group_modes, &x_scales, out_chunk, b0, b1, r0,
            ),
            3 => matvec_htwist_grouped_neon_worker::<3>(
                layer, &all_planes, &neon_t32, &group_modes, &x_scales, out_chunk, b0, b1, r0,
            ),
            4 => matvec_htwist_grouped_neon_worker::<4>(
                layer, &all_planes, &neon_t32, &group_modes, &x_scales, out_chunk, b0, b1, r0,
            ),
            _ => unreachable!(),
        }
    });
}

#[inline(always)]
unsafe fn fma_block32_group(
    f_acc: &mut [f32; 32],
    tile32: *const i32,
    sc_ptr: *const f32,
    xs: float32x4_t,
) {
    let f_ptr = f_acc.as_mut_ptr();
    for i in (0..32).step_by(4) {
        let fv = vld1q_f32(f_ptr.add(i));
        let av = vcvtq_f32_s32(vld1q_s32(tile32.add(i)));
        let sv = vmulq_f32(vld1q_f32(sc_ptr.add(i)), xs);
        vst1q_f32(f_ptr.add(i), vfmaq_f32(fv, av, sv));
    }
}

unsafe fn matvec_htwist_grouped_neon_worker<const K: usize>(
    layer: &HTwistGroupedMatrix,
    all_planes: &[HTwistPlanes16],
    neon_t32: &[NeonT32],
    group_modes: &[u8],
    x_scales: &[f32],
    out_slice: &mut [f32],
    blk_start: usize,
    blk_end: usize,
    r_offset: usize,
) {
    let mat = &layer.mat;
    let mask_nib = vdupq_n_u8(0x0F);
    let mask7 = vdupq_n_u8(0x07);
    let mask8 = vdupq_n_u8(0x08);
    let mask16 = vdupq_n_u8(0x10);
    let byte_sel_lo_arr: [u8; 16] = [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1];
    let byte_sel_hi_arr: [u8; 16] = [2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3];
    let bit_mask_arr: [u8; 16] = [1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128];
    let byte_sel_lo = vld1q_u8(byte_sel_lo_arr.as_ptr());
    let byte_sel_hi = vld1q_u8(byte_sel_hi_arr.as_ptr());
    let bit_mask = vld1q_u8(bit_mask_arr.as_ptr());

    let nib_planes_per_block = HTwistBlockedMatrix::nib_planes_per_block(mat.chunks, K as u8);
    let nib_stride = nib_planes_per_block * 32;

    let mut b = blk_start;
    while b + 1 < blk_end {
        let r_base = b * 32;
        let nib_blk0 = mat.nibs.as_ptr().add(b * nib_stride);
        let tw_blk0 = mat.twists.as_ptr().add(b * mat.chunks);
        let nib_blk1 = mat.nibs.as_ptr().add((b + 1) * nib_stride);
        let tw_blk1 = mat.twists.as_ptr().add((b + 1) * mat.chunks);

        let mut f_acc0 = [0.0f32; 32];
        let mut f_acc1 = [0.0f32; 32];
        let mut tile64 = [0i32; 64];

        for g in 0..layer.num_groups {
            let c0 = g * layer.group_chunks;
            accum_tile_64::<K>(
                nib_blk0, tw_blk0, nib_blk1, tw_blk1, all_planes, neon_t32, c0,
                layer.group_chunks, group_modes[g], byte_sel_lo, byte_sel_hi, bit_mask,
                mask_nib, mask7, mask8, mask16, &mut tile64,
            );
            let xs = vdupq_n_f32(x_scales[g]);
            let sc0 = layer.group_scales.as_ptr().add((b * layer.num_groups + g) * 32);
            let sc1 = layer.group_scales.as_ptr().add(((b + 1) * layer.num_groups + g) * 32);
            fma_block32_group(&mut f_acc0, tile64.as_ptr(), sc0, xs);
            fma_block32_group(&mut f_acc1, tile64.as_ptr().add(32), sc1, xs);
        }

        let dst_off = r_base - r_offset;
        let valid0 = (mat.rows - r_base).min(32);
        out_slice[dst_off..dst_off + valid0].copy_from_slice(&f_acc0[..valid0]);
        if r_base + 32 < mat.rows {
            let valid1 = (mat.rows - (r_base + 32)).min(32);
            out_slice[dst_off + 32..dst_off + 32 + valid1].copy_from_slice(&f_acc1[..valid1]);
        }
        b += 2;
    }

    if b < blk_end {
        let r_base = b * 32;
        let nib_blk = mat.nibs.as_ptr().add(b * nib_stride);
        let tw_blk = mat.twists.as_ptr().add(b * mat.chunks);
        let mut f_acc = [0.0f32; 32];
        let mut tile32 = [0i32; 32];

        for g in 0..layer.num_groups {
            let c0 = g * layer.group_chunks;
            accum_tile_32::<K>(
                nib_blk, tw_blk, all_planes, neon_t32, c0, layer.group_chunks,
                group_modes[g], byte_sel_lo, byte_sel_hi, bit_mask, mask_nib, mask7, mask8,
                mask16, &mut tile32,
            );
            let xs = vdupq_n_f32(x_scales[g]);
            let sc = layer.group_scales.as_ptr().add((b * layer.num_groups + g) * 32);
            fma_block32_group(&mut f_acc, tile32.as_ptr(), sc, xs);
        }

        let valid = (mat.rows - r_base).min(32);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&f_acc[..valid]);
    }
}

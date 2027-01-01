// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Ultra-fast bit-exact multiplier-free AVX-512BW kernels for Twindragon v0.2 `H-Twist` (`K ∈ {2, 3, 4}`).
//!
//! Designed for modern x86_64 server CPUs with AVX-512BW/VL (AMD EPYC Genoa/Turin, Intel Ice Lake /
//! Sapphire Rapids / Emerald Rapids / Granite Rapids):
//! - Processes **64 rows in parallel** per inner step (two adjacent 32-row blocks from `HTwistBlockedMatrix`)
//!   using ONE 512-bit `vpshufb` (`_mm512_shuffle_epi8`) per nibble per byte plane!
//! - Expands 64-bit twist masks in **1 instruction** via native AVX-512 opmasks (`_mm512_maskz_mov_epi8`).
//! - Performs conditional negation in **1 instruction** via masked subtract (`_mm512_mask_sub_epi8/16/32`)
//!   with ZERO vector multiply instructions!
//! - Widens 1-plane `i8` -> `i16` in **2 instructions** (`_mm512_cvtepi8_epi16`) in natural row order.
//! - Guaranteed bit-exact `i64` outputs matching `matvec_htwist_ref`, AVX2, Arm NEON, CUDA, and Metal.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::htwist::{
    build_htwist_tile_planes, prepare_grouped_planes, HTwistBlockedMatrix, HTwistGroupedMatrix,
    HTwistPlanes16, TILE_CHUNKS,
};

/// Runtime check for AVX-512F + AVX-512BW + AVX-512VL support.
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx512_htwist() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
}

/// Single-threaded AVX-512BW bit-exact `H-Twist` matvec (`K ∈ {2, 3, 4}`).
#[cfg(target_arch = "x86_64")]
pub fn matvec_htwist_avx512(mat: &HTwistBlockedMatrix, x: &[i32], out: &mut [i64]) {
    matvec_htwist_avx512_par(mat, x, out, 1);
}

/// Multi-threaded AVX-512BW bit-exact `H-Twist` matvec (`K ∈ {2, 3, 4}`).
#[cfg(target_arch = "x86_64")]
pub fn matvec_htwist_avx512_par(
    mat: &HTwistBlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(has_avx512_htwist(), "CPU lacks avx512f+avx512bw+avx512vl");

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

    let total_blocks = mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
    if threads == 1 {
        unsafe {
            match mat.k_bits {
                2 => matvec_htwist_avx512_worker::<2>(
                    mat, &all_planes, &tile_modes, out, 0, total_blocks, 0,
                ),
                3 => matvec_htwist_avx512_worker::<3>(
                    mat, &all_planes, &tile_modes, out, 0, total_blocks, 0,
                ),
                4 => matvec_htwist_avx512_worker::<4>(
                    mat, &all_planes, &tile_modes, out, 0, total_blocks, 0,
                ),
                _ => unreachable!(),
            }
        }
        return;
    }

    // Align per-thread block spans to pairs (64 rows) where possible for full 512-bit utilization.
    let raw_per_t = (total_blocks + threads - 1) / threads;
    let blocks_per_t = if raw_per_t > 1 && (raw_per_t & 1) != 0 {
        raw_per_t + 1
    } else {
        raw_per_t
    };

    std::thread::scope(|s| {
        let mut rem = out;
        for t in 0..threads {
            let b0 = t * blocks_per_t;
            if b0 >= total_blocks {
                break;
            }
            let b1 = (b0 + blocks_per_t).min(total_blocks);
            let r0 = b0 * 32;
            let r1 = (b1 * 32).min(mat.rows);
            let (out_chunk, rest) = rem.split_at_mut(r1 - r0);
            rem = rest;
            let planes_ref = &all_planes;
            let modes_ref = &tile_modes;
            s.spawn(move || unsafe {
                match mat.k_bits {
                    2 => matvec_htwist_avx512_worker::<2>(
                        mat, planes_ref, modes_ref, out_chunk, b0, b1, r0,
                    ),
                    3 => matvec_htwist_avx512_worker::<3>(
                        mat, planes_ref, modes_ref, out_chunk, b0, b1, r0,
                    ),
                    4 => matvec_htwist_avx512_worker::<4>(
                        mat, planes_ref, modes_ref, out_chunk, b0, b1, r0,
                    ),
                    _ => unreachable!(),
                }
            });
        }
    });
}

/// Split a 64-bit byte mask into the two 32-bit `i16` opmasks corresponding to
/// `_mm512_unpacklo_epi8` (bytes 0..8 of each 128-bit lane) and
/// `_mm512_unpackhi_epi8` (bytes 8..16 of each 128-bit lane).
#[inline(always)]
fn split_mask64_lo_hi(m: u64) -> (u32, u32) {
    let lo = (m & 0xFF)
        | ((m >> 8) & 0xFF00)
        | ((m >> 16) & 0x00FF_0000)
        | ((m >> 24) & 0xFF00_0000);
    let hi = ((m >> 8) & 0xFF)
        | ((m >> 16) & 0xFF00)
        | ((m >> 24) & 0x00FF_0000)
        | ((m >> 32) & 0xFF00_0000);
    (lo as u32, hi as u32)
}

/// Load two 32-byte slices (from blocks `b` and `b+1`) into one 64-byte `__m512i`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn load_pair_32(p0: *const u8, p1: *const u8) -> __m512i {
    let lo = _mm256_loadu_si256(p0 as *const __m256i);
    let hi = _mm256_loadu_si256(p1 as *const __m256i);
    _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn load_chunk_nibs_64<const K: usize>(
    nib_blk0: *const u8,
    nib_blk1: *const u8,
    c: usize,
    mask_nib: __m512i,
) -> [__m512i; 4] {
    let z = _mm512_setzero_si512();
    match K {
        2 => {
            let off = c * 32;
            let n01 = load_pair_32(nib_blk0.add(off), nib_blk1.add(off));
            let n0 = _mm512_and_si512(n01, mask_nib);
            let n1 = _mm512_and_si512(_mm512_srli_epi16(n01, 4), mask_nib);
            [n0, n1, z, z]
        }
        3 => {
            let pair = c >> 1;
            let is_odd = c & 1;
            let p_off = pair * 3 * 32;
            let off01 = p_off + is_odd * 32;
            let off2p = p_off + 2 * 32;
            let n01 = load_pair_32(nib_blk0.add(off01), nib_blk1.add(off01));
            let n2p = load_pair_32(nib_blk0.add(off2p), nib_blk1.add(off2p));
            let n0 = _mm512_and_si512(n01, mask_nib);
            let n1 = _mm512_and_si512(_mm512_srli_epi16(n01, 4), mask_nib);
            let n2 = if is_odd == 0 {
                _mm512_and_si512(n2p, mask_nib)
            } else {
                _mm512_and_si512(_mm512_srli_epi16(n2p, 4), mask_nib)
            };
            [n0, n1, n2, z]
        }
        4 => {
            let off01 = (2 * c) * 32;
            let off23 = (2 * c + 1) * 32;
            let n01 = load_pair_32(nib_blk0.add(off01), nib_blk1.add(off01));
            let n23 = load_pair_32(nib_blk0.add(off23), nib_blk1.add(off23));
            let n0 = _mm512_and_si512(n01, mask_nib);
            let n1 = _mm512_and_si512(_mm512_srli_epi16(n01, 4), mask_nib);
            let n2 = _mm512_and_si512(n23, mask_nib);
            let n3 = _mm512_and_si512(_mm512_srli_epi16(n23, 4), mask_nib);
            [n0, n1, n2, n3]
        }
        _ => unreachable!(),
    }
}

/// Lookup one 4-bit nibble across 64 rows in 1-plane `i8` -> two `i16x32` vectors in NATURAL row order
/// (`rows 0..32` and `rows 32..64`).
/// Costs ONLY **1 `vpshufb` + 1 `vptestmb` + 1 masked `vpsubb` + 2 `vpmovsxbw`** for 64 rows!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn lookup_nib_1p_to_i16_64(
    nib: __m512i,
    tw8: __m512i,
    t0: __m512i,
    mask7: __m512i,
    mask8: __m512i,
    zero: __m512i,
) -> (__m512i, __m512i) {
    let idx = _mm512_or_si512(_mm512_and_si512(nib, mask7), tw8);
    let b0 = _mm512_shuffle_epi8(t0, idx);
    let neg_k = _mm512_test_epi8_mask(nib, mask8);
    let s8 = _mm512_mask_sub_epi8(b0, neg_k, zero, b0);
    let lo32 = _mm512_cvtepi8_epi16(_mm512_castsi512_si256(s8));
    let hi32 = _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64(s8, 1));
    (lo32, hi32)
}

/// Lookup one 4-bit nibble across 64 rows in 2-plane `i16` -> two `i16x32` vectors in unpack-lane order:
/// - `v_lo`: `[rows 0..8, 16..24, 32..40, 48..56]`
/// - `v_hi`: `[rows 8..16, 24..32, 40..48, 56..64]`
/// Costs ONLY **2 `vpshufb` + 2 `vpunpck` + 2 masked `vpsubw`** for 64 rows!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn lookup_nib_2p_i16_64(
    nib: __m512i,
    tw8: __m512i,
    t0: __m512i,
    t1: __m512i,
    mask7: __m512i,
    mask8: __m512i,
    zero: __m512i,
) -> (__m512i, __m512i) {
    let idx = _mm512_or_si512(_mm512_and_si512(nib, mask7), tw8);
    let b0 = _mm512_shuffle_epi8(t0, idx);
    let b1 = _mm512_shuffle_epi8(t1, idx);
    let neg_k = _mm512_test_epi8_mask(nib, mask8);
    let (k_lo, k_hi) = split_mask64_lo_hi(neg_k);
    let u_lo = _mm512_unpacklo_epi8(b0, b1);
    let u_hi = _mm512_unpackhi_epi8(b0, b1);
    let v_lo = _mm512_mask_sub_epi16(u_lo, k_lo, zero, u_lo);
    let v_hi = _mm512_mask_sub_epi16(u_hi, k_hi, zero, u_hi);
    (v_lo, v_hi)
}

/// Lookup one 4-bit nibble across 64 rows in 3-plane `i24` -> four `i32x16` vectors in NATURAL row order
/// (`[0..16], [16..32], [32..48], [48..64]`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn lookup_nib_3p_i32_64(
    nib: __m512i,
    tw8: __m512i,
    t0: __m512i,
    t1: __m512i,
    t2: __m512i,
    mask7: __m512i,
    mask8: __m512i,
    zero: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let idx = _mm512_or_si512(_mm512_and_si512(nib, mask7), tw8);
    let b0 = _mm512_shuffle_epi8(t0, idx);
    let b1 = _mm512_shuffle_epi8(t1, idx);
    let b2 = _mm512_shuffle_epi8(t2, idx);
    let neg_k = _mm512_test_epi8_mask(nib, mask8);

    let lane = |p0: __m128i, p1: __m128i, p2: __m128i, k16: u16| -> __m512i {
        let v = _mm512_or_si512(
            _mm512_or_si512(
                _mm512_cvtepu8_epi32(p0),
                _mm512_slli_epi32(_mm512_cvtepu8_epi32(p1), 8),
            ),
            _mm512_slli_epi32(_mm512_cvtepi8_epi32(p2), 16),
        );
        _mm512_mask_sub_epi32(v, k16, zero, v)
    };

    let b0_0 = _mm512_castsi512_si128(b0);
    let b0_1 = _mm512_extracti32x4_epi32(b0, 1);
    let b0_2 = _mm512_extracti32x4_epi32(b0, 2);
    let b0_3 = _mm512_extracti32x4_epi32(b0, 3);

    let b1_0 = _mm512_castsi512_si128(b1);
    let b1_1 = _mm512_extracti32x4_epi32(b1, 1);
    let b1_2 = _mm512_extracti32x4_epi32(b1, 2);
    let b1_3 = _mm512_extracti32x4_epi32(b1, 3);

    let b2_0 = _mm512_castsi512_si128(b2);
    let b2_1 = _mm512_extracti32x4_epi32(b2, 1);
    let b2_2 = _mm512_extracti32x4_epi32(b2, 2);
    let b2_3 = _mm512_extracti32x4_epi32(b2, 3);

    (
        lane(b0_0, b1_0, b2_0, neg_k as u16),
        lane(b0_1, b1_1, b2_1, (neg_k >> 16) as u16),
        lane(b0_2, b1_2, b2_2, (neg_k >> 32) as u16),
        lane(b0_3, b1_3, b2_3, (neg_k >> 48) as u16),
    )
}

/// Convert unpack-lane `acc0..acc3` (`[0..8, 16..24]`, `[8..16, 24..32]`, ...) into
/// natural row order (`[0..16]`, `[16..32]`, `[32..48]`, `[48..64]`).
/// Called only once per tile/group!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
#[inline]
unsafe fn deinterleave_unpack_acc(
    acc0: __m512i,
    acc1: __m512i,
    acc2: __m512i,
    acc3: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let nat0 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm512_castsi512_si256(acc0)),
        _mm512_castsi512_si256(acc1),
        1,
    );
    let nat1 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm512_extracti64x4_epi64(acc0, 1)),
        _mm512_extracti64x4_epi64(acc1, 1),
        1,
    );
    let nat2 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm512_castsi512_si256(acc2)),
        _mm512_castsi512_si256(acc3),
        1,
    );
    let nat3 = _mm512_inserti64x4(
        _mm512_castsi256_si512(_mm512_extracti64x4_epi64(acc2, 1)),
        _mm512_extracti64x4_epi64(acc3, 1),
        1,
    );
    (nat0, nat1, nat2, nat3)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn matvec_htwist_avx512_worker<const K: usize>(
    mat: &HTwistBlockedMatrix,
    all_planes: &[HTwistPlanes16],
    tile_modes: &[u8],
    out_slice: &mut [i64],
    blk_start: usize,
    blk_end: usize,
    r_offset: usize,
) {
    let mask_nib = _mm512_set1_epi8(0x0F);
    let mask7 = _mm512_set1_epi8(0x07);
    let mask8 = _mm512_set1_epi8(0x08);
    let zero = _mm512_setzero_si512();

    let nib_planes_per_block = match K {
        2 => mat.chunks,
        3 => ((mat.chunks + 1) / 2) * 3,
        4 => mat.chunks * 2,
        _ => unreachable!(),
    };

    let i16_batch_m1: usize = match K {
        2 => 16,
        3 => 8,
        4 => 4,
        _ => 4,
    };
    let i16_batch_m0: usize = 16;

    let mut b = blk_start;
    while b < blk_end {
        let has_hi = b + 1 < blk_end;
        let b1 = if has_hi { b + 1 } else { b };
        let r_base = b * 32;
        let nib_blk0 = mat.nibs.as_ptr().add(b * nib_planes_per_block * 32);
        let nib_blk1 = mat.nibs.as_ptr().add(b1 * nib_planes_per_block * 32);
        let tw_blk0 = mat.twists.as_ptr().add(b * mat.chunks);
        let tw_blk1 = mat.twists.as_ptr().add(b1 * mat.chunks);

        let mut acc64 = [0i64; 64];

        let mut c0 = 0usize;
        let mut tile_idx = 0usize;
        while c0 < mat.chunks {
            let len = (mat.chunks - c0).min(TILE_CHUNKS);
            let mode = tile_modes[tile_idx];
            tile_idx += 1;

            let mut acc0 = _mm512_setzero_si512();
            let mut acc1 = _mm512_setzero_si512();
            let mut acc2 = _mm512_setzero_si512();
            let mut acc3 = _mm512_setzero_si512();

            match mode {
                0 => {
                    // 1-plane fast-i16 path (64 rows, natural order!)
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(i16_batch_m0);
                        let mut a_lo = _mm512_setzero_si512();
                        let mut a_hi = _mm512_setzero_si512();
                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                                p.b0.as_ptr() as *const __m128i,
                            ));
                            let tw_u64 = (*tw_blk0.add(c) as u64) | ((*tw_blk1.add(c) as u64) << 32);
                            let tw8 = _mm512_maskz_mov_epi8(tw_u64, mask8);
                            let ns = load_chunk_nibs_64::<K>(nib_blk0, nib_blk1, c, mask_nib);

                            let (l0, h0) = lookup_nib_1p_to_i16_64(ns[0], tw8, t0, mask7, mask8, zero);
                            let (l1, h1) = lookup_nib_1p_to_i16_64(ns[1], tw8, t0, mask7, mask8, zero);
                            let mut sl = _mm512_add_epi16(l0, _mm512_slli_epi16(l1, 1));
                            let mut sh = _mm512_add_epi16(h0, _mm512_slli_epi16(h1, 1));
                            if K >= 3 {
                                let (l2, h2) = lookup_nib_1p_to_i16_64(ns[2], tw8, t0, mask7, mask8, zero);
                                sl = _mm512_add_epi16(sl, _mm512_slli_epi16(l2, 2));
                                sh = _mm512_add_epi16(sh, _mm512_slli_epi16(h2, 2));
                            }
                            if K == 4 {
                                let (l3, h3) = lookup_nib_1p_to_i16_64(ns[3], tw8, t0, mask7, mask8, zero);
                                sl = _mm512_add_epi16(sl, _mm512_slli_epi16(l3, 3));
                                sh = _mm512_add_epi16(sh, _mm512_slli_epi16(h3, 3));
                            }
                            a_lo = _mm512_add_epi16(a_lo, sl);
                            a_hi = _mm512_add_epi16(a_hi, sh);
                        }
                        acc0 = _mm512_add_epi32(acc0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a_lo)));
                        acc1 = _mm512_add_epi32(acc1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a_lo, 1)));
                        acc2 = _mm512_add_epi32(acc2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a_hi)));
                        acc3 = _mm512_add_epi32(acc3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a_hi, 1)));
                        k += sub;
                    }
                }
                1 => {
                    // 8-bit Q8_K fast-i16 path (|T16| <= 512, 64 rows!)
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(i16_batch_m1);
                        let mut a_lo = _mm512_setzero_si512();
                        let mut a_hi = _mm512_setzero_si512();
                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                                p.b0.as_ptr() as *const __m128i,
                            ));
                            let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                                p.b1.as_ptr() as *const __m128i,
                            ));
                            let tw_u64 = (*tw_blk0.add(c) as u64) | ((*tw_blk1.add(c) as u64) << 32);
                            let tw8 = _mm512_maskz_mov_epi8(tw_u64, mask8);
                            let ns = load_chunk_nibs_64::<K>(nib_blk0, nib_blk1, c, mask_nib);

                            let (l0, h0) = lookup_nib_2p_i16_64(ns[0], tw8, t0, t1, mask7, mask8, zero);
                            let (l1, h1) = lookup_nib_2p_i16_64(ns[1], tw8, t0, t1, mask7, mask8, zero);
                            let mut sl = _mm512_add_epi16(l0, _mm512_slli_epi16(l1, 1));
                            let mut sh = _mm512_add_epi16(h0, _mm512_slli_epi16(h1, 1));
                            if K >= 3 {
                                let (l2, h2) = lookup_nib_2p_i16_64(ns[2], tw8, t0, t1, mask7, mask8, zero);
                                sl = _mm512_add_epi16(sl, _mm512_slli_epi16(l2, 2));
                                sh = _mm512_add_epi16(sh, _mm512_slli_epi16(h2, 2));
                            }
                            if K == 4 {
                                let (l3, h3) = lookup_nib_2p_i16_64(ns[3], tw8, t0, t1, mask7, mask8, zero);
                                sl = _mm512_add_epi16(sl, _mm512_slli_epi16(l3, 3));
                                sh = _mm512_add_epi16(sh, _mm512_slli_epi16(h3, 3));
                            }
                            a_lo = _mm512_add_epi16(a_lo, sl);
                            a_hi = _mm512_add_epi16(a_hi, sh);
                        }
                        acc0 = _mm512_add_epi32(acc0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a_lo)));
                        acc1 = _mm512_add_epi32(acc1, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a_hi)));
                        acc2 = _mm512_add_epi32(acc2, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a_lo, 1)));
                        acc3 = _mm512_add_epi32(acc3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a_hi, 1)));
                        k += sub;
                    }
                    let (n0, n1, n2, n3) = deinterleave_unpack_acc(acc0, acc1, acc2, acc3);
                    acc0 = n0;
                    acc1 = n1;
                    acc2 = n2;
                    acc3 = n3;
                }
                2 => {
                    // Wide 2-plane path (|T16| <= 32767)
                    for k in 0..len {
                        let c = c0 + k;
                        let p = &all_planes[c];
                        let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                            p.b0.as_ptr() as *const __m128i,
                        ));
                        let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                            p.b1.as_ptr() as *const __m128i,
                        ));
                        let tw_u64 = (*tw_blk0.add(c) as u64) | ((*tw_blk1.add(c) as u64) << 32);
                        let tw8 = _mm512_maskz_mov_epi8(tw_u64, mask8);
                        let ns = load_chunk_nibs_64::<K>(nib_blk0, nib_blk1, c, mask_nib);

                        let mut add_nib = |nib: __m512i, sh: u32| {
                            let (lo, hi) = lookup_nib_2p_i16_64(nib, tw8, t0, t1, mask7, mask8, zero);
                            let d0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(lo));
                            let d1 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(hi));
                            let d2 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(lo, 1));
                            let d3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(hi, 1));
                            match sh {
                                0 => {
                                    acc0 = _mm512_add_epi32(acc0, d0);
                                    acc1 = _mm512_add_epi32(acc1, d1);
                                    acc2 = _mm512_add_epi32(acc2, d2);
                                    acc3 = _mm512_add_epi32(acc3, d3);
                                }
                                1 => {
                                    acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32::<1>(d0));
                                    acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32::<1>(d1));
                                    acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32::<1>(d2));
                                    acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32::<1>(d3));
                                }
                                2 => {
                                    acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32::<2>(d0));
                                    acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32::<2>(d1));
                                    acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32::<2>(d2));
                                    acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32::<2>(d3));
                                }
                                _ => {
                                    acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32::<3>(d0));
                                    acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32::<3>(d1));
                                    acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32::<3>(d2));
                                    acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32::<3>(d3));
                                }
                            }
                        };
                        add_nib(ns[0], 0);
                        add_nib(ns[1], 1);
                        if K >= 3 {
                            add_nib(ns[2], 2);
                        }
                        if K == 4 {
                            add_nib(ns[3], 3);
                        }
                    }
                    let (n0, n1, n2, n3) = deinterleave_unpack_acc(acc0, acc1, acc2, acc3);
                    acc0 = n0;
                    acc1 = n1;
                    acc2 = n2;
                    acc3 = n3;
                }
                _ => {
                    // Full 15-bit 3-plane path (natural order!)
                    for k in 0..len {
                        let c = c0 + k;
                        let p = &all_planes[c];
                        let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                            p.b0.as_ptr() as *const __m128i,
                        ));
                        let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                            p.b1.as_ptr() as *const __m128i,
                        ));
                        let t2 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                            p.b2.as_ptr() as *const __m128i,
                        ));
                        let tw_u64 = (*tw_blk0.add(c) as u64) | ((*tw_blk1.add(c) as u64) << 32);
                        let tw8 = _mm512_maskz_mov_epi8(tw_u64, mask8);
                        let ns = load_chunk_nibs_64::<K>(nib_blk0, nib_blk1, c, mask_nib);

                        let (d0, d1, d2, d3) =
                            lookup_nib_3p_i32_64(ns[0], tw8, t0, t1, t2, mask7, mask8, zero);
                        acc0 = _mm512_add_epi32(acc0, d0);
                        acc1 = _mm512_add_epi32(acc1, d1);
                        acc2 = _mm512_add_epi32(acc2, d2);
                        acc3 = _mm512_add_epi32(acc3, d3);

                        let (d0, d1, d2, d3) =
                            lookup_nib_3p_i32_64(ns[1], tw8, t0, t1, t2, mask7, mask8, zero);
                        acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32(d0, 1));
                        acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32(d1, 1));
                        acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32(d2, 1));
                        acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32(d3, 1));

                        if K >= 3 {
                            let (d0, d1, d2, d3) =
                                lookup_nib_3p_i32_64(ns[2], tw8, t0, t1, t2, mask7, mask8, zero);
                            acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32(d0, 2));
                            acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32(d1, 2));
                            acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32(d2, 2));
                            acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32(d3, 2));
                        }
                        if K == 4 {
                            let (d0, d1, d2, d3) =
                                lookup_nib_3p_i32_64(ns[3], tw8, t0, t1, t2, mask7, mask8, zero);
                            acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32(d0, 3));
                            acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32(d1, 3));
                            acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32(d2, 3));
                            acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32(d3, 3));
                        }
                    }
                }
            }

            let mut tmp = [0i32; 64];
            _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, acc0);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(16) as *mut __m512i, acc1);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(32) as *mut __m512i, acc2);
            _mm512_storeu_si512(tmp.as_mut_ptr().add(48) as *mut __m512i, acc3);
            for i in 0..64 {
                acc64[i] += tmp[i] as i64;
            }
            c0 += len;
        }

        let max_out = if has_hi { 64 } else { 32 };
        let valid = (mat.rows - r_base).min(max_out);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&acc64[..valid]);

        b += if has_hi { 2 } else { 1 };
    }
}

/// Real LLM grouped matvec `out = W_htwist * x_f32` using AVX-512BW (64 rows per iteration).
#[cfg(target_arch = "x86_64")]
pub fn matvec_htwist_grouped_avx512_par(
    layer: &HTwistGroupedMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    assert_eq!(x_f32.len(), cols);
    assert_eq!(out.len(), layer.mat.rows);
    assert!(has_avx512_htwist(), "CPU lacks avx512f+avx512bw+avx512vl");
    assert!(layer.group_chunks <= TILE_CHUNKS, "group_chunks must be <= 64");

    let (all_planes, group_modes, x_scales) = prepare_grouped_planes(layer, x_f32, qmax);

    let total_blocks = layer.mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
    if threads == 1 {
        unsafe {
            match layer.mat.k_bits {
                2 => matvec_htwist_grouped_avx512_worker::<2>(
                    layer, &all_planes, &group_modes, &x_scales, out, 0, total_blocks, 0,
                ),
                3 => matvec_htwist_grouped_avx512_worker::<3>(
                    layer, &all_planes, &group_modes, &x_scales, out, 0, total_blocks, 0,
                ),
                4 => matvec_htwist_grouped_avx512_worker::<4>(
                    layer, &all_planes, &group_modes, &x_scales, out, 0, total_blocks, 0,
                ),
                _ => unreachable!(),
            }
        }
        return;
    }

    let raw_per_t = (total_blocks + threads - 1) / threads;
    let blocks_per_t = if raw_per_t > 1 && (raw_per_t & 1) != 0 {
        raw_per_t + 1
    } else {
        raw_per_t
    };

    std::thread::scope(|s| {
        let mut rem = out;
        for t in 0..threads {
            let b0 = t * blocks_per_t;
            if b0 >= total_blocks {
                break;
            }
            let b1 = (b0 + blocks_per_t).min(total_blocks);
            let r0 = b0 * 32;
            let r1 = (b1 * 32).min(layer.mat.rows);
            let (out_chunk, rest) = rem.split_at_mut(r1 - r0);
            rem = rest;
            let planes_ref = &all_planes;
            let modes_ref = &group_modes;
            let xs_ref = &x_scales;
            s.spawn(move || unsafe {
                match layer.mat.k_bits {
                    2 => matvec_htwist_grouped_avx512_worker::<2>(
                        layer, planes_ref, modes_ref, xs_ref, out_chunk, b0, b1, r0,
                    ),
                    3 => matvec_htwist_grouped_avx512_worker::<3>(
                        layer, planes_ref, modes_ref, xs_ref, out_chunk, b0, b1, r0,
                    ),
                    4 => matvec_htwist_grouped_avx512_worker::<4>(
                        layer, planes_ref, modes_ref, xs_ref, out_chunk, b0, b1, r0,
                    ),
                    _ => unreachable!(),
                }
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn matvec_htwist_grouped_avx512_worker<const K: usize>(
    layer: &HTwistGroupedMatrix,
    all_planes: &[HTwistPlanes16],
    group_modes: &[u8],
    x_scales: &[f32],
    out_slice: &mut [f32],
    blk_start: usize,
    blk_end: usize,
    r_offset: usize,
) {
    let mat = &layer.mat;
    let mask_nib = _mm512_set1_epi8(0x0F);
    let mask7 = _mm512_set1_epi8(0x07);
    let mask8 = _mm512_set1_epi8(0x08);
    let zero = _mm512_setzero_si512();

    let nib_planes_per_block = match K {
        2 => mat.chunks,
        3 => ((mat.chunks + 1) / 2) * 3,
        4 => mat.chunks * 2,
        _ => unreachable!(),
    };
    let i16_batch_m1: usize = match K {
        2 => 16,
        3 => 8,
        4 => 4,
        _ => 4,
    };
    let i16_batch_m0: usize = 16;

    let mut b = blk_start;
    while b < blk_end {
        let has_hi = b + 1 < blk_end;
        let b1 = if has_hi { b + 1 } else { b };
        let r_base = b * 32;
        let nib_blk0 = mat.nibs.as_ptr().add(b * nib_planes_per_block * 32);
        let nib_blk1 = mat.nibs.as_ptr().add(b1 * nib_planes_per_block * 32);
        let tw_blk0 = mat.twists.as_ptr().add(b * mat.chunks);
        let tw_blk1 = mat.twists.as_ptr().add(b1 * mat.chunks);

        // Natural row order: f0=[0..16], f1=[16..32], f2=[32..48], f3=[48..64]
        let mut f0 = _mm512_setzero_ps();
        let mut f1 = _mm512_setzero_ps();
        let mut f2 = _mm512_setzero_ps();
        let mut f3 = _mm512_setzero_ps();

        for g in 0..layer.num_groups {
            let c0 = g * layer.group_chunks;
            let len = layer.group_chunks;
            let mode = group_modes[g];

            let mut acc0 = _mm512_setzero_si512();
            let mut acc1 = _mm512_setzero_si512();
            let mut acc2 = _mm512_setzero_si512();
            let mut acc3 = _mm512_setzero_si512();

            match mode {
                0 => {
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(i16_batch_m0);
                        let mut a_lo = _mm512_setzero_si512();
                        let mut a_hi = _mm512_setzero_si512();
                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                                p.b0.as_ptr() as *const __m128i,
                            ));
                            let tw_u64 = (*tw_blk0.add(c) as u64) | ((*tw_blk1.add(c) as u64) << 32);
                            let tw8 = _mm512_maskz_mov_epi8(tw_u64, mask8);
                            let ns = load_chunk_nibs_64::<K>(nib_blk0, nib_blk1, c, mask_nib);
                            let (l0, h0) = lookup_nib_1p_to_i16_64(ns[0], tw8, t0, mask7, mask8, zero);
                            let (l1, h1) = lookup_nib_1p_to_i16_64(ns[1], tw8, t0, mask7, mask8, zero);
                            let mut sl = _mm512_add_epi16(l0, _mm512_slli_epi16(l1, 1));
                            let mut sh = _mm512_add_epi16(h0, _mm512_slli_epi16(h1, 1));
                            if K >= 3 {
                                let (l2, h2) = lookup_nib_1p_to_i16_64(ns[2], tw8, t0, mask7, mask8, zero);
                                sl = _mm512_add_epi16(sl, _mm512_slli_epi16(l2, 2));
                                sh = _mm512_add_epi16(sh, _mm512_slli_epi16(h2, 2));
                            }
                            if K == 4 {
                                let (l3, h3) = lookup_nib_1p_to_i16_64(ns[3], tw8, t0, mask7, mask8, zero);
                                sl = _mm512_add_epi16(sl, _mm512_slli_epi16(l3, 3));
                                sh = _mm512_add_epi16(sh, _mm512_slli_epi16(h3, 3));
                            }
                            a_lo = _mm512_add_epi16(a_lo, sl);
                            a_hi = _mm512_add_epi16(a_hi, sh);
                        }
                        acc0 = _mm512_add_epi32(acc0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a_lo)));
                        acc1 = _mm512_add_epi32(acc1, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a_lo, 1)));
                        acc2 = _mm512_add_epi32(acc2, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a_hi)));
                        acc3 = _mm512_add_epi32(acc3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a_hi, 1)));
                        k += sub;
                    }
                }
                1 => {
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(i16_batch_m1);
                        let mut a_lo = _mm512_setzero_si512();
                        let mut a_hi = _mm512_setzero_si512();
                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                                p.b0.as_ptr() as *const __m128i,
                            ));
                            let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                                p.b1.as_ptr() as *const __m128i,
                            ));
                            let tw_u64 = (*tw_blk0.add(c) as u64) | ((*tw_blk1.add(c) as u64) << 32);
                            let tw8 = _mm512_maskz_mov_epi8(tw_u64, mask8);
                            let ns = load_chunk_nibs_64::<K>(nib_blk0, nib_blk1, c, mask_nib);
                            let (l0, h0) = lookup_nib_2p_i16_64(ns[0], tw8, t0, t1, mask7, mask8, zero);
                            let (l1, h1) = lookup_nib_2p_i16_64(ns[1], tw8, t0, t1, mask7, mask8, zero);
                            let mut sl = _mm512_add_epi16(l0, _mm512_slli_epi16(l1, 1));
                            let mut sh = _mm512_add_epi16(h0, _mm512_slli_epi16(h1, 1));
                            if K >= 3 {
                                let (l2, h2) = lookup_nib_2p_i16_64(ns[2], tw8, t0, t1, mask7, mask8, zero);
                                sl = _mm512_add_epi16(sl, _mm512_slli_epi16(l2, 2));
                                sh = _mm512_add_epi16(sh, _mm512_slli_epi16(h2, 2));
                            }
                            if K == 4 {
                                let (l3, h3) = lookup_nib_2p_i16_64(ns[3], tw8, t0, t1, mask7, mask8, zero);
                                sl = _mm512_add_epi16(sl, _mm512_slli_epi16(l3, 3));
                                sh = _mm512_add_epi16(sh, _mm512_slli_epi16(h3, 3));
                            }
                            a_lo = _mm512_add_epi16(a_lo, sl);
                            a_hi = _mm512_add_epi16(a_hi, sh);
                        }
                        acc0 = _mm512_add_epi32(acc0, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a_lo)));
                        acc1 = _mm512_add_epi32(acc1, _mm512_cvtepi16_epi32(_mm512_castsi512_si256(a_hi)));
                        acc2 = _mm512_add_epi32(acc2, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a_lo, 1)));
                        acc3 = _mm512_add_epi32(acc3, _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(a_hi, 1)));
                        k += sub;
                    }
                    let (n0, n1, n2, n3) = deinterleave_unpack_acc(acc0, acc1, acc2, acc3);
                    acc0 = n0;
                    acc1 = n1;
                    acc2 = n2;
                    acc3 = n3;
                }
                _ => {
                    for k in 0..len {
                        let c = c0 + k;
                        let p = &all_planes[c];
                        let t0 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                            p.b0.as_ptr() as *const __m128i,
                        ));
                        let t1 = _mm512_broadcast_i32x4(_mm_loadu_si128(
                            p.b1.as_ptr() as *const __m128i,
                        ));
                        let tw_u64 = (*tw_blk0.add(c) as u64) | ((*tw_blk1.add(c) as u64) << 32);
                        let tw8 = _mm512_maskz_mov_epi8(tw_u64, mask8);
                        let ns = load_chunk_nibs_64::<K>(nib_blk0, nib_blk1, c, mask_nib);
                        let mut add_nib = |nib: __m512i, sh: u32| {
                            let (lo, hi) = lookup_nib_2p_i16_64(nib, tw8, t0, t1, mask7, mask8, zero);
                            let d0 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(lo));
                            let d1 = _mm512_cvtepi16_epi32(_mm512_castsi512_si256(hi));
                            let d2 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(lo, 1));
                            let d3 = _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64(hi, 1));
                            match sh {
                                0 => {
                                    acc0 = _mm512_add_epi32(acc0, d0);
                                    acc1 = _mm512_add_epi32(acc1, d1);
                                    acc2 = _mm512_add_epi32(acc2, d2);
                                    acc3 = _mm512_add_epi32(acc3, d3);
                                }
                                1 => {
                                    acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32::<1>(d0));
                                    acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32::<1>(d1));
                                    acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32::<1>(d2));
                                    acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32::<1>(d3));
                                }
                                2 => {
                                    acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32::<2>(d0));
                                    acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32::<2>(d1));
                                    acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32::<2>(d2));
                                    acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32::<2>(d3));
                                }
                                _ => {
                                    acc0 = _mm512_add_epi32(acc0, _mm512_slli_epi32::<3>(d0));
                                    acc1 = _mm512_add_epi32(acc1, _mm512_slli_epi32::<3>(d1));
                                    acc2 = _mm512_add_epi32(acc2, _mm512_slli_epi32::<3>(d2));
                                    acc3 = _mm512_add_epi32(acc3, _mm512_slli_epi32::<3>(d3));
                                }
                            }
                        };
                        add_nib(ns[0], 0);
                        add_nib(ns[1], 1);
                        if K >= 3 {
                            add_nib(ns[2], 2);
                        }
                        if K == 4 {
                            add_nib(ns[3], 3);
                        }
                    }
                    let (n0, n1, n2, n3) = deinterleave_unpack_acc(acc0, acc1, acc2, acc3);
                    acc0 = n0;
                    acc1 = n1;
                    acc2 = n2;
                    acc3 = n3;
                }
            }

            // Flush group accumulator once per 128/256 weights in natural order:
            // f += acc32 * (w_scale * x_scale)
            let xs = _mm512_set1_ps(x_scales[g]);
            let sc_ptr0 = layer.group_scales.as_ptr().add((b * layer.num_groups + g) * 32);
            let sc_ptr1 = layer.group_scales.as_ptr().add((b1 * layer.num_groups + g) * 32);

            let s0 = _mm512_mul_ps(_mm512_loadu_ps(sc_ptr0), xs);
            let s1 = _mm512_mul_ps(_mm512_loadu_ps(sc_ptr0.add(16)), xs);
            let s2 = _mm512_mul_ps(_mm512_loadu_ps(sc_ptr1), xs);
            let s3 = _mm512_mul_ps(_mm512_loadu_ps(sc_ptr1.add(16)), xs);

            f0 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc0), s0, f0);
            f1 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc1), s1, f1);
            f2 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc2), s2, f2);
            f3 = _mm512_fmadd_ps(_mm512_cvtepi32_ps(acc3), s3, f3);
        }

        let mut tmp = [0.0f32; 64];
        _mm512_storeu_ps(tmp.as_mut_ptr(), f0);
        _mm512_storeu_ps(tmp.as_mut_ptr().add(16), f1);
        _mm512_storeu_ps(tmp.as_mut_ptr().add(32), f2);
        _mm512_storeu_ps(tmp.as_mut_ptr().add(48), f3);

        let max_out = if has_hi { 64 } else { 32 };
        let valid = (mat.rows - r_base).min(max_out);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&tmp[..valid]);

        b += if has_hi { 2 } else { 1 };
    }
}

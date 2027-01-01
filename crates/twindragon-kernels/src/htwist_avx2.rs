// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Ultra-fast bit-exact multiplier-free AVX2 kernels for Twindragon v0.2 `H-Twist` (`K ∈ {2, 3, 4}`).
//!
//! Storage (100% bit-packed, ZERO wasted bits):
//! - `K = 2` (`H2-Twist`): `1.125 B/chunk` = `2.25 bpw`
//! - `K = 3` (`H3-Twist`): `1.625 B/chunk` = `3.25 bpw`
//! - `K = 4` (`H4-Twist`): `2.125 B/chunk` = `4.25 bpw`
//!
//! Key SIMD design:
//! - Both `twist = 0` (8 magnitudes) and `twist = 1` (8 magnitudes) live in ONE 16-entry table `T16`.
//! - Every nibble lookup is ONE SINGLE 1-cycle `vpshufb` per byte plane — zero blends, zero
//!   variable shifts, zero 2-bank merges, and ZERO vector multiply instructions!
//! - For 8-bit activations (`|x| <= 127`, matching `Q8_K`), `|T16| <= 508` so chunks accumulate
//!   directly in two `i16x16` registers (`16 / 8 / 4` chunks per flush) before widening to `i32`!

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

pub use crate::htwist::{HTwistBlockedMatrix, HTwistGroupedMatrix};
use crate::htwist::{
    build_htwist_tile_planes, prepare_grouped_planes, HTwistPlanes16, TILE_CHUNKS,
};

#[cfg(target_arch = "x86_64")]
pub fn matvec_htwist_avx2(mat: &HTwistBlockedMatrix, x: &[i32], out: &mut [i64]) {
    matvec_htwist_avx2_par(mat, x, out, 1);
}

#[cfg(target_arch = "x86_64")]
pub fn matvec_htwist_avx2_par(
    mat: &HTwistBlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));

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
                2 => matvec_htwist_avx2_worker::<2>(mat, &all_planes, &tile_modes, out, 0, total_blocks, 0),
                3 => matvec_htwist_avx2_worker::<3>(mat, &all_planes, &tile_modes, out, 0, total_blocks, 0),
                4 => matvec_htwist_avx2_worker::<4>(mat, &all_planes, &tile_modes, out, 0, total_blocks, 0),
                _ => unreachable!(),
            }
        }
        return;
    }

    let blocks_per_t = (total_blocks + threads - 1) / threads;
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
                    2 => matvec_htwist_avx2_worker::<2>(mat, planes_ref, modes_ref, out_chunk, b0, b1, r0),
                    3 => matvec_htwist_avx2_worker::<3>(mat, planes_ref, modes_ref, out_chunk, b0, b1, r0),
                    4 => matvec_htwist_avx2_worker::<4>(mat, planes_ref, modes_ref, out_chunk, b0, b1, r0),
                    _ => unreachable!(),
                }
            });
        }
    });
}

/// Expand a 32-bit twist bitmask `tw_u32` into a 32-byte vector where byte `r` is `0x08` if
/// bit `r` is set else `0x00` (5 AVX2 instructions, ZERO branches, ZERO loops!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn expand_twist_mask(tw_u32: u32, byte_sel: __m256i, bit_mask: __m256i, eight: __m256i) -> __m256i {
    let v = _mm256_set1_epi32(tw_u32 as i32);
    let shuf = _mm256_shuffle_epi8(v, byte_sel);
    let masked = _mm256_and_si256(shuf, bit_mask);
    let eq = _mm256_cmpeq_epi8(masked, bit_mask);
    _mm256_and_si256(eq, eight)
}

/// Lookup one 4-bit nibble `nib` (32 rows) in the single 16-entry `T16` table (2-plane `i16` output).
/// Costs ONLY **2 `vpshufb` + 2 `vpunpck` + 2 `vpsignw`** for 32 rows!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn lookup_nib_i16(
    nib: __m256i,
    tw8: __m256i,
    t0: __m256i,
    t1: __m256i,
    mask7: __m256i,
    mask8: __m256i,
    ones16: __m256i,
) -> (__m256i, __m256i) {
    let idx = _mm256_or_si256(_mm256_and_si256(nib, mask7), tw8);
    let b0 = _mm256_shuffle_epi8(t0, idx);
    let b1 = _mm256_shuffle_epi8(t1, idx);
    let is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(nib, mask8), mask8);
    let s_lo = _mm256_or_si256(_mm256_unpacklo_epi8(is_neg, is_neg), ones16);
    let s_hi = _mm256_or_si256(_mm256_unpackhi_epi8(is_neg, is_neg), ones16);
    let v_lo = _mm256_sign_epi16(_mm256_unpacklo_epi8(b0, b1), s_lo);
    let v_hi = _mm256_sign_epi16(_mm256_unpackhi_epi8(b0, b1), s_hi);
    (v_lo, v_hi)
}

/// Lookup one 4-bit nibble `nib` (32 rows) in the single 16-entry `T16` table (1-plane `i8` -> `i16` output).
/// Costs ONLY **1 SINGLE `vpshufb` + 1 `vpsignb`** for 32 rows!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn lookup_nib_1p_to_i16(
    nib: __m256i,
    tw8: __m256i,
    t0: __m256i,
    mask7: __m256i,
    mask8: __m256i,
    ones8: __m256i,
    zero: __m256i,
) -> (__m256i, __m256i) {
    let idx = _mm256_or_si256(_mm256_and_si256(nib, mask7), tw8);
    let b0 = _mm256_shuffle_epi8(t0, idx);
    let is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(nib, mask8), mask8);
    let s8 = _mm256_sign_epi8(b0, _mm256_or_si256(is_neg, ones8));
    let sgn = _mm256_cmpgt_epi8(zero, s8);
    (_mm256_unpacklo_epi8(s8, sgn), _mm256_unpackhi_epi8(s8, sgn))
}

/// Lookup one 4-bit nibble `nib` (32 rows) in 3-plane `i24` -> four `i32x8` vectors.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn lookup_nib_3p_i32(
    nib: __m256i,
    tw8: __m256i,
    t0: __m256i,
    t1: __m256i,
    t2: __m256i,
    mask7: __m256i,
    mask8: __m256i,
    ones8: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let idx = _mm256_or_si256(_mm256_and_si256(nib, mask7), tw8);
    let b0 = _mm256_shuffle_epi8(t0, idx);
    let b1 = _mm256_shuffle_epi8(t1, idx);
    let b2 = _mm256_shuffle_epi8(t2, idx);
    let is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(nib, mask8), mask8);
    let s_pm1 = _mm256_or_si256(is_neg, ones8);

    let f = |p0: __m128i, p1: __m128i, p2: __m128i, sp: __m128i| -> __m256i {
        let v = _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cvtepu8_epi32(p0),
                _mm256_slli_epi32(_mm256_cvtepu8_epi32(p1), 8),
            ),
            _mm256_slli_epi32(_mm256_cvtepi8_epi32(p2), 16),
        );
        _mm256_sign_epi32(v, _mm256_cvtepi8_epi32(sp))
    };

    let b0l = _mm256_castsi256_si128(b0);
    let b0h = _mm256_extracti128_si256(b0, 1);
    let b1l = _mm256_castsi256_si128(b1);
    let b1h = _mm256_extracti128_si256(b1, 1);
    let b2l = _mm256_castsi256_si128(b2);
    let b2h = _mm256_extracti128_si256(b2, 1);
    let sl = _mm256_castsi256_si128(s_pm1);
    let sh = _mm256_extracti128_si256(s_pm1, 1);

    (
        f(b0l, b1l, b2l, sl),
        f(_mm_srli_si128(b0l, 8), _mm_srli_si128(b1l, 8), _mm_srli_si128(b2l, 8), _mm_srli_si128(sl, 8)),
        f(b0h, b1h, b2h, sh),
        f(_mm_srli_si128(b0h, 8), _mm_srli_si128(b1h, 8), _mm_srli_si128(b2h, 8), _mm_srli_si128(sh, 8)),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn load_chunk_nibs<const K: usize>(
    nib_blk: *const u8,
    c: usize,
    mask_nib: __m256i,
) -> [__m256i; 4] {
    let z = _mm256_setzero_si256();
    match K {
        2 => {
            let n01 = _mm256_loadu_si256(nib_blk.add(c * 32) as *const __m256i);
            let n0 = _mm256_and_si256(n01, mask_nib);
            let n1 = _mm256_and_si256(_mm256_srli_epi16(n01, 4), mask_nib);
            [n0, n1, z, z]
        }
        3 => {
            let pair = c >> 1;
            let is_odd = c & 1;
            let p_off = pair * 3 * 32;
            let n01 = _mm256_loadu_si256(nib_blk.add(p_off + is_odd * 32) as *const __m256i);
            let n2p = _mm256_loadu_si256(nib_blk.add(p_off + 2 * 32) as *const __m256i);
            let n0 = _mm256_and_si256(n01, mask_nib);
            let n1 = _mm256_and_si256(_mm256_srli_epi16(n01, 4), mask_nib);
            let n2 = if is_odd == 0 {
                _mm256_and_si256(n2p, mask_nib)
            } else {
                _mm256_and_si256(_mm256_srli_epi16(n2p, 4), mask_nib)
            };
            [n0, n1, n2, z]
        }
        4 => {
            let n01 = _mm256_loadu_si256(nib_blk.add((2 * c) * 32) as *const __m256i);
            let n23 = _mm256_loadu_si256(nib_blk.add((2 * c + 1) * 32) as *const __m256i);
            let n0 = _mm256_and_si256(n01, mask_nib);
            let n1 = _mm256_and_si256(_mm256_srli_epi16(n01, 4), mask_nib);
            let n2 = _mm256_and_si256(n23, mask_nib);
            let n3 = _mm256_and_si256(_mm256_srli_epi16(n23, 4), mask_nib);
            [n0, n1, n2, n3]
        }
        _ => unreachable!(),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_htwist_avx2_worker<const K: usize>(
    mat: &HTwistBlockedMatrix,
    all_planes: &[HTwistPlanes16],
    tile_modes: &[u8],
    out_slice: &mut [i64],
    blk_start: usize,
    blk_end: usize,
    r_offset: usize,
) {
    let mask_nib = _mm256_set1_epi8(0x0F);
    let mask7 = _mm256_set1_epi8(0x07);
    let mask8 = _mm256_set1_epi8(0x08);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();

    // Constants for 5-instruction 32-bit -> 32-byte twist mask expansion:
    // lo128 lane: bytes 0..8 -> byte 0, bytes 8..16 -> byte 1
    // hi128 lane: bytes 0..8 -> byte 2, bytes 8..16 -> byte 3
    let byte_sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );

    let nib_planes_per_block = match K {
        2 => mat.chunks,
        3 => ((mat.chunks + 1) / 2) * 3,
        4 => mat.chunks * 2,
        _ => unreachable!(),
    };

    // Exact overflow-proof i16 accumulation batch length for mode 0 (1-plane) & mode 1 (8-bit Q8_K)!
    let i16_batch_m1: usize = match K {
        2 => 16, // 16 * 3 * 512 = 24,576 < 32,767
        3 => 8,  //  8 * 7 * 512 = 28,672 < 32,767
        4 => 4,  //  4 * 15 * 512 = 30,720 < 32,767
        _ => 4,
    };
    let i16_batch_m0: usize = 16; // 16 * 15 * 127 = 30,480 < 32,767 for ALL K <= 4!

    for b in blk_start..blk_end {
        let r_base = b * 32;
        let nib_blk = mat.nibs.as_ptr().add(b * nib_planes_per_block * 32);
        let tw_blk = mat.twists.as_ptr().add(b * mat.chunks);
        let mut acc64 = [0i64; 32];

        let mut c0 = 0usize;
        let mut tile_idx = 0usize;
        while c0 < mat.chunks {
            let len = (mat.chunks - c0).min(TILE_CHUNKS);
            let mode = tile_modes[tile_idx];
            tile_idx += 1;

            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            match mode {
                0 => {
                    // 1-plane fast-i16 path (signed 6-bit activations, 1 single vpshufb per nibble!)
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(i16_batch_m0);
                        let mut a_lo = _mm256_setzero_si256();
                        let mut a_hi = _mm256_setzero_si256();
                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                p.b0.as_ptr() as *const __m128i,
                            ));
                            let tw8 = expand_twist_mask(*tw_blk.add(c), byte_sel, bit_mask, mask8);
                            let ns = load_chunk_nibs::<K>(nib_blk, c, mask_nib);

                            let (l0, h0) = lookup_nib_1p_to_i16(ns[0], tw8, t0, mask7, mask8, ones8, zero);
                            let (l1, h1) = lookup_nib_1p_to_i16(ns[1], tw8, t0, mask7, mask8, ones8, zero);
                            let mut sl = _mm256_add_epi16(l0, _mm256_slli_epi16(l1, 1));
                            let mut sh = _mm256_add_epi16(h0, _mm256_slli_epi16(h1, 1));
                            if K >= 3 {
                                let (l2, h2) = lookup_nib_1p_to_i16(ns[2], tw8, t0, mask7, mask8, ones8, zero);
                                sl = _mm256_add_epi16(sl, _mm256_slli_epi16(l2, 2));
                                sh = _mm256_add_epi16(sh, _mm256_slli_epi16(h2, 2));
                            }
                            if K == 4 {
                                let (l3, h3) = lookup_nib_1p_to_i16(ns[3], tw8, t0, mask7, mask8, ones8, zero);
                                sl = _mm256_add_epi16(sl, _mm256_slli_epi16(l3, 3));
                                sh = _mm256_add_epi16(sh, _mm256_slli_epi16(h3, 3));
                            }
                            a_lo = _mm256_add_epi16(a_lo, sl);
                            a_hi = _mm256_add_epi16(a_hi, sh);
                        }
                        acc0 = _mm256_add_epi32(acc0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_lo)));
                        acc1 = _mm256_add_epi32(acc1, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_hi)));
                        acc2 = _mm256_add_epi32(acc2, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_lo, 1)));
                        acc3 = _mm256_add_epi32(acc3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_hi, 1)));
                        k += sub;
                    }
                }
                1 => {
                    // 8-bit Q8_K fast-i16 path (|T16| <= 512): ZERO per-chunk i32 widening, ZERO blends, ZERO shifts!
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(i16_batch_m1);
                        let mut a_lo = _mm256_setzero_si256();
                        let mut a_hi = _mm256_setzero_si256();
                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                p.b0.as_ptr() as *const __m128i,
                            ));
                            let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                p.b1.as_ptr() as *const __m128i,
                            ));
                            let tw8 = expand_twist_mask(*tw_blk.add(c), byte_sel, bit_mask, mask8);
                            let ns = load_chunk_nibs::<K>(nib_blk, c, mask_nib);

                            let (l0, h0) = lookup_nib_i16(ns[0], tw8, t0, t1, mask7, mask8, ones16);
                            let (l1, h1) = lookup_nib_i16(ns[1], tw8, t0, t1, mask7, mask8, ones16);
                            let mut sl = _mm256_add_epi16(l0, _mm256_slli_epi16(l1, 1));
                            let mut sh = _mm256_add_epi16(h0, _mm256_slli_epi16(h1, 1));
                            if K >= 3 {
                                let (l2, h2) = lookup_nib_i16(ns[2], tw8, t0, t1, mask7, mask8, ones16);
                                sl = _mm256_add_epi16(sl, _mm256_slli_epi16(l2, 2));
                                sh = _mm256_add_epi16(sh, _mm256_slli_epi16(h2, 2));
                            }
                            if K == 4 {
                                let (l3, h3) = lookup_nib_i16(ns[3], tw8, t0, t1, mask7, mask8, ones16);
                                sl = _mm256_add_epi16(sl, _mm256_slli_epi16(l3, 3));
                                sh = _mm256_add_epi16(sh, _mm256_slli_epi16(h3, 3));
                            }
                            a_lo = _mm256_add_epi16(a_lo, sl);
                            a_hi = _mm256_add_epi16(a_hi, sh);
                        }
                        acc0 = _mm256_add_epi32(acc0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_lo)));
                        acc1 = _mm256_add_epi32(acc1, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_hi)));
                        acc2 = _mm256_add_epi32(acc2, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_lo, 1)));
                        acc3 = _mm256_add_epi32(acc3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_hi, 1)));
                        k += sub;
                    }
                }
                2 => {
                    // Wide 2-plane path (|T16| <= 32767, up to signed 14-bit activations)
                    for k in 0..len {
                        let c = c0 + k;
                        let p = &all_planes[c];
                        let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b0.as_ptr() as *const __m128i));
                        let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b1.as_ptr() as *const __m128i));
                        let tw8 = expand_twist_mask(*tw_blk.add(c), byte_sel, bit_mask, mask8);
                        let ns = load_chunk_nibs::<K>(nib_blk, c, mask_nib);

                        let mut add_nib = |nib: __m256i, sh: i32| {
                            let (lo, hi) = lookup_nib_i16(nib, tw8, t0, t1, mask7, mask8, ones16);
                            let d0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(lo));
                            let d1 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(hi));
                            let d2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(lo, 1));
                            let d3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(hi, 1));
                            match sh {
                                0 => {
                                    acc0 = _mm256_add_epi32(acc0, d0);
                                    acc1 = _mm256_add_epi32(acc1, d1);
                                    acc2 = _mm256_add_epi32(acc2, d2);
                                    acc3 = _mm256_add_epi32(acc3, d3);
                                }
                                1 => {
                                    acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(d0, 1));
                                    acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(d1, 1));
                                    acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(d2, 1));
                                    acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(d3, 1));
                                }
                                2 => {
                                    acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(d0, 2));
                                    acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(d1, 2));
                                    acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(d2, 2));
                                    acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(d3, 2));
                                }
                                _ => {
                                    acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(d0, 3));
                                    acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(d1, 3));
                                    acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(d2, 3));
                                    acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(d3, 3));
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
                }
                _ => {
                    // Full 15-bit 3-plane path
                    for k in 0..len {
                        let c = c0 + k;
                        let p = &all_planes[c];
                        let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b0.as_ptr() as *const __m128i));
                        let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b1.as_ptr() as *const __m128i));
                        let t2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b2.as_ptr() as *const __m128i));
                        let tw8 = expand_twist_mask(*tw_blk.add(c), byte_sel, bit_mask, mask8);
                        let ns = load_chunk_nibs::<K>(nib_blk, c, mask_nib);

                        let (d0, d1, d2, d3) = lookup_nib_3p_i32(ns[0], tw8, t0, t1, t2, mask7, mask8, ones8);
                        acc0 = _mm256_add_epi32(acc0, d0);
                        acc1 = _mm256_add_epi32(acc1, d1);
                        acc2 = _mm256_add_epi32(acc2, d2);
                        acc3 = _mm256_add_epi32(acc3, d3);

                        let (d0, d1, d2, d3) = lookup_nib_3p_i32(ns[1], tw8, t0, t1, t2, mask7, mask8, ones8);
                        acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(d0, 1));
                        acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(d1, 1));
                        acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(d2, 1));
                        acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(d3, 1));

                        if K >= 3 {
                            let (d0, d1, d2, d3) = lookup_nib_3p_i32(ns[2], tw8, t0, t1, t2, mask7, mask8, ones8);
                            acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(d0, 2));
                            acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(d1, 2));
                            acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(d2, 2));
                            acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(d3, 2));
                        }
                        if K == 4 {
                            let (d0, d1, d2, d3) = lookup_nib_3p_i32(ns[3], tw8, t0, t1, t2, mask7, mask8, ones8);
                            acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(d0, 3));
                            acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(d1, 3));
                            acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(d2, 3));
                            acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(d3, 3));
                        }
                    }
                }
            }

            let mut tmp = [0i32; 32];
            _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc0);
            _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, acc1);
            _mm256_storeu_si256(tmp.as_mut_ptr().add(16) as *mut __m256i, acc2);
            _mm256_storeu_si256(tmp.as_mut_ptr().add(24) as *mut __m256i, acc3);
            for i in 0..32 {
                acc64[i] += tmp[i] as i64;
            }
            c0 += len;
        }

        let valid = (mat.rows - r_base).min(32);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&acc64[..valid]);
    }
}

/// Real LLM matvec `out = W_htwist * x_f32` using:
/// 1. Optional online multiplier-free FWHT (`x' = Q x`),
/// 2. Per-group symmetric integer activation quantization (`qmax = 127` for A8 matching `Q8_K`,
///    or `qmax = 31` for A6 1-plane!),
/// 3. Bit-exact multiplier-free AVX2 `H-Twist` tile kernel, flushing each group with `group_scale * x_scale`!
#[cfg(target_arch = "x86_64")]
pub fn matvec_htwist_grouped_avx2_par(
    layer: &HTwistGroupedMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    assert_eq!(x_f32.len(), cols);
    assert_eq!(out.len(), layer.mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    assert!(layer.group_chunks <= TILE_CHUNKS, "group_chunks must be <= 64");

    let (all_planes, group_modes, x_scales) = prepare_grouped_planes(layer, x_f32, qmax);

    // Parallel AVX2 bit-exact select-add execution over row blocks.
    let total_blocks = layer.mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
    if threads == 1 {
        unsafe {
            match layer.mat.k_bits {
                2 => matvec_htwist_grouped_worker::<2>(layer, &all_planes, &group_modes, &x_scales, out, 0, total_blocks, 0),
                3 => matvec_htwist_grouped_worker::<3>(layer, &all_planes, &group_modes, &x_scales, out, 0, total_blocks, 0),
                4 => matvec_htwist_grouped_worker::<4>(layer, &all_planes, &group_modes, &x_scales, out, 0, total_blocks, 0),
                _ => unreachable!(),
            }
        }
        return;
    }

    let blocks_per_t = (total_blocks + threads - 1) / threads;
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
                    2 => matvec_htwist_grouped_worker::<2>(layer, planes_ref, modes_ref, xs_ref, out_chunk, b0, b1, r0),
                    3 => matvec_htwist_grouped_worker::<3>(layer, planes_ref, modes_ref, xs_ref, out_chunk, b0, b1, r0),
                    4 => matvec_htwist_grouped_worker::<4>(layer, planes_ref, modes_ref, xs_ref, out_chunk, b0, b1, r0),
                    _ => unreachable!(),
                }
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_htwist_grouped_worker<const K: usize>(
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
    let mask_nib = _mm256_set1_epi8(0x0F);
    let mask7 = _mm256_set1_epi8(0x07);
    let mask8 = _mm256_set1_epi8(0x08);
    let ones8 = _mm256_set1_epi8(1);
    let ones16 = _mm256_set1_epi16(1);
    let zero = _mm256_setzero_si256();

    let byte_sel = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
    );
    let bit_mask = _mm256_setr_epi8(
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
        1, 2, 4, 8, 16, 32, 64, -128, 1, 2, 4, 8, 16, 32, 64, -128,
    );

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

    for b in blk_start..blk_end {
        let r_base = b * 32;
        let nib_blk = mat.nibs.as_ptr().add(b * nib_planes_per_block * 32);
        let tw_blk = mat.twists.as_ptr().add(b * mat.chunks);

        let mut f0 = _mm256_setzero_ps();
        let mut f1 = _mm256_setzero_ps();
        let mut f2 = _mm256_setzero_ps();
        let mut f3 = _mm256_setzero_ps();

        for g in 0..layer.num_groups {
            let c0 = g * layer.group_chunks;
            let len = layer.group_chunks;
            let mode = group_modes[g];

            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            match mode {
                0 => {
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(i16_batch_m0);
                        let mut a_lo = _mm256_setzero_si256();
                        let mut a_hi = _mm256_setzero_si256();
                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b0.as_ptr() as *const __m128i));
                            let tw8 = expand_twist_mask(*tw_blk.add(c), byte_sel, bit_mask, mask8);
                            let ns = load_chunk_nibs::<K>(nib_blk, c, mask_nib);
                            let (l0, h0) = lookup_nib_1p_to_i16(ns[0], tw8, t0, mask7, mask8, ones8, zero);
                            let (l1, h1) = lookup_nib_1p_to_i16(ns[1], tw8, t0, mask7, mask8, ones8, zero);
                            let mut sl = _mm256_add_epi16(l0, _mm256_slli_epi16(l1, 1));
                            let mut sh = _mm256_add_epi16(h0, _mm256_slli_epi16(h1, 1));
                            if K >= 3 {
                                let (l2, h2) = lookup_nib_1p_to_i16(ns[2], tw8, t0, mask7, mask8, ones8, zero);
                                sl = _mm256_add_epi16(sl, _mm256_slli_epi16(l2, 2));
                                sh = _mm256_add_epi16(sh, _mm256_slli_epi16(h2, 2));
                            }
                            if K == 4 {
                                let (l3, h3) = lookup_nib_1p_to_i16(ns[3], tw8, t0, mask7, mask8, ones8, zero);
                                sl = _mm256_add_epi16(sl, _mm256_slli_epi16(l3, 3));
                                sh = _mm256_add_epi16(sh, _mm256_slli_epi16(h3, 3));
                            }
                            a_lo = _mm256_add_epi16(a_lo, sl);
                            a_hi = _mm256_add_epi16(a_hi, sh);
                        }
                        acc0 = _mm256_add_epi32(acc0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_lo)));
                        acc1 = _mm256_add_epi32(acc1, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_hi)));
                        acc2 = _mm256_add_epi32(acc2, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_lo, 1)));
                        acc3 = _mm256_add_epi32(acc3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_hi, 1)));
                        k += sub;
                    }
                }
                1 => {
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(i16_batch_m1);
                        let mut a_lo = _mm256_setzero_si256();
                        let mut a_hi = _mm256_setzero_si256();
                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b0.as_ptr() as *const __m128i));
                            let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b1.as_ptr() as *const __m128i));
                            let tw8 = expand_twist_mask(*tw_blk.add(c), byte_sel, bit_mask, mask8);
                            let ns = load_chunk_nibs::<K>(nib_blk, c, mask_nib);
                            let (l0, h0) = lookup_nib_i16(ns[0], tw8, t0, t1, mask7, mask8, ones16);
                            let (l1, h1) = lookup_nib_i16(ns[1], tw8, t0, t1, mask7, mask8, ones16);
                            let mut sl = _mm256_add_epi16(l0, _mm256_slli_epi16(l1, 1));
                            let mut sh = _mm256_add_epi16(h0, _mm256_slli_epi16(h1, 1));
                            if K >= 3 {
                                let (l2, h2) = lookup_nib_i16(ns[2], tw8, t0, t1, mask7, mask8, ones16);
                                sl = _mm256_add_epi16(sl, _mm256_slli_epi16(l2, 2));
                                sh = _mm256_add_epi16(sh, _mm256_slli_epi16(h2, 2));
                            }
                            if K == 4 {
                                let (l3, h3) = lookup_nib_i16(ns[3], tw8, t0, t1, mask7, mask8, ones16);
                                sl = _mm256_add_epi16(sl, _mm256_slli_epi16(l3, 3));
                                sh = _mm256_add_epi16(sh, _mm256_slli_epi16(h3, 3));
                            }
                            a_lo = _mm256_add_epi16(a_lo, sl);
                            a_hi = _mm256_add_epi16(a_hi, sh);
                        }
                        acc0 = _mm256_add_epi32(acc0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_lo)));
                        acc1 = _mm256_add_epi32(acc1, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a_hi)));
                        acc2 = _mm256_add_epi32(acc2, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_lo, 1)));
                        acc3 = _mm256_add_epi32(acc3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a_hi, 1)));
                        k += sub;
                    }
                }
                _ => {
                    for k in 0..len {
                        let c = c0 + k;
                        let p = &all_planes[c];
                        let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b0.as_ptr() as *const __m128i));
                        let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(p.b1.as_ptr() as *const __m128i));
                        let tw8 = expand_twist_mask(*tw_blk.add(c), byte_sel, bit_mask, mask8);
                        let ns = load_chunk_nibs::<K>(nib_blk, c, mask_nib);
                        let (l0, h0) = lookup_nib_i16(ns[0], tw8, t0, t1, mask7, mask8, ones16);
                        acc0 = _mm256_add_epi32(acc0, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(l0)));
                        acc1 = _mm256_add_epi32(acc1, _mm256_cvtepi16_epi32(_mm256_castsi256_si128(h0)));
                        acc2 = _mm256_add_epi32(acc2, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(l0, 1)));
                        acc3 = _mm256_add_epi32(acc3, _mm256_cvtepi16_epi32(_mm256_extracti128_si256(h0, 1)));
                        let (l1, h1) = lookup_nib_i16(ns[1], tw8, t0, t1, mask7, mask8, ones16);
                        acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(l1)), 1));
                        acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(h1)), 1));
                        acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(l1, 1)), 1));
                        acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(h1, 1)), 1));
                        if K >= 3 {
                            let (l2, h2) = lookup_nib_i16(ns[2], tw8, t0, t1, mask7, mask8, ones16);
                            acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(l2)), 2));
                            acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(h2)), 2));
                            acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(l2, 1)), 2));
                            acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(h2, 1)), 2));
                        }
                        if K == 4 {
                            let (l3, h3) = lookup_nib_i16(ns[3], tw8, t0, t1, mask7, mask8, ones16);
                            acc0 = _mm256_add_epi32(acc0, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(l3)), 3));
                            acc1 = _mm256_add_epi32(acc1, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(h3)), 3));
                            acc2 = _mm256_add_epi32(acc2, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(l3, 1)), 3));
                            acc3 = _mm256_add_epi32(acc3, _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(h3, 1)), 3));
                        }
                    }
                }
            }

            // Flush group accumulator once per 128/256 weights: f += acc32 * (w_scale * x_scale)
            let xs = _mm256_set1_ps(x_scales[g]);
            let sc_ptr = layer.group_scales.as_ptr().add((b * layer.num_groups + g) * 32);
            let s0 = _mm256_mul_ps(_mm256_loadu_ps(sc_ptr), xs);
            let s1 = _mm256_mul_ps(_mm256_loadu_ps(sc_ptr.add(8)), xs);
            let s2 = _mm256_mul_ps(_mm256_loadu_ps(sc_ptr.add(16)), xs);
            let s3 = _mm256_mul_ps(_mm256_loadu_ps(sc_ptr.add(24)), xs);

            f0 = _mm256_add_ps(f0, _mm256_mul_ps(_mm256_cvtepi32_ps(acc0), s0));
            f1 = _mm256_add_ps(f1, _mm256_mul_ps(_mm256_cvtepi32_ps(acc1), s1));
            f2 = _mm256_add_ps(f2, _mm256_mul_ps(_mm256_cvtepi32_ps(acc2), s2));
            f3 = _mm256_add_ps(f3, _mm256_mul_ps(_mm256_cvtepi32_ps(acc3), s3));
        }

        let mut tmp = [0.0f32; 32];
        _mm256_storeu_ps(tmp.as_mut_ptr(), f0);
        _mm256_storeu_ps(tmp.as_mut_ptr().add(8), f1);
        _mm256_storeu_ps(tmp.as_mut_ptr().add(16), f2);
        _mm256_storeu_ps(tmp.as_mut_ptr().add(24), f3);

        let valid = (mat.rows - r_base).min(32);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&tmp[..valid]);
    }
}


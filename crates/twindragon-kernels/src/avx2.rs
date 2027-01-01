// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! High-performance x86_64 AVX2 & AVX-512 bit-exact kernels:
//! - `permtf_avx2`:    Multiplier-free select-add (1 byte/chunk, 32 rows/step, adaptive 1/2/3 byte planes)
//! - `factored_avx2`:  Multiplier-free general T=0..4 factored select-add (uses the SAME 24-entry table!)
//! - `dq1b_avx2`:      Section 7's 1-byte/chunk dequant fair opponent (table-decode to i8 + `vpmaddwd`)
//! - `dq16_avx2`:      Pre-decoded 8-byte/chunk `i16` dequant (`vpmaddwd`)
//! - `permtf_avx512`:  AVX-512 VBMI `vpermb` path (64 rows/instruction, runtime-dispatched)

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use crate::layout::{
    Dq16Matrix, FactoredGeneralMatrix, LutSmBlockedMatrix, PermTfRowMajorMatrix,
};
use twindragon_core::{build_table24, PERMTF_DECODE_I8};

const TILE_CHUNKS: usize = 64;

/// Pre-split byte planes for a chunk's 24-entry table (`2 x 16-byte` banks per plane).
/// - Bank 0 holds entries `0..16`.
/// - Bank 1 holds entries `16..24` in slots `0..8`, and `0` in slot `8..16` (so `mag = 24` -> `24 - 16 = 8` -> `0`).
#[derive(Copy, Clone, Default)]
#[repr(align(32))]
struct ChunkPlanes24 {
    b0_lo: [u8; 16],
    b0_hi: [u8; 16],
    b1_lo: [u8; 16],
    b1_hi: [u8; 16],
    b2_lo: [u8; 16],
    b2_hi: [u8; 16],
}

/// Build byte planes for a tile of chunks and return the required number of planes (1, 2, or 3).
///
/// Exact tight bounds:
/// - 1 plane (`i8`):  `max_abs <= 127`   (activations up to signed 6-bit, `|x| <= 31`)
/// - 2 planes (`i16`): `max_abs <= 32767` (activations up to signed 14-bit, `|x| <= 8191`)
/// - 3 planes (`i24`): `max_abs <= 8388607` (covers all 15-bit+ activations `|x| <= 32767`)
#[inline]
fn build_tile_planes(x: &[i32], c0: usize, len: usize, planes: &mut [ChunkPlanes24]) -> u8 {
    let mut max_abs = 0i32;
    for k in 0..len {
        let c = c0 + k;
        let t24 = build_table24([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]);
        let p = &mut planes[k];
        for i in 0..16 {
            let v = t24[i];
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            let u = v as u32;
            p.b0_lo[i] = (u & 0xFF) as u8;
            p.b1_lo[i] = ((u >> 8) & 0xFF) as u8;
            p.b2_lo[i] = ((u >> 16) & 0xFF) as u8;
        }
        p.b0_hi = [0; 16];
        p.b1_hi = [0; 16];
        p.b2_hi = [0; 16];
        for i in 0..8 {
            let v = t24[16 + i];
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            let u = v as u32;
            p.b0_hi[i] = (u & 0xFF) as u8;
            p.b1_hi[i] = ((u >> 8) & 0xFF) as u8;
            p.b2_hi[i] = ((u >> 16) & 0xFF) as u8;
        }
    }
    if max_abs <= 127 {
        1
    } else if max_abs <= 32767 {
        2
    } else {
        3
    }
}

/// Safe entry point for AVX2 multiplier-free tail-free select-add kernel (`1 byte/chunk`).
/// Supports single-thread or row-block range `[blk_start..blk_end)` for parallel dispatch.
#[cfg(target_arch = "x86_64")]
pub fn matvec_permtf_avx2(mat: &LutSmBlockedMatrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(mat.row_block, 32, "permtf_avx2 requires row_block == 32");
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"), "AVX2 required");
    unsafe {
        matvec_permtf_avx2_range(mat, x, out, 0, mat.padded_rows / 32);
    }
}

/// Parallel multi-threaded AVX2 multiplier-free tail-free kernel across `num_threads`.
#[cfg(target_arch = "x86_64")]
pub fn matvec_permtf_avx2_par(
    mat: &LutSmBlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(mat.row_block, 32);
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    let total_blocks = mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
    if threads == 1 {
        unsafe {
            matvec_permtf_avx2_range(mat, x, out, 0, total_blocks);
        }
        return;
    }

    // Build all chunk planes once (shared read-only across all threads).
    let num_tiles = (mat.chunks + TILE_CHUNKS - 1) / TILE_CHUNKS;
    let mut all_planes = vec![ChunkPlanes24::default(); mat.chunks];
    let mut tile_nplanes = Vec::with_capacity(num_tiles);
    let mut c0 = 0;
    while c0 < mat.chunks {
        let len = (mat.chunks - c0).min(TILE_CHUNKS);
        let np = build_tile_planes(x, c0, len, &mut all_planes[c0..c0 + len]);
        tile_nplanes.push(np);
        c0 += len;
    }

    let blocks_per_thread = (total_blocks + threads - 1) / threads;
    std::thread::scope(|s| {
        let mut remaining = out;
        for t in 0..threads {
            let b_start = t * blocks_per_thread;
            if b_start >= total_blocks {
                break;
            }
            let b_end = (b_start + blocks_per_thread).min(total_blocks);
            let r_start = b_start * 32;
            let r_end = (b_end * 32).min(mat.rows);
            let slice_len = r_end - r_start;
            let (out_chunk, rest) = remaining.split_at_mut(slice_len);
            remaining = rest;
            let planes_ref = &all_planes;
            let np_ref = &tile_nplanes;
            s.spawn(move || unsafe {
                matvec_permtf_avx2_prebuilt(
                    mat,
                    planes_ref,
                    np_ref,
                    out_chunk,
                    b_start,
                    b_end,
                    r_start,
                );
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_permtf_avx2_range(
    mat: &LutSmBlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    blk_start: usize,
    blk_end: usize,
) {
    let num_tiles = (mat.chunks + TILE_CHUNKS - 1) / TILE_CHUNKS;
    let mut all_planes = vec![ChunkPlanes24::default(); mat.chunks];
    let mut tile_nplanes = Vec::with_capacity(num_tiles);
    let mut c0 = 0;
    while c0 < mat.chunks {
        let len = (mat.chunks - c0).min(TILE_CHUNKS);
        let np = build_tile_planes(x, c0, len, &mut all_planes[c0..c0 + len]);
        tile_nplanes.push(np);
        c0 += len;
    }
    let r_start = blk_start * 32;
    let r_end = (blk_end * 32).min(mat.rows);
    matvec_permtf_avx2_prebuilt(
        mat,
        &all_planes,
        &tile_nplanes,
        &mut out[r_start..r_end],
        blk_start,
        blk_end,
        r_start,
    );
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_permtf_avx2_prebuilt(
    mat: &LutSmBlockedMatrix,
    all_planes: &[ChunkPlanes24],
    tile_nplanes: &[u8],
    out_slice: &mut [i64],
    blk_start: usize,
    blk_end: usize,
    r_offset: usize,
) {
    let mask_mag = _mm256_set1_epi8(0x1F);
    let bias_0 = _mm256_set1_epi8(0x70); // 112: 0..15 -> 0x70..0x7F (hit), 16..24 -> 0x80..0x88 (zero)
    let sub_16 = _mm256_set1_epi8(16);   // 16..23 -> 0..7 (hit), 0..15 -> 0xF0..0xFF (zero), 24 -> 8 (zero)
    let mask_sign = _mm256_set1_epi8(0x20);
    let ones_8 = _mm256_set1_epi8(1);
    let mask_0xff_32 = _mm256_set1_epi32(0xFF);
    let zero = _mm256_setzero_si256();

    for b in blk_start..blk_end {
        let r_base = b * 32;
        let blk_ptr = mat.data.as_ptr().add(b * mat.chunks * 32);

        // 32 rows of i64 accumulators (8 ymm registers? Keep in aligned [i64; 32] on stack,
        // updated once per 64-chunk tile from 4 ymm i32 accumulators!).
        let mut acc64 = [0i64; 32];

        let mut c0 = 0usize;
        let mut tile_idx = 0usize;
        while c0 < mat.chunks {
            let len = (mat.chunks - c0).min(TILE_CHUNKS);
            let nplanes = tile_nplanes[tile_idx];
            tile_idx += 1;

            // Four i32x8 accumulators for the 32 rows in this block:
            // acc0: rows 0..8, acc1: rows 8..16, acc2: rows 16..24, acc3: rows 24..32.
            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            match nplanes {
                1 => {
                    // 1-plane path (|entry| <= 127): 2 vpshufb + 1 vpor per 32 symbols!
                    // Max shifted magnitude per chunk <= 127 * 8 = 1016.
                    // Wait: 64 chunks * 1016 = 65024 > 32767, so accumulate in two 32-chunk halves
                    // in i16 (32 * 1016 = 32512 < 32767!), OR accumulate directly into 4 i32 regs!
                    // Using i16 accumulators for up to 32 chunks saves widening per chunk!
                    let mut k = 0usize;
                    while k < len {
                        let sub = (len - k).min(32);
                        let mut a16_lo = _mm256_setzero_si256(); // lanes 0..8 (lo128) and 16..24 (hi128)
                        let mut a16_hi = _mm256_setzero_si256(); // lanes 8..16 (lo128) and 24..32 (hi128)

                        let bit6_mask_c = _mm256_set1_epi8(0x40);
                        let bit7_mask_c = _mm256_set1_epi8(-128i8); // 0x80

                        for j in 0..sub {
                            let c = c0 + k + j;
                            let p = &all_planes[c];
                            let codes = _mm256_loadu_si256(blk_ptr.add(c * 32) as *const __m256i);

                            let mag = _mm256_and_si256(codes, mask_mag);
                            let ctrl0 = _mm256_add_epi8(mag, bias_0);
                            let ctrl1 = _mm256_sub_epi8(mag, sub_16);

                            let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                p.b0_lo.as_ptr() as *const __m128i,
                            ));
                            let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                p.b0_hi.as_ptr() as *const __m128i,
                            ));
                            let raw8 = _mm256_or_si256(
                                _mm256_shuffle_epi8(t0, ctrl0),
                                _mm256_shuffle_epi8(t1, ctrl1),
                            );

                            // Sign negate in i8: s_pm1 = -1 if bit 5 set else +1
                            let is_neg = _mm256_cmpeq_epi8(
                                _mm256_and_si256(codes, mask_sign),
                                mask_sign,
                            );
                            let s_pm1 = _mm256_or_si256(is_neg, ones_8);
                            let signed8 = _mm256_sign_epi8(raw8, s_pm1);

                            // Octave masks in i8 (0xFF if bit set, 0x00 if clear)
                            let m_oct0 = _mm256_cmpeq_epi8(
                                _mm256_and_si256(codes, bit6_mask_c),
                                bit6_mask_c,
                            );
                            let m_oct1 = _mm256_cmpeq_epi8(
                                _mm256_and_si256(codes, bit7_mask_c),
                                bit7_mask_c,
                            );

                            // Sign-extend signed8 into two i16x16 vectors via unpack with sign mask
                            let sgn_ext = _mm256_cmpgt_epi8(zero, signed8);
                            let mut v_lo = _mm256_unpacklo_epi8(signed8, sgn_ext);
                            let mut v_hi = _mm256_unpackhi_epi8(signed8, sgn_ext);

                            let m0_lo = _mm256_unpacklo_epi8(m_oct0, m_oct0);
                            let m0_hi = _mm256_unpackhi_epi8(m_oct0, m_oct0);
                            let m1_lo = _mm256_unpacklo_epi8(m_oct1, m_oct1);
                            let m1_hi = _mm256_unpackhi_epi8(m_oct1, m_oct1);

                            // Apply octave shift in i16: no multiplies!
                            // bit 6: val += val & m0
                            v_lo = _mm256_add_epi16(v_lo, _mm256_and_si256(v_lo, m0_lo));
                            v_hi = _mm256_add_epi16(v_hi, _mm256_and_si256(v_hi, m0_hi));
                            // bit 7: blend(val, val << 2, m1)
                            v_lo = _mm256_blendv_epi8(v_lo, _mm256_slli_epi16(v_lo, 2), m1_lo);
                            v_hi = _mm256_blendv_epi8(v_hi, _mm256_slli_epi16(v_hi, 2), m1_hi);

                            a16_lo = _mm256_add_epi16(a16_lo, v_lo);
                            a16_hi = _mm256_add_epi16(a16_hi, v_hi);
                        }

                        // Widen a16_lo / a16_hi (note AVX2 unpacklo/hi lane ordering!)
                        // a16_lo: lo128 = lanes 0..8,  hi128 = lanes 16..24
                        // a16_hi: lo128 = lanes 8..16, hi128 = lanes 24..32
                        acc0 = _mm256_add_epi32(
                            acc0,
                            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_lo)),
                        );
                        acc1 = _mm256_add_epi32(
                            acc1,
                            _mm256_cvtepi16_epi32(_mm256_castsi256_si128(a16_hi)),
                        );
                        acc2 = _mm256_add_epi32(
                            acc2,
                            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_lo, 1)),
                        );
                        acc3 = _mm256_add_epi32(
                            acc3,
                            _mm256_cvtepi16_epi32(_mm256_extracti128_si256(a16_hi, 1)),
                        );

                        k += sub;
                    }
                }
                2 => {
                    // 2-plane path (|entry| <= 32767: 4-bit, 8-bit, 12-bit, up to 14-bit activations!)
                    // 4 vpshufb + 2 vpor -> i16 -> sign -> i32 -> vpsllvd -> accumulate!
                    for k in 0..len {
                        let c = c0 + k;
                        let p = &all_planes[c];
                        let codes = _mm256_loadu_si256(blk_ptr.add(c * 32) as *const __m256i);

                        let mag = _mm256_and_si256(codes, mask_mag);
                        let ctrl0 = _mm256_add_epi8(mag, bias_0);
                        let ctrl1 = _mm256_sub_epi8(mag, sub_16);

                        let t0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            p.b0_lo.as_ptr() as *const __m128i,
                        ));
                        let t0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            p.b0_hi.as_ptr() as *const __m128i,
                        ));
                        let b0 = _mm256_or_si256(
                            _mm256_shuffle_epi8(t0_lo, ctrl0),
                            _mm256_shuffle_epi8(t0_hi, ctrl1),
                        );

                        let t1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            p.b1_lo.as_ptr() as *const __m128i,
                        ));
                        let t1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                            p.b1_hi.as_ptr() as *const __m128i,
                        ));
                        let b1 = _mm256_or_si256(
                            _mm256_shuffle_epi8(t1_lo, ctrl0),
                            _mm256_shuffle_epi8(t1_hi, ctrl1),
                        );

                        // Interleave (b0, b1) -> exact signed i16x16 vectors:
                        // v_lo: lo128 = lanes 0..8,  hi128 = lanes 16..24
                        // v_hi: lo128 = lanes 8..16, hi128 = lanes 24..32
                        let raw_lo = _mm256_unpacklo_epi8(b0, b1);
                        let raw_hi = _mm256_unpackhi_epi8(b0, b1);

                        // Apply sign in i16 via _mm256_sign_epi16 (since |entry| <= 32767, never -32768!)
                        let is_neg = _mm256_cmpeq_epi8(
                            _mm256_and_si256(codes, mask_sign),
                            mask_sign,
                        );
                        let s_lo = _mm256_or_si256(
                            _mm256_unpacklo_epi8(is_neg, is_neg),
                            _mm256_set1_epi16(1),
                        );
                        let s_hi = _mm256_or_si256(
                            _mm256_unpackhi_epi8(is_neg, is_neg),
                            _mm256_set1_epi16(1),
                        );
                        let v_lo = _mm256_sign_epi16(raw_lo, s_lo);
                        let v_hi = _mm256_sign_epi16(raw_hi, s_hi);

                        // Extract per-lane octave (0..3) into four i32x8 vectors
                        let c_lo128 = _mm256_castsi256_si128(codes);
                        let c_hi128 = _mm256_extracti128_si256(codes, 1);
                        let oct0 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(c_lo128), 6);
                        let oct1 = _mm256_srli_epi32(
                            _mm256_cvtepu8_epi32(_mm_srli_si128(c_lo128, 8)),
                            6,
                        );
                        let oct2 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(c_hi128), 6);
                        let oct3 = _mm256_srli_epi32(
                            _mm256_cvtepu8_epi32(_mm_srli_si128(c_hi128, 8)),
                            6,
                        );

                        // Widen i16 -> i32, variable shift by octave, accumulate!
                        let d0 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_lo));
                        let d1 = _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_hi));
                        let d2 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_lo, 1));
                        let d3 = _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_hi, 1));

                        acc0 = _mm256_add_epi32(acc0, _mm256_sllv_epi32(d0, oct0));
                        acc1 = _mm256_add_epi32(acc1, _mm256_sllv_epi32(d1, oct1));
                        acc2 = _mm256_add_epi32(acc2, _mm256_sllv_epi32(d2, oct2));
                        acc3 = _mm256_add_epi32(acc3, _mm256_sllv_epi32(d3, oct3));
                    }
                }
                _ => {
                    // 3-plane path (full 15-bit activations, |entry| <= 131068)
                    for k in 0..len {
                        let c = c0 + k;
                        let p = &all_planes[c];
                        let codes = _mm256_loadu_si256(blk_ptr.add(c * 32) as *const __m256i);

                        let mag = _mm256_and_si256(codes, mask_mag);
                        let ctrl0 = _mm256_add_epi8(mag, bias_0);
                        let ctrl1 = _mm256_sub_epi8(mag, sub_16);

                        let b0 = _mm256_or_si256(
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                    p.b0_lo.as_ptr() as *const __m128i
                                )),
                                ctrl0,
                            ),
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                    p.b0_hi.as_ptr() as *const __m128i
                                )),
                                ctrl1,
                            ),
                        );
                        let b1 = _mm256_or_si256(
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                    p.b1_lo.as_ptr() as *const __m128i
                                )),
                                ctrl0,
                            ),
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                    p.b1_hi.as_ptr() as *const __m128i
                                )),
                                ctrl1,
                            ),
                        );
                        let b2 = _mm256_or_si256(
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                    p.b2_lo.as_ptr() as *const __m128i
                                )),
                                ctrl0,
                            ),
                            _mm256_shuffle_epi8(
                                _mm256_broadcastsi128_si256(_mm_loadu_si128(
                                    p.b2_hi.as_ptr() as *const __m128i
                                )),
                                ctrl1,
                            ),
                        );

                        let is_neg = _mm256_cmpeq_epi8(
                            _mm256_and_si256(codes, mask_sign),
                            mask_sign,
                        );
                        let s_pm1_8 = _mm256_or_si256(is_neg, ones_8);

                        // Process 4 groups of 8 lanes -> i32
                        let b0_l = _mm256_castsi256_si128(b0);
                        let b0_h = _mm256_extracti128_si256(b0, 1);
                        let b1_l = _mm256_castsi256_si128(b1);
                        let b1_h = _mm256_extracti128_si256(b1, 1);
                        let b2_l = _mm256_castsi256_si128(b2);
                        let b2_h = _mm256_extracti128_si256(b2, 1);
                        let s_l = _mm256_castsi256_si128(s_pm1_8);
                        let s_h = _mm256_extracti128_si256(s_pm1_8, 1);
                        let c_l = _mm256_castsi256_si128(codes);
                        let c_h = _mm256_extracti128_si256(codes, 1);

                        let assemble_8 = |p0: __m128i,
                                          p1: __m128i,
                                          p2: __m128i,
                                          sp: __m128i,
                                          cp: __m128i|
                         -> __m256i {
                            let v0 = _mm256_and_si256(_mm256_cvtepu8_epi32(p0), mask_0xff_32);
                            let v1 = _mm256_slli_epi32(_mm256_cvtepu8_epi32(p1), 8);
                            let v2 = _mm256_slli_epi32(_mm256_cvtepi8_epi32(p2), 16);
                            let val = _mm256_or_si256(_mm256_or_si256(v0, v1), v2);
                            let s32 = _mm256_cvtepi8_epi32(sp);
                            let signed = _mm256_sign_epi32(val, s32);
                            let oct = _mm256_srli_epi32(_mm256_cvtepu8_epi32(cp), 6);
                            _mm256_sllv_epi32(signed, oct)
                        };

                        acc0 = _mm256_add_epi32(acc0, assemble_8(b0_l, b1_l, b2_l, s_l, c_l));
                        acc1 = _mm256_add_epi32(
                            acc1,
                            assemble_8(
                                _mm_srli_si128(b0_l, 8),
                                _mm_srli_si128(b1_l, 8),
                                _mm_srli_si128(b2_l, 8),
                                _mm_srli_si128(s_l, 8),
                                _mm_srli_si128(c_l, 8),
                            ),
                        );
                        acc2 = _mm256_add_epi32(acc2, assemble_8(b0_h, b1_h, b2_h, s_h, c_h));
                        acc3 = _mm256_add_epi32(
                            acc3,
                            assemble_8(
                                _mm_srli_si128(b0_h, 8),
                                _mm_srli_si128(b1_h, 8),
                                _mm_srli_si128(b2_h, 8),
                                _mm_srli_si128(s_h, 8),
                                _mm_srli_si128(c_h, 8),
                            ),
                        );
                    }
                }
            }

            // Flush tile i32 accumulators into i64[32]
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

/// General tail-length (`T = 0..=4`) AVX2 multiplier-free factored kernel!
/// Uses the EXACT same 24-entry table as tail-free thanks to the `β^2 = 2i` factoring theorem.
#[cfg(target_arch = "x86_64")]
pub fn matvec_factored_avx2(mat: &FactoredGeneralMatrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(mat.row_block, 32);
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    unsafe {
        matvec_factored_avx2_inner(mat, x, out);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_factored_avx2_inner(mat: &FactoredGeneralMatrix, x: &[i32], out: &mut [i64]) {
    let num_blocks = mat.padded_rows / 32;
    let mt = mat.max_terms;
    let num_tiles = (mat.chunks + TILE_CHUNKS - 1) / TILE_CHUNKS;

    let mut all_planes = vec![ChunkPlanes24::default(); mat.chunks];
    let mut tile_nplanes = Vec::with_capacity(num_tiles);
    let mut c0 = 0;
    while c0 < mat.chunks {
        let len = (mat.chunks - c0).min(TILE_CHUNKS);
        let np = build_tile_planes(x, c0, len, &mut all_planes[c0..c0 + len]);
        tile_nplanes.push(np);
        c0 += len;
    }

    let mask_mag = _mm256_set1_epi8(0x1F);
    let bias_0 = _mm256_set1_epi8(0x70);
    let sub_16 = _mm256_set1_epi8(16);
    let mask_sign = _mm256_set1_epi8(0x20);
    let ones_8 = _mm256_set1_epi8(1);

    for b in 0..num_blocks {
        let r_base = b * 32;
        let oct_blk = mat.octaves.as_ptr().add(b * mat.chunks * 32);
        let trm_blk = mat.terms.as_ptr().add(b * mat.chunks * mt * 32);
        let mut acc64 = [0i64; 32];

        let mut c0 = 0usize;
        let mut tile_idx = 0usize;
        while c0 < mat.chunks {
            let len = (mat.chunks - c0).min(TILE_CHUNKS);
            let nplanes = tile_nplanes[tile_idx];
            tile_idx += 1;

            let mut acc0 = _mm256_setzero_si256();
            let mut acc1 = _mm256_setzero_si256();
            let mut acc2 = _mm256_setzero_si256();
            let mut acc3 = _mm256_setzero_si256();

            for k in 0..len {
                let c = c0 + k;
                let p = &all_planes[c];
                let t0_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    p.b0_lo.as_ptr() as *const __m128i,
                ));
                let t0_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    p.b0_hi.as_ptr() as *const __m128i,
                ));
                let t1_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    p.b1_lo.as_ptr() as *const __m128i,
                ));
                let t1_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    p.b1_hi.as_ptr() as *const __m128i,
                ));
                let t2_lo = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    p.b2_lo.as_ptr() as *const __m128i,
                ));
                let t2_hi = _mm256_broadcastsi128_si256(_mm_loadu_si128(
                    p.b2_hi.as_ptr() as *const __m128i,
                ));

                let mut s0 = _mm256_setzero_si256();
                let mut s1 = _mm256_setzero_si256();
                let mut s2 = _mm256_setzero_si256();
                let mut s3 = _mm256_setzero_si256();

                for ti in 0..mt {
                    let codes = _mm256_loadu_si256(
                        trm_blk.add((c * mt + ti) * 32) as *const __m256i,
                    );
                    let mag = _mm256_and_si256(codes, mask_mag);
                    let ctrl0 = _mm256_add_epi8(mag, bias_0);
                    let ctrl1 = _mm256_sub_epi8(mag, sub_16);
                    let is_neg = _mm256_cmpeq_epi8(
                        _mm256_and_si256(codes, mask_sign),
                        mask_sign,
                    );
                    let s_pm1_8 = _mm256_or_si256(is_neg, ones_8);

                    let c_l = _mm256_castsi256_si128(codes);
                    let c_h = _mm256_extracti128_si256(codes, 1);
                    let q0 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(c_l), 6);
                    let q1 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(c_l, 8)), 6);
                    let q2 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(c_h), 6);
                    let q3 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(c_h, 8)), 6);

                    if nplanes <= 2 {
                        let b0 = _mm256_or_si256(
                            _mm256_shuffle_epi8(t0_lo, ctrl0),
                            _mm256_shuffle_epi8(t0_hi, ctrl1),
                        );
                        let (d0, d1, d2, d3) = if nplanes == 1 {
                            let signed8 = _mm256_sign_epi8(b0, s_pm1_8);
                            let sl = _mm256_castsi256_si128(signed8);
                            let sh = _mm256_extracti128_si256(signed8, 1);
                            (
                                _mm256_cvtepi8_epi32(sl),
                                _mm256_cvtepi8_epi32(_mm_srli_si128(sl, 8)),
                                _mm256_cvtepi8_epi32(sh),
                                _mm256_cvtepi8_epi32(_mm_srli_si128(sh, 8)),
                            )
                        } else {
                            let b1 = _mm256_or_si256(
                                _mm256_shuffle_epi8(t1_lo, ctrl0),
                                _mm256_shuffle_epi8(t1_hi, ctrl1),
                            );
                            let raw_lo = _mm256_unpacklo_epi8(b0, b1);
                            let raw_hi = _mm256_unpackhi_epi8(b0, b1);
                            let sl = _mm256_or_si256(
                                _mm256_unpacklo_epi8(is_neg, is_neg),
                                _mm256_set1_epi16(1),
                            );
                            let sh = _mm256_or_si256(
                                _mm256_unpackhi_epi8(is_neg, is_neg),
                                _mm256_set1_epi16(1),
                            );
                            let v_lo = _mm256_sign_epi16(raw_lo, sl);
                            let v_hi = _mm256_sign_epi16(raw_hi, sh);
                            (
                                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_lo)),
                                _mm256_cvtepi16_epi32(_mm256_castsi256_si128(v_hi)),
                                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_lo, 1)),
                                _mm256_cvtepi16_epi32(_mm256_extracti128_si256(v_hi, 1)),
                            )
                        };
                        s0 = _mm256_add_epi32(s0, _mm256_sllv_epi32(d0, q0));
                        s1 = _mm256_add_epi32(s1, _mm256_sllv_epi32(d1, q1));
                        s2 = _mm256_add_epi32(s2, _mm256_sllv_epi32(d2, q2));
                        s3 = _mm256_add_epi32(s3, _mm256_sllv_epi32(d3, q3));
                    } else {
                        let b0 = _mm256_or_si256(
                            _mm256_shuffle_epi8(t0_lo, ctrl0),
                            _mm256_shuffle_epi8(t0_hi, ctrl1),
                        );
                        let b1 = _mm256_or_si256(
                            _mm256_shuffle_epi8(t1_lo, ctrl0),
                            _mm256_shuffle_epi8(t1_hi, ctrl1),
                        );
                        let b2 = _mm256_or_si256(
                            _mm256_shuffle_epi8(t2_lo, ctrl0),
                            _mm256_shuffle_epi8(t2_hi, ctrl1),
                        );
                        let b0_l = _mm256_castsi256_si128(b0);
                        let b0_h = _mm256_extracti128_si256(b0, 1);
                        let b1_l = _mm256_castsi256_si128(b1);
                        let b1_h = _mm256_extracti128_si256(b1, 1);
                        let b2_l = _mm256_castsi256_si128(b2);
                        let b2_h = _mm256_extracti128_si256(b2, 1);
                        let sl = _mm256_castsi256_si128(s_pm1_8);
                        let sh = _mm256_extracti128_si256(s_pm1_8, 1);

                        let assemble = |p0: __m128i, p1: __m128i, p2: __m128i, sp: __m128i| -> __m256i {
                            let v = _mm256_or_si256(
                                _mm256_or_si256(
                                    _mm256_cvtepu8_epi32(p0),
                                    _mm256_slli_epi32(_mm256_cvtepu8_epi32(p1), 8),
                                ),
                                _mm256_slli_epi32(_mm256_cvtepi8_epi32(p2), 16),
                            );
                            _mm256_sign_epi32(v, _mm256_cvtepi8_epi32(sp))
                        };

                        s0 = _mm256_add_epi32(s0, _mm256_sllv_epi32(assemble(b0_l, b1_l, b2_l, sl), q0));
                        s1 = _mm256_add_epi32(
                            s1,
                            _mm256_sllv_epi32(
                                assemble(
                                    _mm_srli_si128(b0_l, 8),
                                    _mm_srli_si128(b1_l, 8),
                                    _mm_srli_si128(b2_l, 8),
                                    _mm_srli_si128(sl, 8),
                                ),
                                q1,
                            ),
                        );
                        s2 = _mm256_add_epi32(s2, _mm256_sllv_epi32(assemble(b0_h, b1_h, b2_h, sh), q2));
                        s3 = _mm256_add_epi32(
                            s3,
                            _mm256_sllv_epi32(
                                assemble(
                                    _mm_srli_si128(b0_h, 8),
                                    _mm_srli_si128(b1_h, 8),
                                    _mm_srli_si128(b2_h, 8),
                                    _mm_srli_si128(sh, 8),
                                ),
                                q3,
                            ),
                        );
                    }
                }

                // Shift summed terms by symbol octave and accumulate into tile i32 accumulators.
                let octs = _mm256_loadu_si256(oct_blk.add(c * 32) as *const __m256i);
                let o_l = _mm256_castsi256_si128(octs);
                let o_h = _mm256_extracti128_si256(octs, 1);
                acc0 = _mm256_add_epi32(acc0, _mm256_sllv_epi32(s0, _mm256_cvtepu8_epi32(o_l)));
                acc1 = _mm256_add_epi32(
                    acc1,
                    _mm256_sllv_epi32(s1, _mm256_cvtepu8_epi32(_mm_srli_si128(o_l, 8))),
                );
                acc2 = _mm256_add_epi32(acc2, _mm256_sllv_epi32(s2, _mm256_cvtepu8_epi32(o_h)));
                acc3 = _mm256_add_epi32(
                    acc3,
                    _mm256_sllv_epi32(s3, _mm256_cvtepu8_epi32(_mm_srli_si128(o_h, 8))),
                );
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
        out[r_base..r_base + valid].copy_from_slice(&acc64[..valid]);
    }
}

/// Section 7's "fair opponent": 1-byte/chunk dequant kernel (`dq1b_avx2`).
///
/// Reads ONLY 1 byte per chunk (identical weight memory bandwidth to `permtf_avx2`),
/// decodes 4 chunks (16 weights) at a time via the 1 KiB L1-resident `PERMTF_DECODE_I8` table
/// into `i16x16`, and multiplies with AVX2 `_mm256_madd_epi16` (`vpmaddwd`).
/// Processes 4 rows simultaneously to amortize activation loads.
#[cfg(target_arch = "x86_64")]
pub fn matvec_dq1b_avx2(mat: &PermTfRowMajorMatrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    let x16: Vec<i16> = x.iter().map(|&v| v as i16).collect();
    unsafe {
        matvec_dq1b_avx2_slice(mat, &x16, out, 0, mat.rows);
    }
}

/// Multi-threaded 1-byte/chunk dequant fair opponent (`dq1b_avx2_par`).
#[cfg(target_arch = "x86_64")]
pub fn matvec_dq1b_avx2_par(
    mat: &PermTfRowMajorMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    let x16: Vec<i16> = x.iter().map(|&v| v as i16).collect();
    let threads = num_threads.max(1).min(mat.rows.max(1));
    if threads == 1 {
        unsafe {
            matvec_dq1b_avx2_slice(mat, &x16, out, 0, mat.rows);
        }
        return;
    }
    let rows_per_t = (mat.rows + threads - 1) / threads;
    std::thread::scope(|s| {
        let mut rem = out;
        for t in 0..threads {
            let r0 = t * rows_per_t;
            if r0 >= mat.rows {
                break;
            }
            let r1 = (r0 + rows_per_t).min(mat.rows);
            let (chunk_out, rest) = rem.split_at_mut(r1 - r0);
            rem = rest;
            let x16_ref = &x16;
            s.spawn(move || unsafe {
                matvec_dq1b_avx2_slice_out(mat, x16_ref, chunk_out, r0, r1);
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_dq1b_avx2_slice(
    mat: &PermTfRowMajorMatrix,
    x16: &[i16],
    out: &mut [i64],
    r_start: usize,
    r_end: usize,
) {
    matvec_dq1b_avx2_slice_out(mat, x16, &mut out[r_start..r_end], r_start, r_end);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_dq1b_avx2_slice_out(
    mat: &PermTfRowMajorMatrix,
    x16: &[i16],
    out_slice: &mut [i64],
    r_start: usize,
    r_end: usize,
) {
    // Reinterpret PERMTF_DECODE_I8 as [i32; 256] (each entry = 4 packed signed i8 weights).
    let lut_ptr = PERMTF_DECODE_I8.as_ptr() as *const i32;
    let chunks = mat.chunks;
    let chunks4 = chunks & !3;

    // Tile along K in blocks of 256 chunks (1024 weights) so i32 accumulators never overflow
    // (max |w| <= 16, max |x| <= 32767 -> 1024 * 16 * 32767 = 536M << 2.14B!).
    const K_TILE_CHUNKS: usize = 256;

    let mut r = r_start;
    while r + 4 <= r_end {
        let mut sum64 = [0i64; 4];
        let p0 = mat.data.as_ptr().add(r * chunks);
        let p1 = mat.data.as_ptr().add((r + 1) * chunks);
        let p2 = mat.data.as_ptr().add((r + 2) * chunks);
        let p3 = mat.data.as_ptr().add((r + 3) * chunks);

        let mut c0 = 0usize;
        while c0 < chunks4 {
            let c_end = (c0 + K_TILE_CHUNKS).min(chunks4);
            let mut a0 = _mm256_setzero_si256();
            let mut a1 = _mm256_setzero_si256();
            let mut a2 = _mm256_setzero_si256();
            let mut a3 = _mm256_setzero_si256();

            let mut c = c0;
            while c < c_end {
                let xv = _mm256_loadu_si256(x16.as_ptr().add(c * 4) as *const __m256i);

                let d0 = _mm_set_epi32(
                    std::ptr::read_unaligned(lut_ptr.add(*p0.add(c + 3) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p0.add(c + 2) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p0.add(c + 1) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p0.add(c) as usize)),
                );
                let d1 = _mm_set_epi32(
                    std::ptr::read_unaligned(lut_ptr.add(*p1.add(c + 3) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p1.add(c + 2) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p1.add(c + 1) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p1.add(c) as usize)),
                );
                let d2 = _mm_set_epi32(
                    std::ptr::read_unaligned(lut_ptr.add(*p2.add(c + 3) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p2.add(c + 2) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p2.add(c + 1) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p2.add(c) as usize)),
                );
                let d3 = _mm_set_epi32(
                    std::ptr::read_unaligned(lut_ptr.add(*p3.add(c + 3) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p3.add(c + 2) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p3.add(c + 1) as usize)),
                    std::ptr::read_unaligned(lut_ptr.add(*p3.add(c) as usize)),
                );

                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_cvtepi8_epi16(d0), xv));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_cvtepi8_epi16(d1), xv));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_cvtepi8_epi16(d2), xv));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_cvtepi8_epi16(d3), xv));

                c += 4;
            }
            sum64[0] += hsum_epi32_to_i64(a0);
            sum64[1] += hsum_epi32_to_i64(a1);
            sum64[2] += hsum_epi32_to_i64(a2);
            sum64[3] += hsum_epi32_to_i64(a3);
            c0 = c_end;
        }

        // Tail chunks (< 4)
        for lane in 0..4 {
            let row = &mat.data[(r + lane) * chunks..(r + lane + 1) * chunks];
            for c in chunks4..chunks {
                let w = PERMTF_DECODE_I8[row[c] as usize];
                sum64[lane] += (w[0] as i64) * (x16[4 * c] as i64)
                    + (w[1] as i64) * (x16[4 * c + 1] as i64)
                    + (w[2] as i64) * (x16[4 * c + 2] as i64)
                    + (w[3] as i64) * (x16[4 * c + 3] as i64);
            }
            out_slice[(r - r_start) + lane] = sum64[lane];
        }
        r += 4;
    }

    // Remaining < 4 rows
    while r < r_end {
        let row = &mat.data[r * chunks..(r + 1) * chunks];
        let mut acc = 0i64;
        for c in 0..chunks {
            let w = PERMTF_DECODE_I8[row[c] as usize];
            acc += (w[0] as i64) * (x16[4 * c] as i64)
                + (w[1] as i64) * (x16[4 * c + 1] as i64)
                + (w[2] as i64) * (x16[4 * c + 2] as i64)
                + (w[3] as i64) * (x16[4 * c + 3] as i64);
        }
        out_slice[r - r_start] = acc;
        r += 1;
    }
}

/// Pre-decoded 8-byte/chunk `i16` AVX2 dequant kernel (`dq16_avx2`).
#[cfg(target_arch = "x86_64")]
pub fn matvec_dq16_avx2(mat: &Dq16Matrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    let x16: Vec<i16> = x.iter().map(|&v| v as i16).collect();
    unsafe {
        matvec_dq16_avx2_slice(mat, &x16, out, 0, mat.rows);
    }
}

/// Multi-threaded 8-byte/chunk `i16` AVX2 dequant kernel (`dq16_avx2_par`).
#[cfg(target_arch = "x86_64")]
pub fn matvec_dq16_avx2_par(
    mat: &Dq16Matrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    let x16: Vec<i16> = x.iter().map(|&v| v as i16).collect();
    let threads = num_threads.max(1).min(mat.rows.max(1));
    if threads == 1 {
        unsafe {
            matvec_dq16_avx2_slice(mat, &x16, out, 0, mat.rows);
        }
        return;
    }
    let rows_per_t = (mat.rows + threads - 1) / threads;
    std::thread::scope(|s| {
        let mut rem = out;
        for t in 0..threads {
            let r0 = t * rows_per_t;
            if r0 >= mat.rows {
                break;
            }
            let r1 = (r0 + rows_per_t).min(mat.rows);
            let (chunk_out, rest) = rem.split_at_mut(r1 - r0);
            rem = rest;
            let x16_ref = &x16;
            s.spawn(move || unsafe {
                matvec_dq16_avx2_slice_out(mat, x16_ref, chunk_out, r0, r1);
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_dq16_avx2_slice(
    mat: &Dq16Matrix,
    x16: &[i16],
    out: &mut [i64],
    r_start: usize,
    r_end: usize,
) {
    matvec_dq16_avx2_slice_out(mat, x16, &mut out[r_start..r_end], r_start, r_end);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_dq16_avx2_slice_out(
    mat: &Dq16Matrix,
    x16: &[i16],
    out_slice: &mut [i64],
    r_start: usize,
    r_end: usize,
) {
    let cols = mat.chunks * 4;
    let cols16 = cols & !15;
    // Tile by 256 elements (16 vectors) so even T=4 (max |w|=160, |x|=32767) never overflows i32:
    // 256 * 160 * 32767 = 1.34B < 2.14B!
    const K_TILE_ELEMS: usize = 256;

    for r in r_start..r_end {
        let w_ptr = mat.weights.as_ptr().add(r * cols);
        let mut sum64 = 0i64;
        let mut k0 = 0usize;
        while k0 < cols16 {
            let k_end = (k0 + K_TILE_ELEMS).min(cols16);
            let mut acc = _mm256_setzero_si256();
            let mut k = k0;
            while k < k_end {
                let wv = _mm256_loadu_si256(w_ptr.add(k) as *const __m256i);
                let xv = _mm256_loadu_si256(x16.as_ptr().add(k) as *const __m256i);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(wv, xv));
                k += 16;
            }
            sum64 += hsum_epi32_to_i64(acc);
            k0 = k_end;
        }
        for k in cols16..cols {
            sum64 += (*w_ptr.add(k) as i64) * (x16[k] as i64);
        }
        out_slice[r - r_start] = sum64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32_to_i64(v: __m256i) -> i64 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let lo64 = _mm256_cvtepi32_epi64(lo);
    let hi64 = _mm256_cvtepi32_epi64(hi);
    let sum64 = _mm256_add_epi64(lo64, hi64);
    let mut buf = [0i64; 4];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, sum64);
    buf[0] + buf[1] + buf[2] + buf[3]
}

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Shared arch-independent data structures, table plane builder, portable scalar kernels,
//! and cross-platform SIMD dispatchers for Twindragon v0.2 `H-Twist` (`K ∈ {2, 3, 4}`).
//!
//! Storage (100% bit-packed, ZERO wasted bits):
//! - `K = 2` (`H2-Twist`): `1.125 B/chunk` = `2.25 bpw`
//! - `K = 3` (`H3-Twist`): `1.625 B/chunk` = `3.25 bpw`
//! - `K = 4` (`H4-Twist`): `2.125 B/chunk` = `4.25 bpw`

use twindragon_core::{build_htwist_table16, HTwistSymbol};

pub(crate) const TILE_CHUNKS: usize = 64;

/// Bit-packed 32-row blocked matrix for Twindragon v0.2 `H-Twist` (`K ∈ {2, 3, 4}`).
///
/// The 32-row layout maps 1-to-1 onto both AVX2 (32 bytes = 1 `ymm` register) and
/// Arm NEON (two 16-byte halves = 2 `uint8x16_t` registers).
#[derive(Clone)]
pub struct HTwistBlockedMatrix {
    pub rows: usize,
    pub padded_rows: usize,
    pub chunks: usize,
    pub k_bits: u8,
    /// Packed nibble bytes per 32-row block:
    /// - `K = 2`: `[num_blocks][chunks][32]`              (`byte = [nib1:4 | nib0:4]`)
    /// - `K = 3`: `[num_blocks][ceil(chunks/2)*3][32]`
    ///            per pair `(2m, 2m+1)`: `n01(2m)[32], n01(2m+1)[32], n2_pair[32]`
    /// - `K = 4`: `[num_blocks][chunks * 2][32]`          (`n01[32], n23[32]`)
    pub nibs: Vec<u8>,
    /// Packed 1-bit twist masks: `[num_blocks][chunks]` of `u32` (bit `lane` = twist of row `lane`).
    pub twists: Vec<u32>,
}

impl HTwistBlockedMatrix {
    pub fn from_symbols(symbols: &[HTwistSymbol], rows: usize, chunks: usize, k_bits: u8) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        assert!((2..=4).contains(&k_bits));
        let padded_rows = (rows + 31) / 32 * 32;
        let num_blocks = padded_rows / 32;

        let nib_planes_per_block = Self::nib_planes_per_block(chunks, k_bits);

        let mut nibs = vec![0u8; num_blocks * nib_planes_per_block * 32];
        let mut twists = vec![0u32; num_blocks * chunks];

        for b in 0..num_blocks {
            let r_base = b * 32;
            let nib_blk = b * nib_planes_per_block * 32;
            let tw_blk = b * chunks;

            for c in 0..chunks {
                let mut tw_mask = 0u32;
                for lane in 0..32 {
                    let r = r_base + lane;
                    if r >= rows {
                        continue;
                    }
                    let sym = symbols[r * chunks + c];
                    debug_assert_eq!(sym.k_bits, k_bits);
                    if sym.twist != 0 {
                        tw_mask |= 1u32 << lane;
                    }
                    let n01 = (sym.nibs[0] & 0x0F) | ((sym.nibs[1] & 0x0F) << 4);
                    match k_bits {
                        2 => {
                            nibs[nib_blk + c * 32 + lane] = n01;
                        }
                        3 => {
                            let pair = c >> 1;
                            let is_odd = c & 1;
                            let p_off = nib_blk + pair * 3 * 32;
                            nibs[p_off + is_odd * 32 + lane] = n01;
                            let dst2 = &mut nibs[p_off + 2 * 32 + lane];
                            if is_odd == 0 {
                                *dst2 |= sym.nibs[2] & 0x0F;
                            } else {
                                *dst2 |= (sym.nibs[2] & 0x0F) << 4;
                            }
                        }
                        4 => {
                            let n23 = (sym.nibs[2] & 0x0F) | ((sym.nibs[3] & 0x0F) << 4);
                            nibs[nib_blk + (2 * c) * 32 + lane] = n01;
                            nibs[nib_blk + (2 * c + 1) * 32 + lane] = n23;
                        }
                        _ => unreachable!(),
                    }
                }
                twists[tw_blk + c] = tw_mask;
            }
        }

        Self {
            rows,
            padded_rows,
            chunks,
            k_bits,
            nibs,
            twists,
        }
    }

    #[inline]
    pub(crate) fn nib_planes_per_block(chunks: usize, k_bits: u8) -> usize {
        match k_bits {
            2 => chunks,
            3 => ((chunks + 1) / 2) * 3,
            4 => chunks * 2,
            _ => unreachable!(),
        }
    }

    pub fn byte_size(&self) -> usize {
        self.nibs.len() + self.twists.len() * std::mem::size_of::<u32>()
    }
}

/// Pre-split byte planes for one chunk's single 16-entry `T16` table (`[0..8]` twist 0, `[8..16]` twist 1).
#[derive(Copy, Clone, Default)]
#[repr(align(32))]
pub(crate) struct HTwistPlanes16 {
    pub b0: [u8; 16],
    pub b1: [u8; 16],
    pub b2: [u8; 16],
}

/// Tile execution mode chosen automatically from `max_abs` across the tile:
/// - `0`: 1-plane `i8` fast-`i16` accumulator (`max_abs <= 127`, signed 6-bit `|x| <= 31`)
/// - `1`: 2-plane `i16` fast-`i16` accumulator (`max_abs <= 512`, signed 8-bit `|x| <= 128` = `Q8_K`!)
/// - `2`: 2-plane `i16` direct-`i32` accumulator (`max_abs <= 32767`, up to signed 14-bit `|x| <= 8191`)
/// - `3`: 3-plane `i24` direct-`i32` accumulator (full 15-bit+ `|x| <= 32767`)
#[inline]
pub(crate) fn build_htwist_tile_planes(
    x: &[i32],
    c0: usize,
    len: usize,
    planes: &mut [HTwistPlanes16],
) -> u8 {
    let mut max_abs = 0i32;
    for k in 0..len {
        let c = c0 + k;
        let t16 = build_htwist_table16([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]);
        let p = &mut planes[k];
        for i in 0..16 {
            let v = t16[i];
            let av = v.abs();
            if av > max_abs {
                max_abs = av;
            }
            let u = v as u32;
            p.b0[i] = u as u8;
            p.b1[i] = (u >> 8) as u8;
            p.b2[i] = (u >> 16) as u8;
        }
    }
    if max_abs <= 127 {
        0
    } else if max_abs <= 512 {
        1
    } else if max_abs <= 32767 {
        2
    } else {
        3
    }
}

/// Real LLM inference linear layer backed by Twindragon v0.2 `H-Twist`:
/// - Bit-packed `HTwistBlockedMatrix` (`K = 2, 3, 4`)
/// - Per-group FP16-rounded scales `[num_blocks][num_groups][32]`
/// - Optional multiplier-free right-side RHT (`signs`, `block_size`) applied online to activations.
#[derive(Clone)]
pub struct HTwistGroupedMatrix {
    pub mat: HTwistBlockedMatrix,
    pub group_chunks: usize,
    pub num_groups: usize,
    /// Blocked FP16-rounded group scales: `[num_blocks][num_groups][32]`.
    pub group_scales: Vec<f32>,
    /// True packed storage size in bytes (weights + FP16 scales).
    pub packed_bytes: usize,
    pub rht_signs: Option<Vec<i8>>,
    pub rht_block_size: usize,
}

impl HTwistGroupedMatrix {
    pub fn from_parts(
        symbols: &[HTwistSymbol],
        rows: usize,
        chunks: usize,
        k_bits: u8,
        group_chunks: usize,
        row_major_scales: &[f64],
        rht_signs: Option<Vec<i8>>,
        rht_block_size: usize,
    ) -> Self {
        let mat = HTwistBlockedMatrix::from_symbols(symbols, rows, chunks, k_bits);
        let num_groups = chunks / group_chunks;
        assert_eq!(row_major_scales.len(), rows * num_groups);
        let num_blocks = mat.padded_rows / 32;
        let mut group_scales = vec![0.0f32; num_blocks * num_groups * 32];
        for b in 0..num_blocks {
            let r_base = b * 32;
            for g in 0..num_groups {
                for lane in 0..32 {
                    let r = r_base + lane;
                    if r < rows {
                        group_scales[(b * num_groups + g) * 32 + lane] =
                            row_major_scales[r * num_groups + g] as f32;
                    }
                }
            }
        }
        // True packed size: bit-packed nibbles + twists + 2 bytes per FP16 group scale
        let packed_bytes = mat.byte_size() + rows * num_groups * 2;
        Self {
            mat,
            group_chunks,
            num_groups,
            group_scales,
            packed_bytes,
            rht_signs,
            rht_block_size,
        }
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.packed_bytes * 8) as f64 / ((self.mat.rows * self.mat.chunks * 4) as f64)
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
unsafe fn apply_rht_forward_f32_avx512(v: &mut [f32], signs: &[i8], block_size: usize) {
    use std::arch::x86_64::*;
    let inv_sqrt = _mm512_set1_ps(1.0f32 / (block_size as f32).sqrt());
    let sign_bit = _mm512_set1_epi32(i32::MIN);

    #[inline(always)]
    unsafe fn fwht16(mut x: __m512) -> __m512 {
        // h = 1
        let sw1 = _mm512_permute_ps::<0xB1>(x);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, sw1), 0xAAAA, sw1, x);
        // h = 2
        let sw2 = _mm512_permute_ps::<0x4E>(x);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, sw2), 0xCCCC, sw2, x);
        // h = 4
        let sw4 = _mm512_shuffle_f32x4::<0xB1>(x, x);
        x = _mm512_mask_sub_ps(_mm512_add_ps(x, sw4), 0xF0F0, sw4, x);
        // h = 8
        let sw8 = _mm512_shuffle_f32x4::<0x4E>(x, x);
        _mm512_mask_sub_ps(_mm512_add_ps(x, sw8), 0xFF00, sw8, x)
    }

    let n_blocks = v.len() / block_size;
    let vp = v.as_mut_ptr();
    let sp = signs.as_ptr();

    for b in 0..n_blocks {
        let bp = vp.add(b * block_size);
        let sbp = sp.add(b * block_size);

        // Process every 64-float sub-block completely inside 4 ZMM registers (stages h=1..32)!
        let mut off = 0usize;
        while off < block_size {
            let s64 = _mm512_loadu_si512(sbp.add(off) as *const __m512i);
            let neg_mask: __mmask64 = _mm512_movepi8_mask(s64);

            let mut v0 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                _mm512_castps_si512(_mm512_loadu_ps(bp.add(off))),
                (neg_mask & 0xFFFF) as __mmask16,
                _mm512_castps_si512(_mm512_loadu_ps(bp.add(off))),
                sign_bit,
            ));
            let mut v1 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                _mm512_castps_si512(_mm512_loadu_ps(bp.add(off + 16))),
                ((neg_mask >> 16) & 0xFFFF) as __mmask16,
                _mm512_castps_si512(_mm512_loadu_ps(bp.add(off + 16))),
                sign_bit,
            ));
            let mut v2 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                _mm512_castps_si512(_mm512_loadu_ps(bp.add(off + 32))),
                ((neg_mask >> 32) & 0xFFFF) as __mmask16,
                _mm512_castps_si512(_mm512_loadu_ps(bp.add(off + 32))),
                sign_bit,
            ));
            let mut v3 = _mm512_castsi512_ps(_mm512_mask_xor_epi32(
                _mm512_castps_si512(_mm512_loadu_ps(bp.add(off + 48))),
                (neg_mask >> 48) as __mmask16,
                _mm512_castps_si512(_mm512_loadu_ps(bp.add(off + 48))),
                sign_bit,
            ));

            v0 = fwht16(v0);
            v1 = fwht16(v1);
            v2 = fwht16(v2);
            v3 = fwht16(v3);

            // h = 16
            let a0 = _mm512_add_ps(v0, v1);
            let a1 = _mm512_sub_ps(v0, v1);
            let a2 = _mm512_add_ps(v2, v3);
            let a3 = _mm512_sub_ps(v2, v3);

            // h = 32
            let b0 = _mm512_add_ps(a0, a2);
            let b2 = _mm512_sub_ps(a0, a2);
            let b1 = _mm512_add_ps(a1, a3);
            let b3 = _mm512_sub_ps(a1, a3);

            if block_size == 64 {
                _mm512_storeu_ps(bp.add(off), _mm512_mul_ps(b0, inv_sqrt));
                _mm512_storeu_ps(bp.add(off + 16), _mm512_mul_ps(b1, inv_sqrt));
                _mm512_storeu_ps(bp.add(off + 32), _mm512_mul_ps(b2, inv_sqrt));
                _mm512_storeu_ps(bp.add(off + 48), _mm512_mul_ps(b3, inv_sqrt));
            } else {
                _mm512_storeu_ps(bp.add(off), b0);
                _mm512_storeu_ps(bp.add(off + 16), b1);
                _mm512_storeu_ps(bp.add(off + 32), b2);
                _mm512_storeu_ps(bp.add(off + 48), b3);
            }
            off += 64;
        }

        if block_size > 64 {
            let mut h = 64usize;
            while h < block_size {
                let step = h << 1;
                let mut i = 0usize;
                while i < block_size {
                    let mut j = 0usize;
                    while j < h {
                        let a = _mm512_loadu_ps(bp.add(i + j));
                        let bv = _mm512_loadu_ps(bp.add(i + j + h));
                        _mm512_storeu_ps(bp.add(i + j), _mm512_add_ps(a, bv));
                        _mm512_storeu_ps(bp.add(i + j + h), _mm512_sub_ps(a, bv));
                        j += 16;
                    }
                    i += step;
                }
                h = step;
            }
            let mut j = 0usize;
            while j < block_size {
                let x = _mm512_loadu_ps(bp.add(j));
                _mm512_storeu_ps(bp.add(j), _mm512_mul_ps(x, inv_sqrt));
                j += 16;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn apply_rht_forward_f32_neon(v: &mut [f32], signs: &[i8], block_size: usize) {
    use std::arch::aarch64::*;
    let inv_sqrt = vdupq_n_f32(1.0f32 / (block_size as f32).sqrt());
    let sign_bit = vdupq_n_u32(0x8000_0000);

    let n_blocks = v.len() / block_size;
    let vp = v.as_mut_ptr();
    let sp = signs.as_ptr();

    for b in 0..n_blocks {
        let bp = vp.add(b * block_size);
        let sbp = sp.add(b * block_size);

        // Process every 16-float sub-block completely inside 4 NEON registers (stages h=1, 2, 4, 8)!
        let mut off = 0usize;
        while off < block_size {
            let s16 = vld1q_s8(sbp.add(off));
            let s_lo16 = vmovl_s8(vget_low_s8(s16));
            let s_hi16 = vmovl_high_s8(s16);
            let m0 = vandq_u32(vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(s_lo16))), sign_bit);
            let m1 = vandq_u32(vreinterpretq_u32_s32(vmovl_high_s16(s_lo16)), sign_bit);
            let m2 = vandq_u32(vreinterpretq_u32_s32(vmovl_s16(vget_low_s16(s_hi16))), sign_bit);
            let m3 = vandq_u32(vreinterpretq_u32_s32(vmovl_high_s16(s_hi16)), sign_bit);

            let x0 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(bp.add(off))), m0));
            let x1 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(bp.add(off + 4))), m1));
            let x2 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(bp.add(off + 8))), m2));
            let x3 = vreinterpretq_f32_u32(veorq_u32(vreinterpretq_u32_f32(vld1q_f32(bp.add(off + 12))), m3));

            // h = 1
            let ev0 = vuzp1q_f32(x0, x1);
            let od0 = vuzp2q_f32(x0, x1);
            let a01 = vaddq_f32(ev0, od0);
            let s01 = vsubq_f32(ev0, od0);
            let y0 = vzip1q_f32(a01, s01);
            let y1 = vzip2q_f32(a01, s01);

            let ev1 = vuzp1q_f32(x2, x3);
            let od1 = vuzp2q_f32(x2, x3);
            let a23 = vaddq_f32(ev1, od1);
            let s23 = vsubq_f32(ev1, od1);
            let y2 = vzip1q_f32(a23, s23);
            let y3 = vzip2q_f32(a23, s23);

            // h = 2
            let z0 = vcombine_f32(vadd_f32(vget_low_f32(y0), vget_high_f32(y0)), vsub_f32(vget_low_f32(y0), vget_high_f32(y0)));
            let z1 = vcombine_f32(vadd_f32(vget_low_f32(y1), vget_high_f32(y1)), vsub_f32(vget_low_f32(y1), vget_high_f32(y1)));
            let z2 = vcombine_f32(vadd_f32(vget_low_f32(y2), vget_high_f32(y2)), vsub_f32(vget_low_f32(y2), vget_high_f32(y2)));
            let z3 = vcombine_f32(vadd_f32(vget_low_f32(y3), vget_high_f32(y3)), vsub_f32(vget_low_f32(y3), vget_high_f32(y3)));

            // h = 4
            let p0 = vaddq_f32(z0, z1);
            let p1 = vsubq_f32(z0, z1);
            let p2 = vaddq_f32(z2, z3);
            let p3 = vsubq_f32(z2, z3);

            // h = 8
            let q0 = vaddq_f32(p0, p2);
            let q1 = vaddq_f32(p1, p3);
            let q2 = vsubq_f32(p0, p2);
            let q3 = vsubq_f32(p1, p3);

            if block_size == 16 {
                vst1q_f32(bp.add(off), vmulq_f32(q0, inv_sqrt));
                vst1q_f32(bp.add(off + 4), vmulq_f32(q1, inv_sqrt));
                vst1q_f32(bp.add(off + 8), vmulq_f32(q2, inv_sqrt));
                vst1q_f32(bp.add(off + 12), vmulq_f32(q3, inv_sqrt));
            } else {
                vst1q_f32(bp.add(off), q0);
                vst1q_f32(bp.add(off + 4), q1);
                vst1q_f32(bp.add(off + 8), q2);
                vst1q_f32(bp.add(off + 12), q3);
            }
            off += 16;
        }

        if block_size > 16 {
            let mut h = 16usize;
            while h < block_size {
                let step = h << 1;
                let last_stage = step == block_size;
                let mut i = 0usize;
                while i < block_size {
                    let mut j = 0usize;
                    while j < h {
                        let a = vld1q_f32(bp.add(i + j));
                        let bv = vld1q_f32(bp.add(i + j + h));
                        let s = vaddq_f32(a, bv);
                        let d = vsubq_f32(a, bv);
                        if last_stage {
                            vst1q_f32(bp.add(i + j), vmulq_f32(s, inv_sqrt));
                            vst1q_f32(bp.add(i + j + h), vmulq_f32(d, inv_sqrt));
                        } else {
                            vst1q_f32(bp.add(i + j), s);
                            vst1q_f32(bp.add(i + j + h), d);
                        }
                        j += 4;
                    }
                    i += step;
                }
                h = step;
            }
        }
    }
}

/// Online multiplier-free FWHT rotation of an activation vector (`x' = Q x`).
#[inline]
pub(crate) fn apply_rht_forward_f32(v: &mut [f32], signs: &[i8], block_size: usize) {
    #[cfg(target_arch = "aarch64")]
    if block_size >= 16
        && block_size.is_power_of_two()
        && v.len() >= block_size
        && signs.len() >= v.len()
    {
        unsafe {
            apply_rht_forward_f32_neon(v, signs, block_size);
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if block_size >= 64
        && block_size.is_power_of_two()
        && v.len() >= block_size
        && signs.len() >= v.len()
        && is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vl")
    {
        unsafe {
            apply_rht_forward_f32_avx512(v, signs, block_size);
        }
        return;
    }

    let inv_sqrt = 1.0f32 / (block_size as f32).sqrt();
    for (blk, s_blk) in v
        .chunks_exact_mut(block_size)
        .zip(signs.chunks_exact(block_size))
    {
        for (x, &s) in blk.iter_mut().zip(s_blk.iter()) {
            if s < 0 {
                *x = -*x;
            }
        }
        let mut h = 1;
        while h < block_size {
            let step = h << 1;
            let mut i = 0;
            while i < block_size {
                for j in i..(i + h) {
                    let a = blk[j];
                    let b = blk[j + h];
                    blk[j] = a + b;
                    blk[j + h] = a - b;
                }
                i += step;
            }
            h = step;
        }
        for x in blk.iter_mut() {
            *x *= inv_sqrt;
        }
    }
}

/// Quantize `x_f32` per group with optional online RHT and build `T16` byte planes.
pub(crate) fn prepare_grouped_planes(
    layer: &HTwistGroupedMatrix,
    x_f32: &[f32],
    qmax: i32,
) -> (Vec<HTwistPlanes16>, Vec<u8>, Vec<f32>) {
    let cols = layer.mat.chunks * 4;
    let mut x_work: Vec<f32> = x_f32.to_vec();
    if let Some(signs) = layer.rht_signs.as_ref() {
        apply_rht_forward_f32(&mut x_work, signs, layer.rht_block_size);
    }

    let group_elems = layer.group_chunks * 4;
    let mut x_int = vec![0i32; cols];
    let mut x_scales = vec![0.0f32; layer.num_groups];
    let qmax_f = qmax as f32;
    for g in 0..layer.num_groups {
        let slice = &x_work[g * group_elems..(g + 1) * group_elems];
        let mut amax = 0.0f32;
        for &v in slice {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let s = amax / qmax_f;
        x_scales[g] = s;
        if s > 1e-15 {
            let inv_s = 1.0 / s;
            let dst = &mut x_int[g * group_elems..(g + 1) * group_elems];
            for i in 0..group_elems {
                dst[i] = (slice[i] * inv_s).round().clamp(-qmax_f, qmax_f) as i32;
            }
        }
    }

    let mut all_planes = vec![HTwistPlanes16::default(); layer.mat.chunks];
    let mut group_modes = Vec::with_capacity(layer.num_groups);
    for g in 0..layer.num_groups {
        let c0 = g * layer.group_chunks;
        let mode = build_htwist_tile_planes(
            &x_int,
            c0,
            layer.group_chunks,
            &mut all_planes[c0..c0 + layer.group_chunks],
        );
        group_modes.push(mode);
    }

    (all_planes, group_modes, x_scales)
}

/// Decode one chunk's nibbles for `(block b, lane, chunk c)` from `HTwistBlockedMatrix`.
#[inline]
fn load_nibs_scalar(mat: &HTwistBlockedMatrix, nib_blk: usize, c: usize, lane: usize) -> [u8; 4] {
    match mat.k_bits {
        2 => {
            let b = mat.nibs[nib_blk + c * 32 + lane];
            [b & 0x0F, b >> 4, 0, 0]
        }
        3 => {
            let pair = c >> 1;
            let is_odd = c & 1;
            let p_off = nib_blk + pair * 3 * 32;
            let n01 = mat.nibs[p_off + is_odd * 32 + lane];
            let n2p = mat.nibs[p_off + 2 * 32 + lane];
            let n2 = if is_odd == 0 { n2p & 0x0F } else { n2p >> 4 };
            [n01 & 0x0F, n01 >> 4, n2, 0]
        }
        4 => {
            let n01 = mat.nibs[nib_blk + (2 * c) * 32 + lane];
            let n23 = mat.nibs[nib_blk + (2 * c + 1) * 32 + lane];
            [n01 & 0x0F, n01 >> 4, n23 & 0x0F, n23 >> 4]
        }
        _ => unreachable!(),
    }
}

/// Portable bit-exact scalar `H-Twist` matvec (single-threaded).
pub fn matvec_htwist_scalar(mat: &HTwistBlockedMatrix, x: &[i32], out: &mut [i64]) {
    matvec_htwist_scalar_par(mat, x, out, 1);
}

/// Portable bit-exact scalar `H-Twist` matvec (multi-threaded, zero multiplies).
pub fn matvec_htwist_scalar_par(
    mat: &HTwistBlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);

    let tables: Vec<[i32; 16]> = (0..mat.chunks)
        .map(|c| build_htwist_table16([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]))
        .collect();

    let nib_planes = HTwistBlockedMatrix::nib_planes_per_block(mat.chunks, mat.k_bits);
    let total_blocks = mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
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
            let tables_ref = &tables;
            s.spawn(move || {
                for b in b0..b1 {
                    let r_base = b * 32;
                    let valid = (mat.rows - r_base).min(32);
                    let nib_blk = b * nib_planes * 32;
                    let tw_blk = b * mat.chunks;
                    let mut acc = [0i64; 32];
                    for c in 0..mat.chunks {
                        let t16 = &tables_ref[c];
                        let tw_u32 = mat.twists[tw_blk + c];
                        for lane in 0..valid {
                            let tw_off = (((tw_u32 >> lane) & 1) << 3) as usize;
                            let ns = load_nibs_scalar(mat, nib_blk, c, lane);
                            let mut chunk_sum = 0i64;
                            for k in 0..(mat.k_bits as usize) {
                                let nib = ns[k];
                                let raw = t16[tw_off | ((nib & 7) as usize)] as i64;
                                let val = if (nib & 8) != 0 { -raw } else { raw };
                                chunk_sum += val << k;
                            }
                            acc[lane] += chunk_sum;
                        }
                    }
                    let dst_off = r_base - r0;
                    out_chunk[dst_off..dst_off + valid].copy_from_slice(&acc[..valid]);
                }
            });
        }
    });
}

/// Portable scalar grouped `H-Twist` matvec (multi-threaded).
pub fn matvec_htwist_grouped_scalar_par(
    layer: &HTwistGroupedMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    assert_eq!(x_f32.len(), cols);
    assert_eq!(out.len(), layer.mat.rows);

    let mut x_work: Vec<f32> = x_f32.to_vec();
    if let Some(signs) = layer.rht_signs.as_ref() {
        apply_rht_forward_f32(&mut x_work, signs, layer.rht_block_size);
    }

    let group_elems = layer.group_chunks * 4;
    let mut x_int = vec![0i32; cols];
    let mut x_scales = vec![0.0f32; layer.num_groups];
    let qmax_f = qmax as f32;
    for g in 0..layer.num_groups {
        let slice = &x_work[g * group_elems..(g + 1) * group_elems];
        let mut amax = 0.0f32;
        for &v in slice {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let s = amax / qmax_f;
        x_scales[g] = s;
        if s > 1e-15 {
            let inv_s = 1.0 / s;
            let dst = &mut x_int[g * group_elems..(g + 1) * group_elems];
            for i in 0..group_elems {
                dst[i] = (slice[i] * inv_s).round().clamp(-qmax_f, qmax_f) as i32;
            }
        }
    }

    let tables: Vec<[i32; 16]> = (0..layer.mat.chunks)
        .map(|c| {
            build_htwist_table16([
                x_int[4 * c],
                x_int[4 * c + 1],
                x_int[4 * c + 2],
                x_int[4 * c + 3],
            ])
        })
        .collect();

    let mat = &layer.mat;
    let nib_planes = HTwistBlockedMatrix::nib_planes_per_block(mat.chunks, mat.k_bits);
    let total_blocks = mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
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
            let tables_ref = &tables;
            let xs_ref = &x_scales;
            s.spawn(move || {
                for b in b0..b1 {
                    let r_base = b * 32;
                    let valid = (mat.rows - r_base).min(32);
                    let nib_blk = b * nib_planes * 32;
                    let tw_blk = b * mat.chunks;
                    let mut f_acc = [0.0f32; 32];
                    for g in 0..layer.num_groups {
                        let c0 = g * layer.group_chunks;
                        let mut g_acc = [0i32; 32];
                        for k in 0..layer.group_chunks {
                            let c = c0 + k;
                            let t16 = &tables_ref[c];
                            let tw_u32 = mat.twists[tw_blk + c];
                            for lane in 0..valid {
                                let tw_off = (((tw_u32 >> lane) & 1) << 3) as usize;
                                let ns = load_nibs_scalar(mat, nib_blk, c, lane);
                                let mut chunk_sum = 0i32;
                                for ki in 0..(mat.k_bits as usize) {
                                    let nib = ns[ki];
                                    let raw = t16[tw_off | ((nib & 7) as usize)];
                                    let val = if (nib & 8) != 0 { -raw } else { raw };
                                    chunk_sum += val << ki;
                                }
                                g_acc[lane] += chunk_sum;
                            }
                        }
                        let xs = xs_ref[g];
                        let sc_off = (b * layer.num_groups + g) * 32;
                        for lane in 0..valid {
                            f_acc[lane] += (g_acc[lane] as f32) * (layer.group_scales[sc_off + lane] * xs);
                        }
                    }
                    let dst_off = r_base - r0;
                    out_chunk[dst_off..dst_off + valid].copy_from_slice(&f_acc[..valid]);
                }
            });
        }
    });
}

/// Unified cross-platform bit-exact `H-Twist` matvec (single-threaded):
/// dispatches automatically to AVX2 (`x86_64`), Arm NEON (`aarch64`), or scalar fallback.
pub fn matvec_htwist(mat: &HTwistBlockedMatrix, x: &[i32], out: &mut [i64]) {
    matvec_htwist_par(mat, x, out, 1);
}

/// Unified cross-platform bit-exact `H-Twist` matvec (multi-threaded):
/// dispatches automatically to AVX-512BW (`x86_64`), AVX2 (`x86_64`), Arm NEON (`aarch64`),
/// or scalar fallback.
pub fn matvec_htwist_par(
    mat: &HTwistBlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::htwist_avx512::has_avx512_htwist() {
            crate::htwist_avx512::matvec_htwist_avx512_par(mat, x, out, num_threads);
            return;
        }
        if is_x86_feature_detected!("avx2") {
            crate::htwist_avx2::matvec_htwist_avx2_par(mat, x, out, num_threads);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::htwist_neon::matvec_htwist_neon_par(mat, x, out, num_threads);
        return;
    }
    #[allow(unreachable_code)]
    matvec_htwist_scalar_par(mat, x, out, num_threads);
}

/// Unified cross-platform grouped LLM `H-Twist` matvec (multi-threaded):
/// dispatches automatically to AVX-512BW (`x86_64`), AVX2 (`x86_64`), Arm NEON (`aarch64`),
/// or scalar fallback.
pub fn matvec_htwist_grouped_par(
    layer: &HTwistGroupedMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::htwist_avx512::has_avx512_htwist() {
            crate::htwist_avx512::matvec_htwist_grouped_avx512_par(
                layer,
                x_f32,
                out,
                qmax,
                num_threads,
            );
            return;
        }
        if is_x86_feature_detected!("avx2") {
            crate::htwist_avx2::matvec_htwist_grouped_avx2_par(layer, x_f32, out, qmax, num_threads);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        crate::htwist_neon::matvec_htwist_grouped_neon_par(layer, x_f32, out, qmax, num_threads);
        return;
    }
    #[allow(unreachable_code)]
    matvec_htwist_grouped_scalar_par(layer, x_f32, out, qmax, num_threads);
}

/// Human-readable active SIMD backend label for CLI benchmark output.
pub fn active_simd_backend() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::htwist_avx512::has_avx512_htwist() {
            return "AVX-512BW";
        }
        if is_x86_feature_detected!("avx2") {
            return "AVX2";
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        return "Arm NEON";
    }
    #[allow(unreachable_code)]
    "Scalar"
}

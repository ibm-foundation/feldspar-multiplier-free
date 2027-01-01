// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Ultra-fast bit-packed kernels for Twindragon `T = 2` (1.50 B/chunk = 3.0 bpw) and `T = 4` (2.00 B/chunk = 4.0 bpw).
//!
//! Includes BOTH:
//! - Multiplier-free pair-table select-add AVX2 kernels (`matvec_perm_t2_avx2`, `matvec_perm_t4_avx2`)
//! - On-the-fly L1-table dequant-MAC AVX2 kernels (`matvec_dq_t2_avx2`, `matvec_dq_t4_avx2`)
//! - Single-thread and multi-thread (`_par`) variants, all bit-exact (`== matvec_ref`)!

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use twindragon_core::{pack_t2_symbol, pack_t4_symbol, LutSmCode, Symbol};
#[cfg(target_arch = "x86_64")]
use twindragon_core::{
    build_chunk_pair_tables, LUTSM_UNIT_DECODE_I8, TAIL2_DECODE_I8, TAIL2_I_DECODE_I8,
};

#[cfg(target_arch = "x86_64")]
const TILE_CHUNKS: usize = 64;

// ============================================================================
// Packed Matrix Layouts
// ============================================================================

/// Bit-packed `T = 2` (3.00 bpw = 1.50 bytes/chunk) blocked layout for `perm_t2_avx2`.
///
/// For each 32-row block:
/// - `u_bytes`: `[num_blocks][chunks][32]` (1.0 B/chunk)
/// - `nib_bytes`: `[num_blocks][ceil(chunks/2)][32]` (0.5 B/chunk; low nibble = chunk 2k, high = 2k+1)
/// Total size: `1.50 * padded_rows * chunks` bytes (3.00 bits/weight, ZERO wasted bits!).
#[derive(Clone)]
pub struct PackedT2BlockedMatrix {
    pub rows: usize,
    pub padded_rows: usize,
    pub chunks: usize,
    pub u_bytes: Vec<u8>,
    pub nib_bytes: Vec<u8>,
}

impl PackedT2BlockedMatrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let padded_rows = (rows + 31) / 32 * 32;
        let num_blocks = padded_rows / 32;
        let nib_chunks = (chunks + 1) / 2;

        let mut u_bytes = vec![LutSmCode::ZERO.0; padded_rows * chunks];
        let mut nib_bytes = vec![0u8; padded_rows * nib_chunks];

        for b in 0..num_blocks {
            let r_base = b * 32;
            let u_off = b * chunks * 32;
            let n_off = b * nib_chunks * 32;
            for lane in 0..32 {
                let r = r_base + lane;
                if r >= rows {
                    break;
                }
                let row = &symbols[r * chunks..(r + 1) * chunks];
                for c in 0..chunks {
                    let (ub, nib) = pack_t2_symbol(row[c]);
                    u_bytes[u_off + c * 32 + lane] = ub;
                    let dst = &mut nib_bytes[n_off + (c >> 1) * 32 + lane];
                    if (c & 1) == 0 {
                        *dst |= nib & 0x0F;
                    } else {
                        *dst |= (nib & 0x0F) << 4;
                    }
                }
            }
        }

        Self {
            rows,
            padded_rows,
            chunks,
            u_bytes,
            nib_bytes,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.u_bytes.len() + self.nib_bytes.len()
    }
}

/// Bit-packed `T = 2` (1.50 bytes/chunk) row-major layout for `dq_t2_avx2`.
#[derive(Clone)]
pub struct PackedT2RowMajorMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub u_bytes: Vec<u8>,
    pub nib_bytes: Vec<u8>,
    pub nib_stride: usize,
}

impl PackedT2RowMajorMatrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let nib_stride = (chunks + 1) / 2;
        let mut u_bytes = vec![LutSmCode::ZERO.0; rows * chunks];
        let mut nib_bytes = vec![0u8; rows * nib_stride];

        for r in 0..rows {
            let row = &symbols[r * chunks..(r + 1) * chunks];
            let u_row = &mut u_bytes[r * chunks..(r + 1) * chunks];
            let n_row = &mut nib_bytes[r * nib_stride..(r + 1) * nib_stride];
            for c in 0..chunks {
                let (ub, nib) = pack_t2_symbol(row[c]);
                u_row[c] = ub;
                if (c & 1) == 0 {
                    n_row[c >> 1] |= nib & 0x0F;
                } else {
                    n_row[c >> 1] |= (nib & 0x0F) << 4;
                }
            }
        }
        Self {
            rows,
            chunks,
            u_bytes,
            nib_bytes,
            nib_stride,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.u_bytes.len() + self.nib_bytes.len()
    }
}

/// Bit-packed `T = 4` (4.00 bpw = 2.00 bytes/chunk) blocked layout for `perm_t4_avx2`.
///
/// Exact byte-aligned `u16` per chunk split into two 1-byte streams:
/// - `u_bytes`:    `[num_blocks][chunks][32]` (1.0 B/chunk)
/// - `tail_bytes`: `[num_blocks][chunks][32]` (1.0 B/chunk; low nibble = `(d1,d0)`, high = `(d3,d2)`)
#[derive(Clone)]
pub struct PackedT4BlockedMatrix {
    pub rows: usize,
    pub padded_rows: usize,
    pub chunks: usize,
    pub u_bytes: Vec<u8>,
    pub tail_bytes: Vec<u8>,
}

impl PackedT4BlockedMatrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let padded_rows = (rows + 31) / 32 * 32;
        let num_blocks = padded_rows / 32;

        let mut u_bytes = vec![LutSmCode::ZERO.0; padded_rows * chunks];
        let mut tail_bytes = vec![0u8; padded_rows * chunks];

        for b in 0..num_blocks {
            let r_base = b * 32;
            let off = b * chunks * 32;
            for lane in 0..32 {
                let r = r_base + lane;
                if r >= rows {
                    break;
                }
                let row = &symbols[r * chunks..(r + 1) * chunks];
                for c in 0..chunks {
                    let (ub, tb) = pack_t4_symbol(row[c]);
                    u_bytes[off + c * 32 + lane] = ub;
                    tail_bytes[off + c * 32 + lane] = tb;
                }
            }
        }

        Self {
            rows,
            padded_rows,
            chunks,
            u_bytes,
            tail_bytes,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.u_bytes.len() + self.tail_bytes.len()
    }
}

/// Bit-packed `T = 4` (2.00 bytes/chunk) row-major layout for `dq_t4_avx2`.
#[derive(Clone)]
pub struct PackedT4RowMajorMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub u_bytes: Vec<u8>,
    pub tail_bytes: Vec<u8>,
}

impl PackedT4RowMajorMatrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let mut u_bytes = vec![LutSmCode::ZERO.0; rows * chunks];
        let mut tail_bytes = vec![0u8; rows * chunks];
        for (i, &s) in symbols.iter().enumerate() {
            let (ub, tb) = pack_t4_symbol(s);
            u_bytes[i] = ub;
            tail_bytes[i] = tb;
        }
        Self {
            rows,
            chunks,
            u_bytes,
            tail_bytes,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.u_bytes.len() + self.tail_bytes.len()
    }
}

// ============================================================================
// Pair-Table Plane Construction (shared across blocks & threads)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[derive(Copy, Clone, Default)]
#[repr(align(32))]
struct PairChunkPlanes {
    // 24-entry unit table (bank 0 = 0..16, bank 1 = 16..24 + 0)
    u0_lo: [u8; 16],
    u0_hi: [u8; 16],
    u1_lo: [u8; 16],
    u1_hi: [u8; 16],
    u2_lo: [u8; 16],
    u2_hi: [u8; 16],
    // 32-entry tail2 table (twist 0 = 0..16, twist 1 = 16..32)
    t0_tw0: [u8; 16],
    t0_tw1: [u8; 16],
    t1_tw0: [u8; 16],
    t1_tw1: [u8; 16],
    t2_tw0: [u8; 16],
    t2_tw1: [u8; 16],
    // 32-entry tail2_i table (only needed for T=4)
    ti0_tw0: [u8; 16],
    ti0_tw1: [u8; 16],
    ti1_tw0: [u8; 16],
    ti1_tw1: [u8; 16],
    ti2_tw0: [u8; 16],
    ti2_tw1: [u8; 16],
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn build_pair_tile_planes(
    x: &[i32],
    c0: usize,
    len: usize,
    need_tail_i: bool,
    planes: &mut [PairChunkPlanes],
) -> u8 {
    let mut max_abs = 0i32;
    for k in 0..len {
        let c = c0 + k;
        let (t24, tail, tail_i) =
            build_chunk_pair_tables([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]);
        let p = &mut planes[k];

        for i in 0..16 {
            let v = t24[i];
            max_abs = max_abs.max(v.abs());
            let u = v as u32;
            p.u0_lo[i] = u as u8;
            p.u1_lo[i] = (u >> 8) as u8;
            p.u2_lo[i] = (u >> 16) as u8;

            let tv0 = tail[i];
            let tv1 = tail[16 + i];
            max_abs = max_abs.max(tv0.abs()).max(tv1.abs());
            let tu0 = tv0 as u32;
            let tu1 = tv1 as u32;
            p.t0_tw0[i] = tu0 as u8;
            p.t1_tw0[i] = (tu0 >> 8) as u8;
            p.t2_tw0[i] = (tu0 >> 16) as u8;
            p.t0_tw1[i] = tu1 as u8;
            p.t1_tw1[i] = (tu1 >> 8) as u8;
            p.t2_tw1[i] = (tu1 >> 16) as u8;

            if need_tail_i {
                let iv0 = tail_i[i];
                let iv1 = tail_i[16 + i];
                max_abs = max_abs.max(iv0.abs()).max(iv1.abs());
                let iu0 = iv0 as u32;
                let iu1 = iv1 as u32;
                p.ti0_tw0[i] = iu0 as u8;
                p.ti1_tw0[i] = (iu0 >> 8) as u8;
                p.ti2_tw0[i] = (iu0 >> 16) as u8;
                p.ti0_tw1[i] = iu1 as u8;
                p.ti1_tw1[i] = (iu1 >> 8) as u8;
                p.ti2_tw1[i] = (iu1 >> 16) as u8;
            }
        }
        p.u0_hi = [0; 16];
        p.u1_hi = [0; 16];
        p.u2_hi = [0; 16];
        for i in 0..8 {
            let v = t24[16 + i];
            max_abs = max_abs.max(v.abs());
            let u = v as u32;
            p.u0_hi[i] = u as u8;
            p.u1_hi[i] = (u >> 8) as u8;
            p.u2_hi[i] = (u >> 16) as u8;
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

// ============================================================================
// 1. Multiplier-Free Pair-Table AVX2 Kernel for T = 2 (1.50 B/chunk = 3.0 bpw)
// ============================================================================

#[cfg(target_arch = "x86_64")]
pub fn matvec_perm_t2_avx2(mat: &PackedT2BlockedMatrix, x: &[i32], out: &mut [i64]) {
    matvec_perm_t2_avx2_par(mat, x, out, 1);
}

#[cfg(target_arch = "x86_64")]
pub fn matvec_perm_t2_avx2_par(
    mat: &PackedT2BlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));

    let num_tiles = (mat.chunks + TILE_CHUNKS - 1) / TILE_CHUNKS;
    let mut all_planes = vec![PairChunkPlanes::default(); mat.chunks];
    let mut tile_nplanes = Vec::with_capacity(num_tiles);
    let mut c0 = 0;
    while c0 < mat.chunks {
        let len = (mat.chunks - c0).min(TILE_CHUNKS);
        let np = build_pair_tile_planes(x, c0, len, false, &mut all_planes[c0..c0 + len]);
        tile_nplanes.push(np);
        c0 += len;
    }

    let total_blocks = mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
    if threads == 1 {
        unsafe {
            matvec_perm_t2_avx2_worker(mat, &all_planes, &tile_nplanes, out, 0, total_blocks, 0);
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
            let np_ref = &tile_nplanes;
            s.spawn(move || unsafe {
                matvec_perm_t2_avx2_worker(mat, planes_ref, np_ref, out_chunk, b0, b1, r0);
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_perm_t2_avx2_worker(
    mat: &PackedT2BlockedMatrix,
    all_planes: &[PairChunkPlanes],
    tile_nplanes: &[u8],
    out_slice: &mut [i64],
    blk_start: usize,
    blk_end: usize,
    r_offset: usize,
) {
    let mask_mag = _mm256_set1_epi8(0x1F);
    let mask_nib = _mm256_set1_epi8(0x0F);
    let bias_0 = _mm256_set1_epi8(0x70);
    let sub_16 = _mm256_set1_epi8(16);
    let eleven = _mm256_set1_epi8(11);
    let mask_sign = _mm256_set1_epi8(0x20);
    let ones_8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);
    let nib_chunks = (mat.chunks + 1) / 2;

    for b in blk_start..blk_end {
        let r_base = b * 32;
        let u_blk = mat.u_bytes.as_ptr().add(b * mat.chunks * 32);
        let n_blk = mat.nib_bytes.as_ptr().add(b * nib_chunks * 32);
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

            let mut k = 0usize;
            while k < len {
                let c = c0 + k;
                let p = &all_planes[c];
                let codes = _mm256_loadu_si256(u_blk.add(c * 32) as *const __m256i);
                let nib_raw = _mm256_loadu_si256(n_blk.add((c >> 1) * 32) as *const __m256i);
                let nib = if (c & 1) == 0 {
                    _mm256_and_si256(nib_raw, mask_nib)
                } else {
                    _mm256_and_si256(_mm256_srli_epi16(nib_raw, 4), mask_nib)
                };

                let mag = _mm256_and_si256(codes, mask_mag);
                let ctrl0 = _mm256_add_epi8(mag, bias_0);
                let ctrl1 = _mm256_sub_epi8(mag, sub_16);
                let tw_mask = _mm256_cmpgt_epi8(mag, eleven); // 0xFF if mag >= 12 (twist 1 or zero)
                let is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(codes, mask_sign), mask_sign);

                let c_l = _mm256_castsi256_si128(codes);
                let c_h = _mm256_extracti128_si256(codes, 1);
                let oct0 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(c_l), 6);
                let oct1 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(c_l, 8)), 6);
                let oct2 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(c_h), 6);
                let oct3 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(c_h, 8)), 6);

                if nplanes == 1 {
                    let u0 = _mm256_or_si256(
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_lo.as_ptr() as *const __m128i)),
                            ctrl0,
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_hi.as_ptr() as *const __m128i)),
                            ctrl1,
                        ),
                    );
                    let u_s8 = _mm256_sign_epi8(u0, _mm256_or_si256(is_neg, ones_8));
                    let t0 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.t0_tw0.as_ptr() as *const __m128i)),
                            nib,
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.t0_tw1.as_ptr() as *const __m128i)),
                            nib,
                        ),
                        tw_mask,
                    );

                    let ul = _mm256_castsi256_si128(u_s8);
                    let uh = _mm256_extracti128_si256(u_s8, 1);
                    let tl = _mm256_castsi256_si128(t0);
                    let th = _mm256_extracti128_si256(t0, 1);

                    let d0 = _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi8_epi32(ul), 1), _mm256_cvtepi8_epi32(tl));
                    let d1 = _mm256_add_epi32(
                        _mm256_slli_epi32(_mm256_cvtepi8_epi32(_mm_srli_si128(ul, 8)), 1),
                        _mm256_cvtepi8_epi32(_mm_srli_si128(tl, 8)),
                    );
                    let d2 = _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi8_epi32(uh), 1), _mm256_cvtepi8_epi32(th));
                    let d3 = _mm256_add_epi32(
                        _mm256_slli_epi32(_mm256_cvtepi8_epi32(_mm_srli_si128(uh, 8)), 1),
                        _mm256_cvtepi8_epi32(_mm_srli_si128(th, 8)),
                    );

                    acc0 = _mm256_add_epi32(acc0, _mm256_sllv_epi32(d0, oct0));
                    acc1 = _mm256_add_epi32(acc1, _mm256_sllv_epi32(d1, oct1));
                    acc2 = _mm256_add_epi32(acc2, _mm256_sllv_epi32(d2, oct2));
                    acc3 = _mm256_add_epi32(acc3, _mm256_sllv_epi32(d3, oct3));
                } else if nplanes == 2 {
                    let ub0 = _mm256_or_si256(
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_lo.as_ptr() as *const __m128i)),
                            ctrl0,
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_hi.as_ptr() as *const __m128i)),
                            ctrl1,
                        ),
                    );
                    let ub1 = _mm256_or_si256(
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u1_lo.as_ptr() as *const __m128i)),
                            ctrl0,
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u1_hi.as_ptr() as *const __m128i)),
                            ctrl1,
                        ),
                    );
                    let tb0 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.t0_tw0.as_ptr() as *const __m128i)),
                            nib,
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.t0_tw1.as_ptr() as *const __m128i)),
                            nib,
                        ),
                        tw_mask,
                    );
                    let tb1 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.t1_tw0.as_ptr() as *const __m128i)),
                            nib,
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.t1_tw1.as_ptr() as *const __m128i)),
                            nib,
                        ),
                        tw_mask,
                    );

                    let s_lo = _mm256_or_si256(_mm256_unpacklo_epi8(is_neg, is_neg), ones_16);
                    let s_hi = _mm256_or_si256(_mm256_unpackhi_epi8(is_neg, is_neg), ones_16);
                    let u_lo = _mm256_sign_epi16(_mm256_unpacklo_epi8(ub0, ub1), s_lo);
                    let u_hi = _mm256_sign_epi16(_mm256_unpackhi_epi8(ub0, ub1), s_hi);
                    let t_lo = _mm256_unpacklo_epi8(tb0, tb1);
                    let t_hi = _mm256_unpackhi_epi8(tb0, tb1);

                    let d0 = _mm256_add_epi32(
                        _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(u_lo)), 1),
                        _mm256_cvtepi16_epi32(_mm256_castsi256_si128(t_lo)),
                    );
                    let d1 = _mm256_add_epi32(
                        _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(u_hi)), 1),
                        _mm256_cvtepi16_epi32(_mm256_castsi256_si128(t_hi)),
                    );
                    let d2 = _mm256_add_epi32(
                        _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(u_lo, 1)), 1),
                        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(t_lo, 1)),
                    );
                    let d3 = _mm256_add_epi32(
                        _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(u_hi, 1)), 1),
                        _mm256_cvtepi16_epi32(_mm256_extracti128_si256(t_hi, 1)),
                    );

                    acc0 = _mm256_add_epi32(acc0, _mm256_sllv_epi32(d0, oct0));
                    acc1 = _mm256_add_epi32(acc1, _mm256_sllv_epi32(d1, oct1));
                    acc2 = _mm256_add_epi32(acc2, _mm256_sllv_epi32(d2, oct2));
                    acc3 = _mm256_add_epi32(acc3, _mm256_sllv_epi32(d3, oct3));
                } else {
                    // 3-plane path (full 15-bit activations)
                    let s_pm1 = _mm256_or_si256(is_neg, ones_8);
                    let (u0, u1, u2, u3) = lookup_u24_3p(p, ctrl0, ctrl1, s_pm1);
                    let (t0, t1, t2, t3) = lookup_tail32_3p(
                        &p.t0_tw0, &p.t0_tw1, &p.t1_tw0, &p.t1_tw1, &p.t2_tw0, &p.t2_tw1, nib, tw_mask,
                    );
                    acc0 = _mm256_add_epi32(acc0, _mm256_sllv_epi32(_mm256_add_epi32(_mm256_slli_epi32(u0, 1), t0), oct0));
                    acc1 = _mm256_add_epi32(acc1, _mm256_sllv_epi32(_mm256_add_epi32(_mm256_slli_epi32(u1, 1), t1), oct1));
                    acc2 = _mm256_add_epi32(acc2, _mm256_sllv_epi32(_mm256_add_epi32(_mm256_slli_epi32(u2, 1), t2), oct2));
                    acc3 = _mm256_add_epi32(acc3, _mm256_sllv_epi32(_mm256_add_epi32(_mm256_slli_epi32(u3, 1), t3), oct3));
                }

                k += 1;
            }

            flush_acc32_to_i64(acc0, acc1, acc2, acc3, &mut acc64);
            c0 += len;
        }

        let valid = (mat.rows - r_base).min(32);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&acc64[..valid]);
    }
}

// ============================================================================
// 2. Multiplier-Free Pair-Table AVX2 Kernel for T = 4 (2.00 B/chunk = 4.0 bpw)
// ============================================================================

#[cfg(target_arch = "x86_64")]
pub fn matvec_perm_t4_avx2(mat: &PackedT4BlockedMatrix, x: &[i32], out: &mut [i64]) {
    matvec_perm_t4_avx2_par(mat, x, out, 1);
}

#[cfg(target_arch = "x86_64")]
pub fn matvec_perm_t4_avx2_par(
    mat: &PackedT4BlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));

    let num_tiles = (mat.chunks + TILE_CHUNKS - 1) / TILE_CHUNKS;
    let mut all_planes = vec![PairChunkPlanes::default(); mat.chunks];
    let mut tile_nplanes = Vec::with_capacity(num_tiles);
    let mut c0 = 0;
    while c0 < mat.chunks {
        let len = (mat.chunks - c0).min(TILE_CHUNKS);
        let np = build_pair_tile_planes(x, c0, len, true, &mut all_planes[c0..c0 + len]);
        tile_nplanes.push(np);
        c0 += len;
    }

    let total_blocks = mat.padded_rows / 32;
    let threads = num_threads.max(1).min(total_blocks.max(1));
    if threads == 1 {
        unsafe {
            matvec_perm_t4_avx2_worker(mat, &all_planes, &tile_nplanes, out, 0, total_blocks, 0);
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
            let np_ref = &tile_nplanes;
            s.spawn(move || unsafe {
                matvec_perm_t4_avx2_worker(mat, planes_ref, np_ref, out_chunk, b0, b1, r0);
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_perm_t4_avx2_worker(
    mat: &PackedT4BlockedMatrix,
    all_planes: &[PairChunkPlanes],
    tile_nplanes: &[u8],
    out_slice: &mut [i64],
    blk_start: usize,
    blk_end: usize,
    r_offset: usize,
) {
    let mask_mag = _mm256_set1_epi8(0x1F);
    let mask_nib = _mm256_set1_epi8(0x0F);
    let bias_0 = _mm256_set1_epi8(0x70);
    let sub_16 = _mm256_set1_epi8(16);
    let eleven = _mm256_set1_epi8(11);
    let mask_sign = _mm256_set1_epi8(0x20);
    let ones_8 = _mm256_set1_epi8(1);
    let ones_16 = _mm256_set1_epi16(1);

    for b in blk_start..blk_end {
        let r_base = b * 32;
        let u_blk = mat.u_bytes.as_ptr().add(b * mat.chunks * 32);
        let t_blk = mat.tail_bytes.as_ptr().add(b * mat.chunks * 32);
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
                let codes = _mm256_loadu_si256(u_blk.add(c * 32) as *const __m256i);
                let tb = _mm256_loadu_si256(t_blk.add(c * 32) as *const __m256i);
                let nib_lo = _mm256_and_si256(tb, mask_nib);
                let nib_hi = _mm256_and_si256(_mm256_srli_epi16(tb, 4), mask_nib);

                let mag = _mm256_and_si256(codes, mask_mag);
                let ctrl0 = _mm256_add_epi8(mag, bias_0);
                let ctrl1 = _mm256_sub_epi8(mag, sub_16);
                let tw_mask = _mm256_cmpgt_epi8(mag, eleven);
                let is_neg = _mm256_cmpeq_epi8(_mm256_and_si256(codes, mask_sign), mask_sign);

                let c_l = _mm256_castsi256_si128(codes);
                let c_h = _mm256_extracti128_si256(codes, 1);
                let oct0 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(c_l), 6);
                let oct1 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(c_l, 8)), 6);
                let oct2 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(c_h), 6);
                let oct3 = _mm256_srli_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(c_h, 8)), 6);

                if nplanes == 2 {
                    let ub0 = _mm256_or_si256(
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_lo.as_ptr() as *const __m128i)),
                            ctrl0,
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_hi.as_ptr() as *const __m128i)),
                            ctrl1,
                        ),
                    );
                    let ub1 = _mm256_or_si256(
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u1_lo.as_ptr() as *const __m128i)),
                            ctrl0,
                        ),
                        _mm256_shuffle_epi8(
                            _mm256_broadcastsi128_si256(_mm_loadu_si128(p.u1_hi.as_ptr() as *const __m128i)),
                            ctrl1,
                        ),
                    );
                    let tb0 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.t0_tw0.as_ptr() as *const __m128i)), nib_lo),
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.t0_tw1.as_ptr() as *const __m128i)), nib_lo),
                        tw_mask,
                    );
                    let tb1 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.t1_tw0.as_ptr() as *const __m128i)), nib_lo),
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.t1_tw1.as_ptr() as *const __m128i)), nib_lo),
                        tw_mask,
                    );
                    let ib0 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.ti0_tw0.as_ptr() as *const __m128i)), nib_hi),
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.ti0_tw1.as_ptr() as *const __m128i)), nib_hi),
                        tw_mask,
                    );
                    let ib1 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.ti1_tw0.as_ptr() as *const __m128i)), nib_hi),
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.ti1_tw1.as_ptr() as *const __m128i)), nib_hi),
                        tw_mask,
                    );

                    let s_lo = _mm256_or_si256(_mm256_unpacklo_epi8(is_neg, is_neg), ones_16);
                    let s_hi = _mm256_or_si256(_mm256_unpackhi_epi8(is_neg, is_neg), ones_16);
                    let u_lo = _mm256_sign_epi16(_mm256_unpacklo_epi8(ub0, ub1), s_lo);
                    let u_hi = _mm256_sign_epi16(_mm256_unpackhi_epi8(ub0, ub1), s_hi);
                    let t_lo = _mm256_unpacklo_epi8(tb0, tb1);
                    let t_hi = _mm256_unpackhi_epi8(tb0, tb1);
                    let i_lo = _mm256_unpacklo_epi8(ib0, ib1);
                    let i_hi = _mm256_unpackhi_epi8(ib0, ib1);

                    let comb = |u16: __m128i, i16: __m128i, t16: __m128i, oct: __m256i| -> __m256i {
                        let vu = _mm256_slli_epi32(_mm256_cvtepi16_epi32(u16), 2);
                        let vi = _mm256_slli_epi32(_mm256_cvtepi16_epi32(i16), 1);
                        let vt = _mm256_cvtepi16_epi32(t16);
                        _mm256_sllv_epi32(_mm256_add_epi32(_mm256_add_epi32(vu, vi), vt), oct)
                    };

                    acc0 = _mm256_add_epi32(acc0, comb(_mm256_castsi256_si128(u_lo), _mm256_castsi256_si128(i_lo), _mm256_castsi256_si128(t_lo), oct0));
                    acc1 = _mm256_add_epi32(acc1, comb(_mm256_castsi256_si128(u_hi), _mm256_castsi256_si128(i_hi), _mm256_castsi256_si128(t_hi), oct1));
                    acc2 = _mm256_add_epi32(acc2, comb(_mm256_extracti128_si256(u_lo, 1), _mm256_extracti128_si256(i_lo, 1), _mm256_extracti128_si256(t_lo, 1), oct2));
                    acc3 = _mm256_add_epi32(acc3, comb(_mm256_extracti128_si256(u_hi, 1), _mm256_extracti128_si256(i_hi, 1), _mm256_extracti128_si256(t_hi, 1), oct3));
                } else if nplanes == 1 {
                    let u0 = _mm256_sign_epi8(
                        _mm256_or_si256(
                            _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_lo.as_ptr() as *const __m128i)), ctrl0),
                            _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_hi.as_ptr() as *const __m128i)), ctrl1),
                        ),
                        _mm256_or_si256(is_neg, ones_8),
                    );
                    let t0 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.t0_tw0.as_ptr() as *const __m128i)), nib_lo),
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.t0_tw1.as_ptr() as *const __m128i)), nib_lo),
                        tw_mask,
                    );
                    let i0 = _mm256_blendv_epi8(
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.ti0_tw0.as_ptr() as *const __m128i)), nib_hi),
                        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.ti0_tw1.as_ptr() as *const __m128i)), nib_hi),
                        tw_mask,
                    );
                    let comb8 = |u8v: __m128i, i8v: __m128i, t8v: __m128i, oct: __m256i| -> __m256i {
                        let s = _mm256_add_epi32(
                            _mm256_add_epi32(_mm256_slli_epi32(_mm256_cvtepi8_epi32(u8v), 2), _mm256_slli_epi32(_mm256_cvtepi8_epi32(i8v), 1)),
                            _mm256_cvtepi8_epi32(t8v),
                        );
                        _mm256_sllv_epi32(s, oct)
                    };
                    let ul = _mm256_castsi256_si128(u0);
                    let uh = _mm256_extracti128_si256(u0, 1);
                    let il = _mm256_castsi256_si128(i0);
                    let ih = _mm256_extracti128_si256(i0, 1);
                    let tl = _mm256_castsi256_si128(t0);
                    let th = _mm256_extracti128_si256(t0, 1);
                    acc0 = _mm256_add_epi32(acc0, comb8(ul, il, tl, oct0));
                    acc1 = _mm256_add_epi32(acc1, comb8(_mm_srli_si128(ul, 8), _mm_srli_si128(il, 8), _mm_srli_si128(tl, 8), oct1));
                    acc2 = _mm256_add_epi32(acc2, comb8(uh, ih, th, oct2));
                    acc3 = _mm256_add_epi32(acc3, comb8(_mm_srli_si128(uh, 8), _mm_srli_si128(ih, 8), _mm_srli_si128(th, 8), oct3));
                } else {
                    let s_pm1 = _mm256_or_si256(is_neg, ones_8);
                    let (u0, u1, u2, u3) = lookup_u24_3p(p, ctrl0, ctrl1, s_pm1);
                    let (t0, t1, t2, t3) = lookup_tail32_3p(
                        &p.t0_tw0, &p.t0_tw1, &p.t1_tw0, &p.t1_tw1, &p.t2_tw0, &p.t2_tw1, nib_lo, tw_mask,
                    );
                    let (i0, i1, i2, i3) = lookup_tail32_3p(
                        &p.ti0_tw0, &p.ti0_tw1, &p.ti1_tw0, &p.ti1_tw1, &p.ti2_tw0, &p.ti2_tw1, nib_hi, tw_mask,
                    );
                    let s0 = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(u0, 2), _mm256_slli_epi32(i0, 1)), t0);
                    let s1 = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(u1, 2), _mm256_slli_epi32(i1, 1)), t1);
                    let s2 = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(u2, 2), _mm256_slli_epi32(i2, 1)), t2);
                    let s3 = _mm256_add_epi32(_mm256_add_epi32(_mm256_slli_epi32(u3, 2), _mm256_slli_epi32(i3, 1)), t3);
                    acc0 = _mm256_add_epi32(acc0, _mm256_sllv_epi32(s0, oct0));
                    acc1 = _mm256_add_epi32(acc1, _mm256_sllv_epi32(s1, oct1));
                    acc2 = _mm256_add_epi32(acc2, _mm256_sllv_epi32(s2, oct2));
                    acc3 = _mm256_add_epi32(acc3, _mm256_sllv_epi32(s3, oct3));
                }
            }

            flush_acc32_to_i64(acc0, acc1, acc2, acc3, &mut acc64);
            c0 += len;
        }

        let valid = (mat.rows - r_base).min(32);
        let dst_off = r_base - r_offset;
        out_slice[dst_off..dst_off + valid].copy_from_slice(&acc64[..valid]);
    }
}

// ============================================================================
// 3. Fast On-the-Fly Dequant-MAC AVX2 Kernels for T = 2 (1.5B) & T = 4 (2.0B)
// ============================================================================

/// Fast 1.50 B/chunk `T = 2` on-the-fly L1-table decode + `vpmaddwd` AVX2 kernel.
#[cfg(target_arch = "x86_64")]
pub fn matvec_dq_t2_avx2(mat: &PackedT2RowMajorMatrix, x: &[i32], out: &mut [i64]) {
    matvec_dq_t2_avx2_par(mat, x, out, 1);
}

#[cfg(target_arch = "x86_64")]
pub fn matvec_dq_t2_avx2_par(
    mat: &PackedT2RowMajorMatrix,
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
            matvec_dq_t2_avx2_slice(mat, &x16, out, 0, mat.rows);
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
            let (out_chunk, rest) = rem.split_at_mut(r1 - r0);
            rem = rest;
            let x_ref = &x16;
            s.spawn(move || unsafe {
                matvec_dq_t2_avx2_slice(mat, x_ref, out_chunk, r0, r1);
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_dq_t2_avx2_slice(
    mat: &PackedT2RowMajorMatrix,
    x16: &[i16],
    out_slice: &mut [i64],
    r0: usize,
    r1: usize,
) {
    let u_lut = LUTSM_UNIT_DECODE_I8.as_ptr() as *const i32;
    let t_lut = TAIL2_DECODE_I8.as_ptr() as *const i32;
    let oct_mult_lut: [i64; 4] = [
        0x0001_0001_0001_0001,
        0x0002_0002_0002_0002,
        0x0004_0004_0004_0004,
        0x0008_0008_0008_0008,
    ];
    let chunks = mat.chunks;
    let chunks4 = chunks & !3;
    const K_TILE: usize = 64; // 64 chunks * 4 * 64 * 32767 = 536M << 2.14B

    for r in r0..r1 {
        let u_ptr = mat.u_bytes.as_ptr().add(r * chunks);
        let n_ptr = mat.nib_bytes.as_ptr().add(r * mat.nib_stride);
        let mut sum64 = 0i64;

        let mut c0 = 0usize;
        while c0 < chunks4 {
            let c_end = (c0 + K_TILE).min(chunks4);
            let mut acc = _mm256_setzero_si256();
            let mut c = c0;
            while c < c_end {
                let ub0 = *u_ptr.add(c);
                let ub1 = *u_ptr.add(c + 1);
                let ub2 = *u_ptr.add(c + 2);
                let ub3 = *u_ptr.add(c + 3);
                let nb01 = *n_ptr.add(c >> 1);
                let nb23 = *n_ptr.add((c >> 1) + 1);

                let tw0 = (((ub0 & 0x1F) >= 12) as usize) << 4;
                let tw1 = (((ub1 & 0x1F) >= 12) as usize) << 4;
                let tw2 = (((ub2 & 0x1F) >= 12) as usize) << 4;
                let tw3 = (((ub3 & 0x1F) >= 12) as usize) << 4;

                let du = _mm_set_epi32(
                    std::ptr::read_unaligned(u_lut.add((ub3 & 0x3F) as usize)),
                    std::ptr::read_unaligned(u_lut.add((ub2 & 0x3F) as usize)),
                    std::ptr::read_unaligned(u_lut.add((ub1 & 0x3F) as usize)),
                    std::ptr::read_unaligned(u_lut.add((ub0 & 0x3F) as usize)),
                );
                let dt = _mm_set_epi32(
                    std::ptr::read_unaligned(t_lut.add(tw3 | ((nb23 >> 4) as usize))),
                    std::ptr::read_unaligned(t_lut.add(tw2 | ((nb23 & 0x0F) as usize))),
                    std::ptr::read_unaligned(t_lut.add(tw1 | ((nb01 >> 4) as usize))),
                    std::ptr::read_unaligned(t_lut.add(tw0 | ((nb01 & 0x0F) as usize))),
                );

                // Combine `(du << 1) + dt` in i16x16, scale by octave via vpmullw, dot with x16!
                let v16 = _mm256_add_epi16(
                    _mm256_slli_epi16(_mm256_cvtepi8_epi16(du), 1),
                    _mm256_cvtepi8_epi16(dt),
                );
                let om = _mm256_set_epi64x(
                    oct_mult_lut[(ub3 >> 6) as usize],
                    oct_mult_lut[(ub2 >> 6) as usize],
                    oct_mult_lut[(ub1 >> 6) as usize],
                    oct_mult_lut[(ub0 >> 6) as usize],
                );
                let w16 = _mm256_mullo_epi16(v16, om);
                let xv = _mm256_loadu_si256(x16.as_ptr().add(c * 4) as *const __m256i);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16, xv));
                c += 4;
            }
            sum64 += hsum_epi32_to_i64(acc);
            c0 = c_end;
        }

        for c in chunks4..chunks {
            let ub = *u_ptr.add(c);
            let nb = *n_ptr.add(c >> 1);
            let nib = if (c & 1) == 0 { nb & 0x0F } else { nb >> 4 };
            let tw = (((ub & 0x1F) >= 12) as usize) << 4;
            let du = LUTSM_UNIT_DECODE_I8[(ub & 0x3F) as usize];
            let dt = TAIL2_DECODE_I8[tw | (nib as usize)];
            let oct = (ub >> 6) as u32;
            for i in 0..4 {
                let w = (((du[i] as i32) << 1) + dt[i] as i32) << oct;
                sum64 += (w as i64) * (x16[4 * c + i] as i64);
            }
        }
        out_slice[r - r0] = sum64;
    }
}

/// Fast 2.00 B/chunk `T = 4` on-the-fly 512-byte L1-table decode + `vpmaddwd` AVX2 kernel.
#[cfg(target_arch = "x86_64")]
pub fn matvec_dq_t4_avx2(mat: &PackedT4RowMajorMatrix, x: &[i32], out: &mut [i64]) {
    matvec_dq_t4_avx2_par(mat, x, out, 1);
}

#[cfg(target_arch = "x86_64")]
pub fn matvec_dq_t4_avx2_par(
    mat: &PackedT4RowMajorMatrix,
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
            matvec_dq_t4_avx2_slice(mat, &x16, out, 0, mat.rows);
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
            let (out_chunk, rest) = rem.split_at_mut(r1 - r0);
            rem = rest;
            let x_ref = &x16;
            s.spawn(move || unsafe {
                matvec_dq_t4_avx2_slice(mat, x_ref, out_chunk, r0, r1);
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_dq_t4_avx2_slice(
    mat: &PackedT4RowMajorMatrix,
    x16: &[i16],
    out_slice: &mut [i64],
    r0: usize,
    r1: usize,
) {
    let u_lut = LUTSM_UNIT_DECODE_I8.as_ptr() as *const i32;
    let t_lut = TAIL2_DECODE_I8.as_ptr() as *const i32;
    let ti_lut = TAIL2_I_DECODE_I8.as_ptr() as *const i32;
    let oct_mult_lut: [i64; 4] = [
        0x0001_0001_0001_0001,
        0x0002_0002_0002_0002,
        0x0004_0004_0004_0004,
        0x0008_0008_0008_0008,
    ];
    let chunks = mat.chunks;
    let chunks4 = chunks & !3;
    const K_TILE: usize = 32; // 32 chunks * 4 * 160 * 32767 = 671M << 2.14B

    for r in r0..r1 {
        let u_ptr = mat.u_bytes.as_ptr().add(r * chunks);
        let t_ptr = mat.tail_bytes.as_ptr().add(r * chunks);
        let mut sum64 = 0i64;

        let mut c0 = 0usize;
        while c0 < chunks4 {
            let c_end = (c0 + K_TILE).min(chunks4);
            let mut acc = _mm256_setzero_si256();
            let mut c = c0;
            while c < c_end {
                let ub0 = *u_ptr.add(c);
                let ub1 = *u_ptr.add(c + 1);
                let ub2 = *u_ptr.add(c + 2);
                let ub3 = *u_ptr.add(c + 3);
                let tb0 = *t_ptr.add(c);
                let tb1 = *t_ptr.add(c + 1);
                let tb2 = *t_ptr.add(c + 2);
                let tb3 = *t_ptr.add(c + 3);

                let tw0 = (((ub0 & 0x1F) >= 12) as usize) << 4;
                let tw1 = (((ub1 & 0x1F) >= 12) as usize) << 4;
                let tw2 = (((ub2 & 0x1F) >= 12) as usize) << 4;
                let tw3 = (((ub3 & 0x1F) >= 12) as usize) << 4;

                let du = _mm_set_epi32(
                    std::ptr::read_unaligned(u_lut.add((ub3 & 0x3F) as usize)),
                    std::ptr::read_unaligned(u_lut.add((ub2 & 0x3F) as usize)),
                    std::ptr::read_unaligned(u_lut.add((ub1 & 0x3F) as usize)),
                    std::ptr::read_unaligned(u_lut.add((ub0 & 0x3F) as usize)),
                );
                let dhi = _mm_set_epi32(
                    std::ptr::read_unaligned(ti_lut.add(tw3 | ((tb3 >> 4) as usize))),
                    std::ptr::read_unaligned(ti_lut.add(tw2 | ((tb2 >> 4) as usize))),
                    std::ptr::read_unaligned(ti_lut.add(tw1 | ((tb1 >> 4) as usize))),
                    std::ptr::read_unaligned(ti_lut.add(tw0 | ((tb0 >> 4) as usize))),
                );
                let dlo = _mm_set_epi32(
                    std::ptr::read_unaligned(t_lut.add(tw3 | ((tb3 & 0x0F) as usize))),
                    std::ptr::read_unaligned(t_lut.add(tw2 | ((tb2 & 0x0F) as usize))),
                    std::ptr::read_unaligned(t_lut.add(tw1 | ((tb1 & 0x0F) as usize))),
                    std::ptr::read_unaligned(t_lut.add(tw0 | ((tb0 & 0x0F) as usize))),
                );

                // `(du << 2) + (dhi << 1) + dlo` in i16x16, multiply by octave, dot with x16!
                let v16 = _mm256_add_epi16(
                    _mm256_add_epi16(
                        _mm256_slli_epi16(_mm256_cvtepi8_epi16(du), 2),
                        _mm256_slli_epi16(_mm256_cvtepi8_epi16(dhi), 1),
                    ),
                    _mm256_cvtepi8_epi16(dlo),
                );
                let om = _mm256_set_epi64x(
                    oct_mult_lut[(ub3 >> 6) as usize],
                    oct_mult_lut[(ub2 >> 6) as usize],
                    oct_mult_lut[(ub1 >> 6) as usize],
                    oct_mult_lut[(ub0 >> 6) as usize],
                );
                let w16 = _mm256_mullo_epi16(v16, om);
                let xv = _mm256_loadu_si256(x16.as_ptr().add(c * 4) as *const __m256i);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(w16, xv));
                c += 4;
            }
            sum64 += hsum_epi32_to_i64(acc);
            c0 = c_end;
        }

        for c in chunks4..chunks {
            let ub = *u_ptr.add(c);
            let tb = *t_ptr.add(c);
            let tw = (((ub & 0x1F) >= 12) as usize) << 4;
            let du = LUTSM_UNIT_DECODE_I8[(ub & 0x3F) as usize];
            let dhi = TAIL2_I_DECODE_I8[tw | ((tb >> 4) as usize)];
            let dlo = TAIL2_DECODE_I8[tw | ((tb & 0x0F) as usize)];
            let oct = (ub >> 6) as u32;
            for i in 0..4 {
                let w = (((du[i] as i32) << 2) + ((dhi[i] as i32) << 1) + dlo[i] as i32) << oct;
                sum64 += (w as i64) * (x16[4 * c + i] as i64);
            }
        }
        out_slice[r - r0] = sum64;
    }
}

// ============================================================================
// Internal 3-Plane AVX2 Helpers
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn lookup_u24_3p(
    p: &PairChunkPlanes,
    ctrl0: __m256i,
    ctrl1: __m256i,
    s_pm1: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let b0 = _mm256_or_si256(
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_lo.as_ptr() as *const __m128i)), ctrl0),
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.u0_hi.as_ptr() as *const __m128i)), ctrl1),
    );
    let b1 = _mm256_or_si256(
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.u1_lo.as_ptr() as *const __m128i)), ctrl0),
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.u1_hi.as_ptr() as *const __m128i)), ctrl1),
    );
    let b2 = _mm256_or_si256(
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.u2_lo.as_ptr() as *const __m128i)), ctrl0),
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p.u2_hi.as_ptr() as *const __m128i)), ctrl1),
    );
    assemble_3p_signed(b0, b1, b2, s_pm1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn lookup_tail32_3p(
    p0_tw0: &[u8; 16],
    p0_tw1: &[u8; 16],
    p1_tw0: &[u8; 16],
    p1_tw1: &[u8; 16],
    p2_tw0: &[u8; 16],
    p2_tw1: &[u8; 16],
    nib: __m256i,
    tw_mask: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let b0 = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p0_tw0.as_ptr() as *const __m128i)), nib),
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p0_tw1.as_ptr() as *const __m128i)), nib),
        tw_mask,
    );
    let b1 = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p1_tw0.as_ptr() as *const __m128i)), nib),
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p1_tw1.as_ptr() as *const __m128i)), nib),
        tw_mask,
    );
    let b2 = _mm256_blendv_epi8(
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p2_tw0.as_ptr() as *const __m128i)), nib),
        _mm256_shuffle_epi8(_mm256_broadcastsi128_si256(_mm_loadu_si128(p2_tw1.as_ptr() as *const __m128i)), nib),
        tw_mask,
    );
    assemble_3p_unsigned(b0, b1, b2)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn assemble_3p_signed(
    b0: __m256i,
    b1: __m256i,
    b2: __m256i,
    s_pm1: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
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
unsafe fn assemble_3p_unsigned(
    b0: __m256i,
    b1: __m256i,
    b2: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let f = |p0: __m128i, p1: __m128i, p2: __m128i| -> __m256i {
        _mm256_or_si256(
            _mm256_or_si256(
                _mm256_cvtepu8_epi32(p0),
                _mm256_slli_epi32(_mm256_cvtepu8_epi32(p1), 8),
            ),
            _mm256_slli_epi32(_mm256_cvtepi8_epi32(p2), 16),
        )
    };
    let b0l = _mm256_castsi256_si128(b0);
    let b0h = _mm256_extracti128_si256(b0, 1);
    let b1l = _mm256_castsi256_si128(b1);
    let b1h = _mm256_extracti128_si256(b1, 1);
    let b2l = _mm256_castsi256_si128(b2);
    let b2h = _mm256_extracti128_si256(b2, 1);
    (
        f(b0l, b1l, b2l),
        f(_mm_srli_si128(b0l, 8), _mm_srli_si128(b1l, 8), _mm_srli_si128(b2l, 8)),
        f(b0h, b1h, b2h),
        f(_mm_srli_si128(b0h, 8), _mm_srli_si128(b1h, 8), _mm_srli_si128(b2h, 8)),
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn flush_acc32_to_i64(
    acc0: __m256i,
    acc1: __m256i,
    acc2: __m256i,
    acc3: __m256i,
    acc64: &mut [i64; 32],
) {
    let mut tmp = [0i32; 32];
    _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, acc0);
    _mm256_storeu_si256(tmp.as_mut_ptr().add(8) as *mut __m256i, acc1);
    _mm256_storeu_si256(tmp.as_mut_ptr().add(16) as *mut __m256i, acc2);
    _mm256_storeu_si256(tmp.as_mut_ptr().add(24) as *mut __m256i, acc3);
    for i in 0..32 {
        acc64[i] += tmp[i] as i64;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn hsum_epi32_to_i64(v: __m256i) -> i64 {
    let lo = _mm256_castsi256_si128(v);
    let hi = _mm256_extracti128_si256(v, 1);
    let sum64 = _mm256_add_epi64(_mm256_cvtepi32_epi64(lo), _mm256_cvtepi32_epi64(hi));
    let mut buf = [0i64; 4];
    _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, sum64);
    buf[0] + buf[1] + buf[2] + buf[3]
}

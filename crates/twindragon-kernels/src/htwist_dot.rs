// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! High-Throughput Bit-Exact `H-Twist` Integer-Dot (`sdot`) Kernels (`K ∈ {2, 3, 4, 5}`).
//!
//! Uses a 100% bit-packed, single-stream contiguous 256-weight (64-chunk) super-block layout:
//! - `K = 2` (`H2-Twist`): `72 B / 256 weights` (`64 B qs + 8 B tw`) = `2.25 bpw` (half of `Q4_K`!)
//! - `K = 3` (`H3-Twist`): `104 B / 256 weights` (`96 B qs + 8 B tw`) = `3.25 bpw` (`28%` smaller than `Q4_K`!)
//! - `K = 4` (`H4-Twist`): `136 B / 256 weights` (`128 B qs + 8 B tw`) = `4.25 bpw` (`6%` smaller than `Q4_K`!)
//! - `K = 5` (`H5-Twist`): `168 B / 256 weights` (`160 B qs + 8 B tw`) = `5.25 bpw` (`w ∈ [-62, +62] ⊂ i8`!)
//!
//! Algebraic & microarchitectural optimizations:
//! - **Direct unsigned `u` `sdot` for `|β̄*x| <= 127` (`A7`/`A6`)**:
//!   `dot(2u - c_max, v) = 2 * dot(u, v) - c_max * dot(1, v)`, eliminating `2u - c_max` unpacking
//!   and executing `u` straight through `vdotq_s32` across **4 independent accumulator chains**!
//! - **Full `A8` `w`-side twist (`|x| <= 127`)**:
//!   Since `w = β^t * q ∈ [-62, +62]^4 ⊂ i8` for ALL `K ∈ {2, 3, 4, 5}`, `vdotq_s32(acc, w, x)`
//!   handles full 8-bit activations in a single pass with zero overflow across 4 independent chains.
//! - **100% bit-exact `i64`** parity with `matvec_htwist_ref` and the 0-mul `HTwistBlockedMatrix`!

use std::cell::RefCell;

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
use twindragon_core::mul_beta_bar_i32;
use twindragon_core::{
    apply_rht_inverse_f64, decode_oct15_c2g_pair, decode_oct15_c3g_pair, HTwistSymbol, Quat2,
    F24_LUT, F600_LUT, K_BITS_C2G_O15, K_BITS_C3G_O15, K_BITS_F24, K_BITS_F600, OCT15_HEAD_T2_LUT,
    OCT15_HEAD_T3_LUT, OCT15_TAIL_T2_LUT, OCT15_TAIL_T3_LUT,
};

use crate::htwist::apply_rht_forward_f32;

#[derive(Default)]
struct DotScratch {
    x_work: Vec<f32>,
    x_t0: Vec<i8>,
    x_t1: Vec<i8>,
    x_scales: Vec<f32>,
    #[cfg(target_arch = "aarch64")]
    x_tw_lut: Vec<i8>,
}

thread_local! {
    static DOT_SCRATCH: RefCell<DotScratch> = RefCell::new(DotScratch::default());
}

/// Number of 4-weight chunks per super-block (64 chunks = 256 weights, matching `QK_K`).
pub const DOT_BLOCK_CHUNKS: usize = 64;
/// Number of weights per super-block (`256`).
pub const DOT_BLOCK_WEIGHTS: usize = DOT_BLOCK_CHUNKS * 4;

/// Row-major contiguous 256-weight super-block packed `H-Twist` matrix for `sdot` / GPU dot kernels.
///
/// Each 256-weight super-block stores `[qs (K * 32 bytes) | twist_u64 (8 bytes, little-endian)]`
/// contiguously in `data` (`block_stride = K * 32 + 8` = `72 / 104 / 136 / 168` bytes):
/// - `K = 4` (`128 B qs`): 8 groups of 32 weights (`16 B`), `low nib = w[0..16]`, `high nib = w[16..32]`.
/// - `K = 5` (`160 B qs`): `128 B` low-4-bit planes (as `K = 4`) + `32 B` high-1-bit planes (two `16 B` blocks of 128 weights).
/// - `K = 2` (`64 B qs`): 4 groups of 64 weights (`16 B`), 2-bit lanes `w[0..16], w[16..32], w[32..48], w[48..64]`.
/// - `K = 3` (`96 B qs`): `64 B` low-2-bit planes (as `K = 2`) + `32 B` high-1-bit planes (two `16 B` blocks of 128 weights).
#[derive(Clone)]
pub struct HTwistDotMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub num_blocks: usize,
    pub k_bits: u8,
    pub qs_bytes_per_block: usize,
    pub block_stride: usize,
    pub data: Vec<u8>,
}

#[inline]
fn symbol_to_u4(sym: HTwistSymbol) -> [u8; 4] {
    let mut acc = Quat2::ZERO;
    for k in 0..(sym.k_bits as usize) {
        acc = acc.add(HTwistSymbol::decode_nibble(sym.nibs[k]).shl(k as u32));
    }
    let max_odd = (1i32 << sym.k_bits) - 1;
    [
        ((acc.0[0] + max_odd) >> 1) as u8,
        ((acc.0[1] + max_odd) >> 1) as u8,
        ((acc.0[2] + max_odd) >> 1) as u8,
        ((acc.0[3] + max_odd) >> 1) as u8,
    ]
}

impl HTwistDotMatrix {
    /// Pack from canonical `HTwistSymbol` row-major slice (`rows * chunks`).
    pub fn from_symbols(symbols: &[HTwistSymbol], rows: usize, chunks: usize, k_bits: u8) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        assert!((1..=5).contains(&k_bits));
        let num_blocks = (chunks + DOT_BLOCK_CHUNKS - 1) / DOT_BLOCK_CHUNKS;
        let qs_bytes_per_block = (k_bits as usize) * 32;
        let block_stride = qs_bytes_per_block + 8;
        let mut data = vec![0u8; rows * num_blocks * block_stride];

        for r in 0..rows {
            let row_syms = &symbols[r * chunks..(r + 1) * chunks];
            for b in 0..num_blocks {
                let c_base = b * DOT_BLOCK_CHUNKS;
                let mut u_blk = [0u8; DOT_BLOCK_WEIGHTS];
                let mut tw_mask = 0u64;
                for c in 0..DOT_BLOCK_CHUNKS {
                    let gc = c_base + c;
                    if gc < chunks {
                        let sym = row_syms[gc];
                        debug_assert_eq!(sym.k_bits, k_bits);
                        if sym.twist != 0 {
                            tw_mask |= 1u64 << c;
                        }
                        let u4 = symbol_to_u4(sym);
                        u_blk[4 * c..4 * c + 4].copy_from_slice(&u4);
                    }
                }
                let blk_off = (r * num_blocks + b) * block_stride;
                let dst = &mut data[blk_off..blk_off + qs_bytes_per_block];
                match k_bits {
                    1 => {
                        for h in 0..2 {
                            let base = h * 128;
                            for i in 0..16 {
                                let mut byte = 0u8;
                                for p in 0..8 {
                                    byte |= (u_blk[base + p * 16 + i] & 1) << p;
                                }
                                dst[h * 16 + i] = byte;
                            }
                        }
                    }
                    2 => {
                        for g in 0..4 {
                            let base = g * 64;
                            for i in 0..16 {
                                dst[g * 16 + i] = (u_blk[base + i] & 3)
                                    | ((u_blk[base + 16 + i] & 3) << 2)
                                    | ((u_blk[base + 32 + i] & 3) << 4)
                                    | ((u_blk[base + 48 + i] & 3) << 6);
                            }
                        }
                    }
                    3 => {
                        for g in 0..4 {
                            let base = g * 64;
                            for i in 0..16 {
                                dst[g * 16 + i] = (u_blk[base + i] & 3)
                                    | ((u_blk[base + 16 + i] & 3) << 2)
                                    | ((u_blk[base + 32 + i] & 3) << 4)
                                    | ((u_blk[base + 48 + i] & 3) << 6);
                            }
                        }
                        for h in 0..2 {
                            let base = h * 128;
                            for i in 0..16 {
                                let mut byte = 0u8;
                                for p in 0..8 {
                                    byte |= ((u_blk[base + p * 16 + i] >> 2) & 1) << p;
                                }
                                dst[64 + h * 16 + i] = byte;
                            }
                        }
                    }
                    4 => {
                        for g in 0..8 {
                            let base = g * 32;
                            for i in 0..16 {
                                dst[g * 16 + i] =
                                    (u_blk[base + i] & 0x0F) | ((u_blk[base + 16 + i] & 0x0F) << 4);
                            }
                        }
                    }
                    5 => {
                        for g in 0..8 {
                            let base = g * 32;
                            for i in 0..16 {
                                dst[g * 16 + i] =
                                    (u_blk[base + i] & 0x0F) | ((u_blk[base + 16 + i] & 0x0F) << 4);
                            }
                        }
                        for h in 0..2 {
                            let base = h * 128;
                            for i in 0..16 {
                                let mut byte = 0u8;
                                for p in 0..8 {
                                    byte |= ((u_blk[base + p * 16 + i] >> 4) & 1) << p;
                                }
                                dst[128 + h * 16 + i] = byte;
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                data[blk_off + qs_bytes_per_block..blk_off + block_stride]
                    .copy_from_slice(&tw_mask.to_le_bytes());
            }
        }

        Self {
            rows,
            chunks,
            num_blocks,
            k_bits,
            qs_bytes_per_block,
            block_stride,
            data,
        }
    }

    /// Pack a `Twindragon-24` (`k_bits = 24`, 6 bits / 4w = `48 B / 256w`) or
    /// `Twindragon-600` (`k_bits = 60`, 8 bits / 4w = `64 B / 256w`) matrix from row-major
    /// chunk indices (`rows * chunks`, each in `0..64` for F24 or `0..256` for F600).
    pub fn from_polytope_indices(indices: &[u8], rows: usize, chunks: usize, k_bits: u8) -> Self {
        assert_eq!(indices.len(), rows * chunks);
        assert!(k_bits == K_BITS_F24 || k_bits == K_BITS_F600);
        let num_blocks = (chunks + DOT_BLOCK_CHUNKS - 1) / DOT_BLOCK_CHUNKS;
        let block_stride = if k_bits == K_BITS_F24 { 48 } else { 64 };
        let qs_bytes_per_block = block_stride;
        let mut data = vec![0u8; rows * num_blocks * block_stride];

        for r in 0..rows {
            let row_idx = &indices[r * chunks..(r + 1) * chunks];
            for b in 0..num_blocks {
                let c_base = b * DOT_BLOCK_CHUNKS;
                let blk_off = (r * num_blocks + b) * block_stride;
                let dst = &mut data[blk_off..blk_off + block_stride];
                if k_bits == K_BITS_F24 {
                    for g in 0..16 {
                        let c0 = c_base + g * 4;
                        let i0 = if c0 < chunks { (row_idx[c0] & 63) as u32 } else { 0 };
                        let i1 = if c0 + 1 < chunks { (row_idx[c0 + 1] & 63) as u32 } else { 0 };
                        let i2 = if c0 + 2 < chunks { (row_idx[c0 + 2] & 63) as u32 } else { 0 };
                        let i3 = if c0 + 3 < chunks { (row_idx[c0 + 3] & 63) as u32 } else { 0 };
                        let packed = i0 | (i1 << 6) | (i2 << 12) | (i3 << 18);
                        dst[g * 3] = (packed & 0xFF) as u8;
                        dst[g * 3 + 1] = ((packed >> 8) & 0xFF) as u8;
                        dst[g * 3 + 2] = ((packed >> 16) & 0xFF) as u8;
                    }
                } else {
                    for c in 0..DOT_BLOCK_CHUNKS {
                        let gc = c_base + c;
                        if gc < chunks {
                            dst[c] = row_idx[gc];
                        }
                    }
                }
            }
        }
        Self {
            rows,
            chunks,
            num_blocks,
            k_bits,
            qs_bytes_per_block,
            block_stride,
            data,
        }
    }

    /// Pack a `Td-C2g-O15` (`k_bits = 102`, 20 bits / 8w = `80 B / 256w`, `2.625 bpw` w/ G128) or
    /// `Td-C3g-O15` (`k_bits = 103`, 24 bits / 8w = `96 B / 256w`, `3.125 bpw` w/ G128) matrix
    /// from row-major `E8`-glued pair words (`rows * (chunks / 2)`).
    pub fn from_oct15_glued_pairs(pairs: &[u32], rows: usize, chunks: usize, k_bits: u8) -> Self {
        assert_eq!(chunks % 2, 0);
        let pairs_per_row = chunks / 2;
        assert_eq!(pairs.len(), rows * pairs_per_row);
        assert!(k_bits == K_BITS_C2G_O15 || k_bits == K_BITS_C3G_O15);
        let num_blocks = (chunks + DOT_BLOCK_CHUNKS - 1) / DOT_BLOCK_CHUNKS;
        let block_stride = if k_bits == K_BITS_C2G_O15 { 80 } else { 96 };
        let qs_bytes_per_block = block_stride;
        let mut data = vec![0u8; rows * num_blocks * block_stride];
        // Default zero pair: h0 = 120, h1 = 120, tails = 0
        let zero_pair: u32 = 120u32 | (120u32 << 7);

        for r in 0..rows {
            let row_p = &pairs[r * pairs_per_row..(r + 1) * pairs_per_row];
            for b in 0..num_blocks {
                let p_base = b * (DOT_BLOCK_CHUNKS / 2);
                let blk_off = (r * num_blocks + b) * block_stride;
                let dst = &mut data[blk_off..blk_off + block_stride];
                if k_bits == K_BITS_C2G_O15 {
                    for g in 0..8usize {
                        let gp = p_base + g * 4;
                        let p0 = if gp < pairs_per_row { row_p[gp] & 0xFFFFF } else { zero_pair };
                        let p1 = if gp + 1 < pairs_per_row { row_p[gp + 1] & 0xFFFFF } else { zero_pair };
                        let p2 = if gp + 2 < pairs_per_row { row_p[gp + 2] & 0xFFFFF } else { zero_pair };
                        let p3 = if gp + 3 < pairs_per_row { row_p[gp + 3] & 0xFFFFF } else { zero_pair };
                        let lo64 = (p0 as u64)
                            | ((p1 as u64) << 20)
                            | ((p2 as u64) << 40)
                            | ((p3 as u64) << 60);
                        let off = g * 10;
                        dst[off..off + 8].copy_from_slice(&lo64.to_le_bytes());
                        dst[off + 8] = ((p3 >> 4) & 0xFF) as u8;
                        dst[off + 9] = ((p3 >> 12) & 0xFF) as u8;
                    }
                } else {
                    for m in 0..32usize {
                        let gp = p_base + m;
                        let p = if gp < pairs_per_row { row_p[gp] & 0xFFFFFF } else { zero_pair };
                        let off = m * 3;
                        dst[off] = (p & 0xFF) as u8;
                        dst[off + 1] = ((p >> 8) & 0xFF) as u8;
                        dst[off + 2] = ((p >> 16) & 0xFF) as u8;
                    }
                }
            }
        }
        Self {
            rows,
            chunks,
            num_blocks,
            k_bits,
            qs_bytes_per_block,
            block_stride,
            data,
        }
    }

    /// Total packed weight storage in bytes (`qs + twists`).
    pub fn byte_size(&self) -> usize {
        self.data.len()
    }

    /// True bits per weight.
    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_size() * 8) as f64 / ((self.rows * self.chunks * 4) as f64)
    }
}

/// Decode one 256-weight super-block to exact `i8` weights `w = β^t * (2*u - max_odd) ∈ [-62, 62]`,
/// or `F24_LUT` (`k_bits = 24`) / `F600_LUT` (`k_bits = 60`).
#[inline]
fn unpack_htwist_u_block(qs: &[u8], k_bits: u8, u: &mut [u8; DOT_BLOCK_WEIGHTS]) {
    match k_bits {
        1 => {
            for h in 0..2 {
                let base = h * 128;
                for i in 0..16 {
                    let b = qs[h * 16 + i];
                    for p in 0..8 {
                        u[base + p * 16 + i] = (b >> p) & 1;
                    }
                }
            }
        }
        2 => {
            for g in 0..4 {
                let base = g * 64;
                for i in 0..16 {
                    let b = qs[g * 16 + i];
                    u[base + i] = b & 3;
                    u[base + 16 + i] = (b >> 2) & 3;
                    u[base + 32 + i] = (b >> 4) & 3;
                    u[base + 48 + i] = b >> 6;
                }
            }
        }
        3 => {
            for g in 0..4 {
                let base = g * 64;
                for i in 0..16 {
                    let b = qs[g * 16 + i];
                    u[base + i] = b & 3;
                    u[base + 16 + i] = (b >> 2) & 3;
                    u[base + 32 + i] = (b >> 4) & 3;
                    u[base + 48 + i] = b >> 6;
                }
            }
            for h in 0..2 {
                let base = h * 128;
                for i in 0..16 {
                    let b = qs[64 + h * 16 + i];
                    for p in 0..8 {
                        u[base + p * 16 + i] |= ((b >> p) & 1) << 2;
                    }
                }
            }
        }
        4 => {
            for g in 0..8 {
                let base = g * 32;
                for i in 0..16 {
                    let b = qs[g * 16 + i];
                    u[base + i] = b & 0x0F;
                    u[base + 16 + i] = b >> 4;
                }
            }
        }
        5 => {
            for g in 0..8 {
                let base = g * 32;
                for i in 0..16 {
                    let b = qs[g * 16 + i];
                    u[base + i] = b & 0x0F;
                    u[base + 16 + i] = b >> 4;
                }
            }
            for h in 0..2 {
                let base = h * 128;
                for i in 0..16 {
                    let b = qs[128 + h * 16 + i];
                    for p in 0..8 {
                        u[base + p * 16 + i] |= ((b >> p) & 1) << 4;
                    }
                }
            }
        }
        _ => unreachable!(),
    }
}

fn decode_block_i8(blk: &[u8], qs_bytes: usize, k_bits: u8, out_w: &mut [i8; DOT_BLOCK_WEIGHTS]) {
    if k_bits == K_BITS_F24 {
        for g in 0..16 {
            let p = (blk[g * 3] as u32)
                | ((blk[g * 3 + 1] as u32) << 8)
                | ((blk[g * 3 + 2] as u32) << 16);
            for k in 0..4 {
                let idx = ((p >> (k * 6)) & 63) as usize;
                let w = F24_LUT[idx];
                let base = (g * 4 + k) * 4;
                out_w[base] = w[0];
                out_w[base + 1] = w[1];
                out_w[base + 2] = w[2];
                out_w[base + 3] = w[3];
            }
        }
        return;
    }
    if k_bits == K_BITS_F600 {
        for c in 0..DOT_BLOCK_CHUNKS {
            let w = F600_LUT[blk[c] as usize];
            let base = c * 4;
            out_w[base] = w[0];
            out_w[base + 1] = w[1];
            out_w[base + 2] = w[2];
            out_w[base + 3] = w[3];
        }
        return;
    }
    if k_bits == K_BITS_C2G_O15 {
        for g in 0..8usize {
            let off = g * 10;
            let lo64 = u64::from_le_bytes([
                blk[off], blk[off + 1], blk[off + 2], blk[off + 3],
                blk[off + 4], blk[off + 5], blk[off + 6], blk[off + 7],
            ]);
            let hi16 = u16::from_le_bytes([blk[off + 8], blk[off + 9]]) as u32;
            let ps = [
                (lo64 & 0xFFFFF) as u32,
                ((lo64 >> 20) & 0xFFFFF) as u32,
                ((lo64 >> 40) & 0xFFFFF) as u32,
                ((lo64 >> 60) as u32) | (hi16 << 4),
            ];
            for k in 0..4usize {
                let (w0, w1) = decode_oct15_c2g_pair(ps[k]);
                let base = (g * 8 + k * 2) * 4;
                out_w[base..base + 4].copy_from_slice(&w0);
                out_w[base + 4..base + 8].copy_from_slice(&w1);
            }
        }
        return;
    }
    if k_bits == K_BITS_C3G_O15 {
        for m in 0..32usize {
            let off = m * 3;
            let p = (blk[off] as u32) | ((blk[off + 1] as u32) << 8) | ((blk[off + 2] as u32) << 16);
            let (w0, w1) = decode_oct15_c3g_pair(p);
            let base = m * 8;
            out_w[base..base + 4].copy_from_slice(&w0);
            out_w[base + 4..base + 8].copy_from_slice(&w1);
        }
        return;
    }
    let qs = &blk[..qs_bytes];
    let tw = u64::from_le_bytes(blk[qs_bytes..qs_bytes + 8].try_into().unwrap());
    let mut u = [0u8; DOT_BLOCK_WEIGHTS];
    unpack_htwist_u_block(qs, k_bits, &mut u);

    let max_odd = (1i8 << k_bits) - 1;
    for c in 0..DOT_BLOCK_CHUNKS {
        let q0 = ((u[4 * c] as i8) << 1) - max_odd;
        let q1 = ((u[4 * c + 1] as i8) << 1) - max_odd;
        let q2 = ((u[4 * c + 2] as i8) << 1) - max_odd;
        let q3 = ((u[4 * c + 3] as i8) << 1) - max_odd;
        if ((tw >> c) & 1) != 0 {
            out_w[4 * c] = -q0 + q1;
            out_w[4 * c + 1] = -q0 - q1;
            out_w[4 * c + 2] = -q2 + q3;
            out_w[4 * c + 3] = -q2 - q3;
        } else {
            out_w[4 * c] = q0;
            out_w[4 * c + 1] = q1;
            out_w[4 * c + 2] = q2;
            out_w[4 * c + 3] = q3;
        }
    }
}

#[allow(dead_code)]
fn worker_grouped_polytope_matmat(
    layer: &HTwistGroupedDotMatrix,
    x_t0_batch: &[&[i8]],
    x_sc_batch: &[&[f32]],
    out_batch: &mut [f32],
    r0: usize,
    r1: usize,
) {
    let mat = &layer.mat;
    let nb = mat.num_blocks;
    let ng = layer.num_groups;
    let group_elems = layer.group_chunks * 4;
    let groups_per_block = DOT_BLOCK_WEIGHTS / group_elems;
    let b_len = x_t0_batch.len();
    let mut w_blk = [0i8; DOT_BLOCK_WEIGHTS];
    for r in r0..r1 {
        let dst = (r - r0) * b_len;
        for t in 0..b_len {
            out_batch[dst + t] = 0.0;
        }
        for b in 0..nb {
            let off = (r * nb + b) * mat.block_stride;
            decode_block_i8(
                &mat.data[off..off + mat.block_stride],
                mat.qs_bytes_per_block,
                mat.k_bits,
                &mut w_blk,
            );
            for h in 0..groups_per_block {
                let g_idx = b * groups_per_block + h;
                if g_idx >= ng {
                    break;
                }
                let w_sc = layer.group_scales[r * ng + g_idx];
                let base = b * DOT_BLOCK_WEIGHTS + h * group_elems;
                let w_grp = &w_blk[h * group_elems..(h + 1) * group_elems];
                for t in 0..b_len {
                    let x_grp = &x_t0_batch[t][base..base + group_elems];
                    let mut acc = 0i32;
                    for i in 0..group_elems {
                        acc += (w_grp[i] as i32) * (x_grp[i] as i32);
                    }
                    out_batch[dst + t] += (acc as f32) * w_sc * x_sc_batch[t][g_idx];
                }
            }
        }
    }
}

/// Portable bit-exact scalar `H-Twist` dot matvec (multi-threaded).
pub fn matvec_htwist_dot_scalar_par(
    mat: &HTwistDotMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);

    let padded_cols = mat.num_blocks * DOT_BLOCK_WEIGHTS;
    let mut x_pad = vec![0i32; padded_cols];
    x_pad[..x.len()].copy_from_slice(x);

    let threads = num_threads.max(1).min(mat.rows.max(1));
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
            let x_ref = &x_pad;
            s.spawn(move || {
                let mut w_blk = [0i8; DOT_BLOCK_WEIGHTS];
                for r in r0..r1 {
                    let mut acc = 0i64;
                    for b in 0..mat.num_blocks {
                        let off = (r * mat.num_blocks + b) * mat.block_stride;
                        let blk = &mat.data[off..off + mat.block_stride];
                        decode_block_i8(blk, mat.qs_bytes_per_block, mat.k_bits, &mut w_blk);
                        let xb = &x_ref[b * DOT_BLOCK_WEIGHTS..(b + 1) * DOT_BLOCK_WEIGHTS];
                        let mut blk_acc = 0i64;
                        for i in 0..DOT_BLOCK_WEIGHTS {
                            blk_acc += (w_blk[i] as i64) * (xb[i] as i64);
                        }
                        acc += blk_acc;
                    }
                    out_chunk[r - r0] = acc;
                }
            });
        }
    });
}

const fn build_f24_planar_i8(axis: usize) -> [i8; 64] {
    let mut out = [0i8; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = F24_LUT[i][axis];
        i += 1;
    }
    out
}

const fn build_f24_planar_bias2_u8(axis: usize) -> [u8; 64] {
    let mut out = [0u8; 64];
    let mut i = 0;
    while i < 64 {
        out[i] = (F24_LUT[i][axis] as i16 + 2) as u8;
        i += 1;
    }
    out
}

const fn build_f24_lut_u32() -> [u32; 64] {
    let mut out = [0u32; 64];
    let mut i = 0;
    while i < 64 {
        let v = F24_LUT[i];
        out[i] = u32::from_le_bytes([v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8]);
        i += 1;
    }
    out
}

const fn build_f24_lut_u32_bias2() -> [u32; 64] {
    let mut out = [0u32; 64];
    let mut i = 0;
    while i < 64 {
        let v = F24_LUT[i];
        out[i] = u32::from_le_bytes([
            (v[0] as i16 + 2) as u8,
            (v[1] as i16 + 2) as u8,
            (v[2] as i16 + 2) as u8,
            (v[3] as i16 + 2) as u8,
        ]);
        i += 1;
    }
    out
}

const fn build_f600_lut_u32() -> [u32; 256] {
    let mut out = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let v = F600_LUT[i];
        out[i] = u32::from_le_bytes([v[0] as u8, v[1] as u8, v[2] as u8, v[3] as u8]);
        i += 1;
    }
    out
}

const fn build_f600_lut_u32_bias30() -> [u32; 256] {
    let mut out = [0u32; 256];
    let mut i = 0;
    while i < 256 {
        let v = F600_LUT[i];
        out[i] = u32::from_le_bytes([
            (v[0] as i16 + 30) as u8,
            (v[1] as i16 + 30) as u8,
            (v[2] as i16 + 30) as u8,
            (v[3] as i16 + 30) as u8,
        ]);
        i += 1;
    }
    out
}

#[allow(dead_code)]
static F24_PLANAR_W0: [i8; 64] = build_f24_planar_i8(0);
#[allow(dead_code)]
static F24_PLANAR_W1: [i8; 64] = build_f24_planar_i8(1);
#[allow(dead_code)]
static F24_PLANAR_W2: [i8; 64] = build_f24_planar_i8(2);
#[allow(dead_code)]
static F24_PLANAR_W3: [i8; 64] = build_f24_planar_i8(3);
#[allow(dead_code)]
static F24_PLANAR_BIAS2_W0: [u8; 64] = build_f24_planar_bias2_u8(0);
#[allow(dead_code)]
static F24_PLANAR_BIAS2_W1: [u8; 64] = build_f24_planar_bias2_u8(1);
#[allow(dead_code)]
static F24_PLANAR_BIAS2_W2: [u8; 64] = build_f24_planar_bias2_u8(2);
#[allow(dead_code)]
static F24_PLANAR_BIAS2_W3: [u8; 64] = build_f24_planar_bias2_u8(3);
#[allow(dead_code)]
static F24_LUT_U32: [u32; 64] = build_f24_lut_u32();
#[allow(dead_code)]
static F24_LUT_U32_BIAS2: [u32; 64] = build_f24_lut_u32_bias2();
#[allow(dead_code)]
static F600_LUT_U32: [u32; 256] = build_f600_lut_u32();
#[allow(dead_code)]
static F600_LUT_U32_BIAS30: [u32; 256] = build_f600_lut_u32_bias30();

const fn build_oct15_full_t2_u32() -> [u32; 2048] {
    let mut out = [0u32; 2048];
    let mut h = 0usize;
    while h < 128 {
        let slot = (h * 171) >> 12;
        let a = OCT15_HEAD_T2_LUT[h];
        let mut t = 0usize;
        while t < 16 {
            let b = OCT15_TAIL_T2_LUT[(slot << 4) | t];
            let w0 = a[0] as i16 + b[0] as i16;
            let w1 = a[1] as i16 + b[1] as i16;
            let w2 = a[2] as i16 + b[2] as i16;
            let w3 = a[3] as i16 + b[3] as i16;
            assert!(w0 >= -40 && w0 <= 40 && w1 >= -40 && w1 <= 40 && w2 >= -40 && w2 <= 40 && w3 >= -40 && w3 <= 40);
            out[(h << 4) | t] = u32::from_le_bytes([
                (w0 as i8) as u8,
                (w1 as i8) as u8,
                (w2 as i8) as u8,
                (w3 as i8) as u8,
            ]);
            t += 1;
        }
        h += 1;
    }
    out
}

const fn build_oct15_full_t3_u32() -> [u32; 8192] {
    let mut out = [0u32; 8192];
    let mut h = 0usize;
    while h < 128 {
        let slot = (h * 171) >> 12;
        let a = OCT15_HEAD_T3_LUT[h];
        let mut t = 0usize;
        while t < 64 {
            let b = OCT15_TAIL_T3_LUT[(slot << 6) | t];
            let w0 = a[0] as i16 + b[0] as i16;
            let w1 = a[1] as i16 + b[1] as i16;
            let w2 = a[2] as i16 + b[2] as i16;
            let w3 = a[3] as i16 + b[3] as i16;
            assert!(w0 >= -88 && w0 <= 88 && w1 >= -88 && w1 <= 88 && w2 >= -88 && w2 <= 88 && w3 >= -88 && w3 <= 88);
            out[(h << 6) | t] = u32::from_le_bytes([
                (w0 as i8) as u8,
                (w1 as i8) as u8,
                (w2 as i8) as u8,
                (w3 as i8) as u8,
            ]);
            t += 1;
        }
        h += 1;
    }
    out
}

/// Single-lookup L1-resident (`8 KB`) `Oct1.5` `Td-C2g-O15` table: indexed by `((h & 0x7F) << 4) | t`.
/// Entries for `h >= 120` are all zero. Every coordinate satisfies `|w| <= 40`.
#[allow(dead_code)]
static OCT15_FULL_T2_U32: [u32; 2048] = build_oct15_full_t2_u32();

/// Single-lookup L1-resident (`32 KB`) `Oct1.5` `Td-C3g-O15` table: indexed by `((h & 0x7F) << 6) | t`.
/// Entries for `h >= 120` are all zero. Every coordinate satisfies `|w| <= 88`.
#[allow(dead_code)]
static OCT15_FULL_T3_U32: [u32; 8192] = build_oct15_full_t3_u32();

#[cfg(target_arch = "aarch64")]
mod neon_dot {
    use super::*;
    use std::arch::aarch64::*;

    const CHUNK_MASK_LO: [u8; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8];
    const CHUNK_MASK_HI: [u8; 16] = [16, 16, 16, 16, 32, 32, 32, 32, 64, 64, 64, 64, 128, 128, 128, 128];
    const Q_LUT_K1: [i8; 16] = [-1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const Q_LUT_K2: [i8; 16] = [-3, -1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const Q_LUT_K3: [i8; 16] = [-7, -5, -3, -1, 1, 3, 5, 7, 0, 0, 0, 0, 0, 0, 0, 0];
    const Q_LUT_K4: [i8; 16] = [-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15];

    /// Fast `x`-side twist `sdot` for 32 weights (`|β̄*x| <= 127`) from already-unpacked `q0, q1`.
    macro_rules! dot32_q_xside_from_q {
        ($acc_a:expr, $acc_b:expr, $q0:expr, $q1:expr,
         $tw_lane:expr, $xt0:expr, $xt1:expr, $off:expr, $cm0:expr, $cm1:expr) => {{
            let m0 = vtstq_u8($tw_lane, $cm0);
            let m1 = vtstq_u8($tw_lane, $cm1);
            let xv0 = vbslq_s8(m0, vld1q_s8($xt1.add($off)), vld1q_s8($xt0.add($off)));
            let xv1 = vbslq_s8(m1, vld1q_s8($xt1.add($off + 16)), vld1q_s8($xt0.add($off + 16)));
            $acc_a = vdotq_s32($acc_a, $q0, xv0);
            $acc_b = vdotq_s32($acc_b, $q1, xv1);
        }};
    }

    /// Full `A8` (`|x| <= 127`) `w`-side twist `sdot` for 32 weights from already-unpacked `q0, q1`.
    macro_rules! dot32_wside_from_q {
        ($acc_a:expr, $acc_b:expr, $q0:expr, $q1:expr,
         $tw_lane:expr, $xt0:expr, $off:expr, $cm0:expr, $cm1:expr) => {{
            let ev = vuzp1q_s8($q0, $q1);
            let od = vuzp2q_s8($q0, $q1);
            let w_ev = vsubq_s8(od, ev);
            let w_od = vnegq_s8(vaddq_s8(ev, od));
            let wt0 = vzip1q_s8(w_ev, w_od);
            let wt1 = vzip2q_s8(w_ev, w_od);
            let m0 = vtstq_u8($tw_lane, $cm0);
            let m1 = vtstq_u8($tw_lane, $cm1);
            let w0 = vbslq_s8(m0, wt0, $q0);
            let w1 = vbslq_s8(m1, wt1, $q1);
            $acc_a = vdotq_s32($acc_a, w0, vld1q_s8($xt0.add($off)));
            $acc_b = vdotq_s32($acc_b, w1, vld1q_s8($xt0.add($off + 16)));
        }};
    }

    /// Fast `x`-side twist `sdot` for 32 weights (`|β̄*x| <= 127`):
    /// Uses 1-cycle `vqtbl1q_s8(q_lut, u)` + pure-SIMD `vdupq_lane_u8` + `vbslq_s8` + `vdotq_s32`!
    /// Exact same `sdot` count as `llama.cpp Q4_K` (16 `sdot`s / 256 weights), ZERO `sum` overhead!
    macro_rules! dot32_q_xside {
        ($acc_a:expr, $acc_b:expr, $u0:expr, $u1:expr, $q_lut:expr,
         $tw_lane:expr, $xt0:expr, $xt1:expr, $off:expr, $cm0:expr, $cm1:expr) => {{
            let q0 = vqtbl1q_s8($q_lut, $u0);
            let q1 = vqtbl1q_s8($q_lut, $u1);
            dot32_q_xside_from_q!($acc_a, $acc_b, q0, q1, $tw_lane, $xt0, $xt1, $off, $cm0, $cm1);
        }};
    }

    /// Full `A8` (`|x| <= 127`) `w`-side twist `sdot` for 32 weights across two independent accumulators.
    macro_rules! dot32_wside {
        ($acc_a:expr, $acc_b:expr, $u0:expr, $u1:expr, $q_lut:expr,
         $tw_lane:expr, $xt0:expr, $off:expr, $cm0:expr, $cm1:expr) => {{
            let q0 = vqtbl1q_s8($q_lut, $u0);
            let q1 = vqtbl1q_s8($q_lut, $u1);
            dot32_wside_from_q!($acc_a, $acc_b, q0, q1, $tw_lane, $xt0, $off, $cm0, $cm1);
        }};
    }

    /// `K = 5` `x`-side twist `sdot`: `q = 2*u - 31 ∈ [-31, +31]` in 2 NEON instructions.
    macro_rules! dot32_k5_xside {
        ($acc_a:expr, $acc_b:expr, $u0:expr, $u1:expr, $c31:expr,
         $tw_lane:expr, $xt0:expr, $xt1:expr, $off:expr, $cm0:expr, $cm1:expr) => {{
            let q0 = vsubq_s8(vshlq_n_s8::<1>(vreinterpretq_s8_u8($u0)), $c31);
            let q1 = vsubq_s8(vshlq_n_s8::<1>(vreinterpretq_s8_u8($u1)), $c31);
            dot32_q_xside_from_q!($acc_a, $acc_b, q0, q1, $tw_lane, $xt0, $xt1, $off, $cm0, $cm1);
        }};
    }

    /// `K = 5` full `A8` `w`-side twist `sdot`: `w = β^t * (2*u - 31) ∈ [-62, +62] ⊂ i8`.
    macro_rules! dot32_k5_wside {
        ($acc_a:expr, $acc_b:expr, $u0:expr, $u1:expr, $c31:expr,
         $tw_lane:expr, $xt0:expr, $off:expr, $cm0:expr, $cm1:expr) => {{
            let q0 = vsubq_s8(vshlq_n_s8::<1>(vreinterpretq_s8_u8($u0)), $c31);
            let q1 = vsubq_s8(vshlq_n_s8::<1>(vreinterpretq_s8_u8($u1)), $c31);
            dot32_wside_from_q!($acc_a, $acc_b, q0, q1, $tw_lane, $xt0, $off, $cm0, $cm1);
        }};
    }

    /// High-throughput 4-accumulator `sdot` worker (single contiguous stream per row, zero GP->NEON transfers!).
    #[target_feature(enable = "dotprod")]
    pub unsafe fn worker_sdot<const K: u8, const XSIDE: bool>(
        mat: &HTwistDotMatrix,
        x_t0: &[i8],
        x_t1: &[i8],
        out_slice: &mut [i64],
        r0: usize,
        r1: usize,
    ) {
        let mask0f = vdupq_n_u8(0x0F);
        let mask03 = vdupq_n_u8(0x03);
        let mask04 = vdupq_n_u8(0x04);
        let mask10 = vdupq_n_u8(0x10);
        let c31 = vdupq_n_s8(31);
        let q_lut = match K {
            1 => vld1q_s8(Q_LUT_K1.as_ptr()),
            2 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };
        let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
        let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());

        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let mut total_acc = 0i64;

            let mut b = 0usize;
            while b < nb {
                let b_end = (b + 64).min(nb);
                let mut a0 = vdupq_n_s32(0);
                let mut a1 = vdupq_n_s32(0);
                let mut a2 = vdupq_n_s32(0);
                let mut a3 = vdupq_n_s32(0);

                while b < b_end {
                    let blk_ptr = row_ptr.add(b * stride);
                    // Load all 8 twist bytes directly into NEON (ZERO GP->SIMD transfers!)
                    let tw8 = vld1_u8(blk_ptr.add(q_bytes));
                    let xt0 = x_t0.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                    let xt1 = if XSIDE { x_t1.as_ptr().add(b * DOT_BLOCK_WEIGHTS) } else { xt0 };

                    macro_rules! k2_group {
                        ($g:expr, $l0:expr, $l1:expr) => {{
                            let raw = vld1q_u8(blk_ptr.add($g * 16));
                            let u0 = vandq_u8(raw, mask03);
                            let u1 = vandq_u8(vshrq_n_u8::<2>(raw), mask03);
                            let u2 = vandq_u8(vshrq_n_u8::<4>(raw), mask03);
                            let u3 = vshrq_n_u8::<6>(raw);
                            let off = $g * 64;
                            let tw_a = vdupq_lane_u8::<$l0>(tw8);
                            let tw_b = vdupq_lane_u8::<$l1>(tw8);
                            if XSIDE {
                                dot32_q_xside!(a0, a1, u0, u1, q_lut, tw_a, xt0, xt1, off, cm0, cm1);
                                dot32_q_xside!(a2, a3, u2, u3, q_lut, tw_b, xt0, xt1, off + 32, cm0, cm1);
                            } else {
                                dot32_wside!(a0, a1, u0, u1, q_lut, tw_a, xt0, off, cm0, cm1);
                                dot32_wside!(a2, a3, u2, u3, q_lut, tw_b, xt0, off + 32, cm0, cm1);
                            }
                        }};
                    }

                    macro_rules! k4_pair {
                        ($g:expr, $l0:expr, $l1:expr) => {{
                            let raw0 = vld1q_u8(blk_ptr.add($g * 16));
                            let raw1 = vld1q_u8(blk_ptr.add(($g + 1) * 16));
                            let u0 = vandq_u8(raw0, mask0f);
                            let u1 = vshrq_n_u8::<4>(raw0);
                            let u2 = vandq_u8(raw1, mask0f);
                            let u3 = vshrq_n_u8::<4>(raw1);
                            let off = $g * 32;
                            let tw_a = vdupq_lane_u8::<$l0>(tw8);
                            let tw_b = vdupq_lane_u8::<$l1>(tw8);
                            if XSIDE {
                                dot32_q_xside!(a0, a1, u0, u1, q_lut, tw_a, xt0, xt1, off, cm0, cm1);
                                dot32_q_xside!(a2, a3, u2, u3, q_lut, tw_b, xt0, xt1, off + 32, cm0, cm1);
                            } else {
                                dot32_wside!(a0, a1, u0, u1, q_lut, tw_a, xt0, off, cm0, cm1);
                                dot32_wside!(a2, a3, u2, u3, q_lut, tw_b, xt0, off + 32, cm0, cm1);
                            }
                        }};
                    }

                    match K {
                        1 => {
                            let mask01 = vdupq_n_u8(0x01);
                            let tw_lanes = [
                                vdupq_lane_u8::<0>(tw8),
                                vdupq_lane_u8::<1>(tw8),
                                vdupq_lane_u8::<2>(tw8),
                                vdupq_lane_u8::<3>(tw8),
                                vdupq_lane_u8::<4>(tw8),
                                vdupq_lane_u8::<5>(tw8),
                                vdupq_lane_u8::<6>(tw8),
                                vdupq_lane_u8::<7>(tw8),
                            ];
                            for h in 0..2usize {
                                let qh = vld1q_u8(blk_ptr.add(h * 16));
                                let u0 = vandq_u8(qh, mask01);
                                let u1 = vandq_u8(vshrq_n_u8::<1>(qh), mask01);
                                let u2 = vandq_u8(vshrq_n_u8::<2>(qh), mask01);
                                let u3 = vandq_u8(vshrq_n_u8::<3>(qh), mask01);
                                let u4 = vandq_u8(vshrq_n_u8::<4>(qh), mask01);
                                let u5 = vandq_u8(vshrq_n_u8::<5>(qh), mask01);
                                let u6 = vandq_u8(vshrq_n_u8::<6>(qh), mask01);
                                let u7 = vshrq_n_u8::<7>(qh);
                                let off = h * 128;
                                if XSIDE {
                                    dot32_q_xside!(a0, a1, u0, u1, q_lut, tw_lanes[h * 4], xt0, xt1, off, cm0, cm1);
                                    dot32_q_xside!(a2, a3, u2, u3, q_lut, tw_lanes[h * 4 + 1], xt0, xt1, off + 32, cm0, cm1);
                                    dot32_q_xside!(a0, a1, u4, u5, q_lut, tw_lanes[h * 4 + 2], xt0, xt1, off + 64, cm0, cm1);
                                    dot32_q_xside!(a2, a3, u6, u7, q_lut, tw_lanes[h * 4 + 3], xt0, xt1, off + 96, cm0, cm1);
                                } else {
                                    dot32_wside!(a0, a1, u0, u1, q_lut, tw_lanes[h * 4], xt0, off, cm0, cm1);
                                    dot32_wside!(a2, a3, u2, u3, q_lut, tw_lanes[h * 4 + 1], xt0, off + 32, cm0, cm1);
                                    dot32_wside!(a0, a1, u4, u5, q_lut, tw_lanes[h * 4 + 2], xt0, off + 64, cm0, cm1);
                                    dot32_wside!(a2, a3, u6, u7, q_lut, tw_lanes[h * 4 + 3], xt0, off + 96, cm0, cm1);
                                }
                            }
                        }
                        2 => {
                            k2_group!(0, 0, 1);
                            k2_group!(1, 2, 3);
                            k2_group!(2, 4, 5);
                            k2_group!(3, 6, 7);
                        }
                        3 => {
                            for h in 0..2usize {
                                let qh = vld1q_u8(blk_ptr.add(64 + h * 16));
                                let raw0 = vld1q_u8(blk_ptr.add((h * 2) * 16));
                                let u0 = vbslq_u8(mask04, vshlq_n_u8::<2>(qh), vandq_u8(raw0, mask03));
                                let u1 = vbslq_u8(mask04, vshlq_n_u8::<1>(qh), vandq_u8(vshrq_n_u8::<2>(raw0), mask03));
                                let u2 = vbslq_u8(mask04, qh, vandq_u8(vshrq_n_u8::<4>(raw0), mask03));
                                let u3 = vbslq_u8(mask04, vshrq_n_u8::<1>(qh), vshrq_n_u8::<6>(raw0));
                                let off0 = h * 128;
                                let (tw0, tw1, tw2, tw3) = if h == 0 {
                                    (vdupq_lane_u8::<0>(tw8), vdupq_lane_u8::<1>(tw8), vdupq_lane_u8::<2>(tw8), vdupq_lane_u8::<3>(tw8))
                                } else {
                                    (vdupq_lane_u8::<4>(tw8), vdupq_lane_u8::<5>(tw8), vdupq_lane_u8::<6>(tw8), vdupq_lane_u8::<7>(tw8))
                                };
                                if XSIDE {
                                    dot32_q_xside!(a0, a1, u0, u1, q_lut, tw0, xt0, xt1, off0, cm0, cm1);
                                    dot32_q_xside!(a2, a3, u2, u3, q_lut, tw1, xt0, xt1, off0 + 32, cm0, cm1);
                                } else {
                                    dot32_wside!(a0, a1, u0, u1, q_lut, tw0, xt0, off0, cm0, cm1);
                                    dot32_wside!(a2, a3, u2, u3, q_lut, tw1, xt0, off0 + 32, cm0, cm1);
                                }

                                let raw1 = vld1q_u8(blk_ptr.add((h * 2 + 1) * 16));
                                let u4 = vbslq_u8(mask04, vshrq_n_u8::<2>(qh), vandq_u8(raw1, mask03));
                                let u5 = vbslq_u8(mask04, vshrq_n_u8::<3>(qh), vandq_u8(vshrq_n_u8::<2>(raw1), mask03));
                                let u6 = vbslq_u8(mask04, vshrq_n_u8::<4>(qh), vandq_u8(vshrq_n_u8::<4>(raw1), mask03));
                                let u7 = vbslq_u8(mask04, vshrq_n_u8::<5>(qh), vshrq_n_u8::<6>(raw1));
                                let off1 = h * 128 + 64;
                                if XSIDE {
                                    dot32_q_xside!(a0, a1, u4, u5, q_lut, tw2, xt0, xt1, off1, cm0, cm1);
                                    dot32_q_xside!(a2, a3, u6, u7, q_lut, tw3, xt0, xt1, off1 + 32, cm0, cm1);
                                } else {
                                    dot32_wside!(a0, a1, u4, u5, q_lut, tw2, xt0, off1, cm0, cm1);
                                    dot32_wside!(a2, a3, u6, u7, q_lut, tw3, xt0, off1 + 32, cm0, cm1);
                                }
                            }
                        }
                        4 => {
                            k4_pair!(0, 0, 1);
                            k4_pair!(2, 2, 3);
                            k4_pair!(4, 4, 5);
                            k4_pair!(6, 6, 7);
                        }
                        5 => {
                            for h in 0..2usize {
                                let qh = vld1q_u8(blk_ptr.add(128 + h * 16));
                                let (tw0, tw1, tw2, tw3) = if h == 0 {
                                    (vdupq_lane_u8::<0>(tw8), vdupq_lane_u8::<1>(tw8), vdupq_lane_u8::<2>(tw8), vdupq_lane_u8::<3>(tw8))
                                } else {
                                    (vdupq_lane_u8::<4>(tw8), vdupq_lane_u8::<5>(tw8), vdupq_lane_u8::<6>(tw8), vdupq_lane_u8::<7>(tw8))
                                };

                                let raw0 = vld1q_u8(blk_ptr.add((h * 4) * 16));
                                let raw1 = vld1q_u8(blk_ptr.add((h * 4 + 1) * 16));
                                let u0 = vbslq_u8(mask10, vshlq_n_u8::<4>(qh), vandq_u8(raw0, mask0f));
                                let u1 = vbslq_u8(mask10, vshlq_n_u8::<3>(qh), vshrq_n_u8::<4>(raw0));
                                let u2 = vbslq_u8(mask10, vshlq_n_u8::<2>(qh), vandq_u8(raw1, mask0f));
                                let u3 = vbslq_u8(mask10, vshlq_n_u8::<1>(qh), vshrq_n_u8::<4>(raw1));
                                let off0 = h * 128;
                                if XSIDE {
                                    dot32_k5_xside!(a0, a1, u0, u1, c31, tw0, xt0, xt1, off0, cm0, cm1);
                                    dot32_k5_xside!(a2, a3, u2, u3, c31, tw1, xt0, xt1, off0 + 32, cm0, cm1);
                                } else {
                                    dot32_k5_wside!(a0, a1, u0, u1, c31, tw0, xt0, off0, cm0, cm1);
                                    dot32_k5_wside!(a2, a3, u2, u3, c31, tw1, xt0, off0 + 32, cm0, cm1);
                                }

                                let raw2 = vld1q_u8(blk_ptr.add((h * 4 + 2) * 16));
                                let raw3 = vld1q_u8(blk_ptr.add((h * 4 + 3) * 16));
                                let u4 = vbslq_u8(mask10, qh, vandq_u8(raw2, mask0f));
                                let u5 = vbslq_u8(mask10, vshrq_n_u8::<1>(qh), vshrq_n_u8::<4>(raw2));
                                let u6 = vbslq_u8(mask10, vshrq_n_u8::<2>(qh), vandq_u8(raw3, mask0f));
                                let u7 = vbslq_u8(mask10, vshrq_n_u8::<3>(qh), vshrq_n_u8::<4>(raw3));
                                let off1 = h * 128 + 64;
                                if XSIDE {
                                    dot32_k5_xside!(a0, a1, u4, u5, c31, tw2, xt0, xt1, off1, cm0, cm1);
                                    dot32_k5_xside!(a2, a3, u6, u7, c31, tw3, xt0, xt1, off1 + 32, cm0, cm1);
                                } else {
                                    dot32_k5_wside!(a0, a1, u4, u5, c31, tw2, xt0, off1, cm0, cm1);
                                    dot32_k5_wside!(a2, a3, u6, u7, c31, tw3, xt0, off1 + 32, cm0, cm1);
                                }
                            }
                        }
                        _ => unreachable!(),
                    }
                    b += 1;
                }

                total_acc += vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3))) as i64;
            }

            out_slice[r - r0] = total_acc;
        }
    }

    /// Pure Armv8.0 NEON `cmtst` (1-cycle 4-pipe) via inline asm to prevent LLVM from
    /// pessimizing `vbslq(vtstq(tw, cm), x1, x0)` into `and + cmeq #0 + mov + bsl`.
    #[inline(always)]
    unsafe fn cmtst_u8(a: uint8x16_t, b: uint8x16_t) -> uint8x16_t {
        let out: uint8x16_t;
        std::arch::asm!(
            "cmtst {out:v}.16b, {a:v}.16b, {b:v}.16b",
            out = lateout(vreg) out,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        out
    }

    /// Fast NEON `x_t1` builder: for each pair `(a, b)`, `x_t1[2i] = -(a + b)`, `x_t1[2i+1] = a - b`.
    /// Processes 32 bytes per 6 NEON instructions (~2 cycles on Neoverse-V2 / Apple Silicon).
    #[inline]
    pub unsafe fn build_x_t1_neon(x_t0: *const i8, x_t1: *mut i8, cols: usize) {
        let mut i = 0usize;
        let n32 = cols & !31;
        while i < n32 {
            let v0 = vld1q_s8(x_t0.add(i));
            let v1 = vld1q_s8(x_t0.add(i + 16));
            let ev = vuzp1q_s8(v0, v1);
            let od = vuzp2q_s8(v0, v1);
            let y_ev = vnegq_s8(vaddq_s8(ev, od));
            let y_od = vsubq_s8(ev, od);
            vst1q_s8(x_t1.add(i), vzip1q_s8(y_ev, y_od));
            vst1q_s8(x_t1.add(i + 16), vzip2q_s8(y_ev, y_od));
            i += 32;
        }
        while i + 3 < cols {
            let a = *x_t0.add(i) as i32;
            let b = *x_t0.add(i + 1) as i32;
            let c = *x_t0.add(i + 2) as i32;
            let d = *x_t0.add(i + 3) as i32;
            *x_t1.add(i) = (-(a + b)) as i8;
            *x_t1.add(i + 1) = (a - b) as i8;
            *x_t1.add(i + 2) = (-(c + d)) as i8;
            *x_t1.add(i + 3) = (c - d) as i8;
            i += 4;
        }
    }

    /// Single-instruction ARM64 `BIT Vd.16B, Vn.16B, Vm.16B`: copies bits from `src` into `dst`
    /// where `mask` is 1, preserving `mask` without LLVM emitting an extra `mov` + `bsl`.
    #[inline(always)]
    unsafe fn bit_u8(mut dst: uint8x16_t, src: uint8x16_t, mask: uint8x16_t) -> uint8x16_t {
        std::arch::asm!(
            "bit {dst:v}.16b, {src:v}.16b, {mask:v}.16b",
            dst = inout(vreg) dst,
            src = in(vreg) src,
            mask = in(vreg) mask,
            options(pure, nomem, nostack),
        );
        dst
    }

    /// Runtime selector for Arm64 twist-LUT decode (`TWINDRAGON_ARM_LUT_MODE`):
    /// - `0`: `r4_interleaved` + `cmtst/bsl` (no `x_tw_lut`)
    /// - `1` (default): `r4_interleaved` + shared 16-entry `x_tw_lut` + `vqtbl1q_s8`
    #[inline]
    pub fn arm_lut_mode() -> u8 {
        static MODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *MODE.get_or_init(|| {
            std::env::var("TWINDRAGON_ARM_LUT_MODE")
                .ok()
                .and_then(|v| v.parse::<u8>().ok())
                .unwrap_or(1)
        })
    }

    #[derive(Default)]
    pub struct NeonTwLutScratch {
        pub x_lut: Vec<i8>,
        pub sum_lut: Vec<i16>,
    }

    thread_local! {
        pub static NEON_TW_LUT: RefCell<NeonTwLutScratch> = RefCell::new(NeonTwLutScratch::default());
    }

    /// Build 16-entry twist activation LUT (`x_lut`, 256B per 16 cols) and optional 16-entry
    /// `i16` element-sum LUT (`sum_lut`, 32B per 16 cols) from `x_t0` and `x_t1`.
    /// For each 16-weight slice `s` and 4-bit twist nibble `nib ∈ 0..16`:
    ///   chunk `c ∈ 0..4` (bytes `4c..4c+4`) = `x_t1` if `(nib >> c) & 1 != 0` else `x_t0`.
    #[inline]
    pub unsafe fn build_x_tw_lut_neon(
        x_t0: *const i8,
        x_t1: *const i8,
        padded_cols: usize,
        x_lut: *mut i8,
        sum_lut: Option<*mut i16>,
    ) {
        let n_slices = padded_cols >> 4;
        for s in 0..n_slices {
            let off = s << 4;
            let v0 = vld1q_s8(x_t0.add(off));
            let v1 = vld1q_s8(x_t1.add(off));
            let u0 = vreinterpretq_u32_s8(v0);
            let u1 = vreinterpretq_u32_s8(v1);

            let p0 = vget_low_u32(u0); // [a0, a1] (bits 1:0 = 00)
            let p3 = vget_low_u32(u1); // [b0, b1] (bits 1:0 = 11)
            let p1 = vcopy_lane_u32::<0, 0>(p0, p3); // [b0, a1] (01)
            let p2 = vcopy_lane_u32::<1, 1>(p0, p3); // [a0, b1] (10)

            let q0 = vget_high_u32(u0); // [a2, a3] (bits 3:2 = 00)
            let q3 = vget_high_u32(u1); // [b2, b3] (bits 3:2 = 11)
            let q1 = vcopy_lane_u32::<0, 0>(q0, q3); // [b2, a3] (01)
            let q2 = vcopy_lane_u32::<1, 1>(q0, q3); // [a2, b3] (10)

            let dst = x_lut.add(s << 8) as *mut u32;
            vst1q_u32(dst,          vcombine_u32(p0, q0));
            vst1q_u32(dst.add(4),   vcombine_u32(p1, q0));
            vst1q_u32(dst.add(8),   vcombine_u32(p2, q0));
            vst1q_u32(dst.add(12),  vcombine_u32(p3, q0));
            vst1q_u32(dst.add(16),  vcombine_u32(p0, q1));
            vst1q_u32(dst.add(20),  vcombine_u32(p1, q1));
            vst1q_u32(dst.add(24),  vcombine_u32(p2, q1));
            vst1q_u32(dst.add(28),  vcombine_u32(p3, q1));
            vst1q_u32(dst.add(32),  vcombine_u32(p0, q2));
            vst1q_u32(dst.add(36),  vcombine_u32(p1, q2));
            vst1q_u32(dst.add(40),  vcombine_u32(p2, q2));
            vst1q_u32(dst.add(44),  vcombine_u32(p3, q2));
            vst1q_u32(dst.add(48),  vcombine_u32(p0, q3));
            vst1q_u32(dst.add(52),  vcombine_u32(p1, q3));
            vst1q_u32(dst.add(56),  vcombine_u32(p2, q3));
            vst1q_u32(dst.add(60),  vcombine_u32(p3, q3));

            if let Some(sp) = sum_lut {
                let c0 = vpaddlq_s16(vpaddlq_s8(v0));
                let c1 = vpaddlq_s16(vpaddlq_s8(v1));
                let sa0 = vgetq_lane_s32::<0>(c0) as i16;
                let sa1 = vgetq_lane_s32::<1>(c0) as i16;
                let sa2 = vgetq_lane_s32::<2>(c0) as i16;
                let sa3 = vgetq_lane_s32::<3>(c0) as i16;
                let sb0 = vgetq_lane_s32::<0>(c1) as i16;
                let sb1 = vgetq_lane_s32::<1>(c1) as i16;
                let sb2 = vgetq_lane_s32::<2>(c1) as i16;
                let sb3 = vgetq_lane_s32::<3>(c1) as i16;
                let ps = [sa0 + sa1, sb0 + sa1, sa0 + sb1, sb0 + sb1];
                let qs = [sa2 + sa3, sb2 + sa3, sa2 + sb3, sb2 + sb3];
                let vp = vld1_s16(ps.as_ptr());
                let sd = sp.add(s << 4);
                vst1_s16(sd,         vadd_s16(vp, vdup_n_s16(qs[0])));
                vst1_s16(sd.add(4),  vadd_s16(vp, vdup_n_s16(qs[1])));
                vst1_s16(sd.add(8),  vadd_s16(vp, vdup_n_s16(qs[2])));
                vst1_s16(sd.add(12), vadd_s16(vp, vdup_n_s16(qs[3])));
            }
        }
    }

    /// Zero-spill 4-row NEON `sdot` decode worker using prebuilt L1d-resident `x_tw_lut`!
    /// Eliminates `vdupq_lane_u8` + `cmtst_u8` + `vbslq_s8` (and `vqtbl1q_s8` when `RAW_U=true`),
    /// dropping `H4` to **2 NEON ops/sdot** (matching `llama.cpp Q4_K`) and unlocking zero-spill
    /// 4-row low-shift `K=3` (3 NEON ops/sdot)!
    /// Returns the next unprocessed row index `r` (`r0 + 4*k <= r1`).
    #[target_feature(enable = "dotprod")]
    pub unsafe fn worker_grouped_g128_sdot_lut<const K: u8, const RAW_U: bool>(
        layer: &HTwistGroupedDotMatrix,
        x_lut: *const i8,
        sum_lut: *const i16,
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) -> usize {
        let mat = &layer.mat;
        let mask0f = vdupq_n_u8(0x0F);
        let mask03 = vdupq_n_u8(0x03);
        let mask04 = vdupq_n_u8(0x04);
        let mask10 = vdupq_n_u8(0x10);
        let c31 = vdupq_n_s8(31);
        let q_lut = match K {
            2 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };

        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let full_blocks = (ng / 2).min(nb);

        macro_rules! dot16_lut_4r {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr,
             $s0:expr, $s1:expr, $s2:expr, $s3:expr,
             $u0:expr, $u1:expr, $u2:expr, $u3:expr,
             $tw0:expr, $tw1:expr, $tw2:expr, $tw3:expr,
             $sh:literal, $lut_s:expr, $sum_s:expr) => {{
                let i0 = (($tw0 >> $sh) & 0xF) as usize;
                let i1 = (($tw1 >> $sh) & 0xF) as usize;
                let i2 = (($tw2 >> $sh) & 0xF) as usize;
                let i3 = (($tw3 >> $sh) & 0xF) as usize;
                let xv0 = vld1q_s8($lut_s.add(i0 << 4));
                let xv1 = vld1q_s8($lut_s.add(i1 << 4));
                let xv2 = vld1q_s8($lut_s.add(i2 << 4));
                let xv3 = vld1q_s8($lut_s.add(i3 << 4));
                if RAW_U {
                    $a0 = vdotq_s32($a0, vreinterpretq_s8_u8($u0), xv0);
                    $a1 = vdotq_s32($a1, vreinterpretq_s8_u8($u1), xv1);
                    $a2 = vdotq_s32($a2, vreinterpretq_s8_u8($u2), xv2);
                    $a3 = vdotq_s32($a3, vreinterpretq_s8_u8($u3), xv3);
                    $s0 += *$sum_s.add(i0) as i32;
                    $s1 += *$sum_s.add(i1) as i32;
                    $s2 += *$sum_s.add(i2) as i32;
                    $s3 += *$sum_s.add(i3) as i32;
                } else if K == 5 {
                    let q0 = vsubq_s8(vaddq_s8(vreinterpretq_s8_u8($u0), vreinterpretq_s8_u8($u0)), c31);
                    let q1 = vsubq_s8(vaddq_s8(vreinterpretq_s8_u8($u1), vreinterpretq_s8_u8($u1)), c31);
                    let q2 = vsubq_s8(vaddq_s8(vreinterpretq_s8_u8($u2), vreinterpretq_s8_u8($u2)), c31);
                    let q3 = vsubq_s8(vaddq_s8(vreinterpretq_s8_u8($u3), vreinterpretq_s8_u8($u3)), c31);
                    $a0 = vdotq_s32($a0, q0, xv0);
                    $a1 = vdotq_s32($a1, q1, xv1);
                    $a2 = vdotq_s32($a2, q2, xv2);
                    $a3 = vdotq_s32($a3, q3, xv3);
                } else {
                    $a0 = vdotq_s32($a0, vqtbl1q_s8(q_lut, $u0), xv0);
                    $a1 = vdotq_s32($a1, vqtbl1q_s8(q_lut, $u1), xv1);
                    $a2 = vdotq_s32($a2, vqtbl1q_s8(q_lut, $u2), xv2);
                    $a3 = vdotq_s32($a3, vqtbl1q_s8(q_lut, $u3), xv3);
                }
            }};
        }

        macro_rules! dot32_lut_4r {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr,
             $s0:expr, $s1:expr, $s2:expr, $s3:expr,
             $u0a:expr, $u0b:expr, $u1a:expr, $u1b:expr,
             $u2a:expr, $u2b:expr, $u3a:expr, $u3b:expr,
             $tw0:expr, $tw1:expr, $tw2:expr, $tw3:expr,
             $sh0:literal, $sh1:literal, $lut_base:expr, $sum_base:expr, $slice0:expr) => {{
                dot16_lut_4r!(
                    $a0, $a1, $a2, $a3, $s0, $s1, $s2, $s3,
                    $u0a, $u1a, $u2a, $u3a, $tw0, $tw1, $tw2, $tw3, $sh0,
                    $lut_base.add(($slice0) << 8), $sum_base.add(($slice0) << 4)
                );
                dot16_lut_4r!(
                    $a0, $a1, $a2, $a3, $s0, $s1, $s2, $s3,
                    $u0b, $u1b, $u2b, $u3b, $tw0, $tw1, $tw2, $tw3, $sh1,
                    $lut_base.add(($slice0 + 1) << 8), $sum_base.add(($slice0 + 1) << 4)
                );
            }};
        }

        let mut r = r0;
        while r + 3 < r1 {
            let row0 = mat.data.as_ptr().add(r * row_stride);
            let row1 = row0.add(row_stride);
            let row2 = row1.add(row_stride);
            let row3 = row2.add(row_stride);
            let sc0 = layer.group_scales.as_ptr().add(r * ng);
            let sc1 = sc0.add(ng);
            let sc2 = sc1.add(ng);
            let sc3 = sc2.add(ng);
            let mut sum4 = vdupq_n_f32(0.0);

            macro_rules! run_half_lut_4r {
                ($b:expr, $blk0:expr, $blk1:expr, $blk2:expr, $blk3:expr,
                 $tw0:expr, $tw1:expr, $tw2:expr, $tw3:expr,
                 $lut_b:expr, $sum_b:expr, $h:literal,
                 $sh0:literal, $sh1:literal, $sh2:literal, $sh3:literal,
                 $sh4:literal, $sh5:literal, $sh6:literal, $sh7:literal) => {{
                    let g_idx = $b * 2 + $h;
                    let mut a0 = vdupq_n_s32(0);
                    let mut a1 = vdupq_n_s32(0);
                    let mut a2 = vdupq_n_s32(0);
                    let mut a3 = vdupq_n_s32(0);
                    let mut s0 = 0i32;
                    let mut s1 = 0i32;
                    let mut s2 = 0i32;
                    let mut s3 = 0i32;
                    let sl_h = $h * 8;

                    match K {
                        2 => {
                            let r0a = vld1q_u8($blk0.add(($h * 2) * 16));
                            let r1a = vld1q_u8($blk1.add(($h * 2) * 16));
                            let r2a = vld1q_u8($blk2.add(($h * 2) * 16));
                            let r3a = vld1q_u8($blk3.add(($h * 2) * 16));
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vandq_u8(r0a, mask03), vandq_u8(vshrq_n_u8::<2>(r0a), mask03),
                                vandq_u8(r1a, mask03), vandq_u8(vshrq_n_u8::<2>(r1a), mask03),
                                vandq_u8(r2a, mask03), vandq_u8(vshrq_n_u8::<2>(r2a), mask03),
                                vandq_u8(r3a, mask03), vandq_u8(vshrq_n_u8::<2>(r3a), mask03),
                                $tw0, $tw1, $tw2, $tw3, $sh0, $sh1, $lut_b, $sum_b, sl_h);
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vandq_u8(vshrq_n_u8::<4>(r0a), mask03), vshrq_n_u8::<6>(r0a),
                                vandq_u8(vshrq_n_u8::<4>(r1a), mask03), vshrq_n_u8::<6>(r1a),
                                vandq_u8(vshrq_n_u8::<4>(r2a), mask03), vshrq_n_u8::<6>(r2a),
                                vandq_u8(vshrq_n_u8::<4>(r3a), mask03), vshrq_n_u8::<6>(r3a),
                                $tw0, $tw1, $tw2, $tw3, $sh2, $sh3, $lut_b, $sum_b, sl_h + 2);

                            let r0b = vld1q_u8($blk0.add(($h * 2 + 1) * 16));
                            let r1b = vld1q_u8($blk1.add(($h * 2 + 1) * 16));
                            let r2b = vld1q_u8($blk2.add(($h * 2 + 1) * 16));
                            let r3b = vld1q_u8($blk3.add(($h * 2 + 1) * 16));
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vandq_u8(r0b, mask03), vandq_u8(vshrq_n_u8::<2>(r0b), mask03),
                                vandq_u8(r1b, mask03), vandq_u8(vshrq_n_u8::<2>(r1b), mask03),
                                vandq_u8(r2b, mask03), vandq_u8(vshrq_n_u8::<2>(r2b), mask03),
                                vandq_u8(r3b, mask03), vandq_u8(vshrq_n_u8::<2>(r3b), mask03),
                                $tw0, $tw1, $tw2, $tw3, $sh4, $sh5, $lut_b, $sum_b, sl_h + 4);
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vandq_u8(vshrq_n_u8::<4>(r0b), mask03), vshrq_n_u8::<6>(r0b),
                                vandq_u8(vshrq_n_u8::<4>(r1b), mask03), vshrq_n_u8::<6>(r1b),
                                vandq_u8(vshrq_n_u8::<4>(r2b), mask03), vshrq_n_u8::<6>(r2b),
                                vandq_u8(vshrq_n_u8::<4>(r3b), mask03), vshrq_n_u8::<6>(r3b),
                                $tw0, $tw1, $tw2, $tw3, $sh6, $sh7, $lut_b, $sum_b, sl_h + 6);
                        }
                        3 => {
                            // Zero-spill low-shift 4-row K=3: 4-pipe `add` replaces shifts on `qh`!
                            let qh0 = vld1q_u8($blk0.add(64 + $h * 16));
                            let qh1 = vld1q_u8($blk1.add(64 + $h * 16));
                            let qh2 = vld1q_u8($blk2.add(64 + $h * 16));
                            let qh3 = vld1q_u8($blk3.add(64 + $h * 16));

                            let r0a = vld1q_u8($blk0.add(($h * 2) * 16));
                            let r1a = vld1q_u8($blk1.add(($h * 2) * 16));
                            let r2a = vld1q_u8($blk2.add(($h * 2) * 16));
                            let r3a = vld1q_u8($blk3.add(($h * 2) * 16));
                            let q0_s1 = vaddq_u8(qh0, qh0);
                            let q1_s1 = vaddq_u8(qh1, qh1);
                            let q2_s1 = vaddq_u8(qh2, qh2);
                            let q3_s1 = vaddq_u8(qh3, qh3);
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vbslq_u8(mask04, vaddq_u8(q0_s1, q0_s1), vandq_u8(r0a, mask03)),
                                vbslq_u8(mask04, q0_s1, vandq_u8(vshrq_n_u8::<2>(r0a), mask03)),
                                vbslq_u8(mask04, vaddq_u8(q1_s1, q1_s1), vandq_u8(r1a, mask03)),
                                vbslq_u8(mask04, q1_s1, vandq_u8(vshrq_n_u8::<2>(r1a), mask03)),
                                vbslq_u8(mask04, vaddq_u8(q2_s1, q2_s1), vandq_u8(r2a, mask03)),
                                vbslq_u8(mask04, q2_s1, vandq_u8(vshrq_n_u8::<2>(r2a), mask03)),
                                vbslq_u8(mask04, vaddq_u8(q3_s1, q3_s1), vandq_u8(r3a, mask03)),
                                vbslq_u8(mask04, q3_s1, vandq_u8(vshrq_n_u8::<2>(r3a), mask03)),
                                $tw0, $tw1, $tw2, $tw3, $sh0, $sh1, $lut_b, $sum_b, sl_h);
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vbslq_u8(mask04, qh0, vandq_u8(vshrq_n_u8::<4>(r0a), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qh0), vshrq_n_u8::<6>(r0a)),
                                vbslq_u8(mask04, qh1, vandq_u8(vshrq_n_u8::<4>(r1a), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qh1), vshrq_n_u8::<6>(r1a)),
                                vbslq_u8(mask04, qh2, vandq_u8(vshrq_n_u8::<4>(r2a), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qh2), vshrq_n_u8::<6>(r2a)),
                                vbslq_u8(mask04, qh3, vandq_u8(vshrq_n_u8::<4>(r3a), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qh3), vshrq_n_u8::<6>(r3a)),
                                $tw0, $tw1, $tw2, $tw3, $sh2, $sh3, $lut_b, $sum_b, sl_h + 2);

                            let qh0_hi = vshrq_n_u8::<4>(qh0);
                            let qh1_hi = vshrq_n_u8::<4>(qh1);
                            let qh2_hi = vshrq_n_u8::<4>(qh2);
                            let qh3_hi = vshrq_n_u8::<4>(qh3);
                            let r0b = vld1q_u8($blk0.add(($h * 2 + 1) * 16));
                            let r1b = vld1q_u8($blk1.add(($h * 2 + 1) * 16));
                            let r2b = vld1q_u8($blk2.add(($h * 2 + 1) * 16));
                            let r3b = vld1q_u8($blk3.add(($h * 2 + 1) * 16));
                            let q0_h1 = vaddq_u8(qh0_hi, qh0_hi);
                            let q1_h1 = vaddq_u8(qh1_hi, qh1_hi);
                            let q2_h1 = vaddq_u8(qh2_hi, qh2_hi);
                            let q3_h1 = vaddq_u8(qh3_hi, qh3_hi);
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vbslq_u8(mask04, vaddq_u8(q0_h1, q0_h1), vandq_u8(r0b, mask03)),
                                vbslq_u8(mask04, q0_h1, vandq_u8(vshrq_n_u8::<2>(r0b), mask03)),
                                vbslq_u8(mask04, vaddq_u8(q1_h1, q1_h1), vandq_u8(r1b, mask03)),
                                vbslq_u8(mask04, q1_h1, vandq_u8(vshrq_n_u8::<2>(r1b), mask03)),
                                vbslq_u8(mask04, vaddq_u8(q2_h1, q2_h1), vandq_u8(r2b, mask03)),
                                vbslq_u8(mask04, q2_h1, vandq_u8(vshrq_n_u8::<2>(r2b), mask03)),
                                vbslq_u8(mask04, vaddq_u8(q3_h1, q3_h1), vandq_u8(r3b, mask03)),
                                vbslq_u8(mask04, q3_h1, vandq_u8(vshrq_n_u8::<2>(r3b), mask03)),
                                $tw0, $tw1, $tw2, $tw3, $sh4, $sh5, $lut_b, $sum_b, sl_h + 4);
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vbslq_u8(mask04, qh0_hi, vandq_u8(vshrq_n_u8::<4>(r0b), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qh0_hi), vshrq_n_u8::<6>(r0b)),
                                vbslq_u8(mask04, qh1_hi, vandq_u8(vshrq_n_u8::<4>(r1b), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qh1_hi), vshrq_n_u8::<6>(r1b)),
                                vbslq_u8(mask04, qh2_hi, vandq_u8(vshrq_n_u8::<4>(r2b), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qh2_hi), vshrq_n_u8::<6>(r2b)),
                                vbslq_u8(mask04, qh3_hi, vandq_u8(vshrq_n_u8::<4>(r3b), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qh3_hi), vshrq_n_u8::<6>(r3b)),
                                $tw0, $tw1, $tw2, $tw3, $sh6, $sh7, $lut_b, $sum_b, sl_h + 6);
                        }
                        4 => {
                            let g0 = $h * 4;
                            macro_rules! k4_lut_step {
                                ($sub:literal, $sa:literal, $sb:literal) => {{
                                    let r0v = vld1q_u8($blk0.add((g0 + $sub) * 16));
                                    let r1v = vld1q_u8($blk1.add((g0 + $sub) * 16));
                                    let r2v = vld1q_u8($blk2.add((g0 + $sub) * 16));
                                    let r3v = vld1q_u8($blk3.add((g0 + $sub) * 16));
                                    dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                        vandq_u8(r0v, mask0f), vshrq_n_u8::<4>(r0v),
                                        vandq_u8(r1v, mask0f), vshrq_n_u8::<4>(r1v),
                                        vandq_u8(r2v, mask0f), vshrq_n_u8::<4>(r2v),
                                        vandq_u8(r3v, mask0f), vshrq_n_u8::<4>(r3v),
                                        $tw0, $tw1, $tw2, $tw3, $sa, $sb, $lut_b, $sum_b, sl_h + $sub * 2);
                                }};
                            }
                            k4_lut_step!(0, $sh0, $sh1);
                            k4_lut_step!(1, $sh2, $sh3);
                            k4_lut_step!(2, $sh4, $sh5);
                            k4_lut_step!(3, $sh6, $sh7);
                        }
                        5 => {
                            let g0 = $h * 4;
                            let qh0 = vld1q_u8($blk0.add(128 + $h * 16));
                            let qh1 = vld1q_u8($blk1.add(128 + $h * 16));
                            let qh2 = vld1q_u8($blk2.add(128 + $h * 16));
                            let qh3 = vld1q_u8($blk3.add(128 + $h * 16));

                            let r0v = vld1q_u8($blk0.add(g0 * 16));
                            let r1v = vld1q_u8($blk1.add(g0 * 16));
                            let r2v = vld1q_u8($blk2.add(g0 * 16));
                            let r3v = vld1q_u8($blk3.add(g0 * 16));
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vbslq_u8(mask10, vshlq_n_u8::<4>(qh0), vandq_u8(r0v, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<3>(qh0), vshrq_n_u8::<4>(r0v)),
                                vbslq_u8(mask10, vshlq_n_u8::<4>(qh1), vandq_u8(r1v, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<3>(qh1), vshrq_n_u8::<4>(r1v)),
                                vbslq_u8(mask10, vshlq_n_u8::<4>(qh2), vandq_u8(r2v, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<3>(qh2), vshrq_n_u8::<4>(r2v)),
                                vbslq_u8(mask10, vshlq_n_u8::<4>(qh3), vandq_u8(r3v, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<3>(qh3), vshrq_n_u8::<4>(r3v)),
                                $tw0, $tw1, $tw2, $tw3, $sh0, $sh1, $lut_b, $sum_b, sl_h);

                            let r0v = vld1q_u8($blk0.add((g0 + 1) * 16));
                            let r1v = vld1q_u8($blk1.add((g0 + 1) * 16));
                            let r2v = vld1q_u8($blk2.add((g0 + 1) * 16));
                            let r3v = vld1q_u8($blk3.add((g0 + 1) * 16));
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vbslq_u8(mask10, vshlq_n_u8::<2>(qh0), vandq_u8(r0v, mask0f)),
                                vbslq_u8(mask10, vaddq_u8(qh0, qh0), vshrq_n_u8::<4>(r0v)),
                                vbslq_u8(mask10, vshlq_n_u8::<2>(qh1), vandq_u8(r1v, mask0f)),
                                vbslq_u8(mask10, vaddq_u8(qh1, qh1), vshrq_n_u8::<4>(r1v)),
                                vbslq_u8(mask10, vshlq_n_u8::<2>(qh2), vandq_u8(r2v, mask0f)),
                                vbslq_u8(mask10, vaddq_u8(qh2, qh2), vshrq_n_u8::<4>(r2v)),
                                vbslq_u8(mask10, vshlq_n_u8::<2>(qh3), vandq_u8(r3v, mask0f)),
                                vbslq_u8(mask10, vaddq_u8(qh3, qh3), vshrq_n_u8::<4>(r3v)),
                                $tw0, $tw1, $tw2, $tw3, $sh2, $sh3, $lut_b, $sum_b, sl_h + 2);

                            let r0v = vld1q_u8($blk0.add((g0 + 2) * 16));
                            let r1v = vld1q_u8($blk1.add((g0 + 2) * 16));
                            let r2v = vld1q_u8($blk2.add((g0 + 2) * 16));
                            let r3v = vld1q_u8($blk3.add((g0 + 2) * 16));
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vbslq_u8(mask10, qh0, vandq_u8(r0v, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<1>(qh0), vshrq_n_u8::<4>(r0v)),
                                vbslq_u8(mask10, qh1, vandq_u8(r1v, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<1>(qh1), vshrq_n_u8::<4>(r1v)),
                                vbslq_u8(mask10, qh2, vandq_u8(r2v, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<1>(qh2), vshrq_n_u8::<4>(r2v)),
                                vbslq_u8(mask10, qh3, vandq_u8(r3v, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<1>(qh3), vshrq_n_u8::<4>(r3v)),
                                $tw0, $tw1, $tw2, $tw3, $sh4, $sh5, $lut_b, $sum_b, sl_h + 4);

                            let r0v = vld1q_u8($blk0.add((g0 + 3) * 16));
                            let r1v = vld1q_u8($blk1.add((g0 + 3) * 16));
                            let r2v = vld1q_u8($blk2.add((g0 + 3) * 16));
                            let r3v = vld1q_u8($blk3.add((g0 + 3) * 16));
                            dot32_lut_4r!(a0, a1, a2, a3, s0, s1, s2, s3,
                                vbslq_u8(mask10, vshrq_n_u8::<2>(qh0), vandq_u8(r0v, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<3>(qh0), vshrq_n_u8::<4>(r0v)),
                                vbslq_u8(mask10, vshrq_n_u8::<2>(qh1), vandq_u8(r1v, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<3>(qh1), vshrq_n_u8::<4>(r1v)),
                                vbslq_u8(mask10, vshrq_n_u8::<2>(qh2), vandq_u8(r2v, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<3>(qh2), vshrq_n_u8::<4>(r2v)),
                                vbslq_u8(mask10, vshrq_n_u8::<2>(qh3), vandq_u8(r3v, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<3>(qh3), vshrq_n_u8::<4>(r3v)),
                                $tw0, $tw1, $tw2, $tw3, $sh6, $sh7, $lut_b, $sum_b, sl_h + 6);
                        }
                        _ => unreachable!(),
                    }

                    let p01 = vpaddq_s32(a0, a1);
                    let p23 = vpaddq_s32(a2, a3);
                    let mut d4_i32 = vpaddq_s32(p01, p23);
                    if RAW_U {
                        let s_arr = [s0, s1, s2, s3];
                        let sv = vld1q_s32(s_arr.as_ptr());
                        let c_max = vdupq_n_s32((1i32 << K) - 1);
                        d4_i32 = vmlsq_s32(vshlq_n_s32::<1>(d4_i32), sv, c_max);
                    }
                    let d4 = vcvtq_f32_s32(d4_i32);
                    let xs = vdupq_n_f32(*x_scales.get_unchecked(g_idx));
                    let sc_arr = [*sc0.add(g_idx), *sc1.add(g_idx), *sc2.add(g_idx), *sc3.add(g_idx)];
                    sum4 = vfmaq_f32(sum4, vmulq_f32(d4, xs), vld1q_f32(sc_arr.as_ptr()));
                }};
            }

            for b in 0..full_blocks {
                let blk0 = row0.add(b * stride);
                let blk1 = row1.add(b * stride);
                let blk2 = row2.add(b * stride);
                let blk3 = row3.add(b * stride);
                let tw0 = std::ptr::read_unaligned(blk0.add(q_bytes) as *const u64);
                let tw1 = std::ptr::read_unaligned(blk1.add(q_bytes) as *const u64);
                let tw2 = std::ptr::read_unaligned(blk2.add(q_bytes) as *const u64);
                let tw3 = std::ptr::read_unaligned(blk3.add(q_bytes) as *const u64);
                let lut_b = x_lut.add(b << 12);
                let sum_b = sum_lut.add(b << 8);
                run_half_lut_4r!(b, blk0, blk1, blk2, blk3, tw0, tw1, tw2, tw3, lut_b, sum_b, 0, 0, 4, 8, 12, 16, 20, 24, 28);
                run_half_lut_4r!(b, blk0, blk1, blk2, blk3, tw0, tw1, tw2, tw3, lut_b, sum_b, 1, 32, 36, 40, 44, 48, 52, 56, 60);
            }
            if full_blocks < nb && full_blocks * 2 < ng {
                let b = full_blocks;
                let blk0 = row0.add(b * stride);
                let blk1 = row1.add(b * stride);
                let blk2 = row2.add(b * stride);
                let blk3 = row3.add(b * stride);
                let tw0 = std::ptr::read_unaligned(blk0.add(q_bytes) as *const u64);
                let tw1 = std::ptr::read_unaligned(blk1.add(q_bytes) as *const u64);
                let tw2 = std::ptr::read_unaligned(blk2.add(q_bytes) as *const u64);
                let tw3 = std::ptr::read_unaligned(blk3.add(q_bytes) as *const u64);
                let lut_b = x_lut.add(b << 12);
                let sum_b = sum_lut.add(b << 8);
                run_half_lut_4r!(b, blk0, blk1, blk2, blk3, tw0, tw1, tw2, tw3, lut_b, sum_b, 0, 0, 4, 8, 12, 16, 20, 24, 28);
            }

            vst1q_f32(out_slice.as_mut_ptr().add(r - r0), sum4);
            r += 4;
        }
        r
    }

    /// Flagship zero-RAM 4-row block-interleaved (`r4_interleaved`) NEON `sdot` decode worker:
    /// - ONE sequential hardware-prefetched weight stream (`p += 4 * stride`) + ONE sequential scale vector load (`vld1q_f32(sc_p)`)
    /// - EIGHT independent `sdot` accumulators (`a0..a3` low-16, `b0..b3` high-16) breaking Neoverse-V1/V2's 3-cycle `sdot` latency chain!
    /// - Zero-spill 4-row low-shift `K=3` alongside `K=2, 4, 5`!
    #[target_feature(enable = "dotprod")]
    pub unsafe fn worker_grouped_g128_r4_sdot<const K: u8, const USE_LUT: bool>(
        layer: &HTwistGroupedDotMatrix,
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: *const i8,
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        debug_assert!(layer.r4_interleaved);
        debug_assert_eq!(r0 & 3, 0);
        debug_assert_eq!(r1 & 3, 0);
        let mat = &layer.mat;
        let mask0f = vdupq_n_u8(0x0F);
        let mask03 = vdupq_n_u8(0x03);
        let mask04 = vdupq_n_u8(0x04);
        let mask10 = vdupq_n_u8(0x10);
        let c31 = vdupq_n_s8(31);
        let q_lut = match K {
            2 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };
        let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
        let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());

        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let ng = layer.num_groups;
        let block4_stride = 4 * stride;
        let mut p = mat.data.as_ptr().add((r0 >> 2) * nb * block4_stride);
        let mut sc_p = layer.group_scales.as_ptr().add((r0 >> 2) * ng * 4);

        macro_rules! u_to_q_r4 {
            ($u:expr) => {{
                if K == 5 {
                    let us = vreinterpretq_s8_u8($u);
                    vsubq_s8(vaddq_s8(us, us), c31)
                } else {
                    vqtbl1q_s8(q_lut, $u)
                }
            }};
        }

        macro_rules! dot32_r4 {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr,
             $b0:expr, $b1:expr, $b2:expr, $b3:expr,
             $u0a:expr, $u0b:expr, $u1a:expr, $u1b:expr,
             $u2a:expr, $u2b:expr, $u3a:expr, $u3b:expr,
             $tw8_0:expr, $tw8_1:expr, $tw8_2:expr, $tw8_3:expr,
             $tw0:expr, $tw1:expr, $tw2:expr, $tw3:expr,
             $lane:literal, $sh0:literal, $sh1:literal,
             $xt0:expr, $xt1:expr, $lut_b:expr, $off:expr, $sl0:expr) => {{
                if USE_LUT {
                    let ls0 = $lut_b.add(($sl0) << 8);
                    let xv0 = vld1q_s8(ls0.add(((($tw0 >> $sh0) & 0xF) as usize) << 4));
                    let xv1 = vld1q_s8(ls0.add(((($tw1 >> $sh0) & 0xF) as usize) << 4));
                    let xv2 = vld1q_s8(ls0.add(((($tw2 >> $sh0) & 0xF) as usize) << 4));
                    let xv3 = vld1q_s8(ls0.add(((($tw3 >> $sh0) & 0xF) as usize) << 4));
                    $a0 = vdotq_s32($a0, u_to_q_r4!($u0a), xv0);
                    $a1 = vdotq_s32($a1, u_to_q_r4!($u1a), xv1);
                    $a2 = vdotq_s32($a2, u_to_q_r4!($u2a), xv2);
                    $a3 = vdotq_s32($a3, u_to_q_r4!($u3a), xv3);

                    let ls1 = $lut_b.add(($sl0 + 1) << 8);
                    let yv0 = vld1q_s8(ls1.add(((($tw0 >> $sh1) & 0xF) as usize) << 4));
                    let yv1 = vld1q_s8(ls1.add(((($tw1 >> $sh1) & 0xF) as usize) << 4));
                    let yv2 = vld1q_s8(ls1.add(((($tw2 >> $sh1) & 0xF) as usize) << 4));
                    let yv3 = vld1q_s8(ls1.add(((($tw3 >> $sh1) & 0xF) as usize) << 4));
                    $b0 = vdotq_s32($b0, u_to_q_r4!($u0b), yv0);
                    $b1 = vdotq_s32($b1, u_to_q_r4!($u1b), yv1);
                    $b2 = vdotq_s32($b2, u_to_q_r4!($u2b), yv2);
                    $b3 = vdotq_s32($b3, u_to_q_r4!($u3b), yv3);
                } else {
                    {
                        let x0 = vld1q_s8($xt0.add($off));
                        let x1 = vld1q_s8($xt1.add($off));
                        $a0 = vdotq_s32($a0, u_to_q_r4!($u0a), vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_0), cm0), x1, x0));
                        $a1 = vdotq_s32($a1, u_to_q_r4!($u1a), vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_1), cm0), x1, x0));
                        $a2 = vdotq_s32($a2, u_to_q_r4!($u2a), vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_2), cm0), x1, x0));
                        $a3 = vdotq_s32($a3, u_to_q_r4!($u3a), vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_3), cm0), x1, x0));
                    }
                    {
                        let x0 = vld1q_s8($xt0.add($off + 16));
                        let x1 = vld1q_s8($xt1.add($off + 16));
                        $b0 = vdotq_s32($b0, u_to_q_r4!($u0b), vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_0), cm1), x1, x0));
                        $b1 = vdotq_s32($b1, u_to_q_r4!($u1b), vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_1), cm1), x1, x0));
                        $b2 = vdotq_s32($b2, u_to_q_r4!($u2b), vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_2), cm1), x1, x0));
                        $b3 = vdotq_s32($b3, u_to_q_r4!($u3b), vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_3), cm1), x1, x0));
                    }
                }
            }};
        }

        let mut r = r0;
        while r < r1 {
            let mut sum4 = vdupq_n_f32(0.0);

            macro_rules! run_half_r4 {
                ($b:expr, $blk0:expr, $blk1:expr, $blk2:expr, $blk3:expr,
                 $tw8_0:expr, $tw8_1:expr, $tw8_2:expr, $tw8_3:expr,
                 $tw0:expr, $tw1:expr, $tw2:expr, $tw3:expr,
                 $xt0:expr, $xt1:expr, $lut_b:expr, $h:literal,
                 $l0:literal, $l1:literal, $l2:literal, $l3:literal,
                 $sh0:literal, $sh1:literal, $sh2:literal, $sh3:literal,
                 $sh4:literal, $sh5:literal, $sh6:literal, $sh7:literal) => {{
                    let g_idx = $b * 2 + $h;
                    let mut a0 = vdupq_n_s32(0);
                    let mut a1 = vdupq_n_s32(0);
                    let mut a2 = vdupq_n_s32(0);
                    let mut a3 = vdupq_n_s32(0);
                    let mut b0 = vdupq_n_s32(0);
                    let mut b1 = vdupq_n_s32(0);
                    let mut b2 = vdupq_n_s32(0);
                    let mut b3 = vdupq_n_s32(0);
                    let off_h = $h * 128;
                    let sl_h = $h * 8;

                    match K {
                        2 => {
                            let r0a = vld1q_u8($blk0.add(($h * 2) * 16));
                            let r1a = vld1q_u8($blk1.add(($h * 2) * 16));
                            let r2a = vld1q_u8($blk2.add(($h * 2) * 16));
                            let r3a = vld1q_u8($blk3.add(($h * 2) * 16));
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                vandq_u8(r0a, mask03), vandq_u8(vshrq_n_u8::<2>(r0a), mask03),
                                vandq_u8(r1a, mask03), vandq_u8(vshrq_n_u8::<2>(r1a), mask03),
                                vandq_u8(r2a, mask03), vandq_u8(vshrq_n_u8::<2>(r2a), mask03),
                                vandq_u8(r3a, mask03), vandq_u8(vshrq_n_u8::<2>(r3a), mask03),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l0, $sh0, $sh1, $xt0, $xt1, $lut_b, off_h, sl_h);
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                vandq_u8(vshrq_n_u8::<4>(r0a), mask03), vshrq_n_u8::<6>(r0a),
                                vandq_u8(vshrq_n_u8::<4>(r1a), mask03), vshrq_n_u8::<6>(r1a),
                                vandq_u8(vshrq_n_u8::<4>(r2a), mask03), vshrq_n_u8::<6>(r2a),
                                vandq_u8(vshrq_n_u8::<4>(r3a), mask03), vshrq_n_u8::<6>(r3a),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l1, $sh2, $sh3, $xt0, $xt1, $lut_b, off_h + 32, sl_h + 2);

                            let r0b = vld1q_u8($blk0.add(($h * 2 + 1) * 16));
                            let r1b = vld1q_u8($blk1.add(($h * 2 + 1) * 16));
                            let r2b = vld1q_u8($blk2.add(($h * 2 + 1) * 16));
                            let r3b = vld1q_u8($blk3.add(($h * 2 + 1) * 16));
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                vandq_u8(r0b, mask03), vandq_u8(vshrq_n_u8::<2>(r0b), mask03),
                                vandq_u8(r1b, mask03), vandq_u8(vshrq_n_u8::<2>(r1b), mask03),
                                vandq_u8(r2b, mask03), vandq_u8(vshrq_n_u8::<2>(r2b), mask03),
                                vandq_u8(r3b, mask03), vandq_u8(vshrq_n_u8::<2>(r3b), mask03),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l2, $sh4, $sh5, $xt0, $xt1, $lut_b, off_h + 64, sl_h + 4);
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                vandq_u8(vshrq_n_u8::<4>(r0b), mask03), vshrq_n_u8::<6>(r0b),
                                vandq_u8(vshrq_n_u8::<4>(r1b), mask03), vshrq_n_u8::<6>(r1b),
                                vandq_u8(vshrq_n_u8::<4>(r2b), mask03), vshrq_n_u8::<6>(r2b),
                                vandq_u8(vshrq_n_u8::<4>(r3b), mask03), vshrq_n_u8::<6>(r3b),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l3, $sh6, $sh7, $xt0, $xt1, $lut_b, off_h + 96, sl_h + 6);
                        }
                        3 => {
                            let qh0 = vld1q_u8($blk0.add(64 + $h * 16));
                            let qh1 = vld1q_u8($blk1.add(64 + $h * 16));
                            let qh2 = vld1q_u8($blk2.add(64 + $h * 16));
                            let qh3 = vld1q_u8($blk3.add(64 + $h * 16));

                            let r0a = vld1q_u8($blk0.add(($h * 2) * 16));
                            let r1a = vld1q_u8($blk1.add(($h * 2) * 16));
                            let r2a = vld1q_u8($blk2.add(($h * 2) * 16));
                            let r3a = vld1q_u8($blk3.add(($h * 2) * 16));
                            let q0_s1 = vaddq_u8(qh0, qh0);
                            let q1_s1 = vaddq_u8(qh1, qh1);
                            let q2_s1 = vaddq_u8(qh2, qh2);
                            let q3_s1 = vaddq_u8(qh3, qh3);
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                bit_u8(vandq_u8(r0a, mask03), vaddq_u8(q0_s1, q0_s1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<2>(r0a), mask03), q0_s1, mask04),
                                bit_u8(vandq_u8(r1a, mask03), vaddq_u8(q1_s1, q1_s1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<2>(r1a), mask03), q1_s1, mask04),
                                bit_u8(vandq_u8(r2a, mask03), vaddq_u8(q2_s1, q2_s1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<2>(r2a), mask03), q2_s1, mask04),
                                bit_u8(vandq_u8(r3a, mask03), vaddq_u8(q3_s1, q3_s1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<2>(r3a), mask03), q3_s1, mask04),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l0, $sh0, $sh1, $xt0, $xt1, $lut_b, off_h, sl_h);
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                bit_u8(vandq_u8(vshrq_n_u8::<4>(r0a), mask03), qh0, mask04),
                                bit_u8(vshrq_n_u8::<6>(r0a), vshrq_n_u8::<1>(qh0), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<4>(r1a), mask03), qh1, mask04),
                                bit_u8(vshrq_n_u8::<6>(r1a), vshrq_n_u8::<1>(qh1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<4>(r2a), mask03), qh2, mask04),
                                bit_u8(vshrq_n_u8::<6>(r2a), vshrq_n_u8::<1>(qh2), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<4>(r3a), mask03), qh3, mask04),
                                bit_u8(vshrq_n_u8::<6>(r3a), vshrq_n_u8::<1>(qh3), mask04),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l1, $sh2, $sh3, $xt0, $xt1, $lut_b, off_h + 32, sl_h + 2);

                            let qh0_hi = vshrq_n_u8::<4>(qh0);
                            let qh1_hi = vshrq_n_u8::<4>(qh1);
                            let qh2_hi = vshrq_n_u8::<4>(qh2);
                            let qh3_hi = vshrq_n_u8::<4>(qh3);
                            let r0b = vld1q_u8($blk0.add(($h * 2 + 1) * 16));
                            let r1b = vld1q_u8($blk1.add(($h * 2 + 1) * 16));
                            let r2b = vld1q_u8($blk2.add(($h * 2 + 1) * 16));
                            let r3b = vld1q_u8($blk3.add(($h * 2 + 1) * 16));
                            let q0_h1 = vaddq_u8(qh0_hi, qh0_hi);
                            let q1_h1 = vaddq_u8(qh1_hi, qh1_hi);
                            let q2_h1 = vaddq_u8(qh2_hi, qh2_hi);
                            let q3_h1 = vaddq_u8(qh3_hi, qh3_hi);
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                bit_u8(vandq_u8(r0b, mask03), vaddq_u8(q0_h1, q0_h1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<2>(r0b), mask03), q0_h1, mask04),
                                bit_u8(vandq_u8(r1b, mask03), vaddq_u8(q1_h1, q1_h1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<2>(r1b), mask03), q1_h1, mask04),
                                bit_u8(vandq_u8(r2b, mask03), vaddq_u8(q2_h1, q2_h1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<2>(r2b), mask03), q2_h1, mask04),
                                bit_u8(vandq_u8(r3b, mask03), vaddq_u8(q3_h1, q3_h1), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<2>(r3b), mask03), q3_h1, mask04),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l2, $sh4, $sh5, $xt0, $xt1, $lut_b, off_h + 64, sl_h + 4);
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                bit_u8(vandq_u8(vshrq_n_u8::<4>(r0b), mask03), qh0_hi, mask04),
                                bit_u8(vshrq_n_u8::<6>(r0b), vshrq_n_u8::<1>(qh0_hi), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<4>(r1b), mask03), qh1_hi, mask04),
                                bit_u8(vshrq_n_u8::<6>(r1b), vshrq_n_u8::<1>(qh1_hi), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<4>(r2b), mask03), qh2_hi, mask04),
                                bit_u8(vshrq_n_u8::<6>(r2b), vshrq_n_u8::<1>(qh2_hi), mask04),
                                bit_u8(vandq_u8(vshrq_n_u8::<4>(r3b), mask03), qh3_hi, mask04),
                                bit_u8(vshrq_n_u8::<6>(r3b), vshrq_n_u8::<1>(qh3_hi), mask04),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l3, $sh6, $sh7, $xt0, $xt1, $lut_b, off_h + 96, sl_h + 6);
                        }
                        4 => {
                            let g0 = $h * 4;
                            macro_rules! k4_r4_step {
                                ($sub:literal, $ln:literal, $sa:literal, $sb:literal) => {{
                                    let r0v = vld1q_u8($blk0.add((g0 + $sub) * 16));
                                    let r1v = vld1q_u8($blk1.add((g0 + $sub) * 16));
                                    let r2v = vld1q_u8($blk2.add((g0 + $sub) * 16));
                                    let r3v = vld1q_u8($blk3.add((g0 + $sub) * 16));
                                    dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                        vandq_u8(r0v, mask0f), vshrq_n_u8::<4>(r0v),
                                        vandq_u8(r1v, mask0f), vshrq_n_u8::<4>(r1v),
                                        vandq_u8(r2v, mask0f), vshrq_n_u8::<4>(r2v),
                                        vandq_u8(r3v, mask0f), vshrq_n_u8::<4>(r3v),
                                        $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                        $ln, $sa, $sb, $xt0, $xt1, $lut_b, off_h + $sub * 32, sl_h + $sub * 2);
                                }};
                            }
                            k4_r4_step!(0, $l0, $sh0, $sh1);
                            k4_r4_step!(1, $l1, $sh2, $sh3);
                            k4_r4_step!(2, $l2, $sh4, $sh5);
                            k4_r4_step!(3, $l3, $sh6, $sh7);
                        }
                        5 => {
                            let g0 = $h * 4;
                            let qh0 = vld1q_u8($blk0.add(128 + $h * 16));
                            let qh1 = vld1q_u8($blk1.add(128 + $h * 16));
                            let qh2 = vld1q_u8($blk2.add(128 + $h * 16));
                            let qh3 = vld1q_u8($blk3.add(128 + $h * 16));

                            let r0v = vld1q_u8($blk0.add(g0 * 16));
                            let r1v = vld1q_u8($blk1.add(g0 * 16));
                            let r2v = vld1q_u8($blk2.add(g0 * 16));
                            let r3v = vld1q_u8($blk3.add(g0 * 16));
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                bit_u8(vandq_u8(r0v, mask0f), vshlq_n_u8::<4>(qh0), mask10),
                                bit_u8(vshrq_n_u8::<4>(r0v), vshlq_n_u8::<3>(qh0), mask10),
                                bit_u8(vandq_u8(r1v, mask0f), vshlq_n_u8::<4>(qh1), mask10),
                                bit_u8(vshrq_n_u8::<4>(r1v), vshlq_n_u8::<3>(qh1), mask10),
                                bit_u8(vandq_u8(r2v, mask0f), vshlq_n_u8::<4>(qh2), mask10),
                                bit_u8(vshrq_n_u8::<4>(r2v), vshlq_n_u8::<3>(qh2), mask10),
                                bit_u8(vandq_u8(r3v, mask0f), vshlq_n_u8::<4>(qh3), mask10),
                                bit_u8(vshrq_n_u8::<4>(r3v), vshlq_n_u8::<3>(qh3), mask10),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l0, $sh0, $sh1, $xt0, $xt1, $lut_b, off_h, sl_h);

                            let r0v = vld1q_u8($blk0.add((g0 + 1) * 16));
                            let r1v = vld1q_u8($blk1.add((g0 + 1) * 16));
                            let r2v = vld1q_u8($blk2.add((g0 + 1) * 16));
                            let r3v = vld1q_u8($blk3.add((g0 + 1) * 16));
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                bit_u8(vandq_u8(r0v, mask0f), vshlq_n_u8::<2>(qh0), mask10),
                                bit_u8(vshrq_n_u8::<4>(r0v), vaddq_u8(qh0, qh0), mask10),
                                bit_u8(vandq_u8(r1v, mask0f), vshlq_n_u8::<2>(qh1), mask10),
                                bit_u8(vshrq_n_u8::<4>(r1v), vaddq_u8(qh1, qh1), mask10),
                                bit_u8(vandq_u8(r2v, mask0f), vshlq_n_u8::<2>(qh2), mask10),
                                bit_u8(vshrq_n_u8::<4>(r2v), vaddq_u8(qh2, qh2), mask10),
                                bit_u8(vandq_u8(r3v, mask0f), vshlq_n_u8::<2>(qh3), mask10),
                                bit_u8(vshrq_n_u8::<4>(r3v), vaddq_u8(qh3, qh3), mask10),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l1, $sh2, $sh3, $xt0, $xt1, $lut_b, off_h + 32, sl_h + 2);

                            let r0v = vld1q_u8($blk0.add((g0 + 2) * 16));
                            let r1v = vld1q_u8($blk1.add((g0 + 2) * 16));
                            let r2v = vld1q_u8($blk2.add((g0 + 2) * 16));
                            let r3v = vld1q_u8($blk3.add((g0 + 2) * 16));
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                bit_u8(vandq_u8(r0v, mask0f), qh0, mask10),
                                bit_u8(vshrq_n_u8::<4>(r0v), vshrq_n_u8::<1>(qh0), mask10),
                                bit_u8(vandq_u8(r1v, mask0f), qh1, mask10),
                                bit_u8(vshrq_n_u8::<4>(r1v), vshrq_n_u8::<1>(qh1), mask10),
                                bit_u8(vandq_u8(r2v, mask0f), qh2, mask10),
                                bit_u8(vshrq_n_u8::<4>(r2v), vshrq_n_u8::<1>(qh2), mask10),
                                bit_u8(vandq_u8(r3v, mask0f), qh3, mask10),
                                bit_u8(vshrq_n_u8::<4>(r3v), vshrq_n_u8::<1>(qh3), mask10),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l2, $sh4, $sh5, $xt0, $xt1, $lut_b, off_h + 64, sl_h + 4);

                            let r0v = vld1q_u8($blk0.add((g0 + 3) * 16));
                            let r1v = vld1q_u8($blk1.add((g0 + 3) * 16));
                            let r2v = vld1q_u8($blk2.add((g0 + 3) * 16));
                            let r3v = vld1q_u8($blk3.add((g0 + 3) * 16));
                            dot32_r4!(a0, a1, a2, a3, b0, b1, b2, b3,
                                bit_u8(vandq_u8(r0v, mask0f), vshrq_n_u8::<2>(qh0), mask10),
                                bit_u8(vshrq_n_u8::<4>(r0v), vshrq_n_u8::<3>(qh0), mask10),
                                bit_u8(vandq_u8(r1v, mask0f), vshrq_n_u8::<2>(qh1), mask10),
                                bit_u8(vshrq_n_u8::<4>(r1v), vshrq_n_u8::<3>(qh1), mask10),
                                bit_u8(vandq_u8(r2v, mask0f), vshrq_n_u8::<2>(qh2), mask10),
                                bit_u8(vshrq_n_u8::<4>(r2v), vshrq_n_u8::<3>(qh2), mask10),
                                bit_u8(vandq_u8(r3v, mask0f), vshrq_n_u8::<2>(qh3), mask10),
                                bit_u8(vshrq_n_u8::<4>(r3v), vshrq_n_u8::<3>(qh3), mask10),
                                $tw8_0, $tw8_1, $tw8_2, $tw8_3, $tw0, $tw1, $tw2, $tw3,
                                $l3, $sh6, $sh7, $xt0, $xt1, $lut_b, off_h + 96, sl_h + 6);
                        }
                        _ => unreachable!(),
                    }

                    let p01 = vpaddq_s32(vaddq_s32(a0, b0), vaddq_s32(a1, b1));
                    let p23 = vpaddq_s32(vaddq_s32(a2, b2), vaddq_s32(a3, b3));
                    let d4 = vcvtq_f32_s32(vpaddq_s32(p01, p23));
                    let xs = vdupq_n_f32(*x_scales.get_unchecked(g_idx));
                    let ws4 = vld1q_f32(sc_p);
                    sc_p = sc_p.add(4);
                    sum4 = vfmaq_f32(sum4, vmulq_f32(d4, xs), ws4);
                }};
            }

            for b in 0..nb {
                let blk0 = p;
                let blk1 = p.add(stride);
                let blk2 = p.add(stride * 2);
                let blk3 = p.add(stride * 3);
                p = p.add(block4_stride);
                let z8 = vdup_n_u8(0);
                let tw8_0 = if !USE_LUT { vld1_u8(blk0.add(q_bytes)) } else { z8 };
                let tw8_1 = if !USE_LUT { vld1_u8(blk1.add(q_bytes)) } else { z8 };
                let tw8_2 = if !USE_LUT { vld1_u8(blk2.add(q_bytes)) } else { z8 };
                let tw8_3 = if !USE_LUT { vld1_u8(blk3.add(q_bytes)) } else { z8 };
                let tw0 = if USE_LUT { std::ptr::read_unaligned(blk0.add(q_bytes) as *const u64) } else { 0u64 };
                let tw1 = if USE_LUT { std::ptr::read_unaligned(blk1.add(q_bytes) as *const u64) } else { 0u64 };
                let tw2 = if USE_LUT { std::ptr::read_unaligned(blk2.add(q_bytes) as *const u64) } else { 0u64 };
                let tw3 = if USE_LUT { std::ptr::read_unaligned(blk3.add(q_bytes) as *const u64) } else { 0u64 };
                let xt0 = x_t0.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                let xt1 = x_t1.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                let lut_b = if USE_LUT { x_lut.add(b << 12) } else { x_lut };
                run_half_r4!(b, blk0, blk1, blk2, blk3, tw8_0, tw8_1, tw8_2, tw8_3, tw0, tw1, tw2, tw3, xt0, xt1, lut_b, 0, 0, 1, 2, 3, 0, 4, 8, 12, 16, 20, 24, 28);
                run_half_r4!(b, blk0, blk1, blk2, blk3, tw8_0, tw8_1, tw8_2, tw8_3, tw0, tw1, tw2, tw3, xt0, xt1, lut_b, 1, 4, 5, 6, 7, 32, 36, 40, 44, 48, 52, 56, 60);
            }

            vst1q_f32(out_slice.as_mut_ptr().add(r - r0), sum4);
            r += 4;
        }
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn dispatch_g128_r4_sdot(
        layer: &HTwistGroupedDotMatrix,
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: *const i8,
        use_lut: bool,
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        match (layer.mat.k_bits, use_lut) {
            (2, false) => worker_grouped_g128_r4_sdot::<2, false>(layer, x_t0, x_t1, x_lut, x_scales, out_slice, r0, r1),
            (2, true)  => worker_grouped_g128_r4_sdot::<2, true>(layer, x_t0, x_t1, x_lut, x_scales, out_slice, r0, r1),
            (3, false) => worker_grouped_g128_r4_sdot::<3, false>(layer, x_t0, x_t1, x_lut, x_scales, out_slice, r0, r1),
            (3, true)  => worker_grouped_g128_r4_sdot::<3, true>(layer, x_t0, x_t1, x_lut, x_scales, out_slice, r0, r1),
            (4, false) => worker_grouped_g128_r4_sdot::<4, false>(layer, x_t0, x_t1, x_lut, x_scales, out_slice, r0, r1),
            (4, true)  => worker_grouped_g128_r4_sdot::<4, true>(layer, x_t0, x_t1, x_lut, x_scales, out_slice, r0, r1),
            (5, false) => worker_grouped_g128_r4_sdot::<5, false>(layer, x_t0, x_t1, x_lut, x_scales, out_slice, r0, r1),
            (5, true)  => worker_grouped_g128_r4_sdot::<5, true>(layer, x_t0, x_t1, x_lut, x_scales, out_slice, r0, r1),
            _ => unreachable!(),
        }
    }

    /// Dispatch prebuilt `x_tw_lut` decode on `G128` rows `[r0..r1)`, finishing any `< 4`-row remainder
    /// via `worker_grouped_g128_sdot`.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn dispatch_g128_sdot_with_lut(
        layer: &HTwistGroupedDotMatrix,
        x_lut: *const i8,
        sum_lut: *const i16,
        raw_u: bool,
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        if layer.mat.k_bits == 1 {
            worker_grouped_g128_sdot::<1, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1);
            return;
        }
        if layer.mat.k_bits == K_BITS_F24 {
            let xt_b = [x_t0];
            let xs_b = [x_scales];
            worker_grouped_polytope_sdot::<24, false, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1);
            return;
        }
        if layer.mat.k_bits == K_BITS_F600 {
            let xt_b = [x_t0];
            let xs_b = [x_scales];
            worker_grouped_polytope_sdot::<60, false, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1);
            return;
        }
        if layer.mat.k_bits == K_BITS_C2G_O15 {
            let xt_b = [x_t0];
            let xs_b = [x_scales];
            worker_grouped_polytope_sdot::<102, false, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1);
            return;
        }
        if layer.mat.k_bits == K_BITS_C3G_O15 {
            let xt_b = [x_t0];
            let xs_b = [x_scales];
            worker_grouped_polytope_sdot::<103, false, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1);
            return;
        }
        let done_r = match (layer.mat.k_bits, raw_u) {
            (2, true) => worker_grouped_g128_sdot_lut::<2, true>(layer, x_lut, sum_lut, x_scales, out_slice, r0, r1),
            (2, false) => worker_grouped_g128_sdot_lut::<2, false>(layer, x_lut, sum_lut, x_scales, out_slice, r0, r1),
            (3, true) => worker_grouped_g128_sdot_lut::<3, true>(layer, x_lut, sum_lut, x_scales, out_slice, r0, r1),
            (3, false) => worker_grouped_g128_sdot_lut::<3, false>(layer, x_lut, sum_lut, x_scales, out_slice, r0, r1),
            (4, true) => worker_grouped_g128_sdot_lut::<4, true>(layer, x_lut, sum_lut, x_scales, out_slice, r0, r1),
            (4, false) => worker_grouped_g128_sdot_lut::<4, false>(layer, x_lut, sum_lut, x_scales, out_slice, r0, r1),
            (5, true) => worker_grouped_g128_sdot_lut::<5, true>(layer, x_lut, sum_lut, x_scales, out_slice, r0, r1),
            (5, false) => worker_grouped_g128_sdot_lut::<5, false>(layer, x_lut, sum_lut, x_scales, out_slice, r0, r1),
            _ => unreachable!(),
        };
        if done_r < r1 {
            let tail = &mut out_slice[done_r - r0..];
            match layer.mat.k_bits {
                2 => worker_grouped_g128_sdot::<2, true>(layer, x_t0, x_t1, x_scales, tail, done_r, r1),
                3 => worker_grouped_g128_sdot::<3, true>(layer, x_t0, x_t1, x_scales, tail, done_r, r1),
                4 => worker_grouped_g128_sdot::<4, true>(layer, x_t0, x_t1, x_scales, tail, done_r, r1),
                5 => worker_grouped_g128_sdot::<5, true>(layer, x_t0, x_t1, x_scales, tail, done_r, r1),
                _ => unreachable!(),
            }
        }
    }

    /// Per-128-weight-group fused float decode worker (`group_chunks == 32`, 2 groups per 256-weight super-block).
    /// - `XSIDE=true` (A7 fast path): zero-spill 4-row unrolled NEON `sdot` kernel sharing `x0`/`x1` loads across
    ///   4 rows, using `vqtbl1q_s8` (K=2..4) / 4-pipe `add+sub` (K=5), 1-cycle `cmtst_u8`, single `vld1_u8` twist
    ///   loads, explicit unrolled halves, and 3-op `vpaddq_s32` 4-row parallel reduction!
    /// - `XSIDE=false` (A8 w-side): zero-spill 2-row NEON `sdot` kernel.
    #[target_feature(enable = "dotprod")]
    pub unsafe fn worker_grouped_g128_sdot<const K: u8, const XSIDE: bool>(
        layer: &HTwistGroupedDotMatrix,
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let mask0f = vdupq_n_u8(0x0F);
        let mask03 = vdupq_n_u8(0x03);
        let mask04 = vdupq_n_u8(0x04);
        let mask10 = vdupq_n_u8(0x10);
        let c31 = vdupq_n_s8(31);
        let q_lut = match K {
            1 => vld1q_s8(Q_LUT_K1.as_ptr()),
            2 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };
        let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
        let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());

        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;

        macro_rules! u_to_q {
            ($u:expr) => {{
                if K == 5 {
                    let us = vreinterpretq_s8_u8($u);
                    vsubq_s8(vaddq_s8(us, us), c31)
                } else {
                    vqtbl1q_s8(q_lut, $u)
                }
            }};
        }

        // Zero-spill 4-row XSIDE 16-weight step:
        // Shares `x0`/`x1` loads across 4 rows while processing one row's temporaries at a time
        // so peak live NEON registers stay <= 25 (ZERO stack spills for K=2, 3, 4, AND 5!).
        macro_rules! dot16_xside_4r {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr,
             $u0:expr, $u1:expr, $u2:expr, $u3:expr,
             $tw8_0:expr, $tw8_1:expr, $tw8_2:expr, $tw8_3:expr,
             $lane:literal, $cm:expr, $xt0:expr, $xt1:expr, $off:expr) => {{
                let x0 = vld1q_s8($xt0.add($off));
                let x1 = vld1q_s8($xt1.add($off));
                {
                    let q = u_to_q!($u0);
                    let xv = vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_0), $cm), x1, x0);
                    $a0 = vdotq_s32($a0, q, xv);
                }
                {
                    let q = u_to_q!($u1);
                    let xv = vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_1), $cm), x1, x0);
                    $a1 = vdotq_s32($a1, q, xv);
                }
                {
                    let q = u_to_q!($u2);
                    let xv = vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_2), $cm), x1, x0);
                    $a2 = vdotq_s32($a2, q, xv);
                }
                {
                    let q = u_to_q!($u3);
                    let xv = vbslq_s8(cmtst_u8(vdupq_lane_u8::<$lane>($tw8_3), $cm), x1, x0);
                    $a3 = vdotq_s32($a3, q, xv);
                }
            }};
        }

        macro_rules! dot32_xside_4r {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr,
             $u0a:expr, $u0b:expr, $u1a:expr, $u1b:expr,
             $u2a:expr, $u2b:expr, $u3a:expr, $u3b:expr,
             $tw8_0:expr, $tw8_1:expr, $tw8_2:expr, $tw8_3:expr,
             $lane:literal, $xt0:expr, $xt1:expr, $off:expr) => {{
                dot16_xside_4r!($a0, $a1, $a2, $a3, $u0a, $u1a, $u2a, $u3a, $tw8_0, $tw8_1, $tw8_2, $tw8_3, $lane, cm0, $xt0, $xt1, $off);
                dot16_xside_4r!($a0, $a1, $a2, $a3, $u0b, $u1b, $u2b, $u3b, $tw8_0, $tw8_1, $tw8_2, $tw8_3, $lane, cm1, $xt0, $xt1, $off + 16);
            }};
        }

        macro_rules! dot32_xside_2r_fast {
            ($a0:expr, $a1:expr, $b0:expr, $b1:expr,
             $ua0:expr, $ua1:expr, $ub0:expr, $ub1:expr,
             $tw_a:expr, $tw_b:expr, $xt0:expr, $xt1:expr, $off:expr) => {{
                {
                    let x0 = vld1q_s8($xt0.add($off));
                    let x1 = vld1q_s8($xt1.add($off));
                    let qa = u_to_q!($ua0);
                    let qb = u_to_q!($ub0);
                    let xva = vbslq_s8(cmtst_u8($tw_a, cm0), x1, x0);
                    let xvb = vbslq_s8(cmtst_u8($tw_b, cm0), x1, x0);
                    $a0 = vdotq_s32($a0, qa, xva);
                    $b0 = vdotq_s32($b0, qb, xvb);
                }
                {
                    let x0 = vld1q_s8($xt0.add($off + 16));
                    let x1 = vld1q_s8($xt1.add($off + 16));
                    let qa = u_to_q!($ua1);
                    let qb = u_to_q!($ub1);
                    let xva = vbslq_s8(cmtst_u8($tw_a, cm1), x1, x0);
                    let xvb = vbslq_s8(cmtst_u8($tw_b, cm1), x1, x0);
                    $a1 = vdotq_s32($a1, qa, xva);
                    $b1 = vdotq_s32($b1, qb, xvb);
                }
            }};
        }

        macro_rules! dot32_wside_2r_fast {
            ($a0:expr, $a1:expr, $b0:expr, $b1:expr,
             $ua0:expr, $ua1:expr, $ub0:expr, $ub1:expr,
             $tw_a:expr, $tw_b:expr, $xt0:expr, $off:expr) => {{
                let x_lo = vld1q_s8($xt0.add($off));
                let x_hi = vld1q_s8($xt0.add($off + 16));
                {
                    let qa0 = u_to_q!($ua0);
                    let qa1 = u_to_q!($ua1);
                    let eva = vuzp1q_s8(qa0, qa1);
                    let oda = vuzp2q_s8(qa0, qa1);
                    let wa0 = vbslq_s8(cmtst_u8($tw_a, cm0), vzip1q_s8(vsubq_s8(oda, eva), vnegq_s8(vaddq_s8(eva, oda))), qa0);
                    let wa1 = vbslq_s8(cmtst_u8($tw_a, cm1), vzip2q_s8(vsubq_s8(oda, eva), vnegq_s8(vaddq_s8(eva, oda))), qa1);
                    $a0 = vdotq_s32($a0, wa0, x_lo);
                    $a1 = vdotq_s32($a1, wa1, x_hi);
                }
                {
                    let qb0 = u_to_q!($ub0);
                    let qb1 = u_to_q!($ub1);
                    let evb = vuzp1q_s8(qb0, qb1);
                    let odb = vuzp2q_s8(qb0, qb1);
                    let wb0 = vbslq_s8(cmtst_u8($tw_b, cm0), vzip1q_s8(vsubq_s8(odb, evb), vnegq_s8(vaddq_s8(evb, odb))), qb0);
                    let wb1 = vbslq_s8(cmtst_u8($tw_b, cm1), vzip2q_s8(vsubq_s8(odb, evb), vnegq_s8(vaddq_s8(evb, odb))), qb1);
                    $b0 = vdotq_s32($b0, wb0, x_lo);
                    $b1 = vdotq_s32($b1, wb1, x_hi);
                }
            }};
        }

        macro_rules! dot32_2r {
            ($a0:expr, $a1:expr, $b0:expr, $b1:expr,
             $ua0:expr, $ua1:expr, $ub0:expr, $ub1:expr,
             $tw_a:expr, $tw_b:expr, $xt0:expr, $xt1:expr, $off:expr) => {{
                if XSIDE {
                    dot32_xside_2r_fast!($a0, $a1, $b0, $b1, $ua0, $ua1, $ub0, $ub1, $tw_a, $tw_b, $xt0, $xt1, $off);
                } else {
                    dot32_wside_2r_fast!($a0, $a1, $b0, $b1, $ua0, $ua1, $ub0, $ub1, $tw_a, $tw_b, $xt0, $off);
                }
            }};
        }

        let mut r = r0;
        let full_blocks = (ng / 2).min(nb);
        // Use 4-row unroll for K=2,4,5 (K=2,4 zero-spill; K=5 lm_head is DDR5-streaming & wins on 4-row)
        // and zero-spill low-shift 2-row unroll for K=3 (where 4-row spilled sum4 to stack!).
        if XSIDE && K >= 2 && K != 3 {
            while r + 3 < r1 {
                let row0 = mat.data.as_ptr().add(r * row_stride);
                let row1 = row0.add(row_stride);
                let row2 = row1.add(row_stride);
                let row3 = row2.add(row_stride);
                let sc0 = layer.group_scales.as_ptr().add(r * ng);
                let sc1 = sc0.add(ng);
                let sc2 = sc1.add(ng);
                let sc3 = sc2.add(ng);
                let mut sum4 = vdupq_n_f32(0.0);

                macro_rules! run_half_4r_unchecked {
                    ($b:expr, $blk0:expr, $blk1:expr, $blk2:expr, $blk3:expr,
                     $tw8_0:expr, $tw8_1:expr, $tw8_2:expr, $tw8_3:expr,
                     $xt0:expr, $xt1:expr, $h:literal, $l0:literal, $l1:literal, $l2:literal, $l3:literal) => {{
                        let g_idx = $b * 2 + $h;
                        let mut a0 = vdupq_n_s32(0);
                        let mut a1 = vdupq_n_s32(0);
                        let mut a2 = vdupq_n_s32(0);
                        let mut a3 = vdupq_n_s32(0);
                        let off_h = $h * 128;

                        match K {
                            2 => {
                                let r0a = vld1q_u8($blk0.add(($h * 2) * 16));
                                let r1a = vld1q_u8($blk1.add(($h * 2) * 16));
                                let r2a = vld1q_u8($blk2.add(($h * 2) * 16));
                                let r3a = vld1q_u8($blk3.add(($h * 2) * 16));
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vandq_u8(r0a, mask03), vandq_u8(vshrq_n_u8::<2>(r0a), mask03),
                                    vandq_u8(r1a, mask03), vandq_u8(vshrq_n_u8::<2>(r1a), mask03),
                                    vandq_u8(r2a, mask03), vandq_u8(vshrq_n_u8::<2>(r2a), mask03),
                                    vandq_u8(r3a, mask03), vandq_u8(vshrq_n_u8::<2>(r3a), mask03),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l0, $xt0, $xt1, off_h);
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vandq_u8(vshrq_n_u8::<4>(r0a), mask03), vshrq_n_u8::<6>(r0a),
                                    vandq_u8(vshrq_n_u8::<4>(r1a), mask03), vshrq_n_u8::<6>(r1a),
                                    vandq_u8(vshrq_n_u8::<4>(r2a), mask03), vshrq_n_u8::<6>(r2a),
                                    vandq_u8(vshrq_n_u8::<4>(r3a), mask03), vshrq_n_u8::<6>(r3a),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l1, $xt0, $xt1, off_h + 32);

                                let r0b = vld1q_u8($blk0.add(($h * 2 + 1) * 16));
                                let r1b = vld1q_u8($blk1.add(($h * 2 + 1) * 16));
                                let r2b = vld1q_u8($blk2.add(($h * 2 + 1) * 16));
                                let r3b = vld1q_u8($blk3.add(($h * 2 + 1) * 16));
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vandq_u8(r0b, mask03), vandq_u8(vshrq_n_u8::<2>(r0b), mask03),
                                    vandq_u8(r1b, mask03), vandq_u8(vshrq_n_u8::<2>(r1b), mask03),
                                    vandq_u8(r2b, mask03), vandq_u8(vshrq_n_u8::<2>(r2b), mask03),
                                    vandq_u8(r3b, mask03), vandq_u8(vshrq_n_u8::<2>(r3b), mask03),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l2, $xt0, $xt1, off_h + 64);
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vandq_u8(vshrq_n_u8::<4>(r0b), mask03), vshrq_n_u8::<6>(r0b),
                                    vandq_u8(vshrq_n_u8::<4>(r1b), mask03), vshrq_n_u8::<6>(r1b),
                                    vandq_u8(vshrq_n_u8::<4>(r2b), mask03), vshrq_n_u8::<6>(r2b),
                                    vandq_u8(vshrq_n_u8::<4>(r3b), mask03), vshrq_n_u8::<6>(r3b),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l3, $xt0, $xt1, off_h + 96);
                            }
                            3 => {
                                let qh0 = vld1q_u8($blk0.add(64 + $h * 16));
                                let qh1 = vld1q_u8($blk1.add(64 + $h * 16));
                                let qh2 = vld1q_u8($blk2.add(64 + $h * 16));
                                let qh3 = vld1q_u8($blk3.add(64 + $h * 16));

                                let r0a = vld1q_u8($blk0.add(($h * 2) * 16));
                                let r1a = vld1q_u8($blk1.add(($h * 2) * 16));
                                let r2a = vld1q_u8($blk2.add(($h * 2) * 16));
                                let r3a = vld1q_u8($blk3.add(($h * 2) * 16));
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vbslq_u8(mask04, vshlq_n_u8::<2>(qh0), vandq_u8(r0a, mask03)),
                                    vbslq_u8(mask04, vshlq_n_u8::<1>(qh0), vandq_u8(vshrq_n_u8::<2>(r0a), mask03)),
                                    vbslq_u8(mask04, vshlq_n_u8::<2>(qh1), vandq_u8(r1a, mask03)),
                                    vbslq_u8(mask04, vshlq_n_u8::<1>(qh1), vandq_u8(vshrq_n_u8::<2>(r1a), mask03)),
                                    vbslq_u8(mask04, vshlq_n_u8::<2>(qh2), vandq_u8(r2a, mask03)),
                                    vbslq_u8(mask04, vshlq_n_u8::<1>(qh2), vandq_u8(vshrq_n_u8::<2>(r2a), mask03)),
                                    vbslq_u8(mask04, vshlq_n_u8::<2>(qh3), vandq_u8(r3a, mask03)),
                                    vbslq_u8(mask04, vshlq_n_u8::<1>(qh3), vandq_u8(vshrq_n_u8::<2>(r3a), mask03)),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l0, $xt0, $xt1, off_h);
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vbslq_u8(mask04, qh0, vandq_u8(vshrq_n_u8::<4>(r0a), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<1>(qh0), vshrq_n_u8::<6>(r0a)),
                                    vbslq_u8(mask04, qh1, vandq_u8(vshrq_n_u8::<4>(r1a), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<1>(qh1), vshrq_n_u8::<6>(r1a)),
                                    vbslq_u8(mask04, qh2, vandq_u8(vshrq_n_u8::<4>(r2a), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<1>(qh2), vshrq_n_u8::<6>(r2a)),
                                    vbslq_u8(mask04, qh3, vandq_u8(vshrq_n_u8::<4>(r3a), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<1>(qh3), vshrq_n_u8::<6>(r3a)),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l1, $xt0, $xt1, off_h + 32);

                                let r0b = vld1q_u8($blk0.add(($h * 2 + 1) * 16));
                                let r1b = vld1q_u8($blk1.add(($h * 2 + 1) * 16));
                                let r2b = vld1q_u8($blk2.add(($h * 2 + 1) * 16));
                                let r3b = vld1q_u8($blk3.add(($h * 2 + 1) * 16));
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vbslq_u8(mask04, vshrq_n_u8::<2>(qh0), vandq_u8(r0b, mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<3>(qh0), vandq_u8(vshrq_n_u8::<2>(r0b), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<2>(qh1), vandq_u8(r1b, mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<3>(qh1), vandq_u8(vshrq_n_u8::<2>(r1b), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<2>(qh2), vandq_u8(r2b, mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<3>(qh2), vandq_u8(vshrq_n_u8::<2>(r2b), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<2>(qh3), vandq_u8(r3b, mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<3>(qh3), vandq_u8(vshrq_n_u8::<2>(r3b), mask03)),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l2, $xt0, $xt1, off_h + 64);
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vbslq_u8(mask04, vshrq_n_u8::<4>(qh0), vandq_u8(vshrq_n_u8::<4>(r0b), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<5>(qh0), vshrq_n_u8::<6>(r0b)),
                                    vbslq_u8(mask04, vshrq_n_u8::<4>(qh1), vandq_u8(vshrq_n_u8::<4>(r1b), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<5>(qh1), vshrq_n_u8::<6>(r1b)),
                                    vbslq_u8(mask04, vshrq_n_u8::<4>(qh2), vandq_u8(vshrq_n_u8::<4>(r2b), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<5>(qh2), vshrq_n_u8::<6>(r2b)),
                                    vbslq_u8(mask04, vshrq_n_u8::<4>(qh3), vandq_u8(vshrq_n_u8::<4>(r3b), mask03)),
                                    vbslq_u8(mask04, vshrq_n_u8::<5>(qh3), vshrq_n_u8::<6>(r3b)),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l3, $xt0, $xt1, off_h + 96);
                            }
                            4 => {
                                let g0 = $h * 4;
                                macro_rules! k4_step_4r {
                                    ($sub:literal, $lane:literal) => {{
                                        let r0v = vld1q_u8($blk0.add((g0 + $sub) * 16));
                                        let r1v = vld1q_u8($blk1.add((g0 + $sub) * 16));
                                        let r2v = vld1q_u8($blk2.add((g0 + $sub) * 16));
                                        let r3v = vld1q_u8($blk3.add((g0 + $sub) * 16));
                                        dot32_xside_4r!(a0, a1, a2, a3,
                                            vandq_u8(r0v, mask0f), vshrq_n_u8::<4>(r0v),
                                            vandq_u8(r1v, mask0f), vshrq_n_u8::<4>(r1v),
                                            vandq_u8(r2v, mask0f), vshrq_n_u8::<4>(r2v),
                                            vandq_u8(r3v, mask0f), vshrq_n_u8::<4>(r3v),
                                            $tw8_0, $tw8_1, $tw8_2, $tw8_3, $lane, $xt0, $xt1, off_h + $sub * 32);
                                    }};
                                }
                                k4_step_4r!(0, $l0);
                                k4_step_4r!(1, $l1);
                                k4_step_4r!(2, $l2);
                                k4_step_4r!(3, $l3);
                            }
                            5 => {
                                let g0 = $h * 4;
                                let qh0 = vld1q_u8($blk0.add(128 + $h * 16));
                                let qh1 = vld1q_u8($blk1.add(128 + $h * 16));
                                let qh2 = vld1q_u8($blk2.add(128 + $h * 16));
                                let qh3 = vld1q_u8($blk3.add(128 + $h * 16));

                                let r0v = vld1q_u8($blk0.add(g0 * 16));
                                let r1v = vld1q_u8($blk1.add(g0 * 16));
                                let r2v = vld1q_u8($blk2.add(g0 * 16));
                                let r3v = vld1q_u8($blk3.add(g0 * 16));
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vbslq_u8(mask10, vshlq_n_u8::<4>(qh0), vandq_u8(r0v, mask0f)),
                                    vbslq_u8(mask10, vshlq_n_u8::<3>(qh0), vshrq_n_u8::<4>(r0v)),
                                    vbslq_u8(mask10, vshlq_n_u8::<4>(qh1), vandq_u8(r1v, mask0f)),
                                    vbslq_u8(mask10, vshlq_n_u8::<3>(qh1), vshrq_n_u8::<4>(r1v)),
                                    vbslq_u8(mask10, vshlq_n_u8::<4>(qh2), vandq_u8(r2v, mask0f)),
                                    vbslq_u8(mask10, vshlq_n_u8::<3>(qh2), vshrq_n_u8::<4>(r2v)),
                                    vbslq_u8(mask10, vshlq_n_u8::<4>(qh3), vandq_u8(r3v, mask0f)),
                                    vbslq_u8(mask10, vshlq_n_u8::<3>(qh3), vshrq_n_u8::<4>(r3v)),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l0, $xt0, $xt1, off_h);

                                let r0v = vld1q_u8($blk0.add((g0 + 1) * 16));
                                let r1v = vld1q_u8($blk1.add((g0 + 1) * 16));
                                let r2v = vld1q_u8($blk2.add((g0 + 1) * 16));
                                let r3v = vld1q_u8($blk3.add((g0 + 1) * 16));
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vbslq_u8(mask10, vshlq_n_u8::<2>(qh0), vandq_u8(r0v, mask0f)),
                                    vbslq_u8(mask10, vshlq_n_u8::<1>(qh0), vshrq_n_u8::<4>(r0v)),
                                    vbslq_u8(mask10, vshlq_n_u8::<2>(qh1), vandq_u8(r1v, mask0f)),
                                    vbslq_u8(mask10, vshlq_n_u8::<1>(qh1), vshrq_n_u8::<4>(r1v)),
                                    vbslq_u8(mask10, vshlq_n_u8::<2>(qh2), vandq_u8(r2v, mask0f)),
                                    vbslq_u8(mask10, vshlq_n_u8::<1>(qh2), vshrq_n_u8::<4>(r2v)),
                                    vbslq_u8(mask10, vshlq_n_u8::<2>(qh3), vandq_u8(r3v, mask0f)),
                                    vbslq_u8(mask10, vshlq_n_u8::<1>(qh3), vshrq_n_u8::<4>(r3v)),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l1, $xt0, $xt1, off_h + 32);

                                let r0v = vld1q_u8($blk0.add((g0 + 2) * 16));
                                let r1v = vld1q_u8($blk1.add((g0 + 2) * 16));
                                let r2v = vld1q_u8($blk2.add((g0 + 2) * 16));
                                let r3v = vld1q_u8($blk3.add((g0 + 2) * 16));
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vbslq_u8(mask10, qh0, vandq_u8(r0v, mask0f)),
                                    vbslq_u8(mask10, vshrq_n_u8::<1>(qh0), vshrq_n_u8::<4>(r0v)),
                                    vbslq_u8(mask10, qh1, vandq_u8(r1v, mask0f)),
                                    vbslq_u8(mask10, vshrq_n_u8::<1>(qh1), vshrq_n_u8::<4>(r1v)),
                                    vbslq_u8(mask10, qh2, vandq_u8(r2v, mask0f)),
                                    vbslq_u8(mask10, vshrq_n_u8::<1>(qh2), vshrq_n_u8::<4>(r2v)),
                                    vbslq_u8(mask10, qh3, vandq_u8(r3v, mask0f)),
                                    vbslq_u8(mask10, vshrq_n_u8::<1>(qh3), vshrq_n_u8::<4>(r3v)),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l2, $xt0, $xt1, off_h + 64);

                                let r0v = vld1q_u8($blk0.add((g0 + 3) * 16));
                                let r1v = vld1q_u8($blk1.add((g0 + 3) * 16));
                                let r2v = vld1q_u8($blk2.add((g0 + 3) * 16));
                                let r3v = vld1q_u8($blk3.add((g0 + 3) * 16));
                                dot32_xside_4r!(a0, a1, a2, a3,
                                    vbslq_u8(mask10, vshrq_n_u8::<2>(qh0), vandq_u8(r0v, mask0f)),
                                    vbslq_u8(mask10, vshrq_n_u8::<3>(qh0), vshrq_n_u8::<4>(r0v)),
                                    vbslq_u8(mask10, vshrq_n_u8::<2>(qh1), vandq_u8(r1v, mask0f)),
                                    vbslq_u8(mask10, vshrq_n_u8::<3>(qh1), vshrq_n_u8::<4>(r1v)),
                                    vbslq_u8(mask10, vshrq_n_u8::<2>(qh2), vandq_u8(r2v, mask0f)),
                                    vbslq_u8(mask10, vshrq_n_u8::<3>(qh2), vshrq_n_u8::<4>(r2v)),
                                    vbslq_u8(mask10, vshrq_n_u8::<2>(qh3), vandq_u8(r3v, mask0f)),
                                    vbslq_u8(mask10, vshrq_n_u8::<3>(qh3), vshrq_n_u8::<4>(r3v)),
                                    $tw8_0, $tw8_1, $tw8_2, $tw8_3, $l3, $xt0, $xt1, off_h + 96);
                            }
                            _ => unreachable!(),
                        }

                        let p01 = vpaddq_s32(a0, a1);
                        let p23 = vpaddq_s32(a2, a3);
                        let d4 = vcvtq_f32_s32(vpaddq_s32(p01, p23));
                        let xs = vdupq_n_f32(*x_scales.get_unchecked(g_idx));
                        let sc_arr = [*sc0.add(g_idx), *sc1.add(g_idx), *sc2.add(g_idx), *sc3.add(g_idx)];
                        sum4 = vfmaq_f32(sum4, vmulq_f32(d4, xs), vld1q_f32(sc_arr.as_ptr()));
                    }};
                }

                for b in 0..full_blocks {
                    let blk0 = row0.add(b * stride);
                    let blk1 = row1.add(b * stride);
                    let blk2 = row2.add(b * stride);
                    let blk3 = row3.add(b * stride);
                    let tw8_0 = vld1_u8(blk0.add(q_bytes));
                    let tw8_1 = vld1_u8(blk1.add(q_bytes));
                    let tw8_2 = vld1_u8(blk2.add(q_bytes));
                    let tw8_3 = vld1_u8(blk3.add(q_bytes));
                    let xt0 = x_t0.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                    let xt1 = x_t1.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                    run_half_4r_unchecked!(b, blk0, blk1, blk2, blk3, tw8_0, tw8_1, tw8_2, tw8_3, xt0, xt1, 0, 0, 1, 2, 3);
                    run_half_4r_unchecked!(b, blk0, blk1, blk2, blk3, tw8_0, tw8_1, tw8_2, tw8_3, xt0, xt1, 1, 4, 5, 6, 7);
                }
                if full_blocks < nb && full_blocks * 2 < ng {
                    let b = full_blocks;
                    let blk0 = row0.add(b * stride);
                    let blk1 = row1.add(b * stride);
                    let blk2 = row2.add(b * stride);
                    let blk3 = row3.add(b * stride);
                    let tw8_0 = vld1_u8(blk0.add(q_bytes));
                    let tw8_1 = vld1_u8(blk1.add(q_bytes));
                    let tw8_2 = vld1_u8(blk2.add(q_bytes));
                    let tw8_3 = vld1_u8(blk3.add(q_bytes));
                    let xt0 = x_t0.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                    let xt1 = x_t1.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                    run_half_4r_unchecked!(b, blk0, blk1, blk2, blk3, tw8_0, tw8_1, tw8_2, tw8_3, xt0, xt1, 0, 0, 1, 2, 3);
                }

                vst1q_f32(out_slice.as_mut_ptr().add(r - r0), sum4);
                r += 4;
            }
        }

        while K >= 2 && r + 1 < r1 {
            let row_a = mat.data.as_ptr().add(r * row_stride);
            let row_b = mat.data.as_ptr().add((r + 1) * row_stride);
            let sc_a = layer.group_scales.as_ptr().add(r * ng);
            let sc_b = sc_a.add(ng);
            let mut sum_a = 0.0f32;
            let mut sum_b = 0.0f32;

            macro_rules! run_half_2r_unchecked {
                ($b:expr, $blk_a:expr, $blk_b:expr, $tw8_a:expr, $tw8_b:expr,
                 $xt0:expr, $xt1:expr, $h:literal, $l0:literal, $l1:literal, $l2:literal, $l3:literal) => {{
                    let g_idx = $b * 2 + $h;
                    let mut a0 = vdupq_n_s32(0);
                    let mut a1 = vdupq_n_s32(0);
                    let mut b0 = vdupq_n_s32(0);
                    let mut b1 = vdupq_n_s32(0);
                    let off_h = $h * 128;

                    match K {
                        2 => {
                            let ra0 = vld1q_u8($blk_a.add(($h * 2) * 16));
                            let rb0 = vld1q_u8($blk_b.add(($h * 2) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vandq_u8(ra0, mask03), vandq_u8(vshrq_n_u8::<2>(ra0), mask03),
                                vandq_u8(rb0, mask03), vandq_u8(vshrq_n_u8::<2>(rb0), mask03),
                                vdupq_lane_u8::<$l0>($tw8_a), vdupq_lane_u8::<$l0>($tw8_b), $xt0, $xt1, off_h);
                            dot32_2r!(a0, a1, b0, b1,
                                vandq_u8(vshrq_n_u8::<4>(ra0), mask03), vshrq_n_u8::<6>(ra0),
                                vandq_u8(vshrq_n_u8::<4>(rb0), mask03), vshrq_n_u8::<6>(rb0),
                                vdupq_lane_u8::<$l1>($tw8_a), vdupq_lane_u8::<$l1>($tw8_b), $xt0, $xt1, off_h + 32);

                            let ra1 = vld1q_u8($blk_a.add(($h * 2 + 1) * 16));
                            let rb1 = vld1q_u8($blk_b.add(($h * 2 + 1) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vandq_u8(ra1, mask03), vandq_u8(vshrq_n_u8::<2>(ra1), mask03),
                                vandq_u8(rb1, mask03), vandq_u8(vshrq_n_u8::<2>(rb1), mask03),
                                vdupq_lane_u8::<$l2>($tw8_a), vdupq_lane_u8::<$l2>($tw8_b), $xt0, $xt1, off_h + 64);
                            dot32_2r!(a0, a1, b0, b1,
                                vandq_u8(vshrq_n_u8::<4>(ra1), mask03), vshrq_n_u8::<6>(ra1),
                                vandq_u8(vshrq_n_u8::<4>(rb1), mask03), vshrq_n_u8::<6>(rb1),
                                vdupq_lane_u8::<$l3>($tw8_a), vdupq_lane_u8::<$l3>($tw8_b), $xt0, $xt1, off_h + 96);
                        }
                        3 => {
                            // Low-shift K=3 unpack: replaces 4 of 7 2-pipe shifts on `qh` with 4-pipe `vaddq_u8`!
                            let qha = vld1q_u8($blk_a.add(64 + $h * 16));
                            let qhb = vld1q_u8($blk_b.add(64 + $h * 16));
                            let qha_s1 = vaddq_u8(qha, qha);
                            let qhb_s1 = vaddq_u8(qhb, qhb);
                            let qha_s2 = vaddq_u8(qha_s1, qha_s1);
                            let qhb_s2 = vaddq_u8(qhb_s1, qhb_s1);
                            let ra0 = vld1q_u8($blk_a.add(($h * 2) * 16));
                            let rb0 = vld1q_u8($blk_b.add(($h * 2) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vorrq_u8(vandq_u8(ra0, mask03), vandq_u8(qha_s2, mask04)),
                                vorrq_u8(vandq_u8(vshrq_n_u8::<2>(ra0), mask03), vandq_u8(qha_s1, mask04)),
                                vorrq_u8(vandq_u8(rb0, mask03), vandq_u8(qhb_s2, mask04)),
                                vorrq_u8(vandq_u8(vshrq_n_u8::<2>(rb0), mask03), vandq_u8(qhb_s1, mask04)),
                                vdupq_lane_u8::<$l0>($tw8_a), vdupq_lane_u8::<$l0>($tw8_b), $xt0, $xt1, off_h);
                            dot32_2r!(a0, a1, b0, b1,
                                vorrq_u8(vandq_u8(vshrq_n_u8::<4>(ra0), mask03), vandq_u8(qha, mask04)),
                                vorrq_u8(vshrq_n_u8::<6>(ra0), vandq_u8(vshrq_n_u8::<1>(qha), mask04)),
                                vorrq_u8(vandq_u8(vshrq_n_u8::<4>(rb0), mask03), vandq_u8(qhb, mask04)),
                                vorrq_u8(vshrq_n_u8::<6>(rb0), vandq_u8(vshrq_n_u8::<1>(qhb), mask04)),
                                vdupq_lane_u8::<$l1>($tw8_a), vdupq_lane_u8::<$l1>($tw8_b), $xt0, $xt1, off_h + 32);

                            let qha_hi = vshrq_n_u8::<4>(qha);
                            let qhb_hi = vshrq_n_u8::<4>(qhb);
                            let qha_h1 = vaddq_u8(qha_hi, qha_hi);
                            let qhb_h1 = vaddq_u8(qhb_hi, qhb_hi);
                            let qha_h2 = vaddq_u8(qha_h1, qha_h1);
                            let qhb_h2 = vaddq_u8(qhb_h1, qhb_h1);
                            let ra1 = vld1q_u8($blk_a.add(($h * 2 + 1) * 16));
                            let rb1 = vld1q_u8($blk_b.add(($h * 2 + 1) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vorrq_u8(vandq_u8(ra1, mask03), vandq_u8(qha_h2, mask04)),
                                vorrq_u8(vandq_u8(vshrq_n_u8::<2>(ra1), mask03), vandq_u8(qha_h1, mask04)),
                                vorrq_u8(vandq_u8(rb1, mask03), vandq_u8(qhb_h2, mask04)),
                                vorrq_u8(vandq_u8(vshrq_n_u8::<2>(rb1), mask03), vandq_u8(qhb_h1, mask04)),
                                vdupq_lane_u8::<$l2>($tw8_a), vdupq_lane_u8::<$l2>($tw8_b), $xt0, $xt1, off_h + 64);
                            dot32_2r!(a0, a1, b0, b1,
                                vorrq_u8(vandq_u8(vshrq_n_u8::<4>(ra1), mask03), vandq_u8(qha_hi, mask04)),
                                vorrq_u8(vshrq_n_u8::<6>(ra1), vandq_u8(vshrq_n_u8::<1>(qha_hi), mask04)),
                                vorrq_u8(vandq_u8(vshrq_n_u8::<4>(rb1), mask03), vandq_u8(qhb_hi, mask04)),
                                vorrq_u8(vshrq_n_u8::<6>(rb1), vandq_u8(vshrq_n_u8::<1>(qhb_hi), mask04)),
                                vdupq_lane_u8::<$l3>($tw8_a), vdupq_lane_u8::<$l3>($tw8_b), $xt0, $xt1, off_h + 96);
                        }
                        4 => {
                            let g0 = $h * 4;
                            let ra0 = vld1q_u8($blk_a.add(g0 * 16));
                            let rb0 = vld1q_u8($blk_b.add(g0 * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vandq_u8(ra0, mask0f), vshrq_n_u8::<4>(ra0),
                                vandq_u8(rb0, mask0f), vshrq_n_u8::<4>(rb0),
                                vdupq_lane_u8::<$l0>($tw8_a), vdupq_lane_u8::<$l0>($tw8_b), $xt0, $xt1, off_h);
                            let ra1 = vld1q_u8($blk_a.add((g0 + 1) * 16));
                            let rb1 = vld1q_u8($blk_b.add((g0 + 1) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vandq_u8(ra1, mask0f), vshrq_n_u8::<4>(ra1),
                                vandq_u8(rb1, mask0f), vshrq_n_u8::<4>(rb1),
                                vdupq_lane_u8::<$l1>($tw8_a), vdupq_lane_u8::<$l1>($tw8_b), $xt0, $xt1, off_h + 32);
                            let ra2 = vld1q_u8($blk_a.add((g0 + 2) * 16));
                            let rb2 = vld1q_u8($blk_b.add((g0 + 2) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vandq_u8(ra2, mask0f), vshrq_n_u8::<4>(ra2),
                                vandq_u8(rb2, mask0f), vshrq_n_u8::<4>(rb2),
                                vdupq_lane_u8::<$l2>($tw8_a), vdupq_lane_u8::<$l2>($tw8_b), $xt0, $xt1, off_h + 64);
                            let ra3 = vld1q_u8($blk_a.add((g0 + 3) * 16));
                            let rb3 = vld1q_u8($blk_b.add((g0 + 3) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vandq_u8(ra3, mask0f), vshrq_n_u8::<4>(ra3),
                                vandq_u8(rb3, mask0f), vshrq_n_u8::<4>(rb3),
                                vdupq_lane_u8::<$l3>($tw8_a), vdupq_lane_u8::<$l3>($tw8_b), $xt0, $xt1, off_h + 96);
                        }
                        5 => {
                            let g0 = $h * 4;
                            let qha = vld1q_u8($blk_a.add(128 + $h * 16));
                            let qhb = vld1q_u8($blk_b.add(128 + $h * 16));
                            let ra0 = vld1q_u8($blk_a.add(g0 * 16));
                            let rb0 = vld1q_u8($blk_b.add(g0 * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vorrq_u8(vandq_u8(ra0, mask0f), vandq_u8(vshlq_n_u8::<4>(qha), mask10)),
                                vorrq_u8(vshrq_n_u8::<4>(ra0), vandq_u8(vshlq_n_u8::<3>(qha), mask10)),
                                vorrq_u8(vandq_u8(rb0, mask0f), vandq_u8(vshlq_n_u8::<4>(qhb), mask10)),
                                vorrq_u8(vshrq_n_u8::<4>(rb0), vandq_u8(vshlq_n_u8::<3>(qhb), mask10)),
                                vdupq_lane_u8::<$l0>($tw8_a), vdupq_lane_u8::<$l0>($tw8_b), $xt0, $xt1, off_h);
                            let ra1 = vld1q_u8($blk_a.add((g0 + 1) * 16));
                            let rb1 = vld1q_u8($blk_b.add((g0 + 1) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vorrq_u8(vandq_u8(ra1, mask0f), vandq_u8(vshlq_n_u8::<2>(qha), mask10)),
                                vorrq_u8(vshrq_n_u8::<4>(ra1), vandq_u8(vaddq_u8(qha, qha), mask10)),
                                vorrq_u8(vandq_u8(rb1, mask0f), vandq_u8(vshlq_n_u8::<2>(qhb), mask10)),
                                vorrq_u8(vshrq_n_u8::<4>(rb1), vandq_u8(vaddq_u8(qhb, qhb), mask10)),
                                vdupq_lane_u8::<$l1>($tw8_a), vdupq_lane_u8::<$l1>($tw8_b), $xt0, $xt1, off_h + 32);
                            let ra2 = vld1q_u8($blk_a.add((g0 + 2) * 16));
                            let rb2 = vld1q_u8($blk_b.add((g0 + 2) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vorrq_u8(vandq_u8(ra2, mask0f), vandq_u8(qha, mask10)),
                                vorrq_u8(vshrq_n_u8::<4>(ra2), vandq_u8(vshrq_n_u8::<1>(qha), mask10)),
                                vorrq_u8(vandq_u8(rb2, mask0f), vandq_u8(qhb, mask10)),
                                vorrq_u8(vshrq_n_u8::<4>(rb2), vandq_u8(vshrq_n_u8::<1>(qhb), mask10)),
                                vdupq_lane_u8::<$l2>($tw8_a), vdupq_lane_u8::<$l2>($tw8_b), $xt0, $xt1, off_h + 64);
                            let ra3 = vld1q_u8($blk_a.add((g0 + 3) * 16));
                            let rb3 = vld1q_u8($blk_b.add((g0 + 3) * 16));
                            dot32_2r!(a0, a1, b0, b1,
                                vorrq_u8(vandq_u8(ra3, mask0f), vandq_u8(vshrq_n_u8::<2>(qha), mask10)),
                                vorrq_u8(vshrq_n_u8::<4>(ra3), vandq_u8(vshrq_n_u8::<3>(qha), mask10)),
                                vorrq_u8(vandq_u8(rb3, mask0f), vandq_u8(vshrq_n_u8::<2>(qhb), mask10)),
                                vorrq_u8(vshrq_n_u8::<4>(rb3), vandq_u8(vshrq_n_u8::<3>(qhb), mask10)),
                                vdupq_lane_u8::<$l3>($tw8_a), vdupq_lane_u8::<$l3>($tw8_b), $xt0, $xt1, off_h + 96);
                        }
                        _ => unreachable!(),
                    }

                    let p_ab = vpaddq_s32(vaddq_s32(a0, a1), vaddq_s32(b0, b1));
                    let s_ab = vpaddq_s32(p_ab, p_ab);
                    let da = vgetq_lane_s32::<0>(s_ab);
                    let db = vgetq_lane_s32::<1>(s_ab);
                    let xs = *x_scales.get_unchecked(g_idx);
                    sum_a = ((da as f32) * xs).mul_add(*sc_a.add(g_idx), sum_a);
                    sum_b = ((db as f32) * xs).mul_add(*sc_b.add(g_idx), sum_b);
                }};
            }

            for b in 0..full_blocks {
                let blk_a = row_a.add(b * stride);
                let blk_b = row_b.add(b * stride);
                let tw8_a = vld1_u8(blk_a.add(q_bytes));
                let tw8_b = vld1_u8(blk_b.add(q_bytes));
                let xt0 = x_t0.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                let xt1 = if XSIDE { x_t1.as_ptr().add(b * DOT_BLOCK_WEIGHTS) } else { xt0 };
                run_half_2r_unchecked!(b, blk_a, blk_b, tw8_a, tw8_b, xt0, xt1, 0, 0, 1, 2, 3);
                run_half_2r_unchecked!(b, blk_a, blk_b, tw8_a, tw8_b, xt0, xt1, 1, 4, 5, 6, 7);
            }
            if full_blocks < nb && full_blocks * 2 < ng {
                let b = full_blocks;
                let blk_a = row_a.add(b * stride);
                let blk_b = row_b.add(b * stride);
                let tw8_a = vld1_u8(blk_a.add(q_bytes));
                let tw8_b = vld1_u8(blk_b.add(q_bytes));
                let xt0 = x_t0.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                let xt1 = if XSIDE { x_t1.as_ptr().add(b * DOT_BLOCK_WEIGHTS) } else { xt0 };
                run_half_2r_unchecked!(b, blk_a, blk_b, tw8_a, tw8_b, xt0, xt1, 0, 0, 1, 2, 3);
            }
            out_slice[r - r0] = sum_a;
            out_slice[r + 1 - r0] = sum_b;
            r += 2;
        }

        while r < r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut sum_f = 0.0f32;

            for b in 0..nb {
                let blk_ptr = row_ptr.add(b * stride);
                let tw8 = vld1_u8(blk_ptr.add(q_bytes));
                let tw_lanes = [
                    vdupq_lane_u8::<0>(tw8),
                    vdupq_lane_u8::<1>(tw8),
                    vdupq_lane_u8::<2>(tw8),
                    vdupq_lane_u8::<3>(tw8),
                    vdupq_lane_u8::<4>(tw8),
                    vdupq_lane_u8::<5>(tw8),
                    vdupq_lane_u8::<6>(tw8),
                    vdupq_lane_u8::<7>(tw8),
                ];
                let xt0 = x_t0.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                let xt1 = if XSIDE { x_t1.as_ptr().add(b * DOT_BLOCK_WEIGHTS) } else { xt0 };

                for h in 0..2usize {
                    let g_idx = b * 2 + h;
                    if g_idx >= ng {
                        break;
                    }
                    let mut a0 = vdupq_n_s32(0);
                    let mut a1 = vdupq_n_s32(0);
                    let mut a2 = vdupq_n_s32(0);
                    let mut a3 = vdupq_n_s32(0);
                    let off_h = h * 128;

                    match K {
                        1 => {
                            let mask01 = vdupq_n_u8(0x01);
                            let qh = vld1q_u8(blk_ptr.add(h * 16));
                            let u0 = vandq_u8(qh, mask01);
                            let u1 = vandq_u8(vshrq_n_u8::<1>(qh), mask01);
                            let u2 = vandq_u8(vshrq_n_u8::<2>(qh), mask01);
                            let u3 = vandq_u8(vshrq_n_u8::<3>(qh), mask01);
                            let u4 = vandq_u8(vshrq_n_u8::<4>(qh), mask01);
                            let u5 = vandq_u8(vshrq_n_u8::<5>(qh), mask01);
                            let u6 = vandq_u8(vshrq_n_u8::<6>(qh), mask01);
                            let u7 = vshrq_n_u8::<7>(qh);
                            if XSIDE {
                                dot32_q_xside!(a0, a1, u0, u1, q_lut, tw_lanes[h * 4], xt0, xt1, off_h, cm0, cm1);
                                dot32_q_xside!(a2, a3, u2, u3, q_lut, tw_lanes[h * 4 + 1], xt0, xt1, off_h + 32, cm0, cm1);
                                dot32_q_xside!(a0, a1, u4, u5, q_lut, tw_lanes[h * 4 + 2], xt0, xt1, off_h + 64, cm0, cm1);
                                dot32_q_xside!(a2, a3, u6, u7, q_lut, tw_lanes[h * 4 + 3], xt0, xt1, off_h + 96, cm0, cm1);
                            } else {
                                dot32_wside!(a0, a1, u0, u1, q_lut, tw_lanes[h * 4], xt0, off_h, cm0, cm1);
                                dot32_wside!(a2, a3, u2, u3, q_lut, tw_lanes[h * 4 + 1], xt0, off_h + 32, cm0, cm1);
                                dot32_wside!(a0, a1, u4, u5, q_lut, tw_lanes[h * 4 + 2], xt0, off_h + 64, cm0, cm1);
                                dot32_wside!(a2, a3, u6, u7, q_lut, tw_lanes[h * 4 + 3], xt0, off_h + 96, cm0, cm1);
                            }
                        }
                        2 => {
                            for sub in 0..2usize {
                                let g = h * 2 + sub;
                                let raw = vld1q_u8(blk_ptr.add(g * 16));
                                let u0 = vandq_u8(raw, mask03);
                                let u1 = vandq_u8(vshrq_n_u8::<2>(raw), mask03);
                                let u2 = vandq_u8(vshrq_n_u8::<4>(raw), mask03);
                                let u3 = vshrq_n_u8::<6>(raw);
                                let off = g * 64;
                                if XSIDE {
                                    dot32_q_xside!(a0, a1, u0, u1, q_lut, tw_lanes[g * 2], xt0, xt1, off, cm0, cm1);
                                    dot32_q_xside!(a2, a3, u2, u3, q_lut, tw_lanes[g * 2 + 1], xt0, xt1, off + 32, cm0, cm1);
                                } else {
                                    dot32_wside!(a0, a1, u0, u1, q_lut, tw_lanes[g * 2], xt0, off, cm0, cm1);
                                    dot32_wside!(a2, a3, u2, u3, q_lut, tw_lanes[g * 2 + 1], xt0, off + 32, cm0, cm1);
                                }
                            }
                        }
                        3 => {
                            let qh = vld1q_u8(blk_ptr.add(64 + h * 16));
                            let raw0 = vld1q_u8(blk_ptr.add((h * 2) * 16));
                            let u0 = vbslq_u8(mask04, vshlq_n_u8::<2>(qh), vandq_u8(raw0, mask03));
                            let u1 = vbslq_u8(mask04, vshlq_n_u8::<1>(qh), vandq_u8(vshrq_n_u8::<2>(raw0), mask03));
                            let u2 = vbslq_u8(mask04, qh, vandq_u8(vshrq_n_u8::<4>(raw0), mask03));
                            let u3 = vbslq_u8(mask04, vshrq_n_u8::<1>(qh), vshrq_n_u8::<6>(raw0));
                            if XSIDE {
                                dot32_q_xside!(a0, a1, u0, u1, q_lut, tw_lanes[h * 4], xt0, xt1, off_h, cm0, cm1);
                                dot32_q_xside!(a2, a3, u2, u3, q_lut, tw_lanes[h * 4 + 1], xt0, xt1, off_h + 32, cm0, cm1);
                            } else {
                                dot32_wside!(a0, a1, u0, u1, q_lut, tw_lanes[h * 4], xt0, off_h, cm0, cm1);
                                dot32_wside!(a2, a3, u2, u3, q_lut, tw_lanes[h * 4 + 1], xt0, off_h + 32, cm0, cm1);
                            }
                            let raw1 = vld1q_u8(blk_ptr.add((h * 2 + 1) * 16));
                            let u4 = vbslq_u8(mask04, vshrq_n_u8::<2>(qh), vandq_u8(raw1, mask03));
                            let u5 = vbslq_u8(mask04, vshrq_n_u8::<3>(qh), vandq_u8(vshrq_n_u8::<2>(raw1), mask03));
                            let u6 = vbslq_u8(mask04, vshrq_n_u8::<4>(qh), vandq_u8(vshrq_n_u8::<4>(raw1), mask03));
                            let u7 = vbslq_u8(mask04, vshrq_n_u8::<5>(qh), vshrq_n_u8::<6>(raw1));
                            if XSIDE {
                                dot32_q_xside!(a0, a1, u4, u5, q_lut, tw_lanes[h * 4 + 2], xt0, xt1, off_h + 64, cm0, cm1);
                                dot32_q_xside!(a2, a3, u6, u7, q_lut, tw_lanes[h * 4 + 3], xt0, xt1, off_h + 96, cm0, cm1);
                            } else {
                                dot32_wside!(a0, a1, u4, u5, q_lut, tw_lanes[h * 4 + 2], xt0, off_h + 64, cm0, cm1);
                                dot32_wside!(a2, a3, u6, u7, q_lut, tw_lanes[h * 4 + 3], xt0, off_h + 96, cm0, cm1);
                            }
                        }
                        4 => {
                            for sub in (0..4usize).step_by(2) {
                                let g = h * 4 + sub;
                                let raw0 = vld1q_u8(blk_ptr.add(g * 16));
                                let raw1 = vld1q_u8(blk_ptr.add((g + 1) * 16));
                                let u0 = vandq_u8(raw0, mask0f);
                                let u1 = vshrq_n_u8::<4>(raw0);
                                let u2 = vandq_u8(raw1, mask0f);
                                let u3 = vshrq_n_u8::<4>(raw1);
                                let off = g * 32;
                                if XSIDE {
                                    dot32_q_xside!(a0, a1, u0, u1, q_lut, tw_lanes[g], xt0, xt1, off, cm0, cm1);
                                    dot32_q_xside!(a2, a3, u2, u3, q_lut, tw_lanes[g + 1], xt0, xt1, off + 32, cm0, cm1);
                                } else {
                                    dot32_wside!(a0, a1, u0, u1, q_lut, tw_lanes[g], xt0, off, cm0, cm1);
                                    dot32_wside!(a2, a3, u2, u3, q_lut, tw_lanes[g + 1], xt0, off + 32, cm0, cm1);
                                }
                            }
                        }
                        5 => {
                            let qh = vld1q_u8(blk_ptr.add(128 + h * 16));
                            let g0 = h * 4;
                            let raw0 = vld1q_u8(blk_ptr.add(g0 * 16));
                            let raw1 = vld1q_u8(blk_ptr.add((g0 + 1) * 16));
                            let u0 = vbslq_u8(mask10, vshlq_n_u8::<4>(qh), vandq_u8(raw0, mask0f));
                            let u1 = vbslq_u8(mask10, vshlq_n_u8::<3>(qh), vshrq_n_u8::<4>(raw0));
                            let u2 = vbslq_u8(mask10, vshlq_n_u8::<2>(qh), vandq_u8(raw1, mask0f));
                            let u3 = vbslq_u8(mask10, vshlq_n_u8::<1>(qh), vshrq_n_u8::<4>(raw1));
                            if XSIDE {
                                dot32_k5_xside!(a0, a1, u0, u1, c31, tw_lanes[g0], xt0, xt1, off_h, cm0, cm1);
                                dot32_k5_xside!(a2, a3, u2, u3, c31, tw_lanes[g0 + 1], xt0, xt1, off_h + 32, cm0, cm1);
                            } else {
                                dot32_k5_wside!(a0, a1, u0, u1, c31, tw_lanes[g0], xt0, off_h, cm0, cm1);
                                dot32_k5_wside!(a2, a3, u2, u3, c31, tw_lanes[g0 + 1], xt0, off_h + 32, cm0, cm1);
                            }
                            let raw2 = vld1q_u8(blk_ptr.add((g0 + 2) * 16));
                            let raw3 = vld1q_u8(blk_ptr.add((g0 + 3) * 16));
                            let u4 = vbslq_u8(mask10, qh, vandq_u8(raw2, mask0f));
                            let u5 = vbslq_u8(mask10, vshrq_n_u8::<1>(qh), vshrq_n_u8::<4>(raw2));
                            let u6 = vbslq_u8(mask10, vshrq_n_u8::<2>(qh), vandq_u8(raw3, mask0f));
                            let u7 = vbslq_u8(mask10, vshrq_n_u8::<3>(qh), vshrq_n_u8::<4>(raw3));
                            if XSIDE {
                                dot32_k5_xside!(a0, a1, u4, u5, c31, tw_lanes[g0 + 2], xt0, xt1, off_h + 64, cm0, cm1);
                                dot32_k5_xside!(a2, a3, u6, u7, c31, tw_lanes[g0 + 3], xt0, xt1, off_h + 96, cm0, cm1);
                            } else {
                                dot32_k5_wside!(a0, a1, u4, u5, c31, tw_lanes[g0 + 2], xt0, off_h + 64, cm0, cm1);
                                dot32_k5_wside!(a2, a3, u6, u7, c31, tw_lanes[g0 + 3], xt0, off_h + 96, cm0, cm1);
                            }
                        }
                        _ => unreachable!(),
                    }

                    let g_dot = vaddvq_s32(vaddq_s32(vaddq_s32(a0, a1), vaddq_s32(a2, a3)));
                    sum_f += (g_dot as f32) * sc_row[g_idx] * x_scales[g_idx];
                }
            }
            out_slice[r - r0] = sum_f;
            r += 1;
        }
    }

    /// Per-32-weight-group fused float decode worker (`group_chunks == 8`, 8 groups per 256-weight super-block).
    #[target_feature(enable = "dotprod")]
    pub unsafe fn worker_grouped_g32_sdot<const K: u8, const XSIDE: bool>(
        layer: &HTwistGroupedDotMatrix,
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let mask0f = vdupq_n_u8(0x0F);
        let mask03 = vdupq_n_u8(0x03);
        let mask04 = vdupq_n_u8(0x04);
        let mask10 = vdupq_n_u8(0x10);
        let c31 = vdupq_n_s8(31);
        let q_lut = match K {
            1 => vld1q_s8(Q_LUT_K1.as_ptr()),
            2 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };
        let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
        let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());

        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;

        macro_rules! finish_g32 {
            ($sum_f:expr, $u0:expr, $u1:expr, $tw:expr, $xt0:expr, $xt1:expr, $off:expr, $g_idx:expr, $sc_row:expr, $x_scales:expr) => {{
                let mut a0 = vdupq_n_s32(0);
                let mut a1 = vdupq_n_s32(0);
                if XSIDE {
                    dot32_q_xside!(a0, a1, $u0, $u1, q_lut, $tw, $xt0, $xt1, $off, cm0, cm1);
                } else {
                    dot32_wside!(a0, a1, $u0, $u1, q_lut, $tw, $xt0, $off, cm0, cm1);
                }
                let g_dot = vaddvq_s32(vaddq_s32(a0, a1));
                $sum_f += (g_dot as f32) * $sc_row[$g_idx] * $x_scales[$g_idx];
            }};
        }

        macro_rules! finish_g32_k5 {
            ($sum_f:expr, $u0:expr, $u1:expr, $tw:expr, $xt0:expr, $xt1:expr, $off:expr, $g_idx:expr, $sc_row:expr, $x_scales:expr) => {{
                let mut a0 = vdupq_n_s32(0);
                let mut a1 = vdupq_n_s32(0);
                if XSIDE {
                    dot32_k5_xside!(a0, a1, $u0, $u1, c31, $tw, $xt0, $xt1, $off, cm0, cm1);
                } else {
                    dot32_k5_wside!(a0, a1, $u0, $u1, c31, $tw, $xt0, $off, cm0, cm1);
                }
                let g_dot = vaddvq_s32(vaddq_s32(a0, a1));
                $sum_f += (g_dot as f32) * $sc_row[$g_idx] * $x_scales[$g_idx];
            }};
        }

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut sum_f = 0.0f32;

            for b in 0..nb {
                let blk_ptr = row_ptr.add(b * stride);
                let tw8 = vld1_u8(blk_ptr.add(q_bytes));
                let tw_lanes = [
                    vdupq_lane_u8::<0>(tw8),
                    vdupq_lane_u8::<1>(tw8),
                    vdupq_lane_u8::<2>(tw8),
                    vdupq_lane_u8::<3>(tw8),
                    vdupq_lane_u8::<4>(tw8),
                    vdupq_lane_u8::<5>(tw8),
                    vdupq_lane_u8::<6>(tw8),
                    vdupq_lane_u8::<7>(tw8),
                ];
                let xt0 = x_t0.as_ptr().add(b * DOT_BLOCK_WEIGHTS);
                let xt1 = if XSIDE { x_t1.as_ptr().add(b * DOT_BLOCK_WEIGHTS) } else { xt0 };
                let g_base = b * 8;

                match K {
                    1 => {
                        let mask01 = vdupq_n_u8(0x01);
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(h * 16));
                            let us = [
                                vandq_u8(qh, mask01),
                                vandq_u8(vshrq_n_u8::<1>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<2>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<3>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<4>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<5>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<6>(qh), mask01),
                                vshrq_n_u8::<7>(qh),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                if g_base + g < ng {
                                    finish_g32!(sum_f, us[sub * 2], us[sub * 2 + 1], tw_lanes[g], xt0, xt1, g * 32, g_base + g, sc_row, x_scales);
                                }
                            }
                        }
                    }
                    2 => {
                        for pair in 0..4usize {
                            let raw = vld1q_u8(blk_ptr.add(pair * 16));
                            let u0 = vandq_u8(raw, mask03);
                            let u1 = vandq_u8(vshrq_n_u8::<2>(raw), mask03);
                            let u2 = vandq_u8(vshrq_n_u8::<4>(raw), mask03);
                            let u3 = vshrq_n_u8::<6>(raw);
                            let g0 = g_base + pair * 2;
                            if g0 < ng {
                                finish_g32!(sum_f, u0, u1, tw_lanes[pair * 2], xt0, xt1, pair * 64, g0, sc_row, x_scales);
                            }
                            if g0 + 1 < ng {
                                finish_g32!(sum_f, u2, u3, tw_lanes[pair * 2 + 1], xt0, xt1, pair * 64 + 32, g0 + 1, sc_row, x_scales);
                            }
                        }
                    }
                    3 => {
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(64 + h * 16));
                            let hs = [
                                vandq_u8(vshlq_n_u8::<2>(qh), mask04),
                                vandq_u8(vshlq_n_u8::<1>(qh), mask04),
                                vandq_u8(qh, mask04),
                                vandq_u8(vshrq_n_u8::<1>(qh), mask04),
                                vandq_u8(vshrq_n_u8::<2>(qh), mask04),
                                vandq_u8(vshrq_n_u8::<3>(qh), mask04),
                                vandq_u8(vshrq_n_u8::<4>(qh), mask04),
                                vandq_u8(vshrq_n_u8::<5>(qh), mask04),
                            ];
                            for sub in 0..2usize {
                                let raw = vld1q_u8(blk_ptr.add((h * 2 + sub) * 16));
                                let u0 = vorrq_u8(vandq_u8(raw, mask03), hs[sub * 4]);
                                let u1 = vorrq_u8(vandq_u8(vshrq_n_u8::<2>(raw), mask03), hs[sub * 4 + 1]);
                                let u2 = vorrq_u8(vandq_u8(vshrq_n_u8::<4>(raw), mask03), hs[sub * 4 + 2]);
                                let u3 = vorrq_u8(vshrq_n_u8::<6>(raw), hs[sub * 4 + 3]);
                                let g0 = g_base + h * 4 + sub * 2;
                                if g0 < ng {
                                    finish_g32!(sum_f, u0, u1, tw_lanes[h * 4 + sub * 2], xt0, xt1, h * 128 + sub * 64, g0, sc_row, x_scales);
                                }
                                if g0 + 1 < ng {
                                    finish_g32!(sum_f, u2, u3, tw_lanes[h * 4 + sub * 2 + 1], xt0, xt1, h * 128 + sub * 64 + 32, g0 + 1, sc_row, x_scales);
                                }
                            }
                        }
                    }
                    4 => {
                        for g in 0..8usize {
                            let g_idx = g_base + g;
                            if g_idx >= ng {
                                break;
                            }
                            let raw = vld1q_u8(blk_ptr.add(g * 16));
                            let u0 = vandq_u8(raw, mask0f);
                            let u1 = vshrq_n_u8::<4>(raw);
                            finish_g32!(sum_f, u0, u1, tw_lanes[g], xt0, xt1, g * 32, g_idx, sc_row, x_scales);
                        }
                    }
                    5 => {
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(128 + h * 16));
                            let hs = [
                                vandq_u8(vshlq_n_u8::<4>(qh), mask10),
                                vandq_u8(vshlq_n_u8::<3>(qh), mask10),
                                vandq_u8(vshlq_n_u8::<2>(qh), mask10),
                                vandq_u8(vshlq_n_u8::<1>(qh), mask10),
                                vandq_u8(qh, mask10),
                                vandq_u8(vshrq_n_u8::<1>(qh), mask10),
                                vandq_u8(vshrq_n_u8::<2>(qh), mask10),
                                vandq_u8(vshrq_n_u8::<3>(qh), mask10),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                let g_idx = g_base + g;
                                if g_idx >= ng {
                                    break;
                                }
                                let raw = vld1q_u8(blk_ptr.add(g * 16));
                                let u0 = vorrq_u8(vandq_u8(raw, mask0f), hs[sub * 2]);
                                let u1 = vorrq_u8(vshrq_n_u8::<4>(raw), hs[sub * 2 + 1]);
                                finish_g32_k5!(sum_f, u0, u1, tw_lanes[g], xt0, xt1, g * 32, g_idx, sc_row, x_scales);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            out_slice[r - r0] = sum_f;
        }
    }

    /// Up-to-8-token const-generic batched prefill kernel (`B ∈ 1..=8` tokens sharing every decoded
    /// weight block in NEON registers — zero runtime branches, zero register spills on 32-reg AArch64!).
    /// Unpacks `w0, w1` ONCE per 32 weights and issues `B` back-to-back `vdotq_s32` pairs!
    /// Supports `K ∈ {2, 3, 4, 5}` and both `G128` (`IS_G32 = false`) and `G32` (`IS_G32 = true`).
    #[target_feature(enable = "dotprod")]
    pub unsafe fn worker_grouped_matmat8_sdot<const K: u8, const IS_G32: bool, const B: usize>(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        debug_assert!(B >= 1 && B <= 8);
        let mat = &layer.mat;
        let mask0f = vdupq_n_u8(0x0F);
        let mask03 = vdupq_n_u8(0x03);
        let mask04 = vdupq_n_u8(0x04);
        let mask10 = vdupq_n_u8(0x10);
        let c31 = vdupq_n_s8(31);
        let q_lut = match K {
            1 => vld1q_s8(Q_LUT_K1.as_ptr()),
            2 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };
        let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
        let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());

        let nb = mat.num_blocks;
        let q_bytes = mat.qs_bytes_per_block;
        let ng = layer.num_groups;

        macro_rules! unpack_w32_from_q {
            ($q0:expr, $q1:expr, $tw_lane:expr) => {{
                let ev = vuzp1q_s8($q0, $q1);
                let od = vuzp2q_s8($q0, $q1);
                let w_ev = vsubq_s8(od, ev);
                let w_od = vnegq_s8(vaddq_s8(ev, od));
                let wt0 = vzip1q_s8(w_ev, w_od);
                let wt1 = vzip2q_s8(w_ev, w_od);
                let m0 = vtstq_u8($tw_lane, cm0);
                let m1 = vtstq_u8($tw_lane, cm1);
                (vbslq_s8(m0, wt0, $q0), vbslq_s8(m1, wt1, $q1))
            }};
        }

        macro_rules! unpack_w32 {
            ($u0:expr, $u1:expr, $tw_lane:expr) => {{
                let q0 = vqtbl1q_s8(q_lut, $u0);
                let q1 = vqtbl1q_s8(q_lut, $u1);
                unpack_w32_from_q!(q0, q1, $tw_lane)
            }};
        }

        macro_rules! unpack_w32_k5 {
            ($u0:expr, $u1:expr, $tw_lane:expr) => {{
                let q0 = vsubq_s8(vshlq_n_s8::<1>(vreinterpretq_s8_u8($u0)), c31);
                let q1 = vsubq_s8(vshlq_n_s8::<1>(vreinterpretq_s8_u8($u1)), c31);
                unpack_w32_from_q!(q0, q1, $tw_lane)
            }};
        }

        let xt_ptrs: [*const i8; 8] = [
            x_t0_batch[0].as_ptr(),
            x_t0_batch[1.min(B - 1)].as_ptr(),
            x_t0_batch[2.min(B - 1)].as_ptr(),
            x_t0_batch[3.min(B - 1)].as_ptr(),
            x_t0_batch[4.min(B - 1)].as_ptr(),
            x_t0_batch[5.min(B - 1)].as_ptr(),
            x_t0_batch[6.min(B - 1)].as_ptr(),
            x_t0_batch[7.min(B - 1)].as_ptr(),
        ];
        let xsc_ptrs: [*const f32; 8] = [
            x_sc_batch[0].as_ptr(),
            x_sc_batch[1.min(B - 1)].as_ptr(),
            x_sc_batch[2.min(B - 1)].as_ptr(),
            x_sc_batch[3.min(B - 1)].as_ptr(),
            x_sc_batch[4.min(B - 1)].as_ptr(),
            x_sc_batch[5.min(B - 1)].as_ptr(),
            x_sc_batch[6.min(B - 1)].as_ptr(),
            x_sc_batch[7.min(B - 1)].as_ptr(),
        ];

        for r in r0..r1 {
            let mut sum_f = [0.0f32; 8];

            for b in 0..nb {
                let blk_ptr = layer.block_ptr(r, b);
                let tw8 = vld1_u8(blk_ptr.add(q_bytes));
                let tw_lanes = [
                    vdupq_lane_u8::<0>(tw8),
                    vdupq_lane_u8::<1>(tw8),
                    vdupq_lane_u8::<2>(tw8),
                    vdupq_lane_u8::<3>(tw8),
                    vdupq_lane_u8::<4>(tw8),
                    vdupq_lane_u8::<5>(tw8),
                    vdupq_lane_u8::<6>(tw8),
                    vdupq_lane_u8::<7>(tw8),
                ];
                let base_off = b * DOT_BLOCK_WEIGHTS;

                let mut a0 = vdupq_n_s32(0);
                let mut a1 = vdupq_n_s32(0);
                let mut a2 = vdupq_n_s32(0);
                let mut a3 = vdupq_n_s32(0);
                let mut a4 = vdupq_n_s32(0);
                let mut a5 = vdupq_n_s32(0);
                let mut a6 = vdupq_n_s32(0);
                let mut a7 = vdupq_n_s32(0);

                macro_rules! dot_w32_b8 {
                    ($w0:expr, $w1:expr, $off:expr) => {{
                        let o = base_off + $off;
                        a0 = vdotq_s32(a0, $w0, vld1q_s8(xt_ptrs[0].add(o)));
                        a0 = vdotq_s32(a0, $w1, vld1q_s8(xt_ptrs[0].add(o + 16)));
                        if B > 1 {
                            a1 = vdotq_s32(a1, $w0, vld1q_s8(xt_ptrs[1].add(o)));
                            a1 = vdotq_s32(a1, $w1, vld1q_s8(xt_ptrs[1].add(o + 16)));
                        }
                        if B > 2 {
                            a2 = vdotq_s32(a2, $w0, vld1q_s8(xt_ptrs[2].add(o)));
                            a2 = vdotq_s32(a2, $w1, vld1q_s8(xt_ptrs[2].add(o + 16)));
                        }
                        if B > 3 {
                            a3 = vdotq_s32(a3, $w0, vld1q_s8(xt_ptrs[3].add(o)));
                            a3 = vdotq_s32(a3, $w1, vld1q_s8(xt_ptrs[3].add(o + 16)));
                        }
                        if B > 4 {
                            a4 = vdotq_s32(a4, $w0, vld1q_s8(xt_ptrs[4].add(o)));
                            a4 = vdotq_s32(a4, $w1, vld1q_s8(xt_ptrs[4].add(o + 16)));
                        }
                        if B > 5 {
                            a5 = vdotq_s32(a5, $w0, vld1q_s8(xt_ptrs[5].add(o)));
                            a5 = vdotq_s32(a5, $w1, vld1q_s8(xt_ptrs[5].add(o + 16)));
                        }
                        if B > 6 {
                            a6 = vdotq_s32(a6, $w0, vld1q_s8(xt_ptrs[6].add(o)));
                            a6 = vdotq_s32(a6, $w1, vld1q_s8(xt_ptrs[6].add(o + 16)));
                        }
                        if B > 7 {
                            a7 = vdotq_s32(a7, $w0, vld1q_s8(xt_ptrs[7].add(o)));
                            a7 = vdotq_s32(a7, $w1, vld1q_s8(xt_ptrs[7].add(o + 16)));
                        }
                    }};
                }

                macro_rules! flush_acc {
                    ($g_idx:expr) => {{
                        if $g_idx < ng {
                            let ws = layer.scale_at(r, $g_idx);
                            sum_f[0] += (vaddvq_s32(a0) as f32) * ws * (*xsc_ptrs[0].add($g_idx));
                            if B > 1 { sum_f[1] += (vaddvq_s32(a1) as f32) * ws * (*xsc_ptrs[1].add($g_idx)); }
                            if B > 2 { sum_f[2] += (vaddvq_s32(a2) as f32) * ws * (*xsc_ptrs[2].add($g_idx)); }
                            if B > 3 { sum_f[3] += (vaddvq_s32(a3) as f32) * ws * (*xsc_ptrs[3].add($g_idx)); }
                            if B > 4 { sum_f[4] += (vaddvq_s32(a4) as f32) * ws * (*xsc_ptrs[4].add($g_idx)); }
                            if B > 5 { sum_f[5] += (vaddvq_s32(a5) as f32) * ws * (*xsc_ptrs[5].add($g_idx)); }
                            if B > 6 { sum_f[6] += (vaddvq_s32(a6) as f32) * ws * (*xsc_ptrs[6].add($g_idx)); }
                            if B > 7 { sum_f[7] += (vaddvq_s32(a7) as f32) * ws * (*xsc_ptrs[7].add($g_idx)); }
                        }
                        a0 = vdupq_n_s32(0);
                        if B > 1 { a1 = vdupq_n_s32(0); }
                        if B > 2 { a2 = vdupq_n_s32(0); }
                        if B > 3 { a3 = vdupq_n_s32(0); }
                        if B > 4 { a4 = vdupq_n_s32(0); }
                        if B > 5 { a5 = vdupq_n_s32(0); }
                        if B > 6 { a6 = vdupq_n_s32(0); }
                        if B > 7 { a7 = vdupq_n_s32(0); }
                    }};
                }

                macro_rules! finish_g32_step {
                    ($g32:expr) => {{
                        if IS_G32 {
                            flush_acc!(b * 8 + $g32);
                        } else if ($g32 & 3) == 3 {
                            flush_acc!(b * 2 + ($g32 >> 2));
                        }
                    }};
                }

                match K {
                    1 => {
                        let mask01 = vdupq_n_u8(0x01);
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(h * 16));
                            let us = [
                                vandq_u8(qh, mask01),
                                vandq_u8(vshrq_n_u8::<1>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<2>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<3>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<4>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<5>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<6>(qh), mask01),
                                vshrq_n_u8::<7>(qh),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                let (w0, w1) = unpack_w32!(us[sub * 2], us[sub * 2 + 1], tw_lanes[g]);
                                dot_w32_b8!(w0, w1, g * 32);
                                finish_g32_step!(g);
                            }
                        }
                    }
                    2 => {
                        for pair in 0..4usize {
                            let raw = vld1q_u8(blk_ptr.add(pair * 16));
                            let (w0, w1) = unpack_w32!(
                                vandq_u8(raw, mask03),
                                vandq_u8(vshrq_n_u8::<2>(raw), mask03),
                                tw_lanes[pair * 2]
                            );
                            dot_w32_b8!(w0, w1, pair * 64);
                            finish_g32_step!(pair * 2);
                            let (w2, w3) = unpack_w32!(
                                vandq_u8(vshrq_n_u8::<4>(raw), mask03),
                                vshrq_n_u8::<6>(raw),
                                tw_lanes[pair * 2 + 1]
                            );
                            dot_w32_b8!(w2, w3, pair * 64 + 32);
                            finish_g32_step!(pair * 2 + 1);
                        }
                    }
                    3 => {
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(64 + h * 16));
                            let raw0 = vld1q_u8(blk_ptr.add((h * 2) * 16));
                            let u0 = vbslq_u8(mask04, vshlq_n_u8::<2>(qh), vandq_u8(raw0, mask03));
                            let u1 = vbslq_u8(mask04, vshlq_n_u8::<1>(qh), vandq_u8(vshrq_n_u8::<2>(raw0), mask03));
                            let u2 = vbslq_u8(mask04, qh, vandq_u8(vshrq_n_u8::<4>(raw0), mask03));
                            let u3 = vbslq_u8(mask04, vshrq_n_u8::<1>(qh), vshrq_n_u8::<6>(raw0));
                            let g0 = h * 4;
                            let off0 = h * 128;
                            let (w0, w1) = unpack_w32!(u0, u1, tw_lanes[g0]);
                            dot_w32_b8!(w0, w1, off0);
                            finish_g32_step!(g0);
                            let (w2, w3) = unpack_w32!(u2, u3, tw_lanes[g0 + 1]);
                            dot_w32_b8!(w2, w3, off0 + 32);
                            finish_g32_step!(g0 + 1);

                            let raw1 = vld1q_u8(blk_ptr.add((h * 2 + 1) * 16));
                            let u4 = vbslq_u8(mask04, vshrq_n_u8::<2>(qh), vandq_u8(raw1, mask03));
                            let u5 = vbslq_u8(mask04, vshrq_n_u8::<3>(qh), vandq_u8(vshrq_n_u8::<2>(raw1), mask03));
                            let u6 = vbslq_u8(mask04, vshrq_n_u8::<4>(qh), vandq_u8(vshrq_n_u8::<4>(raw1), mask03));
                            let u7 = vbslq_u8(mask04, vshrq_n_u8::<5>(qh), vshrq_n_u8::<6>(raw1));
                            let (w4, w5) = unpack_w32!(u4, u5, tw_lanes[g0 + 2]);
                            dot_w32_b8!(w4, w5, off0 + 64);
                            finish_g32_step!(g0 + 2);
                            let (w6, w7) = unpack_w32!(u6, u7, tw_lanes[g0 + 3]);
                            dot_w32_b8!(w6, w7, off0 + 96);
                            finish_g32_step!(g0 + 3);
                        }
                    }
                    4 => {
                        for g in 0..8usize {
                            let raw = vld1q_u8(blk_ptr.add(g * 16));
                            let (w0, w1) = unpack_w32!(
                                vandq_u8(raw, mask0f),
                                vshrq_n_u8::<4>(raw),
                                tw_lanes[g]
                            );
                            dot_w32_b8!(w0, w1, g * 32);
                            finish_g32_step!(g);
                        }
                    }
                    5 => {
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(128 + h * 16));
                            let g0 = h * 4;
                            let raw0 = vld1q_u8(blk_ptr.add(g0 * 16));
                            let (w0, w1) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshlq_n_u8::<4>(qh), vandq_u8(raw0, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<3>(qh), vshrq_n_u8::<4>(raw0)),
                                tw_lanes[g0]
                            );
                            dot_w32_b8!(w0, w1, g0 * 32);
                            finish_g32_step!(g0);

                            let raw1 = vld1q_u8(blk_ptr.add((g0 + 1) * 16));
                            let (w2, w3) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshlq_n_u8::<2>(qh), vandq_u8(raw1, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<1>(qh), vshrq_n_u8::<4>(raw1)),
                                tw_lanes[g0 + 1]
                            );
                            dot_w32_b8!(w2, w3, (g0 + 1) * 32);
                            finish_g32_step!(g0 + 1);

                            let raw2 = vld1q_u8(blk_ptr.add((g0 + 2) * 16));
                            let (w4, w5) = unpack_w32_k5!(
                                vbslq_u8(mask10, qh, vandq_u8(raw2, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<1>(qh), vshrq_n_u8::<4>(raw2)),
                                tw_lanes[g0 + 2]
                            );
                            dot_w32_b8!(w4, w5, (g0 + 2) * 32);
                            finish_g32_step!(g0 + 2);

                            let raw3 = vld1q_u8(blk_ptr.add((g0 + 3) * 16));
                            let (w6, w7) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshrq_n_u8::<2>(qh), vandq_u8(raw3, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<3>(qh), vshrq_n_u8::<4>(raw3)),
                                tw_lanes[g0 + 3]
                            );
                            dot_w32_b8!(w6, w7, (g0 + 3) * 32);
                            finish_g32_step!(g0 + 3);
                        }
                    }
                    _ => unreachable!(),
                }
            }
            let dst = (r - r0) * B;
            for k in 0..B {
                out_batch[dst + k] = sum_f[k];
            }
        }
    }

    /// Fast NEON per-group symmetric `f32 -> i8` quantization (`group_elems % 16 == 0`).
    /// Uses `vcvtaq_s32_f32` (hardware round-half-away-from-zero) for 100% bit-exact parity with Rust `f32::round()`.
    pub unsafe fn quantize_groups_i8_neon(
        src: &[f32],
        num_groups: usize,
        group_elems: usize,
        qmax_f: f32,
        dst_xt0: &mut [i8],
        dst_xsc: &mut [f32],
    ) {
        let qmax_i = qmax_f as i32;
        let v_max = vdupq_n_s32(qmax_i);
        let v_min = vdupq_n_s32(-qmax_i);
        let sp = src.as_ptr();
        let dp = dst_xt0.as_mut_ptr();
        for g in 0..num_groups {
            let base = g * group_elems;
            let mut vmax0 = vdupq_n_f32(0.0);
            let mut vmax1 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < group_elems {
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(sp.add(base + i))));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(sp.add(base + i + 4))));
                vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(sp.add(base + i + 8))));
                vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(sp.add(base + i + 12))));
                i += 16;
            }
            let amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
            let s = amax / qmax_f;
            *dst_xsc.get_unchecked_mut(g) = s;
            if s > 1e-15 {
                let v_inv = vdupq_n_f32(1.0 / s);
                let mut i = 0usize;
                while i < group_elems {
                    let q0 = vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(sp.add(base + i)), v_inv)), v_max), v_min);
                    let q1 = vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(sp.add(base + i + 4)), v_inv)), v_max), v_min);
                    let q2 = vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(sp.add(base + i + 8)), v_inv)), v_max), v_min);
                    let q3 = vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(sp.add(base + i + 12)), v_inv)), v_max), v_min);
                    let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                    let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                    vst1q_s8(dp.add(base + i), vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
                    i += 16;
                }
            } else {
                std::ptr::write_bytes(dp.add(base), 0, group_elems);
            }
        }
    }

    #[target_feature(enable = "i8mm")]
    #[inline]
    unsafe fn smmla_s32(mut acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
        std::arch::asm!(
            "smmla {acc:v}.4s, {a:v}.16b, {b:v}.16b",
            acc = inout(vreg) acc,
            a = in(vreg) a,
            b = in(vreg) b,
            options(pure, nomem, nostack),
        );
        acc
    }

    /// Pack a pair of token `i8` activation vectors (`x0`, `x1`, each `padded_cols` bytes) into
    /// Armv9 `smmla` `8×2` column-major panel format: `[x0[k..k+8], x1[k..k+8]]` (64B per 32 cols!).
    #[inline]
    pub unsafe fn pack_x_i8mm_pair(x0: *const i8, x1: *const i8, padded_cols: usize, dst: *mut i8) {
        let mut k = 0usize;
        while k < padded_cols {
            let v0 = vreinterpretq_s64_s8(vld1q_s8(x0.add(k)));
            let v1 = vreinterpretq_s64_s8(vld1q_s8(x1.add(k)));
            vst1q_s8(dst.add(k * 2), vreinterpretq_s8_s64(vzip1q_s64(v0, v1)));
            vst1q_s8(dst.add(k * 2 + 16), vreinterpretq_s8_s64(vzip2q_s64(v0, v1)));
            k += 16;
        }
    }

    /// Armv9 `i8mm` (`smmla`) 2-row × `W`-token (`W = 2*P ∈ {4, 8, 16}`) prefill microkernel!
    /// - 32 MACs per `smmla` instruction (2× `sdot` peak throughput)
    /// - ZERO `vaddvq_s32` horizontal reductions (each `smmla` accumulator is already a 2×2 output tile!)
    /// - Unpacks 2 rows ONCE across up to 16 tokens (4× less unpack work than `matmat8_sdot`).
    #[target_feature(enable = "i8mm")]
    unsafe fn worker_grouped_matmat_i8mm<const K: u8, const IS_G32: bool, const P: usize>(
        layer: &HTwistGroupedDotMatrix,
        xp_base: *const i8,
        pair_stride: usize,
        xsc_grp: *const f32,
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        let mat = &layer.mat;
        let mask0f = vdupq_n_u8(0x0F);
        let mask03 = vdupq_n_u8(0x03);
        let mask04 = vdupq_n_u8(0x04);
        let mask10 = vdupq_n_u8(0x10);
        let c31 = vdupq_n_s8(31);
        let q_lut = match K {
            2 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };
        let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
        let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());

        let nb = mat.num_blocks;
        let q_bytes = mat.qs_bytes_per_block;
        let ng = layer.num_groups;
        let w_toks = P * 2;
        let q_cnt = P / 2; // number of 4-token f32 quads (1, 2, or 4)

        macro_rules! unpack_w32_from_q {
            ($q0:expr, $q1:expr, $tw_lane:expr) => {{
                let ev = vuzp1q_s8($q0, $q1);
                let od = vuzp2q_s8($q0, $q1);
                let w_ev = vsubq_s8(od, ev);
                let w_od = vnegq_s8(vaddq_s8(ev, od));
                let wt0 = vzip1q_s8(w_ev, w_od);
                let wt1 = vzip2q_s8(w_ev, w_od);
                let m0 = cmtst_u8($tw_lane, cm0);
                let m1 = cmtst_u8($tw_lane, cm1);
                (vbslq_s8(m0, wt0, $q0), vbslq_s8(m1, wt1, $q1))
            }};
        }

        macro_rules! unpack_w32 {
            ($u0:expr, $u1:expr, $tw_lane:expr) => {{
                let q0 = vqtbl1q_s8(q_lut, $u0);
                let q1 = vqtbl1q_s8(q_lut, $u1);
                unpack_w32_from_q!(q0, q1, $tw_lane)
            }};
        }

        macro_rules! unpack_w32_k5 {
            ($u0:expr, $u1:expr, $tw_lane:expr) => {{
                let s0 = vreinterpretq_s8_u8($u0);
                let s1 = vreinterpretq_s8_u8($u1);
                let q0 = vsubq_s8(vaddq_s8(s0, s0), c31);
                let q1 = vsubq_s8(vaddq_s8(s1, s1), c31);
                unpack_w32_from_q!(q0, q1, $tw_lane)
            }};
        }

        let mut r = r0;
        while r < r1 {
            let has_b = r + 1 < r1;
            let r_b = if has_b { r + 1 } else { r };

            let mut sum_a = [vdupq_n_f32(0.0); 4];
            let mut sum_b = [vdupq_n_f32(0.0); 4];

            for b in 0..nb {
                let blk_a = layer.block_ptr(r, b);
                let blk_b = layer.block_ptr(r_b, b);
                let tw8_a = vld1_u8(blk_a.add(q_bytes));
                let tw8_b = vld1_u8(blk_b.add(q_bytes));
                let tw_a = [
                    vdupq_lane_u8::<0>(tw8_a), vdupq_lane_u8::<1>(tw8_a),
                    vdupq_lane_u8::<2>(tw8_a), vdupq_lane_u8::<3>(tw8_a),
                    vdupq_lane_u8::<4>(tw8_a), vdupq_lane_u8::<5>(tw8_a),
                    vdupq_lane_u8::<6>(tw8_a), vdupq_lane_u8::<7>(tw8_a),
                ];
                let tw_b = [
                    vdupq_lane_u8::<0>(tw8_b), vdupq_lane_u8::<1>(tw8_b),
                    vdupq_lane_u8::<2>(tw8_b), vdupq_lane_u8::<3>(tw8_b),
                    vdupq_lane_u8::<4>(tw8_b), vdupq_lane_u8::<5>(tw8_b),
                    vdupq_lane_u8::<6>(tw8_b), vdupq_lane_u8::<7>(tw8_b),
                ];
                let base_off = b * DOT_BLOCK_WEIGHTS;

                let mut c0 = vdupq_n_s32(0);
                let mut c1 = vdupq_n_s32(0);
                let mut c2 = vdupq_n_s32(0);
                let mut c3 = vdupq_n_s32(0);
                let mut c4 = vdupq_n_s32(0);
                let mut c5 = vdupq_n_s32(0);
                let mut c6 = vdupq_n_s32(0);
                let mut c7 = vdupq_n_s32(0);

                macro_rules! mmla_w32_2r {
                    ($wa0:expr, $wa1:expr, $wb0:expr, $wb1:expr, $off:expr) => {{
                        let a0 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8($wa0), vreinterpretq_s64_s8($wb0)));
                        let a1 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8($wa0), vreinterpretq_s64_s8($wb0)));
                        let a2 = vreinterpretq_s8_s64(vzip1q_s64(vreinterpretq_s64_s8($wa1), vreinterpretq_s64_s8($wb1)));
                        let a3 = vreinterpretq_s8_s64(vzip2q_s64(vreinterpretq_s64_s8($wa1), vreinterpretq_s64_s8($wb1)));
                        let mut xp = xp_base.add((base_off + $off) * 2);
                        c0 = smmla_s32(c0, a0, vld1q_s8(xp));
                        c0 = smmla_s32(c0, a1, vld1q_s8(xp.add(16)));
                        c0 = smmla_s32(c0, a2, vld1q_s8(xp.add(32)));
                        c0 = smmla_s32(c0, a3, vld1q_s8(xp.add(48)));
                        xp = xp.add(pair_stride);
                        c1 = smmla_s32(c1, a0, vld1q_s8(xp));
                        c1 = smmla_s32(c1, a1, vld1q_s8(xp.add(16)));
                        c1 = smmla_s32(c1, a2, vld1q_s8(xp.add(32)));
                        c1 = smmla_s32(c1, a3, vld1q_s8(xp.add(48)));
                        if P > 2 {
                            xp = xp.add(pair_stride);
                            c2 = smmla_s32(c2, a0, vld1q_s8(xp));
                            c2 = smmla_s32(c2, a1, vld1q_s8(xp.add(16)));
                            c2 = smmla_s32(c2, a2, vld1q_s8(xp.add(32)));
                            c2 = smmla_s32(c2, a3, vld1q_s8(xp.add(48)));
                            xp = xp.add(pair_stride);
                            c3 = smmla_s32(c3, a0, vld1q_s8(xp));
                            c3 = smmla_s32(c3, a1, vld1q_s8(xp.add(16)));
                            c3 = smmla_s32(c3, a2, vld1q_s8(xp.add(32)));
                            c3 = smmla_s32(c3, a3, vld1q_s8(xp.add(48)));
                        }
                        if P > 4 {
                            xp = xp.add(pair_stride);
                            c4 = smmla_s32(c4, a0, vld1q_s8(xp));
                            c4 = smmla_s32(c4, a1, vld1q_s8(xp.add(16)));
                            c4 = smmla_s32(c4, a2, vld1q_s8(xp.add(32)));
                            c4 = smmla_s32(c4, a3, vld1q_s8(xp.add(48)));
                            xp = xp.add(pair_stride);
                            c5 = smmla_s32(c5, a0, vld1q_s8(xp));
                            c5 = smmla_s32(c5, a1, vld1q_s8(xp.add(16)));
                            c5 = smmla_s32(c5, a2, vld1q_s8(xp.add(32)));
                            c5 = smmla_s32(c5, a3, vld1q_s8(xp.add(48)));
                            xp = xp.add(pair_stride);
                            c6 = smmla_s32(c6, a0, vld1q_s8(xp));
                            c6 = smmla_s32(c6, a1, vld1q_s8(xp.add(16)));
                            c6 = smmla_s32(c6, a2, vld1q_s8(xp.add(32)));
                            c6 = smmla_s32(c6, a3, vld1q_s8(xp.add(48)));
                            xp = xp.add(pair_stride);
                            c7 = smmla_s32(c7, a0, vld1q_s8(xp));
                            c7 = smmla_s32(c7, a1, vld1q_s8(xp.add(16)));
                            c7 = smmla_s32(c7, a2, vld1q_s8(xp.add(32)));
                            c7 = smmla_s32(c7, a3, vld1q_s8(xp.add(48)));
                        }
                    }};
                }

                macro_rules! flush_i8mm {
                    ($g_idx:expr) => {{
                        if $g_idx < ng {
                            let ws_a = vdupq_n_f32(layer.scale_at(r, $g_idx));
                            let ws_b = vdupq_n_f32(layer.scale_at(r_b, $g_idx));
                            let xsp = xsc_grp.add($g_idx * w_toks);

                            let xsc0 = vld1q_f32(xsp);
                            let da0 = vcvtq_f32_s32(vcombine_s32(vget_low_s32(c0), vget_low_s32(c1)));
                            let db0 = vcvtq_f32_s32(vcombine_s32(vget_high_s32(c0), vget_high_s32(c1)));
                            sum_a[0] = vfmaq_f32(sum_a[0], vmulq_f32(da0, xsc0), ws_a);
                            sum_b[0] = vfmaq_f32(sum_b[0], vmulq_f32(db0, xsc0), ws_b);

                            if P > 2 {
                                let xsc1 = vld1q_f32(xsp.add(4));
                                let da1 = vcvtq_f32_s32(vcombine_s32(vget_low_s32(c2), vget_low_s32(c3)));
                                let db1 = vcvtq_f32_s32(vcombine_s32(vget_high_s32(c2), vget_high_s32(c3)));
                                sum_a[1] = vfmaq_f32(sum_a[1], vmulq_f32(da1, xsc1), ws_a);
                                sum_b[1] = vfmaq_f32(sum_b[1], vmulq_f32(db1, xsc1), ws_b);
                            }
                            if P > 4 {
                                let xsc2 = vld1q_f32(xsp.add(8));
                                let da2 = vcvtq_f32_s32(vcombine_s32(vget_low_s32(c4), vget_low_s32(c5)));
                                let db2 = vcvtq_f32_s32(vcombine_s32(vget_high_s32(c4), vget_high_s32(c5)));
                                sum_a[2] = vfmaq_f32(sum_a[2], vmulq_f32(da2, xsc2), ws_a);
                                sum_b[2] = vfmaq_f32(sum_b[2], vmulq_f32(db2, xsc2), ws_b);

                                let xsc3 = vld1q_f32(xsp.add(12));
                                let da3 = vcvtq_f32_s32(vcombine_s32(vget_low_s32(c6), vget_low_s32(c7)));
                                let db3 = vcvtq_f32_s32(vcombine_s32(vget_high_s32(c6), vget_high_s32(c7)));
                                sum_a[3] = vfmaq_f32(sum_a[3], vmulq_f32(da3, xsc3), ws_a);
                                sum_b[3] = vfmaq_f32(sum_b[3], vmulq_f32(db3, xsc3), ws_b);
                            }
                        }
                        c0 = vdupq_n_s32(0);
                        c1 = vdupq_n_s32(0);
                        if P > 2 { c2 = vdupq_n_s32(0); c3 = vdupq_n_s32(0); }
                        if P > 4 {
                            c4 = vdupq_n_s32(0); c5 = vdupq_n_s32(0);
                            c6 = vdupq_n_s32(0); c7 = vdupq_n_s32(0);
                        }
                    }};
                }

                macro_rules! finish_g32_i8mm {
                    ($g32:expr) => {{
                        if IS_G32 {
                            flush_i8mm!(b * 8 + $g32);
                        } else if ($g32 & 3) == 3 {
                            flush_i8mm!(b * 2 + ($g32 >> 2));
                        }
                    }};
                }

                match K {
                    2 => {
                        for pair in 0..4usize {
                            let ra = vld1q_u8(blk_a.add(pair * 16));
                            let rb = vld1q_u8(blk_b.add(pair * 16));
                            let (wa0, wa1) = unpack_w32!(vandq_u8(ra, mask03), vandq_u8(vshrq_n_u8::<2>(ra), mask03), tw_a[pair * 2]);
                            let (wb0, wb1) = unpack_w32!(vandq_u8(rb, mask03), vandq_u8(vshrq_n_u8::<2>(rb), mask03), tw_b[pair * 2]);
                            mmla_w32_2r!(wa0, wa1, wb0, wb1, pair * 64);
                            finish_g32_i8mm!(pair * 2);
                            let (wa2, wa3) = unpack_w32!(vandq_u8(vshrq_n_u8::<4>(ra), mask03), vshrq_n_u8::<6>(ra), tw_a[pair * 2 + 1]);
                            let (wb2, wb3) = unpack_w32!(vandq_u8(vshrq_n_u8::<4>(rb), mask03), vshrq_n_u8::<6>(rb), tw_b[pair * 2 + 1]);
                            mmla_w32_2r!(wa2, wa3, wb2, wb3, pair * 64 + 32);
                            finish_g32_i8mm!(pair * 2 + 1);
                        }
                    }
                    3 => {
                        for h in 0..2usize {
                            let qha = vld1q_u8(blk_a.add(64 + h * 16));
                            let qhb = vld1q_u8(blk_b.add(64 + h * 16));
                            let ra0 = vld1q_u8(blk_a.add((h * 2) * 16));
                            let rb0 = vld1q_u8(blk_b.add((h * 2) * 16));
                            let g0 = h * 4;
                            let off0 = h * 128;
                            let (wa0, wa1) = unpack_w32!(
                                vbslq_u8(mask04, vshlq_n_u8::<2>(qha), vandq_u8(ra0, mask03)),
                                vbslq_u8(mask04, vshlq_n_u8::<1>(qha), vandq_u8(vshrq_n_u8::<2>(ra0), mask03)),
                                tw_a[g0]
                            );
                            let (wb0, wb1) = unpack_w32!(
                                vbslq_u8(mask04, vshlq_n_u8::<2>(qhb), vandq_u8(rb0, mask03)),
                                vbslq_u8(mask04, vshlq_n_u8::<1>(qhb), vandq_u8(vshrq_n_u8::<2>(rb0), mask03)),
                                tw_b[g0]
                            );
                            mmla_w32_2r!(wa0, wa1, wb0, wb1, off0);
                            finish_g32_i8mm!(g0);
                            let (wa2, wa3) = unpack_w32!(
                                vbslq_u8(mask04, qha, vandq_u8(vshrq_n_u8::<4>(ra0), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qha), vshrq_n_u8::<6>(ra0)),
                                tw_a[g0 + 1]
                            );
                            let (wb2, wb3) = unpack_w32!(
                                vbslq_u8(mask04, qhb, vandq_u8(vshrq_n_u8::<4>(rb0), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<1>(qhb), vshrq_n_u8::<6>(rb0)),
                                tw_b[g0 + 1]
                            );
                            mmla_w32_2r!(wa2, wa3, wb2, wb3, off0 + 32);
                            finish_g32_i8mm!(g0 + 1);

                            let ra1 = vld1q_u8(blk_a.add((h * 2 + 1) * 16));
                            let rb1 = vld1q_u8(blk_b.add((h * 2 + 1) * 16));
                            let (wa4, wa5) = unpack_w32!(
                                vbslq_u8(mask04, vshrq_n_u8::<2>(qha), vandq_u8(ra1, mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<3>(qha), vandq_u8(vshrq_n_u8::<2>(ra1), mask03)),
                                tw_a[g0 + 2]
                            );
                            let (wb4, wb5) = unpack_w32!(
                                vbslq_u8(mask04, vshrq_n_u8::<2>(qhb), vandq_u8(rb1, mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<3>(qhb), vandq_u8(vshrq_n_u8::<2>(rb1), mask03)),
                                tw_b[g0 + 2]
                            );
                            mmla_w32_2r!(wa4, wa5, wb4, wb5, off0 + 64);
                            finish_g32_i8mm!(g0 + 2);
                            let (wa6, wa7) = unpack_w32!(
                                vbslq_u8(mask04, vshrq_n_u8::<4>(qha), vandq_u8(vshrq_n_u8::<4>(ra1), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<5>(qha), vshrq_n_u8::<6>(ra1)),
                                tw_a[g0 + 3]
                            );
                            let (wb6, wb7) = unpack_w32!(
                                vbslq_u8(mask04, vshrq_n_u8::<4>(qhb), vandq_u8(vshrq_n_u8::<4>(rb1), mask03)),
                                vbslq_u8(mask04, vshrq_n_u8::<5>(qhb), vshrq_n_u8::<6>(rb1)),
                                tw_b[g0 + 3]
                            );
                            mmla_w32_2r!(wa6, wa7, wb6, wb7, off0 + 96);
                            finish_g32_i8mm!(g0 + 3);
                        }
                    }
                    4 => {
                        for g in 0..8usize {
                            let ra = vld1q_u8(blk_a.add(g * 16));
                            let rb = vld1q_u8(blk_b.add(g * 16));
                            let (wa0, wa1) = unpack_w32!(vandq_u8(ra, mask0f), vshrq_n_u8::<4>(ra), tw_a[g]);
                            let (wb0, wb1) = unpack_w32!(vandq_u8(rb, mask0f), vshrq_n_u8::<4>(rb), tw_b[g]);
                            mmla_w32_2r!(wa0, wa1, wb0, wb1, g * 32);
                            finish_g32_i8mm!(g);
                        }
                    }
                    5 => {
                        for h in 0..2usize {
                            let qha = vld1q_u8(blk_a.add(128 + h * 16));
                            let qhb = vld1q_u8(blk_b.add(128 + h * 16));
                            let g0 = h * 4;
                            let ra0 = vld1q_u8(blk_a.add(g0 * 16));
                            let rb0 = vld1q_u8(blk_b.add(g0 * 16));
                            let (wa0, wa1) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshlq_n_u8::<4>(qha), vandq_u8(ra0, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<3>(qha), vshrq_n_u8::<4>(ra0)),
                                tw_a[g0]
                            );
                            let (wb0, wb1) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshlq_n_u8::<4>(qhb), vandq_u8(rb0, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<3>(qhb), vshrq_n_u8::<4>(rb0)),
                                tw_b[g0]
                            );
                            mmla_w32_2r!(wa0, wa1, wb0, wb1, g0 * 32);
                            finish_g32_i8mm!(g0);

                            let ra1 = vld1q_u8(blk_a.add((g0 + 1) * 16));
                            let rb1 = vld1q_u8(blk_b.add((g0 + 1) * 16));
                            let (wa2, wa3) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshlq_n_u8::<2>(qha), vandq_u8(ra1, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<1>(qha), vshrq_n_u8::<4>(ra1)),
                                tw_a[g0 + 1]
                            );
                            let (wb2, wb3) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshlq_n_u8::<2>(qhb), vandq_u8(rb1, mask0f)),
                                vbslq_u8(mask10, vshlq_n_u8::<1>(qhb), vshrq_n_u8::<4>(rb1)),
                                tw_b[g0 + 1]
                            );
                            mmla_w32_2r!(wa2, wa3, wb2, wb3, (g0 + 1) * 32);
                            finish_g32_i8mm!(g0 + 1);

                            let ra2 = vld1q_u8(blk_a.add((g0 + 2) * 16));
                            let rb2 = vld1q_u8(blk_b.add((g0 + 2) * 16));
                            let (wa4, wa5) = unpack_w32_k5!(
                                vbslq_u8(mask10, qha, vandq_u8(ra2, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<1>(qha), vshrq_n_u8::<4>(ra2)),
                                tw_a[g0 + 2]
                            );
                            let (wb4, wb5) = unpack_w32_k5!(
                                vbslq_u8(mask10, qhb, vandq_u8(rb2, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<1>(qhb), vshrq_n_u8::<4>(rb2)),
                                tw_b[g0 + 2]
                            );
                            mmla_w32_2r!(wa4, wa5, wb4, wb5, (g0 + 2) * 32);
                            finish_g32_i8mm!(g0 + 2);

                            let ra3 = vld1q_u8(blk_a.add((g0 + 3) * 16));
                            let rb3 = vld1q_u8(blk_b.add((g0 + 3) * 16));
                            let (wa6, wa7) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshrq_n_u8::<2>(qha), vandq_u8(ra3, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<3>(qha), vshrq_n_u8::<4>(ra3)),
                                tw_a[g0 + 3]
                            );
                            let (wb6, wb7) = unpack_w32_k5!(
                                vbslq_u8(mask10, vshrq_n_u8::<2>(qhb), vandq_u8(rb3, mask0f)),
                                vbslq_u8(mask10, vshrq_n_u8::<3>(qhb), vshrq_n_u8::<4>(rb3)),
                                tw_b[g0 + 3]
                            );
                            mmla_w32_2r!(wa6, wa7, wb6, wb7, (g0 + 3) * 32);
                            finish_g32_i8mm!(g0 + 3);
                        }
                    }
                    _ => unreachable!(),
                }
            }

            let mut tmp_a = [0.0f32; 16];
            for q in 0..q_cnt {
                vst1q_f32(tmp_a.as_mut_ptr().add(q * 4), sum_a[q]);
            }
            let dst_a = (r - r0) * actual_b;
            out_batch[dst_a..dst_a + actual_b].copy_from_slice(&tmp_a[..actual_b]);

            if has_b {
                let mut tmp_b = [0.0f32; 16];
                for q in 0..q_cnt {
                    vst1q_f32(tmp_b.as_mut_ptr().add(q * 4), sum_b[q]);
                }
                let dst_b = (r + 1 - r0) * actual_b;
                out_batch[dst_b..dst_b + actual_b].copy_from_slice(&tmp_b[..actual_b]);
            }
            r += 2;
        }
    }

    #[target_feature(enable = "i8mm")]
    pub unsafe fn dispatch_prepacked_i8mm_matmat16(
        layer: &HTwistGroupedDotMatrix,
        xp_base: *const i8,
        pair_stride: usize,
        xsc_grp: *const f32,
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        debug_assert!(actual_b >= 1 && actual_b <= 16);
        let is_g32 = layer.group_chunks == 8;
        let p_cnt = if actual_b <= 4 { 2usize } else if actual_b <= 8 { 4usize } else { 8usize };
        macro_rules! run_k {
            ($K:literal, $G32:literal) => {
                match p_cnt {
                    2 => worker_grouped_matmat_i8mm::<$K, $G32, 2>(layer, xp_base, pair_stride, xsc_grp, out_batch, r0, r1, actual_b),
                    4 => worker_grouped_matmat_i8mm::<$K, $G32, 4>(layer, xp_base, pair_stride, xsc_grp, out_batch, r0, r1, actual_b),
                    8 => worker_grouped_matmat_i8mm::<$K, $G32, 8>(layer, xp_base, pair_stride, xsc_grp, out_batch, r0, r1, actual_b),
                    _ => unreachable!(),
                }
            };
        }
        match (layer.mat.k_bits, is_g32) {
            (2, false) => run_k!(2, false),
            (2, true) => run_k!(2, true),
            (3, false) => run_k!(3, false),
            (3, true) => run_k!(3, true),
            (4, false) => run_k!(4, false),
            (4, true) => run_k!(4, true),
            (5, false) => run_k!(5, false),
            (5, true) => run_k!(5, true),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn dispatch_grouped_matmat8_sdot(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        batch: usize,
    ) {
        let is_g32 = layer.group_chunks == 8;
        macro_rules! run_k {
            ($K:literal, $G32:literal) => {
                match batch {
                    1 => worker_grouped_matmat8_sdot::<$K, $G32, 1>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                    2 => worker_grouped_matmat8_sdot::<$K, $G32, 2>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                    3 => worker_grouped_matmat8_sdot::<$K, $G32, 3>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                    4 => worker_grouped_matmat8_sdot::<$K, $G32, 4>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                    5 => worker_grouped_matmat8_sdot::<$K, $G32, 5>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                    6 => worker_grouped_matmat8_sdot::<$K, $G32, 6>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                    7 => worker_grouped_matmat8_sdot::<$K, $G32, 7>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                    8 => worker_grouped_matmat8_sdot::<$K, $G32, 8>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                    _ => unreachable!(),
                }
            };
        }
        match (layer.mat.k_bits, is_g32) {
            (1, false) => run_k!(1, false),
            (1, true) => run_k!(1, true),
            (2, false) => run_k!(2, false),
            (2, true) => run_k!(2, true),
            (3, false) => run_k!(3, false),
            (3, true) => run_k!(3, true),
            (4, false) => run_k!(4, false),
            (4, true) => run_k!(4, true),
            (5, false) => run_k!(5, false),
            (5, true) => run_k!(5, true),
            (24, false) => dispatch_grouped_polytope_sdot::<24, false>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (24, true) => dispatch_grouped_polytope_sdot::<24, true>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (60, false) => dispatch_grouped_polytope_sdot::<60, false>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (60, true) => dispatch_grouped_polytope_sdot::<60, true>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (102, false) => dispatch_grouped_polytope_sdot::<102, false>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (102, true) => dispatch_grouped_polytope_sdot::<102, true>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (103, false) => dispatch_grouped_polytope_sdot::<103, false>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (103, true) => dispatch_grouped_polytope_sdot::<103, true>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            _ => unreachable!(),
        }
    }

    const F24_MAP_LO: [u8; 16] = [0, 0, 1, 2, 3, 3, 4, 5, 6, 6, 7, 8, 9, 9, 10, 11];
    const F24_MAP_HI: [u8; 16] = [0, 1, 2, 0, 3, 4, 5, 3, 6, 7, 8, 6, 9, 10, 11, 9];
    const F24_SH_LO: [i8; 16] = [0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2, 0, -6, -4, -2];
    const F24_SH_HI: [i8; 16] = [-8, 2, 4, -8, -8, 2, 4, -8, -8, 2, 4, -8, -8, 2, 4, -8];

    #[inline(always)]
    unsafe fn load_f24_tbl4(ptr: *const i8) -> int8x16x4_t {
        int8x16x4_t(
            vld1q_s8(ptr),
            vld1q_s8(ptr.add(16)),
            vld1q_s8(ptr.add(32)),
            vld1q_s8(ptr.add(48)),
        )
    }

    /// Pure in-register NEON `vqtbl4q_s8` unpack of 16 `Twindragon-24` chunks (64 weights)
    /// from 12 packed bytes inside a 48-byte super-block with ZERO LUT memory loads!
    #[inline(always)]
    unsafe fn unpack_f24_64_neon(
        blk_ptr: *const u8,
        q: usize,
        tbl0: int8x16x4_t,
        tbl1: int8x16x4_t,
        tbl2: int8x16x4_t,
        tbl3: int8x16x4_t,
        map_lo: uint8x16_t,
        map_hi: uint8x16_t,
        sh_lo: int8x16_t,
        sh_hi: int8x16_t,
        mask63: uint8x16_t,
    ) -> [int8x16_t; 4] {
        let raw = if q < 3 {
            vld1q_u8(blk_ptr.add(q * 12))
        } else {
            vextq_u8::<4>(vld1q_u8(blk_ptr.add(32)), vdupq_n_u8(0))
        };
        let lo = vshlq_u8(vqtbl1q_u8(raw, map_lo), sh_lo);
        let hi = vshlq_u8(vqtbl1q_u8(raw, map_hi), sh_hi);
        let idx = vandq_u8(vorrq_u8(lo, hi), mask63);

        let w0 = vqtbl4q_s8(tbl0, idx);
        let w1 = vqtbl4q_s8(tbl1, idx);
        let w2 = vqtbl4q_s8(tbl2, idx);
        let w3 = vqtbl4q_s8(tbl3, idx);

        let p01_lo = vreinterpretq_s16_s8(vzip1q_s8(w0, w1));
        let p01_hi = vreinterpretq_s16_s8(vzip2q_s8(w0, w1));
        let p23_lo = vreinterpretq_s16_s8(vzip1q_s8(w2, w3));
        let p23_hi = vreinterpretq_s16_s8(vzip2q_s8(w2, w3));
        [
            vreinterpretq_s8_s16(vzip1q_s16(p01_lo, p23_lo)),
            vreinterpretq_s8_s16(vzip2q_s16(p01_lo, p23_lo)),
            vreinterpretq_s8_s16(vzip1q_s16(p01_hi, p23_hi)),
            vreinterpretq_s8_s16(vzip2q_s16(p01_hi, p23_hi)),
        ]
    }

    /// L1-cached 1 KB `F600_LUT_U32` unpack of 16 `Twindragon-600` chunks (64 weights)
    /// into 4 `int8x16_t` vectors ready for `vdotq_s32` (`sdot`) or AMX `f32` store.
    #[inline(always)]
    unsafe fn unpack_f600_64_neon(blk_ptr: *const u8, q: usize) -> [int8x16_t; 4] {
        let p = blk_ptr.add(q * 16);
        let a0: [u32; 4] = [
            *F600_LUT_U32.get_unchecked(*p as usize),
            *F600_LUT_U32.get_unchecked(*p.add(1) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(2) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(3) as usize),
        ];
        let a1: [u32; 4] = [
            *F600_LUT_U32.get_unchecked(*p.add(4) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(5) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(6) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(7) as usize),
        ];
        let a2: [u32; 4] = [
            *F600_LUT_U32.get_unchecked(*p.add(8) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(9) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(10) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(11) as usize),
        ];
        let a3: [u32; 4] = [
            *F600_LUT_U32.get_unchecked(*p.add(12) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(13) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(14) as usize),
            *F600_LUT_U32.get_unchecked(*p.add(15) as usize),
        ];
        [
            vreinterpretq_s8_u32(vld1q_u32(a0.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(a1.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(a2.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(a3.as_ptr())),
        ]
    }

    const C2G_TBL_LO: [u8; 16] = [0, 1, 2, 255, 2, 3, 4, 255, 5, 6, 7, 255, 7, 8, 9, 255];
    const C2G_TBL_HI: [u8; 16] = [6, 7, 8, 255, 8, 9, 10, 255, 11, 12, 13, 255, 13, 14, 15, 255];
    const C2G_SH_S32: [i32; 4] = [0, -4, 0, -4];
    const C3G_TBL_LO: [u8; 16] = [0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255];
    const C3G_TBL_HI: [u8; 16] = [4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255, 13, 14, 15, 255];

    /// Single-LUT L1-cached (`8 KB`) `Oct1.5` `Td-C2g-O15` (`K=102`, 80 B/256w) unpack of 16 chunks
    /// (8 `E8`-glued pairs = 20 bytes = 64 weights) using 4-wide NEON `vqtbl1q_u8` + `vsliq_n_u32`
    /// bitfield insert + 64-bit lane extraction (`8 mov.d` instead of `16 mov.s`).
    #[inline(always)]
    unsafe fn unpack_c2g_o15_64_neon(blk_ptr: *const u8, q: usize) -> [int8x16_t; 4] {
        let lut = OCT15_FULL_T2_U32.as_ptr();
        let p = blk_ptr.add(q * 20);
        let b0 = vld1q_u8(p);
        let b1 = vld1q_u8(p.add(4));
        let sh = vld1q_s32(C2G_SH_S32.as_ptr());
        let p_lo = vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b0, vld1q_u8(C2G_TBL_LO.as_ptr()))), sh);
        let p_hi = vshlq_u32(vreinterpretq_u32_u8(vqtbl1q_u8(b1, vld1q_u8(C2G_TBL_HI.as_ptr()))), sh);

        let m_7ff = vdupq_n_u32(0x7FF);

        let t0_a = vshrq_n_u32::<14>(p_lo);
        let idx0_a = vandq_u32(vsliq_n_u32::<4>(t0_a, p_lo), m_7ff);
        let tail1_a = vsliq_n_u32::<2>(t0_a, vshrq_n_u32::<18>(p_lo));
        let idx1_a = vandq_u32(vsliq_n_u32::<4>(tail1_a, vshrq_n_u32::<7>(p_lo)), m_7ff);

        let t0_b = vshrq_n_u32::<14>(p_hi);
        let idx0_b = vandq_u32(vsliq_n_u32::<4>(t0_b, p_hi), m_7ff);
        let tail1_b = vsliq_n_u32::<2>(t0_b, vshrq_n_u32::<18>(p_hi));
        let idx1_b = vandq_u32(vsliq_n_u32::<4>(tail1_b, vshrq_n_u32::<7>(p_hi)), m_7ff);

        let a0 = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(idx0_a));
        let a1 = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(idx1_a));
        let a2 = vgetq_lane_u64::<1>(vreinterpretq_u64_u32(idx0_a));
        let a3 = vgetq_lane_u64::<1>(vreinterpretq_u64_u32(idx1_a));
        let b0_64 = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(idx0_b));
        let b1_64 = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(idx1_b));
        let b2_64 = vgetq_lane_u64::<1>(vreinterpretq_u64_u32(idx0_b));
        let b3_64 = vgetq_lane_u64::<1>(vreinterpretq_u64_u32(idx1_b));

        let v0: [u32; 4] = [
            *lut.add((a0 as u32) as usize),
            *lut.add((a1 as u32) as usize),
            *lut.add((a0 >> 32) as usize),
            *lut.add((a1 >> 32) as usize),
        ];
        let v1: [u32; 4] = [
            *lut.add((a2 as u32) as usize),
            *lut.add((a3 as u32) as usize),
            *lut.add((a2 >> 32) as usize),
            *lut.add((a3 >> 32) as usize),
        ];
        let v2: [u32; 4] = [
            *lut.add((b0_64 as u32) as usize),
            *lut.add((b1_64 as u32) as usize),
            *lut.add((b0_64 >> 32) as usize),
            *lut.add((b1_64 >> 32) as usize),
        ];
        let v3: [u32; 4] = [
            *lut.add((b2_64 as u32) as usize),
            *lut.add((b3_64 as u32) as usize),
            *lut.add((b2_64 >> 32) as usize),
            *lut.add((b3_64 >> 32) as usize),
        ];
        [
            vreinterpretq_s8_u32(vld1q_u32(v0.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(v1.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(v2.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(v3.as_ptr())),
        ]
    }

    /// Single-LUT L1-cached (`32 KB`) `Oct1.5` `Td-C3g-O15` (`K=103`, 96 B/256w) unpack of 16 chunks
    /// (8 `E8`-glued pairs = 24 bytes = 64 weights) using 4-wide NEON `vqtbl1q_u8` + `vsliq_n_u32`
    /// bitfield insert + 64-bit lane extraction (`8 mov.d` instead of `16 mov.s`).
    #[inline(always)]
    unsafe fn unpack_c3g_o15_64_neon(blk_ptr: *const u8, q: usize) -> [int8x16_t; 4] {
        let lut = OCT15_FULL_T3_U32.as_ptr();
        let p = blk_ptr.add(q * 24);
        let b0 = vld1q_u8(p);
        let b1 = vld1q_u8(p.add(8));
        let p_lo = vreinterpretq_u32_u8(vqtbl1q_u8(b0, vld1q_u8(C3G_TBL_LO.as_ptr())));
        let p_hi = vreinterpretq_u32_u8(vqtbl1q_u8(b1, vld1q_u8(C3G_TBL_HI.as_ptr())));

        let m_1fff = vdupq_n_u32(0x1FFF);

        let t0_a = vshrq_n_u32::<14>(p_lo);
        let idx0_a = vandq_u32(vsliq_n_u32::<6>(t0_a, p_lo), m_1fff);
        let tail1_a = vsliq_n_u32::<2>(t0_a, vshrq_n_u32::<20>(p_lo));
        let idx1_a = vandq_u32(vsliq_n_u32::<6>(tail1_a, vshrq_n_u32::<7>(p_lo)), m_1fff);

        let t0_b = vshrq_n_u32::<14>(p_hi);
        let idx0_b = vandq_u32(vsliq_n_u32::<6>(t0_b, p_hi), m_1fff);
        let tail1_b = vsliq_n_u32::<2>(t0_b, vshrq_n_u32::<20>(p_hi));
        let idx1_b = vandq_u32(vsliq_n_u32::<6>(tail1_b, vshrq_n_u32::<7>(p_hi)), m_1fff);

        let a0 = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(idx0_a));
        let a1 = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(idx1_a));
        let a2 = vgetq_lane_u64::<1>(vreinterpretq_u64_u32(idx0_a));
        let a3 = vgetq_lane_u64::<1>(vreinterpretq_u64_u32(idx1_a));
        let b0_64 = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(idx0_b));
        let b1_64 = vgetq_lane_u64::<0>(vreinterpretq_u64_u32(idx1_b));
        let b2_64 = vgetq_lane_u64::<1>(vreinterpretq_u64_u32(idx0_b));
        let b3_64 = vgetq_lane_u64::<1>(vreinterpretq_u64_u32(idx1_b));

        let v0: [u32; 4] = [
            *lut.add((a0 as u32) as usize),
            *lut.add((a1 as u32) as usize),
            *lut.add((a0 >> 32) as usize),
            *lut.add((a1 >> 32) as usize),
        ];
        let v1: [u32; 4] = [
            *lut.add((a2 as u32) as usize),
            *lut.add((a3 as u32) as usize),
            *lut.add((a2 >> 32) as usize),
            *lut.add((a3 >> 32) as usize),
        ];
        let v2: [u32; 4] = [
            *lut.add((b0_64 as u32) as usize),
            *lut.add((b1_64 as u32) as usize),
            *lut.add((b0_64 >> 32) as usize),
            *lut.add((b1_64 >> 32) as usize),
        ];
        let v3: [u32; 4] = [
            *lut.add((b2_64 as u32) as usize),
            *lut.add((b3_64 as u32) as usize),
            *lut.add((b2_64 >> 32) as usize),
            *lut.add((b3_64 >> 32) as usize),
        ];
        [
            vreinterpretq_s8_u32(vld1q_u32(v0.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(v1.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(v2.as_ptr())),
            vreinterpretq_s8_u32(vld1q_u32(v3.as_ptr())),
        ]
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn worker_grouped_polytope_sdot<const K: u8, const IS_G32: bool, const B: usize>(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let row_stride = nb * stride;
        let ng = layer.num_groups;

        let tbl0 = load_f24_tbl4(F24_PLANAR_W0.as_ptr());
        let tbl1 = load_f24_tbl4(F24_PLANAR_W1.as_ptr());
        let tbl2 = load_f24_tbl4(F24_PLANAR_W2.as_ptr());
        let tbl3 = load_f24_tbl4(F24_PLANAR_W3.as_ptr());
        let map_lo = vld1q_u8(F24_MAP_LO.as_ptr());
        let map_hi = vld1q_u8(F24_MAP_HI.as_ptr());
        let sh_lo = vld1q_s8(F24_SH_LO.as_ptr());
        let sh_hi = vld1q_s8(F24_SH_HI.as_ptr());
        let mask63 = vdupq_n_u8(63);

        let mut x_ptrs = [std::ptr::null::<i8>(); B];
        let mut xsc_ptrs = [std::ptr::null::<f32>(); B];
        for k in 0..B {
            x_ptrs[k] = x_t0_batch[k].as_ptr();
            xsc_ptrs[k] = x_sc_batch[k].as_ptr();
        }

        let mut r = r0;
        // 4-row unrolled NEON sdot fast path for G128 single-token decode (B=1):
        // shares every x vector load across 4 rows and reduces 4 rows in 3 vpaddq_s32 ops.
        if B == 1 && !IS_G32 {
            let xp_base = x_ptrs[0];
            let xsc_base = xsc_ptrs[0];
            while r + 4 <= r1 {
                let rp0 = mat.data.as_ptr().add(r * row_stride);
                let rp1 = rp0.add(row_stride);
                let rp2 = rp1.add(row_stride);
                let rp3 = rp2.add(row_stride);
                let sc0 = layer.group_scales.as_ptr().add(r * ng);
                let sc1 = sc0.add(ng);
                let sc2 = sc1.add(ng);
                let sc3 = sc2.add(ng);
                let mut sum4 = vdupq_n_f32(0.0);

                for b in 0..nb {
                    let b_off = b * stride;
                    let bp0 = rp0.add(b_off);
                    let bp1 = rp1.add(b_off);
                    let bp2 = rp2.add(b_off);
                    let bp3 = rp3.add(b_off);
                    let base_off = b * DOT_BLOCK_WEIGHTS;
                    let mut a0 = vdupq_n_s32(0);
                    let mut a1 = vdupq_n_s32(0);
                    let mut a2 = vdupq_n_s32(0);
                    let mut a3 = vdupq_n_s32(0);

                    for q in 0..4usize {
                        let xp = xp_base.add(base_off + q * 64);
                        let xv0 = vld1q_s8(xp);
                        let xv1 = vld1q_s8(xp.add(16));
                        let xv2 = vld1q_s8(xp.add(32));
                        let xv3 = vld1q_s8(xp.add(48));

                        let w0 = if K == K_BITS_F24 {
                            unpack_f24_64_neon(bp0, q, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_lo, sh_hi, mask63)
                        } else if K == K_BITS_C2G_O15 {
                            unpack_c2g_o15_64_neon(bp0, q)
                        } else if K == K_BITS_C3G_O15 {
                            unpack_c3g_o15_64_neon(bp0, q)
                        } else {
                            unpack_f600_64_neon(bp0, q)
                        };
                        a0 = vdotq_s32(a0, w0[0], xv0);
                        a0 = vdotq_s32(a0, w0[1], xv1);
                        a0 = vdotq_s32(a0, w0[2], xv2);
                        a0 = vdotq_s32(a0, w0[3], xv3);

                        let w1 = if K == K_BITS_F24 {
                            unpack_f24_64_neon(bp1, q, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_lo, sh_hi, mask63)
                        } else if K == K_BITS_C2G_O15 {
                            unpack_c2g_o15_64_neon(bp1, q)
                        } else if K == K_BITS_C3G_O15 {
                            unpack_c3g_o15_64_neon(bp1, q)
                        } else {
                            unpack_f600_64_neon(bp1, q)
                        };
                        a1 = vdotq_s32(a1, w1[0], xv0);
                        a1 = vdotq_s32(a1, w1[1], xv1);
                        a1 = vdotq_s32(a1, w1[2], xv2);
                        a1 = vdotq_s32(a1, w1[3], xv3);

                        let w2 = if K == K_BITS_F24 {
                            unpack_f24_64_neon(bp2, q, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_lo, sh_hi, mask63)
                        } else if K == K_BITS_C2G_O15 {
                            unpack_c2g_o15_64_neon(bp2, q)
                        } else if K == K_BITS_C3G_O15 {
                            unpack_c3g_o15_64_neon(bp2, q)
                        } else {
                            unpack_f600_64_neon(bp2, q)
                        };
                        a2 = vdotq_s32(a2, w2[0], xv0);
                        a2 = vdotq_s32(a2, w2[1], xv1);
                        a2 = vdotq_s32(a2, w2[2], xv2);
                        a2 = vdotq_s32(a2, w2[3], xv3);

                        let w3 = if K == K_BITS_F24 {
                            unpack_f24_64_neon(bp3, q, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_lo, sh_hi, mask63)
                        } else if K == K_BITS_C2G_O15 {
                            unpack_c2g_o15_64_neon(bp3, q)
                        } else if K == K_BITS_C3G_O15 {
                            unpack_c3g_o15_64_neon(bp3, q)
                        } else {
                            unpack_f600_64_neon(bp3, q)
                        };
                        a3 = vdotq_s32(a3, w3[0], xv0);
                        a3 = vdotq_s32(a3, w3[1], xv1);
                        a3 = vdotq_s32(a3, w3[2], xv2);
                        a3 = vdotq_s32(a3, w3[3], xv3);

                        if (q & 1) == 1 {
                            let g_idx = b * 2 + (q >> 1);
                            if g_idx < ng {
                                let p01 = vpaddq_s32(a0, a1);
                                let p23 = vpaddq_s32(a2, a3);
                                let dots = vcvtq_f32_s32(vpaddq_s32(p01, p23));
                                let wsc_arr = [*sc0.add(g_idx), *sc1.add(g_idx), *sc2.add(g_idx), *sc3.add(g_idx)];
                                let wsc_v = vmulq_n_f32(vld1q_f32(wsc_arr.as_ptr()), *xsc_base.add(g_idx));
                                sum4 = vfmaq_f32(sum4, dots, wsc_v);
                            }
                            a0 = vdupq_n_s32(0);
                            a1 = vdupq_n_s32(0);
                            a2 = vdupq_n_s32(0);
                            a3 = vdupq_n_s32(0);
                        }
                    }
                }
                vst1q_f32(out_batch.as_mut_ptr().add(r - r0), sum4);
                r += 4;
            }
        }

        while r < r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut sum_f = [0.0f32; B];

            for b in 0..nb {
                let blk_ptr = row_ptr.add(b * stride);
                let base_off = b * DOT_BLOCK_WEIGHTS;
                let mut acc = [vdupq_n_s32(0); B];

                for q in 0..4usize {
                    let ws = if K == K_BITS_F24 {
                        unpack_f24_64_neon(
                            blk_ptr, q, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_lo, sh_hi, mask63,
                        )
                    } else if K == K_BITS_C2G_O15 {
                        unpack_c2g_o15_64_neon(blk_ptr, q)
                    } else if K == K_BITS_C3G_O15 {
                        unpack_c3g_o15_64_neon(blk_ptr, q)
                    } else {
                        unpack_f600_64_neon(blk_ptr, q)
                    };
                    let off0 = base_off + q * 64;
                    for k in 0..B {
                        let xp = x_ptrs[k].add(off0);
                        acc[k] = vdotq_s32(acc[k], ws[0], vld1q_s8(xp));
                        acc[k] = vdotq_s32(acc[k], ws[1], vld1q_s8(xp.add(16)));
                    }
                    if IS_G32 {
                        let g_idx = b * 8 + q * 2;
                        if g_idx < ng {
                            let wsc = *sc_row.get_unchecked(g_idx);
                            for k in 0..B {
                                let dot = vaddvq_s32(acc[k]);
                                sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g_idx));
                                acc[k] = vdupq_n_s32(0);
                            }
                        } else {
                            for k in 0..B { acc[k] = vdupq_n_s32(0); }
                        }
                    }
                    for k in 0..B {
                        let xp = x_ptrs[k].add(off0 + 32);
                        acc[k] = vdotq_s32(acc[k], ws[2], vld1q_s8(xp));
                        acc[k] = vdotq_s32(acc[k], ws[3], vld1q_s8(xp.add(16)));
                    }
                    if IS_G32 {
                        let g_idx = b * 8 + q * 2 + 1;
                        if g_idx < ng {
                            let wsc = *sc_row.get_unchecked(g_idx);
                            for k in 0..B {
                                let dot = vaddvq_s32(acc[k]);
                                sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g_idx));
                                acc[k] = vdupq_n_s32(0);
                            }
                        } else {
                            for k in 0..B { acc[k] = vdupq_n_s32(0); }
                        }
                    } else if (q & 1) == 1 {
                        let g_idx = b * 2 + (q >> 1);
                        if g_idx < ng {
                            let wsc = *sc_row.get_unchecked(g_idx);
                            for k in 0..B {
                                let dot = vaddvq_s32(acc[k]);
                                sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g_idx));
                                acc[k] = vdupq_n_s32(0);
                            }
                        } else {
                            for k in 0..B { acc[k] = vdupq_n_s32(0); }
                        }
                    }
                }
            }

            let dst = (r - r0) * B;
            for k in 0..B {
                out_batch[dst + k] = sum_f[k];
            }
            r += 1;
        }
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn dispatch_grouped_polytope_sdot<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        batch: usize,
    ) {
        match batch {
            1 => worker_grouped_polytope_sdot::<K, IS_G32, 1>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
            2 => worker_grouped_polytope_sdot::<K, IS_G32, 2>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
            3 => worker_grouped_polytope_sdot::<K, IS_G32, 3>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
            4 => worker_grouped_polytope_sdot::<K, IS_G32, 4>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
            5 => worker_grouped_polytope_sdot::<K, IS_G32, 5>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
            6 => worker_grouped_polytope_sdot::<K, IS_G32, 6>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
            7 => worker_grouped_polytope_sdot::<K, IS_G32, 7>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
            8 => worker_grouped_polytope_sdot::<K, IS_G32, 8>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
            _ => unreachable!(),
        }
    }

    /// High-bandwidth NEON unpack of `Twindragon-24` (`K=24`, via `vqtbl4q_s8`) and `Twindragon-600`
    /// (`K=60`, via L1 `F600_LUT_U32`) rows `[r0, r1)` directly into row-major `f32` for AMX SGEMM.
    pub unsafe fn decode_rows_f32_polytope_neon<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        r0: usize,
        r1: usize,
        out_f32: &mut [f32],
    ) {
        let mat = &layer.mat;
        let cols = mat.chunks * 4;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let row_stride = nb * stride;
        let ng = layer.num_groups;

        let tbl0 = load_f24_tbl4(F24_PLANAR_W0.as_ptr());
        let tbl1 = load_f24_tbl4(F24_PLANAR_W1.as_ptr());
        let tbl2 = load_f24_tbl4(F24_PLANAR_W2.as_ptr());
        let tbl3 = load_f24_tbl4(F24_PLANAR_W3.as_ptr());
        let map_lo = vld1q_u8(F24_MAP_LO.as_ptr());
        let map_hi = vld1q_u8(F24_MAP_HI.as_ptr());
        let sh_lo = vld1q_s8(F24_SH_LO.as_ptr());
        let sh_hi = vld1q_s8(F24_SH_HI.as_ptr());
        let mask63 = vdupq_n_u8(63);

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let dst_row = out_f32.as_mut_ptr().add((r - r0) * cols);

            for b in 0..nb {
                let blk_ptr = row_ptr.add(b * stride);
                let dst_blk = dst_row.add(b * DOT_BLOCK_WEIGHTS);
                for q in 0..4usize {
                    let ws = if K == K_BITS_F24 {
                        unpack_f24_64_neon(
                            blk_ptr, q, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_lo, sh_hi, mask63,
                        )
                    } else if K == K_BITS_C2G_O15 {
                        unpack_c2g_o15_64_neon(blk_ptr, q)
                    } else if K == K_BITS_C3G_O15 {
                        unpack_c3g_o15_64_neon(blk_ptr, q)
                    } else {
                        unpack_f600_64_neon(blk_ptr, q)
                    };
                    let g0 = q * 2;
                    let g_idx0 = if IS_G32 { b * 8 + g0 } else { b * 2 + (q >> 1) };
                    let g_idx1 = if IS_G32 { b * 8 + g0 + 1 } else { g_idx0 };
                    let sc0 = vdupq_n_f32(*sc_row.get_unchecked(g_idx0));
                    let sc1 = vdupq_n_f32(*sc_row.get_unchecked(g_idx1));
                    let dst_q = dst_blk.add(q * 64);
                    store_w16_scaled_f32(ws[0], sc0, dst_q);
                    store_w16_scaled_f32(ws[1], sc0, dst_q.add(16));
                    store_w16_scaled_f32(ws[2], sc1, dst_q.add(32));
                    store_w16_scaled_f32(ws[3], sc1, dst_q.add(48));
                }
            }
        }
    }

    #[inline(always)]
    unsafe fn store_w16_scaled_f32(w: int8x16_t, sc: float32x4_t, dst: *mut f32) {
        let lo16 = vmovl_s8(vget_low_s8(w));
        let hi16 = vmovl_s8(vget_high_s8(w));
        vst1q_f32(dst, vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))), sc));
        vst1q_f32(dst.add(4), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16))), sc));
        vst1q_f32(dst.add(8), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))), sc));
        vst1q_f32(dst.add(12), vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16))), sc));
    }

    /// High-bandwidth NEON unpack of `HTwistGroupedDotMatrix` rows `[r0, r1)` directly into
    /// row-major `f32` (`(r1 - r0) × cols`) in the RHT domain for Apple Silicon AMX `cblas_sgemm`.
    /// Supports `K ∈ {2, 3, 4, 5}` and both `G128` (`IS_G32 = false`) and `G32` (`IS_G32 = true`).
    pub unsafe fn decode_rows_f32_neon<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        r0: usize,
        r1: usize,
        out_f32: &mut [f32],
    ) {
        let mat = &layer.mat;
        let cols = mat.chunks * 4;
        let nb = mat.num_blocks;
        let q_bytes = mat.qs_bytes_per_block;

        let mask0f = vdupq_n_u8(0x0F);
        let mask03 = vdupq_n_u8(0x03);
        let mask04 = vdupq_n_u8(0x04);
        let mask10 = vdupq_n_u8(0x10);
        let c31 = vdupq_n_s8(31);
        let q_lut = match K {
            1 => vld1q_s8(Q_LUT_K1.as_ptr()),
            2 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };
        let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
        let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());

        macro_rules! unpack_store32_from_q {
            ($q0:expr, $q1:expr, $tw_lane:expr, $sc_vec:expr, $dst_ptr:expr) => {{
                let ev = vuzp1q_s8($q0, $q1);
                let od = vuzp2q_s8($q0, $q1);
                let w_ev = vsubq_s8(od, ev);
                let w_od = vnegq_s8(vaddq_s8(ev, od));
                let wt0 = vzip1q_s8(w_ev, w_od);
                let wt1 = vzip2q_s8(w_ev, w_od);
                let m0 = vtstq_u8($tw_lane, cm0);
                let m1 = vtstq_u8($tw_lane, cm1);
                let w0 = vbslq_s8(m0, wt0, $q0);
                let w1 = vbslq_s8(m1, wt1, $q1);
                store_w16_scaled_f32(w0, $sc_vec, $dst_ptr);
                store_w16_scaled_f32(w1, $sc_vec, $dst_ptr.add(16));
            }};
        }

        macro_rules! unpack_store32 {
            ($u0:expr, $u1:expr, $tw_lane:expr, $sc_vec:expr, $dst_ptr:expr) => {{
                let q0 = vqtbl1q_s8(q_lut, $u0);
                let q1 = vqtbl1q_s8(q_lut, $u1);
                unpack_store32_from_q!(q0, q1, $tw_lane, $sc_vec, $dst_ptr);
            }};
        }

        macro_rules! unpack_store32_k5 {
            ($u0:expr, $u1:expr, $tw_lane:expr, $sc_vec:expr, $dst_ptr:expr) => {{
                let q0 = vsubq_s8(vshlq_n_s8::<1>(vreinterpretq_s8_u8($u0)), c31);
                let q1 = vsubq_s8(vshlq_n_s8::<1>(vreinterpretq_s8_u8($u1)), c31);
                unpack_store32_from_q!(q0, q1, $tw_lane, $sc_vec, $dst_ptr);
            }};
        }

        for r in r0..r1 {
            let dst_row = out_f32.as_mut_ptr().add((r - r0) * cols);

            for b in 0..nb {
                let blk_ptr = layer.block_ptr(r, b);
                let tw8 = vld1_u8(blk_ptr.add(q_bytes));
                let tw_lanes = [
                    vdupq_lane_u8::<0>(tw8),
                    vdupq_lane_u8::<1>(tw8),
                    vdupq_lane_u8::<2>(tw8),
                    vdupq_lane_u8::<3>(tw8),
                    vdupq_lane_u8::<4>(tw8),
                    vdupq_lane_u8::<5>(tw8),
                    vdupq_lane_u8::<6>(tw8),
                    vdupq_lane_u8::<7>(tw8),
                ];
                let dst_blk = dst_row.add(b * DOT_BLOCK_WEIGHTS);

                macro_rules! sc_for_g32 {
                    ($g32:expr) => {{
                        let g_idx = if IS_G32 { b * 8 + $g32 } else { b * 2 + ($g32 >> 2) };
                        vdupq_n_f32(layer.scale_at(r, g_idx))
                    }};
                }

                match K {
                    1 => {
                        let mask01 = vdupq_n_u8(0x01);
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(h * 16));
                            let us = [
                                vandq_u8(qh, mask01),
                                vandq_u8(vshrq_n_u8::<1>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<2>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<3>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<4>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<5>(qh), mask01),
                                vandq_u8(vshrq_n_u8::<6>(qh), mask01),
                                vshrq_n_u8::<7>(qh),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                let sc = sc_for_g32!(g);
                                unpack_store32!(us[sub * 2], us[sub * 2 + 1], tw_lanes[g], sc, dst_blk.add(g * 32));
                            }
                        }
                    }
                    2 => {
                        for pair in 0..4usize {
                            let raw = vld1q_u8(blk_ptr.add(pair * 16));
                            let u0 = vandq_u8(raw, mask03);
                            let u1 = vandq_u8(vshrq_n_u8::<2>(raw), mask03);
                            let u2 = vandq_u8(vshrq_n_u8::<4>(raw), mask03);
                            let u3 = vshrq_n_u8::<6>(raw);
                            let sc0 = sc_for_g32!(pair * 2);
                            let sc1 = sc_for_g32!(pair * 2 + 1);
                            unpack_store32!(u0, u1, tw_lanes[pair * 2], sc0, dst_blk.add(pair * 64));
                            unpack_store32!(u2, u3, tw_lanes[pair * 2 + 1], sc1, dst_blk.add(pair * 64 + 32));
                        }
                    }
                    3 => {
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(64 + h * 16));
                            let hs = [
                                vandq_u8(vshlq_n_u8::<2>(qh), mask04),
                                vandq_u8(vshlq_n_u8::<1>(qh), mask04),
                                vandq_u8(qh, mask04),
                                vandq_u8(vshrq_n_u8::<1>(qh), mask04),
                                vandq_u8(vshrq_n_u8::<2>(qh), mask04),
                                vandq_u8(vshrq_n_u8::<3>(qh), mask04),
                                vandq_u8(vshrq_n_u8::<4>(qh), mask04),
                                vandq_u8(vshrq_n_u8::<5>(qh), mask04),
                            ];
                            for sub in 0..2usize {
                                let raw = vld1q_u8(blk_ptr.add((h * 2 + sub) * 16));
                                let u0 = vorrq_u8(vandq_u8(raw, mask03), hs[sub * 4]);
                                let u1 = vorrq_u8(vandq_u8(vshrq_n_u8::<2>(raw), mask03), hs[sub * 4 + 1]);
                                let u2 = vorrq_u8(vandq_u8(vshrq_n_u8::<4>(raw), mask03), hs[sub * 4 + 2]);
                                let u3 = vorrq_u8(vshrq_n_u8::<6>(raw), hs[sub * 4 + 3]);
                                let g0 = h * 4 + sub * 2;
                                let sc0 = sc_for_g32!(g0);
                                let sc1 = sc_for_g32!(g0 + 1);
                                unpack_store32!(u0, u1, tw_lanes[g0], sc0, dst_blk.add(h * 128 + sub * 64));
                                unpack_store32!(u2, u3, tw_lanes[g0 + 1], sc1, dst_blk.add(h * 128 + sub * 64 + 32));
                            }
                        }
                    }
                    4 => {
                        for g in 0..8usize {
                            let raw = vld1q_u8(blk_ptr.add(g * 16));
                            let u0 = vandq_u8(raw, mask0f);
                            let u1 = vshrq_n_u8::<4>(raw);
                            let sc = sc_for_g32!(g);
                            unpack_store32!(u0, u1, tw_lanes[g], sc, dst_blk.add(g * 32));
                        }
                    }
                    5 => {
                        for h in 0..2usize {
                            let qh = vld1q_u8(blk_ptr.add(128 + h * 16));
                            let hs = [
                                vandq_u8(vshlq_n_u8::<4>(qh), mask10),
                                vandq_u8(vshlq_n_u8::<3>(qh), mask10),
                                vandq_u8(vshlq_n_u8::<2>(qh), mask10),
                                vandq_u8(vshlq_n_u8::<1>(qh), mask10),
                                vandq_u8(qh, mask10),
                                vandq_u8(vshrq_n_u8::<1>(qh), mask10),
                                vandq_u8(vshrq_n_u8::<2>(qh), mask10),
                                vandq_u8(vshrq_n_u8::<3>(qh), mask10),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                let raw = vld1q_u8(blk_ptr.add(g * 16));
                                let u0 = vorrq_u8(vandq_u8(raw, mask0f), hs[sub * 2]);
                                let u1 = vorrq_u8(vshrq_n_u8::<4>(raw), hs[sub * 2 + 1]);
                                let sc = sc_for_g32!(g);
                                unpack_store32_k5!(u0, u1, tw_lanes[g], sc, dst_blk.add(g * 32));
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_dot {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32::<0b01_00_11_10>(s1));
        let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b10_11_00_01>(s2));
        _mm_cvtsi128_si32(s3)
    }

    /// AVX2 `vpmaddubsw` + `vpmaddwd` grouped `H-Twist` dot kernel (`K ∈ {2, 3, 4, 5}`, `G128`/`G32`)
    /// for `x`-side twist (`|β̄*x| <= 126`, `qmax <= 63`).
    ///
    /// Computes `dot(2u - c_max, xv) = 2 * dot(u, xv) - c_max * sum(xv)` in 8 AVX2 instructions per
    /// 32 weights with zero `i16` overflow (`2 * 31 * 126 = 7,812 << 32,767`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn worker_grouped_avx2_xside<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let c_max: i32 = (1i32 << K) - 1;

        let mask0f = _mm_set1_epi8(0x0F);
        let mask03 = _mm_set1_epi8(0x03);
        let mask04 = _mm_set1_epi8(0x04);
        let mask10 = _mm_set1_epi8(0x10);
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_16 = _mm256_set1_epi16(1);
        let bit_mask = _mm256_setr_epi8(
            1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8,
            16, 16, 16, 16, 32, 32, 32, 32, 64, 64, 64, 64, -128, -128, -128, -128,
        );

        let xt0_ptr = x_t0.as_ptr();
        let xt1_ptr = x_t1.as_ptr();

        macro_rules! dot32_u_xside {
            ($acc_u:expr, $acc_s:expr, $u0:expr, $u1:expr, $tw_byte:expr, $off:expr) => {{
                let u_vec = _mm256_set_m128i($u1, $u0);
                let tw_b = _mm256_set1_epi8($tw_byte as i8);
                let eq = _mm256_cmpeq_epi8(_mm256_and_si256(tw_b, bit_mask), bit_mask);
                let x0 = _mm256_loadu_si256(xt0_ptr.add($off) as *const __m256i);
                let x1 = _mm256_loadu_si256(xt1_ptr.add($off) as *const __m256i);
                let xv = _mm256_blendv_epi8(x0, x1, eq);
                let pu = _mm256_maddubs_epi16(u_vec, xv);
                let ps = _mm256_maddubs_epi16(ones_u8, xv);
                $acc_u = _mm256_add_epi32($acc_u, _mm256_madd_epi16(pu, ones_16));
                $acc_s = _mm256_add_epi32($acc_s, _mm256_madd_epi16(ps, ones_16));
            }};
        }

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut sum_f = 0.0f32;

            for b in 0..nb {
                let blk_ptr = row_ptr.add(b * stride);
                let tw_ptr = blk_ptr.add(q_bytes);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                let mut acc_u = _mm256_setzero_si256();
                let mut acc_s = _mm256_setzero_si256();

                macro_rules! finish_step {
                    ($g32:expr) => {{
                        if IS_G32 {
                            let g_idx = b * 8 + $g32;
                            if g_idx < ng {
                                let dot = 2 * hsum256_epi32(acc_u) - c_max * hsum256_epi32(acc_s);
                                sum_f += (dot as f32) * (*sc_row.get_unchecked(g_idx)) * (*x_scales.get_unchecked(g_idx));
                            }
                            acc_u = _mm256_setzero_si256();
                            acc_s = _mm256_setzero_si256();
                        } else if ($g32 & 3) == 3 {
                            let g_idx = b * 2 + ($g32 >> 2);
                            if g_idx < ng {
                                let dot = 2 * hsum256_epi32(acc_u) - c_max * hsum256_epi32(acc_s);
                                sum_f += (dot as f32) * (*sc_row.get_unchecked(g_idx)) * (*x_scales.get_unchecked(g_idx));
                            }
                            acc_u = _mm256_setzero_si256();
                            acc_s = _mm256_setzero_si256();
                        }
                    }};
                }

                match K {
                    1 => {
                        let mask01 = _mm_set1_epi8(0x01);
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(h * 16) as *const __m128i);
                            let us = [
                                _mm_and_si128(qh, mask01),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<4>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<5>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<6>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<7>(qh), mask01),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                dot32_u_xside!(acc_u, acc_s, us[sub * 2], us[sub * 2 + 1], *tw_ptr.add(g), base_off + g * 32);
                                finish_step!(g);
                            }
                        }
                    }
                    2 => {
                        for pair in 0..4usize {
                            let raw = _mm_loadu_si128(blk_ptr.add(pair * 16) as *const __m128i);
                            let u0 = _mm_and_si128(raw, mask03);
                            let u1 = _mm_and_si128(_mm_srli_epi16::<2>(raw), mask03);
                            let u2 = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask03);
                            let u3 = _mm_and_si128(_mm_srli_epi16::<6>(raw), mask03);
                            dot32_u_xside!(acc_u, acc_s, u0, u1, *tw_ptr.add(pair * 2), base_off + pair * 64);
                            finish_step!(pair * 2);
                            dot32_u_xside!(acc_u, acc_s, u2, u3, *tw_ptr.add(pair * 2 + 1), base_off + pair * 64 + 32);
                            finish_step!(pair * 2 + 1);
                        }
                    }
                    3 => {
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(64 + h * 16) as *const __m128i);
                            let hs = [
                                _mm_and_si128(_mm_slli_epi16::<2>(qh), mask04),
                                _mm_and_si128(_mm_slli_epi16::<1>(qh), mask04),
                                _mm_and_si128(qh, mask04),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<4>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<5>(qh), mask04),
                            ];
                            for sub in 0..2usize {
                                let raw = _mm_loadu_si128(blk_ptr.add((h * 2 + sub) * 16) as *const __m128i);
                                let u0 = _mm_or_si128(_mm_and_si128(raw, mask03), hs[sub * 4]);
                                let u1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<2>(raw), mask03), hs[sub * 4 + 1]);
                                let u2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask03), hs[sub * 4 + 2]);
                                let u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<6>(raw), mask03), hs[sub * 4 + 3]);
                                let g0 = h * 4 + sub * 2;
                                dot32_u_xside!(acc_u, acc_s, u0, u1, *tw_ptr.add(g0), base_off + h * 128 + sub * 64);
                                finish_step!(g0);
                                dot32_u_xside!(acc_u, acc_s, u2, u3, *tw_ptr.add(g0 + 1), base_off + h * 128 + sub * 64 + 32);
                                finish_step!(g0 + 1);
                            }
                        }
                    }
                    4 => {
                        for g in 0..8usize {
                            let raw = _mm_loadu_si128(blk_ptr.add(g * 16) as *const __m128i);
                            let u0 = _mm_and_si128(raw, mask0f);
                            let u1 = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
                            dot32_u_xside!(acc_u, acc_s, u0, u1, *tw_ptr.add(g), base_off + g * 32);
                            finish_step!(g);
                        }
                    }
                    5 => {
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(128 + h * 16) as *const __m128i);
                            let hs = [
                                _mm_and_si128(_mm_slli_epi16::<4>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<3>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<2>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<1>(qh), mask10),
                                _mm_and_si128(qh, mask10),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask10),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask10),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask10),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                let raw = _mm_loadu_si128(blk_ptr.add(g * 16) as *const __m128i);
                                let u0 = _mm_or_si128(_mm_and_si128(raw, mask0f), hs[sub * 2]);
                                let u1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f), hs[sub * 2 + 1]);
                                dot32_u_xside!(acc_u, acc_s, u0, u1, *tw_ptr.add(g), base_off + g * 32);
                                finish_step!(g);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            out_slice[r - r0] = sum_f;
        }
    }

    /// 4-token batched AVX2 `vpmaddubsw` + `vpmaddwd` grouped `H-Twist` prefill kernel
    /// (`K ∈ {2, 3, 4, 5}`, `G128`/`G32`, `x`-side twist `qmax <= 63`, const-generic `B ∈ 1..=4`).
    /// Unpacks every weight block ONCE and keeps all accumulators in YMM registers (zero stack spills!).
    #[target_feature(enable = "avx2")]
    pub unsafe fn worker_grouped_avx2_matmat4_xside<const K: u8, const IS_G32: bool, const B: usize>(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_t1_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let q_bytes = mat.qs_bytes_per_block;
        let ng = layer.num_groups;
        let c_max: i32 = (1i32 << K) - 1;

        let mask0f = _mm_set1_epi8(0x0F);
        let mask03 = _mm_set1_epi8(0x03);
        let mask04 = _mm_set1_epi8(0x04);
        let mask10 = _mm_set1_epi8(0x10);
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_16 = _mm256_set1_epi16(1);
        let bit_mask = _mm256_setr_epi8(
            1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8,
            16, 16, 16, 16, 32, 32, 32, 32, 64, 64, 64, 64, -128, -128, -128, -128,
        );

        let xt0_0 = x_t0_batch[0].as_ptr();
        let xt0_1 = x_t0_batch[1.min(B - 1)].as_ptr();
        let xt0_2 = x_t0_batch[2.min(B - 1)].as_ptr();
        let xt0_3 = x_t0_batch[3.min(B - 1)].as_ptr();
        let xt1_0 = x_t1_batch[0].as_ptr();
        let xt1_1 = x_t1_batch[1.min(B - 1)].as_ptr();
        let xt1_2 = x_t1_batch[2.min(B - 1)].as_ptr();
        let xt1_3 = x_t1_batch[3.min(B - 1)].as_ptr();

        for r in r0..r1 {
            let mut sum_f0 = 0.0f32;
            let mut sum_f1 = 0.0f32;
            let mut sum_f2 = 0.0f32;
            let mut sum_f3 = 0.0f32;

            for b in 0..nb {
                let blk_ptr = layer.block_ptr(r, b);
                let tw_ptr = blk_ptr.add(q_bytes);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                let mut au0 = _mm256_setzero_si256();
                let mut as0 = _mm256_setzero_si256();
                let mut au1 = _mm256_setzero_si256();
                let mut as1 = _mm256_setzero_si256();
                let mut au2 = _mm256_setzero_si256();
                let mut as2 = _mm256_setzero_si256();
                let mut au3 = _mm256_setzero_si256();
                let mut as3 = _mm256_setzero_si256();

                macro_rules! dot_one {
                    ($au:expr, $as_:expr, $u_vec:expr, $eq:expr, $x0p:expr, $x1p:expr, $off:expr) => {{
                        let x0 = _mm256_loadu_si256($x0p.add($off) as *const __m256i);
                        let x1 = _mm256_loadu_si256($x1p.add($off) as *const __m256i);
                        let xv = _mm256_blendv_epi8(x0, x1, $eq);
                        let pu = _mm256_maddubs_epi16($u_vec, xv);
                        let ps = _mm256_maddubs_epi16(ones_u8, xv);
                        $au = _mm256_add_epi32($au, _mm256_madd_epi16(pu, ones_16));
                        $as_ = _mm256_add_epi32($as_, _mm256_madd_epi16(ps, ones_16));
                    }};
                }

                macro_rules! dot32_u_b4 {
                    ($u0:expr, $u1:expr, $tw_byte:expr, $off:expr) => {{
                        let u_vec = _mm256_set_m128i($u1, $u0);
                        let tw_b = _mm256_set1_epi8($tw_byte as i8);
                        let eq = _mm256_cmpeq_epi8(_mm256_and_si256(tw_b, bit_mask), bit_mask);
                        dot_one!(au0, as0, u_vec, eq, xt0_0, xt1_0, $off);
                        if B > 1 { dot_one!(au1, as1, u_vec, eq, xt0_1, xt1_1, $off); }
                        if B > 2 { dot_one!(au2, as2, u_vec, eq, xt0_2, xt1_2, $off); }
                        if B > 3 { dot_one!(au3, as3, u_vec, eq, xt0_3, xt1_3, $off); }
                    }};
                }

                macro_rules! flush_b4 {
                    ($g_idx:expr) => {{
                        if $g_idx < ng {
                            let ws = layer.scale_at(r, $g_idx);
                            sum_f0 += ((2 * hsum256_epi32(au0) - c_max * hsum256_epi32(as0)) as f32) * ws * (*x_sc_batch[0].get_unchecked($g_idx));
                            if B > 1 {
                                sum_f1 += ((2 * hsum256_epi32(au1) - c_max * hsum256_epi32(as1)) as f32) * ws * (*x_sc_batch[1].get_unchecked($g_idx));
                            }
                            if B > 2 {
                                sum_f2 += ((2 * hsum256_epi32(au2) - c_max * hsum256_epi32(as2)) as f32) * ws * (*x_sc_batch[2].get_unchecked($g_idx));
                            }
                            if B > 3 {
                                sum_f3 += ((2 * hsum256_epi32(au3) - c_max * hsum256_epi32(as3)) as f32) * ws * (*x_sc_batch[3].get_unchecked($g_idx));
                            }
                        }
                        au0 = _mm256_setzero_si256();
                        as0 = _mm256_setzero_si256();
                        if B > 1 { au1 = _mm256_setzero_si256(); as1 = _mm256_setzero_si256(); }
                        if B > 2 { au2 = _mm256_setzero_si256(); as2 = _mm256_setzero_si256(); }
                        if B > 3 { au3 = _mm256_setzero_si256(); as3 = _mm256_setzero_si256(); }
                    }};
                }

                macro_rules! finish_step_b4 {
                    ($g32:expr) => {{
                        if IS_G32 {
                            flush_b4!(b * 8 + $g32);
                        } else if ($g32 & 3) == 3 {
                            flush_b4!(b * 2 + ($g32 >> 2));
                        }
                    }};
                }

                match K {
                    1 => {
                        let mask01 = _mm_set1_epi8(0x01);
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(h * 16) as *const __m128i);
                            let us = [
                                _mm_and_si128(qh, mask01),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<4>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<5>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<6>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<7>(qh), mask01),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                dot32_u_b4!(us[sub * 2], us[sub * 2 + 1], *tw_ptr.add(g), base_off + g * 32);
                                finish_step_b4!(g);
                            }
                        }
                    }
                    2 => {
                        for pair in 0..4usize {
                            let raw = _mm_loadu_si128(blk_ptr.add(pair * 16) as *const __m128i);
                            let u0 = _mm_and_si128(raw, mask03);
                            let u1 = _mm_and_si128(_mm_srli_epi16::<2>(raw), mask03);
                            let u2 = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask03);
                            let u3 = _mm_and_si128(_mm_srli_epi16::<6>(raw), mask03);
                            dot32_u_b4!(u0, u1, *tw_ptr.add(pair * 2), base_off + pair * 64);
                            finish_step_b4!(pair * 2);
                            dot32_u_b4!(u2, u3, *tw_ptr.add(pair * 2 + 1), base_off + pair * 64 + 32);
                            finish_step_b4!(pair * 2 + 1);
                        }
                    }
                    3 => {
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(64 + h * 16) as *const __m128i);
                            let hs = [
                                _mm_and_si128(_mm_slli_epi16::<2>(qh), mask04),
                                _mm_and_si128(_mm_slli_epi16::<1>(qh), mask04),
                                _mm_and_si128(qh, mask04),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<4>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<5>(qh), mask04),
                            ];
                            for sub in 0..2usize {
                                let raw = _mm_loadu_si128(blk_ptr.add((h * 2 + sub) * 16) as *const __m128i);
                                let u0 = _mm_or_si128(_mm_and_si128(raw, mask03), hs[sub * 4]);
                                let u1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<2>(raw), mask03), hs[sub * 4 + 1]);
                                let u2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask03), hs[sub * 4 + 2]);
                                let u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<6>(raw), mask03), hs[sub * 4 + 3]);
                                let g0 = h * 4 + sub * 2;
                                dot32_u_b4!(u0, u1, *tw_ptr.add(g0), base_off + h * 128 + sub * 64);
                                finish_step_b4!(g0);
                                dot32_u_b4!(u2, u3, *tw_ptr.add(g0 + 1), base_off + h * 128 + sub * 64 + 32);
                                finish_step_b4!(g0 + 1);
                            }
                        }
                    }
                    4 => {
                        for g in 0..8usize {
                            let raw = _mm_loadu_si128(blk_ptr.add(g * 16) as *const __m128i);
                            let u0 = _mm_and_si128(raw, mask0f);
                            let u1 = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
                            dot32_u_b4!(u0, u1, *tw_ptr.add(g), base_off + g * 32);
                            finish_step_b4!(g);
                        }
                    }
                    5 => {
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(128 + h * 16) as *const __m128i);
                            let hs = [
                                _mm_and_si128(_mm_slli_epi16::<4>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<3>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<2>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<1>(qh), mask10),
                                _mm_and_si128(qh, mask10),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask10),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask10),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask10),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                let raw = _mm_loadu_si128(blk_ptr.add(g * 16) as *const __m128i);
                                let u0 = _mm_or_si128(_mm_and_si128(raw, mask0f), hs[sub * 2]);
                                let u1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f), hs[sub * 2 + 1]);
                                dot32_u_b4!(u0, u1, *tw_ptr.add(g), base_off + g * 32);
                                finish_step_b4!(g);
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
            let dst = (r - r0) * B;
            out_batch[dst] = sum_f0;
            if B > 1 { out_batch[dst + 1] = sum_f1; }
            if B > 2 { out_batch[dst + 2] = sum_f2; }
            if B > 3 { out_batch[dst + 3] = sum_f3; }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn dispatch_grouped_avx2_matmat4_xside(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_t1_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        batch: usize,
    ) {
        let is_g32 = layer.group_chunks == 8;
        macro_rules! run_k {
            ($K:literal, $G32:literal) => {
                match batch {
                    1 => worker_grouped_avx2_matmat4_xside::<$K, $G32, 1>(layer, x_t0_batch, x_t1_batch, x_sc_batch, out_batch, r0, r1),
                    2 => worker_grouped_avx2_matmat4_xside::<$K, $G32, 2>(layer, x_t0_batch, x_t1_batch, x_sc_batch, out_batch, r0, r1),
                    3 => worker_grouped_avx2_matmat4_xside::<$K, $G32, 3>(layer, x_t0_batch, x_t1_batch, x_sc_batch, out_batch, r0, r1),
                    4 => worker_grouped_avx2_matmat4_xside::<$K, $G32, 4>(layer, x_t0_batch, x_t1_batch, x_sc_batch, out_batch, r0, r1),
                    _ => unreachable!(),
                }
            };
        }
        match (layer.mat.k_bits, is_g32) {
            (1, false) => run_k!(1, false),
            (1, true) => run_k!(1, true),
            (2, false) => run_k!(2, false),
            (2, true) => run_k!(2, true),
            (3, false) => run_k!(3, false),
            (3, true) => run_k!(3, true),
            (4, false) => run_k!(4, false),
            (4, true) => run_k!(4, true),
            (5, false) => run_k!(5, false),
            (5, true) => run_k!(5, true),
            (24, false) => dispatch_grouped_polytope_x86::<24, false>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (24, true) => dispatch_grouped_polytope_x86::<24, true>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (60, false) => dispatch_grouped_polytope_x86::<60, false>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (60, true) => dispatch_grouped_polytope_x86::<60, true>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (102, false) => dispatch_grouped_polytope_x86::<102, false>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (102, true) => dispatch_grouped_polytope_x86::<102, true>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (103, false) => dispatch_grouped_polytope_x86::<103, false>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            (103, true) => dispatch_grouped_polytope_x86::<103, true>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1, batch),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    unsafe fn load_f24_g32_u32(blk_ptr: *const u8, g: usize, lut: &[u32; 64]) -> __m256i {
        let p = blk_ptr.add(g * 6);
        let p_lo = (*p as u32) | ((*p.add(1) as u32) << 8) | ((*p.add(2) as u32) << 16);
        let p_hi = (*p.add(3) as u32) | ((*p.add(4) as u32) << 8) | ((*p.add(5) as u32) << 16);
        let arr: [u32; 8] = [
            *lut.get_unchecked((p_lo & 63) as usize),
            *lut.get_unchecked(((p_lo >> 6) & 63) as usize),
            *lut.get_unchecked(((p_lo >> 12) & 63) as usize),
            *lut.get_unchecked(((p_lo >> 18) & 63) as usize),
            *lut.get_unchecked((p_hi & 63) as usize),
            *lut.get_unchecked(((p_hi >> 6) & 63) as usize),
            *lut.get_unchecked(((p_hi >> 12) & 63) as usize),
            *lut.get_unchecked(((p_hi >> 18) & 63) as usize),
        ];
        _mm256_loadu_si256(arr.as_ptr() as *const __m256i)
    }

    #[inline(always)]
    unsafe fn load_f600_g32_u32(blk_ptr: *const u8, g: usize, lut: &[u32; 256]) -> __m256i {
        let p = blk_ptr.add(g * 8);
        let arr: [u32; 8] = [
            *lut.get_unchecked(*p as usize),
            *lut.get_unchecked(*p.add(1) as usize),
            *lut.get_unchecked(*p.add(2) as usize),
            *lut.get_unchecked(*p.add(3) as usize),
            *lut.get_unchecked(*p.add(4) as usize),
            *lut.get_unchecked(*p.add(5) as usize),
            *lut.get_unchecked(*p.add(6) as usize),
            *lut.get_unchecked(*p.add(7) as usize),
        ];
        _mm256_loadu_si256(arr.as_ptr() as *const __m256i)
    }

    const C2G_AVX2_SHUF: [u8; 32] = [
        0, 1, 2, 255, 0, 1, 2, 255, 2, 3, 4, 255, 2, 3, 4, 255,
        5, 6, 7, 255, 5, 6, 7, 255, 7, 8, 9, 255, 7, 8, 9, 255,
    ];
    const C2G_AVX2_SH_H: [i32; 8] = [0, 7, 4, 11, 0, 7, 4, 11];
    const C2G_AVX2_SH_T: [i32; 8] = [14, 16, 18, 20, 14, 16, 18, 20];
    const C2G_AVX2_SH_D0: [i32; 8] = [14, 14, 18, 18, 14, 14, 18, 18];

    const C3G_AVX2_SHUF: [u8; 32] = [
        0, 1, 2, 255, 0, 1, 2, 255, 3, 4, 5, 255, 3, 4, 5, 255,
        6, 7, 8, 255, 6, 7, 8, 255, 9, 10, 11, 255, 9, 10, 11, 255,
    ];
    const C3G_AVX2_SH_H: [i32; 8] = [0, 7, 0, 7, 0, 7, 0, 7];
    const C3G_AVX2_SH_T: [i32; 8] = [14, 18, 14, 18, 14, 18, 14, 18];

    /// Vectorized AVX2 `vpshufb + vpsrlvd + vpgatherdd` unpack of 8 `Td-C2g-O15` chunks (32 weights = 10 bytes).
    /// Zero scalar bit-unpack loops and zero stack-array store-forwarding stalls.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_c2g_o15_g32_u32(blk_ptr: *const u8, g: usize) -> __m256i {
        let p = blk_ptr.add(g * 10);
        let lo8 = _mm_loadl_epi64(p as *const __m128i);
        let hi2 = _mm_cvtsi32_si128((p.add(8) as *const u16).read_unaligned() as i32);
        let raw = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo8, hi2));
        let pv = _mm256_shuffle_epi8(raw, _mm256_loadu_si256(C2G_AVX2_SHUF.as_ptr() as *const __m256i));
        let h_part = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_slli_epi32::<4>(pv), _mm256_loadu_si256(C2G_AVX2_SH_H.as_ptr() as *const __m256i)),
            _mm256_set1_epi32(0x7F0),
        );
        let t_part = _mm256_and_si256(
            _mm256_srlv_epi32(pv, _mm256_loadu_si256(C2G_AVX2_SH_T.as_ptr() as *const __m256i)),
            _mm256_set1_epi32(0xC),
        );
        let d0_part = _mm256_and_si256(
            _mm256_srlv_epi32(pv, _mm256_loadu_si256(C2G_AVX2_SH_D0.as_ptr() as *const __m256i)),
            _mm256_set1_epi32(0x3),
        );
        let idx = _mm256_or_si256(_mm256_or_si256(h_part, t_part), d0_part);
        _mm256_i32gather_epi32::<4>(OCT15_FULL_T2_U32.as_ptr() as *const i32, idx)
    }

    /// Vectorized AVX2 `vpshufb + vpsrlvd + vpgatherdd` unpack of 8 `Td-C3g-O15` chunks (32 weights = 12 bytes).
    /// Zero scalar bit-unpack loops and zero stack-array store-forwarding stalls.
    #[target_feature(enable = "avx2")]
    #[inline]
    unsafe fn load_c3g_o15_g32_u32(blk_ptr: *const u8, g: usize) -> __m256i {
        let p = blk_ptr.add(g * 12);
        let lo8 = _mm_loadl_epi64(p as *const __m128i);
        let hi4 = _mm_cvtsi32_si128((p.add(8) as *const i32).read_unaligned());
        let raw = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo8, hi4));
        let pv = _mm256_shuffle_epi8(raw, _mm256_loadu_si256(C3G_AVX2_SHUF.as_ptr() as *const __m256i));
        let h_part = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_slli_epi32::<6>(pv), _mm256_loadu_si256(C3G_AVX2_SH_H.as_ptr() as *const __m256i)),
            _mm256_set1_epi32(0x1FC0),
        );
        let t_part = _mm256_and_si256(
            _mm256_srlv_epi32(pv, _mm256_loadu_si256(C3G_AVX2_SH_T.as_ptr() as *const __m256i)),
            _mm256_set1_epi32(0x3C),
        );
        let d0_part = _mm256_and_si256(_mm256_srli_epi32::<14>(pv), _mm256_set1_epi32(0x3));
        let idx = _mm256_or_si256(_mm256_or_si256(h_part, t_part), d0_part);
        _mm256_i32gather_epi32::<4>(OCT15_FULL_T3_U32.as_ptr() as *const i32, idx)
    }

    /// AVX2 grouped polytope kernel:
    /// - `F24` (bias=2), `F600` (bias=30), `Td-C2g-O15` (bias=40): `vpmaddubsw + vpmaddwd` with zero `i16`
    ///   saturation even at full `A8` (`qmax=127`, max pairwise sum `80*127*2 = 20,320 < 32,767`).
    /// - `Td-C3g-O15` (`|w| <= 88`): direct signed `i16` `vpmaddwd` (zero bias, zero `acc_s`, zero saturation at `A8`).
    #[target_feature(enable = "avx2")]
    pub unsafe fn worker_grouped_polytope_avx2<const K: u8, const IS_G32: bool, const B: usize>(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let bias: i32 = if K == K_BITS_F24 {
            2
        } else if K == K_BITS_C2G_O15 {
            40
        } else if K == K_BITS_C3G_O15 {
            0
        } else {
            30
        };

        let ones_u8 = _mm256_set1_epi8(1);
        let ones_16 = _mm256_set1_epi16(1);
        let bias40_v = _mm256_set1_epi8(40);

        let mut x_ptrs = [std::ptr::null::<i8>(); B];
        let mut xsc_ptrs = [std::ptr::null::<f32>(); B];
        for k in 0..B {
            x_ptrs[k] = x_t0_batch[k].as_ptr();
            xsc_ptrs[k] = x_sc_batch[k].as_ptr();
        }

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut sum_f = [0.0f32; B];

            for b in 0..nb {
                let blk_ptr = row_ptr.add(b * stride);
                let base_off = b * DOT_BLOCK_WEIGHTS;
                let mut acc_u = [_mm256_setzero_si256(); B];
                let mut acc_s = [_mm256_setzero_si256(); B];

                for g in 0..8usize {
                    let off = base_off + g * 32;
                    if K == K_BITS_C3G_O15 {
                        let w_i8 = load_c3g_o15_g32_u32(blk_ptr, g);
                        let w_lo16 = _mm256_cvtepi8_epi16(_mm256_castsi256_si128(w_i8));
                        let w_hi16 = _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(w_i8));
                        for k in 0..B {
                            let xp = x_ptrs[k].add(off);
                            let x_lo16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp as *const __m128i));
                            let x_hi16 = _mm256_cvtepi8_epi16(_mm_loadu_si128(xp.add(16) as *const __m128i));
                            acc_u[k] = _mm256_add_epi32(acc_u[k], _mm256_madd_epi16(w_lo16, x_lo16));
                            acc_u[k] = _mm256_add_epi32(acc_u[k], _mm256_madd_epi16(w_hi16, x_hi16));
                        }
                    } else {
                        let w_u8 = if K == K_BITS_F24 {
                            load_f24_g32_u32(blk_ptr, g, &F24_LUT_U32_BIAS2)
                        } else if K == K_BITS_C2G_O15 {
                            _mm256_add_epi8(load_c2g_o15_g32_u32(blk_ptr, g), bias40_v)
                        } else {
                            load_f600_g32_u32(blk_ptr, g, &F600_LUT_U32_BIAS30)
                        };
                        for k in 0..B {
                            let xv = _mm256_loadu_si256(x_ptrs[k].add(off) as *const __m256i);
                            let pu = _mm256_maddubs_epi16(w_u8, xv);
                            let ps = _mm256_maddubs_epi16(ones_u8, xv);
                            acc_u[k] = _mm256_add_epi32(acc_u[k], _mm256_madd_epi16(pu, ones_16));
                            acc_s[k] = _mm256_add_epi32(acc_s[k], _mm256_madd_epi16(ps, ones_16));
                        }
                    }
                    if IS_G32 {
                        let g_idx = b * 8 + g;
                        if g_idx < ng {
                            let wsc = *sc_row.get_unchecked(g_idx);
                            for k in 0..B {
                                let dot = if K == K_BITS_C3G_O15 {
                                    hsum256_epi32(acc_u[k])
                                } else {
                                    hsum256_epi32(acc_u[k]) - bias * hsum256_epi32(acc_s[k])
                                };
                                sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g_idx));
                                acc_u[k] = _mm256_setzero_si256();
                                acc_s[k] = _mm256_setzero_si256();
                            }
                        } else {
                            for k in 0..B {
                                acc_u[k] = _mm256_setzero_si256();
                                acc_s[k] = _mm256_setzero_si256();
                            }
                        }
                    } else if (g & 3) == 3 {
                        let g_idx = b * 2 + (g >> 2);
                        if g_idx < ng {
                            let wsc = *sc_row.get_unchecked(g_idx);
                            for k in 0..B {
                                let dot = if K == K_BITS_C3G_O15 {
                                    hsum256_epi32(acc_u[k])
                                } else {
                                    hsum256_epi32(acc_u[k]) - bias * hsum256_epi32(acc_s[k])
                                };
                                sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g_idx));
                                acc_u[k] = _mm256_setzero_si256();
                                acc_s[k] = _mm256_setzero_si256();
                            }
                        } else {
                            for k in 0..B {
                                acc_u[k] = _mm256_setzero_si256();
                                acc_s[k] = _mm256_setzero_si256();
                            }
                        }
                    }
                }
            }

            let dst = (r - r0) * B;
            for k in 0..B {
                out_batch[dst + k] = sum_f[k];
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn hsum512_epi32(v: __m512i) -> i32 {
        let lo = _mm512_castsi512_si256(v);
        let hi = _mm512_extracti64x4_epi64::<1>(v);
        hsum256_epi32(_mm256_add_epi32(lo, hi))
    }

    /// AVX-512 (VBMI + VNNI) polytope kernel:
    /// AVX-512 VBMI + VNNI grouped polytope kernel (`F24` bias=2, `F600` bias=30):
    /// - `Twindragon-24`: pure AVX-512 VBMI 6-bit unpack (ZERO scalar loop!) + 4 in-register 64-byte ZMM
    ///   tables via `_mm512_permutexvar_epi8` (`vpermb`, ZERO LUT loads) + `_mm512_dpbusd_epi32` (`vpdpbusd`).
    /// - `Twindragon-600`: 64-weight `_mm512_dpbusd_epi32` (`vpdpbusd`) from L1 `F600_LUT_U32_BIAS30`.
    /// - Hoists `bias * sum(x)` out of the row loop (halving `vpdpbusd` + `hsum512` ops per row) and
    ///   unrolls 2 rows in parallel for `B=1` G128 decode to share `x` loads across rows.
    const F24_AVX512_MAP_U16_LO: [u8; 64] = {
        let mut m = [0u8; 64];
        let mut g = 0usize;
        while g < 8 {
            let b0 = (3 * g) as u8;
            let b1 = (3 * g + 1) as u8;
            let b2 = (3 * g + 2) as u8;
            let o = g * 8;
            m[o] = b0; m[o + 1] = 63;
            m[o + 2] = b0; m[o + 3] = b1;
            m[o + 4] = b1; m[o + 5] = b2;
            m[o + 6] = b2; m[o + 7] = 63;
            g += 1;
        }
        m
    };

    const F24_AVX512_MAP_U16_HI: [u8; 64] = {
        let mut m = [0u8; 64];
        let mut g = 0usize;
        while g < 8 {
            let b0 = (24 + 3 * g) as u8;
            let b1 = (24 + 3 * g + 1) as u8;
            let b2 = (24 + 3 * g + 2) as u8;
            let o = g * 8;
            m[o] = b0; m[o + 1] = 63;
            m[o + 2] = b0; m[o + 3] = b1;
            m[o + 4] = b1; m[o + 5] = b2;
            m[o + 6] = b2; m[o + 7] = 63;
            g += 1;
        }
        m
    };

    const F24_AVX512_SH_U16: [u16; 32] = [
        0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2,
        0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2,
    ];

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    #[inline]
    unsafe fn unpack_f24_idx64_avx512(
        blk_ptr: *const u8,
        map_lo: __m512i,
        map_hi: __m512i,
        sh_u16: __m512i,
        mask63_u16: __m512i,
    ) -> __m512i {
        // Touch strictly 48 bytes (32B + 16B) with bytes 48..63 guaranteed zero.
        let lo32 = _mm256_loadu_si256(blk_ptr as *const __m256i);
        let hi16 = _mm_loadu_si128(blk_ptr.add(32) as *const __m128i);
        let raw = _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(lo32), hi16);
        let u0 = _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi8(map_lo, raw), sh_u16), mask63_u16);
        let u1 = _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi8(map_hi, raw), sh_u16), mask63_u16);
        let b0 = _mm512_cvtepi16_epi8(u0);
        let b1 = _mm512_cvtepi16_epi8(u1);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(b0), b1)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    #[inline]
    unsafe fn decode_f24_block_zmm4(
        blk_ptr: *const u8,
        tbl0: __m512i,
        tbl1: __m512i,
        tbl2: __m512i,
        tbl3: __m512i,
        map_lo: __m512i,
        map_hi: __m512i,
        sh_u16: __m512i,
        mask63_u16: __m512i,
    ) -> [__m512i; 4] {
        let idx_v = unpack_f24_idx64_avx512(blk_ptr, map_lo, map_hi, sh_u16, mask63_u16);
        let w0 = _mm512_permutexvar_epi8(idx_v, tbl0);
        let w1 = _mm512_permutexvar_epi8(idx_v, tbl1);
        let w2 = _mm512_permutexvar_epi8(idx_v, tbl2);
        let w3 = _mm512_permutexvar_epi8(idx_v, tbl3);

        let p01_lo = _mm512_unpacklo_epi8(w0, w1);
        let p01_hi = _mm512_unpackhi_epi8(w0, w1);
        let p23_lo = _mm512_unpacklo_epi8(w2, w3);
        let p23_hi = _mm512_unpackhi_epi8(w2, w3);
        let t0 = _mm512_unpacklo_epi16(p01_lo, p23_lo);
        let t1 = _mm512_unpackhi_epi16(p01_lo, p23_lo);
        let t2 = _mm512_unpacklo_epi16(p01_hi, p23_hi);
        let t3 = _mm512_unpackhi_epi16(p01_hi, p23_hi);
        let a0 = _mm512_shuffle_i64x2::<0x44>(t0, t1);
        let a1 = _mm512_shuffle_i64x2::<0x44>(t2, t3);
        let a2 = _mm512_shuffle_i64x2::<0xEE>(t0, t1);
        let a3 = _mm512_shuffle_i64x2::<0xEE>(t2, t3);
        [
            _mm512_shuffle_i64x2::<0x88>(a0, a1),
            _mm512_shuffle_i64x2::<0xDD>(a0, a1),
            _mm512_shuffle_i64x2::<0x88>(a2, a3),
            _mm512_shuffle_i64x2::<0xDD>(a2, a3),
        ]
    }

    /// AVX-512 VBMI (`vpermb`) byte-gather maps placing 8 glued Oct1.5 pairs duplicated across
    /// all 16 `u32` ZMM lanes (`[p0,p0, p1,p1, ..., p7,p7]`), with byte 31 guaranteed zero.
    const C2G_AVX512_PAIR_MAP: [u8; 64] = [
        0, 1, 2, 31, 0, 1, 2, 31, 2, 3, 4, 31, 2, 3, 4, 31,
        5, 6, 7, 31, 5, 6, 7, 31, 7, 8, 9, 31, 7, 8, 9, 31,
        10, 11, 12, 31, 10, 11, 12, 31, 12, 13, 14, 31, 12, 13, 14, 31,
        15, 16, 17, 31, 15, 16, 17, 31, 17, 18, 19, 31, 17, 18, 19, 31,
    ];
    const C2G_AVX512_SH_H: [i32; 16] = [0, 7, 4, 11, 0, 7, 4, 11, 0, 7, 4, 11, 0, 7, 4, 11];
    const C2G_AVX512_SH_T: [i32; 16] = [14, 16, 18, 20, 14, 16, 18, 20, 14, 16, 18, 20, 14, 16, 18, 20];
    const C2G_AVX512_SH_D0: [i32; 16] = [14, 14, 18, 18, 14, 14, 18, 18, 14, 14, 18, 18, 14, 14, 18, 18];

    const C3G_AVX512_PAIR_MAP: [u8; 64] = [
        0, 1, 2, 31, 0, 1, 2, 31, 3, 4, 5, 31, 3, 4, 5, 31,
        6, 7, 8, 31, 6, 7, 8, 31, 9, 10, 11, 31, 9, 10, 11, 31,
        12, 13, 14, 31, 12, 13, 14, 31, 15, 16, 17, 31, 15, 16, 17, 31,
        18, 19, 20, 31, 18, 19, 20, 31, 21, 22, 23, 31, 21, 22, 23, 31,
    ];
    const C3G_AVX512_SH_H: [i32; 16] = [0, 7, 0, 7, 0, 7, 0, 7, 0, 7, 0, 7, 0, 7, 0, 7];
    const C3G_AVX512_SH_T: [i32; 16] = [14, 18, 14, 18, 14, 18, 14, 18, 14, 18, 14, 18, 14, 18, 14, 18];

    /// Pure 512-bit AVX-512 VBMI (`vpermb + vpsrlvd + vpternlogd + vpgatherdd + vpaddb`) decode of
    /// 16 `Oct1.5` chunks (64 weights = 1 full ZMM) directly to biased `u8` for `vpdpbusd`.
    /// Eliminates all scalar bit-unpack loops and GP register spills (11 instructions / 64 weights).
    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi")]
    #[inline]
    unsafe fn decode_oct15_zmm_u8<const K: u8>(
        blk_ptr: *const u8,
        q: usize,
        pair_map: __m512i,
        sh_h: __m512i,
        sh_t: __m512i,
        sh_d0: __m512i,
        m_h: __m512i,
        m_t: __m512i,
        m_d0: __m512i,
        bias_v512: __m512i,
    ) -> __m512i {
        if K == K_BITS_C2G_O15 {
            let p = blk_ptr.add(q * 20);
            let lo16 = _mm_loadu_si128(p as *const __m128i);
            let hi4 = _mm_cvtsi32_si128((p.add(16) as *const i32).read_unaligned());
            let raw = _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo16), hi4));
            let pv = _mm512_permutexvar_epi8(pair_map, raw);
            let h_part = _mm512_and_si512(_mm512_srlv_epi32(_mm512_slli_epi32::<4>(pv), sh_h), m_h);
            let t_part = _mm512_and_si512(_mm512_srlv_epi32(pv, sh_t), m_t);
            let d0_part = _mm512_and_si512(_mm512_srlv_epi32(pv, sh_d0), m_d0);
            let idx = _mm512_ternarylogic_epi32::<0xFE>(h_part, t_part, d0_part);
            let w_i8 = _mm512_i32gather_epi32::<4>(idx, OCT15_FULL_T2_U32.as_ptr() as *const i32);
            _mm512_add_epi8(w_i8, bias_v512)
        } else {
            let p = blk_ptr.add(q * 24);
            let lo16 = _mm_loadu_si128(p as *const __m128i);
            let hi8 = _mm_loadl_epi64(p.add(16) as *const __m128i);
            let raw = _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo16), hi8));
            let pv = _mm512_permutexvar_epi8(pair_map, raw);
            let h_part = _mm512_and_si512(_mm512_srlv_epi32(_mm512_slli_epi32::<6>(pv), sh_h), m_h);
            let t_part = _mm512_and_si512(_mm512_srlv_epi32(pv, sh_t), m_t);
            let d0_part = _mm512_and_si512(_mm512_srli_epi32::<14>(pv), m_d0);
            let idx = _mm512_ternarylogic_epi32::<0xFE>(h_part, t_part, d0_part);
            let w_i8 = _mm512_i32gather_epi32::<4>(idx, OCT15_FULL_T3_U32.as_ptr() as *const i32);
            _mm512_add_epi8(w_i8, bias_v512)
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
    pub unsafe fn worker_grouped_polytope_avx512<const K: u8, const IS_G32: bool, const B: usize>(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let bias: i32 = if K == K_BITS_F24 {
            2
        } else if K == K_BITS_C2G_O15 {
            40
        } else if K == K_BITS_C3G_O15 {
            88
        } else {
            30
        };
        let bias_v512 = _mm512_set1_epi8(bias as i8);
        let oct_pair_map = _mm512_loadu_si512(
            if K == K_BITS_C2G_O15 { C2G_AVX512_PAIR_MAP.as_ptr() } else { C3G_AVX512_PAIR_MAP.as_ptr() } as *const __m512i,
        );
        let oct_sh_h = _mm512_loadu_si512(
            if K == K_BITS_C2G_O15 { C2G_AVX512_SH_H.as_ptr() } else { C3G_AVX512_SH_H.as_ptr() } as *const __m512i,
        );
        let oct_sh_t = _mm512_loadu_si512(
            if K == K_BITS_C2G_O15 { C2G_AVX512_SH_T.as_ptr() } else { C3G_AVX512_SH_T.as_ptr() } as *const __m512i,
        );
        let oct_sh_d0 = _mm512_loadu_si512(C2G_AVX512_SH_D0.as_ptr() as *const __m512i);
        let oct_m_h = _mm512_set1_epi32(if K == K_BITS_C2G_O15 { 0x7F0 } else { 0x1FC0 });
        let oct_m_t = _mm512_set1_epi32(if K == K_BITS_C2G_O15 { 0xC } else { 0x3C });
        let oct_m_d0 = _mm512_set1_epi32(0x3);

        let tbl0 = _mm512_loadu_si512(F24_PLANAR_BIAS2_W0.as_ptr() as *const __m512i);
        let tbl1 = _mm512_loadu_si512(F24_PLANAR_BIAS2_W1.as_ptr() as *const __m512i);
        let tbl2 = _mm512_loadu_si512(F24_PLANAR_BIAS2_W2.as_ptr() as *const __m512i);
        let tbl3 = _mm512_loadu_si512(F24_PLANAR_BIAS2_W3.as_ptr() as *const __m512i);
        let map_lo = _mm512_loadu_si512(F24_AVX512_MAP_U16_LO.as_ptr() as *const __m512i);
        let map_hi = _mm512_loadu_si512(F24_AVX512_MAP_U16_HI.as_ptr() as *const __m512i);
        let sh_u16 = _mm512_loadu_si512(F24_AVX512_SH_U16.as_ptr() as *const __m512i);
        let mask63_u16 = _mm512_set1_epi16(63);
        let ones_u8 = _mm512_set1_epi8(1);
        let ones_256 = _mm256_set1_epi8(1);

        let mut x_ptrs = [std::ptr::null::<i8>(); B];
        let mut xsc_ptrs = [std::ptr::null::<f32>(); B];
        for k in 0..B {
            x_ptrs[k] = x_t0_batch[k].as_ptr();
            xsc_ptrs[k] = x_sc_batch[k].as_ptr();
        }

        // Precompute bias * sum(x) ONCE per group across all rows (halves vpdpbusd & hsum512 work!).
        let mut bias_xsum = vec![0i32; B * ng];
        if IS_G32 {
            for k in 0..B {
                let xp = x_ptrs[k];
                for g in 0..ng {
                    let xv = _mm256_loadu_si256(xp.add(g * 32) as *const __m256i);
                    let s = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ones_256, xv);
                    bias_xsum[k * ng + g] = bias * hsum256_epi32(s);
                }
            }
        } else {
            for k in 0..B {
                let xp = x_ptrs[k];
                for g in 0..ng {
                    let x0 = _mm512_loadu_si512(xp.add(g * 128) as *const __m512i);
                    let x1 = _mm512_loadu_si512(xp.add(g * 128 + 64) as *const __m512i);
                    let s = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), ones_u8, x0), ones_u8, x1);
                    bias_xsum[k * ng + g] = bias * hsum512_epi32(s);
                }
            }
        }

        let mut r = r0;
        // 2-row unrolled AVX-512 VBMI+VNNI fast path for G128 single-token decode (B=1):
        // shares x0..x3 loads across 2 rows and eliminates bias-sum vpdpbusd from inner loop.
        if B == 1 && !IS_G32 {
            let xp = x_ptrs[0];
            let xsc = xsc_ptrs[0];
            while r + 2 <= r1 {
                let rp0 = mat.data.as_ptr().add(r * row_stride);
                let rp1 = rp0.add(row_stride);
                let sc0 = &layer.group_scales[r * ng..(r + 1) * ng];
                let sc1 = &layer.group_scales[(r + 1) * ng..(r + 2) * ng];
                let mut sum0 = 0.0f32;
                let mut sum1 = 0.0f32;

                for b in 0..nb {
                    let bp0 = rp0.add(b * stride);
                    let bp1 = rp1.add(b * stride);
                    let base_off = b * DOT_BLOCK_WEIGHTS;

                    if K == K_BITS_C2G_O15 || K == K_BITS_C3G_O15 {
                        let g0 = b * 2;
                        if g0 < ng {
                            let x0 = _mm512_loadu_si512(xp.add(base_off) as *const __m512i);
                            let x1 = _mm512_loadu_si512(xp.add(base_off + 64) as *const __m512i);
                            let w0_0 = decode_oct15_zmm_u8::<K>(bp0, 0, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512);
                            let w1_0 = decode_oct15_zmm_u8::<K>(bp1, 0, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512);
                            let a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_0, x0);
                            let a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_0, x0);
                            let w0_1 = decode_oct15_zmm_u8::<K>(bp0, 1, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512);
                            let w1_1 = decode_oct15_zmm_u8::<K>(bp1, 1, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512);
                            let a0 = _mm512_dpbusd_epi32(a0, w0_1, x1);
                            let a1 = _mm512_dpbusd_epi32(a1, w1_1, x1);
                            let bxs = *bias_xsum.get_unchecked(g0);
                            let x_sc = *xsc.add(g0);
                            sum0 += ((hsum512_epi32(a0) - bxs) as f32) * (*sc0.get_unchecked(g0)) * x_sc;
                            sum1 += ((hsum512_epi32(a1) - bxs) as f32) * (*sc1.get_unchecked(g0)) * x_sc;
                        }
                        let g1 = b * 2 + 1;
                        if g1 < ng {
                            let x2 = _mm512_loadu_si512(xp.add(base_off + 128) as *const __m512i);
                            let x3 = _mm512_loadu_si512(xp.add(base_off + 192) as *const __m512i);
                            let w0_2 = decode_oct15_zmm_u8::<K>(bp0, 2, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512);
                            let w1_2 = decode_oct15_zmm_u8::<K>(bp1, 2, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512);
                            let a0 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w0_2, x2);
                            let a1 = _mm512_dpbusd_epi32(_mm512_setzero_si512(), w1_2, x2);
                            let w0_3 = decode_oct15_zmm_u8::<K>(bp0, 3, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512);
                            let w1_3 = decode_oct15_zmm_u8::<K>(bp1, 3, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512);
                            let a0 = _mm512_dpbusd_epi32(a0, w0_3, x3);
                            let a1 = _mm512_dpbusd_epi32(a1, w1_3, x3);
                            let bxs = *bias_xsum.get_unchecked(g1);
                            let x_sc = *xsc.add(g1);
                            sum0 += ((hsum512_epi32(a0) - bxs) as f32) * (*sc0.get_unchecked(g1)) * x_sc;
                            sum1 += ((hsum512_epi32(a1) - bxs) as f32) * (*sc1.get_unchecked(g1)) * x_sc;
                        }
                        continue;
                    }

                    let x0 = _mm512_loadu_si512(xp.add(base_off) as *const __m512i);
                    let x1 = _mm512_loadu_si512(xp.add(base_off + 64) as *const __m512i);
                    let x2 = _mm512_loadu_si512(xp.add(base_off + 128) as *const __m512i);
                    let x3 = _mm512_loadu_si512(xp.add(base_off + 192) as *const __m512i);

                    let (w0, w1) = if K == K_BITS_F24 {
                        (
                            decode_f24_block_zmm4(bp0, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_u16, mask63_u16),
                            decode_f24_block_zmm4(bp1, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_u16, mask63_u16),
                        )
                    } else {
                        (
                            [
                                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_f600_g32_u32(bp0, 0, &F600_LUT_U32_BIAS30)), load_f600_g32_u32(bp0, 1, &F600_LUT_U32_BIAS30)),
                                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_f600_g32_u32(bp0, 2, &F600_LUT_U32_BIAS30)), load_f600_g32_u32(bp0, 3, &F600_LUT_U32_BIAS30)),
                                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_f600_g32_u32(bp0, 4, &F600_LUT_U32_BIAS30)), load_f600_g32_u32(bp0, 5, &F600_LUT_U32_BIAS30)),
                                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_f600_g32_u32(bp0, 6, &F600_LUT_U32_BIAS30)), load_f600_g32_u32(bp0, 7, &F600_LUT_U32_BIAS30)),
                            ],
                            [
                                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_f600_g32_u32(bp1, 0, &F600_LUT_U32_BIAS30)), load_f600_g32_u32(bp1, 1, &F600_LUT_U32_BIAS30)),
                                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_f600_g32_u32(bp1, 2, &F600_LUT_U32_BIAS30)), load_f600_g32_u32(bp1, 3, &F600_LUT_U32_BIAS30)),
                                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_f600_g32_u32(bp1, 4, &F600_LUT_U32_BIAS30)), load_f600_g32_u32(bp1, 5, &F600_LUT_U32_BIAS30)),
                                _mm512_inserti64x4::<1>(_mm512_castsi256_si512(load_f600_g32_u32(bp1, 6, &F600_LUT_U32_BIAS30)), load_f600_g32_u32(bp1, 7, &F600_LUT_U32_BIAS30)),
                            ],
                        )
                    };

                    let g0 = b * 2;
                    if g0 < ng {
                        let bxs = *bias_xsum.get_unchecked(g0);
                        let x_sc = *xsc.add(g0);
                        let a0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0[0], x0), w0[1], x1);
                        let a1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1[0], x0), w1[1], x1);
                        sum0 += ((hsum512_epi32(a0) - bxs) as f32) * (*sc0.get_unchecked(g0)) * x_sc;
                        sum1 += ((hsum512_epi32(a1) - bxs) as f32) * (*sc1.get_unchecked(g0)) * x_sc;
                    }
                    let g1 = b * 2 + 1;
                    if g1 < ng {
                        let bxs = *bias_xsum.get_unchecked(g1);
                        let x_sc = *xsc.add(g1);
                        let a0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w0[2], x2), w0[3], x3);
                        let a1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w1[2], x2), w1[3], x3);
                        sum0 += ((hsum512_epi32(a0) - bxs) as f32) * (*sc0.get_unchecked(g1)) * x_sc;
                        sum1 += ((hsum512_epi32(a1) - bxs) as f32) * (*sc1.get_unchecked(g1)) * x_sc;
                    }
                }
                out_batch[r - r0] = sum0;
                out_batch[r + 1 - r0] = sum1;
                r += 2;
            }
        }

        while r < r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut sum_f = [0.0f32; B];

            for b in 0..nb {
                let blk_ptr = row_ptr.add(b * stride);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                if K == K_BITS_F24 && !IS_G32 {
                    let w_blk = decode_f24_block_zmm4(blk_ptr, tbl0, tbl1, tbl2, tbl3, map_lo, map_hi, sh_u16, mask63_u16);
                    let g0_idx = b * 2;
                    if g0_idx < ng {
                        let wsc = *sc_row.get_unchecked(g0_idx);
                        for k in 0..B {
                            let x0 = _mm512_loadu_si512(x_ptrs[k].add(base_off) as *const __m512i);
                            let x1 = _mm512_loadu_si512(x_ptrs[k].add(base_off + 64) as *const __m512i);
                            let au = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w_blk[0], x0), w_blk[1], x1);
                            let dot = hsum512_epi32(au) - *bias_xsum.get_unchecked(k * ng + g0_idx);
                            sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g0_idx));
                        }
                    }
                    let g1_idx = b * 2 + 1;
                    if g1_idx < ng {
                        let wsc = *sc_row.get_unchecked(g1_idx);
                        for k in 0..B {
                            let x2 = _mm512_loadu_si512(x_ptrs[k].add(base_off + 128) as *const __m512i);
                            let x3 = _mm512_loadu_si512(x_ptrs[k].add(base_off + 192) as *const __m512i);
                            let au = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_setzero_si512(), w_blk[2], x2), w_blk[3], x3);
                            let dot = hsum512_epi32(au) - *bias_xsum.get_unchecked(k * ng + g1_idx);
                            sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g1_idx));
                        }
                    }
                } else {
                    let mut acc_u = [_mm512_setzero_si512(); B];
                    for q in 0..4usize {
                        let w64 = if K == K_BITS_C2G_O15 || K == K_BITS_C3G_O15 {
                            decode_oct15_zmm_u8::<K>(blk_ptr, q, oct_pair_map, oct_sh_h, oct_sh_t, oct_sh_d0, oct_m_h, oct_m_t, oct_m_d0, bias_v512)
                        } else if K == K_BITS_F24 {
                            let w_lo = load_f24_g32_u32(blk_ptr, q * 2, &F24_LUT_U32_BIAS2);
                            let w_hi = load_f24_g32_u32(blk_ptr, q * 2 + 1, &F24_LUT_U32_BIAS2);
                            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w_lo), w_hi)
                        } else {
                            let w_lo = load_f600_g32_u32(blk_ptr, q * 2, &F600_LUT_U32_BIAS30);
                            let w_hi = load_f600_g32_u32(blk_ptr, q * 2 + 1, &F600_LUT_U32_BIAS30);
                            _mm512_inserti64x4::<1>(_mm512_castsi256_si512(w_lo), w_hi)
                        };
                        if IS_G32 {
                            let w_lo = _mm512_castsi512_si256(w64);
                            let w_hi = _mm512_extracti64x4_epi64::<1>(w64);
                            let g0_idx = b * 8 + q * 2;
                            if g0_idx < ng {
                                let wsc = *sc_row.get_unchecked(g0_idx);
                                let off0 = base_off + q * 64;
                                for k in 0..B {
                                    let xv = _mm256_loadu_si256(x_ptrs[k].add(off0) as *const __m256i);
                                    let au = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_lo, xv);
                                    let dot = hsum256_epi32(au) - *bias_xsum.get_unchecked(k * ng + g0_idx);
                                    sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g0_idx));
                                }
                            }
                            let g1_idx = b * 8 + q * 2 + 1;
                            if g1_idx < ng {
                                let wsc = *sc_row.get_unchecked(g1_idx);
                                let off1 = base_off + q * 64 + 32;
                                for k in 0..B {
                                    let xv = _mm256_loadu_si256(x_ptrs[k].add(off1) as *const __m256i);
                                    let au = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_hi, xv);
                                    let dot = hsum256_epi32(au) - *bias_xsum.get_unchecked(k * ng + g1_idx);
                                    sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g1_idx));
                                }
                            }
                        } else {
                            let off = base_off + q * 64;
                            for k in 0..B {
                                let xv = _mm512_loadu_si512(x_ptrs[k].add(off) as *const __m512i);
                                acc_u[k] = _mm512_dpbusd_epi32(acc_u[k], w64, xv);
                            }
                            if (q & 1) == 1 {
                                let g_idx = b * 2 + (q >> 1);
                                if g_idx < ng {
                                    let wsc = *sc_row.get_unchecked(g_idx);
                                    for k in 0..B {
                                        let dot = hsum512_epi32(acc_u[k]) - *bias_xsum.get_unchecked(k * ng + g_idx);
                                        sum_f[k] += (dot as f32) * wsc * (*xsc_ptrs[k].add(g_idx));
                                        acc_u[k] = _mm512_setzero_si512();
                                    }
                                } else {
                                    for k in 0..B {
                                        acc_u[k] = _mm512_setzero_si512();
                                    }
                                }
                            }
                        }
                    }
                }
            }

            let dst = (r - r0) * B;
            for k in 0..B {
                out_batch[dst + k] = sum_f[k];
            }
            r += 1;
        }
    }

    pub unsafe fn dispatch_grouped_polytope_x86<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        batch: usize,
    ) {
        if std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            match batch {
                1 => worker_grouped_polytope_avx512::<K, IS_G32, 1>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                2 => worker_grouped_polytope_avx512::<K, IS_G32, 2>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                3 => worker_grouped_polytope_avx512::<K, IS_G32, 3>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                4 => worker_grouped_polytope_avx512::<K, IS_G32, 4>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                _ => unreachable!(),
            }
        } else {
            match batch {
                1 => worker_grouped_polytope_avx2::<K, IS_G32, 1>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                2 => worker_grouped_polytope_avx2::<K, IS_G32, 2>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                3 => worker_grouped_polytope_avx2::<K, IS_G32, 3>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                4 => worker_grouped_polytope_avx2::<K, IS_G32, 4>(layer, x_t0_batch, x_sc_batch, out_batch, r0, r1),
                _ => unreachable!(),
            }
        }
    }

    /// High-bandwidth AVX2 unpack of `Twindragon-24` (`K=24`) and `Twindragon-600` (`K=60`) rows `[r0, r1)`
    /// directly into row-major `f32` for OpenBLAS / AVX2+FMA / AVX-512F SGEMM prefill.
    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_rows_f32_polytope_avx2<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        r0: usize,
        r1: usize,
        out_f32: &mut [f32],
    ) {
        let mat = &layer.mat;
        let cols = mat.chunks * 4;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let row_stride = nb * stride;
        let ng = layer.num_groups;

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let dst_row = out_f32.as_mut_ptr().add((r - r0) * cols);

            for b in 0..nb {
                let blk_ptr = row_ptr.add(b * stride);
                let dst_blk = dst_row.add(b * DOT_BLOCK_WEIGHTS);
                for g in 0..8usize {
                    let g_idx = if IS_G32 { b * 8 + g } else { b * 2 + (g >> 2) };
                    let sc = _mm256_set1_ps(*sc_row.get_unchecked(g_idx));
                    let w = if K == K_BITS_F24 {
                        load_f24_g32_u32(blk_ptr, g, &F24_LUT_U32)
                    } else if K == K_BITS_C2G_O15 {
                        load_c2g_o15_g32_u32(blk_ptr, g)
                    } else if K == K_BITS_C3G_O15 {
                        load_c3g_o15_g32_u32(blk_ptr, g)
                    } else {
                        load_f600_g32_u32(blk_ptr, g, &F600_LUT_U32)
                    };
                    let w_lo = _mm256_castsi256_si128(w);
                    let w_hi = _mm256_extracti128_si256::<1>(w);
                    let dst_g = dst_blk.add(g * 32);
                    _mm256_storeu_ps(dst_g, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)), sc));
                    _mm256_storeu_ps(dst_g.add(8), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w_lo))), sc));
                    _mm256_storeu_ps(dst_g.add(16), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), sc));
                    _mm256_storeu_ps(dst_g.add(24), _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w_hi))), sc));
                }
            }
        }
    }

    /// High-bandwidth AVX2 unpack of `HTwistGroupedDotMatrix` rows `[r0, r1)` directly into
    /// row-major `f32` (`(r1 - r0) × cols`) in the RHT domain for OpenBLAS / AVX2+FMA / AVX-512F SGEMM.
    ///
    /// Uses a 3-instruction AVX2 Hurwitz quaternion twist (`vpshufb + vpsignb + vpsubb`) on 32 weights
    /// in parallel — ~35× faster than scalar `decode_block_i8`!
    #[target_feature(enable = "avx2")]
    pub unsafe fn decode_rows_f32_avx2<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        r0: usize,
        r1: usize,
        out_f32: &mut [f32],
    ) {
        let mat = &layer.mat;
        let cols = mat.chunks * 4;
        let nb = mat.num_blocks;
        let q_bytes = mat.qs_bytes_per_block;

        let mask0f = _mm_set1_epi8(0x0F);
        let mask03 = _mm_set1_epi8(0x03);
        let mask04 = _mm_set1_epi8(0x04);
        let mask10 = _mm_set1_epi8(0x10);
        let c_max_vec = _mm256_set1_epi8(((1i32 << K) - 1) as i8);
        let bit_mask = _mm256_setr_epi8(
            1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8,
            16, 16, 16, 16, 32, 32, 32, 32, 64, 64, 64, 64, -128, -128, -128, -128,
        );
        let swap_pairs = _mm256_setr_epi8(
            1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
            1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
        );
        let sign_alt = _mm256_setr_epi8(
            1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
            1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1,
        );

        macro_rules! unpack_store32_avx2 {
            ($u0:expr, $u1:expr, $tw_byte:expr, $sc_vec:expr, $dst_ptr:expr) => {{
                let u = _mm256_set_m128i($u1, $u0);
                let q = _mm256_sub_epi8(_mm256_add_epi8(u, u), c_max_vec);
                let q_swap = _mm256_shuffle_epi8(q, swap_pairs);
                let wt = _mm256_sub_epi8(_mm256_sign_epi8(q_swap, sign_alt), q);
                let tw_b = _mm256_set1_epi8($tw_byte as i8);
                let eq = _mm256_cmpeq_epi8(_mm256_and_si256(tw_b, bit_mask), bit_mask);
                let w = _mm256_blendv_epi8(q, wt, eq);

                let w_lo = _mm256_castsi256_si128(w);
                let w_hi = _mm256_extracti128_si256::<1>(w);
                let f0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_lo)), $sc_vec);
                let f1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w_lo))), $sc_vec);
                let f2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(w_hi)), $sc_vec);
                let f3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(w_hi))), $sc_vec);
                _mm256_storeu_ps($dst_ptr, f0);
                _mm256_storeu_ps($dst_ptr.add(8), f1);
                _mm256_storeu_ps($dst_ptr.add(16), f2);
                _mm256_storeu_ps($dst_ptr.add(24), f3);
            }};
        }

        for r in r0..r1 {
            let dst_row = out_f32.as_mut_ptr().add((r - r0) * cols);

            for b in 0..nb {
                let blk_ptr = layer.block_ptr(r, b);
                let tw_ptr = blk_ptr.add(q_bytes);
                let dst_blk = dst_row.add(b * DOT_BLOCK_WEIGHTS);

                macro_rules! sc_for_g32 {
                    ($g32:expr) => {{
                        let g_idx = if IS_G32 { b * 8 + $g32 } else { b * 2 + ($g32 >> 2) };
                        _mm256_set1_ps(layer.scale_at(r, g_idx))
                    }};
                }

                match K {
                    1 => {
                        let mask01 = _mm_set1_epi8(0x01);
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(h * 16) as *const __m128i);
                            let us = [
                                _mm_and_si128(qh, mask01),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<4>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<5>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<6>(qh), mask01),
                                _mm_and_si128(_mm_srli_epi16::<7>(qh), mask01),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                let sc = sc_for_g32!(g);
                                unpack_store32_avx2!(us[sub * 2], us[sub * 2 + 1], *tw_ptr.add(g), sc, dst_blk.add(g * 32));
                            }
                        }
                    }
                    2 => {
                        for pair in 0..4usize {
                            let raw = _mm_loadu_si128(blk_ptr.add(pair * 16) as *const __m128i);
                            let u0 = _mm_and_si128(raw, mask03);
                            let u1 = _mm_and_si128(_mm_srli_epi16::<2>(raw), mask03);
                            let u2 = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask03);
                            let u3 = _mm_and_si128(_mm_srli_epi16::<6>(raw), mask03);
                            let sc0 = sc_for_g32!(pair * 2);
                            let sc1 = sc_for_g32!(pair * 2 + 1);
                            unpack_store32_avx2!(u0, u1, *tw_ptr.add(pair * 2), sc0, dst_blk.add(pair * 64));
                            unpack_store32_avx2!(u2, u3, *tw_ptr.add(pair * 2 + 1), sc1, dst_blk.add(pair * 64 + 32));
                        }
                    }
                    3 => {
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(64 + h * 16) as *const __m128i);
                            let hs = [
                                _mm_and_si128(_mm_slli_epi16::<2>(qh), mask04),
                                _mm_and_si128(_mm_slli_epi16::<1>(qh), mask04),
                                _mm_and_si128(qh, mask04),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<4>(qh), mask04),
                                _mm_and_si128(_mm_srli_epi16::<5>(qh), mask04),
                            ];
                            for sub in 0..2usize {
                                let raw = _mm_loadu_si128(blk_ptr.add((h * 2 + sub) * 16) as *const __m128i);
                                let u0 = _mm_or_si128(_mm_and_si128(raw, mask03), hs[sub * 4]);
                                let u1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<2>(raw), mask03), hs[sub * 4 + 1]);
                                let u2 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask03), hs[sub * 4 + 2]);
                                let u3 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<6>(raw), mask03), hs[sub * 4 + 3]);
                                let g0 = h * 4 + sub * 2;
                                let sc0 = sc_for_g32!(g0);
                                let sc1 = sc_for_g32!(g0 + 1);
                                unpack_store32_avx2!(u0, u1, *tw_ptr.add(g0), sc0, dst_blk.add(h * 128 + sub * 64));
                                unpack_store32_avx2!(u2, u3, *tw_ptr.add(g0 + 1), sc1, dst_blk.add(h * 128 + sub * 64 + 32));
                            }
                        }
                    }
                    4 => {
                        for g in 0..8usize {
                            let raw = _mm_loadu_si128(blk_ptr.add(g * 16) as *const __m128i);
                            let u0 = _mm_and_si128(raw, mask0f);
                            let u1 = _mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f);
                            let sc = sc_for_g32!(g);
                            unpack_store32_avx2!(u0, u1, *tw_ptr.add(g), sc, dst_blk.add(g * 32));
                        }
                    }
                    5 => {
                        for h in 0..2usize {
                            let qh = _mm_loadu_si128(blk_ptr.add(128 + h * 16) as *const __m128i);
                            let hs = [
                                _mm_and_si128(_mm_slli_epi16::<4>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<3>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<2>(qh), mask10),
                                _mm_and_si128(_mm_slli_epi16::<1>(qh), mask10),
                                _mm_and_si128(qh, mask10),
                                _mm_and_si128(_mm_srli_epi16::<1>(qh), mask10),
                                _mm_and_si128(_mm_srli_epi16::<2>(qh), mask10),
                                _mm_and_si128(_mm_srli_epi16::<3>(qh), mask10),
                            ];
                            for sub in 0..4usize {
                                let g = h * 4 + sub;
                                let raw = _mm_loadu_si128(blk_ptr.add(g * 16) as *const __m128i);
                                let u0 = _mm_or_si128(_mm_and_si128(raw, mask0f), hs[sub * 2]);
                                let u1 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask0f), hs[sub * 2 + 1]);
                                let sc = sc_for_g32!(g);
                                unpack_store32_avx2!(u0, u1, *tw_ptr.add(g), sc, dst_blk.add(g * 32));
                            }
                        }
                    }
                    _ => unreachable!(),
                }
            }
        }
    }
}

/// Returns `true` when the CPU supports 512-bit AVX-512 VNNI (`avx512f + avx512bw + avx512vl + avx512vnni`)
/// for high-throughput `H-Twist` integer-dot (`vpdpbusd`) decode and 16-token `matmat16` prefill.
#[inline]
pub fn has_avx512_vnni_htwist_dot() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
            && std::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when running on Linux x86_64 with Intel AMX-INT8 (`amx-tile` + `amx-int8`)
/// and the Linux kernel grants `XFEATURE_XTILEDATA` permission (`arch_prctl(0x1023, 18) == 0`).
/// Caches the probe + syscall result once per process via `OnceLock`.
#[inline]
pub fn has_amx_int8_htwist_dot() -> bool {
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    {
        use std::sync::OnceLock;
        static AMX_OK: OnceLock<bool> = OnceLock::new();
        *AMX_OK.get_or_init(|| {
            if !has_avx512_vnni_htwist_dot() {
                return false;
            }
            let cpuid7 = std::arch::x86_64::__cpuid_count(7, 0);
            let has_amx_tile = (cpuid7.edx & (1 << 24)) != 0;
            let has_amx_int8 = (cpuid7.edx & (1 << 25)) != 0;
            if !has_amx_tile || !has_amx_int8 {
                return false;
            }
            let ret: isize;
            unsafe {
                std::arch::asm!(
                    "syscall",
                    inlateout("rax") 158isize => ret, // SYS_arch_prctl
                    in("rdi") 0x1023usize,            // ARCH_REQ_XCOMP_PERM
                    in("rsi") 18usize,                // XFEATURE_XTILEDATA
                    out("rcx") _,
                    out("r11") _,
                    options(nostack),
                );
            }
            ret == 0
        })
    }
    #[cfg(not(all(target_arch = "x86_64", target_os = "linux")))]
    {
        false
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_dot {
    use super::*;
    use std::arch::x86_64::*;

    const fn make_tw_mask32() -> [u32; 256] {
        let mut tbl = [0u32; 256];
        let mut b = 0usize;
        while b < 256 {
            let mut m = 0u32;
            let mut c = 0usize;
            while c < 8 {
                if ((b >> c) & 1) != 0 {
                    m |= 0xFu32 << (c * 4);
                }
                c += 1;
            }
            tbl[b] = m;
            b += 1;
        }
        tbl
    }

    const TW_MASK32: [u32; 256] = make_tw_mask32();

    #[inline(always)]
    unsafe fn tw_pair_mask64(tw_ptr: *const u8, p: usize) -> __mmask64 {
        let lo = *tw_ptr.add(p * 2) as usize;
        let hi = *tw_ptr.add(p * 2 + 1) as usize;
        (TW_MASK32[lo] as u64) | ((TW_MASK32[hi] as u64) << 32)
    }

    #[inline(always)]
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32::<0b01_00_11_10>(s1));
        let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b10_11_00_01>(s2));
        _mm_cvtsi128_si32(s3)
    }

    #[inline(always)]
    unsafe fn hsum512_epi32(v: __m512i) -> i32 {
        _mm512_reduce_add_epi32(v)
    }

    /// Horizontally reduce 2 ZMM `i32` accumulators in parallel in 8 ops (half the work of 2× `hsum512`).
    #[inline(always)]
    unsafe fn hsum2_512(a0: __m512i, a1: __m512i) -> (i32, i32) {
        let t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
        let y = _mm256_add_epi32(_mm512_castsi512_si256(t0), _mm512_extracti64x4_epi64::<1>(t0));
        let x = _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y));
        let s = _mm_add_epi32(x, _mm_shuffle_epi32::<0b01_00_11_10>(x));
        (_mm_cvtsi128_si32(s), _mm_extract_epi32::<1>(s))
    }

    /// Horizontally reduce 4 ZMM `i32` accumulators in parallel into ONE `__m128i`:
    /// `[hsum512(a0), hsum512(a1), hsum512(a2), hsum512(a3)]` in 13 vector ops (3.25 ops/acc!).
    #[inline(always)]
    unsafe fn hsum4_512(a0: __m512i, a1: __m512i, a2: __m512i, a3: __m512i) -> __m128i {
        let t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
        let t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
        let s = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
        let y = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64::<1>(s));
        _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y))
    }

    /// Horizontally reduce the low 256-bit and high 256-bit halves of 4 ZMMs into two `__m128i`s
    /// for `G32` (`IS_G32 = true`).
    #[inline(always)]
    unsafe fn hsum4_512_split256(a0: __m512i, a1: __m512i, a2: __m512i, a3: __m512i) -> (__m128i, __m128i) {
        let t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
        let t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
        let s = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
        let lo256 = _mm512_castsi512_si256(s);
        let hi256 = _mm512_extracti64x4_epi64::<1>(s);
        let lo128 = _mm_add_epi32(_mm256_castsi256_si128(lo256), _mm256_extracti128_si256::<1>(lo256));
        let hi128 = _mm_add_epi32(_mm256_castsi256_si128(hi256), _mm256_extracti128_si256::<1>(hi256));
        (lo128, hi128)
    }

    /// Combine `2 * au - ((1 << K) - 1) * as_ = (2 * au + as_) - (as_ << K)` in ZMM BEFORE hsum!
    #[inline(always)]
    unsafe fn combine_xside_k<const K: u8>(au: __m512i, as_: __m512i) -> __m512i {
        let two_au = _mm512_add_epi32(au, au);
        let shifted = match K {
            2 => _mm512_slli_epi32::<2>(as_),
            3 => _mm512_slli_epi32::<3>(as_),
            4 => _mm512_slli_epi32::<4>(as_),
            5 => _mm512_slli_epi32::<5>(as_),
            _ => unreachable!(),
        };
        _mm512_sub_epi32(_mm512_add_epi32(two_au, as_), shifted)
    }

    /// AVX-512F fast per-group symmetric `f32 -> i8` quantization (`group_elems % 16 == 0`).
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl")]
    pub unsafe fn quantize_groups_i8_avx512(
        src: &[f32],
        num_groups: usize,
        group_elems: usize,
        qmax_f: f32,
        dst_xt0: &mut [i8],
        dst_xsc: &mut [f32],
    ) {
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
        let sign_mask = _mm512_set1_epi32(i32::MIN);
        let almost_half = _mm512_set1_epi32(0x3EFF_FFFFu32 as i32); // 0.49999997f32: exact f32::round() for |x|<=127
        let qmax_i = qmax_f as i32;
        let v_qmax_i = _mm512_set1_epi32(qmax_i);
        let v_neg_qmax_i = _mm512_set1_epi32(-qmax_i);
        let sp = src.as_ptr();
        let dp = dst_xt0.as_mut_ptr();

        for g in 0..num_groups {
            let base = g * group_elems;
            let mut vmax = _mm512_setzero_ps();
            let mut i = 0usize;
            while i < group_elems {
                let v = _mm512_loadu_ps(sp.add(base + i));
                let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
                vmax = _mm512_max_ps(vmax, av);
                i += 16;
            }
            let amax = _mm512_reduce_max_ps(vmax);
            let s = amax / qmax_f;
            *dst_xsc.get_unchecked_mut(g) = s;
            if s > 1e-15 {
                let v_inv_s = _mm512_set1_ps(1.0 / s);
                let mut i = 0usize;
                while i < group_elems {
                    let v = _mm512_loadu_ps(sp.add(base + i));
                    let scaled = _mm512_mul_ps(v, v_inv_s);
                    let sgn = _mm512_and_si512(_mm512_castps_si512(scaled), sign_mask);
                    let adj_half = _mm512_castsi512_ps(_mm512_or_si512(almost_half, sgn));
                    let rounded = _mm512_cvttps_epi32(_mm512_add_ps(scaled, adj_half));
                    let clamped = _mm512_max_epi32(_mm512_min_epi32(rounded, v_qmax_i), v_neg_qmax_i);
                    let qi8 = _mm512_cvtsepi32_epi8(clamped);
                    _mm_storeu_si128(dp.add(base + i) as *mut __m128i, qi8);
                    i += 16;
                }
            } else {
                std::ptr::write_bytes(dp.add(base), 0, group_elems);
            }
        }
    }

    /// Compute per-group `i32` sums `sum_{i in g} x_t0[i]` for `G128` (`is_g32=false`) or `G32` (`is_g32=true`).
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni")]
    pub unsafe fn compute_group_sums_avx512(
        x_t0: &[i8],
        num_groups: usize,
        is_g32: bool,
        out_sums: &mut [i32],
    ) {
        let ones = _mm512_set1_epi8(1);
        let zero = _mm512_setzero_si512();
        let xp = x_t0.as_ptr();
        if !is_g32 {
            for g in 0..num_groups {
                let off = g * 128;
                let x0 = _mm512_loadu_si512(xp.add(off) as *const __m512i);
                let x1 = _mm512_loadu_si512(xp.add(off + 64) as *const __m512i);
                let s = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, ones, x0), ones, x1);
                *out_sums.get_unchecked_mut(g) = hsum512_epi32(s);
            }
        } else {
            let mut g = 0usize;
            while g + 1 < num_groups {
                let x64 = _mm512_loadu_si512(xp.add(g * 32) as *const __m512i);
                let s = _mm512_dpbusd_epi32(zero, ones, x64);
                *out_sums.get_unchecked_mut(g) = hsum256_epi32(_mm512_castsi512_si256(s));
                *out_sums.get_unchecked_mut(g + 1) = hsum256_epi32(_mm512_extracti64x4_epi64::<1>(s));
                g += 2;
            }
            if g < num_groups {
                let x64 = _mm512_loadu_si512(xp.add(g * 32) as *const __m512i);
                let s = _mm512_dpbusd_epi32(zero, ones, x64);
                *out_sums.get_unchecked_mut(g) = hsum256_epi32(_mm512_castsi512_si256(s));
            }
        }
    }

    /// Unpack 64 unsigned `u` weights (quarter `p ∈ 0..4` of a 256-weight super-block) into a `__m512i`.
    macro_rules! unpack_u64_avx512 {
        ($K:expr, $blk:expr, $p:expr, $qh512:expr,
         $shift_k2:expr, $mask03:expr, $mask0f_256:expr,
         $qh_bit_lo:expr, $qh_bit_hi:expr, $mask04:expr, $mask10:expr) => {{
            match $K {
                2 => {
                    let raw128 = _mm_loadu_si128($blk.add($p * 16) as *const __m128i);
                    let raw512 = _mm512_broadcast_i32x4(raw128);
                    _mm512_and_si512(_mm512_srlv_epi16(raw512, $shift_k2), $mask03)
                }
                3 => {
                    let raw128 = _mm_loadu_si128($blk.add($p * 16) as *const __m128i);
                    let raw512 = _mm512_broadcast_i32x4(raw128);
                    let u_lo = _mm512_and_si512(_mm512_srlv_epi16(raw512, $shift_k2), $mask03);
                    let bit_mask = if ($p & 1) == 0 { $qh_bit_lo } else { $qh_bit_hi };
                    let m_hi = _mm512_test_epi8_mask($qh512, bit_mask);
                    _mm512_mask_add_epi8(u_lo, m_hi, u_lo, $mask04)
                }
                4 => {
                    let raw256 = _mm256_loadu_si256($blk.add($p * 32) as *const __m256i);
                    let lo256 = _mm256_and_si256(raw256, $mask0f_256);
                    let hi256 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw256), $mask0f_256);
                    let comb = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo256), hi256);
                    _mm512_shuffle_i64x2::<0xD8>(comb, comb)
                }
                5 => {
                    let raw256 = _mm256_loadu_si256($blk.add($p * 32) as *const __m256i);
                    let lo256 = _mm256_and_si256(raw256, $mask0f_256);
                    let hi256 = _mm256_and_si256(_mm256_srli_epi16::<4>(raw256), $mask0f_256);
                    let comb = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo256), hi256);
                    let u_lo = _mm512_shuffle_i64x2::<0xD8>(comb, comb);
                    let bit_mask = if ($p & 1) == 0 { $qh_bit_lo } else { $qh_bit_hi };
                    let m_hi = _mm512_test_epi8_mask($qh512, bit_mask);
                    _mm512_mask_add_epi8(u_lo, m_hi, u_lo, $mask10)
                }
                _ => unreachable!(),
            }
        }};
    }

    /// Convert 64 unpacked `u` weights + twist mask `k64` into biased unsigned `w_u8 = β^t*(2u - c_max) + 64 ∈ [2, 126]`.
    macro_rules! u64_to_w_u8_avx512 {
        ($u:expr, $k64:expr, $c_max_vec:expr, $swap_pairs:expr, $bias64:expr, $zero:expr) => {{
            let q = _mm512_sub_epi8(_mm512_add_epi8($u, $u), $c_max_vec);
            let q_swap = _mm512_shuffle_epi8(q, $swap_pairs);
            let neg_sum = _mm512_sub_epi8($zero, _mm512_add_epi8(q, q_swap));
            let wt = _mm512_mask_sub_epi8(neg_sum, 0x5555_5555_5555_5555u64, q_swap, q);
            let w = _mm512_mask_mov_epi8(q, $k64, wt);
            _mm512_add_epi8(w, $bias64)
        }};
    }

    macro_rules! load_qh512_for_half {
        ($K:expr, $blk:expr, $h:expr, $zero:expr) => {{
            match $K {
                3 => _mm512_broadcast_i32x4(_mm_loadu_si128($blk.add(64 + $h * 16) as *const __m128i)),
                5 => _mm512_broadcast_i32x4(_mm_loadu_si128($blk.add(128 + $h * 16) as *const __m128i)),
                _ => $zero,
            }
        }};
    }

    macro_rules! make_avx512_consts {
        () => {{
            let zero = _mm512_setzero_si512();
            let ones = _mm512_set1_epi8(1);
            let mask03 = _mm512_set1_epi8(0x03);
            let mask04 = _mm512_set1_epi8(0x04);
            let mask10 = _mm512_set1_epi8(0x10);
            let mask0f_256 = _mm256_set1_epi8(0x0F);
            let bias64 = _mm512_set1_epi8(64);
            let shift_k2 = _mm512_set_epi64(
                0x0006_0006_0006_0006u64 as i64,
                0x0006_0006_0006_0006u64 as i64,
                0x0004_0004_0004_0004u64 as i64,
                0x0004_0004_0004_0004u64 as i64,
                0x0002_0002_0002_0002u64 as i64,
                0x0002_0002_0002_0002u64 as i64,
                0,
                0,
            );
            let qh_bit_lo = _mm512_set_epi64(
                0x0808_0808_0808_0808u64 as i64,
                0x0808_0808_0808_0808u64 as i64,
                0x0404_0404_0404_0404u64 as i64,
                0x0404_0404_0404_0404u64 as i64,
                0x0202_0202_0202_0202u64 as i64,
                0x0202_0202_0202_0202u64 as i64,
                0x0101_0101_0101_0101u64 as i64,
                0x0101_0101_0101_0101u64 as i64,
            );
            let qh_bit_hi = _mm512_set_epi64(
                0x8080_8080_8080_8080u64 as i64,
                0x8080_8080_8080_8080u64 as i64,
                0x4040_4040_4040_4040u64 as i64,
                0x4040_4040_4040_4040u64 as i64,
                0x2020_2020_2020_2020u64 as i64,
                0x2020_2020_2020_2020u64 as i64,
                0x1010_1010_1010_1010u64 as i64,
                0x1010_1010_1010_1010u64 as i64,
            );
            let swap_pairs = _mm512_broadcast_i32x4(_mm_setr_epi8(
                1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14,
            ));
            (zero, ones, mask03, mask04, mask10, mask0f_256, bias64, shift_k2, qh_bit_lo, qh_bit_hi, swap_pairs)
        }};
    }

    /// 2-row unrolled bit-exact raw `i32 -> i64` AVX-512 VNNI worker for `matvec_htwist_dot_par`.
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni")]
    pub unsafe fn worker_avx512_vnni_raw<const K: u8, const XSIDE: bool>(
        mat: &HTwistDotMatrix,
        x_t0: &[i8],
        x_t1: &[i8],
        out_slice: &mut [i64],
        r0: usize,
        r1: usize,
    ) {
        let (zero, ones, mask03, mask04, mask10, mask0f_256, bias64, shift_k2, qh_bit_lo, qh_bit_hi, swap_pairs) = make_avx512_consts!();
        let c_max: i64 = (1i64 << K) - 1;
        let c_max_vec = _mm512_set1_epi8(c_max as i8);
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let xt0_ptr = x_t0.as_ptr();
        let xt1_ptr = if XSIDE { x_t1.as_ptr() } else { xt0_ptr };

        let mut r = r0;
        while K >= 2 && r + 1 < r1 {
            let row_a = mat.data.as_ptr().add(r * row_stride);
            let row_b = mat.data.as_ptr().add((r + 1) * row_stride);
            let mut tot_a = 0i64;
            let mut tot_b = 0i64;

            let mut b = 0usize;
            while b < nb {
                let b_end = (b + 64).min(nb);
                let mut au_a = zero;
                let mut as_a = zero;
                let mut au_b = zero;
                let mut as_b = zero;
                while b < b_end {
                    let blk_a = row_a.add(b * stride);
                    let blk_b = row_b.add(b * stride);
                    let tw_a = blk_a.add(q_bytes);
                    let tw_b = blk_b.add(q_bytes);
                    let base_off = b * DOT_BLOCK_WEIGHTS;
                    for h in 0..2usize {
                        let qh_a = load_qh512_for_half!(K, blk_a, h, zero);
                        let qh_b = load_qh512_for_half!(K, blk_b, h, zero);
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let off = base_off + p * 64;
                            let x0 = _mm512_loadu_si512(xt0_ptr.add(off) as *const __m512i);
                            let ua = unpack_u64_avx512!(K, blk_a, p, qh_a, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let ub = unpack_u64_avx512!(K, blk_b, p, qh_b, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let ka = tw_pair_mask64(tw_a, p);
                            let kb = tw_pair_mask64(tw_b, p);
                            if XSIDE {
                                let x1 = _mm512_loadu_si512(xt1_ptr.add(off) as *const __m512i);
                                let xva = _mm512_mask_mov_epi8(x0, ka, x1);
                                let xvb = _mm512_mask_mov_epi8(x0, kb, x1);
                                au_a = _mm512_dpbusd_epi32(au_a, ua, xva);
                                as_a = _mm512_dpbusd_epi32(as_a, ones, xva);
                                au_b = _mm512_dpbusd_epi32(au_b, ub, xvb);
                                as_b = _mm512_dpbusd_epi32(as_b, ones, xvb);
                            } else {
                                let wa = u64_to_w_u8_avx512!(ua, ka, c_max_vec, swap_pairs, bias64, zero);
                                let wb = u64_to_w_u8_avx512!(ub, kb, c_max_vec, swap_pairs, bias64, zero);
                                au_a = _mm512_dpbusd_epi32(au_a, wa, x0);
                                au_b = _mm512_dpbusd_epi32(au_b, wb, x0);
                                as_a = _mm512_dpbusd_epi32(as_a, ones, x0);
                            }
                        }
                    }
                    b += 1;
                }
                if XSIDE {
                    tot_a += 2 * (hsum512_epi32(au_a) as i64) - c_max * (hsum512_epi32(as_a) as i64);
                    tot_b += 2 * (hsum512_epi32(au_b) as i64) - c_max * (hsum512_epi32(as_b) as i64);
                } else {
                    let s64 = 64 * (hsum512_epi32(as_a) as i64);
                    tot_a += (hsum512_epi32(au_a) as i64) - s64;
                    tot_b += (hsum512_epi32(au_b) as i64) - s64;
                }
            }
            out_slice[r - r0] = tot_a;
            out_slice[r + 1 - r0] = tot_b;
            r += 2;
        }

        while r < r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let mut tot = 0i64;
            let mut b = 0usize;
            while b < nb {
                let b_end = (b + 64).min(nb);
                let mut au = zero;
                let mut as_ = zero;
                while b < b_end {
                    let blk = row_ptr.add(b * stride);
                    let tw = blk.add(q_bytes);
                    let base_off = b * DOT_BLOCK_WEIGHTS;
                    for h in 0..2usize {
                        let qh = load_qh512_for_half!(K, blk, h, zero);
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let off = base_off + p * 64;
                            let x0 = _mm512_loadu_si512(xt0_ptr.add(off) as *const __m512i);
                            let u = unpack_u64_avx512!(K, blk, p, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let k64 = tw_pair_mask64(tw, p);
                            if XSIDE {
                                let x1 = _mm512_loadu_si512(xt1_ptr.add(off) as *const __m512i);
                                let xv = _mm512_mask_mov_epi8(x0, k64, x1);
                                au = _mm512_dpbusd_epi32(au, u, xv);
                                as_ = _mm512_dpbusd_epi32(as_, ones, xv);
                            } else {
                                let w = u64_to_w_u8_avx512!(u, k64, c_max_vec, swap_pairs, bias64, zero);
                                au = _mm512_dpbusd_epi32(au, w, x0);
                                as_ = _mm512_dpbusd_epi32(as_, ones, x0);
                            }
                        }
                    }
                    b += 1;
                }
                if XSIDE {
                    tot += 2 * (hsum512_epi32(au) as i64) - c_max * (hsum512_epi32(as_) as i64);
                } else {
                    tot += (hsum512_epi32(au) as i64) - 64 * (hsum512_epi32(as_) as i64);
                }
            }
            out_slice[r - r0] = tot;
            r += 1;
        }
    }

    /// Zero-spill 2-row unrolled 512-bit AVX-512 VNNI grouped `H-Twist` decode worker (`K ∈ {2,3,4,5}`, `G128`/`G32`).
    /// - Shares `x0`/`x1` loads across **2 rows** (2 clean sequential DRAM streams/core, zero ZMM register spills!)
    ///   and reduces both rows in ONE 8-op `hsum2_512`!
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    pub unsafe fn worker_grouped_avx512_vnni<const K: u8, const IS_G32: bool, const XSIDE: bool>(
        layer: &HTwistGroupedDotMatrix,
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let (zero, ones, mask03, mask04, mask10, mask0f_256, bias64, shift_k2, qh_bit_lo, qh_bit_hi, swap_pairs) = make_avx512_consts!();
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let c_max: i32 = (1i32 << K) - 1;
        let c_max_vec = _mm512_set1_epi8(c_max as i8);
        let xt0_ptr = x_t0.as_ptr();
        let xt1_ptr = if XSIDE { x_t1.as_ptr() } else { xt0_ptr };

        let mut r = r0;
        while K >= 2 && r + 1 < r1 {
            let row_a = mat.data.as_ptr().add(r * row_stride);
            let row_b = mat.data.as_ptr().add((r + 1) * row_stride);
            let sc_a = &layer.group_scales[r * ng..(r + 1) * ng];
            let sc_b = &layer.group_scales[(r + 1) * ng..(r + 2) * ng];
            let mut sum_a = 0.0f32;
            let mut sum_b = 0.0f32;

            for b in 0..nb {
                let blk_a = row_a.add(b * stride);
                let blk_b = row_b.add(b * stride);
                let tw_a = blk_a.add(q_bytes);
                let tw_b = blk_b.add(q_bytes);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                for h in 0..2usize {
                    let qh_a = load_qh512_for_half!(K, blk_a, h, zero);
                    let qh_b = load_qh512_for_half!(K, blk_b, h, zero);
                    if !IS_G32 {
                        let g_idx = b * 2 + h;
                        if g_idx >= ng {
                            break;
                        }
                        let mut au_a = zero;
                        let mut as_a = zero;
                        let mut au_b = zero;
                        let mut as_b = zero;
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let off = base_off + p * 64;
                            let x0 = _mm512_loadu_si512(xt0_ptr.add(off) as *const __m512i);
                            let ua = unpack_u64_avx512!(K, blk_a, p, qh_a, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let ub = unpack_u64_avx512!(K, blk_b, p, qh_b, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let ka = tw_pair_mask64(tw_a, p);
                            let kb = tw_pair_mask64(tw_b, p);
                            if XSIDE {
                                let x1 = _mm512_loadu_si512(xt1_ptr.add(off) as *const __m512i);
                                let xva = _mm512_mask_mov_epi8(x0, ka, x1);
                                let xvb = _mm512_mask_mov_epi8(x0, kb, x1);
                                au_a = _mm512_dpbusd_epi32(au_a, ua, xva);
                                as_a = _mm512_dpbusd_epi32(as_a, ones, xva);
                                au_b = _mm512_dpbusd_epi32(au_b, ub, xvb);
                                as_b = _mm512_dpbusd_epi32(as_b, ones, xvb);
                            } else {
                                let wa = u64_to_w_u8_avx512!(ua, ka, c_max_vec, swap_pairs, bias64, zero);
                                let wb = u64_to_w_u8_avx512!(ub, kb, c_max_vec, swap_pairs, bias64, zero);
                                au_a = _mm512_dpbusd_epi32(au_a, wa, x0);
                                au_b = _mm512_dpbusd_epi32(au_b, wb, x0);
                                as_a = _mm512_dpbusd_epi32(as_a, ones, x0);
                            }
                        }
                        let (da, db) = if XSIDE {
                            let na = combine_xside_k::<K>(au_a, as_a);
                            let nb_v = combine_xside_k::<K>(au_b, as_b);
                            hsum2_512(na, nb_v)
                        } else {
                            let (ha, hb) = hsum2_512(au_a, au_b);
                            let s64 = hsum512_epi32(as_a) << 6;
                            (ha - s64, hb - s64)
                        };
                        let xs = *x_scales.get_unchecked(g_idx);
                        sum_a = ((*sc_a.get_unchecked(g_idx)) * xs).mul_add(da as f32, sum_a);
                        sum_b = ((*sc_b.get_unchecked(g_idx)) * xs).mul_add(db as f32, sum_b);
                    } else {
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let g0 = b * 8 + p * 2;
                            if g0 >= ng {
                                break;
                            }
                            let off = base_off + p * 64;
                            let x0 = _mm512_loadu_si512(xt0_ptr.add(off) as *const __m512i);
                            let ua = unpack_u64_avx512!(K, blk_a, p, qh_a, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let ub = unpack_u64_avx512!(K, blk_b, p, qh_b, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let ka = tw_pair_mask64(tw_a, p);
                            let kb = tw_pair_mask64(tw_b, p);
                            let (au_a, as_a, au_b, as_b) = if XSIDE {
                                let x1 = _mm512_loadu_si512(xt1_ptr.add(off) as *const __m512i);
                                let xva = _mm512_mask_mov_epi8(x0, ka, x1);
                                let xvb = _mm512_mask_mov_epi8(x0, kb, x1);
                                (
                                    _mm512_dpbusd_epi32(zero, ua, xva),
                                    _mm512_dpbusd_epi32(zero, ones, xva),
                                    _mm512_dpbusd_epi32(zero, ub, xvb),
                                    _mm512_dpbusd_epi32(zero, ones, xvb),
                                )
                            } else {
                                let wa = u64_to_w_u8_avx512!(ua, ka, c_max_vec, swap_pairs, bias64, zero);
                                let wb = u64_to_w_u8_avx512!(ub, kb, c_max_vec, swap_pairs, bias64, zero);
                                let s = _mm512_dpbusd_epi32(zero, ones, x0);
                                (
                                    _mm512_dpbusd_epi32(zero, wa, x0),
                                    s,
                                    _mm512_dpbusd_epi32(zero, wb, x0),
                                    s,
                                )
                            };
                            let (da0, db0) = if XSIDE {
                                let na = combine_xside_k::<K>(au_a, as_a);
                                let nb_v = combine_xside_k::<K>(au_b, as_b);
                                (
                                    hsum256_epi32(_mm512_castsi512_si256(na)),
                                    hsum256_epi32(_mm512_castsi512_si256(nb_v)),
                                )
                            } else {
                                let s0 = hsum256_epi32(_mm512_castsi512_si256(as_a)) << 6;
                                (
                                    hsum256_epi32(_mm512_castsi512_si256(au_a)) - s0,
                                    hsum256_epi32(_mm512_castsi512_si256(au_b)) - s0,
                                )
                            };
                            let xs0 = *x_scales.get_unchecked(g0);
                            sum_a += (da0 as f32) * (*sc_a.get_unchecked(g0)) * xs0;
                            sum_b += (db0 as f32) * (*sc_b.get_unchecked(g0)) * xs0;

                            if g0 + 1 < ng {
                                let (da1, db1) = if XSIDE {
                                    let na = combine_xside_k::<K>(au_a, as_a);
                                    let nb_v = combine_xside_k::<K>(au_b, as_b);
                                    (
                                        hsum256_epi32(_mm512_extracti64x4_epi64::<1>(na)),
                                        hsum256_epi32(_mm512_extracti64x4_epi64::<1>(nb_v)),
                                    )
                                } else {
                                    let s1 = hsum256_epi32(_mm512_extracti64x4_epi64::<1>(as_a)) << 6;
                                    (
                                        hsum256_epi32(_mm512_extracti64x4_epi64::<1>(au_a)) - s1,
                                        hsum256_epi32(_mm512_extracti64x4_epi64::<1>(au_b)) - s1,
                                    )
                                };
                                let xs1 = *x_scales.get_unchecked(g0 + 1);
                                sum_a += (da1 as f32) * (*sc_a.get_unchecked(g0 + 1)) * xs1;
                                sum_b += (db1 as f32) * (*sc_b.get_unchecked(g0 + 1)) * xs1;
                            }
                        }
                    }
                }
            }
            out_slice[r - r0] = sum_a;
            out_slice[r + 1 - r0] = sum_b;
            r += 2;
        }

        while r < r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut sum_f = 0.0f32;

            for b in 0..nb {
                let blk = row_ptr.add(b * stride);
                let tw = blk.add(q_bytes);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                for h in 0..2usize {
                    let qh = load_qh512_for_half!(K, blk, h, zero);
                    if !IS_G32 {
                        let g_idx = b * 2 + h;
                        if g_idx >= ng {
                            break;
                        }
                        let mut au = zero;
                        let mut as_ = zero;
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let off = base_off + p * 64;
                            let x0 = _mm512_loadu_si512(xt0_ptr.add(off) as *const __m512i);
                            let u = unpack_u64_avx512!(K, blk, p, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let k64 = tw_pair_mask64(tw, p);
                            if XSIDE {
                                let x1 = _mm512_loadu_si512(xt1_ptr.add(off) as *const __m512i);
                                let xv = _mm512_mask_mov_epi8(x0, k64, x1);
                                au = _mm512_dpbusd_epi32(au, u, xv);
                                as_ = _mm512_dpbusd_epi32(as_, ones, xv);
                            } else {
                                let w = u64_to_w_u8_avx512!(u, k64, c_max_vec, swap_pairs, bias64, zero);
                                au = _mm512_dpbusd_epi32(au, w, x0);
                                as_ = _mm512_dpbusd_epi32(as_, ones, x0);
                            }
                        }
                        let dot = if XSIDE {
                            hsum512_epi32(combine_xside_k::<K>(au, as_))
                        } else {
                            hsum512_epi32(au) - (hsum512_epi32(as_) << 6)
                        };
                        sum_f = ((*sc_row.get_unchecked(g_idx)) * (*x_scales.get_unchecked(g_idx))).mul_add(dot as f32, sum_f);
                    } else {
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let g0 = b * 8 + p * 2;
                            if g0 >= ng {
                                break;
                            }
                            let off = base_off + p * 64;
                            let x0 = _mm512_loadu_si512(xt0_ptr.add(off) as *const __m512i);
                            let u = unpack_u64_avx512!(K, blk, p, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let k64 = tw_pair_mask64(tw, p);
                            let (au, as_) = if XSIDE {
                                let x1 = _mm512_loadu_si512(xt1_ptr.add(off) as *const __m512i);
                                let xv = _mm512_mask_mov_epi8(x0, k64, x1);
                                (_mm512_dpbusd_epi32(zero, u, xv), _mm512_dpbusd_epi32(zero, ones, xv))
                            } else {
                                let w = u64_to_w_u8_avx512!(u, k64, c_max_vec, swap_pairs, bias64, zero);
                                (_mm512_dpbusd_epi32(zero, w, x0), _mm512_dpbusd_epi32(zero, ones, x0))
                            };
                            let d0 = if XSIDE {
                                let n = combine_xside_k::<K>(au, as_);
                                hsum256_epi32(_mm512_castsi512_si256(n))
                            } else {
                                hsum256_epi32(_mm512_castsi512_si256(au))
                                    - (hsum256_epi32(_mm512_castsi512_si256(as_)) << 6)
                            };
                            sum_f += (d0 as f32) * (*sc_row.get_unchecked(g0)) * (*x_scales.get_unchecked(g0));
                            if g0 + 1 < ng {
                                let d1 = if XSIDE {
                                    let n = combine_xside_k::<K>(au, as_);
                                    hsum256_epi32(_mm512_extracti64x4_epi64::<1>(n))
                                } else {
                                    hsum256_epi32(_mm512_extracti64x4_epi64::<1>(au))
                                        - (hsum256_epi32(_mm512_extracti64x4_epi64::<1>(as_)) << 6)
                                };
                                sum_f += (d1 as f32) * (*sc_row.get_unchecked(g0 + 1)) * (*x_scales.get_unchecked(g0 + 1));
                            }
                        }
                    }
                }
            }
            out_slice[r - r0] = sum_f;
            r += 1;
        }
    }

    #[derive(Default)]
    struct TilePackScratch {
        xt_contig: Vec<i8>,
        xsum_grp: Vec<i32>,
        xsc_grp: Vec<f32>,
    }

    thread_local! {
        static TILE_PACK: RefCell<TilePackScratch> = RefCell::new(TilePackScratch::default());
    }

    /// Zero-spill 16-token register-tiled 512-bit AVX-512 VNNI prefill microkernel (`actual_b ∈ 9..=16`).
    /// Keeps all 16 ZMM accumulators (`a0..a15`) + `sum_f: __m512` in registers, walks contiguous `xt_base`
    /// with 1 GPR (`add xt_stride`), and reduces all 16 tokens in 4× `hsum4_512` + 1× `_mm512_fmadd_ps`!
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    unsafe fn worker_matmat_b16<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        xt_base: *const i8,
        xt_stride: usize,
        xsum_grp: *const i32,
        xsc_grp: *const f32,
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        let (zero, ones, mask03, mask04, mask10, mask0f_256, bias64, shift_k2, qh_bit_lo, qh_bit_hi, swap_pairs) = make_avx512_consts!();
        let _ = ones;
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let c_max_vec = _mm512_set1_epi8(((1i32 << K) - 1) as i8);
        let store_mask: __mmask16 = if actual_b == 16 { 0xFFFF } else { (1u16 << actual_b) - 1 };

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = layer.group_scales.as_ptr().add(r * ng);
            let mut sum_f = _mm512_setzero_ps();

            for b in 0..nb {
                let blk = row_ptr.add(b * stride);
                let tw = blk.add(q_bytes);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                for h in 0..2usize {
                    let qh = load_qh512_for_half!(K, blk, h, zero);
                    if !IS_G32 {
                        let g_idx = b * 2 + h;
                        if g_idx >= ng {
                            break;
                        }
                        let p0 = h * 2;
                        let u0 = unpack_u64_avx512!(K, blk, p0, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w0 = u64_to_w_u8_avx512!(u0, tw_pair_mask64(tw, p0), c_max_vec, swap_pairs, bias64, zero);
                        let mut xp = xt_base.add(base_off + p0 * 64);
                        let mut a0  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a1  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a2  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a3  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a4  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a5  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a6  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a7  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a8  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a9  = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a10 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a11 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a12 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a13 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a14 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a15 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i));

                        let p1 = p0 + 1;
                        let u1 = unpack_u64_avx512!(K, blk, p1, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w1 = u64_to_w_u8_avx512!(u1, tw_pair_mask64(tw, p1), c_max_vec, swap_pairs, bias64, zero);
                        let mut xp = xt_base.add(base_off + p1 * 64);
                        a0  = _mm512_dpbusd_epi32(a0,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a1  = _mm512_dpbusd_epi32(a1,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a2  = _mm512_dpbusd_epi32(a2,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a3  = _mm512_dpbusd_epi32(a3,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a4  = _mm512_dpbusd_epi32(a4,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a5  = _mm512_dpbusd_epi32(a5,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a6  = _mm512_dpbusd_epi32(a6,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a7  = _mm512_dpbusd_epi32(a7,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a8  = _mm512_dpbusd_epi32(a8,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a9  = _mm512_dpbusd_epi32(a9,  w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a10 = _mm512_dpbusd_epi32(a10, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a11 = _mm512_dpbusd_epi32(a11, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a12 = _mm512_dpbusd_epi32(a12, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a13 = _mm512_dpbusd_epi32(a13, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a14 = _mm512_dpbusd_epi32(a14, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a15 = _mm512_dpbusd_epi32(a15, w1, _mm512_loadu_si512(xp as *const __m512i));

                        let h0 = hsum4_512(a0, a1, a2, a3);
                        let h1 = hsum4_512(a4, a5, a6, a7);
                        let h2 = hsum4_512(a8, a9, a10, a11);
                        let h3 = hsum4_512(a12, a13, a14, a15);
                        let lo256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(h0), h1);
                        let hi256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(h2), h3);
                        let dots = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo256), hi256);

                        let xsum64_v = _mm512_loadu_si512(xsum_grp.add(g_idx * 16) as *const __m512i);
                        let xsc_v = _mm512_loadu_ps(xsc_grp.add(g_idx * 16));
                        let ws_v = _mm512_set1_ps(*sc_row.add(g_idx));
                        let adj = _mm512_sub_epi32(dots, xsum64_v);
                        sum_f = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_cvtepi32_ps(adj), xsc_v), ws_v, sum_f);
                    } else {
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let g0 = b * 8 + p * 2;
                            if g0 >= ng {
                                break;
                            }
                            let u = unpack_u64_avx512!(K, blk, p, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let w = u64_to_w_u8_avx512!(u, tw_pair_mask64(tw, p), c_max_vec, swap_pairs, bias64, zero);
                            let mut xp = xt_base.add(base_off + p * 64);
                            let a0  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a1  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a2  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a3  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a4  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a5  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a6  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a7  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a8  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a9  = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a10 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a11 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a12 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a13 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a14 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a15 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i));

                            let (l0, h0) = hsum4_512_split256(a0, a1, a2, a3);
                            let (l1, h1) = hsum4_512_split256(a4, a5, a6, a7);
                            let (l2, h2) = hsum4_512_split256(a8, a9, a10, a11);
                            let (l3, h3) = hsum4_512_split256(a12, a13, a14, a15);

                            let d_lo = _mm512_inserti64x4::<1>(
                                _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(l0), l1)),
                                _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(l2), l3),
                            );
                            let adj0 = _mm512_sub_epi32(d_lo, _mm512_loadu_si512(xsum_grp.add(g0 * 16) as *const __m512i));
                            sum_f = _mm512_fmadd_ps(
                                _mm512_mul_ps(_mm512_cvtepi32_ps(adj0), _mm512_loadu_ps(xsc_grp.add(g0 * 16))),
                                _mm512_set1_ps(*sc_row.add(g0)),
                                sum_f,
                            );

                            if g0 + 1 < ng {
                                let d_hi = _mm512_inserti64x4::<1>(
                                    _mm512_castsi256_si512(_mm256_inserti128_si256::<1>(_mm256_castsi128_si256(h0), h1)),
                                    _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(h2), h3),
                                );
                                let adj1 = _mm512_sub_epi32(d_hi, _mm512_loadu_si512(xsum_grp.add((g0 + 1) * 16) as *const __m512i));
                                sum_f = _mm512_fmadd_ps(
                                    _mm512_mul_ps(_mm512_cvtepi32_ps(adj1), _mm512_loadu_ps(xsc_grp.add((g0 + 1) * 16))),
                                    _mm512_set1_ps(*sc_row.add(g0 + 1)),
                                    sum_f,
                                );
                            }
                        }
                    }
                }
            }
            _mm512_mask_storeu_ps(out_batch.as_mut_ptr().add((r - r0) * actual_b), store_mask, sum_f);
        }
    }

    /// Zero-spill 8-token register-tiled 512-bit AVX-512 VNNI prefill microkernel (`actual_b ∈ 5..=8`).
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    unsafe fn worker_matmat_b8<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        xt_base: *const i8,
        xt_stride: usize,
        xsum_grp: *const i32,
        xsc_grp: *const f32,
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        let (zero, ones, mask03, mask04, mask10, mask0f_256, bias64, shift_k2, qh_bit_lo, qh_bit_hi, swap_pairs) = make_avx512_consts!();
        let _ = ones;
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let c_max_vec = _mm512_set1_epi8(((1i32 << K) - 1) as i8);
        let store_mask: __mmask8 = if actual_b == 8 { 0xFF } else { (1u8 << actual_b) - 1 };

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = layer.group_scales.as_ptr().add(r * ng);
            let mut sum_f = _mm256_setzero_ps();

            for b in 0..nb {
                let blk = row_ptr.add(b * stride);
                let tw = blk.add(q_bytes);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                for h in 0..2usize {
                    let qh = load_qh512_for_half!(K, blk, h, zero);
                    if !IS_G32 {
                        let g_idx = b * 2 + h;
                        if g_idx >= ng {
                            break;
                        }
                        let p0 = h * 2;
                        let u0 = unpack_u64_avx512!(K, blk, p0, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w0 = u64_to_w_u8_avx512!(u0, tw_pair_mask64(tw, p0), c_max_vec, swap_pairs, bias64, zero);
                        let mut xp = xt_base.add(base_off + p0 * 64);
                        let mut a0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a1 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a2 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a3 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a4 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a5 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a6 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a7 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i));

                        let p1 = p0 + 1;
                        let u1 = unpack_u64_avx512!(K, blk, p1, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w1 = u64_to_w_u8_avx512!(u1, tw_pair_mask64(tw, p1), c_max_vec, swap_pairs, bias64, zero);
                        let mut xp = xt_base.add(base_off + p1 * 64);
                        a0 = _mm512_dpbusd_epi32(a0, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a1 = _mm512_dpbusd_epi32(a1, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a2 = _mm512_dpbusd_epi32(a2, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a3 = _mm512_dpbusd_epi32(a3, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a4 = _mm512_dpbusd_epi32(a4, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a5 = _mm512_dpbusd_epi32(a5, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a6 = _mm512_dpbusd_epi32(a6, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a7 = _mm512_dpbusd_epi32(a7, w1, _mm512_loadu_si512(xp as *const __m512i));

                        let h0 = hsum4_512(a0, a1, a2, a3);
                        let h1 = hsum4_512(a4, a5, a6, a7);
                        let dots = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(h0), h1);
                        let xsum64_v = _mm256_loadu_si256(xsum_grp.add(g_idx * 8) as *const __m256i);
                        let xsc_v = _mm256_loadu_ps(xsc_grp.add(g_idx * 8));
                        let ws_v = _mm256_set1_ps(*sc_row.add(g_idx));
                        let adj = _mm256_sub_epi32(dots, xsum64_v);
                        sum_f = _mm256_fmadd_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(adj), xsc_v), ws_v, sum_f);
                    } else {
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let g0 = b * 8 + p * 2;
                            if g0 >= ng {
                                break;
                            }
                            let u = unpack_u64_avx512!(K, blk, p, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let w = u64_to_w_u8_avx512!(u, tw_pair_mask64(tw, p), c_max_vec, swap_pairs, bias64, zero);
                            let mut xp = xt_base.add(base_off + p * 64);
                            let a0 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a1 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a2 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a3 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a4 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a5 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a6 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a7 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i));

                            let (l0, h0) = hsum4_512_split256(a0, a1, a2, a3);
                            let (l1, h1) = hsum4_512_split256(a4, a5, a6, a7);
                            let d_lo = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(l0), l1);
                            let adj0 = _mm256_sub_epi32(d_lo, _mm256_loadu_si256(xsum_grp.add(g0 * 8) as *const __m256i));
                            sum_f = _mm256_fmadd_ps(
                                _mm256_mul_ps(_mm256_cvtepi32_ps(adj0), _mm256_loadu_ps(xsc_grp.add(g0 * 8))),
                                _mm256_set1_ps(*sc_row.add(g0)),
                                sum_f,
                            );
                            if g0 + 1 < ng {
                                let d_hi = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(h0), h1);
                                let adj1 = _mm256_sub_epi32(d_hi, _mm256_loadu_si256(xsum_grp.add((g0 + 1) * 8) as *const __m256i));
                                sum_f = _mm256_fmadd_ps(
                                    _mm256_mul_ps(_mm256_cvtepi32_ps(adj1), _mm256_loadu_ps(xsc_grp.add((g0 + 1) * 8))),
                                    _mm256_set1_ps(*sc_row.add(g0 + 1)),
                                    sum_f,
                                );
                            }
                        }
                    }
                }
            }
            _mm256_mask_storeu_ps(out_batch.as_mut_ptr().add((r - r0) * actual_b), store_mask, sum_f);
        }
    }

    /// Zero-spill 4-token register-tiled 512-bit AVX-512 VNNI prefill microkernel (`actual_b ∈ 1..=4`).
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    unsafe fn worker_matmat_b4<const K: u8, const IS_G32: bool>(
        layer: &HTwistGroupedDotMatrix,
        xt_base: *const i8,
        xt_stride: usize,
        xsum_grp: *const i32,
        xsc_grp: *const f32,
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        let (zero, ones, mask03, mask04, mask10, mask0f_256, bias64, shift_k2, qh_bit_lo, qh_bit_hi, swap_pairs) = make_avx512_consts!();
        let _ = ones;
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let c_max_vec = _mm512_set1_epi8(((1i32 << K) - 1) as i8);
        let store_mask: __mmask8 = (1u8 << actual_b) - 1;

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = layer.group_scales.as_ptr().add(r * ng);
            let mut sum_f = _mm_setzero_ps();

            for b in 0..nb {
                let blk = row_ptr.add(b * stride);
                let tw = blk.add(q_bytes);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                for h in 0..2usize {
                    let qh = load_qh512_for_half!(K, blk, h, zero);
                    if !IS_G32 {
                        let g_idx = b * 2 + h;
                        if g_idx >= ng {
                            break;
                        }
                        let p0 = h * 2;
                        let u0 = unpack_u64_avx512!(K, blk, p0, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w0 = u64_to_w_u8_avx512!(u0, tw_pair_mask64(tw, p0), c_max_vec, swap_pairs, bias64, zero);
                        let mut xp = xt_base.add(base_off + p0 * 64);
                        let mut a0 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a1 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a2 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        let mut a3 = _mm512_dpbusd_epi32(zero, w0, _mm512_loadu_si512(xp as *const __m512i));

                        let p1 = p0 + 1;
                        let u1 = unpack_u64_avx512!(K, blk, p1, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w1 = u64_to_w_u8_avx512!(u1, tw_pair_mask64(tw, p1), c_max_vec, swap_pairs, bias64, zero);
                        let mut xp = xt_base.add(base_off + p1 * 64);
                        a0 = _mm512_dpbusd_epi32(a0, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a1 = _mm512_dpbusd_epi32(a1, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a2 = _mm512_dpbusd_epi32(a2, w1, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                        a3 = _mm512_dpbusd_epi32(a3, w1, _mm512_loadu_si512(xp as *const __m512i));

                        let dots = hsum4_512(a0, a1, a2, a3);
                        let xsum64_v = _mm_loadu_si128(xsum_grp.add(g_idx * 4) as *const __m128i);
                        let xsc_v = _mm_loadu_ps(xsc_grp.add(g_idx * 4));
                        let ws_v = _mm_set1_ps(*sc_row.add(g_idx));
                        let adj = _mm_sub_epi32(dots, xsum64_v);
                        sum_f = _mm_fmadd_ps(_mm_mul_ps(_mm_cvtepi32_ps(adj), xsc_v), ws_v, sum_f);
                    } else {
                        for sub in 0..2usize {
                            let p = h * 2 + sub;
                            let g0 = b * 8 + p * 2;
                            if g0 >= ng {
                                break;
                            }
                            let u = unpack_u64_avx512!(K, blk, p, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                            let w = u64_to_w_u8_avx512!(u, tw_pair_mask64(tw, p), c_max_vec, swap_pairs, bias64, zero);
                            let mut xp = xt_base.add(base_off + p * 64);
                            let a0 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a1 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a2 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i)); xp = xp.add(xt_stride);
                            let a3 = _mm512_dpbusd_epi32(zero, w, _mm512_loadu_si512(xp as *const __m512i));

                            let (d_lo, d_hi) = hsum4_512_split256(a0, a1, a2, a3);
                            let adj0 = _mm_sub_epi32(d_lo, _mm_loadu_si128(xsum_grp.add(g0 * 4) as *const __m128i));
                            sum_f = _mm_fmadd_ps(
                                _mm_mul_ps(_mm_cvtepi32_ps(adj0), _mm_loadu_ps(xsc_grp.add(g0 * 4))),
                                _mm_set1_ps(*sc_row.add(g0)),
                                sum_f,
                            );
                            if g0 + 1 < ng {
                                let adj1 = _mm_sub_epi32(d_hi, _mm_loadu_si128(xsum_grp.add((g0 + 1) * 4) as *const __m128i));
                                sum_f = _mm_fmadd_ps(
                                    _mm_mul_ps(_mm_cvtepi32_ps(adj1), _mm_loadu_ps(xsc_grp.add((g0 + 1) * 4))),
                                    _mm_set1_ps(*sc_row.add(g0 + 1)),
                                    sum_f,
                                );
                            }
                        }
                    }
                }
            }
            _mm_mask_storeu_ps(out_batch.as_mut_ptr().add((r - r0) * actual_b), store_mask, sum_f);
        }
    }

    /// Zero-copy, zero-RefCell AVX-512 VNNI prefill dispatch on pre-packed tile buffers
    /// (`xt_base` contiguous `[w * padded_cols]`, `xsum64_grp` pre-shifted `<< 6` `[ng * w]`,
    /// `xsc_grp` `[ng * w]`).
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    pub unsafe fn dispatch_prepacked_avx512_vnni_matmat16(
        layer: &HTwistGroupedDotMatrix,
        xt_base: *const i8,
        xt_stride: usize,
        xsum64_grp: *const i32,
        xsc_grp: *const f32,
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        debug_assert!(actual_b >= 1 && actual_b <= 16);
        let is_g32 = layer.group_chunks == 8;
        let w = if actual_b <= 4 { 4usize } else if actual_b <= 8 { 8usize } else { 16usize };
        macro_rules! run_k {
            ($K:literal, $G32:literal) => {
                match w {
                    4 => worker_matmat_b4::<$K, $G32>(layer, xt_base, xt_stride, xsum64_grp, xsc_grp, out_batch, r0, r1, actual_b),
                    8 => worker_matmat_b8::<$K, $G32>(layer, xt_base, xt_stride, xsum64_grp, xsc_grp, out_batch, r0, r1, actual_b),
                    16 => worker_matmat_b16::<$K, $G32>(layer, xt_base, xt_stride, xsum64_grp, xsc_grp, out_batch, r0, r1, actual_b),
                    _ => unreachable!(),
                }
            };
        }
        match (layer.mat.k_bits, is_g32) {
            (2, false) => run_k!(2, false),
            (2, true) => run_k!(2, true),
            (3, false) => run_k!(3, false),
            (3, true) => run_k!(3, true),
            (4, false) => run_k!(4, false),
            (4, true) => run_k!(4, true),
            (5, false) => run_k!(5, false),
            (5, true) => run_k!(5, true),
            _ => unreachable!(),
        }
    }

    /// Zero-spill 8-token register-tiled 512-bit AVX-512 VNNI Q8_RHT64 x-side prefill microkernel
    /// (`actual_b ∈ 1..=8`, G128). Bit-exact with `worker_grouped_avx512_vnni<K, false, true>` and
    /// `twindragon.cpp`'s `td_avx2_mul_mat_tile_htwist` at both `qmax=63` and `qmax=127`.
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    unsafe fn worker_matmat_b8_xside<const K: u8>(
        layer: &HTwistGroupedDotMatrix,
        xt0_base: *const i8,
        xt1_base: *const i8,
        xt_stride: usize,
        xsc_grp: *const f32,
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        let (zero, ones, mask03, mask04, mask10, mask0f_256, _bias64, shift_k2, qh_bit_lo, qh_bit_hi, _swap_pairs) = make_avx512_consts!();
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let store_mask: __mmask8 = if actual_b == 8 { 0xFF } else { (1u8 << actual_b) - 1 };

        for r in r0..r1 {
            let row_ptr = mat.data.as_ptr().add(r * row_stride);
            let sc_row = layer.group_scales.as_ptr().add(r * ng);
            let mut sum_f = _mm256_setzero_ps();

            for b in 0..nb {
                let blk = row_ptr.add(b * stride);
                let tw = blk.add(q_bytes);
                let base_off = b * DOT_BLOCK_WEIGHTS;

                for h in 0..2usize {
                    let g_idx = b * 2 + h;
                    if g_idx >= ng {
                        break;
                    }
                    let qh = load_qh512_for_half!(K, blk, h, zero);

                    let p0 = h * 2;
                    let u0 = unpack_u64_avx512!(K, blk, p0, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                    let k0 = tw_pair_mask64(tw, p0);
                    let mut x0p = xt0_base.add(base_off + p0 * 64);
                    let mut x1p = xt1_base.add(base_off + p0 * 64);
                    macro_rules! init_tok {
                        () => {{
                            let xv = _mm512_mask_mov_epi8(
                                _mm512_loadu_si512(x0p as *const __m512i),
                                k0,
                                _mm512_loadu_si512(x1p as *const __m512i),
                            );
                            x0p = x0p.add(xt_stride);
                            x1p = x1p.add(xt_stride);
                            (_mm512_dpbusd_epi32(zero, u0, xv), _mm512_dpbusd_epi32(zero, ones, xv))
                        }};
                    }
                    let (mut au0, mut as0) = init_tok!();
                    let (mut au1, mut as1) = init_tok!();
                    let (mut au2, mut as2) = init_tok!();
                    let (mut au3, mut as3) = init_tok!();
                    let (mut au4, mut as4) = init_tok!();
                    let (mut au5, mut as5) = init_tok!();
                    let (mut au6, mut as6) = init_tok!();
                    let (mut au7, mut as7) = init_tok!();

                    let p1 = p0 + 1;
                    let u1 = unpack_u64_avx512!(K, blk, p1, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                    let k1 = tw_pair_mask64(tw, p1);
                    let mut x0p = xt0_base.add(base_off + p1 * 64);
                    let mut x1p = xt1_base.add(base_off + p1 * 64);
                    macro_rules! acc_tok {
                        ($au:expr, $as:expr) => {{
                            let xv = _mm512_mask_mov_epi8(
                                _mm512_loadu_si512(x0p as *const __m512i),
                                k1,
                                _mm512_loadu_si512(x1p as *const __m512i),
                            );
                            x0p = x0p.add(xt_stride);
                            x1p = x1p.add(xt_stride);
                            $au = _mm512_dpbusd_epi32($au, u1, xv);
                            $as = _mm512_dpbusd_epi32($as, ones, xv);
                        }};
                    }
                    acc_tok!(au0, as0);
                    acc_tok!(au1, as1);
                    acc_tok!(au2, as2);
                    acc_tok!(au3, as3);
                    acc_tok!(au4, as4);
                    acc_tok!(au5, as5);
                    acc_tok!(au6, as6);
                    acc_tok!(au7, as7);

                    let d_lo = hsum4_512(
                        combine_xside_k::<K>(au0, as0),
                        combine_xside_k::<K>(au1, as1),
                        combine_xside_k::<K>(au2, as2),
                        combine_xside_k::<K>(au3, as3),
                    );
                    let d_hi = hsum4_512(
                        combine_xside_k::<K>(au4, as4),
                        combine_xside_k::<K>(au5, as5),
                        combine_xside_k::<K>(au6, as6),
                        combine_xside_k::<K>(au7, as7),
                    );
                    let dots = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(d_lo), d_hi);
                    let xsc_v = _mm256_loadu_ps(xsc_grp.add(g_idx * 8));
                    let ws_v = _mm256_set1_ps(*sc_row.add(g_idx));
                    sum_f = _mm256_fmadd_ps(_mm256_mul_ps(ws_v, xsc_v), _mm256_cvtepi32_ps(dots), sum_f);
                }
            }
            _mm256_mask_storeu_ps(out_batch.as_mut_ptr().add((r - r0) * actual_b), store_mask, sum_f);
        }
    }

    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    pub unsafe fn dispatch_prepacked_avx512_vnni_matmat8_xside(
        layer: &HTwistGroupedDotMatrix,
        xt0_base: *const i8,
        xt1_base: *const i8,
        xt_stride: usize,
        xsc_grp: *const f32,
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        debug_assert!(actual_b >= 1 && actual_b <= 8);
        match layer.mat.k_bits {
            2 => worker_matmat_b8_xside::<2>(layer, xt0_base, xt1_base, xt_stride, xsc_grp, out_batch, r0, r1, actual_b),
            3 => worker_matmat_b8_xside::<3>(layer, xt0_base, xt1_base, xt_stride, xsc_grp, out_batch, r0, r1, actual_b),
            4 => worker_matmat_b8_xside::<4>(layer, xt0_base, xt1_base, xt_stride, xsc_grp, out_batch, r0, r1, actual_b),
            5 => worker_matmat_b8_xside::<5>(layer, xt0_base, xt1_base, xt_stride, xsc_grp, out_batch, r0, r1, actual_b),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    pub unsafe fn dispatch_grouped_avx512_vnni_matmat16(
        layer: &HTwistGroupedDotMatrix,
        x_t0_batch: &[&[i8]],
        x_sum_batch: &[&[i32]],
        x_sc_batch: &[&[f32]],
        out_batch: &mut [f32],
        r0: usize,
        r1: usize,
        batch: usize,
    ) {
        debug_assert!(batch >= 1 && batch <= 16);
        let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer.num_groups;
        let w = if batch <= 4 { 4usize } else if batch <= 8 { 8usize } else { 16usize };

        TILE_PACK.with(|cell| {
            let mut tp = cell.borrow_mut();
            let tp = &mut *tp;

            // Zero-copy when caller's batch is already contiguous AND fills width `w`!
            let is_contig_full = batch == w && {
                let base = x_t0_batch[0].as_ptr() as usize;
                (1..batch).all(|t| x_t0_batch[t].as_ptr() as usize == base + t * padded_cols)
            };
            let xt_base: *const i8 = if is_contig_full {
                x_t0_batch[0].as_ptr()
            } else {
                tp.xt_contig.resize(w * padded_cols, 0);
                for t in 0..batch {
                    tp.xt_contig[t * padded_cols..(t + 1) * padded_cols]
                        .copy_from_slice(&x_t0_batch[t][..padded_cols]);
                }
                for t in batch..w {
                    tp.xt_contig[t * padded_cols..(t + 1) * padded_cols]
                        .copy_from_slice(&x_t0_batch[0][..padded_cols]);
                }
                tp.xt_contig.as_ptr()
            };

            // Transpose group sums (pre-shifted << 6) and scales ONCE per tile into `[ng * w]`!
            tp.xsum_grp.resize(ng * w, 0);
            tp.xsc_grp.resize(ng * w, 0.0);
            for g in 0..ng {
                let off = g * w;
                for t in 0..batch {
                    *tp.xsum_grp.get_unchecked_mut(off + t) = (*x_sum_batch[t].get_unchecked(g)) << 6;
                    *tp.xsc_grp.get_unchecked_mut(off + t) = *x_sc_batch[t].get_unchecked(g);
                }
                for t in batch..w {
                    *tp.xsum_grp.get_unchecked_mut(off + t) = 0;
                    *tp.xsc_grp.get_unchecked_mut(off + t) = 0.0;
                }
            }
            dispatch_prepacked_avx512_vnni_matmat16(
                layer,
                xt_base,
                padded_cols,
                tp.xsum_grp.as_ptr(),
                tp.xsc_grp.as_ptr(),
                out_batch,
                r0,
                r1,
                batch,
            );
        });
    }

    // =========================================================================
    // Intel AMX-INT8 (`tdpbusd`) 32-row × 32-token / 32-row × 16-token Prefill
    // (1,024 INT8 MACs/cycle/core = 16× AVX-512 VNNI; zero external crates!)
    // =========================================================================

    #[cfg(target_os = "linux")]
    #[repr(C, align(64))]
    struct AmxTileCfg {
        palette_id: u8,
        start_row: u8,
        reserved: [u8; 14],
        colsb: [u16; 16],
        rows: [u8; 16],
    }

    #[cfg(target_os = "linux")]
    #[repr(C, align(64))]
    struct Align64<T>(T);

    /// Scatter a single quantized token `xt_tok[0..padded_cols]` into lane `lane ∈ 0..16` of an
    /// AMX-INT8 `B` panel (`[padded_cols / 64][16 k-quads][16 lanes][4 bytes]`).
    /// Safe to call concurrently across distinct `lane` indices on the same panel!
    /// In-register AVX-512 16×16 transpose of 32-bit elements (`u32` / `f32` / 4×`i8`).
    /// Input `r[i][j]` -> output `r[j][i]`.
    #[cfg(target_os = "linux")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn transpose_16x16_u32_avx512(r: &mut [__m512i; 16]) {
        let t0 = _mm512_unpacklo_epi32(r[0], r[1]);
        let t1 = _mm512_unpackhi_epi32(r[0], r[1]);
        let t2 = _mm512_unpacklo_epi32(r[2], r[3]);
        let t3 = _mm512_unpackhi_epi32(r[2], r[3]);
        let t4 = _mm512_unpacklo_epi32(r[4], r[5]);
        let t5 = _mm512_unpackhi_epi32(r[4], r[5]);
        let t6 = _mm512_unpacklo_epi32(r[6], r[7]);
        let t7 = _mm512_unpackhi_epi32(r[6], r[7]);
        let t8 = _mm512_unpacklo_epi32(r[8], r[9]);
        let t9 = _mm512_unpackhi_epi32(r[8], r[9]);
        let t10 = _mm512_unpacklo_epi32(r[10], r[11]);
        let t11 = _mm512_unpackhi_epi32(r[10], r[11]);
        let t12 = _mm512_unpacklo_epi32(r[12], r[13]);
        let t13 = _mm512_unpackhi_epi32(r[12], r[13]);
        let t14 = _mm512_unpacklo_epi32(r[14], r[15]);
        let t15 = _mm512_unpackhi_epi32(r[14], r[15]);

        let u = [
            _mm512_unpacklo_epi64(t0, t2),
            _mm512_unpackhi_epi64(t0, t2),
            _mm512_unpacklo_epi64(t1, t3),
            _mm512_unpackhi_epi64(t1, t3),
            _mm512_unpacklo_epi64(t4, t6),
            _mm512_unpackhi_epi64(t4, t6),
            _mm512_unpacklo_epi64(t5, t7),
            _mm512_unpackhi_epi64(t5, t7),
            _mm512_unpacklo_epi64(t8, t10),
            _mm512_unpackhi_epi64(t8, t10),
            _mm512_unpacklo_epi64(t9, t11),
            _mm512_unpackhi_epi64(t9, t11),
            _mm512_unpacklo_epi64(t12, t14),
            _mm512_unpackhi_epi64(t12, t14),
            _mm512_unpacklo_epi64(t13, t15),
            _mm512_unpackhi_epi64(t13, t15),
        ];

        for c in 0..4usize {
            let v0 = _mm512_shuffle_i32x4(u[c], u[4 + c], 0x88);
            let v1 = _mm512_shuffle_i32x4(u[c], u[4 + c], 0xDD);
            let v2 = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0x88);
            let v3 = _mm512_shuffle_i32x4(u[8 + c], u[12 + c], 0xDD);
            r[c] = _mm512_shuffle_i32x4(v0, v2, 0x88);
            r[c + 8] = _mm512_shuffle_i32x4(v0, v2, 0xDD);
            r[c + 4] = _mm512_shuffle_i32x4(v1, v3, 0x88);
            r[c + 12] = _mm512_shuffle_i32x4(v1, v3, 0xDD);
        }
    }

    /// Pack up to 16 contiguous `i8` token rows (`xt0_panel[0..h_len]`, stride `padded_cols`)
    /// into one 1 KB-tiled AMX-INT8 `B` panel using full-line AVX-512 16×16 transpose
    /// (zero scalar scatter, zero false sharing, zero tail pre-clear needed).
    #[cfg(target_os = "linux")]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn pack_panel_to_amx_b16_avx512(
        xt0_panel: *const i8,
        padded_cols: usize,
        h_len: usize,
        b_panel: *mut i8,
    ) {
        let n_p = padded_cols >> 6;
        let z = _mm512_setzero_si512();
        for p in 0..n_p {
            let col_off = p << 6;
            let mut r = [z; 16];
            for lane in 0..h_len {
                r[lane] = _mm512_loadu_si512(xt0_panel.add(lane * padded_cols + col_off) as *const __m512i);
            }
            transpose_16x16_u32_avx512(&mut r);
            let dst = b_panel.add(p << 10);
            for k in 0..16usize {
                _mm512_storeu_si512(dst.add(k << 6) as *mut __m512i, r[k]);
            }
        }
    }

    /// Pack up to 16 indexed `i8` token rows (`x_xt0_all[tok_indices[lane] * padded_cols..]`)
    /// into one AMX-INT8 `B` panel using AVX-512 16×16 transpose.
    #[cfg(target_os = "linux")]
    #[target_feature(enable = "avx512f")]
    pub unsafe fn pack_indexed_panel_to_amx_b16_avx512(
        x_xt0_all: *const i8,
        padded_cols: usize,
        tok_indices: &[usize],
        b_panel: *mut i8,
    ) {
        let n_p = padded_cols >> 6;
        let h_len = tok_indices.len().min(16);
        let z = _mm512_setzero_si512();
        for p in 0..n_p {
            let col_off = p << 6;
            let mut r = [z; 16];
            for lane in 0..h_len {
                let tk = *tok_indices.get_unchecked(lane);
                r[lane] = _mm512_loadu_si512(x_xt0_all.add(tk * padded_cols + col_off) as *const __m512i);
            }
            transpose_16x16_u32_avx512(&mut r);
            let dst = b_panel.add(p << 10);
            for k in 0..16usize {
                _mm512_storeu_si512(dst.add(k << 6) as *mut __m512i, r[k]);
            }
        }
    }

    /// Store a 16-row × `h_len`-token AVX-512 accumulator block directly into per-token output slices
    /// via in-register 16×16 transpose (contiguous 64B stores, zero `tile_buf`, zero strided scatter!).
    #[cfg(target_os = "linux")]
    #[target_feature(enable = "avx512f")]
    #[inline]
    unsafe fn store_16x16_transposed_to_ptrs(
        rows: &[__m512; 16],
        out_ptrs: *const *mut f32,
        row_off: usize,
        h_len: usize,
    ) {
        let mut r = [
            _mm512_castps_si512(rows[0]),
            _mm512_castps_si512(rows[1]),
            _mm512_castps_si512(rows[2]),
            _mm512_castps_si512(rows[3]),
            _mm512_castps_si512(rows[4]),
            _mm512_castps_si512(rows[5]),
            _mm512_castps_si512(rows[6]),
            _mm512_castps_si512(rows[7]),
            _mm512_castps_si512(rows[8]),
            _mm512_castps_si512(rows[9]),
            _mm512_castps_si512(rows[10]),
            _mm512_castps_si512(rows[11]),
            _mm512_castps_si512(rows[12]),
            _mm512_castps_si512(rows[13]),
            _mm512_castps_si512(rows[14]),
            _mm512_castps_si512(rows[15]),
        ];
        transpose_16x16_u32_avx512(&mut r);
        for lane in 0..h_len {
            let dst = (*out_ptrs.add(lane)).add(row_off);
            _mm512_storeu_ps(dst, _mm512_castsi512_ps(r[lane]));
        }
    }

    /// Intel AMX-INT8 (`tdpbusd`) **256-token single-unpack** `G128` microkernel:
    /// Unpacks each `32 rows × 128 cols` (`4 KB` L1d) weight block **EXACTLY ONCE** and streams up to
    /// `16` 16-token AMX `B` panels (`actual_b ∈ 1..=256` tokens!) through `2×2` `tdpbusd` tiles
    /// (`131,072` INT8 MACs per 32-token sweep), with ONE `ldtilecfg`/`tilerelease` per call,
    /// then transposes 16×16 in registers straight into per-token output buffers!
    #[cfg(target_os = "linux")]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    unsafe fn worker_matmat_amx_g128_wide<const K: u8>(
        layer: &HTwistGroupedDotMatrix,
        b_panels_base: *const i8,
        b_panel_stride: usize,
        xsum_base: *const i32,
        xsc_base: *const f32,
        meta_stride: usize,
        out_ptrs: *const *mut f32,
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) -> usize {
        debug_assert!(actual_b >= 1 && actual_b <= 256);
        let n_h = (actual_b + 15) >> 4; // 1..=16
        let (zero, _ones, mask03, mask04, mask10, mask0f_256, bias64, shift_k2, qh_bit_lo, qh_bit_hi, swap_pairs) = make_avx512_consts!();
        let c_max_vec = _mm512_set1_epi8(((1i32 << K) - 1) as i8);
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let q_bytes = mat.qs_bytes_per_block;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let sc_base = layer.group_scales.as_ptr();
        let data_base = mat.data.as_ptr();

        let mut cfg = AmxTileCfg {
            palette_id: 1,
            start_row: 0,
            reserved: [0; 14],
            colsb: [0; 16],
            rows: [0; 16],
        };
        for t in 0..8usize {
            cfg.rows[t] = 16;
            cfg.colsb[t] = 64;
        }
        std::arch::asm!(
            "ldtilecfg [{cfg}]",
            cfg = in(reg) &cfg,
            options(nostack),
        );

        let mut a_buf = Align64([0u8; 4 * 1024]);
        let mut c_buf = Align64([0i32; 4 * 256]);
        let a_ptr = a_buf.0.as_mut_ptr();
        let c_ptr = c_buf.0.as_mut_ptr();
        let amx_stride: usize = 64;
        let z0 = _mm512_setzero_ps();
        let mut acc = [[z0; 32]; 16];

        let mut r = r0;
        while r + 31 < r1 {
            for hi in 0..n_h {
                acc[hi] = [z0; 32];
            }

            for b in 0..nb {
                let blk_off = b * stride;
                for h in 0..2usize {
                    let g_idx = b * 2 + h;
                    if g_idx >= ng {
                        break;
                    }
                    let p0 = h * 2;
                    let p1 = p0 + 1;
                    // UNPACK 32 rows × 128 cols ONCE across all up-to-256 tokens!
                    for m in 0..16usize {
                        let blk = data_base.add((r + m) * row_stride + blk_off);
                        let tw = blk.add(q_bytes);
                        let qh = load_qh512_for_half!(K, blk, h, zero);
                        let u0 = unpack_u64_avx512!(K, blk, p0, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w0 = u64_to_w_u8_avx512!(u0, tw_pair_mask64(tw, p0), c_max_vec, swap_pairs, bias64, zero);
                        _mm512_store_si512(a_ptr.add(m * 64) as *mut __m512i, w0);
                        let u1 = unpack_u64_avx512!(K, blk, p1, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w1 = u64_to_w_u8_avx512!(u1, tw_pair_mask64(tw, p1), c_max_vec, swap_pairs, bias64, zero);
                        _mm512_store_si512(a_ptr.add(2048 + m * 64) as *mut __m512i, w1);
                    }
                    for m in 0..16usize {
                        let blk = data_base.add((r + 16 + m) * row_stride + blk_off);
                        let tw = blk.add(q_bytes);
                        let qh = load_qh512_for_half!(K, blk, h, zero);
                        let u0 = unpack_u64_avx512!(K, blk, p0, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w0 = u64_to_w_u8_avx512!(u0, tw_pair_mask64(tw, p0), c_max_vec, swap_pairs, bias64, zero);
                        _mm512_store_si512(a_ptr.add(1024 + m * 64) as *mut __m512i, w0);
                        let u1 = unpack_u64_avx512!(K, blk, p1, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w1 = u64_to_w_u8_avx512!(u1, tw_pair_mask64(tw, p1), c_max_vec, swap_pairs, bias64, zero);
                        _mm512_store_si512(a_ptr.add(3072 + m * 64) as *mut __m512i, w1);
                    }

                    let bp_off = (b * 4 + p0) * 1024;
                    let mut hi = 0usize;
                    while hi + 1 < n_h {
                        let b0_p = b_panels_base.add(hi * b_panel_stride + bp_off);
                        let b1_p = b0_p.add(b_panel_stride);
                        std::arch::asm!(
                            "tilezero tmm0",
                            "tilezero tmm1",
                            "tilezero tmm2",
                            "tilezero tmm3",
                            "tileloadd tmm4, [{a} + {s}*1]",
                            "tileloadd tmm5, [{a} + {s}*1 + 1024]",
                            "tileloadd tmm6, [{b0} + {s}*1]",
                            "tileloadd tmm7, [{b1} + {s}*1]",
                            "tdpbusd tmm0, tmm4, tmm6",
                            "tdpbusd tmm1, tmm4, tmm7",
                            "tdpbusd tmm2, tmm5, tmm6",
                            "tdpbusd tmm3, tmm5, tmm7",
                            "tileloadd tmm4, [{a} + {s}*1 + 2048]",
                            "tileloadd tmm5, [{a} + {s}*1 + 3072]",
                            "tileloadd tmm6, [{b0} + {s}*1 + 1024]",
                            "tileloadd tmm7, [{b1} + {s}*1 + 1024]",
                            "tdpbusd tmm0, tmm4, tmm6",
                            "tdpbusd tmm1, tmm4, tmm7",
                            "tdpbusd tmm2, tmm5, tmm6",
                            "tdpbusd tmm3, tmm5, tmm7",
                            "tilestored [{c} + {s}*1], tmm0",
                            "tilestored [{c} + {s}*1 + 1024], tmm1",
                            "tilestored [{c} + {s}*1 + 2048], tmm2",
                            "tilestored [{c} + {s}*1 + 3072], tmm3",
                            a = in(reg) a_ptr,
                            b0 = in(reg) b0_p,
                            b1 = in(reg) b1_p,
                            c = in(reg) c_ptr,
                            s = in(reg) amx_stride,
                            options(nostack),
                        );

                        let m0_off = hi * meta_stride + g_idx * 16;
                        let m1_off = m0_off + meta_stride;
                        let xsum0 = _mm512_loadu_si512(xsum_base.add(m0_off) as *const __m512i);
                        let xsc0 = _mm512_loadu_ps(xsc_base.add(m0_off));
                        let xsum1 = _mm512_loadu_si512(xsum_base.add(m1_off) as *const __m512i);
                        let xsc1 = _mm512_loadu_ps(xsc_base.add(m1_off));
                        for m in 0..16usize {
                            let ws = _mm512_set1_ps(*sc_base.add((r + m) * ng + g_idx));
                            let s0 = _mm512_mul_ps(xsc0, ws);
                            let s1 = _mm512_mul_ps(xsc1, ws);
                            let d0 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(m * 16) as *const __m512i), xsum0);
                            let d1 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(256 + m * 16) as *const __m512i), xsum1);
                            acc[hi][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), s0, acc[hi][m]);
                            acc[hi + 1][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), s1, acc[hi + 1][m]);
                        }
                        for m in 0..16usize {
                            let ws = _mm512_set1_ps(*sc_base.add((r + 16 + m) * ng + g_idx));
                            let s0 = _mm512_mul_ps(xsc0, ws);
                            let s1 = _mm512_mul_ps(xsc1, ws);
                            let d0 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(512 + m * 16) as *const __m512i), xsum0);
                            let d1 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(768 + m * 16) as *const __m512i), xsum1);
                            acc[hi][16 + m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), s0, acc[hi][16 + m]);
                            acc[hi + 1][16 + m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), s1, acc[hi + 1][16 + m]);
                        }
                        hi += 2;
                    }
                    if hi < n_h {
                        let b0_p = b_panels_base.add(hi * b_panel_stride + bp_off);
                        std::arch::asm!(
                            "tilezero tmm0",
                            "tilezero tmm2",
                            "tileloadd tmm4, [{a} + {s}*1]",
                            "tileloadd tmm5, [{a} + {s}*1 + 1024]",
                            "tileloadd tmm6, [{b0} + {s}*1]",
                            "tdpbusd tmm0, tmm4, tmm6",
                            "tdpbusd tmm2, tmm5, tmm6",
                            "tileloadd tmm4, [{a} + {s}*1 + 2048]",
                            "tileloadd tmm5, [{a} + {s}*1 + 3072]",
                            "tileloadd tmm6, [{b0} + {s}*1 + 1024]",
                            "tdpbusd tmm0, tmm4, tmm6",
                            "tdpbusd tmm2, tmm5, tmm6",
                            "tilestored [{c} + {s}*1], tmm0",
                            "tilestored [{c} + {s}*1 + 2048], tmm2",
                            a = in(reg) a_ptr,
                            b0 = in(reg) b0_p,
                            c = in(reg) c_ptr,
                            s = in(reg) amx_stride,
                            options(nostack),
                        );
                        let m0_off = hi * meta_stride + g_idx * 16;
                        let xsum0 = _mm512_loadu_si512(xsum_base.add(m0_off) as *const __m512i);
                        let xsc0 = _mm512_loadu_ps(xsc_base.add(m0_off));
                        for m in 0..16usize {
                            let ws = _mm512_set1_ps(*sc_base.add((r + m) * ng + g_idx));
                            let s0 = _mm512_mul_ps(xsc0, ws);
                            let d0 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(m * 16) as *const __m512i), xsum0);
                            acc[hi][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), s0, acc[hi][m]);
                        }
                        for m in 0..16usize {
                            let ws = _mm512_set1_ps(*sc_base.add((r + 16 + m) * ng + g_idx));
                            let s0 = _mm512_mul_ps(xsc0, ws);
                            let d0 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(512 + m * 16) as *const __m512i), xsum0);
                            acc[hi][16 + m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), s0, acc[hi][16 + m]);
                        }
                    }
                }
            }

            for hi in 0..n_h {
                let h_len = (actual_b - hi * 16).min(16);
                let lo: &[__m512; 16] = &*(acc[hi].as_ptr() as *const [__m512; 16]);
                let hi_r: &[__m512; 16] = &*(acc[hi].as_ptr().add(16) as *const [__m512; 16]);
                store_16x16_transposed_to_ptrs(lo, out_ptrs.add(hi * 16), r, h_len);
                store_16x16_transposed_to_ptrs(hi_r, out_ptrs.add(hi * 16), r + 16, h_len);
            }
            r += 32;
        }

        while r + 15 < r1 {
            for hi in 0..n_h {
                for m in 0..16usize {
                    acc[hi][m] = z0;
                }
            }

            for b in 0..nb {
                let blk_off = b * stride;
                for h in 0..2usize {
                    let g_idx = b * 2 + h;
                    if g_idx >= ng {
                        break;
                    }
                    let p0 = h * 2;
                    let p1 = p0 + 1;
                    for m in 0..16usize {
                        let blk = data_base.add((r + m) * row_stride + blk_off);
                        let tw = blk.add(q_bytes);
                        let qh = load_qh512_for_half!(K, blk, h, zero);
                        let u0 = unpack_u64_avx512!(K, blk, p0, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w0 = u64_to_w_u8_avx512!(u0, tw_pair_mask64(tw, p0), c_max_vec, swap_pairs, bias64, zero);
                        _mm512_store_si512(a_ptr.add(m * 64) as *mut __m512i, w0);
                        let u1 = unpack_u64_avx512!(K, blk, p1, qh, shift_k2, mask03, mask0f_256, qh_bit_lo, qh_bit_hi, mask04, mask10);
                        let w1 = u64_to_w_u8_avx512!(u1, tw_pair_mask64(tw, p1), c_max_vec, swap_pairs, bias64, zero);
                        _mm512_store_si512(a_ptr.add(2048 + m * 64) as *mut __m512i, w1);
                    }
                    let bp_off = (b * 4 + p0) * 1024;
                    let mut hi = 0usize;
                    while hi + 1 < n_h {
                        let b0_p = b_panels_base.add(hi * b_panel_stride + bp_off);
                        let b1_p = b0_p.add(b_panel_stride);
                        std::arch::asm!(
                            "tilezero tmm0",
                            "tilezero tmm1",
                            "tileloadd tmm4, [{a} + {s}*1]",
                            "tileloadd tmm6, [{b0} + {s}*1]",
                            "tileloadd tmm7, [{b1} + {s}*1]",
                            "tdpbusd tmm0, tmm4, tmm6",
                            "tdpbusd tmm1, tmm4, tmm7",
                            "tileloadd tmm4, [{a} + {s}*1 + 2048]",
                            "tileloadd tmm6, [{b0} + {s}*1 + 1024]",
                            "tileloadd tmm7, [{b1} + {s}*1 + 1024]",
                            "tdpbusd tmm0, tmm4, tmm6",
                            "tdpbusd tmm1, tmm4, tmm7",
                            "tilestored [{c} + {s}*1], tmm0",
                            "tilestored [{c} + {s}*1 + 1024], tmm1",
                            a = in(reg) a_ptr,
                            b0 = in(reg) b0_p,
                            b1 = in(reg) b1_p,
                            c = in(reg) c_ptr,
                            s = in(reg) amx_stride,
                            options(nostack),
                        );
                        let m0_off = hi * meta_stride + g_idx * 16;
                        let m1_off = m0_off + meta_stride;
                        let xsum0 = _mm512_loadu_si512(xsum_base.add(m0_off) as *const __m512i);
                        let xsc0 = _mm512_loadu_ps(xsc_base.add(m0_off));
                        let xsum1 = _mm512_loadu_si512(xsum_base.add(m1_off) as *const __m512i);
                        let xsc1 = _mm512_loadu_ps(xsc_base.add(m1_off));
                        for m in 0..16usize {
                            let ws = _mm512_set1_ps(*sc_base.add((r + m) * ng + g_idx));
                            let s0 = _mm512_mul_ps(xsc0, ws);
                            let s1 = _mm512_mul_ps(xsc1, ws);
                            let d0 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(m * 16) as *const __m512i), xsum0);
                            let d1 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(256 + m * 16) as *const __m512i), xsum1);
                            acc[hi][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), s0, acc[hi][m]);
                            acc[hi + 1][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d1), s1, acc[hi + 1][m]);
                        }
                        hi += 2;
                    }
                    if hi < n_h {
                        let b0_p = b_panels_base.add(hi * b_panel_stride + bp_off);
                        std::arch::asm!(
                            "tilezero tmm0",
                            "tileloadd tmm4, [{a} + {s}*1]",
                            "tileloadd tmm6, [{b0} + {s}*1]",
                            "tdpbusd tmm0, tmm4, tmm6",
                            "tileloadd tmm4, [{a} + {s}*1 + 2048]",
                            "tileloadd tmm6, [{b0} + {s}*1 + 1024]",
                            "tdpbusd tmm0, tmm4, tmm6",
                            "tilestored [{c} + {s}*1], tmm0",
                            a = in(reg) a_ptr,
                            b0 = in(reg) b0_p,
                            c = in(reg) c_ptr,
                            s = in(reg) amx_stride,
                            options(nostack),
                        );
                        let m0_off = hi * meta_stride + g_idx * 16;
                        let xsum0 = _mm512_loadu_si512(xsum_base.add(m0_off) as *const __m512i);
                        let xsc0 = _mm512_loadu_ps(xsc_base.add(m0_off));
                        for m in 0..16usize {
                            let ws = _mm512_set1_ps(*sc_base.add((r + m) * ng + g_idx));
                            let s0 = _mm512_mul_ps(xsc0, ws);
                            let d0 = _mm512_sub_epi32(_mm512_load_si512(c_ptr.add(m * 16) as *const __m512i), xsum0);
                            acc[hi][m] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(d0), s0, acc[hi][m]);
                        }
                    }
                }
            }

            for hi in 0..n_h {
                let h_len = (actual_b - hi * 16).min(16);
                let lo: &[__m512; 16] = &*(acc[hi].as_ptr() as *const [__m512; 16]);
                store_16x16_transposed_to_ptrs(lo, out_ptrs.add(hi * 16), r, h_len);
            }
            r += 16;
        }

        std::arch::asm!("tilerelease", options(nostack));
        r
    }

    /// Dispatch pre-packed AMX-INT8 `B` panels (up to `256` tokens = `16` 16-token panels in ONE weight unpack!)
    /// on `G128` rows `[r0..r1)`, writing directly into per-token output pointers `out_ptrs[0..actual_b]`
    /// via in-register 16×16 AVX-512 transpose (zero `tile_buf`, zero strided scatter!).
    /// Any `< 16`-row remainder is completed by `worker_matmat_b16`.
    #[cfg(target_os = "linux")]
    #[target_feature(enable = "avx512f", enable = "avx512bw", enable = "avx512vl", enable = "avx512vnni", enable = "fma")]
    pub unsafe fn dispatch_prepacked_amx_g128_wide(
        layer: &HTwistGroupedDotMatrix,
        b_panels_base: *const i8,
        b_panel_stride: usize,
        xt0_raw: *const i8,
        xt_stride: usize,
        xsum_base: *const i32,
        xsc_base: *const f32,
        meta_stride: usize,
        out_ptrs: *const *mut f32,
        r0: usize,
        r1: usize,
        actual_b: usize,
    ) {
        debug_assert!(actual_b >= 1 && actual_b <= 256);
        debug_assert_eq!(layer.group_chunks, 32);
        let done_r = match layer.mat.k_bits {
            2 => worker_matmat_amx_g128_wide::<2>(layer, b_panels_base, b_panel_stride, xsum_base, xsc_base, meta_stride, out_ptrs, r0, r1, actual_b),
            3 => worker_matmat_amx_g128_wide::<3>(layer, b_panels_base, b_panel_stride, xsum_base, xsc_base, meta_stride, out_ptrs, r0, r1, actual_b),
            4 => worker_matmat_amx_g128_wide::<4>(layer, b_panels_base, b_panel_stride, xsum_base, xsc_base, meta_stride, out_ptrs, r0, r1, actual_b),
            5 => worker_matmat_amx_g128_wide::<5>(layer, b_panels_base, b_panel_stride, xsum_base, xsc_base, meta_stride, out_ptrs, r0, r1, actual_b),
            _ => unreachable!(),
        };
        if done_r < r1 {
            let n_h = (actual_b + 15) >> 4;
            let rem_r = r1 - done_r;
            let mut tmp = [0.0f32; 16 * 16];
            for hi in 0..n_h {
                let b_len = (actual_b - hi * 16).min(16);
                let xt = xt0_raw.add(hi * 16 * xt_stride);
                let xs = xsum_base.add(hi * meta_stride);
                let xc = xsc_base.add(hi * meta_stride);
                match layer.mat.k_bits {
                    2 => worker_matmat_b16::<2, false>(layer, xt, xt_stride, xs, xc, &mut tmp[..rem_r * b_len], done_r, r1, b_len),
                    3 => worker_matmat_b16::<3, false>(layer, xt, xt_stride, xs, xc, &mut tmp[..rem_r * b_len], done_r, r1, b_len),
                    4 => worker_matmat_b16::<4, false>(layer, xt, xt_stride, xs, xc, &mut tmp[..rem_r * b_len], done_r, r1, b_len),
                    5 => worker_matmat_b16::<5, false>(layer, xt, xt_stride, xs, xc, &mut tmp[..rem_r * b_len], done_r, r1, b_len),
                    _ => unreachable!(),
                }
                for lane in 0..b_len {
                    let dst = (*out_ptrs.add(hi * 16 + lane)).add(done_r);
                    for m in 0..rem_r {
                        *dst.add(m) = tmp[m * b_len + lane];
                    }
                }
            }
        }
    }
}

/// Bit-exact `H-Twist` integer-dot (`sdot`) matvec (single-threaded).
pub fn matvec_htwist_dot(mat: &HTwistDotMatrix, x: &[i32], out: &mut [i64]) {
    matvec_htwist_dot_par(mat, x, out, 1);
}

/// Multi-threaded bit-exact `H-Twist` integer-dot (`sdot`) matvec.
/// Automatically dispatches to Arm NEON `vdotq_s32` (`sdot`) on Apple Silicon / AArch64 `dotprod`:
/// - `|β̄*x| <= 127` (`A7` / `A6`): direct unsigned `u` `sdot` with fast `x`-side twist
/// - `|x| <= 127` (`A8`): full 8-bit `w`-side twist `sdot`
/// - `|x| > 127`: exact scalar `i64` fallback
pub fn matvec_htwist_dot_par(
    mat: &HTwistDotMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);

    #[cfg(target_arch = "aarch64")]
    if mat.k_bits <= 5 && std::arch::is_aarch64_feature_detected!("dotprod") {
        let mut max_abs_x = 0i32;
        for &v in x {
            let av = v.abs();
            if av > max_abs_x {
                max_abs_x = av;
            }
        }
        if max_abs_x <= 127 {
            let padded_cols = mat.num_blocks * DOT_BLOCK_WEIGHTS;
            let mut x_t0 = vec![0i8; padded_cols];
            for (dst, &src) in x_t0.iter_mut().zip(x.iter()) {
                *dst = src as i8;
            }

            let mut x_t1 = Vec::new();
            let mut use_xside = false;
            {
                let mut max_abs_y = 0i32;
                let mut y_tmp = vec![0i8; padded_cols];
                for c in 0..mat.chunks {
                    let y = mul_beta_bar_i32([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]);
                    for k in 0..4 {
                        let ay = y[k].abs();
                        if ay > max_abs_y {
                            max_abs_y = ay;
                        }
                        if max_abs_y <= 127 {
                            y_tmp[4 * c + k] = y[k] as i8;
                        }
                    }
                    if max_abs_y > 127 {
                        break;
                    }
                }
                if max_abs_y <= 127 {
                    x_t1 = y_tmp;
                    use_xside = true;
                }
            }

            crate::pool::parallel_for_mut(out, 1, num_threads, |r0, r1, out_chunk| unsafe {
                match (mat.k_bits, use_xside) {
                    (1, true) => neon_dot::worker_sdot::<1, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (1, false) => neon_dot::worker_sdot::<1, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (2, true) => neon_dot::worker_sdot::<2, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (2, false) => neon_dot::worker_sdot::<2, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (3, true) => neon_dot::worker_sdot::<3, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (3, false) => neon_dot::worker_sdot::<3, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (4, true) => neon_dot::worker_sdot::<4, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (4, false) => neon_dot::worker_sdot::<4, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (5, true) => neon_dot::worker_sdot::<5, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (5, false) => neon_dot::worker_sdot::<5, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    _ => unreachable!(),
                }
            });
            return;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot() && (2..=5).contains(&mat.k_bits) {
        let mut max_abs_x = 0i32;
        for &v in x {
            let av = v.abs();
            if av > max_abs_x {
                max_abs_x = av;
            }
        }
        if max_abs_x <= 127 {
            let padded_cols = mat.num_blocks * DOT_BLOCK_WEIGHTS;
            let mut x_t0 = vec![0i8; padded_cols];
            for (dst, &src) in x_t0.iter_mut().zip(x.iter()) {
                *dst = src as i8;
            }

            let mut x_t1 = Vec::new();
            let mut use_xside = false;
            {
                let mut max_abs_y = 0i32;
                let mut y_tmp = vec![0i8; padded_cols];
                for c in 0..mat.chunks {
                    let y = mul_beta_bar_i32([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]);
                    for k in 0..4 {
                        let ay = y[k].abs();
                        if ay > max_abs_y {
                            max_abs_y = ay;
                        }
                        if max_abs_y <= 127 {
                            y_tmp[4 * c + k] = y[k] as i8;
                        }
                    }
                    if max_abs_y > 127 {
                        break;
                    }
                }
                if max_abs_y <= 127 {
                    x_t1 = y_tmp;
                    use_xside = true;
                }
            }

            crate::pool::parallel_for_mut(out, 1, num_threads, |r0, r1, out_chunk| unsafe {
                match (mat.k_bits, use_xside) {
                    (2, true) => avx512_dot::worker_avx512_vnni_raw::<2, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (2, false) => avx512_dot::worker_avx512_vnni_raw::<2, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (3, true) => avx512_dot::worker_avx512_vnni_raw::<3, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (3, false) => avx512_dot::worker_avx512_vnni_raw::<3, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (4, true) => avx512_dot::worker_avx512_vnni_raw::<4, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (4, false) => avx512_dot::worker_avx512_vnni_raw::<4, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (5, true) => avx512_dot::worker_avx512_vnni_raw::<5, true>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    (5, false) => avx512_dot::worker_avx512_vnni_raw::<5, false>(mat, &x_t0, &x_t1, out_chunk, r0, r1),
                    _ => unreachable!(),
                }
            });
            return;
        }
    }

    matvec_htwist_dot_scalar_par(mat, x, out, num_threads);
}

/// Real LLM inference linear layer backed by `HTwistDotMatrix` (`sdot`) with per-128-weight FP16 scales
/// and optional online RHT.
#[derive(Clone)]
pub struct HTwistGroupedDotMatrix {
    pub mat: HTwistDotMatrix,
    pub group_chunks: usize,
    pub num_groups: usize,
    /// Row-major FP16-rounded group scales: `[rows * num_groups]`, or `[rows/4][num_groups][4]` when `r4_interleaved`.
    pub group_scales: Vec<f32>,
    pub packed_bytes: usize,
    pub rht_signs: Option<Vec<i8>>,
    pub rht_block_size: usize,
    /// When `true`, `mat.data` is in-place 4-row block-interleaved (`[r/4][b][r%4]`) and
    /// `group_scales` is `[r/4][g][r%4]` so AArch64 decode streams 4 rows sequentially with 1 pointer!
    pub r4_interleaved: bool,
}

impl HTwistGroupedDotMatrix {
    /// Pointer to super-block `(r, b)` transparently handling both row-major and `r4_interleaved` layouts.
    #[inline(always)]
    pub unsafe fn block_ptr(&self, r: usize, b: usize) -> *const u8 {
        let nb = self.mat.num_blocks;
        let stride = self.mat.block_stride;
        if self.r4_interleaved {
            self.mat.data.as_ptr().add((((r >> 2) * nb + b) * 4 + (r & 3)) * stride)
        } else {
            self.mat.data.as_ptr().add((r * nb + b) * stride)
        }
    }

    /// Group scale for `(r, g)` transparently handling both row-major and `r4_interleaved` layouts.
    #[inline(always)]
    pub unsafe fn scale_at(&self, r: usize, g: usize) -> f32 {
        let ng = self.num_groups;
        if self.r4_interleaved {
            *self.group_scales.get_unchecked(((r >> 2) * ng + g) * 4 + (r & 3))
        } else {
            *self.group_scales.get_unchecked(r * ng + g)
        }
    }

    /// Repack `mat.data` and `group_scales` IN-PLACE (zero extra persistent RAM!) into 4-row
    /// block-interleaved layout `[r/4][b][r%4]` + `[r/4][g][r%4]` for single-stream Arm64 decode.
    pub fn repack_r4_inplace(&mut self) {
        if self.r4_interleaved
            || !(2..=5).contains(&self.mat.k_bits)
            || (self.mat.rows & 3) != 0
            || self.group_chunks != 32
            || self.num_groups != self.mat.num_blocks * 2
        {
            return;
        }
        let rows = self.mat.rows;
        let nb = self.mat.num_blocks;
        let stride = self.mat.block_stride;
        let ng = self.num_groups;
        let strip_bytes = 4 * nb * stride;
        let mut buf = vec![0u8; strip_bytes];
        let mut sbuf = vec![0.0f32; 4 * ng];
        for r4 in 0..(rows >> 2) {
            let base_d = r4 * strip_bytes;
            for b in 0..nb {
                for m in 0..4usize {
                    let src_off = base_d + (m * nb + b) * stride;
                    let dst_off = (b * 4 + m) * stride;
                    buf[dst_off..dst_off + stride].copy_from_slice(&self.mat.data[src_off..src_off + stride]);
                }
            }
            self.mat.data[base_d..base_d + strip_bytes].copy_from_slice(&buf);

            let base_s = r4 * 4 * ng;
            for g in 0..ng {
                for m in 0..4usize {
                    sbuf[g * 4 + m] = self.group_scales[base_s + m * ng + g];
                }
            }
            self.group_scales[base_s..base_s + 4 * ng].copy_from_slice(&sbuf);
        }
        self.r4_interleaved = true;
    }

    /// Extract canonical row-major `(data, group_scales)` for `.fspr` serialization when `r4_interleaved`.
    pub fn to_row_major_buffers(&self) -> (Vec<u8>, Vec<f32>) {
        if !self.r4_interleaved {
            return (self.mat.data.clone(), self.group_scales.clone());
        }
        let rows = self.mat.rows;
        let nb = self.mat.num_blocks;
        let stride = self.mat.block_stride;
        let ng = self.num_groups;
        let mut data = vec![0u8; self.mat.data.len()];
        let mut scales = vec![0.0f32; self.group_scales.len()];
        for r in 0..rows {
            for b in 0..nb {
                let src = unsafe { std::slice::from_raw_parts(self.block_ptr(r, b), stride) };
                let dst = (r * nb + b) * stride;
                data[dst..dst + stride].copy_from_slice(src);
            }
            for g in 0..ng {
                scales[r * ng + g] = unsafe { self.scale_at(r, g) };
            }
        }
        (data, scales)
    }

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
        assert!(
            group_chunks == 32 || group_chunks == 16 || group_chunks == 8,
            "HTwistGroupedDotMatrix supports G128 (group_chunks=32), G64 (group_chunks=16), and G32 (group_chunks=8)"
        );
        assert_eq!(
            chunks % group_chunks,
            0,
            "chunks ({chunks}) must be divisible by group_chunks ({group_chunks})"
        );
        let mat = HTwistDotMatrix::from_symbols(symbols, rows, chunks, k_bits);
        let num_groups = chunks / group_chunks;
        assert_eq!(row_major_scales.len(), rows * num_groups);
        let group_scales: Vec<f32> = row_major_scales.iter().map(|&s| s as f32).collect();
        let packed_bytes = mat.byte_size() + rows * num_groups * 2;
        Self {
            mat,
            group_chunks,
            num_groups,
            group_scales,
            packed_bytes,
            rht_signs,
            rht_block_size,
            r4_interleaved: false,
        }
    }

    pub fn from_polytope_indices(
        indices: &[u8],
        rows: usize,
        chunks: usize,
        k_bits: u8,
        group_chunks: usize,
        row_major_scales: &[f64],
        rht_signs: Option<Vec<i8>>,
        rht_block_size: usize,
    ) -> Self {
        assert!(group_chunks == 32 || group_chunks == 16 || group_chunks == 8);
        assert_eq!(chunks % group_chunks, 0);
        let mat = HTwistDotMatrix::from_polytope_indices(indices, rows, chunks, k_bits);
        let num_groups = chunks / group_chunks;
        assert_eq!(row_major_scales.len(), rows * num_groups);
        let group_scales: Vec<f32> = row_major_scales.iter().map(|&s| s as f32).collect();
        let packed_bytes = mat.byte_size() + rows * num_groups * 2;
        Self {
            mat,
            group_chunks,
            num_groups,
            group_scales,
            packed_bytes,
            rht_signs,
            rht_block_size,
            r4_interleaved: false,
        }
    }

    /// Construct a grouped `Td-C2g-O15` (`k_bits = 102`, `2.625 bpw` w/ G128) or
    /// `Td-C3g-O15` (`k_bits = 103`, `3.125 bpw` w/ G128) matrix from `E8`-glued pair words.
    pub fn from_oct15_glued_pairs(
        pairs: &[u32],
        rows: usize,
        chunks: usize,
        k_bits: u8,
        group_chunks: usize,
        row_major_scales: &[f64],
        rht_signs: Option<Vec<i8>>,
        rht_block_size: usize,
    ) -> Self {
        assert!(group_chunks == 32 || group_chunks == 16 || group_chunks == 8);
        assert_eq!(chunks % group_chunks, 0);
        let mat = HTwistDotMatrix::from_oct15_glued_pairs(pairs, rows, chunks, k_bits);
        let num_groups = chunks / group_chunks;
        assert_eq!(row_major_scales.len(), rows * num_groups);
        let group_scales: Vec<f32> = row_major_scales.iter().map(|&s| s as f32).collect();
        let packed_bytes = mat.byte_size() + rows * num_groups * 2;
        Self {
            mat,
            group_chunks,
            num_groups,
            group_scales,
            packed_bytes,
            rht_signs,
            rht_block_size,
            r4_interleaved: false,
        }
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.packed_bytes * 8) as f64 / ((self.mat.rows * self.mat.chunks * 4) as f64)
    }

    /// Decode a single row `r` directly to `f32` (for `< 1 µs` tied-embedding lookup from quantized `lm_head`).
    pub fn decode_row_f32(&self, row: usize, out: &mut [f32]) {
        let cols = self.mat.chunks * 4;
        assert_eq!(out.len(), cols);
        let r = row.min(self.mat.rows - 1);
        let nb = self.mat.num_blocks;
        let ng = self.num_groups;
        let group_elems = self.group_chunks * 4;
        let groups_per_block = DOT_BLOCK_WEIGHTS / group_elems;
        let mut w_blk = [0i8; DOT_BLOCK_WEIGHTS];
        for b in 0..nb {
            let blk_slice = unsafe { std::slice::from_raw_parts(self.block_ptr(r, b), self.mat.block_stride) };
            decode_block_i8(
                blk_slice,
                self.mat.qs_bytes_per_block,
                self.mat.k_bits,
                &mut w_blk,
            );
            for h in 0..groups_per_block {
                let g_idx = b * groups_per_block + h;
                if g_idx >= ng {
                    break;
                }
                let sc = unsafe { self.scale_at(r, g_idx) };
                let col_base = g_idx * group_elems;
                let blk_base = h * group_elems;
                for i in 0..group_elems {
                    out[col_base + i] = (w_blk[blk_base + i] as f32) * sc;
                }
            }
        }
        if let Some(signs) = self.rht_signs.as_ref() {
            let mut tmp: Vec<f64> = out.iter().map(|&v| v as f64).collect();
            apply_rht_inverse_f64(&mut tmp, signs, self.rht_block_size);
            for i in 0..cols {
                out[i] = tmp[i] as f32;
            }
        }
    }

    /// Decode rows `[r0, r1)` in the packed (RHT) domain directly into row-major `f32`
    /// (`(r1 - r0) * cols`) for high-throughput Apple Silicon AMX `cblas_sgemm` prefill.
    pub fn decode_rows_f32_raw(&self, r0: usize, r1: usize, out_f32: &mut [f32]) {
        let cols = self.mat.chunks * 4;
        debug_assert_eq!(out_f32.len(), (r1 - r0) * cols);

        #[cfg(target_arch = "aarch64")]
        if (self.mat.k_bits <= 5
            || self.mat.k_bits == K_BITS_F24
            || self.mat.k_bits == K_BITS_F600
            || self.mat.k_bits == K_BITS_C2G_O15
            || self.mat.k_bits == K_BITS_C3G_O15)
            && cols == self.mat.num_blocks * DOT_BLOCK_WEIGHTS
            && (self.group_chunks == 32 || self.group_chunks == 8)
        {
            let is_g32 = self.group_chunks == 8;
            unsafe {
                match (self.mat.k_bits, is_g32) {
                    (1, false) => neon_dot::decode_rows_f32_neon::<1, false>(self, r0, r1, out_f32),
                    (1, true) => neon_dot::decode_rows_f32_neon::<1, true>(self, r0, r1, out_f32),
                    (2, false) => neon_dot::decode_rows_f32_neon::<2, false>(self, r0, r1, out_f32),
                    (2, true) => neon_dot::decode_rows_f32_neon::<2, true>(self, r0, r1, out_f32),
                    (3, false) => neon_dot::decode_rows_f32_neon::<3, false>(self, r0, r1, out_f32),
                    (3, true) => neon_dot::decode_rows_f32_neon::<3, true>(self, r0, r1, out_f32),
                    (4, false) => neon_dot::decode_rows_f32_neon::<4, false>(self, r0, r1, out_f32),
                    (4, true) => neon_dot::decode_rows_f32_neon::<4, true>(self, r0, r1, out_f32),
                    (5, false) => neon_dot::decode_rows_f32_neon::<5, false>(self, r0, r1, out_f32),
                    (5, true) => neon_dot::decode_rows_f32_neon::<5, true>(self, r0, r1, out_f32),
                    (24, false) => neon_dot::decode_rows_f32_polytope_neon::<24, false>(self, r0, r1, out_f32),
                    (24, true) => neon_dot::decode_rows_f32_polytope_neon::<24, true>(self, r0, r1, out_f32),
                    (60, false) => neon_dot::decode_rows_f32_polytope_neon::<60, false>(self, r0, r1, out_f32),
                    (60, true) => neon_dot::decode_rows_f32_polytope_neon::<60, true>(self, r0, r1, out_f32),
                    (102, false) => neon_dot::decode_rows_f32_polytope_neon::<102, false>(self, r0, r1, out_f32),
                    (102, true) => neon_dot::decode_rows_f32_polytope_neon::<102, true>(self, r0, r1, out_f32),
                    (103, false) => neon_dot::decode_rows_f32_polytope_neon::<103, false>(self, r0, r1, out_f32),
                    (103, true) => neon_dot::decode_rows_f32_polytope_neon::<103, true>(self, r0, r1, out_f32),
                    _ => unreachable!(),
                }
            }
            return;
        }

        #[cfg(target_arch = "x86_64")]
        if (self.mat.k_bits <= 5
            || self.mat.k_bits == K_BITS_F24
            || self.mat.k_bits == K_BITS_F600
            || self.mat.k_bits == K_BITS_C2G_O15
            || self.mat.k_bits == K_BITS_C3G_O15)
            && cols == self.mat.num_blocks * DOT_BLOCK_WEIGHTS
            && (self.group_chunks == 32 || self.group_chunks == 8)
            && std::is_x86_feature_detected!("avx2")
        {
            let is_g32 = self.group_chunks == 8;
            unsafe {
                match (self.mat.k_bits, is_g32) {
                    (1, false) => avx2_dot::decode_rows_f32_avx2::<1, false>(self, r0, r1, out_f32),
                    (1, true) => avx2_dot::decode_rows_f32_avx2::<1, true>(self, r0, r1, out_f32),
                    (2, false) => avx2_dot::decode_rows_f32_avx2::<2, false>(self, r0, r1, out_f32),
                    (2, true) => avx2_dot::decode_rows_f32_avx2::<2, true>(self, r0, r1, out_f32),
                    (3, false) => avx2_dot::decode_rows_f32_avx2::<3, false>(self, r0, r1, out_f32),
                    (3, true) => avx2_dot::decode_rows_f32_avx2::<3, true>(self, r0, r1, out_f32),
                    (4, false) => avx2_dot::decode_rows_f32_avx2::<4, false>(self, r0, r1, out_f32),
                    (4, true) => avx2_dot::decode_rows_f32_avx2::<4, true>(self, r0, r1, out_f32),
                    (5, false) => avx2_dot::decode_rows_f32_avx2::<5, false>(self, r0, r1, out_f32),
                    (5, true) => avx2_dot::decode_rows_f32_avx2::<5, true>(self, r0, r1, out_f32),
                    (24, false) => avx2_dot::decode_rows_f32_polytope_avx2::<24, false>(self, r0, r1, out_f32),
                    (24, true) => avx2_dot::decode_rows_f32_polytope_avx2::<24, true>(self, r0, r1, out_f32),
                    (60, false) => avx2_dot::decode_rows_f32_polytope_avx2::<60, false>(self, r0, r1, out_f32),
                    (60, true) => avx2_dot::decode_rows_f32_polytope_avx2::<60, true>(self, r0, r1, out_f32),
                    (102, false) => avx2_dot::decode_rows_f32_polytope_avx2::<102, false>(self, r0, r1, out_f32),
                    (102, true) => avx2_dot::decode_rows_f32_polytope_avx2::<102, true>(self, r0, r1, out_f32),
                    (103, false) => avx2_dot::decode_rows_f32_polytope_avx2::<103, false>(self, r0, r1, out_f32),
                    (103, true) => avx2_dot::decode_rows_f32_polytope_avx2::<103, true>(self, r0, r1, out_f32),
                    _ => unreachable!(),
                }
            }
            return;
        }

        let ng = self.num_groups;
        let group_elems = self.group_chunks * 4;
        let groups_per_block = DOT_BLOCK_CHUNKS / self.group_chunks;
        let mut w_blk = [0i8; DOT_BLOCK_WEIGHTS];
        for r in r0..r1 {
            let dst_row = &mut out_f32[(r - r0) * cols..(r - r0 + 1) * cols];
            for b in 0..self.mat.num_blocks {
                let blk_slice = unsafe { std::slice::from_raw_parts(self.block_ptr(r, b), self.mat.block_stride) };
                decode_block_i8(
                    blk_slice,
                    self.mat.qs_bytes_per_block,
                    self.mat.k_bits,
                    &mut w_blk,
                );
                for h in 0..groups_per_block {
                    let g_idx = b * groups_per_block + h;
                    if g_idx >= ng {
                        break;
                    }
                    let sc = unsafe { self.scale_at(r, g_idx) };
                    let col_base = g_idx * group_elems;
                    let blk_base = h * group_elems;
                    let end = (col_base + group_elems).min(cols);
                    for i in 0..(end - col_base) {
                        dst_row[col_base + i] = (w_blk[blk_base + i] as f32) * sc;
                    }
                }
            }
        }
    }
}

#[inline]
fn uses_q8_rht64_xside(layer: &HTwistGroupedDotMatrix) -> bool {
    layer.group_chunks == 32
        && layer.rht_signs.is_some()
        && (layer.mat.k_bits <= 5 || layer.mat.k_bits == K_BITS_F24 || layer.mat.k_bits == K_BITS_F600)
}

/// Canonical Q8_RHT64 activation quantizer matching `twindragon.cpp` (`quantize_row_q8_rht64`):
/// computes the Hurwitz adjoint `tg = (-y0 - y1, y0 - y1)` in f32, takes the shared group
/// `amax = max(|xg|, |tg|)`, computes `d = amax / qmax`, and rounds both `qs` (`x_t0`) and
/// `qt` (`x_t1`) to `[-qmax, +qmax]` using IEEE-754 round-to-nearest-even (`lrintf`).
/// Because both `qs` and `qt` are bounded by `[-qmax, +qmax]`, x-side twist selection works
/// safely at both `qmax=63` and `qmax=127` with zero `i8` overflow across AVX-512/AVX2/NEON/scalar.
#[inline]
pub(crate) fn quantize_groups_q8_rht64_into(
    src: &[f32],
    num_groups: usize,
    group_elems: usize,
    qmax_f: f32,
    dst_xt0: &mut [i8],
    dst_xt1: &mut [i8],
    dst_xsc: &mut [f32],
) {
    let inv_qmax = 1.0f32 / qmax_f;
    let mut stack_tg = [0.0f32; DOT_BLOCK_WEIGHTS];
    let mut heap_tg = if group_elems > DOT_BLOCK_WEIGHTS {
        vec![0.0f32; group_elems]
    } else {
        Vec::new()
    };
    let tg_buf: &mut [f32] = if group_elems <= DOT_BLOCK_WEIGHTS {
        &mut stack_tg[..group_elems]
    } else {
        &mut heap_tg[..group_elems]
    };

    for g in 0..num_groups {
        let base = g * group_elems;
        let xg = &src[base..base + group_elems];
        let mut amax = 0.0f32;
        let mut j = 0usize;
        while j + 1 < group_elems {
            let y0 = xg[j];
            let y1 = xg[j + 1];
            let t0 = -y0 - y1;
            let t1 = y0 - y1;
            tg_buf[j] = t0;
            tg_buf[j + 1] = t1;
            let a0 = y0.abs();
            let a1 = y1.abs();
            let b0 = t0.abs();
            let b1 = t1.abs();
            if a0 > amax { amax = a0; }
            if a1 > amax { amax = a1; }
            if b0 > amax { amax = b0; }
            if b1 > amax { amax = b1; }
            j += 2;
        }
        let d = amax * inv_qmax;
        let id = if d > 1e-12 { 1.0f32 / d } else { 0.0f32 };
        dst_xsc[g] = d;
        let q0 = &mut dst_xt0[base..base + group_elems];
        let q1 = &mut dst_xt1[base..base + group_elems];
        if id > 0.0 {
            for i in 0..group_elems {
                q0[i] = (xg[i] * id).round_ties_even().clamp(-qmax_f, qmax_f) as i8;
                q1[i] = (tg_buf[i] * id).round_ties_even().clamp(-qmax_f, qmax_f) as i8;
            }
        } else {
            q0.fill(0);
            q1.fill(0);
        }
    }
}

fn quantize_activation_grouped(
    layer: &HTwistGroupedDotMatrix,
    x_f32: &[f32],
    qmax: i32,
    x_work: &mut Vec<f32>,
    x_t0: &mut Vec<i8>,
    x_t1: &mut Vec<i8>,
    x_scales: &mut Vec<f32>,
) -> bool {
    let cols = layer.mat.chunks * 4;
    let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
    let group_elems = layer.group_chunks * 4;

    x_work.clear();
    x_work.extend_from_slice(x_f32);
    if let Some(signs) = layer.rht_signs.as_ref() {
        apply_rht_forward_f32(x_work, signs, layer.rht_block_size);
    }

    if x_t0.len() < padded_cols {
        x_t0.resize(padded_cols, 0);
    } else if padded_cols > cols {
        x_t0[cols..padded_cols].fill(0);
    }
    if x_scales.len() < layer.num_groups {
        x_scales.resize(layer.num_groups, 0.0);
    }
    let qmax_f = qmax as f32;

    if uses_q8_rht64_xside(layer) {
        if x_t1.len() < padded_cols {
            x_t1.resize(padded_cols, 0);
        } else if padded_cols > cols {
            x_t1[cols..padded_cols].fill(0);
        }
        quantize_groups_q8_rht64_into(
            x_work,
            layer.num_groups,
            group_elems,
            qmax_f,
            x_t0,
            x_t1,
            x_scales,
        );
        return true;
    }

    #[cfg(target_arch = "aarch64")]
    let used_simd_q = if (group_elems & 15) == 0 {
        unsafe {
            neon_dot::quantize_groups_i8_neon(
                x_work,
                layer.num_groups,
                group_elems,
                qmax_f,
                x_t0,
                x_scales,
            );
        }
        true
    } else {
        false
    };
    #[cfg(target_arch = "x86_64")]
    let used_simd_q = if (group_elems & 15) == 0 && has_avx512_vnni_htwist_dot() {
        unsafe {
            avx512_dot::quantize_groups_i8_avx512(
                x_work,
                layer.num_groups,
                group_elems,
                qmax_f,
                x_t0,
                x_scales,
            );
        }
        true
    } else {
        false
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let used_simd_q = false;

    if !used_simd_q {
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
            let dst = &mut x_t0[g * group_elems..(g + 1) * group_elems];
            if s > 1e-15 {
                let inv_s = 1.0 / s;
                for i in 0..group_elems {
                    dst[i] = (slice[i] * inv_s).round().clamp(-qmax_f, qmax_f) as i8;
                }
            } else {
                dst.fill(0);
            }
        }
    }

    let use_xside = qmax <= 63;
    if use_xside {
        if x_t1.len() < padded_cols {
            x_t1.resize(padded_cols, 0);
        } else if padded_cols > cols {
            x_t1[cols..padded_cols].fill(0);
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            neon_dot::build_x_t1_neon(x_t0.as_ptr(), x_t1.as_mut_ptr(), cols);
        }
        #[cfg(not(target_arch = "aarch64"))]
        for c in 0..layer.mat.chunks {
            let a = x_t0[4 * c] as i32;
            let b = x_t0[4 * c + 1] as i32;
            let cc = x_t0[4 * c + 2] as i32;
            let d = x_t0[4 * c + 3] as i32;
            x_t1[4 * c] = (-(a + b)) as i8;
            x_t1[4 * c + 1] = (a - b) as i8;
            x_t1[4 * c + 2] = (-(cc + d)) as i8;
            x_t1[4 * c + 3] = (cc - d) as i8;
        }
    }
    use_xside
}

/// Quantize an activation vector `x_f32` (with optional online RHT) into pre-allocated scratch buffers
/// `x_t0`, `x_t1` (when `qmax <= 63`), and per-group `x_scales`. Returns `true` when `x`-side twist
/// (`x_t1`) was populated (`qmax <= 63`).
pub fn quantize_grouped_activation_into(
    layer: &HTwistGroupedDotMatrix,
    x_f32: &[f32],
    qmax: i32,
    x_work: &mut Vec<f32>,
    x_t0: &mut Vec<i8>,
    x_t1: &mut Vec<i8>,
    x_scales: &mut Vec<f32>,
) -> bool {
    quantize_activation_grouped(layer, x_f32, qmax, x_work, x_t0, x_t1, x_scales)
}

/// Execute grouped `H-Twist` dot matvec on row slice `[r0, r1)` using pre-quantized activations
/// (`x_t0`, `x_t1`, `x_scales`, `use_xside`) with zero allocation and zero thread-pool spawn.
/// Automatically dispatches to Arm64 NEON `sdot`, x86_64 AVX-512 VNNI (`vpdpbusd`), x86_64 AVX2, or scalar.
#[inline]
pub fn matvec_htwist_dot_grouped_rows_prequant(
    layer: &HTwistGroupedDotMatrix,
    x_t0: &[i8],
    x_t1: &[i8],
    x_scales: &[f32],
    use_xside: bool,
    out_slice: &mut [f32],
    r0: usize,
    r1: usize,
) {
    debug_assert_eq!(out_slice.len(), r1 - r0);
    if r0 >= r1 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if (layer.mat.k_bits <= 5
        || layer.mat.k_bits == K_BITS_F24
        || layer.mat.k_bits == K_BITS_F600
        || layer.mat.k_bits == K_BITS_C2G_O15
        || layer.mat.k_bits == K_BITS_C3G_O15)
        && (layer.group_chunks == 32 || layer.group_chunks == 8)
        && std::arch::is_aarch64_feature_detected!("dotprod")
    {
        let is_g32 = layer.group_chunks == 8;
        unsafe {
            if layer.mat.k_bits == K_BITS_F24
                || layer.mat.k_bits == K_BITS_F600
                || layer.mat.k_bits == K_BITS_C2G_O15
                || layer.mat.k_bits == K_BITS_C3G_O15
            {
                let xt_b = [x_t0];
                let xs_b = [x_scales];
                match (layer.mat.k_bits, is_g32) {
                    (24, false) => neon_dot::worker_grouped_polytope_sdot::<24, false, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1),
                    (24, true) => neon_dot::worker_grouped_polytope_sdot::<24, true, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1),
                    (60, false) => neon_dot::worker_grouped_polytope_sdot::<60, false, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1),
                    (60, true) => neon_dot::worker_grouped_polytope_sdot::<60, true, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1),
                    (102, false) => neon_dot::worker_grouped_polytope_sdot::<102, false, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1),
                    (102, true) => neon_dot::worker_grouped_polytope_sdot::<102, true, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1),
                    (103, false) => neon_dot::worker_grouped_polytope_sdot::<103, false, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1),
                    (103, true) => neon_dot::worker_grouped_polytope_sdot::<103, true, 1>(layer, &xt_b, &xs_b, out_slice, r0, r1),
                    _ => unreachable!(),
                }
            } else if is_g32 {
                match (layer.mat.k_bits, use_xside) {
                    (1, true) => neon_dot::worker_grouped_g32_sdot::<1, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (1, false) => neon_dot::worker_grouped_g32_sdot::<1, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (2, true) => neon_dot::worker_grouped_g32_sdot::<2, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (2, false) => neon_dot::worker_grouped_g32_sdot::<2, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (3, true) => neon_dot::worker_grouped_g32_sdot::<3, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (3, false) => neon_dot::worker_grouped_g32_sdot::<3, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (4, true) => neon_dot::worker_grouped_g32_sdot::<4, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (4, false) => neon_dot::worker_grouped_g32_sdot::<4, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (5, true) => neon_dot::worker_grouped_g32_sdot::<5, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    (5, false) => neon_dot::worker_grouped_g32_sdot::<5, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                    _ => unreachable!(),
                }
            } else {
                let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
                let mode = neon_dot::arm_lut_mode();
                if layer.r4_interleaved {
                    if layer.mat.k_bits >= 2 && use_xside && (r0 & 3) == 0 && (r1 & 3) == 0 {
                        if (mode == 1 || mode == 3) && (r1 - r0) >= 16 && padded_cols <= 4096 {
                            neon_dot::NEON_TW_LUT.with(|cell| {
                                let mut lut_g = cell.borrow_mut();
                                let need_x = padded_cols * 16;
                                if lut_g.x_lut.len() < need_x { lut_g.x_lut.resize(need_x, 0); }
                                let x_ptr = lut_g.x_lut.as_mut_ptr();
                                neon_dot::build_x_tw_lut_neon(x_t0.as_ptr(), x_t1.as_ptr(), padded_cols, x_ptr, None);
                                neon_dot::dispatch_g128_r4_sdot(layer, x_t0, x_t1, x_ptr, true, x_scales, out_slice, r0, r1);
                            });
                        } else {
                            neon_dot::dispatch_g128_r4_sdot(layer, x_t0, x_t1, std::ptr::null(), false, x_scales, out_slice, r0, r1);
                        }
                        return;
                    }
                    // Layout-aware NEON sdot worker (`block_ptr`/`scale_at`) handles `qmax > 63` (A8)
                    // and arbitrary unaligned `(r0, r1)` row slices on `r4_interleaved` matrices.
                    let xt_b = [x_t0];
                    let xs_b = [x_scales];
                    neon_dot::dispatch_grouped_matmat8_sdot(layer, &xt_b, &xs_b, out_slice, r0, r1, 1);
                    return;
                } else {
                    if layer.mat.k_bits >= 2 && use_xside && mode > 0 && (r1 - r0) >= 16 && padded_cols <= 4096 {
                        let raw_u = mode == 2;
                        neon_dot::NEON_TW_LUT.with(|cell| {
                            let mut lut_g = cell.borrow_mut();
                            let need_x = padded_cols * 16;
                            let need_s = padded_cols;
                            if lut_g.x_lut.len() < need_x {
                                lut_g.x_lut.resize(need_x, 0);
                            }
                            if raw_u && lut_g.sum_lut.len() < need_s {
                                lut_g.sum_lut.resize(need_s, 0);
                            }
                            let x_ptr = lut_g.x_lut.as_mut_ptr();
                            let s_ptr = lut_g.sum_lut.as_mut_ptr();
                            neon_dot::build_x_tw_lut_neon(
                                x_t0.as_ptr(),
                                x_t1.as_ptr(),
                                padded_cols,
                                x_ptr,
                                if raw_u { Some(s_ptr) } else { None },
                            );
                            neon_dot::dispatch_g128_sdot_with_lut(
                                layer, x_ptr, s_ptr, raw_u, x_t0, x_t1, x_scales, out_slice, r0, r1,
                            );
                        });
                        return;
                    }
                    match (layer.mat.k_bits, use_xside) {
                        (1, true) => neon_dot::worker_grouped_g128_sdot::<1, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (1, false) => neon_dot::worker_grouped_g128_sdot::<1, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (2, true) => neon_dot::worker_grouped_g128_sdot::<2, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (2, false) => neon_dot::worker_grouped_g128_sdot::<2, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (3, true) => neon_dot::worker_grouped_g128_sdot::<3, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (3, false) => neon_dot::worker_grouped_g128_sdot::<3, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (4, true) => neon_dot::worker_grouped_g128_sdot::<4, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (4, false) => neon_dot::worker_grouped_g128_sdot::<4, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (5, true) => neon_dot::worker_grouped_g128_sdot::<5, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        (5, false) => neon_dot::worker_grouped_g128_sdot::<5, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                        _ => unreachable!(),
                    }
                    return;
                }
            }
        }
        if !layer.r4_interleaved {
            return;
        }
    }

    #[cfg(target_arch = "x86_64")]
    if (layer.mat.k_bits == K_BITS_F24
        || layer.mat.k_bits == K_BITS_F600
        || layer.mat.k_bits == K_BITS_C2G_O15
        || layer.mat.k_bits == K_BITS_C3G_O15)
        && std::is_x86_feature_detected!("avx2")
        && (layer.group_chunks == 32 || layer.group_chunks == 8)
    {
        let is_g32 = layer.group_chunks == 8;
        let xt_b = [x_t0];
        let xs_b = [x_scales];
        unsafe {
            match (layer.mat.k_bits, is_g32) {
                (24, false) => avx2_dot::dispatch_grouped_polytope_x86::<24, false>(layer, &xt_b, &xs_b, out_slice, r0, r1, 1),
                (24, true) => avx2_dot::dispatch_grouped_polytope_x86::<24, true>(layer, &xt_b, &xs_b, out_slice, r0, r1, 1),
                (60, false) => avx2_dot::dispatch_grouped_polytope_x86::<60, false>(layer, &xt_b, &xs_b, out_slice, r0, r1, 1),
                (60, true) => avx2_dot::dispatch_grouped_polytope_x86::<60, true>(layer, &xt_b, &xs_b, out_slice, r0, r1, 1),
                (102, false) => avx2_dot::dispatch_grouped_polytope_x86::<102, false>(layer, &xt_b, &xs_b, out_slice, r0, r1, 1),
                (102, true) => avx2_dot::dispatch_grouped_polytope_x86::<102, true>(layer, &xt_b, &xs_b, out_slice, r0, r1, 1),
                (103, false) => avx2_dot::dispatch_grouped_polytope_x86::<103, false>(layer, &xt_b, &xs_b, out_slice, r0, r1, 1),
                (103, true) => avx2_dot::dispatch_grouped_polytope_x86::<103, true>(layer, &xt_b, &xs_b, out_slice, r0, r1, 1),
                _ => unreachable!(),
            }
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if (2..=5).contains(&layer.mat.k_bits)
        && !layer.r4_interleaved
        && has_avx512_vnni_htwist_dot()
        && (layer.group_chunks == 32 || layer.group_chunks == 8)
    {
        let is_g32 = layer.group_chunks == 8;
        unsafe {
            match (layer.mat.k_bits, is_g32, use_xside) {
                (2, false, true) => avx512_dot::worker_grouped_avx512_vnni::<2, false, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (2, false, false) => avx512_dot::worker_grouped_avx512_vnni::<2, false, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (2, true, true) => avx512_dot::worker_grouped_avx512_vnni::<2, true, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (2, true, false) => avx512_dot::worker_grouped_avx512_vnni::<2, true, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (3, false, true) => avx512_dot::worker_grouped_avx512_vnni::<3, false, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (3, false, false) => avx512_dot::worker_grouped_avx512_vnni::<3, false, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (3, true, true) => avx512_dot::worker_grouped_avx512_vnni::<3, true, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (3, true, false) => avx512_dot::worker_grouped_avx512_vnni::<3, true, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (4, false, true) => avx512_dot::worker_grouped_avx512_vnni::<4, false, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (4, false, false) => avx512_dot::worker_grouped_avx512_vnni::<4, false, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (4, true, true) => avx512_dot::worker_grouped_avx512_vnni::<4, true, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (4, true, false) => avx512_dot::worker_grouped_avx512_vnni::<4, true, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (5, false, true) => avx512_dot::worker_grouped_avx512_vnni::<5, false, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (5, false, false) => avx512_dot::worker_grouped_avx512_vnni::<5, false, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (5, true, true) => avx512_dot::worker_grouped_avx512_vnni::<5, true, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (5, true, false) => avx512_dot::worker_grouped_avx512_vnni::<5, true, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                _ => unreachable!(),
            }
        }
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if layer.mat.k_bits <= 5
        && !layer.r4_interleaved
        && use_xside
        && std::is_x86_feature_detected!("avx2")
        && (layer.group_chunks == 32 || layer.group_chunks == 8)
    {
        let is_g32 = layer.group_chunks == 8;
        unsafe {
            match (layer.mat.k_bits, is_g32) {
                (1, false) => avx2_dot::worker_grouped_avx2_xside::<1, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (1, true) => avx2_dot::worker_grouped_avx2_xside::<1, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (2, false) => avx2_dot::worker_grouped_avx2_xside::<2, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (2, true) => avx2_dot::worker_grouped_avx2_xside::<2, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (3, false) => avx2_dot::worker_grouped_avx2_xside::<3, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (3, true) => avx2_dot::worker_grouped_avx2_xside::<3, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (4, false) => avx2_dot::worker_grouped_avx2_xside::<4, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (4, true) => avx2_dot::worker_grouped_avx2_xside::<4, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (5, false) => avx2_dot::worker_grouped_avx2_xside::<5, false>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                (5, true) => avx2_dot::worker_grouped_avx2_xside::<5, true>(layer, x_t0, x_t1, x_scales, out_slice, r0, r1),
                _ => unreachable!(),
            }
        }
        return;
    }

    let mat = &layer.mat;
    let nb = mat.num_blocks;
    let ng = layer.num_groups;
    let group_elems = layer.group_chunks * 4;
    let groups_per_block = DOT_BLOCK_WEIGHTS / group_elems;
    if use_xside && mat.k_bits <= 5 {
        let max_odd = (1i32 << mat.k_bits) - 1;
        let mut u_blk = [0u8; DOT_BLOCK_WEIGHTS];
        for r in r0..r1 {
            let mut sum_f = 0.0f32;
            for b in 0..nb {
                let blk_slice = unsafe { std::slice::from_raw_parts(layer.block_ptr(r, b), mat.block_stride) };
                let qs = &blk_slice[..mat.qs_bytes_per_block];
                let tw = u64::from_le_bytes(blk_slice[mat.qs_bytes_per_block..mat.qs_bytes_per_block + 8].try_into().unwrap());
                unpack_htwist_u_block(qs, mat.k_bits, &mut u_blk);
                for h in 0..groups_per_block {
                    let g_idx = b * groups_per_block + h;
                    if g_idx >= ng {
                        break;
                    }
                    let mut g_acc = 0i32;
                    let base = b * DOT_BLOCK_WEIGHTS + h * group_elems;
                    let c_start = (h * group_elems) / 4;
                    let c_end = c_start + group_elems / 4;
                    for c in c_start..c_end {
                        let x_src = if ((tw >> c) & 1) != 0 { x_t1 } else { x_t0 };
                        let off = b * DOT_BLOCK_WEIGHTS + c * 4;
                        let u0 = (u_blk[c * 4] as i32) * 2 - max_odd;
                        let u1 = (u_blk[c * 4 + 1] as i32) * 2 - max_odd;
                        let u2 = (u_blk[c * 4 + 2] as i32) * 2 - max_odd;
                        let u3 = (u_blk[c * 4 + 3] as i32) * 2 - max_odd;
                        g_acc += u0 * (x_src[off] as i32)
                            + u1 * (x_src[off + 1] as i32)
                            + u2 * (x_src[off + 2] as i32)
                            + u3 * (x_src[off + 3] as i32);
                    }
                    let _ = base;
                    sum_f += (g_acc as f32) * unsafe { layer.scale_at(r, g_idx) } * x_scales[g_idx];
                }
            }
            out_slice[r - r0] = sum_f;
        }
        return;
    }

    let mut w_blk = [0i8; DOT_BLOCK_WEIGHTS];
    for r in r0..r1 {
        let mut sum_f = 0.0f32;
        for b in 0..nb {
            let blk_slice = unsafe { std::slice::from_raw_parts(layer.block_ptr(r, b), mat.block_stride) };
            decode_block_i8(blk_slice, mat.qs_bytes_per_block, mat.k_bits, &mut w_blk);
            for h in 0..groups_per_block {
                let g_idx = b * groups_per_block + h;
                if g_idx >= ng {
                    break;
                }
                let mut g_acc = 0i32;
                let base = b * DOT_BLOCK_WEIGHTS + h * group_elems;
                for i in 0..group_elems {
                    g_acc += (w_blk[h * group_elems + i] as i32) * (x_t0[base + i] as i32);
                }
                sum_f += (g_acc as f32) * unsafe { layer.scale_at(r, g_idx) } * x_scales[g_idx];
            }
        }
        out_slice[r - r0] = sum_f;
    }
}

/// Build the Arm64 16-entry per-16-weight twist activation LUT (`padded_cols * 16` bytes) ONCE
/// for a quantized activation `(x_t0, x_t1)` so all threads share it read-only with zero rebuilds.
/// No-op on non-AArch64 targets.
#[inline]
pub fn build_x_tw_lut_into(
    x_t0: &[i8],
    x_t1: &[i8],
    padded_cols: usize,
    use_xside: bool,
    x_lut: &mut Vec<i8>,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if use_xside && padded_cols <= 4096 && neon_dot::arm_lut_mode() == 1 || (use_xside && padded_cols <= 4096 && neon_dot::arm_lut_mode() == 3) {
            let need = padded_cols * 16;
            if x_lut.len() < need {
                x_lut.resize(need, 0);
            }
            unsafe {
                neon_dot::build_x_tw_lut_neon(
                    x_t0.as_ptr(),
                    x_t1.as_ptr(),
                    padded_cols,
                    x_lut.as_mut_ptr(),
                    None,
                );
            }
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    let _ = (x_t0, x_t1, padded_cols, use_xside, x_lut);
}

/// Execute grouped `H-Twist` dot matvec on row slice `[r0, r1)` using a prebuilt shared `x_lut`
/// (from `build_x_tw_lut_into`) when non-empty on AArch64, avoiding redundant per-thread LUT builds!
#[inline]
pub fn matvec_htwist_dot_grouped_rows_with_lut(
    layer: &HTwistGroupedDotMatrix,
    x_t0: &[i8],
    x_t1: &[i8],
    x_lut: &[i8],
    x_scales: &[f32],
    use_xside: bool,
    out_slice: &mut [f32],
    r0: usize,
    r1: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if (2..=5).contains(&layer.mat.k_bits)
        && use_xside
        && layer.group_chunks == 32
        && std::arch::is_aarch64_feature_detected!("dotprod")
    {
        if layer.r4_interleaved && (r0 & 3) == 0 && (r1 & 3) == 0 {
            let mode = neon_dot::arm_lut_mode();
            let use_lut = !x_lut.is_empty() && (mode == 1 || mode == 3);
            unsafe {
                neon_dot::dispatch_g128_r4_sdot(
                    layer,
                    x_t0,
                    x_t1,
                    if use_lut { x_lut.as_ptr() } else { std::ptr::null() },
                    use_lut,
                    x_scales,
                    out_slice,
                    r0,
                    r1,
                );
            }
            return;
        }
        if !layer.r4_interleaved && !x_lut.is_empty() {
            let mode = neon_dot::arm_lut_mode();
            if mode == 1 || mode == 3 {
                unsafe {
                    neon_dot::dispatch_g128_sdot_with_lut(
                        layer,
                        x_lut.as_ptr(),
                        std::ptr::null(),
                        false,
                        x_t0,
                        x_t1,
                        x_scales,
                        out_slice,
                        r0,
                        r1,
                    );
                }
                return;
            }
        }
    }
    let _ = x_lut;
    matvec_htwist_dot_grouped_rows_prequant(layer, x_t0, x_t1, x_scales, use_xside, out_slice, r0, r1);
}

/// Execute a pair of grouped `H-Twist` dot matvecs (`gate` + `up`) sharing identical pre-quantized
/// activations (`x_t0`, `x_t1`, `x_scales`). On AArch64, builds the L1d-resident `x_tw_lut` ONCE
/// per thread and reuses it across both projections!
#[inline]
pub fn matvec_htwist_dot_grouped_pair_rows_prequant(
    layer_a: &HTwistGroupedDotMatrix,
    layer_b: &HTwistGroupedDotMatrix,
    x_t0: &[i8],
    x_t1: &[i8],
    x_scales: &[f32],
    use_xside: bool,
    out_a: &mut [f32],
    out_b: &mut [f32],
    r0: usize,
    r1: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if use_xside
        && std::arch::is_aarch64_feature_detected!("dotprod")
        && layer_a.group_chunks == 32
        && layer_b.group_chunks == 32
        && layer_a.mat.num_blocks == layer_b.mat.num_blocks
        && (r1 - r0) >= 8
    {
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let mode = neon_dot::arm_lut_mode();
        if mode > 0 && padded_cols <= 4096 {
            let raw_u = mode == 2;
            neon_dot::NEON_TW_LUT.with(|cell| unsafe {
                let mut lut_g = cell.borrow_mut();
                let need_x = padded_cols * 16;
                let need_s = padded_cols;
                if lut_g.x_lut.len() < need_x {
                    lut_g.x_lut.resize(need_x, 0);
                }
                if raw_u && lut_g.sum_lut.len() < need_s {
                    lut_g.sum_lut.resize(need_s, 0);
                }
                let x_ptr = lut_g.x_lut.as_mut_ptr();
                let s_ptr = lut_g.sum_lut.as_mut_ptr();
                neon_dot::build_x_tw_lut_neon(
                    x_t0.as_ptr(),
                    x_t1.as_ptr(),
                    padded_cols,
                    x_ptr,
                    if raw_u { Some(s_ptr) } else { None },
                );
                neon_dot::dispatch_g128_sdot_with_lut(
                    layer_a, x_ptr, s_ptr, raw_u, x_t0, x_t1, x_scales, out_a, r0, r1,
                );
                neon_dot::dispatch_g128_sdot_with_lut(
                    layer_b, x_ptr, s_ptr, raw_u, x_t0, x_t1, x_scales, out_b, r0, r1,
                );
            });
            return;
        }
    }
    matvec_htwist_dot_grouped_rows_prequant(layer_a, x_t0, x_t1, x_scales, use_xside, out_a, r0, r1);
    matvec_htwist_dot_grouped_rows_prequant(layer_b, x_t0, x_t1, x_scales, use_xside, out_b, r0, r1);
}

/// Quantize a contiguous block-aligned range `[c0..c1)` (groups `[g0..g1)`) of `x_f32` into
/// disjoint output slices of `x_work`, `x_t0`, `x_t1` (when `use_xside`), and `x_scales`.
/// Safe to invoke concurrently across disjoint `[c0..c1)` ranges aligned to `max(rht_block_size, group_elems)`.
#[inline]
unsafe fn quantize_activation_range_unchecked(
    layer: &HTwistGroupedDotMatrix,
    x_f32: &[f32],
    qmax_f: f32,
    use_xside: bool,
    c0: usize,
    c1: usize,
    x_work_ptr: *mut f32,
    x_t0_ptr: *mut i8,
    x_t1_ptr: *mut i8,
    x_sc_ptr: *mut f32,
) {
    let group_elems = layer.group_chunks * 4;
    let len = c1 - c0;
    let g0 = c0 / group_elems;
    let ng_sub = len / group_elems;
    let work_sub = std::slice::from_raw_parts_mut(x_work_ptr.add(c0), len);
    work_sub.copy_from_slice(&x_f32[c0..c1]);
    if let Some(signs) = layer.rht_signs.as_ref() {
        apply_rht_forward_f32(work_sub, &signs[c0..c1], layer.rht_block_size);
    }
    let xt0_sub = std::slice::from_raw_parts_mut(x_t0_ptr.add(c0), len);
    let xsc_sub = std::slice::from_raw_parts_mut(x_sc_ptr.add(g0), ng_sub);

    if uses_q8_rht64_xside(layer) {
        let xt1_sub = std::slice::from_raw_parts_mut(x_t1_ptr.add(c0), len);
        quantize_groups_q8_rht64_into(work_sub, ng_sub, group_elems, qmax_f, xt0_sub, xt1_sub, xsc_sub);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    let used_simd_q = if (group_elems & 15) == 0 {
        neon_dot::quantize_groups_i8_neon(work_sub, ng_sub, group_elems, qmax_f, xt0_sub, xsc_sub);
        true
    } else {
        false
    };
    #[cfg(target_arch = "x86_64")]
    let used_simd_q = if (group_elems & 15) == 0 && has_avx512_vnni_htwist_dot() {
        avx512_dot::quantize_groups_i8_avx512(work_sub, ng_sub, group_elems, qmax_f, xt0_sub, xsc_sub);
        true
    } else {
        false
    };
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let used_simd_q = false;

    if !used_simd_q {
        for g in 0..ng_sub {
            let slice = &work_sub[g * group_elems..(g + 1) * group_elems];
            let mut amax = 0.0f32;
            for &v in slice {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let s = amax / qmax_f;
            xsc_sub[g] = s;
            let dst = &mut xt0_sub[g * group_elems..(g + 1) * group_elems];
            if s > 1e-15 {
                let inv_s = 1.0 / s;
                for i in 0..group_elems {
                    dst[i] = (slice[i] * inv_s).round().clamp(-qmax_f, qmax_f) as i8;
                }
            } else {
                dst.fill(0);
            }
        }
    }

    if use_xside {
        #[cfg(target_arch = "aarch64")]
        {
            neon_dot::build_x_t1_neon(xt0_sub.as_ptr(), x_t1_ptr.add(c0), len);
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let chunks = len / 4;
            let xt1_sub = std::slice::from_raw_parts_mut(x_t1_ptr.add(c0), len);
            for c in 0..chunks {
                let a = xt0_sub[4 * c] as i32;
                let b = xt0_sub[4 * c + 1] as i32;
                let cc = xt0_sub[4 * c + 2] as i32;
                let d = xt0_sub[4 * c + 3] as i32;
                xt1_sub[4 * c] = (-(a + b)) as i8;
                xt1_sub[4 * c + 1] = (a - b) as i8;
                xt1_sub[4 * c + 2] = (-(cc + d)) as i8;
                xt1_sub[4 * c + 3] = (cc - d) as i8;
            }
        }
    }
}

#[inline]
fn parallel_prep_unit(layer: &HTwistGroupedDotMatrix) -> Option<usize> {
    let cols = layer.mat.chunks * 4;
    let group_elems = layer.group_chunks * 4;
    let unit = if layer.rht_signs.is_some() {
        let bs = layer.rht_block_size;
        if bs == 0 || bs < group_elems || (bs % group_elems) != 0 {
            return None;
        }
        bs
    } else {
        group_elems
    };
    if cols >= 1024 && (cols % unit) == 0 && (cols / unit) >= 2 {
        Some(unit)
    } else {
        None
    }
}

/// Multi-threaded real-LLM grouped matvec `out = W_htwist * x_f32` via `sdot`/`vpdpbusd` (zero heap allocation!).
/// When `num_threads >= 4` and `cols >= 1024`, fuses parallel RHT + group quantization + `x_t1` prep
/// directly into the SAME `parallel_run` wave as the matvec (zero extra thread-pool barrier!).
pub fn matvec_htwist_dot_grouped_par(
    layer: &HTwistGroupedDotMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    assert_eq!(x_f32.len(), cols);
    assert_eq!(out.len(), layer.mat.rows);
    assert!(qmax > 0 && qmax <= 127);

    DOT_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc_ref = &mut *sc;
        let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let n_threads = num_threads.max(1).min(crate::pool::max_parallel_slices());

        if n_threads >= 4 {
            if let Some(unit) = parallel_prep_unit(layer) {
                let use_xside = uses_q8_rht64_xside(layer) || qmax <= 63;
                if sc_ref.x_work.len() < cols { sc_ref.x_work.resize(cols, 0.0); }
                if sc_ref.x_t0.len() < padded_cols { sc_ref.x_t0.resize(padded_cols, 0); }
                else if padded_cols > cols { sc_ref.x_t0[cols..padded_cols].fill(0); }
                if use_xside {
                    if sc_ref.x_t1.len() < padded_cols { sc_ref.x_t1.resize(padded_cols, 0); }
                    else if padded_cols > cols { sc_ref.x_t1[cols..padded_cols].fill(0); }
                }
                if sc_ref.x_scales.len() < layer.num_groups { sc_ref.x_scales.resize(layer.num_groups, 0.0); }
                #[cfg(target_arch = "aarch64")]
                let shared_lut_addr = {
                    let mode = neon_dot::arm_lut_mode();
                    if (2..=5).contains(&layer.mat.k_bits) && use_xside && (mode == 1 || mode == 3) && layer.group_chunks == 32 && padded_cols <= 4096 && std::arch::is_aarch64_feature_detected!("dotprod") {
                        let need = padded_cols * 16;
                        if sc_ref.x_tw_lut.len() < need { sc_ref.x_tw_lut.resize(need, 0); }
                        sc_ref.x_tw_lut.as_mut_ptr() as usize
                    } else {
                        0usize
                    }
                };

                let num_units = cols / unit;
                let t_prep = n_threads.min(num_units);
                let qmax_f = qmax as f32;
                let xw_addr = sc_ref.x_work.as_mut_ptr() as usize;
                let xt0_addr = sc_ref.x_t0.as_mut_ptr() as usize;
                let xt1_addr = if use_xside { sc_ref.x_t1.as_mut_ptr() as usize } else { xt0_addr };
                let xsc_addr = sc_ref.x_scales.as_mut_ptr() as usize;
                let out_addr = out.as_mut_ptr() as usize;
                let rows = layer.mat.rows;
                let grain = if (rows & 3) == 0 { 4usize } else { 1usize };
                let prep_done = std::sync::atomic::AtomicUsize::new(0);

                crate::pool::parallel_run(n_threads, |tid, total| unsafe {
                    if tid < t_prep {
                        let u_per = (num_units + t_prep - 1) / t_prep;
                        let u0 = tid * u_per;
                        let u1 = (u0 + u_per).min(num_units);
                        if u0 < u1 {
                            quantize_activation_range_unchecked(
                                layer, x_f32, qmax_f, use_xside,
                                u0 * unit, u1 * unit,
                                xw_addr as *mut f32, xt0_addr as *mut i8, xt1_addr as *mut i8, xsc_addr as *mut f32,
                            );
                            #[cfg(target_arch = "aarch64")]
                            if shared_lut_addr != 0 {
                                let c0 = u0 * unit;
                                let c1 = u1 * unit;
                                let lut_len = if u1 == num_units { padded_cols - c0 } else { c1 - c0 };
                                neon_dot::build_x_tw_lut_neon(
                                    (xt0_addr as *const i8).add(c0),
                                    (xt1_addr as *const i8).add(c0),
                                    lut_len,
                                    (shared_lut_addr as *mut i8).add(c0 * 16),
                                    None,
                                );
                            }
                        }
                        prep_done.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    }
                    while prep_done.load(std::sync::atomic::Ordering::Acquire) < t_prep {
                        std::hint::spin_loop();
                    }
                    let units = rows / grain;
                    let per = (units + total - 1) / total;
                    let r0 = (tid * per) * grain;
                    if r0 >= rows {
                        return;
                    }
                    let r1 = ((r0 / grain + per) * grain).min(rows);
                    let x_t0 = std::slice::from_raw_parts(xt0_addr as *const i8, padded_cols);
                    let x_t1 = std::slice::from_raw_parts(xt1_addr as *const i8, padded_cols);
                    let x_scales = std::slice::from_raw_parts(xsc_addr as *const f32, layer.num_groups);
                    let out_chunk = std::slice::from_raw_parts_mut((out_addr as *mut f32).add(r0), r1 - r0);
                    #[cfg(target_arch = "aarch64")]
                    if shared_lut_addr != 0 {
                        if layer.r4_interleaved && (r0 & 3) == 0 && (r1 & 3) == 0 {
                            neon_dot::dispatch_g128_r4_sdot(
                                layer, x_t0, x_t1, shared_lut_addr as *const i8, true,
                                x_scales, out_chunk, r0, r1,
                            );
                            return;
                        } else if !layer.r4_interleaved {
                            neon_dot::dispatch_g128_sdot_with_lut(
                                layer, shared_lut_addr as *const i8, std::ptr::null(), false,
                                x_t0, x_t1, x_scales, out_chunk, r0, r1,
                            );
                            return;
                        }
                    }
                    matvec_htwist_dot_grouped_rows_prequant(
                        layer, x_t0, x_t1, x_scales, use_xside, out_chunk, r0, r1,
                    );
                });
                return;
            }
        }

        let use_xside = quantize_activation_grouped(
            layer,
            x_f32,
            qmax,
            &mut sc_ref.x_work,
            &mut sc_ref.x_t0,
            &mut sc_ref.x_t1,
            &mut sc_ref.x_scales,
        );
        let x_t0 = &sc_ref.x_t0[..padded_cols];
        let x_t1 = if use_xside { &sc_ref.x_t1[..padded_cols] } else { x_t0 };
        let x_scales = &sc_ref.x_scales[..layer.num_groups];

        let grain = if out.len() % 4 == 0 { 4 } else { 1 };
        crate::pool::parallel_for_mut(out, grain, num_threads, |r0, r1, out_chunk| {
            matvec_htwist_dot_grouped_rows_prequant(
                layer, x_t0, x_t1, x_scales, use_xside, out_chunk, r0, r1,
            );
        });
    });
}

#[derive(Default)]
struct AmxHTwistScratch {
    x_mat: Vec<f32>,
    w_f32: Vec<f32>,
    y_mat: Vec<f32>,
}

thread_local! {
    static AMX_HTWIST_SCRATCH: RefCell<AmxHTwistScratch> = RefCell::new(AmxHTwistScratch::default());
}

/// AMX-accelerated batched `matmat` for one or more `HTwistGroupedDotMatrix` layers sharing the
/// exact same input batch `x_batch` (and RHT signs, e.g. `Q/K/V` or `Gate/Up`).
///
/// Transforms `X -> X_tilde` via RHT ONCE, unpacks each weight tile with NEON across `num_threads`,
/// and dispatches `C = X_tilde @ W_tilde^T` to Apple Silicon's hardware AMX coprocessor (`cblas_sgemm`).
pub fn matmat_htwist_dot_grouped_multi_amx_par(
    layers: &[&HTwistGroupedDotMatrix],
    x_batch: &[&[f32]],
    out_batches: &mut [&mut [&mut [f32]]],
    num_threads: usize,
) {
    let batch = x_batch.len();
    assert_eq!(layers.len(), out_batches.len());
    if layers.is_empty() || batch == 0 {
        return;
    }
    let first = layers[0];
    let cols = first.mat.chunks * 4;
    let compatible = layers.iter().skip(1).all(|l| {
        l.mat.chunks == first.mat.chunks
            && l.rht_block_size == first.rht_block_size
            && l.rht_signs == first.rht_signs
    });
    if !compatible {
        for i in 0..layers.len() {
            matmat_htwist_dot_grouped_multi_amx_par(
                &[layers[i]],
                x_batch,
                &mut [&mut *out_batches[i]],
                num_threads,
            );
        }
        return;
    }

    AMX_HTWIST_SCRATCH.with(|cell| {
        let mut sc_guard = cell.borrow_mut();
        let sc = &mut *sc_guard;
        sc.x_mat.resize(batch * cols, 0.0);
        for t in 0..batch {
            sc.x_mat[t * cols..(t + 1) * cols].copy_from_slice(x_batch[t]);
        }
        if let Some(signs) = first.rht_signs.as_ref() {
            let rht_bs = first.rht_block_size;
            let rht_threads = crate::pool::prefill_elementwise_threads(num_threads, batch, cols);
            crate::pool::parallel_for_mut(&mut sc.x_mat[..batch * cols], cols, rht_threads, |i0, i1, chunk| {
                let n_tok = (i1 - i0) / cols;
                for t in 0..n_tok {
                    apply_rht_forward_f32(&mut chunk[t * cols..(t + 1) * cols], signs, rht_bs);
                }
            });
        }

        // Keep unpacked weight slab L3/SLC-resident: 8 MB on non-macOS (or 48 MB on Apple Silicon SLC).
        let max_f32_slab = if cfg!(target_os = "macos") {
            12_582_912usize
        } else {
            2_097_152usize
        };
        let max_tile_rows = ((max_f32_slab / cols.max(1)).max(256) + 63) & !63;

        for (m_idx, layer) in layers.iter().enumerate() {
            let rows = layer.mat.rows;
            let tile_rows = max_tile_rows.min(rows);
            let eff_threads = crate::pool::prefill_effective_threads(num_threads, rows, batch, cols);
            sc.y_mat.resize(batch * rows, 0.0);
            sc.w_f32.resize(tile_rows * cols, 0.0);

            let mut r0 = 0usize;
            while r0 < rows {
                let r_cnt = (rows - r0).min(tile_rows);
                let w_slice = &mut sc.w_f32[..r_cnt * cols];
                let tile_threads = crate::pool::prefill_effective_threads(eff_threads, r_cnt, batch, cols);
                crate::pool::parallel_for_mut(w_slice, cols, tile_threads, |i0, i1, dst_chunk| {
                    let lr0 = r0 + i0 / cols;
                    let lr1 = r0 + i1 / cols;
                    layer.decode_rows_f32_raw(lr0, lr1, dst_chunk);
                });
                crate::amx::sgemm_nt_strided_par(
                    batch,
                    r_cnt,
                    cols,
                    &sc.x_mat[..batch * cols],
                    &sc.w_f32[..r_cnt * cols],
                    &mut sc.y_mat[..batch * rows],
                    rows,
                    r0,
                    tile_threads,
                );
                r0 += r_cnt;
            }

            for t in 0..batch {
                out_batches[m_idx][t].copy_from_slice(&sc.y_mat[t * rows..(t + 1) * rows]);
            }
        }
    });
}

/// Pre-transform a batch of activation vectors `x_batch[0..batch]` into the shared RHT domain
/// (`out_rht[batch * cols]`) ONCE per layer across `num_threads`.
pub fn prepare_rht_batch_f32(
    layer: &HTwistGroupedDotMatrix,
    x_batch: &[&[f32]],
    out_rht: &mut Vec<f32>,
    num_threads: usize,
) {
    let batch = x_batch.len();
    let cols = layer.mat.chunks * 4;
    out_rht.resize(batch * cols, 0.0);
    for t in 0..batch {
        out_rht[t * cols..(t + 1) * cols].copy_from_slice(x_batch[t]);
    }
    if let Some(signs) = layer.rht_signs.as_ref() {
        let rht_bs = layer.rht_block_size;
        let eff_t = crate::pool::prefill_elementwise_threads(num_threads, batch, cols);
        crate::pool::parallel_for_mut(&mut out_rht[..batch * cols], cols, eff_t, |i0, i1, chunk| {
            let n_tok = (i1 - i0) / cols;
            for t in 0..n_tok {
                apply_rht_forward_f32(&mut chunk[t * cols..(t + 1) * cols], signs, rht_bs);
            }
        });
    }
}

/// Quantize a pre-RHT'd activation batch `x_rht[batch * cols]` into contiguous `i8` (`out_xt0`)
/// and per-group `f32` scales (`out_xsc`) ONCE per layer across `num_threads`.
pub fn quantize_rht_batch_i8(
    layer: &HTwistGroupedDotMatrix,
    x_rht: &[f32],
    batch: usize,
    qmax: i32,
    out_xt0: &mut Vec<i8>,
    out_xsc: &mut Vec<f32>,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
    let ng = layer.num_groups;
    let group_elems = layer.group_chunks * 4;
    let qmax_f = qmax as f32;

    out_xt0.resize(batch * padded_cols, 0);
    out_xsc.resize(batch * ng, 0.0);

    let xt0_addr = out_xt0.as_mut_ptr() as usize;
    let xsc_addr = out_xsc.as_mut_ptr() as usize;
    let eff_t = crate::pool::prefill_elementwise_threads(num_threads, batch, cols);

    crate::pool::parallel_run(eff_t, |tid, total| unsafe {
        let per = (batch + total - 1) / total;
        let t0 = tid * per;
        let t1 = (t0 + per).min(batch);
        for t in t0..t1 {
            let src_row = &x_rht[t * cols..(t + 1) * cols];
            let dst_xt0 = std::slice::from_raw_parts_mut((xt0_addr as *mut i8).add(t * padded_cols), padded_cols);
            let dst_xsc = std::slice::from_raw_parts_mut((xsc_addr as *mut f32).add(t * ng), ng);
            if padded_cols > cols {
                dst_xt0[cols..padded_cols].fill(0);
            }
            #[cfg(target_arch = "aarch64")]
            if (group_elems & 15) == 0 {
                neon_dot::quantize_groups_i8_neon(src_row, ng, group_elems, qmax_f, dst_xt0, dst_xsc);
                continue;
            }
            #[cfg(target_arch = "x86_64")]
            if (group_elems & 15) == 0 && has_avx512_vnni_htwist_dot() {
                avx512_dot::quantize_groups_i8_avx512(src_row, ng, group_elems, qmax_f, dst_xt0, dst_xsc);
                continue;
            }
            for g in 0..ng {
                let slice = &src_row[g * group_elems..(g + 1) * group_elems];
                let mut amax = 0.0f32;
                for &v in slice {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let s = amax / qmax_f;
                dst_xsc[g] = s;
                let dst = &mut dst_xt0[g * group_elems..(g + 1) * group_elems];
                if s > 1e-15 {
                    let inv_s = 1.0 / s;
                    for i in 0..group_elems {
                        dst[i] = (slice[i] * inv_s).round().clamp(-qmax_f, qmax_f) as i8;
                    }
                } else {
                    dst.fill(0);
                }
            }
        }
    });
}

#[derive(Default)]
struct ExpertFp32Scratch {
    x_mat: Vec<f32>,
    w_f32: Vec<f32>,
    y_mat: Vec<f32>,
}

thread_local! {
    static EXPERT_FP32_SCRATCH: RefCell<ExpertFp32Scratch> = RefCell::new(ExpertFp32Scratch::default());
}

/// Single-threaded L2-tiled FP32 GEMM on already-RHT-transformed contiguous `x_rht_mat[batch * cols]`
/// for one or more `HTwistGroupedDotMatrix` projections (`gate + up` or `down`).
///
/// Designed for expert-parallel MoE prefill on non-AMX CPUs (x86_64 AVX2+FMA / AVX-512F and
/// Linux aarch64): unpacks L2-resident `~512 KB` row slabs with AVX2/NEON and executes lock-free
/// single-threaded register-tiled FMA GEMM (`sgemm_nt_strided_st`), reading every expert's weights
/// ONCE across all `batch` tokens with zero nested BLAS contention!
#[inline]
fn run_fp32_tiled_st_on_rht(
    layer: &HTwistGroupedDotMatrix,
    x_rht_mat: &[f32],
    batch: usize,
    out_batch: &mut [&mut [f32]],
    w_f32: &mut Vec<f32>,
    y_mat: &mut Vec<f32>,
) {
    let rows = layer.mat.rows;
    let cols = layer.mat.chunks * 4;
    // Cap per-thread weight slab at ~384–512 KB and align to a multiple of 48 (divisible by
    // AVX2 NR=3, NEON NR=4, and AVX-512 NR=6) so unpacked rows stay 100% L2-resident with zero tail!
    let raw_tile = (131_072 / cols.max(1)).max(48);
    let tile_rows = ((raw_tile / 48).max(1) * 48).min(rows);
    w_f32.resize(tile_rows * cols, 0.0);
    y_mat.resize(batch * rows, 0.0);

    let mut r0 = 0usize;
    while r0 < rows {
        let r_cnt = (rows - r0).min(tile_rows);
        layer.decode_rows_f32_raw(r0, r0 + r_cnt, &mut w_f32[..r_cnt * cols]);
        crate::amx::sgemm_nt_strided_st(
            batch,
            r_cnt,
            cols,
            &x_rht_mat[..batch * cols],
            &w_f32[..r_cnt * cols],
            &mut y_mat[..batch * rows],
            rows,
            r0,
        );
        r0 += r_cnt;
    }
    for t in 0..batch {
        out_batch[t][..rows].copy_from_slice(&y_mat[t * rows..(t + 1) * rows]);
    }
}

/// Zero-allocation single-threaded MoE expert `gate + up` batched matmat using layer-shared
/// pre-RHT'd (`x_rht_all`) and/or pre-quantized (`x_xt0_all`, `x_xsc_all`) activations!
///
/// - On AArch64 with `dotprod` (Apple Silicon / ARMv8.2+): runs 8-token `matmat8_sdot` directly
///   on `x_xt0_all` / `x_xsc_all` (zero redundant RHT/quantization, 2× fewer weight reads than `matmat4`).
/// - On x86_64 (AVX2+FMA / AVX-512F) and non-dotprod CPUs: gathers `x_rht_all` and runs L2-tiled
///   AVX2 weight unpack + single-threaded `sgemm_nt_strided_st` across ALL `tok_indices` in ONE
///   weight pass!
pub fn matmat_htwist_dot_grouped_pair_prerht_st(
    layer_a: &HTwistGroupedDotMatrix,
    layer_b: &HTwistGroupedDotMatrix,
    x_rht_all: &[f32],
    x_xt0_all: &[i8],
    x_xsc_all: &[f32],
    tok_indices: &[usize],
    out_a: &mut [&mut [f32]],
    out_b: &mut [&mut [f32]],
    qmax: i32,
) {
    let batch = tok_indices.len();
    debug_assert_eq!(out_a.len(), batch);
    debug_assert_eq!(out_b.len(), batch);
    if batch == 0 {
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("i8mm")
        && (2..=5).contains(&layer_a.mat.k_bits)
        && (2..=5).contains(&layer_b.mat.k_bits)
        && !x_xt0_all.is_empty()
        && (layer_a.group_chunks == 32 || layer_a.group_chunks == 8)
        && layer_a.group_chunks == layer_b.group_chunks
    {
        let _ = (x_rht_all, qmax);
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer_a.num_groups;
        let rows_a = layer_a.mat.rows;
        let rows_b = layer_b.mat.rows;
        let pair_stride = padded_cols * 2;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let max_rows = rows_a.max(rows_b);
            let mut off = 0usize;
            while off < batch {
                let b_len = (batch - off).min(16);
                let w = if b_len <= 4 { 4usize } else if b_len <= 8 { 8usize } else { 16usize };
                let p_cnt = w / 2;
                if sc.xt_pack.len() < p_cnt * pair_stride {
                    sc.xt_pack.resize(p_cnt * pair_stride, 0);
                }
                if sc.xsc_pack.len() < ng * w {
                    sc.xsc_pack.resize(ng * w, 0.0);
                }
                if sc.dummy_t1.len() < padded_cols {
                    sc.dummy_t1.resize(padded_cols, 0);
                }
                let zero_ptr = sc.dummy_t1.as_ptr();
                for lp in 0..p_cnt {
                    let k0 = lp * 2;
                    let k1 = k0 + 1;
                    let x0_ptr = if k0 < b_len {
                        let tk0 = tok_indices[off + k0];
                        unsafe { x_xt0_all.as_ptr().add(tk0 * padded_cols) }
                    } else {
                        zero_ptr
                    };
                    let x1_ptr = if k1 < b_len {
                        let tk1 = tok_indices[off + k1];
                        unsafe { x_xt0_all.as_ptr().add(tk1 * padded_cols) }
                    } else {
                        zero_ptr
                    };
                    unsafe {
                        neon_dot::pack_x_i8mm_pair(
                            x0_ptr,
                            x1_ptr,
                            padded_cols,
                            sc.xt_pack.as_mut_ptr().add(lp * pair_stride),
                        );
                    }
                }
                for k in 0..b_len {
                    let tk = tok_indices[off + k];
                    let src_sc = &x_xsc_all[tk * ng..(tk + 1) * ng];
                    for g in 0..ng {
                        unsafe { *sc.xsc_pack.get_unchecked_mut(g * w + k) = *src_sc.get_unchecked(g); }
                    }
                }
                if b_len < w {
                    for g in 0..ng {
                        for k in b_len..w {
                            sc.xsc_pack[g * w + k] = 0.0;
                        }
                    }
                }
                if sc.interleaved.len() < max_rows * b_len {
                    sc.interleaved.resize(max_rows * b_len, 0.0);
                }
                unsafe {
                    let xp_ptr = sc.xt_pack.as_ptr();
                    let xsc_ptr = sc.xsc_pack.as_ptr();
                    let slice_a = &mut sc.interleaved[..rows_a * b_len];
                    neon_dot::dispatch_prepacked_i8mm_matmat16(
                        layer_a, xp_ptr, pair_stride, xsc_ptr, slice_a, 0, rows_a, b_len,
                    );
                    for r in 0..rows_a {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_a[off + k][r] = slice_a[base + k];
                        }
                    }
                    let slice_b = &mut sc.interleaved[..rows_b * b_len];
                    neon_dot::dispatch_prepacked_i8mm_matmat16(
                        layer_b, xp_ptr, pair_stride, xsc_ptr, slice_b, 0, rows_b, b_len,
                    );
                    for r in 0..rows_b {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_b[off + k][r] = slice_b[base + k];
                        }
                    }
                }
                off += b_len;
            }
        });
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod")
        && !x_xt0_all.is_empty()
        && (layer_a.group_chunks == 32 || layer_a.group_chunks == 8)
        && layer_a.group_chunks == layer_b.group_chunks
    {
        let _ = (x_rht_all, qmax);
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer_a.num_groups;
        let rows_a = layer_a.mat.rows;
        let rows_b = layer_b.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let max_rows = rows_a.max(rows_b);
            let mut off = 0usize;
            while off < batch {
                let b_len = (batch - off).min(8);
                let mut xt0_refs: [&[i8]; 8] = [&[]; 8];
                let mut xsc_refs: [&[f32]; 8] = [&[]; 8];
                for k in 0..b_len {
                    let tk = tok_indices[off + k];
                    xt0_refs[k] = &x_xt0_all[tk * padded_cols..(tk + 1) * padded_cols];
                    xsc_refs[k] = &x_xsc_all[tk * ng..(tk + 1) * ng];
                }
                if sc.interleaved.len() < max_rows * b_len {
                    sc.interleaved.resize(max_rows * b_len, 0.0);
                }
                unsafe {
                    let slice_a = &mut sc.interleaved[..rows_a * b_len];
                    neon_dot::dispatch_grouped_matmat8_sdot(
                        layer_a,
                        &xt0_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice_a,
                        0,
                        rows_a,
                        b_len,
                    );
                    for r in 0..rows_a {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_a[off + k][r] = slice_a[base + k];
                        }
                    }
                    let slice_b = &mut sc.interleaved[..rows_b * b_len];
                    neon_dot::dispatch_grouped_matmat8_sdot(
                        layer_b,
                        &xt0_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice_b,
                        0,
                        rows_b,
                        b_len,
                    );
                    for r in 0..rows_b {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_b[off + k][r] = slice_b[base + k];
                        }
                    }
                }
                off += b_len;
            }
        });
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if has_amx_int8_htwist_dot()
        && !uses_q8_rht64_xside(layer_a)
        && !layer_a.r4_interleaved
        && !layer_b.r4_interleaved
        && (2..=5).contains(&layer_a.mat.k_bits)
        && (2..=5).contains(&layer_b.mat.k_bits)
        && !x_xt0_all.is_empty()
        && batch >= 6
        && layer_a.group_chunks == 32
        && layer_b.group_chunks == 32
    {
        let _ = (x_rht_all, qmax);
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer_a.num_groups;
        let rows_a = layer_a.mat.rows;
        let rows_b = layer_b.mat.rows;
        let b_panel_stride = padded_cols * 16;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let mut off = 0usize;
            while off < batch {
                let b_len = (batch - off).min(256);
                let n_h = (b_len + 15) >> 4;
                let meta_stride = ng * 16;
                if sc.xt_pack.len() < n_h * b_panel_stride {
                    sc.xt_pack.resize(n_h * b_panel_stride, 0);
                }
                if sc.xsum_pack.len() < n_h * meta_stride {
                    sc.xsum_pack.resize(n_h * meta_stride, 0);
                }
                if sc.xsc_pack.len() < n_h * meta_stride {
                    sc.xsc_pack.resize(n_h * meta_stride, 0.0);
                }
                if sc.xsum[0].len() < ng {
                    sc.xsum[0].resize(ng, 0);
                }
                let need_raw = (rows_a & 15) != 0 || (rows_b & 15) != 0;
                if need_raw && sc.dummy_t1.len() < b_len * padded_cols {
                    sc.dummy_t1.resize(b_len * padded_cols, 0);
                }
                for h_idx in 0..n_h {
                    let h_off = h_idx * 16;
                    let h_len = (b_len - h_off).min(16);
                    let b_ptr = unsafe { sc.xt_pack.as_mut_ptr().add(h_idx * b_panel_stride) };
                    let meta_base = h_idx * meta_stride;
                    let tk_slice = &tok_indices[off + h_off..off + h_off + h_len];
                    unsafe {
                        avx512_dot::pack_indexed_panel_to_amx_b16_avx512(
                            x_xt0_all.as_ptr(),
                            padded_cols,
                            tk_slice,
                            b_ptr,
                        );
                    }
                    for lane in 0..h_len {
                        let tk = tk_slice[lane];
                        let src_xt = &x_xt0_all[tk * padded_cols..(tk + 1) * padded_cols];
                        let src_sc = &x_xsc_all[tk * ng..(tk + 1) * ng];
                        if need_raw {
                            sc.dummy_t1[(h_off + lane) * padded_cols..(h_off + lane + 1) * padded_cols]
                                .copy_from_slice(src_xt);
                        }
                        unsafe {
                            avx512_dot::compute_group_sums_avx512(src_xt, ng, false, &mut sc.xsum[0][..ng]);
                            for g in 0..ng {
                                *sc.xsum_pack.get_unchecked_mut(meta_base + g * 16 + lane) = (*sc.xsum[0].get_unchecked(g)) << 6;
                                *sc.xsc_pack.get_unchecked_mut(meta_base + g * 16 + lane) = *src_sc.get_unchecked(g);
                            }
                        }
                    }
                    if h_len < 16 {
                        for g in 0..ng {
                            for lane in h_len..16 {
                                sc.xsum_pack[meta_base + g * 16 + lane] = 0;
                                sc.xsc_pack[meta_base + g * 16 + lane] = 0.0;
                            }
                        }
                    }
                }
                let mut ptrs_a = [std::ptr::null_mut::<f32>(); 256];
                let mut ptrs_b = [std::ptr::null_mut::<f32>(); 256];
                for k in 0..b_len {
                    ptrs_a[k] = out_a[off + k].as_mut_ptr();
                    ptrs_b[k] = out_b[off + k].as_mut_ptr();
                }
                unsafe {
                    avx512_dot::dispatch_prepacked_amx_g128_wide(
                        layer_a,
                        sc.xt_pack.as_ptr(),
                        b_panel_stride,
                        sc.dummy_t1.as_ptr(),
                        padded_cols,
                        sc.xsum_pack.as_ptr(),
                        sc.xsc_pack.as_ptr(),
                        meta_stride,
                        ptrs_a.as_ptr(),
                        0,
                        rows_a,
                        b_len,
                    );
                    avx512_dot::dispatch_prepacked_amx_g128_wide(
                        layer_b,
                        sc.xt_pack.as_ptr(),
                        b_panel_stride,
                        sc.dummy_t1.as_ptr(),
                        padded_cols,
                        sc.xsum_pack.as_ptr(),
                        sc.xsc_pack.as_ptr(),
                        meta_stride,
                        ptrs_b.as_ptr(),
                        0,
                        rows_b,
                        b_len,
                    );
                }
                off += b_len;
            }
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot()
        && uses_q8_rht64_xside(layer_a)
        && uses_q8_rht64_xside(layer_b)
        && !layer_a.r4_interleaved
        && !layer_b.r4_interleaved
        && (2..=5).contains(&layer_a.mat.k_bits)
        && (2..=5).contains(&layer_b.mat.k_bits)
        && !x_rht_all.is_empty()
    {
        let cols = layer_a.mat.chunks * 4;
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer_a.num_groups;
        let rows_a = layer_a.mat.rows;
        let rows_b = layer_b.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let max_rows = rows_a.max(rows_b);
            let mut tok_sc = vec![0.0f32; ng];
            let mut off = 0usize;
            while off < batch {
                let b_len = (batch - off).min(8);
                if sc.xt_pack.len() < 8 * padded_cols {
                    sc.xt_pack.resize(8 * padded_cols, 0);
                }
                if sc.dummy_t1.len() < 8 * padded_cols {
                    sc.dummy_t1.resize(8 * padded_cols, 0);
                }
                if sc.xsc_pack.len() < ng * 8 {
                    sc.xsc_pack.resize(ng * 8, 0.0);
                }
                for k in 0..b_len {
                    let tk = tok_indices[off + k];
                    let src_rht = &x_rht_all[tk * cols..(tk + 1) * cols];
                    let dst0 = &mut sc.xt_pack[k * padded_cols..(k + 1) * padded_cols];
                    let dst1 = &mut sc.dummy_t1[k * padded_cols..(k + 1) * padded_cols];
                    if padded_cols > cols {
                        dst0[cols..padded_cols].fill(0);
                        dst1[cols..padded_cols].fill(0);
                    }
                    quantize_groups_q8_rht64_into(src_rht, ng, 128, qmax as f32, dst0, dst1, &mut tok_sc);
                    for g in 0..ng {
                        sc.xsc_pack[g * 8 + k] = tok_sc[g];
                    }
                }
                if b_len < 8 {
                    sc.xt_pack[b_len * padded_cols..8 * padded_cols].fill(0);
                    sc.dummy_t1[b_len * padded_cols..8 * padded_cols].fill(0);
                    for g in 0..ng {
                        for k in b_len..8 {
                            sc.xsc_pack[g * 8 + k] = 0.0;
                        }
                    }
                }
                if sc.interleaved.len() < max_rows * b_len {
                    sc.interleaved.resize(max_rows * b_len, 0.0);
                }
                unsafe {
                    let slice_a = &mut sc.interleaved[..rows_a * b_len];
                    avx512_dot::dispatch_prepacked_avx512_vnni_matmat8_xside(
                        layer_a,
                        sc.xt_pack.as_ptr(),
                        sc.dummy_t1.as_ptr(),
                        padded_cols,
                        sc.xsc_pack.as_ptr(),
                        slice_a,
                        0,
                        rows_a,
                        b_len,
                    );
                    for r in 0..rows_a {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_a[off + k][r] = slice_a[base + k];
                        }
                    }
                    let slice_b = &mut sc.interleaved[..rows_b * b_len];
                    avx512_dot::dispatch_prepacked_avx512_vnni_matmat8_xside(
                        layer_b,
                        sc.xt_pack.as_ptr(),
                        sc.dummy_t1.as_ptr(),
                        padded_cols,
                        sc.xsc_pack.as_ptr(),
                        slice_b,
                        0,
                        rows_b,
                        b_len,
                    );
                    for r in 0..rows_b {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_b[off + k][r] = slice_b[base + k];
                        }
                    }
                }
                off += b_len;
            }
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot()
        && !layer_a.r4_interleaved
        && !layer_b.r4_interleaved
        && (2..=5).contains(&layer_a.mat.k_bits)
        && (2..=5).contains(&layer_b.mat.k_bits)
        && !x_xt0_all.is_empty()
        && (layer_a.group_chunks == 32 || layer_a.group_chunks == 8)
        && layer_a.group_chunks == layer_b.group_chunks
    {
        let _ = (x_rht_all, qmax);
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer_a.num_groups;
        let is_g32 = layer_a.group_chunks == 8;
        let rows_a = layer_a.mat.rows;
        let rows_b = layer_b.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let max_rows = rows_a.max(rows_b);
            let mut off = 0usize;
            while off < batch {
                let b_len = (batch - off).min(16);
                let w = if b_len <= 4 { 4usize } else if b_len <= 8 { 8usize } else { 16usize };
                if sc.xt_pack.len() < w * padded_cols {
                    sc.xt_pack.resize(w * padded_cols, 0);
                }
                if sc.xsum_pack.len() < ng * w {
                    sc.xsum_pack.resize(ng * w, 0);
                }
                if sc.xsc_pack.len() < ng * w {
                    sc.xsc_pack.resize(ng * w, 0.0);
                }
                if sc.xsum[0].len() < ng {
                    sc.xsum[0].resize(ng, 0);
                }
                for k in 0..b_len {
                    let tk = tok_indices[off + k];
                    let src_xt = &x_xt0_all[tk * padded_cols..(tk + 1) * padded_cols];
                    sc.xt_pack[k * padded_cols..(k + 1) * padded_cols].copy_from_slice(src_xt);
                    let src_sc = &x_xsc_all[tk * ng..(tk + 1) * ng];
                    unsafe {
                        avx512_dot::compute_group_sums_avx512(
                            src_xt,
                            ng,
                            is_g32,
                            &mut sc.xsum[0][..ng],
                        );
                        for g in 0..ng {
                            *sc.xsum_pack.get_unchecked_mut(g * w + k) = (*sc.xsum[0].get_unchecked(g)) << 6;
                            *sc.xsc_pack.get_unchecked_mut(g * w + k) = *src_sc.get_unchecked(g);
                        }
                    }
                }
                if b_len < w {
                    sc.xt_pack[b_len * padded_cols..w * padded_cols].fill(0);
                    for g in 0..ng {
                        for k in b_len..w {
                            sc.xsum_pack[g * w + k] = 0;
                            sc.xsc_pack[g * w + k] = 0.0;
                        }
                    }
                }
                if sc.interleaved.len() < max_rows * b_len {
                    sc.interleaved.resize(max_rows * b_len, 0.0);
                }
                unsafe {
                    let xt_ptr = sc.xt_pack.as_ptr();
                    let xsum_ptr = sc.xsum_pack.as_ptr();
                    let xsc_ptr = sc.xsc_pack.as_ptr();
                    let slice_a = &mut sc.interleaved[..rows_a * b_len];
                    avx512_dot::dispatch_prepacked_avx512_vnni_matmat16(
                        layer_a,
                        xt_ptr,
                        padded_cols,
                        xsum_ptr,
                        xsc_ptr,
                        slice_a,
                        0,
                        rows_a,
                        b_len,
                    );
                    for r in 0..rows_a {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_a[off + k][r] = slice_a[base + k];
                        }
                    }
                    let slice_b = &mut sc.interleaved[..rows_b * b_len];
                    avx512_dot::dispatch_prepacked_avx512_vnni_matmat16(
                        layer_b,
                        xt_ptr,
                        padded_cols,
                        xsum_ptr,
                        xsc_ptr,
                        slice_b,
                        0,
                        rows_b,
                        b_len,
                    );
                    for r in 0..rows_b {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_b[off + k][r] = slice_b[base + k];
                        }
                    }
                }
                off += b_len;
            }
        });
        return;
    }

    let _ = (x_xt0_all, x_xsc_all, qmax);
    let cols = layer_a.mat.chunks * 4;
    EXPERT_FP32_SCRATCH.with(|cell| {
        let mut sc_g = cell.borrow_mut();
        let sc = &mut *sc_g;
        sc.x_mat.resize(batch * cols, 0.0);
        for (k, &tk) in tok_indices.iter().enumerate() {
            sc.x_mat[k * cols..(k + 1) * cols].copy_from_slice(&x_rht_all[tk * cols..(tk + 1) * cols]);
        }
        run_fp32_tiled_st_on_rht(layer_a, &sc.x_mat, batch, out_a, &mut sc.w_f32, &mut sc.y_mat);
        run_fp32_tiled_st_on_rht(layer_b, &sc.x_mat, batch, out_b, &mut sc.w_f32, &mut sc.y_mat);
    });
}

/// Zero-allocation single-threaded MoE expert projection (`down_proj` or arbitrary `HTwistGroupedDotMatrix`)
/// across all `batch` tokens routed to one expert!
///
/// - On AArch64 with `dotprod`: runs 8-token `matmat8_sdot` (`batch >= 2`) or `matvec` (`batch == 1`).
/// - On x86_64 (AVX2+FMA / AVX-512F) and non-dotprod CPUs: runs L2-tiled AVX2 unpack + single-threaded
///   `sgemm_nt_strided_st` across ALL `batch` tokens in ONE weight pass (`batch >= 2`), or `matvec` (`batch == 1`).
pub fn matmat_htwist_dot_grouped_expert_st(
    layer: &HTwistGroupedDotMatrix,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
    qmax: i32,
) {
    let batch = x_batch.len();
    debug_assert_eq!(out_batch.len(), batch);
    if batch == 0 {
        return;
    }
    if batch == 1 {
        matvec_htwist_dot_grouped_par(layer, x_batch[0], out_batch[0], qmax, 1);
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("i8mm")
        && (2..=5).contains(&layer.mat.k_bits)
        && (layer.group_chunks == 32 || layer.group_chunks == 8)
    {
        let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer.num_groups;
        let rows = layer.mat.rows;
        let pair_stride = padded_cols * 2;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let mut t0 = 0usize;
            while t0 < batch {
                let b_len = (batch - t0).min(16);
                let w = if b_len <= 4 { 4usize } else if b_len <= 8 { 8usize } else { 16usize };
                let p_cnt = w / 2;
                for k in 0..b_len {
                    quantize_activation_grouped(
                        layer,
                        x_batch[t0 + k],
                        qmax,
                        &mut sc.x_work,
                        &mut sc.xt0[k],
                        &mut sc.xt1[0],
                        &mut sc.xsc[k],
                    );
                }
                if sc.xt_pack.len() < p_cnt * pair_stride {
                    sc.xt_pack.resize(p_cnt * pair_stride, 0);
                }
                if sc.xsc_pack.len() < ng * w {
                    sc.xsc_pack.resize(ng * w, 0.0);
                }
                if sc.dummy_t1.len() < padded_cols {
                    sc.dummy_t1.resize(padded_cols, 0);
                }
                let zero_ptr = sc.dummy_t1.as_ptr();
                for lp in 0..p_cnt {
                    let k0 = lp * 2;
                    let k1 = k0 + 1;
                    let x0_ptr = if k0 < b_len { sc.xt0[k0].as_ptr() } else { zero_ptr };
                    let x1_ptr = if k1 < b_len { sc.xt0[k1].as_ptr() } else { zero_ptr };
                    unsafe {
                        neon_dot::pack_x_i8mm_pair(
                            x0_ptr,
                            x1_ptr,
                            padded_cols,
                            sc.xt_pack.as_mut_ptr().add(lp * pair_stride),
                        );
                    }
                }
                for g in 0..ng {
                    for k in 0..b_len {
                        unsafe { *sc.xsc_pack.get_unchecked_mut(g * w + k) = *sc.xsc[k].get_unchecked(g); }
                    }
                    for k in b_len..w {
                        sc.xsc_pack[g * w + k] = 0.0;
                    }
                }
                if sc.interleaved.len() < rows * b_len {
                    sc.interleaved.resize(rows * b_len, 0.0);
                }
                let slice = &mut sc.interleaved[..rows * b_len];
                unsafe {
                    neon_dot::dispatch_prepacked_i8mm_matmat16(
                        layer,
                        sc.xt_pack.as_ptr(),
                        pair_stride,
                        sc.xsc_pack.as_ptr(),
                        slice,
                        0,
                        rows,
                        b_len,
                    );
                }
                for r in 0..rows {
                    let base = r * b_len;
                    for k in 0..b_len {
                        out_batch[t0 + k][r] = slice[base + k];
                    }
                }
                t0 += b_len;
            }
        });
        return;
    }

    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod")
        && (layer.group_chunks == 32 || layer.group_chunks == 8)
    {
        let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer.num_groups;
        let rows = layer.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let mut t0 = 0usize;
            while t0 < batch {
                let b_len = (batch - t0).min(8);
                for k in 0..b_len {
                    quantize_activation_grouped(
                        layer,
                        x_batch[t0 + k],
                        qmax,
                        &mut sc.x_work,
                        &mut sc.xt0[k],
                        &mut sc.xt1[0],
                        &mut sc.xsc[k],
                    );
                }
                let mut xt0_refs: [&[i8]; 8] = [&[]; 8];
                let mut xsc_refs: [&[f32]; 8] = [&[]; 8];
                for k in 0..b_len {
                    xt0_refs[k] = &sc.xt0[k][..padded_cols];
                    xsc_refs[k] = &sc.xsc[k][..ng];
                }
                if sc.interleaved.len() < rows * b_len {
                    sc.interleaved.resize(rows * b_len, 0.0);
                }
                let slice = &mut sc.interleaved[..rows * b_len];
                unsafe {
                    neon_dot::dispatch_grouped_matmat8_sdot(
                        layer,
                        &xt0_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice,
                        0,
                        rows,
                        b_len,
                    );
                }
                for r in 0..rows {
                    let base = r * b_len;
                    for k in 0..b_len {
                        out_batch[t0 + k][r] = slice[base + k];
                    }
                }
                t0 += b_len;
            }
        });
        return;
    }

    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if has_amx_int8_htwist_dot() && !uses_q8_rht64_xside(layer) && !layer.r4_interleaved && (2..=5).contains(&layer.mat.k_bits) && batch >= 6 && layer.group_chunks == 32 {
        let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer.num_groups;
        let rows = layer.mat.rows;
        let b_panel_stride = padded_cols * 16;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let mut t0 = 0usize;
            while t0 < batch {
                let b_len = (batch - t0).min(256);
                let n_h = (b_len + 15) >> 4;
                let meta_stride = ng * 16;
                if sc.xt_pack.len() < n_h * b_panel_stride {
                    sc.xt_pack.resize(n_h * b_panel_stride, 0);
                }
                if sc.xsum_pack.len() < n_h * meta_stride {
                    sc.xsum_pack.resize(n_h * meta_stride, 0);
                }
                if sc.xsc_pack.len() < n_h * meta_stride {
                    sc.xsc_pack.resize(n_h * meta_stride, 0.0);
                }
                if sc.xsum[0].len() < ng {
                    sc.xsum[0].resize(ng, 0);
                }
                if sc.dummy_t1.len() < b_len * padded_cols {
                    sc.dummy_t1.resize(b_len * padded_cols, 0);
                }
                for h_idx in 0..n_h {
                    let h_off = h_idx * 16;
                    let h_len = (b_len - h_off).min(16);
                    let b_ptr = unsafe { sc.xt_pack.as_mut_ptr().add(h_idx * b_panel_stride) };
                    let meta_base = h_idx * meta_stride;
                    for lane in 0..h_len {
                        quantize_activation_grouped(
                            layer,
                            x_batch[t0 + h_off + lane],
                            qmax,
                            &mut sc.x_work,
                            &mut sc.xt0[0],
                            &mut sc.xt1[0],
                            &mut sc.xsc[0],
                        );
                        sc.dummy_t1[(h_off + lane) * padded_cols..(h_off + lane + 1) * padded_cols]
                            .copy_from_slice(&sc.xt0[0][..padded_cols]);
                        unsafe {
                            avx512_dot::compute_group_sums_avx512(&sc.xt0[0][..padded_cols], ng, false, &mut sc.xsum[0][..ng]);
                            for g in 0..ng {
                                *sc.xsum_pack.get_unchecked_mut(meta_base + g * 16 + lane) = (*sc.xsum[0].get_unchecked(g)) << 6;
                                *sc.xsc_pack.get_unchecked_mut(meta_base + g * 16 + lane) = *sc.xsc[0].get_unchecked(g);
                            }
                        }
                    }
                    unsafe {
                        avx512_dot::pack_panel_to_amx_b16_avx512(
                            sc.dummy_t1.as_ptr().add(h_off * padded_cols),
                            padded_cols,
                            h_len,
                            b_ptr,
                        );
                    }
                    if h_len < 16 {
                        for g in 0..ng {
                            for lane in h_len..16 {
                                sc.xsum_pack[meta_base + g * 16 + lane] = 0;
                                sc.xsc_pack[meta_base + g * 16 + lane] = 0.0;
                            }
                        }
                    }
                }
                let mut ptrs = [std::ptr::null_mut::<f32>(); 256];
                for k in 0..b_len {
                    ptrs[k] = out_batch[t0 + k].as_mut_ptr();
                }
                unsafe {
                    avx512_dot::dispatch_prepacked_amx_g128_wide(
                        layer,
                        sc.xt_pack.as_ptr(),
                        b_panel_stride,
                        sc.dummy_t1.as_ptr(),
                        padded_cols,
                        sc.xsum_pack.as_ptr(),
                        sc.xsc_pack.as_ptr(),
                        meta_stride,
                        ptrs.as_ptr(),
                        0,
                        rows,
                        b_len,
                    );
                }
                t0 += b_len;
            }
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot()
        && uses_q8_rht64_xside(layer)
        && !layer.r4_interleaved
        && (2..=5).contains(&layer.mat.k_bits)
    {
        let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer.num_groups;
        let rows = layer.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let mut t0 = 0usize;
            while t0 < batch {
                let b_len = (batch - t0).min(8);
                if sc.xt_pack.len() < 8 * padded_cols {
                    sc.xt_pack.resize(8 * padded_cols, 0);
                }
                if sc.dummy_t1.len() < 8 * padded_cols {
                    sc.dummy_t1.resize(8 * padded_cols, 0);
                }
                if sc.xsc_pack.len() < ng * 8 {
                    sc.xsc_pack.resize(ng * 8, 0.0);
                }
                for k in 0..b_len {
                    quantize_activation_grouped(
                        layer,
                        x_batch[t0 + k],
                        qmax,
                        &mut sc.x_work,
                        &mut sc.xt0[0],
                        &mut sc.xt1[0],
                        &mut sc.xsc[0],
                    );
                    sc.xt_pack[k * padded_cols..(k + 1) * padded_cols]
                        .copy_from_slice(&sc.xt0[0][..padded_cols]);
                    sc.dummy_t1[k * padded_cols..(k + 1) * padded_cols]
                        .copy_from_slice(&sc.xt1[0][..padded_cols]);
                    for g in 0..ng {
                        sc.xsc_pack[g * 8 + k] = sc.xsc[0][g];
                    }
                }
                if b_len < 8 {
                    sc.xt_pack[b_len * padded_cols..8 * padded_cols].fill(0);
                    sc.dummy_t1[b_len * padded_cols..8 * padded_cols].fill(0);
                    for g in 0..ng {
                        for k in b_len..8 {
                            sc.xsc_pack[g * 8 + k] = 0.0;
                        }
                    }
                }
                if sc.interleaved.len() < rows * b_len {
                    sc.interleaved.resize(rows * b_len, 0.0);
                }
                let slice = &mut sc.interleaved[..rows * b_len];
                unsafe {
                    avx512_dot::dispatch_prepacked_avx512_vnni_matmat8_xside(
                        layer,
                        sc.xt_pack.as_ptr(),
                        sc.dummy_t1.as_ptr(),
                        padded_cols,
                        sc.xsc_pack.as_ptr(),
                        slice,
                        0,
                        rows,
                        b_len,
                    );
                }
                for r in 0..rows {
                    let base = r * b_len;
                    for k in 0..b_len {
                        out_batch[t0 + k][r] = slice[base + k];
                    }
                }
                t0 += b_len;
            }
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot() && !layer.r4_interleaved && (2..=5).contains(&layer.mat.k_bits) && (layer.group_chunks == 32 || layer.group_chunks == 8) {
        let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer.num_groups;
        let is_g32 = layer.group_chunks == 8;
        let rows = layer.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let mut t0 = 0usize;
            while t0 < batch {
                let b_len = (batch - t0).min(16);
                for k in 0..b_len {
                    quantize_activation_grouped(
                        layer,
                        x_batch[t0 + k],
                        qmax,
                        &mut sc.x_work,
                        &mut sc.xt0[k],
                        &mut sc.xt1[0],
                        &mut sc.xsc[k],
                    );
                    if sc.xsum[k].len() < ng {
                        sc.xsum[k].resize(ng, 0);
                    }
                    unsafe {
                        avx512_dot::compute_group_sums_avx512(
                            &sc.xt0[k][..padded_cols],
                            ng,
                            is_g32,
                            &mut sc.xsum[k][..ng],
                        );
                    }
                }
                let mut xt0_refs: [&[i8]; 16] = [&[]; 16];
                let mut xsum_refs: [&[i32]; 16] = [&[]; 16];
                let mut xsc_refs: [&[f32]; 16] = [&[]; 16];
                for k in 0..b_len {
                    xt0_refs[k] = &sc.xt0[k][..padded_cols];
                    xsum_refs[k] = &sc.xsum[k][..ng];
                    xsc_refs[k] = &sc.xsc[k][..ng];
                }
                if sc.interleaved.len() < rows * b_len {
                    sc.interleaved.resize(rows * b_len, 0.0);
                }
                let slice = &mut sc.interleaved[..rows * b_len];
                unsafe {
                    avx512_dot::dispatch_grouped_avx512_vnni_matmat16(
                        layer,
                        &xt0_refs[..b_len],
                        &xsum_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice,
                        0,
                        rows,
                        b_len,
                    );
                }
                for r in 0..rows {
                    let base = r * b_len;
                    for k in 0..b_len {
                        out_batch[t0 + k][r] = slice[base + k];
                    }
                }
                t0 += b_len;
            }
        });
        return;
    }

    let cols = layer.mat.chunks * 4;
    EXPERT_FP32_SCRATCH.with(|cell| {
        let mut sc_g = cell.borrow_mut();
        let sc = &mut *sc_g;
        sc.x_mat.resize(batch * cols, 0.0);
        for t in 0..batch {
            sc.x_mat[t * cols..(t + 1) * cols].copy_from_slice(x_batch[t]);
        }
        if let Some(signs) = layer.rht_signs.as_ref() {
            let rht_bs = layer.rht_block_size;
            for t in 0..batch {
                apply_rht_forward_f32(&mut sc.x_mat[t * cols..(t + 1) * cols], signs, rht_bs);
            }
        }
        run_fp32_tiled_st_on_rht(layer, &sc.x_mat, batch, out_batch, &mut sc.w_f32, &mut sc.y_mat);
    });
}

#[derive(Default)]
struct Matmat8Scratch {
    x_work: Vec<f32>,
    #[allow(dead_code)]
    dummy_t1: Vec<i8>,
    xt0: [Vec<i8>; 16],
    #[allow(dead_code)]
    xt1: [Vec<i8>; 4],
    xsc: [Vec<f32>; 16],
    #[allow(dead_code)]
    xsum: [Vec<i32>; 16],
    #[allow(dead_code)]
    xt_pack: Vec<i8>,
    #[allow(dead_code)]
    xsum_pack: Vec<i32>,
    #[allow(dead_code)]
    xsc_pack: Vec<f32>,
    interleaved: Vec<f32>,
}

thread_local! {
    static MATMAT8_SCRATCH: RefCell<Matmat8Scratch> = RefCell::new(Matmat8Scratch::default());
}

#[derive(Default)]
struct MultiInt8Scratch {
    #[allow(dead_code)]
    x_rht: Vec<f32>,
    x_xt0: Vec<i8>,
    #[allow(dead_code)]
    x_xt1: Vec<i8>,
    #[allow(dead_code)]
    x_xp: Vec<i8>,
    x_xsc: Vec<f32>,
    #[allow(dead_code)]
    x_xsum: Vec<i32>,
}

thread_local! {
    static MULTI_INT8_SCRATCH: RefCell<MultiInt8Scratch> = RefCell::new(MultiInt8Scratch::default());
}

/// Zero-allocation single-threaded fused pair `matmat` (`gate` + `up` sharing ONE RHT + ONE
/// activation preparation across up to 8 tokens), designed for expert-parallel MoE prefill!
pub fn matmat4_htwist_dot_grouped_pair_st(
    layer_a: &HTwistGroupedDotMatrix,
    layer_b: &HTwistGroupedDotMatrix,
    x_batch: &[&[f32]],
    out_a: &mut [&mut [f32]],
    out_b: &mut [&mut [f32]],
    qmax: i32,
) {
    let batch = x_batch.len();
    if batch == 0 {
        return;
    }
    if batch == 1 {
        matvec_htwist_dot_grouped_multi_par(
            &[layer_a, layer_b],
            x_batch[0],
            &mut [out_a[0], out_b[0]],
            qmax,
            1,
        );
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod")
        && (layer_a.group_chunks == 32 || layer_a.group_chunks == 8)
        && layer_a.group_chunks == layer_b.group_chunks
        && layer_a.rht_signs == layer_b.rht_signs
        && layer_a.rht_block_size == layer_b.rht_block_size
    {
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer_a.num_groups;
        let rows_a = layer_a.mat.rows;
        let rows_b = layer_b.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let max_rows = rows_a.max(rows_b);
            let mut off = 0usize;
            while off < batch {
                let b_len = (batch - off).min(8);
                for k in 0..b_len {
                    quantize_activation_grouped(
                        layer_a,
                        x_batch[off + k],
                        qmax,
                        &mut sc.x_work,
                        &mut sc.xt0[k],
                        &mut sc.xt1[0],
                        &mut sc.xsc[k],
                    );
                }
                let mut xt0_refs: [&[i8]; 8] = [&[]; 8];
                let mut xsc_refs: [&[f32]; 8] = [&[]; 8];
                for k in 0..b_len {
                    xt0_refs[k] = &sc.xt0[k][..padded_cols];
                    xsc_refs[k] = &sc.xsc[k][..ng];
                }
                if sc.interleaved.len() < max_rows * b_len {
                    sc.interleaved.resize(max_rows * b_len, 0.0);
                }
                unsafe {
                    let slice_a = &mut sc.interleaved[..rows_a * b_len];
                    neon_dot::dispatch_grouped_matmat8_sdot(
                        layer_a,
                        &xt0_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice_a,
                        0,
                        rows_a,
                        b_len,
                    );
                    for r in 0..rows_a {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_a[off + k][r] = slice_a[base + k];
                        }
                    }
                    let slice_b = &mut sc.interleaved[..rows_b * b_len];
                    neon_dot::dispatch_grouped_matmat8_sdot(
                        layer_b,
                        &xt0_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice_b,
                        0,
                        rows_b,
                        b_len,
                    );
                    for r in 0..rows_b {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_b[off + k][r] = slice_b[base + k];
                        }
                    }
                }
                off += b_len;
            }
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot()
        && uses_q8_rht64_xside(layer_a)
        && uses_q8_rht64_xside(layer_b)
        && !layer_a.r4_interleaved
        && !layer_b.r4_interleaved
        && (2..=5).contains(&layer_a.mat.k_bits)
        && (2..=5).contains(&layer_b.mat.k_bits)
        && layer_a.rht_signs == layer_b.rht_signs
        && layer_a.rht_block_size == layer_b.rht_block_size
    {
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer_a.num_groups;
        let rows_a = layer_a.mat.rows;
        let rows_b = layer_b.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let max_rows = rows_a.max(rows_b);
            let mut off = 0usize;
            while off < batch {
                let b_len = (batch - off).min(8);
                if sc.xt_pack.len() < 8 * padded_cols {
                    sc.xt_pack.resize(8 * padded_cols, 0);
                }
                if sc.dummy_t1.len() < 8 * padded_cols {
                    sc.dummy_t1.resize(8 * padded_cols, 0);
                }
                if sc.xsc_pack.len() < ng * 8 {
                    sc.xsc_pack.resize(ng * 8, 0.0);
                }
                for k in 0..b_len {
                    quantize_activation_grouped(
                        layer_a,
                        x_batch[off + k],
                        qmax,
                        &mut sc.x_work,
                        &mut sc.xt0[0],
                        &mut sc.xt1[0],
                        &mut sc.xsc[0],
                    );
                    sc.xt_pack[k * padded_cols..(k + 1) * padded_cols]
                        .copy_from_slice(&sc.xt0[0][..padded_cols]);
                    sc.dummy_t1[k * padded_cols..(k + 1) * padded_cols]
                        .copy_from_slice(&sc.xt1[0][..padded_cols]);
                    for g in 0..ng {
                        sc.xsc_pack[g * 8 + k] = sc.xsc[0][g];
                    }
                }
                if b_len < 8 {
                    sc.xt_pack[b_len * padded_cols..8 * padded_cols].fill(0);
                    sc.dummy_t1[b_len * padded_cols..8 * padded_cols].fill(0);
                    for g in 0..ng {
                        for k in b_len..8 {
                            sc.xsc_pack[g * 8 + k] = 0.0;
                        }
                    }
                }
                if sc.interleaved.len() < max_rows * b_len {
                    sc.interleaved.resize(max_rows * b_len, 0.0);
                }
                unsafe {
                    let slice_a = &mut sc.interleaved[..rows_a * b_len];
                    avx512_dot::dispatch_prepacked_avx512_vnni_matmat8_xside(
                        layer_a,
                        sc.xt_pack.as_ptr(),
                        sc.dummy_t1.as_ptr(),
                        padded_cols,
                        sc.xsc_pack.as_ptr(),
                        slice_a,
                        0,
                        rows_a,
                        b_len,
                    );
                    for r in 0..rows_a {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_a[off + k][r] = slice_a[base + k];
                        }
                    }
                    let slice_b = &mut sc.interleaved[..rows_b * b_len];
                    avx512_dot::dispatch_prepacked_avx512_vnni_matmat8_xside(
                        layer_b,
                        sc.xt_pack.as_ptr(),
                        sc.dummy_t1.as_ptr(),
                        padded_cols,
                        sc.xsc_pack.as_ptr(),
                        slice_b,
                        0,
                        rows_b,
                        b_len,
                    );
                    for r in 0..rows_b {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_b[off + k][r] = slice_b[base + k];
                        }
                    }
                }
                off += b_len;
            }
        });
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot()
        && !layer_a.r4_interleaved
        && !layer_b.r4_interleaved
        && (2..=5).contains(&layer_a.mat.k_bits)
        && (2..=5).contains(&layer_b.mat.k_bits)
        && (layer_a.group_chunks == 32 || layer_a.group_chunks == 8)
        && layer_a.group_chunks == layer_b.group_chunks
        && layer_a.rht_signs == layer_b.rht_signs
        && layer_a.rht_block_size == layer_b.rht_block_size
    {
        let padded_cols = layer_a.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer_a.num_groups;
        let is_g32 = layer_a.group_chunks == 8;
        let rows_a = layer_a.mat.rows;
        let rows_b = layer_b.mat.rows;
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let max_rows = rows_a.max(rows_b);
            let mut off = 0usize;
            while off < batch {
                let b_len = (batch - off).min(16);
                for k in 0..b_len {
                    quantize_activation_grouped(
                        layer_a,
                        x_batch[off + k],
                        qmax,
                        &mut sc.x_work,
                        &mut sc.xt0[k],
                        &mut sc.xt1[0],
                        &mut sc.xsc[k],
                    );
                    if sc.xsum[k].len() < ng {
                        sc.xsum[k].resize(ng, 0);
                    }
                    unsafe {
                        avx512_dot::compute_group_sums_avx512(
                            &sc.xt0[k][..padded_cols],
                            ng,
                            is_g32,
                            &mut sc.xsum[k][..ng],
                        );
                    }
                }
                let mut xt0_refs: [&[i8]; 16] = [&[]; 16];
                let mut xsum_refs: [&[i32]; 16] = [&[]; 16];
                let mut xsc_refs: [&[f32]; 16] = [&[]; 16];
                for k in 0..b_len {
                    xt0_refs[k] = &sc.xt0[k][..padded_cols];
                    xsum_refs[k] = &sc.xsum[k][..ng];
                    xsc_refs[k] = &sc.xsc[k][..ng];
                }
                if sc.interleaved.len() < max_rows * b_len {
                    sc.interleaved.resize(max_rows * b_len, 0.0);
                }
                unsafe {
                    let slice_a = &mut sc.interleaved[..rows_a * b_len];
                    avx512_dot::dispatch_grouped_avx512_vnni_matmat16(
                        layer_a,
                        &xt0_refs[..b_len],
                        &xsum_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice_a,
                        0,
                        rows_a,
                        b_len,
                    );
                    for r in 0..rows_a {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_a[off + k][r] = slice_a[base + k];
                        }
                    }
                    let slice_b = &mut sc.interleaved[..rows_b * b_len];
                    avx512_dot::dispatch_grouped_avx512_vnni_matmat16(
                        layer_b,
                        &xt0_refs[..b_len],
                        &xsum_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice_b,
                        0,
                        rows_b,
                        b_len,
                    );
                    for r in 0..rows_b {
                        let base = r * b_len;
                        for k in 0..b_len {
                            out_b[off + k][r] = slice_b[base + k];
                        }
                    }
                }
                off += b_len;
            }
        });
        return;
    }

    if layer_a.mat.chunks == layer_b.mat.chunks
        && layer_a.rht_signs == layer_b.rht_signs
        && layer_a.rht_block_size == layer_b.rht_block_size
        && crate::amx::simd_gemm_available()
    {
        let cols = layer_a.mat.chunks * 4;
        EXPERT_FP32_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            sc.x_mat.resize(batch * cols, 0.0);
            for t in 0..batch {
                sc.x_mat[t * cols..(t + 1) * cols].copy_from_slice(x_batch[t]);
            }
            if let Some(signs) = layer_a.rht_signs.as_ref() {
                let rht_bs = layer_a.rht_block_size;
                for t in 0..batch {
                    apply_rht_forward_f32(&mut sc.x_mat[t * cols..(t + 1) * cols], signs, rht_bs);
                }
            }
            run_fp32_tiled_st_on_rht(layer_a, &sc.x_mat, batch, out_a, &mut sc.w_f32, &mut sc.y_mat);
            run_fp32_tiled_st_on_rht(layer_b, &sc.x_mat, batch, out_b, &mut sc.w_f32, &mut sc.y_mat);
        });
        return;
    }

    matmat_htwist_dot_grouped_par(layer_a, x_batch, out_a, qmax, 1);
    matmat_htwist_dot_grouped_par(layer_b, x_batch, out_b, qmax, 1);
}

/// Architecture-optimal multi-projection batched `matmat` sharing ONE RHT + quantization pass
/// across `[Q, K, V]` or `[Gate, Up]` projections consuming the same `x_batch`:
/// - **macOS Apple Silicon**: hardware AMX `cblas_sgemm` (`matmat_htwist_dot_grouped_multi_amx_par`) when `batch >= 8`
/// - **Linux x86_64 AVX-512 VNNI**: cache-blocked 64-row × 16-token `vpdpbusd` (`matmat16`, zero FP32 unpack!)
/// - **Linux AArch64 `dotprod` (Graviton3/4)**: cache-blocked 64-row × 8-token NEON `sdot` (`matmat8`, zero FP32 unpack!)
/// - **Fallback (AVX2-only / other)**: `matmat_htwist_dot_grouped_multi_amx_par` when `batch >= 8`, else per-layer `matmat`.
pub fn matmat_htwist_dot_grouped_multi_par(
    layers: &[&HTwistGroupedDotMatrix],
    x_batch: &[&[f32]],
    out_batches: &mut [&mut [&mut [f32]]],
    qmax: i32,
    num_threads: usize,
) {
    let batch = x_batch.len();
    assert_eq!(layers.len(), out_batches.len());
    if layers.is_empty() || batch == 0 {
        return;
    }
    if batch == 1 {
        let mut single_outs: Vec<&mut [f32]> = out_batches
            .iter_mut()
            .map(|b| &mut *b[0])
            .collect();
        matvec_htwist_dot_grouped_multi_par(layers, x_batch[0], &mut single_outs, qmax, num_threads);
        return;
    }

    let first = layers[0];
    let compatible = layers.iter().skip(1).all(|l| {
        l.mat.chunks == first.mat.chunks
            && l.group_chunks == first.group_chunks
            && l.rht_block_size == first.rht_block_size
            && l.rht_signs == first.rht_signs
    });
    if !compatible {
        for i in 0..layers.len() {
            matmat_htwist_dot_grouped_par(layers[i], x_batch, out_batches[i], qmax, num_threads);
        }
        return;
    }

    // On macOS (Apple Silicon hardware AMX), AMX cblas_sgemm wins for batch >= 8.
    if crate::amx::apple_amx_available() && batch >= 8 {
        matmat_htwist_dot_grouped_multi_amx_par(layers, x_batch, out_batches, num_threads);
        return;
    }

    let total_rows: usize = layers.iter().map(|l| l.mat.rows).sum();
    let cols_first = first.mat.chunks * 4;
    let eff_threads = crate::pool::prefill_effective_threads(num_threads, total_rows, batch, cols_first);

    // On Linux x86_64 with Intel AMX-INT8 (`tdpbusd`, Granite Rapids / Emerald Rapids / Sapphire Rapids):
    // FUSED 1-barrier RHT + AVX-512 i8 Quant + GroupSum(<<6) + AMX B-panel scatter,
    // followed by 1-barrier 64-row × 32-token AMX-INT8 `tdpbusd` GEMM (1,024 MACs/cycle/core)!
    #[cfg(all(target_arch = "x86_64", target_os = "linux"))]
    if has_amx_int8_htwist_dot()
        && !uses_q8_rht64_xside(first)
        && first.group_chunks == 32
        && batch >= 6
        && layers.iter().all(|l| !l.r4_interleaved && (2..=5).contains(&l.mat.k_bits))
    {
        let cols = first.mat.chunks * 4;
        let padded_cols = first.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = first.num_groups;
        let group_elems = first.group_chunks * 4;
        let n_threads = eff_threads;
        let n_halves = (batch + 15) / 16;
        let padded_batch = n_halves * 16;
        let b_panel_stride = padded_cols * 16;
        let meta_stride = ng * 16;

        MULTI_INT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            if sc.x_xt0.len() < padded_batch * padded_cols {
                sc.x_xt0.resize(padded_batch * padded_cols, 0);
            }
            if sc.x_xp.len() < n_halves * b_panel_stride {
                sc.x_xp.resize(n_halves * b_panel_stride, 0);
            }
            if sc.x_xsum.len() < n_halves * meta_stride {
                sc.x_xsum.resize(n_halves * meta_stride, 0);
            }
            if sc.x_xsc.len() < n_halves * meta_stride {
                sc.x_xsc.resize(n_halves * meta_stride, 0.0);
            }
            let last_hi = n_halves - 1;
            let last_b = batch - last_hi * 16;
            if last_b < 16 {
                sc.x_xt0[batch * padded_cols..padded_batch * padded_cols].fill(0);
            }

            let xt0_addr = sc.x_xt0.as_mut_ptr() as usize;
            let xp_addr = sc.x_xp.as_mut_ptr() as usize;
            let xsum_addr = sc.x_xsum.as_mut_ptr() as usize;
            let xsc_addr = sc.x_xsc.as_mut_ptr() as usize;
            let signs_opt = first.rht_signs.as_deref();
            let rht_bs = first.rht_block_size;

            // Barrier 1: Panel-partitioned RHT + AVX-512 i8 Quant + GroupSum(<<6) + AVX-512 16×16 B-panel transpose!
            // Each thread owns whole 16-token panels (100% ZERO false sharing across cache lines!).
            crate::pool::parallel_run(n_threads.min(n_halves.max(1)), |tid, total| unsafe {
                let per_h = (n_halves + total - 1) / total;
                let h0 = tid * per_h;
                let h1 = (h0 + per_h).min(n_halves);
                if h0 >= h1 {
                    return;
                }
                let mut x_work_stack = [0.0f32; 4096];
                let mut x_work_heap: Vec<f32> = if cols > 4096 { vec![0.0f32; cols] } else { Vec::new() };
                let x_work: &mut [f32] = if cols > 4096 { &mut x_work_heap } else { &mut x_work_stack[..cols] };
                let mut sc_stack = [0.0f32; 256];
                let mut sc_heap: Vec<f32> = if ng > 256 { vec![0.0f32; ng] } else { Vec::new() };
                let tok_sc: &mut [f32] = if ng > 256 { &mut sc_heap } else { &mut sc_stack[..ng] };
                let mut sum_stack = [0i32; 256];
                let mut sum_heap: Vec<i32> = if ng > 256 { vec![0i32; ng] } else { Vec::new() };
                let tok_sum: &mut [i32] = if ng > 256 { &mut sum_heap } else { &mut sum_stack[..ng] };

                for hi in h0..h1 {
                    let t_base = hi * 16;
                    let h_len = (batch - t_base).min(16);
                    let meta_base = hi * meta_stride;
                    let xsum_p = (xsum_addr as *mut i32).add(meta_base);
                    let xsc_p = (xsc_addr as *mut f32).add(meta_base);
                    for lane in 0..h_len {
                        let t = t_base + lane;
                        x_work.copy_from_slice(x_batch[t]);
                        if let Some(signs) = signs_opt {
                            apply_rht_forward_f32(x_work, signs, rht_bs);
                        }
                        let dst_xt0 = std::slice::from_raw_parts_mut(
                            (xt0_addr as *mut i8).add(t * padded_cols),
                            padded_cols,
                        );
                        if padded_cols > cols {
                            dst_xt0[cols..padded_cols].fill(0);
                        }
                        avx512_dot::quantize_groups_i8_avx512(x_work, ng, group_elems, qmax as f32, dst_xt0, tok_sc);
                        avx512_dot::compute_group_sums_avx512(dst_xt0, ng, false, tok_sum);
                        for g in 0..ng {
                            *xsum_p.add(g * 16 + lane) = (*tok_sum.get_unchecked(g)) << 6;
                            *xsc_p.add(g * 16 + lane) = *tok_sc.get_unchecked(g);
                        }
                    }
                    if h_len < 16 {
                        for g in 0..ng {
                            for lane in h_len..16 {
                                *xsum_p.add(g * 16 + lane) = 0;
                                *xsc_p.add(g * 16 + lane) = 0.0;
                            }
                        }
                    }
                    let b_panel = (xp_addr as *mut i8).add(hi * b_panel_stride);
                    avx512_dot::pack_panel_to_amx_b16_avx512(
                        (xt0_addr as *const i8).add(t_base * padded_cols),
                        padded_cols,
                        h_len,
                        b_panel,
                    );
                }
            });

            let xt0_base_ptr = sc.x_xt0.as_ptr() as usize;
            let xp_base_ptr = sc.x_xp.as_ptr() as usize;
            let xsum_base_ptr = sc.x_xsum.as_ptr() as usize;
            let xsc_base_ptr = sc.x_xsc.as_ptr() as usize;

            let mut out_ptrs: Vec<Vec<*mut f32>> = Vec::with_capacity(layers.len());
            for ob in out_batches.iter_mut() {
                out_ptrs.push(ob.iter_mut().map(|v| v.as_mut_ptr()).collect());
            }
            let out_ptrs_addrs: Vec<usize> = out_ptrs.iter().map(|v| v.as_ptr() as usize).collect();

            // Barrier 2: 64-row × up-to-256-token single-unpack AMX-INT8 `tdpbusd` GEMM
            // with direct in-register 16×16 AVX-512 output transpose (zero `tile_buf`, zero scatter!).
            crate::pool::parallel_run(n_threads, |tid, total| unsafe {
                for (m_idx, layer) in layers.iter().enumerate() {
                    let rows = layer.mat.rows;
                    let align = if rows >= total * 64 { 64 } else { 32 };
                    let per = ((rows + total - 1) / total + align - 1) & !(align - 1);
                    let r0 = tid * per;
                    if r0 >= rows {
                        continue;
                    }
                    let r1 = (r0 + per).min(rows);
                    let ptrs_base = out_ptrs_addrs[m_idx] as *const *mut f32;
                    let mut rb = r0;
                    while rb < r1 {
                        let re = (rb + 64).min(r1);
                        let mut hi = 0usize;
                        while hi < n_halves {
                            let t0 = hi * 16;
                            let b_len = (batch - t0).min(256);
                            let b_ptr = (xp_base_ptr as *const i8).add(hi * b_panel_stride);
                            let xt_raw = (xt0_base_ptr as *const i8).add(t0 * padded_cols);
                            let xsum_ptr = (xsum_base_ptr as *const i32).add(hi * meta_stride);
                            let xsc_ptr = (xsc_base_ptr as *const f32).add(hi * meta_stride);
                            avx512_dot::dispatch_prepacked_amx_g128_wide(
                                layer,
                                b_ptr,
                                b_panel_stride,
                                xt_raw,
                                padded_cols,
                                xsum_ptr,
                                xsc_ptr,
                                meta_stride,
                                ptrs_base.add(t0),
                                rb,
                                re,
                                b_len,
                            );
                            hi += 16;
                        }
                        rb = re;
                    }
                }
            });
        });
        return;
    }

    // On x86_64 with AVX-512 VNNI: canonical Q8_RHT64 x-side 8-token register-tiled prefill
    // for RHT-64 G128 layers so prefill matches decode and `twindragon.cpp` bit-exact at qmax=63 & 127!
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot()
        && uses_q8_rht64_xside(first)
        && layers.iter().all(|l| !l.r4_interleaved && (2..=5).contains(&l.mat.k_bits))
    {
        let cols = first.mat.chunks * 4;
        let padded_cols = first.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = first.num_groups;
        let group_elems = first.group_chunks * 4;
        let n_threads = eff_threads;
        let n_tiles = (batch + 7) / 8;
        let padded_batch = n_tiles * 8;
        let tile_meta_stride = ng * 8;

        MULTI_INT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            if sc.x_xt0.len() < padded_batch * padded_cols {
                sc.x_xt0.resize(padded_batch * padded_cols, 0);
            }
            if sc.x_xt1.len() < padded_batch * padded_cols {
                sc.x_xt1.resize(padded_batch * padded_cols, 0);
            }
            if sc.x_xsc.len() < n_tiles * tile_meta_stride {
                sc.x_xsc.resize(n_tiles * tile_meta_stride, 0.0);
            }
            let last_ti = n_tiles - 1;
            let last_b = batch - last_ti * 8;
            if last_b < 8 {
                let tail_start = batch * padded_cols;
                let tail_end = padded_batch * padded_cols;
                sc.x_xt0[tail_start..tail_end].fill(0);
                sc.x_xt1[tail_start..tail_end].fill(0);
                let meta_base = last_ti * tile_meta_stride;
                for g in 0..ng {
                    for lane in last_b..8 {
                        sc.x_xsc[meta_base + g * 8 + lane] = 0.0;
                    }
                }
            }

            let xt0_addr = sc.x_xt0.as_mut_ptr() as usize;
            let xt1_addr = sc.x_xt1.as_mut_ptr() as usize;
            let xsc_addr = sc.x_xsc.as_mut_ptr() as usize;
            let signs_opt = first.rht_signs.as_deref();
            let rht_bs = first.rht_block_size;

            crate::pool::parallel_run(n_threads.min(n_tiles.max(1)), |tid, total| unsafe {
                let per_tile = (n_tiles + total - 1) / total;
                let ti0 = tid * per_tile;
                let ti1 = (ti0 + per_tile).min(n_tiles);
                if ti0 >= ti1 {
                    return;
                }
                let mut x_work_stack = [0.0f32; 4096];
                let mut x_work_heap: Vec<f32> = if cols > 4096 { vec![0.0f32; cols] } else { Vec::new() };
                let x_work: &mut [f32] = if cols > 4096 { &mut x_work_heap } else { &mut x_work_stack[..cols] };
                let mut sc_stack = [0.0f32; 256];
                let mut sc_heap: Vec<f32> = if ng > 256 { vec![0.0f32; ng] } else { Vec::new() };
                let tok_sc: &mut [f32] = if ng > 256 { &mut sc_heap } else { &mut sc_stack[..ng] };
                for ti in ti0..ti1 {
                    let t_base = ti * 8;
                    let b_len = (batch - t_base).min(8);
                    let xsc_p = (xsc_addr as *mut f32).add(ti * tile_meta_stride);
                    for lane in 0..b_len {
                        let t = t_base + lane;
                        x_work.copy_from_slice(x_batch[t]);
                        if let Some(signs) = signs_opt {
                            apply_rht_forward_f32(x_work, signs, rht_bs);
                        }
                        let dst_xt0 = std::slice::from_raw_parts_mut(
                            (xt0_addr as *mut i8).add(t * padded_cols),
                            padded_cols,
                        );
                        let dst_xt1 = std::slice::from_raw_parts_mut(
                            (xt1_addr as *mut i8).add(t * padded_cols),
                            padded_cols,
                        );
                        if padded_cols > cols {
                            dst_xt0[cols..padded_cols].fill(0);
                            dst_xt1[cols..padded_cols].fill(0);
                        }
                        quantize_groups_q8_rht64_into(
                            x_work,
                            ng,
                            group_elems,
                            qmax as f32,
                            dst_xt0,
                            dst_xt1,
                            tok_sc,
                        );
                        for g in 0..ng {
                            *xsc_p.add(g * 8 + lane) = *tok_sc.get_unchecked(g);
                        }
                    }
                }
            });

            let xt0_base_ptr = sc.x_xt0.as_ptr() as usize;
            let xt1_base_ptr = sc.x_xt1.as_ptr() as usize;
            let xsc_base_ptr = sc.x_xsc.as_ptr() as usize;

            let mut out_ptrs: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
            for ob in out_batches.iter_mut() {
                out_ptrs.push(ob.iter_mut().map(|v| v.as_mut_ptr() as usize).collect());
            }

            crate::pool::parallel_run(n_threads, |tid, total| unsafe {
                let mut tile_buf = [0.0f32; 64 * 8];
                for (m_idx, layer) in layers.iter().enumerate() {
                    let rows = layer.mat.rows;
                    let align = if rows >= total * 64 {
                        64
                    } else if rows >= total * 32 {
                        32
                    } else {
                        16
                    };
                    let per = ((rows + total - 1) / total + align - 1) & !(align - 1);
                    let r0 = tid * per;
                    if r0 >= rows {
                        continue;
                    }
                    let r1 = (r0 + per).min(rows);
                    let ptrs = &out_ptrs[m_idx];
                    let mut rb = r0;
                    while rb < r1 {
                        let re = (rb + 64).min(r1);
                        let rn = re - rb;
                        for ti in 0..n_tiles {
                            let t0 = ti * 8;
                            let b_len = (batch - t0).min(8);
                            let xt0_ptr = (xt0_base_ptr as *const i8).add(t0 * padded_cols);
                            let xt1_ptr = (xt1_base_ptr as *const i8).add(t0 * padded_cols);
                            let xsc_ptr = (xsc_base_ptr as *const f32).add(ti * tile_meta_stride);
                            avx512_dot::dispatch_prepacked_avx512_vnni_matmat8_xside(
                                layer,
                                xt0_ptr,
                                xt1_ptr,
                                padded_cols,
                                xsc_ptr,
                                &mut tile_buf[..rn * b_len],
                                rb,
                                re,
                                b_len,
                            );
                            for r in 0..rn {
                                let base = r * b_len;
                                let gr = rb + r;
                                for k in 0..b_len {
                                    *(ptrs[t0 + k] as *mut f32).add(gr) = tile_buf[base + k];
                                }
                            }
                        }
                        rb = re;
                    }
                }
            });
        });
        return;
    }

    // On x86_64 with AVX-512 VNNI: FUSED 1-barrier RHT + i8 quant + tile-packed xsum64/xsc
    // followed by 1-barrier 64-row L2-blocked × 16-token register-tiled INT8 VNNI (zero TILE_PACK)!
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni_htwist_dot()
        && (first.group_chunks == 32 || first.group_chunks == 8)
        && layers.iter().all(|l| !l.r4_interleaved && (2..=5).contains(&l.mat.k_bits))
    {
        let cols = first.mat.chunks * 4;
        let padded_cols = first.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = first.num_groups;
        let group_elems = first.group_chunks * 4;
        let is_g32 = first.group_chunks == 8;
        let n_threads = eff_threads;
        let n_tiles = (batch + 15) / 16;
        let padded_batch = n_tiles * 16;
        let tile_meta_stride = ng * 16;

        MULTI_INT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            if sc.x_xt0.len() < padded_batch * padded_cols {
                sc.x_xt0.resize(padded_batch * padded_cols, 0);
            }
            if sc.x_xsum.len() < n_tiles * tile_meta_stride {
                sc.x_xsum.resize(n_tiles * tile_meta_stride, 0);
            }
            if sc.x_xsc.len() < n_tiles * tile_meta_stride {
                sc.x_xsc.resize(n_tiles * tile_meta_stride, 0.0);
            }
            // Zero unused tail lanes in the final tile ONCE so worker_matmat_b4/b8/b16 never reads uninit.
            let last_ti = n_tiles - 1;
            let last_b = batch - last_ti * 16;
            let last_w = if last_b <= 4 { 4usize } else if last_b <= 8 { 8usize } else { 16usize };
            if last_b < last_w {
                let tail_start = batch * padded_cols;
                let tail_end = (last_ti * 16 + last_w) * padded_cols;
                sc.x_xt0[tail_start..tail_end].fill(0);
                let meta_base = last_ti * tile_meta_stride;
                for g in 0..ng {
                    for lane in last_b..last_w {
                        sc.x_xsum[meta_base + g * last_w + lane] = 0;
                        sc.x_xsc[meta_base + g * last_w + lane] = 0.0;
                    }
                }
            }

            let xt0_addr = sc.x_xt0.as_mut_ptr() as usize;
            let xsum_addr = sc.x_xsum.as_mut_ptr() as usize;
            let xsc_addr = sc.x_xsc.as_mut_ptr() as usize;
            let signs_opt = first.rht_signs.as_deref();
            let rht_bs = first.rht_block_size;

            // Barrier 1: Tile-partitioned L1-resident RHT + AVX-512 i8 Quant + GroupSum(<<6) + TileTranspose!
            // Each worker owns whole 16-token tiles (100% ZERO false sharing on x_xsum / x_xsc cache lines!).
            crate::pool::parallel_run(n_threads.min(n_tiles.max(1)), |tid, total| unsafe {
                let per_tile = (n_tiles + total - 1) / total;
                let ti0 = tid * per_tile;
                let ti1 = (ti0 + per_tile).min(n_tiles);
                if ti0 >= ti1 {
                    return;
                }
                let mut x_work_stack = [0.0f32; 4096];
                let mut x_work_heap: Vec<f32> = if cols > 4096 { vec![0.0f32; cols] } else { Vec::new() };
                let x_work: &mut [f32] = if cols > 4096 { &mut x_work_heap } else { &mut x_work_stack[..cols] };
                let mut sc_stack = [0.0f32; 256];
                let mut sc_heap: Vec<f32> = if ng > 256 { vec![0.0f32; ng] } else { Vec::new() };
                let tok_sc: &mut [f32] = if ng > 256 { &mut sc_heap } else { &mut sc_stack[..ng] };
                let mut sum_stack = [0i32; 256];
                let mut sum_heap: Vec<i32> = if ng > 256 { vec![0i32; ng] } else { Vec::new() };
                let tok_sum: &mut [i32] = if ng > 256 { &mut sum_heap } else { &mut sum_stack[..ng] };
                for ti in ti0..ti1 {
                    let t_base = ti * 16;
                    let b_len = (batch - t_base).min(16);
                    let w = if b_len <= 4 { 4usize } else if b_len <= 8 { 8usize } else { 16usize };
                    let meta_base = ti * tile_meta_stride;
                    let xsum_p = (xsum_addr as *mut i32).add(meta_base);
                    let xsc_p = (xsc_addr as *mut f32).add(meta_base);
                    for lane in 0..b_len {
                        let t = t_base + lane;
                        x_work.copy_from_slice(x_batch[t]);
                        if let Some(signs) = signs_opt {
                            apply_rht_forward_f32(x_work, signs, rht_bs);
                        }
                        let dst_xt0 = std::slice::from_raw_parts_mut(
                            (xt0_addr as *mut i8).add(t * padded_cols),
                            padded_cols,
                        );
                        if padded_cols > cols {
                            dst_xt0[cols..padded_cols].fill(0);
                        }
                        avx512_dot::quantize_groups_i8_avx512(x_work, ng, group_elems, qmax as f32, dst_xt0, tok_sc);
                        avx512_dot::compute_group_sums_avx512(dst_xt0, ng, is_g32, tok_sum);
                        for g in 0..ng {
                            *xsum_p.add(g * w + lane) = (*tok_sum.get_unchecked(g)) << 6;
                            *xsc_p.add(g * w + lane) = *tok_sc.get_unchecked(g);
                        }
                    }
                }
            });

            let xt0_base_ptr = sc.x_xt0.as_ptr() as usize;
            let xsum_base_ptr = sc.x_xsum.as_ptr() as usize;
            let xsc_base_ptr = sc.x_xsc.as_ptr() as usize;

            // Capture raw output pointers per (layer, token) for zero-race disjoint-row scatter.
            let mut out_ptrs: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
            for ob in out_batches.iter_mut() {
                out_ptrs.push(ob.iter_mut().map(|v| v.as_mut_ptr() as usize).collect());
            }

            // Barrier 2: 64-row L2-blocked × 16-token register-tiled INT8 VNNI directly on pre-packed tiles!
            crate::pool::parallel_run(n_threads, |tid, total| unsafe {
                let mut tile_buf = [0.0f32; 64 * 16];
                for (m_idx, layer) in layers.iter().enumerate() {
                    let rows = layer.mat.rows;
                    let align = if rows >= total * 64 {
                        64
                    } else if rows >= total * 32 {
                        32
                    } else {
                        16
                    };
                    let per = ((rows + total - 1) / total + align - 1) & !(align - 1);
                    let r0 = tid * per;
                    if r0 >= rows {
                        continue;
                    }
                    let r1 = (r0 + per).min(rows);
                    let ptrs = &out_ptrs[m_idx];
                    let mut rb = r0;
                    while rb < r1 {
                        let re = (rb + 64).min(r1);
                        let rn = re - rb;
                        for ti in 0..n_tiles {
                            let t0 = ti * 16;
                            let b_len = (batch - t0).min(16);
                            let xt_ptr = (xt0_base_ptr as *const i8).add(t0 * padded_cols);
                            let xsum_ptr = (xsum_base_ptr as *const i32).add(ti * tile_meta_stride);
                            let xsc_ptr = (xsc_base_ptr as *const f32).add(ti * tile_meta_stride);
                            avx512_dot::dispatch_prepacked_avx512_vnni_matmat16(
                                layer,
                                xt_ptr,
                                padded_cols,
                                xsum_ptr,
                                xsc_ptr,
                                &mut tile_buf[..rn * b_len],
                                rb,
                                re,
                                b_len,
                            );
                            for r in 0..rn {
                                let base = r * b_len;
                                let gr = rb + r;
                                for k in 0..b_len {
                                    *(ptrs[t0 + k] as *mut f32).add(gr) = tile_buf[base + k];
                                }
                            }
                        }
                        rb = re;
                    }
                }
            });
        });
        return;
    }

    // On AArch64 with Armv9 `i8mm` (Graviton4 Neoverse-V2, Apple M2/M3/M4 small batch):
    // FUSED 1-barrier NEON RHT + i8 quant + `smmla` 8×2 panel-pack + 2-row × 16-token `smmla` GEMM!
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("i8mm")
        && (first.group_chunks == 32 || first.group_chunks == 8)
        && layers.iter().all(|l| (2..=5).contains(&l.mat.k_bits))
    {
        let cols = first.mat.chunks * 4;
        let padded_cols = first.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = first.num_groups;
        let group_elems = first.group_chunks * 4;
        let n_threads = eff_threads;
        let n_tiles = (batch + 15) / 16;
        let padded_batch = n_tiles * 16;
        let pair_stride = padded_cols * 2;
        let tile_xp_stride = 8 * pair_stride;
        let tile_meta_stride = ng * 16;

        MULTI_INT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            if sc.x_xt0.len() < padded_batch * padded_cols {
                sc.x_xt0.resize(padded_batch * padded_cols, 0);
            }
            if sc.x_xp.len() < n_tiles * tile_xp_stride {
                sc.x_xp.resize(n_tiles * tile_xp_stride, 0);
            }
            if sc.x_xsc.len() < n_tiles * tile_meta_stride {
                sc.x_xsc.resize(n_tiles * tile_meta_stride, 0.0);
            }

            let last_ti = n_tiles - 1;
            let last_b = batch - last_ti * 16;
            let last_w = if last_b <= 4 { 4usize } else if last_b <= 8 { 8usize } else { 16usize };
            if last_b < last_w {
                sc.x_xt0[batch * padded_cols..(last_ti * 16 + last_w) * padded_cols].fill(0);
                let meta_base = last_ti * tile_meta_stride;
                for g in 0..ng {
                    for lane in last_b..last_w {
                        sc.x_xsc[meta_base + g * last_w + lane] = 0.0;
                    }
                }
            }

            let xt0_addr = sc.x_xt0.as_mut_ptr() as usize;
            let xp_addr = sc.x_xp.as_mut_ptr() as usize;
            let xsc_addr = sc.x_xsc.as_mut_ptr() as usize;
            let signs_opt = first.rht_signs.as_deref();
            let rht_bs = first.rht_block_size;

            // Barrier 1: Tile-partitioned NEON RHT + i8 Quant + `smmla` 2-token panel pack!
            // Each worker owns whole 16-token tiles (zero false sharing on `x_xsc` across cores!).
            crate::pool::parallel_run(n_threads.min(n_tiles.max(1)), |tid, total| unsafe {
                let per_tile = (n_tiles + total - 1) / total;
                let ti0 = tid * per_tile;
                let ti1 = (ti0 + per_tile).min(n_tiles);
                if ti0 >= ti1 {
                    return;
                }
                let mut x_work_stack = [0.0f32; 4096];
                let mut x_work_heap: Vec<f32> = if cols > 4096 { vec![0.0f32; cols] } else { Vec::new() };
                let x_work: &mut [f32] = if cols > 4096 { &mut x_work_heap } else { &mut x_work_stack[..cols] };
                let mut sc_stack = [0.0f32; 256];
                let mut sc_heap: Vec<f32> = if ng > 256 { vec![0.0f32; ng] } else { Vec::new() };
                let tok_sc: &mut [f32] = if ng > 256 { &mut sc_heap } else { &mut sc_stack[..ng] };

                for ti in ti0..ti1 {
                    let b_len = (batch - ti * 16).min(16);
                    let w = if b_len <= 4 { 4usize } else if b_len <= 8 { 8usize } else { 16usize };
                    let meta_base = ti * tile_meta_stride;
                    let xsc_p = (xsc_addr as *mut f32).add(meta_base);

                    for lp in 0..(w / 2) {
                        let t_even = ti * 16 + lp * 2;
                        let t_odd = t_even + 1;
                        for &(t_cur, lane) in &[(t_even, lp * 2), (t_odd, lp * 2 + 1)] {
                            if t_cur < batch {
                                x_work.copy_from_slice(x_batch[t_cur]);
                                if let Some(signs) = signs_opt {
                                    apply_rht_forward_f32(x_work, signs, rht_bs);
                                }
                                let dst_xt0 = std::slice::from_raw_parts_mut(
                                    (xt0_addr as *mut i8).add(t_cur * padded_cols),
                                    padded_cols,
                                );
                                if padded_cols > cols {
                                    dst_xt0[cols..padded_cols].fill(0);
                                }
                                neon_dot::quantize_groups_i8_neon(x_work, ng, group_elems, qmax as f32, dst_xt0, tok_sc);
                                for g in 0..ng {
                                    *xsc_p.add(g * w + lane) = *tok_sc.get_unchecked(g);
                                }
                            }
                        }

                        let x0_ptr = (xt0_addr as *const i8).add(t_even * padded_cols);
                        let x1_ptr = (xt0_addr as *const i8).add(t_odd * padded_cols);
                        let dst_xp = (xp_addr as *mut i8).add(ti * tile_xp_stride + lp * pair_stride);
                        neon_dot::pack_x_i8mm_pair(x0_ptr, x1_ptr, padded_cols, dst_xp);
                    }
                }
            });

            let xp_base_ptr = sc.x_xp.as_ptr() as usize;
            let xsc_base_ptr = sc.x_xsc.as_ptr() as usize;

            let mut out_ptrs: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
            for ob in out_batches.iter_mut() {
                out_ptrs.push(ob.iter_mut().map(|v| v.as_mut_ptr() as usize).collect());
            }

            // Barrier 2: 64-row L2-blocked × 16-token Armv9 `smmla` GEMM!
            crate::pool::parallel_run(n_threads, |tid, total| unsafe {
                let mut tile_buf = [0.0f32; 64 * 16];
                for (m_idx, layer) in layers.iter().enumerate() {
                    let rows = layer.mat.rows;
                    let align = if rows >= total * 64 {
                        64
                    } else if rows >= total * 32 {
                        32
                    } else {
                        16
                    };
                    let per = ((rows + total - 1) / total + align - 1) & !(align - 1);
                    let r0 = tid * per;
                    if r0 >= rows {
                        continue;
                    }
                    let r1 = (r0 + per).min(rows);
                    let ptrs = &out_ptrs[m_idx];
                    let mut rb = r0;
                    while rb < r1 {
                        let re = (rb + 64).min(r1);
                        let rn = re - rb;
                        for ti in 0..n_tiles {
                            let t0 = ti * 16;
                            let b_len = (batch - t0).min(16);
                            let xp_ptr = (xp_base_ptr as *const i8).add(ti * tile_xp_stride);
                            let xsc_ptr = (xsc_base_ptr as *const f32).add(ti * tile_meta_stride);
                            neon_dot::dispatch_prepacked_i8mm_matmat16(
                                layer,
                                xp_ptr,
                                pair_stride,
                                xsc_ptr,
                                &mut tile_buf[..rn * b_len],
                                rb,
                                re,
                                b_len,
                            );
                            for r in 0..rn {
                                let base = r * b_len;
                                let gr = rb + r;
                                for k in 0..b_len {
                                    *(ptrs[t0 + k] as *mut f32).add(gr) = tile_buf[base + k];
                                }
                            }
                        }
                        rb = re;
                    }
                }
            });
        });
        return;
    }

    // On AArch64 with `dotprod` (Linux Graviton3, or macOS small batch < 8): 64-row L2-blocked × 8-token NEON `sdot`!
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod")
        && (first.group_chunks == 32 || first.group_chunks == 8)
    {
        let padded_cols = first.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = first.num_groups;
        let n_threads = eff_threads;

        MULTI_INT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            prepare_rht_batch_f32(first, x_batch, &mut sc.x_rht, n_threads);
            quantize_rht_batch_i8(first, &sc.x_rht, batch, qmax, &mut sc.x_xt0, &mut sc.x_xsc, n_threads);
            let xt0_ref = &sc.x_xt0[..batch * padded_cols];
            let xsc_ref = &sc.x_xsc[..batch * ng];

            let mut out_ptrs: Vec<Vec<usize>> = Vec::with_capacity(layers.len());
            for ob in out_batches.iter_mut() {
                out_ptrs.push(ob.iter_mut().map(|v| v.as_mut_ptr() as usize).collect());
            }

            crate::pool::parallel_run(n_threads, |tid, total| unsafe {
                let mut tile_buf = [0.0f32; 64 * 8];
                let mut xt0_refs: [&[i8]; 8] = [&[]; 8];
                let mut xsc_refs: [&[f32]; 8] = [&[]; 8];
                for (m_idx, layer) in layers.iter().enumerate() {
                    let rows = layer.mat.rows;
                    let align = if rows >= total * 64 {
                        64
                    } else if rows >= total * 32 {
                        32
                    } else {
                        16
                    };
                    let per = ((rows + total - 1) / total + align - 1) & !(align - 1);
                    let r0 = tid * per;
                    if r0 >= rows {
                        continue;
                    }
                    let r1 = (r0 + per).min(rows);
                    let ptrs = &out_ptrs[m_idx];
                    let mut rb = r0;
                    while rb < r1 {
                        let re = (rb + 64).min(r1);
                        let rn = re - rb;
                        let mut t0 = 0usize;
                        while t0 < batch {
                            let b_len = (batch - t0).min(8);
                            for k in 0..b_len {
                                let tk = t0 + k;
                                xt0_refs[k] = &xt0_ref[tk * padded_cols..(tk + 1) * padded_cols];
                                xsc_refs[k] = &xsc_ref[tk * ng..(tk + 1) * ng];
                            }
                            neon_dot::dispatch_grouped_matmat8_sdot(
                                layer,
                                &xt0_refs[..b_len],
                                &xsc_refs[..b_len],
                                &mut tile_buf[..rn * b_len],
                                rb,
                                re,
                                b_len,
                            );
                            for r in 0..rn {
                                let base = r * b_len;
                                let gr = rb + r;
                                for k in 0..b_len {
                                    *(ptrs[t0 + k] as *mut f32).add(gr) = tile_buf[base + k];
                                }
                            }
                            t0 += b_len;
                        }
                        rb = re;
                    }
                }
            });
        });
        return;
    }

    if crate::amx::batched_gemm_available() && batch >= 8 {
        matmat_htwist_dot_grouped_multi_amx_par(layers, x_batch, out_batches, eff_threads);
        return;
    }

    for i in 0..layers.len() {
        matmat_htwist_dot_grouped_par(layers[i], x_batch, out_batches[i], qmax, eff_threads);
    }
}

/// Batched multi-token prefill GEMM `out_batch[t] = W_htwist * x_batch[t]`.
///
/// Automatically dispatches to:
/// - **Apple Silicon hardware AMX (`Accelerate`)** on macOS when `batch >= 8`
/// - **512-bit AVX-512 VNNI `matmat16`** (16 tokens × 64-row L2-blocked, zero FP32 unpack!) on x86_64 server CPUs
/// - **8-token NEON `sdot` `matmat8`** (8 tokens × 64-row L2-blocked, zero FP32 unpack!) on Linux AArch64 / Graviton3/4
/// - **4-token AVX2 `matmat4`** or **OpenBLAS / SIMD FP32 GEMM** on AVX2-only CPUs
/// - **`matvec`** fallback for `batch == 1`
pub fn matmat_htwist_dot_grouped_par(
    layer: &HTwistGroupedDotMatrix,
    x_batch: &[&[f32]],
    out_batch: &mut [&mut [f32]],
    qmax: i32,
    num_threads: usize,
) {
    let batch = x_batch.len();
    assert_eq!(batch, out_batch.len());
    if batch == 0 {
        return;
    }
    if batch == 1 {
        matvec_htwist_dot_grouped_par(layer, x_batch[0], out_batch[0], qmax, num_threads);
        return;
    }

    // macOS Apple AMX for batch >= 8, AVX-512 VNNI matmat16 on x86_64, and NEON matmat8 on AArch64
    // are all handled cleanly (with 64-row L2 blocking & single barrier) by `matmat_htwist_dot_grouped_multi_par`.
    let has_native_int8 = {
        #[cfg(target_arch = "x86_64")]
        { has_avx512_vnni_htwist_dot() && !layer.r4_interleaved && (2..=5).contains(&layer.mat.k_bits) && (layer.group_chunks == 32 || layer.group_chunks == 8) }
        #[cfg(target_arch = "aarch64")]
        { std::arch::is_aarch64_feature_detected!("dotprod") && (layer.group_chunks == 32 || layer.group_chunks == 8) }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        { false }
    };
    if has_native_int8 || (crate::amx::batched_gemm_available() && batch >= 8) {
        matmat_htwist_dot_grouped_multi_par(&[layer], x_batch, &mut [out_batch], qmax, num_threads);
        return;
    }

    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2")
        && (qmax <= 63
            || uses_q8_rht64_xside(layer)
            || layer.mat.k_bits == K_BITS_F24
            || layer.mat.k_bits == K_BITS_F600
            || layer.mat.k_bits == K_BITS_C2G_O15
            || layer.mat.k_bits == K_BITS_C3G_O15)
        && !layer.r4_interleaved
        && (layer.group_chunks == 32 || layer.group_chunks == 8)
    {
        let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let ng = layer.num_groups;
        let rows = layer.mat.rows;
        let eff_threads = crate::pool::prefill_effective_threads(num_threads, rows, batch, layer.mat.chunks * 4);
        MATMAT8_SCRATCH.with(|cell| {
            let mut sc_g = cell.borrow_mut();
            let sc = &mut *sc_g;
            let mut t0 = 0usize;
            while t0 < batch {
                let b_len = (batch - t0).min(4);
                for k in 0..b_len {
                    quantize_activation_grouped(
                        layer,
                        x_batch[t0 + k],
                        qmax,
                        &mut sc.x_work,
                        &mut sc.xt0[k],
                        &mut sc.xt1[k],
                        &mut sc.xsc[k],
                    );
                }
                let xt0_refs: [&[i8]; 4] = [
                    &sc.xt0[0][..padded_cols],
                    &sc.xt0[1.min(b_len - 1)][..padded_cols],
                    &sc.xt0[2.min(b_len - 1)][..padded_cols],
                    &sc.xt0[3.min(b_len - 1)][..padded_cols],
                ];
                let is_polytope = matches!(
                    layer.mat.k_bits,
                    K_BITS_F24 | K_BITS_F600 | K_BITS_C2G_O15 | K_BITS_C3G_O15
                );
                let xt1_refs: [&[i8]; 4] = if is_polytope {
                    [&[], &[], &[], &[]]
                } else {
                    [
                        &sc.xt1[0][..padded_cols],
                        &sc.xt1[1.min(b_len - 1)][..padded_cols],
                        &sc.xt1[2.min(b_len - 1)][..padded_cols],
                        &sc.xt1[3.min(b_len - 1)][..padded_cols],
                    ]
                };
                let xsc_refs: [&[f32]; 4] = [
                    &sc.xsc[0][..ng],
                    &sc.xsc[1.min(b_len - 1)][..ng],
                    &sc.xsc[2.min(b_len - 1)][..ng],
                    &sc.xsc[3.min(b_len - 1)][..ng],
                ];
                if sc.interleaved.len() < rows * b_len {
                    sc.interleaved.resize(rows * b_len, 0.0);
                }
                let interleaved = &mut sc.interleaved[..rows * b_len];

                crate::pool::parallel_for_mut(interleaved, 16 * b_len, eff_threads, |i0, i1, slice| unsafe {
                    let r0 = i0 / b_len;
                    let r1 = i1 / b_len;
                    avx2_dot::dispatch_grouped_avx2_matmat4_xside(
                        layer,
                        &xt0_refs[..b_len],
                        &xt1_refs[..b_len],
                        &xsc_refs[..b_len],
                        slice,
                        r0,
                        r1,
                        b_len,
                    );
                });

                for r in 0..rows {
                    let base = r * b_len;
                    for k in 0..b_len {
                        out_batch[t0 + k][r] = interleaved[base + k];
                    }
                }
                t0 += b_len;
            }
        });
        return;
    }

    for t in 0..batch {
        matvec_htwist_dot_grouped_par(layer, x_batch[t], out_batch[t], qmax, num_threads);
    }
}

/// Fused multi-projection grouped matvec sharing ONE activation RHT + quantization and ONE
/// thread-pool barrier across 2 or 3 projections consuming the exact same input vector `x_f32`
/// (e.g., `Q/K/V` or `Gate/Up`). Falls back to sequential calls if `rht_signs`/`group_chunks` differ.
pub fn matvec_htwist_dot_grouped_multi_par(
    layers: &[&HTwistGroupedDotMatrix],
    x_f32: &[f32],
    outs: &mut [&mut [f32]],
    qmax: i32,
    num_threads: usize,
) {
    assert_eq!(layers.len(), outs.len());
    if layers.is_empty() {
        return;
    }
    if layers.len() == 1 {
        matvec_htwist_dot_grouped_par(layers[0], x_f32, outs[0], qmax, num_threads);
        return;
    }

    let first = layers[0];
    let compatible = layers.iter().skip(1).all(|l| {
        l.mat.chunks == first.mat.chunks
            && l.group_chunks == first.group_chunks
            && l.rht_block_size == first.rht_block_size
            && l.rht_signs == first.rht_signs
            && uses_q8_rht64_xside(l) == uses_q8_rht64_xside(first)
    });
    if !compatible {
        for i in 0..layers.len() {
            matvec_htwist_dot_grouped_par(layers[i], x_f32, outs[i], qmax, num_threads);
        }
        return;
    }

    DOT_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc_ref = &mut *sc;
        let cols = first.mat.chunks * 4;
        let padded_cols = first.mat.num_blocks * DOT_BLOCK_WEIGHTS;
        let n_threads = num_threads.max(1).min(crate::pool::max_parallel_slices());
        assert!(layers.len() <= 8, "matvec_htwist_dot_grouped_multi_par supports up to 8 projections");
        let mut out_addrs = [0usize; 8];
        for (i, s) in outs.iter_mut().enumerate() {
            out_addrs[i] = s.as_mut_ptr() as usize;
        }
        #[cfg(target_arch = "aarch64")]
        let all_htwist_2_5 = layers.iter().all(|l| (2..=5).contains(&l.mat.k_bits));

        if n_threads >= 4 {
            if let Some(unit) = parallel_prep_unit(first) {
                let use_xside = uses_q8_rht64_xside(first) || qmax <= 63;
                if sc_ref.x_work.len() < cols { sc_ref.x_work.resize(cols, 0.0); }
                if sc_ref.x_t0.len() < padded_cols { sc_ref.x_t0.resize(padded_cols, 0); }
                else if padded_cols > cols { sc_ref.x_t0[cols..padded_cols].fill(0); }
                if use_xside {
                    if sc_ref.x_t1.len() < padded_cols { sc_ref.x_t1.resize(padded_cols, 0); }
                    else if padded_cols > cols { sc_ref.x_t1[cols..padded_cols].fill(0); }
                }
                if sc_ref.x_scales.len() < first.num_groups { sc_ref.x_scales.resize(first.num_groups, 0.0); }
                #[cfg(target_arch = "aarch64")]
                let shared_lut_addr = {
                    let mode = neon_dot::arm_lut_mode();
                    if all_htwist_2_5 && use_xside && (mode == 1 || mode == 3) && first.group_chunks == 32 && padded_cols <= 4096 && std::arch::is_aarch64_feature_detected!("dotprod") {
                        let need = padded_cols * 16;
                        if sc_ref.x_tw_lut.len() < need { sc_ref.x_tw_lut.resize(need, 0); }
                        sc_ref.x_tw_lut.as_mut_ptr() as usize
                    } else {
                        0usize
                    }
                };

                let num_units = cols / unit;
                let t_prep = n_threads.min(num_units);
                let qmax_f = qmax as f32;
                let xw_addr = sc_ref.x_work.as_mut_ptr() as usize;
                let xt0_addr = sc_ref.x_t0.as_mut_ptr() as usize;
                let xt1_addr = if use_xside { sc_ref.x_t1.as_mut_ptr() as usize } else { xt0_addr };
                let xsc_addr = sc_ref.x_scales.as_mut_ptr() as usize;
                let prep_done = std::sync::atomic::AtomicUsize::new(0);

                crate::pool::parallel_run(n_threads, |tid, total| unsafe {
                    if tid < t_prep {
                        let u_per = (num_units + t_prep - 1) / t_prep;
                        let u0 = tid * u_per;
                        let u1 = (u0 + u_per).min(num_units);
                        if u0 < u1 {
                            quantize_activation_range_unchecked(
                                first, x_f32, qmax_f, use_xside,
                                u0 * unit, u1 * unit,
                                xw_addr as *mut f32, xt0_addr as *mut i8, xt1_addr as *mut i8, xsc_addr as *mut f32,
                            );
                            #[cfg(target_arch = "aarch64")]
                            if shared_lut_addr != 0 {
                                let c0 = u0 * unit;
                                let c1 = u1 * unit;
                                let lut_len = if u1 == num_units { padded_cols - c0 } else { c1 - c0 };
                                neon_dot::build_x_tw_lut_neon(
                                    (xt0_addr as *const i8).add(c0),
                                    (xt1_addr as *const i8).add(c0),
                                    lut_len,
                                    (shared_lut_addr as *mut i8).add(c0 * 16),
                                    None,
                                );
                            }
                        }
                        prep_done.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
                    }
                    while prep_done.load(std::sync::atomic::Ordering::Acquire) < t_prep {
                        std::hint::spin_loop();
                    }
                    let x_t0 = std::slice::from_raw_parts(xt0_addr as *const i8, padded_cols);
                    let x_t1 = std::slice::from_raw_parts(xt1_addr as *const i8, padded_cols);
                    let x_scales = std::slice::from_raw_parts(xsc_addr as *const f32, first.num_groups);
                    #[cfg(target_arch = "aarch64")]
                    if shared_lut_addr != 0 {
                        for (m_idx, layer) in layers.iter().enumerate() {
                            let rows = layer.mat.rows;
                            let rows_per_t = if (rows & 3) == 0 {
                                ((rows + total - 1) / total + 3) & !3
                            } else {
                                (rows + total - 1) / total
                            };
                            let r0 = tid * rows_per_t;
                            if r0 >= rows {
                                continue;
                            }
                            let r1 = (r0 + rows_per_t).min(rows);
                            let out_chunk = std::slice::from_raw_parts_mut((out_addrs[m_idx] as *mut f32).add(r0), r1 - r0);
                            if layer.r4_interleaved && (r0 & 3) == 0 && (r1 & 3) == 0 {
                                neon_dot::dispatch_g128_r4_sdot(
                                    layer, x_t0, x_t1, shared_lut_addr as *const i8, true,
                                    x_scales, out_chunk, r0, r1,
                                );
                            } else if !layer.r4_interleaved {
                                neon_dot::dispatch_g128_sdot_with_lut(
                                    layer, shared_lut_addr as *const i8, std::ptr::null(), false,
                                    x_t0, x_t1, x_scales, out_chunk, r0, r1,
                                );
                            } else {
                                matvec_htwist_dot_grouped_rows_prequant(
                                    layer, x_t0, x_t1, x_scales, use_xside, out_chunk, r0, r1,
                                );
                            }
                        }
                        return;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if all_htwist_2_5
                        && use_xside
                        && layers.iter().all(|l| !l.r4_interleaved)
                        && std::arch::is_aarch64_feature_detected!("dotprod")
                        && first.group_chunks == 32
                        && neon_dot::arm_lut_mode() == 2
                        && padded_cols <= 4096
                    {
                        let raw_u = true;
                        neon_dot::NEON_TW_LUT.with(|cell| {
                            let mut lut_g = cell.borrow_mut();
                            let need_x = padded_cols * 16;
                            let need_s = padded_cols;
                            if lut_g.x_lut.len() < need_x {
                                lut_g.x_lut.resize(need_x, 0);
                            }
                            if raw_u && lut_g.sum_lut.len() < need_s {
                                lut_g.sum_lut.resize(need_s, 0);
                            }
                            let x_ptr = lut_g.x_lut.as_mut_ptr();
                            let s_ptr = lut_g.sum_lut.as_mut_ptr();
                            neon_dot::build_x_tw_lut_neon(
                                x_t0.as_ptr(),
                                x_t1.as_ptr(),
                                padded_cols,
                                x_ptr,
                                Some(s_ptr),
                            );
                            for (m_idx, layer) in layers.iter().enumerate() {
                                let rows = layer.mat.rows;
                                let rows_per_t = if (rows & 3) == 0 {
                                    ((rows + total - 1) / total + 3) & !3
                                } else {
                                    (rows + total - 1) / total
                                };
                                let r0 = tid * rows_per_t;
                                if r0 >= rows {
                                    continue;
                                }
                                let r1 = (r0 + rows_per_t).min(rows);
                                let out_chunk = std::slice::from_raw_parts_mut((out_addrs[m_idx] as *mut f32).add(r0), r1 - r0);
                                neon_dot::dispatch_g128_sdot_with_lut(
                                    layer, x_ptr, s_ptr, raw_u, x_t0, x_t1, x_scales, out_chunk, r0, r1,
                                );
                            }
                        });
                        return;
                    }
                    for (m_idx, layer) in layers.iter().enumerate() {
                        let rows = layer.mat.rows;
                        let rows_per_t = if (rows & 3) == 0 {
                            ((rows + total - 1) / total + 3) & !3
                        } else {
                            (rows + total - 1) / total
                        };
                        let r0 = tid * rows_per_t;
                        if r0 >= rows {
                            continue;
                        }
                        let r1 = (r0 + rows_per_t).min(rows);
                        let out_chunk = std::slice::from_raw_parts_mut((out_addrs[m_idx] as *mut f32).add(r0), r1 - r0);
                        matvec_htwist_dot_grouped_rows_prequant(
                            layer, x_t0, x_t1, x_scales, use_xside, out_chunk, r0, r1,
                        );
                    }
                });
                return;
            }
        }

        let use_xside = quantize_activation_grouped(
            first,
            x_f32,
            qmax,
            &mut sc_ref.x_work,
            &mut sc_ref.x_t0,
            &mut sc_ref.x_t1,
            &mut sc_ref.x_scales,
        );
        let x_t0 = &sc_ref.x_t0[..padded_cols];
        let x_t1 = if use_xside { &sc_ref.x_t1[..padded_cols] } else { x_t0 };
        let x_scales = &sc_ref.x_scales[..first.num_groups];

        crate::pool::parallel_run(n_threads, |tid, total| unsafe {
            for (m_idx, layer) in layers.iter().enumerate() {
                let rows = layer.mat.rows;
                let rows_per_t = (rows + total - 1) / total;
                let r0 = tid * rows_per_t;
                if r0 >= rows {
                    continue;
                }
                let r1 = (r0 + rows_per_t).min(rows);
                let out_chunk = std::slice::from_raw_parts_mut((out_addrs[m_idx] as *mut f32).add(r0), r1 - r0);
                matvec_htwist_dot_grouped_rows_prequant(
                    layer, x_t0, x_t1, x_scales, use_xside, out_chunk, r0, r1,
                );
            }
        });
    });
}

// =============================================================================
// Bit-Exact Power-of-Two Shift-Scale (`int64`) & Cross-Hardware Deterministic Math
// =============================================================================

/// Smallest exact power of two `2^e >= v` (returns `0.0` when `v <= 1e-15`).
/// Pure IEEE-754 bit manipulation; identical across Rust, Metal, and CUDA.
#[inline]
pub fn ceil_pow2_f32(v: f32) -> f32 {
    if v <= 1e-15 {
        return 0.0;
    }
    let bits = v.to_bits();
    let mant = bits & 0x007F_FFFF;
    let mut exp = (bits >> 23) & 0xFF;
    if mant != 0 {
        exp += 1;
    }
    if exp >= 254 {
        exp = 254;
    }
    f32::from_bits(exp << 23)
}

/// Snap an IEEE-754 scale to the nearest exact normal FP16 power of two (`2^-14 .. 2^15`, or `0`).
#[inline]
pub fn snap_nearest_pow2_f16(h: u16) -> u16 {
    let f = crate::q4k_baseline::f16_to_f32(h);
    if !f.is_finite() || f <= 0.0 {
        return 0;
    }
    let e = (f.log2().round() as i32).clamp(-14, 15);
    crate::q4k_baseline::f32_to_f16(f32::from_bits(((e + 127) as u32) << 23))
}

/// Snap an `f32` group scale to the nearest exact normal FP16 power of two (`2^-14 .. 2^15`, or `0.0`).
#[inline]
pub fn snap_nearest_pow2_f32(f: f32) -> f32 {
    if !f.is_finite() || f <= 0.0 {
        return 0.0;
    }
    let e = (f.log2().round() as i32).clamp(-14, 15);
    f32::from_bits(((e + 127) as u32) << 23)
}

/// Exact power-of-two scaling of a signed `int64` accumulator into `f32`:
/// `(acc as f32) * 2^exp` via pure normal power-of-two multiplies (0-ULP exact,
/// bit-identical across x86_64, AArch64, Metal, and CUDA).
#[inline]
pub fn ldexp_i64_f32(acc: i64, exp: i32) -> f32 {
    if acc == 0 {
        return 0.0;
    }
    let mut val = acc as f32;
    let mut e = exp;
    while e > 127 {
        val *= f32::from_bits((127u32 + 127u32) << 23);
        e -= 127;
    }
    while e < -126 {
        val *= f32::from_bits(1u32 << 23); // 2^-126
        e += 126;
    }
    val * f32::from_bits(((e + 127) as u32) << 23)
}

/// Bit-exact IEEE-754 `exp(x)` using pure non-FMA `f32` multiply/add/sub and Cody-Waite
/// degree-5 minimax reduction. Produces bit-identical `u32` outputs across Rust, Metal
/// (`fastMathEnabled = NO`), and CUDA (`__fadd_rn` / `__fmul_rn`).
#[inline]
pub fn expf_det(mut x: f32) -> f32 {
    if x < -88.0 {
        return 0.0;
    }
    if x > 88.0 {
        x = 88.0;
    }
    let kf = (x * 1.4426950408889634f32).round_ties_even();
    let n = kf as i32;
    let mut r = x - kf * 0.693359375f32;
    r = r + kf * 2.12194440e-4f32;
    let mut p = 1.38888889e-3f32;
    p = p * r + 8.33333333e-3f32;
    p = p * r + 4.16666667e-2f32;
    p = p * r + 1.66666667e-1f32;
    p = p * r + 5.00000000e-1f32;
    p = p * r + 1.0f32;
    p = p * r + 1.0f32;
    let mut e = n;
    while e > 127 {
        p *= f32::from_bits((127u32 + 127u32) << 23);
        e -= 127;
    }
    while e < -126 {
        p *= f32::from_bits(1u32 << 23);
        e += 126;
    }
    p * f32::from_bits(((e + 127) as u32) << 23)
}

impl HTwistGroupedDotMatrix {
    /// Snap all FP16 group scales in-place to nearest exact power-of-two exponents (`2^-14 .. 2^15`)
    /// for associative shift-only `int64` inter-group accumulation.
    pub fn snap_scales_pow2(&mut self) {
        for s in &mut self.group_scales {
            *s = snap_nearest_pow2_f32(*s);
        }
    }
}

/// Associative, bit-exact `int64` power-of-two shift-scale matrix-vector product.
///
/// Both weight group scales (stored as exact power-of-two FP16 values) and activation group scales
/// (`sc = ceil_pow2_f32(absmax / qmax)`) are exact powers of two `2^e`. Each group dot product
/// `d_g = sum(w_i * x_i)` is accumulated in exact integer arithmetic, shifted into a shared
/// fixed-point `int64` frame anchored at `e_base = max_g(e_w + e_x) - 30`, summed associatively
/// with zero floating-point rounding, and converted once via `ldexp_i64_f32`.
///
/// Produces bit-identical `f32` outputs (`0 ULP`) across x86_64, AArch64, Apple Metal, and NVIDIA CUDA.
pub fn matvec_htwist_dot_grouped_pow2_i64_par(
    layer: &HTwistGroupedDotMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    let rows = layer.mat.rows;
    assert_eq!(x_f32.len(), cols);
    assert_eq!(out.len(), rows);
    let padded_cols = layer.mat.num_blocks * DOT_BLOCK_WEIGHTS;
    let ng = layer.num_groups;
    let group_elems = layer.group_chunks * 4;
    let groups_per_block = DOT_BLOCK_WEIGHTS / group_elems;
    let qmax_f = qmax as f32;

    let mut x_work = x_f32.to_vec();
    if let Some(signs) = layer.rht_signs.as_deref() {
        apply_rht_forward_f32(&mut x_work, signs, layer.rht_block_size);
    }

    let mut x_q = vec![0i8; padded_cols];
    let mut x_exp = vec![i32::MIN; ng];
    for g in 0..ng {
        let base = g * group_elems;
        let mut amax = 0.0f32;
        for i in 0..group_elems {
            let av = x_work[base + i].abs();
            if av > amax {
                amax = av;
            }
        }
        let sc = ceil_pow2_f32(amax / qmax_f);
        if sc > 0.0 {
            let ex = ((sc.to_bits() >> 23) & 0xFF) as i32 - 127;
            x_exp[g] = ex;
            let inv_sc = f32::from_bits(((127 - ex) as u32) << 23);
            for i in 0..group_elems {
                let q = (x_work[base + i] * inv_sc).round_ties_even().clamp(-qmax_f, qmax_f) as i8;
                x_q[base + i] = q;
            }
        }
    }

    let nb = layer.mat.num_blocks;
    let qs_bpb = layer.mat.qs_bytes_per_block;
    let k_bits = layer.mat.k_bits;
    let blk_stride = layer.mat.block_stride;
    let x_q_ref: &[i8] = &x_q;
    let x_exp_ref: &[i32] = &x_exp;

    crate::pool::parallel_for_mut(out, 1, num_threads.max(1), |r0, r1, out_slice| {
        let mut w_blk = [0i8; DOT_BLOCK_WEIGHTS];
        let mut d_buf = vec![0i32; ng];
        let mut e_buf = vec![i32::MIN; ng];
        for r in r0..r1 {
            let mut e_max = i32::MIN;
            for b in 0..nb {
                let blk_slice = unsafe { std::slice::from_raw_parts(layer.block_ptr(r, b), blk_stride) };
                decode_block_i8(blk_slice, qs_bpb, k_bits, &mut w_blk);
                for h in 0..groups_per_block {
                    let g_idx = b * groups_per_block + h;
                    if g_idx >= ng {
                        break;
                    }
                    let ex = x_exp_ref[g_idx];
                    if ex == i32::MIN {
                        d_buf[g_idx] = 0;
                        e_buf[g_idx] = i32::MIN;
                        continue;
                    }
                    let ws_f = unsafe { layer.scale_at(r, g_idx) };
                    if ws_f <= 0.0 {
                        d_buf[g_idx] = 0;
                        e_buf[g_idx] = i32::MIN;
                        continue;
                    }
                    let ew = ((ws_f.to_bits() >> 23) & 0xFF) as i32 - 127;
                    let mut g_acc = 0i32;
                    let base = b * DOT_BLOCK_WEIGHTS + h * group_elems;
                    let w_off = h * group_elems;
                    for i in 0..group_elems {
                        g_acc += (w_blk[w_off + i] as i32) * (x_q_ref[base + i] as i32);
                    }
                    d_buf[g_idx] = g_acc;
                    if g_acc != 0 {
                        let eg = ew + ex;
                        e_buf[g_idx] = eg;
                        if eg > e_max {
                            e_max = eg;
                        }
                    } else {
                        e_buf[g_idx] = i32::MIN;
                    }
                }
            }
            if e_max == i32::MIN {
                out_slice[r - r0] = 0.0;
                continue;
            }
            let e_base = e_max - 30;
            let mut acc_i64 = 0i64;
            for g_idx in 0..ng {
                let dg = d_buf[g_idx];
                let eg = e_buf[g_idx];
                if dg == 0 || eg == i32::MIN {
                    continue;
                }
                let sh = eg - e_base;
                let term = if sh >= 0 {
                    (dg as i64) << (sh as u32)
                } else {
                    let rsh = (-sh) as u32;
                    if rsh < 63 {
                        (dg as i64) >> rsh
                    } else {
                        0
                    }
                };
                acc_i64 += term;
            }
            out_slice[r - r0] = ldexp_i64_f32(acc_i64, e_base);
        }
    });
}

#[cfg(test)]
mod oct15_cpu_tests {
    use super::*;
    use twindragon_core::{pack_oct15_c2g_pair, pack_oct15_c3g_pair};

    #[test]
    fn test_oct15_c2g_c3g_cpu_parity() {
        let rows = 64usize;
        let cols = 512usize;
        let ch = cols / 4;
        let x: Vec<f32> = (0..cols).map(|i| (((i * 37 + 11) % 200) as f32 - 100.0) * 0.01).collect();
        let x_b4: Vec<Vec<f32>> = (0..4)
            .map(|b| (0..cols).map(|i| (((i * (29 + b * 7) + 13) % 200) as f32 - 100.0) * 0.01).collect())
            .collect();
        for &k_bits in &[K_BITS_C2G_O15, K_BITS_C3G_O15] {
            for &gc in &[32usize, 8usize] {
                let ng = ch / gc;
                let sc: Vec<f64> = (0..rows * ng).map(|i| 0.005 + ((i * 19 + 5) % 17) as f64 * 0.002).collect();
                let n_pairs = rows * (ch / 2);
                let pairs: Vec<u32> = (0..n_pairs)
                    .map(|i| {
                        let h0 = ((i * 17 + 3) % 128) as u8;
                        let h1 = ((i * 31 + 7) % 128) as u8;
                        let d0 = (i & 3) as u8;
                        if k_bits == K_BITS_C2G_O15 {
                            pack_oct15_c2g_pair(h0, h1, d0, ((i >> 2) & 3) as u8, ((i >> 4) & 3) as u8)
                        } else {
                            pack_oct15_c3g_pair(h0, h1, d0, ((i >> 2) & 15) as u8, ((i >> 6) & 15) as u8)
                        }
                    })
                    .collect();
                let layer = HTwistGroupedDotMatrix::from_oct15_glued_pairs(&pairs, rows, ch, k_bits, gc, &sc, None, 0);

                // Verify decode_rows_f32_raw matches scalar decode_block_i8
                let mut dec_simd = vec![0.0f32; rows * cols];
                layer.decode_rows_f32_raw(0, rows, &mut dec_simd);
                let mut w_blk = [0i8; DOT_BLOCK_WEIGHTS];
                let ge = gc * 4;
                let gpb = DOT_BLOCK_CHUNKS / gc;
                for r in 0..rows {
                    for b in 0..layer.mat.num_blocks {
                        let blk = unsafe { std::slice::from_raw_parts(layer.block_ptr(r, b), layer.mat.block_stride) };
                        decode_block_i8(blk, layer.mat.qs_bytes_per_block, k_bits, &mut w_blk);
                        for h in 0..gpb {
                            let g_idx = b * gpb + h;
                            let ws = unsafe { layer.scale_at(r, g_idx) };
                            for i in 0..ge {
                                let exp = (w_blk[h * ge + i] as f32) * ws;
                                let got = dec_simd[r * cols + g_idx * ge + i];
                                assert!(
                                    (got - exp).abs() < 1e-6,
                                    "decode_rows_f32 mismatch k={k_bits} gc={gc} r={r} g={g_idx} i={i}: got={got} exp={exp}"
                                );
                            }
                        }
                    }
                }

                // Verify matvec B=1 and matmat B=4 against exact quantized scalar reference
                let mut x_work = Vec::new();
                let mut x_t0 = Vec::new();
                let mut x_t1 = Vec::new();
                let mut x_sc = Vec::new();
                quantize_grouped_activation_into(&layer, &x, 127, &mut x_work, &mut x_t0, &mut x_t1, &mut x_sc);
                let mut y_ref = vec![0.0f32; rows];
                for r in 0..rows {
                    let mut sum = 0.0f32;
                    for b in 0..layer.mat.num_blocks {
                        let blk = unsafe { std::slice::from_raw_parts(layer.block_ptr(r, b), layer.mat.block_stride) };
                        decode_block_i8(blk, layer.mat.qs_bytes_per_block, k_bits, &mut w_blk);
                        for h in 0..gpb {
                            let g_idx = b * gpb + h;
                            let mut acc = 0i32;
                            let base = g_idx * ge;
                            for i in 0..ge {
                                acc += (w_blk[h * ge + i] as i32) * (x_t0[base + i] as i32);
                            }
                            let ws = unsafe { layer.scale_at(r, g_idx) };
                            sum += (acc as f32) * ws * x_sc[g_idx];
                        }
                    }
                    y_ref[r] = sum;
                }
                let mut y_fast = vec![0.0f32; rows];
                matvec_htwist_dot_grouped_par(&layer, &x, &mut y_fast, 127, 4);
                let max_d = y_ref.iter().zip(y_fast.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(max_d < 1e-4, "matvec B=1 mismatch k={k_bits} gc={gc}: max_diff={max_d}");

                let xb_refs: Vec<&[f32]> = x_b4.iter().map(|v| v.as_slice()).collect();
                let mut yb_fast: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 4];
                let mut yb_refs: Vec<&mut [f32]> = yb_fast.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_par(&layer, &xb_refs, &mut yb_refs, 127, 4);
                for b in 0..4 {
                    let mut y_single = vec![0.0f32; rows];
                    matvec_htwist_dot_grouped_par(&layer, &x_b4[b], &mut y_single, 127, 4);
                    let md = y_single.iter().zip(yb_fast[b].iter()).map(|(u, v)| (u - v).abs()).fold(0.0f32, f32::max);
                    assert!(md < 1e-4, "matmat B=4 mismatch k={k_bits} gc={gc} b={b}: max_diff={md}");
                }
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_oct15_cpu_ab_4096() {
        use std::time::Instant;
        let rows = 4096usize;
        let cols = 4096usize;
        let gc = 32usize;
        let threads = 8usize;
        let x = vec![0.25f32; cols];
        let mut y = vec![0.0f32; rows];
        let xb: Vec<&[f32]> = vec![&x; 64];
        let mut yb: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 64];

        let make_cpu_layer = |k_bits: u8| -> HTwistGroupedDotMatrix {
            let ch = cols / 4;
            let ng_l = ch / gc;
            let sc = vec![0.01f64; rows * ng_l];
            if k_bits == K_BITS_F24 || k_bits == K_BITS_F600 {
                let mod_n = if k_bits == K_BITS_F24 { 64usize } else { 256usize };
                let idx: Vec<u8> = (0..rows * ch).map(|i| ((i * 17 + 3) % mod_n) as u8).collect();
                HTwistGroupedDotMatrix::from_polytope_indices(&idx, rows, ch, k_bits, gc, &sc, None, 0)
            } else if k_bits == K_BITS_C2G_O15 || k_bits == K_BITS_C3G_O15 {
                let n_pairs = rows * (ch / 2);
                let pairs: Vec<u32> = (0..n_pairs)
                    .map(|i| {
                        let h0 = ((i * 17 + 3) % 121) as u8;
                        let h1 = ((i * 31 + 7) % 121) as u8;
                        let d0 = (i & 3) as u8;
                        if k_bits == K_BITS_C2G_O15 {
                            pack_oct15_c2g_pair(h0, h1, d0, ((i >> 2) & 3) as u8, ((i >> 4) & 3) as u8)
                        } else {
                            pack_oct15_c3g_pair(h0, h1, d0, ((i >> 2) & 15) as u8, ((i >> 6) & 15) as u8)
                        }
                    })
                    .collect();
                HTwistGroupedDotMatrix::from_oct15_glued_pairs(&pairs, rows, ch, k_bits, gc, &sc, None, 0)
            } else {
                let syms: Vec<HTwistSymbol> = (0..rows * ch)
                    .map(|i| HTwistSymbol::from_odd_coords([1, -1, 1, -1], (i & 1) as u8, k_bits))
                    .collect();
                HTwistGroupedDotMatrix::from_parts(&syms, rows, ch, k_bits, gc, &sc, None, 0)
            }
        };

        for (name, k) in [
            ("F24 (1.63 bpw)", K_BITS_F24),
            ("F600 (2.13 bpw)", K_BITS_F600),
            ("H2 (2.38 bpw)", 2u8),
            ("Td-C2g-O15 (2.63)", K_BITS_C2G_O15),
            ("Td-C3g-O15 (3.13)", K_BITS_C3G_O15),
            ("H3 (3.38 bpw)", 3u8),
        ] {
            let lyr = make_cpu_layer(k);
            let bytes = (lyr.mat.data.len() + lyr.group_scales.len() * 2) as f64;
            for _ in 0..5 {
                matvec_htwist_dot_grouped_par(&lyr, &x, &mut y, 127, threads);
            }
            let iters = 60;
            let t0 = Instant::now();
            for _ in 0..iters {
                matvec_htwist_dot_grouped_par(&lyr, &x, &mut y, 127, threads);
            }
            let ms_dec = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gbs = (bytes / 1e9) / (ms_dec / 1000.0);

            let mut yrefs: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
            matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs], threads);
            let iters_pf = 10;
            let t1 = Instant::now();
            for _ in 0..iters_pf {
                let mut yrefs2: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs2], threads);
            }
            let ms_pf = t1.elapsed().as_secs_f64() * 1000.0 / iters_pf as f64;
            let gflops = (2.0 * 64.0 * rows as f64 * cols as f64 / 1e9) / (ms_pf / 1000.0);
            eprintln!("  {name:20}: decode B=1 {ms_dec:6.3} ms ({gbs:6.1} GB/s) | AMX B=64 {ms_pf:6.2} ms ({gflops:7.1} GFLOP/s)");
        }
    }
}

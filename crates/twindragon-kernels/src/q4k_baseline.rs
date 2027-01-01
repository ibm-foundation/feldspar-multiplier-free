// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Authentic `llama.cpp` `Q4_K` (4.50 bpw), `Q6_K` (6.56 bpw), and `Q8_K` baseline implementation
//! for apples-to-apples quality and AVX2 speed comparisons against Twindragon.
//!
//! Layout matches `ggml-quants.h` byte-for-byte:
//! - `BlockQ4K`: 144 bytes per 256 weights (`d: f16`, `dmin: f16`, `scales: [u8; 12]`, `qs: [u8; 128]`)
//! - `BlockQ6K`: 210 bytes per 256 weights (`ql: [u8; 128]`, `qh: [u8; 64]`, `scales: [i8; 16]`, `d: f16`)
//! - `BlockQ8K`: 292 bytes per 256 activations (`d: f32`, `qs: [i8; 256]`, `bsums: [i16; 16]`)

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

pub const QK_K: usize = 256;

/// Exact 144-byte `block_q4_K` super-block (4.50 bits/weight).
#[derive(Copy, Clone)]
#[repr(C)]
pub struct BlockQ4K {
    pub d: u16,           // IEEE 754 binary16
    pub dmin: u16,        // IEEE 754 binary16
    pub scales: [u8; 12], // 8x 6-bit scales + 8x 6-bit mins
    pub qs: [u8; 128],    // 256x 4-bit nibbles (4 groups of 64: low32 / high32)
}

/// Exact 210-byte `block_q6_K` super-block (6.5625 bits/weight).
#[derive(Copy, Clone)]
#[repr(C)]
pub struct BlockQ6K {
    pub ql: [u8; 128],
    pub qh: [u8; 64],
    pub scales: [i8; 16],
    pub d: u16,
}

/// Exact `block_q8_K` activation super-block for `Q4_K × Q8_K` dot product.
#[derive(Copy, Clone)]
#[repr(C, align(32))]
pub struct BlockQ8K {
    pub d: f32,
    pub qs: [i8; 256],
    pub bsums: [i16; 16],
}

/// IEEE 754 f32 -> f16 (round-to-nearest-even).
#[inline]
pub fn f32_to_f16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    if exp <= 0 {
        if exp < -10 {
            return sign;
        }
        let shift = (14 - exp) as u32;
        let sig = mant | 0x0080_0000;
        let half = 1u32 << (shift - 1);
        let lsb = (sig >> shift) & 1;
        let m = (sig + (half - 1) + lsb) >> shift;
        return sign | (m as u16);
    } else if exp >= 31 {
        return sign | 0x7C00;
    }
    let rounded = (mant + 0x0000_0FFF + ((mant >> 13) & 1)) >> 13;
    if rounded == 0x0400 {
        sign | (((exp + 1) as u16) << 10)
    } else {
        sign | ((exp as u16) << 10) | (rounded as u16)
    }
}

/// IEEE 754 f16 -> f32.
#[inline]
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        // Subnormal
        let mut m = mant;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        let bits = sign | (((e + 127) as u32) << 23) | (m << 13);
        f32::from_bits(bits)
    } else if exp == 31 {
        f32::from_bits(sign | 0x7F80_0000 | (mant << 13))
    } else {
        let bits = sign | (((exp - 15 + 127) as u32) << 23) | (mant << 13);
        f32::from_bits(bits)
    }
}

/// Exact `ggml` `get_scale_min_k4` bit unpacking.
#[inline]
pub fn get_scale_min_k4(j: usize, q: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        let d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        let m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
        (d, m)
    }
}

/// Pack 8 scales (0..63) and 8 mins (0..63) into `llama.cpp`'s 12-byte format.
fn pack_scale_min_k4(sc: &[u8; 8], m: &[u8; 8]) -> [u8; 12] {
    let mut out = [0u8; 12];
    for j in 0..4 {
        out[j] = (sc[j] & 63) | ((sc[j + 4] & 0x30) << 2);
        out[j + 4] = (m[j] & 63) | ((m[j + 4] & 0x30) << 2);
        out[j + 8] = (sc[j + 4] & 0x0F) | ((m[j + 4] & 0x0F) << 4);
    }
    out
}

/// Authentic `llama.cpp` `make_qkx2_quants` MSE-optimal 4-bit asymmetric sub-block quantizer
/// (with optional importance weights `iw` matching `imatrix`!).
fn make_q4_subblock(x: &[f64], iw: Option<&[f64]>) -> (f64, f64, [u8; 32]) {
    let n = 32usize;
    let nmax = 15.0f64;
    let mut xmin = x[0];
    let mut xmax = x[0];
    let mut sum_w = 0.0f64;
    let mut sum_x = 0.0f64;
    for i in 0..n {
        if x[i] < xmin {
            xmin = x[i];
        }
        if x[i] > xmax {
            xmax = x[i];
        }
        let wi = iw.map(|v| v[i]).unwrap_or(1.0);
        sum_w += wi;
        sum_x += wi * x[i];
    }
    if xmin > 0.0 {
        xmin = 0.0;
    }
    if xmax <= xmin + 1e-15 {
        return (0.0, -xmin, [0u8; 32]);
    }

    let iscale = nmax / (xmax - xmin);
    let scale = 1.0 / iscale;
    let mut l = [0u8; 32];
    let mut best_l = [0u8; 32];
    let mut best_mad = f64::INFINITY;
    let mut best_scale = scale;
    let mut best_min = -xmin;

    // Grid search over clipping factor just like llama.cpp's make_qkx2_quants (rmin=-0.5, rdelta=0.1, nstep=15)
    for is in -5..=10 {
        let test_scale = (nmax + 0.1 * (is as f64)) / (xmax - xmin);
        let mut s = 1.0 / test_scale;
        let mut cur_min = xmin;
        // 2 iterations of weighted least-squares refinement
        for _ in 0..2 {
            let inv_s = if s > 1e-15 { 1.0 / s } else { 0.0 };
            let mut sum_l = 0.0;
            let mut sum_l2 = 0.0;
            let mut sum_xl = 0.0;
            for i in 0..n {
                let q = ((x[i] - cur_min) * inv_s).round().clamp(0.0, nmax);
                l[i] = q as u8;
                let wi = iw.map(|v| v[i]).unwrap_or(1.0);
                sum_l += wi * q;
                sum_l2 += wi * q * q;
                sum_xl += wi * x[i] * q;
            }
            let det = sum_w * sum_l2 - sum_l * sum_l;
            if det > 1e-12 {
                let new_s = (sum_w * sum_xl - sum_x * sum_l) / det;
                let new_min = (sum_l2 * sum_x - sum_l * sum_xl) / det;
                if new_s > 0.0 && new_min <= 0.0 {
                    s = new_s;
                    cur_min = new_min;
                }
            }
        }
        let mut err = 0.0;
        for i in 0..n {
            let wi = iw.map(|v| v[i]).unwrap_or(1.0);
            let d = x[i] - (s * (l[i] as f64) + cur_min);
            err += wi * d * d;
        }
        if err < best_mad {
            best_mad = err;
            best_l = l;
            best_scale = s;
            best_min = -cur_min;
        }
    }
    let _ = iscale;
    (best_scale, best_min.max(0.0), best_l)
}

/// Quantized `Q4_K` matrix (`cols` divisible by 256).
#[derive(Clone)]
pub struct Q4KMatrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks: Vec<BlockQ4K>,
}

impl Q4KMatrix {
    /// Quantize a dense `[rows x cols]` weight matrix to `llama.cpp`'s `Q4_K` (4.50 bpw).
    /// Optionally accepts per-column importance weights `imatrix` (e.g., `diag(H)`).
    pub fn quantize(w: &[f64], rows: usize, cols: usize, imatrix: Option<&[f64]>) -> Self {
        assert_eq!(cols % QK_K, 0, "Q4_K requires cols divisible by 256");
        let nb = cols / QK_K;
        let zero_blk = BlockQ4K {
            d: 0,
            dmin: 0,
            scales: [0; 12],
            qs: [0; 128],
        };
        let mut blocks = vec![zero_blk; rows * nb];
        let threads = if rows >= 64 { 4usize } else { 1usize };
        let rows_per_t = (rows + threads - 1) / threads;

        std::thread::scope(|s| {
            let mut rest = blocks.as_mut_slice();
            for t in 0..threads {
                let r0 = t * rows_per_t;
                if r0 >= rows {
                    break;
                }
                let r1 = (r0 + rows_per_t).min(rows);
                let (dst_chunk, next_rest) = rest.split_at_mut((r1 - r0) * nb);
                rest = next_rest;
                s.spawn(move || {
                    for local_r in 0..(r1 - r0) {
                        let r = r0 + local_r;
                        let row = &w[r * cols..(r + 1) * cols];
                        for b in 0..nb {
                            let blk_w = &row[b * QK_K..(b + 1) * QK_K];
                            let mut scales_f = [0.0f64; 8];
                            let mut mins_f = [0.0f64; 8];
                            let mut ls = [[0u8; 32]; 8];
                            let mut max_sc = 0.0f64;
                            let mut max_min = 0.0f64;

                            for j in 0..8 {
                                let sub_w = &blk_w[j * 32..(j + 1) * 32];
                                let sub_iw = imatrix
                                    .map(|im| &im[b * QK_K + j * 32..b * QK_K + (j + 1) * 32]);
                                let (sc, mn, q) = make_q4_subblock(sub_w, sub_iw);
                                scales_f[j] = sc;
                                mins_f[j] = mn;
                                ls[j] = q;
                                if sc > max_sc {
                                    max_sc = sc;
                                }
                                if mn > max_min {
                                    max_min = mn;
                                }
                            }

                            let d_h = f32_to_f16((max_sc / 63.0) as f32);
                            let dmin_h = f32_to_f16((max_min / 63.0) as f32);
                            let d_eff = f16_to_f32(d_h) as f64;
                            let dmin_eff = f16_to_f32(dmin_h) as f64;

                            let mut sc_q = [0u8; 8];
                            let mut m_q = [0u8; 8];
                            for j in 0..8 {
                                sc_q[j] = if d_eff > 1e-15 {
                                    (scales_f[j] / d_eff).round().clamp(0.0, 63.0) as u8
                                } else {
                                    0
                                };
                                m_q[j] = if dmin_eff > 1e-15 {
                                    (mins_f[j] / dmin_eff).round().clamp(0.0, 63.0) as u8
                                } else {
                                    0
                                };
                            }

                            for j in 0..8 {
                                let sc = d_eff * (sc_q[j] as f64);
                                let mn = dmin_eff * (m_q[j] as f64);
                                let inv_sc = if sc > 1e-15 { 1.0 / sc } else { 0.0 };
                                let sub_w = &blk_w[j * 32..(j + 1) * 32];
                                for i in 0..32 {
                                    ls[j][i] = ((sub_w[i] + mn) * inv_sc).round().clamp(0.0, 15.0) as u8;
                                }
                            }

                            let mut qs = [0u8; 128];
                            for g in 0..4 {
                                let lo = &ls[2 * g];
                                let hi = &ls[2 * g + 1];
                                for i in 0..32 {
                                    qs[g * 32 + i] = (lo[i] & 0x0F) | ((hi[i] & 0x0F) << 4);
                                }
                            }

                            dst_chunk[local_r * nb + b] = BlockQ4K {
                                d: d_h,
                                dmin: dmin_h,
                                scales: pack_scale_min_k4(&sc_q, &m_q),
                                qs,
                            };
                        }
                    }
                });
            }
        });

        Self { rows, cols, blocks }
    }

    pub fn byte_size(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<BlockQ4K>()
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_size() * 8) as f64 / ((self.rows * self.cols) as f64)
    }

    pub fn dequantize(&self) -> Vec<f64> {
        let nb = self.cols / QK_K;
        let mut out = vec![0.0f64; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..nb {
                let blk = &self.blocks[r * nb + b];
                let d = f16_to_f32(blk.d) as f64;
                let dmin = f16_to_f32(blk.dmin) as f64;
                let dst = &mut out[r * self.cols + b * QK_K..r * self.cols + (b + 1) * QK_K];
                for g in 0..4 {
                    let (sc0, m0) = get_scale_min_k4(2 * g, &blk.scales);
                    let (sc1, m1) = get_scale_min_k4(2 * g + 1, &blk.scales);
                    let d0 = d * (sc0 as f64);
                    let dm0 = dmin * (m0 as f64);
                    let d1 = d * (sc1 as f64);
                    let dm1 = dmin * (m1 as f64);
                    for i in 0..32 {
                        let byte = blk.qs[g * 32 + i];
                        dst[g * 64 + i] = d0 * ((byte & 0x0F) as f64) - dm0;
                        dst[g * 64 + 32 + i] = d1 * ((byte >> 4) as f64) - dm1;
                    }
                }
            }
        }
        out
    }
}

/// Quantized `Q6_K` matrix (6.5625 bpw) used in `Q4_K_M` for sensitive tensors (`attn_v`, `ffn_down`).
#[derive(Clone)]
pub struct Q6KMatrix {
    pub rows: usize,
    pub cols: usize,
    pub blocks: Vec<BlockQ6K>,
}

impl Q6KMatrix {
    pub fn quantize(w: &[f64], rows: usize, cols: usize) -> Self {
        assert_eq!(cols % QK_K, 0);
        let nb = cols / QK_K;
        let mut blocks = Vec::with_capacity(rows * nb);
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            for b in 0..nb {
                let blk_w = &row[b * QK_K..(b + 1) * QK_K];
                let mut sub_scales = [0.0f64; 16];
                let mut max_s = 0.0f64;
                for j in 0..16 {
                    let mut amax = 0.0f64;
                    for i in 0..16 {
                        let v = blk_w[j * 16 + i].abs();
                        if v > amax {
                            amax = v;
                        }
                    }
                    let s = amax / 31.0;
                    sub_scales[j] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let d_h = f32_to_f16((max_s / 127.0) as f32);
                let d = f16_to_f32(d_h) as f64;
                let mut scales = [0i8; 16];
                let mut qs = [0i8; 256];
                for j in 0..16 {
                    let sq = if d > 1e-15 {
                        (sub_scales[j] / d).round().clamp(-127.0, 127.0) as i8
                    } else {
                        0
                    };
                    scales[j] = sq;
                    let eff = d * (sq as f64);
                    let inv = if eff.abs() > 1e-15 { 1.0 / eff } else { 0.0 };
                    for i in 0..16 {
                        let q = (blk_w[j * 16 + i] * inv).round().clamp(-32.0, 31.0) as i8;
                        qs[j * 16 + i] = q + 32; // stored unsigned 0..63
                    }
                }
                let mut ql = [0u8; 128];
                let mut qh = [0u8; 64];
                for i in 0..128 {
                    let q0 = qs[2 * i] as u8;
                    let q1 = qs[2 * i + 1] as u8;
                    ql[i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
                }
                for i in 0..64 {
                    let q0 = (qs[4 * i] as u8) >> 4;
                    let q1 = (qs[4 * i + 1] as u8) >> 4;
                    let q2 = (qs[4 * i + 2] as u8) >> 4;
                    let q3 = (qs[4 * i + 3] as u8) >> 4;
                    qh[i] = q0 | (q1 << 2) | (q2 << 4) | (q3 << 6);
                }
                blocks.push(BlockQ6K {
                    ql,
                    qh,
                    scales,
                    d: d_h,
                });
            }
        }
        Self { rows, cols, blocks }
    }

    pub fn byte_size(&self) -> usize {
        self.blocks.len() * std::mem::size_of::<BlockQ6K>()
    }

    pub fn bits_per_weight(&self) -> f64 {
        (self.byte_size() * 8) as f64 / ((self.rows * self.cols) as f64)
    }

    pub fn dequantize(&self) -> Vec<f64> {
        let nb = self.cols / QK_K;
        let mut out = vec![0.0f64; self.rows * self.cols];
        for r in 0..self.rows {
            for b in 0..nb {
                let blk = &self.blocks[r * nb + b];
                let d = f16_to_f32(blk.d) as f64;
                let dst = &mut out[r * self.cols + b * QK_K..r * self.cols + (b + 1) * QK_K];
                for i in 0..256 {
                    let ql_val = if (i & 1) == 0 {
                        blk.ql[i >> 1] & 0x0F
                    } else {
                        blk.ql[i >> 1] >> 4
                    };
                    let qh_val = (blk.qh[i >> 2] >> (2 * (i & 3))) & 0x03;
                    let q = ((ql_val | (qh_val << 4)) as i32) - 32;
                    let sc = blk.scales[i >> 4] as f64;
                    dst[i] = d * sc * (q as f64);
                }
            }
        }
        out
    }
}

/// Quantize an activation vector `x: &[f32]` into `Q8_K` super-blocks (exact `llama.cpp` format).
pub fn quantize_q8_k(x: &[f32]) -> Vec<BlockQ8K> {
    assert_eq!(x.len() % QK_K, 0);
    let nb = x.len() / QK_K;
    let mut out = Vec::with_capacity(nb);
    for b in 0..nb {
        let slice = &x[b * QK_K..(b + 1) * QK_K];
        let mut amax = 0.0f32;
        for &v in slice {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let d = amax / 127.0;
        let inv_d = if d > 1e-15 { 1.0 / d } else { 0.0 };
        let mut qs = [0i8; 256];
        let mut bsums = [0i16; 16];
        for g in 0..16 {
            let mut s = 0i16;
            for i in 0..16 {
                let q = (slice[g * 16 + i] * inv_d).round().clamp(-127.0, 127.0) as i8;
                qs[g * 16 + i] = q;
                s += q as i16;
            }
            bsums[g] = s;
        }
        out.push(BlockQ8K { d, qs, bsums });
    }
    out
}

/// Authentic AVX2 `llama.cpp`-style `Q4_K × Q8_K` matrix-vector product (`vpmaddubsw` + `vpmaddwd`).
#[cfg(target_arch = "x86_64")]
pub fn matvec_q4k_q8k_avx2(mat: &Q4KMatrix, x: &[BlockQ8K], out: &mut [f32]) {
    assert_eq!(mat.cols / QK_K, x.len());
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    unsafe {
        matvec_q4k_q8k_avx2_slice(mat, x, out, 0, mat.rows);
    }
}

/// Multi-threaded AVX2 `Q4_K × Q8_K` matrix-vector product.
#[cfg(target_arch = "x86_64")]
pub fn matvec_q4k_q8k_avx2_par(
    mat: &Q4KMatrix,
    x: &[BlockQ8K],
    out: &mut [f32],
    num_threads: usize,
) {
    assert_eq!(mat.cols / QK_K, x.len());
    assert_eq!(out.len(), mat.rows);
    assert!(is_x86_feature_detected!("avx2"));
    let threads = num_threads.max(1).min(mat.rows.max(1));
    if threads == 1 {
        unsafe {
            matvec_q4k_q8k_avx2_slice(mat, x, out, 0, mat.rows);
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
            s.spawn(move || unsafe {
                matvec_q4k_q8k_avx2_slice_out(mat, x, out_chunk, r0, r1);
            });
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_q4k_q8k_avx2_slice(
    mat: &Q4KMatrix,
    x: &[BlockQ8K],
    out: &mut [f32],
    r0: usize,
    r1: usize,
) {
    matvec_q4k_q8k_avx2_slice_out(mat, x, &mut out[r0..r1], r0, r1);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn matvec_q4k_q8k_avx2_slice_out(
    mat: &Q4KMatrix,
    x: &[BlockQ8K],
    out_slice: &mut [f32],
    r0: usize,
    r1: usize,
) {
    let nb = mat.cols / QK_K;
    let m4 = _mm256_set1_epi8(0x0F);
    let ones16 = _mm256_set1_epi16(1);

    for r in r0..r1 {
        let row_blks = &mat.blocks[r * nb..(r + 1) * nb];
        let mut acc_f = _mm256_setzero_ps();
        let mut sum_min_f = 0.0f32;

        for b in 0..nb {
            let blk = &row_blks[b];
            let xb = &x[b];
            let d = f16_to_f32(blk.d) * xb.d;
            let dmin = f16_to_f32(blk.dmin) * xb.d;

            // Unpack 8 scales & 8 mins
            let mut sc = [0u8; 8];
            let mut m = [0u8; 8];
            for j in 0..4 {
                sc[j] = blk.scales[j] & 63;
                m[j] = blk.scales[j + 4] & 63;
                sc[j + 4] = (blk.scales[j + 8] & 0x0F) | ((blk.scales[j] >> 6) << 4);
                m[j + 4] = (blk.scales[j + 8] >> 4) | ((blk.scales[j + 4] >> 6) << 4);
            }

            // Min term via Q8_K bsums
            let mut m_sum = 0i32;
            for j in 0..8 {
                let bsum = (xb.bsums[2 * j] as i32) + (xb.bsums[2 * j + 1] as i32);
                m_sum += (m[j] as i32) * bsum;
            }
            sum_min_f += dmin * (m_sum as f32);

            // 4 groups of 64 weights (32 low nibbles + 32 high nibbles)
            let mut block_acc_i32 = _mm256_setzero_si256();
            for g in 0..4 {
                let qbytes = _mm256_loadu_si256(blk.qs.as_ptr().add(g * 32) as *const __m256i);
                let q_lo = _mm256_and_si256(qbytes, m4);
                let q_hi = _mm256_and_si256(_mm256_srli_epi16(qbytes, 4), m4);

                let x_lo = _mm256_loadu_si256(xb.qs.as_ptr().add(g * 64) as *const __m256i);
                let x_hi = _mm256_loadu_si256(xb.qs.as_ptr().add(g * 64 + 32) as *const __m256i);

                // Unsigned q4 * signed q8 -> i16 pairs -> i32 via madd_epi16
                let p_lo = _mm256_madd_epi16(_mm256_maddubs_epi16(q_lo, x_lo), ones16);
                let p_hi = _mm256_madd_epi16(_mm256_maddubs_epi16(q_hi, x_hi), ones16);

                let sc_lo = _mm256_set1_epi32(sc[2 * g] as i32);
                let sc_hi = _mm256_set1_epi32(sc[2 * g + 1] as i32);

                block_acc_i32 = _mm256_add_epi32(
                    block_acc_i32,
                    _mm256_add_epi32(
                        _mm256_mullo_epi32(p_lo, sc_lo),
                        _mm256_mullo_epi32(p_hi, sc_hi),
                    ),
                );
            }

            let d_vec = _mm256_set1_ps(d);
            acc_f = _mm256_add_ps(acc_f, _mm256_mul_ps(d_vec, _mm256_cvtepi32_ps(block_acc_i32)));
        }

        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc_f);
        let sum: f32 = buf.iter().sum();
        out_slice[r - r0] = sum - sum_min_f;
    }
}

/// Authentic `Q6_K × Q8_K` matrix-vector product (multi-threaded) used for `Q4_K_M`'s upgraded layers.
pub fn matvec_q6k_q8k_par(
    mat: &Q6KMatrix,
    x: &[BlockQ8K],
    out: &mut [f32],
    num_threads: usize,
) {
    assert_eq!(mat.cols / QK_K, x.len());
    assert_eq!(out.len(), mat.rows);
    let nb = mat.cols / QK_K;
    crate::pool::parallel_for_mut(out, 1, num_threads, |r0, r1, out_chunk| {
        for r in r0..r1 {
            let row_blks = &mat.blocks[r * nb..(r + 1) * nb];
            let mut sum_f = 0.0f32;
            for b in 0..nb {
                let blk = &row_blks[b];
                let xb = &x[b];
                let d = f16_to_f32(blk.d) * xb.d;
                let mut block_sum = 0i32;
                for j in 0..16 {
                    let mut sub_sum = 0i32;
                    let base = j * 16;
                    for i in 0..16 {
                        let idx = base + i;
                        let ql_val = if (idx & 1) == 0 {
                            blk.ql[idx >> 1] & 0x0F
                        } else {
                            blk.ql[idx >> 1] >> 4
                        };
                        let qh_val = (blk.qh[idx >> 2] >> (2 * (idx & 3))) & 0x03;
                        let q = ((ql_val | (qh_val << 4)) as i32) - 32;
                        sub_sum += q * (xb.qs[idx] as i32);
                    }
                    block_sum += sub_sum * (blk.scales[j] as i32);
                }
                sum_f += d * (block_sum as f32);
            }
            out_chunk[r - r0] = sum_f;
        }
    });
}

/// Portable scalar `Q4_K × Q8_K` matrix-vector product (multi-threaded).
pub fn matvec_q4k_q8k_scalar_par(
    mat: &Q4KMatrix,
    x: &[BlockQ8K],
    out: &mut [f32],
    num_threads: usize,
) {
    assert_eq!(mat.cols / QK_K, x.len());
    assert_eq!(out.len(), mat.rows);
    let nb = mat.cols / QK_K;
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
            s.spawn(move || {
                for r in r0..r1 {
                    let row_blks = &mat.blocks[r * nb..(r + 1) * nb];
                    let mut sum_f = 0.0f32;
                    for b in 0..nb {
                        let blk = &row_blks[b];
                        let xb = &x[b];
                        let d = f16_to_f32(blk.d) * xb.d;
                        let dmin = f16_to_f32(blk.dmin) * xb.d;

                        let mut sc = [0u8; 8];
                        let mut m = [0u8; 8];
                        for j in 0..4 {
                            sc[j] = blk.scales[j] & 63;
                            m[j] = blk.scales[j + 4] & 63;
                            sc[j + 4] = (blk.scales[j + 8] & 0x0F) | ((blk.scales[j] >> 6) << 4);
                            m[j + 4] = (blk.scales[j + 8] >> 4) | ((blk.scales[j + 4] >> 6) << 4);
                        }

                        let mut m_sum = 0i32;
                        for j in 0..8 {
                            let bsum = (xb.bsums[2 * j] as i32) + (xb.bsums[2 * j + 1] as i32);
                            m_sum += (m[j] as i32) * bsum;
                        }

                        let mut block_acc_i32 = 0i32;
                        for g in 0..4 {
                            let mut s_lo = 0i32;
                            let mut s_hi = 0i32;
                            for i in 0..32 {
                                let byte = blk.qs[g * 32 + i];
                                s_lo += ((byte & 0x0F) as i32) * (xb.qs[g * 64 + i] as i32);
                                s_hi += ((byte >> 4) as i32) * (xb.qs[g * 64 + 32 + i] as i32);
                            }
                            block_acc_i32 +=
                                s_lo * (sc[2 * g] as i32) + s_hi * (sc[2 * g + 1] as i32);
                        }
                        sum_f += d * (block_acc_i32 as f32) - dmin * (m_sum as f32);
                    }
                    out_chunk[r - r0] = sum_f;
                }
            });
        }
    });
}

/// Arm NEON `llama.cpp`-style `Q4_K × Q8_K` matrix-vector product (multi-threaded).
/// Automatically uses `sdot` (`vdotq_s32`) on Apple Silicon / Armv8.2-A+ `dotprod` CPUs
/// and falls back to baseline NEON `vmull_s8`/`vmlal_s8` otherwise.
#[cfg(target_arch = "aarch64")]
pub fn matvec_q4k_q8k_neon_par(
    mat: &Q4KMatrix,
    x: &[BlockQ8K],
    out: &mut [f32],
    num_threads: usize,
) {
    assert_eq!(mat.cols / QK_K, x.len());
    assert_eq!(out.len(), mat.rows);
    let has_dotprod = std::arch::is_aarch64_feature_detected!("dotprod");
    crate::pool::parallel_for_mut(out, 1, num_threads, |r0, r1, out_chunk| unsafe {
        if has_dotprod {
            matvec_q4k_q8k_neon_dotprod_slice(mat, x, out_chunk, r0, r1);
        } else {
            matvec_q4k_q8k_neon_base_slice(mat, x, out_chunk, r0, r1);
        }
    });
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matvec_q4k_q8k_neon_dotprod_slice(
    mat: &Q4KMatrix,
    x: &[BlockQ8K],
    out_slice: &mut [f32],
    r0: usize,
    r1: usize,
) {
    let nb = mat.cols / QK_K;
    let m4 = vdupq_n_u8(0x0F);

    for r in r0..r1 {
        let row_blks = &mat.blocks[r * nb..(r + 1) * nb];
        let mut sum_f = 0.0f32;

        for b in 0..nb {
            let blk = &row_blks[b];
            let xb = &x[b];
            let d = f16_to_f32(blk.d) * xb.d;
            let dmin = f16_to_f32(blk.dmin) * xb.d;

            let mut sc = [0u8; 8];
            let mut m = [0u8; 8];
            for j in 0..4 {
                sc[j] = blk.scales[j] & 63;
                m[j] = blk.scales[j + 4] & 63;
                sc[j + 4] = (blk.scales[j + 8] & 0x0F) | ((blk.scales[j] >> 6) << 4);
                m[j + 4] = (blk.scales[j + 8] >> 4) | ((blk.scales[j + 4] >> 6) << 4);
            }

            let mut m_sum = 0i32;
            for j in 0..8 {
                let bsum = (xb.bsums[2 * j] as i32) + (xb.bsums[2 * j + 1] as i32);
                m_sum += (m[j] as i32) * bsum;
            }

            let mut block_acc_i32 = 0i32;
            for g in 0..4 {
                let qb0 = vld1q_u8(blk.qs.as_ptr().add(g * 32));
                let qb1 = vld1q_u8(blk.qs.as_ptr().add(g * 32 + 16));
                let q_lo0 = vreinterpretq_s8_u8(vandq_u8(qb0, m4));
                let q_lo1 = vreinterpretq_s8_u8(vandq_u8(qb1, m4));
                let q_hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(qb0));
                let q_hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(qb1));

                let x_lo0 = vld1q_s8(xb.qs.as_ptr().add(g * 64));
                let x_lo1 = vld1q_s8(xb.qs.as_ptr().add(g * 64 + 16));
                let x_hi0 = vld1q_s8(xb.qs.as_ptr().add(g * 64 + 32));
                let x_hi1 = vld1q_s8(xb.qs.as_ptr().add(g * 64 + 48));

                let mut dot_lo = vdupq_n_s32(0);
                dot_lo = vdotq_s32(dot_lo, q_lo0, x_lo0);
                dot_lo = vdotq_s32(dot_lo, q_lo1, x_lo1);

                let mut dot_hi = vdupq_n_s32(0);
                dot_hi = vdotq_s32(dot_hi, q_hi0, x_hi0);
                dot_hi = vdotq_s32(dot_hi, q_hi1, x_hi1);

                block_acc_i32 += vaddvq_s32(dot_lo) * (sc[2 * g] as i32)
                    + vaddvq_s32(dot_hi) * (sc[2 * g + 1] as i32);
            }

            sum_f += d * (block_acc_i32 as f32) - dmin * (m_sum as f32);
        }
        out_slice[r - r0] = sum_f;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn matvec_q4k_q8k_neon_base_slice(
    mat: &Q4KMatrix,
    x: &[BlockQ8K],
    out_slice: &mut [f32],
    r0: usize,
    r1: usize,
) {
    let nb = mat.cols / QK_K;
    let m4 = vdupq_n_u8(0x0F);

    for r in r0..r1 {
        let row_blks = &mat.blocks[r * nb..(r + 1) * nb];
        let mut sum_f = 0.0f32;

        for b in 0..nb {
            let blk = &row_blks[b];
            let xb = &x[b];
            let d = f16_to_f32(blk.d) * xb.d;
            let dmin = f16_to_f32(blk.dmin) * xb.d;

            let mut sc = [0u8; 8];
            let mut m = [0u8; 8];
            for j in 0..4 {
                sc[j] = blk.scales[j] & 63;
                m[j] = blk.scales[j + 4] & 63;
                sc[j + 4] = (blk.scales[j + 8] & 0x0F) | ((blk.scales[j] >> 6) << 4);
                m[j + 4] = (blk.scales[j + 8] >> 4) | ((blk.scales[j + 4] >> 6) << 4);
            }

            let mut m_sum = 0i32;
            for j in 0..8 {
                let bsum = (xb.bsums[2 * j] as i32) + (xb.bsums[2 * j + 1] as i32);
                m_sum += (m[j] as i32) * bsum;
            }

            let mut block_acc_i32 = 0i32;
            for g in 0..4 {
                let qb0 = vld1q_u8(blk.qs.as_ptr().add(g * 32));
                let qb1 = vld1q_u8(blk.qs.as_ptr().add(g * 32 + 16));
                let q_lo0 = vreinterpretq_s8_u8(vandq_u8(qb0, m4));
                let q_lo1 = vreinterpretq_s8_u8(vandq_u8(qb1, m4));
                let q_hi0 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(qb0));
                let q_hi1 = vreinterpretq_s8_u8(vshrq_n_u8::<4>(qb1));

                let x_lo0 = vld1q_s8(xb.qs.as_ptr().add(g * 64));
                let x_lo1 = vld1q_s8(xb.qs.as_ptr().add(g * 64 + 16));
                let x_hi0 = vld1q_s8(xb.qs.as_ptr().add(g * 64 + 32));
                let x_hi1 = vld1q_s8(xb.qs.as_ptr().add(g * 64 + 48));

                let mut s16_lo = vmull_s8(vget_low_s8(q_lo0), vget_low_s8(x_lo0));
                s16_lo = vmlal_high_s8(s16_lo, q_lo0, x_lo0);
                s16_lo = vmlal_s8(s16_lo, vget_low_s8(q_lo1), vget_low_s8(x_lo1));
                s16_lo = vmlal_high_s8(s16_lo, q_lo1, x_lo1);

                let mut s16_hi = vmull_s8(vget_low_s8(q_hi0), vget_low_s8(x_hi0));
                s16_hi = vmlal_high_s8(s16_hi, q_hi0, x_hi0);
                s16_hi = vmlal_s8(s16_hi, vget_low_s8(q_hi1), vget_low_s8(x_hi1));
                s16_hi = vmlal_high_s8(s16_hi, q_hi1, x_hi1);

                let dot_lo = vaddvq_s32(vpaddlq_s16(s16_lo));
                let dot_hi = vaddvq_s32(vpaddlq_s16(s16_hi));

                block_acc_i32 += dot_lo * (sc[2 * g] as i32) + dot_hi * (sc[2 * g + 1] as i32);
            }

            sum_f += d * (block_acc_i32 as f32) - dmin * (m_sum as f32);
        }
        out_slice[r - r0] = sum_f;
    }
}

/// Unified cross-platform `Q4_K × Q8_K` matvec (single-threaded).
pub fn matvec_q4k_q8k(mat: &Q4KMatrix, x: &[BlockQ8K], out: &mut [f32]) {
    matvec_q4k_q8k_par(mat, x, out, 1);
}

/// Unified cross-platform `Q4_K × Q8_K` matvec (multi-threaded):
/// dispatches to AVX2 (`x86_64`), Arm NEON `sdot`/baseline (`aarch64`), or scalar fallback.
pub fn matvec_q4k_q8k_par(
    mat: &Q4KMatrix,
    x: &[BlockQ8K],
    out: &mut [f32],
    num_threads: usize,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            matvec_q4k_q8k_avx2_par(mat, x, out, num_threads);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        matvec_q4k_q8k_neon_par(mat, x, out, num_threads);
        return;
    }
    #[allow(unreachable_code)]
    matvec_q4k_q8k_scalar_par(mat, x, out, num_threads);
}



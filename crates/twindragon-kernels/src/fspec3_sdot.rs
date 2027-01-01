// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Bit-exact coded-direct single-limb `int8` NEON `sdot` (`vdotq_s32`) kernels for the
//! original Feldspar (`fspec3`) Twindragon profiles (`d0w-fixed`..`d3w`, `e1w`..`e3w`, `d4w`, `e4w`,
//! with automatic `i16` fallback for unrestricted `d4w-full`/`e4w-full`).
//!
//! Design:
//! - `prepare()` deduplicates the matrix's live chunk symbols into a compact `u16` ID stream
//!   (`0.5 B/weight` streamed — identical to `cd-neon`) plus an L1-resident value table:
//!   - `tab_i8: Vec<[i8; 4]>` (`4 B/symbol`, half the L1 footprint!) whenever `max |w| <= 127`
//!     (100% of `d0w-fixed`..`d3w`, `e1w`..`e3w`, `d4w`, `e4w`).
//!   - `tab_i16: Vec<[i16; 4]>` fallback when any symbol exceeds `127` (unrestricted `d4w-full`/`e4w-full`).
//! - On `aarch64` (Apple Silicon M1–M4 / ARMv8.2+ `dotprod`), `matvec_fspec3_q8` and
//!   `matmat4_fspec3_q8` execute single-limb `int8 × int8 -> int32` `vdotq_s32` (`sdot`, 16 MACs
//!   per instruction) with exact `int64` widening via `vaddlvq_s32`:
//!   - Each `sdot` lane adds at most `4 * 127 * 128 = 65,024`, so `4,096` steps (`16,384` chunks =
//!     `65,536` weights) accumulate at most `2.66e8 < 2^28 << 2^31` before draining to `i64`.
//!   - `matmat4_fspec3_q8` register-blocks `4 rows × 4 tokens` (`16` `int32x4_t` accumulators),
//!     amortizing every L1 weight gather across 4 tokens (`256` exact `int8` MACs per 4-chunk step).

use std::collections::HashMap;

use twindragon_core::{Fspec3Profile, Symbol};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Coded-direct live-alphabet representation of an `fspec3` Twindragon matrix.
#[derive(Clone)]
pub struct Fspec3PackedMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub profile: Option<Fspec3Profile>,
    pub nsym: usize,
    /// `true` iff every live symbol in this matrix fits signed `int8` (`|w_i| <= 127`).
    pub fit_i8: bool,
    pub max_abs_w: i32,
    /// Row-major `u16` live-alphabet symbol IDs (`rows * chunks`, `0.5 B/weight`).
    pub idx: Vec<u16>,
    /// Compact `4 B/symbol` L1 lookup table (populated when `fit_i8 == true`).
    pub tab_i8: Vec<[i8; 4]>,
    /// Fallback `8 B/symbol` lookup table (always populated when `fit_i8 == false`).
    pub tab_i16: Vec<[i16; 4]>,
}

impl Fspec3PackedMatrix {
    /// Pack a row-major slice of `Symbol`s (`rows * chunks`) into live-alphabet coded-direct form.
    /// Automatically enables the single-limb `int8` `sdot` table whenever `max |w| <= 127`.
    pub fn from_symbols(
        symbols: &[Symbol],
        rows: usize,
        chunks: usize,
        profile: Option<Fspec3Profile>,
    ) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let mut map: HashMap<[i32; 4], u16> = HashMap::new();
        let mut idx = Vec::with_capacity(symbols.len());
        let mut decoded_w: Vec<[i32; 4]> = Vec::new();
        let mut max_abs_w = 0i32;

        // Note: deduplicating by decoded integer vector `[i32; 4]` collapses the ~16.4% d0==0
        // collisions automatically, shrinking the live L1 table even further with zero loss!
        for &s in symbols {
            let w = s.decode_w().0;
            let id = if let Some(&existing) = map.get(&w) {
                existing
            } else {
                assert!(
                    decoded_w.len() < 65536,
                    "Fspec3PackedMatrix: distinct decoded weight vectors exceed u16 (65536)"
                );
                let new_id = decoded_w.len() as u16;
                for &c in &w {
                    let ac = c.abs();
                    if ac > max_abs_w {
                        max_abs_w = ac;
                    }
                }
                decoded_w.push(w);
                map.insert(w, new_id);
                new_id
            };
            idx.push(id);
        }

        let nsym = decoded_w.len();
        let fit_i8 = max_abs_w <= 127;
        let (tab_i8, tab_i16) = if fit_i8 {
            let t8 = decoded_w
                .iter()
                .map(|w| [w[0] as i8, w[1] as i8, w[2] as i8, w[3] as i8])
                .collect();
            (t8, Vec::new())
        } else {
            let t16 = decoded_w
                .iter()
                .map(|w| [w[0] as i16, w[1] as i16, w[2] as i16, w[3] as i16])
                .collect();
            (Vec::new(), t16)
        };

        Self {
            rows,
            chunks,
            profile,
            nsym,
            fit_i8,
            max_abs_w,
            idx,
            tab_i8,
            tab_i16,
        }
    }

    /// Resident byte size (index stream + active L1 table).
    pub fn resident_bytes(&self) -> usize {
        self.idx.len() * std::mem::size_of::<u16>()
            + self.tab_i8.len() * 4
            + self.tab_i16.len() * 8
    }
}

/// Bit-exact single-token `Q8` (`i8` activation) GEMV, single-threaded.
/// Uses Arm NEON `vdotq_s32` (`sdot`) when `mat.fit_i8 && target_arch == aarch64`.
pub fn matvec_fspec3_q8(mat: &Fspec3PackedMatrix, x: &[i8], out: &mut [i64]) {
    matvec_fspec3_q8_par(mat, x, out, 1);
}

/// Bit-exact multi-threaded `Q8` (`i8` activation) GEMV.
pub fn matvec_fspec3_q8_par(
    mat: &Fspec3PackedMatrix,
    x: &[i8],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    let threads = num_threads.max(1).min(mat.rows.max(1));
    if threads == 1 || mat.rows < 16 {
        matvec_fspec3_q8_rows(mat, x, out, 0, mat.rows);
        return;
    }
    crate::pool::parallel_for_mut(out, 4, threads, |r0, r1, out_slice| {
        matvec_fspec3_q8_rows(mat, x, out_slice, r0, r1);
    });
}

fn matvec_fspec3_q8_rows(
    mat: &Fspec3PackedMatrix,
    x: &[i8],
    out_slice: &mut [i64],
    r0: usize,
    r1: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        if mat.fit_i8 && std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe {
                matvec_fspec3_q8_neon_sdot(mat, x, out_slice, r0, r1);
            }
            return;
        }
    }
    matvec_fspec3_q8_scalar_rows(mat, x, out_slice, r0, r1);
}

fn matvec_fspec3_q8_scalar_rows(
    mat: &Fspec3PackedMatrix,
    x: &[i8],
    out_slice: &mut [i64],
    r0: usize,
    r1: usize,
) {
    let nc = mat.chunks;
    if mat.fit_i8 {
        for r in r0..r1 {
            let row = &mat.idx[r * nc..(r + 1) * nc];
            let mut acc = 0i64;
            for c in 0..nc {
                let w = mat.tab_i8[row[c] as usize];
                let xb = &x[4 * c..4 * c + 4];
                acc += (w[0] as i64) * (xb[0] as i64)
                    + (w[1] as i64) * (xb[1] as i64)
                    + (w[2] as i64) * (xb[2] as i64)
                    + (w[3] as i64) * (xb[3] as i64);
            }
            out_slice[r - r0] = acc;
        }
    } else {
        for r in r0..r1 {
            let row = &mat.idx[r * nc..(r + 1) * nc];
            let mut acc = 0i64;
            for c in 0..nc {
                let w = mat.tab_i16[row[c] as usize];
                let xb = &x[4 * c..4 * c + 4];
                acc += (w[0] as i64) * (xb[0] as i64)
                    + (w[1] as i64) * (xb[1] as i64)
                    + (w[2] as i64) * (xb[2] as i64)
                    + (w[3] as i64) * (xb[3] as i64);
            }
            out_slice[r - r0] = acc;
        }
    }
}

/// Bit-exact 4-token batched `Q8` (`i8` activations) GEMM:
/// computes `out4[m][r] = sum_j w[r][j] * x4[m][j]` for `m ∈ 0..4`.
/// On `aarch64` (`fit_i8 == true`), register-blocks `4 rows × 4 tokens` (`16` `vdotq_s32`
/// accumulators), amortizing every L1 weight gather across all 4 tokens.
pub fn matmat4_fspec3_q8(
    mat: &Fspec3PackedMatrix,
    x4: [&[i8]; 4],
    #[allow(unused_mut)] mut out4: [&mut [i64]; 4],
) {
    for m in 0..4 {
        assert_eq!(x4[m].len(), mat.chunks * 4);
        assert_eq!(out4[m].len(), mat.rows);
    }
    #[cfg(target_arch = "aarch64")]
    {
        if mat.fit_i8 && std::arch::is_aarch64_feature_detected!("dotprod") {
            unsafe {
                matmat4_fspec3_q8_neon_sdot(mat, x4, &mut out4);
            }
            return;
        }
    }
    for m in 0..4 {
        matvec_fspec3_q8_scalar_rows(mat, x4[m], out4[m], 0, mat.rows);
    }
}

/// Bit-exact arbitrary `i32` activation GEMV (guaranteed identical to `twindragon_core::matvec_ref`).
pub fn matvec_fspec3_i32(mat: &Fspec3PackedMatrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    let nc = mat.chunks;
    if mat.fit_i8 {
        for r in 0..mat.rows {
            let row = &mat.idx[r * nc..(r + 1) * nc];
            let mut acc = 0i64;
            for c in 0..nc {
                let w = mat.tab_i8[row[c] as usize];
                let xb = &x[4 * c..4 * c + 4];
                acc += (w[0] as i64) * (xb[0] as i64)
                    + (w[1] as i64) * (xb[1] as i64)
                    + (w[2] as i64) * (xb[2] as i64)
                    + (w[3] as i64) * (xb[3] as i64);
            }
            out[r] = acc;
        }
    } else {
        for r in 0..mat.rows {
            let row = &mat.idx[r * nc..(r + 1) * nc];
            let mut acc = 0i64;
            for c in 0..nc {
                let w = mat.tab_i16[row[c] as usize];
                let xb = &x[4 * c..4 * c + 4];
                acc += (w[0] as i64) * (xb[0] as i64)
                    + (w[1] as i64) * (xb[1] as i64)
                    + (w[2] as i64) * (xb[2] as i64)
                    + (w[3] as i64) * (xb[3] as i64);
            }
            out[r] = acc;
        }
    }
}

#[cfg(target_arch = "aarch64")]
const SDOT_DRAIN_STEPS: usize = 4096; // 16,384 chunks = 65,536 weights (<= 2.66e8 < 2^31 per lane)

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
#[inline]
unsafe fn load_4chunks_i8(tab32: *const u32, row: *const u16, c: usize) -> int8x16_t {
    let i0 = *row.add(c) as usize;
    let i1 = *row.add(c + 1) as usize;
    let i2 = *row.add(c + 2) as usize;
    let i3 = *row.add(c + 3) as usize;
    let lo = (*tab32.add(i0) as u64) | ((*tab32.add(i1) as u64) << 32);
    let hi = (*tab32.add(i2) as u64) | ((*tab32.add(i3) as u64) << 32);
    let v = vcombine_u64(vcreate_u64(lo), vcreate_u64(hi));
    vreinterpretq_s8_u64(v)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matvec_fspec3_q8_neon_sdot(
    mat: &Fspec3PackedMatrix,
    x: &[i8],
    out_slice: &mut [i64],
    r0: usize,
    r1: usize,
) {
    let nc = mat.chunks;
    let nc4 = nc & !3usize;
    let tab32 = mat.tab_i8.as_ptr() as *const u32;
    let xp = x.as_ptr();

    let mut r = r0;
    while r + 4 <= r1 {
        let rp0 = mat.idx.as_ptr().add((r + 0) * nc);
        let rp1 = mat.idx.as_ptr().add((r + 1) * nc);
        let rp2 = mat.idx.as_ptr().add((r + 2) * nc);
        let rp3 = mat.idx.as_ptr().add((r + 3) * nc);
        let mut s64 = [0i64; 4];

        let mut c = 0usize;
        while c < nc4 {
            let end = (c + 4 * SDOT_DRAIN_STEPS).min(nc4);
            let mut a0 = vdupq_n_s32(0);
            let mut a1 = vdupq_n_s32(0);
            let mut a2 = vdupq_n_s32(0);
            let mut a3 = vdupq_n_s32(0);
            while c < end {
                let xv = vld1q_s8(xp.add(c * 4));
                let w0 = load_4chunks_i8(tab32, rp0, c);
                let w1 = load_4chunks_i8(tab32, rp1, c);
                let w2 = load_4chunks_i8(tab32, rp2, c);
                let w3 = load_4chunks_i8(tab32, rp3, c);
                a0 = vdotq_s32(a0, w0, xv);
                a1 = vdotq_s32(a1, w1, xv);
                a2 = vdotq_s32(a2, w2, xv);
                a3 = vdotq_s32(a3, w3, xv);
                c += 4;
            }
            s64[0] += vaddlvq_s32(a0);
            s64[1] += vaddlvq_s32(a1);
            s64[2] += vaddlvq_s32(a2);
            s64[3] += vaddlvq_s32(a3);
        }
        for ct in nc4..nc {
            let xb = &x[4 * ct..4 * ct + 4];
            for i in 0..4 {
                let id = mat.idx[(r + i) * nc + ct] as usize;
                let w = mat.tab_i8[id];
                s64[i] += (w[0] as i64) * (xb[0] as i64)
                    + (w[1] as i64) * (xb[1] as i64)
                    + (w[2] as i64) * (xb[2] as i64)
                    + (w[3] as i64) * (xb[3] as i64);
            }
        }
        for i in 0..4 {
            out_slice[(r - r0) + i] = s64[i];
        }
        r += 4;
    }

    while r < r1 {
        let rp = mat.idx.as_ptr().add(r * nc);
        let mut s64 = 0i64;
        let mut c = 0usize;
        while c < nc4 {
            let end = (c + 4 * SDOT_DRAIN_STEPS).min(nc4);
            let mut a = vdupq_n_s32(0);
            while c < end {
                let xv = vld1q_s8(xp.add(c * 4));
                let w = load_4chunks_i8(tab32, rp, c);
                a = vdotq_s32(a, w, xv);
                c += 4;
            }
            s64 += vaddlvq_s32(a);
        }
        for ct in nc4..nc {
            let id = mat.idx[r * nc + ct] as usize;
            let w = mat.tab_i8[id];
            let xb = &x[4 * ct..4 * ct + 4];
            s64 += (w[0] as i64) * (xb[0] as i64)
                + (w[1] as i64) * (xb[1] as i64)
                + (w[2] as i64) * (xb[2] as i64)
                + (w[3] as i64) * (xb[3] as i64);
        }
        out_slice[r - r0] = s64;
        r += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "dotprod")]
unsafe fn matmat4_fspec3_q8_neon_sdot(
    mat: &Fspec3PackedMatrix,
    x4: [&[i8]; 4],
    out4: &mut [&mut [i64]; 4],
) {
    let nc = mat.chunks;
    let nc4 = nc & !3usize;
    let tab32 = mat.tab_i8.as_ptr() as *const u32;
    let xp0 = x4[0].as_ptr();
    let xp1 = x4[1].as_ptr();
    let xp2 = x4[2].as_ptr();
    let xp3 = x4[3].as_ptr();

    let mut r = 0usize;
    while r + 4 <= mat.rows {
        let rp0 = mat.idx.as_ptr().add((r + 0) * nc);
        let rp1 = mat.idx.as_ptr().add((r + 1) * nc);
        let rp2 = mat.idx.as_ptr().add((r + 2) * nc);
        let rp3 = mat.idx.as_ptr().add((r + 3) * nc);
        let mut s64 = [[0i64; 4]; 4]; // [row][tok]

        let mut c = 0usize;
        while c < nc4 {
            let end = (c + 4 * SDOT_DRAIN_STEPS).min(nc4);
            let mut a00 = vdupq_n_s32(0);
            let mut a01 = vdupq_n_s32(0);
            let mut a02 = vdupq_n_s32(0);
            let mut a03 = vdupq_n_s32(0);
            let mut a10 = vdupq_n_s32(0);
            let mut a11 = vdupq_n_s32(0);
            let mut a12 = vdupq_n_s32(0);
            let mut a13 = vdupq_n_s32(0);
            let mut a20 = vdupq_n_s32(0);
            let mut a21 = vdupq_n_s32(0);
            let mut a22 = vdupq_n_s32(0);
            let mut a23 = vdupq_n_s32(0);
            let mut a30 = vdupq_n_s32(0);
            let mut a31 = vdupq_n_s32(0);
            let mut a32 = vdupq_n_s32(0);
            let mut a33 = vdupq_n_s32(0);

            while c < end {
                let w0 = load_4chunks_i8(tab32, rp0, c);
                let w1 = load_4chunks_i8(tab32, rp1, c);
                let w2 = load_4chunks_i8(tab32, rp2, c);
                let w3 = load_4chunks_i8(tab32, rp3, c);

                let xv0 = vld1q_s8(xp0.add(c * 4));
                let xv1 = vld1q_s8(xp1.add(c * 4));
                let xv2 = vld1q_s8(xp2.add(c * 4));
                let xv3 = vld1q_s8(xp3.add(c * 4));

                a00 = vdotq_s32(a00, w0, xv0);
                a10 = vdotq_s32(a10, w1, xv0);
                a20 = vdotq_s32(a20, w2, xv0);
                a30 = vdotq_s32(a30, w3, xv0);

                a01 = vdotq_s32(a01, w0, xv1);
                a11 = vdotq_s32(a11, w1, xv1);
                a21 = vdotq_s32(a21, w2, xv1);
                a31 = vdotq_s32(a31, w3, xv1);

                a02 = vdotq_s32(a02, w0, xv2);
                a12 = vdotq_s32(a12, w1, xv2);
                a22 = vdotq_s32(a22, w2, xv2);
                a32 = vdotq_s32(a32, w3, xv2);

                a03 = vdotq_s32(a03, w0, xv3);
                a13 = vdotq_s32(a13, w1, xv3);
                a23 = vdotq_s32(a23, w2, xv3);
                a33 = vdotq_s32(a33, w3, xv3);
                c += 4;
            }
            s64[0][0] += vaddlvq_s32(a00);
            s64[0][1] += vaddlvq_s32(a01);
            s64[0][2] += vaddlvq_s32(a02);
            s64[0][3] += vaddlvq_s32(a03);
            s64[1][0] += vaddlvq_s32(a10);
            s64[1][1] += vaddlvq_s32(a11);
            s64[1][2] += vaddlvq_s32(a12);
            s64[1][3] += vaddlvq_s32(a13);
            s64[2][0] += vaddlvq_s32(a20);
            s64[2][1] += vaddlvq_s32(a21);
            s64[2][2] += vaddlvq_s32(a22);
            s64[2][3] += vaddlvq_s32(a23);
            s64[3][0] += vaddlvq_s32(a30);
            s64[3][1] += vaddlvq_s32(a31);
            s64[3][2] += vaddlvq_s32(a32);
            s64[3][3] += vaddlvq_s32(a33);
        }
        for ct in nc4..nc {
            for i in 0..4 {
                let w = mat.tab_i8[mat.idx[(r + i) * nc + ct] as usize];
                for m in 0..4 {
                    let xb = &x4[m][4 * ct..4 * ct + 4];
                    s64[i][m] += (w[0] as i64) * (xb[0] as i64)
                        + (w[1] as i64) * (xb[1] as i64)
                        + (w[2] as i64) * (xb[2] as i64)
                        + (w[3] as i64) * (xb[3] as i64);
                }
            }
        }
        for i in 0..4 {
            for m in 0..4 {
                out4[m][r + i] = s64[i][m];
            }
        }
        r += 4;
    }

    if r < mat.rows {
        for m in 0..4 {
            matvec_fspec3_q8_neon_sdot(mat, x4[m], &mut out4[m][r..], r, mat.rows);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use twindragon_core::{enumerate_profile, matvec_ref};

    fn make_profile_matrix(
        profile: Fspec3Profile,
        rows: usize,
        chunks: usize,
        seed: u64,
    ) -> Vec<Symbol> {
        let cb = enumerate_profile(profile);
        let mut s = seed;
        let mut out = Vec::with_capacity(rows * chunks);
        for _ in 0..(rows * chunks) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            out.push(cb[((s >> 32) as usize) % cb.len()]);
        }
        out
    }

    #[test]
    fn verify_fspec3_sdot_and_fallback_bit_exact_against_ladder_ref() {
        let shapes = [(1usize, 1usize), (3, 7), (33, 69), (131, 129)];
        let profiles = [
            Fspec3Profile::D0Wide,
            Fspec3Profile::E2Wide,
            Fspec3Profile::E3Wide,
            Fspec3Profile::E4Wide,
            Fspec3Profile::D4WideFull, // forces i16 fallback (> 127)
        ];

        for &profile in &profiles {
            for &(rows, chunks) in &shapes {
                let syms = make_profile_matrix(profile, rows, chunks, 0xBEEF ^ (rows as u64));
                let packed = Fspec3PackedMatrix::from_symbols(&syms, rows, chunks, Some(profile));
                if profile.fits_int8() {
                    assert!(packed.fit_i8, "{:?} must enable single-limb int8 path", profile);
                }

                // Generate 4 int8 activation vectors
                let n = chunks * 4;
                let mut x_vecs = Vec::new();
                let mut x_i32_vecs = Vec::new();
                for m in 0..4u64 {
                    let mut st = 0x1234_5678u64 ^ (m * 0x9E37_79B9) ^ (n as u64);
                    let mut xv = Vec::with_capacity(n);
                    let mut x32 = Vec::with_capacity(n);
                    for _ in 0..n {
                        st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                        let v = ((st >> 24) as u8) as i8; // full [-128, 127] range!
                        xv.push(v);
                        x32.push(v as i32);
                    }
                    x_vecs.push(xv);
                    x_i32_vecs.push(x32);
                }

                // Compare single-token q8, parallel q8, i32, and 4-token matmat4 against matvec_ref!
                let mut refs = vec![vec![0i64; rows]; 4];
                for m in 0..4 {
                    matvec_ref(&syms, rows, chunks, &x_i32_vecs[m], &mut refs[m]);
                }

                let mut got_st = vec![0i64; rows];
                let mut got_par = vec![0i64; rows];
                let mut got_i32 = vec![0i64; rows];
                matvec_fspec3_q8(&packed, &x_vecs[0], &mut got_st);
                matvec_fspec3_q8_par(&packed, &x_vecs[0], &mut got_par, 4);
                matvec_fspec3_i32(&packed, &x_i32_vecs[0], &mut got_i32);
                assert_eq!(got_st, refs[0], "q8 st mismatch for {:?} {rows}x{chunks}", profile);
                assert_eq!(got_par, refs[0], "q8 par mismatch for {:?} {rows}x{chunks}", profile);
                assert_eq!(got_i32, refs[0], "i32 mismatch for {:?} {rows}x{chunks}", profile);

                let mut o0 = vec![0i64; rows];
                let mut o1 = vec![0i64; rows];
                let mut o2 = vec![0i64; rows];
                let mut o3 = vec![0i64; rows];
                matmat4_fspec3_q8(
                    &packed,
                    [&x_vecs[0], &x_vecs[1], &x_vecs[2], &x_vecs[3]],
                    [&mut o0, &mut o1, &mut o2, &mut o3],
                );
                assert_eq!(o0, refs[0], "matmat4[0] mismatch for {:?} {rows}x{chunks}", profile);
                assert_eq!(o1, refs[1], "matmat4[1] mismatch for {:?} {rows}x{chunks}", profile);
                assert_eq!(o2, refs[2], "matmat4[2] mismatch for {:?} {rows}x{chunks}", profile);
                assert_eq!(o3, refs[3], "matmat4[3] mismatch for {:?} {rows}x{chunks}", profile);
            }
        }
    }
}

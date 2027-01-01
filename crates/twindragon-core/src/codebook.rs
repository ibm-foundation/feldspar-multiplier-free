// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Codebook enumeration, reference bit-exact matrix-vector product, and multiplier-free FWHT.

use crate::quat::{build_ladder_i64, DIGITS_4, Quat2, UNITS_24};
use crate::symbol::Symbol;

/// Enumerate all distinct symbols for a given tail length `tail_len ∈ 0..=4`.
///
/// Order: `[Symbol::ZERO]`, followed by every `(octave, twist, unit, digits)` combination.
/// Total count: `1 + 4 * 2 * 24 * 4^T = 1 + 192 * 4^T`:
/// - `T = 0`:    193
/// - `T = 1`:    769
/// - `T = 2`:  3,073
/// - `T = 3`: 12,289
/// - `T = 4`: 49,153
pub fn enumerate_rate_class(tail_len: u8) -> Vec<Symbol> {
    assert!(tail_len <= 4, "tail_len must be in 0..=4");
    let num_digit_combos = 1usize << (2 * tail_len as usize);
    let mut syms = Vec::with_capacity(1 + 192 * num_digit_combos);
    syms.push(Symbol::ZERO);
    for octave in 0..4u8 {
        for twist in 0..2u8 {
            for unit in 0..24u8 {
                for combo in 0..num_digit_combos {
                    let mut digits = [0u8; 4];
                    for k in 0..(tail_len as usize) {
                        digits[k] = ((combo >> (2 * k)) & 3) as u8;
                    }
                    syms.push(Symbol::general(unit, twist, octave, tail_len, digits));
                }
            }
        }
    }
    syms
}

/// Enumerate all unscaled (`octave = 0`) base symbols for tail length `T`: `48 * 4^T` vectors.
pub fn enumerate_base_vectors(tail_len: u8) -> Vec<(Symbol, Quat2)> {
    assert!(tail_len <= 4, "tail_len must be in 0..=4");
    let num_digit_combos = 1usize << (2 * tail_len as usize);
    let mut out = Vec::with_capacity(48 * num_digit_combos);
    for twist in 0..2u8 {
        for unit in 0..24u8 {
            for combo in 0..num_digit_combos {
                let mut digits = [0u8; 4];
                for k in 0..(tail_len as usize) {
                    digits[k] = ((combo >> (2 * k)) & 3) as u8;
                }
                let sym = Symbol::general(unit, twist, 0, tail_len, digits);
                out.push((sym, sym.decode_v2()));
            }
        }
    }
    out
}

/// Reference exact matrix-vector product via the literal ladder formula (Section 3 & 4.1).
///
/// Computes `acc[r] = sum_c 2 * <2^{o_{rc}} * V_{rc}, x_c>` as exact `i64`.
/// - `symbols`: row-major `[rows * chunks]`
/// - `x`: integer activation vector of length `chunks * 4`
/// - `out`: output accumulator slice of length `rows`
pub fn matvec_ref(symbols: &[Symbol], rows: usize, chunks: usize, x: &[i32], out: &mut [i64]) {
    assert_eq!(symbols.len(), rows * chunks);
    assert_eq!(x.len(), chunks * 4);
    assert_eq!(out.len(), rows);

    // Precompute the 6-level activation ladder per chunk.
    let mut ladders = Vec::with_capacity(chunks);
    for c in 0..chunks {
        let xc = [x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]];
        ladders.push(build_ladder_i64(xc));
    }

    for r in 0..rows {
        let row = &symbols[r * chunks..(r + 1) * chunks];
        let mut acc = 0i64;
        for c in 0..chunks {
            let s = row[c];
            if s.is_zero {
                continue;
            }
            let lad = &ladders[c];
            let t = s.twist as usize;
            let big_t = s.tail_len as usize;
            let mut sum = dot_quat2_i64(UNITS_24[s.unit as usize], lad[t + big_t]);
            for k in 0..big_t {
                let d = s.digits[k] as usize;
                if d != 0 {
                    sum += dot_quat2_i64(DIGITS_4[d], lad[t + k]);
                }
            }
            acc += sum << (s.octave as u32);
        }
        out[r] = acc;
    }
}

/// Reference exact matrix-vector product via direct decoded weight inner product.
/// Must match `matvec_ref` bit-for-bit on every input.
pub fn matvec_ref_direct(
    symbols: &[Symbol],
    rows: usize,
    chunks: usize,
    x: &[i32],
    out: &mut [i64],
) {
    assert_eq!(symbols.len(), rows * chunks);
    assert_eq!(x.len(), chunks * 4);
    assert_eq!(out.len(), rows);

    for r in 0..rows {
        let row = &symbols[r * chunks..(r + 1) * chunks];
        let mut acc = 0i64;
        for c in 0..chunks {
            let w = row[c].decode_w();
            let xc = [x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]];
            acc += w.dot_i64(xc);
        }
        out[r] = acc;
    }
}

#[inline]
fn dot_quat2_i64(q: Quat2, y: [i64; 4]) -> i64 {
    (q.0[0] as i64) * y[0]
        + (q.0[1] as i64) * y[1]
        + (q.0[2] as i64) * y[2]
        + (q.0[3] as i64) * y[3]
}

/// In-place unnormalized Fast Walsh-Hadamard Transform on a power-of-two slice (`f64`).
/// Purely additions and subtractions.
pub fn fwht_inplace_f64(v: &mut [f64]) {
    let n = v.len();
    assert!(n.is_power_of_two(), "FWHT length must be a power of two");
    let mut h = 1;
    while h < n {
        let step = h << 1;
        let mut i = 0;
        while i < n {
            for j in i..(i + h) {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
}

/// Orthonormal block-FWHT with randomized `±1` diagonal signs (`f64`).
///
/// For any `block_size` (power of two dividing `v.len()`), applies:
/// `v_blk <- (1 / sqrt(B)) * H_B * diag(signs_blk) * v_blk`.
/// Because `H_B` is symmetric and `H_B^2 = B * I`, the inverse is
/// `diag(signs_blk) * (1 / sqrt(B)) * H_B`.
pub fn apply_rht_forward_f64(v: &mut [f64], signs: &[i8], block_size: usize) {
    assert!(block_size.is_power_of_two());
    assert_eq!(v.len() % block_size, 0);
    assert_eq!(signs.len(), v.len());
    let inv_sqrt = 1.0 / (block_size as f64).sqrt();
    for (blk, s_blk) in v.chunks_exact_mut(block_size).zip(signs.chunks_exact(block_size)) {
        for (x, &s) in blk.iter_mut().zip(s_blk.iter()) {
            if s < 0 {
                *x = -*x;
            }
        }
        fwht_inplace_f64(blk);
        for x in blk.iter_mut() {
            *x *= inv_sqrt;
        }
    }
}

/// Exact inverse of `apply_rht_forward_f64`.
pub fn apply_rht_inverse_f64(v: &mut [f64], signs: &[i8], block_size: usize) {
    assert!(block_size.is_power_of_two());
    assert_eq!(v.len() % block_size, 0);
    assert_eq!(signs.len(), v.len());
    let inv_sqrt = 1.0 / (block_size as f64).sqrt();
    for (blk, s_blk) in v.chunks_exact_mut(block_size).zip(signs.chunks_exact(block_size)) {
        fwht_inplace_f64(blk);
        for (x, &s) in blk.iter_mut().zip(s_blk.iter()) {
            *x *= inv_sqrt;
            if s < 0 {
                *x = -*x;
            }
        }
    }
}

/// Exact integer (multiplier-free!) in-place Fast Walsh-Hadamard Transform on `i32` / `i64`.
///
/// For `block_size = 2^(2k)` (e.g., 16, 64, 256), `sqrt(block_size) = 2^k` is an EXACT power of two,
/// so the orthonormal RHT needs ZERO multiplications — only adds, subtracts, and right-shift by `k`!
pub fn fwht_inplace_i64(v: &mut [i64]) {
    let n = v.len();
    assert!(n.is_power_of_two(), "FWHT length must be a power of two");
    let mut h = 1;
    while h < n {
        let step = h << 1;
        let mut i = 0;
        while i < n {
            for j in i..(i + h) {
                let a = v[j];
                let b = v[j + h];
                v[j] = a + b;
                v[j + h] = a - b;
            }
            i += step;
        }
        h = step;
    }
}

/// Deterministic PRNG for reproducible RHT signs (`±1`) using SplitMix64.
pub fn generate_rht_signs(len: usize, seed: u64) -> Vec<i8> {
    let mut state = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        out.push(if (z & 1) == 0 { 1 } else { -1 });
    }
    out
}

/// Canonical 64-bit Twindragon RHT-64 sign mask (SplitMix64 seed `0x5457494E44524147`, "TWINDRAG"),
/// bit-exact identical to `TD_RHT64_SIGN_MASK` in `twindragon.cpp` (`ggml-common.h`).
/// Bit `j` set means sign `-1`, bit `j` clear means sign `+1`, repeated every 64 elements.
pub const TD_RHT64_SIGN_MASK: u64 = 0x3C3C_EC1B_44E6_3FFA;

/// Expand a 64-bit periodic RHT-64 sign mask into a length-`len` slice of `±1` signs.
pub fn generate_rht_signs_from_mask64(len: usize, mask: u64) -> Vec<i8> {
    (0..len)
        .map(|j| if ((mask >> (j & 63)) & 1) != 0 { -1i8 } else { 1i8 })
        .collect()
}

/// Canonical periodic RHT-64 signs matching `twindragon.cpp` GGUF tensors (`TD_H1..H5`, `TD_F24`, `TD_F600`).
pub fn generate_td_rht64_signs(len: usize) -> Vec<i8> {
    generate_rht_signs_from_mask64(len, TD_RHT64_SIGN_MASK)
}

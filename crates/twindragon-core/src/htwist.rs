// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Twindragon v0.2 `H-Twist` Hurwitz Quaternion Number System.
//!
//! Unified formula for rate classes `K ∈ {2, 3, 4, 5}`:
//!   `w = 2 * V = β^t * sum_{k=0}^{K-1} 2^k * h_k`
//! where:
//! - `h_k ∈ U_half = {(±1, ±1, ±1, ±1)}` (16 half-integer Hurwitz units = 4 bits per nibble)
//! - `t ∈ {0, 1}` is the radix-`β = -(1 + i)` twist bit:
//!     - `t = 0`: all-odd Hurwitz coset `(Z + 1/2)^4` (`2V ∈ (2Z + 1)^4`)
//!     - `t = 1`: all-even Hurwitz coset `Z^4`, rotated 45° and scaled by `√2` (`2V ∈ (2Z)^4`)
//!
//! Hardware & SIMD property:
//! Because `U_half` is sign-antisymmetric (8 positive reps `0..8` and their 8 negatives),
//! BOTH twist `t = 0` (8 entries) AND twist `t = 1` (8 entries) fit inside a **SINGLE 16-entry
//! lookup table `T16[0..16]`** (1 single AVX2 `vpshufb` per nibble per byte plane — zero blends,
//! zero variable shifts, zero multiplications!).

use crate::quat::Quat2;

/// The 8 positive-representative half-integer Hurwitz units (doubled: `(1, ±1, ±1, ±1)`).
/// Index `idx ∈ 0..8` encodes signs of `(v1, v2, v3)` in bits `(2, 1, 0)`:
///   `bit = 0 -> +1`, `bit = 1 -> -1`.
/// For a 4-bit nibble `nib ∈ 0..16`:
/// - `sign = (nib >> 3) & 1` (`0 -> +1`, `1 -> -1`)
/// - `mag  = nib & 7`        (`0..8`, selects `HALF_UNITS_8[mag]`)
pub const HALF_UNITS_8: [Quat2; 8] = [
    Quat2([1, 1, 1, 1]),
    Quat2([1, 1, 1, -1]),
    Quat2([1, 1, -1, 1]),
    Quat2([1, 1, -1, -1]),
    Quat2([1, -1, 1, 1]),
    Quat2([1, -1, 1, -1]),
    Quat2([1, -1, -1, 1]),
    Quat2([1, -1, -1, -1]),
];

/// Twisted 8 positive-representative half-integer Hurwitz units: `β * HALF_UNITS_8[m]`.
pub const TWISTED_HALF_UNITS_8: [Quat2; 8] = {
    let mut out = [Quat2::ZERO; 8];
    let mut i = 0;
    while i < 8 {
        out[i] = HALF_UNITS_8[i].mul_beta();
        i += 1;
    }
    out
};

/// Build the single 16-entry chunk lookup table `T16[0..16]` for activation chunk `x = [a, b, c, d]`:
/// - `T16[0..8]`:  `2 * <HALF_UNITS_8[m], x>`         (`twist = 0`, 8 magnitudes)
/// - `T16[8..16]`: `2 * <β * HALF_UNITS_8[m], x>`     (`twist = 1`, 8 magnitudes)
///
/// Costs ONLY 16 additions/subtractions and shifts by 1, ZERO multiplications!
/// Tight bound: `|T16[i]| <= 4 * max_i |x_i|` for every `i ∈ 0..16`!
#[inline]
pub fn build_htwist_table16(x: [i32; 4]) -> [i32; 16] {
    let [a, b, c, d] = x;
    let ab_p = a + b;
    let ab_m = a - b;
    let cd_p = c + d;
    let cd_m = c - d;

    [
        // twist = 0: (1, ±1, ±1, ±1) · x
        ab_p + cd_p,
        ab_p + cd_m,
        ab_p - cd_m,
        ab_p - cd_p,
        ab_m + cd_p,
        ab_m + cd_m,
        ab_m - cd_m,
        ab_m - cd_p,
        // twist = 1: β * (1, ±1, ±1, ±1) · x (exact cancellation!)
        -((b + d) << 1),
        -((b + c) << 1),
        (c - b) << 1,
        (d - b) << 1,
        -((a + d) << 1),
        -((a + c) << 1),
        (c - a) << 1,
        (d - a) << 1,
    ]
}

/// A Twindragon v0.2 `H-Twist` symbol of order `K ∈ {2, 3, 4, 5}`:
/// - `K = 2`:  9 bits/chunk = 2.25 bpw (512 symbols, max |w| = 6)
/// - `K = 3`: 13 bits/chunk = 3.25 bpw (8,192 symbols, max |w| = 14)
/// - `K = 4`: 17 bits/chunk = 4.25 bpw (131,072 symbols, max |w| = 30)
/// - `K = 5`: 21 bits/chunk = 5.25 bpw (2,097,152 symbols, max |w| = 62)
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct HTwistSymbol {
    /// Twist bit `t ∈ {0, 1}`.
    pub twist: u8,
    /// Number of binary half-unit nibbles `K ∈ {2, 3, 4, 5}`.
    pub k_bits: u8,
    /// Nibbles `nibs[0..k_bits]` (LSB to MSB), each in `0..16`:
    /// bit 3 = sign (`0 = +`, `1 = -`), bits `2..0` = `HALF_UNITS_8` index.
    pub nibs: [u8; 5],
}

impl HTwistSymbol {
    /// Decode one 4-bit nibble to its doubled half-unit vector `(±1, ±1, ±1, ±1)`.
    #[inline]
    pub const fn decode_nibble(nib: u8) -> Quat2 {
        let base = HALF_UNITS_8[(nib & 7) as usize];
        if (nib & 8) != 0 {
            base.neg()
        } else {
            base
        }
    }

    /// Encode a 4-tuple of signs `(±1, ±1, ±1, ±1)` into a 4-bit nibble `0..16`.
    #[inline]
    pub const fn encode_nibble(s: [i32; 4]) -> u8 {
        let sign = if s[0] < 0 { 1u8 } else { 0u8 };
        let flip = if sign != 0 { -1 } else { 1 };
        let b1 = if s[1] * flip < 0 { 1u8 } else { 0u8 };
        let b2 = if s[2] * flip < 0 { 1u8 } else { 0u8 };
        let b3 = if s[3] * flip < 0 { 1u8 } else { 0u8 };
        (sign << 3) | (b1 << 2) | (b2 << 1) | b3
    }

    /// Construct an `HTwistSymbol` directly from 4 odd integers `q ∈ [-(2^K-1), +(2^K-1)]`
    /// and a twist bit `t ∈ {0, 1}`.
    ///
    /// Exact bijection: every `q_i = 2*u_i - (2^K - 1)` where `u_i ∈ 0..2^K`,
    /// so bit `k` of `u_i` gives the sign `±1` of coordinate `i` at nibble `k`!
    #[inline]
    pub const fn from_odd_coords(q: [i32; 4], twist: u8, k_bits: u8) -> Self {
        assert!(k_bits >= 1 && k_bits <= 5);
        let max_odd = (1i32 << k_bits) - 1;
        let u0 = ((q[0] + max_odd) >> 1) as u32;
        let u1 = ((q[1] + max_odd) >> 1) as u32;
        let u2 = ((q[2] + max_odd) >> 1) as u32;
        let u3 = ((q[3] + max_odd) >> 1) as u32;

        let mut nibs = [0u8; 5];
        let mut k = 0usize;
        while k < k_bits as usize {
            let s0 = if ((u0 >> k) & 1) != 0 { 1 } else { -1 };
            let s1 = if ((u1 >> k) & 1) != 0 { 1 } else { -1 };
            let s2 = if ((u2 >> k) & 1) != 0 { 1 } else { -1 };
            let s3 = if ((u3 >> k) & 1) != 0 { 1 } else { -1 };
            nibs[k] = Self::encode_nibble([s0, s1, s2, s3]);
            k += 1;
        }
        Self {
            twist: twist & 1,
            k_bits,
            nibs,
        }
    }

    /// Base bits per weight (`k_bits + 0.25` for the shared 1-bit twist per 4 weights).
    #[inline]
    pub const fn base_bpw(self) -> f64 {
        (self.k_bits as f64) + 0.25
    }

    /// Decode the untwisted odd-integer vector `q = sum_{k=0}^{K-1} 2^k * h_k ∈ [-(2^K-1), +(2^K-1)]^4`.
    #[inline]
    pub const fn decode_q(self) -> Quat2 {
        let mut acc = Quat2::ZERO;
        let mut k = 0usize;
        while k < self.k_bits as usize {
            let h = Self::decode_nibble(self.nibs[k]).shl(k as u32);
            acc = acc.add(h);
            k += 1;
        }
        acc
    }

    /// Decode to exact doubled Hurwitz integer vector `w = 2 * V = β^t * q ∈ Z^4`.
    #[inline]
    pub const fn decode_w(self) -> Quat2 {
        let acc = self.decode_q();
        if self.twist != 0 {
            acc.mul_beta()
        } else {
            acc
        }
    }

    /// Alias for `decode_w`: decode to exact doubled Hurwitz integer vector `w = β^t * q ∈ Z^4`.
    #[inline]
    pub const fn decode(self) -> Quat2 {
        self.decode_w()
    }

    /// Exact multiplier-free inner product `2 * <V, x>` using ONLY `T16 = build_htwist_table16(x)`.
    #[inline]
    pub fn dot_with_t16(self, t16: &[i32; 16]) -> i64 {
        let tw_off = (self.twist as usize) << 3;
        let mut acc = 0i64;
        for k in 0..(self.k_bits as usize) {
            let nib = self.nibs[k];
            let raw = t16[tw_off | ((nib & 7) as usize)];
            let val = if (nib & 8) != 0 { -raw } else { raw };
            acc += (val as i64) << (k as u32);
        }
        acc
    }
}

/// Exact reference matrix-vector product for `HTwistSymbol` matrices.
/// Computes `acc[r] = sum_c <decode_w(syms[r, c]), x_c>` as exact `i64`.
pub fn matvec_htwist_ref(
    symbols: &[HTwistSymbol],
    rows: usize,
    chunks: usize,
    x: &[i32],
    out: &mut [i64],
) {
    assert_eq!(symbols.len(), rows * chunks);
    assert_eq!(x.len(), chunks * 4);
    assert_eq!(out.len(), rows);

    let tables: Vec<[i32; 16]> = (0..chunks)
        .map(|c| build_htwist_table16([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]))
        .collect();

    for r in 0..rows {
        let row = &symbols[r * chunks..(r + 1) * chunks];
        let mut acc = 0i64;
        for c in 0..chunks {
            acc += row[c].dot_with_t16(&tables[c]);
        }
        out[r] = acc;
    }
}

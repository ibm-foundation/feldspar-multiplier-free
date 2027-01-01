// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Compact 2-digit pair tables and bit-packed representations for T=2 (1.5 B/chunk) and T=4 (2.0 B/chunk).
//!
//! Algebraic foundation (using `β^2 = 2i`):
//! - `T = 2` (12 bits = 1.50 B/chunk, 3.0 bpw):
//!   `V = 2 * β^t (i * u) + β^t (β d_1 + d_0)`
//!   Encoded as:
//!     - `u_byte` (1 byte): `LutSmCode` of `(octave, sign, mag24(t, i*u))`
//!     - `nib`    (4 bits): `(d_1 << 2) | d_0 ∈ 0..16` (twist `t` is already encoded in `mag24 >= 12`!)
//!
//! - `T = 4` (16 bits = 2.00 B/chunk, 4.0 bpw):
//!   `V = -4 * β^t u + 2 * β^t i (β d_3 + d_2) + β^t (β d_1 + d_0)`
//!   Encoded as:
//!     - `u_byte`    (1 byte): `LutSmCode` of `(octave, sign_flipped, mag24(t, u))` (absorbs `-1` into sign!)
//!     - `tail_byte` (1 byte): `(d_3 << 6) | (d_2 << 4) | (d_1 << 2) | d_0`

use crate::quat::{build_table24, DIGITS_4, MUL_I_PERM, Quat2};
use crate::symbol::{LutSmCode, Symbol, TAIL_FREE_DIRS_48};

/// Precomputed 32 doubled quaternion vectors for 2-digit tail pairs `β^t (β d_1 + d_0)`:
/// - `0..16`:  twist `t = 0`, index `nib = (d_1 << 2) | d_0`
/// - `16..32`: twist `t = 1`, index `16 + nib`
/// Each coordinate lies in `[-4, +4]` (fits easily in `i8`).
pub const TAIL2_DIRS_32: [Quat2; 32] = {
    let mut out = [Quat2::ZERO; 32];
    let mut t = 0u32;
    while t < 2 {
        let mut d1 = 0usize;
        while d1 < 4 {
            let mut d0 = 0usize;
            while d0 < 4 {
                let nib = (d1 << 2) | d0;
                let v1 = DIGITS_4[d1].mul_beta_pow(t + 1);
                let v0 = DIGITS_4[d0].mul_beta_pow(t);
                out[(t as usize) * 16 + nib] = v1.add(v0);
                d0 += 1;
            }
            d1 += 1;
        }
        t += 1;
    }
    out
};

/// Precomputed 32 doubled quaternion vectors for `i`-rotated tail pairs `β^t * i * (β d_3 + d_2)`.
/// Used for the upper digit pair `(d_3, d_2)` in `T = 4`, shifted left by 1 (`2 * ...`).
pub const TAIL2_I_DIRS_32: [Quat2; 32] = {
    let mut out = [Quat2::ZERO; 32];
    let mut idx = 0usize;
    while idx < 32 {
        out[idx] = TAIL2_DIRS_32[idx].mul_i();
        idx += 1;
    }
    out
};

/// Packed `[i8; 4]` decode table for `TAIL2_DIRS_32` (128 bytes total — fits in 2 cache lines!).
pub const TAIL2_DECODE_I8: [[i8; 4]; 32] = {
    let mut out = [[0i8; 4]; 32];
    let mut i = 0;
    while i < 32 {
        let q = TAIL2_DIRS_32[i].0;
        out[i] = [q[0] as i8, q[1] as i8, q[2] as i8, q[3] as i8];
        i += 1;
    }
    out
};

/// Packed `[i8; 4]` decode table for `TAIL2_I_DIRS_32` (128 bytes total!).
pub const TAIL2_I_DECODE_I8: [[i8; 4]; 32] = {
    let mut out = [[0i8; 4]; 32];
    let mut i = 0;
    while i < 32 {
        let q = TAIL2_I_DIRS_32[i].0;
        out[i] = [q[0] as i8, q[1] as i8, q[2] as i8, q[3] as i8];
        i += 1;
    }
    out
};

/// Packed `[i8; 4]` decode table for unscaled `LutSmCode` unit direction `2 * (±β^t u)` (ignores octave!).
/// Indexed by `code & 0x3F` (64 entries = 256 bytes total!).
/// Note: `mag >= 24` maps to `[0, 0, 0, 0]`.
pub const LUTSM_UNIT_DECODE_I8: [[i8; 4]; 64] = {
    let mut out = [[0i8; 4]; 64];
    let mut c = 0usize;
    while c < 64 {
        let mag = c & 0x1F;
        let sign = (c >> 5) & 1;
        if mag < 24 {
            let twist = if mag >= 12 { 1 } else { 0 };
            let mag_u = if mag >= 12 { mag - 12 } else { mag };
            let unit = sign * 12 + mag_u;
            let q = TAIL_FREE_DIRS_48[twist * 24 + unit].0;
            out[c] = [q[0] as i8, q[1] as i8, q[2] as i8, q[3] as i8];
        }
        c += 1;
    }
    out
};

/// Build the 32-entry tail-pair table `tail[t*16 + (d1<<2 | d0)] = 2 * <β^t (β d1 + d0), x>`
/// using ONLY additions from `t24 = build_table24(x)` (zero multiplications!).
///
/// Tight magnitude bound: every entry has `|val| <= 8 * max_i |x_i|`
/// (so signed 12-bit `|x| <= 4095` fits in `i16` = 2 byte planes, signed 4-bit `|x| <= 15` fits in 1 plane!).
#[inline]
pub fn build_tail2_table(t24: &[i32; 25]) -> [i32; 32] {
    // Digits 0, 1, 2, 3 correspond to 0, unit 0 (+1), unit 4 (+(1+i+j+k)/2), unit 5 (+(1+i+j-k)/2).
    // At twist t=0:
    //   d0 term at level 0: 0, t24[0], t24[4], t24[5]
    //   d1 term at level 1: 0, t24[12], t24[16], t24[17]
    // At twist t=1:
    //   d0 term at level 1: 0, t24[12], t24[16], t24[17]
    //   d1 term at level 2 (= 2 * i * d1 at level 0):
    //     i * unit 0 = unit 1 (+i)           -> +2 * t24[1]
    //     i * unit 4 = (-1+i-k+j)/2 = -unit9 -> -2 * t24[9]  (check: u9=(1,-1,-1,1), -u9=(-1,1,1,-1))
    //     i * unit 5 = (-1+i+k+j)/2 = -unit8 -> -2 * t24[8]  (check: u8=(1,-1,1,1), -u8=(-1,1,-1,-1)? Wait: compute via MUL_I_PERM!)
    let mut out = [0i32; 32];

    let l0: [i32; 4] = [0, t24[0], t24[4], t24[5]];
    let l1: [i32; 4] = [0, t24[12], t24[16], t24[17]];
    let l2: [i32; 4] = [
        0,
        eval_unit_t24(t24, 0, MUL_I_PERM[0]) << 1,
        eval_unit_t24(t24, 0, MUL_I_PERM[4]) << 1,
        eval_unit_t24(t24, 0, MUL_I_PERM[5]) << 1,
    ];

    for d1 in 0..4 {
        for d0 in 0..4 {
            let nib = (d1 << 2) | d0;
            out[nib] = l1[d1] + l0[d0];
            out[16 + nib] = l2[d1] + l1[d0];
        }
    }
    out
}

/// Build the 32-entry `i`-rotated tail-pair table `tail_i[t*16 + nib] = 2 * <β^t * i * (β d3 + d2), x>`
/// using ONLY additions from `t24` (zero multiplications!).
#[inline]
pub fn build_tail2_i_table(t24: &[i32; 25]) -> [i32; 32] {
    // Since i commutes with β:
    //   β^t * i * (β d3 + d2) = β^{t+1} (i d3) + β^t (i d2)
    // At t = 0: level 1 of (i d3) + level 0 of (i d2)
    // At t = 1: 2 * level 0 of (i^2 d3 = -d3) + level 1 of (i d2)
    let mut out = [0i32; 32];

    let id_l0: [i32; 4] = [
        0,
        eval_unit_t24(t24, 0, MUL_I_PERM[0]),
        eval_unit_t24(t24, 0, MUL_I_PERM[4]),
        eval_unit_t24(t24, 0, MUL_I_PERM[5]),
    ];
    let id_l1: [i32; 4] = [
        0,
        eval_unit_t24(t24, 1, MUL_I_PERM[0]),
        eval_unit_t24(t24, 1, MUL_I_PERM[4]),
        eval_unit_t24(t24, 1, MUL_I_PERM[5]),
    ];
    // i^2 = -1, so β^2 * i * d3 = 2 * (-d3) at level 0!
    let neg_2_l0: [i32; 4] = [0, -(t24[0] << 1), -(t24[4] << 1), -(t24[5] << 1)];

    for d3 in 0..4 {
        for d2 in 0..4 {
            let nib = (d3 << 2) | d2;
            out[nib] = id_l1[d3] + id_l0[d2];
            out[16 + nib] = neg_2_l0[d3] + id_l1[d2];
        }
    }
    out
}

#[inline]
const fn eval_unit_t24(t24: &[i32; 25], twist: usize, unit: u8) -> i32 {
    if unit >= 12 {
        -t24[twist * 12 + (unit as usize - 12)]
    } else {
        t24[twist * 12 + (unit as usize)]
    }
}

/// Encode any `T <= 2` symbol into its exact bit-packed 12-bit representation `(u_byte, nib)`:
/// - `u_byte`: `LutSmCode` for `(octave, sign, mag24(t, i * u))` (or `ZERO` if zero symbol)
/// - `nib`:    4-bit `(d1 << 2) | d0` (always `0` for zero symbol)
///
/// Exact identity: `decode_w(sym) == ((decode_u(u_byte) << 1) + TAIL2_DIRS_32[t*16 + nib]) << octave`.
#[inline]
pub const fn pack_t2_symbol(sym: Symbol) -> (u8, u8) {
    if sym.is_zero {
        return (LutSmCode::ZERO.0, 0);
    }
    // Promote T < 2 into T = 2 if needed? No, require tail_len == 2 (or handle T=0..2 cleanly).
    assert!(sym.tail_len == 2, "pack_t2_symbol requires T == 2");
    let u_rot = MUL_I_PERM[sym.unit as usize];
    let sign = if u_rot >= 12 { 1u8 } else { 0u8 };
    let mag_u = if u_rot >= 12 { u_rot - 12 } else { u_rot };
    let mag = sym.twist * 12 + mag_u;
    let u_byte = (sym.octave << 6) | (sign << 5) | mag;
    let nib = ((sym.digits[1] & 3) << 2) | (sym.digits[0] & 3);
    (u_byte, nib)
}

/// Encode any `T == 4` symbol into its exact bit-packed 16-bit representation `(u_byte, tail_byte)`:
/// - `u_byte`:    `LutSmCode` for `(octave, flipped_sign, mag24(t, u))` (absorbs `-1` from `β^4 = -4`)
/// - `tail_byte`: `(d3 << 6) | (d2 << 4) | (d1 << 2) | d0`
///
/// Exact identity:
/// `decode_w(sym) == ((decode_u(u_byte) << 2) + (TAIL2_I_DIRS_32[t*16 + hi] << 1) + TAIL2_DIRS_32[t*16 + lo]) << octave`.
#[inline]
pub const fn pack_t4_symbol(sym: Symbol) -> (u8, u8) {
    if sym.is_zero {
        return (LutSmCode::ZERO.0, 0);
    }
    assert!(sym.tail_len == 4, "pack_t4_symbol requires T == 4");
    // β^4 = -4, so flip the unit's sign bit to represent `-u` directly!
    let orig_sign = if sym.unit >= 12 { 1u8 } else { 0u8 };
    let flipped_sign = orig_sign ^ 1;
    let mag_u = if sym.unit >= 12 {
        sym.unit - 12
    } else {
        sym.unit
    };
    let mag = sym.twist * 12 + mag_u;
    let u_byte = (sym.octave << 6) | (flipped_sign << 5) | mag;
    let tail_byte = ((sym.digits[3] & 3) << 6)
        | ((sym.digits[2] & 3) << 4)
        | ((sym.digits[1] & 3) << 2)
        | (sym.digits[0] & 3);
    (u_byte, tail_byte)
}

/// Convenience: build both `t24`, `tail2`, and `tail2_i` for a chunk `x`.
#[inline]
pub fn build_chunk_pair_tables(x: [i32; 4]) -> ([i32; 25], [i32; 32], [i32; 32]) {
    let t24 = build_table24(x);
    let tail = build_tail2_table(&t24);
    let tail_i = build_tail2_i_table(&t24);
    (t24, tail, tail_i)
}

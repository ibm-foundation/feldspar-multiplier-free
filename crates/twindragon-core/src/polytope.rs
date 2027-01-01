// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Twindragon 4D Quaternion Polytope Companion Codebooks (`Twindragon-24` & `Twindragon-600`).
//!
//! - **`Twindragon-24` (`F24-6`, `k_bits = 24`, `1.50 bpw` base):**
//!   64 unique integer 4-vectors in `[-2, +2]^4`:
//!   - `mag  0..7`:  `HALF_UNITS_8` (`U_half`, norm 2)
//!   - `mag  8..11`: `Q8_4` (`(2,0,0,0)` perms, norm 2)
//!   - `mag 12..19`: `β * HALF_UNITS_8` (norm `2√2`)
//!   - `mag 20..23`: `β * Q8_4` (norm `2√2`)
//!   - `mag 24..31`: `(β * HALF_UNITS_8) / 2` (exact integer inner half-octave shell, norm `√2`)
//!   - `idx = (sign << 5) | mag` (`sign ∈ {0, 1}`, `mag ∈ 0..31`)
//!   Evaluates multiplier-free via `T24` (0 extra adds over `T16`!) plus a right-shift for `mag >= 24`,
//!   or directly via 64-entry `int8x4` LUT into `__dp4a` / `sdot` / INT8 Tensor Cores.
//!
//! - **`Twindragon-600` (`F600-8`, `k_bits = 60`, `2.00 bpw` base = 1 byte / 4 weights):**
//!   256 unique integer 4-vectors in `[-30, +30]^4` (exact `1 : 2 : 3` integer shell ratios):
//!   - `S120`: 120-vertex Fibonacci `(8, 5, 3, 0)` 600-cell (`24` scaled 24-cell vertices at norm 10
//!     + `96` even-permutation `A_4` golden vertices `(±8, ±5, ±3, 0)` at norm `√98 ≈ 9.90`)
//!   - `idx   0..119`: `2 * S120` (middle 600-cell shell, norm ≈ 20)
//!   - `idx 120..239`: `3 * S120` (outer 600-cell shell, norm ≈ 30)
//!   - `idx 240..255`: `(±5, ±5, ±5, ±5)` (inner half-integer shell, norm 10)
//!   Both codebooks are strictly closed under quaternion conjugation and left/right `Q_8` action!

use crate::htwist::HALF_UNITS_8;
use crate::quat::{DIGITS_4, UNITS_24};

/// Sentinel `k_bits` tag for `Twindragon-24` (`F24-6`, 6 bits / 4w, `48 B` / 256w super-block).
pub const K_BITS_F24: u8 = 24;
/// Sentinel `k_bits` tag for `Twindragon-600` (`F600-8`, 8 bits / 4w, `64 B` / 256w super-block).
pub const K_BITS_F600: u8 = 60;
/// Sentinel `k_bits` tag for `Td-C2g-O15` (`Oct1.5`, `T=2`, `E8`-glued, 20 bits / 8w, `80 B` / 256w = `2.625 bpw` w/ G128).
pub const K_BITS_C2G_O15: u8 = 102;
/// Sentinel `k_bits` tag for `Td-C3g-O15` (`Oct1.5`, `T=3`, `E8`-glued, 24 bits / 8w, `96 B` / 256w = `3.125 bpw` w/ G128).
pub const K_BITS_C3G_O15: u8 = 103;

#[inline]
const fn mul_beta_i8(v: [i8; 4]) -> [i8; 4] {
    let [a, b, c, d] = v;
    [-a + b, -a - b, -c + d, -c - d]
}

/// Canonical 64-entry `Twindragon-24` (`F24-6`) codebook: exact `int8` 4-vectors in `[-2, +2]^4`.
pub const F24_LUT: [[i8; 4]; 64] = {
    let q8_4: [[i8; 4]; 4] = [[2, 0, 0, 0], [0, 2, 0, 0], [0, 0, 2, 0], [0, 0, 0, 2]];
    let mut lut = [[0i8; 4]; 64];
    let mut i = 0usize;
    while i < 8 {
        let h = HALF_UNITS_8[i].0;
        let h8 = [h[0] as i8, h[1] as i8, h[2] as i8, h[3] as i8];
        let bh = mul_beta_i8(h8);
        let bh_half = [bh[0] / 2, bh[1] / 2, bh[2] / 2, bh[3] / 2];
        lut[i] = h8;
        lut[12 + i] = bh;
        lut[24 + i] = bh_half;
        i += 1;
    }
    let mut j = 0usize;
    while j < 4 {
        lut[8 + j] = q8_4[j];
        lut[20 + j] = mul_beta_i8(q8_4[j]);
        j += 1;
    }
    let mut k = 0usize;
    while k < 32 {
        lut[32 + k] = [-lut[k][0], -lut[k][1], -lut[k][2], -lut[k][3]];
        k += 1;
    }
    lut
};

/// Canonical 256-entry `Twindragon-600` (`F600-8`) codebook: exact `int8` 4-vectors in `[-30, +30]^4`.
pub const F600_LUT: [[i8; 4]; 256] = {
    let mut s120 = [[0i8; 4]; 120];
    let mut idx = 0usize;

    // 0..8: 8 axis vertices (±10, 0, 0, 0)
    let mut ax = 0usize;
    while ax < 4 {
        let mut p = [0i8; 4];
        p[ax] = 10;
        s120[idx] = p;
        idx += 1;
        let mut n = [0i8; 4];
        n[ax] = -10;
        s120[idx] = n;
        idx += 1;
        ax += 1;
    }

    // 8..24: 16 half-integer vertices (±5, ±5, ±5, ±5)
    let signs2: [i8; 2] = [5, -5];
    let mut a = 0usize;
    while a < 2 {
        let mut b = 0usize;
        while b < 2 {
            let mut c = 0usize;
            while c < 2 {
                let mut d = 0usize;
                while d < 2 {
                    s120[idx] = [signs2[a], signs2[b], signs2[c], signs2[d]];
                    idx += 1;
                    d += 1;
                }
                c += 1;
            }
            b += 1;
        }
        a += 1;
    }

    // 24..120: 96 even-permutation (A_4) Fibonacci golden vertices (±8, ±5, ±3, 0)
    let even_idx: [[usize; 4]; 12] = [
        [0, 1, 2, 3],
        [0, 2, 3, 1],
        [0, 3, 1, 2],
        [1, 0, 3, 2],
        [1, 2, 0, 3],
        [1, 3, 2, 0],
        [2, 0, 1, 3],
        [2, 1, 3, 0],
        [2, 3, 0, 1],
        [3, 0, 2, 1],
        [3, 1, 0, 2],
        [3, 2, 1, 0],
    ];
    let base: [i8; 4] = [8, 5, 3, 0];
    let pm: [i8; 2] = [1, -1];
    let mut p_i = 0usize;
    while p_i < 12 {
        let perm = even_idx[p_i];
        let pv = [base[perm[0]], base[perm[1]], base[perm[2]], base[perm[3]]];
        let mut nz = [0usize; 3];
        let mut nzc = 0usize;
        let mut k = 0usize;
        while k < 4 {
            if pv[k] != 0 {
                nz[nzc] = k;
                nzc += 1;
            }
            k += 1;
        }
        let mut s0 = 0usize;
        while s0 < 2 {
            let mut s1 = 0usize;
            while s1 < 2 {
                let mut s2 = 0usize;
                while s2 < 2 {
                    let mut v = [0i8; 4];
                    v[nz[0]] = pm[s0] * pv[nz[0]];
                    v[nz[1]] = pm[s1] * pv[nz[1]];
                    v[nz[2]] = pm[s2] * pv[nz[2]];
                    s120[idx] = v;
                    idx += 1;
                    s2 += 1;
                }
                s1 += 1;
            }
            s0 += 1;
        }
        p_i += 1;
    }

    let mut lut = [[0i8; 4]; 256];
    let mut i = 0usize;
    while i < 120 {
        let v = s120[i];
        lut[i] = [v[0] * 2, v[1] * 2, v[2] * 2, v[3] * 2];
        lut[120 + i] = [v[0] * 3, v[1] * 3, v[2] * 3, v[3] * 3];
        i += 1;
    }
    // 240..256: inner (±5, ±5, ±5, ±5) shell (exact 0.5x of middle shell)
    let mut k = 0usize;
    while k < 16 {
        lut[240 + k] = s120[8 + k];
        k += 1;
    }
    lut
};

/// Build the 24-entry multiplier-free `T24[0..24]` table for `Twindragon-24` (`F24-6`)
/// in **16 additions/subtractions, 16 shifts, and 0 multiplications** (zero extra adders over `T16`!).
/// - `T24[0..8]`:   `<HALF_UNITS_8[m], x>`
/// - `T24[8..12]`:  `<Q8_4[j], x> = 2 * x[j]`
/// - `T24[12..20]`: `<β * HALF_UNITS_8[m], x>`
/// - `T24[20..24]`: `<β * Q8_4[j], x> = (-2(a+b), 2(a-b), -2(c+d), 2(c-d))`
/// For `mag ∈ 24..31` (inner shell `0.5 * β * HALF_UNITS_8`), simply evaluate `T24[mag - 12] >> 1`.
#[inline]
pub fn build_f24_table24(x: [i32; 4]) -> [i32; 24] {
    let [a, b, c, d] = x;
    let ab_p = a + b;
    let ab_m = a - b;
    let cd_p = c + d;
    let cd_m = c - d;
    [
        // 0..8: HALF_UNITS_8 · x
        ab_p + cd_p,
        ab_p + cd_m,
        ab_p - cd_m,
        ab_p - cd_p,
        ab_m + cd_p,
        ab_m + cd_m,
        ab_m - cd_m,
        ab_m - cd_p,
        // 8..12: Q8_4 · x (pure shift, 0 adds)
        a << 1,
        b << 1,
        c << 1,
        d << 1,
        // 12..20: (β * HALF_UNITS_8) · x
        -((b + d) << 1),
        -((b + c) << 1),
        (c - b) << 1,
        (d - b) << 1,
        -((a + d) << 1),
        -((a + c) << 1),
        (c - a) << 1,
        (d - a) << 1,
        // 20..24: (β * Q8_4) · x (reuses ab_p/ab_m/cd_p/cd_m — 0 extra adds!)
        -(ab_p << 1),
        ab_m << 1,
        -(cd_p << 1),
        cd_m << 1,
    ]
}

/// Evaluate exact `<F24_LUT[idx], x>` using only `T24` select-add (0 multiplications).
#[inline]
pub fn eval_f24_t24(t24: &[i32; 24], idx: u8) -> i32 {
    let mag = (idx & 31) as usize;
    let v = if mag < 24 {
        t24[mag]
    } else {
        t24[mag - 12] >> 1
    };
    if (idx & 32) != 0 { -v } else { v }
}

/// Zero-repack conjugation permutation for `F24_LUT` (`F24_LUT[F24_CONJ_LUT[i]] == conj(F24_LUT[i])`).
pub const F24_CONJ_LUT: [u8; 64] = {
    let mut out = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        let v = F24_LUT[i];
        let cv = [v[0], -v[1], -v[2], -v[3]];
        let mut j = 0usize;
        while j < 64 {
            let w = F24_LUT[j];
            if w[0] == cv[0] && w[1] == cv[1] && w[2] == cv[2] && w[3] == cv[3] {
                out[i] = j as u8;
                break;
            }
            j += 1;
        }
        i += 1;
    }
    out
};

/// Zero-repack conjugation permutation for `F600_LUT` (`F600_LUT[F600_CONJ_LUT[i]] == conj(F600_LUT[i])`).
pub const F600_CONJ_LUT: [u8; 256] = {
    let mut out = [0u8; 256];
    let mut i = 0usize;
    while i < 256 {
        let v = F600_LUT[i];
        let cv = [v[0], -v[1], -v[2], -v[3]];
        let mut j = 0usize;
        while j < 256 {
            let w = F600_LUT[j];
            if w[0] == cv[0] && w[1] == cv[1] && w[2] == cv[2] && w[3] == cv[3] {
                out[i] = j as u8;
                break;
            }
            j += 1;
        }
        i += 1;
    }
    out
};

#[inline]
const fn mul_beta_pow_i32(mut v: [i32; 4], p: usize) -> [i32; 4] {
    let mut k = 0usize;
    while k < p {
        let [a, b, c, d] = v;
        v = [-a + b, -a - b, -c + d, -c - d];
        k += 1;
    }
    v
}

/// Exact `Oct1.5` (`120h`) head LUT for `Td-C2g-O15` (`T = 2`, 512 bytes, `|w| <= 16`):
/// `h ∈ 0..120` encodes `slot = h / 24 ∈ {0:(o=0,t=0), 1:(0,1), 2:(1,0), 3:(1,1), 4:(2,0)}`,
/// `u = h % 24`, and `h = 120..127` encodes exact ZERO (`[0,0,0,0]`).
pub const OCT15_HEAD_T2_LUT: [[i8; 4]; 128] = {
    let mut lut = [[0i8; 4]; 128];
    let mut h = 0usize;
    while h < 120 {
        let slot = h / 24;
        let u = h % 24;
        let oct = slot / 2;
        let tw = slot & 1;
        let lead = mul_beta_pow_i32(UNITS_24[u].0, tw + 2);
        lut[h] = [
            (lead[0] << oct) as i8,
            (lead[1] << oct) as i8,
            (lead[2] << oct) as i8,
            (lead[3] << oct) as i8,
        ];
        h += 1;
    }
    lut
};

/// Exact `Oct1.5` tail LUT for `Td-C2g-O15` (`T = 2`, `6 × 16 = 96` entries = 384 bytes, `|w| <= 24`):
/// indexed by `(slot << 4) | d0 | (d1 << 2)` where `slot = (h * 171) >> 12 ∈ 0..5` (`slot == 5` is exact zero).
pub const OCT15_TAIL_T2_LUT: [[i8; 4]; 96] = {
    let mut lut = [[0i8; 4]; 96];
    let mut slot = 0usize;
    while slot < 5 {
        let oct = slot / 2;
        let tw = slot & 1;
        let mut d1 = 0usize;
        while d1 < 4 {
            let t1 = if d1 != 0 { mul_beta_pow_i32(DIGITS_4[d1].0, tw + 1) } else { [0; 4] };
            let mut d0 = 0usize;
            while d0 < 4 {
                let t0 = if d0 != 0 { mul_beta_pow_i32(DIGITS_4[d0].0, tw) } else { [0; 4] };
                let idx = (slot << 4) | d0 | (d1 << 2);
                lut[idx] = [
                    ((t0[0] + t1[0]) << oct) as i8,
                    ((t0[1] + t1[1]) << oct) as i8,
                    ((t0[2] + t1[2]) << oct) as i8,
                    ((t0[3] + t1[3]) << oct) as i8,
                ];
                d0 += 1;
            }
            d1 += 1;
        }
        slot += 1;
    }
    lut
};

/// Exact `Oct1.5` (`120h`) head LUT for `Td-C3g-O15` (`T = 3`, 512 bytes, `|w| <= 32`):
/// `h ∈ 0..120` encodes `(oct, tw, u)` and `h = 120..127` encodes exact ZERO.
pub const OCT15_HEAD_T3_LUT: [[i8; 4]; 128] = {
    let mut lut = [[0i8; 4]; 128];
    let mut h = 0usize;
    while h < 120 {
        let slot = h / 24;
        let u = h % 24;
        let oct = slot / 2;
        let tw = slot & 1;
        let lead = mul_beta_pow_i32(UNITS_24[u].0, tw + 3);
        lut[h] = [
            (lead[0] << oct) as i8,
            (lead[1] << oct) as i8,
            (lead[2] << oct) as i8,
            (lead[3] << oct) as i8,
        ];
        h += 1;
    }
    lut
};

/// Exact `Oct1.5` tail LUT for `Td-C3g-O15` (`T = 3`, `6 × 64 = 384` entries = 1,536 bytes, `|w| <= 56`):
/// indexed by `(slot << 6) | d0 | (d1 << 2) | (d2 << 4)` where `slot = (h * 171) >> 12 ∈ 0..5` (`slot == 5` is exact zero).
pub const OCT15_TAIL_T3_LUT: [[i8; 4]; 384] = {
    let mut lut = [[0i8; 4]; 384];
    let mut slot = 0usize;
    while slot < 5 {
        let oct = slot / 2;
        let tw = slot & 1;
        let mut d2 = 0usize;
        while d2 < 4 {
            let t2 = if d2 != 0 { mul_beta_pow_i32(DIGITS_4[d2].0, tw + 2) } else { [0; 4] };
            let mut d1 = 0usize;
            while d1 < 4 {
                let t1 = if d1 != 0 { mul_beta_pow_i32(DIGITS_4[d1].0, tw + 1) } else { [0; 4] };
                let mut d0 = 0usize;
                while d0 < 4 {
                    let t0 = if d0 != 0 { mul_beta_pow_i32(DIGITS_4[d0].0, tw) } else { [0; 4] };
                    let idx = (slot << 6) | d0 | (d1 << 2) | (d2 << 4);
                    lut[idx] = [
                        ((t0[0] + t1[0] + t2[0]) << oct) as i8,
                        ((t0[1] + t1[1] + t2[1]) << oct) as i8,
                        ((t0[2] + t1[2] + t2[2]) << oct) as i8,
                        ((t0[3] + t1[3] + t2[3]) << oct) as i8,
                    ];
                    d0 += 1;
                }
                d1 += 1;
            }
            d2 += 1;
        }
        slot += 1;
    }
    lut
};

/// Pack one `Td-C2g-O15` (`E8`-glued) 8-weight pair into 20 bits:
/// `[6:0]=h0, [13:7]=h1, [15:14]=d0_shared, [17:16]=d1_0, [19:18]=d1_1`.
#[inline]
pub const fn pack_oct15_c2g_pair(h0: u8, h1: u8, d0: u8, d1_0: u8, d1_1: u8) -> u32 {
    ((h0 as u32) & 0x7F)
        | (((h1 as u32) & 0x7F) << 7)
        | (((d0 as u32) & 0x3) << 14)
        | (((d1_0 as u32) & 0x3) << 16)
        | (((d1_1 as u32) & 0x3) << 18)
}

/// Pack one `Td-C3g-O15` (`E8`-glued) 8-weight pair into 24 bits (3 exact bytes):
/// `[6:0]=h0, [13:7]=h1, [15:14]=d0_shared, [19:16]=d1_0|(d2_0<<2), [23:20]=d1_1|(d2_1<<2)`.
#[inline]
pub const fn pack_oct15_c3g_pair(h0: u8, h1: u8, d0: u8, d12_0: u8, d12_1: u8) -> u32 {
    ((h0 as u32) & 0x7F)
        | (((h1 as u32) & 0x7F) << 7)
        | (((d0 as u32) & 0x3) << 14)
        | (((d12_0 as u32) & 0xF) << 16)
        | (((d12_1 as u32) & 0xF) << 20)
}

/// Pack an `E8`-glued `Td-C2g-O15` (`T = 2`, Oct1.5) [`Symbol`] pair `(a, b)` into its exact 20-bit code.
/// Handles zero chunks (`is_zero == true`) by emitting `h = 120` and inheriting the live chunk's `d0`.
#[inline]
pub fn pack_oct15_c2g_symbols(a: crate::symbol::Symbol, b: crate::symbol::Symbol) -> u32 {
    let enc_h = |s: crate::symbol::Symbol| -> u8 {
        if s.is_zero {
            120
        } else {
            let slot = s.octave * 2 + s.twist;
            debug_assert!(slot < 5, "Oct1.5 slot out of range: oct={} tw={}", s.octave, s.twist);
            slot * 24 + s.unit
        }
    };
    debug_assert!(
        a.is_zero || b.is_zero || a.digits[0] == b.digits[0],
        "E8 glue mismatch: a.d0={} b.d0={}",
        a.digits[0],
        b.digits[0]
    );
    let d0 = if !a.is_zero {
        a.digits[0]
    } else if !b.is_zero {
        b.digits[0]
    } else {
        0
    };
    let d1_0 = if a.is_zero { 0 } else { a.digits[1] };
    let d1_1 = if b.is_zero { 0 } else { b.digits[1] };
    pack_oct15_c2g_pair(enc_h(a), enc_h(b), d0, d1_0, d1_1)
}

/// Pack an `E8`-glued `Td-C3g-O15` (`T = 3`, Oct1.5) [`Symbol`] pair `(a, b)` into its exact 24-bit code.
/// Handles zero chunks (`is_zero == true`) by emitting `h = 120` and inheriting the live chunk's `d0`.
#[inline]
pub fn pack_oct15_c3g_symbols(a: crate::symbol::Symbol, b: crate::symbol::Symbol) -> u32 {
    let enc_h = |s: crate::symbol::Symbol| -> u8 {
        if s.is_zero {
            120
        } else {
            let slot = s.octave * 2 + s.twist;
            debug_assert!(slot < 5, "Oct1.5 slot out of range: oct={} tw={}", s.octave, s.twist);
            slot * 24 + s.unit
        }
    };
    debug_assert!(
        a.is_zero || b.is_zero || a.digits[0] == b.digits[0],
        "E8 glue mismatch: a.d0={} b.d0={}",
        a.digits[0],
        b.digits[0]
    );
    let d0 = if !a.is_zero {
        a.digits[0]
    } else if !b.is_zero {
        b.digits[0]
    } else {
        0
    };
    let d12_0 = if a.is_zero { 0 } else { a.digits[1] | (a.digits[2] << 2) };
    let d12_1 = if b.is_zero { 0 } else { b.digits[1] | (b.digits[2] << 2) };
    pack_oct15_c3g_pair(enc_h(a), enc_h(b), d0, d12_0, d12_1)
}

/// Branchless exact `i8x4` decode of one `Td-C2g-O15` 20-bit pair -> `(w0, w1)` (`|w| <= 40`).
#[inline]
pub const fn decode_oct15_c2g_pair(p: u32) -> ([i8; 4], [i8; 4]) {
    let h0 = (p & 0x7F) as usize;
    let h1 = ((p >> 7) & 0x7F) as usize;
    let d0 = ((p >> 14) & 0x3) as usize;
    let t0 = d0 | ((((p >> 16) & 0x3) as usize) << 2);
    let t1 = d0 | ((((p >> 18) & 0x3) as usize) << 2);
    let s0 = (h0 * 171) >> 12;
    let s1 = (h1 * 171) >> 12;
    let a0 = OCT15_HEAD_T2_LUT[h0];
    let b0 = OCT15_TAIL_T2_LUT[(s0 << 4) | t0];
    let a1 = OCT15_HEAD_T2_LUT[h1];
    let b1 = OCT15_TAIL_T2_LUT[(s1 << 4) | t1];
    (
        [a0[0] + b0[0], a0[1] + b0[1], a0[2] + b0[2], a0[3] + b0[3]],
        [a1[0] + b1[0], a1[1] + b1[1], a1[2] + b1[2], a1[3] + b1[3]],
    )
}

/// Branchless exact `i8x4` decode of one `Td-C3g-O15` 24-bit pair -> `(w0, w1)` (`|w| <= 88`).
#[inline]
pub const fn decode_oct15_c3g_pair(p: u32) -> ([i8; 4], [i8; 4]) {
    let h0 = (p & 0x7F) as usize;
    let h1 = ((p >> 7) & 0x7F) as usize;
    let d0 = ((p >> 14) & 0x3) as usize;
    let t0 = d0 | ((((p >> 16) & 0xF) as usize) << 2);
    let t1 = d0 | ((((p >> 20) & 0xF) as usize) << 2);
    let s0 = (h0 * 171) >> 12;
    let s1 = (h1 * 171) >> 12;
    let a0 = OCT15_HEAD_T3_LUT[h0];
    let b0 = OCT15_TAIL_T3_LUT[(s0 << 6) | t0];
    let a1 = OCT15_HEAD_T3_LUT[h1];
    let b1 = OCT15_TAIL_T3_LUT[(s1 << 6) | t1];
    (
        [a0[0] + b0[0], a0[1] + b0[1], a0[2] + b0[2], a0[3] + b0[3]],
        [a1[0] + b1[0], a1[1] + b1[1], a1[2] + b1[2], a1[3] + b1[3]],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::isoclinic::{qconj_i64, qmul_i64, E_BASIS};
    use std::collections::HashSet;

    #[test]
    fn verify_f24_and_f600_uniqueness_t24_and_closure() {
        let s24: HashSet<[i8; 4]> = F24_LUT.iter().copied().collect();
        assert_eq!(s24.len(), 64);
        let s600: HashSet<[i8; 4]> = F600_LUT.iter().copied().collect();
        assert_eq!(s600.len(), 256);

        // Verify T24 select-add exact parity for all 64 F24 entries across random activations
        let xs = [[21, -14, 35, 9], [-63, 63, -1, 42], [127, -127, 88, -55]];
        for x in xs {
            let t24 = build_f24_table24(x);
            for idx in 0..64u8 {
                let w = F24_LUT[idx as usize];
                let ref_dot = (w[0] as i32) * x[0]
                    + (w[1] as i32) * x[1]
                    + (w[2] as i32) * x[2]
                    + (w[3] as i32) * x[3];
                assert_eq!(eval_f24_t24(&t24, idx), ref_dot);
            }
        }

        // Verify exact conjugation & Q8 closure for both F24 and F600
        for i in 0..64 {
            let v = F24_LUT[i];
            let cv = qconj_i64([v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64]);
            let got = F24_LUT[F24_CONJ_LUT[i] as usize];
            assert_eq!([got[0] as i64, got[1] as i64, got[2] as i64, got[3] as i64], cv);
            for e in E_BASIS {
                let prod = qmul_i64(e, [v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64]);
                assert!(s24.contains(&[prod[0] as i8, prod[1] as i8, prod[2] as i8, prod[3] as i8]));
            }
        }
        for i in 0..256 {
            let v = F600_LUT[i];
            let cv = qconj_i64([v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64]);
            let got = F600_LUT[F600_CONJ_LUT[i] as usize];
            assert_eq!([got[0] as i64, got[1] as i64, got[2] as i64, got[3] as i64], cv);
            for e in E_BASIS {
                let prod = qmul_i64(e, [v[0] as i64, v[1] as i64, v[2] as i64, v[3] as i64]);
                assert!(s600.contains(&[prod[0] as i8, prod[1] as i8, prod[2] as i8, prod[3] as i8]));
            }
        }
    }

    #[test]
    fn verify_oct15_c2g_and_c3g_luts_match_symbol_decode_w() {
        use crate::symbol::Symbol;

        // Verify slot = (h * 171) >> 12 == h / 24 for every h in 0..=120
        for h in 0..=120usize {
            assert_eq!((h * 171) >> 12, h / 24, "slot mismatch at h={h}");
        }
        // Exhaustively verify every Oct1.5 T=2 symbol (including ZERO h=120)
        let mut max_c2 = 0i32;
        for h in 0..=120u8 {
            for d0 in 0..4u8 {
                for d1 in 0..4u8 {
                    let sym = if h == 120 {
                        Symbol::ZERO
                    } else {
                        let slot = h / 24;
                        Symbol::general(h % 24, slot & 1, slot / 2, 2, [d0, d1, 0, 0])
                    };
                    let ref_w = sym.decode_w().0;
                    let p = pack_oct15_c2g_pair(h, 120, d0, d1, 0);
                    let (w0, w1) = decode_oct15_c2g_pair(p);
                    assert_eq!(w1, [0, 0, 0, 0]);
                    for k in 0..4 {
                        assert_eq!(w0[k] as i32, ref_w[k], "T2 mismatch h={h} d0={d0} d1={d1}");
                        max_c2 = max_c2.max(ref_w[k].abs());
                    }
                }
            }
        }
        assert!(max_c2 <= 40, "unexpected T2 max |w| = {max_c2}");

        // Exhaustively verify every Oct1.5 T=3 symbol (including ZERO h=120)
        let mut max_c3 = 0i32;
        for h in 0..=120u8 {
            for d0 in 0..4u8 {
                for d1 in 0..4u8 {
                    for d2 in 0..4u8 {
                        let sym = if h == 120 {
                            Symbol::ZERO
                        } else {
                            let slot = h / 24;
                            Symbol::general(h % 24, slot & 1, slot / 2, 3, [d0, d1, d2, 0])
                        };
                        let ref_w = sym.decode_w().0;
                        let p = pack_oct15_c3g_pair(120, h, d0, 0, d1 | (d2 << 2));
                        let (w0, w1) = decode_oct15_c3g_pair(p);
                        assert_eq!(w0, [0, 0, 0, 0]);
                        for k in 0..4 {
                            assert_eq!(w1[k] as i32, ref_w[k], "T3 mismatch h={h} d0={d0} d1={d1} d2={d2}");
                            max_c3 = max_c3.max(ref_w[k].abs());
                        }
                    }
                }
            }
        }
        assert!(max_c3 <= 88, "unexpected T3 max |w| = {max_c3}");

        // Verify symbol-pair helpers on glued live+live, zero+live, live+zero, and zero+zero pairs
        let a2 = Symbol::general(7, 1, 1, 2, [3, 2, 0, 0]);
        let b2 = Symbol::general(19, 0, 2, 2, [3, 1, 0, 0]);
        for (sa, sb) in [(a2, b2), (Symbol::ZERO, b2), (a2, Symbol::ZERO), (Symbol::ZERO, Symbol::ZERO)] {
            let (wa, wb) = decode_oct15_c2g_pair(pack_oct15_c2g_symbols(sa, sb));
            let ra = sa.decode_w().0;
            let rb = sb.decode_w().0;
            for k in 0..4 {
                assert_eq!(wa[k] as i32, ra[k]);
                assert_eq!(wb[k] as i32, rb[k]);
            }
        }
        let a3 = Symbol::general(11, 0, 2, 3, [2, 3, 1, 0]);
        let b3 = Symbol::general(5, 1, 0, 3, [2, 0, 3, 0]);
        for (sa, sb) in [(a3, b3), (Symbol::ZERO, b3), (a3, Symbol::ZERO), (Symbol::ZERO, Symbol::ZERO)] {
            let (wa, wb) = decode_oct15_c3g_pair(pack_oct15_c3g_symbols(sa, sb));
            let ra = sa.decode_w().0;
            let rb = sb.decode_w().0;
            for k in 0..4 {
                assert_eq!(wa[k] as i32, ra[k]);
                assert_eq!(wb[k] as i32, rb[k]);
            }
        }
    }
}

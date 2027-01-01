// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Exact doubled Hurwitz quaternion arithmetic for Twindragon.
//!
//! A Hurwitz integer has coordinates that are all integers or all half-integers.
//! We represent any Hurwitz quaternion `V` as `Quat2([2*v0, 2*v1, 2*v2, 2*v3])`
//! so every operation is exact integer arithmetic with zero rounding.

/// Doubled Hurwitz quaternion: stores `2 * V = (2v0, 2v1, 2v2, 2v3)`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub struct Quat2(pub [i32; 4]);

/// The 12 positive-representative Hurwitz units (doubled: `2 * u`).
///
/// - Indices `0..4`: axis units `+1, +i, +j, +k`.
/// - Indices `4..12`: half-integer units `(1, ±1, ±1, ±1) / 2`.
///
/// The remaining 12 units (`12..24`) are the exact negations of `0..12`.
pub const UNITS_12: [Quat2; 12] = [
    Quat2([2, 0, 0, 0]),
    Quat2([0, 2, 0, 0]),
    Quat2([0, 0, 2, 0]),
    Quat2([0, 0, 0, 2]),
    Quat2([1, 1, 1, 1]),
    Quat2([1, 1, 1, -1]),
    Quat2([1, 1, -1, 1]),
    Quat2([1, 1, -1, -1]),
    Quat2([1, -1, 1, 1]),
    Quat2([1, -1, 1, -1]),
    Quat2([1, -1, -1, 1]),
    Quat2([1, -1, -1, -1]),
];

/// All 24 Hurwitz units (doubled: `2 * u`), ordered as 12 positive reps followed by their 12 negatives.
pub const UNITS_24: [Quat2; 24] = {
    let mut out = [Quat2([0; 4]); 24];
    let mut idx = 0;
    while idx < 12 {
        out[idx] = UNITS_12[idx];
        let c = UNITS_12[idx].0;
        out[idx + 12] = Quat2([-c[0], -c[1], -c[2], -c[3]]);
        idx += 1;
    }
    out
};

/// The 4 tail digits (doubled: `2 * d`):
/// - `0`: `0`
/// - `1`: `1` (unit 0)
/// - `2`: `(1 + i + j + k) / 2` (unit 4)
/// - `3`: `(1 + i + j - k) / 2` (unit 5)
pub const DIGITS_4: [Quat2; 4] = [
    Quat2([0, 0, 0, 0]),
    Quat2([2, 0, 0, 0]),
    Quat2([1, 1, 1, 1]),
    Quat2([1, 1, 1, -1]),
];

/// Maps a nonzero tail digit `d ∈ {1, 2, 3}` to its unit index in `UNITS_24`.
pub const DIGIT_TO_UNIT: [Option<u8>; 4] = [None, Some(0), Some(4), Some(5)];

/// Precomputed left-multiplication permutation on `UNITS_24` by quaternion unit `i`:
/// `MUL_I_PERM[u]` is the unit index `u'` such that `i * UNITS_24[u] == UNITS_24[u']`.
pub const MUL_I_PERM: [u8; 24] = {
    let mut perm = [0u8; 24];
    let mut u = 0;
    while u < 24 {
        let c = UNITS_24[u].0;
        // i * (a + bi + cj + dk) = (-b, a, -d, c)
        let target = [-c[1], c[0], -c[3], c[2]];
        let mut found = 0u8;
        let mut v = 0;
        while v < 24 {
            let t = UNITS_24[v].0;
            if t[0] == target[0] && t[1] == target[1] && t[2] == target[2] && t[3] == target[3] {
                found = v as u8;
                break;
            }
            v += 1;
        }
        perm[u] = found;
        u += 1;
    }
    perm
};

/// `MUL_I_POW_PERM[q][u]` gives the unit index of `i^q * UNITS_24[u]` for `q ∈ 0..4`.
pub const MUL_I_POW_PERM: [[u8; 24]; 4] = {
    let mut table = [[0u8; 24]; 4];
    let mut u = 0;
    while u < 24 {
        table[0][u] = u as u8;
        table[1][u] = MUL_I_PERM[u];
        table[2][u] = MUL_I_PERM[table[1][u] as usize];
        table[3][u] = MUL_I_PERM[table[2][u] as usize];
        u += 1;
    }
    table
};

impl Quat2 {
    pub const ZERO: Self = Self([0, 0, 0, 0]);

    #[inline]
    pub const fn new(a: i32, b: i32, c: i32, d: i32) -> Self {
        Self([a, b, c, d])
    }

    /// Left multiplication by radix `β = -(1 + i)`.
    /// `(-1 - i)(a + bi + cj + dk) = (-a + b) + (-a - b)i + (-c + d)j + (-c - d)k`.
    #[inline]
    pub const fn mul_beta(self) -> Self {
        let [a, b, c, d] = self.0;
        Self([-a + b, -a - b, -c + d, -c - d])
    }

    /// Left multiplication by conjugate radix `β̄ = -1 + i`.
    /// `(-1 + i)(a + bi + cj + dk) = (-(a+b), a-b, -(c+d), c-d)`.
    #[inline]
    pub const fn mul_beta_bar(self) -> Self {
        let [a, b, c, d] = self.0;
        Self([-(a + b), a - b, -(c + d), c - d])
    }

    /// Left multiplication by `β^m` for `m >= 0`.
    #[inline]
    pub const fn mul_beta_pow(mut self, m: u32) -> Self {
        let mut i = 0;
        while i < m {
            self = self.mul_beta();
            i += 1;
        }
        self
    }

    /// Left multiplication by quaternion unit `i`.
    #[inline]
    pub const fn mul_i(self) -> Self {
        let [a, b, c, d] = self.0;
        Self([-b, a, -d, c])
    }

    #[inline]
    pub const fn add(self, rhs: Self) -> Self {
        Self([
            self.0[0] + rhs.0[0],
            self.0[1] + rhs.0[1],
            self.0[2] + rhs.0[2],
            self.0[3] + rhs.0[3],
        ])
    }

    #[inline]
    pub const fn neg(self) -> Self {
        Self([-self.0[0], -self.0[1], -self.0[2], -self.0[3]])
    }

    #[inline]
    pub const fn shl(self, shift: u32) -> Self {
        Self([
            self.0[0] << shift,
            self.0[1] << shift,
            self.0[2] << shift,
            self.0[3] << shift,
        ])
    }

    /// Exact inner product `<self, x>` as `i64`.
    #[inline]
    pub const fn dot_i64(self, x: [i32; 4]) -> i64 {
        (self.0[0] as i64) * (x[0] as i64)
            + (self.0[1] as i64) * (x[1] as i64)
            + (self.0[2] as i64) * (x[2] as i64)
            + (self.0[3] as i64) * (x[3] as i64)
    }

    /// Exact inner product `<self, x>` as `i32` (for activation chunks within range).
    #[inline]
    pub const fn dot_i32(self, x: [i32; 4]) -> i32 {
        self.0[0] * x[0] + self.0[1] * x[1] + self.0[2] * x[2] + self.0[3] * x[3]
    }

    /// Floating-point decoded coordinates `V = self / 2.0` (or `w = self` when using doubled convention).
    #[inline]
    pub fn to_f32_doubled(self) -> [f32; 4] {
        [
            self.0[0] as f32,
            self.0[1] as f32,
            self.0[2] as f32,
            self.0[3] as f32,
        ]
    }

    #[inline]
    pub fn max_abs_coord(self) -> i32 {
        self.0[0]
            .abs()
            .max(self.0[1].abs())
            .max(self.0[2].abs())
            .max(self.0[3].abs())
    }
}

/// Apply `β̄` to an integer activation chunk `x = [a, b, c, d]`.
/// Costs 4 additions/subtractions and 0 multiplications.
#[inline]
pub const fn mul_beta_bar_i32(x: [i32; 4]) -> [i32; 4] {
    let [a, b, c, d] = x;
    [-(a + b), a - b, -(c + d), c - d]
}

/// Apply `β̄` to an `i64` activation chunk.
#[inline]
pub const fn mul_beta_bar_i64(x: [i64; 4]) -> [i64; 4] {
    let [a, b, c, d] = x;
    [-(a + b), a - b, -(c + d), c - d]
}

/// Build the 6-level activation ladder `y_m = β̄^m x` for `m = 0..6`.
#[inline]
pub const fn build_ladder_i64(x: [i32; 4]) -> [[i64; 4]; 6] {
    let y0 = [x[0] as i64, x[1] as i64, x[2] as i64, x[3] as i64];
    let y1 = mul_beta_bar_i64(y0);
    let y2 = mul_beta_bar_i64(y1);
    let y3 = mul_beta_bar_i64(y2);
    let y4 = mul_beta_bar_i64(y3);
    let y5 = mul_beta_bar_i64(y4);
    [y0, y1, y2, y3, y4, y5]
}

/// Build the 24-entry sign-magnitude lookup table (plus slot 24 = 0) for a chunk `x`.
///
/// - `table[0..12]`:  `2 * <u_m, x>` for `m = 0..12` (level 0, twist 0)
/// - `table[12..24]`: `2 * <β * u_m, x>` for `m = 0..12` (level 1, twist 1)
/// - `table[24]`:     `0` (zero symbol)
///
/// Uses only 20 additions/subtractions and bit-shifts, with ZERO multiplications.
/// Every entry has magnitude `<= 4 * max_i |x_i|`.
#[inline]
pub fn build_table24(x: [i32; 4]) -> [i32; 25] {
    let [a, b, c, d] = x;
    let ab_p = a + b;
    let ab_m = a - b;
    let cd_p = c + d;
    let cd_m = c - d;

    let mut t = [0i32; 25];
    // Level 0: 2 * <u_m, x>
    t[0] = a << 1;
    t[1] = b << 1;
    t[2] = c << 1;
    t[3] = d << 1;
    t[4] = ab_p + cd_p;
    t[5] = ab_p + cd_m;
    t[6] = ab_p - cd_m;
    t[7] = ab_p - cd_p;
    t[8] = ab_m + cd_p;
    t[9] = ab_m + cd_m;
    t[10] = ab_m - cd_m;
    t[11] = ab_m - cd_p;

    // Level 1: 2 * <β * u_m, x> = 2 * <u_m, β̄ * x>
    // where β̄ * x = (-ab_p, ab_m, -cd_p, cd_m).
    t[12] = -(ab_p << 1);
    t[13] = ab_m << 1;
    t[14] = -(cd_p << 1);
    t[15] = cd_m << 1;
    // Half-integer sums simplify via cancellation to 2*(±b±d), 2*(±b±c), 2*(±a±d), 2*(±a±c):
    t[16] = -((b + d) << 1);
    t[17] = -((b + c) << 1);
    t[18] = (c - b) << 1;
    t[19] = (d - b) << 1;
    t[20] = -((a + d) << 1);
    t[21] = -((a + c) << 1);
    t[22] = (c - a) << 1;
    t[23] = (d - a) << 1;

    t[24] = 0;
    t
}

/// Build the 48-entry signed lookup table (padded to 64 entries, slot 48..64 = 0) for a chunk `x`.
///
/// Layout:
/// - `0..12`:   `+table24[0..12]`   (twist 0, sign 0)
/// - `12..24`:  `-table24[0..12]`   (twist 0, sign 1)
/// - `24..36`:  `+table24[12..24]`  (twist 1, sign 0)
/// - `36..48`:  `-table24[12..24]`  (twist 1, sign 1)
/// - `48..64`:  `0` (zero symbol)
#[inline]
pub fn build_table48(x: [i32; 4]) -> [i32; 64] {
    let t24 = build_table24(x);
    let mut t48 = [0i32; 64];
    let mut i = 0;
    while i < 12 {
        t48[i] = t24[i];
        t48[12 + i] = -t24[i];
        t48[24 + i] = t24[12 + i];
        t48[36 + i] = -t24[12 + i];
        i += 1;
    }
    t48
}

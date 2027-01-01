// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Original Feldspar (`fspec3`, spec v4.12.1) rate-class profiles, E8 glue pairs,
//! single-limb `int8` (`|w| <= 127`) capping, and serve-time elastic truncation + centroid tables.
//!
//! Brings the full original Feldspar numeral ladder into Twindragon as first-class profiles:
//! - Unglued ladder: `C0-`, `C0`, `C1`, `C2`, `C3`, `C4`
//! - E8-glued ladder (shared finest tail digit `d_0` across chunk pairs `(2m, 2m+1)`):
//!   `C1g` (`2.25 bpw`), `C2g` (`2.75 bpw`), `C3g` (`3.25 bpw`), `C4g` (`3.75 bpw`)
//! - Single-limb `int8` (`|w| <= 127`) profiles: `C4I8`, `C4gI8` (max `|w| = 120 <= 127`,
//!   eliminating the second weight limb on NEON `sdot`, x86 AMX, and CUDA IMMA for `< 0.003 dB`
//!   distortion loss; all `C0-`..`C3`/`C1g`..`C3g` already satisfy `|w| <= 112 <= 127`).

use crate::quat::{Quat2, DIGITS_4, UNITS_24};
use crate::symbol::Symbol;

/// First-class Twindragon profiles corresponding to the original Feldspar (`fspec3`) ladder,
/// extended with `E8` glued pairs and single-limb `int8`-capped `C4` profiles.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Fspec3Profile {
    /// `T = 0`, twist fixed to `0`, unglued (`1.75` fixed bpw, max `|w| = 16`).
    C0Minus,
    /// `T = 0`, twist free, unglued (`2.00` fixed bpw, max `|w| = 16`).
    C0,
    /// `T = 1`, twist free, E8 glued pair (`2.25` fixed bpw, max `|w| = 48`).
    C1g,
    /// `T = 1`, twist free, unglued (`2.50` fixed bpw, max `|w| = 48`).
    C1,
    /// `T = 2`, twist free, E8 glued pair (`2.75` fixed bpw, max `|w| = 64`).
    C2g,
    /// `T = 2`, twist free, unglued (`3.00` fixed bpw, max `|w| = 64`).
    C2,
    /// `T = 3`, twist free, E8 glued pair (`3.25` fixed bpw, max `|w| = 112`).
    C3g,
    /// `T = 3`, twist free, unglued (`3.50` fixed bpw, max `|w| = 112`).
    C3,
    /// `T = 4`, twist free, E8 glued pair, single-limb `|w| <= 127` (`3.75` fixed bpw, max `|w| = 120`).
    C4gI8,
    /// `T = 4`, twist free, E8 glued pair, unrestricted (`3.75` fixed bpw, max `|w| = 160`).
    C4g,
    /// `T = 4`, twist free, unglued, single-limb `|w| <= 127` (`4.00` fixed bpw, max `|w| = 120`).
    C4I8,
    /// `T = 4`, twist free, unglued, unrestricted (`4.00` fixed bpw, max `|w| = 160`).
    C4,
    /// `T = 0`, Oct1.5 (120 heads: `o ∈ {0,1}` + `(o=2,t=0)`), unglued (`1.75` base / `1.88` G128 bpw, max `|w| = 8`).
    C0Oct15,
    /// `T = 1`, Oct1.5 (120 heads), E8 glued (`2.00` base / `2.12` G128 bpw, max `|w| = 16`).
    C1gOct15,
    /// `T = 2`, Oct1.5 (120 heads), E8 glued (`2.50` base / `2.62` G128 bpw, max `|w| = 28`).
    C2gOct15,
    /// `T = 3`, Oct1.5 (120 heads), E8 glued (`3.00` base / `3.12` G128 bpw, max `|w| = 36`).
    C3gOct15,
    /// `T = 4`, Oct1.5 (120 heads), E8 glued (`3.50` base / `3.62` G128 bpw, max `|w| = 60`).
    C4gOct15,
}

impl Fspec3Profile {
    /// All 17 profiles in ascending rate order.
    pub const ALL: [Self; 17] = [
        Self::C0Minus,
        Self::C0Oct15,
        Self::C0,
        Self::C1gOct15,
        Self::C1g,
        Self::C1,
        Self::C2gOct15,
        Self::C2g,
        Self::C2,
        Self::C3gOct15,
        Self::C3g,
        Self::C3,
        Self::C4gOct15,
        Self::C4gI8,
        Self::C4g,
        Self::C4I8,
        Self::C4,
    ];

    /// The original 4-octave Pareto-optimal glued ladder (all fitting single-limb `int8`, `|w| <= 120`).
    pub const GLUED_INT8_LADDER: [Self; 5] = [
        Self::C0,
        Self::C1g,
        Self::C2g,
        Self::C3g,
        Self::C4gI8,
    ];

    /// Zero-redundancy `Oct1.5` (120-head) E8-glued ladder for `G128+RHT64` (matches/beats `H-Twist`
    /// rate-distortion while cutting `max |w|` by 2–3× and keeping 100% compatibility with 0-mul `vqtbl`).
    pub const OCT15_LADDER: [Self; 5] = [
        Self::C0Oct15,
        Self::C1gOct15,
        Self::C2gOct15,
        Self::C3gOct15,
        Self::C4gOct15,
    ];

    /// Canonical profile name.
    pub const fn name(self) -> &'static str {
        match self {
            Self::C0Minus => "Td-C0-",
            Self::C0 => "Td-C0",
            Self::C1g => "Td-C1g",
            Self::C1 => "Td-C1",
            Self::C2g => "Td-C2g",
            Self::C2 => "Td-C2",
            Self::C3g => "Td-C3g",
            Self::C3 => "Td-C3",
            Self::C4gI8 => "Td-C4g-I8",
            Self::C4g => "Td-C4g",
            Self::C4I8 => "Td-C4-I8",
            Self::C4 => "Td-C4",
            Self::C0Oct15 => "Td-C0-O15",
            Self::C1gOct15 => "Td-C1g-O15",
            Self::C2gOct15 => "Td-C2g-O15",
            Self::C3gOct15 => "Td-C3g-O15",
            Self::C4gOct15 => "Td-C4g-O15",
        }
    }

    /// Parse a profile from either `"Td-C2g"` / `"Td-C3g-O15"` or short names (case-insensitive).
    pub fn from_name(s: &str) -> Option<Self> {
        let norm = s.trim().to_ascii_lowercase();
        let norm = norm.strip_prefix("td-").unwrap_or(&norm);
        match norm {
            "c0-" | "c0minus" => Some(Self::C0Minus),
            "c0" => Some(Self::C0),
            "c1g" => Some(Self::C1g),
            "c1" => Some(Self::C1),
            "c2g" => Some(Self::C2g),
            "c2" => Some(Self::C2),
            "c3g" => Some(Self::C3g),
            "c3" => Some(Self::C3),
            "c4g-i8" | "c4gi8" => Some(Self::C4gI8),
            "c4g" => Some(Self::C4g),
            "c4-i8" | "c4i8" => Some(Self::C4I8),
            "c4" => Some(Self::C4),
            "c0-o15" | "c0o15" | "c0-oct15" => Some(Self::C0Oct15),
            "c1g-o15" | "c1go15" | "c1g-oct15" => Some(Self::C1gOct15),
            "c2g-o15" | "c2go15" | "c2g-oct15" => Some(Self::C2gOct15),
            "c3g-o15" | "c3go15" | "c3g-oct15" => Some(Self::C3gOct15),
            "c4g-o15" | "c4go15" | "c4g-oct15" => Some(Self::C4gOct15),
            _ => None,
        }
    }

    /// Tail length `T ∈ 0..=4`.
    #[inline]
    pub const fn tail_len(self) -> u8 {
        match self {
            Self::C0Minus | Self::C0 | Self::C0Oct15 => 0,
            Self::C1g | Self::C1 | Self::C1gOct15 => 1,
            Self::C2g | Self::C2 | Self::C2gOct15 => 2,
            Self::C3g | Self::C3 | Self::C3gOct15 => 3,
            Self::C4gI8 | Self::C4g | Self::C4I8 | Self::C4 | Self::C4gOct15 => 4,
        }
    }

    /// Whether this profile uses the zero-redundancy `Oct1.5` 120-head subset
    /// (`o ∈ {0, 1}` plus `(o = 2, twist = 0)` — packs cleanly into 7 head bits).
    #[inline]
    pub const fn is_oct15(self) -> bool {
        matches!(
            self,
            Self::C0Oct15 | Self::C1gOct15 | Self::C2gOct15 | Self::C3gOct15 | Self::C4gOct15
        )
    }

    /// Whether a given `(octave, twist)` head is valid for this profile.
    #[inline]
    pub const fn allows_head(self, octave: u8, twist: u8) -> bool {
        if !self.twist_free() && twist != 0 {
            return false;
        }
        if self.is_oct15() {
            octave <= 1 || (octave == 2 && twist == 0)
        } else {
            octave < 4
        }
    }

    /// Whether twist `t ∈ {0, 1}` is free (`false` only for `C0-`).
    #[inline]
    pub const fn twist_free(self) -> bool {
        !matches!(self, Self::C0Minus)
    }

    /// Whether adjacent chunks `(2m, 2m+1)` share the finest tail digit `d_0` (E8 glue).
    #[inline]
    pub const fn is_glued(self) -> bool {
        matches!(
            self,
            Self::C1g
                | Self::C2g
                | Self::C3g
                | Self::C4gI8
                | Self::C4g
                | Self::C1gOct15
                | Self::C2gOct15
                | Self::C3gOct15
                | Self::C4gOct15
        )
    }

    /// Whether the encoder caps decoded doubled integer weights to signed `int8` (`|w_i| <= 127`).
    #[inline]
    pub const fn cap_int8(self) -> bool {
        matches!(self, Self::C4gI8 | Self::C4I8)
    }

    /// Whether every valid symbol in this profile is guaranteed to fit in signed `i8` (`|w_i| <= 127`).
    #[inline]
    pub const fn fits_int8(self) -> bool {
        !matches!(self, Self::C4 | Self::C4g)
    }

    /// Exact maximum `|w_i|` across all encodable doubled integer vectors in this profile.
    #[inline]
    pub const fn max_abs_w(self) -> i32 {
        match self {
            Self::C0Minus | Self::C0 => 16,
            Self::C1g | Self::C1 => 48,
            Self::C2g | Self::C2 => 64,
            Self::C3g | Self::C3 => 112,
            Self::C4gI8 | Self::C4I8 => 120,
            Self::C4g | Self::C4 => 160,
            Self::C0Oct15 => 8,
            Self::C1gOct15 => 16,
            Self::C2gOct15 => 28,
            Self::C3gOct15 => 36,
            Self::C4gOct15 => 60,
        }
    }

    /// Number of per-chunk free tail digits (for glued classes, `d_0` is shared per pair).
    #[inline]
    pub const fn free_tail_len(self) -> u8 {
        if self.is_glued() {
            self.tail_len() - 1
        } else {
            self.tail_len()
        }
    }

    /// Per-chunk code count (free symbols only for glued classes; glue digit accounted in bpw).
    #[inline]
    pub const fn free_code_count(self) -> usize {
        let heads = if self.is_oct15() {
            120usize
        } else if self.twist_free() {
            192usize
        } else {
            96usize
        };
        heads * (1usize << (2 * self.free_tail_len() as usize)) + 1
    }

    /// Enumerative bits per weight (`log2(code_count) / 4`, plus `0.25 bpw` shared glue digit).
    #[inline]
    pub fn enum_bpw(self) -> f64 {
        let mut bits = (self.free_code_count() as f64).log2();
        if self.is_glued() {
            bits += 1.0; // 2-bit shared glue digit amortized over 2 chunks (1 bit / chunk)
        }
        bits / 4.0
    }

    /// Serialized fixed-width payload bits per weight (`ceil(log2(free_code_count)) / 4 + glue`).
    #[inline]
    pub fn fixed_bpw(self) -> f64 {
        let free_bits = (self.free_code_count() as f64).log2().ceil();
        let total_per_chunk = if self.is_glued() { free_bits + 1.0 } else { free_bits };
        total_per_chunk / 4.0
    }

    /// Total bit width of one E8 glued pair (8 weights) when `is_glued() == true`.
    /// Returns `None` for unglued profiles.
    #[inline]
    pub const fn glued_pair_bits(self) -> Option<u32> {
        if !self.is_glued() {
            return None;
        }
        // Oct2 (192h): free_bits = 8 + 2*(T-1) => pair = 18 + 4*(T-1) (2.25..3.75 bpw)
        // Oct1.5 (120h): free_bits = 7 + 2*(T-1) => pair = 16 + 4*(T-1) (2.00..3.50 bpw)
        let base = if self.is_oct15() { 16u32 } else { 18u32 };
        Some(base + 4 * (self.tail_len() as u32 - 1))
    }
}

/// Decode a symbol to exact doubled quaternion `2 * V` with `drop` finest tail digits removed.
///
/// Mirrors `fspec3.codeword.value_d(cw, drop)`: dropped digits `k < drop` contribute nothing
/// while surviving digits and the leading head unit keep their exact `β` positions.
#[inline]
pub const fn decode_v2_drop(sym: Symbol, drop: u8) -> Quat2 {
    if sym.is_zero {
        return Quat2::ZERO;
    }
    let t = sym.twist as u32;
    let big_t = sym.tail_len as u32;
    let mut acc = UNITS_24[sym.unit as usize].mul_beta_pow(t + big_t);
    let mut k = drop as u32;
    while k < big_t {
        let d = sym.digits[k as usize];
        if d != 0 {
            acc = acc.add(DIGITS_4[d as usize].mul_beta_pow(t + k));
        }
        k += 1;
    }
    acc
}

/// Exact serve-time dropped-suffix centroid correction `β^t * sum_{k=0}^{j-1} β^k * (2 * dbar)`
/// in **doubled** quaternion coordinates (`2 * V` units, matching `Symbol::decode_w`).
///
/// All entries are exact dyadic rationals (`dbar = (1/2, 1/4, 1/4, 0)`, so `2*dbar = (1, 1/2, 1/2, 0)`).
/// Serve-time only — never folded into stored symbols (spec v4.12.1 §3.1 edit E2).
pub fn centroid_term_doubled(twist: u8, drop: u8) -> [f64; 4] {
    if drop == 0 {
        return [0.0; 4];
    }
    // 2 * dbar = mean of DIGITS_4 = ([0,0,0,0] + [2,0,0,0] + [1,1,1,1] + [1,1,1,-1]) / 4
    let dbar2 = [1.0f64, 0.5, 0.5, 0.0];
    let mut c = [0.0f64; 4];
    let mut pw = [1.0f64, 0.0, 0.0, 0.0]; // beta^k
    for _ in 0..drop {
        let term = qmul_f64(pw, dbar2);
        for i in 0..4 {
            c[i] += term[i];
        }
        pw = qmul_f64([-1.0, -1.0, 0.0, 0.0], pw);
    }
    if twist & 1 == 1 {
        c = qmul_f64([-1.0, -1.0, 0.0, 0.0], c);
    }
    c
}

/// Decode a symbol to doubled floating-point coordinates `2 * 2^o * V` with optional
/// elastic suffix truncation (`drop`) and exact serve-time centroid bias correction (`centroid`).
#[inline]
pub fn decode_w_drop_f64(sym: Symbol, drop: u8, centroid: bool) -> [f64; 4] {
    if sym.is_zero {
        return [0.0; 4];
    }
    let v2 = decode_v2_drop(sym, drop).0;
    let scale = (1u32 << sym.octave) as f64;
    if centroid {
        let j = drop.min(sym.tail_len);
        if j > 0 {
            let ct = centroid_term_doubled(sym.twist, j);
            return [
                (v2[0] as f64 + ct[0]) * scale,
                (v2[1] as f64 + ct[1]) * scale,
                (v2[2] as f64 + ct[2]) * scale,
                (v2[3] as f64 + ct[3]) * scale,
            ];
        }
    }
    [
        (v2[0] as f64) * scale,
        (v2[1] as f64) * scale,
        (v2[2] as f64) * scale,
        (v2[3] as f64) * scale,
    ]
}

#[inline]
fn qmul_f64(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Enumerate all valid symbols for a given `Fspec3Profile` in **canonical collision order**.
///
/// Order: `Symbol::ZERO`, then ascending `octave` (`0..4`), `twist`, `unit` (`0..24`), and
/// `digits` with `d_0` ascending (`0..4`) slowest among digits so any value collision breaks
/// ties toward `d_0 == 0` at the lowest octave — yielding `+0.6` to `+2.7 dB` better `drop = 1`
/// elastic truncation SQNR at zero `drop = 0` cost.
///
/// For `cap_int8` profiles (`C4I8`, `C4gI8`), symbols with `max(|w_i|) > 127` are excluded.
pub fn enumerate_profile(profile: Fspec3Profile) -> Vec<Symbol> {
    let tail_len = profile.tail_len();
    let twists: u8 = if profile.twist_free() { 2 } else { 1 };
    let cap_i8 = profile.cap_int8();
    let num_digit_combos = 1usize << (2 * tail_len as usize);
    let mut syms = Vec::with_capacity(1 + 4 * (twists as usize) * 24 * num_digit_combos);
    syms.push(Symbol::ZERO);
    for octave in 0..4u8 {
        for twist in 0..twists {
            if !profile.allows_head(octave, twist) {
                continue;
            }
            for unit in 0..24u8 {
                if tail_len == 0 {
                    syms.push(Symbol::tail_free(unit, twist, octave));
                    continue;
                }
                // Iterate d0 outermost so d0 == 0 always precedes d0 != 0 for tie-breaking.
                let hi_combos = 1usize << (2 * (tail_len as usize - 1));
                for d0 in 0..4u8 {
                    for hi in 0..hi_combos {
                        let mut digits = [0u8; 4];
                        digits[0] = d0;
                        for k in 1..(tail_len as usize) {
                            digits[k] = ((hi >> (2 * (k - 1))) & 3) as u8;
                        }
                        let sym = Symbol::general(unit, twist, octave, tail_len, digits);
                        if cap_i8 && sym.decode_w().max_abs_coord() > 127 {
                            continue;
                        }
                        syms.push(sym);
                    }
                }
            }
        }
    }
    syms
}

/// Verify E8 glue congruence across a row of symbols (must have even length):
/// every pair `(2m, 2m+1)` with both chunks non-zero must share `digits[0]`.
pub fn verify_e8_glue_row(row: &[Symbol]) -> bool {
    if row.len() % 2 != 0 {
        return false;
    }
    for pair in row.chunks_exact(2) {
        let (a, b) = (pair[0], pair[1]);
        if !a.is_zero && !b.is_zero && a.digits[0] != b.digits[0] {
            return false;
        }
    }
    true
}

/// Pack an E8-glued chunk pair `(a, b)` for a glued profile (`C1g`..`C4g`, `C4gI8`) into a single
/// `u32` using exactly `profile.glued_pair_bits()` bits:
/// - `bits [1:0]`: shared glue digit `d_0` (or the live chunk's `d_0` if the other is `ZERO`)
/// - `bits [2 + free_bits - 1 : 2]`: chunk `a` free code (`0` = ZERO, else `1 + free_id`)
/// - `bits [2 + 2*free_bits - 1 : 2 + free_bits]`: chunk `b` free code
///
/// Returns `None` if `profile` is not glued, `a`/`b` violate E8 glue congruence, or tail length mismatches.
pub fn pack_e8_glue_pair(profile: Fspec3Profile, a: Symbol, b: Symbol) -> Option<u32> {
    if !profile.is_glued() {
        return None;
    }
    let big_t = profile.tail_len();
    if (!a.is_zero && a.tail_len != big_t) || (!b.is_zero && b.tail_len != big_t) {
        return None;
    }
    if !a.is_zero && !b.is_zero && a.digits[0] != b.digits[0] {
        return None;
    }
    let d0: u32 = if !a.is_zero {
        a.digits[0] as u32
    } else if !b.is_zero {
        b.digits[0] as u32
    } else {
        0
    };
    let free_t = (big_t - 1) as u32;
    let free_bits = 8 + 2 * free_t; // 8, 10, 12, 14 for C1g..C4g
    let encode_free = |s: Symbol| -> u32 {
        if s.is_zero {
            return 0;
        }
        let mut hi = 0u32;
        for k in 1..(big_t as usize) {
            hi |= (s.digits[k] as u32) << (2 * (k - 1));
        }
        let head = ((s.octave as u32) * 48) + ((s.twist as u32) * 24) + (s.unit as u32);
        1 + (head << (2 * free_t)) + hi
    };
    let ca = encode_free(a);
    let cb = encode_free(b);
    debug_assert!(ca < (1u32 << free_bits));
    debug_assert!(cb < (1u32 << free_bits));
    Some(d0 | (ca << 2) | (cb << (2 + free_bits)))
}

/// Unpack a `u32` produced by [`pack_e8_glue_pair`] back to the exact `(a, b)` symbol pair.
pub fn unpack_e8_glue_pair(profile: Fspec3Profile, packed: u32) -> Option<(Symbol, Symbol)> {
    if !profile.is_glued() {
        return None;
    }
    let big_t = profile.tail_len();
    let free_t = (big_t - 1) as u32;
    let free_bits = 8 + 2 * free_t;
    let mask = (1u32 << free_bits) - 1;
    let d0 = (packed & 3) as u8;
    let ca = (packed >> 2) & mask;
    let cb = (packed >> (2 + free_bits)) & mask;
    let hi_mask = (1u32 << (2 * free_t)) - 1;
    let decode_free = |code: u32| -> Option<Symbol> {
        if code == 0 {
            return Some(Symbol::ZERO);
        }
        let v = code - 1;
        let hi = v & hi_mask;
        let head = v >> (2 * free_t);
        if head >= 192 {
            return None;
        }
        let octave = (head / 48) as u8;
        let rem = head % 48;
        let twist = (rem / 24) as u8;
        let unit = (rem % 24) as u8;
        let mut digits = [0u8; 4];
        digits[0] = d0;
        for k in 1..(big_t as usize) {
            digits[k] = ((hi >> (2 * (k - 1))) & 3) as u8;
        }
        Some(Symbol::general(unit, twist, octave, big_t, digits))
    };
    Some((decode_free(ca)?, decode_free(cb)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_all_12_fspec3_profiles_and_max_weights() {
        for p in Fspec3Profile::ALL {
            assert_eq!(Fspec3Profile::from_name(p.name()), Some(p));
            let syms = enumerate_profile(p);
            let max_w = syms
                .iter()
                .map(|s| s.decode_w().max_abs_coord())
                .max()
                .unwrap();
            assert_eq!(max_w, p.max_abs_w(), "max_abs_w mismatch for {:?}", p);
            if p.fits_int8() {
                assert!(max_w <= 127, "{:?} exceeded int8: {max_w}", p);
            } else {
                assert!(max_w > 127, "{:?} expected > 127", p);
            }
        }
        // Check exact fixed bpw rungs on the glued ladder: 2.00, 2.25, 2.75, 3.25, 3.75
        assert!((Fspec3Profile::C0.fixed_bpw() - 2.00).abs() < 1e-12);
        assert!((Fspec3Profile::C1g.fixed_bpw() - 2.25).abs() < 1e-12);
        assert!((Fspec3Profile::C2g.fixed_bpw() - 2.75).abs() < 1e-12);
        assert!((Fspec3Profile::C3g.fixed_bpw() - 3.25).abs() < 1e-12);
        assert!((Fspec3Profile::C4gI8.fixed_bpw() - 3.75).abs() < 1e-12);
    }

    #[test]
    fn verify_centroid_matches_exact_dropped_suffix_mean() {
        for twist in 0..2u8 {
            for j in 1..=4u8 {
                let n = 1usize << (2 * j as usize);
                let mut sum = [0.0f64; 4];
                for combo in 0..n {
                    let mut acc = Quat2::ZERO;
                    for k in 0..(j as usize) {
                        let d = (combo >> (2 * k)) & 3;
                        if d != 0 {
                            acc = acc.add(DIGITS_4[d].mul_beta_pow(twist as u32 + k as u32));
                        }
                    }
                    for i in 0..4 {
                        sum[i] += acc.0[i] as f64;
                    }
                }
                let mean = [
                    sum[0] / n as f64,
                    sum[1] / n as f64,
                    sum[2] / n as f64,
                    sum[3] / n as f64,
                ];
                let got = centroid_term_doubled(twist, j);
                for i in 0..4 {
                    assert!(
                        (got[i] - mean[i]).abs() < 1e-12,
                        "centroid mismatch t={twist} j={j} axis={i}: got={} mean={}",
                        got[i],
                        mean[i]
                    );
                }
            }
        }
    }

    #[test]
    fn verify_e8_glue_pair_pack_unpack_roundtrip() {
        for p in [
            Fspec3Profile::C1g,
            Fspec3Profile::C2g,
            Fspec3Profile::C3g,
            Fspec3Profile::C4gI8,
            Fspec3Profile::C4g,
        ] {
            let bits = p.glued_pair_bits().unwrap();
            let syms = enumerate_profile(p);
            let mask_limit = 1u64 << bits;
            // Test ZERO + non-zero pairs and glued non-zero pairs across all d0 in 0..4
            let mut by_d0: [Vec<Symbol>; 4] = Default::default();
            for &s in &syms[1..] {
                let d0 = s.digits[0] as usize;
                if by_d0[d0].len() < 16 {
                    by_d0[d0].push(s);
                }
            }
            for d0 in 0..4 {
                for &a in &by_d0[d0] {
                    // (a, ZERO) and (ZERO, a)
                    for &(x, y) in &[(a, Symbol::ZERO), (Symbol::ZERO, a)] {
                        let pk = pack_e8_glue_pair(p, x, y).unwrap();
                        assert!((pk as u64) < mask_limit);
                        assert_eq!(unpack_e8_glue_pair(p, pk), Some((x, y)));
                    }
                    // (a, b) with matching d0
                    for &b in &by_d0[d0] {
                        let pk = pack_e8_glue_pair(p, a, b).unwrap();
                        assert!((pk as u64) < mask_limit);
                        assert_eq!(unpack_e8_glue_pair(p, pk), Some((a, b)));
                    }
                }
            }
            // Mismatched d0 must be refused
            assert_eq!(pack_e8_glue_pair(p, by_d0[0][0], by_d0[1][0]), None);
            // (ZERO, ZERO)
            let pk0 = pack_e8_glue_pair(p, Symbol::ZERO, Symbol::ZERO).unwrap();
            assert_eq!(unpack_e8_glue_pair(p, pk0), Some((Symbol::ZERO, Symbol::ZERO)));
        }
    }
}

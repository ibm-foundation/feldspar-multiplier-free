// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Twindragon symbol representation, packed code-byte formats, and factored general decoding.

use crate::quat::{DIGITS_4, DIGIT_TO_UNIT, MUL_I_POW_PERM, Quat2, UNITS_24};

/// A decoded or canonical Twindragon symbol (4 weights = 1 Hurwitz quaternion).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct Symbol {
    pub is_zero: bool,
    /// Leading unit index in `0..24`.
    pub unit: u8,
    /// Twist `t ∈ {0, 1}`.
    pub twist: u8,
    /// Octave `o ∈ {0, 1, 2, 3}` (scales whole chunk by `2^o`).
    pub octave: u8,
    /// Tail length `T ∈ {0, 1, 2, 3, 4}`.
    pub tail_len: u8,
    /// Tail digits `d_0..d_{T-1}`, each in `0..4`. Unused entries are `0`.
    pub digits: [u8; 4],
}

/// Tail-free (`T = 0`) 1-byte code in `permtf` layout:
/// - bits `[7:6]`: octave `0..3`
/// - bits `[5:0]`: table index `0..47`, or `48` for zero
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct PermTfCode(pub u8);

/// Tail-free (`T = 0`) 1-byte code in `lutsm` (sign-magnitude) layout:
/// - bits `[7:6]`: octave `0..3`
/// - bit  `[5]`:   sign (`0` = positive, `1` = negative)
/// - bits `[4:0]`: magnitude index `0..23`, or `24` for zero
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct LutSmCode(pub u8);

/// One factored term from a general (`T = 0..4`) symbol using the `β^2 = 2i` identity:
/// `2 * <β^m * v, x> = Table48[idx48] << shift_q` (or signed `Table24[mag24]`).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct FactoredTerm {
    /// Table index in `0..48`, or `48` for zero/absent term.
    pub idx48: u8,
    /// Sign-magnitude index in `0..24`, or `24` for zero/absent term.
    pub mag24: u8,
    /// Sign bit (`0` = +, `1` = -).
    pub sign: u8,
    /// Extra power-of-two shift `q = floor(m / 2) ∈ {0, 1, 2}`.
    pub shift_q: u8,
}

/// Full factored representation of any Twindragon symbol (`T = 0..4`) into at most 5 terms,
/// every one of which indexes the **same 48-entry (or 24-entry sign-magnitude) table**.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub struct FactoredSymbol {
    pub octave: u8,
    pub num_terms: u8,
    pub terms: [FactoredTerm; 5],
}

impl Symbol {
    pub const ZERO: Self = Self {
        is_zero: true,
        unit: 0,
        twist: 0,
        octave: 0,
        tail_len: 0,
        digits: [0; 4],
    };

    #[inline]
    pub const fn tail_free(unit: u8, twist: u8, octave: u8) -> Self {
        Self {
            is_zero: false,
            unit,
            twist,
            octave,
            tail_len: 0,
            digits: [0; 4],
        }
    }

    #[inline]
    pub const fn general(
        unit: u8,
        twist: u8,
        octave: u8,
        tail_len: u8,
        digits: [u8; 4],
    ) -> Self {
        Self {
            is_zero: false,
            unit,
            twist,
            octave,
            tail_len,
            digits,
        }
    }

    /// Decode to exact unscaled doubled quaternion `2 * V`.
    #[inline]
    pub const fn decode_v2(self) -> Quat2 {
        if self.is_zero {
            return Quat2::ZERO;
        }
        let t = self.twist as u32;
        let big_t = self.tail_len as u32;
        let mut acc = UNITS_24[self.unit as usize].mul_beta_pow(t + big_t);
        let mut k = 0u32;
        while k < big_t {
            let d = self.digits[k as usize];
            if d != 0 {
                let term = DIGITS_4[d as usize].mul_beta_pow(t + k);
                acc = acc.add(term);
            }
            k += 1;
        }
        acc
    }

    /// Decode to exact doubled integer 4-vector `w = 2 * 2^o * V`.
    #[inline]
    pub const fn decode_w(self) -> Quat2 {
        if self.is_zero {
            Quat2::ZERO
        } else {
            self.decode_v2().shl(self.octave as u32)
        }
    }

    /// Convert a tail-free (`T = 0`) symbol to a 1-byte `PermTfCode`.
    #[inline]
    pub const fn to_permtf(self) -> Option<PermTfCode> {
        if self.is_zero {
            return Some(PermTfCode::ZERO);
        }
        if self.tail_len != 0 {
            return None;
        }
        let idx = self.twist * 24 + self.unit;
        Some(PermTfCode((self.octave << 6) | idx))
    }

    /// Convert a tail-free (`T = 0`) symbol to a 1-byte `LutSmCode`.
    #[inline]
    pub const fn to_lutsm(self) -> Option<LutSmCode> {
        if self.is_zero {
            return Some(LutSmCode::ZERO);
        }
        if self.tail_len != 0 {
            return None;
        }
        let sign = if self.unit >= 12 { 1u8 } else { 0u8 };
        let mag_u = if self.unit >= 12 {
            self.unit - 12
        } else {
            self.unit
        };
        let mag = self.twist * 12 + mag_u;
        Some(LutSmCode((self.octave << 6) | (sign << 5) | mag))
    }

    /// Factor any symbol (`T = 0..4`) into `1 + T` lookups into the shared 48/24-entry table
    /// using the exact identity `β^{2q + p} u = 2^q β^p (i^q u)`.
    #[inline]
    pub const fn factor(self) -> FactoredSymbol {
        let zero_term = FactoredTerm {
            idx48: 48,
            mag24: 24,
            sign: 0,
            shift_q: 0,
        };
        if self.is_zero {
            return FactoredSymbol {
                octave: 0,
                num_terms: 0,
                terms: [zero_term; 5],
            };
        }
        let mut out = FactoredSymbol {
            octave: self.octave,
            num_terms: 1 + self.tail_len,
            terms: [zero_term; 5],
        };
        // Leading unit term at level m = t + T
        out.terms[0] = factor_unit_term(self.unit, self.twist + self.tail_len);
        let mut k = 0usize;
        while k < self.tail_len as usize {
            if let Some(du) = DIGIT_TO_UNIT[self.digits[k] as usize] {
                out.terms[1 + k] = factor_unit_term(du, self.twist + k as u8);
            }
            k += 1;
        }
        out
    }
}

#[inline]
const fn factor_unit_term(unit: u8, level_m: u8) -> FactoredTerm {
    let q = level_m >> 1; // floor(m / 2) in 0..=2
    let p = level_m & 1;  // m mod 2 in 0..=1
    let u_rot = MUL_I_POW_PERM[q as usize][unit as usize];
    let idx48 = p * 24 + u_rot;
    let sign = if u_rot >= 12 { 1u8 } else { 0u8 };
    let mag_u = if u_rot >= 12 { u_rot - 12 } else { u_rot };
    let mag24 = p * 12 + mag_u;
    FactoredTerm {
        idx48,
        mag24,
        sign,
        shift_q: q,
    }
}

impl PermTfCode {
    pub const ZERO: Self = Self(48);

    #[inline]
    pub const fn new(octave: u8, idx48: u8) -> Self {
        Self((octave << 6) | (idx48 & 0x3F))
    }

    #[inline]
    pub const fn octave(self) -> u8 {
        self.0 >> 6
    }

    #[inline]
    pub const fn idx48(self) -> u8 {
        self.0 & 0x3F
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        (self.0 & 0x3F) >= 48
    }

    #[inline]
    pub const fn to_symbol(self) -> Symbol {
        let idx = self.idx48();
        if idx >= 48 {
            return Symbol::ZERO;
        }
        let twist = if idx >= 24 { 1 } else { 0 };
        let unit = if idx >= 24 { idx - 24 } else { idx };
        Symbol::tail_free(unit, twist, self.octave())
    }

    #[inline]
    pub const fn to_lutsm(self) -> LutSmCode {
        let idx = self.idx48();
        if idx >= 48 {
            return LutSmCode::ZERO;
        }
        let twist = if idx >= 24 { 1 } else { 0 };
        let unit = if idx >= 24 { idx - 24 } else { idx };
        let sign = if unit >= 12 { 1 } else { 0 };
        let mag_u = if unit >= 12 { unit - 12 } else { unit };
        LutSmCode((self.octave() << 6) | (sign << 5) | (twist * 12 + mag_u))
    }

    /// Decode directly to 4 signed `i8` weights (since tail-free `|w_i| <= 16`).
    #[inline]
    pub const fn decode_i8(self) -> [i8; 4] {
        let w = self.to_symbol().decode_w().0;
        [w[0] as i8, w[1] as i8, w[2] as i8, w[3] as i8]
    }
}

impl LutSmCode {
    pub const ZERO: Self = Self(24);

    #[inline]
    pub const fn octave(self) -> u8 {
        self.0 >> 6
    }

    #[inline]
    pub const fn sign(self) -> u8 {
        (self.0 >> 5) & 1
    }

    #[inline]
    pub const fn mag24(self) -> u8 {
        self.0 & 0x1F
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.mag24() >= 24
    }

    #[inline]
    pub const fn to_permtf(self) -> PermTfCode {
        let mag = self.mag24();
        if mag >= 24 {
            return PermTfCode::ZERO;
        }
        let twist = if mag >= 12 { 1 } else { 0 };
        let mag_u = if mag >= 12 { mag - 12 } else { mag };
        let unit = self.sign() * 12 + mag_u;
        PermTfCode::new(self.octave(), twist * 24 + unit)
    }

    #[inline]
    pub const fn to_symbol(self) -> Symbol {
        self.to_permtf().to_symbol()
    }
}

/// Precomputed 256-entry decode table mapping every `PermTfCode` byte to `[i8; 4]`.
/// Invalid/zero table indices map to `[0, 0, 0, 0]`.
pub const PERMTF_DECODE_I8: [[i8; 4]; 256] = {
    let mut table = [[0i8; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let code = PermTfCode(b as u8);
        if !code.is_zero() {
            table[b] = code.decode_i8();
        }
        b += 1;
    }
    table
};

/// Precomputed 256-entry decode table mapping every `LutSmCode` byte to `[i8; 4]`.
pub const LUTSM_DECODE_I8: [[i8; 4]; 256] = {
    let mut table = [[0i8; 4]; 256];
    let mut b = 0usize;
    while b < 256 {
        let code = LutSmCode(b as u8);
        if !code.is_zero() {
            table[b] = code.to_permtf().decode_i8();
        }
        b += 1;
    }
    table
};

/// Precomputed 48 base tail-free vectors (doubled: `2 * β^t * u`), indexed by `idx48 ∈ 0..48`.
pub const TAIL_FREE_DIRS_48: [Quat2; 48] = {
    let mut out = [Quat2::ZERO; 48];
    let mut u = 0usize;
    while u < 24 {
        out[u] = UNITS_24[u];
        out[24 + u] = UNITS_24[u].mul_beta();
        u += 1;
    }
    out
};

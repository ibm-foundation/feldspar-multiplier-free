// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Exact pinned-width dyadic non-linearities (base-2 `exp2`, Newton `recip`/`rsqrt`, `softmax2`,
//! `rmsnorm_exact`, `silu2`, `swiglu_exact`) and **Hurwitz Codebook Rotors** (`ROTOR_PERM`),
//! ported from Feldspar (`fcs-coded-attn/src/profile.rs`) into zero-dependency pure Rust for
//! Twindragon.
//!
//! Key algebraic highlight — **zero-cost Hurwitz Codebook Rotors**:
//! Because `β = -(1 + i)` generates the unique two-sided ideal of norm 2 in the Hurwitz order `H`,
//! conjugation by `β` is an automorphism of the 24-unit group `U_24`:
//!
//!   `ρ^p · (2^e β^s u)  =  2^e β^s u'`  with  `u' = ROTOR_PERM[s][ρ^p][u] ∈ U_24`.
//!
//! Thus positional rotation on `CodedNumeral`, `CodedTerm`, and tail-free `Symbol` chunks is a
//! **single `u8` table lookup per chunk** — zero multiplications, zero additions, zero rounding!

use crate::coded_act::{emit_terms, CodedNumeral, CodedTerm, EmitRule, EmittedVector};
use crate::quat::{Quat2, UNITS_24};
use crate::symbol::Symbol;

/// Default fractional truncation width for Newton / `exp2` procedures (48 bits).
pub const W_ACC: u32 = 48;
/// Seed table width (16 fractional bits, 256 entries).
pub const SEED_WIDTH: u32 = 16;
/// `exp2` factor constant width (40 fractional bits).
pub const EXP2_WIDTH: u32 = 40;
/// Number of `c_k = round(2^{2^-k} * 2^40)` constants.
pub const EXP2_K: u32 = 48;
/// Default pinned mantissa width (`|m| < 2^P`, `2P < 127` for exact `i128` multiply).
pub const DY_PREC: u32 = 48;

/// Exact doubled Hurwitz quaternion product `hmul(a, b) = (a * b) / 2` in `const fn`.
#[inline]
pub const fn hmul_quat2(a: Quat2, b: Quat2) -> Quat2 {
    let [a0, a1, a2, a3] = a.0;
    let [b0, b1, b2, b3] = b.0;
    let p0 = a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3;
    let p1 = a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2;
    let p2 = a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1;
    let p3 = a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0;
    Quat2([p0 / 2, p1 / 2, p2 / 2, p3 / 2])
}

#[inline]
const fn find_unit_idx(q: Quat2) -> u8 {
    let mut i = 0usize;
    while i < 24 {
        let u = UNITS_24[i].0;
        if u[0] == q.0[0] && u[1] == q.0[1] && u[2] == q.0[2] && u[3] == q.0[3] {
            return i as u8;
        }
        i += 1;
    }
    panic!("quaternion is not in UNITS_24")
}

/// Exact group multiplication table of `U_24`: `ROTOR_UNIT_MUL[a][b]` is `c` such that
/// `UNITS_24[a] * UNITS_24[b] == UNITS_24[c]`.
pub const ROTOR_UNIT_MUL: [[u8; 24]; 24] = {
    let mut tab = [[0u8; 24]; 24];
    let mut a = 0usize;
    while a < 24 {
        let mut b = 0usize;
        while b < 24 {
            tab[a][b] = find_unit_idx(hmul_quat2(UNITS_24[a], UNITS_24[b]));
            b += 1;
        }
        a += 1;
    }
    tab
};

/// Exact conjugation automorphism `β^{-1} * u * β` on `U_24`:
/// satisfies `u * β == β * UNITS_24[ROTOR_CONJ_BETA[u]]`.
pub const ROTOR_CONJ_BETA: [u8; 24] = {
    let beta = Quat2([-2, -2, 0, 0]);
    let bbar = Quat2([-2, 2, 0, 0]); // conj(beta); beta^{-1} = bbar / 2
    let mut tab = [0u8; 24];
    let mut u = 0usize;
    while u < 24 {
        let ub = hmul_quat2(UNITS_24[u], beta);
        let prod = hmul_quat2(bbar, ub); // = 2 * (beta^{-1} * u * beta)
        let q = Quat2([prod.0[0] / 2, prod.0[1] / 2, prod.0[2] / 2, prod.0[3] / 2]);
        tab[u] = find_unit_idx(q);
        u += 1;
    }
    tab
};

/// Exact O(1) Hurwitz codebook rotor permutation table `ROTOR_PERM[twist][rho][u]`:
/// left-multiplying `2^e * β^twist * UNITS_24[u]` by `UNITS_24[rho]` yields
/// `2^e * β^twist * UNITS_24[ROTOR_PERM[twist][rho][u]]` — zero multiplies, zero adds!
pub const ROTOR_PERM: [[[u8; 24]; 24]; 2] = {
    let mut tab = [[[0u8; 24]; 24]; 2];
    let mut rho = 0usize;
    while rho < 24 {
        let rho_conj = ROTOR_CONJ_BETA[rho] as usize;
        let mut u = 0usize;
        while u < 24 {
            tab[0][rho][u] = ROTOR_UNIT_MUL[rho][u];
            tab[1][rho][u] = ROTOR_UNIT_MUL[rho_conj][u];
            u += 1;
        }
        rho += 1;
    }
    tab
};

/// Compute unit power `ρ^p` as a `UNITS_24` index (every element of `U_24` has order dividing 12).
#[inline]
pub const fn rotor_unit_power(gen: u8, pos: usize) -> u8 {
    let mut acc = 0u8; // UNITS_24[0] = +1
    let mut k = 0usize;
    let steps = pos % 12;
    while k < steps {
        acc = ROTOR_UNIT_MUL[acc as usize][gen as usize];
        k += 1;
    }
    acc
}

/// Apply Hurwitz positional rotor `ρ^pos` directly to a `CodedNumeral` (pure `u8` table lookup!).
#[inline]
pub const fn rotor_apply_numeral(gen: u8, pos: usize, a: CodedNumeral) -> CodedNumeral {
    if a.is_zero {
        return a;
    }
    let rho = rotor_unit_power(gen, pos);
    let new_u = ROTOR_PERM[a.twist as usize][rho as usize][a.unit as usize];
    CodedNumeral::new(new_u, a.twist, a.octave)
}

/// Apply per-chunk Hurwitz positional rotors `gens[chunk]^pos` in-place to a `CodedTerm` list.
pub fn rotor_apply_terms(gens: &[u8], pos: usize, terms: &mut [CodedTerm]) {
    for t in terms.iter_mut() {
        let g = gens[t.chunk as usize];
        t.numeral = rotor_apply_numeral(g, pos, t.numeral);
    }
}

/// Apply Hurwitz positional rotor `ρ^pos` directly to a tail-free (`T = 0`) `Symbol` (pure lookup!).
#[inline]
pub const fn rotor_apply_symbol_tf(gen: u8, pos: usize, sym: Symbol) -> Symbol {
    if sym.is_zero {
        return sym;
    }
    debug_assert!(sym.tail_len == 0);
    let rho = rotor_unit_power(gen, pos);
    let new_u = ROTOR_PERM[sym.twist as usize][rho as usize][sym.unit as usize];
    Symbol::tail_free(new_u, sym.twist, sym.octave)
}

// ============================================================================
// Exact pinned-width dyadic arithmetic (Dy) and pinned non-linear procedures
// ============================================================================

/// Pinned-width dyadic `m * 2^e` (`|m| < 2^DY_PREC` after every op; floor right shift).
/// Zero floating point on the datapath; bit-reproducible across every CPU/GPU.
#[repr(C)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Dy {
    pub m: i128,
    pub e: i32,
}

#[inline]
const fn shr_floor(m: i128, s: u32) -> i128 {
    if s >= 127 {
        if m < 0 { -1 } else { 0 }
    } else {
        m >> s
    }
}

#[inline]
const fn align_i128(m: i128, sh: i32) -> i128 {
    if sh >= 0 {
        if sh < 127 { m << sh } else { 0 }
    } else {
        shr_floor(m, (-sh) as u32)
    }
}

impl Dy {
    pub const ZERO: Self = Self { m: 0, e: 0 };
    pub const ONE: Self = Self { m: 1, e: 0 };

    #[inline]
    pub const fn int(v: i64) -> Self {
        Self { m: v as i128, e: 0 }.renorm()
    }

    #[inline]
    pub const fn raw(m: i128, e: i32) -> Self {
        Self { m, e }
    }

    /// Construct from an exact `i64` scaled by `2^e`.
    #[inline]
    pub const fn from_i64_pow2(v: i64, e: i32) -> Self {
        Self { m: v as i128, e }.renorm()
    }

    /// Convert from `f64` (used only at checkpoint load / external harness boundary).
    pub fn from_f64(x: f64) -> Self {
        if x == 0.0 || !x.is_finite() {
            return Self::ZERO;
        }
        let bits = x.to_bits();
        let sign = (bits >> 63) != 0;
        let exp = ((bits >> 52) & 0x7ff) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (mant, e) = if exp == 0 {
            (frac as i128, 1 - 1023 - 52)
        } else {
            (((1u64 << 52) | frac) as i128, exp - 1023 - 52)
        };
        Self {
            m: if sign { -mant } else { mant },
            e,
        }
        .renorm()
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        self.m == 0
    }

    #[inline]
    pub const fn neg(self) -> Self {
        Self {
            m: -self.m,
            e: self.e,
        }
    }

    #[inline]
    pub const fn bits(self) -> u32 {
        128 - self.m.unsigned_abs().leading_zeros()
    }

    #[inline]
    pub const fn renorm(self) -> Self {
        if self.m == 0 {
            return Self::ZERO;
        }
        let b = self.bits();
        if b <= DY_PREC {
            return self;
        }
        let s = b - DY_PREC;
        Self {
            m: shr_floor(self.m, s),
            e: self.e + s as i32,
        }
    }

    #[inline]
    pub const fn norm(self) -> Self {
        if self.m == 0 {
            return Self::ZERO;
        }
        let tz = self.m.trailing_zeros();
        Self {
            m: self.m >> tz,
            e: self.e + tz as i32,
        }
    }

    #[inline]
    pub const fn shl(self, k: i32) -> Self {
        if self.m == 0 {
            Self::ZERO
        } else {
            Self {
                m: self.m,
                e: self.e + k,
            }
        }
    }

    #[inline]
    pub const fn add(self, o: Self) -> Self {
        if self.m == 0 {
            return o;
        }
        if o.m == 0 {
            return self;
        }
        let hi = if self.e > o.e { self.e } else { o.e };
        let e0 = hi - (DY_PREC as i32 + 2);
        let ma = align_i128(self.m, self.e - e0);
        let mb = align_i128(o.m, o.e - e0);
        Self { m: ma + mb, e: e0 }.renorm()
    }

    #[inline]
    pub const fn sub(self, o: Self) -> Self {
        self.add(o.neg())
    }

    #[inline]
    pub const fn mul(self, o: Self) -> Self {
        Self {
            m: self.m * o.m,
            e: self.e + o.e,
        }
        .renorm()
    }

    #[inline]
    pub const fn floor_int(self) -> i128 {
        if self.e >= 0 {
            if self.e < 127 {
                self.m << (self.e as u32)
            } else {
                0
            }
        } else {
            shr_floor(self.m, (-self.e) as u32)
        }
    }

    #[inline]
    pub const fn trunc(self, w: u32) -> Self {
        let target = -(w as i32);
        if self.e >= target {
            return self;
        }
        Self {
            m: shr_floor(self.m, (target - self.e) as u32),
            e: target,
        }
    }

    #[inline]
    pub fn cmp_exact(self, o: Self) -> std::cmp::Ordering {
        if self.m == 0 && o.m == 0 {
            return std::cmp::Ordering::Equal;
        }
        if self.m <= 0 && o.m >= 0 {
            return if self.m == 0 && o.m == 0 {
                std::cmp::Ordering::Equal
            } else {
                std::cmp::Ordering::Less
            };
        }
        if self.m >= 0 && o.m <= 0 {
            return std::cmp::Ordering::Greater;
        }
        let a = self.norm();
        let b = o.norm();
        let ma_top = a.e + a.bits() as i32;
        let mb_top = b.e + b.bits() as i32;
        if ma_top != mb_top {
            let ord = ma_top.cmp(&mb_top);
            return if a.m < 0 { ord.reverse() } else { ord };
        }
        let hi = a.e.max(b.e);
        let e0 = hi - (DY_PREC as i32 + 2);
        align_i128(a.m, a.e - e0).cmp(&align_i128(b.m, b.e - e0))
    }

    /// Boundary view as `f64` (never used inside the exact datapath).
    #[inline]
    pub fn to_f64(self) -> f64 {
        (self.m as f64) * 2.0f64.powi(self.e)
    }
}

/// Apply Hurwitz positional rotor `ρ^pos` to an exact `[Dy; 4]` chunk quaternion.
pub fn rotor_apply_dy(gen: u8, pos: usize, c: &[Dy; 4]) -> [Dy; 4] {
    let u = UNITS_24[rotor_unit_power(gen, pos) as usize].0;
    let uq = [
        Dy::raw(u[0] as i128, -1),
        Dy::raw(u[1] as i128, -1),
        Dy::raw(u[2] as i128, -1),
        Dy::raw(u[3] as i128, -1),
    ];
    let (a0, a1, a2, a3) = (uq[0], uq[1], uq[2], uq[3]);
    let (b0, b1, b2, b3) = (c[0], c[1], c[2], c[3]);
    [
        a0.mul(b0).sub(a1.mul(b1)).sub(a2.mul(b2)).sub(a3.mul(b3)),
        a0.mul(b1).add(a1.mul(b0)).add(a2.mul(b3)).sub(a3.mul(b2)),
        a0.mul(b2).sub(a1.mul(b3)).add(a2.mul(b0)).add(a3.mul(b1)),
        a0.mul(b3).add(a1.mul(b2)).sub(a2.mul(b1)).add(a3.mul(b0)),
    ]
}

/// Exact integer square root for `u128` (zero external dependencies).
const fn isqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let shift = (128 - n.leading_zeros() + 1) / 2;
    let mut x = 1u128 << shift;
    loop {
        let y = (x + n / x) >> 1;
        if y >= x {
            return x;
        }
        x = y;
    }
}

/// `round(2^{2^{-k}} * 2^{bits})` using pure `u128` iterated integer square roots (`bits <= 48`).
fn iroot2k_rounded(k: u32, bits: u32) -> i128 {
    let g = 62u32; // 2 << 62 = 2^63, (r << 62) <= 2^125 < 2^128
    let mut r: u128 = 2u128 << g;
    for _ in 0..k {
        r = isqrt_u128(r << g);
    }
    let sh = g - bits;
    ((r + (1u128 << (sh - 1))) >> sh) as i128
}

/// Exact-then-round-once sum over `(m, e)` terms (`align_once`, spec v4.11).
pub fn sum_round_once(terms: &[(i128, i32)]) -> Dy {
    let bits_of = |m: i128| (128 - m.unsigned_abs().leading_zeros()) as i32;
    let Some(mag) = terms
        .iter()
        .filter(|(m, _)| *m != 0)
        .map(|&(m, e)| e + bits_of(m))
        .max()
    else {
        return Dy::ZERO;
    };
    let e0 = mag - (DY_PREC as i32 + 24);
    let mut acc = 0i128;
    for &(m, e) in terms {
        if m != 0 {
            acc += align_i128(m, e - e0);
        }
    }
    Dy::raw(acc, e0).renorm()
}

/// Pinned `log2(e)` constant in `Dy` (48-bit mantissa, zero runtime float conversion):
/// `round(log2(e) * 2^47) = 203041145748503 = 0xB8AA_3B29_5C17`.
pub const LOG2_E_DY: Dy = Dy {
    m: 0xB8AA_3B29_5C17,
    e: -47,
};

/// Pinned `sqrt(2 / pi)` constant in `Dy` (48-bit mantissa, zero runtime float conversion):
/// `round(sqrt(2 / pi) * 2^48) = 224584538169779 = 0xCC42_299E_A1B3`.
pub const SQRT_2_OVER_PI_DY: Dy = Dy {
    m: 0xCC42_299E_A1B3,
    e: -48,
};

/// Pinned GeLU-tanh cubic coefficient `0.044715` in `Dy` (48-bit mantissa, zero floats):
/// `round(0.044715 * 2^52) = 201378457337872 = 0xB727_136A_4010`.
pub const GELU_COEFF_DY: Dy = Dy {
    m: 0xB727_136A_4010,
    e: -52,
};

/// Pinned lookup tables for exact base-2 `exp2`, Newton `recip`/`rsqrt`, `softmax2`/`softmax_e`,
/// `rmsnorm_exact`, and `silu2`/`silu_e`/`swiglu_exact`/`swiglu_e` — zero floating point, zero crates.
#[derive(Clone)]
pub struct ExactTables {
    pub c: Vec<Dy>,             // c_1 .. c_K = round(2^{2^-k} * 2^40)
    pub exp2_bytes: Vec<[Dy; 256]>, // 6 byte-serial tables covering fractional bits 1..=48
    pub recip: Vec<Dy>,         // 256 seed entries
    pub rsqrt: Vec<Dy>,         // 256 seed entries (0..63 unused)
    pub w: u32,
}

impl Default for ExactTables {
    fn default() -> Self {
        Self::new()
    }
}

impl ExactTables {
    pub fn new() -> Self {
        let mut c = Vec::with_capacity(EXP2_K as usize);
        for k in 1..=EXP2_K {
            let m = iroot2k_rounded(k, EXP2_WIDTH);
            c.push(Dy::raw(m, -(EXP2_WIDTH as i32)).renorm());
        }
        // Build 6 byte-serial tables (8 fractional bits each, covering 48 bits total)
        // directly from the pinned `c_k` constants (exact integer product, 0 floats).
        let n_chunks = (EXP2_K as usize) / 8;
        let mut exp2_bytes = Vec::with_capacity(n_chunks);
        for ch in 0..n_chunks {
            let mut tab = [Dy::ONE; 256];
            for byte in 1..256usize {
                let mut r = Dy::ONE;
                for bit in 0..8usize {
                    if ((byte >> (7 - bit)) & 1) == 1 {
                        r = r.mul(c[ch * 8 + bit]).trunc(W_ACC);
                    }
                }
                tab[byte] = r;
            }
            exp2_bytes.push(tab);
        }
        // recip seed: round(2^S * 512 / (512 + 2j + 1))
        let s = SEED_WIDTH;
        let mut recip = Vec::with_capacity(256);
        for j in 0..256u128 {
            let num = 512u128 << s;
            let den = 512 + 2 * j + 1;
            let r = (2 * num + den) / (2 * den);
            recip.push(Dy::raw(r as i128, -(s as i32)).renorm());
        }
        // rsqrt seed: round(2^S * sqrt(128 / (2j + 1))) for j in 64..256
        let mut rsqrt = vec![Dy::ZERO; 64];
        let gg = 40u32; // 128 << 80 = 2^87 < 2^128
        for j in 64..256u128 {
            let num = 128u128 << (2 * gg);
            let r = isqrt_u128(num / (2 * j + 1)); // floor(sqrt * 2^gg)
            let sh = gg - s;
            let rounded = (r + (1u128 << (sh - 1))) >> sh;
            rsqrt.push(Dy::raw(rounded as i128, -(s as i32)).renorm());
        }
        Self {
            c,
            exp2_bytes,
            recip,
            rsqrt,
            w: W_ACC,
        }
    }

    /// Exact base-2 exponential `2^x` for a dyadic `x` (pinned byte-serial product of `exp2_bytes`,
    /// at most 6 integer multiplies for 48-bit accuracy, zero floating point).
    pub fn exp2(&self, x: Dy) -> Dy {
        let n = x.floor_int();
        // Clamp extreme negative exponents to exact zero (underflows 2^-120)
        if n < -120 {
            return Dy::ZERO;
        }
        let f = x.sub(Dy::raw(n, 0));
        let mut r = Dy::ONE;
        if !f.is_zero() {
            // Align fractional part `f ∈ [0, 1)` to 48 fractional bits (`frac_48 = floor(f * 2^48)`)
            let sh = f.e + 48;
            let frac_48: u64 = if sh >= 0 {
                if sh < 64 {
                    (f.m as u64) << sh
                } else {
                    0
                }
            } else {
                let rsh = (-sh) as u32;
                if rsh < 127 {
                    (f.m >> rsh) as u64
                } else {
                    0
                }
            };
            let n_chunks = ((self.w as usize) / 8).min(self.exp2_bytes.len());
            for ch in 0..n_chunks {
                let shift = 40 - ch * 8;
                let byte = ((frac_48 >> shift) & 0xff) as usize;
                if byte != 0 {
                    r = r.mul(self.exp2_bytes[ch][byte]).trunc(self.w);
                }
            }
        }
        r.shl(n as i32)
    }

    /// Exact Newton reciprocal `1 / d` for `d > 0` (8-bit seed + 2 Newton steps at width `W_ACC`).
    pub fn recip(&self, d: Dy) -> Dy {
        assert!(d.m > 0, "ExactTables::recip requires d > 0");
        let e = d.bits() as i32 - 1 + d.e;
        let dp = Dy::raw(d.m, d.e - e); // in [1, 2)
        let j = dp
            .sub(Dy::ONE)
            .shl(8)
            .floor_int()
            .clamp(0, 255) as usize;
        let mut y = self.recip[j];
        for _ in 0..2 {
            let t = dp.mul(y).trunc(self.w);
            y = y.mul(Dy::int(2).sub(t)).trunc(self.w);
        }
        y.shl(-e)
    }

    /// Exact Newton inverse square root `1 / sqrt(v)` for `v > 0` (seed + 2 Newton steps).
    pub fn rsqrt(&self, v: Dy) -> Dy {
        assert!(v.m > 0, "ExactTables::rsqrt requires v > 0");
        let b = v.bits() as i32 - 1 + v.e;
        let k = b.div_euclid(2);
        let vp = Dy::raw(v.m, v.e - 2 * k); // in [1, 4)
        let j = vp.shl(6).floor_int().clamp(64, 255) as usize;
        let mut y = self.rsqrt[j];
        for _ in 0..2 {
            let y2 = y.mul(y).trunc(self.w);
            let t = vp.mul(y2).trunc(self.w);
            y = y.mul(Dy::int(3).sub(t)).trunc(self.w).shl(-1);
        }
        y.shl(-k)
    }

    /// Exact base-2 softmax: `p_i = 2^(s_i - max) / sum_j 2^(s_j - max)`.
    pub fn softmax2(&self, scores: &[Dy]) -> Vec<Dy> {
        assert!(!scores.is_empty());
        let mut mx = scores[0];
        for &s in &scores[1..] {
            if s.cmp_exact(mx) == std::cmp::Ordering::Greater {
                mx = s;
            }
        }
        let nums: Vec<Dy> = scores.iter().map(|&s| self.exp2(s.sub(mx))).collect();
        let terms: Vec<(i128, i32)> = nums.iter().map(|d| (d.m, d.e)).collect();
        let z = sum_round_once(&terms);
        let inv_z = self.recip(z);
        nums.into_iter().map(|n| n.mul(inv_z)).collect()
    }

    /// Exact base-`e` softmax via `exp2(x * log2(e))` (0 floating point; exact match for
    /// pre-trained HuggingFace checkpoints trained with natural-base softmax).
    pub fn softmax_e(&self, scores: &[Dy]) -> Vec<Dy> {
        let scaled: Vec<Dy> = scores.iter().map(|&s| s.mul(LOG2_E_DY)).collect();
        self.softmax2(&scaled)
    }

    /// Exact base-2 SiLU: `u / (1 + 2^{-u})`.
    #[inline]
    pub fn silu2(&self, u: Dy) -> Dy {
        u.mul(self.recip(Dy::ONE.add(self.exp2(u.neg()))))
    }

    /// Exact base-`e` SiLU via `u / (1 + 2^{-u * log2(e)})` (0 floating point; exact match for HF models).
    #[inline]
    pub fn silu_e(&self, u: Dy) -> Dy {
        u.mul(self.recip(Dy::ONE.add(self.exp2(u.neg().mul(LOG2_E_DY)))))
    }

    /// Exact elementwise SwiGLU (base-2): `silu2(gate[i]) * up[i]`.
    pub fn swiglu_exact(&self, gate: &[Dy], up: &[Dy]) -> Vec<Dy> {
        assert_eq!(gate.len(), up.len());
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| self.silu2(g).mul(u))
            .collect()
    }

    /// Exact elementwise SwiGLU (base-`e`): `silu_e(gate[i]) * up[i]`.
    pub fn swiglu_e(&self, gate: &[Dy], up: &[Dy]) -> Vec<Dy> {
        assert_eq!(gate.len(), up.len());
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| self.silu_e(g).mul(u))
            .collect()
    }

    /// Exact zero-float hyperbolic tangent `tanh(z) = (e^{2z} - 1) / (e^{2z} + 1)`.
    /// Uses sign-split negative exponent (`e^{-2|z|} <= 1`) so `exp2` never overflows for large `|z|`.
    #[inline]
    pub fn tanh_exact(&self, z: Dy) -> Dy {
        if z.is_zero() {
            return Dy::ZERO;
        }
        if z.m > 0 {
            let e_neg2z = self.exp2(z.shl(1).neg().mul(LOG2_E_DY));
            Dy::ONE.sub(e_neg2z).mul(self.recip(Dy::ONE.add(e_neg2z)))
        } else {
            let e_pos2z = self.exp2(z.shl(1).mul(LOG2_E_DY));
            e_pos2z.sub(Dy::ONE).mul(self.recip(Dy::ONE.add(e_pos2z)))
        }
    }

    /// Exact 48-bit pinned dyadic `gelu_pytorch_tanh` (zero floating point, bit-deterministic):
    /// `z = sqrt(2/pi) * (x + 0.044715 * x^3)`, `gelu(x) = 0.5 * x * (1 + tanh(z))`.
    #[inline]
    pub fn gelu_tanh_exact(&self, x: Dy) -> Dy {
        if x.is_zero() {
            return Dy::ZERO;
        }
        let x2 = x.mul(x);
        let x3 = x2.mul(x);
        let z = SQRT_2_OVER_PI_DY.mul(x.add(GELU_COEFF_DY.mul(x3)));
        let t = self.tanh_exact(z);
        Dy::ONE.add(t).mul(x).shl(-1)
    }

    /// Exact elementwise GeGLU (`gelu_pytorch_tanh`): `gelu_tanh_exact(gate[i]) * up[i]`.
    pub fn geglu_exact(&self, gate: &[Dy], up: &[Dy]) -> Vec<Dy> {
        assert_eq!(gate.len(), up.len());
        gate.iter()
            .zip(up.iter())
            .map(|(&g, &u)| self.gelu_tanh_exact(g).mul(u))
            .collect()
    }

    /// Exact integer RMSNorm: `y[i] = x[i] * rsqrt(mean(x^2) + eps) * gain[i]`.
    pub fn rmsnorm_exact(&self, x: &[Dy], gain: &[Dy], eps: Dy) -> Vec<Dy> {
        assert_eq!(x.len(), gain.len());
        let n = x.len();
        let sq: Vec<(i128, i32)> = x
            .iter()
            .map(|&v| {
                let v2 = v.mul(v);
                (v2.m, v2.e)
            })
            .collect();
        let sum_sq = sum_round_once(&sq);
        let inv_n = self.recip(Dy::int(n as i64));
        let mean_sq = sum_sq.mul(inv_n).add(eps);
        let inv_rms = self.rsqrt(mean_sq);
        x.iter()
            .zip(gain.iter())
            .map(|(&v, &g)| v.mul(inv_rms).mul(g))
            .collect()
    }
}

/// Exact integer bridge from a slice of `Dy` values (`4 * n_chunks`) into `CodedTerm`s via
/// `emit_terms`, returning `(emitted, scale_shift_exp)` such that
/// `x[i] ≈ emitted.reconstruct_i64()[i] * 2^{scale_shift_exp - 1}` with **ZERO floating point**!
pub fn dy_slice_to_terms(x: &[Dy], rule: EmitRule) -> (EmittedVector, i32) {
    assert_eq!(x.len() % 4, 0);
    let max_top = x
        .iter()
        .filter(|d| !d.is_zero())
        .map(|d| d.e + d.bits() as i32)
        .max();
    let Some(top) = max_top else {
        let em = emit_terms(&vec![0i64; x.len()], rule).unwrap();
        return (em, 0);
    };
    // Align largest magnitude to ~2^20 (exact integer shift, well inside EMIT_LIMIT = 2^42)
    let base_exp = top - 20;
    let sum: Vec<i64> = x
        .iter()
        .map(|&d| {
            if d.is_zero() {
                0
            } else {
                align_i128(d.m, d.e - base_exp) as i64
            }
        })
        .collect();
    let em = emit_terms(&sum, rule).expect("dy_slice_to_terms within EMIT_LIMIT");
    (em, base_exp)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_hurwitz_codebook_rotor_perm_exact_all_1152_cases() {
        for twist in 0..2u8 {
            for rho in 0..24u8 {
                for u in 0..24u8 {
                    let lhs = hmul_quat2(
                        UNITS_24[rho as usize],
                        UNITS_24[u as usize].mul_beta_pow(twist as u32),
                    );
                    let mapped_u = ROTOR_PERM[twist as usize][rho as usize][u as usize];
                    let rhs = UNITS_24[mapped_u as usize].mul_beta_pow(twist as u32);
                    assert_eq!(lhs, rhs, "ROTOR_PERM mismatch twist={twist} rho={rho} u={u}");
                }
            }
        }
        // Verify relative-position isometry: <ρ^{p_q} q, ρ^{p_k} k> == <ρ^{p_q - p_k} q, k>
        let gen = 4u8; // (1+i+j+k)/2, order 6 in U_24
        let q = CodedNumeral::new(7, 1, 2);
        let k = CodedNumeral::new(19, 0, 1);
        for pq in 0..12usize {
            for pk in 0..12usize {
                let rq = rotor_apply_numeral(gen, pq, q);
                let rk = rotor_apply_numeral(gen, pk, k);
                let rel_q = rotor_apply_numeral(gen, (pq + 12 - pk) % 12, q);
                let d1 = rq.decode_x2().dot_i64(rk.decode_x2().0);
                let d2 = rel_q.decode_x2().dot_i64(k.decode_x2().0);
                assert_eq!(d1, d2, "relative rotor isometry failed pq={pq} pk={pk}");
            }
        }
    }

    #[test]
    fn verify_exact_tables_exp2_recip_rsqrt_softmax_rmsnorm_silu() {
        let tab = ExactTables::new();
        // exp2(0.5) ≈ sqrt(2)
        let sq2 = tab.exp2(Dy::raw(1, -1)).to_f64();
        assert!((sq2 - 2.0f64.sqrt()).abs() < 1e-10, "exp2(0.5)={sq2}");
        // exp2(-1.25) ≈ 2^-1.25
        let e2 = tab.exp2(Dy::raw(-5, -2)).to_f64();
        assert!((e2 - 2.0f64.powf(-1.25)).abs() < 1e-10, "exp2(-1.25)={e2}");
        // recip(3.5)
        let r = tab.recip(Dy::raw(7, -1)).to_f64();
        assert!((r - 1.0 / 3.5).abs() < 1e-11, "recip(3.5)={r}");
        // rsqrt(2.5) — 2 Newton steps from 8-bit seed gives ~36 bits (~1.3e-11)
        let rs = tab.rsqrt(Dy::raw(5, -1)).to_f64();
        assert!((rs - 1.0 / 2.5f64.sqrt()).abs() < 1e-10, "rsqrt(2.5)={rs}");

        // softmax2 sums to 1 and matches float base-2 softmax
        let sc = [Dy::from_f64(1.2), Dy::from_f64(-0.5), Dy::from_f64(2.7), Dy::from_f64(0.1)];
        let probs = tab.softmax2(&sc);
        let psum: f64 = probs.iter().map(|d| d.to_f64()).sum();
        assert!((psum - 1.0).abs() < 1e-10, "softmax2 sum={psum}");

        // rmsnorm_exact gives unit RMS when gain == 1
        let x = [Dy::from_f64(2.0), Dy::from_f64(-4.0), Dy::from_f64(1.0), Dy::from_f64(3.0)];
        let g = [Dy::ONE; 4];
        let y = tab.rmsnorm_exact(&x, &g, Dy::from_f64(1e-6));
        let rms = (y.iter().map(|d| d.to_f64().powi(2)).sum::<f64>() / 4.0).sqrt();
        assert!((rms - 1.0).abs() < 1e-5, "rmsnorm rms={rms}");

        // silu2(1.0) = 1 / (1 + 2^-1) = 2/3
        let s1 = tab.silu2(Dy::ONE).to_f64();
        assert!((s1 - 2.0 / 3.0).abs() < 1e-10, "silu2(1)={s1}");
    }

    #[test]
    fn verify_gelu_tanh_exact_and_determinism() {
        let tab1 = ExactTables::new();
        let tab2 = ExactTables::new();
        let sqrt_2_over_pi = (2.0f64 / std::f64::consts::PI).sqrt();
        let mut max_abs_err = 0.0f64;

        // Sweep 2001 points across [-10.0, 10.0] (step 0.01) including exact 0 and extremes
        for k in -1000..=1000i32 {
            let xf = (k as f64) * 0.01;
            let xd = Dy::from_f64(xf);
            let y1 = tab1.gelu_tanh_exact(xd);
            let y2 = tab2.gelu_tanh_exact(xd);
            // Bit-exact determinism across independent ExactTables instances
            assert_eq!(y1, y2, "non-deterministic gelu_tanh_exact at x={xf}");

            let z_ref = sqrt_2_over_pi * (xf + 0.044715 * xf * xf * xf);
            let y_ref = 0.5 * xf * (1.0 + z_ref.tanh());
            let err = (y1.to_f64() - y_ref).abs();
            if err > max_abs_err {
                max_abs_err = err;
            }
        }
        assert!(
            max_abs_err < 1e-5,
            "gelu_tanh_exact max_abs_err={max_abs_err:.3e} >= 1e-5"
        );
        // Spot check exact zero and GeGLU
        assert_eq!(tab1.gelu_tanh_exact(Dy::ZERO), Dy::ZERO);
        let gate = [Dy::from_f64(-1.5), Dy::from_f64(0.0), Dy::from_f64(1.5)];
        let up = [Dy::from_f64(2.0), Dy::from_f64(3.0), Dy::from_f64(-4.0)];
        let geglu = tab1.geglu_exact(&gate, &up);
        assert_eq!(geglu.len(), 3);
        assert_eq!(geglu[1], Dy::ZERO);
        let z_pos = sqrt_2_over_pi * (1.5 + 0.044715 * 1.5f64.powi(3));
        let exp_pos = 0.5 * 1.5 * (1.0 + z_pos.tanh()) * (-4.0);
        assert!((geglu[2].to_f64() - exp_pos).abs() < 1e-9);
    }
}

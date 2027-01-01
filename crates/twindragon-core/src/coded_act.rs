// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! In-codebook activations, exact multiplier-free carry emitter, and static `48 x 64`
//! Code × Code lookup tables (`CdpTable`), ported from `feldspar-refresh` into `twindragon-core`'s
//! native `UNITS_24` / `Symbol` representation.
//!
//! Together with `twindragon_kernels::coded_kernels`, this closes the entire transformer loop
//! strictly in-codebook with zero multiplications:
//! - Activations: `CodedNumeral` (`2^e * beta^s * u`, 48 directions × 16 octaves) and multi-term
//!   lists `CodedTerm` (arbitrary precision, ~8 dB per term).
//! - Emitter: `emit_terms` / `emit_terms_carry` converts exact `i64` layer sums back into
//!   `CodedTerm` lists using only ladder additions, `abs`, `clz`, and shifts, returning an exact
//!   remainder so `2 * sum + carry == (1 << exp) * terms + remainder` bit-for-bit.
//! - Code × Code table: `CdpTable` holds the fixed `48 × 64` signed-byte inner products
//!   `<2 * V(t, u, d), 2 * beta^s * u'>` at octave 0 for every weight tail length `T ∈ 0..=4`.

use crate::htwist::HTwistSymbol;
use crate::polytope::F24_LUT;
use crate::quat::{Quat2, UNITS_24};
use crate::symbol::Symbol;

/// Number of activation octaves supported by `CodedNumeral` (`0..16`).
pub const CODED_NUM_OCTAVES: usize = 16;
/// Table row index of `CodedNumeral::ZERO` (`0..48` are live directions, `48` is zero).
pub const CDP_ZERO_ROW: usize = 48;
/// Total rows in `CdpTable` (`48` live directions + `1` zero row).
pub const CDP_ROWS: usize = 49;
/// First odd-digit slot in Table A (`48..56`).
pub const CDP_ODD: usize = 48;
/// First digits-(2,3) slot in Table B (`32..64`).
pub const CDP_PAIR23: usize = 32;
/// Columns per cache-resident tile in Code × Code execution.
pub const CDP_TILE: usize = 256;

const EMIT_LIMIT: i64 = 1i64 << 42;

/// A coded activation chunk: a tail-free Hurwitz numeral with a 4-bit octave (`0..16`),
/// standing for the exact doubled integer 4-vector `X = 2 * 2^octave * beta^twist * UNITS_24[unit]`
/// (or zero).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct CodedNumeral {
    pub is_zero: bool,
    /// Octave `e ∈ 0..16`.
    pub octave: u8,
    /// Twist `s ∈ 0..2`.
    pub twist: u8,
    /// Unit index `u ∈ 0..24` into `twindragon_core::UNITS_24`.
    pub unit: u8,
}

impl CodedNumeral {
    pub const ZERO: Self = Self {
        is_zero: true,
        octave: 0,
        twist: 0,
        unit: 0,
    };

    #[inline]
    pub const fn new(unit: u8, twist: u8, octave: u8) -> Self {
        Self {
            is_zero: false,
            octave,
            twist,
            unit,
        }
    }

    /// Convert a tail-free (`T = 0`) weight/key `Symbol` into a `CodedNumeral`.
    #[inline]
    pub const fn from_symbol(sym: Symbol) -> Option<Self> {
        if sym.is_zero {
            return Some(Self::ZERO);
        }
        if sym.tail_len != 0 {
            return None;
        }
        Some(Self::new(sym.unit, sym.twist, sym.octave))
    }

    /// Convert back to a tail-free `Symbol` if `octave < 4`.
    #[inline]
    pub const fn to_symbol(self) -> Option<Symbol> {
        if self.is_zero {
            return Some(Symbol::ZERO);
        }
        if self.octave >= 4 {
            return None;
        }
        Some(Symbol::tail_free(self.unit, self.twist, self.octave))
    }

    /// Convert a `Td-24` (`F24_LUT`) 6-bit index (`0..64`) into its exact `CodedNumeral`
    /// representing `2 * F24_LUT[idx]` (`octave ∈ {0, 1}`):
    /// - `F24_LUT[24..32, 56..64]` (`(β h)/2`): `twist = 1, octave = 0`
    /// - `F24_LUT[0..12, 32..44]` (`U_24`): `twist = 0, octave = 1`
    /// - `F24_LUT[12..24, 44..56]` (`β U_24`): `twist = 1, octave = 1`
    /// Thus `num.decode_x2().0 == [2*v[0], 2*v[1], 2*v[2], 2*v[3]]` for all 64 `Td-24` entries!
    pub fn from_f24_index(idx: u8) -> Self {
        let v = F24_LUT[(idx & 63) as usize];
        let q = Quat2([
            (v[0] as i32) * 2,
            (v[1] as i32) * 2,
            (v[2] as i32) * 2,
            (v[3] as i32) * 2,
        ]);
        if q.0 == [0, 0, 0, 0] {
            return Self::ZERO;
        }
        for octave in 0..2u8 {
            for twist in 0..2u8 {
                for unit in 0..24u8 {
                    let cand = UNITS_24[unit as usize]
                        .mul_beta_pow(twist as u32)
                        .shl(octave as u32);
                    if cand == q {
                        return Self::new(unit, twist, octave);
                    }
                }
            }
        }
        unreachable!("2 * F24_LUT[{idx}] = {:?} not in 2^o * beta^t * U_24", q.0)
    }

    /// Table row index in `CdpTable`: `0..48` for live directions, `48` (`CDP_ZERO_ROW`) for zero.
    #[inline]
    pub const fn table_row(self) -> usize {
        if self.is_zero {
            CDP_ZERO_ROW
        } else {
            (self.twist as usize) * 24 + (self.unit as usize)
        }
    }

    /// Exact doubled integer 4-vector `X = 2 * 2^octave * beta^twist * u`.
    #[inline]
    pub const fn decode_x2(self) -> Quat2 {
        if self.is_zero {
            return Quat2::ZERO;
        }
        UNITS_24[self.unit as usize]
            .mul_beta_pow(self.twist as u32)
            .shl(self.octave as u32)
    }

    /// Validate fields are within legal ranges (`octave < 16`, `twist < 2`, `unit < 24`).
    #[inline]
    pub const fn is_valid(self) -> bool {
        self.is_zero || (self.octave < CODED_NUM_OCTAVES as u8 && self.twist < 2 && self.unit < 24)
    }
}

/// One term of a multi-term coded vector: chunk `chunk` receives `numeral`.
/// A coded vector is a list of terms in non-decreasing `chunk` order; multiple terms on the same
/// chunk add, giving ~8 dB of extra precision per term.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct CodedTerm {
    pub chunk: u32,
    pub numeral: CodedNumeral,
}

/// Materialize a list of `CodedTerm`s into its exact integer 4-vector sum (`4 * n_chunks` entries).
pub fn terms_to_vector(terms: &[CodedTerm], n_chunks: usize) -> Vec<i32> {
    let mut x = vec![0i32; n_chunks * 4];
    for t in terms {
        if t.numeral.is_zero {
            continue;
        }
        let c = t.chunk as usize;
        assert!(c < n_chunks, "CodedTerm chunk {c} out of bounds {n_chunks}");
        let v = t.numeral.decode_x2().0;
        for k in 0..4 {
            x[4 * c + k] += v[k];
        }
    }
    x
}

/// Stopping rule for the exact carry emitter (`emit_terms` / `emit_terms_carry`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct EmitRule {
    /// Maximum terms emitted per 4-element chunk (typically `1..=4`; ~8 dB per term).
    pub max_terms: usize,
    /// Dynamic range window in octaves (`1..=16`): only terms within `window` octaves of the
    /// vector's largest term are emitted.
    pub window: u32,
}

impl Default for EmitRule {
    fn default() -> Self {
        Self {
            max_terms: 2,
            window: 16,
        }
    }
}

/// Output of `emit_terms` / `emit_terms_carry`:
/// satisfies `2 * sum[i] + carry[i] == (1 << exponent) * terms_vec[i] + remainder[i]` bit-for-bit.
#[derive(Clone, Debug)]
pub struct EmittedVector {
    pub n_chunks: usize,
    pub terms: Vec<CodedTerm>,
    pub exponent: i32,
    pub remainder: Vec<i64>,
}

impl EmittedVector {
    /// Reconstruct the exact integer vector `(1 << exponent) * terms_vec` (length `4 * n_chunks`).
    pub fn reconstruct_i64(&self) -> Vec<i64> {
        let mut out = vec![0i64; self.n_chunks * 4];
        for t in &self.terms {
            if t.numeral.is_zero {
                continue;
            }
            let c = t.chunk as usize;
            let v = t.numeral.decode_x2().0;
            for k in 0..4 {
                out[4 * c + k] += (v[k] as i64) << (self.exponent as u32);
            }
        }
        out
    }
}

/// Map a 4-component sign pattern (`neg_mask`: bit `3-j` set means coordinate `j < 0`) into
/// `twindragon_core::UNITS_24`'s half-integer indices (`4..12` for `+1` first coord, `16..24` for `-1`).
#[inline]
const fn half_unit_from_neg_mask(neg_mask: u8) -> u8 {
    // neg_mask bits: b3 = (y0<0), b2 = (y1<0), b1 = (y2<0), b0 = (y3<0)
    if (neg_mask & 8) == 0 {
        4 + (neg_mask & 7)
    } else {
        // Negate all 4 signs: flip lower 3 bits and add 12
        16 + ((!neg_mask) & 7)
    }
}

/// Best direction in `UNITS_24` for one ladder level `y`: returns `(projection > 0, unit_idx)`.
/// Zero multiplications: only `abs`, additions, and comparisons.
#[inline]
fn best_of_level(y: [i64; 4]) -> (i64, u8) {
    let mut axis = 0i64;
    let mut half = 0i64;
    let mut au = 0u8;
    let mut neg_mask = 0u8;
    for j in 0..4 {
        let m = y[j].abs();
        half += m;
        if y[j] < 0 {
            neg_mask |= 8u8 >> j;
        }
        let m2 = m + m;
        if m2 > axis {
            axis = m2;
            au = if y[j] < 0 { 12 + j as u8 } else { j as u8 };
        }
    }
    if axis >= half {
        (axis, au)
    } else {
        (half, half_unit_from_neg_mask(neg_mask))
    }
}

/// Smallest `e >= 0` such that `(c3 << e) >= p` for `p > 0`.
#[inline]
const fn octave_for(p: u64, c3: u64) -> u32 {
    if p <= c3 {
        return 0;
    }
    let e = c3.leading_zeros() - p.leading_zeros();
    if (c3 << e) < p {
        e + 1
    } else {
        e
    }
}

/// Single step of the exact multiplier-free emitter: finds the tail-free Hurwitz numeral
/// `2^e * beta^twist * u` minimizing `||R - atom||_2^2` over all 48 directions and all `e >= 0`.
/// Returns `None` if zero is already as close as any nonzero numeral.
pub fn emit_nearest(r: [i64; 4]) -> Option<(CodedNumeral, u32, [i64; 4])> {
    // One conjugate-beta ladder step: conj(beta) * R = (-1 + i) * R
    let y1 = [-(r[0] + r[1]), r[0] - r[1], -(r[2] + r[3]), r[2] - r[3]];
    let mut found = false;
    let mut best_gain = 0i128;
    let mut best_e = 0u32;
    let mut best_t = 0u8;
    let mut best_u = 0u8;

    for t in 0..2u8 {
        let (p, u) = best_of_level(if t == 1 { y1 } else { r });
        if p <= 0 {
            continue;
        }
        let c: u64 = if t == 1 { 4 } else { 2 }; // |d|^2 / 2
        let e = octave_for(p as u64, 3 * c);
        // gain = |R|^2 - |R - g*d|^2 = 2*g*(p - c*g)
        let gain = ((p as i128) - ((c as i128) << e)) << (e + 1);
        if gain <= 0 {
            continue;
        }
        if !found || gain > best_gain || (gain == best_gain && e < best_e) {
            found = true;
            best_gain = gain;
            best_e = e;
            best_t = t;
            best_u = u;
        }
    }
    if !found {
        return None;
    }
    let d = UNITS_24[best_u as usize].mul_beta_pow(best_t as u32).0;
    let atom = [
        (d[0] as i64) << best_e,
        (d[1] as i64) << best_e,
        (d[2] as i64) << best_e,
        (d[3] as i64) << best_e,
    ];
    Some((CodedNumeral::new(best_u, best_t, 0), best_e, atom))
}

/// Emit exact `i64` layer sums (`4 * n_chunks`) as a list of `CodedTerm`s with exact remainder.
pub fn emit_terms(sum: &[i64], rule: EmitRule) -> Result<EmittedVector, &'static str> {
    emit_terms_carry(sum, None, rule)
}

/// Emit `2 * sum + carry` as a list of `CodedTerm`s plus an exact remainder, satisfying:
/// `2 * sum[i] + carry[i] == (1 << exponent) * terms_vec[i] + remainder[i]` bit-for-bit.
pub fn emit_terms_carry(
    sum: &[i64],
    carry: Option<&[i64]>,
    rule: EmitRule,
) -> Result<EmittedVector, &'static str> {
    if sum.len() % 4 != 0 {
        return Err("emit_terms_carry: sum length must be a multiple of 4");
    }
    if rule.window < 1 || rule.window > CODED_NUM_OCTAVES as u32 {
        return Err("emit_terms_carry: window must be in 1..=16");
    }
    let n_chunks = sum.len() / 4;
    for &v in sum {
        if v <= -EMIT_LIMIT || v >= EMIT_LIMIT {
            return Err("emit_terms_carry: sum out of EMIT_LIMIT range");
        }
    }
    if let Some(cy) = carry {
        if cy.len() != sum.len() {
            return Err("emit_terms_carry: carry length mismatch");
        }
        for c in 0..n_chunks {
            let q = &cy[4 * c..4 * c + 4];
            if (((q[0] ^ q[1]) | (q[0] ^ q[2]) | (q[0] ^ q[3])) & 1) != 0 {
                return Err("emit_terms_carry: carry is not a Hurwitz lattice point");
            }
            for &v in q {
                if v <= -EMIT_LIMIT || v >= EMIT_LIMIT {
                    return Err("emit_terms_carry: carry out of EMIT_LIMIT range");
                }
            }
        }
    }

    let make_target = |c: usize| -> [i64; 4] {
        let mut y = [0i64; 4];
        for k in 0..4 {
            let i = 4 * c + k;
            y[k] = sum[i] + sum[i] + carry.map_or(0, |cy| cy[i]);
        }
        y
    };

    let mut top = -1i32;
    for c in 0..n_chunks {
        let y = make_target(c);
        if let Some((_, e, _)) = emit_nearest(y) {
            if (e as i32) > top {
                top = e as i32;
            }
        }
    }
    let ex = if top > (CODED_NUM_OCTAVES as i32 - 1) {
        top - (CODED_NUM_OCTAVES as i32 - 1)
    } else {
        0
    };
    let floor_octave = (top - rule.window as i32 + 1).max(ex);

    let mut terms = Vec::with_capacity(n_chunks * rule.max_terms.min(4));
    let mut remainder = vec![0i64; sum.len()];
    for c in 0..n_chunks {
        let mut r = make_target(c);
        for _ in 0..rule.max_terms {
            let Some((mut a, e, atom)) = emit_nearest(r) else {
                break;
            };
            if (e as i32) < floor_octave {
                break;
            }
            a.octave = ((e as i32) - ex) as u8;
            terms.push(CodedTerm {
                chunk: c as u32,
                numeral: a,
            });
            for k in 0..4 {
                r[k] -= atom[k];
            }
        }
        remainder[4 * c..4 * c + 4].copy_from_slice(&r);
    }

    Ok(EmittedVector {
        n_chunks,
        terms,
        exponent: ex,
        remainder,
    })
}

/// Convenience helper: quantize a floating-point activation vector `x` (`4 * n_chunks`) into
/// `CodedTerm`s via `emit_terms`, returning `(emitted, scale)` such that
/// `emitted.reconstruct_i64()[i] as f64 * (0.5 * scale) ≈ x[i]`.
pub fn emit_f64_to_terms(x: &[f64], rule: EmitRule) -> (EmittedVector, f64) {
    assert_eq!(x.len() % 4, 0);
    let max_abs = x.iter().map(|v| v.abs()).fold(0.0f64, f64::max);
    if max_abs < 1e-30 {
        let emitted = emit_terms(&vec![0i64; x.len()], rule).unwrap();
        return (emitted, 1.0);
    }
    // Scale so max_abs maps to 2^20 (ample integer headroom well below EMIT_LIMIT = 2^42)
    let scale = max_abs / ((1u64 << 20) as f64);
    let inv = 1.0 / scale;
    let sum: Vec<i64> = x.iter().map(|&v| (v * inv).round() as i64).collect();
    let emitted = emit_terms(&sum, rule).expect("emit_f64_to_terms within range");
    (emitted, scale)
}

/// Number of code bytes per chunk for weight tail length `T ∈ 0..=4`.
#[inline]
pub const fn cdp_fields(tail_len: u8) -> usize {
    match tail_len {
        0 => 1,
        1 | 2 => 2,
        3 | 4 => 3,
        _ => panic!("tail_len must be in 0..=4"),
    }
}

/// Which field (`1` or `2`) makes up Part 1 of a two-part NEON accumulation, or `0` if single-part.
#[inline]
pub const fn cdp_part1_field(tail_len: u8) -> usize {
    match tail_len {
        3 => 2,
        4 => 1,
        _ => 0,
    }
}

/// Static `48 × 64` signed-byte Code × Code inner-product table for a fixed weight tail length
/// `T ∈ 0..=4` (exact port of `cdp_table` in `feldspar-refresh/src/coded_permute.h`).
///
/// Row `0..48` = activation code `twist * 24 + unit`; Row `48` = `ZERO` (all 0).
/// Column indices:
/// - Table A (`0..48`): unit term `twist * 24 + unit`
/// - Table A (`48..56`): `T` odd, odd digit `d_{T-1}` at `48 + twist * 4 + d`
/// - Table B (`0..32`): `T >= 2`, digit pair `(d_0, d_1)` at `twist * 16 + d_1 * 4 + d_0`
/// - Table B (`32..64`): `T == 4`, digit pair `(d_2, d_3)` at `32 + twist * 16 + d_3 * 4 + d_2`
#[derive(Clone)]
pub struct CdpTable {
    pub a: [[i8; 64]; CDP_ROWS],
    pub b: [[i8; 64]; CDP_ROWS],
    /// Scaled-down tables for byte-lane octave shifting (`vshlq_s8` on NEON).
    pub an: [[i8; 64]; CDP_ROWS],
    pub bn: [[i8; 64]; CDP_ROWS],
    /// Extra shift on Part 0 (`1` for `T = 4`, `0` otherwise).
    pub part0_shift: u8,
    pub tail_len: u8,
    pub fields: usize,
    /// Maximum chunks per 16-bit lane run before widening to `i32`.
    pub drain: usize,
    /// Worst-case magnitude of one chunk's contribution (at weight octave 3).
    pub chunk_bound: u32,
    /// Maximum chunks in a single octave group before 32-bit overflow.
    pub max_chunks: u32,
}

impl CdpTable {
    /// Build and self-verify the static `48 × 64` table for weight tail length `tail_len ∈ 0..=4`.
    pub fn build(tail_len: u8) -> Self {
        assert!(tail_len <= 4, "tail_len must be in 0..=4");
        let fields = cdp_fields(tail_len);
        let mut a = [[0i8; 64]; CDP_ROWS];
        let mut b = [[0i8; 64]; CDP_ROWS];
        let mut an = [[0i8; 64]; CDP_ROWS];
        let mut bn = [[0i8; 64]; CDP_ROWS];

        // Log2 divisors per field: [0=unit, 1=odd_digit, 2=d01, 3=d23]
        const DOWN: [[u32; 4]; 5] = [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [2, 1, 1, 2],
        ];
        // Part assignment per field (0 or 1) so each part stays <= 127 after `<< 3` in i8 lanes
        const PART: [[usize; 4]; 5] = [
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1, 0],
        ];

        let mut largest = 0i64;
        for row in 0..48usize {
            let num = CodedNumeral::new((row % 24) as u8, (row / 24) as u8, 0);
            let x2 = num.decode_x2().0;
            for t in 0..2u8 {
                let mut entries: Vec<(usize, i64)> = Vec::with_capacity(96);
                let base_sym = Symbol::general(0, t, 0, tail_len, [0; 4]);
                let base_dot = base_sym.decode_w().dot_i64(x2);

                // Unit term (slots 0..48 in Table A)
                for u in 0..24u8 {
                    let s = Symbol::general(u, t, 0, tail_len, [0; 4]);
                    let val = s.decode_w().dot_i64(x2);
                    entries.push(((t as usize) * 24 + (u as usize), val));
                }
                // Odd trailing digit d_{T-1} (slots 48..56 in Table A)
                if tail_len & 1 == 1 {
                    for d in 0..4u8 {
                        let mut dig = [0u8; 4];
                        dig[(tail_len - 1) as usize] = d;
                        let s = Symbol::general(0, t, 0, tail_len, dig);
                        let val = s.decode_w().dot_i64(x2) - base_dot;
                        entries.push((CDP_ODD + (t as usize) * 4 + (d as usize), val));
                    }
                }
                // Digit pairs (d_0, d_1) and (d_2, d_3) in Table B (encoded as slot 64..128)
                for pair in 0..(tail_len as usize / 2) {
                    for dd in 0..16usize {
                        let mut dig = [0u8; 4];
                        dig[2 * pair] = (dd & 3) as u8;
                        dig[2 * pair + 1] = (dd >> 2) as u8;
                        let s = Symbol::general(0, t, 0, tail_len, dig);
                        let val = s.decode_w().dot_i64(x2) - base_dot;
                        let slot = 64 + pair * CDP_PAIR23 + (t as usize) * 16 + dd;
                        entries.push((slot, val));
                    }
                }

                let mut field_max = [0i64; 4];
                for (slot, val) in entries {
                    assert!(
                        (-127..=127).contains(&val),
                        "CdpTable T={tail_len} entry {val} overflows i8"
                    );
                    let mag = val.abs();
                    if mag > largest {
                        largest = mag;
                    }
                    let f = if slot < CDP_ODD {
                        0
                    } else if slot < 64 {
                        1
                    } else if slot < 64 + CDP_PAIR23 {
                        2
                    } else {
                        3
                    };
                    let sh = DOWN[tail_len as usize][f];
                    assert_eq!(
                        mag & ((1 << sh) - 1),
                        0,
                        "CdpTable T={tail_len} entry {val} not divisible by 2^{sh}"
                    );
                    let scaled = val >> sh;
                    if (mag >> sh) > field_max[f] {
                        field_max[f] = mag >> sh;
                    }
                    if slot < 64 {
                        a[row][slot] = val as i8;
                        an[row][slot] = scaled as i8;
                    } else {
                        b[row][slot - 64] = val as i8;
                        bn[row][slot - 64] = scaled as i8;
                    }
                }
                let mut part_sum = [0i64; 2];
                for f in 0..4 {
                    part_sum[PART[tail_len as usize][f]] += field_max[f];
                }
                assert!(
                    (part_sum[0] << 3) <= 127 && (part_sum[1] << 3) <= 127,
                    "CdpTable T={tail_len} byte-lane shift overflow: {part_sum:?}"
                );
            }
        }

        let part0_shift = if tail_len == 4 { 1 } else { 0 };
        let chunk_bound = ((fields as u64) * (largest as u64) << 3).max(1) as u32;
        let drain = (32767u32 / chunk_bound) as usize;
        let max_chunks = 0x7fff_ffffu32 / chunk_bound;
        assert!(drain >= 1);

        Self {
            a,
            b,
            an,
            bn,
            part0_shift,
            tail_len,
            fields,
            drain,
            chunk_bound,
            max_chunks,
        }
    }

    /// Evaluate exact `<sym.decode_w(), num.decode_x2()>` directly from the `CdpTable`
    /// (zero multiplications — useful as an algebraic sanity check).
    #[inline]
    pub fn dot_code(&self, sym: Symbol, num: CodedNumeral) -> i64 {
        if sym.is_zero || num.is_zero {
            return 0;
        }
        debug_assert_eq!(sym.tail_len, self.tail_len);
        let row = num.table_row();
        let t = sym.twist as usize;
        let mut s = self.a[row][t * 24 + sym.unit as usize] as i64;
        if self.tail_len >= 2 {
            let d01 = (sym.digits[0] as usize) | ((sym.digits[1] as usize) << 2);
            s += self.b[row][t * 16 + d01] as i64;
        }
        if self.tail_len == 4 {
            let d23 = (sym.digits[2] as usize) | ((sym.digits[3] as usize) << 2);
            s += self.b[row][CDP_PAIR23 + t * 16 + d23] as i64;
        } else if self.tail_len & 1 == 1 {
            let d_last = sym.digits[(self.tail_len - 1) as usize] as usize;
            s += self.a[row][CDP_ODD + t * 4 + d_last] as i64;
        }
        s << ((sym.octave as u32) + (num.octave as u32))
    }
}

/// Static `49 × 32` (`1,568 B`) Code × Code table for `H-Twist` (`K ∈ {2, 3, 4, 5}`) against
/// `CodedNumeral` activations (`48` live directions + `1` zero row):
///
///   `half[row][(t << 4) | nib] = <beta^t * decode_nibble(nib), decode_x2(row)> / 2 ∈ [-4, +4]`
///
/// Every entry is guaranteed even and `half ∈ [-4, +4]`, so:
/// - One single 2-register NEON `vqtbl2q_s8` resolves `(twist, nibble)` directly (sign included!).
/// - Horner nibble accumulation `sum_{k=0}^{K-1} 2^k * half_k` stays in `[-12, 12]` (`K=2`),
///   `[-28, 28]` (`K=3`), or `[-60, 60]` (`K=4`) — fitting in signed `i8` with zero overflow!
/// - One universal table serves ALL `H-Twist` rates (`Td-h2`, `Td-h3`, `Td-h4`, `Td-h5`), with
///   exact `i64` inner product restored by a single `<< (octave + 1)` shift at flush time.
#[derive(Clone, Debug)]
pub struct HTwistCdpTable {
    /// `half[row][(t << 4) | nib] ∈ [-4, +4]`, `row = 48` (`CDP_ZERO_ROW`) is all zeros.
    pub half: [[i8; 32]; CDP_ROWS],
}

impl HTwistCdpTable {
    /// Build and self-verify the static `49 × 32` H-Twist Code × Code table.
    pub fn build() -> Self {
        let mut half = [[0i8; 32]; CDP_ROWS];
        for row in 0..48usize {
            let num = CodedNumeral::new((row % 24) as u8, (row / 24) as u8, 0);
            let x2 = num.decode_x2().0;
            for t in 0..2usize {
                for nib in 0..16u8 {
                    let h = HTwistSymbol::decode_nibble(nib);
                    let w = if t == 1 { h.mul_beta() } else { h };
                    let dot = w.dot_i64(x2);
                    assert_eq!(
                        dot & 1,
                        0,
                        "HTwistCdpTable entry not even: row={row} t={t} nib={nib} dot={dot}"
                    );
                    let hd = dot >> 1;
                    assert!(
                        (-4..=4).contains(&hd),
                        "HTwistCdpTable half entry out of [-4,4]: {hd}"
                    );
                    half[row][(t << 4) | (nib as usize)] = hd as i8;
                }
            }
        }
        Self { half }
    }

    /// Evaluate exact `<sym.decode_w(), num.decode_x2()>` directly from `HTwistCdpTable`
    /// with zero multiplications.
    #[inline]
    pub fn dot_code(&self, sym: HTwistSymbol, num: CodedNumeral) -> i64 {
        if num.is_zero {
            return 0;
        }
        let row = num.table_row();
        let tw_off = (sym.twist as usize) << 4;
        let mut s = 0i64;
        for k in 0..(sym.k_bits as usize) {
            let v = self.half[row][tw_off | (sym.nibs[k] as usize)] as i64;
            s += v << (k as u32);
        }
        s << ((num.octave as u32) + 1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codebook::enumerate_rate_class;

    #[test]
    fn verify_cdp_table_exact_for_all_tail_lengths() {
        for tail_len in 0..=4u8 {
            let g = CdpTable::build(tail_len);
            let syms = enumerate_rate_class(tail_len);
            // Sample across all 48 activation directions (exhaustive for T<=2, strided for T=3,4)
            let step = match tail_len {
                0 | 1 | 2 => 1,
                3 => 7,
                _ => 29,
            };
            for row in 0..48usize {
                let num = CodedNumeral::new((row % 24) as u8, (row / 24) as u8, (row % 5) as u8);
                let x2 = num.decode_x2().0;
                for &s in syms.iter().step_by(step) {
                    let want = s.decode_w().dot_i64(x2);
                    let got = g.dot_code(s, num);
                    assert_eq!(got, want, "CdpTable mismatch T={tail_len} s={s:?} num={num:?}");
                }
            }
        }
    }

    #[test]
    fn verify_emit_nearest_and_carry_conservation() {
        // 1. Verify emit_nearest finds exact argmin over all 48 directions and octaves
        let test_rs: [[i64; 4]; 5] = [
            [10, -6, 4, 2],
            [13, 7, -5, 11],
            [-100, 34, 62, -18],
            [1024, -512, 256, -128],
            [3, 1, -1, 1],
        ];
        for r in test_rs {
            let (a, e, atom) = emit_nearest(r).unwrap();
            let got_dist: i128 = (0..4).map(|k| ((r[k] - atom[k]) as i128).pow(2)).sum();
            let zero_dist: i128 = (0..4).map(|k| (r[k] as i128).pow(2)).sum();
            assert!(got_dist < zero_dist);
            let mut brute = zero_dist;
            for t in 0..2u8 {
                for u in 0..24u8 {
                    let d = UNITS_24[u as usize].mul_beta_pow(t as u32).0;
                    for oc in 0..16u32 {
                        let dist: i128 = (0..4)
                            .map(|k| ((r[k] - ((d[k] as i64) << oc)) as i128).pow(2))
                            .sum();
                        if dist < brute {
                            brute = dist;
                        }
                    }
                }
            }
            assert_eq!(got_dist, brute, "emit_nearest not optimal for r={r:?} a={a:?} e={e}");
        }

        // 2. Verify exact bit-for-bit conservation across a 16-step carry chain
        let n = 32;
        let mut total_exact = vec![0i64; n];
        let mut total_emitted = vec![0i64; n];
        let mut carry = vec![0i64; n];
        let rule = EmitRule {
            max_terms: 2,
            window: 16,
        };
        let mut rng = 0x1234_5678_9ABC_DEF0u64;
        for _step in 0..16 {
            let mut sum = vec![0i64; n];
            for v in &mut sum {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                *v = ((rng >> 40) as i64) - (1 << 23);
            }
            let em = emit_terms_carry(&sum, Some(&carry), rule).unwrap();
            let rec = em.reconstruct_i64();
            for i in 0..n {
                assert_eq!(2 * sum[i] + carry[i], rec[i] + em.remainder[i]);
                total_exact[i] += 2 * sum[i];
                total_emitted[i] += rec[i];
            }
            carry = em.remainder;
        }
        // Telescoping conservation: total_exact == total_emitted + final_carry!
        for i in 0..n {
            assert_eq!(total_exact[i], total_emitted[i] + carry[i]);
        }
    }

    #[test]
    fn verify_f24_lut_to_coded_numeral_exact() {
        for idx in 0..64u8 {
            let num = CodedNumeral::from_f24_index(idx);
            let w = F24_LUT[idx as usize];
            assert_eq!(
                num.decode_x2().0,
                [w[0] as i32 * 2, w[1] as i32 * 2, w[2] as i32 * 2, w[3] as i32 * 2]
            );
        }
    }

    #[test]
    fn verify_htwist_cdp_table_exact_for_k2_k3_k4() {
        let tbl = HTwistCdpTable::build();
        // Exhaustive over all 48 activation directions × all 512 K=2 symbols
        for row in 0..48usize {
            let num = CodedNumeral::new((row % 24) as u8, (row / 24) as u8, (row % 5) as u8);
            let x2 = num.decode_x2().0;
            for t in 0..2u8 {
                for n0 in 0..16u8 {
                    for n1 in 0..16u8 {
                        let sym = HTwistSymbol {
                            twist: t,
                            k_bits: 2,
                            nibs: [n0, n1, 0, 0, 0],
                        };
                        assert_eq!(tbl.dot_code(sym, num), sym.decode_w().dot_i64(x2));
                    }
                }
            }
        }
        // Exhaustive over all 8,192 K=3 symbols on representative directions + strided K=4
        for row in (0..48usize).step_by(3) {
            let num = CodedNumeral::new((row % 24) as u8, (row / 24) as u8, (row % 4) as u8);
            let x2 = num.decode_x2().0;
            for t in 0..2u8 {
                for n0 in 0..16u8 {
                    for n1 in 0..16u8 {
                        for n2 in 0..16u8 {
                            let sym = HTwistSymbol {
                                twist: t,
                                k_bits: 3,
                                nibs: [n0, n1, n2, 0, 0],
                            };
                            assert_eq!(tbl.dot_code(sym, num), sym.decode_w().dot_i64(x2));
                            if (n0 ^ n1 ^ n2) & 3 == 0 {
                                let n3 = (n0.wrapping_mul(5).wrapping_add(n2)) & 15;
                                let s4 = HTwistSymbol {
                                    twist: t,
                                    k_bits: 4,
                                    nibs: [n0, n1, n2, n3, 0],
                                };
                                assert_eq!(tbl.dot_code(s4, num), s4.decode_w().dot_i64(x2));
                            }
                        }
                    }
                }
            }
        }
    }
}

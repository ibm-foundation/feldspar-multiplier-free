// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Multiplier-free `H16` Walsh–Hadamard butterfly, `O(1)` pure-integer `act-tf` (193-symbol) and
//! exact `act-t1` (769-symbol) Hurwitz activation encoders, and precomputed 1-byte-plane LUTs.
//!
//! Because the Hurwitz ring `H` is closed under conjugation and multiplication:
//! - For tail-free weights (`PermTf`, `T_w = 0`) and `act-tf` (`T_x = 0`):
//!   `2 * 2^{o_x} * <V_w, V_x> ∈ [-32, +32]` (fits in a single signed `i8` byte plane!).
//! - For tail-free weights (`T_w = 0`) and `act-t1` (`T_x = 1`):
//!   `2 * 2^{o_x} * <V_w, V_x> ∈ [-64, +64]` (still fits in a single signed `i8` byte plane!).

use std::sync::OnceLock;

use crate::quat::{mul_beta_bar_i32, DIGITS_4, Quat2, UNITS_24};
use crate::symbol::TAIL_FREE_DIRS_48;

/// Zero symbol index in `PermTfCode` (`0..47` = directions, `48` = zero).
pub const PERMTF_ZERO_IDX: u8 = 48;

/// Cache-line-aligned 64-byte signed LUT row for single-load NEON (`vqtbl4q_s8`) / AVX-512 (`vpermb`).
#[repr(C, align(64))]
#[derive(Copy, Clone, Debug)]
pub struct AlignedLut64(pub [i8; 64]);

/// Precomputed L1d-resident tables for 1-byte-plane `act-tf` (`16 KiB`) and `act-t1` (`49 KiB`).
pub struct PermTf1pTables {
    /// 48 tail-free base vectors `2 * (β^t * u)` in `{-2,-1,0,1,2}^4`, plus slot 48 = `[0,0,0,0]`.
    pub v2_tf: [[i8; 4]; 49],
    /// 192 `T = 1` base vectors `2 * (β^{t+1} * u + β^t * d_0)` in `[-6..6]^4`.
    pub v2_t1: [[i8; 4]; 192],
    /// Fast inverse lookup `vec2_to_idx48[d0+2][d1+2][d2+2][d3+2] -> 0..48`.
    pub vec2_to_idx48: [[[[u8; 5]; 5]; 5]; 5],
    /// Fast inverse lookup for 24 units `vec2_to_unit24[d0+2][d1+2][d2+2][d3+2] -> 0..24`.
    pub vec2_to_unit24: [[[[u8; 5]; 5]; 5]; 5],
    /// 16 KiB static LUT for `act-tf`: `lut_tf[act_code][w_idx49] = 2 * 2^{o_x} * <V_w, V_x> ∈ [-32, 32]`.
    pub lut_tf: [AlignedLut64; 256],
    /// 49 KiB static LUT for `act-t1`: `lut_t1[act_sym][w_idx49] = 2 * 2^{o_x} * <V_w, V_x> ∈ [-64, 64]`.
    pub lut_t1: Vec<AlignedLut64>,
}

static PERMTF_1P_TABLES: OnceLock<PermTf1pTables> = OnceLock::new();

/// Access the lazily initialized static 1-byte-plane Hurwitz activation tables.
pub fn permtf_1p_tables() -> &'static PermTf1pTables {
    PERMTF_1P_TABLES.get_or_init(build_permtf_1p_tables)
}

fn build_permtf_1p_tables() -> PermTf1pTables {
    let mut v2_tf = [[0i8; 4]; 49];
    let mut vec2_to_idx48 = [[[[PERMTF_ZERO_IDX; 5]; 5]; 5]; 5];
    let mut vec2_to_unit24 = [[[[255u8; 5]; 5]; 5]; 5];

    for u_id in 0..24 {
        let u = UNITS_24[u_id].0;
        vec2_to_unit24[(u[0] + 2) as usize][(u[1] + 2) as usize][(u[2] + 2) as usize]
            [(u[3] + 2) as usize] = u_id as u8;
    }

    for idx in 0..48 {
        let v = TAIL_FREE_DIRS_48[idx].0;
        v2_tf[idx] = [v[0] as i8, v[1] as i8, v[2] as i8, v[3] as i8];
        vec2_to_idx48[(v[0] + 2) as usize][(v[1] + 2) as usize][(v[2] + 2) as usize]
            [(v[3] + 2) as usize] = idx as u8;
    }

    let mut v2_t1 = [[0i8; 4]; 192];
    for t in 0..2usize {
        for u_id in 0..24usize {
            let u = UNITS_24[u_id];
            let bu = u.mul_beta_pow((t + 1) as u32);
            for d_id in 0..4usize {
                let td = DIGITS_4[d_id].mul_beta_pow(t as u32);
                let sum = bu.add(td).0;
                let idx = t * 96 + u_id * 4 + d_id;
                v2_t1[idx] = [sum[0] as i8, sum[1] as i8, sum[2] as i8, sum[3] as i8];
            }
        }
    }

    // 16 KiB static LUT for act-tf: entries strictly in [-32, +32]
    let mut lut_tf = [AlignedLut64([0i8; 64]); 256];
    for act_code in 0..256usize {
        let o_x = (act_code >> 6) & 3;
        let idx_x = act_code & 0x3F;
        if idx_x >= 48 {
            continue;
        }
        let vx = v2_tf[idx_x];
        for w_idx in 0..48usize {
            let vw = v2_tf[w_idx];
            let dot4: i32 = (vw[0] as i32) * (vx[0] as i32)
                + (vw[1] as i32) * (vx[1] as i32)
                + (vw[2] as i32) * (vx[2] as i32)
                + (vw[3] as i32) * (vx[3] as i32);
            debug_assert_eq!(dot4 % 2, 0);
            let val = (dot4 / 2) << o_x;
            debug_assert!((-32..=32).contains(&val));
            lut_tf[act_code].0[w_idx] = val as i8;
        }
    }

    // 49 KiB static LUT for act-t1 (769 symbols): entries strictly in [-64, +64]
    let mut lut_t1 = vec![AlignedLut64([0i8; 64]); 769];
    for o_x in 0..4usize {
        for b_idx in 0..192usize {
            let sym = 1 + o_x * 192 + b_idx;
            let vx = v2_t1[b_idx];
            for w_idx in 0..48usize {
                let vw = v2_tf[w_idx];
                let dot4: i32 = (vw[0] as i32) * (vx[0] as i32)
                    + (vw[1] as i32) * (vx[1] as i32)
                    + (vw[2] as i32) * (vx[2] as i32)
                    + (vw[3] as i32) * (vx[3] as i32);
                debug_assert_eq!(dot4 % 2, 0);
                let val = (dot4 / 2) << o_x;
                debug_assert!((-64..=64).contains(&val));
                lut_t1[sym].0[w_idx] = val as i8;
            }
        }
    }

    PermTf1pTables {
        v2_tf,
        v2_t1,
        vec2_to_idx48,
        vec2_to_unit24,
        lut_tf,
        lut_t1,
    }
}

/// Exact multiplier-free integer `H16 = (H4/2) ⊗ (H4/2)` butterfly (64 adds/subs + `>> 2`).
/// Every row of `H4/2` is itself a Hurwitz half-integer unit in `U_24`.
#[inline]
pub fn hadamard16_i32(inp: &[i32; 16], out: &mut [i32; 16]) {
    let mut t = [0i32; 16];
    for i in (0..16).step_by(4) {
        let a0 = inp[i] + inp[i + 1];
        let a1 = inp[i] - inp[i + 1];
        let a2 = inp[i + 2] + inp[i + 3];
        let a3 = inp[i + 2] - inp[i + 3];
        t[i] = a0 + a2;
        t[i + 1] = a1 + a3;
        t[i + 2] = a0 - a2;
        t[i + 3] = a1 - a3;
    }
    for j in 0..4 {
        let b0 = t[j] + t[4 + j];
        let b1 = t[j] - t[4 + j];
        let b2 = t[8 + j] + t[12 + j];
        let b3 = t[8 + j] - t[12 + j];
        out[j] = (b0 + b2 + 2) >> 2;
        out[4 + j] = (b1 + b3 + 2) >> 2;
        out[8 + j] = (b0 - b2 + 2) >> 2;
        out[12 + j] = (b1 - b3 + 2) >> 2;
    }
}

/// Orthonormal `f32` `H16` rotation (`H16^T = H16`, `H16^2 = I_16`).
#[inline]
pub fn hadamard16_f32_inplace(slice: &mut [f32]) {
    assert_eq!(slice.len() % 16, 0);
    for blk in slice.chunks_exact_mut(16) {
        let mut t = [0.0f32; 16];
        for i in (0..16).step_by(4) {
            let a0 = blk[i] + blk[i + 1];
            let a1 = blk[i] - blk[i + 1];
            let a2 = blk[i + 2] + blk[i + 3];
            let a3 = blk[i + 2] - blk[i + 3];
            t[i] = a0 + a2;
            t[i + 1] = a1 + a3;
            t[i + 2] = a0 - a2;
            t[i + 3] = a1 - a3;
        }
        for j in 0..4 {
            let b0 = t[j] + t[4 + j];
            let b1 = t[j] - t[4 + j];
            let b2 = t[8 + j] + t[12 + j];
            let b3 = t[8 + j] - t[12 + j];
            blk[j] = 0.25 * (b0 + b2);
            blk[4 + j] = 0.25 * (b1 + b3);
            blk[8 + j] = 0.25 * (b0 - b2);
            blk[12 + j] = 0.25 * (b1 - b3);
        }
    }
}

/// `O(1)` pure-integer Conway–Sloane `F4` quantizer mapping 64 channels (16 chunks)
/// into 16 one-byte `act-tf` codes (`oct<<6 | idx49`) + one shared power-of-two shift exponent.
pub fn quantize_block16_act_tf_i32(
    x_raw: &[i32; 64],
    apply_h16: bool,
    out_codes: &mut [u8; 16],
) -> u32 {
    let tbls = permtf_1p_tables();
    let mut x_work = [0i32; 64];
    if apply_h16 {
        for g in (0..64).step_by(16) {
            let inp: &[i32; 16] = x_raw[g..g + 16].try_into().unwrap();
            let out: &mut [i32; 16] = (&mut x_work[g..g + 16]).try_into().unwrap();
            hadamard16_i32(inp, out);
        }
    } else {
        x_work.copy_from_slice(x_raw);
    }

    let mut alpha_star = [0i32; 16];
    let mut win_fam = [0u8; 16];
    let mut top1_i = [0u8; 16];
    let mut top2_i = [0u8; 16];
    let mut sgn_mask = [0u8; 16];
    let mut block_peak: i32 = 0;

    for c in 0..16 {
        let v0 = x_work[4 * c];
        let v1 = x_work[4 * c + 1];
        let v2 = x_work[4 * c + 2];
        let v3 = x_work[4 * c + 3];

        let sm = ((v0 < 0) as u8)
            | (((v1 < 0) as u8) << 1)
            | (((v2 < 0) as u8) << 2)
            | (((v3 < 0) as u8) << 3);
        sgn_mask[c] = sm;

        let a0 = v0.abs();
        let a1 = v1.abs();
        let a2 = v2.abs();
        let a3 = v3.abs();

        let (hi_a, lo_a, ihi_a, ilo_a) = if a0 >= a1 { (a0, a1, 0u8, 1u8) } else { (a1, a0, 1u8, 0u8) };
        let (hi_b, lo_b, ihi_b, ilo_b) = if a2 >= a3 { (a2, a3, 2u8, 3u8) } else { (a3, a2, 3u8, 2u8) };

        let (m1, idx1, m2, idx2) = if hi_a >= hi_b {
            let (m2, idx2) = if lo_a >= hi_b { (lo_a, ilo_a) } else { (hi_b, ihi_b) };
            (hi_a, ihi_a, m2, idx2)
        } else {
            let (m2, idx2) = if lo_b >= hi_a { (lo_b, ilo_b) } else { (hi_a, ihi_a) };
            (hi_b, ihi_b, m2, idx2)
        };
        top1_i[c] = idx1;
        top2_i[c] = idx2;

        // Fixed-point projection scores (1/sqrt(2) ~= 181/256)
        let sum4 = a0 + a1 + a2 + a3;
        let sum2 = m1 + m2;
        let p_axis = m1 << 8;
        let p_orth = sum4 << 7;
        let p_pair = (sum2 << 7) + (sum2 << 5) + (sum2 << 4) + (sum2 << 2) + sum2;

        let mut fam = 0u8;
        let mut best_p = p_axis;
        let mut alp = m1;
        if p_orth > best_p {
            fam = 1;
            best_p = p_orth;
            alp = sum4 >> 1;
        }
        if p_pair > best_p {
            fam = 2;
            alp = sum2 >> 1;
        }

        win_fam[c] = fam;
        alpha_star[c] = alp;
        if alp > block_peak {
            block_peak = alp;
        }
    }

    if block_peak == 0 {
        out_codes.fill(PERMTF_ZERO_IDX);
        return 0;
    }

    let log2_peak = 31u32.saturating_sub(block_peak.leading_zeros());
    let sh = log2_peak.saturating_sub(3);

    for c in 0..16 {
        let half_units = if sh > 0 {
            alpha_star[c] >> (sh - 1)
        } else {
            alpha_star[c] << 1
        };
        if half_units < 1 {
            out_codes[c] = PERMTF_ZERO_IDX;
            continue;
        }
        let oct: u8 = if half_units < 3 {
            0
        } else if half_units < 6 {
            1
        } else if half_units < 12 {
            2
        } else {
            3
        };
        let mut d = [0i8; 4];
        let sm = sgn_mask[c];
        match win_fam[c] {
            0 => {
                let i1 = top1_i[c] as usize;
                d[i1] = if (sm & (1 << i1)) != 0 { -2 } else { 2 };
            }
            1 => {
                for k in 0..4 {
                    d[k] = if (sm & (1 << k)) != 0 { -1 } else { 1 };
                }
            }
            _ => {
                let i1 = top1_i[c] as usize;
                let i2 = top2_i[c] as usize;
                d[i1] = if (sm & (1 << i1)) != 0 { -2 } else { 2 };
                d[i2] = if (sm & (1 << i2)) != 0 { -2 } else { 2 };
            }
        }
        let idx48 = tbls.vec2_to_idx48[(d[0] + 2) as usize][(d[1] + 2) as usize]
            [(d[2] + 2) as usize][(d[3] + 2) as usize];
        out_codes[c] = (oct << 6) | idx48;
    }
    sh
}

#[inline(always)]
fn snap_24cell_doubled(z: [i32; 4]) -> [i8; 4] {
    let az0 = z[0].abs();
    let az1 = z[1].abs();
    let az2 = z[2].abs();
    let az3 = z[3].abs();

    let mut m1 = az0;
    let mut idx1 = 0usize;
    if az1 > m1 { m1 = az1; idx1 = 1; }
    if az2 > m1 { m1 = az2; idx1 = 2; }
    if az3 > m1 { m1 = az3; idx1 = 3; }

    if 2 * m1 >= (az0 + az1 + az2 + az3) {
        let mut u = [0i8; 4];
        u[idx1] = if z[idx1] >= 0 { 2 } else { -2 };
        u
    } else {
        [
            if z[0] >= 0 { 1 } else { -1 },
            if z[1] >= 0 { 1 } else { -1 },
            if z[2] >= 0 { 1 } else { -1 },
            if z[3] >= 0 { 1 } else { -1 },
        ]
    }
}

/// Two-level adjoint step: left-multiply `x` by `conj(β^2) = conj(2i) = -2i`.
#[inline(always)]
const fn mul_beta2_bar_i32(x: [i32; 4]) -> [i32; 4] {
    let [a, b, c, d] = x;
    [2 * b, -2 * a, 2 * d, -2 * c]
}

/// `O(1)` **provably exact** L2 nearest-neighbor quantizer over all 769 `act-t1` Twindragon symbols
/// (`0..=768`).
///
/// Exploits `V = 2^o (β^{t+1} u + β^t d_0)`: across all 4 octaves `o ∈ 0..4` and all 8 `(t, d_0)`
/// tail offsets (32 candidates total), projecting the residual via `conj(β)^{t+1}` reduces the
/// 24-unit search to a closed-form 24-cell snap (`2 * max(|z|)` vs `sum(|z|)`).
pub fn quantize_chunk_t1_exact_o1(x_scaled: [f32; 4]) -> u16 {
    let tbls = permtf_1p_tables();
    const Q: i64 = 1024;
    let x2 = [
        (2.0 * x_scaled[0] * (Q as f32)).round() as i32,
        (2.0 * x_scaled[1] * (Q as f32)).round() as i32,
        (2.0 * x_scaled[2] * (Q as f32)).round() as i32,
        (2.0 * x_scaled[3] * (Q as f32)).round() as i32,
    ];

    let mut best_obj: i64 = 0; // Zero symbol has objective 0
    let mut best_sym: u16 = 0;

    // Check all 4 octaves unconditionally (32 constant-time iterations) so no octave is ever pruned.
    for o in 0..4usize {
        let sh_q = (Q as i32) << o;
        for t in 0..2usize {
            for d_id in 0..4usize {
                let td = DIGITS_4[d_id].mul_beta_pow(t as u32).0;
                let r = [
                    x2[0] - sh_q * td[0],
                    x2[1] - sh_q * td[1],
                    x2[2] - sh_q * td[2],
                    x2[3] - sh_q * td[3],
                ];
                let z = if t == 0 {
                    mul_beta_bar_i32(r)
                } else {
                    mul_beta2_bar_i32(r)
                };
                let u2 = snap_24cell_doubled(z);
                let u_id = tbls.vec2_to_unit24[(u2[0] + 2) as usize][(u2[1] + 2) as usize]
                    [(u2[2] + 2) as usize][(u2[3] + 2) as usize] as usize;

                let b_idx = t * 96 + u_id * 4 + d_id;
                let v2 = tbls.v2_t1[b_idx];
                let norm2_v2 = (v2[0] as i64) * (v2[0] as i64)
                    + (v2[1] as i64) * (v2[1] as i64)
                    + (v2[2] as i64) * (v2[2] as i64)
                    + (v2[3] as i64) * (v2[3] as i64);
                let dot_x2_v2 = (x2[0] as i64) * (v2[0] as i64)
                    + (x2[1] as i64) * (v2[1] as i64)
                    + (x2[2] as i64) * (v2[2] as i64)
                    + (x2[3] as i64) * (v2[3] as i64);

                let obj = ((norm2_v2 * Q) << (2 * o)) - (dot_x2_v2 << (o + 1));
                if obj < best_obj {
                    best_obj = obj;
                    best_sym = (1 + o * 192 + b_idx) as u16;
                }
            }
        }
    }
    best_sym
}

/// Quantize a 64-channel `i32` block into 16 `act-t1` symbols (`0..=768`) + shared shift exponent.
pub fn quantize_block16_act_t1_i32(
    x_raw: &[i32; 64],
    apply_h16: bool,
    out_syms: &mut [u16; 16],
) -> u32 {
    let mut x_work = [0i32; 64];
    if apply_h16 {
        for g in (0..64).step_by(16) {
            let inp: &[i32; 16] = x_raw[g..g + 16].try_into().unwrap();
            let out: &mut [i32; 16] = (&mut x_work[g..g + 16]).try_into().unwrap();
            hadamard16_i32(inp, out);
        }
    } else {
        x_work.copy_from_slice(x_raw);
    }

    let mut peak = 0i32;
    for &v in &x_work {
        peak = peak.max(v.abs());
    }
    if peak == 0 {
        out_syms.fill(0);
        return 0;
    }

    // Top T=1 coordinate magnitude is 24 (octave 3, max |2*V| = 6 -> |V| = 3 -> 8*3 = 24)
    let log2_peak = 31u32.saturating_sub(peak.leading_zeros());
    let sh = log2_peak.saturating_sub(4);
    let inv_scale = 1.0f32 / ((1u64 << sh) as f32);

    for c in 0..16 {
        let xs = [
            (x_work[4 * c] as f32) * inv_scale,
            (x_work[4 * c + 1] as f32) * inv_scale,
            (x_work[4 * c + 2] as f32) * inv_scale,
            (x_work[4 * c + 3] as f32) * inv_scale,
        ];
        out_syms[c] = quantize_chunk_t1_exact_o1(xs);
    }
    sh
}

/// Decode an `act-tf` code byte (`oct<<6 | idx49`) + block shift into exact doubled `2 * V_x` (`Quat2`).
#[inline]
pub fn decode_act_tf_doubled(code: u8, block_shift: u32) -> Quat2 {
    let tbls = permtf_1p_tables();
    let idx = (code & 0x3F) as usize;
    if idx >= 48 {
        return Quat2::ZERO;
    }
    let sh = ((code >> 6) as u32) + block_shift;
    let v = tbls.v2_tf[idx];
    Quat2([
        (v[0] as i32) << sh,
        (v[1] as i32) << sh,
        (v[2] as i32) << sh,
        (v[3] as i32) << sh,
    ])
}

/// Decode an `act-t1` symbol (`0..=768`) + block shift into exact doubled `2 * V_x` (`Quat2`).
#[inline]
pub fn decode_act_t1_doubled(sym: u16, block_shift: u32) -> Quat2 {
    if sym == 0 {
        return Quat2::ZERO;
    }
    let tbls = permtf_1p_tables();
    let s = (sym - 1) as usize;
    let o = (s / 192) as u32;
    let b = s % 192;
    let sh = o + block_shift;
    let v = tbls.v2_t1[b];
    Quat2([
        (v[0] as i32) << sh,
        (v[1] as i32) << sh,
        (v[2] as i32) << sh,
        (v[3] as i32) << sh,
    ])
}

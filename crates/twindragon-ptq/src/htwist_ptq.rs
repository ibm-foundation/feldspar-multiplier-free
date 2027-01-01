// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Effective PTQ for Twindragon v0.2 `H-Twist` (`K ∈ {2, 3, 4, 5}`: 2.25 / 3.25 / 4.25 / 5.25 base bpw).
//!
//! Features:
//! - Exact O(1) Euclidean quantization over all 512 / 8,192 / 131,072 Hurwitz vectors
//! - Exact 4x4 Hessian-metric quantization via Babai nearest-plane + 16-corner branch search
//!   on BOTH `t = 0` (`D_c`) and `t = 1` (`M_β^T D_c M_β`), amortized per chunk!
//! - Integrated super-block group scaling (`GroupFloat` FP16 or `GroupQ8` 8-bit sub-blocks)
//!   inside Block-4 LDLQ + optional multiplier-free RHT incoherence.

use crate::ldlq::{transform_hessian_rht, Block4Ldl};
use crate::ptq::{IncoherenceMode, PtqMetrics, ScaleMode};
use crate::search::{cholesky_upper_4x4, dot4, matvec_upper_4x4};
use twindragon_core::{
    apply_rht_forward_f64, apply_rht_inverse_f64, generate_rht_signs,
    generate_rht_signs_from_mask64, HTwistSymbol,
};

/// Optional algebraic coset / Voronoi-boundary constraint for experimental H-Twist PTQ.
///
/// Defaults to [`HTwistCosetConstraint::Unrestricted`] (standard `H-Twist` `Q_K ∪ β Q_K`,
/// `2^(4K+1)` symbols/chunk = `K + 0.25` base bpw).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum HTwistCosetConstraint {
    /// Unrestricted H-Twist codebook `Q_K ∪ β Q_K` (`2^(4K+1)` symbols, `K + 0.25` base bpw).
    #[default]
    Unrestricted,
    /// Hurwitz ideal coset constraint (`βH` for `t=0`, `β^2 H` for `t=1`):
    /// `parity(nib0 & 7) == 0` ⇔ `(u0 ^ u1 ^ u2 ^ u3) & 1 == 0`.
    /// Restricts `Q_K` to the shifted `2 D_4` sublattice (`2^(4K)` symbols, `K.00` base bpw).
    IdealCosetD4,
    /// Pure untwisted `D_4` coset (`t = 0` only, `parity(nib0 & 7) == 0`, i.e., `V ∈ ω + βH`).
    /// (`2^(4K-1)` symbols, `K - 0.25` base bpw).
    IdealCosetD4NoTwist,
    /// Hurwitz 2-adic norm-mod-4 constraint (`K >= 2`):
    /// `parity((nib0 ^ nib1) & 7) == 0` ⇔ `N(V) ≡ 1 (mod 4)` for `t=0`, `N(V) ≡ 2 (mod 8)` for `t=1`.
    /// (`2^(4K)` symbols, `K.00` base bpw).
    NormMod4Even,
    /// Untwisted cubic control (`t = 0` only, unconstrained `Q_K`, scalar symmetric odd grid `Z^4`).
    /// (`2^(4K)` symbols, `K.00` base bpw).
    PureUntwistedZ4,
    /// Spherical Hurwitz norm-ball boundary constraint on `Q_K ∪ β Q_K`:
    /// `N(V) = ||w||_2^2 / 4 <= max_norm_v` (`||q||_2^2 <= 4*max_norm_v` for `t=0`,
    /// `||q||_2^2 <= 2*max_norm_v` for `t=1`).
    NormShellBall { max_norm_v: i32 },
}

impl HTwistCosetConstraint {
    /// Exact codebook cardinality `|C|` per 4-weight chunk for order `k_bits`.
    pub fn codebook_size(self, k_bits: u8) -> u64 {
        let n_box = 1u64 << (4 * k_bits as u32);
        match self {
            Self::Unrestricted => n_box << 1,
            Self::IdealCosetD4 | Self::NormMod4Even | Self::PureUntwistedZ4 => n_box,
            Self::IdealCosetD4NoTwist => n_box >> 1,
            Self::NormShellBall { max_norm_v } => {
                let max_odd = (1i32 << k_bits) - 1;
                let r2_t0 = 4 * max_norm_v;
                let r2_t1 = 2 * max_norm_v;
                // Count odd 4-tuples in [-max_odd, +max_odd]^4 with ||q||^2 <= R^2 via 2D histogram
                let max_sq_2d = (2 * max_odd * max_odd) as usize;
                let mut hist2 = vec![0u64; max_sq_2d + 1];
                let mut a = -max_odd;
                while a <= max_odd {
                    let mut b = -max_odd;
                    while b <= max_odd {
                        hist2[(a * a + b * b) as usize] += 1;
                        b += 2;
                    }
                    a += 2;
                }
                let mut cnt0 = 0u64;
                let mut cnt1 = 0u64;
                for (s1, &c1) in hist2.iter().enumerate() {
                    if c1 == 0 {
                        continue;
                    }
                    let s1_i = s1 as i32;
                    if s1_i <= r2_t0 {
                        let rem0 = (r2_t0 - s1_i) as usize;
                        for (s2, &c2) in hist2.iter().enumerate().take(rem0 + 1) {
                            let prod = c1 * c2;
                            cnt0 += prod;
                            if s1_i + (s2 as i32) <= r2_t1 {
                                cnt1 += prod;
                            }
                        }
                    }
                }
                cnt0 + cnt1
            }
        }
    }

    /// Exact fixed-length base bits per weight `log2(|C|) / 4`.
    pub fn base_bpw(self, k_bits: u8) -> f64 {
        let sz = self.codebook_size(k_bits);
        (sz as f64).log2() / 4.0
    }
}

/// PTQ configuration for Twindragon v0.2 `H-Twist`.
#[derive(Clone, Debug)]
pub struct HTwistPtqConfig {
    /// Order `K ∈ {2, 3, 4, 5}` (`2.25`, `3.25`, `4.25`, `5.25` base bpw).
    pub k_bits: u8,
    pub scale_mode: ScaleMode,
    pub incoherence: IncoherenceMode,
    pub use_ldlq: bool,
    pub hessian_damp: f64,
}

impl Default for HTwistPtqConfig {
    fn default() -> Self {
        Self {
            k_bits: 3,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::None,
            use_ldlq: true,
            hessian_damp: 0.01,
        }
    }
}

/// Resolve group size cleanly with zero column padding.
///
/// When `requested` divides `cols`, it is preserved verbatim. When `cols % 128 != 0 && cols % 64 == 0`
/// (such as Gemma 4's `704` expert `down_proj` and `2112` dense `down_proj`), cleanly selects `64`
/// rather than padding columns or picking non-power-of-two divisors (like `96` for `2112`).
pub fn resolve_group_size_for_cols(requested: usize, cols: usize) -> usize {
    assert!(cols >= 4 && cols % 4 == 0, "cols must be a positive multiple of 4");
    assert!(requested >= 4 && requested % 4 == 0, "group_size must be a positive multiple of 4");
    if cols % requested == 0 {
        return requested;
    }
    // Prefer exact power-of-two halving (e.g., 128 -> 64 -> 32 -> ...) to preserve RHT-64 / tile alignment.
    let mut g = requested;
    while g >= 8 && g % 2 == 0 {
        g /= 2;
        if g % 4 == 0 && cols % g == 0 {
            return g;
        }
    }
    // Explicit G64 check for non-power-of-two requests when cols % 64 == 0.
    if requested > 64 && cols % 64 == 0 {
        return 64;
    }
    let mut eff = requested.min(cols);
    eff -= eff % 4;
    while eff > 4 && cols % eff != 0 {
        eff -= 4;
    }
    if eff >= 4 && cols % eff == 0 {
        eff
    } else {
        cols
    }
}

/// Resolve [`ScaleMode`] for `cols` with zero padding (falling back from `G128` to `G64` when
/// `cols % 128 != 0 && cols % 64 == 0`).
pub fn resolve_scale_mode_for_cols(scale_mode: ScaleMode, cols: usize) -> ScaleMode {
    match scale_mode {
        ScaleMode::GroupFloat { group_size } => ScaleMode::GroupFloat {
            group_size: resolve_group_size_for_cols(group_size, cols),
        },
        ScaleMode::GroupPowerOfTwo { group_size } => ScaleMode::GroupPowerOfTwo {
            group_size: resolve_group_size_for_cols(group_size, cols),
        },
        other => other,
    }
}

/// Quantized `H-Twist` linear layer.
#[derive(Clone)]
pub struct HTwistLayer {
    pub rows: usize,
    pub cols: usize,
    pub chunks: usize,
    pub k_bits: u8,
    pub symbols: Vec<HTwistSymbol>,
    pub group_chunks: usize,
    pub num_groups: usize,
    pub group_scales: Vec<f64>,
    pub scale_mode: ScaleMode,
    pub in_signs: Option<Vec<i8>>,
    pub incoherence: IncoherenceMode,
}

/// Precomputed per-chunk 4x4 Cholesky factors for BOTH `t = 0` (`R0^T R0 = D_c`)
/// and `t = 1` (`R1^T R1 = M_β^T D_c M_β`), shared across all rows.
struct HTwistChunkMetric {
    r0: [[f64; 4]; 4],
    r1: [[f64; 4]; 4],
}

/// Matrix representation of left-multiplication by `β = -(1 + i)` on `(a, b, c, d)`:
/// `β(a, b, c, d) = (-a + b, -a - b, -c + d, -c - d)`.
const M_BETA: [[f64; 4]; 4] = [
    [-1.0, 1.0, 0.0, 0.0],
    [-1.0, -1.0, 0.0, 0.0],
    [0.0, 0.0, -1.0, 1.0],
    [0.0, 0.0, -1.0, -1.0],
];

fn prepare_htwist_metric(d4: &[[f64; 4]; 4]) -> HTwistChunkMetric {
    let r0 = cholesky_upper_4x4(d4);
    // Compute D1 = M_BETA^T * D4 * M_BETA
    let mut tmp = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += d4[i][k] * M_BETA[k][j];
            }
            tmp[i][j] = s;
        }
    }
    let mut d1 = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            let mut s = 0.0;
            for k in 0..4 {
                s += M_BETA[k][i] * tmp[k][j];
            }
            d1[i][j] = s;
        }
    }
    let r1 = cholesky_upper_4x4(&d1);
    HTwistChunkMetric { r0, r1 }
}

#[inline]
fn round_odd(x: f64, max_odd: i32) -> i32 {
    let q = (x * 0.5).floor() as i32 * 2 + 1;
    q.clamp(-max_odd, max_odd)
}

#[inline]
fn mul_beta_f64(q: [i32; 4]) -> [f64; 4] {
    let [a, b, c, d] = [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64];
    [-a + b, -a - b, -c + d, -c - d]
}

#[inline]
fn mul_beta_bar_div2(v: [f64; 4]) -> [f64; 4] {
    let [a, b, c, d] = v;
    [
        -0.5 * (a + b),
        0.5 * (a - b),
        -0.5 * (c + d),
        0.5 * (c - d),
    ]
}

/// Exact O(1) Euclidean quantization into `H-Twist` (all `2^(4K+1)` Hurwitz vectors).
#[inline]
pub fn quantize_htwist_euclidean(v: [f64; 4], k_bits: u8) -> (HTwistSymbol, [f64; 4]) {
    let max_odd = (1i32 << k_bits) - 1;
    let q0 = [
        round_odd(v[0], max_odd),
        round_odd(v[1], max_odd),
        round_odd(v[2], max_odd),
        round_odd(v[3], max_odd),
    ];
    let w0 = [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64];
    let e0 = (v[0] - w0[0]).powi(2)
        + (v[1] - w0[1]).powi(2)
        + (v[2] - w0[2]).powi(2)
        + (v[3] - w0[3]).powi(2);

    let vb = mul_beta_bar_div2(v);
    let q1 = [
        round_odd(vb[0], max_odd),
        round_odd(vb[1], max_odd),
        round_odd(vb[2], max_odd),
        round_odd(vb[3], max_odd),
    ];
    let w1 = mul_beta_f64(q1);
    let e1 = (v[0] - w1[0]).powi(2)
        + (v[1] - w1[1]).powi(2)
        + (v[2] - w1[2]).powi(2)
        + (v[3] - w1[3]).powi(2);

    if e0 <= e1 {
        (HTwistSymbol::from_odd_coords(q0, 0, k_bits), w0)
    } else {
        (HTwistSymbol::from_odd_coords(q1, 1, k_bits), w1)
    }
}

#[inline]
fn odd_alt_in_bounds(x: f64, base: i32, max_odd: i32) -> i32 {
    if x >= base as f64 {
        if base + 2 <= max_odd {
            base + 2
        } else {
            (base - 2).max(-max_odd)
        }
    } else if base - 2 >= -max_odd {
        base - 2
    } else {
        (base + 2).min(max_odd)
    }
}

#[inline]
fn norm_mod4_bit(q: i32, max_odd: i32) -> i32 {
    let u = (q + max_odd) >> 1;
    (u & 1) ^ ((u >> 1) & 1)
}

/// For coordinate `x`, find the closest odd integer in `[-max_odd, +max_odd]` for each
/// `norm_mod4_bit` parity (`0` and `1`).
#[inline]
fn nearest_odd_both_norm_mod4(x: f64, max_odd: i32) -> [i32; 2] {
    let base = round_odd(x, max_odd);
    let p_base = norm_mod4_bit(base, max_odd) as usize;
    let mut best_other = base;
    let mut best_d = f64::INFINITY;
    for step in [-4i32, -2, 2, 4] {
        let cand = base + step;
        if cand < -max_odd || cand > max_odd {
            continue;
        }
        if norm_mod4_bit(cand, max_odd) as usize != p_base {
            let d = (x - cand as f64).abs();
            if d < best_d {
                best_d = d;
                best_other = cand;
            }
        }
    }
    let mut out = [0i32; 2];
    out[p_base] = base;
    out[1 - p_base] = best_other;
    out
}

/// Exact O(1) Euclidean quantization on the odd box `[-max_odd, +max_odd]^4`
/// subject to `parity(nib0 & 7) == 0` ⇔ `(u0 ^ u1 ^ u2 ^ u3) & 1 == 0` (shifted `2 D_4` lattice).
#[inline]
fn quantize_odd_box_d4(v: [f64; 4], max_odd: i32) -> ([i32; 4], f64) {
    let mut q = [
        round_odd(v[0], max_odd),
        round_odd(v[1], max_odd),
        round_odd(v[2], max_odd),
        round_odd(v[3], max_odd),
    ];
    let p = (((q[0] + max_odd) >> 1)
        ^ ((q[1] + max_odd) >> 1)
        ^ ((q[2] + max_odd) >> 1)
        ^ ((q[3] + max_odd) >> 1))
        & 1;
    if p != 0 {
        let mut best_i = 0usize;
        let mut best_alt = q[0];
        let mut best_delta = f64::INFINITY;
        for i in 0..4 {
            let alt = odd_alt_in_bounds(v[i], q[i], max_odd);
            let delta = (v[i] - alt as f64).powi(2) - (v[i] - q[i] as f64).powi(2);
            if delta < best_delta {
                best_delta = delta;
                best_i = i;
                best_alt = alt;
            }
        }
        q[best_i] = best_alt;
    }
    let e = (v[0] - q[0] as f64).powi(2)
        + (v[1] - q[1] as f64).powi(2)
        + (v[2] - q[2] as f64).powi(2)
        + (v[3] - q[3] as f64).powi(2);
    (q, e)
}

/// Exact O(1) Euclidean quantization on the odd box `[-max_odd, +max_odd]^4`
/// subject to `parity((nib0 ^ nib1) & 7) == 0` (`N(V) ≡ 1 mod 4` for `t=0`).
#[inline]
fn quantize_odd_box_norm_mod4(v: [f64; 4], max_odd: i32) -> ([i32; 4], f64) {
    let cands = [
        nearest_odd_both_norm_mod4(v[0], max_odd),
        nearest_odd_both_norm_mod4(v[1], max_odd),
        nearest_odd_both_norm_mod4(v[2], max_odd),
        nearest_odd_both_norm_mod4(v[3], max_odd),
    ];
    let mut best_q = [cands[0][0], cands[1][0], cands[2][0], cands[3][0]];
    let mut best_e = f64::INFINITY;
    for p0 in 0..2 {
        let q0 = cands[0][p0];
        let d0 = (v[0] - q0 as f64).powi(2);
        for p1 in 0..2 {
            let q1 = cands[1][p1];
            let d01 = d0 + (v[1] - q1 as f64).powi(2);
            for p2 in 0..2 {
                let q2 = cands[2][p2];
                let p3 = p0 ^ p1 ^ p2;
                let q3 = cands[3][p3];
                let e = d01 + (v[2] - q2 as f64).powi(2) + (v[3] - q3 as f64).powi(2);
                if e < best_e {
                    best_e = e;
                    best_q = [q0, q1, q2, q3];
                }
            }
        }
    }
    (best_q, best_e)
}

/// Near-exact Euclidean quantization on the odd box `[-max_odd, +max_odd]^4`
/// clipped to the sphere `||q||_2^2 <= r2_max`.
#[inline]
fn quantize_odd_box_ball(v: [f64; 4], max_odd: i32, r2_max: i32) -> ([i32; 4], f64) {
    if r2_max < 4 {
        return ([1, 1, 1, 1], f64::INFINITY);
    }
    let mut q = [
        round_odd(v[0], max_odd),
        round_odd(v[1], max_odd),
        round_odd(v[2], max_odd),
        round_odd(v[3], max_odd),
    ];
    let norm2 = |a: [i32; 4]| a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
    if norm2(q) <= r2_max {
        let e = (v[0] - q[0] as f64).powi(2)
            + (v[1] - q[1] as f64).powi(2)
            + (v[2] - q[2] as f64).powi(2)
            + (v[3] - q[3] as f64).powi(2);
        return (q, e);
    }
    // Radially project v onto the sphere of radius sqrt(r2_max)
    let vn = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
    if vn > 1e-12 {
        let sc = (r2_max as f64).sqrt() / vn;
        q = [
            round_odd(v[0] * sc, max_odd),
            round_odd(v[1] * sc, max_odd),
            round_odd(v[2] * sc, max_odd),
            round_odd(v[3] * sc, max_odd),
        ];
    }
    // Shrink inward until ||q||^2 <= r2_max
    while norm2(q) > r2_max {
        let mut best_i = 0usize;
        let mut best_nq = q[0];
        let mut best_ratio = f64::INFINITY;
        for i in 0..4 {
            if q[i].abs() <= 1 {
                continue;
            }
            let nq = if q[i] > 0 { q[i] - 2 } else { q[i] + 2 };
            let de = (v[i] - nq as f64).powi(2) - (v[i] - q[i] as f64).powi(2);
            let dn = (q[i] * q[i] - nq * nq) as f64;
            let ratio = de / dn;
            if ratio < best_ratio {
                best_ratio = ratio;
                best_i = i;
                best_nq = nq;
            }
        }
        q[best_i] = best_nq;
    }
    // Polish with single-coordinate and pairwise moves inside ||q||^2 <= r2_max
    let mut best_e = (v[0] - q[0] as f64).powi(2)
        + (v[1] - q[1] as f64).powi(2)
        + (v[2] - q[2] as f64).powi(2)
        + (v[3] - q[3] as f64).powi(2);
    for _ in 0..2 {
        let mut improved = false;
        for i in 0..4 {
            for step in [-2i32, 2i32] {
                let nq = q[i] + step;
                if nq < -max_odd || nq > max_odd {
                    continue;
                }
                let mut cand = q;
                cand[i] = nq;
                if norm2(cand) > r2_max {
                    continue;
                }
                let e = (v[0] - cand[0] as f64).powi(2)
                    + (v[1] - cand[1] as f64).powi(2)
                    + (v[2] - cand[2] as f64).powi(2)
                    + (v[3] - cand[3] as f64).powi(2);
                if e < best_e - 1e-12 {
                    best_e = e;
                    q = cand;
                    improved = true;
                }
            }
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                for si in [-2i32, 2i32] {
                    let ni = q[i] + si;
                    if ni < -max_odd || ni > max_odd {
                        continue;
                    }
                    for sj in [-2i32, 2i32] {
                        let nj = q[j] + sj;
                        if nj < -max_odd || nj > max_odd {
                            continue;
                        }
                        let mut cand = q;
                        cand[i] = ni;
                        cand[j] = nj;
                        if norm2(cand) > r2_max {
                            continue;
                        }
                        let e = (v[0] - cand[0] as f64).powi(2)
                            + (v[1] - cand[1] as f64).powi(2)
                            + (v[2] - cand[2] as f64).powi(2)
                            + (v[3] - cand[3] as f64).powi(2);
                        if e < best_e - 1e-12 {
                            best_e = e;
                            q = cand;
                            improved = true;
                        }
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    (q, best_e)
}

/// Constrained Euclidean quantization into `H-Twist` under [`HTwistCosetConstraint`].
#[inline]
pub fn quantize_htwist_euclidean_constrained(
    v: [f64; 4],
    k_bits: u8,
    constraint: HTwistCosetConstraint,
) -> (HTwistSymbol, [f64; 4]) {
    let max_odd = (1i32 << k_bits) - 1;
    match constraint {
        HTwistCosetConstraint::Unrestricted => quantize_htwist_euclidean(v, k_bits),
        HTwistCosetConstraint::PureUntwistedZ4 => {
            let q0 = [
                round_odd(v[0], max_odd),
                round_odd(v[1], max_odd),
                round_odd(v[2], max_odd),
                round_odd(v[3], max_odd),
            ];
            (
                HTwistSymbol::from_odd_coords(q0, 0, k_bits),
                [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64],
            )
        }
        HTwistCosetConstraint::IdealCosetD4NoTwist => {
            let (q0, _) = quantize_odd_box_d4(v, max_odd);
            (
                HTwistSymbol::from_odd_coords(q0, 0, k_bits),
                [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64],
            )
        }
        HTwistCosetConstraint::IdealCosetD4 => {
            let (q0, e0) = quantize_odd_box_d4(v, max_odd);
            let vb = mul_beta_bar_div2(v);
            let (q1, e1_half) = quantize_odd_box_d4(vb, max_odd);
            // ||v - β q1||^2 = 2 * ||(β̄/2) v - q1||^2
            if e0 <= 2.0 * e1_half {
                (
                    HTwistSymbol::from_odd_coords(q0, 0, k_bits),
                    [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64],
                )
            } else {
                (
                    HTwistSymbol::from_odd_coords(q1, 1, k_bits),
                    mul_beta_f64(q1),
                )
            }
        }
        HTwistCosetConstraint::NormMod4Even => {
            assert!(k_bits >= 2, "NormMod4Even requires k_bits >= 2");
            let (q0, e0) = quantize_odd_box_norm_mod4(v, max_odd);
            let vb = mul_beta_bar_div2(v);
            let (q1, e1_half) = quantize_odd_box_norm_mod4(vb, max_odd);
            if e0 <= 2.0 * e1_half {
                (
                    HTwistSymbol::from_odd_coords(q0, 0, k_bits),
                    [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64],
                )
            } else {
                (
                    HTwistSymbol::from_odd_coords(q1, 1, k_bits),
                    mul_beta_f64(q1),
                )
            }
        }
        HTwistCosetConstraint::NormShellBall { max_norm_v } => {
            let (q0, e0) = quantize_odd_box_ball(v, max_odd, 4 * max_norm_v);
            let vb = mul_beta_bar_div2(v);
            let (q1, e1_half) = quantize_odd_box_ball(vb, max_odd, 2 * max_norm_v);
            if e0 <= 2.0 * e1_half {
                (
                    HTwistSymbol::from_odd_coords(q0, 0, k_bits),
                    [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64],
                )
            } else {
                (
                    HTwistSymbol::from_odd_coords(q1, 1, k_bits),
                    mul_beta_f64(q1),
                )
            }
        }
    }
}

/// Near-exact 4D Hessian-metric integer search on odd lattice `[-max_odd, +max_odd]^4`:
/// Runs Babai nearest-plane back-substitution through upper-triangular `R`, then searches
/// all 16 neighboring odd corners `(lo_i, hi_i)` around the Babai solution!
#[inline]
fn search_odd_metric(v: [f64; 4], r: &[[f64; 4]; 4], max_odd: i32) -> ([i32; 4], f64) {
    // 1. Babai nearest-plane from coordinate 3 down to 0
    let mut b = [0i32; 4];
    b[3] = round_odd(v[3], max_odd);
    let e3 = v[3] - b[3] as f64;

    let t2 = v[2] + (r[2][3] * e3) / r[2][2];
    b[2] = round_odd(t2, max_odd);
    let e2 = v[2] - b[2] as f64;

    let t1 = v[1] + (r[1][2] * e2 + r[1][3] * e3) / r[1][1];
    b[1] = round_odd(t1, max_odd);
    let e1 = v[1] - b[1] as f64;

    let t0 = v[0] + (r[0][1] * e1 + r[0][2] * e2 + r[0][3] * e3) / r[0][0];
    b[0] = round_odd(t0, max_odd);

    // 2. Build 2 nearest odd candidates per coordinate around the Babai solution (16 corners total!)
    let mut cands = [[0i32; 2]; 4];
    let ts = [t0, t1, t2, v[3]];
    for i in 0..4 {
        let base = b[i];
        let alt = if ts[i] >= base as f64 {
            (base + 2).min(max_odd)
        } else {
            (base - 2).max(-max_odd)
        };
        cands[i] = [base, alt];
    }

    let mut best_q = b;
    let mut best_d2 = f64::INFINITY;

    for &q3 in &cands[3] {
        let d3 = v[3] - q3 as f64;
        let z3 = r[3][3] * d3;
        let z3_2 = z3 * z3;
        if z3_2 >= best_d2 {
            continue;
        }
        for &q2 in &cands[2] {
            let d2 = v[2] - q2 as f64;
            let z2 = r[2][2] * d2 + r[2][3] * d3;
            let z23 = z3_2 + z2 * z2;
            if z23 >= best_d2 {
                continue;
            }
            for &q1 in &cands[1] {
                let d1 = v[1] - q1 as f64;
                let z1 = r[1][1] * d1 + r[1][2] * d2 + r[1][3] * d3;
                let z123 = z23 + z1 * z1;
                if z123 >= best_d2 {
                    continue;
                }
                for &q0 in &cands[0] {
                    let d0 = v[0] - q0 as f64;
                    let z0 = r[0][0] * d0 + r[0][1] * d1 + r[0][2] * d2 + r[0][3] * d3;
                    let total = z123 + z0 * z0;
                    if total < best_d2 {
                        best_d2 = total;
                        best_q = [q0, q1, q2, q3];
                    }
                }
            }
        }
    }

    // 3. Quick cyclic coordinate descent polish ONLY if Babai hit a clamp boundary
    if b[0].abs() == max_odd
        || b[1].abs() == max_odd
        || b[2].abs() == max_odd
        || b[3].abs() == max_odd
    {
        for coord in 0..4 {
            for step in [-2i32, 2i32] {
                let nq = best_q[coord] + step;
                if nq < -max_odd || nq > max_odd {
                    continue;
                }
                let mut cand = best_q;
                cand[coord] = nq;
                let diff = [
                    v[0] - cand[0] as f64,
                    v[1] - cand[1] as f64,
                    v[2] - cand[2] as f64,
                    v[3] - cand[3] as f64,
                ];
                let z = matvec_upper_4x4(r, diff);
                let d2 = dot4(z, z);
                if d2 < best_d2 - 1e-12 {
                    best_d2 = d2;
                    best_q = cand;
                }
            }
        }
    }

    (best_q, best_d2)
}

#[inline]
fn eval_metric_d2(v: [f64; 4], q: [i32; 4], r: &[[f64; 4]; 4]) -> f64 {
    let diff = [
        v[0] - q[0] as f64,
        v[1] - q[1] as f64,
        v[2] - q[2] as f64,
        v[3] - q[3] as f64,
    ];
    let z = matvec_upper_4x4(r, diff);
    dot4(z, z)
}

/// Near-exact 4D Hessian-metric integer search on odd lattice `[-max_odd, +max_odd]^4`
/// subject to a per-grid parity/ball constraint.
#[inline]
fn search_odd_metric_constrained(
    v: [f64; 4],
    r: &[[f64; 4]; 4],
    max_odd: i32,
    constraint: HTwistCosetConstraint,
    twist: u8,
) -> ([i32; 4], f64) {
    match constraint {
        HTwistCosetConstraint::Unrestricted | HTwistCosetConstraint::PureUntwistedZ4 => {
            search_odd_metric(v, r, max_odd)
        }
        HTwistCosetConstraint::IdealCosetD4 | HTwistCosetConstraint::IdealCosetD4NoTwist => {
            // Babai nearest-plane
            let mut b = [0i32; 4];
            b[3] = round_odd(v[3], max_odd);
            let e3 = v[3] - b[3] as f64;
            let t2 = v[2] + (r[2][3] * e3) / r[2][2];
            b[2] = round_odd(t2, max_odd);
            let e2 = v[2] - b[2] as f64;
            let t1 = v[1] + (r[1][2] * e2 + r[1][3] * e3) / r[1][1];
            b[1] = round_odd(t1, max_odd);
            let e1 = v[1] - b[1] as f64;
            let t0 = v[0] + (r[0][1] * e1 + r[0][2] * e2 + r[0][3] * e3) / r[0][0];
            b[0] = round_odd(t0, max_odd);

            // Guarantee BOTH parities exist per coordinate (even on clamp boundary)
            let ts = [t0, t1, t2, v[3]];
            let mut cands = [[0i32; 2]; 4];
            for i in 0..4 {
                cands[i] = [b[i], odd_alt_in_bounds(ts[i], b[i], max_odd)];
            }

            let mut best_q = b;
            let mut best_d2 = f64::INFINITY;
            for &q3 in &cands[3] {
                let p3 = ((q3 + max_odd) >> 1) & 1;
                let d3 = v[3] - q3 as f64;
                let z3 = r[3][3] * d3;
                let z3_2 = z3 * z3;
                if z3_2 >= best_d2 {
                    continue;
                }
                for &q2 in &cands[2] {
                    let p23 = p3 ^ (((q2 + max_odd) >> 1) & 1);
                    let d2 = v[2] - q2 as f64;
                    let z2 = r[2][2] * d2 + r[2][3] * d3;
                    let z23 = z3_2 + z2 * z2;
                    if z23 >= best_d2 {
                        continue;
                    }
                    for &q1 in &cands[1] {
                        let p123 = p23 ^ (((q1 + max_odd) >> 1) & 1);
                        let d1 = v[1] - q1 as f64;
                        let z1 = r[1][1] * d1 + r[1][2] * d2 + r[1][3] * d3;
                        let z123 = z23 + z1 * z1;
                        if z123 >= best_d2 {
                            continue;
                        }
                        for &q0 in &cands[0] {
                            let p0123 = p123 ^ (((q0 + max_odd) >> 1) & 1);
                            if p0123 != 0 {
                                continue;
                            }
                            let d0 = v[0] - q0 as f64;
                            let z0 = r[0][0] * d0 + r[0][1] * d1 + r[0][2] * d2 + r[0][3] * d3;
                            let total = z123 + z0 * z0;
                            if total < best_d2 {
                                best_d2 = total;
                                best_q = [q0, q1, q2, q3];
                            }
                        }
                    }
                }
            }

            // Pairwise parity-preserving polish if Babai hit boundary
            if b[0].abs() == max_odd
                || b[1].abs() == max_odd
                || b[2].abs() == max_odd
                || b[3].abs() == max_odd
            {
                for i in 0..4 {
                    for j in (i + 1)..4 {
                        for si in [-2i32, 2i32] {
                            let ni = best_q[i] + si;
                            if ni < -max_odd || ni > max_odd {
                                continue;
                            }
                            for sj in [-2i32, 2i32] {
                                let nj = best_q[j] + sj;
                                if nj < -max_odd || nj > max_odd {
                                    continue;
                                }
                                let mut cand = best_q;
                                cand[i] = ni;
                                cand[j] = nj;
                                let d2 = eval_metric_d2(v, cand, r);
                                if d2 < best_d2 - 1e-12 {
                                    best_d2 = d2;
                                    best_q = cand;
                                }
                            }
                        }
                    }
                }
            }
            (best_q, best_d2)
        }
        HTwistCosetConstraint::NormMod4Even => {
            // Babai nearest-plane
            let mut b = [0i32; 4];
            b[3] = round_odd(v[3], max_odd);
            let e3 = v[3] - b[3] as f64;
            let t2 = v[2] + (r[2][3] * e3) / r[2][2];
            b[2] = round_odd(t2, max_odd);
            let e2 = v[2] - b[2] as f64;
            let t1 = v[1] + (r[1][2] * e2 + r[1][3] * e3) / r[1][1];
            b[1] = round_odd(t1, max_odd);
            let e1 = v[1] - b[1] as f64;
            let t0 = v[0] + (r[0][1] * e1 + r[0][2] * e2 + r[0][3] * e3) / r[0][0];

            let cands = [
                nearest_odd_both_norm_mod4(t0, max_odd),
                nearest_odd_both_norm_mod4(t1, max_odd),
                nearest_odd_both_norm_mod4(t2, max_odd),
                nearest_odd_both_norm_mod4(v[3], max_odd),
            ];
            let mut best_q = [cands[0][0], cands[1][0], cands[2][0], cands[3][0]];
            let mut best_d2 = f64::INFINITY;
            for p3 in 0..2 {
                let q3 = cands[3][p3];
                let d3 = v[3] - q3 as f64;
                let z3 = r[3][3] * d3;
                let z3_2 = z3 * z3;
                if z3_2 >= best_d2 {
                    continue;
                }
                for p2 in 0..2 {
                    let q2 = cands[2][p2];
                    let d2 = v[2] - q2 as f64;
                    let z2 = r[2][2] * d2 + r[2][3] * d3;
                    let z23 = z3_2 + z2 * z2;
                    if z23 >= best_d2 {
                        continue;
                    }
                    for p1 in 0..2 {
                        let q1 = cands[1][p1];
                        let p0 = p1 ^ p2 ^ p3;
                        let q0 = cands[0][p0];
                        let d1 = v[1] - q1 as f64;
                        let z1 = r[1][1] * d1 + r[1][2] * d2 + r[1][3] * d3;
                        let d0 = v[0] - q0 as f64;
                        let z0 = r[0][0] * d0 + r[0][1] * d1 + r[0][2] * d2 + r[0][3] * d3;
                        let total = z23 + z1 * z1 + z0 * z0;
                        if total < best_d2 {
                            best_d2 = total;
                            best_q = [q0, q1, q2, q3];
                        }
                    }
                }
            }
            (best_q, best_d2)
        }
        HTwistCosetConstraint::NormShellBall { max_norm_v } => {
            let r2_max = if twist == 0 {
                4 * max_norm_v
            } else {
                2 * max_norm_v
            };
            if r2_max < 4 {
                return ([1, 1, 1, 1], f64::INFINITY);
            }
            let norm2 = |a: [i32; 4]| a[0] * a[0] + a[1] * a[1] + a[2] * a[2] + a[3] * a[3];
            let (q_unr, d2_unr) = search_odd_metric(v, r, max_odd);
            if norm2(q_unr) <= r2_max {
                return (q_unr, d2_unr);
            }
            // Start from Euclidean ball projection, then polish under exact R metric
            let (mut best_q, _) = quantize_odd_box_ball(v, max_odd, r2_max);
            let mut best_d2 = eval_metric_d2(v, best_q, r);
            // Also check shrinking the Babai solution inward
            let mut q_shr = q_unr;
            while norm2(q_shr) > r2_max {
                let mut bi = 0usize;
                let mut bnq = q_shr[0];
                let mut best_cost = f64::INFINITY;
                for i in 0..4 {
                    if q_shr[i].abs() <= 1 {
                        continue;
                    }
                    let nq = if q_shr[i] > 0 { q_shr[i] - 2 } else { q_shr[i] + 2 };
                    let mut cand = q_shr;
                    cand[i] = nq;
                    let dn = (q_shr[i] * q_shr[i] - nq * nq) as f64;
                    let cost = eval_metric_d2(v, cand, r) / dn;
                    if cost < best_cost {
                        best_cost = cost;
                        bi = i;
                        bnq = nq;
                    }
                }
                q_shr[bi] = bnq;
            }
            let d2_shr = eval_metric_d2(v, q_shr, r);
            if d2_shr < best_d2 {
                best_d2 = d2_shr;
                best_q = q_shr;
            }
            for _ in 0..3 {
                let mut improved = false;
                for i in 0..4 {
                    for step in [-2i32, 2i32] {
                        let nq = best_q[i] + step;
                        if nq < -max_odd || nq > max_odd {
                            continue;
                        }
                        let mut cand = best_q;
                        cand[i] = nq;
                        if norm2(cand) > r2_max {
                            continue;
                        }
                        let d2 = eval_metric_d2(v, cand, r);
                        if d2 < best_d2 - 1e-12 {
                            best_d2 = d2;
                            best_q = cand;
                            improved = true;
                        }
                    }
                }
                for i in 0..4 {
                    for j in (i + 1)..4 {
                        for si in [-2i32, 2i32] {
                            let ni = best_q[i] + si;
                            if ni < -max_odd || ni > max_odd {
                                continue;
                            }
                            for sj in [-2i32, 2i32] {
                                let nj = best_q[j] + sj;
                                if nj < -max_odd || nj > max_odd {
                                    continue;
                                }
                                let mut cand = best_q;
                                cand[i] = ni;
                                cand[j] = nj;
                                if norm2(cand) > r2_max {
                                    continue;
                                }
                                let d2 = eval_metric_d2(v, cand, r);
                                if d2 < best_d2 - 1e-12 {
                                    best_d2 = d2;
                                    best_q = cand;
                                    improved = true;
                                }
                            }
                        }
                    }
                }
                if !improved {
                    break;
                }
            }
            (best_q, best_d2)
        }
    }
}

#[inline]
fn quantize_htwist_metric_constrained(
    v: [f64; 4],
    k_bits: u8,
    m: &HTwistChunkMetric,
    constraint: HTwistCosetConstraint,
) -> (HTwistSymbol, [f64; 4]) {
    if matches!(constraint, HTwistCosetConstraint::Unrestricted) {
        return quantize_htwist_metric(v, k_bits, m);
    }
    let max_odd = (1i32 << k_bits) - 1;
    let (q0, d0) = search_odd_metric_constrained(v, &m.r0, max_odd, constraint, 0);
    if matches!(
        constraint,
        HTwistCosetConstraint::PureUntwistedZ4 | HTwistCosetConstraint::IdealCosetD4NoTwist
    ) {
        return (
            HTwistSymbol::from_odd_coords(q0, 0, k_bits),
            [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64],
        );
    }
    let vb = mul_beta_bar_div2(v);
    let (q1, d1) = search_odd_metric_constrained(vb, &m.r1, max_odd, constraint, 1);
    if d0 <= d1 {
        (
            HTwistSymbol::from_odd_coords(q0, 0, k_bits),
            [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64],
        )
    } else {
        (
            HTwistSymbol::from_odd_coords(q1, 1, k_bits),
            mul_beta_f64(q1),
        )
    }
}

#[inline]
fn quantize_htwist_metric(
    v: [f64; 4],
    k_bits: u8,
    m: &HTwistChunkMetric,
) -> (HTwistSymbol, [f64; 4]) {
    let max_odd = (1i32 << k_bits) - 1;
    let (q0, d0) = search_odd_metric(v, &m.r0, max_odd);
    let vb = mul_beta_bar_div2(v);
    let (q1, d1) = search_odd_metric(vb, &m.r1, max_odd);
    if d0 <= d1 {
        (
            HTwistSymbol::from_odd_coords(q0, 0, k_bits),
            [q0[0] as f64, q0[1] as f64, q0[2] as f64, q0[3] as f64],
        )
    } else {
        (
            HTwistSymbol::from_odd_coords(q1, 1, k_bits),
            mul_beta_f64(q1),
        )
    }
}

/// Round to IEEE 754 binary16 precision.
#[inline]
fn round_f16(v: f64) -> f64 {
    let bits = (v as f32).to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    let h: u16 = if exp <= 0 {
        if exp < -10 {
            sign as u16
        } else {
            (sign | ((mant | 0x0080_0000) >> (14 - exp))) as u16
        }
    } else if exp >= 31 {
        (sign | 0x7C00) as u16
    } else {
        let r = (mant + 0x0000_1000) >> 13;
        if r == 0x0400 {
            (sign | (((exp + 1) as u32) << 10)) as u16
        } else {
            (sign | ((exp as u32) << 10) | r) as u16
        }
    };
    let s2 = ((h as u32) & 0x8000) << 16;
    let e2 = ((h >> 10) & 0x1F) as i32;
    let m2 = (h & 0x03FF) as u32;
    if e2 == 0 {
        if m2 == 0 {
            return f32::from_bits(s2) as f64;
        }
        let mut m = m2;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(s2 | (((e + 127) as u32) << 23) | (m << 13)) as f64
    } else if e2 == 31 {
        f32::from_bits(s2 | 0x7F80_0000 | (m2 << 13)) as f64
    } else {
        f32::from_bits(s2 | (((e2 - 15 + 127) as u32) << 23) | (m2 << 13)) as f64
    }
}

fn calibrate_htwist_group_scale(
    ws: &[f64],
    h_diag: Option<&[f64]>,
    k_bits: u8,
    scale_mode: ScaleMode,
) -> f64 {
    calibrate_htwist_group_scale_constrained(
        ws,
        h_diag,
        k_bits,
        scale_mode,
        HTwistCosetConstraint::Unrestricted,
    )
}

fn calibrate_htwist_group_scale_constrained(
    ws: &[f64],
    h_diag: Option<&[f64]>,
    k_bits: u8,
    scale_mode: ScaleMode,
    constraint: HTwistCosetConstraint,
) -> f64 {
    let mut w_ss = 0.0;
    let mut h_sum = 0.0;
    let mut w_absmax = 0.0f64;
    for i in 0..ws.len() {
        let hi = h_diag.map(|d| d[i].max(1e-12)).unwrap_or(1.0);
        let aw = ws[i].abs();
        if aw > w_absmax {
            w_absmax = aw;
        }
        w_ss += hi * ws[i] * ws[i];
        h_sum += hi;
    }
    let rms = (w_ss / h_sum.max(1e-12)).sqrt();
    if rms < 1e-15 {
        return 0.0;
    }
    let max_odd = ((1i32 << k_bits) - 1) as f64;
    let eff_radius = match constraint {
        HTwistCosetConstraint::NormShellBall { max_norm_v } => {
            ((max_norm_v as f64).sqrt()).clamp(1.0, max_odd)
        }
        _ => max_odd,
    };
    let s0 = if k_bits == 1 {
        rms * 0.75
    } else {
        rms / (eff_radius * 0.42)
    };
    let chunks = ws.len() / 4;

    let mut best_scale = s0;
    let mut best_err = f64::INFINITY;
    let mut qs = Vec::with_capacity(chunks);

    match scale_mode {
        ScaleMode::RowFloat | ScaleMode::GroupFloat { .. } => {
            // Standard Gaussian grid PLUS absmax-anchored candidates for heavy-tailed / super-outlier
            // weight rows (e.g. OLMoE attention-sink cancellation rows where w_absmax >> 4 * rms!).
            let mut candidates = [0.0f64; 14];
            let mut n_cand = 0usize;
            for &mult in &[0.45, 0.58, 0.70, 0.82, 0.94, 1.06, 1.20, 1.38, 1.60] {
                candidates[n_cand] = s0 * mult;
                n_cand += 1;
            }
            let s_peak = w_absmax / eff_radius;
            if s_peak > s0 * 1.45 {
                for &pm in &[0.55, 0.70710678, 0.85, 1.0, 1.05] {
                    candidates[n_cand] = s_peak * pm;
                    n_cand += 1;
                }
            }
            for &s in &candidates[..n_cand] {
                let inv_s = 1.0 / s;
                let mut num = 0.0;
                let mut den = 0.0;
                qs.clear();
                for c in 0..chunks {
                    let v = [
                        ws[4 * c] * inv_s,
                        ws[4 * c + 1] * inv_s,
                        ws[4 * c + 2] * inv_s,
                        ws[4 * c + 3] * inv_s,
                    ];
                    let (_, q) = quantize_htwist_euclidean_constrained(v, k_bits, constraint);
                    qs.push(q);
                    for i in 0..4 {
                        let idx = 4 * c + i;
                        let hi = h_diag.map(|d| d[idx].max(1e-12)).unwrap_or(1.0);
                        num += hi * ws[idx] * q[i];
                        den += hi * q[i] * q[i];
                    }
                }
                if den > 1e-12 && num > 0.0 {
                    let s_opt = if matches!(scale_mode, ScaleMode::GroupFloat { .. }) {
                        round_f16(num / den).max(1e-7)
                    } else {
                        num / den
                    };
                    let mut err = 0.0;
                    for c in 0..chunks {
                        let q = qs[c];
                        for i in 0..4 {
                            let idx = 4 * c + i;
                            let hi = h_diag.map(|d| d[idx].max(1e-12)).unwrap_or(1.0);
                            let d = ws[idx] - q[i] * s_opt;
                            err += hi * d * d;
                        }
                    }
                    if err < best_err {
                        best_err = err;
                        best_scale = s_opt;
                    }
                }
            }
        }
        ScaleMode::PowerOfTwo | ScaleMode::GroupPowerOfTwo { .. } => {
            let e0 = s0.log2().round() as i32;
            for de in -2..=2 {
                let s = 2.0f64.powi(e0 + de);
                let inv_s = 1.0 / s;
                let mut err = 0.0;
                for c in 0..chunks {
                    let v = [
                        ws[4 * c] * inv_s,
                        ws[4 * c + 1] * inv_s,
                        ws[4 * c + 2] * inv_s,
                        ws[4 * c + 3] * inv_s,
                    ];
                    let (_, q) = quantize_htwist_euclidean_constrained(v, k_bits, constraint);
                    for i in 0..4 {
                        let idx = 4 * c + i;
                        let hi = h_diag.map(|d| d[idx].max(1e-12)).unwrap_or(1.0);
                        let d = ws[idx] - q[i] * s;
                        err += hi * d * d;
                    }
                }
                if err < best_err {
                    best_err = err;
                    best_scale = s;
                }
            }
        }
    }
    best_scale
}

/// Reusable pre-factorized Hessian + RHT signs + 4x4 Cholesky metrics shared across
/// projections that consume the same input activations (e.g., Q/K/V and Gate/Up!).
pub struct HTwistPreparedHessian {
    pub cols: usize,
    pub incoherence: IncoherenceMode,
    pub in_signs: Option<Vec<i8>>,
    pub h_diag: Vec<f64>,
    pub ldl: Block4Ldl,
    metrics: Vec<HTwistChunkMetric>,
}

impl HTwistPreparedHessian {
    pub fn prepare(
        hessian: &[f64],
        cols: usize,
        incoherence: IncoherenceMode,
        damp: f64,
        num_threads: usize,
    ) -> Self {
        let chunks = cols / 4;
        let (in_signs, h_rot) = match incoherence {
            IncoherenceMode::None => (None, hessian.to_vec()),
            IncoherenceMode::RightRht { block_size, seed } => {
                let signs = generate_rht_signs(cols, seed);
                let hr = transform_hessian_rht(hessian, cols, &signs, block_size);
                (Some(signs), hr)
            }
            IncoherenceMode::RightRhtPeriodic64 { mask } => {
                let signs = generate_rht_signs_from_mask64(cols, mask);
                let hr = transform_hessian_rht(hessian, cols, &signs, 64);
                (Some(signs), hr)
            }
            IncoherenceMode::TwoSidedRht {
                in_block_size,
                seed,
                ..
            } => {
                let signs = generate_rht_signs(cols, seed);
                let hr = transform_hessian_rht(hessian, cols, &signs, in_block_size);
                (Some(signs), hr)
            }
        };
        let h_diag: Vec<f64> = (0..cols).map(|i| h_rot[i * cols + i].max(1e-12)).collect();
        let ldl = Block4Ldl::factorize_par(&h_rot, cols, damp, num_threads);
        let metrics: Vec<HTwistChunkMetric> = (0..chunks)
            .map(|c| prepare_htwist_metric(&ldl.d_blocks[c]))
            .collect();
        Self {
            cols,
            incoherence,
            in_signs,
            h_diag,
            ldl,
            metrics,
        }
    }
}

/// Parallel multi-threaded `H-Twist` quantizer accepting an optional pre-factorized Hessian.
pub fn quantize_matrix_htwist_par(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    prepared_h: Option<&HTwistPreparedHessian>,
    config: &HTwistPtqConfig,
    num_threads: usize,
) -> HTwistLayer {
    quantize_matrix_htwist_constrained_par(
        w_orig,
        rows,
        cols,
        prepared_h,
        config,
        HTwistCosetConstraint::Unrestricted,
        num_threads,
    )
}

/// Parallel multi-threaded `H-Twist` quantizer with an explicit algebraic coset / Voronoi-boundary
/// constraint applied consistently during group-scale calibration AND inside the Block-4 LDLQ
/// error-feedback loop.
pub fn quantize_matrix_htwist_constrained_par(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    prepared_h: Option<&HTwistPreparedHessian>,
    config: &HTwistPtqConfig,
    constraint: HTwistCosetConstraint,
    num_threads: usize,
) -> HTwistLayer {
    assert_eq!(cols % 4, 0);
    assert!((1..=5).contains(&config.k_bits));
    let chunks = cols / 4;
    let eff_scale_mode = resolve_scale_mode_for_cols(config.scale_mode, cols);
    let group_chunks = match eff_scale_mode {
        ScaleMode::PowerOfTwo | ScaleMode::RowFloat => chunks,
        ScaleMode::GroupFloat { group_size } | ScaleMode::GroupPowerOfTwo { group_size } => {
            assert_eq!(cols % group_size, 0);
            group_size / 4
        }
    };
    let num_groups = chunks / group_chunks;
    let group_elems = group_chunks * 4;

    let in_signs = if let Some(ph) = prepared_h {
        ph.in_signs.clone()
    } else {
        match config.incoherence {
            IncoherenceMode::None => None,
            IncoherenceMode::RightRht { seed, .. }
            | IncoherenceMode::TwoSidedRht { seed, .. } => Some(generate_rht_signs(cols, seed)),
            IncoherenceMode::RightRhtPeriodic64 { mask } => {
                Some(generate_rht_signs_from_mask64(cols, mask))
            }
        }
    };

    let rht_block_size = match config.incoherence {
        IncoherenceMode::None => 0,
        IncoherenceMode::RightRht { block_size, .. } => block_size,
        IncoherenceMode::RightRhtPeriodic64 { .. } => 64,
        IncoherenceMode::TwoSidedRht { in_block_size, .. } => in_block_size,
    };

    let mut symbols = vec![HTwistSymbol::default(); rows * chunks];
    let mut group_scales = vec![1.0f64; rows * num_groups];

    let threads = num_threads.max(1).min(rows.max(1));
    let rows_per_t = (rows + threads - 1) / threads;
    let signs_ref = in_signs.as_deref();
    let use_ldlq = config.use_ldlq && prepared_h.is_some();

    std::thread::scope(|s| {
        let mut sym_rest = symbols.as_mut_slice();
        let mut sc_rest = group_scales.as_mut_slice();
        for t in 0..threads {
            let r0 = t * rows_per_t;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + rows_per_t).min(rows);
            let count = r1 - r0;
            let (sym_chunk, next_sym) = sym_rest.split_at_mut(count * chunks);
            sym_rest = next_sym;
            let (sc_chunk, next_sc) = sc_rest.split_at_mut(count * num_groups);
            sc_rest = next_sc;

            s.spawn(move || {
                const ROW_BATCH: usize = 64;
                if use_ldlq {
                    let ph = prepared_h.unwrap();
                    let mut b_start = 0usize;
                    while b_start < count {
                        let b_len = (count - b_start).min(ROW_BATCH);
                        let mut w_orig_blk = vec![0.0f64; b_len * cols];
                        let mut w_work_blk = vec![0.0f64; b_len * cols];
                        let mut gscales_blk = vec![1.0f64; b_len * num_groups];

                        for lr in 0..b_len {
                            let r = r0 + b_start + lr;
                            let dst_o = &mut w_orig_blk[lr * cols..(lr + 1) * cols];
                            dst_o.copy_from_slice(&w_orig[r * cols..(r + 1) * cols]);
                            if let Some(sg) = signs_ref {
                                apply_rht_forward_f64(dst_o, sg, rht_block_size);
                            }
                            w_work_blk[lr * cols..(lr + 1) * cols].copy_from_slice(dst_o);
                            for g in 0..num_groups {
                                gscales_blk[lr * num_groups + g] =
                                    calibrate_htwist_group_scale_constrained(
                                        &dst_o[g * group_elems..(g + 1) * group_elems],
                                        Some(&ph.h_diag[g * group_elems..(g + 1) * group_elems]),
                                        config.k_bits,
                                        eff_scale_mode,
                                        constraint,
                                    );
                            }
                        }

                        let mut g_num = vec![0.0f64; b_len * num_groups];
                        let mut g_den = vec![0.0f64; b_len * num_groups];
                        let mut ec_blk = vec![[0.0f64; 4]; b_len];

                        // Column-outer batched LDLQ: reads each L_{c,i} block ONCE for all 64 rows!
                        for c in (0..chunks).rev() {
                            let g = c / group_chunks;
                            let dc = &ph.ldl.d_blocks[c];
                            let mc = &ph.metrics[c];

                            for lr in 0..b_len {
                                let scale = gscales_blk[lr * num_groups + g];
                                let inv_s = if scale > 1e-15 { 1.0 / scale } else { 0.0 };
                                let off = lr * cols + 4 * c;
                                let w_tilde = [
                                    w_work_blk[off],
                                    w_work_blk[off + 1],
                                    w_work_blk[off + 2],
                                    w_work_blk[off + 3],
                                ];
                                let target = [
                                    w_tilde[0] * inv_s,
                                    w_tilde[1] * inv_s,
                                    w_tilde[2] * inv_s,
                                    w_tilde[3] * inv_s,
                                ];
                                let (sym, q) = quantize_htwist_metric_constrained(
                                    target,
                                    config.k_bits,
                                    mc,
                                    constraint,
                                );
                                sym_chunk[(b_start + lr) * chunks + c] = sym;

                                // Accumulate local D_c scale update
                                let mut gn = 0.0;
                                let mut gd = 0.0;
                                for i in 0..4 {
                                    let dq = dc[i][0] * q[0]
                                        + dc[i][1] * q[1]
                                        + dc[i][2] * q[2]
                                        + dc[i][3] * q[3];
                                    gn += w_tilde[i] * dq;
                                    gd += q[i] * dq;
                                }
                                g_num[lr * num_groups + g] += gn;
                                g_den[lr * num_groups + g] += gd;

                                ec_blk[lr] = [
                                    w_orig_blk[off] - q[0] * scale,
                                    w_orig_blk[off + 1] - q[1] * scale,
                                    w_orig_blk[off + 2] - q[2] * scale,
                                    w_orig_blk[off + 3] - q[3] * scale,
                                ];
                            }

                            // Propagate chunk c error to all earlier chunks i < c, loading L_{c,i} ONCE!
                            for i in 0..c {
                                let lci = ph.ldl.l_block(c, i);
                                let l00 = lci[0][0]; let l01 = lci[0][1]; let l02 = lci[0][2]; let l03 = lci[0][3];
                                let l10 = lci[1][0]; let l11 = lci[1][1]; let l12 = lci[1][2]; let l13 = lci[1][3];
                                let l20 = lci[2][0]; let l21 = lci[2][1]; let l22 = lci[2][2]; let l23 = lci[2][3];
                                let l30 = lci[3][0]; let l31 = lci[3][1]; let l32 = lci[3][2]; let l33 = lci[3][3];
                                for lr in 0..b_len {
                                    let e = ec_blk[lr];
                                    let dst = &mut w_work_blk[lr * cols + 4 * i..lr * cols + 4 * i + 4];
                                    dst[0] += l00 * e[0] + l10 * e[1] + l20 * e[2] + l30 * e[3];
                                    dst[1] += l01 * e[0] + l11 * e[1] + l21 * e[2] + l31 * e[3];
                                    dst[2] += l02 * e[0] + l12 * e[1] + l22 * e[2] + l32 * e[3];
                                    dst[3] += l03 * e[0] + l13 * e[1] + l23 * e[2] + l33 * e[3];
                                }
                            }
                        }

                        // Store final refined group scales (clamped to prevent LDLQ feedback overshoot at low K)
                        for lr in 0..b_len {
                            let dst_sc = &mut sc_chunk[(b_start + lr) * num_groups..(b_start + lr + 1) * num_groups];
                            for g in 0..num_groups {
                                let idx = lr * num_groups + g;
                                let s_init = gscales_blk[idx];
                                let mut s_final = s_init;
                                if s_init > 1e-15 && g_den[idx] > 1e-12 && g_num[idx] > 0.0 {
                                    let raw_opt = g_num[idx] / g_den[idx];
                                    let s_opt = if config.k_bits >= 4 {
                                        raw_opt
                                    } else {
                                        raw_opt.clamp(s_init * 0.80, s_init * 1.25)
                                    };
                                    s_final = match eff_scale_mode {
                                        ScaleMode::GroupFloat { .. } => round_f16(s_opt).max(1e-7),
                                        ScaleMode::GroupPowerOfTwo { .. } | ScaleMode::PowerOfTwo => {
                                            2.0f64.powi(s_opt.log2().round() as i32)
                                        }
                                        ScaleMode::RowFloat => s_opt,
                                    };
                                }
                                dst_sc[g] = s_final;
                            }
                        }
                        b_start += b_len;
                    }
                } else {
                    let mut w_row = vec![0.0f64; cols];
                    for local_r in 0..count {
                        let r = r0 + local_r;
                        w_row.copy_from_slice(&w_orig[r * cols..(r + 1) * cols]);
                        if let Some(sg) = signs_ref {
                            apply_rht_forward_f64(&mut w_row, sg, rht_block_size);
                        }
                        let mut gscales = vec![1.0f64; num_groups];
                        for g in 0..num_groups {
                            gscales[g] = calibrate_htwist_group_scale_constrained(
                                &w_row[g * group_elems..(g + 1) * group_elems],
                                prepared_h.map(|ph| &ph.h_diag[g * group_elems..(g + 1) * group_elems]),
                                config.k_bits,
                                eff_scale_mode,
                                constraint,
                            );
                        }
                        for c in 0..chunks {
                            let sc = gscales[c / group_chunks];
                            let inv_s = if sc > 1e-15 { 1.0 / sc } else { 0.0 };
                            let v = [
                                w_row[4 * c] * inv_s,
                                w_row[4 * c + 1] * inv_s,
                                w_row[4 * c + 2] * inv_s,
                                w_row[4 * c + 3] * inv_s,
                            ];
                            let (sym, _) =
                                quantize_htwist_euclidean_constrained(v, config.k_bits, constraint);
                            sym_chunk[local_r * chunks + c] = sym;
                        }
                        sc_chunk[local_r * num_groups..(local_r + 1) * num_groups]
                            .copy_from_slice(&gscales);
                    }
                }
            });
        }
    });

    HTwistLayer {
        rows,
        cols,
        chunks,
        k_bits: config.k_bits,
        symbols,
        group_chunks,
        num_groups,
        group_scales,
        scale_mode: eff_scale_mode,
        in_signs,
        incoherence: config.incoherence,
    }
}

/// Fast diagonal-imatrix-weighted parallel `H-Twist` quantizer (`O(rows * cols)`, zero Cholesky).
///
/// Accepts per-input-channel activation energies `imatrix_diag` (`len == cols`, e.g., from a
/// precomputed `llama.cpp` `.imatrix` GGUF or `.dat` file). When RHT is active with block size `B`,
/// computes the exact rotated diagonal `(Q diag(s) Q^T)_kk = mean_{j in block(k)} s_j` so every
/// 128-weight scale group weights its constituent RHT blocks accurately.
pub fn quantize_matrix_htwist_imatrix_par(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    imatrix_diag: &[f64],
    config: &HTwistPtqConfig,
    num_threads: usize,
) -> HTwistLayer {
    assert_eq!(cols % 4, 0);
    assert_eq!(imatrix_diag.len(), cols);
    assert!((1..=5).contains(&config.k_bits));
    let chunks = cols / 4;
    let eff_scale_mode = resolve_scale_mode_for_cols(config.scale_mode, cols);
    let group_chunks = match eff_scale_mode {
        ScaleMode::PowerOfTwo | ScaleMode::RowFloat => chunks,
        ScaleMode::GroupFloat { group_size } | ScaleMode::GroupPowerOfTwo { group_size } => {
            assert_eq!(cols % group_size, 0);
            group_size / 4
        }
    };
    let num_groups = chunks / group_chunks;
    let group_elems = group_chunks * 4;

    let in_signs = match config.incoherence {
        IncoherenceMode::None => None,
        IncoherenceMode::RightRht { seed, .. }
        | IncoherenceMode::TwoSidedRht { seed, .. } => Some(generate_rht_signs(cols, seed)),
        IncoherenceMode::RightRhtPeriodic64 { mask } => {
            Some(generate_rht_signs_from_mask64(cols, mask))
        }
    };
    let rht_block_size = match config.incoherence {
        IncoherenceMode::None => 0,
        IncoherenceMode::RightRht { block_size, .. } => block_size,
        IncoherenceMode::RightRhtPeriodic64 { .. } => 64,
        IncoherenceMode::TwoSidedRht { in_block_size, .. } => in_block_size,
    };

    // Exact diagonal of Q diag(s) Q^T for block-FWHT Q: average of s within each RHT block.
    let h_diag_rot: Vec<f64> = if rht_block_size > 0 {
        let mut rot = vec![1.0f64; cols];
        for (dst_b, src_b) in rot
            .chunks_exact_mut(rht_block_size)
            .zip(imatrix_diag.chunks_exact(rht_block_size))
        {
            let mean = (src_b.iter().map(|&v| v.max(0.0)).sum::<f64>() / rht_block_size as f64)
                .max(1e-12);
            dst_b.fill(mean);
        }
        rot
    } else {
        imatrix_diag.iter().map(|&v| v.max(1e-12)).collect()
    };

    let mut symbols = vec![HTwistSymbol::default(); rows * chunks];
    let mut group_scales = vec![1.0f64; rows * num_groups];

    let threads = num_threads.max(1).min(rows.max(1));
    let rows_per_t = (rows + threads - 1) / threads;
    let signs_ref = in_signs.as_deref();
    let h_ref = h_diag_rot.as_slice();

    std::thread::scope(|s| {
        let mut sym_rest = symbols.as_mut_slice();
        let mut sc_rest = group_scales.as_mut_slice();
        for t in 0..threads {
            let r0 = t * rows_per_t;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + rows_per_t).min(rows);
            let count = r1 - r0;
            let (sym_chunk, next_sym) = sym_rest.split_at_mut(count * chunks);
            sym_rest = next_sym;
            let (sc_chunk, next_sc) = sc_rest.split_at_mut(count * num_groups);
            sc_rest = next_sc;

            s.spawn(move || {
                let mut w_row = vec![0.0f64; cols];
                let mut gscales = vec![1.0f64; num_groups];
                for local_r in 0..count {
                    let r = r0 + local_r;
                    w_row.copy_from_slice(&w_orig[r * cols..(r + 1) * cols]);
                    if let Some(sg) = signs_ref {
                        apply_rht_forward_f64(&mut w_row, sg, rht_block_size);
                    }
                    for g in 0..num_groups {
                        gscales[g] = calibrate_htwist_group_scale(
                            &w_row[g * group_elems..(g + 1) * group_elems],
                            Some(&h_ref[g * group_elems..(g + 1) * group_elems]),
                            config.k_bits,
                            eff_scale_mode,
                        );
                    }
                    for c in 0..chunks {
                        let sc = gscales[c / group_chunks];
                        let inv_s = if sc > 1e-15 { 1.0 / sc } else { 0.0 };
                        let v = [
                            w_row[4 * c] * inv_s,
                            w_row[4 * c + 1] * inv_s,
                            w_row[4 * c + 2] * inv_s,
                            w_row[4 * c + 3] * inv_s,
                        ];
                        let (sym, _) = quantize_htwist_euclidean(v, config.k_bits);
                        sym_chunk[local_r * chunks + c] = sym;
                    }
                    sc_chunk[local_r * num_groups..(local_r + 1) * num_groups]
                        .copy_from_slice(&gscales);
                }
            });
        }
    });

    HTwistLayer {
        rows,
        cols,
        chunks,
        k_bits: config.k_bits,
        symbols,
        group_chunks,
        num_groups,
        group_scales,
        scale_mode: eff_scale_mode,
        in_signs,
        incoherence: config.incoherence,
    }
}

/// Exact 1D lower-convex-hull lookup table for joint multi-rate nested `H-Twist` quantization.
///
/// Minimizes `E(u; v) = sum_k w_k * (v - q_eff(u, k))^2` over `u in 0..2^k_max`, where
/// `q_eff(u, k) = (2 * (u >> (k_max - k)) - (2^k - 1)) * 2^(k_max - k)` is the exact zero-byte
/// bit-plane-truncated value at sub-rate `k` (with shared scale `s_k = 2^(k_max - k) * s_parent`).
#[derive(Clone, Debug)]
struct Joint1DHull {
    k_max: u8,
    w_sum: f64,
    /// Active `(q_max_odd, a_u, b_u)` entries on the lower envelope, ordered by increasing slope.
    hull_q: Vec<i32>,
    hull_a: Vec<f64>,
    hull_b: Vec<f64>,
    /// Transition breakpoints `x_split[i]` (`len == hull_u.len().saturating_sub(1)`):
    /// entry `i` is optimal iff `v <= x_split[i]` (and `v >= x_split[i - 1]`).
    splits: Vec<f64>,
    /// Precomputed `(k_sub, weight)` list normalized for closed-form scale refinement.
    rates_weights: Vec<(u8, f64)>,
}

impl Joint1DHull {
    fn new(k_max: u8, rates_weights: &[(u8, f64)]) -> Self {
        assert!((2..=5).contains(&k_max));
        assert!(!rates_weights.is_empty());
        let w_sum: f64 = rates_weights.iter().map(|&(_, w)| w).sum();
        assert!(w_sum > 0.0, "rates_weights sum must be > 0");
        let n_levels = 1usize << k_max;
        let max_odd = (1i32 << k_max) - 1;

        let mut cand_q = Vec::with_capacity(n_levels);
        let mut cand_a = Vec::with_capacity(n_levels);
        let mut cand_b = Vec::with_capacity(n_levels);

        for u in 0..n_levels {
            let mut a = 0.0f64;
            let mut b = 0.0f64;
            for &(k_sub, wk) in rates_weights {
                assert!(k_sub >= 1 && k_sub <= k_max);
                let shift = (k_max - k_sub) as u32;
                let u_sub = (u >> shift) as i32;
                let sub_max = (1i32 << k_sub) - 1;
                let q_eff = ((2 * u_sub - sub_max) << shift) as f64;
                a += wk * q_eff;
                b += wk * q_eff * q_eff;
            }
            cand_q.push(2 * (u as i32) - max_odd);
            cand_a.push(a);
            cand_b.push(b);
        }

        // Build exact lower convex hull of lines y_u(v) = B_u - 2 * A_u * v.
        // Because A_u is non-decreasing in u, slopes m_u = -2 * A_u are non-increasing.
        let mut hull_q: Vec<i32> = Vec::with_capacity(n_levels);
        let mut hull_a: Vec<f64> = Vec::with_capacity(n_levels);
        let mut hull_b: Vec<f64> = Vec::with_capacity(n_levels);
        let mut splits: Vec<f64> = Vec::with_capacity(n_levels);

        for i in 0..n_levels {
            let ai = cand_a[i];
            let bi = cand_b[i];
            // Handle duplicate A_u (possible if w_{k_max} == 0): keep lower B_u.
            if let Some(&last_a) = hull_a.last() {
                if (ai - last_a).abs() < 1e-12 {
                    if bi < *hull_b.last().unwrap() {
                        hull_q.pop();
                        hull_a.pop();
                        hull_b.pop();
                        splits.pop();
                    } else {
                        continue;
                    }
                }
            }
            while !hull_q.is_empty() {
                let a_prev = *hull_a.last().unwrap();
                let b_prev = *hull_b.last().unwrap();
                // Intersection of B_prev - 2*A_prev*v == B_i - 2*A_i*v => v = (B_i - B_prev) / (2*(A_i - A_prev))
                let x_int = (bi - b_prev) / (2.0 * (ai - a_prev));
                if let Some(&prev_split) = splits.last() {
                    if x_int <= prev_split {
                        hull_q.pop();
                        hull_a.pop();
                        hull_b.pop();
                        splits.pop();
                        continue;
                    }
                }
                splits.push(x_int);
                break;
            }
            hull_q.push(cand_q[i]);
            hull_a.push(ai);
            hull_b.push(bi);
        }

        Self {
            k_max,
            w_sum,
            hull_q,
            hull_a,
            hull_b,
            splits,
            rates_weights: rates_weights.to_vec(),
        }
    }

    /// Exact O(log M) 1D optimal multi-rate quantization returning `(q_max_odd, min_error)`.
    #[inline(always)]
    fn quantize_1d(&self, v: f64) -> (i32, f64) {
        let idx = self.splits.partition_point(|&sp| sp < v);
        let q = self.hull_q[idx];
        let a = self.hull_a[idx];
        let b = self.hull_b[idx];
        let err = self.w_sum * v * v - 2.0 * a * v + b;
        (q, err)
    }

    /// Exact 4D multi-rate Euclidean quantization into `H-Twist` using the 1D lower convex hull.
    /// Returns `(sym, q_coords, twist)`.
    #[inline(always)]
    fn quantize_4d(&self, v: [f64; 4]) -> (HTwistSymbol, [i32; 4], u8) {
        let (q0_0, e0_0) = self.quantize_1d(v[0]);
        let (q0_1, e0_1) = self.quantize_1d(v[1]);
        let (q0_2, e0_2) = self.quantize_1d(v[2]);
        let (q0_3, e0_3) = self.quantize_1d(v[3]);
        let e0 = e0_0 + e0_1 + e0_2 + e0_3;

        let vb = mul_beta_bar_div2(v);
        let (q1_0, e1_0) = self.quantize_1d(vb[0]);
        let (q1_1, e1_1) = self.quantize_1d(vb[1]);
        let (q1_2, e1_2) = self.quantize_1d(vb[2]);
        let (q1_3, e1_3) = self.quantize_1d(vb[3]);
        // ||v - beta * q||^2 = 2 * ||(beta_bar/2)*v - q||^2
        let e1 = 2.0 * (e1_0 + e1_1 + e1_2 + e1_3);

        if e0 <= e1 {
            let q0 = [q0_0, q0_1, q0_2, q0_3];
            (HTwistSymbol::from_odd_coords(q0, 0, self.k_max), q0, 0)
        } else {
            let q1 = [q1_0, q1_1, q1_2, q1_3];
            (HTwistSymbol::from_odd_coords(q1, 1, self.k_max), q1, 1)
        }
    }

    /// Decode the truncated effective 4-vector `q_eff` in `s_parent` units for a given `(q_coords, twist)` at sub-rate `k_sub`.
    #[inline(always)]
    fn effective_vec_at(&self, q_coords: [i32; 4], twist: u8, k_sub: u8) -> [f64; 4] {
        let max_odd = (1i32 << self.k_max) - 1;
        let shift = (self.k_max - k_sub) as u32;
        let sub_max = (1i32 << k_sub) - 1;
        let mut qe = [0i32; 4];
        for i in 0..4 {
            let u = (q_coords[i] + max_odd) >> 1;
            let u_sub = u >> shift;
            qe[i] = (2 * u_sub - sub_max) << shift;
        }
        if twist == 0 {
            [qe[0] as f64, qe[1] as f64, qe[2] as f64, qe[3] as f64]
        } else {
            mul_beta_f64(qe)
        }
    }
}

fn calibrate_htwist_nested_group_scale(
    ws: &[f64],
    h_diag: Option<&[f64]>,
    hull: &Joint1DHull,
    scale_mode: ScaleMode,
) -> f64 {
    let mut w_ss = 0.0;
    let mut h_sum = 0.0;
    let mut w_absmax = 0.0f64;
    for i in 0..ws.len() {
        let hi = h_diag.map(|d| d[i].max(1e-12)).unwrap_or(1.0);
        let aw = ws[i].abs();
        if aw > w_absmax {
            w_absmax = aw;
        }
        w_ss += hi * ws[i] * ws[i];
        h_sum += hi;
    }
    let rms = (w_ss / h_sum.max(1e-12)).sqrt();
    if rms < 1e-15 {
        return 0.0;
    }
    let max_odd = ((1i32 << hull.k_max) - 1) as f64;
    let s0 = rms / (max_odd * 0.42);
    let chunks = ws.len() / 4;

    let mut candidates = [0.0f64; 14];
    let mut n_cand = 0usize;
    for &mult in &[0.45, 0.58, 0.70, 0.82, 0.94, 1.06, 1.20, 1.38, 1.60] {
        candidates[n_cand] = s0 * mult;
        n_cand += 1;
    }
    let s_peak = w_absmax / max_odd;
    if s_peak > s0 * 1.40 {
        for &pm in &[0.55, 0.70710678, 0.85, 1.0, 1.05] {
            candidates[n_cand] = s_peak * pm;
            n_cand += 1;
        }
    }

    let mut best_scale = s0;
    let mut best_err = f64::INFINITY;
    let mut q_buf: Vec<([i32; 4], u8)> = Vec::with_capacity(chunks);

    for &s in &candidates[..n_cand] {
        let inv_s = 1.0 / s;
        let mut num = 0.0;
        let mut den = 0.0;
        q_buf.clear();
        for c in 0..chunks {
            let v = [
                ws[4 * c] * inv_s,
                ws[4 * c + 1] * inv_s,
                ws[4 * c + 2] * inv_s,
                ws[4 * c + 3] * inv_s,
            ];
            let (_, qc, tw) = hull.quantize_4d(v);
            q_buf.push((qc, tw));
            for &(k_sub, wk) in &hull.rates_weights {
                let qe = hull.effective_vec_at(qc, tw, k_sub);
                for i in 0..4 {
                    let idx = 4 * c + i;
                    let hi = h_diag.map(|d| d[idx].max(1e-12)).unwrap_or(1.0);
                    let w_hi = hi * wk;
                    num += w_hi * ws[idx] * qe[i];
                    den += w_hi * qe[i] * qe[i];
                }
            }
        }
        if den > 1e-12 && num > 0.0 {
            let s_opt = match scale_mode {
                ScaleMode::GroupFloat { .. } => round_f16(num / den).max(1e-7),
                ScaleMode::GroupPowerOfTwo { .. } | ScaleMode::PowerOfTwo => {
                    2.0f64.powi((num / den).log2().round() as i32)
                }
                ScaleMode::RowFloat => num / den,
            };
            let mut err = 0.0;
            for c in 0..chunks {
                let (qc, tw) = q_buf[c];
                for &(k_sub, wk) in &hull.rates_weights {
                    let qe = hull.effective_vec_at(qc, tw, k_sub);
                    for i in 0..4 {
                        let idx = 4 * c + i;
                        let hi = h_diag.map(|d| d[idx].max(1e-12)).unwrap_or(1.0);
                        let d = ws[idx] - qe[i] * s_opt;
                        err += hi * wk * d * d;
                    }
                }
            }
            if err < best_err {
                best_err = err;
                best_scale = s_opt;
            }
        }
    }
    best_scale
}

/// Joint Multi-Rate Nested `H-Twist` PTQ (`H4 ⊃ H2`, `H4 ⊃ H3 ⊃ H2`, or `H5 ⊃ H4 ⊃ H3`).
///
/// Produces a standard `HTwistLayer` at `config.k_bits` (`k_max`) with **zero** extra scale overhead
/// (`s_sub = 2^(k_max - k_sub) * s_parent`), where every symbol and FP16 group scale is jointly
/// optimized via the exact 1D lower convex hull over `rates_weights` (e.g., `&[(4, 0.70), (2, 0.30)]`
/// for `H4 ⊃ H2` or `&[(5, 0.50), (4, 0.30), (3, 0.20)]` for `H5 ⊃ H4 ⊃ H3`).
///
/// Accepts an optional diagonal activation importance vector `imatrix_diag` (`len == cols`).
pub fn quantize_matrix_htwist_nested_par(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    rates_weights: &[(u8, f64)],
    imatrix_diag: Option<&[f64]>,
    config: &HTwistPtqConfig,
    num_threads: usize,
) -> HTwistLayer {
    assert_eq!(cols % 4, 0);
    assert!((2..=5).contains(&config.k_bits));
    if let Some(im) = imatrix_diag {
        assert_eq!(im.len(), cols);
    }
    let chunks = cols / 4;
    let eff_scale_mode = resolve_scale_mode_for_cols(config.scale_mode, cols);
    let group_chunks = match eff_scale_mode {
        ScaleMode::PowerOfTwo | ScaleMode::RowFloat => chunks,
        ScaleMode::GroupFloat { group_size } | ScaleMode::GroupPowerOfTwo { group_size } => {
            assert_eq!(cols % group_size, 0);
            group_size / 4
        }
    };
    let num_groups = chunks / group_chunks;
    let group_elems = group_chunks * 4;

    let in_signs = match config.incoherence {
        IncoherenceMode::None => None,
        IncoherenceMode::RightRht { seed, .. }
        | IncoherenceMode::TwoSidedRht { seed, .. } => Some(generate_rht_signs(cols, seed)),
        IncoherenceMode::RightRhtPeriodic64 { mask } => {
            Some(generate_rht_signs_from_mask64(cols, mask))
        }
    };
    let rht_block_size = match config.incoherence {
        IncoherenceMode::None => 0,
        IncoherenceMode::RightRht { block_size, .. } => block_size,
        IncoherenceMode::RightRhtPeriodic64 { .. } => 64,
        IncoherenceMode::TwoSidedRht { in_block_size, .. } => in_block_size,
    };

    let h_diag_rot: Option<Vec<f64>> = imatrix_diag.map(|im| {
        if rht_block_size > 0 {
            let mut rot = vec![1.0f64; cols];
            for (dst_b, src_b) in rot
                .chunks_exact_mut(rht_block_size)
                .zip(im.chunks_exact(rht_block_size))
            {
                let mean = (src_b.iter().map(|&v| v.max(0.0)).sum::<f64>()
                    / rht_block_size as f64)
                    .max(1e-12);
                dst_b.fill(mean);
            }
            rot
        } else {
            im.iter().map(|&v| v.max(1e-12)).collect()
        }
    });

    let hull = Joint1DHull::new(config.k_bits, rates_weights);
    let mut symbols = vec![HTwistSymbol::default(); rows * chunks];
    let mut group_scales = vec![1.0f64; rows * num_groups];

    let threads = num_threads.max(1).min(rows.max(1));
    let rows_per_t = (rows + threads - 1) / threads;
    let signs_ref = in_signs.as_deref();
    let h_ref = h_diag_rot.as_deref();
    let hull_ref = &hull;

    std::thread::scope(|s| {
        let mut sym_rest = symbols.as_mut_slice();
        let mut sc_rest = group_scales.as_mut_slice();
        for t in 0..threads {
            let r0 = t * rows_per_t;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + rows_per_t).min(rows);
            let count = r1 - r0;
            let (sym_chunk, next_sym) = sym_rest.split_at_mut(count * chunks);
            sym_rest = next_sym;
            let (sc_chunk, next_sc) = sc_rest.split_at_mut(count * num_groups);
            sc_rest = next_sc;

            s.spawn(move || {
                let mut w_row = vec![0.0f64; cols];
                let mut gscales = vec![1.0f64; num_groups];
                for local_r in 0..count {
                    let r = r0 + local_r;
                    w_row.copy_from_slice(&w_orig[r * cols..(r + 1) * cols]);
                    if let Some(sg) = signs_ref {
                        apply_rht_forward_f64(&mut w_row, sg, rht_block_size);
                    }
                    for g in 0..num_groups {
                        gscales[g] = calibrate_htwist_nested_group_scale(
                            &w_row[g * group_elems..(g + 1) * group_elems],
                            h_ref.map(|hr| &hr[g * group_elems..(g + 1) * group_elems]),
                            hull_ref,
                            eff_scale_mode,
                        );
                    }
                    for c in 0..chunks {
                        let sc = gscales[c / group_chunks];
                        let inv_s = if sc > 1e-15 { 1.0 / sc } else { 0.0 };
                        let v = [
                            w_row[4 * c] * inv_s,
                            w_row[4 * c + 1] * inv_s,
                            w_row[4 * c + 2] * inv_s,
                            w_row[4 * c + 3] * inv_s,
                        ];
                        let (sym, _, _) = hull_ref.quantize_4d(v);
                        sym_chunk[local_r * chunks + c] = sym;
                    }
                    sc_chunk[local_r * num_groups..(local_r + 1) * num_groups]
                        .copy_from_slice(&gscales);
                }
            });
        }
    });

    HTwistLayer {
        rows,
        cols,
        chunks,
        k_bits: config.k_bits,
        symbols,
        group_chunks,
        num_groups,
        group_scales,
        scale_mode: eff_scale_mode,
        in_signs,
        incoherence: config.incoherence,
    }
}

/// Quantize a `[rows x cols]` weight matrix into Twindragon v0.2 `H-Twist`.
pub fn quantize_matrix_htwist(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    config: &HTwistPtqConfig,
) -> HTwistLayer {
    quantize_matrix_htwist_constrained(
        w_orig,
        rows,
        cols,
        hessian,
        config,
        HTwistCosetConstraint::Unrestricted,
    )
}

/// Quantize a `[rows x cols]` weight matrix into `H-Twist` under an explicit
/// [`HTwistCosetConstraint`].
pub fn quantize_matrix_htwist_constrained(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    config: &HTwistPtqConfig,
    constraint: HTwistCosetConstraint,
) -> HTwistLayer {
    let prepared = if config.use_ldlq {
        hessian.map(|h| {
            HTwistPreparedHessian::prepare(h, cols, config.incoherence, config.hessian_damp, 4)
        })
    } else {
        None
    };
    quantize_matrix_htwist_constrained_par(
        w_orig,
        rows,
        cols,
        prepared.as_ref(),
        config,
        constraint,
        4,
    )
}

impl HTwistLayer {
    pub fn bits_per_weight(&self) -> f64 {
        self.effective_bits_per_weight(HTwistCosetConstraint::Unrestricted)
    }

    /// True effective fixed-length bits per weight for a given [`HTwistCosetConstraint`],
    /// including all scale metadata (`log2(|C|)/4 + meta_bits/cols`).
    pub fn effective_bits_per_weight(&self, constraint: HTwistCosetConstraint) -> f64 {
        let base_bits_per_chunk = constraint.base_bpw(self.k_bits) * 4.0;
        let meta_bits_per_row = match self.scale_mode {
            ScaleMode::PowerOfTwo => 8.0,
            ScaleMode::RowFloat => 32.0,
            ScaleMode::GroupFloat { .. } => 16.0 * (self.num_groups as f64),
            ScaleMode::GroupPowerOfTwo { .. } => 4.0 * (self.num_groups as f64) + 8.0,
        };
        (base_bits_per_chunk * (self.chunks as f64) + meta_bits_per_row) / (self.cols as f64)
    }

    /// Empirical 4D symbol Shannon entropy in bits per weight (plus scale metadata).
    pub fn empirical_entropy_bpw(&self) -> f64 {
        use std::collections::HashMap;
        let mut counts: HashMap<(u8, [u8; 5]), usize> = HashMap::new();
        for &sym in &self.symbols {
            *counts.entry((sym.twist, sym.nibs)).or_insert(0) += 1;
        }
        let n = self.symbols.len() as f64;
        let mut h_sym = 0.0f64;
        for &cnt in counts.values() {
            let p = cnt as f64 / n;
            h_sym -= p * p.log2();
        }
        let meta_bits_per_row = match self.scale_mode {
            ScaleMode::PowerOfTwo => 8.0,
            ScaleMode::RowFloat => 32.0,
            ScaleMode::GroupFloat { .. } => 16.0 * (self.num_groups as f64),
            ScaleMode::GroupPowerOfTwo { .. } => 4.0 * (self.num_groups as f64) + 8.0,
        };
        h_sym / 4.0 + meta_bits_per_row / (self.cols as f64)
    }

    pub fn dequantize_dense(&self) -> Vec<f64> {
        let mut w_hat = vec![0.0f64; self.rows * self.cols];
        for r in 0..self.rows {
            let row_syms = &self.symbols[r * self.chunks..(r + 1) * self.chunks];
            let dst = &mut w_hat[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.chunks {
                let g = c / self.group_chunks;
                let s = self.group_scales[r * self.num_groups + g];
                let q = row_syms[c].decode_w().0;
                dst[4 * c] = (q[0] as f64) * s;
                dst[4 * c + 1] = (q[1] as f64) * s;
                dst[4 * c + 2] = (q[2] as f64) * s;
                dst[4 * c + 3] = (q[3] as f64) * s;
            }
            if let Some(signs) = self.in_signs.as_ref() {
                let bs = match self.incoherence {
                    IncoherenceMode::RightRht { block_size, .. } => block_size,
                    IncoherenceMode::RightRhtPeriodic64 { .. } => 64,
                    IncoherenceMode::TwoSidedRht { in_block_size, .. } => in_block_size,
                    IncoherenceMode::None => 0,
                };
                if bs > 0 {
                    apply_rht_inverse_f64(dst, signs, bs);
                }
            }
        }
        w_hat
    }

    pub fn evaluate(&self, w_orig: &[f64], hessian: Option<&[f64]>) -> PtqMetrics {
        let w_hat = self.dequantize_dense();
        let mut sig_w = 0.0;
        let mut err_w = 0.0;
        for (&a, &b) in w_orig.iter().zip(w_hat.iter()) {
            sig_w += a * a;
            let d = a - b;
            err_w += d * d;
        }
        let weight_sqnr_db = 10.0 * (sig_w / err_w.max(1e-30)).log10();

        let hessian_sqnr_db = if let Some(h) = hessian {
            let mut sig_h = 0.0;
            let mut err_h = 0.0;
            let mut hv = vec![0.0; self.cols];
            let mut he = vec![0.0; self.cols];
            for r in 0..self.rows {
                let wr = &w_orig[r * self.cols..(r + 1) * self.cols];
                let whr = &w_hat[r * self.cols..(r + 1) * self.cols];
                for i in 0..self.cols {
                    let mut sv = 0.0;
                    let mut se = 0.0;
                    let hrow = &h[i * self.cols..(i + 1) * self.cols];
                    for j in 0..self.cols {
                        sv += hrow[j] * wr[j];
                        se += hrow[j] * (wr[j] - whr[j]);
                    }
                    hv[i] = sv;
                    he[i] = se;
                }
                for i in 0..self.cols {
                    sig_h += wr[i] * hv[i];
                    err_h += (wr[i] - whr[i]) * he[i];
                }
            }
            10.0 * (sig_h / err_h.max(1e-30)).log10()
        } else {
            weight_sqnr_db
        };

        PtqMetrics {
            weight_sqnr_db,
            hessian_sqnr_db,
            bits_per_weight: self.bits_per_weight(),
            zero_frac: 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn h5_twist_g128_ldlq_ptq_sqnr_and_bpw() {
        let rows = 16usize;
        let cols = 256usize;
        let mut st = 0x55AA_1234_5678_9ABCu64;
        let mut next_gauss = || -> f64 {
            let mut sum = 0.0;
            for _ in 0..6 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((st >> 11) as f64) / ((1u64 << 53) as f64);
                sum += u - 0.5;
            }
            sum * 0.05
        };
        let w: Vec<f64> = (0..rows * cols).map(|_| next_gauss()).collect();
        let mut h = vec![0.0f64; cols * cols];
        for i in 0..cols {
            h[i * cols + i] = 1.0 + (i % 7) as f64 * 0.1;
        }
        let cfg = HTwistPtqConfig {
            k_bits: 5,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRht {
                block_size: 64,
                seed: 0xF31D_0005,
            },
            use_ldlq: true,
            hessian_damp: 0.05,
        };
        let layer = quantize_matrix_htwist(&w, rows, cols, Some(&h), &cfg);
        assert!((layer.bits_per_weight() - 5.375).abs() < 1e-12);
        let m = layer.evaluate(&w, Some(&h));
        assert!(
            m.weight_sqnr_db > 25.0 && m.hessian_sqnr_db > 25.0,
            "H5-Twist G128 SQNR too low: weight={:.2} dB, hessian={:.2} dB",
            m.weight_sqnr_db,
            m.hessian_sqnr_db
        );
    }

    #[test]
    fn imatrix_weighted_ptq_reduces_weighted_error_vs_zero_cal() {
        let rows = 32usize;
        let cols = 128usize;
        let mut st = 0xCAFE_BABE_1234_5678u64;
        let mut next_u = || -> f64 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (((st >> 11) as f64) / ((1u64 << 53) as f64)) * 2.0 - 1.0
        };
        // Block 0 (cols 0..64): small weights with huge activation energy (1000x).
        // Block 1 (cols 64..128): large weights with low activation energy (1x).
        // Both blocks share one 128-weight scale group, so imatrix scale calibration
        // must prioritize block 0 and strictly beat zero-calibration weighted MSE.
        let mut w = vec![0.0f64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let amp = if c < 64 { 0.08 } else { 1.2 };
                w[r * cols + c] = next_u() * amp;
            }
        }
        let mut imatrix = vec![1.0f64; cols];
        for c in 0..64 {
            imatrix[c] = 1000.0;
        }
        let cfg = HTwistPtqConfig {
            k_bits: 2,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRhtPeriodic64 {
                mask: 0xA55A_6996_3CC3_5AA5,
            },
            use_ldlq: false,
            hessian_damp: 0.05,
        };
        let zero_cal = quantize_matrix_htwist_par(&w, rows, cols, None, &cfg, 2);
        let im_cal = quantize_matrix_htwist_imatrix_par(&w, rows, cols, &imatrix, &cfg, 2);

        let weighted_mse = |layer: &HTwistLayer| -> f64 {
            let w_hat = layer.dequantize_dense();
            let mut acc = 0.0;
            for r in 0..rows {
                for c in 0..cols {
                    let d = w[r * cols + c] - w_hat[r * cols + c];
                    acc += imatrix[c] * d * d;
                }
            }
            acc / (rows * cols) as f64
        };
        let mse_zero = weighted_mse(&zero_cal);
        let mse_im = weighted_mse(&im_cal);
        assert!(
            mse_im < mse_zero * 0.5,
            "imatrix-weighted PTQ should substantially reduce weighted MSE: im={mse_im:.6} vs zero_cal={mse_zero:.6}"
        );
    }

    #[test]
    fn joint_nested_h4_h2_hull_exact_and_beats_naive_truncation() {
        // 1. Verify Joint1DHull::quantize_1d matches exact brute-force enumeration over all u in 0..16.
        let rw = [(4u8, 0.65f64), (2u8, 0.35f64)];
        let hull = Joint1DHull::new(4, &rw);
        for step in -220..=220 {
            let v = step as f64 * 0.1;
            let (q_fast, e_fast) = hull.quantize_1d(v);
            let mut best_e = f64::INFINITY;
            for u in 0..16i32 {
                let q4 = (2 * u - 15) as f64;
                let q2_eff = ((2 * (u >> 2) - 3) << 2) as f64;
                let e = 0.65 * (v - q4).powi(2) + 0.35 * (v - q2_eff).powi(2);
                if e < best_e {
                    best_e = e;
                }
            }
            assert!(
                (e_fast - best_e).abs() < 1e-9,
                "hull mismatch at v={v}: q_fast={q_fast}, e_fast={e_fast}, best_e={best_e}"
            );
        }

        // 2. Verify Joint Nested H4 ⊃ H2 substantially beats naive H4→H2 truncation at H2
        // while staying close to standalone H4!
        let rows = 32usize;
        let cols = 256usize;
        let mut st = 0xDEAD_BEEF_1234_5678u64;
        let mut next_gauss = || -> f64 {
            let mut sum = 0.0;
            for _ in 0..6 {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((st >> 11) as f64) / ((1u64 << 53) as f64);
                sum += u - 0.5;
            }
            sum * 0.04
        };
        let w: Vec<f64> = (0..rows * cols).map(|_| next_gauss()).collect();
        let cfg = HTwistPtqConfig {
            k_bits: 4,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRhtPeriodic64 {
                mask: 0xA55A_6996_3CC3_5AA5,
            },
            use_ldlq: false,
            hessian_damp: 0.05,
        };
        let naive = quantize_matrix_htwist_par(&w, rows, cols, None, &cfg, 2);
        let nested = quantize_matrix_htwist_nested_par(&w, rows, cols, &rw, None, &cfg, 2);

        let sqnr_at_k = |layer: &HTwistLayer, k_sub: u8| -> f64 {
            let trunc_layer = if k_sub == layer.k_bits {
                layer.clone()
            } else {
                let shift = (layer.k_bits - k_sub) as u32;
                let max_odd = (1i32 << layer.k_bits) - 1;
                let sub_max = (1i32 << k_sub) - 1;
                let mut syms = Vec::with_capacity(layer.symbols.len());
                for &sym in &layer.symbols {
                    // Decode untwisted odd coords from nibs
                    let mut q = [0i32; 4];
                    for bit in 0..(layer.k_bits as usize) {
                        let d = HTwistSymbol::decode_nibble(sym.nibs[bit]).0;
                        for i in 0..4 {
                            q[i] += d[i] << bit;
                        }
                    }
                    let mut q_sub = [0i32; 4];
                    for i in 0..4 {
                        let u = (q[i] + max_odd) >> 1;
                        q_sub[i] = 2 * (u >> shift) - sub_max;
                    }
                    syms.push(HTwistSymbol::from_odd_coords(q_sub, sym.twist, k_sub));
                }
                let scale_mult = (1u32 << shift) as f64;
                HTwistLayer {
                    k_bits: k_sub,
                    symbols: syms,
                    group_scales: layer.group_scales.iter().map(|&s| s * scale_mult).collect(),
                    ..layer.clone()
                }
            };
            trunc_layer.evaluate(&w, None).weight_sqnr_db
        };

        let naive_h4 = sqnr_at_k(&naive, 4);
        let naive_h2 = sqnr_at_k(&naive, 2);
        let nested_h4 = sqnr_at_k(&nested, 4);
        let nested_h2 = sqnr_at_k(&nested, 2);
        assert!(
            nested_h2 > naive_h2 + 0.5,
            "nested H2 ({nested_h2:.2} dB) should beat naive H4->H2 truncation ({naive_h2:.2} dB) by >0.5 dB"
        );
        assert!(
            nested_h4 > naive_h4 - 1.5,
            "nested H4 ({nested_h4:.2} dB) should stay close to standalone H4 ({naive_h4:.2} dB)"
        );
    }

    #[test]
    fn constrained_coset_quantizers_match_brute_force_and_invariants() {
        // Verify exact algebraic invariants and brute-force optimality at K=2 (512 total symbols)
        let k_bits = 2u8;
        let max_odd = (1i32 << k_bits) - 1; // 3
        let constraints = [
            HTwistCosetConstraint::Unrestricted,
            HTwistCosetConstraint::IdealCosetD4,
            HTwistCosetConstraint::IdealCosetD4NoTwist,
            HTwistCosetConstraint::NormMod4Even,
            HTwistCosetConstraint::PureUntwistedZ4,
            HTwistCosetConstraint::NormShellBall { max_norm_v: 6 },
        ];

        let valid_sym = |sym: HTwistSymbol, c: HTwistCosetConstraint| -> bool {
            let p0 = (sym.nibs[0] & 7).count_ones() & 1;
            let p01 = ((sym.nibs[0] ^ sym.nibs[1]) & 7).count_ones() & 1;
            let w = sym.decode_w().0;
            let norm_v = (w[0] * w[0] + w[1] * w[1] + w[2] * w[2] + w[3] * w[3]) / 4;
            match c {
                HTwistCosetConstraint::Unrestricted => true,
                HTwistCosetConstraint::IdealCosetD4 => p0 == 0,
                HTwistCosetConstraint::IdealCosetD4NoTwist => sym.twist == 0 && p0 == 0,
                HTwistCosetConstraint::NormMod4Even => p01 == 0,
                HTwistCosetConstraint::PureUntwistedZ4 => sym.twist == 0,
                HTwistCosetConstraint::NormShellBall { max_norm_v } => norm_v <= max_norm_v,
            }
        };

        // Enumerate all 512 K=2 symbols
        let mut all_syms = Vec::with_capacity(512);
        for tw in 0..=1u8 {
            for u0 in 0..4i32 {
                for u1 in 0..4i32 {
                    for u2 in 0..4i32 {
                        for u3 in 0..4i32 {
                            let q = [2 * u0 - max_odd, 2 * u1 - max_odd, 2 * u2 - max_odd, 2 * u3 - max_odd];
                            all_syms.push(HTwistSymbol::from_odd_coords(q, tw, k_bits));
                        }
                    }
                }
            }
        }

        // Verify codebook_size matches exact enumeration count
        for &c in &constraints {
            let enum_cnt = all_syms.iter().filter(|&&s| valid_sym(s, c)).count() as u64;
            assert_eq!(c.codebook_size(k_bits), enum_cnt, "codebook_size mismatch for {c:?}");
        }

        let test_vecs = [
            [0.0, 0.0, 0.0, 0.0],
            [0.4, -1.7, 2.3, -0.8],
            [3.2, 2.9, -3.1, 2.8],
            [-4.5, 4.1, 0.2, -3.7],
            [1.1, 1.2, 1.3, 1.4],
            [-2.2, -0.1, 3.8, -1.9],
        ];
        // Correlated SPD 4x4 Hessian block
        let d4 = [
            [2.0, 0.6, -0.3, 0.2],
            [0.6, 1.5, 0.4, -0.1],
            [-0.3, 0.4, 1.8, 0.5],
            [0.2, -0.1, 0.5, 1.2],
        ];
        let metric = prepare_htwist_metric(&d4);

        for &c in &constraints {
            for &v in &test_vecs {
                let (sym, qf) = quantize_htwist_euclidean_constrained(v, k_bits, c);
                assert!(valid_sym(sym, c), "Euclidean violated invariant for {c:?}, sym={sym:?}");
                let d_fast: f64 = (0..4).map(|i| (v[i] - qf[i]).powi(2)).sum();
                let d_brute = all_syms
                    .iter()
                    .filter(|&&s| valid_sym(s, c))
                    .map(|s| {
                        let w = s.decode_w().0;
                        (0..4).map(|i| (v[i] - w[i] as f64).powi(2)).sum::<f64>()
                    })
                    .fold(f64::INFINITY, f64::min);
                assert!(
                    (d_fast - d_brute).abs() < 1e-9,
                    "Euclidean non-optimal for {c:?} at v={v:?}: fast={d_fast} vs brute={d_brute}"
                );

                let (msym, mqf) = quantize_htwist_metric_constrained(v, k_bits, &metric, c);
                assert!(valid_sym(msym, c), "Metric violated invariant for {c:?}, sym={msym:?}");
                let quad = |w: [f64; 4]| -> f64 {
                    let e = [v[0] - w[0], v[1] - w[1], v[2] - w[2], v[3] - w[3]];
                    let mut s = 0.0;
                    for i in 0..4 {
                        for j in 0..4 {
                            s += e[i] * d4[i][j] * e[j];
                        }
                    }
                    s
                };
                let md_fast = quad(mqf);
                let md_brute = all_syms
                    .iter()
                    .filter(|&&s| valid_sym(s, c))
                    .map(|s| {
                        let w = s.decode_w().0;
                        quad([w[0] as f64, w[1] as f64, w[2] as f64, w[3] as f64])
                    })
                    .fold(f64::INFINITY, f64::min);
                // Babai + 16-corner search is near-exact (exact on Euclidean; allow tiny tolerance on skewed metric)
                assert!(
                    md_fast <= md_brute * 1.02 + 1e-6,
                    "Metric search too far from brute force for {c:?} at v={v:?}: fast={md_fast} vs brute={md_brute}"
                );
            }
        }
    }

    #[test]
    fn gemma4_704_and_2112_cols_pick_g64_zero_pad() {
        // Gemma 4 26B-A4B: expert down_proj cols=704 (11*64), dense down_proj cols=2112 (33*64)
        assert_eq!(resolve_group_size_for_cols(128, 704), 64);
        assert_eq!(resolve_group_size_for_cols(128, 2112), 64);
        assert_eq!(resolve_group_size_for_cols(128, 2816), 128);
        assert_eq!(resolve_group_size_for_cols(128, 2560), 128);

        let rows = 12usize;
        let cols = 704usize;
        let mut st = 0x4E11_A400_7040_1234u64;
        let mut next_gauss = || -> f64 {
            let mut sum = 0.0;
            for _ in 0..6 {
                st = st
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                let u = ((st >> 11) as f64) / ((1u64 << 53) as f64);
                sum += u - 0.5;
            }
            sum * 0.04
        };
        let w: Vec<f64> = (0..rows * cols).map(|_| next_gauss()).collect();
        let mut h = vec![0.0f64; cols * cols];
        for i in 0..cols {
            h[i * cols + i] = 1.0 + (i % 11) as f64 * 0.15;
        }
        // Request G128 -> must cleanly resolve to G64 with ZERO column padding (cols stays 704!)
        let cfg = HTwistPtqConfig {
            k_bits: 2,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRht {
                block_size: 64,
                seed: 0x6E44_0704,
            },
            use_ldlq: true,
            hessian_damp: 0.05,
        };
        let layer = quantize_matrix_htwist(&w, rows, cols, Some(&h), &cfg);
        assert_eq!(layer.cols, 704);
        assert_eq!(layer.chunks, 176);
        assert_eq!(layer.group_chunks, 16); // 16 * 4 = 64 elements per group
        assert_eq!(layer.num_groups, 11); // 704 / 64 = 11, zero padding!
        assert_eq!(layer.scale_mode, ScaleMode::GroupFloat { group_size: 64 });
        assert_eq!(layer.symbols.len(), rows * 176);
        assert_eq!(layer.group_scales.len(), rows * 11);
        // Exact bpw: 2.25 base + 16/64 = 2.50 bpw
        assert!((layer.bits_per_weight() - 2.50).abs() < 1e-12);
        let m = layer.evaluate(&w, Some(&h));
        assert!(
            m.weight_sqnr_db > 10.5 && m.hessian_sqnr_db > 11.0,
            "704-col G64 SQNR too low: w={:.2} dB, h={:.2} dB",
            m.weight_sqnr_db,
            m.hessian_sqnr_db
        );

        // Also check 2112-col dense down_proj with imatrix path (zero padding, G64 not G96)
        let cols_dense = 2112usize;
        let w_dense: Vec<f64> = (0..4 * cols_dense).map(|_| next_gauss()).collect();
        let im_dense = vec![1.0f64; cols_dense];
        let layer_dense =
            quantize_matrix_htwist_imatrix_par(&w_dense, 4, cols_dense, &im_dense, &cfg, 2);
        assert_eq!(layer_dense.cols, 2112);
        assert_eq!(layer_dense.group_chunks, 16);
        assert_eq!(layer_dense.num_groups, 33);
        assert_eq!(
            layer_dense.scale_mode,
            ScaleMode::GroupFloat { group_size: 64 }
        );
    }
}

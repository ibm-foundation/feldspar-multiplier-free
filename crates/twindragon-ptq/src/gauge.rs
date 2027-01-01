// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Gauge Descent & Soft `H-Twist` Refinement for Twindragon v0.2 Quantization.
//!
//! Includes three complementary mechanisms:
//! 1. **Soft `H-Twist` $D_4^*$ Coset-Dual Functional Descent**:
//!    Minimizes `L_τ(z) = 1/2 (Q̃_τ(z) - w)^T H_reg (Q̃_τ(z) - w)` using a C^1-smooth,
//!    temperature-annealed 4D Hurwitz coset-dual quantizer `Q̃_τ(z)` with exact analytical
//!    4x4 VJP across both odd-integer walls and the `t=0 ↔ t=1` coset Voronoi face, plus
//!    exact `G x G` Hessian-optimal group-scale solves.
//! 2. **Trust-Region Empirical Null-Space Gauge Descent**:
//!    Projects gradients onto the smooth null space `P_N(μ) = μ (H_reg + μ I)^{-1}` with a
//!    proximal anchor `λ_prox (z - w)` so latent weights glide along true null directions
//!    without drifting into spurious finite-sample Marchenko–Pastur directions.
//! 3. **Exact Free-Column Architectural Gauge (`optimize_column_gauge_htwist`)**:
//!    For any exact bilinear/SwiGLU pair `(W_prev, W_next)` where `W_prev` has row-wise scales
//!    (e.g. `W_up ↔ W_down` in SwiGLU, `W_V ↔ W_O` in Attention), scaling row `i` of `W_prev`
//!    by `s_i` is absorbed **for free** into `W_prev`'s row scales, while scaling column `i` of
//!    `W_next` by `s_i^{-1}` equalizes outliers & Hessian sensitivity across `W_next`'s groups
//!    with **zero** functional drift and **zero** inference overhead!

use crate::htwist_ptq::{quantize_htwist_euclidean, HTwistLayer, HTwistPtqConfig};
use crate::ldlq::transform_hessian_rht;
use crate::ptq::{IncoherenceMode, ScaleMode};
use twindragon_core::{apply_rht_forward_f64, HTwistSymbol};

/// Dense Cholesky factor `L` of `H_reg + μ I = L L^T` for smooth null-space projection
/// `P_N(μ) v = μ (H_reg + μ I)^{-1} v`, paired with damped Hessian `H_reg = sym(H) + damp I`.
pub struct NullSpaceProjector {
    pub cols: usize,
    pub mu: f64,
    pub damp: f64,
    /// Row-major lower-triangular Cholesky factor `L` (`cols x cols`).
    chol_l: Vec<f64>,
    /// Pre-rotated, damped Hessian `H_reg` (`cols x cols`) for shrinkage-regularized `H * e`.
    pub h_rot: Vec<f64>,
}

impl NullSpaceProjector {
    /// Build a smooth null-space projector for `h_rot` (`cols x cols`, symmetric PSD)
    /// with relative shrinkage damping `damp_ratio` on `H_reg` and relative null-space
    /// spectral cutoff `mu_ratio` (`μ = mu_ratio * mean(diag(H))`).
    pub fn new(h_rot: &[f64], cols: usize, mu_ratio: f64) -> Self {
        Self::new_with_damp(h_rot, cols, mu_ratio, 0.0)
    }

    pub fn new_with_damp(h_rot: &[f64], cols: usize, mu_ratio: f64, damp_ratio: f64) -> Self {
        assert_eq!(h_rot.len(), cols * cols);
        let mean_diag: f64 = (0..cols).map(|i| h_rot[i * cols + i]).sum::<f64>() / (cols as f64);
        let damp = if damp_ratio > 0.0 {
            (damp_ratio * mean_diag.abs()).max(1e-8)
        } else {
            0.0
        };
        let mu = (mu_ratio * mean_diag.abs()).max(1e-8);

        let mut h_reg = vec![0.0f64; cols * cols];
        for i in 0..cols {
            for j in 0..cols {
                let mut v = 0.5 * (h_rot[i * cols + j] + h_rot[j * cols + i]);
                if i == j {
                    v += damp;
                }
                h_reg[i * cols + j] = v;
            }
        }

        let mut chol_l = vec![0.0f64; cols * cols];
        // Standard row-wise Cholesky of A = H_reg + μ I
        for i in 0..cols {
            let row_i = i * cols;
            for j in 0..=i {
                let mut sum = h_reg[row_i + j];
                if i == j {
                    sum += mu;
                }
                let row_j = j * cols;
                for k in 0..j {
                    sum -= chol_l[row_i + k] * chol_l[row_j + k];
                }
                if i == j {
                    chol_l[row_i + j] = sum.max(mu * 1e-6).sqrt();
                } else {
                    chol_l[row_i + j] = sum / chol_l[row_j + j];
                }
            }
        }

        Self {
            cols,
            mu,
            damp,
            chol_l,
            h_rot: h_reg,
        }
    }

    /// Compute `out = P_N(μ) * x = μ (H_reg + μ I)^{-1} x`.
    pub fn apply(&self, x: &[f64], out: &mut [f64]) {
        let n = self.cols;
        assert_eq!(x.len(), n);
        assert_eq!(out.len(), n);
        for i in 0..n {
            let row = &self.chol_l[i * n..i * n + i + 1];
            let mut sum = x[i];
            for k in 0..i {
                sum -= row[k] * out[k];
            }
            out[i] = sum / row[i];
        }
        for i in (0..n).rev() {
            let mut sum = out[i];
            for k in (i + 1)..n {
                sum -= self.chol_l[k * n + i] * out[k];
            }
            out[i] = sum / self.chol_l[i * n + i];
        }
        let mu = self.mu;
        for v in out.iter_mut() {
            *v *= mu;
        }
    }

    /// Compute `out = H_reg * x`.
    pub fn matvec_h(&self, x: &[f64], out: &mut [f64]) {
        let n = self.cols;
        for i in 0..n {
            let row = &self.h_rot[i * n..(i + 1) * n];
            let mut s = 0.0;
            for j in 0..n {
                s += row[j] * x[j];
            }
            out[i] = s;
        }
    }

    /// Compute exact quadratic loss `e^T H_reg e` and gradient `H_reg e` (stored in `he`).
    pub fn quad_and_grad(&self, e: &[f64], he: &mut [f64]) -> f64 {
        self.matvec_h(e, he);
        let mut q = 0.0;
        for i in 0..self.cols {
            q += e[i] * he[i];
        }
        q
    }
}

/// C^1-smooth soft odd-integer rounder on `[-max_odd, +max_odd]` with temperature `tau > 0`.
#[inline]
pub fn soft_odd_and_deriv(x: f64, max_odd: i32, tau: f64) -> (f64, f64) {
    let m = max_odd as f64;
    const CLIP_LEAK: f64 = 0.02;
    if x >= m {
        return (m, CLIP_LEAK);
    }
    if x <= -m {
        return (-m, CLIP_LEAK);
    }
    let k_max = (max_odd - 1) / 2;
    let k = (x * 0.5).round().clamp(-k_max as f64, k_max as f64);
    let u = x - 2.0 * k; // in [-1, 1]
    let a = 0.5 / tau.max(1e-4);
    if a < 1e-3 {
        return (x, 1.0);
    }
    let ta = a.tanh();
    let t = (a * u).tanh();
    let val = 2.0 * k + t / ta;
    let deriv = (a * (1.0 - t * t)) / ta;
    (val, deriv)
}

#[inline]
fn round_odd_i32(x: f64, max_odd: i32) -> i32 {
    let q = (x * 0.5).floor() as i32 * 2 + 1;
    q.clamp(-max_odd, max_odd)
}

#[inline]
fn mul_beta_arr(u: [f64; 4]) -> [f64; 4] {
    [-u[0] + u[1], -u[0] - u[1], -u[2] + u[3], -u[2] - u[3]]
}

#[inline]
fn mul_beta_bar_div2_arr(v: [f64; 4]) -> [f64; 4] {
    [
        -0.5 * (v[0] + v[1]),
        0.5 * (v[0] - v[1]),
        -0.5 * (v[2] + v[3]),
        0.5 * (v[2] - v[3]),
    ]
}

/// Evaluate the 4D C^1 soft `H-Twist` quantizer `Q̃_τ(v)` and cache for exact analytical VJP.
#[inline]
pub fn soft_htwist_forward_and_vjp(
    v: [f64; 4],
    k_bits: u8,
    tau_odd: f64,
    tau_coset: f64,
) -> ([f64; 4], SoftHTwistChunkCache) {
    let max_odd = (1i32 << k_bits) - 1;

    let mut w0 = [0.0f64; 4];
    let mut j0 = [0.0f64; 4];
    let mut q0_hard = [0.0f64; 4];
    let mut d0 = 0.0;
    for i in 0..4 {
        let (val, der) = soft_odd_and_deriv(v[i], max_odd, tau_odd);
        w0[i] = val;
        j0[i] = der;
        let qh = round_odd_i32(v[i], max_odd) as f64;
        q0_hard[i] = qh;
        let diff = v[i] - qh;
        d0 += diff * diff;
    }

    let vb = mul_beta_bar_div2_arr(v);
    let mut u1 = [0.0f64; 4];
    let mut d1_diag = [0.0f64; 4];
    let mut q1_odd = [0.0f64; 4];
    for i in 0..4 {
        let (val, der) = soft_odd_and_deriv(vb[i], max_odd, tau_odd);
        u1[i] = val;
        d1_diag[i] = der;
        q1_odd[i] = round_odd_i32(vb[i], max_odd) as f64;
    }
    let w1 = mul_beta_arr(u1);
    let q1_hard = mul_beta_arr(q1_odd);
    let mut d1 = 0.0;
    for i in 0..4 {
        let diff = v[i] - q1_hard[i];
        d1 += diff * diff;
    }

    let logit = ((d0 - d1) / tau_coset.max(1e-4)).clamp(-40.0, 40.0);
    let p = 1.0 / (1.0 + (-logit).exp());
    let q_soft = [
        (1.0 - p) * w0[0] + p * w1[0],
        (1.0 - p) * w0[1] + p * w1[1],
        (1.0 - p) * w0[2] + p * w1[2],
        (1.0 - p) * w0[3] + p * w1[3],
    ];

    let cache = SoftHTwistChunkCache {
        w0,
        w1,
        j0,
        d1_diag,
        q0_hard,
        q1_hard,
        p,
        tau_coset: tau_coset.max(1e-4),
    };
    (q_soft, cache)
}

#[derive(Copy, Clone, Default)]
pub struct SoftHTwistChunkCache {
    w0: [f64; 4],
    w1: [f64; 4],
    j0: [f64; 4],
    d1_diag: [f64; 4],
    q0_hard: [f64; 4],
    q1_hard: [f64; 4],
    p: f64,
    tau_coset: f64,
}

impl SoftHTwistChunkCache {
    /// Exact vector-Jacobian product `g_v = (∂Q̃_τ / ∂v)^T * u`.
    #[inline]
    pub fn vjp(&self, u: [f64; 4]) -> [f64; 4] {
        let p = self.p;
        let om_p = 1.0 - p;

        let j0_u = [
            self.j0[0] * u[0],
            self.j0[1] * u[1],
            self.j0[2] * u[2],
            self.j0[3] * u[3],
        ];

        let a0 = 0.5 * (self.d1_diag[0] + self.d1_diag[1]);
        let b0 = 0.5 * (self.d1_diag[0] - self.d1_diag[1]);
        let a1 = 0.5 * (self.d1_diag[2] + self.d1_diag[3]);
        let b1 = 0.5 * (self.d1_diag[2] - self.d1_diag[3]);
        let j1_u = [
            a0 * u[0] + b0 * u[1],
            b0 * u[0] + a0 * u[1],
            a1 * u[2] + b1 * u[3],
            b1 * u[2] + a1 * u[3],
        ];

        let u_dw = u[0] * (self.w1[0] - self.w0[0])
            + u[1] * (self.w1[1] - self.w0[1])
            + u[2] * (self.w1[2] - self.w0[2])
            + u[3] * (self.w1[3] - self.w0[3]);
        let gate_coeff = u_dw * (2.0 * p * om_p / self.tau_coset);

        [
            om_p * j0_u[0] + p * j1_u[0] + gate_coeff * (self.q1_hard[0] - self.q0_hard[0]),
            om_p * j0_u[1] + p * j1_u[1] + gate_coeff * (self.q1_hard[1] - self.q0_hard[1]),
            om_p * j0_u[2] + p * j1_u[2] + gate_coeff * (self.q1_hard[2] - self.q0_hard[2]),
            om_p * j0_u[3] + p * j1_u[3] + gate_coeff * (self.q1_hard[3] - self.q0_hard[3]),
        ]
    }
}

/// Descent subspace mode for scientific ablation.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GaugeMode {
    /// True Gauge Descent: project soft-quantizer gradient strictly onto the smooth null space
    /// `P_N(μ) = μ (H_reg + μ I)^{-1}`, with optional proximal trust-region anchor `prox_lambda`.
    NullSpaceProjected,
    /// Unprojected soft-quantizer functional descent (`z -= η g_z`) — naturally weighted by `H_reg`.
    Unprojected,
    /// Alias for natural-gradient / inverse-Hessian-preconditioned descent.
    NaturalGradient,
}

/// Initialization mode for Gauge Descent.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum GaugeInit {
    /// Cold start directly from original continuous weights `z^(0) = w`.
    FromWeights,
    /// Fiber-projected warm start from an existing quantized layer:
    /// `z^(0) = w + P_N(μ)(q_init - w)`.
    FromLdlqFiber,
    /// Direct warm start `z^(0) = q_init`.
    FromLdlqDirect,
}

/// Hyperparameters for Gauge Descent / Soft `H-Twist` refinement.
#[derive(Clone, Debug)]
pub struct GaugeDescentConfig {
    pub mode: GaugeMode,
    pub init: GaugeInit,
    /// Number of gradient steps per row.
    pub steps: usize,
    /// Relative shrinkage damping `damp = damp_ratio * mean(diag(H))` applied to `H_reg`
    /// (prevents overfitting finite-sample Marchenko–Pastur noise; match `hessian_damp` = 0.05).
    pub damp_ratio: f64,
    /// Relative null-space cutoff `μ = mu_ratio * mean(diag(H))`.
    pub mu_ratio: f64,
    /// Proximal trust-region pull `prox_lambda * mean(diag(H)) * (z - w)` keeping latent `z`
    /// inside a safe radius of `w` (critical for finite-sample empirical null spaces!).
    pub prox_lambda: f64,
    /// Initial & final odd-lattice softmax temperature `τ_odd` (annealed geometrically).
    pub tau_odd_start: f64,
    pub tau_odd_end: f64,
    /// Initial & final `t=0 ↔ t=1` coset gate temperature `τ_coset` (annealed geometrically).
    pub tau_coset_start: f64,
    pub tau_coset_end: f64,
    /// Step size in lattice-unit coordinates.
    pub lr_start: f64,
    pub lr_end: f64,
    /// Scalar heavy-ball momentum (preserves the exact null-space subspace!).
    pub momentum: f64,
    /// Re-solve exact `G x G` `H_reg`-optimal group scales on the best hard symbols.
    pub refine_scales_h: bool,
    /// Also re-solve exact `G x G` group scales mid-trajectory every `scale_update_every` steps (0 = off).
    pub scale_update_every: usize,
    /// Number of discrete `H`-coordinate / coset-flip polish passes after continuous flow (0 = off).
    pub discrete_polish_passes: usize,
}

impl Default for GaugeDescentConfig {
    fn default() -> Self {
        Self {
            mode: GaugeMode::Unprojected,
            init: GaugeInit::FromLdlqDirect,
            steps: 50,
            damp_ratio: 0.05,
            mu_ratio: 0.05,
            prox_lambda: 0.0,
            tau_odd_start: 0.45,
            tau_odd_end: 0.08,
            tau_coset_start: 2.0,
            tau_coset_end: 0.25,
            lr_start: 0.22,
            lr_end: 0.025,
            momentum: 0.7,
            refine_scales_h: true,
            scale_update_every: 20,
            discrete_polish_passes: 0,
        }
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

/// Solve the small `G x G` SPD system `(Q_blk^T H_reg Q_blk + eps I) s = Q_blk^T H_reg w`
/// for exact `H_reg`-optimal group scales given fixed decoded integer symbols `q_int[0..cols]`.
fn solve_h_optimal_group_scales(
    w_row: &[f64],
    q_int: &[f64],
    h_rot: &[f64],
    cols: usize,
    group_elems: usize,
    scale_mode: ScaleMode,
    cur_scales: &[f64],
) -> Vec<f64> {
    let ng = cols / group_elems;
    let mut hw = vec![0.0f64; cols];
    for i in 0..cols {
        let row = &h_rot[i * cols..(i + 1) * cols];
        let mut s = 0.0;
        for j in 0..cols {
            s += row[j] * w_row[j];
        }
        hw[i] = s;
    }

    let mut a = vec![0.0f64; ng * ng];
    let mut b = vec![0.0f64; ng];
    let mut hqg = vec![0.0f64; cols];

    for g in 0..ng {
        let c0 = g * group_elems;
        let c1 = c0 + group_elems;
        let mut bg = 0.0;
        for j in c0..c1 {
            bg += q_int[j] * hw[j];
        }
        b[g] = bg;

        for i in 0..cols {
            let row = &h_rot[i * cols + c0..i * cols + c1];
            let mut s = 0.0;
            for k in 0..group_elems {
                s += row[k] * q_int[c0 + k];
            }
            hqg[i] = s;
        }
        for g2 in 0..=g {
            let d0 = g2 * group_elems;
            let d1 = d0 + group_elems;
            let mut dot = 0.0;
            for i in d0..d1 {
                dot += q_int[i] * hqg[i];
            }
            a[g * ng + g2] = dot;
            a[g2 * ng + g] = dot;
        }
    }

    let mean_a: f64 = (0..ng).map(|g| a[g * ng + g]).sum::<f64>() / (ng.max(1) as f64);
    let eps = (mean_a * 1e-8).max(1e-15);
    let mut l = vec![0.0f64; ng * ng];
    for i in 0..ng {
        for j in 0..=i {
            let mut sum = a[i * ng + j];
            if i == j {
                sum += eps;
            }
            for k in 0..j {
                sum -= l[i * ng + k] * l[j * ng + k];
            }
            if i == j {
                l[i * ng + j] = sum.max(1e-18).sqrt();
            } else {
                l[i * ng + j] = sum / l[j * ng + j];
            }
        }
    }
    let mut y = vec![0.0f64; ng];
    for i in 0..ng {
        let mut sum = b[i];
        for k in 0..i {
            sum -= l[i * ng + k] * y[k];
        }
        y[i] = sum / l[i * ng + i];
    }
    let mut s_out = vec![0.0f64; ng];
    for i in (0..ng).rev() {
        let mut sum = y[i];
        for k in (i + 1)..ng {
            sum -= l[k * ng + i] * s_out[k];
        }
        let raw = sum / l[i * ng + i];
        s_out[i] = if cur_scales[i] <= 1e-15 || raw <= 0.0 || !raw.is_finite() {
            cur_scales[i]
        } else {
            match scale_mode {
                ScaleMode::GroupFloat { .. } => round_f16(raw).max(1e-7),
                ScaleMode::GroupPowerOfTwo { .. } | ScaleMode::PowerOfTwo => {
                    2.0f64.powi(raw.log2().round() as i32)
                }
                ScaleMode::RowFloat => raw,
            }
        };
    }
    s_out
}

/// Refine an `HTwistLayer` using Gauge Descent / Soft `H-Twist` Functional Descent in the
/// shrinkage-regularized `H_reg` metric.
pub fn refine_htwist_gauge_par(
    w_orig: &[f64],
    hessian: &[f64],
    init_layer: &HTwistLayer,
    ptq_cfg: &HTwistPtqConfig,
    gauge_cfg: &GaugeDescentConfig,
    num_threads: usize,
) -> HTwistLayer {
    let rows = init_layer.rows;
    let cols = init_layer.cols;
    let chunks = init_layer.chunks;
    let group_chunks = init_layer.group_chunks;
    let num_groups = init_layer.num_groups;
    let group_elems = group_chunks * 4;
    let k_bits = init_layer.k_bits;

    let rht_bs = match init_layer.incoherence {
        IncoherenceMode::None => 0,
        IncoherenceMode::RightRht { block_size, .. } => block_size,
        IncoherenceMode::RightRhtPeriodic64 { .. } => 64,
        IncoherenceMode::TwoSidedRht { in_block_size, .. } => in_block_size,
    };

    let h_rot = if let Some(signs) = init_layer.in_signs.as_ref() {
        transform_hessian_rht(hessian, cols, signs, rht_bs)
    } else {
        hessian.to_vec()
    };

    let mean_diag: f64 = (0..cols).map(|i| h_rot[i * cols + i]).sum::<f64>() / (cols as f64);
    let prox_scale = gauge_cfg.prox_lambda * mean_diag.abs();
    let proj = NullSpaceProjector::new_with_damp(
        &h_rot,
        cols,
        gauge_cfg.mu_ratio,
        gauge_cfg.damp_ratio,
    );

    let mut symbols = init_layer.symbols.clone();
    let mut group_scales = init_layer.group_scales.clone();

    let threads = num_threads.max(1).min(rows.max(1));
    let rows_per_t = (rows + threads - 1) / threads;
    let signs_ref = init_layer.in_signs.as_deref();
    let proj_ref = &proj;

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
                let mut z = vec![0.0f64; cols];
                let mut vel = vec![0.0f64; cols];
                let mut q_soft_vec = vec![0.0f64; cols];
                let mut q_hard_vec = vec![0.0f64; cols];
                let mut q_int_vec = vec![0.0f64; cols];
                let mut err = vec![0.0f64; cols];
                let mut he = vec![0.0f64; cols];
                let mut grad_z = vec![0.0f64; cols];
                let mut step_dir = vec![0.0f64; cols];
                let mut caches = vec![SoftHTwistChunkCache::default(); chunks];
                let mut cand_syms = vec![HTwistSymbol::default(); chunks];
                let mut best_syms = vec![HTwistSymbol::default(); chunks];
                let mut best_scales = vec![0.0f64; num_groups];
                let mut cur_scales = vec![0.0f64; num_groups];

                for lr in 0..count {
                    let r = r0 + lr;
                    w_row.copy_from_slice(&w_orig[r * cols..(r + 1) * cols]);
                    if let Some(sg) = signs_ref {
                        apply_rht_forward_f64(&mut w_row, sg, rht_bs);
                    }

                    let row_syms = &mut sym_chunk[lr * chunks..(lr + 1) * chunks];
                    let row_scales = &mut sc_chunk[lr * num_groups..(lr + 1) * num_groups];
                    best_syms.copy_from_slice(row_syms);
                    best_scales.copy_from_slice(row_scales);
                    cur_scales.copy_from_slice(row_scales);

                    for c in 0..chunks {
                        let sc = cur_scales[c / group_chunks];
                        let q = row_syms[c].decode_w().0;
                        for i in 0..4 {
                            let qi = q[i] as f64;
                            q_int_vec[4 * c + i] = qi;
                            q_hard_vec[4 * c + i] = qi * sc;
                            err[4 * c + i] = q_hard_vec[4 * c + i] - w_row[4 * c + i];
                        }
                    }
                    let mut best_loss = proj_ref.quad_and_grad(&err, &mut he);

                    match gauge_cfg.init {
                        GaugeInit::FromWeights => {
                            z.copy_from_slice(&w_row);
                        }
                        GaugeInit::FromLdlqDirect => {
                            z.copy_from_slice(&q_hard_vec);
                        }
                        GaugeInit::FromLdlqFiber => {
                            proj_ref.apply(&err, &mut step_dir);
                            for i in 0..cols {
                                z[i] = w_row[i] + step_dir[i];
                            }
                        }
                    }
                    vel.fill(0.0);

                    let mean_scale: f64 = cur_scales.iter().sum::<f64>() / (num_groups as f64);
                    if mean_scale <= 1e-15 {
                        continue;
                    }

                    let steps = gauge_cfg.steps;
                    for step in 0..steps {
                        let frac = if steps > 1 {
                            (step as f64) / ((steps - 1) as f64)
                        } else {
                            1.0
                        };
                        let tau_odd = gauge_cfg.tau_odd_start
                            * (gauge_cfg.tau_odd_end / gauge_cfg.tau_odd_start).powf(frac);
                        let tau_coset = gauge_cfg.tau_coset_start
                            * (gauge_cfg.tau_coset_end / gauge_cfg.tau_coset_start).powf(frac);
                        let lr_step = gauge_cfg.lr_start
                            * (gauge_cfg.lr_end / gauge_cfg.lr_start).powf(frac);

                        // 1. Forward pass through soft H-Twist quantizer
                        for c in 0..chunks {
                            let sc = cur_scales[c / group_chunks];
                            let inv_s = if sc > 1e-15 { 1.0 / sc } else { 0.0 };
                            let v = [
                                z[4 * c] * inv_s,
                                z[4 * c + 1] * inv_s,
                                z[4 * c + 2] * inv_s,
                                z[4 * c + 3] * inv_s,
                            ];
                            let (qs, cache) =
                                soft_htwist_forward_and_vjp(v, k_bits, tau_odd, tau_coset);
                            caches[c] = cache;
                            for i in 0..4 {
                                q_soft_vec[4 * c + i] = qs[i] * sc;
                                err[4 * c + i] = q_soft_vec[4 * c + i] - w_row[4 * c + i];
                            }
                        }

                        // 2. Functional gradient r = H_reg (Q̃_τ(z) - w)
                        proj_ref.matvec_h(&err, &mut he);

                        // 3. Backprop through chunkwise 4x4 soft H-Twist VJP + proximal anchor
                        for c in 0..chunks {
                            let u = [he[4 * c], he[4 * c + 1], he[4 * c + 2], he[4 * c + 3]];
                            let g = caches[c].vjp(u);
                            for i in 0..4 {
                                let idx = 4 * c + i;
                                grad_z[idx] = g[i] + prox_scale * (z[idx] - w_row[idx]);
                            }
                        }

                        // 4. Project gradient onto empirical null space (or keep unprojected)
                        match gauge_cfg.mode {
                            GaugeMode::NullSpaceProjected | GaugeMode::NaturalGradient => {
                                proj_ref.apply(&grad_z, &mut step_dir);
                            }
                            GaugeMode::Unprojected => {
                                step_dir.copy_from_slice(&grad_z);
                            }
                        }

                        let mut ss = 0.0;
                        for &d in &step_dir {
                            ss += d * d;
                        }
                        let rms_d = (ss / (cols as f64)).sqrt();
                        if rms_d > 1e-18 {
                            let scale_step = (lr_step * mean_scale) / rms_d;
                            let beta = gauge_cfg.momentum;
                            for i in 0..cols {
                                vel[i] = beta * vel[i] - scale_step * step_dir[i];
                                z[i] += vel[i];
                            }
                        }

                        // 5. Periodically snap hard symbols & record best hard solution
                        let do_snap = step + 1 == steps || (step + 1) % 5 == 0;
                        let do_scale_upd = gauge_cfg.scale_update_every > 0
                            && (step + 1) % gauge_cfg.scale_update_every == 0
                            && step + 1 < steps;

                        if do_snap || do_scale_upd {
                            for c in 0..chunks {
                                let sc = cur_scales[c / group_chunks];
                                let inv_s = if sc > 1e-15 { 1.0 / sc } else { 0.0 };
                                let v = [
                                    z[4 * c] * inv_s,
                                    z[4 * c + 1] * inv_s,
                                    z[4 * c + 2] * inv_s,
                                    z[4 * c + 3] * inv_s,
                                ];
                                let (sym, q) = quantize_htwist_euclidean(v, k_bits);
                                cand_syms[c] = sym;
                                for i in 0..4 {
                                    q_int_vec[4 * c + i] = q[i];
                                    err[4 * c + i] = q[i] * sc - w_row[4 * c + i];
                                }
                            }
                            let hard_loss = proj_ref.quad_and_grad(&err, &mut he);
                            if hard_loss < best_loss {
                                best_loss = hard_loss;
                                best_syms.copy_from_slice(&cand_syms);
                                best_scales.copy_from_slice(&cur_scales);
                            }

                            // Joint mid-trajectory exact G x G scale solve!
                            if do_scale_upd && gauge_cfg.refine_scales_h {
                                let new_sc = solve_h_optimal_group_scales(
                                    &w_row,
                                    &q_int_vec,
                                    &proj_ref.h_rot,
                                    cols,
                                    group_elems,
                                    ptq_cfg.scale_mode,
                                    &cur_scales,
                                );
                                for c in 0..chunks {
                                    let sc = new_sc[c / group_chunks];
                                    for i in 0..4 {
                                        err[4 * c + i] = q_int_vec[4 * c + i] * sc - w_row[4 * c + i];
                                    }
                                }
                                let sc_loss = proj_ref.quad_and_grad(&err, &mut he);
                                if sc_loss < hard_loss {
                                    cur_scales.copy_from_slice(&new_sc);
                                    if sc_loss < best_loss {
                                        best_loss = sc_loss;
                                        best_syms.copy_from_slice(&cand_syms);
                                        best_scales.copy_from_slice(&new_sc);
                                    }
                                }
                            }
                        }
                    }

                    // Optional discrete chunkwise H_reg-polish passes
                    if gauge_cfg.discrete_polish_passes > 0 {
                        let max_odd = (1i32 << k_bits) - 1;
                        for c in 0..chunks {
                            let sc = best_scales[c / group_chunks];
                            let q = best_syms[c].decode_w().0;
                            for i in 0..4 {
                                q_hard_vec[4 * c + i] = (q[i] as f64) * sc;
                                err[4 * c + i] = q_hard_vec[4 * c + i] - w_row[4 * c + i];
                            }
                        }
                        proj_ref.matvec_h(&err, &mut he);

                        for _pass in 0..gauge_cfg.discrete_polish_passes {
                            let mut changed = false;
                            for c in 0..chunks {
                                let sc = best_scales[c / group_chunks];
                                if sc <= 1e-15 {
                                    continue;
                                }
                                let off = 4 * c;
                                let mut hcc = [[0.0f64; 4]; 4];
                                for i in 0..4 {
                                    for j in 0..4 {
                                        hcc[i][j] = proj_ref.h_rot[(off + i) * cols + (off + j)];
                                    }
                                }
                                let cur_q = best_syms[c].decode_w().0;
                                let cur_w = [
                                    cur_q[0] as f64 * sc,
                                    cur_q[1] as f64 * sc,
                                    cur_q[2] as f64 * sc,
                                    cur_q[3] as f64 * sc,
                                ];
                                let g_c = [he[off], he[off + 1], he[off + 2], he[off + 3]];

                                let eval_delta = |cand_w: [f64; 4]| -> f64 {
                                    let d = [
                                        cand_w[0] - cur_w[0],
                                        cand_w[1] - cur_w[1],
                                        cand_w[2] - cur_w[2],
                                        cand_w[3] - cur_w[3],
                                    ];
                                    let mut quad = 0.0;
                                    let mut lin = 0.0;
                                    for i in 0..4 {
                                        lin += g_c[i] * d[i];
                                        for j in 0..4 {
                                            quad += d[i] * hcc[i][j] * d[j];
                                        }
                                    }
                                    2.0 * lin + quad
                                };

                                let mut target = [0.0f64; 4];
                                for i in 0..4 {
                                    let diag = hcc[i][i].max(1e-12);
                                    target[i] = (cur_w[i] - g_c[i] / diag) / sc;
                                }

                                let mut best_dl = -1e-14;
                                let mut best_sym = best_syms[c];
                                let mut best_w = cur_w;

                                let (sym_t, q_t) = quantize_htwist_euclidean(target, k_bits);
                                let wt = [q_t[0] * sc, q_t[1] * sc, q_t[2] * sc, q_t[3] * sc];
                                let dl_t = eval_delta(wt);
                                if dl_t < best_dl {
                                    best_dl = dl_t;
                                    best_sym = sym_t;
                                    best_w = wt;
                                }

                                let inv_s = 1.0 / sc;
                                let cur_v = [
                                    cur_w[0] * inv_s,
                                    cur_w[1] * inv_s,
                                    cur_w[2] * inv_s,
                                    cur_w[3] * inv_s,
                                ];
                                for &probe in &[target, cur_v] {
                                    if best_syms[c].twist == 0 {
                                        let vb = mul_beta_bar_div2_arr(probe);
                                        let q1 = [
                                            round_odd_i32(vb[0], max_odd),
                                            round_odd_i32(vb[1], max_odd),
                                            round_odd_i32(vb[2], max_odd),
                                            round_odd_i32(vb[3], max_odd),
                                        ];
                                        let w1_i = mul_beta_arr([
                                            q1[0] as f64,
                                            q1[1] as f64,
                                            q1[2] as f64,
                                            q1[3] as f64,
                                        ]);
                                        let w1 = [
                                            w1_i[0] * sc,
                                            w1_i[1] * sc,
                                            w1_i[2] * sc,
                                            w1_i[3] * sc,
                                        ];
                                        let dl = eval_delta(w1);
                                        if dl < best_dl {
                                            best_dl = dl;
                                            best_sym = HTwistSymbol::from_odd_coords(q1, 1, k_bits);
                                            best_w = w1;
                                        }
                                    } else {
                                        let q0 = [
                                            round_odd_i32(probe[0], max_odd),
                                            round_odd_i32(probe[1], max_odd),
                                            round_odd_i32(probe[2], max_odd),
                                            round_odd_i32(probe[3], max_odd),
                                        ];
                                        let w0 = [
                                            q0[0] as f64 * sc,
                                            q0[1] as f64 * sc,
                                            q0[2] as f64 * sc,
                                            q0[3] as f64 * sc,
                                        ];
                                        let dl = eval_delta(w0);
                                        if dl < best_dl {
                                            best_dl = dl;
                                            best_sym = HTwistSymbol::from_odd_coords(q0, 0, k_bits);
                                            best_w = w0;
                                        }
                                    }
                                }

                                let cur_odd = if best_syms[c].twist == 0 {
                                    cur_q
                                } else {
                                    let vb = mul_beta_bar_div2_arr(cur_v);
                                    [
                                        round_odd_i32(vb[0], max_odd),
                                        round_odd_i32(vb[1], max_odd),
                                        round_odd_i32(vb[2], max_odd),
                                        round_odd_i32(vb[3], max_odd),
                                    ]
                                };
                                for coord in 0..4 {
                                    for step_odd in [-2i32, 2i32] {
                                        let nq = cur_odd[coord] + step_odd;
                                        if nq < -max_odd || nq > max_odd {
                                            continue;
                                        }
                                        let mut cand_odd = cur_odd;
                                        cand_odd[coord] = nq;
                                        let w_i = if best_syms[c].twist == 0 {
                                            [
                                                cand_odd[0] as f64,
                                                cand_odd[1] as f64,
                                                cand_odd[2] as f64,
                                                cand_odd[3] as f64,
                                            ]
                                        } else {
                                            mul_beta_arr([
                                                cand_odd[0] as f64,
                                                cand_odd[1] as f64,
                                                cand_odd[2] as f64,
                                                cand_odd[3] as f64,
                                            ])
                                        };
                                        let wc =
                                            [w_i[0] * sc, w_i[1] * sc, w_i[2] * sc, w_i[3] * sc];
                                        let dl = eval_delta(wc);
                                        if dl < best_dl {
                                            best_dl = dl;
                                            best_sym = HTwistSymbol::from_odd_coords(
                                                cand_odd,
                                                best_syms[c].twist,
                                                k_bits,
                                            );
                                            best_w = wc;
                                        }
                                    }
                                }

                                if best_dl < -1e-14 {
                                    let d = [
                                        best_w[0] - cur_w[0],
                                        best_w[1] - cur_w[1],
                                        best_w[2] - cur_w[2],
                                        best_w[3] - cur_w[3],
                                    ];
                                    best_syms[c] = best_sym;
                                    for i in 0..4 {
                                        err[off + i] += d[i];
                                    }
                                    for row_i in 0..cols {
                                        let hr = &proj_ref.h_rot[row_i * cols + off..row_i * cols + off + 4];
                                        he[row_i] += hr[0] * d[0]
                                            + hr[1] * d[1]
                                            + hr[2] * d[2]
                                            + hr[3] * d[3];
                                    }
                                    best_loss += best_dl;
                                    changed = true;
                                }
                            }
                            if !changed {
                                break;
                            }
                        }
                    }

                    // Final exact H_reg-optimal group-scale solve
                    if gauge_cfg.refine_scales_h {
                        for c in 0..chunks {
                            let q = best_syms[c].decode_w().0;
                            for i in 0..4 {
                                q_int_vec[4 * c + i] = q[i] as f64;
                            }
                        }
                        let new_scales = solve_h_optimal_group_scales(
                            &w_row,
                            &q_int_vec,
                            &proj_ref.h_rot,
                            cols,
                            group_elems,
                            ptq_cfg.scale_mode,
                            &best_scales,
                        );
                        for c in 0..chunks {
                            let sc = new_scales[c / group_chunks];
                            for i in 0..4 {
                                err[4 * c + i] = q_int_vec[4 * c + i] * sc - w_row[4 * c + i];
                            }
                        }
                        let new_loss = proj_ref.quad_and_grad(&err, &mut he);
                        if new_loss < best_loss {
                            best_scales = new_scales;
                        }
                    }

                    row_syms.copy_from_slice(&best_syms);
                    row_scales.copy_from_slice(&best_scales);
                }
            });
        }
    });

    HTwistLayer {
        rows,
        cols,
        chunks,
        k_bits,
        symbols,
        group_chunks,
        num_groups,
        group_scales,
        scale_mode: init_layer.scale_mode,
        in_signs: init_layer.in_signs.clone(),
        incoherence: init_layer.incoherence,
    }
}

/// Compute the **Exact Free-Column Cauchy–Schwarz Gauge** `s[0..cols]` for a downstream
/// projection `W_next` (`rows x cols`, Hessian diagonal `h_diag[0..cols]`) paired with an
/// exact row-scaled upstream linear projection `W_prev` (e.g. `W_up ↔ W_down` in SwiGLU, or
/// `W_V ↔ W_O` in Attention):
///
///   - Upstream:   `W_prev[i, :]  ↦  W_prev[i, :] * s_i`       (absorbed FOR FREE into row scales!)
///   - Downstream: `W_next[:, i]  ↦  W_next[:, i] / s_i`       (equalizes outliers & `H_ii`!)
///   - Hessian:    `H_next[i, j]  ↦  H_next[i, j] * s_i * s_j`
///
/// Minimizing `(sum_i s_i^2 H_ii) * (sum_i s_i^{-2} ||W_{:,i}||^2)` yields
/// `s_i = (||W_{:,i}||_2 / sqrt(H_ii))^alpha` (with Cauchy–Schwarz optimum `alpha = 0.5`),
/// normalized to geometric mean 1 and clamped to `[min_scale, max_scale]` for FP16 safety.
pub fn compute_free_column_gauge(
    w_next: &[f64],
    rows: usize,
    cols: usize,
    h_diag: &[f64],
    alpha: f64,
    max_ratio: f64,
) -> Vec<f64> {
    assert_eq!(w_next.len(), rows * cols);
    assert_eq!(h_diag.len(), cols);

    let mut col_norm = vec![0.0f64; cols];
    for r in 0..rows {
        let row = &w_next[r * cols..(r + 1) * cols];
        for c in 0..cols {
            col_norm[c] += row[c] * row[c];
        }
    }
    for v in &mut col_norm {
        *v = (*v / (rows.max(1) as f64)).sqrt().max(1e-12);
    }

    let mut log_s = vec![0.0f64; cols];
    let mut mean_log = 0.0;
    for c in 0..cols {
        let h_rms = h_diag[c].max(1e-12).sqrt();
        // s_c = (col_norm / h_rms)^alpha -> W_next[:,c] /= s_c scales UP high-H columns!
        let ls = alpha * (col_norm[c].ln() - h_rms.ln());
        log_s[c] = ls;
        mean_log += ls;
    }
    mean_log /= cols.max(1) as f64;
    let lim = max_ratio.max(1.0).ln();

    log_s
        .into_iter()
        .map(|ls| (ls - mean_log).clamp(-lim, lim).exp())
        .collect()
}

/// Apply a diagonal column gauge `s[0..cols]` to `(W_next, H_next)`:
/// `W_next[:, c] /= s[c]`, `H_next[i, j] *= s[i] * s[j]`.
/// (Caller scales rows of the paired upstream matrix `W_prev[c, :] *= s[c]`.)
pub fn apply_column_gauge_to_downstream(
    w_next: &[f64],
    h_next: &[f64],
    rows: usize,
    cols: usize,
    s: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    assert_eq!(w_next.len(), rows * cols);
    assert_eq!(h_next.len(), cols * cols);
    assert_eq!(s.len(), cols);

    let inv_s: Vec<f64> = s.iter().map(|&v| 1.0 / v).collect();
    let mut w_out = vec![0.0f64; rows * cols];
    for r in 0..rows {
        let src = &w_next[r * cols..(r + 1) * cols];
        let dst = &mut w_out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c] = src[c] * inv_s[c];
        }
    }
    let mut h_out = vec![0.0f64; cols * cols];
    for i in 0..cols {
        let si = s[i];
        let src = &h_next[i * cols..(i + 1) * cols];
        let dst = &mut h_out[i * cols..(i + 1) * cols];
        for j in 0..cols {
            dst[j] = src[j] * si * s[j];
        }
    }
    (w_out, h_out)
}

/// Guard for Stage 1 free-column `v_proj -> o_proj` gauge rescaling.
///
/// Free-column `v_proj -> o_proj` rescaling requires BOTH:
/// - a dedicated `v_proj` (`has_v_proj == true`): Gemma 4 global attention layers
///   (`attention_k_eq_v = true`, e.g. `{5,11,17,23,29}` on 26B-A4B and
///   `{5,11,17,23,29,35,41,47}` on 12B) omit `v_proj` and reuse `K`, so rescaling
///   would corrupt the shared key path.
/// - no pre-`o_proj` nonlinear sigmoid gate (`has_pre_o_sigmoid_gate == false`):
///   Beam 1.0 applies a learned sigmoid gate (`self_attn.gate_proj` + `gate_bias`)
///   immediately before `o_proj`, breaking bilinear `V -> O` invariance.
///
/// Theorem 5 Cauchy-Schwarz `up_proj -> down_proj` rescaling remains valid across all
/// dense and routed MoE GeGLU/SwiGLU MLPs regardless of this guard.
#[inline]
pub fn should_rescale_vo(has_v_proj: bool, has_pre_o_sigmoid_gate: bool) -> bool {
    has_v_proj && !has_pre_o_sigmoid_gate
}

/// Compute Stage 1 free-column `v_proj -> o_proj` Cauchy-Schwarz gauge if and only if
/// [`should_rescale_vo`] permits it; returns `None` when guarded off (Gemma 4 global
/// `K=V` layers or Beam 1.0 pre-`o_proj` sigmoid-gated attention).
pub fn compute_guarded_vo_column_gauge(
    w_o: &[f64],
    rows: usize,
    cols: usize,
    h_o_diag: &[f64],
    alpha: f64,
    max_ratio: f64,
    has_v_proj: bool,
    has_pre_o_sigmoid_gate: bool,
) -> Option<Vec<f64>> {
    if !should_rescale_vo(has_v_proj, has_pre_o_sigmoid_gate) {
        return None;
    }
    Some(compute_free_column_gauge(
        w_o, rows, cols, h_o_diag, alpha, max_ratio,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn soft_htwist_vjp_matches_finite_differences() {
        let test_points = [
            [0.37, -1.22, 2.41, -0.68],
            [0.05, 1.95, -0.04, 2.03],
            [1.02, -0.98, 1.04, -1.01],
            [0.52, 0.48, -1.49, 1.53],
        ];
        let u = [0.7, -1.3, 0.4, 2.1];
        let eps = 1e-6;
        for &v in &test_points {
            let (_, cache) = soft_htwist_forward_and_vjp(v, 3, 0.35, 1.2);
            let ana = cache.vjp(u);
            for i in 0..4 {
                let mut vp = v;
                let mut vm = v;
                vp[i] += eps;
                vm[i] -= eps;
                let (fp, _) = soft_htwist_forward_and_vjp(vp, 3, 0.35, 1.2);
                let (fm, _) = soft_htwist_forward_and_vjp(vm, 3, 0.35, 1.2);
                let mut num = 0.0;
                for j in 0..4 {
                    num += u[j] * (fp[j] - fm[j]) / (2.0 * eps);
                }
                assert!(
                    (ana[i] - num).abs() < 1e-5,
                    "VJP mismatch at v={v:?} coord {i}: ana={} num={}",
                    ana[i],
                    num
                );
            }
        }
    }

    #[test]
    fn null_space_projector_filters_active_and_preserves_null() {
        let h = vec![1.0; 16];
        let proj = NullSpaceProjector::new(&h, 4, 0.01);
        let active = [1.0, 1.0, 1.0, 1.0];
        let mut out_a = [0.0; 4];
        proj.apply(&active, &mut out_a);
        for &v in &out_a {
            assert!(v.abs() < 0.005, "active vector not suppressed: {out_a:?}");
        }
        let null_v = [1.0, -1.0, 1.0, -1.0];
        let mut out_n = [0.0; 4];
        proj.apply(&null_v, &mut out_n);
        for i in 0..4 {
            assert!(
                (out_n[i] - null_v[i]).abs() < 1e-9,
                "null vector not preserved: {out_n:?}"
            );
        }
    }

    #[test]
    fn gauge_descent_crosses_voronoi_boundary_along_null_space() {
        let w = [0.35, 0.30, 0.25, 0.20];
        let h = vec![1.0f64; 16];
        let ptq_cfg = HTwistPtqConfig {
            k_bits: 2,
            scale_mode: ScaleMode::RowFloat,
            incoherence: IncoherenceMode::None,
            use_ldlq: false,
            hessian_damp: 0.01,
        };
        let (sym0, q0) = quantize_htwist_euclidean(w, 2);
        let init_err: f64 = (0..4).map(|i| q0[i] - w[i]).sum::<f64>().powi(2);

        let init_layer = HTwistLayer {
            rows: 1,
            cols: 4,
            chunks: 1,
            k_bits: 2,
            symbols: vec![sym0],
            group_chunks: 1,
            num_groups: 1,
            group_scales: vec![1.0],
            scale_mode: ScaleMode::RowFloat,
            in_signs: None,
            incoherence: IncoherenceMode::None,
        };
        let gcfg = GaugeDescentConfig {
            mode: GaugeMode::NullSpaceProjected,
            init: GaugeInit::FromWeights,
            steps: 80,
            damp_ratio: 0.0,
            mu_ratio: 0.005,
            prox_lambda: 0.0,
            refine_scales_h: false,
            scale_update_every: 0,
            ..Default::default()
        };
        let refined = refine_htwist_gauge_par(&w, &h, &init_layer, &ptq_cfg, &gcfg, 1);
        let w_hat = refined.dequantize_dense();
        let final_err: f64 = (0..4).map(|i| w_hat[i] - w[i]).sum::<f64>().powi(2);
        assert!(
            final_err < init_err * 0.25,
            "expected Gauge Descent to cross Voronoi boundary! init_err={init_err}, final_err={final_err}, w_hat={w_hat:?}"
        );
    }

    #[test]
    fn free_column_gauge_preserves_exact_product_and_reduces_outlier_distortion() {
        // W_down (rows=8, cols=16) with one huge activation outlier channel (H_00 = 100)
        // and one tiny-H weight outlier channel (H_11 = 0.01, W_col1 = 5.0).
        let rows = 8;
        let cols = 16;
        let mut w = vec![0.1f64; rows * cols];
        for r in 0..rows {
            w[r * cols + 1] = if r % 2 == 0 { 3.0 } else { -3.0 };
        }
        let mut h = vec![0.0f64; cols * cols];
        for i in 0..cols {
            h[i * cols + i] = if i == 0 { 100.0 } else if i == 1 { 0.01 } else { 1.0 };
        }
        let h_diag: Vec<f64> = (0..cols).map(|i| h[i * cols + i]).collect();
        let s = compute_free_column_gauge(&w, rows, cols, &h_diag, 0.5, 8.0);
        // Column 0 (high H) should get s < 1 (so W_down[:,0] /= s scales UP!)
        // Column 1 (high W, low H) should get s > 1 (so W_down[:,1] /= s scales DOWN!)
        assert!(s[0] < s[1] * 0.25, "expected s[0] << s[1], got s[0]={}, s[1]={}", s[0], s[1]);

        let (w_g, h_g) = apply_column_gauge_to_downstream(&w, &h, rows, cols, &s);
        // Exact functional invariance: W_g * diag(s) == W
        for r in 0..rows {
            for c in 0..cols {
                assert!((w_g[r * cols + c] * s[c] - w[r * cols + c]).abs() < 1e-12);
            }
        }
        // Check quadratic signal preservation: tr(W_g H_g W_g^T) == tr(W H W^T)
        let mut sig_orig = 0.0;
        let mut sig_g = 0.0;
        for r in 0..rows {
            for c in 0..cols {
                sig_orig += w[r * cols + c].powi(2) * h[c * cols + c];
                sig_g += w_g[r * cols + c].powi(2) * h_g[c * cols + c];
            }
        }
        assert!((sig_orig - sig_g).abs() < 1e-10);
    }

    #[test]
    fn should_rescale_vo_guards_gemma4_kv_and_beam_sigmoid_gate() {
        // Standard attention with v_proj and no pre-o_proj gate: allow VO gauge
        assert!(should_rescale_vo(true, false));
        // Gemma 4 global K=V layer (no v_proj): must skip VO gauge
        assert!(!should_rescale_vo(false, false));
        // Beam 1.0 attention (has v_proj, has pre-o_proj sigmoid gate): must skip VO gauge
        assert!(!should_rescale_vo(true, true));
        // Both absent/gated: must skip VO gauge
        assert!(!should_rescale_vo(false, true));

        let rows = 8;
        let cols = 16;
        let w = vec![0.25f64; rows * cols];
        let mut h_diag = vec![1.0f64; cols];
        h_diag[0] = 64.0;
        assert!(compute_guarded_vo_column_gauge(&w, rows, cols, &h_diag, 0.5, 2.0, false, false).is_none());
        assert!(compute_guarded_vo_column_gauge(&w, rows, cols, &h_diag, 0.5, 2.0, true, true).is_none());
        let s_vo = compute_guarded_vo_column_gauge(&w, rows, cols, &h_diag, 0.5, 2.0, true, false)
            .expect("standard attention must allow VO gauge");
        assert_eq!(s_vo.len(), cols);
        // Up->down MLP gauge remains unconditionally active even when VO is guarded off
        let s_mlp = compute_free_column_gauge(&w, rows, cols, &h_diag, 0.5, 2.0);
        assert_eq!(s_mlp.len(), cols);
        assert!(s_mlp[0] < s_mlp[1]);
    }
}

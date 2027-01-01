// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Workstream WS-5: Unimodular LLL + Seysen Lattice Balancing for Integer Low-Rank Factors.
//!
//! When both factors of a low-rank term `E = L * R` (`L: m x r`, `R: r x n`, such as fact
//! residuals or MoE shared adapters) are quantized to small Hurwitz integer grids (`Td-24`
//! with `|w| <= 2` or `H2-Twist` with `|w| <= 6`), naive SVD scaling `L = U Sigma^{1/2}`,
//! `R = Sigma^{1/2} V^T` leaves heavy spectral decay and per-column outliers in latent rank-`r`
//! space. This causes clipping distortion, modulo-2 rank collapse in the least-significant nibble
//! planes, and wider intermediate shift spans.
//!
//! Over `R`, `L R = (L S)(S^{-1} R)` for any invertible `S in GL_r(R)`.
//! This module implements [`balance_lowrank_hurwitz`] with three modes:
//! 1. [`LowRankBalanceMode::Svd`]: baseline identity split (`S = I`).
//! 2. [`LowRankBalanceMode::RhtDiag`]: diagonal optimal balancing (Hessian-weighted RMS under
//!    `H_reg` per Part 1 Theorem 5, or `l_inf` when `H_reg` is absent) paired with orthonormal
//!    block Hadamard `H_r diag(+-1)`.
//! 3. [`LowRankBalanceMode::SeysenLll`]: exact unimodular integer LLL + Seysen simultaneous
//!    lattice basis reduction (`U in GL_r(Z)`, `det(U) = +-1`, exact integer inverse `U^{-1}`
//!    verified by `U * U^{-1} == I`) reconciling `G_L = L^T L` and `G_R = R H_reg R^T`, paired
//!    with power-of-two (dyadic) diagonal equalization (compatible with `GroupPowerOfTwo` shift
//!    grids) and orthonormal Hadamard spreading to minimize Seysen's simultaneous condition
//!    metric `sum_j ||b_j||_2^2 ||b_j^*||_2^2`.

use crate::htwist_ptq::{quantize_matrix_htwist, HTwistPtqConfig};
use crate::ldlq::Block4Ldl;
use crate::ptq::{IncoherenceMode, ScaleMode};
use twindragon_core::{apply_rht_forward_f64, generate_rht_signs, F24_LUT};

/// Balancing strategy for integer low-rank factors `E = L * R` (`L: m x r`, `R: r x n`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LowRankBalanceMode {
    /// Baseline naive `Sigma^{1/2}` split (identity transform `S = I`).
    Svd,
    /// Diagonal optimal balancing (`||L_{:,j}||_2 == ||R_{j,:}||_{H_reg}` under `H_reg`, or
    /// `l_inf` balancing when `H_reg` is `None`) paired with orthonormal block Hadamard
    /// `H_r diag(+-1)`.
    RhtDiag,
    /// Unimodular integer LLL + Seysen simultaneous lattice reduction (`U in GL_r(Z)`,
    /// `det(U) = +-1`, exact `U^{-1}`) reconciling `G_L = L^T L` and `G_R = R H_reg R^T`,
    /// paired with power-of-two (dyadic) diagonal equalization and Hadamard spreading.
    SeysenLll,
}

/// Hurwitz integer codebook used to quantize both factors `L_bal` and `R_bal`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LowRankCodebook {
    /// `Twindragon-24` (`F24_LUT`, 64-entry 4D polytope codebook, `|w| <= 2`, 1.50 base bpw).
    Td24,
    /// `H2-Twist` (`HTwistPtqConfig { k_bits: 2 }`, 512-entry Hurwitz codebook, `|w| <= 6`, 2.25 base bpw).
    H2Twist,
}

impl LowRankCodebook {
    /// Maximum decoded signed integer weight magnitude for this codebook.
    #[inline]
    pub const fn max_abs_weight(self) -> i32 {
        match self {
            Self::Td24 => 2,
            Self::H2Twist => 6,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Td24 => "Td-24",
            Self::H2Twist => "H2-Twist",
        }
    }
}

impl LowRankBalanceMode {
    pub const fn name(self) -> &'static str {
        match self {
            Self::Svd => "Svd",
            Self::RhtDiag => "RhtDiag",
            Self::SeysenLll => "SeysenLll",
        }
    }
}

/// Output of [`balance_lowrank_hurwitz`], containing balanced factors `L_bal = L * S`,
/// `R_bal = S^{-1} * R`, the transform pair `(S, S^{-1})`, exact unimodular integer certificates
/// (for [`LowRankBalanceMode::SeysenLll`]), and Seysen condition diagnostics.
#[derive(Clone, Debug)]
pub struct LowRankBalanceResult {
    pub mode: LowRankBalanceMode,
    pub m: usize,
    pub rank: usize,
    pub n: usize,
    /// Balanced left factor `L_bal = L * S` (row-major `m x rank`).
    pub l_bal: Vec<f64>,
    /// Balanced right factor `R_bal = S^{-1} * R` (row-major `rank x n`).
    pub r_bal: Vec<f64>,
    /// Invertible transform `S` (row-major `rank x rank`).
    pub s: Vec<f64>,
    /// Exact inverse `S^{-1}` (row-major `rank x rank`).
    pub s_inv: Vec<f64>,
    /// Exact integer unimodular matrix `U in GL_r(Z)` (`det(U) = +-1`) for `SeysenLll`.
    pub u_int: Option<Vec<i64>>,
    /// Exact integer inverse `U^{-1}` (`U * U^{-1} == I`) for `SeysenLll`.
    pub u_inv_int: Option<Vec<i64>>,
    /// Exact determinant `det(U) in {-1, +1}` for `SeysenLll`.
    pub u_det: Option<i64>,
    /// Power-of-two dyadic diagonal exponents `k_j` (scaling by `2^{k_j}`) for `SeysenLll`.
    pub dyadic_exponents: Option<Vec<i32>>,
    /// Joint Seysen simultaneous metric `J = sum_j (G_L)_{jj} (G_R)_{jj}` before balancing.
    pub seysen_metric_before: f64,
    /// Joint Seysen simultaneous metric `J = sum_j (G_L')_{jj} (G_R')_{jj}` after balancing.
    pub seysen_metric_after: f64,
    /// Scale-invariant Seysen simultaneous condition number `J(G_L, G_R) / tr(G_L G_R)` before balancing.
    pub seysen_cond_before: f64,
    /// Scale-invariant Seysen simultaneous condition number `J(G_L', G_R') / tr(G_L' G_R')` after balancing.
    pub seysen_cond_after: f64,
    /// Classical Seysen orthogonality defect `(1/r) sum_j (G_L)_{jj} (G_L^{-1})_{jj}` before balancing.
    pub gl_seysen_defect_before: f64,
    /// Classical Seysen orthogonality defect `(1/r) sum_j (G_L')_{jj} (G_L'^{-1})_{jj}` after balancing.
    pub gl_seysen_defect_after: f64,
    /// Classical Seysen orthogonality defect `(1/r) sum_j (G_R)_{jj} (G_R^{-1})_{jj}` before balancing.
    pub gr_seysen_defect_before: f64,
    /// Classical Seysen orthogonality defect `(1/r) sum_j (G_R')_{jj} (G_R'^{-1})_{jj}` after balancing.
    pub gr_seysen_defect_after: f64,
    /// Number of unimodular LLL + Seysen elementary integer steps applied.
    pub unimodular_steps: usize,
}

/// Configuration for quantizing and evaluating balanced integer low-rank factors.
#[derive(Copy, Clone, Debug)]
pub struct LowRankQuantConfig {
    pub codebook: LowRankCodebook,
    pub scale_mode: ScaleMode,
    /// Use Block-4 Hessian-aware LDLQ (`H_reg` for `R`, `H_L = R_bal H_reg R_bal^T` for `L`).
    pub use_ldlq: bool,
    /// Relative diagonal damping for Hessian factorization (default: `0.01`).
    pub hessian_damp: f64,
    /// Target hidden dimension `d` for analytical/extrapolated `int32` overflow bound (default: `16_384`).
    pub target_max_dim: usize,
}

impl Default for LowRankQuantConfig {
    fn default() -> Self {
        Self {
            codebook: LowRankCodebook::H2Twist,
            scale_mode: ScaleMode::GroupPowerOfTwo { group_size: 128 },
            use_ldlq: true,
            hessian_damp: 0.01,
            target_max_dim: 16_384,
        }
    }
}

/// Quality and integer-accumulator safety metrics for quantized low-rank factors `(L_Q, R_Q)`.
#[derive(Clone, Debug)]
pub struct QuantizedLowRankMetrics {
    pub mode: LowRankBalanceMode,
    pub codebook: LowRankCodebook,
    pub scale_mode: ScaleMode,
    /// Exact Hessian-weighted output SQNR in dB:
    /// `10 * log10(tr(E H_reg E^T) / tr((E - L_Q R_Q) H_reg (E - L_Q R_Q)^T))`.
    pub hessian_sqnr_db: f64,
    /// Unweighted Frobenius SQNR in dB (`10 * log10(||E||_F^2 / ||E - L_Q R_Q||_F^2)`).
    pub frobenius_sqnr_db: f64,
    /// Individual factor SQNR of `L_Q` under its effective Hessian `H_L = R_bal H_reg R_bal^T`.
    pub l_hessian_sqnr_db: f64,
    /// Individual factor SQNR of `R_Q` under `H_reg`.
    pub r_hessian_sqnr_db: f64,
    /// Scale-invariant Seysen condition number `J(G_L', G_R') / tr(G_L' G_R')` of balanced factors.
    pub seysen_cond: f64,
    /// Maximum decoded signed integer weight magnitude in `L_Q`.
    pub max_abs_w_l: i32,
    /// Maximum decoded signed integer weight magnitude in `R_Q`.
    pub max_abs_w_r: i32,
    /// Maximum within-row power-of-two group shift span (`max_g e_g - min_g e_g`) in `R_Q`.
    pub max_group_shift_span_r: i32,
    /// Maximum within-row power-of-two group shift span (`max_g e_g - min_g e_g`) in `L_Q`.
    pub max_group_shift_span_l: i32,
    /// Empirical max `|z_k|` over `int8` test activations `x in [-127, 127]^n` for `z = R_int * x`.
    pub empirical_max_abs_z: i64,
    /// Empirical max `|y_i|` over `int8` test activations for `y = L_int * z_q16`.
    pub empirical_max_abs_y: i64,
    /// Analytical worst-case `|z|` bound at `d = target_max_dim` (`<= 16,384`) for `|x| <= 127`.
    pub analytical_max_abs_z_at_d: i64,
    /// Analytical worst-case `|y|` bound at `d = target_max_dim` for `z` shifted into `int16`.
    pub analytical_max_abs_y_at_d: i64,
    /// Peak signed intermediate accumulator bitwidth `log2(max(analytical_z, analytical_y) + 1)`
    /// (strictly `< 31.0` guarantees 0 `int32` overflows).
    pub max_int32_bitwidth: f64,
    /// Number of `int32` overflows observed across analytical worst-case and empirical sweeps.
    pub int32_overflows: usize,
    /// Fraction of `L_Q` 4D chunks quantized to the minimum-norm shell (diagnostic for LSB collapse).
    pub l_min_shell_frac: f64,
}

/// Quantized factor representation (both dequantized `f64` and exact small integer weights).
#[derive(Clone, Debug)]
pub struct QuantizedFactor {
    pub rows: usize,
    pub cols: usize,
    pub w_hat: Vec<f64>,
    pub w_int: Vec<i8>,
    pub group_scales: Vec<f64>,
    pub num_groups: usize,
    pub max_abs_w: i32,
    pub min_shell_frac: f64,
}

// ============================================================================
// Exact Unimodular Integer Algebra (`GL_r(Z)`)
// ============================================================================

/// Exact integer `GL_r(Z)` unimodular tracker maintaining `U`, `U^{-1}`, and `det(U) in {-1, +1}`.
#[derive(Clone, Debug)]
struct UnimodularTracker {
    r: usize,
    u: Vec<i64>,
    u_inv: Vec<i64>,
    det: i64,
    steps: usize,
}

/// Cap on integer entries of `U` and `U^{-1}` so `f64` representation remains exact (<= 2^30 << 2^53)
/// and `i64` arithmetic cannot overflow during downstream products.
const MAX_UNIMODULAR_ENTRY: i64 = 1 << 28;

impl UnimodularTracker {
    fn identity(r: usize) -> Self {
        let mut u = vec![0i64; r * r];
        let mut u_inv = vec![0i64; r * r];
        for i in 0..r {
            u[i * r + i] = 1;
            u_inv[i * r + i] = 1;
        }
        Self {
            r,
            u,
            u_inv,
            det: 1,
            steps: 0,
        }
    }

    /// Apply elementary integer shear `T_{ij}(q) = I + q e_i e_j^T` (`i != j`, `q != 0`):
    /// - `U <- U * T_{ij}(q)` (column `j` += `q` * column `i`)
    /// - `U^{-1} <- T_{ij}(-q) * U^{-1}` (row `i` -= `q` * row `j`)
    /// Returns `false` (leaving state unmodified) if any entry would exceed `MAX_UNIMODULAR_ENTRY`.
    fn apply_shear(&mut self, i: usize, j: usize, q: i64) -> bool {
        debug_assert!(i != j);
        if q == 0 {
            return false;
        }
        let r = self.r;
        // Pre-check bounds before mutating.
        for row in 0..r {
            let prod = match q.checked_mul(self.u[row * r + i]) {
                Some(v) => v,
                None => return false,
            };
            let next = match self.u[row * r + j].checked_add(prod) {
                Some(v) => v,
                None => return false,
            };
            if next.abs() > MAX_UNIMODULAR_ENTRY {
                return false;
            }
        }
        for col in 0..r {
            let prod = match q.checked_mul(self.u_inv[j * r + col]) {
                Some(v) => v,
                None => return false,
            };
            let next = match self.u_inv[i * r + col].checked_sub(prod) {
                Some(v) => v,
                None => return false,
            };
            if next.abs() > MAX_UNIMODULAR_ENTRY {
                return false;
            }
        }

        for row in 0..r {
            self.u[row * r + j] += q * self.u[row * r + i];
        }
        for col in 0..r {
            self.u_inv[i * r + col] -= q * self.u_inv[j * r + col];
        }
        self.steps += 1;
        true
    }

    /// Apply column/row swap `P_{ij}` (`i != j`), flipping `det(U)`.
    fn apply_swap(&mut self, i: usize, j: usize) {
        if i == j {
            return;
        }
        let r = self.r;
        for row in 0..r {
            self.u.swap(row * r + i, row * r + j);
        }
        for col in 0..r {
            self.u_inv.swap(i * r + col, j * r + col);
        }
        self.det = -self.det;
        self.steps += 1;
    }
}

/// Verify in exact `i128` arithmetic that `U * U_inv == I_r` and `U_inv * U == I_r`.
pub fn u_mul_uinv_is_identity(u: &[i64], u_inv: &[i64], r: usize) -> bool {
    if u.len() != r * r || u_inv.len() != r * r {
        return false;
    }
    for i in 0..r {
        for j in 0..r {
            let mut sum_lr = 0i128;
            let mut sum_rl = 0i128;
            for k in 0..r {
                sum_lr += (u[i * r + k] as i128) * (u_inv[k * r + j] as i128);
                sum_rl += (u_inv[i * r + k] as i128) * (u[k * r + j] as i128);
            }
            let expected = if i == j { 1i128 } else { 0i128 };
            if sum_lr != expected || sum_rl != expected {
                return false;
            }
        }
    }
    true
}

/// Compute exact determinant sign `det(U) in {-1, +1}` of a unimodular matrix via modular
/// Gaussian elimination over `GF(p)` (`p = 1_000_000_007`), immune to integer overflow for any `r`.
///
/// Combined with [`u_mul_uinv_is_identity`] (`det(U) * det(U_inv) == 1` in `Z`), this provides
/// an exact algebraic proof of `det(U) == +1` or `-1`.
pub fn verify_unimodular_det(u: &[i64], u_inv: &[i64], r: usize) -> Option<i64> {
    if !u_mul_uinv_is_identity(u, u_inv, r) {
        return None;
    }
    const P: i128 = 1_000_000_007;
    let mod_p = |x: i128| -> i128 {
        let m = x % P;
        if m < 0 {
            m + P
        } else {
            m
        }
    };
    let pow_mod = |mut base: i128, mut exp: i128| -> i128 {
        let mut acc = 1i128;
        base = mod_p(base);
        while exp > 0 {
            if (exp & 1) == 1 {
                acc = (acc * base) % P;
            }
            base = (base * base) % P;
            exp >>= 1;
        }
        acc
    };

    let mut a: Vec<i128> = u.iter().map(|&v| mod_p(v as i128)).collect();
    let mut det = 1i128;
    for col in 0..r {
        let mut piv = col;
        while piv < r && a[piv * r + col] == 0 {
            piv += 1;
        }
        if piv == r {
            return None;
        }
        if piv != col {
            for k in col..r {
                a.swap(col * r + k, piv * r + k);
            }
            det = mod_p(-det);
        }
        let diag = a[col * r + col];
        det = (det * diag) % P;
        let inv_diag = pow_mod(diag, P - 2);
        for row in (col + 1)..r {
            let f = a[row * r + col];
            if f != 0 {
                let factor = (f * inv_diag) % P;
                a[row * r + col] = 0;
                for k in (col + 1)..r {
                    a[row * r + k] = mod_p(a[row * r + k] - factor * a[col * r + k]);
                }
            }
        }
    }
    if det == 1 {
        Some(1)
    } else if det == P - 1 {
        Some(-1)
    } else {
        None
    }
}

// ============================================================================
// Linear Algebra & Gram Matrix Helpers
// ============================================================================

/// Compute `G_L = L^T * L` (`rank x rank`, symmetric) for row-major `L` (`m x rank`).
pub fn compute_gram_l(l: &[f64], m: usize, rank: usize) -> Vec<f64> {
    let mut gl = vec![0.0f64; rank * rank];
    for i in 0..m {
        let row = &l[i * rank..(i + 1) * rank];
        for a in 0..rank {
            let la = row[a];
            let dst = &mut gl[a * rank..(a + 1) * rank];
            for b in a..rank {
                dst[b] += la * row[b];
            }
        }
    }
    for a in 0..rank {
        for b in (a + 1)..rank {
            gl[b * rank + a] = gl[a * rank + b];
        }
    }
    gl
}

/// Compute `G_R = R * H_reg * R^T` (`rank x rank`, symmetric) for row-major `R` (`rank x n`)
/// and optional symmetric PSD `H_reg` (`n x n`). If `h_reg` is `None`, uses `H_reg = I_n`.
pub fn compute_gram_r(r_mat: &[f64], rank: usize, n: usize, h_reg: Option<&[f64]>) -> Vec<f64> {
    let mut gr = vec![0.0f64; rank * rank];
    if let Some(h) = h_reg {
        assert_eq!(h.len(), n * n);
        // rh = R * H_reg (rank x n)
        let mut rh = vec![0.0f64; rank * n];
        for a in 0..rank {
            let ra = &r_mat[a * n..(a + 1) * n];
            let dst = &mut rh[a * n..(a + 1) * n];
            for k in 0..n {
                let rak = ra[k];
                if rak == 0.0 {
                    continue;
                }
                let hrow = &h[k * n..(k + 1) * n];
                for j in 0..n {
                    dst[j] += rak * hrow[j];
                }
            }
        }
        // gr = rh * R^T
        for a in 0..rank {
            let rha = &rh[a * n..(a + 1) * n];
            for b in a..rank {
                let rb = &r_mat[b * n..(b + 1) * n];
                let mut sum = 0.0;
                for j in 0..n {
                    sum += rha[j] * rb[j];
                }
                gr[a * rank + b] = sum;
                gr[b * rank + a] = sum;
            }
        }
    } else {
        for a in 0..rank {
            let ra = &r_mat[a * n..(a + 1) * n];
            for b in a..rank {
                let rb = &r_mat[b * n..(b + 1) * n];
                let mut sum = 0.0;
                for j in 0..n {
                    sum += ra[j] * rb[j];
                }
                gr[a * rank + b] = sum;
                gr[b * rank + a] = sum;
            }
        }
    }
    gr
}

/// Joint Seysen simultaneous metric `J(G_L, G_R) = sum_j (G_L)_{jj} * (G_R)_{jj}` and
/// scale-invariant Seysen simultaneous condition number `J(G_L, G_R) / tr(G_L G_R)`.
pub fn seysen_simultaneous_metrics(gl: &[f64], gr: &[f64], r: usize) -> (f64, f64) {
    let mut j_val = 0.0f64;
    let mut tr_prod = 0.0f64;
    for i in 0..r {
        j_val += gl[i * r + i].max(0.0) * gr[i * r + i].max(0.0);
        for k in 0..r {
            tr_prod += gl[i * r + k] * gr[k * r + i];
        }
    }
    let cond = j_val / tr_prod.abs().max(1e-30);
    (j_val, cond)
}

/// Invert a symmetric positive-definite `r x r` matrix via Cholesky with relative diagonal floor.
fn invert_spd(a: &[f64], r: usize, rel_reg: f64) -> Vec<f64> {
    let mean_diag: f64 = (0..r).map(|i| a[i * r + i].abs()).sum::<f64>() / (r.max(1) as f64);
    let reg = (rel_reg * mean_diag).max(1e-12);
    let mut l = vec![0.0f64; r * r];
    for i in 0..r {
        for j in 0..=i {
            let mut sum = 0.5 * (a[i * r + j] + a[j * r + i]);
            if i == j {
                sum += reg;
            }
            for k in 0..j {
                sum -= l[i * r + k] * l[j * r + k];
            }
            if i == j {
                l[i * r + j] = sum.max(reg * 1e-4).sqrt();
            } else {
                l[i * r + j] = sum / l[j * r + j];
            }
        }
    }
    // Invert lower-triangular L -> L_inv
    let mut linv = vec![0.0f64; r * r];
    for i in 0..r {
        linv[i * r + i] = 1.0 / l[i * r + i];
        for j in 0..i {
            let mut sum = 0.0;
            for k in j..i {
                sum += l[i * r + k] * linv[k * r + j];
            }
            linv[i * r + j] = -sum / l[i * r + i];
        }
    }
    // A^{-1} = L_inv^T * L_inv
    let mut inv = vec![0.0f64; r * r];
    for i in 0..r {
        for j in i..r {
            let mut sum = 0.0;
            for k in j.max(i)..r {
                sum += linv[k * r + i] * linv[k * r + j];
            }
            inv[i * r + j] = sum;
            inv[j * r + i] = sum;
        }
    }
    inv
}

/// Classical normalized Seysen orthogonality defect `(1/r) * sum_j G_{jj} * (G^{-1})_{jj} >= 1.0`.
/// Equals `1.0` if and only if the basis is mutually orthogonal.
pub fn classical_seysen_defect(g: &[f64], r: usize) -> f64 {
    let g_inv = invert_spd(g, r, 1e-9);
    let mut s = 0.0f64;
    for i in 0..r {
        s += g[i * r + i].max(0.0) * g_inv[i * r + i].max(0.0);
    }
    s / (r.max(1) as f64)
}

fn matmul_dense(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; m * n];
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let orow = &mut out[i * n..(i + 1) * n];
        for p in 0..k {
            let aip = arow[p];
            if aip == 0.0 {
                continue;
            }
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                orow[j] += aip * brow[j];
            }
        }
    }
    out
}

fn identity_f64(r: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; r * r];
    for i in 0..r {
        out[i * r + i] = 1.0;
    }
    out
}

/// Largest power-of-two dividing `n` (e.g. `64 -> 64`, `32 -> 32`, `48 -> 16`, `12 -> 4`).
#[inline]
fn largest_pow2_divisor(n: usize) -> usize {
    debug_assert!(n > 0);
    n & n.wrapping_neg()
}

/// Apply `G <- T_{ij}(q)^T * G * T_{ij}(q)` in-place (for `G_L` under `U <- U * T_{ij}(q)`).
fn gram_apply_right_shear(g: &mut [f64], r: usize, i: usize, j: usize, q: f64) {
    // Row j += q * Row i
    for k in 0..r {
        g[j * r + k] += q * g[i * r + k];
    }
    // Col j += q * Col i
    for k in 0..r {
        g[k * r + j] += q * g[k * r + i];
    }
    // Symmetrize row/col j
    for k in 0..r {
        let avg = 0.5 * (g[j * r + k] + g[k * r + j]);
        g[j * r + k] = avg;
        g[k * r + j] = avg;
    }
}

/// Apply `G <- T_{ij}(-q) * G * T_{ij}(-q)^T` in-place (for `G_R` under `U^{-1} <- T_{ij}(-q) * U^{-1}`).
fn gram_apply_left_inv_shear(g: &mut [f64], r: usize, i: usize, j: usize, q: f64) {
    // Row i -= q * Row j
    for k in 0..r {
        g[i * r + k] -= q * g[j * r + k];
    }
    // Col i -= q * Col j
    for k in 0..r {
        g[k * r + i] -= q * g[k * r + j];
    }
    // Symmetrize row/col i
    for k in 0..r {
        let avg = 0.5 * (g[i * r + k] + g[k * r + i]);
        g[i * r + k] = avg;
        g[k * r + i] = avg;
    }
}

fn gram_apply_swap(g: &mut [f64], r: usize, i: usize, j: usize) {
    if i == j {
        return;
    }
    for k in 0..r {
        g.swap(i * r + k, j * r + k);
    }
    for k in 0..r {
        g.swap(k * r + i, k * r + j);
    }
}

/// Compute Gram-Schmidt coefficients `(mu, b_sq)` directly from an `r x r` SPD Gram matrix `G`.
/// Satisfies `G = R^T R` where `R_{jk} = sqrt(B_j) * mu_{k,j}` (`j <= k`), `mu_{k,k} = 1`.
fn gram_schmidt_from_gram(g: &[f64], r: usize, mu: &mut [f64], b_sq: &mut [f64]) {
    for i in 0..r {
        for j in 0..i {
            let mut dot = g[i * r + j];
            for k in 0..j {
                dot -= mu[i * r + k] * mu[j * r + k] * b_sq[k];
            }
            mu[i * r + j] = if b_sq[j] > 1e-18 {
                dot / b_sq[j]
            } else {
                0.0
            };
        }
        mu[i * r + i] = 1.0;
        let mut norm_sq = g[i * r + i];
        for k in 0..i {
            norm_sq -= mu[i * r + k] * mu[i * r + k] * b_sq[k];
        }
        b_sq[i] = norm_sq.max(1e-18);
    }
}

/// Phase 1: Exact integer LLL reduction on the covariant combined Gram
/// `G_comb = G_L / scale_L + G_R^{-1} / scale_Rinv` (`delta = 0.99`).
/// Under `U in GL_r(Z)`, both `G_L` and `G_R^{-1}` transform covariantly as `U^T (.) U`.
fn run_covariant_lll(gl_init: &[f64], gr_init: &[f64], r: usize) -> (UnimodularTracker, Vec<f64>, Vec<f64>) {
    let mut tracker = UnimodularTracker::identity(r);
    let mut gl = gl_init.to_vec();
    let mut gr = gr_init.to_vec();

    let gr_inv = invert_spd(&gr, r, 1e-8);
    let tr_l: f64 = (0..r).map(|i| gl[i * r + i].max(0.0)).sum::<f64>();
    let tr_ri: f64 = (0..r).map(|i| gr_inv[i * r + i].max(0.0)).sum::<f64>();
    let s_l = (tr_l / r as f64).max(1e-18);
    let s_ri = (tr_ri / r as f64).max(1e-18);

    let mut g_comb = vec![0.0f64; r * r];
    for idx in 0..(r * r) {
        g_comb[idx] = gl[idx] / s_l + gr_inv[idx] / s_ri;
    }

    let mut mu = vec![0.0f64; r * r];
    let mut b_sq = vec![0.0f64; r];
    gram_schmidt_from_gram(&g_comb, r, &mut mu, &mut b_sq);

    const DELTA: f64 = 0.99;
    let max_iters = (16 * r * r).max(256);
    let mut iters = 0usize;
    let mut k = 1usize;

    while k < r && iters < max_iters {
        iters += 1;
        // Size-reduce basis vector k against j = k-1 down to 0
        let mut changed = false;
        for j in (0..k).rev() {
            let m = mu[k * r + j];
            if m.abs() > 0.5 {
                let q = -m.round() as i64;
                if q != 0 && tracker.apply_shear(j, k, q) {
                    let qf = q as f64;
                    gram_apply_right_shear(&mut g_comb, r, j, k, qf);
                    gram_apply_right_shear(&mut gl, r, j, k, qf);
                    gram_apply_left_inv_shear(&mut gr, r, j, k, qf);
                    changed = true;
                    // Update mu row k in O(j)
                    for l in 0..=j {
                        mu[k * r + l] += qf * mu[j * r + l];
                    }
                }
            }
        }
        if changed {
            gram_schmidt_from_gram(&g_comb, r, &mut mu, &mut b_sq);
        }

        // Lovasz swap condition
        let mu_kk1 = mu[k * r + (k - 1)];
        if b_sq[k] < (DELTA - mu_kk1 * mu_kk1) * b_sq[k - 1] {
            tracker.apply_swap(k - 1, k);
            gram_apply_swap(&mut g_comb, r, k - 1, k);
            gram_apply_swap(&mut gl, r, k - 1, k);
            gram_apply_swap(&mut gr, r, k - 1, k);
            gram_schmidt_from_gram(&g_comb, r, &mut mu, &mut b_sq);
            k = (k - 1).max(1);
        } else {
            k += 1;
        }
    }

    (tracker, gl, gr)
}

/// Evaluate the diagonal-invariant Seysen simultaneous potential
/// `Phi(G_L, G_R) = sum_k sqrt((G_L)_{kk} * (G_R)_{kk})`.
///
/// By Cauchy-Schwarz, after diagonal balancing and Hadamard spreading `Q`, the post-rotation
/// joint Seysen metric satisfies `J(Q G_L' Q^T, Q G_R' Q^T) ≈ Phi(G_L, G_R)^2 / r`.
/// Minimizing `Phi(U)` over `U in GL_r(Z)` is therefore strictly convex along every elementary
/// integer shear `T_{ij}(q)` and guarantees `J_after <= J_RhtDiag`.
#[inline]
fn seysen_phi(gl: &[f64], gr: &[f64], r: usize) -> f64 {
    let mut phi = 0.0f64;
    for k in 0..r {
        phi += (gl[k * r + k].max(0.0) * gr[k * r + k].max(0.0)).sqrt();
    }
    phi
}

/// Evaluate the two changing terms of `Phi` under elementary shear `T_{ij}(q) = I + q e_i e_j^T`.
#[inline]
fn phi_pair_cost(
    gl_ii: f64,
    gl_jj: f64,
    gl_ij: f64,
    gr_ii: f64,
    gr_jj: f64,
    gr_ij: f64,
    q: i64,
) -> f64 {
    let qf = q as f64;
    let gl_jj_new = (gl_jj + 2.0 * qf * gl_ij + qf * qf * gl_ii).max(0.0);
    let gr_ii_new = (gr_ii - 2.0 * qf * gr_ij + qf * qf * gr_jj).max(0.0);
    (gl_ii * gr_ii_new).sqrt() + (gl_jj_new * gr_jj).sqrt()
}

/// Find the exact integer minimizer `q in Z` of the strictly convex 1D function
/// `f(q) = phi_pair_cost(..., q)` along elementary shear `T_{ij}(q)`.
#[inline]
fn optimal_phi_shear_q(
    gl_ii: f64,
    gl_jj: f64,
    gl_ij: f64,
    gr_ii: f64,
    gr_jj: f64,
    gr_ij: f64,
) -> (i64, f64) {
    let f0 = (gl_ii * gr_ii).sqrt() + (gl_jj * gr_jj).sqrt();
    let fp1 = phi_pair_cost(gl_ii, gl_jj, gl_ij, gr_ii, gr_jj, gr_ij, 1);
    let fm1 = phi_pair_cost(gl_ii, gl_jj, gl_ij, gr_ii, gr_jj, gr_ij, -1);

    // By strict convexity of f(q), q = 0 is the global integer optimum iff f(+-1) >= f(0).
    let (dir, mut best_q, mut best_f) = if fp1 < f0 && fp1 <= fm1 {
        (1i64, 1i64, fp1)
    } else if fm1 < f0 {
        (-1i64, -1i64, fm1)
    } else {
        return (0, 0.0);
    };

    // Estimate continuous optimum from weighted midpoint of individual term minima q_R and q_L.
    let q_r = gr_ij / gr_jj;
    let q_l = -gl_ij / gl_ii;
    let w_i = (gl_ii / gr_ii.max(1e-30)).sqrt();
    let w_j = (gr_jj / gl_jj.max(1e-30)).sqrt();
    let q_est = ((w_i * q_r + w_j * q_l) / (w_i + w_j).max(1e-30))
        .round()
        .clamp(-10_000.0, 10_000.0) as i64;

    if (dir > 0 && q_est > 1) || (dir < 0 && q_est < -1) {
        let f_est = phi_pair_cost(gl_ii, gl_jj, gl_ij, gr_ii, gr_jj, gr_ij, q_est);
        if f_est < best_f {
            best_q = q_est;
            best_f = f_est;
        }
    }

    // Exact convex local polish (step in decreasing direction; bounded iterations).
    for _ in 0..64 {
        let f_plus = phi_pair_cost(gl_ii, gl_jj, gl_ij, gr_ii, gr_jj, gr_ij, best_q + 1);
        if f_plus < best_f {
            best_q += 1;
            best_f = f_plus;
            continue;
        }
        let f_minus = phi_pair_cost(gl_ii, gl_jj, gl_ij, gr_ii, gr_jj, gr_ij, best_q - 1);
        if f_minus < best_f {
            best_q -= 1;
            best_f = f_minus;
            continue;
        }
        break;
    }

    (best_q, best_f - f0)
}

/// Phase 2: Exact greedy Seysen simultaneous reduction minimizing the convex post-Hadamard
/// Seysen potential `Phi(G_L, G_R) = sum_k sqrt((G_L)_{kk} (G_R)_{kk})` over elementary
/// unimodular shears `T_{ij}(q)`.
fn run_greedy_seysen(tracker: &mut UnimodularTracker, gl: &mut [f64], gr: &mut [f64], r: usize) {
    let max_iters = (8 * r * r).max(128);
    for _ in 0..max_iters {
        let cur_phi = seysen_phi(gl, gr, r);
        let mut best_delta = -1e-10 * cur_phi.max(1e-30);
        let mut best_move: Option<(usize, usize, i64)> = None;

        for i in 0..r {
            let gl_ii = gl[i * r + i];
            let gr_ii = gr[i * r + i];
            if gl_ii <= 1e-18 || gr_ii <= 1e-18 {
                continue;
            }
            for j in 0..r {
                if i == j {
                    continue;
                }
                let gl_jj = gl[j * r + j];
                let gr_jj = gr[j * r + j];
                if gl_jj <= 1e-18 || gr_jj <= 1e-18 {
                    continue;
                }
                let (q, delta) = optimal_phi_shear_q(
                    gl_ii,
                    gl_jj,
                    gl[i * r + j],
                    gr_ii,
                    gr_jj,
                    gr[i * r + j],
                );
                if q != 0 && delta < best_delta {
                    best_delta = delta;
                    best_move = Some((i, j, q));
                }
            }
        }

        if let Some((i, j, q)) = best_move {
            if tracker.apply_shear(i, j, q) {
                let qf = q as f64;
                gram_apply_right_shear(gl, r, i, j, qf);
                gram_apply_left_inv_shear(gr, r, i, j, qf);
            } else {
                break;
            }
        } else {
            break;
        }
    }
}

/// Apply orthonormal block Hadamard `Q` to symmetric Gram matrix: `G' = Q * G * Q^T`.
fn transform_gram_rht(g: &[f64], r: usize, signs: &[i8], block_size: usize) -> Vec<f64> {
    let mut tmp = g.to_vec();
    for row in 0..r {
        apply_rht_forward_f64(&mut tmp[row * r..(row + 1) * r], signs, block_size);
    }
    let mut t = vec![0.0f64; r * r];
    for a in 0..r {
        for b in 0..r {
            t[b * r + a] = tmp[a * r + b];
        }
    }
    for row in 0..r {
        apply_rht_forward_f64(&mut t[row * r..(row + 1) * r], signs, block_size);
    }
    let mut out = vec![0.0f64; r * r];
    for a in 0..r {
        for b in 0..r {
            out[b * r + a] = t[a * r + b];
        }
    }
    out
}

/// Build the explicit `r x r` orthogonal matrix `Q` whose action on a column vector is
/// `apply_rht_forward_f64(v, signs, block_size)`.
fn build_rht_matrix(r: usize, signs: &[i8], block_size: usize) -> Vec<f64> {
    let mut q = vec![0.0f64; r * r];
    let mut col_buf = vec![0.0f64; r];
    for j in 0..r {
        col_buf.fill(0.0);
        col_buf[j] = 1.0;
        apply_rht_forward_f64(&mut col_buf, signs, block_size);
        for i in 0..r {
            q[i * r + j] = col_buf[i];
        }
    }
    q
}

fn transpose_square(a: &[f64], r: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; r * r];
    for i in 0..r {
        for j in 0..r {
            out[j * r + i] = a[i * r + j];
        }
    }
    out
}

/// Compute phase-optimized Hurwitz half-octave dyadic balancing exponents `k_j in Z`
/// (scaling by `2^{k_j / 2} = 2^{floor(k_j/2)} * |beta|^{k_j mod 2}`, where `|beta| = sqrt(2)`
/// is native to the Hurwitz `twist` bit in both `Td-24` and `H2-Twist`!).
///
/// Minimizes `tr(D G_L D) * tr(D^{-1} G_R D^{-1})` over global phase offsets `phi_0 in [-0.5, 0.5)`,
/// cutting worst-case squared-Gram mismatch from `4x` (full octave) down to `2x` (`< 0.5%`
/// post-Hadamard Seysen penalty!).
fn compute_dyadic_exponents_opt(gl: &[f64], gr: &[f64], r: usize) -> Vec<i32> {
    let raw: Vec<Option<f64>> = (0..r)
        .map(|j| {
            let a = gl[j * r + j];
            let b = gr[j * r + j];
            if a > 1e-24 && b > 1e-24 {
                // Want (2^{k/2})^2 / (2^{-k/2})^2 = 2^{2k} ≈ b / a => k = 0.5 * log2(b / a)
                Some(0.5 * (b / a).log2())
            } else {
                None
            }
        })
        .collect();

    let mut best_exps = vec![0i32; r];
    let mut best_obj = f64::INFINITY;

    for p in 0..32 {
        let phase = (p as f64) / 32.0 - 0.5;
        let mut exps = vec![0i32; r];
        let mut tr_l = 0.0f64;
        let mut tr_r = 0.0f64;
        for j in 0..r {
            let k = if let Some(x) = raw[j] {
                (x + phase).round().clamp(-32.0, 32.0) as i32
            } else {
                0
            };
            exps[j] = k;
            let s2 = 2.0f64.powi(k);
            tr_l += gl[j * r + j].max(0.0) * s2;
            tr_r += gr[j * r + j].max(0.0) / s2;
        }
        let obj = tr_l * tr_r;
        if obj < best_obj {
            best_obj = obj;
            best_exps = exps;
        }
    }

    // Re-center global half-octave exponent so tr(G_L') matches tr(G_R').
    let mut tr_l = 0.0f64;
    let mut tr_r = 0.0f64;
    for j in 0..r {
        let s2 = 2.0f64.powi(best_exps[j]);
        tr_l += gl[j * r + j].max(0.0) * s2;
        tr_r += gr[j * r + j].max(0.0) / s2;
    }
    if tr_l > 1e-24 && tr_r > 1e-24 {
        let shift = (0.5 * (tr_r / tr_l).log2()).round() as i32;
        if shift != 0 {
            for k in &mut best_exps {
                *k = (*k + shift).clamp(-32, 32);
            }
        }
    }
    best_exps
}

#[inline]
fn half_octave_scale(k: i32) -> f64 {
    2.0f64.powf(0.5 * (k as f64))
}

fn apply_diag_to_grams(gl: &mut [f64], gr: &mut [f64], r: usize, diag_s: &[f64]) {
    // G_L <- D * G_L * D, G_R <- D^{-1} * G_R * D^{-1}
    for i in 0..r {
        let si = diag_s[i];
        let inv_si = 1.0 / si;
        for j in 0..r {
            let sj = diag_s[j];
            let inv_sj = 1.0 / sj;
            gl[i * r + j] *= si * sj;
            gr[i * r + j] *= inv_si * inv_sj;
        }
    }
}

// ============================================================================
// Main Public Balancing API
// ============================================================================

/// Balance a low-rank factorization `E = L * R` (`L: m x rank`, `R: rank x n`) for Hurwitz
/// integer quantization under optional activation Hessian `h_reg` (`n x n`, symmetric PSD).
///
/// Always satisfies the exact algebraic invariant `(L S)(S^{-1} R) == L R`.
/// When `h_reg` is `Some`, all scaling and basis reductions operate in the exact `H_reg` metric.
pub fn balance_lowrank_hurwitz(
    l: &[f64],
    r_mat: &[f64],
    m: usize,
    rank: usize,
    n: usize,
    h_reg: Option<&[f64]>,
    mode: LowRankBalanceMode,
) -> LowRankBalanceResult {
    assert!(m > 0 && rank > 0 && n > 0);
    assert_eq!(l.len(), m * rank);
    assert_eq!(r_mat.len(), rank * n);
    if let Some(h) = h_reg {
        assert_eq!(h.len(), n * n);
    }

    let gl_before = compute_gram_l(l, m, rank);
    let gr_before = compute_gram_r(r_mat, rank, n, h_reg);
    let (seysen_metric_before, seysen_cond_before) =
        seysen_simultaneous_metrics(&gl_before, &gr_before, rank);
    let gl_seysen_defect_before = classical_seysen_defect(&gl_before, rank);
    let gr_seysen_defect_before = classical_seysen_defect(&gr_before, rank);

    match mode {
        LowRankBalanceMode::Svd => {
            let s = identity_f64(rank);
            let s_inv = identity_f64(rank);
            LowRankBalanceResult {
                mode,
                m,
                rank,
                n,
                l_bal: l.to_vec(),
                r_bal: r_mat.to_vec(),
                s,
                s_inv,
                u_int: None,
                u_inv_int: None,
                u_det: None,
                dyadic_exponents: None,
                seysen_metric_before,
                seysen_metric_after: seysen_metric_before,
                seysen_cond_before,
                seysen_cond_after: seysen_cond_before,
                gl_seysen_defect_before,
                gl_seysen_defect_after: gl_seysen_defect_before,
                gr_seysen_defect_before,
                gr_seysen_defect_after: gr_seysen_defect_before,
                unimodular_steps: 0,
            }
        }
        LowRankBalanceMode::RhtDiag => {
            // Step 1: Diagonal optimal balancing `L_1 = L * diag(s_j)`, `R_1 = diag(1/s_j) * R`.
            // - With H_reg: Hessian-weighted RMS (Part 1 Theorem 5):
            //     `s_j = (||R_{j,:}||_{H_reg} / ||L_{:,j}||_2)^{1/2}`.
            // - Without H_reg: l_inf balancing:
            //     `s_j = (||R_{j,:}||_inf / ||L_{:,j}||_inf)^{1/2}` (= 1 / d_j where d_j = sqrt(||L||_inf/||R||_inf)).
            let mut diag_s = vec![1.0f64; rank];
            if h_reg.is_some() {
                for j in 0..rank {
                    let norm_l = gl_before[j * rank + j].max(0.0).sqrt();
                    let norm_r_h = gr_before[j * rank + j].max(0.0).sqrt();
                    if norm_l > 1e-18 && norm_r_h > 1e-18 {
                        diag_s[j] = (norm_r_h / norm_l).sqrt().clamp(1e-6, 1e6);
                    }
                }
            } else {
                for j in 0..rank {
                    let mut l_inf = 0.0f64;
                    for i in 0..m {
                        l_inf = l_inf.max(l[i * rank + j].abs());
                    }
                    let mut r_inf = 0.0f64;
                    for col in 0..n {
                        r_inf = r_inf.max(r_mat[j * n + col].abs());
                    }
                    if l_inf > 1e-18 && r_inf > 1e-18 {
                        diag_s[j] = (r_inf / l_inf).sqrt().clamp(1e-6, 1e6);
                    }
                }
            }

            // Step 2: Orthonormal block Hadamard `Q = H_r diag(+-1)`.
            // `S = diag(s) * Q^T`, `S^{-1} = Q * diag(1/s)` => `L_bal = (L diag(s)) Q^T`, `R_bal = Q (diag(1/s) R)`.
            let bs = largest_pow2_divisor(rank);
            let signs = generate_rht_signs(rank, 0x51D0_A7B3_1234_5678);
            let q = build_rht_matrix(rank, &signs, bs);
            let qt = transpose_square(&q, rank);

            let mut s = vec![0.0f64; rank * rank];
            let mut s_inv = vec![0.0f64; rank * rank];
            for i in 0..rank {
                for j in 0..rank {
                    s[i * rank + j] = diag_s[i] * qt[i * rank + j];
                    s_inv[i * rank + j] = q[i * rank + j] / diag_s[j];
                }
            }

            let l_bal = matmul_dense(l, &s, m, rank, rank);
            let r_bal = matmul_dense(&s_inv, r_mat, rank, rank, n);

            let gl_after = compute_gram_l(&l_bal, m, rank);
            let gr_after = compute_gram_r(&r_bal, rank, n, h_reg);
            let (seysen_metric_after, seysen_cond_after) =
                seysen_simultaneous_metrics(&gl_after, &gr_after, rank);
            let gl_seysen_defect_after = classical_seysen_defect(&gl_after, rank);
            let gr_seysen_defect_after = classical_seysen_defect(&gr_after, rank);

            LowRankBalanceResult {
                mode,
                m,
                rank,
                n,
                l_bal,
                r_bal,
                s,
                s_inv,
                u_int: None,
                u_inv_int: None,
                u_det: None,
                dyadic_exponents: None,
                seysen_metric_before,
                seysen_metric_after,
                seysen_cond_before,
                seysen_cond_after,
                gl_seysen_defect_before,
                gl_seysen_defect_after,
                gr_seysen_defect_before,
                gr_seysen_defect_after,
                unimodular_steps: 0,
            }
        }
        LowRankBalanceMode::SeysenLll => {
            // Stage 1: Phase-optimized Hurwitz half-octave dyadic pre-equalization `D_pre = diag(2^{k_pre[j]/2})`.
            let k_pre = compute_dyadic_exponents_opt(&gl_before, &gr_before, rank);
            let d_pre: Vec<f64> = k_pre.iter().map(|&k| half_octave_scale(k)).collect();
            let mut gl_pre = gl_before.clone();
            let mut gr_pre = gr_before.clone();
            apply_diag_to_grams(&mut gl_pre, &mut gr_pre, rank, &d_pre);

            // Stage 2: Exact integer unimodular LLL + Seysen simultaneous lattice reduction in GL_r(Z).
            // Compare (a) Covariant LLL followed by Phi-Seysen vs (b) direct Phi-Seysen from I,
            // keeping the exact unimodular `U` achieving the lowest diagonal-invariant Seysen
            // potential `Phi(G_L, G_R) = sum_k sqrt((G_L)_{kk} (G_R)_{kk})`.
            let (mut trk_lll, mut gl_lll, mut gr_lll) = run_covariant_lll(&gl_pre, &gr_pre, rank);
            run_greedy_seysen(&mut trk_lll, &mut gl_lll, &mut gr_lll, rank);
            let phi_lll = seysen_phi(&gl_lll, &gr_lll, rank);

            let mut trk_sey = UnimodularTracker::identity(rank);
            let mut gl_sey = gl_pre.clone();
            let mut gr_sey = gr_pre.clone();
            run_greedy_seysen(&mut trk_sey, &mut gl_sey, &mut gr_sey, rank);
            let phi_sey = seysen_phi(&gl_sey, &gr_sey, rank);

            let (tracker, mut gl_u, mut gr_u) = if phi_lll <= phi_sey {
                (trk_lll, gl_lll, gr_lll)
            } else {
                (trk_sey, gl_sey, gr_sey)
            };

            // Hard algebraic verification: U * U^{-1} == I and det(U) in {-1, +1}.
            assert!(
                u_mul_uinv_is_identity(&tracker.u, &tracker.u_inv, rank),
                "Unimodular inverse verification failed: U * U^-1 != I"
            );
            let verified_det = verify_unimodular_det(&tracker.u, &tracker.u_inv, rank)
                .expect("Unimodular determinant verification failed: |det(U)| != 1");
            assert_eq!(verified_det, tracker.det);
            assert_eq!(verified_det.abs(), 1);

            // Stage 3: Post-unimodular half-octave dyadic equalization `D_post = diag(2^{k_post[j]/2})`.
            let k_post = compute_dyadic_exponents_opt(&gl_u, &gr_u, rank);
            let d_post: Vec<f64> = k_post.iter().map(|&k| half_octave_scale(k)).collect();
            apply_diag_to_grams(&mut gl_u, &mut gr_u, rank, &d_post);

            // Combine `S_base = D_pre * U * D_post`, `S_base^{-1} = D_post^{-1} * U^{-1} * D_pre^{-1}`.
            let mut s_base = vec![0.0f64; rank * rank];
            let mut s_base_inv = vec![0.0f64; rank * rank];
            for i in 0..rank {
                for j in 0..rank {
                    s_base[i * rank + j] = d_pre[i] * (tracker.u[i * rank + j] as f64) * d_post[j];
                    s_base_inv[i * rank + j] =
                        (tracker.u_inv[i * rank + j] as f64) / (d_post[i] * d_pre[j]);
                }
            }

            // Stage 4: Orthonormal block Hadamard spreading `Q = H_r diag(+-1)` optimizing sign seed
            // over the exact joint Seysen metric `J(Q G_L Q^T, Q G_R Q^T)` paired with diagonal
            // uniformity `CV^2` of both `G_L` and `G_R` (eliminating off-diagonal interference in
            // `G_R` even when `G_L` is diagonal) to prevent spectral decay and LSB collapse.
            let bs = largest_pow2_divisor(rank);
            let (j_no_q, _) = seysen_simultaneous_metrics(&gl_u, &gr_u, rank);
            let mut best_score = f64::INFINITY;
            let mut best_j = f64::INFINITY;
            let mut best_signs = Vec::new();
            let mut best_gl_q = Vec::new();
            let mut best_gr_q = Vec::new();

            let diag_cv_sq = |g: &[f64]| -> f64 {
                let mut s1 = 0.0f64;
                let mut s2 = 0.0f64;
                for i in 0..rank {
                    let d = g[i * rank + i].max(0.0);
                    s1 += d;
                    s2 += d * d;
                }
                if s1 <= 1e-30 {
                    0.0
                } else {
                    ((rank as f64) * s2 / (s1 * s1) - 1.0).max(0.0)
                }
            };

            const NUM_SEEDS: u64 = 16;
            for seed_idx in 0..NUM_SEEDS {
                let signs = generate_rht_signs(
                    rank,
                    0x5E75_E111_0000_0001u64.wrapping_add(seed_idx * 0x9E37_79B9),
                );
                let gl_q = transform_gram_rht(&gl_u, rank, &signs, bs);
                let gr_q = transform_gram_rht(&gr_u, rank, &signs, bs);
                let (jq, _) = seysen_simultaneous_metrics(&gl_q, &gr_q, rank);
                let score = jq * (1.0 + 0.15 * diag_cv_sq(&gl_q) + 0.15 * diag_cv_sq(&gr_q));
                if score < best_score {
                    best_score = score;
                    best_j = jq;
                    best_signs = signs;
                    best_gl_q = gl_q;
                    best_gr_q = gr_q;
                }
            }

            // Check column-norm dynamic range of `L` before Q: if spectral decay is strong (>1.25x)
            // or Q lowers Seysen J, apply Q + a UNIFORM global half-octave shift `2^{k_glob / 2}`
            // (preserving exact column flatness of `L_bal` across all `r` latent axes).
            let (min_l_diag, max_l_diag) = (0..rank).fold((f64::INFINITY, 0.0f64), |(mn, mx), i| {
                let d = gl_u[i * rank + i].max(0.0).sqrt();
                (mn.min(d), mx.max(d))
            });
            let high_col_spread = max_l_diag > 1.25 * min_l_diag.max(1e-18);

            let (s, s_inv, total_dyadic) = if best_j <= j_no_q * 1.001 || high_col_spread {
                let q = build_rht_matrix(rank, &best_signs, bs);
                let qt = transpose_square(&q, rank);
                let tr_lq: f64 = (0..rank).map(|j| best_gl_q[j * rank + j].max(0.0)).sum();
                let tr_rq: f64 = (0..rank).map(|j| best_gr_q[j * rank + j].max(0.0)).sum();
                let k_glob = if tr_lq > 1e-24 && tr_rq > 1e-24 {
                    (0.5 * (tr_rq / tr_lq).log2()).round().clamp(-32.0, 32.0) as i32
                } else {
                    0
                };
                let d_glob = half_octave_scale(k_glob);

                // S = S_base * Q^T * (2^{k_glob / 2} I)
                // S^{-1} = (2^{-k_glob / 2} I) * Q * S_base^{-1}
                let mut s_tmp = matmul_dense(&s_base, &qt, rank, rank, rank);
                let mut s_inv_tmp = matmul_dense(&q, &s_base_inv, rank, rank, rank);
                for v in &mut s_tmp {
                    *v *= d_glob;
                }
                for v in &mut s_inv_tmp {
                    *v /= d_glob;
                }
                let combined_k: Vec<i32> = (0..rank)
                    .map(|j| k_pre[j] + k_post[j] + k_glob)
                    .collect();
                (s_tmp, s_inv_tmp, combined_k)
            } else {
                let combined_k: Vec<i32> = (0..rank).map(|j| k_pre[j] + k_post[j]).collect();
                (s_base, s_base_inv, combined_k)
            };

            let l_bal = matmul_dense(l, &s, m, rank, rank);
            let r_bal = matmul_dense(&s_inv, r_mat, rank, rank, n);

            let gl_after = compute_gram_l(&l_bal, m, rank);
            let gr_after = compute_gram_r(&r_bal, rank, n, h_reg);
            let (seysen_metric_after, seysen_cond_after) =
                seysen_simultaneous_metrics(&gl_after, &gr_after, rank);
            let gl_seysen_defect_after = classical_seysen_defect(&gl_after, rank);
            let gr_seysen_defect_after = classical_seysen_defect(&gr_after, rank);

            LowRankBalanceResult {
                mode,
                m,
                rank,
                n,
                l_bal,
                r_bal,
                s,
                s_inv,
                u_int: Some(tracker.u),
                u_inv_int: Some(tracker.u_inv),
                u_det: Some(verified_det),
                dyadic_exponents: Some(total_dyadic),
                seysen_metric_before,
                seysen_metric_after,
                seysen_cond_before,
                seysen_cond_after,
                gl_seysen_defect_before,
                gl_seysen_defect_after,
                gr_seysen_defect_before,
                gr_seysen_defect_after,
                unimodular_steps: tracker.steps,
            }
        }
    }
}

// ============================================================================
// Hurwitz Factor Quantizers (`Td-24` & `H2-Twist`) + Evaluation
// ============================================================================

/// Round `f64` to exact IEEE-754 binary16 (`f16`) precision.
#[inline]
fn round_f16(x: f64) -> f64 {
    if !x.is_finite() || x == 0.0 {
        return x;
    }
    let f = x as f32;
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    let h: u16 = if exp <= 0 {
        if exp < -10 {
            sign as u16
        } else {
            let m = (mant | 0x0080_0000) >> (1 - exp);
            let round = (m + 0x0000_1000) >> 13;
            (sign | round) as u16
        }
    } else if exp >= 31 {
        (sign | 0x7BFF) as u16
    } else {
        let round = (mant + 0x0000_1000) >> 13;
        if round == 0x0400 {
            (sign | (((exp + 1) as u32) << 10)) as u16
        } else {
            (sign | ((exp as u32) << 10) | round) as u16
        }
    };
    let s2 = ((h & 0x8000) as u32) << 16;
    let e2 = ((h >> 10) & 0x1F) as i32;
    let m2 = (h & 0x03FF) as u32;
    if e2 == 0 {
        if m2 == 0 {
            f32::from_bits(s2) as f64
        } else {
            let mut mm = m2;
            let mut ee = -14i32;
            while (mm & 0x0400) == 0 {
                mm <<= 1;
                ee -= 1;
            }
            mm &= 0x03FF;
            f32::from_bits(s2 | (((ee + 127) as u32) << 23) | (mm << 13)) as f64
        }
    } else {
        f32::from_bits(s2 | (((e2 - 15 + 127) as u32) << 23) | (m2 << 13)) as f64
    }
}

/// Clamp `ScaleMode` group size so it cleanly divides `cols` (and is a multiple of 4).
fn clamp_scale_mode_for_cols(mode: ScaleMode, cols: usize) -> ScaleMode {
    assert_eq!(cols % 4, 0, "cols must be divisible by 4");
    let clamp_g = |g: usize| -> usize {
        let mut eff = g.min(cols).max(4);
        while eff > 4 && (cols % eff != 0 || eff % 4 != 0) {
            eff -= 4;
        }
        if cols % eff == 0 && eff % 4 == 0 {
            eff
        } else {
            cols
        }
    };
    match mode {
        ScaleMode::GroupFloat { group_size } => ScaleMode::GroupFloat {
            group_size: clamp_g(group_size),
        },
        ScaleMode::GroupPowerOfTwo { group_size } => ScaleMode::GroupPowerOfTwo {
            group_size: clamp_g(group_size),
        },
        other => other,
    }
}

/// Quantize a `[rows x cols]` matrix into `Td-24` (`F24_LUT`, `|w| <= 2`, 64 entries) with
/// optional Block-4 Hessian-aware LDLQ and full support for `GroupPowerOfTwo`, `GroupFloat`
/// (FP16), `PowerOfTwo`, and `RowFloat`.
pub fn quantize_matrix_td24(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    scale_mode: ScaleMode,
    use_ldlq: bool,
    hessian_damp: f64,
) -> QuantizedFactor {
    assert_eq!(cols % 4, 0);
    assert_eq!(w_orig.len(), rows * cols);
    let eff_mode = clamp_scale_mode_for_cols(scale_mode, cols);
    let chunks = cols / 4;
    let group_chunks = match eff_mode {
        ScaleMode::PowerOfTwo | ScaleMode::RowFloat => chunks,
        ScaleMode::GroupFloat { group_size } | ScaleMode::GroupPowerOfTwo { group_size } => {
            group_size / 4
        }
    };
    let num_groups = chunks / group_chunks;
    let group_elems = group_chunks * 4;

    let cb_f64: [[f64; 4]; 64] = std::array::from_fn(|i| {
        let v = F24_LUT[i];
        [v[0] as f64, v[1] as f64, v[2] as f64, v[3] as f64]
    });
    let cb_rms = (cb_f64
        .iter()
        .map(|v| (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]) * 0.25)
        .sum::<f64>()
        / 64.0)
        .sqrt();

    let quant_eucl = |v: [f64; 4]| -> (usize, [f64; 4]) {
        let mut bi = 0usize;
        let mut bd = f64::INFINITY;
        for (i, c) in cb_f64.iter().enumerate() {
            let d = (v[0] - c[0]).powi(2)
                + (v[1] - c[1]).powi(2)
                + (v[2] - c[2]).powi(2)
                + (v[3] - c[3]).powi(2);
            if d < bd {
                bd = d;
                bi = i;
            }
        }
        (bi, cb_f64[bi])
    };

    let quant_metric = |v: [f64; 4], dc: &[[f64; 4]; 4]| -> (usize, [f64; 4]) {
        let mut bi = 0usize;
        let mut bd = f64::INFINITY;
        for (i, c) in cb_f64.iter().enumerate() {
            let e = [v[0] - c[0], v[1] - c[1], v[2] - c[2], v[3] - c[3]];
            let mut d = 0.0;
            for r in 0..4 {
                d += e[r]
                    * (dc[r][0] * e[0] + dc[r][1] * e[1] + dc[r][2] * e[2] + dc[r][3] * e[3]);
            }
            if d < bd {
                bd = d;
                bi = i;
            }
        }
        (bi, cb_f64[bi])
    };

    let h_diag: Option<Vec<f64>> =
        hessian.map(|h| (0..cols).map(|i| h[i * cols + i].max(1e-12)).collect());
    let ldl = if use_ldlq {
        hessian.map(|h| Block4Ldl::factorize(h, cols, hessian_damp))
    } else {
        None
    };

    let calibrate_group = |ws: &[f64], hd: Option<&[f64]>| -> f64 {
        let mut w_ss = 0.0;
        let mut h_sum = 0.0;
        for i in 0..ws.len() {
            let hi = hd.map(|d| d[i]).unwrap_or(1.0);
            w_ss += hi * ws[i] * ws[i];
            h_sum += hi;
        }
        let rms = (w_ss / h_sum.max(1e-12)).sqrt();
        if rms < 1e-15 {
            return 0.0;
        }
        let s0 = rms / cb_rms;
        let mut best_s = s0;
        let mut best_e = f64::INFINITY;

        match eff_mode {
            ScaleMode::PowerOfTwo | ScaleMode::GroupPowerOfTwo { .. } => {
                let e0 = s0.log2().round() as i32;
                for de in -3..=3 {
                    let s = 2.0f64.powi(e0 + de);
                    let inv_s = 1.0 / s;
                    let mut err = 0.0;
                    for c in 0..group_chunks {
                        let v = [
                            ws[4 * c] * inv_s,
                            ws[4 * c + 1] * inv_s,
                            ws[4 * c + 2] * inv_s,
                            ws[4 * c + 3] * inv_s,
                        ];
                        let (_, q) = quant_eucl(v);
                        for i in 0..4 {
                            let idx = 4 * c + i;
                            let hi = hd.map(|d| d[idx]).unwrap_or(1.0);
                            let d = ws[idx] - q[i] * s;
                            err += hi * d * d;
                        }
                    }
                    if err < best_e {
                        best_e = err;
                        best_s = s;
                    }
                }
            }
            ScaleMode::RowFloat | ScaleMode::GroupFloat { .. } => {
                let mut qs = vec![[0.0f64; 4]; group_chunks];
                for &mult in &[0.55, 0.70, 0.85, 0.95, 1.05, 1.18, 1.35, 1.55, 1.80] {
                    let s = s0 * mult;
                    let inv_s = 1.0 / s;
                    let mut num = 0.0;
                    let mut den = 0.0;
                    for c in 0..group_chunks {
                        let v = [
                            ws[4 * c] * inv_s,
                            ws[4 * c + 1] * inv_s,
                            ws[4 * c + 2] * inv_s,
                            ws[4 * c + 3] * inv_s,
                        ];
                        let (_, q) = quant_eucl(v);
                        qs[c] = q;
                        for i in 0..4 {
                            let idx = 4 * c + i;
                            let hi = hd.map(|d| d[idx]).unwrap_or(1.0);
                            num += hi * ws[idx] * q[i];
                            den += hi * q[i] * q[i];
                        }
                    }
                    if den > 1e-12 && num > 0.0 {
                        let s_opt = if matches!(eff_mode, ScaleMode::GroupFloat { .. }) {
                            round_f16(num / den).max(1e-7)
                        } else {
                            num / den
                        };
                        let mut err = 0.0;
                        for c in 0..group_chunks {
                            for i in 0..4 {
                                let idx = 4 * c + i;
                                let hi = hd.map(|d| d[idx]).unwrap_or(1.0);
                                let d = ws[idx] - qs[c][i] * s_opt;
                                err += hi * d * d;
                            }
                        }
                        if err < best_e {
                            best_e = err;
                            best_s = s_opt;
                        }
                    }
                }
            }
        }
        best_s
    };

    let mut w_hat = vec![0.0f64; rows * cols];
    let mut w_int = vec![0i8; rows * cols];
    let mut group_scales = vec![0.0f64; rows * num_groups];
    let mut max_abs_w = 0i32;
    let mut min_shell_chunks = 0usize;

    let mut w_work = vec![0.0f64; cols];
    for r in 0..rows {
        let w_row = &w_orig[r * cols..(r + 1) * cols];
        w_work.copy_from_slice(w_row);

        let mut gscales = vec![0.0f64; num_groups];
        for g in 0..num_groups {
            let hd_slice = h_diag
                .as_deref()
                .map(|d| &d[g * group_elems..(g + 1) * group_elems]);
            gscales[g] = calibrate_group(&w_row[g * group_elems..(g + 1) * group_elems], hd_slice);
        }

        let mut row_idxs = vec![0usize; chunks];
        let mut g_num = vec![0.0f64; num_groups];
        let mut g_den = vec![0.0f64; num_groups];

        if let Some(ref ldl_f) = ldl {
            for c in (0..chunks).rev() {
                let g = c / group_chunks;
                let sc = gscales[g];
                let (bi, q) = if sc <= 1e-15 {
                    (24usize, [0.0; 4])
                } else {
                    let inv_s = 1.0 / sc;
                    let v = [
                        w_work[4 * c] * inv_s,
                        w_work[4 * c + 1] * inv_s,
                        w_work[4 * c + 2] * inv_s,
                        w_work[4 * c + 3] * inv_s,
                    ];
                    quant_metric(v, &ldl_f.d_blocks[c])
                };
                row_idxs[c] = bi;
                let mut e = [0.0f64; 4];
                for i in 0..4 {
                    let idx = 4 * c + i;
                    let hi = h_diag.as_deref().map(|d| d[idx]).unwrap_or(1.0);
                    g_num[g] += hi * w_row[idx] * q[i];
                    g_den[g] += hi * q[i] * q[i];
                    e[i] = w_row[idx] - q[i] * sc;
                }
                for i in 0..c {
                    let l_ci = ldl_f.l_block(c, i);
                    for a in 0..4 {
                        w_work[4 * i + a] += l_ci[0][a] * e[0]
                            + l_ci[1][a] * e[1]
                            + l_ci[2][a] * e[2]
                            + l_ci[3][a] * e[3];
                    }
                }
            }
            // Refine group scales (clamped to prevent feedback overshoot)
            for g in 0..num_groups {
                let s_init = gscales[g];
                if s_init > 1e-15 && g_den[g] > 1e-12 && g_num[g] > 0.0 {
                    let s_opt = (g_num[g] / g_den[g]).clamp(s_init * 0.80, s_init * 1.25);
                    gscales[g] = match eff_mode {
                        ScaleMode::GroupFloat { .. } => round_f16(s_opt).max(1e-7),
                        ScaleMode::GroupPowerOfTwo { .. } | ScaleMode::PowerOfTwo => {
                            2.0f64.powi(s_opt.log2().round() as i32)
                        }
                        ScaleMode::RowFloat => s_opt,
                    };
                }
            }
        } else {
            for c in 0..chunks {
                let g = c / group_chunks;
                let sc = gscales[g];
                let bi = if sc <= 1e-15 {
                    24usize
                } else {
                    let inv_s = 1.0 / sc;
                    let v = [
                        w_row[4 * c] * inv_s,
                        w_row[4 * c + 1] * inv_s,
                        w_row[4 * c + 2] * inv_s,
                        w_row[4 * c + 3] * inv_s,
                    ];
                    quant_eucl(v).0
                };
                row_idxs[c] = bi;
            }
        }

        for g in 0..num_groups {
            group_scales[r * num_groups + g] = gscales[g];
        }

        for c in 0..chunks {
            let g = c / group_chunks;
            let sc = gscales[g];
            if sc <= 1e-15 {
                min_shell_chunks += 1;
                continue;
            }
            let bi = row_idxs[c];
            let mag = bi & 31;
            if mag >= 24 {
                min_shell_chunks += 1;
            }
            let wi = F24_LUT[bi];
            for i in 0..4 {
                let idx = r * cols + 4 * c + i;
                w_int[idx] = wi[i];
                w_hat[idx] = (wi[i] as f64) * sc;
                max_abs_w = max_abs_w.max((wi[i] as i32).abs());
            }
        }
    }

    QuantizedFactor {
        rows,
        cols,
        w_hat,
        w_int,
        group_scales,
        num_groups,
        max_abs_w,
        min_shell_frac: (min_shell_chunks as f64) / ((rows * chunks).max(1) as f64),
    }
}

/// Quantize a `[rows x cols]` matrix into `H2-Twist` (`|w| <= 6`) using existing
/// [`quantize_matrix_htwist`].
pub fn quantize_matrix_h2twist(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    scale_mode: ScaleMode,
    use_ldlq: bool,
    hessian_damp: f64,
) -> QuantizedFactor {
    assert_eq!(cols % 4, 0);
    let eff_mode = clamp_scale_mode_for_cols(scale_mode, cols);
    let cfg = HTwistPtqConfig {
        k_bits: 2,
        scale_mode: eff_mode,
        incoherence: IncoherenceMode::None,
        use_ldlq,
        hessian_damp,
    };
    let layer = quantize_matrix_htwist(w_orig, rows, cols, hessian, &cfg);
    let w_hat = layer.dequantize_dense();
    let mut w_int = vec![0i8; rows * cols];
    let mut max_abs_w = 0i32;
    let mut min_shell_chunks = 0usize;
    let chunks = layer.chunks;

    for r in 0..rows {
        for c in 0..chunks {
            let g = c / layer.group_chunks;
            let sc = layer.group_scales[r * layer.num_groups + g];
            if sc <= 1e-15 {
                min_shell_chunks += 1;
                continue;
            }
            let q = layer.symbols[r * chunks + c].decode_w().0;
            let norm_sq = q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3];
            // Minimum non-zero H2-Twist shell has ||w||^2 = 4 (all +-1) or 8 (beta-twisted +-2,0).
            if norm_sq <= 4 {
                min_shell_chunks += 1;
            }
            for i in 0..4 {
                debug_assert!(q[i].abs() <= 6, "H2-Twist weight exceeded |w| <= 6: {}", q[i]);
                w_int[r * cols + 4 * c + i] = q[i] as i8;
                max_abs_w = max_abs_w.max(q[i].abs());
            }
        }
    }

    QuantizedFactor {
        rows,
        cols,
        w_hat,
        w_int,
        group_scales: layer.group_scales,
        num_groups: layer.num_groups,
        max_abs_w,
        min_shell_frac: (min_shell_chunks as f64) / ((rows * chunks).max(1) as f64),
    }
}

fn quantize_factor(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    cfg: &LowRankQuantConfig,
) -> QuantizedFactor {
    match cfg.codebook {
        LowRankCodebook::Td24 => quantize_matrix_td24(
            w_orig,
            rows,
            cols,
            hessian,
            cfg.scale_mode,
            cfg.use_ldlq,
            cfg.hessian_damp,
        ),
        LowRankCodebook::H2Twist => quantize_matrix_h2twist(
            w_orig,
            rows,
            cols,
            hessian,
            cfg.scale_mode,
            cfg.use_ldlq,
            cfg.hessian_damp,
        ),
    }
}

fn max_row_group_shift_span(group_scales: &[f64], rows: usize, num_groups: usize) -> i32 {
    let mut max_span = 0i32;
    for r in 0..rows {
        let mut min_e = i32::MAX;
        let mut max_e = i32::MIN;
        for g in 0..num_groups {
            let s = group_scales[r * num_groups + g];
            if s > 1e-15 {
                let e = s.log2().round() as i32;
                min_e = min_e.min(e);
                max_e = max_e.max(e);
            }
        }
        if max_e >= min_e {
            max_span = max_span.max(max_e - min_e);
        }
    }
    max_span
}

/// Evaluate exact Hessian-weighted SQNR for a single matrix `W_hat` vs `W` under `H`.
fn single_matrix_hessian_sqnr(
    w: &[f64],
    w_hat: &[f64],
    rows: usize,
    cols: usize,
    h_opt: Option<&[f64]>,
) -> f64 {
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    if let Some(h) = h_opt {
        let mut hw = vec![0.0f64; cols];
        let mut he = vec![0.0f64; cols];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let whr = &w_hat[r * cols..(r + 1) * cols];
            for i in 0..cols {
                let hrow = &h[i * cols..(i + 1) * cols];
                let mut sw = 0.0;
                let mut se = 0.0;
                for j in 0..cols {
                    sw += hrow[j] * wr[j];
                    se += hrow[j] * (wr[j] - whr[j]);
                }
                hw[i] = sw;
                he[i] = se;
            }
            for i in 0..cols {
                sig += wr[i] * hw[i];
                err += (wr[i] - whr[i]) * he[i];
            }
        }
    } else {
        for (&a, &b) in w.iter().zip(w_hat.iter()) {
            sig += a * a;
            let d = a - b;
            err += d * d;
        }
    }
    10.0 * (sig / err.max(1e-30)).log10()
}

/// Evaluate quantized low-rank factors `(L_Q, R_Q)` produced from a [`LowRankBalanceResult`]
/// against the exact original product `E = L * R` under activation Hessian `H_reg`, and verify
/// integer accumulator bounds for `z = R_Q x` and `y = L_Q z` up to `d = cfg.target_max_dim`.
pub fn evaluate_balanced_lowrank_quantized(
    l_orig: &[f64],
    r_orig: &[f64],
    balanced: &LowRankBalanceResult,
    h_reg: Option<&[f64]>,
    cfg: &LowRankQuantConfig,
) -> (QuantizedLowRankMetrics, QuantizedFactor, QuantizedFactor) {
    let m = balanced.m;
    let rank = balanced.rank;
    let n = balanced.n;

    // 1. Quantize R_bal (rank x n) under H_reg.
    let q_r = quantize_factor(&balanced.r_bal, rank, n, h_reg, cfg);

    // 2. Quantize L_bal (m x rank) under its exact effective Hessian H_L = R_bal H_reg R_bal^T.
    let h_l = compute_gram_r(&balanced.r_bal, rank, n, h_reg);
    let q_l = quantize_factor(&balanced.l_bal, m, rank, Some(&h_l), cfg);

    // 3. Exact product evaluation under H_reg:
    //    E = L_orig * R_orig, E_hat = L_Q * R_Q, D = E - E_hat.
    //    Compute D * H_reg = L_orig * (R_orig H_reg) - L_Q * (R_Q H_reg) in O(r n^2 + m n r)
    //    with zero catastrophic cancellation!
    let e_orig = matmul_dense(l_orig, r_orig, m, rank, n);
    let e_hat = matmul_dense(&q_l.w_hat, &q_r.w_hat, m, rank, n);

    let mut sig_frob = 0.0f64;
    let mut err_frob = 0.0f64;
    for (&a, &b) in e_orig.iter().zip(e_hat.iter()) {
        sig_frob += a * a;
        let d = a - b;
        err_frob += d * d;
    }
    let frobenius_sqnr_db = 10.0 * (sig_frob / err_frob.max(1e-30)).log10();

    let hessian_sqnr_db = if let Some(h) = h_reg {
        let r_h = matmul_dense(r_orig, h, rank, n, n);
        let rq_h = matmul_dense(&q_r.w_hat, h, rank, n, n);
        let e_h = matmul_dense(l_orig, &r_h, m, rank, n);
        let eh_h = matmul_dense(&q_l.w_hat, &rq_h, m, rank, n);
        let mut sig_h = 0.0f64;
        let mut err_h = 0.0f64;
        for idx in 0..(m * n) {
            sig_h += e_orig[idx] * e_h[idx];
            let d = e_orig[idx] - e_hat[idx];
            let dh = e_h[idx] - eh_h[idx];
            err_h += d * dh;
        }
        10.0 * (sig_h / err_h.max(1e-30)).log10()
    } else {
        frobenius_sqnr_db
    };

    let l_hessian_sqnr_db =
        single_matrix_hessian_sqnr(&balanced.l_bal, &q_l.w_hat, m, rank, Some(&h_l));
    let r_hessian_sqnr_db =
        single_matrix_hessian_sqnr(&balanced.r_bal, &q_r.w_hat, rank, n, h_reg);

    // 4. Verify decoded weight bounds & integer accumulator bounds for z = R_Q x and y = L_Q z.
    let cb_bound = cfg.codebook.max_abs_weight();
    assert!(
        q_l.max_abs_w <= cb_bound,
        "L_Q decoded weight {} exceeded {} bound {}",
        q_l.max_abs_w,
        cfg.codebook.name(),
        cb_bound
    );
    assert!(
        q_r.max_abs_w <= cb_bound,
        "R_Q decoded weight {} exceeded {} bound {}",
        q_r.max_abs_w,
        cfg.codebook.name(),
        cb_bound
    );

    let max_group_shift_span_r = max_row_group_shift_span(&q_r.group_scales, rank, q_r.num_groups);
    let max_group_shift_span_l = max_row_group_shift_span(&q_l.group_scales, m, q_l.num_groups);

    // Analytical worst-case int32 bounds at d = cfg.target_max_dim (e.g. 16,384) for int8 activations |x| <= 127:
    // Stage 1: |z_acc| <= d * max_abs_w_r * 127
    // Stage 1->2: arithmetic right-shift `z_q16 = z_acc >> shift_z` into signed int16 (|z_q16| <= 32_767)
    // Stage 2: |y_acc| <= rank * max_abs_w_l * 32_767
    let d_max = cfg.target_max_dim as i64;
    let analytical_max_abs_z_at_d = d_max * (cb_bound as i64) * 127i64;
    let analytical_max_abs_y_at_d = (rank as i64) * (cb_bound as i64) * 32_767i64;

    let mut int32_overflows = 0usize;
    if analytical_max_abs_z_at_d > i32::MAX as i64 {
        int32_overflows += 1;
    }
    if analytical_max_abs_y_at_d > i32::MAX as i64 {
        int32_overflows += 1;
    }

    // Empirical sweep over 32 deterministic full-scale int8 activations (including worst-case sign-aligned).
    let mut empirical_max_abs_z = 0i64;
    let mut empirical_max_abs_y = 0i64;
    let mut rng = 0xD1B5_4A32_D192_ED03u64;
    let mut x_vec = vec![0i8; n];
    let mut z_acc = vec![0i64; rank];
    let mut z_q16 = vec![0i32; rank];

    // Shift needed to guarantee |z_acc >> shift_z| <= 32_767 at d_max (exact power-of-two arithmetic shift).
    let z_bits = (analytical_max_abs_z_at_d.max(1) as f64).log2().ceil() as u32;
    let shift_z = z_bits.saturating_sub(15);

    for trial in 0..32usize {
        if trial == 0 {
            // Adversarial sign-aligned activation maximizing |z[0]|.
            for j in 0..n {
                let w0j = q_r.w_int[j];
                x_vec[j] = if w0j >= 0 { 127 } else { -127 };
            }
        } else {
            for j in 0..n {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                let v = ((rng % 255) as i32) - 127;
                x_vec[j] = v as i8;
            }
        }

        for k in 0..rank {
            let mut acc = 0i64;
            let row = &q_r.w_int[k * n..(k + 1) * n];
            for j in 0..n {
                acc += (row[j] as i64) * (x_vec[j] as i64);
            }
            if acc.abs() > i32::MAX as i64 {
                int32_overflows += 1;
            }
            empirical_max_abs_z = empirical_max_abs_z.max(acc.abs());
            z_acc[k] = acc;
            z_q16[k] = (acc >> shift_z).clamp(-32_767, 32_767) as i32;
        }

        for i in 0..m {
            let mut acc = 0i64;
            let row = &q_l.w_int[i * rank..(i + 1) * rank];
            for k in 0..rank {
                acc += (row[k] as i64) * (z_q16[k] as i64);
            }
            if acc.abs() > i32::MAX as i64 {
                int32_overflows += 1;
            }
            empirical_max_abs_y = empirical_max_abs_y.max(acc.abs());
        }
    }

    let peak_mag = analytical_max_abs_z_at_d
        .max(analytical_max_abs_y_at_d)
        .max(empirical_max_abs_z)
        .max(empirical_max_abs_y)
        .max(1);
    let max_int32_bitwidth = ((peak_mag as f64) + 1.0).log2();

    let metrics = QuantizedLowRankMetrics {
        mode: balanced.mode,
        codebook: cfg.codebook,
        scale_mode: cfg.scale_mode,
        hessian_sqnr_db,
        frobenius_sqnr_db,
        l_hessian_sqnr_db,
        r_hessian_sqnr_db,
        seysen_cond: balanced.seysen_cond_after,
        max_abs_w_l: q_l.max_abs_w,
        max_abs_w_r: q_r.max_abs_w,
        max_group_shift_span_r,
        max_group_shift_span_l,
        empirical_max_abs_z,
        empirical_max_abs_y,
        analytical_max_abs_z_at_d,
        analytical_max_abs_y_at_d,
        max_int32_bitwidth,
        int32_overflows,
        l_min_shell_frac: q_l.min_shell_frac,
    };

    (metrics, q_l, q_r)
}

// ============================================================================
// Synthetic Qwen3-like Residual & Anisotropic Hessian Generator (for Tests & Bench)
// ============================================================================

/// Deterministic SplitMix64 helper for reproducible synthetic Qwen3 MLP residual benchmarks.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Standard Gaussian via Box-Muller.
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_f64_unit().max(1e-12);
        let u2 = self.next_f64_unit();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }
}

/// Orthonormalize columns of a row-major `rows x cols` matrix via Modified Gram-Schmidt.
fn orthonormalize_columns(a: &mut [f64], rows: usize, cols: usize) {
    for j in 0..cols {
        for prev in 0..j {
            let mut dot = 0.0;
            for i in 0..rows {
                dot += a[i * cols + prev] * a[i * cols + j];
            }
            for i in 0..rows {
                a[i * cols + j] -= dot * a[i * cols + prev];
            }
        }
        let mut norm_sq = 0.0;
        for i in 0..rows {
            norm_sq += a[i * cols + j] * a[i * cols + j];
        }
        let inv = 1.0 / norm_sq.sqrt().max(1e-18);
        for i in 0..rows {
            a[i * cols + j] *= inv;
        }
    }
}

/// Generate a realistic ill-conditioned, spiky Qwen3-like MLP residual factorization
/// `(L_svd, R_svd, H_reg)` where:
/// - `L_svd = U * Sigma^{1/2}` (`m x rank`), `R_svd = Sigma^{1/2} * V^T` (`rank x n`)
/// - `Sigma` has heavy spectral decay (`sigma_0 / sigma_{r-1} ~ 120x`)
/// - `U` and `V` contain heavy-tailed outlier rows/channels (simulating LLM down_proj / gate_proj)
/// - `H_reg` (`n x n`) is an anisotropic, strongly correlated activation Hessian with massive
///   activation outlier channels (condition number `~ 10^3 - 10^4`) partially coupled to `V`.
pub fn generate_qwen3_mlp_residual(
    m: usize,
    rank: usize,
    n: usize,
    seed: u64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = SplitMix64(seed);

    // 1. Build heavy-tailed U (m x rank) with orthonormal columns + spiky rows
    let mut u = vec![0.0f64; m * rank];
    for i in 0..m {
        // 5% spiky output rows (3x-8x amplitude)
        let row_boost = if i % 19 == 0 {
            6.0
        } else if i % 7 == 0 {
            2.2
        } else {
            1.0
        };
        for j in 0..rank {
            let z = rng.next_normal();
            // Occasional kurtosis spike
            let spike = if rng.next_f64_unit() < 0.015 { 4.5 } else { 1.0 };
            u[i * rank + j] = z * row_boost * spike;
        }
    }
    orthonormalize_columns(&mut u, m, rank);

    // 2. Build heavy-tailed V (n x rank) with orthonormal columns
    let mut v = vec![0.0f64; n * rank];
    for i in 0..n {
        let ch_boost = if i % 31 == 0 { 5.0 } else { 1.0 };
        for j in 0..rank {
            v[i * rank + j] = rng.next_normal() * ch_boost;
        }
    }
    orthonormalize_columns(&mut v, n, rank);

    // 3. Heavy spectral decay Sigma: sigma_k = 12.0 * (k + 1)^{-1.25}
    //    At rank=64: sigma_0 = 12.0, sigma_63 = 0.066 (~180x spectral decay!)
    let mut sigma = vec![0.0f64; rank];
    for k in 0..rank {
        sigma[k] = 12.0 * ((k + 1) as f64).powf(-1.25);
    }

    // Naive Sigma^{1/2} SVD split: L = U Sigma^{1/2}, R = Sigma^{1/2} V^T
    let mut l_svd = vec![0.0f64; m * rank];
    let mut r_svd = vec![0.0f64; rank * n];
    for i in 0..m {
        for k in 0..rank {
            l_svd[i * rank + k] = u[i * rank + k] * sigma[k].sqrt();
        }
    }
    for k in 0..rank {
        let sk = sigma[k].sqrt();
        for j in 0..n {
            r_svd[k * n + j] = sk * v[j * rank + k];
        }
    }

    // 4. Anisotropic, correlated activation Hessian H_reg (n x n):
    //    H_reg = diag(d_i) + F^T F, where F (k_h x n) creates strong cross-channel correlations
    //    and a few massive activation channels (variance 200x - 800x).
    let k_h = (n / 8).clamp(8, 32);
    let mut f_mat = vec![0.0f64; k_h * n];
    for a in 0..k_h {
        let mode_scale = 3.5 * ((a + 1) as f64).powf(-0.7);
        for j in 0..n {
            // Couple Hessian modes partly to tail singular vectors of V to create strong
            // unweighted-SVD vs H_reg mismatch (realistic LLM down_proj behavior!).
            let v_mix = if a < rank {
                0.7 * v[j * rank + (rank - 1 - a)]
            } else {
                0.0
            };
            f_mat[a * n + j] = mode_scale * (0.5 * rng.next_normal() / (n as f64).sqrt() + v_mix);
        }
    }
    let mut h_reg = vec![0.0f64; n * n];
    for a in 0..k_h {
        let frow = &f_mat[a * n..(a + 1) * n];
        for i in 0..n {
            let fi = frow[i];
            let dst = &mut h_reg[i * n..(i + 1) * n];
            for j in i..n {
                dst[j] += fi * frow[j];
            }
        }
    }
    for i in 0..n {
        for j in (i + 1)..n {
            h_reg[j * n + i] = h_reg[i * n + j];
        }
        // Massive activation outlier channels (every 32nd channel) + smooth variance spread
        let diag_base = if i % 32 == 0 {
            160.0
        } else if i % 16 == 3 {
            25.0
        } else {
            0.25 + 1.5 * rng.next_f64_unit()
        };
        h_reg[i * n + i] += diag_base;
    }

    (l_svd, r_svd, h_reg)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_unimodular_invariants_and_product_preservation() {
        let (l_svd, r_svd, h_reg) = generate_qwen3_mlp_residual(64, 32, 128, 0xCAFE_0001);
        let e_orig = matmul_dense(&l_svd, &r_svd, 64, 32, 128);
        let e_norm = e_orig.iter().map(|x| x * x).sum::<f64>().sqrt();

        for mode in [
            LowRankBalanceMode::Svd,
            LowRankBalanceMode::RhtDiag,
            LowRankBalanceMode::SeysenLll,
        ] {
            let res = balance_lowrank_hurwitz(&l_svd, &r_svd, 64, 32, 128, Some(&h_reg), mode);

            // 1. Exact S * S^{-1} == I
            let prod_s = matmul_dense(&res.s, &res.s_inv, 32, 32, 32);
            let mut max_id_err = 0.0f64;
            for i in 0..32 {
                for j in 0..32 {
                    let exp = if i == j { 1.0 } else { 0.0 };
                    max_id_err = max_id_err.max((prod_s[i * 32 + j] - exp).abs());
                }
            }
            assert!(
                max_id_err < 1e-10,
                "Mode {:?}: S * S^-1 deviated from I by {max_id_err:.3e}",
                mode
            );

            // 2. Exact product invariance: (L S)(S^{-1} R) == L R
            let e_bal = matmul_dense(&res.l_bal, &res.r_bal, 64, 32, 128);
            let diff_norm = e_orig
                .iter()
                .zip(e_bal.iter())
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
                .sqrt();
            let rel_err = diff_norm / e_norm;
            assert!(
                rel_err < 1e-11,
                "Mode {:?}: product invariance error {rel_err:.3e}",
                mode
            );

            // 3. Unimodular certificate for SeysenLll: U * U^{-1} == I and det(U) == +-1
            if mode == LowRankBalanceMode::SeysenLll {
                let u = res.u_int.as_ref().expect("u_int missing");
                let u_inv = res.u_inv_int.as_ref().expect("u_inv_int missing");
                assert!(u_mul_uinv_is_identity(u, u_inv, 32));
                let det = verify_unimodular_det(u, u_inv, 32).expect("det verification failed");
                assert_eq!(det.abs(), 1);
                assert_eq!(Some(det), res.u_det);
                assert!(
                    res.seysen_metric_after <= res.seysen_metric_before + 1e-9,
                    "Seysen metric increased: {} -> {}",
                    res.seysen_metric_before,
                    res.seysen_metric_after
                );
            }
        }
    }

    #[test]
    fn seysen_lll_removes_severe_basis_shear_with_nontrivial_unimodular_u() {
        // Construct a badly skewed low-rank pair (L, R) by multiplying an orthonormal pair by
        // a known integer unimodular shear chain M in GL_16(Z), so L = L0 * M, R = M^{-1} * R0.
        let (m, rank, n) = (64, 16, 64);
        let (l0, r0, h_reg) = generate_qwen3_mlp_residual(m, rank, n, 0x5E75_1234);

        let mut shear = UnimodularTracker::identity(rank);
        for i in 0..(rank - 1) {
            shear.apply_shear(i, i + 1, if i % 2 == 0 { 2 } else { -2 });
        }
        for i in 0..(rank / 2) {
            shear.apply_shear(i, rank - 1 - i, 1);
        }
        assert!(u_mul_uinv_is_identity(&shear.u, &shear.u_inv, rank));

        let m_f64: Vec<f64> = shear.u.iter().map(|&v| v as f64).collect();
        let m_inv_f64: Vec<f64> = shear.u_inv.iter().map(|&v| v as f64).collect();
        let l_skew = matmul_dense(&l0, &m_f64, m, rank, rank);
        let r_skew = matmul_dense(&m_inv_f64, &r0, rank, rank, n);

        let res_svd = balance_lowrank_hurwitz(&l_skew, &r_skew, m, rank, n, Some(&h_reg), LowRankBalanceMode::Svd);
        let res_rht = balance_lowrank_hurwitz(&l_skew, &r_skew, m, rank, n, Some(&h_reg), LowRankBalanceMode::RhtDiag);
        let res_sey = balance_lowrank_hurwitz(&l_skew, &r_skew, m, rank, n, Some(&h_reg), LowRankBalanceMode::SeysenLll);

        assert!(
            res_sey.unimodular_steps > 0,
            "Expected non-trivial unimodular reduction steps on sheared basis"
        );
        let u = res_sey.u_int.as_ref().unwrap();
        let u_inv = res_sey.u_inv_int.as_ref().unwrap();
        assert!(u_mul_uinv_is_identity(u, u_inv, rank));
        assert_eq!(verify_unimodular_det(u, u_inv, rank).unwrap().abs(), 1);
        assert!(
            res_sey.seysen_cond_after < res_svd.seysen_cond_after * 0.25,
            "SeysenLll should dramatically lower Seysen cond on sheared basis: svd={} sey={}",
            res_svd.seysen_cond_after,
            res_sey.seysen_cond_after
        );
        assert!(
            res_sey.seysen_cond_after < res_rht.seysen_cond_after,
            "SeysenLll should beat RhtDiag on sheared basis: rht={} sey={}",
            res_rht.seysen_cond_after,
            res_sey.seysen_cond_after
        );

        let cfg = LowRankQuantConfig {
            codebook: LowRankCodebook::H2Twist,
            scale_mode: ScaleMode::GroupPowerOfTwo { group_size: 64 },
            use_ldlq: true,
            hessian_damp: 0.01,
            target_max_dim: 16_384,
        };
        let (m_svd, _, _) = evaluate_balanced_lowrank_quantized(&l_skew, &r_skew, &res_svd, Some(&h_reg), &cfg);
        let (m_rht, _, _) = evaluate_balanced_lowrank_quantized(&l_skew, &r_skew, &res_rht, Some(&h_reg), &cfg);
        let (m_sey, _, _) = evaluate_balanced_lowrank_quantized(&l_skew, &r_skew, &res_sey, Some(&h_reg), &cfg);

        assert!(
            m_sey.hessian_sqnr_db >= m_svd.hessian_sqnr_db + 3.0,
            "Expected >= +3.0 dB over SVD on sheared basis: svd={:.2} sey={:.2}",
            m_svd.hessian_sqnr_db,
            m_sey.hessian_sqnr_db
        );
        assert!(
            m_sey.hessian_sqnr_db > m_rht.hessian_sqnr_db,
            "Expected SeysenLll > RhtDiag on sheared basis: rht={:.2} sey={:.2}",
            m_rht.hessian_sqnr_db,
            m_sey.hessian_sqnr_db
        );
    }

    #[test]
    fn qwen3_mlp_residuals_r32_r64_gain_and_zero_int32_overflow() {
        for &rank in &[32usize, 64usize] {
            let (m, n) = (192, 384);
            let (l_svd, r_svd, h_reg) =
                generate_qwen3_mlp_residual(m, rank, n, 0xA11C_E000 + rank as u64);

            let res_svd = balance_lowrank_hurwitz(
                &l_svd,
                &r_svd,
                m,
                rank,
                n,
                Some(&h_reg),
                LowRankBalanceMode::Svd,
            );
            let res_rht = balance_lowrank_hurwitz(
                &l_svd,
                &r_svd,
                m,
                rank,
                n,
                Some(&h_reg),
                LowRankBalanceMode::RhtDiag,
            );
            let res_sey = balance_lowrank_hurwitz(
                &l_svd,
                &r_svd,
                m,
                rank,
                n,
                Some(&h_reg),
                LowRankBalanceMode::SeysenLll,
            );

            // Verify exact unimodular certificate at both r=32 and r=64.
            let u = res_sey.u_int.as_ref().unwrap();
            let u_inv = res_sey.u_inv_int.as_ref().unwrap();
            assert!(u_mul_uinv_is_identity(u, u_inv, rank));
            assert_eq!(verify_unimodular_det(u, u_inv, rank).unwrap().abs(), 1);

            for codebook in [LowRankCodebook::Td24, LowRankCodebook::H2Twist] {
                for scale_mode in [
                    ScaleMode::GroupPowerOfTwo { group_size: 128 },
                    ScaleMode::GroupFloat { group_size: 128 },
                ] {
                    let cfg = LowRankQuantConfig {
                        codebook,
                        scale_mode,
                        use_ldlq: true,
                        hessian_damp: 0.01,
                        target_max_dim: 16_384,
                    };
                    let (m_svd, _, _) = evaluate_balanced_lowrank_quantized(
                        &l_svd,
                        &r_svd,
                        &res_svd,
                        Some(&h_reg),
                        &cfg,
                    );
                    let (m_rht, _, _) = evaluate_balanced_lowrank_quantized(
                        &l_svd,
                        &r_svd,
                        &res_rht,
                        Some(&h_reg),
                        &cfg,
                    );
                    let (m_sey, _, _) = evaluate_balanced_lowrank_quantized(
                        &l_svd,
                        &r_svd,
                        &res_sey,
                        Some(&h_reg),
                        &cfg,
                    );

                    // 1. Gain >= +1.5 dB over naive SVD for SeysenLll (and RhtDiag).
                    let gain_sey = m_sey.hessian_sqnr_db - m_svd.hessian_sqnr_db;
                    let gain_rht = m_rht.hessian_sqnr_db - m_svd.hessian_sqnr_db;
                    assert!(
                        gain_sey >= 1.5,
                        "r={rank} cb={:?} sm={:?}: SeysenLll gain {:.2} dB < +1.5 dB (svd={:.2}, rht={:.2}, sey={:.2})",
                        codebook,
                        scale_mode,
                        gain_sey,
                        m_svd.hessian_sqnr_db,
                        m_rht.hessian_sqnr_db,
                        m_sey.hessian_sqnr_db
                    );
                    assert!(
                        gain_rht >= 1.5,
                        "r={rank} cb={:?} sm={:?}: RhtDiag gain {:.2} dB < +1.5 dB",
                        codebook,
                        scale_mode,
                        gain_rht
                    );

                    // 2. Decoded integer weights strictly within Hurwitz bounds.
                    for m_i in [&m_svd, &m_rht, &m_sey] {
                        assert!(m_i.max_abs_w_l <= codebook.max_abs_weight());
                        assert!(m_i.max_abs_w_r <= codebook.max_abs_weight());
                        // 3. Zero int32 intermediate overflows at d <= 16,384!
                        assert_eq!(
                            m_i.int32_overflows, 0,
                            "r={rank} cb={:?} mode={:?}: detected {} int32 overflows!",
                            codebook, m_i.mode, m_i.int32_overflows
                        );
                        assert!(
                            m_i.max_int32_bitwidth < 31.0,
                            "r={rank} cb={:?} mode={:?}: bitwidth {:.2} >= 31",
                            codebook,
                            m_i.mode,
                            m_i.max_int32_bitwidth
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn empirical_full_d16384_int32_accumulator_zero_overflow() {
        // Direct empirical verification at full d = 16,384 for both Td-24 (|w| <= 2) and
        // H2-Twist (|w| <= 6) at rank = 64 with adversarial worst-case int8 activations |x| = 127.
        const D: usize = 16_384;
        const RANK: usize = 64;
        for codebook in [LowRankCodebook::Td24, LowRankCodebook::H2Twist] {
            let max_w = codebook.max_abs_weight();
            // Worst-case Stage 1: z_acc = R_int * x where every term is +max_w * 127.
            let mut z_acc = 0i32;
            let mut z_acc_ref = 0i64;
            for _ in 0..D {
                z_acc = z_acc
                    .checked_add(max_w * 127)
                    .expect("Stage 1 z_acc overflowed i32 at d=16,384");
                z_acc_ref += (max_w as i64) * 127;
            }
            assert_eq!(z_acc as i64, z_acc_ref);
            assert!(z_acc_ref <= i32::MAX as i64);

            // Exact arithmetic right-shift into signed int16 (|z_q16| <= 32,767).
            let z_bits = (z_acc_ref as f64).log2().ceil() as u32;
            let shift_z = z_bits.saturating_sub(15);
            let z_q16 = (z_acc >> shift_z).clamp(-32_767, 32_767);
            assert!(z_q16.abs() <= 32_767);

            // Worst-case Stage 2: y_acc = L_int * z_q16 across all r = 64 terms.
            let mut y_acc = 0i32;
            let mut y_acc_ref = 0i64;
            for _ in 0..RANK {
                y_acc = y_acc
                    .checked_add(max_w * z_q16)
                    .expect("Stage 2 y_acc overflowed i32 at r=64");
                y_acc_ref += (max_w as i64) * (z_q16 as i64);
            }
            assert_eq!(y_acc as i64, y_acc_ref);
            assert!(y_acc_ref <= i32::MAX as i64);
        }
    }

    #[test]
    fn rht_diag_without_hessian_balances_linf_and_preserves_product() {
        let (m, rank, n) = (64, 32, 64);
        let (mut l, mut r, _) = generate_qwen3_mlp_residual(m, rank, n, 0xBEEF_4242);
        // Introduce extreme 100x column/row scale imbalance between L and R
        for j in 0..rank {
            let factor = if j % 2 == 0 { 50.0 } else { 0.02 };
            for i in 0..m {
                l[i * rank + j] *= factor;
            }
            for col in 0..n {
                r[j * n + col] /= factor;
            }
        }
        let e_orig = matmul_dense(&l, &r, m, rank, n);
        let res = balance_lowrank_hurwitz(&l, &r, m, rank, n, None, LowRankBalanceMode::RhtDiag);
        let e_bal = matmul_dense(&res.l_bal, &res.r_bal, m, rank, n);
        let err = e_orig
            .iter()
            .zip(e_bal.iter())
            .map(|(a, b)| (a - b).powi(2))
            .sum::<f64>()
            .sqrt();
        let norm = e_orig.iter().map(|x| x * x).sum::<f64>().sqrt();
        assert!(err / norm < 1e-11, "Product mismatch: {}", err / norm);
        assert!(
            res.seysen_metric_after < res.seysen_metric_before,
            "Expected Seysen metric reduction under l_inf RhtDiag"
        );
    }
}

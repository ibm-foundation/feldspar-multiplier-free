// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Exact Architectural Gauge Descent for Multi-Layer Pre-RMSNorm + RoPE + SwiGLU Transformers.
//!
//! Optimizes strictly on the **exact zero-drift functional symmetry group** `G` of a
//! Pre-RMSNorm Transformer (zero change to the unquantized function `f_{g · θ_0}(x) ≡ f_{θ_0}(x)`
//! for ALL inputs `x`, zero inference overhead — every gauge folds directly into the weights!):
//!
//!   1. Global residual-stream orthogonal gauge `Q ∈ O(d)` (after folding RMSNorm γ into weights):
//!        - `tok_emb, lm_head, W_Q, W_K, W_V, W_gate, W_up  ↦  W · Q^T`
//!        - `W_O, W_down                                    ↦  Q · W`
//!   2. Per-layer, per-head Value-Output gauge `(R_{l,h} ∈ O(d_h), s^V_l ∈ R_+^d)`:
//!        - `W_V^{(h)}  ↦  diag(s^V_{l,h}) R_{l,h} (W_V^{(h)} Q^T)`
//!        - `W_O^{(h)}  ↦  (Q W_O^{(h)}) R_{l,h}^T diag(s^V_{l,h})^{-1}`
//!   3. Per-layer SwiGLU exact diagonal gauge `s^{ffn}_l ∈ R_+^{d_ff}`:
//!        - `W_up       ↦  diag(s^{ffn}_l) (W_up Q^T)`
//!        - `W_down     ↦  (Q W_down) diag(s^{ffn}_l)^{-1}`
//!
//! Orthogonal factors are updated via exact Cayley retraction on `SO(n)` / `O(n)`; diagonal
//! scaling factors are updated in log-scale Lie algebra space.

use crate::isoclinic_layer::LinearMode;
use crate::optim::{cosine_lr, OptimKind};
use crate::schedule::SplitMix64;
use crate::transformer::{TransformerConfig, TransformerModel};
use twindragon_ptq::gauge::{
    compute_free_column_gauge, refine_htwist_gauge_par, soft_htwist_forward_and_vjp,
    GaugeDescentConfig, GaugeInit, GaugeMode, SoftHTwistChunkCache,
};
use twindragon_ptq::{
    quantize_htwist_euclidean, quantize_matrix_htwist_par, HTwistPreparedHessian, HTwistPtqConfig,
    IncoherenceMode, ScaleMode,
};
use std::time::Instant;

// -----------------------------------------------------------------------------
// Dense linear algebra helpers (f64) for exact Cayley retraction on O(n)
// -----------------------------------------------------------------------------

fn eye_f64(n: usize) -> Vec<f64> {
    let mut m = vec![0.0f64; n * n];
    for i in 0..n {
        m[i * n + i] = 1.0;
    }
    m
}

fn hadamard_ortho_f64(n: usize) -> Vec<f64> {
    assert!(n.is_power_of_two());
    let mut h = vec![1.0f64];
    let mut sz = 1usize;
    while sz < n {
        let mut next = vec![0.0f64; (2 * sz) * (2 * sz)];
        for i in 0..sz {
            for j in 0..sz {
                let v = h[i * sz + j];
                next[i * (2 * sz) + j] = v;
                next[i * (2 * sz) + (j + sz)] = v;
                next[(i + sz) * (2 * sz) + j] = v;
                next[(i + sz) * (2 * sz) + (j + sz)] = -v;
            }
        }
        h = next;
        sz *= 2;
    }
    let s = 1.0 / (n as f64).sqrt();
    for v in &mut h {
        *v *= s;
    }
    h
}

/// C = A * B where A is [m, k], B is [k, n], C is [m, n].
fn matmul_nn(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        let crow = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let aip = arow[p];
            if aip == 0.0 {
                continue;
            }
            let brow = &b[p * n..(p + 1) * n];
            for j in 0..n {
                crow[j] += aip * brow[j];
            }
        }
    }
    c
}

/// C = A * B^T where A is [m, k], B is [n, k], C is [m, n].
fn matmul_nt(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
    let mut c = vec![0.0f64; m * n];
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut s = 0.0;
            for p in 0..k {
                s += arow[p] * brow[p];
            }
            c[i * n + j] = s;
        }
    }
    c
}

/// Accumulate `dst += A^T * B` where A is [m, k], B is [m, n], dst is [k, n].
fn matmul_tn_accum(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, dst: &mut [f64]) {
    for p in 0..m {
        let arow = &a[p * k..(p + 1) * k];
        let brow = &b[p * n..(p + 1) * n];
        for i in 0..k {
            let api = arow[i];
            if api == 0.0 {
                continue;
            }
            let drow = &mut dst[i * n..(i + 1) * n];
            for j in 0..n {
                drow[j] += api * brow[j];
            }
        }
    }
}

/// Accumulate `dst += A * B^T` where A is [m, k], B is [n, k], dst is [m, n].
fn matmul_nt_accum(a: &[f64], b: &[f64], m: usize, k: usize, n: usize, dst: &mut [f64]) {
    for i in 0..m {
        let arow = &a[i * k..(i + 1) * k];
        for j in 0..n {
            let brow = &b[j * k..(j + 1) * k];
            let mut s = 0.0;
            for p in 0..k {
                s += arow[p] * brow[p];
            }
            dst[i * n + j] += s;
        }
    }
}

/// Solve `A X = B` for `n x n` matrix `A` and `n x n` RHS `B` via Gaussian elimination with
/// partial pivoting. Used for exact Cayley retraction `(I + α Ω)^{-1} (I - α Ω) Q`.
fn solve_linear_nxn(a_in: &[f64], b_in: &[f64], n: usize) -> Vec<f64> {
    let mut a = a_in.to_vec();
    let mut b = b_in.to_vec();

    for col in 0..n {
        // Partial pivot
        let mut piv = col;
        let mut max_abs = a[col * n + col].abs();
        for r in (col + 1)..n {
            let v = a[r * n + col].abs();
            if v > max_abs {
                max_abs = v;
                piv = r;
            }
        }
        if piv != col {
            for j in col..n {
                a.swap(col * n + j, piv * n + j);
            }
            for j in 0..n {
                b.swap(col * n + j, piv * n + j);
            }
        }
        let diag = a[col * n + col];
        let inv_d = 1.0 / diag;
        for r in (col + 1)..n {
            let factor = a[r * n + col] * inv_d;
            if factor == 0.0 {
                continue;
            }
            for j in (col + 1)..n {
                a[r * n + j] -= factor * a[col * n + j];
            }
            for j in 0..n {
                b[r * n + j] -= factor * b[col * n + j];
            }
        }
    }

    // Back-substitution
    let mut x = vec![0.0f64; n * n];
    for r in (0..n).rev() {
        let inv_d = 1.0 / a[r * n + r];
        for j in 0..n {
            let mut sum = b[r * n + j];
            for k in (r + 1)..n {
                sum -= a[r * n + k] * x[k * n + j];
            }
            x[r * n + j] = sum * inv_d;
        }
    }
    x
}

/// Exact Cayley retraction step on `O(n)` given Euclidean gradient `g_q` and momentum buffer `mom`:
///   `Ω = skew(G_Q Q^T) = 0.5 (G_Q Q^T - Q G_Q^T)`
///   `M ← β M + (1 - β) Ω`
///   `Q_new = (I + (lr/2) M)^{-1} (I - (lr/2) M) Q`
/// Keeps `Q^T Q = I` to machine precision (~1e-14)!
pub fn cayley_step_ortho(
    q: &mut [f64],
    g_q: &[f64],
    mom: &mut [f64],
    n: usize,
    lr: f64,
    beta: f64,
) {
    let gqt = matmul_nt(g_q, q, n, n, n);
    let mut omega_norm_sq = 0.0;
    for i in 0..n {
        for j in 0..n {
            let sk = 0.5 * (gqt[i * n + j] - gqt[j * n + i]);
            mom[i * n + j] = beta * mom[i * n + j] + (1.0 - beta) * sk;
            omega_norm_sq += mom[i * n + j] * mom[i * n + j];
        }
    }
    let norm = omega_norm_sq.sqrt();
    if norm < 1e-14 {
        return;
    }
    // Scale step by normalized Frobenius norm so `lr` is a clean angular radian step!
    let alpha = 0.5 * lr / norm.max(1e-6);
    let mut lhs = vec![0.0f64; n * n];
    let mut rhs = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..n {
            let id = if i == j { 1.0 } else { 0.0 };
            let m_ij = alpha * mom[i * n + j];
            lhs[i * n + j] = id + m_ij;
            rhs[i * n + j] = id - m_ij;
        }
    }
    let rhs_q = matmul_nn(&rhs, q, n, n, n);
    let q_new = solve_linear_nxn(&lhs, &rhs_q, n);
    q.copy_from_slice(&q_new);
}

// -----------------------------------------------------------------------------
// Exact RMSNorm folding & Exact Architectural Gauge Group G
// -----------------------------------------------------------------------------

/// Fold all Pre-RMSNorm scale vectors (`rms_att`, `rms_ffn`, `rms_final`) into downstream linear
/// layers so every RMSNorm has `γ = 1` and commutes identically with any `Q ∈ O(d)`.
pub fn fold_rmsnorm_inplace(model: &mut TransformerModel) {
    let d = model.cfg.d_model;
    let vocab = model.cfg.vocab_size;

    let scale_cols = |w: &mut [f32], rows: usize, cols: usize, gamma: &[f32]| {
        for r in 0..rows {
            let row = &mut w[r * cols..(r + 1) * cols];
            for c in 0..cols {
                row[c] *= gamma[c];
            }
        }
    };

    for blk in &mut model.blocks {
        let g_att = blk.rms_att.clone();
        scale_cols(&mut blk.wq.master, d, d, &g_att);
        scale_cols(&mut blk.wk.master, d, d, &g_att);
        scale_cols(&mut blk.wv.master, d, d, &g_att);
        blk.rms_att.fill(1.0);

        let g_ffn = blk.rms_ffn.clone();
        let d_ff = model.cfg.d_ff;
        scale_cols(&mut blk.w_gate.master, d_ff, d, &g_ffn);
        scale_cols(&mut blk.w_up.master, d_ff, d, &g_ffn);
        blk.rms_ffn.fill(1.0);
    }

    let g_fin = model.rms_final.clone();
    scale_cols(&mut model.lm_head, vocab, d, &g_fin);
    model.rms_final.fill(1.0);
}

/// Element of the exact architectural gauge group `G` of a Pre-RMSNorm + RoPE + SwiGLU Transformer.
#[derive(Clone)]
pub struct ExactTransformerGauge {
    pub d_model: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub d_ff: usize,
    pub n_layers: usize,
    /// Global residual-stream orthogonal rotation `Q ∈ O(d)`.
    pub q_res: Vec<f64>,
    /// Per-layer, per-head orthogonal Value-Output rotations `R_{l,h} ∈ O(d_h)`.
    pub r_vo: Vec<Vec<Vec<f64>>>,
    /// Per-layer Value-Output log-scales `u^V_l ∈ R^d` (`s = exp(u)`).
    pub u_vo: Vec<Vec<f64>>,
    /// Per-layer SwiGLU Up-Down log-scales `u^{ffn}_l ∈ R^{d_ff}` (`s = exp(u)`).
    pub u_ffn: Vec<Vec<f64>>,
}

impl ExactTransformerGauge {
    pub fn identity(cfg: &TransformerConfig) -> Self {
        let d = cfg.d_model;
        let hd = cfg.head_dim();
        Self {
            d_model: d,
            n_heads: cfg.n_heads,
            head_dim: hd,
            d_ff: cfg.d_ff,
            n_layers: cfg.n_layers,
            q_res: eye_f64(d),
            r_vo: (0..cfg.n_layers)
                .map(|_| (0..cfg.n_heads).map(|_| eye_f64(hd)).collect())
                .collect(),
            u_vo: vec![vec![0.0; d]; cfg.n_layers],
            u_ffn: vec![vec![0.0; cfg.d_ff]; cfg.n_layers],
        }
    }

    /// Fixed randomized Hadamard gauge (QuaRot baseline): `Q = H_d diag(±1)`, `R_{l,h} = H_{hd} diag(±1)`.
    pub fn random_hadamard(cfg: &TransformerConfig, seed: u64) -> Self {
        let mut g = Self::identity(cfg);
        let mut rng = SplitMix64::new(seed);
        let mut rand_had = |n: usize| -> Vec<f64> {
            let mut h = hadamard_ortho_f64(n);
            for j in 0..n {
                let sgn = if (rng.next_u64() & 1) == 0 { 1.0 } else { -1.0 };
                for i in 0..n {
                    h[i * n + j] *= sgn;
                }
            }
            h
        };
        g.q_res = rand_had(cfg.d_model);
        let hd = cfg.head_dim();
        for l in 0..cfg.n_layers {
            for h in 0..cfg.n_heads {
                g.r_vo[l][h] = rand_had(hd);
            }
        }
        g
    }

    /// Populate exact Cauchy–Schwarz free-column gauges `u_vo` (`W_V ↔ W_O`) and
    /// `u_ffn` (`W_up ↔ W_down`) from calibration Hessians of the currently rotated model.
    pub fn apply_cauchy_schwarz_scales(
        &mut self,
        base_folded: &TransformerModel,
        cal_seqs: &[&[usize]],
        alpha: f64,
    ) {
        let cur_model = self.apply_to_model(base_folded);
        let d = self.d_model;
        let d_ff = self.d_ff;
        let n_layers = self.n_layers;
        let mut hessians: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, usize)> = (0..n_layers)
            .map(|_| (vec![0.0; d * d], vec![0.0; d * d], vec![0.0; d * d], vec![0.0; d_ff * d_ff], 0))
            .collect();
        for inp in cal_seqs {
            cur_model.forward_probs_and_hessians(inp, Some(&mut hessians));
        }
        for l in 0..n_layers {
            let cnt = hessians[l].4.max(1) as f64;
            let h_o_diag: Vec<f64> = (0..d).map(|i| hessians[l].1[i * d + i] / cnt).collect();
            let h_dn_diag: Vec<f64> = (0..d_ff).map(|i| hessians[l].3[i * d_ff + i] / cnt).collect();
            let wo_f64: Vec<f64> = cur_model.blocks[l].wo.master.iter().map(|&x| x as f64).collect();
            let wdn_f64: Vec<f64> = cur_model.blocks[l].w_down.master.iter().map(|&x| x as f64).collect();
            let s_vo = compute_free_column_gauge(&wo_f64, d, d, &h_o_diag, alpha, 4.0);
            let s_ffn = compute_free_column_gauge(&wdn_f64, d, d_ff, &h_dn_diag, alpha, 4.0);
            for i in 0..d {
                self.u_vo[l][i] += s_vo[i].ln();
            }
            for i in 0..d_ff {
                self.u_ffn[l][i] += s_ffn[i].ln();
            }
        }
    }

    /// Apply this exact gauge transformation `g · base` to a folded FP32 `TransformerModel`.
    pub fn apply_to_model(&self, base: &TransformerModel) -> TransformerModel {
        let mut out = base.clone_weights();
        let d = self.d_model;
        let d_ff = self.d_ff;
        let hd = self.head_dim;
        let vocab = base.cfg.vocab_size;

        let to_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
        let write_f32 = |dst: &mut [f32], src: &[f64]| {
            for (a, &b) in dst.iter_mut().zip(src.iter()) {
                *a = b as f32;
            }
        };

        // Embeddings and lm_head: W * Q^T
        let emb_t = matmul_nt(&to_f64(&base.tok_emb), &self.q_res, vocab, d, d);
        write_f32(&mut out.tok_emb, &emb_t);
        let lm_t = matmul_nt(&to_f64(&base.lm_head), &self.q_res, vocab, d, d);
        write_f32(&mut out.lm_head, &lm_t);

        for l in 0..self.n_layers {
            let sb = &base.blocks[l];
            let db = &mut out.blocks[l];

            // Q, K, gate: right-rotate by Q^T
            write_f32(&mut db.wq.master, &matmul_nt(&to_f64(&sb.wq.master), &self.q_res, d, d, d));
            write_f32(&mut db.wk.master, &matmul_nt(&to_f64(&sb.wk.master), &self.q_res, d, d, d));
            write_f32(
                &mut db.w_gate.master,
                &matmul_nt(&to_f64(&sb.w_gate.master), &self.q_res, d_ff, d, d),
            );

            // V, O: Q on residual side, per-head R_{l,h} and diag(exp(u_vo)) on head side
            let wv_q = matmul_nt(&to_f64(&sb.wv.master), &self.q_res, d, d, d);
            let wo_q = matmul_nn(&self.q_res, &to_f64(&sb.wo.master), d, d, d);
            let mut wv_final = vec![0.0f64; d * d];
            let mut wo_final = vec![0.0f64; d * d];

            for h in 0..self.n_heads {
                let r_h = &self.r_vo[l][h];
                let off = h * hd;
                // Extract V head rows [hd, d] -> R_h * V_h
                let vh = &wv_q[off * d..(off + hd) * d];
                let rvh = matmul_nn(r_h, vh, hd, hd, d);
                for i in 0..hd {
                    let s = self.u_vo[l][off + i].exp();
                    for j in 0..d {
                        wv_final[(off + i) * d + j] = s * rvh[i * d + j];
                    }
                }
                // Extract O head cols [d, hd] -> O_h * R_h^T * diag(s^-1)
                let mut oh = vec![0.0f64; d * hd];
                for r in 0..d {
                    for c in 0..hd {
                        oh[r * hd + c] = wo_q[r * d + off + c];
                    }
                }
                let ohr = matmul_nt(&oh, r_h, d, hd, hd);
                for r in 0..d {
                    for c in 0..hd {
                        let inv_s = (-self.u_vo[l][off + c]).exp();
                        wo_final[r * d + off + c] = ohr[r * hd + c] * inv_s;
                    }
                }
            }
            write_f32(&mut db.wv.master, &wv_final);
            write_f32(&mut db.wo.master, &wo_final);

            // Up, Down: Q on residual side, diag(exp(u_ffn)) on intermediate side
            let mut wup = matmul_nt(&to_f64(&sb.w_up.master), &self.q_res, d_ff, d, d);
            for i in 0..d_ff {
                let s = self.u_ffn[l][i].exp();
                for j in 0..d {
                    wup[i * d + j] *= s;
                }
            }
            write_f32(&mut db.w_up.master, &wup);

            let mut wdn = matmul_nn(&self.q_res, &to_f64(&sb.w_down.master), d, d, d_ff);
            for r in 0..d {
                for i in 0..d_ff {
                    wdn[r * d_ff + i] *= (-self.u_ffn[l][i]).exp();
                }
            }
            write_f32(&mut db.w_down.master, &wdn);
        }

        out
    }
}

// -----------------------------------------------------------------------------
// Soft H-Twist wrapper for differentiable end-to-end KL Gauge Descent
// -----------------------------------------------------------------------------

fn calibrate_row_group_scales_fast(w: &[f64], rows: usize, cols: usize, k_bits: u8, group_size: usize) -> Vec<f64> {
    let ng = cols / group_size;
    let max_odd = ((1i32 << k_bits) - 1) as f64;
    let mut scales = vec![0.0f64; rows * ng];
    for r in 0..rows {
        for g in 0..ng {
            let sl = &w[r * cols + g * group_size..r * cols + (g + 1) * group_size];
            let mut ss = 0.0;
            for &v in sl {
                ss += v * v;
            }
            let rms = (ss / (group_size as f64)).sqrt();
            if rms < 1e-12 {
                continue;
            }
            let s0 = rms / (max_odd * 0.42);
            let mut best_s = s0;
            let mut best_err = f64::INFINITY;
            for &mult in &[0.65, 0.85, 1.05, 1.25] {
                let s = s0 * mult;
                let inv_s = 1.0 / s;
                let mut num = 0.0;
                let mut den = 0.0;
                for c in 0..(group_size / 4) {
                    let v = [
                        sl[4 * c] * inv_s,
                        sl[4 * c + 1] * inv_s,
                        sl[4 * c + 2] * inv_s,
                        sl[4 * c + 3] * inv_s,
                    ];
                    let (_, qs) = quantize_htwist_euclidean(v, k_bits);
                    for i in 0..4 {
                        num += sl[4 * c + i] * qs[i];
                        den += qs[i] * qs[i];
                    }
                }
                if den > 1e-12 && num > 0.0 {
                    let s_opt = (num / den).max(1e-7);
                    let mut err = 0.0;
                    for c in 0..(group_size / 4) {
                        let v = [
                            sl[4 * c] * inv_s,
                            sl[4 * c + 1] * inv_s,
                            sl[4 * c + 2] * inv_s,
                            sl[4 * c + 3] * inv_s,
                        ];
                        let (_, q) = quantize_htwist_euclidean(v, k_bits);
                        for i in 0..4 {
                            let d = sl[4 * c + i] - q[i] * s_opt;
                            err += d * d;
                        }
                    }
                    if err < best_err {
                        best_err = err;
                        best_s = s_opt;
                    }
                }
            }
            scales[r * ng + g] = best_s;
        }
    }
    scales
}

/// Quantize a matrix `[rows, cols]` with soft `H-Twist` (returning quantized f32 + VJP caches),
/// or hard `H-Twist` when `soft == false`.
fn quantize_matrix_soft_or_hard(
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    k_bits: u8,
    group_size: usize,
    tau_odd: f64,
    tau_coset: f64,
    soft: bool,
) -> (Vec<f32>, Vec<SoftHTwistChunkCache>) {
    let w_f64: Vec<f64> = w_f32.iter().map(|&x| x as f64).collect();
    let scales = calibrate_row_group_scales_fast(&w_f64, rows, cols, k_bits, group_size);
    let chunks = cols / 4;
    let group_chunks = group_size / 4;
    let ng = cols / group_size;

    let mut out = vec![0.0f32; rows * cols];
    let mut caches = if soft {
        vec![SoftHTwistChunkCache::default(); rows * chunks]
    } else {
        Vec::new()
    };

    for r in 0..rows {
        for c in 0..chunks {
            let sc = scales[r * ng + c / group_chunks];
            if sc <= 1e-15 {
                continue;
            }
            let inv_s = 1.0 / sc;
            let off = r * cols + 4 * c;
            let v = [
                w_f64[off] * inv_s,
                w_f64[off + 1] * inv_s,
                w_f64[off + 2] * inv_s,
                w_f64[off + 3] * inv_s,
            ];
            if soft {
                let (qs, cache) = soft_htwist_forward_and_vjp(v, k_bits, tau_odd, tau_coset);
                caches[r * chunks + c] = cache;
                for i in 0..4 {
                    out[off + i] = (qs[i] * sc) as f32;
                }
            } else {
                let (_, qh) = quantize_htwist_euclidean(v, k_bits);
                for i in 0..4 {
                    out[off + i] = (qh[i] * sc) as f32;
                }
            }
        }
    }
    (out, caches)
}

fn apply_soft_vjp(
    grad_q: &[f32],
    caches: &[SoftHTwistChunkCache],
    rows: usize,
    cols: usize,
    blend_ste: f64,
) -> Vec<f64> {
    let chunks = cols / 4;
    let mut out = vec![0.0f64; rows * cols];
    for r in 0..rows {
        for c in 0..chunks {
            let off = r * cols + 4 * c;
            let u = [
                grad_q[off] as f64,
                grad_q[off + 1] as f64,
                grad_q[off + 2] as f64,
                grad_q[off + 3] as f64,
            ];
            let g_soft = caches[r * chunks + c].vjp(u);
            for i in 0..4 {
                out[off + i] = (1.0 - blend_ste) * g_soft[i] + blend_ste * u[i];
            }
        }
    }
    out
}

/// Evaluate exact held-out validation PPL, mean KL vs FP32 teacher, and Top-1 agreement.
pub struct EvalReport {
    pub val_loss: f64,
    pub val_ppl: f64,
    pub val_kl: f64,
    pub top1_agree: f64,
}

pub fn eval_against_ref(
    model: &TransformerModel,
    seqs: &[(&[usize], &[usize])],
    ref_probs_list: &[Vec<f32>],
) -> EvalReport {
    let vocab = model.cfg.vocab_size;
    let mut tot_nll = 0.0f64;
    let mut tot_kl = 0.0f64;
    let mut top1_ok = 0usize;
    let mut n_tok = 0usize;

    for ((inp, tgt), ref_p) in seqs.iter().zip(ref_probs_list.iter()) {
        let probs = model.forward_probs_and_hessians(inp, None);
        for t in 0..inp.len() {
            let pm = &probs[t * vocab..(t + 1) * vocab];
            let pr = &ref_p[t * vocab..(t + 1) * vocab];
            tot_nll += -(pm[tgt[t]].max(1e-30) as f64).ln();

            let mut arg_m = 0usize;
            let mut max_m = -1.0f32;
            let mut arg_r = 0usize;
            let mut max_r = -1.0f32;
            for v in 0..vocab {
                if pm[v] > max_m {
                    max_m = pm[v];
                    arg_m = v;
                }
                if pr[v] > max_r {
                    max_r = pr[v];
                    arg_r = v;
                }
                if pr[v] > 1e-12 {
                    tot_kl += (pr[v] as f64)
                        * ((pr[v] as f64).ln() - (pm[v].max(1e-30) as f64).ln());
                }
            }
            if arg_m == arg_r {
                top1_ok += 1;
            }
            n_tok += 1;
        }
    }
    let avg_loss = tot_nll / (n_tok.max(1) as f64);
    EvalReport {
        val_loss: avg_loss,
        val_ppl: avg_loss.exp(),
        val_kl: (tot_kl / (n_tok.max(1) as f64)).max(0.0),
        top1_agree: (top1_ok as f64) / (n_tok.max(1) as f64),
    }
}

/// Quantize all 7 body projections of every layer in `model` using Twindragon `H-Twist`
/// (RTN, Block-4 LDLQ, or Block-4 LDLQ + layerwise Soft `H-Twist` refinement).
pub fn quantize_transformer_htwist(
    model: &TransformerModel,
    cal_seqs: &[&[usize]],
    k_bits: u8,
    group_size: usize,
    use_ldlq: bool,
    rht_block_size: usize,
    soft_refine: Option<&GaugeDescentConfig>,
) -> TransformerModel {
    let d = model.cfg.d_model;
    let d_ff = model.cfg.d_ff;
    let n_layers = model.cfg.n_layers;

    // Collect exact layerwise Hessians on calibration sequences if needed
    let mut hessians: Vec<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>, usize)> = (0..n_layers)
        .map(|_| (vec![0.0; d * d], vec![0.0; d * d], vec![0.0; d * d], vec![0.0; d_ff * d_ff], 0))
        .collect();
    if use_ldlq || soft_refine.is_some() {
        for inp in cal_seqs {
            model.forward_probs_and_hessians(inp, Some(&mut hessians));
        }
        for hs in &mut hessians {
            let inv = 1.0 / (hs.4.max(1) as f64);
            for v in &mut hs.0 { *v *= inv; }
            for v in &mut hs.1 { *v *= inv; }
            for v in &mut hs.2 { *v *= inv; }
            for v in &mut hs.3 { *v *= inv; }
        }
    }

    let incoherence = if rht_block_size > 0 {
        IncoherenceMode::RightRht {
            block_size: rht_block_size,
            seed: 0xF31D_0003,
        }
    } else {
        IncoherenceMode::None
    };
    let ptq_cfg = HTwistPtqConfig {
        k_bits,
        scale_mode: ScaleMode::GroupFloat { group_size },
        incoherence,
        use_ldlq,
        hessian_damp: 0.05,
    };

    let mut out = model.clone_weights();
    for l in 0..n_layers {
        let (h_att, h_o, h_ffn, h_dn, _) = &hessians[l];
        let prep_att = if use_ldlq {
            Some(HTwistPreparedHessian::prepare(h_att, d, incoherence, 0.05, 4))
        } else {
            None
        };
        let prep_o = if use_ldlq {
            Some(HTwistPreparedHessian::prepare(h_o, d, incoherence, 0.05, 4))
        } else {
            None
        };
        let prep_ffn = if use_ldlq {
            Some(HTwistPreparedHessian::prepare(h_ffn, d, incoherence, 0.05, 4))
        } else {
            None
        };
        let prep_dn = if use_ldlq {
            Some(HTwistPreparedHessian::prepare(h_dn, d_ff, incoherence, 0.05, 4))
        } else {
            None
        };

        let quant_one = |w_f32: &mut [f32],
                         rows: usize,
                         cols: usize,
                         h_mat: &[f64],
                         prep: Option<&HTwistPreparedHessian>| {
            let w_f64: Vec<f64> = w_f32.iter().map(|&x| x as f64).collect();
            let mut layer = quantize_matrix_htwist_par(&w_f64, rows, cols, prep, &ptq_cfg, 4);
            if let Some(gcfg) = soft_refine {
                layer = refine_htwist_gauge_par(&w_f64, h_mat, &layer, &ptq_cfg, gcfg, 4);
            }
            let dq = layer.dequantize_dense();
            for (dst, &src) in w_f32.iter_mut().zip(dq.iter()) {
                *dst = src as f32;
            }
        };

        let blk = &mut out.blocks[l];
        quant_one(&mut blk.wq.master, d, d, h_att, prep_att.as_ref());
        quant_one(&mut blk.wk.master, d, d, h_att, prep_att.as_ref());
        quant_one(&mut blk.wv.master, d, d, h_att, prep_att.as_ref());
        quant_one(&mut blk.wo.master, d, d, h_o, prep_o.as_ref());
        quant_one(&mut blk.w_gate.master, d_ff, d, h_ffn, prep_ffn.as_ref());
        quant_one(&mut blk.w_up.master, d_ff, d, h_ffn, prep_ffn.as_ref());
        quant_one(&mut blk.w_down.master, d, d_ff, h_dn, prep_dn.as_ref());
    }
    out
}

/// Optimize `ExactTransformerGauge` on the exact zero-drift Lie group `G` by minimizing
/// end-to-end quantized `KL(p_FP32 || p_{Q_htwist(g · θ_0)})` over `cal_seqs`.
pub fn optimize_exact_gauge(
    base_folded: &TransformerModel,
    init_gauge: ExactTransformerGauge,
    cal_seqs: &[&[usize]],
    cal_ref_probs: &[Vec<f32>],
    k_bits: u8,
    group_size: usize,
    steps: usize,
    lr_ortho: f64,
    lr_scale: f64,
    use_soft_vjp: bool,
) -> ExactTransformerGauge {
    let d = base_folded.cfg.d_model;
    let d_ff = base_folded.cfg.d_ff;
    let hd = base_folded.cfg.head_dim();
    let n_heads = base_folded.cfg.n_heads;
    let n_layers = base_folded.cfg.n_layers;
    let vocab = base_folded.cfg.vocab_size;

    let mut gauge = init_gauge;
    let mut best_gauge = gauge.clone();
    let mut best_hard_kl = f64::INFINITY;

    let mut mom_q = vec![0.0f64; d * d];
    let mut mom_r: Vec<Vec<Vec<f64>>> = (0..n_layers)
        .map(|_| (0..n_heads).map(|_| vec![0.0; hd * hd]).collect())
        .collect();
    let mut mom_u_vo = vec![vec![0.0f64; d]; n_layers];
    let mut mom_u_ffn = vec![vec![0.0f64; d_ff]; n_layers];

    let to_f64 = |v: &[f32]| -> Vec<f64> { v.iter().map(|&x| x as f64).collect() };
    let inv_n = 1.0 / (cal_seqs.len().max(1) as f32);

    // Pre-cache base FP32 weights in f64
    let base_emb = to_f64(&base_folded.tok_emb);
    let base_lm = to_f64(&base_folded.lm_head);
    struct BaseBlk {
        wq: Vec<f64>,
        wk: Vec<f64>,
        wv: Vec<f64>,
        wo: Vec<f64>,
        w_gate: Vec<f64>,
        w_up: Vec<f64>,
        w_down: Vec<f64>,
    }
    let base_blks: Vec<BaseBlk> = base_folded
        .blocks
        .iter()
        .map(|b| BaseBlk {
            wq: to_f64(&b.wq.master),
            wk: to_f64(&b.wk.master),
            wv: to_f64(&b.wv.master),
            wo: to_f64(&b.wo.master),
            w_gate: to_f64(&b.w_gate.master),
            w_up: to_f64(&b.w_up.master),
            w_down: to_f64(&b.w_down.master),
        })
        .collect();

    for step in 0..steps {
        let frac = if steps > 1 {
            (step as f64) / ((steps - 1) as f64)
        } else {
            1.0
        };
        let tau_odd = 0.45 * (0.10f64 / 0.45).powf(frac);
        let tau_coset = 2.0 * (0.30f64 / 2.0).powf(frac);
        let cos_mult = 0.5 * (1.0 + (std::f64::consts::PI * frac).cos());
        let cur_lr_o = lr_ortho * (0.15 + 0.85 * cos_mult);
        let cur_lr_s = lr_scale * (0.15 + 0.85 * cos_mult);

        // 1. Build gauge-transformed continuous model g · θ_0
        let g_model = gauge.apply_to_model(base_folded);

        // 2. Quantize body projections (hard + STE, or soft H-Twist + blended VJP)
        let mut q_model = g_model.clone_weights();
        let mut caches_all: Vec<[Vec<SoftHTwistChunkCache>; 7]> = Vec::with_capacity(n_layers);

        for l in 0..n_layers {
            let gb = &g_model.blocks[l];
            let qb = &mut q_model.blocks[l];
            let (q_wq, c_wq) = quantize_matrix_soft_or_hard(&gb.wq.master, d, d, k_bits, group_size, tau_odd, tau_coset, use_soft_vjp);
            let (q_wk, c_wk) = quantize_matrix_soft_or_hard(&gb.wk.master, d, d, k_bits, group_size, tau_odd, tau_coset, use_soft_vjp);
            let (q_wv, c_wv) = quantize_matrix_soft_or_hard(&gb.wv.master, d, d, k_bits, group_size, tau_odd, tau_coset, use_soft_vjp);
            let (q_wo, c_wo) = quantize_matrix_soft_or_hard(&gb.wo.master, d, d, k_bits, group_size, tau_odd, tau_coset, use_soft_vjp);
            let (q_wg, c_wg) = quantize_matrix_soft_or_hard(&gb.w_gate.master, d_ff, d, k_bits, group_size, tau_odd, tau_coset, use_soft_vjp);
            let (q_wu, c_wu) = quantize_matrix_soft_or_hard(&gb.w_up.master, d_ff, d, k_bits, group_size, tau_odd, tau_coset, use_soft_vjp);
            let (q_wd, c_wd) = quantize_matrix_soft_or_hard(&gb.w_down.master, d, d_ff, k_bits, group_size, tau_odd, tau_coset, use_soft_vjp);
            qb.wq.master = q_wq;
            qb.wk.master = q_wk;
            qb.wv.master = q_wv;
            qb.wo.master = q_wo;
            qb.w_gate.master = q_wg;
            qb.w_up.master = q_wu;
            qb.w_down.master = q_wd;
            caches_all.push([c_wq, c_wk, c_wv, c_wo, c_wg, c_wu, c_wd]);
        }

        // 3. Evaluate KL & accumulate exact gradients wrt quantized body weights, tok_emb, lm_head
        q_model.zero_grad();
        let mut kl_sum = 0.0f64;
        for (inp, ref_p) in cal_seqs.iter().zip(cal_ref_probs.iter()) {
            kl_sum += q_model.forward_backward_kl(inp, ref_p, inv_n) as f64;
        }
        let cur_kl = kl_sum / (cal_seqs.len().max(1) as f64);

        // Track best hard-quantized gauge on calibration KL
        if !use_soft_vjp {
            if cur_kl < best_hard_kl {
                best_hard_kl = cur_kl;
                best_gauge = gauge.clone();
            }
        } else if step == 0 || (step + 1) % 5 == 0 || step + 1 == steps {
            let mut h_model = g_model.clone_weights();
            for l in 0..n_layers {
                let gb = &g_model.blocks[l];
                let hb = &mut h_model.blocks[l];
                hb.wq.master = quantize_matrix_soft_or_hard(&gb.wq.master, d, d, k_bits, group_size, tau_odd, tau_coset, false).0;
                hb.wk.master = quantize_matrix_soft_or_hard(&gb.wk.master, d, d, k_bits, group_size, tau_odd, tau_coset, false).0;
                hb.wv.master = quantize_matrix_soft_or_hard(&gb.wv.master, d, d, k_bits, group_size, tau_odd, tau_coset, false).0;
                hb.wo.master = quantize_matrix_soft_or_hard(&gb.wo.master, d, d, k_bits, group_size, tau_odd, tau_coset, false).0;
                hb.w_gate.master = quantize_matrix_soft_or_hard(&gb.w_gate.master, d_ff, d, k_bits, group_size, tau_odd, tau_coset, false).0;
                hb.w_up.master = quantize_matrix_soft_or_hard(&gb.w_up.master, d_ff, d, k_bits, group_size, tau_odd, tau_coset, false).0;
                hb.w_down.master = quantize_matrix_soft_or_hard(&gb.w_down.master, d, d_ff, k_bits, group_size, tau_odd, tau_coset, false).0;
            }
            let mut hkl = 0.0f64;
            for (inp, ref_p) in cal_seqs.iter().zip(cal_ref_probs.iter()) {
                let pr_m = h_model.forward_probs_and_hessians(inp, None);
                for t in 0..inp.len() {
                    for v in 0..vocab {
                        let pr = ref_p[t * vocab + v] as f64;
                        if pr > 1e-12 {
                            hkl += pr * (pr.ln() - (pr_m[t * vocab + v].max(1e-30) as f64).ln());
                        }
                    }
                }
            }
            hkl /= (cal_seqs.iter().map(|s| s.len()).sum::<usize>().max(1)) as f64;
            if hkl < best_hard_kl {
                best_hard_kl = hkl;
                best_gauge = gauge.clone();
            }
        }

        // 4. Pull back gradients onto exact Lie algebra of G
        let mut g_q = vec![0.0f64; d * d];
        // Embeddings & lm_head (unquantized, right-rotated by Q^T): dL/dQ += G_W^T * W_0
        matmul_tn_accum(&to_f64(&q_model.grad_tok_emb), &base_emb, vocab, d, d, &mut g_q);
        matmul_tn_accum(&to_f64(&q_model.grad_lm_head), &base_lm, vocab, d, d, &mut g_q);

        let pull_grad = |grad_q: &[f32], cache: &[SoftHTwistChunkCache], r: usize, c: usize| -> Vec<f64> {
            if use_soft_vjp {
                apply_soft_vjp(grad_q, cache, r, c, 0.25)
            } else {
                to_f64(grad_q)
            }
        };

        for l in 0..n_layers {
            let qb = &q_model.blocks[l];
            let gb = &g_model.blocks[l];
            let bb = &base_blks[l];

            let gw_q = pull_grad(&qb.wq.grad, &caches_all[l][0], d, d);
            let gw_k = pull_grad(&qb.wk.grad, &caches_all[l][1], d, d);
            let gw_v = pull_grad(&qb.wv.grad, &caches_all[l][2], d, d);
            let gw_o = pull_grad(&qb.wo.grad, &caches_all[l][3], d, d);
            let gw_gate = pull_grad(&qb.w_gate.grad, &caches_all[l][4], d_ff, d);
            let gw_up = pull_grad(&qb.w_up.grad, &caches_all[l][5], d_ff, d);
            let gw_dn = pull_grad(&qb.w_down.grad, &caches_all[l][6], d, d_ff);

            // Q, K, gate -> right-rotated by Q^T: dL/dQ += G_W^T * W_0
            matmul_tn_accum(&gw_q, &bb.wq, d, d, d, &mut g_q);
            matmul_tn_accum(&gw_k, &bb.wk, d, d, d, &mut g_q);
            matmul_tn_accum(&gw_gate, &bb.w_gate, d_ff, d, d, &mut g_q);

            // SwiGLU exact diagonal gauge u_ffn: W_up = S * (W_up0 Q^T), W_down = (Q W_down0) * S^{-1}
            let wup_cur = to_f64(&gb.w_up.master);
            let wdn_cur = to_f64(&gb.w_down.master);
            let mut g_u_ffn = vec![0.0f64; d_ff];
            for i in 0..d_ff {
                let mut dot_up = 0.0;
                for j in 0..d {
                    dot_up += gw_up[i * d + j] * wup_cur[i * d + j];
                }
                let mut dot_dn = 0.0;
                for r in 0..d {
                    dot_dn += gw_dn[r * d_ff + i] * wdn_cur[r * d_ff + i];
                }
                g_u_ffn[i] = dot_up - dot_dn;
            }
            // Pull back into Q: G_{W_up_q} = S * G_{W_up}, G_{W_dn_q} = G_{W_dn} * S^{-1}
            let mut gw_up_q = vec![0.0f64; d_ff * d];
            let mut gw_dn_q = vec![0.0f64; d * d_ff];
            for i in 0..d_ff {
                let s = gauge.u_ffn[l][i].exp();
                let inv_s = (-gauge.u_ffn[l][i]).exp();
                for j in 0..d {
                    gw_up_q[i * d + j] = s * gw_up[i * d + j];
                    gw_dn_q[j * d_ff + i] = gw_dn[j * d_ff + i] * inv_s;
                }
            }
            matmul_tn_accum(&gw_up_q, &bb.w_up, d_ff, d, d, &mut g_q);
            matmul_nt_accum(&gw_dn_q, &bb.w_down, d, d_ff, d, &mut g_q);

            // Update u_ffn (clamped to [-1.5, 1.5] so scales stay well-conditioned)
            let g_rms_ffn = (g_u_ffn.iter().map(|x| x * x).sum::<f64>() / (d_ff as f64)).sqrt();
            if g_rms_ffn > 1e-12 {
                for i in 0..d_ff {
                    mom_u_ffn[l][i] = 0.7 * mom_u_ffn[l][i] + 0.3 * (g_u_ffn[i] / g_rms_ffn);
                    gauge.u_ffn[l][i] = (gauge.u_ffn[l][i] - cur_lr_s * mom_u_ffn[l][i]).clamp(-1.5, 1.5);
                }
            }

            // V-O exact per-head gauge (R_{l,h} ∈ O(d_h), u_vo ∈ R^d)
            let wv_cur = to_f64(&gb.wv.master);
            let wo_cur = to_f64(&gb.wo.master);
            let wv_q_base = matmul_nt(&bb.wv, &gauge.q_res, d, d, d);
            let wo_q_base = matmul_nn(&gauge.q_res, &bb.wo, d, d, d);

            let mut g_u_vo = vec![0.0f64; d];
            let mut gw_v_q = vec![0.0f64; d * d];
            let mut gw_o_q = vec![0.0f64; d * d];

            for h in 0..n_heads {
                let off = h * hd;
                let r_h = &gauge.r_vo[l][h];

                // Log-scale gradient g_u_vo
                for i in 0..hd {
                    let idx = off + i;
                    let mut dot_v = 0.0;
                    for j in 0..d {
                        dot_v += gw_v[idx * d + j] * wv_cur[idx * d + j];
                    }
                    let mut dot_o = 0.0;
                    for r in 0..d {
                        dot_o += gw_o[r * d + idx] * wo_cur[r * d + idx];
                    }
                    g_u_vo[idx] = dot_v - dot_o;
                }

                // Scaled head gradients: G_rv = S * G_{W_V^{(h)}} [hd, d], G_ro = G_{W_O^{(h)}} * S^{-1} [d, hd]
                let mut g_rv = vec![0.0f64; hd * d];
                let mut g_ro = vec![0.0f64; d * hd];
                let mut vh_base = vec![0.0f64; hd * d];
                let mut oh_base = vec![0.0f64; d * hd];
                for i in 0..hd {
                    let s = gauge.u_vo[l][off + i].exp();
                    let inv_s = (-gauge.u_vo[l][off + i]).exp();
                    for j in 0..d {
                        g_rv[i * d + j] = s * gw_v[(off + i) * d + j];
                        vh_base[i * d + j] = wv_q_base[(off + i) * d + j];
                        g_ro[j * hd + i] = gw_o[j * d + off + i] * inv_s;
                        oh_base[j * hd + i] = wo_q_base[j * d + off + i];
                    }
                }

                // Exact gradient wrt R_h: G_R = G_rv * V_base^T + G_ro^T * O_base
                let mut g_rh = vec![0.0f64; hd * hd];
                matmul_nt_accum(&g_rv, &vh_base, hd, d, hd, &mut g_rh);
                matmul_tn_accum(&g_ro, &oh_base, d, hd, hd, &mut g_rh);

                // Pull back into Q: G_{V_q} = R_h^T * G_rv, G_{O_q} = G_ro * R_h
                let mut gv_back = vec![0.0f64; hd * d];
                matmul_tn_accum(r_h, &g_rv, hd, hd, d, &mut gv_back);
                let go_back = matmul_nn(&g_ro, r_h, d, hd, hd);
                for i in 0..hd {
                    for j in 0..d {
                        gw_v_q[(off + i) * d + j] = gv_back[i * d + j];
                        gw_o_q[j * d + off + i] = go_back[j * hd + i];
                    }
                }

                // Cayley update on R_{l,h} ∈ O(d_h)
                cayley_step_ortho(&mut gauge.r_vo[l][h], &g_rh, &mut mom_r[l][h], hd, cur_lr_o, 0.7);
            }

            matmul_tn_accum(&gw_v_q, &bb.wv, d, d, d, &mut g_q);
            matmul_nt_accum(&gw_o_q, &bb.wo, d, d, d, &mut g_q);

            let g_rms_vo = (g_u_vo.iter().map(|x| x * x).sum::<f64>() / (d as f64)).sqrt();
            if g_rms_vo > 1e-12 {
                for i in 0..d {
                    mom_u_vo[l][i] = 0.7 * mom_u_vo[l][i] + 0.3 * (g_u_vo[i] / g_rms_vo);
                    gauge.u_vo[l][i] = (gauge.u_vo[l][i] - cur_lr_s * mom_u_vo[l][i]).clamp(-1.5, 1.5);
                }
            }
        }

        // Exact Cayley update on global residual-stream Q ∈ O(d)
        cayley_step_ortho(&mut gauge.q_res, &g_q, &mut mom_q, d, cur_lr_o, 0.7);
    }

    best_gauge
}

/// Ablation baseline: Unconstrained QAT-STE KL distillation on the *exact same* small calibration set
/// (all body weights allowed to move off the iso-function fiber!).
pub fn run_unconstrained_qat_ste(
    base: &TransformerModel,
    cal_seqs: &[&[usize]],
    cal_ref_probs: &[Vec<f32>],
    k_bits: u8,
    group_size: usize,
    steps: usize,
    lr: f32,
) -> TransformerModel {
    let d = base.cfg.d_model;
    let d_ff = base.cfg.d_ff;
    let n_layers = base.cfg.n_layers;
    let inv_n = 1.0 / (cal_seqs.len().max(1) as f32);

    let mut latent = base.clone_weights();
    let mut best_quant = quantize_transformer_htwist(base, cal_seqs, k_bits, group_size, false, 0, None);
    let mut best_kl = f64::INFINITY;

    for step in 0..steps {
        let cur_lr = cosine_lr(step, steps, steps / 10, lr, lr * 0.1);
        let mut q_model = latent.clone_weights();
        for l in 0..n_layers {
            let lb = &latent.blocks[l];
            let qb = &mut q_model.blocks[l];
            qb.wq.master = quantize_matrix_soft_or_hard(&lb.wq.master, d, d, k_bits, group_size, 0.1, 0.3, false).0;
            qb.wk.master = quantize_matrix_soft_or_hard(&lb.wk.master, d, d, k_bits, group_size, 0.1, 0.3, false).0;
            qb.wv.master = quantize_matrix_soft_or_hard(&lb.wv.master, d, d, k_bits, group_size, 0.1, 0.3, false).0;
            qb.wo.master = quantize_matrix_soft_or_hard(&lb.wo.master, d, d, k_bits, group_size, 0.1, 0.3, false).0;
            qb.w_gate.master = quantize_matrix_soft_or_hard(&lb.w_gate.master, d_ff, d, k_bits, group_size, 0.1, 0.3, false).0;
            qb.w_up.master = quantize_matrix_soft_or_hard(&lb.w_up.master, d_ff, d, k_bits, group_size, 0.1, 0.3, false).0;
            qb.w_down.master = quantize_matrix_soft_or_hard(&lb.w_down.master, d, d_ff, k_bits, group_size, 0.1, 0.3, false).0;
        }
        q_model.zero_grad();
        let mut kl_sum = 0.0f64;
        for (inp, ref_p) in cal_seqs.iter().zip(cal_ref_probs.iter()) {
            kl_sum += q_model.forward_backward_kl(inp, ref_p, inv_n) as f64;
        }
        let cur_kl = kl_sum / (cal_seqs.len().max(1) as f64);
        if cur_kl < best_kl {
            best_kl = cur_kl;
            best_quant = q_model.clone_weights();
        }
        // Copy STE grads onto latent and run AdamW step on body weights
        for l in 0..n_layers {
            let lb = &mut latent.blocks[l];
            let qb = &q_model.blocks[l];
            lb.wq.grad.copy_from_slice(&qb.wq.grad);
            lb.wk.grad.copy_from_slice(&qb.wk.grad);
            lb.wv.grad.copy_from_slice(&qb.wv.grad);
            lb.wo.grad.copy_from_slice(&qb.wo.grad);
            lb.w_gate.grad.copy_from_slice(&qb.w_gate.grad);
            lb.w_up.grad.copy_from_slice(&qb.w_up.grad);
            lb.w_down.grad.copy_from_slice(&qb.w_down.grad);
        }
        latent.grad_tok_emb.fill(0.0);
        latent.grad_lm_head.fill(0.0);
        latent.grad_rms_final.fill(0.0);
        for lb in &mut latent.blocks {
            lb.grad_rms_att.fill(0.0);
            lb.grad_rms_ffn.fill(0.0);
        }
        latent.step(step + 1, cur_lr, 0.0, 1.0);
    }
    best_quant
}

/// End-to-end Multi-Layer Transformer Gauge Descent PTQ Benchmark Suite.
pub fn run_gauge_ptq_suite(raw_corpus: &[u8], train_steps: usize, gauge_steps: usize) {
    // Map unique bytes into compact vocabulary
    let mut byte_to_id = [usize::MAX; 256];
    let mut vocab_size = 0usize;
    let mut all_toks = Vec::with_capacity(raw_corpus.len());
    for &b in raw_corpus {
        if byte_to_id[b as usize] == usize::MAX {
            byte_to_id[b as usize] = vocab_size;
            vocab_size += 1;
        }
        all_toks.push(byte_to_id[b as usize]);
    }

    // Strict 3-way split: 75% train, 10% calibration (tiny!), 15% strictly held-out validation
    let s_train = (all_toks.len() * 75) / 100;
    let s_cal = (all_toks.len() * 85) / 100;
    let train_toks = &all_toks[..s_train];
    let cal_toks = &all_toks[s_train..s_cal];
    let val_toks = &all_toks[s_cal..];

    let seq_len = 48usize;
    let d_model = 128usize;
    let n_heads = 4usize;
    let n_layers = 4usize;
    let d_ff = 256usize;
    let group_size = 64usize;

    println!("\n============================================================================================================");
    println!(
        "  TWINDRAGON EXACT GAUGE DESCENT: 4L Pre-RMSNorm+RoPE+SwiGLU Transformer (d={d_model}, ff={d_ff}, vocab={vocab_size})"
    );
    println!(
        "  Train={} chars ({train_steps} steps) | Calibration={} chars | Held-Out Val={} chars",
        train_toks.len(),
        cal_toks.len(),
        val_toks.len()
    );
    println!("============================================================================================================");

    // 1. Train clean FP32 reference model
    let cfg = TransformerConfig {
        vocab_size,
        d_model,
        n_heads,
        n_layers,
        d_ff,
        max_seq_len: seq_len + 1,
        mode: LinearMode::Fp32,
        block_density: 1.0,
    };
    let mut fp32_model = TransformerModel::new(cfg.clone(), OptimKind::AdamW, 0x2026_1337);
    let mut rng = SplitMix64::new(0x7777_8888);
    let batch_size = 4usize;
    let inv_b = 1.0 / (batch_size as f32);
    let max_start = train_toks.len().saturating_sub(seq_len + 2).max(1);

    let t_train = Instant::now();
    for step in 0..train_steps {
        fp32_model.zero_grad();
        for _ in 0..batch_size {
            let st = rng.next_usize(max_start);
            let inp = &train_toks[st..st + seq_len];
            let tgt = &train_toks[st + 1..st + seq_len + 1];
            fp32_model.forward_backward_sequence(inp, tgt, None, inv_b);
        }
        let lr = cosine_lr(step, train_steps, train_steps / 10, 4e-3, 3e-4);
        fp32_model.step(step + 1, lr, 0.01, 1.0);
    }
    println!(
        "Trained 4L FP32 reference in {:.2}s ({:.1}K body params)",
        t_train.elapsed().as_secs_f64(),
        (fp32_model.body_param_count() as f64) / 1e3
    );

    // Build calibration sequences (small set: 12 sequences of 48 tokens = 576 cal tokens)
    let mut cal_inps: Vec<&[usize]> = Vec::new();
    let mut pos = 0usize;
    while pos + seq_len + 1 < cal_toks.len() && cal_inps.len() < 12 {
        cal_inps.push(&cal_toks[pos..pos + seq_len]);
        pos += seq_len;
    }

    // Build held-out validation sequences
    let mut val_pairs: Vec<(&[usize], &[usize])> = Vec::new();
    pos = 0;
    while pos + seq_len + 1 < val_toks.len() {
        val_pairs.push((&val_toks[pos..pos + seq_len], &val_toks[pos + 1..pos + seq_len + 1]));
        pos += seq_len;
    }

    let cal_ref_probs: Vec<Vec<f32>> = cal_inps
        .iter()
        .map(|inp| fp32_model.forward_probs_and_hessians(inp, None))
        .collect();
    let val_ref_probs: Vec<Vec<f32>> = val_pairs
        .iter()
        .map(|(inp, _)| fp32_model.forward_probs_and_hessians(inp, None))
        .collect();

    let fp32_rep = eval_against_ref(&fp32_model, &val_pairs, &val_ref_probs);
    println!(
        "FP32 Reference -> Held-Out Val PPL: {:.3} (Loss {:.4}) across {} val chunks ({} cal tokens)",
        fp32_rep.val_ppl,
        fp32_rep.val_loss,
        val_pairs.len(),
        cal_inps.len() * seq_len
    );

    // Fold RMSNorm weights into downstream projections and verify exact functional invariance!
    let mut base_folded = fp32_model.clone_weights();
    fold_rmsnorm_inplace(&mut base_folded);
    let fold_rep = eval_against_ref(&base_folded, &val_pairs, &val_ref_probs);
    println!(
        "Exact RMSNorm-Folded FP32 check -> Val PPL: {:.3} | Val KL vs FP32: {:.2e} (must be ~0)",
        fold_rep.val_ppl, fold_rep.val_kl
    );

    // Fixed QuaRot Hadamard exact gauge + Cauchy-Schwarz exact column gauge (zero backprop!)
    let had_gauge = ExactTransformerGauge::random_hadamard(&cfg, 0xCAFE_BABE);
    let had_model = had_gauge.apply_to_model(&base_folded);
    let had_fp32_rep = eval_against_ref(&had_model, &val_pairs, &val_ref_probs);
    println!(
        "Exact Hadamard-Gauge FP32 check -> Val PPL: {:.3} | Val KL vs FP32: {:.2e} (must be ~0)",
        had_fp32_rep.val_ppl, had_fp32_rep.val_kl
    );

    let mut cs_gauge = had_gauge.clone();
    cs_gauge.apply_cauchy_schwarz_scales(&base_folded, &cal_inps, 0.5);
    let cs_model = cs_gauge.apply_to_model(&base_folded);
    let cs_fp32_rep = eval_against_ref(&cs_model, &val_pairs, &val_ref_probs);
    println!(
        "Exact Hadamard+CauchySchwarz FP32 check -> Val PPL: {:.3} | Val KL vs FP32: {:.2e} (must be ~0)",
        cs_fp32_rep.val_ppl, cs_fp32_rep.val_kl
    );

    let soft_refine_cfg = GaugeDescentConfig {
        mode: GaugeMode::Unprojected,
        init: GaugeInit::FromLdlqDirect,
        steps: 40,
        damp_ratio: 0.05,
        mu_ratio: 0.05,
        prox_lambda: 0.0,
        refine_scales_h: true,
        scale_update_every: 20,
        discrete_polish_passes: 0,
        ..Default::default()
    };

    for &k_bits in &[2u8, 3u8, 4u8] {
        // Scale Cayley angular step size inversely with lattice resolution (2^K - 1)!
        let max_odd = ((1i32 << k_bits) - 1) as f64;
        let lr_ortho_k = 0.22 * (3.0 / max_odd);
        let lr_scale_k = 0.08 * (3.0 / max_odd);

        println!("\n>>> H{k_bits}-Twist (G{group_size}-FP16, body weights quantized | Cayley lr={lr_ortho_k:.3} rad)");
        println!(
            "{:<54} | {:>8} | {:>8} | {:>8} | {:>7} | {:>6}",
            "Method", "Val PPL", "dPPL", "Val KL", "Top-1", "Time"
        );
        println!("{:-<107}", "");

        let print_rep = |name: &str, r: &EvalReport, secs: f64| {
            let dppl = r.val_ppl - fp32_rep.val_ppl;
            let sign = if dppl >= 0.0 { "+" } else { "" };
            println!(
                "{:<54} | {:>8.3} | {}{:>7.3} | {:>8.4} | {:>6.1}% | {:>5.2}s",
                name,
                r.val_ppl,
                sign,
                dppl,
                r.val_kl,
                r.top1_agree * 100.0,
                secs
            );
        };

        print_rep("0. FP32 Exact Reference", &fp32_rep, 0.0);

        // 1. Plain RTN (unrotated)
        let t0 = Instant::now();
        let m_rtn = quantize_transformer_htwist(&base_folded, &cal_inps, k_bits, group_size, false, 0, None);
        print_rep("1. H-Twist RTN (no gauge, no LDLQ)", &eval_against_ref(&m_rtn, &val_pairs, &val_ref_probs), t0.elapsed().as_secs_f64());

        // 2. Fixed Hadamard Exact Gauge (QuaRot) + RTN
        let t0 = Instant::now();
        let m_had_rtn = quantize_transformer_htwist(&had_model, &cal_inps, k_bits, group_size, false, 0, None);
        print_rep("2. QuaRot Hadamard Exact Gauge + RTN", &eval_against_ref(&m_had_rtn, &val_pairs, &val_ref_probs), t0.elapsed().as_secs_f64());

        // 3. Twindragon Baseline: RHT-64 + Block-4 LDLQ
        let t0 = Instant::now();
        let m_ldlq = quantize_transformer_htwist(&base_folded, &cal_inps, k_bits, group_size, true, 64, None);
        print_rep("3. Twindragon RHT-64 + Block-4 LDLQ (baseline)", &eval_against_ref(&m_ldlq, &val_pairs, &val_ref_probs), t0.elapsed().as_secs_f64());

        // 4. Twindragon RHT-64 + Block-4 LDLQ + Soft H-Twist Refiner (damped + joint H-scales)
        let t0 = Instant::now();
        let m_ldlq_soft = quantize_transformer_htwist(&base_folded, &cal_inps, k_bits, group_size, true, 64, Some(&soft_refine_cfg));
        print_rep("4. Twindragon RHT-64 + LDLQ + Soft H-Twist Refiner", &eval_against_ref(&m_ldlq_soft, &val_pairs, &val_ref_probs), t0.elapsed().as_secs_f64());

        // 5. Fast Exact Cauchy-Schwarz + Hadamard Gauge + LDLQ + Soft Refiner (0 backprop, 0 RHT!)
        let t0 = Instant::now();
        let m_cs_full = quantize_transformer_htwist(&cs_model, &cal_inps, k_bits, group_size, true, 0, Some(&soft_refine_cfg));
        print_rep("5. Fast Exact Had+CS Gauge + LDLQ + Soft (0 RHT)", &eval_against_ref(&m_cs_full, &val_pairs, &val_ref_probs), t0.elapsed().as_secs_f64());

        // 6. Learned Exact Gauge Descent (Soft VJP, bitwidth-scaled Cayley LR, warm from Had+CS)
        let t0 = Instant::now();
        let g_soft = optimize_exact_gauge(
            &base_folded,
            cs_gauge.clone(),
            &cal_inps,
            &cal_ref_probs,
            k_bits,
            group_size,
            gauge_steps,
            lr_ortho_k,
            lr_scale_k,
            true,
        );
        let t_gsoft = t0.elapsed().as_secs_f64();
        let g_soft_model = g_soft.apply_to_model(&base_folded);
        let g_soft_fp32 = eval_against_ref(&g_soft_model, &val_pairs, &val_ref_probs);
        assert!(g_soft_fp32.val_kl < 1e-4, "Exact gauge drifted! KL={}", g_soft_fp32.val_kl);

        let m_gsoft_rtn = quantize_transformer_htwist(&g_soft_model, &cal_inps, k_bits, group_size, false, 0, None);
        print_rep("6. Learned Exact Gauge (Soft VJP) + RTN (0 RHT)", &eval_against_ref(&m_gsoft_rtn, &val_pairs, &val_ref_probs), t_gsoft);

        let t1 = Instant::now();
        let m_gsoft_ldlq = quantize_transformer_htwist(&g_soft_model, &cal_inps, k_bits, group_size, true, 0, None);
        print_rep("7. Learned Exact Gauge (Soft VJP) + LDLQ (0 RHT)", &eval_against_ref(&m_gsoft_ldlq, &val_pairs, &val_ref_probs), t_gsoft + t1.elapsed().as_secs_f64());

        let t2 = Instant::now();
        let m_full = quantize_transformer_htwist(&g_soft_model, &cal_inps, k_bits, group_size, true, 0, Some(&soft_refine_cfg));
        print_rep("8. Learned Exact Gauge + LDLQ + Soft Ref (0 RHT)", &eval_against_ref(&m_full, &val_pairs, &val_ref_probs), t_gsoft + t2.elapsed().as_secs_f64());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_exact_gauge_invariance_and_cayley_orthogonality() {
        let cfg = TransformerConfig {
            vocab_size: 20,
            d_model: 16,
            n_heads: 2,
            n_layers: 2,
            d_ff: 32,
            max_seq_len: 12,
            mode: LinearMode::Fp32,
            block_density: 1.0,
        };
        let mut model = TransformerModel::new(cfg.clone(), OptimKind::AdamW, 42);
        // Set non-trivial RMSNorm weights to verify folding too
        for blk in &mut model.blocks {
            for (i, v) in blk.rms_att.iter_mut().enumerate() {
                *v = 0.7 + 0.05 * (i as f32);
            }
            for (i, v) in blk.rms_ffn.iter_mut().enumerate() {
                *v = 1.2 - 0.03 * (i as f32);
            }
        }
        for (i, v) in model.rms_final.iter_mut().enumerate() {
            *v = 0.9 + 0.02 * (i as f32);
        }

        let tokens = [1usize, 4, 9, 2, 15, 7, 3];
        let p_orig = model.forward_probs_and_hessians(&tokens, None);

        fold_rmsnorm_inplace(&mut model);
        let p_fold = model.forward_probs_and_hessians(&tokens, None);
        let max_fold_diff = p_orig
            .iter()
            .zip(p_fold.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_fold_diff < 1e-5, "RMSNorm folding broke invariance: {max_fold_diff}");

        // Apply non-trivial random Hadamard + Cayley rotation + random diagonal scalings
        let mut gauge = ExactTransformerGauge::random_hadamard(&cfg, 999);
        let mut rng = SplitMix64::new(12345);
        let mut g_q = vec![0.0; 16 * 16];
        for v in &mut g_q {
            *v = rng.next_f32_normal() as f64;
        }
        let mut mom = vec![0.0; 16 * 16];
        cayley_step_ortho(&mut gauge.q_res, &g_q, &mut mom, 16, 0.5, 0.0);

        // Verify Q^T Q == I to 1e-13
        let qtq = matmul_nt(&gauge.q_res, &gauge.q_res, 16, 16, 16);
        for i in 0..16 {
            for j in 0..16 {
                let tgt = if i == j { 1.0 } else { 0.0 };
                assert!(
                    (qtq[i * 16 + j] - tgt).abs() < 1e-12,
                    "Cayley lost orthogonality at ({i},{j}): {}",
                    qtq[i * 16 + j]
                );
            }
        }

        for l in 0..2 {
            for v in &mut gauge.u_vo[l] {
                *v = (rng.next_f32_normal() as f64) * 0.4;
            }
            for v in &mut gauge.u_ffn[l] {
                *v = (rng.next_f32_normal() as f64) * 0.5;
            }
        }

        let transformed = gauge.apply_to_model(&model);
        let p_trans = transformed.forward_probs_and_hessians(&tokens, None);
        let max_g_diff = p_orig
            .iter()
            .zip(p_trans.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_g_diff < 1e-5,
            "ExactTransformerGauge broke functional invariance: max_diff={max_g_diff}"
        );
    }
}

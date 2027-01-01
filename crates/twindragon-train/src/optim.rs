// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! CPU-First Memory-Efficient Optimizers (`AdamW`, `Lion`, and `Muon` Newton–Schulz).
//!
//! Designed to reduce memory traffic and maximize token-efficiency on CPU / non-GPU hardware:
//! - `AdamW`: reference adaptive baseline (8 bytes/param optimizer state).
//! - `Lion`: Evolved Sign Momentum (4 bytes/param state, zero `sqrt`, strong STE/QAT stability).
//! - `Muon`: Newton–Schulz orthogonalized momentum for 2D weight matrices (4 bytes/param state
//!   for 2D projections + AdamW for 1D embeddings/norms; higher step-efficiency per token!).

/// Optimizer kind for apples-to-apples CPU pretraining experiments.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum OptimKind {
    AdamW,
    Lion,
    Muon,
}

/// Per-tensor optimizer state.
#[derive(Clone)]
pub struct ParamState {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    /// Optional 2D shape `(rows, cols)` enabling Newton–Schulz orthogonalization in `Muon`.
    pub matrix_shape: Option<(usize, usize)>,
}

impl ParamState {
    pub fn new(len: usize, kind: OptimKind, matrix_shape: Option<(usize, usize)>) -> Self {
        let need_v = match kind {
            OptimKind::AdamW => true,
            OptimKind::Lion => false,
            OptimKind::Muon => matrix_shape.is_none(), // 1D / embedding params use AdamW
        };
        Self {
            m: vec![0.0f32; len],
            v: if need_v { vec![0.0f32; len] } else { Vec::new() },
            matrix_shape,
        }
    }

    pub fn state_bytes(&self) -> usize {
        (self.m.len() + self.v.len()) * std::mem::size_of::<f32>()
    }
}

/// Cosine learning rate schedule with linear warmup.
#[inline]
pub fn cosine_lr(step: usize, total_steps: usize, warmup_steps: usize, max_lr: f32, min_lr: f32) -> f32 {
    if step < warmup_steps {
        return max_lr * ((step + 1) as f32) / (warmup_steps.max(1) as f32);
    }
    let progress = ((step - warmup_steps) as f32) / ((total_steps - warmup_steps).max(1) as f32);
    let p = progress.clamp(0.0, 1.0);
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f32::consts::PI * p).cos())
}

/// 3-step quintic Newton–Schulz orthogonalization of an `r × c` matrix `G` in-place
/// (Jordan / Muon coefficients `a = 3.4445, b = -4.7750, c = 2.0315`), converging singular values
/// near `1.0` with pure matrix multiplies and zero SVD!
pub fn newton_schulz_ortho(g: &mut [f32], rows: usize, cols: usize, steps: usize) {
    assert_eq!(g.len(), rows * cols);
    let mut norm_sq = 0.0f64;
    for &v in g.iter() {
        norm_sq += (v as f64) * (v as f64);
    }
    let inv_norm = 1.0 / (norm_sq.sqrt() as f32 + 1e-7);
    for v in g.iter_mut() {
        *v *= inv_norm;
    }

    // Work on the smaller Gram dimension (`min(rows, cols)`) for O(min(r,c)^2 * max(r,c)) cost!
    let transpose = rows > cols;
    let (m, n) = if transpose { (cols, rows) } else { (rows, cols) };
    let mut x = vec![0.0f32; m * n];
    if transpose {
        for r in 0..rows {
            for c in 0..cols {
                x[c * rows + r] = g[r * cols + c];
            }
        }
    } else {
        x.copy_from_slice(g);
    }

    let mut a_mat = vec![0.0f32; m * m];
    let mut a2 = vec![0.0f32; m * m];
    let mut b_mat = vec![0.0f32; m * m];
    let mut x_next = vec![0.0f32; m * n];

    const CA: f32 = 3.4445;
    const CB: f32 = -4.7750;
    const CC: f32 = 2.0315;

    for _ in 0..steps {
        // A = X * X^T  (m x m symmetric)
        for i in 0..m {
            let xi = &x[i * n..(i + 1) * n];
            for j in i..m {
                let xj = &x[j * n..(j + 1) * n];
                let mut s = 0.0f32;
                for k in 0..n {
                    s += xi[k] * xj[k];
                }
                a_mat[i * m + j] = s;
                a_mat[j * m + i] = s;
            }
        }
        // A2 = A * A  (m x m)
        for i in 0..m {
            for j in 0..m {
                let mut s = 0.0f32;
                for k in 0..m {
                    s += a_mat[i * m + k] * a_mat[k * m + j];
                }
                a2[i * m + j] = s;
            }
        }
        // B = CB * A + CC * A2
        for i in 0..(m * m) {
            b_mat[i] = CB * a_mat[i] + CC * a2[i];
        }
        // X_next = CA * X + B * X
        for i in 0..m {
            for j in 0..n {
                let mut s = CA * x[i * n + j];
                for k in 0..m {
                    s += b_mat[i * m + k] * x[k * n + j];
                }
                x_next[i * n + j] = s;
            }
        }
        std::mem::swap(&mut x, &mut x_next);
    }

    if transpose {
        for r in 0..rows {
            for c in 0..cols {
                g[r * cols + c] = x[c * rows + r];
            }
        }
    } else {
        g.copy_from_slice(&x);
    }
}

/// Apply one optimizer step to a parameter slice `param` using gradient `grad`.
pub fn optim_step(
    kind: OptimKind,
    param: &mut [f32],
    grad: &[f32],
    state: &mut ParamState,
    step_1based: usize,
    lr: f32,
    weight_decay: f32,
    grad_scale: f32,
) {
    assert_eq!(param.len(), grad.len());
    assert_eq!(param.len(), state.m.len());

    match kind {
        OptimKind::AdamW => {
            let beta1 = 0.9f32;
            let beta2 = 0.95f32;
            let eps = 1e-8f32;
            let bc1 = 1.0 - beta1.powi(step_1based as i32);
            let bc2 = 1.0 - beta2.powi(step_1based as i32);
            let step_lr = lr / bc1;
            let inv_bc2 = 1.0 / bc2;
            let wd = 1.0 - lr * weight_decay;

            for i in 0..param.len() {
                let g = grad[i] * grad_scale;
                state.m[i] = beta1 * state.m[i] + (1.0 - beta1) * g;
                state.v[i] = beta2 * state.v[i] + (1.0 - beta2) * g * g;
                let denom = (state.v[i] * inv_bc2).sqrt() + eps;
                param[i] = param[i] * wd - step_lr * (state.m[i] / denom);
            }
        }
        OptimKind::Lion => {
            // Lion uses ~3x smaller LR than AdamW and decoupled weight decay
            let lion_lr = lr * 0.3;
            let beta1 = 0.9f32;
            let beta2 = 0.99f32;
            let wd = 1.0 - lion_lr * (weight_decay * 3.0);

            for i in 0..param.len() {
                let g = grad[i] * grad_scale;
                let interp = beta1 * state.m[i] + (1.0 - beta1) * g;
                let update = if interp > 0.0 {
                    1.0
                } else if interp < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                param[i] = param[i] * wd - lion_lr * update;
                state.m[i] = beta2 * state.m[i] + (1.0 - beta2) * g;
            }
        }
        OptimKind::Muon => {
            if let Some((rows, cols)) = state.matrix_shape {
                // Nesterov momentum + Newton–Schulz orthogonalization on 2D matrices
                let beta = 0.95f32;
                let mut ortho = vec![0.0f32; param.len()];
                for i in 0..param.len() {
                    let g = grad[i] * grad_scale;
                    state.m[i] = beta * state.m[i] + g;
                    ortho[i] = g + beta * state.m[i];
                }
                newton_schulz_ortho(&mut ortho, rows, cols, 3);
                // RMS-matched Muon step scaling: lr * 2.5 * sqrt(max(1, rows / cols))
                let shape_scale = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
                let muon_lr = lr * 2.5 * shape_scale;
                let wd = 1.0 - lr * weight_decay;
                for i in 0..param.len() {
                    param[i] = param[i] * wd - muon_lr * ortho[i];
                }
            } else {
                // 1D norms & embeddings use AdamW
                optim_step(OptimKind::AdamW, param, grad, state, step_1based, lr, weight_decay, grad_scale);
            }
        }
    }
}

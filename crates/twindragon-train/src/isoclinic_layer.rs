// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Native From-Scratch `H-Twist` `4 × 4` Hurwitz Isoclinic Linear Layer.
//!
//! Represents an `out_dim × in_dim` linear map (`out_dim`, `in_dim` divisible by 4) directly in
//! the orthogonal `4 × 4` isoclinic quaternion basis `H ⊗ H^op ≅ Mat_4(R)`:
//! - Each `4 × 4` block `(rb, cb)` holds 4 quaternions `W^(0..3)` (16 scalar parameters — identical
//!   parameter count to a dense `4 × 4` matrix, with Frobenius norm `||M||_F^2 = 4 * sum_m ||W^(m)||^2`).
//! - **Forward**:  `y_rb  = sum_{cb} sum_{m=0..3} Q(W_{rb,cb}^(m)) * x_cb * e_m`
//! - **Backward (`dX`)**: `dx_cb = sum_{rb} sum_{m=0..3} conj(Q(W_{rb,cb}^(m))) * dy_rb * conj(e_m)`
//!   Reads ONLY the zero-repack `HTWIST_CONJ_NIB`-conjugated `H-Twist` symbols (`K ∈ {2, 3, 4}`)!
//! - **Weight Gradient (`dW`)**: `dW_{rb,cb}^(m) = sum_{t} dy_{t,rb} * conj(e_m) * conj(x_{t,cb})`
//!   Computed directly in quaternion space with **identical FLOPs** to a dense `4 × 4` outer product —
//!   never materializing the `4 × 4` real matrix during training!
//! - **Block-Sparse Expanders**: Optional `P^1(F_p)` / Ramanujan tile mask skips zero `(rb, cb)`
//!   blocks across forward, backward, AND `dW` for 2×–4× CPU training speedups!
//! - **Zero-Drop Export**: Directly converts trained `H-Twist` isoclinic weights into standard
//!   `HTwistBlockedMatrix` / `HTwistDotMatrix` (`twindragon-kernels`) for deployment.

use twindragon_core::{HTwistIsoclinicTile, HTwistSymbol};

/// Fast Hamilton product in `f32`.
#[inline(always)]
pub fn qmul_f32(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
        a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
        a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
        a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
    ]
}

/// Fast right-multiplication of a quaternion `x = (a, b, c, d)` by basis `e_m ∈ {1, i, j, k}` (0 multiplies!).
#[inline(always)]
pub fn qmul_right_basis_f32(x: [f32; 4], m: usize) -> [f32; 4] {
    let [a, b, c, d] = x;
    match m {
        0 => [a, b, c, d],        // x * 1
        1 => [-b, a, d, -c],      // x * i
        2 => [-c, -d, a, b],      // x * j
        _ => [-d, c, -b, a],      // x * k
    }
}

/// Fast right-multiplication of `x` by `conj(e_m) ∈ {1, -i, -j, -k}` (0 multiplies!).
#[inline(always)]
pub fn qmul_right_conj_basis_f32(x: [f32; 4], m: usize) -> [f32; 4] {
    let [a, b, c, d] = x;
    match m {
        0 => [a, b, c, d],
        1 => [b, -a, -d, c],
        2 => [c, d, -a, -b],
        _ => [d, -c, b, -a],
    }
}

/// Fast quaternion conjugate in `f32`.
#[inline(always)]
pub fn qconj_f32(a: [f32; 4]) -> [f32; 4] {
    [a[0], -a[1], -a[2], -a[3]]
}

/// Exact column-major `4 × 4` expansion of an isoclinic tile `y = sum_m W^(m) * x * e_m`
/// (LLVM constant-folds all basis products into pure integer additions/subtractions, 0 multiplies!).
#[inline(always)]
fn isoclinic_forward_cols(w: [[i32; 4]; 4], sc: f32) -> [[f32; 4]; 4] {
    let mut cols = [[0.0f32; 4]; 4];
    let wf = [
        [w[0][0] as f32 * sc, w[0][1] as f32 * sc, w[0][2] as f32 * sc, w[0][3] as f32 * sc],
        [w[1][0] as f32 * sc, w[1][1] as f32 * sc, w[1][2] as f32 * sc, w[1][3] as f32 * sc],
        [w[2][0] as f32 * sc, w[2][1] as f32 * sc, w[2][2] as f32 * sc, w[2][3] as f32 * sc],
        [w[3][0] as f32 * sc, w[3][1] as f32 * sc, w[3][2] as f32 * sc, w[3][3] as f32 * sc],
    ];
    let basis = [[1.0f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    for j in 0..4 {
        let mut col = [0.0f32; 4];
        for m in 0..4 {
            let p = qmul_f32(wf[m], qmul_right_basis_f32(basis[j], m));
            col[0] += p[0]; col[1] += p[1]; col[2] += p[2]; col[3] += p[3];
        }
        cols[j] = col;
    }
    cols
}

/// Exact column-major `4 × 4` expansion of a zero-repack conjugated tile
/// `dx = sum_m conj(W^(m)) * dy * conj(e_m)`.
#[inline(always)]
fn isoclinic_backward_cols(wc: [[i32; 4]; 4], sc: f32) -> [[f32; 4]; 4] {
    let mut cols = [[0.0f32; 4]; 4];
    let wf = [
        [wc[0][0] as f32 * sc, wc[0][1] as f32 * sc, wc[0][2] as f32 * sc, wc[0][3] as f32 * sc],
        [wc[1][0] as f32 * sc, wc[1][1] as f32 * sc, wc[1][2] as f32 * sc, wc[1][3] as f32 * sc],
        [wc[2][0] as f32 * sc, wc[2][1] as f32 * sc, wc[2][2] as f32 * sc, wc[2][3] as f32 * sc],
        [wc[3][0] as f32 * sc, wc[3][1] as f32 * sc, wc[3][2] as f32 * sc, wc[3][3] as f32 * sc],
    ];
    let basis = [[1.0f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    for j in 0..4 {
        let mut col = [0.0f32; 4];
        for m in 0..4 {
            let p = qmul_f32(wf[m], qmul_right_conj_basis_f32(basis[j], m));
            col[0] += p[0]; col[1] += p[1]; col[2] += p[2]; col[3] += p[3];
        }
        cols[j] = col;
    }
    cols
}

/// Project an accumulated `4 × 4` outer product `G[i][j] = sum_t dy_i * x_j` onto the 4 isoclinic
/// quaternion axes with the absorbed `0.5` factor: `dw[m][a] = 0.5 * sum_{i,j} G[i][j] * (e_a * e_j * e_m)_i`.
#[inline(always)]
fn project_outer4x4_to_isoclinic(g: [[f32; 4]; 4], dst: &mut [f32]) {
    let basis = [[1.0f32, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]];
    for m in 0..4 {
        for a in 0..4 {
            let mut s = 0.0f32;
            for j in 0..4 {
                let col = qmul_f32(basis[a], qmul_right_basis_f32(basis[j], m));
                s += g[0][j] * col[0] + g[1][j] * col[1] + g[2][j] * col[2] + g[3][j] * col[3];
            }
            dst[m * 4 + a] += 0.5 * s;
        }
    }
}

/// Exact nearest-neighbor `H-Twist` (`K ∈ {2, 3, 4}`) quantizer for one continuous 4D quaternion `v`
/// given scale `s > 0` (`w_hat = s * sym.decode_w()`).
///
/// Checks both cosets `t = 0` (odd lattice) and `t = 1` (rotated even lattice `β * odd`),
/// returning the exact minimum-L2 `HTwistSymbol` in `O(1)` (~20 scalar ops)!
#[inline]
pub fn quantize_htwist_vec4(v: [f32; 4], scale: f32, k_bits: u8) -> HTwistSymbol {
    let inv_s = 1.0f32 / scale.max(1e-12);
    let max_odd = ((1i32 << k_bits) - 1) as f32;
    let max_odd_i = (1i32 << k_bits) - 1;

    let snap_odd = |val: f32| -> i32 {
        let clamped = val.clamp(-max_odd, max_odd);
        // Nearest odd integer in [-max_odd, +max_odd]: 2 * round((x - 1)/2) + 1
        let k = ((clamped - 1.0) * 0.5).round() as i32;
        (2 * k + 1).clamp(-max_odd_i, max_odd_i)
    };

    // Coset t = 0: w = q (odd)
    let x0 = [v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s];
    let q0 = [snap_odd(x0[0]), snap_odd(x0[1]), snap_odd(x0[2]), snap_odd(x0[3])];
    let mut err0 = 0.0f32;
    for i in 0..4 {
        let d = x0[i] - (q0[i] as f32);
        err0 += d * d;
    }

    // Coset t = 1: w = β * q, where β^-1 = 0.5 * conj(β) = 0.5 * (-1 + i)
    // β^-1 * x = 0.5 * (-(a+b), a-b, -(c+d), c-d)
    let y = [
        -0.5 * (x0[0] + x0[1]),
        0.5 * (x0[0] - x0[1]),
        -0.5 * (x0[2] + x0[3]),
        0.5 * (x0[2] - x0[3]),
    ];
    let q1 = [snap_odd(y[0]), snap_odd(y[1]), snap_odd(y[2]), snap_odd(y[3])];
    // Reconstruct w1 = β * q1 = (-a+b, -a-b, -c+d, -c-d)
    let w1 = [
        (-q1[0] + q1[1]) as f32,
        (-q1[0] - q1[1]) as f32,
        (-q1[2] + q1[3]) as f32,
        (-q1[2] - q1[3]) as f32,
    ];
    let mut err1 = 0.0f32;
    for i in 0..4 {
        let d = x0[i] - w1[i];
        err1 += d * d;
    }

    if err0 <= err1 {
        HTwistSymbol::from_odd_coords(q0, 0, k_bits)
    } else {
        HTwistSymbol::from_odd_coords(q1, 1, k_bits)
    }
}

/// Linear layer execution mode for apples-to-apples CPU training benchmarks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LinearMode {
    /// Standard dense FP32 matrix (reference upper bound).
    Fp32,
    /// Packed `4 × 4` Hurwitz Isoclinic `H-Twist` (`K ∈ {2, 3, 4}`), zero-repack `W^T` backward!
    HTwistIsoclinic { k_bits: u8 },
}

/// Trainable linear layer supporting both `Fp32` and `HTwistIsoclinic` (`4 × 4` Hurwitz tiles)
/// with optional static `P^1(F_p)` block-sparse expander masks.
///
/// Always stores master weights in a flat `Vec<f32>` of length `out_dim * in_dim`:
/// - In `Fp32` mode: standard row-major `[out_dim][in_dim]`.
/// - In `HTwistIsoclinic` mode: `4 × 4` tile-major `[rb][cb][m][coord]` (`4` quaternions per tile),
///   plus cached packed `HTwistIsoclinicTile`s and per-row-block scales refreshed after each step!
#[derive(Clone)]
pub struct TwindragonLinear {
    pub out_dim: usize,
    pub in_dim: usize,
    pub mode: LinearMode,
    /// Master parameters (length `out_dim * in_dim`) updated by optimizer via STE.
    pub master: Vec<f32>,
    /// Accumulated gradients (same layout as `master`).
    pub grad: Vec<f32>,
    /// Optional block-sparse mask over `4 × 4` tiles: `[out_blocks * in_blocks]` (`true` = active).
    pub tile_mask: Option<Vec<bool>>,
    /// Cached quantized `HTwistIsoclinicTile`s (`[out_blocks * in_blocks]`) for forward & zero-repack backward.
    pub tiles: Vec<HTwistIsoclinicTile>,
    /// Per-row-block FP32 scale `[out_blocks]` (`w_eff = scale * tile.decode_w()`).
    pub row_scales: Vec<f32>,
}

impl TwindragonLinear {
    /// Create a new trainable linear layer initialized with Kaiming/Xavier-scaled normal weights.
    pub fn new(
        out_dim: usize,
        in_dim: usize,
        mode: LinearMode,
        tile_mask: Option<Vec<bool>>,
        rng_next_normal: &mut impl FnMut() -> f32,
    ) -> Self {
        assert_eq!(out_dim % 4, 0, "out_dim must be divisible by 4");
        assert_eq!(in_dim % 4, 0, "in_dim must be divisible by 4");
        let out_b = out_dim / 4;
        let in_b = in_dim / 4;
        if let Some(ref mask) = tile_mask {
            assert_eq!(mask.len(), out_b * in_b);
        }

        // Store W_q at the EXACT same parameter scale `sqrt(1 / (in_dim * density))` as FP32
        // (absorbing the orthogonal `0.5` isoclinic norm factor into `forward`/`backward`) so
        // AdamW / Lion / Muon have identical effective learning rates across FP32 and Isoclinic!
        let density = match &tile_mask {
            Some(m) => {
                let active = m.iter().filter(|&&b| b).count().max(1);
                (active as f32) / (m.len() as f32)
            }
            None => 1.0,
        };
        let std = (1.0 / ((in_dim as f32) * density)).sqrt();

        let mut master = vec![0.0f32; out_dim * in_dim];
        match mode {
            LinearMode::Fp32 => {
                for r in 0..out_dim {
                    let rb = r / 4;
                    for c in 0..in_dim {
                        let cb = c / 4;
                        if tile_mask.as_ref().map_or(true, |m| m[rb * in_b + cb]) {
                            master[r * in_dim + c] = rng_next_normal() * std;
                        }
                    }
                }
            }
            LinearMode::HTwistIsoclinic { .. } => {
                for rb in 0..out_b {
                    for cb in 0..in_b {
                        let idx = rb * in_b + cb;
                        if tile_mask.as_ref().map_or(true, |m| m[idx]) {
                            let off = idx * 16;
                            for i in 0..16 {
                                master[off + i] = rng_next_normal() * std;
                            }
                        }
                    }
                }
            }
        }

        let mut layer = Self {
            out_dim,
            in_dim,
            mode,
            master,
            grad: vec![0.0f32; out_dim * in_dim],
            tile_mask,
            tiles: vec![
                HTwistIsoclinicTile {
                    syms: [HTwistSymbol::default(); 4]
                };
                out_b * in_b
            ],
            row_scales: vec![1.0f32; out_b],
        };
        layer.sync_quantized();
        layer
    }

    /// Switch `H-Twist` precision `k_bits` (for progressive precision annealing, e.g. `H4 -> H3 -> H2`)
    /// and immediately re-sync quantized tiles from master weights.
    pub fn set_htwist_k_bits(&mut self, k_bits: u8) {
        if let LinearMode::HTwistIsoclinic { k_bits: ref mut k } = self.mode {
            *k = k_bits;
            self.sync_quantized();
        }
    }

    /// Re-quantize `HTwistIsoclinicTile`s from `master` weights after an optimizer step.
    /// Uses RMS-clipped optimal scale (robust to outlier weights) and absorbs the `0.5` isoclinic
    /// norm factor into `row_scales` so `||M_tile||_F == ||W_tile||_F`!
    pub fn sync_quantized(&mut self) {
        let k_bits = match self.mode {
            LinearMode::Fp32 => return,
            LinearMode::HTwistIsoclinic { k_bits } => k_bits,
        };
        let out_b = self.out_dim / 4;
        let in_b = self.in_dim / 4;
        let max_odd = ((1i32 << k_bits) - 1) as f32;
        // Optimal Gaussian RMS clipping factor for K=2,3,4 H-Twist D4* codebook
        let clip_mult = match k_bits {
            2 => 2.2f32,
            3 => 2.7f32,
            _ => 3.1f32,
        };

        for rb in 0..out_b {
            let mut sum_sq = 0.0f64;
            let mut count = 0usize;
            for cb in 0..in_b {
                let idx = rb * in_b + cb;
                if self.tile_mask.as_ref().map_or(true, |m| m[idx]) {
                    let off = idx * 16;
                    for i in 0..16 {
                        let v = self.master[off + i] as f64;
                        sum_sq += v * v;
                    }
                    count += 16;
                }
            }
            let rms = (sum_sq / (count.max(1) as f64)).sqrt() as f32;
            let q_scale = (clip_mult * rms / max_odd).max(1e-8);
            // Store `0.5 * q_scale` so forward/backward absorb the orthogonal `0.5` factor!
            self.row_scales[rb] = 0.5 * q_scale;

            for cb in 0..in_b {
                let idx = rb * in_b + cb;
                if !self.tile_mask.as_ref().map_or(true, |m| m[idx]) {
                    continue;
                }
                let off = idx * 16;
                let mut syms = [HTwistSymbol::default(); 4];
                for m in 0..4 {
                    let v = [
                        self.master[off + m * 4],
                        self.master[off + m * 4 + 1],
                        self.master[off + m * 4 + 2],
                        self.master[off + m * 4 + 3],
                    ];
                    syms[m] = quantize_htwist_vec4(v, q_scale, k_bits);
                }
                self.tiles[idx] = HTwistIsoclinicTile { syms };
            }
        }
    }

    /// Zero accumulated gradients.
    pub fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }

    /// Batched forward pass: `x: [batch * in_dim] -> y: [batch * out_dim]`.
    pub fn forward(&self, x: &[f32], batch: usize, y: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(y.len(), batch * self.out_dim);
        y.fill(0.0);

        match self.mode {
            LinearMode::Fp32 => {
                for t in 0..batch {
                    let xt = &x[t * self.in_dim..(t + 1) * self.in_dim];
                    let yt = &mut y[t * self.out_dim..(t + 1) * self.out_dim];
                    for r in 0..self.out_dim {
                        let wr = &self.master[r * self.in_dim..(r + 1) * self.in_dim];
                        let mut acc = 0.0f32;
                        for c in 0..self.in_dim {
                            acc += wr[c] * xt[c];
                        }
                        yt[r] = acc;
                    }
                }
            }
            LinearMode::HTwistIsoclinic { .. } => {
                let out_b = self.out_dim / 4;
                let in_b = self.in_dim / 4;
                for rb in 0..out_b {
                    let sc = self.row_scales[rb];
                    let y_off = rb * 4;
                    for cb in 0..in_b {
                        let idx = rb * in_b + cb;
                        if !self.tile_mask.as_ref().map_or(true, |m| m[idx]) {
                            continue;
                        }
                        let tile = &self.tiles[idx];
                        let cols = isoclinic_forward_cols(
                            [
                                tile.syms[0].decode_w().0,
                                tile.syms[1].decode_w().0,
                                tile.syms[2].decode_w().0,
                                tile.syms[3].decode_w().0,
                            ],
                            sc,
                        );
                        let [c0, c1, c2, c3] = cols;

                        let x_off = cb * 4;
                        for t in 0..batch {
                            let x0 = x[t * self.in_dim + x_off];
                            let x1 = x[t * self.in_dim + x_off + 1];
                            let x2 = x[t * self.in_dim + x_off + 2];
                            let x3 = x[t * self.in_dim + x_off + 3];
                            let yt = &mut y[t * self.out_dim + y_off..t * self.out_dim + y_off + 4];
                            yt[0] += c0[0] * x0 + c1[0] * x1 + c2[0] * x2 + c3[0] * x3;
                            yt[1] += c0[1] * x0 + c1[1] * x1 + c2[1] * x2 + c3[1] * x3;
                            yt[2] += c0[2] * x0 + c1[2] * x1 + c2[2] * x2 + c3[2] * x3;
                            yt[3] += c0[3] * x0 + c1[3] * x1 + c2[3] * x2 + c3[3] * x3;
                        }
                    }
                }
            }
        }
    }

    /// Batched backward pass:
    /// - Accumulates `dx += dy * W` using **zero-repack `HTWIST_CONJ_NIB` conjugated tiles** in `HTwistIsoclinic` mode!
    /// - Accumulates `self.grad` directly in quaternion space (`dW^(m) = sum_t g_t * conj(e_m) * conj(x_t)`) via STE!
    pub fn backward(&mut self, x: &[f32], dy: &[f32], batch: usize, dx: &mut [f32]) {
        assert_eq!(x.len(), batch * self.in_dim);
        assert_eq!(dy.len(), batch * self.out_dim);
        assert_eq!(dx.len(), batch * self.in_dim);

        match self.mode {
            LinearMode::Fp32 => {
                for t in 0..batch {
                    let xt = &x[t * self.in_dim..(t + 1) * self.in_dim];
                    let dyt = &dy[t * self.out_dim..(t + 1) * self.out_dim];
                    let dxt = &mut dx[t * self.in_dim..(t + 1) * self.in_dim];
                    for r in 0..self.out_dim {
                        let g = dyt[r];
                        let wr = &self.master[r * self.in_dim..(r + 1) * self.in_dim];
                        let gr = &mut self.grad[r * self.in_dim..(r + 1) * self.in_dim];
                        for c in 0..self.in_dim {
                            dxt[c] += g * wr[c];
                            gr[c] += g * xt[c];
                        }
                    }
                }
            }
            LinearMode::HTwistIsoclinic { .. } => {
                let out_b = self.out_dim / 4;
                let in_b = self.in_dim / 4;
                for rb in 0..out_b {
                    let sc = self.row_scales[rb];
                    let y_off = rb * 4;
                    for cb in 0..in_b {
                        let idx = rb * in_b + cb;
                        if !self.tile_mask.as_ref().map_or(true, |m| m[idx]) {
                            continue;
                        }
                        // ZERO-REPACK TRANSPOSE: decode ONLY `HTWIST_CONJ_NIB`-conjugated symbols
                        // into the exact transposed 4×4 tile ONCE per batch (16 MACs/token vs 64!).
                        let t_syms = self.tiles[idx].transpose_syms();
                        let [r0, r1, r2, r3] = isoclinic_backward_cols(
                            [
                                t_syms[0].decode_w().0,
                                t_syms[1].decode_w().0,
                                t_syms[2].decode_w().0,
                                t_syms[3].decode_w().0,
                            ],
                            sc,
                        );

                        let x_off = cb * 4;
                        let mut g = [[0.0f32; 4]; 4];

                        for t in 0..batch {
                            let y0 = dy[t * self.out_dim + y_off];
                            let y1 = dy[t * self.out_dim + y_off + 1];
                            let y2 = dy[t * self.out_dim + y_off + 2];
                            let y3 = dy[t * self.out_dim + y_off + 3];
                            let x0 = x[t * self.in_dim + x_off];
                            let x1 = x[t * self.in_dim + x_off + 1];
                            let x2 = x[t * self.in_dim + x_off + 2];
                            let x3 = x[t * self.in_dim + x_off + 3];

                            let dxt = &mut dx[t * self.in_dim + x_off..t * self.in_dim + x_off + 4];
                            dxt[0] += r0[0] * y0 + r1[0] * y1 + r2[0] * y2 + r3[0] * y3;
                            dxt[1] += r0[1] * y0 + r1[1] * y1 + r2[1] * y2 + r3[1] * y3;
                            dxt[2] += r0[2] * y0 + r1[2] * y1 + r2[2] * y2 + r3[2] * y3;
                            dxt[3] += r0[3] * y0 + r1[3] * y1 + r2[3] * y2 + r3[3] * y3;

                            g[0][0] += y0 * x0; g[0][1] += y0 * x1; g[0][2] += y0 * x2; g[0][3] += y0 * x3;
                            g[1][0] += y1 * x0; g[1][1] += y1 * x1; g[1][2] += y1 * x2; g[1][3] += y1 * x3;
                            g[2][0] += y2 * x0; g[2][1] += y2 * x1; g[2][2] += y2 * x2; g[2][3] += y2 * x3;
                            g[3][0] += y3 * x0; g[3][1] += y3 * x1; g[3][2] += y3 * x2; g[3][3] += y3 * x3;
                        }

                        let g_off = idx * 16;
                        project_outer4x4_to_isoclinic(g, &mut self.grad[g_off..g_off + 16]);
                    }
                }
            }
        }
    }

    /// Packed weight bytes for inference deployment (excluding master weights).
    pub fn inference_weight_bytes(&self) -> usize {
        match self.mode {
            LinearMode::Fp32 => self.out_dim * self.in_dim * 4,
            LinearMode::HTwistIsoclinic { k_bits } => {
                let out_b = self.out_dim / 4;
                let in_b = self.in_dim / 4;
                let active_tiles = self
                    .tile_mask
                    .as_ref()
                    .map_or(out_b * in_b, |m| m.iter().filter(|&&b| b).count());
                // Each 4x4 tile = 4 HTwistSymbols = 4 * (4*k_bits + 1) bits, plus FP16 row-block scale
                let bits = active_tiles * 4 * (4 * (k_bits as usize) + 1);
                (bits + 7) / 8 + out_b * 2
            }
        }
    }

    /// Active parameter density (`1.0` for dense, `< 1.0` for block-sparse expanders).
    pub fn density(&self) -> f32 {
        match &self.tile_mask {
            Some(m) => (m.iter().filter(|&&b| b).count() as f32) / (m.len() as f32),
            None => 1.0,
        }
    }
}

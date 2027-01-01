// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! End-to-end Twindragon PTQ recipes:
//! - Exact 4D RTN (with optimal row scale calibration)
//! - Block-4 Hessian-aware LDLQ / GPTQ
//! - Multiplier-free Randomized Hadamard Transform (RHT) incoherence processing
//! - Mixed-rate allocation (e.g., T=0 base with T=1/T=2 upgraded outlier rows)

use crate::ldlq::{transform_hessian_rht, Block4Ldl};
use crate::search::{ChunkMetric, CodebookSearch};
use twindragon_core::{
    apply_rht_forward_f64, apply_rht_inverse_f64, generate_rht_signs,
    generate_rht_signs_from_mask64, PermTfCode, Symbol,
};

/// Scaling granularity and type.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ScaleMode {
    /// Strict power-of-two row scale `s_r = 2^{e_r}` (100% multiplier-free!).
    PowerOfTwo,
    /// Continuous FP32 post-scale `s_r` applied once per row after exact `i64` matvec.
    RowFloat,
    /// Super-block FP16 scale per `group_size` weights (e.g., 128 or 256 = exact tile boundary!).
    /// Overhead: `16 / group_size` bpw (`0.0625 bpw` at 256, `0.125 bpw` at 128).
    GroupFloat { group_size: usize },
    /// Super-block 4-bit power-of-two shift per `group_size` weights (100% multiplier-free!).
    /// Overhead: `4 / group_size` bpw (`0.03125 bpw` at 128).
    GroupPowerOfTwo { group_size: usize },
}

/// Incoherence transform mode.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum IncoherenceMode {
    /// No rotation.
    None,
    /// Right-side block-FWHT `W' = W Q^T`, `x' = Q x` (multiplier-free online activation transform).
    RightRht { block_size: usize, seed: u64 },
    /// Canonical periodic 64-element Right-side RHT-64 (wire-compatible with `twindragon.cpp` GGUF).
    RightRhtPeriodic64 { mask: u64 },
    /// Two-sided block-FWHT `W' = P W Q^T` (multiplier-free on both inputs and outputs).
    TwoSidedRht {
        in_block_size: usize,
        out_block_size: usize,
        seed: u64,
    },
}

/// PTQ recipe configuration.
#[derive(Clone, Debug)]
pub struct PtqConfig {
    pub tail_len: u8,
    pub scale_mode: ScaleMode,
    pub incoherence: IncoherenceMode,
    /// Use Block-4 Hessian-aware LDLQ error diffusion when a Hessian is provided.
    pub use_ldlq: bool,
    /// Relative diagonal damping for Hessian factorization (typical: 0.01).
    pub hessian_damp: f64,
    /// Number of scale-refinement iterations per row/group (1..=3).
    pub scale_iters: usize,
    /// Optional fraction of highest-error rows to upgrade to `upgrade_tail_len` (0.0 = uniform).
    pub mixed_upgrade_frac: f64,
    pub upgrade_tail_len: u8,
}

impl Default for PtqConfig {
    fn default() -> Self {
        Self {
            tail_len: 0,
            scale_mode: ScaleMode::RowFloat,
            incoherence: IncoherenceMode::RightRht {
                block_size: 64,
                seed: 0xF31D_59A2,
            },
            use_ldlq: true,
            hessian_damp: 0.01,
            scale_iters: 2,
            mixed_upgrade_frac: 0.0,
            upgrade_tail_len: 1,
        }
    }
}

/// Quantized linear layer in Twindragon format.
#[derive(Clone)]
pub struct QuantizedLayer {
    pub rows: usize,
    pub cols: usize,
    pub chunks: usize,
    /// Row-major Twindragon symbols `[rows * chunks]`.
    pub symbols: Vec<Symbol>,
    /// Per-row tail length (all equal to `config.tail_len` unless mixed-rate is enabled).
    pub row_tail_lens: Vec<u8>,
    /// Number of chunks per scale group (`chunks` for per-row, or `group_size / 4` for group scaling).
    pub group_chunks: usize,
    /// Number of scale groups per row (`chunks / group_chunks`).
    pub num_groups: usize,
    /// Per-(row, group) scales `[rows * num_groups]`.
    pub group_scales: Vec<f64>,
    /// Per-row scale (first group scale for backwards convenience when `num_groups == 1`).
    pub row_scales: Vec<f64>,
    /// Integer power-of-two exponent when `PowerOfTwo` is used.
    pub row_exponents: Vec<i32>,
    /// Scale mode used (for accurate total bpw accounting including scale metadata!).
    pub scale_mode: ScaleMode,
    /// Optional RHT signs for inference replay.
    pub in_signs: Option<Vec<i8>>,
    pub out_signs: Option<Vec<i8>>,
    pub incoherence: IncoherenceMode,
}

/// Quality metrics for evaluating a quantized layer.
#[derive(Clone, Debug)]
pub struct PtqMetrics {
    /// Weight-space SQNR in dB: `10 * log10(||W||_F^2 / ||W - W_hat||_F^2)`.
    pub weight_sqnr_db: f64,
    /// Proxy output-space SQNR in dB under Hessian `H`: `10 * log10(tr(W H W^T) / tr((W-W_hat) H (W-W_hat)^T))`.
    pub hessian_sqnr_db: f64,
    /// True total bits per weight INCLUDING all scale metadata!
    pub bits_per_weight: f64,
    /// Fraction of chunks encoded as exact zero.
    pub zero_frac: f64,
}

impl QuantizedLayer {
    /// Dequantize back to dense `f64` matrix `[rows * cols]` in the original (unrotated) basis.
    pub fn dequantize_dense(&self) -> Vec<f64> {
        let mut w_hat = vec![0.0f64; self.rows * self.cols];
        for r in 0..self.rows {
            let row_syms = &self.symbols[r * self.chunks..(r + 1) * self.chunks];
            let row_out = &mut w_hat[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.chunks {
                let g = c / self.group_chunks;
                let scale = self.group_scales[r * self.num_groups + g];
                let q = row_syms[c].decode_w().0;
                row_out[4 * c] = (q[0] as f64) * scale;
                row_out[4 * c + 1] = (q[1] as f64) * scale;
                row_out[4 * c + 2] = (q[2] as f64) * scale;
                row_out[4 * c + 3] = (q[3] as f64) * scale;
            }
        }

        // Undo incoherence rotation to compare in original weight basis.
        match self.incoherence {
            IncoherenceMode::None => {}
            IncoherenceMode::RightRht { block_size, .. } => {
                let signs = self.in_signs.as_ref().unwrap();
                for r in 0..self.rows {
                    apply_rht_inverse_f64(
                        &mut w_hat[r * self.cols..(r + 1) * self.cols],
                        signs,
                        block_size,
                    );
                }
            }
            IncoherenceMode::RightRhtPeriodic64 { .. } => {
                let signs = self.in_signs.as_ref().unwrap();
                for r in 0..self.rows {
                    apply_rht_inverse_f64(
                        &mut w_hat[r * self.cols..(r + 1) * self.cols],
                        signs,
                        64,
                    );
                }
            }
            IncoherenceMode::TwoSidedRht {
                in_block_size,
                out_block_size,
                ..
            } => {
                let in_signs = self.in_signs.as_ref().unwrap();
                let out_signs = self.out_signs.as_ref().unwrap();
                for r in 0..self.rows {
                    apply_rht_inverse_f64(
                        &mut w_hat[r * self.cols..(r + 1) * self.cols],
                        in_signs,
                        in_block_size,
                    );
                }
                let mut col_buf = vec![0.0f64; self.rows];
                for c in 0..self.cols {
                    for r in 0..self.rows {
                        col_buf[r] = w_hat[r * self.cols + c];
                    }
                    apply_rht_inverse_f64(&mut col_buf, out_signs, out_block_size);
                    for r in 0..self.rows {
                        w_hat[r * self.cols + c] = col_buf[r];
                    }
                }
            }
        }

        w_hat
    }

    /// Export tail-free (`T = 0`) layer directly to row-major 1-byte `PermTfCode` buffer.
    pub fn to_permtf_bytes(&self) -> Option<Vec<u8>> {
        let mut out = Vec::with_capacity(self.symbols.len());
        for &s in &self.symbols {
            out.push(s.to_permtf()?.0);
        }
        Some(out)
    }

    /// True total bits per weight across all rows, INCLUDING scale metadata!
    pub fn avg_bits_per_weight(&self) -> f64 {
        let weight_bits: f64 = self
            .row_tail_lens
            .iter()
            .map(|&t| (8 + 2 * (t as usize)) as f64 * (self.chunks as f64))
            .sum();
        let meta_bits_per_row = match self.scale_mode {
            ScaleMode::PowerOfTwo => 8.0,
            ScaleMode::RowFloat => 32.0,
            ScaleMode::GroupFloat { .. } => 16.0 * (self.num_groups as f64), // FP16 per group
            ScaleMode::GroupPowerOfTwo { .. } => 4.0 * (self.num_groups as f64) + 8.0, // 4-bit shift per group + row base exp
        };
        let total_bits = weight_bits + meta_bits_per_row * (self.rows as f64);
        total_bits / ((self.rows * self.cols) as f64)
    }

    /// Evaluate weight-space and Hessian-weighted output SQNR against original dense weights `w`.
    pub fn evaluate(&self, w_orig: &[f64], hessian: Option<&[f64]>) -> PtqMetrics {
        let w_hat = self.dequantize_dense();
        let mut sig_w = 0.0f64;
        let mut err_w = 0.0f64;
        for (&a, &b) in w_orig.iter().zip(w_hat.iter()) {
            sig_w += a * a;
            let d = a - b;
            err_w += d * d;
        }
        let weight_sqnr_db = 10.0 * (sig_w / err_w.max(1e-30)).log10();

        let hessian_sqnr_db = if let Some(h) = hessian {
            let mut sig_h = 0.0f64;
            let mut err_h = 0.0f64;
            let mut hv = vec![0.0f64; self.cols];
            let mut he = vec![0.0f64; self.cols];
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

        let zeros = self.symbols.iter().filter(|s| s.is_zero).count();
        PtqMetrics {
            weight_sqnr_db,
            hessian_sqnr_db,
            bits_per_weight: self.avg_bits_per_weight(),
            zero_frac: (zeros as f64) / (self.symbols.len() as f64),
        }
    }
}

/// Round a scale to IEEE 754 binary16 precision (honest FP16 group scale simulation!).
#[inline]
fn round_f16_scale(v: f64) -> f64 {
    let f = v as f32;
    let bits = f.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    let h: u16 = if exp <= 0 {
        if exp < -10 {
            sign as u16
        } else {
            let m = (mant | 0x0080_0000) >> (14 - exp);
            (sign | m) as u16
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
    // Decode back to f64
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

/// Quantize a dense `rows x cols` weight matrix (`cols` divisible by 4) using Twindragon PTQ.
///
/// `hessian` is optional (`cols x cols`, e.g., `X^T X / N`). When provided and `config.use_ldlq`
/// is true, performs exact Block-4 LDLQ error diffusion with 4x4 Hessian-metric codebook search.
pub fn quantize_matrix(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    config: &PtqConfig,
) -> QuantizedLayer {
    assert_eq!(cols % 4, 0, "cols must be divisible by 4");
    assert_eq!(w_orig.len(), rows * cols);
    let chunks = cols / 4;

    let group_chunks = match config.scale_mode {
        ScaleMode::PowerOfTwo | ScaleMode::RowFloat => chunks,
        ScaleMode::GroupFloat { group_size } | ScaleMode::GroupPowerOfTwo { group_size } => {
            assert!(group_size >= 4 && group_size % 4 == 0);
            assert_eq!(cols % group_size, 0, "cols must be divisible by group_size");
            group_size / 4
        }
    };
    let num_groups = chunks / group_chunks;

    // 1. Apply multiplier-free incoherence rotation if configured.
    let mut w = w_orig.to_vec();
    let (in_signs, out_signs, h_rot) = match config.incoherence {
        IncoherenceMode::None => (None, None, hessian.map(|h| h.to_vec())),
        IncoherenceMode::RightRht { block_size, seed } => {
            let signs = generate_rht_signs(cols, seed);
            for r in 0..rows {
                apply_rht_forward_f64(&mut w[r * cols..(r + 1) * cols], &signs, block_size);
            }
            let hr = hessian.map(|h| transform_hessian_rht(h, cols, &signs, block_size));
            (Some(signs), None, hr)
        }
        IncoherenceMode::RightRhtPeriodic64 { mask } => {
            let signs = generate_rht_signs_from_mask64(cols, mask);
            for r in 0..rows {
                apply_rht_forward_f64(&mut w[r * cols..(r + 1) * cols], &signs, 64);
            }
            let hr = hessian.map(|h| transform_hessian_rht(h, cols, &signs, 64));
            (Some(signs), None, hr)
        }
        IncoherenceMode::TwoSidedRht {
            in_block_size,
            out_block_size,
            seed,
        } => {
            let in_s = generate_rht_signs(cols, seed);
            let out_s = generate_rht_signs(rows, seed ^ 0xA5A5_5A5A_1234_5678);
            let mut col_buf = vec![0.0f64; rows];
            for c in 0..cols {
                for r in 0..rows {
                    col_buf[r] = w[r * cols + c];
                }
                apply_rht_forward_f64(&mut col_buf, &out_s, out_block_size);
                for r in 0..rows {
                    w[r * cols + c] = col_buf[r];
                }
            }
            for r in 0..rows {
                apply_rht_forward_f64(&mut w[r * cols..(r + 1) * cols], &in_s, in_block_size);
            }
            let hr = hessian.map(|h| transform_hessian_rht(h, cols, &in_s, in_block_size));
            (Some(in_s), Some(out_s), hr)
        }
    };

    // 2. Build codebook search index and (optional) Block-4 LDL^T factorization.
    let cb = CodebookSearch::new(config.tail_len);
    let ldl_opt = if config.use_ldlq {
        h_rot
            .as_ref()
            .map(|h| Block4Ldl::factorize(h, cols, config.hessian_damp))
    } else {
        None
    };

    let chunk_metrics: Option<Vec<ChunkMetric>> = ldl_opt.as_ref().map(|ldl| {
        (0..chunks)
            .map(|c| cb.prepare_chunk_metric(&ldl.d_blocks[c]))
            .collect()
    });

    // 3. Quantize every row.
    let mut symbols = vec![Symbol::ZERO; rows * chunks];
    let mut row_tail_lens = vec![config.tail_len; rows];
    let mut group_scales = vec![1.0f64; rows * num_groups];
    let mut row_scales = vec![1.0f64; rows];
    let mut row_exponents = vec![0i32; rows];
    let mut row_errors = vec![0.0f64; rows];

    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let (syms_r, gscales_r, err_r) = quantize_row(
            wr,
            &cb,
            ldl_opt.as_ref(),
            chunk_metrics.as_deref(),
            config.scale_mode,
            group_chunks,
            config.scale_iters,
        );
        symbols[r * chunks..(r + 1) * chunks].copy_from_slice(&syms_r);
        group_scales[r * num_groups..(r + 1) * num_groups].copy_from_slice(&gscales_r);
        row_scales[r] = gscales_r[0];
        row_exponents[r] = gscales_r[0].max(1e-30).log2().round() as i32;
        row_errors[r] = err_r;
    }

    // 4. Optional mixed-rate upgrade for highest-error rows.
    if config.mixed_upgrade_frac > 0.0 && config.upgrade_tail_len > config.tail_len {
        let num_upgrade = ((rows as f64) * config.mixed_upgrade_frac).round() as usize;
        if num_upgrade > 0 {
            let mut order: Vec<usize> = (0..rows).collect();
            order.sort_by(|&a, &b| row_errors[b].total_cmp(&row_errors[a]));
            let cb_up = CodebookSearch::new(config.upgrade_tail_len);
            let cm_up: Option<Vec<ChunkMetric>> = ldl_opt.as_ref().map(|ldl| {
                (0..chunks)
                    .map(|c| cb_up.prepare_chunk_metric(&ldl.d_blocks[c]))
                    .collect()
            });
            for &r in order.iter().take(num_upgrade) {
                let wr = &w[r * cols..(r + 1) * cols];
                let (syms_r, gscales_r, _) = quantize_row(
                    wr,
                    &cb_up,
                    ldl_opt.as_ref(),
                    cm_up.as_deref(),
                    config.scale_mode,
                    group_chunks,
                    config.scale_iters,
                );
                symbols[r * chunks..(r + 1) * chunks].copy_from_slice(&syms_r);
                row_tail_lens[r] = config.upgrade_tail_len;
                group_scales[r * num_groups..(r + 1) * num_groups].copy_from_slice(&gscales_r);
                row_scales[r] = gscales_r[0];
                row_exponents[r] = gscales_r[0].max(1e-30).log2().round() as i32;
            }
        }
    }

    QuantizedLayer {
        rows,
        cols,
        chunks,
        symbols,
        row_tail_lens,
        group_chunks,
        num_groups,
        group_scales,
        row_scales,
        row_exponents,
        scale_mode: config.scale_mode,
        in_signs,
        out_signs,
        incoherence: config.incoherence,
    }
}

/// Calibrate the optimal Euclidean scale for a weight slice `ws` (either a full row or one group).
fn calibrate_slice_scale(
    ws: &[f64],
    cb: &CodebookSearch,
    scale_mode: ScaleMode,
    scale_iters: usize,
) -> f64 {
    let rms = (ws.iter().map(|v| v * v).sum::<f64>() / (ws.len() as f64)).sqrt();
    if rms < 1e-15 {
        return 1.0;
    }
    let init_divisor = match cb.tail_len {
        0 => 3.8,
        1 => 7.5,
        2 => 11.0,
        3 => 18.0,
        _ => 28.0,
    };
    let s0 = rms / init_divisor;
    let mut best_scale = s0;
    let mut best_err = f64::INFINITY;

    match scale_mode {
        ScaleMode::RowFloat | ScaleMode::GroupFloat { .. } => {
            for &mult in &[0.55, 0.70, 0.85, 1.0, 1.18, 1.40, 1.70] {
                let s = s0 * mult;
                let err = eval_row_rtn_error(ws, cb, s);
                if err < best_err {
                    best_err = err;
                    best_scale = s;
                }
            }
            for _ in 0..scale_iters {
                let (s_new, err) = refine_scale_rtn(ws, cb, best_scale);
                if err < best_err {
                    best_err = err;
                    best_scale = s_new;
                }
            }
            if matches!(scale_mode, ScaleMode::GroupFloat { .. }) {
                best_scale = round_f16_scale(best_scale).max(1e-7);
            }
        }
        ScaleMode::PowerOfTwo | ScaleMode::GroupPowerOfTwo { .. } => {
            let e0 = s0.log2().round() as i32;
            for de in -2..=2 {
                let s = 2.0f64.powi(e0 + de);
                let err = eval_row_rtn_error(ws, cb, s);
                if err < best_err {
                    best_err = err;
                    best_scale = s;
                }
            }
        }
    }
    best_scale
}

/// Quantize a single row `wr` with per-row or per-group scaling and optional Block-4 LDLQ.
fn quantize_row(
    wr: &[f64],
    cb: &CodebookSearch,
    ldl: Option<&Block4Ldl>,
    chunk_metrics: Option<&[ChunkMetric]>,
    scale_mode: ScaleMode,
    group_chunks: usize,
    scale_iters: usize,
) -> (Vec<Symbol>, Vec<f64>, f64) {
    let cols = wr.len();
    let chunks = cols / 4;
    let num_groups = chunks / group_chunks;
    let group_elems = group_chunks * 4;

    // Step 1: Initial per-group scale calibration.
    let mut gscales = vec![1.0f64; num_groups];
    for g in 0..num_groups {
        let ws = &wr[g * group_elems..(g + 1) * group_elems];
        gscales[g] = calibrate_slice_scale(ws, cb, scale_mode, scale_iters);
    }

    // Step 2: Run final pass (Block-4 LDLQ if Hessian provided, else RTN).
    if let (Some(ldl), Some(metrics)) = (ldl, chunk_metrics) {
        if num_groups == 1 {
            // Single-row scale: try 3 candidate multipliers + exact closed-form refinement.
            let base_s = gscales[0];
            let cands: Vec<f64> = match scale_mode {
                ScaleMode::RowFloat => vec![base_s * 0.90, base_s, base_s * 1.12],
                ScaleMode::PowerOfTwo => {
                    let e = base_s.log2().round() as i32;
                    vec![2.0f64.powi(e - 1), 2.0f64.powi(e), 2.0f64.powi(e + 1)]
                }
                _ => vec![base_s],
            };
            let mut best_syms = Vec::new();
            let mut best_obj = f64::INFINITY;
            let mut final_s = base_s;
            for &sc in &cands {
                let (syms, obj, ref_s) =
                    quantize_row_ldlq(wr, cb, ldl, metrics, &[sc], group_chunks, scale_mode);
                if obj < best_obj {
                    best_obj = obj;
                    best_syms = syms;
                    final_s = ref_s[0];
                }
            }
            if scale_mode == ScaleMode::RowFloat && (final_s / base_s - 1.0).abs() > 0.03 {
                let (syms, obj, ref_s) =
                    quantize_row_ldlq(wr, cb, ldl, metrics, &[final_s], group_chunks, scale_mode);
                if obj < best_obj {
                    best_obj = obj;
                    best_syms = syms;
                    final_s = ref_s[0];
                }
            }
            (best_syms, vec![final_s], best_obj)
        } else {
            // Multi-group super-block scaling integrated directly into Block-4 LDLQ!
            // Run LDLQ pass 1 with calibrated group scales, then refine per-group scales on the
            // compensated targets (and re-run pass 2 for maximum Hessian SQNR!).
            let (syms1, obj1, ref_gs) =
                quantize_row_ldlq(wr, cb, ldl, metrics, &gscales, group_chunks, scale_mode);
            let (syms2, obj2, ref_gs2) =
                quantize_row_ldlq(wr, cb, ldl, metrics, &ref_gs, group_chunks, scale_mode);
            if obj2 < obj1 {
                (syms2, ref_gs2, obj2)
            } else {
                (syms1, ref_gs, obj1)
            }
        }
    } else {
        // Pure RTN with per-group scales
        let mut syms = Vec::with_capacity(chunks);
        let mut err2 = 0.0f64;
        for c in 0..chunks {
            let s = gscales[c / group_chunks];
            let inv_s = 1.0 / s;
            let t = [
                wr[4 * c] * inv_s,
                wr[4 * c + 1] * inv_s,
                wr[4 * c + 2] * inv_s,
                wr[4 * c + 3] * inv_s,
            ];
            let (sym, q) = cb.quantize_euclidean(t);
            syms.push(sym);
            for i in 0..4 {
                let d = wr[4 * c + i] - q[i] * s;
                err2 += d * d;
            }
        }
        (syms, gscales, err2)
    }
}

fn eval_row_rtn_error(wr: &[f64], cb: &CodebookSearch, scale: f64) -> f64 {
    let inv_s = 1.0 / scale;
    let chunks = wr.len() / 4;
    let mut err2 = 0.0f64;
    for c in 0..chunks {
        let t = [
            wr[4 * c] * inv_s,
            wr[4 * c + 1] * inv_s,
            wr[4 * c + 2] * inv_s,
            wr[4 * c + 3] * inv_s,
        ];
        let (_, q) = cb.quantize_euclidean(t);
        for i in 0..4 {
            let d = wr[4 * c + i] - q[i] * scale;
            err2 += d * d;
        }
    }
    err2
}

fn refine_scale_rtn(wr: &[f64], cb: &CodebookSearch, scale: f64) -> (f64, f64) {
    let inv_s = 1.0 / scale;
    let chunks = wr.len() / 4;
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    for c in 0..chunks {
        let t = [
            wr[4 * c] * inv_s,
            wr[4 * c + 1] * inv_s,
            wr[4 * c + 2] * inv_s,
            wr[4 * c + 3] * inv_s,
        ];
        let (_, q) = cb.quantize_euclidean(t);
        for i in 0..4 {
            num += wr[4 * c + i] * q[i];
            den += q[i] * q[i];
        }
    }
    if den < 1e-12 || num <= 0.0 {
        return (scale, f64::INFINITY);
    }
    let s_opt = num / den;
    let err = eval_row_rtn_error(wr, cb, s_opt);
    (s_opt, err)
}

/// Exact Block-4 LDLQ pass on a single row with per-group scales `gscales`:
/// Quantizes chunks in reverse order `c = chunks-1 ..= 0`, propagating each chunk's error
/// `e_c = w_c - s_g * q_c` to remaining chunks `j < c` via `L_{c, j}^T * e_c`.
fn quantize_row_ldlq(
    wr: &[f64],
    cb: &CodebookSearch,
    ldl: &Block4Ldl,
    metrics: &[ChunkMetric],
    gscales: &[f64],
    group_chunks: usize,
    scale_mode: ScaleMode,
) -> (Vec<Symbol>, f64, Vec<f64>) {
    let chunks = ldl.chunks;
    let num_groups = gscales.len();

    let mut w_work = wr.to_vec();
    let mut syms = vec![Symbol::ZERO; chunks];
    let mut q_vals = vec![[0.0f64; 4]; chunks];
    let mut out_scales = gscales.to_vec();

    // Per-group accumulators for closed-form local D_c scale update on compensated targets!
    let mut g_num = vec![0.0f64; num_groups];
    let mut g_den = vec![0.0f64; num_groups];

    let mut total_obj = 0.0f64;

    for c in (0..chunks).rev() {
        let g = c / group_chunks;
        let scale = gscales[g];
        let inv_s = 1.0 / scale;

        let target = [
            w_work[4 * c] * inv_s,
            w_work[4 * c + 1] * inv_s,
            w_work[4 * c + 2] * inv_s,
            w_work[4 * c + 3] * inv_s,
        ];
        let (sym, q) = cb.quantize_metric(target, &metrics[c]);
        syms[c] = sym;
        q_vals[c] = q;

        let w_tilde = [
            w_work[4 * c],
            w_work[4 * c + 1],
            w_work[4 * c + 2],
            w_work[4 * c + 3],
        ];
        let diff = [
            w_tilde[0] - q[0] * scale,
            w_tilde[1] - q[1] * scale,
            w_tilde[2] - q[2] * scale,
            w_tilde[3] - q[3] * scale,
        ];
        let dc = &ldl.d_blocks[c];
        for i in 0..4 {
            let mut s_row = 0.0;
            let mut dq = 0.0;
            for j in 0..4 {
                s_row += dc[i][j] * diff[j];
                dq += dc[i][j] * q[j];
            }
            total_obj += diff[i] * s_row;
            g_num[g] += w_tilde[i] * dq;
            g_den[g] += q[i] * dq;
        }

        // Propagate true chunk error `e_c = wr_c - s*q_c` to all earlier chunks `i < c`.
        let ec = [
            wr[4 * c] - q[0] * scale,
            wr[4 * c + 1] - q[1] * scale,
            wr[4 * c + 2] - q[2] * scale,
            wr[4 * c + 3] - q[3] * scale,
        ];
        for i in 0..c {
            let lci = ldl.l_block(c, i);
            let dst = &mut w_work[4 * i..4 * i + 4];
            for col in 0..4 {
                dst[col] += lci[0][col] * ec[0]
                    + lci[1][col] * ec[1]
                    + lci[2][col] * ec[2]
                    + lci[3][col] * ec[3];
            }
        }
    }

    // Closed-form scale refinement!
    if num_groups == 1 && scale_mode == ScaleMode::RowFloat {
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let mut w_lt = vec![[0.0f64; 4]; chunks];
        let mut q_lt = vec![[0.0f64; 4]; chunks];
        for c in 0..chunks {
            w_lt[c] = [wr[4 * c], wr[4 * c + 1], wr[4 * c + 2], wr[4 * c + 3]];
            q_lt[c] = q_vals[c];
        }
        for j in 1..chunks {
            let wj = [wr[4 * j], wr[4 * j + 1], wr[4 * j + 2], wr[4 * j + 3]];
            let qj = q_vals[j];
            for c in 0..j {
                let ljc = ldl.l_block(j, c);
                for col in 0..4 {
                    w_lt[c][col] += ljc[0][col] * wj[0]
                        + ljc[1][col] * wj[1]
                        + ljc[2][col] * wj[2]
                        + ljc[3][col] * wj[3];
                    q_lt[c][col] += ljc[0][col] * qj[0]
                        + ljc[1][col] * qj[1]
                        + ljc[2][col] * qj[2]
                        + ljc[3][col] * qj[3];
                }
            }
        }
        for c in 0..chunks {
            let dc = &ldl.d_blocks[c];
            for i in 0..4 {
                let mut dq = 0.0;
                for j in 0..4 {
                    dq += dc[i][j] * q_lt[c][j];
                }
                num += w_lt[c][i] * dq;
                den += q_lt[c][i] * dq;
            }
        }
        if den > 1e-12 && num > 0.0 {
            let s_opt = num / den;
            let mut opt_obj = 0.0f64;
            for c in 0..chunks {
                let dc = &ldl.d_blocks[c];
                let d = [
                    w_lt[c][0] - s_opt * q_lt[c][0],
                    w_lt[c][1] - s_opt * q_lt[c][1],
                    w_lt[c][2] - s_opt * q_lt[c][2],
                    w_lt[c][3] - s_opt * q_lt[c][3],
                ];
                for i in 0..4 {
                    let mut dd = 0.0;
                    for j in 0..4 {
                        dd += dc[i][j] * d[j];
                    }
                    opt_obj += d[i] * dd;
                }
            }
            if opt_obj < total_obj {
                out_scales[0] = s_opt;
                return (syms, opt_obj, out_scales);
            }
        }
    } else if num_groups > 1 {
        for g in 0..num_groups {
            if g_den[g] > 1e-12 && g_num[g] > 0.0 {
                let s_opt = g_num[g] / g_den[g];
                out_scales[g] = match scale_mode {
                    ScaleMode::GroupFloat { .. } => round_f16_scale(s_opt).max(1e-7),
                    ScaleMode::GroupPowerOfTwo { .. } => 2.0f64.powi(s_opt.log2().round() as i32),
                    _ => s_opt,
                };
            }
        }
    }

    (syms, total_obj, out_scales)
}

/// Also provide a simple `PermTfCode` quantizer helper for fast QAT straight-through-estimator (STE)
/// forward passes: quantizes a `[rows x cols]` f32 weight slice directly to `(PermTfCode, row_scales)`.
pub fn ste_quantize_tail_free_f32(w: &[f32], rows: usize, cols: usize) -> (Vec<PermTfCode>, Vec<f32>, Vec<f32>) {
    assert_eq!(cols % 4, 0);
    let chunks = cols / 4;
    let cb = CodebookSearch::new(0);
    let mut codes = Vec::with_capacity(rows * chunks);
    let mut scales = Vec::with_capacity(rows);
    let mut w_hat = vec![0.0f32; rows * cols];

    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        let rms = (wr.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>() / (cols as f64)).sqrt();
        let s = (rms / 3.8).max(1e-8);
        let inv_s = 1.0 / s;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        let start = codes.len();
        for c in 0..chunks {
            let t = [
                wr[4 * c] as f64 * inv_s,
                wr[4 * c + 1] as f64 * inv_s,
                wr[4 * c + 2] as f64 * inv_s,
                wr[4 * c + 3] as f64 * inv_s,
            ];
            let (sym, q) = cb.quantize_euclidean(t);
            codes.push(sym.to_permtf().unwrap());
            for i in 0..4 {
                num += (wr[4 * c + i] as f64) * q[i];
                den += q[i] * q[i];
            }
        }
        let s_opt = if den > 1e-12 && num > 0.0 {
            (num / den) as f32
        } else {
            s as f32
        };
        scales.push(s_opt);
        for c in 0..chunks {
            let q = codes[start + c].decode_i8();
            w_hat[r * cols + 4 * c] = (q[0] as f32) * s_opt;
            w_hat[r * cols + 4 * c + 1] = (q[1] as f32) * s_opt;
            w_hat[r * cols + 4 * c + 2] = (q[2] as f32) * s_opt;
            w_hat[r * cols + 4 * c + 3] = (q[3] as f32) * s_opt;
        }
    }
    (codes, scales, w_hat)
}

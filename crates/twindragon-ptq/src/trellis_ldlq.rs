// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Viterbi-LDLQ quantizer with survivor-path error feedback (`m in {0, 2, 4}`) for `BetaTrellis`
//! higher-dimensional Hurwitz trellis codes (WS-3 Part B2).
//!
//! Combines:
//! - Exact Block-4 Cholesky (`H = L D L^T`) inter-superblock and inter-lane LDLQ error feedback
//!   flowing strictly backward across chunks `c = C - 1 -> 0`.
//! - Exact **backward Viterbi dynamic programming** (`t = 15 -> 0`) inside each 16-chunk
//!   sub-trellis lane with an `m`-tap survivor-path error feedback ring (`m in {0, 2, 4}`, up to
//!   `15`), propagating `sum_{k=1..=m} L_{c+k, c}^T e_{t+k}(next_s)` into the exact full-4x4
//!   Mahalanobis metric `(v - g q)^T D_c (v - g q)`.
//! - Strict `s_0 = 0` initial-state readout producing 100% bit-exact [`TrellisSuperBlock64`]
//!   payloads (`48 B` / `64 B` / `80 B` per 256-weight super-block, zero state-bit overhead).
//! - Exact intra-group Hessian-optimal G128 (`group_chunks = 32`) / G256 (`group_chunks = 64`)
//!   scale coordinate descent and optional multiplier-free RHT incoherence rotation.

use crate::ldlq::{transform_hessian_rht, Block4Ldl};
use crate::ptq::{IncoherenceMode, PtqMetrics, ScaleMode};
use twindragon_core::{
    apply_rht_forward_f64, apply_rht_inverse_f64, generate_rht_signs,
    generate_rht_signs_from_mask64, pack_subtrellis_16, q8_mul_i8, BetaTrellisCodebook,
    BetaTrellisConfig, BetaTrellisRate, TrellisSuperBlock64, TD_RHT64_SIGN_MASK, TRELLIS_LANES,
    TRELLIS_MAX_PAYLOAD_BYTES, TRELLIS_SUB_CHUNKS, TRELLIS_SUPERBLOCK_CHUNKS,
};

/// Maximum intra-lane survivor error feedback taps supported (`16 - 1 = 15`).
pub const MAX_TRELLIS_FEEDBACK_TAPS: usize = TRELLIS_SUB_CHUNKS - 1;

/// Configuration for `BetaTrellis` Viterbi-LDLQ post-training quantization.
#[derive(Clone, Debug)]
pub struct TrellisPtqConfig {
    /// `BetaTrellis` rate and FSM state count (`rate in {1.50, 2.00, 2.50}`, `S in {8, 16, 32}`).
    pub trellis: BetaTrellisConfig,
    /// Number of 4D chunks per scale group (`32` for G128 = 128 weights, `64` for G256 = 256 weights).
    pub group_chunks: usize,
    /// Intra-lane survivor-path error feedback tap window (`0`, `2`, `4`, up to `15`).
    pub feedback_taps: usize,
    /// Scale quantization format (`GroupFloat`, `GroupPowerOfTwo`, `RowFloat`, `PowerOfTwo`).
    pub scale_mode: ScaleMode,
    /// Optional multiplier-free RHT incoherence rotation.
    pub incoherence: IncoherenceMode,
    /// Relative diagonal damping ratio for Block-4 `L D L^T` factorization.
    pub damp_ratio: f64,
    /// Coordinate-descent scale refinement iterations per group.
    pub scale_iters: usize,
}

impl Default for TrellisPtqConfig {
    fn default() -> Self {
        Self::g256(
            BetaTrellisConfig::new(BetaTrellisRate::Bpw200, 16).unwrap(),
            MAX_TRELLIS_FEEDBACK_TAPS,
        )
    }
}

impl TrellisPtqConfig {
    /// Construct a G128 (`group_chunks = 32`, FP16 scale per 128 weights) RHT-64 config.
    pub fn g128(trellis: BetaTrellisConfig, feedback_taps: usize) -> Self {
        Self {
            trellis,
            group_chunks: 32,
            feedback_taps,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRhtPeriodic64 {
                mask: TD_RHT64_SIGN_MASK,
            },
            damp_ratio: 0.01,
            scale_iters: 2,
        }
    }

    /// Construct a G256 (`group_chunks = 64`, FP16 scale per 256-weight super-block) RHT-64 config.
    pub fn g256(trellis: BetaTrellisConfig, feedback_taps: usize) -> Self {
        Self {
            trellis,
            group_chunks: 64,
            feedback_taps,
            scale_mode: ScaleMode::GroupFloat { group_size: 256 },
            incoherence: IncoherenceMode::RightRhtPeriodic64 {
                mask: TD_RHT64_SIGN_MASK,
            },
            damp_ratio: 0.01,
            scale_iters: 2,
        }
    }

    /// Resolve effective `(group_chunks, num_groups)` for a matrix with `chunks = cols / 4`.
    fn resolve_groups(&self, chunks: usize) -> (usize, usize) {
        match self.scale_mode {
            ScaleMode::PowerOfTwo | ScaleMode::RowFloat => (chunks, 1),
            ScaleMode::GroupFloat { group_size } | ScaleMode::GroupPowerOfTwo { group_size } => {
                let gc = if self.group_chunks > 0 {
                    self.group_chunks
                } else {
                    assert_eq!(group_size % 4, 0, "group_size must be divisible by 4");
                    group_size / 4
                };
                assert_eq!(
                    gc % TRELLIS_SUB_CHUNKS,
                    0,
                    "group_chunks ({gc}) must be a multiple of 16 (sub-trellis lane length)"
                );
                assert_eq!(
                    chunks % gc,
                    0,
                    "chunks ({chunks}) must be divisible by group_chunks ({gc})"
                );
                (gc, chunks / gc)
            }
        }
    }
}

/// Quantized linear layer in packed `BetaTrellis` [`TrellisSuperBlock64`] format.
#[derive(Clone, Debug)]
pub struct TrellisLayer {
    pub rows: usize,
    pub cols: usize,
    pub chunks: usize,
    pub superblocks_per_row: usize,
    pub trellis: BetaTrellisConfig,
    /// Row-major packed 64-chunk (256-weight) trellis super-blocks `[rows * superblocks_per_row]`.
    pub superblocks: Vec<TrellisSuperBlock64>,
    /// Number of 4D chunks per scale group (`32` for G128, `64` for G256, or `chunks` for row scale).
    pub group_chunks: usize,
    /// Number of scale groups per row (`chunks / group_chunks`).
    pub num_groups: usize,
    /// Row-major per-group scales `[rows * num_groups]`.
    pub group_scales: Vec<f64>,
    pub scale_mode: ScaleMode,
    pub in_signs: Option<Vec<i8>>,
    pub out_signs: Option<Vec<i8>>,
    pub incoherence: IncoherenceMode,
}

impl TrellisLayer {
    /// Dequantize all super-blocks in the rotated basis directly via
    /// [`BetaTrellisCodebook::decode_superblock_64`] multiplied by each group's exact scale.
    pub fn dequantize_rotated(&self) -> Vec<f64> {
        let cb = BetaTrellisCodebook::new(self.trellis);
        let mut out = vec![0.0f64; self.rows * self.cols];
        for r in 0..self.rows {
            let row_sbs =
                &self.superblocks[r * self.superblocks_per_row..(r + 1) * self.superblocks_per_row];
            let row_scales = &self.group_scales[r * self.num_groups..(r + 1) * self.num_groups];
            let row_out = &mut out[r * self.cols..(r + 1) * self.cols];
            for (sb_idx, sb) in row_sbs.iter().enumerate() {
                let decoded = cb.decode_superblock_64(sb);
                let chunk_base = sb_idx * TRELLIS_SUPERBLOCK_CHUNKS;
                for local_c in 0..TRELLIS_SUPERBLOCK_CHUNKS {
                    let c = chunk_base + local_c;
                    let scale = row_scales[c / self.group_chunks];
                    let q = decoded[local_c];
                    let dst = 4 * c;
                    row_out[dst] = (q[0] as f64) * scale;
                    row_out[dst + 1] = (q[1] as f64) * scale;
                    row_out[dst + 2] = (q[2] as f64) * scale;
                    row_out[dst + 3] = (q[3] as f64) * scale;
                }
            }
        }
        out
    }

    /// Dequantize back to dense `f64` `[rows * cols]` in the original (unrotated) weight basis.
    pub fn dequantize(&self) -> Vec<f64> {
        let mut w_hat = self.dequantize_rotated();
        match self.incoherence {
            IncoherenceMode::None => {}
            IncoherenceMode::RightRht { block_size, .. } => {
                let signs = self.in_signs.as_ref().expect("missing RightRht signs");
                for r in 0..self.rows {
                    apply_rht_inverse_f64(
                        &mut w_hat[r * self.cols..(r + 1) * self.cols],
                        signs,
                        block_size,
                    );
                }
            }
            IncoherenceMode::RightRhtPeriodic64 { .. } => {
                let signs = self.in_signs.as_ref().expect("missing RHT-64 signs");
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
                let in_signs = self.in_signs.as_ref().expect("missing in_signs");
                let out_signs = self.out_signs.as_ref().expect("missing out_signs");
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

    /// True effective bits per weight including packed trellis payload and all scale metadata.
    pub fn bits_per_weight(&self) -> f64 {
        let base = self.trellis.rate.base_bpw();
        let meta_bits_per_row = match self.scale_mode {
            ScaleMode::PowerOfTwo => 8.0,
            ScaleMode::RowFloat => 32.0,
            ScaleMode::GroupFloat { .. } => 16.0 * (self.num_groups as f64),
            ScaleMode::GroupPowerOfTwo { .. } => 4.0 * (self.num_groups as f64) + 8.0,
        };
        base + meta_bits_per_row / (self.cols as f64)
    }

    /// Evaluate exact weight-space and Hessian-weighted output SQNR against original weights `w_orig`.
    pub fn eval_hessian_sqnr(&self, w_orig: &[f64], hessian: Option<&[f64]>) -> PtqMetrics {
        assert_eq!(w_orig.len(), self.rows * self.cols);
        let w_hat = self.dequantize();
        let mut sig_w = 0.0f64;
        let mut err_w = 0.0f64;
        for (&a, &b) in w_orig.iter().zip(w_hat.iter()) {
            sig_w += a * a;
            let d = a - b;
            err_w += d * d;
        }
        let weight_sqnr_db = 10.0 * (sig_w / err_w.max(1e-30)).log10();

        let hessian_sqnr_db = if let Some(h) = hessian {
            assert_eq!(h.len(), self.cols * self.cols);
            eval_hessian_sqnr_dense(w_orig, &w_hat, self.rows, self.cols, h)
        } else {
            weight_sqnr_db
        };

        let cb = BetaTrellisCodebook::new(self.trellis);
        let mut zero_chunks = 0usize;
        let total_chunks = self.rows * self.chunks;
        for sb in &self.superblocks {
            if sb.scale == 0.0 && self.group_chunks >= TRELLIS_SUPERBLOCK_CHUNKS {
                zero_chunks += TRELLIS_SUPERBLOCK_CHUNKS;
                continue;
            }
            let dec = cb.decode_superblock_64(sb);
            for q in dec {
                if q == [0, 0, 0, 0] {
                    zero_chunks += 1;
                }
            }
        }

        PtqMetrics {
            weight_sqnr_db,
            hessian_sqnr_db,
            bits_per_weight: self.bits_per_weight(),
            zero_frac: (zero_chunks as f64) / (total_chunks.max(1) as f64),
        }
    }
}

/// Reusable pre-factorized Hessian + RHT signs for quantizing multiple matrices or sweeping
/// `BetaTrellis` configs (`S`, `rate`, `feedback_taps`, `group_chunks`) without recomputing `L D L^T`.
pub struct TrellisPreparedHessian {
    pub cols: usize,
    pub incoherence: IncoherenceMode,
    pub in_signs: Option<Vec<i8>>,
    pub ldl: Block4Ldl,
}

impl TrellisPreparedHessian {
    /// Transform `hessian` under `incoherence` and compute its Block-4 `L D L^T` factorization.
    pub fn prepare(
        hessian: &[f64],
        cols: usize,
        incoherence: IncoherenceMode,
        damp_ratio: f64,
        num_threads: usize,
    ) -> Self {
        assert_eq!(cols % 256, 0, "cols must be a multiple of 256 (super-block width)");
        assert_eq!(hessian.len(), cols * cols);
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
        let ldl = Block4Ldl::factorize_par(&h_rot, cols, damp_ratio, num_threads.max(1));
        Self {
            cols,
            incoherence,
            in_signs,
            ldl,
        }
    }
}

/// Precomputed `f64` prototype tables for fast exact Viterbi-LDLQ search.
struct TrellisCodebookTables {
    config: BetaTrellisConfig,
    protos_i8: &'static [[i8; 4]],
    protos_f64: Vec<[f64; 4]>,
    norms2_f64: Vec<f64>,
    unit_scale: f64,
}

impl TrellisCodebookTables {
    fn new(config: BetaTrellisConfig) -> Self {
        let cb = BetaTrellisCodebook::new(config);
        let protos_i8 = cb.protos();
        let protos_f64: Vec<[f64; 4]> = protos_i8
            .iter()
            .map(|p| [p[0] as f64, p[1] as f64, p[2] as f64, p[3] as f64])
            .collect();
        let norms2_f64: Vec<f64> = protos_f64
            .iter()
            .map(|p| p[0] * p[0] + p[1] * p[1] + p[2] * p[2] + p[3] * p[3])
            .collect();
        Self {
            config,
            protos_i8,
            protos_f64,
            norms2_f64,
            unit_scale: cb.default_unit_scale() as f64,
        }
    }

    /// Precompute `q_u^T D_c q_u` for all chunks `c`, prototypes `pidx`, and positive `Q_8` units `u in 0..4`.
    fn precompute_quad_d(&self, ldl: &Block4Ldl, num_threads: usize) -> Vec<[f64; 4]> {
        let chunks = ldl.chunks;
        let num_protos = self.protos_f64.len();
        let mut out = vec![[0.0f64; 4]; chunks * num_protos];
        let threads = num_threads.max(1).min(chunks.max(1));

        let fill_chunk = |c: usize, dst: &mut [[f64; 4]]| {
            let dc = &ldl.d_blocks[c];
            let d00 = dc[0][0];
            let d11 = dc[1][1];
            let d22 = dc[2][2];
            let d33 = dc[3][3];
            let t01 = 2.0 * dc[0][1];
            let t02 = 2.0 * dc[0][2];
            let t03 = 2.0 * dc[0][3];
            let t12 = 2.0 * dc[1][2];
            let t13 = 2.0 * dc[1][3];
            let t23 = 2.0 * dc[2][3];
            let eval_q = |q: [f64; 4]| -> f64 {
                d00 * q[0] * q[0]
                    + d11 * q[1] * q[1]
                    + d22 * q[2] * q[2]
                    + d33 * q[3] * q[3]
                    + t01 * q[0] * q[1]
                    + t02 * q[0] * q[2]
                    + t03 * q[0] * q[3]
                    + t12 * q[1] * q[2]
                    + t13 * q[1] * q[3]
                    + t23 * q[2] * q[3]
            };
            for (pidx, &p) in self.protos_f64.iter().enumerate() {
                let [a, b, e, f] = p;
                dst[pidx] = [
                    eval_q([a, b, e, f]),
                    eval_q([-b, a, -f, e]),
                    eval_q([-e, f, a, -b]),
                    eval_q([-f, -e, b, a]),
                ];
            }
        };

        if threads <= 1 || chunks < 16 {
            for c in 0..chunks {
                fill_chunk(c, &mut out[c * num_protos..(c + 1) * num_protos]);
            }
        } else {
            let chunks_per_t = (chunks + threads - 1) / threads;
            std::thread::scope(|s| {
                let mut rem = out.as_mut_slice();
                let mut c0 = 0usize;
                while c0 < chunks {
                    let cnt = (chunks - c0).min(chunks_per_t);
                    let (part, next) = rem.split_at_mut(cnt * num_protos);
                    rem = next;
                    let start = c0;
                    s.spawn(move || {
                        for lc in 0..cnt {
                            fill_chunk(
                                start + lc,
                                &mut part[lc * num_protos..(lc + 1) * num_protos],
                            );
                        }
                    });
                    c0 += cnt;
                }
            });
        }
        out
    }
}

/// Quantize a weight matrix `w` (`rows x cols`, `cols % 256 == 0`) with backward Viterbi-LDLQ
/// and `m`-tap survivor-path error feedback (single-threaded).
pub fn quantize_matrix_trellis_ldlq(
    w: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    cfg: &TrellisPtqConfig,
) -> (TrellisLayer, PtqMetrics) {
    quantize_matrix_trellis_ldlq_par(w, rows, cols, hessian, cfg, 1)
}

/// Multi-threaded backward Viterbi-LDLQ quantization across `num_threads` CPU cores.
pub fn quantize_matrix_trellis_ldlq_par(
    w: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    cfg: &TrellisPtqConfig,
    num_threads: usize,
) -> (TrellisLayer, PtqMetrics) {
    let layer = quantize_matrix_trellis_ldlq_layer_par(w, rows, cols, hessian, cfg, num_threads);
    let metrics = layer.eval_hessian_sqnr(w, hessian);
    (layer, metrics)
}

/// Multi-threaded backward Viterbi-LDLQ returning [`TrellisLayer`] directly (skipping the
/// `O(rows * cols^2)` diagnostic Hessian-SQNR evaluation pass).
pub fn quantize_matrix_trellis_ldlq_layer_par(
    w: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    cfg: &TrellisPtqConfig,
    num_threads: usize,
) -> TrellisLayer {
    let prepared = hessian.map(|h| {
        TrellisPreparedHessian::prepare(h, cols, cfg.incoherence, cfg.damp_ratio, num_threads)
    });
    quantize_matrix_trellis_ldlq_prepared_par(w, rows, cols, prepared.as_ref(), cfg, num_threads)
}

/// Multi-threaded backward Viterbi-LDLQ using an optional pre-factorized [`TrellisPreparedHessian`].
pub fn quantize_matrix_trellis_ldlq_prepared_par(
    w: &[f64],
    rows: usize,
    cols: usize,
    prepared: Option<&TrellisPreparedHessian>,
    cfg: &TrellisPtqConfig,
    num_threads: usize,
) -> TrellisLayer {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(
        cols % (TRELLIS_SUPERBLOCK_CHUNKS * 4),
        0,
        "cols ({cols}) must be a multiple of 256 (64 chunks per TrellisSuperBlock64)"
    );
    let chunks = cols / 4;
    let superblocks_per_row = chunks / TRELLIS_SUPERBLOCK_CHUNKS;
    let (group_chunks, num_groups) = cfg.resolve_groups(chunks);
    let threads = num_threads.max(1).min(rows.max(1));

    if let Some(prep) = prepared {
        assert_eq!(prep.cols, cols);
        assert_eq!(prep.incoherence, cfg.incoherence);
    }

    // 1. Optional incoherence rotation of W
    let mut w_rot = w.to_vec();
    let mut in_signs = None;
    let mut out_signs = None;

    match cfg.incoherence {
        IncoherenceMode::None => {}
        IncoherenceMode::RightRht { block_size, seed } => {
            let signs = prepared
                .and_then(|p| p.in_signs.clone())
                .unwrap_or_else(|| generate_rht_signs(cols, seed));
            for r in 0..rows {
                apply_rht_forward_f64(&mut w_rot[r * cols..(r + 1) * cols], &signs, block_size);
            }
            in_signs = Some(signs);
        }
        IncoherenceMode::RightRhtPeriodic64 { mask } => {
            let signs = prepared
                .and_then(|p| p.in_signs.clone())
                .unwrap_or_else(|| generate_rht_signs_from_mask64(cols, mask));
            for r in 0..rows {
                apply_rht_forward_f64(&mut w_rot[r * cols..(r + 1) * cols], &signs, 64);
            }
            in_signs = Some(signs);
        }
        IncoherenceMode::TwoSidedRht {
            in_block_size,
            out_block_size,
            seed,
        } => {
            let is = prepared
                .and_then(|p| p.in_signs.clone())
                .unwrap_or_else(|| generate_rht_signs(cols, seed));
            let os = generate_rht_signs(rows, seed ^ 0xA5A5_5A5A_1234_5678);
            for r in 0..rows {
                apply_rht_forward_f64(&mut w_rot[r * cols..(r + 1) * cols], &is, in_block_size);
            }
            let mut col_buf = vec![0.0f64; rows];
            for c in 0..cols {
                for r in 0..rows {
                    col_buf[r] = w_rot[r * cols + c];
                }
                apply_rht_forward_f64(&mut col_buf, &os, out_block_size);
                for r in 0..rows {
                    w_rot[r * cols + c] = col_buf[r];
                }
            }
            in_signs = Some(is);
            out_signs = Some(os);
        }
    }

    // 2. Build codebook tables and precompute per-chunk 4x4 Hessian quadratic forms
    let tables = TrellisCodebookTables::new(cfg.trellis);
    let ldl_ref = prepared.map(|p| &p.ldl);
    let quad_d_vec = ldl_ref.map(|ldl| tables.precompute_quad_d(ldl, num_threads));
    let quad_d_ref = quad_d_vec.as_deref();

    // 3. Row-parallel backward Viterbi-LDLQ with survivor-path error feedback & group scale optimization
    let mut superblocks = vec![
        TrellisSuperBlock64 {
            config: cfg.trellis,
            scale: 0.0,
            payload: [0u8; TRELLIS_MAX_PAYLOAD_BYTES],
        };
        rows * superblocks_per_row
    ];
    let mut group_scales = vec![0.0f64; rows * num_groups];

    let quant_row_range = |r_start: usize,
                           r_end: usize,
                           sb_slice: &mut [TrellisSuperBlock64],
                           sc_slice: &mut [f64]| {
        let mut u_buf = vec![[0.0f64; 4]; chunks];
        let mut w_chunks = vec![[0.0f64; 4]; chunks];
        let mut u_work = vec![[0.0f64; 4]; group_chunks];
        let mut a_group = vec![[0.0f64; 4]; group_chunks];
        let mut b_group = vec![[0.0f64; 4]; group_chunks];
        let mut cand_codes = vec![0u16; group_chunks];
        let mut cand_dec = vec![[0i8; 4]; group_chunks];
        let mut best_codes = vec![0u16; group_chunks];
        let mut best_dec = vec![[0i8; 4]; group_chunks];
        let mut row_codes = vec![0u16; chunks];
        let lb = cfg.trellis.rate.lane_bytes();

        for local_r in 0..(r_end - r_start) {
            let r = r_start + local_r;
            let w_row = &w_rot[r * cols..(r + 1) * cols];
            for c in 0..chunks {
                let v = [
                    w_row[4 * c],
                    w_row[4 * c + 1],
                    w_row[4 * c + 2],
                    w_row[4 * c + 3],
                ];
                w_chunks[c] = v;
                u_buf[c] = v;
            }

            let row_sc = &mut sc_slice[local_r * num_groups..(local_r + 1) * num_groups];

            // Process scale groups strictly backward: g = num_groups - 1 ..= 0
            for g in (0..num_groups).rev() {
                let g_start = g * group_chunks;
                let g_end = g_start + group_chunks;
                let group_lanes = group_chunks / TRELLIS_SUB_CHUNKS;

                // Compute Hessian-weighted RMS of inter-group compensated targets u_buf[g_start..g_end]
                let mut sig_d = 0.0f64;
                let mut tr_d = 0.0f64;
                if let Some(ldl) = ldl_ref {
                    for lc in 0..group_chunks {
                        let dc = &ldl.d_blocks[g_start + lc];
                        let u = u_buf[g_start + lc];
                        sig_d += quad_form_sym4(dc, u);
                        tr_d += dc[0][0] + dc[1][1] + dc[2][2] + dc[3][3];
                    }
                } else {
                    for lc in 0..group_chunks {
                        let u = u_buf[g_start + lc];
                        sig_d += dot4(u, u);
                        tr_d += 4.0;
                    }
                }

                let rms = (sig_d / tr_d.max(1e-30)).sqrt();
                if rms <= 1e-18 {
                    row_sc[g] = 0.0;
                    for c in g_start..g_end {
                        row_codes[c] = 0;
                    }
                    // Finalized error is w_chunks[c] - 0 = w_chunks[c]
                    if let Some(ldl) = ldl_ref {
                        propagate_block_errors_backward(ldl, &w_chunks[g_start..g_end], g_start, &mut u_buf);
                    }
                    continue;
                }

                // Precompute exact intra-group target a_group[t] = u_buf[g_start + t] + sum_{k > t} L^T w_{g_start + k}
                if let Some(ldl) = ldl_ref {
                    for lc in 0..group_chunks {
                        a_group[lc] = u_buf[g_start + lc];
                    }
                    for k in 1..group_chunks {
                        let wk = w_chunks[g_start + k];
                        let j = g_start + k;
                        for lc in 0..k {
                            let ljk = ldl.l_block(j, g_start + lc);
                            add_mat_t_vec4(&mut a_group[lc], ljk, wk);
                        }
                    }
                } else {
                    a_group.copy_from_slice(&u_buf[g_start..g_end]);
                }

                let s_init = rms * tables.unit_scale;
                let mut best_scale = quantize_scale(s_init, cfg.scale_mode);
                let mut best_err = f64::INFINITY;

                let run_group_pass = |trial_scale: f64,
                                      u_work: &mut [[f64; 4]],
                                      cand_codes: &mut [u16],
                                      cand_dec: &mut [[i8; 4]],
                                      b_group: &mut [[f64; 4]]|
                 -> (f64, f64) {
                    u_work.copy_from_slice(&u_buf[g_start..g_end]);

                    // Quantize lanes inside group g strictly backward
                    for l_local in (0..group_lanes).rev() {
                        let lane_off = l_local * TRELLIS_SUB_CHUNKS;
                        let lane_global_start = g_start + lane_off;
                        let w_lane: &[[f64; 4]; 16] = w_chunks
                            [lane_global_start..lane_global_start + 16]
                            .try_into()
                            .unwrap();
                        let u_lane: &[[f64; 4]; 16] =
                            u_work[lane_off..lane_off + 16].try_into().unwrap();
                        let (l_codes, l_dec) = encode_lane_backward_viterbi_ldlq(
                            &tables,
                            w_lane,
                            u_lane,
                            ldl_ref,
                            quad_d_ref,
                            lane_global_start,
                            trial_scale,
                            cfg.feedback_taps,
                        );
                        cand_codes[lane_off..lane_off + 16].copy_from_slice(&l_codes);
                        cand_dec[lane_off..lane_off + 16].copy_from_slice(&l_dec);

                        // Propagate finalized intra-group inter-lane errors into earlier lanes of group g
                        if let Some(ldl) = ldl_ref {
                            if lane_off > 0 {
                                for t in 0..TRELLIS_SUB_CHUNKS {
                                    let q = l_dec[t];
                                    let wt = w_lane[t];
                                    let e = [
                                        wt[0] - trial_scale * (q[0] as f64),
                                        wt[1] - trial_scale * (q[1] as f64),
                                        wt[2] - trial_scale * (q[2] as f64),
                                        wt[3] - trial_scale * (q[3] as f64),
                                    ];
                                    let j = lane_global_start + t;
                                    for lc in 0..lane_off {
                                        let ljk = ldl.l_block(j, g_start + lc);
                                        add_mat_t_vec4(&mut u_work[lc], ljk, e);
                                    }
                                }
                            }
                        }
                    }

                    // Compute exact intra-group optimal scale for cand_dec under true group Hessian
                    for lc in 0..group_chunks {
                        let q = cand_dec[lc];
                        b_group[lc] = [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64];
                    }
                    if let Some(ldl) = ldl_ref {
                        for k in 1..group_chunks {
                            let q = cand_dec[k];
                            let qf = [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64];
                            let j = g_start + k;
                            for lc in 0..k {
                                let ljk = ldl.l_block(j, g_start + lc);
                                add_mat_t_vec4(&mut b_group[lc], ljk, qf);
                            }
                        }
                    }

                    let mut num = 0.0f64;
                    let mut den = 0.0f64;
                    if let Some(ldl) = ldl_ref {
                        for lc in 0..group_chunks {
                            let dc = &ldl.d_blocks[g_start + lc];
                            let db = matvec_sym4(dc, b_group[lc]);
                            num += dot4(a_group[lc], db);
                            den += dot4(b_group[lc], db);
                        }
                    } else {
                        for lc in 0..group_chunks {
                            num += dot4(a_group[lc], b_group[lc]);
                            den += dot4(b_group[lc], b_group[lc]);
                        }
                    }

                    let eval_scale = |s: f64| -> f64 {
                        let mut err = 0.0f64;
                        if let Some(ldl) = ldl_ref {
                            for lc in 0..group_chunks {
                                let dc = &ldl.d_blocks[g_start + lc];
                                let a = a_group[lc];
                                let b = b_group[lc];
                                let diff = [
                                    a[0] - s * b[0],
                                    a[1] - s * b[1],
                                    a[2] - s * b[2],
                                    a[3] - s * b[3],
                                ];
                                err += quad_form_sym4(dc, diff);
                            }
                        } else {
                            for lc in 0..group_chunks {
                                let a = a_group[lc];
                                let b = b_group[lc];
                                let d0 = a[0] - s * b[0];
                                let d1 = a[1] - s * b[1];
                                let d2 = a[2] - s * b[2];
                                let d3 = a[3] - s * b[3];
                                err += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
                            }
                        }
                        err
                    };

                    if matches!(
                        cfg.scale_mode,
                        ScaleMode::PowerOfTwo | ScaleMode::GroupPowerOfTwo { .. }
                    ) {
                        (trial_scale, eval_scale(trial_scale))
                    } else if den > 1e-24 && num > 0.0 {
                        let s_opt = quantize_scale(num / den, cfg.scale_mode);
                        let e_opt = eval_scale(s_opt);
                        let e_cur = eval_scale(trial_scale);
                        if e_opt <= e_cur {
                            (s_opt, e_opt)
                        } else {
                            (trial_scale, e_cur)
                        }
                    } else {
                        (trial_scale, eval_scale(trial_scale))
                    }
                };

                match cfg.scale_mode {
                    ScaleMode::PowerOfTwo | ScaleMode::GroupPowerOfTwo { .. } => {
                        let e0 = s_init.log2().round() as i32;
                        for de in -2..=2 {
                            let s_cand = 2.0f64.powi(e0 + de);
                            let (s_eval, err) = run_group_pass(
                                s_cand,
                                &mut u_work,
                                &mut cand_codes,
                                &mut cand_dec,
                                &mut b_group,
                            );
                            if err < best_err {
                                best_err = err;
                                best_scale = s_eval;
                                best_codes.copy_from_slice(&cand_codes);
                                best_dec.copy_from_slice(&cand_dec);
                            }
                        }
                    }
                    ScaleMode::RowFloat | ScaleMode::GroupFloat { .. } => {
                        let mut cur_s = quantize_scale(s_init, cfg.scale_mode);
                        let iters = cfg.scale_iters.max(1);
                        for iter in 0..iters {
                            let (s_opt, err) = run_group_pass(
                                cur_s,
                                &mut u_work,
                                &mut cand_codes,
                                &mut cand_dec,
                                &mut b_group,
                            );
                            if err < best_err {
                                best_err = err;
                                best_scale = s_opt;
                                best_codes.copy_from_slice(&cand_codes);
                                best_dec.copy_from_slice(&cand_dec);
                            }
                            if iter + 1 < iters {
                                if (s_opt - cur_s).abs() <= 1e-4 * cur_s.abs().max(1e-12) {
                                    break;
                                }
                                cur_s = s_opt;
                            }
                        }
                    }
                }

                row_sc[g] = best_scale;
                row_codes[g_start..g_end].copy_from_slice(&best_codes);

                // Propagate finalized group errors backward into all earlier groups 0..g_start
                if let Some(ldl) = ldl_ref {
                    if g_start > 0 {
                        let mut g_errs = vec![[0.0f64; 4]; group_chunks];
                        for lc in 0..group_chunks {
                            let wt = w_chunks[g_start + lc];
                            let q = best_dec[lc];
                            g_errs[lc] = [
                                wt[0] - best_scale * (q[0] as f64),
                                wt[1] - best_scale * (q[1] as f64),
                                wt[2] - best_scale * (q[2] as f64),
                                wt[3] - best_scale * (q[3] as f64),
                            ];
                        }
                        propagate_block_errors_backward(ldl, &g_errs, g_start, &mut u_buf);
                    }
                }
            }

            // Pack all row codes into contiguous TrellisSuperBlock64 structs
            let row_sbs = &mut sb_slice
                [local_r * superblocks_per_row..(local_r + 1) * superblocks_per_row];
            for sb_idx in 0..superblocks_per_row {
                let mut payload = [0u8; TRELLIS_MAX_PAYLOAD_BYTES];
                let sb_chunk_base = sb_idx * TRELLIS_SUPERBLOCK_CHUNKS;
                for lane in 0..TRELLIS_LANES {
                    let lane_chunk_base = sb_chunk_base + lane * TRELLIS_SUB_CHUNKS;
                    let lane_codes: &[u16; 16] = row_codes
                        [lane_chunk_base..lane_chunk_base + TRELLIS_SUB_CHUNKS]
                        .try_into()
                        .unwrap();
                    pack_subtrellis_16(
                        cfg.trellis.rate,
                        lane_codes,
                        &mut payload[lane * lb..(lane + 1) * lb],
                    );
                }
                let sb_scale = row_sc[sb_chunk_base / group_chunks] as f32;
                row_sbs[sb_idx] = TrellisSuperBlock64 {
                    config: cfg.trellis,
                    scale: sb_scale,
                    payload,
                };
            }
        }
    };

    if threads <= 1 || rows < 4 {
        quant_row_range(0, rows, &mut superblocks, &mut group_scales);
    } else {
        let rows_per_t = (rows + threads - 1) / threads;
        std::thread::scope(|s| {
            let mut sb_rem = superblocks.as_mut_slice();
            let mut sc_rem = group_scales.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < rows {
                let cnt = (rows - r0).min(rows_per_t);
                let (sb_part, sb_next) = sb_rem.split_at_mut(cnt * superblocks_per_row);
                let (sc_part, sc_next) = sc_rem.split_at_mut(cnt * num_groups);
                sb_rem = sb_next;
                sc_rem = sc_next;
                let start = r0;
                let end = r0 + cnt;
                s.spawn(move || quant_row_range(start, end, sb_part, sc_part));
                r0 = end;
            }
        });
    }

    TrellisLayer {
        rows,
        cols,
        chunks,
        superblocks_per_row,
        trellis: cfg.trellis,
        superblocks,
        group_chunks,
        num_groups,
        group_scales,
        scale_mode: cfg.scale_mode,
        in_signs,
        out_signs,
        incoherence: cfg.incoherence,
    }
}

/// Exact backward Viterbi-LDLQ dynamic programming (`t = 15 -> 0`) on one 16-chunk sub-trellis
/// lane with `m`-tap survivor-path error feedback (`m in {0, 2, 4}`, up to `15`).
///
/// Guarantees a valid open-trellis path starting strictly at `s_0 = 0` that decodes bit-for-bit
/// via [`BetaTrellisCodebook::decode_subtrellis_codes`].
fn encode_lane_backward_viterbi_ldlq(
    tables: &TrellisCodebookTables,
    w_lane: &[[f64; 4]; 16],
    u_lane: &[[f64; 4]; 16],
    ldl: Option<&Block4Ldl>,
    quad_d_all: Option<&[[f64; 4]]>,
    lane_start: usize,
    scale: f64,
    feedback_taps: usize,
) -> ([u16; 16], [[i8; 4]; 16]) {
    let cfg = tables.config;
    let s_n = cfg.num_states;
    let b_in = cfg.branch_bits() as usize;
    let b_n = cfg.num_branches();
    let rt_bits = cfg.rate.trellis_bits() as usize;
    let cs = cfg.coset_size();
    let mask = s_n - 1;
    let num_protos = cfg.num_prototypes();

    if scale <= 1e-18 {
        let codes = [0u16; 16];
        let mut decoded = [[0i8; 4]; 16];
        let mut s = 0usize;
        for t in 0..16 {
            let pidx = s << rt_bits;
            decoded[t] = q8_mul_i8(0, tables.protos_i8[pidx]);
            s = cfg.next_state(s, 0);
        }
        return (codes, decoded);
    }

    let m = if ldl.is_some() {
        feedback_taps.min(MAX_TRELLIS_FEEDBACK_TAPS)
    } else {
        0
    };
    let sc2 = scale * scale;
    let two_sc = 2.0 * scale;

    // Backward DP state: at step t, dp_next[ns] is optimal suffix cost for chunks (t+1)..16 from state ns.
    let mut dp_next = [0.0f64; 32];
    let mut dp_cur = [f64::INFINITY; 32];

    // Survivor m-tap error feedback rings: err_tail_next[ns][k] holds e_{t+1+k} along ns's survivor path.
    let mut err_tail_next = [[[0.0f64; 4]; MAX_TRELLIS_FEEDBACK_TAPS]; 32];
    let mut err_tail_cur = [[[0.0f64; 4]; MAX_TRELLIS_FEEDBACK_TAPS]; 32];

    let mut choice_code = [[0u16; 32]; 16];
    let mut choice_next = [[0u8; 32]; 16];

    // Per-next_state precomputed Q_8-rotated gradient vectors y = D_c * v_t(next_s) and base costs.
    let mut yq0 = [[0.0f64; 4]; 32];
    let mut yq1 = [[0.0f64; 4]; 32];
    let mut yq2 = [[0.0f64; 4]; 32];
    let mut yq3 = [[0.0f64; 4]; 32];
    let mut base_cost = [0.0f64; 32];

    for t in (0..16).rev() {
        let c = lane_start + t;
        let k_max = m.min(15 - t);
        let s_limit = if t == 0 { 1 } else { s_n };

        // 1. Precompute survivor-compensated target v_t(ns) and y = D_c * v_t(ns) for each next_s
        if k_max == 0 {
            let v = u_lane[t];
            let (y, vdv) = if let Some(ldl_ref) = ldl {
                let dc = &ldl_ref.d_blocks[c];
                let yv = matvec_sym4(dc, v);
                (yv, dot4(v, yv))
            } else {
                (v, dot4(v, v))
            };
            let q0 = y;
            let q1 = [y[1], -y[0], y[3], -y[2]];
            let q2 = [y[2], -y[3], -y[0], y[1]];
            let q3 = [y[3], y[2], -y[1], -y[0]];
            for ns in 0..s_n {
                yq0[ns] = q0;
                yq1[ns] = q1;
                yq2[ns] = q2;
                yq3[ns] = q3;
                base_cost[ns] = dp_next[ns] + vdv;
            }
        } else {
            let ldl_ref = ldl.unwrap();
            let dc = &ldl_ref.d_blocks[c];
            let mut l_mats: [&[[f64; 4]; 4]; MAX_TRELLIS_FEEDBACK_TAPS] = [dc; MAX_TRELLIS_FEEDBACK_TAPS];
            for k in 0..k_max {
                l_mats[k] = ldl_ref.l_block(c + 1 + k, c);
            }
            for ns in 0..s_n {
                let mut v = u_lane[t];
                for k in 0..k_max {
                    add_mat_t_vec4(&mut v, l_mats[k], err_tail_next[ns][k]);
                }
                let y = matvec_sym4(dc, v);
                let vdv = dot4(v, y);
                yq0[ns] = y;
                yq1[ns] = [y[1], -y[0], y[3], -y[2]];
                yq2[ns] = [y[2], -y[3], -y[0], y[1]];
                yq3[ns] = [y[3], y[2], -y[1], -y[0]];
                base_cost[ns] = dp_next[ns] + vdv;
            }
        }

        // 2. Evaluate all outgoing transitions (s, br, idx, q8) -> next_s
        if let Some(qd_all) = quad_d_all {
            let quad_d_c = &qd_all[c * num_protos..(c + 1) * num_protos];
            for s in 0..s_limit {
                let s_base = s << rt_bits;
                let sh = (s << b_in) & mask;
                let mut best_total = f64::INFINITY;
                let mut best_code = 0u16;
                let mut best_ns = 0usize;
                let mut best_pidx = 0usize;

                for br in 0..b_n {
                    let ns = (sh | br) & mask;
                    let b_cost = base_cost[ns];
                    let q0 = yq0[ns];
                    let q1 = yq1[ns];
                    let q2 = yq2[ns];
                    let q3 = yq3[ns];

                    let mut edge_best = f64::INFINITY;
                    let mut edge_tcode = 0usize;
                    let mut edge_u = 0u8;
                    let mut edge_pidx = 0usize;

                    for idx in 0..cs {
                        let t_code = (idx << b_in) | br;
                        let pidx = s_base | t_code;
                        let p = tables.protos_f64[pidx];
                        let qd = quad_d_c[pidx];

                        let d0 = q0[0] * p[0] + q0[1] * p[1] + q0[2] * p[2] + q0[3] * p[3];
                        let d1 = q1[0] * p[0] + q1[1] * p[1] + q1[2] * p[2] + q1[3] * p[3];
                        let d2 = q2[0] * p[0] + q2[1] * p[1] + q2[2] * p[2] + q2[3] * p[3];
                        let d3 = q3[0] * p[0] + q3[1] * p[1] + q3[2] * p[2] + q3[3] * p[3];

                        let c0 = sc2 * qd[0] - two_sc * d0.abs();
                        let c1 = sc2 * qd[1] - two_sc * d1.abs();
                        let c2 = sc2 * qd[2] - two_sc * d2.abs();
                        let c3 = sc2 * qd[3] - two_sc * d3.abs();

                        let (c01, u01) = if c0 <= c1 {
                            (c0, if d0 >= 0.0 { 0u8 } else { 4u8 })
                        } else {
                            (c1, if d1 >= 0.0 { 1u8 } else { 5u8 })
                        };
                        let (c23, u23) = if c2 <= c3 {
                            (c2, if d2 >= 0.0 { 2u8 } else { 6u8 })
                        } else {
                            (c3, if d3 >= 0.0 { 3u8 } else { 7u8 })
                        };
                        let (mc, mu) = if c01 <= c23 { (c01, u01) } else { (c23, u23) };

                        if mc < edge_best {
                            edge_best = mc;
                            edge_tcode = t_code;
                            edge_u = mu;
                            edge_pidx = pidx;
                        }
                    }

                    let cand = b_cost + edge_best;
                    if cand < best_total {
                        best_total = cand;
                        best_code = ((edge_tcode as u16) << 3) | (edge_u as u16);
                        best_ns = ns;
                        best_pidx = edge_pidx;
                    }
                }

                dp_cur[s] = best_total;
                choice_code[t][s] = best_code;
                choice_next[t][s] = best_ns as u8;

                if m > 0 && t > 0 {
                    let q_i8 = q8_mul_i8((best_code & 7) as u8, tables.protos_i8[best_pidx]);
                    let wt = w_lane[t];
                    err_tail_cur[s][0] = [
                        wt[0] - scale * (q_i8[0] as f64),
                        wt[1] - scale * (q_i8[1] as f64),
                        wt[2] - scale * (q_i8[2] as f64),
                        wt[3] - scale * (q_i8[3] as f64),
                    ];
                    let shift_cnt = (m - 1).min(15 - t);
                    for k in 0..shift_cnt {
                        err_tail_cur[s][k + 1] = err_tail_next[best_ns][k];
                    }
                }
            }
        } else {
            // Euclidean D_c = I_4 fast path (all Q_8 rotations share identical squared norm)
            let q0 = yq0[0];
            let q1 = yq1[0];
            let q2 = yq2[0];
            let q3 = yq3[0];
            for s in 0..s_limit {
                let s_base = s << rt_bits;
                let sh = (s << b_in) & mask;
                let mut best_total = f64::INFINITY;
                let mut best_code = 0u16;
                let mut best_ns = 0usize;

                for br in 0..b_n {
                    let ns = (sh | br) & mask;
                    let b_cost = base_cost[ns];
                    let mut edge_best = f64::INFINITY;
                    let mut edge_tcode = 0usize;
                    let mut edge_u = 0u8;

                    for idx in 0..cs {
                        let t_code = (idx << b_in) | br;
                        let pidx = s_base | t_code;
                        let p = tables.protos_f64[pidx];

                        let d0 = q0[0] * p[0] + q0[1] * p[1] + q0[2] * p[2] + q0[3] * p[3];
                        let d1 = q1[0] * p[0] + q1[1] * p[1] + q1[2] * p[2] + q1[3] * p[3];
                        let d2 = q2[0] * p[0] + q2[1] * p[1] + q2[2] * p[2] + q2[3] * p[3];
                        let d3 = q3[0] * p[0] + q3[1] * p[1] + q3[2] * p[2] + q3[3] * p[3];

                        let a0 = d0.abs();
                        let a1 = d1.abs();
                        let a2 = d2.abs();
                        let a3 = d3.abs();
                        let (a01, u01) = if a0 >= a1 {
                            (a0, if d0 >= 0.0 { 0u8 } else { 4u8 })
                        } else {
                            (a1, if d1 >= 0.0 { 1u8 } else { 5u8 })
                        };
                        let (a23, u23) = if a2 >= a3 {
                            (a2, if d2 >= 0.0 { 2u8 } else { 6u8 })
                        } else {
                            (a3, if d3 >= 0.0 { 3u8 } else { 7u8 })
                        };
                        let (best_a, best_u) = if a01 >= a23 { (a01, u01) } else { (a23, u23) };

                        let mc = sc2 * tables.norms2_f64[pidx] - two_sc * best_a;
                        if mc < edge_best {
                            edge_best = mc;
                            edge_tcode = t_code;
                            edge_u = best_u;
                        }
                    }

                    let cand = b_cost + edge_best;
                    if cand < best_total {
                        best_total = cand;
                        best_code = ((edge_tcode as u16) << 3) | (edge_u as u16);
                        best_ns = ns;
                    }
                }

                dp_cur[s] = best_total;
                choice_code[t][s] = best_code;
                choice_next[t][s] = best_ns as u8;
            }
        }

        for s in 0..s_limit {
            dp_next[s] = dp_cur[s];
        }
        if m > 0 && t > 0 {
            let keep = m.min(16 - t);
            for s in 0..s_limit {
                for k in 0..keep {
                    err_tail_next[s][k] = err_tail_cur[s][k];
                }
            }
        }
    }

    // 3. Forward readout strictly from s_0 = 0 (zero state-bit overhead!)
    let mut codes = [0u16; 16];
    let mut decoded = [[0i8; 4]; 16];
    let mut s = 0usize;
    for t in 0..16 {
        let code = choice_code[t][s];
        let ns = choice_next[t][s] as usize;
        let t_code = (code >> 3) as usize;
        let pidx = (s << rt_bits) | t_code;
        debug_assert_eq!(cfg.next_state(s, t_code & (b_n - 1)), ns);
        codes[t] = code;
        decoded[t] = q8_mul_i8((code & 7) as u8, tables.protos_i8[pidx]);
        s = ns;
    }
    (codes, decoded)
}

#[inline]
fn propagate_block_errors_backward(
    ldl: &Block4Ldl,
    errs: &[[f64; 4]],
    block_start: usize,
    u_buf: &mut [[f64; 4]],
) {
    // Outer loop over j accesses ldl.l_blocks[j * chunks + c] contiguously across c in 0..block_start.
    for (offset, &ej) in errs.iter().enumerate() {
        let j = block_start + offset;
        for c in 0..block_start {
            let ljc = ldl.l_block(j, c);
            add_mat_t_vec4(&mut u_buf[c], ljc, ej);
        }
    }
}

#[inline]
fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn matvec_sym4(m: &[[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2] + m[0][3] * v[3],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2] + m[1][3] * v[3],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2] + m[2][3] * v[3],
        m[3][0] * v[0] + m[3][1] * v[1] + m[3][2] * v[2] + m[3][3] * v[3],
    ]
}

#[inline]
fn quad_form_sym4(m: &[[f64; 4]; 4], v: [f64; 4]) -> f64 {
    dot4(v, matvec_sym4(m, v))
}

#[inline]
fn add_mat_t_vec4(dst: &mut [f64; 4], l: &[[f64; 4]; 4], e: [f64; 4]) {
    dst[0] += l[0][0] * e[0] + l[1][0] * e[1] + l[2][0] * e[2] + l[3][0] * e[3];
    dst[1] += l[0][1] * e[0] + l[1][1] * e[1] + l[2][1] * e[2] + l[3][1] * e[3];
    dst[2] += l[0][2] * e[0] + l[1][2] * e[1] + l[2][2] * e[2] + l[3][2] * e[3];
    dst[3] += l[0][3] * e[0] + l[1][3] * e[1] + l[2][3] * e[2] + l[3][3] * e[3];
}

/// Quantize a scalar group scale to exact target storage precision so `TrellisSuperBlock64::scale`
/// and `TrellisLayer::group_scales` match bit-for-bit.
#[inline]
fn quantize_scale(s: f64, mode: ScaleMode) -> f64 {
    if s <= 0.0 || !s.is_finite() {
        return 0.0;
    }
    match mode {
        ScaleMode::GroupFloat { .. } => round_f16(s).max(1e-7),
        ScaleMode::RowFloat => (s as f32) as f64,
        ScaleMode::PowerOfTwo | ScaleMode::GroupPowerOfTwo { .. } => {
            2.0f64.powi(s.log2().round() as i32)
        }
    }
}

/// Round to IEEE 754 binary16 precision (exact representable subset of `f32` and `f64`).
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

/// Evaluate exact Hessian-weighted SQNR `10 * log10(tr(W H W^T) / tr((W - W_hat) H (W - W_hat)^T))`.
pub fn eval_hessian_sqnr_dense(
    w_orig: &[f64],
    w_hat: &[f64],
    rows: usize,
    cols: usize,
    h: &[f64],
) -> f64 {
    assert_eq!(w_orig.len(), rows * cols);
    assert_eq!(w_hat.len(), rows * cols);
    assert_eq!(h.len(), cols * cols);

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(rows.max(1));

    let eval_range = |r_start: usize, r_end: usize| -> (f64, f64) {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut e_row = vec![0.0f64; cols];
        for r in r_start..r_end {
            let wr = &w_orig[r * cols..(r + 1) * cols];
            let wh = &w_hat[r * cols..(r + 1) * cols];
            for j in 0..cols {
                e_row[j] = wr[j] - wh[j];
            }
            for i in 0..cols {
                let hrow = &h[i * cols..(i + 1) * cols];
                let mut sw = 0.0;
                let mut se = 0.0;
                for j in 0..cols {
                    let hij = hrow[j];
                    sw += hij * wr[j];
                    se += hij * e_row[j];
                }
                sig += wr[i] * sw;
                err += e_row[i] * se;
            }
        }
        (sig, err)
    };

    let (total_sig, total_err) = if threads <= 1 || rows < 16 || cols < 128 {
        eval_range(0, rows)
    } else {
        let rows_per_t = (rows + threads - 1) / threads;
        let mut partials = vec![(0.0f64, 0.0f64); threads];
        std::thread::scope(|s| {
            let mut rest = partials.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < rows {
                let cnt = (rows - r0).min(rows_per_t);
                let (slot, next) = rest.split_at_mut(1);
                rest = next;
                let start = r0;
                let end = r0 + cnt;
                s.spawn(move || {
                    slot[0] = eval_range(start, end);
                });
                r0 = end;
            }
        });
        partials
            .into_iter()
            .fold((0.0, 0.0), |(sa, ea), (sb, eb)| (sa + sb, ea + eb))
    };

    10.0 * (total_sig / total_err.max(1e-30)).log10()
}

/// Evaluate an un-trellised 4D polytope LUT (`F24_LUT` = `Td-24` or `F600_LUT` = `Td-600`) using
/// exact Block-4 `L D L^T` error diffusion, exact full-4x4 `D_c` metric search, and exact
/// intra-group FP16 scale optimization (apples-to-apples baseline for `BetaTrellis` Viterbi-LDLQ).
pub fn quantize_matrix_polytope_ldlq_par(
    codebook: &[[i8; 4]],
    w: &[f64],
    rows: usize,
    cols: usize,
    prepared: &TrellisPreparedHessian,
    group_chunks: usize,
    scale_iters: usize,
    num_threads: usize,
) -> (Vec<f64>, PtqMetrics) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(prepared.cols, cols);
    let chunks = cols / 4;
    assert_eq!(chunks % group_chunks, 0);
    let num_groups = chunks / group_chunks;

    let cb_f64: Vec<[f64; 4]> = codebook
        .iter()
        .map(|v| [v[0] as f64, v[1] as f64, v[2] as f64, v[3] as f64])
        .collect();
    let cb_rms = (cb_f64
        .iter()
        .map(|v| dot4(*v, *v) * 0.25)
        .sum::<f64>()
        / (cb_f64.len() as f64))
        .sqrt();
    let n_cb = cb_f64.len();

    // Rotate W identically to prepared Hessian
    let mut w_rot = w.to_vec();
    match prepared.incoherence {
        IncoherenceMode::None => {}
        IncoherenceMode::RightRht { block_size, .. } => {
            let signs = prepared.in_signs.as_ref().unwrap();
            for r in 0..rows {
                apply_rht_forward_f64(&mut w_rot[r * cols..(r + 1) * cols], signs, block_size);
            }
        }
        IncoherenceMode::RightRhtPeriodic64 { .. } => {
            let signs = prepared.in_signs.as_ref().unwrap();
            for r in 0..rows {
                apply_rht_forward_f64(&mut w_rot[r * cols..(r + 1) * cols], signs, 64);
            }
        }
        IncoherenceMode::TwoSidedRht { .. } => {
            panic!("quantize_matrix_polytope_ldlq_par does not support TwoSidedRht");
        }
    }

    // Precompute c_k^T D_c c_k for every (chunk, codeword)
    let ldl = &prepared.ldl;
    let mut quad_cb = vec![0.0f64; chunks * n_cb];
    for c in 0..chunks {
        let dc = &ldl.d_blocks[c];
        let dst = &mut quad_cb[c * n_cb..(c + 1) * n_cb];
        for (i, &q) in cb_f64.iter().enumerate() {
            dst[i] = quad_form_sym4(dc, q);
        }
    }

    let mut w_hat_rot = vec![0.0f64; rows * cols];
    let threads = num_threads.max(1).min(rows.max(1));

    let quant_range = |r_start: usize, r_end: usize, out_slice: &mut [f64]| {
        let mut w_chunks = vec![[0.0f64; 4]; chunks];
        let mut u_buf = vec![[0.0f64; 4]; chunks];
        let mut u_work = vec![[0.0f64; 4]; group_chunks];
        let mut a_group = vec![[0.0f64; 4]; group_chunks];
        let mut b_group = vec![[0.0f64; 4]; group_chunks];
        let mut cand_q = vec![[0.0f64; 4]; group_chunks];
        let mut best_q = vec![[0.0f64; 4]; group_chunks];

        for local_r in 0..(r_end - r_start) {
            let r = r_start + local_r;
            let wr = &w_rot[r * cols..(r + 1) * cols];
            for c in 0..chunks {
                let v = [wr[4 * c], wr[4 * c + 1], wr[4 * c + 2], wr[4 * c + 3]];
                w_chunks[c] = v;
                u_buf[c] = v;
            }
            let row_out = &mut out_slice[local_r * cols..(local_r + 1) * cols];

            for g in (0..num_groups).rev() {
                let g_start = g * group_chunks;
                let mut sig_d = 0.0;
                let mut tr_d = 0.0;
                for lc in 0..group_chunks {
                    let dc = &ldl.d_blocks[g_start + lc];
                    sig_d += quad_form_sym4(dc, u_buf[g_start + lc]);
                    tr_d += dc[0][0] + dc[1][1] + dc[2][2] + dc[3][3];
                }
                let rms = (sig_d / tr_d.max(1e-30)).sqrt();
                if rms <= 1e-18 {
                    propagate_block_errors_backward(
                        ldl,
                        &w_chunks[g_start..g_start + group_chunks],
                        g_start,
                        &mut u_buf,
                    );
                    continue;
                }

                for lc in 0..group_chunks {
                    a_group[lc] = u_buf[g_start + lc];
                }
                for k in 1..group_chunks {
                    let wk = w_chunks[g_start + k];
                    let j = g_start + k;
                    for lc in 0..k {
                        add_mat_t_vec4(&mut a_group[lc], ldl.l_block(j, g_start + lc), wk);
                    }
                }

                let mut cur_s = round_f16(rms / cb_rms).max(1e-7);
                let mut best_s = cur_s;
                let mut best_err = f64::INFINITY;
                let iters = scale_iters.max(1);

                for iter in 0..iters {
                    u_work.copy_from_slice(&u_buf[g_start..g_start + group_chunks]);
                    let sc2 = cur_s * cur_s;
                    let two_sc = 2.0 * cur_s;

                    for lc in (0..group_chunks).rev() {
                        let c = g_start + lc;
                        let dc = &ldl.d_blocks[c];
                        let v = u_work[lc];
                        let y = matvec_sym4(dc, v);
                        let q_c = &quad_cb[c * n_cb..(c + 1) * n_cb];

                        let mut bi = 0usize;
                        let mut bd = f64::INFINITY;
                        for (i, &q) in cb_f64.iter().enumerate() {
                            let d = sc2 * q_c[i] - two_sc * dot4(y, q);
                            if d < bd {
                                bd = d;
                                bi = i;
                            }
                        }
                        let q = cb_f64[bi];
                        cand_q[lc] = q;
                        let wt = w_chunks[c];
                        let e = [
                            wt[0] - cur_s * q[0],
                            wt[1] - cur_s * q[1],
                            wt[2] - cur_s * q[2],
                            wt[3] - cur_s * q[3],
                        ];
                        for prev in 0..lc {
                            add_mat_t_vec4(&mut u_work[prev], ldl.l_block(c, g_start + prev), e);
                        }
                    }

                    b_group.copy_from_slice(&cand_q);
                    for k in 1..group_chunks {
                        let qk = cand_q[k];
                        let j = g_start + k;
                        for lc in 0..k {
                            add_mat_t_vec4(&mut b_group[lc], ldl.l_block(j, g_start + lc), qk);
                        }
                    }

                    let mut num = 0.0;
                    let mut den = 0.0;
                    for lc in 0..group_chunks {
                        let dc = &ldl.d_blocks[g_start + lc];
                        let db = matvec_sym4(dc, b_group[lc]);
                        num += dot4(a_group[lc], db);
                        den += dot4(b_group[lc], db);
                    }
                    let s_opt = if den > 1e-24 && num > 0.0 {
                        round_f16(num / den).max(1e-7)
                    } else {
                        cur_s
                    };
                    let mut err = 0.0;
                    for lc in 0..group_chunks {
                        let dc = &ldl.d_blocks[g_start + lc];
                        let a = a_group[lc];
                        let b = b_group[lc];
                        let diff = [
                            a[0] - s_opt * b[0],
                            a[1] - s_opt * b[1],
                            a[2] - s_opt * b[2],
                            a[3] - s_opt * b[3],
                        ];
                        err += quad_form_sym4(dc, diff);
                    }
                    if err < best_err {
                        best_err = err;
                        best_s = s_opt;
                        best_q.copy_from_slice(&cand_q);
                    }
                    if iter + 1 < iters {
                        if (s_opt - cur_s).abs() <= 1e-4 * cur_s.abs().max(1e-12) {
                            break;
                        }
                        cur_s = s_opt;
                    }
                }

                for lc in 0..group_chunks {
                    let c = g_start + lc;
                    let q = best_q[lc];
                    row_out[4 * c] = q[0] * best_s;
                    row_out[4 * c + 1] = q[1] * best_s;
                    row_out[4 * c + 2] = q[2] * best_s;
                    row_out[4 * c + 3] = q[3] * best_s;
                }
                if g_start > 0 {
                    let mut g_errs = vec![[0.0f64; 4]; group_chunks];
                    for lc in 0..group_chunks {
                        let wt = w_chunks[g_start + lc];
                        let q = best_q[lc];
                        g_errs[lc] = [
                            wt[0] - best_s * q[0],
                            wt[1] - best_s * q[1],
                            wt[2] - best_s * q[2],
                            wt[3] - best_s * q[3],
                        ];
                    }
                    propagate_block_errors_backward(ldl, &g_errs, g_start, &mut u_buf);
                }
            }
        }
    };

    if threads <= 1 || rows < 4 {
        quant_range(0, rows, &mut w_hat_rot);
    } else {
        let rows_per_t = (rows + threads - 1) / threads;
        std::thread::scope(|s| {
            let mut rem = w_hat_rot.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < rows {
                let cnt = (rows - r0).min(rows_per_t);
                let (part, next) = rem.split_at_mut(cnt * cols);
                rem = next;
                let start = r0;
                let end = r0 + cnt;
                s.spawn(move || quant_range(start, end, part));
                r0 = end;
            }
        });
    }

    // Undo RHT rotation to original weight basis
    match prepared.incoherence {
        IncoherenceMode::None => {}
        IncoherenceMode::RightRht { block_size, .. } => {
            let signs = prepared.in_signs.as_ref().unwrap();
            for r in 0..rows {
                apply_rht_inverse_f64(&mut w_hat_rot[r * cols..(r + 1) * cols], signs, block_size);
            }
        }
        IncoherenceMode::RightRhtPeriodic64 { .. } => {
            let signs = prepared.in_signs.as_ref().unwrap();
            for r in 0..rows {
                apply_rht_inverse_f64(&mut w_hat_rot[r * cols..(r + 1) * cols], signs, 64);
            }
        }
        IncoherenceMode::TwoSidedRht { .. } => unreachable!(),
    }

    let mut sig_w = 0.0;
    let mut err_w = 0.0;
    for (&a, &b) in w.iter().zip(w_hat_rot.iter()) {
        sig_w += a * a;
        let d = a - b;
        err_w += d * d;
    }
    let weight_sqnr_db = 10.0 * (sig_w / err_w.max(1e-30)).log10();
    let base_bpw = (n_cb as f64).log2() / 4.0;
    let bits_per_weight = base_bpw + 16.0 / ((group_chunks * 4) as f64);

    let metrics = PtqMetrics {
        weight_sqnr_db,
        hessian_sqnr_db: weight_sqnr_db,
        bits_per_weight,
        zero_frac: 0.0,
    };
    (w_hat_rot, metrics)
}

#[cfg(test)]
mod tests {
    use super::*;
    use twindragon_core::{F24_LUT, F600_LUT};

    struct LcgRng(u64);
    impl LcgRng {
        fn new(seed: u64) -> Self {
            Self(seed)
        }
        fn next_u64(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0
        }
        fn next_gauss(&mut self) -> f64 {
            let u1 = (((self.next_u64() >> 11) as f64) + 0.5) / ((1u64 << 53) as f64);
            let u2 = ((self.next_u64() >> 11) as f64) / ((1u64 << 53) as f64);
            (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
        }
    }

    /// Generate realistic LLM MLP/attention weights and an anisotropic correlated activation Hessian
    /// (modeled after Inkling-2-Mini / Qwen3-1.7B: outlier channels + AR(1) + low-rank modes).
    fn make_llm_layer(rows: usize, cols: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        let mut rng = LcgRng::new(seed);
        let mut w = vec![0.0f64; rows * cols];
        for r in 0..rows {
            let row_scale = (0.18 * rng.next_gauss()).exp() * 0.04;
            for c in 0..cols {
                w[r * cols + c] = rng.next_gauss() * row_scale;
            }
        }

        // Anisotropic correlated Hessian H = (1/N) X^T X
        let n_samples = cols * 2;
        let rank = 12usize;
        let mut basis = vec![0.0f64; rank * cols];
        for k in 0..rank {
            let mode_amp = 2.4 / ((k + 1) as f64).powf(0.6);
            for j in 0..cols {
                basis[k * cols + j] = rng.next_gauss() * mode_amp / (cols as f64).sqrt();
            }
        }
        let mut ch_scale = vec![1.0f64; cols];
        for j in 0..cols {
            ch_scale[j] = if j % 37 == 0 {
                6.0
            } else if j % 13 == 0 {
                2.8
            } else {
                0.55 + 0.9 * (((j * 7) % 19) as f64 / 18.0)
            };
        }

        let mut h = vec![0.0f64; cols * cols];
        let mut x = vec![0.0f64; cols];
        let mut z_lr = vec![0.0f64; rank];
        for _ in 0..n_samples {
            for z in &mut z_lr {
                *z = rng.next_gauss();
            }
            let mut prev = 0.0f64;
            for j in 0..cols {
                let ar = 0.72 * prev + (1.0 - 0.72 * 0.72f64).sqrt() * rng.next_gauss();
                prev = ar;
                let mut lr = 0.0;
                for k in 0..rank {
                    lr += z_lr[k] * basis[k * cols + j];
                }
                x[j] = (ar + 3.0 * lr) * ch_scale[j];
            }
            for i in 0..cols {
                let xi = x[i];
                let hrow = &mut h[i * cols..(i + 1) * cols];
                for j in 0..cols {
                    hrow[j] += xi * x[j];
                }
            }
        }
        let inv_n = 1.0 / (n_samples as f64);
        for v in &mut h {
            *v *= inv_n;
        }
        (w, h)
    }

    #[test]
    fn verify_bitstream_decode_roundtrip_all_configs() {
        let (rows, cols) = (4, 256);
        let (w, h) = make_llm_layer(rows, cols, 0x1001_CAFE);

        for trellis in BetaTrellisConfig::ALL {
            let cb = BetaTrellisCodebook::new(trellis);
            for &(group_chunks, incoherence) in &[
                (64usize, IncoherenceMode::None),
                (
                    64usize,
                    IncoherenceMode::RightRhtPeriodic64 {
                        mask: TD_RHT64_SIGN_MASK,
                    },
                ),
                (
                    32usize,
                    IncoherenceMode::RightRhtPeriodic64 {
                        mask: TD_RHT64_SIGN_MASK,
                    },
                ),
            ] {
                let mut cfg = if group_chunks == 64 {
                    TrellisPtqConfig::g256(trellis, 4)
                } else {
                    TrellisPtqConfig::g128(trellis, 4)
                };
                cfg.incoherence = incoherence;

                let (layer, metrics) = quantize_matrix_trellis_ldlq(&w, rows, cols, Some(&h), &cfg);
                assert_eq!(layer.superblocks.len(), rows * (cols / 256));
                assert_eq!(layer.group_chunks, group_chunks);
                let expected_bpw = trellis.rate.base_bpw() + 16.0 / ((group_chunks * 4) as f64);
                assert!(
                    (layer.bits_per_weight() - expected_bpw).abs() < 1e-12,
                    "bpw mismatch for {trellis:?} G{}",
                    group_chunks * 4
                );
                assert!((metrics.bits_per_weight - expected_bpw).abs() < 1e-12);

                // Bit-for-bit verification of dequantize_rotated vs decode_superblock_64 * scale
                let deq_rot = layer.dequantize_rotated();
                for r in 0..rows {
                    for sb_idx in 0..layer.superblocks_per_row {
                        let sb = &layer.superblocks[r * layer.superblocks_per_row + sb_idx];
                        assert_eq!(sb.config, trellis);
                        assert_eq!(sb.payload_bytes().len(), trellis.superblock_payload_bytes());
                        if group_chunks == 64 {
                            assert_eq!(
                                sb.scale as f64,
                                layer.group_scales[r * layer.num_groups + sb_idx],
                                "G256 superblock scale must match group_scales bit-for-bit"
                            );
                        }
                        let dec_chunks = cb.decode_superblock_64(sb);
                        for lc in 0..64 {
                            let c = sb_idx * 64 + lc;
                            let sc = if group_chunks == 64 {
                                sb.scale as f64
                            } else {
                                layer.group_scales[r * layer.num_groups + (c / group_chunks)]
                            };
                            for m in 0..4 {
                                let expected = (dec_chunks[lc][m] as f64) * sc;
                                let got = deq_rot[r * cols + 4 * c + m];
                                assert_eq!(
                                    got.to_bits(),
                                    expected.to_bits(),
                                    "bit-exact decode mismatch for {trellis:?} r={r} c={c} m={m}"
                                );
                            }
                        }
                    }
                }

                // When incoherence == None, dequantize() must match dequantize_rotated() bit-for-bit
                if matches!(incoherence, IncoherenceMode::None) {
                    let deq = layer.dequantize();
                    assert_eq!(deq.len(), deq_rot.len());
                    for (a, b) in deq.iter().zip(deq_rot.iter()) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                }
            }
        }
    }

    #[test]
    fn verify_euclidean_backward_viterbi_matches_core_forward_viterbi() {
        let mut rng = LcgRng::new(0xBEEF_4321);
        let mut xs = [[0.0f32; 4]; 64];
        let mut w = vec![0.0f64; 256];
        for c in 0..64 {
            for m in 0..4 {
                let v = rng.next_gauss() as f32;
                xs[c][m] = v;
                w[4 * c + m] = v as f64;
            }
        }

        for trellis in [
            BetaTrellisConfig::new(BetaTrellisRate::Bpw150, 16).unwrap(),
            BetaTrellisConfig::new(BetaTrellisRate::Bpw200, 16).unwrap(),
            BetaTrellisConfig::new(BetaTrellisRate::Bpw250, 8).unwrap(),
        ] {
            let cb = BetaTrellisCodebook::new(trellis);
            let tables = TrellisCodebookTables::new(trellis);
            let scale = cb.default_unit_scale();

            let (_sb_fwd, mse_fwd) = cb.encode_superblock_64_with_scale(&xs, scale);

            let mut mse_bwd = 0.0f64;
            for lane in 0..4 {
                let mut lane_f64 = [[0.0f64; 4]; 16];
                for t in 0..16 {
                    for m in 0..4 {
                        lane_f64[t][m] = xs[lane * 16 + t][m] as f64;
                    }
                }
                let (codes, dec) = encode_lane_backward_viterbi_ldlq(
                    &tables,
                    &lane_f64,
                    &lane_f64,
                    None,
                    None,
                    lane * 16,
                    scale as f64,
                    0,
                );
                assert_eq!(cb.decode_subtrellis_codes(&codes), dec);
                for t in 0..16 {
                    for m in 0..4 {
                        let d = lane_f64[t][m] - (scale as f64) * (dec[t][m] as f64);
                        mse_bwd += d * d;
                    }
                }
            }
            assert!(
                (mse_bwd - mse_fwd).abs() < 1e-3,
                "Euclidean backward DP ({mse_bwd:.6}) should match core forward DP ({mse_fwd:.6}) for {trellis:?}"
            );
        }
    }

    #[test]
    fn verify_survivor_feedback_improves_over_m0_and_td600_ldlq() {
        let (rows, cols) = (48, 256);
        let (w, h) = make_llm_layer(rows, cols, 0x2026_0319);
        let incoh = IncoherenceMode::RightRhtPeriodic64 {
            mask: TD_RHT64_SIGN_MASK,
        };
        let prep = TrellisPreparedHessian::prepare(&h, cols, incoh, 0.01, 2);

        // 1. Td-600 (F600_LUT, 2.00 base bpw) + Block4Ldl baseline at G256
        let (w_hat_f600, _) =
            quantize_matrix_polytope_ldlq_par(&F600_LUT, &w, rows, cols, &prep, 64, 2, 2);
        let sqnr_f600 = eval_hessian_sqnr_dense(&w, &w_hat_f600, rows, cols, &h);

        // 2. Td-24 (F24_LUT, 1.50 base bpw) + Block4Ldl baseline at G256
        let (w_hat_f24, _) =
            quantize_matrix_polytope_ldlq_par(&F24_LUT, &w, rows, cols, &prep, 64, 2, 2);
        let sqnr_f24 = eval_hessian_sqnr_dense(&w, &w_hat_f24, rows, cols, &h);

        // 3. BetaTrellis 2.00 bpw S=16 across m in {0, 2, 4, 15} under RHT-64
        let cfg200 = BetaTrellisConfig::new(BetaTrellisRate::Bpw200, 16).unwrap();
        let run_m = |trellis: BetaTrellisConfig, m: usize| -> f64 {
            let cfg = TrellisPtqConfig::g256(trellis, m);
            let layer = quantize_matrix_trellis_ldlq_prepared_par(
                &w,
                rows,
                cols,
                Some(&prep),
                &cfg,
                2,
            );
            layer.eval_hessian_sqnr(&w, Some(&h)).hessian_sqnr_db
        };

        let s200_m0 = run_m(cfg200, 0);
        let s200_m2 = run_m(cfg200, 2);
        let s200_m4 = run_m(cfg200, 4);
        let s200_m15 = run_m(cfg200, MAX_TRELLIS_FEEDBACK_TAPS);

        assert!(
            s200_m2 > s200_m0 + 1.0,
            "2.00 bpw S=16: m=2 ({s200_m2:.3} dB) must strictly beat m=0 ({s200_m0:.3} dB)"
        );
        assert!(
            s200_m4 > s200_m2 + 0.8,
            "2.00 bpw S=16: m=4 ({s200_m4:.3} dB) must strictly beat m=2 ({s200_m2:.3} dB)"
        );
        assert!(
            s200_m15 > s200_m4 + 2.0,
            "2.00 bpw S=16: m=15 ({s200_m15:.3} dB) must capture full RHT-64 lane over m=4 ({s200_m4:.3} dB)"
        );
        assert!(
            s200_m15 > sqnr_f600 + 0.6,
            "2.00 bpw S=16 m=15 ({s200_m15:.3} dB) must beat Td-600 LDLQ ({sqnr_f600:.3} dB)"
        );

        // 4. BetaTrellis 1.50 bpw S=16 across m in {0, 2, 4, 15} vs Td-24 LDLQ
        let cfg150 = BetaTrellisConfig::new(BetaTrellisRate::Bpw150, 16).unwrap();
        let s150_m0 = run_m(cfg150, 0);
        let s150_m2 = run_m(cfg150, 2);
        let s150_m4 = run_m(cfg150, 4);
        let s150_m15 = run_m(cfg150, MAX_TRELLIS_FEEDBACK_TAPS);

        assert!(
            s150_m2 > s150_m0 + 1.0,
            "1.50 bpw S=16: m=2 ({s150_m2:.3} dB) must strictly beat m=0 ({s150_m0:.3} dB)"
        );
        assert!(
            s150_m4 > s150_m2 + 0.5,
            "1.50 bpw S=16: m=4 ({s150_m4:.3} dB) must strictly beat m=2 ({s150_m2:.3} dB)"
        );
        assert!(
            s150_m15 > s150_m4 + 2.0,
            "1.50 bpw S=16: m=15 ({s150_m15:.3} dB) must capture full RHT-64 lane over m=4 ({s150_m4:.3} dB)"
        );
        assert!(
            s150_m15 > sqnr_f24 + 0.6,
            "1.50 bpw S=16 m=15 ({s150_m15:.3} dB) must beat Td-24 LDLQ ({sqnr_f24:.3} dB)"
        );

        // 5. On locally-correlated AR(1) Hessian (no RHT-64 spread), even short-window m=2 and m=4
        // beat both m=0 and un-trellised Td-600 LDLQ!
        let mut h_ar = vec![0.0f64; cols * cols];
        for i in 0..cols {
            let si = 0.7 + 0.6 * ((i % 7) as f64 / 6.0);
            for j in 0..cols {
                let sj = 0.7 + 0.6 * ((j % 7) as f64 / 6.0);
                let dist = i.abs_diff(j) as i32;
                h_ar[i * cols + j] = si * sj * 0.78f64.powi(dist);
            }
        }
        let prep_ar = TrellisPreparedHessian::prepare(&h_ar, cols, IncoherenceMode::None, 0.01, 2);
        let (wh_f600_ar, _) =
            quantize_matrix_polytope_ldlq_par(&F600_LUT, &w, rows, cols, &prep_ar, 64, 2, 2);
        let sqnr_f600_ar = eval_hessian_sqnr_dense(&w, &wh_f600_ar, rows, cols, &h_ar);

        let run_ar = |m: usize| -> f64 {
            let mut cfg = TrellisPtqConfig::g256(cfg200, m);
            cfg.incoherence = IncoherenceMode::None;
            let layer = quantize_matrix_trellis_ldlq_prepared_par(
                &w,
                rows,
                cols,
                Some(&prep_ar),
                &cfg,
                2,
            );
            layer.eval_hessian_sqnr(&w, Some(&h_ar)).hessian_sqnr_db
        };
        let ar_m0 = run_ar(0);
        let ar_m2 = run_ar(2);
        let ar_m4 = run_ar(4);
        assert!(
            ar_m2 > ar_m0 + 0.5 && ar_m4 > ar_m2,
            "AR(1) Hessian: m=0 ({ar_m0:.3}) < m=2 ({ar_m2:.3}) < m=4 ({ar_m4:.3}) failed"
        );
        assert!(
            ar_m2 > sqnr_f600_ar + 0.4 && ar_m4 > sqnr_f600_ar + 0.5,
            "AR(1) Hessian: m=2 ({ar_m2:.3}) and m=4 ({ar_m4:.3}) must beat Td-600 LDLQ ({sqnr_f600_ar:.3})"
        );
    }

    #[test]
    fn verify_single_and_multithreaded_exact_parity() {
        let (rows, cols) = (24, 256);
        let (w, h) = make_llm_layer(rows, cols, 0xFACE_B00C);
        let trellis = BetaTrellisConfig::new(BetaTrellisRate::Bpw200, 16).unwrap();

        for cfg in [
            TrellisPtqConfig::g256(trellis, 4),
            TrellisPtqConfig::g128(trellis, 2),
        ] {
            let (l1, m1) = quantize_matrix_trellis_ldlq(&w, rows, cols, Some(&h), &cfg);
            let (l4, m4) = quantize_matrix_trellis_ldlq_par(&w, rows, cols, Some(&h), &cfg, 4);

            assert_eq!(l1.superblocks, l4.superblocks, "superblocks mismatch");
            assert_eq!(l1.group_scales, l4.group_scales, "group_scales mismatch");
            assert_eq!(l1.dequantize(), l4.dequantize(), "dequantize mismatch");
            assert!((m1.weight_sqnr_db - m4.weight_sqnr_db).abs() < 1e-12);
            assert!((m1.hessian_sqnr_db - m4.hessian_sqnr_db).abs() < 1e-12);
            assert_eq!(m1.bits_per_weight, m4.bits_per_weight);
        }
    }
}

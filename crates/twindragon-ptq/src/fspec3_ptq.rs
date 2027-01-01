// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! PTQ engine for original Feldspar (`fspec3`) Twindragon profiles:
//! - Full ladder: `d0w-fixed`, `d0w`, `e1w`, `d1w`, `e2w`, `d2w`, `e3w`, `d3w`, `e4w`, `e4w-full`, `d4w`, `d4w-full`
//! - Exact norm-pruned 4D codebook projection preserving canonical `d_0 == 0` tie-breaking
//! - Exact E8-glue pair selection (`d_0(2m) == d_0(2m+1)` or `ZERO`)
//! - Exact Hessian-aware Block-4 LDLQ (unglued) and **4-state DP E8-glue Block-4 LDLQ**
//!   (propagates exact intra-pair `L_{2m+1, 2m}^T e_{b,g}` error into chunk `2m` for every
//!   candidate glue digit `g ∈ {0, 1, 2, 3}` and `ZERO` escape!)
//! - Single-limb `int8` (`|w| <= 127`) enforcement for `d4w`/`e4w` (and automatic on `d0w-fixed`..`e3w`)
//! - Serve-time elastic truncation (`drop`, `centroid`) evaluation

use std::collections::HashMap;

use crate::ldlq::{transform_hessian_rht, Block4Ldl};
use crate::ptq::{IncoherenceMode, PtqMetrics, ScaleMode};
use twindragon_core::{
    apply_rht_forward_f64, apply_rht_inverse_f64, decode_w_drop_f64, enumerate_profile,
    generate_rht_signs, generate_rht_signs_from_mask64, verify_e8_glue_row, Fspec3Profile, Symbol,
};

/// Norm-sorted deduplicated 4D codebook subset for exact radius-pruned nearest-neighbor search.
#[derive(Clone)]
struct NormSortedTable {
    norms: Vec<f64>,
    vecs: Vec<[f64; 4]>,
    syms: Vec<Symbol>,
}

impl NormSortedTable {
    /// Deduplicates `syms` by exact doubled integer vector `[i32; 4]`, keeping the FIRST symbol
    /// encountered (so canonical `d_0 == 0` / lowest `octave` ordering is strictly preserved!).
    fn from_symbols(raw: &[Symbol]) -> Self {
        let mut seen: HashMap<[i32; 4], usize> = HashMap::with_capacity(raw.len());
        let mut entries: Vec<(f64, usize, [f64; 4], Symbol)> = Vec::with_capacity(raw.len());
        for (ord, &s) in raw.iter().enumerate() {
            let w = s.decode_w().0;
            if seen.contains_key(&w) {
                continue;
            }
            seen.insert(w, ord);
            let v = [w[0] as f64, w[1] as f64, w[2] as f64, w[3] as f64];
            let norm = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3]).sqrt();
            entries.push((norm, ord, v, s));
        }
        // Stable sort by norm, breaking exact norm ties by canonical enumeration order `ord`!
        entries.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
        let mut norms = Vec::with_capacity(entries.len());
        let mut vecs = Vec::with_capacity(entries.len());
        let mut syms = Vec::with_capacity(entries.len());
        for (n, _ord, v, s) in entries {
            norms.push(n);
            vecs.push(v);
            syms.push(s);
        }
        Self { norms, vecs, syms }
    }

    /// Exact nearest neighbor minimizing `sum_i w[i] * (target[i] - v[i])^2`.
    /// Uses exact Cauchy-Schwarz norm lower bound: `min(w) * (||t|| - ||v||)^2 <= dist_w(t, v)`.
    #[inline]
    fn nearest_weighted(&self, target: [f64; 4], w: [f64; 4]) -> (Symbol, [f64; 4], f64) {
        debug_assert!(!self.syms.is_empty());
        let min_w = w[0].min(w[1]).min(w[2]).min(w[3]).max(1e-18);
        let t_norm = (target[0] * target[0]
            + target[1] * target[1]
            + target[2] * target[2]
            + target[3] * target[3])
            .sqrt();
        let mid = self.norms.partition_point(|&r| r < t_norm);
        let n = self.norms.len();

        let eval = |idx: usize| -> f64 {
            let v = self.vecs[idx];
            let d0 = target[0] - v[0];
            let d1 = target[1] - v[1];
            let d2 = target[2] - v[2];
            let d3 = target[3] - v[3];
            w[0] * d0 * d0 + w[1] * d1 * d1 + w[2] * d2 * d2 + w[3] * d3 * d3
        };

        let mut best_idx = if mid < n { mid } else { n - 1 };
        let mut best_cost = eval(best_idx);

        // Expand right from mid
        let mut r = mid;
        while r < n {
            let dr = self.norms[r] - t_norm;
            if min_w * dr * dr > best_cost {
                break;
            }
            let c = eval(r);
            if c < best_cost {
                best_cost = c;
                best_idx = r;
            }
            r += 1;
        }
        // Expand left from mid
        let mut l = mid;
        while l > 0 {
            l -= 1;
            let dl = t_norm - self.norms[l];
            if min_w * dl * dl > best_cost {
                break;
            }
            let c = eval(l);
            if c < best_cost {
                best_cost = c;
                best_idx = l;
            }
        }
        (self.syms[best_idx], self.vecs[best_idx], best_cost)
    }
}

/// Exact fast codebook search structure for any [`Fspec3Profile`].
#[derive(Clone)]
pub struct Fspec3Codebook {
    pub profile: Fspec3Profile,
    /// Full deduplicated table (for unglued profiles).
    full: NormSortedTable,
    /// Per-`d_0` deduplicated non-zero tables (for E8-glued profiles).
    by_d0: Option<[NormSortedTable; 4]>,
}

impl Fspec3Codebook {
    pub fn new(profile: Fspec3Profile) -> Self {
        let syms = enumerate_profile(profile);
        let full = NormSortedTable::from_symbols(&syms);
        let by_d0 = if profile.is_glued() {
            let mut buckets: [Vec<Symbol>; 4] = Default::default();
            for &s in &syms {
                if !s.is_zero {
                    buckets[s.digits[0] as usize].push(s);
                }
            }
            Some([
                NormSortedTable::from_symbols(&buckets[0]),
                NormSortedTable::from_symbols(&buckets[1]),
                NormSortedTable::from_symbols(&buckets[2]),
                NormSortedTable::from_symbols(&buckets[3]),
            ])
        } else {
            None
        };
        Self {
            profile,
            full,
            by_d0,
        }
    }

    /// Exact weighted 4D projection for an unglued chunk (`target` in code units `w / scale`).
    #[inline]
    pub fn quantize_chunk_weighted(&self, target: [f64; 4], w: [f64; 4]) -> (Symbol, [f64; 4], f64) {
        self.full.nearest_weighted(target, w)
    }

    /// Exact 4-state DP E8-glue projection with intra-pair LDL error coupling `L_{b, a}^T e_b`.
    ///
    /// Evaluates every candidate glue digit `g ∈ {0, 1, 2, 3}` (plus `ZERO` escapes):
    /// 1. Quantize chunk `b` (at `2m+1`) under `d_0 == g` -> `q_b`, error `e_b = w_b - q_b * scale`.
    /// 2. Propagate `e_b` into chunk `a` (at `2m`): `v_a(g) = v_a_base + L_{b,a}^T e_b`.
    /// 3. Quantize chunk `a` under `d_0 == g` against `v_a(g) / scale` -> `q_a`.
    /// Picks the `(a, b)` minimizing exact `cost_a + cost_b` (with `ZERO` escapes).
    #[inline]
    pub fn quantize_pair_glued_ldlq(
        &self,
        w_b: [f64; 4],
        v_b: [f64; 4],
        wb: [f64; 4],
        v_a_base: [f64; 4],
        wa: [f64; 4],
        l_ba: &[[f64; 4]; 4],
        scale: f64,
    ) -> ((Symbol, [f64; 4]), (Symbol, [f64; 4])) {
        let by_d0 = self
            .by_d0
            .as_ref()
            .expect("quantize_pair_glued_ldlq requires a glued profile");
        let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
        let tb = [v_b[0] * inv_s, v_b[1] * inv_s, v_b[2] * inv_s, v_b[3] * inv_s];
        let eval_zero = |t: [f64; 4], w: [f64; 4]| -> f64 {
            w[0] * t[0] * t[0] + w[1] * t[1] * t[1] + w[2] * t[2] * t[2] + w[3] * t[3] * t[3]
        };
        let shift_va = |qb: [f64; 4]| -> [f64; 4] {
            let eb = [
                w_b[0] - qb[0] * scale,
                w_b[1] - qb[1] * scale,
                w_b[2] - qb[2] * scale,
                w_b[3] - qb[3] * scale,
            ];
            let mut va = v_a_base;
            for i in 0..4 {
                va[i] += l_ba[0][i] * eb[0]
                    + l_ba[1][i] * eb[1]
                    + l_ba[2][i] * eb[2]
                    + l_ba[3][i] * eb[3];
            }
            [va[0] * inv_s, va[1] * inv_s, va[2] * inv_s, va[3] * inv_s]
        };

        // 1. Evaluate all 4 shared glue states g in 0..4
        let mut best_cost = f64::INFINITY;
        let mut best_a = (Symbol::ZERO, [0.0; 4]);
        let mut best_b = (Symbol::ZERO, [0.0; 4]);
        let mut best_b_uncond = (Symbol::ZERO, [0.0; 4], eval_zero(tb, wb));

        for g in 0..4 {
            let (sb, qb, cb) = by_d0[g].nearest_weighted(tb, wb);
            if cb < best_b_uncond.2 {
                best_b_uncond = (sb, qb, cb);
            }
            let ta = shift_va(qb);
            let (sa, qa, ca) = by_d0[g].nearest_weighted(ta, wa);
            let tot = ca + cb;
            if tot < best_cost {
                best_cost = tot;
                best_a = (sa, qa);
                best_b = (sb, qb);
            }
            // ZERO escape for chunk a paired with this b_g: (ZERO, sb)
            let c0b = eval_zero(ta, wa) + cb;
            if c0b < best_cost {
                best_cost = c0b;
                best_a = (Symbol::ZERO, [0.0; 4]);
                best_b = (sb, qb);
            }
        }
        // ZERO escape for chunk b: (best_a_any, ZERO) and (ZERO, ZERO)
        let cb0 = eval_zero(tb, wb);
        let ta0 = shift_va([0.0; 4]);
        let (sa0, qa0, ca0) = self.full.nearest_weighted(ta0, wa);
        if ca0 + cb0 < best_cost {
            best_a = (sa0, qa0);
            best_b = (Symbol::ZERO, [0.0; 4]);
        }
        (best_a, best_b)
    }
    #[inline]
    pub fn quantize_pair_glued_weighted(
        &self,
        ta: [f64; 4],
        wa: [f64; 4],
        tb: [f64; 4],
        wb: [f64; 4],
    ) -> ((Symbol, [f64; 4]), (Symbol, [f64; 4]), f64) {
        let by_d0 = self
            .by_d0
            .as_ref()
            .expect("quantize_pair_glued_weighted requires a glued profile");
        let cost_zero_a =
            wa[0] * ta[0] * ta[0] + wa[1] * ta[1] * ta[1] + wa[2] * ta[2] * ta[2] + wa[3] * ta[3] * ta[3];
        let cost_zero_b =
            wb[0] * tb[0] * tb[0] + wb[1] * tb[1] * tb[1] + wb[2] * tb[2] * tb[2] + wb[3] * tb[3] * tb[3];

        let mut best_cost = cost_zero_a + cost_zero_b;
        let mut best_a = (Symbol::ZERO, [0.0; 4]);
        let mut best_b = (Symbol::ZERO, [0.0; 4]);

        let mut best_a_any = (Symbol::ZERO, [0.0; 4], cost_zero_a);
        let mut best_b_any = (Symbol::ZERO, [0.0; 4], cost_zero_b);

        for g in 0..4 {
            let (sa, qa, ca) = by_d0[g].nearest_weighted(ta, wa);
            let (sb, qb, cb) = by_d0[g].nearest_weighted(tb, wb);
            if ca < best_a_any.2 {
                best_a_any = (sa, qa, ca);
            }
            if cb < best_b_any.2 {
                best_b_any = (sb, qb, cb);
            }
            let c_pair = ca + cb;
            if c_pair < best_cost {
                best_cost = c_pair;
                best_a = (sa, qa);
                best_b = (sb, qb);
            }
        }
        // ZERO escape: (ZERO, best_b_any) or (best_a_any, ZERO)
        let c0b = cost_zero_a + best_b_any.2;
        if c0b < best_cost {
            best_cost = c0b;
            best_a = (Symbol::ZERO, [0.0; 4]);
            best_b = (best_b_any.0, best_b_any.1);
        }
        let ca0 = best_a_any.2 + cost_zero_b;
        if ca0 < best_cost {
            best_cost = ca0;
            best_a = (best_a_any.0, best_a_any.1);
            best_b = (Symbol::ZERO, [0.0; 4]);
        }
        (best_a, best_b, best_cost)
    }
}

/// PTQ configuration for [`Fspec3Profile`] quantization.
#[derive(Clone, Debug)]
pub struct Fspec3PtqConfig {
    pub profile: Fspec3Profile,
    pub scale_mode: ScaleMode,
    pub incoherence: IncoherenceMode,
    /// When `true` and a Hessian `H` is supplied: Block-4 LDLQ (unglued) or Block-8 LDLQ (E8-glued).
    pub use_ldlq: bool,
    pub hessian_damp: f64,
    pub scale_iters: usize,
}

impl Fspec3PtqConfig {
    pub fn new(profile: Fspec3Profile) -> Self {
        Self {
            profile,
            scale_mode: ScaleMode::PowerOfTwo,
            incoherence: IncoherenceMode::None,
            use_ldlq: true,
            hessian_damp: 0.01,
            scale_iters: 2,
        }
    }
}

/// Quantized linear layer in an [`Fspec3Profile`] format.
#[derive(Clone)]
pub struct Fspec3Layer {
    pub rows: usize,
    pub cols: usize,
    pub chunks: usize,
    pub profile: Fspec3Profile,
    pub symbols: Vec<Symbol>,
    pub group_chunks: usize,
    pub num_groups: usize,
    pub group_scales: Vec<f64>,
    pub scale_mode: ScaleMode,
    pub in_signs: Option<Vec<i8>>,
    pub out_signs: Option<Vec<i8>>,
    pub incoherence: IncoherenceMode,
}

impl Fspec3Layer {
    /// Maximum absolute doubled integer coordinate `max |w_i|` realized in this layer.
    pub fn max_abs_w(&self) -> i32 {
        self.symbols
            .iter()
            .map(|s| s.decode_w().max_abs_coord())
            .max()
            .unwrap_or(0)
    }

    /// Verify all structural invariants of the profile (`cap_int8` bound and E8 glue congruence).
    pub fn verify_invariants(&self) -> Result<(), String> {
        let bound = self.profile.max_abs_w();
        let max_w = self.max_abs_w();
        if max_w > bound {
            return Err(format!(
                "{}: realized max |w| = {max_w} exceeds profile bound {bound}",
                self.profile.name()
            ));
        }
        if self.profile.is_glued() {
            for r in 0..self.rows {
                let row = &self.symbols[r * self.chunks..(r + 1) * self.chunks];
                if !verify_e8_glue_row(row) {
                    return Err(format!(
                        "{}: row {r} violates E8 glue congruence",
                        self.profile.name()
                    ));
                }
            }
        }
        Ok(())
    }

    /// Dequantize to dense `f64` `[rows * cols]` at full fidelity (`drop = 0`).
    pub fn dequantize_dense(&self) -> Vec<f64> {
        self.dequantize_dense_elastic(0, false)
    }

    /// Dequantize with serve-time suffix truncation (`drop` finest digits removed) and optional
    /// exact dyadic centroid bias correction (`centroid`, spec v4.12.1 §3.1 edit E2).
    pub fn dequantize_dense_elastic(&self, drop: u8, centroid: bool) -> Vec<f64> {
        let mut w_hat = vec![0.0f64; self.rows * self.cols];
        for r in 0..self.rows {
            let row_syms = &self.symbols[r * self.chunks..(r + 1) * self.chunks];
            let row_out = &mut w_hat[r * self.cols..(r + 1) * self.cols];
            for c in 0..self.chunks {
                let g = c / self.group_chunks;
                let scale = self.group_scales[r * self.num_groups + g];
                let q = decode_w_drop_f64(row_syms[c], drop, centroid);
                row_out[4 * c] = q[0] * scale;
                row_out[4 * c + 1] = q[1] * scale;
                row_out[4 * c + 2] = q[2] * scale;
                row_out[4 * c + 3] = q[3] * scale;
            }
        }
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
                    apply_rht_inverse_f64(&mut w_hat[r * self.cols..(r + 1) * self.cols], signs, 64);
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

    /// Integer per-row power-of-two exponents `e` (for `ScaleMode::PowerOfTwo`, where
    /// `group_scales[r] == 2^e` in doubled-coordinate units).
    pub fn row_exponents_pow2(&self) -> Vec<i32> {
        assert_eq!(self.num_groups, 1, "row_exponents_pow2 requires per-row scaling");
        self.group_scales
            .iter()
            .map(|&s| if s > 0.0 { s.log2().round() as i32 } else { 0 })
            .collect()
    }

    /// True total bits per weight (fixed payload + scale metadata).
    pub fn total_bpw(&self) -> f64 {
        let base = self.profile.fixed_bpw();
        let meta = match self.scale_mode {
            ScaleMode::PowerOfTwo => 8.0 / (self.cols as f64),
            ScaleMode::RowFloat => 16.0 / (self.cols as f64),
            ScaleMode::GroupFloat { group_size } => 16.0 / (group_size as f64),
            ScaleMode::GroupPowerOfTwo { group_size } => 4.0 / (group_size as f64),
        };
        base + meta
    }
}

/// Quantize a weight matrix `w` (`rows x cols`) into any [`Fspec3Profile`] using either RTN or
/// exact Block-4 (unglued) / 4-state DP E8-glue Block-4 LDLQ (single-threaded).
pub fn quantize_matrix_fspec3(
    w: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    cfg: &Fspec3PtqConfig,
) -> (Fspec3Layer, PtqMetrics) {
    quantize_matrix_fspec3_par(w, rows, cols, hessian, cfg, 1)
}

/// Multi-threaded version of [`quantize_matrix_fspec3`] across `num_threads` CPU cores.
pub fn quantize_matrix_fspec3_par(
    w: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    cfg: &Fspec3PtqConfig,
    num_threads: usize,
) -> (Fspec3Layer, PtqMetrics) {
    let layer = quantize_matrix_fspec3_layer_par(w, rows, cols, hessian, cfg, num_threads);
    let metrics = evaluate_fspec3_layer(&layer, w, hessian);
    (layer, metrics)
}

/// Fast multi-threaded quantization returning [`Fspec3Layer`] directly without running the
/// `O(rows * cols^2)` diagnostic Hessian SQNR evaluation pass.
pub fn quantize_matrix_fspec3_layer_par(
    w: &[f64],
    rows: usize,
    cols: usize,
    hessian: Option<&[f64]>,
    cfg: &Fspec3PtqConfig,
    num_threads: usize,
) -> Fspec3Layer {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(cols % 4, 0, "cols must be a multiple of 4");
    let chunks = cols / 4;
    if cfg.profile.is_glued() {
        assert_eq!(chunks % 2, 0, "E8-glued profiles require cols divisible by 8");
    }

    let (group_chunks, num_groups) = match cfg.scale_mode {
        ScaleMode::PowerOfTwo | ScaleMode::RowFloat => (chunks, 1),
        ScaleMode::GroupFloat { group_size } | ScaleMode::GroupPowerOfTwo { group_size } => {
            assert_eq!(group_size % 4, 0);
            let gc = group_size / 4;
            if cfg.profile.is_glued() {
                assert_eq!(gc % 2, 0, "group_size must be divisible by 8 for E8-glued profiles");
            }
            assert_eq!(chunks % gc, 0);
            (gc, chunks / gc)
        }
    };

    // 1. Optional incoherence rotation
    let mut w_rot = w.to_vec();
    let mut in_signs = None;
    let mut out_signs = None;
    let mut h_rot = hessian.map(|h| h.to_vec());

    match cfg.incoherence {
        IncoherenceMode::None => {}
        IncoherenceMode::RightRht { block_size, seed } => {
            let signs = generate_rht_signs(cols, seed);
            for r in 0..rows {
                apply_rht_forward_f64(&mut w_rot[r * cols..(r + 1) * cols], &signs, block_size);
            }
            if let Some(ref mut hr) = h_rot {
                *hr = transform_hessian_rht(hr, cols, &signs, block_size);
            }
            in_signs = Some(signs);
        }
        IncoherenceMode::RightRhtPeriodic64 { mask } => {
            let signs = generate_rht_signs_from_mask64(cols, mask);
            for r in 0..rows {
                apply_rht_forward_f64(&mut w_rot[r * cols..(r + 1) * cols], &signs, 64);
            }
            if let Some(ref mut hr) = h_rot {
                *hr = transform_hessian_rht(hr, cols, &signs, 64);
            }
            in_signs = Some(signs);
        }
        IncoherenceMode::TwoSidedRht {
            in_block_size,
            out_block_size,
            seed,
        } => {
            let is = generate_rht_signs(cols, seed);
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
            if let Some(ref mut hr) = h_rot {
                *hr = transform_hessian_rht(hr, cols, &is, in_block_size);
            }
            in_signs = Some(is);
            out_signs = Some(os);
        }
    }

    // 2. Build codebook & optional Block-4 LDL factorization (used by both unglued and DP-glued LDLQ!)
    let cb = Fspec3Codebook::new(cfg.profile);
    let threads = num_threads.max(1).min(rows.max(1));
    let ldl4 = if cfg.use_ldlq {
        h_rot
            .as_ref()
            .map(|h| Block4Ldl::factorize_par(h, cols, cfg.hessian_damp, threads))
    } else {
        None
    };

    // Per-column diagonal weights for scale search & RTN
    let col_wgt: Vec<f64> = if let Some(ref h) = h_rot {
        (0..cols).map(|i| h[i * cols + i].max(1e-12)).collect()
    } else {
        vec![1.0; cols]
    };

    // 3. Calibrate per-(row, group) scale, then quantize (RTN or Block-4 / 4-state DP E8-glue LDLQ)
    let mut symbols = vec![Symbol::ZERO; rows * chunks];
    let mut group_scales = vec![1.0f64; rows * num_groups];

    let quant_row_range = |r_start: usize,
                           r_end: usize,
                           sym_slice: &mut [Symbol],
                           sc_slice: &mut [f64]| {
        for local_r in 0..(r_end - r_start) {
            let r = r_start + local_r;
            let w_row = &w_rot[r * cols..(r + 1) * cols];
            for g in 0..num_groups {
                let c_start = g * group_chunks;
                let c_end = c_start + group_chunks;
                let s = calibrate_group_scale(
                    w_row,
                    &col_wgt,
                    c_start,
                    c_end,
                    &cb,
                    cfg.scale_mode,
                    cfg.scale_iters.max(1),
                );
                sc_slice[local_r * num_groups + g] = s;
            }

            let row_syms = &mut sym_slice[local_r * chunks..(local_r + 1) * chunks];
            let row_sc = &sc_slice[local_r * num_groups..(local_r + 1) * num_groups];
            if let Some(ref ldl) = ldl4 {
                let mut errs = vec![[0.0f64; 4]; chunks];
                if cfg.profile.is_glued() {
                    let pairs = chunks / 2;
                    for m in (0..pairs).rev() {
                        let ca = 2 * m;
                        let cb_idx = 2 * m + 1;
                        let g = ca / group_chunks;
                        let scale = row_sc[g];
                        let w_b = [
                            w_row[4 * cb_idx],
                            w_row[4 * cb_idx + 1],
                            w_row[4 * cb_idx + 2],
                            w_row[4 * cb_idx + 3],
                        ];
                        let mut v_b = w_b;
                        let mut v_a_base = [
                            w_row[4 * ca],
                            w_row[4 * ca + 1],
                            w_row[4 * ca + 2],
                            w_row[4 * ca + 3],
                        ];
                        for j in (cb_idx + 1)..chunks {
                            let ej = errs[j];
                            let ljb = ldl.l_block(j, cb_idx);
                            let lja = ldl.l_block(j, ca);
                            for i in 0..4 {
                                v_b[i] += ljb[0][i] * ej[0]
                                    + ljb[1][i] * ej[1]
                                    + ljb[2][i] * ej[2]
                                    + ljb[3][i] * ej[3];
                                v_a_base[i] += lja[0][i] * ej[0]
                                    + lja[1][i] * ej[1]
                                    + lja[2][i] * ej[2]
                                    + lja[3][i] * ej[3];
                            }
                        }
                        let db = &ldl.d_blocks[cb_idx];
                        let da = &ldl.d_blocks[ca];
                        let wb = [
                            db[0][0].max(1e-12),
                            db[1][1].max(1e-12),
                            db[2][2].max(1e-12),
                            db[3][3].max(1e-12),
                        ];
                        let wa = [
                            da[0][0].max(1e-12),
                            da[1][1].max(1e-12),
                            da[2][2].max(1e-12),
                            da[3][3].max(1e-12),
                        ];
                        let l_ba = ldl.l_block(cb_idx, ca);
                        let ((sa, qa), (sb, qb)) = cb.quantize_pair_glued_ldlq(
                            w_b, v_b, wb, v_a_base, wa, l_ba, scale,
                        );
                        row_syms[ca] = sa;
                        row_syms[cb_idx] = sb;
                        for i in 0..4 {
                            errs[ca][i] = w_row[4 * ca + i] - qa[i] * scale;
                            errs[cb_idx][i] = w_row[4 * cb_idx + i] - qb[i] * scale;
                        }
                    }
                } else {
                    for c in (0..chunks).rev() {
                        let g = c / group_chunks;
                        let scale = row_sc[g];
                        let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                        let mut v = [
                            w_row[4 * c],
                            w_row[4 * c + 1],
                            w_row[4 * c + 2],
                            w_row[4 * c + 3],
                        ];
                        for j in (c + 1)..chunks {
                            let ljc = ldl.l_block(j, c);
                            let ej = errs[j];
                            for i in 0..4 {
                                v[i] += ljc[0][i] * ej[0]
                                    + ljc[1][i] * ej[1]
                                    + ljc[2][i] * ej[2]
                                    + ljc[3][i] * ej[3];
                            }
                        }
                        let dc = &ldl.d_blocks[c];
                        let wc = [
                            dc[0][0].max(1e-12),
                            dc[1][1].max(1e-12),
                            dc[2][2].max(1e-12),
                            dc[3][3].max(1e-12),
                        ];
                        let t = [v[0] * inv_s, v[1] * inv_s, v[2] * inv_s, v[3] * inv_s];
                        let (s, q, _) = cb.quantize_chunk_weighted(t, wc);
                        row_syms[c] = s;
                        for i in 0..4 {
                            errs[c][i] = w_row[4 * c + i] - q[i] * scale;
                        }
                    }
                }
            } else if cfg.profile.is_glued() {
                for m in 0..(chunks / 2) {
                    let g = (2 * m) / group_chunks;
                    let scale = row_sc[g];
                    let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    let ta = [
                        w_row[8 * m] * inv_s,
                        w_row[8 * m + 1] * inv_s,
                        w_row[8 * m + 2] * inv_s,
                        w_row[8 * m + 3] * inv_s,
                    ];
                    let tb = [
                        w_row[8 * m + 4] * inv_s,
                        w_row[8 * m + 5] * inv_s,
                        w_row[8 * m + 6] * inv_s,
                        w_row[8 * m + 7] * inv_s,
                    ];
                    let wa = [
                        col_wgt[8 * m],
                        col_wgt[8 * m + 1],
                        col_wgt[8 * m + 2],
                        col_wgt[8 * m + 3],
                    ];
                    let wb = [
                        col_wgt[8 * m + 4],
                        col_wgt[8 * m + 5],
                        col_wgt[8 * m + 6],
                        col_wgt[8 * m + 7],
                    ];
                    let ((sa, _), (sb, _), _) = cb.quantize_pair_glued_weighted(ta, wa, tb, wb);
                    row_syms[2 * m] = sa;
                    row_syms[2 * m + 1] = sb;
                }
            } else {
                for c in 0..chunks {
                    let g = c / group_chunks;
                    let scale = row_sc[g];
                    let inv_s = if scale > 0.0 { 1.0 / scale } else { 0.0 };
                    let t = [
                        w_row[4 * c] * inv_s,
                        w_row[4 * c + 1] * inv_s,
                        w_row[4 * c + 2] * inv_s,
                        w_row[4 * c + 3] * inv_s,
                    ];
                    let wc = [
                        col_wgt[4 * c],
                        col_wgt[4 * c + 1],
                        col_wgt[4 * c + 2],
                        col_wgt[4 * c + 3],
                    ];
                    let (s, _, _) = cb.quantize_chunk_weighted(t, wc);
                    row_syms[c] = s;
                }
            }
        }
    };

    if threads <= 1 || rows < 8 {
        quant_row_range(0, rows, &mut symbols, &mut group_scales);
    } else {
        let rows_per_t = (rows + threads - 1) / threads;
        std::thread::scope(|s| {
            let mut sym_rem = symbols.as_mut_slice();
            let mut sc_rem = group_scales.as_mut_slice();
            let mut r0 = 0usize;
            while r0 < rows {
                let cnt = (rows - r0).min(rows_per_t);
                let (sym_part, sym_next) = sym_rem.split_at_mut(cnt * chunks);
                let (sc_part, sc_next) = sc_rem.split_at_mut(cnt * num_groups);
                sym_rem = sym_next;
                sc_rem = sc_next;
                let start = r0;
                let end = r0 + cnt;
                s.spawn(move || quant_row_range(start, end, sym_part, sc_part));
                r0 = end;
            }
        });
    }

    Fspec3Layer {
        rows,
        cols,
        chunks,
        profile: cfg.profile,
        symbols,
        group_chunks,
        num_groups,
        group_scales,
        scale_mode: cfg.scale_mode,
        in_signs,
        out_signs,
        incoherence: cfg.incoherence,
    }
}

fn calibrate_group_scale(
    w_row: &[f64],
    col_wgt: &[f64],
    c_start: usize,
    c_end: usize,
    cb: &Fspec3Codebook,
    mode: ScaleMode,
    iters: usize,
) -> f64 {
    let n_elem = (c_end - c_start) * 4;
    let mut sum2 = 0.0f64;
    for i in (4 * c_start)..(4 * c_end) {
        sum2 += w_row[i] * w_row[i];
    }
    let rms = (sum2 / n_elem as f64).sqrt();
    if rms < 1e-18 {
        return 0.0;
    }

    // Power-of-two exponent search (exact `2^e` in doubled-coordinate units)
    let e0 = rms.log2().round() as i32;
    let mut best_e = e0;
    let mut best_cost = f64::INFINITY;
    for de in -7..=1 {
        let ec = e0 + de;
        let sc = 2.0f64.powi(ec);
        let c = eval_group_cost(w_row, col_wgt, c_start, c_end, cb, sc);
        if c < best_cost {
            best_cost = c;
            best_e = ec;
        }
    }
    let mut scale = 2.0f64.powi(best_e);
    if matches!(mode, ScaleMode::PowerOfTwo | ScaleMode::GroupPowerOfTwo { .. }) {
        return scale;
    }

    // Continuous coordinate-descent refinement for RowFloat / GroupFloat
    for _ in 0..iters {
        let inv_s = 1.0 / scale;
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        if cb.profile.is_glued() {
            let mut c = c_start;
            while c < c_end {
                let ta = [
                    w_row[4 * c] * inv_s,
                    w_row[4 * c + 1] * inv_s,
                    w_row[4 * c + 2] * inv_s,
                    w_row[4 * c + 3] * inv_s,
                ];
                let tb = [
                    w_row[4 * c + 4] * inv_s,
                    w_row[4 * c + 5] * inv_s,
                    w_row[4 * c + 6] * inv_s,
                    w_row[4 * c + 7] * inv_s,
                ];
                let wa = [
                    col_wgt[4 * c],
                    col_wgt[4 * c + 1],
                    col_wgt[4 * c + 2],
                    col_wgt[4 * c + 3],
                ];
                let wb = [
                    col_wgt[4 * c + 4],
                    col_wgt[4 * c + 5],
                    col_wgt[4 * c + 6],
                    col_wgt[4 * c + 7],
                ];
                let ((_, qa), (_, qb), _) = cb.quantize_pair_glued_weighted(ta, wa, tb, wb);
                for i in 0..4 {
                    num += wa[i] * w_row[4 * c + i] * qa[i];
                    den += wa[i] * qa[i] * qa[i];
                    num += wb[i] * w_row[4 * c + 4 + i] * qb[i];
                    den += wb[i] * qb[i] * qb[i];
                }
                c += 2;
            }
        } else {
            for c in c_start..c_end {
                let t = [
                    w_row[4 * c] * inv_s,
                    w_row[4 * c + 1] * inv_s,
                    w_row[4 * c + 2] * inv_s,
                    w_row[4 * c + 3] * inv_s,
                ];
                let wc = [
                    col_wgt[4 * c],
                    col_wgt[4 * c + 1],
                    col_wgt[4 * c + 2],
                    col_wgt[4 * c + 3],
                ];
                let (_, q, _) = cb.quantize_chunk_weighted(t, wc);
                for i in 0..4 {
                    num += wc[i] * w_row[4 * c + i] * q[i];
                    den += wc[i] * q[i] * q[i];
                }
            }
        }
        if den > 1e-18 && num > 0.0 {
            scale = num / den;
        }
    }
    scale
}

fn eval_group_cost(
    w_row: &[f64],
    col_wgt: &[f64],
    c_start: usize,
    c_end: usize,
    cb: &Fspec3Codebook,
    scale: f64,
) -> f64 {
    let inv_s = 1.0 / scale;
    let s2 = scale * scale;
    let mut total = 0.0f64;
    if cb.profile.is_glued() {
        let mut c = c_start;
        while c < c_end {
            let ta = [
                w_row[4 * c] * inv_s,
                w_row[4 * c + 1] * inv_s,
                w_row[4 * c + 2] * inv_s,
                w_row[4 * c + 3] * inv_s,
            ];
            let tb = [
                w_row[4 * c + 4] * inv_s,
                w_row[4 * c + 5] * inv_s,
                w_row[4 * c + 6] * inv_s,
                w_row[4 * c + 7] * inv_s,
            ];
            let wa = [
                col_wgt[4 * c],
                col_wgt[4 * c + 1],
                col_wgt[4 * c + 2],
                col_wgt[4 * c + 3],
            ];
            let wb = [
                col_wgt[4 * c + 4],
                col_wgt[4 * c + 5],
                col_wgt[4 * c + 6],
                col_wgt[4 * c + 7],
            ];
            let (_, _, cost) = cb.quantize_pair_glued_weighted(ta, wa, tb, wb);
            total += cost * s2;
            c += 2;
        }
    } else {
        for c in c_start..c_end {
            let t = [
                w_row[4 * c] * inv_s,
                w_row[4 * c + 1] * inv_s,
                w_row[4 * c + 2] * inv_s,
                w_row[4 * c + 3] * inv_s,
            ];
            let wc = [
                col_wgt[4 * c],
                col_wgt[4 * c + 1],
                col_wgt[4 * c + 2],
                col_wgt[4 * c + 3],
            ];
            let (_, _, cost) = cb.quantize_chunk_weighted(t, wc);
            total += cost * s2;
        }
    }
    total
}

/// Evaluate exact weight-space and Hessian-proxy output SQNR for an [`Fspec3Layer`].
pub fn evaluate_fspec3_layer(
    layer: &Fspec3Layer,
    w_orig: &[f64],
    hessian: Option<&[f64]>,
) -> PtqMetrics {
    let w_hat = layer.dequantize_dense();
    let mut sig = 0.0f64;
    let mut err = 0.0f64;
    for (&a, &b) in w_orig.iter().zip(w_hat.iter()) {
        sig += a * a;
        let d = a - b;
        err += d * d;
    }
    let weight_sqnr_db = 10.0 * (sig / err.max(1e-30)).log10();

    let hessian_sqnr_db = if let Some(h) = hessian {
        let mut h_sig = 0.0f64;
        let mut h_err = 0.0f64;
        for r in 0..layer.rows {
            let wr = &w_orig[r * layer.cols..(r + 1) * layer.cols];
            let wh = &w_hat[r * layer.cols..(r + 1) * layer.cols];
            for i in 0..layer.cols {
                let wi = wr[i];
                let di = wr[i] - wh[i];
                let hrow = &h[i * layer.cols..(i + 1) * layer.cols];
                let mut sw = 0.0;
                let mut sd = 0.0;
                for j in 0..layer.cols {
                    let hij = hrow[j];
                    sw += hij * wr[j];
                    sd += hij * (wr[j] - wh[j]);
                }
                h_sig += wi * sw;
                h_err += di * sd;
            }
        }
        10.0 * (h_sig / h_err.max(1e-30)).log10()
    } else {
        weight_sqnr_db
    };

    let zeros = layer.symbols.iter().filter(|s| s.is_zero).count();
    PtqMetrics {
        weight_sqnr_db,
        hessian_sqnr_db,
        bits_per_weight: layer.total_bpw(),
        zero_frac: (zeros as f64) / (layer.symbols.len() as f64),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_gaussian(rows: usize, cols: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        let mut next_u = || -> f64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 11) as f64) / ((1u64 << 53) as f64)
        };
        let mut out = Vec::with_capacity(rows * cols);
        while out.len() < rows * cols {
            let u1 = next_u().max(1e-15);
            let u2 = next_u();
            let r = (-2.0 * u1.ln()).sqrt();
            let th = 2.0 * std::f64::consts::PI * u2;
            out.push(r * th.cos());
            if out.len() < rows * cols {
                out.push(r * th.sin());
            }
        }
        out
    }

    fn make_correlated_hessian(k: usize, seed: u64) -> Vec<f64> {
        let ncal = 256usize;
        let z = make_gaussian(ncal, k, seed);
        let ch = make_gaussian(1, k, seed ^ 0x9999);
        let mut x = vec![0.0f64; ncal * k];
        for t in 0..ncal {
            let mut prev = z[t * k];
            x[t * k] = prev * (0.4 * ch[0]).exp();
            for j in 1..k {
                prev = 0.65 * prev + (1.0 - 0.65 * 0.65f64).sqrt() * z[t * k + j];
                x[t * k + j] = prev * (0.4 * ch[j]).exp();
            }
        }
        let mut h = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..=i {
                let mut sum = 0.0;
                for t in 0..ncal {
                    sum += x[t * k + i] * x[t * k + j];
                }
                let val = sum / ncal as f64;
                h[i * k + j] = val;
                h[j * k + i] = val;
            }
        }
        h
    }

    #[test]
    fn verify_fspec3_glued_block8_ldlq_and_int8_cap() {
        let (rows, cols) = (16, 64);
        let w = make_gaussian(rows, cols, 42);
        let h = make_correlated_hessian(cols, 77);

        // 1. Block-8 LDLQ strictly beats RTN on e2w under correlated Hessian
        let mut cfg_rtn = Fspec3PtqConfig::new(Fspec3Profile::E2Wide);
        cfg_rtn.use_ldlq = false;
        let (l_rtn, m_rtn) = quantize_matrix_fspec3(&w, rows, cols, Some(&h), &cfg_rtn);
        l_rtn.verify_invariants().unwrap();

        let cfg_ldlq = Fspec3PtqConfig::new(Fspec3Profile::E2Wide);
        let (l_ldlq, m_ldlq) = quantize_matrix_fspec3(&w, rows, cols, Some(&h), &cfg_ldlq);
        l_ldlq.verify_invariants().unwrap();
        assert!(
            m_ldlq.hessian_sqnr_db > m_rtn.hessian_sqnr_db + 0.5,
            "Block-8 LDLQ ({:.3} dB) should beat RTN ({:.3} dB)",
            m_ldlq.hessian_sqnr_db,
            m_rtn.hessian_sqnr_db
        );

        // 2. e2w (2.75 bpw) beats linear midpoint of d1w (2.50) and d2w (3.00)
        let (_, m_c1) =
            quantize_matrix_fspec3(&w, rows, cols, Some(&h), &Fspec3PtqConfig::new(Fspec3Profile::D1Wide));
        let (_, m_c2) =
            quantize_matrix_fspec3(&w, rows, cols, Some(&h), &Fspec3PtqConfig::new(Fspec3Profile::D2Wide));
        let unglued_mid = 0.5 * (m_c1.hessian_sqnr_db + m_c2.hessian_sqnr_db);
        assert!(
            m_ldlq.hessian_sqnr_db > unglued_mid + 0.2,
            "e2w ({:.3} dB) should beat unglued midpoint ({:.3} dB)",
            m_ldlq.hessian_sqnr_db,
            unglued_mid
        );

        // 3. e4w and d4w strictly enforce |w| <= 127 even on extreme outlier tensors
        let mut w_out = w.clone();
        w_out[0] = 25.0;
        for p in [Fspec3Profile::D4Wide, Fspec3Profile::E4Wide] {
            let mut cfg = Fspec3PtqConfig::new(p);
            cfg.use_ldlq = false;
            let (layer, _) = quantize_matrix_fspec3(&w_out[..4 * cols], 4, cols, None, &cfg);
            layer.verify_invariants().unwrap();
            assert!(layer.max_abs_w() <= 127);
        }

        // 4. Elastic serving drop=1 with centroid correction improves over raw drop=1
        let wh_raw = l_ldlq.dequantize_dense_elastic(1, false);
        let wh_cen = l_ldlq.dequantize_dense_elastic(1, true);
        let err_raw: f64 = w.iter().zip(wh_raw.iter()).map(|(a, b)| (a - b).powi(2)).sum();
        let err_cen: f64 = w.iter().zip(wh_cen.iter()).map(|(a, b)| (a - b).powi(2)).sum();
        assert!(
            err_cen < err_raw,
            "centroid correction should reduce drop=1 error: cen={err_cen} raw={err_raw}"
        );
    }
}

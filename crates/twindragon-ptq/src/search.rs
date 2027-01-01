// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Fast exact 4D codebook projection in both Euclidean and 4x4 Hessian (Mahalanobis) metrics.

use twindragon_core::{enumerate_base_vectors, Symbol, TAIL_FREE_DIRS_48};
use std::collections::HashMap;

/// Precomputed deduplicated codebook for a rate class `T ∈ 0..=4`, supporting
/// exact Euclidean nearest-neighbor search and exact / shortlisted 4x4 Hessian metric search.
#[derive(Clone)]
pub struct CodebookSearch {
    pub tail_len: u8,
    /// Deduplicated unscaled base symbols (`octave = 0`), sorted by ascending L2 norm.
    base_syms: Vec<Symbol>,
    /// Doubled integer coordinates `[f64; 4]` matching `base_syms`.
    base_vecs: Vec<[f64; 4]>,
    /// L2 norm `||w||_2` for each entry in `base_vecs` (monotonically non-decreasing).
    base_norms: Vec<f64>,
    /// Precomputed 24 positive tail-free directions `[f64; 4]` (indices 0..12 twist 0, 12..24 twist 1).
    tf_dirs24: [[f64; 4]; 24],
}

/// Precomputed per-chunk 4x4 Cholesky metric `R` (upper triangular, `R^T R = D_c`)
/// and transformed tail-free directions `R * d_j`, amortized across all rows of a matrix.
pub struct ChunkMetric {
    /// Upper-triangular 4x4 Cholesky factor `R` (row-major).
    pub r: [[f64; 4]; 4],
    /// `u_j = R * tf_dirs24[j]` for `j ∈ 0..24`.
    pub tf_u: [[f64; 4]; 24],
    /// `||u_j||_2^2` for `j ∈ 0..24`.
    pub tf_u_norm2: [f64; 24],
    /// Optional transformed base vectors for `T = 1, 2` (exact full search).
    pub general_u: Vec<[f64; 4]>,
    pub general_u_norm2: Vec<f64>,
}

impl CodebookSearch {
    /// Build the search index for tail length `tail_len ∈ 0..=4`.
    pub fn new(tail_len: u8) -> Self {
        assert!(tail_len <= 4, "tail_len must be in 0..=4");
        let raw = enumerate_base_vectors(tail_len);
        // Deduplicate exact coordinate collisions (keeping first canonical symbol).
        let mut seen: HashMap<[i32; 4], Symbol> = HashMap::with_capacity(raw.len());
        let mut entries: Vec<(f64, f64, [f64; 4], Symbol)> = Vec::with_capacity(raw.len());
        for (sym, q) in raw {
            if seen.contains_key(&q.0) {
                continue;
            }
            seen.insert(q.0, sym);
            let v = [q.0[0] as f64, q.0[1] as f64, q.0[2] as f64, q.0[3] as f64];
            let n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3];
            entries.push((n2.sqrt(), n2, v, sym));
        }
        entries.sort_by(|a, b| a.0.total_cmp(&b.0));

        let mut base_syms = Vec::with_capacity(entries.len());
        let mut base_vecs = Vec::with_capacity(entries.len());
        let mut base_norms = Vec::with_capacity(entries.len());
        for (n, _n2, v, sym) in entries {
            base_norms.push(n);
            base_vecs.push(v);
            base_syms.push(sym);
        }

        let mut tf_dirs24 = [[0.0f64; 4]; 24];
        for i in 0..12 {
            let d0 = TAIL_FREE_DIRS_48[i].0;
            tf_dirs24[i] = [d0[0] as f64, d0[1] as f64, d0[2] as f64, d0[3] as f64];
            let d1 = TAIL_FREE_DIRS_48[24 + i].0;
            tf_dirs24[12 + i] = [d1[0] as f64, d1[1] as f64, d1[2] as f64, d1[3] as f64];
        }

        Self {
            tail_len,
            base_syms,
            base_vecs,
            base_norms,
            tf_dirs24,
        }
    }

    pub fn num_unique_base(&self) -> usize {
        self.base_syms.len()
    }

    /// Precompute a 4x4 chunk metric `R` (`R^T R = D_4`) for exact Hessian-weighted quantization.
    pub fn prepare_chunk_metric(&self, d4: &[[f64; 4]; 4]) -> ChunkMetric {
        let r = cholesky_upper_4x4(d4);
        let mut tf_u = [[0.0f64; 4]; 24];
        let mut tf_u_norm2 = [0.0f64; 24];
        for j in 0..24 {
            let u = matvec_upper_4x4(&r, self.tf_dirs24[j]);
            tf_u[j] = u;
            tf_u_norm2[j] = dot4(u, u);
        }

        // For T = 1 and T = 2 (<= 768 base vectors), precompute transformed base vectors
        // so Hessian-metric search is 100% exact!
        let (general_u, general_u_norm2) = if self.tail_len == 1 || self.tail_len == 2 {
            let mut gu = Vec::with_capacity(self.base_vecs.len());
            let mut gn2 = Vec::with_capacity(self.base_vecs.len());
            for &v in &self.base_vecs {
                let u = matvec_upper_4x4(&r, v);
                gu.push(u);
                gn2.push(dot4(u, u));
            }
            (gu, gn2)
        } else {
            (Vec::new(), Vec::new())
        };

        ChunkMetric {
            r,
            tf_u,
            tf_u_norm2,
            general_u,
            general_u_norm2,
        }
    }

    /// Exact Euclidean nearest neighbor in the codebook (in unscaled doubled coordinates:
    /// finds `sym` minimizing `||target - sym.decode_w()||_2^2`).
    #[inline]
    pub fn quantize_euclidean(&self, target: [f64; 4]) -> (Symbol, [f64; 4]) {
        if self.tail_len == 0 {
            return self.quantize_tf_euclidean(target);
        }
        self.quantize_general_euclidean(target)
    }

    /// Exact O(1) Euclidean nearest neighbor for tail-free `T = 0` (193 symbols).
    /// Exploits constant shell norms (`||d||^2 = 4` for twist 0, `8` for twist 1).
    #[inline]
    fn quantize_tf_euclidean(&self, v: [f64; 4]) -> (Symbol, [f64; 4]) {
        let [a, b, c, d] = v;
        let v_norm2 = a * a + b * b + c * c + d * d;

        // Compute all 24 signed projections using the same 20-add structure as build_table24!
        let ab_p = a + b;
        let ab_m = a - b;
        let cd_p = c + d;
        let cd_m = c - d;

        let dots0: [f64; 12] = [
            2.0 * a,
            2.0 * b,
            2.0 * c,
            2.0 * d,
            ab_p + cd_p,
            ab_p + cd_m,
            ab_p - cd_m,
            ab_p - cd_p,
            ab_m + cd_p,
            ab_m + cd_m,
            ab_m - cd_m,
            ab_m - cd_p,
        ];
        let dots1: [f64; 12] = [
            -2.0 * ab_p,
            2.0 * ab_m,
            -2.0 * cd_p,
            2.0 * cd_m,
            -2.0 * (b + d),
            -2.0 * (b + c),
            2.0 * (c - b),
            2.0 * (d - b),
            -2.0 * (a + d),
            -2.0 * (a + c),
            2.0 * (c - a),
            2.0 * (d - a),
        ];

        // Best twist-0 direction (norm^2 = 4)
        let mut best_j0 = 0usize;
        let mut best_p0 = dots0[0].abs();
        let mut best_neg0 = dots0[0] < 0.0;
        for j in 1..12 {
            let p = dots0[j].abs();
            if p > best_p0 {
                best_p0 = p;
                best_j0 = j;
                best_neg0 = dots0[j] < 0.0;
            }
        }

        // Best twist-1 direction (norm^2 = 8)
        let mut best_j1 = 0usize;
        let mut best_p1 = dots1[0].abs();
        let mut best_neg1 = dots1[0] < 0.0;
        for j in 1..12 {
            let p = dots1[j].abs();
            if p > best_p1 {
                best_p1 = p;
                best_j1 = j;
                best_neg1 = dots1[j] < 0.0;
            }
        }

        // Compare against zero symbol (dist^2 = v_norm2) and all 4 octaves for twist 0 and twist 1.
        // dist^2 = v_norm2 - 2 * scale * p + scale^2 * dir_norm2
        // Minimize delta = scale^2 * dir_norm2 - 2 * scale * p (zero has delta = 0).
        let mut best_delta = 0.0f64;
        let mut best_sym = Symbol::ZERO;
        let mut best_vec = [0.0f64; 4];

        for oct in 0..4u8 {
            let s = (1u32 << oct) as f64;
            let s2 = s * s;

            let delta0 = 4.0 * s2 - 2.0 * s * best_p0;
            if delta0 < best_delta {
                best_delta = delta0;
                let unit = best_j0 as u8 + if best_neg0 { 12 } else { 0 };
                best_sym = Symbol::tail_free(unit, 0, oct);
                let sign = if best_neg0 { -s } else { s };
                let d0 = self.tf_dirs24[best_j0];
                best_vec = [d0[0] * sign, d0[1] * sign, d0[2] * sign, d0[3] * sign];
            }

            let delta1 = 8.0 * s2 - 2.0 * s * best_p1;
            if delta1 < best_delta {
                best_delta = delta1;
                let unit = best_j1 as u8 + if best_neg1 { 12 } else { 0 };
                best_sym = Symbol::tail_free(unit, 1, oct);
                let sign = if best_neg1 { -s } else { s };
                let d1 = self.tf_dirs24[12 + best_j1];
                best_vec = [d1[0] * sign, d1[1] * sign, d1[2] * sign, d1[3] * sign];
            }
        }
        let _ = v_norm2;
        (best_sym, best_vec)
    }

    /// Exact Euclidean nearest neighbor for general `T ∈ 1..=4` via radius-pruned binary search.
    fn quantize_general_euclidean(&self, target: [f64; 4]) -> (Symbol, [f64; 4]) {
        let mut best_dist2 = dot4(target, target);
        let mut best_sym = Symbol::ZERO;
        let mut best_vec = [0.0f64; 4];

        let n = self.base_vecs.len();
        for oct in 0..4u8 {
            let s = (1u32 << oct) as f64;
            let inv_s = 1.0 / s;
            let s2 = s * s;
            let scaled = [
                target[0] * inv_s,
                target[1] * inv_s,
                target[2] * inv_s,
                target[3] * inv_s,
            ];
            let target_norm = dot4(scaled, scaled).sqrt();
            let mut best_scaled_dist2 = best_dist2 / s2;
            let mut best_scaled_dist = best_scaled_dist2.sqrt();

            // Binary search for starting index near `target_norm`.
            let center = self
                .base_norms
                .partition_point(|&rn| rn < target_norm);

            // Expand outward right from `center`.
            let mut i = center;
            while i < n {
                if self.base_norms[i] - target_norm >= best_scaled_dist {
                    break;
                }
                let bv = self.base_vecs[i];
                let d2 = dist2_4(scaled, bv);
                if d2 < best_scaled_dist2 {
                    best_scaled_dist2 = d2;
                    best_scaled_dist = d2.sqrt();
                    best_dist2 = d2 * s2;
                    let mut sym = self.base_syms[i];
                    sym.octave = oct;
                    best_sym = sym;
                    best_vec = [bv[0] * s, bv[1] * s, bv[2] * s, bv[3] * s];
                }
                i += 1;
            }

            // Expand outward left from `center`.
            let mut j = center;
            while j > 0 {
                j -= 1;
                if target_norm - self.base_norms[j] >= best_scaled_dist {
                    break;
                }
                let bv = self.base_vecs[j];
                let d2 = dist2_4(scaled, bv);
                if d2 < best_scaled_dist2 {
                    best_scaled_dist2 = d2;
                    best_scaled_dist = d2.sqrt();
                    best_dist2 = d2 * s2;
                    let mut sym = self.base_syms[j];
                    sym.octave = oct;
                    best_sym = sym;
                    best_vec = [bv[0] * s, bv[1] * s, bv[2] * s, bv[3] * s];
                }
            }
        }

        (best_sym, best_vec)
    }

    /// Exact (for `T = 0, 1, 2`) or shortlisted (for `T = 3, 4`) Hessian-weighted nearest neighbor:
    /// minimizes `(target - w)^T D_4 (target - w) = ||R * (target - w)||_2^2`.
    #[inline]
    pub fn quantize_metric(&self, target: [f64; 4], metric: &ChunkMetric) -> (Symbol, [f64; 4]) {
        let z = matvec_upper_4x4(&metric.r, target);
        if self.tail_len == 0 {
            // Exact search across all 24 positive directions x 2 signs x 4 octaves + zero.
            let mut best_delta = 0.0f64;
            let mut best_sym = Symbol::ZERO;
            let mut best_vec = [0.0f64; 4];

            for j in 0..24 {
                let p_signed = dot4(z, metric.tf_u[j]);
                let p = p_signed.abs();
                let n2 = metric.tf_u_norm2[j];
                // Optimal continuous scale alpha = p / n2; check candidate octaves.
                for oct in 0..4u8 {
                    let s = (1u32 << oct) as f64;
                    let delta = (s * s) * n2 - 2.0 * s * p;
                    if delta < best_delta {
                        best_delta = delta;
                        let neg = p_signed < 0.0;
                        let twist = if j >= 12 { 1u8 } else { 0u8 };
                        let base_u = if j >= 12 { (j - 12) as u8 } else { j as u8 };
                        let unit = base_u + if neg { 12 } else { 0 };
                        best_sym = Symbol::tail_free(unit, twist, oct);
                        let sign = if neg { -s } else { s };
                        let dj = self.tf_dirs24[j];
                        best_vec = [dj[0] * sign, dj[1] * sign, dj[2] * sign, dj[3] * sign];
                    }
                }
            }
            return (best_sym, best_vec);
        }

        if !metric.general_u.is_empty() {
            // Exact Hessian-metric search for T = 1, 2 (192 or 768 base vectors).
            let mut best_delta = 0.0f64;
            let mut best_sym = Symbol::ZERO;
            let mut best_vec = [0.0f64; 4];
            for (idx, (&u, &n2)) in metric
                .general_u
                .iter()
                .zip(metric.general_u_norm2.iter())
                .enumerate()
            {
                let p = dot4(z, u);
                if p <= 0.0 {
                    continue;
                }
                // Find nearest octave to alpha = p / n2
                let alpha = p / n2;
                let oct_est = if alpha <= 1.5 {
                    0u8
                } else if alpha <= 3.0 {
                    1u8
                } else if alpha <= 6.0 {
                    2u8
                } else {
                    3u8
                };
                let lo = oct_est.saturating_sub(1);
                let hi = (oct_est + 1).min(3);
                for oct in lo..=hi {
                    let s = (1u32 << oct) as f64;
                    let delta = (s * s) * n2 - 2.0 * s * p;
                    if delta < best_delta {
                        best_delta = delta;
                        let mut sym = self.base_syms[idx];
                        sym.octave = oct;
                        best_sym = sym;
                        let bv = self.base_vecs[idx];
                        best_vec = [bv[0] * s, bv[1] * s, bv[2] * s, bv[3] * s];
                    }
                }
            }
            return (best_sym, best_vec);
        }

        // For T = 3, 4: start from exact Euclidean nearest neighbor, then run exact 4x4
        // Hessian-metric local digit-pair coordinate descent over (d1, d0) and (d3, d2) + octave!
        let mut best_dist2 = dot4(z, z);
        let mut best_sym = Symbol::ZERO;
        let mut best_vec = [0.0f64; 4];

        let eval_cand = |sym: Symbol,
                         best_d2: &mut f64,
                         best_s: &mut Symbol,
                         best_v: &mut [f64; 4]| {
            let wq = sym.decode_w().0;
            let w = [wq[0] as f64, wq[1] as f64, wq[2] as f64, wq[3] as f64];
            let diff = [
                target[0] - w[0],
                target[1] - w[1],
                target[2] - w[2],
                target[3] - w[3],
            ];
            let rz = matvec_upper_4x4(&metric.r, diff);
            let d2 = dot4(rz, rz);
            if d2 < *best_d2 {
                *best_d2 = d2;
                *best_s = sym;
                *best_v = w;
            }
        };

        let (euc_sym, _) = self.quantize_general_euclidean(target);
        eval_cand(euc_sym, &mut best_dist2, &mut best_sym, &mut best_vec);

        // Also seed from a tight radius window around the Euclidean solution's norm.
        let n = self.base_vecs.len();
        let target_norm = dot4(target, target).sqrt();
        for oct in 0..4u8 {
            let s = (1u32 << oct) as f64;
            let scaled_norm = target_norm / s;
            let center = self.base_norms.partition_point(|&rn| rn < scaled_norm);
            let lo = center.saturating_sub(24);
            let hi = (center + 24).min(n);
            for i in lo..hi {
                let bv = self.base_vecs[i];
                let w = [bv[0] * s, bv[1] * s, bv[2] * s, bv[3] * s];
                let diff = [
                    target[0] - w[0],
                    target[1] - w[1],
                    target[2] - w[2],
                    target[3] - w[3],
                ];
                let rz = matvec_upper_4x4(&metric.r, diff);
                let d2 = dot4(rz, rz);
                if d2 < best_dist2 {
                    best_dist2 = d2;
                    let mut sym = self.base_syms[i];
                    sym.octave = oct;
                    best_sym = sym;
                    best_vec = w;
                }
            }
        }

        // Local exact digit-pair refinement on the winning symbol (2 sweeps: low pair, high pair).
        if !best_sym.is_zero {
            let base = best_sym;
            // Sweep all 16 combinations of (d1, d0)
            for d1 in 0..4u8 {
                for d0 in 0..4u8 {
                    let mut cand = base;
                    cand.digits[0] = d0;
                    cand.digits[1] = d1;
                    eval_cand(cand, &mut best_dist2, &mut best_sym, &mut best_vec);
                }
            }
            // Sweep upper digits (d2 for T=3; (d3, d2) for T=4) around the improved best_sym
            let base2 = best_sym;
            if self.tail_len == 3 {
                for d2 in 0..4u8 {
                    let mut cand = base2;
                    cand.digits[2] = d2;
                    eval_cand(cand, &mut best_dist2, &mut best_sym, &mut best_vec);
                }
            } else if self.tail_len == 4 {
                for d3 in 0..4u8 {
                    for d2 in 0..4u8 {
                        let mut cand = base2;
                        cand.digits[2] = d2;
                        cand.digits[3] = d3;
                        eval_cand(cand, &mut best_dist2, &mut best_sym, &mut best_vec);
                    }
                }
            }
        }
        (best_sym, best_vec)
    }
}

#[inline]
pub fn dot4(a: [f64; 4], b: [f64; 4]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
}

#[inline]
fn dist2_4(a: [f64; 4], b: [f64; 4]) -> f64 {
    let d0 = a[0] - b[0];
    let d1 = a[1] - b[1];
    let d2 = a[2] - b[2];
    let d3 = a[3] - b[3];
    d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3
}

/// Upper-triangular Cholesky factor `R` such that `R^T * R = A` for a 4x4 SPD matrix `A`.
pub fn cholesky_upper_4x4(a: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut r = [[0.0f64; 4]; 4];
    for i in 0..4 {
        for j in i..4 {
            let mut sum = a[i][j];
            for k in 0..i {
                sum -= r[k][i] * r[k][j];
            }
            if i == j {
                r[i][i] = sum.max(1e-12).sqrt();
            } else {
                r[i][j] = sum / r[i][i];
            }
        }
    }
    r
}

#[inline]
pub fn matvec_upper_4x4(r: &[[f64; 4]; 4], v: [f64; 4]) -> [f64; 4] {
    [
        r[0][0] * v[0] + r[0][1] * v[1] + r[0][2] * v[2] + r[0][3] * v[3],
        r[1][1] * v[1] + r[1][2] * v[2] + r[1][3] * v[3],
        r[2][2] * v[2] + r[2][3] * v[3],
        r[3][3] * v[3],
    ]
}

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Effective Post-Training Quantization (PTQ) and QAT helpers for Twindragon.

pub mod fspec3_ptq;
pub mod gauge;
pub mod htwist_ptq;
pub mod ldlq;
pub mod lowrank_balance;
pub mod polytope_rtn;
pub mod ptq;
pub mod search;
pub mod trellis_ldlq;

pub use fspec3_ptq::{
    evaluate_fspec3_layer, quantize_matrix_fspec3, quantize_matrix_fspec3_layer_par,
    quantize_matrix_fspec3_par, Fspec3Codebook, Fspec3Layer, Fspec3PtqConfig,
};
pub use gauge::{
    apply_column_gauge_to_downstream, compute_free_column_gauge, compute_guarded_vo_column_gauge,
    refine_htwist_gauge_par, should_rescale_vo, GaugeDescentConfig, GaugeInit, GaugeMode,
    NullSpaceProjector,
};
pub use htwist_ptq::{
    quantize_htwist_euclidean, quantize_htwist_euclidean_constrained, quantize_matrix_htwist,
    quantize_matrix_htwist_constrained, quantize_matrix_htwist_constrained_par,
    quantize_matrix_htwist_imatrix_par, quantize_matrix_htwist_nested_par,
    quantize_matrix_htwist_par, resolve_group_size_for_cols, resolve_scale_mode_for_cols,
    HTwistCosetConstraint, HTwistLayer, HTwistPreparedHessian, HTwistPtqConfig,
};
pub use ldlq::{transform_hessian_rht, Block4Ldl};
pub use lowrank_balance::{
    balance_lowrank_hurwitz, evaluate_balanced_lowrank_quantized, generate_qwen3_mlp_residual,
    u_mul_uinv_is_identity, verify_unimodular_det, LowRankBalanceMode, LowRankBalanceResult,
    LowRankCodebook, LowRankQuantConfig, QuantizedFactor, QuantizedLowRankMetrics,
};
pub use polytope_rtn::quantize_matrix_polytope_rtn_par;
pub use ptq::{
    quantize_matrix, ste_quantize_tail_free_f32, IncoherenceMode, PtqConfig, PtqMetrics,
    QuantizedLayer, ScaleMode,
};
pub use search::{ChunkMetric, CodebookSearch};
pub use trellis_ldlq::{
    eval_hessian_sqnr_dense, quantize_matrix_polytope_ldlq_par, quantize_matrix_trellis_ldlq,
    quantize_matrix_trellis_ldlq_layer_par, quantize_matrix_trellis_ldlq_par,
    quantize_matrix_trellis_ldlq_prepared_par, TrellisLayer, TrellisPreparedHessian,
    TrellisPtqConfig, MAX_TRELLIS_FEEDBACK_TAPS,
};

#[cfg(test)]
mod tests {
    use super::*;
    use twindragon_core::enumerate_rate_class;

    #[test]
    fn exact_tf_search_matches_brute_force() {
        let cb = CodebookSearch::new(0);
        let all_syms = enumerate_rate_class(0);
        let test_vecs = [
            [0.0, 0.0, 0.0, 0.0],
            [0.1, -0.2, 0.05, 0.15],
            [3.7, -1.2, 5.4, -2.9],
            [-14.2, 8.8, -0.3, 1.1],
            [20.0, -20.0, 20.0, -20.0],
            [1.4, 1.5, 1.6, -1.3],
        ];
        for &v in &test_vecs {
            let (_, q_fast) = cb.quantize_euclidean(v);
            let d_fast: f64 = (0..4).map(|i| (v[i] - q_fast[i]).powi(2)).sum();
            let d_brute = all_syms
                .iter()
                .map(|s| {
                    let w = s.decode_w().0;
                    (0..4).map(|i| (v[i] - w[i] as f64).powi(2)).sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                (d_fast - d_brute).abs() < 1e-9,
                "fast={d_fast} brute={d_brute} for v={v:?}"
            );
        }
    }

    #[test]
    fn exact_t1_t2_search_matches_brute_force() {
        for t in [1u8, 2u8] {
            let cb = CodebookSearch::new(t);
            let all_syms = enumerate_rate_class(t);
            let v = [11.3, -17.8, 5.2, -9.6];
            let (_, q_fast) = cb.quantize_euclidean(v);
            let d_fast: f64 = (0..4).map(|i| (v[i] - q_fast[i]).powi(2)).sum();
            let d_brute = all_syms
                .iter()
                .map(|s| {
                    let w = s.decode_w().0;
                    (0..4).map(|i| (v[i] - w[i] as f64).powi(2)).sum::<f64>()
                })
                .fold(f64::INFINITY, f64::min);
            assert!(
                (d_fast - d_brute).abs() < 1e-9,
                "T={t} fast={d_fast} brute={d_brute}"
            );
        }
    }

    #[test]
    fn block4_ldl_reconstructs_hessian() {
        let k = 16;
        // Build random SPD Hessian H = A^T A + 0.1 I
        let mut h = vec![0.0f64; k * k];
        for i in 0..k {
            for j in 0..k {
                let mut sum = 0.0;
                for m in 0..k {
                    let a = (((i * 17 + m * 31) % 19) as f64 - 9.0) * 0.1;
                    let b = (((j * 17 + m * 31) % 19) as f64 - 9.0) * 0.1;
                    sum += a * b;
                }
                if i == j {
                    sum += 0.5;
                }
                h[i * k + j] = sum;
            }
        }
        let ldl = Block4Ldl::factorize(&h, k, 0.0);
        // Verify L * D * L^T == H (within damp tolerance)
        let chunks = k / 4;
        let mut recon = vec![0.0f64; k * k];
        for r_blk in 0..chunks {
            for c_blk in 0..chunks {
                let mut blk = [[0.0f64; 4]; 4];
                for m in 0..=r_blk.min(c_blk) {
                    let l_rm = if r_blk == m {
                        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
                    } else {
                        *ldl.l_block(r_blk, m)
                    };
                    let l_cm = if c_blk == m {
                        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
                    } else {
                        *ldl.l_block(c_blk, m)
                    };
                    let dm = ldl.d_blocks[m];
                    // tmp = l_rm * dm
                    let mut tmp = [[0.0f64; 4]; 4];
                    for i in 0..4 {
                        for p in 0..4 {
                            for j in 0..4 {
                                tmp[i][j] += l_rm[i][p] * dm[p][j];
                            }
                        }
                    }
                    // blk += tmp * l_cm^T
                    for i in 0..4 {
                        for j in 0..4 {
                            for p in 0..4 {
                                blk[i][j] += tmp[i][p] * l_cm[j][p];
                            }
                        }
                    }
                }
                for i in 0..4 {
                    for j in 0..4 {
                        recon[(4 * r_blk + i) * k + (4 * c_blk + j)] = blk[i][j];
                    }
                }
            }
        }
        for i in 0..k * k {
            assert!((recon[i] - h[i]).abs() < 1e-6, "LDL recon mismatch at {i}: {} vs {}", recon[i], h[i]);
        }
    }
}

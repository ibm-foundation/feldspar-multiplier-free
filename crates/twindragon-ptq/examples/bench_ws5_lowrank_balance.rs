// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! WS-5 Benchmark: Unimodular LLL + Seysen Lattice Balancing for Integer Low-Rank Factors.
//!
//! Sweeps:
//! - Ranks: `r in {32, 64}`
//! - Codebooks: `{Td-24 (|w| <= 2), H2-Twist (|w| <= 6)}`
//! - Scale modes: `{GroupPow2 (G128), FP16 (GroupFloat G128)}`
//! - Balancing modes: `{Svd, RhtDiag, SeysenLll}`
//!
//! Prints a comparison table of Hessian-SQNR (dB), gain vs SVD, Seysen condition number,
//! unimodular certificate verification, and max intermediate `int32` bitwidth (at `d = 16,384`).

use twindragon_ptq::lowrank_balance::{
    balance_lowrank_hurwitz, evaluate_balanced_lowrank_quantized, generate_qwen3_mlp_residual,
    u_mul_uinv_is_identity, verify_unimodular_det, LowRankBalanceMode, LowRankCodebook,
    LowRankQuantConfig,
};
use twindragon_ptq::ScaleMode;

fn scale_mode_label(mode: ScaleMode) -> &'static str {
    match mode {
        ScaleMode::GroupPowerOfTwo { .. } => "GroupPow2",
        ScaleMode::GroupFloat { .. } => "FP16",
        ScaleMode::PowerOfTwo => "RowPow2",
        ScaleMode::RowFloat => "RowFloat",
    }
}

fn run_suite(title: &str, m: usize, n: usize, skewed_adapter: bool) {
    println!();
    println!("========================================================================================================================");
    println!("  WS-5 Low-Rank Lattice Balancing Benchmark: {title} (m={m}, n={n}, d_bound=16,384)");
    println!("========================================================================================================================");
    println!(
        "{:<4} | {:<9} | {:<9} | {:<10} | {:>11} | {:>10} | {:>11} | {:>8} | {:>9} | {:>9}",
        "rank",
        "codebook",
        "scale",
        "mode",
        "H-SQNR (dB)",
        "vs SVD",
        "Seysen Cond",
        "Max i32b",
        "Overflows",
        "U steps"
    );
    println!(
        "{:-<4}-+-{:-<9}-+-{:-<9}-+-{:-<10}-+-{:-<11}-+-{:-<10}-+-{:-<11}-+-{:-<8}-+-{:-<9}-+-{:-<9}",
        "", "", "", "", "", "", "", "", "", ""
    );

    for &rank in &[32usize, 64usize] {
        let (mut l_mat, mut r_mat, h_reg) =
            generate_qwen3_mlp_residual(m, rank, n, 0x2026_0000 + rank as u64);

        if skewed_adapter {
            // Apply exact block-8 unimodular integer shear chains (condition number ~10^3-10^4)
            // to simulate non-orthogonal LoRA / MoE shared adapter factors where columns of L and
            // rows of R are strongly coupled without exceeding IEEE-754 f64 mantissa precision.
            let mut u = vec![0i64; rank * rank];
            let mut u_inv = vec![0i64; rank * rank];
            for i in 0..rank {
                u[i * rank + i] = 1;
                u_inv[i * rank + i] = 1;
            }
            for blk in (0..rank).step_by(8) {
                let end = (blk + 8).min(rank);
                for i in blk..(end - 1) {
                    let q = if i % 2 == 0 { 2i64 } else { -1i64 };
                    for row in 0..rank {
                        u[row * rank + (i + 1)] += q * u[row * rank + i];
                    }
                    for col in 0..rank {
                        u_inv[i * rank + col] -= q * u_inv[(i + 1) * rank + col];
                    }
                }
                if end - blk >= 4 {
                    for row in 0..rank {
                        u[row * rank + (end - 1)] += u[row * rank + blk];
                    }
                    for col in 0..rank {
                        u_inv[blk * rank + col] -= u_inv[(end - 1) * rank + col];
                    }
                }
            }
            assert!(u_mul_uinv_is_identity(&u, &u_inv, rank));
            let mut l_new = vec![0.0f64; m * rank];
            for i in 0..m {
                for p in 0..rank {
                    let lip = l_mat[i * rank + p];
                    for j in 0..rank {
                        l_new[i * rank + j] += lip * (u[p * rank + j] as f64);
                    }
                }
            }
            let mut r_new = vec![0.0f64; rank * n];
            for i in 0..rank {
                for p in 0..rank {
                    let c = u_inv[i * rank + p] as f64;
                    if c == 0.0 {
                        continue;
                    }
                    for j in 0..n {
                        r_new[i * n + j] += c * r_mat[p * n + j];
                    }
                }
            }
            l_mat = l_new;
            r_mat = r_new;
        }

        let res_svd = balance_lowrank_hurwitz(
            &l_mat,
            &r_mat,
            m,
            rank,
            n,
            Some(&h_reg),
            LowRankBalanceMode::Svd,
        );
        let res_rht = balance_lowrank_hurwitz(
            &l_mat,
            &r_mat,
            m,
            rank,
            n,
            Some(&h_reg),
            LowRankBalanceMode::RhtDiag,
        );
        let res_sey = balance_lowrank_hurwitz(
            &l_mat,
            &r_mat,
            m,
            rank,
            n,
            Some(&h_reg),
            LowRankBalanceMode::SeysenLll,
        );

        let u = res_sey.u_int.as_ref().unwrap();
        let u_inv = res_sey.u_inv_int.as_ref().unwrap();
        assert!(u_mul_uinv_is_identity(u, u_inv, rank));
        assert_eq!(verify_unimodular_det(u, u_inv, rank).unwrap().abs(), 1);

        let results = [&res_svd, &res_rht, &res_sey];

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
                let mut svd_sqnr = 0.0f64;
                for res in results {
                    let (metrics, _, _) = evaluate_balanced_lowrank_quantized(
                        &l_mat,
                        &r_mat,
                        res,
                        Some(&h_reg),
                        &cfg,
                    );
                    if res.mode == LowRankBalanceMode::Svd {
                        svd_sqnr = metrics.hessian_sqnr_db;
                    }
                    let delta = metrics.hessian_sqnr_db - svd_sqnr;
                    let delta_str = if res.mode == LowRankBalanceMode::Svd {
                        "  (base)  ".to_string()
                    } else {
                        format!("{:+8.2} dB", delta)
                    };
                    println!(
                        "{:<4} | {:<9} | {:<9} | {:<10} | {:>11.2} | {:>10} | {:>11.4} | {:>7.2}b | {:>9} | {:>9}",
                        rank,
                        codebook.name(),
                        scale_mode_label(scale_mode),
                        res.mode.name(),
                        metrics.hessian_sqnr_db,
                        delta_str,
                        metrics.seysen_cond,
                        metrics.max_int32_bitwidth,
                        metrics.int32_overflows,
                        res.unimodular_steps,
                    );
                }
            }
        }
        println!(
            "{:-<4}-+-{:-<9}-+-{:-<9}-+-{:-<10}-+-{:-<11}-+-{:-<10}-+-{:-<11}-+-{:-<8}-+-{:-<9}-+-{:-<9}",
            "", "", "", "", "", "", "", "", "", ""
        );
    }
}

fn main() {
    run_suite("Qwen3 MLP Residual (SVD Split + Anisotropic H_reg)", 256, 512, false);
    run_suite("Skewed MoE Shared Adapter (Non-Orthogonal Basis + H_reg)", 256, 512, true);
}

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Real Wall-Clock Apple Silicon / CPU Benchmark for Bit-Plane-Separated Nested `H-Twist` (`H4 ⊃ H3 ⊃ H2`).
//!
//! Uses cache-busting multi-matrix banks (> 150 MB, well above M3 Max 48 MB SLC) so EVERY timing
//! measures genuine DRAM-bandwidth-bound `b=1` CPU decode latency, effective GB/s, and full-model
//! tok/s across:
//!   - Qwen3-30B-A3B   (48L, d=2048, 128x top-8 inter=768)
//!   - Qwen3-235B-A22B (94L, d=4096, 128x top-8 inter=1536)
//!   - Dense Qwen3-32B (64L, d=5120, inter=25600)

use twindragon_core::{generate_rht_signs_from_mask64, HTwistSymbol, TD_RHT64_SIGN_MASK};
use twindragon_kernels::{
    matvec_htwist_dot_grouped_par, moe_swiglu_nested_work_balanced_par, parallel_run,
    swiglu_nested_cpu_prequant_par, HTwistGroupedDotMatrix, HTwistNestedColDownMatrix,
    HTwistNestedSoaMatrix, NestedSwiGluConfig,
};
use std::time::Instant;

fn make_h4_symbols(rows: usize, cols: usize, seed: u64) -> (Vec<HTwistSymbol>, Vec<f64>) {
    let chunks = cols / 4;
    let ng = cols / 128;
    let mut st = seed;
    let mut syms = Vec::with_capacity(rows * chunks);
    for _ in 0..rows * chunks {
        let mut q = [0i32; 4];
        for i in 0..4 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            q[i] = 2 * (((st >> 40) & 15) as i32) - 15;
        }
        st = st
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        syms.push(HTwistSymbol::from_odd_coords(q, ((st >> 63) & 1) as u8, 4));
    }
    let scales = vec![0.005f64; rows * ng];
    (syms, scales)
}

fn bench_bank<F: FnMut(usize)>(n_bank: usize, warmup: usize, iters: usize, mut f: F) -> f64 {
    for w in 0..warmup {
        f(w % n_bank);
    }
    let t0 = Instant::now();
    for it in 0..iters {
        f(it % n_bank);
    }
    t0.elapsed().as_secs_f64() / iters as f64
}

fn main() {
    let threads = std::env::args()
        .nth(1)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(10); // Default 10 P-cores on M3 Max!

    println!("=== Twindragon Nested Bit-Plane SoA CPU Microbenchmark ({threads} threads) ===\n");

    // =========================================================================
    // 1. Cache-Busting Large Dense Projection Bank (Qwen3-32B FFN shape: [5120 x 5120] x 12 = ~170 MB)
    // =========================================================================
    {
        let rows = 5120usize;
        let cols = 5120usize;
        let n_bank = 12usize; // 12 * 14.3 MB = 172 MB >> 48 MB SLC!
        let signs = Some(generate_rht_signs_from_mask64(cols, TD_RHT64_SIGN_MASK));
        println!(
            "--- 1. Cache-Busting Dense MatVec Bank: {n_bank} x [{rows} x {cols}] ({:.1} MB total @ H4) ---",
            (n_bank * rows * cols) as f64 * 4.375 / 8.0 / (1024.0 * 1024.0)
        );

        let mut aos_bank = Vec::with_capacity(n_bank);
        let mut soa_bank = Vec::with_capacity(n_bank);
        for i in 0..n_bank {
            let (syms, scales) = make_h4_symbols(rows, cols, 0x1000 + i as u64);
            let mut aos = HTwistGroupedDotMatrix::from_parts(
                &syms,
                rows,
                cols / 4,
                4,
                32,
                &scales,
                signs.clone(),
                64,
            );
            aos.repack_r4_inplace();
            let soa = HTwistNestedSoaMatrix::from_symbols(
                &syms,
                rows,
                cols / 4,
                &scales,
                signs.clone(),
                64,
            );
            aos_bank.push(aos);
            soa_bank.push(soa);
        }

        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.037).sin()).collect();
        let mut xw = Vec::new();
        let mut xt0 = Vec::new();
        let mut xt1 = Vec::new();
        let mut xs = Vec::new();
        let mut xlut = Vec::new();
        soa_bank[0].prepare_activation(&x, 63, &mut xw, &mut xt0, &mut xt1, &mut xs, &mut xlut);
        // Simulate non-uniform activation scales (like o_proj across attention heads) for block early-exit test
        let mut xs_skew = xs.clone();
        for (g, s) in xs_skew.iter_mut().enumerate() {
            let blk = g / 2;
            *s = if blk % 4 == 0 {
                1.0
            } else if blk % 4 == 1 {
                0.28
            } else {
                0.08
            };
        }

        let mut out = vec![0.0f32; rows];
        let n_quads = rows / 4;
        // 25% quads -> H4, 35% -> H2, 40% -> skip (0)
        let rates_25_35_40: Vec<u8> = (0..n_quads)
            .map(|q| {
                let r = q % 20;
                if r < 5 { 4 } else if r < 12 { 2 } else { 0 }
            })
            .collect();
        // Zero-pruning: 25% -> H4, 75% -> H2
        let rates_25_75: Vec<u8> = (0..n_quads).map(|q| if q % 4 == 0 { 4 } else { 2 }).collect();
        // Incremental refinement targets: 25% of quads refined H2 -> H4
        let refine_25: Vec<u8> = (0..n_quads).map(|q| if q % 4 == 0 { 4 } else { 2 }).collect();

        let t_aos4 = bench_bank(n_bank, 4, 36, |i| {
            matvec_htwist_dot_grouped_par(&aos_bank[i], &x, &mut out, 63, threads);
        });
        let t_soa4 = bench_bank(n_bank, 4, 36, |i| {
            soa_bank[i].matvec_at_rate_prequant(4, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_soa3 = bench_bank(n_bank, 4, 36, |i| {
            soa_bank[i].matvec_at_rate_prequant(3, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_soa2 = bench_bank(n_bank, 4, 36, |i| {
            soa_bank[i].matvec_at_rate_prequant(2, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_gate_inc = bench_bank(n_bank, 4, 36, |i| {
            soa_bank[i].matvec_at_rate_prequant(2, &xt0, &xt1, &xlut, &xs, &mut out, threads);
            soa_bank[i].matvec_refine_from_h2_prequant(&refine_25, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_up_noprune = bench_bank(n_bank, 4, 36, |i| {
            soa_bank[i].matvec_row_adaptive_prequant(&rates_25_75, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_up_skip40 = bench_bank(n_bank, 4, 36, |i| {
            soa_bank[i].matvec_row_adaptive_prequant(&rates_25_35_40, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_blk_ee = bench_bank(n_bank, 4, 36, |i| {
            soa_bank[i].matvec_block_early_exit_prequant(&xt0, &xt1, &xlut, &xs_skew, 0.35, 0.05, &mut out, threads);
        });

        let w_cnt = (rows * cols) as f64;
        let show = |name: &str, t: f64, eff_bpw: f64| {
            let bytes = w_cnt * eff_bpw / 8.0;
            let gbs = bytes / t / 1e9;
            println!(
                "  {:<46} | {:>6.3} ms | {:>5.2} bpw | {:>6.1} GB/s | {:>5.2}x vs AoS H4",
                name,
                t * 1e3,
                eff_bpw,
                gbs,
                t_aos4 / t
            );
        };
        show("Flagship AoS H4 (r4_interleaved)", t_aos4, 4.375);
        show("Nested SoA H4 (all 3 planes)", t_soa4, 4.375);
        show("Nested SoA H3 (S0 + S1)", t_soa3, 3.375);
        show("Nested SoA H2 (S0 only)", t_soa2, 2.375);
        show("W_gate: H2 + 25% incremental refine -> H4", t_gate_inc, 2.375 + 0.25 * 2.0);
        show("W_up: 25% H4 / 75% H2 (zero-pruning)", t_up_noprune, 0.25 * 4.375 + 0.75 * 2.375);
        show("W_up: 25% H4 / 35% H2 / 40% skip", t_up_skip40, 0.25 * 4.375 + 0.35 * 2.375);
        show("o_proj Block Early-Exit (25%H4/75%H2)", t_blk_ee, 0.25 * 4.375 + 0.75 * 2.375);
    }

    // =========================================================================
    // 2. Column-Major Output-RHT `W_down` SAXPY Bank (Qwen3-32B: d=5120, inter=25600)
    // =========================================================================
    println!();
    {
        let d_model = 5120usize;
        let d_inter = 25600usize; // 1 layer W_down = 131M weights = 71.7 MB @ H4 (> 48 MB SLC!)
        let n_bank = 3usize; // 215 MB total!
        let out_signs = Some(generate_rht_signs_from_mask64(d_model, TD_RHT64_SIGN_MASK));
        println!(
            "--- 2. Column-Major Output-RHT W_down Bank: {n_bank} x [{d_model} x {d_inter}] ({:.1} MB total @ H4) ---",
            (n_bank * d_model * d_inter) as f64 * 4.375 / 8.0 / (1024.0 * 1024.0)
        );
        let mut col_bank = Vec::with_capacity(n_bank);
        for i in 0..n_bank {
            let (syms, scales) = make_h4_symbols(d_inter, d_model, 0x2000 + i as u64);
            col_bank.push(HTwistNestedColDownMatrix::from_col_major_symbols(
                &syms,
                d_model,
                d_inter,
                &scales,
                out_signs.clone(),
                64,
            ));
        }
        // Also compare row-major SoA H4 for W_down of the exact same shape [5120 x 25600]
        let (rm_syms, rm_scales) = make_h4_symbols(d_model, d_inter, 0x3000);
        let rm_signs = Some(generate_rht_signs_from_mask64(d_inter, TD_RHT64_SIGN_MASK));
        let rm_soa = HTwistNestedSoaMatrix::from_symbols(
            &rm_syms, d_model, d_inter / 4, &rm_scales, rm_signs, 64,
        );

        let m_act: Vec<f32> = (0..d_inter).map(|j| ((j as f32) * 0.019).cos()).collect();
        let mut xw = Vec::new();
        let mut xt0 = Vec::new();
        let mut xt1 = Vec::new();
        let mut xs = Vec::new();
        let mut xlut = Vec::new();
        rm_soa.prepare_activation(&m_act, 63, &mut xw, &mut xt0, &mut xt1, &mut xs, &mut xlut);
        let mut out = vec![0.0f32; d_model];

        let rates_all4 = vec![4u8; d_inter];
        let rates_all2 = vec![2u8; d_inter];
        let rates_25_75: Vec<u8> = (0..d_inter).map(|j| if j % 4 == 0 { 4 } else { 2 }).collect();
        let rates_25_35_40: Vec<u8> = (0..d_inter)
            .map(|j| {
                let r = j % 20;
                if r < 5 { 4 } else if r < 12 { 2 } else { 0 }
            })
            .collect();
        let rates_20_30_50: Vec<u8> = (0..d_inter)
            .map(|j| {
                let r = j % 10;
                if r < 2 { 4 } else if r < 5 { 2 } else { 0 }
            })
            .collect();

        // Row-major block-adaptive vdotq_s32 rates (100 blocks of 256 neurons across d_inter=25600!)
        let nb_down = d_inter / 256;
        let blk_25_35_40: Vec<u8> = (0..nb_down)
            .map(|b| if b < nb_down / 4 { 4 } else if b < (nb_down * 60) / 100 { 2 } else { 0 })
            .collect();
        let blk_20_30_50: Vec<u8> = (0..nb_down)
            .map(|b| if b < nb_down / 5 { 4 } else if b < nb_down / 2 { 2 } else { 0 })
            .collect();

        let t_rm4 = bench_bank(1, 2, 12, |_| {
            rm_soa.matvec_at_rate_prequant(4, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_rm_25_35_40 = bench_bank(1, 2, 12, |_| {
            rm_soa.matvec_block_adaptive_prequant(&blk_25_35_40, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_rm_20_30_50 = bench_bank(1, 2, 12, |_| {
            rm_soa.matvec_block_adaptive_prequant(&blk_20_30_50, &xt0, &xt1, &xlut, &xs, &mut out, threads);
        });
        let t_col4 = bench_bank(n_bank, 2, 12, |i| {
            col_bank[i].col_saxpy_adaptive(&m_act, &rates_all4, &mut out, threads);
        });
        let t_col2 = bench_bank(n_bank, 2, 12, |i| {
            col_bank[i].col_saxpy_adaptive(&m_act, &rates_all2, &mut out, threads);
        });
        let t_col_25_75 = bench_bank(n_bank, 2, 12, |i| {
            col_bank[i].col_saxpy_adaptive(&m_act, &rates_25_75, &mut out, threads);
        });
        let t_col_25_35_40 = bench_bank(n_bank, 2, 12, |i| {
            col_bank[i].col_saxpy_adaptive(&m_act, &rates_25_35_40, &mut out, threads);
        });
        let t_col_20_30_50 = bench_bank(n_bank, 2, 12, |i| {
            col_bank[i].col_saxpy_adaptive(&m_act, &rates_20_30_50, &mut out, threads);
        });

        let w_cnt = (d_model * d_inter) as f64;
        let show = |name: &str, t: f64, eff_bpw: f64| {
            let bytes = w_cnt * eff_bpw / 8.0;
            println!(
                "  {:<46} | {:>6.3} ms | {:>5.2} bpw | {:>6.1} GB/s | {:>5.2}x vs Row H4",
                name,
                t * 1e3,
                eff_bpw,
                bytes / t / 1e9,
                t_rm4 / t
            );
        };
        show("Row-Major SoA H4 (vdotq_s32 baseline)", t_rm4, 4.375);
        show("Row-Major vdotq Blk-Skip: 25%H4/35%H2/40%0", t_rm_25_35_40, 0.25 * 4.375 + 0.35 * 2.375);
        show("Row-Major vdotq Blk-Skip: 20%H4/30%H2/50%0", t_rm_20_30_50, 0.20 * 4.375 + 0.30 * 2.375);
        show("Col-Major Output-RHT SAXPY: 100% H4", t_col4, 4.375);
        show("Col-Major Output-RHT SAXPY: 100% H2", t_col2, 2.375);
        show("Col-Major SAXPY: 25% H4 / 75% H2 (0-prune)", t_col_25_75, 0.25 * 4.375 + 0.75 * 2.375);
        show("Col-Major SAXPY: 25% H4 / 35% H2 / 40% skip", t_col_25_35_40, 0.25 * 4.375 + 0.35 * 2.375);
        show("Col-Major SAXPY: 20% H4 / 30% H2 / 50% skip", t_col_20_30_50, 0.20 * 4.375 + 0.30 * 2.375);
    }

    // =========================================================================
    // 3. Full MoE Expert Layer Bank — Qwen3-30B-A3B (128 experts, top-8, d=2048, inter=768)
    // =========================================================================
    println!();
    {
        let d = 2048usize;
        let inter = 768usize;
        let n_exp_pool = 64usize; // 64 experts x 3 mats x 4.375 bpw = 165 MB >> 48 MB SLC!
        let signs_d = Some(generate_rht_signs_from_mask64(d, TD_RHT64_SIGN_MASK));
        let signs_i = Some(generate_rht_signs_from_mask64(inter, TD_RHT64_SIGN_MASK));
        println!(
            "--- 3. Qwen3-30B-A3B MoE Expert Pool ({n_exp_pool} experts, d={d}, inter={inter}, top-8 active) ---"
        );

        let mut gate_soa = Vec::with_capacity(n_exp_pool);
        let mut up_soa = Vec::with_capacity(n_exp_pool);
        let mut down_soa = Vec::with_capacity(n_exp_pool);
        let mut down_col = Vec::with_capacity(n_exp_pool);
        let mut gate_aos = Vec::with_capacity(n_exp_pool);
        let mut up_aos = Vec::with_capacity(n_exp_pool);
        let mut down_aos = Vec::with_capacity(n_exp_pool);

        for e in 0..n_exp_pool {
            let (sg, scg) = make_h4_symbols(inter, d, 0x4000 + e as u64 * 3);
            let (su, scu) = make_h4_symbols(inter, d, 0x4001 + e as u64 * 3);
            let (sd, scd) = make_h4_symbols(d, inter, 0x4002 + e as u64 * 3);
            let (sdc, scdc) = make_h4_symbols(inter, d, 0x5002 + e as u64 * 3);

            let mut ga = HTwistGroupedDotMatrix::from_parts(&sg, inter, d / 4, 4, 32, &scg, signs_d.clone(), 64);
            let mut ua = HTwistGroupedDotMatrix::from_parts(&su, inter, d / 4, 4, 32, &scu, signs_d.clone(), 64);
            let mut da = HTwistGroupedDotMatrix::from_parts(&sd, d, inter / 4, 4, 32, &scd, signs_i.clone(), 64);
            ga.repack_r4_inplace();
            ua.repack_r4_inplace();
            da.repack_r4_inplace();
            gate_aos.push(ga);
            up_aos.push(ua);
            down_aos.push(da);

            gate_soa.push(HTwistNestedSoaMatrix::from_symbols(&sg, inter, d / 4, &scg, signs_d.clone(), 64));
            up_soa.push(HTwistNestedSoaMatrix::from_symbols(&su, inter, d / 4, &scu, signs_d.clone(), 64));
            down_soa.push(HTwistNestedSoaMatrix::from_symbols(&sd, d, inter / 4, &scd, signs_i.clone(), 64));
            down_col.push(HTwistNestedColDownMatrix::from_col_major_symbols(&sdc, d, inter, &scdc, signs_d.clone(), 64));
        }

        let x: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.05).sin()).collect();
        let mut xw = Vec::new();
        let mut xt0 = Vec::new();
        let mut xt1 = Vec::new();
        let mut xs = Vec::new();
        let mut xlut = Vec::new();
        gate_soa[0].prepare_activation(&x, 63, &mut xw, &mut xt0, &mut xt1, &mut xs, &mut xlut);

        let mut g_out = vec![0.0f32; inter];
        let mut u_out = vec![0.0f32; inter];
        let mut d_out = vec![0.0f32; d];
        let mut dw = Vec::new();
        let mut dt0 = Vec::new();
        let mut dt1 = Vec::new();
        let mut ds = Vec::new();
        let mut dlut = Vec::new();

        let run_8_experts_aos = |step: usize, g_out: &mut [f32], u_out: &mut [f32], d_out: &mut [f32]| {
            let base = (step * 8) % n_exp_pool;
            for r in 0..8 {
                let e = (base + r) % n_exp_pool;
                matvec_htwist_dot_grouped_par(&gate_aos[e], &x, g_out, 63, threads);
                matvec_htwist_dot_grouped_par(&up_aos[e], &x, u_out, 63, threads);
                for j in 0..inter {
                    let s = g_out[j];
                    g_out[j] = (s / (1.0 + (-s).exp())) * u_out[j];
                }
                matvec_htwist_dot_grouped_par(&down_aos[e], g_out, d_out, 63, threads);
            }
        };

        let run_8_experts_soa = |step: usize,
                                  ranks: [u8; 8],
                                  g_out: &mut [f32],
                                  u_out: &mut [f32],
                                  d_out: &mut [f32],
                                  dw: &mut Vec<f32>,
                                  dt0: &mut Vec<i8>,
                                  dt1: &mut Vec<i8>,
                                  ds: &mut Vec<f32>,
                                  dlut: &mut Vec<i8>| {
            let base = (step * 8) % n_exp_pool;
            for r in 0..8 {
                let e = (base + r) % n_exp_pool;
                let k = ranks[r];
                gate_soa[e].matvec_at_rate_prequant(k, &xt0, &xt1, &xlut, &xs, g_out, threads);
                up_soa[e].matvec_at_rate_prequant(k, &xt0, &xt1, &xlut, &xs, u_out, threads);
                for j in 0..inter {
                    let s = g_out[j];
                    g_out[j] = (s / (1.0 + (-s).exp())) * u_out[j];
                }
                down_soa[e].prepare_activation(g_out, 63, dw, dt0, dt1, ds, dlut);
                down_soa[e].matvec_at_rate_prequant(k, dt0, dt1, dlut, ds, d_out, threads);
            }
        };

        // Combined Play 1 (Top-4@H4 + Bot-4@H2) + Play 2 (SwiGLU neuron-wise W_down skipping dead 40%!)
        let col_rates_hi: Vec<u8> = (0..inter)
            .map(|j| {
                let r = j % 20;
                if r < 6 { 4 } else if r < 12 { 2 } else { 0 } // 30% H4 / 30% H2 / 40% skip
            })
            .collect();
        let col_rates_lo: Vec<u8> = (0..inter)
            .map(|j| if j % 5 < 3 { 2 } else { 0 }) // 60% H2 / 40% skip
            .collect();

        let run_8_experts_stacked = |step: usize, g_out: &mut [f32], u_out: &mut [f32], d_out: &mut [f32]| {
            let base = (step * 8) % n_exp_pool;
            for r in 0..8 {
                let e = (base + r) % n_exp_pool;
                let k = if r < 4 { 4 } else { 2 };
                gate_soa[e].matvec_at_rate_prequant(k, &xt0, &xt1, &xlut, &xs, g_out, threads);
                up_soa[e].matvec_at_rate_prequant(k, &xt0, &xt1, &xlut, &xs, u_out, threads);
                for j in 0..inter {
                    let s = g_out[j];
                    g_out[j] = (s / (1.0 + (-s).exp())) * u_out[j];
                }
                let cr = if r < 4 { &col_rates_hi } else { &col_rates_lo };
                down_col[e].col_saxpy_adaptive(g_out, cr, d_out, threads);
            }
        };

        // NEW 1-barrier expert-parallel fused SwiGLU (Row-Major vdotq_s32 W_down!)
        let mut ep_outs = vec![vec![0.0f32; d]; 8];
        let run_8_experts_fused_vdotq = |step: usize, cfgs: [NestedSwiGluConfig; 8], ep_outs: &mut [Vec<f32>]| {
            let base = (step * 8) % n_exp_pool;
            let mut out_ptrs = [0usize; 8];
            for r in 0..8 {
                out_ptrs[r] = ep_outs[r].as_mut_ptr() as usize;
            }
            parallel_run(threads.min(8), |tid, total| {
                let mut r = tid;
                while r < 8 {
                    let e = (base + r) % n_exp_pool;
                    let dst = unsafe { std::slice::from_raw_parts_mut(out_ptrs[r] as *mut f32, d) };
                    swiglu_nested_cpu_prequant_par(
                        &gate_soa[e],
                        &up_soa[e],
                        &down_soa[e],
                        &xt0,
                        &xt1,
                        &xlut,
                        &xs,
                        63,
                        cfgs[r],
                        dst,
                        1,
                    );
                    r += total;
                }
            });
        };

        let t_moe_aos4 = bench_bank(8, 4, 48, |s| run_8_experts_aos(s, &mut g_out, &mut u_out, &mut d_out));
        let t_moe_soa4 = bench_bank(8, 4, 48, |s| {
            run_8_experts_soa(s, [4; 8], &mut g_out, &mut u_out, &mut d_out, &mut dw, &mut dt0, &mut dt1, &mut ds, &mut dlut);
        });
        let t_moe_soa3 = bench_bank(8, 4, 48, |s| {
            run_8_experts_soa(s, [3; 8], &mut g_out, &mut u_out, &mut d_out, &mut dw, &mut dt0, &mut dt1, &mut ds, &mut dlut);
        });
        let t_moe_soa2 = bench_bank(8, 4, 48, |s| {
            run_8_experts_soa(s, [2; 8], &mut g_out, &mut u_out, &mut d_out, &mut dw, &mut dt0, &mut dt1, &mut ds, &mut dlut);
        });
        let t_moe_top4 = bench_bank(8, 4, 48, |s| {
            run_8_experts_soa(s, [4, 4, 4, 4, 2, 2, 2, 2], &mut g_out, &mut u_out, &mut d_out, &mut dw, &mut dt0, &mut dt1, &mut ds, &mut dlut);
        });
        let t_moe_top2 = bench_bank(8, 4, 48, |s| {
            run_8_experts_soa(s, [4, 4, 2, 2, 2, 2, 2, 2], &mut g_out, &mut u_out, &mut d_out, &mut dw, &mut dt0, &mut dt1, &mut ds, &mut dlut);
        });
        let t_moe_ep_h4 = bench_bank(8, 4, 48, |s| {
            run_8_experts_fused_vdotq(s, [NestedSwiGluConfig::FULL_H4; 8], &mut ep_outs);
        });
        let t_moe_ep_top4 = bench_bank(8, 4, 48, |s| {
            run_8_experts_fused_vdotq(
                s,
                [
                    NestedSwiGluConfig::FULL_H4,
                    NestedSwiGluConfig::FULL_H4,
                    NestedSwiGluConfig::FULL_H4,
                    NestedSwiGluConfig::FULL_H4,
                    NestedSwiGluConfig::FAST_H2,
                    NestedSwiGluConfig::FAST_H2,
                    NestedSwiGluConfig::FAST_H2,
                    NestedSwiGluConfig::FAST_H2,
                ],
                &mut ep_outs,
            );
        });
        let t_moe_ep_swiglu = bench_bank(8, 4, 48, |s| {
            run_8_experts_fused_vdotq(s, [NestedSwiGluConfig::BALANCED; 8], &mut ep_outs);
        });
        let t_moe_ep_stack = bench_bank(8, 4, 48, |s| {
            run_8_experts_fused_vdotq(
                s,
                [
                    NestedSwiGluConfig::BALANCED,
                    NestedSwiGluConfig::BALANCED,
                    NestedSwiGluConfig::BALANCED,
                    NestedSwiGluConfig::BALANCED,
                    NestedSwiGluConfig::TAIL_H2_SKIP,
                    NestedSwiGluConfig::TAIL_H2_SKIP,
                    NestedSwiGluConfig::TAIL_H2_SKIP,
                    NestedSwiGluConfig::TAIL_H2_SKIP,
                ],
                &mut ep_outs,
            );
        });
        let t_moe_wb_top4 = bench_bank(8, 4, 48, |s| {
            let base = (s * 8) % n_exp_pool;
            let gs: Vec<&HTwistNestedSoaMatrix> = (0..8).map(|r| &gate_soa[(base + r) % n_exp_pool]).collect();
            let us: Vec<&HTwistNestedSoaMatrix> = (0..8).map(|r| &up_soa[(base + r) % n_exp_pool]).collect();
            let ds_m: Vec<&HTwistNestedSoaMatrix> = (0..8).map(|r| &down_soa[(base + r) % n_exp_pool]).collect();
            let cfgs = [
                NestedSwiGluConfig::FULL_H4,
                NestedSwiGluConfig::FULL_H4,
                NestedSwiGluConfig::FULL_H4,
                NestedSwiGluConfig::FULL_H4,
                NestedSwiGluConfig::FAST_H2,
                NestedSwiGluConfig::FAST_H2,
                NestedSwiGluConfig::FAST_H2,
                NestedSwiGluConfig::FAST_H2,
            ];
            let ws = [0.22f32, 0.18, 0.15, 0.12, 0.10, 0.09, 0.08, 0.06];
            d_out.fill(0.0);
            moe_swiglu_nested_work_balanced_par(&gs, &us, &ds_m, &cfgs, &ws, &xt0, &xt1, &xlut, &xs, 63, &mut d_out, threads);
        });
        let t_moe_wb_stack = bench_bank(8, 4, 48, |s| {
            let base = (s * 8) % n_exp_pool;
            let gs: Vec<&HTwistNestedSoaMatrix> = (0..8).map(|r| &gate_soa[(base + r) % n_exp_pool]).collect();
            let us: Vec<&HTwistNestedSoaMatrix> = (0..8).map(|r| &up_soa[(base + r) % n_exp_pool]).collect();
            let ds_m: Vec<&HTwistNestedSoaMatrix> = (0..8).map(|r| &down_soa[(base + r) % n_exp_pool]).collect();
            let cfgs = [
                NestedSwiGluConfig::BALANCED,
                NestedSwiGluConfig::BALANCED,
                NestedSwiGluConfig::BALANCED,
                NestedSwiGluConfig::BALANCED,
                NestedSwiGluConfig::TAIL_H2_SKIP,
                NestedSwiGluConfig::TAIL_H2_SKIP,
                NestedSwiGluConfig::TAIL_H2_SKIP,
                NestedSwiGluConfig::TAIL_H2_SKIP,
            ];
            let ws = [0.22f32, 0.18, 0.15, 0.12, 0.10, 0.09, 0.08, 0.06];
            d_out.fill(0.0);
            moe_swiglu_nested_work_balanced_par(&gs, &us, &ds_m, &cfgs, &ws, &xt0, &xt1, &xlut, &xs, 63, &mut d_out, threads);
        });
        let t_moe_stack_col = bench_bank(8, 4, 48, |s| {
            run_8_experts_stacked(s, &mut g_out, &mut u_out, &mut d_out);
        });

        // 48 layers of MoE + ~10% fixed attention/norm/lm_head overhead (~2.5 ms/tok on M3 Max)
        let attn_fixed_ms = 2.5f64;
        let show_moe = |name: &str, t_layer: f64, eff_bpw: f64| {
            let moe_ms = t_layer * 48.0 * 1e3;
            let total_ms = moe_ms + attn_fixed_ms;
            let tps = 1000.0 / total_ms;
            println!(
                "  {:<46} | {:>5.3} ms/L | {:>5.2} bpw | ~{:>5.1} tok/s (48L) | {:>5.2}x MoE",
                name,
                t_layer * 1e3,
                eff_bpw,
                tps,
                t_moe_aos4 / t_layer
            );
        };
        show_moe("Flagship AoS H4 (8 experts @ H4)", t_moe_aos4, 4.375);
        show_moe("Nested SoA H4 (seq 8 experts @ H4)", t_moe_soa4, 4.375);
        show_moe("Nested SoA H3 (seq 8 experts @ H3)", t_moe_soa3, 3.375);
        show_moe("Nested SoA H2 (seq 8 experts @ H2)", t_moe_soa2, 2.375);
        show_moe("Play 1: Top-4@H4 + Bot-4@H2 (seq)", t_moe_top4, 3.375);
        show_moe("Play 1: Top-2@H4 + Bot-6@H2 (seq)", t_moe_top2, 2.875);
        show_moe("1-Barrier EP SoA H4 (vdotq_s32)", t_moe_ep_h4, 4.375);
        show_moe("1-Barrier EP Play 1: Top-4@H4 + Bot-4@H2", t_moe_ep_top4, 3.375);
        show_moe("1-Barrier EP Play 2: SwiGLU BALANCED", t_moe_ep_swiglu, 2.40);
        show_moe("1-Barrier EP Play 1+2: Stacked (vdotq W_down)", t_moe_ep_stack, 2.01);
        show_moe("3-Wave Balanced Play 1: Top-4@H4 + Bot-4@H2", t_moe_wb_top4, 3.375);
        show_moe("3-Wave Balanced Play 1+2: Stacked (0 straggler)", t_moe_wb_stack, 2.01);
        show_moe("Old Play 1+2: ColDown SAXPY (comparison)", t_moe_stack_col, 2.91);
    }
}

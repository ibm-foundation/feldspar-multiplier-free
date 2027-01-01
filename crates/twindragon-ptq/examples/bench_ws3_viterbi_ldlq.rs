// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Benchmark for Workstream WS-3 Part B2:
//! Viterbi-LDLQ Quantizer with Survivor-Path Error Feedback (`m in {0, 2, 4}`) for `BetaTrellis`.
//!
//! Evaluates Hessian-SQNR (dB) on a realistic anisotropic-Hessian LLM weight matrix
//! (`512 x 1024`, RHT-64 periodic sign mask, G256 and G128 FP16 scales) comparing:
//! - `Td-24` LDLQ (`F24_LUT`, 1.50 base) vs `BetaTrellis` 1.50 bpw (`S in {8, 16, 32}`, `m in {0, 2, 4}`)
//! - `Td-600` LDLQ (`F600_LUT`, 2.00 base) vs `BetaTrellis` 2.00 bpw (`S in {8, 16, 32}`, `m in {0, 2, 4}`)
//! - `BetaTrellis` 2.50 bpw (`S = 16`, `m in {0, 2, 4}`)
//!
//! Reports Hessian-SQNR (dB), gain vs `Td-600` LDLQ (and `Td-24` LDLQ at 1.50 bpw),
//! gain from `m = 0 -> m = 2 -> m = 4`, effective bpw, and PTQ throughput (weights/sec).

use std::time::Instant;
use twindragon_core::{
    BetaTrellisConfig, BetaTrellisRate, F24_LUT, F600_LUT, TD_RHT64_SIGN_MASK,
};
use twindragon_ptq::{
    eval_hessian_sqnr_dense, quantize_matrix_polytope_ldlq_par,
    quantize_matrix_trellis_ldlq_prepared_par, IncoherenceMode, TrellisPreparedHessian,
    TrellisPtqConfig,
};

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

/// Generate a realistic anisotropic-Hessian LLM weight matrix (`rows x cols`) modeled after
/// `Inkling-2-Mini` / `Qwen3-1.7B` MLP & attention projections:
/// - Row-scale heterogeneous Gaussian weights with mild heavy-tail kurtosis
/// - Anisotropic correlated activation Hessian `H = (1/N) X^T X` with outlier channels,
///   AR(1) local correlations (`rho = 0.72`), and power-law low-rank semantic modes.
fn generate_llm_weight_and_hessian(rows: usize, cols: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
    let mut rng = LcgRng::new(seed);
    let mut w = vec![0.0f64; rows * cols];
    for r in 0..rows {
        let row_scale = (0.16 * rng.next_gauss()).exp() * 0.035;
        for c in 0..cols {
            let g = rng.next_gauss();
            // Occasional mild heavy-tail weight (3% mixture at 2.2x)
            let tail = if (rng.next_u64() & 0x1F) == 0 { 2.2 } else { 1.0 };
            w[r * cols + c] = g * row_scale * tail;
        }
    }

    let n_samples = cols * 2;
    let rank = 24usize;
    let mut basis = vec![0.0f64; rank * cols];
    for k in 0..rank {
        let mode_amp = 3.0 / ((k + 1) as f64).powf(0.55);
        for j in 0..cols {
            basis[k * cols + j] = rng.next_gauss() * mode_amp / (cols as f64).sqrt();
        }
    }
    let mut ch_scale = vec![1.0f64; cols];
    for j in 0..cols {
        ch_scale[j] = if j % 41 == 0 {
            6.5
        } else if j % 13 == 0 {
            2.6
        } else {
            0.55 + 0.9 * (((j * 11) % 23) as f64 / 22.0)
        };
    }

    // Build X [n_samples x cols] then H = (1/N) X^T X in parallel across rows of H
    let mut x_mat = vec![0.0f64; n_samples * cols];
    let mut z_lr = vec![0.0f64; rank];
    for t in 0..n_samples {
        for z in &mut z_lr {
            *z = rng.next_gauss();
        }
        let mut prev = 0.0f64;
        let xrow = &mut x_mat[t * cols..(t + 1) * cols];
        for j in 0..cols {
            let ar = 0.72 * prev + (1.0 - 0.72 * 0.72f64).sqrt() * rng.next_gauss();
            prev = ar;
            let mut lr = 0.0;
            for k in 0..rank {
                lr += z_lr[k] * basis[k * cols + j];
            }
            xrow[j] = (ar + 3.2 * lr) * ch_scale[j];
        }
    }

    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(cols);
    let mut h = vec![0.0f64; cols * cols];
    let inv_n = 1.0 / (n_samples as f64);
    let rows_per_t = (cols + threads - 1) / threads;
    std::thread::scope(|s| {
        let mut rem = h.as_mut_slice();
        let mut i0 = 0usize;
        while i0 < cols {
            let cnt = (cols - i0).min(rows_per_t);
            let (part, next) = rem.split_at_mut(cnt * cols);
            rem = next;
            let start = i0;
            let x_ref = &x_mat;
            s.spawn(move || {
                for li in 0..cnt {
                    let i = start + li;
                    let hrow = &mut part[li * cols..(li + 1) * cols];
                    for t in 0..n_samples {
                        let xrow = &x_ref[t * cols..(t + 1) * cols];
                        let xi = xrow[i];
                        for j in 0..cols {
                            hrow[j] += xi * xrow[j];
                        }
                    }
                    for v in hrow.iter_mut() {
                        *v *= inv_n;
                    }
                }
            });
            i0 += cnt;
        }
    });

    (w, h)
}

fn run_group_benchmark(
    label: &str,
    group_chunks: usize,
    w: &[f64],
    rows: usize,
    cols: usize,
    h: &[f64],
    prep: &TrellisPreparedHessian,
    num_threads: usize,
) {
    let total_weights = (rows * cols) as f64;
    let group_size = group_chunks * 4;
    println!();
    println!("===========================================================================================================================");
    println!(
        "  WS-3 Part B2 Viterbi-LDLQ Benchmark — {label} (group_size={group_size}, {rows}x{cols}, RHT-64, {num_threads} threads)"
    );
    println!("===========================================================================================================================");
    println!(
        "{:<28} | {:>7} | {:>9} | {:>9} | {:>10} | {:>10} | {:>8} | {:>12}",
        "Method", "Eff bpw", "W-SQNR", "H-SQNR", "vs Td-600", "vs m=0", "Time", "Throughput"
    );
    println!(
        "{:-<28}-+-{:-<7}-+-{:-<9}-+-{:-<9}-+-{:-<10}-+-{:-<10}-+-{:-<8}-+-{:-<12}",
        "", "", "", "", "", "", "", ""
    );

    // Baselines: Td-24 LDLQ and Td-600 LDLQ (apples-to-apples exact 4x4 D_c Block-4 LDLQ + FP16 scale)
    let t_f24 = Instant::now();
    let (wh_f24, m_f24) =
        quantize_matrix_polytope_ldlq_par(&F24_LUT, w, rows, cols, prep, group_chunks, 2, num_threads);
    let dt_f24 = t_f24.elapsed().as_secs_f64();
    let h_f24 = eval_hessian_sqnr_dense(w, &wh_f24, rows, cols, h);

    let t_f600 = Instant::now();
    let (wh_f600, m_f600) =
        quantize_matrix_polytope_ldlq_par(&F600_LUT, w, rows, cols, prep, group_chunks, 2, num_threads);
    let dt_f600 = t_f600.elapsed().as_secs_f64();
    let h_f600 = eval_hessian_sqnr_dense(w, &wh_f600, rows, cols, h);

    let print_row = |name: &str,
                     bpw: f64,
                     w_db: f64,
                     h_db: f64,
                     vs_600: f64,
                     vs_m0: Option<f64>,
                     dt_s: f64| {
        let m0_str = match vs_m0 {
            Some(d) => format!("{:>+7.3} dB", d),
            None => "       -- ".to_string(),
        };
        let wps = total_weights / dt_s.max(1e-9);
        println!(
            "{:<28} | {:>7.4} | {:>6.3} dB | {:>6.3} dB | {:>+7.3} dB | {:>10} | {:>5.1} ms | {:>8.2} MW/s",
            name,
            bpw,
            w_db,
            h_db,
            vs_600,
            m0_str,
            dt_s * 1e3,
            wps / 1e6,
        );
    };

    // --- 1.50 bpw base section ---
    print_row(
        "Td-24 LDLQ (F24_LUT, 1.50)",
        m_f24.bits_per_weight,
        m_f24.weight_sqnr_db,
        h_f24,
        h_f24 - h_f600,
        None,
        dt_f24,
    );
    let mut best_150 = (String::new(), f64::NEG_INFINITY);
    for &s_n in &[8usize, 16, 32] {
        let trellis = BetaTrellisConfig::new(BetaTrellisRate::Bpw150, s_n).unwrap();
        let mut h_m0 = 0.0f64;
        for &m in &[0usize, 2, 4, 15] {
            let cfg = if group_chunks == 32 {
                TrellisPtqConfig::g128(trellis, m)
            } else {
                TrellisPtqConfig::g256(trellis, m)
            };
            let t0 = Instant::now();
            let layer = quantize_matrix_trellis_ldlq_prepared_par(
                w,
                rows,
                cols,
                Some(prep),
                &cfg,
                num_threads,
            );
            let dt = t0.elapsed().as_secs_f64();
            let metrics = layer.eval_hessian_sqnr(w, Some(h));
            if m == 0 {
                h_m0 = metrics.hessian_sqnr_db;
            }
            if metrics.hessian_sqnr_db > best_150.1 {
                best_150 = (format!("1.50bpw S={s_n} m={m}"), metrics.hessian_sqnr_db);
            }
            let name = format!("BetaTrellis 1.50 S={s_n:<2} m={m:<2}");
            print_row(
                &name,
                metrics.bits_per_weight,
                metrics.weight_sqnr_db,
                metrics.hessian_sqnr_db,
                metrics.hessian_sqnr_db - h_f600,
                if m == 0 {
                    None
                } else {
                    Some(metrics.hessian_sqnr_db - h_m0)
                },
                dt,
            );
        }
    }

    println!(
        "{:-<28}-+-{:-<7}-+-{:-<9}-+-{:-<9}-+-{:-<10}-+-{:-<10}-+-{:-<8}-+-{:-<12}",
        "", "", "", "", "", "", "", ""
    );

    // --- 2.00 bpw base section ---
    print_row(
        "Td-600 LDLQ (F600_LUT, 2.00)",
        m_f600.bits_per_weight,
        m_f600.weight_sqnr_db,
        h_f600,
        0.0,
        None,
        dt_f600,
    );
    let mut best_200 = (String::new(), f64::NEG_INFINITY);
    for &s_n in &[8usize, 16, 32] {
        let trellis = BetaTrellisConfig::new(BetaTrellisRate::Bpw200, s_n).unwrap();
        let mut h_m0 = 0.0f64;
        for &m in &[0usize, 2, 4, 15] {
            let cfg = if group_chunks == 32 {
                TrellisPtqConfig::g128(trellis, m)
            } else {
                TrellisPtqConfig::g256(trellis, m)
            };
            let t0 = Instant::now();
            let layer = quantize_matrix_trellis_ldlq_prepared_par(
                w,
                rows,
                cols,
                Some(prep),
                &cfg,
                num_threads,
            );
            let dt = t0.elapsed().as_secs_f64();
            let metrics = layer.eval_hessian_sqnr(w, Some(h));
            if m == 0 {
                h_m0 = metrics.hessian_sqnr_db;
            }
            if metrics.hessian_sqnr_db > best_200.1 {
                best_200 = (format!("2.00bpw S={s_n} m={m}"), metrics.hessian_sqnr_db);
            }
            let name = format!("BetaTrellis 2.00 S={s_n:<2} m={m:<2}");
            print_row(
                &name,
                metrics.bits_per_weight,
                metrics.weight_sqnr_db,
                metrics.hessian_sqnr_db,
                metrics.hessian_sqnr_db - h_f600,
                if m == 0 {
                    None
                } else {
                    Some(metrics.hessian_sqnr_db - h_m0)
                },
                dt,
            );
        }
    }

    println!(
        "{:-<28}-+-{:-<7}-+-{:-<9}-+-{:-<9}-+-{:-<10}-+-{:-<10}-+-{:-<8}-+-{:-<12}",
        "", "", "", "", "", "", "", ""
    );

    // --- 2.50 bpw base section (S=16, m in {0, 2, 4, 15}) ---
    let trellis_250 = BetaTrellisConfig::new(BetaTrellisRate::Bpw250, 16).unwrap();
    let mut h_m0_250 = 0.0f64;
    let mut best_250 = (String::new(), f64::NEG_INFINITY);
    for &m in &[0usize, 2, 4, 15] {
        let cfg = if group_chunks == 32 {
            TrellisPtqConfig::g128(trellis_250, m)
        } else {
            TrellisPtqConfig::g256(trellis_250, m)
        };
        let t0 = Instant::now();
        let layer = quantize_matrix_trellis_ldlq_prepared_par(
            w,
            rows,
            cols,
            Some(prep),
            &cfg,
            num_threads,
        );
        let dt = t0.elapsed().as_secs_f64();
        let metrics = layer.eval_hessian_sqnr(w, Some(h));
        if m == 0 {
            h_m0_250 = metrics.hessian_sqnr_db;
        }
        if metrics.hessian_sqnr_db > best_250.1 {
            best_250 = (format!("2.50bpw S=16 m={m}"), metrics.hessian_sqnr_db);
        }
        let name = format!("BetaTrellis 2.50 S=16 m={m:<2}");
        print_row(
            &name,
            metrics.bits_per_weight,
            metrics.weight_sqnr_db,
            metrics.hessian_sqnr_db,
            metrics.hessian_sqnr_db - h_f600,
            if m == 0 {
                None
            } else {
                Some(metrics.hessian_sqnr_db - h_m0_250)
            },
            dt,
        );
    }

    println!();
    println!(
        "  Summary ({label}): Best 1.50bpw = {} ({:.3} dB, {:+.3} dB vs Td-24 LDLQ)",
        best_150.0,
        best_150.1,
        best_150.1 - h_f24
    );
    println!(
        "  Summary ({label}): Best 2.00bpw = {} ({:.3} dB, {:+.3} dB vs Td-600 LDLQ)",
        best_200.0,
        best_200.1,
        best_200.1 - h_f600
    );
    println!(
        "  Summary ({label}): Best 2.50bpw = {} ({:.3} dB, {:+.3} dB vs Td-600 LDLQ)",
        best_250.0,
        best_250.1,
        best_250.1 - h_f600
    );
}

fn main() {
    let rows = 512usize;
    let cols = 1024usize;
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);

    let t_gen = Instant::now();
    let (w, h) = generate_llm_weight_and_hessian(rows, cols, 0x2026_5703_BEEF);
    let dt_gen = t_gen.elapsed().as_secs_f64();

    let incoh = IncoherenceMode::RightRhtPeriodic64 {
        mask: TD_RHT64_SIGN_MASK,
    };
    let t_ldl = Instant::now();
    let prep = TrellisPreparedHessian::prepare(&h, cols, incoh, 0.01, num_threads);
    let dt_ldl = t_ldl.elapsed().as_secs_f64();

    println!(
        "Generated {rows}x{cols} anisotropic-Hessian LLM matrix in {:.1} ms; RHT-64 + Block4Ldl prepared in {:.1} ms ({num_threads} threads).",
        dt_gen * 1e3,
        dt_ldl * 1e3
    );

    run_group_benchmark("G256 FP16", 64, &w, rows, cols, &h, &prep, num_threads);
    run_group_benchmark("G128 FP16", 32, &w, rows, cols, &h, &prep, num_threads);
}

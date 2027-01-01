// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Twindragon v0.2 (`H-Twist` + v0.1) vs `llama.cpp Q4_K_M` Head-to-Head Quality & Speed Benchmark.

use twindragon_core::HTwistSymbol;
use twindragon_kernels::{
    active_simd_backend, matvec_htwist, matvec_htwist_dot, matvec_htwist_dot_par,
    matvec_htwist_par, matvec_q4k_q8k, matvec_q4k_q8k_par, quantize_q8_k, HTwistBlockedMatrix,
    HTwistDotMatrix, Q4KMatrix, Q6KMatrix,
};
use twindragon_ptq::{
    apply_column_gauge_to_downstream, compute_free_column_gauge, quantize_matrix_htwist,
    refine_htwist_gauge_par, GaugeDescentConfig, GaugeInit, GaugeMode, HTwistPtqConfig,
    IncoherenceMode, ScaleMode,
};
use std::time::Instant;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn make_llm_like_layer(rows: usize, cols: usize, seed: u64) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut w = vec![0.0f64; rows * cols];

    let col_scales: Vec<f64> = (0..cols)
        .map(|c| {
            if c % 37 == 0 {
                4.5
            } else if c % 11 == 0 {
                2.0
            } else {
                1.0
            }
        })
        .collect();

    for r in 0..rows {
        let row_gain = 0.5 + 1.5 * rng.next_f64();
        for c in 0..cols {
            let mut v = rng.normal() * 0.02 * row_gain;
            if rng.next_f64() < 0.015 {
                v *= 5.0;
            }
            w[r * cols + c] = v / col_scales[c].sqrt();
        }
    }

    let n_cal = 512;
    let rank = 24;
    let mut basis = vec![0.0f64; rank * cols];
    for k in 0..rank {
        for c in 0..cols {
            basis[k * cols + c] = rng.normal() / (rank as f64).sqrt();
        }
    }

    let mut h = vec![0.0f64; cols * cols];
    for _ in 0..n_cal {
        let mut x = vec![0.0f64; cols];
        let coeffs: Vec<f64> = (0..rank)
            .map(|k| rng.normal() * (2.5 / ((k + 1) as f64).sqrt()))
            .collect();
        for c in 0..cols {
            let mut val = 0.35 * rng.normal();
            for k in 0..rank {
                val += coeffs[k] * basis[k * cols + c];
            }
            x[c] = val * col_scales[c];
        }
        for i in 0..cols {
            let xi = x[i];
            let hrow = &mut h[i * cols..(i + 1) * cols];
            for j in 0..cols {
                hrow[j] += xi * x[j];
            }
        }
    }
    let inv_n = 1.0 / (n_cal as f64);
    for v in &mut h {
        *v *= inv_n;
    }
    let diag_h: Vec<f64> = (0..cols).map(|i| h[i * cols + i]).collect();
    (w, h, diag_h)
}

fn eval_dense_sqnr(w: &[f64], w_hat: &[f64], h: Option<&[f64]>, rows: usize, cols: usize) -> (f64, f64) {
    let mut sig_w = 0.0;
    let mut err_w = 0.0;
    for (&a, &b) in w.iter().zip(w_hat.iter()) {
        sig_w += a * a;
        let d = a - b;
        err_w += d * d;
    }
    let w_sqnr = 10.0 * (sig_w / err_w.max(1e-30)).log10();

    let h_sqnr = if let Some(h) = h {
        let mut sig_h = 0.0;
        let mut err_h = 0.0;
        let mut hv = vec![0.0; cols];
        let mut he = vec![0.0; cols];
        for r in 0..rows {
            let wr = &w[r * cols..(r + 1) * cols];
            let whr = &w_hat[r * cols..(r + 1) * cols];
            for i in 0..cols {
                let mut sv = 0.0;
                let mut se = 0.0;
                let hrow = &h[i * cols..(i + 1) * cols];
                for j in 0..cols {
                    sv += hrow[j] * wr[j];
                    se += hrow[j] * (wr[j] - whr[j]);
                }
                hv[i] = sv;
                he[i] = se;
            }
            for i in 0..cols {
                sig_h += wr[i] * hv[i];
                err_h += (wr[i] - whr[i]) * he[i];
            }
        }
        10.0 * (sig_h / err_h.max(1e-30)).log10()
    } else {
        w_sqnr
    };
    (w_sqnr, h_sqnr)
}

fn run_quality_showdown() {
    let rows = 256;
    let cols = 512;

    // 1. Pure Isotropic Gaussian (H = I, zero Hessian / worst-case OOD)
    println!("===========================================================================================");
    println!("  1. ISOTROPIC GAUSSIAN (H = I, ZERO HESSIAN / OOD WORST-CASE): H-Twist vs llama.cpp Q4_K");
    println!("===========================================================================================");
    let mut rng = Rng::new(98765);
    let w_gauss: Vec<f64> = (0..rows * cols).map(|_| rng.normal() * 0.02).collect();

    let q4k_g = Q4KMatrix::quantize(&w_gauss, rows, cols, None);
    let (w_q4k_g, _) = eval_dense_sqnr(&w_gauss, &q4k_g.dequantize(), None, rows, cols);
    println!(
        "{:<48} | {:>6} | {:>10} | {:>10}",
        "Method", "bpw", "Gauss SQNR", "vs Q4_K"
    );
    println!("{:-<84}", "");
    println!(
        "{:<48} | {:>6.3} | {:>7.2} dB | {:>10}",
        "llama.cpp Q4_K (G32 6b+6b+2*FP16)",
        q4k_g.bits_per_weight(),
        w_q4k_g,
        "BASE"
    );

    let iso_cfgs: Vec<(&str, HTwistPtqConfig)> = vec![
        (
            "Twindragon v0.2 H2-Twist (G64 FP16, RTN)",
            HTwistPtqConfig {
                k_bits: 2,
                scale_mode: ScaleMode::GroupFloat { group_size: 64 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
        (
            "Twindragon v0.2 H3-Twist (G128 FP16, RTN)",
            HTwistPtqConfig {
                k_bits: 3,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
        (
            "Twindragon v0.2 H3-Twist (G64 FP16, RTN)",
            HTwistPtqConfig {
                k_bits: 3,
                scale_mode: ScaleMode::GroupFloat { group_size: 64 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
        (
            "Twindragon v0.2 H4-Twist (G256 FP16, RTN)",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 256 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
        (
            "Twindragon v0.2 H4-Twist (G128 FP16, RTN)",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
        (
            "Twindragon v0.2 H4-Twist (G64 FP16, RTN)",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 64 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
        (
            "Twindragon v0.2 H4-Twist (G32 FP16, RTN)",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 32 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
    ];

    for (name, cfg) in &iso_cfgs {
        let layer = quantize_matrix_htwist(&w_gauss, rows, cols, None, cfg);
        let m = layer.evaluate(&w_gauss, None);
        let delta = m.weight_sqnr_db - w_q4k_g;
        let sign = if delta >= 0.0 { "+" } else { "" };
        println!(
            "{:<48} | {:>6.3} | {:>7.2} dB | {}{:>6.2} dB",
            name, m.bits_per_weight, m.weight_sqnr_db, sign, delta
        );
    }

    // 2. Realistic Heavy-Tailed LLM Layer + Correlated Hessian H
    println!("\n===========================================================================================");
    println!("  2. LLM-LIKE HEAVY-TAILED W + CORRELATED H: Twindragon v0.2 H-Twist vs llama.cpp Q4_K_M");
    println!("===========================================================================================");
    let (w, h, diag_h) = make_llm_like_layer(rows, cols, 20261222);

    let q4k = Q4KMatrix::quantize(&w, rows, cols, None);
    let (w_q4k, h_q4k) = eval_dense_sqnr(&w, &q4k.dequantize(), Some(&h), rows, cols);
    let q4k_im = Q4KMatrix::quantize(&w, rows, cols, Some(&diag_h));
    let (w_q4k_im, h_q4k_im) = eval_dense_sqnr(&w, &q4k_im.dequantize(), Some(&h), rows, cols);
    let q6k = Q6KMatrix::quantize(&w, rows, cols);
    let (w_q6k, h_q6k) = eval_dense_sqnr(&w, &q6k.dequantize(), Some(&h), rows, cols);

    let q4km_bpw = 0.83 * q4k.bits_per_weight() + 0.17 * q6k.bits_per_weight();
    let mix = |a: f64, b: f64| -> f64 {
        -10.0 * (0.83 * 10.0f64.powf(-a / 10.0) + 0.17 * 10.0f64.powf(-b / 10.0)).log10()
    };
    let w_q4km = mix(w_q4k, w_q6k);
    let h_q4km = mix(h_q4k, h_q6k);
    let w_q4km_im = mix(w_q4k_im, w_q6k);
    let h_q4km_im = mix(h_q4k_im, h_q6k);

    println!(
        "{:<48} | {:>6} | {:>9} | {:>9} | {:>8} | {:>7}",
        "Profile", "bpw", "W-SQNR", "H-SQNR", "vs Q4K_M", "Time"
    );
    println!("{:-<99}", "");
    println!(
        "{:<48} | {:>6.2} | {:>6.2} dB | {:>6.2} dB | {:>8} | {:>7}",
        "llama.cpp Q4_K (no imatrix)", q4k.bits_per_weight(), w_q4k, h_q4k, "--", "--"
    );
    println!(
        "{:<48} | {:>6.2} | {:>6.2} dB | {:>6.2} dB | {:>8} | {:>7}",
        "llama.cpp Q4_K (+ imatrix)", q4k_im.bits_per_weight(), w_q4k_im, h_q4k_im, "--", "--"
    );
    println!(
        "{:<48} | {:>6.2} | {:>6.2} dB | {:>6.2} dB | {:>8} | {:>7}",
        "llama.cpp Q4_K_M mix (no imatrix, 83/17)", q4km_bpw, w_q4km, h_q4km, "BASE", "--"
    );
    println!(
        "{:<48} | {:>6.2} | {:>6.2} dB | {:>6.2} dB | {:>8} | {:>7}",
        "llama.cpp Q4_K_M mix (+ imatrix, 83/17)", q4km_bpw, w_q4km_im, h_q4km_im, "TARGET", "--"
    );
    println!("{:-<99}", "");

    let llm_cfgs: Vec<(&str, HTwistPtqConfig)> = vec![
        (
            "H2-Twist (2.38 bpw) G128-FP16 + LDLQ",
            HTwistPtqConfig {
                k_bits: 2,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                use_ldlq: true,
                ..Default::default()
            },
        ),
        (
            "H3-Twist (3.30 bpw) G128-Pow2 + LDLQ [0-mul]",
            HTwistPtqConfig {
                k_bits: 3,
                scale_mode: ScaleMode::GroupPowerOfTwo { group_size: 128 },
                use_ldlq: true,
                ..Default::default()
            },
        ),
        (
            "H3-Twist (3.38 bpw) G128-FP16 + LDLQ",
            HTwistPtqConfig {
                k_bits: 3,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                use_ldlq: true,
                ..Default::default()
            },
        ),
        (
            "H3-Twist (3.38 bpw) G128-FP16 + RHT + LDLQ",
            HTwistPtqConfig {
                k_bits: 3,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                incoherence: IncoherenceMode::RightRht {
                    block_size: 64,
                    seed: 42,
                },
                use_ldlq: true,
                ..Default::default()
            },
        ),
        (
            "H4-Twist (4.31 bpw) G256-FP16 + RTN (no LDLQ!)",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 256 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
        (
            "H4-Twist (4.50 bpw) G64-FP16  + RTN (no LDLQ!)",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 64 },
                use_ldlq: false,
                ..Default::default()
            },
        ),
        (
            "H4-Twist (4.30 bpw) G128-Pow2 + LDLQ [0-mul]",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupPowerOfTwo { group_size: 128 },
                use_ldlq: true,
                ..Default::default()
            },
        ),
        (
            "H4-Twist (4.38 bpw) G128-FP16 + LDLQ",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                use_ldlq: true,
                ..Default::default()
            },
        ),
        (
            "H4-Twist (4.38 bpw) G128-FP16 + RHT + LDLQ",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                incoherence: IncoherenceMode::RightRht {
                    block_size: 64,
                    seed: 42,
                },
                use_ldlq: true,
                ..Default::default()
            },
        ),
        (
            "H4-Twist (4.50 bpw) G64-FP16  + LDLQ",
            HTwistPtqConfig {
                k_bits: 4,
                scale_mode: ScaleMode::GroupFloat { group_size: 64 },
                use_ldlq: true,
                ..Default::default()
            },
        ),
    ];

    for (name, cfg) in &llm_cfgs {
        let t0 = Instant::now();
        let layer = quantize_matrix_htwist(&w, rows, cols, Some(&h), cfg);
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        let m = layer.evaluate(&w, Some(&h));
        let delta = m.hessian_sqnr_db - h_q4km_im;
        let sign = if delta >= 0.0 { "+" } else { "" };
        println!(
            "{:<48} | {:>6.2} | {:>6.2} dB | {:>6.2} dB | {}{:>5.2} dB | {:>5.0}ms",
            name, m.bits_per_weight, m.weight_sqnr_db, m.hessian_sqnr_db, sign, delta, dt
        );
    }
}

fn bench_ms<F: FnMut()>(mut f: F, warmup: usize, iters: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut best = f64::INFINITY;
    for _ in 0..iters {
        let t0 = Instant::now();
        f();
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        if ms < best {
            best = ms;
        }
    }
    best
}

fn make_random_htwist_syms(rows: usize, chunks: usize, k_bits: u8, seed: u64) -> Vec<HTwistSymbol> {
    let mut rng = Rng::new(seed);
    let max_odd = (1i32 << k_bits) - 1;
    let levels = 1u64 << k_bits;
    let mut syms = Vec::with_capacity(rows * chunks);
    for _ in 0..(rows * chunks) {
        let mut q = [0i32; 4];
        for i in 0..4 {
            let u = (rng.next_u64() % levels) as i32;
            q[i] = 2 * u - max_odd;
        }
        let tw = (rng.next_u64() & 1) as u8;
        syms.push(HTwistSymbol::from_odd_coords(q, tw, k_bits));
    }
    syms
}

fn run_speed_showdown() {
    let backend = active_simd_backend();
    println!("\n===========================================================================================");
    println!(
        "  3. {} SPEED SHOWDOWN: Twindragon v0.2 H-Twist (0-mul, bit-exact) vs llama.cpp Q4_K x Q8_K",
        backend
    );
    println!("===========================================================================================");

    let shapes = [
        ("4096x4096 (LLM attn)", 4096usize, 4096usize, 8),
        ("4096x14336 (Llama-3-8B MLP)", 4096, 14336, 5),
    ];

    for (label, rows, cols, iters) in shapes {
        let chunks = cols / 4;
        let mut rng = Rng::new((rows * 31 + cols) as u64);

        let w_dummy: Vec<f64> = (0..rows * cols)
            .map(|i| (((i * 17 + 3) % 97) as f64 - 48.0) * 0.001)
            .collect();
        let q4k = Q4KMatrix::quantize(&w_dummy, rows, cols, None);
        let x_f32: Vec<f32> = (0..cols).map(|_| rng.normal() as f32).collect();
        let x_q8k = quantize_q8_k(&x_f32);
        let mut out_f32 = vec![0.0f32; rows];

        let s2 = make_random_htwist_syms(rows, chunks, 2, 101);
        let s3 = make_random_htwist_syms(rows, chunks, 3, 202);
        let s4 = make_random_htwist_syms(rows, chunks, 4, 303);
        let h2 = HTwistBlockedMatrix::from_symbols(&s2, rows, chunks, 2);
        let h3 = HTwistBlockedMatrix::from_symbols(&s3, rows, chunks, 3);
        let h4 = HTwistBlockedMatrix::from_symbols(&s4, rows, chunks, 4);
        let d2 = HTwistDotMatrix::from_symbols(&s2, rows, chunks, 2);
        let d3 = HTwistDotMatrix::from_symbols(&s3, rows, chunks, 3);
        let d4 = HTwistDotMatrix::from_symbols(&s4, rows, chunks, 4);

        // 8-bit activations (matches Q8_K!), 7-bit (fast x-side twist!), and 6-bit (1-plane!)
        let x8: Vec<i32> = (0..cols)
            .map(|_| (rng.next_u64() % 255) as i32 - 127)
            .collect();
        let x7: Vec<i32> = (0..cols)
            .map(|_| (rng.next_u64() % 127) as i32 - 63)
            .collect();
        let x6: Vec<i32> = (0..cols)
            .map(|_| (rng.next_u64() % 63) as i32 - 31)
            .collect();
        let mut out64 = vec![0i64; rows];

        println!("\n>>> Shape: {}", label);
        println!(
            "{:<36} | {:>5} | {:>8} | {:>9} | {:>9} | {:>10}",
            "Kernel", "bpw", "Size MB", "1T (ms)", "4T (ms)", "vs Q4K 4T"
        );
        println!("{:-<95}", "");

        let q4k_1t = bench_ms(|| matvec_q4k_q8k(&q4k, &x_q8k, &mut out_f32), 1, iters);
        let q4k_4t = bench_ms(|| matvec_q4k_q8k_par(&q4k, &x_q8k, &mut out_f32, 4), 1, iters);

        let show = |name: &str, bpw: f64, bytes: usize, t1: f64, t4: f64| {
            println!(
                "{:<36} | {:>5.2} | {:>5.2} MB | {:>6.3} ms | {:>6.3} ms | {:>7.2}x",
                name,
                bpw,
                (bytes as f64) / (1024.0 * 1024.0),
                t1,
                t4,
                q4k_4t / t4
            );
        };

        let q4k_label = format!("llama.cpp Q4_K x Q8_K ({})", backend);
        show(&q4k_label, 4.50, q4k.byte_size(), q4k_1t, q4k_4t);

        let t1 = bench_ms(|| matvec_htwist(&h2, &x8, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_par(&h2, &x8, &mut out64, 4), 1, iters);
        show("Twindragon H2-Twist (0-mul, A8)", 2.25, h2.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist(&h2, &x6, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_par(&h2, &x6, &mut out64, 4), 1, iters);
        show("Twindragon H2-Twist (0-mul, A6 1p)", 2.25, h2.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist(&h3, &x8, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_par(&h3, &x8, &mut out64, 4), 1, iters);
        show("Twindragon H3-Twist (0-mul, A8)", 3.25, h3.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist(&h3, &x6, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_par(&h3, &x6, &mut out64, 4), 1, iters);
        show("Twindragon H3-Twist (0-mul, A6 1p)", 3.25, h3.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist(&h4, &x8, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_par(&h4, &x8, &mut out64, 4), 1, iters);
        show("Twindragon H4-Twist (0-mul, A8)", 4.25, h4.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist(&h4, &x6, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_par(&h4, &x6, &mut out64, 4), 1, iters);
        show("Twindragon H4-Twist (0-mul, A6 1p)", 4.25, h4.byte_size(), t1, t4);

        println!("{:-<95}", "");

        let t1 = bench_ms(|| matvec_htwist_dot(&d2, &x8, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_dot_par(&d2, &x8, &mut out64, 4), 1, iters);
        show("Twindragon H2-Twist (sdot, A8)", 2.25, d2.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist_dot(&d2, &x7, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_dot_par(&d2, &x7, &mut out64, 4), 1, iters);
        show("Twindragon H2-Twist (sdot, A7 x-tw)", 2.25, d2.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist_dot(&d3, &x8, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_dot_par(&d3, &x8, &mut out64, 4), 1, iters);
        show("Twindragon H3-Twist (sdot, A8)", 3.25, d3.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist_dot(&d3, &x7, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_dot_par(&d3, &x7, &mut out64, 4), 1, iters);
        show("Twindragon H3-Twist (sdot, A7 x-tw)", 3.25, d3.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist_dot(&d4, &x8, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_dot_par(&d4, &x8, &mut out64, 4), 1, iters);
        show("Twindragon H4-Twist (sdot, A8)", 4.25, d4.byte_size(), t1, t4);

        let t1 = bench_ms(|| matvec_htwist_dot(&d4, &x7, &mut out64), 1, iters);
        let t4 = bench_ms(|| matvec_htwist_dot_par(&d4, &x7, &mut out64, 4), 1, iters);
        show("Twindragon H4-Twist (sdot, A7 x-tw)", 4.25, d4.byte_size(), t1, t4);
    }
}

fn make_llm_like_layer_with_test_h(
    rows: usize,
    cols: usize,
    seed: u64,
    iso_noise: f64,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let mut rng = Rng::new(seed);
    let mut w = vec![0.0f64; rows * cols];

    let col_scales: Vec<f64> = (0..cols)
        .map(|c| {
            if c % 37 == 0 {
                4.5
            } else if c % 11 == 0 {
                2.0
            } else {
                1.0
            }
        })
        .collect();

    for r in 0..rows {
        let row_gain = 0.5 + 1.5 * rng.next_f64();
        for c in 0..cols {
            let mut v = rng.normal() * 0.02 * row_gain;
            if rng.next_f64() < 0.015 {
                v *= 5.0;
            }
            w[r * cols + c] = v / col_scales[c].sqrt();
        }
    }

    let rank = 24;
    let mut basis = vec![0.0f64; rank * cols];
    for k in 0..rank {
        for c in 0..cols {
            basis[k * cols + c] = rng.normal() / (rank as f64).sqrt();
        }
    }

    let sample_h = |n_samples: usize, rng_h: &mut Rng| -> Vec<f64> {
        let mut h = vec![0.0f64; cols * cols];
        for _ in 0..n_samples {
            let mut x = vec![0.0f64; cols];
            let coeffs: Vec<f64> = (0..rank)
                .map(|k| rng_h.normal() * (2.5 / ((k + 1) as f64).sqrt()))
                .collect();
            for c in 0..cols {
                let mut val = iso_noise * rng_h.normal();
                for k in 0..rank {
                    val += coeffs[k] * basis[k * cols + c];
                }
                x[c] = val * col_scales[c];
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
        h
    };

    let h_cal = sample_h(512, &mut rng);
    let mut rng_test = Rng::new(seed ^ 0xA5A5_5A5A_1234_5678);
    let h_test = sample_h(512, &mut rng_test);
    (w, h_cal, h_test)
}

fn run_gauge_showdown() {
    let rows = 256;
    let cols = 512;

    for &(regime_name, iso_noise, k_bits, use_rht) in &[
        ("Noisy LLM-like H (iso=0.35)", 0.35, 2u8, true),
        ("Noisy LLM-like H (iso=0.35)", 0.35, 3u8, true),
        ("Noisy LLM-like H (iso=0.35)", 0.35, 3u8, false),
        ("Noisy LLM-like H (iso=0.35)", 0.35, 4u8, true),
        ("True Low-Rank Null Space (iso=0.02)", 0.02, 2u8, true),
        ("True Low-Rank Null Space (iso=0.02)", 0.02, 3u8, true),
    ] {
        let (w, h_cal, h_test) = make_llm_like_layer_with_test_h(rows, cols, 20250401, iso_noise);
        let rht_label = if use_rht { "RHT-64" } else { "No-RHT" };
        let incoherence = if use_rht {
            IncoherenceMode::RightRht {
                block_size: 64,
                seed: 0xF31D_0003,
            }
        } else {
            IncoherenceMode::None
        };
        let cfg_ldlq = HTwistPtqConfig {
            k_bits,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence,
            use_ldlq: true,
            hessian_damp: 0.05,
        };

        println!("\n>>> [{regime_name}] H{k_bits}-Twist ({rht_label}, G128-FP16)");
        println!(
            "{:<52} | {:>8} | {:>10} | {:>10} | {:>8} | {:>6}",
            "Method", "W-SQNR", "Cal H-SQNR", "Test H-SQNR", "vs LDLQ", "Time"
        );
        println!("{:-<110}", "");

        let t0 = Instant::now();
        let ldlq = quantize_matrix_htwist(&w, rows, cols, Some(&h_cal), &cfg_ldlq);
        let t_ldlq = t0.elapsed().as_millis();
        let (w_ldlq, hcal_ldlq) =
            eval_dense_sqnr(&w, &ldlq.dequantize_dense(), Some(&h_cal), rows, cols);
        let (_, htest_ldlq) =
            eval_dense_sqnr(&w, &ldlq.dequantize_dense(), Some(&h_test), rows, cols);

        let print_row = |name: &str, wq: f64, hc: f64, ht: f64, ms: u128| {
            let diff = ht - htest_ldlq;
            let sign = if diff >= 0.0 { "+" } else { "" };
            println!(
                "{:<52} | {:>5.2} dB | {:>7.2} dB | {:>8.2} dB | {}{:>5.2} dB | {:>4}ms",
                name, wq, hc, ht, sign, diff, ms
            );
        };

        print_row("1. Block-4 LDLQ (Twindragon baseline)", w_ldlq, hcal_ldlq, htest_ldlq, t_ldlq);

        // 2. LDLQ + Exact H_reg Group Scales only (0 GD steps!)
        let t0 = Instant::now();
        let g_sc_only = refine_htwist_gauge_par(
            &w,
            &h_cal,
            &ldlq,
            &cfg_ldlq,
            &GaugeDescentConfig {
                steps: 0,
                damp_ratio: 0.05,
                refine_scales_h: true,
                ..Default::default()
            },
            8,
        );
        let ms = t0.elapsed().as_millis();
        let dq = g_sc_only.dequantize_dense();
        let (ws, hc) = eval_dense_sqnr(&w, &dq, Some(&h_cal), rows, cols);
        let (_, ht) = eval_dense_sqnr(&w, &dq, Some(&h_test), rows, cols);
        print_row("2. LDLQ + Exact GxG H-Scales only (0 GD steps)", ws, hc, ht, ms);

        // 3. LDLQ + Trust-Region Null-Space Gauge Descent (damped H + prox anchor!)
        let t0 = Instant::now();
        let g_tr = refine_htwist_gauge_par(
            &w,
            &h_cal,
            &ldlq,
            &cfg_ldlq,
            &GaugeDescentConfig {
                mode: GaugeMode::NullSpaceProjected,
                init: GaugeInit::FromLdlqFiber,
                steps: 50,
                damp_ratio: 0.05,
                mu_ratio: 0.10,
                prox_lambda: 0.15,
                refine_scales_h: true,
                scale_update_every: 20,
                ..Default::default()
            },
            8,
        );
        let ms = t0.elapsed().as_millis();
        let dq = g_tr.dequantize_dense();
        let (ws, hc) = eval_dense_sqnr(&w, &dq, Some(&h_cal), rows, cols);
        let (_, ht) = eval_dense_sqnr(&w, &dq, Some(&h_test), rows, cols);
        print_row("3. LDLQ + Trust-Region Null-Space GD (damped+prox)", ws, hc, ht, ms);

        // 4. LDLQ + Soft H-Twist Functional Descent (damped H + joint GxG scales)
        let t0 = Instant::now();
        let g_soft = refine_htwist_gauge_par(
            &w,
            &h_cal,
            &ldlq,
            &cfg_ldlq,
            &GaugeDescentConfig {
                mode: GaugeMode::Unprojected,
                init: GaugeInit::FromLdlqDirect,
                steps: 50,
                damp_ratio: 0.05,
                refine_scales_h: true,
                scale_update_every: 20,
                ..Default::default()
            },
            8,
        );
        let ms = t0.elapsed().as_millis();
        let dq = g_soft.dequantize_dense();
        let (ws, hc) = eval_dense_sqnr(&w, &dq, Some(&h_cal), rows, cols);
        let (_, ht) = eval_dense_sqnr(&w, &dq, Some(&h_test), rows, cols);
        print_row("4. LDLQ + Soft H-Twist GD (damped + joint H-sc)", ws, hc, ht, ms);

        // 5. Exact Free-Column Cauchy-Schwarz Gauge (W_up<->W_down / W_V<->W_O) + LDLQ!
        let t0 = Instant::now();
        let h_diag: Vec<f64> = (0..cols).map(|i| h_cal[i * cols + i]).collect();
        let s_col = compute_free_column_gauge(&w, rows, cols, &h_diag, 0.5, 8.0);
        let (w_col, h_col) = apply_column_gauge_to_downstream(&w, &h_cal, rows, cols, &s_col);
        let ldlq_col = quantize_matrix_htwist(&w_col, rows, cols, Some(&h_col), &cfg_ldlq);
        let ms = t0.elapsed().as_millis();
        let mut dq_col = ldlq_col.dequantize_dense();
        // Undo column scaling to evaluate exact functional output error in original coordinates
        for r in 0..rows {
            for c in 0..cols {
                dq_col[r * cols + c] *= s_col[c];
            }
        }
        let (ws, hc) = eval_dense_sqnr(&w, &dq_col, Some(&h_cal), rows, cols);
        let (_, ht) = eval_dense_sqnr(&w, &dq_col, Some(&h_test), rows, cols);
        print_row("5. Exact Free-Column Gauge (W_up<->W_dn) + LDLQ", ws, hc, ht, ms);

        // 6. Exact Free-Column Gauge + LDLQ + Soft H-Twist GD!
        let t0 = Instant::now();
        let ref_col = refine_htwist_gauge_par(
            &w_col,
            &h_col,
            &ldlq_col,
            &cfg_ldlq,
            &GaugeDescentConfig {
                mode: GaugeMode::Unprojected,
                init: GaugeInit::FromLdlqDirect,
                steps: 50,
                damp_ratio: 0.05,
                refine_scales_h: true,
                scale_update_every: 20,
                ..Default::default()
            },
            8,
        );
        let ms_tot = ms + t0.elapsed().as_millis();
        let mut dq_col2 = ref_col.dequantize_dense();
        for r in 0..rows {
            for c in 0..cols {
                dq_col2[r * cols + c] *= s_col[c];
            }
        }
        let (ws, hc) = eval_dense_sqnr(&w, &dq_col2, Some(&h_cal), rows, cols);
        let (_, ht) = eval_dense_sqnr(&w, &dq_col2, Some(&h_test), rows, cols);
        print_row("6. Exact Free-Column Gauge + LDLQ + Soft GD", ws, hc, ht, ms_tot);
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    match mode {
        "quality" => run_quality_showdown(),
        "speed" => run_speed_showdown(),
        "gauge" => run_gauge_showdown(),
        _ => {
            run_quality_showdown();
            run_speed_showdown();
        }
    }
}

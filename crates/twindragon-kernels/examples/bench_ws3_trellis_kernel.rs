// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Microbenchmark comparing `BetaTrellis` AVX-512 VNNI (`vpdpbusd`) / AVX2 / NEON `sdot`
//! super-block GEMV kernels against `Td-600` (`K_BITS_F600`), `Td-24` (`K_BITS_F24`), and
//! `E-Twist` (`K_BITS_E2`) baselines on `4096 x 4096` (WS-3 Part B1).
//!
//! Verifies exact `det_mode=2` `i64` bit-parity (`max |delta| == 0`) across scalar, AVX2, and
//! AVX-512 VNNI for all 9 `(rate, S)` configurations.

use std::time::Instant;

use twindragon_core::{
    BetaTrellisConfig, K_BITS_E2, K_BITS_F24, K_BITS_F600,
};
use twindragon_kernels::{
    has_avx2_trellis, has_avx512_vnni_htwist_dot, has_avx512_vnni_trellis,
    matvec_htwist_dot_grouped_par, matvec_htwist_dot_grouped_rows_prequant, matvec_trellis_grouped_par,
    matvec_trellis_grouped_prequant_par, matvec_trellis_par, matvec_trellis_scalar,
    parallel_for_mut, HTwistGroupedDotMatrix, TrellisDotMatrix, TrellisGroupedDotMatrix,
    TrellisScaleFormat,
};

#[cfg(target_arch = "x86_64")]
use twindragon_kernels::{matvec_trellis_avx2, matvec_trellis_avx512_vnni};

fn make_random_u8(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push((s >> 56) as u8);
    }
    out
}

fn make_random_codes(config: BetaTrellisConfig, len: usize, seed: u64) -> Vec<u16> {
    let mask = (1u16 << config.rate.bits_per_chunk()) - 1;
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(((s >> 32) as u16) & mask);
    }
    out
}

fn make_random_etwist_pairs(len: usize, seed: u64) -> Vec<u32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let h0 = ((s >> 48) % 120) as u32;
        let h1 = ((s >> 32) % 120) as u32;
        let t = ((s >> 16) & 0x3F) as u32;
        out.push(h0 | (h1 << 7) | (t << 14));
    }
    out
}

fn make_random_x_i8(len: usize, seed: u64) -> Vec<i8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = (((s >> 24) % 255) as i32) - 127;
        out.push(v as i8);
    }
    out
}

fn make_random_x_f32(len: usize, seed: u64) -> Vec<f32> {
    let mut s = seed;
    let mut out = Vec::with_capacity(len);
    for _ in 0..len {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let v = (((s >> 32) as i32) as f32) / (i32::MAX as f32);
        out.push(v);
    }
    out
}

/// Measure median latency (in seconds) across `runs` batches of `iters` matvecs.
fn bench_median_secs<F: FnMut()>(mut f: F, warmup: usize, iters: usize, runs: usize) -> f64 {
    for _ in 0..warmup {
        f();
    }
    let mut times = Vec::with_capacity(runs);
    for _ in 0..runs {
        let t0 = Instant::now();
        for _ in 0..iters {
            f();
        }
        times.push(t0.elapsed().as_secs_f64() / (iters as f64));
    }
    times.sort_by(|a, b| a.total_cmp(b));
    times[runs / 2]
}

fn main() {
    let rows = 4096usize;
    let cols = 4096usize;
    let chunks = cols / 4; // 1024 chunks = 16 super-blocks
    let group_chunks = 32usize; // G128 (32 chunks = 128 weights)
    let ng = chunks / group_chunks;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let warmup = 10usize;
    let iters = 30usize;
    let runs = 5usize;
    let macs = (rows as f64) * (cols as f64);

    let x_f32 = make_random_x_f32(cols, 0xCAFE_BABE);
    let x_i8 = make_random_x_i8(cols, 0x1357_9BDF);
    let x_scales_g128 = vec![0.015625f32; ng];
    let scales_f64 = vec![0.02f64; rows * ng];
    let scales_f32 = vec![0.02f32; rows * ng];
    let scales_g256_f32 = vec![0.02f32; rows * (chunks / 64)];

    println!("=== WS-3 Part B1: BetaTrellis SIMD Super-Block Kernel Benchmark ===");
    println!(
        "Shape: {rows}x{cols} ({chunks} chunks = {} super-blocks), threads={threads}, warmup={warmup}, iters={iters}x{runs}",
        chunks / 64
    );
    println!(
        "Features: htwist_avx512_vnni={}, trellis_avx512_vnni={}, trellis_avx2={}",
        has_avx512_vnni_htwist_dot(),
        has_avx512_vnni_trellis(),
        has_avx2_trellis()
    );
    println!();

    // ------------------------------------------------------------------------
    // 1. Baselines: Td-24 (F24), Td-600 (F600), E-Twist (Td-e2)
    // ------------------------------------------------------------------------
    let f24_idx: Vec<u8> = make_random_u8(rows * chunks, 0x2400)
        .into_iter()
        .map(|b| b & 63)
        .collect();
    let f600_idx = make_random_u8(rows * chunks, 0x6000);
    let etwist_pairs = make_random_etwist_pairs(rows * (chunks / 2), 0x1020);

    let layer_f24 = HTwistGroupedDotMatrix::from_polytope_indices(
        &f24_idx, rows, chunks, K_BITS_F24, group_chunks, &scales_f64, None, 0,
    );
    let layer_f600 = HTwistGroupedDotMatrix::from_polytope_indices(
        &f600_idx, rows, chunks, K_BITS_F600, group_chunks, &scales_f64, None, 0,
    );
    let layer_etwist = HTwistGroupedDotMatrix::from_etwist_glued_pairs(
        &etwist_pairs, rows, chunks, K_BITS_E2, group_chunks, &scales_f64, None, 0,
    );

    let mut out_f32 = vec![0.0f32; rows];
    let mut out_i64 = vec![0i64; rows];

    let dt_f24_g128 = bench_median_secs(
        || matvec_htwist_dot_grouped_par(&layer_f24, &x_f32, &mut out_f32, 127, threads),
        warmup, iters, runs,
    );
    let dt_f600_g128 = bench_median_secs(
        || matvec_htwist_dot_grouped_par(&layer_f600, &x_f32, &mut out_f32, 127, threads),
        warmup, iters, runs,
    );
    let dt_etwist_g128 = bench_median_secs(
        || matvec_htwist_dot_grouped_par(&layer_etwist, &x_f32, &mut out_f32, 127, threads),
        warmup, iters, runs,
    );

    let dt_f24_preq = bench_median_secs(
        || {
            parallel_for_mut(&mut out_f32, 4, threads, |r0, r1, slice| {
                matvec_htwist_dot_grouped_rows_prequant(
                    &layer_f24, &x_i8, &x_i8, &x_scales_g128, false, slice, r0, r1,
                );
            });
        },
        warmup, iters, runs,
    );
    let dt_f600_preq = bench_median_secs(
        || {
            parallel_for_mut(&mut out_f32, 4, threads, |r0, r1, slice| {
                matvec_htwist_dot_grouped_rows_prequant(
                    &layer_f600, &x_i8, &x_i8, &x_scales_g128, false, slice, r0, r1,
                );
            });
        },
        warmup, iters, runs,
    );
    let dt_etwist_preq = bench_median_secs(
        || {
            parallel_for_mut(&mut out_f32, 4, threads, |r0, r1, slice| {
                matvec_htwist_dot_grouped_rows_prequant(
                    &layer_etwist, &x_i8, &x_i8, &x_scales_g128, false, slice, r0, r1,
                );
            });
        },
        warmup, iters, runs,
    );

    println!("--- Part 1: Grouped G128 End-to-End GEMV (f32 -> i8 quant -> AVX-512 vpdpbusd -> f32) ---");
    println!(
        "{:<22} | {:>7} | {:>8} | {:>9} | {:>8} | {:>9} | {:>9} | {:>9}",
        "Kernel", "BPW", "Size MB", "ms/mv", "GB/s", "GMAC/s", "% Td-600", "% E-Twist"
    );
    println!("{}", "-".repeat(102));

    let print_row = |name: &str, bpw: f64, bytes: usize, dt: f64, ref_f600: f64, ref_etwist: f64| {
        let mb = (bytes as f64) / (1024.0 * 1024.0);
        let gbs = (bytes as f64) / dt / 1e9;
        let gmacs = (macs / dt) / 1e9;
        let pct_f600 = (ref_f600 / dt) * 100.0;
        let pct_etwist = (ref_etwist / dt) * 100.0;
        println!(
            "{:<22} | {:>7.3} | {:>8.2} | {:>9.3} | {:>8.2} | {:>9.2} | {:>8.1}% | {:>8.1}%",
            name, bpw, mb, dt * 1e3, gbs, gmacs, pct_f600, pct_etwist
        );
    };

    print_row("Td-24 (F24, G128)", layer_f24.bits_per_weight(), layer_f24.packed_bytes, dt_f24_g128, dt_f600_g128, dt_etwist_g128);
    print_row("Td-600 (F600, G128)", layer_f600.bits_per_weight(), layer_f600.packed_bytes, dt_f600_g128, dt_f600_g128, dt_etwist_g128);
    print_row("E2-Twist (G128)", layer_etwist.bits_per_weight(), layer_etwist.packed_bytes, dt_etwist_g128, dt_f600_g128, dt_etwist_g128);
    println!("{}", "-".repeat(102));

    let mut trellis_mats = Vec::new();
    for (ci, &config) in BetaTrellisConfig::ALL.iter().enumerate() {
        let codes = make_random_codes(config, rows * chunks, 0x7777_0000 + ci as u64);
        let mat = TrellisDotMatrix::from_codes(config, &codes, rows, chunks);
        let layer_g128 = TrellisGroupedDotMatrix::new(
            mat.clone(),
            32,
            TrellisScaleFormat::Fp16,
            &scales_f32,
            None,
            0,
        );
        let dt_g128 = bench_median_secs(
            || matvec_trellis_grouped_par(&layer_g128, &x_f32, &mut out_f32, 127, threads),
            warmup, iters, runs,
        );
        let label = format!("Trellis {} S={:<2}", config.rate.name(), config.num_states);
        print_row(
            &label,
            layer_g128.bits_per_weight(),
            layer_g128.packed_bytes,
            dt_g128,
            dt_f600_g128,
            dt_etwist_g128,
        );
        trellis_mats.push((config, mat, layer_g128));
    }

    println!();
    println!("--- Part 2: Prequant i8 Grouped G128 + Raw Exact det_mode=2 (i8 -> i64) GEMV ---");
    println!(
        "{:<22} | {:>7} | {:>9} | {:>8} | {:>9} | {:>9} | {:>9} | {:>11}",
        "Kernel", "BPW", "ms/mv", "GB/s", "GMAC/s", "% Td-600", "% E-Twist", "max |delta|"
    );
    println!("{}", "-".repeat(104));

    let print_p2 = |name: &str, bpw: f64, bytes: usize, dt: f64, delta_str: &str| {
        let gbs = (bytes as f64) / dt / 1e9;
        let gmacs = (macs / dt) / 1e9;
        let pct_f600 = (dt_f600_preq / dt) * 100.0;
        let pct_etwist = (dt_etwist_preq / dt) * 100.0;
        println!(
            "{:<22} | {:>7.3} | {:>9.3} | {:>8.2} | {:>9.2} | {:>8.1}% | {:>8.1}% | {:>11}",
            name, bpw, dt * 1e3, gbs, gmacs, pct_f600, pct_etwist, delta_str
        );
    };

    print_p2("Td-24 prequant G128", layer_f24.bits_per_weight(), layer_f24.packed_bytes, dt_f24_preq, "baseline");
    print_p2("Td-600 prequant G128", layer_f600.bits_per_weight(), layer_f600.packed_bytes, dt_f600_preq, "baseline");
    print_p2("E-Twist prequant G128", layer_etwist.bits_per_weight(), layer_etwist.packed_bytes, dt_etwist_preq, "baseline");
    println!("{}", "-".repeat(104));

    for (config, mat, layer_g128) in &trellis_mats {
        // Exact det_mode=2 parity check on a 64-row slice across scalar, AVX2, AVX-512 VNNI, and parallel
        let check_rows = 64usize;
        let sub_data = mat.data[..check_rows * mat.num_blocks * mat.block_stride].to_vec();
        let sub_mat = TrellisDotMatrix::from_payload_bytes(*config, sub_data, check_rows, chunks);
        let mut ref_i64 = vec![0i64; check_rows];
        let mut par_i64 = vec![0i64; check_rows];
        matvec_trellis_scalar(&sub_mat, &x_i8, &mut ref_i64);
        matvec_trellis_par(&sub_mat, &x_i8, &mut par_i64, threads);
        let mut max_delta = ref_i64
            .iter()
            .zip(par_i64.iter())
            .map(|(&a, &b)| (a - b).abs())
            .max()
            .unwrap_or(0);
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx2_trellis() {
                let mut avx2_i64 = vec![0i64; check_rows];
                matvec_trellis_avx2(&sub_mat, &x_i8, &mut avx2_i64);
                let d = ref_i64.iter().zip(avx2_i64.iter()).map(|(&a, &b)| (a - b).abs()).max().unwrap_or(0);
                max_delta = max_delta.max(d);
            }
            if has_avx512_vnni_trellis() {
                let mut a512_i64 = vec![0i64; check_rows];
                matvec_trellis_avx512_vnni(&sub_mat, &x_i8, &mut a512_i64);
                let d = ref_i64.iter().zip(a512_i64.iter()).map(|(&a, &b)| (a - b).abs()).max().unwrap_or(0);
                max_delta = max_delta.max(d);
            }
        }
        assert_eq!(max_delta, 0, "det_mode=2 bit-exact parity failed for {config:?}");

        let dt_preq = bench_median_secs(
            || matvec_trellis_grouped_prequant_par(layer_g128, &x_i8, &x_scales_g128, &mut out_f32, threads),
            warmup, iters, runs,
        );
        let dt_raw = bench_median_secs(
            || matvec_trellis_par(mat, &x_i8, &mut out_i64, threads),
            warmup, iters, runs,
        );
        let layer_g256 = TrellisGroupedDotMatrix::new(
            mat.clone(),
            64,
            TrellisScaleFormat::Fp16,
            &scales_g256_f32,
            None,
            0,
        );
        let x_scales_g256 = vec![0.015625f32; chunks / 64];
        let dt_g256 = bench_median_secs(
            || matvec_trellis_grouped_prequant_par(&layer_g256, &x_i8, &x_scales_g256, &mut out_f32, threads),
            warmup, iters, runs,
        );

        let lbl_g128 = format!("{} S={:<2} G128", config.rate.name(), config.num_states);
        let lbl_g256 = format!("{} S={:<2} G256", config.rate.name(), config.num_states);
        let lbl_raw = format!("{} S={:<2} i64 ", config.rate.name(), config.num_states);
        let d_str = format!("{max_delta}");
        print_p2(&lbl_g128, layer_g128.bits_per_weight(), layer_g128.packed_bytes, dt_preq, &d_str);
        print_p2(&lbl_g256, layer_g256.bits_per_weight(), layer_g256.packed_bytes, dt_g256, &d_str);
        print_p2(&lbl_raw, mat.bits_per_weight(), mat.byte_size(), dt_raw, &d_str);
    }
}

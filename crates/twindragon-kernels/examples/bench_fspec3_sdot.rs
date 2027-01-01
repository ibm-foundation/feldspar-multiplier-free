// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Microbenchmark of the pure-Rust `Fspec3PackedMatrix` single-limb `int8` Arm NEON `sdot`
//! kernels (`matvec_fspec3_q8`, `matvec_fspec3_q8_par`, `matmat4_fspec3_q8`) vs `i16` fallback
//! on a `2048x2048` matrix.

use std::time::Instant;

use twindragon_core::{enumerate_profile, Fspec3Profile, Symbol};
use twindragon_kernels::{
    matmat4_fspec3_q8, matvec_fspec3_q8, matvec_fspec3_q8_par, Fspec3PackedMatrix,
};

fn make_syms(profile: Fspec3Profile, rows: usize, chunks: usize, seed: u64) -> Vec<Symbol> {
    let cb = enumerate_profile(profile);
    let mut s = seed;
    let mut out = Vec::with_capacity(rows * chunks);
    for _ in 0..(rows * chunks) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(cb[((s >> 32) as usize) % cb.len()]);
    }
    out
}

fn main() {
    let (rows, chunks) = (2048usize, 512usize);
    let n = chunks * 4;
    let mut x4: Vec<Vec<i8>> = (0..4)
        .map(|m| {
            let mut s = 0xCAFEu64 ^ (m as u64 * 0x9E37_79B9);
            (0..n)
                .map(|_| {
                    s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
                    ((s >> 24) as u8) as i8
                })
                .collect()
        })
        .collect();
    let _ = &mut x4;

    println!("=== Rust Fspec3PackedMatrix Q8 GEMV / MatMat4 Benchmark (2048x2048) ===");
    for profile in [
        Fspec3Profile::E2Wide,
        Fspec3Profile::E3Wide,
        Fspec3Profile::E4Wide,
        Fspec3Profile::D4WideFull,
    ] {
        let syms = make_syms(profile, rows, chunks, 42);
        let mat = Fspec3PackedMatrix::from_symbols(&syms, rows, chunks, Some(profile));
        let mut out = vec![0i64; rows];

        // 1-thread Q8 matvec
        for _ in 0..5 {
            matvec_fspec3_q8(&mat, &x4[0], &mut out);
        }
        let iters = 40;
        let t0 = Instant::now();
        for _ in 0..iters {
            matvec_fspec3_q8(&mat, &x4[0], &mut out);
        }
        let dt_1t = t0.elapsed().as_secs_f64() / iters as f64;

        // 10-thread Q8 matvec
        for _ in 0..5 {
            matvec_fspec3_q8_par(&mat, &x4[0], &mut out, 10);
        }
        let iters_p = 100;
        let t1 = Instant::now();
        for _ in 0..iters_p {
            matvec_fspec3_q8_par(&mat, &x4[0], &mut out, 10);
        }
        let dt_10t = t1.elapsed().as_secs_f64() / iters_p as f64;

        // 1-thread 4-token batched matmat4
        let mut o0 = vec![0i64; rows];
        let mut o1 = vec![0i64; rows];
        let mut o2 = vec![0i64; rows];
        let mut o3 = vec![0i64; rows];
        for _ in 0..5 {
            matmat4_fspec3_q8(&mat, [&x4[0], &x4[1], &x4[2], &x4[3]], [&mut o0, &mut o1, &mut o2, &mut o3]);
        }
        let iters_m4 = 30;
        let t2 = Instant::now();
        for _ in 0..iters_m4 {
            matmat4_fspec3_q8(&mat, [&x4[0], &x4[1], &x4[2], &x4[3]], [&mut o0, &mut o1, &mut o2, &mut o3]);
        }
        let dt_m4 = t2.elapsed().as_secs_f64() / iters_m4 as f64;

        let macs = (rows * n) as f64;
        println!(
            "{:<10} | {:<7} | nsym={:>5} | {:>5.1} KiB | 1T Q8: {:>5.3}ms ({:>5.1} GMAC/s) | 10T Q8: {:>5.3}ms ({:>6.1} GMAC/s) | 1T M=4: {:>5.3}ms ({:>5.1} GMAC/s)",
            profile.name(),
            if mat.fit_i8 { "i8-sdot" } else { "i16-fb" },
            mat.nsym,
            mat.resident_bytes() as f64 / 1024.0,
            dt_1t * 1e3,
            macs / (dt_1t * 1e9),
            dt_10t * 1e3,
            macs / (dt_10t * 1e9),
            dt_m4 * 1e3,
            (4.0 * macs) / (dt_m4 * 1e9),
        );
    }
}

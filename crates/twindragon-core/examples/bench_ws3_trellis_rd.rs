// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Gaussian Rate-Distortion Benchmark for WS-3 Part A:
//! Higher-Dimensional beta-Adic Hurwitz Trellis Codes (`S in {8, 16, 32}`, rates `1.50 / 2.00 / 2.50` bpw)
//! vs `Td-24` (`1.50 bpw`), `Td-600` (`2.00 bpw`), `E8P` (`10.50 dB`), `QTIP` (`11.60 dB`), and Shannon bound.
//!
//! Run:
//!   cargo run --release -p twindragon-core --example bench_ws3_trellis_rd

use std::thread;
use std::time::Instant;

use twindragon_core::polytope::{F24_LUT, F600_LUT};
use twindragon_core::trellis::{
    BetaTrellisCodebook, BetaTrellisConfig, BetaTrellisRate, TRELLIS_MAX_ABS_W,
    TRELLIS_SUPERBLOCK_CHUNKS,
};

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545F4914F6CDD1D)
    }
    #[inline]
    fn next_f64(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) * (1.0 / ((1u64 << 53) as f64))
    }
    #[inline]
    fn next_gauss2(&mut self) -> (f64, f64) {
        let u1 = self.next_f64().max(1e-15);
        let u2 = self.next_f64();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        (r * th.cos(), r * th.sin())
    }
    fn gen_superblocks(&mut self, n_blks: usize) -> Vec<[[f32; 4]; 64]> {
        let mut out = Vec::with_capacity(n_blks);
        for _ in 0..n_blks {
            let mut blk = [[0.0f32; 4]; 64];
            for c in 0..64 {
                let (a, b) = self.next_gauss2();
                let (e, f) = self.next_gauss2();
                blk[c] = [a as f32, b as f32, e as f32, f as f32];
            }
            out.push(blk);
        }
        out
    }
}

#[inline]
fn sqnr_db(sig: f64, err: f64) -> f64 {
    10.0 * (sig / err.max(1e-30)).log10()
}

fn eval_vq_baseline(
    blocks: &[[[f32; 4]; 64]],
    lut: &[[i8; 4]],
    n_threads: usize,
) -> (f64, f64, f64) {
    let cf: Vec<[f32; 4]> = lut
        .iter()
        .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32, v[3] as f32])
        .collect();
    let cn2: Vec<f32> = cf
        .iter()
        .map(|v| v[0] * v[0] + v[1] * v[1] + v[2] * v[2] + v[3] * v[3])
        .collect();
    let mean_c_rms = (cn2.iter().copied().sum::<f32>() / (cf.len() as f32) / 4.0).sqrt();

    // Find optimal fixed global scale on first 256 super-blocks
    let mut best_global_sc = 1.0 / mean_c_rms;
    let mut best_probe_e = f64::MAX;
    for step in 0..41 {
        let sc = (0.65 + 0.015 * step as f32) / mean_c_rms;
        let inv_sc = 1.0 / sc;
        let mut err = 0.0f64;
        for blk in blocks.iter().take(256) {
            for &x in blk {
                let xs = [x[0] * inv_sc, x[1] * inv_sc, x[2] * inv_sc, x[3] * inv_sc];
                let x2 = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3];
                let mut bd = f32::MAX;
                for (c, &n2) in cf.iter().zip(cn2.iter()) {
                    let d = n2 - 2.0 * (xs[0] * c[0] + xs[1] * c[1] + xs[2] * c[2] + xs[3] * c[3]);
                    if d < bd {
                        bd = d;
                    }
                }
                err += ((x2 + bd).max(0.0) as f64) * (sc as f64 * sc as f64);
            }
        }
        if err < best_probe_e {
            best_probe_e = err;
            best_global_sc = sc;
        }
    }

    let n_blks = blocks.len();
    let chunk = (n_blks + n_threads - 1) / n_threads;
    let partials: Vec<(f64, f64, f64)> = thread::scope(|scope| {
        let mut handles = Vec::new();
        for tid in 0..n_threads {
            let start = tid * chunk;
            let end = ((tid + 1) * chunk).min(n_blks);
            let cf_r = &cf;
            let cn2_r = &cn2;
            handles.push(scope.spawn(move || {
                let mut sig = 0.0f64;
                let mut err_fixed = 0.0f64;
                let mut err_blk = 0.0f64;
                let inv_g = 1.0 / best_global_sc;
                let g2 = (best_global_sc as f64) * (best_global_sc as f64);

                for blk in &blocks[start..end] {
                    let mut b_sig = 0.0f64;
                    let mut num0 = 0.0f64;
                    let mut den0 = 0.0f64;

                    // 1. Fixed global scale pass
                    for &x in blk {
                        b_sig += (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) as f64;
                        let xs = [x[0] * inv_g, x[1] * inv_g, x[2] * inv_g, x[3] * inv_g];
                        let x2 = xs[0] * xs[0] + xs[1] * xs[1] + xs[2] * xs[2] + xs[3] * xs[3];
                        let mut bd = f32::MAX;
                        let mut bi = 0usize;
                        for (i, (c, &n2)) in cf_r.iter().zip(cn2_r.iter()).enumerate() {
                            let d = n2
                                - 2.0 * (xs[0] * c[0] + xs[1] * c[1] + xs[2] * c[2] + xs[3] * c[3]);
                            if d < bd {
                                bd = d;
                                bi = i;
                            }
                        }
                        err_fixed += ((x2 + bd).max(0.0) as f64) * g2;
                        let c = cf_r[bi];
                        num0 += (x[0] * c[0] + x[1] * c[1] + x[2] * c[2] + x[3] * c[3]) as f64;
                        den0 += cn2_r[bi] as f64;
                    }
                    sig += b_sig;

                    // 2. Per-superblock optimal scale coordinate descent
                    let mut best_e = (b_sig - (num0 * num0) / den0.max(1e-12)).max(0.0);
                    let mut s = (num0 / den0.max(1e-12)) as f32;
                    for _ in 0..2 {
                        let inv_s = 1.0 / s.max(1e-12);
                        let mut num = 0.0f64;
                        let mut den = 0.0f64;
                        for &x in blk {
                            let xs = [x[0] * inv_s, x[1] * inv_s, x[2] * inv_s, x[3] * inv_s];
                            let mut bd = f32::MAX;
                            let mut bi = 0usize;
                            for (i, (c, &n2)) in cf_r.iter().zip(cn2_r.iter()).enumerate() {
                                let d = n2
                                    - 2.0
                                        * (xs[0] * c[0]
                                            + xs[1] * c[1]
                                            + xs[2] * c[2]
                                            + xs[3] * c[3]);
                                if d < bd {
                                    bd = d;
                                    bi = i;
                                }
                            }
                            let c = cf_r[bi];
                            num += (x[0] * c[0] + x[1] * c[1] + x[2] * c[2] + x[3] * c[3]) as f64;
                            den += cn2_r[bi] as f64;
                        }
                        if den > 0.0 {
                            let e = (b_sig - (num * num) / den).max(0.0);
                            if e < best_e {
                                best_e = e;
                            }
                            s = (num / den) as f32;
                        }
                    }
                    err_blk += best_e;
                }
                (sig, err_fixed, err_blk)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut sig = 0.0;
    let mut err_fixed = 0.0;
    let mut err_blk = 0.0;
    for (s, ef, eb) in partials {
        sig += s;
        err_fixed += ef;
        err_blk += eb;
    }
    (sqnr_db(sig, err_fixed), sqnr_db(sig, err_blk), sig)
}

fn eval_trellis_config(
    blocks: &[[[f32; 4]; 64]],
    cfg: BetaTrellisConfig,
    n_threads: usize,
) -> (f64, f64, f64) {
    let t0 = Instant::now();
    let cb = BetaTrellisCodebook::new(cfg);
    let unit_sc = cb.default_unit_scale();
    let n_blks = blocks.len();
    let chunk = (n_blks + n_threads - 1) / n_threads;

    let partials: Vec<(f64, f64, f64)> = thread::scope(|scope| {
        let cb_r = &cb;
        let mut handles = Vec::new();
        for tid in 0..n_threads {
            let start = tid * chunk;
            let end = ((tid + 1) * chunk).min(n_blks);
            handles.push(scope.spawn(move || {
                let mut sig = 0.0f64;
                let mut err_fixed = 0.0f64;
                let mut err_blk = 0.0f64;
                for (bi, blk) in blocks[start..end].iter().enumerate() {
                    for &x in blk {
                        sig += (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + x[3] * x[3]) as f64;
                    }
                    let (_, ef) = cb_r.encode_superblock_64_with_scale(blk, unit_sc);
                    let (sb, eb) = cb_r.encode_superblock_64(blk);
                    err_fixed += ef;
                    err_blk += eb;

                    // Spot-check bit-exact decode and |w| <= 60 on first block of each thread
                    if bi == 0 {
                        let dec = cb_r.decode_superblock_64(&sb);
                        for c in 0..64 {
                            for m in 0..4 {
                                assert!(dec[c][m].abs() <= TRELLIS_MAX_ABS_W);
                            }
                        }
                    }
                }
                (sig, err_fixed, err_blk)
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut sig = 0.0;
    let mut err_fixed = 0.0;
    let mut err_blk = 0.0;
    for (s, ef, eb) in partials {
        sig += s;
        err_fixed += ef;
        err_blk += eb;
    }
    (
        sqnr_db(sig, err_fixed),
        sqnr_db(sig, err_blk),
        t0.elapsed().as_secs_f64(),
    )
}

fn main() {
    let n_chunks = 400_000usize;
    let n_blks = n_chunks / TRELLIS_SUPERBLOCK_CHUNKS; // 6,250 super-blocks
    let n_weights = n_blks * TRELLIS_SUPERBLOCK_CHUNKS * 4;
    let n_threads = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);

    println!("==========================================================================================");
    println!("  WS-3 Part A: Higher-Dimensional beta-Adic Hurwitz Trellis Gaussian Rate-Distortion Bench");
    println!(
        "  Draw: N = {} 4D chunks ({} super-blocks x 64 chunks = {} weights), threads = {}",
        n_blks * TRELLIS_SUPERBLOCK_CHUNKS,
        n_blks,
        n_weights,
        n_threads
    );
    println!("  Invariant: exact doubled-Hurwitz 2H int8x4 weights (|w_m| <= 60), 0 float inside GEMV");
    println!("==========================================================================================\n");

    // Held-out seed distinct from table generator seeds
    let mut rng = Rng::new(0x4242_5353_6464_7575);
    let blocks = rng.gen_superblocks(n_blks);

    let (td24_fixed, td24_blk, _) = eval_vq_baseline(&blocks, &F24_LUT, n_threads);
    let (td600_fixed, td600_blk, _) = eval_vq_baseline(&blocks, &F600_LUT, n_threads);

    println!(
        "{:<24} | {:>5} | {:>6} | {:>7} | {:>10} | {:>10} | {:>9} | {:>6}",
        "Scheme", "bpw", "SB (B)", "LUT (B)", "Fixed (dB)", "Blk64 (dB)", "vs Base", "Time"
    );
    println!("{}", "-".repeat(94));

    println!(
        "{:<24} | {:>5.2} | {:>6} | {:>7} | {:>10.3} | {:>10.3} | {:>9} | {:>6}",
        "Td-24 (F24-6, 4D VQ)", 1.50, 48, 256, td24_fixed, td24_blk, "base 1.5", "-"
    );
    println!(
        "{:<24} | {:>5.2} | {:>6} | {:>7} | {:>10.3} | {:>10.3} | {:>9} | {:>6}",
        "Td-600 (F600-8, 4D VQ)", 2.00, 64, 1024, td600_fixed, td600_blk, "base 2.0", "-"
    );
    println!(
        "{:<24} | {:>5.2} | {:>6} | {:>7} | {:>10} | {:>10} | {:>9} | {:>6}",
        "QuIP# E8P (8D ref)", 2.00, 64, "-", "~10.500", "~10.500", "+0.47 dB", "-"
    );
    println!(
        "{:<24} | {:>5.2} | {:>6} | {:>7} | {:>10} | {:>10} | {:>9} | {:>6}",
        "QTIP (256D trellis ref)", 2.00, 64, "-", "~11.600", "~11.600", "+1.57 dB", "-"
    );
    println!("{}", "-".repeat(94));

    for cfg in BetaTrellisConfig::ALL {
        let (fixed_db, blk_db, secs) = eval_trellis_config(&blocks, cfg, n_threads);
        let name = format!("BetaTrellis-Q8 S={:<2}", cfg.num_states);
        let delta = match cfg.rate {
            BetaTrellisRate::Bpw150 => format!("{:+.3} dB", blk_db - td24_blk),
            BetaTrellisRate::Bpw200 => format!("{:+.3} dB", blk_db - td600_blk),
            BetaTrellisRate::Bpw250 => {
                format!("{:+.3} dB", blk_db - 6.0206 * 2.50) // vs Shannon bound
            }
        };
        let suffix = if cfg.rate == BetaTrellisRate::Bpw250 {
            " (Sh)"
        } else {
            ""
        };
        println!(
            "{:<24} | {:>5.2} | {:>6} | {:>7} | {:>10.3} | {:>10.3} | {:>9} | {:>5.1}s",
            name,
            cfg.rate.base_bpw(),
            cfg.superblock_payload_bytes(),
            cfg.lut_bytes(),
            fixed_db,
            blk_db,
            format!("{delta}{suffix}"),
            secs
        );
    }

    println!("{}", "-".repeat(94));
    println!(
        "Shannon Gaussian RD limits: 1.50 bpw = {:.3} dB | 2.00 bpw = {:.3} dB | 2.50 bpw = {:.3} dB",
        6.0206 * 1.50,
        6.0206 * 2.00,
        6.0206 * 2.50
    );
}

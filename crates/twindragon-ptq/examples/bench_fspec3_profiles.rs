// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Benchmark the new Twindragon `Fspec3Profile` ladder (`Td-d0w`..`Td-e4w`) in pure Rust:
//! 1. Correlated-Hessian Block-4 / 4-state DP E8-glue LDLQ rate-distortion frontier on Gaussian
//!    and real BF16 `Inkling-2-Mini` (`wq_du.weight`) `[64x512]`.
//! 2. `Td-e4w` / `Td-d4w` single-limb `int8` (`|w| <= 127`) verification and `drop=1` elastic SQNR.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::time::Instant;

use twindragon_core::Fspec3Profile;
use twindragon_ptq::{quantize_matrix_fspec3, Fspec3PtqConfig, ScaleMode};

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
    let ncal = 512usize;
    let z = make_gaussian(ncal, k, seed);
    let ch = make_gaussian(1, k, seed ^ 0x9999);
    let mut x = vec![0.0f64; ncal * k];
    for t in 0..ncal {
        let mut prev = z[t * k];
        x[t * k] = prev * (0.5 * ch[0]).exp();
        for j in 1..k {
            prev = 0.6 * prev + (1.0 - 0.36f64).sqrt() * z[t * k + j];
            x[t * k + j] = prev * (0.5 * ch[j]).exp();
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

fn load_bf16_block(path: &str, tensor_name: &str, rows: usize, cols: usize) -> Option<Vec<f64>> {
    let mut f = File::open(path).ok()?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).ok()?;
    let hlen = u64::from_le_bytes(len_buf) as usize;
    let mut hdr_bytes = vec![0u8; hlen];
    f.read_exact(&mut hdr_bytes).ok()?;
    let hdr = String::from_utf8(hdr_bytes).ok()?;
    let key = format!("\"{}\"", tensor_name);
    let pos = hdr.find(&key)?;
    let sub = &hdr[pos..];
    let sh_pos = sub.find("\"shape\":[")? + 9;
    let sh_end = sub[sh_pos..].find(']')? + sh_pos;
    let dims: Vec<usize> = sub[sh_pos..sh_end]
        .split(',')
        .filter_map(|s| s.trim().parse().ok())
        .collect();
    let cf = *dims.get(1)?;
    let off_pos = sub.find("\"data_offsets\":[")? + 16;
    let off_end = sub[off_pos..].find(',')? + off_pos;
    let off0: u64 = sub[off_pos..off_end].trim().parse().ok()?;

    let mut out = vec![0.0f64; rows * cols];
    let mut row_buf = vec![0u8; cols * 2];
    for r in 0..rows {
        f.seek(SeekFrom::Start(8 + hlen as u64 + off0 + (r * cf * 2) as u64))
            .ok()?;
        f.read_exact(&mut row_buf).ok()?;
        for c in 0..cols {
            let u = u16::from_le_bytes([row_buf[2 * c], row_buf[2 * c + 1]]);
            out[r * cols + c] = f32::from_bits((u as u32) << 16) as f64;
        }
    }
    Some(out)
}

fn sqnr_db(w: &[f64], wh: &[f64]) -> f64 {
    let sig: f64 = w.iter().map(|x| x * x).sum();
    let err: f64 = w.iter().zip(wh.iter()).map(|(a, b)| (a - b).powi(2)).sum();
    10.0 * (sig / err.max(1e-30)).log10()
}

fn run_suite(label: &str, w: &[f64], rows: usize, cols: usize, h: &[f64]) {
    println!("\n=== {label} [{rows}x{cols}] (PowerOfTwo scale, 4-state DP E8-glue / Block-4 LDLQ) ===");
    println!(
        "{:<10} | {:>7} | {:>5} | {:>9} | {:>9} | {:>9} | {:>9} | {:>7}",
        "Profile", "Fix bpw", "Max|w|", "H-SQNR", "Wt-SQNR", "drop1 raw", "drop1 cen", "Time"
    );
    println!("{}", "-".repeat(86));
    let profiles = [
        Fspec3Profile::D0Wide,
        Fspec3Profile::E1Wide,
        Fspec3Profile::D1Wide,
        Fspec3Profile::E2Wide,
        Fspec3Profile::D2Wide,
        Fspec3Profile::E3Wide,
        Fspec3Profile::D3Wide,
        Fspec3Profile::E4Wide,
        Fspec3Profile::D4Wide,
    ];
    for p in profiles {
        let mut cfg = Fspec3PtqConfig::new(p);
        cfg.scale_mode = ScaleMode::PowerOfTwo;
        let t0 = Instant::now();
        let (layer, m) = quantize_matrix_fspec3(w, rows, cols, Some(h), &cfg);
        let dt = t0.elapsed().as_secs_f64() * 1e3;
        layer.verify_invariants().unwrap();
        let (d1_raw, d1_cen) = if p.tail_len() >= 1 {
            (
                sqnr_db(w, &layer.dequantize_dense_elastic(1, false)),
                sqnr_db(w, &layer.dequantize_dense_elastic(1, true)),
            )
        } else {
            (m.weight_sqnr_db, m.weight_sqnr_db)
        };
        println!(
            "{:<10} | {:>7.3} | {:>5} | {:>7.3}dB | {:>7.3}dB | {:>7.3}dB | {:>7.3}dB | {:>5.1}ms",
            p.name(),
            p.fixed_bpw(),
            layer.max_abs_w(),
            m.hessian_sqnr_db,
            m.weight_sqnr_db,
            d1_raw,
            d1_cen,
            dt
        );
    }
}

fn main() {
    let (rows, cols) = (64, 512);
    let h = make_correlated_hessian(cols, 42);
    let w_gauss = make_gaussian(rows, cols, 123);
    run_suite("Gaussian N(0,1)", &w_gauss, rows, cols, &h);

    let path = "models/thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors";
    if let Some(w_real) = load_bf16_block(path, "model.llm.layers.0.attn.wq_du.weight", rows, cols) {
        run_suite("Real BF16 Inkling-2-Mini wq_du", &w_real, rows, cols, &h);
    }
}

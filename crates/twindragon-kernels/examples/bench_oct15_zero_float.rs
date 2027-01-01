// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Microbenchmark comparing zero-bloat bit-packed [`Oct15CodedMatrix`] vs unpacked byte-plane
//! [`CodedPermuteMatrix`] for `Td-C2g-O15` (`T=2`) and `Td-C3g-O15` (`T=3`) on 0-float / 0-mul
//! Code x Code GEMV, verifying bit-exact parity (`max |delta| == 0`).

use std::time::Instant;
use twindragon_core::{CodedNumeral, CodedTerm, Symbol};
use twindragon_kernels::{CodedPermuteMatrix, Oct15CodedMatrix};

fn make_oct15_glued_symbols(rows: usize, chunks: usize, tail_len: u8, seed: u64) -> Vec<Symbol> {
    let mut s = seed;
    let mut next = || -> u64 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        s
    };
    let mut out = vec![Symbol::ZERO; rows * chunks];
    for r in 0..rows {
        let mut c = 0usize;
        while c < chunks {
            let d0 = ((next() >> 32) & 3) as u8;
            for lane in 0..2 {
                let h = ((next() >> 32) % 124) as u8;
                out[r * chunks + c + lane] = if h >= 120 {
                    Symbol::ZERO
                } else {
                    let slot = h / 24;
                    let u = h % 24;
                    let d1 = ((next() >> 24) & 3) as u8;
                    let d2 = if tail_len == 3 { ((next() >> 20) & 3) as u8 } else { 0 };
                    Symbol::general(u, slot & 1, slot / 2, tail_len, [d0, d1, d2, 0])
                };
            }
            c += 2;
        }
    }
    out
}

fn make_terms(chunks: usize, terms_per_chunk: usize, seed: u64) -> Vec<CodedTerm> {
    let mut s = seed;
    let mut next = || -> u64 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        s
    };
    let mut terms = Vec::with_capacity(chunks * terms_per_chunk);
    for c in 0..chunks {
        for _ in 0..terms_per_chunk {
            let u = ((next() >> 32) % 24) as u8;
            let tw = ((next() >> 28) & 1) as u8;
            let oct = ((next() >> 20) % 12) as u8;
            terms.push(CodedTerm {
                chunk: c as u32,
                numeral: CodedNumeral::new(u, tw, oct),
            });
        }
    }
    terms
}

fn main() {
    let rows = 4096usize;
    let cols = 4096usize;
    let chunks = cols / 4;
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let iters = 40usize;
    let terms_per_chunk = 3usize;
    let terms = make_terms(chunks, terms_per_chunk, 0xCAFE_BABE);

    let backend = {
        #[cfg(target_arch = "x86_64")]
        {
            if std::is_x86_feature_detected!("avx512vbmi")
                && std::is_x86_feature_detected!("avx512bw")
                && std::is_x86_feature_detected!("avx512vl")
            {
                "x86_64 AVX-512VBMI (vpermi2b, 64-row ZMM)"
            } else if std::is_x86_feature_detected!("avx2") {
                "x86_64 AVX2 (vpshufb + vpblendvb)"
            } else {
                "scalar"
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            "aarch64 NEON (vqtbl4q_s8 / vqtbl2q_s8)"
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            "scalar"
        }
    };

    println!("=== Oct1.5 Zero-Bloat 0-Float Code x Code GEMV Benchmark ===");
    println!("Shape: {rows}x{cols} ({chunks} chunks), {terms_per_chunk} terms/chunk, threads={threads}, iters={iters}");
    println!("Backend: {backend}");
    println!();
    println!(
        "{:<14} | {:<18} | {:>10} | {:>11} | {:>9} | {:>10} | {:>10} | {:>12}",
        "Profile", "Layout", "Payload", "w/ G128", "RAM (MB)", "ms/matvec", "GMAC/s", "max |delta|"
    );
    println!("{}", "-".repeat(104));

    let macs = (rows as f64) * (cols as f64);

    for &(name, tail_len) in &[("Td-C2g-O15", 2u8), ("Td-C3g-O15", 3u8)] {
        let syms = make_oct15_glued_symbols(rows, chunks, tail_len, 0x1234_0000 + tail_len as u64);
        let packed = Oct15CodedMatrix::from_symbols(&syms, rows, chunks, tail_len);
        let unpacked = CodedPermuteMatrix::from_symbols(&syms, rows, chunks, tail_len);

        let mut out_packed = vec![0i64; rows];
        let mut out_unpacked = vec![0i64; rows];

        // Warmup + exact parity check
        packed.gemv_terms_par(&terms, &mut out_packed, threads).unwrap();
        unpacked.gemv_terms_par(&terms, &mut out_unpacked, threads).unwrap();
        let max_delta = out_packed
            .iter()
            .zip(out_unpacked.iter())
            .map(|(&a, &b)| (a - b).abs())
            .max()
            .unwrap_or(0);
        assert_eq!(max_delta, 0, "{name}: bit-exact parity failed (max |delta| = {max_delta})");

        // Benchmark unpacked CodedPermuteMatrix
        let t0 = Instant::now();
        for _ in 0..iters {
            unpacked.gemv_terms_par(&terms, &mut out_unpacked, threads).unwrap();
        }
        let dt_unpacked = t0.elapsed().as_secs_f64() / (iters as f64);
        let unpacked_payload_bpw = unpacked.weight_bytes_per_weight() * 8.0;
        let unpacked_total_bpw = unpacked_payload_bpw + 0.125;
        let unpacked_mb = (unpacked.code.len() as f64) / (1024.0 * 1024.0);

        // Benchmark bit-packed Oct15CodedMatrix
        let t1 = Instant::now();
        for _ in 0..iters {
            packed.gemv_terms_par(&terms, &mut out_packed, threads).unwrap();
        }
        let dt_packed = t1.elapsed().as_secs_f64() / (iters as f64);
        let packed_payload_bpw = packed.bits_per_weight();
        let packed_total_bpw = packed.bits_per_weight_with_g128();
        let packed_mb = (packed.code.len() as f64) / (1024.0 * 1024.0);

        println!(
            "{:<14} | {:<18} | {:>6.3} bpw | {:>7.3} bpw | {:>9.2} | {:>10.3} | {:>10.2} | {:>12}",
            name,
            "Unpacked (byte)",
            unpacked_payload_bpw,
            unpacked_total_bpw,
            unpacked_mb,
            dt_unpacked * 1e3,
            (macs / dt_unpacked) / 1e9,
            "ref"
        );
        println!(
            "{:<14} | {:<18} | {:>6.3} bpw | {:>7.3} bpw | {:>9.2} | {:>10.3} | {:>10.2} | {:>12}",
            name,
            "Oct15 (bit-packed)",
            packed_payload_bpw,
            packed_total_bpw,
            packed_mb,
            dt_packed * 1e3,
            (macs / dt_packed) / 1e9,
            max_delta
        );
        let ram_saving_pct = 100.0 * (1.0 - packed_mb / unpacked_mb);
        let speedup = dt_unpacked / dt_packed;
        println!(
            "  -> {name}: RAM reduction = {ram_saving_pct:.1}% ({unpacked_total_bpw:.3} -> {packed_total_bpw:.3} bpw, 0% wire bloat), speedup = {speedup:.2}x, max |delta| = {max_delta}"
        );
        println!();
    }
}

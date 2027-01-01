// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Microbenchmark of the pure-Rust Arm NEON `vqtbl` Code × Code kernels (`CodedPermuteMatrix`
//! for `T = 0..4`) and In-Codebook Attention (`CodedKeyStore` `Q·K` and `CodedValueStore` `A·V`).

use std::time::Instant;

use twindragon_core::{emit_terms, enumerate_rate_class, CodedNumeral, EmitRule, Symbol};
use twindragon_kernels::{CodedKeyStore, CodedPermuteMatrix, CodedValueStore};

fn rand_syms(rows: usize, chunks: usize, tail_len: u8, seed: u64) -> Vec<Symbol> {
    let cb = enumerate_rate_class(tail_len);
    let mut s = seed;
    let mut out = Vec::with_capacity(rows * chunks);
    for _ in 0..(rows * chunks) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        out.push(cb[((s >> 32) as usize) % cb.len()]);
    }
    out
}

fn rand_numerals(chunks: usize, max_oct: u8, seed: u64) -> Vec<CodedNumeral> {
    let mut s = seed;
    let mut out = Vec::with_capacity(chunks);
    for _ in 0..chunks {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
        let u = ((s >> 32) as usize % 24) as u8;
        let t = ((s >> 40) & 1) as u8;
        let o = ((s >> 44) as u8) % (max_oct + 1);
        out.push(CodedNumeral::new(u, t, o));
    }
    out
}

fn main() {
    let (rows, chunks) = (2048usize, 512usize);
    let macs = (rows * chunks * 4) as f64;
    let xs: Vec<Vec<CodedNumeral>> = (0..32)
        .map(|v| rand_numerals(chunks, 5, 0xBEEF + v * 997))
        .collect();
    let x_refs: Vec<&[CodedNumeral]> = xs.iter().map(|v| v.as_slice()).collect();

    println!("=== Rust Code x Code NEON vqtbl GEMV / GEMM (2048x2048, ZERO multiplies) ===");
    println!(
        "{:<8} | {:>5} | {:>19} | {:>20} | {:>22}",
        "Tail", "B/w", "1T batch=1", "10T batch=1", "1T batch=32 (per vec)"
    );
    println!("{}", "-".repeat(86));

    for tail_len in 0..=4u8 {
        let syms = rand_syms(rows, chunks, tail_len, 42 + tail_len as u64);
        let mat = CodedPermuteMatrix::from_symbols(&syms, rows, chunks, tail_len);
        let mut out = vec![0i64; rows];
        let mut bout = vec![0i64; 32 * rows];

        // 1T batch=1
        for _ in 0..10 {
            mat.gemv_coded(&xs[0], &mut out).unwrap();
        }
        let it1 = 100;
        let t0 = Instant::now();
        for _ in 0..it1 {
            mat.gemv_coded(&xs[0], &mut out).unwrap();
        }
        let dt1 = t0.elapsed().as_secs_f64() / it1 as f64;

        // 10T batch=1
        for _ in 0..10 {
            mat.gemv_coded_par(&xs[0], &mut out, 10).unwrap();
        }
        let it10 = 200;
        let t1 = Instant::now();
        for _ in 0..it10 {
            mat.gemv_coded_par(&xs[0], &mut out, 10).unwrap();
        }
        let dt10 = t1.elapsed().as_secs_f64() / it10 as f64;

        // 1T batch=32
        for _ in 0..3 {
            mat.gemm_coded(&x_refs, &mut bout, rows).unwrap();
        }
        let itb = 10;
        let t2 = Instant::now();
        for _ in 0..itb {
            mat.gemm_coded(&x_refs, &mut bout, rows).unwrap();
        }
        let dtb = t2.elapsed().as_secs_f64() / (itb as f64 * 32.0);

        println!(
            "T={:<6} | {:>5.2} | {:>6.4}ms ({:>5.1} GM/s) | {:>6.4}ms ({:>6.1} GM/s) | {:>6.4}ms ({:>5.1} GM/s)",
            tail_len,
            mat.weight_bytes_per_weight(),
            dt1 * 1e3,
            macs / (dt1 * 1e9),
            dt10 * 1e3,
            macs / (dt10 * 1e9),
            dtb * 1e3,
            macs / (dtb * 1e9),
        );
    }

    // Attention Q*K and A*V at ctx=4096, head_dim=128 (1-thread)
    let ctx = 4096usize;
    let hd = 128usize;
    let k_chunks = hd / 4;
    let k_syms = rand_syms(ctx, k_chunks, 0, 0x1111);
    let mut ks = CodedKeyStore::new(k_chunks);
    for i in 0..ctx {
        ks.append_symbols(&k_syms[i * k_chunks..(i + 1) * k_chunks]).unwrap();
    }
    let q_num = rand_numerals(k_chunks, 5, 0x2222);
    let mut scores = vec![0i64; ctx];
    for _ in 0..20 {
        ks.scores_coded(&q_num, &mut scores).unwrap();
    }
    let it_qk = 500;
    let t_qk = Instant::now();
    for _ in 0..it_qk {
        ks.scores_coded(&q_num, &mut scores).unwrap();
    }
    let dt_qk = t_qk.elapsed().as_secs_f64() / it_qk as f64;

    let seq_chunks = ctx / 4;
    let v_syms = rand_syms(hd, seq_chunks, 0, 0x3333);
    let mut vs = CodedValueStore::new(hd);
    for c in 0..seq_chunks {
        let col: Vec<Symbol> = (0..hd).map(|d| v_syms[d * seq_chunks + c]).collect();
        vs.append_seq_chunk(&col).unwrap();
    }
    let attn_raw: Vec<i64> = (0..ctx).map(|i| if i % 16 == 0 { 1000 } else { 3 }).collect();
    let em_a = emit_terms(&attn_raw, EmitRule { max_terms: 2, window: 12 }).unwrap();
    let mut av_out = vec![0i64; hd];
    for _ in 0..20 {
        vs.output_terms(&em_a.terms, &mut av_out).unwrap();
    }
    let it_av = 500;
    let t_av = Instant::now();
    for _ in 0..it_av {
        vs.output_terms(&em_a.terms, &mut av_out).unwrap();
    }
    let dt_av = t_av.elapsed().as_secs_f64() / it_av as f64;

    println!("\n=== In-Codebook Attention (ctx=4096, head_dim=128, 1-thread M3 Max, 2 bpw KV) ===");
    println!(
        "  Q*K (CodedKeyStore, 1 term/chunk):   {:>6.4} ms ({:>5.1} GMAC/s)",
        dt_qk * 1e3,
        (ctx * hd) as f64 / (dt_qk * 1e9)
    );
    println!(
        "  A*V (CodedValueStore, <=2 terms):    {:>6.4} ms ({:>5.1} GMAC/s, {} active terms / {} chunks)",
        dt_av * 1e3,
        (ctx * hd) as f64 / (dt_av * 1e9),
        em_a.terms.len(),
        seq_chunks
    );
}

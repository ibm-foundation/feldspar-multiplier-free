// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Generates real binary golden vectors from `twindragon-core` and `twindragon-kernels`
//! for live Verilator RTL co-simulation of `twindragon_cxl_multichan_top.sv` (4 channels,
//! 128 parallel zero-DSP H-Twist PEs + 4 on-chip Block-64 RHT engines).
//!
//! Binary file format per test case (`build/vectors/<name>.bin`, little-endian):
//!   Header (24 bytes):
//!     u32 num_channels (= 4)
//!     u32 total_rows
//!     u32 chunks       (K_dim = 4 * chunks)
//!     u32 k_bits       (2, 3, or 4)
//!     u32 rht_en       (0 or 1)
//!     u32 rht_sign_bytes
//!   Body:
//!     i16[chunks * 4]         raw input activations `x`
//!     u8[rht_sign_bytes]      packed RHT-64 sign bitmasks (bit i=1 -> negate; 0 bytes if rht_en=0)
//!     For each channel c in 0..num_channels:
//!       u32 ch_rows
//!       u32 nib_bytes
//!       u32 tw_words
//!       u8[nib_bytes]         exact `HTwistBlockedMatrix.nibs`
//!       u32[tw_words]         exact `HTwistBlockedMatrix.twists`
//!       i64[ch_rows]          exact `matvec_htwist_ref` expected outputs

extern crate twindragon_core;
extern crate twindragon_kernels;

use twindragon_core::{fwht_inplace_i64, generate_rht_signs, matvec_htwist_ref, HTwistSymbol};
use twindragon_kernels::{matvec_htwist_scalar, HTwistBlockedMatrix};
use std::fs::{self, File};
use std::io::Write;
use std::path::Path;

fn next_rng(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Bit-exact mirror of `twindragon_rht64.sv`:
/// `y = clamp((H_64 * diag(signs) * x) >> 3, -32767, +32767)`
fn apply_rht64_exact_i16(x: &[i16], signs: &[i8]) -> Vec<i32> {
    assert_eq!(x.len() % 64, 0);
    assert_eq!(x.len(), signs.len());
    let mut out = Vec::with_capacity(x.len());
    for (xb, sb) in x.chunks_exact(64).zip(signs.chunks_exact(64)) {
        let mut buf = [0i64; 64];
        for i in 0..64 {
            let v = xb[i] as i64;
            buf[i] = if sb[i] < 0 { -v } else { v };
        }
        fwht_inplace_i64(&mut buf);
        for &v in &buf {
            let scaled = (v >> 3).clamp(-32767, 32767) as i32;
            out.push(scaled);
        }
    }
    out
}

fn emit_case(
    out_dir: &Path,
    name: &str,
    num_channels: usize,
    ch_rows_list: &[usize],
    chunks: usize,
    k_bits: u8,
    rht_en: bool,
    mut seed: u32,
) {
    assert_eq!(ch_rows_list.len(), num_channels);
    let total_rows: usize = ch_rows_list.iter().sum();
    let k_dim = chunks * 4;

    // Generate raw signed activations (include wide range + outliers to stress RHT-64 & T16)
    let mut x_raw_i16 = Vec::with_capacity(k_dim);
    for i in 0..k_dim {
        let r = next_rng(&mut seed);
        let v: i16 = if rht_en {
            // Span [-8192, +8191] with occasional spikes so RHT disperses energy cleanly
            if i % 64 == 0 {
                12000
            } else {
                ((r & 0x1FFF) as i32 - 4096) as i16
            }
        } else {
            ((r & 0x3FFF) as i32 - 8192) as i16
        };
        x_raw_i16.push(v);
    }

    // Optional Block-64 RHT signs (packed bit i = 1 iff sign < 0)
    let (x_eff_i32, rht_sign_bytes): (Vec<i32>, Vec<u8>) = if rht_en {
        assert_eq!(chunks % 16, 0, "RHT-64 requires K_dim divisible by 64");
        let signs = generate_rht_signs(k_dim, (seed as u64) | 0xA5A5_0000_0000_0000);
        let eff = apply_rht64_exact_i16(&x_raw_i16, &signs);
        let mut packed = vec![0u8; k_dim / 8];
        for (i, &s) in signs.iter().enumerate() {
            if s < 0 {
                packed[i >> 3] |= 1u8 << (i & 7);
            }
        }
        (eff, packed)
    } else {
        (x_raw_i16.iter().map(|&v| v as i32).collect(), Vec::new())
    };

    let path = out_dir.join(format!("{name}.bin"));
    let mut f = File::create(&path).expect("create vector file");

    // Write header
    f.write_all(&(num_channels as u32).to_le_bytes()).unwrap();
    f.write_all(&(total_rows as u32).to_le_bytes()).unwrap();
    f.write_all(&(chunks as u32).to_le_bytes()).unwrap();
    f.write_all(&(k_bits as u32).to_le_bytes()).unwrap();
    f.write_all(&(if rht_en { 1u32 } else { 0u32 }).to_le_bytes()).unwrap();
    f.write_all(&(rht_sign_bytes.len() as u32).to_le_bytes()).unwrap();

    for &v in &x_raw_i16 {
        f.write_all(&v.to_le_bytes()).unwrap();
    }
    f.write_all(&rht_sign_bytes).unwrap();

    // Generate row-sharded weights per channel using REAL `HTwistBlockedMatrix::from_symbols`
    for &ch_rows in ch_rows_list {
        let mut syms = Vec::with_capacity(ch_rows * chunks);
        for _ in 0..(ch_rows * chunks) {
            let r = next_rng(&mut seed);
            let mut nibs = [0u8; 5];
            nibs[0] = ((r >> 1) & 0xF) as u8;
            nibs[1] = ((r >> 5) & 0xF) as u8;
            nibs[2] = ((r >> 9) & 0xF) as u8;
            nibs[3] = ((r >> 13) & 0xF) as u8;
            syms.push(HTwistSymbol {
                twist: (r & 1) as u8,
                k_bits,
                nibs,
            });
        }

        let mat = HTwistBlockedMatrix::from_symbols(&syms, ch_rows, chunks, k_bits);
        let mut ref_out = vec![0i64; ch_rows];
        let mut scalar_out = vec![0i64; ch_rows];
        matvec_htwist_ref(&syms, ch_rows, chunks, &x_eff_i32, &mut ref_out);
        matvec_htwist_scalar(&mat, &x_eff_i32, &mut scalar_out);
        assert_eq!(ref_out, scalar_out, "Rust ref vs scalar mismatch on {name}");

        f.write_all(&(ch_rows as u32).to_le_bytes()).unwrap();
        f.write_all(&(mat.nibs.len() as u32).to_le_bytes()).unwrap();
        f.write_all(&(mat.twists.len() as u32).to_le_bytes()).unwrap();
        f.write_all(&mat.nibs).unwrap();
        for &tw in &mat.twists {
            f.write_all(&tw.to_le_bytes()).unwrap();
        }
        for &acc in &ref_out {
            f.write_all(&acc.to_le_bytes()).unwrap();
        }
    }

    println!(
        "Generated {:22} | H{k_bits}-Twist | {}ch | rows={:3} x K={:3} | RHT64={}",
        path.display(),
        num_channels,
        total_rows,
        k_dim,
        if rht_en { "ON " } else { "OFF" }
    );
}

fn main() {
    let out_dir = Path::new("build/vectors");
    fs::create_dir_all(out_dir).expect("mkdir build/vectors");

    // 1. H2-Twist non-32 row tails across all 4 channels (35x4 = 140 rows, K=64)
    emit_case(out_dir, "mc_h2_140x64", 4, &[35, 35, 35, 35], 16, 2, false, 0x1020_3040);
    // 2. H3-Twist non-32 rows + odd chunks across 4 channels (45x4 = 180 rows, K=108 = 27 chunks)
    emit_case(out_dir, "mc_h3_180x108", 4, &[45, 45, 45, 45], 27, 3, false, 0x5060_7080);
    // 3. H4-Twist WITH ON-CHIP MULTIPLIER-FREE RHT-64 (64x4 = 256 rows, K=256)
    emit_case(out_dir, "mc_h4_rht_256x256", 4, &[64, 64, 64, 64], 64, 4, true, 0x90A0_B0C0);
    // 4. H4-Twist LLM-scale projection (128x4 = 512 rows, K=512 = 262,144 weights)
    emit_case(out_dir, "mc_h4_llm_512x512", 4, &[128, 128, 128, 128], 128, 4, false, 0xD0E0_F012);
    // 5. H4-Twist LLM-scale WITH ON-CHIP RHT-64 (128x4 = 512 rows, K=512)
    emit_case(out_dir, "mc_h4_rht_512x512", 4, &[128, 128, 128, 128], 128, 4, true, 0xCAFE_F31D);
}

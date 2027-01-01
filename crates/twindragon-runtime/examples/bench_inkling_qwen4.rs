// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Real-weight `Fspec3` Profile Ladder & Arm NEON Kernel Showdown on:
//!   - `thinkingmachines/Inkling-2-Mini` (`models/thinkingmachines/Inkling-2-Mini`)
//!   - `Qwen/Qwen4-35B-A3B` (`models/Qwen/Qwen4-35B-A3B`)
//!
//! Measures across `Td-C0`, `Td-C1g`, `Td-C2g`, `Td-C3g`, `Td-C4g-I8`:
//!   - Exact weight SQNR, true bpw, `max |w|` (all single-limb `int8`, `<= 120 <= 127`)
//!   - Real 0-mul Arm NEON `vqtbl` (`CodedPermuteMatrix`) 10T throughput & matvec latency
//!   - Real single-limb `int8` Arm NEON `sdot` (`Fspec3SdotMatrix`) 10T throughput & matvec latency
//!   - End-to-end matvec output cosine & SQNR (0-mul Code × Code vs exact FP64)

use std::path::Path;
use std::time::Instant;
use twindragon_core::{dy_slice_to_terms, Dy, EmitRule, Fspec3Profile};
use twindragon_kernels::{matvec_fspec3_q8_par, CodedPermuteMatrix, Fspec3PackedMatrix};
use twindragon_ptq::{quantize_matrix_fspec3_par, Fspec3PtqConfig, IncoherenceMode, ScaleMode};
use twindragon_runtime::coded_block::CodedLinear;
use twindragon_runtime::safetensors::SafetensorsReader;

fn bench_matrix(label: &str, w_f32: &[f32], rows: usize, cols: usize, threads: usize) {
    let w_f64: Vec<f64> = w_f32.iter().map(|&v| v as f64).collect();
    let chunks = cols / 4;

    // Synthetic Gaussian-like activation for matvec fidelity & kernel timing
    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut x_f64 = vec![0.0f64; cols];
    for v in x_f64.iter_mut() {
        let mut acc = 0.0f64;
        for _ in 0..4 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            acc += (((s >> 33) as i64 - (1i64 << 30)) as f64) / ((1i64 << 30) as f64);
        }
        *v = acc * 0.5;
    }
    let x_dy: Vec<Dy> = x_f64.iter().map(|&v| Dy::from_f64(v)).collect();
    let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();

    let mut y_ref = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        let row = &w_f64[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc += row[c] * x_f64[c];
        }
        y_ref[r] = acc;
    }

    println!("\n=== {label} [{rows} x {cols}] ({:.2}M weights, {threads}T) ===", (rows * cols) as f64 / 1e6);
    println!(
        "{:<10} | {:>5} | {:>6} | {:>7} | {:>7} | {:>7} | {:>12} | {:>12}",
        "Profile", "bpw", "max|w|", "W-SQNR", "Y-SQNR", "Y-cos", "0-mul vqtbl", "int8 sdot"
    );
    println!("{:-<88}", "");

    for &profile in &Fspec3Profile::GLUED_INT8_LADDER {
        let cfg = Fspec3PtqConfig {
            profile,
            scale_mode: ScaleMode::RowFloat,
            incoherence: IncoherenceMode::None,
            use_ldlq: false,
            hessian_damp: 0.01,
            scale_iters: 2,
        };
        let (layer, metrics) = quantize_matrix_fspec3_par(&w_f64, rows, cols, None, &cfg, threads);
        layer.verify_invariants().expect("invariant check failed");
        let max_w = layer.max_abs_w();

        // 1. 0-mul Code x Code matvec fidelity + timing
        let terms_k = match profile.tail_len() {
            0 => 2,
            1 | 2 | 3 => 3,
            _ => 4,
        };
        let (em, base) = dy_slice_to_terms(
            &x_dy,
            EmitRule {
                max_terms: terms_k,
                window: 16,
            },
        );
        let row_scale: Vec<Dy> = layer.group_scales.iter().map(|&sc| Dy::from_f64(sc)).collect();
        let clin = CodedLinear::from_symbols(
            &layer.symbols,
            rows,
            chunks,
            profile.tail_len(),
            row_scale,
        );
        let y_coded = clin.forward_terms_par(&em.terms, base + em.exponent, threads);

        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut dot = 0.0f64;
        let mut nc = 0.0f64;
        for r in 0..rows {
            let yr = y_ref[r];
            let yc = y_coded[r].to_f64();
            sig += yr * yr;
            err += (yr - yc) * (yr - yc);
            dot += yr * yc;
            nc += yc * yc;
        }
        let y_sqnr = 10.0 * (sig / err.max(1e-30)).log10();
        let y_cos = dot / (sig.sqrt() * nc.sqrt() + 1e-30);

        // Benchmark 0-mul CodedPermuteMatrix (1-term raw kernel & multi-term)
        let cpm = CodedPermuteMatrix::from_symbols(&layer.symbols, rows, chunks, profile.tail_len());
        let (em1, _) = dy_slice_to_terms(&x_dy, EmitRule { max_terms: 1, window: 16 });
        let mut acc = vec![0i64; rows];
        let iters = 80usize;
        cpm.gemv_terms_par(&em1.terms, &mut acc, threads).unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            cpm.gemv_terms_par(&em1.terms, &mut acc, threads).unwrap();
        }
        let vqtbl_s = t0.elapsed().as_secs_f64() / (iters as f64);
        let vqtbl_gmacs = ((rows * cols) as f64) / (vqtbl_s * 1e9);

        // Benchmark single-limb int8 NEON sdot (Fspec3PackedMatrix)
        let sdot_mat = Fspec3PackedMatrix::from_symbols(&layer.symbols, rows, chunks, Some(profile));
        assert!(sdot_mat.fit_i8);
        let x_i8: Vec<i8> = x_f32.iter().map(|&v| (v * 64.0).clamp(-127.0, 127.0) as i8).collect();
        let mut y_sdot = vec![0i64; rows];
        matvec_fspec3_q8_par(&sdot_mat, &x_i8, &mut y_sdot, threads);
        let t1 = Instant::now();
        for _ in 0..iters {
            matvec_fspec3_q8_par(&sdot_mat, &x_i8, &mut y_sdot, threads);
        }
        let sdot_s = t1.elapsed().as_secs_f64() / (iters as f64);
        let sdot_gmacs = ((rows * cols) as f64) / (sdot_s * 1e9);

        println!(
            "{:<10} | {:>5.2} | {:>6} | {:>5.2}dB | {:>5.2}dB | {:>7.5} | {:>6.1} GM/s | {:>6.1} GM/s",
            profile.name(),
            metrics.bits_per_weight,
            max_w,
            metrics.weight_sqnr_db,
            y_sqnr,
            y_cos,
            vqtbl_gmacs,
            sdot_gmacs
        );
    }
}

fn main() -> Result<(), String> {
    let threads = 10usize;
    let inkling_dir = Path::new("models/thinkingmachines/Inkling-2-Mini");
    if inkling_dir.exists() {
        let st = SafetensorsReader::open_dir(inkling_dir)?;
        for name in [
            "model.llm.layers.0.attn.wq_du.weight",
            "model.llm.layers.0.attn.wo_ud.weight",
            "model.llm.layers.6.attn.wq_du.weight",
        ] {
            if let Some(sh) = st.shape(name) {
                let (r, c) = (sh[0], sh[1]);
                let w = st.read_f32(name)?;
                bench_matrix(&format!("Inkling-2-Mini {name}"), &w, r, c, threads);
            }
        }
    }

    let qwen4_dir = Path::new("models/Qwen/Qwen4-35B-A3B");
    if qwen4_dir.exists() {
        let st = SafetensorsReader::open_dir(qwen4_dir)?;
        for name in [
            "model.language_model.layers.3.self_attn.q_proj.weight",
            "model.language_model.layers.3.self_attn.o_proj.weight",
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        ] {
            if let Some(sh) = st.shape(name) {
                let (r, c) = (sh[0], sh[1]);
                let w = st.read_f32(name)?;
                bench_matrix(&format!("Qwen4-35B-A3B {name}"), &w, r, c, threads);
            }
        }
    }
    Ok(())
}

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Head-to-head comparison of Existing Twindragon `H-Twist` profiles (`H2`, `H3`, `H4`)
//! vs Imported Feldspar `Fspec3` profiles (`Td-C0`, `Td-C1g`, `Td-C2g`, `Td-C3g`, `Td-C4g-I8`)
//! on real `Inkling-2-Mini` and `Qwen4-35B-A3B` weights (Apple M3 Max, 10T).

use std::path::Path;
use std::time::Instant;
use twindragon_core::{dy_slice_to_terms, Dy, EmitRule, Fspec3Profile, TD_RHT64_SIGN_MASK};
use twindragon_kernels::{
    matvec_fspec3_q8_par, matvec_htwist_dot_grouped_par, matvec_htwist_grouped_par,
    CodedPermuteMatrix, Fspec3PackedMatrix, HTwistGroupedDotMatrix, HTwistGroupedMatrix,
};
use twindragon_ptq::{
    quantize_matrix_fspec3_par, quantize_matrix_htwist_par, Fspec3PtqConfig, HTwistPtqConfig,
    IncoherenceMode, ScaleMode,
};
use twindragon_runtime::coded_block::CodedLinear;
use twindragon_runtime::safetensors::SafetensorsReader;

fn compare_matrix(label: &str, w_f32: &[f32], rows: usize, cols: usize, threads: usize) {
    let w_f64: Vec<f64> = w_f32.iter().map(|&v| v as f64).collect();
    let chunks = cols / 4;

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
    let x_i8: Vec<i8> = x_f32
        .iter()
        .map(|&v| (v * 64.0).clamp(-127.0, 127.0) as i8)
        .collect();

    let mut y_ref = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        let row = &w_f64[r * cols..(r + 1) * cols];
        for c in 0..cols {
            acc += row[c] * x_f64[c];
        }
        y_ref[r] = acc;
    }
    let eval_y = |y: &[f64]| -> (f64, f64) {
        let mut sig = 0.0f64;
        let mut err = 0.0f64;
        let mut dot = 0.0f64;
        let mut nc = 0.0f64;
        for r in 0..rows {
            let yr = y_ref[r];
            let yc = y[r];
            sig += yr * yr;
            err += (yr - yc) * (yr - yc);
            dot += yr * yc;
            nc += yc * yc;
        }
        (
            10.0 * (sig / err.max(1e-30)).log10(),
            dot / (sig.sqrt() * nc.sqrt() + 1e-30),
        )
    };

    let iters = 60usize;
    println!("\n=========================================================================================================");
    println!("  {label} [{rows} x {cols}] ({:.2}M weights | Apple M3 Max {threads}T)", (rows * cols) as f64 / 1e6);
    println!("=========================================================================================================");
    println!(
        "{:<24} | {:>5} | {:>7} | {:>7} | {:>7} | {:>13} | {:>13}",
        "Profile", "bpw", "W-SQNR", "Y-SQNR", "Y-cos", "0-mul NEON", "sdot NEON"
    );
    println!("{:-<105}", "");

    // 1. Existing Twindragon H-Twist profiles (G128 + RHT64 — Twindragon's production recipe!)
    for k_bits in [2u8, 3u8, 4u8] {
        let cfg = HTwistPtqConfig {
            k_bits,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRhtPeriodic64 {
                mask: TD_RHT64_SIGN_MASK,
            },
            use_ldlq: false,
            hessian_damp: 0.01,
        };
        let layer = quantize_matrix_htwist_par(&w_f64, rows, cols, None, &cfg, threads);
        let w_hat = layer.dequantize_dense();
        let mut w_sig = 0.0f64;
        let mut w_err = 0.0f64;
        for (&a, &b) in w_f64.iter().zip(w_hat.iter()) {
            w_sig += a * a;
            let d = a - b;
            w_err += d * d;
        }
        let w_sqnr_db = 10.0 * (w_sig / w_err.max(1e-30)).log10();
        let g_0mul = HTwistGroupedMatrix::from_parts(
            &layer.symbols,
            rows,
            chunks,
            k_bits,
            layer.group_chunks,
            &layer.group_scales,
            layer.in_signs.clone(),
            64,
        );
        let g_dot = HTwistGroupedDotMatrix::from_parts(
            &layer.symbols,
            rows,
            chunks,
            k_bits,
            layer.group_chunks,
            &layer.group_scales,
            layer.in_signs.clone(),
            64,
        );

        let mut out_0mul = vec![0.0f32; rows];
        let mut out_dot = vec![0.0f32; rows];
        matvec_htwist_grouped_par(&g_0mul, &x_f32, &mut out_0mul, 63, threads);
        let t0 = Instant::now();
        for _ in 0..iters {
            matvec_htwist_grouped_par(&g_0mul, &x_f32, &mut out_0mul, 63, threads);
        }
        let gm_0mul = ((rows * cols) as f64) / ((t0.elapsed().as_secs_f64() / iters as f64) * 1e9);

        matvec_htwist_dot_grouped_par(&g_dot, &x_f32, &mut out_dot, 127, threads);
        let t1 = Instant::now();
        for _ in 0..iters {
            matvec_htwist_dot_grouped_par(&g_dot, &x_f32, &mut out_dot, 127, threads);
        }
        let gm_dot = ((rows * cols) as f64) / ((t1.elapsed().as_secs_f64() / iters as f64) * 1e9);

        let yf64: Vec<f64> = out_dot.iter().map(|&v| v as f64).collect();
        let (y_sqnr, y_cos) = eval_y(&yf64);
        println!(
            "{:<24} | {:>5.2} | {:>5.2}dB | {:>5.2}dB | {:>7.5} | {:>7.1} GM/s | {:>7.1} GM/s",
            format!("H{k_bits}-Twist (G128+RHT64)"),
            g_dot.bits_per_weight(),
            w_sqnr_db,
            y_sqnr,
            y_cos,
            gm_0mul,
            gm_dot
        );
    }

    println!("{:-<105}", "");

    // 2. Imported Feldspar Fspec3 profiles (both RowFloat [end-to-end 0-float CodedLinear] AND G128+RHT64!)
    for &profile in &Fspec3Profile::GLUED_INT8_LADDER {
        // 2a. RowFloat (exact Dy scale — works with 100% end-to-end 0-float CodedPermuteMatrix!)
        let cfg_rf = Fspec3PtqConfig {
            profile,
            scale_mode: ScaleMode::RowFloat,
            incoherence: IncoherenceMode::None,
            use_ldlq: false,
            hessian_damp: 0.01,
            scale_iters: 2,
        };
        let (layer_rf, m_rf) =
            quantize_matrix_fspec3_par(&w_f64, rows, cols, None, &cfg_rf, threads);
        let terms_k = match profile.tail_len() {
            0 => 2,
            1 | 2 | 3 => 3,
            _ => 4,
        };
        let (em_k, base_k) = dy_slice_to_terms(
            &x_dy,
            EmitRule {
                max_terms: terms_k,
                window: 16,
            },
        );
        let row_scale: Vec<Dy> = layer_rf.group_scales.iter().map(|&sc| Dy::from_f64(sc)).collect();
        let clin = CodedLinear::from_symbols(
            &layer_rf.symbols,
            rows,
            chunks,
            profile.tail_len(),
            row_scale,
        );
        let y_coded = clin.forward_terms_par(&em_k.terms, base_k + em_k.exponent, threads);
        let yf64: Vec<f64> = y_coded.iter().map(|d| d.to_f64()).collect();
        let (y_sqnr, y_cos) = eval_y(&yf64);

        let cpm = CodedPermuteMatrix::from_symbols(&layer_rf.symbols, rows, chunks, profile.tail_len());
        let (em1, _) = dy_slice_to_terms(&x_dy, EmitRule { max_terms: 1, window: 16 });
        let mut acc = vec![0i64; rows];
        cpm.gemv_terms_par(&em1.terms, &mut acc, threads).unwrap();
        let t0 = Instant::now();
        for _ in 0..iters {
            cpm.gemv_terms_par(&em1.terms, &mut acc, threads).unwrap();
        }
        let gm_vqtbl_1t = ((rows * cols) as f64) / ((t0.elapsed().as_secs_f64() / iters as f64) * 1e9);

        let t0k = Instant::now();
        for _ in 0..iters {
            cpm.gemv_terms_par(&em_k.terms, &mut acc, threads).unwrap();
        }
        let gm_vqtbl_kt = ((rows * cols) as f64) / ((t0k.elapsed().as_secs_f64() / iters as f64) * 1e9);

        let sdot_mat =
            Fspec3PackedMatrix::from_symbols(&layer_rf.symbols, rows, chunks, Some(profile));
        let mut y_sd = vec![0i64; rows];
        matvec_fspec3_q8_par(&sdot_mat, &x_i8, &mut y_sd, threads);
        let t1 = Instant::now();
        for _ in 0..iters {
            matvec_fspec3_q8_par(&sdot_mat, &x_i8, &mut y_sd, threads);
        }
        let gm_sdot = ((rows * cols) as f64) / ((t1.elapsed().as_secs_f64() / iters as f64) * 1e9);

        println!(
            "{:<24} | {:>5.2} | {:>5.2}dB | {:>5.2}dB | {:>7.5} | {:>5.0}/{:>3.0} GM/s | {:>7.1} GM/s",
            format!("{} (Row, {}t)", profile.name(), terms_k),
            m_rf.bits_per_weight,
            m_rf.weight_sqnr_db,
            y_sqnr,
            y_cos,
            gm_vqtbl_1t,
            gm_vqtbl_kt,
            gm_sdot
        );

        // 2b. Same Fspec3 profile with Twindragon's G128 + RHT64 recipe for exact apples-to-apples W-SQNR!
        if cols % 128 == 0 {
            let cfg_g = Fspec3PtqConfig {
                profile,
                scale_mode: ScaleMode::GroupFloat { group_size: 128 },
                incoherence: IncoherenceMode::RightRhtPeriodic64 {
                    mask: TD_RHT64_SIGN_MASK,
                },
                use_ldlq: false,
                hessian_damp: 0.01,
                scale_iters: 2,
            };
            let (_, m_g) = quantize_matrix_fspec3_par(&w_f64, rows, cols, None, &cfg_g, threads);
            println!(
                "{:<24} | {:>5.2} | {:>5.2}dB | {:>7} | {:>7} | {:>13} | {:>13}",
                format!("{} (G128+RHT64)", profile.name()),
                m_g.bits_per_weight,
                m_g.weight_sqnr_db,
                "—",
                "—",
                "(same kernel)",
                "(same kernel)"
            );
        }
    }
    println!("  (Note: Fspec3 0-mul NEON column shows '1-term / k-term' GMAC/s; k = 2 for C0, 3 for C1g..C3g, 4 for C4g-I8)");
}

fn main() -> Result<(), String> {
    let threads = 10usize;
    let inkling_dir = Path::new("models/thinkingmachines/Inkling-2-Mini");
    if inkling_dir.exists() {
        let st = SafetensorsReader::open_dir(inkling_dir)?;
        let name = "model.llm.layers.0.attn.wq_du.weight";
        let sh = st.shape(name).unwrap();
        let w = st.read_f32(name)?;
        compare_matrix("Inkling-2-Mini L0.attn.wq_du", &w, sh[0], sh[1], threads);
    }
    let qwen4_dir = Path::new("models/Qwen/Qwen4-35B-A3B");
    if qwen4_dir.exists() {
        let st = SafetensorsReader::open_dir(qwen4_dir)?;
        let name = "model.language_model.layers.3.self_attn.q_proj.weight";
        let sh = st.shape(name).unwrap();
        let w = st.read_f32(name)?;
        compare_matrix("Qwen4-35B-A3B L3.self_attn.q_proj", &w, sh[0], sh[1], threads);
    }
    Ok(())
}

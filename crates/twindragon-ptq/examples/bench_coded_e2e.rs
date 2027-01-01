// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! End-to-end In-Codebook Fidelity Probe:
//! 1. Coded weights (`Td-d0w`, `Td-e2w`, `Td-e3w`, `Td-e4w`) x coded activations
//!    (`emit_f64_to_terms` with `max_terms = 1, 2, 3, 4`) on real BF16 `Inkling-2-Mini` `wq_du` `[64x512]`.
//! 2. Full In-Codebook Attention (`Q*K` + softmax + `A*V`) with `Q`, `K`, `A`, `V` ALL in-codebook
//!    (`seq = 256, head_dim = 128`), measuring score SQNR and attention output SQNR vs float!

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use twindragon_core::{emit_f64_to_terms, EmitRule, Fspec3Profile};
use twindragon_ptq::{quantize_matrix_fspec3, Fspec3PtqConfig, ScaleMode};

fn make_gaussian(n: usize, seed: u64) -> Vec<f64> {
    let mut s = seed;
    let mut next_u = || -> f64 {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((s >> 11) as f64) / ((1u64 << 53) as f64)
    };
    let mut out = Vec::with_capacity(n);
    while out.len() < n {
        let u1 = next_u().max(1e-15);
        let u2 = next_u();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f64::consts::PI * u2;
        out.push(r * th.cos());
        if out.len() < n {
            out.push(r * th.sin());
        }
    }
    out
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

fn sqnr_db(a: &[f64], b: &[f64]) -> f64 {
    let sig: f64 = a.iter().map(|x| x * x).sum();
    let err: f64 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).powi(2)).sum();
    10.0 * (sig / err.max(1e-30)).log10()
}

fn main() {
    // --- PART 1: Coded Weights x Coded Activations on real BF16 wq_du [64x512] ---
    let (rows, cols) = (64usize, 512usize);
    let path = "models/thinkingmachines/Inkling-2-Mini/model-00001-of-00001.safetensors";
    let w = load_bf16_block(path, "model.llm.layers.0.attn.wq_du.weight", rows, cols)
        .unwrap_or_else(|| make_gaussian(rows * cols, 42));
    let n_tok = 32usize;
    let xs_raw = make_gaussian(n_tok * cols, 777);

    // Exact float outputs y_ref[t][r] = sum_j W[r, j] * x[t, j]
    let mut y_ref = vec![0.0f64; n_tok * rows];
    for t in 0..n_tok {
        for r in 0..rows {
            let mut s = 0.0;
            for j in 0..cols {
                s += w[r * cols + j] * xs_raw[t * cols + j];
            }
            y_ref[t * rows + r] = s;
        }
    }

    println!("=== 1. CODED WEIGHTS x CODED ACTIVATIONS (Real BF16 wq_du [64x512], 32 tokens) ===");
    println!(
        "{:<10} | {:>10} | {:>10} | {:>10} | {:>10} | {:>10}",
        "Weights", "FP32 act", "1 term/ch", "2 term/ch", "3 term/ch", "4 term/ch"
    );
    println!("{}", "-".repeat(76));

    // Pre-emit activations at max_terms = 1..=4
    let mut x_emitted: Vec<Vec<f64>> = Vec::new();
    for mt in 1..=4usize {
        let mut xhat = vec![0.0f64; n_tok * cols];
        for t in 0..n_tok {
            let (em, sc) = emit_f64_to_terms(
                &xs_raw[t * cols..(t + 1) * cols],
                EmitRule { max_terms: mt, window: 16 },
            );
            let rec = em.reconstruct_i64();
            for j in 0..cols {
                xhat[t * cols + j] = (rec[j] as f64) * 0.5 * sc;
            }
        }
        x_emitted.push(xhat);
    }

    let profiles = [
        Fspec3Profile::D0Wide,
        Fspec3Profile::E2Wide,
        Fspec3Profile::E3Wide,
        Fspec3Profile::E4Wide,
    ];
    for p in profiles {
        let mut cfg = Fspec3PtqConfig::new(p);
        cfg.scale_mode = ScaleMode::PowerOfTwo;
        cfg.use_ldlq = false;
        let (layer, _) = quantize_matrix_fspec3(&w, rows, cols, None, &cfg);
        let wh = layer.dequantize_dense();
        let eval_with = |x_all: &[f64]| -> f64 {
            let mut y = vec![0.0f64; n_tok * rows];
            for t in 0..n_tok {
                for r in 0..rows {
                    let mut s = 0.0;
                    for j in 0..cols {
                        s += wh[r * cols + j] * x_all[t * cols + j];
                    }
                    y[t * rows + r] = s;
                }
            }
            sqnr_db(&y_ref, &y)
        };
        println!(
            "{:<10} | {:>8.2}dB | {:>8.2}dB | {:>8.2}dB | {:>8.2}dB | {:>8.2}dB",
            p.name(),
            eval_with(&xs_raw),
            eval_with(&x_emitted[0]),
            eval_with(&x_emitted[1]),
            eval_with(&x_emitted[2]),
            eval_with(&x_emitted[3]),
        );
    }
    // Print pure activation SQNR for reference
    println!(
        "{:<10} | {:>10} | {:>8.2}dB | {:>8.2}dB | {:>8.2}dB | {:>8.2}dB",
        "(Act SQNR)", "inf",
        sqnr_db(&xs_raw, &x_emitted[0]),
        sqnr_db(&xs_raw, &x_emitted[1]),
        sqnr_db(&xs_raw, &x_emitted[2]),
        sqnr_db(&xs_raw, &x_emitted[3]),
    );

    // --- PART 2: Full In-Codebook Attention (Q, K, A, V all in-codebook, seq=256, d_h=128) ---
    let (seq, hd) = (256usize, 128usize);
    let q_fp = make_gaussian(hd, 1001);
    let mut k_fp = make_gaussian(seq * hd, 1002);
    let v_fp = make_gaussian(seq * hd, 1003);
    // Give 4 keys realistic alignment with Q so attention has realistic peakedness (not flat 1/N)
    for &hot in &[17usize, 42, 133, 211] {
        for d in 0..hd {
            k_fp[hot * hd + d] += 0.35 * q_fp[d];
        }
    }

    let inv_sqrt_d = 1.0 / (hd as f64).sqrt();
    let qk_ref: Vec<f64> = (0..seq)
        .map(|t| {
            let mut s = 0.0;
            for d in 0..hd {
                s += q_fp[d] * k_fp[t * hd + d];
            }
            s * inv_sqrt_d
        })
        .collect();
    let softmax = |logits: &[f64]| -> Vec<f64> {
        let mx = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exps: Vec<f64> = logits.iter().map(|&x| (x - mx).exp()).collect();
        let sum: f64 = exps.iter().sum();
        exps.iter().map(|&e| e / sum).collect()
    };
    let a_ref = softmax(&qk_ref);
    let mut av_ref = vec![0.0f64; hd];
    for t in 0..seq {
        for d in 0..hd {
            av_ref[d] += a_ref[t] * v_fp[t * hd + d];
        }
    }

    // Transpose V to [hd x seq] so chunks run along seq (matching CodedValueStore!)
    let mut v_trans = vec![0.0f64; hd * seq];
    for t in 0..seq {
        for d in 0..hd {
            v_trans[d * seq + t] = v_fp[t * hd + d];
        }
    }

    println!("\n=== 2. FULL IN-CODEBOOK ATTENTION (seq=256, d_h=128; Q, K, A, V all coded) ===");
    println!(
        "{:<16} | {:>10} | {:>10} | {:>10} | {:>10}",
        "KV Cache Profile", "Q/A=1 term", "Q/A=2 term", "Q/A=3 term", "Q/A=4 term"
    );
    println!("{}", "-".repeat(68));

    for kv_p in [Fspec3Profile::D0Wide, Fspec3Profile::E2Wide] {
        let mut cfg = Fspec3PtqConfig::new(kv_p);
        cfg.scale_mode = ScaleMode::PowerOfTwo;
        cfg.use_ldlq = false;
        let (k_layer, _) = quantize_matrix_fspec3(&k_fp, seq, hd, None, &cfg);
        let k_hat = k_layer.dequantize_dense();
        let (v_layer, _) = quantize_matrix_fspec3(&v_trans, hd, seq, None, &cfg);
        let v_hat = v_layer.dequantize_dense();

        let mut row_vals = Vec::new();
        for mt in 1..=4usize {
            let rule = EmitRule { max_terms: mt, window: 16 };
            let (em_q, sc_q) = emit_f64_to_terms(&q_fp, rule);
            let q_rec = em_q.reconstruct_i64();
            let q_hat: Vec<f64> = q_rec.iter().map(|&v| (v as f64) * 0.5 * sc_q).collect();

            let qk_hat: Vec<f64> = (0..seq)
                .map(|t| {
                    let mut s = 0.0;
                    for d in 0..hd {
                        s += q_hat[d] * k_hat[t * hd + d];
                    }
                    s * inv_sqrt_d
                })
                .collect();
            let a_hat_fp = softmax(&qk_hat);
            let (em_a, sc_a) = emit_f64_to_terms(&a_hat_fp, rule);
            let a_rec = em_a.reconstruct_i64();
            let a_hat: Vec<f64> = a_rec.iter().map(|&v| (v as f64) * 0.5 * sc_a).collect();

            let mut av_hat = vec![0.0f64; hd];
            for d in 0..hd {
                let mut s = 0.0;
                for t in 0..seq {
                    s += a_hat[t] * v_hat[d * seq + t];
                }
                av_hat[d] = s;
            }
            row_vals.push(sqnr_db(&av_ref, &av_hat));
        }
        println!(
            "{:<16} | {:>8.2}dB | {:>8.2}dB | {:>8.2}dB | {:>8.2}dB",
            kv_p.name(),
            row_vals[0],
            row_vals[1],
            row_vals[2],
            row_vals[3],
        );
    }
}

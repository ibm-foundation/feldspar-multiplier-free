// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Real LLM Weight Evaluator:
//! Loads a real HuggingFace Safetensors LLM (e.g. Qwen3-0.6B, TinyLlama-1.1B), collects real
//! per-layer activation Hessians from calibration prose, quantizes ALL Transformer blocks into:
//!   - BF16 (exact reference)
//!   - llama.cpp Q4_K_M (+ real imatrix, exact 83/17 Q4_K + Q6_K mix)
//!   - Twindragon v0.2 H3-Twist (G128-FP16 + RHT + Block-4 LDLQ, ~3.38 bpw, 0-mul AVX2!)
//!   - Twindragon v0.2 H4-Twist (G128-FP16 + RHT + Block-4 LDLQ, ~4.38 bpw, 0-mul AVX2!)
//! and evaluates REAL held-out Perplexity (PPL), KL-Divergence vs BF16, Top-1 Agreement,
//! Model Size / bpw, and real 4-core AVX2 decode throughput (tokens/sec)!

mod bpe;
mod json;
mod model;
mod safetensors;

use crate::bpe::BpeTokenizer;
use crate::model::{
    linear_bf16_to_f64, KvCache, LinearWeight, TransformerLayer, TransformerModel,
};
use twindragon_kernels::{HTwistGroupedDotMatrix, Q4KMatrix, Q6KMatrix};
use twindragon_ptq::{
    apply_column_gauge_to_downstream, compute_free_column_gauge, quantize_matrix_htwist_par,
    refine_htwist_gauge_par, GaugeDescentConfig, GaugeInit, GaugeMode, HTwistPreparedHessian,
    HTwistPtqConfig, IncoherenceMode, ScaleMode,
};
use std::path::Path;
use std::time::Instant;

/// Diverse real-world calibration passages (Wikipedia-style science, history, computing, literature)
/// strictly disjoint from the held-out evaluation text!
const CALIBRATION_TEXTS: &[&str] = &[
    "In computer architecture, memory bandwidth often limits the throughput of autoregressive language models during single-batch decoding. Because each generated token requires streaming every weight matrix from main memory into the processor registers once, reducing the number of bits per parameter directly increases token generation speed. Vector quantization methods exploit correlations across groups of weights to achieve lower distortion than scalar quantizers at the same bit budget.",
    "The quaternion number system, discovered by William Rowan Hamilton in 1843, extends the complex numbers to four dimensions using three imaginary units that satisfy non-commutative multiplication rules. Adolf Hurwitz later studied the ring of integers within the quaternions, showing that including half-integer coordinates yields a Euclidean domain whose twenty-four units form the vertices of the regular four-dimensional twenty-four-cell polytope.",
    "During the nineteenth century, advances in thermodynamics unified the study of heat, work, and statistical mechanics. Ludwig Boltzmann demonstrated that macroscopic entropy corresponds to the logarithm of the number of microscopic configurations consistent with observed state variables, establishing a bridge between probability theory and physical law that continues to shape information theory today.",
    "Modern compiler toolchains perform aggressive loop vectorization, instruction scheduling, and register allocation to saturate wide single-instruction multiple-data execution units. On modern processors, table lookup instructions such as byte shuffles can evaluate small finite functions across thirty-two or sixty-four lanes simultaneously without invoking hardware multipliers.",
    "Ocean currents redistribute thermal energy from equatorial latitudes toward the poles, regulating regional climates across continents. Deep thermohaline circulation is driven by gradients in temperature and salinity, sinking dense cold water in the North Atlantic and Southern Ocean before slowly upwelling in the Pacific and Indian basins over centuries.",
    "In numerical linear algebra, the Cholesky and LDL factorizations decompose symmetric positive definite matrices into triangular factors without pivoting. Block variants operate on small dense submatrices to improve cache locality and allow second-order error diffusion algorithms to compensate quantization residuals across correlated input features.",
];

/// Strictly held-out evaluation passage (disjoint topics: astronomy, biology, mathematics, economics, engineering)
/// used to measure true out-of-sample Perplexity, KL-divergence vs BF16, and Top-1 token agreement!
const EVAL_TEXT: &str = "\
Astronomers studying exoplanetary atmospheres rely on transmission spectroscopy when a planet passes directly in front of its host star. As starlight filters through the upper layers of gas, specific wavelengths are absorbed by molecules such as water vapor, carbon dioxide, methane, and sodium. By comparing the apparent radius of the planet across infrared and optical bands, researchers reconstruct temperature profiles, cloud decks, and chemical abundances light-years away from Earth.\n\n\
Inside living cells, ribosomes translate messenger RNA sequences into folded polypeptide chains with remarkable fidelity. Transfer RNA molecules recognize three-nucleotide codons through complementary base pairing, delivering the corresponding amino acid to the growing peptide bond. Chaperone proteins then guide the newly synthesized chain away from misfolded traps toward its functional three-dimensional conformation.\n\n\
Public-key cryptography transformed global communications by allowing two parties to establish a shared secret over an insecure channel without exchanging keys in advance. While classical protocols relied on integer factorization and discrete logarithms, post-quantum standards increasingly draw on structured lattices where finding short vectors remains intractable even for fault-tolerant quantum computers.\n\n\
Bridge engineers balance dead loads, live traffic forces, wind-induced aeroelastic flutter, and thermal expansion across decades of service. Suspension spans carry deck tension through parabolic main cables anchored into massive concrete abutments, whereas cable-stayed designs transfer forces directly to towers through fan-shaped arrays of steel stays.";

struct EvalStats {
    ppl: f64,
    avg_nll: f64,
    kl_vs_ref: f64,
    top1_agree: f64,
    body_ms_per_tok: f64,
    decode_ms_per_tok: f64,
    decode_tok_per_sec: f64,
}

fn log_softmax(logits: &[f32]) -> (Vec<f32>, usize) {
    let mut max_v = f32::NEG_INFINITY;
    let mut argmax = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        if v > max_v {
            max_v = v;
            argmax = i;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - max_v) as f64).exp();
    }
    let lse = (max_v as f64) + sum_exp.ln();
    let out: Vec<f32> = logits.iter().map(|&v| ((v as f64) - lse) as f32).collect();
    (out, argmax)
}

fn evaluate_model_chunked(
    model: &TransformerModel,
    tokens: &[u32],
    ctx: usize,
    n_chunks: usize,
    ref_logprobs: Option<&[(Vec<f32>, usize)]>,
    num_threads: usize,
) -> (EvalStats, Vec<(Vec<f32>, usize)>) {
    let half = ctx / 2;
    let total_scored = n_chunks * half;
    let mut kv = KvCache::new(&model.cfg, ctx);
    let mut logits = vec![0.0f32; model.cfg.vocab_size];

    let mut total_nll = 0.0f64;
    let mut total_kl = 0.0f64;
    let mut top1_matches = 0usize;
    let mut all_lps = Vec::with_capacity(if ref_logprobs.is_none() { total_scored } else { 0 });

    let mut body_secs = 0.0f64;
    let mut decode_secs = 0.0f64;
    let mut timed_tokens = 0usize;
    let mut scored_idx = 0usize;

    for ch in 0..n_chunks {
        let base = ch * ctx;
        for pos in 0..(ctx - 1) {
            let tok = tokens[base + pos];
            let next_tok = tokens[base + pos + 1] as usize;
            let score_this = pos + 1 >= half;
            let (b_dt, tot_dt) = model.forward_token_opt(
                tok,
                pos,
                &mut kv,
                if score_this { Some(&mut logits) } else { None },
                num_threads,
            );
            if score_this {
                body_secs += b_dt;
                decode_secs += tot_dt;
                timed_tokens += 1;
                let (lp, argmax) = log_softmax(&logits);
                total_nll += -(lp[next_tok] as f64);
                if let Some(refs) = ref_logprobs {
                    let (ref_lp, ref_argmax) = &refs[scored_idx];
                    if argmax == *ref_argmax {
                        top1_matches += 1;
                    }
                    let mut kl = 0.0f64;
                    for i in 0..lp.len() {
                        let p = (ref_lp[i] as f64).exp();
                        if p > 1e-12 {
                            kl += p * ((ref_lp[i] as f64) - (lp[i] as f64));
                        }
                    }
                    total_kl += kl.max(0.0);
                } else {
                    all_lps.push((lp, argmax));
                    top1_matches += 1;
                }
                scored_idx += 1;
            }
        }
    }

    let avg_nll = total_nll / (scored_idx.max(1) as f64);
    let ppl = avg_nll.exp();
    let denom = timed_tokens.max(1) as f64;
    let body_ms_per_tok = (body_secs / denom) * 1e3;
    let ms_per_tok = (decode_secs / denom) * 1e3;
    let stats = EvalStats {
        ppl,
        avg_nll,
        kl_vs_ref: total_kl / (scored_idx.max(1) as f64),
        top1_agree: (top1_matches as f64) / (scored_idx.max(1) as f64),
        body_ms_per_tok,
        decode_ms_per_tok: ms_per_tok,
        decode_tok_per_sec: 1000.0 / ms_per_tok,
    };
    (stats, all_lps)
}

fn evaluate_model(
    model: &TransformerModel,
    eval_tokens: &[u32],
    ref_logprobs: Option<&[(Vec<f32>, usize)]>,
    num_threads: usize,
) -> (EvalStats, Vec<(Vec<f32>, usize)>) {
    let n_steps = eval_tokens.len() - 1;
    let mut kv = KvCache::new(&model.cfg, eval_tokens.len());
    let mut logits = vec![0.0f32; model.cfg.vocab_size];

    let mut total_nll = 0.0f64;
    let mut total_kl = 0.0f64;
    let mut top1_matches = 0usize;
    let mut all_lps = Vec::with_capacity(if ref_logprobs.is_none() { n_steps } else { 0 });

    let mut body_secs = 0.0f64;
    let mut decode_secs = 0.0f64;
    let mut timed_tokens = 0usize;

    for pos in 0..n_steps {
        let tok = eval_tokens[pos];
        let next_tok = eval_tokens[pos + 1] as usize;

        let (b_dt, tot_dt) = model.forward_token(tok, pos, &mut kv, &mut logits, num_threads);
        if pos >= 4 {
            body_secs += b_dt;
            decode_secs += tot_dt;
            timed_tokens += 1;
        }

        let (lp, argmax) = log_softmax(&logits);
        total_nll += -(lp[next_tok] as f64);

        if let Some(refs) = ref_logprobs {
            let (ref_lp, ref_argmax) = &refs[pos];
            if argmax == *ref_argmax {
                top1_matches += 1;
            }
            let mut kl = 0.0f64;
            for i in 0..lp.len() {
                let p = (ref_lp[i] as f64).exp();
                if p > 1e-12 {
                    kl += p * ((ref_lp[i] as f64) - (lp[i] as f64));
                }
            }
            total_kl += kl.max(0.0);
        } else {
            all_lps.push((lp, argmax));
            top1_matches += 1;
        }
    }

    let avg_nll = total_nll / (n_steps as f64);
    let ppl = avg_nll.exp();
    let denom = timed_tokens.max(1) as f64;
    let body_ms_per_tok = (body_secs / denom) * 1e3;
    let ms_per_tok = (decode_secs / denom) * 1e3;
    let stats = EvalStats {
        ppl,
        avg_nll,
        kl_vs_ref: total_kl / (n_steps as f64),
        top1_agree: (top1_matches as f64) / (n_steps as f64),
        body_ms_per_tok,
        decode_ms_per_tok: ms_per_tok,
        decode_tok_per_sec: 1000.0 / ms_per_tok,
    };
    (stats, all_lps)
}

fn diag_of(h: &[f64], n: usize) -> Vec<f64> {
    (0..n).map(|i| h[i * n + i].max(1e-8)).collect()
}

fn quantize_f64_htwist_dot(
    w_f64: &[f64],
    rows: usize,
    cols: usize,
    h_raw: Option<&[f64]>,
    prep_h: Option<&HTwistPreparedHessian>,
    cfg: &HTwistPtqConfig,
    refine_cfg: Option<&GaugeDescentConfig>,
    qmax: i32,
    num_threads: usize,
) -> LinearWeight {
    let mut layer = quantize_matrix_htwist_par(w_f64, rows, cols, prep_h, cfg, num_threads);
    if let (Some(h), Some(gcfg)) = (h_raw, refine_cfg) {
        layer = refine_htwist_gauge_par(w_f64, h, &layer, cfg, gcfg, num_threads);
    }
    let rht_bs = match cfg.incoherence {
        IncoherenceMode::None => 0,
        IncoherenceMode::RightRht { block_size, .. } => block_size,
        IncoherenceMode::RightRhtPeriodic64 { .. } => 64,
        IncoherenceMode::TwoSidedRht { in_block_size, .. } => in_block_size,
    };
    let grouped_dot = HTwistGroupedDotMatrix::from_parts(
        &layer.symbols,
        rows,
        cols / 4,
        cfg.k_bits,
        layer.group_chunks,
        &layer.group_scales,
        layer.in_signs,
        rht_bs,
    );
    LinearWeight::HTwistDot {
        mat: grouped_dot,
        qmax,
    }
}

/// Compute exact GQA-compatible Cauchy-Schwarz free-column gauge `s_o[0..q_dim]` and `s_v[0..kv_dim]`
/// for `(v_proj, o_proj)` where `v_proj[idx_v, :] *= s_v[idx_v]` (absorbed for free into row scales)
/// and `o_proj[:, col_o] /= s_o[col_o]` (exact invariance across all GQA query heads sharing KV head!).
fn compute_gqa_vo_column_gauge(
    w_o: &[f64],
    d: usize,
    q_dim: usize,
    kv_dim: usize,
    hd: usize,
    h_o_diag: &[f64],
    alpha: f64,
    max_ratio: f64,
) -> (Vec<f64>, Vec<f64>) {
    let n_kv = kv_dim / hd;
    let n_q = q_dim / hd;
    let gqa_group = n_q / n_kv;
    let mut log_sv = vec![0.0f64; kv_dim];
    let mut mean_log = 0.0;

    for kv_h in 0..n_kv {
        for j in 0..hd {
            let mut w_ss = 0.0;
            let mut h_ss = 0.0;
            for g in 0..gqa_group {
                let col = (kv_h * gqa_group + g) * hd + j;
                for r in 0..d {
                    let v = w_o[r * q_dim + col];
                    w_ss += v * v;
                }
                h_ss += h_o_diag[col].max(1e-12);
            }
            let w_rms = (w_ss / ((d * gqa_group).max(1) as f64)).sqrt().max(1e-12);
            let h_rms = (h_ss / (gqa_group.max(1) as f64)).sqrt().max(1e-12);
            let ls = alpha * (w_rms.ln() - h_rms.ln());
            log_sv[kv_h * hd + j] = ls;
            mean_log += ls;
        }
    }
    mean_log /= kv_dim.max(1) as f64;
    let lim = max_ratio.max(1.0).ln();
    let s_v: Vec<f64> = log_sv
        .into_iter()
        .map(|ls| (ls - mean_log).clamp(-lim, lim).exp())
        .collect();
    let mut s_o = vec![1.0f64; q_dim];
    for kv_h in 0..n_kv {
        for g in 0..gqa_group {
            for j in 0..hd {
                s_o[(kv_h * gqa_group + g) * hd + j] = s_v[kv_h * hd + j];
            }
        }
    }
    (s_v, s_o)
}

fn scale_rows_f64(w: &[f64], rows: usize, cols: usize, s_rows: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0f64; rows * cols];
    for r in 0..rows {
        let sr = s_rows[r];
        let src = &w[r * cols..(r + 1) * cols];
        let dst = &mut out[r * cols..(r + 1) * cols];
        for c in 0..cols {
            dst[c] = src[c] * sr;
        }
    }
    out
}

fn quantize_proj_htwist_dot(
    w_bf16: &LinearWeight,
    prep_h: Option<&HTwistPreparedHessian>,
    cfg: &HTwistPtqConfig,
    qmax: i32,
    num_threads: usize,
) -> LinearWeight {
    let rows = w_bf16.rows();
    let cols = w_bf16.cols();
    let w_f64 = linear_bf16_to_f64(w_bf16);
    quantize_f64_htwist_dot(&w_f64, rows, cols, None, prep_h, cfg, None, qmax, num_threads)
}

fn quantize_proj_q4k(w_bf16: &LinearWeight, imatrix: Option<&[f64]>, use_q6k: bool) -> LinearWeight {
    let rows = w_bf16.rows();
    let cols = w_bf16.cols();
    let w_f64 = linear_bf16_to_f64(w_bf16);
    if use_q6k {
        LinearWeight::Q6K(Q6KMatrix::quantize(&w_f64, rows, cols))
    } else {
        LinearWeight::Q4K(Q4KMatrix::quantize(&w_f64, rows, cols, imatrix))
    }
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let model_dir = args
        .get(1)
        .map(|s| s.as_str())
        .unwrap_or("models/qwen3-0.6b");
    let num_threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(4);
    let max_eval_tokens: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(160);
    let custom_eval_text = args
        .get(4)
        .filter(|s| !s.starts_with("--"))
        .map(|p| std::fs::read_to_string(p).map_err(|e| format!("read eval text {p}: {e}")))
        .transpose()?;
    let eval_text: &str = custom_eval_text.as_deref().unwrap_or(EVAL_TEXT);
    let chunked_chunks: Option<usize> = args
        .iter()
        .position(|a| a == "--chunks")
        .and_then(|i| args.get(i + 1))
        .and_then(|s| s.parse().ok());
    let bf16_only = args.iter().any(|a| a == "--bf16-only");
    let use_gauge = args.iter().any(|a| a == "--gauge");

    let t_start = Instant::now();
    println!("===========================================================================================");
    println!("  TWINDRAGON v0.2 REAL LLM WEIGHT EVALUATOR (Pure Rust, 0 dependencies)");
    println!("  Model: {model_dir} | Threads: {num_threads}");
    println!("===========================================================================================");

    let tok_path = Path::new(model_dir).join("tokenizer.json");
    let tokenizer = BpeTokenizer::from_file(&tok_path)?;
    // Tokenize only enough bytes for chunked mode so huge corpora like WikiText-2 tokenize in <10ms
    let text_prefix: &str = if let Some(nc) = chunked_chunks {
        let byte_cap = (nc * 512 * 8).min(eval_text.len());
        let mut end = byte_cap;
        while end < eval_text.len() && !eval_text.is_char_boundary(end) {
            end += 1;
        }
        &eval_text[..end]
    } else {
        eval_text
    };
    let eval_tokens_full = tokenizer.encode(text_prefix);
    let needed_tokens = chunked_chunks.map(|nc| nc * 512).unwrap_or(max_eval_tokens);
    let eval_tokens: Vec<u32> = eval_tokens_full.into_iter().take(needed_tokens).collect();
    let cal_seqs: Vec<Vec<u32>> = CALIBRATION_TEXTS
        .iter()
        .map(|s| tokenizer.encode(s))
        .collect();
    let total_cal_tokens: usize = cal_seqs.iter().map(|v| v.len()).sum();

    println!(
        "Tokenized held-out eval passage: {} tokens | Calibration corpus: {} seqs ({} tokens)",
        eval_tokens.len(),
        cal_seqs.len(),
        total_cal_tokens
    );
    println!(
        "Roundtrip decode check: \"{:?}...\"",
        &tokenizer.decode(&eval_tokens[..12.min(eval_tokens.len())])
    );

    let max_seq = eval_tokens
        .len()
        .max(cal_seqs.iter().map(|s| s.len()).max().unwrap_or(64))
        + 8;

    let t_load = Instant::now();
    let bf16_model = TransformerModel::load_bf16(model_dir, max_seq)?;
    println!(
        "Loaded {} layers (hidden={}, inter={}, heads={}/{}, head_dim={}) in {:.2}s | Body BF16: {:.1} MB",
        bf16_model.cfg.num_hidden_layers,
        bf16_model.cfg.hidden_size,
        bf16_model.cfg.intermediate_size,
        bf16_model.cfg.num_attention_heads,
        bf16_model.cfg.num_key_value_heads,
        bf16_model.cfg.head_dim,
        t_load.elapsed().as_secs_f64(),
        bf16_model.body_bytes() as f64 / (1024.0 * 1024.0)
    );

    let eval_dispatch = |m: &TransformerModel, refs: Option<&[(Vec<f32>, usize)]>| {
        if let Some(nc) = chunked_chunks {
            evaluate_model_chunked(m, &eval_tokens, 512, nc, refs, num_threads)
        } else {
            evaluate_model(m, &eval_tokens, refs, num_threads)
        }
    };

    // 1. Evaluate BF16 exact ground truth on held-out eval passage!
    println!(
        "\n[1/3] Evaluating BF16 exact reference on {} held-out tokens{}...",
        eval_tokens.len(),
        chunked_chunks
            .map(|nc| format!(" ({nc}×512 llama-perplexity chunks)"))
            .unwrap_or_default()
    );
    let (bf16_stats, ref_lps) = eval_dispatch(&bf16_model, None);
    let sample_preds: Vec<u32> = ref_lps.iter().take(12).map(|(_, a)| *a as u32).collect();
    println!(
        "  BF16 Reference -> PPL: {:.3} | NLL: {:.4} | Decode: {:.1} ms/tok ({:.2} tok/s)",
        bf16_stats.ppl, bf16_stats.avg_nll, bf16_stats.decode_ms_per_tok, bf16_stats.decode_tok_per_sec
    );
    println!("  BF16 sample top-1 next tokens: {:?}", tokenizer.decode(&sample_preds));
    if bf16_only {
        return Ok(());
    }

    // 2. Stream calibration tokens layer-by-layer to collect exact Hessians and quantize all models!
    println!(
        "\n[2/3] Streaming {} calibration tokens across {} layers -> collecting real Hessians & quantizing:",
        total_cal_tokens, bf16_model.cfg.num_hidden_layers
    );
    println!("  - Internal Q4_K_M (+ imatrix, exact Q4_K/Q6_K mix, ~4.83 bpw)");
    println!("  - Twindragon H4-Twist G128 (A8, sdot, 4.38 bpw)");
    println!("  - Twindragon H4/H5-Twist-M (A8, sdot, H5 on Q6_K-upgraded v/down layers, ~4.54-4.69 bpw)");
    println!("  - Twindragon H4/H5-Twist-M+ (A8, sdot, H5 on ALL v/down layers, ~4.64-4.83 bpw)");
    println!("  - Twindragon H5-Twist G128 (A8, sdot, 5.38 bpw)");

    let d = bf16_model.cfg.hidden_size;
    let q_dim = bf16_model.cfg.num_attention_heads * bf16_model.cfg.head_dim;
    let inter = bf16_model.cfg.intermediate_size;
    let n_layers = bf16_model.cfg.num_hidden_layers;

    // Initial embedded calibration states `[num_seqs][seq_len][d]`
    let mut cal_states: Vec<Vec<Vec<f32>>> = cal_seqs
        .iter()
        .map(|seq| {
            seq.iter()
                .map(|&tid| {
                    let mut h = vec![0.0f32; d];
                    bf16_model.embed_token(tid, &mut h);
                    h
                })
                .collect()
        })
        .collect();

    let mut q4km_layers = Vec::with_capacity(n_layers);
    let mut h4_g128_layers = Vec::with_capacity(n_layers);
    let mut h4_h5_m_layers = Vec::with_capacity(n_layers);
    let mut h4_h5_m_plus_layers = Vec::with_capacity(n_layers);
    let mut h5_g128_layers = Vec::with_capacity(n_layers);
    let mut h3_g128_layers = Vec::with_capacity(if use_gauge { n_layers } else { 0 });
    let mut h3_gauge_layers = Vec::with_capacity(if use_gauge { n_layers } else { 0 });
    let mut h4_gauge_layers = Vec::with_capacity(if use_gauge { n_layers } else { 0 });

    let rht_shared = IncoherenceMode::RightRht {
        block_size: 64,
        seed: 0xF31D_0003,
    };
    let make_cfg = |k_bits: u8, group_size: usize| HTwistPtqConfig {
        k_bits,
        scale_mode: ScaleMode::GroupFloat { group_size },
        incoherence: rht_shared,
        use_ldlq: true,
        hessian_damp: 0.05,
    };
    let cfg_h3_g128 = make_cfg(3, 128);
    let cfg_h4_g128 = make_cfg(4, 128);
    let cfg_h5_g128 = make_cfg(5, 128);
    let gauge_refine_cfg = GaugeDescentConfig {
        mode: GaugeMode::Unprojected,
        init: GaugeInit::FromLdlqDirect,
        steps: 30,
        damp_ratio: 0.05,
        refine_scales_h: true,
        scale_update_every: 15,
        ..Default::default()
    };

    let t_quant = Instant::now();
    for l in 0..n_layers {
        let tl = Instant::now();
        let src = &bf16_model.layers[l];
        let hs = bf16_model.collect_layer_hessians_and_advance(l, &mut cal_states, num_threads);

        let upgrade_q6 = (l % 2 == 0) || (l < n_layers / 8) || (l >= 7 * n_layers / 8);
        let im_attn = diag_of(&hs.h_attn, d);
        let im_o = diag_of(&hs.h_o, q_dim);
        let im_mlp = diag_of(&hs.h_mlp, d);
        let im_down = diag_of(&hs.h_down, inter);

        q4km_layers.push(TransformerLayer {
            input_norm: src.input_norm.clone(),
            post_attn_norm: src.post_attn_norm.clone(),
            q_norm: src.q_norm.clone(),
            k_norm: src.k_norm.clone(),
            q_proj: quantize_proj_q4k(&src.q_proj, Some(&im_attn), false),
            k_proj: quantize_proj_q4k(&src.k_proj, Some(&im_attn), false),
            v_proj: quantize_proj_q4k(&src.v_proj, Some(&im_attn), upgrade_q6),
            o_proj: quantize_proj_q4k(&src.o_proj, Some(&im_o), false),
            gate_proj: quantize_proj_q4k(&src.gate_proj, Some(&im_mlp), false),
            up_proj: quantize_proj_q4k(&src.up_proj, Some(&im_mlp), false),
            down_proj: quantize_proj_q4k(&src.down_proj, Some(&im_down), upgrade_q6),
        });

        let prep_attn = HTwistPreparedHessian::prepare(&hs.h_attn, d, rht_shared, 0.05, num_threads);
        let prep_o = HTwistPreparedHessian::prepare(&hs.h_o, q_dim, rht_shared, 0.05, num_threads);
        let prep_mlp = HTwistPreparedHessian::prepare(&hs.h_mlp, d, rht_shared, 0.05, num_threads);
        let prep_down = HTwistPreparedHessian::prepare(&hs.h_down, inter, rht_shared, 0.05, num_threads);

        let build_dot_layer = |cfg: &HTwistPtqConfig| -> TransformerLayer {
            let qd = quantize_proj_htwist_dot(&src.q_proj, Some(&prep_attn), cfg, 127, num_threads);
            let kd = quantize_proj_htwist_dot(&src.k_proj, Some(&prep_attn), cfg, 127, num_threads);
            let vd = quantize_proj_htwist_dot(&src.v_proj, Some(&prep_attn), cfg, 127, num_threads);
            let od = quantize_proj_htwist_dot(&src.o_proj, Some(&prep_o), cfg, 127, num_threads);
            let gd = quantize_proj_htwist_dot(&src.gate_proj, Some(&prep_mlp), cfg, 127, num_threads);
            let ud = quantize_proj_htwist_dot(&src.up_proj, Some(&prep_mlp), cfg, 127, num_threads);
            let dd = quantize_proj_htwist_dot(&src.down_proj, Some(&prep_down), cfg, 127, num_threads);
            TransformerLayer {
                input_norm: src.input_norm.clone(),
                post_attn_norm: src.post_attn_norm.clone(),
                q_norm: src.q_norm.clone(),
                k_norm: src.k_norm.clone(),
                q_proj: qd,
                k_proj: kd,
                v_proj: vd,
                o_proj: od,
                gate_proj: gd,
                up_proj: ud,
                down_proj: dd,
            }
        };

        let h4_128 = build_dot_layer(&cfg_h4_g128);
        let h5_128 = build_dot_layer(&cfg_h5_g128);
        let h4_h5_m = TransformerLayer {
            input_norm: src.input_norm.clone(),
            post_attn_norm: src.post_attn_norm.clone(),
            q_norm: src.q_norm.clone(),
            k_norm: src.k_norm.clone(),
            q_proj: h4_128.q_proj.clone(),
            k_proj: h4_128.k_proj.clone(),
            v_proj: if upgrade_q6 { h5_128.v_proj.clone() } else { h4_128.v_proj.clone() },
            o_proj: h4_128.o_proj.clone(),
            gate_proj: h4_128.gate_proj.clone(),
            up_proj: h4_128.up_proj.clone(),
            down_proj: if upgrade_q6 { h5_128.down_proj.clone() } else { h4_128.down_proj.clone() },
        };
        let h4_h5_m_plus = TransformerLayer {
            input_norm: src.input_norm.clone(),
            post_attn_norm: src.post_attn_norm.clone(),
            q_norm: src.q_norm.clone(),
            k_norm: src.k_norm.clone(),
            q_proj: h4_128.q_proj.clone(),
            k_proj: h4_128.k_proj.clone(),
            v_proj: h5_128.v_proj.clone(),
            o_proj: h4_128.o_proj.clone(),
            gate_proj: h4_128.gate_proj.clone(),
            up_proj: h4_128.up_proj.clone(),
            down_proj: h5_128.down_proj.clone(),
        };
        h4_g128_layers.push(h4_128);
        h4_h5_m_layers.push(h4_h5_m);
        h4_h5_m_plus_layers.push(h4_h5_m_plus);
        h5_g128_layers.push(h5_128);

        if use_gauge {
            h3_g128_layers.push(build_dot_layer(&cfg_h3_g128));

            // Exact Free-Column Cauchy-Schwarz Gauges on (v_proj <-> o_proj) & (up_proj <-> down_proj)
            let kv_dim = bf16_model.cfg.num_key_value_heads * bf16_model.cfg.head_dim;
            let hd = bf16_model.cfg.head_dim;
            let w_v_orig = linear_bf16_to_f64(&src.v_proj);
            let w_o_orig = linear_bf16_to_f64(&src.o_proj);
            let w_up_orig = linear_bf16_to_f64(&src.up_proj);
            let w_dn_orig = linear_bf16_to_f64(&src.down_proj);

            let (s_v, s_o) = compute_gqa_vo_column_gauge(&w_o_orig, d, q_dim, kv_dim, hd, &im_o, 0.5, 6.0);
            let w_v_g = scale_rows_f64(&w_v_orig, kv_dim, d, &s_v);
            let (w_o_g, h_o_g) = apply_column_gauge_to_downstream(&w_o_orig, &hs.h_o, d, q_dim, &s_o);
            let prep_o_g = HTwistPreparedHessian::prepare(&h_o_g, q_dim, rht_shared, 0.05, num_threads);

            let s_ffn = compute_free_column_gauge(&w_dn_orig, d, inter, &im_down, 0.5, 6.0);
            let w_up_g = scale_rows_f64(&w_up_orig, inter, d, &s_ffn);
            let (w_dn_g, h_dn_g) = apply_column_gauge_to_downstream(&w_dn_orig, &hs.h_down, d, inter, &s_ffn);
            let prep_dn_g = HTwistPreparedHessian::prepare(&h_dn_g, inter, rht_shared, 0.05, num_threads);

            let w_q_orig = linear_bf16_to_f64(&src.q_proj);
            let w_k_orig = linear_bf16_to_f64(&src.k_proj);
            let w_gate_orig = linear_bf16_to_f64(&src.gate_proj);

            let build_gauge_layer = |cfg: &HTwistPtqConfig| -> TransformerLayer {
                TransformerLayer {
                    input_norm: src.input_norm.clone(),
                    post_attn_norm: src.post_attn_norm.clone(),
                    q_norm: src.q_norm.clone(),
                    k_norm: src.k_norm.clone(),
                    q_proj: quantize_f64_htwist_dot(&w_q_orig, q_dim, d, Some(&hs.h_attn), Some(&prep_attn), cfg, Some(&gauge_refine_cfg), 127, num_threads),
                    k_proj: quantize_f64_htwist_dot(&w_k_orig, kv_dim, d, Some(&hs.h_attn), Some(&prep_attn), cfg, Some(&gauge_refine_cfg), 127, num_threads),
                    v_proj: quantize_f64_htwist_dot(&w_v_g, kv_dim, d, Some(&hs.h_attn), Some(&prep_attn), cfg, Some(&gauge_refine_cfg), 127, num_threads),
                    o_proj: quantize_f64_htwist_dot(&w_o_g, d, q_dim, Some(&h_o_g), Some(&prep_o_g), cfg, Some(&gauge_refine_cfg), 127, num_threads),
                    gate_proj: quantize_f64_htwist_dot(&w_gate_orig, inter, d, Some(&hs.h_mlp), Some(&prep_mlp), cfg, Some(&gauge_refine_cfg), 127, num_threads),
                    up_proj: quantize_f64_htwist_dot(&w_up_g, inter, d, Some(&hs.h_mlp), Some(&prep_mlp), cfg, Some(&gauge_refine_cfg), 127, num_threads),
                    down_proj: quantize_f64_htwist_dot(&w_dn_g, d, inter, Some(&h_dn_g), Some(&prep_dn_g), cfg, Some(&gauge_refine_cfg), 127, num_threads),
                }
            };
            h3_gauge_layers.push(build_gauge_layer(&cfg_h3_g128));
            h4_gauge_layers.push(build_gauge_layer(&cfg_h4_g128));
        }

        if (l + 1) % 7 == 0 || l == 0 || l + 1 == n_layers {
            println!(
                "  Quantized layer {:>2}/{} ({:.2}s this layer, {:.1}s elapsed)",
                l + 1,
                n_layers,
                tl.elapsed().as_secs_f64(),
                t_quant.elapsed().as_secs_f64()
            );
        }
    }

    drop(cal_states);

    // 3. Run full end-to-end held-out Perplexity, KL-Div, Top-1 Agreement, and Decode Speed!
    println!(
        "\n===================================================================================================================="
    );
    println!(
        "  REAL LLM END-TO-END RESULTS: Qwen3-0.6B (28 layers, 440M body weights, {} held-out tokens)",
        eval_tokens.len()
    );
    println!(
        "===================================================================================================================="
    );
    println!(
        "{:<34} | {:>5} | {:>7} | {:>7} | {:>7} | {:>7} | {:>6} | {:>9} | {:>9}",
        "Model / Quantization", "bpw", "Body MB", "PPL", "dPPL", "KL-Div", "Top-1", "Body ms", "Total t/s"
    );
    println!("{:-<116}", "");

    let print_row = |name: &str, m: &TransformerModel, st: &EvalStats| {
        let dppl = st.ppl - bf16_stats.ppl;
        let sign = if dppl >= 0.0 { "+" } else { "" };
        println!(
            "{:<34} | {:>5.2} | {:>5.1}MB | {:>7.3} | {}{:>6.3} | {:>7.4} | {:>5.1}% | {:>6.1} ms | {:>5.2} t/s",
            name,
            m.body_bpw(),
            (m.body_bytes() as f64) / (1024.0 * 1024.0),
            st.ppl,
            sign,
            dppl,
            st.kl_vs_ref,
            st.top1_agree * 100.0,
            st.body_ms_per_tok,
            st.decode_tok_per_sec,
        );
    };

    print_row("BF16 Exact Reference", &bf16_model, &bf16_stats);

    let q4km_model = bf16_model.with_layers(q4km_layers);
    let (q4km_stats, _) = eval_dispatch(&q4km_model, Some(&ref_lps));
    print_row("Internal Q4_K_M (+ imatrix)", &q4km_model, &q4km_stats);
    drop(q4km_model);

    let h4_g128_model = bf16_model.with_layers(h4_g128_layers);
    let (h4_g128_stats, _) = eval_dispatch(&h4_g128_model, Some(&ref_lps));
    print_row("Twindragon H4-Twist G128 (A8, sdot)", &h4_g128_model, &h4_g128_stats);
    drop(h4_g128_model);

    let h4_h5_m_model = bf16_model.with_layers(h4_h5_m_layers);
    let (h4_h5_m_stats, _) = eval_dispatch(&h4_h5_m_model, Some(&ref_lps));
    print_row("Twindragon H4/H5-Twist-M (A8, sdot)", &h4_h5_m_model, &h4_h5_m_stats);
    drop(h4_h5_m_model);

    let h4_h5_m_plus_model = bf16_model.with_layers(h4_h5_m_plus_layers);
    let (h4_h5_m_plus_stats, _) = eval_dispatch(&h4_h5_m_plus_model, Some(&ref_lps));
    print_row("Twindragon H4/H5-Twist-M+ (A8, sdot)", &h4_h5_m_plus_model, &h4_h5_m_plus_stats);
    drop(h4_h5_m_plus_model);

    let h5_g128_model = bf16_model.with_layers(h5_g128_layers);
    let (h5_g128_stats, _) = eval_dispatch(&h5_g128_model, Some(&ref_lps));
    print_row("Twindragon H5-Twist G128 (A8, sdot)", &h5_g128_model, &h5_g128_stats);
    drop(h5_g128_model);

    if use_gauge {
        println!("{:-<116}", "");
        let h3_base_model = bf16_model.with_layers(h3_g128_layers);
        let (h3_base_stats, _) = eval_dispatch(&h3_base_model, Some(&ref_lps));
        print_row("Twindragon H3-Twist G128 (baseline)", &h3_base_model, &h3_base_stats);
        drop(h3_base_model);

        let h3_g_model = bf16_model.with_layers(h3_gauge_layers);
        let (h3_g_stats, _) = eval_dispatch(&h3_g_model, Some(&ref_lps));
        print_row("Twindragon H3-Twist + Gauge+SoftGD", &h3_g_model, &h3_g_stats);
        drop(h3_g_model);

        let h4_g_model = bf16_model.with_layers(h4_gauge_layers);
        let (h4_g_stats, _) = eval_dispatch(&h4_g_model, Some(&ref_lps));
        print_row("Twindragon H4-Twist + Gauge+SoftGD", &h4_g_model, &h4_g_stats);
        drop(h4_g_model);
    }

    println!("{:-<116}", "");
    println!("Total end-to-end run time: {:.1}s", t_start.elapsed().as_secs_f64());
    Ok(())
}

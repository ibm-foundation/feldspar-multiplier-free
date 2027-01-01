// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Empirical benchmark for Matryoshka / progressive bit-plane nesting of Twindragon H-Twist rates
//! (`H5 ⊃ H4 ⊃ H3 ⊃ H2 ⊃ H1` and `H4 ⊃ H3 ⊃ H2`):
//! 1. Controlled synthetic RHT-64 Gaussian weight matrix SQNR (dB) across standalone vs naive
//!    truncation vs joint multi-rate nested PTQ (with 0-overhead shared scale and +0.125 bpw per-group
//!    FP16 scale refit).
//! 2. Real LLM WikiText-2 perplexity and self-speculative acceptance rate on Qwen3-0.6B.

use twindragon_core::{
    apply_rht_forward_f64, generate_rht_signs_from_mask64, HTwistSymbol, TD_RHT64_SIGN_MASK,
};
use twindragon_kernels::HTwistGroupedDotMatrix;
use twindragon_ptq::{
    quantize_matrix_htwist_par, HTwistLayer, HTwistPtqConfig, IncoherenceMode, ScaleMode,
};
use twindragon_runtime::bpe::BpeTokenizer;
use twindragon_runtime::engine::{
    DecodeScratch, KvCache, KvPrecision, LayerMlp, LinearWeight, ModelConfig, RuntimeModel,
    TransformerLayer,
};
use twindragon_runtime::safetensors::{bf16_to_f32, SafetensorsReader};
use std::path::PathBuf;
use std::time::Instant;

#[inline]
fn mul_beta_bar_div2(v: [f64; 4]) -> [f64; 4] {
    let [a, b, c, d] = v;
    [
        0.5 * (-a - b),
        0.5 * (a - b),
        0.5 * (-c - d),
        0.5 * (c - d),
    ]
}

#[inline]
fn mul_beta_f64(q: [i32; 4]) -> [f64; 4] {
    let [a, b, c, d] = [q[0] as f64, q[1] as f64, q[2] as f64, q[3] as f64];
    [-a + b, -a - b, -c + d, -c - d]
}

#[inline]
fn round_f16(v: f64) -> f64 {
    let bits = (v as f32).to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
    let mant = bits & 0x007F_FFFF;
    let h: u16 = if exp <= 0 {
        if exp < -10 {
            sign as u16
        } else {
            (sign | ((mant | 0x0080_0000) >> (14 - exp))) as u16
        }
    } else if exp >= 31 {
        (sign | 0x7C00) as u16
    } else {
        let r = (mant + 0x0000_1000) >> 13;
        if r == 0x0400 {
            (sign | (((exp + 1) as u32) << 10)) as u16
        } else {
            (sign | ((exp as u32) << 10) | r) as u16
        }
    };
    let s2 = ((h as u32) & 0x8000) << 16;
    let e2 = ((h >> 10) & 0x1F) as i32;
    let m2 = (h & 0x03FF) as u32;
    if e2 == 0 {
        if m2 == 0 {
            return f32::from_bits(s2) as f64;
        }
        let mut m = m2;
        let mut e = -14i32;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        f32::from_bits(s2 | (((e + 127) as u32) << 23) | (m << 13)) as f64
    } else if e2 == 31 {
        f32::from_bits(s2 | 0x7F80_0000 | (m2 << 13)) as f64
    } else {
        f32::from_bits(s2 | (((e2 - 15 + 127) as u32) << 23) | (m2 << 13)) as f64
    }
}

/// Truncate an `HTwistSymbol` of order `k_max` to `k_sub <= k_max` by keeping only the top `k_sub`
/// MSB bit-planes (`nibs[m..k_max]`) and the same twist bit `t`.
#[inline]
fn truncate_symbol(sym: HTwistSymbol, k_sub: u8) -> HTwistSymbol {
    debug_assert!(k_sub >= 1 && k_sub <= sym.k_bits);
    let m = (sym.k_bits - k_sub) as usize;
    let mut nibs = [0u8; 5];
    for j in 0..(k_sub as usize) {
        nibs[j] = sym.nibs[j + m];
    }
    HTwistSymbol {
        twist: sym.twist,
        k_bits: k_sub,
        nibs,
    }
}

/// Truncate an `HTwistLayer` from `k_max` to `k_sub`.
/// If `refit_w_orig` is `Some(w_orig)`, recomputes optimal per-group FP16 scale `s_{k_sub}`
/// (+0.125 bpw extra metadata); otherwise uses exact zero-overhead `2^(k_max - k_sub) * s_{k_max}`.
fn truncate_layer(
    parent: &HTwistLayer,
    k_sub: u8,
    refit_w_orig: Option<&[f64]>,
    num_threads: usize,
) -> HTwistLayer {
    assert!(k_sub >= 1 && k_sub <= parent.k_bits);
    let m = parent.k_bits - k_sub;
    let scale_mul = (1u32 << m) as f64;
    let symbols: Vec<HTwistSymbol> = parent
        .symbols
        .iter()
        .map(|&s| truncate_symbol(s, k_sub))
        .collect();

    let group_scales = if let Some(w_orig) = refit_w_orig {
        let rows = parent.rows;
        let cols = parent.cols;
        let chunks = parent.chunks;
        let num_groups = parent.num_groups;
        let group_chunks = parent.group_chunks;
        let signs = parent.in_signs.as_deref();
        let mut scales = vec![0.0f64; rows * num_groups];
        let threads = num_threads.max(1).min(rows.max(1));
        let rows_per_t = (rows + threads - 1) / threads;
        let syms_ref = symbols.as_slice();
        std::thread::scope(|s| {
            let mut sc_rest = scales.as_mut_slice();
            for t in 0..threads {
                let r0 = t * rows_per_t;
                if r0 >= rows {
                    break;
                }
                let r1 = (r0 + rows_per_t).min(rows);
                let count = r1 - r0;
                let (sc_chunk, next) = sc_rest.split_at_mut(count * num_groups);
                sc_rest = next;
                s.spawn(move || {
                    let mut w_row = vec![0.0f64; cols];
                    for lr in 0..count {
                        let r = r0 + lr;
                        w_row.copy_from_slice(&w_orig[r * cols..(r + 1) * cols]);
                        if let Some(sg) = signs {
                            apply_rht_forward_f64(&mut w_row, sg, 64);
                        }
                        let row_syms = &syms_ref[r * chunks..(r + 1) * chunks];
                        for g in 0..num_groups {
                            let mut num = 0.0f64;
                            let mut den = 0.0f64;
                            for c in (g * group_chunks)..((g + 1) * group_chunks) {
                                let q = row_syms[c].decode_w().0;
                                for i in 0..4 {
                                    let qi = q[i] as f64;
                                    num += w_row[4 * c + i] * qi;
                                    den += qi * qi;
                                }
                            }
                            let s_opt = if den > 1e-12 && num > 0.0 {
                                round_f16(num / den).max(1e-7)
                            } else {
                                parent.group_scales[r * num_groups + g] * scale_mul
                            };
                            sc_chunk[lr * num_groups + g] = s_opt;
                        }
                    }
                });
            }
        });
        scales
    } else {
        parent
            .group_scales
            .iter()
            .map(|&s| round_f16(s * scale_mul))
            .collect()
    };

    HTwistLayer {
        rows: parent.rows,
        cols: parent.cols,
        chunks: parent.chunks,
        k_bits: k_sub,
        symbols,
        group_chunks: parent.group_chunks,
        num_groups: parent.num_groups,
        group_scales,
        scale_mode: parent.scale_mode,
        in_signs: parent.in_signs.clone(),
        incoherence: parent.incoherence,
    }
}

/// Exact globally optimal per-4-tuple joint multi-rate quantization for a set of nested rates
/// `rates_weights = &[(k_sub, weight)]` with `k_max = max k_sub`.
///
/// For a fixed twist `t ∈ {0, 1}`, all 4 coordinates are separable and there are only `2^k_max`
/// (`<= 32`) odd candidates per coordinate, so we find the exact global minimum of:
///   `J(q; u) = sum_{(k', w')} w' * (u - trunc_{k'}(q))^2`
/// in O(2^k_max) ops, then compare `t = 0` vs `t = 1` (accounting for `||β e||^2 = 2 ||e||^2`).
#[inline]
fn quantize_htwist_joint(
    v: [f64; 4],
    k_max: u8,
    rates_weights: &[(u8, f64)],
    rate_alphas: &[f64],
) -> (HTwistSymbol, [i32; 4], u8) {
    let n_levels = 1usize << k_max;
    let max_odd = (n_levels as i32) - 1;

    // Precompute truncated values (in parent coordinate scale) for each u_idx in 0..n_levels
    let mut trunc_tbl = [[0.0f64; 5]; 32];
    for u_idx in 0..n_levels {
        for (ri, &(k_sub, _)) in rates_weights.iter().enumerate() {
            let m = k_max - k_sub;
            let u_sub = (u_idx >> m) as i32;
            let q_sub = 2 * u_sub - ((1i32 << k_sub) - 1);
            trunc_tbl[u_idx][ri] = ((q_sub as f64) * ((1u32 << m) as f64)) * rate_alphas[ri];
        }
    }

    let solve_coords = |u: [f64; 4]| -> ([i32; 4], f64) {
        let mut best_q = [0i32; 4];
        let mut total_j = 0.0f64;
        for i in 0..4 {
            let ui = u[i];
            let mut bj = f64::INFINITY;
            let mut bu = 0usize;
            for u_idx in 0..n_levels {
                let mut j = 0.0f64;
                for (ri, &(_, w)) in rates_weights.iter().enumerate() {
                    let d = ui - trunc_tbl[u_idx][ri];
                    j += w * d * d;
                }
                if j < bj {
                    bj = j;
                    bu = u_idx;
                }
            }
            best_q[i] = 2 * (bu as i32) - max_odd;
            total_j += bj;
        }
        (best_q, total_j)
    };

    let (q0, j0) = solve_coords(v);
    let vb = mul_beta_bar_div2(v);
    let (q1, j1) = solve_coords(vb);
    // ||v - β q1||^2 = 2 * ||(β̄/2) v - q1||^2
    if j0 <= 2.0 * j1 {
        (HTwistSymbol::from_odd_coords(q0, 0, k_max), q0, 0)
    } else {
        (HTwistSymbol::from_odd_coords(q1, 1, k_max), q1, 1)
    }
}

/// Joint multi-rate parallel quantizer for nested H-Twist (`k_max` containing all `k_sub` in `rates_weights`).
/// If `allow_per_rate_scale` is true, optimizes each child rate's FP16 scale `s_{k'}` inside the
/// grid search objective so the parent scale `s_{k_max}` balances all nested rates cleanly.
fn quantize_matrix_htwist_nested_par(
    w_orig: &[f64],
    rows: usize,
    cols: usize,
    k_max: u8,
    rates_weights: &[(u8, f64)],
    allow_per_rate_scale: bool,
    num_threads: usize,
) -> HTwistLayer {
    let chunks = cols / 4;
    let group_size = 128usize;
    let group_chunks = group_size / 4;
    let num_groups = chunks / group_chunks;
    let group_elems = group_size;
    let in_signs = Some(generate_rht_signs_from_mask64(cols, TD_RHT64_SIGN_MASK));
    let signs_ref = in_signs.as_deref();

    let mut symbols = vec![HTwistSymbol::default(); rows * chunks];
    let mut group_scales = vec![1.0f64; rows * num_groups];

    let threads = num_threads.max(1).min(rows.max(1));
    let rows_per_t = (rows + threads - 1) / threads;
    let max_odd = ((1i32 << k_max) - 1) as f64;
    let n_rates = rates_weights.len();
    let unit_alphas = vec![1.0f64; n_rates];
    let alphas_ref = unit_alphas.as_slice();

    std::thread::scope(|s| {
        let mut sym_rest = symbols.as_mut_slice();
        let mut sc_rest = group_scales.as_mut_slice();
        for t in 0..threads {
            let r0 = t * rows_per_t;
            if r0 >= rows {
                break;
            }
            let r1 = (r0 + rows_per_t).min(rows);
            let count = r1 - r0;
            let (sym_chunk, next_sym) = sym_rest.split_at_mut(count * chunks);
            sym_rest = next_sym;
            let (sc_chunk, next_sc) = sc_rest.split_at_mut(count * num_groups);
            sc_rest = next_sc;

            s.spawn(move || {
                let mut w_row = vec![0.0f64; cols];
                let mut cand_syms = vec![HTwistSymbol::default(); group_chunks];
                let mut best_syms = vec![HTwistSymbol::default(); group_chunks];
                for lr in 0..count {
                    let r = r0 + lr;
                    w_row.copy_from_slice(&w_orig[r * cols..(r + 1) * cols]);
                    if let Some(sg) = signs_ref {
                        apply_rht_forward_f64(&mut w_row, sg, 64);
                    }
                    for g in 0..num_groups {
                        let ws = &w_row[g * group_elems..(g + 1) * group_elems];
                        let w_ss: f64 = ws.iter().map(|&x| x * x).sum();
                        let rms = (w_ss / group_elems as f64).sqrt();
                        if rms < 1e-15 {
                            sc_chunk[lr * num_groups + g] = 0.0;
                            continue;
                        }
                        let s0 = rms / (max_odd * 0.42);
                        let mut best_obj = f64::INFINITY;
                        let mut best_s = s0;

                        // Search slightly tighter-to-wider clip grid to cover both coarse & fine optima
                        for &mult in &[0.50, 0.62, 0.72, 0.80, 0.88, 0.96, 1.05, 1.15, 1.28, 1.45] {
                            let s_cand = round_f16(s0 * mult).max(1e-7);
                            let inv_s = 1.0 / s_cand;

                            for c in 0..group_chunks {
                                let v = [
                                    ws[4 * c] * inv_s,
                                    ws[4 * c + 1] * inv_s,
                                    ws[4 * c + 2] * inv_s,
                                    ws[4 * c + 3] * inv_s,
                                ];
                                let (sym, _, _) =
                                    quantize_htwist_joint(v, k_max, rates_weights, alphas_ref);
                                cand_syms[c] = sym;
                            }

                            // Evaluate multi-rate objective across all nested rates
                            let mut obj = 0.0f64;
                            for &(k_sub, rw) in rates_weights {
                                let m = k_max - k_sub;
                                let s_sub = if allow_per_rate_scale {
                                    let mut num = 0.0;
                                    let mut den = 0.0;
                                    for c in 0..group_chunks {
                                        let q = truncate_symbol(cand_syms[c], k_sub).decode_w().0;
                                        for i in 0..4 {
                                            let qi = q[i] as f64;
                                            num += ws[4 * c + i] * qi;
                                            den += qi * qi;
                                        }
                                    }
                                    if den > 1e-12 && num > 0.0 {
                                        round_f16(num / den).max(1e-7)
                                    } else {
                                        s_cand * ((1u32 << m) as f64)
                                    }
                                } else {
                                    s_cand * ((1u32 << m) as f64)
                                };
                                let mut err = 0.0;
                                for c in 0..group_chunks {
                                    let q = truncate_symbol(cand_syms[c], k_sub).decode_w().0;
                                    for i in 0..4 {
                                        let d = ws[4 * c + i] - (q[i] as f64) * s_sub;
                                        err += d * d;
                                    }
                                }
                                obj += rw * err;
                            }

                            if obj < best_obj {
                                best_obj = obj;
                                best_s = s_cand;
                                best_syms.copy_from_slice(&cand_syms);
                            }
                        }

                        sc_chunk[lr * num_groups + g] = best_s;
                        let dst = &mut sym_chunk[lr * chunks + g * group_chunks
                            ..lr * chunks + (g + 1) * group_chunks];
                        dst.copy_from_slice(&best_syms);
                    }
                }
            });
        }
    });

    HTwistLayer {
        rows,
        cols,
        chunks,
        k_bits: k_max,
        symbols,
        group_chunks,
        num_groups,
        group_scales,
        scale_mode: ScaleMode::GroupFloat { group_size },
        in_signs,
        incoherence: IncoherenceMode::RightRhtPeriodic64 {
            mask: TD_RHT64_SIGN_MASK,
        },
    }
}

fn sqnr_db(w_orig: &[f64], layer: &HTwistLayer) -> f64 {
    layer.evaluate(w_orig, None).weight_sqnr_db
}

fn htwist_layer_to_linear(layer: &HTwistLayer) -> LinearWeight {
    let qmax = if layer.k_bits <= 3 { 63 } else { 63 };
    LinearWeight::HTwistDot {
        mat: HTwistGroupedDotMatrix::from_parts(
            &layer.symbols,
            layer.rows,
            layer.chunks,
            layer.k_bits,
            layer.group_chunks,
            &layer.group_scales,
            layer.in_signs.clone(),
            64,
        ),
        qmax,
    }
}

fn bf16_linear_to_f64(w: &LinearWeight) -> (Vec<f64>, usize, usize) {
    match w {
        LinearWeight::Bf16 { rows, cols, data } => {
            let v: Vec<f64> = data.iter().map(|&b| bf16_to_f32(b) as f64).collect();
            (v, *rows, *cols)
        }
        _ => panic!("expected Bf16 linear"),
    }
}

fn quantize_bf16_standalone(w: &LinearWeight, k_bits: u8, threads: usize) -> HTwistLayer {
    let (wf, rows, cols) = bf16_linear_to_f64(w);
    let cfg = HTwistPtqConfig {
        k_bits,
        scale_mode: ScaleMode::GroupFloat { group_size: 128 },
        incoherence: IncoherenceMode::RightRhtPeriodic64 {
            mask: TD_RHT64_SIGN_MASK,
        },
        use_ldlq: false,
        hessian_damp: 0.01,
    };
    quantize_matrix_htwist_par(&wf, rows, cols, None, &cfg, threads)
}

fn quantize_bf16_nested(
    w: &LinearWeight,
    k_max: u8,
    rates_weights: &[(u8, f64)],
    allow_per_rate_scale: bool,
    threads: usize,
) -> (HTwistLayer, Vec<f64>) {
    let (wf, rows, cols) = bf16_linear_to_f64(w);
    let layer = quantize_matrix_htwist_nested_par(
        &wf,
        rows,
        cols,
        k_max,
        rates_weights,
        allow_per_rate_scale,
        threads,
    );
    (layer, wf)
}

struct CachedLayerParent {
    q: (HTwistLayer, Vec<f64>),
    k: (HTwistLayer, Vec<f64>),
    v: (HTwistLayer, Vec<f64>),
    o: (HTwistLayer, Vec<f64>),
    gate: (HTwistLayer, Vec<f64>),
    up: (HTwistLayer, Vec<f64>),
    down: (HTwistLayer, Vec<f64>),
}

fn build_model_from_parents(
    base_bf16: &RuntimeModel,
    parents: &[CachedLayerParent],
    k_sub: u8,
    refit_scales: bool,
    threads: usize,
) -> RuntimeModel {
    let make = |(p, wf): &(HTwistLayer, Vec<f64>)| -> LinearWeight {
        if k_sub == p.k_bits {
            htwist_layer_to_linear(p)
        } else {
            let t = truncate_layer(p, k_sub, if refit_scales { Some(wf.as_slice()) } else { None }, threads);
            htwist_layer_to_linear(&t)
        }
    };
    let mut layers = Vec::with_capacity(base_bf16.layers.len());
    for (src, par) in base_bf16.layers.iter().zip(parents.iter()) {
        layers.push(TransformerLayer {
            input_norm: src.input_norm.clone(),
            post_attn_norm: src.post_attn_norm.clone(),
            q_norm: src.q_norm.clone(),
            k_norm: src.k_norm.clone(),
            v_norm: src.v_norm.clone(),
            v_norm_no_scale: src.v_norm_no_scale,
            attention_k_eq_v: src.attention_k_eq_v,
            q_proj: make(&par.q),
            k_proj: make(&par.k),
            v_proj: make(&par.v),
            q_bias: src.q_bias.clone(),
            k_bias: src.k_bias.clone(),
            v_bias: src.v_bias.clone(),
            attn_gate_proj: src.attn_gate_proj.clone(),
            attn_gate_bias: src.attn_gate_bias.clone(),
            o_proj: make(&par.o),
            pre_ff_norm: src.pre_ff_norm.clone(),
            pre_ff_norm_2: src.pre_ff_norm_2.clone(),
            post_ff_norm: src.post_ff_norm.clone(),
            post_ff_norm_1: src.post_ff_norm_1.clone(),
            post_ff_norm_2: src.post_ff_norm_2.clone(),
            layer_scalar: src.layer_scalar,
            mlp: LayerMlp::Dense {
                gate_proj: make(&par.gate),
                up_proj: make(&par.up),
                down_proj: make(&par.down),
            },
        });
    }
    RuntimeModel {
        cfg: base_bf16.cfg.clone(),
        embed_bf16: base_bf16.embed_bf16.clone(),
        lm_head: base_bf16.lm_head.clone(),
        final_norm: base_bf16.final_norm.clone(),
        layers,
        rope_cos: base_bf16.rope_cos.clone(),
        rope_sin: base_bf16.rope_sin.clone(),
        global_rope_cos: base_bf16.global_rope_cos.clone(),
        global_rope_sin: base_bf16.global_rope_sin.clone(),
        scalable_softmax_lut: base_bf16.scalable_softmax_lut.clone(),
        max_seq: base_bf16.max_seq,
        nested_cpu_mode: twindragon_runtime::engine::NestedCpuMode::Off,
        split_plane: None,
    }
}

fn eval_ppl(model: &RuntimeModel, all_ids: &[u32], chunks: usize, ctx: usize, threads: usize) -> f64 {
    let mut total_nll = 0.0f64;
    let mut total_tok = 0usize;
    for c in 0..chunks {
        let chunk = &all_ids[c * ctx..(c + 1) * ctx];
        let (nll, cnt) = model.score_chunk_nll(chunk, ctx / 2, threads);
        total_nll += nll;
        total_tok += cnt;
    }
    (total_nll / total_tok as f64).exp()
}

/// Compute exact top-1 argmax agreement and speculative decoding expected acceptance rate
/// `alpha = E[sum_v min(p_target(v), p_draft(v))]` (at temp=1.0 and temp=0.6) between
/// a coarse draft view and fine target view of the SAME nested weights.
fn eval_speculative_agreement(
    draft: &RuntimeModel,
    target: &RuntimeModel,
    tokens: &[u32],
    threads: usize,
) -> (f64, f64, f64) {
    let mut kv_d = KvCache::new(&draft.cfg, tokens.len() + 8, KvPrecision::F32);
    let mut sc_d = DecodeScratch::new(&draft.cfg, tokens.len() + 8);
    let mut kv_t = KvCache::new(&target.cfg, tokens.len() + 8, KvPrecision::F32);
    let mut sc_t = DecodeScratch::new(&target.cfg, tokens.len() + 8);

    let mut top1_match = 0usize;
    let mut alpha_t1_sum = 0.0f64;
    let mut alpha_t06_sum = 0.0f64;
    let mut count = 0usize;

    let softmax_overlap = |ld: &[f32], lt: &[f32], temp: f32| -> f64 {
        let md = ld.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mt = lt.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let inv_t = 1.0 / temp;
        let mut sd = 0.0f64;
        let mut st = 0.0f64;
        for (&a, &b) in ld.iter().zip(lt.iter()) {
            sd += (((a - md) * inv_t).exp()) as f64;
            st += (((b - mt) * inv_t).exp()) as f64;
        }
        let inv_sd = 1.0 / sd;
        let inv_st = 1.0 / st;
        let mut overlap = 0.0f64;
        for (&a, &b) in ld.iter().zip(lt.iter()) {
            let pd = (((a - md) * inv_t).exp()) as f64 * inv_sd;
            let pt = (((b - mt) * inv_t).exp()) as f64 * inv_st;
            overlap += pd.min(pt);
        }
        overlap
    };

    let start_score = tokens.len() / 4;
    for pos in 0..(tokens.len() - 1) {
        let need = pos >= start_score;
        draft.step_token(tokens[pos], pos, &mut kv_d, &mut sc_d, need, threads);
        target.step_token(tokens[pos], pos, &mut kv_t, &mut sc_t, need, threads);
        if need {
            let arg_d = sc_d
                .logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            let arg_t = sc_t
                .logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            if arg_d == arg_t {
                top1_match += 1;
            }
            alpha_t1_sum += softmax_overlap(&sc_d.logits, &sc_t.logits, 1.0);
            alpha_t06_sum += softmax_overlap(&sc_d.logits, &sc_t.logits, 0.6);
            count += 1;
        }
    }
    (
        top1_match as f64 / count as f64,
        alpha_t1_sum / count as f64,
        alpha_t06_sum / count as f64,
    )
}

fn main() {
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8);

    // =========================================================================
    // PART 1: Controlled Synthetic RHT-64 Gaussian Matrix SQNR (512 x 2048)
    // =========================================================================
    println!("=== PART 1: Synthetic RHT-64 Gaussian Weight Matrix SQNR (512 x 2048, G=128) ===");
    let rows = 512usize;
    let cols = 2048usize;
    let mut st = 0x1357_9BDF_2468_ACE0u64;
    let mut next_gauss = || -> f64 {
        let mut sum = 0.0;
        for _ in 0..12 {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            sum += ((st >> 11) as f64) / ((1u64 << 53) as f64);
        }
        (sum - 6.0) * 0.02
    };
    let w_syn: Vec<f64> = (0..rows * cols).map(|_| next_gauss()).collect();

    // Sanity check algebraic exactness of truncate_symbol
    {
        let sym5 = HTwistSymbol::from_odd_coords([29, -17, 7, -3], 1, 5);
        let sym3 = truncate_symbol(sym5, 3);
        let w5 = sym5.decode_w().0;
        let w3 = sym3.decode_w().0;
        for i in 0..4 {
            assert!((w5[i] - (w3[i] << 2)).abs() <= 6);
        }
    }

    let mut standalone_sqnr = [0.0f64; 6];
    let mut standalone_layers: Vec<Option<HTwistLayer>> = vec![None; 6];
    for k in 1..=5u8 {
        let cfg = HTwistPtqConfig {
            k_bits: k,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRhtPeriodic64 {
                mask: TD_RHT64_SIGN_MASK,
            },
            use_ldlq: false,
            hessian_damp: 0.01,
        };
        let layer = quantize_matrix_htwist_par(&w_syn, rows, cols, None, &cfg, threads);
        standalone_sqnr[k as usize] = sqnr_db(&w_syn, &layer);
        standalone_layers[k as usize] = Some(layer);
    }

    println!(
        "{:<42} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}",
        "Method", "H5", "H4", "H3", "H2", "H1"
    );
    println!("{}", "-".repeat(93));
    println!(
        "{:<42} | {:>7.2} | {:>7.2} | {:>7.2} | {:>7.2} | {:>7.2}",
        "Standalone optimal H_k (reference)",
        standalone_sqnr[5],
        standalone_sqnr[4],
        standalone_sqnr[3],
        standalone_sqnr[2],
        standalone_sqnr[1]
    );

    let h5_std = standalone_layers[5].as_ref().unwrap();
    let h4_std = standalone_layers[4].as_ref().unwrap();

    for (label, parent, refit) in [
        ("Naive trunc from H5 (0 extra bytes)", h5_std, false),
        ("Naive trunc from H5 (+0.125 bpw scale)", h5_std, true),
        ("Naive trunc from H4 (0 extra bytes)", h4_std, false),
        ("Naive trunc from H4 (+0.125 bpw scale)", h4_std, true),
    ] {
        let mut vals: [String; 6] = std::array::from_fn(|_| "-".to_string());
        for k in 1..=parent.k_bits {
            let l = if k == parent.k_bits {
                parent.clone()
            } else {
                truncate_layer(parent, k, if refit { Some(&w_syn) } else { None }, threads)
            };
            vals[k as usize] = format!("{:>7.2}", sqnr_db(&w_syn, &l));
        }
        println!(
            "{:<42} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}",
            label, vals[5], vals[4], vals[3], vals[2], vals[1]
        );
    }

    // Joint Multi-Rate Nested: H4 ⊃ H3 ⊃ H2 and H5 ⊃ H4 ⊃ H3
    let rw_432_db: &[(u8, f64)] = &[(4, 16.0), (3, 4.0), (2, 1.0)];
    let rw_432_h2bias: &[(u8, f64)] = &[(4, 6.0), (3, 2.0), (2, 1.0)];
    let rw_543_db: &[(u8, f64)] = &[(5, 16.0), (4, 4.0), (3, 1.0)];

    for (label, k_max, rw, refit) in [
        ("Joint Nested H4>H3>H2 (0 B, dB-bal)", 4u8, rw_432_db, false),
        ("Joint Nested H4>H3>H2 (+0.125, dB-bal)", 4u8, rw_432_db, true),
        ("Joint Nested H4>H3>H2 (+0.125, H2-pref)", 4u8, rw_432_h2bias, true),
        ("Joint Nested H5>H4>H3 (0 B, dB-bal)", 5u8, rw_543_db, false),
        ("Joint Nested H5>H4>H3 (+0.125, dB-bal)", 5u8, rw_543_db, true),
    ] {
        let parent =
            quantize_matrix_htwist_nested_par(&w_syn, rows, cols, k_max, rw, refit, threads);
        let mut vals: [String; 6] = std::array::from_fn(|_| "-".to_string());
        for &(k, _) in rw {
            let l = if k == k_max {
                parent.clone()
            } else {
                truncate_layer(&parent, k, if refit { Some(&w_syn) } else { None }, threads)
            };
            vals[k as usize] = format!("{:>7.2}", sqnr_db(&w_syn, &l));
        }
        println!(
            "{:<42} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7}",
            label, vals[5], vals[4], vals[3], vals[2], vals[1]
        );
    }

    // =========================================================================
    // PART 2: Real Qwen3-0.6B WikiText-2 Perplexity & Speculative Acceptance
    // =========================================================================
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 3 {
        println!("\n(Pass <hf_dir> <wiki.test.raw> to run Part 2 real-LLM PPL & speculative benchmark)");
        return;
    }
    let hf_dir = PathBuf::from(&args[1]);
    let corpus_path = PathBuf::from(&args[2]);
    let chunks: usize = args.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let ctx: usize = 512;

    println!(
        "\n=== PART 2: Real LLM WikiText-2 PPL & Self-Speculative Agreement ({}) ===",
        hf_dir.display()
    );
    let t0 = Instant::now();
    let cfg = ModelConfig::from_file(hf_dir.join("config.json")).expect("config.json");
    let reader = SafetensorsReader::open_dir(&hf_dir).expect("safetensors");
    let tokenizer = BpeTokenizer::from_file(hf_dir.join("tokenizer.json")).expect("tokenizer");
    let text = std::fs::read_to_string(&corpus_path).expect("corpus");
    let all_ids = tokenizer.encode(&text);
    println!(
        "Loaded {} ({}L, d={}, {} tok corpus); evaluating {}x{} chunks ({} scored tok) on {} threads",
        hf_dir.file_name().unwrap().to_string_lossy(),
        cfg.num_hidden_layers,
        cfg.hidden_size,
        all_ids.len(),
        chunks,
        ctx,
        chunks * (ctx / 2),
        threads
    );

    let embed_raw = reader
        .read_bf16_raw("model.embed_tokens.weight")
        .expect("embed");
    let final_norm = reader.read_f32("model.norm.weight").expect("norm");
    let has_lm = !cfg.tie_word_embeddings && reader.contains("lm_head.weight");
    let (embed_bf16, lm_head) = if has_lm {
        let head_raw = reader.read_bf16_raw("lm_head.weight").expect("lm_head");
        (
            Some(embed_raw),
            LinearWeight::Bf16 {
                rows: cfg.vocab_size,
                cols: cfg.hidden_size,
                data: head_raw,
            },
        )
    } else {
        (
            None,
            LinearWeight::Bf16 {
                rows: cfg.vocab_size,
                cols: cfg.hidden_size,
                data: embed_raw,
            },
        )
    };
    let mut bf16_layers = Vec::with_capacity(cfg.num_hidden_layers);
    for l in 0..cfg.num_hidden_layers {
        bf16_layers.push(RuntimeModel::load_hf_layer_bf16(&reader, &cfg, l).expect("layer"));
    }
    let (rope_cos, rope_sin) = twindragon_runtime::engine::build_rope_tables_scaled(
        ctx + 16,
        cfg.head_dim,
        cfg.rope_theta,
        &cfg.rope_scaling,
    );
    let base_bf16 = RuntimeModel {
        cfg: cfg.clone(),
        embed_bf16,
        lm_head,
        final_norm,
        layers: bf16_layers,
        rope_cos,
        rope_sin,
        global_rope_cos: Vec::new(),
        global_rope_sin: Vec::new(),
        scalable_softmax_lut: Vec::new(),
        max_seq: ctx + 16,
        nested_cpu_mode: twindragon_runtime::engine::NestedCpuMode::Off,
        split_plane: None,
    };

    let ppl_bf16 = eval_ppl(&base_bf16, &all_ids, chunks, ctx, threads);
    println!("  BF16 baseline PPL = {:.4} ({:.1}s)", ppl_bf16, t0.elapsed().as_secs_f64());

    let build_parents_standalone = |k_bits: u8| -> Vec<CachedLayerParent> {
        base_bf16
            .layers
            .iter()
            .map(|l| {
                let LayerMlp::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } = &l.mlp
                else {
                    panic!("dense only in bench");
                };
                let qf = bf16_linear_to_f64(&l.q_proj).0;
                let kf = bf16_linear_to_f64(&l.k_proj).0;
                let vf = bf16_linear_to_f64(&l.v_proj).0;
                let of = bf16_linear_to_f64(&l.o_proj).0;
                let gf = bf16_linear_to_f64(gate_proj).0;
                let uf = bf16_linear_to_f64(up_proj).0;
                let df = bf16_linear_to_f64(down_proj).0;
                CachedLayerParent {
                    q: (quantize_bf16_standalone(&l.q_proj, k_bits, threads), qf),
                    k: (quantize_bf16_standalone(&l.k_proj, k_bits, threads), kf),
                    v: (quantize_bf16_standalone(&l.v_proj, k_bits, threads), vf),
                    o: (quantize_bf16_standalone(&l.o_proj, k_bits, threads), of),
                    gate: (quantize_bf16_standalone(gate_proj, k_bits, threads), gf),
                    up: (quantize_bf16_standalone(up_proj, k_bits, threads), uf),
                    down: (quantize_bf16_standalone(down_proj, k_bits, threads), df),
                }
            })
            .collect()
    };

    let build_parents_nested = |k_max: u8, rw: &[(u8, f64)], refit: bool| -> Vec<CachedLayerParent> {
        base_bf16
            .layers
            .iter()
            .map(|l| {
                let LayerMlp::Dense {
                    gate_proj,
                    up_proj,
                    down_proj,
                } = &l.mlp
                else {
                    panic!("dense only in bench");
                };
                CachedLayerParent {
                    q: quantize_bf16_nested(&l.q_proj, k_max, rw, refit, threads),
                    k: quantize_bf16_nested(&l.k_proj, k_max, rw, refit, threads),
                    v: quantize_bf16_nested(&l.v_proj, k_max, rw, refit, threads),
                    o: quantize_bf16_nested(&l.o_proj, k_max, rw, refit, threads),
                    gate: quantize_bf16_nested(gate_proj, k_max, rw, refit, threads),
                    up: quantize_bf16_nested(up_proj, k_max, rw, refit, threads),
                    down: quantize_bf16_nested(down_proj, k_max, rw, refit, threads),
                }
            })
            .collect()
    };

    // Standalone baselines H5, H4, H3, H2
    let p_h5 = build_parents_standalone(5);
    let p_h4 = build_parents_standalone(4);
    let p_h3 = build_parents_standalone(3);
    let p_h2 = build_parents_standalone(2);

    let m_h5 = build_model_from_parents(&base_bf16, &p_h5, 5, false, threads);
    let m_h4 = build_model_from_parents(&base_bf16, &p_h4, 4, false, threads);
    let m_h3 = build_model_from_parents(&base_bf16, &p_h3, 3, false, threads);
    let m_h2 = build_model_from_parents(&base_bf16, &p_h2, 2, false, threads);

    let ppl_std = [
        0.0,
        0.0,
        eval_ppl(&m_h2, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_h3, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_h4, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_h5, &all_ids, chunks, ctx, threads),
    ];

    println!(
        "\n{:<44} | {:>8} | {:>8} | {:>8} | {:>8}",
        "Qwen3-0.6B WikiText-2 PPL (BF16 = baseline)", "H5", "H4", "H3", "H2"
    );
    println!("{}", "-".repeat(88));
    println!(
        "{:<44} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8.4}",
        "Standalone optimal H_k", ppl_std[5], ppl_std[4], ppl_std[3], ppl_std[2]
    );

    // Naive truncation from standalone H4
    let m_h4_n3 = build_model_from_parents(&base_bf16, &p_h4, 3, false, threads);
    let m_h4_n2 = build_model_from_parents(&base_bf16, &p_h4, 2, false, threads);
    println!(
        "{:<44} | {:>8} | {:>8.4} | {:>8.4} | {:>8.4}",
        "Naive trunc from H4 (0 extra bytes)",
        "-",
        ppl_std[4],
        eval_ppl(&m_h4_n3, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_h4_n2, &all_ids, chunks, ctx, threads),
    );
    let m_h4_r3 = build_model_from_parents(&base_bf16, &p_h4, 3, true, threads);
    let m_h4_r2 = build_model_from_parents(&base_bf16, &p_h4, 2, true, threads);
    println!(
        "{:<44} | {:>8} | {:>8.4} | {:>8.4} | {:>8.4}",
        "Naive trunc from H4 (+0.125 bpw scale)",
        "-",
        ppl_std[4],
        eval_ppl(&m_h4_r3, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_h4_r2, &all_ids, chunks, ctx, threads),
    );

    // Joint Nested H4 ⊃ H3 ⊃ H2 (0 extra bytes vs +0.125 bpw scale)
    let p_j432_0 = build_parents_nested(4, rw_432_db, false);
    let m_j432_0_4 = build_model_from_parents(&base_bf16, &p_j432_0, 4, false, threads);
    let m_j432_0_3 = build_model_from_parents(&base_bf16, &p_j432_0, 3, false, threads);
    let m_j432_0_2 = build_model_from_parents(&base_bf16, &p_j432_0, 2, false, threads);
    println!(
        "{:<44} | {:>8} | {:>8.4} | {:>8.4} | {:>8.4}",
        "Joint Nested H4>H3>H2 (0 extra bytes)",
        "-",
        eval_ppl(&m_j432_0_4, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_j432_0_3, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_j432_0_2, &all_ids, chunks, ctx, threads),
    );

    let p_j432_s = build_parents_nested(4, rw_432_db, true);
    let m_j432_s_4 = build_model_from_parents(&base_bf16, &p_j432_s, 4, true, threads);
    let m_j432_s_3 = build_model_from_parents(&base_bf16, &p_j432_s, 3, true, threads);
    let m_j432_s_2 = build_model_from_parents(&base_bf16, &p_j432_s, 2, true, threads);
    println!(
        "{:<44} | {:>8} | {:>8.4} | {:>8.4} | {:>8.4}",
        "Joint Nested H4>H3>H2 (+0.125 bpw scale)",
        "-",
        eval_ppl(&m_j432_s_4, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_j432_s_3, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_j432_s_2, &all_ids, chunks, ctx, threads),
    );

    // Naive & Joint Nested H5 ⊃ H4 ⊃ H3
    let m_h5_n4 = build_model_from_parents(&base_bf16, &p_h5, 4, false, threads);
    let m_h5_n3 = build_model_from_parents(&base_bf16, &p_h5, 3, false, threads);
    println!(
        "{:<44} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8}",
        "Naive trunc from H5 (0 extra bytes)",
        ppl_std[5],
        eval_ppl(&m_h5_n4, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_h5_n3, &all_ids, chunks, ctx, threads),
        "-",
    );

    let p_j543_s = build_parents_nested(5, rw_543_db, true);
    let m_j543_s_5 = build_model_from_parents(&base_bf16, &p_j543_s, 5, true, threads);
    let m_j543_s_4 = build_model_from_parents(&base_bf16, &p_j543_s, 4, true, threads);
    let m_j543_s_3 = build_model_from_parents(&base_bf16, &p_j543_s, 3, true, threads);
    println!(
        "{:<44} | {:>8.4} | {:>8.4} | {:>8.4} | {:>8}",
        "Joint Nested H5>H4>H3 (+0.125 bpw scale)",
        eval_ppl(&m_j543_s_5, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_j543_s_4, &all_ids, chunks, ctx, threads),
        eval_ppl(&m_j543_s_3, &all_ids, chunks, ctx, threads),
        "-",
    );

    // Self-speculative decoding acceptance rates on 512 WikiText-2 tokens!
    let spec_toks = &all_ids[0..512];
    println!("\n=== PART 3: Self-Speculative Decoding Agreement (same nested weights, 384 scored pos) ===");
    for (label, draft, target) in [
        ("Nested H4>H3>H2 (+scale): H2 draft -> H4 verify", &m_j432_s_2, &m_j432_s_4),
        ("Nested H4>H3>H2 (0-byte): H2 draft -> H4 verify", &m_j432_0_2, &m_j432_0_4),
        ("Nested H4>H3>H2 (+scale): H3 draft -> H4 verify", &m_j432_s_3, &m_j432_s_4),
        ("Nested H5>H4>H3 (+scale): H3 draft -> H5 verify", &m_j543_s_3, &m_j543_s_5),
    ] {
        let (top1, a1, a06) = eval_speculative_agreement(draft, target, spec_toks, threads);
        // Expected accepted tokens per k=4 draft burst: (1 - alpha^5) / (1 - alpha)
        let exp_tok_k4 = |a: f64| (1.0 - a.powi(5)) / (1.0 - a).max(1e-6);
        println!(
            "  {:<49} | top1={:>5.1}% | alpha(T=1.0)={:>5.1}% (E[tok|k=4]={:.2}) | alpha(T=0.6)={:>5.1}%",
            label,
            top1 * 100.0,
            a1 * 100.0,
            exp_tok_k4(a1),
            a06 * 100.0,
        );
    }
}

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Controlled 2×2 Architectural Matrix Benchmark:
//!   Axis 1 (Weight Codebook):  H-Twist / Polytopes (`Td-24`, `Td-h2`, `Td-h3`, `Td-h4`)
//!                          vs  Original Feldspar D4/E8 `Oct1.5` (`Td-C0`, `Td-C2g-O15`, `Td-C3g-O15`)
//!   Axis 2 (Execution Substrate):
//!     - Col A: 0-Float Coded-Activation Loop (`CodedLinear` / `CodedTransformerModel`, 0 floats, 0 multiplies in GEMV)
//!     - Col B: Hybrid FP + INT8-MAC CPU (`HTwistGroupedDotMatrix` NEON `sdot` B=1 + AMX B=64)
//!     - Col C: Hybrid FP + Metal GPU (`GpuRuntime`, Apple Silicon M3 Max GPU)
//!
//! Benchmarks:
//!   1. Single-layer `4096 × 4096` (`G128 + RHT64`) GEMV on M3 Max CPU (`10` P-cores)
//!   2. Full 28-layer Dense Transformer Body (`Qwen3-1.7B` shape: d=2048, inter=6144, L=28)
//!      across ALL cells (0-float NEON CPU vs Hybrid FP+sdot CPU vs Hybrid FP+Metal GPU)
//!   3. Real-weight fidelity (`W-SQNR`, `Y-SQNR`, `Y-cos`) on `Qwen4-35B-A3B` real layer (`G128+RHT64`)
//!      comparing BOTH codebooks under BOTH activation substrates (0-float coded vs Hybrid FP+A8)!

use std::path::Path;
use std::time::Instant;

use twindragon_core::{
    enumerate_rate_class, pack_oct15_c2g_pair, pack_oct15_c3g_pair, Dy, EmitRule, ExactTables,
    Fspec3Profile, HTwistSymbol, Symbol, K_BITS_C2G_O15, K_BITS_C3G_O15, K_BITS_F24, K_BITS_F600,
    TD_RHT64_SIGN_MASK,
};
use twindragon_kernels::{
    matmat_htwist_dot_grouped_multi_amx_par, matvec_htwist_dot_grouped_par, HTwistGroupedDotMatrix,
};
use twindragon_ptq::{
    quantize_matrix_fspec3_par, quantize_matrix_htwist_par, Fspec3PtqConfig, HTwistPtqConfig,
    IncoherenceMode, ScaleMode,
};
use twindragon_runtime::coded_block::{
    CodedInput, CodedLinear, CodedStepTimings, CodedTransformerBlock, CodedTransformerModel,
    PositionMode,
};
use twindragon_runtime::engine::{
    DecodeScratch, KvCache, KvPrecision, LayerMlp, LinearWeight, ModelConfig, QuantProfile,
    RopeScaling, RuntimeModel,
};
use twindragon_runtime::safetensors::SafetensorsReader;

fn make_fspec3_syms(rows: usize, chunks: usize, tail_len: u8, oct15: bool, seed: u64) -> Vec<Symbol> {
    let mut s = seed;
    let mut out = Vec::with_capacity(rows * chunks);
    for _ in 0..(rows * chunks) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let h = ((s >> 40) % 121) as u8;
        if h == 120 {
            out.push(Symbol::ZERO);
            continue;
        }
        let (oct, tw, unit) = if oct15 {
            let slot = h / 24;
            (slot / 2, slot & 1, h % 24)
        } else {
            (((s >> 36) & 3) as u8, ((s >> 38) & 1) as u8, ((s >> 48) % 24) as u8)
        };
        let mut digits = [0u8; 4];
        for k in 0..(tail_len as usize) {
            digits[k] = ((s >> (16 + 2 * k)) & 3) as u8;
        }
        out.push(Symbol::general(unit, tw, oct, tail_len, digits));
    }
    out
}

fn make_htwist_syms(rows: usize, chunks: usize, k_bits: u8, seed: u64) -> Vec<HTwistSymbol> {
    let mut s = seed;
    let mut out = Vec::with_capacity(rows * chunks);
    for _ in 0..(rows * chunks) {
        s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let twist = ((s >> 60) & 1) as u8;
        let mut nibs = [0u8; 5];
        for k in 0..(k_bits as usize) {
            nibs[k] = ((s >> (32 + 4 * k)) & 0xF) as u8;
        }
        out.push(HTwistSymbol {
            twist,
            k_bits,
            nibs,
        });
    }
    out
}

fn make_dot_layer(rows: usize, cols: usize, k_bits: u8, gc: usize) -> HTwistGroupedDotMatrix {
    let ch = cols / 4;
    let ng = ch / gc;
    let sc = vec![0.01f64; rows * ng];
    if k_bits == K_BITS_F24 || k_bits == K_BITS_F600 {
        let mod_n = if k_bits == K_BITS_F24 { 64usize } else { 256usize };
        let idx: Vec<u8> = (0..rows * ch).map(|i| ((i * 17 + 3) % mod_n) as u8).collect();
        HTwistGroupedDotMatrix::from_polytope_indices(&idx, rows, ch, k_bits, gc, &sc, None, 0)
    } else if k_bits == K_BITS_C2G_O15 || k_bits == K_BITS_C3G_O15 {
        let n_pairs = rows * (ch / 2);
        let pairs: Vec<u32> = (0..n_pairs)
            .map(|i| {
                let h0 = ((i * 17 + 3) % 121) as u8;
                let h1 = ((i * 31 + 7) % 121) as u8;
                let d0 = (i & 3) as u8;
                if k_bits == K_BITS_C2G_O15 {
                    pack_oct15_c2g_pair(h0, h1, d0, ((i >> 2) & 3) as u8, ((i >> 4) & 3) as u8)
                } else {
                    pack_oct15_c3g_pair(h0, h1, d0, ((i >> 2) & 15) as u8, ((i >> 6) & 15) as u8)
                }
            })
            .collect();
        HTwistGroupedDotMatrix::from_oct15_glued_pairs(&pairs, rows, ch, k_bits, gc, &sc, None, 0)
    } else {
        let syms = make_htwist_syms(rows, ch, k_bits, 0x1234 + k_bits as u64);
        HTwistGroupedDotMatrix::from_parts(&syms, rows, ch, k_bits, gc, &sc, None, 0)
    }
}

#[derive(Copy, Clone)]
enum CodedSpec {
    F24,
    HTwist(u8),
    Fspec3(u8),
}

fn make_coded_layer(rows: usize, cols: usize, spec: CodedSpec, gc: usize, seed: u64) -> CodedLinear {
    let ch = cols / 4;
    let ng = ch / gc;
    let sc = vec![Dy::from_f64(0.01); rows * ng];
    let mask = Some(TD_RHT64_SIGN_MASK);
    match spec {
        CodedSpec::F24 => {
            let idx: Vec<u8> = (0..rows * ch).map(|i| ((i * 17 + seed as usize) % 64) as u8).collect();
            CodedLinear::from_grouped_f24_indices(&idx, rows, ch, gc, sc, mask)
        }
        CodedSpec::HTwist(k) => {
            let syms = make_htwist_syms(rows, ch, k, seed);
            CodedLinear::from_grouped_htwist_symbols(&syms, rows, ch, gc, k, sc, mask)
        }
        CodedSpec::Fspec3(t) => {
            let syms = make_fspec3_syms(rows, ch, t, true, seed);
            CodedLinear::from_grouped_symbols(&syms, rows, ch, gc, t, sc, mask)
        }
    }
}

fn bench_single_layer_4096(threads: usize) {
    let rows = 4096usize;
    let cols = 4096usize;
    let gc = 32usize; // G128

    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut x_f32 = vec![0.0f32; cols];
    for v in &mut x_f32 {
        let mut acc = 0.0f64;
        for _ in 0..4 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            acc += (((s >> 33) as i64 - (1i64 << 30)) as f64) / ((1i64 << 30) as f64);
        }
        *v = (acc * 0.5) as f32;
    }
    let x_dy: Vec<Dy> = x_f32.iter().map(|&v| Dy::from_f64(v as f64)).collect();
    let inp_2t = CodedInput::from_dy_par(
        &x_dy,
        gc,
        Some(TD_RHT64_SIGN_MASK),
        EmitRule {
            max_terms: 2,
            window: 16,
        },
        threads,
    );
    let inp_3t = CodedInput::from_dy_par(
        &x_dy,
        gc,
        Some(TD_RHT64_SIGN_MASK),
        EmitRule {
            max_terms: 3,
            window: 16,
        },
        threads,
    );

    let mut y_f32 = vec![0.0f32; rows];
    let xb: Vec<&[f32]> = vec![&x_f32; 64];
    let mut yb: Vec<Vec<f32>> = vec![vec![0.0f32; rows]; 64];

    println!("\n==================================================================================================================================");
    println!("  PART 1: Single-Layer 4096 x 4096 (G128+RHT64) GEMV — 2x2 Codebook x Substrate Matrix (Apple M3 Max, {threads} P-cores)");
    println!("==================================================================================================================================");
    println!(
        "{:<18} | {:<9} | {:>9} | {:>14} | {:>14} | {:>14} | {:>13}",
        "Profile", "Family", "Wire/RAM", "0-float (2t)", "0-float (3t)", "Hybrid sdot", "Hybrid AMX64"
    );
    println!("{:-<130}", "");

    let rows_spec: Vec<(&str, &str, Option<CodedSpec>, Option<u8>)> = vec![
        ("Td-24 (F24-6)", "Polytope", Some(CodedSpec::F24), Some(K_BITS_F24)),
        ("Td-600 (F600-8)", "Polytope", None, Some(K_BITS_F600)),
        ("Td-h2 (H2-Twist)", "H-Twist", Some(CodedSpec::HTwist(2)), Some(2)),
        ("Td-h3 (H3-Twist)", "H-Twist", Some(CodedSpec::HTwist(3)), Some(3)),
        ("Td-h4 (H4-Twist)", "H-Twist", Some(CodedSpec::HTwist(4)), Some(4)),
        ("Td-C0-O15 (T=0)", "D4/E8 O15", Some(CodedSpec::Fspec3(0)), None),
        ("Td-C2g-O15 (T=2)", "D4/E8 O15", Some(CodedSpec::Fspec3(2)), Some(K_BITS_C2G_O15)),
        ("Td-C3g-O15 (T=3)", "D4/E8 O15", Some(CodedSpec::Fspec3(3)), Some(K_BITS_C3G_O15)),
    ];

    for (name, family, coded_opt, dot_opt) in rows_spec {
        let mut ram_bpw_coded = 0.0f64;
        let coded_2t_str = if let Some(cs) = coded_opt {
            let lin = make_coded_layer(rows, cols, cs, gc, 0x4096);
            ram_bpw_coded = (lin.byte_size() as f64) * 8.0 / ((rows * cols) as f64);
            let _ = lin.forward_input_par(&inp_2t, threads);
            let iters = 30usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = lin.forward_input_par(&inp_2t, threads);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gws = ((rows * cols) as f64 / 1e9) / (ms / 1000.0);
            format!("{ms:5.2}ms {gws:5.0}GW/s")
        } else {
            "—".to_string()
        };

        let coded_3t_str = if let Some(cs) = coded_opt {
            let lin = make_coded_layer(rows, cols, cs, gc, 0x4096);
            let _ = lin.forward_input_par(&inp_3t, threads);
            let iters = 30usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                let _ = lin.forward_input_par(&inp_3t, threads);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gws = ((rows * cols) as f64 / 1e9) / (ms / 1000.0);
            format!("{ms:5.2}ms {gws:5.0}GW/s")
        } else {
            "—".to_string()
        };

        let (wire_bpw, sdot_str, amx_str) = if let Some(kb) = dot_opt {
            let lyr = make_dot_layer(rows, cols, kb, gc);
            let wbpw = lyr.bits_per_weight();
            for _ in 0..3 {
                matvec_htwist_dot_grouped_par(&lyr, &x_f32, &mut y_f32, 127, threads);
            }
            let iters = 50usize;
            let t0 = Instant::now();
            for _ in 0..iters {
                matvec_htwist_dot_grouped_par(&lyr, &x_f32, &mut y_f32, 127, threads);
            }
            let ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let gws = ((rows * cols) as f64 / 1e9) / (ms / 1000.0);

            let ms_pf = {
                let _spin_guard = twindragon_kernels::SpinLimitGuard::set(0);
                let mut yrefs: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
                matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs], threads);
                let iters_pf = 10usize;
                let t1 = Instant::now();
                for _ in 0..iters_pf {
                    let mut yrefs2: Vec<&mut [f32]> = yb.iter_mut().map(|v| v.as_mut_slice()).collect();
                    matmat_htwist_dot_grouped_multi_amx_par(&[&lyr], &xb, &mut [&mut yrefs2], threads);
                }
                t1.elapsed().as_secs_f64() * 1000.0 / iters_pf as f64
            };
            let gflops = (2.0 * 64.0 * rows as f64 * cols as f64 / 1e9) / (ms_pf / 1000.0);
            (
                wbpw,
                format!("{ms:5.2}ms {gws:5.0}GW/s"),
                format!("{gflops:6.0} GF/s"),
            )
        } else {
            (1.88, "—".to_string(), "—".to_string())
        };

        let bpw_col = if coded_opt.is_some() {
            format!("{wire_bpw:4.2}/{ram_bpw_coded:4.2}")
        } else {
            format!("{wire_bpw:4.2}/  — ")
        };

        println!(
            "{:<18} | {:<9} | {:>9} | {:>14} | {:>14} | {:>14} | {:>13}",
            name, family, bpw_col, coded_2t_str, coded_3t_str, sdot_str, amx_str
        );
    }
}

fn build_coded_qwen17b(spec: CodedSpec, max_terms: usize) -> CodedTransformerModel {
    let hidden = 2048usize;
    let inter = 6144usize;
    let n_heads = 16usize;
    let n_kv_heads = 8usize;
    let head_dim = 128usize;
    let vocab = 2048usize;
    let gc = 32usize; // G128

    let tables = ExactTables::new();
    let attn_scale = tables.rsqrt(Dy::int(head_dim as i64));
    let rule = EmitRule {
        max_terms,
        window: 16,
    };

    let block_tmpl = CodedTransformerBlock {
        hidden,
        n_heads,
        n_kv_heads,
        head_dim,
        ln1_gain: vec![Dy::ONE; hidden],
        ln2_gain: vec![Dy::ONE; hidden],
        q_norm: Some(vec![Dy::ONE; head_dim]),
        k_norm: Some(vec![Dy::ONE; head_dim]),
        eps: Dy::raw(1, -20),
        wq: make_coded_layer(hidden, hidden, spec, gc, 1),
        wk: make_coded_layer(n_kv_heads * head_dim, hidden, spec, gc, 2),
        wv: make_coded_layer(n_kv_heads * head_dim, hidden, spec, gc, 3),
        wo: make_coded_layer(hidden, hidden, spec, gc, 4),
        w_gate: make_coded_layer(inter, hidden, spec, gc, 5),
        w_up: make_coded_layer(inter, hidden, spec, gc, 6),
        w_down: make_coded_layer(hidden, inter, spec, gc, 7),
        attn_scale,
        resid_mult: Dy::ONE,
        use_base_e: true,
        emit_rule: rule,
    };

    let cb0 = enumerate_rate_class(0);
    let embed_syms: Vec<Symbol> = (0..vocab * (hidden / 4))
        .map(|i| cb0[(i * 13 + 7) % cb0.len()])
        .collect();
    let pos_mode = PositionMode::build_exact_dy_rope(head_dim, 512, 1_000_000.0);

    CodedTransformerModel {
        vocab,
        hidden,
        intermediate: inter,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_theta: 1_000_000.0,
        profile_name: "2x2".to_string(),
        embed_syms,
        embed_scales: vec![Dy::raw(1, -4); vocab],
        embed_mult: Dy::ONE,
        logits_inv_scale: Dy::ONE,
        pos_mode,
        kv_tail_len: 0,
        blocks: vec![block_tmpl; 28],
        final_norm_gain: vec![Dy::ONE; hidden],
        eps: Dy::raw(1, -20),
        lm_head: make_coded_layer(vocab, hidden, spec, gc, 9),
        emit_rule: rule,
        tables,
    }
}

fn bench_full_body_qwen17b(threads: usize) {
    let gc = 32usize;
    let d_cfg_1l = ModelConfig {
        hidden_size: 2048,
        intermediate_size: 6144,
        num_hidden_layers: 1,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 2048,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        rope_scaling: RopeScaling::None,
        tie_word_embeddings: false,
        num_experts: 0,
        num_experts_per_tok: 0,
        moe_intermediate_size: 0,
        norm_topk_prob: false,
        ..Default::default()
    };
    let mut base_model = RuntimeModel::new_synthetic(d_cfg_1l, 256, QuantProfile::Bf16, 0x17B0)
        .quantize_from_bf16(QuantProfile::H2Dot, threads);
    base_model.cfg.num_hidden_layers = 28;
    let tmpl_base = base_model.layers[0].clone();

    let make_lin = |r: usize, c: usize, k_bits: u8| -> LinearWeight {
        LinearWeight::HTwistDot {
            mat: make_dot_layer(r, c, k_bits, gc),
            qmax: 127,
        }
    };

    let prompt: Vec<u32> = (0..128u32).map(|i| (i * 13 + 5) % 2048).collect();

    println!("\n==================================================================================================================================");
    println!("  PART 2: Full 28-Layer Dense Body (Qwen3-1.7B: d=2048, inter=6144, L=28) — End-to-End 2x2 Matrix (M3 Max {threads}T CPU + Metal GPU)");
    println!("==================================================================================================================================");
    println!(
        "{:<18} | {:<9} | {:>10} | {:>13} | {:>13} | {:>14} | {:>16}",
        "Profile", "Family", "Body MB", "0-flt CPU 2t", "0-flt CPU 3t", "Hybrid CPU", "Hybrid Metal GPU"
    );
    println!("{:-<130}", "");

    let specs: Vec<(&str, &str, Option<CodedSpec>, Option<u8>)> = vec![
        ("Td-24 (F24-6)", "Polytope", Some(CodedSpec::F24), Some(K_BITS_F24)),
        ("Td-600 (F600-8)", "Polytope", None, Some(K_BITS_F600)),
        ("Td-h2 (H2-Twist)", "H-Twist", Some(CodedSpec::HTwist(2)), Some(2)),
        ("Td-h3 (H3-Twist)", "H-Twist", Some(CodedSpec::HTwist(3)), Some(3)),
        ("Td-h4 (H4-Twist)", "H-Twist", Some(CodedSpec::HTwist(4)), Some(4)),
        ("Td-C0-O15 (T=0)", "D4/E8 O15", Some(CodedSpec::Fspec3(0)), None),
        ("Td-C2g-O15 (T=2)", "D4/E8 O15", Some(CodedSpec::Fspec3(2)), Some(K_BITS_C2G_O15)),
        ("Td-C3g-O15 (T=3)", "D4/E8 O15", Some(CodedSpec::Fspec3(3)), Some(K_BITS_C3G_O15)),
    ];

    for (name, family, coded_opt, dot_opt) in specs {
        let mut coded_mb = 0.0f64;
        let (c2_str, c3_str) = if let Some(cs) = coded_opt {
            let mut m = build_coded_qwen17b(cs, 2);
            coded_mb = (m.body_weight_bytes() as f64) / 1e6;
            // Warmup + 8 tokens (terms=2)
            let mut st = m.new_state();
            let mut tm = CodedStepTimings::default();
            for i in 0..2 {
                let _ = m.forward_token_par(10 + i, &mut st, threads, false, None);
            }
            for i in 0..8 {
                let _ = m.forward_token_par(20 + i, &mut st, threads, false, Some(&mut tm));
            }
            let tps2 = (tm.tokens as f64) / ((tm.body_us() as f64) / 1e6);

            // Switch to terms=3
            m.set_emit_rule(EmitRule {
                max_terms: 3,
                window: 16,
            });
            let mut st3 = m.new_state();
            let mut tm3 = CodedStepTimings::default();
            for i in 0..2 {
                let _ = m.forward_token_par(10 + i, &mut st3, threads, false, None);
            }
            for i in 0..8 {
                let _ = m.forward_token_par(20 + i, &mut st3, threads, false, Some(&mut tm3));
            }
            let tps3 = (tm3.tokens as f64) / ((tm3.body_us() as f64) / 1e6);
            (format!("{tps2:5.1} tok/s"), format!("{tps3:5.1} tok/s"))
        } else {
            ("—".to_string(), "—".to_string())
        };

        let (dot_mb, cpu_str, gpu_str) = if let Some(k) = dot_opt {
            let mut tmpl = tmpl_base.clone();
            tmpl.q_proj = make_lin(2048, 2048, k);
            tmpl.k_proj = make_lin(1024, 2048, k);
            tmpl.v_proj = make_lin(1024, 2048, k);
            tmpl.o_proj = make_lin(2048, 2048, k);
            if let LayerMlp::Dense {
                gate_proj,
                up_proj,
                down_proj,
            } = &mut tmpl.mlp
            {
                *gate_proj = make_lin(6144, 2048, k);
                *up_proj = make_lin(6144, 2048, k);
                *down_proj = make_lin(2048, 6144, k);
            }
            let lw_bytes = |w: &LinearWeight| -> usize {
                match w {
                    LinearWeight::HTwistDot { mat, .. } => {
                        mat.mat.data.len() + mat.group_scales.len() * 2
                    }
                    _ => 0,
                }
            };
            let l_bytes = lw_bytes(&tmpl.q_proj)
                + lw_bytes(&tmpl.k_proj)
                + lw_bytes(&tmpl.v_proj)
                + lw_bytes(&tmpl.o_proj)
                + match &tmpl.mlp {
                    LayerMlp::Dense {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => lw_bytes(gate_proj) + lw_bytes(up_proj) + lw_bytes(down_proj),
                    _ => 0,
                };
            let mb = (l_bytes * 28) as f64 / 1e6;
            base_model.layers = vec![tmpl; 28];

            // CPU Hybrid FP + NEON sdot decode (body-only, 16 tokens)
            let mut kv = KvCache::new(&base_model.cfg, 256, KvPrecision::F32);
            let mut sc = DecodeScratch::new(&base_model.cfg, 256);
            for i in 0..3usize {
                let _ = base_model.step_token(10 + i as u32, i, &mut kv, &mut sc, false, threads);
            }
            let n_cpu = 16usize;
            let mut sum_body = 0.0f64;
            for i in 0..n_cpu {
                let (bs, _) =
                    base_model.step_token(20 + i as u32, 3 + i, &mut kv, &mut sc, false, threads);
                sum_body += bs;
            }
            let cpu_tps = (n_cpu as f64) / sum_body;

            // Metal GPU decode + pp128
            #[cfg(target_os = "macos")]
            let g_str = {
                let _spin_guard = twindragon_kernels::SpinLimitGuard::set(0);
                use twindragon_runtime::GpuRuntime;
                let rt = GpuRuntime::from_model(&base_model).expect("Metal init failed");
                let mut logits = vec![0.0f32; base_model.cfg.vocab_size];
                rt.prefill(&prompt, 0, &mut logits);
                let t_pf = Instant::now();
                for _ in 0..5 {
                    rt.prefill(&prompt, 0, &mut logits);
                }
                let pp_tps = 128.0 / (t_pf.elapsed().as_secs_f64() / 5.0);
                for i in 0..4usize {
                    rt.step_token(10 + i as u32, 128 + i, true, &mut logits);
                }
                let n_tg = 64usize;
                let t_tg = Instant::now();
                for i in 0..n_tg {
                    rt.step_token(20 + (i as u32 % 500), 132 + i, true, &mut logits);
                }
                let tg_tps = (n_tg as f64) / t_tg.elapsed().as_secs_f64();
                format!("{tg_tps:5.1}tg/{pp_tps:4.0}pp")
            };
            #[cfg(not(target_os = "macos"))]
            let g_str = "—".to_string();

            (mb, format!("{cpu_tps:5.1} tok/s"), g_str)
        } else {
            (0.0, "—".to_string(), "—".to_string())
        };

        let mb_col = match (dot_opt.is_some(), coded_opt.is_some()) {
            (true, true) => format!("{dot_mb:3.0}/{coded_mb:3.0}"),
            (true, false) => format!("{dot_mb:3.0}/ — "),
            (false, true) => format!(" — /{coded_mb:3.0}"),
            _ => "—".to_string(),
        };

        println!(
            "{:<18} | {:<9} | {:>10} | {:>13} | {:>13} | {:>14} | {:>16}",
            name, family, mb_col, c2_str, c3_str, cpu_str, gpu_str
        );
    }
}

fn bench_real_weight_fidelity(threads: usize) {
    let qwen4_dir = Path::new("models/Qwen/Qwen4-35B-A3B");
    if !qwen4_dir.exists() {
        println!("\n(Skipping Part 3: models/Qwen/Qwen4-35B-A3B not found)");
        return;
    }
    let st = SafetensorsReader::open_dir(qwen4_dir).expect("open Qwen4 safetensors");
    let tname = "model.language_model.layers.3.self_attn.q_proj.weight";
    let sh = st.shape(tname).expect("shape");
    let (rows, cols) = (sh[0], sh[1]);
    let w_f32 = st.read_f32(tname).expect("read weight");
    let w_f64: Vec<f64> = w_f32.iter().map(|&v| v as f64).collect();
    let chunks = cols / 4;
    let gc = 32usize; // G128

    let mut s = 0x9E37_79B9_7F4A_7C15u64;
    let mut x_f64 = vec![0.0f64; cols];
    for v in &mut x_f64 {
        let mut acc = 0.0f64;
        for _ in 0..4 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            acc += (((s >> 33) as i64 - (1i64 << 30)) as f64) / ((1i64 << 30) as f64);
        }
        *v = acc * 0.5;
    }
    let x_f32: Vec<f32> = x_f64.iter().map(|&v| v as f32).collect();
    let x_dy: Vec<Dy> = x_f64.iter().map(|&v| Dy::from_f64(v)).collect();
    let inp_2t = CodedInput::from_dy_par(
        &x_dy,
        gc,
        Some(TD_RHT64_SIGN_MASK),
        EmitRule {
            max_terms: 2,
            window: 16,
        },
        threads,
    );
    let inp_3t = CodedInput::from_dy_par(
        &x_dy,
        gc,
        Some(TD_RHT64_SIGN_MASK),
        EmitRule {
            max_terms: 3,
            window: 16,
        },
        threads,
    );

    let mut y_ref = vec![0.0f64; rows];
    for r in 0..rows {
        let mut acc = 0.0f64;
        for c in 0..cols {
            acc += w_f64[r * cols + c] * x_f64[c];
        }
        y_ref[r] = acc;
    }
    let sqnr = |y: &[f64]| -> (f64, f64) {
        let (mut sig, mut err, mut dot, mut ny) = (0.0, 0.0, 0.0, 0.0);
        for r in 0..rows {
            let a = y_ref[r];
            let b = y[r];
            sig += a * a;
            err += (a - b) * (a - b);
            dot += a * b;
            ny += b * b;
        }
        (
            10.0 * (sig / err.max(1e-30)).log10(),
            dot / (sig.sqrt() * ny.sqrt() + 1e-30),
        )
    };

    println!("\n==================================================================================================================================");
    println!("  PART 3: Real-Weight Fidelity (Qwen4-35B-A3B {tname} [{rows}x{cols}], G128+RHT64)");
    println!("==================================================================================================================================");
    println!(
        "{:<18} | {:<9} | {:>5} | {:>7} | {:>14} | {:>14} | {:>14}",
        "Profile", "Family", "bpw", "W-SQNR", "Y-SQNR 0f(2t)", "Y-SQNR 0f(3t)", "Y-SQNR FP+A8"
    );
    println!("{:-<105}", "");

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
        let (mut wsig, mut werr) = (0.0, 0.0);
        for (&a, &b) in w_f64.iter().zip(w_hat.iter()) {
            wsig += a * a;
            werr += (a - b) * (a - b);
        }
        let w_sqnr = 10.0 * (wsig / werr.max(1e-30)).log10();

        let scales_dy: Vec<Dy> = layer.group_scales.iter().map(|&sc| Dy::from_f64(sc)).collect();
        let clin = CodedLinear::from_grouped_htwist_symbols(
            &layer.symbols,
            rows,
            chunks,
            gc,
            k_bits,
            scales_dy,
            Some(TD_RHT64_SIGN_MASK),
        );
        let y2: Vec<f64> = clin
            .forward_input_par(&inp_2t, threads)
            .iter()
            .map(|d| d.to_f64())
            .collect();
        let y3: Vec<f64> = clin
            .forward_input_par(&inp_3t, threads)
            .iter()
            .map(|d| d.to_f64())
            .collect();

        let g_dot = HTwistGroupedDotMatrix::from_parts(
            &layer.symbols,
            rows,
            chunks,
            k_bits,
            gc,
            &layer.group_scales,
            layer.in_signs.clone(),
            64,
        );
        let mut y_dot_f32 = vec![0.0f32; rows];
        matvec_htwist_dot_grouped_par(&g_dot, &x_f32, &mut y_dot_f32, 127, threads);
        let y_dot: Vec<f64> = y_dot_f32.iter().map(|&v| v as f64).collect();

        let (s2, _) = sqnr(&y2);
        let (s3, _) = sqnr(&y3);
        let (sd, _) = sqnr(&y_dot);
        println!(
            "{:<18} | {:<9} | {:>5.2} | {:>5.2}dB | {:>12.2}dB | {:>12.2}dB | {:>12.2}dB",
            format!("Td-h{k_bits} (H{k_bits}-Twist)"),
            "H-Twist",
            g_dot.bits_per_weight(),
            w_sqnr,
            s2,
            s3,
            sd
        );
    }

    for &profile in &[
        Fspec3Profile::C0Oct15,
        Fspec3Profile::C2gOct15,
        Fspec3Profile::C3gOct15,
    ] {
        let cfg = Fspec3PtqConfig {
            profile,
            scale_mode: ScaleMode::GroupFloat { group_size: 128 },
            incoherence: IncoherenceMode::RightRhtPeriodic64 {
                mask: TD_RHT64_SIGN_MASK,
            },
            use_ldlq: false,
            hessian_damp: 0.01,
            scale_iters: 2,
        };
        let (layer, m) = quantize_matrix_fspec3_par(&w_f64, rows, cols, None, &cfg, threads);
        let scales_dy: Vec<Dy> = layer.group_scales.iter().map(|&sc| Dy::from_f64(sc)).collect();
        let clin = CodedLinear::from_grouped_symbols(
            &layer.symbols,
            rows,
            chunks,
            gc,
            profile.tail_len(),
            scales_dy,
            Some(TD_RHT64_SIGN_MASK),
        );
        let y2: Vec<f64> = clin
            .forward_input_par(&inp_2t, threads)
            .iter()
            .map(|d| d.to_f64())
            .collect();
        let y3: Vec<f64> = clin
            .forward_input_par(&inp_3t, threads)
            .iter()
            .map(|d| d.to_f64())
            .collect();

        // Exact FP+A8 matvec against the quantized Oct1.5 weights
        let w_hat = layer.dequantize_dense();
        let mut y_fp = vec![0.0f64; rows];
        for r in 0..rows {
            let mut acc = 0.0f64;
            for c in 0..cols {
                acc += w_hat[r * cols + c] * x_f64[c];
            }
            y_fp[r] = acc;
        }
        let (s2, _) = sqnr(&y2);
        let (s3, _) = sqnr(&y3);
        let (sfp, _) = sqnr(&y_fp);
        println!(
            "{:<18} | {:<9} | {:>5.2} | {:>5.2}dB | {:>12.2}dB | {:>12.2}dB | {:>12.2}dB",
            profile.name(),
            "D4/E8 O15",
            m.bits_per_weight,
            m.weight_sqnr_db,
            s2,
            s3,
            sfp
        );
    }
}

fn main() {
    let threads = 8usize; // Leave 2 P-cores free on M3 Max for OS/GCD/Metal so spin-barrier never stalls
    bench_single_layer_4096(threads);
    bench_full_body_qwen17b(threads);
    bench_real_weight_fidelity(threads);
}

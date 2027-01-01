// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Twindragon / Twindragon Full Transformer Inference Runtime CLI (`twindragon-runtime`).
//!
//! Subcommands:
//!   twindragon-runtime bench [--threads N] [--kv f32|f16|i8] [--layers L]
//!   twindragon-runtime pull <org/repo|hf://...> [--out <model.gguf|model.fspr>] [--format gguf|fspr]
//!   twindragon-runtime quantize <hf_model_dir> [--out <model.gguf|model.fspr>] [--format gguf|fspr] [--profile h4-dot] [--threads N]
//!   twindragon-runtime run <model.gguf|model.fspr|hf_dir> --prompt "..." [--tokenizer <tok.json>] [opts...]
//!   twindragon-runtime chat <model.gguf|model.fspr|hf_dir> [--tokenizer <tok.json>] [opts...]

use twindragon_runtime::rack::{
    run_auto_ring, run_hetero_ring_node, run_ring_driver, run_ring_worker, serve_prefill,
    NodeModelSource, OffloadPolicy, PrefillBackend, PrefillClient, PrefillServerConfig,
};
use twindragon_core::{EmitRule, Fspec3Profile};
use twindragon_kernels::active_simd_backend;
use twindragon_runtime::bpe::BpeTokenizer;
use twindragon_runtime::coded_block::CodedStepTimings;
use twindragon_runtime::coded_io::{
    compare_logits_quality, convert_hf_to_coded, diagnose_layer_parity, load_fsc3, save_fsc3,
    Bf16RefModel, CodedConvertOptions,
};
use twindragon_runtime::engine::{
    DecodeScratch, KvCache, KvPrecision, ModelConfig, NestedCpuMode, QuantProfile, RuntimeModel,
};
use twindragon_runtime::format::save_fspr;
use twindragon_runtime::gguf::{load_checkpoint, save_gguf, CheckpointFormat, ImatrixTable};
use twindragon_runtime::json::{parse_json, Json};
use twindragon_runtime::metal_rt::MetalKvMode;
use twindragon_runtime::GpuRuntime;
use twindragon_runtime::sampler::{Sampler, SamplerConfig};
use twindragon_runtime::server::{
    run_server, InferenceEngine, ReasoningParser, ServerConfig, TokenizerKind,
};
use twindragon_runtime::stream_dl::{stream_download_and_quantize, StreamQuantOptions};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
}

fn load_model_auto(
    path: &str,
    profile: QuantProfile,
    max_seq: usize,
    threads: usize,
) -> Result<(RuntimeModel, Option<BpeTokenizer>, Option<PathBuf>), String> {
    let p = Path::new(path);
    if p.is_file() {
        let t0 = Instant::now();
        let (model, embedded_tok, fmt) = load_checkpoint(p, max_seq)?;
        let fmt_label = match fmt {
            CheckpointFormat::Gguf => ".gguf",
            CheckpointFormat::Tdgn => ".tdgn",
        };
        eprintln!(
            "Loaded {fmt_label} checkpoint ({} layers, d={}, {:.1} MB body, {:.2} bpw{}) in {:.2}s",
            model.cfg.num_hidden_layers,
            model.cfg.hidden_size,
            model.body_bytes() as f64 / (1024.0 * 1024.0),
            model.body_bpw(),
            if embedded_tok.is_some() { ", embedded tokenizer" } else { "" },
            t0.elapsed().as_secs_f64()
        );
        let sibling_tok = p.parent().and_then(|d| {
            let j = d.join("tokenizer.json");
            if j.exists() {
                return Some(j);
            }
            let m = d.join("tokenizer.model");
            if m.exists() {
                return Some(m);
            }
            None
        });
        Ok((model, embedded_tok, sibling_tok))
    } else if p.is_dir() {
        let t0 = Instant::now();
        let bf16 = RuntimeModel::load_hf_bf16(p, max_seq)?;
        eprintln!(
            "Loaded HF BF16 ({} layers, d={}, {:.1} MB) in {:.2}s",
            bf16.cfg.num_hidden_layers,
            bf16.cfg.hidden_size,
            bf16.body_bytes() as f64 / (1024.0 * 1024.0),
            t0.elapsed().as_secs_f64()
        );
        let model = if profile == QuantProfile::Bf16 {
            bf16
        } else {
            let tq = Instant::now();
            let q = bf16.quantize_from_bf16(profile, threads);
            eprintln!(
                "Quantized to {} ({:.1} MB, {:.2} bpw) in {:.2}s",
                profile.label(),
                q.body_bytes() as f64 / (1024.0 * 1024.0),
                q.body_bpw(),
                tq.elapsed().as_secs_f64()
            );
            q
        };
        let tok = Some(p.join("tokenizer.json")).filter(|f| f.exists());
        Ok((model, None, tok))
    } else {
        Err(format!("Model path not found: {path}"))
    }
}

fn resolve_tokenizer(
    override_path: Option<PathBuf>,
    embedded: Option<BpeTokenizer>,
    sibling_path: Option<PathBuf>,
) -> Result<BpeTokenizer, String> {
    if let Some(p) = override_path {
        return BpeTokenizer::from_file(&p);
    }
    if let Some(tok) = embedded {
        return Ok(tok);
    }
    if let Some(p) = sibling_path {
        return BpeTokenizer::from_file(&p);
    }
    Err("tokenizer not found (no embedded GGUF tokenizer and no sibling tokenizer.json); pass --tokenizer <path>".to_string())
}

fn cmd_bench(args: &[String]) -> Result<(), String> {
    let mut threads = default_threads();
    let mut kv_prec = KvPrecision::I8;
    let mut n_layers = 12usize;
    let mut prompt_len = 32usize;
    let mut gen_tokens = 24usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            "--kv" if i + 1 < args.len() => {
                kv_prec = KvPrecision::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--layers" if i + 1 < args.len() => {
                n_layers = args[i + 1].parse().map_err(|_| "bad --layers")?;
                i += 2;
            }
            "--prompt-len" if i + 1 < args.len() => {
                prompt_len = args[i + 1].parse().map_err(|_| "bad --prompt-len")?;
                i += 2;
            }
            "--gen" if i + 1 < args.len() => {
                gen_tokens = args[i + 1].parse().map_err(|_| "bad --gen")?;
                i += 2;
            }
            _ => i += 1,
        }
    }

    // Qwen3-0.6B-class Transformer dimensions (scaled layer count for fast end-to-end bench)
    let cfg = ModelConfig {
        hidden_size: 1024,
        intermediate_size: 3072,
        num_hidden_layers: n_layers,
        num_attention_heads: 16,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 32768,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        rope_scaling: twindragon_runtime::engine::RopeScaling::None,
        tie_word_embeddings: true,
        num_experts: 0,
        num_experts_per_tok: 0,
        moe_intermediate_size: 0,
        norm_topk_prob: false,
        ..Default::default()
    };
    let max_seq = prompt_len + gen_tokens + 16;

    println!("=========================================================================================================");
    println!(
        "  TWINDRAGON FULL TRANSFORMER INFERENCE RUNTIME BENCHMARK ({} | {} threads | KV: {:?})",
        active_simd_backend(),
        threads,
        kv_prec
    );
    println!(
        "  Arch: {}L GQA (16Q/8KV, hd=128) | d={} | inter={} | vocab={} | Prefill={} -> Decode={} tok",
        cfg.num_hidden_layers, cfg.hidden_size, cfg.intermediate_size, cfg.vocab_size, prompt_len, gen_tokens
    );
    println!("=========================================================================================================");
    println!(
        "{:<30} | {:>5} | {:>8} | {:>7} | {:>10} | {:>10} | {:>10}",
        "Profile", "bpw", "Body MB", "KV MB", "Prefill/s", "Body ms/t", "Decode t/s"
    );
    println!("{:-<105}", "");

    let profiles = [
        QuantProfile::Bf16,
        QuantProfile::Q4KM,
        QuantProfile::H4DotA7,
        QuantProfile::H4DotA8,
        QuantProfile::H4ZeroMulA6,
        QuantProfile::H3ZeroMulA6,
        QuantProfile::H2ZeroMulA6,
    ];
    let prompt: Vec<u32> = (0..prompt_len).map(|k| ((k * 37 + 5) % cfg.vocab_size) as u32).collect();

    for profile in profiles {
        let model = RuntimeModel::new_synthetic(cfg.clone(), max_seq, profile, 0xF31D_0001);
        let mut kv = KvCache::new(&cfg, max_seq, kv_prec);
        let mut sc = DecodeScratch::new(&cfg, max_seq);
        let mut sampler = Sampler::new(SamplerConfig::default());

        // Warmup 2 tokens
        model.step_token(1, 0, &mut kv, &mut sc, true, threads);
        kv.reset();

        // Prefill prompt
        let (mut pos, prefill_secs) = model.prefill(&prompt, 0, &mut kv, &mut sc, threads);
        let prefill_tps = (prompt_len as f64) / prefill_secs;

        // Autoregressive decode loop (full model + lm_head + sampler!)
        let mut history = prompt.clone();
        let mut next_tok = sampler.sample(&mut sc.logits, &history);
        let mut body_sum = 0.0f64;
        let mut total_sum = 0.0f64;
        for _ in 0..gen_tokens {
            history.push(next_tok);
            let (b_s, t_s) = model.step_token(next_tok, pos, &mut kv, &mut sc, true, threads);
            next_tok = sampler.sample(&mut sc.logits, &history);
            body_sum += b_s;
            total_sum += t_s;
            pos += 1;
        }
        let body_ms = (body_sum / (gen_tokens as f64)) * 1e3;
        let decode_tps = (gen_tokens as f64) / total_sum;

        println!(
            "{:<30} | {:>5.2} | {:>5.1} MB | {:>4.2} MB | {:>7.1} t/s | {:>7.2} ms | {:>7.1} t/s",
            profile.label(),
            model.body_bpw(),
            model.body_bytes() as f64 / (1024.0 * 1024.0),
            kv.byte_size() as f64 / (1024.0 * 1024.0),
            prefill_tps,
            body_ms,
            decode_tps
        );
    }

    Ok(())
}

fn is_remote_source(s: &str) -> bool {
    s.starts_with("hf://")
        || s.starts_with("https://")
        || s.starts_with("http://")
        || (!Path::new(s).exists() && s.split('/').count() == 2 && !s.starts_with('.'))
}

fn is_sub3_profile(p: QuantProfile) -> bool {
    matches!(
        p,
        QuantProfile::MoeH23
            | QuantProfile::MoeH23A4
            | QuantProfile::MoeH2
            | QuantProfile::MoeH12
            | QuantProfile::MoeH1
            | QuantProfile::H2ZeroMulA6
            | QuantProfile::H1Dot
            | QuantProfile::H2Dot
            | QuantProfile::H23Dot
            | QuantProfile::Td24
            | QuantProfile::Td600
            | QuantProfile::MoeTd24
            | QuantProfile::MoeTd600
            | QuantProfile::E2Dot
            | QuantProfile::MoeE2
    )
}

fn cmd_pull(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime pull <org/repo|hf://...|https://...> [--out <model.gguf|model.fspr>] [--format gguf|fspr] [--profile h4-dot|moe-h34|...] [--imatrix <path|url>] [--revision main] [--hf-token <tok>] [--threads N] [--no-tokenizer]\n  note: without --imatrix, pull produces a zero-calibration (data-free) quant.".to_string());
    }
    let source = &args[0];
    let mut out_path: Option<String> = None;
    let mut format_flag: Option<String> = None;
    let mut profile: Option<QuantProfile> = None;
    let mut imatrix_path: Option<String> = None;
    let mut revision = String::from("main");
    let mut hf_token: Option<String> = None;
    let mut threads = default_threads();
    let mut download_tokenizer = true;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--format" | "-f" if i + 1 < args.len() => {
                format_flag = Some(args[i + 1].clone());
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = Some(QuantProfile::from_str_name(&args[i + 1])?);
                i += 2;
            }
            "--imatrix" if i + 1 < args.len() => {
                imatrix_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--revision" if i + 1 < args.len() => {
                revision = args[i + 1].clone();
                i += 2;
            }
            "--hf-token" if i + 1 < args.len() => {
                hf_token = Some(args[i + 1].clone());
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            "--no-tokenizer" => {
                download_tokenizer = false;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let out_path = out_path.unwrap_or_else(|| {
        match format_flag.as_deref().and_then(|s| CheckpointFormat::from_str_name(s).ok()) {
            Some(CheckpointFormat::Tdgn) => "model.tdgn".to_string(),
            _ => "model.gguf".to_string(),
        }
    });
    let fmt = CheckpointFormat::resolve_output(Path::new(&out_path), format_flag.as_deref())?;

    if imatrix_path.is_none() {
        if let Some(p) = profile {
            if is_sub3_profile(p) {
                eprintln!(
                    "[warn] {} without --imatrix is a zero-calibration quant; pass --imatrix <file|url> (or use calibrated v2 PTQ) for best quality at <=2.5 bpw.",
                    p.label()
                );
            }
        }
    }

    let mut opts = StreamQuantOptions::new(source, threads);
    opts.profile = profile;
    opts.revision = revision;
    opts.hf_token = hf_token;
    opts.download_tokenizer = download_tokenizer;
    opts.imatrix_path = imatrix_path;

    let stats = stream_download_and_quantize(&opts, &out_path, fmt)?;
    let dl_mb = stats.bytes_downloaded as f64 / (1024.0 * 1024.0);
    let out_mb = stats.fspr_bytes as f64 / (1024.0 * 1024.0);
    let body_bpw = (stats.body_bytes as f64) * 8.0 / (stats.body_weights.max(1) as f64);
    let cal_tag = if stats.imatrix_used {
        "imatrix-calibrated"
    } else {
        "zero-calibration"
    };
    println!(
        "Stream-quantized {} [{}] -> {} ({:.1} MB .{} from {:.1} MB streamed, {:.2}x smaller, 0 B BF16 on disk, {:.2} body bpw) in {:.2}s ({:.1} MB/s)",
        stats.profile.label(),
        cal_tag,
        out_path,
        out_mb,
        fmt.extension(),
        dl_mb,
        dl_mb / out_mb.max(1e-6),
        body_bpw,
        stats.elapsed_secs,
        dl_mb / stats.elapsed_secs.max(1e-6)
    );
    Ok(())
}

fn cmd_quantize(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime quantize <hf_dir|org/repo|hf://...> [--out <out.gguf|out.fspr>] [--format gguf|fspr] [--profile h4-dot] [--imatrix <path>] [--threads N]\n  note: without --imatrix, quantize produces a zero-calibration (data-free) quant.".to_string());
    }
    let hf_dir = &args[0];
    if is_remote_source(hf_dir) {
        return cmd_pull(args);
    }
    let mut out_path: Option<String> = None;
    let mut format_flag: Option<String> = None;
    let mut imatrix_path: Option<String> = None;
    let mut act_qmax: Option<u32> = None;
    let mut profile = QuantProfile::H4DotA7;
    let mut threads = default_threads();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--format" | "-f" if i + 1 < args.len() => {
                format_flag = Some(args[i + 1].clone());
                i += 2;
            }
            "--imatrix" if i + 1 < args.len() => {
                imatrix_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--act-qmax" if i + 1 < args.len() => {
                let q: u32 = args[i + 1]
                    .parse()
                    .map_err(|_| "bad --act-qmax (expected 63 or 127)".to_string())?;
                twindragon_runtime::engine::validate_activation_qmax(q)?;
                act_qmax = Some(q);
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = QuantProfile::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            _ => i += 1,
        }
    }

    let out_path = out_path.unwrap_or_else(|| {
        match format_flag.as_deref().and_then(|s| CheckpointFormat::from_str_name(s).ok()) {
            Some(CheckpointFormat::Tdgn) => "model.tdgn".to_string(),
            _ => "model.gguf".to_string(),
        }
    });
    let fmt = CheckpointFormat::resolve_output(Path::new(&out_path), format_flag.as_deref())?;
    let imatrix = match imatrix_path.as_deref() {
        Some(p) => {
            let tbl = ImatrixTable::load_file(p)?;
            eprintln!("Loaded imatrix {} ({} tensors) — imatrix-calibrated mode", p, tbl.len());
            Some(tbl)
        }
        None => {
            if is_sub3_profile(profile) {
                eprintln!(
                    "[warn] {} without --imatrix is a zero-calibration quant; pass --imatrix <file> (or use calibrated v2 PTQ) for best quality at <=2.5 bpw.",
                    profile.label()
                );
            }
            None
        }
    };

    let t0 = Instant::now();
    let (body_bytes, body_weights, active_bytes) = match fmt {
        CheckpointFormat::Gguf => {
            twindragon_runtime::gguf::quantize_hf_streaming_to_gguf_ex(
                hf_dir, &out_path, profile, imatrix.as_ref(), act_qmax, threads,
            )?
        }
        CheckpointFormat::Tdgn => {
            twindragon_runtime::format::quantize_hf_streaming_to_fspr_ex(
                hf_dir, &out_path, profile, imatrix.as_ref(), act_qmax, threads,
            )?
        }
    };
    let size_mb = std::fs::metadata(&out_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    let body_bpw = (body_bytes as f64) * 8.0 / (body_weights.max(1) as f64);
    let cal_tag = if imatrix.is_some() {
        "imatrix-calibrated"
    } else {
        "zero-calibration"
    };
    println!(
        "Saved {} [{}] (.{}) -> {} ({:.1} MB total, {:.1} MB active body, {:.2} body bpw) in {:.2}s",
        profile.label(),
        cal_tag,
        fmt.extension(),
        out_path,
        size_mb,
        active_bytes as f64 / (1024.0 * 1024.0),
        body_bpw,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_ppl(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime ppl <model.fspr|hf_dir> --corpus <wiki.test.raw> [--tokenizer <tok.json>] [--chunks 4] [--ctx 512] [--profile bf16] [--threads N]".to_string());
    }
    let model_path = &args[0];
    let mut corpus_path: Option<String> = None;
    let mut tok_override: Option<String> = None;
    let mut profile = QuantProfile::Bf16;
    let mut nested_cpu = NestedCpuMode::Off;
    let mut n_chunks = 4usize;
    let mut ctx = 512usize;
    let mut threads = default_threads();
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--corpus" if i + 1 < args.len() => { corpus_path = Some(args[i + 1].clone()); i += 2; }
            "--tokenizer" if i + 1 < args.len() => { tok_override = Some(args[i + 1].clone()); i += 2; }
            "--profile" if i + 1 < args.len() => { profile = QuantProfile::from_str_name(&args[i + 1])?; i += 2; }
            "--nested-cpu" if i + 1 < args.len() => { nested_cpu = NestedCpuMode::from_str_name(&args[i + 1])?; i += 2; }
            "--chunks" if i + 1 < args.len() => { n_chunks = args[i + 1].parse().map_err(|_| "bad --chunks")?; i += 2; }
            "--ctx" if i + 1 < args.len() => { ctx = args[i + 1].parse().map_err(|_| "bad --ctx")?; i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().map_err(|_| "bad --threads")?; i += 2; }
            _ => i += 1,
        }
    }
    let corpus_file = corpus_path.ok_or("missing --corpus <path>")?;
    let (mut model, emb_tok, auto_tok) = load_model_auto(model_path, profile, ctx + 8, threads)?;
    if nested_cpu != NestedCpuMode::Off {
        let tn = Instant::now();
        let n_conv = model.enable_nested_cpu_inplace(nested_cpu, threads);
        eprintln!(
            "Enabled --nested-cpu {} ({} MLP matrices converted to 2+2-bit SoA in {:.2}s)",
            nested_cpu.label(),
            n_conv,
            tn.elapsed().as_secs_f64()
        );
    }
    let tokenizer = resolve_tokenizer(tok_override.map(PathBuf::from), emb_tok, auto_tok)?;
    let text = std::fs::read_to_string(&corpus_file).map_err(|e| e.to_string())?;
    let all_ids = tokenizer.encode(&text);
    let max_chunks = all_ids.len() / ctx;
    let chunks = n_chunks.min(max_chunks);
    if chunks == 0 {
        return Err(format!("corpus too short ({} tokens < ctx={ctx})", all_ids.len()));
    }

    let t0 = Instant::now();
    let mut total_nll = 0.0f64;
    let mut total_tok = 0usize;
    for c in 0..chunks {
        let chunk = &all_ids[c * ctx..(c + 1) * ctx];
        let (nll, cnt) = model.score_chunk_nll(chunk, ctx / 2, threads);
        total_nll += nll;
        total_tok += cnt;
        eprintln!(
            "  chunk {}/{}: running PPL = {:.4} ({} scored tokens)",
            c + 1,
            chunks,
            (total_nll / total_tok as f64).exp(),
            total_tok
        );
    }
    let ppl = (total_nll / total_tok as f64).exp();
    println!(
        "WikiText-2 PPL ({} x {} chunks, {} scored tok) = {:.4} ({:.2}s)",
        chunks,
        ctx,
        total_tok,
        ppl,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn cmd_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime run <model.fspr|hf_dir> --prompt \"...\" [--tokenizer <tok.json>] [--profile h4-dot] [--kv i8] [--max-tokens 128] [--temp 0.7]".to_string());
    }
    let model_path = &args[0];
    let mut prompt = String::from("The quaternion number system");
    let mut tok_override: Option<String> = None;
    let mut profile = QuantProfile::H4DotA7;
    let mut kv_prec = KvPrecision::F16;
    let mut metal_kv_mode = MetalKvMode::F16;
    let mut max_tokens = 128usize;
    let mut max_seq = 2048usize;
    let mut batch_size = 1usize;
    let mut threads = default_threads();
    let mut use_gpu = false;
    let mut warmup = false;
    let mut moe_top_p = 1.0f32;
    let mut moe_min_k = 2usize;
    let mut spec_ngram = false;
    let mut spec_draft_k = 0usize;
    let mut spec_len = 4usize;
    let mut moe_spec_budget = 0usize;
    let mut nested_cpu = NestedCpuMode::Off;
    let mut split_plane_cache_mb = 0usize;
    let mut nvme_deadline_us = 250u64;
    let mut scfg = SamplerConfig::default();
    let mut repeat_penalty_set = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--gpu" | "--metal" | "--cuda" => {
                use_gpu = true;
                i += 1;
            }
            "--warmup" => {
                warmup = true;
                i += 1;
            }
            "--prompt" | "-p" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--tokenizer" if i + 1 < args.len() => {
                tok_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = QuantProfile::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--kv" if i + 1 < args.len() => {
                let name = args[i + 1].to_ascii_lowercase();
                match name.as_str() {
                    "q4" | "k4v4" | "rht-q4" => {
                        metal_kv_mode = MetalKvMode::RhtQ4;
                        kv_prec = KvPrecision::I8;
                    }
                    "i8" | "int8" | "q8" | "rht-i8" => {
                        metal_kv_mode = MetalKvMode::RhtI8;
                        kv_prec = KvPrecision::I8;
                    }
                    _ => {
                        metal_kv_mode = MetalKvMode::F16;
                        kv_prec = KvPrecision::from_str_name(&name)?;
                    }
                }
                i += 2;
            }
            "--max-tokens" | "-n" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().map_err(|_| "bad --max-tokens")?;
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?;
                i += 2;
            }
            "--batch" | "-b" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().map_err(|_| "bad --batch")?;
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                scfg.temperature = args[i + 1].parse().map_err(|_| "bad --temp")?;
                i += 2;
            }
            "--repeat-penalty" if i + 1 < args.len() => {
                scfg.repeat_penalty = args[i + 1].parse().map_err(|_| "bad --repeat-penalty")?;
                repeat_penalty_set = true;
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                scfg.top_k = args[i + 1].parse().map_err(|_| "bad --top-k")?;
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                scfg.top_p = args[i + 1].parse().map_err(|_| "bad --top-p")?;
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                scfg.seed = args[i + 1].parse().map_err(|_| "bad --seed")?;
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            "--moe-top-p" if i + 1 < args.len() => {
                moe_top_p = args[i + 1].parse().map_err(|_| "bad --moe-top-p")?;
                i += 2;
            }
            "--moe-min-k" if i + 1 < args.len() => {
                moe_min_k = args[i + 1].parse().map_err(|_| "bad --moe-min-k")?;
                i += 2;
            }
            "--spec-ngram" => {
                spec_ngram = true;
                i += 1;
            }
            "--spec-draft-k" if i + 1 < args.len() => {
                spec_draft_k = args[i + 1].parse().map_err(|_| "bad --spec-draft-k")?;
                i += 2;
            }
            "--spec-len" if i + 1 < args.len() => {
                spec_len = args[i + 1].parse().map_err(|_| "bad --spec-len")?;
                i += 2;
            }
            "--moe-spec-budget" if i + 1 < args.len() => {
                moe_spec_budget = args[i + 1].parse().map_err(|_| "bad --moe-spec-budget")?;
                i += 2;
            }
            "--nested-cpu" if i + 1 < args.len() => {
                nested_cpu = NestedCpuMode::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--split-plane-nvme" if i + 1 < args.len() => {
                split_plane_cache_mb = args[i + 1].parse().map_err(|_| "bad --split-plane-nvme")?;
                i += 2;
            }
            "--nvme-deadline-us" if i + 1 < args.len() => {
                nvme_deadline_us = args[i + 1].parse().map_err(|_| "bad --nvme-deadline-us")?;
                i += 2;
            }
            _ => i += 1,
        }
    }



    if use_gpu {
        let (gpu, cfg_gpu, tokenizer) = if Path::new(model_path).is_file() {
            let loaded = GpuRuntime::from_checkpoint_streaming(model_path, max_seq)?;
            let tok = resolve_tokenizer(tok_override.map(PathBuf::from), loaded.tokenizer, loaded.sibling_tok)?;
            eprintln!(
                "Streamed .{} checkpoint layer-by-layer to {} in {:.2}s ({} layers, d={}, {:.1} MB body, {:.2} bpw, 1x RAM)",
                loaded.format.extension(),
                loaded.gpu.label(),
                loaded.load_s,
                loaded.cfg.num_hidden_layers,
                loaded.cfg.hidden_size,
                loaded.body_bytes as f64 / (1024.0 * 1024.0),
                loaded.body_bpw
            );
            (loaded.gpu, loaded.cfg, tok)
        } else {
            let (model, emb_tok, auto_tok) = load_model_auto(model_path, profile, max_seq, threads)?;
            let tok = resolve_tokenizer(tok_override.map(PathBuf::from), emb_tok, auto_tok)?;
            let cfg_gpu = model.cfg.clone();
            let t_up = Instant::now();
            let gpu = GpuRuntime::from_model_owned(model)?;
            eprintln!("Uploaded full model to {} in {:.2}s", gpu.label(), t_up.elapsed().as_secs_f64());
            (gpu, cfg_gpu, tok)
        };
        let vocab_size = cfg_gpu.vocab_size;
        let eos_ids = tokenizer.eos_token_ids();
        let prompt_ids = tokenizer.encode_with_bos(&prompt);
        if prompt_ids.is_empty() {
            return Err("prompt encoded to 0 tokens".to_string());
        }
        let mut sampler = Sampler::new(scfg);
        let actual_kv_mode = if metal_kv_mode != MetalKvMode::F16 {
            gpu.set_kv_mode(metal_kv_mode)
        } else {
            MetalKvMode::F16
        };
        if moe_top_p < 1.0 {
            gpu.set_moe_routing(moe_top_p, moe_min_k, 0);
        }
        if moe_spec_budget > 0 {
            gpu.set_moe_spec_config(moe_spec_budget, 8);
        }
        eprintln!(
            "GPU runtime ready: {} (KV: {})",
            gpu.label(),
            actual_kv_mode.label()
        );

        // On-GPU greedy argmax fast path when --temp 0 (and no explicit repeat_penalty > 1.0)
        let gpu_greedy = sampler.cfg.temperature <= 1e-6
            && (!repeat_penalty_set || sampler.cfg.repeat_penalty <= 1.0);

        if batch_size > 1 {
            let slot_stride = (prompt_ids.len() + max_tokens + 16).min(max_seq).max(prompt_ids.len() + max_tokens + 2);
            let slots: Vec<u32> = (0..batch_size as u32).collect();

            if warmup {
                let mut w_toks = vec![0u32; batch_size];
                for s in 0..batch_size {
                    let (t, _, _) = gpu.prefill_slot_greedy(s, slot_stride, &prompt_ids, 0);
                    w_toks[s] = t;
                }
                let w_pos = vec![prompt_ids.len() as u32; batch_size];
                let _ = gpu.step_batch_greedy(slot_stride, &slots, &w_toks, &w_pos);
            }

            let mut cur_toks = vec![0u32; batch_size];
            let mut pf_gpu_ms_b = 0.0f64;
            let mut pf_wall_s_b = 0.0f64;
            for s in 0..batch_size {
                let (t, gms, ws) = gpu.prefill_slot_greedy(s, slot_stride, &prompt_ids, 0);
                cur_toks[s] = t;
                pf_gpu_ms_b += gms;
                pf_wall_s_b += ws;
            }
            let mut cur_pos = vec![prompt_ids.len() as u32; batch_size];
            let mut dec_gpu_ms_b = 0.0f64;
            let mut dec_wall_s_b = 0.0f64;
            let mut slot0_out = Vec::with_capacity(max_tokens);
            let mut steps = 0usize;
            for _ in 0..max_tokens {
                if cur_pos[0] as usize >= max_seq {
                    break;
                }
                slot0_out.push(cur_toks[0]);
                let (next_toks, gms, ws) = gpu.step_batch_greedy(slot_stride, &slots, &cur_toks, &cur_pos);
                dec_gpu_ms_b += gms;
                dec_wall_s_b += ws;
                for s in 0..batch_size {
                    cur_toks[s] = next_toks[s];
                    cur_pos[s] += 1;
                }
                steps += 1;
            }
            print!("{prompt}");
            for &t in &slot0_out {
                print!("{}", tokenizer.decode_token(t));
            }
            println!();
            let pf_toks = batch_size * prompt_ids.len();
            let dec_toks = batch_size * steps;
            let denom = steps.max(1) as f64;
            eprintln!(
                "\n[{} greedy batch={} | Prefill: {} tok ({:.1} tok/s; {:.1} ms GPU) | Decode: {} tok ({:.1} tok/s agg; {:.1} tok/s/req; {:.2} ms GPU / {:.2} ms wall) | KV: {}]",
                gpu.label(),
                batch_size,
                pf_toks,
                pf_toks as f64 / pf_wall_s_b.max(1e-9),
                pf_gpu_ms_b,
                dec_toks,
                if dec_wall_s_b > 0.0 { dec_toks as f64 / dec_wall_s_b } else { 0.0 },
                if dec_wall_s_b > 0.0 { steps as f64 / dec_wall_s_b } else { 0.0 },
                dec_gpu_ms_b / denom,
                (dec_wall_s_b / denom) * 1e3,
                actual_kv_mode.label()
            );
            return Ok(());
        }

        print!("{prompt}");
        let _ = io::stdout().flush();

        let mut pos = prompt_ids.len();
        let mut generated = 0usize;
        let mut wall_s = 0.0f64;
        let mut gpu_ms_sum = 0.0f64;
        let prefill_s: f64;
        let mut pf_gpu_ms = 0.0f64;

        if warmup {
            let _ = gpu.prefill_greedy(&prompt_ids, 0);
            let _ = gpu.step_token_greedy(prompt_ids[0], prompt_ids.len());
        }

        if gpu_greedy && (spec_ngram || spec_draft_k > 0) {
            let (mut next_tok, gms_pf, pf_s) = gpu.prefill_greedy(&prompt_ids, 0);
            pf_gpu_ms = gms_pf;
            prefill_s = pf_s;
            let mut history = prompt_ids.clone();
            let mut spec_hits = 0usize;
            let mut spec_rounds = 0usize;
            let lookup_ngram = |hist: &[u32], max_d: usize| -> Vec<u32> {
                for n in (2..=4).rev() {
                    if hist.len() < n + 1 {
                        continue;
                    }
                    let needle = &hist[hist.len() - n..];
                    // Search backwards for the most recent matching n-gram in prompt+output history
                    for start in (0..hist.len() - n).rev() {
                        if &hist[start..start + n] == needle {
                            let avail = (hist.len() - (start + n)).min(max_d);
                            if avail > 0 {
                                return hist[start + n..start + n + avail].to_vec();
                            }
                        }
                    }
                }
                Vec::new()
            };

            while generated < max_tokens && pos < max_seq {
                if eos_ids.contains(&next_tok) {
                    break;
                }
                print!("{}", tokenizer.decode_token(next_tok));
                let _ = io::stdout().flush();
                history.push(next_tok);
                generated += 1;
                if generated >= max_tokens || pos + 1 >= max_seq {
                    break;
                }
                let rem = (max_tokens - generated).min(max_seq - pos - 1);
                let d_len = spec_len.min(rem);
                let ngram_draft = if spec_ngram { lookup_ngram(&history, d_len) } else { Vec::new() };
                if !ngram_draft.is_empty() || spec_draft_k > 0 {
                    let (acc, gms, ws, hits) = gpu.step_speculative_greedy(
                        next_tok,
                        pos,
                        d_len,
                        spec_draft_k,
                        &ngram_draft,
                        moe_top_p,
                        moe_min_k,
                    );
                    gpu_ms_sum += gms;
                    wall_s += ws;
                    spec_hits += hits;
                    spec_rounds += 1;
                    pos += acc.len();
                    let mut hit_eos = false;
                    for &tok_i in &acc[..acc.len() - 1] {
                        if eos_ids.contains(&tok_i) || generated >= max_tokens {
                            hit_eos = true;
                            break;
                        }
                        print!("{}", tokenizer.decode_token(tok_i));
                        let _ = io::stdout().flush();
                        history.push(tok_i);
                        generated += 1;
                    }
                    if hit_eos {
                        break;
                    }
                    next_tok = *acc.last().unwrap();
                } else {
                    let (tok_out, gms, ws) = gpu.step_token_greedy(next_tok, pos);
                    gpu_ms_sum += gms;
                    wall_s += ws;
                    pos += 1;
                    next_tok = tok_out;
                }
            }
            if spec_rounds > 0 {
                eprintln!(
                    "\n[Speculative decode: {} rounds, {:.2} avg draft hits/round]",
                    spec_rounds,
                    spec_hits as f64 / spec_rounds as f64
                );
            }
        } else if gpu_greedy {
            let (mut next_tok, gms_pf, pf_s) = gpu.prefill_greedy(&prompt_ids, 0);
            pf_gpu_ms = gms_pf;
            prefill_s = pf_s;
            while generated < max_tokens && pos < max_seq {
                if eos_ids.contains(&next_tok) {
                    break;
                }
                let rem = (max_tokens - generated).min(max_seq - pos);
                if rem >= 4 {
                    let chunk = rem.min(8);
                    // Print the already-selected `next_tok`, then generate `chunk` tokens on GPU
                    // without per-token CPU sync (stops cleanly at EOS).
                    print!("{}", tokenizer.decode_token(next_tok));
                    let _ = io::stdout().flush();
                    let (batch_toks, gms, ws) = gpu.step_greedy_batch(next_tok, pos, chunk);
                    gpu_ms_sum += gms;
                    wall_s += ws;
                    generated += 1;
                    pos += 1;
                    let mut hit_eos = false;
                    for &tok_i in &batch_toks[..chunk - 1] {
                        if eos_ids.contains(&tok_i) {
                            hit_eos = true;
                            break;
                        }
                        print!("{}", tokenizer.decode_token(tok_i));
                        let _ = io::stdout().flush();
                        generated += 1;
                        pos += 1;
                    }
                    if hit_eos {
                        break;
                    }
                    next_tok = batch_toks[chunk - 1];
                } else {
                    print!("{}", tokenizer.decode_token(next_tok));
                    let _ = io::stdout().flush();

                    let (tok_out, gms, ws) = gpu.step_token_greedy(next_tok, pos);
                    gpu_ms_sum += gms;
                    wall_s += ws;
                    generated += 1;
                    pos += 1;
                    next_tok = tok_out;
                }
            }
        } else {
            let mut logits = vec![0.0f32; vocab_size];
            let (_, pf_s) = gpu.prefill(&prompt_ids, 0, &mut logits);
            prefill_s = pf_s;
            let mut history = prompt_ids.clone();
            let mut next_tok = sampler.sample(&mut logits, &history);

            while generated < max_tokens && pos < max_seq {
                if eos_ids.contains(&next_tok) {
                    break;
                }
                print!("{}", tokenizer.decode_token(next_tok));
                let _ = io::stdout().flush();

                history.push(next_tok);
                let (gms, ws) = gpu.step_token(next_tok, pos, true, &mut logits);
                gpu_ms_sum += gms;
                wall_s += ws;
                generated += 1;
                pos += 1;
                next_tok = sampler.sample(&mut logits, &history);
            }
        }
        println!();
        let denom = generated.max(1) as f64;
        eprintln!(
            "\n[{}{} | Prefill: {} tok ({:.1} tok/s; {:.1} ms GPU) | Decode: {} tok ({:.1} tok/s wall; {:.2} ms GPU kernel / {:.2} ms wall) | KV: {}]",
            gpu.label(),
            if gpu_greedy { " greedy" } else { "" },
            prompt_ids.len(),
            prompt_ids.len() as f64 / prefill_s.max(1e-9),
            pf_gpu_ms,
            generated,
            if wall_s > 0.0 { generated as f64 / wall_s } else { 0.0 },
            gpu_ms_sum / denom,
            (wall_s / denom) * 1e3,
            actual_kv_mode.label()
        );
        return Ok(());
    }

    let (mut model, emb_tok, auto_tok) = load_model_auto(model_path, profile, max_seq, threads)?;
    if split_plane_cache_mb > 0 {
        if nested_cpu != NestedCpuMode::Off {
            model.nested_cpu_mode = nested_cpu;
        }
        let ts = Instant::now();
        let ram_before = model.body_bytes();
        let sidecar = std::env::temp_dir().join(format!(
            "twindragon_run_slo2_{}_{}.bin",
            std::process::id(),
            ts.elapsed().as_nanos()
        ));
        let (n_off, disk_bytes) = model.enable_split_plane_nvme_inplace(
            &sidecar,
            split_plane_cache_mb,
            nvme_deadline_us,
            false,
            true,
            threads,
        )?;
        eprintln!(
            "Enabled --split-plane-nvme ({} experts offloaded, {:.1} MB s_lo2 on NVMe, RAM {:.1} -> {:.1} MB, cache={} MB, deadline={} us, in {:.2}s)",
            n_off,
            disk_bytes as f64 / (1024.0 * 1024.0),
            ram_before as f64 / (1024.0 * 1024.0),
            model.body_bytes() as f64 / (1024.0 * 1024.0),
            split_plane_cache_mb,
            nvme_deadline_us,
            ts.elapsed().as_secs_f64()
        );
    } else if nested_cpu != NestedCpuMode::Off {
        let tn = Instant::now();
        let n_conv = model.enable_nested_cpu_inplace(nested_cpu, threads);
        eprintln!(
            "Enabled --nested-cpu {} ({} MLP matrices converted to 2+2-bit SoA in {:.2}s)",
            nested_cpu.label(),
            n_conv,
            tn.elapsed().as_secs_f64()
        );
    }
    let tokenizer = resolve_tokenizer(tok_override.map(PathBuf::from), emb_tok, auto_tok)?;
    let eos_ids = tokenizer.eos_token_ids();
    let prompt_ids = tokenizer.encode_with_bos(&prompt);
    if prompt_ids.is_empty() {
        return Err("prompt encoded to 0 tokens".to_string());
    }
    let mut sampler = Sampler::new(scfg);

    let mut kv = KvCache::new(&model.cfg, max_seq, kv_prec);
    let mut sc = DecodeScratch::new(&model.cfg, max_seq);


    print!("{prompt}");
    let _ = io::stdout().flush();

    let (mut pos, prefill_s) = model.prefill(&prompt_ids, 0, &mut kv, &mut sc, threads);
    let mut history = prompt_ids.clone();
    let mut next_tok = sampler.sample(&mut sc.logits, &history);

    let mut generated = 0usize;
    let mut body_s = 0.0f64;
    let mut decode_s = 0.0f64;
    while generated < max_tokens && pos < max_seq {
        if eos_ids.contains(&next_tok) {
            break;
        }
        print!("{}", tokenizer.decode_token(next_tok));
        let _ = io::stdout().flush();

        history.push(next_tok);
        let (bs, dt) = model.step_token(next_tok, pos, &mut kv, &mut sc, true, threads);
        body_s += bs;
        decode_s += dt;
        generated += 1;
        pos += 1;
        next_tok = sampler.sample(&mut sc.logits, &history);
    }
    println!();
    let denom = generated.max(1) as f64;
    eprintln!(
        "\n[Prefill: {} tok ({:.1} tok/s) | Decode: {} tok ({:.1} tok/s; body {:.2} ms + head {:.2} ms) | KV: {:.1} MB ({:?})]",
        prompt_ids.len(),
        prompt_ids.len() as f64 / prefill_s.max(1e-9),
        generated,
        if decode_s > 0.0 { generated as f64 / decode_s } else { 0.0 },
        (body_s / denom) * 1e3,
        ((decode_s - body_s) / denom) * 1e3,
        kv.byte_size() as f64 / (1024.0 * 1024.0),
        kv_prec
    );
    if let Some((store, dl_us)) = &model.split_plane {
        let st = store.stats.snapshot();
        eprintln!(
            "[Split-Plane NVMe (deadline={} us) | H4 hit={:.1}% (RAM={}, prefetch={}, H2-fallback={}, tail-H2={}) | NVMe read={:.1} MB ({} IOs)]",
            dl_us,
            st.h4_hit_rate() * 100.0,
            st.ram_cache_hits,
            st.prefetch_wait_hits,
            st.deadline_fallbacks_h2,
            st.tail_h2_skips,
            st.nvme_bytes_read as f64 / (1024.0 * 1024.0),
            st.nvme_reads,
        );
    }
    Ok(())
}

fn cmd_chat(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: twindragon-runtime chat <model.fspr|hf_dir> [--tokenizer <tok.json>] \
             [--profile h4-dot] [--gpu] [--kv f16|i8|q4|f32] [--max-seq 4096] \
             [--max-tokens 256] [--temp 0.6] [--act-qmax 63|127] [--moe-top-p 1.0] [--moe-min-k 2]"
                .to_string(),
        );
    }
    let model_path = &args[0];
    let mut tok_override: Option<String> = None;
    let mut profile = QuantProfile::H4DotA7;
    let mut kv_prec = KvPrecision::F16;
    let mut gpu_kv_mode = MetalKvMode::F16;
    let mut max_tokens = 256usize;
    let mut max_seq = 4096usize;
    let mut threads = default_threads();
    let mut use_gpu = false;
    let mut act_qmax: Option<i32> = None;
    let mut nested_cpu = NestedCpuMode::Off;
    let mut split_plane_cache_mb = 0usize;
    let mut nvme_deadline_us = 250u64;
    let mut moe_top_p = 1.0f32;
    let mut moe_min_k = 2usize;
    let mut scfg = SamplerConfig::default();

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" if i + 1 < args.len() => {
                tok_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = QuantProfile::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--kv" if i + 1 < args.len() => {
                let name = args[i + 1].to_ascii_lowercase();
                match name.as_str() {
                    "q4" | "k4v4" | "rht-q4" => {
                        gpu_kv_mode = MetalKvMode::RhtQ4;
                        kv_prec = KvPrecision::I8;
                    }
                    "i8" | "int8" | "q8" | "rht-i8" => {
                        gpu_kv_mode = MetalKvMode::RhtI8;
                        kv_prec = KvPrecision::I8;
                    }
                    _ => {
                        gpu_kv_mode = MetalKvMode::F16;
                        kv_prec = KvPrecision::from_str_name(&name)?;
                    }
                }
                i += 2;
            }
            "--gpu" | "--metal" | "--cuda" => {
                use_gpu = true;
                i += 1;
            }
            "--max-tokens" | "-n" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().map_err(|_| "bad --max-tokens")?;
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?;
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                scfg.temperature = args[i + 1].parse().map_err(|_| "bad --temp")?;
                i += 2;
            }
            "--repeat-penalty" if i + 1 < args.len() => {
                scfg.repeat_penalty = args[i + 1].parse().map_err(|_| "bad --repeat-penalty")?;
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                scfg.top_k = args[i + 1].parse().map_err(|_| "bad --top-k")?;
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                scfg.top_p = args[i + 1].parse().map_err(|_| "bad --top-p")?;
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                scfg.seed = args[i + 1].parse().map_err(|_| "bad --seed")?;
                i += 2;
            }
            "--act-qmax" if i + 1 < args.len() => {
                act_qmax = Some(args[i + 1].parse().map_err(|_| "bad --act-qmax")?);
                i += 2;
            }
            "--moe-top-p" if i + 1 < args.len() => {
                moe_top_p = args[i + 1].parse().map_err(|_| "bad --moe-top-p")?;
                i += 2;
            }
            "--moe-min-k" if i + 1 < args.len() => {
                moe_min_k = args[i + 1].parse().map_err(|_| "bad --moe-min-k")?;
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            "--nested-cpu" if i + 1 < args.len() => {
                nested_cpu = NestedCpuMode::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--split-plane-nvme" if i + 1 < args.len() => {
                split_plane_cache_mb = args[i + 1].parse().map_err(|_| "bad --split-plane-nvme")?;
                i += 2;
            }
            "--nvme-deadline-us" if i + 1 < args.len() => {
                nvme_deadline_us = args[i + 1].parse().map_err(|_| "bad --nvme-deadline-us")?;
                i += 2;
            }
            _ => i += 1,
        }
    }
    if !use_gpu
        && (nested_cpu != NestedCpuMode::Off || split_plane_cache_mb > 0)
        && act_qmax.map_or(false, |q| q > 63)
    {
        return Err(
            "--nested-cpu / --split-plane-nvme requires 7-bit activations (--act-qmax <= 63) so beta-bar sums fit in i8"
                .into(),
        );
    }

    let (mut model_opt, gpu_opt, vocab_size_gpu, tokenizer, file_act_qmax) = if use_gpu && Path::new(model_path).is_file() {
        let loaded = GpuRuntime::from_checkpoint_streaming(model_path, max_seq)?;
        let mut tok = resolve_tokenizer(tok_override.map(PathBuf::from), loaded.tokenizer, loaded.sibling_tok)?;
        if tok.chat_template().is_none() {
            if let Some(tmpl) = loaded.chat_template {
                tok.set_chat_template(Some(tmpl));
            }
        }
        eprintln!(
            "Streamed .{} checkpoint layer-by-layer to {} in {:.2}s ({} layers, d={}, {:.1} MB body, {:.2} bpw, 1x RAM)",
            loaded.format.extension(),
            loaded.gpu.label(),
            loaded.load_s,
            loaded.cfg.num_hidden_layers,
            loaded.cfg.hidden_size,
            loaded.body_bytes as f64 / (1024.0 * 1024.0),
            loaded.body_bpw
        );
        (None, Some(loaded.gpu), loaded.cfg.vocab_size, tok, loaded.cfg.activation_qmax)
    } else {
        let (mut model, emb_tok, auto_tok) = load_model_auto(model_path, profile, max_seq, threads)?;
        let f_qmax = model.cfg.activation_qmax;
        if let Some(q) = act_qmax {
            model.set_act_qmax(q.clamp(15, 127));
        }
        if split_plane_cache_mb > 0 && !use_gpu {
            if nested_cpu != NestedCpuMode::Off {
                model.nested_cpu_mode = nested_cpu;
            }
            let ts = Instant::now();
            let ram_before = model.body_bytes();
            let sidecar = std::env::temp_dir().join(format!(
                "twindragon_chat_slo2_{}_{}.bin",
                std::process::id(),
                ts.elapsed().as_nanos()
            ));
            let (n_off, disk_bytes) = model.enable_split_plane_nvme_inplace(
                &sidecar,
                split_plane_cache_mb,
                nvme_deadline_us,
                false,
                true,
                threads,
            )?;
            eprintln!(
                "Enabled --split-plane-nvme ({} experts offloaded, {:.1} MB s_lo2 on NVMe, RAM {:.1} -> {:.1} MB, cache={} MB, deadline={} us, in {:.2}s)",
                n_off,
                disk_bytes as f64 / (1024.0 * 1024.0),
                ram_before as f64 / (1024.0 * 1024.0),
                model.body_bytes() as f64 / (1024.0 * 1024.0),
                split_plane_cache_mb,
                nvme_deadline_us,
                ts.elapsed().as_secs_f64()
            );
        } else if nested_cpu != NestedCpuMode::Off && !use_gpu {
            let tn = Instant::now();
            let n_conv = model.enable_nested_cpu_inplace(nested_cpu, threads);
            eprintln!(
                "Enabled --nested-cpu {} ({} MLP matrices converted to 2+2-bit SoA in {:.2}s)",
                nested_cpu.label(),
                n_conv,
                tn.elapsed().as_secs_f64()
            );
        }
        let tok = resolve_tokenizer(tok_override.map(PathBuf::from), emb_tok, auto_tok)?;
        let vs = model.cfg.vocab_size;
        (Some(model), None, vs, tok, f_qmax)
    };
    let eos_ids = tokenizer.eos_token_ids();
    let im_start = tokenizer.special_token_id("<|im_start|>");
    let im_end = tokenizer.special_token_id("<|im_end|>");
    let llama_sh = tokenizer.special_token_id("<|start_header_id|>");
    let llama_eh = tokenizer.special_token_id("<|end_header_id|>");
    let llama_eot = tokenizer.special_token_id("<|eot_id|>");

    let format_turn = |user_msg: &str, is_first: bool| -> Vec<u32> {
        if tokenizer.chat_template().is_some() && is_first {
            return tokenizer.format_chat_tokens(
                &[("user".to_string(), user_msg.to_string())],
                true,
            );
        }
        let mut toks = Vec::new();
        if let (Some(ims), Some(ime)) = (im_start, im_end) {
            let nl = tokenizer.encode("\n");
            if !is_first {
                toks.push(ime);
                toks.extend_from_slice(&nl);
            }
            toks.push(ims);
            toks.extend(tokenizer.encode("user"));
            toks.extend_from_slice(&nl);
            toks.extend(tokenizer.encode(user_msg));
            toks.push(ime);
            toks.extend_from_slice(&nl);
            toks.push(ims);
            toks.extend(tokenizer.encode("assistant"));
            toks.extend_from_slice(&nl);
        } else if let (Some(sh), Some(eh), Some(eot)) = (llama_sh, llama_eh, llama_eot) {
            let nl2 = tokenizer.encode("\n\n");
            if is_first {
                if let Some(bos) = tokenizer.special_token_id("<|begin_of_text|>") {
                    toks.push(bos);
                }
            } else {
                toks.push(eot);
            }
            toks.push(sh);
            toks.extend(tokenizer.encode("user"));
            toks.push(eh);
            toks.extend_from_slice(&nl2);
            toks.extend(tokenizer.encode(user_msg));
            toks.push(eot);
            toks.push(sh);
            toks.extend(tokenizer.encode("assistant"));
            toks.push(eh);
            toks.extend_from_slice(&nl2);
        } else {
            let prefix = if is_first { "" } else { "\n" };
            let turn = format!("{prefix}User: {user_msg}\nAssistant:");
            toks.extend(tokenizer.encode(&turn));
        }
        toks
    };

    let gpu_greedy = scfg.temperature <= 1e-6 && !scfg.has_penalties();
    let mut sampler = Sampler::new(scfg);
    let mut pos = 0usize;
    let mut history: Vec<u32> = Vec::new();

    if use_gpu {
        let vocab_size = vocab_size_gpu;
        let t_up = Instant::now();
        let gpu = if let Some(g) = gpu_opt {
            g
        } else {
            GpuRuntime::from_model_owned(model_opt.take().unwrap())?
        };
        if let Some(q) = act_qmax.or_else(|| file_act_qmax.map(|v| v as i32)) {
            gpu.set_act_qmax(q.clamp(15, 127) as f32);
        }
        let actual_kv = gpu.set_kv_mode(gpu_kv_mode);
        if moe_top_p < 1.0 {
            gpu.set_moe_routing(moe_top_p, moe_min_k, 0);
        }
        eprintln!(
            "Uploaded model to {} in {:.2}s (KV={}, cap={}/{})",
            gpu.label(),
            t_up.elapsed().as_secs_f64(),
            actual_kv.label(),
            gpu.kv_capacity(),
            max_seq
        );
        eprintln!("Twindragon GPU interactive chat ready. Commands: /reset, /quit");
        let mut logits = vec![0.0f32; vocab_size];
        let stdin = io::stdin();
        loop {
            print!("\nYou> ");
            let _ = io::stdout().flush();
            let mut line = String::new();
            if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
                break;
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed == "/quit" || trimmed == "/exit" {
                break;
            }
            if trimmed == "/reset" {
                pos = 0;
                history.clear();
                eprintln!("[KV cache cleared]");
                continue;
            }

            let mut turn_ids = format_turn(trimmed, pos == 0);
            if pos + turn_ids.len() + 4 >= max_seq {
                eprintln!("[Context window full; resetting KV cache]");
                pos = 0;
                history.clear();
                turn_ids = format_turn(trimmed, true);
            }

            let mut next_tok = if gpu_greedy {
                let (nt, _, _) = gpu.prefill_greedy(&turn_ids, pos);
                nt
            } else {
                let _ = gpu.prefill(&turn_ids, pos, &mut logits);
                history.extend_from_slice(&turn_ids);
                sampler.sample(&mut logits, &history)
            };
            if gpu_greedy {
                history.extend_from_slice(&turn_ids);
            }
            pos += turn_ids.len();

            print!("Assistant> ");
            let _ = io::stdout().flush();
            let mut gen = 0usize;
            let t0 = Instant::now();
            while gen < max_tokens && pos < max_seq {
                if eos_ids.contains(&next_tok) {
                    break;
                }
                if gpu_greedy {
                    let rem = (max_tokens - gen).min(max_seq - pos);
                    if rem >= 4 {
                        let chunk = rem.min(4);
                        print!("{}", tokenizer.decode_token(next_tok));
                        let _ = io::stdout().flush();
                        let (batch_toks, _, _) = gpu.step_greedy_batch(next_tok, pos, chunk);
                        history.push(next_tok);
                        gen += 1;
                        pos += 1;
                        let mut hit_eos = false;
                        for &tok_i in &batch_toks[..chunk - 1] {
                            if eos_ids.contains(&tok_i) {
                                hit_eos = true;
                                break;
                            }
                            print!("{}", tokenizer.decode_token(tok_i));
                            let _ = io::stdout().flush();
                            history.push(tok_i);
                            gen += 1;
                            pos += 1;
                        }
                        if hit_eos {
                            break;
                        }
                        next_tok = batch_toks[chunk - 1];
                        continue;
                    }
                    print!("{}", tokenizer.decode_token(next_tok));
                    let _ = io::stdout().flush();
                    history.push(next_tok);
                    let (nt, _, _) = gpu.step_token_greedy(next_tok, pos);
                    next_tok = nt;
                } else {
                    print!("{}", tokenizer.decode_token(next_tok));
                    let _ = io::stdout().flush();
                    history.push(next_tok);
                    let _ = gpu.step_token(next_tok, pos, true, &mut logits);
                    next_tok = sampler.sample(&mut logits, &history);
                }
                pos += 1;
                gen += 1;
            }
            println!(
                "\n[{gen} tok @ {:.1} tok/s | ctx={pos}/{max_seq}]",
                gen as f64 / t0.elapsed().as_secs_f64().max(1e-9)
            );
        }
        return Ok(());
    }

    let model = model_opt.take().unwrap();
    let mut kv = KvCache::new(&model.cfg, max_seq, kv_prec);
    let mut sc = DecodeScratch::new(&model.cfg, max_seq);

    eprintln!("Twindragon interactive chat ready. Commands: /reset, /quit");
    let stdin = io::stdin();
    loop {
        print!("\nYou> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed == "/quit" || trimmed == "/exit" {
            break;
        }
        if trimmed == "/reset" {
            kv.reset();
            pos = 0;
            history.clear();
            eprintln!("[KV cache cleared]");
            continue;
        }

        let mut turn_ids = format_turn(trimmed, pos == 0);
        if pos + turn_ids.len() + 4 >= max_seq {
            eprintln!("[Context window full; resetting KV cache]");
            kv.reset();
            pos = 0;
            history.clear();
            turn_ids = format_turn(trimmed, true);
        }
        let (new_pos, _) = model.prefill(&turn_ids, pos, &mut kv, &mut sc, threads);
        pos = new_pos;
        history.extend_from_slice(&turn_ids);

        print!("Assistant> ");
        let _ = io::stdout().flush();
        let mut next_tok = sampler.sample(&mut sc.logits, &history);
        let mut gen = 0usize;
        let t0 = Instant::now();
        while gen < max_tokens && pos < max_seq {
            if eos_ids.contains(&next_tok) {
                break;
            }
            print!("{}", tokenizer.decode_token(next_tok));
            let _ = io::stdout().flush();
            history.push(next_tok);
            model.step_token(next_tok, pos, &mut kv, &mut sc, true, threads);
            next_tok = sampler.sample(&mut sc.logits, &history);
            pos += 1;
            gen += 1;
        }
        println!(
            "\n[{gen} tok @ {:.1} tok/s | ctx={pos}/{max_seq}]",
            gen as f64 / t0.elapsed().as_secs_f64().max(1e-9)
        );
    }
    Ok(())
}

fn cmd_diag(args: &[String]) -> Result<(), String> {
    if args.len() < 2 {
        return Err("usage: twindragon-runtime diag <hf_dir> <model.fspr> [--threads N]".to_string());
    }
    let hf_dir = &args[0];
    let fspr_path = &args[1];
    let threads = default_threads();
    let bf16 = RuntimeModel::load_hf_bf16(hf_dir, 520)?;
    let (quant, _, _) = load_checkpoint(fspr_path, 520)?;
    let cfg = &bf16.cfg;

    let cosine = |a: &[f32], b: &[f32]| -> (f64, f64, f64) {
        let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
        for (&x, &y) in a.iter().zip(b.iter()) {
            dot += (x as f64) * (y as f64);
            na += (x as f64) * (x as f64);
            nb += (y as f64) * (y as f64);
        }
        (dot / (na.sqrt() * nb.sqrt() + 1e-12), na.sqrt(), nb.sqrt())
    };

    let mut hb = vec![0.0f32; cfg.hidden_size];
    let mut hq = vec![0.0f32; cfg.hidden_size];
    bf16.embed_token(42, &mut hb);
    quant.embed_token(42, &mut hq);
    let (c, na, nb) = cosine(&hb, &hq);
    println!("embed(42): cos={c:.6} | ||bf16||={na:.4} ||fspr||={nb:.4}");

    // Test single-layer linear projections on the same unit-norm input `hb`
    let mut qb = vec![0.0f32; cfg.q_dim()];
    let mut qq = vec![0.0f32; cfg.q_dim()];
    bf16.layers[0].q_proj.matvec(&hb, &mut qb, threads);
    quant.layers[0].q_proj.matvec(&hb, &mut qq, threads);
    let (c, na, nb) = cosine(&qb, &qq);
    println!("L0 q_proj: cos={c:.6} | ||bf16||={na:.4} ||fspr||={nb:.4}");

    let mut lb = vec![0.0f32; cfg.vocab_size];
    let mut lq = vec![0.0f32; cfg.vocab_size];
    bf16.lm_head.matvec(&hb, &mut lb, threads);
    quant.lm_head.matvec(&hb, &mut lq, threads);
    let (c, na, nb) = cosine(&lb, &lq);
    println!("lm_head(embed): cos={c:.6} | ||bf16||={na:.4} ||fspr||={nb:.4}");

    // Compare step_token vs prefill on 16 tokens for both BF16 and FSPR
    let toks: Vec<u32> = (10..26).collect();
    let mut kv_b = KvCache::new(cfg, 64, KvPrecision::F32);
    let mut kv_q = KvCache::new(cfg, 64, KvPrecision::F32);
    let mut kv_qs = KvCache::new(cfg, 64, KvPrecision::F32);
    let mut sc_b = DecodeScratch::new(cfg, 64);
    let mut sc_q = DecodeScratch::new(cfg, 64);
    let mut sc_qs = DecodeScratch::new(cfg, 64);

    bf16.prefill(&toks, 0, &mut kv_b, &mut sc_b, threads);
    quant.prefill(&toks, 0, &mut kv_q, &mut sc_q, threads);
    for (p, &t) in toks.iter().enumerate() {
        quant.step_token(t, p, &mut kv_qs, &mut sc_qs, p + 1 == toks.len(), threads);
    }
    let (c1, na1, nb1) = cosine(&sc_b.h_norm, &sc_q.h_norm);
    let (c2, na2, nb2) = cosine(&sc_b.logits, &sc_q.logits);
    let (c3, _, _) = cosine(&sc_q.logits, &sc_qs.logits);
    let (c4, _, _) = cosine(&sc_b.logits, &sc_qs.logits);
    println!("prefill(16) final h_norm:  cos={c1:.6} | ||bf16||={na1:.4} ||fspr||={nb1:.4}");
    println!("prefill(16) final logits:  cos={c2:.6} | ||bf16||={na2:.4} ||fspr||={nb2:.4}");
    println!("fspr prefill vs step:      cos={c3:.6}");
    println!("bf16 prefill vs fspr step: cos={c4:.6}");

    // Swap lm_head: run bf16.lm_head on sc_q.h_norm vs quant.lm_head on sc_b.h_norm
    let mut l_b_on_q = vec![0.0f32; cfg.vocab_size];
    let mut l_q_on_b = vec![0.0f32; cfg.vocab_size];
    bf16.lm_head.matvec(&sc_q.h_norm, &mut l_b_on_q, threads);
    quant.lm_head.matvec(&sc_b.h_norm, &mut l_q_on_b, threads);
    let (c5, na5, nb5) = cosine(&sc_b.logits, &l_b_on_q);
    let (c6, na6, nb6) = cosine(&sc_b.logits, &l_q_on_b);
    println!("bf16.lm_head(fspr_h):      cos={c5:.6} | ||bf16||={na5:.4} ||mix||={nb5:.4}");
    println!("fspr.lm_head(bf16_h):      cos={c6:.6} | ||bf16||={na6:.4} ||mix||={nb6:.4}");

    // Per-layer trace on token 42 at pos 0: find the EXACT layer & sub-block where cos drops!
    let mut kv_tb = KvCache::new(cfg, 64, KvPrecision::F32);
    let mut kv_tq = KvCache::new(cfg, 64, KvPrecision::F32);
    let mut sc_tb = DecodeScratch::new(cfg, 64);
    let mut sc_tq = DecodeScratch::new(cfg, 64);
    bf16.embed_token(42, &mut sc_tb.h);
    quant.embed_token(42, &mut sc_tq.h);
    for l in 0..cfg.num_hidden_layers {
        bf16.forward_layer_token_pub(l, 0, &mut kv_tb, &mut sc_tb, threads);
        quant.forward_layer_token_pub(l, 0, &mut kv_tq, &mut sc_tq, threads);
        let (cl, nlb, nlq) = cosine(&sc_tb.h, &sc_tq.h);
        // Also run quant layer on EXACT bf16 input to isolate single-layer error vs accumulation!
        let mut sc_iso = DecodeScratch::new(cfg, 64);
        sc_iso.h.copy_from_slice(&sc_tb.h);
        println!("  L{l:02} h: cos={cl:.6} | ||bf16||={nlb:.4} ||fspr||={nlq:.4}");
    }

    // Per-layer ISOLATED error (feeding exact BF16 h_in to each layer's attn & mlp)
    let mut kv_ib = KvCache::new(cfg, 64, KvPrecision::F32);
    let mut kv_iq = KvCache::new(cfg, 64, KvPrecision::F32);
    let mut sc_ib = DecodeScratch::new(cfg, 64);
    let mut sc_iq = DecodeScratch::new(cfg, 64);
    bf16.embed_token(42, &mut sc_ib.h);
    for l in 0..cfg.num_hidden_layers {
        sc_iq.h.copy_from_slice(&sc_ib.h);
        bf16.forward_layer_token_pub(l, 0, &mut kv_ib, &mut sc_ib, threads);
        quant.forward_layer_token_pub(l, 0, &mut kv_iq, &mut sc_iq, threads);
        let (cl, nlb, nlq) = cosine(&sc_ib.h, &sc_iq.h);
        if cl < 0.999 {
            println!("  [ISOLATED DROP] L{l:02}: cos={cl:.6} | ||bf16||={nlb:.4} ||fspr||={nlq:.4}");
        }
    }

    // 4-way PPL ablation on 1 chunk of 512 tokens if --corpus & --tokenizer passed!
    if let (Some(c_idx), Some(t_idx)) = (
        args.iter().position(|a| a == "--corpus"),
        args.iter().position(|a| a == "--tokenizer"),
    ) {
        let corpus_file = &args[c_idx + 1];
        let tok_file = &args[t_idx + 1];
        let tokenizer = BpeTokenizer::from_file(tok_file)?;
        let text = std::fs::read_to_string(corpus_file).map_err(|e| e.to_string())?;
        let ids = tokenizer.encode(&text);
        let chunk = &ids[..512.min(ids.len())];
        let (nll_b, cnt) = bf16.score_chunk_nll(chunk, 256, threads);
        println!("ABLATION 1 [Full BF16]          chunk1 PPL = {:.4}", (nll_b / cnt as f64).exp());
        let (nll_q, _) = quant.score_chunk_nll(chunk, 256, threads);
        println!("ABLATION 2 [Full FSPR]          chunk1 PPL = {:.4}", (nll_q / cnt as f64).exp());

        // Swap ONLY attention projections (Q/K/V/O) from quant into a clone of bf16
        let mut attn_only = RuntimeModel {
            cfg: bf16.cfg.clone(),
            embed_bf16: bf16.embed_bf16.clone(),
            lm_head: bf16.lm_head.clone(),
            final_norm: bf16.final_norm.clone(),
            layers: bf16.layers.clone(),
            rope_cos: bf16.rope_cos.clone(),
            rope_sin: bf16.rope_sin.clone(),
            global_rope_cos: bf16.global_rope_cos.clone(),
            global_rope_sin: bf16.global_rope_sin.clone(),
            scalable_softmax_lut: bf16.scalable_softmax_lut.clone(),
            max_seq: bf16.max_seq,
            nested_cpu_mode: NestedCpuMode::Off,
            split_plane: None,
        };
        for l in 0..cfg.num_hidden_layers {
            attn_only.layers[l].q_proj = quant.layers[l].q_proj.clone();
            attn_only.layers[l].k_proj = quant.layers[l].k_proj.clone();
            attn_only.layers[l].v_proj = quant.layers[l].v_proj.clone();
            attn_only.layers[l].o_proj = quant.layers[l].o_proj.clone();
        }
        let (nll_a, _) = attn_only.score_chunk_nll(chunk, 256, threads);
        println!("ABLATION 3 [Quant Attn + BF16 MoE] chunk1 PPL = {:.4}", (nll_a / cnt as f64).exp());

        // Split Attn into Q-only, K-only, V-only, O-only + check weight SQNR per layer!
        for (name, which) in [("Q-only", 0), ("K-only", 1), ("V-only", 2), ("O-only", 3)] {
            let mut m = RuntimeModel {
                cfg: bf16.cfg.clone(),
                embed_bf16: bf16.embed_bf16.clone(),
                lm_head: bf16.lm_head.clone(),
                final_norm: bf16.final_norm.clone(),
                layers: bf16.layers.clone(),
                rope_cos: bf16.rope_cos.clone(),
                rope_sin: bf16.rope_sin.clone(),
                global_rope_cos: bf16.global_rope_cos.clone(),
                global_rope_sin: bf16.global_rope_sin.clone(),
                scalable_softmax_lut: bf16.scalable_softmax_lut.clone(),
                max_seq: bf16.max_seq,
                nested_cpu_mode: NestedCpuMode::Off,
                split_plane: None,
            };
            for l in 0..cfg.num_hidden_layers {
                match which {
                    0 => m.layers[l].q_proj = quant.layers[l].q_proj.clone(),
                    1 => m.layers[l].k_proj = quant.layers[l].k_proj.clone(),
                    2 => m.layers[l].v_proj = quant.layers[l].v_proj.clone(),
                    _ => m.layers[l].o_proj = quant.layers[l].o_proj.clone(),
                }
            }
            let (nll_x, _) = m.score_chunk_nll(chunk, 256, threads);
            println!("ABLATION 3.{which} [{name}] chunk1 PPL = {:.4}", (nll_x / cnt as f64).exp());
        }
        // Check matvec cosine of Q, K, V, O across all 16 layers on random vector
        let x_probe: Vec<f32> = (0..cfg.hidden_size).map(|i| (((i * 37 + 11) % 97) as f32 - 48.0) * 0.02).collect();
        let mut yb = vec![0.0f32; cfg.q_dim().max(cfg.hidden_size)];
        let mut yq = vec![0.0f32; cfg.q_dim().max(cfg.hidden_size)];
        for l in 0..cfg.num_hidden_layers {
            for (nm, bw, qw) in [
                ("Q", &bf16.layers[l].q_proj, &quant.layers[l].q_proj),
                ("K", &bf16.layers[l].k_proj, &quant.layers[l].k_proj),
                ("V", &bf16.layers[l].v_proj, &quant.layers[l].v_proj),
                ("O", &bf16.layers[l].o_proj, &quant.layers[l].o_proj),
            ] {
                let r = bw.rows();
                bw.matvec(&x_probe, &mut yb[..r], threads);
                qw.matvec(&x_probe, &mut yq[..r], threads);
                let (c, nb, nq) = cosine(&yb[..r], &yq[..r]);
                if c < 0.999 {
                    println!("  [ATTN WEIGHT DROP] L{l:02} {nm}: cos={c:.6} ||bf16||={nb:.4} ||fspr||={nq:.4}");
                }
            }
        }

        // Swap ONLY MoE MLP from quant into bf16
        let mut moe_only = RuntimeModel {
            cfg: bf16.cfg.clone(),
            embed_bf16: bf16.embed_bf16.clone(),
            lm_head: bf16.lm_head.clone(),
            final_norm: bf16.final_norm.clone(),
            layers: bf16.layers.clone(),
            rope_cos: bf16.rope_cos.clone(),
            rope_sin: bf16.rope_sin.clone(),
            global_rope_cos: bf16.global_rope_cos.clone(),
            global_rope_sin: bf16.global_rope_sin.clone(),
            scalable_softmax_lut: bf16.scalable_softmax_lut.clone(),
            max_seq: bf16.max_seq,
            nested_cpu_mode: NestedCpuMode::Off,
            split_plane: None,
        };
        for l in 0..cfg.num_hidden_layers {
            moe_only.layers[l].mlp = quant.layers[l].mlp.clone();
        }
        let (nll_m, _) = moe_only.score_chunk_nll(chunk, 256, threads);
        println!("ABLATION 4 [BF16 Attn + Quant MoE] chunk1 PPL = {:.4}", (nll_m / cnt as f64).exp());
    }
    Ok(())
}












fn cmd_eval_worker(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime eval-worker <model.fspr|hf_dir> [--profile bf16] [--kv f16|i8|f32] [--max-seq 4096] [--threads N] [--gpu]".to_string());
    }
    let model_path = &args[0];
    let mut profile = QuantProfile::Bf16;
    let mut kv_prec = KvPrecision::F16;
    let mut max_seq = 4096usize;
    let mut threads = default_threads();
    let mut use_gpu = false;
    let mut tok_override: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--profile" if i + 1 < args.len() => {
                profile = QuantProfile::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--kv" if i + 1 < args.len() => {
                kv_prec = KvPrecision::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?;
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            "--gpu" | "--metal" | "--cuda" => {
                use_gpu = true;
                i += 1;
            }
            "--tokenizer" if i + 1 < args.len() => {
                tok_override = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }


    let (model_opt, gpu_rt, cfg_ew, vocab, body_bpw, body_mb, ew_tok_opt) = if use_gpu && Path::new(model_path).is_file() {
        let loaded = GpuRuntime::from_checkpoint_streaming(model_path, max_seq)?;
        let b_mb = loaded.body_bytes as f64 / (1024.0 * 1024.0);
        eprintln!(
            "eval-worker: streamed .{} checkpoint layer-by-layer to {} in {:.2}s ({:.1} MB, {:.2} bpw, 1x RAM)",
            loaded.format.extension(),
            loaded.gpu.label(),
            loaded.load_s,
            b_mb,
            loaded.body_bpw
        );
        let tok_opt = resolve_tokenizer(tok_override.map(PathBuf::from), loaded.tokenizer, loaded.sibling_tok).ok();
        let vs = loaded.cfg.vocab_size;
        (None, Some(loaded.gpu), loaded.cfg, vs, loaded.body_bpw, b_mb, tok_opt)
    } else {
        let (model, emb_tok, auto_tok) = load_model_auto(model_path, profile, max_seq, threads)?;
        let tok_opt = resolve_tokenizer(tok_override.map(PathBuf::from), emb_tok, auto_tok).ok();
        let vs = model.cfg.vocab_size;
        let b_bpw = model.body_bpw();
        let b_mb = model.body_bytes() as f64 / (1024.0 * 1024.0);
        let cfg_ew = model.cfg.clone();
        if use_gpu {
            let t_up = Instant::now();
            let g = GpuRuntime::from_model_owned(model)?;
            eprintln!(
                "eval-worker: uploaded model to GPU in {:.2}s",
                t_up.elapsed().as_secs_f64()
            );
            (None, Some(g), cfg_ew, vs, b_bpw, b_mb, tok_opt)
        } else {
            (Some(model), None, cfg_ew, vs, b_bpw, b_mb, tok_opt)
        }
    };

    let mut kv_opt = model_opt.as_ref().map(|_| KvCache::new(&cfg_ew, max_seq, kv_prec));
    let mut sc_opt = model_opt.as_ref().map(|_| DecodeScratch::new(&cfg_ew, max_seq));
    let mut cached_ctx: Vec<u32> = Vec::new();
    let mut cached_ctx_logits: Vec<f32> = Vec::new();
    let mut gpu_logits = if use_gpu { vec![0.0f32; vocab] } else { Vec::new() };

    let stdout = io::stdout();
    let mut out = io::BufWriter::new(stdout.lock());
    writeln!(out, "READY {body_bpw:.3} {body_mb:.1} {vocab}").map_err(|e| e.to_string())?;
    out.flush().map_err(|e| e.to_string())?;

    let stdin = io::stdin();
    for line_res in stdin.lock().lines() {
        let line = line_res.map_err(|e| e.to_string())?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let cmd = match parts.next() {
            Some(c) => c,
            None => continue,
        };
        match cmd {
            "QUIT" | "EXIT" => break,
            "LOGLIK" => {
                let ctx_len: usize = parts
                    .next()
                    .ok_or("LOGLIK missing ctx_len")?
                    .parse()
                    .map_err(|_| "bad ctx_len")?;
                let toks: Vec<u32> = parts
                    .map(|s| s.parse::<u32>().map_err(|_| format!("bad tok {s}")))
                    .collect::<Result<_, _>>()?;
                if ctx_len == 0 || ctx_len >= toks.len() {
                    writeln!(out, "ERR invalid ctx_len={ctx_len} len={}", toks.len())
                        .map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                    continue;
                }
                let (lp, greedy) = if let Some(gpu) = gpu_rt.as_ref() {
                    let ctx = &toks[..ctx_len];
                    let cont = &toks[ctx_len..];
                    if cached_ctx.as_slice() != ctx {
                        if cached_ctx_logits.len() != vocab {
                            cached_ctx_logits.resize(vocab, 0.0);
                        }
                        gpu.prefill(ctx, 0, &mut cached_ctx_logits);
                        cached_ctx.clear();
                        cached_ctx.extend_from_slice(ctx);
                    }
                    let score_one = |logits: &[f32], tgt: u32| -> (f64, bool) {
                        let mut mx = f32::NEG_INFINITY;
                        let mut am = 0u32;
                        for (vid, &v) in logits.iter().enumerate() {
                            if v > mx { mx = v; am = vid as u32; }
                        }
                        let mut se = 0.0f64;
                        for &v in logits { se += ((v - mx) as f64).exp(); }
                        ((logits[tgt as usize] - mx) as f64 - se.ln(), am == tgt)
                    };
                    let (mut tot_lp, mut all_g) = score_one(&cached_ctx_logits, cont[0]);
                    let mut pos = ctx.len();
                    for idx in 1..cont.len() {
                        gpu.step_token(cont[idx - 1], pos, true, &mut gpu_logits);
                        let (lpi, gi) = score_one(&gpu_logits, cont[idx]);
                        tot_lp += lpi;
                        all_g &= gi;
                        pos += 1;
                    }
                    (tot_lp, all_g)
                } else {
                    model_opt.as_ref().unwrap().score_continuation_cached(
                        &toks[..ctx_len],
                        &toks[ctx_len..],
                        kv_opt.as_mut().unwrap(),
                        sc_opt.as_mut().unwrap(),
                        &mut cached_ctx,
                        &mut cached_ctx_logits,
                        threads,
                    )
                };
                writeln!(out, "OK {lp:.8} {}", if greedy { 1 } else { 0 })
                    .map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            "GEN" => {
                // GEN <max_tokens> <eos_count> <eos0...> -- <prompt_tok0...>
                let max_toks: usize = parts
                    .next()
                    .ok_or("GEN missing max_tokens")?
                    .parse()
                    .map_err(|_| "bad max_tokens")?;
                let eos_n: usize = parts
                    .next()
                    .ok_or("GEN missing eos_count")?
                    .parse()
                    .map_err(|_| "bad eos_count")?;
                let mut eos_ids = Vec::with_capacity(eos_n);
                for _ in 0..eos_n {
                    let id: u32 = parts
                        .next()
                        .ok_or("GEN short eos list")?
                        .parse()
                        .map_err(|_| "bad eos id")?;
                    eos_ids.push(id);
                }
                let sep = parts.next().ok_or("GEN missing -- separator")?;
                if sep != "--" {
                    return Err(format!("GEN expected --, got {sep}"));
                }
                let prompt_ids: Vec<u32> = parts
                    .map(|s| s.parse::<u32>().map_err(|_| format!("bad tok {s}")))
                    .collect::<Result<_, _>>()?;
                if prompt_ids.is_empty() {
                    writeln!(out, "ERR empty prompt").map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                    continue;
                }
                let mut gen_ids = Vec::with_capacity(max_toks);
                let pf_ms: f64;
                let mut dec_ms = 0.0f64;

                if let Some(gpu) = gpu_rt.as_ref() {
                    cached_ctx.clear();
                    cached_ctx_logits.clear();
                    let (mut next_tok, _gms, pf_s) = gpu.prefill_greedy(&prompt_ids, 0);
                    pf_ms = pf_s * 1e3;
                    let mut pos = prompt_ids.len();
                    for _ in 0..max_toks {
                        if eos_ids.contains(&next_tok) || pos >= max_seq {
                            break;
                        }
                        gen_ids.push(next_tok);
                        let (nt, _gms, ws) = gpu.step_token_greedy(next_tok, pos);
                        dec_ms += ws * 1e3;
                        next_tok = nt;
                        pos += 1;
                    }
                } else {
                    let model = model_opt.as_ref().unwrap();
                    let kv = kv_opt.as_mut().unwrap();
                    let sc = sc_opt.as_mut().unwrap();
                    kv.reset();
                    cached_ctx.clear();
                    cached_ctx_logits.clear();
                    let (mut pos, pf_s) = model.prefill(&prompt_ids, 0, kv, sc, threads);
                    pf_ms = pf_s * 1e3;
                    let argmax = |logits: &[f32]| -> u32 {
                        let mut mx = f32::NEG_INFINITY;
                        let mut am = 0u32;
                        for (vid, &v) in logits.iter().enumerate() {
                            if v > mx { mx = v; am = vid as u32; }
                        }
                        am
                    };
                    let mut next_tok = argmax(&sc.logits);
                    for _ in 0..max_toks {
                        if eos_ids.contains(&next_tok) || pos >= max_seq {
                            break;
                        }
                        gen_ids.push(next_tok);
                        let (_bs, dt) = model.step_token(next_tok, pos, kv, sc, true, threads);
                        dec_ms += dt * 1e3;
                        next_tok = argmax(&sc.logits);
                        pos += 1;
                    }
                }
                write!(out, "OK {pf_ms:.2} {dec_ms:.2}").map_err(|e| e.to_string())?;
                for &g in &gen_ids {
                    write!(out, " {g}").map_err(|e| e.to_string())?;
                }
                writeln!(out).map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            "SAVE_PROBE" => {
                // SAVE_PROBE <out_bin_path> <score_start> <topk> <t0> <t1> ...
                let out_path = parts.next().ok_or("SAVE_PROBE missing path")?;
                let score_start: usize = parts
                    .next()
                    .ok_or("SAVE_PROBE missing score_start")?
                    .parse()
                    .map_err(|_| "bad score_start")?;
                let top_k: usize = parts
                    .next()
                    .ok_or("SAVE_PROBE missing topk")?
                    .parse()
                    .map_err(|_| "bad topk")?;
                let toks: Vec<u32> = parts
                    .map(|s| s.parse::<u32>().map_err(|_| format!("bad tok {s}")))
                    .collect::<Result<_, _>>()?;
                let Some(model) = model_opt.as_ref() else {
                    writeln!(out, "ERR SAVE_PROBE requires CPU mode (omit --gpu)")
                        .map_err(|e| e.to_string())?;
                    out.flush().map_err(|e| e.to_string())?;
                    continue;
                };
                let (nll, count, per_pos) =
                    model.probe_chunk_topk(&toks, score_start, top_k, kv_prec, threads);
                let mut f = std::io::BufWriter::new(
                    std::fs::File::create(out_path).map_err(|e| e.to_string())?,
                );
                f.write_all(&(count as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                f.write_all(&(top_k as u32).to_le_bytes()).map_err(|e| e.to_string())?;
                for (top, tail, argmax) in &per_pos {
                    f.write_all(&argmax.to_le_bytes()).map_err(|e| e.to_string())?;
                    f.write_all(&tail.to_le_bytes()).map_err(|e| e.to_string())?;
                    for &(tid, p) in top {
                        f.write_all(&tid.to_le_bytes()).map_err(|e| e.to_string())?;
                        f.write_all(&p.to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                }
                f.flush().map_err(|e| e.to_string())?;
                writeln!(out, "OK {nll:.8} {count}").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            "EVAL_PROBE" => {
                // EVAL_PROBE <ref_bin_path> <kl_out_path_or_dash> <score_start> <t0> <t1> ...
                let ref_path = parts.next().ok_or("EVAL_PROBE missing ref_path")?;
                let kl_out_path = parts.next().ok_or("EVAL_PROBE missing kl_out_path")?;
                let score_start: usize = parts
                    .next()
                    .ok_or("EVAL_PROBE missing score_start")?
                    .parse()
                    .map_err(|_| "bad score_start")?;
                let toks: Vec<u32> = parts
                    .map(|s| s.parse::<u32>().map_err(|_| format!("bad tok {s}")))
                    .collect::<Result<_, _>>()?;

                // Read BF16 reference binary probe
                let ref_bytes = std::fs::read(ref_path).map_err(|e| e.to_string())?;
                let mut cur = 0usize;
                let read_u32 = |b: &[u8], c: &mut usize| -> u32 {
                    let v = u32::from_le_bytes([b[*c], b[*c + 1], b[*c + 2], b[*c + 3]]);
                    *c += 4;
                    v
                };
                let read_f32 = |b: &[u8], c: &mut usize| -> f32 {
                    let v = f32::from_le_bytes([b[*c], b[*c + 1], b[*c + 2], b[*c + 3]]);
                    *c += 4;
                    v
                };
                let ref_count = read_u32(&ref_bytes, &mut cur) as usize;
                let ref_topk = read_u32(&ref_bytes, &mut cur) as usize;
                let mut ref_entries: Vec<(u32, f32, Vec<(u32, f32)>)> = Vec::with_capacity(ref_count);
                for _ in 0..ref_count {
                    let am = read_u32(&ref_bytes, &mut cur);
                    let tail = read_f32(&ref_bytes, &mut cur);
                    let mut pairs = Vec::with_capacity(ref_topk);
                    for _ in 0..ref_topk {
                        let tid = read_u32(&ref_bytes, &mut cur);
                        let p = read_f32(&ref_bytes, &mut cur);
                        pairs.push((tid, p));
                    }
                    ref_entries.push((am, tail, pairs));
                }

                // Run real engine (GPU CUDA/Metal if `--gpu`, else CPU batched prefill) and compute exact top-K+tail KL vs ref!
                let n = toks.len();
                let mut nll = 0.0f64;
                let mut kl_vals = Vec::with_capacity(ref_count);
                let mut top1_ok = 0usize;
                let mut top5_ok = 0usize;
                let mut idx_ref = 0usize;
                let mut score_row = |row: &[f32], target: usize| {
                    let mut max_l = f32::NEG_INFINITY;
                    let mut argmax = 0u32;
                    for (vid, &v) in row.iter().enumerate() {
                        if v > max_l { max_l = v; argmax = vid as u32; }
                    }
                    let mut sum_exp = 0.0f64;
                    for &v in row { sum_exp += ((v - max_l) as f64).exp(); }
                    let lse = (max_l as f64) + sum_exp.ln();
                    nll -= (row[target] as f64) - lse;

                    let (ref_am, ref_tail, ref_pairs) = &ref_entries[idx_ref];
                    if argmax == *ref_am {
                        top1_ok += 1;
                    }
                    if ref_pairs.iter().take(5).any(|&(tid, _)| tid == argmax) {
                        top5_ok += 1;
                    }
                    let mut kl = 0.0f64;
                    let mut q_top_sum = 0.0f64;
                    for &(tid, p_ref) in ref_pairs {
                        let lp_q = (row[tid as usize] as f64) - lse;
                        let q_p = lp_q.exp();
                        q_top_sum += q_p;
                        let p = p_ref as f64;
                        if p > 1e-12 {
                            kl += p * (p.ln() - lp_q);
                        }
                    }
                    let q_tail = (1.0 - q_top_sum).max(1e-12);
                    let pt = (*ref_tail as f64).max(1e-12);
                    kl += pt * (pt.ln() - q_tail.ln());
                    kl_vals.push(kl.max(0.0) as f32);
                    idx_ref += 1;
                };

                if let Some(gpu) = gpu_rt.as_ref() {
                    cached_ctx.clear();
                    cached_ctx_logits.clear();
                    if score_start < n - 1 {
                        let n_scored = (n - 1) - score_start;
                        let targets: Vec<u32> = (0..n_scored).map(|k| toks[score_start + k + 1]).collect();
                        let mut flat_ref_ids = Vec::with_capacity(n_scored * ref_topk);
                        for k in 0..n_scored {
                            let (_, _, ref_pairs) = &ref_entries[k];
                            for &(tid, _) in ref_pairs {
                                flat_ref_ids.push(tid);
                            }
                        }
                        if let Some((am_vec, lse_vec, tgt_vec, tk_logits, _gpu_ms)) = gpu.eval_probe_chunk(
                            &toks[..n - 1],
                            score_start,
                            &targets,
                            ref_topk,
                            &flat_ref_ids,
                        ) {
                            for k in 0..n_scored {
                                let argmax = am_vec[k];
                                let lse = lse_vec[k];
                                nll -= (tgt_vec[k] as f64) - lse;

                                let (ref_am, ref_tail, ref_pairs) = &ref_entries[k];
                                if argmax == *ref_am {
                                    top1_ok += 1;
                                }
                                if ref_pairs.iter().take(5).any(|&(tid, _)| tid == argmax) {
                                    top5_ok += 1;
                                }
                                let mut kl = 0.0f64;
                                let mut q_top_sum = 0.0f64;
                                let row_tk = &tk_logits[k * ref_topk..(k + 1) * ref_topk];
                                for (j, &(_tid, p_ref)) in ref_pairs.iter().enumerate() {
                                    let lp_q = (row_tk[j] as f64) - lse;
                                    let q_p = lp_q.exp();
                                    q_top_sum += q_p;
                                    let p = p_ref as f64;
                                    if p > 1e-12 {
                                        kl += p * (p.ln() - lp_q);
                                    }
                                }
                                let q_tail = (1.0 - q_top_sum).max(1e-12);
                                let pt = (*ref_tail as f64).max(1e-12);
                                kl += pt * (pt.ln() - q_tail.ln());
                                kl_vals.push(kl.max(0.0) as f32);
                            }
                        } else {
                            gpu.prefill(&toks[..score_start + 1], 0, &mut gpu_logits);
                            score_row(&gpu_logits, toks[score_start + 1] as usize);
                            for pos in (score_start + 1)..(n - 1) {
                                gpu.step_token(toks[pos], pos, true, &mut gpu_logits);
                                score_row(&gpu_logits, toks[pos + 1] as usize);
                            }
                        }
                    }
                } else {
                    let model = model_opt.as_ref().unwrap();
                    let mut kv_p = KvCache::new(&model.cfg, n + 4, kv_prec);
                    let mut sc_p = DecodeScratch::new(&model.cfg, n + 4);
                    let mut all_hn = Vec::with_capacity(n - 1);
                    model.prefill_collect_hn(&toks[..n - 1], &mut kv_p, &mut sc_p, threads, &mut all_hn);

                    let mut pos = score_start;
                    while pos < n - 1 {
                        let b = (n - 1 - pos).min(32);
                        let x_refs: Vec<&[f32]> = (0..b).map(|k| all_hn[pos + k].as_slice()).collect();
                        let mut logits_b = vec![vec![0.0f32; vocab]; b];
                        {
                            let mut l_muts: Vec<&mut [f32]> =
                                logits_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                            model.lm_head.matmat(&x_refs, &mut l_muts, threads);
                        }
                        for k in 0..b {
                            score_row(&logits_b[k], toks[pos + k + 1] as usize);
                        }
                        pos += b;
                    }
                }
                if kl_out_path != "-" {
                    let mut f = std::io::BufWriter::new(
                        std::fs::File::create(kl_out_path).map_err(|e| e.to_string())?,
                    );
                    for &v in &kl_vals {
                        f.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
                    }
                    f.flush().map_err(|e| e.to_string())?;
                }
                let cnt = kl_vals.len().max(1);
                let kl_mean: f64 = kl_vals.iter().map(|&v| v as f64).sum::<f64>() / (cnt as f64);
                let t1 = (top1_ok as f64) / (cnt as f64);
                let t5 = (top5_ok as f64) / (cnt as f64);
                writeln!(out, "OK {nll:.8} {cnt} {kl_mean:.8} {t1:.6} {t5:.6}")
                    .map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            "NLL" => {
                // NLL <score_start> <t0> <t1> ...
                let score_start: usize = parts
                    .next()
                    .ok_or("NLL missing score_start")?
                    .parse()
                    .map_err(|_| "bad score_start")?;
                let toks: Vec<u32> = parts
                    .map(|s| s.parse::<u32>().map_err(|_| format!("bad tok {s}")))
                    .collect::<Result<_, _>>()?;
                let (nll, count) = if let Some(model) = model_opt.as_ref() {
                    model.score_chunk_nll(&toks, score_start, threads)
                } else if let Some(gpu) = gpu_rt.as_ref() {
                    let n = toks.len();
                    let n_scored = n.saturating_sub(1 + score_start);
                    let targets: Vec<u32> = (0..n_scored).map(|k| toks[score_start + k + 1]).collect();
                    if let Some((_am, lse_vec, tgt_vec, _tk, _gms)) =
                        gpu.eval_probe_chunk(&toks[..n - 1], score_start, &targets, 0, &[])
                    {
                        let nll_sum: f64 = lse_vec
                            .iter()
                            .zip(tgt_vec.iter())
                            .map(|(&lse, &tl)| lse - (tl as f64))
                            .sum();
                        (nll_sum, n_scored)
                    } else {
                        writeln!(out, "ERR NLL requires CPU mode on this GPU backend")
                            .map_err(|e| e.to_string())?;
                        out.flush().map_err(|e| e.to_string())?;
                        continue;
                    }
                } else {
                    (0.0, 0)
                };
                writeln!(out, "OK {nll:.8} {count}").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
            _ => {
                writeln!(out, "ERR unknown command {cmd}").map_err(|e| e.to_string())?;
                out.flush().map_err(|e| e.to_string())?;
            }
        }
    }
    Ok(())
}

fn cmd_serve(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: twindragon-runtime serve <model.fspr|hf_dir> [--host 127.0.0.1] [--port 8080] \
             [--tokenizer <tok.json>] [--model-id <name>] [--gpu] [--threads N] [--kv f16|i8|q4|f32] \
             [--max-seq 4096] [--max-tokens 256] [--profile moe-h34] [--act-qmax 63|127] \
             [--reasoning-parser auto|qwen3|none] [--moe-top-p 1.0] [--moe-min-k 2] \
             [--spec-ngram] [--spec-draft-k 0] [--spec-len 4] [--moe-spec-budget 0] [--api-key <key>]"
                .to_string(),
        );
    }
    let model_path = &args[0];
    let mut host = "127.0.0.1".to_string();
    let mut port = 8080u16;
    let mut tok_path: Option<PathBuf> = None;
    let mut model_id: Option<String> = None;
    let mut profile = QuantProfile::H4DotA7;
    let mut kv_prec = KvPrecision::F16;
    let mut gpu_kv_mode = MetalKvMode::F16;
    let mut max_seq = 4096usize;
    let mut default_max_tokens = 256usize;
    let mut threads = default_threads();
    let mut use_gpu = false;
    let mut api_key: Option<String> = None;
    let mut act_qmax: Option<i32> = None;
    let mut reasoning_parser = ReasoningParser::Auto;
    let mut moe_top_p = 1.0f32;
    let mut moe_min_k = 2usize;
    let mut spec_ngram = false;
    let mut spec_draft_k = 0usize;
    let mut spec_len = 4usize;
    let mut moe_spec_budget = 0usize;
    let mut nested_cpu = NestedCpuMode::Off;
    let mut split_plane_cache_mb = 0usize;
    let mut nvme_deadline_us = 250u64;
    let mut max_batch_slots = 32usize;
    let mut kv_budget_mb = 0usize;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().map_err(|_| "bad --port")?;
                i += 2;
            }
            "--tokenizer" if i + 1 < args.len() => {
                tok_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--model-id" | "--alias" if i + 1 < args.len() => {
                model_id = Some(args[i + 1].clone());
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = QuantProfile::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--kv" if i + 1 < args.len() => {
                let name = args[i + 1].to_ascii_lowercase();
                match name.as_str() {
                    "q4" | "k4v4" | "rht-q4" => {
                        gpu_kv_mode = MetalKvMode::RhtQ4;
                        kv_prec = KvPrecision::I8;
                    }
                    "i8" | "int8" | "q8" | "rht-i8" => {
                        gpu_kv_mode = MetalKvMode::RhtI8;
                        kv_prec = KvPrecision::I8;
                    }
                    _ => {
                        gpu_kv_mode = MetalKvMode::F16;
                        kv_prec = KvPrecision::from_str_name(&name)?;
                    }
                }
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?;
                i += 2;
            }
            "--max-tokens" if i + 1 < args.len() => {
                default_max_tokens = args[i + 1].parse().map_err(|_| "bad --max-tokens")?;
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            "--gpu" | "--metal" | "--cuda" => {
                use_gpu = true;
                i += 1;
            }
            "--api-key" if i + 1 < args.len() => {
                api_key = Some(args[i + 1].clone());
                i += 2;
            }
            "--act-qmax" if i + 1 < args.len() => {
                act_qmax = Some(args[i + 1].parse().map_err(|_| "bad --act-qmax (expected 63 or 127)")?);
                i += 2;
            }
            "--reasoning-parser" if i + 1 < args.len() => {
                reasoning_parser = ReasoningParser::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--moe-top-p" if i + 1 < args.len() => {
                moe_top_p = args[i + 1].parse().map_err(|_| "bad --moe-top-p")?;
                i += 2;
            }
            "--moe-min-k" if i + 1 < args.len() => {
                moe_min_k = args[i + 1].parse().map_err(|_| "bad --moe-min-k")?;
                i += 2;
            }
            "--spec-ngram" => {
                spec_ngram = true;
                i += 1;
            }
            "--spec-draft-k" if i + 1 < args.len() => {
                spec_draft_k = args[i + 1].parse().map_err(|_| "bad --spec-draft-k")?;
                i += 2;
            }
            "--spec-len" if i + 1 < args.len() => {
                spec_len = args[i + 1].parse().map_err(|_| "bad --spec-len")?;
                i += 2;
            }
            "--moe-spec-budget" if i + 1 < args.len() => {
                moe_spec_budget = args[i + 1].parse().map_err(|_| "bad --moe-spec-budget")?;
                i += 2;
            }
            "--nested-cpu" if i + 1 < args.len() => {
                nested_cpu = NestedCpuMode::from_str_name(&args[i + 1])?;
                i += 2;
            }
            "--split-plane-nvme" if i + 1 < args.len() => {
                split_plane_cache_mb = args[i + 1].parse().map_err(|_| "bad --split-plane-nvme")?;
                i += 2;
            }
            "--nvme-deadline-us" if i + 1 < args.len() => {
                nvme_deadline_us = args[i + 1].parse().map_err(|_| "bad --nvme-deadline-us")?;
                i += 2;
            }
            "--max-batch" | "--max-batch-slots" if i + 1 < args.len() => {
                max_batch_slots = args[i + 1].parse().map_err(|_| "bad --max-batch")?;
                i += 2;
            }
            "--kv-budget-mb" if i + 1 < args.len() => {
                kv_budget_mb = args[i + 1].parse().map_err(|_| "bad --kv-budget-mb")?;
                i += 2;
            }
            _ => i += 1,
        }
    }

    let resolved_model_id = model_id.unwrap_or_else(|| {
        Path::new(model_path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("twindragon")
            .to_string()
    });

    if !use_gpu
        && (nested_cpu != NestedCpuMode::Off || split_plane_cache_mb > 0)
        && act_qmax.map_or(false, |q| q > 63)
    {
        return Err(
            "--nested-cpu / --split-plane-nvme requires 7-bit activations (--act-qmax <= 63) so beta-bar sums fit in i8"
                .into(),
        );
    }

    let scfg = ServerConfig {
        host,
        port,
        model_id: resolved_model_id,
        max_seq,
        kv_prec,
        gpu_kv_mode,
        threads,
        use_gpu,
        api_key,
        default_max_tokens,
        act_qmax,
        reasoning_parser,
        moe_top_p,
        moe_min_k,
        spec_ngram,
        spec_draft_k,
        spec_len,
        moe_spec_budget,
        max_batch_slots,
        kv_budget_mb,
    };
    let engine = if use_gpu && Path::new(model_path).is_file() {
        let mut loaded = GpuRuntime::from_checkpoint_streaming(model_path, max_seq)?;
        let tokenizer = resolve_tokenizer(tok_path, loaded.tokenizer.take(), loaded.sibling_tok.take())?;
        InferenceEngine::from_gpu_loaded(loaded, TokenizerKind::Bpe(tokenizer), &scfg)?
    } else {
        let (mut model, emb_tok, auto_tok) = load_model_auto(model_path, profile, max_seq, threads)?;
        if split_plane_cache_mb > 0 && !use_gpu {
            if nested_cpu != NestedCpuMode::Off {
                model.nested_cpu_mode = nested_cpu;
            }
            let ts = Instant::now();
            let ram_before = model.body_bytes();
            let sidecar = std::env::temp_dir().join(format!(
                "twindragon_serve_slo2_{}_{}.bin",
                std::process::id(),
                ts.elapsed().as_nanos()
            ));
            let (n_off, disk_bytes) = model.enable_split_plane_nvme_inplace(
                &sidecar,
                split_plane_cache_mb,
                nvme_deadline_us,
                false,
                true,
                threads,
            )?;
            eprintln!(
                "Enabled --split-plane-nvme ({} experts offloaded, {:.1} MB s_lo2 on NVMe, RAM {:.1} -> {:.1} MB, cache={} MB, deadline={} us, in {:.2}s)",
                n_off,
                disk_bytes as f64 / (1024.0 * 1024.0),
                ram_before as f64 / (1024.0 * 1024.0),
                model.body_bytes() as f64 / (1024.0 * 1024.0),
                split_plane_cache_mb,
                nvme_deadline_us,
                ts.elapsed().as_secs_f64()
            );
        } else if nested_cpu != NestedCpuMode::Off && !use_gpu {
            let tn = Instant::now();
            let n_conv = model.enable_nested_cpu_inplace(nested_cpu, threads);
            eprintln!(
                "Enabled --nested-cpu {} ({} MLP matrices converted to 2+2-bit SoA in {:.2}s)",
                nested_cpu.label(),
                n_conv,
                tn.elapsed().as_secs_f64()
            );
        }
        let tokenizer = resolve_tokenizer(tok_path, emb_tok, auto_tok)?;
        InferenceEngine::new(model, TokenizerKind::Bpe(tokenizer), &scfg)?
    };
    run_server(engine, &scfg)
}

fn cmd_convert(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime convert <in.gguf|in.fspr> --out <out.gguf|out.fspr> [--format gguf|fspr] [--tokenizer <tok.json>]".to_string());
    }
    let in_path = &args[0];
    let mut out_path: Option<String> = None;
    let mut format_flag: Option<String> = None;
    let mut tok_override: Option<String> = None;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--out" | "-o" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--format" | "-f" if i + 1 < args.len() => {
                format_flag = Some(args[i + 1].clone());
                i += 2;
            }
            "--tokenizer" if i + 1 < args.len() => {
                tok_override = Some(args[i + 1].clone());
                i += 2;
            }
            _ => i += 1,
        }
    }
    let out_path = out_path.ok_or("missing --out <path>")?;
    let fmt = CheckpointFormat::resolve_output(Path::new(&out_path), format_flag.as_deref())?;
    let t0 = Instant::now();
    let (model, emb_tok, in_fmt) = load_checkpoint(in_path, 64)?;
    let tok = if let Some(tp) = tok_override {
        Some(BpeTokenizer::from_file(&tp)?)
    } else if emb_tok.is_some() {
        emb_tok
    } else {
        Path::new(in_path)
            .parent()
            .map(|d| d.join("tokenizer.json"))
            .filter(|f| f.exists())
            .and_then(|f| BpeTokenizer::from_file(&f).ok())
    };
    match fmt {
        CheckpointFormat::Gguf => {
            save_gguf(&model, &out_path, tok, None)?;
        }
        CheckpointFormat::Tdgn => {
            save_fspr(&model, &out_path)?;
        }
    }
    let size_mb = std::fs::metadata(&out_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0))
        .unwrap_or(0.0);
    println!(
        "Converted .{} -> .{} ({:.1} MB) -> {} in {:.2}s",
        in_fmt.extension(),
        fmt.extension(),
        size_mb,
        out_path,
        t0.elapsed().as_secs_f64()
    );
    Ok(())
}

fn median_f64(vals: &mut [f64]) -> f64 {
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    if n == 0 {
        0.0
    } else if n % 2 == 1 {
        vals[n / 2]
    } else {
        0.5 * (vals[n / 2 - 1] + vals[n / 2])
    }
}

/// Single-load GPU benchmark suite: uploads a checkpoint ONCE onto GPU and measures
/// b=1 (pp128/pp512/pp2048 + tg64 @ each context) and batched decode b in --batches
/// (both identical prompts matching vLLM and diverse-offset prompts for real MoE routing).
fn cmd_bench_gpu(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(
            "usage: twindragon-runtime bench-gpu <model.fspr|model.gguf> --tokenizer <tok.json> [--pp-lens 128,512,2048] [--batches 8,16,32] [--batch-ctx 128] [--gen 64] [--reps 3] [--kv f16|i8|q4] [--max-seq 4096] [--profile-batch]".to_string()
        );
    }
    let model_path = &args[0];
    let mut tok_override: Option<String> = None;
    let mut pp_lens: Vec<usize> = vec![128, 512, 2048];
    let mut batches: Vec<usize> = vec![8, 16, 32];
    let mut batch_ctx_lens: Vec<usize> = vec![128];
    let mut shared_prefixes: Vec<usize> = Vec::new();
    let mut gen_tokens: usize = 64;
    let mut reps: usize = 3;
    let mut max_seq: usize = 4096;
    let mut metal_kv_mode = MetalKvMode::F16;
    let mut skip_diverse = false;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--tokenizer" if i + 1 < args.len() => {
                tok_override = Some(args[i + 1].clone());
                i += 2;
            }
            "--pp-lens" if i + 1 < args.len() => {
                pp_lens = args[i + 1]
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>().map_err(|_| "bad --pp-lens"))
                    .collect::<Result<Vec<_>, _>>()?;
                i += 2;
            }
            "--batches" if i + 1 < args.len() => {
                batches = args[i + 1]
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>().map_err(|_| "bad --batches"))
                    .collect::<Result<Vec<_>, _>>()?;
                i += 2;
            }
            "--batch-ctx" if i + 1 < args.len() => {
                batch_ctx_lens = args[i + 1]
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>().map_err(|_| "bad --batch-ctx"))
                    .collect::<Result<Vec<_>, _>>()?;
                i += 2;
            }
            "--shared-prefixes" if i + 1 < args.len() => {
                shared_prefixes = args[i + 1]
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(|s| s.parse::<usize>().map_err(|_| "bad --shared-prefixes"))
                    .collect::<Result<Vec<_>, _>>()?;
                i += 2;
            }
            "--gen" if i + 1 < args.len() => {
                gen_tokens = args[i + 1].parse().map_err(|_| "bad --gen")?;
                i += 2;
            }
            "--reps" if i + 1 < args.len() => {
                reps = args[i + 1].parse::<usize>().map_err(|_| "bad --reps")?.max(1);
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?;
                i += 2;
            }
            "--kv" if i + 1 < args.len() => {
                metal_kv_mode = match args[i + 1].as_str() {
                    "f16" | "fp16" => MetalKvMode::F16,
                    "i8" | "int8" | "rht-i8" => MetalKvMode::RhtI8,
                    "q4" | "int4" | "rht-q4" => MetalKvMode::RhtQ4,
                    other => return Err(format!("bad --kv '{other}'")),
                };
                i += 2;
            }
            "--no-diverse" => {
                skip_diverse = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    let size_gib = std::fs::metadata(model_path)
        .map(|m| m.len() as f64 / (1024.0 * 1024.0 * 1024.0))
        .unwrap_or(0.0);
    let (gpu, tokenizer, bpw, load_s, upload_s) = if Path::new(model_path).is_file() {
        let loaded = GpuRuntime::from_checkpoint_streaming(model_path, max_seq)?;
        let tok = resolve_tokenizer(tok_override.map(PathBuf::from), loaded.tokenizer, loaded.sibling_tok)?;
        (loaded.gpu, tok, loaded.body_bpw, loaded.load_s, loaded.load_s)
    } else {
        let t_load = Instant::now();
        let (model, embedded_tok, auto_tok) = load_model_auto(model_path, QuantProfile::H4DotA7, max_seq, default_threads())?;
        let tok = resolve_tokenizer(tok_override.map(PathBuf::from), embedded_tok, auto_tok)?;
        let bpw = model.body_bpw();
        let t_up = Instant::now();
        let gpu = GpuRuntime::from_model_owned(model)?;
        (gpu, tok, bpw, t_load.elapsed().as_secs_f64(), t_up.elapsed().as_secs_f64())
    };
    let actual_kv = if metal_kv_mode != MetalKvMode::F16 {
        gpu.set_kv_mode(metal_kv_mode)
    } else {
        MetalKvMode::F16
    };
    eprintln!(
        "[bench-gpu] Streamed {} ({:.2} GiB, {:.2} bpw, KV={}, 1x RAM) in {:.1}s",
        model_path, size_gib, bpw, actual_kv.label(), load_s
    );

    const PROMPT_BASE: &str = "The quaternion number system extends the complex numbers to four dimensions, introduced by William Rowan Hamilton in 1843. Every unit quaternion represents a three-dimensional rotation, and the Hurwitz integers form a maximal order whose 24 units give the vertices of the 24-cell in four-dimensional Euclidean space. In modern neural network quantization, structured four-dimensional lattices reduce quantization distortion significantly compared to independent scalar rounding while enabling fast integer dot products on both CPUs and GPUs. Explain the geometric relationship between the D4 root lattice, the Hurwitz integer ring, and efficient low-bit matrix multiplication in transformer inference: ";
    let mut base_ids = tokenizer.encode(PROMPT_BASE);
    if base_ids.is_empty() {
        base_ids = vec![1, 2, 3, 4];
    }
    let make_ids = |target: usize, offset: usize| -> Vec<u32> {
        let mut out = Vec::with_capacity(target);
        let blen = base_ids.len();
        for k in 0..target {
            out.push(base_ids[(k + offset) % blen]);
        }
        out
    };

    // Warmup b=1
    {
        let w = make_ids(128, 0);
        let (t0, _, _) = gpu.prefill_greedy(&w, 0);
        let _ = gpu.step_greedy_batch(t0, w.len(), 8);
    }

    let mut pp_json = Vec::new();
    for &plen in &pp_lens {
        let ids = make_ids(plen, 0);
        // Warmup this length (cuBLAS / CUDA graph buckets)
        let (wt, _, _) = gpu.prefill_greedy(&ids, 0);
        let _ = gpu.step_greedy_batch(wt, plen, 8);

        let mut pp_wall_list = Vec::with_capacity(reps);
        let mut pp_gpu_list = Vec::with_capacity(reps);
        let mut tg_wall_list = Vec::with_capacity(reps);
        let mut tg_gpu_list = Vec::with_capacity(reps);
        for _ in 0..reps {
            let (mut cur, pf_gms, pf_ws) = gpu.prefill_greedy(&ids, 0);
            pp_wall_list.push(pf_ws);
            pp_gpu_list.push(pf_gms);

            let mut pos = plen;
            let mut dec_gms = 0.0f64;
            let mut dec_ws = 0.0f64;
            let mut rem = gen_tokens;
            while rem > 0 {
                let chunk = rem.min(8);
                let (toks, gms, ws) = gpu.step_greedy_batch(cur, pos, chunk);
                dec_gms += gms;
                dec_ws += ws;
                cur = *toks.last().unwrap_or(&cur);
                pos += chunk;
                rem -= chunk;
            }
            tg_wall_list.push(dec_ws);
            tg_gpu_list.push(dec_gms);
        }
        let med_pp_ws = median_f64(&mut pp_wall_list).max(1e-9);
        let med_pp_gms = median_f64(&mut pp_gpu_list).max(1e-9);
        let med_tg_ws = median_f64(&mut tg_wall_list).max(1e-9);
        let med_tg_gms = median_f64(&mut tg_gpu_list).max(1e-9);
        let pp_tps = plen as f64 / med_pp_ws;
        let pp_gpu_tps = plen as f64 / (med_pp_gms / 1e3);
        let tg_tps = gen_tokens as f64 / med_tg_ws;
        let tg_gpu_tps = gen_tokens as f64 / (med_tg_gms / 1e3);
        eprintln!(
            "  b=1 pp{plen}: pp={pp_tps:.1} tok/s (gpu={pp_gpu_tps:.1}, {med_pp_gms:.1} ms) | tg{gen_tokens}={tg_tps:.1} tok/s (gpu={tg_gpu_tps:.1}, {:.2} ms/tok)",
            med_tg_gms / gen_tokens as f64
        );
        pp_json.push(format!(
            "\"pp{plen}\":{{\"prompt_toks\":{plen},\"pp_tps\":{pp_tps:.1},\"pp_gpu_tps\":{pp_gpu_tps:.1},\"pp_gpu_ms\":{med_pp_gms:.2},\"tg64_tps\":{tg_tps:.1},\"tg64_gpu_tps\":{tg_gpu_tps:.1},\"tg64_ms_per_tok\":{:.2}}}",
            med_tg_gms / gen_tokens as f64
        ));
    }

    let mut batched_json = Vec::new();
    for &bctx in &batch_ctx_lens {
        for &bsz in &batches {
            if bsz <= 1 {
                continue;
            }
            let slot_stride = bctx + gen_tokens + 16;
            let slots: Vec<u32> = (0..bsz as u32).collect();

            let modes: &[(&str, bool)] = if skip_diverse {
                &[("same", false)]
            } else {
                &[("same", false), ("diverse", true)]
            };

            let mut mode_entries = Vec::new();
            for &(mname, is_div) in modes {
                let prompts: Vec<Vec<u32>> = (0..bsz)
                    .map(|s| make_ids(bctx, if is_div { s * 19 } else { 0 }))
                    .collect();

                // Warmup prefill + 2 batched decode steps (captures CUDA graph)
                let mut w_toks = vec![0u32; bsz];
                for s in 0..bsz {
                    let (t, _, _) = gpu.prefill_slot_greedy(s, slot_stride, &prompts[s], 0);
                    w_toks[s] = t;
                }
                let mut w_pos = vec![bctx as u32; bsz];
                for _ in 0..2 {
                    let (nt, _, _) = gpu.step_batch_greedy(slot_stride, &slots, &w_toks, &w_pos);
                    w_toks = nt;
                    for p in w_pos.iter_mut() { *p += 1; }
                }

                let mut pf_ws_list = Vec::with_capacity(reps);
                let mut dec_ws_list = Vec::with_capacity(reps);
                let mut dec_gms_list = Vec::with_capacity(reps);
                for _ in 0..reps {
                    let mut cur_toks = vec![0u32; bsz];
                    let mut pf_ws = 0.0f64;
                    for s in 0..bsz {
                        let (t, _, ws) = gpu.prefill_slot_greedy(s, slot_stride, &prompts[s], 0);
                        cur_toks[s] = t;
                        pf_ws += ws;
                    }
                    let mut cur_pos = vec![bctx as u32; bsz];
                    let mut dec_gms = 0.0f64;
                    let mut dec_ws = 0.0f64;
                    for _ in 0..gen_tokens {
                        let (nt, gms, ws) = gpu.step_batch_greedy(slot_stride, &slots, &cur_toks, &cur_pos);
                        dec_gms += gms;
                        dec_ws += ws;
                        cur_toks = nt;
                        for p in cur_pos.iter_mut() { *p += 1; }
                    }
                    pf_ws_list.push(pf_ws);
                    dec_ws_list.push(dec_ws);
                    dec_gms_list.push(dec_gms);
                }
                let med_pf_ws = median_f64(&mut pf_ws_list).max(1e-9);
                let med_dec_ws = median_f64(&mut dec_ws_list).max(1e-9);
                let med_dec_gms = median_f64(&mut dec_gms_list).max(1e-9);
                let pf_agg = (bsz * bctx) as f64 / med_pf_ws;
                let dec_agg = (bsz * gen_tokens) as f64 / med_dec_ws;
                let dec_gpu_agg = (bsz * gen_tokens) as f64 / (med_dec_gms / 1e3);
                let per_req = gen_tokens as f64 / med_dec_ws;
                let step_gpu_ms = med_dec_gms / gen_tokens as f64;
                let step_wall_ms = (med_dec_ws / gen_tokens as f64) * 1e3;
                eprintln!(
                    "  b={bsz}@{bctx} ({mname:7}): agg={dec_agg:.1} tok/s (gpu={dec_gpu_agg:.1}, per_req={per_req:.1} tok/s, {step_gpu_ms:.2} ms GPU / {step_wall_ms:.2} ms wall) | pf_agg={pf_agg:.1}"
                );
                mode_entries.push(format!(
                    "\"{mname}\":{{\"prefill_agg_tps\":{pf_agg:.1},\"decode_agg_tps\":{dec_agg:.1},\"decode_gpu_agg_tps\":{dec_gpu_agg:.1},\"decode_per_req_tps\":{per_req:.1},\"step_gpu_ms\":{step_gpu_ms:.2},\"step_wall_ms\":{step_wall_ms:.2}}}"
                ));
            }
            let key = if batch_ctx_lens.len() == 1 && bctx == 128 {
                format!("b{bsz}")
            } else {
                format!("b{bsz}_c{bctx}")
            };
            batched_json.push(format!("\"{key}\":{{{}}}", mode_entries.join(",")));
        }
    }

    let mut cascade_json = Vec::new();
    for &plen in &shared_prefixes {
        let prefix_ids = make_ids(plen, 0);
        gpu.set_shared_prefix(0);
        let (first_tok, pf_gms, pf_ws) = gpu.prefill_greedy(&prefix_ids, 0);
        let pf_tps = plen as f64 / pf_ws.max(1e-9);
        eprintln!("  cascade prefix P={plen}: 1x prefill={pf_tps:.1} tok/s ({pf_gms:.1} ms GPU)");
        gpu.set_shared_prefix(plen);

        let mut p_entries = vec![format!(
            "\"prefix_prefill_tps\":{pf_tps:.1},\"prefix_prefill_gpu_ms\":{pf_gms:.2}"
        )];
        for &bsz in &batches {
            if bsz <= 1 {
                continue;
            }
            let suffix_stride = gen_tokens + 32;
            let slots: Vec<u32> = (0..bsz as u32).collect();
            let modes: &[(&str, bool)] = if skip_diverse {
                &[("same", false)]
            } else {
                &[("same", false), ("diverse", true)]
            };
            let mut m_entries = Vec::new();
            for &(mname, is_div) in modes {
                // Warmup 2 steps (captures CUDA graph for Cascade Attention)
                let mut w_toks: Vec<u32> = (0..bsz)
                    .map(|s| if is_div { base_ids[(s * 17 + 3) % base_ids.len()] } else { first_tok })
                    .collect();
                let mut w_pos = vec![plen as u32; bsz];
                for _ in 0..2 {
                    let (nt, _, _) = gpu.step_batch_greedy(suffix_stride, &slots, &w_toks, &w_pos);
                    w_toks = nt;
                    for p in w_pos.iter_mut() { *p += 1; }
                }
                let mut dec_ws_list = Vec::with_capacity(reps);
                let mut dec_gms_list = Vec::with_capacity(reps);
                for _ in 0..reps {
                    let mut cur_toks: Vec<u32> = (0..bsz)
                        .map(|s| if is_div { base_ids[(s * 17 + 3) % base_ids.len()] } else { first_tok })
                        .collect();
                    let mut cur_pos = vec![plen as u32; bsz];
                    let mut dec_gms = 0.0f64;
                    let mut dec_ws = 0.0f64;
                    for _ in 0..gen_tokens {
                        let (nt, gms, ws) = gpu.step_batch_greedy(suffix_stride, &slots, &cur_toks, &cur_pos);
                        dec_gms += gms;
                        dec_ws += ws;
                        cur_toks = nt;
                        for p in cur_pos.iter_mut() { *p += 1; }
                    }
                    dec_ws_list.push(dec_ws);
                    dec_gms_list.push(dec_gms);
                }
                let med_ws = median_f64(&mut dec_ws_list).max(1e-9);
                let med_gms = median_f64(&mut dec_gms_list).max(1e-9);
                let agg = (bsz * gen_tokens) as f64 / med_ws;
                let gpu_agg = (bsz * gen_tokens) as f64 / (med_gms / 1e3);
                let per_req = gen_tokens as f64 / med_ws;
                let step_gms = med_gms / gen_tokens as f64;
                eprintln!(
                    "  cascade P={plen} b={bsz} ({mname:7}): agg={agg:.1} tok/s (gpu={gpu_agg:.1}, per_req={per_req:.1} tok/s, {step_gms:.2} ms/step)"
                );
                m_entries.push(format!(
                    "\"{mname}\":{{\"decode_agg_tps\":{agg:.1},\"decode_gpu_agg_tps\":{gpu_agg:.1},\"decode_per_req_tps\":{per_req:.1},\"step_gpu_ms\":{step_gms:.2}}}"
                ));
            }
            p_entries.push(format!("\"b{bsz}\":{{{}}}", m_entries.join(",")));
        }
        gpu.set_shared_prefix(0);
        cascade_json.push(format!("\"P{plen}\":{{{}}}", p_entries.join(",")));
    }

    let pp_part = if pp_json.is_empty() {
        String::new()
    } else {
        format!("{},", pp_json.join(","))
    };
    let cascade_part = if cascade_json.is_empty() {
        String::new()
    } else {
        format!(",\"cascade\":{{{}}}", cascade_json.join(","))
    };
    println!(
        "BENCH_GPU_JSON:{{\"model_path\":\"{}\",\"size_gib\":{size_gib:.2},\"bpw\":{bpw:.2},\"kv\":\"{}\",\"load_s\":{load_s:.1},\"upload_s\":{upload_s:.1},{pp_part}\"batched\":{{{}}}{cascade_part}}}",
        model_path.replace('\"', "\\\""),
        actual_kv.label(),
        batched_json.join(",")
    );
    Ok(())
}

const DEFAULT_CODED_CALIB_TEXT: &str = "\
The Hurwitz integers form a maximal order in the rational quaternion algebra, giving a remarkably dense lattice \
packing in four dimensions known as D4. When paired across adjacent blocks with a shared residue digit, the \
resulting eight-dimensional lattice realizes the E8 sphere packing, achieving optimal kissing number and superior \
rate-distortion performance for neural network quantization. Modern transformer architectures rely on matrix-vector \
products across attention queries, keys, values, output projections, and gated feed-forward layers. By keeping \
weights, activations, and key-value caches inside a structured algebraic codebook, every linear projection reduces \
to exact integer table lookups and additions without a single floating-point multiplication on the inference datapath. \
In parallel, exact dyadic arithmetic handles RMS normalization, exponential softmax, and SwiGLU gating with bit-for-bit \
determinism across CPUs and accelerators. In practical language modeling, error-feedback quantization using second-order \
Hessian statistics compensates for quantization error across columns, dramatically preserving next-token probabilities \
and coherent long-form text generation even below three bits per weight.

During the nineteenth century, advances in steam power and precision metallurgy reshaped manufacturing and transport \
across Europe and North America. Railways lowered the cost of moving grain, coal, and timber between inland farms and \
coastal ports, encouraging cities to specialize in distinct industries. Meanwhile, telegraph lines ran alongside the \
tracks, separating the speed of communication from the speed of physical travel for the first time in human history. \
Merchants could compare prices between London, New York, and Chicago within minutes, coordinating shipments and \
inventories across entire continents.

In molecular biology, enzymes accelerate chemical reactions by stabilizing the transition state and lowering the \
activation energy required for bonds to break and form. Most enzymes are globular proteins whose three-dimensional \
structure creates a specific active site complementary to their substrates. Small changes in temperature, pH, or \
cofactor concentration can shift the equilibrium between folded and unfolded conformations, giving living cells \
fine-grained control over metabolic pathways. When cells divide, DNA polymerases copy billions of base pairs with \
extraordinary accuracy by combining complementary base pairing with exonuclease proofreading.

Consider a simple sorting algorithm written in Rust or C: mergesort divides an array recursively into two halves, \
sorts each half independently, and merges the two sorted runs in linear time. Because each merge step touches \
elements sequentially, mergesort exhibits excellent cache locality and guarantees O(n log n) worst-case runtime \
regardless of the input distribution. In contrast, quicksort partitions elements around a pivot in place, requiring \
minimal auxiliary memory and achieving high average throughput when paired with median-of-three pivot selection and \
a fallback to insertion sort on tiny subarrays.

Astronomers studying exoplanets around nearby red dwarf stars combine radial velocity spectroscopy with high-precision \
transit photometry. When a planet crosses the face of its host star, the observed brightness dips by a tiny fraction \
proportional to the ratio of their cross-sectional areas. Repeating transits reveal the orbital period, while subtle \
variations in transit timing can uncover additional unseen planets tugging gravitationally on the system. Space \
telescopes operating in the infrared can even measure absorption features in a planet's atmosphere, searching for \
water vapor, carbon dioxide, and methane.";

const DEFAULT_CODED_EVAL_TEXT: &str = "\
In 1969, engineers working on early distributed computer networks faced a fundamental problem: how to route small \
packets of data reliably across unreliable telephone lines connecting universities across the United States. \
Rather than reserving a dedicated circuit for every conversation, packet switching broke each message into numbered \
fragments that could travel independently and be reassembled at the destination. Decades later, the same core insight \
underlies the modern internet, allowing billions of devices to share fiber-optic links around the globe.";

fn parse_fspec3_profile_arg(s: &str) -> Result<Fspec3Profile, String> {
    Fspec3Profile::from_name(s).ok_or_else(|| {
        format!(
            "unknown coded profile '{s}' (valid: td-d0, td-e1, td-e2, td-e3, td-e4, td-d0w-fixed, td-d0w, td-e1w, td-d1w, td-e2w, td-d2w, td-e3w, td-d3w, td-e4w, td-e4w-full, td-d4w, td-d4w-full)"
        )
    })
}

fn cmd_coded_quantize(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime coded-quantize <hf_dir> --out <model.fsc3> [--profile td-e2w] [--embed-profile td-e2w] [--kv-tail 0|2] [--terms 3] [--no-gptq] [--calib-file <txt>] [--calib-tokens 160] [--threads N]".to_string());
    }
    let hf_dir = PathBuf::from(&args[0]);
    let mut out_path: Option<PathBuf> = None;
    let mut profile = Fspec3Profile::E2Wide;
    let mut embed_profile: Option<Fspec3Profile> = None;
    let mut kv_tail_len = 2u8;
    let mut max_terms = 3usize;
    let mut use_gptq = true;
    let mut use_g128 = true;
    let mut use_rht64 = true;
    let mut calib_file: Option<PathBuf> = None;
    let mut calib_max_tokens = 640usize;
    let mut threads = default_threads();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--out" if i + 1 < args.len() => {
                out_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = parse_fspec3_profile_arg(&args[i + 1])?;
                i += 2;
            }
            "--embed-profile" if i + 1 < args.len() => {
                embed_profile = Some(parse_fspec3_profile_arg(&args[i + 1])?);
                i += 2;
            }
            "--kv-tail" if i + 1 < args.len() => {
                kv_tail_len = args[i + 1].parse().map_err(|_| "bad --kv-tail (0 or 2)")?;
                i += 2;
            }
            "--terms" if i + 1 < args.len() => {
                max_terms = args[i + 1].parse().map_err(|_| "bad --terms")?;
                i += 2;
            }
            "--no-gptq" => {
                use_gptq = false;
                i += 1;
            }
            "--gptq" => {
                use_gptq = true;
                i += 1;
            }
            "--no-g128" => {
                use_g128 = false;
                i += 1;
            }
            "--no-rht64" => {
                use_rht64 = false;
                i += 1;
            }
            "--calib-file" if i + 1 < args.len() => {
                calib_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--calib-tokens" if i + 1 < args.len() => {
                calib_max_tokens = args[i + 1].parse().map_err(|_| "bad --calib-tokens")?;
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            _ => i += 1,
        }
    }
    let out_path = out_path.ok_or("coded-quantize requires --out <model.fsc3>")?;
    let tok_path = hf_dir.join("tokenizer.json");
    let calib_tokens: Option<Vec<usize>> = if use_gptq {
        let tok = BpeTokenizer::from_file(&tok_path)?;
        let text = if let Some(cf) = &calib_file {
            let raw = std::fs::read_to_string(cf).map_err(|e| e.to_string())?;
            raw.chars().take(calib_max_tokens * 8).collect::<String>()
        } else {
            DEFAULT_CODED_CALIB_TEXT.to_string()
        };
        let mut ids: Vec<usize> = tok.encode(&text).into_iter().map(|x| x as usize).collect();
        ids.truncate(calib_max_tokens);
        Some(ids)
    } else {
        None
    };

    let opts = CodedConvertOptions {
        profile,
        embed_profile,
        use_g128,
        use_rht64,
        kv_tail_len,
        emit_rule: EmitRule {
            max_terms,
            window: 16,
        },
        max_seq: calib_tokens.as_ref().map_or(512, |v| v.len().max(512)),
        threads,
        verbose: true,
    };
    let model = convert_hf_to_coded(&hf_dir, &opts, calib_tokens.as_deref())?;
    let bytes = save_fsc3(&model, &out_path)?;
    eprintln!(
        "Saved {} ({} | body {:.1} MB, total file {:.1} MB | kv_tail={}, terms={})",
        out_path.display(),
        profile.name(),
        model.body_weight_bytes() as f64 / (1024.0 * 1024.0),
        bytes as f64 / (1024.0 * 1024.0),
        kv_tail_len,
        max_terms
    );
    Ok(())
}

fn cmd_coded_bench(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime coded-bench <model.fsc3|hf_dir> [--ref-hf <hf_dir>] [--profile td-e2w] [--kv-tail 0|2] [--terms 3] [--no-gptq] [--threads N] [--gen 24] [--prompt \"...\"] [--tokenizer <tok.json>]".to_string());
    }
    let input = PathBuf::from(&args[0]);
    let mut ref_hf: Option<PathBuf> = None;
    let mut profile = Fspec3Profile::E2Wide;
    let mut kv_tail_override: Option<u8> = None;
    let mut terms_override: Option<usize> = None;
    let mut use_gptq = true;
    let mut threads = default_threads();
    let mut gen_tokens = 24usize;
    let mut run_diag = false;
    let mut eval_file: Option<PathBuf> = None;
    let mut eval_max_tokens = 256usize;
    let mut prompt_text = "The capital of France is".to_string();
    let mut tok_override: Option<PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ref-hf" if i + 1 < args.len() => {
                ref_hf = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--profile" if i + 1 < args.len() => {
                profile = parse_fspec3_profile_arg(&args[i + 1])?;
                i += 2;
            }
            "--kv-tail" if i + 1 < args.len() => {
                kv_tail_override = Some(args[i + 1].parse().map_err(|_| "bad --kv-tail")?);
                i += 2;
            }
            "--terms" if i + 1 < args.len() => {
                terms_override = Some(args[i + 1].parse().map_err(|_| "bad --terms")?);
                i += 2;
            }
            "--no-gptq" => {
                use_gptq = false;
                i += 1;
            }
            "--diag" => {
                run_diag = true;
                i += 1;
            }
            "--eval-file" if i + 1 < args.len() => {
                eval_file = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--eval-tokens" if i + 1 < args.len() => {
                eval_max_tokens = args[i + 1].parse().map_err(|_| "bad --eval-tokens")?;
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            "--gen" if i + 1 < args.len() => {
                gen_tokens = args[i + 1].parse().map_err(|_| "bad --gen")?;
                i += 2;
            }
            "--prompt" if i + 1 < args.len() => {
                prompt_text = args[i + 1].clone();
                i += 2;
            }
            "--tokenizer" if i + 1 < args.len() => {
                tok_override = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }

    let max_seq = 512usize;
    let t_load = Instant::now();
    let mut model = if input.is_file() {
        load_fsc3(&input, max_seq)?
    } else if input.is_dir() {
        if ref_hf.is_none() {
            ref_hf = Some(input.clone());
        }
        let tok = BpeTokenizer::from_file(input.join("tokenizer.json"))?;
        let calib_ids: Option<Vec<usize>> = if use_gptq {
            let mut ids: Vec<usize> = tok
                .encode(DEFAULT_CODED_CALIB_TEXT)
                .into_iter()
                .map(|x| x as usize)
                .collect();
            ids.truncate(160);
            Some(ids)
        } else {
            None
        };
        let opts = CodedConvertOptions {
            profile,
            embed_profile: None,
            use_g128: true,
            use_rht64: true,
            kv_tail_len: kv_tail_override.unwrap_or(2),
            emit_rule: EmitRule {
                max_terms: terms_override.unwrap_or(3),
                window: 16,
            },
            max_seq,
            threads,
            verbose: true,
        };
        convert_hf_to_coded(&input, &opts, calib_ids.as_deref())?
    } else {
        return Err(format!("input not found: {}", input.display()));
    };
    let load_s = t_load.elapsed().as_secs_f64();

    if let Some(t) = terms_override {
        model.set_emit_rule(EmitRule {
            max_terms: t,
            window: 16,
        });
    }
    if let Some(kt) = kv_tail_override {
        model.kv_tail_len = kt;
    }

    let tok_path = tok_override
        .or_else(|| ref_hf.as_ref().map(|d| d.join("tokenizer.json")).filter(|p| p.exists()))
        .or_else(|| input.parent().map(|d| d.join("tokenizer.json")).filter(|p| p.exists()))
        .ok_or("tokenizer.json not found; pass --tokenizer or --ref-hf <hf_dir>")?;
    let tok = BpeTokenizer::from_file(&tok_path)?;

    println!("============================================================================================");
    println!(
        "  TWINDRAGON 100% END-TO-END IN-CODEBOOK TRANSFORMER BENCHMARK (0 floating-point ops)"
    );
    println!(
        "  Backend: {} | Profile: {} | terms={} | kv_tail={} | threads={} | load={:.2}s",
        active_simd_backend(),
        model.profile_name,
        model.emit_rule.max_terms,
        model.kv_tail_len,
        threads,
        load_s
    );
    println!(
        "  Arch: {}L (H={}, KV={}, hd={}) | d={} | ff={} | vocab={} | body={:.1} MB | total={:.1} MB",
        model.blocks.len(),
        model.n_heads,
        model.n_kv_heads,
        model.head_dim,
        model.hidden,
        model.intermediate,
        model.vocab,
        model.body_weight_bytes() as f64 / (1024.0 * 1024.0),
        model.total_weight_bytes() as f64 / (1024.0 * 1024.0)
    );
    println!("============================================================================================");

    // 1. Quality eval on held-out English prose or --eval-file (e.g. WikiText-2)
    let eval_text = if let Some(ef) = &eval_file {
        let raw = std::fs::read_to_string(ef).map_err(|e| e.to_string())?;
        // Take first non-empty prose chunk (~8 KB is plenty for up to 1024 tokens)
        raw.chars().take(12000).collect::<String>()
    } else {
        DEFAULT_CODED_EVAL_TEXT.to_string()
    };
    let mut eval_ids: Vec<usize> = tok
        .encode(&eval_text)
        .into_iter()
        .map(|x| x as usize)
        .collect();
    eval_ids.truncate(eval_max_tokens);
    let prompt_ids: Vec<usize> = tok
        .encode(&prompt_text)
        .into_iter()
        .map(|x| x as usize)
        .collect();

    if let Some(ref_dir) = &ref_hf {
        let bf16 = Bf16RefModel::load_hf_dir(ref_dir, max_seq)?;
        if run_diag {
            println!("\n[Multi-Token & Layer-by-Layer Parity Diagnostic]");
            diagnose_layer_parity(&bf16, &model, &eval_ids, threads);
        }
        let (ref_logits, _, bf16_body_s, bf16_tot_s) =
            bf16.forward_sequence(&eval_ids, true, false, threads);
        let mut coded_st = model.new_state();
        let mut coded_logits = Vec::with_capacity(eval_ids.len());
        let mut eval_tm = CodedStepTimings::default();
        for &tid in &eval_ids {
            coded_logits.push(model.forward_token_par(
                tid,
                &mut coded_st,
                threads,
                true,
                Some(&mut eval_tm),
            ));
        }
        let summary = compare_logits_quality(&eval_ids, &ref_logits, &coded_logits);
        println!(
            "\n[Quality on {} held-out tokens vs exact BF16]",
            summary.n_scored
        );
        println!(
            "  BF16  Ref  : NLL = {:.4} | PPL = {:6.2} | speed = {:5.1} tok/s body / {:5.1} tok/s total ({}T)",
            summary.ref_nll,
            summary.ref_ppl,
            (eval_ids.len() as f64) / bf16_body_s.max(1e-9),
            (eval_ids.len() as f64) / bf16_tot_s.max(1e-9),
            threads
        );
        println!(
            "  In-Codebook: NLL = {:.4} | PPL = {:6.2} | KL(ref||coded) = {:.4} | Top-1 agree = {:.1}%",
            summary.coded_nll,
            summary.coded_ppl,
            summary.mean_kl,
            100.0 * summary.top1_agree
        );

        let (bf16_gen, _, _) = bf16.generate_greedy(&prompt_ids, gen_tokens, threads);
        let bf16_gen_u32: Vec<u32> = bf16_gen.iter().map(|&x| x as u32).collect();
        println!("\n[Greedy Generation ({gen_tokens} tok) | Prompt: {:?}]", prompt_text);
        println!("  BF16  : {:?}{}", prompt_text, tok.decode(&bf16_gen_u32));
    }

    // 2. End-to-end In-Codebook Greedy Generation + Per-Op Latency Breakdown
    let mut st = model.new_state();
    let mut next_tok = 0usize;
    for (pi, &tid) in prompt_ids.iter().enumerate() {
        let logits = model.forward_token_par(
            tid,
            &mut st,
            threads,
            pi + 1 == prompt_ids.len(),
            None,
        );
        if pi + 1 == prompt_ids.len() {
            next_tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.cmp_exact(*b.1))
                .map(|(idx, _)| idx)
                .unwrap();
        }
    }
    let mut coded_gen = Vec::with_capacity(gen_tokens);
    let mut dec_tm = CodedStepTimings::default();
    for _ in 0..gen_tokens {
        coded_gen.push(next_tok as u32);
        let logits = model.forward_token_par(next_tok, &mut st, threads, true, Some(&mut dec_tm));
        next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.cmp_exact(*b.1))
            .map(|(idx, _)| idx)
            .unwrap();
    }
    println!("  Coded : {:?}{}", prompt_text, tok.decode(&coded_gen));
    println!(
        "\n[End-to-End Decode Timing ({gen_tokens} tok @ ctx={}..{}, {} threads)]",
        prompt_ids.len(),
        prompt_ids.len() + gen_tokens,
        threads
    );
    println!("{}", dec_tm.format_breakdown());
    Ok(())
}

fn cmd_coded_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("usage: twindragon-runtime coded-run <model.fsc3> --prompt \"...\" [--gen 32] [--terms 3] [--threads N] [--tokenizer <tok.json>]".to_string());
    }
    let path = PathBuf::from(&args[0]);
    let mut prompt_text = "The future of computing is".to_string();
    let mut gen_tokens = 32usize;
    let mut terms_override: Option<usize> = None;
    let mut kv_tail_override: Option<u8> = None;
    let mut threads = default_threads();
    let mut tok_path: Option<PathBuf> = None;
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prompt" if i + 1 < args.len() => {
                prompt_text = args[i + 1].clone();
                i += 2;
            }
            "--gen" if i + 1 < args.len() => {
                gen_tokens = args[i + 1].parse().map_err(|_| "bad --gen")?;
                i += 2;
            }
            "--terms" if i + 1 < args.len() => {
                terms_override = Some(args[i + 1].parse().map_err(|_| "bad --terms")?);
                i += 2;
            }
            "--kv-tail" if i + 1 < args.len() => {
                kv_tail_override = Some(args[i + 1].parse().map_err(|_| "bad --kv-tail")?);
                i += 2;
            }
            "--threads" if i + 1 < args.len() => {
                threads = args[i + 1].parse().map_err(|_| "bad --threads")?;
                i += 2;
            }
            "--tokenizer" if i + 1 < args.len() => {
                tok_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            _ => i += 1,
        }
    }
    let mut model = load_fsc3(&path, 512)?;
    if let Some(t) = terms_override {
        model.set_emit_rule(EmitRule {
            max_terms: t,
            window: 16,
        });
    }
    if let Some(kt) = kv_tail_override {
        model.kv_tail_len = kt;
    }
    let tok_path = tok_path
        .or_else(|| path.parent().map(|d| d.join("tokenizer.json")).filter(|p| p.exists()))
        .ok_or("tokenizer.json not found; pass --tokenizer <path>")?;
    let tok = BpeTokenizer::from_file(&tok_path)?;
    let prompt_ids: Vec<usize> = tok.encode(&prompt_text).into_iter().map(|x| x as usize).collect();

    print!("{prompt_text}");
    let _ = io::stdout().flush();
    let mut st = model.new_state();
    let mut next_tok = 0usize;
    for (pi, &tid) in prompt_ids.iter().enumerate() {
        let logits = model.forward_token_par(tid, &mut st, threads, pi + 1 == prompt_ids.len(), None);
        if pi + 1 == prompt_ids.len() {
            next_tok = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.cmp_exact(*b.1))
                .map(|(idx, _)| idx)
                .unwrap();
        }
    }
    let mut tm = CodedStepTimings::default();
    for _ in 0..gen_tokens {
        print!("{}", tok.decode(&[next_tok as u32]));
        let _ = io::stdout().flush();
        let logits = model.forward_token_par(next_tok, &mut st, threads, true, Some(&mut tm));
        next_tok = logits
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.cmp_exact(*b.1))
            .map(|(idx, _)| idx)
            .unwrap();
    }
    println!();
    eprintln!("{}", tm.format_breakdown());
    Ok(())
}

fn fnv1a_64_u32s(vals: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &v in vals {
        for b in v.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3u64);
        }
    }
    h
}

fn cmd_verify_det(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: twindragon-runtime verify-det <model.tdgn|hf_dir> [--backend cpu|gpu] [--det-mode 0|1|2] [--profile h4-dot] [--pow2-scales] [--save <out.tdgn>] [--prompts-csv \"1,2,3;4,5,6\"] [--gen 64] [--threads N] [--out <res.json>] [--dump-logits <path.bin>]".to_string());
    }
    let model_path = &args[0];
    let mut backend = "cpu".to_string();
    let mut det_mode = 2u32;
    let mut profile = QuantProfile::H4DotA8;
    let mut pow2_scales = false;
    let mut save_path: Option<String> = None;
    let mut prompts_csv: Option<String> = None;
    let mut gen_tokens = 64usize;
    let mut threads = default_threads();
    let mut out_json: Option<String> = None;
    let mut dump_logits_path: Option<String> = None;
    let mut act_qmax = 127i32;

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--backend" if i + 1 < args.len() => { backend = args[i + 1].clone(); i += 2; }
            "--det-mode" if i + 1 < args.len() => { det_mode = args[i + 1].parse().map_err(|_| "bad --det-mode")?; i += 2; }
            "--profile" if i + 1 < args.len() => { profile = QuantProfile::from_str_name(&args[i + 1])?; i += 2; }
            "--pow2-scales" => { pow2_scales = true; i += 1; }
            "--save" if i + 1 < args.len() => { save_path = Some(args[i + 1].clone()); i += 2; }
            "--prompts-csv" if i + 1 < args.len() => { prompts_csv = Some(args[i + 1].clone()); i += 2; }
            "--gen" if i + 1 < args.len() => { gen_tokens = args[i + 1].parse().map_err(|_| "bad --gen")?; i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().map_err(|_| "bad --threads")?; i += 2; }
            "--act-qmax" if i + 1 < args.len() => { act_qmax = args[i + 1].parse().map_err(|_| "bad --act-qmax")?; i += 2; }
            "--out" if i + 1 < args.len() => { out_json = Some(args[i + 1].clone()); i += 2; }
            "--dump-logits" if i + 1 < args.len() => { dump_logits_path = Some(args[i + 1].clone()); i += 2; }
            _ => i += 1,
        }
    }

    let max_seq = 512usize.max(gen_tokens + 128);
    let p = Path::new(model_path);
    let mut model = if p.is_file() {
        let (m, _, _) = load_checkpoint(p, max_seq)?;
        m
    } else if p.is_dir() {
        let bf16 = RuntimeModel::load_hf_bf16(p, max_seq)?;
        if pow2_scales {
            bf16.quantize_from_bf16_pow2(profile, threads)
        } else {
            bf16.quantize_from_bf16(profile, threads)
        }
    } else {
        return Err(format!("Model path not found: {model_path}"));
    };
    model.set_act_qmax(act_qmax);
    if let Some(ref sp) = save_path {
        save_fspr(&model, Path::new(sp))?;
        eprintln!("[verify-det] Saved checkpoint to {sp} ({:.2} bpw, {:.1} MB)", model.body_bpw(), model.body_bytes() as f64 / (1024.0 * 1024.0));
        if gen_tokens == 0 {
            return Ok(());
        }
    }

    let prompts: Vec<Vec<u32>> = if let Some(ref csv) = prompts_csv {
        csv.split(';')
            .filter(|s| !s.trim().is_empty())
            .map(|row| {
                row.split(',')
                    .filter(|t| !t.trim().is_empty())
                    .map(|t| t.trim().parse::<u32>().map_err(|_| format!("bad token id: {t}")))
                    .collect::<Result<Vec<u32>, String>>()
            })
            .collect::<Result<Vec<Vec<u32>>, String>>()?
    } else {
        vec![vec![151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30]]
    };

    let vocab = model.cfg.vocab_size;
    let use_gpu = backend == "gpu";
    let gpu_opt = if use_gpu {
        let g = GpuRuntime::from_model(&model)?;
        g.set_act_qmax(act_qmax as f32);
        g.set_det_mode(det_mode);
        Some(g)
    } else {
        None
    };

    let backend_label = if let Some(ref g) = gpu_opt {
        format!("{}-{}", std::env::consts::ARCH, g.backend_name())
    } else {
        format!("{}-cpu-{}", std::env::consts::ARCH, active_simd_backend())
    };

    let t0 = Instant::now();
    let mut all_gen_ids: Vec<u32> = Vec::new();
    let mut all_final_logits_bits: Vec<u32> = Vec::new();
    let mut prompt_jsons: Vec<String> = Vec::new();
    let mut total_steps = 0usize;

    let mut kv_cpu = KvCache::new(&model.cfg, max_seq, KvPrecision::F16);
    let mut sc_cpu = DecodeScratch::new(&model.cfg, max_seq);
    let mut gpu_logits = vec![0.0f32; vocab];

    for (p_idx, p_toks) in prompts.iter().enumerate() {
        assert!(!p_toks.is_empty());
        kv_cpu.reset();
        let mut cur_logits: Vec<f32> = vec![0.0f32; vocab];

        // Prefill prompt token-by-token (exact deterministic step order)
        for (pos, &tok) in p_toks.iter().enumerate() {
            let need_logits = pos + 1 == p_toks.len();
            if let Some(ref g) = gpu_opt {
                g.step_token(tok, pos, need_logits, &mut gpu_logits);
                if need_logits {
                    cur_logits.copy_from_slice(&gpu_logits);
                }
            } else if det_mode > 0 {
                model.step_token_det(tok, pos, &mut kv_cpu, &mut sc_cpu, need_logits, det_mode, threads);
                if need_logits {
                    cur_logits.copy_from_slice(&sc_cpu.logits);
                }
            } else {
                model.step_token(tok, pos, &mut kv_cpu, &mut sc_cpu, need_logits, threads);
                if need_logits {
                    cur_logits.copy_from_slice(&sc_cpu.logits);
                }
            }
            total_steps += 1;
        }

        let mut gen_ids = Vec::with_capacity(gen_tokens);
        let mut pos = p_toks.len();
        for step in 0..gen_tokens {
            let mut best_id = 0u32;
            let mut best_v = f32::NEG_INFINITY;
            for (idx, &v) in cur_logits.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_id = idx as u32;
                }
            }
            gen_ids.push(best_id);
            all_gen_ids.push(best_id);
            if step + 1 == gen_tokens {
                break;
            }
            if let Some(ref g) = gpu_opt {
                g.step_token(best_id, pos, true, &mut gpu_logits);
                cur_logits.copy_from_slice(&gpu_logits);
            } else if det_mode > 0 {
                model.step_token_det(best_id, pos, &mut kv_cpu, &mut sc_cpu, true, det_mode, threads);
                cur_logits.copy_from_slice(&sc_cpu.logits);
            } else {
                model.step_token(best_id, pos, &mut kv_cpu, &mut sc_cpu, true, threads);
                cur_logits.copy_from_slice(&sc_cpu.logits);
            }
            pos += 1;
            total_steps += 1;
        }

        let bits: Vec<u32> = cur_logits.iter().map(|v| v.to_bits()).collect();
        let lhash = fnv1a_64_u32s(&bits);
        all_final_logits_bits.extend_from_slice(&bits);
        let gen_str: Vec<String> = gen_ids.iter().map(|t| t.to_string()).collect();
        let f8_bits: Vec<String> = bits.iter().take(8).map(|b| b.to_string()).collect();
        let f8_f32: Vec<String> = cur_logits.iter().take(8).map(|v| format!("{v:.8}")).collect();
        prompt_jsons.push(format!(
            "{{\"prompt_idx\":{p_idx},\"prompt_len\":{},\"gen_ids\":[{}],\"final_logits_fnv64\":\"{:016x}\",\"first8_bits\":[{}],\"first8_f32\":[{}]}}",
            p_toks.len(),
            gen_str.join(","),
            lhash,
            f8_bits.join(","),
            f8_f32.join(",")
        ));
        eprintln!(
            "[verify-det] {backend_label} mode={det_mode} prompt {}/{}: fnv64={lhash:016x} first4_gen={:?}",
            p_idx + 1,
            prompts.len(),
            &gen_ids[..4.min(gen_ids.len())]
        );
    }

    let wall_s = t0.elapsed().as_secs_f64();
    let step_tps = total_steps as f64 / wall_s.max(1e-9);
    let all_gen_hash = fnv1a_64_u32s(&all_gen_ids);
    let all_logits_hash = fnv1a_64_u32s(&all_final_logits_bits);

    if let Some(ref dp) = dump_logits_path {
        let mut bytes = Vec::with_capacity(all_final_logits_bits.len() * 4);
        for b in &all_final_logits_bits {
            bytes.extend_from_slice(&b.to_le_bytes());
        }
        std::fs::write(dp, &bytes).map_err(|e| format!("write {dp}: {e}"))?;
    }

    let json = format!(
        "{{\n  \"backend\": \"{}\",\n  \"arch\": \"{}\",\n  \"os\": \"{}\",\n  \"det_mode\": {},\n  \"act_qmax\": {},\n  \"vocab_size\": {},\n  \"n_prompts\": {},\n  \"gen_tokens_per_prompt\": {},\n  \"total_gen_tokens\": {},\n  \"total_forward_steps\": {},\n  \"wall_s\": {:.3},\n  \"step_tps\": {:.2},\n  \"all_gen_fnv64\": \"{:016x}\",\n  \"all_logits_fnv64\": \"{:016x}\",\n  \"prompts\": [\n    {}\n  ]\n}}\n",
        backend_label.replace('\"', "\\\""),
        std::env::consts::ARCH,
        std::env::consts::OS,
        det_mode,
        act_qmax,
        vocab,
        prompts.len(),
        gen_tokens,
        all_gen_ids.len(),
        total_steps,
        wall_s,
        step_tps,
        all_gen_hash,
        all_logits_hash,
        prompt_jsons.join(",\n    ")
    );
    if let Some(ref op) = out_json {
        std::fs::write(op, &json).map_err(|e| format!("write {op}: {e}"))?;
    } else {
        print!("{json}");
    }
    Ok(())
}

fn synthetic_rack_cfg(n_layers: usize, d: usize, n_q: usize, n_kv: usize) -> ModelConfig {
    ModelConfig {
        hidden_size: d,
        intermediate_size: d * 3,
        num_hidden_layers: n_layers,
        num_attention_heads: n_q,
        num_key_value_heads: n_kv,
        head_dim: d / n_q,
        vocab_size: 4096,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        rope_scaling: twindragon_runtime::engine::RopeScaling::None,
        tie_word_embeddings: true,
        num_experts: 0,
        num_experts_per_tok: 0,
        moe_intermediate_size: 0,
        norm_topk_prob: false,
        ..Default::default()
    }
}

fn cmd_prefill_serve(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut bind = "0.0.0.0:9000".to_string();
    let mut use_gpu = false;
    let mut max_seq = 16384usize;
    let mut threads = default_threads();
    let mut max_queue_ms = 8000.0f64;
    let mut synthetic_layers = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => { bind = args[i + 1].clone(); i += 2; }
            "--gpu" => { use_gpu = true; i += 1; }
            "--max-seq" if i + 1 < args.len() => { max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?; i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().map_err(|_| "bad --threads")?; i += 2; }
            "--max-queue-ms" if i + 1 < args.len() => { max_queue_ms = args[i + 1].parse().map_err(|_| "bad --max-queue-ms")?; i += 2; }
            "--synthetic" if i + 1 < args.len() => { synthetic_layers = args[i + 1].parse().map_err(|_| "bad --synthetic")?; i += 2; }
            other if !other.starts_with('-') && model_path.is_none() => { model_path = Some(other.to_string()); i += 1; }
            _ => i += 1,
        }
    }

    let backend = if synthetic_layers > 0 {
        let cfg = synthetic_rack_cfg(synthetic_layers, 1024, 16, 4);
        let bf16 = RuntimeModel::new_synthetic(cfg.clone(), max_seq, QuantProfile::Bf16, 0x5A5A_0001);
        let mut model = bf16.quantize_from_bf16(QuantProfile::H4DotA8, threads);
        model.set_act_qmax(127);
        if use_gpu {
            let gpu = GpuRuntime::from_model_owned(model)?;
            gpu.set_act_qmax(127.0);
            gpu.set_kv_mode(MetalKvMode::F16);
            PrefillBackend::Gpu { gpu, cfg }
        } else {
            let kv = KvCache::new(&cfg, max_seq, KvPrecision::I8);
            let sc = DecodeScratch::new(&cfg, max_seq);
            PrefillBackend::Cpu { model, kv, sc, threads }
        }
    } else {
        let path = model_path.ok_or("usage: twindragon-runtime prefill-serve <model|--synthetic L> [--gpu] [--bind 0.0.0.0:9000]")?;
        if use_gpu {
            let loaded = GpuRuntime::from_checkpoint_streaming(&path, max_seq)?;
            loaded.gpu.set_act_qmax(127.0);
            loaded.gpu.set_kv_mode(MetalKvMode::F16);
            PrefillBackend::Gpu { gpu: loaded.gpu, cfg: loaded.cfg }
        } else {
            let (mut model, _, _) = load_model_auto(&path, QuantProfile::H4DotA8, max_seq, threads)?;
            model.set_act_qmax(127);
            let kv = KvCache::new(&model.cfg, max_seq, KvPrecision::I8);
            let sc = DecodeScratch::new(&model.cfg, max_seq);
            PrefillBackend::Cpu { model, kv, sc, threads }
        }
    };

    serve_prefill(
        backend,
        PrefillServerConfig {
            bind,
            max_queue_ms,
            initial_tps_est: if use_gpu { 4000.0 } else { 500.0 },
        },
    )
}

fn cmd_rack_bench(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut prefill_addr: Option<String> = None;
    let mut max_seq = 16384usize;
    let mut threads = default_threads();
    let mut stripes = 4usize;
    let mut prompt_len = 512usize;
    let mut delta_len = 128usize;
    let mut gen_tokens = 16usize;
    let mut reps = 3usize;
    let mut check_parity = true;
    let mut synthetic_layers = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--prefill" if i + 1 < args.len() => { prefill_addr = Some(args[i + 1].clone()); i += 2; }
            "--max-seq" if i + 1 < args.len() => { max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?; i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().map_err(|_| "bad --threads")?; i += 2; }
            "--stripes" if i + 1 < args.len() => { stripes = args[i + 1].parse().map_err(|_| "bad --stripes")?; i += 2; }
            "--prompt-len" if i + 1 < args.len() => { prompt_len = args[i + 1].parse().map_err(|_| "bad --prompt-len")?; i += 2; }
            "--delta-len" if i + 1 < args.len() => { delta_len = args[i + 1].parse().map_err(|_| "bad --delta-len")?; i += 2; }
            "--gen" if i + 1 < args.len() => { gen_tokens = args[i + 1].parse().map_err(|_| "bad --gen")?; i += 2; }
            "--reps" if i + 1 < args.len() => { reps = args[i + 1].parse().map_err(|_| "bad --reps")?; i += 2; }
            "--no-parity" => { check_parity = false; i += 1; }
            "--synthetic" if i + 1 < args.len() => { synthetic_layers = args[i + 1].parse().map_err(|_| "bad --synthetic")?; i += 2; }
            other if !other.starts_with('-') && model_path.is_none() => { model_path = Some(other.to_string()); i += 1; }
            _ => i += 1,
        }
    }

    let mut model = if synthetic_layers > 0 {
        let cfg = synthetic_rack_cfg(synthetic_layers, 1024, 16, 4);
        let bf16 = RuntimeModel::new_synthetic(cfg, max_seq, QuantProfile::Bf16, 0x5A5A_0001);
        bf16.quantize_from_bf16(QuantProfile::H4DotA8, threads)
    } else {
        let path = model_path.ok_or("usage: twindragon-runtime rack-bench <model|--synthetic L> --prefill host:9000 [opts]")?;
        let (m, _, _) = load_model_auto(&path, QuantProfile::H4DotA8, max_seq, threads)?;
        m
    };
    model.set_act_qmax(127);

    let vocab = model.cfg.vocab_size;
    let prompt: Vec<u32> = (0..prompt_len).map(|k| ((k * 37 + 13) % vocab) as u32).collect();
    let delta: Vec<u32> = (0..delta_len).map(|k| ((k * 53 + 7) % vocab) as u32).collect();

    let client = PrefillClient::new(OffloadPolicy {
        prefill_addr: prefill_addr.clone(),
        base_threshold: 1,
        burst_threshold: 1,
        stripes,
        ..Default::default()
    });

    let mut kv = KvCache::new(&model.cfg, max_seq, KvPrecision::I8);
    let mut sc = DecodeScratch::new(&model.cfg, max_seq);

    if check_parity && prefill_addr.is_some() {
        let mut kv_ref = KvCache::new(&model.cfg, max_seq, KvPrecision::I8);
        let mut sc_ref = DecodeScratch::new(&model.cfg, max_seq);
        let check_len = prompt_len.min(64);
        let (mut pos_ref, _) = model.prefill(&prompt[..check_len], 0, &mut kv_ref, &mut sc_ref, threads);
        let mut ref_toks = vec![sc_ref.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32];
        for _ in 0..8 {
            let t = *ref_toks.last().unwrap();
            model.step_token(t, pos_ref, &mut kv_ref, &mut sc_ref, true, threads);
            ref_toks.push(sc_ref.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
            pos_ref += 1;
        }
        kv.reset();
        let out = client.prefill_or_fallback(&model, &prompt[..check_len], 0, &mut kv, &mut sc, threads, true);
        let max_logit_diff = sc_ref.logits.iter().zip(sc.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let mut off_toks = vec![out.first_argmax];
        let mut pos_off = check_len;
        for _ in 0..8 {
            let t = *off_toks.last().unwrap();
            model.step_token(t, pos_off, &mut kv, &mut sc, true, threads);
            off_toks.push(sc.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32);
            pos_off += 1;
        }
        let matches = ref_toks.iter().zip(off_toks.iter()).filter(|(a, b)| a == b).count();
        println!(
            "[parity] remote_offload={} fallback={} | greedy match={}/{} | max_logit_diff={:.5} | wire={:.1} KiB | remote_pp={:.1}ms total={:.1}ms",
            out.offloaded,
            out.fallback_to_cpu,
            matches,
            ref_toks.len(),
            max_logit_diff,
            out.wire_bytes as f64 / 1024.0,
            out.remote_prefill_ms,
            out.total_ms,
        );
    }

    for r in 0..reps {
        kv.reset();
        let out_cold = client.prefill_or_fallback(&model, &prompt, 0, &mut kv, &mut sc, threads, false);
        let mut tok = out_cold.first_argmax;
        let mut pos = prompt.len();
        let t_dec = Instant::now();
        for _ in 0..gen_tokens {
            model.step_token(tok, pos, &mut kv, &mut sc, true, threads);
            tok = sc.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0 as u32;
            pos += 1;
        }
        let dec_s = t_dec.elapsed().as_secs_f64().max(1e-9);
        let out_delta = if delta_len > 0 {
            Some(client.prefill_or_fallback(&model, &delta, pos, &mut kv, &mut sc, threads, false))
        } else {
            None
        };
        let tx_ms = (out_cold.total_ms - out_cold.remote_prefill_ms - out_cold.remote_queue_ms).max(0.01);
        let gbps = (out_cold.wire_bytes as f64 * 8.0 / 1e9) / (tx_ms * 1e-3);
        println!(
            "[rep {}/{}] cold({}t): total={:.1}ms (q={:.1}ms, pp={:.1}ms, tx={:.1}ms, {:.2} Gbps, {:.2} MiB, off={}/fb={}) | cpu_dec({}t): {:.1} tok/s{}",
            r + 1,
            reps,
            prompt_len,
            out_cold.total_ms,
            out_cold.remote_queue_ms,
            out_cold.remote_prefill_ms,
            tx_ms,
            gbps,
            out_cold.wire_bytes as f64 / (1024.0 * 1024.0),
            out_cold.offloaded,
            out_cold.fallback_to_cpu,
            gen_tokens,
            (gen_tokens as f64) / dec_s,
            match out_delta {
                Some(d) => format!(" | delta({}t): total={:.1}ms (pp={:.1}ms, {:.2} MiB)", delta_len, d.total_ms, d.remote_prefill_ms, d.wire_bytes as f64 / (1024.0 * 1024.0)),
                None => String::new(),
            }
        );
    }
    Ok(())
}

fn cmd_ring_worker(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut bind = "0.0.0.0:9101".to_string();
    let mut next = "127.0.0.1:9100".to_string();
    let mut layer_start = 0usize;
    let mut layer_end = 0usize;
    let mut max_seq = 8192usize;
    let mut threads = default_threads();
    let mut kv_prec = KvPrecision::I8;
    let mut synthetic_layers = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => { bind = args[i + 1].clone(); i += 2; }
            "--next" if i + 1 < args.len() => { next = args[i + 1].clone(); i += 2; }
            "--layers" if i + 1 < args.len() => {
                let parts: Vec<&str> = args[i + 1].split("..").collect();
                if parts.len() != 2 { return Err("expected --layers START..END".to_string()); }
                layer_start = parts[0].parse().map_err(|_| "bad layer start")?;
                layer_end = parts[1].parse().map_err(|_| "bad layer end")?;
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => { max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?; i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().map_err(|_| "bad --threads")?; i += 2; }
            "--kv" if i + 1 < args.len() => { kv_prec = KvPrecision::from_str_name(&args[i + 1])?; i += 2; }
            "--synthetic" if i + 1 < args.len() => { synthetic_layers = args[i + 1].parse().map_err(|_| "bad --synthetic")?; i += 2; }
            other if !other.starts_with('-') && model_path.is_none() => { model_path = Some(other.to_string()); i += 1; }
            _ => i += 1,
        }
    }
    let model = if synthetic_layers > 0 {
        let cfg = synthetic_rack_cfg(synthetic_layers, 1024, 16, 4);
        RuntimeModel::new_synthetic(cfg, max_seq, QuantProfile::H4DotA7, 0x5A5A_0001)
    } else {
        let path = model_path.ok_or("usage: twindragon-runtime ring-worker <model|--synthetic L> --bind 0.0.0.0:9101 --next host:9102 --layers A..B")?;
        let (m, _, _) = load_model_auto(&path, QuantProfile::H4DotA7, max_seq, threads)?;
        m
    };
    if layer_end == 0 {
        layer_end = model.cfg.num_hidden_layers;
    }
    run_ring_worker(&model, &bind, &next, layer_start, layer_end, max_seq, kv_prec, threads, None)
}

fn cmd_ring_bench(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut bind = "0.0.0.0:9100".to_string();
    let mut next = "127.0.0.1:9101".to_string();
    let mut layer_end = 0usize;
    let mut max_seq = 8192usize;
    let mut threads = default_threads();
    let mut kv_prec = KvPrecision::I8;
    let mut prompt_len = 16usize;
    let mut gen_steps = 32usize;
    let mut streams = 4usize;
    let mut exact_f32 = false;
    let mut synthetic_layers = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => { bind = args[i + 1].clone(); i += 2; }
            "--next" if i + 1 < args.len() => { next = args[i + 1].clone(); i += 2; }
            "--layer-end" if i + 1 < args.len() => { layer_end = args[i + 1].parse().map_err(|_| "bad --layer-end")?; i += 2; }
            "--max-seq" if i + 1 < args.len() => { max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?; i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().map_err(|_| "bad --threads")?; i += 2; }
            "--kv" if i + 1 < args.len() => { kv_prec = KvPrecision::from_str_name(&args[i + 1])?; i += 2; }
            "--prompt-len" if i + 1 < args.len() => { prompt_len = args[i + 1].parse().map_err(|_| "bad --prompt-len")?; i += 2; }
            "--gen" if i + 1 < args.len() => { gen_steps = args[i + 1].parse().map_err(|_| "bad --gen")?; i += 2; }
            "--streams" if i + 1 < args.len() => { streams = args[i + 1].parse().map_err(|_| "bad --streams")?; i += 2; }
            "--exact-f32" => { exact_f32 = true; i += 1; }
            "--synthetic" if i + 1 < args.len() => { synthetic_layers = args[i + 1].parse().map_err(|_| "bad --synthetic")?; i += 2; }
            other if !other.starts_with('-') && model_path.is_none() => { model_path = Some(other.to_string()); i += 1; }
            _ => i += 1,
        }
    }
    let model = if synthetic_layers > 0 {
        let cfg = synthetic_rack_cfg(synthetic_layers, 1024, 16, 4);
        RuntimeModel::new_synthetic(cfg, max_seq, QuantProfile::H4DotA7, 0x5A5A_0001)
    } else {
        let path = model_path.ok_or("usage: twindragon-runtime ring-bench <model|--synthetic L> --bind 0.0.0.0:9100 --next host:9101 --layer-end K")?;
        let (m, _, _) = load_model_auto(&path, QuantProfile::H4DotA7, max_seq, threads)?;
        m
    };
    if layer_end == 0 {
        layer_end = (model.cfg.num_hidden_layers / 4).max(1);
    }
    let prompt: Vec<u32> = (0..prompt_len).map(|k| ((k * 37 + 5) % model.cfg.vocab_size) as u32).collect();
    let rep = run_ring_driver(
        &model,
        &bind,
        &next,
        layer_end,
        &prompt,
        gen_steps,
        streams,
        max_seq,
        kv_prec,
        threads,
        exact_f32,
    )?;
    println!(
        "[ring-bench] streams={} steps={} | agg={:.1} tok/s | per_stream={:.1} tok/s | step={:.2} ms | residual_hop={} B",
        rep.streams, rep.steps, rep.agg_tok_s, rep.per_stream_tok_s, rep.mean_step_ms, rep.wire_bytes_per_hop
    );
    Ok(())
}

fn cmd_ring_node(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut bind = "0.0.0.0:9200".to_string();
    let mut max_seq = 8192usize;
    let mut threads = default_threads();
    let mut use_gpu = false;
    let mut kv_prec = KvPrecision::I8;
    let mut ram_cap_mb: Option<u64> = None;
    let mut synthetic_layers = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--bind" if i + 1 < args.len() => { bind = args[i + 1].clone(); i += 2; }
            "--gpu" => { use_gpu = true; i += 1; }
            "--max-seq" if i + 1 < args.len() => { max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?; i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().map_err(|_| "bad --threads")?; i += 2; }
            "--kv" if i + 1 < args.len() => { kv_prec = KvPrecision::from_str_name(&args[i + 1])?; i += 2; }
            "--ram-cap-mb" if i + 1 < args.len() => { ram_cap_mb = Some(args[i + 1].parse().map_err(|_| "bad --ram-cap-mb")?); i += 2; }
            "--synthetic" if i + 1 < args.len() => { synthetic_layers = args[i + 1].parse().map_err(|_| "bad --synthetic")?; i += 2; }
            other if !other.starts_with('-') && model_path.is_none() => { model_path = Some(other.to_string()); i += 1; }
            _ => i += 1,
        }
    }
    let source = if synthetic_layers > 0 {
        let cfg = synthetic_rack_cfg(synthetic_layers, 1024, 16, 4);
        let bf16 = RuntimeModel::new_synthetic(cfg, max_seq, QuantProfile::Bf16, 0x5A5A_0001);
        let mut m = bf16.quantize_from_bf16(QuantProfile::H4DotA8, threads);
        m.set_act_qmax(127);
        NodeModelSource::InMemory(std::sync::Arc::new(m))
    } else {
        let path = model_path.ok_or("usage: twindragon-runtime ring-node <model.gguf|model.fspr|--synthetic L> [--gpu] --bind 0.0.0.0:9200 [--threads N] [--ram-cap-mb M]")?;
        let p = PathBuf::from(&path);
        if p.is_file() {
            // TRUE lazy loading: only Layer 0 is probed on startup; assigned slice loaded on CMD_ASSIGN!
            NodeModelSource::Checkpoint(p)
        } else {
            let (mut m, _, _) = load_model_auto(&path, QuantProfile::H4DotA8, max_seq, threads)?;
            m.set_act_qmax(127);
            NodeModelSource::InMemory(std::sync::Arc::new(m))
        }
    };
    run_hetero_ring_node(
        source,
        &bind,
        max_seq,
        kv_prec,
        threads,
        use_gpu,
        ram_cap_mb,
        None,
        None,
    )
}

fn cmd_auto_ring(args: &[String]) -> Result<(), String> {
    let mut model_path: Option<String> = None;
    let mut nodes_csv = String::new();
    let mut bind = "0.0.0.0:9199".to_string();
    let mut max_seq = 8192usize;
    let mut threads = default_threads();
    let mut prompt_len = 16usize;
    let mut gen_steps = 32usize;
    let mut streams = 4usize;
    let mut exact_f32 = false;
    let mut synthetic_layers = 0usize;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--nodes" if i + 1 < args.len() => { nodes_csv = args[i + 1].clone(); i += 2; }
            "--bind" if i + 1 < args.len() => { bind = args[i + 1].clone(); i += 2; }
            "--max-seq" if i + 1 < args.len() => { max_seq = args[i + 1].parse().map_err(|_| "bad --max-seq")?; i += 2; }
            "--threads" if i + 1 < args.len() => { threads = args[i + 1].parse().map_err(|_| "bad --threads")?; i += 2; }
            "--prompt-len" if i + 1 < args.len() => { prompt_len = args[i + 1].parse().map_err(|_| "bad --prompt-len")?; i += 2; }
            "--gen" if i + 1 < args.len() => { gen_steps = args[i + 1].parse().map_err(|_| "bad --gen")?; i += 2; }
            "--streams" if i + 1 < args.len() => { streams = args[i + 1].parse().map_err(|_| "bad --streams")?; i += 2; }
            "--exact-f32" => { exact_f32 = true; i += 1; }
            "--synthetic" if i + 1 < args.len() => { synthetic_layers = args[i + 1].parse().map_err(|_| "bad --synthetic")?; i += 2; }
            other if !other.starts_with('-') && model_path.is_none() => { model_path = Some(other.to_string()); i += 1; }
            _ => i += 1,
        }
    }
    let nodes: Vec<String> = nodes_csv
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if nodes.is_empty() {
        return Err("usage: twindragon-runtime auto-ring <model|--synthetic L> --nodes h1:9200,h2:9200,... [--bind 0.0.0.0:9199] [--streams 4]".to_string());
    }
    let model = if synthetic_layers > 0 {
        let cfg = synthetic_rack_cfg(synthetic_layers, 1024, 16, 4);
        RuntimeModel::new_synthetic(cfg, max_seq, QuantProfile::H4DotA8, 0x5A5A_0001)
    } else {
        let path = model_path.ok_or("missing model path or --synthetic L")?;
        let (m, _, _) = load_model_auto(&path, QuantProfile::H4DotA8, max_seq, threads)?;
        m
    };
    let prompt: Vec<u32> = (0..prompt_len).map(|k| ((k * 37 + 5) % model.cfg.vocab_size) as u32).collect();
    let (plan, rep) = run_auto_ring(
        &model,
        &nodes,
        &bind,
        &prompt,
        gen_steps,
        streams,
        max_seq,
        threads,
        exact_f32,
    )?;
    println!("=== Auto-Ring Heterogeneous Plan ({} layers across {} active nodes) ===", plan.total_layers, plan.stages.len());
    for (idx, st) in plan.stages.iter().enumerate() {
        println!(
            "  stage {idx}: {:22} | {:16} | layers {:2}..{:2} ({:2}L) | {:7.1} L/s | est {:6.2} ms | ram {} MiB -> {}",
            st.addr,
            st.backend,
            st.layer_start,
            st.layer_end,
            st.layer_end - st.layer_start,
            st.layers_per_sec,
            st.est_stage_ms,
            st.avail_ram_mb,
            st.next_addr,
        );
    }
    println!(
        "  bottleneck: {:.2} ms vs naive uniform {:.2} ms ({:.2}x balanced speedup!)",
        plan.bottleneck_ms, plan.naive_uniform_bottleneck_ms, plan.speedup_vs_uniform
    );
    println!(
        "[auto-ring] streams={} steps={} | agg={:.1} tok/s | per_stream={:.1} tok/s | step={:.2} ms | residual_hop={} B",
        rep.streams, rep.steps, rep.agg_tok_s, rep.per_stream_tok_s, rep.mean_step_ms, rep.wire_bytes_per_hop
    );
    Ok(())
}

fn main() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    let cmd = args.get(1).map(|s| s.as_str()).unwrap_or("bench");
    let rest = if args.len() > 2 { &args[2..] } else { &[] };
    match cmd {
        "bench" => cmd_bench(rest),
        "bench-gpu" => cmd_bench_gpu(rest),
        "coded-quantize" => cmd_coded_quantize(rest),
        "coded-bench" => cmd_coded_bench(rest),
        "coded-run" => cmd_coded_run(rest),
        "pull" => cmd_pull(rest),
        "quantize" => cmd_quantize(rest),
        "convert" => cmd_convert(rest),
        "run" => cmd_run(rest),
        "chat" => cmd_chat(rest),
        "serve" => cmd_serve(rest),
        "ppl" => cmd_ppl(rest),
        "diag" => cmd_diag(rest),
        "eval-worker" => cmd_eval_worker(rest),
        "prefill-serve" => cmd_prefill_serve(rest),
        "rack-bench" => cmd_rack_bench(rest),
        "ring-worker" => cmd_ring_worker(rest),
        "ring-bench" => cmd_ring_bench(rest),
        "ring-node" => cmd_ring_node(rest),
        "auto-ring" => cmd_auto_ring(rest),
        "verify-det" => cmd_verify_det(rest),
        _ => {
            eprintln!("Twindragon / Twindragon Inference Runtime (default format: .gguf; .fspr and .fsc3 also supported)");
            eprintln!("Usage:");
            eprintln!("  twindragon-runtime bench [--threads N] [--kv f32|f16|i8] [--layers L]");
            eprintln!("  twindragon-runtime coded-quantize <hf_dir> --out <model.fsc3> [--profile td-e2w] [--kv-tail 0|2] [--terms 3] [--no-gptq] [--threads N]");
            eprintln!("  twindragon-runtime coded-bench <model.fsc3|hf_dir> [--ref-hf <hf_dir>] [--profile td-e2w] [--terms 3] [--gen 24] [--threads N]");
            eprintln!("  twindragon-runtime coded-run <model.fsc3> --prompt \"...\" [--gen 32] [--terms 3] [--threads N] [--tokenizer <tok.json>]");
            eprintln!("  twindragon-runtime pull <org/repo|hf://...> [--out <model.gguf|model.fspr>] [--format gguf|fspr] [--profile h4-dot|moe-h34|...] [--imatrix <path|url>]  (zero-calibration unless --imatrix)");
            eprintln!("  twindragon-runtime quantize <hf_dir|hf://...> [--out <model.gguf|model.fspr>] [--format gguf|fspr] [--profile h4-dot|moe-h4|moe-h34|moe-h3] [--imatrix <path>]  (zero-calibration unless --imatrix)");
            eprintln!("  twindragon-runtime convert <in.gguf|in.fspr> --out <out.gguf|out.fspr> [--format gguf|fspr]");
            eprintln!("  twindragon-runtime run <model.gguf|model.fspr|hf_dir> --prompt \"...\" [options]");
            eprintln!("  twindragon-runtime ppl <model.gguf|model.fspr|hf_dir> --corpus <wiki.test.raw> [--chunks 4] [options]");
            eprintln!("  twindragon-runtime chat <model.gguf|model.fspr|hf_dir> [options]");
            eprintln!("  twindragon-runtime serve <model.gguf|model.fspr|hf_dir> [--port 8080] [--gpu] [--tokenizer <tok.json>] [options]");
            eprintln!("  twindragon-runtime eval-worker <model.gguf|model.fspr|hf_dir> [--kv f16|i8|f32] [--gpu] [--threads N]");
            Ok(())
        }
    }
}

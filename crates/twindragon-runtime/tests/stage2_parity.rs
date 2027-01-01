// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Permanent Stage 2 ("Make the answers the same") regression and cross-engine parity tests:
//! 1. Activation width (`twindragon.activation_qmax = 63 | 127`) in GGUF & `.tdgn`
//! 2. Strict architecture & config validation in GGUF & HuggingFace `config.json`
//! 3. SentencePiece tokenizer (Mixtral) + metadata-driven chat templates
//! 4. Real context length (`max_position_embeddings` / `{arch}.context_length`) round-trip
//! 5. Cross-engine tokenizer (exact ID match) & log-probability parity (`p99 <= 0.01`) vs `twindragon.cpp`

use std::path::PathBuf;
use std::process::Command;
use twindragon_core::TD_RHT64_SIGN_MASK;
use twindragon_runtime::bpe::{render_chat_template, BpeTokenizer, TokenizerAlgo};
use twindragon_runtime::engine::{
    DecodeScratch, KvCache, KvPrecision, ModelConfig, QuantProfile, RopeScaling, RuntimeModel,
    DEFAULT_ACTIVATION_QMAX,
};
use twindragon_runtime::format::{load_fspr, save_fspr};
use twindragon_runtime::gguf::{
    build_gguf_kvs, load_checkpoint, load_gguf_tokenizer, save_gguf, GgmlType, GgufModelMetadata,
    GgufStreamWriter, GgufValue,
};

fn tiny_cfg(ctx_len: usize) -> ModelConfig {
    let mut cfg = ModelConfig::default();
    cfg.hidden_size = 256;
    cfg.intermediate_size = 256;
    cfg.num_hidden_layers = 2;
    cfg.num_attention_heads = 4;
    cfg.num_key_value_heads = 2;
    cfg.head_dim = 64;
    cfg.vocab_size = 64;
    cfg.max_position_embeddings = ctx_len;
    cfg.rms_norm_eps = 1e-6;
    cfg.rope_theta = 10000.0;
    cfg.rope_scaling = RopeScaling::None;
    cfg.tie_word_embeddings = false;
    cfg
}

fn eval_logits(model: &RuntimeModel, prompt: &[u32]) -> Vec<f32> {
    let mut kv = KvCache::new(&model.cfg, 128, KvPrecision::F32);
    let mut sc = DecodeScratch::new(&model.cfg, 128);
    let mut pos = 0usize;
    for &t in prompt {
        model.step_token(t, pos, &mut kv, &mut sc, true, 1);
        pos += 1;
    }
    sc.logits.clone()
}

fn eval_per_token_logprobs(model: &RuntimeModel, tokens: &[u32]) -> Vec<f64> {
    assert!(tokens.len() >= 2);
    let mut kv = KvCache::new(&model.cfg, tokens.len() + 16, KvPrecision::F32);
    let mut sc = DecodeScratch::new(&model.cfg, tokens.len() + 16);
    let mut out = Vec::with_capacity(tokens.len() - 1);
    for i in 0..tokens.len() - 1 {
        model.step_token(tokens[i], i, &mut kv, &mut sc, true, 1);
        let max_l = sc
            .logits
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max) as f64;
        let sum_exp: f64 = sc
            .logits
            .iter()
            .map(|&v| ((v as f64) - max_l).exp())
            .sum();
        let log_z = max_l + sum_exp.ln();
        let next_tok = tokens[i + 1] as usize;
        out.push(sc.logits[next_tok] as f64 - log_z);
    }
    out
}

fn find_cpp_stage2_bin() -> Option<PathBuf> {
    if let Ok(p) = std::env::var("TWINDRAGON_CPP_STAGE2_BIN") {
        let pb = PathBuf::from(p);
        if pb.is_file() {
            return Some(pb);
        }
    }
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let candidates = [
        manifest.join("../../twindragon.cpp/build/bin/test-twindragon-stage2"),
    ];
    candidates.into_iter().find(|p| p.is_file())
}

/// Build a complete 256-byte GPT-2 BPE tokenizer with common ASCII/Unicode/code merges and special tokens.
fn build_full_bpe_tokenizer() -> BpeTokenizer {
    let mut bs: Vec<u8> = Vec::new();
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0..=255u8 {
        if !bs.contains(&b) {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        b2c[b as usize] = char::from_u32(c).unwrap();
    }

    let mut tokens: Vec<String> = Vec::new();
    let mut token_types: Vec<i32> = Vec::new();
    for b in 0..=255u8 {
        tokens.push(b2c[b as usize].to_string());
        token_types.push(1);
    }
    // Add merged multi-byte tokens (ASCII words, whitespace, contractions, UTF-8 prefixes)
    let merges_raw = [
        "h e", "he l", "hel l", "hell o",
        "w o", "wo r", "wor l", "worl d",
        "Ġ w", "Ġw o", "Ġwo r", "Ġwor l", "Ġworl d",
        "f n", "Ġ f", "Ġf o", "Ġfo o",
        "' s", "' r", "'r e", "' t",
        "Ġ Ġ", "ċ ċ",
        "r e", "re t", "ret u", "retu r", "retur n",
    ];
    let mut merges = Vec::new();
    for pair in merges_raw {
        let (a, b) = pair.split_once(' ').unwrap();
        let merged = format!("{a}{b}");
        if !tokens.contains(&merged) {
            tokens.push(merged);
            token_types.push(1);
        }
        merges.push(pair.to_string());
    }
    for sp in ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
        tokens.push(sp.to_string());
        token_types.push(3);
    }
    BpeTokenizer::from_gguf_full(
        "gpt2",
        Some("qwen2"),
        tokens,
        merges,
        None,
        Some(&token_types),
        None,
        None,
        None,
        None,
        None,
        None,
    )
    .expect("build full BPE tokenizer")
}

/// Build a full Mixtral-style SentencePiece (`tokenizer.ggml.model == "llama"`) tokenizer
/// with `<unk>`, `<s>`, `</s>`, all 256 `<0x00>`..`<0xFF>` byte tokens, `▁`-prefixed pieces,
/// ASCII letters/digits/punctuation, and special tokens `[INST]`, `[/INST]`.
fn build_full_spm_tokenizer() -> BpeTokenizer {
    let mut tokens: Vec<String> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    let mut token_types: Vec<i32> = Vec::new();

    // 0: <unk> (UNKNOWN=2), 1: <s> (CONTROL=3), 2: </s> (CONTROL=3)
    tokens.push("<unk>".into());
    scores.push(0.0);
    token_types.push(2);
    tokens.push("<s>".into());
    scores.push(0.0);
    token_types.push(3);
    tokens.push("</s>".into());
    scores.push(0.0);
    token_types.push(3);

    // 3..259: <0x00>..<0xFF> byte fallback tokens (BYTE=6)
    for b in 0..=255u8 {
        tokens.push(format!("<0x{b:02X}>"));
        scores.push(0.0);
        token_types.push(6);
    }

    // Single characters (normal=1) with low scores so merges win
    tokens.push("\u{2581}".into());
    scores.push(-100.0);
    token_types.push(1);
    for b in b'!'..=b'~' {
        tokens.push((b as char).to_string());
        scores.push(-100.0);
        token_types.push(1);
    }

    // Multi-char SentencePiece pieces with BPE-style descending scores
    let pieces: &[(&str, f32)] = &[
        ("\u{2581}H", -10.0),
        ("\u{2581}He", -9.0),
        ("\u{2581}Hel", -8.0),
        ("\u{2581}Hell", -7.0),
        ("\u{2581}Hello", -6.0),
        ("\u{2581}w", -15.0),
        ("\u{2581}wo", -14.0),
        ("\u{2581}wor", -13.0),
        ("\u{2581}worl", -12.0),
        ("\u{2581}world", -11.0),
        ("\u{2581}f", -20.0),
        ("\u{2581}fn", -19.0),
        ("in", -22.0),
        ("int", -21.0),
        ("re", -25.0),
        ("ret", -24.0),
        ("retu", -23.0),
        ("retur", -22.5),
        ("return", -21.5),
        ("20", -30.0),
        ("202", -29.0),
        ("2026", -28.0),
        ("\u{2581}\u{2581}", -35.0),
    ];
    for &(p, sc) in pieces {
        tokens.push(p.to_string());
        scores.push(sc);
        token_types.push(1);
    }

    // Special tokens `[INST]` and `[/INST]` (USER_DEFINED=4)
    tokens.push("[INST]".into());
    scores.push(0.0);
    token_types.push(4);
    tokens.push("[/INST]".into());
    scores.push(0.0);
    token_types.push(4);

    BpeTokenizer::from_gguf_full(
        "llama",
        None,
        tokens,
        Vec::new(),
        Some(&scores),
        Some(&token_types),
        Some(true),
        Some(true),
        Some(1),
        Some(2),
        Some(0),
        None,
    )
    .expect("build full SPM tokenizer")
}

/// Encode a minimal valid SentencePiece `ModelProto` protobuf binary for testing `tokenizer.model`.
fn encode_spm_protobuf(pieces: &[(&str, f32, u32)]) -> Vec<u8> {
    fn push_varint(buf: &mut Vec<u8>, mut v: u64) {
        loop {
            let mut b = (v & 0x7F) as u8;
            v >>= 7;
            if v != 0 {
                b |= 0x80;
            }
            buf.push(b);
            if v == 0 {
                break;
            }
        }
    }
    let mut out = Vec::new();
    for &(piece, score, ptype) in pieces {
        let mut msg = Vec::new();
        // field 1: piece (string, wire type 2)
        push_varint(&mut msg, (1 << 3) | 2);
        push_varint(&mut msg, piece.len() as u64);
        msg.extend_from_slice(piece.as_bytes());
        // field 2: score (float, wire type 5)
        push_varint(&mut msg, (2 << 3) | 5);
        msg.extend_from_slice(&score.to_le_bytes());
        // field 3: type (enum varint, wire type 0)
        push_varint(&mut msg, (3 << 3) | 0);
        push_varint(&mut msg, ptype as u64);

        // ModelProto.pieces = field 1 (wire type 2)
        push_varint(&mut out, (1 << 3) | 2);
        push_varint(&mut out, msg.len() as u64);
        out.extend_from_slice(&msg);
    }
    out
}

#[test]
fn stage2_strict_hf_config_refuses_unsupported_arch_and_settings() {
    for bad_arch in ["gemma", "gemma2", "gemma3", "phi3", "mamba", "deepseek_v2", "foo_arch"] {
        let json = format!(
            r#"{{
                "model_type": "{bad_arch}",
                "hidden_size": 256,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 64
            }}"#
        );
        let err = ModelConfig::from_json_str(&json)
            .expect_err(&format!("HF config with unsupported model_type '{bad_arch}' must fail"));
        assert!(
            err.contains(bad_arch),
            "error for '{bad_arch}' must mention architecture name, got: {err}"
        );
    }

    // Unsupported HF `architectures` class must also fail by name
    let bad_arch_class = r#"{
        "architectures": ["Phi3ForCausalLM"],
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64
    }"#;
    let err = ModelConfig::from_json_str(bad_arch_class)
        .expect_err("unsupported architectures=['Phi3ForCausalLM'] must fail");
    assert!(err.contains("Phi3ForCausalLM"), "got: {err}");

    // Unknown rope_scaling.type must fail instead of silently falling back to RopeScaling::None
    let bad_rope = r#"{
        "model_type": "llama",
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "rope_scaling": {"rope_type": "yarn", "factor": 4.0}
    }"#;
    let err = ModelConfig::from_json_str(bad_rope)
        .expect_err("unknown rope_scaling type 'yarn' must fail");
    assert!(err.contains("yarn"), "error must mention 'yarn', got: {err}");

    // Unknown hidden_act must fail
    let bad_act = r#"{
        "model_type": "llama",
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "hidden_act": "relu2"
    }"#;
    let err = ModelConfig::from_json_str(bad_act)
        .expect_err("unsupported hidden_act 'relu2' must fail");
    assert!(err.contains("relu2"), "error must mention 'relu2', got: {err}");

    // Unsupported attn_logit_softcapping and norm_type must fail
    let bad_softcap = r#"{
        "model_type": "llama",
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "attn_logit_softcapping": 50.0
    }"#;
    assert!(ModelConfig::from_json_str(bad_softcap).is_err());

    let bad_norm = r#"{
        "model_type": "llama",
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "vocab_size": 64,
        "norm_type": "layernorm"
    }"#;
    assert!(ModelConfig::from_json_str(bad_norm).is_err());

    // Supported architectures must continue to load cleanly (including rope_scaling: null)
    for good_arch in [
        "llama", "mistral", "mixtral", "qwen2", "qwen2_moe", "qwen3", "qwen3_moe", "olmoe",
        "gemma4", "gemma4_unified", "beam",
    ] {
        let json = format!(
            r#"{{
                "model_type": "{good_arch}",
                "hidden_size": 256,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 64,
                "rope_scaling": null
            }}"#
        );
        let cfg = ModelConfig::from_json_str(&json)
            .expect(&format!("supported model_type '{good_arch}' should parse"));
        assert_eq!(cfg.rope_scaling, RopeScaling::None);
    }
}

#[test]
fn stage2_strict_gguf_refuses_relabeled_unsupported_arch_and_settings() {
    for bad_arch in ["gemma", "gemma2", "phi3", "mamba", "foo_arch"] {
        let tmp_bad = std::env::temp_dir().join(format!("stage2_relabel_{bad_arch}.gguf"));
        let kvs = vec![
            ("general.architecture".to_string(), GgufValue::Str(bad_arch.to_string())),
            (format!("{bad_arch}.context_length"), GgufValue::U32(4096)),
            (format!("{bad_arch}.embedding_length"), GgufValue::U32(256)),
            (format!("{bad_arch}.block_count"), GgufValue::U32(1)),
            (format!("{bad_arch}.feed_forward_length"), GgufValue::U32(256)),
            (format!("{bad_arch}.attention.head_count"), GgufValue::U32(4)),
            (format!("{bad_arch}.attention.head_count_kv"), GgufValue::U32(2)),
            (format!("{bad_arch}.attention.key_length"), GgufValue::U32(64)),
            (format!("{bad_arch}.attention.value_length"), GgufValue::U32(64)),
            (format!("{bad_arch}.attention.layer_norm_rms_epsilon"), GgufValue::F32(1e-6)),
            (format!("{bad_arch}.rope.freq_base"), GgufValue::F32(10000.0)),
            (format!("{bad_arch}.vocab_size"), GgufValue::U32(64)),
        ];
        let specs = vec![
            ("token_embd.weight".to_string(), vec![256u64, 64u64], GgmlType::F32),
            ("output_norm.weight".to_string(), vec![256u64], GgmlType::F32),
        ];
        let mut w = GgufStreamWriter::create(&tmp_bad, &kvs, specs).unwrap();
        w.write_f32_tensor("token_embd.weight", &vec![0.0f32; 256 * 64]).unwrap();
        w.write_f32_tensor("output_norm.weight", &vec![1.0f32; 256]).unwrap();
        w.finish().unwrap();

        let err = load_checkpoint(&tmp_bad, 64)
            .err()
            .unwrap_or_else(|| panic!("relabeled GGUF '{bad_arch}' must fail to load"));
        assert!(
            err.contains(bad_arch),
            "GGUF error for '{bad_arch}' must name the architecture, got: {err}"
        );
        let _ = std::fs::remove_file(&tmp_bad);
    }

    // GGUF with unsupported rope.scaling.type="yarn" must fail by name
    let tmp_yarn = std::env::temp_dir().join("stage2_bad_rope_yarn.gguf");
    let kvs = vec![
        ("general.architecture".to_string(), GgufValue::Str("qwen3".to_string())),
        ("qwen3.context_length".to_string(), GgufValue::U32(4096)),
        ("qwen3.embedding_length".to_string(), GgufValue::U32(256)),
        ("qwen3.block_count".to_string(), GgufValue::U32(1)),
        ("qwen3.feed_forward_length".to_string(), GgufValue::U32(256)),
        ("qwen3.attention.head_count".to_string(), GgufValue::U32(4)),
        ("qwen3.attention.head_count_kv".to_string(), GgufValue::U32(2)),
        ("qwen3.attention.key_length".to_string(), GgufValue::U32(64)),
        ("qwen3.attention.layer_norm_rms_epsilon".to_string(), GgufValue::F32(1e-6)),
        ("qwen3.rope.freq_base".to_string(), GgufValue::F32(10000.0)),
        ("qwen3.rope.scaling.type".to_string(), GgufValue::Str("yarn".to_string())),
        ("qwen3.vocab_size".to_string(), GgufValue::U32(64)),
    ];
    let specs = vec![
        ("token_embd.weight".to_string(), vec![256u64, 64u64], GgmlType::F32),
        ("output_norm.weight".to_string(), vec![256u64], GgmlType::F32),
    ];
    let mut w = GgufStreamWriter::create(&tmp_yarn, &kvs, specs.clone()).unwrap();
    w.write_f32_tensor("token_embd.weight", &vec![0.0f32; 256 * 64]).unwrap();
    w.write_f32_tensor("output_norm.weight", &vec![1.0f32; 256]).unwrap();
    w.finish().unwrap();
    let err = load_checkpoint(&tmp_yarn, 64)
        .err()
        .expect("GGUF with rope.scaling.type='yarn' must fail");
    assert!(err.contains("yarn"), "got: {err}");
    let _ = std::fs::remove_file(&tmp_yarn);

    // GGUF with invalid twindragon.activation_qmax=99 must fail
    let tmp_bad_qmax = std::env::temp_dir().join("stage2_bad_qmax.gguf");
    let kvs_bad_qmax = vec![
        ("general.architecture".to_string(), GgufValue::Str("qwen2".to_string())),
        ("qwen2.context_length".to_string(), GgufValue::U32(4096)),
        ("qwen2.embedding_length".to_string(), GgufValue::U32(256)),
        ("qwen2.block_count".to_string(), GgufValue::U32(1)),
        ("qwen2.feed_forward_length".to_string(), GgufValue::U32(256)),
        ("qwen2.attention.head_count".to_string(), GgufValue::U32(4)),
        ("qwen2.attention.head_count_kv".to_string(), GgufValue::U32(2)),
        ("qwen2.attention.key_length".to_string(), GgufValue::U32(64)),
        ("qwen2.attention.layer_norm_rms_epsilon".to_string(), GgufValue::F32(1e-6)),
        ("qwen2.rope.freq_base".to_string(), GgufValue::F32(10000.0)),
        ("qwen2.vocab_size".to_string(), GgufValue::U32(64)),
        ("twindragon.activation_qmax".to_string(), GgufValue::U32(99)),
    ];
    let mut w = GgufStreamWriter::create(&tmp_bad_qmax, &kvs_bad_qmax, specs).unwrap();
    w.write_f32_tensor("token_embd.weight", &vec![0.0f32; 256 * 64]).unwrap();
    w.write_f32_tensor("output_norm.weight", &vec![1.0f32; 256]).unwrap();
    w.finish().unwrap();
    let err = load_checkpoint(&tmp_bad_qmax, 64)
        .err()
        .expect("GGUF with twindragon.activation_qmax=99 must fail");
    assert!(err.contains("99"), "got: {err}");
    let _ = std::fs::remove_file(&tmp_bad_qmax);
}

#[test]
fn stage2_real_context_length_roundtrip_gguf_and_tdgn() {
    for &ctx_len in &[4096usize, 8192usize, 131072usize] {
        let json = format!(
            r#"{{
                "model_type": "qwen3",
                "hidden_size": 256,
                "intermediate_size": 256,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "vocab_size": 64,
                "max_position_embeddings": {ctx_len}
            }}"#
        );
        let cfg = ModelConfig::from_json_str(&json).expect("parse config");
        assert_eq!(cfg.max_position_embeddings, ctx_len);

        let meta = GgufModelMetadata {
            arch: "qwen3".to_string(),
            name: "ctx-test".to_string(),
            file_type: 49,
            cfg: cfg.clone(),
            rht_sign_mask: TD_RHT64_SIGN_MASK,
            rht_enabled: true,
            activation_qmax: DEFAULT_ACTIVATION_QMAX,
            calibration: "zero-cal".to_string(),
            tokenizer: None,
            chat_template: None,
        };
        let kvs = build_gguf_kvs(&meta);
        let ctx_kv = kvs
            .iter()
            .find(|(k, _)| k == "qwen3.context_length")
            .expect("missing qwen3.context_length");
        match ctx_kv.1 {
            GgufValue::U32(v) => assert_eq!(v as usize, ctx_len),
            ref other => panic!("unexpected context_length type: {other:?}"),
        }

        let model = RuntimeModel::new_synthetic(cfg, 64, QuantProfile::Bf16, 0x3333);
        let p_gguf = std::env::temp_dir().join(format!("stage2_ctx_{ctx_len}.gguf"));
        let p_tdgn = std::env::temp_dir().join(format!("stage2_ctx_{ctx_len}.tdgn"));
        save_gguf(&model, &p_gguf, None, None).expect("save_gguf");
        save_fspr(&model, &p_tdgn).expect("save_fspr");

        let (m_gguf, _, _) = load_checkpoint(&p_gguf, 64).expect("load gguf");
        let m_tdgn = load_fspr(&p_tdgn, 64).expect("load tdgn");
        assert_eq!(m_gguf.cfg.max_position_embeddings, ctx_len);
        assert_eq!(m_tdgn.cfg.max_position_embeddings, ctx_len);

        let _ = std::fs::remove_file(&p_gguf);
        let _ = std::fs::remove_file(&p_tdgn);
    }
}

fn quantize_canonical(bf16: &RuntimeModel, profile: QuantProfile) -> RuntimeModel {
    if profile == QuantProfile::Bf16 {
        return RuntimeModel::new_synthetic(bf16.cfg.clone(), bf16.max_seq, QuantProfile::Bf16, 0xABCD);
    }
    let lm_head = RuntimeModel::quantize_lm_head_bf16_ex(&bf16.lm_head, profile, true, 1);
    let embed_bf16 = if bf16.embed_bf16.is_some() {
        bf16.embed_bf16.clone()
    } else if let twindragon_runtime::engine::LinearWeight::HTwistDot { mat, .. } = &lm_head {
        let rows = mat.mat.rows;
        let cols = mat.mat.chunks * 4;
        let mut out = vec![0u16; rows * cols];
        let mut buf = vec![0.0f32; cols];
        for r in 0..rows {
            mat.decode_row_f32(r, &mut buf);
            for c in 0..cols {
                out[r * cols + c] = twindragon_runtime::safetensors::f32_to_bf16(buf[c]);
            }
        }
        Some(out)
    } else {
        None
    };
    let layers = bf16
        .layers
        .iter()
        .enumerate()
        .map(|(l, layer)| {
            RuntimeModel::quantize_layer_bf16_ex(
                layer,
                l,
                bf16.cfg.num_hidden_layers,
                profile,
                true,
                1,
            )
        })
        .collect();
    RuntimeModel {
        cfg: bf16.cfg.clone(),
        embed_bf16,
        lm_head,
        final_norm: bf16.final_norm.clone(),
        layers,
        rope_cos: bf16.rope_cos.clone(),
        rope_sin: bf16.rope_sin.clone(),
        global_rope_cos: bf16.global_rope_cos.clone(),
        global_rope_sin: bf16.global_rope_sin.clone(),
        scalable_softmax_lut: bf16.scalable_softmax_lut.clone(),
        max_seq: bf16.max_seq,
        nested_cpu_mode: twindragon_runtime::engine::NestedCpuMode::Off,
        split_plane: None,
    }
}

#[test]
fn stage2_activation_qmax_gguf_and_tdgn_roundtrip() {
    let cfg = tiny_cfg(4096);
    let bf16 = RuntimeModel::new_synthetic(cfg, 64, QuantProfile::Bf16, 0x4444);
    let mut model127 = quantize_canonical(&bf16, QuantProfile::H4DotA8);
    let mut model63 = quantize_canonical(&bf16, QuantProfile::H4DotA7);
    model127.set_act_qmax(127);
    model63.set_act_qmax(63);

    let prompt = [1u32, 5, 9, 13, 21];
    let expected_127 = eval_logits(&model127, &prompt);
    let expected_63 = eval_logits(&model63, &prompt);
    let diff_63_127 = expected_127
        .iter()
        .zip(expected_63.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(diff_63_127 > 1e-4, "expected qmax 63 and 127 to differ");

    for ext in ["gguf", "tdgn"] {
        let p127 = std::env::temp_dir().join(format!("stage2_qmax127.{ext}"));
        let p63 = std::env::temp_dir().join(format!("stage2_qmax63.{ext}"));
        if ext == "gguf" {
            save_gguf(&model127, &p127, None, None).expect("save 127 gguf");
            save_gguf(&model63, &p63, None, None).expect("save 63 gguf");
        } else {
            save_fspr(&model127, &p127).expect("save 127 tdgn");
            save_fspr(&model63, &p63).expect("save 63 tdgn");
        }

        let (loaded127, _, _) = load_checkpoint(&p127, 64).expect("load 127");
        let (loaded63, _, _) = load_checkpoint(&p63, 64).expect("load 63");
        assert_eq!(loaded127.cfg.activation_qmax, Some(127));
        assert_eq!(loaded63.cfg.activation_qmax, Some(63));
        assert_eq!(loaded127.effective_act_qmax(), 127, "{ext} loader must obey qmax=127");
        assert_eq!(loaded63.effective_act_qmax(), 63, "{ext} loader must obey qmax=63");

        let got_127 = eval_logits(&loaded127, &prompt);
        let got_63 = eval_logits(&loaded63, &prompt);
        let max_err_127 = expected_127
            .iter()
            .zip(got_127.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let max_err_63 = expected_63
            .iter()
            .zip(got_63.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_127 < 1e-4, "{ext} qmax=127 roundtrip mismatch: {max_err_127}");
        assert!(max_err_63 < 1e-4, "{ext} qmax=63 roundtrip mismatch: {max_err_63}");

        let _ = std::fs::remove_file(&p127);
        let _ = std::fs::remove_file(&p63);
    }

    // Legacy GGUF lacking twindragon.activation_qmax must load with backward-compatible behavior
    // (cfg.activation_qmax == None, emits warning on load).
    let legacy_path = std::env::temp_dir().join("stage2_legacy_no_qmax.gguf");
    let legacy_kvs = vec![
        ("general.architecture".to_string(), GgufValue::Str("qwen3".to_string())),
        ("qwen3.context_length".to_string(), GgufValue::U32(4096)),
        ("qwen3.embedding_length".to_string(), GgufValue::U32(256)),
        ("qwen3.block_count".to_string(), GgufValue::U32(1)),
        ("qwen3.feed_forward_length".to_string(), GgufValue::U32(256)),
        ("qwen3.attention.head_count".to_string(), GgufValue::U32(4)),
        ("qwen3.attention.head_count_kv".to_string(), GgufValue::U32(2)),
        ("qwen3.attention.key_length".to_string(), GgufValue::U32(64)),
        ("qwen3.attention.layer_norm_rms_epsilon".to_string(), GgufValue::F32(1e-6)),
        ("qwen3.rope.freq_base".to_string(), GgufValue::F32(10000.0)),
        ("qwen3.vocab_size".to_string(), GgufValue::U32(64)),
    ];
    let d = 256u64;
    let v = 64u64;
    let specs = vec![
        ("token_embd.weight".to_string(), vec![d, v], GgmlType::F32),
        ("output.weight".to_string(), vec![d, v], GgmlType::F32),
        ("output_norm.weight".to_string(), vec![d], GgmlType::F32),
        ("blk.0.attn_norm.weight".to_string(), vec![d], GgmlType::F32),
        ("blk.0.ffn_norm.weight".to_string(), vec![d], GgmlType::F32),
        ("blk.0.attn_q.weight".to_string(), vec![d, d], GgmlType::F32),
        ("blk.0.attn_k.weight".to_string(), vec![d, 128], GgmlType::F32),
        ("blk.0.attn_v.weight".to_string(), vec![d, 128], GgmlType::F32),
        ("blk.0.attn_output.weight".to_string(), vec![d, d], GgmlType::F32),
        ("blk.0.ffn_gate.weight".to_string(), vec![d, d], GgmlType::F32),
        ("blk.0.ffn_up.weight".to_string(), vec![d, d], GgmlType::F32),
        ("blk.0.ffn_down.weight".to_string(), vec![d, d], GgmlType::F32),
    ];
    let mut w = GgufStreamWriter::create(&legacy_path, &legacy_kvs, specs).unwrap();
    w.write_f32_tensor("token_embd.weight", &vec![0.01f32; (d * v) as usize]).unwrap();
    w.write_f32_tensor("output.weight", &vec![0.01f32; (d * v) as usize]).unwrap();
    w.write_f32_tensor("output_norm.weight", &vec![1.0f32; d as usize]).unwrap();
    w.write_f32_tensor("blk.0.attn_norm.weight", &vec![1.0f32; d as usize]).unwrap();
    w.write_f32_tensor("blk.0.ffn_norm.weight", &vec![1.0f32; d as usize]).unwrap();
    w.write_f32_tensor("blk.0.attn_q.weight", &vec![0.01f32; (d * d) as usize]).unwrap();
    w.write_f32_tensor("blk.0.attn_k.weight", &vec![0.01f32; (d * 128) as usize]).unwrap();
    w.write_f32_tensor("blk.0.attn_v.weight", &vec![0.01f32; (d * 128) as usize]).unwrap();
    w.write_f32_tensor("blk.0.attn_output.weight", &vec![0.01f32; (d * d) as usize]).unwrap();
    w.write_f32_tensor("blk.0.ffn_gate.weight", &vec![0.01f32; (d * d) as usize]).unwrap();
    w.write_f32_tensor("blk.0.ffn_up.weight", &vec![0.01f32; (d * d) as usize]).unwrap();
    w.write_f32_tensor("blk.0.ffn_down.weight", &vec![0.01f32; (d * d) as usize]).unwrap();
    w.finish().unwrap();
    let (legacy_m, _, _) = load_checkpoint(&legacy_path, 64).expect("legacy GGUF without qmax must load");
    assert_eq!(legacy_m.cfg.activation_qmax, None);
    let _ = std::fs::remove_file(&legacy_path);
}

#[test]
fn stage2_sentencepiece_mixtral_and_chat_template_metadata() {
    // 1. SentencePiece protobuf (`tokenizer.model`) loading + byte fallback for emoji & CJK
    let mut pb_pieces: Vec<(String, f32, u32)> = vec![
        ("<unk>".into(), 0.0, 2),
        ("<s>".into(), 0.0, 3),
        ("</s>".into(), 0.0, 3),
    ];
    for b in 0..=255u8 {
        pb_pieces.push((format!("<0x{b:02X}>"), 0.0, 6));
    }
    pb_pieces.push(("\u{2581}".into(), -50.0, 1));
    for c in "Hello world!".chars() {
        if c != ' ' {
            pb_pieces.push((c.to_string(), -50.0, 1));
        }
    }
    pb_pieces.push(("\u{2581}H".into(), -5.0, 1));
    pb_pieces.push(("\u{2581}He".into(), -4.0, 1));
    pb_pieces.push(("\u{2581}Hel".into(), -3.0, 1));
    pb_pieces.push(("\u{2581}Hell".into(), -2.0, 1));
    pb_pieces.push(("\u{2581}Hello".into(), -1.0, 1));
    pb_pieces.push(("[INST]".into(), 0.0, 4));
    pb_pieces.push(("[/INST]".into(), 0.0, 4));

    let refs: Vec<(&str, f32, u32)> = pb_pieces.iter().map(|(s, sc, t)| (s.as_str(), *sc, *t)).collect();
    let pb_bytes = encode_spm_protobuf(&refs);
    let spm_tok = BpeTokenizer::from_sentencepiece_model_bytes(&pb_bytes).expect("parse tokenizer.model");
    assert_eq!(spm_tok.algo(), TokenizerAlgo::SentencePiece);
    let sample = "Hello 🚀 日本語";
    let ids = spm_tok.encode(sample);
    assert_eq!(spm_tok.decode(&ids), sample);

    // 2. Mixtral-style HF `tokenizer.json` (BPE + Metaspace + byte_fallback: true)
    let mixtral_json = r#"{
        "model": {
            "type": "BPE",
            "byte_fallback": true,
            "vocab": {
                "<unk>": 0, "<s>": 1, "</s>": 2,
                "<0xF0>": 3, "<0x9F>": 4, "<0x9A>": 5, "<0x80>": 6,
                "▁": 7, "H": 8, "i": 9, "▁H": 10, "▁Hi": 11
            },
            "merges": ["▁ H", "▁H i"]
        },
        "normalizer": {
            "type": "Sequence",
            "normalizers": [
                {"type": "Prepend", "prepend": "▁"},
                {"type": "Replace", "pattern": {"String": " "}, "content": "▁"}
            ]
        },
        "added_tokens": [
            {"id": 1, "content": "<s>", "special": true},
            {"id": 2, "content": "</s>", "special": true}
        ]
    }"#;
    let mtok = BpeTokenizer::from_json_str(mixtral_json).expect("parse Mixtral tokenizer.json");
    assert!(mtok.is_sentencepiece());
    assert_eq!(mtok.encode("Hi 🚀"), vec![11, 7, 3, 4, 5, 6]);
    assert_eq!(mtok.decode(&[11, 7, 3, 4, 5, 6]), "Hi 🚀");

    // 3. Metadata chat_template overrides special-token guessing!
    // Even if vocab has `<|im_start|>` and `<|im_end|>`, a Mixtral/custom template in metadata MUST be used.
    let mixtral_tmpl = "{{ bos_token }}{% for message in messages %}{% if message['role'] == 'user' %}{{ '[INST] ' + message['content'] + ' [/INST]' }}{% elif message['role'] == 'assistant' %}{{ message['content'] + eos_token }}{% endif %}{% endfor %}";
    let msgs = vec![
        ("user".to_string(), "What is 2+2?".to_string()),
        ("assistant".to_string(), "4".to_string()),
        ("user".to_string(), "And 3+3?".to_string()),
    ];
    let rendered = render_chat_template(mixtral_tmpl, &msgs, "<s>", "</s>", true).expect("render Mixtral");
    assert_eq!(rendered, "<s>[INST] What is 2+2? [/INST]4</s>[INST] And 3+3? [/INST]");

    // Verify metadata template round-trips through GGUF `tokenizer.chat_template` and overrides ChatML guessing
    let custom_tmpl = "{% for m in messages %}[CUSTOM:{{ m.role }}]{{ m.content }}[/CUSTOM]{% endfor %}{% if add_generation_prompt %}[CUSTOM:assistant]{% endif %}";
    let bpe_tok = build_full_bpe_tokenizer();
    assert!(bpe_tok.special_token_id("<|im_start|>").is_some());
    let model = RuntimeModel::new_synthetic(
        {
            let mut c = tiny_cfg(4096);
            c.vocab_size = 512;
            c
        },
        64,
        QuantProfile::Bf16,
        0x5555,
    );
    let tmp_gguf = std::env::temp_dir().join("stage2_chat_tmpl_meta.gguf");
    save_gguf(&model, &tmp_gguf, Some(bpe_tok), Some(custom_tmpl.to_string())).expect("save_gguf");
    let (_, loaded_tok_opt, _) = load_checkpoint(&tmp_gguf, 64).expect("load_checkpoint");
    let loaded_tok = loaded_tok_opt.expect("embedded tokenizer");
    assert_eq!(loaded_tok.chat_template(), Some(custom_tmpl));
    let prompt = loaded_tok.format_chat_prompt(&[("user".into(), "hello".into())], true);
    assert_eq!(prompt, "[CUSTOM:user]hello[/CUSTOM][CUSTOM:assistant]");

    // Verify HF `tokenizer_config.json` loading via `BpeTokenizer::from_dir`
    let tmp_hf = std::env::temp_dir().join("stage2_hf_tok_dir");
    let _ = std::fs::remove_dir_all(&tmp_hf);
    std::fs::create_dir_all(&tmp_hf).unwrap();
    std::fs::write(tmp_hf.join("tokenizer.model"), &pb_bytes).unwrap();
    std::fs::write(
        tmp_hf.join("tokenizer_config.json"),
        format!(r#"{{"chat_template": "{}"}}"#, custom_tmpl),
    )
    .unwrap();
    let dir_tok = BpeTokenizer::from_dir(&tmp_hf).expect("BpeTokenizer::from_dir");
    assert!(dir_tok.is_sentencepiece());
    assert_eq!(dir_tok.chat_template(), Some(custom_tmpl));
    assert_eq!(
        dir_tok.format_chat_prompt(&[("user".into(), "Hello".into())], true),
        "[CUSTOM:user]Hello[/CUSTOM][CUSTOM:assistant]"
    );
    let _ = std::fs::remove_file(&tmp_gguf);
    let _ = std::fs::remove_dir_all(&tmp_hf);
}

#[test]
fn stage2_cross_engine_tokenizer_parity_vs_cpp() {
    let Some(cpp_bin) = find_cpp_stage2_bin() else {
        eprintln!("SKIPPED: build test-twindragon-stage2 in twindragon.cpp/ to run this cross-engine test");
        return;
    };

    let difficult_texts: &[&str] = &[
        "Hello world",
        "0 1 42 3.14159 2026-12-31 9876543210",
        "fn foo(x: i32) -> i32 { return x * 2 + 1; }",
        "{\"name\": \"get_val\", \"a_b\": [1, 2, 3]}\n",
        "  leading   spaces\t\ttabs\n\nnewlines",
        "Hello 🚀 world 😀👍 family: 👨‍👩‍👧‍👦",
        "日本語のテスト漢字",
        "Привет мир 2026",
        "مرحبا بالعالم",
        "don't we're it'll Bob's",
        "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n<think>ok</think>",
        "<s>[INST] Hello world 2026 [/INST]</s>",
    ];

    // Write length-prefixed test file so raw newlines/tabs/UTF-8 are preserved identically
    let txt_path = std::env::temp_dir().join("stage2_diff_texts.txt");
    {
        let mut buf = String::new();
        for &s in difficult_texts {
            buf.push_str(&format!("{}\n{s}\n", s.len()));
        }
        std::fs::write(&txt_path, buf).unwrap();
    }

    for (label, tok) in [
        ("bpe_qwen2", build_full_bpe_tokenizer()),
        ("spm_mixtral", build_full_spm_tokenizer()),
    ] {
        let gguf_path = std::env::temp_dir().join(format!("stage2_tok_parity_{label}.gguf"));
        let mut cfg = tiny_cfg(4096);
        cfg.vocab_size = 512;
        let model = RuntimeModel::new_synthetic(cfg, 64, QuantProfile::Bf16, 0x6666);
        save_gguf(&model, &gguf_path, Some(tok.clone()), None).expect("save_gguf");

        // Reload through Rust GGUF reader so we test the full GGUF round-trip too
        let (_, rust_tok_opt, _) = load_checkpoint(&gguf_path, 64).expect("load_checkpoint");
        let rust_tok = rust_tok_opt.expect("embedded tokenizer");

        let out = Command::new(&cpp_bin)
            .arg("--tokenize")
            .arg(&gguf_path)
            .arg(&txt_path)
            .output()
            .expect("failed to execute twindragon.cpp --tokenize");
        assert!(
            out.status.success(),
            "twindragon.cpp --tokenize failed for {label}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        let cpp_lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(cpp_lines.len(), difficult_texts.len(), "line count mismatch for {label}");

        for (idx, (&text, &cpp_line)) in difficult_texts.iter().zip(cpp_lines.iter()).enumerate() {
            let cpp_ids: Vec<u32> = if cpp_line.is_empty() {
                Vec::new()
            } else {
                cpp_line
                    .split(',')
                    .map(|s| s.trim().parse::<u32>().expect("parse cpp token id"))
                    .collect()
            };
            let rust_ids = rust_tok.encode(text);
            assert_eq!(
                rust_ids, cpp_ids,
                "cross-engine tokenizer mismatch [{label}] case #{idx} ({text:?}): rust={rust_ids:?} vs cpp={cpp_ids:?}"
            );
        }
        let _ = std::fs::remove_file(&gguf_path);
    }

    // Also test against full production vocabularies shipped in twindragon.cpp/models/ (if present):
    // Qwen2 BPE (151k), Llama/Mixtral SentencePiece (32k), and Llama-3 BPE (128k).
    if let Some(models_dir) = cpp_bin
        .parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(|p| p.join("models"))
    {
        let shared_difficult: &[&str] = &[
            "Hello world",
            "0 1 42 3.14159 2026-12-31 9876543210",
            "fn foo(x: i32) -> i32 { return x * 2 + 1; }",
            "{\"name\": \"get_val\", \"a_b\": [1, 2, 3]}\n",
            "  leading   spaces\t\ttabs\n\nnewlines",
            "Hello 🚀 world 😀👍 family: 👨‍👩‍👧‍👦",
            "日本語のテスト漢字",
            "Привет мир 2026",
            "مرحبا بالعالم",
            "don't we're it'll Bob's",
        ];
        for (label, fname, extra_specials) in [
            (
                "real_qwen2_bpe",
                "ggml-vocab-qwen2.gguf",
                &[
                    "<|im_start|>user\nhello world<|im_end|>\n<|im_start|>assistant\n",
                    "<|endoftext|>Hello 123456<|im_end|>",
                ][..],
            ),
            (
                "real_llama_spm",
                "ggml-vocab-llama-spm.gguf",
                &[
                    "<s>[INST] Hello world 2026 [/INST]</s>",
                    "<s>Hello\n\tworld! 🚀</s>",
                ][..],
            ),
            (
                "real_llama3_bpe",
                "ggml-vocab-llama-bpe.gguf",
                &[
                    "<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\nHello 2026!<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
                ][..],
            ),
        ] {
            let vpath = models_dir.join(fname);
            if !vpath.is_file() {
                continue;
            }
            let mut cases: Vec<&str> = shared_difficult.to_vec();
            cases.extend_from_slice(extra_specials);
            let real_txt_path = std::env::temp_dir().join(format!("stage2_real_{label}.txt"));
            {
                let mut buf = String::new();
                for &s in &cases {
                    buf.push_str(&format!("{}\n{s}\n", s.len()));
                }
                std::fs::write(&real_txt_path, buf).unwrap();
            }

            let rust_tok = load_gguf_tokenizer(&vpath)
                .unwrap_or_else(|e| panic!("failed to load {fname}: {e}"));
            let out = Command::new(&cpp_bin)
                .arg("--tokenize")
                .arg(&vpath)
                .arg(&real_txt_path)
                .output()
                .expect("failed to execute twindragon.cpp --tokenize on real vocab");
            assert!(
                out.status.success(),
                "twindragon.cpp --tokenize failed for {label}: {}",
                String::from_utf8_lossy(&out.stderr)
            );
            let stdout = String::from_utf8(out.stdout).unwrap();
            let cpp_lines: Vec<&str> = stdout.lines().collect();
            assert_eq!(cpp_lines.len(), cases.len(), "line count mismatch for {label}");
            for (idx, (&text, &cpp_line)) in cases.iter().zip(cpp_lines.iter()).enumerate() {
                let cpp_ids: Vec<u32> = if cpp_line.is_empty() {
                    Vec::new()
                } else {
                    cpp_line
                        .split(',')
                        .map(|s| s.trim().parse::<u32>().expect("parse cpp token id"))
                        .collect()
                };
                let rust_ids = rust_tok.encode(text);
                assert_eq!(
                    rust_ids, cpp_ids,
                    "cross-engine real-vocab tokenizer mismatch [{label}] case #{idx} ({text:?}): rust={rust_ids:?} vs cpp={cpp_ids:?}"
                );
            }
            if label == "real_qwen2_bpe" {
                assert!(rust_tok.chat_template().is_some(), "real Qwen2 GGUF has tokenizer.chat_template");
                let rendered = rust_tok.format_chat_prompt(
                    &[("user".to_string(), "What is 2+2?".to_string())],
                    true,
                );
                assert_eq!(
                    rendered,
                    "<|im_start|>system\nYou are a helpful assistant<|im_end|>\n<|im_start|>user\nWhat is 2+2?<|im_end|>\n<|im_start|>assistant\n"
                );
            }
            eprintln!(
                "[STAGE2 TOKENIZER PARITY] {label:<16}: {}/{} EXACT MATCH",
                cases.len(),
                cases.len()
            );
            let _ = std::fs::remove_file(&real_txt_path);
        }
    }
    let _ = std::fs::remove_file(&txt_path);
}

/// Build a realistically scaled (Xavier / GPT-2 residual-scaled) synthetic BF16 Qwen3 model
/// whose hidden states, residual updates, and logit dynamic range match trained LLMs.
fn build_xavier_synthetic_bf16(cfg: ModelConfig, max_seq: usize, seed: u64) -> RuntimeModel {
    let mut st = seed;
    let mut next_u64 = || -> u64 {
        st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = st;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let d = cfg.hidden_size;
    let inter = cfg.intermediate_size;
    let hd = cfg.head_dim;
    let q_dim = cfg.num_attention_heads * hd;
    let kv_dim = cfg.num_key_value_heads * hd;
    let n_layers = cfg.num_hidden_layers;

    // Pre-norm transformer scales: residual stream RMS ~ 0.5, sublayer residual updates ~ 15% of
    // residual RMS per block (matching real Llama/Qwen pre-norm transformers), and lm_head giving
    // strong logit dynamic range (RMS ~ 1.5, logits spanning ~[-4, +4]).
    let embed_scale = 0.85f32;
    let proj_scale = 1.0f32 / (d as f32).sqrt();
    let res_scale = 0.25f32 / ((2 * n_layers * d) as f32).sqrt();

    let embed_bf16: Vec<u16> = (0..cfg.vocab_size * d)
        .map(|_| {
            let u = ((next_u64() & 0xFFFF) as f32) / 32767.5 - 1.0;
            twindragon_runtime::safetensors::f32_to_bf16(u * embed_scale)
        })
        .collect();
    let mut make_bf16 = |rows: usize, cols: usize, half_range: f32| -> twindragon_runtime::engine::LinearWeight {
        let data: Vec<u16> = (0..rows * cols)
            .map(|_| {
                let u = ((next_u64() & 0xFFFF) as f32) / 32767.5 - 1.0;
                twindragon_runtime::safetensors::f32_to_bf16(u * half_range)
            })
            .collect();
        twindragon_runtime::engine::LinearWeight::Bf16 { rows, cols, data }
    };
    let lm_head = make_bf16(cfg.vocab_size, d, 0.05);
    let final_norm = vec![1.0f32; d];

    let mut layers = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        layers.push(twindragon_runtime::engine::TransformerLayer {
            input_norm: vec![1.0f32; d],
            post_attn_norm: vec![1.0f32; d],
            q_norm: Some(vec![1.0f32; hd]),
            k_norm: Some(vec![1.0f32; hd]),
            v_norm: None,
            v_norm_no_scale: false,
            attention_k_eq_v: false,
            q_proj: make_bf16(q_dim, d, proj_scale),
            k_proj: make_bf16(kv_dim, d, proj_scale),
            v_proj: make_bf16(kv_dim, d, proj_scale),
            q_bias: None,
            k_bias: None,
            v_bias: None,
            attn_gate_proj: None,
            attn_gate_bias: None,
            o_proj: make_bf16(d, q_dim, res_scale),
            pre_ff_norm: None,
            pre_ff_norm_2: None,
            post_ff_norm: None,
            post_ff_norm_1: None,
            post_ff_norm_2: None,
            layer_scalar: None,
            mlp: twindragon_runtime::engine::LayerMlp::Dense {
                gate_proj: make_bf16(inter, d, proj_scale),
                up_proj: make_bf16(inter, d, proj_scale),
                down_proj: make_bf16(d, inter, res_scale),
            },
        });
    }
    let (rope_cos, rope_sin) = twindragon_runtime::engine::build_rope_tables_scaled(
        max_seq,
        cfg.head_dim,
        cfg.rope_theta,
        &cfg.rope_scaling,
    );
    let (global_rope_cos, global_rope_sin, scalable_softmax_lut) =
        RuntimeModel::build_aux_tables(&cfg, max_seq);
    RuntimeModel {
        cfg,
        embed_bf16: Some(embed_bf16),
        lm_head,
        final_norm,
        layers,
        rope_cos,
        rope_sin,
        global_rope_cos,
        global_rope_sin,
        scalable_softmax_lut,
        max_seq,
        nested_cpu_mode: twindragon_runtime::engine::NestedCpuMode::Off,
        split_plane: None,
    }
}

#[test]
fn stage2_cross_engine_logprob_parity_gate() {
    let Some(cpp_bin) = find_cpp_stage2_bin() else {
        eprintln!("SKIPPED: build test-twindragon-stage2 in twindragon.cpp/ to run this cross-engine test");
        return;
    };

    let mut cfg = tiny_cfg(4096);
    cfg.hidden_size = 512;
    cfg.intermediate_size = 512;
    cfg.num_attention_heads = 8;
    cfg.num_key_value_heads = 4;
    cfg.head_dim = 64;
    cfg.num_hidden_layers = 4;
    cfg.vocab_size = 512;
    cfg.tie_word_embeddings = false;
    let bf16 = build_xavier_synthetic_bf16(cfg, 256, 0xABCD);

    // 128-token prompt (127 next-token log-prob predictions so p99 is a genuine 99th percentile)
    let tokens: Vec<u32> = (0..128).map(|i| ((i * 17 + 3) % 60 + 1) as u32).collect();
    let toks_csv: String = tokens
        .iter()
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");

    let tok = build_full_bpe_tokenizer();
    let mut failures = Vec::new();
    let mut saved_h4_q127_cpp: Option<Vec<f64>> = None;
    let mut saved_h4_q63_rust: Option<Vec<f64>> = None;

    // 1. Unquantized F32 reference anchor: proves transformer ops (RMSNorm, QK-Norm, RoPE, GQA, SwiGLU) agree
    {
        let gguf_f32 = std::env::temp_dir().join("stage2_logprob_f32_ref.gguf");
        let meta = GgufModelMetadata {
            arch: "qwen3".into(),
            name: "f32-ref".into(),
            file_type: 0,
            cfg: bf16.cfg.clone(),
            rht_sign_mask: TD_RHT64_SIGN_MASK,
            rht_enabled: false,
            activation_qmax: 127,
            calibration: "zero-cal".into(),
            tokenizer: Some(tok.clone()),
            chat_template: None,
        };
        let kvs = build_gguf_kvs(&meta);
        let d = bf16.cfg.hidden_size as u64;
        let v = bf16.cfg.vocab_size as u64;
        let mut specs = vec![
            ("token_embd.weight".into(), vec![d, v], GgmlType::F32),
            ("output.weight".into(), vec![d, v], GgmlType::F32),
            ("output_norm.weight".into(), vec![d], GgmlType::F32),
        ];
        for (l, layer) in bf16.layers.iter().enumerate() {
            specs.push((format!("blk.{l}.attn_norm.weight"), vec![d], GgmlType::F32));
            specs.push((format!("blk.{l}.ffn_norm.weight"), vec![d], GgmlType::F32));
            if let Some(qn) = &layer.q_norm {
                specs.push((format!("blk.{l}.attn_q_norm.weight"), vec![qn.len() as u64], GgmlType::F32));
            }
            if let Some(kn) = &layer.k_norm {
                specs.push((format!("blk.{l}.attn_k_norm.weight"), vec![kn.len() as u64], GgmlType::F32));
            }
            specs.push((format!("blk.{l}.attn_q.weight"), vec![layer.q_proj.cols() as u64, layer.q_proj.rows() as u64], GgmlType::F32));
            specs.push((format!("blk.{l}.attn_k.weight"), vec![layer.k_proj.cols() as u64, layer.k_proj.rows() as u64], GgmlType::F32));
            specs.push((format!("blk.{l}.attn_v.weight"), vec![layer.v_proj.cols() as u64, layer.v_proj.rows() as u64], GgmlType::F32));
            specs.push((format!("blk.{l}.attn_output.weight"), vec![layer.o_proj.cols() as u64, layer.o_proj.rows() as u64], GgmlType::F32));
            if let twindragon_runtime::engine::LayerMlp::Dense { gate_proj, up_proj, down_proj } = &layer.mlp {
                specs.push((format!("blk.{l}.ffn_gate.weight"), vec![gate_proj.cols() as u64, gate_proj.rows() as u64], GgmlType::F32));
                specs.push((format!("blk.{l}.ffn_up.weight"), vec![up_proj.cols() as u64, up_proj.rows() as u64], GgmlType::F32));
                specs.push((format!("blk.{l}.ffn_down.weight"), vec![down_proj.cols() as u64, down_proj.rows() as u64], GgmlType::F32));
            }
        }
        let lin_to_f32 = |lw: &twindragon_runtime::engine::LinearWeight| -> Vec<f32> {
            match lw {
                twindragon_runtime::engine::LinearWeight::Bf16 { data, .. } => {
                    data.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect()
                }
                _ => unreachable!(),
            }
        };
        let emb_f32: Vec<f32> = bf16
            .embed_bf16
            .as_ref()
            .unwrap()
            .iter()
            .map(|&u| f32::from_bits((u as u32) << 16))
            .collect();
        let mut w = GgufStreamWriter::create(&gguf_f32, &kvs, specs).unwrap();
        w.write_f32_tensor("token_embd.weight", &emb_f32).unwrap();
        w.write_f32_tensor("output.weight", &lin_to_f32(&bf16.lm_head)).unwrap();
        w.write_f32_tensor("output_norm.weight", &bf16.final_norm).unwrap();
        for (l, layer) in bf16.layers.iter().enumerate() {
            w.write_f32_tensor(&format!("blk.{l}.attn_norm.weight"), &layer.input_norm).unwrap();
            w.write_f32_tensor(&format!("blk.{l}.ffn_norm.weight"), &layer.post_attn_norm).unwrap();
            if let Some(qn) = &layer.q_norm { w.write_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), qn).unwrap(); }
            if let Some(kn) = &layer.k_norm { w.write_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), kn).unwrap(); }
            w.write_f32_tensor(&format!("blk.{l}.attn_q.weight"), &lin_to_f32(&layer.q_proj)).unwrap();
            w.write_f32_tensor(&format!("blk.{l}.attn_k.weight"), &lin_to_f32(&layer.k_proj)).unwrap();
            w.write_f32_tensor(&format!("blk.{l}.attn_v.weight"), &lin_to_f32(&layer.v_proj)).unwrap();
            w.write_f32_tensor(&format!("blk.{l}.attn_output.weight"), &lin_to_f32(&layer.o_proj)).unwrap();
            if let twindragon_runtime::engine::LayerMlp::Dense { gate_proj, up_proj, down_proj } = &layer.mlp {
                w.write_f32_tensor(&format!("blk.{l}.ffn_gate.weight"), &lin_to_f32(gate_proj)).unwrap();
                w.write_f32_tensor(&format!("blk.{l}.ffn_up.weight"), &lin_to_f32(up_proj)).unwrap();
                w.write_f32_tensor(&format!("blk.{l}.ffn_down.weight"), &lin_to_f32(down_proj)).unwrap();
            }
        }
        w.finish().unwrap();
        let (rust_f32, _, _) = load_checkpoint(&gguf_f32, 256).unwrap();
        let rlps = eval_per_token_logprobs(&rust_f32, &tokens);
        let out = Command::new(&cpp_bin).arg("--eval-logprobs").arg(&gguf_f32).arg(&toks_csv).output().unwrap();
        assert!(out.status.success(), "f32_ref cpp failed: {}", String::from_utf8_lossy(&out.stderr));
        let clps: Vec<f64> = String::from_utf8(out.stdout).unwrap().lines().filter(|l| !l.trim().is_empty()).map(|l| l.trim().parse().unwrap()).collect();
        let mut diffs: Vec<f64> = rlps.iter().zip(clps.iter()).map(|(a, b)| (a - b).abs()).collect();
        diffs.sort_by(|a, b| a.total_cmp(b));
        let mean_d = diffs.iter().sum::<f64>() / diffs.len() as f64;
        let p99_idx = ((diffs.len() as f64) * 0.99).ceil().clamp(1.0, diffs.len() as f64) as usize - 1;
        let p99_d = diffs[p99_idx];
        let max_d = *diffs.last().unwrap();
        eprintln!("[STAGE2 LOGPROB PARITY] {:<12}: n={} mean={:.6} p99={:.6} max={:.6}", "f32_ref", diffs.len(), mean_d, p99_d, max_d);
        if p99_d > 0.01 {
            failures.push(format!("f32_ref: p99={p99_d:.6} > 0.01 (max={max_d:.6})"));
        }
        let _ = std::fs::remove_file(&gguf_f32);
    }

    // 2. All Twindragon rate classes (H2, H3, H4, H5 at qmax=127, plus H4 at qmax=63)
    for (label, profile, qmax) in [
        ("td_h4_q127", QuantProfile::H4DotA8, 127u32),
        ("td_h4_q63", QuantProfile::H4DotA7, 63u32),
        ("td_h3_q127", QuantProfile::H3Dot, 127u32),
        ("td_h5_q127", QuantProfile::H5Dot, 127u32),
        ("td_h2_q127", QuantProfile::H2Dot, 127u32),
    ] {
        let mut model = quantize_canonical(&bf16, profile);
        model.set_act_qmax(qmax as i32);

        let gguf_path = std::env::temp_dir().join(format!("stage2_logprob_{label}.gguf"));
        save_gguf(&model, &gguf_path, Some(tok.clone()), None).expect("save_gguf");

        // Reload in Rust CPU so both engines execute from the exact same GGUF file on disk
        let (rust_model, _, _) = load_checkpoint(&gguf_path, 256).expect("load_checkpoint");
        assert_eq!(rust_model.cfg.activation_qmax, Some(qmax));
        let rust_lps = eval_per_token_logprobs(&rust_model, &tokens);

        let out = Command::new(&cpp_bin)
            .arg("--eval-logprobs")
            .arg(&gguf_path)
            .arg(&toks_csv)
            .output()
            .expect("failed to run twindragon.cpp --eval-logprobs");
        assert!(
            out.status.success(),
            "twindragon.cpp --eval-logprobs failed for {label}: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let stdout = String::from_utf8(out.stdout).unwrap();
        let cpp_lps: Vec<f64> = stdout
            .lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| l.trim().parse::<f64>().expect("parse logprob"))
            .collect();
        assert_eq!(rust_lps.len(), cpp_lps.len());

        if label == "td_h4_q127" {
            saved_h4_q127_cpp = Some(cpp_lps.clone());
        } else if label == "td_h4_q63" {
            saved_h4_q63_rust = Some(rust_lps.clone());
        }

        let mut diffs: Vec<f64> = rust_lps
            .iter()
            .zip(cpp_lps.iter())
            .map(|(a, b)| (a - b).abs())
            .collect();
        diffs.sort_by(|a, b| a.total_cmp(b));
        let mean_diff = diffs.iter().sum::<f64>() / (diffs.len() as f64);
        let p99_idx = ((diffs.len() as f64) * 0.99).ceil().clamp(1.0, diffs.len() as f64) as usize - 1;
        let p99_diff = diffs[p99_idx];
        let max_diff = *diffs.last().unwrap();

        eprintln!(
            "[STAGE2 LOGPROB PARITY] {label:<12}: n={} mean={:.6} p99={:.6} max={:.6}",
            diffs.len(),
            mean_diff,
            p99_diff,
            max_diff,
        );
        if p99_diff > 0.01 {
            let first_bad: Vec<String> = rust_lps
                .iter()
                .zip(cpp_lps.iter())
                .enumerate()
                .filter(|(_, (a, b))| (*a - *b).abs() > 1e-4)
                .take(8)
                .map(|(i, (a, b))| format!("p{i}:{:.6}", (*a - *b).abs()))
                .collect();
            eprintln!("  first >1e-4 diffs: {}", first_bad.join(", "));
            failures.push(format!("{label}: p99={p99_diff:.6} > 0.01 (max={max_diff:.6})"));
        }

        let _ = std::fs::remove_file(&gguf_path);
    }

    // 3. Discriminative sanity check: mismatched activation width (Rust qmax=63 vs C++ qmax=127)
    // MUST diverge well above 0.01 so the gate genuinely catches width mismatches.
    if let (Some(q127), Some(q63)) = (saved_h4_q127_cpp, saved_h4_q63_rust) {
        let mut mdiffs: Vec<f64> = q127.iter().zip(q63.iter()).map(|(a, b)| (a - b).abs()).collect();
        mdiffs.sort_by(|a, b| a.total_cmp(b));
        let p99_idx = ((mdiffs.len() as f64) * 0.99).ceil().clamp(1.0, mdiffs.len() as f64) as usize - 1;
        let m_mean = mdiffs.iter().sum::<f64>() / mdiffs.len() as f64;
        let m_p99 = mdiffs[p99_idx];
        eprintln!(
            "[STAGE2 LOGPROB PARITY] {:<12}: n={} mean={:.6} p99={:.6} max={:.6} (expected > 0.01)",
            "q63_vs_q127",
            mdiffs.len(),
            m_mean,
            m_p99,
            mdiffs.last().unwrap(),
        );
        assert!(
            m_p99 > 0.01,
            "mismatched qmax=63 vs qmax=127 must exceed 0.01 (got p99={m_p99:.6})"
        );
    }

    assert!(
        failures.is_empty(),
        "Stage 2 log-prob parity gate failed: {}",
        failures.join("; ")
    );
}

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Byte-Level BPE & SentencePiece (Mixtral / Llama) Tokenizer + Jinja2 Chat Templates.
//!
//! Supports:
//! - GPT-2 / Qwen2 / Qwen3 / Llama-3 byte-level BPE (`tokenizer.ggml.model == "gpt2"`, HF `tokenizer.json`)
//! - SentencePiece BPE / Unigram (`tokenizer.ggml.model == "llama"`, HF `tokenizer.model` protobuf,
//!   and Mixtral-style HF `tokenizer.json` with Metaspace + `<0x00>`..`<0xFF>` byte fallback)
//! - Metadata-driven chat templates read from GGUF `tokenizer.chat_template` or HF `tokenizer_config.json`,
//!   with graceful fallback to special-token detection only when metadata has no template.

use crate::json::{parse_json, Json};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs;
use std::path::Path;

const SPM_SPACE_STR: &str = "\u{2581}";

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TokenizerAlgo {
    /// GPT-2 / Qwen2 / Qwen3 / Llama-3 byte-level BPE (`tokenizer.ggml.model == "gpt2"`).
    ByteLevelBpe,
    /// SentencePiece score-based or Metaspace BPE (`tokenizer.ggml.model == "llama"`, e.g. Mixtral).
    SentencePiece,
}

#[derive(Clone)]
pub struct BpeTokenizer {
    algo: TokenizerAlgo,
    pre_type: String,
    vocab: HashMap<String, u32>,
    added_tokens: HashMap<String, u32>,
    /// Special/added tokens sorted by descending byte length for longest-first exact matching in `encode()`.
    sorted_specials: Vec<(String, u32)>,
    id_to_token: Vec<String>,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    merges: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    byte_tokens: [Option<u32>; 256],
    add_space_prefix: bool,
    add_bos_token: bool,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    unk_token_id: Option<u32>,
    chat_template: Option<String>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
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
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

fn parse_spm_byte_token(tok: &str) -> Option<u8> {
    let b = tok.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        let hi = (b[3] as char).to_digit(16)?;
        let lo = (b[4] as char).to_digit(16)?;
        Some(((hi << 4) | lo) as u8)
    } else {
        None
    }
}

fn is_likely_special_token(tok: &str) -> bool {
    (tok.starts_with("<|") && tok.ends_with("|>"))
        || tok == "<think>"
        || tok == "</think>"
        || tok == "<s>"
        || tok == "</s>"
        || tok == "<unk>"
        || tok == "<bos>"
        || tok == "<eos>"
        || tok == "[INST]"
        || tok == "[/INST]"
}

fn build_sorted_specials(added_tokens: &HashMap<String, u32>) -> Vec<(String, u32)> {
    let mut sorted_specials: Vec<(String, u32)> = added_tokens
        .iter()
        .filter(|(k, _)| !k.is_empty())
        .map(|(k, &v)| (k.clone(), v))
        .collect();
    sorted_specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));
    sorted_specials
}

/// Detect whether a HuggingFace `tokenizer.json` describes a SentencePiece / Metaspace tokenizer
/// (such as Mixtral-8x7B, Mistral-7B, Llama-2, or Unigram SPM).
fn json_is_sentencepiece(root: &Json, model: &Json, vocab_keys: impl Iterator<Item = impl AsRef<str>>) -> bool {
    if model.get("type").and_then(|v| v.as_str()) == Some("Unigram") {
        return true;
    }
    if model.get("byte_fallback").and_then(|v| v.as_bool()) == Some(true) {
        return true;
    }
    let has_metaspace_in = |node: Option<&Json>| -> bool {
        let Some(n) = node else { return false };
        if n.get("type").and_then(|v| v.as_str()) == Some("Metaspace") {
            return true;
        }
        if let Some(arr) = n
            .get("normalizers")
            .or_else(|| n.get("pretokenizers"))
            .or_else(|| n.get("decoders"))
            .and_then(|v| v.as_arr())
        {
            for item in arr {
                let t = item.get("type").and_then(|v| v.as_str());
                if matches!(t, Some("Metaspace") | Some("ByteFallback")) {
                    return true;
                }
                if t == Some("Prepend") && item.get("prepend").and_then(|v| v.as_str()) == Some(SPM_SPACE_STR) {
                    return true;
                }
                if t == Some("Replace") && item.get("content").and_then(|v| v.as_str()) == Some(SPM_SPACE_STR) {
                    return true;
                }
            }
        }
        false
    };
    if has_metaspace_in(root.get("normalizer"))
        || has_metaspace_in(root.get("pre_tokenizer"))
        || has_metaspace_in(root.get("decoder"))
    {
        return true;
    }
    let mut has_byte0 = false;
    let mut has_spm_space = false;
    for k in vocab_keys {
        let s = k.as_ref();
        if s == "<0x00>" || s == "<0x0A>" {
            has_byte0 = true;
        } else if s.starts_with(SPM_SPACE_STR) {
            has_spm_space = true;
        }
        if has_byte0 && has_spm_space {
            return true;
        }
    }
    false
}

/// Detect whether a HuggingFace `tokenizer.json` uses Llama-3 (`\p{N}{1,3}`) vs Qwen2 (`\p{N}`) pre-tokenization.
fn detect_json_pre_type(root: &Json) -> String {
    let inspect = |node: &Json| -> Option<String> {
        if let Some(pat) = node
            .get("pattern")
            .and_then(|p| p.get("Regex"))
            .and_then(|v| v.as_str())
        {
            if pat.contains("\\p{N}{1,3}") {
                return Some("llama3".to_string());
            }
        }
        if let Some(arr) = node.get("pretokenizers").and_then(|v| v.as_arr()) {
            for item in arr {
                if let Some(pat) = item
                    .get("pattern")
                    .and_then(|p| p.get("Regex"))
                    .and_then(|v| v.as_str())
                {
                    if pat.contains("\\p{N}{1,3}") {
                        return Some("llama3".to_string());
                    }
                }
            }
        }
        None
    };
    if let Some(pt) = root.get("pre_tokenizer").and_then(inspect) {
        return pt;
    }
    // Byte-level splitting without a pattern of its own is the GPT-2 rule (OLMoE)
    if let Some(pt) = root.get("pre_tokenizer") {
        let steps: Vec<&Json> = match pt.get("pretokenizers").and_then(|v| v.as_arr()) {
            Some(v) => v.iter().collect(),
            None => vec![pt],
        };
        let has_pattern = steps.iter().any(|s| s.get("pattern").is_some());
        if !has_pattern && steps.iter().any(|s| s.get("type").and_then(|v| v.as_str()) == Some("ByteLevel")) {
            return "olmo".to_string();
        }
    }
    "qwen2".to_string()
}

/// Detect whether a SentencePiece `tokenizer.json` prepends `▁` (default true unless explicitly disabled).
fn detect_json_add_space_prefix(root: &Json) -> bool {
    let check_node = |n: &Json| -> Option<bool> {
        if n.get("type").and_then(|v| v.as_str()) == Some("Metaspace") {
            if let Some(add) = n.get("add_prefix_space").and_then(|v| v.as_bool()) {
                return Some(add);
            }
            if let Some(scheme) = n.get("prepend_scheme").and_then(|v| v.as_str()) {
                return Some(scheme != "never");
            }
        }
        if let Some(arr) = n
            .get("normalizers")
            .or_else(|| n.get("pretokenizers"))
            .and_then(|v| v.as_arr())
        {
            for item in arr {
                let t = item.get("type").and_then(|v| v.as_str());
                if t == Some("Prepend") && item.get("prepend").and_then(|v| v.as_str()) == Some(SPM_SPACE_STR) {
                    return Some(true);
                }
                if t == Some("Metaspace") {
                    if let Some(add) = item.get("add_prefix_space").and_then(|v| v.as_bool()) {
                        return Some(add);
                    }
                    if let Some(scheme) = item.get("prepend_scheme").and_then(|v| v.as_str()) {
                        return Some(scheme != "never");
                    }
                }
            }
        }
        None
    };
    if let Some(b) = root.get("normalizer").and_then(check_node) {
        return b;
    }
    if let Some(b) = root.get("pre_tokenizer").and_then(check_node) {
        return b;
    }
    true
}

// ============================================================================
// Minimal Pure-Rust SentencePiece Protobuf (`tokenizer.model`) Reader
// ============================================================================

fn read_pb_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut val = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() {
        let b = buf[*pos];
        *pos += 1;
        val |= ((b & 0x7F) as u64) << shift;
        if (b & 0x80) == 0 {
            return Ok(val);
        }
        shift += 7;
        if shift >= 64 {
            return Err("protobuf varint overflow in tokenizer.model".to_string());
        }
    }
    Err("unexpected EOF reading protobuf varint in tokenizer.model".to_string())
}

fn skip_pb_field(buf: &[u8], pos: &mut usize, wire_type: u64) -> Result<(), String> {
    match wire_type {
        0 => {
            let _ = read_pb_varint(buf, pos)?;
            Ok(())
        }
        1 => {
            if *pos + 8 > buf.len() {
                return Err("EOF skipping 64-bit field in tokenizer.model".to_string());
            }
            *pos += 8;
            Ok(())
        }
        2 => {
            let len = read_pb_varint(buf, pos)? as usize;
            if *pos + len > buf.len() {
                return Err("EOF skipping length-delimited field in tokenizer.model".to_string());
            }
            *pos += len;
            Ok(())
        }
        5 => {
            if *pos + 4 > buf.len() {
                return Err("EOF skipping 32-bit field in tokenizer.model".to_string());
            }
            *pos += 4;
            Ok(())
        }
        other => Err(format!("unsupported protobuf wire type {other} in tokenizer.model")),
    }
}

fn parse_spm_piece_msg(buf: &[u8]) -> Result<(String, f32, i32), String> {
    let mut pos = 0usize;
    let mut piece = String::new();
    let mut score = 0.0f32;
    let mut ptype = 1i32; // NORMAL
    while pos < buf.len() {
        let tag = read_pb_varint(buf, &mut pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match (field_num, wire_type) {
            (1, 2) => {
                let len = read_pb_varint(buf, &mut pos)? as usize;
                if pos + len > buf.len() {
                    return Err("EOF reading SentencePiece.piece".to_string());
                }
                piece = String::from_utf8_lossy(&buf[pos..pos + len]).into_owned();
                pos += len;
            }
            (2, 5) => {
                if pos + 4 > buf.len() {
                    return Err("EOF reading SentencePiece.score".to_string());
                }
                score = f32::from_le_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]);
                pos += 4;
            }
            (3, 0) => {
                ptype = read_pb_varint(buf, &mut pos)? as i32;
            }
            _ => skip_pb_field(buf, &mut pos, wire_type)?,
        }
    }
    Ok((piece, score, ptype))
}

fn parse_spm_normalizer_spec(buf: &[u8]) -> Result<Option<bool>, String> {
    let mut pos = 0usize;
    let mut add_dummy_prefix = None;
    while pos < buf.len() {
        let tag = read_pb_varint(buf, &mut pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match (field_num, wire_type) {
            (4, 0) => {
                add_dummy_prefix = Some(read_pb_varint(buf, &mut pos)? != 0);
            }
            _ => skip_pb_field(buf, &mut pos, wire_type)?,
        }
    }
    Ok(add_dummy_prefix)
}

fn parse_spm_trainer_spec(buf: &[u8]) -> Result<(Option<u32>, Option<u32>, Option<u32>), String> {
    let mut pos = 0usize;
    let mut unk_id = None;
    let mut bos_id = None;
    let mut eos_id = None;
    while pos < buf.len() {
        let tag = read_pb_varint(buf, &mut pos)?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match (field_num, wire_type) {
            (40, 0) => {
                let v = read_pb_varint(buf, &mut pos)? as i64;
                if v >= 0 {
                    unk_id = Some(v as u32);
                }
            }
            (41, 0) => {
                let v = read_pb_varint(buf, &mut pos)? as i64;
                if v >= 0 {
                    bos_id = Some(v as u32);
                }
            }
            (42, 0) => {
                let v = read_pb_varint(buf, &mut pos)? as i64;
                if v >= 0 {
                    eos_id = Some(v as u32);
                }
            }
            _ => skip_pb_field(buf, &mut pos, wire_type)?,
        }
    }
    Ok((unk_id, bos_id, eos_id))
}

// ============================================================================
// BpeTokenizer Implementation (Byte-Level BPE + SentencePiece)
// ============================================================================

impl BpeTokenizer {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        if p.extension().and_then(|e| e.to_str()) == Some("model") {
            return Self::from_sentencepiece_model_file(p);
        }
        let text = fs::read_to_string(p).map_err(|e| e.to_string())?;
        let mut tok = Self::from_json_str(&text)?;
        // Automatically pick up sibling tokenizer_config.json chat_template if present
        if let Some(dir) = p.parent() {
            if let Some(tmpl) = load_chat_template_from_dir(dir) {
                tok.chat_template = Some(tmpl);
            }
        }
        Ok(tok)
    }

    /// Load a tokenizer (preferring `tokenizer.json`, falling back to SentencePiece `tokenizer.model`)
    /// plus `chat_template` from `tokenizer_config.json` in a HuggingFace directory.
    pub fn from_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let dir = dir.as_ref();
        let json_path = dir.join("tokenizer.json");
        let spm_path = dir.join("tokenizer.model");
        let mut tok = if json_path.exists() {
            Self::from_file(&json_path)?
        } else if spm_path.exists() {
            Self::from_sentencepiece_model_file(&spm_path)?
        } else {
            return Err(format!(
                "no tokenizer.json or tokenizer.model found in {}",
                dir.display()
            ));
        };
        if let Some(tmpl) = load_chat_template_from_dir(dir) {
            tok.chat_template = Some(tmpl);
        }
        Ok(tok)
    }

    /// Load a SentencePiece binary protobuf `tokenizer.model` file (e.g. Mixtral, Llama-2, Mistral).
    pub fn from_sentencepiece_model_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let bytes = fs::read(p).map_err(|e| e.to_string())?;
        let mut tok = Self::from_sentencepiece_model_bytes(&bytes)?;
        if let Some(dir) = p.parent() {
            if let Some(tmpl) = load_chat_template_from_dir(dir) {
                tok.chat_template = Some(tmpl);
            }
        }
        Ok(tok)
    }

    /// Parse a SentencePiece binary protobuf `ModelProto` buffer.
    pub fn from_sentencepiece_model_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut pos = 0usize;
        let mut tokens = Vec::new();
        let mut scores = Vec::new();
        let mut token_types = Vec::new();
        let mut add_space_prefix = true;
        let mut unk_id = None;
        let mut bos_id = None;
        let mut eos_id = None;

        while pos < bytes.len() {
            let tag = read_pb_varint(bytes, &mut pos)?;
            let field_num = tag >> 3;
            let wire_type = tag & 7;
            match (field_num, wire_type) {
                (1, 2) => {
                    let len = read_pb_varint(bytes, &mut pos)? as usize;
                    if pos + len > bytes.len() {
                        return Err("EOF reading ModelProto.pieces".to_string());
                    }
                    let (piece, score, ptype) = parse_spm_piece_msg(&bytes[pos..pos + len])?;
                    pos += len;
                    tokens.push(piece);
                    scores.push(score);
                    token_types.push(ptype);
                }
                (2, 2) => {
                    let len = read_pb_varint(bytes, &mut pos)? as usize;
                    if pos + len > bytes.len() {
                        return Err("EOF reading ModelProto.trainer_spec".to_string());
                    }
                    let (u, b, e) = parse_spm_trainer_spec(&bytes[pos..pos + len])?;
                    pos += len;
                    unk_id = unk_id.or(u);
                    bos_id = bos_id.or(b);
                    eos_id = eos_id.or(e);
                }
                (3, 2) => {
                    let len = read_pb_varint(bytes, &mut pos)? as usize;
                    if pos + len > bytes.len() {
                        return Err("EOF reading ModelProto.normalizer_spec".to_string());
                    }
                    if let Some(flag) = parse_spm_normalizer_spec(&bytes[pos..pos + len])? {
                        add_space_prefix = flag;
                    }
                    pos += len;
                }
                _ => skip_pb_field(bytes, &mut pos, wire_type)?,
            }
        }
        if tokens.is_empty() {
            return Err("SentencePiece tokenizer.model contains no pieces".to_string());
        }
        Self::from_gguf_full(
            "llama",
            None,
            tokens,
            Vec::new(),
            Some(&scores),
            Some(&token_types),
            Some(add_space_prefix),
            Some(true),
            bos_id,
            eos_id,
            unk_id,
            None,
        )
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let model = root.get("model").ok_or("missing model in tokenizer.json")?;
        let model_type = model.get("type").and_then(|v| v.as_str()).unwrap_or("BPE");

        // Handle HuggingFace Unigram `tokenizer.json` where `model.vocab` is `[[piece, score], ...]`
        if model_type == "Unigram" {
            let vocab_arr = model
                .get("vocab")
                .and_then(|v| v.as_arr())
                .ok_or("missing Unigram model.vocab array")?;
            let mut tokens = Vec::with_capacity(vocab_arr.len());
            let mut scores = Vec::with_capacity(vocab_arr.len());
            let mut token_types = Vec::with_capacity(vocab_arr.len());
            for entry in vocab_arr {
                let pair = entry.as_arr().ok_or("bad Unigram vocab entry")?;
                let piece = pair.first().and_then(|v| v.as_str()).ok_or("bad Unigram piece")?.to_string();
                let score = pair.get(1).and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
                let ttype = if parse_spm_byte_token(&piece).is_some() {
                    6
                } else if is_likely_special_token(&piece) {
                    3
                } else {
                    1
                };
                tokens.push(piece);
                scores.push(score);
                token_types.push(ttype);
            }
            if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_arr()) {
                for entry in arr {
                    if let (Some(content), Some(id)) = (
                        entry.get("content").and_then(|v| v.as_str()),
                        entry.get("id").and_then(|v| v.as_usize()),
                    ) {
                        if id >= tokens.len() {
                            tokens.resize(id + 1, String::new());
                            scores.resize(id + 1, 0.0);
                            token_types.resize(id + 1, 5);
                        }
                        tokens[id] = content.to_string();
                        let is_sp = entry.get("special").and_then(|v| v.as_bool()).unwrap_or(true);
                        token_types[id] = if is_sp { 3 } else { 4 };
                    }
                }
            }
            let add_space_prefix = detect_json_add_space_prefix(&root);
            return Self::from_gguf_full(
                "llama",
                None,
                tokens,
                Vec::new(),
                Some(&scores),
                Some(&token_types),
                Some(add_space_prefix),
                Some(true),
                None,
                None,
                model.get("unk_id").and_then(|v| v.as_usize()).map(|u| u as u32),
                None,
            );
        }

        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_obj())
            .ok_or("missing model.vocab")?;

        let is_spm = json_is_sentencepiece(&root, model, vocab_obj.iter().map(|(k, _)| k.as_str()));

        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut max_id = 0usize;
        for (tok, id_j) in vocab_obj {
            let id = id_j.as_usize().ok_or("bad vocab id")?;
            if id > max_id {
                max_id = id;
            }
            vocab.insert(tok.clone(), id as u32);
        }
        let mut added_tokens = HashMap::new();
        if let Some(arr) = root.get("added_tokens").and_then(|v| v.as_arr()) {
            for entry in arr {
                if let (Some(content), Some(id)) = (
                    entry.get("content").and_then(|v| v.as_str()),
                    entry.get("id").and_then(|v| v.as_usize()),
                ) {
                    if id > max_id {
                        max_id = id;
                    }
                    added_tokens.insert(content.to_string(), id as u32);
                }
            }
        }
        let mut id_to_token = vec![String::new(); max_id + 1];
        let mut token_types = vec![1i32; max_id + 1];
        let mut byte_tokens = [None; 256];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = tok.clone();
            if is_spm {
                if let Some(b) = parse_spm_byte_token(tok) {
                    token_types[id as usize] = 6;
                    byte_tokens[b as usize] = Some(id);
                }
            }
        }
        for (tok, &id) in &added_tokens {
            id_to_token[id as usize] = tok.clone();
            token_types[id as usize] = 3;
            vocab.remove(tok);
        }

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_arr())
            .ok_or("missing model.merges")?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        let mut scores = if is_spm { vec![0.0f32; max_id + 1] } else { Vec::new() };
        for (rank, entry) in merges_arr.iter().enumerate() {
            let pair_ab = if let Some(pair) = entry.as_arr() {
                if pair.len() == 2 {
                    match (pair[0].as_str(), pair[1].as_str()) {
                        (Some(a), Some(b)) => Some((a.to_string(), b.to_string())),
                        _ => None,
                    }
                } else {
                    None
                }
            } else if let Some(s) = entry.as_str() {
                s.split_once(' ').map(|(a, b)| (a.to_string(), b.to_string()))
            } else {
                None
            };
            if let Some((a, b)) = pair_ab {
                if is_spm {
                    let merged = format!("{a}{b}");
                    if let Some(&tid) = vocab.get(&merged) {
                        scores[tid as usize] = -(rank as f32) - 1.0;
                    }
                }
                merges.insert((a, b), rank);
            }
        }

        let sorted_specials = build_sorted_specials(&added_tokens);
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let pre_type = if is_spm {
            String::new()
        } else {
            detect_json_pre_type(&root)
        };
        let add_space_prefix = if is_spm {
            detect_json_add_space_prefix(&root)
        } else {
            false
        };
        let bos_token_id = added_tokens
            .get("<s>")
            .or_else(|| added_tokens.get("<|begin_of_text|>"))
            .or_else(|| vocab.get("<s>"))
            .copied();
        let eos_token_id = added_tokens
            .get("</s>")
            .or_else(|| added_tokens.get("<|im_end|>"))
            .or_else(|| added_tokens.get("<|endoftext|>"))
            .or_else(|| vocab.get("</s>"))
            .copied();
        let unk_token_id = added_tokens
            .get("<unk>")
            .or_else(|| vocab.get("<unk>"))
            .copied();

        Ok(Self {
            algo: if is_spm {
                TokenizerAlgo::SentencePiece
            } else {
                TokenizerAlgo::ByteLevelBpe
            },
            pre_type,
            vocab,
            added_tokens,
            sorted_specials,
            id_to_token,
            scores,
            token_types,
            merges,
            byte_to_char,
            char_to_byte,
            byte_tokens,
            add_space_prefix,
            add_bos_token: is_spm,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            chat_template: None,
        })
    }

    /// Construct a `BpeTokenizer` from GGUF embedded tokenizer metadata (legacy signature, defaults to GPT-2 BPE).
    pub fn from_gguf_parts(
        tokens: Vec<String>,
        merges_list: Vec<String>,
        token_types: Option<&[i32]>,
    ) -> Result<Self, String> {
        Self::from_gguf_full(
            "gpt2",
            Some("qwen2"),
            tokens,
            merges_list,
            None,
            token_types,
            None,
            None,
            None,
            None,
            None,
            None,
        )
    }

    /// Construct a `BpeTokenizer` from full GGUF `tokenizer.ggml.*` metadata, supporting both
    /// GPT-2/Qwen/Llama-3 BPE (`"gpt2"`) and SentencePiece (`"llama"`, e.g. Mixtral / Llama-2).
    #[allow(clippy::too_many_arguments)]
    pub fn from_gguf_full(
        ggml_model: &str,
        ggml_pre: Option<&str>,
        tokens: Vec<String>,
        merges_list: Vec<String>,
        scores_opt: Option<&[f32]>,
        token_types_opt: Option<&[i32]>,
        add_space_prefix_opt: Option<bool>,
        add_bos_token_opt: Option<bool>,
        bos_token_id: Option<u32>,
        eos_token_id: Option<u32>,
        unk_token_id: Option<u32>,
        chat_template: Option<String>,
    ) -> Result<Self, String> {
        if tokens.is_empty() {
            return Err("GGUF tokenizer.ggml.tokens is empty".to_string());
        }
        let algo = match ggml_model {
            "llama" | "spm" | "t5" => TokenizerAlgo::SentencePiece,
            "gpt2" | "bpe" | "" => TokenizerAlgo::ByteLevelBpe,
            other => {
                return Err(format!(
                    "unsupported GGUF tokenizer.ggml.model '{other}' (supported: gpt2, llama)"
                ))
            }
        };
        let is_spm = algo == TokenizerAlgo::SentencePiece;

        let mut vocab = HashMap::with_capacity(tokens.len());
        let mut added_tokens = HashMap::new();
        let mut token_types = Vec::with_capacity(tokens.len());
        let mut byte_tokens = [None; 256];

        for (id, tok) in tokens.iter().enumerate() {
            let ttype = token_types_opt
                .and_then(|tt| tt.get(id).copied())
                .unwrap_or_else(|| {
                    if is_spm && parse_spm_byte_token(tok).is_some() {
                        6
                    } else if is_likely_special_token(tok) {
                        3
                    } else {
                        1
                    }
                });
            token_types.push(ttype);

            if is_spm && (ttype == 6 || parse_spm_byte_token(tok).is_some()) {
                if let Some(b) = parse_spm_byte_token(tok) {
                    byte_tokens[b as usize] = Some(id as u32);
                }
            }

            // LLAMA_TOKEN_TYPE_CONTROL (3) / USER_DEFINED (4)
            let is_special = ttype == 3 || ttype == 4;
            if is_special {
                added_tokens.insert(tok.clone(), id as u32);
            } else if ttype != 5 {
                // Skip UNUSED (5) from reverse vocab lookup
                vocab.entry(tok.clone()).or_insert(id as u32);
            }
        }

        let mut merges = HashMap::with_capacity(merges_list.len());
        for (rank, entry) in merges_list.iter().enumerate() {
            if let Some((a, b)) = entry.split_once(' ') {
                merges.insert((a.to_string(), b.to_string()), rank);
            }
        }

        let scores = if let Some(sc) = scores_opt {
            let mut v = sc.to_vec();
            v.resize(tokens.len(), 0.0);
            v
        } else if is_spm {
            vec![0.0f32; tokens.len()]
        } else {
            Vec::new()
        };

        let sorted_specials = build_sorted_specials(&added_tokens);
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        let pre_type = if is_spm {
            String::new()
        } else {
            ggml_pre.unwrap_or("qwen2").to_string()
        };
        let add_space_prefix = add_space_prefix_opt.unwrap_or(is_spm);
        let add_bos_token = add_bos_token_opt.unwrap_or(is_spm);

        let bos_id = bos_token_id.or_else(|| {
            added_tokens
                .get("<s>")
                .or_else(|| added_tokens.get("<|begin_of_text|>"))
                .copied()
        });
        let eos_id = eos_token_id.or_else(|| {
            added_tokens
                .get("</s>")
                .or_else(|| added_tokens.get("<|im_end|>"))
                .or_else(|| added_tokens.get("<|endoftext|>"))
                .copied()
        });
        let unk_id = unk_token_id.or_else(|| {
            added_tokens
                .get("<unk>")
                .or_else(|| vocab.get("<unk>"))
                .copied()
        });

        Ok(Self {
            algo,
            pre_type,
            vocab,
            added_tokens,
            sorted_specials,
            id_to_token: tokens,
            scores,
            token_types,
            merges,
            byte_to_char,
            char_to_byte,
            byte_tokens,
            add_space_prefix,
            add_bos_token,
            bos_token_id: bos_id,
            eos_token_id: eos_id,
            unk_token_id: unk_id,
            chat_template,
        })
    }

    pub fn algo(&self) -> TokenizerAlgo {
        self.algo
    }

    pub fn is_sentencepiece(&self) -> bool {
        self.algo == TokenizerAlgo::SentencePiece
    }

    pub fn gguf_model_name(&self) -> &'static str {
        match self.algo {
            TokenizerAlgo::ByteLevelBpe => "gpt2",
            TokenizerAlgo::SentencePiece => "llama",
        }
    }

    pub fn pre_type(&self) -> &str {
        &self.pre_type
    }

    pub fn scores(&self) -> &[f32] {
        &self.scores
    }

    pub fn add_space_prefix(&self) -> bool {
        self.add_space_prefix
    }

    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id_primary(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn unk_token_id(&self) -> Option<u32> {
        self.unk_token_id
    }

    pub fn chat_template(&self) -> Option<&str> {
        self.chat_template.as_deref()
    }

    pub fn set_chat_template(&mut self, tmpl: Option<String>) {
        self.chat_template = tmpl;
    }

    pub fn with_chat_template(mut self, tmpl: Option<String>) -> Self {
        self.chat_template = tmpl;
        self
    }

    /// Export vocabulary, merges, and token types in GGUF `tokenizer.ggml.*` format.
    pub fn to_gguf_parts(&self) -> (Vec<String>, Vec<String>, Vec<i32>) {
        let tokens = self.id_to_token.clone();
        let token_types = if self.token_types.len() == tokens.len() {
            self.token_types.clone()
        } else {
            let mut tt = vec![1i32; tokens.len()];
            for &id in self.added_tokens.values() {
                if let Some(slot) = tt.get_mut(id as usize) {
                    *slot = 3;
                }
            }
            tt
        };
        let mut merge_pairs: Vec<(usize, String)> = self
            .merges
            .iter()
            .map(|((a, b), &rank)| (rank, format!("{a} {b}")))
            .collect();
        merge_pairs.sort_by_key(|(rank, _)| *rank);
        let merges: Vec<String> = merge_pairs.into_iter().map(|(_, s)| s).collect();
        (tokens, merges, token_types)
    }

    pub fn special_token_id(&self, name: &str) -> Option<u32> {
        self.added_tokens
            .get(name)
            .or_else(|| self.vocab.get(name))
            .copied()
    }

    pub fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids = Vec::new();
        if let Some(id) = self.eos_token_id {
            ids.push(id);
        }
        for name in ["<|im_end|>", "<|endoftext|>", "</s>", "<|eot_id|>", "<eos>"] {
            if let Some(id) = self.special_token_id(name) {
                if !ids.contains(&id) {
                    ids.push(id);
                }
            }
        }
        ids
    }

    pub fn decode_token(&self, id: u32) -> String {
        self.decode_inner(&[id], false)
    }

    /// Encode raw text with exact longest-first special-token splitting followed by either
    /// GPT-2/Qwen/Llama-3 byte-level BPE or SentencePiece (Mixtral/Llama) encoding.
    /// Does not automatically prepend BOS (matches `llama_tokenize(..., add_special=false, parse_special=true)`).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self.algo {
            TokenizerAlgo::ByteLevelBpe => self.encode_bpe(text),
            TokenizerAlgo::SentencePiece => self.encode_spm(text),
        }
    }

    /// Encode text and prepend BOS if the tokenizer's `add_bos_token` is enabled.
    pub fn encode_with_bos(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 5);
        if self.add_bos_token {
            if let Some(bos) = self.bos_token_id {
                ids.push(bos);
            }
        }
        ids.extend(self.encode(text));
        ids
    }

    fn encode_bpe(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        if self.sorted_specials.is_empty() {
            self.encode_bpe_plain_segment(text, &mut ids);
            return ids;
        }
        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            let rem = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            for (tok_str, tok_id) in &self.sorted_specials {
                if rem.starts_with(tok_str.as_str()) {
                    matched = Some((tok_str.len(), *tok_id));
                    break;
                }
            }
            if let Some((mlen, tid)) = matched {
                if pos > plain_start {
                    self.encode_bpe_plain_segment(&text[plain_start..pos], &mut ids);
                }
                ids.push(tid);
                pos += mlen;
                plain_start = pos;
            } else {
                let ch_len = rem.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        if plain_start < text.len() {
            self.encode_bpe_plain_segment(&text[plain_start..], &mut ids);
        }
        ids
    }

    fn encode_bpe_plain_segment(&self, text: &str, ids: &mut Vec<u32>) {
        let chunks = pretokenize_for_pre_type(text, &self.pre_type);
        for chunk in chunks {
            let mut word: Vec<String> = chunk
                .as_bytes()
                .iter()
                .map(|&b| self.byte_to_char[b as usize].to_string())
                .collect();

            while word.len() >= 2 {
                let mut best_rank = usize::MAX;
                let mut best_idx = usize::MAX;
                for i in 0..(word.len() - 1) {
                    if let Some(&rank) = self.merges.get(&(word[i].clone(), word[i + 1].clone())) {
                        if rank < best_rank {
                            best_rank = rank;
                            best_idx = i;
                        }
                    }
                }
                if best_idx == usize::MAX {
                    break;
                }
                let merged = format!("{}{}", word[best_idx], word[best_idx + 1]);
                word[best_idx] = merged;
                word.remove(best_idx + 1);
            }

            for sym in word {
                if let Some(&id) = self.vocab.get(&sym) {
                    ids.push(id);
                }
            }
        }
    }

    /// SentencePiece encoding matching `twindragon.cpp`'s `llm_tokenizer_spm_session`
    /// (special-token partitioning, `' ' -> '▁'`, `add_space_prefix`, priority-queue merges,
    /// stack-based resegmentation, and `<0xHH>` byte fallback).
    fn encode_spm(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 4);
        if text.is_empty() {
            return ids;
        }
        let mut prepend_space = self.add_space_prefix;
        if self.sorted_specials.is_empty() {
            self.encode_spm_plain_segment(text, prepend_space, &mut ids);
            return ids;
        }

        let mut pos = 0usize;
        let mut plain_start = 0usize;
        while pos < text.len() {
            let rem = &text[pos..];
            let mut matched: Option<(usize, u32)> = None;
            for (tok_str, tok_id) in &self.sorted_specials {
                if rem.starts_with(tok_str.as_str()) {
                    matched = Some((tok_str.len(), *tok_id));
                    break;
                }
            }
            if let Some((mlen, tid)) = matched {
                if pos > plain_start {
                    self.encode_spm_plain_segment(&text[plain_start..pos], prepend_space, &mut ids);
                }
                ids.push(tid);
                prepend_space = self.add_space_prefix;
                pos += mlen;
                plain_start = pos;
            } else {
                let ch_len = rem.chars().next().map(|c| c.len_utf8()).unwrap_or(1);
                pos += ch_len;
            }
        }
        if plain_start < text.len() {
            self.encode_spm_plain_segment(&text[plain_start..], prepend_space, &mut ids);
        }
        ids
    }

    fn encode_spm_plain_segment(&self, raw: &str, prepend_space: bool, ids: &mut Vec<u32>) {
        if raw.is_empty() {
            return;
        }
        let mut escaped = String::with_capacity(raw.len() + 8);
        if prepend_space {
            escaped.push_str(SPM_SPACE_STR);
        }
        for ch in raw.chars() {
            if ch == ' ' {
                escaped.push_str(SPM_SPACE_STR);
            } else {
                escaped.push(ch);
            }
        }

        // Split into UTF-8 character symbols linked via prev/next indices
        let mut symbols: Vec<SpmSymbol> = Vec::with_capacity(escaped.chars().count());
        let mut offset = 0usize;
        let bytes = escaped.as_bytes();
        while offset < bytes.len() {
            let ch_len = escaped[offset..].chars().next().map(|c| c.len_utf8()).unwrap_or(1);
            let idx = symbols.len() as isize;
            let next = if offset + ch_len == bytes.len() { -1 } else { idx + 1 };
            symbols.push(SpmSymbol {
                start: offset,
                len: ch_len,
                prev: idx - 1,
                next,
            });
            offset += ch_len;
        }
        if symbols.is_empty() {
            return;
        }

        let use_explicit_merges = !self.merges.is_empty();
        let mut heap: BinaryHeap<SpmBigram> = BinaryHeap::new();
        let mut rev_merge: HashMap<String, (usize, usize)> = HashMap::new();

        let try_add_bigram = |left: isize,
                              right: isize,
                              symbols: &[SpmSymbol],
                              heap: &mut BinaryHeap<SpmBigram>,
                              rev_merge: &mut HashMap<String, (usize, usize)>| {
            if left < 0 || right < 0 {
                return;
            }
            let l = left as usize;
            let r = right as usize;
            let l_sym = &symbols[l];
            let r_sym = &symbols[r];
            let l_str = &escaped[l_sym.start..l_sym.start + l_sym.len];
            let r_str = &escaped[r_sym.start..r_sym.start + r_sym.len];
            let merged_len = l_sym.len + r_sym.len;
            let merged_str = &escaped[l_sym.start..l_sym.start + merged_len];

            let score = if use_explicit_merges {
                let Some(&rank) = self.merges.get(&(l_str.to_string(), r_str.to_string())) else {
                    return;
                };
                -(rank as f32)
            } else {
                let Some(&tid) = self.vocab.get(merged_str) else {
                    return;
                };
                self.scores.get(tid as usize).copied().unwrap_or(0.0)
            };

            heap.push(SpmBigram {
                left: l,
                right: r,
                score,
                size: merged_len,
            });
            rev_merge.insert(merged_str.to_string(), (l, r));
        };

        for i in 1..symbols.len() {
            try_add_bigram((i - 1) as isize, i as isize, &symbols, &mut heap, &mut rev_merge);
        }

        while let Some(bigram) = heap.pop() {
            let l = bigram.left;
            let r = bigram.right;
            if symbols[l].len == 0 || symbols[r].len == 0 || symbols[l].len + symbols[r].len != bigram.size {
                continue;
            }
            let r_next = symbols[r].next;
            symbols[l].len += symbols[r].len;
            symbols[r].len = 0;
            symbols[l].next = r_next;
            if r_next >= 0 {
                symbols[r_next as usize].prev = l as isize;
            }
            let l_prev = symbols[l].prev;
            try_add_bigram(l_prev, l as isize, &symbols, &mut heap, &mut rev_merge);
            try_add_bigram(l as isize, r_next, &symbols, &mut heap, &mut rev_merge);
        }

        // Walk merged symbols and emit token IDs with stack-based resegmentation & byte fallback
        let mut cur_idx: isize = 0;
        while cur_idx >= 0 {
            let sym = symbols[cur_idx as usize];
            cur_idx = sym.next;
            let mut stack: Vec<(usize, usize)> = vec![(sym.start, sym.len)];
            while let Some((st, ln)) = stack.pop() {
                let piece = &escaped[st..st + ln];
                if let Some(&tid) = self.vocab.get(piece) {
                    ids.push(tid);
                    continue;
                }
                if let Some(&(li, ri)) = rev_merge.get(piece) {
                    // Only split if children are strictly smaller (avoid cycles)
                    let ls = symbols[li];
                    let rs = symbols[ri];
                    if ls.len > 0 && rs.len > 0 && ls.len + rs.len == ln {
                        stack.push((rs.start, rs.len));
                        stack.push((ls.start, ls.len));
                        continue;
                    }
                }
                // Byte fallback (`<0xHH>`) matching llama.cpp
                for &b in piece.as_bytes() {
                    if let Some(btid) = self.byte_tokens[b as usize] {
                        ids.push(btid);
                    } else if let Some(unk) = self.unk_token_id {
                        ids.push(unk);
                    }
                }
            }
        }
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        self.decode_inner(ids, true)
    }

    fn decode_inner(&self, ids: &[u32], strip_leading_spm_space: bool) -> String {
        let mut bytes = Vec::new();
        match self.algo {
            TokenizerAlgo::ByteLevelBpe => {
                for &id in ids {
                    if let Some(tok) = self.id_to_token.get(id as usize) {
                        let ttype = self.token_types.get(id as usize).copied().unwrap_or(1);
                        if ttype == 3 || ttype == 4 {
                            bytes.extend_from_slice(tok.as_bytes());
                        } else {
                            for ch in tok.chars() {
                                if let Some(&b) = self.char_to_byte.get(&ch) {
                                    bytes.push(b);
                                } else {
                                    let mut tmp = [0u8; 4];
                                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                                }
                            }
                        }
                    }
                }
            }
            TokenizerAlgo::SentencePiece => {
                let mut first_normal = true;
                for &id in ids {
                    if let Some(tok) = self.id_to_token.get(id as usize) {
                        let ttype = self.token_types.get(id as usize).copied().unwrap_or(1);
                        if ttype == 6 {
                            if let Some(b) = parse_spm_byte_token(tok) {
                                bytes.push(b);
                                first_normal = false;
                            }
                        } else if ttype == 3 || ttype == 4 {
                            bytes.extend_from_slice(tok.as_bytes());
                        } else if let Some(b) = parse_spm_byte_token(tok) {
                            bytes.push(b);
                            first_normal = false;
                        } else {
                            let piece = tok.replace(SPM_SPACE_STR, " ");
                            let slice = if first_normal
                                && strip_leading_spm_space
                                && self.add_space_prefix
                                && piece.starts_with(' ')
                            {
                                &piece[1..]
                            } else {
                                piece.as_str()
                            };
                            bytes.extend_from_slice(slice.as_bytes());
                            first_normal = false;
                        }
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    /// Format chat messages into a prompt string using the model's metadata `chat_template`
    /// (`tokenizer.chat_template` in GGUF or `tokenizer_config.json` in HF), falling back
    /// gracefully to special-token detection only when metadata has no template.
    pub fn format_chat_prompt(
        &self,
        messages: &[(String, String)],
        add_generation_prompt: bool,
    ) -> String {
        if let Some(tmpl) = self.chat_template.as_deref() {
            let bos = self
                .bos_token_id
                .and_then(|id| self.id_to_token.get(id as usize))
                .map(|s| s.as_str())
                .unwrap_or("");
            let eos = self
                .eos_token_id
                .and_then(|id| self.id_to_token.get(id as usize))
                .map(|s| s.as_str())
                .unwrap_or("");
            match render_chat_template(tmpl, messages, bos, eos, add_generation_prompt) {
                Ok(rendered) => return rendered,
                Err(e) => {
                    eprintln!("warning: failed to render metadata chat_template ({e}); falling back to default template");
                }
            }
        }
        self.format_chat_prompt_fallback(messages, add_generation_prompt)
    }

    /// Format chat messages and encode to token IDs using metadata `chat_template` first,
    /// falling back to special-token detection only if no metadata template is present.
    pub fn format_chat_tokens(
        &self,
        messages: &[(String, String)],
        add_generation_prompt: bool,
    ) -> Vec<u32> {
        let prompt = self.format_chat_prompt(messages, add_generation_prompt);
        self.encode(&prompt)
    }

    fn format_chat_prompt_fallback(
        &self,
        messages: &[(String, String)],
        add_generation_prompt: bool,
    ) -> String {
        let mut out = String::new();
        if self.special_token_id("<|im_start|>").is_some()
            && self.special_token_id("<|im_end|>").is_some()
        {
            for (idx, (role, content)) in messages.iter().enumerate() {
                if role == "tool" {
                    let prev_is_tool = idx > 0 && messages[idx - 1].0 == "tool";
                    let next_is_tool = idx + 1 < messages.len() && messages[idx + 1].0 == "tool";
                    if !prev_is_tool {
                        out.push_str("<|im_start|>user");
                    }
                    out.push_str("\n<tool_response>\n");
                    out.push_str(content);
                    out.push_str("\n</tool_response>");
                    if !next_is_tool {
                        out.push_str("<|im_end|>\n");
                    }
                } else {
                    out.push_str("<|im_start|>");
                    out.push_str(role);
                    out.push('\n');
                    out.push_str(content);
                    out.push_str("<|im_end|>\n");
                }
            }
            if add_generation_prompt {
                out.push_str("<|im_start|>assistant\n");
            }
        } else if self.special_token_id("<|start_header_id|>").is_some()
            && self.special_token_id("<|eot_id|>").is_some()
        {
            if self.special_token_id("<|begin_of_text|>").is_some() {
                out.push_str("<|begin_of_text|>");
            }
            for (role, content) in messages {
                let mapped = if role == "tool" { "ipython" } else { role.as_str() };
                out.push_str("<|start_header_id|>");
                out.push_str(mapped);
                out.push_str("<|end_header_id|>\n\n");
                out.push_str(content);
                out.push_str("<|eot_id|>");
            }
            if add_generation_prompt {
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
            }
        } else if self.special_token_id("[INST]").is_some()
            && self.special_token_id("[/INST]").is_some()
        {
            if self.special_token_id("<s>").is_some() {
                out.push_str("<s>");
            }
            for (role, content) in messages {
                if role == "assistant" {
                    out.push_str(content);
                    out.push_str("</s>");
                } else {
                    out.push_str("[INST] ");
                    out.push_str(content);
                    out.push_str(" [/INST]");
                }
            }
        } else {
            for (role, content) in messages {
                let label = match role.as_str() {
                    "system" => "System",
                    "assistant" => "Assistant",
                    "tool" => "Tool",
                    _ => "User",
                };
                out.push_str(label);
                out.push_str(": ");
                out.push_str(content);
                out.push('\n');
            }
            if add_generation_prompt {
                out.push_str("Assistant:");
            }
        }
        out
    }
}

/// Read `chat_template` string from `tokenizer_config.json` in `dir`, if present.
pub fn load_chat_template_from_dir(dir: &Path) -> Option<String> {
    let p = dir.join("tokenizer_config.json");
    if !p.exists() {
        return None;
    }
    let s = fs::read_to_string(&p).ok()?;
    let j = parse_json(&s).ok()?;
    j.get("chat_template")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string())
}

#[derive(Copy, Clone)]
struct SpmSymbol {
    start: usize,
    len: usize,
    prev: isize,
    next: isize,
}

#[derive(Copy, Clone)]
struct SpmBigram {
    left: usize,
    right: usize,
    score: f32,
    size: usize,
}

impl PartialEq for SpmBigram {
    fn eq(&self, other: &Self) -> bool {
        self.score.to_bits() == other.score.to_bits() && self.left == other.left
    }
}

impl Eq for SpmBigram {}

impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> Ordering {
        // Exact match to llama.cpp llm_bigram_spm::comparator:
        // higher score wins; tie-break by smaller `left` index.
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

// ============================================================================
// GPT-2 / Qwen2 / Llama-3 Pre-Tokenizer
// ============================================================================

/// Match standard GPT-2 / Qwen / Llama-3 English contractions (`'s`, `'t`, `'re`, `'ve`, `'m`, `'ll`, `'d`).
fn match_contraction(chars: &[char], i: usize) -> Option<usize> {
    if chars.get(i).copied() != Some('\'') {
        return None;
    }
    let c1 = chars.get(i + 1)?.to_ascii_lowercase();
    let c2 = chars.get(i + 2).map(|c| c.to_ascii_lowercase());
    match (c1, c2) {
        ('r', Some('e')) | ('v', Some('e')) | ('l', Some('l')) => Some(3),
        ('s', _) | ('t', _) | ('m', _) | ('d', _) => Some(2),
        _ => None,
    }
}

/// GPT-2 pre-tokenizer:
/// `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
fn pretokenize_gpt2(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let class = |c: char| match c {
        c if c.is_whitespace() => 0,
        c if c.is_alphabetic() => 1,
        c if c.is_numeric() => 2,
        _ => 3,
    };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        let start = i;
        let lower = !chars[i + 1..n.min(i + 3)].iter().any(|c| c.is_uppercase());
        if let Some(len) = match_contraction(&chars, i).filter(|&len| lower || (len == 2 && chars[i + 1].is_lowercase())) {
            i += len;
        } else {
            let first = if chars[i] == ' ' && i + 1 < n { i + 1 } else { i };
            let k = class(chars[first]);
            if k != 0 {
                i = first + 1;
                while i < n && class(chars[i]) == k {
                    i += 1;
                }
            } else {
                while i < n && class(chars[i]) == 0 {
                    i += 1;
                }
                // leave the last whitespace character to the token that follows
                if i < n && i - start > 1 {
                    i -= 1;
                }
            }
        }
        out.push(chars[start..i].iter().collect());
    }
    out
}

/// Exact Qwen2/Qwen3 (`\p{N}`) and Llama-3 (`\p{N}{1,3}`) pre-tokenizer:
/// `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,max_digits}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
fn pretokenize_for_pre_type(text: &str, pre_type: &str) -> Vec<String> {
    if pre_type == "olmo" || pre_type == "gpt-2" {
        return pretokenize_gpt2(text);
    }
    let max_digits: usize = if pre_type == "llama3" || pre_type == "llama-bpe" {
        3
    } else {
        1
    };
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        // 1. (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(clen) = match_contraction(&chars, i) {
            out.push(chars[i..i + clen].iter().collect());
            i += clen;
            continue;
        }

        let c = chars[i];
        let is_nl = c == '\n' || c == '\r';

        // 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if c.is_alphabetic() {
            let start = i;
            while i < n && chars[i].is_alphabetic() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }
        if !is_nl
            && !c.is_numeric()
            && i + 1 < n
            && chars[i + 1].is_alphabetic()
        {
            let start = i;
            i += 1;
            while i < n && chars[i].is_alphabetic() {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }

        // 3. \p{N} (Qwen2/3) or \p{N}{1,3} (Llama-3)
        if c.is_numeric() {
            let start = i;
            let mut cnt = 0;
            while i < n && chars[i].is_numeric() && cnt < max_digits {
                i += 1;
                cnt += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }

        // 4.  ?[^\s\p{L}\p{N}]+[\r\n]*
        let is_punct = |ch: char| !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric();
        if is_punct(c) || (c == ' ' && i + 1 < n && is_punct(chars[i + 1])) {
            let start = i;
            if c == ' ' {
                i += 1;
            }
            while i < n && is_punct(chars[i]) {
                i += 1;
            }
            while i < n && (chars[i] == '\r' || chars[i] == '\n') {
                i += 1;
            }
            out.push(chars[start..i].iter().collect());
            continue;
        }

        // 5. \s*[\r\n]+  /  6. \s+(?!\S)  /  7. \s+
        if c.is_whitespace() {
            let start = i;
            let mut j = i;
            let mut last_nl: Option<usize> = None;
            while j < n && chars[j].is_whitespace() {
                if chars[j] == '\r' || chars[j] == '\n' {
                    last_nl = Some(j);
                }
                j += 1;
            }
            if let Some(nl_idx) = last_nl {
                i = nl_idx + 1;
                out.push(chars[start..i].iter().collect());
            } else if j < n && j - start > 1 {
                // \s+(?!\S): leave the final whitespace char to attach to the following token
                i = j - 1;
                out.push(chars[start..i].iter().collect());
            } else {
                i = j;
                out.push(chars[start..i].iter().collect());
            }
            continue;
        }

        out.push(c.to_string());
        i += 1;
    }
    out
}

// ============================================================================
// Pure-Rust Jinja2 Chat Template Evaluator
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum JVal {
    None,
    Bool(bool),
    Int(i64),
    Str(String),
    List(Vec<JVal>),
    Map(HashMap<String, JVal>),
}

impl JVal {
    fn is_truthy(&self) -> bool {
        match self {
            JVal::None => false,
            JVal::Bool(b) => *b,
            JVal::Int(i) => *i != 0,
            JVal::Str(s) => !s.is_empty(),
            JVal::List(v) => !v.is_empty(),
            JVal::Map(m) => !m.is_empty(),
        }
    }

    fn as_display_string(&self) -> String {
        match self {
            JVal::None => String::new(),
            JVal::Bool(b) => if *b { "True".into() } else { "False".into() },
            JVal::Int(i) => i.to_string(),
            JVal::Str(s) => s.clone(),
            JVal::List(_) => "[...]".into(),
            JVal::Map(_) => "{...}".into(),
        }
    }
}

#[derive(Clone, Debug)]
enum TNode {
    Text(String),
    Expr(String),
    If {
        branches: Vec<(String, Vec<TNode>)>,
        else_body: Vec<TNode>,
    },
    For {
        var: String,
        iter_expr: String,
        body: Vec<TNode>,
    },
    Set {
        target: String,
        expr: String,
    },
}

#[derive(Clone, Debug)]
enum RawChunk {
    Text(String),
    Expr(String),
    Stmt(String),
}

fn lex_template_chunks(tmpl: &str) -> Result<Vec<RawChunk>, String> {
    let mut chunks: Vec<RawChunk> = Vec::new();
    let bytes = tmpl.as_bytes();
    let n = bytes.len();
    let mut i = 0usize;
    let mut strip_next_leading = false;

    while i < n {
        // Find next `{{`, `{%`, or `{#`
        let mut next_open = n;
        let mut j = i;
        while j + 1 < n {
            if bytes[j] == b'{' && matches!(bytes[j + 1], b'{' | b'%' | b'#') {
                next_open = j;
                break;
            }
            j += 1;
        }
        if next_open > i {
            let mut text = tmpl[i..next_open].to_string();
            if strip_next_leading {
                text = text.trim_start().to_string();
            }
            if !text.is_empty() {
                chunks.push(RawChunk::Text(text));
            }
        }
        if next_open == n {
            break;
        }
        let kind = bytes[next_open + 1];
        let close_pair = match kind {
            b'{' => "}}",
            b'%' => "%}",
            b'#' => "#}",
            _ => unreachable!(),
        };
        let body_start = next_open + 2;
        let Some(rel_end) = tmpl[body_start..].find(close_pair) else {
            return Err("unclosed Jinja2 tag in chat_template".to_string());
        };
        let body_end = body_start + rel_end;
        let mut inner = &tmpl[body_start..body_end];
        if inner.starts_with('-') {
            if let Some(RawChunk::Text(prev)) = chunks.last_mut() {
                *prev = prev.trim_end().to_string();
            }
            inner = &inner[1..];
        }
        strip_next_leading = false;
        if inner.ends_with('-') {
            strip_next_leading = true;
            inner = &inner[..inner.len() - 1];
        }
        let trimmed = inner.trim().to_string();
        match kind {
            b'{' => chunks.push(RawChunk::Expr(trimmed)),
            b'%' => chunks.push(RawChunk::Stmt(trimmed)),
            b'#' => {} // comment
            _ => unreachable!(),
        }
        i = body_end + 2;
    }
    Ok(chunks)
}

fn parse_nodes(chunks: &[RawChunk], idx: &mut usize, stop_tags: &[&str]) -> Result<(Vec<TNode>, Option<String>), String> {
    let mut nodes = Vec::new();
    while *idx < chunks.len() {
        match &chunks[*idx] {
            RawChunk::Text(t) => {
                nodes.push(TNode::Text(t.clone()));
                *idx += 1;
            }
            RawChunk::Expr(e) => {
                nodes.push(TNode::Expr(e.clone()));
                *idx += 1;
            }
            RawChunk::Stmt(s) => {
                let s = s.trim();
                for &stop in stop_tags {
                    if s == stop || s.starts_with(&format!("{stop} ")) {
                        let matched = s.to_string();
                        *idx += 1;
                        return Ok((nodes, Some(matched)));
                    }
                }
                if let Some(cond) = s.strip_prefix("if ") {
                    *idx += 1;
                    let mut branches = Vec::new();
                    let mut cur_cond = cond.trim().to_string();
                    let mut else_body = Vec::new();
                    loop {
                        let (body, stop) = parse_nodes(chunks, idx, &["elif", "else", "endif"])?;
                        branches.push((cur_cond, body));
                        match stop.as_deref() {
                            Some("endif") => break,
                            Some("else") => {
                                let (eb, estop) = parse_nodes(chunks, idx, &["endif"])?;
                                if estop.as_deref() != Some("endif") {
                                    return Err("missing {% endif %} in chat_template".to_string());
                                }
                                else_body = eb;
                                break;
                            }
                            Some(other) if other.starts_with("elif ") => {
                                cur_cond = other.strip_prefix("elif ").unwrap().trim().to_string();
                            }
                            _ => return Err("unclosed {% if %} in chat_template".to_string()),
                        }
                    }
                    nodes.push(TNode::If { branches, else_body });
                } else if let Some(rest) = s.strip_prefix("for ") {
                    *idx += 1;
                    let Some((var_part, iter_part)) = rest.split_once(" in ") else {
                        return Err(format!("bad Jinja2 for statement: '{s}'"));
                    };
                    let (body, stop) = parse_nodes(chunks, idx, &["endfor"])?;
                    if stop.as_deref() != Some("endfor") {
                        return Err("missing {% endfor %} in chat_template".to_string());
                    }
                    nodes.push(TNode::For {
                        var: var_part.trim().to_string(),
                        iter_expr: iter_part.trim().to_string(),
                        body,
                    });
                } else if let Some(rest) = s.strip_prefix("set ") {
                    *idx += 1;
                    let Some((lhs, rhs)) = rest.split_once('=') else {
                        return Err(format!("bad Jinja2 set statement: '{s}'"));
                    };
                    nodes.push(TNode::Set {
                        target: lhs.trim().to_string(),
                        expr: rhs.trim().to_string(),
                    });
                } else {
                    return Err(format!("unsupported Jinja2 statement '{{% {s} %}}'"));
                }
            }
        }
    }
    Ok((nodes, None))
}

#[derive(Clone, Debug, PartialEq)]
enum ExprTok {
    Ident(String),
    Str(String),
    Int(i64),
    LParen,
    RParen,
    LBracket,
    RBracket,
    Dot,
    Comma,
    Colon,
    Pipe,
    Plus,
    Minus,
    Star,
    Percent,
    Tilde,
    Eq,
    EqEq,
    NotEq,
    Lt,
    Le,
    Gt,
    Ge,
}

fn lex_expr(s: &str) -> Result<Vec<ExprTok>, String> {
    let mut out = Vec::new();
    let chars: Vec<char> = s.chars().collect();
    let n = chars.len();
    let mut i = 0;
    while i < n {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        if c == '\'' || c == '"' {
            let quote = c;
            i += 1;
            let mut buf = String::new();
            while i < n && chars[i] != quote {
                if chars[i] == '\\' && i + 1 < n {
                    i += 1;
                    match chars[i] {
                        'n' => buf.push('\n'),
                        'r' => buf.push('\r'),
                        't' => buf.push('\t'),
                        '\\' => buf.push('\\'),
                        '\'' => buf.push('\''),
                        '"' => buf.push('"'),
                        other => buf.push(other),
                    }
                } else {
                    buf.push(chars[i]);
                }
                i += 1;
            }
            if i >= n {
                return Err("unterminated string literal in Jinja2 expression".to_string());
            }
            i += 1;
            out.push(ExprTok::Str(buf));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            while i < n && chars[i].is_ascii_digit() {
                i += 1;
            }
            let num: i64 = chars[start..i]
                .iter()
                .collect::<String>()
                .parse()
                .map_err(|_| "bad integer literal in Jinja2 expression".to_string())?;
            out.push(ExprTok::Int(num));
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            while i < n && (chars[i].is_ascii_alphanumeric() || chars[i] == '_') {
                i += 1;
            }
            out.push(ExprTok::Ident(chars[start..i].iter().collect()));
            continue;
        }
        let next = chars.get(i + 1).copied();
        match (c, next) {
            ('=', Some('=')) => { out.push(ExprTok::EqEq); i += 2; }
            ('!', Some('=')) => { out.push(ExprTok::NotEq); i += 2; }
            ('<', Some('=')) => { out.push(ExprTok::Le); i += 2; }
            ('>', Some('=')) => { out.push(ExprTok::Ge); i += 2; }
            ('=', _) => { out.push(ExprTok::Eq); i += 1; }
            ('<', _) => { out.push(ExprTok::Lt); i += 1; }
            ('>', _) => { out.push(ExprTok::Gt); i += 1; }
            ('(', _) => { out.push(ExprTok::LParen); i += 1; }
            (')', _) => { out.push(ExprTok::RParen); i += 1; }
            ('[', _) => { out.push(ExprTok::LBracket); i += 1; }
            (']', _) => { out.push(ExprTok::RBracket); i += 1; }
            ('.', _) => { out.push(ExprTok::Dot); i += 1; }
            (',', _) => { out.push(ExprTok::Comma); i += 1; }
            (':', _) => { out.push(ExprTok::Colon); i += 1; }
            ('|', _) => { out.push(ExprTok::Pipe); i += 1; }
            ('+', _) => { out.push(ExprTok::Plus); i += 1; }
            ('-', _) => { out.push(ExprTok::Minus); i += 1; }
            ('*', _) => { out.push(ExprTok::Star); i += 1; }
            ('%', _) => { out.push(ExprTok::Percent); i += 1; }
            ('~', _) => { out.push(ExprTok::Tilde); i += 1; }
            _ => return Err(format!("unexpected char '{c}' in Jinja2 expression '{s}'")),
        }
    }
    Ok(out)
}

struct ExprEval<'a> {
    toks: Vec<ExprTok>,
    pos: usize,
    env: &'a HashMap<String, JVal>,
}

impl<'a> ExprEval<'a> {
    fn peek(&self) -> Option<&ExprTok> {
        self.toks.get(self.pos)
    }

    fn eat_ident(&mut self, kw: &str) -> bool {
        if matches!(self.peek(), Some(ExprTok::Ident(s)) if s == kw) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn eval_ternary(&mut self) -> Result<JVal, String> {
        let val = self.eval_or()?;
        if self.eat_ident("if") {
            let cond = self.eval_or()?;
            if self.eat_ident("else") {
                let alt = self.eval_ternary()?;
                return Ok(if cond.is_truthy() { val } else { alt });
            }
            return Ok(if cond.is_truthy() { val } else { JVal::None });
        }
        Ok(val)
    }

    fn eval_or(&mut self) -> Result<JVal, String> {
        let mut lhs = self.eval_and()?;
        while self.eat_ident("or") {
            let rhs = self.eval_and()?;
            lhs = JVal::Bool(lhs.is_truthy() || rhs.is_truthy());
        }
        Ok(lhs)
    }

    fn eval_and(&mut self) -> Result<JVal, String> {
        let mut lhs = self.eval_not()?;
        while self.eat_ident("and") {
            let rhs = self.eval_not()?;
            lhs = JVal::Bool(lhs.is_truthy() && rhs.is_truthy());
        }
        Ok(lhs)
    }

    fn eval_not(&mut self) -> Result<JVal, String> {
        if self.eat_ident("not") {
            let v = self.eval_not()?;
            return Ok(JVal::Bool(!v.is_truthy()));
        }
        self.eval_cmp()
    }

    fn eval_cmp(&mut self) -> Result<JVal, String> {
        let mut lhs = self.eval_add()?;
        loop {
            if self.eat_ident("is") {
                let negated = self.eat_ident("not");
                let test_name = match self.peek().cloned() {
                    Some(ExprTok::Ident(s)) => {
                        self.pos += 1;
                        s
                    }
                    _ => return Err("expected test name after 'is'".to_string()),
                };
                let res = match test_name.as_str() {
                    "defined" => !matches!(lhs, JVal::None),
                    "undefined" | "none" => matches!(lhs, JVal::None),
                    "string" => matches!(lhs, JVal::Str(_)),
                    "mapping" => matches!(lhs, JVal::Map(_)),
                    "iterable" => matches!(lhs, JVal::List(_) | JVal::Str(_) | JVal::Map(_)),
                    other => return Err(format!("unsupported Jinja2 test 'is {other}'")),
                };
                lhs = JVal::Bool(if negated { !res } else { res });
                continue;
            }
            if self.eat_ident("in") {
                let rhs = self.eval_add()?;
                lhs = JVal::Bool(jval_contains(&rhs, &lhs));
                continue;
            }
            if matches!(self.peek(), Some(ExprTok::Ident(s)) if s == "not")
                && matches!(self.toks.get(self.pos + 1), Some(ExprTok::Ident(s)) if s == "in")
            {
                self.pos += 2;
                let rhs = self.eval_add()?;
                lhs = JVal::Bool(!jval_contains(&rhs, &lhs));
                continue;
            }
            let op = match self.peek() {
                Some(ExprTok::EqEq) => 0,
                Some(ExprTok::NotEq) => 1,
                Some(ExprTok::Lt) => 2,
                Some(ExprTok::Le) => 3,
                Some(ExprTok::Gt) => 4,
                Some(ExprTok::Ge) => 5,
                _ => break,
            };
            self.pos += 1;
            let rhs = self.eval_add()?;
            let b = match op {
                0 => lhs == rhs,
                1 => lhs != rhs,
                2 => jval_cmp_i64(&lhs, &rhs)? < 0,
                3 => jval_cmp_i64(&lhs, &rhs)? <= 0,
                4 => jval_cmp_i64(&lhs, &rhs)? > 0,
                5 => jval_cmp_i64(&lhs, &rhs)? >= 0,
                _ => unreachable!(),
            };
            lhs = JVal::Bool(b);
        }
        Ok(lhs)
    }

    fn eval_add(&mut self) -> Result<JVal, String> {
        let mut lhs = self.eval_mul()?;
        loop {
            match self.peek() {
                Some(ExprTok::Plus) => {
                    self.pos += 1;
                    let rhs = self.eval_mul()?;
                    lhs = match (lhs, rhs) {
                        (JVal::Int(a), JVal::Int(b)) => JVal::Int(a + b),
                        (a, b) => JVal::Str(format!("{}{}", a.as_display_string(), b.as_display_string())),
                    };
                }
                Some(ExprTok::Tilde) => {
                    self.pos += 1;
                    let rhs = self.eval_mul()?;
                    lhs = JVal::Str(format!("{}{}", lhs.as_display_string(), rhs.as_display_string()));
                }
                Some(ExprTok::Minus) => {
                    self.pos += 1;
                    let rhs = self.eval_mul()?;
                    match (lhs, rhs) {
                        (JVal::Int(a), JVal::Int(b)) => lhs = JVal::Int(a - b),
                        _ => return Err("'-' requires integer operands".to_string()),
                    }
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn eval_mul(&mut self) -> Result<JVal, String> {
        let mut lhs = self.eval_unary()?;
        loop {
            match self.peek() {
                Some(ExprTok::Star) => {
                    self.pos += 1;
                    let rhs = self.eval_unary()?;
                    match (lhs, rhs) {
                        (JVal::Int(a), JVal::Int(b)) => lhs = JVal::Int(a * b),
                        _ => return Err("'*' requires integer operands".to_string()),
                    }
                }
                Some(ExprTok::Percent) => {
                    self.pos += 1;
                    let rhs = self.eval_unary()?;
                    match (lhs, rhs) {
                        (JVal::Int(a), JVal::Int(b)) if b != 0 => lhs = JVal::Int(a.rem_euclid(b)),
                        _ => return Err("'%' requires non-zero integer operands".to_string()),
                    }
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn eval_unary(&mut self) -> Result<JVal, String> {
        if matches!(self.peek(), Some(ExprTok::Minus)) {
            self.pos += 1;
            let v = self.eval_unary()?;
            return match v {
                JVal::Int(i) => Ok(JVal::Int(-i)),
                _ => Err("unary '-' requires integer".to_string()),
            };
        }
        self.eval_postfix()
    }

    fn eval_postfix(&mut self) -> Result<JVal, String> {
        let mut val = self.eval_primary()?;
        loop {
            match self.peek() {
                Some(ExprTok::Dot) => {
                    self.pos += 1;
                    let attr = match self.peek().cloned() {
                        Some(ExprTok::Ident(s)) => {
                            self.pos += 1;
                            s
                        }
                        _ => return Err("expected attribute name after '.'".to_string()),
                    };
                    if matches!(self.peek(), Some(ExprTok::LParen)) {
                        let args = self.parse_call_args()?;
                        val = apply_method(&val, &attr, &args)?;
                    } else {
                        val = match &val {
                            JVal::Map(m) => m.get(&attr).cloned().unwrap_or(JVal::None),
                            _ => JVal::None,
                        };
                    }
                }
                Some(ExprTok::LBracket) => {
                    self.pos += 1;
                    // Support slice `a[start:end]` or subscript `a[key]`
                    let start_opt = if matches!(self.peek(), Some(ExprTok::Colon)) {
                        None
                    } else {
                        Some(self.eval_ternary()?)
                    };
                    if matches!(self.peek(), Some(ExprTok::Colon)) {
                        self.pos += 1;
                        let end_opt = if matches!(self.peek(), Some(ExprTok::RBracket)) {
                            None
                        } else {
                            Some(self.eval_ternary()?)
                        };
                        if !matches!(self.peek(), Some(ExprTok::RBracket)) {
                            return Err("expected ']' after slice".to_string());
                        }
                        self.pos += 1;
                        val = apply_slice(&val, start_opt, end_opt)?;
                    } else {
                        if !matches!(self.peek(), Some(ExprTok::RBracket)) {
                            return Err("expected ']' after subscript".to_string());
                        }
                        self.pos += 1;
                        let key = start_opt.unwrap_or(JVal::None);
                        val = apply_subscript(&val, &key)?;
                    }
                }
                Some(ExprTok::Pipe) => {
                    self.pos += 1;
                    let fname = match self.peek().cloned() {
                        Some(ExprTok::Ident(s)) => {
                            self.pos += 1;
                            s
                        }
                        _ => return Err("expected filter name after '|'".to_string()),
                    };
                    let _args = if matches!(self.peek(), Some(ExprTok::LParen)) {
                        self.parse_call_args()?
                    } else {
                        Vec::new()
                    };
                    val = match fname.as_str() {
                        "trim" => JVal::Str(val.as_display_string().trim().to_string()),
                        "lower" => JVal::Str(val.as_display_string().to_lowercase()),
                        "upper" => JVal::Str(val.as_display_string().to_uppercase()),
                        "string" => JVal::Str(val.as_display_string()),
                        "length" => match &val {
                            JVal::Str(s) => JVal::Int(s.chars().count() as i64),
                            JVal::List(v) => JVal::Int(v.len() as i64),
                            JVal::Map(m) => JVal::Int(m.len() as i64),
                            _ => JVal::Int(0),
                        },
                        other => return Err(format!("unsupported Jinja2 filter '| {other}'")),
                    };
                }
                _ => break,
            }
        }
        Ok(val)
    }

    fn parse_call_args(&mut self) -> Result<Vec<(Option<String>, JVal)>, String> {
        if !matches!(self.peek(), Some(ExprTok::LParen)) {
            return Err("expected '('".to_string());
        }
        self.pos += 1;
        let mut args = Vec::new();
        while !matches!(self.peek(), Some(ExprTok::RParen) | None) {
            if matches!(self.peek(), Some(ExprTok::Ident(_)))
                && matches!(self.toks.get(self.pos + 1), Some(ExprTok::Eq))
            {
                let name = match self.toks[self.pos].clone() {
                    ExprTok::Ident(s) => s,
                    _ => unreachable!(),
                };
                self.pos += 2;
                let v = self.eval_ternary()?;
                args.push((Some(name), v));
            } else {
                let v = self.eval_ternary()?;
                args.push((None, v));
            }
            if matches!(self.peek(), Some(ExprTok::Comma)) {
                self.pos += 1;
            } else {
                break;
            }
        }
        if !matches!(self.peek(), Some(ExprTok::RParen)) {
            return Err("expected ')' in call".to_string());
        }
        self.pos += 1;
        Ok(args)
    }

    fn eval_primary(&mut self) -> Result<JVal, String> {
        match self.peek().cloned() {
            Some(ExprTok::Str(s)) => {
                self.pos += 1;
                Ok(JVal::Str(s))
            }
            Some(ExprTok::Int(i)) => {
                self.pos += 1;
                Ok(JVal::Int(i))
            }
            Some(ExprTok::LParen) => {
                self.pos += 1;
                let v = self.eval_ternary()?;
                if !matches!(self.peek(), Some(ExprTok::RParen)) {
                    return Err("expected ')'".to_string());
                }
                self.pos += 1;
                Ok(v)
            }
            Some(ExprTok::LBracket) => {
                self.pos += 1;
                let mut items = Vec::new();
                while !matches!(self.peek(), Some(ExprTok::RBracket) | None) {
                    items.push(self.eval_ternary()?);
                    if matches!(self.peek(), Some(ExprTok::Comma)) {
                        self.pos += 1;
                    } else {
                        break;
                    }
                }
                if !matches!(self.peek(), Some(ExprTok::RBracket)) {
                    return Err("expected ']'".to_string());
                }
                self.pos += 1;
                Ok(JVal::List(items))
            }
            Some(ExprTok::Ident(name)) => {
                self.pos += 1;
                if matches!(self.peek(), Some(ExprTok::LParen)) {
                    let args = self.parse_call_args()?;
                    return match name.as_str() {
                        "namespace" => {
                            let mut map = HashMap::new();
                            for (k_opt, v) in args {
                                if let Some(k) = k_opt {
                                    map.insert(k, v);
                                }
                            }
                            Ok(JVal::Map(map))
                        }
                        "raise_exception" => {
                            let msg = args
                                .first()
                                .map(|(_, v)| v.as_display_string())
                                .unwrap_or_else(|| "chat_template exception".to_string());
                            Err(msg)
                        }
                        other => Err(format!("unsupported Jinja2 function '{other}()'")),
                    };
                }
                match name.as_str() {
                    "true" | "True" => Ok(JVal::Bool(true)),
                    "false" | "False" => Ok(JVal::Bool(false)),
                    "none" | "None" => Ok(JVal::None),
                    _ => Ok(self.env.get(&name).cloned().unwrap_or(JVal::None)),
                }
            }
            other => Err(format!("unexpected token {other:?} in Jinja2 expression")),
        }
    }
}

fn jval_contains(container: &JVal, item: &JVal) -> bool {
    match container {
        JVal::List(v) => v.iter().any(|x| x == item),
        JVal::Str(s) => s.contains(&item.as_display_string()),
        JVal::Map(m) => m.contains_key(&item.as_display_string()),
        _ => false,
    }
}

fn jval_cmp_i64(a: &JVal, b: &JVal) -> Result<i64, String> {
    match (a, b) {
        (JVal::Int(x), JVal::Int(y)) => Ok(x - y),
        _ => Err("comparison requires integer operands".to_string()),
    }
}

fn apply_subscript(val: &JVal, key: &JVal) -> Result<JVal, String> {
    match (val, key) {
        (JVal::Map(m), JVal::Str(k)) => Ok(m.get(k).cloned().unwrap_or(JVal::None)),
        (JVal::List(v), JVal::Int(idx)) => {
            let i = if *idx < 0 { v.len() as i64 + *idx } else { *idx };
            if i >= 0 && (i as usize) < v.len() {
                Ok(v[i as usize].clone())
            } else {
                Ok(JVal::None)
            }
        }
        _ => Ok(JVal::None),
    }
}

fn apply_slice(val: &JVal, start: Option<JVal>, end: Option<JVal>) -> Result<JVal, String> {
    let norm = |opt: Option<JVal>, len: usize, default: usize| -> usize {
        match opt {
            Some(JVal::Int(i)) => {
                let adj = if i < 0 { len as i64 + i } else { i };
                adj.clamp(0, len as i64) as usize
            }
            _ => default,
        }
    };
    match val {
        JVal::List(v) => {
            let s = norm(start, v.len(), 0);
            let e = norm(end, v.len(), v.len());
            if s <= e {
                Ok(JVal::List(v[s..e].to_vec()))
            } else {
                Ok(JVal::List(Vec::new()))
            }
        }
        JVal::Str(st) => {
            let chars: Vec<char> = st.chars().collect();
            let s = norm(start, chars.len(), 0);
            let e = norm(end, chars.len(), chars.len());
            if s <= e {
                Ok(JVal::Str(chars[s..e].iter().collect()))
            } else {
                Ok(JVal::Str(String::new()))
            }
        }
        _ => Ok(JVal::None),
    }
}

fn apply_method(val: &JVal, method: &str, args: &[(Option<String>, JVal)]) -> Result<JVal, String> {
    match (val, method) {
        (JVal::Str(s), "strip") => Ok(JVal::Str(s.trim().to_string())),
        (JVal::Str(s), "lstrip") => Ok(JVal::Str(s.trim_start().to_string())),
        (JVal::Str(s), "rstrip") => Ok(JVal::Str(s.trim_end().to_string())),
        (JVal::Str(s), "lower") => Ok(JVal::Str(s.to_lowercase())),
        (JVal::Str(s), "upper") => Ok(JVal::Str(s.to_uppercase())),
        (JVal::Str(s), "startswith") => {
            let pat = args.first().map(|(_, v)| v.as_display_string()).unwrap_or_default();
            Ok(JVal::Bool(s.starts_with(&pat)))
        }
        (JVal::Str(s), "endswith") => {
            let pat = args.first().map(|(_, v)| v.as_display_string()).unwrap_or_default();
            Ok(JVal::Bool(s.ends_with(&pat)))
        }
        (JVal::Str(s), "replace") => {
            let a = args.first().map(|(_, v)| v.as_display_string()).unwrap_or_default();
            let b = args.get(1).map(|(_, v)| v.as_display_string()).unwrap_or_default();
            Ok(JVal::Str(s.replace(&a, &b)))
        }
        (JVal::Map(m), "get") => {
            let k = args.first().map(|(_, v)| v.as_display_string()).unwrap_or_default();
            let def = args.get(1).map(|(_, v)| v.clone()).unwrap_or(JVal::None);
            Ok(m.get(&k).cloned().unwrap_or(def))
        }
        _ => Err(format!("unsupported Jinja2 method '.{method}()'")),
    }
}

fn eval_expr_str(expr: &str, env: &HashMap<String, JVal>) -> Result<JVal, String> {
    let toks = lex_expr(expr)?;
    let mut ev = ExprEval { toks, pos: 0, env };
    ev.eval_ternary()
}

fn render_nodes(nodes: &[TNode], env: &mut HashMap<String, JVal>, out: &mut String) -> Result<(), String> {
    for node in nodes {
        match node {
            TNode::Text(t) => out.push_str(t),
            TNode::Expr(e) => {
                let v = eval_expr_str(e, env)?;
                out.push_str(&v.as_display_string());
            }
            TNode::If { branches, else_body } => {
                let mut taken = false;
                for (cond, body) in branches {
                    if eval_expr_str(cond, env)?.is_truthy() {
                        render_nodes(body, env, out)?;
                        taken = true;
                        break;
                    }
                }
                if !taken {
                    render_nodes(else_body, env, out)?;
                }
            }
            TNode::For { var, iter_expr, body } => {
                let items = match eval_expr_str(iter_expr, env)? {
                    JVal::List(v) => v,
                    _ => Vec::new(),
                };
                let prev_var = env.get(var).cloned();
                let prev_loop = env.get("loop").cloned();
                let len = items.len();
                for (idx, item) in items.into_iter().enumerate() {
                    env.insert(var.clone(), item);
                    let mut loop_map = HashMap::new();
                    loop_map.insert("index0".to_string(), JVal::Int(idx as i64));
                    loop_map.insert("index".to_string(), JVal::Int((idx + 1) as i64));
                    loop_map.insert("first".to_string(), JVal::Bool(idx == 0));
                    loop_map.insert("last".to_string(), JVal::Bool(idx + 1 == len));
                    loop_map.insert("length".to_string(), JVal::Int(len as i64));
                    env.insert("loop".to_string(), JVal::Map(loop_map));
                    render_nodes(body, env, out)?;
                }
                match prev_var {
                    Some(v) => { env.insert(var.clone(), v); }
                    None => { env.remove(var); }
                }
                match prev_loop {
                    Some(v) => { env.insert("loop".to_string(), v); }
                    None => { env.remove("loop"); }
                }
            }
            TNode::Set { target, expr } => {
                let val = eval_expr_str(expr, env)?;
                if let Some((obj, field)) = target.split_once('.') {
                    if let Some(JVal::Map(m)) = env.get_mut(obj.trim()) {
                        m.insert(field.trim().to_string(), val);
                    }
                } else {
                    env.insert(target.clone(), val);
                }
            }
        }
    }
    Ok(())
}

/// Render a Jinja2 chat template string (from GGUF `tokenizer.chat_template` or HF `tokenizer_config.json`).
pub fn render_chat_template(
    template: &str,
    messages: &[(String, String)],
    bos_token: &str,
    eos_token: &str,
    add_generation_prompt: bool,
) -> Result<String, String> {
    let chunks = lex_template_chunks(template)?;
    let mut idx = 0usize;
    let (nodes, _) = parse_nodes(&chunks, &mut idx, &[])?;

    let mut env = HashMap::new();
    let msg_vals: Vec<JVal> = messages
        .iter()
        .map(|(role, content)| {
            let mut m = HashMap::new();
            m.insert("role".to_string(), JVal::Str(role.clone()));
            m.insert("content".to_string(), JVal::Str(content.clone()));
            JVal::Map(m)
        })
        .collect();
    env.insert("messages".to_string(), JVal::List(msg_vals));
    env.insert("bos_token".to_string(), JVal::Str(bos_token.to_string()));
    env.insert("eos_token".to_string(), JVal::Str(eos_token.to_string()));
    env.insert(
        "add_generation_prompt".to_string(),
        JVal::Bool(add_generation_prompt),
    );

    let mut out = String::new();
    render_nodes(&nodes, &mut env, &mut out)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verify_gpt2_pre_tokenizer() {
        assert_eq!(
            pretokenize_for_pre_type("it's  12345 (a_b)\n\nSo", "olmo"),
            vec!["it", "'s", " ", " 12345", " (", "a", "_", "b", ")", "\n", "\n", "So"]
        );
    }

    #[test]
    fn verify_bpe_special_tokens_and_contractions() {
        let json = r#"{
            "model": {
                "vocab": {
                    "h": 0, "i": 1, "'": 2, "s": 3, "t": 4, "r": 5, "e": 6,
                    "hi": 7, "'s": 8, "'re": 9, "Ġ": 10, "w": 11, "we": 12, "Ġwe": 13
                },
                "merges": [
                    "h i",
                    "' s",
                    "' r",
                    "'r e",
                    "w e",
                    "Ġ we"
                ]
            },
            "added_tokens": [
                {"id": 100, "content": "<|im_start|>"},
                {"id": 101, "content": "<|im_end|>"},
                {"id": 102, "content": "<think>"},
                {"id": 103, "content": "</think>"}
            ]
        }"#;
        let tok = BpeTokenizer::from_json_str(json).expect("parse synthetic bpe");
        // Verify pre-tokenizer splits English contractions cleanly
        let parts = pretokenize_for_pre_type("hi's we're it'll", "qwen2");
        assert_eq!(parts, vec!["hi", "'s", " we", "'re", " it", "'ll"]);

        // Verify Qwen3/Llama-3 snake_case & JSON pre-tokenization matches cl100k_base regex
        let tool_parts = pretokenize_for_pre_type(
            "{\"name\": \"get_reservation_details\", \"reservation_id\": \"EHGLP3\"}\n",
            "qwen2",
        );
        assert_eq!(
            tool_parts,
            vec![
                "{\"", "name", "\":", " \"", "get", "_reservation", "_details", "\",",
                " \"", "reservation", "_id", "\":", " \"", "EHGLP", "3", "\"}\n"
            ]
        );

        // Verify exact special-token splitting inside encode()
        let ids = tok.encode("<|im_start|>hi's<think> we're</think><|im_end|>");
        assert_eq!(ids, vec![100, 7, 8, 102, 13, 9, 103, 101]);
        assert_eq!(tok.decode(&ids), "<|im_start|>hi's<think> we're</think><|im_end|>");
    }
}

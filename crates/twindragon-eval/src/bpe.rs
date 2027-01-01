// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust GPT-2 byte-level BPE tokenizer reading HuggingFace `tokenizer.json`.

use crate::json::parse_json;
use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    merges: HashMap<(String, String), usize>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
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

impl BpeTokenizer {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let root = parse_json(&text)?;
        let model = root.get("model").ok_or("missing model in tokenizer.json")?;
        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_obj())
            .ok_or("missing model.vocab")?;

        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        let mut max_id = 0usize;
        for (tok, id_j) in vocab_obj {
            let id = id_j.as_usize().ok_or("bad vocab id")?;
            if id > max_id {
                max_id = id;
            }
            vocab.insert(tok.clone(), id as u32);
        }
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            id_to_token[id as usize] = tok.clone();
        }

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_arr())
            .ok_or("missing model.merges")?;
        let mut merges = HashMap::with_capacity(merges_arr.len());
        for (rank, entry) in merges_arr.iter().enumerate() {
            if let Some(pair) = entry.as_arr() {
                if pair.len() == 2 {
                    if let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str()) {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            } else if let Some(s) = entry.as_str() {
                if let Some((a, b)) = s.split_once(' ') {
                    merges.insert((a.to_string(), b.to_string()), rank);
                }
            }
        }

        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();
        Ok(Self {
            vocab,
            id_to_token,
            merges,
            byte_to_char,
            char_to_byte,
        })
    }

    /// Pre-tokenize text into GPT-2/Qwen-style chunks (attaching leading single space to words,
    /// splitting punctuation and numbers cleanly), then apply exact rank-ordered BPE merges.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let chunks = pretokenize(text);
        let mut ids = Vec::with_capacity(text.len() / 3);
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
        ids
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if let Some(tok) = self.id_to_token.get(id as usize) {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        bytes.push(b);
                    }
                }
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Clean GPT-2/Qwen-compatible pre-tokenizer: groups optional leading space + letters,
/// single digits, punctuation runs, and newlines.
fn pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if chars[i] == '\n' || chars[i] == '\r' {
            let mut s = String::new();
            while i < n && (chars[i] == '\n' || chars[i] == '\r') {
                s.push(chars[i]);
                i += 1;
            }
            out.push(s);
            continue;
        }
        // Attach single leading space to following word/punctuation chunk
        let mut s = String::new();
        if chars[i] == ' ' && i + 1 < n && chars[i + 1] != ' ' && chars[i + 1] != '\n' {
            s.push(' ');
            i += 1;
        }
        if chars[i].is_alphabetic() {
            while i < n && chars[i].is_alphabetic() {
                s.push(chars[i]);
                i += 1;
            }
        } else if chars[i].is_ascii_digit() {
            // Qwen/Llama-3 split digits individually
            s.push(chars[i]);
            i += 1;
        } else if chars[i] == ' ' {
            while i < n && chars[i] == ' ' {
                s.push(' ');
                i += 1;
            }
        } else {
            s.push(chars[i]);
            i += 1;
            while i < n
                && !chars[i].is_alphanumeric()
                && chars[i] != ' '
                && chars[i] != '\n'
                && chars[i] != '\r'
            {
                s.push(chars[i]);
                i += 1;
            }
        }
        out.push(s);
    }
    out
}

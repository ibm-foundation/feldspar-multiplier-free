// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Zero-Dependency OpenAI-Compatible HTTP/1.1 + SSE Inference Server (`twindragon-runtime serve`).
//!
//! Runs the **real** Twindragon inference engine (Apple Silicon Metal GPU or CPU NEON/AMX/AVX2/AVX-512)
//! behind standard OpenAI REST endpoints:
//!   - `GET  /health`
//!   - `GET  /v1/models`
//!   - `POST /v1/chat/completions` (streaming SSE & non-streaming, auto chat template, stop seqs, logprobs)
//!   - `POST /v1/completions`      (string or token-ID prompts, streaming SSE, `echo` + `logprobs` for `lm-eval`)
//!
//! Compatible with the official OpenAI Python/JS SDKs, `curl`, OpenWebUI, and EleutherAI `lm-eval`
//! (`--model local-completions --model_args base_url=http://127.0.0.1:8080/v1/completions,...`).

use crate::bpe::BpeTokenizer;
use crate::engine::{BatchScratch, BatchSlotItem, DecodeScratch, KvCache, KvPrecision, ModelConfig, RuntimeModel};
use crate::json::{extract_top_level_array_python_json, parse_json, Json};
use crate::metal_rt::MetalKvMode;
use crate::sampler::{Sampler, SamplerConfig};
use crate::GpuRuntime;
use std::collections::{HashMap, VecDeque};
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

static REQ_COUNTER: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReasoningParser {
    Auto,
    Qwen3,
    None,
}

impl ReasoningParser {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "qwen3" | "think" | "deepseek" => Ok(Self::Qwen3),
            "none" | "off" | "disabled" => Ok(Self::None),
            other => Err(format!(
                "unknown --reasoning-parser '{other}' (expected auto|qwen3|none)"
            )),
        }
    }
}

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub model_id: String,
    pub max_seq: usize,
    pub kv_prec: KvPrecision,
    /// GPU KV cache mode (`F16` lossless default, or opt-in rotated `RhtI8` / `RhtQ4`).
    pub gpu_kv_mode: MetalKvMode,
    pub threads: usize,
    pub use_gpu: bool,
    pub api_key: Option<String>,
    pub default_max_tokens: usize,
    /// Optional explicit activation quantizer ceiling (`63` = A7, `127` = A8).
    /// When `None`, GPU defaults to 127 (A8) and CPU uses the checkpoint's qmax.
    pub act_qmax: Option<i32>,
    /// `<think>...</think>` reasoning extraction mode (`Auto` detects `<think>` tokens).
    pub reasoning_parser: ReasoningParser,
    /// Opt-in dynamic Top-P MoE routing threshold (`1.0` = disabled/lossless).
    pub moe_top_p: f32,
    /// Minimum experts retained when `moe_top_p < 1.0`.
    pub moe_min_k: usize,
    /// Opt-in lossless n-gram prompt/history speculative decoding on GPU greedy decode.
    pub spec_ngram: bool,
    /// Opt-in lossless self-speculative MoE draft top-k (`0` = disabled).
    pub spec_draft_k: usize,
    /// Draft lookahead length for GPU speculative decoding.
    pub spec_len: usize,
    /// Opt-in MoE expert union cap during batched speculative verify (`0` = lossless full union).
    pub moe_spec_budget: usize,
    /// Maximum concurrent active KV cache slots in the continuous batching scheduler (default 32).
    pub max_batch_slots: usize,
    /// Hard total KV cache memory budget in MiB (`0` = auto / governed by `max_batch_slots`).
    pub kv_budget_mb: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            host: "127.0.0.1".to_string(),
            port: 8080,
            model_id: "twindragon".to_string(),
            max_seq: 4096,
            kv_prec: KvPrecision::F16,
            gpu_kv_mode: MetalKvMode::F16,
            threads: 4,
            use_gpu: false,
            api_key: None,
            default_max_tokens: 256,
            act_qmax: None,
            reasoning_parser: ReasoningParser::Auto,
            moe_top_p: 1.0,
            moe_min_k: 2,
            spec_ngram: false,
            spec_draft_k: 0,
            spec_len: 4,
            moe_spec_budget: 0,
            max_batch_slots: 32,
            kv_budget_mb: 0,
        }
    }
}

fn estimate_gpu_slot_kv_bytes(cfg: &ModelConfig, max_seq: usize, mode: MetalKvMode) -> usize {
    let mut total = 0usize;
    for l in 0..cfg.num_hidden_layers {
        let n_kv = cfg.layer_num_kv_heads(l);
        let hd = cfg.layer_head_dim(l);
        let kv_dim = n_kv * hd;
        let layer_bytes = match mode {
            MetalKvMode::F16 => max_seq.saturating_mul(kv_dim).saturating_mul(4),
            MetalKvMode::RhtI8 => max_seq
                .saturating_mul(kv_dim)
                .saturating_mul(2)
                .saturating_add(max_seq.saturating_mul(n_kv).saturating_mul(4)),
            MetalKvMode::RhtQ4 => max_seq
                .saturating_mul(kv_dim)
                .saturating_add(max_seq.saturating_mul(n_kv).saturating_mul(4)),
        };
        total = total.saturating_add(layer_bytes);
    }
    total
}

fn compute_effective_batch_slots(
    max_batch_slots: usize,
    kv_budget_mb: usize,
    per_slot_kv_bytes: usize,
    is_gpu: bool,
) -> usize {
    let mut slots = max_batch_slots.max(1);
    if is_gpu {
        slots = slots.min(32);
    }
    if kv_budget_mb > 0 && per_slot_kv_bytes > 0 {
        let budget_bytes = kv_budget_mb.saturating_mul(1024 * 1024);
        let by_mem = (budget_bytes / per_slot_kv_bytes).max(1);
        slots = slots.min(by_mem);
    }
    slots
}

/// Read-only / atomic server metadata served lock-free on `/health` and `/v1/models`
/// even while the scheduler is busy generating tokens across concurrent slots.
pub struct ServerMeta {
    pub model_id: String,
    pub backend_name: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub max_seq: usize,
    pub kv_cap: AtomicUsize,
    pub max_batch_slots: usize,
    pub kv_budget_mb: usize,
    pub kv_slot_bytes: usize,
    pub active_slots: AtomicUsize,
    pub queued_requests: AtomicUsize,
    pub act_qmax: i32,
    pub body_bpw: f64,
    pub body_mb: f64,
    pub kv_label: String,
    pub created_unix: u64,
    pub reasoning_parser: &'static str,
    pub api_key: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ChatTemplate {
    ChatMl,
    Llama3,
    Plain,
}

pub enum TokenizerKind {
    Bpe(BpeTokenizer),
    /// Byte-level fallback tokenizer used only in synthetic unit tests (no tokenizer.json needed).
    Synthetic { vocab_size: usize },
}

impl TokenizerKind {
    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            TokenizerKind::Bpe(t) => t.encode(text),
            TokenizerKind::Synthetic { vocab_size } => {
                let v = (*vocab_size).max(4) as u32;
                let mut out: Vec<u32> = text.bytes().map(|b| ((b as u32) % (v - 2)) + 2).collect();
                if out.is_empty() {
                    out.push(2);
                }
                out
            }
        }
    }

    fn decode(&self, ids: &[u32]) -> String {
        match self {
            TokenizerKind::Bpe(t) => t.decode(ids),
            TokenizerKind::Synthetic { .. } => {
                let mut s = String::new();
                for &id in ids {
                    let ch = (b'a' + (id % 26) as u8) as char;
                    s.push(ch);
                }
                s
            }
        }
    }

    fn decode_token(&self, id: u32) -> String {
        self.decode(&[id])
    }

    fn special_token_id(&self, name: &str) -> Option<u32> {
        match self {
            TokenizerKind::Bpe(t) => t.special_token_id(name),
            TokenizerKind::Synthetic { .. } => None,
        }
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        match self {
            TokenizerKind::Bpe(t) => t.eos_token_ids(),
            TokenizerKind::Synthetic { .. } => vec![0],
        }
    }

    fn detect_chat_template(&self) -> ChatTemplate {
        if self.special_token_id("<|im_start|>").is_some()
            && self.special_token_id("<|im_end|>").is_some()
        {
            ChatTemplate::ChatMl
        } else if self.special_token_id("<|start_header_id|>").is_some()
            && self.special_token_id("<|eot_id|>").is_some()
        {
            ChatTemplate::Llama3
        } else {
            ChatTemplate::Plain
        }
    }

    fn format_chat_messages(&self, messages: &[(String, String)], tmpl: ChatTemplate) -> Vec<u32> {
        if let TokenizerKind::Bpe(t) = self {
            if t.chat_template().is_some() {
                return t.format_chat_tokens(messages, true);
            }
        }
        let mut toks = Vec::new();
        match tmpl {
            ChatTemplate::ChatMl => {
                let im_start = self.special_token_id("<|im_start|>").unwrap();
                let im_end = self.special_token_id("<|im_end|>").unwrap();
                let nl = self.encode("\n");
                for (idx, (role, content)) in messages.iter().enumerate() {
                    if role == "tool" {
                        let prev_is_tool = idx > 0 && messages[idx - 1].0 == "tool";
                        let next_is_tool = idx + 1 < messages.len() && messages[idx + 1].0 == "tool";
                        if !prev_is_tool {
                            toks.push(im_start);
                            toks.extend(self.encode("user"));
                        }
                        toks.extend(self.encode("\n<tool_response>\n"));
                        toks.extend(self.encode(content));
                        toks.extend(self.encode("\n</tool_response>"));
                        if !next_is_tool {
                            toks.push(im_end);
                            toks.extend_from_slice(&nl);
                        }
                    } else {
                        toks.push(im_start);
                        toks.extend(self.encode(role));
                        toks.extend_from_slice(&nl);
                        toks.extend(self.encode(content));
                        toks.push(im_end);
                        toks.extend_from_slice(&nl);
                    }
                }
                toks.push(im_start);
                toks.extend(self.encode("assistant"));
                toks.extend_from_slice(&nl);
            }
            ChatTemplate::Llama3 => {
                if let Some(bos) = self.special_token_id("<|begin_of_text|>") {
                    toks.push(bos);
                }
                let sh = self.special_token_id("<|start_header_id|>").unwrap();
                let eh = self.special_token_id("<|end_header_id|>").unwrap();
                let eot = self.special_token_id("<|eot_id|>").unwrap();
                let nl2 = self.encode("\n\n");
                for (role, content) in messages {
                    let mapped_role = if role == "tool" { "ipython" } else { role.as_str() };
                    toks.push(sh);
                    toks.extend(self.encode(mapped_role));
                    toks.push(eh);
                    toks.extend_from_slice(&nl2);
                    toks.extend(self.encode(content));
                    toks.push(eot);
                }
                toks.push(sh);
                toks.extend(self.encode("assistant"));
                toks.push(eh);
                toks.extend_from_slice(&nl2);
            }
            ChatTemplate::Plain => {
                let mut text = String::new();
                for (role, content) in messages {
                    let label = match role.as_str() {
                        "system" => "System",
                        "assistant" => "Assistant",
                        "tool" => "Tool",
                        _ => "User",
                    };
                    text.push_str(label);
                    text.push_str(": ");
                    text.push_str(content);
                    text.push('\n');
                }
                text.push_str("Assistant:");
                toks.extend(self.encode(&text));
            }
        }
        toks
    }
}

enum Backend {
    Cpu {
        model: RuntimeModel,
        kv_pool: Vec<Option<KvCache>>,
        kv_prec: KvPrecision,
        sc: DecodeScratch,
        batch_sc: BatchScratch,
        threads: usize,
    },
    Gpu {
        gpu: GpuRuntime,
        logits: Vec<f32>,
    },
}

pub struct InferenceEngine {
    backend: Backend,
    tokenizer: Arc<TokenizerKind>,
    chat_template: ChatTemplate,
    eos_ids: Vec<u32>,
    pub model_id: String,
    pub backend_name: String,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub max_seq: usize,
    pub max_batch_slots: usize,
    pub kv_budget_mb: usize,
    pub kv_slot_bytes: usize,
    pub body_bpw: f64,
    pub body_mb: f64,
    pub kv_label: String,
    pub kv_cap: usize,
    pub act_qmax: i32,
    pub parse_think: bool,
    pub created_unix: u64,
    pub default_max_tokens: usize,
    // GPU optimization knobs
    moe_top_p: f32,
    moe_min_k: usize,
    spec_ngram: bool,
    spec_draft_k: usize,
    spec_len: usize,
}

impl InferenceEngine {
    /// Construct an OpenAI-compatible serving engine directly from a layerwise-streamed GPU
    /// checkpoint (`GpuRuntime::from_checkpoint_streaming`), keeping peak unified/host RAM at ~1×.
    pub fn from_gpu_loaded(
        loaded: crate::LoadedGpuCheckpoint,
        mut tokenizer: TokenizerKind,
        cfg: &ServerConfig,
    ) -> Result<Self, String> {
        if let (TokenizerKind::Bpe(t), Some(tmpl)) = (&mut tokenizer, loaded.chat_template.as_ref()) {
            if t.chat_template().is_none() {
                t.set_chat_template(Some(tmpl.clone()));
            }
        }
        let num_layers = loaded.cfg.num_hidden_layers;
        let hidden_size = loaded.cfg.hidden_size;
        let vocab_size = loaded.cfg.vocab_size;
        let body_bpw = loaded.body_bpw;
        let body_mb = loaded.body_bytes as f64 / (1024.0 * 1024.0);
        let chat_template = tokenizer.detect_chat_template();
        let eos_ids = tokenizer.eos_token_ids();
        let parse_think = match cfg.reasoning_parser {
            ReasoningParser::Qwen3 => true,
            ReasoningParser::None => false,
            ReasoningParser::Auto => {
                tokenizer.special_token_id("<think>").is_some()
                    && tokenizer.special_token_id("</think>").is_some()
            }
        };
        let act_qmax = cfg
            .act_qmax
            .map(|q| q.clamp(15, 127))
            .or_else(|| loaded.cfg.activation_qmax.map(|q| q as i32))
            .unwrap_or(127);
        let gpu = loaded.gpu;
        gpu.set_act_qmax(act_qmax as f32);
        gpu.set_shared_prefix(0);
        let actual_kv_mode = gpu.set_kv_mode(cfg.gpu_kv_mode);
        if cfg.moe_top_p < 1.0 {
            gpu.set_moe_routing(cfg.moe_top_p, cfg.moe_min_k, 0);
        }
        if cfg.moe_spec_budget > 0 {
            gpu.set_moe_spec_config(cfg.moe_spec_budget, 8);
        }
        let kv_slot_bytes = estimate_gpu_slot_kv_bytes(&loaded.cfg, cfg.max_seq, actual_kv_mode);
        let max_batch_slots = compute_effective_batch_slots(
            cfg.max_batch_slots,
            cfg.kv_budget_mb,
            kv_slot_bytes,
            true,
        );
        let kv_cap = gpu.kv_capacity();
        let backend_name = gpu.backend_name().to_string();
        let kv_label = actual_kv_mode.label().to_string();
        eprintln!(
            "Streamed .{} checkpoint layer-by-layer to {} in {:.2}s ({:.1} MB body, {:.2} bpw, 1x RAM, act_qmax={}, kv={} {}/{}, slots={}, kv_budget_mb={}, moe_top_p={:.2}, spec_ngram={}, spec_draft_k={})",
            loaded.format.extension(),
            gpu.label(),
            loaded.load_s,
            body_mb,
            body_bpw,
            act_qmax,
            kv_label,
            kv_cap,
            cfg.max_seq,
            max_batch_slots,
            cfg.kv_budget_mb,
            cfg.moe_top_p,
            cfg.spec_ngram,
            cfg.spec_draft_k
        );
        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        Ok(Self {
            backend: Backend::Gpu {
                gpu,
                logits: vec![0.0f32; vocab_size],
            },
            tokenizer: Arc::new(tokenizer),
            chat_template,
            eos_ids,
            model_id: cfg.model_id.clone(),
            backend_name,
            num_layers,
            hidden_size,
            vocab_size,
            max_seq: cfg.max_seq,
            max_batch_slots,
            kv_budget_mb: cfg.kv_budget_mb,
            kv_slot_bytes,
            body_bpw,
            body_mb,
            kv_label,
            kv_cap,
            act_qmax,
            parse_think,
            created_unix,
            default_max_tokens: cfg.default_max_tokens,
            moe_top_p: cfg.moe_top_p,
            moe_min_k: cfg.moe_min_k,
            spec_ngram: cfg.spec_ngram,
            spec_draft_k: cfg.spec_draft_k,
            spec_len: cfg.spec_len,
        })
    }

    pub fn new(
        mut model: RuntimeModel,
        tokenizer: TokenizerKind,
        cfg: &ServerConfig,
    ) -> Result<Self, String> {
        let num_layers = model.cfg.num_hidden_layers;
        let hidden_size = model.cfg.hidden_size;
        let vocab_size = model.cfg.vocab_size;
        let body_bpw = model.body_bpw();
        let body_mb = model.body_bytes() as f64 / (1024.0 * 1024.0);
        let chat_template = tokenizer.detect_chat_template();
        let eos_ids = tokenizer.eos_token_ids();
        let parse_think = match cfg.reasoning_parser {
            ReasoningParser::Qwen3 => true,
            ReasoningParser::None => false,
            ReasoningParser::Auto => {
                tokenizer.special_token_id("<think>").is_some()
                    && tokenizer.special_token_id("</think>").is_some()
            }
        };
        let act_qmax = if let Some(q) = cfg.act_qmax {
            let clamped = q.clamp(15, 127);
            model.set_act_qmax(clamped);
            clamped
        } else {
            model.effective_act_qmax()
        };

        let (backend, backend_name, kv_cap, kv_label, max_batch_slots, kv_slot_bytes) = if cfg.use_gpu {
            let t0 = Instant::now();
            let model_cfg = model.cfg.clone();
            let gpu = GpuRuntime::from_model_owned(model)?;
            gpu.set_act_qmax(act_qmax as f32);
            gpu.set_shared_prefix(0);
            let actual_kv_mode = gpu.set_kv_mode(cfg.gpu_kv_mode);
            if cfg.moe_top_p < 1.0 {
                gpu.set_moe_routing(cfg.moe_top_p, cfg.moe_min_k, 0);
            }
            if cfg.moe_spec_budget > 0 {
                gpu.set_moe_spec_config(cfg.moe_spec_budget, 8);
            }
            let slot_bytes = estimate_gpu_slot_kv_bytes(&model_cfg, cfg.max_seq, actual_kv_mode);
            let eff_slots = compute_effective_batch_slots(
                cfg.max_batch_slots,
                cfg.kv_budget_mb,
                slot_bytes,
                true,
            );
            let initial_kv_cap = gpu.kv_capacity();
            let bname = gpu.backend_name().to_string();
            let kv_lbl = actual_kv_mode.label().to_string();
            eprintln!(
                "Uploaded model to {} in {:.2}s (1x RAM streaming, act_qmax={}, kv={} {}/{}, slots={}, kv_budget_mb={}, moe_top_p={:.2}, spec_ngram={}, spec_draft_k={})",
                gpu.label(),
                t0.elapsed().as_secs_f64(),
                act_qmax,
                kv_lbl,
                initial_kv_cap,
                cfg.max_seq,
                eff_slots,
                cfg.kv_budget_mb,
                cfg.moe_top_p,
                cfg.spec_ngram,
                cfg.spec_draft_k,
            );
            (
                Backend::Gpu {
                    gpu,
                    logits: vec![0.0f32; vocab_size],
                },
                bname,
                initial_kv_cap,
                kv_lbl,
                eff_slots,
                slot_bytes,
            )
        } else {
            let slot_bytes = KvCache::estimated_byte_size(&model.cfg, cfg.max_seq, cfg.kv_prec);
            let eff_slots = compute_effective_batch_slots(
                cfg.max_batch_slots,
                cfg.kv_budget_mb,
                slot_bytes,
                false,
            );
            let mut kv_pool: Vec<Option<KvCache>> = Vec::with_capacity(eff_slots);
            for _ in 0..eff_slots {
                kv_pool.push(None);
            }
            let sc = DecodeScratch::new(&model.cfg, cfg.max_seq);
            let batch_sc = BatchScratch::new();
            (
                Backend::Cpu {
                    model,
                    kv_pool,
                    kv_prec: cfg.kv_prec,
                    sc,
                    batch_sc,
                    threads: cfg.threads,
                },
                format!("cpu-{}t", cfg.threads),
                cfg.max_seq,
                format!("{:?}", cfg.kv_prec),
                eff_slots,
                slot_bytes,
            )
        };

        let created_unix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);

        Ok(Self {
            backend,
            tokenizer: Arc::new(tokenizer),
            chat_template,
            eos_ids,
            model_id: cfg.model_id.clone(),
            backend_name,
            num_layers,
            hidden_size,
            vocab_size,
            max_seq: cfg.max_seq,
            max_batch_slots,
            kv_budget_mb: cfg.kv_budget_mb,
            kv_slot_bytes,
            body_bpw,
            body_mb,
            kv_label,
            kv_cap,
            act_qmax,
            parse_think,
            created_unix,
            default_max_tokens: cfg.default_max_tokens,
            moe_top_p: cfg.moe_top_p,
            moe_min_k: cfg.moe_min_k,
            spec_ngram: cfg.spec_ngram,
            spec_draft_k: cfg.spec_draft_k,
            spec_len: cfg.spec_len.max(1),
        })
    }

    pub fn current_kv_cap(&self) -> usize {
        match &self.backend {
            Backend::Gpu { gpu, .. } => gpu.kv_capacity(),
            Backend::Cpu { .. } => self.max_seq,
        }
    }

    fn is_gpu(&self) -> bool {
        matches!(self.backend, Backend::Gpu { .. })
    }

    pub fn meta(&self, api_key: Option<String>) -> ServerMeta {
        ServerMeta {
            model_id: self.model_id.clone(),
            backend_name: self.backend_name.clone(),
            num_layers: self.num_layers,
            hidden_size: self.hidden_size,
            vocab_size: self.vocab_size,
            max_seq: self.max_seq,
            kv_cap: AtomicUsize::new(self.current_kv_cap()),
            max_batch_slots: self.max_batch_slots,
            kv_budget_mb: self.kv_budget_mb,
            kv_slot_bytes: self.kv_slot_bytes,
            active_slots: AtomicUsize::new(0),
            queued_requests: AtomicUsize::new(0),
            act_qmax: self.act_qmax,
            body_bpw: self.body_bpw,
            body_mb: self.body_mb,
            kv_label: self.kv_label.clone(),
            created_unix: self.created_unix,
            reasoning_parser: if self.parse_think { "qwen3" } else { "none" },
            api_key,
        }
    }

    fn ensure_cpu_slot_reset(&mut self, slot: usize) {
        if let Backend::Cpu {
            model,
            kv_pool,
            kv_prec,
            ..
        } = &mut self.backend
        {
            if kv_pool[slot].is_none() {
                kv_pool[slot] = Some(KvCache::new(&model.cfg, self.max_seq, *kv_prec));
            }
            if let Some(kv) = kv_pool[slot].as_mut() {
                kv.reset();
            }
        }
    }

    /// Evaluate exact per-token log-probabilities for every token in `prompt_tokens`
    /// on GPU slot 0 (`token_logprobs[0] = None`, `token_logprobs[i] = log P(tok[i] | tok[..i])`).
    fn score_prompt_logprobs_gpu(
        &mut self,
        tokens: &[u32],
        top_k_logprobs: usize,
    ) -> Result<(Vec<Option<f64>>, Vec<Option<Vec<(String, f64)>>>, f64), String> {
        if tokens.is_empty() {
            return Err("prompt must contain at least 1 token".to_string());
        }
        if tokens.len() >= self.max_seq {
            return Err(format!(
                "prompt length {} exceeds server max_seq {}",
                tokens.len(),
                self.max_seq
            ));
        }

        let t0 = Instant::now();
        let mut token_lps: Vec<Option<f64>> = Vec::with_capacity(tokens.len());
        let mut top_lps: Vec<Option<Vec<(String, f64)>>> = Vec::with_capacity(tokens.len());
        token_lps.push(None);
        top_lps.push(None);

        let tok_ref = Arc::clone(&self.tokenizer);
        for pos in 0..tokens.len() {
            let tok = tokens[pos];
            if let Backend::Gpu { gpu, logits } = &mut self.backend {
                gpu.step_token(tok, pos, true, logits);
                if pos + 1 < tokens.len() {
                    let next_tok = tokens[pos + 1];
                    let (lp, top) = compute_token_logprob(logits, next_tok, top_k_logprobs, &tok_ref);
                    token_lps.push(Some(lp));
                    top_lps.push(if top_k_logprobs > 0 { Some(top) } else { None });
                }
            }
        }

        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok((token_lps, top_lps, elapsed_ms))
    }
}

fn compute_token_logprob(
    logits: &[f32],
    chosen: u32,
    top_k: usize,
    tok: &TokenizerKind,
) -> (f64, Vec<(String, f64)>) {
    let mut mx = f32::NEG_INFINITY;
    for &v in logits {
        if v > mx {
            mx = v;
        }
    }
    let mut sum_exp = 0.0f64;
    for &v in logits {
        sum_exp += ((v - mx) as f64).exp();
    }
    let lse = mx as f64 + sum_exp.ln();
    let chosen_lp = logits
        .get(chosen as usize)
        .map(|&v| v as f64 - lse)
        .unwrap_or(-100.0);

    let mut top = Vec::new();
    if top_k > 0 {
        let k = top_k.min(logits.len()).min(20);
        let mut pairs: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        if k < pairs.len() {
            pairs.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            pairs.truncate(k);
        }
        pairs.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
        for (id, v) in pairs {
            top.push((tok.decode_token(id as u32), v as f64 - lse));
        }
    }
    (chosen_lp, top)
}

#[derive(Clone, Debug)]
struct GenParams {
    max_tokens: usize,
    sampler: SamplerConfig,
    stop: Vec<String>,
    stream: bool,
    include_usage: bool,
    echo: bool,
    logprobs_k: usize,
    want_chat_logprobs: bool,
    n: usize,
}

#[derive(Clone, Debug)]
struct TokenLogprobInfo {
    token_text: String,
    logprob: f64,
    top: Vec<(String, f64)>,
}

struct GenOutcome {
    text: String,
    completion_tokens: usize,
    finish_reason: &'static str,
    cached_prompt_tokens: usize,
    prefill_ms: f64,
    decode_ms: f64,
    gen_logprobs: Vec<TokenLogprobInfo>,
    echo_token_texts: Vec<String>,
    echo_token_lps: Vec<Option<f64>>,
    echo_top_lps: Vec<Option<Vec<(String, f64)>>>,
}

// =============================================================================
// Continuous Batching Scheduler + Per-Request KV Cache Slot Pool
// =============================================================================

enum StreamEvent {
    Delta {
        text: String,
        logprob: Option<TokenLogprobInfo>,
    },
    Finished(GenOutcome),
    Error(String),
}

struct ScheduledRequest {
    prompt_tokens: Vec<u32>,
    params: GenParams,
    tx: mpsc::Sender<StreamEvent>,
}

struct SchedulerQueueInner {
    pending: VecDeque<ScheduledRequest>,
    shutdown: bool,
}

struct SchedulerQueue {
    mu: Mutex<SchedulerQueueInner>,
    cvar: Condvar,
}

impl SchedulerQueue {
    fn new() -> Self {
        Self {
            mu: Mutex::new(SchedulerQueueInner {
                pending: VecDeque::new(),
                shutdown: false,
            }),
            cvar: Condvar::new(),
        }
    }

    fn shutdown(&self) {
        if let Ok(mut guard) = self.mu.lock() {
            guard.shutdown = true;
            self.cvar.notify_all();
        }
    }
}

/// Lock-free frontend state shared across all HTTP worker threads.
/// No global mutex is ever held across generation; workers enqueue requests
/// onto the continuous-batching scheduler and receive streamed tokens over `mpsc`.
pub struct ServerState {
    pub meta: Arc<ServerMeta>,
    tokenizer: Arc<TokenizerKind>,
    chat_template: ChatTemplate,
    default_max_tokens: usize,
    parse_think: bool,
    queue: Arc<SchedulerQueue>,
}

impl ServerState {
    fn submit(&self, prompt_tokens: Vec<u32>, params: GenParams) -> mpsc::Receiver<StreamEvent> {
        let (tx, rx) = mpsc::channel();
        if let Ok(mut guard) = self.queue.mu.lock() {
            guard.pending.push_back(ScheduledRequest {
                prompt_tokens,
                params,
                tx,
            });
            self.meta
                .queued_requests
                .store(guard.pending.len(), Ordering::Relaxed);
            self.queue.cvar.notify_one();
        }
        rx
    }
}

/// Owns the dedicated continuous-batching scheduler thread and shuts it down cleanly on drop.
pub struct BatchScheduler {
    state: Arc<ServerState>,
    thread: Option<JoinHandle<()>>,
}

impl BatchScheduler {
    pub fn start(engine: InferenceEngine, api_key: Option<String>) -> Self {
        let meta = Arc::new(engine.meta(api_key));
        let tokenizer = Arc::clone(&engine.tokenizer);
        let chat_template = engine.chat_template;
        let default_max_tokens = engine.default_max_tokens;
        let parse_think = engine.parse_think;
        let queue = Arc::new(SchedulerQueue::new());

        let state = Arc::new(ServerState {
            meta: Arc::clone(&meta),
            tokenizer,
            chat_template,
            default_max_tokens,
            parse_think,
            queue: Arc::clone(&queue),
        });

        let thread = std::thread::spawn(move || {
            run_scheduler_loop(engine, meta, queue);
        });

        Self {
            state,
            thread: Some(thread),
        }
    }

    pub fn state(&self) -> Arc<ServerState> {
        Arc::clone(&self.state)
    }

    pub fn shutdown(&mut self) {
        self.state.queue.shutdown();
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for BatchScheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Live HTTP/1.1 + SSE inference server handle backed by a continuous-batching scheduler.
/// Useful for embedding in tests or callers that want clean programmatic shutdown.
pub struct RunningServer {
    addr: SocketAddr,
    shutdown_flag: Arc<AtomicBool>,
    scheduler: Option<BatchScheduler>,
    accept_thread: Option<JoinHandle<()>>,
}

impl RunningServer {
    pub fn spawn(engine: InferenceEngine, cfg: &ServerConfig) -> Result<Self, String> {
        let bind_addr = format!("{}:{}", cfg.host, cfg.port);
        let listener = TcpListener::bind(&bind_addr)
            .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("failed to query local addr: {e}"))?;

        let scheduler = BatchScheduler::start(engine, cfg.api_key.clone());
        let state = scheduler.state();
        let shutdown_flag = Arc::new(AtomicBool::new(false));
        let stop_accept = Arc::clone(&shutdown_flag);

        let accept_thread = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop_accept.load(Ordering::Relaxed) {
                    break;
                }
                match conn {
                    Ok(stream) => {
                        if stop_accept.load(Ordering::Relaxed) {
                            break;
                        }
                        let st = Arc::clone(&state);
                        std::thread::spawn(move || handle_connection(stream, st));
                    }
                    Err(e) => {
                        if stop_accept.load(Ordering::Relaxed) {
                            break;
                        }
                        eprintln!("[serve] accept error: {e}");
                    }
                }
            }
        });

        Ok(Self {
            addr,
            shutdown_flag,
            scheduler: Some(scheduler),
            accept_thread: Some(accept_thread),
        })
    }

    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    pub fn meta(&self) -> Arc<ServerMeta> {
        Arc::clone(&self.scheduler.as_ref().unwrap().state.meta)
    }

    pub fn shutdown(&mut self) {
        self.shutdown_flag.store(true, Ordering::SeqCst);
        // Unblock `listener.incoming()` cleanly with a short loopback connect.
        let _ = TcpStream::connect_timeout(&self.addr, Duration::from_millis(50));
        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(mut sched) = self.scheduler.take() {
            sched.shutdown();
        }
    }
}

impl Drop for RunningServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct ActiveRequest {
    slot: usize,
    params: GenParams,
    sampler: Sampler,
    history: Vec<u32>,
    gen_ids: Vec<u32>,
    gen_logprobs: Vec<TokenLogprobInfo>,
    echo_token_texts: Vec<String>,
    echo_token_lps: Vec<Option<f64>>,
    echo_top_lps: Vec<Option<Vec<(String, f64)>>>,
    emitted_bytes: usize,
    max_stop_bytes: usize,
    max_possible: usize,
    pending_tok: u32,
    next_pos: usize,
    prefill_ms: f64,
    decode_start: Instant,
    gpu_greedy_fast: bool,
    tx: mpsc::Sender<StreamEvent>,
}

impl ActiveRequest {
    fn need_logprobs(&self) -> bool {
        self.params.logprobs_k > 0 || self.params.want_chat_logprobs
    }

    fn finish_with(&self, text: String, finish_reason: &'static str) {
        let _ = self.tx.send(StreamEvent::Finished(GenOutcome {
            text,
            completion_tokens: self.gen_ids.len(),
            finish_reason,
            cached_prompt_tokens: 0,
            prefill_ms: self.prefill_ms,
            decode_ms: self.decode_start.elapsed().as_secs_f64() * 1000.0,
            gen_logprobs: self.gen_logprobs.clone(),
            echo_token_texts: self.echo_token_texts.clone(),
            echo_token_lps: self.echo_token_lps.clone(),
            echo_top_lps: self.echo_top_lps.clone(),
        }));
    }

    /// Accept one newly sampled token, streaming any newly safe UTF-8 delta immediately.
    /// Returns `true` if this request has finished (or its client disconnected) and its slot
    /// should be released immediately.
    fn accept_token(
        &mut self,
        tok: u32,
        lp_opt: Option<TokenLogprobInfo>,
        tokenizer: &TokenizerKind,
        eos_ids: &[u32],
    ) -> bool {
        if eos_ids.contains(&tok) {
            let final_text = tokenizer.decode(&self.gen_ids);
            if self.params.stream && final_text.len() > self.emitted_bytes {
                let _ = self.tx.send(StreamEvent::Delta {
                    text: final_text[self.emitted_bytes..].to_string(),
                    logprob: None,
                });
            }
            self.finish_with(final_text, "stop");
            return true;
        }

        self.gen_ids.push(tok);
        self.history.push(tok);
        if let Some(info) = lp_opt {
            self.gen_logprobs.push(info);
        }

        let full_text = tokenizer.decode(&self.gen_ids);

        // Check stop strings immediately so no extra tokens are decoded after a stop match.
        let mut hit_stop_at: Option<usize> = None;
        for st in &self.params.stop {
            if !st.is_empty() {
                if let Some(idx) = full_text.find(st.as_str()) {
                    hit_stop_at = Some(match hit_stop_at {
                        Some(prev) => prev.min(idx),
                        None => idx,
                    });
                }
            }
        }
        if let Some(stop_idx) = hit_stop_at {
            if self.params.stream && stop_idx > self.emitted_bytes {
                let _ = self.tx.send(StreamEvent::Delta {
                    text: full_text[self.emitted_bytes..stop_idx].to_string(),
                    logprob: self.gen_logprobs.last().cloned(),
                });
                self.emitted_bytes = stop_idx;
            }
            self.finish_with(full_text[..stop_idx].to_string(), "stop");
            return true;
        }

        // Stream newly safe UTF-8 delta immediately (holding back stop-sequence suffix if needed).
        if self.params.stream && !full_text.ends_with('\u{FFFD}') {
            let safe_end = if self.max_stop_bytes > 0 {
                let mut target = full_text.len().saturating_sub(self.max_stop_bytes);
                while target > self.emitted_bytes && !full_text.is_char_boundary(target) {
                    target -= 1;
                }
                target
            } else {
                full_text.len()
            };
            if safe_end > self.emitted_bytes {
                if self
                    .tx
                    .send(StreamEvent::Delta {
                        text: full_text[self.emitted_bytes..safe_end].to_string(),
                        logprob: self.gen_logprobs.last().cloned(),
                    })
                    .is_err()
                {
                    // Client disconnected: cancel slot immediately.
                    return true;
                }
                self.emitted_bytes = safe_end;
            }
        }

        if self.gen_ids.len() >= self.max_possible {
            if self.params.stream && full_text.len() > self.emitted_bytes {
                let _ = self.tx.send(StreamEvent::Delta {
                    text: full_text[self.emitted_bytes..].to_string(),
                    logprob: None,
                });
            }
            self.finish_with(full_text, "length");
            return true;
        }

        false
    }
}

fn req_is_gpu_greedy_fast(params: &GenParams) -> bool {
    let need_lp = params.logprobs_k > 0 || params.want_chat_logprobs;
    params.sampler.temperature <= 1e-6
        && !params.sampler.has_penalties()
        && !need_lp
        && !(params.echo && params.logprobs_k > 0)
}

fn drain_admittable_requests(
    queue: &SchedulerQueue,
    meta: &ServerMeta,
    free_slots: &mut Vec<usize>,
    is_gpu: bool,
    block_if_empty: bool,
) -> Option<Vec<(usize, ScheduledRequest)>> {
    let mut guard = queue.mu.lock().ok()?;
    if block_if_empty {
        while guard.pending.is_empty() && !guard.shutdown {
            guard = queue.cvar.wait(guard).ok()?;
        }
        if guard.shutdown && guard.pending.is_empty() {
            return None;
        }
    }

    let mut admitted: Vec<(usize, ScheduledRequest)> = Vec::new();
    if !is_gpu {
        while !free_slots.is_empty() {
            let Some(req) = guard.pending.pop_front() else {
                break;
            };
            let slot = free_slots.remove(0);
            admitted.push((slot, req));
        }
    } else {
        // On GPU, logits-requiring requests (non-greedy / logprobs / echo+logprobs) use slot 0,
        // while greedy requests can use any slot 0..max_batch_slots in `step_batch_greedy`.
        let any_waiting_needs_slot0 = guard
            .pending
            .iter()
            .any(|r| !req_is_gpu_greedy_fast(&r.params));
        let mut idx = 0usize;
        while idx < guard.pending.len() && !free_slots.is_empty() {
            let needs_slot0 = !req_is_gpu_greedy_fast(&guard.pending[idx].params);
            if needs_slot0 {
                if let Some(pos0) = free_slots.iter().position(|&s| s == 0) {
                    let slot = free_slots.remove(pos0);
                    let req = guard.pending.remove(idx).unwrap();
                    admitted.push((slot, req));
                } else {
                    idx += 1;
                }
            } else {
                // Prefer slots >= 1 so slot 0 stays available for logits-requiring requests.
                let slot_pos = free_slots
                    .iter()
                    .position(|&s| s > 0)
                    .or_else(|| {
                        if !any_waiting_needs_slot0 {
                            free_slots.iter().position(|&s| s == 0)
                        } else {
                            None
                        }
                    });
                if let Some(sp) = slot_pos {
                    let slot = free_slots.remove(sp);
                    let req = guard.pending.remove(idx).unwrap();
                    admitted.push((slot, req));
                } else {
                    idx += 1;
                }
            }
        }
    }

    meta.queued_requests
        .store(guard.pending.len(), Ordering::Relaxed);
    Some(admitted)
}

fn release_slot(free_slots: &mut Vec<usize>, slot: usize) {
    // Keep free_slots sorted ascending for deterministic slot assignment and easy slot-0 lookup.
    match free_slots.binary_search(&slot) {
        Ok(_) => {}
        Err(pos) => free_slots.insert(pos, slot),
    }
}

/// Core continuous-batching scheduler loop running on a dedicated engine thread.
/// Admits queued requests between individual decoding steps, packs newly admitted
/// prompts into a single batched prefill pass, and advances all active slots together
/// in one batched decode pass per tick.
fn run_scheduler_loop(
    mut engine: InferenceEngine,
    meta: Arc<ServerMeta>,
    queue: Arc<SchedulerQueue>,
) {
    let max_slots = engine.max_batch_slots;
    let is_gpu = engine.is_gpu();
    let tokenizer = Arc::clone(&engine.tokenizer);
    let eos_ids = engine.eos_ids.clone();

    let mut free_slots: Vec<usize> = (0..max_slots).collect();
    let mut active: Vec<ActiveRequest> = Vec::with_capacity(max_slots);

    loop {
        // 1. Admit newly arrived requests between every single decode step!
        let block_now = active.is_empty();
        let Some(admitted) =
            drain_admittable_requests(&queue, &meta, &mut free_slots, is_gpu, block_now)
        else {
            break;
        };

        // 2. Prefill all newly admitted requests in ONE packed batched prefill pass!
        if !admitted.is_empty() {
            prefill_admitted_batch(
                &mut engine,
                admitted,
                &tokenizer,
                &eos_ids,
                &mut active,
                &mut free_slots,
            );
            meta.kv_cap
                .store(engine.current_kv_cap(), Ordering::Relaxed);
            meta.active_slots.store(active.len(), Ordering::Relaxed);
        }

        if active.is_empty() {
            continue;
        }

        // 3. Advance ALL active slots by ONE token in a single batched decode step!
        step_active_batch(
            &mut engine,
            &tokenizer,
            &eos_ids,
            &mut active,
            &mut free_slots,
        );
        meta.kv_cap
            .store(engine.current_kv_cap(), Ordering::Relaxed);
        meta.active_slots.store(active.len(), Ordering::Relaxed);
    }

    // Drain any remaining queued requests on shutdown.
    if let Ok(mut guard) = queue.mu.lock() {
        while let Some(req) = guard.pending.pop_front() {
            let _ = req
                .tx
                .send(StreamEvent::Error("server shutting down".to_string()));
        }
        meta.queued_requests.store(0, Ordering::Relaxed);
    }
    meta.active_slots.store(0, Ordering::Relaxed);
}

fn prefill_admitted_batch(
    engine: &mut InferenceEngine,
    admitted: Vec<(usize, ScheduledRequest)>,
    tokenizer: &TokenizerKind,
    eos_ids: &[u32],
    active: &mut Vec<ActiveRequest>,
    free_slots: &mut Vec<usize>,
) {
    // Validate prompts first; reject bad requests immediately and return their slots.
    let mut valid: Vec<(usize, ScheduledRequest)> = Vec::with_capacity(admitted.len());
    for (slot, req) in admitted {
        if req.prompt_tokens.is_empty() {
            let _ = req
                .tx
                .send(StreamEvent::Error("prompt must contain at least 1 token".to_string()));
            release_slot(free_slots, slot);
            continue;
        }
        if req.prompt_tokens.len() >= engine.max_seq {
            let _ = req.tx.send(StreamEvent::Error(format!(
                "prompt length {} exceeds server max_seq {}",
                req.prompt_tokens.len(),
                engine.max_seq
            )));
            release_slot(free_slots, slot);
            continue;
        }
        valid.push((slot, req));
    }
    if valid.is_empty() {
        return;
    }

    if !engine.is_gpu() {
        // CPU path: pack ALL newly admitted prompts (including echo+logprobs prompts!) into ONE
        // `forward_batch_slots` pass so weights are read once across all admitted prompts!
        let mut items: Vec<BatchSlotItem> = Vec::new();
        // Track `(logit_start, logit_count, score_echo)` for each admitted request.
        let mut logit_spans: Vec<(usize, usize, bool)> = Vec::with_capacity(valid.len());
        let mut total_want = 0usize;

        for (slot, req) in &valid {
            engine.ensure_cpu_slot_reset(*slot);
            let score_echo = req.params.echo && req.params.logprobs_k > 0;
            let n_tok = req.prompt_tokens.len();
            let span_start = total_want;
            for (pos, &tok) in req.prompt_tokens.iter().enumerate() {
                let want = score_echo || (pos + 1 == n_tok);
                if want {
                    total_want += 1;
                }
                items.push(BatchSlotItem {
                    token_id: tok,
                    slot: *slot,
                    pos,
                    want_logits: want,
                });
            }
            logit_spans.push((span_start, total_want - span_start, score_echo));
        }

        let t0 = Instant::now();
        if let Backend::Cpu {
            model,
            kv_pool,
            sc,
            batch_sc,
            threads,
            ..
        } = &mut engine.backend
        {
            let written = model.forward_batch_slots(&items, kv_pool, batch_sc, sc, *threads);
            debug_assert_eq!(written, total_want);
        }
        let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

        for ((slot, req), (span_start, span_len, score_echo)) in
            valid.into_iter().zip(logit_spans.into_iter())
        {
            let echo_token_texts = if req.params.echo {
                req.prompt_tokens
                    .iter()
                    .map(|&id| tokenizer.decode_token(id))
                    .collect()
            } else {
                Vec::new()
            };

            let mut echo_token_lps = Vec::new();
            let mut echo_top_lps = Vec::new();
            if score_echo {
                echo_token_lps.reserve(req.prompt_tokens.len());
                echo_top_lps.reserve(req.prompt_tokens.len());
                echo_token_lps.push(None);
                echo_top_lps.push(None);
                if let Backend::Cpu { batch_sc, .. } = &engine.backend {
                    for pos in 0..req.prompt_tokens.len().saturating_sub(1) {
                        let next_tok = req.prompt_tokens[pos + 1];
                        let (lp, top) = compute_token_logprob(
                            &batch_sc.logits_out[span_start + pos],
                            next_tok,
                            req.params.logprobs_k,
                            tokenizer,
                        );
                        echo_token_lps.push(Some(lp));
                        echo_top_lps.push(if req.params.logprobs_k > 0 {
                            Some(top)
                        } else {
                            None
                        });
                    }
                }
            }

            let max_possible = engine
                .max_seq
                .saturating_sub(req.prompt_tokens.len() + 1)
                .min(req.params.max_tokens);
            if max_possible == 0 {
                let _ = req.tx.send(StreamEvent::Finished(GenOutcome {
                    text: String::new(),
                    completion_tokens: 0,
                    finish_reason: "length",
                    cached_prompt_tokens: 0,
                    prefill_ms,
                    decode_ms: 0.0,
                    gen_logprobs: Vec::new(),
                    echo_token_texts,
                    echo_token_lps,
                    echo_top_lps,
                }));
                release_slot(free_slots, slot);
                continue;
            }

            let last_logit_idx = span_start + span_len - 1;
            let need_lp = req.params.logprobs_k > 0 || req.params.want_chat_logprobs;
            let mut sampler = Sampler::new(req.params.sampler.clone());
            let (first_tok, first_lp) = if let Backend::Cpu { batch_sc, .. } = &mut engine.backend {
                if need_lp {
                    let mut logits_copy = batch_sc.logits_out[last_logit_idx].clone();
                    let chosen = sampler.sample(&mut logits_copy, &req.prompt_tokens);
                    let lp_info = if !eos_ids.contains(&chosen) {
                        let (lp, top) = compute_token_logprob(
                            &batch_sc.logits_out[last_logit_idx],
                            chosen,
                            req.params.logprobs_k,
                            tokenizer,
                        );
                        Some(TokenLogprobInfo {
                            token_text: tokenizer.decode_token(chosen),
                            logprob: lp,
                            top,
                        })
                    } else {
                        None
                    };
                    (chosen, lp_info)
                } else {
                    let chosen = sampler.sample(
                        &mut batch_sc.logits_out[last_logit_idx],
                        &req.prompt_tokens,
                    );
                    (chosen, None)
                }
            } else {
                unreachable!()
            };

            let max_stop_bytes = req.params.stop.iter().map(|s| s.len()).max().unwrap_or(0);
            let prompt_len = req.prompt_tokens.len();
            let mut act = ActiveRequest {
                slot,
                params: req.params,
                sampler,
                history: req.prompt_tokens,
                gen_ids: Vec::with_capacity(max_possible),
                gen_logprobs: Vec::new(),
                echo_token_texts,
                echo_token_lps,
                echo_top_lps,
                emitted_bytes: 0,
                max_stop_bytes,
                max_possible,
                pending_tok: first_tok,
                next_pos: prompt_len,
                prefill_ms,
                decode_start: Instant::now(),
                gpu_greedy_fast: false,
                tx: req.tx,
            };

            if act.accept_token(first_tok, first_lp, tokenizer, eos_ids) {
                release_slot(free_slots, slot);
            } else {
                active.push(act);
            }
        }
    } else {
        // GPU path (CUDA / Metal): prefill each admitted request into its isolated slot `slot * max_seq`.
        let slot_stride = engine.max_seq;
        for (slot, req) in valid {
            let gpu_greedy = req_is_gpu_greedy_fast(&req.params);
            let echo_token_texts = if req.params.echo {
                req.prompt_tokens
                    .iter()
                    .map(|&id| tokenizer.decode_token(id))
                    .collect()
            } else {
                Vec::new()
            };
            let max_possible = engine
                .max_seq
                .saturating_sub(req.prompt_tokens.len() + 1)
                .min(req.params.max_tokens);

            if gpu_greedy {
                let t0 = Instant::now();
                let first_tok = if let Backend::Gpu { gpu, .. } = &engine.backend {
                    let (tok, _gpu_ms, _wall_s) =
                        gpu.prefill_slot_greedy(slot, slot_stride, &req.prompt_tokens, 0);
                    tok
                } else {
                    unreachable!()
                };
                let prefill_ms = t0.elapsed().as_secs_f64() * 1000.0;

                if max_possible == 0 {
                    let _ = req.tx.send(StreamEvent::Finished(GenOutcome {
                        text: String::new(),
                        completion_tokens: 0,
                        finish_reason: "length",
                        cached_prompt_tokens: 0,
                        prefill_ms,
                        decode_ms: 0.0,
                        gen_logprobs: Vec::new(),
                        echo_token_texts,
                        echo_token_lps: Vec::new(),
                        echo_top_lps: Vec::new(),
                    }));
                    release_slot(free_slots, slot);
                    continue;
                }

                let max_stop_bytes = req.params.stop.iter().map(|s| s.len()).max().unwrap_or(0);
                let prompt_len = req.prompt_tokens.len();
                let sampler = Sampler::new(req.params.sampler.clone());
                let mut act = ActiveRequest {
                    slot,
                    params: req.params,
                    sampler,
                    history: req.prompt_tokens,
                    gen_ids: Vec::with_capacity(max_possible),
                    gen_logprobs: Vec::new(),
                    echo_token_texts,
                    echo_token_lps: Vec::new(),
                    echo_top_lps: Vec::new(),
                    emitted_bytes: 0,
                    max_stop_bytes,
                    max_possible,
                    pending_tok: first_tok,
                    next_pos: prompt_len,
                    prefill_ms,
                    decode_start: Instant::now(),
                    gpu_greedy_fast: true,
                    tx: req.tx,
                };
                if act.accept_token(first_tok, None, tokenizer, eos_ids) {
                    release_slot(free_slots, slot);
                } else {
                    active.push(act);
                }
            } else {
                // Slot-0 logits-mode request on GPU (non-greedy sampling, logprobs, or echo+logprobs).
                debug_assert_eq!(slot, 0);
                let (echo_token_lps, echo_top_lps, prefill_ms) =
                    if req.params.echo && req.params.logprobs_k > 0 {
                        match engine
                            .score_prompt_logprobs_gpu(&req.prompt_tokens, req.params.logprobs_k)
                        {
                            Ok(v) => v,
                            Err(msg) => {
                                let _ = req.tx.send(StreamEvent::Error(msg));
                                release_slot(free_slots, slot);
                                continue;
                            }
                        }
                    } else {
                        let t0 = Instant::now();
                        if let Backend::Gpu { gpu, logits } = &mut engine.backend {
                            gpu.prefill(&req.prompt_tokens, 0, logits);
                        }
                        (Vec::new(), Vec::new(), t0.elapsed().as_secs_f64() * 1000.0)
                    };

                if max_possible == 0 {
                    let _ = req.tx.send(StreamEvent::Finished(GenOutcome {
                        text: String::new(),
                        completion_tokens: 0,
                        finish_reason: "length",
                        cached_prompt_tokens: 0,
                        prefill_ms,
                        decode_ms: 0.0,
                        gen_logprobs: Vec::new(),
                        echo_token_texts,
                        echo_token_lps,
                        echo_top_lps,
                    }));
                    release_slot(free_slots, slot);
                    continue;
                }

                let need_lp = req.params.logprobs_k > 0 || req.params.want_chat_logprobs;
                let mut sampler = Sampler::new(req.params.sampler.clone());
                let (first_tok, first_lp) = if let Backend::Gpu { logits, .. } = &mut engine.backend
                {
                    if need_lp {
                        let mut logits_copy = logits.clone();
                        let chosen = sampler.sample(&mut logits_copy, &req.prompt_tokens);
                        let lp_info = if !eos_ids.contains(&chosen) {
                            let (lp, top) = compute_token_logprob(
                                logits,
                                chosen,
                                req.params.logprobs_k,
                                tokenizer,
                            );
                            Some(TokenLogprobInfo {
                                token_text: tokenizer.decode_token(chosen),
                                logprob: lp,
                                top,
                            })
                        } else {
                            None
                        };
                        (chosen, lp_info)
                    } else {
                        let chosen = sampler.sample(logits, &req.prompt_tokens);
                        (chosen, None)
                    }
                } else {
                    unreachable!()
                };

                let max_stop_bytes = req.params.stop.iter().map(|s| s.len()).max().unwrap_or(0);
                let prompt_len = req.prompt_tokens.len();
                let mut act = ActiveRequest {
                    slot,
                    params: req.params,
                    sampler,
                    history: req.prompt_tokens,
                    gen_ids: Vec::with_capacity(max_possible),
                    gen_logprobs: Vec::new(),
                    echo_token_texts,
                    echo_token_lps,
                    echo_top_lps,
                    emitted_bytes: 0,
                    max_stop_bytes,
                    max_possible,
                    pending_tok: first_tok,
                    next_pos: prompt_len,
                    prefill_ms,
                    decode_start: Instant::now(),
                    gpu_greedy_fast: false,
                    tx: req.tx,
                };
                if act.accept_token(first_tok, first_lp, tokenizer, eos_ids) {
                    release_slot(free_slots, slot);
                } else {
                    active.push(act);
                }
            }
        }
    }
}

fn lookup_ngram(hist: &[u32], max_d: usize) -> Vec<u32> {
    if max_d == 0 {
        return Vec::new();
    }
    for n in (2..=4).rev() {
        if hist.len() < n + 1 {
            continue;
        }
        let needle = &hist[hist.len() - n..];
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
}

fn step_active_batch(
    engine: &mut InferenceEngine,
    tokenizer: &TokenizerKind,
    eos_ids: &[u32],
    active: &mut Vec<ActiveRequest>,
    free_slots: &mut Vec<usize>,
) {
    if active.is_empty() {
        return;
    }

    if !engine.is_gpu() {
        // CPU path: advance ALL active slots in ONE batched `forward_batch_slots` step!
        let items: Vec<BatchSlotItem> = active
            .iter()
            .map(|r| BatchSlotItem {
                token_id: r.pending_tok,
                slot: r.slot,
                pos: r.next_pos,
                want_logits: true,
            })
            .collect();

        if let Backend::Cpu {
            model,
            kv_pool,
            sc,
            batch_sc,
            threads,
            ..
        } = &mut engine.backend
        {
            let written = model.forward_batch_slots(&items, kv_pool, batch_sc, sc, *threads);
            debug_assert_eq!(written, active.len());
        }

        let mut i = 0usize;
        let mut logit_idx = 0usize;
        while i < active.len() {
            let req = &mut active[i];
            let need_lp = req.need_logprobs();
            let logprobs_k = req.params.logprobs_k;
            let (next_tok, lp_opt) = if let Backend::Cpu { batch_sc, .. } = &mut engine.backend {
                if need_lp {
                    let mut logits_copy = batch_sc.logits_out[logit_idx].clone();
                    let chosen = req.sampler.sample(&mut logits_copy, &req.history);
                    let lp_info = if !eos_ids.contains(&chosen) {
                        let (lp, top) = compute_token_logprob(
                            &batch_sc.logits_out[logit_idx],
                            chosen,
                            logprobs_k,
                            tokenizer,
                        );
                        Some(TokenLogprobInfo {
                            token_text: tokenizer.decode_token(chosen),
                            logprob: lp,
                            top,
                        })
                    } else {
                        None
                    };
                    (chosen, lp_info)
                } else {
                    let chosen = req
                        .sampler
                        .sample(&mut batch_sc.logits_out[logit_idx], &req.history);
                    (chosen, None)
                }
            } else {
                unreachable!()
            };
            logit_idx += 1;

            req.next_pos += 1;
            req.pending_tok = next_tok;

            if req.accept_token(next_tok, lp_opt, tokenizer, eos_ids) {
                let done = active.remove(i);
                release_slot(free_slots, done.slot);
            } else {
                i += 1;
            }
        }
    } else {
        // Opt-in lossless speculative decoding when a single greedy request occupies GPU slot 0.
        if active.len() == 1
            && active[0].slot == 0
            && active[0].gpu_greedy_fast
            && (engine.spec_ngram || engine.spec_draft_k > 0)
        {
            let rem = active[0].max_possible.saturating_sub(active[0].gen_ids.len());
            let d_len = engine.spec_len.min(rem);
            let ngram_draft = if engine.spec_ngram {
                lookup_ngram(&active[0].history, d_len)
            } else {
                Vec::new()
            };
            if d_len > 0 && (!ngram_draft.is_empty() || engine.spec_draft_k > 0) {
                let cur_tok = active[0].pending_tok;
                let pos = active[0].next_pos;
                let acc = if let Backend::Gpu { gpu, .. } = &engine.backend {
                    let (a, _gpu_ms, _wall_s, _hits) = gpu.step_speculative_greedy(
                        cur_tok,
                        pos,
                        d_len,
                        engine.spec_draft_k,
                        &ngram_draft,
                        engine.moe_top_p,
                        engine.moe_min_k,
                    );
                    a
                } else {
                    unreachable!()
                };
                if !acc.is_empty() {
                    active[0].next_pos += acc.len();
                    active[0].pending_tok = *acc.last().unwrap();
                    for tok_i in acc {
                        if active[0].accept_token(tok_i, None, tokenizer, eos_ids) {
                            let done = active.remove(0);
                            release_slot(free_slots, done.slot);
                            break;
                        }
                    }
                    return;
                }
            }
        }

        // GPU path: advance all greedy slots in ONE `step_batch_greedy` call (up to B=32),
        // and any active slot-0 logits-mode request in the same tick.
        let slot_stride = engine.max_seq;
        let mut greedy_indices: Vec<usize> = Vec::new();
        let mut logits_idx_opt: Option<usize> = None;
        for (idx, r) in active.iter().enumerate() {
            if r.gpu_greedy_fast {
                greedy_indices.push(idx);
            } else {
                logits_idx_opt = Some(idx);
            }
        }

        let mut sampled: Vec<(u32, Option<TokenLogprobInfo>)> = vec![(0, None); active.len()];

        if !greedy_indices.is_empty() {
            let slots_u32: Vec<u32> = greedy_indices.iter().map(|&i| active[i].slot as u32).collect();
            let toks_u32: Vec<u32> = greedy_indices.iter().map(|&i| active[i].pending_tok).collect();
            let pos_u32: Vec<u32> = greedy_indices.iter().map(|&i| active[i].next_pos as u32).collect();
            let next_toks = if let Backend::Gpu { gpu, .. } = &engine.backend {
                let (nt, _gpu_ms, _wall_s) =
                    gpu.step_batch_greedy(slot_stride, &slots_u32, &toks_u32, &pos_u32);
                nt
            } else {
                unreachable!()
            };
            for (&idx, nt) in greedy_indices.iter().zip(next_toks.into_iter()) {
                sampled[idx] = (nt, None);
            }
        }

        if let Some(li) = logits_idx_opt {
            let req = &mut active[li];
            let tok = req.pending_tok;
            let pos = req.next_pos;
            let need_lp = req.need_logprobs();
            let logprobs_k = req.params.logprobs_k;
            let (next_tok, lp_opt) = if let Backend::Gpu { gpu, logits } = &mut engine.backend {
                gpu.step_token(tok, pos, true, logits);
                if need_lp {
                    let mut logits_copy = logits.clone();
                    let chosen = req.sampler.sample(&mut logits_copy, &req.history);
                    let lp_info = if !eos_ids.contains(&chosen) {
                        let (lp, top) =
                            compute_token_logprob(logits, chosen, logprobs_k, tokenizer);
                        Some(TokenLogprobInfo {
                            token_text: tokenizer.decode_token(chosen),
                            logprob: lp,
                            top,
                        })
                    } else {
                        None
                    };
                    (chosen, lp_info)
                } else {
                    let chosen = req.sampler.sample(logits, &req.history);
                    (chosen, None)
                }
            } else {
                unreachable!()
            };
            sampled[li] = (next_tok, lp_opt);
        }

        // Apply all sampled tokens and immediately release any finished/disconnected slots.
        let mut i = 0usize;
        let mut sample_iter = sampled.into_iter();
        while i < active.len() {
            let (next_tok, lp_opt) = sample_iter.next().unwrap();
            active[i].next_pos += 1;
            active[i].pending_tok = next_tok;
            if active[i].accept_token(next_tok, lp_opt, tokenizer, eos_ids) {
                let done = active.remove(i);
                release_slot(free_slots, done.slot);
            } else {
                i += 1;
            }
        }
    }
}

/// Drain a submitted generation stream from the continuous-batching scheduler,
/// forwarding each emitted text delta immediately to `on_delta`.
fn drain_generation_stream<F>(
    rx: mpsc::Receiver<StreamEvent>,
    mut on_delta: F,
) -> Result<GenOutcome, String>
where
    F: FnMut(&str, Option<&TokenLogprobInfo>) -> io::Result<()>,
{
    while let Ok(ev) = rx.recv() {
        match ev {
            StreamEvent::Delta { text, logprob } => {
                on_delta(&text, logprob.as_ref())
                    .map_err(|e| format!("client disconnected: {e}"))?;
            }
            StreamEvent::Finished(outcome) => return Ok(outcome),
            StreamEvent::Error(msg) => return Err(msg),
        }
    }
    Err("inference scheduler stopped unexpectedly".to_string())
}

// =============================================================================
// Minimal Zero-Dependency JSON Serialization Helpers
// =============================================================================

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\x08' => out.push_str("\\b"),
            '\x0C' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn format_f64(v: f64) -> String {
    if v.is_finite() {
        format!("{v:.6}")
    } else {
        "0.0".to_string()
    }
}

fn next_req_id(prefix: &str) -> String {
    let n = REQ_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    format!("{prefix}-{ts:x}-{n}")
}

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// =============================================================================
// Qwen3 / DeepSeek `<think>...</think>` Reasoning Extraction
// =============================================================================

/// Split a completed response into `(reasoning_content, visible_content)`.
pub(crate) fn split_think_content(raw: &str) -> (Option<String>, String) {
    let trimmed = raw.trim_start_matches(&['\r', '\n', ' ', '\t'][..]);
    if let Some(after_open) = trimmed.strip_prefix("<think>") {
        if let Some(end_idx) = after_open.find("</think>") {
            let reasoning = after_open[..end_idx]
                .trim_matches(&['\r', '\n'][..])
                .to_string();
            let rest = after_open[end_idx + "</think>".len()..]
                .trim_start_matches(&['\r', '\n'][..])
                .to_string();
            (Some(reasoning), rest)
        } else {
            // Unclosed <think> (e.g., max_tokens hit during thinking)
            let reasoning = after_open.trim_start_matches(&['\r', '\n'][..]).to_string();
            (Some(reasoning), String::new())
        }
    } else {
        (None, raw.to_string())
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum ThinkState {
    BeforeThink,
    InThink,
    AfterThink,
}

/// Streaming `<think>...</think>` state machine that splits incremental UTF-8 deltas
/// into `(is_reasoning, text)` chunks without ever leaking partial `<think>` / `</think>` tags.
pub(crate) struct ThinkStreamSplitter {
    state: ThinkState,
    pending: String,
    strip_leading_nl: bool,
}

impl ThinkStreamSplitter {
    pub(crate) fn new() -> Self {
        Self {
            state: ThinkState::BeforeThink,
            pending: String::new(),
            strip_leading_nl: false,
        }
    }

    pub(crate) fn push(&mut self, chunk: &str) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        if chunk.is_empty() {
            return out;
        }
        match self.state {
            ThinkState::AfterThink => {
                self.emit_after(chunk, &mut out);
                return out;
            }
            ThinkState::BeforeThink | ThinkState::InThink => {
                self.pending.push_str(chunk);
            }
        }

        loop {
            match self.state {
                ThinkState::BeforeThink => {
                    let trimmed = self.pending.trim_start_matches(&['\r', '\n', ' ', '\t'][..]);
                    if trimmed.is_empty() {
                        break;
                    }
                    if let Some(rest) = trimmed.strip_prefix("<think>") {
                        let rem = rest.to_string();
                        self.pending = rem;
                        self.state = ThinkState::InThink;
                        self.strip_leading_nl = true;
                        continue;
                    } else if "<think>".starts_with(trimmed) {
                        // Possible partial `<think>` prefix; wait for more bytes
                        break;
                    } else {
                        // Normal non-thinking response
                        let all = std::mem::take(&mut self.pending);
                        self.state = ThinkState::AfterThink;
                        self.strip_leading_nl = false;
                        out.push((false, all));
                        break;
                    }
                }
                ThinkState::InThink => {
                    if self.strip_leading_nl {
                        let stripped = self.pending.trim_start_matches(&['\r', '\n'][..]);
                        if stripped.is_empty() {
                            self.pending.clear();
                            break;
                        }
                        if stripped.len() != self.pending.len() {
                            self.pending = stripped.to_string();
                        }
                        self.strip_leading_nl = false;
                    }
                    if let Some(idx) = self.pending.find("</think>") {
                        if idx > 0 {
                            let r = self.pending[..idx]
                                .trim_end_matches(&['\r', '\n'][..])
                                .to_string();
                            if !r.is_empty() {
                                out.push((true, r));
                            }
                        }
                        let rem = self.pending[idx + "</think>".len()..].to_string();
                        self.pending.clear();
                        self.state = ThinkState::AfterThink;
                        self.strip_leading_nl = true;
                        if !rem.is_empty() {
                            self.emit_after(&rem, &mut out);
                        }
                        break;
                    } else {
                        // Hold back any trailing suffix that could be a prefix of `</think>`
                        let keep = partial_suffix_len(&self.pending, "</think>");
                        let safe_len = self.pending.len() - keep;
                        if safe_len > 0 {
                            let emit = self.pending[..safe_len].to_string();
                            self.pending.drain(..safe_len);
                            out.push((true, emit));
                        }
                        break;
                    }
                }
                ThinkState::AfterThink => break,
            }
        }
        out
    }

    fn emit_after(&mut self, s: &str, out: &mut Vec<(bool, String)>) {
        if self.strip_leading_nl {
            let trimmed = s.trim_start_matches(&['\r', '\n'][..]);
            if trimmed.is_empty() {
                return;
            }
            self.strip_leading_nl = false;
            out.push((false, trimmed.to_string()));
        } else if !s.is_empty() {
            out.push((false, s.to_string()));
        }
    }

    pub(crate) fn finish(&mut self) -> Vec<(bool, String)> {
        let mut out = Vec::new();
        if !self.pending.is_empty() {
            let rem = std::mem::take(&mut self.pending);
            match self.state {
                ThinkState::BeforeThink => out.push((false, rem)),
                ThinkState::InThink => out.push((true, rem)),
                ThinkState::AfterThink => self.emit_after(&rem, &mut out),
            }
        }
        out
    }
}

fn partial_suffix_len(haystack: &str, tag: &str) -> usize {
    let max_k = (tag.len() - 1).min(haystack.len());
    for k in (1..=max_k).rev() {
        let start = haystack.len() - k;
        if haystack.is_char_boundary(start) && &haystack[start..] == &tag[..k] {
            return k;
        }
    }
    0
}

// =============================================================================
// Minimal Zero-Dependency HTTP/1.1 Parser & Writer (Keep-Alive Enabled)
// =============================================================================

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    keep_alive: bool,
}

fn read_http_request(
    reader: &mut BufReader<TcpStream>,
    stream: &mut TcpStream,
) -> io::Result<Option<HttpRequest>> {
    let mut req_line = String::new();
    let n = reader.read_line(&mut req_line)?;
    if n == 0 {
        return Ok(None);
    }
    let req_line = req_line.trim_end_matches(&['\r', '\n'][..]);
    if req_line.is_empty() {
        return Ok(None);
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_uppercase();
    let raw_target = parts.next().unwrap_or("/");
    let version = parts.next().unwrap_or("HTTP/1.1");
    let path = raw_target
        .split('?')
        .next()
        .unwrap_or(raw_target)
        .to_string();

    let mut headers = HashMap::new();
    loop {
        let mut line = String::new();
        let m = reader.read_line(&mut line)?;
        if m == 0 {
            break;
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
        }
    }

    let mut keep_alive = !version.eq_ignore_ascii_case("HTTP/1.0");
    if let Some(conn) = headers.get("connection") {
        let lc = conn.to_ascii_lowercase();
        if lc.contains("close") {
            keep_alive = false;
        } else if lc.contains("keep-alive") {
            keep_alive = true;
        }
    }

    // Handle `Expect: 100-continue` (sent by curl on large JSON bodies)
    if let Some(exp) = headers.get("expect") {
        if exp.to_ascii_lowercase().contains("100-continue") {
            let _ = stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n");
            let _ = stream.flush();
        }
    }

    let is_chunked = headers
        .get("transfer-encoding")
        .map(|v| v.to_ascii_lowercase().contains("chunked"))
        .unwrap_or(false);

    let mut body = Vec::new();
    if is_chunked {
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line)? == 0 {
                break;
            }
            let hex = sz_line.trim().split(';').next().unwrap_or("");
            if hex.is_empty() {
                continue;
            }
            let sz = usize::from_str_radix(hex, 16).map_err(|_| {
                io::Error::new(io::ErrorKind::InvalidData, "invalid chunked transfer size")
            })?;
            if sz == 0 {
                let mut trail = String::new();
                let _ = reader.read_line(&mut trail);
                break;
            }
            if body.len().saturating_add(sz) > 64 * 1024 * 1024 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "chunked request body exceeds 64 MiB limit",
                ));
            }
            let start = body.len();
            body.resize(start + sz, 0);
            reader.read_exact(&mut body[start..])?;
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
    } else if let Some(cl) = headers.get("content-length") {
        if let Ok(len) = cl.parse::<usize>() {
            if len > 64 * 1024 * 1024 {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "request body exceeds 64 MiB limit",
                ));
            }
            body.resize(len, 0);
            reader.read_exact(&mut body)?;
        }
    }

    Ok(Some(HttpRequest {
        method,
        path,
        headers,
        body,
        keep_alive,
    }))
}

fn conn_header(keep_alive: bool) -> &'static str {
    if keep_alive {
        "Connection: keep-alive\r\nKeep-Alive: timeout=60, max=1000\r\n"
    } else {
        "Connection: close\r\n"
    }
}

fn write_json_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    body: &str,
    keep_alive: bool,
) -> io::Result<()> {
    let hdr = format!(
        "HTTP/1.1 {status} {reason}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         {}\r\n",
        body.len(),
        conn_header(keep_alive),
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn write_cors_preflight(stream: &mut TcpStream, keep_alive: bool) -> io::Result<()> {
    let resp = format!(
        "HTTP/1.1 204 No Content\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
         Content-Length: 0\r\n\
         {}\r\n",
        conn_header(keep_alive),
    );
    stream.write_all(resp.as_bytes())?;
    stream.flush()
}

fn write_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
               Access-Control-Allow-Headers: Content-Type, Authorization\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn write_sse_event(stream: &mut TcpStream, payload: &str) -> io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(payload.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn write_openai_error(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    err_type: &str,
    msg: &str,
    keep_alive: bool,
) -> io::Result<()> {
    let body = format!(
        "{{\"error\":{{\"message\":{},\"type\":{},\"param\":null,\"code\":null}}}}",
        json_escape(msg),
        json_escape(err_type)
    );
    write_json_response(stream, status, reason, &body, keep_alive)
}

// =============================================================================
// Request Parameter Parsing
// =============================================================================

fn parse_stop_sequences(obj: &Json) -> Vec<String> {
    let mut out = Vec::new();
    if let Some(st) = obj.get("stop") {
        if let Some(s) = st.as_str() {
            if !s.is_empty() {
                out.push(s.to_string());
            }
        } else if let Some(arr) = st.as_arr() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.is_empty() {
                        out.push(s.to_string());
                    }
                }
            }
        }
    }
    out
}

fn parse_gen_params(root: &Json, default_max_tokens: usize, is_chat: bool) -> GenParams {
    let max_tokens = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(|v| v.as_f64())
        .map(|v| v.max(0.0) as usize)
        .unwrap_or(default_max_tokens);

    let temperature = root
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|v| v.max(0.0) as f32)
        .unwrap_or(0.0);

    let top_p = root
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(1.0);

    let top_k = root
        .get("top_k")
        .and_then(|v| v.as_usize())
        .unwrap_or(if temperature > 0.0 { 40 } else { 0 });

    let min_p = root
        .get("min_p")
        .and_then(|v| v.as_f64())
        .map(|v| v.clamp(0.0, 1.0) as f32)
        .unwrap_or(0.0);

    let repeat_penalty = root
        .get("repetition_penalty")
        .or_else(|| root.get("repeat_penalty"))
        .and_then(|v| v.as_f64())
        .map(|v| v.max(1.0) as f32)
        .unwrap_or(1.0);

    let presence_penalty = root
        .get("presence_penalty")
        .and_then(|v| v.as_f64())
        .map(|v| v.clamp(-2.0, 2.0) as f32)
        .unwrap_or(0.0);

    let frequency_penalty = root
        .get("frequency_penalty")
        .and_then(|v| v.as_f64())
        .map(|v| v.clamp(-2.0, 2.0) as f32)
        .unwrap_or(0.0);

    let seed = root
        .get("seed")
        .and_then(|v| v.as_f64())
        .map(|v| v as u64)
        .unwrap_or(42);

    let n = root
        .get("n")
        .and_then(|v| v.as_usize())
        .unwrap_or(1)
        .clamp(1, 16);

    let stream = root
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);

    let include_usage = root
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);

    let echo = root.get("echo").and_then(|v| v.as_bool()).unwrap_or(false);

    let (want_chat_logprobs, logprobs_k) = if is_chat {
        let want = root
            .get("logprobs")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let k = root
            .get("top_logprobs")
            .and_then(|v| v.as_usize())
            .unwrap_or(0)
            .min(20);
        (want, if want { k.max(1) } else { 0 })
    } else {
        let k = match root.get("logprobs") {
            Some(Json::Num(n)) if *n > 0.0 => (*n as usize).min(20),
            Some(Json::Bool(true)) => 1,
            _ => 0,
        };
        (false, k)
    };

    GenParams {
        max_tokens,
        sampler: SamplerConfig {
            temperature,
            top_k,
            top_p,
            min_p,
            repeat_penalty,
            presence_penalty,
            frequency_penalty,
            seed,
        },
        stop: parse_stop_sequences(root),
        stream,
        include_usage,
        echo,
        logprobs_k,
        want_chat_logprobs,
        n,
    }
}

fn extract_message_content(val: &Json) -> String {
    if let Some(s) = val.as_str() {
        return s.to_string();
    }
    if let Some(parts) = val.as_arr() {
        let mut buf = String::new();
        for p in parts {
            if let Some(t) = p.get("text").and_then(|x| x.as_str()) {
                buf.push_str(t);
            }
        }
        return buf;
    }
    String::new()
}

fn format_chat_logprobs_json(items: &[TokenLogprobInfo]) -> String {
    let mut out = String::from("{\"content\":[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"token\":{},\"logprob\":{},\"bytes\":null,\"top_logprobs\":[",
            json_escape(&item.token_text),
            format_f64(item.logprob)
        ));
        for (j, (t, lp)) in item.top.iter().enumerate() {
            if j > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"token\":{},\"logprob\":{},\"bytes\":null}}",
                json_escape(t),
                format_f64(*lp)
            ));
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

fn format_completion_logprobs_json(
    outcome: &GenOutcome,
    echo: bool,
) -> String {
    let mut tokens: Vec<String> = Vec::new();
    let mut lps: Vec<Option<f64>> = Vec::new();
    let mut tops: Vec<Option<&[(String, f64)]>> = Vec::new();

    if echo {
        tokens.extend(outcome.echo_token_texts.iter().cloned());
        lps.extend(outcome.echo_token_lps.iter().copied());
        for t in &outcome.echo_top_lps {
            tops.push(t.as_deref());
        }
    }
    for item in &outcome.gen_logprobs {
        tokens.push(item.token_text.clone());
        lps.push(Some(item.logprob));
        tops.push(Some(&item.top));
    }

    let mut out = String::from("{\"tokens\":[");
    for (i, t) in tokens.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&json_escape(t));
    }
    out.push_str("],\"token_logprobs\":[");
    for (i, lp) in lps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match lp {
            Some(v) => out.push_str(&format_f64(*v)),
            None => out.push_str("null"),
        }
    }
    out.push_str("],\"top_logprobs\":[");
    for (i, top) in tops.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        match top {
            Some(entries) if !entries.is_empty() => {
                out.push('{');
                for (j, (k, v)) in entries.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    out.push_str(&json_escape(k));
                    out.push(':');
                    out.push_str(&format_f64(*v));
                }
                out.push('}');
            }
            _ => out.push_str("null"),
        }
    }
    out.push_str("],\"text_offset\":[");
    let mut offset = 0usize;
    for (i, t) in tokens.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&offset.to_string());
        offset += t.len();
    }
    out.push_str("]}");
    out
}

// =============================================================================
// Endpoint Handlers
// =============================================================================

fn handle_health(stream: &mut TcpStream, meta: &ServerMeta, keep_alive: bool) -> io::Result<()> {
    let body = format!(
        "{{\"status\":\"ok\",\"model\":{},\"backend\":{},\"layers\":{},\"hidden_size\":{},\"vocab_size\":{},\"max_seq\":{},\"kv_cap\":{},\"max_batch_slots\":{},\"kv_budget_mb\":{},\"active_slots\":{},\"queued_requests\":{},\"act_qmax\":{},\"kv_cache\":{},\"reasoning_parser\":{},\"body_bpw\":{:.2},\"body_mb\":{:.1}}}",
        json_escape(&meta.model_id),
        json_escape(&meta.backend_name),
        meta.num_layers,
        meta.hidden_size,
        meta.vocab_size,
        meta.max_seq,
        meta.kv_cap.load(Ordering::Relaxed),
        meta.max_batch_slots,
        meta.kv_budget_mb,
        meta.active_slots.load(Ordering::Relaxed),
        meta.queued_requests.load(Ordering::Relaxed),
        meta.act_qmax,
        json_escape(&meta.kv_label),
        json_escape(meta.reasoning_parser),
        meta.body_bpw,
        meta.body_mb,
    );
    write_json_response(stream, 200, "OK", &body, keep_alive)
}

fn handle_models(stream: &mut TcpStream, meta: &ServerMeta, keep_alive: bool) -> io::Result<()> {
    let body = format!(
        "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"twindragon\",\"meta\":{{\"backend\":{},\"layers\":{},\"vocab_size\":{},\"max_seq\":{},\"kv_cap\":{},\"max_batch_slots\":{},\"kv_budget_mb\":{},\"act_qmax\":{},\"reasoning_parser\":{},\"body_bpw\":{:.2},\"body_mb\":{:.1}}}}}]}}",
        json_escape(&meta.model_id),
        meta.created_unix,
        json_escape(&meta.backend_name),
        meta.num_layers,
        meta.vocab_size,
        meta.max_seq,
        meta.kv_cap.load(Ordering::Relaxed),
        meta.max_batch_slots,
        meta.kv_budget_mb,
        meta.act_qmax,
        json_escape(meta.reasoning_parser),
        meta.body_bpw,
        meta.body_mb,
    );
    write_json_response(stream, 200, "OK", &body, keep_alive)
}

fn append_system_instruction(messages: &mut Vec<(String, String)>, instruction: &str) {
    if instruction.is_empty() {
        return;
    }
    if let Some(first) = messages.first_mut() {
        if first.0 == "system" {
            if !first.1.is_empty() {
                first.1.push_str("\n\n");
            }
            first.1.push_str(instruction);
            return;
        }
    }
    messages.insert(0, ("system".to_string(), instruction.to_string()));
}

fn build_tools_system_prompt(tools_json: &[String]) -> String {
    let mut s = String::from(
        "# Tools\n\n\
         You may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n\
         <tools>\n",
    );
    for tool in tools_json {
        s.push_str(tool);
        s.push('\n');
    }
    s.push_str(
        "</tools>\n\n\
         For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n\
         <tool_call>\n\
         {\"name\": <function-name>, \"arguments\": <args-json-object>}\n\
         </tool_call>",
    );
    s
}

fn build_response_format_instruction(rf: &Json) -> Option<String> {
    let kind = rf.get("type").and_then(|v| v.as_str())?;
    match kind {
        "json_object" => Some(
            "Respond ONLY with a valid JSON object. Do not include markdown fences or extra commentary."
                .to_string(),
        ),
        "json_schema" => {
            if let Some(js) = rf.get("json_schema") {
                let schema_str = js
                    .get("schema")
                    .map(|s| s.to_json_string())
                    .unwrap_or_else(|| js.to_json_string());
                Some(format!(
                    "Respond ONLY with a valid JSON object matching this JSON Schema (no markdown fences or extra commentary):\n{schema_str}"
                ))
            } else {
                Some(
                    "Respond ONLY with a valid JSON object. Do not include markdown fences or extra commentary."
                        .to_string(),
                )
            }
        }
        _ => None,
    }
}

/// Parse Qwen/Hermes `<tool_call>{"name": ..., "arguments": ...}</tool_call>` blocks from model text.
/// Returns `(visible_text_without_tool_calls, vec_of_(function_name, arguments_json_string))`.
pub(crate) fn parse_tool_calls(text: &str) -> (String, Vec<(String, String)>) {
    let open_tag = "<tool_call>";
    let close_tag = "</tool_call>";
    let mut visible = String::with_capacity(text.len());
    let mut calls: Vec<(String, String)> = Vec::new();
    let mut cursor = 0usize;

    while let Some(rel_start) = text[cursor..].find(open_tag) {
        let start = cursor + rel_start;
        let after_open = start + open_tag.len();
        if let Some(rel_end) = text[after_open..].find(close_tag) {
            let end = after_open + rel_end;
            let inner = text[after_open..end].trim();
            if let Ok(parsed) = parse_json(inner) {
                if let Some(name) = parsed.get("name").and_then(|v| v.as_str()) {
                    let args_str = match parsed.get("arguments") {
                        Some(Json::Str(s)) => s.clone(),
                        Some(other) => other.to_json_string(),
                        None => "{}".to_string(),
                    };
                    visible.push_str(&text[cursor..start]);
                    calls.push((name.to_string(), args_str));
                    cursor = end + close_tag.len();
                    continue;
                }
            }
            // Malformed tool_call JSON -> keep verbatim as visible text
            visible.push_str(&text[cursor..end + close_tag.len()]);
            cursor = end + close_tag.len();
        } else {
            break;
        }
    }
    visible.push_str(&text[cursor..]);
    (visible.trim().to_string(), calls)
}

fn format_tool_calls_json(calls: &[(String, String)], req_id: &str) -> String {
    let mut out = String::from("[");
    for (idx, (name, args)) in calls.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let call_id = format!("call_{req_id}_{idx}");
        out.push_str(&format!(
            "{{\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
            json_escape(&call_id),
            json_escape(name),
            json_escape(args),
        ));
    }
    out.push(']');
    out
}

/// Streaming filter that suppresses `<tool_call>...</tool_call>` blocks from `delta.content`
/// so they are emitted cleanly as structured OpenAI `delta.tool_calls` chunks.
struct ToolCallStreamFilter {
    in_tag: bool,
    pending: String,
}

impl ToolCallStreamFilter {
    fn new() -> Self {
        Self {
            in_tag: false,
            pending: String::new(),
        }
    }

    fn push(&mut self, chunk: &str) -> String {
        if chunk.is_empty() {
            return String::new();
        }
        self.pending.push_str(chunk);
        let mut out = String::new();
        loop {
            if !self.in_tag {
                if let Some(idx) = self.pending.find("<tool_call>") {
                    out.push_str(&self.pending[..idx]);
                    self.pending.drain(..idx + "<tool_call>".len());
                    self.in_tag = true;
                } else {
                    let keep = partial_suffix_len(&self.pending, "<tool_call>");
                    let safe = self.pending.len() - keep;
                    if safe > 0 {
                        out.push_str(&self.pending[..safe]);
                        self.pending.drain(..safe);
                    }
                    break;
                }
            } else if let Some(idx) = self.pending.find("</tool_call>") {
                self.pending.drain(..idx + "</tool_call>".len());
                self.in_tag = false;
            } else {
                // Keep only enough tail to recognize `</tool_call>`
                let keep = partial_suffix_len(&self.pending, "</tool_call>");
                let drop_n = self.pending.len().saturating_sub(keep);
                if drop_n > 0 {
                    self.pending.drain(..drop_n);
                }
                break;
            }
        }
        out
    }

    fn finish(&mut self) -> String {
        if !self.in_tag && !self.pending.is_empty() {
            std::mem::take(&mut self.pending)
        } else {
            self.pending.clear();
            String::new()
        }
    }
}

/// Returns `Ok(true)` if the connection may remain open (`keep-alive`), `Ok(false)` if SSE closed it.
fn handle_chat_completions(
    stream: &mut TcpStream,
    state: &ServerState,
    body_bytes: &[u8],
    keep_alive: bool,
) -> io::Result<bool> {
    let meta = &state.meta;
    let body_str = match std::str::from_utf8(body_bytes) {
        Ok(s) => s,
        Err(_) => {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                "request body is not valid UTF-8",
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                &format!("invalid JSON body: {e}"),
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
    };

    let msgs_arr = match root.get("messages").and_then(|v| v.as_arr()) {
        Some(a) if !a.is_empty() => a,
        _ => {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                "`messages` must be a non-empty array",
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
    };

    let mut messages: Vec<(String, String)> = Vec::with_capacity(msgs_arr.len() + 1);
    for m in msgs_arr {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        let mut content = m.get("content").map(extract_message_content).unwrap_or_default();
        if role == "assistant" {
            if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_arr()) {
                for tc in tcs {
                    if let Some(func) = tc.get("function") {
                        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                        let args_raw = match func.get("arguments") {
                            Some(Json::Str(s)) => s.clone(),
                            Some(other) => other.to_json_string(),
                            None => "{}".to_string(),
                        };
                        if !content.is_empty() {
                            content.push('\n');
                        }
                        content.push_str(&format!(
                            "<tool_call>\n{{\"name\": {}, \"arguments\": {}}}\n</tool_call>",
                            json_escape(name),
                            args_raw
                        ));
                    }
                }
            }
        }
        messages.push((role, content));
    }

    let tool_choice_none = root
        .get("tool_choice")
        .and_then(|v| v.as_str())
        .map(|s| s.eq_ignore_ascii_case("none"))
        .unwrap_or(false);
    let tools_json_opt: Option<Vec<String>> = if tool_choice_none {
        None
    } else {
        extract_top_level_array_python_json(body_str, "tools")
            .filter(|a| !a.is_empty())
            .or_else(|| {
                root.get("tools")
                    .and_then(|v| v.as_arr())
                    .filter(|a| !a.is_empty())
                    .map(|a| a.iter().map(|t| t.to_json_string()).collect())
            })
    };
    let has_tools = tools_json_opt.is_some();
    if let Some(tools_json) = tools_json_opt {
        let tool_sys = build_tools_system_prompt(&tools_json);
        append_system_instruction(&mut messages, &tool_sys);
    }

    if let Some(rf) = root.get("response_format") {
        if let Some(rf_instr) = build_response_format_instruction(rf) {
            append_system_instruction(&mut messages, &rf_instr);
        }
    }

    let prompt_tokens = state
        .tokenizer
        .format_chat_messages(&messages, state.chat_template);
    if prompt_tokens.is_empty() {
        write_openai_error(
            stream,
            400,
            "Bad Request",
            "invalid_request_error",
            "prompt must contain at least 1 token",
            keep_alive,
        )?;
        return Ok(keep_alive);
    }
    if prompt_tokens.len() >= meta.max_seq {
        write_openai_error(
            stream,
            400,
            "Bad Request",
            "invalid_request_error",
            &format!(
                "prompt length {} exceeds server max_seq {}",
                prompt_tokens.len(),
                meta.max_seq
            ),
            keep_alive,
        )?;
        return Ok(keep_alive);
    }

    let params = parse_gen_params(&root, state.default_max_tokens, true);
    let req_id = next_req_id("chatcmpl");
    let created = now_unix();
    let model_id = meta.model_id.clone();
    let parse_think = state.parse_think;

    if params.stream {
        write_sse_headers(stream)?;
        let p_tok = prompt_tokens.len();
        let mut total_c_tok = 0usize;

        for choice_idx in 0..params.n {
            let mut c_params = params.clone();
            c_params.sampler.seed = params.sampler.seed.wrapping_add(choice_idx as u64);

            // Initial role chunk
            let init_chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                json_escape(&req_id),
                created,
                json_escape(&model_id)
            );
            write_sse_event(stream, &init_chunk)?;

            let mut stream_err: Option<io::Error> = None;
            let mut splitter = if parse_think {
                Some(ThinkStreamSplitter::new())
            } else {
                None
            };
            let mut tc_filter = if has_tools {
                Some(ToolCallStreamFilter::new())
            } else {
                None
            };

            let rx = state.submit(prompt_tokens.clone(), c_params.clone());
            let outcome = drain_generation_stream(rx, |delta, lp| {
                let lp_json = if c_params.want_chat_logprobs {
                    lp.map(|info| format_chat_logprobs_json(std::slice::from_ref(info)))
                        .unwrap_or_else(|| "null".to_string())
                } else {
                    "null".to_string()
                };
                if let Some(sp) = splitter.as_mut() {
                    for (is_reasoning, text) in sp.push(delta) {
                        let emit_text = if !is_reasoning {
                            if let Some(tf) = tc_filter.as_mut() {
                                tf.push(&text)
                            } else {
                                text
                            }
                        } else {
                            text
                        };
                        if emit_text.is_empty() {
                            continue;
                        }
                        let field = if is_reasoning {
                            "reasoning_content"
                        } else {
                            "content"
                        };
                        let chunk = format!(
                            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"delta\":{{\"{field}\":{}}},\"logprobs\":{},\"finish_reason\":null}}]}}",
                            json_escape(&req_id),
                            created,
                            json_escape(&model_id),
                            json_escape(&emit_text),
                            lp_json
                        );
                        if let Err(e) = write_sse_event(stream, &chunk) {
                            stream_err = Some(e);
                            return Err(io::Error::new(io::ErrorKind::BrokenPipe, "sse write failed"));
                        }
                    }
                } else {
                    let emit_text = if let Some(tf) = tc_filter.as_mut() {
                        tf.push(delta)
                    } else {
                        delta.to_string()
                    };
                    if emit_text.is_empty() {
                        return Ok(());
                    }
                    let chunk = format!(
                        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"delta\":{{\"content\":{}}},\"logprobs\":{},\"finish_reason\":null}}]}}",
                        json_escape(&req_id),
                        created,
                        json_escape(&model_id),
                        json_escape(&emit_text),
                        lp_json
                    );
                    if let Err(e) = write_sse_event(stream, &chunk) {
                        stream_err = Some(e);
                        return Err(io::Error::new(io::ErrorKind::BrokenPipe, "sse write failed"));
                    }
                }
                Ok(())
            });

            if let Some(e) = stream_err {
                return Err(e);
            }
            match outcome {
                Ok(res) => {
                    if let Some(sp) = splitter.as_mut() {
                        for (is_reasoning, text) in sp.finish() {
                            let emit_text = if !is_reasoning {
                                if let Some(tf) = tc_filter.as_mut() {
                                    tf.push(&text)
                                } else {
                                    text
                                }
                            } else {
                                text
                            };
                            if emit_text.is_empty() {
                                continue;
                            }
                            let field = if is_reasoning {
                                "reasoning_content"
                            } else {
                                "content"
                            };
                            let chunk = format!(
                                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"delta\":{{\"{field}\":{}}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                                json_escape(&req_id),
                                created,
                                json_escape(&model_id),
                                json_escape(&emit_text),
                            );
                            write_sse_event(stream, &chunk)?;
                        }
                    }
                    if let Some(tf) = tc_filter.as_mut() {
                        let rem = tf.finish();
                        if !rem.is_empty() {
                            let chunk = format!(
                                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"delta\":{{\"content\":{}}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                                json_escape(&req_id),
                                created,
                                json_escape(&model_id),
                                json_escape(&rem),
                            );
                            write_sse_event(stream, &chunk)?;
                        }
                    }

                    let mut finish_reason = res.finish_reason;
                    if has_tools {
                        let visible_source = if parse_think {
                            split_think_content(&res.text).1
                        } else {
                            res.text.clone()
                        };
                        let (_, calls) = parse_tool_calls(&visible_source);
                        if !calls.is_empty() {
                            finish_reason = "tool_calls";
                            for (tc_idx, (name, args)) in calls.iter().enumerate() {
                                let call_id = format!("call_{req_id}_{choice_idx}_{tc_idx}");
                                let tc_chunk = format!(
                                    "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"delta\":{{\"tool_calls\":[{{\"index\":{tc_idx},\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}]}},\"logprobs\":null,\"finish_reason\":null}}]}}",
                                    json_escape(&req_id),
                                    created,
                                    json_escape(&model_id),
                                    json_escape(&call_id),
                                    json_escape(name),
                                    json_escape(args),
                                );
                                write_sse_event(stream, &tc_chunk)?;
                            }
                        }
                    }

                    total_c_tok += res.completion_tokens;
                    let is_last_choice = choice_idx + 1 == params.n;
                    let usage_part = if is_last_choice && params.include_usage {
                        format!(
                            ",\"usage\":{{\"prompt_tokens\":{p_tok},\"completion_tokens\":{total_c_tok},\"total_tokens\":{}}}",
                            p_tok + total_c_tok
                        )
                    } else {
                        String::new()
                    };
                    let final_chunk = format!(
                        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"delta\":{{}},\"logprobs\":null,\"finish_reason\":{}}}]{}}}",
                        json_escape(&req_id),
                        created,
                        json_escape(&model_id),
                        json_escape(finish_reason),
                        usage_part
                    );
                    write_sse_event(stream, &final_chunk)?;
                }
                Err(msg) => {
                    let err_chunk = format!(
                        "{{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}",
                        json_escape(&msg)
                    );
                    let _ = write_sse_event(stream, &err_chunk);
                    write_sse_event(stream, "[DONE]")?;
                    return Ok(false);
                }
            }
        }
        write_sse_event(stream, "[DONE]")?;
        Ok(false)
    } else {
        let p_tok = prompt_tokens.len();
        let mut choices_json = Vec::with_capacity(params.n);
        let mut total_c_tok = 0usize;
        let mut total_prefill_ms = 0.0f64;
        let mut total_decode_ms = 0.0f64;
        let mut first_cached_tokens = 0usize;

        let mut rxs = Vec::with_capacity(params.n);
        for choice_idx in 0..params.n {
            let mut c_params = params.clone();
            c_params.sampler.seed = params.sampler.seed.wrapping_add(choice_idx as u64);
            rxs.push(state.submit(prompt_tokens.clone(), c_params));
        }

        for (choice_idx, rx) in rxs.into_iter().enumerate() {
            let res = drain_generation_stream(rx, |_, _| Ok(()));
            match res {
                Ok(res) => {
                    if choice_idx == 0 {
                        first_cached_tokens = res.cached_prompt_tokens;
                    }
                    total_c_tok += res.completion_tokens;
                    total_prefill_ms += res.prefill_ms;
                    total_decode_ms += res.decode_ms;

                    let lp_json = if params.want_chat_logprobs {
                        format_chat_logprobs_json(&res.gen_logprobs)
                    } else {
                        "null".to_string()
                    };

                    let (reasoning_opt, raw_content) = if parse_think {
                        split_think_content(&res.text)
                    } else {
                        (None, res.text.clone())
                    };

                    let (final_content, calls) = if has_tools {
                        parse_tool_calls(&raw_content)
                    } else {
                        (raw_content, Vec::new())
                    };

                    let finish_reason = if !calls.is_empty() {
                        "tool_calls"
                    } else {
                        res.finish_reason
                    };

                    let content_json = if !calls.is_empty() && final_content.is_empty() {
                        "null".to_string()
                    } else {
                        json_escape(&final_content)
                    };

                    let mut msg_parts = vec![
                        "\"role\":\"assistant\"".to_string(),
                        format!("\"content\":{content_json}"),
                    ];
                    if parse_think {
                        let r_json = match reasoning_opt {
                            Some(r) => json_escape(&r),
                            None => "null".to_string(),
                        };
                        msg_parts.push(format!("\"reasoning_content\":{r_json}"));
                    }
                    if !calls.is_empty() {
                        let call_prefix = format!("{req_id}_{choice_idx}");
                        msg_parts.push(format!(
                            "\"tool_calls\":{}",
                            format_tool_calls_json(&calls, &call_prefix)
                        ));
                    }
                    let message_json = format!("{{{}}}", msg_parts.join(","));

                    choices_json.push(format!(
                        "{{\"index\":{choice_idx},\"message\":{message_json},\"logprobs\":{lp_json},\"finish_reason\":{}}}",
                        json_escape(finish_reason),
                    ));
                }
                Err(msg) => {
                    write_openai_error(
                        stream,
                        400,
                        "Bad Request",
                        "invalid_request_error",
                        &msg,
                        keep_alive,
                    )?;
                    return Ok(keep_alive);
                }
            }
        }

        let pref_tps = if total_prefill_ms > 0.0 {
            (p_tok.saturating_sub(first_cached_tokens)) as f64 / (total_prefill_ms / 1000.0)
        } else {
            0.0
        };
        let dec_tps = if total_decode_ms > 0.0 {
            total_c_tok as f64 / (total_decode_ms / 1000.0)
        } else {
            0.0
        };
        let body = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{}],\"usage\":{{\"prompt_tokens\":{p_tok},\"completion_tokens\":{total_c_tok},\"total_tokens\":{}}},\"timings\":{{\"backend\":{},\"act_qmax\":{},\"kv_cap\":{},\"cached_prompt_tokens\":{},\"prefill_ms\":{:.2},\"prefill_tok_s\":{:.1},\"decode_ms\":{:.2},\"decode_tok_s\":{:.1}}}}}",
            json_escape(&req_id),
            created,
            json_escape(&model_id),
            choices_json.join(","),
            p_tok + total_c_tok,
            json_escape(&meta.backend_name),
            meta.act_qmax,
            meta.kv_cap.load(Ordering::Relaxed),
            first_cached_tokens,
            total_prefill_ms,
            pref_tps,
            total_decode_ms,
            dec_tps,
        );
        write_json_response(stream, 200, "OK", &body, keep_alive)?;
        Ok(keep_alive)
    }
}

fn parse_prompt_list(val: &Json, tok: &TokenizerKind) -> Result<Vec<(String, Vec<u32>)>, String> {
    match val {
        Json::Str(s) => Ok(vec![(s.clone(), tok.encode(s))]),
        Json::Arr(arr) if !arr.is_empty() => {
            // Array of token IDs: `[1, 2, 3]`
            if arr.iter().all(|v| matches!(v, Json::Num(_))) {
                let ids: Vec<u32> = arr.iter().filter_map(|v| v.as_usize().map(|x| x as u32)).collect();
                let text = tok.decode(&ids);
                return Ok(vec![(text, ids)]);
            }
            // Array of strings: `["hello", "world"]`
            let mut out = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(s) = item.as_str() {
                    out.push((s.to_string(), tok.encode(s)));
                } else if let Some(inner) = item.as_arr() {
                    let ids: Vec<u32> = inner.iter().filter_map(|v| v.as_usize().map(|x| x as u32)).collect();
                    out.push((tok.decode(&ids), ids));
                } else {
                    return Err("unsupported prompt array element".to_string());
                }
            }
            Ok(out)
        }
        _ => Err("`prompt` must be a string, array of token IDs, or array of strings".to_string()),
    }
}

fn handle_completions(
    stream: &mut TcpStream,
    state: &ServerState,
    body_bytes: &[u8],
    keep_alive: bool,
) -> io::Result<bool> {
    let meta = &state.meta;
    let body_str = match std::str::from_utf8(body_bytes) {
        Ok(s) => s,
        Err(_) => {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                "request body is not valid UTF-8",
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
    };
    let root = match parse_json(body_str) {
        Ok(v) => v,
        Err(e) => {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                &format!("invalid JSON body: {e}"),
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
    };

    let prompt_val = match root.get("prompt") {
        Some(v) => v,
        None => {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                "missing required field `prompt`",
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
    };
    let prompts = match parse_prompt_list(prompt_val, &state.tokenizer) {
        Ok(p) => p,
        Err(msg) => {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                &msg,
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
    };

    let params = parse_gen_params(&root, state.default_max_tokens, false);
    for (_, pt) in &prompts {
        if pt.is_empty() {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                "prompt must contain at least 1 token",
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
        if pt.len() >= meta.max_seq {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                &format!(
                    "prompt length {} exceeds server max_seq {}",
                    pt.len(),
                    meta.max_seq
                ),
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
    }

    let req_id = next_req_id("cmpl");
    let created = now_unix();
    let model_id = meta.model_id.clone();

    if params.stream {
        if prompts.len() != 1 {
            write_openai_error(
                stream,
                400,
                "Bad Request",
                "invalid_request_error",
                "streaming completions supports a single prompt per request",
                keep_alive,
            )?;
            return Ok(keep_alive);
        }
        let (prompt_str, prompt_tokens) = &prompts[0];
        write_sse_headers(stream)?;
        let p_tok = prompt_tokens.len();
        let mut total_c_tok = 0usize;

        for choice_idx in 0..params.n {
            let mut c_params = params.clone();
            c_params.sampler.seed = params.sampler.seed.wrapping_add(choice_idx as u64);

            if c_params.echo {
                let echo_chunk = format!(
                    "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"text\":{},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    json_escape(&req_id),
                    created,
                    json_escape(&model_id),
                    json_escape(prompt_str)
                );
                write_sse_event(stream, &echo_chunk)?;
            }

            let mut stream_err: Option<io::Error> = None;
            let rx = state.submit(prompt_tokens.clone(), c_params);
            let outcome = drain_generation_stream(rx, |delta, _| {
                let chunk = format!(
                    "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"text\":{},\"logprobs\":null,\"finish_reason\":null}}]}}",
                    json_escape(&req_id),
                    created,
                    json_escape(&model_id),
                    json_escape(delta)
                );
                if let Err(e) = write_sse_event(stream, &chunk) {
                    stream_err = Some(e);
                    return Err(io::Error::new(io::ErrorKind::BrokenPipe, "sse write failed"));
                }
                Ok(())
            });

            if let Some(e) = stream_err {
                return Err(e);
            }
            match outcome {
                Ok(res) => {
                    total_c_tok += res.completion_tokens;
                    let is_last_choice = choice_idx + 1 == params.n;
                    let usage_part = if is_last_choice && params.include_usage {
                        format!(
                            ",\"usage\":{{\"prompt_tokens\":{p_tok},\"completion_tokens\":{total_c_tok},\"total_tokens\":{}}}",
                            p_tok + total_c_tok
                        )
                    } else {
                        String::new()
                    };
                    let final_chunk = format!(
                        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":{choice_idx},\"text\":\"\",\"logprobs\":null,\"finish_reason\":{}}}]{}}}",
                        json_escape(&req_id),
                        created,
                        json_escape(&model_id),
                        json_escape(res.finish_reason),
                        usage_part
                    );
                    write_sse_event(stream, &final_chunk)?;
                }
                Err(msg) => {
                    let err_chunk = format!(
                        "{{\"error\":{{\"message\":{},\"type\":\"server_error\"}}}}",
                        json_escape(&msg)
                    );
                    let _ = write_sse_event(stream, &err_chunk);
                    write_sse_event(stream, "[DONE]")?;
                    return Ok(false);
                }
            }
        }
        write_sse_event(stream, "[DONE]")?;
        Ok(false)
    } else {
        let mut choices_json = Vec::with_capacity(prompts.len() * params.n);
        let mut total_prompt_tokens = 0usize;
        let mut total_comp_tokens = 0usize;
        let mut total_prefill_ms = 0.0f64;
        let mut total_decode_ms = 0.0f64;
        let mut total_cached = 0usize;

        // Submit all prompt x choice sub-requests simultaneously so they pack & batch together!
        let mut pending_rxs: Vec<(usize, usize, usize, mpsc::Receiver<StreamEvent>)> =
            Vec::with_capacity(prompts.len() * params.n);
        for (p_idx, (_, prompt_tokens)) in prompts.iter().enumerate() {
            total_prompt_tokens += prompt_tokens.len();
            for c in 0..params.n {
                let choice_idx = p_idx * params.n + c;
                let mut c_params = params.clone();
                c_params.sampler.seed = params.sampler.seed.wrapping_add(c as u64);
                let rx = state.submit(prompt_tokens.clone(), c_params);
                pending_rxs.push((p_idx, c, choice_idx, rx));
            }
        }

        for (p_idx, c, choice_idx, rx) in pending_rxs {
            let prompt_str = &prompts[p_idx].0;
            match drain_generation_stream(rx, |_, _| Ok(())) {
                Ok(res) => {
                    total_comp_tokens += res.completion_tokens;
                    total_prefill_ms += res.prefill_ms;
                    total_decode_ms += res.decode_ms;
                    if c == 0 {
                        total_cached += res.cached_prompt_tokens;
                    }

                    let text = if params.echo {
                        format!("{}{}", prompt_str, res.text)
                    } else {
                        res.text.clone()
                    };
                    let lp_json = if params.logprobs_k > 0 {
                        format_completion_logprobs_json(&res, params.echo)
                    } else {
                        "null".to_string()
                    };
                    choices_json.push(format!(
                        "{{\"index\":{choice_idx},\"text\":{},\"logprobs\":{},\"finish_reason\":{}}}",
                        json_escape(&text),
                        lp_json,
                        json_escape(res.finish_reason),
                    ));
                }
                Err(msg) => {
                    write_openai_error(
                        stream,
                        400,
                        "Bad Request",
                        "invalid_request_error",
                        &msg,
                        keep_alive,
                    )?;
                    return Ok(keep_alive);
                }
            }
        }

        let pref_tps = if total_prefill_ms > 0.0 {
            (total_prompt_tokens.saturating_sub(total_cached)) as f64 / (total_prefill_ms / 1000.0)
        } else {
            0.0
        };
        let dec_tps = if total_decode_ms > 0.0 {
            total_comp_tokens as f64 / (total_decode_ms / 1000.0)
        } else {
            0.0
        };

        let body = format!(
            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{}],\"usage\":{{\"prompt_tokens\":{total_prompt_tokens},\"completion_tokens\":{total_comp_tokens},\"total_tokens\":{}}},\"timings\":{{\"backend\":{},\"act_qmax\":{},\"kv_cap\":{},\"cached_prompt_tokens\":{total_cached},\"prefill_ms\":{:.2},\"prefill_tok_s\":{:.1},\"decode_ms\":{:.2},\"decode_tok_s\":{:.1}}}}}",
            json_escape(&req_id),
            created,
            json_escape(&model_id),
            choices_json.join(","),
            total_prompt_tokens + total_comp_tokens,
            json_escape(&meta.backend_name),
            meta.act_qmax,
            meta.kv_cap.load(Ordering::Relaxed),
            total_prefill_ms,
            pref_tps,
            total_decode_ms,
            dec_tps,
        );
        write_json_response(stream, 200, "OK", &body, keep_alive)?;
        Ok(keep_alive)
    }
}

fn check_auth(req: &HttpRequest, expected_key: &Option<String>) -> bool {
    let Some(expected) = expected_key else {
        return true;
    };
    if req.path == "/health" {
        return true;
    }
    match req.headers.get("authorization") {
        Some(val) => {
            let token = val
                .strip_prefix("Bearer ")
                .or_else(|| val.strip_prefix("bearer "))
                .unwrap_or(val.as_str())
                .trim();
            token == expected.as_str()
        }
        None => false,
    }
}

/// Handle a single TCP connection with HTTP/1.1 Keep-Alive.
/// Lock-free endpoints (`/health`, `/v1/models`, `OPTIONS`) respond immediately, and
/// `/v1/chat/completions` + `/v1/completions` enqueue into the continuous-batching
/// scheduler without holding any global inference lock.
pub fn handle_connection(mut stream: TcpStream, state: Arc<ServerState>) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(60)));
    let _ = stream.set_nodelay(true);
    let Ok(read_stream) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(read_stream);
    let meta = &state.meta;

    for req_idx in 0..1000usize {
        let req = match read_http_request(&mut reader, &mut stream) {
            Ok(Some(r)) => r,
            Ok(None) => return,
            Err(e) => {
                // Idle keep-alive timeout after servicing >=1 request is normal EOF
                if req_idx > 0
                    && matches!(
                        e.kind(),
                        io::ErrorKind::WouldBlock
                            | io::ErrorKind::TimedOut
                            | io::ErrorKind::ConnectionReset
                            | io::ErrorKind::UnexpectedEof
                    )
                {
                    return;
                }
                let _ = write_openai_error(
                    &mut stream,
                    400,
                    "Bad Request",
                    "invalid_request_error",
                    &format!("malformed HTTP request: {e}"),
                    false,
                );
                return;
            }
        };

        if req.method == "OPTIONS" {
            if write_cors_preflight(&mut stream, req.keep_alive).is_err() || !req.keep_alive {
                return;
            }
            continue;
        }

        if !check_auth(&req, &meta.api_key) {
            let _ = write_openai_error(
                &mut stream,
                401,
                "Unauthorized",
                "authentication_error",
                "invalid or missing Bearer API key",
                req.keep_alive,
            );
            if !req.keep_alive {
                return;
            }
            continue;
        }

        let t0 = Instant::now();
        let res: io::Result<bool> = match (req.method.as_str(), req.path.as_str()) {
            ("GET", "/health") | ("GET", "/") => {
                handle_health(&mut stream, meta, req.keep_alive).map(|_| req.keep_alive)
            }
            ("GET", "/v1/models") | ("GET", "/models") => {
                handle_models(&mut stream, meta, req.keep_alive).map(|_| req.keep_alive)
            }
            ("GET", p) if p.starts_with("/v1/models/") => {
                handle_models(&mut stream, meta, req.keep_alive).map(|_| req.keep_alive)
            }
            ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
                handle_chat_completions(&mut stream, &state, &req.body, req.keep_alive)
            }
            ("POST", "/v1/completions") | ("POST", "/completions") => {
                handle_completions(&mut stream, &state, &req.body, req.keep_alive)
            }
            _ => write_openai_error(
                &mut stream,
                404,
                "Not Found",
                "invalid_request_error",
                &format!("unknown endpoint {} {}", req.method, req.path),
                req.keep_alive,
            )
            .map(|_| req.keep_alive),
        };

        match res {
            Ok(stay_open) => {
                eprintln!(
                    "[serve] {} {} ({:.1} ms)",
                    req.method,
                    req.path,
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                if !stay_open {
                    return;
                }
            }
            Err(e) => {
                eprintln!("[serve] {} {} error: {e}", req.method, req.path);
                return;
            }
        }
    }
}

/// Bind TCP socket and run the continuous-batching HTTP/1.1 Keep-Alive OpenAI inference server.
pub fn run_server(engine: InferenceEngine, cfg: &ServerConfig) -> Result<(), String> {
    let bind_addr = format!("{}:{}", cfg.host, cfg.port);
    let listener = TcpListener::bind(&bind_addr)
        .map_err(|e| format!("failed to bind {bind_addr}: {e}"))?;
    let actual_addr = listener
        .local_addr()
        .map(|a| a.to_string())
        .unwrap_or(bind_addr);

    let scheduler = BatchScheduler::start(engine, cfg.api_key.clone());
    let state = scheduler.state();
    let meta = &state.meta;

    eprintln!("================================================================");
    eprintln!("Twindragon OpenAI-Compatible Inference Server (Continuous Batching)");
    eprintln!("  Listening : http://{actual_addr}");
    eprintln!("  Model ID  : {}", meta.model_id);
    eprintln!(
        "  Backend   : {} ({} layers, d={}, vocab={}, {:.2} bpw, {:.1} MB body, KV={} {}/{}, slots={}, kv_budget_mb={}, act_qmax={}, reasoning={})",
        meta.backend_name,
        meta.num_layers,
        meta.hidden_size,
        meta.vocab_size,
        meta.body_bpw,
        meta.body_mb,
        meta.kv_label,
        meta.kv_cap.load(Ordering::Relaxed),
        meta.max_seq,
        meta.max_batch_slots,
        meta.kv_budget_mb,
        meta.act_qmax,
        meta.reasoning_parser,
    );
    eprintln!("  Endpoints :");
    eprintln!("    GET  http://{actual_addr}/health        (lock-free)");
    eprintln!("    GET  http://{actual_addr}/v1/models     (lock-free)");
    eprintln!("    POST http://{actual_addr}/v1/chat/completions");
    eprintln!("    POST http://{actual_addr}/v1/completions");
    eprintln!("================================================================");

    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let st = Arc::clone(&state);
                std::thread::spawn(move || handle_connection(stream, st));
            }
            Err(e) => eprintln!("[serve] accept error: {e}"),
        }
    }
    drop(scheduler);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{ModelConfig, QuantProfile, RopeScaling};
    use std::thread;

    fn send_http(addr: &str, raw_req: &str) -> String {
        let mut s = TcpStream::connect(addr).expect("connect failed");
        // Ensure single-shot helper requests `Connection: close` so `read_to_string` finishes promptly
        let req = if raw_req.to_ascii_lowercase().contains("connection:") {
            raw_req.to_string()
        } else if let Some((head, body)) = raw_req.split_once("\r\n\r\n") {
            format!("{head}\r\nConnection: close\r\n\r\n{body}")
        } else {
            raw_req.to_string()
        };
        s.write_all(req.as_bytes()).expect("write failed");
        s.flush().expect("flush failed");
        let mut resp = String::new();
        s.read_to_string(&mut resp).expect("read failed");
        resp
    }

    fn read_one_http_response(reader: &mut BufReader<TcpStream>) -> (String, String) {
        let mut headers = String::new();
        let mut content_len = 0usize;
        loop {
            let mut line = String::new();
            let n = reader.read_line(&mut line).expect("read_line");
            assert!(n > 0, "unexpected EOF reading HTTP response headers");
            if let Some((k, v)) = line.trim().split_once(':') {
                if k.eq_ignore_ascii_case("content-length") {
                    content_len = v.trim().parse().unwrap_or(0);
                }
            }
            headers.push_str(&line);
            if line == "\r\n" || line == "\n" {
                break;
            }
        }
        let mut body = vec![0u8; content_len];
        if content_len > 0 {
            reader.read_exact(&mut body).expect("read_exact body");
        }
        (headers, String::from_utf8(body).expect("utf8 body"))
    }

    #[test]
    fn verify_qwen3_think_reasoning_parsers() {
        // Non-streaming split
        let (r, c) = split_think_content("<think>\nstep 1 + step 2\n</think>\n\nFinal answer: 42");
        assert_eq!(r.as_deref(), Some("step 1 + step 2"));
        assert_eq!(c, "Final answer: 42");

        let (r2, c2) = split_think_content("<think>cut off mid thought");
        assert_eq!(r2.as_deref(), Some("cut off mid thought"));
        assert_eq!(c2, "");

        let (r3, c3) = split_think_content("Plain answer without think tags.");
        assert_eq!(r3, None);
        assert_eq!(c3, "Plain answer without think tags.");

        // Streaming splitter fed 1 character at a time (worst-case tag splitting)
        let full = "<think>\nFirst check 2+2=4.\n</think>\n\nThe answer is 4.";
        let mut sp = ThinkStreamSplitter::new();
        let mut reasoning = String::new();
        let mut content = String::new();
        for ch in full.chars() {
            let mut buf = [0u8; 4];
            let s = ch.encode_utf8(&mut buf);
            for (is_r, text) in sp.push(s) {
                if is_r {
                    reasoning.push_str(&text);
                } else {
                    content.push_str(&text);
                }
            }
        }
        for (is_r, text) in sp.finish() {
            if is_r {
                reasoning.push_str(&text);
            } else {
                content.push_str(&text);
            }
        }
        assert_eq!(reasoning.trim(), "First check 2+2=4.");
        assert_eq!(content, "The answer is 4.");
        assert!(!reasoning.contains("<think>") && !reasoning.contains("</think>"));
        assert!(!content.contains("<think>") && !content.contains("</think>"));

        // Streaming splitter when no <think> tag appears
        let mut sp2 = ThinkStreamSplitter::new();
        let mut out2 = String::new();
        for piece in ["<not", " a think>", " ok"] {
            for (is_r, text) in sp2.push(piece) {
                assert!(!is_r, "unexpected reasoning chunk: {text}");
                out2.push_str(&text);
            }
        }
        for (is_r, text) in sp2.finish() {
            assert!(!is_r);
            out2.push_str(&text);
        }
        assert_eq!(out2, "<not a think> ok");
    }

    #[test]
    fn openai_server_end_to_end_cpu_moe_keepalive_and_lockfree_health() {
        let cfg_m = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let model = RuntimeModel::new_synthetic(cfg_m, 64, QuantProfile::H4DotA7, 0xCAFE);
        let scfg = ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            model_id: "twindragon-test-moe".to_string(),
            max_seq: 64,
            kv_prec: KvPrecision::F16,
            threads: 2,
            use_gpu: false,
            api_key: None,
            default_max_tokens: 8,
            act_qmax: Some(63),
            reasoning_parser: ReasoningParser::Qwen3,
            ..ServerConfig::default()
        };
        let engine = InferenceEngine::new(
            model,
            TokenizerKind::Synthetic { vocab_size: 64 },
            &scfg,
        )
        .expect("engine init");
        let scheduler = BatchScheduler::start(engine, scfg.api_key.clone());
        let state = scheduler.state();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap().to_string();

        // Accept 7 connections concurrently on worker threads
        let state_srv = Arc::clone(&state);
        let server_handle = thread::spawn(move || {
            let mut workers = Vec::new();
            for stream in listener.incoming().take(7) {
                let st = Arc::clone(&state_srv);
                workers.push(thread::spawn(move || handle_connection(stream.unwrap(), st)));
            }
            for w in workers {
                w.join().expect("worker panicked");
            }
        });

        // 1. Lock-free /health & /v1/models succeed immediately with continuous batching telemetry!
        {
            let r_busy = send_http(&addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
            assert!(r_busy.starts_with("HTTP/1.1 200 OK"), "lock-free health blocked: {r_busy}");
            let j_busy = parse_json(r_busy.split("\r\n\r\n").nth(1).unwrap()).expect("bad health json");
            assert_eq!(j_busy.get("status").and_then(|v| v.as_str()), Some("ok"));
            assert_eq!(j_busy.get("act_qmax").and_then(|v| v.as_usize()), Some(63));
            assert_eq!(j_busy.get("reasoning_parser").and_then(|v| v.as_str()), Some("qwen3"));
            assert_eq!(j_busy.get("max_batch_slots").and_then(|v| v.as_usize()), Some(32));
        }

        // 2. HTTP/1.1 Keep-Alive: send 2 requests over ONE persistent TCP socket!
        {
            let mut sock = TcpStream::connect(&addr).expect("keep-alive connect");
            let mut reader = BufReader::new(sock.try_clone().unwrap());

            sock.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: keep-alive\r\n\r\n")
                .unwrap();
            sock.flush().unwrap();
            let (h1, b1) = read_one_http_response(&mut reader);
            assert!(h1.starts_with("HTTP/1.1 200 OK"), "ka req1 failed: {h1}");
            assert!(h1.to_ascii_lowercase().contains("connection: keep-alive"), "missing keep-alive header: {h1}");
            assert!(b1.contains("twindragon-test-moe"));

            sock.write_all(b"GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
                .unwrap();
            sock.flush().unwrap();
            let (h2, b2) = read_one_http_response(&mut reader);
            assert!(h2.starts_with("HTTP/1.1 200 OK"), "ka req2 failed: {h2}");
            let j2 = parse_json(&b2).expect("bad models json");
            assert_eq!(j2.get("object").and_then(|v| v.as_str()), Some("list"));
        }

        // 3. POST /v1/chat/completions (non-streaming, with reasoning_content field present)
        let b3 = r#"{"model":"twindragon-test-moe","messages":[{"role":"user","content":"hello"}],"max_tokens":5,"temperature":0.0}"#;
        let r3 = send_http(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b3.len(),
                b3
            ),
        );
        assert!(r3.starts_with("HTTP/1.1 200 OK"), "chat failed: {r3}");
        let j3 = parse_json(r3.split("\r\n\r\n").nth(1).unwrap()).expect("bad chat json");
        assert_eq!(j3.get("object").and_then(|v| v.as_str()), Some("chat.completion"));
        let msg3 = j3
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|a| a.first())
            .and_then(|c| c.get("message"))
            .expect("missing message");
        assert!(msg3.get("reasoning_content").is_some(), "missing reasoning_content field");
        let comp_toks = j3
            .get("usage")
            .and_then(|u| u.get("completion_tokens"))
            .and_then(|v| v.as_usize())
            .unwrap();
        assert!(comp_toks >= 1 && comp_toks <= 5);

        // 4. POST /v1/chat/completions (streaming SSE)
        let b4 = r#"{"model":"twindragon-test-moe","messages":[{"role":"user","content":"hello"}],"max_tokens":4,"temperature":0.0,"stream":true}"#;
        let r4 = send_http(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b4.len(),
                b4
            ),
        );
        assert!(r4.contains("text/event-stream"), "missing SSE header: {r4}");
        assert!(r4.contains("chat.completion.chunk"), "missing SSE chunk: {r4}");
        assert!(r4.contains("data: [DONE]"), "missing SSE DONE: {r4}");

        // 5. POST /v1/completions with echo=true, logprobs=2, max_tokens=0 (exact lm-eval protocol!)
        let b5 = r#"{"model":"twindragon-test-moe","prompt":[2,5,9,13],"max_tokens":0,"echo":true,"logprobs":2}"#;
        let r5 = send_http(
            &addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b5.len(),
                b5
            ),
        );
        assert!(r5.starts_with("HTTP/1.1 200 OK"), "completions logprobs failed: {r5}");
        let j5 = parse_json(r5.split("\r\n\r\n").nth(1).unwrap()).expect("bad cmpl json");
        let lps = j5
            .get("choices")
            .and_then(|c| c.as_arr())
            .and_then(|a| a.first())
            .and_then(|c| c.get("logprobs"))
            .and_then(|l| l.get("token_logprobs"))
            .and_then(|a| a.as_arr())
            .expect("missing token_logprobs");
        assert_eq!(lps.len(), 4);
        assert!(matches!(lps[0], Json::Null));
        for idx in 1..4 {
            let lp = lps[idx].as_f64().expect("expected numeric logprob");
            assert!(lp <= 0.0 && lp.is_finite(), "invalid logprob {lp}");
        }

        // 6. OPTIONS CORS preflight
        let r6 = send_http(&addr, "OPTIONS /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r6.starts_with("HTTP/1.1 204"), "cors preflight failed: {r6}");

        // 7. Unknown endpoint -> 404
        let r7 = send_http(&addr, "GET /does-not-exist HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r7.starts_with("HTTP/1.1 404"), "expected 404: {r7}");

        server_handle.join().expect("server thread panicked");
    }

    #[cfg(any(target_os = "macos", twindragon_cuda))]
    #[test]
    fn openai_server_end_to_end_metal_gpu_moe() {
        let cfg_m = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: 128,
            vocab_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let bf16 = RuntimeModel::new_synthetic(cfg_m, 64, QuantProfile::Bf16, 0xBEEF);
        let model = bf16.quantize_from_bf16(QuantProfile::MoeH34, 2);
        let scfg = ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            model_id: "twindragon-metal-moe".to_string(),
            max_seq: 64,
            kv_prec: KvPrecision::F16,
            gpu_kv_mode: MetalKvMode::RhtQ4,
            threads: 2,
            use_gpu: true,
            api_key: Some("secret-token".to_string()),
            default_max_tokens: 12,
            act_qmax: Some(63),
            reasoning_parser: ReasoningParser::Auto,
            spec_ngram: true,
            spec_len: 3,
            ..ServerConfig::default()
        };
        let engine = match InferenceEngine::new(
            model,
            TokenizerKind::Synthetic { vocab_size: 64 },
            &scfg,
        ) {
            Ok(e) => e,
            Err(e) if e.contains("No NVIDIA CUDA GPU") || e.contains("No Metal") => {
                eprintln!("skipping openai_server_end_to_end_metal_gpu_moe: {e}");
                return;
            }
            Err(e) => panic!("metal engine init: {e}"),
        };
        let scheduler = BatchScheduler::start(engine, scfg.api_key.clone());
        let state = scheduler.state();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap().to_string();

        let state_srv = Arc::clone(&state);
        let server_handle = thread::spawn(move || {
            let mut workers = Vec::new();
            for stream in listener.incoming().take(4) {
                let st = Arc::clone(&state_srv);
                workers.push(thread::spawn(move || handle_connection(stream.unwrap(), st)));
            }
            for w in workers {
                w.join().expect("metal worker panicked");
            }
        });

        // 0. /health reports actual GPU KV mode (RHT-Q4, not hardcoded F16)
        let r0 = send_http(&addr, "GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r0.starts_with("HTTP/1.1 200 OK"), "health failed: {r0}");
        let j0 = parse_json(r0.split("\r\n\r\n").nth(1).unwrap()).expect("bad health json");
        assert_eq!(j0.get("kv_cache").and_then(|v| v.as_str()), Some("RHT-Q4"));

        // 1. Auth rejection (401)
        let r1 = send_http(&addr, "GET /v1/models HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r1.starts_with("HTTP/1.1 401"), "expected 401: {r1}");

        // 2. Authenticated streaming Metal GPU greedy chat completion (exercises batched/spec GPU decode)
        let b2 = r#"{"model":"twindragon-metal-moe","messages":[{"role":"user","content":"hi"}],"max_tokens":10,"temperature":0.0,"stream":true}"#;
        let r2 = send_http(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b2.len(),
                b2
            ),
        );
        assert!(r2.contains("text/event-stream"), "metal SSE failed: {r2}");
        assert!(r2.contains("data: [DONE]"), "metal SSE DONE missing: {r2}");

        // 3. Authenticated echo+logprobs on Metal GPU with act_qmax=63 verified in timings
        let b3 = r#"{"model":"twindragon-metal-moe","prompt":[2,6,10],"max_tokens":0,"echo":true,"logprobs":1}"#;
        let r3 = send_http(
            &addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nAuthorization: Bearer secret-token\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b3.len(),
                b3
            ),
        );
        assert!(r3.starts_with("HTTP/1.1 200 OK"), "metal logprobs failed: {r3}");
        let j3 = parse_json(r3.split("\r\n\r\n").nth(1).unwrap()).expect("bad json");
        let expected_backend = if cfg!(target_os = "macos") { "metal" } else { "cuda" };
        assert_eq!(
            j3.get("timings").and_then(|t| t.get("backend")).and_then(|v| v.as_str()),
            Some(expected_backend)
        );
        assert_eq!(
            j3.get("timings").and_then(|t| t.get("act_qmax")).and_then(|v| v.as_usize()),
            Some(63)
        );

        server_handle.join().expect("server thread panicked");
    }

    #[test]
    fn verify_tool_call_parsing_and_stream_filter() {
        let raw = "Sure, checking weather.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Boston\",\"unit\":\"F\"}}\n</tool_call>\n<tool_call>{\"name\":\"get_time\",\"arguments\":\"{\\\"tz\\\":\\\"EST\\\"}\"}</tool_call>";
        let (vis, calls) = parse_tool_calls(raw);
        assert_eq!(vis, "Sure, checking weather.");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1, r#"{"city":"Boston","unit":"F"}"#);
        assert_eq!(calls[1].0, "get_time");
        assert_eq!(calls[1].1, r#"{"tz":"EST"}"#);

        // Stream filter fed 1 char at a time suppresses <tool_call> blocks completely
        let mut tf = ToolCallStreamFilter::new();
        let mut streamed = String::new();
        for ch in raw.chars() {
            let mut buf = [0u8; 4];
            streamed.push_str(&tf.push(ch.encode_utf8(&mut buf)));
        }
        streamed.push_str(&tf.finish());
        assert_eq!(streamed.trim(), "Sure, checking weather.");
        assert!(!streamed.contains("<tool_call>"));
        assert!(!streamed.contains("get_weather"));
    }

    #[test]
    fn openai_server_pre_sse_validation_chunked_penalties_n_choices_and_tools() {
        let cfg_m = ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 1,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 64,
            rms_norm_eps: 1e-5,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            ..Default::default()
        };
        let model = RuntimeModel::new_synthetic(cfg_m, 1024, QuantProfile::H4DotA7, 0x1234);
        let scfg = ServerConfig {
            host: "127.0.0.1".to_string(),
            port: 0,
            model_id: "twindragon-spec-test".to_string(),
            max_seq: 1024,
            kv_prec: KvPrecision::F16,
            threads: 2,
            use_gpu: false,
            default_max_tokens: 6,
            ..ServerConfig::default()
        };
        let engine = InferenceEngine::new(
            model,
            TokenizerKind::Synthetic { vocab_size: 64 },
            &scfg,
        )
        .expect("engine init");
        let scheduler = BatchScheduler::start(engine, None);
        let state = scheduler.state();

        let listener = TcpListener::bind("127.0.0.1:0").expect("bind ephemeral");
        let addr = listener.local_addr().unwrap().to_string();

        let state_srv = Arc::clone(&state);
        let server_handle = thread::spawn(move || {
            let mut workers = Vec::new();
            for stream in listener.incoming().take(6) {
                let st = Arc::clone(&state_srv);
                workers.push(thread::spawn(move || handle_connection(stream.unwrap(), st)));
            }
            for w in workers {
                w.join().expect("worker panicked");
            }
        });

        // 1. Pre-SSE HTTP 400 on over-length streaming chat prompt (NOT HTTP 200 SSE!)
        let long_msg = "x".repeat(1100);
        let b1 = format!(
            r#"{{"model":"twindragon-spec-test","messages":[{{"role":"user","content":"{long_msg}"}}],"stream":true}}"#
        );
        let r1 = send_http(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b1.len(),
                b1
            ),
        );
        assert!(r1.starts_with("HTTP/1.1 400 Bad Request"), "expected pre-SSE 400 on chat: {r1}");
        assert!(!r1.contains("text/event-stream"), "should not start SSE on 400: {r1}");

        // 2. Pre-SSE HTTP 400 on over-length streaming /v1/completions
        let b2 = format!(
            r#"{{"model":"twindragon-spec-test","prompt":"{long_msg}","stream":true}}"#
        );
        let r2 = send_http(
            &addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b2.len(),
                b2
            ),
        );
        assert!(r2.starts_with("HTTP/1.1 400 Bad Request"), "expected pre-SSE 400 on completions: {r2}");

        // 3. Transfer-Encoding: chunked request body
        let chunk_body = r#"{"model":"twindragon-spec-test","prompt":"hi","max_tokens":3,"temperature":0.0}"#;
        let mid = chunk_body.len() / 2;
        let p1 = &chunk_body[..mid];
        let p2 = &chunk_body[mid..];
        let chunked_req = format!(
            "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{:x}\r\n{}\r\n{:x}\r\n{}\r\n0\r\n\r\n",
            p1.len(),
            p1,
            p2.len(),
            p2
        );
        let r3 = send_http(&addr, &chunked_req);
        assert!(r3.starts_with("HTTP/1.1 200 OK"), "chunked request failed: {r3}");

        // 4. n=2 choices + presence_penalty + frequency_penalty on /v1/chat/completions
        let b4 = r#"{"model":"twindragon-spec-test","messages":[{"role":"user","content":"hi"}],"max_tokens":4,"temperature":0.8,"n":2,"presence_penalty":0.5,"frequency_penalty":0.3,"response_format":{"type":"json_object"}}"#;
        let r4 = send_http(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b4.len(),
                b4
            ),
        );
        assert!(r4.starts_with("HTTP/1.1 200 OK"), "n=2 chat failed: {r4}");
        let j4 = parse_json(r4.split("\r\n\r\n").nth(1).unwrap()).expect("bad json");
        let choices4 = j4.get("choices").and_then(|c| c.as_arr()).expect("choices");
        assert_eq!(choices4.len(), 2);
        assert_eq!(choices4[0].get("index").and_then(|v| v.as_usize()), Some(0));
        assert_eq!(choices4[1].get("index").and_then(|v| v.as_usize()), Some(1));

        // 5. n=2 choices on /v1/completions
        let b5 = r#"{"model":"twindragon-spec-test","prompt":"ab","max_tokens":3,"temperature":0.7,"n":2}"#;
        let r5 = send_http(
            &addr,
            &format!(
                "POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b5.len(),
                b5
            ),
        );
        assert!(r5.starts_with("HTTP/1.1 200 OK"), "n=2 completions failed: {r5}");
        let j5 = parse_json(r5.split("\r\n\r\n").nth(1).unwrap()).expect("bad json");
        let choices5 = j5.get("choices").and_then(|c| c.as_arr()).expect("choices");
        assert_eq!(choices5.len(), 2);

        // 6. OpenAI `tools` + `role: "tool"` message accepted on /v1/chat/completions
        let b6 = r#"{"model":"twindragon-spec-test","messages":[{"role":"user","content":"weather?"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"NYC\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"72F"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather"}}],"max_tokens":3,"temperature":0.0}"#;
        let r6 = send_http(
            &addr,
            &format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                b6.len(),
                b6
            ),
        );
        assert!(r6.starts_with("HTTP/1.1 200 OK"), "tools chat failed: {r6}");

        server_handle.join().expect("server thread panicked");
    }

    #[test]
    fn verify_tools_python_json_order_and_spacing() {
        let req = r#"{"model":"x","tools":[{"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}],"messages":[]}"#;
        let tools = extract_top_level_array_python_json(req, "tools").expect("tools array");
        assert_eq!(tools.len(), 1);
        assert_eq!(
            tools[0],
            r#"{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}"#
        );
    }
}

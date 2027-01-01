// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Streaming HuggingFace Downloader & On-The-Fly Quantizer (`stream_dl`).
//!
//! Downloads safetensors shards over HTTP(S) directly into RAM one tensor at a time,
//! overlaps network streaming with multi-threaded H-Twist quantization via a bounded
//! channel, and writes native `.fspr` v4 checkpoints with **zero BF16 weight bytes ever
//! touching disk**!
//!
//! - Zero external Cargo dependencies: uses system `curl` for HTTPS (TLS/HTTP2/redirects)
//!   and native `std::net::TcpStream` for local `http://` mirrors/tests.
//! - Supports both single-file (`model.safetensors`) and sharded (`model.safetensors.index.json`)
//!   Dense & MoE repositories (Llama-3, Qwen2/3, Qwen3-MoE, OLMoE, Mixtral).
//! - Produces `.fspr` v4 checkpoints **byte-for-byte identical** to offline
//!   `quantize_hf_streaming_to_fspr`.

use crate::bpe::BpeTokenizer;
use crate::engine::{
    ExpertMlp, LayerMlp, LinearWeight, ModelConfig, MoeBlock, QuantProfile, RuntimeModel,
    TransformerLayer,
};
use crate::format::{apply_qmax_to_layer, apply_qmax_to_linear, write_fspr_v3_header, write_layer};
use crate::gguf::{
    build_gguf_kvs, ggml_ftype_for_profile, infer_gguf_arch, plan_gguf_tensors,
    write_layer_to_gguf, CheckpointFormat, GgufModelMetadata, GgufStreamWriter, ImatrixTable,
};
use twindragon_core::TD_RHT64_SIGN_MASK;
use crate::json::parse_json;
use crate::safetensors::{bf16_to_f32, f32_to_bf16, DType};
use twindragon_kernels::q4k_baseline::f16_to_f32;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdout, Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc};
use std::time::Instant;

/// Options for streaming download + on-the-fly quantization.
#[derive(Clone, Debug)]
pub struct StreamQuantOptions {
    /// HuggingFace repo ID (`Qwen/Qwen3-0.6B`), `hf://...`, or direct `http(s)://...` base URL.
    pub source: String,
    /// Git revision / branch on HuggingFace (default: `"main"`).
    pub revision: String,
    /// Optional HF Bearer token (falls back to `$HF_TOKEN`, `$HUGGING_FACE_HUB_TOKEN`, `~/.cache/huggingface/token`).
    pub hf_token: Option<String>,
    /// Quantization profile (`None` => auto-select `moe-h34` for MoE, `h4-dot` for Dense).
    pub profile: Option<QuantProfile>,
    /// CPU threads for H-Twist quantization.
    pub threads: usize,
    /// Also save sibling `tokenizer.json` / `tokenizer_config.json` next to `out_path` (default: `true`).
    pub download_tokenizer: bool,
    /// Max in-flight raw tensors buffered between downloader and quantizer (default: `3`).
    pub queue_depth: usize,
    /// Optional local path or HTTP(S) URL to a precomputed `llama.cpp` `.imatrix` GGUF or `.dat`
    /// importance matrix. When `None`, `pull` performs **zero-calibration (data-free)** PTQ.
    pub imatrix_path: Option<String>,
}

impl StreamQuantOptions {
    pub fn new(source: impl Into<String>, threads: usize) -> Self {
        Self {
            source: source.into(),
            revision: "main".to_string(),
            hf_token: None,
            profile: None,
            threads: threads.max(1),
            download_tokenizer: true,
            queue_depth: 3,
            imatrix_path: None,
        }
    }
}

/// Summary statistics returned by `stream_download_and_quantize`.
#[derive(Clone, Debug)]
pub struct StreamQuantStats {
    pub profile: QuantProfile,
    pub num_layers: usize,
    pub bytes_downloaded: u64,
    pub fspr_bytes: u64,
    pub body_bytes: usize,
    pub body_weights: usize,
    pub active_bytes: usize,
    pub elapsed_secs: f64,
    pub tokenizer_path: Option<PathBuf>,
    pub imatrix_used: bool,
}

/// Resolve an HF repo ID / URL into a base URL where `<base>/<filename>` fetches raw files.
pub fn resolve_base_url(source: &str, revision: &str) -> String {
    let s = source.trim().trim_end_matches('/');
    if s.starts_with("http://") {
        return s.to_string();
    }
    if let Some(rest) = s.strip_prefix("hf://") {
        let repo = rest.trim_matches('/');
        return format!("https://huggingface.co/{repo}/resolve/{revision}");
    }
    if let Some(rest) = s.strip_prefix("https://huggingface.co/") {
        if rest.contains("/resolve/") {
            return s.to_string();
        }
        let repo = rest.trim_matches('/');
        return format!("https://huggingface.co/{repo}/resolve/{revision}");
    }
    if s.starts_with("https://") {
        return s.to_string();
    }
    format!("https://huggingface.co/{s}/resolve/{revision}")
}

fn discover_hf_token(explicit: &Option<String>) -> Option<String> {
    if let Some(t) = explicit.as_ref().map(|s| s.trim()).filter(|s| !s.is_empty()) {
        return Some(t.to_string());
    }
    for var in ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"] {
        if let Ok(v) = std::env::var(var) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let p = Path::new(&home).join(".cache/huggingface/token");
        if let Ok(v) = fs::read_to_string(p) {
            let t = v.trim();
            if !t.is_empty() {
                return Some(t.to_string());
            }
        }
    }
    None
}

// -----------------------------------------------------------------------------
// Zero-dependency Streaming HTTP Reader (`TcpStream` for http://, `curl` for https://)
// -----------------------------------------------------------------------------

enum HttpStreamInner {
    Curl {
        child: Child,
        reader: BufReader<ChildStdout>,
    },
    PlainHttp {
        reader: BufReader<TcpStream>,
        remaining: Option<u64>,
    },
}

struct HttpStream {
    inner: HttpStreamInner,
    counter: Arc<AtomicU64>,
    url: String,
}

impl HttpStream {
    fn open(url: &str, token: Option<&str>, counter: Arc<AtomicU64>) -> Result<Self, String> {
        if url.starts_with("http://") {
            Self::open_plain_http(url, token, counter)
        } else {
            Self::open_curl(url, token, counter)
        }
    }

    fn open_plain_http(
        url: &str,
        token: Option<&str>,
        counter: Arc<AtomicU64>,
    ) -> Result<Self, String> {
        let rest = url
            .strip_prefix("http://")
            .ok_or_else(|| format!("expected http:// URL, got {url}"))?;
        let (host_port, path) = match rest.find('/') {
            Some(idx) => (&rest[..idx], &rest[idx..]),
            None => (rest, "/"),
        };
        let addr = if host_port.contains(':') {
            host_port.to_string()
        } else {
            format!("{host_port}:80")
        };
        let mut stream =
            TcpStream::connect(&addr).map_err(|e| format!("HTTP connect {addr} failed: {e}"))?;
        let mut req = format!(
            "GET {path} HTTP/1.1\r\nHost: {host_port}\r\nUser-Agent: twindragon-stream/0.2\r\nConnection: close\r\n"
        );
        if let Some(tok) = token {
            req.push_str(&format!("Authorization: Bearer {tok}\r\n"));
        }
        req.push_str("\r\n");
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("HTTP write failed for {url}: {e}"))?;

        let mut reader = BufReader::with_capacity(1 << 20, stream);
        let mut status_line = String::new();
        reader
            .read_line(&mut status_line)
            .map_err(|e| format!("HTTP status read failed for {url}: {e}"))?;
        let status_code: u16 = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let mut content_len: Option<u64> = None;
        let mut location: Option<String> = None;
        loop {
            let mut line = String::new();
            let n = reader
                .read_line(&mut line)
                .map_err(|e| format!("HTTP header read failed for {url}: {e}"))?;
            if n == 0 || line == "\r\n" || line == "\n" {
                break;
            }
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let vv = v.trim();
                if kl == "content-length" {
                    content_len = vv.parse::<u64>().ok();
                } else if kl == "location" {
                    location = Some(vv.to_string());
                }
            }
        }
        if (300..400).contains(&status_code) {
            if let Some(loc) = location {
                return Self::open(&loc, token, counter);
            }
        }
        if status_code != 200 && status_code != 206 {
            return Err(format!("HTTP {status_code} for {url}"));
        }
        Ok(Self {
            inner: HttpStreamInner::PlainHttp {
                reader,
                remaining: content_len,
            },
            counter,
            url: url.to_string(),
        })
    }

    fn open_curl(url: &str, token: Option<&str>, counter: Arc<AtomicU64>) -> Result<Self, String> {
        let mut cmd = Command::new("curl");
        cmd.arg("-sS")
            .arg("-L")
            .arg("--fail")
            .arg("--retry")
            .arg("3")
            .arg("--retry-delay")
            .arg("2")
            .arg("--connect-timeout")
            .arg("20");
        if let Some(tok) = token {
            cmd.arg("-H").arg(format!("Authorization: Bearer {tok}"));
        }
        cmd.arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn curl for {url}: {e}"))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("curl stdout unavailable for {url}"))?;
        Ok(Self {
            inner: HttpStreamInner::Curl {
                child,
                reader: BufReader::with_capacity(1 << 20, stdout),
            },
            counter,
            url: url.to_string(),
        })
    }

    fn finish(mut self) -> Result<(), String> {
        if let HttpStreamInner::Curl { ref mut child, .. } = self.inner {
            let status = child
                .wait()
                .map_err(|e| format!("curl wait failed for {}: {e}", self.url))?;
            if !status.success() {
                let mut err_msg = String::new();
                if let Some(mut se) = child.stderr.take() {
                    let _ = se.read_to_string(&mut err_msg);
                }
                return Err(format!(
                    "curl failed ({}) for {}: {}",
                    status,
                    self.url,
                    err_msg.trim()
                ));
            }
        }
        Ok(())
    }
}

impl Read for HttpStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = match &mut self.inner {
            HttpStreamInner::Curl { reader, .. } => reader.read(buf)?,
            HttpStreamInner::PlainHttp { reader, remaining } => {
                if let Some(rem) = remaining {
                    if *rem == 0 {
                        return Ok(0);
                    }
                    let cap = (*rem).min(buf.len() as u64) as usize;
                    let n = reader.read(&mut buf[..cap])?;
                    *rem = rem.saturating_sub(n as u64);
                    n
                } else {
                    reader.read(buf)?
                }
            }
        };
        if n > 0 {
            self.counter.fetch_add(n as u64, Ordering::Relaxed);
        }
        Ok(n)
    }
}

fn fetch_bytes(url: &str, token: Option<&str>, counter: &Arc<AtomicU64>) -> Result<Vec<u8>, String> {
    let mut stream = HttpStream::open(url, token, Arc::clone(counter))?;
    let mut out = Vec::new();
    stream
        .read_to_end(&mut out)
        .map_err(|e| format!("read failed for {url}: {e}"))?;
    stream.finish()?;
    Ok(out)
}

fn fetch_string(url: &str, token: Option<&str>, counter: &Arc<AtomicU64>) -> Result<String, String> {
    let bytes = fetch_bytes(url, token, counter)?;
    String::from_utf8(bytes).map_err(|e| format!("invalid UTF-8 from {url}: {e}"))
}

fn discard_exact(r: &mut impl Read, mut n: u64) -> Result<(), String> {
    let mut scratch = [0u8; 65536];
    while n > 0 {
        let chunk = (n as usize).min(scratch.len());
        r.read_exact(&mut scratch[..chunk])
            .map_err(|e| format!("stream skip failed: {e}"))?;
        n -= chunk as u64;
    }
    Ok(())
}

// -----------------------------------------------------------------------------
// Tensor Role Classifier & Raw Byte Converters
// -----------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum NormKind {
    Input,
    PostAttn,
    QNorm,
    KNorm,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum BiasKind {
    Q,
    K,
    V,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum LinearKind {
    Q,
    K,
    V,
    O,
    DenseGate,
    DenseUp,
    DenseDown,
    SharedGate,
    SharedUp,
    SharedDown,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum ExpertProjKind {
    Gate,
    Up,
    Down,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TensorSlot {
    EmbedTokens,
    LmHead,
    FinalNorm,
    LayerNorm(usize, NormKind),
    LayerBias(usize, BiasKind),
    LayerLinear(usize, LinearKind),
    MoeRouter(usize, bool), // (layer, is_mixtral)
    MoeExpertLinear(usize, usize, ExpertProjKind),
    MoeSharedGate(usize),
}

impl TensorSlot {
    fn layer_index(&self) -> Option<usize> {
        match *self {
            Self::LayerNorm(l, _)
            | Self::LayerBias(l, _)
            | Self::LayerLinear(l, _)
            | Self::MoeRouter(l, _)
            | Self::MoeExpertLinear(l, _, _)
            | Self::MoeSharedGate(l) => Some(l),
            _ => None,
        }
    }
}

fn classify_tensor(name: &str) -> Option<TensorSlot> {
    match name {
        "model.embed_tokens.weight" => return Some(TensorSlot::EmbedTokens),
        "lm_head.weight" => return Some(TensorSlot::LmHead),
        "model.norm.weight" => return Some(TensorSlot::FinalNorm),
        _ => {}
    }
    let rest = name.strip_prefix("model.layers.")?;
    let (l_str, suffix) = rest.split_once('.')?;
    let l: usize = l_str.parse().ok()?;

    match suffix {
        "input_layernorm.weight" => Some(TensorSlot::LayerNorm(l, NormKind::Input)),
        "post_attention_layernorm.weight" => Some(TensorSlot::LayerNorm(l, NormKind::PostAttn)),
        "self_attn.q_norm.weight" => Some(TensorSlot::LayerNorm(l, NormKind::QNorm)),
        "self_attn.k_norm.weight" => Some(TensorSlot::LayerNorm(l, NormKind::KNorm)),
        "self_attn.q_proj.bias" => Some(TensorSlot::LayerBias(l, BiasKind::Q)),
        "self_attn.k_proj.bias" => Some(TensorSlot::LayerBias(l, BiasKind::K)),
        "self_attn.v_proj.bias" => Some(TensorSlot::LayerBias(l, BiasKind::V)),
        "self_attn.q_proj.weight" => Some(TensorSlot::LayerLinear(l, LinearKind::Q)),
        "self_attn.k_proj.weight" => Some(TensorSlot::LayerLinear(l, LinearKind::K)),
        "self_attn.v_proj.weight" => Some(TensorSlot::LayerLinear(l, LinearKind::V)),
        "self_attn.o_proj.weight" => Some(TensorSlot::LayerLinear(l, LinearKind::O)),
        "mlp.gate_proj.weight" => Some(TensorSlot::LayerLinear(l, LinearKind::DenseGate)),
        "mlp.up_proj.weight" => Some(TensorSlot::LayerLinear(l, LinearKind::DenseUp)),
        "mlp.down_proj.weight" => Some(TensorSlot::LayerLinear(l, LinearKind::DenseDown)),
        "mlp.gate.weight" => Some(TensorSlot::MoeRouter(l, false)),
        "block_sparse_moe.gate.weight" => Some(TensorSlot::MoeRouter(l, true)),
        "mlp.shared_expert.gate_proj.weight" => {
            Some(TensorSlot::LayerLinear(l, LinearKind::SharedGate))
        }
        "mlp.shared_expert.up_proj.weight" => Some(TensorSlot::LayerLinear(l, LinearKind::SharedUp)),
        "mlp.shared_expert.down_proj.weight" => {
            Some(TensorSlot::LayerLinear(l, LinearKind::SharedDown))
        }
        "mlp.shared_expert_gate.weight" => Some(TensorSlot::MoeSharedGate(l)),
        other => {
            if let Some(exp_rest) = other.strip_prefix("mlp.experts.") {
                let (e_str, proj) = exp_rest.split_once('.')?;
                let e: usize = e_str.parse().ok()?;
                let kind = match proj {
                    "gate_proj.weight" => ExpertProjKind::Gate,
                    "up_proj.weight" => ExpertProjKind::Up,
                    "down_proj.weight" => ExpertProjKind::Down,
                    _ => return None,
                };
                Some(TensorSlot::MoeExpertLinear(l, e, kind))
            } else if let Some(exp_rest) = other.strip_prefix("block_sparse_moe.experts.") {
                let (e_str, proj) = exp_rest.split_once('.')?;
                let e: usize = e_str.parse().ok()?;
                let kind = match proj {
                    "w1.weight" => ExpertProjKind::Gate,
                    "w3.weight" => ExpertProjKind::Up,
                    "w2.weight" => ExpertProjKind::Down,
                    _ => return None,
                };
                Some(TensorSlot::MoeExpertLinear(l, e, kind))
            } else {
                None
            }
        }
    }
}

fn raw_to_f32(raw: &[u8], dtype: DType) -> Vec<f32> {
    match dtype {
        DType::BF16 => raw
            .chunks_exact(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        DType::F16 => raw
            .chunks_exact(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect(),
        DType::F32 => raw
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect(),
    }
}

fn raw_to_bf16(raw: &[u8], dtype: DType) -> Vec<u16> {
    match dtype {
        DType::BF16 => raw
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect(),
        DType::F16 => raw
            .chunks_exact(2)
            .map(|c| f32_to_bf16(f16_to_f32(u16::from_le_bytes([c[0], c[1]]))))
            .collect(),
        DType::F32 => raw
            .chunks_exact(4)
            .map(|c| f32_to_bf16(f32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect(),
    }
}

// -----------------------------------------------------------------------------
// Safetensors Header Parser (Streaming)
// -----------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct StreamTensorEntry {
    name: String,
    slot: Option<TensorSlot>,
    dtype: DType,
    shape: Vec<usize>,
    offset: u64,
    len: u64,
}

fn parse_safetensors_header(hdr_bytes: &[u8]) -> Result<Vec<StreamTensorEntry>, String> {
    let hdr_str = std::str::from_utf8(hdr_bytes).map_err(|e| e.to_string())?;
    let hdr = parse_json(hdr_str)?;
    let obj = hdr.as_obj().ok_or("safetensors header must be object")?;
    let mut entries = Vec::with_capacity(obj.len());
    for (name, meta) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype_str = meta
            .get("dtype")
            .and_then(|v| v.as_str())
            .ok_or("missing dtype")?;
        let dtype = match dtype_str {
            "BF16" => DType::BF16,
            "F16" => DType::F16,
            "F32" => DType::F32,
            other => {
                // Skip non-float metadata tensors if unused; fail only if classified as needed.
                if classify_tensor(name).is_some() {
                    return Err(format!("unsupported dtype {other} for {name}"));
                }
                DType::BF16
            }
        };
        let shape: Vec<usize> = meta
            .get("shape")
            .and_then(|v| v.as_arr())
            .ok_or("missing shape")?
            .iter()
            .map(|x| x.as_usize().unwrap_or(0))
            .collect();
        let offs = meta
            .get("data_offsets")
            .and_then(|v| v.as_arr())
            .ok_or("missing data_offsets")?;
        let start = offs[0].as_f64().unwrap_or(0.0) as u64;
        let end = offs[1].as_f64().unwrap_or(0.0) as u64;
        entries.push(StreamTensorEntry {
            slot: classify_tensor(name),
            name: name.clone(),
            dtype,
            shape,
            offset: start,
            len: end.saturating_sub(start),
        });
    }
    entries.sort_by_key(|e| e.offset);
    Ok(entries)
}

// -----------------------------------------------------------------------------
// Incremental Per-Layer Quantized Builder & Quantized Spill Store
// -----------------------------------------------------------------------------

#[derive(Default)]
struct PartialExpert {
    gate_proj: Option<LinearWeight>,
    up_proj: Option<LinearWeight>,
    down_proj: Option<LinearWeight>,
}

struct PartialLayer {
    received: usize,
    input_norm: Option<Vec<f32>>,
    post_attn_norm: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    q_proj: Option<LinearWeight>,
    k_proj: Option<LinearWeight>,
    v_proj: Option<LinearWeight>,
    o_proj: Option<LinearWeight>,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    dense_gate: Option<LinearWeight>,
    dense_up: Option<LinearWeight>,
    dense_down: Option<LinearWeight>,
    moe_router: Option<(Vec<f32>, bool)>, // (router_gate, is_mixtral)
    experts: Vec<PartialExpert>,
    shared_gate: Option<LinearWeight>,
    shared_up: Option<LinearWeight>,
    shared_down: Option<LinearWeight>,
    shared_expert_gate: Option<Vec<f32>>,
}

impl PartialLayer {
    fn new(num_experts: usize) -> Self {
        let mut experts = Vec::with_capacity(num_experts);
        for _ in 0..num_experts {
            experts.push(PartialExpert::default());
        }
        Self {
            received: 0,
            input_norm: None,
            post_attn_norm: None,
            q_norm: None,
            k_norm: None,
            q_proj: None,
            k_proj: None,
            v_proj: None,
            o_proj: None,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            dense_gate: None,
            dense_up: None,
            dense_down: None,
            moe_router: None,
            experts,
            shared_gate: None,
            shared_up: None,
            shared_down: None,
            shared_expert_gate: None,
        }
    }

    fn finalize(self, cfg: &ModelConfig, l: usize) -> Result<TransformerLayer, String> {
        let mlp = if let Some((router_gate, is_mixtral)) = self.moe_router {
            let mut experts = Vec::with_capacity(self.experts.len());
            for (e, pe) in self.experts.into_iter().enumerate() {
                experts.push(ExpertMlp {
                    gate_proj: pe
                        .gate_proj
                        .ok_or_else(|| format!("layer {l} expert {e} missing gate_proj"))?,
                    up_proj: pe
                        .up_proj
                        .ok_or_else(|| format!("layer {l} expert {e} missing up_proj"))?,
                    down_proj: pe
                        .down_proj
                        .ok_or_else(|| format!("layer {l} expert {e} missing down_proj"))?,
                });
            }
            let shared_expert = match (self.shared_gate, self.shared_up, self.shared_down) {
                (Some(g), Some(u), Some(d)) => Some(Box::new(ExpertMlp {
                    gate_proj: g,
                    up_proj: u,
                    down_proj: d,
                })),
                (None, None, None) => None,
                _ => return Err(format!("layer {l} incomplete shared_expert tensors")),
            };
            LayerMlp::Moe(MoeBlock {
                router_gate,
                num_experts: cfg.num_experts,
                top_k: cfg.num_experts_per_tok,
                norm_topk_prob: if is_mixtral { true } else { cfg.norm_topk_prob },
                experts,
                shared_expert,
                shared_expert_gate: self.shared_expert_gate,
                router_scale: None,
                per_expert_scale: None,
            })
        } else {
            LayerMlp::Dense {
                gate_proj: self
                    .dense_gate
                    .ok_or_else(|| format!("layer {l} missing mlp.gate_proj"))?,
                up_proj: self
                    .dense_up
                    .ok_or_else(|| format!("layer {l} missing mlp.up_proj"))?,
                down_proj: self
                    .dense_down
                    .ok_or_else(|| format!("layer {l} missing mlp.down_proj"))?,
            }
        };

        Ok(TransformerLayer {
            input_norm: self
                .input_norm
                .ok_or_else(|| format!("layer {l} missing input_layernorm"))?,
            post_attn_norm: self
                .post_attn_norm
                .ok_or_else(|| format!("layer {l} missing post_attention_layernorm"))?,
            q_norm: self.q_norm,
            k_norm: self.k_norm,
            v_norm: None,
            v_norm_no_scale: false,
            attention_k_eq_v: false,
            q_proj: self
                .q_proj
                .ok_or_else(|| format!("layer {l} missing q_proj"))?,
            k_proj: self
                .k_proj
                .ok_or_else(|| format!("layer {l} missing k_proj"))?,
            v_proj: self
                .v_proj
                .ok_or_else(|| format!("layer {l} missing v_proj"))?,
            q_bias: self.q_bias,
            k_bias: self.k_bias,
            v_bias: self.v_bias,
            attn_gate_proj: None,
            attn_gate_bias: None,
            o_proj: self
                .o_proj
                .ok_or_else(|| format!("layer {l} missing o_proj"))?,
            pre_ff_norm: None,
            pre_ff_norm_2: None,
            post_ff_norm: None,
            post_ff_norm_1: None,
            post_ff_norm_2: None,
            layer_scalar: None,
            mlp,
        })
    }
}

/// Compact quantized spill store holding only already-quantized layers that finished
/// before the `.fspr` header or before earlier layers (zero BF16 bytes ever touch disk!).
struct QuantSpillStore {
    path: PathBuf,
    writer: Option<BufWriter<File>>,
    cursor: u64,
    spans: BTreeMap<usize, (u64, u64)>, // layer_idx -> (offset, len)
}

impl QuantSpillStore {
    fn new(out_path: &Path) -> Self {
        let mut p = out_path.as_os_str().to_os_string();
        p.push(".qspill.tmp");
        Self {
            path: PathBuf::from(p),
            writer: None,
            cursor: 0,
            spans: BTreeMap::new(),
        }
    }

    fn write_layer(&mut self, l: usize, layer: &TransformerLayer) -> Result<(), String> {
        if self.writer.is_none() {
            let f = File::create(&self.path)
                .map_err(|e| format!("create spill {}: {e}", self.path.display()))?;
            self.writer = Some(BufWriter::with_capacity(4 << 20, f));
        }
        let w = self.writer.as_mut().unwrap();
        let start = self.cursor;
        let mut buf = Vec::with_capacity(layer.body_bytes() + 65536);
        write_layer(&mut buf, layer)?;
        w.write_all(&buf).map_err(|e| e.to_string())?;
        self.cursor += buf.len() as u64;
        self.spans.insert(l, (start, buf.len() as u64));
        Ok(())
    }

    fn copy_layer_to(&mut self, l: usize, dst: &mut impl Write) -> Result<bool, String> {
        let Some((off, len)) = self.spans.remove(&l) else {
            return Ok(false);
        };
        if let Some(w) = self.writer.as_mut() {
            w.flush().map_err(|e| e.to_string())?;
        }
        let mut f = File::open(&self.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
        let mut rem = len;
        let mut buf = vec![0u8; 4 << 20];
        while rem > 0 {
            let chunk = (rem as usize).min(buf.len());
            f.read_exact(&mut buf[..chunk]).map_err(|e| e.to_string())?;
            dst.write_all(&buf[..chunk]).map_err(|e| e.to_string())?;
            rem -= chunk as u64;
        }
        Ok(true)
    }

    fn cleanup(&mut self) {
        self.writer = None;
        if self.path.exists() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

impl Drop for QuantSpillStore {
    fn drop(&mut self) {
        self.cleanup();
    }
}

// -----------------------------------------------------------------------------
// Producer-Consumer Streaming Message
// -----------------------------------------------------------------------------

enum StreamMsg {
    /// Emitted once per shard after parsing its JSON header, so single-file repos
    /// register exact expected tensor counts per layer and `has_lm_head` before data arrives.
    ManifestUpdate {
        has_lm_head: bool,
        has_qk_norm: bool,
        has_qkv_bias: bool,
        shared_expert_inter: Option<usize>,
        has_shared_expert_gate: bool,
        layer_tensor_counts: Vec<(usize, usize)>,
    },
    /// One raw tensor payload streamed directly from the HTTP socket into RAM.
    Tensor {
        slot: TensorSlot,
        dtype: DType,
        shape: Vec<usize>,
        raw: Vec<u8>,
    },
    /// Stream error from producer thread.
    Error(String),
}

fn quantize_slot_linear(
    bf16: &LinearWeight,
    slot: &TensorSlot,
    num_layers: usize,
    profile: QuantProfile,
    canonical_rht64: bool,
    imatrix: Option<&ImatrixTable>,
    num_threads: usize,
) -> LinearWeight {
    if profile == QuantProfile::Bf16 {
        return bf16.clone();
    }
    let cols = bf16.cols();
    match *slot {
        TensorSlot::LayerLinear(l, ref kind) => {
            let base = (l as u64 + 1) * 1009;
            let sensitive_down = if profile == QuantProfile::H45DotMPlus {
                true
            } else {
                l % 2 == 0 || l < num_layers / 8 || l >= 7 * num_layers / 8
            };
            let (sens, seed, gguf_sub, hf_sub) = match kind {
                LinearKind::Q => (false, base + 1, "attn_q", "self_attn.q_proj"),
                LinearKind::K => (false, base + 1, "attn_k", "self_attn.k_proj"),
                LinearKind::V => (sensitive_down, base + 1, "attn_v", "self_attn.v_proj"),
                LinearKind::O => (false, base + 4, "attn_output", "self_attn.o_proj"),
                LinearKind::DenseGate => (false, base + 5, "ffn_gate", "mlp.gate_proj"),
                LinearKind::DenseUp => (false, base + 5, "ffn_up", "mlp.up_proj"),
                LinearKind::DenseDown => (sensitive_down, base + 7, "ffn_down", "mlp.down_proj"),
                LinearKind::SharedGate => (true, base + 5, "ffn_gate_shexp", "mlp.shared_expert.gate_proj"),
                LinearKind::SharedUp => (true, base + 5, "ffn_up_shexp", "mlp.shared_expert.up_proj"),
                LinearKind::SharedDown => (true, base + 8, "ffn_down_shexp", "mlp.shared_expert.down_proj"),
            };
            let imp = imatrix.and_then(|im| {
                im.lookup_2d(
                    &format!("blk.{l}.{gguf_sub}.weight"),
                    &format!("model.layers.{l}.{hf_sub}.weight"),
                    cols,
                )
            });
            RuntimeModel::quantize_bf16_linear_ex_imatrix(
                bf16,
                profile,
                sens,
                false,
                false,
                seed,
                true,
                canonical_rht64,
                imp,
                num_threads,
            )
        }
        TensorSlot::MoeExpertLinear(l, e, ref kind) => {
            let base = (l as u64 + 1) * 1009;
            let sensitive_down = if profile == QuantProfile::H45DotMPlus {
                true
            } else {
                l % 2 == 0 || l < num_layers / 8 || l >= 7 * num_layers / 8
            };
            match kind {
                ExpertProjKind::Gate => {
                    let imp = imatrix.and_then(|im| im.lookup_moe_expert(l, e, "gate", "gate_proj", cols));
                    RuntimeModel::quantize_bf16_linear_ex_imatrix(
                        bf16, profile, false, true, false, base + 5, true, canonical_rht64, imp, num_threads,
                    )
                }
                ExpertProjKind::Up => {
                    let imp = imatrix.and_then(|im| im.lookup_moe_expert(l, e, "up", "up_proj", cols));
                    RuntimeModel::quantize_bf16_linear_ex_imatrix(
                        bf16, profile, false, true, false, base + 5, true, canonical_rht64, imp, num_threads,
                    )
                }
                ExpertProjKind::Down => {
                    let imp = imatrix.and_then(|im| im.lookup_moe_expert(l, e, "down", "down_proj", cols));
                    RuntimeModel::quantize_bf16_linear_ex_imatrix(
                        bf16,
                        profile,
                        sensitive_down,
                        false,
                        true,
                        base + 100 + e as u64,
                        true,
                        canonical_rht64,
                        imp,
                        num_threads,
                    )
                }
            }
        }
        _ => unreachable!("quantize_slot_linear called on non-linear slot"),
    }
}

/// Stream a HuggingFace model over HTTP(S) and quantize it on the fly into a native `.fspr` v4
/// checkpoint without ever writing raw BF16 weights to disk.
pub fn stream_download_and_quantize_to_fspr<P: AsRef<Path>>(
    opts: &StreamQuantOptions,
    out_path: P,
) -> Result<StreamQuantStats, String> {
    stream_download_and_quantize(opts, out_path, CheckpointFormat::Tdgn)
}

/// Stream a HuggingFace model over HTTP(S) and quantize it on the fly into a Twindragon-GGUF (v3)
/// checkpoint (the default format) with embedded tokenizer and zero BF16 weights ever touching disk.
pub fn stream_download_and_quantize_to_gguf<P: AsRef<Path>>(
    opts: &StreamQuantOptions,
    out_path: P,
) -> Result<StreamQuantStats, String> {
    stream_download_and_quantize(opts, out_path, CheckpointFormat::Gguf)
}

/// Stream a HuggingFace model over HTTP(S) and quantize it on the fly into either
/// `CheckpointFormat::Gguf` (default) or `CheckpointFormat::Tdgn`, with zero BF16 bytes on disk.
pub fn stream_download_and_quantize<P: AsRef<Path>>(
    opts: &StreamQuantOptions,
    out_path: P,
    format: CheckpointFormat,
) -> Result<StreamQuantStats, String> {
    let is_gguf = format == CheckpointFormat::Gguf;
    let t_start = Instant::now();
    let out_path = out_path.as_ref();
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }

    let base_url = resolve_base_url(&opts.source, &opts.revision);
    let token = discover_hf_token(&opts.hf_token);
    let dl_bytes = Arc::new(AtomicU64::new(0));

    // 1. Fetch config.json (tiny KB)
    let cfg_url = format!("{base_url}/config.json");
    eprintln!("[stream] Fetching config from {cfg_url}");
    let cfg_text = fetch_string(&cfg_url, token.as_deref(), &dl_bytes)?;
    let cfg_json = parse_json(&cfg_text)?;
    let cfg_shared_inter = cfg_json
        .get("shared_expert_intermediate_size")
        .and_then(|v| v.as_usize());
    let mut cfg = ModelConfig::from_json_str(&cfg_text)?;
    cfg.activation_qmax = Some(crate::engine::DEFAULT_ACTIVATION_QMAX);
    let profile = opts.profile.unwrap_or_else(|| {
        if cfg.is_moe() {
            QuantProfile::MoeH34
        } else {
            QuantProfile::H4DotA7
        }
    });
    let imatrix: Option<ImatrixTable> = match opts.imatrix_path.as_deref() {
        Some(src) if src.starts_with("http://") || src.starts_with("https://") => {
            eprintln!("[stream] Fetching precomputed imatrix from {src}");
            let bytes = fetch_bytes(src, token.as_deref(), &dl_bytes)?;
            let tmp_im = out_path.with_extension("imatrix.tmp");
            fs::write(&tmp_im, &bytes).map_err(|e| e.to_string())?;
            let tbl = ImatrixTable::load_file(&tmp_im);
            let _ = fs::remove_file(&tmp_im);
            let tbl = tbl?;
            eprintln!("[stream] Loaded imatrix ({} tensors) — imatrix-calibrated mode", tbl.len());
            Some(tbl)
        }
        Some(path) => {
            let tbl = ImatrixTable::load_file(path)?;
            eprintln!(
                "[stream] Loaded imatrix {} ({} tensors) — imatrix-calibrated mode",
                path,
                tbl.len()
            );
            Some(tbl)
        }
        None => None,
    };
    let cal_label = if imatrix.is_some() {
        "imatrix-calibrated"
    } else {
        "zero-calibration (data-free)"
    };
    eprintln!(
        "[stream] Model: {}L, d={}, {}Q/{}KV (hd={}), vocab={}, {} -> profile {} (.{}, {})",
        cfg.num_hidden_layers,
        cfg.hidden_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.vocab_size,
        if cfg.is_moe() {
            format!("MoE {}x top-{}", cfg.num_experts, cfg.num_experts_per_tok)
        } else {
            format!("Dense inter={}", cfg.intermediate_size)
        },
        profile.label(),
        format.extension(),
        cal_label
    );

    // 2. Optionally fetch tokenizer.json (+ tokenizer_config.json):
    //    saved alongside .fspr/.gguf AND embedded directly into GGUF header!
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut parsed_tokenizer: Option<BpeTokenizer> = None;
    let mut parsed_chat_template: Option<String> = None;
    if opts.download_tokenizer {
        let out_dir = out_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let tok_dst = out_dir.join("tokenizer.json");
        let tok_url = format!("{base_url}/tokenizer.json");
        if let Ok(tok_bytes) = fetch_bytes(&tok_url, token.as_deref(), &dl_bytes) {
            if is_gguf {
                if let Ok(s) = std::str::from_utf8(&tok_bytes) {
                    parsed_tokenizer = BpeTokenizer::from_json_str(s).ok();
                }
            }
            if fs::write(&tok_dst, &tok_bytes).is_ok() {
                eprintln!(
                    "[stream] Saved tokenizer ({:.1} MB) -> {}",
                    tok_bytes.len() as f64 / (1024.0 * 1024.0),
                    tok_dst.display()
                );
                tokenizer_path = Some(tok_dst);
            }
        }
        let tc_url = format!("{base_url}/tokenizer_config.json");
        if let Ok(tc_bytes) = fetch_bytes(&tc_url, token.as_deref(), &dl_bytes) {
            if is_gguf {
                if let Ok(s) = std::str::from_utf8(&tc_bytes) {
                    if let Ok(j) = parse_json(s) {
                        parsed_chat_template = j
                            .get("chat_template")
                            .and_then(|v| v.as_str())
                            .map(|s| s.to_string());
                    }
                }
            }
            let _ = fs::write(out_dir.join("tokenizer_config.json"), &tc_bytes);
        }
    }

    // 3. Probe model.safetensors.index.json to discover sharded layout + smart shard order
    let index_url = format!("{base_url}/model.safetensors.index.json");
    let mut expected_per_layer: Vec<usize> = vec![0; cfg.num_hidden_layers];
    let mut manifest_known = false;
    let mut manifest_has_lm_head = false;
    let mut manifest_has_qk_norm = false;
    let mut manifest_has_qkv_bias = false;
    let mut manifest_has_shared_expert = false;
    let mut manifest_has_shared_gate = false;
    let mut manifest_shared_inter: Option<usize> = None;
    let shard_files: Vec<String> = match fetch_string(&index_url, token.as_deref(), &dl_bytes) {
        Ok(idx_text) => {
            let j = parse_json(&idx_text)?;
            let wmap = j
                .get("weight_map")
                .and_then(|v| v.as_obj())
                .ok_or("missing weight_map in model.safetensors.index.json")?;
            let mut shard_min_layer: HashMap<String, usize> = HashMap::new();
            let mut header_shards: HashSet<String> = HashSet::new();
            for (tname, shard_val) in wmap {
                let Some(sname) = shard_val.as_str() else {
                    continue;
                };
                if let Some(slot) = classify_tensor(tname) {
                    match slot {
                        TensorSlot::EmbedTokens | TensorSlot::FinalNorm => {
                            header_shards.insert(sname.to_string());
                        }
                        TensorSlot::LmHead => {
                            manifest_has_lm_head = true;
                            header_shards.insert(sname.to_string());
                        }
                        other => {
                            match &other {
                                TensorSlot::LayerNorm(_, NormKind::QNorm) => manifest_has_qk_norm = true,
                                TensorSlot::LayerBias(_, BiasKind::Q) => manifest_has_qkv_bias = true,
                                TensorSlot::LayerLinear(_, LinearKind::SharedGate) => manifest_has_shared_expert = true,
                                TensorSlot::MoeSharedGate(_) => manifest_has_shared_gate = true,
                                _ => {}
                            }
                            if let Some(l) = other.layer_index() {
                                if l < expected_per_layer.len() {
                                    expected_per_layer[l] += 1;
                                }
                                let entry =
                                    shard_min_layer.entry(sname.to_string()).or_insert(usize::MAX);
                                *entry = (*entry).min(l);
                            }
                        }
                    }
                }
                shard_min_layer.entry(sname.to_string()).or_insert(usize::MAX);
            }
            if manifest_has_shared_expert {
                manifest_shared_inter = cfg_shared_inter;
            }
            manifest_known = true;
            let mut shards: Vec<String> = shard_min_layer.keys().cloned().collect();
            shards.sort_by(|a, b| {
                let ha = header_shards.contains(a);
                let hb = header_shards.contains(b);
                let la = shard_min_layer.get(a).copied().unwrap_or(usize::MAX);
                let lb = shard_min_layer.get(b).copied().unwrap_or(usize::MAX);
                hb.cmp(&ha).then_with(|| {
                    if ha && hb {
                        lb.cmp(&la)
                    } else {
                        la.cmp(&lb).then_with(|| a.cmp(b))
                    }
                })
            });
            eprintln!(
                "[stream] Discovered {} safetensors shards (header-first streaming, 0 B BF16 on disk)",
                shards.len()
            );
            shards
        }
        Err(_) => {
            eprintln!("[stream] Single-file checkpoint (model.safetensors), streaming directly into quantizer");
            vec!["model.safetensors".to_string()]
        }
    };

    // 4. Spawn HTTP streaming producer thread -> bounded channel -> concurrent CPU quantizer consumer!
    let (tx, rx) = mpsc::sync_channel::<StreamMsg>(opts.queue_depth.max(1));
    let dl_bytes_prod = Arc::clone(&dl_bytes);
    let base_url_prod = base_url.clone();
    let token_prod = token.clone();
    let shards_prod = shard_files.clone();
    let n_layers = cfg.num_hidden_layers;
    let send_manifest = !manifest_known;

    let producer = std::thread::spawn(move || {
        let total_shards = shards_prod.len();
        for (s_idx, shard_name) in shards_prod.iter().enumerate() {
            let url = format!("{base_url_prod}/{shard_name}");
            let mut stream = match HttpStream::open(&url, token_prod.as_deref(), Arc::clone(&dl_bytes_prod)) {
                Ok(s) => s,
                Err(e) => {
                    let _ = tx.send(StreamMsg::Error(e));
                    return;
                }
            };

            let mut len_buf = [0u8; 8];
            if let Err(e) = stream.read_exact(&mut len_buf) {
                let _ = tx.send(StreamMsg::Error(format!(
                    "failed reading safetensors header length for {shard_name}: {e}"
                )));
                return;
            }
            let header_len = u64::from_le_bytes(len_buf);
            let mut hdr_bytes = vec![0u8; header_len as usize];
            if let Err(e) = stream.read_exact(&mut hdr_bytes) {
                let _ = tx.send(StreamMsg::Error(format!(
                    "failed reading safetensors header for {shard_name}: {e}"
                )));
                return;
            }
            let entries = match parse_safetensors_header(&hdr_bytes) {
                Ok(e) => e,
                Err(e) => {
                    let _ = tx.send(StreamMsg::Error(e));
                    return;
                }
            };

            if send_manifest {
                let mut counts: HashMap<usize, usize> = HashMap::new();
                let mut has_lm = false;
                let mut has_qkn = false;
                let mut has_qkvb = false;
                let mut sh_inter: Option<usize> = None;
                let mut has_sh_gate = false;
                for ent in &entries {
                    if let Some(slot) = &ent.slot {
                        match slot {
                            TensorSlot::LmHead => has_lm = true,
                            TensorSlot::LayerNorm(_, NormKind::QNorm) => has_qkn = true,
                            TensorSlot::LayerBias(_, BiasKind::Q) => has_qkvb = true,
                            TensorSlot::LayerLinear(_, LinearKind::SharedGate) => {
                                if let Some(&r) = ent.shape.first() {
                                    sh_inter = Some(r);
                                }
                            }
                            TensorSlot::MoeSharedGate(_) => has_sh_gate = true,
                            _ => {}
                        }
                        if let Some(l) = slot.layer_index() {
                            if l < n_layers {
                                *counts.entry(l).or_insert(0) += 1;
                            }
                        }
                    }
                }
                let pairs: Vec<(usize, usize)> = counts.into_iter().collect();
                if tx
                    .send(StreamMsg::ManifestUpdate {
                        has_lm_head: has_lm,
                        has_qk_norm: has_qkn,
                        has_qkv_bias: has_qkvb,
                        shared_expert_inter: sh_inter,
                        has_shared_expert_gate: has_sh_gate,
                        layer_tensor_counts: pairs,
                    })
                    .is_err()
                {
                    return;
                }
            }

            let mut cursor: u64 = 0;
            for ent in entries {
                if ent.offset > cursor {
                    if let Err(e) = discard_exact(&mut stream, ent.offset - cursor) {
                        let _ = tx.send(StreamMsg::Error(e));
                        return;
                    }
                    cursor = ent.offset;
                }
                if let Some(slot) = ent.slot {
                    let mut raw = vec![0u8; ent.len as usize];
                    if let Err(e) = stream.read_exact(&mut raw) {
                        let _ = tx.send(StreamMsg::Error(format!(
                            "stream interrupted reading {} ({}/{}): {e}",
                            ent.name,
                            s_idx + 1,
                            total_shards
                        )));
                        return;
                    }
                    cursor += ent.len;
                    if tx
                        .send(StreamMsg::Tensor {
                            slot,
                            dtype: ent.dtype,
                            shape: ent.shape,
                            raw,
                        })
                        .is_err()
                    {
                        return;
                    }
                } else {
                    if let Err(e) = discard_exact(&mut stream, ent.len) {
                        let _ = tx.send(StreamMsg::Error(e));
                        return;
                    }
                    cursor += ent.len;
                }
            }
            if let Err(e) = stream.finish() {
                let _ = tx.send(StreamMsg::Error(e));
                return;
            }
        }
    });

    // 5. Consumer: quantize every incoming tensor IMMEDIATELY, drop BF16 bytes, write layers as ready!
    let mut embed_raw: Option<Vec<u16>> = None;
    let mut lm_head_quant: Option<LinearWeight> = None;
    let mut embed_for_tied_fallback: Option<Vec<u16>> = None;
    let mut final_norm: Option<Vec<f32>> = None;
    let mut has_lm_head = manifest_has_lm_head;
    let mut has_qk_norm = manifest_has_qk_norm;
    let mut has_qkv_bias = manifest_has_qkv_bias;
    let mut shared_expert_inter = manifest_shared_inter;
    let mut has_shared_expert_gate = manifest_has_shared_gate;

    let mut out_writer: Option<BufWriter<File>> = None;
    let mut gguf_writer: Option<GgufStreamWriter> = None;
    let mut header_written = false;
    let mut next_layer_to_write = 0usize;
    let mut layers_completed = 0usize;
    let mut body_bytes = 0usize;
    let mut body_weights = 0usize;
    let mut active_bytes = 0usize;

    let mut partial_layers: HashMap<usize, PartialLayer> = HashMap::new();
    let mut spill = QuantSpillStore::new(out_path);
    let mut gguf_pending_layers: Vec<(usize, TransformerLayer)> = Vec::new();

    // Helper to lazily initialize `GgufStreamWriter` as soon as the tensor manifest is known
    let maybe_open_gguf = |gguf_writer: &mut Option<GgufStreamWriter>,
                           parsed_tokenizer: &mut Option<BpeTokenizer>,
                           parsed_chat_template: &mut Option<String>,
                           use_separate_lm: bool,
                           has_qkn: bool,
                           has_qkvb: bool,
                           sh_inter: Option<usize>,
                           has_sh_gate: bool|
     -> Result<(), String> {
        if !is_gguf || gguf_writer.is_some() {
            return Ok(());
        }
        let arch = infer_gguf_arch(&cfg, has_qkn, has_qkvb);
        let specs = plan_gguf_tensors(
            &cfg,
            profile,
            use_separate_lm,
            has_qkn,
            has_qkvb,
            sh_inter,
            has_sh_gate,
        );
        let meta = GgufModelMetadata {
            arch,
            name: out_path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("twindragon")
                .to_string(),
            file_type: ggml_ftype_for_profile(profile),
            cfg: cfg.clone(),
            rht_sign_mask: TD_RHT64_SIGN_MASK,
            rht_enabled: true,
            activation_qmax: crate::engine::DEFAULT_ACTIVATION_QMAX,
            calibration: if imatrix.is_some() { "imatrix" } else { "zero-cal" }.to_string(),
            tokenizer: parsed_tokenizer.take(),
            chat_template: parsed_chat_template.take(),
        };
        let kvs = build_gguf_kvs(&meta);
        let mut w = GgufStreamWriter::create(out_path, &kvs, specs)?;
        w.write_rope_freqs(&cfg)?;
        *gguf_writer = Some(w);
        Ok(())
    };

    if is_gguf && manifest_known && (!manifest_has_shared_expert || shared_expert_inter.is_some()) {
        let use_separate_lm = !cfg.tie_word_embeddings && has_lm_head;
        maybe_open_gguf(
            &mut gguf_writer,
            &mut parsed_tokenizer,
            &mut parsed_chat_template,
            use_separate_lm,
            has_qk_norm,
            has_qkv_bias,
            shared_expert_inter,
            has_shared_expert_gate,
        )?;
    }

    let try_flush_header_and_layers = |header_written: &mut bool,
                                       out_writer: &mut Option<BufWriter<File>>,
                                       gguf_writer: &mut Option<GgufStreamWriter>,
                                       next_layer_to_write: &mut usize,
                                       embed_raw: &mut Option<Vec<u16>>,
                                       lm_head_quant: &mut Option<LinearWeight>,
                                       embed_for_tied_fallback: &mut Option<Vec<u16>>,
                                       final_norm: &mut Option<Vec<f32>>,
                                       spill: &mut QuantSpillStore,
                                       gguf_pending_layers: &mut Vec<(usize, TransformerLayer)>,
                                       use_separate_lm: bool|
     -> Result<(), String> {
        if is_gguf {
            if let Some(gw) = gguf_writer.as_mut() {
                if let Some(emb) = embed_raw.take() {
                    let mut buf = Vec::with_capacity(emb.len() * 2);
                    for &b in &emb {
                        buf.extend_from_slice(&b.to_le_bytes());
                    }
                    gw.write_tensor_bytes("token_embd.weight", &buf)?;
                }
                if let Some(head) = lm_head_quant.take() {
                    let tname = if use_separate_lm {
                        "output.weight"
                    } else {
                        "token_embd.weight"
                    };
                    gw.write_linear_tensor(tname, &head)?;
                }
                if let Some(fnorm) = final_norm.take() {
                    gw.write_f32_tensor("output_norm.weight", &fnorm)?;
                }
                for (l_idx, layer) in gguf_pending_layers.drain(..) {
                    write_layer_to_gguf(gw, l_idx, &layer)?;
                }
                *header_written = true;
            }
            return Ok(());
        }

        if !*header_written {
            let ready = if use_separate_lm {
                embed_raw.is_some() && lm_head_quant.is_some() && final_norm.is_some()
            } else {
                lm_head_quant.is_some() && final_norm.is_some()
            };
            if ready {
                let mut head = lm_head_quant.take().unwrap();
                apply_qmax_to_linear(&mut head, crate::engine::DEFAULT_ACTIVATION_QMAX as i32);
                let fnorm = final_norm.take().unwrap();
                let emb_opt = if use_separate_lm {
                    embed_raw.take()
                } else {
                    match &head {
                        LinearWeight::Bf16 { .. } | LinearWeight::HTwistDot { .. } => {
                            let _ = embed_for_tied_fallback.take();
                            None
                        }
                        _ => embed_for_tied_fallback.take(),
                    }
                };
                let f = File::create(out_path)
                    .map_err(|e| format!("create {}: {e}", out_path.display()))?;
                let mut w = BufWriter::with_capacity(4 << 20, f);
                write_fspr_v3_header(&mut w, &cfg, &emb_opt, &head, &fnorm)?;
                *out_writer = Some(w);
                *header_written = true;
            }
        }
        if *header_written {
            let w = out_writer.as_mut().unwrap();
            while spill.copy_layer_to(*next_layer_to_write, w)? {
                *next_layer_to_write += 1;
            }
        }
        Ok(())
    };

    let mut prod_err: Option<String> = None;
    for msg in rx {
        match msg {
            StreamMsg::Error(e) => {
                prod_err = Some(e);
                break;
            }
            StreamMsg::ManifestUpdate {
                has_lm_head: hlm,
                has_qk_norm: hqkn,
                has_qkv_bias: hqkvb,
                shared_expert_inter: shi,
                has_shared_expert_gate: hshg,
                layer_tensor_counts,
            } => {
                if hlm {
                    has_lm_head = true;
                }
                if hqkn {
                    has_qk_norm = true;
                }
                if hqkvb {
                    has_qkv_bias = true;
                }
                if shi.is_some() {
                    shared_expert_inter = shi;
                }
                if hshg {
                    has_shared_expert_gate = true;
                }
                for (l, cnt) in layer_tensor_counts {
                    expected_per_layer[l] += cnt;
                }
                if is_gguf {
                    let use_separate_lm = !cfg.tie_word_embeddings && has_lm_head;
                    maybe_open_gguf(
                        &mut gguf_writer,
                        &mut parsed_tokenizer,
                        &mut parsed_chat_template,
                        use_separate_lm,
                        has_qk_norm,
                        has_qkv_bias,
                        shared_expert_inter,
                        has_shared_expert_gate,
                    )?;
                }
            }
            StreamMsg::Tensor {
                slot,
                dtype,
                shape,
                raw,
            } => {
                let use_separate_lm = !cfg.tie_word_embeddings && has_lm_head;
                match slot {
                    TensorSlot::EmbedTokens => {
                        let data = raw_to_bf16(&raw, dtype);
                        drop(raw);
                        if use_separate_lm {
                            embed_raw = Some(data);
                        } else {
                            let lm_bf16 = LinearWeight::Bf16 {
                                rows: cfg.vocab_size,
                                cols: cfg.hidden_size,
                                data,
                            };
                            let lm_imp = imatrix.as_ref().and_then(|im| {
                                im.lookup_2d("token_embd.weight", "model.embed_tokens.weight", cfg.hidden_size)
                            });
                            let q_head = RuntimeModel::quantize_lm_head_bf16_ex_imatrix(
                                &lm_bf16,
                                profile,
                                is_gguf,
                                lm_imp,
                                opts.threads,
                            );
                            if !is_gguf
                                && !matches!(
                                    q_head,
                                    LinearWeight::Bf16 { .. } | LinearWeight::HTwistDot { .. }
                                )
                            {
                                if let LinearWeight::Bf16 { data: d_raw, .. } = lm_bf16 {
                                    embed_for_tied_fallback = Some(d_raw);
                                }
                            }
                            lm_head_quant = Some(q_head);
                        }
                        try_flush_header_and_layers(
                            &mut header_written,
                            &mut out_writer,
                            &mut gguf_writer,
                            &mut next_layer_to_write,
                            &mut embed_raw,
                            &mut lm_head_quant,
                            &mut embed_for_tied_fallback,
                            &mut final_norm,
                            &mut spill,
                            &mut gguf_pending_layers,
                            use_separate_lm,
                        )?;
                    }
                    TensorSlot::LmHead => {
                        if use_separate_lm {
                            let data = raw_to_bf16(&raw, dtype);
                            drop(raw);
                            let lm_bf16 = LinearWeight::Bf16 {
                                rows: cfg.vocab_size,
                                cols: cfg.hidden_size,
                                data,
                            };
                            let lm_imp = imatrix.as_ref().and_then(|im| {
                                im.lookup_2d("output.weight", "lm_head.weight", cfg.hidden_size)
                            });
                            lm_head_quant = Some(RuntimeModel::quantize_lm_head_bf16_ex_imatrix(
                                &lm_bf16,
                                profile,
                                is_gguf,
                                lm_imp,
                                opts.threads,
                            ));
                            try_flush_header_and_layers(
                                &mut header_written,
                                &mut out_writer,
                                &mut gguf_writer,
                                &mut next_layer_to_write,
                                &mut embed_raw,
                                &mut lm_head_quant,
                                &mut embed_for_tied_fallback,
                                &mut final_norm,
                                &mut spill,
                                &mut gguf_pending_layers,
                                use_separate_lm,
                            )?;
                        }
                    }
                    TensorSlot::FinalNorm => {
                        final_norm = Some(raw_to_f32(&raw, dtype));
                        drop(raw);
                        try_flush_header_and_layers(
                            &mut header_written,
                            &mut out_writer,
                            &mut gguf_writer,
                            &mut next_layer_to_write,
                            &mut embed_raw,
                            &mut lm_head_quant,
                            &mut embed_for_tied_fallback,
                            &mut final_norm,
                            &mut spill,
                            &mut gguf_pending_layers,
                            use_separate_lm,
                        )?;
                    }
                    other => {
                        let l = other.layer_index().unwrap();
                        if l >= cfg.num_hidden_layers {
                            continue;
                        }
                        if matches!(other, TensorSlot::LayerLinear(_, LinearKind::SharedGate))
                            && shared_expert_inter.is_none()
                        {
                            shared_expert_inter = shape.first().copied();
                            if is_gguf {
                                maybe_open_gguf(
                                    &mut gguf_writer,
                                    &mut parsed_tokenizer,
                                    &mut parsed_chat_template,
                                    use_separate_lm,
                                    has_qk_norm,
                                    has_qkv_bias,
                                    shared_expert_inter,
                                    has_shared_expert_gate,
                                )?;
                            }
                        }
                        let pl = partial_layers
                            .entry(l)
                            .or_insert_with(|| PartialLayer::new(cfg.num_experts));
                        match other {
                            TensorSlot::LayerNorm(_, nk) => {
                                let v = raw_to_f32(&raw, dtype);
                                drop(raw);
                                match nk {
                                    NormKind::Input => pl.input_norm = Some(v),
                                    NormKind::PostAttn => pl.post_attn_norm = Some(v),
                                    NormKind::QNorm => pl.q_norm = Some(v),
                                    NormKind::KNorm => pl.k_norm = Some(v),
                                }
                            }
                            TensorSlot::LayerBias(_, bk) => {
                                let v = raw_to_f32(&raw, dtype);
                                drop(raw);
                                match bk {
                                    BiasKind::Q => pl.q_bias = Some(v),
                                    BiasKind::K => pl.k_bias = Some(v),
                                    BiasKind::V => pl.v_bias = Some(v),
                                }
                            }
                            TensorSlot::MoeRouter(_, is_mixtral) => {
                                let v = raw_to_f32(&raw, dtype);
                                drop(raw);
                                pl.moe_router = Some((v, is_mixtral));
                            }
                            TensorSlot::MoeSharedGate(_) => {
                                let v = raw_to_f32(&raw, dtype);
                                drop(raw);
                                pl.shared_expert_gate = Some(v);
                            }
                            TensorSlot::LayerLinear(_, ref lk) => {
                                let (rows, cols) = (shape[0], shape[1]);
                                let data = raw_to_bf16(&raw, dtype);
                                drop(raw);
                                let bf16 = LinearWeight::Bf16 { rows, cols, data };
                                let q = quantize_slot_linear(
                                    &bf16,
                                    &other,
                                    cfg.num_hidden_layers,
                                    profile,
                                    is_gguf,
                                    imatrix.as_ref(),
                                    opts.threads,
                                );
                                drop(bf16);
                                match lk {
                                    LinearKind::Q => pl.q_proj = Some(q),
                                    LinearKind::K => pl.k_proj = Some(q),
                                    LinearKind::V => pl.v_proj = Some(q),
                                    LinearKind::O => pl.o_proj = Some(q),
                                    LinearKind::DenseGate => pl.dense_gate = Some(q),
                                    LinearKind::DenseUp => pl.dense_up = Some(q),
                                    LinearKind::DenseDown => pl.dense_down = Some(q),
                                    LinearKind::SharedGate => pl.shared_gate = Some(q),
                                    LinearKind::SharedUp => pl.shared_up = Some(q),
                                    LinearKind::SharedDown => pl.shared_down = Some(q),
                                }
                            }
                            TensorSlot::MoeExpertLinear(_, e, ref ek) => {
                                let (rows, cols) = (shape[0], shape[1]);
                                let data = raw_to_bf16(&raw, dtype);
                                drop(raw);
                                let bf16 = LinearWeight::Bf16 { rows, cols, data };
                                let q = quantize_slot_linear(
                                    &bf16,
                                    &other,
                                    cfg.num_hidden_layers,
                                    profile,
                                    is_gguf,
                                    imatrix.as_ref(),
                                    opts.threads,
                                );
                                drop(bf16);
                                if e < pl.experts.len() {
                                    match ek {
                                        ExpertProjKind::Gate => pl.experts[e].gate_proj = Some(q),
                                        ExpertProjKind::Up => pl.experts[e].up_proj = Some(q),
                                        ExpertProjKind::Down => pl.experts[e].down_proj = Some(q),
                                    }
                                }
                            }
                            _ => {}
                        }
                        pl.received += 1;

                        // As soon as all expected tensors for layer `l` have arrived & quantized,
                        // serialize immediately and free RAM!
                        if expected_per_layer[l] > 0 && pl.received >= expected_per_layer[l] {
                            let pl_done = partial_layers.remove(&l).unwrap();
                            let mut layer = pl_done.finalize(&cfg, l)?;
                            apply_qmax_to_layer(&mut layer, crate::engine::DEFAULT_ACTIVATION_QMAX as i32);
                            body_bytes += layer.body_bytes();
                            body_weights += layer.body_weights();
                            active_bytes += layer.active_body_bytes();
                            layers_completed += 1;

                            if is_gguf {
                                if let Some(gw) = gguf_writer.as_mut() {
                                    write_layer_to_gguf(gw, l, &layer)?;
                                } else {
                                    gguf_pending_layers.push((l, layer));
                                }
                            } else if header_written && l == next_layer_to_write {
                                let w = out_writer.as_mut().unwrap();
                                write_layer(w, &layer)?;
                                next_layer_to_write += 1;
                                while spill.copy_layer_to(next_layer_to_write, w)? {
                                    next_layer_to_write += 1;
                                }
                            } else {
                                spill.write_layer(l, &layer)?;
                            }

                            let elapsed = t_start.elapsed().as_secs_f64().max(1e-6);
                            let dl_mb = dl_bytes.load(Ordering::Relaxed) as f64 / (1024.0 * 1024.0);
                            let q_mb = body_bytes as f64 / (1024.0 * 1024.0);
                            eprintln!(
                                "  [stream] layer {:>2}/{} done | dl {:.1} MB ({:.1} MB/s) | quant body {:.1} MB | 0 B raw on disk",
                                layers_completed,
                                cfg.num_hidden_layers,
                                dl_mb,
                                dl_mb / elapsed,
                                q_mb
                            );
                        }
                    }
                }
            }
        }
    }

    let _ = producer.join();
    if let Some(e) = prod_err {
        spill.cleanup();
        return Err(e);
    }

    // Flush header + any remaining spilled layers
    let use_separate_lm = !cfg.tie_word_embeddings && has_lm_head;
    if is_gguf && gguf_writer.is_none() {
        maybe_open_gguf(
            &mut gguf_writer,
            &mut parsed_tokenizer,
            &mut parsed_chat_template,
            use_separate_lm,
            has_qk_norm,
            has_qkv_bias,
            shared_expert_inter,
            has_shared_expert_gate,
        )?;
    }
    try_flush_header_and_layers(
        &mut header_written,
        &mut out_writer,
        &mut gguf_writer,
        &mut next_layer_to_write,
        &mut embed_raw,
        &mut lm_head_quant,
        &mut embed_for_tied_fallback,
        &mut final_norm,
        &mut spill,
        &mut gguf_pending_layers,
        use_separate_lm,
    )?;

    if is_gguf {
        if layers_completed != cfg.num_hidden_layers {
            return Err(format!(
                "incomplete model stream: wrote {layers_completed}/{} layers",
                cfg.num_hidden_layers
            ));
        }
        if let Some(gw) = gguf_writer {
            gw.finish()?;
        } else {
            return Err("GGUF writer was never initialized".to_string());
        }
    } else {
        if !header_written {
            return Err("incomplete model stream: missing embed_tokens, lm_head, or final_norm".to_string());
        }
        if next_layer_to_write != cfg.num_hidden_layers {
            return Err(format!(
                "incomplete model stream: wrote {next_layer_to_write}/{} layers",
                cfg.num_hidden_layers
            ));
        }
        if let Some(mut w) = out_writer {
            w.flush().map_err(|e| e.to_string())?;
        }
    }
    spill.cleanup();

    let fspr_bytes = fs::metadata(out_path).map(|m| m.len()).unwrap_or(0);
    Ok(StreamQuantStats {
        profile,
        num_layers: cfg.num_hidden_layers,
        bytes_downloaded: dl_bytes.load(Ordering::Relaxed),
        fspr_bytes,
        body_bytes,
        body_weights,
        active_bytes,
        elapsed_secs: t_start.elapsed().as_secs_f64(),
        tokenizer_path,
        imatrix_used: imatrix.is_some(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::RopeScaling;
    use crate::format::{load_fspr, quantize_hf_streaming_to_fspr};
    use std::net::TcpListener;

    /// Write a valid safetensors shard file from `(name, dtype, shape, raw_bytes)` entries.
    fn write_safetensors_file(
        path: &Path,
        tensors: &[(&str, &str, &[usize], Vec<u8>)],
    ) {
        let mut offset = 0usize;
        let mut hdr = String::from("{");
        for (i, (name, dtype, shape, raw)) in tensors.iter().enumerate() {
            if i > 0 {
                hdr.push(',');
            }
            let end = offset + raw.len();
            let sh_str: Vec<String> = shape.iter().map(|s| s.to_string()).collect();
            hdr.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{offset},{end}]}}",
                sh_str.join(",")
            ));
            offset = end;
        }
        hdr.push('}');
        let hdr_bytes = hdr.as_bytes();
        let mut f = File::create(path).unwrap();
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
        f.write_all(hdr_bytes).unwrap();
        for (_, _, _, raw) in tensors {
            f.write_all(raw).unwrap();
        }
    }

    fn bf16_bytes(rows: usize, cols: usize, seed: u64) -> Vec<u8> {
        let mut st = seed;
        let mut out = Vec::with_capacity(rows * cols * 2);
        for _ in 0..rows * cols {
            st = st
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let v = (((st >> 33) % 200) as f32 - 100.0) * 0.002;
            out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
        }
        out
    }

    fn f32_bytes(len: usize, val: f32) -> Vec<u8> {
        let mut out = Vec::with_capacity(len * 4);
        for i in 0..len {
            let v = val + (i as f32) * 1e-4;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    /// Minimal local HTTP/1.1 static file server for offline streaming tests.
    fn spawn_test_http_server(root: PathBuf) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base_url = format!("http://127.0.0.1:{port}");
        let handle = std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut s) = stream else { break };
                let mut req_buf = [0u8; 4096];
                let n = s.read(&mut req_buf).unwrap_or(0);
                if n == 0 {
                    continue;
                }
                let req = String::from_utf8_lossy(&req_buf[..n]);
                let path = req
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/");
                if path == "/__shutdown" {
                    let _ = s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nOK");
                    break;
                }
                let rel = path.trim_start_matches('/');
                let file_path = root.join(rel);
                if let Ok(data) = fs::read(&file_path) {
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        data.len()
                    );
                    let _ = s.write_all(hdr.as_bytes());
                    let _ = s.write_all(&data);
                } else {
                    let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n");
                }
            }
        });
        (base_url, handle)
    }

    #[test]
    fn verify_streaming_http_sharded_moe_byte_exact_vs_offline_fspr() {
        let tmp = std::env::temp_dir().join("twindragon_stream_dl_moe_test");
        let _ = fs::remove_dir_all(&tmp);
        let hf_dir = tmp.join("hf_repo");
        fs::create_dir_all(&hf_dir).unwrap();

        // Tiny 2-layer Qwen3-MoE repo split across 2 shards (embed+L0 in shard1, L1+norm+lm_head in shard2)
        let d = 256usize;
        let qd = 256usize;
        let kvd = 128usize;
        let hd = 64usize;
        let vocab = 128usize;
        let n_exp = 4usize;
        let e_inter = 256usize;

        let cfg_json = format!(
            "{{\"model_type\":\"qwen3_moe\",\"hidden_size\":{d},\"intermediate_size\":{e_inter},\"moe_intermediate_size\":{e_inter},\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":{hd},\"vocab_size\":{vocab},\"rms_norm_eps\":1e-6,\"rope_theta\":10000.0,\"tie_word_embeddings\":false,\"num_experts\":{n_exp},\"num_experts_per_tok\":2,\"norm_topk_prob\":true}}"
        );
        fs::write(hf_dir.join("config.json"), &cfg_json).unwrap();
        fs::write(hf_dir.join("tokenizer.json"), "{\"test\":true}").unwrap();

        let make_layer_tensors = |l: usize| -> Vec<(String, &'static str, Vec<usize>, Vec<u8>)> {
            let p = format!("model.layers.{l}");
            let s = (l as u64 + 1) * 1000;
            let mut v = vec![
                (format!("{p}.input_layernorm.weight"), "F32", vec![d], f32_bytes(d, 1.0)),
                (format!("{p}.post_attention_layernorm.weight"), "F32", vec![d], f32_bytes(d, 1.0)),
                (format!("{p}.self_attn.q_norm.weight"), "F32", vec![hd], f32_bytes(hd, 1.0)),
                (format!("{p}.self_attn.k_norm.weight"), "F32", vec![hd], f32_bytes(hd, 1.0)),
                (format!("{p}.self_attn.q_proj.weight"), "BF16", vec![qd, d], bf16_bytes(qd, d, s + 1)),
                (format!("{p}.self_attn.k_proj.weight"), "BF16", vec![kvd, d], bf16_bytes(kvd, d, s + 2)),
                (format!("{p}.self_attn.v_proj.weight"), "BF16", vec![kvd, d], bf16_bytes(kvd, d, s + 3)),
                (format!("{p}.self_attn.o_proj.weight"), "BF16", vec![d, qd], bf16_bytes(d, qd, s + 4)),
                (format!("{p}.mlp.gate.weight"), "F32", vec![n_exp, d], f32_bytes(n_exp * d, 0.01)),
            ];
            for e in 0..n_exp {
                let ep = format!("{p}.mlp.experts.{e}");
                v.push((format!("{ep}.gate_proj.weight"), "BF16", vec![e_inter, d], bf16_bytes(e_inter, d, s + 10 + e as u64 * 3)));
                v.push((format!("{ep}.up_proj.weight"), "BF16", vec![e_inter, d], bf16_bytes(e_inter, d, s + 11 + e as u64 * 3)));
                v.push((format!("{ep}.down_proj.weight"), "BF16", vec![d, e_inter], bf16_bytes(d, e_inter, s + 12 + e as u64 * 3)));
            }
            v
        };

        let mut shard1_owned = vec![(
            "model.embed_tokens.weight".to_string(),
            "BF16",
            vec![vocab, d],
            bf16_bytes(vocab, d, 42),
        )];
        shard1_owned.extend(make_layer_tensors(0));
        // Add an unused auxiliary tensor to verify stream skipping works cleanly!
        shard1_owned.push((
            "model.layers.0.self_attn.rotary_emb.inv_freq".to_string(),
            "F32",
            vec![32],
            f32_bytes(32, 0.5),
        ));

        let mut shard2_owned = make_layer_tensors(1);
        shard2_owned.push(("model.norm.weight".to_string(), "F32", vec![d], f32_bytes(d, 1.0)));
        shard2_owned.push((
            "lm_head.weight".to_string(),
            "BF16",
            vec![vocab, d],
            bf16_bytes(vocab, d, 99),
        ));

        let s1_name = "model-00001-of-00002.safetensors";
        let s2_name = "model-00002-of-00002.safetensors";
        let s1_refs: Vec<(&str, &str, &[usize], Vec<u8>)> = shard1_owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.clone()))
            .collect();
        let s2_refs: Vec<(&str, &str, &[usize], Vec<u8>)> = shard2_owned
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.clone()))
            .collect();
        write_safetensors_file(&hf_dir.join(s1_name), &s1_refs);
        write_safetensors_file(&hf_dir.join(s2_name), &s2_refs);

        // Build model.safetensors.index.json
        let mut wmap = String::from("{\"weight_map\":{");
        let mut first = true;
        for (n, _, _, _) in &shard1_owned {
            if !first { wmap.push(','); }
            first = false;
            wmap.push_str(&format!("\"{n}\":\"{s1_name}\""));
        }
        for (n, _, _, _) in &shard2_owned {
            wmap.push_str(&format!(",\"{n}\":\"{s2_name}\""));
        }
        wmap.push_str("}}");
        fs::write(hf_dir.join("model.safetensors.index.json"), &wmap).unwrap();

        // 1. Offline reference quantization
        let offline_fspr = tmp.join("offline.fspr");
        quantize_hf_streaming_to_fspr(&hf_dir, &offline_fspr, QuantProfile::MoeH34, 2)
            .expect("offline quantize failed");

        // 2. Streaming HTTP download + on-the-fly quantization
        let (base_url, srv) = spawn_test_http_server(hf_dir.clone());
        let stream_dir = tmp.join("stream_out");
        let streamed_fspr = stream_dir.join("streamed.fspr");
        let mut opts = StreamQuantOptions::new(&base_url, 2);
        opts.profile = Some(QuantProfile::MoeH34);
        let stats = stream_download_and_quantize_to_fspr(&opts, &streamed_fspr)
            .expect("streaming download+quantize failed");

        // Shut down local test server cleanly
        let _ = fetch_bytes(&format!("{base_url}/__shutdown"), None, &Arc::new(AtomicU64::new(0)));
        let _ = srv.join();

        assert_eq!(stats.profile, QuantProfile::MoeH34);
        assert_eq!(stats.num_layers, 2);
        assert!(stats.bytes_downloaded > 0);
        assert!(stream_dir.join("tokenizer.json").exists());

        // 3. Assert BYTE-FOR-BYTE identical .fspr output!
        let bytes_offline = fs::read(&offline_fspr).unwrap();
        let bytes_streamed = fs::read(&streamed_fspr).unwrap();
        assert_eq!(
            bytes_offline, bytes_streamed,
            "Stream-quantized .fspr must be 100% byte-for-byte identical to offline quantize!"
        );

        // 4. Verify the streamed .fspr loads cleanly and runs inference!
        let loaded = load_fspr(&streamed_fspr, 32).expect("load_fspr on streamed file failed");
        assert_eq!(loaded.cfg.rope_scaling, RopeScaling::None);
        assert_eq!(loaded.layers.len(), 2);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn verify_streaming_http_single_file_dense_tied_byte_exact() {
        let tmp = std::env::temp_dir().join("twindragon_stream_dl_dense_test");
        let _ = fs::remove_dir_all(&tmp);
        let hf_dir = tmp.join("hf_dense");
        fs::create_dir_all(&hf_dir).unwrap();

        let d = 256usize;
        let inter = 256usize;
        let qd = 256usize;
        let kvd = 128usize;
        let hd = 64usize;
        let vocab = 128usize;

        let cfg_json = format!(
            "{{\"model_type\":\"qwen3\",\"hidden_size\":{d},\"intermediate_size\":{inter},\"num_hidden_layers\":2,\"num_attention_heads\":4,\"num_key_value_heads\":2,\"head_dim\":{hd},\"vocab_size\":{vocab},\"rms_norm_eps\":1e-6,\"rope_theta\":1000000.0,\"tie_word_embeddings\":true}}"
        );
        fs::write(hf_dir.join("config.json"), &cfg_json).unwrap();

        // Single model.safetensors where model.norm.weight arrives AFTER all layers (tests quantized spill + stitch!)
        let mut tensors: Vec<(String, &'static str, Vec<usize>, Vec<u8>)> = Vec::new();
        for l in 0..2usize {
            let p = format!("model.layers.{l}");
            let s = (l as u64 + 1) * 777;
            tensors.push((format!("{p}.input_layernorm.weight"), "F32", vec![d], f32_bytes(d, 1.0)));
            tensors.push((format!("{p}.post_attention_layernorm.weight"), "F32", vec![d], f32_bytes(d, 1.0)));
            tensors.push((format!("{p}.self_attn.q_proj.weight"), "BF16", vec![qd, d], bf16_bytes(qd, d, s + 1)));
            tensors.push((format!("{p}.self_attn.k_proj.weight"), "BF16", vec![kvd, d], bf16_bytes(kvd, d, s + 2)));
            tensors.push((format!("{p}.self_attn.v_proj.weight"), "BF16", vec![kvd, d], bf16_bytes(kvd, d, s + 3)));
            tensors.push((format!("{p}.self_attn.q_proj.bias"), "F32", vec![qd], f32_bytes(qd, 0.01)));
            tensors.push((format!("{p}.self_attn.k_proj.bias"), "F32", vec![kvd], f32_bytes(kvd, -0.01)));
            tensors.push((format!("{p}.self_attn.v_proj.bias"), "F32", vec![kvd], f32_bytes(kvd, 0.02)));
            tensors.push((format!("{p}.self_attn.o_proj.weight"), "BF16", vec![d, qd], bf16_bytes(d, qd, s + 4)));
            tensors.push((format!("{p}.mlp.gate_proj.weight"), "BF16", vec![inter, d], bf16_bytes(inter, d, s + 5)));
            tensors.push((format!("{p}.mlp.up_proj.weight"), "BF16", vec![inter, d], bf16_bytes(inter, d, s + 6)));
            tensors.push((format!("{p}.mlp.down_proj.weight"), "BF16", vec![d, inter], bf16_bytes(d, inter, s + 7)));
        }
        tensors.push(("model.embed_tokens.weight".to_string(), "BF16", vec![vocab, d], bf16_bytes(vocab, d, 55)));
        tensors.push(("model.norm.weight".to_string(), "F32", vec![d], f32_bytes(d, 1.0)));

        let refs: Vec<(&str, &str, &[usize], Vec<u8>)> = tensors
            .iter()
            .map(|(n, dt, sh, b)| (n.as_str(), *dt, sh.as_slice(), b.clone()))
            .collect();
        write_safetensors_file(&hf_dir.join("model.safetensors"), &refs);

        let offline_fspr = tmp.join("offline_dense.fspr");
        quantize_hf_streaming_to_fspr(&hf_dir, &offline_fspr, QuantProfile::H4DotA7, 2)
            .expect("offline dense quantize failed");

        let (base_url, srv) = spawn_test_http_server(hf_dir.clone());
        let streamed_fspr = tmp.join("streamed_dense.fspr");
        let mut opts = StreamQuantOptions::new(&base_url, 2);
        opts.download_tokenizer = false;
        let stats = stream_download_and_quantize_to_fspr(&opts, &streamed_fspr)
            .expect("streaming dense download+quantize failed");

        let _ = fetch_bytes(&format!("{base_url}/__shutdown"), None, &Arc::new(AtomicU64::new(0)));
        let _ = srv.join();

        assert_eq!(stats.profile, QuantProfile::H4DotA7); // auto-selected for Dense!
        assert_eq!(
            fs::read(&offline_fspr).unwrap(),
            fs::read(&streamed_fspr).unwrap(),
            "Single-file tied Dense stream-quantized .fspr must be byte-for-byte identical!"
        );
        assert!(!tmp.join("streamed_dense.fspr.qspill.tmp").exists());

        // Also verify streaming directly into default Twindragon-GGUF format matches offline quantize_hf_streaming_to_gguf!
        let tok_json = r#"{"model":{"vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},"added_tokens":[{"id":3,"content":"<|im_end|>"}]}"#;
        fs::write(hf_dir.join("tokenizer.json"), tok_json).unwrap();
        let offline_gguf = tmp.join("offline_dense.gguf");
        crate::gguf::quantize_hf_streaming_to_gguf(&hf_dir, &offline_gguf, QuantProfile::H4DotA7, 2)
            .expect("offline dense gguf quantize failed");

        let (base_url2, srv2) = spawn_test_http_server(hf_dir.clone());
        let streamed_gguf = tmp.join("streamed_dense.gguf");
        let mut opts2 = StreamQuantOptions::new(&base_url2, 2);
        opts2.download_tokenizer = true;
        let stats_gguf = stream_download_and_quantize_to_gguf(&opts2, &streamed_gguf)
            .expect("streaming dense gguf download+quantize failed");
        let _ = fetch_bytes(&format!("{base_url2}/__shutdown"), None, &Arc::new(AtomicU64::new(0)));
        let _ = srv2.join();

        assert_eq!(stats_gguf.profile, QuantProfile::H4DotA7);
        assert!(!stats_gguf.imatrix_used, "zero-cal stream must set imatrix_used = false");
        assert_eq!(
            crate::gguf::read_gguf_calibration(&streamed_gguf).unwrap().as_deref(),
            Some("zero-cal")
        );
        assert!(!tmp.join("streamed_dense.gguf.qspill.tmp").exists());
        let (m_off, tok_off, fmt_off) = crate::gguf::load_checkpoint(&offline_gguf, 64).unwrap();
        let (m_str, tok_str, fmt_str) = crate::gguf::load_checkpoint(&streamed_gguf, 64).unwrap();
        assert_eq!(fmt_off, CheckpointFormat::Gguf);
        assert_eq!(fmt_str, CheckpointFormat::Gguf);
        assert!(tok_off.is_some() && tok_str.is_some());
        assert_eq!(
            tok_str.unwrap().encode("ab<|im_end|>"),
            vec![2, 3],
            "streamed GGUF must embed tokenizer cleanly"
        );
        let mut kv1 = crate::engine::KvCache::new(&m_off.cfg, 64, crate::engine::KvPrecision::F32);
        let mut sc1 = crate::engine::DecodeScratch::new(&m_off.cfg, 64);
        let mut kv2 = crate::engine::KvCache::new(&m_str.cfg, 64, crate::engine::KvPrecision::F32);
        let mut sc2 = crate::engine::DecodeScratch::new(&m_str.cfg, 64);
        m_off.prefill(&[0, 1, 2], 0, &mut kv1, &mut sc1, 2);
        m_str.prefill(&[0, 1, 2], 0, &mut kv2, &mut sc2, 2);
        let max_diff = sc1
            .logits
            .iter()
            .zip(sc2.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff < 1e-5, "streamed GGUF vs offline GGUF logit mismatch: {max_diff}");

        // Also verify remote HTTP `--imatrix <url>` streaming into GGUF matches offline imatrix GGUF
        // and records `twindragon.calibration = "imatrix"`!
        let im_path = hf_dir.join("model.imatrix.dat");
        {
            let mut im_bytes = Vec::new();
            let tensor_names = [
                "blk.0.attn_q.weight",
                "blk.0.ffn_down.weight",
                "blk.1.ffn_down.weight",
            ];
            im_bytes.extend_from_slice(&(tensor_names.len() as i32).to_le_bytes());
            for (idx, name) in tensor_names.iter().enumerate() {
                let nb = name.as_bytes();
                im_bytes.extend_from_slice(&(nb.len() as i32).to_le_bytes());
                im_bytes.extend_from_slice(nb);
                im_bytes.extend_from_slice(&4i32.to_le_bytes()); // ncall
                im_bytes.extend_from_slice(&(d as i32).to_le_bytes()); // nval
                for c in 0..d {
                    let v = if c < 64 { 400.0 + idx as f32 } else { 4.0 };
                    im_bytes.extend_from_slice(&v.to_le_bytes());
                }
            }
            fs::write(&im_path, &im_bytes).unwrap();
        }
        let im_tbl = ImatrixTable::load_file(&im_path).expect("load test imatrix failed");
        let offline_im_gguf = tmp.join("offline_dense_im.gguf");
        crate::gguf::quantize_hf_streaming_to_gguf_with_imatrix(
            &hf_dir,
            &offline_im_gguf,
            QuantProfile::H4DotA7,
            Some(&im_tbl),
            2,
        )
        .expect("offline imatrix gguf quantize failed");
        assert_eq!(
            crate::gguf::read_gguf_calibration(&offline_im_gguf).unwrap().as_deref(),
            Some("imatrix")
        );

        let (base_url3, srv3) = spawn_test_http_server(hf_dir.clone());
        let streamed_im_gguf = tmp.join("streamed_dense_im.gguf");
        let mut opts3 = StreamQuantOptions::new(&base_url3, 2);
        opts3.download_tokenizer = false;
        opts3.imatrix_path = Some(format!("{base_url3}/model.imatrix.dat"));
        let stats_im = stream_download_and_quantize_to_gguf(&opts3, &streamed_im_gguf)
            .expect("streaming imatrix gguf download+quantize failed");
        let _ = fetch_bytes(&format!("{base_url3}/__shutdown"), None, &Arc::new(AtomicU64::new(0)));
        let _ = srv3.join();

        assert!(stats_im.imatrix_used, "imatrix stream must set imatrix_used = true");
        assert_eq!(
            crate::gguf::read_gguf_calibration(&streamed_im_gguf).unwrap().as_deref(),
            Some("imatrix")
        );
        let (m_im_off, _, _) = crate::gguf::load_checkpoint(&offline_im_gguf, 64).unwrap();
        let (m_im_str, _, _) = crate::gguf::load_checkpoint(&streamed_im_gguf, 64).unwrap();
        let mut kv3 = crate::engine::KvCache::new(&m_im_off.cfg, 64, crate::engine::KvPrecision::F32);
        let mut sc3 = crate::engine::DecodeScratch::new(&m_im_off.cfg, 64);
        let mut kv4 = crate::engine::KvCache::new(&m_im_str.cfg, 64, crate::engine::KvPrecision::F32);
        let mut sc4 = crate::engine::DecodeScratch::new(&m_im_str.cfg, 64);
        m_im_off.prefill(&[0, 1, 2], 0, &mut kv3, &mut sc3, 2);
        m_im_str.prefill(&[0, 1, 2], 0, &mut kv4, &mut sc4, 2);
        let im_diff = sc3
            .logits
            .iter()
            .zip(sc4.logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(im_diff < 1e-5, "streamed imatrix GGUF vs offline imatrix GGUF mismatch: {im_diff}");

        let _ = fs::remove_dir_all(&tmp);
    }
}

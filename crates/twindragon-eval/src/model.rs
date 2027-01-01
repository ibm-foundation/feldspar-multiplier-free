// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Pure-Rust Llama / Qwen2 / Qwen3 Transformer engine with pluggable quantization backends:
//! - BF16 AVX2 / Arm NEON exact reference
//! - Authentic `llama.cpp Q4_K_M` (`Q4_K × Q8_K` AVX2/NEON + `Q6_K × Q8_K` on sensitive layers)
//! - Twindragon v0.2 `H-Twist` (`HTwistGroupedMatrix` bit-exact multiplier-free AVX2/NEON + online FWHT)

use crate::json::parse_json;
use crate::safetensors::{bf16_to_f32, SafetensorsReader};
use twindragon_kernels::{
    matvec_htwist_dot_grouped_par, matvec_htwist_grouped_par, matvec_q4k_q8k_par,
    matvec_q6k_q8k_par, quantize_q8_k, HTwistGroupedDotMatrix, HTwistGroupedMatrix, Q4KMatrix,
    Q6KMatrix,
};
use std::fs;
use std::path::Path;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;
#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[derive(Clone, Debug)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    #[allow(dead_code)]
    pub tie_word_embeddings: bool,
}

impl ModelConfig {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        let j = parse_json(&text)?;
        let hidden_size = j.get("hidden_size").and_then(|v| v.as_usize()).ok_or("hidden_size")?;
        let intermediate_size = j
            .get("intermediate_size")
            .and_then(|v| v.as_usize())
            .ok_or("intermediate_size")?;
        let num_hidden_layers = j
            .get("num_hidden_layers")
            .and_then(|v| v.as_usize())
            .ok_or("num_hidden_layers")?;
        let num_attention_heads = j
            .get("num_attention_heads")
            .and_then(|v| v.as_usize())
            .ok_or("num_attention_heads")?;
        let num_key_value_heads = j
            .get("num_key_value_heads")
            .and_then(|v| v.as_usize())
            .unwrap_or(num_attention_heads);
        let head_dim = j
            .get("head_dim")
            .and_then(|v| v.as_usize())
            .unwrap_or(hidden_size / num_attention_heads);
        let vocab_size = j.get("vocab_size").and_then(|v| v.as_usize()).ok_or("vocab_size")?;
        let rms_norm_eps = j.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(1e-6) as f32;
        let rope_theta = j.get("rope_theta").and_then(|v| v.as_f64()).unwrap_or(10000.0);
        let tie_word_embeddings = j
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
        })
    }
}

/// Pluggable quantized or BF16 linear projection weight.
#[derive(Clone)]
pub enum LinearWeight {
    Bf16 {
        rows: usize,
        cols: usize,
        data: Vec<u16>,
    },
    Q4K(Q4KMatrix),
    Q6K(Q6KMatrix),
    #[allow(dead_code)]
    HTwist {
        mat: HTwistGroupedMatrix,
        qmax: i32, // 127 for A8 (matching Q8_K), 31 for A6 1-plane
    },
    HTwistDot {
        mat: HTwistGroupedDotMatrix,
        qmax: i32, // 127 for A8, 63 for A7 x-side twist
    },
}

impl LinearWeight {
    pub fn rows(&self) -> usize {
        match self {
            LinearWeight::Bf16 { rows, .. } => *rows,
            LinearWeight::Q4K(m) => m.rows,
            LinearWeight::Q6K(m) => m.rows,
            LinearWeight::HTwist { mat, .. } => mat.mat.rows,
            LinearWeight::HTwistDot { mat, .. } => mat.mat.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            LinearWeight::Bf16 { cols, .. } => *cols,
            LinearWeight::Q4K(m) => m.cols,
            LinearWeight::Q6K(m) => m.cols,
            LinearWeight::HTwist { mat, .. } => mat.mat.chunks * 4,
            LinearWeight::HTwistDot { mat, .. } => mat.mat.chunks * 4,
        }
    }

    pub fn packed_bytes(&self) -> usize {
        match self {
            LinearWeight::Bf16 { data, .. } => data.len() * 2,
            LinearWeight::Q4K(m) => m.byte_size(),
            LinearWeight::Q6K(m) => m.byte_size(),
            LinearWeight::HTwist { mat, .. } => mat.packed_bytes,
            LinearWeight::HTwistDot { mat, .. } => mat.packed_bytes,
        }
    }

    pub fn num_weights(&self) -> usize {
        self.rows() * self.cols()
    }

    /// Execute `out = W * x` using the backend's active SIMD kernel (AVX2 / Arm NEON / scalar).
    pub fn matvec(&self, x: &[f32], out: &mut [f32], num_threads: usize) {
        match self {
            LinearWeight::Bf16 { rows, cols, data } => {
                matvec_bf16_par(data, *rows, *cols, x, out, num_threads);
            }
            LinearWeight::Q4K(m) => {
                let xq = quantize_q8_k(x);
                matvec_q4k_q8k_par(m, &xq, out, num_threads);
            }
            LinearWeight::Q6K(m) => {
                let xq = quantize_q8_k(x);
                matvec_q6k_q8k_par(m, &xq, out, num_threads);
            }
            LinearWeight::HTwist { mat, qmax } => {
                matvec_htwist_grouped_par(mat, x, out, *qmax, num_threads);
            }
            LinearWeight::HTwistDot { mat, qmax } => {
                matvec_htwist_dot_grouped_par(mat, x, out, *qmax, num_threads);
            }
        }
    }
}

/// Fast multi-threaded AVX2 / Arm NEON BF16 matvec for exact reference and lm_head.
pub fn matvec_bf16_par(
    w_bf16: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    num_threads: usize,
) {
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), rows);
    twindragon_kernels::parallel_for_mut(out, 1, num_threads, |r0, r1, out_chunk| {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                matvec_bf16_avx2_slice(w_bf16, cols, x, out_chunk, r0, r1);
            }
            return;
        }
        #[cfg(target_arch = "aarch64")]
        {
            unsafe {
                matvec_bf16_neon_slice(w_bf16, cols, x, out_chunk, r0, r1);
            }
            return;
        }
        #[allow(unreachable_code)]
        for r in r0..r1 {
            let row = &w_bf16[r * cols..(r + 1) * cols];
            let mut sum = 0.0f32;
            for c in 0..cols {
                sum += bf16_to_f32(row[c]) * x[c];
            }
            out_chunk[r - r0] = sum;
        }
    });
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn matvec_bf16_avx2_slice(
    w_bf16: &[u16],
    cols: usize,
    x: &[f32],
    out_slice: &mut [f32],
    r0: usize,
    r1: usize,
) {
    let cols8 = cols & !7;
    for r in r0..r1 {
        let row_ptr = w_bf16.as_ptr().add(r * cols);
        let mut acc = _mm256_setzero_ps();
        let mut c = 0usize;
        while c < cols8 {
            let b16 = _mm_loadu_si128(row_ptr.add(c) as *const __m128i);
            let w32_bits = _mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16);
            let wf = _mm256_castsi256_ps(w32_bits);
            let xf = _mm256_loadu_ps(x.as_ptr().add(c));
            acc = _mm256_fmadd_ps(wf, xf, acc);
            c += 8;
        }
        let mut buf = [0.0f32; 8];
        _mm256_storeu_ps(buf.as_mut_ptr(), acc);
        let mut sum: f32 = buf.iter().sum();
        while c < cols {
            sum += bf16_to_f32(*row_ptr.add(c)) * x[c];
            c += 1;
        }
        out_slice[r - r0] = sum;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn matvec_bf16_neon_slice(
    w_bf16: &[u16],
    cols: usize,
    x: &[f32],
    out_slice: &mut [f32],
    r0: usize,
    r1: usize,
) {
    let cols8 = cols & !7;
    for r in r0..r1 {
        let row_ptr = w_bf16.as_ptr().add(r * cols);
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut c = 0usize;
        while c < cols8 {
            let b16 = vld1q_u16(row_ptr.add(c));
            let w0 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(b16))));
            let w1 = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_high_u16(b16)));
            let x0 = vld1q_f32(x.as_ptr().add(c));
            let x1 = vld1q_f32(x.as_ptr().add(c + 4));
            acc0 = vfmaq_f32(acc0, w0, x0);
            acc1 = vfmaq_f32(acc1, w1, x1);
            c += 8;
        }
        let mut sum = vaddvq_f32(vaddq_f32(acc0, acc1));
        while c < cols {
            sum += bf16_to_f32(*row_ptr.add(c)) * x[c];
            c += 1;
        }
        out_slice[r - r0] = sum;
    }
}

#[derive(Clone)]
pub struct TransformerLayer {
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub o_proj: LinearWeight,
    pub gate_proj: LinearWeight,
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

impl TransformerLayer {
    pub fn total_linear_bytes(&self) -> usize {
        self.q_proj.packed_bytes()
            + self.k_proj.packed_bytes()
            + self.v_proj.packed_bytes()
            + self.o_proj.packed_bytes()
            + self.gate_proj.packed_bytes()
            + self.up_proj.packed_bytes()
            + self.down_proj.packed_bytes()
    }

    pub fn total_linear_weights(&self) -> usize {
        self.q_proj.num_weights()
            + self.k_proj.num_weights()
            + self.v_proj.num_weights()
            + self.o_proj.num_weights()
            + self.gate_proj.num_weights()
            + self.up_proj.num_weights()
            + self.down_proj.num_weights()
    }
}

/// Complete Llama / Qwen2 / Qwen3 model.
pub struct TransformerModel {
    pub cfg: ModelConfig,
    pub embed_bf16: Vec<u16>,
    pub lm_head_bf16: Vec<u16>,
    pub final_norm: Vec<f32>,
    pub layers: Vec<TransformerLayer>,
    /// Precomputed RoPE cos/sin tables `[max_seq * (head_dim / 2)]`.
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    max_seq: usize,
}

pub struct KvCache {
    pub k: Vec<Vec<f32>>, // [num_layers][max_seq * kv_dim]
    pub v: Vec<Vec<f32>>,
    #[allow(dead_code)]
    pub max_seq: usize,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig, max_seq: usize) -> Self {
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        Self {
            k: vec![vec![0.0f32; max_seq * kv_dim]; cfg.num_hidden_layers],
            v: vec![vec![0.0f32; max_seq * kv_dim]; cfg.num_hidden_layers],
            max_seq,
        }
    }
}

impl TransformerModel {
    pub fn load_bf16<P: AsRef<Path>>(model_dir: P, max_seq: usize) -> Result<Self, String> {
        let dir = model_dir.as_ref();
        let cfg = ModelConfig::from_file(dir.join("config.json"))?;
        let st = SafetensorsReader::open(dir.join("model.safetensors"))?;

        let embed_bf16 = st.read_bf16_raw("model.embed_tokens.weight")?;
        let lm_head_bf16 = if st.contains("lm_head.weight") {
            st.read_bf16_raw("lm_head.weight")?
        } else {
            embed_bf16.clone()
        };
        let final_norm = st.read_f32("model.norm.weight")?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let load_lin = |suffix: &str| -> Result<LinearWeight, String> {
                let name = format!("{p}.{suffix}");
                let shape = st.shape(&name).ok_or_else(|| format!("missing {name}"))?.to_vec();
                let data = st.read_bf16_raw(&name)?;
                Ok(LinearWeight::Bf16 {
                    rows: shape[0],
                    cols: shape[1],
                    data,
                })
            };
            let q_norm_name = format!("{p}.self_attn.q_norm.weight");
            let k_norm_name = format!("{p}.self_attn.k_norm.weight");
            layers.push(TransformerLayer {
                input_norm: st.read_f32(&format!("{p}.input_layernorm.weight"))?,
                post_attn_norm: st.read_f32(&format!("{p}.post_attention_layernorm.weight"))?,
                q_norm: if st.contains(&q_norm_name) {
                    Some(st.read_f32(&q_norm_name)?)
                } else {
                    None
                },
                k_norm: if st.contains(&k_norm_name) {
                    Some(st.read_f32(&k_norm_name)?)
                } else {
                    None
                },
                q_proj: load_lin("self_attn.q_proj.weight")?,
                k_proj: load_lin("self_attn.k_proj.weight")?,
                v_proj: load_lin("self_attn.v_proj.weight")?,
                o_proj: load_lin("self_attn.o_proj.weight")?,
                gate_proj: load_lin("mlp.gate_proj.weight")?,
                up_proj: load_lin("mlp.up_proj.weight")?,
                down_proj: load_lin("mlp.down_proj.weight")?,
            });
        }

        let (rope_cos, rope_sin) = build_rope_tables(max_seq, cfg.head_dim, cfg.rope_theta);
        Ok(Self {
            cfg,
            embed_bf16,
            lm_head_bf16,
            final_norm,
            layers,
            rope_cos,
            rope_sin,
            max_seq,
        })
    }

    /// Create a shallow shell sharing embeddings/norms/RoPE, with replaced quantized layers.
    pub fn with_layers(&self, layers: Vec<TransformerLayer>) -> Self {
        Self {
            cfg: self.cfg.clone(),
            embed_bf16: self.embed_bf16.clone(),
            lm_head_bf16: self.lm_head_bf16.clone(),
            final_norm: self.final_norm.clone(),
            layers,
            rope_cos: self.rope_cos.clone(),
            rope_sin: self.rope_sin.clone(),
            max_seq: self.max_seq,
        }
    }

    pub fn body_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.total_linear_bytes()).sum()
    }

    pub fn body_bpw(&self) -> f64 {
        let bytes: usize = self.body_bytes();
        let weights: usize = self.layers.iter().map(|l| l.total_linear_weights()).sum();
        (bytes * 8) as f64 / (weights as f64)
    }

    #[inline]
    pub fn embed_token(&self, token_id: u32, out: &mut [f32]) {
        let d = self.cfg.hidden_size;
        let base = (token_id as usize) * d;
        for i in 0..d {
            out[i] = bf16_to_f32(self.embed_bf16[base + i]);
        }
    }

    /// Run a single Transformer layer `layer_idx` for a single token at `pos`, updating `h` and `kv`.
    pub fn forward_layer_token(
        &self,
        layer_idx: usize,
        pos: usize,
        h: &mut [f32],
        kv: &mut KvCache,
        num_threads: usize,
    ) {
        let cfg = &self.cfg;
        let layer = &self.layers[layer_idx];
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let half = hd / 2;

        // 1. Attention block
        let mut x_norm = vec![0.0f32; d];
        rms_norm(h, &layer.input_norm, cfg.rms_norm_eps, &mut x_norm);

        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        layer.q_proj.matvec(&x_norm, &mut q, num_threads);
        layer.k_proj.matvec(&x_norm, &mut k, num_threads);
        layer.v_proj.matvec(&x_norm, &mut v, num_threads);

        // Optional Qwen3 per-head QK-Norm
        if let Some(qn) = layer.q_norm.as_ref() {
            for head in 0..cfg.num_attention_heads {
                let s = head * hd;
                let mut tmp = vec![0.0f32; hd];
                rms_norm(&q[s..s + hd], qn, cfg.rms_norm_eps, &mut tmp);
                q[s..s + hd].copy_from_slice(&tmp);
            }
        }
        if let Some(kn) = layer.k_norm.as_ref() {
            for head in 0..cfg.num_key_value_heads {
                let s = head * hd;
                let mut tmp = vec![0.0f32; hd];
                rms_norm(&k[s..s + hd], kn, cfg.rms_norm_eps, &mut tmp);
                k[s..s + hd].copy_from_slice(&tmp);
            }
        }

        // RoPE
        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
        let sin = &self.rope_sin[pos * half..(pos + 1) * half];
        apply_rope(&mut q, cfg.num_attention_heads, hd, cos, sin);
        apply_rope(&mut k, cfg.num_key_value_heads, hd, cos, sin);

        // Write K, V into cache at `pos`
        let cache_off = pos * kv_dim;
        kv.k[layer_idx][cache_off..cache_off + kv_dim].copy_from_slice(&k);
        kv.v[layer_idx][cache_off..cache_off + kv_dim].copy_from_slice(&v);

        // Causal GQA attention
        let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let mut attn_concat = vec![0.0f32; q_dim];
        let mut scores = vec![0.0f32; pos + 1];

        for head in 0..cfg.num_attention_heads {
            let kv_head = head / gqa_group;
            let qh = &q[head * hd..(head + 1) * hd];
            let mut max_s = f32::NEG_INFINITY;
            for t in 0..=pos {
                let kh = &kv.k[layer_idx][t * kv_dim + kv_head * hd..t * kv_dim + (kv_head + 1) * hd];
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot += qh[j] * kh[j];
                }
                let sc = dot * inv_sqrt_hd;
                scores[t] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_exp = 0.0f32;
            for t in 0..=pos {
                let e = (scores[t] - max_s).exp();
                scores[t] = e;
                sum_exp += e;
            }
            let inv_sum = 1.0 / sum_exp;
            let dst = &mut attn_concat[head * hd..(head + 1) * hd];
            for t in 0..=pos {
                let p = scores[t] * inv_sum;
                let vh = &kv.v[layer_idx][t * kv_dim + kv_head * hd..t * kv_dim + (kv_head + 1) * hd];
                for j in 0..hd {
                    dst[j] += p * vh[j];
                }
            }
        }

        let mut attn_out = vec![0.0f32; d];
        layer.o_proj.matvec(&attn_concat, &mut attn_out, num_threads);
        for i in 0..d {
            h[i] += attn_out[i];
        }

        // 2. SwiGLU MLP block
        let mut m_norm = vec![0.0f32; d];
        rms_norm(h, &layer.post_attn_norm, cfg.rms_norm_eps, &mut m_norm);

        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];
        layer.gate_proj.matvec(&m_norm, &mut gate, num_threads);
        layer.up_proj.matvec(&m_norm, &mut up, num_threads);
        for i in 0..inter {
            let g = gate[i];
            gate[i] = (g / (1.0 + (-g).exp())) * up[i];
        }

        let mut mlp_out = vec![0.0f32; d];
        layer.down_proj.matvec(&gate, &mut mlp_out, num_threads);
        for i in 0..d {
            h[i] += mlp_out[i];
        }
    }

    /// Run a full token step through all layers and compute vocabulary logits.
    /// Returns `(body_secs, total_secs)` so Transformer-body speed is measured cleanly
    /// separately from the shared BF16 `lm_head`.
    pub fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        logits: &mut [f32],
        num_threads: usize,
    ) -> (f64, f64) {
        self.forward_token_opt(token_id, pos, kv, Some(logits), num_threads)
    }

    pub fn forward_token_opt(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        logits: Option<&mut [f32]>,
        num_threads: usize,
    ) -> (f64, f64) {
        let t0 = std::time::Instant::now();
        let d = self.cfg.hidden_size;
        let mut h = vec![0.0f32; d];
        self.embed_token(token_id, &mut h);
        for l in 0..self.cfg.num_hidden_layers {
            self.forward_layer_token(l, pos, &mut h, kv, num_threads);
        }
        let mut h_norm = vec![0.0f32; d];
        rms_norm(&h, &self.final_norm, self.cfg.rms_norm_eps, &mut h_norm);
        let body_secs = t0.elapsed().as_secs_f64();
        if let Some(logits_out) = logits {
            matvec_bf16_par(
                &self.lm_head_bf16,
                self.cfg.vocab_size,
                d,
                &h_norm,
                logits_out,
                num_threads,
            );
        }
        let total_secs = t0.elapsed().as_secs_f64();
        (body_secs, total_secs)
    }

    /// Stream an entire batch of sequences through layer `layer_idx` ONLY, returning:
    /// - The 4 exact input activation Hessians (`H_attn`, `H_o`, `H_mlp`, `H_down`) for layer `layer_idx`
    /// - Updated hidden states `states` ready for layer `layer_idx + 1`!
    pub fn collect_layer_hessians_and_advance(
        &self,
        layer_idx: usize,
        states: &mut [Vec<Vec<f32>>], // [num_seqs][seq_len][hidden_size]
        num_threads: usize,
    ) -> LayerHessians {
        let cfg = &self.cfg;
        let layer = &self.layers[layer_idx];
        let d = cfg.hidden_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let half = hd / 2;
        let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();

        let mut h_attn = vec![0.0f64; d * d];
        let mut h_o = vec![0.0f64; q_dim * q_dim];
        let mut h_mlp = vec![0.0f64; d * d];
        let mut h_down = vec![0.0f64; inter * inter];
        let mut n_tokens = 0usize;

        for seq in states.iter_mut() {
            let seq_len = seq.len();
            let mut k_cache = vec![0.0f32; seq_len * kv_dim];
            let mut v_cache = vec![0.0f32; seq_len * kv_dim];

            for pos in 0..seq_len {
                n_tokens += 1;
                let h = &mut seq[pos];

                let mut x_norm = vec![0.0f32; d];
                rms_norm(h, &layer.input_norm, cfg.rms_norm_eps, &mut x_norm);
                accum_outer(&mut h_attn, &x_norm);

                let mut q = vec![0.0f32; q_dim];
                let mut k = vec![0.0f32; kv_dim];
                let mut v = vec![0.0f32; kv_dim];
                layer.q_proj.matvec(&x_norm, &mut q, num_threads);
                layer.k_proj.matvec(&x_norm, &mut k, num_threads);
                layer.v_proj.matvec(&x_norm, &mut v, num_threads);

                if let Some(qn) = layer.q_norm.as_ref() {
                    for head in 0..cfg.num_attention_heads {
                        let s = head * hd;
                        let mut tmp = vec![0.0f32; hd];
                        rms_norm(&q[s..s + hd], qn, cfg.rms_norm_eps, &mut tmp);
                        q[s..s + hd].copy_from_slice(&tmp);
                    }
                }
                if let Some(kn) = layer.k_norm.as_ref() {
                    for head in 0..cfg.num_key_value_heads {
                        let s = head * hd;
                        let mut tmp = vec![0.0f32; hd];
                        rms_norm(&k[s..s + hd], kn, cfg.rms_norm_eps, &mut tmp);
                        k[s..s + hd].copy_from_slice(&tmp);
                    }
                }

                let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                apply_rope(&mut q, cfg.num_attention_heads, hd, cos, sin);
                apply_rope(&mut k, cfg.num_key_value_heads, hd, cos, sin);

                k_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&k);
                v_cache[pos * kv_dim..(pos + 1) * kv_dim].copy_from_slice(&v);

                let mut attn_concat = vec![0.0f32; q_dim];
                let mut scores = vec![0.0f32; pos + 1];
                for head in 0..cfg.num_attention_heads {
                    let kv_head = head / gqa_group;
                    let qh = &q[head * hd..(head + 1) * hd];
                    let mut max_s = f32::NEG_INFINITY;
                    for t in 0..=pos {
                        let kh = &k_cache[t * kv_dim + kv_head * hd..t * kv_dim + (kv_head + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        let sc = dot * inv_sqrt_hd;
                        scores[t] = sc;
                        if sc > max_s {
                            max_s = sc;
                        }
                    }
                    let mut sum_exp = 0.0f32;
                    for t in 0..=pos {
                        let e = (scores[t] - max_s).exp();
                        scores[t] = e;
                        sum_exp += e;
                    }
                    let inv_sum = 1.0 / sum_exp;
                    let dst = &mut attn_concat[head * hd..(head + 1) * hd];
                    for t in 0..=pos {
                        let p = scores[t] * inv_sum;
                        let vh = &v_cache[t * kv_dim + kv_head * hd..t * kv_dim + (kv_head + 1) * hd];
                        for j in 0..hd {
                            dst[j] += p * vh[j];
                        }
                    }
                }

                accum_outer(&mut h_o, &attn_concat);
                let mut attn_out = vec![0.0f32; d];
                layer.o_proj.matvec(&attn_concat, &mut attn_out, num_threads);
                for i in 0..d {
                    h[i] += attn_out[i];
                }

                let mut m_norm = vec![0.0f32; d];
                rms_norm(h, &layer.post_attn_norm, cfg.rms_norm_eps, &mut m_norm);
                accum_outer(&mut h_mlp, &m_norm);

                let mut gate = vec![0.0f32; inter];
                let mut up = vec![0.0f32; inter];
                layer.gate_proj.matvec(&m_norm, &mut gate, num_threads);
                layer.up_proj.matvec(&m_norm, &mut up, num_threads);
                for i in 0..inter {
                    let g = gate[i];
                    gate[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                accum_outer(&mut h_down, &gate);

                let mut mlp_out = vec![0.0f32; d];
                layer.down_proj.matvec(&gate, &mut mlp_out, num_threads);
                for i in 0..d {
                    h[i] += mlp_out[i];
                }
            }
        }

        let inv_n = 1.0 / (n_tokens.max(1) as f64);
        for v in &mut h_attn {
            *v *= inv_n;
        }
        for v in &mut h_o {
            *v *= inv_n;
        }
        for v in &mut h_mlp {
            *v *= inv_n;
        }
        for v in &mut h_down {
            *v *= inv_n;
        }
        // Symmetrize upper triangle from lower triangle (since accum_outer updates lower only for speed)
        symmetrize(&mut h_attn, d);
        symmetrize(&mut h_o, q_dim);
        symmetrize(&mut h_mlp, d);
        symmetrize(&mut h_down, inter);

        LayerHessians {
            h_attn,
            h_o,
            h_mlp,
            h_down,
        }
    }
}

pub struct LayerHessians {
    pub h_attn: Vec<f64>,
    pub h_o: Vec<f64>,
    pub h_mlp: Vec<f64>,
    pub h_down: Vec<f64>,
}

/// Accumulate lower triangle of `x * x^T` into `h` (2x faster than full outer product).
#[inline]
fn accum_outer(h: &mut [f64], x: &[f32]) {
    let n = x.len();
    for i in 0..n {
        let xi = x[i] as f64;
        let row = &mut h[i * n..i * n + i + 1];
        for j in 0..=i {
            row[j] += xi * (x[j] as f64);
        }
    }
}

fn symmetrize(h: &mut [f64], n: usize) {
    for i in 0..n {
        for j in (i + 1)..n {
            h[i * n + j] = h[j * n + i];
        }
    }
}

#[inline]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x {
        ss += (v as f64) * (v as f64);
    }
    let inv_rms = (1.0 / ((ss / (n as f64)) + (eps as f64)).sqrt()) as f32;
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

fn build_rope_tables(max_seq: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; max_seq * half];
    let mut sin = vec![0.0f32; max_seq * half];
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64)))
        .collect();
    for pos in 0..max_seq {
        for i in 0..half {
            let angle = (pos as f64) * inv_freqs[i];
            cos[pos * half + i] = angle.cos() as f32;
            sin[pos * half + i] = angle.sin() as f32;
        }
    }
    (cos, sin)
}

#[inline]
fn apply_rope(x: &mut [f32], num_heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for h in 0..num_heads {
        let base = h * head_dim;
        for j in 0..half {
            let x0 = x[base + j];
            let x1 = x[base + half + j];
            let c = cos[j];
            let s = sin[j];
            x[base + j] = x0 * c - x1 * s;
            x[base + half + j] = x1 * c + x0 * s;
        }
    }
}

/// Extract dense `f64` weights from a `LinearWeight::Bf16` projection.
pub fn linear_bf16_to_f64(w: &LinearWeight) -> Vec<f64> {
    match w {
        LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_to_f32(b) as f64).collect(),
        _ => panic!("expected Bf16 weight"),
    }
}

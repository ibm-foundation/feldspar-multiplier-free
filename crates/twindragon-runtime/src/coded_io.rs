// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! `.fsc3` Binary Checkpoint I/O, Exact BF16 Reference + Hessian Collector, and Parallel
//! HuggingFace → 100% In-Codebook (`CodedTransformerModel`) Converter.
//!
//! Supports both **μP-scaled dense models** (dense attention with μP multipliers and
//! fused `shared_mlp.input_linear` / `output_linear`) and **Llama / Qwen2 / Qwen3** dense
//! checkpoints (`mlp.{gate,up,down}_proj`).

use crate::coded_block::{
    CodedLinear, CodedTransformerBlock, CodedTransformerModel, PositionMode,
};
use crate::json::parse_json;
use crate::safetensors::{bf16_to_f32, SafetensorsReader};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;
use twindragon_core::{
    cdp_fields, Dy, EmitRule, ExactTables, Fspec3Profile, Symbol, TD_RHT64_SIGN_MASK,
};
use twindragon_kernels::etwist_coded::unpack_etwist_coded_blocks_to_symbols;
use twindragon_kernels::pool::parallel_for_mut;
use twindragon_ptq::{
    quantize_matrix_fspec3_layer_par, Fspec3Layer, Fspec3PtqConfig, IncoherenceMode, ScaleMode,
};

const FSC3_MAGIC: &[u8; 4] = b"FSC3";
const FSC3_VERSION: u32 = 4;

// ============================================================================
// HuggingFace config parsing (μP-scaled + Llama/Qwen)
// ============================================================================

#[derive(Clone, Debug)]
pub struct CodedHfConfig {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    pub tie_word_embeddings: bool,
    pub embed_mult: f64,
    pub attn_scale: f64,
    pub resid_mult: f64,
    pub logits_scaling: f64,
    pub bos_token_id: Option<usize>,
    pub eos_token_id: Option<usize>,
    pub model_type: String,
}

impl CodedHfConfig {
    pub fn from_hf_dir<P: AsRef<Path>>(dir: P) -> Result<Self, String> {
        let path = dir.as_ref().join("config.json");
        let text = std::fs::read_to_string(&path)
            .map_err(|e| format!("read {}: {e}", path.display()))?;
        let j = parse_json(&text)?;
        let vocab_size = j
            .get("vocab_size")
            .and_then(|v| v.as_usize())
            .ok_or("config.json missing vocab_size")?;
        let hidden_size = j
            .get("hidden_size")
            .and_then(|v| v.as_usize())
            .ok_or("config.json missing hidden_size")?;
        let shared_inter = j
            .get("shared_intermediate_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let intermediate_size = if shared_inter > 0 {
            shared_inter
        } else {
            j.get("intermediate_size")
                .and_then(|v| v.as_usize())
                .ok_or("config.json missing intermediate_size")?
        };
        let num_hidden_layers = j
            .get("num_hidden_layers")
            .and_then(|v| v.as_usize())
            .ok_or("config.json missing num_hidden_layers")?;
        let num_attention_heads = j
            .get("num_attention_heads")
            .and_then(|v| v.as_usize())
            .ok_or("config.json missing num_attention_heads")?;
        let num_key_value_heads = j
            .get("num_key_value_heads")
            .and_then(|v| v.as_usize())
            .unwrap_or(num_attention_heads);
        let head_dim = j
            .get("head_dim")
            .and_then(|v| v.as_usize())
            .unwrap_or(hidden_size / num_attention_heads);
        let rms_norm_eps = j
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5);
        let rope_theta = j
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0);
        let tie_word_embeddings = j
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let embed_mult = j
            .get("embedding_multiplier")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let attn_scale = j
            .get("attention_multiplier")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0 / (head_dim as f64).sqrt());
        let resid_mult = j
            .get("residual_multiplier")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let logits_scaling = j
            .get("logits_scaling")
            .and_then(|v| v.as_f64())
            .unwrap_or(1.0);
        let bos_token_id = j.get("bos_token_id").and_then(|v| v.as_usize());
        let eos_token_id = j.get("eos_token_id").and_then(|v| v.as_usize());
        let model_type = j
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        // Reject hybrid Mamba layers if present
        if let Some(arr) = j.get("layer_types").and_then(|v| v.as_arr()) {
            for (li, lt) in arr.iter().enumerate() {
                if lt.as_str() != Some("attention") {
                    return Err(format!(
                        "layer {li} has type {:?}; CodedTransformerModel currently supports dense attention layers only",
                        lt.as_str()
                    ));
                }
            }
        }

        Ok(Self {
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
            embed_mult,
            attn_scale,
            resid_mult,
            logits_scaling,
            bos_token_id,
            eos_token_id,
            model_type,
        })
    }
}

// ============================================================================
// Exact BF16 Reference Forward Pass + Activation Hessian Collector
// ============================================================================

/// Per-layer input Hessians `H = (1/N) X^T X` collected from BF16 forward passes for
/// 4-state DP E8-glue Block-4 LDLQ quantization.
pub struct LayerHessians {
    pub h_attn: Vec<f64>,     // [hidden * hidden] for q_proj, k_proj, v_proj
    pub h_o: Vec<f64>,        // [hidden * hidden] for o_proj
    pub h_mlp_in: Vec<f64>,   // [hidden * hidden] for gate_proj, up_proj
    pub h_mlp_down: Vec<f64>, // [intermediate * intermediate] for down_proj
}

struct Bf16Layer {
    ln1: Vec<f32>,
    ln2: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    wq: Vec<u16>,     // [q_dim, hidden]
    wk: Vec<u16>,     // [kv_dim, hidden]
    wv: Vec<u16>,     // [kv_dim, hidden]
    wo: Vec<u16>,     // [hidden, q_dim]
    w_gate: Vec<u16>, // [inter, hidden]
    w_up: Vec<u16>,   // [inter, hidden]
    w_down: Vec<u16>, // [hidden, inter]
}

/// Exact BF16/FP32 reference model for apples-to-apples quality evaluation (NLL/PPL/KL/top-1)
/// and real activation Hessian collection (`H = X^T X`) on μP-scaled and Llama/Qwen models.
pub struct Bf16RefModel {
    pub cfg: CodedHfConfig,
    embed: Vec<u16>,           // [vocab, hidden]
    lm_head: Option<Vec<u16>>, // None if tied to embed
    final_norm: Vec<f32>,
    layers: Vec<Bf16Layer>,
    rope_cos: Vec<f32>,
    rope_sin: Vec<f32>,
    max_seq: usize,
}

#[inline]
fn bf16_gemv_par(
    w_bf16: &[u16],
    rows: usize,
    cols: usize,
    x: &[f32],
    out: &mut [f32],
    threads: usize,
) {
    debug_assert_eq!(w_bf16.len(), rows * cols);
    debug_assert_eq!(x.len(), cols);
    debug_assert_eq!(out.len(), rows);
    let run_rows = |r0: usize, r1: usize, dst: &mut [f32]| {
        for (li, r) in (r0..r1).enumerate() {
            let row = &w_bf16[r * cols..(r + 1) * cols];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            let mut c = 0usize;
            while c + 4 <= cols {
                s0 += bf16_to_f32(row[c]) * x[c];
                s1 += bf16_to_f32(row[c + 1]) * x[c + 1];
                s2 += bf16_to_f32(row[c + 2]) * x[c + 2];
                s3 += bf16_to_f32(row[c + 3]) * x[c + 3];
                c += 4;
            }
            let mut acc = (s0 + s1) + (s2 + s3);
            while c < cols {
                acc += bf16_to_f32(row[c]) * x[c];
                c += 1;
            }
            dst[li] = acc;
        }
    };
    if threads <= 1 || rows < 64 {
        run_rows(0, rows, out);
    } else {
        parallel_for_mut(out, 32, threads, run_rows);
    }
}

#[inline]
fn rmsnorm_f32(x: &[f32], gain: &[f32], eps: f32, out: &mut [f32]) {
    let mut sum_sq = 0.0f64;
    for &v in x {
        let d = v as f64;
        sum_sq += d * d;
    }
    let inv_rms = (1.0 / (sum_sq / (x.len() as f64) + eps as f64).sqrt()) as f32;
    for i in 0..x.len() {
        out[i] = x[i] * inv_rms * gain[i];
    }
}

#[inline]
fn apply_rope_f32(x: &mut [f32], cos: &[f32], sin: &[f32], head_dim: usize, pos: usize) {
    let half = head_dim / 2;
    let base = pos * half;
    for i in 0..half {
        let c = cos[base + i];
        let s = sin[base + i];
        let x0 = x[i];
        let x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x1 * c + x0 * s;
    }
}

#[inline]
fn accum_outer_par(h: &mut [f64], x: &[f32], threads: usize) {
    let n = x.len();
    if threads <= 1 || n < 512 {
        for i in 0..n {
            let xi = x[i] as f64;
            let row = &mut h[i * n..(i + 1) * n];
            for j in 0..n {
                row[j] += xi * (x[j] as f64);
            }
        }
    } else {
        parallel_for_mut(h, n * 16, threads, |off0, off1, dst| {
            let r0 = off0 / n;
            let r1 = off1 / n;
            for (li, i) in (r0..r1).enumerate() {
                let xi = x[i] as f64;
                let row = &mut dst[li * n..(li + 1) * n];
                for j in 0..n {
                    row[j] += xi * (x[j] as f64);
                }
            }
        });
    }
}

impl Bf16RefModel {
    pub fn load_hf_dir<P: AsRef<Path>>(dir: P, max_seq: usize) -> Result<Self, String> {
        let dir = dir.as_ref();
        let cfg = CodedHfConfig::from_hf_dir(dir)?;
        let st = SafetensorsReader::open_dir(dir)?;

        let embed = st.read_bf16_raw("model.embed_tokens.weight")?;
        let lm_head = if cfg.tie_word_embeddings || !st.contains("lm_head.weight") {
            None
        } else {
            Some(st.read_bf16_raw("lm_head.weight")?)
        };
        let final_norm = st.read_f32("model.norm.weight")?;

        let has_merged_mlp = st.contains("model.layers.0.shared_mlp.input_linear.weight");
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for li in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{li}");
            let ln1 = st.read_f32(&format!("{p}.input_layernorm.weight"))?;
            let ln2 = st.read_f32(&format!("{p}.post_attention_layernorm.weight"))?;
            let qn_name = format!("{p}.self_attn.q_norm.weight");
            let kn_name = format!("{p}.self_attn.k_norm.weight");
            let q_norm = if st.contains(&qn_name) {
                Some(st.read_f32(&qn_name)?)
            } else {
                None
            };
            let k_norm = if st.contains(&kn_name) {
                Some(st.read_f32(&kn_name)?)
            } else {
                None
            };
            let wq = st.read_bf16_raw(&format!("{p}.self_attn.q_proj.weight"))?;
            let wk = st.read_bf16_raw(&format!("{p}.self_attn.k_proj.weight"))?;
            let wv = st.read_bf16_raw(&format!("{p}.self_attn.v_proj.weight"))?;
            let wo = st.read_bf16_raw(&format!("{p}.self_attn.o_proj.weight"))?;
            let (w_gate, w_up, w_down) = if has_merged_mlp {
                let inp = st.read_bf16_raw(&format!("{p}.shared_mlp.input_linear.weight"))?;
                let half = cfg.intermediate_size * cfg.hidden_size;
                if inp.len() != 2 * half {
                    return Err(format!(
                        "{p}.shared_mlp.input_linear.weight len {} != {}",
                        inp.len(),
                        2 * half
                    ));
                }
                let gate = inp[..half].to_vec();
                let up = inp[half..].to_vec();
                let down = st.read_bf16_raw(&format!("{p}.shared_mlp.output_linear.weight"))?;
                (gate, up, down)
            } else {
                let gate = st.read_bf16_raw(&format!("{p}.mlp.gate_proj.weight"))?;
                let up = st.read_bf16_raw(&format!("{p}.mlp.up_proj.weight"))?;
                let down = st.read_bf16_raw(&format!("{p}.mlp.down_proj.weight"))?;
                (gate, up, down)
            };
            layers.push(Bf16Layer {
                ln1,
                ln2,
                q_norm,
                k_norm,
                wq,
                wk,
                wv,
                wo,
                w_gate,
                w_up,
                w_down,
            });
        }

        let half = cfg.head_dim / 2;
        let mut rope_cos = Vec::with_capacity(max_seq * half);
        let mut rope_sin = Vec::with_capacity(max_seq * half);
        for pos in 0..max_seq {
            for i in 0..half {
                let freq = 1.0 / cfg.rope_theta.powf((2 * i) as f64 / (cfg.head_dim as f64));
                let angle = (pos as f64) * freq;
                rope_cos.push(angle.cos() as f32);
                rope_sin.push(angle.sin() as f32);
            }
        }

        Ok(Self {
            cfg,
            embed,
            lm_head,
            final_norm,
            layers,
            rope_cos,
            rope_sin,
            max_seq,
        })
    }

    /// Run exact BF16/FP32 forward over `tokens`, optionally computing final logits at each
    /// position (`compute_logits`) and optionally collecting per-layer input Hessians `H = X^T X`.
    /// Returns `(logits_per_pos, hessians, body_secs, total_secs)`.
    pub fn forward_sequence(
        &self,
        tokens: &[usize],
        compute_logits: bool,
        collect_hessians: bool,
        threads: usize,
    ) -> (Vec<Vec<f32>>, Option<Vec<LayerHessians>>, f64, f64) {
        assert!(tokens.len() <= self.max_seq);
        let d = self.cfg.hidden_size;
        let ff = self.cfg.intermediate_size;
        let nh = self.cfg.num_attention_heads;
        let nkvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkvh * hd;
        let heads_per_kv = nh / nkvh;

        let mut k_cache: Vec<Vec<Vec<f32>>> = (0..self.cfg.num_hidden_layers)
            .map(|_| Vec::with_capacity(tokens.len()))
            .collect();
        let mut v_cache: Vec<Vec<Vec<f32>>> = (0..self.cfg.num_hidden_layers)
            .map(|_| Vec::with_capacity(tokens.len()))
            .collect();

        let mut hessians = if collect_hessians {
            Some(
                (0..self.cfg.num_hidden_layers)
                    .map(|_| LayerHessians {
                        h_attn: vec![0.0f64; d * d],
                        h_o: vec![0.0f64; q_dim * q_dim],
                        h_mlp_in: vec![0.0f64; d * d],
                        h_mlp_down: vec![0.0f64; ff * ff],
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };

        let mut x = vec![0.0f32; d];
        let mut h_buf = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut o_out = vec![0.0f32; d];
        let mut gate = vec![0.0f32; ff];
        let mut up = vec![0.0f32; ff];
        let mut act = vec![0.0f32; ff];
        let mut down = vec![0.0f32; d];
        let mut logits_all = Vec::with_capacity(if compute_logits { tokens.len() } else { 0 });

        let embed_mult = self.cfg.embed_mult as f32;
        let attn_scale = self.cfg.attn_scale as f32;
        let resid_mult = self.cfg.resid_mult as f32;
        let inv_logits_scale = (1.0 / self.cfg.logits_scaling) as f32;
        let eps = self.cfg.rms_norm_eps as f32;
        let lm_w = self.lm_head.as_deref().unwrap_or(&self.embed);

        let mut body_secs = 0.0f64;
        let mut total_secs = 0.0f64;
        let h_skip = 0usize;
        let mut h_count = 0usize;

        for (pos, &tok) in tokens.iter().enumerate() {
            let record_h = collect_hessians && pos >= h_skip;
            if record_h {
                h_count += 1;
            }
            let t_start = Instant::now();
            let emb_row = &self.embed[tok * d..(tok + 1) * d];
            for i in 0..d {
                x[i] = bf16_to_f32(emb_row[i]) * embed_mult;
            }

            for (li, layer) in self.layers.iter().enumerate() {
                rmsnorm_f32(&x, &layer.ln1, eps, &mut h_buf);
                if record_h {
                    if let Some(hs) = hessians.as_mut() {
                        accum_outer_par(&mut hs[li].h_attn, &h_buf, threads);
                    }
                }

                bf16_gemv_par(&layer.wq, q_dim, d, &h_buf, &mut q, threads);
                bf16_gemv_par(&layer.wk, kv_dim, d, &h_buf, &mut k, threads);
                bf16_gemv_par(&layer.wv, kv_dim, d, &h_buf, &mut v, threads);

                if let Some(qn) = &layer.q_norm {
                    let mut tmp = vec![0.0f32; hd];
                    for h in 0..nh {
                        let sl = &mut q[h * hd..(h + 1) * hd];
                        rmsnorm_f32(sl, qn, eps, &mut tmp);
                        sl.copy_from_slice(&tmp);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    let mut tmp = vec![0.0f32; hd];
                    for kvh in 0..nkvh {
                        let sl = &mut k[kvh * hd..(kvh + 1) * hd];
                        rmsnorm_f32(sl, kn, eps, &mut tmp);
                        sl.copy_from_slice(&tmp);
                    }
                }

                for h in 0..nh {
                    apply_rope_f32(
                        &mut q[h * hd..(h + 1) * hd],
                        &self.rope_cos,
                        &self.rope_sin,
                        hd,
                        pos,
                    );
                }
                for kvh in 0..nkvh {
                    apply_rope_f32(
                        &mut k[kvh * hd..(kvh + 1) * hd],
                        &self.rope_cos,
                        &self.rope_sin,
                        hd,
                        pos,
                    );
                }
                k_cache[li].push(k.clone());
                v_cache[li].push(v.clone());

                let seq = pos + 1;
                let mut scores = vec![0.0f32; seq];
                for h in 0..nh {
                    let kvh = h / heads_per_kv;
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..seq {
                        let kh = &k_cache[li][t][kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd {
                            dot += qh[j] * kh[j];
                        }
                        let sc = dot * attn_scale;
                        scores[t] = sc;
                        if sc > mx {
                            mx = sc;
                        }
                    }
                    let mut z = 0.0f32;
                    for t in 0..seq {
                        scores[t] = (scores[t] - mx).exp();
                        z += scores[t];
                    }
                    let inv_z = 1.0 / z;
                    let oh = &mut attn_out[h * hd..(h + 1) * hd];
                    oh.fill(0.0);
                    for t in 0..seq {
                        let p = scores[t] * inv_z;
                        let vh = &v_cache[li][t][kvh * hd..(kvh + 1) * hd];
                        for j in 0..hd {
                            oh[j] += p * vh[j];
                        }
                    }
                }

                if record_h {
                    if let Some(hs) = hessians.as_mut() {
                        accum_outer_par(&mut hs[li].h_o, &attn_out, threads);
                    }
                }
                bf16_gemv_par(&layer.wo, d, q_dim, &attn_out, &mut o_out, threads);
                for i in 0..d {
                    x[i] += o_out[i] * resid_mult;
                }

                rmsnorm_f32(&x, &layer.ln2, eps, &mut h_buf);
                if record_h {
                    if let Some(hs) = hessians.as_mut() {
                        accum_outer_par(&mut hs[li].h_mlp_in, &h_buf, threads);
                    }
                }
                bf16_gemv_par(&layer.w_gate, ff, d, &h_buf, &mut gate, threads);
                bf16_gemv_par(&layer.w_up, ff, d, &h_buf, &mut up, threads);
                for i in 0..ff {
                    let g = gate[i];
                    act[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                if record_h {
                    if let Some(hs) = hessians.as_mut() {
                        accum_outer_par(&mut hs[li].h_mlp_down, &act, threads);
                    }
                }
                bf16_gemv_par(&layer.w_down, d, ff, &act, &mut down, threads);
                for i in 0..d {
                    x[i] += down[i] * resid_mult;
                }
            }
            let b_s = t_start.elapsed().as_secs_f64();
            body_secs += b_s;

            if compute_logits {
                rmsnorm_f32(&x, &self.final_norm, eps, &mut h_buf);
                let mut logits = vec![0.0f32; self.cfg.vocab_size];
                bf16_gemv_par(lm_w, self.cfg.vocab_size, d, &h_buf, &mut logits, threads);
                if inv_logits_scale != 1.0 {
                    for l in logits.iter_mut() {
                        *l *= inv_logits_scale;
                    }
                }
                logits_all.push(logits);
            }
            total_secs += t_start.elapsed().as_secs_f64();
        }

        if let Some(hs) = hessians.as_mut() {
            let inv_n = 1.0 / (h_count.max(1) as f64);
            for lh in hs.iter_mut() {
                for v in lh.h_attn.iter_mut() { *v *= inv_n; }
                for v in lh.h_o.iter_mut() { *v *= inv_n; }
                for v in lh.h_mlp_in.iter_mut() { *v *= inv_n; }
                for v in lh.h_mlp_down.iter_mut() { *v *= inv_n; }
            }
        }

        (logits_all, hessians, body_secs, total_secs)
    }

    /// Generate `gen_tokens` greedily from `prompt` in BF16 reference precision.
    pub fn generate_greedy(
        &self,
        prompt: &[usize],
        gen_tokens: usize,
        threads: usize,
    ) -> (Vec<usize>, f64, f64) {
        let mut seq = prompt.to_vec();
        let d = self.cfg.hidden_size;
        let ff = self.cfg.intermediate_size;
        let nh = self.cfg.num_attention_heads;
        let nkvh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = nh * hd;
        let kv_dim = nkvh * hd;
        let heads_per_kv = nh / nkvh;

        let mut k_cache: Vec<Vec<Vec<f32>>> = (0..self.cfg.num_hidden_layers)
            .map(|_| Vec::with_capacity(prompt.len() + gen_tokens))
            .collect();
        let mut v_cache: Vec<Vec<Vec<f32>>> = (0..self.cfg.num_hidden_layers)
            .map(|_| Vec::with_capacity(prompt.len() + gen_tokens))
            .collect();

        let embed_mult = self.cfg.embed_mult as f32;
        let attn_scale = self.cfg.attn_scale as f32;
        let resid_mult = self.cfg.resid_mult as f32;
        let inv_logits_scale = (1.0 / self.cfg.logits_scaling) as f32;
        let eps = self.cfg.rms_norm_eps as f32;
        let lm_w = self.lm_head.as_deref().unwrap_or(&self.embed);

        let mut x = vec![0.0f32; d];
        let mut h_buf = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut o_out = vec![0.0f32; d];
        let mut gate = vec![0.0f32; ff];
        let mut up = vec![0.0f32; ff];
        let mut act = vec![0.0f32; ff];
        let mut down = vec![0.0f32; d];
        let mut logits = vec![0.0f32; self.cfg.vocab_size];

        let mut step = |tok: usize, pos: usize, need_logits: bool| -> (usize, f64, f64) {
            let t0 = Instant::now();
            let emb_row = &self.embed[tok * d..(tok + 1) * d];
            for i in 0..d {
                x[i] = bf16_to_f32(emb_row[i]) * embed_mult;
            }
            for (li, layer) in self.layers.iter().enumerate() {
                rmsnorm_f32(&x, &layer.ln1, eps, &mut h_buf);
                bf16_gemv_par(&layer.wq, q_dim, d, &h_buf, &mut q, threads);
                bf16_gemv_par(&layer.wk, kv_dim, d, &h_buf, &mut k, threads);
                bf16_gemv_par(&layer.wv, kv_dim, d, &h_buf, &mut v, threads);
                if let Some(qn) = &layer.q_norm {
                    let mut tmp = vec![0.0f32; hd];
                    for h in 0..nh {
                        let sl = &mut q[h * hd..(h + 1) * hd];
                        rmsnorm_f32(sl, qn, eps, &mut tmp);
                        sl.copy_from_slice(&tmp);
                    }
                }
                if let Some(kn) = &layer.k_norm {
                    let mut tmp = vec![0.0f32; hd];
                    for kvh in 0..nkvh {
                        let sl = &mut k[kvh * hd..(kvh + 1) * hd];
                        rmsnorm_f32(sl, kn, eps, &mut tmp);
                        sl.copy_from_slice(&tmp);
                    }
                }
                for h in 0..nh {
                    apply_rope_f32(&mut q[h * hd..(h + 1) * hd], &self.rope_cos, &self.rope_sin, hd, pos);
                }
                for kvh in 0..nkvh {
                    apply_rope_f32(&mut k[kvh * hd..(kvh + 1) * hd], &self.rope_cos, &self.rope_sin, hd, pos);
                }
                k_cache[li].push(k.clone());
                v_cache[li].push(v.clone());

                let seq_len = pos + 1;
                let mut scores = vec![0.0f32; seq_len];
                for h in 0..nh {
                    let kvh = h / heads_per_kv;
                    let qh = &q[h * hd..(h + 1) * hd];
                    let mut mx = f32::NEG_INFINITY;
                    for t in 0..seq_len {
                        let kh = &k_cache[li][t][kvh * hd..(kvh + 1) * hd];
                        let mut dot = 0.0f32;
                        for j in 0..hd { dot += qh[j] * kh[j]; }
                        let sc = dot * attn_scale;
                        scores[t] = sc;
                        if sc > mx { mx = sc; }
                    }
                    let mut z = 0.0f32;
                    for t in 0..seq_len { scores[t] = (scores[t] - mx).exp(); z += scores[t]; }
                    let inv_z = 1.0 / z;
                    let oh = &mut attn_out[h * hd..(h + 1) * hd];
                    oh.fill(0.0);
                    for t in 0..seq_len {
                        let p = scores[t] * inv_z;
                        let vh = &v_cache[li][t][kvh * hd..(kvh + 1) * hd];
                        for j in 0..hd { oh[j] += p * vh[j]; }
                    }
                }
                bf16_gemv_par(&layer.wo, d, q_dim, &attn_out, &mut o_out, threads);
                for i in 0..d { x[i] += o_out[i] * resid_mult; }

                rmsnorm_f32(&x, &layer.ln2, eps, &mut h_buf);
                bf16_gemv_par(&layer.w_gate, ff, d, &h_buf, &mut gate, threads);
                bf16_gemv_par(&layer.w_up, ff, d, &h_buf, &mut up, threads);
                for i in 0..ff {
                    let g = gate[i];
                    act[i] = (g / (1.0 + (-g).exp())) * up[i];
                }
                bf16_gemv_par(&layer.w_down, d, ff, &act, &mut down, threads);
                for i in 0..d { x[i] += down[i] * resid_mult; }
            }
            let b_s = t0.elapsed().as_secs_f64();
            let mut next_tok = 0usize;
            if need_logits {
                rmsnorm_f32(&x, &self.final_norm, eps, &mut h_buf);
                bf16_gemv_par(lm_w, self.cfg.vocab_size, d, &h_buf, &mut logits, threads);
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in logits.iter().enumerate() {
                    let lv = v * inv_logits_scale;
                    if lv > best_v { best_v = lv; next_tok = i; }
                }
            }
            let t_s = t0.elapsed().as_secs_f64();
            (next_tok, b_s, t_s)
        };

        let mut next_tok = 0usize;
        for (pos, &tok) in prompt.iter().enumerate() {
            let (nt, _, _) = step(tok, pos, pos + 1 == prompt.len());
            next_tok = nt;
        }
        let mut gen = Vec::with_capacity(gen_tokens);
        let mut dec_body_s = 0.0f64;
        let mut dec_total_s = 0.0f64;
        for g in 0..gen_tokens {
            gen.push(next_tok);
            seq.push(next_tok);
            let pos = prompt.len() + g;
            let (nt, bs, ts) = step(next_tok, pos, true);
            dec_body_s += bs;
            dec_total_s += ts;
            next_tok = nt;
        }
        (gen, dec_body_s, dec_total_s)
    }
}

// ============================================================================
// Parallel HF -> 100% In-Codebook Converter
// ============================================================================

/// Options for converting a HuggingFace checkpoint into a 100% in-codebook [`CodedTransformerModel`].
#[derive(Clone, Debug)]
pub struct CodedConvertOptions {
    pub profile: Fspec3Profile,
    /// Optional separate profile for `lm_head` / `embed_tokens` (defaults to `profile`).
    pub embed_profile: Option<Fspec3Profile>,
    /// Use per-128 group `Dy` scales (`G128`, `+0.125 bpw`) instead of per-row scales.
    pub use_g128: bool,
    /// Apply exact zero-mul `RHT64` incoherence (`TD_RHT64_SIGN_MASK`) to body projections.
    pub use_rht64: bool,
    pub kv_tail_len: u8,
    pub emit_rule: EmitRule,
    pub max_seq: usize,
    pub threads: usize,
    pub verbose: bool,
}

fn f32_to_dy_vec(v: &[f32]) -> Vec<Dy> {
    v.iter().map(|&x| Dy::from_f64(x as f64)).collect()
}

fn bf16_to_f64_vec(v: &[u16]) -> Vec<f64> {
    v.iter().map(|&b| bf16_to_f32(b) as f64).collect()
}

/// Convert an [`Fspec3Layer`] (`RowFloat` or `GroupFloat(128)` + optional `RightRhtPeriodic64`)
/// into a [`CodedLinear`] with exact `Dy` scales (0 floats, 0 multiplies in matvec or RHT64!).
fn fspec3_layer_to_coded_linear(layer: &Fspec3Layer) -> CodedLinear {
    let row_major_scales: Vec<Dy> = layer
        .group_scales
        .iter()
        .map(|&s| Dy::from_f64(s))
        .collect();
    let rht64_mask = match layer.incoherence {
        IncoherenceMode::None => None,
        IncoherenceMode::RightRhtPeriodic64 { mask } => Some(mask),
        other => panic!("CodedLinear does not support incoherence mode {other:?} yet"),
    };
    if matches!(
        layer.profile,
        Fspec3Profile::E2 | Fspec3Profile::E3
    ) && layer.group_chunks % 2 == 0
    {
        return CodedLinear::from_grouped_etwist_symbols(
            &layer.symbols,
            layer.rows,
            layer.chunks,
            layer.group_chunks,
            layer.profile.tail_len(),
            row_major_scales,
            rht64_mask,
        );
    }
    CodedLinear::from_grouped_symbols(
        &layer.symbols,
        layer.rows,
        layer.chunks,
        layer.group_chunks,
        layer.profile.tail_len(),
        row_major_scales,
        rht64_mask,
    )
}

/// Convert a HuggingFace directory into a 100% in-codebook [`CodedTransformerModel`],
/// optionally running BF16 calibration forward on `calib_tokens` to drive exact
/// 4-state DP E8-glue Block-4 LDLQ across every attention and MLP matrix.
pub fn convert_hf_to_coded<P: AsRef<Path>>(
    dir: P,
    opts: &CodedConvertOptions,
    calib_tokens: Option<&[usize]>,
) -> Result<CodedTransformerModel, String> {
    let t_all = Instant::now();
    let dir = dir.as_ref();
    let bf16 = Bf16RefModel::load_hf_dir(dir, opts.max_seq)?;
    let cfg = &bf16.cfg;

    let hessians = if let Some(toks) = calib_tokens {
        if opts.verbose {
            eprintln!(
                "  [coded-quantize] Running BF16 calibration forward on {} tokens ({} threads)...",
                toks.len(),
                opts.threads
            );
        }
        let t0 = Instant::now();
        let (_, hs, _, _) = bf16.forward_sequence(toks, false, true, opts.threads);
        if opts.verbose {
            eprintln!(
                "  [coded-quantize] Collected {} layer Hessians in {:.2}s",
                cfg.num_hidden_layers,
                t0.elapsed().as_secs_f64()
            );
        }
        hs
    } else {
        None
    };

    let ptq_cfg = Fspec3PtqConfig {
        profile: opts.profile,
        scale_mode: if opts.use_g128 {
            ScaleMode::GroupFloat { group_size: 128 }
        } else {
            ScaleMode::RowFloat
        },
        incoherence: if opts.use_rht64 {
            IncoherenceMode::RightRhtPeriodic64 {
                mask: TD_RHT64_SIGN_MASK,
            }
        } else {
            IncoherenceMode::None
        },
        use_ldlq: hessians.is_some(),
        hessian_damp: 0.05,
        scale_iters: 2,
    };
    let emb_profile = opts.embed_profile.unwrap_or(opts.profile);
    let emb_ptq_cfg = Fspec3PtqConfig {
        profile: emb_profile,
        scale_mode: ScaleMode::RowFloat,
        incoherence: IncoherenceMode::None,
        use_ldlq: false,
        hessian_damp: 0.05,
        scale_iters: 2,
    };

    let d = cfg.hidden_size;
    let ff = cfg.intermediate_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;

    let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
    let attn_scale = Dy::from_f64(cfg.attn_scale);
    let resid_mult = Dy::from_f64(cfg.resid_mult);
    let eps = Dy::from_f64(cfg.rms_norm_eps);

    for li in 0..cfg.num_hidden_layers {
        let t_l = Instant::now();
        let l = &bf16.layers[li];
        let h_ref = hessians.as_ref().map(|v| &v[li]);

        let q_lin = |w_u16: &[u16], rows: usize, cols: usize, h: Option<&[f64]>| -> CodedLinear {
            let wf = bf16_to_f64_vec(w_u16);
            let layer = quantize_matrix_fspec3_layer_par(&wf, rows, cols, h, &ptq_cfg, opts.threads);
            fspec3_layer_to_coded_linear(&layer)
        };

        let wq = q_lin(&l.wq, q_dim, d, h_ref.map(|x| x.h_attn.as_slice()));
        let wk = q_lin(&l.wk, kv_dim, d, h_ref.map(|x| x.h_attn.as_slice()));
        let wv = q_lin(&l.wv, kv_dim, d, h_ref.map(|x| x.h_attn.as_slice()));
        let wo = q_lin(&l.wo, d, q_dim, h_ref.map(|x| x.h_o.as_slice()));
        let w_gate = q_lin(&l.w_gate, ff, d, h_ref.map(|x| x.h_mlp_in.as_slice()));
        let w_up = q_lin(&l.w_up, ff, d, h_ref.map(|x| x.h_mlp_in.as_slice()));
        let w_down = q_lin(&l.w_down, d, ff, h_ref.map(|x| x.h_mlp_down.as_slice()));

        blocks.push(CodedTransformerBlock {
            hidden: d,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            ln1_gain: f32_to_dy_vec(&l.ln1),
            ln2_gain: f32_to_dy_vec(&l.ln2),
            q_norm: l.q_norm.as_deref().map(f32_to_dy_vec),
            k_norm: l.k_norm.as_deref().map(f32_to_dy_vec),
            eps,
            wq,
            wk,
            wv,
            wo,
            w_gate,
            w_up,
            w_down,
            attn_scale,
            resid_mult,
            use_base_e: true,
            emit_rule: opts.emit_rule,
        });

        if opts.verbose && (li == 0 || (li + 1) % 4 == 0 || li + 1 == cfg.num_hidden_layers) {
            eprintln!(
                "  [coded-quantize] Layer {:>2}/{} ({}, {}) in {:.2}s",
                li + 1,
                cfg.num_hidden_layers,
                opts.profile.name(),
                if hessians.is_some() { "LDLQ" } else { "RTN" },
                t_l.elapsed().as_secs_f64()
            );
        }
    }

    // Quantize embeddings + lm_head (reusing quantized symbols when tied!)
    let t_emb = Instant::now();
    let emb_f64 = bf16_to_f64_vec(&bf16.embed);
    let emb_layer = quantize_matrix_fspec3_layer_par(
        &emb_f64,
        cfg.vocab_size,
        d,
        None,
        &emb_ptq_cfg,
        opts.threads,
    );
    let embed_scales: Vec<Dy> = emb_layer
        .group_scales
        .iter()
        .map(|&s| Dy::from_f64(s))
        .collect();
    let embed_syms = emb_layer.symbols.clone();

    let lm_head = if let Some(lm_u16) = &bf16.lm_head {
        let lm_f64 = bf16_to_f64_vec(lm_u16);
        let lm_layer = quantize_matrix_fspec3_layer_par(
            &lm_f64,
            cfg.vocab_size,
            d,
            None,
            &emb_ptq_cfg,
            opts.threads,
        );
        fspec3_layer_to_coded_linear(&lm_layer)
    } else {
        fspec3_layer_to_coded_linear(&emb_layer)
    };
    if opts.verbose {
        eprintln!(
            "  [coded-quantize] Embeddings + lm_head ({}, tied={}) in {:.2}s | Total: {:.2}s",
            emb_profile.name(),
            bf16.lm_head.is_none(),
            t_emb.elapsed().as_secs_f64(),
            t_all.elapsed().as_secs_f64()
        );
    }

    Ok(CodedTransformerModel {
        vocab: cfg.vocab_size,
        hidden: d,
        intermediate: ff,
        n_heads: cfg.num_attention_heads,
        n_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.head_dim,
        rope_theta: cfg.rope_theta,
        profile_name: opts.profile.name().to_string(),
        embed_syms,
        embed_scales,
        embed_mult: Dy::from_f64(cfg.embed_mult),
        logits_inv_scale: Dy::from_f64(1.0 / cfg.logits_scaling),
        pos_mode: PositionMode::build_exact_dy_rope(cfg.head_dim, opts.max_seq, cfg.rope_theta),
        kv_tail_len: opts.kv_tail_len,
        blocks,
        final_norm_gain: f32_to_dy_vec(&bf16.final_norm),
        eps,
        lm_head,
        emit_rule: opts.emit_rule,
        tables: ExactTables::new(),
    })
}

// ============================================================================
// `.fsc3` Binary Checkpoint Format (Zero-Repack Fast Save/Load)
// ============================================================================

#[inline]
fn decode_rebased_symbol(f0: u8, f1: u8, f2: u8, tail_len: u8) -> Symbol {
    let ix0 = f0 & 0x3f;
    if ix0 >= 48 {
        return Symbol::ZERO;
    }
    let octave = f0 >> 6;
    let twist = ix0 / 24;
    let unit = ix0 % 24;
    let mut digits = [0u8; 4];
    match tail_len {
        0 => {}
        1 => {
            digits[0] = f1 & 3;
        }
        2 => {
            digits[0] = f1 & 3;
            digits[1] = (f1 >> 2) & 3;
        }
        3 => {
            digits[0] = f1 & 3;
            digits[1] = (f1 >> 2) & 3;
            digits[2] = f2 & 3;
        }
        4 => {
            digits[0] = f1 & 3;
            digits[1] = (f1 >> 2) & 3;
            digits[2] = f2 & 3;
            digits[3] = (f2 >> 2) & 3;
        }
        _ => unreachable!(),
    }
    Symbol::general(unit, twist, octave, tail_len, digits)
}

#[inline]
fn encode_symbol_compact(sym: Symbol, tail_len: u8) -> [u8; 3] {
    if sym.is_zero {
        return match tail_len {
            0 => [48, 0, 0],
            1 => [56, 8, 0],
            2 => [56, 32, 0],
            3 => [56, 32, 8],
            4 => [56, 32, 32],
            _ => unreachable!(),
        };
    }
    let f0 = (sym.octave << 6) | (sym.twist * 24 + sym.unit);
    match tail_len {
        0 => [f0, 0, 0],
        1 => [f0, sym.twist * 4 + sym.digits[0], 0],
        2 => [f0, sym.twist * 16 + sym.digits[1] * 4 + sym.digits[0], 0],
        3 => [
            f0,
            sym.twist * 16 + sym.digits[1] * 4 + sym.digits[0],
            sym.twist * 4 + sym.digits[2],
        ],
        4 => [
            f0,
            sym.twist * 16 + sym.digits[1] * 4 + sym.digits[0],
            sym.twist * 16 + sym.digits[3] * 4 + sym.digits[2],
        ],
        _ => unreachable!(),
    }
}

fn unpack_symbols_from_coded_linear(lin: &CodedLinear) -> Vec<Symbol> {
    assert_eq!(
        lin.num_groups, 1,
        "unpack_symbols_from_coded_linear expects single-group lm_head"
    );
    if let Some(t) = lin.etwist_tail_len {
        return unpack_etwist_coded_blocks_to_symbols(&lin.block_code, lin.rows, lin.chunks, t);
    }
    let rows = lin.rows;
    let chunks = lin.chunks;
    let fields = lin.fields;
    let tail_len = lin.tail_len;
    let block_stride = chunks * fields * 64;
    let mut syms = vec![Symbol::ZERO; rows * chunks];
    for r in 0..rows {
        let b = r / 64;
        let lane = r % 64;
        let blk = &lin.block_code[b * block_stride..(b + 1) * block_stride];
        let dst = &mut syms[r * chunks..(r + 1) * chunks];
        for c in 0..chunks {
            let off = c * fields * 64 + lane;
            let f0 = blk[off];
            let f1 = if fields >= 2 { blk[off + 64] } else { 0 };
            let f2 = if fields >= 3 { blk[off + 128] } else { 0 };
            dst[c] = decode_rebased_symbol(f0, f1, f2, tail_len);
        }
    }
    syms
}

fn write_u8<W: Write>(w: &mut W, v: u8) -> Result<(), String> {
    w.write_all(&[v]).map_err(|e| e.to_string())
}
fn write_u32<W: Write>(w: &mut W, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_u64<W: Write>(w: &mut W, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_i32<W: Write>(w: &mut W, v: i32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_f64<W: Write>(w: &mut W, v: f64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_dy<W: Write>(w: &mut W, d: Dy) -> Result<(), String> {
    w.write_all(&d.m.to_le_bytes()).map_err(|e| e.to_string())?;
    write_i32(w, d.e)
}
fn write_dy_slice<W: Write>(w: &mut W, s: &[Dy]) -> Result<(), String> {
    write_u32(w, s.len() as u32)?;
    for &d in s {
        write_dy(w, d)?;
    }
    Ok(())
}
fn write_linear<W: Write>(w: &mut W, lin: &CodedLinear) -> Result<(), String> {
    write_u32(w, lin.rows as u32)?;
    write_u32(w, lin.chunks as u32)?;
    write_u32(w, lin.group_chunks as u32)?;
    // Tag bit 7 indicates bit-packed zero-bloat E-Twist (0x82 = Td-e2, 0x83 = Td-e3);
    // 0..=4 preserves 100% backwards compatibility with existing .fsc3 v4 checkpoints.
    let tail_tag = if let Some(t) = lin.etwist_tail_len {
        0x80 | t
    } else {
        lin.tail_len
    };
    write_u8(w, tail_tag)?;
    if let Some(mask) = lin.rht64_mask {
        write_u8(w, 1)?;
        write_u64(w, mask)?;
    } else {
        write_u8(w, 0)?;
    }
    let group_scales = lin.export_group_scales();
    write_dy_slice(w, &group_scales)?;
    let g_stride = lin.group_block_stride();
    let g_len = (lin.n_blocks * g_stride) as u64;
    for g in 0..lin.num_groups {
        write_u64(w, g_len)?;
        for b in 0..lin.n_blocks {
            let off = (b * lin.num_groups + g) * g_stride;
            w.write_all(&lin.block_code[off..off + g_stride])
                .map_err(|e| e.to_string())?;
        }
    }
    Ok(())
}

fn read_u8<R: Read>(r: &mut R) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn read_u32<R: Read>(r: &mut R) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_u64<R: Read>(r: &mut R) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn read_i32<R: Read>(r: &mut R) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i32::from_le_bytes(b))
}
fn read_f64<R: Read>(r: &mut R) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f64::from_le_bytes(b))
}
fn read_dy<R: Read>(r: &mut R) -> Result<Dy, String> {
    let mut mb = [0u8; 16];
    r.read_exact(&mut mb).map_err(|e| e.to_string())?;
    let m = i128::from_le_bytes(mb);
    let e = read_i32(r)?;
    Ok(Dy::raw(m, e))
}
fn read_dy_vec<R: Read>(r: &mut R) -> Result<Vec<Dy>, String> {
    let n = read_u32(r)? as usize;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        out.push(read_dy(r)?);
    }
    Ok(out)
}
fn read_linear<R: Read>(r: &mut R) -> Result<CodedLinear, String> {
    let rows = read_u32(r)? as usize;
    let chunks = read_u32(r)? as usize;
    let group_chunks = read_u32(r)? as usize;
    let tail_tag = read_u8(r)?;
    let rht64_mask = if read_u8(r)? != 0 {
        Some(read_u64(r)?)
    } else {
        None
    };
    let group_scales = read_dy_vec(r)?;
    let num_groups = chunks / group_chunks;
    let mut group_codes = Vec::with_capacity(num_groups);
    for _ in 0..num_groups {
        let code_len = read_u64(r)? as usize;
        let mut code = vec![0u8; code_len];
        r.read_exact(&mut code).map_err(|e| e.to_string())?;
        group_codes.push(code);
    }
    if (tail_tag & 0x80) != 0 {
        CodedLinear::from_raw_etwist_groups(
            rows,
            chunks,
            group_chunks,
            tail_tag & 0x7F,
            rht64_mask,
            group_codes,
            group_scales,
        )
    } else {
        CodedLinear::from_raw_groups(
            rows,
            chunks,
            group_chunks,
            tail_tag,
            rht64_mask,
            group_codes,
            group_scales,
        )
    }
}

/// Save a 100% in-codebook [`CodedTransformerModel`] to `.fsc3` binary checkpoint format
/// (stores pre-packed 64-row block code bytes directly for instant zero-repack reloads).
pub fn save_fsc3<P: AsRef<Path>>(model: &CodedTransformerModel, path: P) -> Result<usize, String> {
    let f = File::create(path.as_ref()).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);

    w.write_all(FSC3_MAGIC).map_err(|e| e.to_string())?;
    write_u32(&mut w, FSC3_VERSION)?;

    let pname = model.profile_name.as_bytes();
    write_u32(&mut w, pname.len() as u32)?;
    w.write_all(pname).map_err(|e| e.to_string())?;

    write_u32(&mut w, model.vocab as u32)?;
    write_u32(&mut w, model.hidden as u32)?;
    write_u32(&mut w, model.intermediate as u32)?;
    write_u32(&mut w, model.blocks.len() as u32)?;
    write_u32(&mut w, model.n_heads as u32)?;
    write_u32(&mut w, model.n_kv_heads as u32)?;
    write_u32(&mut w, model.head_dim as u32)?;

    let use_base_e = model.blocks.first().map_or(true, |b| b.use_base_e);
    let tied = model.lm_head.num_groups == 1
        && model.lm_head.rht64_mask.is_none()
        && model.embed_scales == model.lm_head.export_group_scales()
        && unpack_symbols_from_coded_linear(&model.lm_head) == model.embed_syms;

    write_u8(&mut w, model.kv_tail_len)?;
    write_u8(&mut w, if use_base_e { 1 } else { 0 })?;
    let pos_kind = match &model.pos_mode {
        PositionMode::HurwitzRotor { .. } => 0u8,
        PositionMode::ExactDyRope { .. } => 1u8,
    };
    write_u8(&mut w, pos_kind)?;
    write_u8(&mut w, if tied { 1 } else { 0 })?;
    write_u8(&mut w, model.emit_rule.max_terms as u8)?;
    write_u8(&mut w, model.emit_rule.window as u8)?;

    write_f64(&mut w, model.rope_theta)?;
    write_dy(&mut w, model.eps)?;
    write_dy(&mut w, model.embed_mult)?;
    write_dy(
        &mut w,
        model.blocks.first().map_or(Dy::ONE, |b| b.attn_scale),
    )?;
    write_dy(
        &mut w,
        model.blocks.first().map_or(Dy::ONE, |b| b.resid_mult),
    )?;
    write_dy(&mut w, model.logits_inv_scale)?;

    if let PositionMode::HurwitzRotor { gens } = &model.pos_mode {
        write_u32(&mut w, gens.len() as u32)?;
        w.write_all(gens).map_err(|e| e.to_string())?;
    }

    if !tied {
        let emb_tail = model
            .embed_syms
            .iter()
            .find(|s| !s.is_zero)
            .map_or(0, |s| s.tail_len);
        let fields = cdp_fields(emb_tail);
        write_u8(&mut w, emb_tail)?;
        write_dy_slice(&mut w, &model.embed_scales)?;
        let mut packed = Vec::with_capacity(model.embed_syms.len() * fields);
        for &s in &model.embed_syms {
            let enc = encode_symbol_compact(s, emb_tail);
            packed.extend_from_slice(&enc[..fields]);
        }
        w.write_all(&packed).map_err(|e| e.to_string())?;
    }

    for blk in &model.blocks {
        write_dy_slice(&mut w, &blk.ln1_gain)?;
        write_dy_slice(&mut w, &blk.ln2_gain)?;
        if let Some(qn) = &blk.q_norm {
            write_u8(&mut w, 1)?;
            write_dy_slice(&mut w, qn)?;
        } else {
            write_u8(&mut w, 0)?;
        }
        if let Some(kn) = &blk.k_norm {
            write_u8(&mut w, 1)?;
            write_dy_slice(&mut w, kn)?;
        } else {
            write_u8(&mut w, 0)?;
        }
        write_linear(&mut w, &blk.wq)?;
        write_linear(&mut w, &blk.wk)?;
        write_linear(&mut w, &blk.wv)?;
        write_linear(&mut w, &blk.wo)?;
        write_linear(&mut w, &blk.w_gate)?;
        write_linear(&mut w, &blk.w_up)?;
        write_linear(&mut w, &blk.w_down)?;
    }

    write_dy_slice(&mut w, &model.final_norm_gain)?;
    write_linear(&mut w, &model.lm_head)?;
    w.flush().map_err(|e| e.to_string())?;
    let meta = std::fs::metadata(path.as_ref()).map_err(|e| e.to_string())?;
    Ok(meta.len() as usize)
}

/// Load a `.fsc3` binary checkpoint directly into a [`CodedTransformerModel`] (zero repacking!).
pub fn load_fsc3<P: AsRef<Path>>(
    path: P,
    max_seq: usize,
) -> Result<CodedTransformerModel, String> {
    let f = File::open(path.as_ref()).map_err(|e| e.to_string())?;
    let mut r = BufReader::new(f);

    let mut magic = [0u8; 4];
    r.read_exact(&mut magic).map_err(|e| e.to_string())?;
    if &magic != FSC3_MAGIC {
        return Err(format!("not an .fsc3 file (bad magic {:?})", magic));
    }
    let version = read_u32(&mut r)?;
    if version != FSC3_VERSION {
        return Err(format!("unsupported .fsc3 version {version}"));
    }

    let pname_len = read_u32(&mut r)? as usize;
    let mut pname_bytes = vec![0u8; pname_len];
    r.read_exact(&mut pname_bytes).map_err(|e| e.to_string())?;
    let profile_name = String::from_utf8(pname_bytes).map_err(|e| e.to_string())?;
    let profile_name = Fspec3Profile::from_name(&profile_name).map_or(profile_name, |p| p.name().to_string());

    let vocab = read_u32(&mut r)? as usize;
    let hidden = read_u32(&mut r)? as usize;
    let intermediate = read_u32(&mut r)? as usize;
    let n_layers = read_u32(&mut r)? as usize;
    let n_heads = read_u32(&mut r)? as usize;
    let n_kv_heads = read_u32(&mut r)? as usize;
    let head_dim = read_u32(&mut r)? as usize;

    let kv_tail_len = read_u8(&mut r)?;
    let use_base_e = read_u8(&mut r)? != 0;
    let pos_kind = read_u8(&mut r)?;
    let tied = read_u8(&mut r)? != 0;
    let emit_rule = EmitRule {
        max_terms: read_u8(&mut r)? as usize,
        window: read_u8(&mut r)? as u32,
    };

    let rope_theta = read_f64(&mut r)?;
    let eps = read_dy(&mut r)?;
    let embed_mult = read_dy(&mut r)?;
    let attn_scale = read_dy(&mut r)?;
    let resid_mult = read_dy(&mut r)?;
    let logits_inv_scale = read_dy(&mut r)?;

    let pos_mode = if pos_kind == 0 {
        let g_len = read_u32(&mut r)? as usize;
        let mut gens = vec![0u8; g_len];
        r.read_exact(&mut gens).map_err(|e| e.to_string())?;
        PositionMode::HurwitzRotor { gens }
    } else {
        PositionMode::build_exact_dy_rope(head_dim, max_seq, rope_theta)
    };

    let (mut embed_syms, mut embed_scales) = if !tied {
        let emb_tail = read_u8(&mut r)?;
        let fields = cdp_fields(emb_tail);
        let scales = read_dy_vec(&mut r)?;
        let total_chunks = vocab * (hidden / 4);
        let mut packed = vec![0u8; total_chunks * fields];
        r.read_exact(&mut packed).map_err(|e| e.to_string())?;
        let mut syms = Vec::with_capacity(total_chunks);
        for ch in packed.chunks_exact(fields) {
            let f0 = ch[0];
            let f1 = if fields >= 2 { ch[1] } else { 0 };
            let f2 = if fields >= 3 { ch[2] } else { 0 };
            syms.push(decode_rebased_symbol(f0, f1, f2, emb_tail));
        }
        (syms, scales)
    } else {
        (Vec::new(), Vec::new())
    };

    let mut blocks = Vec::with_capacity(n_layers);
    for _ in 0..n_layers {
        let ln1_gain = read_dy_vec(&mut r)?;
        let ln2_gain = read_dy_vec(&mut r)?;
        let q_norm = if read_u8(&mut r)? != 0 {
            Some(read_dy_vec(&mut r)?)
        } else {
            None
        };
        let k_norm = if read_u8(&mut r)? != 0 {
            Some(read_dy_vec(&mut r)?)
        } else {
            None
        };
        let wq = read_linear(&mut r)?;
        let wk = read_linear(&mut r)?;
        let wv = read_linear(&mut r)?;
        let wo = read_linear(&mut r)?;
        let w_gate = read_linear(&mut r)?;
        let w_up = read_linear(&mut r)?;
        let w_down = read_linear(&mut r)?;
        blocks.push(CodedTransformerBlock {
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            ln1_gain,
            ln2_gain,
            q_norm,
            k_norm,
            eps,
            wq,
            wk,
            wv,
            wo,
            w_gate,
            w_up,
            w_down,
            attn_scale,
            resid_mult,
            use_base_e,
            emit_rule,
        });
    }

    let final_norm_gain = read_dy_vec(&mut r)?;
    let lm_head = read_linear(&mut r)?;

    if tied {
        embed_syms = unpack_symbols_from_coded_linear(&lm_head);
        embed_scales = lm_head.export_group_scales();
    }

    Ok(CodedTransformerModel {
        vocab,
        hidden,
        intermediate,
        n_heads,
        n_kv_heads,
        head_dim,
        rope_theta,
        profile_name,
        embed_syms,
        embed_scales,
        embed_mult,
        logits_inv_scale,
        pos_mode,
        kv_tail_len,
        blocks,
        final_norm_gain,
        eps,
        lm_head,
        emit_rule,
        tables: ExactTables::new(),
    })
}

// ============================================================================
// Logit Quality Metrics (NLL, PPL, KL, Top-1 Agreement)
// ============================================================================

#[derive(Clone, Debug, Default)]
pub struct EvalSummary {
    pub n_scored: usize,
    pub ref_nll: f64,
    pub ref_ppl: f64,
    pub coded_nll: f64,
    pub coded_ppl: f64,
    pub mean_kl: f64,
    pub top1_agree: f64,
}

fn log_softmax_f64(logits: &[f64]) -> Vec<f64> {
    let mx = logits
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let sum: f64 = logits.iter().map(|&v| (v - mx).exp()).sum();
    let lse = mx + sum.ln();
    logits.iter().map(|&v| v - lse).collect()
}

/// Compare hidden states & logits across the first `n_toks` tokens between exact BF16 and
/// `CodedTransformerModel` to pinpoint any numerical or scaling discrepancy immediately.
pub fn diagnose_layer_parity(
    bf16: &Bf16RefModel,
    coded: &CodedTransformerModel,
    tokens: &[usize],
    threads: usize,
) {
    let cosine = |a: &[f32], b: &[Dy]| -> (f64, f64, f64) {
        let mut dot = 0.0f64;
        let mut na = 0.0f64;
        let mut nb = 0.0f64;
        for (&x, y) in a.iter().zip(b.iter()) {
            let xf = x as f64;
            let yf = y.to_f64();
            dot += xf * yf;
            na += xf * xf;
            nb += yf * yf;
        }
        let cos = dot / (na.sqrt() * nb.sqrt() + 1e-30);
        (cos, na.sqrt(), nb.sqrt())
    };

    let n = tokens.len().min(6);
    let (ref_logits, _, _, _) = bf16.forward_sequence(&tokens[..n], true, false, threads);
    let mut st = coded.new_state();
    for pos in 0..n {
        let clog = coded.forward_token_par(tokens[pos], &mut st, threads, true, None);
        let (c, nb, nc) = cosine(&ref_logits[pos], &clog);
        let r_top = ref_logits[pos]
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map(|(i, v)| (i, *v))
            .unwrap();
        let c_top = clog
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.cmp_exact(*b.1))
            .map(|(i, v)| (i, v.to_f64()))
            .unwrap();
        println!(
            "  [diag] pos={pos} tok={:>5} logits: cos={c:.5} | ||bf16||={nb:.2} ||coded||={nc:.2} | ref_top={}({:.2}) coded_top={}({:.2})",
            tokens[pos], r_top.0, r_top.1, c_top.0, c_top.1
        );
    }

    // Also inspect BF16 vs Coded layer-by-layer at pos=1 (non-sink token) AND check weight SQNR!
    let d = bf16.cfg.hidden_size;
    let ff = bf16.cfg.intermediate_size;
    let nh = bf16.cfg.num_attention_heads;
    let nkvh = bf16.cfg.num_key_value_heads;
    let hd = bf16.cfg.head_dim;
    let q_dim = nh * hd;
    let kv_dim = nkvh * hd;
    let eps = bf16.cfg.rms_norm_eps as f32;
    let embed_mult = bf16.cfg.embed_mult as f32;
    let attn_scale = bf16.cfg.attn_scale as f32;
    let resid_mult = bf16.cfg.resid_mult as f32;
    let heads_per_kv = nh / nkvh;

    let mut k_cache: Vec<Vec<Vec<f32>>> = (0..bf16.layers.len()).map(|_| Vec::new()).collect();
    let mut v_cache: Vec<Vec<Vec<f32>>> = (0..bf16.layers.len()).map(|_| Vec::new()).collect();
    let mut cst = coded.new_state();
    for pos in 0..2.min(tokens.len()) {
        let tok = tokens[pos];
        let mut xb = vec![0.0f32; d];
        for i in 0..d {
            xb[i] = bf16_to_f32(bf16.embed[tok * d + i]) * embed_mult;
        }
        let chunks = d / 4;
        let row = &coded.embed_syms[tok * chunks..(tok + 1) * chunks];
        let eff_scale = coded.embed_scales[tok].mul(coded.embed_mult);
        let mut xc = vec![Dy::ZERO; d];
        for c in 0..chunks {
            let w = row[c].decode_w().0;
            for k in 0..4 {
                xc[4 * c + k] = Dy::int(w[k] as i64).mul(eff_scale);
            }
        }
        let mut h_buf = vec![0.0f32; d];
        let mut q = vec![0.0f32; q_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; q_dim];
        let mut o_out = vec![0.0f32; d];
        let mut gate = vec![0.0f32; ff];
        let mut up = vec![0.0f32; ff];
        let mut act = vec![0.0f32; ff];
        let mut down = vec![0.0f32; d];
        for li in 0..bf16.layers.len() {
            let bl = &bf16.layers[li];
            let cl = &coded.blocks[li];
            rmsnorm_f32(&xb, &bl.ln1, eps, &mut h_buf);
            bf16_gemv_par(&bl.wq, q_dim, d, &h_buf, &mut q, threads);
            bf16_gemv_par(&bl.wk, kv_dim, d, &h_buf, &mut k, threads);
            bf16_gemv_par(&bl.wv, kv_dim, d, &h_buf, &mut v, threads);
            if let Some(qn) = &bl.q_norm {
                let mut tmp = vec![0.0f32; hd];
                for h in 0..nh {
                    let sl = &mut q[h * hd..(h + 1) * hd];
                    rmsnorm_f32(sl, qn, eps, &mut tmp);
                    sl.copy_from_slice(&tmp);
                }
            }
            if let Some(kn) = &bl.k_norm {
                let mut tmp = vec![0.0f32; hd];
                for kvh in 0..nkvh {
                    let sl = &mut k[kvh * hd..(kvh + 1) * hd];
                    rmsnorm_f32(sl, kn, eps, &mut tmp);
                    sl.copy_from_slice(&tmp);
                }
            }
            for h in 0..nh {
                apply_rope_f32(&mut q[h * hd..(h + 1) * hd], &bf16.rope_cos, &bf16.rope_sin, hd, pos);
            }
            for kvh in 0..nkvh {
                apply_rope_f32(&mut k[kvh * hd..(kvh + 1) * hd], &bf16.rope_cos, &bf16.rope_sin, hd, pos);
            }
            k_cache[li].push(k.clone());
            v_cache[li].push(v.clone());
            let seq = pos + 1;
            let mut scores = vec![0.0f32; seq];
            for h in 0..nh {
                let kvh = h / heads_per_kv;
                let qh = &q[h * hd..(h + 1) * hd];
                let mut mx = f32::NEG_INFINITY;
                for t in 0..seq {
                    let kh = &k_cache[li][t][kvh * hd..(kvh + 1) * hd];
                    let mut dot = 0.0f32;
                    for j in 0..hd { dot += qh[j] * kh[j]; }
                    let sc = dot * attn_scale;
                    scores[t] = sc;
                    if sc > mx { mx = sc; }
                }
                let mut z = 0.0f32;
                for t in 0..seq { scores[t] = (scores[t] - mx).exp(); z += scores[t]; }
                let inv_z = 1.0 / z;
                let oh = &mut attn_out[h * hd..(h + 1) * hd];
                oh.fill(0.0);
                for t in 0..seq {
                    let p = scores[t] * inv_z;
                    let vh = &v_cache[li][t][kvh * hd..(kvh + 1) * hd];
                    for j in 0..hd { oh[j] += p * vh[j]; }
                }
            }
            bf16_gemv_par(&bl.wo, d, q_dim, &attn_out, &mut o_out, threads);
            for i in 0..d { xb[i] += o_out[i] * resid_mult; }
            rmsnorm_f32(&xb, &bl.ln2, eps, &mut h_buf);
            bf16_gemv_par(&bl.w_gate, ff, d, &h_buf, &mut gate, threads);
            bf16_gemv_par(&bl.w_up, ff, d, &h_buf, &mut up, threads);
            for i in 0..ff {
                let g = gate[i];
                act[i] = (g / (1.0 + (-g).exp())) * up[i];
            }
            bf16_gemv_par(&bl.w_down, d, ff, &act, &mut down, threads);
            for i in 0..d { xb[i] += down[i] * resid_mult; }

            cl.forward_token(&mut xc, &mut cst.kv[li], &coded.pos_mode, pos, &coded.tables, threads, None);
            if pos == 1 && (li < 4 || li % 6 == 0 || li + 1 == bf16.layers.len()) {
                let (c, nb, nc) = cosine(&xb, &xc);
                println!("  [diag pos=1] Layer {:>2} : cos={c:.5} | ||bf16||={nb:.4} | ||coded||={nc:.4}", li);
            }
        }
        if pos == 1 {
            rmsnorm_f32(&xb, &bf16.final_norm, eps, &mut h_buf);
            let hc = coded.tables.rmsnorm_exact(&xc, &coded.final_norm_gain, coded.eps);
            let (c, nb, nc) = cosine(&h_buf, &hc);
            println!("  [diag pos=1] final_norm: cos={c:.5} | ||bf16||={nb:.4} | ||coded||={nc:.4}");
        }
    }
}

/// Compare per-position BF16 reference logits vs exact `Dy` coded logits on `tokens`
/// (predicting `tokens[t+1]` from logits at position `t`).
pub fn compare_logits_quality(
    tokens: &[usize],
    ref_logits: &[Vec<f32>],
    coded_logits: &[Vec<Dy>],
) -> EvalSummary {
    let n = tokens.len().saturating_sub(1);
    assert!(ref_logits.len() >= n && coded_logits.len() >= n);
    let mut ref_nll_sum = 0.0f64;
    let mut coded_nll_sum = 0.0f64;
    let mut kl_sum = 0.0f64;
    let mut top1_hits = 0usize;

    for t in 0..n {
        let target = tokens[t + 1];
        let rf: Vec<f64> = ref_logits[t].iter().map(|&v| v as f64).collect();
        let cf: Vec<f64> = coded_logits[t].iter().map(|d| d.to_f64()).collect();
        let lpr = log_softmax_f64(&rf);
        let lpc = log_softmax_f64(&cf);

        ref_nll_sum += -lpr[target];
        coded_nll_sum += -lpc[target];

        let mut kl = 0.0f64;
        let mut r_best = 0usize;
        let mut c_best = 0usize;
        for i in 0..lpr.len() {
            let pr = lpr[i].exp();
            if pr > 1e-12 {
                kl += pr * (lpr[i] - lpc[i]);
            }
            if rf[i] > rf[r_best] {
                r_best = i;
            }
            if cf[i] > cf[c_best] {
                c_best = i;
            }
        }
        kl_sum += kl;
        if r_best == c_best {
            top1_hits += 1;
        }
    }

    let nf = n.max(1) as f64;
    let ref_nll = ref_nll_sum / nf;
    let coded_nll = coded_nll_sum / nf;
    EvalSummary {
        n_scored: n,
        ref_nll,
        ref_ppl: ref_nll.exp(),
        coded_nll,
        coded_ppl: coded_nll.exp(),
        mean_kl: kl_sum / nf,
        top1_agree: (top1_hits as f64) / nf,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::coded_block::CodedInput;
    use twindragon_core::enumerate_rate_class;

    #[test]
    fn verify_fspec3_to_coded_linear_exact_scale_factor_of_2() {
        // Verify BOTH RowFloat AND G128+RHT64 E-Twist match `W_hat @ x` (> 28 dB) with 0 floats!
        let rows = 64usize;
        let cols = 256usize;
        let mut s = 0xCAFE_BABEu64;
        let mut w = vec![0.0f64; rows * cols];
        for v in w.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            *v = (((s >> 33) as i64 - (1i64 << 30)) as f64) / ((1i64 << 30) as f64) * 0.25;
        }
        let mut x = vec![0.0f64; cols];
        for v in x.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *v = (((s >> 33) as i64 - (1i64 << 30)) as f64) / ((1i64 << 30) as f64) * 1.5;
        }
        let x_dy: Vec<Dy> = x.iter().map(|&v| Dy::from_f64(v)).collect();
        let rule = EmitRule {
            max_terms: 4,
            window: 16,
        };

        for (profile, scale_mode, inc) in [
            (Fspec3Profile::E2Wide, ScaleMode::RowFloat, IncoherenceMode::None),
            (
                Fspec3Profile::E3,
                ScaleMode::GroupFloat { group_size: 128 },
                IncoherenceMode::RightRhtPeriodic64 {
                    mask: TD_RHT64_SIGN_MASK,
                },
            ),
        ] {
            let cfg = Fspec3PtqConfig {
                profile,
                scale_mode,
                incoherence: inc,
                use_ldlq: false,
                hessian_damp: 0.05,
                scale_iters: 2,
            };
            let layer = quantize_matrix_fspec3_layer_par(&w, rows, cols, None, &cfg, 2);
            layer.verify_invariants().unwrap();
            let lin = fspec3_layer_to_coded_linear(&layer);
            let inp = CodedInput::from_dy(&x_dy, lin.group_chunks, lin.rht64_mask, rule);
            let y_coded = lin.forward_input_par(&inp, 2);

            let w_hat = layer.dequantize_dense();
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            let mut err_hat = 0.0f64;
            for r in 0..rows {
                let mut y_ref = 0.0f64;
                let mut y_hat = 0.0f64;
                for c in 0..cols {
                    y_ref += w[r * cols + c] * x[c];
                    y_hat += w_hat[r * cols + c] * x[c];
                }
                let yc = y_coded[r].to_f64();
                sig += y_ref * y_ref;
                err += (y_ref - yc) * (y_ref - yc);
                err_hat += (y_hat - yc) * (y_hat - yc);
            }
            let snr = 10.0 * (sig / err.max(1e-30)).log10();
            let snr_hat = 10.0 * (sig / err_hat.max(1e-30)).log10();
            assert!(
                snr_hat > 28.0,
                "{}: CodedLinear vs W_hat @ x mismatch! SNR = {snr_hat:.2} dB",
                profile.name()
            );
            assert!(
                snr > 11.5,
                "{}: CodedLinear vs W_orig @ x SNR too low: {snr:.2} dB",
                profile.name()
            );
        }
    }

    #[test]
    fn verify_fsc3_save_load_bit_exact() {
        let vocab = 64usize;
        let hidden = 64usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 16usize;
        let ff = 128usize;
        let cb2 = enumerate_rate_class(2);
        let make_lin = |rows: usize, cols: usize, seed: u64| -> CodedLinear {
            let chunks = cols / 4;
            let mut s = seed;
            let mut syms = Vec::with_capacity(rows * chunks);
            for _ in 0..(rows * chunks) {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                syms.push(cb2[((s >> 32) as usize) % cb2.len()]);
            }
            CodedLinear::from_symbols_pow2(&syms, rows, chunks, 2, vec![-5; rows])
        };
        let rule = EmitRule {
            max_terms: 3,
            window: 16,
        };
        let lm_head = make_lin(vocab, hidden, 999);
        let embed_syms = unpack_symbols_from_coded_linear(&lm_head);
        let embed_scales = lm_head.export_group_scales();
        let model = CodedTransformerModel {
            vocab,
            hidden,
            intermediate: ff,
            n_heads,
            n_kv_heads,
            head_dim,
            rope_theta: 10000.0,
            profile_name: "Td-e2w".to_string(),
            embed_syms,
            embed_scales,
            embed_mult: Dy::int(12),
            logits_inv_scale: Dy::raw(1, -2),
            pos_mode: PositionMode::build_exact_dy_rope(head_dim, 32, 10000.0),
            kv_tail_len: 2,
            blocks: vec![CodedTransformerBlock {
                hidden,
                n_heads,
                n_kv_heads,
                head_dim,
                ln1_gain: vec![Dy::ONE; hidden],
                ln2_gain: vec![Dy::ONE; hidden],
                q_norm: Some(vec![Dy::ONE; head_dim]),
                k_norm: Some(vec![Dy::ONE; head_dim]),
                eps: Dy::from_f64(1e-5),
                wq: make_lin(hidden, hidden, 1),
                wk: make_lin(n_kv_heads * head_dim, hidden, 2),
                wv: make_lin(n_kv_heads * head_dim, hidden, 3),
                wo: make_lin(hidden, hidden, 4),
                w_gate: make_lin(ff, hidden, 5),
                w_up: make_lin(ff, hidden, 6),
                w_down: make_lin(hidden, ff, 7),
                attn_scale: Dy::raw(1, -6),
                resid_mult: Dy::from_f64(0.263),
                use_base_e: true,
                emit_rule: rule,
            }],
            final_norm_gain: vec![Dy::ONE; hidden],
            eps: Dy::from_f64(1e-5),
            lm_head,
            emit_rule: rule,
            tables: ExactTables::new(),
        };

        let tmp = std::env::temp_dir().join("twindragon_test_roundtrip.fsc3");
        save_fsc3(&model, &tmp).expect("save_fsc3 failed");
        let loaded = load_fsc3(&tmp, 32).expect("load_fsc3 failed");
        let _ = std::fs::remove_file(&tmp);

        let mut st1 = model.new_state();
        let mut st2 = loaded.new_state();
        for &tok in &[5usize, 17, 42, 0, 11] {
            let l1 = model.forward_token(tok, &mut st1);
            let l2 = loaded.forward_token(tok, &mut st2);
            assert_eq!(l1, l2, "FSC3 save/load roundtrip mismatch at tok={tok}");
        }
    }

    #[test]
    fn verify_etwist_zero_bloat_transformer_multiprompt_and_fsc3_parity() {
        let vocab = 64usize;
        let hidden = 256usize;
        let ff = 512usize;
        let n_heads = 4usize;
        let n_kv_heads = 2usize;
        let head_dim = 64usize;
        let group_chunks = 32usize; // G128
        let rht_mask = Some(TD_RHT64_SIGN_MASK);
        let rule = EmitRule {
            max_terms: 3,
            window: 16,
        };

        let make_etwist_syms_and_scales = |rows: usize, cols: usize, tail_len: u8, gc: usize, seed: u64| -> (Vec<Symbol>, Vec<Dy>) {
            let chunks = cols / 4;
            let ng = chunks / gc;
            let mut s = seed;
            let mut next = || -> u64 {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                s
            };
            let mut syms = vec![Symbol::ZERO; rows * chunks];
            for r in 0..rows {
                let mut c = 0usize;
                while c < chunks {
                    let d0 = ((next() >> 32) & 3) as u8;
                    for lane in 0..2 {
                        let h = ((next() >> 32) % 125) as u8;
                        syms[r * chunks + c + lane] = if h >= 120 {
                            Symbol::ZERO
                        } else {
                            let slot = h / 24;
                            let u = h % 24;
                            let d1 = ((next() >> 24) & 3) as u8;
                            let d2 = if tail_len == 3 { ((next() >> 20) & 3) as u8 } else { 0 };
                            Symbol::general(u, slot & 1, slot / 2, tail_len, [d0, d1, d2, 0])
                        };
                    }
                    c += 2;
                }
            }
            let scales: Vec<Dy> = (0..rows * ng)
                .map(|i| Dy::from_f64(0.008 + ((i % 9) as f64) * 0.0015))
                .collect();
            (syms, scales)
        };

        for (tail_len, expected_payload_bpw, expected_total_bpw, name) in [
            (2u8, 2.500f64, 2.625f64, "Td-e2"),
            (3u8, 3.000f64, 3.125f64, "Td-e3"),
        ] {
            let build_lin_pair = |rows: usize, cols: usize, gc: usize, mask: Option<u64>, seed: u64| -> (CodedLinear, CodedLinear) {
                let chunks = cols / 4;
                let (syms, scales) = make_etwist_syms_and_scales(rows, cols, tail_len, gc, seed);
                let packed = CodedLinear::from_grouped_etwist_symbols(&syms, rows, chunks, gc, tail_len, scales.clone(), mask);
                let unpacked = CodedLinear::from_grouped_symbols(&syms, rows, chunks, gc, tail_len, scales, mask);
                let n_w = (rows * cols) as f64;
                let payload_bpw = (packed.weight_bytes() as f64) * 8.0 / n_w;
                assert!(
                    (payload_bpw - expected_payload_bpw).abs() < 1e-12,
                    "{name}: payload bpw {payload_bpw} != {expected_payload_bpw}"
                );
                if gc == 32 {
                    let total_bpw = (packed.byte_size() as f64) * 8.0 / n_w;
                    assert!(
                        (total_bpw - expected_total_bpw).abs() < 1e-12,
                        "{name}: total G128 bpw {total_bpw} != {expected_total_bpw}"
                    );
                }
                (packed, unpacked)
            };

            let (lm_p, lm_u) = build_lin_pair(vocab, hidden, hidden / 4, None, 900 + tail_len as u64);
            let embed_syms = unpack_symbols_from_coded_linear(&lm_p);
            assert_eq!(embed_syms, unpack_symbols_from_coded_linear(&lm_u));
            let embed_scales = lm_p.export_group_scales();

            let mut blocks_p = Vec::new();
            let mut blocks_u = Vec::new();
            for li in 0..2usize {
                let base_seed = 1000 * (li as u64 + 1) + (tail_len as u64) * 100;
                let (wq_p, wq_u) = build_lin_pair(hidden, hidden, group_chunks, rht_mask, base_seed + 1);
                let (wk_p, wk_u) = build_lin_pair(n_kv_heads * head_dim, hidden, group_chunks, rht_mask, base_seed + 2);
                let (wv_p, wv_u) = build_lin_pair(n_kv_heads * head_dim, hidden, group_chunks, rht_mask, base_seed + 3);
                let (wo_p, wo_u) = build_lin_pair(hidden, hidden, group_chunks, rht_mask, base_seed + 4);
                let (wg_p, wg_u) = build_lin_pair(ff, hidden, group_chunks, rht_mask, base_seed + 5);
                let (wu_p, wu_u) = build_lin_pair(ff, hidden, group_chunks, rht_mask, base_seed + 6);
                let (wd_p, wd_u) = build_lin_pair(hidden, ff, group_chunks, rht_mask, base_seed + 7);

                let mk_blk = |wq, wk, wv, wo, w_gate, w_up, w_down| CodedTransformerBlock {
                    hidden,
                    n_heads,
                    n_kv_heads,
                    head_dim,
                    ln1_gain: vec![Dy::ONE; hidden],
                    ln2_gain: vec![Dy::ONE; hidden],
                    q_norm: Some(vec![Dy::ONE; head_dim]),
                    k_norm: Some(vec![Dy::ONE; head_dim]),
                    eps: Dy::from_f64(1e-5),
                    wq,
                    wk,
                    wv,
                    wo,
                    w_gate,
                    w_up,
                    w_down,
                    attn_scale: Dy::raw(1, -3),
                    resid_mult: Dy::from_f64(0.5),
                    use_base_e: true,
                    emit_rule: rule,
                };
                blocks_p.push(mk_blk(wq_p, wk_p, wv_p, wo_p, wg_p, wu_p, wd_p));
                blocks_u.push(mk_blk(wq_u, wk_u, wv_u, wo_u, wg_u, wu_u, wd_u));
            }

            let mk_model = |blocks, lm_head| CodedTransformerModel {
                vocab,
                hidden,
                intermediate: ff,
                n_heads,
                n_kv_heads,
                head_dim,
                rope_theta: 10000.0,
                profile_name: name.to_string(),
                embed_syms: embed_syms.clone(),
                embed_scales: embed_scales.clone(),
                embed_mult: Dy::int(4),
                logits_inv_scale: Dy::ONE,
                pos_mode: PositionMode::build_exact_dy_rope(head_dim, 64, 10000.0),
                kv_tail_len: 2,
                blocks,
                final_norm_gain: vec![Dy::ONE; hidden],
                eps: Dy::from_f64(1e-5),
                lm_head,
                emit_rule: rule,
                tables: ExactTables::new(),
            };

            let model_packed = mk_model(blocks_p, lm_p);
            let model_unpacked = mk_model(blocks_u, lm_u);

            // Verify .fsc3 v4 save/load preserves zero-bloat E-Twist packing
            let tmp = std::env::temp_dir().join(format!("twindragon_etwist_t{tail_len}.fsc3"));
            save_fsc3(&model_packed, &tmp).expect("save_fsc3 etwist failed");
            let model_loaded = load_fsc3(&tmp, 64).expect("load_fsc3 etwist failed");
            let _ = std::fs::remove_file(&tmp);
            assert_eq!(model_loaded.blocks[0].wq.etwist_tail_len, Some(tail_len));
            assert_eq!(model_loaded.body_weight_bytes(), model_packed.body_weight_bytes());
            assert!(
                model_packed.body_weight_bytes() < model_unpacked.body_weight_bytes(),
                "{name}: packed body bytes ({}) must be strictly smaller than unpacked ({})",
                model_packed.body_weight_bytes(),
                model_unpacked.body_weight_bytes()
            );

            // Multi-prompt autoregressive generation parity: 0 bit mismatches across all logits & tokens!
            let prompts: &[&[usize]] = &[&[3, 17, 42, 0, 11], &[61, 8, 25, 19, 4, 53]];
            for prompt in prompts {
                let mut st_p = model_packed.new_state();
                let mut st_u = model_unpacked.new_state();
                let mut st_l = model_loaded.new_state();
                let mut last_tok = 0usize;
                for &tok in *prompt {
                    let lp = model_packed.forward_token_par(tok, &mut st_p, 4, true, None);
                    let lu = model_unpacked.forward_token_par(tok, &mut st_u, 2, true, None);
                    let ll = model_loaded.forward_token_par(tok, &mut st_l, 1, true, None);
                    assert_eq!(lp, lu, "{name}: packed vs unpacked logit mismatch on prompt tok={tok}");
                    assert_eq!(lp, ll, "{name}: packed vs reloaded .fsc3 logit mismatch on prompt tok={tok}");
                    last_tok = lp
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.cmp_exact(*b.1))
                        .map(|(i, _)| i)
                        .unwrap();
                }
                for step in 0..4 {
                    let lp = model_packed.forward_token_par(last_tok, &mut st_p, 4, true, None);
                    let lu = model_unpacked.forward_token_par(last_tok, &mut st_u, 2, true, None);
                    let ll = model_loaded.forward_token_par(last_tok, &mut st_l, 4, true, None);
                    assert_eq!(lp, lu, "{name}: packed vs unpacked mismatch at gen step {step}");
                    assert_eq!(lp, ll, "{name}: packed vs .fsc3 mismatch at gen step {step}");
                    last_tok = lp
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.cmp_exact(*b.1))
                        .map(|(i, _)| i)
                        .unwrap();
                }
            }
        }
    }
}

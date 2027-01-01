// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Full Pure-Rust Llama / Qwen2 / Qwen3 Transformer Inference Engine.
//!
//! Features:
//! - **Zero-allocation decode loop (`DecodeScratch`)**: zero heap `malloc`/`free` per token.
//! - **Pluggable Linear Backends**:
//!   - `Bf16` (Arm NEON / AVX2 FMA exact reference)
//!   - `Q4K` / `Q6K` (authentic `llama.cpp` baseline for full-model comparisons)
//!   - `HTwist0Mul` (`HTwistGroupedMatrix`: bit-exact 0-mul select-add, 64-row NEON / AVX2)
//!   - `HTwistDot` (`HTwistGroupedDotMatrix`: 4-accumulator Arm NEON `sdot`, `A7 x-tw` / `A8`)
//! - **Multi-Precision KV-Cache (`F32`, `F16`, `I8`)**: per-head-token symmetric INT8 KV cache
//!   cuts KV memory 4× for long-context CPU inference.
//! - **NEON-accelerated GQA attention, QK-Norm (Qwen3), RoPE, RMSNorm, and SwiGLU**.

use crate::json::parse_json;
use crate::safetensors::{bf16_to_f32, f32_to_bf16, SafetensorsReader};
use twindragon_core::{
    pack_oct15_c2g_pair, pack_oct15_c2g_symbols, pack_oct15_c3g_pair, pack_oct15_c3g_symbols,
    generate_rht_signs, generate_rht_signs_from_mask64, Fspec3Profile, HTwistSymbol, F24_LUT, F600_LUT,
    K_BITS_C2G_O15, K_BITS_C3G_O15, K_BITS_F24, K_BITS_F600, TD_RHT64_SIGN_MASK,
};
use twindragon_kernels::q4k_baseline::{f16_to_f32, f32_to_f16};
use twindragon_kernels::{
    apple_amx_available, batched_gemm_available, build_x_tw_lut_into, expf_det,
    has_avx512_vnni_htwist_dot, matmat4_htwist_dot_grouped_pair_st, matmat_bf16_amx_par,
    matmat_htwist_dot_grouped_expert_st, matmat_htwist_dot_grouped_multi_par,
    matmat_htwist_dot_grouped_pair_prerht_st, matmat_htwist_dot_grouped_par,
    matvec_htwist_dot_grouped_multi_par, matvec_htwist_dot_grouped_pair_rows_prequant,
    matvec_htwist_dot_grouped_par, matvec_htwist_dot_grouped_pow2_i64_par,
    matvec_htwist_dot_grouped_rows_with_lut, matvec_htwist_grouped_par, matvec_q4k_q8k_par,
    matvec_q6k_q8k_par, moe_swiglu_nested_work_balanced_par, prefill_effective_threads,
    prefill_elementwise_threads, prepare_rht_batch_f32,
    quantize_grouped_activation_into, quantize_q8_k, quantize_rht_batch_i8, swiglu_nested_cpu_par,
    swiglu_nested_cpu_prequant_par, HTwistGroupedDotMatrix, HTwistGroupedMatrix,
    HTwistNestedSoaMatrix, NestedSwiGluConfig, Q4KMatrix, Q6KMatrix, SpinLimitGuard,
};
use twindragon_ptq::{
    quantize_matrix_polytope_rtn_par,
    quantize_matrix_fspec3_layer_par, quantize_matrix_htwist_imatrix_par,
    quantize_matrix_htwist_nested_par, quantize_matrix_htwist_par, Fspec3PtqConfig,
    HTwistPtqConfig, IncoherenceMode, ScaleMode,
};
use std::fs;
use std::path::Path;
use std::time::Instant;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// RoPE frequency scaling configuration (Llama-3.1/3.3 smooth frequency-band scaling,
/// linear scaling, Gemma 4 proportional partial-rotary RoPE, or Beam 1.0 NoPE).
#[derive(Clone, Debug, PartialEq)]
pub enum RopeScaling {
    None,
    Linear {
        factor: f64,
    },
    Llama3 {
        factor: f64,
        low_freq_factor: f64,
        high_freq_factor: f64,
        original_max_position_embeddings: usize,
    },
    /// Gemma 4 global-layer proportional RoPE: rotates only `floor(partial_rotary_factor * head_dim / 2)`
    /// frequency pairs using denominator `head_dim` (`inv_freq[i] = 0` for remaining channels).
    Proportional {
        partial_rotary_factor: f64,
    },
    /// Beam 1.0 global-layer NoPE (no rotary position embedding applied).
    NoPE,
}

impl Default for RopeScaling {
    fn default() -> Self {
        RopeScaling::None
    }
}

/// High-level model architecture family.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ModelArch {
    Standard,
    Gemma4,
    Gemma4Unified,
    Beam,
}

impl Default for ModelArch {
    fn default() -> Self {
        ModelArch::Standard
    }
}

/// Gated MLP activation family (`SwiGLU` vs Gemma 4 `GeGLU`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum HiddenAct {
    Silu,
    GeluPytorchTanh,
}

impl Default for HiddenAct {
    fn default() -> Self {
        HiddenAct::Silu
    }
}

/// Per-layer attention pattern for hybrid sliding/global architectures (Gemma 4, Beam 1.0).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum LayerAttnKind {
    Full,
    Sliding,
}

/// Resolve a zero-pad group size in `{32, 64, 128}` that evenly divides `cols`.
/// For example, `cols = 704` (`11 * 64`) or `cols = 2112` (`33 * 64`) resolve to `64`
/// when `128` is requested, preserving exact `cols` with zero padding.
#[inline]
pub fn resolve_group_size_for_cols(requested: usize, cols: usize) -> usize {
    if requested > 0 && cols % requested == 0 && matches!(requested, 32 | 64 | 128) {
        return requested;
    }
    for &cand in &[128usize, 64, 32] {
        if cols % cand == 0 {
            return cand;
        }
    }
    cols.max(4)
}

/// Default dynamic activation quantization width (`±127`) written to new GGUF and `.tdgn` files.
pub const DEFAULT_ACTIVATION_QMAX: u32 = 127;

/// Validate `twindragon.activation_qmax` metadata value (must be `63` or `127`).
pub fn validate_activation_qmax(qmax: u32) -> Result<u32, String> {
    match qmax {
        63 | 127 => Ok(qmax),
        other => Err(format!(
            "invalid twindragon.activation_qmax={other}: expected 63 or 127"
        )),
    }
}

/// Standard Llama / Qwen2 / Qwen3 / OLMoE / Qwen3-MoE / Mixtral / Gemma 4 / Beam 1.0 Transformer configuration.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelConfig {
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    /// Model's native context length (`max_position_embeddings` / GGUF `{arch}.context_length`).
    pub max_position_embeddings: usize,
    /// Optional declared `twindragon.activation_qmax` (`Some(63)` or `Some(127)`, or `None` for legacy files).
    pub activation_qmax: Option<u32>,
    pub rms_norm_eps: f32,
    pub rope_theta: f64,
    pub rope_scaling: RopeScaling,
    pub tie_word_embeddings: bool,
    /// Total routed experts per MoE layer (`0` for dense models).
    pub num_experts: usize,
    /// Active experts routed per token (`top_k`; `0` for dense models).
    pub num_experts_per_tok: usize,
    /// Per-expert MLP intermediate dimension (falls back to `intermediate_size`).
    pub moe_intermediate_size: usize,
    /// Whether to renormalize top-k softmax routing weights to sum to 1 (true in Qwen3-MoE, false in OLMoE).
    pub norm_topk_prob: bool,
    /// Architecture family (`Standard`, `Gemma4`, `Gemma4Unified`, `Beam`).
    pub model_arch: ModelArch,
    /// Gated MLP activation (`Silu` for SwiGLU, `GeluPytorchTanh` for Gemma 4 GeGLU).
    pub hidden_act: HiddenAct,
    /// Per-layer attention pattern (`Full` vs `Sliding`); empty means all layers are `Full`.
    pub layer_types: Vec<LayerAttnKind>,
    /// Sliding window size on `LayerAttnKind::Sliding` layers (`None` = full causal).
    pub sliding_window: Option<usize>,
    /// Override `head_dim` on global (`Full`) layers when distinct from sliding `head_dim` (Gemma 4: 512).
    pub global_head_dim: Option<usize>,
    /// Override `num_key_value_heads` on global (`Full`) layers (Gemma 4 26B: 2, Gemma 4 12B: 1).
    pub num_global_key_value_heads: Option<usize>,
    /// When `true`, global (`Full`) layers reuse `K` projection as `V` (Gemma 4: no `v_proj` tensor).
    pub attention_k_eq_v: bool,
    /// Override RoPE base theta on global (`Full`) layers (Gemma 4: `1_000_000.0`).
    pub global_rope_theta: Option<f64>,
    /// Override RoPE scaling on global (`Full`) layers (Gemma 4: `Proportional { 0.25 }`, Beam 1.0: `NoPE`).
    pub global_rope_scaling: Option<RopeScaling>,
    /// Optional final logit softcapping (`cap * tanh(logits / cap)` — Gemma 4 / Beam 1.0: `Some(30.0)`).
    pub final_logit_softcapping: Option<f32>,
    /// Whether MoE layers run an always-on parallel dense MLP branch alongside routed experts (Gemma 4 26B).
    pub has_parallel_dense_moe: bool,
    /// First layer index that uses MoE (`0` = all layers MoE when `is_moe()`; Beam 1.0: `3` for 3 dense + 49 MoE).
    pub moe_first_layer: usize,
    /// Optional Beam 1.0 scalable-softmax query scaling `(base, exponent)` -> `(1 + (pos + 1) / base)^exponent`
    /// applied on global NoPE layers (Beam 1.0: `Some((2048.0, 0.1))`).
    pub scalable_softmax_base: Option<(f64, f64)>,
    /// Whether attention applies a learned pre-`o_proj` sigmoid gate (`self_attn.gate_proj` + `gate_bias`, Beam 1.0).
    pub has_attn_gate: bool,
    /// HuggingFace Safetensors prefix for text weights (`"model."` or `"model.language_model."`).
    pub text_weight_prefix: String,
}

impl Default for ModelConfig {
    fn default() -> Self {
        Self {
            hidden_size: 0,
            intermediate_size: 0,
            num_hidden_layers: 0,
            num_attention_heads: 1,
            num_key_value_heads: 1,
            head_dim: 0,
            vocab_size: 0,
            max_position_embeddings: 32768,
            activation_qmax: None,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            model_arch: ModelArch::Standard,
            hidden_act: HiddenAct::Silu,
            layer_types: Vec::new(),
            sliding_window: None,
            global_head_dim: None,
            num_global_key_value_heads: None,
            attention_k_eq_v: false,
            global_rope_theta: None,
            global_rope_scaling: None,
            final_logit_softcapping: None,
            has_parallel_dense_moe: false,
            moe_first_layer: 0,
            scalable_softmax_base: None,
            has_attn_gate: false,
            text_weight_prefix: "model.".to_string(),
        }
    }
}

fn parse_rope_scaling_obj(rs: &crate::json::Json, null_is_nope: bool) -> Result<RopeScaling, String> {
    if matches!(rs, crate::json::Json::Null) {
        return Ok(if null_is_nope {
            RopeScaling::NoPE
        } else {
            RopeScaling::None
        });
    }
    let rtype = rs
        .get("rope_type")
        .or_else(|| rs.get("type"))
        .and_then(|v| v.as_str());
    match rtype {
        Some("llama3") => Ok(RopeScaling::Llama3 {
            factor: rs.get("factor").and_then(|v| v.as_f64()).unwrap_or(8.0),
            low_freq_factor: rs.get("low_freq_factor").and_then(|v| v.as_f64()).unwrap_or(1.0),
            high_freq_factor: rs.get("high_freq_factor").and_then(|v| v.as_f64()).unwrap_or(4.0),
            original_max_position_embeddings: rs
                .get("original_max_position_embeddings")
                .and_then(|v| v.as_usize())
                .unwrap_or(8192),
        }),
        Some("linear") => Ok(RopeScaling::Linear {
            factor: rs.get("factor").and_then(|v| v.as_f64()).unwrap_or(1.0),
        }),
        Some("proportional") => Ok(RopeScaling::Proportional {
            partial_rotary_factor: rs
                .get("partial_rotary_factor")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.25),
        }),
        Some("none") | Some("nope") => Ok(RopeScaling::NoPE),
        Some("default") | None => {
            if let Some(prf) = rs.get("partial_rotary_factor").and_then(|v| v.as_f64()) {
                if prf > 0.0 && prf < 1.0 {
                    return Ok(RopeScaling::Proportional {
                        partial_rotary_factor: prf,
                    });
                }
            }
            Ok(RopeScaling::None)
        }
        Some(other) => Err(format!(
            "unsupported rope_scaling type '{other}' (supported: default, linear, llama3, proportional, nope)"
        )),
    }
}

/// Strictly validate a HuggingFace `model_type` (and optional `architectures` list) against
/// the architectures truly implemented in `twindragon-runtime`.
fn resolve_supported_hf_arch(root: &crate::json::Json, j: &crate::json::Json) -> Result<(ModelArch, String), String> {
    const SUPPORTED_HF_MODEL_TYPES: &str =
        "llama, mistral, mixtral, qwen2, qwen2_moe, qwen3, qwen3_moe, olmoe, gemma4, gemma4_text, gemma4_unified, beam";

    let root_mt = root.get("model_type").and_then(|v| v.as_str()).unwrap_or("");
    let inner_mt = j.get("model_type").and_then(|v| v.as_str()).unwrap_or(root_mt);

    let classify = |mt: &str| -> Option<ModelArch> {
        match mt {
            "llama" | "mistral" | "mixtral" | "qwen2" | "qwen2_moe" | "qwen3" | "qwen3_moe" | "olmoe" => {
                Some(ModelArch::Standard)
            }
            "gemma4" | "gemma4_text" => Some(ModelArch::Gemma4),
            "gemma4_unified" => Some(ModelArch::Gemma4Unified),
            "beam" => Some(ModelArch::Beam),
            _ => None,
        }
    };

    if !root_mt.is_empty() && classify(root_mt).is_none() {
        return Err(format!(
            "unsupported HuggingFace model architecture '{root_mt}' (supported: {SUPPORTED_HF_MODEL_TYPES})"
        ));
    }
    if !inner_mt.is_empty() && classify(inner_mt).is_none() {
        return Err(format!(
            "unsupported HuggingFace model architecture '{inner_mt}' (supported: {SUPPORTED_HF_MODEL_TYPES})"
        ));
    }

    // Also validate HuggingFace `architectures` array if present
    let arch_from_list = if let Some(arr) = root
        .get("architectures")
        .or_else(|| j.get("architectures"))
        .and_then(|v| v.as_arr())
    {
        let mut matched: Option<ModelArch> = None;
        for entry in arr {
            if let Some(name) = entry.as_str() {
                let a = match name {
                    "LlamaForCausalLM"
                    | "MistralForCausalLM"
                    | "MixtralForCausalLM"
                    | "Qwen2ForCausalLM"
                    | "Qwen2MoeForCausalLM"
                    | "Qwen3ForCausalLM"
                    | "Qwen3MoeForCausalLM"
                    | "OlmoeForCausalLM" => Some(ModelArch::Standard),
                    "Gemma4ForCausalLM" | "Gemma4ForConditionalGeneration" => Some(ModelArch::Gemma4),
                    "Gemma4UnifiedForCausalLM" => Some(ModelArch::Gemma4Unified),
                    "BeamForCausalLM" => Some(ModelArch::Beam),
                    _ => None,
                };
                if a.is_none() {
                    return Err(format!(
                        "unsupported HuggingFace architecture '{name}' (supported model_type: {SUPPORTED_HF_MODEL_TYPES})"
                    ));
                }
                if matched.is_none() {
                    matched = a;
                }
            }
        }
        matched
    } else {
        None
    };

    let arch = classify(inner_mt)
        .or_else(|| classify(root_mt))
        .or(arch_from_list)
        .ok_or_else(|| {
            format!(
                "missing required 'model_type' in config.json (supported: {SUPPORTED_HF_MODEL_TYPES})"
            )
        })?;
    Ok((arch, inner_mt.to_string()))
}

impl ModelConfig {
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        Self::from_json_str(&text)
    }

    pub fn from_json_str(text: &str) -> Result<Self, String> {
        let root = parse_json(text)?;
        let has_nested_text = root.get("text_config").and_then(|v| v.as_obj()).is_some();
        let j = if has_nested_text {
            root.get("text_config").unwrap()
        } else {
            &root
        };
        let (model_arch, inner_model_type_str) = resolve_supported_hf_arch(&root, j)?;
        let inner_model_type = inner_model_type_str.as_str();
        let is_gemma4 = matches!(model_arch, ModelArch::Gemma4 | ModelArch::Gemma4Unified);
        let is_beam = model_arch == ModelArch::Beam;

        let hidden_size = j.get("hidden_size").and_then(|v| v.as_usize()).ok_or("hidden_size")?;
        let num_experts = j
            .get("num_experts")
            .or_else(|| j.get("num_local_experts"))
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let num_experts_per_tok = j
            .get("num_experts_per_tok")
            .or_else(|| j.get("top_k_experts"))
            .or_else(|| j.get("top_k"))
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let moe_intermediate_size = j
            .get("moe_intermediate_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(0);
        let intermediate_size = j
            .get("intermediate_size")
            .and_then(|v| v.as_usize())
            .unwrap_or(moe_intermediate_size);
        let moe_intermediate_size = if moe_intermediate_size > 0 {
            moe_intermediate_size
        } else {
            intermediate_size
        };
        let norm_topk_prob = j
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            // Mixtral always renormalizes and has no such setting
            .unwrap_or_else(|| {
                is_gemma4 || is_beam || j.get("model_type").and_then(|v| v.as_str()) == Some("mixtral")
            });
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
        let vocab_size = j
            .get("vocab_size")
            .or_else(|| root.get("vocab_size"))
            .and_then(|v| v.as_usize())
            .ok_or("vocab_size")?;
        let max_position_embeddings = j
            .get("max_position_embeddings")
            .or_else(|| root.get("max_position_embeddings"))
            .or_else(|| j.get("n_positions"))
            .or_else(|| j.get("max_sequence_length"))
            .and_then(|v| v.as_usize())
            .unwrap_or(32768);
        let default_eps = if inner_model_type == "olmoe" { 1e-5 } else { 1e-6 };
        let rms_norm_eps = j.get("rms_norm_eps").and_then(|v| v.as_f64()).unwrap_or(default_eps) as f32;

        // Refuse unsupported normalization or attention settings that would otherwise be silently ignored
        if let Some(norm_name) = j
            .get("norm_type")
            .or_else(|| j.get("layer_norm_type"))
            .and_then(|v| v.as_str())
        {
            let lower = norm_name.to_ascii_lowercase();
            if lower != "rmsnorm" && lower != "rms_norm" && lower != "rms" {
                return Err(format!(
                    "unsupported normalization variant '{norm_name}' (only RMSNorm is supported)"
                ));
            }
        }
        if let Some(cap) = j
            .get("attn_logit_softcapping")
            .or_else(|| root.get("attn_logit_softcapping"))
            .and_then(|v| v.as_f64())
        {
            if cap > 0.0 {
                return Err(format!(
                    "unsupported config setting 'attn_logit_softcapping={cap}' (attention logit softcapping is not implemented)"
                ));
            }
        }
        if j.get("use_parallel_residual")
            .or_else(|| root.get("use_parallel_residual"))
            .and_then(|v| v.as_bool())
            == Some(true)
        {
            return Err("unsupported config setting 'use_parallel_residual=true'".to_string());
        }

        // Parse per-layer attention types (Gemma 4 / Beam 1.0 hybrid sliding + global layers).
        let layer_types: Vec<LayerAttnKind> = if let Some(arr) = j.get("layer_types").and_then(|v| v.as_arr()) {
            let mut out = Vec::with_capacity(arr.len());
            for v in arr {
                let s = v.as_str().ok_or("layer_types entry must be a string")?;
                match s {
                    "sliding_attention" | "sliding" | "local_attention" => {
                        out.push(LayerAttnKind::Sliding)
                    }
                    "full_attention" | "full" => out.push(LayerAttnKind::Full),
                    other => {
                        return Err(format!(
                            "unsupported layer_types entry '{other}' (supported: full_attention, sliding_attention)"
                        ))
                    }
                }
            }
            out
        } else if let Some(pat) = j.get("sliding_window_pattern").and_then(|v| v.as_usize()) {
            if pat > 1 {
                (0..num_hidden_layers)
                    .map(|l| {
                        if (l + 1) % pat == 0 {
                            LayerAttnKind::Full
                        } else {
                            LayerAttnKind::Sliding
                        }
                    })
                    .collect()
            } else {
                Vec::new()
            }
        } else if is_gemma4 || is_beam {
            // Default 5:1 sliding:global cadence (`{5, 11, 17, ...}`, plus final layer if Beam 52L).
            (0..num_hidden_layers)
                .map(|l| {
                    if (l + 1) % 6 == 0 || (is_beam && l + 1 == num_hidden_layers) {
                        LayerAttnKind::Full
                    } else {
                        LayerAttnKind::Sliding
                    }
                })
                .collect()
        } else {
            Vec::new()
        };

        let sliding_window = j.get("sliding_window").and_then(|v| v.as_usize());
        let global_head_dim = j.get("global_head_dim").and_then(|v| v.as_usize());
        let num_global_key_value_heads = j
            .get("num_global_key_value_heads")
            .and_then(|v| v.as_usize());
        let attention_k_eq_v = j
            .get("attention_k_eq_v")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // Parse RoPE parameters (flat or split `sliding_attention` / `full_attention` sub-objects).
        let rp = j.get("rope_parameters");
        let rp_sliding = rp.and_then(|v| v.get("sliding_attention"));
        let rp_full = rp.and_then(|v| v.get("full_attention"));

        let rope_theta = rp_sliding
            .and_then(|s| s.get("rope_theta"))
            .or_else(|| j.get("rope_local_base_freq"))
            .or_else(|| j.get("rope_theta"))
            .or_else(|| rp.and_then(|v| v.get("rope_theta")))
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0);

        let rope_scaling = if let Some(rs_sl) = rp_sliding {
            parse_rope_scaling_obj(rs_sl, true)?
        } else if let Some(rs_opt) = j.get("rope_scaling").or(rp) {
            parse_rope_scaling_obj(rs_opt, false)?
        } else {
            RopeScaling::None
        };

        let (global_rope_theta, global_rope_scaling) = if let Some(full_obj) = rp_full {
            if matches!(full_obj, crate::json::Json::Null) {
                (None, Some(RopeScaling::NoPE))
            } else {
                let g_theta = full_obj
                    .get("rope_theta")
                    .and_then(|v| v.as_f64())
                    .or_else(|| j.get("rope_theta").and_then(|v| v.as_f64()))
                    .unwrap_or(if is_gemma4 { 1_000_000.0 } else { rope_theta });
                let g_sc = parse_rope_scaling_obj(full_obj, true)?;
                (Some(g_theta), Some(g_sc))
            }
        } else if is_gemma4 {
            let g_theta = j
                .get("rope_theta")
                .and_then(|v| v.as_f64())
                .unwrap_or(1_000_000.0);
            let prf = j
                .get("partial_rotary_factor")
                .and_then(|v| v.as_f64())
                .unwrap_or(0.25);
            (
                Some(g_theta),
                Some(RopeScaling::Proportional {
                    partial_rotary_factor: prf,
                }),
            )
        } else if is_beam {
            (None, Some(RopeScaling::NoPE))
        } else {
            if let Some(prf) = j.get("partial_rotary_factor").and_then(|v| v.as_f64()) {
                if prf > 0.0 && prf < 1.0 && !matches!(rope_scaling, RopeScaling::Proportional { .. }) {
                    return Err(format!(
                        "unsupported config setting 'partial_rotary_factor={prf}' for standard architecture '{inner_model_type}'"
                    ));
                }
            }
            (None, None)
        };

        let hidden_act = match j
            .get("hidden_activation")
            .or_else(|| j.get("hidden_act"))
            .and_then(|v| v.as_str())
        {
            Some("silu") => HiddenAct::Silu,
            Some("gelu_pytorch_tanh") | Some("gelu_new") | Some("gelu_fast") | Some("gelu") => {
                HiddenAct::GeluPytorchTanh
            }
            None if is_gemma4 => HiddenAct::GeluPytorchTanh,
            None => HiddenAct::Silu,
            Some(other) => {
                return Err(format!(
                    "unsupported hidden_act '{other}' (supported: silu, gelu_pytorch_tanh, gelu_new, gelu_fast, gelu)"
                ))
            }
        };

        let final_logit_softcapping = j
            .get("final_logit_softcapping")
            .or_else(|| root.get("final_logit_softcapping"))
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let tie_word_embeddings = j
            .get("tie_word_embeddings")
            .or_else(|| root.get("tie_word_embeddings"))
            .and_then(|v| v.as_bool())
            .unwrap_or(is_gemma4);

        let has_parallel_dense_moe = j
            .get("enable_moe_block")
            .and_then(|v| v.as_bool())
            .unwrap_or(is_gemma4 && num_experts > 0 && intermediate_size > 0);

        let moe_first_layer = j
            .get("first_k_dense_replace")
            .or_else(|| j.get("moe_first_layer"))
            .and_then(|v| v.as_usize())
            .or_else(|| {
                j.get("mlp_only_layers")
                    .and_then(|v| v.as_arr())
                    .map(|arr| {
                        let mut k = 0usize;
                        while arr.iter().any(|x| x.as_usize() == Some(k)) {
                            k += 1;
                        }
                        k
                    })
            })
            .unwrap_or(if is_beam && num_experts > 0 { 3 } else { 0 });

        let scalable_softmax_base = if is_beam {
            let base = j
                .get("scalable_softmax_base")
                .or_else(|| j.get("ssmax_base"))
                .and_then(|v| v.as_f64())
                .unwrap_or(2048.0);
            let exp = j
                .get("scalable_softmax_exponent")
                .or_else(|| j.get("ssmax_exponent"))
                .and_then(|v| v.as_f64())
                .unwrap_or(0.1);
            Some((base, exp))
        } else {
            None
        };

        let has_attn_gate = j
            .get("has_attn_gate")
            .or_else(|| j.get("use_attention_gate"))
            .and_then(|v| v.as_bool())
            .unwrap_or(is_beam);

        let text_weight_prefix = if has_nested_text {
            "model.language_model.".to_string()
        } else {
            "model.".to_string()
        };

        Ok(Self {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            activation_qmax: None,
            rms_norm_eps,
            rope_theta,
            rope_scaling,
            tie_word_embeddings,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            norm_topk_prob,
            model_arch,
            hidden_act,
            layer_types,
            sliding_window,
            global_head_dim,
            num_global_key_value_heads,
            attention_k_eq_v,
            global_rope_theta,
            global_rope_scaling,
            final_logit_softcapping,
            has_parallel_dense_moe,
            moe_first_layer,
            scalable_softmax_base,
            has_attn_gate,
            text_weight_prefix,
        })
    }

    #[inline]
    pub fn is_moe(&self) -> bool {
        self.num_experts > 0 && self.num_experts_per_tok > 0
    }

    #[inline]
    pub fn layer_is_moe(&self, layer_idx: usize) -> bool {
        self.is_moe() && layer_idx >= self.moe_first_layer
    }

    #[inline]
    pub fn is_sliding_layer(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .copied()
            .map(|k| k == LayerAttnKind::Sliding)
            .unwrap_or(false)
    }

    #[inline]
    pub fn is_global_layer(&self, layer_idx: usize) -> bool {
        if self.layer_types.is_empty() {
            true
        } else {
            self.layer_types
                .get(layer_idx)
                .copied()
                .map(|k| k == LayerAttnKind::Full)
                .unwrap_or(true)
        }
    }

    /// Indices of all global (`Full`) attention layers.
    pub fn global_layer_indices(&self) -> Vec<usize> {
        (0..self.num_hidden_layers)
            .filter(|&l| self.is_global_layer(l))
            .collect()
    }

    #[inline]
    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        if self.is_global_layer(layer_idx) {
            self.global_head_dim.unwrap_or(self.head_dim)
        } else {
            self.head_dim
        }
    }

    #[inline]
    pub fn layer_num_kv_heads(&self, layer_idx: usize) -> usize {
        if self.is_global_layer(layer_idx) {
            self.num_global_key_value_heads.unwrap_or(self.num_key_value_heads)
        } else {
            self.num_key_value_heads
        }
    }

    #[inline]
    pub fn layer_q_dim(&self, layer_idx: usize) -> usize {
        self.num_attention_heads * self.layer_head_dim(layer_idx)
    }

    #[inline]
    pub fn layer_kv_dim(&self, layer_idx: usize) -> usize {
        self.layer_num_kv_heads(layer_idx) * self.layer_head_dim(layer_idx)
    }

    #[inline]
    pub fn max_head_dim(&self) -> usize {
        self.global_head_dim.unwrap_or(self.head_dim).max(self.head_dim)
    }

    #[inline]
    pub fn max_q_dim(&self) -> usize {
        self.num_attention_heads * self.max_head_dim()
    }

    #[inline]
    pub fn max_kv_dim(&self) -> usize {
        let g_kv = self.num_global_key_value_heads.unwrap_or(self.num_key_value_heads)
            * self.global_head_dim.unwrap_or(self.head_dim);
        self.kv_dim().max(g_kv)
    }

    #[inline]
    pub fn layer_uses_k_eq_v(&self, layer_idx: usize) -> bool {
        self.attention_k_eq_v && self.is_global_layer(layer_idx)
    }

    #[inline]
    pub fn layer_uses_nope(&self, layer_idx: usize) -> bool {
        if self.is_global_layer(layer_idx) {
            matches!(self.global_rope_scaling, Some(RopeScaling::NoPE))
                || matches!(self.rope_scaling, RopeScaling::NoPE)
        } else {
            matches!(self.rope_scaling, RopeScaling::NoPE)
        }
    }

    #[inline]
    pub fn has_distinct_global_rope(&self) -> bool {
        self.global_rope_theta.is_some()
            || self.global_rope_scaling.is_some()
            || self.global_head_dim.map_or(false, |ghd| ghd != self.head_dim)
    }

    #[inline]
    pub fn expert_inter(&self) -> usize {
        if self.moe_intermediate_size > 0 {
            self.moe_intermediate_size
        } else {
            self.intermediate_size
        }
    }

    pub fn q_dim(&self) -> usize {
        self.num_attention_heads * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.num_key_value_heads * self.head_dim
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
    HTwist0Mul {
        mat: HTwistGroupedMatrix,
        qmax: i32, // 127 (A8) or 31 (A6 1p)
    },
    HTwistDot {
        mat: HTwistGroupedDotMatrix,
        qmax: i32, // 127 (A8) or 63 (A7 x-side twist!)
    },
    /// Zero-bloat `2+2`-bit nested `H4 ⊃ H2` SoA matrix (`4.375 bpw`) for dynamic-rate CPU inference.
    HTwistNestedSoa {
        mat: Box<HTwistNestedSoaMatrix>,
        qmax: i32,
    },
}

impl LinearWeight {
    pub fn rows(&self) -> usize {
        match self {
            LinearWeight::Bf16 { rows, .. } => *rows,
            LinearWeight::Q4K(m) => m.rows,
            LinearWeight::Q6K(m) => m.rows,
            LinearWeight::HTwist0Mul { mat, .. } => mat.mat.rows,
            LinearWeight::HTwistDot { mat, .. } => mat.mat.rows,
            LinearWeight::HTwistNestedSoa { mat, .. } => mat.rows,
        }
    }

    pub fn cols(&self) -> usize {
        match self {
            LinearWeight::Bf16 { cols, .. } => *cols,
            LinearWeight::Q4K(m) => m.cols,
            LinearWeight::Q6K(m) => m.cols,
            LinearWeight::HTwist0Mul { mat, .. } => mat.mat.chunks * 4,
            LinearWeight::HTwistDot { mat, .. } => mat.mat.chunks * 4,
            LinearWeight::HTwistNestedSoa { mat, .. } => mat.cols,
        }
    }

    pub fn packed_bytes(&self) -> usize {
        match self {
            LinearWeight::Bf16 { data, .. } => data.len() * 2,
            LinearWeight::Q4K(m) => m.byte_size(),
            LinearWeight::Q6K(m) => m.byte_size(),
            LinearWeight::HTwist0Mul { mat, .. } => mat.packed_bytes,
            LinearWeight::HTwistDot { mat, .. } => mat.packed_bytes,
            LinearWeight::HTwistNestedSoa { mat, .. } => mat.total_bytes(),
        }
    }

    pub fn num_weights(&self) -> usize {
        self.rows() * self.cols()
    }

    #[inline]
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
            LinearWeight::HTwist0Mul { mat, qmax } => {
                matvec_htwist_grouped_par(mat, x, out, *qmax, num_threads);
            }
            LinearWeight::HTwistDot { mat, qmax } => {
                matvec_htwist_dot_grouped_par(mat, x, out, *qmax, num_threads);
            }
            LinearWeight::HTwistNestedSoa { mat, qmax } => {
                mat.matvec_at_rate(4, x, *qmax, out, num_threads);
            }
        }
    }

    /// Execute matrix-vector product using associative `int64` power-of-two shift-scale
    /// accumulation (`HTwistDot`), bit-identical across CPU, Metal, and CUDA.
    #[inline]
    pub fn matvec_pow2_i64(&self, x: &[f32], out: &mut [f32], num_threads: usize) {
        match self {
            LinearWeight::HTwistDot { mat, qmax } => {
                matvec_htwist_dot_grouped_pow2_i64_par(mat, x, out, *qmax, num_threads);
            }
            _ => self.matvec(x, out, num_threads),
        }
    }

    #[inline]
    pub fn matmat(&self, x_batch: &[&[f32]], out_batch: &mut [&mut [f32]], num_threads: usize) {
        if x_batch.len() > 1 {
            match self {
                LinearWeight::HTwistDot { mat, qmax } => {
                    if (batched_gemm_available() && x_batch.len() >= 8 && num_threads > 1)
                        || mat.group_chunks == 32
                        || mat.group_chunks == 16
                        || mat.group_chunks == 8
                    {
                        matmat_htwist_dot_grouped_par(mat, x_batch, out_batch, *qmax, num_threads);
                        return;
                    }
                }
                LinearWeight::Bf16 { rows, cols, data }
                    if batched_gemm_available() && x_batch.len() >= 4 && num_threads > 1 =>
                {
                    matmat_bf16_amx_par(data, *rows, *cols, x_batch, out_batch, num_threads);
                    return;
                }
                _ => {}
            }
        }
        for i in 0..x_batch.len() {
            self.matvec(x_batch[i], out_batch[i], num_threads);
        }
    }

    #[inline]
    pub fn supports_batched_prefill(&self) -> bool {
        match self {
            LinearWeight::HTwistDot { mat, .. } => {
                batched_gemm_available()
                    || mat.group_chunks == 32
                    || mat.group_chunks == 16
                    || mat.group_chunks == 8
            }
            LinearWeight::Bf16 { .. } => batched_gemm_available(),
            _ => false,
        }
    }

    #[inline]
    pub fn decode_row_f32(&self, row: usize, out: &mut [f32]) -> bool {
        match self {
            LinearWeight::Bf16 { rows, cols, data } => {
                let r = row.min(*rows - 1);
                let base = r * *cols;
                for i in 0..*cols {
                    out[i] = bf16_to_f32(data[base + i]);
                }
                true
            }
            LinearWeight::HTwistDot { mat, .. } => {
                mat.decode_row_f32(row, out);
                true
            }
            _ => false,
        }
    }
}

/// Quantization profile for converting BF16 layers or generating synthetic runtime benchmarks.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum QuantProfile {
    Bf16,
    Q4KM,
    H4DotA7,
    H4DotA8,
    H4DotM,
    H45DotM,
    H45DotMPlus,
    H5Dot,
    /// Dense H3-Twist G128 (`3.38 bpw` body, H5 lm_head).
    H3Dot,
    /// Dense H3-Twist G32 (`3.75 bpw` body, H5 lm_head).
    H3DotG32,
    /// Dense mixed H2/H3-Twist (`~2.75 bpw` body: H3 on sensitive down/o, H2 on rest; H5 lm_head).
    H23Dot,
    /// Dense H2-Twist G128 (`2.38 bpw` body, H5 lm_head).
    H2Dot,
    /// Dense H2-Twist G32 (`2.75 bpw` body, H5 lm_head).
    H2DotG32,
    /// MoE mixed precision: Attention/Shared/Head at H5-Twist (5.38b), routed experts at H4-Twist (4.38b).
    MoeH4,
    /// MoE mixed precision: Attention/Shared/Head at H5-Twist, expert gate/up at H3-Twist (3.38b), down at H4-Twist (4.38b).
    MoeH34,
    /// MoE mixed precision: Attention/Shared/Head at H5-Twist, routed experts at H3-Twist G128 (3.38b).
    MoeH3,
    /// MoE mixed precision: Attention/Shared/Head at H5-Twist, routed experts at H3-Twist G32 (3.75b).
    MoeH3G32,
    /// MoE mixed precision: Attention/Shared/Head at H5-Twist, expert gate/up at H2-Twist (2.38b), down at H3-Twist (3.38b).
    MoeH23,
    /// MoE mixed precision: Attention/Shared/Head at H5-Twist, all routed experts at H2-Twist G128 (2.38b).
    MoeH2,
    /// MoE mixed precision: Attention/Shared/Head at H5-Twist, expert gate/up at H1-Twist (1.38b), down at H2-Twist (2.38b).
    MoeH12,
    /// MoE mixed precision: Attention/Shared/Head at H5-Twist, all routed experts at H1-Twist G128 (1.38b).
    MoeH1,
    /// Opt-in MoE speed profile: Attention/Shared/Head at H4-Twist (4.38b), expert gate/up at H3-Twist (3.38b), down at H4-Twist (4.38b).
    MoeH34A4,
    /// Opt-in MoE ultra-fast profile: Attention/Shared/Head at H4-Twist (4.38b), expert gate/up at H2-Twist (2.38b), down at H3-Twist (3.38b).
    MoeH23A4,
    H4ZeroMulA6,
    H4ZeroMulA8,
    H3ZeroMulA6,
    H2ZeroMulA6,
    /// Joint Multi-Rate Nested `H4 ⊃ H2` (4.38b) on MLP with offline SwiGLU neuron-importance sorting
    /// for adaptive CPU inference (`--nested-cpu swiglu|h2|full-h4`).
    H4Nested,
    /// MoE Joint Multi-Rate Nested: Attention/Shared/Head at H5-Twist (5.38b), routed experts at
    /// Joint Nested `H4 ⊃ H2` (4.38b) with offline SwiGLU neuron-importance sorting (`--nested-cpu prob65|stacked`).
    MoeH4Nested,
    /// Dense H1-Twist G128 (`1.375 bpw` body, H5 lm_head).
    H1Dot,
    /// Dense Twindragon-24 (`1.625 bpw` body, H5 lm_head).
    Td24,
    /// Dense Twindragon-600 (`2.125 bpw` body, H5 lm_head).
    Td600,
    /// MoE Twindragon-24 (Attention/Shared/Head at H5-Twist, routed experts at `1.625 bpw`).
    MoeTd24,
    /// MoE Twindragon-600 (Attention/Shared/Head at H5-Twist, routed experts at `2.125 bpw`).
    MoeTd600,
    /// Dense Feldspar `Td-C2g-O15` (`2.625 bpw` body, `80 B/256w`, E8-glued Oct1.5 T=2, H5 lm_head).
    C2gO15Dot,
    /// Dense Feldspar `Td-C3g-O15` (`3.125 bpw` body, `96 B/256w`, E8-glued Oct1.5 T=3, H5 lm_head).
    C3gO15Dot,
    /// MoE Feldspar `Td-C2g-O15` (Attention/Shared/Head at H5-Twist, routed experts at `Td-C2g-O15` `2.625 bpw`).
    MoeC2gO15,
    /// MoE Feldspar `Td-C3g-O15` (Attention/Shared/Head at H5-Twist, routed experts at `Td-C3g-O15` `3.125 bpw`).
    MoeC3gO15,
}

impl QuantProfile {
    /// Parse a profile name. `twindragon.cpp` accepts the same names: `moe-h34`, `td-moe-h34` and
    /// `TD_MOE_H34` are one profile.
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        let norm = s.to_ascii_lowercase().replace('_', "-");
        let norm = match norm.strip_prefix("td-") {
            Some("24") => "td24",
            Some("600") => "td600",
            Some(rest) => rest,
            None => norm.as_str(),
        };
        match norm {
            "bf16" => Ok(Self::Bf16),
            "q4km" | "q4-k-m" => Ok(Self::Q4KM),
            "h4" | "h4-dot" | "h4-dot-a7" => Ok(Self::H4DotA7),
            "h4-dot-a8" => Ok(Self::H4DotA8),
            "h4-dot-m" | "h4m" => Ok(Self::H4DotM),
            "h45" | "h45-dot" | "h45m" => Ok(Self::H45DotM),
            "h45p" | "h45p-dot" | "h45m+" => Ok(Self::H45DotMPlus),
            "h5-dot" | "h5" => Ok(Self::H5Dot),
            "h3" | "h3-dot" => Ok(Self::H3Dot),
            "h3-dot-g32" => Ok(Self::H3DotG32),
            "h23" | "h23-dot" => Ok(Self::H23Dot),
            "h2" | "h2-dot" => Ok(Self::H2Dot),
            "h2-dot-g32" => Ok(Self::H2DotG32),
            "h4-nested" => Ok(Self::H4Nested),
            "moe-h4" => Ok(Self::MoeH4),
            "moe-h4-nested" => Ok(Self::MoeH4Nested),
            "moe-h34" => Ok(Self::MoeH34),
            "moe-h3" => Ok(Self::MoeH3),
            "moe-h3-g32" => Ok(Self::MoeH3G32),
            "moe-h23" => Ok(Self::MoeH23),
            "moe-h2" => Ok(Self::MoeH2),
            "moe-h12" => Ok(Self::MoeH12),
            "moe-h1" => Ok(Self::MoeH1),
            "moe-h34-a4" => Ok(Self::MoeH34A4),
            "moe-h23-a4" => Ok(Self::MoeH23A4),
            "h4-0mul" | "h4-0mul-a6" => Ok(Self::H4ZeroMulA6),
            "h4-0mul-a8" => Ok(Self::H4ZeroMulA8),
            "h3-0mul" | "h3-0mul-a6" => Ok(Self::H3ZeroMulA6),
            "h2-0mul" | "h2-0mul-a6" => Ok(Self::H2ZeroMulA6),
            "h1" | "h1-dot" => Ok(Self::H1Dot),
            "td24" | "f24" => Ok(Self::Td24),
            "td600" | "f600" => Ok(Self::Td600),
            "moe-td24" | "moe-f24" => Ok(Self::MoeTd24),
            "moe-td600" | "moe-f600" => Ok(Self::MoeTd600),
            "c2g-o15" => Ok(Self::C2gO15Dot),
            "c3g-o15" => Ok(Self::C3gO15Dot),
            "moe-c2g-o15" => Ok(Self::MoeC2gO15),
            "moe-c3g-o15" => Ok(Self::MoeC3gO15),
            other => Err(format!(
                "unknown profile '{other}' (expected: bf16, q4km, h4-dot, h4-dot-a8, h4-dot-m, h45-dot, h45p-dot, h5-dot, h4-nested, h3-dot, h23-dot, h2-dot, h1-dot, td24, td600, moe-td24, moe-td600, moe-h2, moe-h12, moe-h1, c2g-o15, c3g-o15, moe-c2g-o15, moe-c3g-o15, moe-h4, moe-h4-nested, moe-h34, moe-h3, moe-h3-g32, moe-h23, moe-h34-a4, moe-h23-a4, h4-0mul, h4-0mul-a8, h3-0mul, h2-0mul)"
            )),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Bf16 => "BF16 Reference",
            Self::Q4KM => "llama.cpp Q4_K_M",
            Self::H4DotA7 => "Twindragon H4-Twist (sdot, A7)",
            Self::H4DotA8 => "Twindragon H4-Twist (sdot, A8)",
            Self::H4DotM => "Twindragon H4-Twist-M (G32/G128)",
            Self::H45DotM => "Twindragon H4/H5-Twist-M (sdot)",
            Self::H45DotMPlus => "Twindragon H4/H5-Twist-M+ (sdot)",
            Self::H5Dot => "Twindragon H5-Twist (sdot, 5.38b)",
            Self::H3Dot => "Twindragon H3-Twist (sdot, G128)",
            Self::H3DotG32 => "Twindragon H3-Twist (sdot, G32)",
            Self::H23Dot => "Twindragon H2/H3-Twist (sdot, mixed)",
            Self::H2Dot => "Twindragon H2-Twist (sdot, G128)",
            Self::H2DotG32 => "Twindragon H2-Twist (sdot, G32)",
            Self::H4Nested => "Twindragon H4-Nested (H4⊃H2, 4.38b)",
            Self::MoeH4 => "Twindragon MoE H4/H5-Twist",
            Self::MoeH4Nested => "Twindragon MoE H4-Nested (H4⊃H2)",
            Self::MoeH34 => "Twindragon MoE H3/H4-Twist",
            Self::MoeH3 => "Twindragon MoE H3-Twist (G128)",
            Self::MoeH3G32 => "Twindragon MoE H3-Twist (G32)",
            Self::MoeH23 => "Twindragon MoE H2/H3-Twist",
            Self::MoeH2 => "Twindragon MoE H2-Twist (G128)",
            Self::MoeH12 => "Twindragon MoE H1/H2-Twist (G128)",
            Self::MoeH1 => "Twindragon MoE H1-Twist (G128)",
            Self::MoeH34A4 => "Twindragon MoE H3/H4-Twist (H4 attn)",
            Self::MoeH23A4 => "Twindragon MoE H2/H3-Twist (H4 attn)",
            Self::H4ZeroMulA6 => "Twindragon H4-Twist (0-mul, A6)",
            Self::H4ZeroMulA8 => "Twindragon H4-Twist (0-mul, A8)",
            Self::H3ZeroMulA6 => "Twindragon H3-Twist (0-mul, A6)",
            Self::H2ZeroMulA6 => "Twindragon H2-Twist (0-mul, A6)",
            Self::H1Dot => "Twindragon H1-Twist (sdot, G128)",
            Self::Td24 => "Twindragon-24 (1.625b)",
            Self::Td600 => "Twindragon-600 (2.125b)",
            Self::MoeTd24 => "Twindragon MoE Twindragon-24 (1.625b experts)",
            Self::MoeTd600 => "Twindragon MoE Twindragon-600 (2.125b experts)",
            Self::C2gO15Dot => "Twindragon Td-C2g-O15 (Oct1.5, 2.625b)",
            Self::C3gO15Dot => "Twindragon Td-C3g-O15 (Oct1.5, 3.125b)",
            Self::MoeC2gO15 => "Twindragon MoE Td-C2g-O15 (2.625b experts)",
            Self::MoeC3gO15 => "Twindragon MoE Td-C3g-O15 (3.125b experts)",
        }
    }
}

/// Dynamic nested bit-plane CPU execution policy for `H4 ⊃ H2` (`HTwistNestedSoa`) weights.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum NestedCpuMode {
    /// Disabled (standard AoS `HTwistDot` execution).
    Off,
    /// Zero-bloat `2+2`-bit SoA at full `H4` (bit-exact parity with standard `H4-Twist`).
    FullH4,
    /// Fast `H2`-only execution on MLP / MoE experts (reads ONLY `s0_q2`, `2.375 bpw`).
    FastH2,
    /// Play 1 (MoE): Router probability-gated `H4`/`H2` — top experts covering `cum_p < cum_thresh`
    /// run at `H4`, remaining tail experts run at `H2`.
    ProbGatedMoe { cum_thresh: f32 },
    /// Play 2 (Dense & MoE): Fused SwiGLU neuron-adaptive `H4`/`H2`/skip with block-adaptive
    /// `vdotq_s32` `W_down`.
    SwiGluDynamic(NestedSwiGluConfig),
    /// Play 1+2 Stacked (MoE): Router prob-gated experts + SwiGLU neuron-adaptive `H4`/`H2`/skip
    /// (`~2.0 bpw` active bandwidth while beating standalone `H3` PPL!).
    Stacked {
        cum_thresh: f32,
        swiglu: NestedSwiGluConfig,
    },
}

impl NestedCpuMode {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Self::Off),
            "full-h4" | "h4" => Ok(Self::FullH4),
            "h2" | "fast-h2" => Ok(Self::FastH2),
            "prob65" | "prob-65" => Ok(Self::ProbGatedMoe { cum_thresh: 0.65 }),
            "prob50" | "prob-50" => Ok(Self::ProbGatedMoe { cum_thresh: 0.50 }),
            "swiglu" | "dynamic" => Ok(Self::SwiGluDynamic(NestedSwiGluConfig::BALANCED)),
            "stacked" | "play12" => Ok(Self::Stacked {
                cum_thresh: 0.65,
                swiglu: NestedSwiGluConfig::BALANCED,
            }),
            other => Err(format!(
                "unknown --nested-cpu mode '{other}' (expected: off, full-h4, h2, prob65, prob50, swiglu, stacked)"
            )),
        }
    }

    pub fn label(&self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::FullH4 => "full-h4 (2+2 SoA)",
            Self::FastH2 => "h2 (s0_q2 only, 2.38b)",
            Self::ProbGatedMoe { cum_thresh } if *cum_thresh <= 0.55 => "prob50 (MoE H4/H2)",
            Self::ProbGatedMoe { .. } => "prob65 (MoE H4/H2)",
            Self::SwiGluDynamic(_) => "swiglu (neuron H4/H2/skip)",
            Self::Stacked { .. } => "stacked (MoE prob65 + SwiGLU H4/H2/skip)",
        }
    }
}

/// KV-Cache storage precision (`F32`, `F16` 2× smaller, `I8` 4× smaller per-head symmetric).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum KvPrecision {
    F32,
    F16,
    I8,
}

impl KvPrecision {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s {
            "f32" => Ok(Self::F32),
            "f16" => Ok(Self::F16),
            "i8" | "int8" => Ok(Self::I8),
            other => Err(format!("unknown kv precision '{other}' (expected: f32, f16, i8)")),
        }
    }
}

enum KvLayerStorage {
    F32 {
        k: Vec<f32>,
        v: Vec<f32>,
    },
    F16 {
        k: Vec<u16>,
        v: Vec<u16>,
    },
    I8 {
        k: Vec<i8>,
        v: Vec<i8>,
        k_scales: Vec<f32>, // [max_seq * n_kv_heads]
        v_scales: Vec<f32>, // [max_seq * n_kv_heads]
    },
}

/// Quantize contiguous FP16 K/V `[count, n_kv_heads * head_dim]` to per-head symmetric `I8` + `f32` scales.
pub fn quantize_f16_kv_to_i8(
    k_f16: &[u16],
    v_f16: &[u16],
    count: usize,
    n_kv_heads: usize,
    head_dim: usize,
    k_i8: &mut [i8],
    v_i8: &mut [i8],
    k_scales: &mut [f32],
    v_scales: &mut [f32],
) {
    let kv_dim = n_kv_heads * head_dim;
    for t in 0..count {
        let base = t * kv_dim;
        for h in 0..n_kv_heads {
            let hs = base + h * head_dim;
            let mut amax_k = 0.0f32;
            let mut amax_v = 0.0f32;
            for j in 0..head_dim {
                amax_k = amax_k.max(f16_to_f32(k_f16[hs + j]).abs());
                amax_v = amax_v.max(f16_to_f32(v_f16[hs + j]).abs());
            }
            let sk = if amax_k > 0.0 { amax_k / 127.0 } else { 0.0 };
            let sv = if amax_v > 0.0 { amax_v / 127.0 } else { 0.0 };
            let inv_k = if sk > 0.0 { 1.0 / sk } else { 0.0 };
            let inv_v = if sv > 0.0 { 1.0 / sv } else { 0.0 };
            k_scales[t * n_kv_heads + h] = sk;
            v_scales[t * n_kv_heads + h] = sv;
            for j in 0..head_dim {
                k_i8[hs + j] = (f16_to_f32(k_f16[hs + j]) * inv_k).round().clamp(-127.0, 127.0) as i8;
                v_i8[hs + j] = (f16_to_f32(v_f16[hs + j]) * inv_v).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
}

/// Dequantize per-head symmetric `I8` K/V + `f32` scales into contiguous FP16 `[count, n_kv_heads * head_dim]`.
pub fn dequantize_i8_kv_to_f16(
    k_i8: &[i8],
    v_i8: &[i8],
    k_scales: &[f32],
    v_scales: &[f32],
    count: usize,
    n_kv_heads: usize,
    head_dim: usize,
    k_f16: &mut [u16],
    v_f16: &mut [u16],
) {
    let kv_dim = n_kv_heads * head_dim;
    for t in 0..count {
        let base = t * kv_dim;
        for h in 0..n_kv_heads {
            let hs = base + h * head_dim;
            let sk = k_scales[t * n_kv_heads + h];
            let sv = v_scales[t * n_kv_heads + h];
            for j in 0..head_dim {
                k_f16[hs + j] = f32_to_f16((k_i8[hs + j] as f32) * sk);
                v_f16[hs + j] = f32_to_f16((v_i8[hs + j] as f32) * sv);
            }
        }
    }
}

/// Multi-precision KV cache across all layers supporting instant `reset()` and `truncate(pos)`.
/// Supports hybrid per-layer `n_kv_heads` / `head_dim` (e.g., Gemma 4 sliding `hd=256, n_kv=8`
/// vs global `hd=512, n_kv=2` or `1`).
pub struct KvCache {
    pub precision: KvPrecision,
    pub max_seq: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub layer_n_kv_heads: Vec<usize>,
    pub layer_head_dim: Vec<usize>,
    pub current_len: usize,
    layers: Vec<KvLayerStorage>,
}

impl KvCache {
    pub fn new(cfg: &ModelConfig, max_seq: usize, precision: KvPrecision) -> Self {
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_n_kv_heads = Vec::with_capacity(cfg.num_hidden_layers);
        let mut layer_head_dim = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let n_kv = cfg.layer_num_kv_heads(l);
            let hd = cfg.layer_head_dim(l);
            let kv_dim = n_kv * hd;
            layer_n_kv_heads.push(n_kv);
            layer_head_dim.push(hd);
            layers.push(match precision {
                KvPrecision::F32 => KvLayerStorage::F32 {
                    k: vec![0.0f32; max_seq * kv_dim],
                    v: vec![0.0f32; max_seq * kv_dim],
                },
                KvPrecision::F16 => KvLayerStorage::F16 {
                    k: vec![0u16; max_seq * kv_dim],
                    v: vec![0u16; max_seq * kv_dim],
                },
                KvPrecision::I8 => KvLayerStorage::I8 {
                    k: vec![0i8; max_seq * kv_dim],
                    v: vec![0i8; max_seq * kv_dim],
                    k_scales: vec![0.0f32; max_seq * n_kv],
                    v_scales: vec![0.0f32; max_seq * n_kv],
                },
            });
        }
        Self {
            precision,
            max_seq,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.head_dim,
            layer_n_kv_heads,
            layer_head_dim,
            current_len: 0,
            layers,
        }
    }

    #[inline]
    fn layer_geom(&self, layer_idx: usize) -> (usize, usize) {
        (self.layer_n_kv_heads[layer_idx], self.layer_head_dim[layer_idx])
    }

    pub fn reset(&mut self) {
        self.current_len = 0;
    }

    pub fn truncate(&mut self, new_len: usize) {
        self.current_len = self.current_len.min(new_len);
    }

    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Export `[start_pos .. start_pos + count)` of `layer_idx` in compact `I8` wire layout:
    /// `(k_i8, v_i8, k_scales_f32, v_scales_f32)`. Works regardless of local `KvPrecision`.
    pub fn export_layer_i8(
        &self,
        layer_idx: usize,
        start_pos: usize,
        count: usize,
    ) -> (Vec<i8>, Vec<i8>, Vec<f32>, Vec<f32>) {
        assert!(start_pos + count <= self.max_seq, "KV export out of bounds");
        let (n_kv, hd) = self.layer_geom(layer_idx);
        let kv_dim = n_kv * hd;
        let mut k_out = vec![0i8; count * kv_dim];
        let mut v_out = vec![0i8; count * kv_dim];
        let mut ks_out = vec![0.0f32; count * n_kv];
        let mut vs_out = vec![0.0f32; count * n_kv];
        match &self.layers[layer_idx] {
            KvLayerStorage::I8 { k, v, k_scales, v_scales } => {
                let off = start_pos * kv_dim;
                let soff = start_pos * n_kv;
                k_out.copy_from_slice(&k[off..off + count * kv_dim]);
                v_out.copy_from_slice(&v[off..off + count * kv_dim]);
                ks_out.copy_from_slice(&k_scales[soff..soff + count * n_kv]);
                vs_out.copy_from_slice(&v_scales[soff..soff + count * n_kv]);
            }
            KvLayerStorage::F16 { k, v } => {
                let off = start_pos * kv_dim;
                quantize_f16_kv_to_i8(
                    &k[off..off + count * kv_dim],
                    &v[off..off + count * kv_dim],
                    count,
                    n_kv,
                    hd,
                    &mut k_out,
                    &mut v_out,
                    &mut ks_out,
                    &mut vs_out,
                );
            }
            KvLayerStorage::F32 { k, v } => {
                for t in 0..count {
                    let src_off = (start_pos + t) * kv_dim;
                    let dst_off = t * kv_dim;
                    for h in 0..n_kv {
                        let hs = h * hd;
                        let mut amax_k = 0.0f32;
                        let mut amax_v = 0.0f32;
                        for j in 0..hd {
                            amax_k = amax_k.max(k[src_off + hs + j].abs());
                            amax_v = amax_v.max(v[src_off + hs + j].abs());
                        }
                        let sk = if amax_k > 0.0 { amax_k / 127.0 } else { 0.0 };
                        let sv = if amax_v > 0.0 { amax_v / 127.0 } else { 0.0 };
                        let inv_k = if sk > 0.0 { 1.0 / sk } else { 0.0 };
                        let inv_v = if sv > 0.0 { 1.0 / sv } else { 0.0 };
                        ks_out[t * n_kv + h] = sk;
                        vs_out[t * n_kv + h] = sv;
                        for j in 0..hd {
                            k_out[dst_off + hs + j] = (k[src_off + hs + j] * inv_k).round().clamp(-127.0, 127.0) as i8;
                            v_out[dst_off + hs + j] = (v[src_off + hs + j] * inv_v).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
            }
        }
        (k_out, v_out, ks_out, vs_out)
    }

    /// Import `[start_pos .. start_pos + count)` of `layer_idx` from compact `I8` wire layout.
    pub fn import_layer_i8(
        &mut self,
        layer_idx: usize,
        start_pos: usize,
        count: usize,
        k_in: &[i8],
        v_in: &[i8],
        ks_in: &[f32],
        vs_in: &[f32],
    ) {
        assert!(start_pos + count <= self.max_seq, "KV import out of bounds");
        let (n_kv, hd) = self.layer_geom(layer_idx);
        let kv_dim = n_kv * hd;
        assert_eq!(k_in.len(), count * kv_dim);
        assert_eq!(v_in.len(), count * kv_dim);
        assert_eq!(ks_in.len(), count * n_kv);
        assert_eq!(vs_in.len(), count * n_kv);
        match &mut self.layers[layer_idx] {
            KvLayerStorage::I8 { k, v, k_scales, v_scales } => {
                let off = start_pos * kv_dim;
                let soff = start_pos * n_kv;
                k[off..off + count * kv_dim].copy_from_slice(k_in);
                v[off..off + count * kv_dim].copy_from_slice(v_in);
                k_scales[soff..soff + count * n_kv].copy_from_slice(ks_in);
                v_scales[soff..soff + count * n_kv].copy_from_slice(vs_in);
            }
            KvLayerStorage::F16 { k, v } => {
                let off = start_pos * kv_dim;
                dequantize_i8_kv_to_f16(
                    k_in,
                    v_in,
                    ks_in,
                    vs_in,
                    count,
                    n_kv,
                    hd,
                    &mut k[off..off + count * kv_dim],
                    &mut v[off..off + count * kv_dim],
                );
            }
            KvLayerStorage::F32 { k, v } => {
                for t in 0..count {
                    let dst_off = (start_pos + t) * kv_dim;
                    let src_off = t * kv_dim;
                    for h in 0..n_kv {
                        let hs = h * hd;
                        let sk = ks_in[t * n_kv + h];
                        let sv = vs_in[t * n_kv + h];
                        for j in 0..hd {
                            k[dst_off + hs + j] = (k_in[src_off + hs + j] as f32) * sk;
                            v[dst_off + hs + j] = (v_in[src_off + hs + j] as f32) * sv;
                        }
                    }
                }
            }
        }
        if start_pos + count > self.current_len {
            self.current_len = start_pos + count;
        }
    }

    pub fn byte_size(&self) -> usize {
        self.layers
            .iter()
            .map(|l| match l {
                KvLayerStorage::F32 { k, v } => (k.len() + v.len()) * 4,
                KvLayerStorage::F16 { k, v } => (k.len() + v.len()) * 2,
                KvLayerStorage::I8 { k, v, k_scales, v_scales } => {
                    k.len() + v.len() + (k_scales.len() + v_scales.len()) * 4
                }
            })
            .sum()
    }

    pub fn estimated_byte_size(cfg: &ModelConfig, max_seq: usize, precision: KvPrecision) -> usize {
        let mut total = 0usize;
        for l in 0..cfg.num_hidden_layers {
            let n_kv = cfg.layer_num_kv_heads(l);
            let hd = cfg.layer_head_dim(l);
            let kv_dim = n_kv * hd;
            let layer_bytes = match precision {
                KvPrecision::F32 => max_seq.saturating_mul(kv_dim).saturating_mul(8),
                KvPrecision::F16 => max_seq.saturating_mul(kv_dim).saturating_mul(4),
                KvPrecision::I8 => max_seq
                    .saturating_mul(kv_dim)
                    .saturating_mul(2)
                    .saturating_add(max_seq.saturating_mul(n_kv).saturating_mul(8)),
            };
            total = total.saturating_add(layer_bytes);
        }
        total
    }

    #[inline]
    pub fn write(&mut self, layer_idx: usize, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        assert!(pos < self.max_seq, "KV cache overflow: pos={pos} >= max_seq={}", self.max_seq);
        let (n_kv, hd) = self.layer_geom(layer_idx);
        let kv_dim = n_kv * hd;
        let off = pos * kv_dim;
        let k_src = &k_vec[..kv_dim];
        let v_src = &v_vec[..kv_dim];
        match &mut self.layers[layer_idx] {
            KvLayerStorage::F32 { k, v } => {
                k[off..off + kv_dim].copy_from_slice(k_src);
                v[off..off + kv_dim].copy_from_slice(v_src);
            }
            KvLayerStorage::F16 { k, v } => {
                let kd = &mut k[off..off + kv_dim];
                let vd = &mut v[off..off + kv_dim];
                for i in 0..kv_dim {
                    kd[i] = f32_to_f16(k_src[i]);
                    vd[i] = f32_to_f16(v_src[i]);
                }
            }
            KvLayerStorage::I8 { k, v, k_scales, v_scales } => {
                #[cfg(target_arch = "aarch64")]
                if (hd & 15) == 0 {
                    unsafe {
                        quantize_kv_head_i8_neon(
                            k_src.as_ptr(),
                            n_kv,
                            hd,
                            k.as_mut_ptr().add(off),
                            k_scales.as_mut_ptr().add(pos * n_kv),
                        );
                        quantize_kv_head_i8_neon(
                            v_src.as_ptr(),
                            n_kv,
                            hd,
                            v.as_mut_ptr().add(off),
                            v_scales.as_mut_ptr().add(pos * n_kv),
                        );
                    }
                    if pos + 1 > self.current_len {
                        self.current_len = pos + 1;
                    }
                    return;
                }
                #[cfg(target_arch = "x86_64")]
                if (hd & 15) == 0 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                    unsafe {
                        quantize_kv_head_i8_avx512(
                            k_src.as_ptr(),
                            n_kv,
                            hd,
                            k.as_mut_ptr().add(off),
                            k_scales.as_mut_ptr().add(pos * n_kv),
                        );
                        quantize_kv_head_i8_avx512(
                            v_src.as_ptr(),
                            n_kv,
                            hd,
                            v.as_mut_ptr().add(off),
                            v_scales.as_mut_ptr().add(pos * n_kv),
                        );
                    }
                    if pos + 1 > self.current_len {
                        self.current_len = pos + 1;
                    }
                    return;
                }
                for h in 0..n_kv {
                    let hs = h * hd;
                    let ks = &k_src[hs..hs + hd];
                    let vs = &v_src[hs..hs + hd];
                    let mut ka = 0.0f32;
                    let mut va = 0.0f32;
                    for j in 0..hd {
                        ka = ka.max(ks[j].abs());
                        va = va.max(vs[j].abs());
                    }
                    let ksc = ka / 127.0;
                    let vsc = va / 127.0;
                    k_scales[pos * n_kv + h] = ksc;
                    v_scales[pos * n_kv + h] = vsc;
                    let inv_k = if ksc > 1e-12 { 1.0 / ksc } else { 0.0 };
                    let inv_v = if vsc > 1e-12 { 1.0 / vsc } else { 0.0 };
                    let kd = &mut k[off + hs..off + hs + hd];
                    let vd = &mut v[off + hs..off + hs + hd];
                    for j in 0..hd {
                        kd[j] = (ks[j] * inv_k).round().clamp(-127.0, 127.0) as i8;
                        vd[j] = (vs[j] * inv_v).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
        if pos + 1 > self.current_len {
            self.current_len = pos + 1;
        }
    }

    /// Disjoint-position parallel KV write (caller guarantees unique `pos` per thread and `pos < max_seq`).
    #[inline]
    unsafe fn write_disjoint(&self, layer_idx: usize, pos: usize, k_vec: &[f32], v_vec: &[f32]) {
        let (n_kv, hd) = self.layer_geom(layer_idx);
        let kv_dim = n_kv * hd;
        let off = pos * kv_dim;
        match &self.layers[layer_idx] {
            KvLayerStorage::F32 { k, v } => {
                std::ptr::copy_nonoverlapping(k_vec.as_ptr(), (k.as_ptr() as *mut f32).add(off), kv_dim);
                std::ptr::copy_nonoverlapping(v_vec.as_ptr(), (v.as_ptr() as *mut f32).add(off), kv_dim);
            }
            KvLayerStorage::F16 { k, v } => {
                let kd = (k.as_ptr() as *mut u16).add(off);
                let vd = (v.as_ptr() as *mut u16).add(off);
                for i in 0..kv_dim {
                    *kd.add(i) = f32_to_f16(*k_vec.get_unchecked(i));
                    *vd.add(i) = f32_to_f16(*v_vec.get_unchecked(i));
                }
            }
            KvLayerStorage::I8 { k, v, k_scales, v_scales } => {
                let kp = (k.as_ptr() as *mut i8).add(off);
                let vp = (v.as_ptr() as *mut i8).add(off);
                let ksp = (k_scales.as_ptr() as *mut f32).add(pos * n_kv);
                let vsp = (v_scales.as_ptr() as *mut f32).add(pos * n_kv);
                #[cfg(target_arch = "aarch64")]
                if (hd & 15) == 0 {
                    quantize_kv_head_i8_neon(k_vec.as_ptr(), n_kv, hd, kp, ksp);
                    quantize_kv_head_i8_neon(v_vec.as_ptr(), n_kv, hd, vp, vsp);
                    return;
                }
                #[cfg(target_arch = "x86_64")]
                if (hd & 15) == 0 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw") {
                    quantize_kv_head_i8_avx512(k_vec.as_ptr(), n_kv, hd, kp, ksp);
                    quantize_kv_head_i8_avx512(v_vec.as_ptr(), n_kv, hd, vp, vsp);
                    return;
                }
                for h in 0..n_kv {
                    let hs = h * hd;
                    let ks = &k_vec[hs..hs + hd];
                    let vs = &v_vec[hs..hs + hd];
                    let mut ka = 0.0f32;
                    let mut va = 0.0f32;
                    for j in 0..hd {
                        ka = ka.max(ks[j].abs());
                        va = va.max(vs[j].abs());
                    }
                    let ksc = ka / 127.0;
                    let vsc = va / 127.0;
                    *ksp.add(h) = ksc;
                    *vsp.add(h) = vsc;
                    let inv_k = if ksc > 1e-12 { 1.0 / ksc } else { 0.0 };
                    let inv_v = if vsc > 1e-12 { 1.0 / vsc } else { 0.0 };
                    for j in 0..hd {
                        *kp.add(hs + j) = (ks[j] * inv_k).round().clamp(-127.0, 127.0) as i8;
                        *vp.add(hs + j) = (vs[j] * inv_v).round().clamp(-127.0, 127.0) as i8;
                    }
                }
            }
        }
    }

    /// Fast AVX-512F full causal attention head for `KvPrecision::I8` keeping `qh` and `dst` in ZMM registers!
    /// Returns `true` if handled via the fused AVX-512F kernel.
    #[inline]
    fn attn_head_i8_fast(
        &self,
        layer_idx: usize,
        kv_head: usize,
        max_t: usize,
        qh: &[f32],
        inv_sqrt_hd: f32,
        scores: &mut [f32],
        dst: &mut [f32],
    ) -> bool {
        let (n_kv, hd) = self.layer_geom(layer_idx);
        #[cfg(target_arch = "aarch64")]
        if hd == 128 {
            if let KvLayerStorage::I8 { k, v, k_scales, v_scales } = &self.layers[layer_idx] {
                unsafe {
                    attn_head_i8_hd128_neon(
                        qh.as_ptr(),
                        k.as_ptr(),
                        v.as_ptr(),
                        k_scales.as_ptr(),
                        v_scales.as_ptr(),
                        n_kv,
                        kv_head,
                        max_t,
                        inv_sqrt_hd,
                        scores.as_mut_ptr(),
                        dst.as_mut_ptr(),
                    );
                }
                return true;
            }
        }
        #[cfg(target_arch = "x86_64")]
        if hd == 128 && is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
            if let KvLayerStorage::I8 { k, v, k_scales, v_scales } = &self.layers[layer_idx] {
                unsafe {
                    attn_head_i8_hd128_avx512(
                        qh.as_ptr(),
                        k.as_ptr(),
                        v.as_ptr(),
                        k_scales.as_ptr(),
                        v_scales.as_ptr(),
                        n_kv,
                        kv_head,
                        max_t,
                        inv_sqrt_hd,
                        scores.as_mut_ptr(),
                        dst.as_mut_ptr(),
                    );
                }
                return true;
            }
        }
        let _ = (n_kv, hd, layer_idx, kv_head, max_t, qh, inv_sqrt_hd, scores, dst);
        false
    }

    #[inline]
    fn dot_k(&self, layer_idx: usize, pos: usize, kv_head: usize, qh: &[f32]) -> f32 {
        let (n_kv, hd) = self.layer_geom(layer_idx);
        let off = pos * n_kv * hd + kv_head * hd;
        match &self.layers[layer_idx] {
            KvLayerStorage::F32 { k, .. } => dot_f32_simd(qh, &k[off..off + hd]),
            KvLayerStorage::F16 { k, .. } => {
                let ks = &k[off..off + hd];
                let mut s = 0.0f32;
                for j in 0..hd {
                    s += qh[j] * f16_to_f32(ks[j]);
                }
                s
            }
            KvLayerStorage::I8 { k, k_scales, .. } => {
                let ks = &k[off..off + hd];
                let sc = k_scales[pos * n_kv + kv_head];
                dot_f32_i8_simd(qh, ks) * sc
            }
        }
    }

    #[inline]
    fn axpy_v(&self, layer_idx: usize, pos: usize, kv_head: usize, weight: f32, dst: &mut [f32]) {
        let (n_kv, hd) = self.layer_geom(layer_idx);
        let off = pos * n_kv * hd + kv_head * hd;
        match &self.layers[layer_idx] {
            KvLayerStorage::F32 { v, .. } => axpy_f32_simd(weight, &v[off..off + hd], dst),
            KvLayerStorage::F16 { v, .. } => {
                let vs = &v[off..off + hd];
                for j in 0..hd {
                    dst[j] += weight * f16_to_f32(vs[j]);
                }
            }
            KvLayerStorage::I8 { v, v_scales, .. } => {
                let vs = &v[off..off + hd];
                let w = weight * v_scales[pos * n_kv + kv_head];
                axpy_i8_simd(w, vs, dst);
            }
        }
    }
}

/// Zero-allocation reusable scratch buffers for the Transformer decode loop (Dense & MoE).
pub struct DecodeScratch {
    pub h: Vec<f32>,
    pub x_norm: Vec<f32>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub qk_tmp: Vec<f32>,
    pub attn_concat: Vec<f32>,
    pub attn_gate: Vec<f32>,
    pub scores: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub mlp_out: Vec<f32>,
    pub dense_mlp_out: Vec<f32>,
    pub h_norm: Vec<f32>,
    pub logits: Vec<f32>,
    pub moe_router_logits: Vec<f32>,
    pub moe_outs: Vec<Vec<f32>>,
    pub moe_gate_bufs: Vec<Vec<f32>>,
    pub moe_up_bufs: Vec<Vec<f32>>,
    pub moe_x_work: Vec<f32>,
    pub moe_x_t0: Vec<i8>,
    pub moe_x_t1: Vec<i8>,
    pub moe_x_sc: Vec<f32>,
    pub moe_dn_work: Vec<Vec<f32>>,
    pub moe_dn_t0: Vec<Vec<i8>>,
    pub moe_dn_t1: Vec<Vec<i8>>,
    pub moe_dn_sc: Vec<Vec<f32>>,
    pub moe_x_lut: Vec<i8>,
    pub moe_dn_lut: Vec<Vec<i8>>,
}

impl DecodeScratch {
    pub fn new(cfg: &ModelConfig, max_seq: usize) -> Self {
        let max_q = cfg.max_q_dim();
        let max_kv = cfg.max_kv_dim();
        let max_qk = max_q.max(max_kv).max(cfg.max_head_dim());
        let e_inter = cfg.expert_inter();
        let inter = cfg.intermediate_size.max(e_inter);
        let top_k = cfg.num_experts_per_tok.max(1);
        let padded_d = ((cfg.hidden_size + 255) / 256) * 256;
        let padded_e = ((e_inter + 255) / 256) * 256;
        let max_d_groups = (cfg.hidden_size / 32).max(1);
        let max_e_groups = (e_inter / 32).max(1);
        Self {
            h: vec![0.0f32; cfg.hidden_size],
            x_norm: vec![0.0f32; cfg.hidden_size],
            q: vec![0.0f32; max_q],
            k: vec![0.0f32; max_kv],
            v: vec![0.0f32; max_kv],
            qk_tmp: vec![0.0f32; max_qk],
            attn_concat: vec![0.0f32; max_q],
            attn_gate: vec![0.0f32; max_q],
            scores: vec![0.0f32; max_seq],
            attn_out: vec![0.0f32; cfg.hidden_size],
            gate: vec![0.0f32; inter],
            up: vec![0.0f32; inter],
            mlp_out: vec![0.0f32; cfg.hidden_size],
            dense_mlp_out: vec![0.0f32; cfg.hidden_size],
            h_norm: vec![0.0f32; cfg.hidden_size],
            logits: vec![0.0f32; cfg.vocab_size],
            moe_router_logits: vec![0.0f32; cfg.num_experts.max(1)],
            moe_outs: (0..top_k).map(|_| vec![0.0f32; cfg.hidden_size]).collect(),
            moe_gate_bufs: (0..top_k).map(|_| vec![0.0f32; e_inter]).collect(),
            moe_up_bufs: (0..top_k).map(|_| vec![0.0f32; e_inter]).collect(),
            moe_x_work: Vec::with_capacity(cfg.hidden_size),
            moe_x_t0: vec![0i8; padded_d],
            moe_x_t1: vec![0i8; padded_d],
            moe_x_sc: vec![0.0f32; max_d_groups],
            moe_dn_work: (0..top_k).map(|_| Vec::with_capacity(e_inter)).collect(),
            moe_dn_t0: (0..top_k).map(|_| vec![0i8; padded_e]).collect(),
            moe_dn_t1: (0..top_k).map(|_| vec![0i8; padded_e]).collect(),
            moe_dn_sc: (0..top_k).map(|_| vec![0.0f32; max_e_groups]).collect(),
            moe_x_lut: Vec::new(),
            moe_dn_lut: (0..top_k).map(|_| Vec::new()).collect(),
        }
    }
}

/// One token entry in a multi-request packed prefill or batched decode pass.
#[derive(Clone, Copy, Debug)]
pub struct BatchSlotItem {
    pub token_id: u32,
    pub slot: usize,
    pub pos: usize,
    pub want_logits: bool,
}

/// Reusable workspace for `RuntimeModel::forward_batch_slots` (avoids per-tick heap allocations).
pub struct BatchScratch {
    pub h_b: Vec<Vec<f32>>,
    pub xn_b: Vec<Vec<f32>>,
    pub q_b: Vec<Vec<f32>>,
    pub k_b: Vec<Vec<f32>>,
    pub v_b: Vec<Vec<f32>>,
    pub attn_b: Vec<Vec<f32>>,
    pub out_b: Vec<Vec<f32>>,
    pub gate_b: Vec<Vec<f32>>,
    pub up_b: Vec<Vec<f32>>,
    pub hn_want: Vec<Vec<f32>>,
    pub logits_out: Vec<Vec<f32>>,
}

impl BatchScratch {
    pub fn new() -> Self {
        Self {
            h_b: Vec::new(),
            xn_b: Vec::new(),
            q_b: Vec::new(),
            k_b: Vec::new(),
            v_b: Vec::new(),
            attn_b: Vec::new(),
            out_b: Vec::new(),
            gate_b: Vec::new(),
            up_b: Vec::new(),
            hn_want: Vec::new(),
            logits_out: Vec::new(),
        }
    }

    fn ensure_batch(&mut self, cfg: &ModelConfig, b: usize) {
        let d = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let inter = cfg.intermediate_size.max(cfg.expert_inter());
        if self.h_b.len() < b {
            self.h_b.resize_with(b, || vec![0.0f32; d]);
            self.xn_b.resize_with(b, || vec![0.0f32; d]);
            self.q_b.resize_with(b, || vec![0.0f32; qd]);
            self.k_b.resize_with(b, || vec![0.0f32; kvd]);
            self.v_b.resize_with(b, || vec![0.0f32; kvd]);
            self.attn_b.resize_with(b, || vec![0.0f32; qd]);
            self.out_b.resize_with(b, || vec![0.0f32; d]);
            self.gate_b.resize_with(b, || vec![0.0f32; inter]);
            self.up_b.resize_with(b, || vec![0.0f32; inter]);
        }
    }

    fn ensure_logits(&mut self, d: usize, vocab: usize, count: usize) {
        if self.hn_want.len() < count {
            self.hn_want.resize_with(count, || vec![0.0f32; d]);
        }
        if self.logits_out.len() < count {
            self.logits_out.resize_with(count, || vec![0.0f32; vocab]);
        }
    }
}

impl Default for BatchScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// One gated expert MLP (`gate`, `up`, `down`).
#[derive(Clone)]
pub struct ExpertMlp {
    pub gate_proj: LinearWeight,
    pub up_proj: LinearWeight,
    pub down_proj: LinearWeight,
}

impl ExpertMlp {
    pub fn packed_bytes(&self) -> usize {
        self.gate_proj.packed_bytes() + self.up_proj.packed_bytes() + self.down_proj.packed_bytes()
    }

    pub fn num_weights(&self) -> usize {
        self.gate_proj.num_weights() + self.up_proj.num_weights() + self.down_proj.num_weights()
    }
}

/// Sparse Mixture-of-Experts FFN block (supports OLMoE, Qwen3-MoE, Qwen2-MoE, Mixtral,
/// DeepSeek-MoE, Gemma 4 parallel dense+MoE, and Beam 1.0 256-expert MoE).
#[derive(Clone)]
pub struct MoeBlock {
    /// Exact FP32 router weights `[num_experts × hidden_size]` (row-major; tiny < 1 MB/layer).
    pub router_gate: Vec<f32>,
    pub num_experts: usize,
    pub top_k: usize,
    pub norm_topk_prob: bool,
    pub experts: Vec<ExpertMlp>,
    /// Optional always-active shared / parallel dense expert (Qwen2-MoE, DeepSeek-MoE, Gemma 4 26B).
    pub shared_expert: Option<Box<ExpertMlp>>,
    /// Optional sigmoid gate `[hidden_size]` applied to `shared_expert` output.
    pub shared_expert_gate: Option<Vec<f32>>,
    /// Optional Gemma 4 router input scale `[hidden_size]` (`router.scale`).
    pub router_scale: Option<Vec<f32>>,
    /// Optional Gemma 4 per-expert post-routing scale `[num_experts]` (`router.per_expert_scale`).
    pub per_expert_scale: Option<Vec<f32>>,
}

/// Either a standard dense gated MLP or a Sparse MoE block.
#[derive(Clone)]
pub enum LayerMlp {
    Dense {
        gate_proj: LinearWeight,
        up_proj: LinearWeight,
        down_proj: LinearWeight,
    },
    Moe(MoeBlock),
}

#[derive(Clone)]
pub struct TransformerLayer {
    pub input_norm: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    pub v_norm: Option<Vec<f32>>,
    /// When `true`, apply parameterless RMSNorm to `V` per-head (Gemma 4).
    pub v_norm_no_scale: bool,
    /// When `true`, reuse `K` projection output as `V` and skip `v_proj` (Gemma 4 global layers).
    pub attention_k_eq_v: bool,
    pub q_proj: LinearWeight,
    pub k_proj: LinearWeight,
    pub v_proj: LinearWeight,
    pub q_bias: Option<Vec<f32>>,
    pub k_bias: Option<Vec<f32>>,
    pub v_bias: Option<Vec<f32>>,
    /// Optional Beam 1.0 learned pre-`o_proj` sigmoid gate (`self_attn.gate_proj` + `gate_bias`).
    pub attn_gate_proj: Option<LinearWeight>,
    pub attn_gate_bias: Option<Vec<f32>>,
    pub o_proj: LinearWeight,
    /// Optional Gemma 4 dedicated FFN norms (`pre_feedforward_layernorm*` / `post_feedforward_layernorm*`).
    /// When `pre_ff_norm` is `Some`, `post_attn_norm` is applied to attention output before residual add.
    pub pre_ff_norm: Option<Vec<f32>>,
    pub pre_ff_norm_2: Option<Vec<f32>>,
    pub post_ff_norm: Option<Vec<f32>>,
    pub post_ff_norm_1: Option<Vec<f32>>,
    pub post_ff_norm_2: Option<Vec<f32>>,
    /// Optional Gemma 4 per-layer residual output scalar (`layer_scalar`).
    pub layer_scalar: Option<f32>,
    pub mlp: LayerMlp,
}

impl TransformerLayer {
    pub fn attn_bytes(&self) -> usize {
        self.q_proj.packed_bytes()
            + self.k_proj.packed_bytes()
            + self.v_proj.packed_bytes()
            + self.o_proj.packed_bytes()
            + self.attn_gate_proj.as_ref().map(|w| w.packed_bytes()).unwrap_or(0)
    }

    pub fn attn_weights(&self) -> usize {
        self.q_proj.num_weights()
            + self.k_proj.num_weights()
            + self.v_proj.num_weights()
            + self.o_proj.num_weights()
            + self.attn_gate_proj.as_ref().map(|w| w.num_weights()).unwrap_or(0)
    }

    pub fn body_bytes(&self) -> usize {
        let mlp_bytes = match &self.mlp {
            LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                gate_proj.packed_bytes() + up_proj.packed_bytes() + down_proj.packed_bytes()
            }
            LayerMlp::Moe(moe) => {
                let exp_b: usize = moe.experts.iter().map(|e| e.packed_bytes()).sum();
                let sh_b = moe.shared_expert.as_ref().map(|s| s.packed_bytes()).unwrap_or(0);
                let rt_b = moe.router_gate.len() * 4;
                exp_b + sh_b + rt_b
            }
        };
        self.attn_bytes() + mlp_bytes
    }

    pub fn active_body_bytes(&self) -> usize {
        let mlp_bytes = match &self.mlp {
            LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                gate_proj.packed_bytes() + up_proj.packed_bytes() + down_proj.packed_bytes()
            }
            LayerMlp::Moe(moe) => {
                let per_exp = moe.experts.first().map(|e| e.packed_bytes()).unwrap_or(0);
                let sh_b = moe.shared_expert.as_ref().map(|s| s.packed_bytes()).unwrap_or(0);
                per_exp * moe.top_k + sh_b + moe.router_gate.len() * 4
            }
        };
        self.attn_bytes() + mlp_bytes
    }

    pub fn body_weights(&self) -> usize {
        let mlp_w = match &self.mlp {
            LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                gate_proj.num_weights() + up_proj.num_weights() + down_proj.num_weights()
            }
            LayerMlp::Moe(moe) => {
                let exp_w: usize = moe.experts.iter().map(|e| e.num_weights()).sum();
                let sh_w = moe.shared_expert.as_ref().map(|s| s.num_weights()).unwrap_or(0);
                exp_w + sh_w + moe.router_gate.len()
            }
        };
        self.attn_weights() + mlp_w
    }

    pub fn active_body_weights(&self) -> usize {
        let mlp_w = match &self.mlp {
            LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                gate_proj.num_weights() + up_proj.num_weights() + down_proj.num_weights()
            }
            LayerMlp::Moe(moe) => {
                let per_exp = moe.experts.first().map(|e| e.num_weights()).unwrap_or(0);
                let sh_w = moe.shared_expert.as_ref().map(|s| s.num_weights()).unwrap_or(0);
                per_exp * moe.top_k + sh_w + moe.router_gate.len()
            }
        };
        self.attn_weights() + mlp_w
    }
}

pub struct RuntimeModel {
    pub cfg: ModelConfig,
    /// Optional explicit BF16 embeddings; when `None` (tied embeddings with quantized `lm_head`),
    /// `embed_token` decodes the single requested row directly from `lm_head` in `< 0.5 µs`.
    pub embed_bf16: Option<Vec<u16>>,
    pub lm_head: LinearWeight,
    pub final_norm: Vec<f32>,
    pub layers: Vec<TransformerLayer>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    /// Optional global-layer RoPE `(cos, sin)` tables for hybrid architectures (Gemma 4 proportional RoPE).
    pub global_rope_cos: Vec<f32>,
    pub global_rope_sin: Vec<f32>,
    /// Precomputed Beam 1.0 scalable-softmax LUT: `(1 + (pos + 1) / base)^exponent` per position.
    pub scalable_softmax_lut: Vec<f32>,
    pub max_seq: usize,
    /// Active nested bit-plane CPU execution mode (`Off` by default).
    pub nested_cpu_mode: NestedCpuMode,
    /// Optional Split-Plane RAM(`s0_q2`) + Deadline-Bounded NVMe(`s_lo2`) tiered MoE store and
    /// per-expert wait deadline in microseconds (`0` = pure zero-stall opportunistic mode).
    pub split_plane: Option<(std::sync::Arc<crate::split_plane::SplitPlaneNvmeStore>, u64)>,
}

/// Header + global tensors for layer-by-layer streaming checkpoint upload onto GPU
/// (keeps peak unified/host RAM at ~1× model size + 1 layer on 128 GB GB10 & Apple Silicon!).
pub struct ModelStreamHeader {
    pub cfg: ModelConfig,
    pub embed_bf16: Option<Vec<u16>>,
    pub lm_head: LinearWeight,
    pub final_norm: Vec<f32>,
    pub rope_cos: Vec<f32>,
    pub rope_sin: Vec<f32>,
    pub max_seq: usize,
    pub max_inter_hint: usize,
    pub tokenizer: Option<crate::bpe::BpeTokenizer>,
    pub chat_template: Option<String>,
}

impl RuntimeModel {
    /// Build auxiliary global RoPE and Beam 1.0 scalable-softmax lookup tables from `cfg`.
    pub fn build_aux_tables(cfg: &ModelConfig, max_seq: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (global_rope_cos, global_rope_sin) = if cfg.has_distinct_global_rope() {
            let g_hd = cfg.global_head_dim.unwrap_or(cfg.head_dim);
            let g_theta = cfg.global_rope_theta.unwrap_or(cfg.rope_theta);
            let g_scaling = cfg.global_rope_scaling.as_ref().unwrap_or(&cfg.rope_scaling);
            build_rope_tables_scaled(max_seq, g_hd, g_theta, g_scaling)
        } else {
            (Vec::new(), Vec::new())
        };
        let scalable_softmax_lut = if let Some((base, exp)) = cfg.scalable_softmax_base {
            build_scalable_softmax_lut(max_seq, base, exp)
        } else {
            Vec::new()
        };
        (global_rope_cos, global_rope_sin, scalable_softmax_lut)
    }
    pub fn body_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.body_bytes()).sum()
    }

    pub fn active_body_bytes(&self) -> usize {
        self.layers.iter().map(|l| l.active_body_bytes()).sum()
    }

    pub fn total_weight_bytes(&self) -> usize {
        let emb_bytes = self.embed_bf16.as_ref().map(|v| v.len() * 2).unwrap_or(0);
        self.body_bytes() + self.lm_head.packed_bytes() + emb_bytes
    }

    pub fn body_weights(&self) -> usize {
        self.layers.iter().map(|l| l.body_weights()).sum()
    }

    pub fn active_body_weights(&self) -> usize {
        self.layers.iter().map(|l| l.active_body_weights()).sum()
    }

    pub fn body_bpw(&self) -> f64 {
        (self.body_bytes() as f64) * 8.0 / (self.body_weights().max(1) as f64)
    }

    /// Load a single Transformer layer `l` from an open `SafetensorsReader` (supports Dense,
    /// OLMoE, Qwen3-MoE, Qwen2-MoE, Mixtral, Gemma 4, and Beam 1.0 tensor naming conventions).
    pub fn load_hf_layer_bf16(
        reader: &SafetensorsReader,
        cfg: &ModelConfig,
        l: usize,
    ) -> Result<TransformerLayer, String> {
        let read_lin = |name: &str| -> Result<LinearWeight, String> {
            let sh = reader.shape(name).ok_or_else(|| format!("missing {name}"))?;
            let (rows, cols) = (sh[0], sh[1]);
            let data = reader.read_bf16_raw(name)?;
            Ok(LinearWeight::Bf16 { rows, cols, data })
        };

        let prefix = if reader.contains(&format!("{}layers.{l}.input_layernorm.weight", cfg.text_weight_prefix)) {
            cfg.text_weight_prefix.as_str()
        } else if reader.contains(&format!("model.language_model.layers.{l}.input_layernorm.weight")) {
            "model.language_model."
        } else {
            "model."
        };
        let p = format!("{prefix}layers.{l}");
        let q_norm_name = format!("{p}.self_attn.q_norm.weight");
        let k_norm_name = format!("{p}.self_attn.k_norm.weight");
        let v_norm_name = format!("{p}.self_attn.v_norm.weight");

        let mlp = if reader.contains(&format!("{p}.router.proj.weight"))
            && reader.contains(&format!("{p}.experts.gate_up_proj"))
        {
            // Gemma 4 MoE: parallel always-on dense GeGLU MLP + fused 3D routed experts
            let router_gate = reader.read_f32(&format!("{p}.router.proj.weight"))?;
            let router_scale = if reader.contains(&format!("{p}.router.scale")) {
                Some(reader.read_f32(&format!("{p}.router.scale"))?)
            } else {
                None
            };
            let per_expert_scale = if reader.contains(&format!("{p}.router.per_expert_scale")) {
                Some(reader.read_f32(&format!("{p}.router.per_expert_scale"))?)
            } else {
                None
            };
            let gu_name = format!("{p}.experts.gate_up_proj");
            let dn_name = format!("{p}.experts.down_proj");
            let gu_shape = reader.shape(&gu_name).ok_or_else(|| format!("missing {gu_name}"))?.to_vec();
            let dn_shape = reader.shape(&dn_name).ok_or_else(|| format!("missing {dn_name}"))?.to_vec();
            if gu_shape.len() != 3 || dn_shape.len() != 3 {
                return Err(format!("expected 3D Gemma 4 expert tensors, got {gu_shape:?} and {dn_shape:?}"));
            }
            let n_exp = gu_shape[0];
            let gu_raw = reader.read_bf16_raw(&gu_name)?;
            let dn_raw = reader.read_bf16_raw(&dn_name)?;
            let e_inter = gu_shape[1] / 2;
            let d_in = gu_shape[2];
            let dn_rows = dn_shape[1];
            let dn_cols = dn_shape[2];
            let gu_exp_elems = gu_shape[1] * d_in;
            let dn_exp_elems = dn_rows * dn_cols;
            let mut experts = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let gu_slice = &gu_raw[e * gu_exp_elems..(e + 1) * gu_exp_elems];
                let gate_data = gu_slice[..e_inter * d_in].to_vec();
                let up_data = gu_slice[e_inter * d_in..2 * e_inter * d_in].to_vec();
                let dn_data = dn_raw[e * dn_exp_elems..(e + 1) * dn_exp_elems].to_vec();
                experts.push(ExpertMlp {
                    gate_proj: LinearWeight::Bf16 { rows: e_inter, cols: d_in, data: gate_data },
                    up_proj: LinearWeight::Bf16 { rows: e_inter, cols: d_in, data: up_data },
                    down_proj: LinearWeight::Bf16 { rows: dn_rows, cols: dn_cols, data: dn_data },
                });
            }
            let shared_expert = if reader.contains(&format!("{p}.mlp.gate_proj.weight")) {
                Some(Box::new(ExpertMlp {
                    gate_proj: read_lin(&format!("{p}.mlp.gate_proj.weight"))?,
                    up_proj: read_lin(&format!("{p}.mlp.up_proj.weight"))?,
                    down_proj: read_lin(&format!("{p}.mlp.down_proj.weight"))?,
                }))
            } else {
                None
            };
            LayerMlp::Moe(MoeBlock {
                router_gate,
                num_experts: n_exp,
                top_k: cfg.num_experts_per_tok,
                norm_topk_prob: true,
                experts,
                shared_expert,
                shared_expert_gate: None,
                router_scale,
                per_expert_scale,
            })
        } else if reader.contains(&format!("{p}.mlp.gate.weight")) {
            // OLMoE / Qwen3-MoE / Qwen2-MoE / DeepSeek-MoE / Beam 1.0 MoE
            let router_gate = reader.read_f32(&format!("{p}.mlp.gate.weight"))?;
            let n_exp = cfg.num_experts;
            let mut experts = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let ep = format!("{p}.mlp.experts.{e}");
                experts.push(ExpertMlp {
                    gate_proj: read_lin(&format!("{ep}.gate_proj.weight"))?,
                    up_proj: read_lin(&format!("{ep}.up_proj.weight"))?,
                    down_proj: read_lin(&format!("{ep}.down_proj.weight"))?,
                });
            }
            let shared_expert = if reader.contains(&format!("{p}.mlp.shared_expert.gate_proj.weight")) {
                Some(Box::new(ExpertMlp {
                    gate_proj: read_lin(&format!("{p}.mlp.shared_expert.gate_proj.weight"))?,
                    up_proj: read_lin(&format!("{p}.mlp.shared_expert.up_proj.weight"))?,
                    down_proj: read_lin(&format!("{p}.mlp.shared_expert.down_proj.weight"))?,
                }))
            } else {
                None
            };
            let shared_expert_gate = if reader.contains(&format!("{p}.mlp.shared_expert_gate.weight")) {
                Some(reader.read_f32(&format!("{p}.mlp.shared_expert_gate.weight"))?)
            } else {
                None
            };
            LayerMlp::Moe(MoeBlock {
                router_gate,
                num_experts: n_exp,
                top_k: cfg.num_experts_per_tok,
                norm_topk_prob: cfg.norm_topk_prob,
                experts,
                shared_expert,
                shared_expert_gate,
                router_scale: None,
                per_expert_scale: None,
            })
        } else if reader.contains(&format!("{p}.block_sparse_moe.gate.weight")) {
            // Mixtral-style MoE
            let router_gate = reader.read_f32(&format!("{p}.block_sparse_moe.gate.weight"))?;
            let n_exp = cfg.num_experts;
            let mut experts = Vec::with_capacity(n_exp);
            for e in 0..n_exp {
                let ep = format!("{p}.block_sparse_moe.experts.{e}");
                experts.push(ExpertMlp {
                    gate_proj: read_lin(&format!("{ep}.w1.weight"))?,
                    up_proj: read_lin(&format!("{ep}.w3.weight"))?,
                    down_proj: read_lin(&format!("{ep}.w2.weight"))?,
                });
            }
            LayerMlp::Moe(MoeBlock {
                router_gate,
                num_experts: n_exp,
                top_k: cfg.num_experts_per_tok,
                norm_topk_prob: true,
                experts,
                shared_expert: None,
                shared_expert_gate: None,
                router_scale: None,
                per_expert_scale: None,
            })
        } else {
            LayerMlp::Dense {
                gate_proj: read_lin(&format!("{p}.mlp.gate_proj.weight"))?,
                up_proj: read_lin(&format!("{p}.mlp.up_proj.weight"))?,
                down_proj: read_lin(&format!("{p}.mlp.down_proj.weight"))?,
            }
        };

        let q_bias_name = format!("{p}.self_attn.q_proj.bias");
        let k_bias_name = format!("{p}.self_attn.k_proj.bias");
        let v_bias_name = format!("{p}.self_attn.v_proj.bias");
        let v_proj_name = format!("{p}.self_attn.v_proj.weight");
        let attention_k_eq_v = cfg.layer_uses_k_eq_v(l) || !reader.contains(&v_proj_name);
        let v_proj = if attention_k_eq_v {
            LinearWeight::Bf16 {
                rows: 0,
                cols: 0,
                data: Vec::new(),
            }
        } else {
            read_lin(&v_proj_name)?
        };
        let attn_gate_name = format!("{p}.self_attn.gate_proj.weight");
        let attn_gate_proj = if reader.contains(&attn_gate_name) {
            Some(read_lin(&attn_gate_name)?)
        } else {
            None
        };
        let attn_gate_bias_name = format!("{p}.self_attn.gate_bias");
        let attn_gate_proj_bias_name = format!("{p}.self_attn.gate_proj.bias");
        let attn_gate_bias = if reader.contains(&attn_gate_bias_name) {
            Some(reader.read_f32(&attn_gate_bias_name)?)
        } else if reader.contains(&attn_gate_proj_bias_name) {
            Some(reader.read_f32(&attn_gate_proj_bias_name)?)
        } else {
            None
        };
        let opt_f32 = |name: String| -> Result<Option<Vec<f32>>, String> {
            if reader.contains(&name) {
                Ok(Some(reader.read_f32(&name)?))
            } else {
                Ok(None)
            }
        };
        let layer_scalar = if reader.contains(&format!("{p}.layer_scalar")) {
            let v = reader.read_f32(&format!("{p}.layer_scalar"))?;
            v.first().copied()
        } else {
            None
        };
        let is_gemma4 = matches!(cfg.model_arch, ModelArch::Gemma4 | ModelArch::Gemma4Unified);

        Ok(TransformerLayer {
            input_norm: reader.read_f32(&format!("{p}.input_layernorm.weight"))?,
            post_attn_norm: reader.read_f32(&format!("{p}.post_attention_layernorm.weight"))?,
            q_norm: opt_f32(q_norm_name)?,
            k_norm: opt_f32(k_norm_name)?,
            v_norm: opt_f32(v_norm_name)?,
            v_norm_no_scale: is_gemma4,
            attention_k_eq_v,
            q_proj: read_lin(&format!("{p}.self_attn.q_proj.weight"))?,
            k_proj: read_lin(&format!("{p}.self_attn.k_proj.weight"))?,
            v_proj,
            q_bias: opt_f32(q_bias_name)?,
            k_bias: opt_f32(k_bias_name)?,
            v_bias: opt_f32(v_bias_name)?,
            attn_gate_proj,
            attn_gate_bias,
            o_proj: read_lin(&format!("{p}.self_attn.o_proj.weight"))?,
            pre_ff_norm: opt_f32(format!("{p}.pre_feedforward_layernorm.weight"))?,
            pre_ff_norm_2: opt_f32(format!("{p}.pre_feedforward_layernorm_2.weight"))?,
            post_ff_norm: opt_f32(format!("{p}.post_feedforward_layernorm.weight"))?,
            post_ff_norm_1: opt_f32(format!("{p}.post_feedforward_layernorm_1.weight"))?,
            post_ff_norm_2: opt_f32(format!("{p}.post_feedforward_layernorm_2.weight"))?,
            layer_scalar,
            mlp,
        })
    }

    /// Load a HuggingFace Safetensors directory (single or sharded) in BF16 (Dense or MoE).
    pub fn load_hf_bf16<P: AsRef<Path>>(model_dir: P, max_seq: usize) -> Result<Self, String> {
        let dir = model_dir.as_ref();
        let cfg = ModelConfig::from_file(dir.join("config.json"))?;
        let reader = SafetensorsReader::open_dir(dir)?;

        let prefix = if reader.contains(&format!("{}embed_tokens.weight", cfg.text_weight_prefix)) {
            cfg.text_weight_prefix.as_str()
        } else if reader.contains("model.language_model.embed_tokens.weight") {
            "model.language_model."
        } else {
            "model."
        };
        let embed_raw = reader.read_bf16_raw(&format!("{prefix}embed_tokens.weight"))?;
        let final_norm = reader.read_f32(&format!("{prefix}norm.weight"))?;
        let (embed_bf16, lm_head_data) = if !cfg.tie_word_embeddings && reader.contains("lm_head.weight") {
            let head = reader.read_bf16_raw("lm_head.weight")?;
            (Some(embed_raw), head)
        } else {
            // Tied embeddings: decode rows directly from lm_head with zero duplicate RAM or disk!
            (None, embed_raw)
        };
        let lm_head = LinearWeight::Bf16 {
            rows: cfg.vocab_size,
            cols: cfg.hidden_size,
            data: lm_head_data,
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            layers.push(Self::load_hf_layer_bf16(&reader, &cfg, l)?);
        }

        let (rope_cos, rope_sin) =
            build_rope_tables_scaled(max_seq, cfg.head_dim, cfg.rope_theta, &cfg.rope_scaling);
        let (global_rope_cos, global_rope_sin, scalable_softmax_lut) =
            Self::build_aux_tables(&cfg, max_seq);
        Ok(Self {
            cfg,
            embed_bf16,
            lm_head,
            final_norm,
            layers,
            rope_cos,
            rope_sin,
            global_rope_cos,
            global_rope_sin,
            scalable_softmax_lut,
            max_seq,
            nested_cpu_mode: NestedCpuMode::Off,
            split_plane: None,
        })
    }

    /// Quantize a BF16 `LinearWeight` using Joint Multi-Rate Nested `H-Twist` PTQ (`H4 ⊃ H2`).
    pub fn quantize_bf16_htwist_nested_ex_imatrix(
        w: &LinearWeight,
        k_bits: u8,
        rates_weights: &[(u8, f64)],
        qmax: i32,
        group_size: usize,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_bf16_htwist_nested_impl(
            w, k_bits, rates_weights, qmax, group_size, seed, allow_rht, canonical_rht64, imatrix,
            num_threads, false,
        )
    }

    fn quantize_bf16_htwist_nested_impl(
        w: &LinearWeight,
        k_bits: u8,
        rates_weights: &[(u8, f64)],
        qmax: i32,
        group_size: usize,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
        use_pow2: bool,
    ) -> LinearWeight {
        let rows = w.rows();
        let cols = w.cols();
        let w_f64: Vec<f64> = match w {
            LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_to_f32(b) as f64).collect(),
            _ => panic!("quantize_bf16_htwist_nested requires Bf16 source weight"),
        };
        let rht_bs = if allow_rht && cols % 64 == 0 { 64 } else { 0 };
        let req_group_size = if canonical_rht64 { 128 } else { group_size };
        let eff_group_size = resolve_group_size_for_cols(req_group_size, cols);
        let cfg = HTwistPtqConfig {
            k_bits,
            scale_mode: if use_pow2 {
                ScaleMode::GroupPowerOfTwo { group_size: eff_group_size }
            } else {
                ScaleMode::GroupFloat { group_size: eff_group_size }
            },
            incoherence: if rht_bs > 0 {
                if canonical_rht64 {
                    IncoherenceMode::RightRhtPeriodic64 { mask: TD_RHT64_SIGN_MASK }
                } else {
                    IncoherenceMode::RightRht { block_size: rht_bs, seed }
                }
            } else {
                IncoherenceMode::None
            },
            use_ldlq: false,
            hessian_damp: 0.01,
        };
        let imp = imatrix.filter(|im| im.len() == cols);
        let layer = quantize_matrix_htwist_nested_par(
            &w_f64,
            rows,
            cols,
            rates_weights,
            imp,
            &cfg,
            num_threads,
        );
        LinearWeight::HTwistDot {
            mat: HTwistGroupedDotMatrix::from_parts(
                &layer.symbols,
                rows,
                cols / 4,
                k_bits,
                layer.group_chunks,
                &layer.group_scales,
                layer.in_signs,
                rht_bs,
            ),
            qmax,
        }
    }

    /// Mathematically invariant offline SwiGLU neuron-importance permutation for a BF16
    /// `(gate_proj, up_proj, down_proj)` triple: sorts intermediate neurons `0..inter` descending
    /// by `||W_down[:, j]||_2 * (imp_down[j].sqrt() or (||W_gate[j, :]||_2 + ||W_up[j, :]||_2))`
    /// so hot neurons cluster in the first 256-neuron blocks of row-major `W_down` for full-speed
    /// `vdotq_s32` block-adaptive skipping (`0/2/4` bpw)!
    pub fn permute_swiglu_bf16_triple(
        gate: &LinearWeight,
        up: &LinearWeight,
        down: &LinearWeight,
        imp_down: Option<&[f64]>,
    ) -> Option<(LinearWeight, LinearWeight, LinearWeight, Option<Vec<f64>>)> {
        let (
            LinearWeight::Bf16 { rows: inter, cols: d_g, data: g_data },
            LinearWeight::Bf16 { rows: inter_u, cols: d_u, data: u_data },
            LinearWeight::Bf16 { rows: d_out, cols: inter_d, data: d_data },
        ) = (gate, up, down)
        else {
            return None;
        };
        if *inter != *inter_u || *inter != *inter_d || *d_g != *d_u {
            return None;
        }
        let inter = *inter;
        let d_in = *d_g;
        let d_out = *d_out;

        // Compute per-neuron column L2 norm of W_down
        let mut down_norm2 = vec![0.0f64; inter];
        for r in 0..d_out {
            let row = &d_data[r * inter..(r + 1) * inter];
            for j in 0..inter {
                let v = bf16_to_f32(row[j]) as f64;
                down_norm2[j] += v * v;
            }
        }
        let mut scores: Vec<(usize, f64)> = Vec::with_capacity(inter);
        for j in 0..inter {
            let dn = down_norm2[j].sqrt();
            let s = if let Some(imp) = imp_down.filter(|v| v.len() == inter) {
                imp[j].max(0.0).sqrt() * dn
            } else {
                let mut gn2 = 0.0f64;
                let mut un2 = 0.0f64;
                let gr = &g_data[j * d_in..(j + 1) * d_in];
                let ur = &u_data[j * d_in..(j + 1) * d_in];
                for c in 0..d_in {
                    let gv = bf16_to_f32(gr[c]) as f64;
                    let uv = bf16_to_f32(ur[c]) as f64;
                    gn2 += gv * gv;
                    un2 += uv * uv;
                }
                dn * (gn2.sqrt() + un2.sqrt())
            };
            scores.push((j, s));
        }
        scores.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let mut g_perm = vec![0u16; inter * d_in];
        let mut u_perm = vec![0u16; inter * d_in];
        for (new_j, &(old_j, _)) in scores.iter().enumerate() {
            g_perm[new_j * d_in..(new_j + 1) * d_in]
                .copy_from_slice(&g_data[old_j * d_in..(old_j + 1) * d_in]);
            u_perm[new_j * d_in..(new_j + 1) * d_in]
                .copy_from_slice(&u_data[old_j * d_in..(old_j + 1) * d_in]);
        }
        let mut d_perm = vec![0u16; d_out * inter];
        for r in 0..d_out {
            let src_row = &d_data[r * inter..(r + 1) * inter];
            let dst_row = &mut d_perm[r * inter..(r + 1) * inter];
            for (new_j, &(old_j, _)) in scores.iter().enumerate() {
                dst_row[new_j] = src_row[old_j];
            }
        }
        let imp_perm = imp_down.filter(|v| v.len() == inter).map(|imp| {
            scores.iter().map(|&(old_j, _)| imp[old_j]).collect::<Vec<f64>>()
        });
        Some((
            LinearWeight::Bf16 { rows: inter, cols: d_in, data: g_perm },
            LinearWeight::Bf16 { rows: inter, cols: d_in, data: u_perm },
            LinearWeight::Bf16 { rows: d_out, cols: inter, data: d_perm },
            imp_perm,
        ))
    }

    /// Quantize a single BF16 `LinearWeight` according to `(k_bits, use_dot, qmax, group_size)`.
    pub fn quantize_bf16_htwist(
        w: &LinearWeight,
        k_bits: u8,
        use_dot: bool,
        qmax: i32,
        group_size: usize,
        seed: u64,
        allow_rht: bool,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_bf16_htwist_ex(
            w, k_bits, use_dot, qmax, group_size, seed, allow_rht, false, num_threads,
        )
    }

    /// Quantize a single BF16 `LinearWeight`, optionally using canonical periodic RHT-64
    /// (`TD_RHT64_SIGN_MASK`) for wire-level interoperability with `twindragon.cpp` GGUF files.
    pub fn quantize_bf16_htwist_ex(
        w: &LinearWeight,
        k_bits: u8,
        use_dot: bool,
        qmax: i32,
        group_size: usize,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_bf16_htwist_ex_imatrix(
            w, k_bits, use_dot, qmax, group_size, seed, allow_rht, canonical_rht64, None, num_threads,
        )
    }

    /// Quantize a single BF16 `LinearWeight` with optional diagonal importance matrix (`imatrix`)
    /// weighting (`None` = zero-calibration / data-free PTQ).
    pub fn quantize_bf16_htwist_ex_imatrix(
        w: &LinearWeight,
        k_bits: u8,
        use_dot: bool,
        qmax: i32,
        group_size: usize,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_bf16_htwist_impl(
            w, k_bits, use_dot, qmax, group_size, seed, allow_rht, canonical_rht64, imatrix,
            num_threads, false,
        )
    }

    /// Quantize to Twindragon-24 or Twindragon-600. Rows that are not a multiple of 256 fall back to
    /// H1- or H2-Twist outside GGUF.
    fn quantize_bf16_polytope_impl(
        w: &LinearWeight,
        k_bits: u8,
        qmax: i32,
        seed: u64,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
    ) -> LinearWeight {
        let (rows, cols) = (w.rows(), w.cols());
        if cols % 256 != 0 {
            let fallback_k = if k_bits == K_BITS_F24 { 1 } else { 2 };
            return Self::quantize_bf16_htwist_impl(
                w, fallback_k, true, qmax, 128, seed, true, canonical_rht64, imatrix, num_threads, false,
            );
        }
        let w_f32: Vec<f32> = match w {
            LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_to_f32(b)).collect(),
            _ => panic!("quantize_bf16_polytope requires Bf16 source weight"),
        };
        let signs = if canonical_rht64 {
            generate_rht_signs_from_mask64(cols, TD_RHT64_SIGN_MASK)
        } else {
            generate_rht_signs(cols, seed)
        };
        let lut: &[[i8; 4]] = if k_bits == K_BITS_F24 { &F24_LUT } else { &F600_LUT };
        let (indices, scales) = quantize_matrix_polytope_rtn_par(
            &w_f32, rows, cols, lut, &signs, imatrix.filter(|im| im.len() == cols),
            |v| f16_to_f32(f32_to_f16(v)), num_threads,
        );
        LinearWeight::HTwistDot {
            mat: HTwistGroupedDotMatrix::from_polytope_indices(
                &indices, rows, cols / 4, k_bits, 32, &scales, Some(signs), 64,
            ),
            qmax,
        }
    }

    fn quantize_bf16_oct15_impl(
        w: &LinearWeight,
        k_bits: u8,
        qmax: i32,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        num_threads: usize,
        use_pow2: bool,
    ) -> LinearWeight {
        let rows = w.rows();
        let cols = w.cols();
        if cols % 256 != 0 {
            let fallback_k = if k_bits == K_BITS_C2G_O15 { 2 } else { 3 };
            return Self::quantize_bf16_htwist_impl(
                w, fallback_k, true, qmax, 128, seed, allow_rht, canonical_rht64, None, num_threads, use_pow2,
            );
        }
        let w_f64: Vec<f64> = match w {
            LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_to_f32(b) as f64).collect(),
            _ => panic!("quantize_bf16_oct15 requires Bf16 source weight"),
        };
        let rht_bs = if allow_rht && cols % 64 == 0 { 64 } else { 0 };
        let fprofile = if k_bits == K_BITS_C2G_O15 {
            Fspec3Profile::C2gOct15
        } else {
            Fspec3Profile::C3gOct15
        };
        let mut cfg = Fspec3PtqConfig::new(fprofile);
        cfg.scale_mode = if use_pow2 {
            ScaleMode::GroupPowerOfTwo { group_size: 128 }
        } else {
            ScaleMode::GroupFloat { group_size: 128 }
        };
        cfg.incoherence = if rht_bs > 0 {
            if canonical_rht64 {
                IncoherenceMode::RightRhtPeriodic64 { mask: TD_RHT64_SIGN_MASK }
            } else {
                IncoherenceMode::RightRht { block_size: rht_bs, seed }
            }
        } else {
            IncoherenceMode::None
        };
        cfg.use_ldlq = false;
        let layer = quantize_matrix_fspec3_layer_par(&w_f64, rows, cols, None, &cfg, num_threads);
        let chunks = cols / 4;
        let pairs_per_row = chunks / 2;
        let mut pairs = Vec::with_capacity(rows * pairs_per_row);
        for r in 0..rows {
            let row_syms = &layer.symbols[r * chunks..(r + 1) * chunks];
            for p in 0..pairs_per_row {
                let packed = if k_bits == K_BITS_C2G_O15 {
                    pack_oct15_c2g_symbols(row_syms[2 * p], row_syms[2 * p + 1])
                } else {
                    pack_oct15_c3g_symbols(row_syms[2 * p], row_syms[2 * p + 1])
                };
                pairs.push(packed);
            }
        }
        let scales: Vec<f64> = if use_pow2 {
            layer.group_scales
        } else {
            layer
                .group_scales
                .iter()
                .map(|&s| f16_to_f32(f32_to_f16(s as f32)) as f64)
                .collect()
        };
        LinearWeight::HTwistDot {
            mat: HTwistGroupedDotMatrix::from_oct15_glued_pairs(
                &pairs,
                rows,
                chunks,
                k_bits,
                layer.group_chunks,
                &scales,
                layer.in_signs,
                rht_bs,
            ),
            qmax,
        }
    }

    fn quantize_bf16_htwist_impl(
        w: &LinearWeight,
        k_bits: u8,
        use_dot: bool,
        qmax: i32,
        group_size: usize,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
        use_pow2: bool,
    ) -> LinearWeight {
        let rows = w.rows();
        let cols = w.cols();
        let w_f64: Vec<f64> = match w {
            LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_to_f32(b) as f64).collect(),
            _ => panic!("quantize_bf16_htwist requires Bf16 source weight"),
        };
        let rht_bs = if allow_rht && cols % 64 == 0 { 64 } else { 0 };
        let req_group_size = if canonical_rht64 { 128 } else { group_size };
        let eff_group_size = resolve_group_size_for_cols(req_group_size, cols);
        let cfg = HTwistPtqConfig {
            k_bits,
            scale_mode: if use_pow2 {
                ScaleMode::GroupPowerOfTwo { group_size: eff_group_size }
            } else {
                ScaleMode::GroupFloat { group_size: eff_group_size }
            },
            incoherence: if rht_bs > 0 {
                if canonical_rht64 {
                    IncoherenceMode::RightRhtPeriodic64 { mask: TD_RHT64_SIGN_MASK }
                } else {
                    IncoherenceMode::RightRht { block_size: rht_bs, seed }
                }
            } else {
                IncoherenceMode::None
            },
            use_ldlq: false,
            hessian_damp: 0.01,
        };
        let layer = match imatrix {
            Some(imp) if imp.len() == cols => {
                quantize_matrix_htwist_imatrix_par(&w_f64, rows, cols, imp, &cfg, num_threads)
            }
            _ => quantize_matrix_htwist_par(&w_f64, rows, cols, None, &cfg, num_threads),
        };
        if use_dot {
            LinearWeight::HTwistDot {
                mat: HTwistGroupedDotMatrix::from_parts(
                    &layer.symbols,
                    rows,
                    cols / 4,
                    k_bits,
                    layer.group_chunks,
                    &layer.group_scales,
                    layer.in_signs,
                    rht_bs,
                ),
                qmax,
            }
        } else {
            LinearWeight::HTwist0Mul {
                mat: HTwistGroupedMatrix::from_parts(
                    &layer.symbols,
                    rows,
                    cols / 4,
                    k_bits,
                    layer.group_chunks,
                    &layer.group_scales,
                    layer.in_signs,
                    rht_bs,
                ),
                qmax,
            }
        }
    }

    /// Quantize a single BF16 `LinearWeight` using `profile` and role flags (`is_sensitive`, `is_expert_gu`, `is_expert_down`).
    pub fn quantize_bf16_linear(
        w: &LinearWeight,
        profile: QuantProfile,
        is_sensitive: bool,
        is_expert_gu: bool,
        is_expert_down: bool,
        seed: u64,
        allow_rht: bool,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_bf16_linear_ex(
            w,
            profile,
            is_sensitive,
            is_expert_gu,
            is_expert_down,
            seed,
            allow_rht,
            false,
            num_threads,
        )
    }

    /// Quantize a single BF16 `LinearWeight`, with optional canonical Twindragon-GGUF RHT-64 layout.
    pub fn quantize_bf16_linear_ex(
        w: &LinearWeight,
        profile: QuantProfile,
        is_sensitive: bool,
        is_expert_gu: bool,
        is_expert_down: bool,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_bf16_linear_ex_imatrix(
            w,
            profile,
            is_sensitive,
            is_expert_gu,
            is_expert_down,
            seed,
            allow_rht,
            canonical_rht64,
            None,
            num_threads,
        )
    }

    /// Quantize a single BF16 `LinearWeight`, with optional canonical GGUF layout and imatrix weighting.
    pub fn quantize_bf16_linear_ex_imatrix(
        w: &LinearWeight,
        profile: QuantProfile,
        is_sensitive: bool,
        is_expert_gu: bool,
        is_expert_down: bool,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_bf16_linear_impl(
            w, profile, is_sensitive, is_expert_gu, is_expert_down, seed, allow_rht,
            canonical_rht64, imatrix, num_threads, false,
        )
    }

    fn quantize_bf16_linear_impl(
        w: &LinearWeight,
        profile: QuantProfile,
        is_sensitive: bool,
        is_expert_gu: bool,
        is_expert_down: bool,
        seed: u64,
        allow_rht: bool,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
        use_pow2: bool,
    ) -> LinearWeight {
        if profile == QuantProfile::Bf16 {
            return w.clone();
        }
        // A GGUF row that is not a multiple of 256 stays in BF16 here; the writer stores it as Q8_0.
        if canonical_rht64 && profile != QuantProfile::Q4KM && w.cols() % 256 != 0 {
            return w.clone();
        }
        if profile == QuantProfile::Q4KM {
            let rows = w.rows();
            let cols = w.cols();
            let w_f64: Vec<f64> = match w {
                LinearWeight::Bf16 { data, .. } => data.iter().map(|&b| bf16_to_f32(b) as f64).collect(),
                _ => panic!("quantize_bf16_linear requires Bf16 source weight"),
            };
            return if is_sensitive {
                LinearWeight::Q6K(Q6KMatrix::quantize(&w_f64, rows, cols))
            } else {
                LinearWeight::Q4K(Q4KMatrix::quantize(&w_f64, rows, cols, imatrix))
            };
        }
        let (k_bits, use_dot, qmax, group_size) = match profile {
            QuantProfile::H4DotA7 => (4u8, true, 63, 128usize),
            QuantProfile::H4DotA8 => (4, true, 127, 128),
            QuantProfile::H4DotM => (4, true, 63, if is_sensitive { 32 } else { 128 }),
            QuantProfile::H45DotM | QuantProfile::H45DotMPlus => (if is_sensitive { 5 } else { 4 }, true, 63, 128),
            QuantProfile::H5Dot => (5, true, 63, 128),
            QuantProfile::H3Dot => (3, true, 63, 128),
            QuantProfile::H3DotG32 => (3, true, 63, 32),
            QuantProfile::H23Dot => (if is_sensitive { 3 } else { 2 }, true, 63, 128),
            QuantProfile::H2Dot => (2, true, 63, 128),
            QuantProfile::H2DotG32 => (2, true, 63, 32),
            QuantProfile::H4Nested => (4, true, 63, 128),
            QuantProfile::MoeH4 | QuantProfile::MoeH4Nested => {
                if is_expert_gu || is_expert_down { (4, true, 63, 128) } else { (5, true, 63, 128) }
            }
            QuantProfile::MoeH34 => {
                if is_expert_gu {
                    (3, true, 63, 128)
                } else if is_expert_down {
                    (4, true, 63, 128)
                } else {
                    (5, true, 63, 128)
                }
            }
            QuantProfile::MoeH3 => {
                if is_expert_gu || is_expert_down { (3, true, 63, 128) } else { (5, true, 63, 128) }
            }
            QuantProfile::MoeH3G32 => {
                if is_expert_gu || is_expert_down { (3, true, 63, 32) } else { (5, true, 63, 128) }
            }
            QuantProfile::MoeH23 => {
                if is_expert_gu {
                    (2, true, 63, 128)
                } else if is_expert_down {
                    (3, true, 63, 128)
                } else {
                    (5, true, 63, 128)
                }
            }
            QuantProfile::MoeH2 => {
                if is_expert_gu || is_expert_down { (2, true, 63, 128) } else { (5, true, 63, 128) }
            }
            QuantProfile::MoeH12 => {
                if is_expert_gu {
                    (1, true, 63, 128)
                } else if is_expert_down {
                    (2, true, 63, 128)
                } else {
                    (5, true, 63, 128)
                }
            }
            QuantProfile::MoeH1 => {
                if is_expert_gu || is_expert_down { (1, true, 63, 128) } else { (5, true, 63, 128) }
            }
            QuantProfile::MoeH34A4 => {
                if is_expert_gu {
                    (3, true, 63, 128)
                } else {
                    (4, true, 63, 128)
                }
            }
            QuantProfile::MoeH23A4 => {
                if is_expert_gu {
                    (2, true, 63, 128)
                } else if is_expert_down {
                    (3, true, 63, 128)
                } else {
                    (4, true, 63, 128)
                }
            }
            QuantProfile::H4ZeroMulA6 => (4, false, 31, 128),
            QuantProfile::H4ZeroMulA8 => (4, false, 127, 128),
            QuantProfile::H3ZeroMulA6 => (3, false, 31, 128),
            QuantProfile::H2ZeroMulA6 => (2, false, 31, 128),
            QuantProfile::H1Dot => (1, true, 63, 128),
            QuantProfile::Td24 => (K_BITS_F24, true, 63, 128),
            QuantProfile::Td600 => (K_BITS_F600, true, 63, 128),
            QuantProfile::MoeTd24 => {
                if is_expert_gu || is_expert_down { (K_BITS_F24, true, 63, 128) } else { (5, true, 63, 128) }
            }
            QuantProfile::MoeTd600 => {
                if is_expert_gu || is_expert_down { (K_BITS_F600, true, 63, 128) } else { (5, true, 63, 128) }
            }
            QuantProfile::C2gO15Dot => (K_BITS_C2G_O15, true, 63, 128),
            QuantProfile::C3gO15Dot => (K_BITS_C3G_O15, true, 63, 128),
            QuantProfile::MoeC2gO15 => {
                if is_expert_gu || is_expert_down { (K_BITS_C2G_O15, true, 63, 128) } else { (5, true, 63, 128) }
            }
            QuantProfile::MoeC3gO15 => {
                if is_expert_gu || is_expert_down { (K_BITS_C3G_O15, true, 63, 128) } else { (5, true, 63, 128) }
            }
            QuantProfile::Bf16 | QuantProfile::Q4KM => unreachable!(),
        };
        if k_bits == K_BITS_F24 || k_bits == K_BITS_F600 {
            return Self::quantize_bf16_polytope_impl(w, k_bits, qmax, seed, canonical_rht64, imatrix, num_threads);
        }
        if k_bits == K_BITS_C2G_O15 || k_bits == K_BITS_C3G_O15 {
            return Self::quantize_bf16_oct15_impl(
                w,
                k_bits,
                qmax,
                seed,
                allow_rht,
                canonical_rht64,
                num_threads,
                use_pow2,
            );
        }
        let eff_use_dot = if canonical_rht64 { true } else { use_dot };
        let use_nested_ptq = match profile {
            QuantProfile::H4Nested => k_bits == 4 && is_expert_gu || is_expert_down,
            QuantProfile::MoeH4Nested => k_bits == 4 && (is_expert_gu || is_expert_down),
            _ => false,
        };
        if use_nested_ptq && eff_use_dot {
            return Self::quantize_bf16_htwist_nested_impl(
                w,
                k_bits,
                &[(4, 0.70), (2, 0.30)],
                qmax,
                group_size,
                seed,
                allow_rht,
                canonical_rht64,
                imatrix,
                num_threads,
                use_pow2,
            );
        }
        Self::quantize_bf16_htwist_impl(
            w,
            k_bits,
            eff_use_dot,
            qmax,
            group_size,
            seed,
            allow_rht,
            canonical_rht64,
            imatrix,
            num_threads,
            use_pow2,
        )
    }

    /// Quantize a single `TransformerLayer` (Dense or MoE); parallelizes across experts for MoE layers!
    pub fn quantize_layer_bf16(
        src: &TransformerLayer,
        l: usize,
        num_layers: usize,
        profile: QuantProfile,
        num_threads: usize,
    ) -> TransformerLayer {
        Self::quantize_layer_bf16_ex_imatrix(src, l, num_layers, profile, false, None, num_threads)
    }

    /// Quantize a single `TransformerLayer`, optionally with canonical Twindragon-GGUF RHT-64 layout.
    pub fn quantize_layer_bf16_ex(
        src: &TransformerLayer,
        l: usize,
        num_layers: usize,
        profile: QuantProfile,
        canonical_rht64: bool,
        num_threads: usize,
    ) -> TransformerLayer {
        Self::quantize_layer_bf16_ex_imatrix(
            src, l, num_layers, profile, canonical_rht64, None, num_threads,
        )
    }

    /// Quantize a single `TransformerLayer` with optional canonical GGUF layout and `ImatrixTable`.
    pub fn quantize_layer_bf16_ex_imatrix(
        src: &TransformerLayer,
        l: usize,
        num_layers: usize,
        profile: QuantProfile,
        canonical_rht64: bool,
        imatrix: Option<&crate::gguf::ImatrixTable>,
        num_threads: usize,
    ) -> TransformerLayer {
        Self::quantize_layer_bf16_impl(
            src, l, num_layers, profile, canonical_rht64, imatrix, num_threads, false,
        )
    }

    fn quantize_layer_bf16_impl(
        src: &TransformerLayer,
        l: usize,
        num_layers: usize,
        profile: QuantProfile,
        canonical_rht64: bool,
        imatrix: Option<&crate::gguf::ImatrixTable>,
        num_threads: usize,
        use_pow2: bool,
    ) -> TransformerLayer {
        let base = (l as u64 + 1) * 1009;
        let sensitive_down = if profile == QuantProfile::H45DotMPlus {
            true
        } else {
            l % 2 == 0 || l < num_layers / 8 || l >= 7 * num_layers / 8
        };
        let q_lin = |w: &LinearWeight,
                     sens: bool,
                     eg: bool,
                     ed: bool,
                     seed: u64,
                     imp: Option<&[f64]>,
                     nt: usize| {
            Self::quantize_bf16_linear_impl(
                w, profile, sens, eg, ed, seed, true, canonical_rht64, imp, nt, use_pow2,
            )
        };
        let look2d = |gguf_sub: &str, hf_sub: &str, cols: usize| {
            imatrix.and_then(|im| {
                im.lookup_2d(
                    &format!("blk.{l}.{gguf_sub}.weight"),
                    &format!("model.layers.{l}.{hf_sub}.weight"),
                    cols,
                )
            })
        };

        let mlp = match &src.mlp {
            LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                let imp_g = look2d("ffn_gate", "mlp.gate_proj", gate_proj.cols());
                let imp_u = look2d("ffn_up", "mlp.up_proj", up_proj.cols());
                let imp_d = look2d("ffn_down", "mlp.down_proj", down_proj.cols());
                if profile == QuantProfile::H4Nested {
                    if let Some((gp, up, dp, imp_dp)) =
                        Self::permute_swiglu_bf16_triple(gate_proj, up_proj, down_proj, imp_d)
                    {
                        LayerMlp::Dense {
                            gate_proj: q_lin(&gp, false, true, false, base + 5, imp_g, num_threads),
                            up_proj: q_lin(&up, false, true, false, base + 5, imp_u, num_threads),
                            down_proj: q_lin(
                                &dp,
                                false,
                                false,
                                true,
                                base + 7,
                                imp_dp.as_deref(),
                                num_threads,
                            ),
                        }
                    } else {
                        LayerMlp::Dense {
                            gate_proj: q_lin(gate_proj, false, true, false, base + 5, imp_g, num_threads),
                            up_proj: q_lin(up_proj, false, true, false, base + 5, imp_u, num_threads),
                            down_proj: q_lin(down_proj, false, false, true, base + 7, imp_d, num_threads),
                        }
                    }
                } else {
                    LayerMlp::Dense {
                        gate_proj: q_lin(gate_proj, false, false, false, base + 5, imp_g, num_threads),
                        up_proj: q_lin(up_proj, false, false, false, base + 5, imp_u, num_threads),
                        down_proj: q_lin(
                            down_proj,
                            sensitive_down,
                            false,
                            false,
                            base + 7,
                            imp_d,
                            num_threads,
                        ),
                    }
                }
            }
            LayerMlp::Moe(moe) => {
                // Parallelize across experts so 64-128 expert MoE layers quantize in <1s/layer!
                let n_exp = moe.experts.len();
                let threads = num_threads.max(1).min(n_exp.max(1));
                let mut q_experts: Vec<Option<ExpertMlp>> = vec![None; n_exp];
                let do_nested_perm = matches!(profile, QuantProfile::H4Nested | QuantProfile::MoeH4Nested);
                std::thread::scope(|s| {
                    let per = (n_exp + threads - 1) / threads;
                    let mut rem = q_experts.as_mut_slice();
                    for t in 0..threads {
                        let e0 = t * per;
                        if e0 >= n_exp {
                            break;
                        }
                        let e1 = (e0 + per).min(n_exp);
                        let (chunk, rest) = rem.split_at_mut(e1 - e0);
                        rem = rest;
                        let src_exps = &moe.experts[e0..e1];
                        s.spawn(move || {
                            for (i, exp) in src_exps.iter().enumerate() {
                                let e_idx = e0 + i;
                                let imp_g = imatrix.and_then(|im| {
                                    im.lookup_moe_expert(l, e_idx, "gate", "gate_proj", exp.gate_proj.cols())
                                });
                                let imp_u = imatrix.and_then(|im| {
                                    im.lookup_moe_expert(l, e_idx, "up", "up_proj", exp.up_proj.cols())
                                });
                                let imp_d = imatrix.and_then(|im| {
                                    im.lookup_moe_expert(l, e_idx, "down", "down_proj", exp.down_proj.cols())
                                });
                                if do_nested_perm {
                                    if let Some((gp, up, dp, imp_dp)) = Self::permute_swiglu_bf16_triple(
                                        &exp.gate_proj,
                                        &exp.up_proj,
                                        &exp.down_proj,
                                        imp_d,
                                    ) {
                                        chunk[i] = Some(ExpertMlp {
                                            gate_proj: q_lin(&gp, false, true, false, base + 5, imp_g, 1),
                                            up_proj: q_lin(&up, false, true, false, base + 5, imp_u, 1),
                                            down_proj: q_lin(
                                                &dp,
                                                sensitive_down,
                                                false,
                                                true,
                                                base + 100 + e_idx as u64,
                                                imp_dp.as_deref(),
                                                1,
                                            ),
                                        });
                                        continue;
                                    }
                                }
                                chunk[i] = Some(ExpertMlp {
                                    gate_proj: q_lin(&exp.gate_proj, false, true, false, base + 5, imp_g, 1),
                                    up_proj: q_lin(&exp.up_proj, false, true, false, base + 5, imp_u, 1),
                                    down_proj: q_lin(
                                        &exp.down_proj,
                                        sensitive_down,
                                        false,
                                        true,
                                        base + 100 + e_idx as u64,
                                        imp_d,
                                        1,
                                    ),
                                });
                            }
                        });
                    }
                });
                let experts: Vec<ExpertMlp> = q_experts.into_iter().map(|o| o.unwrap()).collect();
                let shared_expert = moe.shared_expert.as_ref().map(|sh| {
                    Box::new(ExpertMlp {
                        gate_proj: q_lin(
                            &sh.gate_proj,
                            true,
                            false,
                            false,
                            base + 5,
                            look2d("ffn_gate_shexp", "mlp.shared_expert.gate_proj", sh.gate_proj.cols()),
                            num_threads,
                        ),
                        up_proj: q_lin(
                            &sh.up_proj,
                            true,
                            false,
                            false,
                            base + 5,
                            look2d("ffn_up_shexp", "mlp.shared_expert.up_proj", sh.up_proj.cols()),
                            num_threads,
                        ),
                        down_proj: q_lin(
                            &sh.down_proj,
                            true,
                            false,
                            false,
                            base + 8,
                            look2d("ffn_down_shexp", "mlp.shared_expert.down_proj", sh.down_proj.cols()),
                            num_threads,
                        ),
                    })
                });
                LayerMlp::Moe(MoeBlock {
                    router_gate: moe.router_gate.clone(),
                    num_experts: moe.num_experts,
                    top_k: moe.top_k,
                    norm_topk_prob: moe.norm_topk_prob,
                    experts,
                    shared_expert,
                    shared_expert_gate: moe.shared_expert_gate.clone(),
                    router_scale: moe.router_scale.clone(),
                    per_expert_scale: moe.per_expert_scale.clone(),
                })
            }
        };

        let v_proj = if src.attention_k_eq_v || src.v_proj.rows() == 0 || src.v_proj.cols() == 0 {
            src.v_proj.clone()
        } else {
            q_lin(
                &src.v_proj,
                sensitive_down,
                false,
                false,
                base + 1,
                look2d("attn_v", "self_attn.v_proj", src.v_proj.cols()),
                num_threads,
            )
        };
        let attn_gate_proj = src.attn_gate_proj.as_ref().map(|gp| {
            q_lin(
                gp,
                false,
                false,
                false,
                base + 3,
                look2d("attn_gate", "self_attn.gate_proj", gp.cols()),
                num_threads,
            )
        });

        TransformerLayer {
            input_norm: src.input_norm.clone(),
            post_attn_norm: src.post_attn_norm.clone(),
            q_norm: src.q_norm.clone(),
            k_norm: src.k_norm.clone(),
            v_norm: src.v_norm.clone(),
            v_norm_no_scale: src.v_norm_no_scale,
            attention_k_eq_v: src.attention_k_eq_v,
            q_proj: q_lin(
                &src.q_proj,
                false,
                false,
                false,
                base + 1,
                look2d("attn_q", "self_attn.q_proj", src.q_proj.cols()),
                num_threads,
            ),
            k_proj: q_lin(
                &src.k_proj,
                false,
                false,
                false,
                base + 1,
                look2d("attn_k", "self_attn.k_proj", src.k_proj.cols()),
                num_threads,
            ),
            v_proj,
            q_bias: src.q_bias.clone(),
            k_bias: src.k_bias.clone(),
            v_bias: src.v_bias.clone(),
            attn_gate_proj,
            attn_gate_bias: src.attn_gate_bias.clone(),
            o_proj: q_lin(
                &src.o_proj,
                false,
                false,
                false,
                base + 4,
                look2d("attn_output", "self_attn.o_proj", src.o_proj.cols()),
                num_threads,
            ),
            pre_ff_norm: src.pre_ff_norm.clone(),
            pre_ff_norm_2: src.pre_ff_norm_2.clone(),
            post_ff_norm: src.post_ff_norm.clone(),
            post_ff_norm_1: src.post_ff_norm_1.clone(),
            post_ff_norm_2: src.post_ff_norm_2.clone(),
            layer_scalar: src.layer_scalar,
            mlp,
        }
    }

    /// Quantize `lm_head` (without RHT for `.fspr` so tied embeddings decode in `< 0.5 µs`).
    pub fn quantize_lm_head_bf16(
        lm_head: &LinearWeight,
        profile: QuantProfile,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_lm_head_bf16_ex_imatrix(lm_head, profile, false, None, num_threads)
    }

    /// Quantize `lm_head`, optionally with canonical Twindragon-GGUF RHT-64 layout (`TD_H4`/`TD_H5`).
    pub fn quantize_lm_head_bf16_ex(
        lm_head: &LinearWeight,
        profile: QuantProfile,
        canonical_rht64: bool,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_lm_head_bf16_ex_imatrix(lm_head, profile, canonical_rht64, None, num_threads)
    }

    /// Quantize `lm_head` with optional canonical GGUF layout and imatrix weighting.
    pub fn quantize_lm_head_bf16_ex_imatrix(
        lm_head: &LinearWeight,
        profile: QuantProfile,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
    ) -> LinearWeight {
        Self::quantize_lm_head_bf16_impl(lm_head, profile, canonical_rht64, imatrix, num_threads, false)
    }

    fn quantize_lm_head_bf16_impl(
        lm_head: &LinearWeight,
        profile: QuantProfile,
        canonical_rht64: bool,
        imatrix: Option<&[f64]>,
        num_threads: usize,
        use_pow2: bool,
    ) -> LinearWeight {
        let allow_rht = canonical_rht64;
        if canonical_rht64 && profile != QuantProfile::Q4KM && lm_head.cols() % 256 != 0 {
            return lm_head.clone();
        }
        match profile {
            QuantProfile::Bf16 => lm_head.clone(),
            QuantProfile::Q4KM => Self::quantize_bf16_linear_impl(
                lm_head, profile, true, false, false, 0, false, false, imatrix, num_threads, use_pow2,
            ),
            QuantProfile::H4DotA7
            | QuantProfile::H4DotA8
            | QuantProfile::H4DotM
            | QuantProfile::H4Nested => {
                Self::quantize_bf16_linear_impl(
                    lm_head, profile, false, false, false, 0, allow_rht, canonical_rht64, imatrix, num_threads, use_pow2,
                )
            }
            QuantProfile::H45DotM
            | QuantProfile::H45DotMPlus
            | QuantProfile::H5Dot
            | QuantProfile::MoeH4
            | QuantProfile::MoeH4Nested
            | QuantProfile::MoeH34
            | QuantProfile::MoeH3
            | QuantProfile::MoeH3G32
            | QuantProfile::MoeH23
            | QuantProfile::MoeH2
            | QuantProfile::MoeH12
            | QuantProfile::MoeH1
            | QuantProfile::MoeH34A4
            | QuantProfile::MoeH23A4
            | QuantProfile::MoeTd24
            | QuantProfile::MoeTd600
            | QuantProfile::MoeC2gO15
            | QuantProfile::MoeC3gO15 => Self::quantize_bf16_linear_impl(
                lm_head, profile, true, false, false, 0, allow_rht, canonical_rht64, imatrix, num_threads, use_pow2,
            ),
            QuantProfile::H3Dot
            | QuantProfile::H3DotG32
            | QuantProfile::H23Dot
            | QuantProfile::H2Dot
            | QuantProfile::H2DotG32
            | QuantProfile::H1Dot
            | QuantProfile::Td24
            | QuantProfile::Td600
            | QuantProfile::C2gO15Dot
            | QuantProfile::C3gO15Dot => Self::quantize_bf16_htwist_impl(
                lm_head,
                5,
                true,
                63,
                128,
                0,
                allow_rht,
                canonical_rht64,
                imatrix,
                num_threads,
                use_pow2,
            ),
            _ => Self::quantize_bf16_htwist_impl(
                lm_head,
                4,
                canonical_rht64,
                if canonical_rht64 { 63 } else { 31 },
                128,
                0,
                allow_rht,
                canonical_rht64,
                imatrix,
                num_threads,
                use_pow2,
            ),
        }
    }

    /// Quantize a loaded BF16 `RuntimeModel` into the requested `QuantProfile` (Dense or MoE).
    pub fn quantize_from_bf16(&self, profile: QuantProfile, num_threads: usize) -> Self {
        self.quantize_from_bf16_impl(profile, num_threads, false)
    }

    fn quantize_from_bf16_impl(&self, profile: QuantProfile, num_threads: usize, use_pow2: bool) -> Self {
        if profile == QuantProfile::Bf16 {
            return RuntimeModel {
                cfg: self.cfg.clone(),
                embed_bf16: self.embed_bf16.clone(),
                lm_head: self.lm_head.clone(),
                final_norm: self.final_norm.clone(),
                layers: self.layers.clone(),
                rope_cos: self.rope_cos.clone(),
                rope_sin: self.rope_sin.clone(),
                global_rope_cos: self.global_rope_cos.clone(),
                global_rope_sin: self.global_rope_sin.clone(),
                scalable_softmax_lut: self.scalable_softmax_lut.clone(),
                max_seq: self.max_seq,
                nested_cpu_mode: NestedCpuMode::Off,
                split_plane: None,
            };
        }

        let mut layers = Vec::with_capacity(self.layers.len());
        for (l, src) in self.layers.iter().enumerate() {
            layers.push(Self::quantize_layer_bf16_impl(
                src, l, self.layers.len(), profile, false, None, num_threads, use_pow2,
            ));
        }

        let lm_head = Self::quantize_lm_head_bf16_impl(&self.lm_head, profile, false, None, num_threads, use_pow2);
        let embed_bf16 = if self.embed_bf16.is_none() {
            match &lm_head {
                LinearWeight::Bf16 { .. } | LinearWeight::HTwistDot { .. } => None,
                _ => match &self.lm_head {
                    LinearWeight::Bf16 { data, .. } => Some(data.clone()),
                    _ => None,
                },
            }
        } else {
            self.embed_bf16.clone()
        };

        RuntimeModel {
            cfg: self.cfg.clone(),
            embed_bf16,
            lm_head,
            final_norm: self.final_norm.clone(),
            layers,
            rope_cos: self.rope_cos.clone(),
            rope_sin: self.rope_sin.clone(),
            global_rope_cos: self.global_rope_cos.clone(),
            global_rope_sin: self.global_rope_sin.clone(),
            scalable_softmax_lut: self.scalable_softmax_lut.clone(),
            max_seq: self.max_seq,
            nested_cpu_mode: NestedCpuMode::Off,
            split_plane: None,
        }
    }

    /// Build a fast synthetic `RuntimeModel` directly in `QuantProfile` (for end-to-end runtime
    /// benchmarks and unit tests without needing external weights downloaded!).
    pub fn new_synthetic(cfg: ModelConfig, max_seq: usize, profile: QuantProfile, seed: u64) -> Self {
        let mut st = seed;
        let mut next_u64 = || -> u64 {
            st = st.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = st;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };

        let embed_raw: Vec<u16> = (0..cfg.vocab_size * cfg.hidden_size)
            .map(|_| f32_to_bf16(((next_u64() % 200) as f32 - 100.0) * 0.002))
            .collect();
        let lm_head = LinearWeight::Bf16 {
            rows: cfg.vocab_size,
            cols: cfg.hidden_size,
            data: embed_raw,
        };
        let final_norm = vec![1.0f32; cfg.hidden_size];

        let mut make_lin = |rows: usize, cols: usize, is_sensitive: bool| -> LinearWeight {
            match profile {
                QuantProfile::Bf16 => {
                    let data: Vec<u16> = (0..rows * cols)
                        .map(|_| f32_to_bf16(((next_u64() % 200) as f32 - 100.0) * 0.001))
                        .collect();
                    LinearWeight::Bf16 { rows, cols, data }
                }
                QuantProfile::Q4KM => {
                    let w: Vec<f64> = (0..rows * cols)
                        .map(|i| (((i * 37 + 11) % 97) as f64 - 48.0) * 0.0005)
                        .collect();
                    if is_sensitive {
                        LinearWeight::Q6K(Q6KMatrix::quantize(&w, rows, cols))
                    } else {
                        LinearWeight::Q4K(Q4KMatrix::quantize(&w, rows, cols, None))
                    }
                }
                QuantProfile::H4DotA7
                | QuantProfile::H4DotA8
                | QuantProfile::H4DotM
                | QuantProfile::H45DotM
                | QuantProfile::H45DotMPlus
                | QuantProfile::H5Dot
                | QuantProfile::H3Dot
                | QuantProfile::H3DotG32
                | QuantProfile::H23Dot
                | QuantProfile::H2Dot
                | QuantProfile::H2DotG32
                | QuantProfile::H4Nested
                | QuantProfile::MoeH4
                | QuantProfile::MoeH4Nested
                | QuantProfile::MoeH34
                | QuantProfile::MoeH3
                | QuantProfile::MoeH3G32
                | QuantProfile::MoeH23
                | QuantProfile::MoeH2
                | QuantProfile::MoeH12
                | QuantProfile::MoeH1
                | QuantProfile::MoeH34A4
                | QuantProfile::MoeH23A4
                | QuantProfile::H4ZeroMulA6
                | QuantProfile::H4ZeroMulA8
                | QuantProfile::H3ZeroMulA6
                | QuantProfile::H2ZeroMulA6
                | QuantProfile::H1Dot
                | QuantProfile::Td24
                | QuantProfile::Td600
                | QuantProfile::MoeTd24
                | QuantProfile::MoeTd600
                | QuantProfile::C2gO15Dot
                | QuantProfile::C3gO15Dot
                | QuantProfile::MoeC2gO15
                | QuantProfile::MoeC3gO15 => {
                    let (k_bits, use_dot, qmax, grp_ch) = match profile {
                        QuantProfile::H4DotA7 => (4u8, true, 63, 32usize),
                        QuantProfile::H4DotA8 => (4, true, 127, 32),
                        QuantProfile::H4DotM => (4, true, 63, if is_sensitive { 8 } else { 32 }),
                        QuantProfile::H45DotM | QuantProfile::H45DotMPlus => {
                            (if is_sensitive { 5 } else { 4 }, true, 63, 32)
                        }
                        QuantProfile::H5Dot => (5, true, 63, 32),
                        QuantProfile::H3Dot => (3, true, 63, 32),
                        QuantProfile::H3DotG32 => (3, true, 63, 8),
                        QuantProfile::H23Dot => (if is_sensitive { 3 } else { 2 }, true, 63, 32),
                        QuantProfile::H2Dot => (2, true, 63, 32),
                        QuantProfile::H2DotG32 => (2, true, 63, 8),
                        QuantProfile::H4Nested => (4, true, 63, 32),
                        QuantProfile::MoeH4 | QuantProfile::MoeH4Nested => (if is_sensitive { 5 } else { 4 }, true, 63, 32),
                        QuantProfile::MoeH34 => (if is_sensitive { 4 } else { 3 }, true, 63, 32),
                        QuantProfile::MoeH3 => (3, true, 63, 32),
                        QuantProfile::MoeH3G32 => (3, true, 63, 8),
                        QuantProfile::MoeH23 => (if is_sensitive { 3 } else { 2 }, true, 63, 32),
                        QuantProfile::MoeH2 => (if is_sensitive { 5 } else { 2 }, true, 63, 32),
                        QuantProfile::MoeH12 => (if is_sensitive { 2 } else { 1 }, true, 63, 32),
                        QuantProfile::MoeH1 => (if is_sensitive { 5 } else { 1 }, true, 63, 32),
                        QuantProfile::MoeH34A4 => (if is_sensitive { 4 } else { 3 }, true, 63, 32),
                        QuantProfile::MoeH23A4 => (if is_sensitive { 3 } else { 2 }, true, 63, 32),
                        QuantProfile::H4ZeroMulA6 => (4, false, 31, 32),
                        QuantProfile::H4ZeroMulA8 => (4, false, 127, 32),
                        QuantProfile::H3ZeroMulA6 => (3, false, 31, 32),
                        QuantProfile::H2ZeroMulA6 => (2, false, 31, 32),
                        QuantProfile::H1Dot => (1, true, 63, 32),
                        QuantProfile::Td24 => (K_BITS_F24, true, 63, 32),
                        QuantProfile::Td600 => (K_BITS_F600, true, 63, 32),
                        QuantProfile::MoeTd24 => (if is_sensitive { 5 } else { K_BITS_F24 }, true, 63, 32),
                        QuantProfile::MoeTd600 => (if is_sensitive { 5 } else { K_BITS_F600 }, true, 63, 32),
                        QuantProfile::C2gO15Dot => (K_BITS_C2G_O15, true, 63, 32),
                        QuantProfile::C3gO15Dot => (K_BITS_C3G_O15, true, 63, 32),
                        QuantProfile::MoeC2gO15 => (if is_sensitive { 5 } else { K_BITS_C2G_O15 }, true, 63, 32),
                        QuantProfile::MoeC3gO15 => (if is_sensitive { 5 } else { K_BITS_C3G_O15 }, true, 63, 32),
                        _ => unreachable!(),
                    };
                    let chunks = cols / 4;
                    let group_chunks = (resolve_group_size_for_cols(grp_ch * 4, cols) / 4).min(chunks);
                    let num_groups = chunks / group_chunks;
                    if k_bits == K_BITS_F24 || k_bits == K_BITS_F600 {
                        let n = if k_bits == K_BITS_F24 { 64 } else { 256 };
                        let idx: Vec<u8> = (0..rows * chunks).map(|_| (next_u64() % n) as u8).collect();
                        let s_f16 = f16_to_f32(f32_to_f16(0.0015)) as f64;
                        let scales = vec![s_f16; rows * num_groups];
                        return LinearWeight::HTwistDot {
                            mat: HTwistGroupedDotMatrix::from_polytope_indices(
                                &idx, rows, chunks, k_bits, group_chunks, &scales, None, 0,
                            ),
                            qmax,
                        };
                    }
                    if k_bits == K_BITS_C2G_O15 || k_bits == K_BITS_C3G_O15 {
                        let pairs_per_row = chunks / 2;
                        let mut pairs = Vec::with_capacity(rows * pairs_per_row);
                        for _ in 0..(rows * pairs_per_row) {
                            let r = next_u64();
                            let h0 = (r % 121) as u8;
                            let h1 = ((r >> 8) % 121) as u8;
                            let d0 = ((r >> 16) & 3) as u8;
                            let p = if k_bits == K_BITS_C2G_O15 {
                                pack_oct15_c2g_pair(h0, h1, d0, ((r >> 18) & 3) as u8, ((r >> 20) & 3) as u8)
                            } else {
                                pack_oct15_c3g_pair(h0, h1, d0, ((r >> 18) & 15) as u8, ((r >> 22) & 15) as u8)
                            };
                            pairs.push(p);
                        }
                        let s_f16 = f16_to_f32(f32_to_f16(0.0015)) as f64;
                        let scales = vec![s_f16; rows * num_groups];
                        return LinearWeight::HTwistDot {
                            mat: HTwistGroupedDotMatrix::from_oct15_glued_pairs(
                                &pairs, rows, chunks, k_bits, group_chunks, &scales, None, 0,
                            ),
                            qmax,
                        };
                    }
                    let max_odd = (1i32 << k_bits) - 1;
                    let levels = 1u64 << k_bits;
                    let mut syms = Vec::with_capacity(rows * chunks);
                    for _ in 0..(rows * chunks) {
                        let r = next_u64();
                        let q = [
                            2 * (((r) % levels) as i32) - max_odd,
                            2 * (((r >> 8) % levels) as i32) - max_odd,
                            2 * (((r >> 16) % levels) as i32) - max_odd,
                            2 * (((r >> 24) % levels) as i32) - max_odd,
                        ];
                        let tw = ((r >> 32) & 1) as u8;
                        syms.push(HTwistSymbol::from_odd_coords(q, tw, k_bits));
                    }
                    let s_f16 = f16_to_f32(f32_to_f16(0.002)) as f64;
                    let scales = vec![s_f16; rows * num_groups];
                    if use_dot && (group_chunks == 32 || group_chunks == 16 || group_chunks == 8) {
                        LinearWeight::HTwistDot {
                            mat: HTwistGroupedDotMatrix::from_parts(
                                &syms, rows, chunks, k_bits, group_chunks, &scales, None, 0,
                            ),
                            qmax,
                        }
                    } else {
                        LinearWeight::HTwist0Mul {
                            mat: HTwistGroupedMatrix::from_parts(
                                &syms, rows, chunks, k_bits, group_chunks, &scales, None, 0,
                            ),
                            qmax,
                        }
                    }
                }
            }
        };

        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let moe_inter = cfg.expert_inter();
        let is_gemma4 = matches!(cfg.model_arch, ModelArch::Gemma4 | ModelArch::Gemma4Unified);
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let sens = l % 4 == 0 || l + 1 == cfg.num_hidden_layers;
            let hd = cfg.layer_head_dim(l);
            let qd = cfg.layer_q_dim(l);
            let kvd = cfg.layer_kv_dim(l);
            let attention_k_eq_v = cfg.layer_uses_k_eq_v(l);
            let q_proj = make_lin(qd, d, false);
            let k_proj = make_lin(kvd, d, false);
            let v_proj = if attention_k_eq_v {
                LinearWeight::Bf16 {
                    rows: 0,
                    cols: 0,
                    data: Vec::new(),
                }
            } else {
                make_lin(kvd, d, l == 0)
            };
            let o_proj = make_lin(d, qd, false);
            let attn_gate_proj = if cfg.has_attn_gate {
                Some(make_lin(qd, d, false))
            } else {
                None
            };
            let attn_gate_bias = if cfg.has_attn_gate {
                Some(vec![0.0f32; qd])
            } else {
                None
            };
            let mlp = if cfg.layer_is_moe(l) {
                let mut router_gate = Vec::with_capacity(cfg.num_experts * d);
                for idx in 0..(cfg.num_experts * d) {
                    let v = (((idx.wrapping_mul(6364136223846793005).wrapping_add(l * 97 + 13) >> 32) % 200) as f32 - 100.0) * 0.005;
                    router_gate.push(v);
                }
                let mut experts = Vec::with_capacity(cfg.num_experts);
                for _ in 0..cfg.num_experts {
                    experts.push(ExpertMlp {
                        gate_proj: make_lin(moe_inter, d, false),
                        up_proj: make_lin(moe_inter, d, false),
                        down_proj: make_lin(d, moe_inter, sens),
                    });
                }
                let shared_expert = if cfg.has_parallel_dense_moe && inter > 0 {
                    Some(Box::new(ExpertMlp {
                        gate_proj: make_lin(inter, d, false),
                        up_proj: make_lin(inter, d, false),
                        down_proj: make_lin(d, inter, sens),
                    }))
                } else {
                    None
                };
                LayerMlp::Moe(MoeBlock {
                    router_gate,
                    num_experts: cfg.num_experts,
                    top_k: cfg.num_experts_per_tok,
                    norm_topk_prob: cfg.norm_topk_prob,
                    experts,
                    shared_expert,
                    shared_expert_gate: None,
                    router_scale: if is_gemma4 { Some(vec![1.0f32; d]) } else { None },
                    per_expert_scale: if is_gemma4 { Some(vec![1.0f32; cfg.num_experts]) } else { None },
                })
            } else {
                LayerMlp::Dense {
                    gate_proj: make_lin(inter, d, false),
                    up_proj: make_lin(inter, d, false),
                    down_proj: make_lin(d, inter, sens),
                }
            };
            layers.push(TransformerLayer {
                input_norm: vec![1.0f32; d],
                post_attn_norm: vec![1.0f32; d],
                q_norm: Some(vec![1.0f32; hd]),
                k_norm: Some(vec![1.0f32; hd]),
                v_norm: None,
                v_norm_no_scale: is_gemma4,
                attention_k_eq_v,
                q_proj,
                k_proj,
                v_proj,
                q_bias: None,
                k_bias: None,
                v_bias: None,
                attn_gate_proj,
                attn_gate_bias,
                o_proj,
                pre_ff_norm: if is_gemma4 { Some(vec![1.0f32; d]) } else { None },
                pre_ff_norm_2: if is_gemma4 && cfg.has_parallel_dense_moe {
                    Some(vec![1.0f32; d])
                } else {
                    None
                },
                post_ff_norm: if is_gemma4 { Some(vec![1.0f32; d]) } else { None },
                post_ff_norm_1: if is_gemma4 && cfg.has_parallel_dense_moe {
                    Some(vec![1.0f32; d])
                } else {
                    None
                },
                post_ff_norm_2: if is_gemma4 && cfg.has_parallel_dense_moe {
                    Some(vec![1.0f32; d])
                } else {
                    None
                },
                layer_scalar: if is_gemma4 { Some(1.0f32) } else { None },
                mlp,
            });
        }

        let (rope_cos, rope_sin) =
            build_rope_tables_scaled(max_seq, cfg.head_dim, cfg.rope_theta, &cfg.rope_scaling);
        let (global_rope_cos, global_rope_sin, scalable_softmax_lut) =
            Self::build_aux_tables(&cfg, max_seq);
        Self {
            cfg,
            embed_bf16: None,
            lm_head,
            final_norm,
            layers,
            rope_cos,
            rope_sin,
            global_rope_cos,
            global_rope_sin,
            scalable_softmax_lut,
            max_seq,
            nested_cpu_mode: NestedCpuMode::Off,
            split_plane: None,
        }
    }

    /// Convert all eligible `H4` (`k_bits == 4`, `group_size == 128`, `rows % 4 == 0`, `cols % 256 == 0`)
    /// MLP / MoE expert projections in-place into zero-bloat `2+2`-bit `HTwistNestedSoa` matrices
    /// and activate `mode` for CPU inference! Returns the number of matrices converted.
    pub fn enable_nested_cpu_inplace(&mut self, mode: NestedCpuMode, num_threads: usize) -> usize {
        self.nested_cpu_mode = mode;
        if mode == NestedCpuMode::Off {
            return 0;
        }
        fn try_convert_one(w: &mut LinearWeight) -> bool {
            let converted = match w {
                LinearWeight::HTwistDot { mat, qmax }
                    if mat.mat.k_bits == 4
                        && mat.group_chunks == 32
                        && mat.mat.rows % 4 == 0
                        && (mat.mat.chunks * 4) % 256 == 0 =>
                {
                    HTwistNestedSoaMatrix::from_grouped_dot(mat)
                        .ok()
                        .map(|soa| LinearWeight::HTwistNestedSoa {
                            mat: Box::new(soa),
                            qmax: *qmax,
                        })
                }
                LinearWeight::HTwistNestedSoa { .. } => return true,
                _ => None,
            };
            if let Some(new_w) = converted {
                *w = new_w;
                true
            } else {
                false
            }
        }

        fn is_eligible(w: &LinearWeight) -> bool {
            match w {
                LinearWeight::HTwistNestedSoa { .. } => true,
                LinearWeight::HTwistDot { mat, .. } => {
                    mat.mat.k_bits == 4
                        && mat.group_chunks == 32
                        && mat.mat.rows % 4 == 0
                        && (mat.mat.chunks * 4) % 256 == 0
                }
                _ => false,
            }
        }

        let mut total = 0usize;
        let threads = num_threads.max(1);
        for layer in &mut self.layers {
            match &mut layer.mlp {
                LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                    // Only convert the triple if all 3 projections are eligible!
                    let ok = is_eligible(gate_proj) && is_eligible(up_proj) && is_eligible(down_proj);
                    if ok {
                        total += usize::from(try_convert_one(gate_proj));
                        total += usize::from(try_convert_one(up_proj));
                        total += usize::from(try_convert_one(down_proj));
                    }
                }
                LayerMlp::Moe(moe) => {
                    let n_exp = moe.experts.len();
                    let t_cnt = threads.min(n_exp.max(1));
                    let per = (n_exp + t_cnt - 1) / t_cnt;
                    let counts = std::sync::atomic::AtomicUsize::new(0);
                    let counts_ref = &counts;
                    std::thread::scope(|s| {
                        let mut rem = moe.experts.as_mut_slice();
                        for _ in 0..t_cnt {
                            if rem.is_empty() {
                                break;
                            }
                            let take = rem.len().min(per);
                            let (chunk, next) = rem.split_at_mut(take);
                            rem = next;
                            s.spawn(move || {
                                let mut local = 0usize;
                                for exp in chunk {
                                    let ok = is_eligible(&exp.gate_proj)
                                        && is_eligible(&exp.up_proj)
                                        && is_eligible(&exp.down_proj);
                                    if ok {
                                        local += usize::from(try_convert_one(&mut exp.gate_proj));
                                        local += usize::from(try_convert_one(&mut exp.up_proj));
                                        local += usize::from(try_convert_one(&mut exp.down_proj));
                                    }
                                }
                                counts_ref.fetch_add(local, std::sync::atomic::Ordering::Relaxed);
                            });
                        }
                    });
                    total += counts.load(std::sync::atomic::Ordering::Relaxed);
                }
            }
        }
        total
    }

    /// Enable **Split-Plane RAM(`s0_q2`) + Deadline-Bounded NVMe(`s_lo2`)** MoE execution:
    /// converts all eligible `H4` MoE experts to `2+2`-bit `HTwistNestedSoa`, streams their `s_lo2`
    /// refinement planes to a 4 KB-aligned NVMe sidecar file (`sidecar_path`), frees `~46%` of
    /// expert RAM immediately (keeping `100%` of `s0_q2` permanently RAM-resident for zero-stall
    /// `H2` fallback), and launches a multi-threaded POSIX `pread` async lookahead prefetcher with
    /// an in-RAM `cache_mb` LFU/LRU hot-expert cache!
    pub fn enable_split_plane_nvme_inplace<P: AsRef<Path>>(
        &mut self,
        sidecar_path: P,
        cache_mb: usize,
        deadline_us: u64,
        disable_os_cache: bool,
        remove_on_drop: bool,
        num_threads: usize,
    ) -> Result<(usize, u64), String> {
        let mode = if self.nested_cpu_mode == NestedCpuMode::Off {
            NestedCpuMode::ProbGatedMoe { cum_thresh: 0.65 }
        } else {
            self.nested_cpu_mode
        };
        let n_conv = self.enable_nested_cpu_inplace(mode, num_threads);
        let num_layers = self.layers.len();
        let num_experts = self
            .layers
            .iter()
            .find_map(|l| match &l.mlp {
                LayerMlp::Moe(moe) => Some(moe.num_experts),
                _ => None,
            })
            .unwrap_or(0);
        if num_experts == 0 {
            return Err("split-plane NVMe offloading requires an MoE model".to_string());
        }
        let mut writer = crate::split_plane::SplitPlaneSidecarWriter::create(
            sidecar_path,
            num_layers,
            num_experts,
        )?;
        let mut offloaded_experts = 0usize;
        for (l, layer) in self.layers.iter_mut().enumerate() {
            if let LayerMlp::Moe(moe) = &mut layer.mlp {
                for (e, exp) in moe.experts.iter_mut().enumerate() {
                    if let (
                        LinearWeight::HTwistNestedSoa { mat: mg, .. },
                        LinearWeight::HTwistNestedSoa { mat: mu, .. },
                        LinearWeight::HTwistNestedSoa { mat: md, .. },
                    ) = (&mut exp.gate_proj, &mut exp.up_proj, &mut exp.down_proj)
                    {
                        let gl = mg.take_slo2();
                        let ul = mu.take_slo2();
                        let dl = md.take_slo2();
                        writer.write_expert(l, e, &gl, &ul, &dl)?;
                        offloaded_experts += 1;
                    }
                }
            }
        }
        let disk_bytes = writer.total_disk_bytes();
        let store = writer.finish(
            cache_mb.max(1) * 1024 * 1024,
            4,
            disable_os_cache,
            remove_on_drop,
        )?;
        self.split_plane = Some((store, deadline_us));
        let _ = n_conv;
        Ok((offloaded_experts, disk_bytes))
    }

    /// Override dynamic activation quantization `qmax` (`63` = A7 CPU fast path, `127` = A8 GPU-matched)
    /// across all `HTwistDot` linear layers in this model.
    pub fn set_act_qmax(&mut self, new_qmax: i32) {
        if new_qmax == 63 || new_qmax == 127 {
            self.cfg.activation_qmax = Some(new_qmax as u32);
        }
        let patch = |w: &mut LinearWeight| {
            match w {
                LinearWeight::HTwistDot { qmax, .. } => {
                    *qmax = new_qmax;
                }
                LinearWeight::HTwistNestedSoa { qmax, .. } => {
                    assert!(
                        new_qmax <= 63,
                        "HTwistNestedSoa requires 7-bit activations (qmax <= 63) so beta-bar sums fit in i8; got --act-qmax {new_qmax}"
                    );
                    *qmax = new_qmax;
                }
                _ => {}
            }
        };
        patch(&mut self.lm_head);
        for layer in &mut self.layers {
            patch(&mut layer.q_proj);
            patch(&mut layer.k_proj);
            patch(&mut layer.v_proj);
            if let Some(gp) = layer.attn_gate_proj.as_mut() {
                patch(gp);
            }
            patch(&mut layer.o_proj);
            match &mut layer.mlp {
                LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                    patch(gate_proj);
                    patch(up_proj);
                    patch(down_proj);
                }
                LayerMlp::Moe(moe) => {
                    for e in &mut moe.experts {
                        patch(&mut e.gate_proj);
                        patch(&mut e.up_proj);
                        patch(&mut e.down_proj);
                    }
                    if let Some(sh) = moe.shared_expert.as_mut() {
                        patch(&mut sh.gate_proj);
                        patch(&mut sh.up_proj);
                        patch(&mut sh.down_proj);
                    }
                }
            }
        }
    }

    /// Snap every `HTwistDot` matrix's FP16 group scales in-place to nearest exact power-of-two
    /// exponents (`2^-14 .. 2^15`) for associative `int64` shift-scale execution.
    pub fn snap_group_scales_pow2(&mut self) {
        let snap = |w: &mut LinearWeight| {
            if let LinearWeight::HTwistDot { mat, .. } = w {
                mat.snap_scales_pow2();
            }
        };
        snap(&mut self.lm_head);
        for layer in &mut self.layers {
            snap(&mut layer.q_proj);
            snap(&mut layer.k_proj);
            snap(&mut layer.v_proj);
            if let Some(gp) = layer.attn_gate_proj.as_mut() {
                snap(gp);
            }
            snap(&mut layer.o_proj);
            match &mut layer.mlp {
                LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                    snap(gate_proj);
                    snap(up_proj);
                    snap(down_proj);
                }
                LayerMlp::Moe(moe) => {
                    for e in &mut moe.experts {
                        snap(&mut e.gate_proj);
                        snap(&mut e.up_proj);
                        snap(&mut e.down_proj);
                    }
                    if let Some(sh) = moe.shared_expert.as_mut() {
                        snap(&mut sh.gate_proj);
                        snap(&mut sh.up_proj);
                        snap(&mut sh.down_proj);
                    }
                }
            }
        }
    }

    /// Quantize a BF16 `RuntimeModel` using `ScaleMode::GroupPowerOfTwo` across all `HTwistDot`
    /// linear layers so every group scale is an exact power of two `2^e`.
    pub fn quantize_from_bf16_pow2(&self, profile: QuantProfile, num_threads: usize) -> Self {
        self.quantize_from_bf16_impl(profile, num_threads, true)
    }

    /// Inspect effective activation `qmax` of the first quantized projection (or `0` for BF16).
    pub fn effective_act_qmax(&self) -> i32 {
        if let Some(l) = self.layers.first() {
            if let LinearWeight::HTwistDot { qmax, .. } = &l.q_proj {
                return *qmax;
            }
            if let LinearWeight::HTwist0Mul { qmax, .. } = &l.q_proj {
                return *qmax;
            }
        }
        0
    }

    #[inline]
    pub fn embed_token(&self, token_id: u32, out: &mut [f32]) {
        if let Some(emb) = self.embed_bf16.as_ref() {
            let d = self.cfg.hidden_size;
            let base = (token_id as usize).min(self.cfg.vocab_size - 1) * d;
            for i in 0..d {
                out[i] = bf16_to_f32(emb[base + i]);
            }
        } else {
            let ok = self.lm_head.decode_row_f32(token_id as usize, out);
            debug_assert!(ok, "embed_bf16 is None but lm_head does not support decode_row_f32");
        }
    }

    /// Public wrapper around `forward_layer_token` for layer-by-layer diagnostics.
    pub fn forward_layer_token_pub(
        &self,
        layer_idx: usize,
        pos: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
    ) {
        self.forward_layer_token(layer_idx, pos, kv, sc, num_threads);
    }

    #[inline]
    fn forward_layer_token(
        &self,
        layer_idx: usize,
        pos: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
    ) {
        let cfg = &self.cfg;
        let layer = &self.layers[layer_idx];
        let d = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let hd = cfg.layer_head_dim(layer_idx);
        let half = hd / 2;
        let n_q = cfg.num_attention_heads;
        let n_kv = cfg.layer_num_kv_heads(layer_idx);
        let q_dim = n_q * hd;
        let kv_dim = n_kv * hd;
        let gqa_group = n_q / n_kv;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let is_global = cfg.is_global_layer(layer_idx);
        let is_sliding = cfg.is_sliding_layer(layer_idx);
        let use_nope = cfg.layer_uses_nope(layer_idx);
        let act_kind = cfg.hidden_act;

        // 0. Pre-Attention Lookahead Prefetch for Split-Plane NVMe MoE (`router_L(h_L)`):
        // Runs in ~4 us before Attention begins so async POSIX `pread` overlaps the ENTIRE
        // Q/K/V + GQA KV-cache + O_proj window!
        if let Some((ref sp_store, _)) = self.split_plane {
            if let LayerMlp::Moe(moe) = &layer.mlp {
                rms_norm(&sc.h, &layer.post_attn_norm, cfg.rms_norm_eps, &mut sc.x_norm);
                let mut pred_ids = [0usize; 32];
                let mut pred_w = [0.0f32; 32];
                let pk = moe.top_k.min(32);
                route_token(
                    &moe.router_gate,
                    moe.num_experts,
                    pk,
                    moe.norm_topk_prob,
                    &sc.x_norm,
                    &mut sc.moe_router_logits,
                    &mut pred_ids[..pk],
                    &mut pred_w[..pk],
                );
                // Prefetch high-confidence top experts covering ~75% of routing mass (at least top half)
                let n_pref = (pk / 2).max(1).min(pk);
                sp_store.prefetch_experts(layer_idx, &pred_ids[..n_pref]);
            }
        }

        // 1. Attention block (ZERO heap allocations! Fused Q/K/V single-barrier dispatch!)
        rms_norm(&sc.h, &layer.input_norm, cfg.rms_norm_eps, &mut sc.x_norm);
        if layer.attention_k_eq_v {
            if let (
                LinearWeight::HTwistDot { mat: mq, qmax: qq },
                LinearWeight::HTwistDot { mat: mk, .. },
            ) = (&layer.q_proj, &layer.k_proj)
            {
                matvec_htwist_dot_grouped_multi_par(
                    &[mq, mk],
                    &sc.x_norm,
                    &mut [&mut sc.q[..q_dim], &mut sc.k[..kv_dim]],
                    *qq,
                    num_threads,
                );
            } else {
                layer.q_proj.matvec(&sc.x_norm, &mut sc.q[..q_dim], num_threads);
                layer.k_proj.matvec(&sc.x_norm, &mut sc.k[..kv_dim], num_threads);
            }
        } else if let (
            LinearWeight::HTwistDot { mat: mq, qmax: qq },
            LinearWeight::HTwistDot { mat: mk, .. },
            LinearWeight::HTwistDot { mat: mv, .. },
        ) = (&layer.q_proj, &layer.k_proj, &layer.v_proj)
        {
            matvec_htwist_dot_grouped_multi_par(
                &[mq, mk, mv],
                &sc.x_norm,
                &mut [&mut sc.q[..q_dim], &mut sc.k[..kv_dim], &mut sc.v[..kv_dim]],
                *qq,
                num_threads,
            );
        } else {
            layer.q_proj.matvec(&sc.x_norm, &mut sc.q[..q_dim], num_threads);
            layer.k_proj.matvec(&sc.x_norm, &mut sc.k[..kv_dim], num_threads);
            layer.v_proj.matvec(&sc.x_norm, &mut sc.v[..kv_dim], num_threads);
        }

        // Optional Beam 1.0 learned pre-`o_proj` sigmoid gate projection (from post-`input_norm` state).
        if let Some(gp) = layer.attn_gate_proj.as_ref() {
            gp.matvec(&sc.x_norm, &mut sc.attn_gate[..q_dim], num_threads);
            if let Some(gb) = layer.attn_gate_bias.as_ref() {
                for (y, &b) in sc.attn_gate[..q_dim].iter_mut().zip(gb.iter()) {
                    *y += b;
                }
            }
        }

        // Optional Q/K/V attention biases (e.g. Qwen2 / Qwen2.5)
        if let Some(qb) = layer.q_bias.as_ref() {
            for (y, &b) in sc.q[..q_dim].iter_mut().zip(qb.iter()) {
                *y += b;
            }
        }
        if let Some(kb) = layer.k_bias.as_ref() {
            for (y, &b) in sc.k[..kv_dim].iter_mut().zip(kb.iter()) {
                *y += b;
            }
        }
        if layer.attention_k_eq_v {
            // Gemma 4 global attention: V reuses pre-norm/pre-RoPE K projection directly.
            sc.v[..kv_dim].copy_from_slice(&sc.k[..kv_dim]);
        } else if let Some(vb) = layer.v_bias.as_ref() {
            for (y, &b) in sc.v[..kv_dim].iter_mut().zip(vb.iter()) {
                *y += b;
            }
        }

        // Optional V-Norm (learned or parameterless Gemma 4 V-RMSNorm) before KV cache write.
        if let Some(vn) = layer.v_norm.as_ref() {
            apply_qk_norm(&mut sc.v[..kv_dim], vn, n_kv, hd, cfg.rms_norm_eps, &mut sc.qk_tmp);
        } else if layer.v_norm_no_scale {
            apply_v_norm_no_scale(&mut sc.v[..kv_dim], n_kv, hd, cfg.rms_norm_eps);
        }

        // Optional QK-Norm + RoPE (standard, proportional, or NoPE) + Beam scalable-softmax scaling + KV write:
        let (rc_tbl, rs_tbl) = if is_global && !self.global_rope_cos.is_empty() {
            (self.global_rope_cos.as_slice(), self.global_rope_sin.as_slice())
        } else {
            (self.rope_cos.as_slice(), self.rope_sin.as_slice())
        };
        let cos = if !use_nope { &rc_tbl[pos * half..(pos + 1) * half] } else { &[][..] };
        let sin = if !use_nope { &rs_tbl[pos * half..(pos + 1) * half] } else { &[][..] };
        let ssmax_scale = if is_global && use_nope && pos < self.scalable_softmax_lut.len() {
            self.scalable_softmax_lut[pos]
        } else {
            1.0f32
        };
        let t_start = if is_sliding {
            if let Some(win) = cfg.sliding_window {
                pos.saturating_sub(win.saturating_sub(1))
            } else {
                0
            }
        } else {
            0
        };
        let fuse_q_post = !use_nope
            && ssmax_scale == 1.0
            && t_start == 0
            && pos >= 32
            && num_threads > 1
            && layer.q_norm.as_ref().map_or(true, |qn| qn.len() == hd);

        if let Some(kn) = layer.k_norm.as_ref() {
            apply_qk_norm(&mut sc.k[..kv_dim], kn, n_kv, hd, cfg.rms_norm_eps, &mut sc.qk_tmp);
        }
        if !use_nope {
            apply_rope(&mut sc.k[..kv_dim], n_kv, hd, cos, sin);
        }
        kv.write(layer_idx, pos, &sc.k[..kv_dim], &sc.v[..kv_dim]);

        if !fuse_q_post {
            if let Some(qn) = layer.q_norm.as_ref() {
                apply_qk_norm(&mut sc.q[..q_dim], qn, n_q, hd, cfg.rms_norm_eps, &mut sc.qk_tmp);
            }
            if !use_nope {
                apply_rope(&mut sc.q[..q_dim], n_q, hd, cos, sin);
            }
            if ssmax_scale != 1.0 {
                for v in &mut sc.q[..q_dim] {
                    *v *= ssmax_scale;
                }
            }
        }

        // Grouped-Query Attention (GQA) with NEON/AVX-512 SIMD dot + axpy (parallel across heads when seq >= 32)
        if pos >= 32 && num_threads > 1 {
            let q_addr = sc.q.as_mut_ptr() as usize;
            let q_norm_ref = layer.q_norm.as_deref();
            let eps = cfg.rms_norm_eps;
            twindragon_kernels::parallel_for_mut(&mut sc.attn_concat[..q_dim], hd, num_threads, |r0, r1, dst_chunk| {
                let h0 = r0 / hd;
                let h1 = r1 / hd;
                let span = pos + 1 - t_start;
                let mut local_scores = [0.0f32; 512];
                let mut dyn_scores: Vec<f32> = if span > 512 { vec![0.0f32; span] } else { Vec::new() };
                let scores: &mut [f32] = if span > 512 { &mut dyn_scores } else { &mut local_scores[..span] };
                for head in h0..h1 {
                    let kv_head = head / gqa_group;
                    let qh_mut = unsafe { std::slice::from_raw_parts_mut((q_addr as *mut f32).add(head * hd), hd) };
                    if fuse_q_post {
                        if let Some(qn) = q_norm_ref {
                            rms_norm_inplace(qh_mut, qn, eps);
                        }
                        apply_rope(qh_mut, 1, hd, cos, sin);
                    }
                    let qh: &[f32] = qh_mut;
                    let dst = &mut dst_chunk[(head - h0) * hd..(head - h0 + 1) * hd];
                    if t_start > 0 || !kv.attn_head_i8_fast(layer_idx, kv_head, pos, qh, inv_sqrt_hd, scores, dst) {
                        dst.fill(0.0);
                        let mut max_s = f32::NEG_INFINITY;
                        for t in t_start..=pos {
                            let s = kv.dot_k(layer_idx, t, kv_head, qh) * inv_sqrt_hd;
                            scores[t - t_start] = s;
                            if s > max_s {
                                max_s = s;
                            }
                        }
                        let mut sum_exp = 0.0f32;
                        for idx in 0..span {
                            let e = (scores[idx] - max_s).exp();
                            scores[idx] = e;
                            sum_exp += e;
                        }
                        let inv_sum = 1.0 / sum_exp;
                        for t in t_start..=pos {
                            let p = scores[t - t_start] * inv_sum;
                            kv.axpy_v(layer_idx, t, kv_head, p, dst);
                        }
                    }
                }
            });
        } else {
            sc.attn_concat[..q_dim].fill(0.0);
            for head in 0..n_q {
                let kv_head = head / gqa_group;
                let qh = &sc.q[head * hd..(head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for t in t_start..=pos {
                    let s = kv.dot_k(layer_idx, t, kv_head, qh) * inv_sqrt_hd;
                    sc.scores[t] = s;
                    if s > max_s {
                        max_s = s;
                    }
                }
                let mut sum_exp = 0.0f32;
                for t in t_start..=pos {
                    let e = (sc.scores[t] - max_s).exp();
                    sc.scores[t] = e;
                    sum_exp += e;
                }
                let inv_sum = 1.0 / sum_exp;
                let dst = &mut sc.attn_concat[head * hd..(head + 1) * hd];
                for t in t_start..=pos {
                    let p = sc.scores[t] * inv_sum;
                    kv.axpy_v(layer_idx, t, kv_head, p, dst);
                }
            }
        }

        // Beam 1.0 pre-`o_proj` learned sigmoid gate applied elementwise to attention output.
        if layer.attn_gate_proj.is_some() {
            for i in 0..q_dim {
                let g = sc.attn_gate[i];
                let sig = 1.0f32 / (1.0f32 + (-g).exp());
                sc.attn_concat[i] *= sig;
            }
        }

        layer.o_proj.matvec(&sc.attn_concat[..q_dim], &mut sc.attn_out, num_threads);
        if layer.pre_ff_norm.is_some() {
            rms_norm_inplace(&mut sc.attn_out, &layer.post_attn_norm, cfg.rms_norm_eps);
        }
        add_f32_simd(&sc.attn_out, &mut sc.h);

        // 2. Gated MLP (SwiGLU / GeGLU) / Sparse MoE block
        let ffn_in_norm = layer.pre_ff_norm.as_deref().unwrap_or(&layer.post_attn_norm);
        rms_norm(&sc.h, ffn_in_norm, cfg.rms_norm_eps, &mut sc.x_norm);
        match &layer.mlp {
            LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                if self.nested_cpu_mode != NestedCpuMode::Off
                    && act_kind == HiddenAct::Silu
                    && layer.post_ff_norm.is_none()
                    && layer.layer_scalar.is_none()
                {
                    if let (
                        LinearWeight::HTwistNestedSoa { mat: mg, qmax: qg },
                        LinearWeight::HTwistNestedSoa { mat: mu, .. },
                        LinearWeight::HTwistNestedSoa { mat: md, .. },
                    ) = (gate_proj, up_proj, down_proj)
                    {
                        let sw_cfg = match self.nested_cpu_mode {
                            NestedCpuMode::Off | NestedCpuMode::FullH4 | NestedCpuMode::ProbGatedMoe { .. } => {
                                NestedSwiGluConfig::FULL_H4
                            }
                            NestedCpuMode::FastH2 => NestedSwiGluConfig::FAST_H2,
                            NestedCpuMode::SwiGluDynamic(c) | NestedCpuMode::Stacked { swiglu: c, .. } => c,
                        };
                        swiglu_nested_cpu_par(
                            mg,
                            mu,
                            md,
                            &sc.x_norm,
                            *qg,
                            sw_cfg,
                            &mut sc.mlp_out,
                            num_threads,
                        );
                        add_f32_simd(&sc.mlp_out, &mut sc.h);
                        return;
                    }
                }
                if let (
                    LinearWeight::HTwistDot { mat: mg, qmax: qg },
                    LinearWeight::HTwistDot { mat: mu, .. },
                ) = (gate_proj, up_proj)
                {
                    matvec_htwist_dot_grouped_multi_par(
                        &[mg, mu],
                        &sc.x_norm,
                        &mut [&mut sc.gate[..inter], &mut sc.up[..inter]],
                        *qg,
                        num_threads,
                    );
                } else {
                    gate_proj.matvec(&sc.x_norm, &mut sc.gate[..inter], num_threads);
                    up_proj.matvec(&sc.x_norm, &mut sc.up[..inter], num_threads);
                }
                for i in 0..inter {
                    sc.gate[i] = apply_gated_act(act_kind, sc.gate[i], sc.up[i]);
                }
                down_proj.matvec(&sc.gate[..inter], &mut sc.mlp_out, num_threads);
                if let Some(pfn) = layer.post_ff_norm.as_ref() {
                    rms_norm_inplace(&mut sc.mlp_out, pfn, cfg.rms_norm_eps);
                }
                add_f32_simd(&sc.mlp_out, &mut sc.h);
            }
            LayerMlp::Moe(moe) => {
                let top_k = moe.top_k;
                let mut top_ids = [0usize; 32];
                let mut top_w = [0.0f32; 32];
                debug_assert!(top_k <= 32);
                let is_gemma4_moe = layer.pre_ff_norm_2.is_some()
                    || layer.post_ff_norm_1.is_some()
                    || layer.post_ff_norm_2.is_some()
                    || layer.post_ff_norm.is_some()
                    || moe.router_scale.is_some()
                    || moe.per_expert_scale.is_some()
                    || act_kind == HiddenAct::GeluPytorchTanh;
                if is_gemma4_moe {
                    // 1) Always-on parallel dense MLP branch (uses `sc.x_norm` = `pre_ff_norm(sc.h)`)
                    let mut has_dense = false;
                    if let Some(sh) = moe.shared_expert.as_ref() {
                        let s_inter = sh.gate_proj.rows();
                        if sc.gate.len() < s_inter { sc.gate.resize(s_inter, 0.0); }
                        if sc.up.len() < s_inter { sc.up.resize(s_inter, 0.0); }
                        sh.gate_proj.matvec(&sc.x_norm, &mut sc.gate[..s_inter], num_threads);
                        sh.up_proj.matvec(&sc.x_norm, &mut sc.up[..s_inter], num_threads);
                        for i in 0..s_inter {
                            sc.gate[i] = apply_gated_act(act_kind, sc.gate[i], sc.up[i]);
                        }
                        sh.down_proj.matvec(&sc.gate[..s_inter], &mut sc.dense_mlp_out, num_threads);
                        if let Some(pfn1) = layer.post_ff_norm_1.as_ref() {
                            rms_norm_inplace(&mut sc.dense_mlp_out, pfn1, cfg.rms_norm_eps);
                        }
                        has_dense = true;
                    }

                    // 2) Gemma 4 router (`rms_norm_no_scale(h) * router_scale / sqrt(d)`) + per-expert scale
                    if let Some(rscale) = moe.router_scale.as_ref() {
                        rms_norm_no_scale(&sc.h, cfg.rms_norm_eps, &mut sc.x_norm);
                        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
                        for i in 0..d {
                            sc.x_norm[i] *= rscale[i] * inv_sqrt_d;
                        }
                    }
                    route_token_par(
                        &moe.router_gate,
                        moe.num_experts,
                        top_k,
                        moe.norm_topk_prob,
                        &sc.x_norm,
                        &mut sc.moe_router_logits,
                        &mut top_ids[..top_k],
                        &mut top_w[..top_k],
                        num_threads,
                    );
                    if let Some(pes) = moe.per_expert_scale.as_ref() {
                        for k in 0..top_k {
                            top_w[k] *= pes[top_ids[k]];
                        }
                    }

                    // 3) Routed experts input norm (`pre_ff_norm_2`, falling back to `pre_ff_norm` / `post_attn_norm`)
                    let exp_in_norm = layer
                        .pre_ff_norm_2
                        .as_deref()
                        .or(layer.pre_ff_norm.as_deref())
                        .unwrap_or(&layer.post_attn_norm);
                    rms_norm(&sc.h, exp_in_norm, cfg.rms_norm_eps, &mut sc.x_norm);

                    let e_inter = moe.experts[0].gate_proj.rows();
                    if sc.gate.len() < e_inter { sc.gate.resize(e_inter, 0.0); }
                    if sc.up.len() < e_inter { sc.up.resize(e_inter, 0.0); }
                    let mut exp_acc = vec![0.0f32; d];
                    for k in 0..top_k {
                        let exp = &moe.experts[top_ids[k]];
                        exp.gate_proj.matvec(&sc.x_norm, &mut sc.gate[..e_inter], num_threads);
                        exp.up_proj.matvec(&sc.x_norm, &mut sc.up[..e_inter], num_threads);
                        for i in 0..e_inter {
                            sc.gate[i] = apply_gated_act(act_kind, sc.gate[i], sc.up[i]);
                        }
                        exp.down_proj.matvec(&sc.gate[..e_inter], &mut sc.mlp_out, num_threads);
                        axpy_f32_simd(top_w[k], &sc.mlp_out, &mut exp_acc);
                    }
                    if let Some(pfn2) = layer.post_ff_norm_2.as_ref() {
                        rms_norm_inplace(&mut exp_acc, pfn2, cfg.rms_norm_eps);
                    }
                    if has_dense {
                        add_f32_simd(&sc.dense_mlp_out, &mut exp_acc);
                    }
                    if let Some(pfn) = layer.post_ff_norm.as_ref() {
                        rms_norm_inplace(&mut exp_acc, pfn, cfg.rms_norm_eps);
                    }
                    add_f32_simd(&exp_acc, &mut sc.h);
                } else {
                // Overlap MoE Gate/Up activation RHT+quantization on Thread `num_threads - 1`
                // INSIDE `route_token_par` while Threads `0..num_threads - 1` compute the router logits!
                let mut prequant_ref: Option<(&HTwistGroupedDotMatrix, i32, bool)> = None;
                if num_threads >= 8 && moe.num_experts >= 32 {
                    if let LinearWeight::HTwistDot { mat: m0, qmax: q0 } = &moe.experts[0].gate_proj {
                        let x_norm_ref = &sc.x_norm;
                        let logits_addr = sc.moe_router_logits.as_mut_ptr() as usize;
                        let xw_ptr = (&mut sc.moe_x_work as *mut Vec<f32>) as usize;
                        let t0_ptr = (&mut sc.moe_x_t0 as *mut Vec<i8>) as usize;
                        let t1_ptr = (&mut sc.moe_x_t1 as *mut Vec<i8>) as usize;
                        let sc_ptr = (&mut sc.moe_x_sc as *mut Vec<f32>) as usize;
                        let lut_ptr = (&mut sc.moe_x_lut as *mut Vec<i8>) as usize;
                        let mut xs_res = false;
                        let xs_ptr = (&mut xs_res as *mut bool) as usize;
                        let r_threads = num_threads - 1;
                        let ne = moe.num_experts;
                        twindragon_kernels::parallel_run(num_threads, |tid, _| unsafe {
                            if tid == r_threads {
                                let t0v = &mut *(t0_ptr as *mut Vec<i8>);
                                let t1v = &mut *(t1_ptr as *mut Vec<i8>);
                                let xs = quantize_grouped_activation_into(
                                    m0,
                                    x_norm_ref,
                                    *q0,
                                    &mut *(xw_ptr as *mut Vec<f32>),
                                    t0v,
                                    t1v,
                                    &mut *(sc_ptr as *mut Vec<f32>),
                                );
                                let pad = m0.mat.num_blocks * 256;
                                build_x_tw_lut_into(t0v, t1v, pad, xs, &mut *(lut_ptr as *mut Vec<i8>));
                                *(xs_ptr as *mut bool) = xs;
                            } else {
                                let per = ((ne + r_threads - 1) / r_threads + 3) & !3;
                                let e0 = tid * per;
                                if e0 >= ne {
                                    return;
                                }
                                let e1 = (e0 + per).min(ne);
                                let dst = std::slice::from_raw_parts_mut((logits_addr as *mut f32).add(e0), e1 - e0);
                                route_logits_slice(&moe.router_gate, x_norm_ref, e0, e1, dst);
                            }
                        });
                        route_select_topk(
                            moe.num_experts,
                            top_k,
                            moe.norm_topk_prob,
                            &mut sc.moe_router_logits,
                            &mut top_ids[..top_k],
                            &mut top_w[..top_k],
                        );
                        prequant_ref = Some((m0, *q0, xs_res));
                    } else {
                        route_token_par(
                            &moe.router_gate,
                            moe.num_experts,
                            top_k,
                            moe.norm_topk_prob,
                            &sc.x_norm,
                            &mut sc.moe_router_logits,
                            &mut top_ids[..top_k],
                            &mut top_w[..top_k],
                            num_threads,
                        );
                    }
                } else {
                    route_token_par(
                        &moe.router_gate,
                        moe.num_experts,
                        top_k,
                        moe.norm_topk_prob,
                        &sc.x_norm,
                        &mut sc.moe_router_logits,
                        &mut top_ids[..top_k],
                        &mut top_w[..top_k],
                        num_threads,
                    );
                }
                let e_inter = moe.experts[0].gate_proj.rows();
                let top_ids_slice = &top_ids[..top_k];
                let top_w_slice = &top_w[..top_k];

                // Fast Nested 2+2-bit SoA MoE CPU dispatch (Play 1: ProbGated, Play 2: SwiGLU, Play 1+2: Stacked)
                let shared_nested_gu: Option<(&HTwistNestedSoaMatrix, i32)> =
                    if self.nested_cpu_mode != NestedCpuMode::Off {
                        match &moe.experts[top_ids_slice[0]].gate_proj {
                            LinearWeight::HTwistNestedSoa { mat: first_m, qmax: first_q } => {
                                let ok = top_ids_slice.iter().all(|&eid| {
                                    let exp = &moe.experts[eid];
                                    matches!(
                                        (&exp.gate_proj, &exp.up_proj, &exp.down_proj),
                                        (
                                            LinearWeight::HTwistNestedSoa { mat: mg, qmax: qg },
                                            LinearWeight::HTwistNestedSoa { mat: mu, .. },
                                            LinearWeight::HTwistNestedSoa { .. },
                                        ) if *qg == *first_q
                                            && mg.cols == first_m.cols
                                            && mu.cols == first_m.cols
                                            && mg.rht_block_size == first_m.rht_block_size
                                            && mu.rht_block_size == first_m.rht_block_size
                                            && mg.rht_signs == first_m.rht_signs
                                            && mu.rht_signs == first_m.rht_signs
                                    )
                                });
                                if ok { Some((first_m.as_ref(), *first_q)) } else { None }
                            }
                            _ => None,
                        }
                    } else {
                        None
                    };

                if let Some((first_gu, qg)) = shared_nested_gu {
                    // Cross-layer lookahead prefetch (`router_{L+1}(h_L_post_attn)`) for Split-Plane NVMe:
                    // overlaps next layer's NVMe reads with ALL of this layer's MoE compute + next layer's Attention!
                    if let Some((ref sp_store, _)) = self.split_plane {
                        if layer_idx + 1 < self.layers.len() {
                            if let LayerMlp::Moe(next_moe) = &self.layers[layer_idx + 1].mlp {
                                let mut next_ids = [0usize; 32];
                                let mut next_w = [0.0f32; 32];
                                let pk = next_moe.top_k.min(32);
                                route_token(
                                    &next_moe.router_gate,
                                    next_moe.num_experts,
                                    pk,
                                    next_moe.norm_topk_prob,
                                    &sc.x_norm,
                                    &mut sc.moe_router_logits,
                                    &mut next_ids[..pk],
                                    &mut next_w[..pk],
                                );
                                let n_pref = (pk / 2).max(1).min(pk);
                                sp_store.prefetch_experts(layer_idx + 1, &next_ids[..n_pref]);
                            }
                        }
                    }

                    first_gu.prepare_activation(
                        &sc.x_norm,
                        qg,
                        &mut sc.moe_x_work,
                        &mut sc.moe_x_t0,
                        &mut sc.moe_x_t1,
                        &mut sc.moe_x_sc,
                        &mut sc.moe_x_lut,
                    );
                    let gu_cols = first_gu.cols;
                    let gu_ng = first_gu.num_groups;
                    let x_t0_gu = &sc.moe_x_t0[..gu_cols];
                    let x_t1_gu = &sc.moe_x_t1[..gu_cols];
                    let x_lut_gu = sc.moe_x_lut.as_slice();
                    let x_sc_gu = &sc.moe_x_sc[..gu_ng];

                    let w_total = top_w_slice.iter().sum::<f32>().max(1e-12);
                    let mut excl_cum = [0.0f32; 32];
                    let mut acc_p = 0.0f32;
                    for k in 0..top_k {
                        excl_cum[k] = acc_p;
                        acc_p += top_w_slice[k] / w_total;
                    }

                    // Split-Plane RAM(`s0_q2`) + Deadline-Bounded NVMe(`s_lo2`) execution path!
                    if let Some((ref sp_store, deadline_us)) = self.split_plane {
                        let cum_thresh = match self.nested_cpu_mode {
                            NestedCpuMode::ProbGatedMoe { cum_thresh }
                            | NestedCpuMode::Stacked { cum_thresh, .. } => cum_thresh,
                            NestedCpuMode::FastH2 => -1.0,
                            _ => 1.01,
                        };
                        let mut leases: [Option<crate::split_plane::Slo2Lease>; 32] =
                            std::array::from_fn(|_| None);
                        let mut rates = [2u8; 32];
                        for k in 0..top_k {
                            if excl_cum[k] < cum_thresh {
                                if let Some(lease) = sp_store.try_acquire(layer_idx, top_ids_slice[k], deadline_us) {
                                    leases[k] = Some(lease);
                                    rates[k] = 4;
                                } else {
                                    rates[k] = 2;
                                }
                            } else {
                                sp_store
                                    .stats
                                    .tail_h2_skips
                                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                                rates[k] = 2;
                            }
                        }

                        if sc.moe_gate_bufs.len() < top_k {
                            sc.moe_gate_bufs.resize_with(top_k, || vec![0.0f32; e_inter]);
                            sc.moe_up_bufs.resize_with(top_k, || vec![0.0f32; e_inter]);
                        }
                        for k in 0..top_k {
                            if sc.moe_gate_bufs[k].len() < e_inter { sc.moe_gate_bufs[k].resize(e_inter, 0.0); }
                            if sc.moe_up_bufs[k].len() < e_inter { sc.moe_up_bufs[k].resize(e_inter, 0.0); }
                        }
                        if sc.moe_dn_t0.len() < top_k {
                            sc.moe_dn_work.resize_with(top_k, || Vec::with_capacity(e_inter));
                            sc.moe_dn_t0.resize_with(top_k, Vec::new);
                            sc.moe_dn_t1.resize_with(top_k, Vec::new);
                            sc.moe_dn_sc.resize_with(top_k, Vec::new);
                            sc.moe_dn_lut.resize_with(top_k, Vec::new);
                        }
                        let mut gate_ptrs = [0usize; 32];
                        let mut up_ptrs = [0usize; 32];
                        let mut dn_work_ptrs = [0usize; 32];
                        let mut dn_t0_vec_ptrs = [0usize; 32];
                        let mut dn_t1_vec_ptrs = [0usize; 32];
                        let mut dn_sc_vec_ptrs = [0usize; 32];
                        let mut dn_lut_vec_ptrs = [0usize; 32];
                        for k in 0..top_k {
                            gate_ptrs[k] = sc.moe_gate_bufs[k].as_mut_ptr() as usize;
                            up_ptrs[k] = sc.moe_up_bufs[k].as_mut_ptr() as usize;
                            dn_work_ptrs[k] = (&mut sc.moe_dn_work[k] as *mut Vec<f32>) as usize;
                            dn_t0_vec_ptrs[k] = (&mut sc.moe_dn_t0[k] as *mut Vec<i8>) as usize;
                            dn_t1_vec_ptrs[k] = (&mut sc.moe_dn_t1[k] as *mut Vec<i8>) as usize;
                            dn_sc_vec_ptrs[k] = (&mut sc.moe_dn_sc[k] as *mut Vec<f32>) as usize;
                            dn_lut_vec_ptrs[k] = (&mut sc.moe_dn_lut[k] as *mut Vec<i8>) as usize;
                        }
                        let leases_ref = &leases[..top_k];
                        let n_quads_e = e_inter / 4;
                        let total_quads = top_k * n_quads_e;
                        twindragon_kernels::parallel_run(num_threads.max(1), |tid, total| {
                            let per = (total_quads + total - 1) / total;
                            let u0 = tid * per;
                            let u1 = (u0 + per).min(total_quads);
                            let mut cur = u0;
                            while cur < u1 {
                                let k = cur / n_quads_e;
                                let q0 = cur % n_quads_e;
                                let q1 = (u1 - k * n_quads_e).min(n_quads_e);
                                let r0 = q0 * 4;
                                let r1 = q1 * 4;
                                let len = r1 - r0;
                                let exp = &moe.experts[top_ids_slice[k]];
                                if let (
                                    LinearWeight::HTwistNestedSoa { mat: mg, .. },
                                    LinearWeight::HTwistNestedSoa { mat: mu, .. },
                                ) = (&exp.gate_proj, &exp.up_proj)
                                {
                                    let g_s = unsafe { std::slice::from_raw_parts_mut((gate_ptrs[k] as *mut f32).add(r0), len) };
                                    let u_s = unsafe { std::slice::from_raw_parts_mut((up_ptrs[k] as *mut f32).add(r0), len) };
                                    if let Some(ref l) = leases_ref[k] {
                                        let (gl, ul, _) = l.slices();
                                        mg.matvec_at_rate_external_slo2_prequant_rows(4, gl, x_t0_gu, x_t1_gu, x_lut_gu, x_sc_gu, g_s, r0, r1);
                                        mu.matvec_at_rate_external_slo2_prequant_rows(4, ul, x_t0_gu, x_t1_gu, x_lut_gu, x_sc_gu, u_s, r0, r1);
                                    } else {
                                        mg.matvec_at_rate_prequant_rows(2, x_t0_gu, x_t1_gu, x_lut_gu, x_sc_gu, g_s, r0, r1);
                                        mu.matvec_at_rate_prequant_rows(2, x_t0_gu, x_t1_gu, x_lut_gu, x_sc_gu, u_s, r0, r1);
                                    }
                                    for i in 0..len {
                                        let g = g_s[i];
                                        g_s[i] = (g / (1.0 + (-g).exp())) * u_s[i];
                                    }
                                }
                                cur = k * n_quads_e + q1;
                            }
                        });
                        twindragon_kernels::parallel_run(num_threads.max(1).min(top_k), |tid, total| {
                            let mut k = tid;
                            while k < top_k {
                                if let LinearWeight::HTwistNestedSoa { mat: md, qmax: qd } = &moe.experts[top_ids_slice[k]].down_proj {
                                    unsafe {
                                        let g_in = std::slice::from_raw_parts(gate_ptrs[k] as *const f32, e_inter);
                                        md.prepare_activation(
                                            g_in,
                                            *qd,
                                            &mut *(dn_work_ptrs[k] as *mut Vec<f32>),
                                            &mut *(dn_t0_vec_ptrs[k] as *mut Vec<i8>),
                                            &mut *(dn_t1_vec_ptrs[k] as *mut Vec<i8>),
                                            &mut *(dn_sc_vec_ptrs[k] as *mut Vec<f32>),
                                            &mut *(dn_lut_vec_ptrs[k] as *mut Vec<i8>),
                                        );
                                    }
                                }
                                k += total;
                            }
                        });
                        let mut dn_t0_ptrs = [0usize; 32];
                        let mut dn_t1_ptrs = [0usize; 32];
                        let mut dn_sc_ptrs = [0usize; 32];
                        let mut dn_lut_ptrs = [0usize; 32];
                        let mut dn_lut_lens = [0usize; 32];
                        let mut dn_cols_arr = [0usize; 32];
                        let mut dn_ngs_arr = [0usize; 32];
                        for k in 0..top_k {
                            if let LinearWeight::HTwistNestedSoa { mat: md, .. } = &moe.experts[top_ids_slice[k]].down_proj {
                                dn_cols_arr[k] = md.cols;
                                dn_ngs_arr[k] = md.num_groups;
                                dn_t0_ptrs[k] = sc.moe_dn_t0[k].as_ptr() as usize;
                                dn_t1_ptrs[k] = sc.moe_dn_t1[k].as_ptr() as usize;
                                dn_sc_ptrs[k] = sc.moe_dn_sc[k].as_ptr() as usize;
                                dn_lut_ptrs[k] = sc.moe_dn_lut[k].as_ptr() as usize;
                                dn_lut_lens[k] = sc.moe_dn_lut[k].len();
                            }
                        }
                        let h_ptr = sc.h.as_mut_ptr() as usize;
                        twindragon_kernels::parallel_run(num_threads.max(1), |tid, total| {
                            let per = ((d + total - 1) / total + 3) & !3;
                            let r0 = tid * per;
                            if r0 >= d {
                                return;
                            }
                            let r1 = (r0 + per).min(d);
                            let r_len = r1 - r0;
                            let mut stack_tmp = [0.0f32; 512];
                            let mut heap_tmp = if r_len > 512 { vec![0.0f32; r_len] } else { Vec::new() };
                            let tmp: &mut [f32] = if r_len > 512 { &mut heap_tmp } else { &mut stack_tmp[..r_len] };
                            let h_dst = unsafe { std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(r0), r_len) };
                            for k in 0..top_k {
                                if let LinearWeight::HTwistNestedSoa { mat: md, .. } = &moe.experts[top_ids_slice[k]].down_proj {
                                    let t0 = unsafe { std::slice::from_raw_parts(dn_t0_ptrs[k] as *const i8, dn_cols_arr[k]) };
                                    let t1 = unsafe { std::slice::from_raw_parts(dn_t1_ptrs[k] as *const i8, dn_cols_arr[k]) };
                                    let lut = if dn_lut_lens[k] > 0 {
                                        unsafe { std::slice::from_raw_parts(dn_lut_ptrs[k] as *const i8, dn_lut_lens[k]) }
                                    } else {
                                        &[]
                                    };
                                    let sc_s = unsafe { std::slice::from_raw_parts(dn_sc_ptrs[k] as *const f32, dn_ngs_arr[k]) };
                                    if let Some(ref l) = leases_ref[k] {
                                        let (_, _, dl) = l.slices();
                                        md.matvec_at_rate_external_slo2_prequant_rows(4, dl, t0, t1, lut, sc_s, tmp, r0, r1);
                                    } else {
                                        md.matvec_at_rate_prequant_rows(rates[k], t0, t1, lut, sc_s, tmp, r0, r1);
                                    }
                                    axpy_f32_simd(top_w_slice[k], tmp, h_dst);
                                }
                            }
                        });
                        drop(leases);
                        if let Some(sh) = moe.shared_expert.as_ref() {
                            let s_inter = sh.gate_proj.rows();
                            sh.gate_proj.matvec(&sc.x_norm, &mut sc.gate[..s_inter], num_threads);
                            sh.up_proj.matvec(&sc.x_norm, &mut sc.up[..s_inter], num_threads);
                            for i in 0..s_inter {
                                let g = sc.gate[i];
                                sc.gate[i] = (g / (1.0 + (-g).exp())) * sc.up[i];
                            }
                            sh.down_proj.matvec(&sc.gate[..s_inter], &mut sc.mlp_out, num_threads);
                            if let Some(sg) = moe.shared_expert_gate.as_ref() {
                                let dot: f32 = sg.iter().zip(sc.x_norm.iter()).map(|(&a, &b)| a * b).sum();
                                let scale = 1.0 / (1.0 + (-dot).exp());
                                axpy_f32_simd(scale, &sc.mlp_out, &mut sc.h);
                            } else {
                                add_f32_simd(&sc.mlp_out, &mut sc.h);
                            }
                        }
                        return;
                    }

                    let uniform_rates: Option<[u8; 32]> = match self.nested_cpu_mode {
                        NestedCpuMode::FullH4 => Some([4u8; 32]),
                        NestedCpuMode::FastH2 => Some([2u8; 32]),
                        NestedCpuMode::ProbGatedMoe { cum_thresh } => {
                            let mut r = [2u8; 32];
                            for k in 0..top_k {
                                r[k] = if excl_cum[k] < cum_thresh { 4 } else { 2 };
                            }
                            Some(r)
                        }
                        _ => None,
                    };

                    if let Some(rates) = uniform_rates {
                        if sc.moe_gate_bufs.len() < top_k {
                            sc.moe_gate_bufs.resize_with(top_k, || vec![0.0f32; e_inter]);
                            sc.moe_up_bufs.resize_with(top_k, || vec![0.0f32; e_inter]);
                        }
                        for k in 0..top_k {
                            if sc.moe_gate_bufs[k].len() < e_inter { sc.moe_gate_bufs[k].resize(e_inter, 0.0); }
                            if sc.moe_up_bufs[k].len() < e_inter { sc.moe_up_bufs[k].resize(e_inter, 0.0); }
                        }
                        if sc.moe_dn_t0.len() < top_k {
                            sc.moe_dn_work.resize_with(top_k, || Vec::with_capacity(e_inter));
                            sc.moe_dn_t0.resize_with(top_k, Vec::new);
                            sc.moe_dn_t1.resize_with(top_k, Vec::new);
                            sc.moe_dn_sc.resize_with(top_k, Vec::new);
                            sc.moe_dn_lut.resize_with(top_k, Vec::new);
                        }
                        let mut gate_ptrs = [0usize; 32];
                        let mut up_ptrs = [0usize; 32];
                        let mut dn_work_ptrs = [0usize; 32];
                        let mut dn_t0_vec_ptrs = [0usize; 32];
                        let mut dn_t1_vec_ptrs = [0usize; 32];
                        let mut dn_sc_vec_ptrs = [0usize; 32];
                        let mut dn_lut_vec_ptrs = [0usize; 32];
                        for k in 0..top_k {
                            gate_ptrs[k] = sc.moe_gate_bufs[k].as_mut_ptr() as usize;
                            up_ptrs[k] = sc.moe_up_bufs[k].as_mut_ptr() as usize;
                            dn_work_ptrs[k] = (&mut sc.moe_dn_work[k] as *mut Vec<f32>) as usize;
                            dn_t0_vec_ptrs[k] = (&mut sc.moe_dn_t0[k] as *mut Vec<i8>) as usize;
                            dn_t1_vec_ptrs[k] = (&mut sc.moe_dn_t1[k] as *mut Vec<i8>) as usize;
                            dn_sc_vec_ptrs[k] = (&mut sc.moe_dn_sc[k] as *mut Vec<f32>) as usize;
                            dn_lut_vec_ptrs[k] = (&mut sc.moe_dn_lut[k] as *mut Vec<i8>) as usize;
                        }

                        // Wave 1: Gate + Up + SwiGLU across all threads, aligned to 4-row quads
                        let n_quads_e = e_inter / 4;
                        let total_quads = top_k * n_quads_e;
                        twindragon_kernels::parallel_run(num_threads.max(1), |tid, total| {
                            let per = (total_quads + total - 1) / total;
                            let u0 = tid * per;
                            let u1 = (u0 + per).min(total_quads);
                            let mut cur = u0;
                            while cur < u1 {
                                let k = cur / n_quads_e;
                                let q0 = cur % n_quads_e;
                                let q1 = (u1 - k * n_quads_e).min(n_quads_e);
                                let r0 = q0 * 4;
                                let r1 = q1 * 4;
                                let len = r1 - r0;
                                let exp = &moe.experts[top_ids_slice[k]];
                                if let (
                                    LinearWeight::HTwistNestedSoa { mat: mg, .. },
                                    LinearWeight::HTwistNestedSoa { mat: mu, .. },
                                ) = (&exp.gate_proj, &exp.up_proj)
                                {
                                    let g_s = unsafe { std::slice::from_raw_parts_mut((gate_ptrs[k] as *mut f32).add(r0), len) };
                                    let u_s = unsafe { std::slice::from_raw_parts_mut((up_ptrs[k] as *mut f32).add(r0), len) };
                                    mg.matvec_at_rate_prequant_rows(rates[k], x_t0_gu, x_t1_gu, x_lut_gu, x_sc_gu, g_s, r0, r1);
                                    mu.matvec_at_rate_prequant_rows(rates[k], x_t0_gu, x_t1_gu, x_lut_gu, x_sc_gu, u_s, r0, r1);
                                    for i in 0..len {
                                        let g = g_s[i];
                                        g_s[i] = (g / (1.0 + (-g).exp())) * u_s[i];
                                    }
                                }
                                cur = k * n_quads_e + q1;
                            }
                        });
                        // Quantize W_down inputs in parallel across top_k
                        twindragon_kernels::parallel_run(num_threads.max(1).min(top_k), |tid, total| {
                            let mut k = tid;
                            while k < top_k {
                                if let LinearWeight::HTwistNestedSoa { mat: md, qmax: qd } = &moe.experts[top_ids_slice[k]].down_proj {
                                    unsafe {
                                        let g_in = std::slice::from_raw_parts(gate_ptrs[k] as *const f32, e_inter);
                                        md.prepare_activation(
                                            g_in,
                                            *qd,
                                            &mut *(dn_work_ptrs[k] as *mut Vec<f32>),
                                            &mut *(dn_t0_vec_ptrs[k] as *mut Vec<i8>),
                                            &mut *(dn_t1_vec_ptrs[k] as *mut Vec<i8>),
                                            &mut *(dn_sc_vec_ptrs[k] as *mut Vec<f32>),
                                            &mut *(dn_lut_vec_ptrs[k] as *mut Vec<i8>),
                                        );
                                    }
                                }
                                k += total;
                            }
                        });
                        // Wave 2: Down at per-expert rate + fused axpy into sc.h across all threads!
                        let mut dn_t0_ptrs = [0usize; 32];
                        let mut dn_t1_ptrs = [0usize; 32];
                        let mut dn_sc_ptrs = [0usize; 32];
                        let mut dn_lut_ptrs = [0usize; 32];
                        let mut dn_lut_lens = [0usize; 32];
                        let mut dn_cols_arr = [0usize; 32];
                        let mut dn_ngs_arr = [0usize; 32];
                        for k in 0..top_k {
                            if let LinearWeight::HTwistNestedSoa { mat: md, .. } = &moe.experts[top_ids_slice[k]].down_proj {
                                dn_cols_arr[k] = md.cols;
                                dn_ngs_arr[k] = md.num_groups;
                                dn_t0_ptrs[k] = sc.moe_dn_t0[k].as_ptr() as usize;
                                dn_t1_ptrs[k] = sc.moe_dn_t1[k].as_ptr() as usize;
                                dn_sc_ptrs[k] = sc.moe_dn_sc[k].as_ptr() as usize;
                                dn_lut_ptrs[k] = sc.moe_dn_lut[k].as_ptr() as usize;
                                dn_lut_lens[k] = sc.moe_dn_lut[k].len();
                            }
                        }
                        let h_ptr = sc.h.as_mut_ptr() as usize;
                        twindragon_kernels::parallel_run(num_threads.max(1), |tid, total| {
                            let per = ((d + total - 1) / total + 3) & !3;
                            let r0 = tid * per;
                            if r0 >= d {
                                return;
                            }
                            let r1 = (r0 + per).min(d);
                            let r_len = r1 - r0;
                            let mut stack_tmp = [0.0f32; 512];
                            let mut heap_tmp = if r_len > 512 { vec![0.0f32; r_len] } else { Vec::new() };
                            let tmp: &mut [f32] = if r_len > 512 { &mut heap_tmp } else { &mut stack_tmp[..r_len] };
                            let h_dst = unsafe { std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(r0), r_len) };
                            for k in 0..top_k {
                                if let LinearWeight::HTwistNestedSoa { mat: md, .. } = &moe.experts[top_ids_slice[k]].down_proj {
                                    let t0 = unsafe { std::slice::from_raw_parts(dn_t0_ptrs[k] as *const i8, dn_cols_arr[k]) };
                                    let t1 = unsafe { std::slice::from_raw_parts(dn_t1_ptrs[k] as *const i8, dn_cols_arr[k]) };
                                    let lut = if dn_lut_lens[k] > 0 {
                                        unsafe { std::slice::from_raw_parts(dn_lut_ptrs[k] as *const i8, dn_lut_lens[k]) }
                                    } else {
                                        &[]
                                    };
                                    let sc_s = unsafe { std::slice::from_raw_parts(dn_sc_ptrs[k] as *const f32, dn_ngs_arr[k]) };
                                    md.matvec_at_rate_prequant_rows(rates[k], t0, t1, lut, sc_s, tmp, r0, r1);
                                    axpy_f32_simd(top_w_slice[k], tmp, h_dst);
                                }
                            }
                        });
                    } else {
                        // Dynamic SwiGLU (`SwiGluDynamic` or `Stacked` Play 1+2):
                        let mut exp_cfgs = [NestedSwiGluConfig::BALANCED; 32];
                        for k in 0..top_k {
                            exp_cfgs[k] = match self.nested_cpu_mode {
                                NestedCpuMode::SwiGluDynamic(c) => c,
                                NestedCpuMode::Stacked { cum_thresh, swiglu } => {
                                    if excl_cum[k] < cum_thresh {
                                        swiglu
                                    } else {
                                        NestedSwiGluConfig::TAIL_H2_SKIP
                                    }
                                }
                                _ => NestedSwiGluConfig::BALANCED,
                            };
                        }
                        // Straggler-free work-balanced 3-wave multi-core dispatch (`10..192+` cores)!
                        let mut g_refs: [&HTwistNestedSoaMatrix; 32] = [first_gu; 32];
                        let mut u_refs: [&HTwistNestedSoaMatrix; 32] = [first_gu; 32];
                        let mut d_refs: [&HTwistNestedSoaMatrix; 32] = [first_gu; 32];
                        for k in 0..top_k {
                            let exp = &moe.experts[top_ids_slice[k]];
                            if let (
                                LinearWeight::HTwistNestedSoa { mat: mg, .. },
                                LinearWeight::HTwistNestedSoa { mat: mu, .. },
                                LinearWeight::HTwistNestedSoa { mat: md, .. },
                            ) = (&exp.gate_proj, &exp.up_proj, &exp.down_proj)
                            {
                                g_refs[k] = mg.as_ref();
                                u_refs[k] = mu.as_ref();
                                d_refs[k] = md.as_ref();
                            }
                        }
                        moe_swiglu_nested_work_balanced_par(
                            &g_refs[..top_k],
                            &u_refs[..top_k],
                            &d_refs[..top_k],
                            &exp_cfgs[..top_k],
                            top_w_slice,
                            x_t0_gu,
                            x_t1_gu,
                            x_lut_gu,
                            x_sc_gu,
                            qg,
                            &mut sc.h,
                            num_threads,
                        );
                    }

                    if let Some(sh) = moe.shared_expert.as_ref() {
                        let s_inter = sh.gate_proj.rows();
                        sh.gate_proj.matvec(&sc.x_norm, &mut sc.gate[..s_inter], num_threads);
                        sh.up_proj.matvec(&sc.x_norm, &mut sc.up[..s_inter], num_threads);
                        for i in 0..s_inter {
                            let g = sc.gate[i];
                            sc.gate[i] = (g / (1.0 + (-g).exp())) * sc.up[i];
                        }
                        sh.down_proj.matvec(&sc.gate[..s_inter], &mut sc.mlp_out, num_threads);
                        if let Some(sg) = moe.shared_expert_gate.as_ref() {
                            let dot: f32 = sg.iter().zip(sc.x_norm.iter()).map(|(&a, &b)| a * b).sum();
                            let scale = 1.0 / (1.0 + (-dot).exp());
                            axpy_f32_simd(scale, &sc.mlp_out, &mut sc.h);
                        } else {
                            add_f32_simd(&sc.mlp_out, &mut sc.h);
                        }
                    }
                    return;
                }

                // Check whether all active experts use compatible `HTwistDot` weights so we can:
                // 1) Quantize `x_norm` ONCE across all `top_k` experts (saving `(top_k-1)x` RHT+quant),
                // 2) Keep ALL `num_threads` threads active across 2 full-width waves when `num_threads > top_k`
                //    (eliminating the 8-thread MoE cap and 48x/tok kernel futex sleep/wake storm!),
                // 3) Run with ZERO heap allocations per token using pre-allocated `DecodeScratch` buffers.
                let shared_htwist_gu: Option<(&HTwistGroupedDotMatrix, i32)> = match &moe.experts[top_ids_slice[0]].gate_proj {
                    LinearWeight::HTwistDot { mat: first_m, qmax: first_q } => {
                        let ok = top_ids_slice.iter().all(|&eid| {
                            let exp = &moe.experts[eid];
                            matches!(
                                (&exp.gate_proj, &exp.up_proj, &exp.down_proj),
                                (
                                    LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                    LinearWeight::HTwistDot { mat: mu, .. },
                                    LinearWeight::HTwistDot { .. },
                                ) if *qg == *first_q
                                    && mg.mat.chunks == first_m.mat.chunks
                                    && mu.mat.chunks == first_m.mat.chunks
                                    && mg.group_chunks == first_m.group_chunks
                                    && mu.group_chunks == first_m.group_chunks
                                    && mg.rht_block_size == first_m.rht_block_size
                                    && mu.rht_block_size == first_m.rht_block_size
                                    && mg.rht_signs == first_m.rht_signs
                                    && mu.rht_signs == first_m.rht_signs
                            )
                        });
                        if ok { Some((first_m, *first_q)) } else { None }
                    }
                    _ => None,
                };

                if sc.moe_gate_bufs.len() < top_k {
                    sc.moe_gate_bufs.resize_with(top_k, || vec![0.0f32; e_inter]);
                    sc.moe_up_bufs.resize_with(top_k, || vec![0.0f32; e_inter]);
                }
                for k in 0..top_k {
                    if sc.moe_gate_bufs[k].len() < e_inter {
                        sc.moe_gate_bufs[k].resize(e_inter, 0.0);
                    }
                    if sc.moe_up_bufs[k].len() < e_inter {
                        sc.moe_up_bufs[k].resize(e_inter, 0.0);
                    }
                }

                if num_threads > top_k && top_k >= 2 && shared_htwist_gu.is_some() {
                    // Full-width multi-core MoE decode (`16/32/64/96T`): EVERY wave uses exact `num_threads`
                    // so threads NEVER drop into kernel futex sleep between Attention and MoE!
                    let (first_gu, qg) = shared_htwist_gu.unwrap();
                    let reused_prequant = match prequant_ref {
                        Some((m0, q0, xs0))
                            if q0 == qg
                                && m0.mat.chunks == first_gu.mat.chunks
                                && m0.group_chunks == first_gu.group_chunks
                                && m0.rht_block_size == first_gu.rht_block_size
                                && m0.rht_signs == first_gu.rht_signs =>
                        {
                            Some(xs0)
                        }
                        _ => None,
                    };
                    let use_xside_gu = if let Some(xs0) = reused_prequant {
                        xs0
                    } else {
                        let xs = quantize_grouped_activation_into(
                            first_gu,
                            &sc.x_norm,
                            qg,
                            &mut sc.moe_x_work,
                            &mut sc.moe_x_t0,
                            &mut sc.moe_x_t1,
                            &mut sc.moe_x_sc,
                        );
                        let pad = first_gu.mat.num_blocks * 256;
                        build_x_tw_lut_into(&sc.moe_x_t0, &sc.moe_x_t1, pad, xs, &mut sc.moe_x_lut);
                        xs
                    };
                    let gu_padded = first_gu.mat.num_blocks * 256;
                    let gu_ng = first_gu.num_groups;
                    let x_t0_gu = &sc.moe_x_t0[..gu_padded];
                    let x_t1_gu = if use_xside_gu { &sc.moe_x_t1[..gu_padded] } else { x_t0_gu };
                    let x_lut_gu: &[i8] = if sc.moe_x_lut.len() >= gu_padded * 16 {
                        &sc.moe_x_lut[..gu_padded * 16]
                    } else {
                        &[]
                    };
                    let x_sc_gu = &sc.moe_x_sc[..gu_ng];

                    let mut gate_ptrs = [0usize; 32];
                    let mut up_ptrs = [0usize; 32];
                    for k in 0..top_k {
                        gate_ptrs[k] = sc.moe_gate_bufs[k].as_mut_ptr() as usize;
                        up_ptrs[k] = sc.moe_up_bufs[k].as_mut_ptr() as usize;
                    }

                    if sc.moe_dn_t0.len() < top_k {
                        sc.moe_dn_work.resize_with(top_k, || Vec::with_capacity(e_inter));
                        sc.moe_dn_t0.resize_with(top_k, Vec::new);
                        sc.moe_dn_t1.resize_with(top_k, Vec::new);
                        sc.moe_dn_sc.resize_with(top_k, Vec::new);
                    }
                    if sc.moe_dn_lut.len() < top_k {
                        sc.moe_dn_lut.resize_with(top_k, Vec::new);
                    }
                    let mut dn_work_ptrs = [0usize; 32];
                    let mut dn_t0_vec_ptrs = [0usize; 32];
                    let mut dn_t1_vec_ptrs = [0usize; 32];
                    let mut dn_sc_vec_ptrs = [0usize; 32];
                    let mut dn_lut_vec_ptrs = [0usize; 32];
                    let mut dn_pads = [0usize; 32];
                    let mut dn_ngs = [0usize; 32];
                    for k in 0..top_k {
                        if let LinearWeight::HTwistDot { mat: md, .. } = &moe.experts[top_ids_slice[k]].down_proj {
                            let pad = md.mat.num_blocks * 256;
                            if sc.moe_dn_t0[k].len() < pad { sc.moe_dn_t0[k].resize(pad, 0); }
                            if sc.moe_dn_t1[k].len() < pad { sc.moe_dn_t1[k].resize(pad, 0); }
                            if sc.moe_dn_sc[k].len() < md.num_groups { sc.moe_dn_sc[k].resize(md.num_groups, 0.0); }
                            dn_pads[k] = pad;
                            dn_ngs[k] = md.num_groups;
                        }
                        dn_work_ptrs[k] = (&mut sc.moe_dn_work[k] as *mut Vec<f32>) as usize;
                        dn_t0_vec_ptrs[k] = (&mut sc.moe_dn_t0[k] as *mut Vec<i8>) as usize;
                        dn_t1_vec_ptrs[k] = (&mut sc.moe_dn_t1[k] as *mut Vec<i8>) as usize;
                        dn_sc_vec_ptrs[k] = (&mut sc.moe_dn_sc[k] as *mut Vec<f32>) as usize;
                        dn_lut_vec_ptrs[k] = (&mut sc.moe_dn_lut[k] as *mut Vec<i8>) as usize;
                    }

                    let mut dn_xside = [false; 32];
                    let dn_xside_ptr = dn_xside.as_mut_ptr() as usize;

                    if num_threads % top_k == 0 {
                        // FUSED 2-BARRIER MoE DECODE (zero shared atomic contention, L2-pinned per-expert
                        // threads in Wave 1 + balanced parallel Wave 2 with fused `axpy` into `sc.h`!):
                        // Wave 1: `g_size = num_threads / top_k` threads per expert compute Gate+Up+SwiGLU;
                        //         whichever of the `g_size` peers finishes last immediately quantizes `down_proj`
                        //         input (ZERO spin-waits, ZERO middle barrier!).
                        use std::sync::atomic::{AtomicUsize, Ordering};
                        #[repr(align(64))]
                        struct SyncFlag(AtomicUsize);
                        let flags: [SyncFlag; 32] = std::array::from_fn(|_| SyncFlag(AtomicUsize::new(0)));
                        let g_size = num_threads / top_k;
                        twindragon_kernels::parallel_run(num_threads, |tid, _| {
                            let k = tid / g_size;
                            let local = tid % g_size;
                            let exp = &moe.experts[top_ids_slice[k]];
                            let per_inter = ((e_inter + g_size - 1) / g_size + 3) & !3;
                            let r0 = (local * per_inter).min(e_inter);
                            let r1 = (r0 + per_inter).min(e_inter);
                            if r0 < r1 {
                                if let (
                                    LinearWeight::HTwistDot { mat: mg, .. },
                                    LinearWeight::HTwistDot { mat: mu, .. },
                                ) = (&exp.gate_proj, &exp.up_proj)
                                {
                                    let len = r1 - r0;
                                    let g_s = unsafe { std::slice::from_raw_parts_mut((gate_ptrs[k] as *mut f32).add(r0), len) };
                                    let u_s = unsafe { std::slice::from_raw_parts_mut((up_ptrs[k] as *mut f32).add(r0), len) };
                                    if !x_lut_gu.is_empty() {
                                        matvec_htwist_dot_grouped_rows_with_lut(mg, x_t0_gu, x_t1_gu, x_lut_gu, x_sc_gu, use_xside_gu, g_s, r0, r1);
                                        matvec_htwist_dot_grouped_rows_with_lut(mu, x_t0_gu, x_t1_gu, x_lut_gu, x_sc_gu, use_xside_gu, u_s, r0, r1);
                                    } else {
                                        matvec_htwist_dot_grouped_pair_rows_prequant(mg, mu, x_t0_gu, x_t1_gu, x_sc_gu, use_xside_gu, g_s, u_s, r0, r1);
                                    }
                                    for i in 0..len {
                                        let g = g_s[i];
                                        g_s[i] = (g / (1.0 + (-g).exp())) * u_s[i];
                                    }
                                }
                            }
                            if flags[k].0.fetch_add(1, Ordering::AcqRel) + 1 == g_size {
                                if let LinearWeight::HTwistDot { mat: md, qmax: qd } = &exp.down_proj {
                                    unsafe {
                                        let g_in = std::slice::from_raw_parts(gate_ptrs[k] as *const f32, e_inter);
                                        let wv = &mut *(dn_work_ptrs[k] as *mut Vec<f32>);
                                        let t0v = &mut *(dn_t0_vec_ptrs[k] as *mut Vec<i8>);
                                        let t1v = &mut *(dn_t1_vec_ptrs[k] as *mut Vec<i8>);
                                        let scv = &mut *(dn_sc_vec_ptrs[k] as *mut Vec<f32>);
                                        let lutv = &mut *(dn_lut_vec_ptrs[k] as *mut Vec<i8>);
                                        let xs = quantize_grouped_activation_into(md, g_in, *qd, wv, t0v, t1v, scv);
                                        build_x_tw_lut_into(t0v, t1v, dn_pads[k], xs, lutv);
                                        *(dn_xside_ptr as *mut bool).add(k) = xs;
                                    }
                                }
                            }
                        });
                    } else {
                        // Fallback for non-divisible `num_threads % top_k != 0`
                        let total_gu_rows = top_k * e_inter;
                        twindragon_kernels::parallel_run(num_threads, |tid, total| {
                            let per = (total_gu_rows + total - 1) / total;
                            let u0 = tid * per;
                            let u1 = (u0 + per).min(total_gu_rows);
                            let mut cur = u0;
                            while cur < u1 {
                                let k = cur / e_inter;
                                let r0 = cur % e_inter;
                                let r1 = (u1 - k * e_inter).min(e_inter);
                                let len = r1 - r0;
                                let exp = &moe.experts[top_ids_slice[k]];
                                if let (
                                    LinearWeight::HTwistDot { mat: mg, .. },
                                    LinearWeight::HTwistDot { mat: mu, .. },
                                ) = (&exp.gate_proj, &exp.up_proj)
                                {
                                    let g_s = unsafe { std::slice::from_raw_parts_mut((gate_ptrs[k] as *mut f32).add(r0), len) };
                                    let u_s = unsafe { std::slice::from_raw_parts_mut((up_ptrs[k] as *mut f32).add(r0), len) };
                                    matvec_htwist_dot_grouped_pair_rows_prequant(mg, mu, x_t0_gu, x_t1_gu, x_sc_gu, use_xside_gu, g_s, u_s, r0, r1);
                                    for i in 0..len {
                                        let g = g_s[i];
                                        g_s[i] = (g / (1.0 + (-g).exp())) * u_s[i];
                                    }
                                }
                                cur = k * e_inter + r1;
                            }
                        });
                        twindragon_kernels::parallel_run(num_threads, |tid, _| {
                            if tid < top_k {
                                if let LinearWeight::HTwistDot { mat: md, qmax: qd } = &moe.experts[top_ids_slice[tid]].down_proj {
                                    unsafe {
                                        let g_in = std::slice::from_raw_parts(gate_ptrs[tid] as *const f32, e_inter);
                                        let wv = &mut *(dn_work_ptrs[tid] as *mut Vec<f32>);
                                        let t0v = &mut *(dn_t0_vec_ptrs[tid] as *mut Vec<i8>);
                                        let t1v = &mut *(dn_t1_vec_ptrs[tid] as *mut Vec<i8>);
                                        let scv = &mut *(dn_sc_vec_ptrs[tid] as *mut Vec<f32>);
                                        let xs = quantize_grouped_activation_into(md, g_in, *qd, wv, t0v, t1v, scv);
                                        *(dn_xside_ptr as *mut bool).add(tid) = xs;
                                    }
                                }
                            }
                        });
                    }

                    // Wave 2: split output hidden rows `0..d` across all `num_threads`, fusing weighted reduction into `sc.h`!
                    let mut dn_t0_ptrs = [0usize; 32];
                    let mut dn_t1_ptrs = [0usize; 32];
                    let mut dn_sc_ptrs = [0usize; 32];
                    let mut dn_lut_ptrs = [0usize; 32];
                    let mut dn_lut_lens = [0usize; 32];
                    for k in 0..top_k {
                        dn_t0_ptrs[k] = sc.moe_dn_t0[k].as_ptr() as usize;
                        dn_t1_ptrs[k] = sc.moe_dn_t1[k].as_ptr() as usize;
                        dn_sc_ptrs[k] = sc.moe_dn_sc[k].as_ptr() as usize;
                        if sc.moe_dn_lut[k].len() >= dn_pads[k] * 16 {
                            dn_lut_ptrs[k] = sc.moe_dn_lut[k].as_ptr() as usize;
                            dn_lut_lens[k] = dn_pads[k] * 16;
                        }
                    }
                    let h_ptr = sc.h.as_mut_ptr() as usize;
                    twindragon_kernels::parallel_run(num_threads, |tid, total| {
                        let per = ((d + total - 1) / total + 3) & !3;
                        let r0 = tid * per;
                        if r0 >= d {
                            return;
                        }
                        let r1 = (r0 + per).min(d);
                        let r_len = r1 - r0;
                        let mut stack_tmp = [0.0f32; 512];
                        let mut heap_tmp = if r_len > 512 { vec![0.0f32; r_len] } else { Vec::new() };
                        let tmp: &mut [f32] = if r_len > 512 { &mut heap_tmp } else { &mut stack_tmp[..r_len] };
                        let h_dst = unsafe { std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(r0), r_len) };
                        for k in 0..top_k {
                            if let LinearWeight::HTwistDot { mat: md, .. } = &moe.experts[top_ids_slice[k]].down_proj {
                                let t0 = unsafe { std::slice::from_raw_parts(dn_t0_ptrs[k] as *const i8, dn_pads[k]) };
                                let t1 = if dn_xside[k] {
                                    unsafe { std::slice::from_raw_parts(dn_t1_ptrs[k] as *const i8, dn_pads[k]) }
                                } else {
                                    t0
                                };
                                let lut = if dn_lut_lens[k] > 0 {
                                    unsafe { std::slice::from_raw_parts(dn_lut_ptrs[k] as *const i8, dn_lut_lens[k]) }
                                } else {
                                    &[]
                                };
                                let sc_s = unsafe { std::slice::from_raw_parts(dn_sc_ptrs[k] as *const f32, dn_ngs[k]) };
                                matvec_htwist_dot_grouped_rows_with_lut(md, t0, t1, lut, sc_s, dn_xside[k], tmp, r0, r1);
                                axpy_f32_simd(top_w_slice[k], tmp, h_dst);
                            }
                        }
                    });
                } else if num_threads > 1 && top_k >= 2 {
                    // Single-barrier expert-parallel MoE decode (`num_threads <= top_k` or non-HTwistDot):
                    // zero heap allocations using pre-allocated `sc.moe_gate_bufs`/`sc.moe_up_bufs`,
                    // and shared `x_norm` quantization when all `top_k` experts share RHT signs!
                    let mut use_shared_gu = false;
                    let mut use_xside_gu = false;
                    let mut gu_padded = 0usize;
                    let mut gu_ng = 0usize;
                    if let Some((first_gu, qg)) = shared_htwist_gu {
                        use_xside_gu = quantize_grouped_activation_into(
                            first_gu,
                            &sc.x_norm,
                            qg,
                            &mut sc.moe_x_work,
                            &mut sc.moe_x_t0,
                            &mut sc.moe_x_t1,
                            &mut sc.moe_x_sc,
                        );
                        gu_padded = first_gu.mat.num_blocks * 256;
                        gu_ng = first_gu.num_groups;
                        use_shared_gu = true;
                    }
                    let x_ref = &sc.x_norm;
                    let x_t0_gu = &sc.moe_x_t0[..gu_padded];
                    let x_t1_gu = if use_xside_gu { &sc.moe_x_t1[..gu_padded] } else { x_t0_gu };
                    let x_sc_gu = &sc.moe_x_sc[..gu_ng];
                    let mut out_ptrs = [0usize; 32];
                    let mut gate_ptrs = [0usize; 32];
                    let mut up_ptrs = [0usize; 32];
                    for k in 0..top_k {
                        out_ptrs[k] = sc.moe_outs[k].as_mut_ptr() as usize;
                        gate_ptrs[k] = sc.moe_gate_bufs[k].as_mut_ptr() as usize;
                        up_ptrs[k] = sc.moe_up_bufs[k].as_mut_ptr() as usize;
                    }
                    twindragon_kernels::parallel_run(num_threads.min(top_k), |tid, total| {
                        let mut k = tid;
                        while k < top_k {
                            let exp = &moe.experts[top_ids_slice[k]];
                            let dst = unsafe { std::slice::from_raw_parts_mut(out_ptrs[k] as *mut f32, d) };
                            let g_buf = unsafe { std::slice::from_raw_parts_mut(gate_ptrs[k] as *mut f32, e_inter) };
                            let u_buf = unsafe { std::slice::from_raw_parts_mut(up_ptrs[k] as *mut f32, e_inter) };
                            if use_shared_gu {
                                if let (
                                    LinearWeight::HTwistDot { mat: mg, .. },
                                    LinearWeight::HTwistDot { mat: mu, .. },
                                ) = (&exp.gate_proj, &exp.up_proj)
                                {
                                    matvec_htwist_dot_grouped_pair_rows_prequant(mg, mu, x_t0_gu, x_t1_gu, x_sc_gu, use_xside_gu, g_buf, u_buf, 0, e_inter);
                                }
                            } else if let (
                                LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                LinearWeight::HTwistDot { mat: mu, .. },
                            ) = (&exp.gate_proj, &exp.up_proj)
                            {
                                matvec_htwist_dot_grouped_multi_par(
                                    &[mg, mu],
                                    x_ref,
                                    &mut [g_buf, u_buf],
                                    *qg,
                                    1,
                                );
                            } else {
                                exp.gate_proj.matvec(x_ref, g_buf, 1);
                                exp.up_proj.matvec(x_ref, u_buf, 1);
                            }
                            for i in 0..e_inter {
                                let g = g_buf[i];
                                g_buf[i] = (g / (1.0 + (-g).exp())) * u_buf[i];
                            }
                            exp.down_proj.matvec(g_buf, dst, 1);
                            k += total;
                        }
                    });
                    for k in 0..top_k {
                        axpy_f32_simd(top_w_slice[k], &sc.moe_outs[k], &mut sc.h);
                    }
                } else {
                    for k in 0..top_k {
                        let exp = &moe.experts[top_ids_slice[k]];
                        exp.gate_proj.matvec(&sc.x_norm, &mut sc.gate[..e_inter], num_threads);
                        exp.up_proj.matvec(&sc.x_norm, &mut sc.up[..e_inter], num_threads);
                        for i in 0..e_inter {
                            let g = sc.gate[i];
                            sc.gate[i] = (g / (1.0 + (-g).exp())) * sc.up[i];
                        }
                        exp.down_proj.matvec(&sc.gate[..e_inter], &mut sc.mlp_out, num_threads);
                        axpy_f32_simd(top_w_slice[k], &sc.mlp_out, &mut sc.h);
                    }
                }
                if let Some(sh) = moe.shared_expert.as_ref() {
                    let s_inter = sh.gate_proj.rows();
                    if sc.gate.len() < s_inter {
                        sc.gate.resize(s_inter, 0.0);
                    }
                    if sc.up.len() < s_inter {
                        sc.up.resize(s_inter, 0.0);
                    }
                    if let (
                        LinearWeight::HTwistDot { mat: mg, qmax: qg },
                        LinearWeight::HTwistDot { mat: mu, .. },
                    ) = (&sh.gate_proj, &sh.up_proj)
                    {
                        matvec_htwist_dot_grouped_multi_par(
                            &[mg, mu],
                            &sc.x_norm,
                            &mut [&mut sc.gate[..s_inter], &mut sc.up[..s_inter]],
                            *qg,
                            num_threads,
                        );
                    } else {
                        sh.gate_proj.matvec(&sc.x_norm, &mut sc.gate[..s_inter], num_threads);
                        sh.up_proj.matvec(&sc.x_norm, &mut sc.up[..s_inter], num_threads);
                    }
                    for i in 0..s_inter {
                        let g = sc.gate[i];
                        sc.gate[i] = (g / (1.0 + (-g).exp())) * sc.up[i];
                    }
                    sh.down_proj.matvec(&sc.gate[..s_inter], &mut sc.mlp_out, num_threads);
                    let scale = if let Some(gw) = moe.shared_expert_gate.as_ref() {
                        let z = dot_f32_simd(&sc.x_norm, gw);
                        1.0 / (1.0 + (-z).exp())
                    } else {
                        1.0
                    };
                    axpy_f32_simd(scale, &sc.mlp_out, &mut sc.h);
                }
                }
            }
        }
        if let Some(ls) = layer.layer_scalar {
            for v in &mut sc.h[..d] {
                *v *= ls;
            }
        }
    }

    /// Execute one autoregressive token step (zero allocations!), populating `sc.logits` if
    /// `compute_logits == true` (skipping `lm_head` during prompt prefill tokens!).
    /// Returns `(body_secs, total_secs)`.
    pub fn step_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        compute_logits: bool,
        num_threads: usize,
    ) -> (f64, f64) {
        let t0 = Instant::now();
        self.embed_token(token_id, &mut sc.h);
        for l in 0..self.cfg.num_hidden_layers {
            self.forward_layer_token(l, pos, kv, sc, num_threads);
        }
        rms_norm(&sc.h, &self.final_norm, self.cfg.rms_norm_eps, &mut sc.h_norm);
        let body_secs = t0.elapsed().as_secs_f64();
        if compute_logits {
            self.lm_head.matvec(&sc.h_norm, &mut sc.logits, num_threads);
            if let Some(cap) = self.cfg.final_logit_softcapping {
                apply_logit_softcap(&mut sc.logits, cap);
            }
        }
        let total_secs = t0.elapsed().as_secs_f64();
        (body_secs, total_secs)
    }

    /// Embed a token directly into `sc.h` (Stage 0 entry point for pipeline-parallel rings).
    pub fn embed_token_into(&self, token_id: u32, dst: &mut [f32]) {
        self.embed_token(token_id, dst);
    }

    /// Execute a contiguous slice of Transformer layers `[start_layer .. end_layer)` on the
    /// residual state currently held in `sc.h` (core primitive for N-node TCP pipeline rings).
    pub fn step_layer_range(
        &self,
        start_layer: usize,
        end_layer: usize,
        pos: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
    ) {
        for l in start_layer..end_layer {
            self.forward_layer_token(l, pos, kv, sc, num_threads);
        }
    }

    /// Apply final RMSNorm (and optional `lm_head`) to `sc.h` (final stage of a pipeline ring).
    pub fn finalize_hidden(&self, sc: &mut DecodeScratch, compute_logits: bool, num_threads: usize) {
        rms_norm(&sc.h, &self.final_norm, self.cfg.rms_norm_eps, &mut sc.h_norm);
        if compute_logits {
            self.lm_head.matvec(&sc.h_norm, &mut sc.logits, num_threads);
            if let Some(cap) = self.cfg.final_logit_softcapping {
                apply_logit_softcap(&mut sc.logits, cap);
            }
        }
    }

    /// Compute layer `layer_idx`'s `input_norm` (post-RMSNorm hidden state entering `layer_idx`).
    pub fn rms_norm_layer_input(&self, layer_idx: usize, h_resid: &[f32], out_norm: &mut [f32]) {
        let l = layer_idx.min(self.layers.len().saturating_sub(1));
        rms_norm(h_resid, &self.layers[l].input_norm, self.cfg.rms_norm_eps, out_norm);
    }

    /// Prefill `tokens[0..=pool_tok_idx]` on CPU and capture post-`input_norm` hidden state at
    /// `hook_layer` plus post-`final_norm` hidden state `h_L` at `pool_tok_idx` (no `lm_head`).
    /// Returns raw residual RMS entering `hook_layer` at `pool_tok_idx`.
    pub fn dump_anchor_states(
        &self,
        tokens: &[u32],
        hook_layer: usize,
        pool_tok_idx: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
        out_h_mid_norm: &mut [f32],
        out_h_final_norm: &mut [f32],
    ) -> f32 {
        assert!(!tokens.is_empty());
        let d = self.cfg.hidden_size;
        let eff_pool = pool_tok_idx.min(tokens.len() - 1);
        let eff_hook = hook_layer.min(self.layers.len().saturating_sub(1));
        kv.reset();

        for pos in 0..eff_pool {
            self.step_token(tokens[pos], pos, kv, sc, false, num_threads);
        }
        self.embed_token(tokens[eff_pool], &mut sc.h);
        self.step_layer_range(0, eff_hook, eff_pool, kv, sc, num_threads);
        let mut ss = 0.0f64;
        for &v in &sc.h[..d] {
            let vf = v as f64;
            ss += vf * vf;
        }
        let rms_mid_raw = (ss / (d.max(1) as f64)).sqrt() as f32;
        self.rms_norm_layer_input(eff_hook, &sc.h[..d], &mut out_h_mid_norm[..d]);

        self.step_layer_range(eff_hook, self.cfg.num_hidden_layers, eff_pool, kv, sc, num_threads);
        self.finalize_hidden(sc, false, num_threads);
        out_h_final_norm[..d].copy_from_slice(&sc.h_norm[..d]);
        rms_mid_raw
    }

    /// Prefill `tokens` starting at `start_pos`, invoking `mid_hook(&h_mid_norm, &mut h_mid_resid)`
    /// at `hook_layer` on the last prompt token before running `hook_layer..n_layers`, `final_norm`,
    /// and `lm_head`. Leaves `sc.h_norm` = `h_L` and `sc.logits` = pre-Port-B logits.
    pub fn prefill_with_mid_hook<F>(
        &self,
        tokens: &[u32],
        start_pos: usize,
        hook_layer: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
        mut mid_hook: F,
    ) -> (usize, f64)
    where
        F: FnMut(&[f32], &mut [f32]),
    {
        assert!(!tokens.is_empty());
        let t0 = Instant::now();
        let d = self.cfg.hidden_size;
        let eff_hook = hook_layer.min(self.layers.len().saturating_sub(1));

        if tokens.len() > 1 {
            let mut dummy_hn = Vec::new();
            self.prefill_internal(
                &tokens[..tokens.len() - 1],
                start_pos,
                kv,
                sc,
                num_threads,
                Some(&mut dummy_hn),
            );
        }
        let last_pos = start_pos + tokens.len() - 1;
        let last_tok = tokens[tokens.len() - 1];
        self.embed_token(last_tok, &mut sc.h);
        self.step_layer_range(0, eff_hook, last_pos, kv, sc, num_threads);

        let mut h_mid_norm = vec![0.0f32; d];
        self.rms_norm_layer_input(eff_hook, &sc.h[..d], &mut h_mid_norm);
        mid_hook(&h_mid_norm, &mut sc.h[..d]);

        self.step_layer_range(eff_hook, self.cfg.num_hidden_layers, last_pos, kv, sc, num_threads);
        self.finalize_hidden(sc, true, num_threads);
        (start_pos + tokens.len(), t0.elapsed().as_secs_f64())
    }

    /// Decode a single `token_id` at `pos`, invoking `mid_hook(&h_mid_norm, &mut h_mid_resid)`
    /// at `hook_layer` before running `hook_layer..n_layers`, `final_norm`, and `lm_head`.
    /// Leaves `sc.h_norm` = `h_L` and `sc.logits` = pre-Port-B logits.
    pub fn step_token_with_mid_hook<F>(
        &self,
        token_id: u32,
        pos: usize,
        hook_layer: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
        mut mid_hook: F,
    ) -> f64
    where
        F: FnMut(&[f32], &mut [f32]),
    {
        let t0 = Instant::now();
        let d = self.cfg.hidden_size;
        let eff_hook = hook_layer.min(self.layers.len().saturating_sub(1));

        self.embed_token(token_id, &mut sc.h);
        self.step_layer_range(0, eff_hook, pos, kv, sc, num_threads);

        let mut h_mid_norm = vec![0.0f32; d];
        self.rms_norm_layer_input(eff_hook, &sc.h[..d], &mut h_mid_norm);
        mid_hook(&h_mid_norm, &mut sc.h[..d]);

        self.step_layer_range(eff_hook, self.cfg.num_hidden_layers, pos, kv, sc, num_threads);
        self.finalize_hidden(sc, true, num_threads);
        t0.elapsed().as_secs_f64()
    }

    /// Build tiny (<1 MiB) worker-only `embed_bf16` + `lm_head` placeholders so ring workers
    /// never waste 1–2 GiB of RAM/VRAM on vocabulary tables they never execute.
    fn make_worker_dummy_head(d: usize) -> (Option<Vec<u16>>, LinearWeight, usize) {
        let dummy_vocab = 64usize;
        let embed_bf16 = Some(vec![0u16; dummy_vocab * d]);
        let lm_bf16 = LinearWeight::Bf16 {
            rows: dummy_vocab,
            cols: d,
            data: vec![0u16; dummy_vocab * d],
        };
        let lm_head = Self::quantize_bf16_htwist(&lm_bf16, 4, true, 127, 128, 0xD011, false, 1);
        (embed_bf16, lm_head, dummy_vocab)
    }

    /// Extract an independent worker-only `RuntimeModel` holding ONLY layers `[layer_start..layer_end)`
    /// (indexed `0 .. (layer_end - layer_start)`) plus tiny `<1 MiB` dummy vocab buffers.
    pub fn slice_layers(&self, layer_start: usize, layer_end: usize) -> Result<Self, String> {
        if layer_start >= layer_end || layer_end > self.layers.len() {
            return Err(format!(
                "invalid layer slice {layer_start}..{layer_end} (n_layers={})",
                self.layers.len()
            ));
        }
        let mut cfg = self.cfg.clone();
        cfg.num_hidden_layers = layer_end - layer_start;
        if !cfg.layer_types.is_empty() && layer_end <= cfg.layer_types.len() {
            cfg.layer_types = cfg.layer_types[layer_start..layer_end].to_vec();
        }
        let (embed_bf16, lm_head, dummy_vocab) = Self::make_worker_dummy_head(cfg.hidden_size);
        cfg.vocab_size = dummy_vocab;
        let layers = self.layers[layer_start..layer_end].to_vec();
        Ok(Self {
            cfg,
            embed_bf16,
            lm_head,
            final_norm: self.final_norm.clone(),
            layers,
            rope_cos: self.rope_cos.clone(),
            rope_sin: self.rope_sin.clone(),
            global_rope_cos: self.global_rope_cos.clone(),
            global_rope_sin: self.global_rope_sin.clone(),
            scalable_softmax_lut: self.scalable_softmax_lut.clone(),
            max_seq: self.max_seq,
            nested_cpu_mode: self.nested_cpu_mode,
            split_plane: None,
        })
    }

    /// Lazily load ONLY layers `[layer_start..layer_end)` from a `.gguf` or `.fspr` checkpoint.
    ///
    /// For `.gguf`, seeks directly to `layer_start` in O(1) without reading skipped layers from disk.
    /// For `.fspr`, streams past `< layer_start` at 1-layer peak RAM and stops at `layer_end`.
    /// Returns `(sliced_worker_model, total_model_layers, avg_layer_mb)`.
    pub fn load_checkpoint_layer_slice<P: AsRef<std::path::Path>>(
        path: P,
        max_seq: usize,
        layer_start: usize,
        layer_end: usize,
    ) -> Result<(Self, usize, f64), String> {
        use std::io::Read;
        let p = path.as_ref();
        let mut f = std::fs::File::open(p).map_err(|e| e.to_string())?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        drop(f);

        let (header, layers, total_layers) = if &magic == b"GGUF" {
            let (header, mut stream) = crate::gguf::GgufStream::open(p, max_seq)?;
            let total = header.cfg.num_hidden_layers;
            if layer_start >= layer_end || layer_end > total {
                return Err(format!("invalid GGUF layer slice {layer_start}..{layer_end} (total={total})"));
            }
            stream.seek_layer(layer_start);
            let mut out = Vec::with_capacity(layer_end - layer_start);
            for _ in layer_start..layer_end {
                let l = stream
                    .next_layer()?
                    .ok_or_else(|| "unexpected EOF in GGUF layer slice".to_string())?;
                out.push(l);
            }
            (header, out, total)
        } else {
            let (header, mut stream) = crate::format::FsprStream::open(p, max_seq)?;
            let total = header.cfg.num_hidden_layers;
            if layer_start >= layer_end || layer_end > total {
                return Err(format!("invalid FSPR layer slice {layer_start}..{layer_end} (total={total})"));
            }
            let mut out = Vec::with_capacity(layer_end - layer_start);
            for idx in 0..layer_end {
                let l = stream
                    .next_layer()?
                    .ok_or_else(|| "unexpected EOF in FSPR layer slice".to_string())?;
                if idx >= layer_start {
                    out.push(l);
                }
            }
            (header, out, total)
        };

        let mut cfg = header.cfg;
        cfg.num_hidden_layers = layers.len();
        if !cfg.layer_types.is_empty() && layer_end <= cfg.layer_types.len() {
            cfg.layer_types = cfg.layer_types[layer_start..layer_end].to_vec();
        }
        let (embed_bf16, lm_head, dummy_vocab) = Self::make_worker_dummy_head(cfg.hidden_size);
        cfg.vocab_size = dummy_vocab;
        let slice_bytes: usize = layers.iter().map(|l| l.body_bytes()).sum();
        let avg_layer_mb = (slice_bytes as f64) / (layers.len().max(1) as f64) / (1024.0 * 1024.0);
        let (global_rope_cos, global_rope_sin, scalable_softmax_lut) =
            Self::build_aux_tables(&cfg, header.max_seq);

        let model = Self {
            cfg,
            embed_bf16,
            lm_head,
            final_norm: header.final_norm,
            layers,
            rope_cos: header.rope_cos,
            rope_sin: header.rope_sin,
            global_rope_cos,
            global_rope_sin,
            scalable_softmax_lut,
            max_seq: header.max_seq,
            nested_cpu_mode: NestedCpuMode::Off,
            split_plane: None,
        };
        Ok((model, total_layers, avg_layer_mb))
    }

    /// Deterministic single-token forward pass for cross-hardware bit-exactness verification:
    /// - `det_mode == 0`: delegates to standard `step_token`.
    /// - `det_mode == 1`: uses associative `int64` power-of-two shift scales on every `HTwistDot`
    ///   linear projection, keeping standard FP32 non-linearities.
    /// - `det_mode == 2`: uses associative `int64` power-of-two shift scales on every linear
    ///   projection AND fixed-order IEEE-754 non-FMA non-linearities (`RMSNorm`, `RoPE`, `SDPA`,
    ///   `SiLU`, `MoE` router with `expf_det`) for bit-identical (`0 ULP`) end-to-end logits across
    ///   x86_64 CPU, AArch64 CPU, Apple Metal, and NVIDIA CUDA.
    pub fn step_token_det(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        compute_logits: bool,
        det_mode: u32,
        num_threads: usize,
    ) -> (f64, f64) {
        if det_mode == 0 {
            return self.step_token(token_id, pos, kv, sc, compute_logits, num_threads);
        }
        let t0 = Instant::now();
        let cfg = &self.cfg;
        let d = cfg.hidden_size;
        let hd = cfg.head_dim;
        let half = hd / 2;
        let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let full_det = det_mode >= 2;

        let rms_det = |x: &[f32], w: &[f32], eps: f32, out: &mut [f32]| {
            let mut ss = 0.0f32;
            for &v in x {
                ss = ss + v * v;
            }
            let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
            for i in 0..x.len() {
                out[i] = (x[i] * inv) * w[i];
            }
        };

        self.embed_token(token_id, &mut sc.h);
        for layer_idx in 0..cfg.num_hidden_layers {
            let layer = &self.layers[layer_idx];
            if full_det {
                rms_det(&sc.h, &layer.input_norm, cfg.rms_norm_eps, &mut sc.x_norm);
            } else {
                rms_norm(&sc.h, &layer.input_norm, cfg.rms_norm_eps, &mut sc.x_norm);
            }

            layer.q_proj.matvec_pow2_i64(&sc.x_norm, &mut sc.q, num_threads);
            layer.k_proj.matvec_pow2_i64(&sc.x_norm, &mut sc.k, num_threads);
            layer.v_proj.matvec_pow2_i64(&sc.x_norm, &mut sc.v, num_threads);

            if let Some(qb) = layer.q_bias.as_ref() {
                for i in 0..sc.q.len() { sc.q[i] = sc.q[i] + qb[i]; }
            }
            if let Some(kb) = layer.k_bias.as_ref() {
                for i in 0..sc.k.len() { sc.k[i] = sc.k[i] + kb[i]; }
            }
            if let Some(vb) = layer.v_bias.as_ref() {
                for i in 0..sc.v.len() { sc.v[i] = sc.v[i] + vb[i]; }
            }

            let cos = &self.rope_cos[pos * half..(pos + 1) * half];
            let sin = &self.rope_sin[pos * half..(pos + 1) * half];
            if full_det {
                if let Some(kn) = layer.k_norm.as_ref() {
                    if kn.len() == hd {
                        for h in 0..cfg.num_key_value_heads {
                            let sl = &mut sc.k[h * hd..(h + 1) * hd];
                            let mut ss = 0.0f32;
                            for &v in sl.iter() { ss = ss + v * v; }
                            let inv = 1.0f32 / (ss / (hd as f32) + cfg.rms_norm_eps).sqrt();
                            for j in 0..hd { sl[j] = (sl[j] * inv) * kn[j]; }
                        }
                    } else {
                        let mut tmp = vec![0.0f32; sc.k.len()];
                        rms_det(&sc.k, kn, cfg.rms_norm_eps, &mut tmp);
                        sc.k.copy_from_slice(&tmp);
                    }
                }
                if let Some(qn) = layer.q_norm.as_ref() {
                    if qn.len() == hd {
                        for h in 0..cfg.num_attention_heads {
                            let sl = &mut sc.q[h * hd..(h + 1) * hd];
                            let mut ss = 0.0f32;
                            for &v in sl.iter() { ss = ss + v * v; }
                            let inv = 1.0f32 / (ss / (hd as f32) + cfg.rms_norm_eps).sqrt();
                            for j in 0..hd { sl[j] = (sl[j] * inv) * qn[j]; }
                        }
                    } else {
                        let mut tmp = vec![0.0f32; sc.q.len()];
                        rms_det(&sc.q, qn, cfg.rms_norm_eps, &mut tmp);
                        sc.q.copy_from_slice(&tmp);
                    }
                }
                for h in 0..cfg.num_key_value_heads {
                    let base = h * hd;
                    for j in 0..half {
                        let x0 = sc.k[base + j];
                        let x1 = sc.k[base + j + half];
                        let c = cos[j];
                        let s = sin[j];
                        sc.k[base + j] = x0 * c - x1 * s;
                        sc.k[base + j + half] = x1 * c + x0 * s;
                    }
                }
                for h in 0..cfg.num_attention_heads {
                    let base = h * hd;
                    for j in 0..half {
                        let x0 = sc.q[base + j];
                        let x1 = sc.q[base + j + half];
                        let c = cos[j];
                        let s = sin[j];
                        sc.q[base + j] = x0 * c - x1 * s;
                        sc.q[base + j + half] = x1 * c + x0 * s;
                    }
                }
            } else {
                if let Some(kn) = layer.k_norm.as_ref() {
                    apply_qk_norm(&mut sc.k, kn, cfg.num_key_value_heads, hd, cfg.rms_norm_eps, &mut sc.qk_tmp);
                }
                if let Some(qn) = layer.q_norm.as_ref() {
                    apply_qk_norm(&mut sc.q, qn, cfg.num_attention_heads, hd, cfg.rms_norm_eps, &mut sc.qk_tmp);
                }
                apply_rope(&mut sc.k, cfg.num_key_value_heads, hd, cos, sin);
                apply_rope(&mut sc.q, cfg.num_attention_heads, hd, cos, sin);
            }

            kv.write(layer_idx, pos, &sc.k, &sc.v);
            sc.attn_concat.fill(0.0);
            for head in 0..cfg.num_attention_heads {
                let kv_head = head / gqa_group;
                let qh = &sc.q[head * hd..(head + 1) * hd];
                let mut max_s = f32::NEG_INFINITY;
                for t in 0..=pos {
                    let s = kv.dot_k(layer_idx, t, kv_head, qh) * inv_sqrt_hd;
                    sc.scores[t] = s;
                    if s > max_s { max_s = s; }
                }
                let mut sum_exp = 0.0f32;
                for t in 0..=pos {
                    let e = if full_det { expf_det(sc.scores[t] - max_s) } else { (sc.scores[t] - max_s).exp() };
                    sc.scores[t] = e;
                    sum_exp = sum_exp + e;
                }
                let inv_sum = 1.0f32 / sum_exp;
                let dst = &mut sc.attn_concat[head * hd..(head + 1) * hd];
                for t in 0..=pos {
                    let p = sc.scores[t] * inv_sum;
                    kv.axpy_v(layer_idx, t, kv_head, p, dst);
                }
            }

            layer.o_proj.matvec_pow2_i64(&sc.attn_concat, &mut sc.attn_out, num_threads);
            for i in 0..d { sc.h[i] = sc.h[i] + sc.attn_out[i]; }

            if full_det {
                rms_det(&sc.h, &layer.post_attn_norm, cfg.rms_norm_eps, &mut sc.x_norm);
            } else {
                rms_norm(&sc.h, &layer.post_attn_norm, cfg.rms_norm_eps, &mut sc.x_norm);
            }

            match &layer.mlp {
                LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                    let inter = cfg.intermediate_size;
                    gate_proj.matvec_pow2_i64(&sc.x_norm, &mut sc.gate[..inter], num_threads);
                    up_proj.matvec_pow2_i64(&sc.x_norm, &mut sc.up[..inter], num_threads);
                    for i in 0..inter {
                        let g = sc.gate[i];
                        let sig = if full_det {
                            1.0f32 / (1.0f32 + expf_det(-g))
                        } else {
                            1.0f32 / (1.0f32 + (-g).exp())
                        };
                        sc.gate[i] = (g * sig) * sc.up[i];
                    }
                    down_proj.matvec_pow2_i64(&sc.gate[..inter], &mut sc.mlp_out, num_threads);
                    for i in 0..d { sc.h[i] = sc.h[i] + sc.mlp_out[i]; }
                }
                LayerMlp::Moe(moe) => {
                    let ne = moe.num_experts;
                    let top_k = moe.top_k;
                    let moe_inter = cfg.expert_inter();
                    let mut rlogits = vec![0.0f32; ne];
                    let mut rmax = f32::NEG_INFINITY;
                    for e in 0..ne {
                        let row = &moe.router_gate[e * d..(e + 1) * d];
                        let mut s = 0.0f32;
                        for j in 0..d { s = s + row[j] * sc.x_norm[j]; }
                        rlogits[e] = s;
                        if s > rmax { rmax = s; }
                    }
                    let mut rsum = 0.0f32;
                    for e in 0..ne {
                        let ex = if full_det { expf_det(rlogits[e] - rmax) } else { (rlogits[e] - rmax).exp() };
                        rlogits[e] = ex;
                        rsum = rsum + ex;
                    }
                    let inv_rsum = 1.0f32 / rsum;
                    for e in 0..ne { rlogits[e] = rlogits[e] * inv_rsum; }
                    let mut used = vec![false; ne];
                    let mut top_ids = vec![0usize; top_k];
                    let mut top_w = vec![0.0f32; top_k];
                    let mut wsum = 0.0f32;
                    for k in 0..top_k {
                        let mut best_i = 0usize;
                        let mut best_v = -1.0f32;
                        for e in 0..ne {
                            if !used[e] && rlogits[e] > best_v {
                                best_v = rlogits[e];
                                best_i = e;
                            }
                        }
                        used[best_i] = true;
                        top_ids[k] = best_i;
                        top_w[k] = best_v;
                        wsum = wsum + best_v;
                    }
                    if moe.norm_topk_prob && wsum > 0.0 {
                        let inv_w = 1.0f32 / wsum;
                        for k in 0..top_k { top_w[k] = top_w[k] * inv_w; }
                    }
                    let mut moe_acc = vec![0.0f32; d];
                    for k in 0..top_k {
                        let exp = &moe.experts[top_ids[k]];
                        exp.gate_proj.matvec_pow2_i64(&sc.x_norm, &mut sc.gate[..moe_inter], num_threads);
                        exp.up_proj.matvec_pow2_i64(&sc.x_norm, &mut sc.up[..moe_inter], num_threads);
                        for i in 0..moe_inter {
                            let g = sc.gate[i];
                            let sig = if full_det {
                                1.0f32 / (1.0f32 + expf_det(-g))
                            } else {
                                1.0f32 / (1.0f32 + (-g).exp())
                            };
                            sc.gate[i] = (g * sig) * sc.up[i];
                        }
                        exp.down_proj.matvec_pow2_i64(&sc.gate[..moe_inter], &mut sc.mlp_out, num_threads);
                        let wk = top_w[k];
                        for i in 0..d { moe_acc[i] = moe_acc[i] + wk * sc.mlp_out[i]; }
                    }
                    for i in 0..d { sc.h[i] = sc.h[i] + moe_acc[i]; }
                }
            }
        }
        if full_det {
            rms_det(&sc.h, &self.final_norm, cfg.rms_norm_eps, &mut sc.h_norm);
        } else {
            rms_norm(&sc.h, &self.final_norm, cfg.rms_norm_eps, &mut sc.h_norm);
        }
        let body_secs = t0.elapsed().as_secs_f64();
        if compute_logits {
            self.lm_head.matvec_pow2_i64(&sc.h_norm, &mut sc.logits, num_threads);
        }
        let total_secs = t0.elapsed().as_secs_f64();
        (body_secs, total_secs)
    }

    /// Execute batched prefill returning the final-normed hidden states for every token in `tokens`
    /// when `collect_all_hidden == true`, or populating `sc.logits` for the last token when `false`.
    fn prefill_internal(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
        mut all_normed_hidden: Option<&mut Vec<Vec<f32>>>,
    ) -> (usize, f64) {
        assert!(!tokens.is_empty());
        let t0 = Instant::now();
        let can_batch = tokens.len() >= 4
            && self.cfg.model_arch == ModelArch::Standard
            && self.cfg.hidden_act == HiddenAct::Silu
            && self.cfg.final_logit_softcapping.is_none()
            && self.cfg.sliding_window.is_none()
            && !self.cfg.attention_k_eq_v
            && !self.cfg.has_attn_gate
            && self.cfg.moe_first_layer == 0
            && self
                .layers
                .first()
                .map(|l| l.q_proj.supports_batched_prefill())
                .unwrap_or(false);

        if !can_batch {
            for (i, &tok) in tokens.iter().enumerate() {
                let is_last = i + 1 == tokens.len();
                let need_logits = all_normed_hidden.is_none() && is_last;
                self.step_token(tok, start_pos + i, kv, sc, need_logits, num_threads);
                if let Some(ref mut dst) = all_normed_hidden {
                    dst.push(sc.h_norm.clone());
                }
            }
            return (start_pos + tokens.len(), t0.elapsed().as_secs_f64());
        }

        let use_fast_gemm = (batched_gemm_available() || has_avx512_vnni_htwist_dot()) && tokens.len() >= 8;
        // Release pool worker spin during Apple Accelerate GCD AMX, and lower spin budget on
        // high-core (>16T) Linux servers to eliminate cross-CCD coherence spin storms between
        // batched prefill barriers.
        let _spin_guard = if apple_amx_available() && tokens.len() >= 8 {
            Some(SpinLimitGuard::set(0))
        } else if num_threads > 16 {
            Some(SpinLimitGuard::set(16_384))
        } else {
            None
        };

        let cfg = &self.cfg;
        let d = cfg.hidden_size;
        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let half = hd / 2;
        let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let max_b = if use_fast_gemm { 256usize } else { 4usize };
        let alloc_b = tokens.len().min(max_b);

        let mut h_b = vec![vec![0.0f32; d]; alloc_b];
        let mut xn_b = vec![vec![0.0f32; d]; alloc_b];
        let mut q_b = vec![vec![0.0f32; qd]; alloc_b];
        let mut k_b = vec![vec![0.0f32; kvd]; alloc_b];
        let mut v_b = vec![vec![0.0f32; kvd]; alloc_b];
        let mut attn_b = vec![vec![0.0f32; qd]; alloc_b];
        let mut out_b = vec![vec![0.0f32; d]; alloc_b];
        let mut gate_b = vec![vec![0.0f32; inter.max(cfg.expert_inter())]; alloc_b];
        let mut up_b = vec![vec![0.0f32; inter.max(cfg.expert_inter())]; alloc_b];
        // Reusable MoE prefill scratch (allocated once across all layers to avoid 48x malloc/memset!)
        let mut moe_partial_h: Vec<f32> = Vec::new();
        let mut moe_x_rht: Vec<f32> = Vec::new();
        let mut moe_x_xt0: Vec<i8> = Vec::new();
        let mut moe_x_xsc: Vec<f32> = Vec::new();

        let mut idx = 0usize;
        while idx < tokens.len() {
            let b = (tokens.len() - idx).min(max_b);
            let norm_t = prefill_elementwise_threads(num_threads, b, d);
            let rope_t = prefill_elementwise_threads(num_threads, b, qd + kvd);
            let swiglu_t = prefill_elementwise_threads(num_threads, b, inter);
            for k in 0..b {
                self.embed_token(tokens[idx + k], &mut h_b[k]);
            }

            for l in 0..cfg.num_hidden_layers {
                let layer = &self.layers[l];
                if b >= 32 && norm_t > 1 {
                    let h_ref = &h_b[..b];
                    let xn_ptrs: Vec<usize> = xn_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                    let in_norm = &layer.input_norm;
                    let eps = cfg.rms_norm_eps;
                    twindragon_kernels::parallel_run(norm_t, |tid, total| {
                        let per = (b + total - 1) / total;
                        let t0 = tid * per;
                        let t1 = (t0 + per).min(b);
                        for k in t0..t1 {
                            let dst = unsafe { std::slice::from_raw_parts_mut(xn_ptrs[k] as *mut f32, d) };
                            rms_norm(&h_ref[k], in_norm, eps, dst);
                        }
                    });
                } else {
                    for k in 0..b {
                        rms_norm(&h_b[k], &layer.input_norm, cfg.rms_norm_eps, &mut xn_b[k]);
                    }
                }
                {
                    let xn_refs: Vec<&[f32]> = xn_b[..b].iter().map(|v| v.as_slice()).collect();
                    let mut q_muts: Vec<&mut [f32]> = q_b[..b].iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut k_muts: Vec<&mut [f32]> = k_b[..b].iter_mut().map(|v| v.as_mut_slice()).collect();
                    let mut v_muts: Vec<&mut [f32]> = v_b[..b].iter_mut().map(|v| v.as_mut_slice()).collect();
                    if let (
                        LinearWeight::HTwistDot { mat: mq, qmax: qq },
                        LinearWeight::HTwistDot { mat: mk, .. },
                        LinearWeight::HTwistDot { mat: mv, .. },
                    ) = (&layer.q_proj, &layer.k_proj, &layer.v_proj)
                    {
                        matmat_htwist_dot_grouped_multi_par(
                            &[mq, mk, mv],
                            &xn_refs,
                            &mut [&mut q_muts, &mut k_muts, &mut v_muts],
                            *qq,
                            num_threads,
                        );
                    } else {
                        layer.q_proj.matmat(&xn_refs, &mut q_muts, num_threads);
                        layer.k_proj.matmat(&xn_refs, &mut k_muts, num_threads);
                        layer.v_proj.matmat(&xn_refs, &mut v_muts, num_threads);
                    }
                }

                // Optional Q/K/V attention biases across prefill batch (e.g. Qwen2 / Qwen2.5)
                if let Some(qb) = layer.q_bias.as_ref() {
                    for k in 0..b {
                        for (y, &bv) in q_b[k].iter_mut().zip(qb.iter()) {
                            *y += bv;
                        }
                    }
                }
                if let Some(kb) = layer.k_bias.as_ref() {
                    for k in 0..b {
                        for (y, &bv) in k_b[k].iter_mut().zip(kb.iter()) {
                            *y += bv;
                        }
                    }
                }
                if let Some(vb) = layer.v_bias.as_ref() {
                    for k in 0..b {
                        for (y, &bv) in v_b[k].iter_mut().zip(vb.iter()) {
                            *y += bv;
                        }
                    }
                }

                // 1) Fused parallel Per-token QK-Norm + RoPE + KV-Cache write (zero serial bottleneck!)
                if b >= 8 && rope_t > 1 {
                    assert!(start_pos + idx + b <= kv.max_seq, "KV cache overflow");
                    let q_ptrs: Vec<usize> = q_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                    let k_ptrs: Vec<usize> = k_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                    let v_ref = &v_b[..b];
                    let kv_ref: &KvCache = kv;
                    twindragon_kernels::parallel_run(rope_t, |tid, total| {
                        let per = (b + total - 1) / total;
                        let t_start = tid * per;
                        let t_end = (t_start + per).min(b);
                        let max_qk = qd.max(kvd).max(hd);
                        let mut qk_stack = [0.0f32; 4096];
                        let mut qk_heap: Vec<f32> = if max_qk > 4096 { vec![0.0f32; max_qk] } else { Vec::new() };
                        let qk_buf: &mut [f32] = if max_qk > 4096 { &mut qk_heap } else { &mut qk_stack[..max_qk] };
                        for k in t_start..t_end {
                            let pos = start_pos + idx + k;
                            let q_slice = unsafe { std::slice::from_raw_parts_mut(q_ptrs[k] as *mut f32, qd) };
                            let k_slice = unsafe { std::slice::from_raw_parts_mut(k_ptrs[k] as *mut f32, kvd) };
                            if let Some(qn) = layer.q_norm.as_ref() {
                                apply_qk_norm(q_slice, qn, cfg.num_attention_heads, hd, cfg.rms_norm_eps, qk_buf);
                            }
                            if let Some(kn) = layer.k_norm.as_ref() {
                                apply_qk_norm(k_slice, kn, cfg.num_key_value_heads, hd, cfg.rms_norm_eps, qk_buf);
                            }
                            let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                            let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                            apply_rope(q_slice, cfg.num_attention_heads, hd, cos, sin);
                            apply_rope(k_slice, cfg.num_key_value_heads, hd, cos, sin);
                            unsafe {
                                kv_ref.write_disjoint(l, pos, k_slice, &v_ref[k]);
                            }
                        }
                    });
                    if start_pos + idx + b > kv.current_len {
                        kv.current_len = start_pos + idx + b;
                    }
                } else {
                    for k in 0..b {
                        let pos = start_pos + idx + k;
                        if let Some(qn) = layer.q_norm.as_ref() {
                            apply_qk_norm(&mut q_b[k], qn, cfg.num_attention_heads, hd, cfg.rms_norm_eps, &mut sc.qk_tmp);
                        }
                        if let Some(kn) = layer.k_norm.as_ref() {
                            apply_qk_norm(&mut k_b[k], kn, cfg.num_key_value_heads, hd, cfg.rms_norm_eps, &mut sc.qk_tmp);
                        }
                        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                        let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                        apply_rope(&mut q_b[k], cfg.num_attention_heads, hd, cos, sin);
                        apply_rope(&mut k_b[k], cfg.num_key_value_heads, hd, cos, sin);
                        kv.write(l, pos, &k_b[k], &v_b[k]);
                    }
                }

                // 2) Parallel causal GQA attention (with register-resident AVX-512F I8 KV kernel!)
                let n_heads = cfg.num_attention_heads;
                let total_tasks = b * n_heads;
                let max_pos = start_pos + idx + b;
                let attn_t = prefill_effective_threads(num_threads, total_tasks.saturating_mul(64), max_pos, hd)
                    .min(total_tasks.max(1));
                if total_tasks >= 16 && attn_t > 1 {
                    let attn_ptrs: Vec<usize> = attn_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                    let q_ref = &q_b[..b];
                    let kv_ref: &KvCache = kv;
                    twindragon_kernels::parallel_run(attn_t, |tid, total| {
                        let mut local_scores = [0.0f32; 512];
                        let mut dyn_scores: Vec<f32> = if max_pos > 512 { vec![0.0f32; max_pos] } else { Vec::new() };
                        let scores: &mut [f32] = if max_pos > 512 { &mut dyn_scores } else { &mut local_scores[..max_pos] };
                        // Strided assignment balances causal triangular workload (short vs long pos) evenly!
                        let mut task = tid;
                        while task < total_tasks {
                            let k = task / n_heads;
                            let head = task % n_heads;
                            let pos = start_pos + idx + k;
                            let kv_head = head / gqa_group;
                            let qh = &q_ref[k][head * hd..(head + 1) * hd];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut((attn_ptrs[k] as *mut f32).add(head * hd), hd)
                            };
                            if !kv_ref.attn_head_i8_fast(l, kv_head, pos, qh, inv_sqrt_hd, scores, dst) {
                                let mut max_s = f32::NEG_INFINITY;
                                for t in 0..=pos {
                                    let s = kv_ref.dot_k(l, t, kv_head, qh) * inv_sqrt_hd;
                                    scores[t] = s;
                                    if s > max_s {
                                        max_s = s;
                                    }
                                }
                                let mut sum_exp = 0.0f32;
                                for t in 0..=pos {
                                    let e = (scores[t] - max_s).exp();
                                    scores[t] = e;
                                    sum_exp += e;
                                }
                                let inv_sum = 1.0 / sum_exp;
                                dst.fill(0.0);
                                for t in 0..=pos {
                                    let p = scores[t] * inv_sum;
                                    kv_ref.axpy_v(l, t, kv_head, p, dst);
                                }
                            }
                            task += total;
                        }
                    });
                } else {
                    for k in 0..b {
                        let pos = start_pos + idx + k;
                        attn_b[k].fill(0.0);
                        for head in 0..n_heads {
                            let kv_head = head / gqa_group;
                            let qh = &q_b[k][head * hd..(head + 1) * hd];
                            let mut max_s = f32::NEG_INFINITY;
                            for t in 0..=pos {
                                let s = kv.dot_k(l, t, kv_head, qh) * inv_sqrt_hd;
                                sc.scores[t] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_exp = 0.0f32;
                            for t in 0..=pos {
                                let e = (sc.scores[t] - max_s).exp();
                                sc.scores[t] = e;
                                sum_exp += e;
                            }
                            let inv_sum = 1.0 / sum_exp;
                            let dst = &mut attn_b[k][head * hd..(head + 1) * hd];
                            for t in 0..=pos {
                                let p = sc.scores[t] * inv_sum;
                                kv.axpy_v(l, t, kv_head, p, dst);
                            }
                        }
                    }
                }

                {
                    let a_refs: Vec<&[f32]> = attn_b[..b].iter().map(|v| v.as_slice()).collect();
                    let mut o_muts: Vec<&mut [f32]> = out_b[..b].iter_mut().map(|v| v.as_mut_slice()).collect();
                    layer.o_proj.matmat(&a_refs, &mut o_muts, num_threads);
                }
                if b >= 16 && norm_t > 1 {
                    let h_ptrs: Vec<usize> = h_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                    let xn_ptrs: Vec<usize> = xn_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                    let o_ref = &out_b[..b];
                    let post_norm = &layer.post_attn_norm;
                    let eps = cfg.rms_norm_eps;
                    twindragon_kernels::parallel_run(norm_t, |tid, total| {
                        let per = (b + total - 1) / total;
                        let t0 = tid * per;
                        let t1 = (t0 + per).min(b);
                        for k in t0..t1 {
                            let hs = unsafe { std::slice::from_raw_parts_mut(h_ptrs[k] as *mut f32, d) };
                            let xs = unsafe { std::slice::from_raw_parts_mut(xn_ptrs[k] as *mut f32, d) };
                            let os = &o_ref[k];
                            for i in 0..d {
                                hs[i] += os[i];
                            }
                            rms_norm(hs, post_norm, eps, xs);
                        }
                    });
                } else {
                    for k in 0..b {
                        for i in 0..d {
                            h_b[k][i] += out_b[k][i];
                        }
                        rms_norm(&h_b[k], &layer.post_attn_norm, cfg.rms_norm_eps, &mut xn_b[k]);
                    }
                }

                match &layer.mlp {
                    LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                        if self.nested_cpu_mode != NestedCpuMode::Off {
                            if let (
                                LinearWeight::HTwistNestedSoa { mat: mg, qmax: qg },
                                LinearWeight::HTwistNestedSoa { mat: mu, .. },
                                LinearWeight::HTwistNestedSoa { mat: md, .. },
                            ) = (gate_proj, up_proj, down_proj)
                            {
                                let sw_cfg = match self.nested_cpu_mode {
                                    NestedCpuMode::Off | NestedCpuMode::FullH4 | NestedCpuMode::ProbGatedMoe { .. } => {
                                        NestedSwiGluConfig::FULL_H4
                                    }
                                    NestedCpuMode::FastH2 => NestedSwiGluConfig::FAST_H2,
                                    NestedCpuMode::SwiGluDynamic(c) | NestedCpuMode::Stacked { swiglu: c, .. } => c,
                                };
                                let xn_ref = &xn_b[..b];
                                let h_ptrs: Vec<usize> =
                                    h_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                                if b >= 2 && num_threads > 1 {
                                    twindragon_kernels::parallel_run(num_threads.min(b), |tid, total| {
                                        let mut tmp = vec![0.0f32; d];
                                        let mut k = tid;
                                        while k < b {
                                            swiglu_nested_cpu_par(mg, mu, md, &xn_ref[k], *qg, sw_cfg, &mut tmp, 1);
                                            let hs = unsafe { std::slice::from_raw_parts_mut(h_ptrs[k] as *mut f32, d) };
                                            add_f32_simd(&tmp, hs);
                                            k += total;
                                        }
                                    });
                                } else {
                                    let mut tmp = vec![0.0f32; d];
                                    for k in 0..b {
                                        swiglu_nested_cpu_par(mg, mu, md, &xn_ref[k], *qg, sw_cfg, &mut tmp, num_threads);
                                        add_f32_simd(&tmp, &mut h_b[k]);
                                    }
                                }
                                continue;
                            }
                        }
                        {
                            let xn_refs: Vec<&[f32]> = xn_b[..b].iter().map(|v| v.as_slice()).collect();
                            let mut g_muts: Vec<&mut [f32]> =
                                gate_b[..b].iter_mut().map(|v| &mut v[..inter]).collect();
                            let mut u_muts: Vec<&mut [f32]> =
                                up_b[..b].iter_mut().map(|v| &mut v[..inter]).collect();
                            if let (
                                LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                LinearWeight::HTwistDot { mat: mu, .. },
                            ) = (gate_proj, up_proj)
                            {
                                matmat_htwist_dot_grouped_multi_par(
                                    &[mg, mu],
                                    &xn_refs,
                                    &mut [&mut g_muts, &mut u_muts],
                                    *qg,
                                    num_threads,
                                );
                            } else {
                                gate_proj.matmat(&xn_refs, &mut g_muts, num_threads);
                                up_proj.matmat(&xn_refs, &mut u_muts, num_threads);
                            }
                        }
                        if b >= 8 && swiglu_t > 1 {
                            let g_ptrs: Vec<usize> = gate_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                            let u_ref = &up_b[..b];
                            twindragon_kernels::parallel_run(swiglu_t, |tid, total| {
                                let per = (b + total - 1) / total;
                                let t_start = tid * per;
                                let t_end = (t_start + per).min(b);
                                for k in t_start..t_end {
                                    let gs = unsafe { std::slice::from_raw_parts_mut(g_ptrs[k] as *mut f32, inter) };
                                    let us = &u_ref[k];
                                    for i in 0..inter {
                                        let g = gs[i];
                                        gs[i] = (g / (1.0 + (-g).exp())) * us[i];
                                    }
                                }
                            });
                        } else {
                            for k in 0..b {
                                for i in 0..inter {
                                    let g = gate_b[k][i];
                                    gate_b[k][i] = (g / (1.0 + (-g).exp())) * up_b[k][i];
                                }
                            }
                        }
                        {
                            let g_refs: Vec<&[f32]> = gate_b[..b].iter().map(|v| &v[..inter]).collect();
                            let mut d_muts: Vec<&mut [f32]> = out_b[..b].iter_mut().map(|v| v.as_mut_slice()).collect();
                            down_proj.matmat(&g_refs, &mut d_muts, num_threads);
                        }
                        if b >= 32 && norm_t > 1 {
                            let h_ptrs: Vec<usize> = h_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                            let o_ref = &out_b[..b];
                            twindragon_kernels::parallel_run(norm_t, |tid, total| {
                                let per = (b + total - 1) / total;
                                let t0 = tid * per;
                                let t1 = (t0 + per).min(b);
                                for k in t0..t1 {
                                    let hs = unsafe { std::slice::from_raw_parts_mut(h_ptrs[k] as *mut f32, d) };
                                    let os = &o_ref[k];
                                    for i in 0..d {
                                        hs[i] += os[i];
                                    }
                                }
                            });
                        } else {
                            for k in 0..b {
                                for i in 0..d {
                                    h_b[k][i] += out_b[k][i];
                                }
                            }
                        }
                    }
                    LayerMlp::Moe(moe) => {
                        if self.nested_cpu_mode != NestedCpuMode::Off
                            && matches!(
                                (&moe.experts[0].gate_proj, &moe.experts[0].up_proj, &moe.experts[0].down_proj),
                                (
                                    LinearWeight::HTwistNestedSoa { .. },
                                    LinearWeight::HTwistNestedSoa { .. },
                                    LinearWeight::HTwistNestedSoa { .. },
                                )
                            )
                        {
                            let n_exp = moe.num_experts;
                            let top_k = moe.top_k;
                            let mode = self.nested_cpu_mode;
                            let xn_ref = &xn_b[..b];
                            let h_ptrs: Vec<usize> =
                                h_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                            twindragon_kernels::parallel_run(num_threads.max(1).min(b.max(1)), |tid, total| {
                                let mut r_logits = vec![0.0f32; n_exp];
                                let mut top_ids = [0usize; 32];
                                let mut top_w = [0.0f32; 32];
                                let mut tmp = vec![0.0f32; d];
                                let mut xw = Vec::new();
                                let mut xt0 = Vec::new();
                                let mut xt1 = Vec::new();
                                let mut xs = Vec::new();
                                let mut xlut = Vec::new();
                                let mut k = tid;
                                while k < b {
                                    route_token(
                                        &moe.router_gate,
                                        n_exp,
                                        top_k,
                                        moe.norm_topk_prob,
                                        &xn_ref[k],
                                        &mut r_logits,
                                        &mut top_ids[..top_k],
                                        &mut top_w[..top_k],
                                    );
                                    let w_total = top_w[..top_k].iter().sum::<f32>().max(1e-12);
                                    let mut acc_p = 0.0f32;
                                    let hs = unsafe { std::slice::from_raw_parts_mut(h_ptrs[k] as *mut f32, d) };
                                    if let LinearWeight::HTwistNestedSoa { mat: first_m, qmax: first_q } =
                                        &moe.experts[top_ids[0]].gate_proj
                                    {
                                        first_m.prepare_activation(
                                            &xn_ref[k],
                                            *first_q,
                                            &mut xw,
                                            &mut xt0,
                                            &mut xt1,
                                            &mut xs,
                                            &mut xlut,
                                        );
                                        for slot in 0..top_k {
                                            let excl_cum = acc_p;
                                            acc_p += top_w[slot] / w_total;
                                            let exp = &moe.experts[top_ids[slot]];
                                            if let (
                                                LinearWeight::HTwistNestedSoa { mat: mg, qmax: qg },
                                                LinearWeight::HTwistNestedSoa { mat: mu, .. },
                                                LinearWeight::HTwistNestedSoa { mat: md, .. },
                                            ) = (&exp.gate_proj, &exp.up_proj, &exp.down_proj)
                                            {
                                                let ecfg = match mode {
                                                    NestedCpuMode::Off | NestedCpuMode::FullH4 => NestedSwiGluConfig::FULL_H4,
                                                    NestedCpuMode::FastH2 => NestedSwiGluConfig::FAST_H2,
                                                    NestedCpuMode::ProbGatedMoe { cum_thresh } => {
                                                        if excl_cum < cum_thresh {
                                                            NestedSwiGluConfig::FULL_H4
                                                        } else {
                                                            NestedSwiGluConfig::FAST_H2
                                                        }
                                                    }
                                                    NestedCpuMode::SwiGluDynamic(c) => c,
                                                    NestedCpuMode::Stacked { cum_thresh, swiglu } => {
                                                        if excl_cum < cum_thresh {
                                                            swiglu
                                                        } else {
                                                            NestedSwiGluConfig::TAIL_H2_SKIP
                                                        }
                                                    }
                                                };
                                                if mg.rht_signs == first_m.rht_signs
                                                    && mg.rht_block_size == first_m.rht_block_size
                                                    && *qg == *first_q
                                                {
                                                    swiglu_nested_cpu_prequant_par(
                                                        mg, mu, md, &xt0, &xt1, &xlut, &xs, *qg, ecfg, &mut tmp, 1,
                                                    );
                                                } else {
                                                    swiglu_nested_cpu_par(
                                                        mg, mu, md, &xn_ref[k], *qg, ecfg, &mut tmp, 1,
                                                    );
                                                }
                                                axpy_f32_simd(top_w[slot], &tmp, hs);
                                            }
                                        }
                                    }
                                    k += total;
                                }
                            });
                            if let Some(sh) = moe.shared_expert.as_ref() {
                                let s_inter = sh.gate_proj.rows();
                                let mut sg_buf = vec![0.0f32; s_inter];
                                let mut su_buf = vec![0.0f32; s_inter];
                                let mut sd_buf = vec![0.0f32; d];
                                for k in 0..b {
                                    sh.gate_proj.matvec(&xn_b[k], &mut sg_buf, num_threads);
                                    sh.up_proj.matvec(&xn_b[k], &mut su_buf, num_threads);
                                    for i in 0..s_inter {
                                        let g = sg_buf[i];
                                        sg_buf[i] = (g / (1.0 + (-g).exp())) * su_buf[i];
                                    }
                                    sh.down_proj.matvec(&sg_buf, &mut sd_buf, num_threads);
                                    if let Some(sg) = moe.shared_expert_gate.as_ref() {
                                        let dot: f32 = sg.iter().zip(xn_b[k].iter()).map(|(&a, &b)| a * b).sum();
                                        let scale = 1.0 / (1.0 + (-dot).exp());
                                        axpy_f32_simd(scale, &sd_buf, &mut h_b[k]);
                                    } else {
                                        add_f32_simd(&sd_buf, &mut h_b[k]);
                                    }
                                }
                            }
                            continue;
                        }
                        // Token-grouped Sparse MoE prefill across ALL architectures:
                        // - Very hot experts (or when few experts are active): multi-threaded GEMM
                        //   (Apple AMX / OpenBLAS / pure-Rust AVX-512F / AVX2+FMA / NEON)
                        // - Sparse active experts: expert-parallel LPT work-stealing pool with:
                        //     * Shared per-layer RHT (+ i8 quant on AArch64) computed ONCE for all `b` tokens
                        //     * Up-to-8-token NEON `matmat8_sdot` on AArch64 (2x less weight traffic than matmat4)
                        //     * L2-tiled AVX2 unpack + single-threaded AVX2+FMA / AVX-512F FP32 GEMM on x86_64
                        //       (1 pass over expert weights for ALL `ne` tokens, zero OpenBLAS contention!)
                        // - Experts with 0 tokens: completely skipped!
                        let n_exp = moe.num_experts;
                        let top_k = moe.top_k;
                        let e_inter = moe.experts[0].gate_proj.rows();
                        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];

                        let route_t = prefill_elementwise_threads(num_threads, b, d);
                        if b >= 16 && route_t > 1 {
                            let mut route_ids = vec![0usize; b * top_k];
                            let mut route_w = vec![0.0f32; b * top_k];
                            let ids_addr = route_ids.as_mut_ptr() as usize;
                            let w_addr = route_w.as_mut_ptr() as usize;
                            let xn_ref = &xn_b[..b];
                            let rg_ref = &moe.router_gate;
                            let norm_tp = moe.norm_topk_prob;
                            twindragon_kernels::parallel_run(route_t, |tid, total| {
                                let per = (b + total - 1) / total;
                                let t0 = tid * per;
                                let t1 = (t0 + per).min(b);
                                let mut r_logits = vec![0.0f32; n_exp];
                                for k in t0..t1 {
                                    let ids_s = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (ids_addr as *mut usize).add(k * top_k),
                                            top_k,
                                        )
                                    };
                                    let w_s = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (w_addr as *mut f32).add(k * top_k),
                                            top_k,
                                        )
                                    };
                                    route_token(
                                        rg_ref,
                                        n_exp,
                                        top_k,
                                        norm_tp,
                                        &xn_ref[k],
                                        &mut r_logits,
                                        ids_s,
                                        w_s,
                                    );
                                }
                            });
                            for k in 0..b {
                                for slot in 0..top_k {
                                    buckets[route_ids[k * top_k + slot]].push((k, route_w[k * top_k + slot]));
                                }
                            }
                        } else {
                            let mut r_logits = vec![0.0f32; n_exp];
                            let mut top_ids = [0usize; 32];
                            let mut top_w = [0.0f32; 32];
                            for k in 0..b {
                                route_token(
                                    &moe.router_gate,
                                    n_exp,
                                    top_k,
                                    moe.norm_topk_prob,
                                    &xn_b[k],
                                    &mut r_logits,
                                    &mut top_ids[..top_k],
                                    &mut top_w[..top_k],
                                );
                                for slot in 0..top_k {
                                    buckets[top_ids[slot]].push((k, top_w[slot]));
                                }
                            }
                        }

                        let active_count = buckets.iter().filter(|bkt| !bkt.is_empty()).count();
                        let large_thresh = if cfg!(target_os = "macos") {
                            // Apple Silicon: AMX coprocessor wins over expert-parallel NEON matmat8_sdot
                            // once an expert is hot enough to amortize FP32 unpack.
                            if active_count < num_threads.max(1) * 2 { 12 } else { 24 }
                        } else if active_count < num_threads.max(1) * 2 {
                            // Few active experts on x86_64 / Linux aarch64: parallelize within each expert!
                            8
                        } else {
                            // Many active experts (e.g. 128-expert Qwen3-30B-A3B): keep almost all experts
                            // in the lock-free expert-parallel L2-tiled FP32 GEMM pool; only pull giant
                            // outliers out to avoid tail stragglers.
                            48
                        };

                        let mut large_exps = Vec::new();
                        let mut small_exps = Vec::new();
                        for (e, bkt) in buckets.iter().enumerate() {
                            if bkt.is_empty() {
                                continue;
                            }
                            let is_bf16 = matches!(moe.experts[e].gate_proj, LinearWeight::Bf16 { .. });
                            if use_fast_gemm && (bkt.len() >= large_thresh || (is_bf16 && bkt.len() >= 8)) {
                                large_exps.push(e);
                            } else {
                                small_exps.push(e);
                            }
                        }

                        // 1) Hot / large-batch experts (multi-threaded unpack + AMX / OpenBLAS / SIMD GEMM)
                        for e in large_exps {
                            let bkt = &buckets[e];
                            let ne = bkt.len();
                            let exp = &moe.experts[e];
                            let x_refs: Vec<&[f32]> = bkt.iter().map(|&(tk, _)| xn_b[tk].as_slice()).collect();
                            {
                                let mut g_muts: Vec<&mut [f32]> =
                                    gate_b[..ne].iter_mut().map(|v| &mut v[..e_inter]).collect();
                                let mut u_muts: Vec<&mut [f32]> =
                                    up_b[..ne].iter_mut().map(|v| &mut v[..e_inter]).collect();
                                if let (
                                    LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                    LinearWeight::HTwistDot { mat: mu, .. },
                                ) = (&exp.gate_proj, &exp.up_proj)
                                {
                                    matmat_htwist_dot_grouped_multi_par(
                                        &[mg, mu],
                                        &x_refs,
                                        &mut [&mut g_muts, &mut u_muts],
                                        *qg,
                                        num_threads,
                                    );
                                } else {
                                    exp.gate_proj.matmat(&x_refs, &mut g_muts, num_threads);
                                    exp.up_proj.matmat(&x_refs, &mut u_muts, num_threads);
                                }
                            }
                            for m in 0..ne {
                                for i in 0..e_inter {
                                    let g = gate_b[m][i];
                                    gate_b[m][i] = (g / (1.0 + (-g).exp())) * up_b[m][i];
                                }
                            }
                            {
                                let g_refs: Vec<&[f32]> = gate_b[..ne].iter().map(|v| &v[..e_inter]).collect();
                                let mut d_muts: Vec<&mut [f32]> =
                                    out_b[..ne].iter_mut().map(|v| v.as_mut_slice()).collect();
                                exp.down_proj.matmat(&g_refs, &mut d_muts, num_threads);
                            }
                            for (m, &(tk, w)) in bkt.iter().enumerate() {
                                axpy_f32_simd(w, &out_b[m], &mut h_b[tk]);
                            }
                        }

                        // 2) Sparse active experts: expert-parallel LPT work-stealing pool!
                        if !small_exps.is_empty() {
                            // Sort descending by token count (Longest Processing Time first) for optimal load balance.
                            small_exps.sort_unstable_by(|&a, &b_e| buckets[b_e].len().cmp(&buckets[a].len()));

                            // Pre-compute shared RHT (+ i8 quantization on AArch64) ONCE for all `b` tokens
                            // across all compatible HTwistDot experts in this layer!
                            let ref_gate_mat: Option<&HTwistGroupedDotMatrix> = small_exps
                                .first()
                                .and_then(|&e0| match &moe.experts[e0].gate_proj {
                                    LinearWeight::HTwistDot { mat, .. } => Some(mat),
                                    _ => None,
                                });
                            let has_shared_rht = if let Some(ref_m) = ref_gate_mat {
                                let xn_refs: Vec<&[f32]> = xn_b[..b].iter().map(|v| v.as_slice()).collect();
                                prepare_rht_batch_f32(ref_m, &xn_refs, &mut moe_x_rht, num_threads);
                                let want_prequant_i8 = {
                                    #[cfg(target_arch = "aarch64")]
                                    { std::arch::is_aarch64_feature_detected!("dotprod") }
                                    #[cfg(target_arch = "x86_64")]
                                    { has_avx512_vnni_htwist_dot() }
                                    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
                                    { false }
                                };
                                if want_prequant_i8 {
                                    quantize_rht_batch_i8(
                                        ref_m,
                                        &moe_x_rht,
                                        b,
                                        127,
                                        &mut moe_x_xt0,
                                        &mut moe_x_xsc,
                                        num_threads,
                                    );
                                }
                                true
                            } else {
                                moe_x_rht.clear();
                                moe_x_xt0.clear();
                                moe_x_xsc.clear();
                                false
                            };

                            if num_threads > 1 && small_exps.len() >= 2 {
                                use std::sync::atomic::{AtomicUsize, Ordering};
                                // Cap expert-parallel workers via L3/CCD-aware budgeting so
                                // `moe_partial_h` (`t_cnt * b * d * 4B`) stays L3-friendly on 96C servers.
                                let t_cnt = prefill_effective_threads(
                                    num_threads,
                                    small_exps.len().saturating_mul(64),
                                    b,
                                    d,
                                )
                                .min(small_exps.len());
                                let needed = t_cnt * b * d;
                                if moe_partial_h.len() < needed {
                                    moe_partial_h.resize(needed, 0.0);
                                }
                                let ph_addr = moe_partial_h.as_mut_ptr() as usize;
                                let mut touched_flags = vec![0u8; t_cnt * b];
                                let tf_addr = touched_flags.as_mut_ptr() as usize;
                                let next_exp = AtomicUsize::new(0);

                                let xn_ref = &xn_b[..b];
                                let buckets_ref = &buckets;
                                let small_ref = &small_exps;
                                let x_rht_ref = &moe_x_rht[..];
                                let x_xt0_ref = &moe_x_xt0[..];
                                let x_xsc_ref = &moe_x_xsc[..];

                                twindragon_kernels::parallel_run(t_cnt, |tid, _| {
                                    let max_ne = buckets_ref[small_ref[0]].len();
                                    let mut g_flat = vec![0.0f32; max_ne * e_inter];
                                    let mut u_flat = vec![0.0f32; max_ne * e_inter];
                                    let mut d_flat = vec![0.0f32; max_ne * d];
                                    let mut tok_ids: Vec<usize> = Vec::with_capacity(max_ne);
                                    let mut xr_buf: Vec<&[f32]> = Vec::with_capacity(max_ne);
                                    let my_ph = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (ph_addr as *mut f32).add(tid * b * d),
                                            b * d,
                                        )
                                    };
                                    let my_tf = unsafe {
                                        std::slice::from_raw_parts_mut(
                                            (tf_addr as *mut u8).add(tid * b),
                                            b,
                                        )
                                    };

                                    loop {
                                        let idx_e = next_exp.fetch_add(1, Ordering::Relaxed);
                                        if idx_e >= small_ref.len() {
                                            break;
                                        }
                                        let e = small_ref[idx_e];
                                        let bkt = &buckets_ref[e];
                                        let ne = bkt.len();
                                        let exp = &moe.experts[e];
                                        if g_flat.len() < ne * e_inter {
                                            g_flat.resize(ne * e_inter, 0.0);
                                            u_flat.resize(ne * e_inter, 0.0);
                                        }
                                        if d_flat.len() < ne * d {
                                            d_flat.resize(ne * d, 0.0);
                                        }

                                        // 1) Gate + Up across ALL `ne` tokens in ONE pass!
                                        {
                                            let mut gm: Vec<&mut [f32]> = g_flat[..ne * e_inter]
                                                .chunks_exact_mut(e_inter)
                                                .collect();
                                            let mut um: Vec<&mut [f32]> = u_flat[..ne * e_inter]
                                                .chunks_exact_mut(e_inter)
                                                .collect();
                                            if let (
                                                LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                                LinearWeight::HTwistDot { mat: mu, .. },
                                            ) = (&exp.gate_proj, &exp.up_proj)
                                            {
                                                if ne == 1 {
                                                    let tk = bkt[0].0;
                                                    matvec_htwist_dot_grouped_multi_par(
                                                        &[mg, mu],
                                                        &xn_ref[tk],
                                                        &mut [gm[0], um[0]],
                                                        *qg,
                                                        1,
                                                    );
                                                } else if has_shared_rht
                                                    && ref_gate_mat.map_or(false, |rm| {
                                                        mg.mat.chunks == rm.mat.chunks
                                                            && mu.mat.chunks == rm.mat.chunks
                                                            && mg.group_chunks == rm.group_chunks
                                                            && mu.group_chunks == rm.group_chunks
                                                            && mg.rht_block_size == rm.rht_block_size
                                                            && mu.rht_block_size == rm.rht_block_size
                                                            && mg.rht_signs == rm.rht_signs
                                                            && mu.rht_signs == rm.rht_signs
                                                    })
                                                {
                                                    tok_ids.clear();
                                                    tok_ids.extend(bkt.iter().map(|&(tk, _)| tk));
                                                    matmat_htwist_dot_grouped_pair_prerht_st(
                                                        mg,
                                                        mu,
                                                        x_rht_ref,
                                                        x_xt0_ref,
                                                        x_xsc_ref,
                                                        &tok_ids,
                                                        &mut gm,
                                                        &mut um,
                                                        *qg,
                                                    );
                                                } else {
                                                    xr_buf.clear();
                                                    xr_buf.extend(bkt.iter().map(|&(tk, _)| xn_ref[tk].as_slice()));
                                                    matmat4_htwist_dot_grouped_pair_st(
                                                        mg,
                                                        mu,
                                                        &xr_buf,
                                                        &mut gm,
                                                        &mut um,
                                                        *qg,
                                                    );
                                                }
                                            } else {
                                                xr_buf.clear();
                                                xr_buf.extend(bkt.iter().map(|&(tk, _)| xn_ref[tk].as_slice()));
                                                exp.gate_proj.matmat(&xr_buf, &mut gm, 1);
                                                exp.up_proj.matmat(&xr_buf, &mut um, 1);
                                            }
                                        }

                                        // 2) SwiGLU
                                        let gu_len = ne * e_inter;
                                        for i in 0..gu_len {
                                            let g = g_flat[i];
                                            g_flat[i] = (g / (1.0 + (-g).exp())) * u_flat[i];
                                        }

                                        // 3) Down across ALL `ne` tokens in ONE pass!
                                        {
                                            let gr: Vec<&[f32]> = g_flat[..gu_len]
                                                .chunks_exact(e_inter)
                                                .collect();
                                            let mut dm: Vec<&mut [f32]> = d_flat[..ne * d]
                                                .chunks_exact_mut(d)
                                                .collect();
                                            if let LinearWeight::HTwistDot { mat: md, qmax: qd } = &exp.down_proj {
                                                matmat_htwist_dot_grouped_expert_st(md, &gr, &mut dm, *qd);
                                            } else {
                                                exp.down_proj.matmat(&gr, &mut dm, 1);
                                            }
                                        }

                                        // 4) Weighted scatter into thread-local partial_h (lazy zero on first touch!)
                                        for (m, &(tk, w)) in bkt.iter().enumerate() {
                                            let dst = &mut my_ph[tk * d..(tk + 1) * d];
                                            let src = &d_flat[m * d..(m + 1) * d];
                                            if my_tf[tk] == 0 {
                                                my_tf[tk] = 1;
                                                for i in 0..d {
                                                    dst[i] = w * src[i];
                                                }
                                            } else {
                                                axpy_f32_simd(w, src, dst);
                                            }
                                        }
                                    }
                                });

                                // Parallel reduction of touched `moe_partial_h` lanes into `h_b`!
                                let h_ptrs: Vec<usize> =
                                    h_b[..b].iter_mut().map(|v| v.as_mut_ptr() as usize).collect();
                                let ph_ref = &moe_partial_h[..needed];
                                let tf_ref = &touched_flags[..t_cnt * b];
                                let red_t = prefill_elementwise_threads(num_threads, b, d.saturating_mul(t_cnt.min(4)));
                                if b >= 8 && red_t > 1 {
                                    twindragon_kernels::parallel_run(red_t, |tid, total| {
                                        let per = (b + total - 1) / total;
                                        let k0 = tid * per;
                                        let k1 = (k0 + per).min(b);
                                        for k in k0..k1 {
                                            let dst = unsafe {
                                                std::slice::from_raw_parts_mut(h_ptrs[k] as *mut f32, d)
                                            };
                                            for th in 0..t_cnt {
                                                if tf_ref[th * b + k] != 0 {
                                                    let src = &ph_ref[(th * b + k) * d..(th * b + k + 1) * d];
                                                    add_f32_simd(src, dst);
                                                }
                                            }
                                        }
                                    });
                                } else {
                                    for k in 0..b {
                                        for th in 0..t_cnt {
                                            if tf_ref[th * b + k] != 0 {
                                                let src = &ph_ref[(th * b + k) * d..(th * b + k + 1) * d];
                                                add_f32_simd(src, &mut h_b[k]);
                                            }
                                        }
                                    }
                                }
                            } else {
                                for e in small_exps {
                                    let bkt = &buckets[e];
                                    let ne = bkt.len();
                                    let exp = &moe.experts[e];
                                    let x_refs: Vec<&[f32]> = bkt.iter().map(|&(tk, _)| xn_b[tk].as_slice()).collect();
                                    {
                                        let mut g_muts: Vec<&mut [f32]> =
                                            gate_b[..ne].iter_mut().map(|v| &mut v[..e_inter]).collect();
                                        let mut u_muts: Vec<&mut [f32]> =
                                            up_b[..ne].iter_mut().map(|v| &mut v[..e_inter]).collect();
                                        if let (
                                            LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                            LinearWeight::HTwistDot { mat: mu, .. },
                                        ) = (&exp.gate_proj, &exp.up_proj)
                                        {
                                            matmat_htwist_dot_grouped_multi_par(
                                                &[mg, mu],
                                                &x_refs,
                                                &mut [&mut g_muts, &mut u_muts],
                                                *qg,
                                                num_threads,
                                            );
                                        } else {
                                            exp.gate_proj.matmat(&x_refs, &mut g_muts, num_threads);
                                            exp.up_proj.matmat(&x_refs, &mut u_muts, num_threads);
                                        }
                                    }
                                    for m in 0..ne {
                                        for i in 0..e_inter {
                                            let g = gate_b[m][i];
                                            gate_b[m][i] = (g / (1.0 + (-g).exp())) * up_b[m][i];
                                        }
                                    }
                                    {
                                        let g_refs: Vec<&[f32]> = gate_b[..ne].iter().map(|v| &v[..e_inter]).collect();
                                        let mut d_muts: Vec<&mut [f32]> =
                                            out_b[..ne].iter_mut().map(|v| v.as_mut_slice()).collect();
                                        exp.down_proj.matmat(&g_refs, &mut d_muts, num_threads);
                                    }
                                    for (m, &(tk, w)) in bkt.iter().enumerate() {
                                        axpy_f32_simd(w, &out_b[m], &mut h_b[tk]);
                                    }
                                }
                            }
                        }

                        // 3) Optional always-active shared expert (e.g. Qwen2-MoE)
                        if let Some(sh) = moe.shared_expert.as_ref() {
                            let s_inter = sh.gate_proj.rows();
                            let mut sg_b = vec![vec![0.0f32; s_inter]; b];
                            let mut su_b = vec![vec![0.0f32; s_inter]; b];
                            let xn_refs: Vec<&[f32]> = xn_b[..b].iter().map(|v| v.as_slice()).collect();
                            {
                                let mut gm: Vec<&mut [f32]> = sg_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                                let mut um: Vec<&mut [f32]> = su_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                                if let (
                                    LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                    LinearWeight::HTwistDot { mat: mu, .. },
                                ) = (&sh.gate_proj, &sh.up_proj)
                                {
                                    matmat_htwist_dot_grouped_multi_par(
                                        &[mg, mu],
                                        &xn_refs,
                                        &mut [&mut gm, &mut um],
                                        *qg,
                                        num_threads,
                                    );
                                } else {
                                    sh.gate_proj.matmat(&xn_refs, &mut gm, num_threads);
                                    sh.up_proj.matmat(&xn_refs, &mut um, num_threads);
                                }
                            }
                            for k in 0..b {
                                for i in 0..s_inter {
                                    let g = sg_b[k][i];
                                    sg_b[k][i] = (g / (1.0 + (-g).exp())) * su_b[k][i];
                                }
                            }
                            {
                                let gr: Vec<&[f32]> = sg_b.iter().map(|v| v.as_slice()).collect();
                                let mut dm: Vec<&mut [f32]> = out_b[..b].iter_mut().map(|v| v.as_mut_slice()).collect();
                                sh.down_proj.matmat(&gr, &mut dm, num_threads);
                            }
                            for k in 0..b {
                                let scale = if let Some(gw) = moe.shared_expert_gate.as_ref() {
                                    let z = dot_f32_simd(&xn_b[k], gw);
                                    1.0 / (1.0 + (-z).exp())
                                } else {
                                    1.0
                                };
                                axpy_f32_simd(scale, &out_b[k], &mut h_b[k]);
                            }
                        }
                    }
                }
            }

            if let Some(ref mut dst) = all_normed_hidden {
                for k in 0..b {
                    let mut hn = vec![0.0f32; d];
                    rms_norm(&h_b[k], &self.final_norm, cfg.rms_norm_eps, &mut hn);
                    dst.push(hn);
                }
            } else if idx + b == tokens.len() {
                rms_norm(&h_b[b - 1], &self.final_norm, cfg.rms_norm_eps, &mut sc.h_norm);
                self.lm_head.matvec(&sc.h_norm, &mut sc.logits, num_threads);
            }
            idx += b;
        }
        (start_pos + tokens.len(), t0.elapsed().as_secs_f64())
    }

    /// Prefill a sequence of prompt tokens starting at `start_pos`, using Apple Silicon AMX / OpenBLAS
    /// batched GEMM (`B <= 128` tokens + parallel causal GQA & SwiGLU + shared RHT across Q/K/V
    /// and Gate/Up), computing logits ONLY on the final prompt token. Returns `(new_pos, elapsed_secs)`.
    pub fn prefill(
        &self,
        tokens: &[u32],
        start_pos: usize,
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
    ) -> (usize, f64) {
        self.prefill_internal(tokens, start_pos, kv, sc, num_threads, None)
    }

    /// Prefill `tokens` starting at pos 0 and collect final normalized hidden states `all_hn`
    /// at every position for batched `lm_head` scoring / KL probing.
    pub fn prefill_collect_hn(
        &self,
        tokens: &[u32],
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        num_threads: usize,
        all_hn: &mut Vec<Vec<f32>>,
    ) {
        self.prefill_internal(tokens, 0, kv, sc, num_threads, Some(all_hn));
    }

    /// Forward a packed batch of tokens across independent KV-cache slots (packed multi-request
    /// prefill OR batched multi-request decode) in a single batched `matmat` pass per layer.
    ///
    /// Precondition: within any single chunk, all `(item.slot, item.pos)` pairs must be distinct,
    /// and tokens for the same `slot` must appear in strictly increasing `pos` order.
    /// Populates `batch_sc.logits_out[0..out_count]` in the order of items with `want_logits == true`,
    /// and returns `out_count`.
    pub fn forward_batch_slots(
        &self,
        items: &[BatchSlotItem],
        kv_pool: &mut [Option<KvCache>],
        batch_sc: &mut BatchScratch,
        decode_sc: &mut DecodeScratch,
        num_threads: usize,
    ) -> usize {
        if items.is_empty() {
            return 0;
        }
        let cfg = &self.cfg;
        let d = cfg.hidden_size;
        let vocab = cfg.vocab_size;
        let total_want = items.iter().filter(|it| it.want_logits).count();
        batch_sc.ensure_logits(d, vocab, total_want);

        if items.len() == 1 {
            let it = items[0];
            let kv = kv_pool[it.slot]
                .as_mut()
                .expect("KV slot not initialized before forward_batch_slots");
            self.step_token(it.token_id, it.pos, kv, decode_sc, it.want_logits, num_threads);
            if it.want_logits {
                batch_sc.logits_out[0].copy_from_slice(&decode_sc.logits);
                return 1;
            }
            return 0;
        }

        let can_batch = self.cfg.model_arch == ModelArch::Standard
            && self.cfg.hidden_act == HiddenAct::Silu
            && self.cfg.final_logit_softcapping.is_none()
            && self.cfg.sliding_window.is_none()
            && !self.cfg.attention_k_eq_v
            && !self.cfg.has_attn_gate
            && self.cfg.moe_first_layer == 0
            && self.nested_cpu_mode == NestedCpuMode::Off
            && self
                .layers
                .first()
                .map(|l| l.q_proj.supports_batched_prefill())
                .unwrap_or(false);

        if !can_batch {
            let mut out_idx = 0usize;
            for it in items {
                let kv = kv_pool[it.slot]
                    .as_mut()
                    .expect("KV slot not initialized before forward_batch_slots");
                self.step_token(it.token_id, it.pos, kv, decode_sc, it.want_logits, num_threads);
                if it.want_logits {
                    batch_sc.logits_out[out_idx].copy_from_slice(&decode_sc.logits);
                    out_idx += 1;
                }
            }
            return out_idx;
        }

        let use_fast_gemm =
            (batched_gemm_available() || has_avx512_vnni_htwist_dot()) && items.len() >= 2;
        let _spin_guard = if apple_amx_available() && items.len() >= 8 {
            Some(SpinLimitGuard::set(0))
        } else if num_threads > 16 {
            Some(SpinLimitGuard::set(16_384))
        } else {
            None
        };

        let qd = cfg.q_dim();
        let kvd = cfg.kv_dim();
        let inter = cfg.intermediate_size;
        let hd = cfg.head_dim;
        let half = hd / 2;
        let n_heads = cfg.num_attention_heads;
        let gqa_group = cfg.num_attention_heads / cfg.num_key_value_heads;
        let inv_sqrt_hd = 1.0f32 / (hd as f32).sqrt();
        let max_b = if use_fast_gemm { 256usize } else { 32usize };
        let alloc_b = items.len().min(max_b);
        batch_sc.ensure_batch(cfg, alloc_b);

        let mut out_written = 0usize;
        let mut idx = 0usize;
        while idx < items.len() {
            let b = (items.len() - idx).min(max_b);
            let chunk = &items[idx..idx + b];

            // Validate slot presence and KV bounds up front before parallel reads/writes.
            let mut max_pos = 1usize;
            for it in chunk {
                let kv = kv_pool[it.slot]
                    .as_ref()
                    .expect("KV slot not initialized before forward_batch_slots");
                assert!(
                    it.pos < kv.max_seq,
                    "KV cache overflow on slot {}: pos={} >= max_seq={}",
                    it.slot,
                    it.pos,
                    kv.max_seq
                );
                if it.pos + 1 > max_pos {
                    max_pos = it.pos + 1;
                }
            }

            let norm_t = prefill_elementwise_threads(num_threads, b, d);
            let rope_t = prefill_elementwise_threads(num_threads, b, qd + kvd);
            let swiglu_t = prefill_elementwise_threads(num_threads, b, inter);

            for k in 0..b {
                self.embed_token(chunk[k].token_id, &mut batch_sc.h_b[k]);
            }

            for l in 0..cfg.num_hidden_layers {
                let layer = &self.layers[l];

                if b >= 16 && norm_t > 1 {
                    let h_ref = &batch_sc.h_b[..b];
                    let xn_ptrs: Vec<usize> = batch_sc.xn_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_ptr() as usize)
                        .collect();
                    let in_norm = &layer.input_norm;
                    let eps = cfg.rms_norm_eps;
                    twindragon_kernels::parallel_run(norm_t, |tid, total| {
                        let per = (b + total - 1) / total;
                        let t0 = tid * per;
                        let t1 = (t0 + per).min(b);
                        for k in t0..t1 {
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(xn_ptrs[k] as *mut f32, d)
                            };
                            rms_norm(&h_ref[k], in_norm, eps, dst);
                        }
                    });
                } else {
                    for k in 0..b {
                        rms_norm(
                            &batch_sc.h_b[k],
                            &layer.input_norm,
                            cfg.rms_norm_eps,
                            &mut batch_sc.xn_b[k],
                        );
                    }
                }

                // Batched Q/K/V projection across all tokens in the chunk.
                {
                    let xn_refs: Vec<&[f32]> =
                        batch_sc.xn_b[..b].iter().map(|v| v.as_slice()).collect();
                    let mut q_muts: Vec<&mut [f32]> = batch_sc.q_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    let mut k_muts: Vec<&mut [f32]> = batch_sc.k_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    let mut v_muts: Vec<&mut [f32]> = batch_sc.v_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    if let (
                        LinearWeight::HTwistDot { mat: mq, qmax: qq },
                        LinearWeight::HTwistDot { mat: mk, .. },
                        LinearWeight::HTwistDot { mat: mv, .. },
                    ) = (&layer.q_proj, &layer.k_proj, &layer.v_proj)
                    {
                        matmat_htwist_dot_grouped_multi_par(
                            &[mq, mk, mv],
                            &xn_refs,
                            &mut [&mut q_muts, &mut k_muts, &mut v_muts],
                            *qq,
                            num_threads,
                        );
                    } else {
                        layer.q_proj.matmat(&xn_refs, &mut q_muts, num_threads);
                        layer.k_proj.matmat(&xn_refs, &mut k_muts, num_threads);
                        layer.v_proj.matmat(&xn_refs, &mut v_muts, num_threads);
                    }
                }

                if let Some(qb) = layer.q_bias.as_ref() {
                    for k in 0..b {
                        for (y, &bv) in batch_sc.q_b[k].iter_mut().zip(qb.iter()) {
                            *y += bv;
                        }
                    }
                }
                if let Some(kb) = layer.k_bias.as_ref() {
                    for k in 0..b {
                        for (y, &bv) in batch_sc.k_b[k].iter_mut().zip(kb.iter()) {
                            *y += bv;
                        }
                    }
                }
                if let Some(vb) = layer.v_bias.as_ref() {
                    for k in 0..b {
                        for (y, &bv) in batch_sc.v_b[k].iter_mut().zip(vb.iter()) {
                            *y += bv;
                        }
                    }
                }

                // Per-token QK-Norm + RoPE + isolated per-slot KV write.
                if b >= 8 && rope_t > 1 {
                    let q_ptrs: Vec<usize> = batch_sc.q_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_ptr() as usize)
                        .collect();
                    let k_ptrs: Vec<usize> = batch_sc.k_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_ptr() as usize)
                        .collect();
                    let v_ref = &batch_sc.v_b[..b];
                    let kv_pool_ref: &[Option<KvCache>] = kv_pool;
                    twindragon_kernels::parallel_run(rope_t, |tid, total| {
                        let per = (b + total - 1) / total;
                        let t_start = tid * per;
                        let t_end = (t_start + per).min(b);
                        let max_qk = qd.max(kvd).max(hd);
                        let mut qk_stack = [0.0f32; 4096];
                        let mut qk_heap: Vec<f32> = if max_qk > 4096 {
                            vec![0.0f32; max_qk]
                        } else {
                            Vec::new()
                        };
                        let qk_buf: &mut [f32] = if max_qk > 4096 {
                            &mut qk_heap
                        } else {
                            &mut qk_stack[..max_qk]
                        };
                        for k in t_start..t_end {
                            let pos = chunk[k].pos;
                            let slot = chunk[k].slot;
                            let q_slice = unsafe {
                                std::slice::from_raw_parts_mut(q_ptrs[k] as *mut f32, qd)
                            };
                            let k_slice = unsafe {
                                std::slice::from_raw_parts_mut(k_ptrs[k] as *mut f32, kvd)
                            };
                            if let Some(qn) = layer.q_norm.as_ref() {
                                apply_qk_norm(
                                    q_slice,
                                    qn,
                                    cfg.num_attention_heads,
                                    hd,
                                    cfg.rms_norm_eps,
                                    qk_buf,
                                );
                            }
                            if let Some(kn) = layer.k_norm.as_ref() {
                                apply_qk_norm(
                                    k_slice,
                                    kn,
                                    cfg.num_key_value_heads,
                                    hd,
                                    cfg.rms_norm_eps,
                                    qk_buf,
                                );
                            }
                            let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                            let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                            apply_rope(q_slice, cfg.num_attention_heads, hd, cos, sin);
                            apply_rope(k_slice, cfg.num_key_value_heads, hd, cos, sin);
                            let kv_ref = kv_pool_ref[slot].as_ref().unwrap();
                            unsafe {
                                kv_ref.write_disjoint(l, pos, k_slice, &v_ref[k]);
                            }
                        }
                    });
                    for it in chunk {
                        let kv = kv_pool[it.slot].as_mut().unwrap();
                        if it.pos + 1 > kv.current_len {
                            kv.current_len = it.pos + 1;
                        }
                    }
                } else {
                    for k in 0..b {
                        let pos = chunk[k].pos;
                        let slot = chunk[k].slot;
                        if let Some(qn) = layer.q_norm.as_ref() {
                            apply_qk_norm(
                                &mut batch_sc.q_b[k],
                                qn,
                                cfg.num_attention_heads,
                                hd,
                                cfg.rms_norm_eps,
                                &mut decode_sc.qk_tmp,
                            );
                        }
                        if let Some(kn) = layer.k_norm.as_ref() {
                            apply_qk_norm(
                                &mut batch_sc.k_b[k],
                                kn,
                                cfg.num_key_value_heads,
                                hd,
                                cfg.rms_norm_eps,
                                &mut decode_sc.qk_tmp,
                            );
                        }
                        let cos = &self.rope_cos[pos * half..(pos + 1) * half];
                        let sin = &self.rope_sin[pos * half..(pos + 1) * half];
                        apply_rope(&mut batch_sc.q_b[k], cfg.num_attention_heads, hd, cos, sin);
                        apply_rope(&mut batch_sc.k_b[k], cfg.num_key_value_heads, hd, cos, sin);
                        let kv = kv_pool[slot].as_mut().unwrap();
                        kv.write(l, pos, &batch_sc.k_b[k], &batch_sc.v_b[k]);
                    }
                }

                // Parallel causal GQA attention strictly isolated per slot.
                let total_tasks = b * n_heads;
                let attn_t = prefill_effective_threads(
                    num_threads,
                    total_tasks.saturating_mul(64),
                    max_pos,
                    hd,
                )
                .min(total_tasks.max(1));
                if total_tasks >= 16 && attn_t > 1 {
                    let attn_ptrs: Vec<usize> = batch_sc.attn_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_ptr() as usize)
                        .collect();
                    let q_ref = &batch_sc.q_b[..b];
                    let kv_pool_ref: &[Option<KvCache>] = kv_pool;
                    twindragon_kernels::parallel_run(attn_t, |tid, total| {
                        let mut local_scores = [0.0f32; 512];
                        let mut dyn_scores: Vec<f32> = if max_pos > 512 {
                            vec![0.0f32; max_pos]
                        } else {
                            Vec::new()
                        };
                        let scores: &mut [f32] = if max_pos > 512 {
                            &mut dyn_scores
                        } else {
                            &mut local_scores[..max_pos]
                        };
                        let mut task = tid;
                        while task < total_tasks {
                            let k = task / n_heads;
                            let head = task % n_heads;
                            let pos = chunk[k].pos;
                            let slot = chunk[k].slot;
                            let kv_ref = kv_pool_ref[slot].as_ref().unwrap();
                            let kv_head = head / gqa_group;
                            let qh = &q_ref[k][head * hd..(head + 1) * hd];
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    (attn_ptrs[k] as *mut f32).add(head * hd),
                                    hd,
                                )
                            };
                            if !kv_ref.attn_head_i8_fast(l, kv_head, pos, qh, inv_sqrt_hd, scores, dst) {
                                let mut max_s = f32::NEG_INFINITY;
                                for t in 0..=pos {
                                    let s = kv_ref.dot_k(l, t, kv_head, qh) * inv_sqrt_hd;
                                    scores[t] = s;
                                    if s > max_s {
                                        max_s = s;
                                    }
                                }
                                let mut sum_exp = 0.0f32;
                                for t in 0..=pos {
                                    let e = (scores[t] - max_s).exp();
                                    scores[t] = e;
                                    sum_exp += e;
                                }
                                let inv_sum = 1.0 / sum_exp;
                                dst.fill(0.0);
                                for t in 0..=pos {
                                    let p = scores[t] * inv_sum;
                                    kv_ref.axpy_v(l, t, kv_head, p, dst);
                                }
                            }
                            task += total;
                        }
                    });
                } else {
                    for k in 0..b {
                        let pos = chunk[k].pos;
                        let slot = chunk[k].slot;
                        let kv = kv_pool[slot].as_ref().unwrap();
                        batch_sc.attn_b[k].fill(0.0);
                        for head in 0..n_heads {
                            let kv_head = head / gqa_group;
                            let qh = &batch_sc.q_b[k][head * hd..(head + 1) * hd];
                            let mut max_s = f32::NEG_INFINITY;
                            for t in 0..=pos {
                                let s = kv.dot_k(l, t, kv_head, qh) * inv_sqrt_hd;
                                decode_sc.scores[t] = s;
                                if s > max_s {
                                    max_s = s;
                                }
                            }
                            let mut sum_exp = 0.0f32;
                            for t in 0..=pos {
                                let e = (decode_sc.scores[t] - max_s).exp();
                                decode_sc.scores[t] = e;
                                sum_exp += e;
                            }
                            let inv_sum = 1.0 / sum_exp;
                            let dst = &mut batch_sc.attn_b[k][head * hd..(head + 1) * hd];
                            for t in 0..=pos {
                                let p = decode_sc.scores[t] * inv_sum;
                                kv.axpy_v(l, t, kv_head, p, dst);
                            }
                        }
                    }
                }

                // Batched output projection + residual + post-attention RMSNorm.
                {
                    let a_refs: Vec<&[f32]> =
                        batch_sc.attn_b[..b].iter().map(|v| v.as_slice()).collect();
                    let mut o_muts: Vec<&mut [f32]> = batch_sc.out_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    layer.o_proj.matmat(&a_refs, &mut o_muts, num_threads);
                }
                if b >= 16 && norm_t > 1 {
                    let h_ptrs: Vec<usize> = batch_sc.h_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_ptr() as usize)
                        .collect();
                    let xn_ptrs: Vec<usize> = batch_sc.xn_b[..b]
                        .iter_mut()
                        .map(|v| v.as_mut_ptr() as usize)
                        .collect();
                    let o_ref = &batch_sc.out_b[..b];
                    let post_norm = &layer.post_attn_norm;
                    let eps = cfg.rms_norm_eps;
                    twindragon_kernels::parallel_run(norm_t, |tid, total| {
                        let per = (b + total - 1) / total;
                        let t0 = tid * per;
                        let t1 = (t0 + per).min(b);
                        for k in t0..t1 {
                            let hs = unsafe {
                                std::slice::from_raw_parts_mut(h_ptrs[k] as *mut f32, d)
                            };
                            let xs = unsafe {
                                std::slice::from_raw_parts_mut(xn_ptrs[k] as *mut f32, d)
                            };
                            let os = &o_ref[k];
                            for i in 0..d {
                                hs[i] += os[i];
                            }
                            rms_norm(hs, post_norm, eps, xs);
                        }
                    });
                } else {
                    for k in 0..b {
                        for i in 0..d {
                            batch_sc.h_b[k][i] += batch_sc.out_b[k][i];
                        }
                        rms_norm(
                            &batch_sc.h_b[k],
                            &layer.post_attn_norm,
                            cfg.rms_norm_eps,
                            &mut batch_sc.xn_b[k],
                        );
                    }
                }

                // Batched MLP (Dense or deterministic token-grouped MoE).
                match &layer.mlp {
                    LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                        {
                            let xn_refs: Vec<&[f32]> =
                                batch_sc.xn_b[..b].iter().map(|v| v.as_slice()).collect();
                            let mut g_muts: Vec<&mut [f32]> = batch_sc.gate_b[..b]
                                .iter_mut()
                                .map(|v| &mut v[..inter])
                                .collect();
                            let mut u_muts: Vec<&mut [f32]> = batch_sc.up_b[..b]
                                .iter_mut()
                                .map(|v| &mut v[..inter])
                                .collect();
                            if let (
                                LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                LinearWeight::HTwistDot { mat: mu, .. },
                            ) = (gate_proj, up_proj)
                            {
                                matmat_htwist_dot_grouped_multi_par(
                                    &[mg, mu],
                                    &xn_refs,
                                    &mut [&mut g_muts, &mut u_muts],
                                    *qg,
                                    num_threads,
                                );
                            } else {
                                gate_proj.matmat(&xn_refs, &mut g_muts, num_threads);
                                up_proj.matmat(&xn_refs, &mut u_muts, num_threads);
                            }
                        }
                        if b >= 8 && swiglu_t > 1 {
                            let g_ptrs: Vec<usize> = batch_sc.gate_b[..b]
                                .iter_mut()
                                .map(|v| v.as_mut_ptr() as usize)
                                .collect();
                            let u_ref = &batch_sc.up_b[..b];
                            twindragon_kernels::parallel_run(swiglu_t, |tid, total| {
                                let per = (b + total - 1) / total;
                                let t_start = tid * per;
                                let t_end = (t_start + per).min(b);
                                for k in t_start..t_end {
                                    let gs = unsafe {
                                        std::slice::from_raw_parts_mut(g_ptrs[k] as *mut f32, inter)
                                    };
                                    let us = &u_ref[k];
                                    for i in 0..inter {
                                        let g = gs[i];
                                        gs[i] = (g / (1.0 + (-g).exp())) * us[i];
                                    }
                                }
                            });
                        } else {
                            for k in 0..b {
                                for i in 0..inter {
                                    let g = batch_sc.gate_b[k][i];
                                    batch_sc.gate_b[k][i] =
                                        (g / (1.0 + (-g).exp())) * batch_sc.up_b[k][i];
                                }
                            }
                        }
                        {
                            let g_refs: Vec<&[f32]> = batch_sc.gate_b[..b]
                                .iter()
                                .map(|v| &v[..inter])
                                .collect();
                            let mut d_muts: Vec<&mut [f32]> = batch_sc.out_b[..b]
                                .iter_mut()
                                .map(|v| v.as_mut_slice())
                                .collect();
                            down_proj.matmat(&g_refs, &mut d_muts, num_threads);
                        }
                        for k in 0..b {
                            add_f32_simd(&batch_sc.out_b[k], &mut batch_sc.h_b[k]);
                        }
                    }
                    LayerMlp::Moe(moe) => {
                        let n_exp = moe.num_experts;
                        let top_k = moe.top_k;
                        let e_inter = moe.experts[0].gate_proj.rows();
                        let mut buckets: Vec<Vec<(usize, f32)>> = vec![Vec::new(); n_exp];
                        let mut r_logits = vec![0.0f32; n_exp];
                        let mut top_ids = [0usize; 32];
                        let mut top_w = [0.0f32; 32];
                        for k in 0..b {
                            route_token(
                                &moe.router_gate,
                                n_exp,
                                top_k,
                                moe.norm_topk_prob,
                                &batch_sc.xn_b[k],
                                &mut r_logits,
                                &mut top_ids[..top_k],
                                &mut top_w[..top_k],
                            );
                            for slot_i in 0..top_k {
                                buckets[top_ids[slot_i]].push((k, top_w[slot_i]));
                            }
                        }

                        // Evaluate active experts in deterministic index order using batched matmat.
                        for (e, bkt) in buckets.iter().enumerate() {
                            if bkt.is_empty() {
                                continue;
                            }
                            let ne = bkt.len();
                            let exp = &moe.experts[e];
                            {
                                let x_refs: Vec<&[f32]> = bkt
                                    .iter()
                                    .map(|&(tk, _)| batch_sc.xn_b[tk].as_slice())
                                    .collect();
                                let mut g_muts: Vec<&mut [f32]> = batch_sc.gate_b[..ne]
                                    .iter_mut()
                                    .map(|v| &mut v[..e_inter])
                                    .collect();
                                let mut u_muts: Vec<&mut [f32]> = batch_sc.up_b[..ne]
                                    .iter_mut()
                                    .map(|v| &mut v[..e_inter])
                                    .collect();
                                if let (
                                    LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                    LinearWeight::HTwistDot { mat: mu, .. },
                                ) = (&exp.gate_proj, &exp.up_proj)
                                {
                                    matmat_htwist_dot_grouped_multi_par(
                                        &[mg, mu],
                                        &x_refs,
                                        &mut [&mut g_muts, &mut u_muts],
                                        *qg,
                                        num_threads,
                                    );
                                } else {
                                    exp.gate_proj.matmat(&x_refs, &mut g_muts, num_threads);
                                    exp.up_proj.matmat(&x_refs, &mut u_muts, num_threads);
                                }
                            }
                            for m in 0..ne {
                                for i in 0..e_inter {
                                    let g = batch_sc.gate_b[m][i];
                                    batch_sc.gate_b[m][i] =
                                        (g / (1.0 + (-g).exp())) * batch_sc.up_b[m][i];
                                }
                            }
                            {
                                let g_refs: Vec<&[f32]> = batch_sc.gate_b[..ne]
                                    .iter()
                                    .map(|v| &v[..e_inter])
                                    .collect();
                                let mut d_muts: Vec<&mut [f32]> = batch_sc.out_b[..ne]
                                    .iter_mut()
                                    .map(|v| v.as_mut_slice())
                                    .collect();
                                exp.down_proj.matmat(&g_refs, &mut d_muts, num_threads);
                            }
                            for (m, &(tk, w)) in bkt.iter().enumerate() {
                                axpy_f32_simd(w, &batch_sc.out_b[m], &mut batch_sc.h_b[tk]);
                            }
                        }

                        if let Some(sh) = moe.shared_expert.as_ref() {
                            let s_inter = sh.gate_proj.rows();
                            let mut sg_b = vec![vec![0.0f32; s_inter]; b];
                            let mut su_b = vec![vec![0.0f32; s_inter]; b];
                            let xn_refs: Vec<&[f32]> =
                                batch_sc.xn_b[..b].iter().map(|v| v.as_slice()).collect();
                            {
                                let mut gm: Vec<&mut [f32]> =
                                    sg_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                                let mut um: Vec<&mut [f32]> =
                                    su_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                                if let (
                                    LinearWeight::HTwistDot { mat: mg, qmax: qg },
                                    LinearWeight::HTwistDot { mat: mu, .. },
                                ) = (&sh.gate_proj, &sh.up_proj)
                                {
                                    matmat_htwist_dot_grouped_multi_par(
                                        &[mg, mu],
                                        &xn_refs,
                                        &mut [&mut gm, &mut um],
                                        *qg,
                                        num_threads,
                                    );
                                } else {
                                    sh.gate_proj.matmat(&xn_refs, &mut gm, num_threads);
                                    sh.up_proj.matmat(&xn_refs, &mut um, num_threads);
                                }
                            }
                            for k in 0..b {
                                for i in 0..s_inter {
                                    let g = sg_b[k][i];
                                    sg_b[k][i] = (g / (1.0 + (-g).exp())) * su_b[k][i];
                                }
                            }
                            {
                                let gr: Vec<&[f32]> = sg_b.iter().map(|v| v.as_slice()).collect();
                                let mut dm: Vec<&mut [f32]> = batch_sc.out_b[..b]
                                    .iter_mut()
                                    .map(|v| v.as_mut_slice())
                                    .collect();
                                sh.down_proj.matmat(&gr, &mut dm, num_threads);
                            }
                            for k in 0..b {
                                let scale = if let Some(gw) = moe.shared_expert_gate.as_ref() {
                                    let z = dot_f32_simd(&batch_sc.xn_b[k], gw);
                                    1.0 / (1.0 + (-z).exp())
                                } else {
                                    1.0
                                };
                                axpy_f32_simd(scale, &batch_sc.out_b[k], &mut batch_sc.h_b[k]);
                            }
                        }
                    }
                }
            }

            // Compute final norm + batched lm_head ONLY for tokens requesting logits.
            let mut want_k: Vec<usize> = Vec::new();
            for (k, it) in chunk.iter().enumerate() {
                if it.want_logits {
                    want_k.push(k);
                }
            }
            if !want_k.is_empty() {
                let nw = want_k.len();
                for (m, &k) in want_k.iter().enumerate() {
                    rms_norm(
                        &batch_sc.h_b[k],
                        &self.final_norm,
                        cfg.rms_norm_eps,
                        &mut batch_sc.hn_want[m],
                    );
                }
                {
                    let hn_refs: Vec<&[f32]> =
                        batch_sc.hn_want[..nw].iter().map(|v| v.as_slice()).collect();
                    let mut l_muts: Vec<&mut [f32]> = batch_sc.logits_out
                        [out_written..out_written + nw]
                        .iter_mut()
                        .map(|v| v.as_mut_slice())
                        .collect();
                    self.lm_head.matmat(&hn_refs, &mut l_muts, num_threads);
                }
                if let Some(cap) = cfg.final_logit_softcapping {
                    for row in &mut batch_sc.logits_out[out_written..out_written + nw] {
                        apply_logit_softcap(row, cap);
                    }
                }
                out_written += nw;
            }

            idx += b;
        }
        out_written
    }

    /// Score a chunk of tokens for exact `llama-perplexity`-compatible WikiText-2 PPL!
    /// Runs ONE full-chunk batched AMX/OpenBLAS prefill pass over `tokens[..n-1]`, then computes
    /// logits for `score_start..n-1` in batched `lm_head.matmat` waves (~15–20× faster than token-by-token!).
    pub fn score_chunk_nll(
        &self,
        tokens: &[u32],
        score_start: usize,
        num_threads: usize,
    ) -> (f64, usize) {
        let n = tokens.len();
        assert!(n >= 2 && score_start + 1 < n);
        let cfg = &self.cfg;
        let mut kv = KvCache::new(cfg, n + 4, KvPrecision::F32);
        let mut sc = DecodeScratch::new(cfg, n + 4);

        let mut all_hn = Vec::with_capacity(n - 1);
        self.prefill_internal(&tokens[..n - 1], 0, &mut kv, &mut sc, num_threads, Some(&mut all_hn));

        let _spin_guard = if apple_amx_available() {
            Some(SpinLimitGuard::set(0))
        } else {
            None
        };

        let mut nll = 0.0f64;
        let mut count = 0usize;
        let vocab = cfg.vocab_size;
        let mut pos = score_start;
        while pos < n - 1 {
            let b = (n - 1 - pos).min(32);
            let x_refs: Vec<&[f32]> = (0..b).map(|k| all_hn[pos + k].as_slice()).collect();
            let mut logits_b = vec![vec![0.0f32; vocab]; b];
            {
                let mut l_muts: Vec<&mut [f32]> = logits_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                self.lm_head.matmat(&x_refs, &mut l_muts, num_threads);
            }
            for k in 0..b {
                let target = tokens[pos + k + 1] as usize;
                let row = &logits_b[k];
                let mut max_l = f32::NEG_INFINITY;
                for &v in row {
                    if v > max_l {
                        max_l = v;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &v in row {
                    sum_exp += ((v - max_l) as f64).exp();
                }
                let log_p = (row[target] - max_l) as f64 - sum_exp.ln();
                nll -= log_p;
                count += 1;
            }
            pos += b;
        }
        (nll, count)
    }

    /// Score a chunk using the real runtime engine and return `(nll, count, per_pos)` where each
    /// entry in `per_pos` is `(top_k (tok_id, prob), tail_prob, argmax_id)` for exact KL/Top-K
    /// teacher fidelity comparisons against real-engine BF16.
    pub fn probe_chunk_topk(
        &self,
        tokens: &[u32],
        score_start: usize,
        top_k: usize,
        kv_prec: KvPrecision,
        num_threads: usize,
    ) -> (f64, usize, Vec<(Vec<(u32, f32)>, f32, u32)>) {
        let n = tokens.len();
        assert!(n >= 2 && score_start + 1 < n);
        let cfg = &self.cfg;
        let mut kv = KvCache::new(cfg, n + 4, kv_prec);
        let mut sc = DecodeScratch::new(cfg, n + 4);

        let mut all_hn = Vec::with_capacity(n - 1);
        self.prefill_internal(&tokens[..n - 1], 0, &mut kv, &mut sc, num_threads, Some(&mut all_hn));

        let _spin_guard = if apple_amx_available() {
            Some(SpinLimitGuard::set(0))
        } else {
            None
        };

        let mut nll = 0.0f64;
        let mut count = 0usize;
        let vocab = cfg.vocab_size;
        let k_keep = top_k.min(vocab);
        let mut out_pos = Vec::with_capacity(n - 1 - score_start);

        let mut pos = score_start;
        while pos < n - 1 {
            let b = (n - 1 - pos).min(32);
            let x_refs: Vec<&[f32]> = (0..b).map(|k| all_hn[pos + k].as_slice()).collect();
            let mut logits_b = vec![vec![0.0f32; vocab]; b];
            {
                let mut l_muts: Vec<&mut [f32]> = logits_b.iter_mut().map(|v| v.as_mut_slice()).collect();
                self.lm_head.matmat(&x_refs, &mut l_muts, num_threads);
            }
            for k in 0..b {
                let target = tokens[pos + k + 1] as usize;
                let row = &logits_b[k];
                let mut max_l = f32::NEG_INFINITY;
                let mut argmax = 0u32;
                for (vid, &v) in row.iter().enumerate() {
                    if v > max_l {
                        max_l = v;
                        argmax = vid as u32;
                    }
                }
                let mut sum_exp = 0.0f64;
                for &v in row {
                    sum_exp += ((v - max_l) as f64).exp();
                }
                let lse = (max_l as f64) + sum_exp.ln();
                let log_p = (row[target] - max_l) as f64 - sum_exp.ln();
                nll -= log_p;
                count += 1;

                // Extract exact top-K (token_id, prob) via partial select
                let mut top: Vec<(u32, f32)> = Vec::with_capacity(k_keep + 1);
                let mut min_top = f32::NEG_INFINITY;
                for (vid, &v) in row.iter().enumerate() {
                    if top.len() < k_keep || v > min_top {
                        top.push((vid as u32, v));
                        if top.len() > k_keep * 2 {
                            top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                            top.truncate(k_keep);
                            min_top = top[k_keep - 1].1;
                        }
                    }
                }
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                top.truncate(k_keep);

                let mut top_prob_sum = 0.0f64;
                for item in &mut top {
                    let p = ((item.1 as f64) - lse).exp();
                    top_prob_sum += p;
                    item.1 = p as f32;
                }
                let tail = (1.0 - top_prob_sum).max(1e-12) as f32;
                out_pos.push((top, tail, argmax));
            }
            pos += b;
        }
        (nll, count, out_pos)
    }

    /// Score continuation `cont` conditioned on `ctx` using the real runtime engine with
    /// automatic shared-prefix KV caching (zero re-prefill across choices of the same question!).
    /// Returns `(sum_logprob, is_greedy)`.
    pub fn score_continuation_cached(
        &self,
        ctx: &[u32],
        cont: &[u32],
        kv: &mut KvCache,
        sc: &mut DecodeScratch,
        cached_ctx: &mut Vec<u32>,
        cached_ctx_logits: &mut Vec<f32>,
        num_threads: usize,
    ) -> (f64, bool) {
        assert!(!ctx.is_empty() && !cont.is_empty());
        let vocab = self.cfg.vocab_size;

        // Check how much of `ctx` is already in `kv`
        let mut common = 0usize;
        let lim = ctx.len().min(cached_ctx.len());
        while common < lim && ctx[common] == cached_ctx[common] {
            common += 1;
        }

        if common == ctx.len() && cached_ctx.len() == ctx.len() && cached_ctx_logits.len() == vocab {
            // Exact context cache hit! Zero forward pass needed to get logits at ctx.len() - 1!
            kv.truncate(ctx.len());
            sc.logits.copy_from_slice(cached_ctx_logits);
        } else {
            kv.truncate(common);
            if common < ctx.len() {
                self.prefill(&ctx[common..], common, kv, sc, num_threads);
            } else {
                // `ctx` is a strict prefix of `cached_ctx`: recompute final ctx token logits cleanly
                let last_pos = ctx.len() - 1;
                kv.truncate(last_pos);
                self.step_token(ctx[last_pos], last_pos, kv, sc, true, num_threads);
            }
            cached_ctx.clear();
            cached_ctx.extend_from_slice(ctx);
            cached_ctx_logits.resize(vocab, 0.0);
            cached_ctx_logits.copy_from_slice(&sc.logits);
        }

        let logprob_and_greedy = |logits: &[f32], target: u32| -> (f64, bool) {
            let mut max_l = f32::NEG_INFINITY;
            let mut argmax = 0u32;
            for (vid, &v) in logits.iter().enumerate() {
                if v > max_l {
                    max_l = v;
                    argmax = vid as u32;
                }
            }
            let mut sum_exp = 0.0f64;
            for &v in logits {
                sum_exp += ((v - max_l) as f64).exp();
            }
            let lp = (logits[target as usize] - max_l) as f64 - sum_exp.ln();
            (lp, argmax == target)
        };

        let mut total_lp = 0.0f64;
        let mut all_greedy = true;

        // First continuation token is predicted directly by logits at `ctx.len() - 1`
        let (lp0, g0) = logprob_and_greedy(&sc.logits, cont[0]);
        total_lp += lp0;
        all_greedy &= g0;

        // Remaining continuation tokens step sequentially from `ctx.len()`
        let mut pos = ctx.len();
        for idx in 1..cont.len() {
            self.step_token(cont[idx - 1], pos, kv, sc, true, num_threads);
            let (lp, g) = logprob_and_greedy(&sc.logits, cont[idx]);
            total_lp += lp;
            all_greedy &= g;
            pos += 1;
        }
        // Leave `kv` truncated cleanly back to `ctx.len()` so next choice hits the cache!
        kv.truncate(ctx.len());
        (total_lp, all_greedy)
    }
}

/// Auto-detecting QK-Norm: per-head (`norm_w.len() == head_dim`, Qwen3/Qwen3-MoE) vs
/// full-vector (`norm_w.len() == vec.len()`, OLMoE-1B-7B). Runs strictly in-place (zero copy!).
#[inline]
fn apply_qk_norm(vec: &mut [f32], norm_w: &[f32], n_heads: usize, hd: usize, eps: f32, _tmp: &mut [f32]) {
    if norm_w.len() == hd {
        for head in 0..n_heads {
            let s = head * hd;
            rms_norm_inplace(&mut vec[s..s + hd], norm_w, eps);
        }
    } else {
        rms_norm_inplace(vec, norm_w, eps);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn route_logits_slice_avx512(router_gate: &[f32], x_norm: &[f32], e0: usize, e1: usize, dst: &mut [f32]) {
    let d = x_norm.len();
    let d16 = d & !15;
    let xp = x_norm.as_ptr();
    let mut e = e0;
    while e + 3 < e1 {
        let r0 = router_gate.as_ptr().add(e * d);
        let r1 = r0.add(d);
        let r2 = r1.add(d);
        let r3 = r2.add(d);
        let mut a0 = _mm512_setzero_ps();
        let mut a1 = _mm512_setzero_ps();
        let mut a2 = _mm512_setzero_ps();
        let mut a3 = _mm512_setzero_ps();
        let mut i = 0usize;
        while i < d16 {
            let xv = _mm512_loadu_ps(xp.add(i));
            a0 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(r0.add(i)), a0);
            a1 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(r1.add(i)), a1);
            a2 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(r2.add(i)), a2);
            a3 = _mm512_fmadd_ps(xv, _mm512_loadu_ps(r3.add(i)), a3);
            i += 16;
        }
        let mut s0 = _mm512_reduce_add_ps(a0);
        let mut s1 = _mm512_reduce_add_ps(a1);
        let mut s2 = _mm512_reduce_add_ps(a2);
        let mut s3 = _mm512_reduce_add_ps(a3);
        while i < d {
            let xv = *xp.add(i);
            s0 += xv * *r0.add(i);
            s1 += xv * *r1.add(i);
            s2 += xv * *r2.add(i);
            s3 += xv * *r3.add(i);
            i += 1;
        }
        dst[e - e0] = s0;
        dst[e + 1 - e0] = s1;
        dst[e + 2 - e0] = s2;
        dst[e + 3 - e0] = s3;
        e += 4;
    }
    while e < e1 {
        dst[e - e0] = dot_f32_simd(x_norm, &router_gate[e * d..(e + 1) * d]);
        e += 1;
    }
}

#[inline]
fn route_logits_slice(router_gate: &[f32], x_norm: &[f32], e0: usize, e1: usize, dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
        unsafe { route_logits_slice_avx512(router_gate, x_norm, e0, e1, dst) };
        return;
    }
    let d = x_norm.len();
    let mut e = e0;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let d8 = d & !7;
        let xp = x_norm.as_ptr();
        while e + 3 < e1 {
            let r0 = router_gate.as_ptr().add(e * d);
            let r1 = r0.add(d);
            let r2 = r1.add(d);
            let r3 = r2.add(d);
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            let mut i = 0usize;
            while i < d8 {
                let x0 = vld1q_f32(xp.add(i));
                let x1 = vld1q_f32(xp.add(i + 4));
                a0 = vfmaq_f32(vfmaq_f32(a0, x0, vld1q_f32(r0.add(i))), x1, vld1q_f32(r0.add(i + 4)));
                a1 = vfmaq_f32(vfmaq_f32(a1, x0, vld1q_f32(r1.add(i))), x1, vld1q_f32(r1.add(i + 4)));
                a2 = vfmaq_f32(vfmaq_f32(a2, x0, vld1q_f32(r2.add(i))), x1, vld1q_f32(r2.add(i + 4)));
                a3 = vfmaq_f32(vfmaq_f32(a3, x0, vld1q_f32(r3.add(i))), x1, vld1q_f32(r3.add(i + 4)));
                i += 8;
            }
            let p01 = vpaddq_f32(a0, a1);
            let p23 = vpaddq_f32(a2, a3);
            let mut s4 = vpaddq_f32(p01, p23);
            if i < d {
                let mut tail = [0.0f32; 4];
                vst1q_f32(tail.as_mut_ptr(), s4);
                while i < d {
                    let xv = *xp.add(i);
                    tail[0] += xv * *r0.add(i);
                    tail[1] += xv * *r1.add(i);
                    tail[2] += xv * *r2.add(i);
                    tail[3] += xv * *r3.add(i);
                    i += 1;
                }
                s4 = vld1q_f32(tail.as_ptr());
            }
            vst1q_f32(dst.as_mut_ptr().add(e - e0), s4);
            e += 4;
        }
    }
    while e < e1 {
        dst[e - e0] = dot_f32_simd(x_norm, &router_gate[e * d..(e + 1) * d]);
        e += 1;
    }
}

#[inline]
fn route_select_topk(
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    logits: &mut [f32],
    out_ids: &mut [usize],
    out_weights: &mut [f32],
) {
    let mut max_l = f32::NEG_INFINITY;
    for e in 0..num_experts {
        if logits[e] > max_l {
            max_l = logits[e];
        }
    }
    let mut sum_exp = 0.0f32;
    for e in 0..num_experts {
        let p = (logits[e] - max_l).exp();
        logits[e] = p;
        sum_exp += p;
    }
    let inv_sum = 1.0 / sum_exp;
    for e in 0..num_experts {
        logits[e] *= inv_sum;
    }
    let mut used_stack = [false; 512];
    let mut used_heap = if num_experts > 512 { vec![false; num_experts] } else { Vec::new() };
    let used: &mut [bool] = if num_experts > 512 { &mut used_heap } else { &mut used_stack[..num_experts] };
    let mut w_sum = 0.0f32;
    for slot in 0..top_k {
        let mut best_e = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        for e in 0..num_experts {
            if !used[e] && logits[e] > best_p {
                best_p = logits[e];
                best_e = e;
            }
        }
        used[best_e] = true;
        out_ids[slot] = best_e;
        out_weights[slot] = best_p;
        w_sum += best_p;
    }
    if norm_topk_prob && w_sum > 1e-12 {
        let inv_w = 1.0 / w_sum;
        for slot in 0..top_k {
            out_weights[slot] *= inv_w;
        }
    }
}

#[inline]
fn route_token_par(
    router_gate: &[f32],
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    x_norm: &[f32],
    logits: &mut [f32],
    out_ids: &mut [usize],
    out_weights: &mut [f32],
    num_threads: usize,
) {
    if num_threads > 1 && num_experts >= 32 {
        twindragon_kernels::parallel_for_mut(&mut logits[..num_experts], 4, num_threads, |e0, e1, dst| {
            route_logits_slice(router_gate, x_norm, e0, e1, dst);
        });
    } else {
        route_logits_slice(router_gate, x_norm, 0, num_experts, &mut logits[..num_experts]);
    }
    route_select_topk(num_experts, top_k, norm_topk_prob, logits, out_ids, out_weights);
}

/// Exact FP32 MoE top-k softmax router (`logits = router_gate * x_norm`, softmax across all experts,
/// top-k selection, optional renormalization when `norm_topk_prob == true`).
#[inline]
fn route_token(
    router_gate: &[f32],
    num_experts: usize,
    top_k: usize,
    norm_topk_prob: bool,
    x_norm: &[f32],
    logits: &mut [f32],
    out_ids: &mut [usize],
    out_weights: &mut [f32],
) {
    let d = x_norm.len();
    let mut max_l = f32::NEG_INFINITY;
    for e in 0..num_experts {
        let v = dot_f32_simd(x_norm, &router_gate[e * d..(e + 1) * d]);
        logits[e] = v;
        if v > max_l {
            max_l = v;
        }
    }
    let mut sum_exp = 0.0f32;
    for e in 0..num_experts {
        let p = (logits[e] - max_l).exp();
        logits[e] = p;
        sum_exp += p;
    }
    let inv_sum = 1.0 / sum_exp;
    for e in 0..num_experts {
        logits[e] *= inv_sum;
    }

    // Select top_k (deterministic tie-break: lower expert id wins)
    let mut used_stack = [false; 512];
    let mut used_heap = if num_experts > 512 { vec![false; num_experts] } else { Vec::new() };
    let used: &mut [bool] = if num_experts > 512 { &mut used_heap } else { &mut used_stack[..num_experts] };
    let mut w_sum = 0.0f32;
    for slot in 0..top_k {
        let mut best_e = 0usize;
        let mut best_p = f32::NEG_INFINITY;
        for e in 0..num_experts {
            if !used[e] && logits[e] > best_p {
                best_p = logits[e];
                best_e = e;
            }
        }
        used[best_e] = true;
        out_ids[slot] = best_e;
        out_weights[slot] = best_p;
        w_sum += best_p;
    }
    if norm_topk_prob && w_sum > 1e-12 {
        let inv_w = 1.0 / w_sum;
        for slot in 0..top_k {
            out_weights[slot] *= inv_w;
        }
    }
}

// =============================================================================
// SIMD Vector Helpers (RMSNorm, RoPE, Dot, Axpy, BF16 Matvec)
// =============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), _mm256_loadu_ps(b.as_ptr().add(i)), acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), _mm256_loadu_ps(b.as_ptr().add(i + 8)), acc1);
        i += 16;
    }
    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum256);
    let lo = _mm256_castps256_ps128(sum256);
    let s1 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    let mut s = _mm_cvtss_f32(s3);
    while i < n {
        s += *a.get_unchecked(i) * *b.get_unchecked(i);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_f32_avx2(weight: f32, v: &[f32], dst: &mut [f32]) {
    let n = v.len();
    let w = _mm256_set1_ps(weight);
    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        let p = dst.as_mut_ptr().add(i);
        _mm256_storeu_ps(p, _mm256_fmadd_ps(w, _mm256_loadu_ps(v.as_ptr().add(i)), _mm256_loadu_ps(p)));
        _mm256_storeu_ps(
            p.add(8),
            _mm256_fmadd_ps(w, _mm256_loadu_ps(v.as_ptr().add(i + 8)), _mm256_loadu_ps(p.add(8))),
        );
        i += 16;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += weight * *v.get_unchecked(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn add_f32_avx2(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        let p = dst.as_mut_ptr().add(i);
        _mm256_storeu_ps(p, _mm256_add_ps(_mm256_loadu_ps(p), _mm256_loadu_ps(src.as_ptr().add(i))));
        _mm256_storeu_ps(
            p.add(8),
            _mm256_add_ps(_mm256_loadu_ps(p.add(8)), _mm256_loadu_ps(src.as_ptr().add(i + 8))),
        );
        i += 16;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += *src.get_unchecked(i);
        i += 1;
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn quantize_kv_head_i8_neon(
    src: *const f32,
    n_kv_heads: usize,
    hd: usize,
    dst: *mut i8,
    scales: *mut f32,
) {
    let v_max = vdupq_n_s32(127);
    let v_min = vdupq_n_s32(-127);
    for h in 0..n_kv_heads {
        let hs = h * hd;
        let mut vmax0 = vdupq_n_f32(0.0);
        let mut vmax1 = vdupq_n_f32(0.0);
        let mut j = 0usize;
        while j < hd {
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src.add(hs + j))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src.add(hs + j + 4))));
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(vld1q_f32(src.add(hs + j + 8))));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(vld1q_f32(src.add(hs + j + 12))));
            j += 16;
        }
        let sc = vmaxvq_f32(vmaxq_f32(vmax0, vmax1)) / 127.0;
        *scales.add(h) = sc;
        if sc > 1e-12 {
            let v_inv = vdupq_n_f32(1.0 / sc);
            let mut j = 0usize;
            while j < hd {
                let q0 = vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src.add(hs + j)), v_inv)), v_max), v_min);
                let q1 = vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src.add(hs + j + 4)), v_inv)), v_max), v_min);
                let q2 = vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src.add(hs + j + 8)), v_inv)), v_max), v_min);
                let q3 = vmaxq_s32(vminq_s32(vcvtaq_s32_f32(vmulq_f32(vld1q_f32(src.add(hs + j + 12)), v_inv)), v_max), v_min);
                let p01 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
                let p23 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
                vst1q_s8(dst.add(hs + j), vcombine_s8(vqmovn_s16(p01), vqmovn_s16(p23)));
                j += 16;
            }
        } else {
            std::ptr::write_bytes(dst.add(hs), 0, hd);
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn attn_head_i8_hd128_neon(
    qh: *const f32,
    k_base: *const i8,
    v_base: *const i8,
    k_scales: *const f32,
    v_scales: *const f32,
    n_kv_heads: usize,
    kv_head: usize,
    max_t: usize,
    inv_sqrt_hd: f32,
    scores: *mut f32,
    dst: *mut f32,
) {
    let kv_stride = n_kv_heads * 128;
    let h_off = kv_head * 128;
    let mut max_s = f32::NEG_INFINITY;
    for t in 0..=max_t {
        let kp = k_base.add(t * kv_stride + h_off);
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut a2 = vdupq_n_f32(0.0);
        let mut a3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        while i < 128 {
            let bv = vld1q_s8(kp.add(i));
            let lo16 = vmovl_s8(vget_low_s8(bv));
            let hi16 = vmovl_high_s8(bv);
            a0 = vfmaq_f32(a0, vld1q_f32(qh.add(i)), vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16))));
            a1 = vfmaq_f32(a1, vld1q_f32(qh.add(i + 4)), vcvtq_f32_s32(vmovl_high_s16(lo16)));
            a2 = vfmaq_f32(a2, vld1q_f32(qh.add(i + 8)), vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16))));
            a3 = vfmaq_f32(a3, vld1q_f32(qh.add(i + 12)), vcvtq_f32_s32(vmovl_high_s16(hi16)));
            i += 16;
        }
        let s = vaddvq_f32(vaddq_f32(vaddq_f32(a0, a1), vaddq_f32(a2, a3)))
            * (*k_scales.add(t * n_kv_heads + kv_head))
            * inv_sqrt_hd;
        *scores.add(t) = s;
        if s > max_s {
            max_s = s;
        }
    }

    let mut sum_exp = 0.0f32;
    for t in 0..=max_t {
        let e = (*scores.add(t) - max_s).exp();
        *scores.add(t) = e;
        sum_exp += e;
    }
    let inv_sum = 1.0 / sum_exp;

    for half in 0..2usize {
        let off = half * 64;
        let mut d0 = vdupq_n_f32(0.0);
        let mut d1 = vdupq_n_f32(0.0);
        let mut d2 = vdupq_n_f32(0.0);
        let mut d3 = vdupq_n_f32(0.0);
        let mut d4 = vdupq_n_f32(0.0);
        let mut d5 = vdupq_n_f32(0.0);
        let mut d6 = vdupq_n_f32(0.0);
        let mut d7 = vdupq_n_f32(0.0);
        let mut d8 = vdupq_n_f32(0.0);
        let mut d9 = vdupq_n_f32(0.0);
        let mut d10 = vdupq_n_f32(0.0);
        let mut d11 = vdupq_n_f32(0.0);
        let mut d12 = vdupq_n_f32(0.0);
        let mut d13 = vdupq_n_f32(0.0);
        let mut d14 = vdupq_n_f32(0.0);
        let mut d15 = vdupq_n_f32(0.0);
        for t in 0..=max_t {
            let w = vdupq_n_f32((*scores.add(t)) * inv_sum * (*v_scales.add(t * n_kv_heads + kv_head)));
            let vp = v_base.add(t * kv_stride + h_off + off);
            let b0 = vld1q_s8(vp);
            let l0 = vmovl_s8(vget_low_s8(b0));
            let h0 = vmovl_high_s8(b0);
            d0 = vfmaq_f32(d0, w, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l0))));
            d1 = vfmaq_f32(d1, w, vcvtq_f32_s32(vmovl_high_s16(l0)));
            d2 = vfmaq_f32(d2, w, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))));
            d3 = vfmaq_f32(d3, w, vcvtq_f32_s32(vmovl_high_s16(h0)));

            let b1 = vld1q_s8(vp.add(16));
            let l1 = vmovl_s8(vget_low_s8(b1));
            let h1 = vmovl_high_s8(b1);
            d4 = vfmaq_f32(d4, w, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l1))));
            d5 = vfmaq_f32(d5, w, vcvtq_f32_s32(vmovl_high_s16(l1)));
            d6 = vfmaq_f32(d6, w, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))));
            d7 = vfmaq_f32(d7, w, vcvtq_f32_s32(vmovl_high_s16(h1)));

            let b2 = vld1q_s8(vp.add(32));
            let l2 = vmovl_s8(vget_low_s8(b2));
            let h2 = vmovl_high_s8(b2);
            d8 = vfmaq_f32(d8, w, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l2))));
            d9 = vfmaq_f32(d9, w, vcvtq_f32_s32(vmovl_high_s16(l2)));
            d10 = vfmaq_f32(d10, w, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h2))));
            d11 = vfmaq_f32(d11, w, vcvtq_f32_s32(vmovl_high_s16(h2)));

            let b3 = vld1q_s8(vp.add(48));
            let l3 = vmovl_s8(vget_low_s8(b3));
            let h3 = vmovl_high_s8(b3);
            d12 = vfmaq_f32(d12, w, vcvtq_f32_s32(vmovl_s16(vget_low_s16(l3))));
            d13 = vfmaq_f32(d13, w, vcvtq_f32_s32(vmovl_high_s16(l3)));
            d14 = vfmaq_f32(d14, w, vcvtq_f32_s32(vmovl_s16(vget_low_s16(h3))));
            d15 = vfmaq_f32(d15, w, vcvtq_f32_s32(vmovl_high_s16(h3)));
        }
        let dp = dst.add(off);
        vst1q_f32(dp, d0);
        vst1q_f32(dp.add(4), d1);
        vst1q_f32(dp.add(8), d2);
        vst1q_f32(dp.add(12), d3);
        vst1q_f32(dp.add(16), d4);
        vst1q_f32(dp.add(20), d5);
        vst1q_f32(dp.add(24), d6);
        vst1q_f32(dp.add(28), d7);
        vst1q_f32(dp.add(32), d8);
        vst1q_f32(dp.add(36), d9);
        vst1q_f32(dp.add(40), d10);
        vst1q_f32(dp.add(44), d11);
        vst1q_f32(dp.add(48), d12);
        vst1q_f32(dp.add(52), d13);
        vst1q_f32(dp.add(56), d14);
        vst1q_f32(dp.add(60), d15);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn quantize_kv_head_i8_avx512(
    src: *const f32,
    n_kv_heads: usize,
    hd: usize,
    dst: *mut i8,
    scales: *mut f32,
) {
    let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
    let sign_mask = _mm512_set1_epi32(i32::MIN);
    let almost_half = _mm512_set1_epi32(0x3EFF_FFFFu32 as i32);
    let v_max = _mm512_set1_epi32(127);
    let v_min = _mm512_set1_epi32(-127);
    for h in 0..n_kv_heads {
        let hs = h * hd;
        let mut vmax = _mm512_setzero_ps();
        let mut j = 0usize;
        while j < hd {
            let v = _mm512_loadu_ps(src.add(hs + j));
            let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
            vmax = _mm512_max_ps(vmax, av);
            j += 16;
        }
        let sc = _mm512_reduce_max_ps(vmax) / 127.0;
        *scales.add(h) = sc;
        if sc > 1e-12 {
            let v_inv = _mm512_set1_ps(1.0 / sc);
            let mut j = 0usize;
            while j < hd {
                let v = _mm512_loadu_ps(src.add(hs + j));
                let scaled = _mm512_mul_ps(v, v_inv);
                let sgn = _mm512_and_si512(_mm512_castps_si512(scaled), sign_mask);
                let adj = _mm512_castsi512_ps(_mm512_or_si512(almost_half, sgn));
                let q = _mm512_max_epi32(_mm512_min_epi32(_mm512_cvttps_epi32(_mm512_add_ps(scaled, adj)), v_max), v_min);
                _mm_storeu_si128(dst.add(hs + j) as *mut __m128i, _mm512_cvtsepi32_epi8(q));
                j += 16;
            }
        } else {
            std::ptr::write_bytes(dst.add(hs), 0, hd);
        }
    }
}

/// Register-resident AVX-512F causal attention head (`hd = 128`, `I8` KV cache):
/// keeps `qh[0..128]` in 8 ZMM registers across ALL `t ∈ 0..=max_t` for Q·K, then keeps
/// `acc[0..128]` in 8 ZMM registers across ALL `t ∈ 0..=max_t` for P·V (ZERO L1 load/store of `dst`!).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn attn_head_i8_hd128_avx512(
    qh: *const f32,
    k_base: *const i8,
    v_base: *const i8,
    k_scales: *const f32,
    v_scales: *const f32,
    n_kv_heads: usize,
    kv_head: usize,
    max_t: usize,
    inv_sqrt_hd: f32,
    scores: *mut f32,
    dst: *mut f32,
) {
    let kv_stride = n_kv_heads * 128;
    let h_off = kv_head * 128;
    let q0 = _mm512_loadu_ps(qh);
    let q1 = _mm512_loadu_ps(qh.add(16));
    let q2 = _mm512_loadu_ps(qh.add(32));
    let q3 = _mm512_loadu_ps(qh.add(48));
    let q4 = _mm512_loadu_ps(qh.add(64));
    let q5 = _mm512_loadu_ps(qh.add(80));
    let q6 = _mm512_loadu_ps(qh.add(96));
    let q7 = _mm512_loadu_ps(qh.add(112));

    let mut max_s = f32::NEG_INFINITY;
    for t in 0..=max_t {
        let kp = k_base.add(t * kv_stride + h_off);
        let mut a0 = _mm512_mul_ps(q0, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kp as *const __m128i))));
        let mut a1 = _mm512_mul_ps(q1, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kp.add(16) as *const __m128i))));
        let mut a2 = _mm512_mul_ps(q2, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kp.add(32) as *const __m128i))));
        let mut a3 = _mm512_mul_ps(q3, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kp.add(48) as *const __m128i))));
        a0 = _mm512_fmadd_ps(q4, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kp.add(64) as *const __m128i))), a0);
        a1 = _mm512_fmadd_ps(q5, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kp.add(80) as *const __m128i))), a1);
        a2 = _mm512_fmadd_ps(q6, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kp.add(96) as *const __m128i))), a2);
        a3 = _mm512_fmadd_ps(q7, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(kp.add(112) as *const __m128i))), a3);
        let sum = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(a0, a1), _mm512_add_ps(a2, a3)));
        let s = sum * (*k_scales.add(t * n_kv_heads + kv_head)) * inv_sqrt_hd;
        *scores.add(t) = s;
        if s > max_s {
            max_s = s;
        }
    }

    let mut sum_exp = 0.0f32;
    for t in 0..=max_t {
        let e = (*scores.add(t) - max_s).exp();
        *scores.add(t) = e;
        sum_exp += e;
    }
    let inv_sum = 1.0 / sum_exp;

    let mut d0 = _mm512_setzero_ps();
    let mut d1 = _mm512_setzero_ps();
    let mut d2 = _mm512_setzero_ps();
    let mut d3 = _mm512_setzero_ps();
    let mut d4 = _mm512_setzero_ps();
    let mut d5 = _mm512_setzero_ps();
    let mut d6 = _mm512_setzero_ps();
    let mut d7 = _mm512_setzero_ps();
    for t in 0..=max_t {
        let w = _mm512_set1_ps((*scores.add(t)) * inv_sum * (*v_scales.add(t * n_kv_heads + kv_head)));
        let vp = v_base.add(t * kv_stride + h_off);
        d0 = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp as *const __m128i))), d0);
        d1 = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(16) as *const __m128i))), d1);
        d2 = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(32) as *const __m128i))), d2);
        d3 = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(48) as *const __m128i))), d3);
        d4 = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(64) as *const __m128i))), d4);
        d5 = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(80) as *const __m128i))), d5);
        d6 = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(96) as *const __m128i))), d6);
        d7 = _mm512_fmadd_ps(w, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(112) as *const __m128i))), d7);
    }
    _mm512_storeu_ps(dst, d0);
    _mm512_storeu_ps(dst.add(16), d1);
    _mm512_storeu_ps(dst.add(32), d2);
    _mm512_storeu_ps(dst.add(48), d3);
    _mm512_storeu_ps(dst.add(64), d4);
    _mm512_storeu_ps(dst.add(80), d5);
    _mm512_storeu_ps(dst.add(96), d6);
    _mm512_storeu_ps(dst.add(112), d7);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rms_norm_scale_avx512(x: &[f32], weight: &[f32], inv_rms: f32, out: &mut [f32]) {
    let n = x.len();
    let v_inv = _mm512_set1_ps(inv_rms);
    let n32 = n & !31;
    let mut i = 0usize;
    let xp = x.as_ptr();
    let wp = weight.as_ptr();
    let op = out.as_mut_ptr();
    while i < n32 {
        let x0 = _mm512_mul_ps(_mm512_loadu_ps(xp.add(i)), v_inv);
        let x1 = _mm512_mul_ps(_mm512_loadu_ps(xp.add(i + 16)), v_inv);
        _mm512_storeu_ps(op.add(i), _mm512_mul_ps(x0, _mm512_loadu_ps(wp.add(i))));
        _mm512_storeu_ps(op.add(i + 16), _mm512_mul_ps(x1, _mm512_loadu_ps(wp.add(i + 16))));
        i += 32;
    }
    while i < n {
        *op.add(i) = *xp.add(i) * inv_rms * *wp.add(i);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn dot_f32_i8_avx512(a: &[f32], b: &[i8]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm512_setzero_ps();
    let mut acc1 = _mm512_setzero_ps();
    let n32 = n & !31;
    let mut i = 0usize;
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    while i < n32 {
        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(bp.add(i) as *const __m128i)));
        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(bp.add(i + 16) as *const __m128i)));
        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i)), f0, acc0);
        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(ap.add(i + 16)), f1, acc1);
        i += 32;
    }
    let mut s = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
    while i < n {
        s += *ap.add(i) * (*bp.add(i) as f32);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
unsafe fn axpy_i8_avx512(weight: f32, v: &[i8], dst: &mut [f32]) {
    let n = v.len();
    let w = _mm512_set1_ps(weight);
    let n32 = n & !31;
    let mut i = 0usize;
    let vp = v.as_ptr();
    let dp = dst.as_mut_ptr();
    while i < n32 {
        let f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(i) as *const __m128i)));
        let f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(vp.add(i + 16) as *const __m128i)));
        _mm512_storeu_ps(dp.add(i), _mm512_fmadd_ps(w, f0, _mm512_loadu_ps(dp.add(i))));
        _mm512_storeu_ps(dp.add(i + 16), _mm512_fmadd_ps(w, f1, _mm512_loadu_ps(dp.add(i + 16))));
        i += 32;
    }
    while i < n {
        *dp.add(i) += weight * (*vp.add(i) as f32);
        i += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_i8_avx2(a: &[f32], b: &[i8]) -> f32 {
    let n = a.len();
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        let bv = _mm_loadu_si128(b.as_ptr().add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(bv));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(bv)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i)), f0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a.as_ptr().add(i + 8)), f1, acc1);
        i += 16;
    }
    let sum256 = _mm256_add_ps(acc0, acc1);
    let hi = _mm256_extractf128_ps::<1>(sum256);
    let lo = _mm256_castps256_ps128(sum256);
    let s1 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s1, _mm_movehl_ps(s1, s1));
    let s3 = _mm_add_ss(s2, _mm_shuffle_ps::<0x55>(s2, s2));
    let mut s = _mm_cvtss_f32(s3);
    while i < n {
        s += *a.get_unchecked(i) * (*b.get_unchecked(i) as f32);
        i += 1;
    }
    s
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn axpy_i8_avx2(weight: f32, v: &[i8], dst: &mut [f32]) {
    let n = v.len();
    let w = _mm256_set1_ps(weight);
    let n16 = n & !15;
    let mut i = 0usize;
    while i < n16 {
        let vv = _mm_loadu_si128(v.as_ptr().add(i) as *const __m128i);
        let f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vv));
        let f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(vv)));
        let p = dst.as_mut_ptr().add(i);
        _mm256_storeu_ps(p, _mm256_fmadd_ps(w, f0, _mm256_loadu_ps(p)));
        _mm256_storeu_ps(p.add(8), _mm256_fmadd_ps(w, f1, _mm256_loadu_ps(p.add(8))));
        i += 16;
    }
    while i < n {
        *dst.get_unchecked_mut(i) += weight * (*v.get_unchecked(i) as f32);
        i += 1;
    }
}

#[inline]
fn add_f32_simd(src: &[f32], dst: &mut [f32]) {
    let n = src.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mut i = 0usize;
        let n8 = n & !7;
        while i < n8 {
            let p = dst.as_mut_ptr().add(i);
            vst1q_f32(p, vaddq_f32(vld1q_f32(p), vld1q_f32(src.as_ptr().add(i))));
            vst1q_f32(p.add(4), vaddq_f32(vld1q_f32(p.add(4)), vld1q_f32(src.as_ptr().add(i + 4))));
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) += *src.get_unchecked(i);
            i += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") {
        unsafe { add_f32_avx2(src, dst) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        dst[i] += src[i];
    }
}

#[inline]
fn dot_f32_simd(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let n8 = n & !7;
        while i < n8 {
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.as_ptr().add(i)), vld1q_f32(b.as_ptr().add(i)));
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.as_ptr().add(i + 4)), vld1q_f32(b.as_ptr().add(i + 4)));
            i += 8;
        }
        let mut s = vaddvq_f32(vaddq_f32(acc0, acc1));
        while i < n {
            s += *a.get_unchecked(i) * *b.get_unchecked(i);
            i += 1;
        }
        return s;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_f32_avx2(a, b) };
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0.0f32;
        for i in 0..n {
            s += a[i] * b[i];
        }
        s
    }
}

#[inline]
fn axpy_f32_simd(weight: f32, v: &[f32], dst: &mut [f32]) {
    let n = v.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let w = vdupq_n_f32(weight);
        let mut i = 0usize;
        let n8 = n & !7;
        while i < n8 {
            let d0 = vld1q_f32(dst.as_ptr().add(i));
            let d1 = vld1q_f32(dst.as_ptr().add(i + 4));
            vst1q_f32(dst.as_mut_ptr().add(i), vfmaq_f32(d0, w, vld1q_f32(v.as_ptr().add(i))));
            vst1q_f32(dst.as_mut_ptr().add(i + 4), vfmaq_f32(d1, w, vld1q_f32(v.as_ptr().add(i + 4))));
            i += 8;
        }
        while i < n {
            *dst.get_unchecked_mut(i) += weight * *v.get_unchecked(i);
            i += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { axpy_f32_avx2(weight, v, dst) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        dst[i] += weight * v[i];
    }
}

#[inline]
fn dot_f32_i8_simd(a: &[f32], b: &[i8]) -> f32 {
    let n = a.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0);
        let mut acc1 = vdupq_n_f32(0.0);
        let mut acc2 = vdupq_n_f32(0.0);
        let mut acc3 = vdupq_n_f32(0.0);
        let mut i = 0usize;
        let n16 = n & !15;
        while i < n16 {
            let bv = vld1q_s8(b.as_ptr().add(i));
            let b_lo16 = vmovl_s8(vget_low_s8(bv));
            let b_hi16 = vmovl_high_s8(bv);
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_lo16)));
            let f1 = vcvtq_f32_s32(vmovl_high_s16(b_lo16));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(b_hi16)));
            let f3 = vcvtq_f32_s32(vmovl_high_s16(b_hi16));
            acc0 = vfmaq_f32(acc0, vld1q_f32(a.as_ptr().add(i)), f0);
            acc1 = vfmaq_f32(acc1, vld1q_f32(a.as_ptr().add(i + 4)), f1);
            acc2 = vfmaq_f32(acc2, vld1q_f32(a.as_ptr().add(i + 8)), f2);
            acc3 = vfmaq_f32(acc3, vld1q_f32(a.as_ptr().add(i + 12)), f3);
            i += 16;
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        while i < n {
            s += *a.get_unchecked(i) * (*b.get_unchecked(i) as f32);
            i += 1;
        }
        return s;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
        return unsafe { dot_f32_i8_avx512(a, b) };
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        return unsafe { dot_f32_i8_avx2(a, b) };
    }
    #[allow(unreachable_code)]
    {
        let mut s = 0.0f32;
        for i in 0..n {
            s += a[i] * (b[i] as f32);
        }
        s
    }
}

#[inline]
fn axpy_i8_simd(weight: f32, v: &[i8], dst: &mut [f32]) {
    let n = v.len();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let w = vdupq_n_f32(weight);
        let mut i = 0usize;
        let n16 = n & !15;
        while i < n16 {
            let vv = vld1q_s8(v.as_ptr().add(i));
            let v_lo16 = vmovl_s8(vget_low_s8(vv));
            let v_hi16 = vmovl_high_s8(vv);
            let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v_lo16)));
            let f1 = vcvtq_f32_s32(vmovl_high_s16(v_lo16));
            let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(v_hi16)));
            let f3 = vcvtq_f32_s32(vmovl_high_s16(v_hi16));
            let p = dst.as_mut_ptr().add(i);
            vst1q_f32(p, vfmaq_f32(vld1q_f32(p), w, f0));
            vst1q_f32(p.add(4), vfmaq_f32(vld1q_f32(p.add(4)), w, f1));
            vst1q_f32(p.add(8), vfmaq_f32(vld1q_f32(p.add(8)), w, f2));
            vst1q_f32(p.add(12), vfmaq_f32(vld1q_f32(p.add(12)), w, f3));
            i += 16;
        }
        while i < n {
            *dst.get_unchecked_mut(i) += weight * (*v.get_unchecked(i) as f32);
            i += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("fma") {
        unsafe { axpy_i8_avx512(weight, v, dst) };
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
        unsafe { axpy_i8_avx2(weight, v, dst) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        dst[i] += weight * (v[i] as f32);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn rms_norm_inplace_avx512(x: &mut [f32], weight: &[f32], inv_rms: f32) {
    let n = x.len();
    let v_inv = _mm512_set1_ps(inv_rms);
    let n32 = n & !31;
    let xp = x.as_mut_ptr();
    let wp = weight.as_ptr();
    let mut i = 0usize;
    while i < n32 {
        let x0 = _mm512_mul_ps(_mm512_loadu_ps(xp.add(i)), v_inv);
        let x1 = _mm512_mul_ps(_mm512_loadu_ps(xp.add(i + 16)), v_inv);
        _mm512_storeu_ps(xp.add(i), _mm512_mul_ps(x0, _mm512_loadu_ps(wp.add(i))));
        _mm512_storeu_ps(xp.add(i + 16), _mm512_mul_ps(x1, _mm512_loadu_ps(wp.add(i + 16))));
        i += 32;
    }
    while i < n {
        *xp.add(i) = *xp.add(i) * inv_rms * *wp.add(i);
        i += 1;
    }
}

#[inline]
fn rms_norm_inplace(x: &mut [f32], weight: &[f32], eps: f32) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x.iter() {
        ss += (v * v) as f64;
    }
    let mean = (ss / (n as f64)) as f32;
    let inv_rms = 1.0f32 / (mean + eps).sqrt();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let v_inv = vdupq_n_f32(inv_rms);
        let n16 = n & !15;
        let xp = x.as_mut_ptr();
        let wp = weight.as_ptr();
        let mut i = 0usize;
        while i < n16 {
            vst1q_f32(xp.add(i), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i)), v_inv), vld1q_f32(wp.add(i))));
            vst1q_f32(xp.add(i + 4), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 4)), v_inv), vld1q_f32(wp.add(i + 4))));
            vst1q_f32(xp.add(i + 8), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 8)), v_inv), vld1q_f32(wp.add(i + 8))));
            vst1q_f32(xp.add(i + 12), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 12)), v_inv), vld1q_f32(wp.add(i + 12))));
            i += 16;
        }
        while i < n {
            *xp.add(i) = *xp.add(i) * inv_rms * *wp.add(i);
            i += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if n >= 32 && is_x86_feature_detected!("avx512f") {
        unsafe { rms_norm_inplace_avx512(x, weight, inv_rms) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        x[i] = x[i] * inv_rms * weight[i];
    }
}

#[inline]
pub fn rms_norm(x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let mut ss = 0.0f64;
    for &v in x.iter() {
        ss += (v * v) as f64;
    }
    let mean = (ss / (n as f64)) as f32;
    let inv_rms = 1.0f32 / (mean + eps).sqrt();
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let v_inv = vdupq_n_f32(inv_rms);
        let n16 = n & !15;
        let xp = x.as_ptr();
        let wp = weight.as_ptr();
        let op = out.as_mut_ptr();
        let mut i = 0usize;
        while i < n16 {
            vst1q_f32(op.add(i), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i)), v_inv), vld1q_f32(wp.add(i))));
            vst1q_f32(op.add(i + 4), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 4)), v_inv), vld1q_f32(wp.add(i + 4))));
            vst1q_f32(op.add(i + 8), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 8)), v_inv), vld1q_f32(wp.add(i + 8))));
            vst1q_f32(op.add(i + 12), vmulq_f32(vmulq_f32(vld1q_f32(xp.add(i + 12)), v_inv), vld1q_f32(wp.add(i + 12))));
            i += 16;
        }
        while i < n {
            *op.add(i) = *xp.add(i) * inv_rms * *wp.add(i);
            i += 1;
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if n >= 32 && is_x86_feature_detected!("avx512f") {
        unsafe { rms_norm_scale_avx512(x, weight, inv_rms, out) };
        return;
    }
    #[allow(unreachable_code)]
    for i in 0..n {
        out[i] = x[i] * inv_rms * weight[i];
    }
}

pub fn build_rope_tables(max_seq: usize, head_dim: usize, theta: f64) -> (Vec<f32>, Vec<f32>) {
    build_rope_tables_scaled(max_seq, head_dim, theta, &RopeScaling::None)
}

/// Build RoPE `(cos, sin)` tables supporting standard RoPE, Linear scaling, Llama-3.1/3.3 smooth
/// frequency-band scaling, Gemma 4 Proportional partial-rotary RoPE, and Beam 1.0 NoPE.
pub fn build_rope_tables_scaled(
    max_seq: usize,
    head_dim: usize,
    theta: f64,
    scaling: &RopeScaling,
) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; max_seq * half];
    let mut sin = vec![0.0f32; max_seq * half];
    let inv_freqs: Vec<f64> = (0..half)
        .map(|i| {
            let base = 1.0 / theta.powf((2 * i) as f64 / (head_dim as f64));
            match *scaling {
                RopeScaling::None => base,
                RopeScaling::Linear { factor } => base / factor.max(1e-9),
                RopeScaling::Llama3 {
                    factor,
                    low_freq_factor,
                    high_freq_factor,
                    original_max_position_embeddings,
                } => {
                    let orig = original_max_position_embeddings.max(1) as f64;
                    let wavelen = 2.0 * std::f64::consts::PI / base;
                    let low_wavelen = orig / low_freq_factor;
                    let high_wavelen = orig / high_freq_factor;
                    if wavelen < high_wavelen {
                        base
                    } else if wavelen > low_wavelen {
                        base / factor
                    } else {
                        let smooth =
                            (orig / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                        (1.0 - smooth) * base / factor + smooth * base
                    }
                }
                RopeScaling::Proportional {
                    partial_rotary_factor,
                } => {
                    let rope_angles =
                        ((partial_rotary_factor * (head_dim as f64)) / 2.0).floor() as usize;
                    if i < rope_angles {
                        base
                    } else {
                        0.0
                    }
                }
                RopeScaling::NoPE => 0.0,
            }
        })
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

/// Precompute Beam 1.0 scalable-softmax query scaling LUT:
/// `lut[pos] = (1.0 + (pos + 1) / base)^exp` (for Beam 1.0: `base = 2048.0, exp = 0.1`).
pub fn build_scalable_softmax_lut(max_seq: usize, base: f64, exp: f64) -> Vec<f32> {
    (0..max_seq)
        .map(|pos| (1.0 + ((pos + 1) as f64) / base).powf(exp) as f32)
        .collect()
}

/// PyTorch tanh-approximated GELU (`gelu_pytorch_tanh` used in Gemma 4 GeGLU):
/// `0.5 * x * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x^3)))`.
#[inline]
pub fn gelu_pytorch_tanh_f32(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608f32;
    let z = SQRT_2_OVER_PI * (x + 0.044715f32 * x * x * x);
    0.5f32 * x * (1.0f32 + z.tanh())
}

#[inline]
fn apply_gated_act(act: HiddenAct, g: f32, u: f32) -> f32 {
    match act {
        HiddenAct::Silu => (g / (1.0f32 + (-g).exp())) * u,
        HiddenAct::GeluPytorchTanh => gelu_pytorch_tanh_f32(g) * u,
    }
}

/// Apply Gemma 4 / Beam 1.0 final logit softcapping in-place: `logit = cap * tanh(logit / cap)`.
#[inline]
pub fn apply_logit_softcap(logits: &mut [f32], cap: f32) {
    if cap <= 0.0 {
        return;
    }
    let inv_cap = 1.0f32 / cap;
    for v in logits.iter_mut() {
        *v = cap * (*v * inv_cap).tanh();
    }
}

/// Parameterless RMSNorm (`out = x / sqrt(mean(x^2) + eps)`), used for Gemma 4 router & V-norm.
#[inline]
fn rms_norm_no_scale(x: &[f32], eps: f32, out: &mut [f32]) {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0f32 / (ss / (x.len() as f32) + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv;
    }
}

#[inline]
fn apply_v_norm_no_scale(v: &mut [f32], num_heads: usize, head_dim: usize, eps: f32) {
    for h in 0..num_heads {
        let sl = &mut v[h * head_dim..(h + 1) * head_dim];
        let mut ss = 0.0f32;
        for &val in sl.iter() {
            ss += val * val;
        }
        let inv = 1.0f32 / (ss / (head_dim as f32) + eps).sqrt();
        for val in sl.iter_mut() {
            *val *= inv;
        }
    }
}

#[inline]
fn apply_rope(x: &mut [f32], num_heads: usize, head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let half8 = half & !7;
        let cp = cos.as_ptr();
        let sp = sin.as_ptr();
        let xp = x.as_mut_ptr();
        for h in 0..num_heads {
            let p0 = xp.add(h * head_dim);
            let p1 = p0.add(half);
            let mut j = 0usize;
            while j < half8 {
                let x0a = vld1q_f32(p0.add(j));
                let x1a = vld1q_f32(p1.add(j));
                let ca = vld1q_f32(cp.add(j));
                let sa = vld1q_f32(sp.add(j));
                vst1q_f32(p0.add(j), vfmsq_f32(vmulq_f32(x0a, ca), x1a, sa));
                vst1q_f32(p1.add(j), vfmaq_f32(vmulq_f32(x1a, ca), x0a, sa));

                let x0b = vld1q_f32(p0.add(j + 4));
                let x1b = vld1q_f32(p1.add(j + 4));
                let cb = vld1q_f32(cp.add(j + 4));
                let sb = vld1q_f32(sp.add(j + 4));
                vst1q_f32(p0.add(j + 4), vfmsq_f32(vmulq_f32(x0b, cb), x1b, sb));
                vst1q_f32(p1.add(j + 4), vfmaq_f32(vmulq_f32(x1b, cb), x0b, sb));
                j += 8;
            }
            while j < half {
                let x0 = *p0.add(j);
                let x1 = *p1.add(j);
                let c = *cp.add(j);
                let s = *sp.add(j);
                *p0.add(j) = x0 * c - x1 * s;
                *p1.add(j) = x1 * c + x0 * s;
                j += 1;
            }
        }
        return;
    }
    #[allow(unreachable_code)]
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
            let wf = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(b16), 16));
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
            let b = vld1q_u16(row_ptr.add(c));
            let w0 = vreinterpretq_f32_u32(vshll_n_u16::<16>(vget_low_u16(b)));
            let w1 = vreinterpretq_f32_u32(vshll_high_n_u16::<16>(b));
            acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x.as_ptr().add(c)));
            acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x.as_ptr().add(c + 4)));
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

#[cfg(test)]
mod prefill_bench_tests {
    use super::*;

    #[test]
    fn moe_decode_gt_topk_threads_matches_single_thread() {
        let cfg = ModelConfig {
            hidden_size: 256,
            intermediate_size: 512,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 256,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 8,
            num_experts_per_tok: 4,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        };
        let max_seq = 32usize;
        for profile in [QuantProfile::MoeH4, QuantProfile::MoeH34, QuantProfile::MoeH3G32] {
            let model = RuntimeModel::new_synthetic(cfg.clone(), max_seq, profile, 0x1607_BEEF);
            let mut logits_1t = Vec::new();
            let mut logits_4t = Vec::new();
            let mut logits_12t = Vec::new();

            for (threads, dst) in [
                (1usize, &mut logits_1t),
                (4usize, &mut logits_4t),
                (12usize, &mut logits_12t),
            ] {
                let mut kv = KvCache::new(&cfg, max_seq, KvPrecision::F32);
                let mut sc = DecodeScratch::new(&cfg, max_seq);
                for (pos, &tok) in [3u32, 17, 42, 99].iter().enumerate() {
                    model.step_token(tok, pos, &mut kv, &mut sc, pos == 3, threads);
                }
                *dst = sc.logits.clone();
            }

            for i in 0..cfg.vocab_size {
                assert!(
                    (logits_1t[i] - logits_4t[i]).abs() < 1e-4,
                    "{profile:?} 1T vs 4T mismatch at {i}: {} vs {}",
                    logits_1t[i],
                    logits_4t[i]
                );
                assert!(
                    (logits_1t[i] - logits_12t[i]).abs() < 1e-4,
                    "{profile:?} 1T vs 12T (>top_k) mismatch at {i}: {} vs {}",
                    logits_1t[i],
                    logits_12t[i]
                );
            }
        }
    }

    #[test]
    #[ignore]
    fn bench_synthetic_qwen3_30b_a3b_moe_prefill() {
        // Exact Qwen3-30B-A3B layer geometry (4 layers instead of 48 for fast reproducible CPU bench).
        let cfg = ModelConfig {
            hidden_size: 2048,
            intermediate_size: 6144,
            num_hidden_layers: 4,
            num_attention_heads: 32,
            num_key_value_heads: 4,
            head_dim: 128,
            vocab_size: 4096,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 768,
            norm_topk_prob: true,
            ..Default::default()
        };
        let prompt_len = 128usize;
        let max_seq = 256usize;
        let threads = 8usize;
        let prompt: Vec<u32> = (0..prompt_len).map(|i| ((i * 29 + 7) % cfg.vocab_size) as u32).collect();

        for profile in [QuantProfile::MoeH4, QuantProfile::MoeH34] {
            let model = RuntimeModel::new_synthetic(cfg.clone(), max_seq, profile, 0x30B0_A3B0);
            let mut kv = KvCache::new(&cfg, max_seq, KvPrecision::I8);
            let mut sc = DecodeScratch::new(&cfg, max_seq);

            // Warmup
            model.prefill(&prompt, 0, &mut kv, &mut sc, threads);
            kv.reset();

            let mut best_s = f64::INFINITY;
            for _ in 0..3 {
                kv.reset();
                let (_, s) = model.prefill(&prompt, 0, &mut kv, &mut sc, threads);
                if s < best_s {
                    best_s = s;
                }
            }
            // Scale 4-layer time by 12x to estimate full 48-layer Qwen3-30B-A3B tok/s
            let tps_4l = (prompt_len as f64) / best_s;
            let est_48l_tps = tps_4l / 12.0;
            println!(
                "[MoE 4L Qwen3-30B-A3B shape] {:?} | prompt={} | threads={} | 4L={:.1} ms ({:.1} t/s) | est 48L={:.1} t/s",
                profile,
                prompt_len,
                threads,
                best_s * 1e3,
                tps_4l,
                est_48l_tps
            );
        }

        // Measure pure-Rust cache-blocked SIMD GEMM (used on non-AMX / non-OpenBLAS CPUs and inside MoE workers)
        {
            let (m, n, k) = (128usize, 2048usize, 2048usize);
            let a = vec![0.01f32; m * k];
            let b = vec![0.02f32; n * k];
            let mut c = vec![0.0f32; m * n];
            twindragon_kernels::sgemm_nt_strided_simd_par(m, n, k, &a, &b, &mut c, n, 0, threads);
            let t0 = Instant::now();
            for _ in 0..5 {
                twindragon_kernels::sgemm_nt_strided_simd_par(m, n, k, &a, &b, &mut c, n, 0, threads);
            }
            let dt = t0.elapsed().as_secs_f64() / 5.0;
            let gflops = (2.0 * m as f64 * n as f64 * k as f64) / dt / 1e9;
            println!(
                "[Pure-Rust SIMD SGEMM] 128x2048x2048 | threads={} | {:.2} ms ({:.1} GFLOPs/s)",
                threads,
                dt * 1e3,
                gflops
            );
        }

        // Dense 12L Qwen3-0.6B-class prefill (matching `twindragon-runtime bench --threads 8 --prompt-len 128`)
        {
            let dcfg = ModelConfig {
                hidden_size: 1024,
                intermediate_size: 3072,
                num_hidden_layers: 12,
                num_attention_heads: 16,
                num_key_value_heads: 8,
                head_dim: 128,
                vocab_size: 32768,
                rms_norm_eps: 1e-6,
                rope_theta: 1_000_000.0,
                rope_scaling: RopeScaling::None,
                tie_word_embeddings: true,
                num_experts: 0,
                num_experts_per_tok: 0,
                moe_intermediate_size: 0,
                norm_topk_prob: false,
                ..Default::default()
            };
            let dprompt: Vec<u32> = (0..prompt_len).map(|k| ((k * 37 + 5) % dcfg.vocab_size) as u32).collect();
            for profile in [QuantProfile::Bf16, QuantProfile::H4DotA7, QuantProfile::H4DotA8] {
                let model = RuntimeModel::new_synthetic(dcfg.clone(), max_seq, profile, 0xF31D_0001);
                let mut kv = KvCache::new(&dcfg, max_seq, KvPrecision::I8);
                let mut sc = DecodeScratch::new(&dcfg, max_seq);
                model.step_token(1, 0, &mut kv, &mut sc, true, threads);
                kv.reset();
                let (_, s) = model.prefill(&dprompt, 0, &mut kv, &mut sc, threads);
                println!(
                    "[Dense 12L bench] {:<28} | prompt={} | threads={} | {:.1} t/s",
                    profile.label(),
                    prompt_len,
                    threads,
                    (prompt_len as f64) / s
                );
            }
        }
    }

    #[test]
    fn g64_zero_pad_704_and_2112_runtime_quant_and_matvec() {
        for &(rows, cols, expected_groups) in &[(32usize, 704usize, 11usize), (16, 2112, 33)] {
            let mut st = 0x6470_4211_2001u64 ^ (cols as u64);
            let mut next_f = || -> f32 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let v = ((st >> 33) as i32 % 2000 - 1000) as f32;
                v * 0.001
            };
            let data: Vec<u16> = (0..rows * cols).map(|_| f32_to_bf16(next_f())).collect();
            let bf16 = LinearWeight::Bf16 { rows, cols, data };
            let quant = RuntimeModel::quantize_bf16_htwist_ex(
                &bf16, 4, true, 127, 128, 0xA4B, true, true, 2,
            );
            assert_eq!(quant.rows(), rows);
            assert_eq!(quant.cols(), cols, "G64 must NOT pad cols={cols}");
            match &quant {
                LinearWeight::HTwistDot { mat, .. } => {
                    assert_eq!(mat.group_chunks, 16, "expected G64 (group_chunks=16) for cols={cols}");
                    assert_eq!(mat.mat.chunks * 4, cols, "zero-pad exact cols");
                    assert_eq!(mat.num_groups, expected_groups);
                }
                _ => panic!("expected HTwistDot for G64"),
            }

            let x: Vec<f32> = (0..cols).map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.02).collect();
            let mut y_ref = vec![0.0f32; rows];
            let mut y_1t = vec![0.0f32; rows];
            let mut y_4t = vec![0.0f32; rows];
            bf16.matvec(&x, &mut y_ref, 1);
            quant.matvec(&x, &mut y_1t, 1);
            quant.matvec(&x, &mut y_4t, 4);

            let (mut dot, mut n_ref, mut n_q) = (0.0f64, 0.0f64, 0.0f64);
            for r in 0..rows {
                assert!(
                    (y_1t[r] - y_4t[r]).abs() < 1e-4,
                    "cols={cols} row={r}: 1T {} vs 4T {}",
                    y_1t[r],
                    y_4t[r]
                );
                dot += (y_ref[r] as f64) * (y_1t[r] as f64);
                n_ref += (y_ref[r] as f64).powi(2);
                n_q += (y_1t[r] as f64).powi(2);
            }
            let cos = dot / (n_ref.sqrt() * n_q.sqrt());
            assert!(cos > 0.995, "G64 cols={cols} H4 matvec cosine too low: {cos:.6}");

            // Batched matmat exact parity with single-vector matvec
            let x2: Vec<f32> = x.iter().map(|&v| -0.75 * v + 0.05).collect();
            let mut y2_1t = vec![0.0f32; rows];
            quant.matvec(&x2, &mut y2_1t, 1);
            let mut b0 = vec![0.0f32; rows];
            let mut b1 = vec![0.0f32; rows];
            quant.matmat(&[&x, &x2], &mut [&mut b0, &mut b1], 2);
            for r in 0..rows {
                assert!((b0[r] - y_1t[r]).abs() < 1e-4, "matmat b0 mismatch at {r}");
                assert!((b1[r] - y2_1t[r]).abs() < 1e-4, "matmat b1 mismatch at {r}");
            }
        }
    }

    #[test]
    fn gemma4_config_rope_keqv_geglu_and_softcap() {
        // 1. Live schema for google/gemma-4-26B-A4B-it (nested text_config + multimodal towers)
        let mut lt = Vec::new();
        for l in 0..30 {
            if matches!(l, 5 | 11 | 17 | 23 | 29) {
                lt.push("\"full_attention\"");
            } else {
                lt.push("\"sliding_attention\"");
            }
        }
        let gemma4_26b_json = format!(
            r#"{{
                "model_type": "gemma4",
                "architectures": ["Gemma4ForConditionalGeneration"],
                "vision_config": {{ "hidden_size": 1152 }},
                "audio_config": {{ "hidden_size": 1536 }},
                "text_config": {{
                    "model_type": "gemma4_text",
                    "hidden_size": 2816,
                    "num_hidden_layers": 30,
                    "intermediate_size": 2112,
                    "moe_intermediate_size": 704,
                    "num_experts": 128,
                    "top_k_experts": 8,
                    "vocab_size": 262144,
                    "tie_word_embeddings": true,
                    "head_dim": 256,
                    "global_head_dim": 512,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 8,
                    "num_global_key_value_heads": 2,
                    "sliding_window": 1024,
                    "attention_k_eq_v": true,
                    "hidden_activation": "gelu_pytorch_tanh",
                    "final_logit_softcapping": 30.0,
                    "enable_moe_block": true,
                    "layer_types": [{}],
                    "rope_parameters": {{
                        "sliding_attention": {{ "rope_theta": 10000.0, "rope_type": "default" }},
                        "full_attention": {{ "rope_theta": 1000000.0, "rope_type": "proportional", "partial_rotary_factor": 0.25 }}
                    }}
                }}
            }}"#,
            lt.join(",")
        );
        let cfg26 = ModelConfig::from_json_str(&gemma4_26b_json).expect("parse gemma4-26B");
        assert_eq!(cfg26.model_arch, ModelArch::Gemma4);
        assert_eq!(cfg26.hidden_size, 2816);
        assert_eq!(cfg26.num_hidden_layers, 30);
        assert_eq!(cfg26.intermediate_size, 2112);
        assert_eq!(cfg26.moe_intermediate_size, 704);
        assert_eq!(cfg26.num_experts, 128);
        assert_eq!(cfg26.num_experts_per_tok, 8);
        assert_eq!(cfg26.vocab_size, 262_144);
        assert!(cfg26.tie_word_embeddings);
        assert_eq!(cfg26.global_layer_indices(), vec![5, 11, 17, 23, 29]);
        assert!(cfg26.attention_k_eq_v);
        assert!(cfg26.layer_uses_k_eq_v(5));
        assert!(!cfg26.layer_uses_k_eq_v(4));
        assert_eq!(cfg26.layer_head_dim(4), 256);
        assert_eq!(cfg26.layer_head_dim(5), 512);
        assert_eq!(cfg26.layer_num_kv_heads(4), 8);
        assert_eq!(cfg26.layer_num_kv_heads(5), 2);
        assert_eq!(cfg26.hidden_act, HiddenAct::GeluPytorchTanh);
        assert_eq!(cfg26.final_logit_softcapping, Some(30.0));
        assert_eq!(cfg26.rope_theta, 10_000.0);
        assert_eq!(cfg26.global_rope_theta, Some(1_000_000.0));
        assert_eq!(
            cfg26.global_rope_scaling,
            Some(RopeScaling::Proportional {
                partial_rotary_factor: 0.25
            })
        );
        assert!(cfg26.has_parallel_dense_moe);
        assert_eq!(cfg26.text_weight_prefix, "model.language_model.");
        assert_eq!(resolve_group_size_for_cols(128, cfg26.moe_intermediate_size), 64);
        assert_eq!(resolve_group_size_for_cols(128, cfg26.intermediate_size), 64);

        // 2. Live schema for google/gemma-4-12B-it (gemma4_unified, 48 layers)
        let gemma4_12b_json = r#"{
            "model_type": "gemma4_unified",
            "hidden_size": 3840,
            "num_hidden_layers": 48,
            "intermediate_size": 15360,
            "vocab_size": 262144,
            "head_dim": 256,
            "global_head_dim": 512,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "num_global_key_value_heads": 1,
            "attention_k_eq_v": true,
            "hidden_activation": "gelu_pytorch_tanh",
            "final_logit_softcapping": 30.0
        }"#;
        let cfg12 = ModelConfig::from_json_str(gemma4_12b_json).expect("parse gemma4-12B");
        assert_eq!(cfg12.model_arch, ModelArch::Gemma4Unified);
        assert_eq!(cfg12.global_layer_indices(), vec![5, 11, 17, 23, 29, 35, 41, 47]);
        assert_eq!(cfg12.layer_num_kv_heads(5), 1);
        assert_eq!(cfg12.layer_head_dim(5), 512);
        assert!(cfg12.layer_uses_k_eq_v(47));
        assert_eq!(cfg12.hidden_act, HiddenAct::GeluPytorchTanh);
        assert_eq!(cfg12.final_logit_softcapping, Some(30.0));

        // 3. Multimodal non-text tensor stripping check
        assert!(crate::safetensors::is_multimodal_non_text_tensor("vision_tower.encoder.weight"));
        assert!(crate::safetensors::is_multimodal_non_text_tensor("model.vision_tower.patch.weight"));
        assert!(crate::safetensors::is_multimodal_non_text_tensor("audio_tower.conv.weight"));
        assert!(crate::safetensors::is_multimodal_non_text_tensor("multi_modal_projector.linear.weight"));
        assert!(!crate::safetensors::is_multimodal_non_text_tensor("model.language_model.embed_tokens.weight"));
        assert!(!crate::safetensors::is_multimodal_non_text_tensor("model.language_model.layers.5.self_attn.k_proj.weight"));

        // 4. Proportional RoPE rotates ONLY 25% of head_dim=512 channels ([0..64] and [256..320])
        let hd = 512usize;
        let half = hd / 2;
        let (gcos, gsin) = build_rope_tables_scaled(
            64,
            hd,
            1_000_000.0,
            &RopeScaling::Proportional {
                partial_rotary_factor: 0.25,
            },
        );
        let pos = 37usize;
        let orig: Vec<f32> = (0..hd).map(|i| ((i as f32) * 0.13 - 20.0).sin() + 0.5).collect();
        let mut rot = orig.clone();
        apply_rope(
            &mut rot,
            1,
            hd,
            &gcos[pos * half..(pos + 1) * half],
            &gsin[pos * half..(pos + 1) * half],
        );
        let mut changed_rot = 0usize;
        for j in 0..64 {
            if (rot[j] - orig[j]).abs() > 1e-6 || (rot[half + j] - orig[half + j]).abs() > 1e-6 {
                changed_rot += 1;
            }
        }
        assert!(changed_rot > 50, "first 25% rotary channels must rotate (changed={changed_rot})");
        for j in 64..half {
            assert_eq!(
                rot[j].to_bits(),
                orig[j].to_bits(),
                "non-rotary lower channel {j} must remain bitwise identical"
            );
            assert_eq!(
                rot[half + j].to_bits(),
                orig[half + j].to_bits(),
                "non-rotary upper channel {} must remain bitwise identical",
                half + j
            );
        }

        // 5. GeGLU activation parity against zero-float dyadic ExactTables::gelu_tanh_exact
        let tbl = twindragon_core::ExactTables::new();
        for step in -60..=60 {
            let x = (step as f32) * 0.1;
            let dy = tbl.gelu_tanh_exact(twindragon_core::Dy::from_f64(x as f64)).to_f64() as f32;
            let rt = gelu_pytorch_tanh_f32(x);
            assert!((dy - rt).abs() < 1e-5, "GeGLU parity mismatch at x={x}: dy={dy} vs rt={rt}");
        }

        // 6. End-to-end synthetic Gemma 4 MoE forward pass:
        //    sliding L0 (hd=64, n_kv=4) + global L1 (hd=128, n_kv=2, K=V empty v_proj, proportional RoPE)
        //    + G64 zero-pad moe_intermediate_size=704 + parallel dense GeGLU + final_logit_softcapping=30.0
        let tiny_gemma4 = ModelConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 4,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: true,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 704,
            norm_topk_prob: true,
            model_arch: ModelArch::Gemma4,
            hidden_act: HiddenAct::GeluPytorchTanh,
            layer_types: vec![LayerAttnKind::Sliding, LayerAttnKind::Full],
            sliding_window: Some(2),
            global_head_dim: Some(128),
            num_global_key_value_heads: Some(2),
            attention_k_eq_v: true,
            global_rope_theta: Some(1_000_000.0),
            global_rope_scaling: Some(RopeScaling::Proportional {
                partial_rotary_factor: 0.25,
            }),
            final_logit_softcapping: Some(30.0),
            has_parallel_dense_moe: true,
            moe_first_layer: 0,
            scalable_softmax_base: None,
            has_attn_gate: false,
            text_weight_prefix: "model.language_model.".to_string(),
            max_position_embeddings: 32768,
            activation_qmax: None,
        };
        let mut model = RuntimeModel::new_synthetic(tiny_gemma4.clone(), 16, QuantProfile::MoeH4, 0x6E44_A404);
        assert!(model.layers[1].attention_k_eq_v);
        assert_eq!(model.layers[1].v_proj.rows(), 0, "global K=V layer must have empty v_proj");
        if let LayerMlp::Moe(ref moe) = model.layers[0].mlp {
            assert_eq!(moe.experts[0].down_proj.cols(), 704, "G64 expert cols must remain 704");
            if let LinearWeight::HTwistDot { mat, .. } = &moe.experts[0].down_proj {
                assert_eq!(mat.group_chunks, 16, "G64 group_chunks=16 for 704");
            } else {
                panic!("expected HTwistDot G64 expert");
            }
            assert!(moe.shared_expert.is_some(), "Gemma 4 parallel dense MLP must be present");
        } else {
            panic!("expected MoE layer");
        }

        // Amplify final_norm so raw logits exceed 30.0 and verify exact softcapping formula
        for v in &mut model.final_norm {
            *v = 500.0;
        }
        let mut kv_cap = KvCache::new(&tiny_gemma4, 16, KvPrecision::F32);
        let mut sc_cap = DecodeScratch::new(&tiny_gemma4, 16);
        for (pos, &tok) in [1u32, 7, 13, 29].iter().enumerate() {
            model.step_token(tok, pos, &mut kv_cap, &mut sc_cap, pos == 3, 2);
        }
        let mut uncapped_model = RuntimeModel {
            cfg: ModelConfig {
                final_logit_softcapping: None,
                ..model.cfg.clone()
            },
            embed_bf16: model.embed_bf16.clone(),
            lm_head: model.lm_head.clone(),
            final_norm: model.final_norm.clone(),
            layers: model.layers.clone(),
            rope_cos: model.rope_cos.clone(),
            rope_sin: model.rope_sin.clone(),
            global_rope_cos: model.global_rope_cos.clone(),
            global_rope_sin: model.global_rope_sin.clone(),
            scalable_softmax_lut: model.scalable_softmax_lut.clone(),
            max_seq: model.max_seq,
            nested_cpu_mode: NestedCpuMode::Off,
            split_plane: None,
        };
        let _ = &mut uncapped_model;
        let mut kv_raw = KvCache::new(&uncapped_model.cfg, 16, KvPrecision::F32);
        let mut sc_raw = DecodeScratch::new(&uncapped_model.cfg, 16);
        for (pos, &tok) in [1u32, 7, 13, 29].iter().enumerate() {
            uncapped_model.step_token(tok, pos, &mut kv_raw, &mut sc_raw, pos == 3, 2);
        }
        for i in 0..tiny_gemma4.vocab_size {
            assert!(sc_cap.logits[i].is_finite());
            assert!(sc_cap.logits[i].abs() <= 30.0);
            let expected = 30.0f32 * (sc_raw.logits[i] / 30.0f32).tanh();
            assert!(
                (sc_cap.logits[i] - expected).abs() < 1e-5,
                "softcap mismatch at {i}: {} vs {}",
                sc_cap.logits[i],
                expected
            );
        }
    }

    #[test]
    fn beam1_config_nope_ssmax_and_attn_gate() {
        // 1. Live schema for reflection/Beam-1.0-501B-A23B
        let mut lt = Vec::new();
        for l in 0..52 {
            if matches!(l, 5 | 11 | 17 | 23 | 29 | 35 | 41 | 47 | 51) {
                lt.push("\"full_attention\"");
            } else {
                lt.push("\"sliding_attention\"");
            }
        }
        let beam_json = format!(
            r#"{{
                "model_type": "beam",
                "architectures": ["BeamForCausalLM"],
                "hidden_size": 5120,
                "num_hidden_layers": 52,
                "intermediate_size": 20480,
                "moe_intermediate_size": 2560,
                "num_experts": 256,
                "num_experts_per_tok": 8,
                "first_k_dense_replace": 3,
                "vocab_size": 151936,
                "head_dim": 128,
                "num_attention_heads": 48,
                "num_key_value_heads": 8,
                "sliding_window": 512,
                "final_logit_softcapping": 30.0,
                "layer_types": [{}],
                "rope_parameters": {{
                    "sliding_attention": {{ "rope_theta": 10000.0, "rope_type": "default" }},
                    "full_attention": null
                }}
            }}"#,
            lt.join(",")
        );
        let cfg = ModelConfig::from_json_str(&beam_json).expect("parse Beam-1.0");
        assert_eq!(cfg.model_arch, ModelArch::Beam);
        assert_eq!(cfg.hidden_size, 5120);
        assert_eq!(cfg.num_hidden_layers, 52);
        assert_eq!(cfg.intermediate_size, 20480);
        assert_eq!(cfg.moe_intermediate_size, 2560);
        assert_eq!(cfg.num_experts, 256);
        assert_eq!(cfg.num_experts_per_tok, 8);
        assert_eq!(cfg.vocab_size, 151_936);
        assert_eq!(cfg.sliding_window, Some(512));
        assert_eq!(cfg.global_layer_indices(), vec![5, 11, 17, 23, 29, 35, 41, 47, 51]);
        assert!(cfg.layer_uses_nope(5));
        assert!(cfg.layer_uses_nope(51));
        assert!(!cfg.layer_uses_nope(4));
        assert!(!cfg.layer_is_moe(0));
        assert!(!cfg.layer_is_moe(2));
        assert!(cfg.layer_is_moe(3));
        assert!(cfg.layer_is_moe(51));
        assert!(cfg.has_attn_gate);
        assert_eq!(cfg.scalable_softmax_base, Some((2048.0, 0.1)));
        assert_eq!(cfg.final_logit_softcapping, Some(30.0));

        // 2. Scalable-softmax LUT verification: (1 + (pos + 1) / 2048)^0.1
        let lut = build_scalable_softmax_lut(16384, 2048.0, 0.1);
        for &pos in &[0usize, 127, 2047, 4095, 16383] {
            let expected = (1.0f64 + ((pos + 1) as f64) / 2048.0).powf(0.1) as f32;
            assert!(
                (lut[pos] - expected).abs() < 1e-6,
                "scalable-softmax LUT mismatch at pos={pos}: {} vs {}",
                lut[pos],
                expected
            );
        }

        // 3. Synthetic 2-layer Beam 1.0 forward path (L0 dense sliding RoPE, L1 MoE global NoPE + ssmax + pre-o_proj gate)
        let tiny_beam = ModelConfig {
            hidden_size: 128,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 32,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 128,
            norm_topk_prob: true,
            model_arch: ModelArch::Beam,
            hidden_act: HiddenAct::Silu,
            layer_types: vec![LayerAttnKind::Sliding, LayerAttnKind::Full],
            sliding_window: Some(4),
            global_head_dim: None,
            num_global_key_value_heads: None,
            attention_k_eq_v: false,
            global_rope_theta: None,
            global_rope_scaling: Some(RopeScaling::NoPE),
            final_logit_softcapping: Some(30.0),
            has_parallel_dense_moe: false,
            moe_first_layer: 1,
            scalable_softmax_base: Some((2048.0, 0.1)),
            has_attn_gate: true,
            text_weight_prefix: "model.".to_string(),
            max_position_embeddings: 32768,
            activation_qmax: None,
        };
        let mut model = RuntimeModel::new_synthetic(tiny_beam.clone(), 16, QuantProfile::Bf16, 0xBEA4_501B);
        assert!(matches!(model.layers[0].mlp, LayerMlp::Dense { .. }));
        assert!(matches!(model.layers[1].mlp, LayerMlp::Moe(_)));
        assert!(model.layers[1].attn_gate_proj.is_some());

        // Run multi-token decode and verify finite softcapped logits
        let mut kv = KvCache::new(&tiny_beam, 16, KvPrecision::F32);
        let mut sc = DecodeScratch::new(&tiny_beam, 16);
        for (pos, &tok) in [2u32, 9, 15].iter().enumerate() {
            model.step_token(tok, pos, &mut kv, &mut sc, pos == 2, 2);
        }
        assert!(sc.logits.iter().all(|v| v.is_finite() && v.abs() <= 30.0));

        // 4. Exact numerical verification of pre-`o_proj` sigmoid gate on layer 1:
        //    Zero out layer 1 MLP and gate_proj weights, then test bias = -20 (gate~0), 0 (gate=0.5), +20 (gate~1).
        let qd = tiny_beam.layer_q_dim(1);
        let d = tiny_beam.hidden_size;
        model.layers[1].attn_gate_proj = Some(LinearWeight::Bf16 {
            rows: qd,
            cols: d,
            data: vec![0u16; qd * d],
        });
        model.layers[1].mlp = LayerMlp::Dense {
            gate_proj: LinearWeight::Bf16 { rows: tiny_beam.intermediate_size, cols: d, data: vec![0u16; tiny_beam.intermediate_size * d] },
            up_proj: LinearWeight::Bf16 { rows: tiny_beam.intermediate_size, cols: d, data: vec![0u16; tiny_beam.intermediate_size * d] },
            down_proj: LinearWeight::Bf16 { rows: d, cols: tiny_beam.intermediate_size, data: vec![0u16; d * tiny_beam.intermediate_size] },
        };
        let h_in: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.17 - 10.0).cos()).collect();
        let run_with_bias = |m: &mut RuntimeModel, bias_val: f32| -> Vec<f32> {
            m.layers[1].attn_gate_bias = Some(vec![bias_val; qd]);
            let mut kv_l = KvCache::new(&tiny_beam, 16, KvPrecision::F32);
            let mut sc_l = DecodeScratch::new(&tiny_beam, 16);
            sc_l.h.copy_from_slice(&h_in);
            m.forward_layer_token_pub(1, 0, &mut kv_l, &mut sc_l, 1);
            sc_l.h
        };
        let h_off = run_with_bias(&mut model, -20.0);
        let h_half = run_with_bias(&mut model, 0.0);
        let h_full = run_with_bias(&mut model, 20.0);
        let mut max_delta = 0.0f32;
        for i in 0..d {
            let d_off = h_off[i] - h_in[i];
            let d_half = h_half[i] - h_in[i];
            let d_full = h_full[i] - h_in[i];
            max_delta = max_delta.max(d_full.abs());
            assert!(d_off.abs() < 1e-6, "bias=-20 must gate attention off: d_off={d_off}");
            assert!(
                (d_half - 0.5 * d_full).abs() < 1e-5,
                "bias=0 (sigmoid=0.5) must yield exact half attention output at {i}: {} vs {}",
                d_half,
                0.5 * d_full
            );
        }
        assert!(max_delta > 1e-3, "attention contribution must be non-trivial (max_delta={max_delta})");
    }

}

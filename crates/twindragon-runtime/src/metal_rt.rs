// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Apple Silicon Metal GPU Full-Model Inference Backend (`#[cfg(target_os = "macos")]`).
//!
//! Zero external Cargo dependencies: links against `metal/twindragon_metal_rt.mm` compiled by
//! `build.rs` and embeds `metal/twindragon_runtime.metal` via `include_str!`.
//! Executes an entire `HTwistDot` Llama/Qwen2/Qwen3 Transformer pass (all layers + RMSNorm +
//! RHT-64 + QK-Norm + RoPE + FP16 KV Cache + GQA Attention + SwiGLU + `lm_head`) in a single
//! `MTLCommandBuffer` per token with zero CPU round-trips per layer.

#[cfg(target_os = "macos")]
use crate::engine::{ExpertMlp, LayerMlp, LinearWeight};
use crate::engine::RuntimeModel;
#[cfg(target_os = "macos")]
use twindragon_kernels::q4k_baseline::f32_to_f16;
#[cfg(target_os = "macos")]
use std::ffi::{c_void, CString};
#[cfg(target_os = "macos")]
use std::time::Instant;

#[cfg(target_os = "macos")]
const METAL_RUNTIME_SRC: &str = include_str!("../../../metal/twindragon_runtime.metal");

#[cfg(target_os = "macos")]
extern "C" {
    fn twindragon_metal_create(
        msl_source: *const std::ffi::c_char,
        d: u32,
        inter: u32,
        n_layers: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        vocab_size: u32,
        max_seq: u32,
        eps: f32,
        final_norm: *const f32,
        rope_cos: *const f32,
        rope_sin: *const f32,
        embed_bf16: *const u16,
    ) -> *mut c_void;

    fn twindragon_metal_set_layer_norms(
        ptr: *mut c_void,
        l: u32,
        input_norm: *const f32,
        post_attn_norm: *const f32,
        q_norm: *const f32,
        q_norm_len: u32,
        k_norm: *const f32,
        k_norm_len: u32,
    );

    fn twindragon_metal_set_linear(
        ptr: *mut c_void,
        l: u32,
        proj_id: u32,
        data: *const u8,
        data_len: usize,
        scales_f16: *const u16,
        scales_len: usize,
        signs: *const i8,
        has_rht: u32,
        rows: u32,
        cols: u32,
        num_blocks: u32,
        block_stride: u32,
        num_groups: u32,
        groups_per_block: u32,
        k_bits: u32,
    );

    fn twindragon_metal_set_moe_router(
        ptr: *mut c_void,
        l: u32,
        router_gate: *const f32,
        num_experts: u32,
        top_k: u32,
        moe_inter: u32,
        norm_topk_prob: u32,
        shared_expert_gate: *const f32,
    );

    fn twindragon_metal_set_moe_experts(
        ptr: *mut c_void,
        l: u32,
        bank_id: u32,
        data: *const u8,
        data_len: usize,
        scales_f16: *const u16,
        scales_len: usize,
        signs: *const i8,
        signs_len: usize,
        has_rht: u32,
        rows: u32,
        cols: u32,
        num_blocks: u32,
        block_stride: u32,
        num_groups: u32,
        groups_per_block: u32,
        k_bits: u32,
        data_stride: u32,
        scale_stride: u32,
    );

    fn twindragon_metal_step(
        ptr: *mut c_void,
        token_id: u32,
        pos: u32,
        compute_logits: u32,
        out_logits: *mut f32,
        out_gpu_ms: *mut f64,
    );

    fn twindragon_metal_step_greedy(
        ptr: *mut c_void,
        token_id: u32,
        pos: u32,
        out_gpu_ms: *mut f64,
    ) -> u32;

    fn twindragon_metal_step_greedy_n(
        ptr: *mut c_void,
        first_token: u32,
        start_pos: u32,
        n_steps: u32,
        out_tokens: *mut u32,
        out_gpu_ms: *mut f64,
    );

    fn twindragon_metal_prefill(
        ptr: *mut c_void,
        tokens: *const u32,
        count: u32,
        start_pos: u32,
        out_logits: *mut f32,
        out_gpu_ms: *mut f64,
    );

    fn twindragon_metal_prefill_greedy(
        ptr: *mut c_void,
        tokens: *const u32,
        count: u32,
        start_pos: u32,
        out_gpu_ms: *mut f64,
    ) -> u32;

    fn twindragon_metal_set_qkv_bias(
        ptr: *mut c_void,
        l: u32,
        q_bias: *const f32,
        q_len: u32,
        k_bias: *const f32,
        k_len: u32,
        v_bias: *const f32,
        v_len: u32,
    );

    fn twindragon_metal_set_act_qmax(ptr: *mut c_void, qmax: f32);
    fn twindragon_metal_set_det_mode(ptr: *mut c_void, mode: u32);

    fn twindragon_metal_kv_cap(ptr: *mut c_void) -> u32;

    fn twindragon_metal_set_kv_mode(ptr: *mut c_void, kv_mode: u32) -> u32;

    fn twindragon_metal_kv_mode(ptr: *mut c_void) -> u32;

    fn twindragon_metal_set_moe_routing(ptr: *mut c_void, top_p: f32, min_k: u32, top_k_override: u32);

    fn twindragon_metal_set_moe_spec_config(ptr: *mut c_void, expert_budget: u32, matmat_min_batch: u32);

    fn twindragon_metal_verify_greedy(
        ptr: *mut c_void,
        tokens: *const u32,
        count: u32,
        start_pos: u32,
        out_argmax: *mut u32,
        out_gpu_ms: *mut f64,
    );

    fn twindragon_metal_set_shared_prefix(ptr: *mut c_void, prefix_len: u32);

    fn twindragon_metal_prefill_slot_greedy(
        ptr: *mut c_void,
        slot: u32,
        slot_stride: u32,
        tokens: *const u32,
        count: u32,
        start_pos: u32,
        out_gpu_ms: *mut f64,
    ) -> u32;

    fn twindragon_metal_step_batch_greedy(
        ptr: *mut c_void,
        batch: u32,
        slot_stride: u32,
        slots: *const u32,
        tokens: *const u32,
        positions: *const u32,
        out_next_tokens: *mut u32,
        out_gpu_ms: *mut f64,
    );

    fn twindragon_metal_eval_probe_chunk(
        ptr: *mut c_void,
        tokens: *const u32,
        count: u32,
        score_start: u32,
        targets: *const u32,
        n_scored: u32,
        topk: u32,
        ref_topk_ids: *const u32,
        out_argmax: *mut u32,
        out_lse: *mut f64,
        out_tgt: *mut f32,
        out_topk: *mut f32,
        out_gpu_ms: *mut f64,
    );

    fn twindragon_metal_export_kv_f16(
        ptr: *mut c_void,
        layer: u32,
        start_pos: u32,
        count: u32,
        out_k_f16: *mut u16,
        out_v_f16: *mut u16,
    ) -> u32;

    fn twindragon_metal_import_kv_f16(
        ptr: *mut c_void,
        layer: u32,
        start_pos: u32,
        count: u32,
        in_k_f16: *const u16,
        in_v_f16: *const u16,
    ) -> u32;

    fn twindragon_metal_step_hidden(
        ptr: *mut c_void,
        pos: u32,
        kv_offset: u32,
        in_out_hidden: *mut f32,
        out_gpu_ms: *mut f64,
    );

    fn twindragon_metal_destroy(ptr: *mut c_void);
}

/// Metal GPU KV cache precision mode (default: `F16`, strictly lossless).
/// `RhtI8` and `RhtQ4` are opt-in Hadamard-rotated quantized KV caches (head_dim == 128).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MetalKvMode {
    F16 = 0,
    RhtI8 = 1,
    RhtQ4 = 2,
}

impl MetalKvMode {
    pub fn label(self) -> &'static str {
        match self {
            MetalKvMode::F16 => "F16",
            MetalKvMode::RhtI8 => "RHT-I8",
            MetalKvMode::RhtQ4 => "RHT-Q4",
        }
    }
}

pub struct MetalRuntime {
    #[cfg(target_os = "macos")]
    ptr: *mut c_void,
    pub vocab_size: usize,
}

// Apple Metal MTLCommandQueue/MTLBuffer handles are safe to move between threads when
// access is externally serialized (e.g. inside `Mutex<InferenceEngine>`).
unsafe impl Send for MetalRuntime {}

impl MetalRuntime {
    /// Upload an `HTwistDot` `RuntimeModel` into Apple Silicon Unified Memory Metal GPU buffers.
    #[cfg(target_os = "macos")]
    pub fn from_model(model: &RuntimeModel) -> Result<Self, String> {
        let cfg = &model.cfg;
        let c_src = CString::new(METAL_RUNTIME_SRC).map_err(|e| e.to_string())?;
        let emb_ptr = model
            .embed_bf16
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or(std::ptr::null());

        let mut max_inter = cfg.intermediate_size.max(cfg.expert_inter());
        for layer in &model.layers {
            if let LayerMlp::Moe(moe) = &layer.mlp {
                if let Some(sh) = moe.shared_expert.as_ref() {
                    max_inter = max_inter.max(sh.gate_proj.rows());
                }
            }
        }

        let ptr = unsafe {
            twindragon_metal_create(
                c_src.as_ptr(),
                cfg.hidden_size as u32,
                max_inter as u32,
                cfg.num_hidden_layers as u32,
                cfg.num_attention_heads as u32,
                cfg.num_key_value_heads as u32,
                cfg.head_dim as u32,
                cfg.vocab_size as u32,
                model.max_seq as u32,
                cfg.rms_norm_eps,
                model.final_norm.as_ptr(),
                model.rope_cos.as_ptr(),
                model.rope_sin.as_ptr(),
                emb_ptr,
            )
        };
        if ptr.is_null() {
            return Err("Metal GPU device/queue unavailable on this host".to_string());
        }
        // Wrap early so any validation error below cleans up `ptr` via Drop.
        let rt = Self {
            ptr,
            vocab_size: cfg.vocab_size,
        };

        let upload_lin = |l: usize, proj_id: u32, w: &LinearWeight| -> Result<(), String> {
            match w {
                LinearWeight::HTwistDot { mat, .. } => {
                    let scales_f16: Vec<u16> = mat.group_scales.iter().map(|&s| f32_to_f16(s)).collect();
                    let (signs_ptr, has_rht) = match mat.rht_signs.as_ref() {
                        Some(s) if mat.rht_block_size == 64 => (s.as_ptr(), 1u32),
                        Some(_) => {
                            return Err("Metal GPU runtime currently requires RHT block_size == 64".to_string());
                        }
                        None => (std::ptr::null(), 0u32),
                    };
                    let groups_per_block = (256 / (mat.group_chunks * 4)) as u32;
                    unsafe {
                        twindragon_metal_set_linear(
                            rt.ptr,
                            l as u32,
                            proj_id,
                            mat.mat.data.as_ptr(),
                            mat.mat.data.len(),
                            scales_f16.as_ptr(),
                            scales_f16.len(),
                            signs_ptr,
                            has_rht,
                            mat.mat.rows as u32,
                            (mat.mat.chunks * 4) as u32,
                            mat.mat.num_blocks as u32,
                            mat.mat.block_stride as u32,
                            mat.num_groups as u32,
                            groups_per_block,
                            mat.mat.k_bits as u32,
                        );
                    }
                    Ok(())
                }
                _ => {
                    // Auto-convert non-HTwistDot lm_head (e.g. Q4_K / Q6_K / BF16 from twindragon.cpp GGUF)
                    // to canonical TD_H5 so any Twindragon GGUF runs on Metal GPU out of the box!
                    if proj_id == 7 {
                        let bf16_data: Vec<u16> = match w {
                            LinearWeight::Bf16 { data, .. } => data.clone(),
                            LinearWeight::Q4K(q) => q
                                .dequantize()
                                .into_iter()
                                .map(|v| crate::safetensors::f32_to_bf16(v as f32))
                                .collect(),
                            LinearWeight::Q6K(q) => q
                                .dequantize()
                                .into_iter()
                                .map(|v| crate::safetensors::f32_to_bf16(v as f32))
                                .collect(),
                            _ => {
                                return Err("Metal GPU runtime requires HTwistDot weights (use profile h4-dot / h4-dot-a8 / h4-dot-m / moe-h4 / moe-h34)".to_string());
                            }
                        };
                        let bf16_lin = LinearWeight::Bf16 {
                            rows: w.rows(),
                            cols: w.cols(),
                            data: bf16_data,
                        };
                        let threads = std::thread::available_parallelism()
                            .map(|n| n.get().min(8))
                            .unwrap_or(4);
                        let td_head = RuntimeModel::quantize_bf16_htwist_ex(
                            &bf16_lin, 5, true, 63, 128, 0, true, true, threads,
                        );
                        if let LinearWeight::HTwistDot { mat, .. } = &td_head {
                            let scales_f16: Vec<u16> =
                                mat.group_scales.iter().map(|&s| f32_to_f16(s)).collect();
                            let (signs_ptr, has_rht) = match mat.rht_signs.as_ref() {
                                Some(s) if mat.rht_block_size == 64 => (s.as_ptr(), 1u32),
                                _ => (std::ptr::null(), 0u32),
                            };
                            let groups_per_block = (256 / (mat.group_chunks * 4)) as u32;
                            unsafe {
                                twindragon_metal_set_linear(
                                    rt.ptr,
                                    l as u32,
                                    proj_id,
                                    mat.mat.data.as_ptr(),
                                    mat.mat.data.len(),
                                    scales_f16.as_ptr(),
                                    scales_f16.len(),
                                    signs_ptr,
                                    has_rht,
                                    mat.mat.rows as u32,
                                    (mat.mat.chunks * 4) as u32,
                                    mat.mat.num_blocks as u32,
                                    mat.mat.block_stride as u32,
                                    mat.num_groups as u32,
                                    groups_per_block,
                                    mat.mat.k_bits as u32,
                                );
                            }
                            return Ok(());
                        }
                    }
                    Err("Metal GPU runtime requires HTwistDot weights (use profile h4-dot / h4-dot-a8 / h4-dot-m / moe-h4 / moe-h34)".to_string())
                }
            }
        };

        let upload_expert_bank = |l: usize,
                                  bank_id: u32,
                                  experts: &[ExpertMlp],
                                  per_expert_signs: bool,
                                  pick: fn(&ExpertMlp) -> &LinearWeight|
         -> Result<(u32, u32, Vec<i8>), String> {
            let n_exp = experts.len();
            let first = match pick(&experts[0]) {
                LinearWeight::HTwistDot { mat, .. } => mat,
                _ => {
                    return Err(
                        "Metal GPU MoE runtime requires HTwistDot expert weights (use moe-h4 / moe-h34 / moe-h3 / moe-h3-g32)"
                            .to_string(),
                    );
                }
            };
            let rows = first.mat.rows;
            let cols = first.mat.chunks * 4;
            let num_blocks = first.mat.num_blocks;
            let block_stride = first.mat.block_stride;
            let num_groups = first.num_groups;
            let groups_per_block = (256 / (first.group_chunks * 4)) as u32;
            let k_bits = first.mat.k_bits;
            let data_stride = first.mat.data.len();
            let scale_stride = first.group_scales.len();
            let has_rht = match first.rht_signs.as_ref() {
                Some(_) if first.rht_block_size == 64 => 1u32,
                Some(_) => return Err("Metal GPU MoE runtime requires RHT block_size == 64".to_string()),
                None => 0u32,
            };

            let mut packed_data = Vec::with_capacity(n_exp * data_stride);
            let mut packed_scales = Vec::with_capacity(n_exp * scale_stride);
            let mut packed_signs: Vec<i8> = if has_rht != 0 {
                Vec::with_capacity(if per_expert_signs { n_exp * cols } else { cols })
            } else {
                Vec::new()
            };

            for (e_idx, exp) in experts.iter().enumerate() {
                let mat = match pick(exp) {
                    LinearWeight::HTwistDot { mat, .. } => mat,
                    _ => return Err("Metal GPU MoE runtime requires HTwistDot weights across all experts".to_string()),
                };
                if mat.mat.rows != rows
                    || mat.mat.chunks * 4 != cols
                    || mat.mat.num_blocks != num_blocks
                    || mat.mat.block_stride != block_stride
                    || mat.num_groups != num_groups
                    || mat.mat.k_bits != k_bits
                    || mat.mat.data.len() != data_stride
                    || mat.group_scales.len() != scale_stride
                {
                    return Err(format!(
                        "Layer {l} expert {e_idx} has non-uniform HTwistDot geometry in bank {bank_id}"
                    ));
                }
                if has_rht != 0 {
                    let s = mat.rht_signs.as_ref().ok_or_else(|| {
                        format!("Layer {l} expert {e_idx} missing RHT signs in bank {bank_id}")
                    })?;
                    if mat.rht_block_size != 64 || s.len() != cols {
                        return Err(format!(
                            "Layer {l} expert {e_idx} has incompatible RHT-64 signs in bank {bank_id}"
                        ));
                    }
                    if per_expert_signs {
                        packed_signs.extend_from_slice(s);
                    } else if e_idx == 0 {
                        packed_signs.extend_from_slice(s);
                    } else if s.as_slice() != packed_signs.as_slice() {
                        return Err(format!(
                            "Layer {l} expert {e_idx} gate/up RHT signs must be shared across experts for Metal GPU MoE"
                        ));
                    }
                } else if mat.rht_signs.is_some() {
                    return Err(format!(
                        "Layer {l} expert {e_idx} has unexpected RHT signs in bank {bank_id}"
                    ));
                }
                packed_data.extend_from_slice(&mat.mat.data);
                packed_scales.extend(mat.group_scales.iter().map(|&s| f32_to_f16(s)));
            }

            unsafe {
                twindragon_metal_set_moe_experts(
                    rt.ptr,
                    l as u32,
                    bank_id,
                    packed_data.as_ptr(),
                    packed_data.len(),
                    packed_scales.as_ptr(),
                    packed_scales.len(),
                    if has_rht != 0 { packed_signs.as_ptr() } else { std::ptr::null() },
                    packed_signs.len(),
                    has_rht,
                    rows as u32,
                    cols as u32,
                    num_blocks as u32,
                    block_stride as u32,
                    num_groups as u32,
                    groups_per_block,
                    k_bits as u32,
                    data_stride as u32,
                    scale_stride as u32,
                );
            }
            Ok((groups_per_block, has_rht, packed_signs))
        };

        for (l, layer) in model.layers.iter().enumerate() {
            let (qn_ptr, qn_len) = match layer.q_norm.as_ref() {
                Some(v) => (v.as_ptr(), v.len() as u32),
                None => (std::ptr::null(), 0u32),
            };
            let (kn_ptr, kn_len) = match layer.k_norm.as_ref() {
                Some(v) => (v.as_ptr(), v.len() as u32),
                None => (std::ptr::null(), 0u32),
            };
            unsafe {
                twindragon_metal_set_layer_norms(
                    rt.ptr,
                    l as u32,
                    layer.input_norm.as_ptr(),
                    layer.post_attn_norm.as_ptr(),
                    qn_ptr,
                    qn_len,
                    kn_ptr,
                    kn_len,
                );
                if layer.q_bias.is_some() || layer.k_bias.is_some() || layer.v_bias.is_some() {
                    let (qb_p, qb_l) = layer.q_bias.as_ref().map(|v| (v.as_ptr(), v.len() as u32)).unwrap_or((std::ptr::null(), 0));
                    let (kb_p, kb_l) = layer.k_bias.as_ref().map(|v| (v.as_ptr(), v.len() as u32)).unwrap_or((std::ptr::null(), 0));
                    let (vb_p, vb_l) = layer.v_bias.as_ref().map(|v| (v.as_ptr(), v.len() as u32)).unwrap_or((std::ptr::null(), 0));
                    twindragon_metal_set_qkv_bias(rt.ptr, l as u32, qb_p, qb_l, kb_p, kb_l, vb_p, vb_l);
                }
            }
            upload_lin(l, 0, &layer.q_proj)?;
            upload_lin(l, 1, &layer.k_proj)?;
            upload_lin(l, 2, &layer.v_proj)?;
            upload_lin(l, 3, &layer.o_proj)?;
            match &layer.mlp {
                LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                    upload_lin(l, 4, gate_proj)?;
                    upload_lin(l, 5, up_proj)?;
                    upload_lin(l, 6, down_proj)?;
                }
                LayerMlp::Moe(moe) => {
                    if moe.experts.is_empty() || moe.num_experts > 256 || moe.top_k == 0 || moe.top_k > 32 {
                        return Err(format!(
                            "Metal GPU MoE requires 1..=256 experts and 1..=32 top_k (got num_experts={}, top_k={})",
                            moe.num_experts, moe.top_k
                        ));
                    }
                    let moe_inter = moe.experts[0].gate_proj.rows();
                    let sh_gate_ptr = moe
                        .shared_expert_gate
                        .as_ref()
                        .map(|v| v.as_ptr())
                        .unwrap_or(std::ptr::null());
                    unsafe {
                        twindragon_metal_set_moe_router(
                            rt.ptr,
                            l as u32,
                            moe.router_gate.as_ptr(),
                            moe.num_experts as u32,
                            moe.top_k as u32,
                            moe_inter as u32,
                            if moe.norm_topk_prob { 1u32 } else { 0u32 },
                            sh_gate_ptr,
                        );
                    }
                    let (g_gpb, g_rht, g_signs) =
                        upload_expert_bank(l, 0, &moe.experts, false, |e| &e.gate_proj)?;
                    let (u_gpb, u_rht, u_signs) =
                        upload_expert_bank(l, 1, &moe.experts, false, |e| &e.up_proj)?;
                    if g_gpb != u_gpb || g_rht != u_rht || g_signs != u_signs {
                        return Err(format!(
                            "Layer {l} MoE gate_proj and up_proj must share input quantization & RHT signs"
                        ));
                    }
                    upload_expert_bank(l, 2, &moe.experts, true, |e| &e.down_proj)?;

                    if let Some(sh) = moe.shared_expert.as_ref() {
                        upload_lin(l, 8, &sh.gate_proj)?;
                        upload_lin(l, 9, &sh.up_proj)?;
                        upload_lin(l, 10, &sh.down_proj)?;
                    }
                }
            }
        }
        upload_lin(0, 7, &model.lm_head)?;

        Ok(rt)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn from_model(_model: &RuntimeModel) -> Result<Self, String> {
        Err("Metal GPU runtime is only available on macOS Apple Silicon".to_string())
    }

    /// Stream a model onto Apple Silicon Metal GPU layer-by-layer, dropping each CPU layer
    /// immediately after upload so peak Unified RAM stays ~1× model size + 1 layer (not 2×!).
    #[cfg(target_os = "macos")]
    pub fn from_stream<F>(
        header: crate::engine::ModelStreamHeader,
        mut next_layer: F,
    ) -> Result<(Self, usize, usize), String>
    where
        F: FnMut() -> Result<Option<crate::engine::TransformerLayer>, String>,
    {
        let crate::engine::ModelStreamHeader {
            cfg,
            embed_bf16,
            lm_head,
            final_norm,
            rope_cos,
            rope_sin,
            max_seq,
            mut max_inter_hint,
            ..
        } = header;
        let layer0 = next_layer()?;
        if let Some(ref l0) = layer0 {
            if let LayerMlp::Moe(moe) = &l0.mlp {
                if let Some(sh) = moe.shared_expert.as_ref() {
                    max_inter_hint = max_inter_hint.max(sh.gate_proj.rows());
                }
            }
        }
        let c_src = CString::new(METAL_RUNTIME_SRC).map_err(|e| e.to_string())?;
        let emb_ptr = embed_bf16
            .as_ref()
            .map(|v| v.as_ptr())
            .unwrap_or(std::ptr::null());

        let ptr = unsafe {
            twindragon_metal_create(
                c_src.as_ptr(),
                cfg.hidden_size as u32,
                max_inter_hint as u32,
                cfg.num_hidden_layers as u32,
                cfg.num_attention_heads as u32,
                cfg.num_key_value_heads as u32,
                cfg.head_dim as u32,
                cfg.vocab_size as u32,
                max_seq as u32,
                cfg.rms_norm_eps,
                final_norm.as_ptr(),
                rope_cos.as_ptr(),
                rope_sin.as_ptr(),
                emb_ptr,
            )
        };
        if ptr.is_null() {
            return Err("Metal GPU device/queue unavailable on this host".to_string());
        }
        drop(embed_bf16);
        drop(final_norm);
        drop(rope_cos);
        drop(rope_sin);

        let rt = Self {
            ptr,
            vocab_size: cfg.vocab_size,
        };

        let upload_lin = |l: usize, proj_id: u32, w: &LinearWeight| -> Result<(), String> {
            match w {
                LinearWeight::HTwistDot { mat, .. } => {
                    let scales_f16: Vec<u16> = mat.group_scales.iter().map(|&s| f32_to_f16(s)).collect();
                    let (signs_ptr, has_rht) = match mat.rht_signs.as_ref() {
                        Some(s) if mat.rht_block_size == 64 => (s.as_ptr(), 1u32),
                        Some(_) => {
                            return Err("Metal GPU runtime currently requires RHT block_size == 64".to_string());
                        }
                        None => (std::ptr::null(), 0u32),
                    };
                    let groups_per_block = (256 / (mat.group_chunks * 4)) as u32;
                    unsafe {
                        twindragon_metal_set_linear(
                            rt.ptr,
                            l as u32,
                            proj_id,
                            mat.mat.data.as_ptr(),
                            mat.mat.data.len(),
                            scales_f16.as_ptr(),
                            scales_f16.len(),
                            signs_ptr,
                            has_rht,
                            mat.mat.rows as u32,
                            (mat.mat.chunks * 4) as u32,
                            mat.mat.num_blocks as u32,
                            mat.mat.block_stride as u32,
                            mat.num_groups as u32,
                            groups_per_block,
                            mat.mat.k_bits as u32,
                        );
                    }
                    Ok(())
                }
                _ => {
                    // Auto-convert non-HTwistDot lm_head (e.g. Q4_K / Q6_K / BF16 from twindragon.cpp GGUF)
                    // to canonical TD_H5 so any Twindragon GGUF runs on Metal GPU out of the box!
                    if proj_id == 7 {
                        let bf16_data: Vec<u16> = match w {
                            LinearWeight::Bf16 { data, .. } => data.clone(),
                            LinearWeight::Q4K(q) => q
                                .dequantize()
                                .into_iter()
                                .map(|v| crate::safetensors::f32_to_bf16(v as f32))
                                .collect(),
                            LinearWeight::Q6K(q) => q
                                .dequantize()
                                .into_iter()
                                .map(|v| crate::safetensors::f32_to_bf16(v as f32))
                                .collect(),
                            _ => {
                                return Err("Metal GPU runtime requires HTwistDot weights (use profile h4-dot / h4-dot-a8 / h4-dot-m / moe-h4 / moe-h34)".to_string());
                            }
                        };
                        let bf16_lin = LinearWeight::Bf16 {
                            rows: w.rows(),
                            cols: w.cols(),
                            data: bf16_data,
                        };
                        let threads = std::thread::available_parallelism()
                            .map(|n| n.get().min(8))
                            .unwrap_or(4);
                        let td_head = RuntimeModel::quantize_bf16_htwist_ex(
                            &bf16_lin, 5, true, 63, 128, 0, true, true, threads,
                        );
                        if let LinearWeight::HTwistDot { mat, .. } = &td_head {
                            let scales_f16: Vec<u16> =
                                mat.group_scales.iter().map(|&s| f32_to_f16(s)).collect();
                            let (signs_ptr, has_rht) = match mat.rht_signs.as_ref() {
                                Some(s) if mat.rht_block_size == 64 => (s.as_ptr(), 1u32),
                                _ => (std::ptr::null(), 0u32),
                            };
                            let groups_per_block = (256 / (mat.group_chunks * 4)) as u32;
                            unsafe {
                                twindragon_metal_set_linear(
                                    rt.ptr,
                                    l as u32,
                                    proj_id,
                                    mat.mat.data.as_ptr(),
                                    mat.mat.data.len(),
                                    scales_f16.as_ptr(),
                                    scales_f16.len(),
                                    signs_ptr,
                                    has_rht,
                                    mat.mat.rows as u32,
                                    (mat.mat.chunks * 4) as u32,
                                    mat.mat.num_blocks as u32,
                                    mat.mat.block_stride as u32,
                                    mat.num_groups as u32,
                                    groups_per_block,
                                    mat.mat.k_bits as u32,
                                );
                            }
                            return Ok(());
                        }
                    }
                    Err("Metal GPU runtime requires HTwistDot weights (use profile h4-dot / h4-dot-a8 / h4-dot-m / moe-h4 / moe-h34)".to_string())
                }
            }
        };

        upload_lin(0, 7, &lm_head)?;
        drop(lm_head);

        let upload_expert_bank = |l: usize,
                                  bank_id: u32,
                                  experts: &[ExpertMlp],
                                  per_expert_signs: bool,
                                  pick: fn(&ExpertMlp) -> &LinearWeight|
         -> Result<(u32, u32, Vec<i8>), String> {
            let n_exp = experts.len();
            let first = match pick(&experts[0]) {
                LinearWeight::HTwistDot { mat, .. } => mat,
                _ => {
                    return Err(
                        "Metal GPU MoE runtime requires HTwistDot expert weights (use moe-h4 / moe-h34 / moe-h3 / moe-h3-g32)"
                            .to_string(),
                    );
                }
            };
            let rows = first.mat.rows;
            let cols = first.mat.chunks * 4;
            let num_blocks = first.mat.num_blocks;
            let block_stride = first.mat.block_stride;
            let num_groups = first.num_groups;
            let groups_per_block = (256 / (first.group_chunks * 4)) as u32;
            let k_bits = first.mat.k_bits;
            let data_stride = first.mat.data.len();
            let scale_stride = first.group_scales.len();
            let has_rht = match first.rht_signs.as_ref() {
                Some(_) if first.rht_block_size == 64 => 1u32,
                Some(_) => return Err("Metal GPU MoE runtime requires RHT block_size == 64".to_string()),
                None => 0u32,
            };

            let mut packed_data = Vec::with_capacity(n_exp * data_stride);
            let mut packed_scales = Vec::with_capacity(n_exp * scale_stride);
            let mut packed_signs: Vec<i8> = if has_rht != 0 {
                Vec::with_capacity(if per_expert_signs { n_exp * cols } else { cols })
            } else {
                Vec::new()
            };

            for (e_idx, exp) in experts.iter().enumerate() {
                let mat = match pick(exp) {
                    LinearWeight::HTwistDot { mat, .. } => mat,
                    _ => return Err("Metal GPU MoE runtime requires HTwistDot weights across all experts".to_string()),
                };
                if mat.mat.rows != rows
                    || mat.mat.chunks * 4 != cols
                    || mat.mat.num_blocks != num_blocks
                    || mat.mat.block_stride != block_stride
                    || mat.num_groups != num_groups
                    || mat.mat.k_bits != k_bits
                    || mat.mat.data.len() != data_stride
                    || mat.group_scales.len() != scale_stride
                {
                    return Err(format!(
                        "Layer {l} expert {e_idx} has non-uniform HTwistDot geometry in bank {bank_id}"
                    ));
                }
                if has_rht != 0 {
                    let s = mat.rht_signs.as_ref().ok_or_else(|| {
                        format!("Layer {l} expert {e_idx} missing RHT signs in bank {bank_id}")
                    })?;
                    if mat.rht_block_size != 64 || s.len() != cols {
                        return Err(format!(
                            "Layer {l} expert {e_idx} has incompatible RHT-64 signs in bank {bank_id}"
                        ));
                    }
                    if per_expert_signs {
                        packed_signs.extend_from_slice(s);
                    } else if e_idx == 0 {
                        packed_signs.extend_from_slice(s);
                    } else if s.as_slice() != packed_signs.as_slice() {
                        return Err(format!(
                            "Layer {l} expert {e_idx} gate/up RHT signs must be shared across experts for Metal GPU MoE"
                        ));
                    }
                } else if mat.rht_signs.is_some() {
                    return Err(format!(
                        "Layer {l} expert {e_idx} has unexpected RHT signs in bank {bank_id}"
                    ));
                }
                packed_data.extend_from_slice(&mat.mat.data);
                packed_scales.extend(mat.group_scales.iter().map(|&s| f32_to_f16(s)));
            }

            unsafe {
                twindragon_metal_set_moe_experts(
                    rt.ptr,
                    l as u32,
                    bank_id,
                    packed_data.as_ptr(),
                    packed_data.len(),
                    packed_scales.as_ptr(),
                    packed_scales.len(),
                    if has_rht != 0 { packed_signs.as_ptr() } else { std::ptr::null() },
                    packed_signs.len(),
                    has_rht,
                    rows as u32,
                    cols as u32,
                    num_blocks as u32,
                    block_stride as u32,
                    num_groups as u32,
                    groups_per_block,
                    k_bits as u32,
                    data_stride as u32,
                    scale_stride as u32,
                );
            }
            Ok((groups_per_block, has_rht, packed_signs))
        };

        let mut body_bytes = 0usize;
        let mut body_weights = 0usize;
        let mut l = 0usize;
        let mut first = layer0;
        loop {
            let layer = if let Some(l0) = first.take() {
                l0
            } else if let Some(nxt) = next_layer()? {
                nxt
            } else {
                break;
            };
            if l >= cfg.num_hidden_layers {
                return Err(format!("stream yielded more than {} layers", cfg.num_hidden_layers));
            }
            body_bytes += layer.body_bytes();
            body_weights += layer.body_weights();
            let (qn_ptr, qn_len) = match layer.q_norm.as_ref() {
                Some(v) => (v.as_ptr(), v.len() as u32),
                None => (std::ptr::null(), 0u32),
            };
            let (kn_ptr, kn_len) = match layer.k_norm.as_ref() {
                Some(v) => (v.as_ptr(), v.len() as u32),
                None => (std::ptr::null(), 0u32),
            };
            unsafe {
                twindragon_metal_set_layer_norms(
                    rt.ptr,
                    l as u32,
                    layer.input_norm.as_ptr(),
                    layer.post_attn_norm.as_ptr(),
                    qn_ptr,
                    qn_len,
                    kn_ptr,
                    kn_len,
                );
                if layer.q_bias.is_some() || layer.k_bias.is_some() || layer.v_bias.is_some() {
                    let (qb_p, qb_l) = layer.q_bias.as_ref().map(|v| (v.as_ptr(), v.len() as u32)).unwrap_or((std::ptr::null(), 0));
                    let (kb_p, kb_l) = layer.k_bias.as_ref().map(|v| (v.as_ptr(), v.len() as u32)).unwrap_or((std::ptr::null(), 0));
                    let (vb_p, vb_l) = layer.v_bias.as_ref().map(|v| (v.as_ptr(), v.len() as u32)).unwrap_or((std::ptr::null(), 0));
                    twindragon_metal_set_qkv_bias(rt.ptr, l as u32, qb_p, qb_l, kb_p, kb_l, vb_p, vb_l);
                }
            }
            upload_lin(l, 0, &layer.q_proj)?;
            upload_lin(l, 1, &layer.k_proj)?;
            upload_lin(l, 2, &layer.v_proj)?;
            upload_lin(l, 3, &layer.o_proj)?;
            match &layer.mlp {
                LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                    upload_lin(l, 4, gate_proj)?;
                    upload_lin(l, 5, up_proj)?;
                    upload_lin(l, 6, down_proj)?;
                }
                LayerMlp::Moe(moe) => {
                    if moe.experts.is_empty() || moe.num_experts > 256 || moe.top_k == 0 || moe.top_k > 32 {
                        return Err(format!(
                            "Metal GPU MoE requires 1..=256 experts and 1..=32 top_k (got num_experts={}, top_k={})",
                            moe.num_experts, moe.top_k
                        ));
                    }
                    let moe_inter = moe.experts[0].gate_proj.rows();
                    let sh_gate_ptr = moe
                        .shared_expert_gate
                        .as_ref()
                        .map(|v| v.as_ptr())
                        .unwrap_or(std::ptr::null());
                    unsafe {
                        twindragon_metal_set_moe_router(
                            rt.ptr,
                            l as u32,
                            moe.router_gate.as_ptr(),
                            moe.num_experts as u32,
                            moe.top_k as u32,
                            moe_inter as u32,
                            if moe.norm_topk_prob { 1u32 } else { 0u32 },
                            sh_gate_ptr,
                        );
                    }
                    let (g_gpb, g_rht, g_signs) =
                        upload_expert_bank(l, 0, &moe.experts, false, |e| &e.gate_proj)?;
                    let (u_gpb, u_rht, u_signs) =
                        upload_expert_bank(l, 1, &moe.experts, false, |e| &e.up_proj)?;
                    if g_gpb != u_gpb || g_rht != u_rht || g_signs != u_signs {
                        return Err(format!(
                            "Layer {l} MoE gate_proj and up_proj must share input quantization & RHT signs"
                        ));
                    }
                    upload_expert_bank(l, 2, &moe.experts, true, |e| &e.down_proj)?;

                    if let Some(sh) = moe.shared_expert.as_ref() {
                        upload_lin(l, 8, &sh.gate_proj)?;
                        upload_lin(l, 9, &sh.up_proj)?;
                        upload_lin(l, 10, &sh.down_proj)?;
                    }
                }
            }
            drop(layer);
            l += 1;
        }
        if l != cfg.num_hidden_layers {
            return Err(format!(
                "stream yielded {l} layers, expected {}",
                cfg.num_hidden_layers
            ));
        }

        Ok((rt, body_bytes, body_weights))
    }

    #[cfg(not(target_os = "macos"))]
    pub fn from_stream<F>(
        _header: crate::engine::ModelStreamHeader,
        _next_layer: F,
    ) -> Result<(Self, usize, usize), String>
    where
        F: FnMut() -> Result<Option<crate::engine::TransformerLayer>, String>,
    {
        Err("Metal GPU runtime is only available on macOS Apple Silicon".to_string())
    }

    /// Upload an owned `RuntimeModel` to Apple Silicon Metal GPU layer-by-layer, dropping each
    /// CPU layer immediately after upload so peak Unified RAM stays ~1× model size (not 2×!).
    #[cfg(target_os = "macos")]
    pub fn from_model_owned(model: RuntimeModel) -> Result<Self, String> {
        let RuntimeModel {
            cfg,
            embed_bf16,
            lm_head,
            final_norm,
            layers,
            rope_cos,
            rope_sin,
            max_seq,
            ..
        } = model;
        let mut max_inter_hint = cfg.intermediate_size.max(cfg.expert_inter());
        for layer in &layers {
            if let LayerMlp::Moe(moe) = &layer.mlp {
                if let Some(sh) = moe.shared_expert.as_ref() {
                    max_inter_hint = max_inter_hint.max(sh.gate_proj.rows());
                }
            }
        }
        let header = crate::engine::ModelStreamHeader {
            cfg,
            embed_bf16,
            lm_head,
            final_norm,
            rope_cos,
            rope_sin,
            max_seq,
            max_inter_hint,
            tokenizer: None,
            chat_template: None,
        };
        let mut iter = layers.into_iter();
        let (rt, _, _) = Self::from_stream(header, || Ok(iter.next()))?;
        Ok(rt)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn from_model_owned(_model: RuntimeModel) -> Result<Self, String> {
        Err("Metal GPU runtime is only available on macOS Apple Silicon".to_string())
    }

    /// Execute one full Transformer token pass on Apple Silicon Metal GPU in a single command buffer.
    /// Returns `(gpu_kernel_ms, wall_secs)`.
    #[cfg(target_os = "macos")]
    pub fn step_token(
        &self,
        token_id: u32,
        pos: usize,
        compute_logits: bool,
        logits: &mut [f32],
    ) -> (f64, f64) {
        let t0 = Instant::now();
        let mut gpu_ms = 0.0f64;
        unsafe {
            twindragon_metal_step(
                self.ptr,
                token_id,
                pos as u32,
                if compute_logits { 1 } else { 0 },
                if compute_logits { logits.as_mut_ptr() } else { std::ptr::null_mut() },
                &mut gpu_ms,
            );
        }
        (gpu_ms, t0.elapsed().as_secs_f64())
    }

    /// Execute one full Transformer token pass + on-GPU greedy argmax in a single command buffer.
    /// Eliminates the 608 KB logits memcpy and CPU 151k-element scan every token!
    /// Returns `(next_token_id, gpu_kernel_ms, wall_secs)`.
    #[cfg(target_os = "macos")]
    pub fn step_token_greedy(&self, token_id: u32, pos: usize) -> (u32, f64, f64) {
        let t0 = Instant::now();
        let mut gpu_ms = 0.0f64;
        let next_tok = unsafe {
            twindragon_metal_step_greedy(self.ptr, token_id, pos as u32, &mut gpu_ms)
        };
        (next_tok, gpu_ms, t0.elapsed().as_secs_f64())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn step_token_greedy(&self, _token_id: u32, _pos: usize) -> (u32, f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    /// Execute `n_steps` chained greedy decode steps pipelined on GPU with zero per-token
    /// CPU synchronization. Returns `(generated_tokens, total_gpu_ms, wall_secs)`.
    #[cfg(target_os = "macos")]
    pub fn step_greedy_batch(
        &self,
        first_token: u32,
        start_pos: usize,
        n_steps: usize,
    ) -> (Vec<u32>, f64, f64) {
        let t0 = Instant::now();
        let mut out = vec![0u32; n_steps];
        let mut gpu_ms = 0.0f64;
        if n_steps > 0 {
            unsafe {
                twindragon_metal_step_greedy_n(
                    self.ptr,
                    first_token,
                    start_pos as u32,
                    n_steps as u32,
                    out.as_mut_ptr(),
                    &mut gpu_ms,
                );
            }
        }
        (out, gpu_ms, t0.elapsed().as_secs_f64())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn step_greedy_batch(
        &self,
        _first_token: u32,
        _start_pos: usize,
        _n_steps: usize,
    ) -> (Vec<u32>, f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    #[cfg(target_os = "macos")]
    pub fn prefill(&self, tokens: &[u32], start_pos: usize, logits: &mut [f32]) -> (f64, f64) {
        let t0 = Instant::now();
        let mut gpu_ms = 0.0f64;
        unsafe {
            twindragon_metal_prefill(
                self.ptr,
                tokens.as_ptr(),
                tokens.len() as u32,
                start_pos as u32,
                logits.as_mut_ptr(),
                &mut gpu_ms,
            );
        }
        (gpu_ms, t0.elapsed().as_secs_f64())
    }

    /// Batched GPU prefill + on-GPU greedy argmax on the last prompt token.
    /// Returns `(next_token_id, gpu_kernel_ms, wall_secs)`.
    #[cfg(target_os = "macos")]
    pub fn set_act_qmax(&self, qmax: f32) {
        unsafe {
            twindragon_metal_set_act_qmax(self.ptr, qmax);
        }
    }

    #[cfg(target_os = "macos")]
    pub fn set_det_mode(&self, mode: u32) {
        unsafe {
            twindragon_metal_set_det_mode(self.ptr, mode);
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn set_act_qmax(&self, _qmax: f32) {}

    #[cfg(not(target_os = "macos"))]
    pub fn set_det_mode(&self, _mode: u32) {}

    #[cfg(target_os = "macos")]
    pub fn kv_capacity(&self) -> usize {
        unsafe { twindragon_metal_kv_cap(self.ptr) as usize }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn kv_capacity(&self) -> usize {
        0
    }

    /// Select Metal GPU KV cache precision mode (default: `MetalKvMode::F16`, strictly lossless).
    /// Opt-in `MetalKvMode::RhtI8` / `MetalKvMode::RhtQ4` require `head_dim == 128` (otherwise falls back to `F16`).
    #[cfg(target_os = "macos")]
    pub fn set_kv_mode(&self, mode: MetalKvMode) -> MetalKvMode {
        let actual = unsafe { twindragon_metal_set_kv_mode(self.ptr, mode as u32) };
        match actual {
            1 => MetalKvMode::RhtI8,
            2 => MetalKvMode::RhtQ4,
            _ => MetalKvMode::F16,
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn set_kv_mode(&self, _mode: MetalKvMode) -> MetalKvMode {
        MetalKvMode::F16
    }

    #[cfg(target_os = "macos")]
    pub fn kv_mode(&self) -> MetalKvMode {
        match unsafe { twindragon_metal_kv_mode(self.ptr) } {
            1 => MetalKvMode::RhtI8,
            2 => MetalKvMode::RhtQ4,
            _ => MetalKvMode::F16,
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn kv_mode(&self) -> MetalKvMode {
        MetalKvMode::F16
    }

    /// Opt-in dynamic Top-P / adaptive Top-K MoE routing (default: `top_p = 1.0`, exact static `top_k`).
    /// Also supports an optional `top_k_override` (`0` = use model's native `top_k`).
    #[cfg(target_os = "macos")]
    pub fn set_moe_routing(&self, top_p: f32, min_k: usize, top_k_override: usize) {
        unsafe {
            twindragon_metal_set_moe_routing(self.ptr, top_p, min_k as u32, top_k_override as u32);
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn set_moe_routing(&self, _top_p: f32, _min_k: usize, _top_k_override: usize) {}

    /// Configure opt-in MoE-Spec unique-expert verification cap (`0` = lossless unlimited)
    /// and expert-deduplicated batched GEMM minimum batch size (default `2`).
    #[cfg(target_os = "macos")]
    pub fn set_moe_spec_config(&self, expert_budget: usize, matmat_min_batch: usize) {
        unsafe {
            twindragon_metal_set_moe_spec_config(
                self.ptr,
                expert_budget as u32,
                matmat_min_batch as u32,
            );
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn set_moe_spec_config(&self, _expert_budget: usize, _matmat_min_batch: usize) {}

    /// Parallel speculative verify pass: runs `tokens` (len 1..=16) at `start_pos` in ONE
    /// expert-deduplicated GPU command buffer, overwriting KV[start_pos .. start_pos + len] with
    /// exact K/V and returning `(verified_argmax_tokens, gpu_ms, wall_secs)`.
    #[cfg(target_os = "macos")]
    pub fn verify_greedy_batch(&self, tokens: &[u32], start_pos: usize) -> (Vec<u32>, f64, f64) {
        let t0 = Instant::now();
        let n = tokens.len().min(16);
        let mut out = vec![0u32; n];
        let mut gpu_ms = 0.0f64;
        if n > 0 {
            unsafe {
                twindragon_metal_verify_greedy(
                    self.ptr,
                    tokens.as_ptr(),
                    n as u32,
                    start_pos as u32,
                    out.as_mut_ptr(),
                    &mut gpu_ms,
                );
            }
        }
        (out, gpu_ms, t0.elapsed().as_secs_f64())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn verify_greedy_batch(&self, _tokens: &[u32], _start_pos: usize) -> (Vec<u32>, f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    /// Execute one lossless speculative decoding round on GPU!
    /// - If `ngram_draft` is non-empty, uses those zero-cost prompt-lookup draft tokens.
    /// - Otherwise, if `self_draft_k > 0`, drafts `draft_len` tokens with `top_k_override = self_draft_k`
    ///   (same weights, zero extra RAM!) and verifies `[cur_tok, draft...]` at exact full `top_k`!
    /// Returns `(accepted_new_tokens, total_gpu_ms, wall_secs, draft_accepted_count)`.
    /// Note: `accepted_new_tokens` always has length `1..=draft_len + 1` and is guaranteed 100%
    /// bit-identical to greedy full-`top_k` autoregressive decode (when `expert_budget == 0`)!
    #[cfg(target_os = "macos")]
    pub fn step_speculative_greedy(
        &self,
        cur_tok: u32,
        pos: usize,
        draft_len: usize,
        self_draft_k: usize,
        ngram_draft: &[u32],
        restore_top_p: f32,
        restore_min_k: usize,
    ) -> (Vec<u32>, f64, f64, usize) {
        let t0 = Instant::now();
        let mut gpu_ms = 0.0f64;
        let draft: Vec<u32> = if !ngram_draft.is_empty() {
            ngram_draft[..ngram_draft.len().min(draft_len).min(15)].to_vec()
        } else if self_draft_k > 0 && draft_len > 0 {
            let d = draft_len.min(15);
            self.set_moe_routing(1.0, 0, self_draft_k);
            let (draft_toks, gms_d, _) = self.step_greedy_batch(cur_tok, pos, d);
            self.set_moe_routing(restore_top_p, restore_min_k, 0);
            gpu_ms += gms_d;
            draft_toks
        } else {
            let (nxt, gms, ws) = self.step_token_greedy(cur_tok, pos);
            return (vec![nxt], gms, ws, 0);
        };

        let mut verify_in = Vec::with_capacity(1 + draft.len());
        verify_in.push(cur_tok);
        verify_in.extend_from_slice(&draft);
        let (verified, gms_v, _) = self.verify_greedy_batch(&verify_in, pos);
        gpu_ms += gms_v;

        let mut accepted = Vec::with_capacity(verify_in.len());
        let mut hits = 0usize;
        for (j, &d_tok) in draft.iter().enumerate() {
            let v_tok = verified[j];
            accepted.push(v_tok);
            if v_tok == d_tok {
                hits += 1;
            } else {
                return (accepted, gpu_ms, t0.elapsed().as_secs_f64(), hits);
            }
        }
        // All draft tokens matched! Bonus token `verified[draft.len()]` is also exact!
        accepted.push(verified[draft.len()]);
        (accepted, gpu_ms, t0.elapsed().as_secs_f64(), hits)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn step_speculative_greedy(
        &self,
        _cur_tok: u32,
        _pos: usize,
        _draft_len: usize,
        _self_draft_k: usize,
        _ngram_draft: &[u32],
        _restore_top_p: f32,
        _restore_min_k: usize,
    ) -> (Vec<u32>, f64, f64, usize) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    #[cfg(target_os = "macos")]
    pub fn set_shared_prefix(&self, prefix_len: usize) {
        unsafe {
            twindragon_metal_set_shared_prefix(self.ptr, prefix_len as u32);
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn set_shared_prefix(&self, _prefix_len: usize) {}

    #[cfg(target_os = "macos")]
    pub fn prefill_slot_greedy(
        &self,
        slot: usize,
        slot_stride: usize,
        tokens: &[u32],
        start_pos: usize,
    ) -> (u32, f64, f64) {
        let t0 = Instant::now();
        let mut gpu_ms = 0.0f64;
        let next_tok = unsafe {
            twindragon_metal_prefill_slot_greedy(
                self.ptr,
                slot as u32,
                slot_stride as u32,
                tokens.as_ptr(),
                tokens.len() as u32,
                start_pos as u32,
                &mut gpu_ms,
            )
        };
        (next_tok, gpu_ms, t0.elapsed().as_secs_f64())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn prefill_slot_greedy(
        &self,
        _slot: usize,
        _slot_stride: usize,
        _tokens: &[u32],
        _start_pos: usize,
    ) -> (u32, f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    #[cfg(target_os = "macos")]
    pub fn step_batch_greedy(
        &self,
        slot_stride: usize,
        slots: &[u32],
        tokens: &[u32],
        positions: &[u32],
    ) -> (Vec<u32>, f64, f64) {
        assert_eq!(slots.len(), tokens.len());
        assert_eq!(slots.len(), positions.len());
        let t0 = Instant::now();
        let mut out = vec![0u32; tokens.len()];
        let mut gpu_ms = 0.0f64;
        if !tokens.is_empty() {
            unsafe {
                twindragon_metal_step_batch_greedy(
                    self.ptr,
                    tokens.len() as u32,
                    slot_stride as u32,
                    slots.as_ptr(),
                    tokens.as_ptr(),
                    positions.as_ptr(),
                    out.as_mut_ptr(),
                    &mut gpu_ms,
                );
            }
        }
        (out, gpu_ms, t0.elapsed().as_secs_f64())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn step_batch_greedy(
        &self,
        _slot_stride: usize,
        _slots: &[u32],
        _tokens: &[u32],
        _positions: &[u32],
    ) -> (Vec<u32>, f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    #[cfg(target_os = "macos")]
    pub fn prefill_greedy(&self, tokens: &[u32], start_pos: usize) -> (u32, f64, f64) {
        let t0 = Instant::now();
        let mut gpu_ms = 0.0f64;
        let next_tok = unsafe {
            twindragon_metal_prefill_greedy(
                self.ptr,
                tokens.as_ptr(),
                tokens.len() as u32,
                start_pos as u32,
                &mut gpu_ms,
            )
        };
        (next_tok, gpu_ms, t0.elapsed().as_secs_f64())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn prefill_greedy(&self, _tokens: &[u32], _start_pos: usize) -> (u32, f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    #[cfg(target_os = "macos")]
    pub fn eval_probe_chunk(
        &self,
        tokens: &[u32],
        score_start: usize,
        targets: &[u32],
        topk: usize,
        ref_topk_ids: &[u32],
    ) -> (Vec<u32>, Vec<f64>, Vec<f32>, Vec<f32>, f64) {
        let n_scored = targets.len();
        let mut out_argmax = vec![0u32; n_scored];
        let mut out_lse = vec![0.0f64; n_scored];
        let mut out_tgt = vec![0.0f32; n_scored];
        let mut out_topk = vec![0.0f32; n_scored * topk];
        let mut gpu_ms = 0.0f64;
        if n_scored > 0 && !tokens.is_empty() {
            unsafe {
                twindragon_metal_eval_probe_chunk(
                    self.ptr,
                    tokens.as_ptr(),
                    tokens.len() as u32,
                    score_start as u32,
                    targets.as_ptr(),
                    n_scored as u32,
                    topk as u32,
                    if topk > 0 { ref_topk_ids.as_ptr() } else { std::ptr::null() },
                    out_argmax.as_mut_ptr(),
                    out_lse.as_mut_ptr(),
                    out_tgt.as_mut_ptr(),
                    if topk > 0 { out_topk.as_mut_ptr() } else { std::ptr::null_mut() },
                    &mut gpu_ms,
                );
            }
        }
        (out_argmax, out_lse, out_tgt, out_topk, gpu_ms)
    }

    #[cfg(not(target_os = "macos"))]
    pub fn eval_probe_chunk(
        &self,
        _tokens: &[u32],
        _score_start: usize,
        _targets: &[u32],
        _topk: usize,
        _ref_topk_ids: &[u32],
    ) -> (Vec<u32>, Vec<f64>, Vec<f32>, Vec<f32>, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    #[cfg(not(target_os = "macos"))]
    pub fn prefill(&self, _tokens: &[u32], _start_pos: usize, _logits: &mut [f32]) -> (f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    #[cfg(not(target_os = "macos"))]
    pub fn step_token(
        &self,
        _token_id: u32,
        _pos: usize,
        _compute_logits: bool,
        _logits: &mut [f32],
    ) -> (f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    #[cfg(target_os = "macos")]
    pub fn export_kv_f16(
        &self,
        layer: usize,
        start_pos: usize,
        count: usize,
        out_k_f16: &mut [u16],
        out_v_f16: &mut [u16],
    ) -> Result<(), String> {
        let rc = unsafe {
            twindragon_metal_export_kv_f16(
                self.ptr,
                layer as u32,
                start_pos as u32,
                count as u32,
                out_k_f16.as_mut_ptr(),
                out_v_f16.as_mut_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("twindragon_metal_export_kv_f16 failed (rc={rc}, layer={layer}, start={start_pos}, count={count})"))
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn export_kv_f16(
        &self,
        _layer: usize,
        _start_pos: usize,
        _count: usize,
        _out_k_f16: &mut [u16],
        _out_v_f16: &mut [u16],
    ) -> Result<(), String> {
        Err("Metal GPU unavailable on non-macOS".to_string())
    }

    #[cfg(target_os = "macos")]
    pub fn import_kv_f16(
        &self,
        layer: usize,
        start_pos: usize,
        count: usize,
        in_k_f16: &[u16],
        in_v_f16: &[u16],
    ) -> Result<(), String> {
        let rc = unsafe {
            twindragon_metal_import_kv_f16(
                self.ptr,
                layer as u32,
                start_pos as u32,
                count as u32,
                in_k_f16.as_ptr(),
                in_v_f16.as_ptr(),
            )
        };
        if rc == 0 {
            Ok(())
        } else {
            Err(format!("twindragon_metal_import_kv_f16 failed (rc={rc}, layer={layer}, start={start_pos}, count={count})"))
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn import_kv_f16(
        &self,
        _layer: usize,
        _start_pos: usize,
        _count: usize,
        _in_k_f16: &[u16],
        _in_v_f16: &[u16],
    ) -> Result<(), String> {
        Err("Metal GPU unavailable on non-macOS".to_string())
    }

    #[cfg(target_os = "macos")]
    pub fn step_hidden(&self, pos: usize, kv_offset: usize, hidden: &mut [f32]) -> (f64, f64) {
        let t0 = Instant::now();
        let mut gpu_ms = 0.0f64;
        unsafe {
            twindragon_metal_step_hidden(
                self.ptr,
                pos as u32,
                kv_offset as u32,
                hidden.as_mut_ptr(),
                &mut gpu_ms,
            );
        }
        (gpu_ms, t0.elapsed().as_secs_f64())
    }

    #[cfg(not(target_os = "macos"))]
    pub fn step_hidden(&self, _pos: usize, _kv_offset: usize, _hidden: &mut [f32]) -> (f64, f64) {
        unreachable!("Metal GPU unavailable on non-macOS")
    }

    pub fn dump_anchor_states(
        &self,
        _tokens: &[u32],
        _hook_layer: usize,
        _pool_tok_idx: usize,
        _out_h_mid_norm: &mut [f32],
        _out_h_final_norm: &mut [f32],
    ) -> Result<(f32, f64), String> {
        Err("dump_anchor_states is currently supported on CPU and CUDA GPU".to_string())
    }

    pub fn prefill_to_layer(
        &self,
        _tokens: &[u32],
        _start_pos: usize,
        _hook_layer: usize,
        _out_last_h_resid: &mut [f32],
        _out_last_h_norm: &mut [f32],
    ) -> Result<(usize, f64), String> {
        Err("intermediate-layer access is currently supported on CPU and CUDA GPU".to_string())
    }

    pub fn prefill_from_layer(
        &self,
        _last_chunk_len: usize,
        _last_chunk_start_pos: usize,
        _hook_layer: usize,
        _in_last_h_resid: Option<&[f32]>,
        _out_h_final_norm: &mut [f32],
        _out_logits: Option<&mut [f32]>,
    ) -> Result<f64, String> {
        Err("intermediate-layer access is currently supported on CPU and CUDA GPU".to_string())
    }

    pub fn step_token_with_hfinal(
        &self,
        _token_id: u32,
        _pos: usize,
        _out_h_final_norm: &mut [f32],
        _out_logits: Option<&mut [f32]>,
    ) -> Result<(f64, f64), String> {
        Err("intermediate-layer access is currently supported on CPU and CUDA GPU".to_string())
    }

    pub fn step_token_to_layer(
        &self,
        _token_id: u32,
        _pos: usize,
        _hook_layer: usize,
        _out_h_mid_resid: &mut [f32],
        _out_h_mid_norm: &mut [f32],
    ) -> Result<f64, String> {
        Err("Metal split mid-layer decode unsupported".to_string())
    }

    pub fn step_token_from_layer(
        &self,
        _pos: usize,
        _hook_layer: usize,
        _in_h_mid_resid: Option<&[f32]>,
        _out_h_final_norm: &mut [f32],
        _out_logits: Option<&mut [f32]>,
    ) -> Result<f64, String> {
        Err("Metal split mid-layer decode unsupported".to_string())
    }

}

#[cfg(target_os = "macos")]
impl Drop for MetalRuntime {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                twindragon_metal_destroy(self.ptr);
            }
        }
    }
}

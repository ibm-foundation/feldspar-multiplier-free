// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Native Twindragon `.tdgn` (and legacy `.fspr`) Binary Checkpoint Format (Zero-Repack Fast Save & Load).
//!
//! Stores exact packed weight buffers (`HTwistGroupedDotMatrix`, `HTwistGroupedMatrix`, `Bf16`)
//! plus `ModelConfig`, norms, and embeddings so quantized models load in milliseconds without
//! re-quantizing from BF16 safetensors!

use crate::engine::{
    build_rope_tables_scaled, ExpertMlp, LayerMlp, LinearWeight, ModelConfig, MoeBlock,
    QuantProfile, RopeScaling, RuntimeModel, TransformerLayer,
};
use crate::safetensors::SafetensorsReader;
use twindragon_kernels::q4k_baseline::{f16_to_f32, f32_to_f16};
use twindragon_kernels::{
    HTwistBlockedMatrix, HTwistDotMatrix, HTwistGroupedDotMatrix, HTwistGroupedMatrix,
};
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;

const TDGN_MAGIC_V3: &[u8; 8] = b"TDGN0003";
const TDGN_MAGIC_V4: &[u8; 8] = b"TDGN0004";
const TDGN_MAGIC_V5: &[u8; 8] = b"TDGN0005";
// Legacy `.fspr` magic bytes retained for full backward-compatible reading of existing checkpoints.
const FSPR_MAGIC_V1: &[u8; 8] = b"FSPR0001";
const FSPR_MAGIC_V2: &[u8; 8] = b"FSPR0002";
const FSPR_MAGIC_V3: &[u8; 8] = b"FSPR0003";
const FSPR_MAGIC_V4: &[u8; 8] = b"FSPR0004";
const FSPR_MAGIC_V5: &[u8; 8] = b"FSPR0005";

const TAG_MLP_DENSE: u8 = 0;
const TAG_MLP_MOE: u8 = 1;

const TAG_BF16: u8 = 0;
const TAG_HTWIST_0MUL: u8 = 1;
const TAG_HTWIST_DOT: u8 = 2;

fn write_u8(w: &mut impl Write, v: u8) -> Result<(), String> {
    w.write_all(&[v]).map_err(|e| e.to_string())
}
fn write_u32(w: &mut impl Write, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_i32(w: &mut impl Write, v: i32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_u64(w: &mut impl Write, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_f32(w: &mut impl Write, v: f32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn write_f64(w: &mut impl Write, v: f64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}

fn read_u8(r: &mut impl Read) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn read_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn read_i32(r: &mut impl Read) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i32::from_le_bytes(b))
}
fn read_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn read_f32(r: &mut impl Read) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}
fn read_f64(r: &mut impl Read) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f64::from_le_bytes(b))
}

fn write_u16_slice(w: &mut impl Write, s: &[u16]) -> Result<(), String> {
    write_u64(w, s.len() as u64)?;
    for &v in s {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn read_u16_vec(r: &mut impl Read) -> Result<Vec<u16>, String> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len * 2];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(2) {
        out.push(u16::from_le_bytes([ch[0], ch[1]]));
    }
    Ok(out)
}

fn write_f16_scales(w: &mut impl Write, s: &[f32]) -> Result<(), String> {
    write_u64(w, s.len() as u64)?;
    let mut buf = Vec::with_capacity(s.len() * 2);
    for &v in s {
        buf.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    w.write_all(&buf).map_err(|e| e.to_string())
}

fn read_f16_scales(r: &mut impl Read) -> Result<Vec<f32>, String> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len * 2];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(2) {
        out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
    }
    Ok(out)
}

fn write_f32_slice(w: &mut impl Write, s: &[f32]) -> Result<(), String> {
    write_u64(w, s.len() as u64)?;
    for &v in s {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn read_f32_vec(r: &mut impl Read) -> Result<Vec<f32>, String> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(4) {
        out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn write_u32_slice(w: &mut impl Write, s: &[u32]) -> Result<(), String> {
    write_u64(w, s.len() as u64)?;
    for &v in s {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    Ok(())
}

fn read_u32_vec(r: &mut impl Read) -> Result<Vec<u32>, String> {
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len * 4];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    let mut out = Vec::with_capacity(len);
    for ch in raw.chunks_exact(4) {
        out.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }
    Ok(out)
}

fn write_opt_i8_slice(w: &mut impl Write, opt: &Option<Vec<i8>>) -> Result<(), String> {
    match opt {
        None => write_u8(w, 0),
        Some(v) => {
            write_u8(w, 1)?;
            write_u64(w, v.len() as u64)?;
            let bytes: Vec<u8> = v.iter().map(|&x| x as u8).collect();
            w.write_all(&bytes).map_err(|e| e.to_string())
        }
    }
}

fn read_opt_i8_vec(r: &mut impl Read) -> Result<Option<Vec<i8>>, String> {
    if read_u8(r)? == 0 {
        return Ok(None);
    }
    let len = read_u64(r)? as usize;
    let mut raw = vec![0u8; len];
    r.read_exact(&mut raw).map_err(|e| e.to_string())?;
    Ok(Some(raw.into_iter().map(|b| b as i8).collect()))
}

fn write_linear(w: &mut impl Write, lin: &LinearWeight) -> Result<(), String> {
    match lin {
        LinearWeight::Bf16 { rows, cols, data } => {
            write_u8(w, TAG_BF16)?;
            write_u32(w, *rows as u32)?;
            write_u32(w, *cols as u32)?;
            write_u16_slice(w, data)
        }
        LinearWeight::HTwist0Mul { mat, qmax } => {
            write_u8(w, TAG_HTWIST_0MUL)?;
            write_i32(w, *qmax)?;
            write_u32(w, mat.mat.rows as u32)?;
            write_u32(w, mat.mat.padded_rows as u32)?;
            write_u32(w, mat.mat.chunks as u32)?;
            write_u8(w, mat.mat.k_bits)?;
            write_u32(w, mat.group_chunks as u32)?;
            write_u32(w, mat.num_groups as u32)?;
            write_u64(w, mat.packed_bytes as u64)?;
            write_u32(w, mat.rht_block_size as u32)?;
            write_u64(w, mat.mat.nibs.len() as u64)?;
            w.write_all(&mat.mat.nibs).map_err(|e| e.to_string())?;
            write_u32_slice(w, &mat.mat.twists)?;
            write_f16_scales(w, &mat.group_scales)?;
            write_opt_i8_slice(w, &mat.rht_signs)
        }
        LinearWeight::HTwistDot { mat, qmax } => {
            write_u8(w, TAG_HTWIST_DOT)?;
            write_i32(w, *qmax)?;
            write_u32(w, mat.mat.rows as u32)?;
            write_u32(w, mat.mat.chunks as u32)?;
            write_u32(w, mat.mat.num_blocks as u32)?;
            write_u8(w, mat.mat.k_bits)?;
            write_u32(w, mat.mat.qs_bytes_per_block as u32)?;
            write_u32(w, mat.mat.block_stride as u32)?;
            write_u32(w, mat.group_chunks as u32)?;
            write_u32(w, mat.num_groups as u32)?;
            write_u64(w, mat.packed_bytes as u64)?;
            write_u32(w, mat.rht_block_size as u32)?;
            if mat.r4_interleaved {
                let (rm_data, rm_scales) = mat.to_row_major_buffers();
                write_u64(w, rm_data.len() as u64)?;
                w.write_all(&rm_data).map_err(|e| e.to_string())?;
                write_f16_scales(w, &rm_scales)?;
            } else {
                write_u64(w, mat.mat.data.len() as u64)?;
                w.write_all(&mat.mat.data).map_err(|e| e.to_string())?;
                write_f16_scales(w, &mat.group_scales)?;
            }
            write_opt_i8_slice(w, &mat.rht_signs)
        }
        LinearWeight::Q4K(_) | LinearWeight::Q6K(_) | LinearWeight::HTwistNestedSoa { .. } => {
            Err("FSPR checkpoint format supports Bf16, HTwist0Mul, and HTwistDot weights".to_string())
        }
    }
}

fn read_linear(r: &mut impl Read, f16_scales: bool) -> Result<LinearWeight, String> {
    match read_u8(r)? {
        TAG_BF16 => {
            let rows = read_u32(r)? as usize;
            let cols = read_u32(r)? as usize;
            let data = read_u16_vec(r)?;
            Ok(LinearWeight::Bf16 { rows, cols, data })
        }
        TAG_HTWIST_0MUL => {
            let qmax = read_i32(r)?;
            let rows = read_u32(r)? as usize;
            let padded_rows = read_u32(r)? as usize;
            let chunks = read_u32(r)? as usize;
            let k_bits = read_u8(r)?;
            let group_chunks = read_u32(r)? as usize;
            let num_groups = read_u32(r)? as usize;
            let packed_bytes = read_u64(r)? as usize;
            let rht_block_size = read_u32(r)? as usize;
            let nib_len = read_u64(r)? as usize;
            let mut nibs = vec![0u8; nib_len];
            r.read_exact(&mut nibs).map_err(|e| e.to_string())?;
            let twists = read_u32_vec(r)?;
            let group_scales = if f16_scales { read_f16_scales(r)? } else { read_f32_vec(r)? };
            let rht_signs = read_opt_i8_vec(r)?;
            Ok(LinearWeight::HTwist0Mul {
                mat: HTwistGroupedMatrix {
                    mat: HTwistBlockedMatrix {
                        rows,
                        padded_rows,
                        chunks,
                        k_bits,
                        nibs,
                        twists,
                    },
                    group_chunks,
                    num_groups,
                    group_scales,
                    packed_bytes,
                    rht_signs,
                    rht_block_size,
                },
                qmax,
            })
        }
        TAG_HTWIST_DOT => {
            let qmax = read_i32(r)?;
            let rows = read_u32(r)? as usize;
            let chunks = read_u32(r)? as usize;
            let num_blocks = read_u32(r)? as usize;
            let k_bits = read_u8(r)?;
            let qs_bytes_per_block = read_u32(r)? as usize;
            let block_stride = read_u32(r)? as usize;
            let group_chunks = read_u32(r)? as usize;
            let num_groups = read_u32(r)? as usize;
            let packed_bytes = read_u64(r)? as usize;
            let rht_block_size = read_u32(r)? as usize;
            let data_len = read_u64(r)? as usize;
            let mut data = vec![0u8; data_len];
            r.read_exact(&mut data).map_err(|e| e.to_string())?;
            let group_scales = if f16_scales { read_f16_scales(r)? } else { read_f32_vec(r)? };
            let rht_signs = read_opt_i8_vec(r)?;
            #[allow(unused_mut)]
            let mut mat = HTwistGroupedDotMatrix {
                mat: HTwistDotMatrix {
                    rows,
                    chunks,
                    num_blocks,
                    k_bits,
                    qs_bytes_per_block,
                    block_stride,
                    data,
                },
                group_chunks,
                num_groups,
                group_scales,
                packed_bytes,
                rht_signs,
                rht_block_size,
                r4_interleaved: false,
            };
            #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
            {
                static DO_R4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *DO_R4.get_or_init(|| std::env::var("TWINDRAGON_R4_REPACK").map(|v| v != "0").unwrap_or(true)) {
                    mat.repack_r4_inplace();
                }
            }
            Ok(LinearWeight::HTwistDot { mat, qmax })
        }
        other => Err(format!("unknown FSPR linear tag {other}")),
    }
}

fn write_expert(w: &mut impl Write, exp: &ExpertMlp) -> Result<(), String> {
    write_linear(w, &exp.gate_proj)?;
    write_linear(w, &exp.up_proj)?;
    write_linear(w, &exp.down_proj)
}

fn read_expert(r: &mut impl Read, f16_scales: bool) -> Result<ExpertMlp, String> {
    Ok(ExpertMlp {
        gate_proj: read_linear(r, f16_scales)?,
        up_proj: read_linear(r, f16_scales)?,
        down_proj: read_linear(r, f16_scales)?,
    })
}

pub(crate) fn write_layer(w: &mut impl Write, layer: &TransformerLayer) -> Result<(), String> {
    write_f32_slice(w, &layer.input_norm)?;
    write_f32_slice(w, &layer.post_attn_norm)?;
    match &layer.q_norm {
        None => write_u8(w, 0)?,
        Some(v) => {
            write_u8(w, 1)?;
            write_f32_slice(w, v)?;
        }
    }
    match &layer.k_norm {
        None => write_u8(w, 0)?,
        Some(v) => {
            write_u8(w, 1)?;
            write_f32_slice(w, v)?;
        }
    }
    write_linear(w, &layer.q_proj)?;
    write_linear(w, &layer.k_proj)?;
    write_linear(w, &layer.v_proj)?;
    write_linear(w, &layer.o_proj)?;
    for bias in [&layer.q_bias, &layer.k_bias, &layer.v_bias] {
        match bias {
            None => write_u8(w, 0)?,
            Some(v) => {
                write_u8(w, 1)?;
                write_f32_slice(w, v)?;
            }
        }
    }
    match &layer.mlp {
        LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
            write_u8(w, TAG_MLP_DENSE)?;
            write_linear(w, gate_proj)?;
            write_linear(w, up_proj)?;
            write_linear(w, down_proj)?;
        }
        LayerMlp::Moe(moe) => {
            write_u8(w, TAG_MLP_MOE)?;
            write_u32(w, moe.num_experts as u32)?;
            write_u32(w, moe.top_k as u32)?;
            write_u8(w, if moe.norm_topk_prob { 1 } else { 0 })?;
            write_f32_slice(w, &moe.router_gate)?;
            for exp in &moe.experts {
                write_expert(w, exp)?;
            }
            match &moe.shared_expert {
                None => write_u8(w, 0)?,
                Some(sh) => {
                    write_u8(w, 1)?;
                    write_expert(w, sh)?;
                }
            }
            match &moe.shared_expert_gate {
                None => write_u8(w, 0)?,
                Some(sg) => {
                    write_u8(w, 1)?;
                    write_f32_slice(w, sg)?;
                }
            }
        }
    }
    Ok(())
}

pub(crate) fn apply_qmax_to_linear(w: &mut LinearWeight, new_qmax: i32) {
    if let LinearWeight::HTwistDot { qmax, .. } = w {
        *qmax = new_qmax;
    }
}

pub(crate) fn apply_qmax_to_layer(layer: &mut TransformerLayer, new_qmax: i32) {
    apply_qmax_to_linear(&mut layer.q_proj, new_qmax);
    apply_qmax_to_linear(&mut layer.k_proj, new_qmax);
    apply_qmax_to_linear(&mut layer.v_proj, new_qmax);
    apply_qmax_to_linear(&mut layer.o_proj, new_qmax);
    match &mut layer.mlp {
        LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
            apply_qmax_to_linear(gate_proj, new_qmax);
            apply_qmax_to_linear(up_proj, new_qmax);
            apply_qmax_to_linear(down_proj, new_qmax);
        }
        LayerMlp::Moe(moe) => {
            for exp in &mut moe.experts {
                apply_qmax_to_linear(&mut exp.gate_proj, new_qmax);
                apply_qmax_to_linear(&mut exp.up_proj, new_qmax);
                apply_qmax_to_linear(&mut exp.down_proj, new_qmax);
            }
            if let Some(sh) = moe.shared_expert.as_deref_mut() {
                apply_qmax_to_linear(&mut sh.gate_proj, new_qmax);
                apply_qmax_to_linear(&mut sh.up_proj, new_qmax);
                apply_qmax_to_linear(&mut sh.down_proj, new_qmax);
            }
        }
    }
}

pub(crate) fn write_fspr_v3_header(
    w: &mut impl Write,
    c: &ModelConfig,
    embed_bf16: &Option<Vec<u16>>,
    lm_head: &LinearWeight,
    final_norm: &[f32],
) -> Result<(), String> {
    let act_qmax = crate::engine::validate_activation_qmax(
        c.activation_qmax.unwrap_or(crate::engine::DEFAULT_ACTIVATION_QMAX),
    )?;
    w.write_all(TDGN_MAGIC_V5).map_err(|e| e.to_string())?;
    write_u32(w, c.hidden_size as u32)?;
    write_u32(w, c.intermediate_size as u32)?;
    write_u32(w, c.num_hidden_layers as u32)?;
    write_u32(w, c.num_attention_heads as u32)?;
    write_u32(w, c.num_key_value_heads as u32)?;
    write_u32(w, c.head_dim as u32)?;
    write_u32(w, c.vocab_size as u32)?;
    write_f32(w, c.rms_norm_eps)?;
    write_f64(w, c.rope_theta)?;
    write_u8(w, if c.tie_word_embeddings { 1 } else { 0 })?;
    write_u32(w, c.num_experts as u32)?;
    write_u32(w, c.num_experts_per_tok as u32)?;
    write_u32(w, c.moe_intermediate_size as u32)?;
    write_u8(w, if c.norm_topk_prob { 1 } else { 0 })?;
    match c.rope_scaling {
        RopeScaling::None => write_u8(w, 0)?,
        RopeScaling::Linear { factor } => {
            write_u8(w, 1)?;
            write_f64(w, factor)?;
        }
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => {
            write_u8(w, 2)?;
            write_f64(w, factor)?;
            write_f64(w, low_freq_factor)?;
            write_f64(w, high_freq_factor)?;
            write_u32(w, original_max_position_embeddings as u32)?;
        }
        RopeScaling::Proportional {
            partial_rotary_factor,
        } => {
            write_u8(w, 3)?;
            write_f64(w, partial_rotary_factor)?;
        }
        RopeScaling::NoPE => write_u8(w, 4)?,
    }
    // TDGN v5 shared metadata: real context_length and twindragon.activation_qmax (63 or 127)
    write_u32(w, c.max_position_embeddings.max(1) as u32)?;
    write_u32(w, act_qmax)?;

    match embed_bf16 {
        None => write_u8(w, 0)?,
        Some(emb) => {
            write_u8(w, 1)?;
            write_u16_slice(w, emb)?;
        }
    }
    write_linear(w, lm_head)?;
    write_f32_slice(w, final_norm)
}

/// Save a quantized or BF16 `RuntimeModel` (Dense or MoE) to a native `.tdgn` v5 binary checkpoint.
pub fn save_fspr<P: AsRef<Path>>(model: &RuntimeModel, path: P) -> Result<(), String> {
    let f = File::create(path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);
    let mut cfg = model.cfg.clone();
    if cfg.activation_qmax.is_none() {
        cfg.activation_qmax = Some(match model.effective_act_qmax() {
            63 => 63,
            127 => 127,
            _ => crate::engine::DEFAULT_ACTIVATION_QMAX,
        });
    }
    write_fspr_v3_header(&mut w, &cfg, &model.embed_bf16, &model.lm_head, &model.final_norm)?;
    for layer in &model.layers {
        write_layer(&mut w, layer)?;
    }
    w.flush().map_err(|e| e.to_string())
}

/// Streaming low-RAM layer-by-layer quantizer from a HuggingFace Safetensors directory (Dense or MoE)
/// straight into a `.tdgn` v5 file — holds only ONE layer in RAM at a time (`< 1.5 GB` peak RAM even
/// for 30B–100B+ MoE checkpoints!). Returns `(body_bytes, body_weights, active_body_bytes)`.
pub fn quantize_hf_streaming_to_fspr<P1: AsRef<Path>, P2: AsRef<Path>>(
    hf_dir: P1,
    out_path: P2,
    profile: QuantProfile,
    num_threads: usize,
) -> Result<(usize, usize, usize), String> {
    quantize_hf_streaming_to_fspr_ex(hf_dir, out_path, profile, None, None, num_threads)
}

pub fn quantize_hf_streaming_to_fspr_with_imatrix<P1: AsRef<Path>, P2: AsRef<Path>>(
    hf_dir: P1,
    out_path: P2,
    profile: QuantProfile,
    imatrix: Option<&crate::gguf::ImatrixTable>,
    num_threads: usize,
) -> Result<(usize, usize, usize), String> {
    quantize_hf_streaming_to_fspr_ex(hf_dir, out_path, profile, imatrix, None, num_threads)
}

pub fn quantize_hf_streaming_to_fspr_ex<P1: AsRef<Path>, P2: AsRef<Path>>(
    hf_dir: P1,
    out_path: P2,
    profile: QuantProfile,
    imatrix: Option<&crate::gguf::ImatrixTable>,
    activation_qmax: Option<u32>,
    num_threads: usize,
) -> Result<(usize, usize, usize), String> {
    let dir = hf_dir.as_ref();
    let act_qmax = crate::engine::validate_activation_qmax(
        activation_qmax.unwrap_or(crate::engine::DEFAULT_ACTIVATION_QMAX),
    )?;
    let mut cfg = ModelConfig::from_file(dir.join("config.json"))?;
    cfg.activation_qmax = Some(act_qmax);
    let reader = SafetensorsReader::open_dir(dir)?;

    let embed_raw = reader.read_bf16_raw("model.embed_tokens.weight")?;
    let final_norm = reader.read_f32("model.norm.weight")?;
    let (raw_embed_opt, lm_head_data) = if !cfg.tie_word_embeddings && reader.contains("lm_head.weight") {
        let head = reader.read_bf16_raw("lm_head.weight")?;
        (Some(embed_raw), head)
    } else {
        (None, embed_raw)
    };
    let lm_head_bf16 = LinearWeight::Bf16 {
        rows: cfg.vocab_size,
        cols: cfg.hidden_size,
        data: lm_head_data,
    };
    let lm_imp = imatrix.and_then(|im| {
        if raw_embed_opt.is_some() {
            im.lookup_2d("output.weight", "lm_head.weight", cfg.hidden_size)
        } else {
            im.lookup_2d("token_embd.weight", "model.embed_tokens.weight", cfg.hidden_size)
        }
    });
    let mut lm_head = RuntimeModel::quantize_lm_head_bf16_ex_imatrix(
        &lm_head_bf16, profile, false, lm_imp, num_threads,
    );
    apply_qmax_to_linear(&mut lm_head, act_qmax as i32);
    let embed_bf16 = if raw_embed_opt.is_none() {
        match &lm_head {
            LinearWeight::Bf16 { .. } | LinearWeight::HTwistDot { .. } => None,
            _ => match lm_head_bf16 {
                LinearWeight::Bf16 { data, .. } => Some(data),
                _ => None,
            },
        }
    } else {
        raw_embed_opt
    };

    let f = File::create(out_path).map_err(|e| e.to_string())?;
    let mut w = BufWriter::new(f);
    write_fspr_v3_header(&mut w, &cfg, &embed_bf16, &lm_head, &final_norm)?;
    drop(embed_bf16);
    drop(lm_head);
    drop(final_norm);

    let mut body_bytes = 0usize;
    let mut body_weights = 0usize;
    let mut active_bytes = 0usize;
    for l in 0..cfg.num_hidden_layers {
        let t_l = std::time::Instant::now();
        let raw_layer = RuntimeModel::load_hf_layer_bf16(&reader, &cfg, l)?;
        let mut q_layer = if profile == QuantProfile::Bf16 {
            raw_layer
        } else {
            RuntimeModel::quantize_layer_bf16_ex_imatrix(
                &raw_layer,
                l,
                cfg.num_hidden_layers,
                profile,
                false,
                imatrix,
                num_threads,
            )
        };
        apply_qmax_to_layer(&mut q_layer, act_qmax as i32);
        body_bytes += q_layer.body_bytes();
        body_weights += q_layer.body_weights();
        active_bytes += q_layer.active_body_bytes();
        write_layer(&mut w, &q_layer)?;
        if cfg.is_moe() {
            eprintln!(
                "  layer {:>2}/{}: {:.1} MB ({:.1} MB active) in {:.2}s",
                l + 1,
                cfg.num_hidden_layers,
                q_layer.body_bytes() as f64 / (1024.0 * 1024.0),
                q_layer.active_body_bytes() as f64 / (1024.0 * 1024.0),
                t_l.elapsed().as_secs_f64()
            );
        }
    }
    w.flush().map_err(|e| e.to_string())?;
    Ok((body_bytes, body_weights, active_bytes))
}

/// Load a `RuntimeModel` (Dense or MoE) directly from a native `.tdgn`/`.fspr` v1..v5 binary checkpoint.
/// Streaming `.tdgn`/`.fspr` layer-by-layer reader (reads 1 Transformer layer at a time so GPU upload
/// peaks at ~1× model size + 1 layer instead of 2× on unified-memory GB10 & Apple Silicon).
pub struct FsprStream {
    r: BufReader<File>,
    version: u8,
    f16_scales: bool,
    declared_act_qmax: Option<u32>,
    num_layers: usize,
    next_idx: usize,
}

impl FsprStream {
    pub fn open<P: AsRef<Path>>(
        path: P,
        max_seq: usize,
    ) -> Result<(crate::engine::ModelStreamHeader, Self), String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        let mut r = BufReader::with_capacity(8 * 1024 * 1024, f);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        let version: u8 = if &magic == TDGN_MAGIC_V5 || &magic == FSPR_MAGIC_V5 {
            5
        } else if &magic == TDGN_MAGIC_V4 || &magic == FSPR_MAGIC_V4 {
            4
        } else if &magic == TDGN_MAGIC_V3 || &magic == FSPR_MAGIC_V3 {
            3
        } else if &magic == FSPR_MAGIC_V2 {
            2
        } else if &magic == FSPR_MAGIC_V1 {
            1
        } else {
            return Err("invalid .tdgn/.fspr file header".to_string());
        };
        let f16_scales = version >= 2;

        let hidden_size = read_u32(&mut r)? as usize;
        let intermediate_size = read_u32(&mut r)? as usize;
        let num_hidden_layers = read_u32(&mut r)? as usize;
        let num_attention_heads = read_u32(&mut r)? as usize;
        let num_key_value_heads = read_u32(&mut r)? as usize;
        let head_dim = read_u32(&mut r)? as usize;
        let vocab_size = read_u32(&mut r)? as usize;
        let rms_norm_eps = read_f32(&mut r)?;
        let rope_theta = read_f64(&mut r)?;
        let tie_word_embeddings = read_u8(&mut r)? != 0;
        let (num_experts, num_experts_per_tok, moe_intermediate_size, norm_topk_prob) =
            if version >= 3 {
                (
                    read_u32(&mut r)? as usize,
                    read_u32(&mut r)? as usize,
                    read_u32(&mut r)? as usize,
                    read_u8(&mut r)? != 0,
                )
            } else {
                (0, 0, intermediate_size, false)
            };

        let rope_scaling = if version >= 4 {
            match read_u8(&mut r)? {
                0 => RopeScaling::None,
                1 => RopeScaling::Linear {
                    factor: read_f64(&mut r)?,
                },
                2 => RopeScaling::Llama3 {
                    factor: read_f64(&mut r)?,
                    low_freq_factor: read_f64(&mut r)?,
                    high_freq_factor: read_f64(&mut r)?,
                    original_max_position_embeddings: read_u32(&mut r)? as usize,
                },
                3 => RopeScaling::Proportional {
                    partial_rotary_factor: read_f64(&mut r)?,
                },
                4 => RopeScaling::NoPE,
                other => return Err(format!("unknown FSPR rope_scaling tag {other}")),
            }
        } else {
            RopeScaling::None
        };

        let (max_position_embeddings, declared_act_qmax) = if version >= 5 {
            let ctx_len = read_u32(&mut r)? as usize;
            let raw_qmax = read_u32(&mut r)?;
            let qmax = crate::engine::validate_activation_qmax(raw_qmax)?;
            (ctx_len, Some(qmax))
        } else {
            eprintln!(
                "warning: legacy .tdgn/.fspr v{version} file lacks twindragon.activation_qmax header metadata; \
                 keeping backward-compatible per-weight activation width"
            );
            (32768, None)
        };

        let cfg = ModelConfig {
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            vocab_size,
            max_position_embeddings,
            activation_qmax: declared_act_qmax,
            rms_norm_eps,
            rope_theta,
            rope_scaling,
            tie_word_embeddings,
            num_experts,
            num_experts_per_tok,
            moe_intermediate_size,
            norm_topk_prob,
            ..Default::default()
        };

        let (embed_bf16, mut lm_head) = if version >= 2 {
            let emb = if read_u8(&mut r)? != 0 {
                Some(read_u16_vec(&mut r)?)
            } else {
                None
            };
            let head = read_linear(&mut r, true)?;
            (emb, head)
        } else {
            let emb = read_u16_vec(&mut r)?;
            let (e_opt, head_data) = if cfg.tie_word_embeddings {
                (None, emb)
            } else {
                let h = read_u16_vec(&mut r)?;
                (Some(emb), h)
            };
            (
                e_opt,
                LinearWeight::Bf16 {
                    rows: cfg.vocab_size,
                    cols: cfg.hidden_size,
                    data: head_data,
                },
            )
        };
        if let Some(qmax) = declared_act_qmax {
            apply_qmax_to_linear(&mut lm_head, qmax as i32);
        }
        let final_norm = read_f32_vec(&mut r)?;
        let (rope_cos, rope_sin) =
            build_rope_tables_scaled(max_seq, cfg.head_dim, cfg.rope_theta, &cfg.rope_scaling);
        let max_inter_hint = cfg.intermediate_size.max(cfg.expert_inter());
        let num_layers = cfg.num_hidden_layers;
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
        Ok((
            header,
            Self {
                r,
                version,
                f16_scales,
                declared_act_qmax,
                num_layers,
                next_idx: 0,
            },
        ))
    }

    pub fn next_layer(&mut self) -> Result<Option<TransformerLayer>, String> {
        if self.next_idx >= self.num_layers {
            return Ok(None);
        }
        self.next_idx += 1;
        let r = &mut self.r;
        let f16_scales = self.f16_scales;
        let version = self.version;
        let input_norm = read_f32_vec(r)?;
        let post_attn_norm = read_f32_vec(r)?;
        let q_norm = if read_u8(r)? != 0 {
            Some(read_f32_vec(r)?)
        } else {
            None
        };
        let k_norm = if read_u8(r)? != 0 {
            Some(read_f32_vec(r)?)
        } else {
            None
        };
        let q_proj = read_linear(r, f16_scales)?;
        let k_proj = read_linear(r, f16_scales)?;
        let v_proj = read_linear(r, f16_scales)?;
        let o_proj = read_linear(r, f16_scales)?;
        let (q_bias, k_bias, v_bias) = if version >= 4 {
            let qb = if read_u8(r)? != 0 { Some(read_f32_vec(r)?) } else { None };
            let kb = if read_u8(r)? != 0 { Some(read_f32_vec(r)?) } else { None };
            let vb = if read_u8(r)? != 0 { Some(read_f32_vec(r)?) } else { None };
            (qb, kb, vb)
        } else {
            (None, None, None)
        };
        let mlp = if version >= 3 {
            match read_u8(r)? {
                TAG_MLP_DENSE => LayerMlp::Dense {
                    gate_proj: read_linear(r, f16_scales)?,
                    up_proj: read_linear(r, f16_scales)?,
                    down_proj: read_linear(r, f16_scales)?,
                },
                TAG_MLP_MOE => {
                    let n_exp = read_u32(r)? as usize;
                    let top_k = read_u32(r)? as usize;
                    let norm_topk = read_u8(r)? != 0;
                    let router_gate = read_f32_vec(r)?;
                    let mut experts = Vec::with_capacity(n_exp);
                    for _ in 0..n_exp {
                        experts.push(read_expert(r, f16_scales)?);
                    }
                    let shared_expert = if read_u8(r)? != 0 {
                        Some(Box::new(read_expert(r, f16_scales)?))
                    } else {
                        None
                    };
                    let shared_expert_gate = if read_u8(r)? != 0 {
                        Some(read_f32_vec(r)?)
                    } else {
                        None
                    };
                    LayerMlp::Moe(MoeBlock {
                        router_gate,
                        num_experts: n_exp,
                        top_k,
                        norm_topk_prob: norm_topk,
                        experts,
                        shared_expert,
                        shared_expert_gate,
                        router_scale: None,
                        per_expert_scale: None,
                    })
                }
                other => return Err(format!("unknown FSPR MLP tag {other}")),
            }
        } else {
            LayerMlp::Dense {
                gate_proj: read_linear(r, f16_scales)?,
                up_proj: read_linear(r, f16_scales)?,
                down_proj: read_linear(r, f16_scales)?,
            }
        };
        let mut layer = TransformerLayer {
            input_norm,
            post_attn_norm,
            q_norm,
            k_norm,
            v_norm: None,
            v_norm_no_scale: false,
            attention_k_eq_v: false,
            q_proj,
            k_proj,
            v_proj,
            q_bias,
            k_bias,
            v_bias,
            attn_gate_proj: None,
            attn_gate_bias: None,
            o_proj,
            pre_ff_norm: None,
            pre_ff_norm_2: None,
            post_ff_norm: None,
            post_ff_norm_1: None,
            post_ff_norm_2: None,
            layer_scalar: None,
            mlp,
        };
        if let Some(qmax) = self.declared_act_qmax {
            apply_qmax_to_layer(&mut layer, qmax as i32);
        }
        Ok(Some(layer))
    }
}

pub fn load_fspr<P: AsRef<Path>>(path: P, max_seq: usize) -> Result<RuntimeModel, String> {
    let (header, mut stream) = FsprStream::open(path, max_seq)?;
    let mut layers = Vec::with_capacity(header.cfg.num_hidden_layers);
    while let Some(layer) = stream.next_layer()? {
        layers.push(layer);
    }
    let (global_rope_cos, global_rope_sin, scalable_softmax_lut) =
        RuntimeModel::build_aux_tables(&header.cfg, header.max_seq);
    Ok(RuntimeModel {
        cfg: header.cfg,
        embed_bf16: header.embed_bf16,
        lm_head: header.lm_head,
        final_norm: header.final_norm,
        layers,
        rope_cos: header.rope_cos,
        rope_sin: header.rope_sin,
        global_rope_cos,
        global_rope_sin,
        scalable_softmax_lut,
        max_seq: header.max_seq,
        nested_cpu_mode: crate::engine::NestedCpuMode::Off,
        split_plane: None,
    })
}

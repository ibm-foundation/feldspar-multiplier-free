// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Native Twindragon-GGUF (v3) Checkpoint Reader, Writer, and Streaming Quantizer.
//!
//! 100% wire-compatible with `twindragon.cpp` (our `llama.cpp` fork):
//! - Uses identical `GGML_TYPE_TD_*` enum IDs (`TD_H1=144`, `TD_F24=145`, `TD_F600=146`,
//!   `TD_H2=147`, `TD_H3=148`, `TD_H4=149`, `TD_H5=150`) and 256-weight super-block byte layouts
//!   (`[d: f16[2] | qs | tw]`).
//! - Uses the canonical periodic RHT-64 sign mask (`TD_RHT64_SIGN_MASK = 0x3C3CEC1B44E63FFA`).
//! - Supports reading & writing standard GGUF tensor names (`token_embd.weight`,
//!   `blk.{l}.attn_q.weight`, stacked 3D MoE `blk.{l}.ffn_{gate,up,down}_exps.weight`, etc.),
//!   architecture metadata (`qwen3`, `qwen3moe`, `qwen2`, `llama`, `olmoe`, `mixtral`), and
//!   embedded `tokenizer.ggml.*` BPE vocabularies.
//! - Also reads standard GGUF tensor types (`F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`)
//!   so models produced by `twindragon.cpp`'s `llama-quantize` load directly with zero conversion.

use crate::bpe::BpeTokenizer;
use crate::engine::{
    build_rope_tables_scaled, ExpertMlp, LayerMlp, LinearWeight, ModelConfig, MoeBlock,
    QuantProfile, RopeScaling, RuntimeModel, TransformerLayer,
};
use crate::safetensors::{f32_to_bf16, SafetensorsReader};
use twindragon_core::{
    generate_rht_signs_from_mask64, K_BITS_C2G_O15, K_BITS_C3G_O15, K_BITS_F24, K_BITS_F600,
    TD_RHT64_SIGN_MASK,
};
use twindragon_kernels::q4k_baseline::{f16_to_f32, f32_to_f16, BlockQ4K, BlockQ6K, Q4KMatrix, Q6KMatrix};
use twindragon_kernels::{HTwistDotMatrix, HTwistGroupedDotMatrix};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::Path;

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

/// Checkpoint container format (`Gguf` is the default; `Tdgn` — also accepting legacy `.fspr` —
/// supports variable-rate / custom-sidecar research and native zero-repack checkpoints).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum CheckpointFormat {
    Gguf,
    Tdgn,
}

impl CheckpointFormat {
    pub fn from_str_name(s: &str) -> Result<Self, String> {
        match s.to_ascii_lowercase().as_str() {
            "gguf" => Ok(Self::Gguf),
            "tdgn" | "fspr" | "twindragon" => Ok(Self::Tdgn),
            other => Err(format!("unknown checkpoint format '{other}' (expected 'gguf' or 'tdgn')")),
        }
    }

    /// Resolve output format from optional explicit `--format` flag or output path extension.
    /// Defaults to `CheckpointFormat::Gguf` unless `.tdgn`/`.fspr` or `--format tdgn|fspr` is requested.
    pub fn resolve_output(out_path: &Path, explicit: Option<&str>) -> Result<Self, String> {
        if let Some(f) = explicit {
            return Self::from_str_name(f);
        }
        if let Some(ext) = out_path.extension().and_then(|e| e.to_str()) {
            if ext.eq_ignore_ascii_case("tdgn") || ext.eq_ignore_ascii_case("fspr") {
                return Ok(Self::Tdgn);
            }
        }
        Ok(Self::Gguf)
    }

    pub fn extension(self) -> &'static str {
        match self {
            Self::Gguf => "gguf",
            Self::Tdgn => "tdgn",
        }
    }
}

/// Standard + Twindragon `ggml_type` enum IDs matching `twindragon.cpp/ggml/include/ggml.h`.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum GgmlType {
    F32 = 0,
    F16 = 1,
    Q4_0 = 2,
    Q8_0 = 8,
    Q4K = 12,
    Q6K = 14,
    Bf16 = 30,
    TdH1 = 144,
    TdF24 = 145,
    TdF600 = 146,
    TdH2 = 147,
    TdH3 = 148,
    TdH4 = 149,
    TdH5 = 150,
    TdC2gO15 = 151,
    TdC3gO15 = 152,
}

impl GgmlType {
    pub fn from_u32(v: u32) -> Result<Self, String> {
        match v {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            8 => Ok(Self::Q8_0),
            12 => Ok(Self::Q4K),
            14 => Ok(Self::Q6K),
            30 => Ok(Self::Bf16),
            144 => Ok(Self::TdH1),
            145 => Ok(Self::TdF24),
            146 => Ok(Self::TdF600),
            147 => Ok(Self::TdH2),
            148 => Ok(Self::TdH3),
            149 => Ok(Self::TdH4),
            150 => Ok(Self::TdH5),
            151 => Ok(Self::TdC2gO15),
            152 => Ok(Self::TdC3gO15),
            other => Err(format!("unsupported GGML tensor type id {other}")),
        }
    }

    pub fn from_td_k_bits(k_bits: u8) -> Result<Self, String> {
        match k_bits {
            1 => Ok(Self::TdH1),
            2 => Ok(Self::TdH2),
            3 => Ok(Self::TdH3),
            4 => Ok(Self::TdH4),
            5 => Ok(Self::TdH5),
            K_BITS_F24 => Ok(Self::TdF24),
            K_BITS_F600 => Ok(Self::TdF600),
            K_BITS_C2G_O15 => Ok(Self::TdC2gO15),
            K_BITS_C3G_O15 => Ok(Self::TdC3gO15),
            other => Err(format!("unsupported Twindragon k_bits={other} for GGUF")),
        }
    }

    /// `(block_elements, block_bytes)` matching `ggml_type_traits`.
    pub fn block_layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Q4_0 => (32, 18),
            Self::Q8_0 => (32, 34),
            Self::Q4K => (256, 144),
            Self::Q6K => (256, 210),
            Self::TdH1 => (256, 44),
            Self::TdF24 => (256, 52),
            Self::TdF600 => (256, 68),
            Self::TdH2 => (256, 76),
            Self::TdH3 => (256, 108),
            Self::TdH4 => (256, 140),
            Self::TdH5 => (256, 172),
            Self::TdC2gO15 => (256, 84),
            Self::TdC3gO15 => (256, 100),
        }
    }

    pub fn td_k_bits(self) -> Option<u8> {
        match self {
            Self::TdH1 => Some(1),
            Self::TdF24 => Some(K_BITS_F24),
            Self::TdF600 => Some(K_BITS_F600),
            Self::TdH2 => Some(2),
            Self::TdH3 => Some(3),
            Self::TdH4 => Some(4),
            Self::TdH5 => Some(5),
            Self::TdC2gO15 => Some(K_BITS_C2G_O15),
            Self::TdC3gO15 => Some(K_BITS_C3G_O15),
            _ => None,
        }
    }

    pub fn tensor_byte_size(self, dims: &[u64]) -> usize {
        let total_elems: usize = dims.iter().map(|&d| d as usize).product();
        let (blck, bsz) = self.block_layout();
        debug_assert_eq!(total_elems % blck, 0);
        (total_elems / blck) * bsz
    }
}

/// `general.file_type` of a profile: the `LLAMA_FTYPE_MOSTLY_*` numbers in `twindragon.cpp/include/llama.h`.
pub fn ggml_ftype_for_profile(profile: QuantProfile) -> u32 {
    use QuantProfile::*;
    match profile {
        Bf16 => 32,
        Q4KM => 15,
        H1Dot => 144,
        Td24 => 145,
        Td600 => 146,
        H2Dot | H2DotG32 | H2ZeroMulA6 => 147,
        H3Dot | H3DotG32 | H3ZeroMulA6 => 148,
        H4DotA7 | H4DotA8 | H4DotM | H4Nested | H4ZeroMulA6 | H4ZeroMulA8 => 149,
        H5Dot => 150,
        MoeH34 => 151,
        MoeH23 => 152,
        MoeTd600 => 153,
        C2gO15Dot => 154,
        C3gO15Dot => 155,
        H45DotM => 156,
        H45DotMPlus => 157,
        H23Dot => 158,
        MoeH4 | MoeH4Nested => 159,
        MoeH3 | MoeH3G32 => 160,
        MoeH2 => 161,
        MoeH12 => 162,
        MoeH1 => 163,
        MoeTd24 => 164,
        MoeC2gO15 => 165,
        MoeC3gO15 => 166,
        MoeH34A4 => 167,
        MoeH23A4 => 168,
    }
}

// ============================================================================
// GGUF Value & Metadata Primitives
// ============================================================================

#[derive(Clone, Debug)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrStr(Vec<String>),
    ArrI32(Vec<i32>),
    ArrF32(Vec<f32>),
    ArrU32(Vec<u32>),
    ArrOther,
}

impl GgufValue {
    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    fn as_usize(&self) -> Option<usize> {
        self.as_u64().map(|v| v as usize)
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(v) => Some(v),
            Self::U8(v) => Some(v != 0),
            Self::U32(v) => Some(v != 0),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

const GGUF_VAL_UINT8: u32 = 0;
const GGUF_VAL_INT8: u32 = 1;
const GGUF_VAL_UINT16: u32 = 2;
const GGUF_VAL_INT16: u32 = 3;
const GGUF_VAL_UINT32: u32 = 4;
const GGUF_VAL_INT32: u32 = 5;
const GGUF_VAL_FLOAT32: u32 = 6;
const GGUF_VAL_BOOL: u32 = 7;
const GGUF_VAL_STRING: u32 = 8;
const GGUF_VAL_ARRAY: u32 = 9;
const GGUF_VAL_UINT64: u32 = 10;
const GGUF_VAL_INT64: u32 = 11;
const GGUF_VAL_FLOAT64: u32 = 12;

fn w_u8(w: &mut impl Write, v: u8) -> Result<(), String> {
    w.write_all(&[v]).map_err(|e| e.to_string())
}
fn w_u16(w: &mut impl Write, v: u16) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn w_u32(w: &mut impl Write, v: u32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn w_i32(w: &mut impl Write, v: i32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn w_u64(w: &mut impl Write, v: u64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn w_f32(w: &mut impl Write, v: f32) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn w_f64(w: &mut impl Write, v: f64) -> Result<(), String> {
    w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())
}
fn w_str(w: &mut impl Write, s: &str) -> Result<(), String> {
    w_u64(w, s.len() as u64)?;
    w.write_all(s.as_bytes()).map_err(|e| e.to_string())
}

fn r_u8(r: &mut impl Read) -> Result<u8, String> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(b[0])
}
fn r_u16(r: &mut impl Read) -> Result<u16, String> {
    let mut b = [0u8; 2];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u16::from_le_bytes(b))
}
fn r_u32(r: &mut impl Read) -> Result<u32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u32::from_le_bytes(b))
}
fn r_i32(r: &mut impl Read) -> Result<i32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i32::from_le_bytes(b))
}
fn r_u64(r: &mut impl Read) -> Result<u64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(u64::from_le_bytes(b))
}
fn r_i64(r: &mut impl Read) -> Result<i64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(i64::from_le_bytes(b))
}
fn r_f32(r: &mut impl Read) -> Result<f32, String> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f32::from_le_bytes(b))
}
fn r_f64(r: &mut impl Read) -> Result<f64, String> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b).map_err(|e| e.to_string())?;
    Ok(f64::from_le_bytes(b))
}
fn r_str(r: &mut impl Read) -> Result<String, String> {
    let len = r_u64(r)? as usize;
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf).map_err(|e| e.to_string())?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn write_kv(w: &mut impl Write, key: &str, val: &GgufValue) -> Result<(), String> {
    w_str(w, key)?;
    match val {
        GgufValue::U8(v) => { w_u32(w, GGUF_VAL_UINT8)?; w_u8(w, *v) }
        GgufValue::I8(v) => { w_u32(w, GGUF_VAL_INT8)?; w_u8(w, *v as u8) }
        GgufValue::U16(v) => { w_u32(w, GGUF_VAL_UINT16)?; w_u16(w, *v) }
        GgufValue::I16(v) => { w_u32(w, GGUF_VAL_INT16)?; w_u16(w, *v as u16) }
        GgufValue::U32(v) => { w_u32(w, GGUF_VAL_UINT32)?; w_u32(w, *v) }
        GgufValue::I32(v) => { w_u32(w, GGUF_VAL_INT32)?; w_i32(w, *v) }
        GgufValue::F32(v) => { w_u32(w, GGUF_VAL_FLOAT32)?; w_f32(w, *v) }
        GgufValue::Bool(v) => { w_u32(w, GGUF_VAL_BOOL)?; w_u8(w, if *v { 1 } else { 0 }) }
        GgufValue::Str(s) => { w_u32(w, GGUF_VAL_STRING)?; w_str(w, s) }
        GgufValue::U64(v) => { w_u32(w, GGUF_VAL_UINT64)?; w_u64(w, *v) }
        GgufValue::I64(v) => { w_u32(w, GGUF_VAL_INT64)?; w_u64(w, *v as u64) }
        GgufValue::F64(v) => { w_u32(w, GGUF_VAL_FLOAT64)?; w_f64(w, *v) }
        GgufValue::ArrStr(vs) => {
            w_u32(w, GGUF_VAL_ARRAY)?;
            w_u32(w, GGUF_VAL_STRING)?;
            w_u64(w, vs.len() as u64)?;
            for s in vs { w_str(w, s)?; }
            Ok(())
        }
        GgufValue::ArrI32(vs) => {
            w_u32(w, GGUF_VAL_ARRAY)?;
            w_u32(w, GGUF_VAL_INT32)?;
            w_u64(w, vs.len() as u64)?;
            for &v in vs { w_i32(w, v)?; }
            Ok(())
        }
        GgufValue::ArrF32(vs) => {
            w_u32(w, GGUF_VAL_ARRAY)?;
            w_u32(w, GGUF_VAL_FLOAT32)?;
            w_u64(w, vs.len() as u64)?;
            for &v in vs { w_f32(w, v)?; }
            Ok(())
        }
        GgufValue::ArrU32(vs) => {
            w_u32(w, GGUF_VAL_ARRAY)?;
            w_u32(w, GGUF_VAL_UINT32)?;
            w_u64(w, vs.len() as u64)?;
            for &v in vs { w_u32(w, v)?; }
            Ok(())
        }
        GgufValue::ArrOther => Err("cannot serialize GgufValue::ArrOther".to_string()),
    }
}

fn read_value(r: &mut impl Read, vtype: u32) -> Result<GgufValue, String> {
    match vtype {
        GGUF_VAL_UINT8 => Ok(GgufValue::U8(r_u8(r)?)),
        GGUF_VAL_INT8 => Ok(GgufValue::I8(r_u8(r)? as i8)),
        GGUF_VAL_UINT16 => Ok(GgufValue::U16(r_u16(r)?)),
        GGUF_VAL_INT16 => Ok(GgufValue::I16(r_u16(r)? as i16)),
        GGUF_VAL_UINT32 => Ok(GgufValue::U32(r_u32(r)?)),
        GGUF_VAL_INT32 => Ok(GgufValue::I32(r_i32(r)?)),
        GGUF_VAL_FLOAT32 => Ok(GgufValue::F32(r_f32(r)?)),
        GGUF_VAL_BOOL => Ok(GgufValue::Bool(r_u8(r)? != 0)),
        GGUF_VAL_STRING => Ok(GgufValue::Str(r_str(r)?)),
        GGUF_VAL_UINT64 => Ok(GgufValue::U64(r_u64(r)?)),
        GGUF_VAL_INT64 => Ok(GgufValue::I64(r_i64(r)?)),
        GGUF_VAL_FLOAT64 => Ok(GgufValue::F64(r_f64(r)?)),
        GGUF_VAL_ARRAY => {
            let elem_type = r_u32(r)?;
            let len = r_u64(r)? as usize;
            match elem_type {
                GGUF_VAL_STRING => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len { v.push(r_str(r)?); }
                    Ok(GgufValue::ArrStr(v))
                }
                GGUF_VAL_INT32 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len { v.push(r_i32(r)?); }
                    Ok(GgufValue::ArrI32(v))
                }
                GGUF_VAL_FLOAT32 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len { v.push(r_f32(r)?); }
                    Ok(GgufValue::ArrF32(v))
                }
                GGUF_VAL_UINT32 => {
                    let mut v = Vec::with_capacity(len);
                    for _ in 0..len { v.push(r_u32(r)?); }
                    Ok(GgufValue::ArrU32(v))
                }
                other => {
                    for _ in 0..len {
                        let _ = read_value(r, other)?;
                    }
                    Ok(GgufValue::ArrOther)
                }
            }
        }
        other => Err(format!("unknown GGUF value type {other}")),
    }
}

#[inline]
fn align_up(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

// ============================================================================
// Block-Level Pack / Unpack between `LinearWeight` and `GGML_TYPE_*`
// ============================================================================

pub fn linear_ggml_type(w: &LinearWeight) -> Result<GgmlType, String> {
    match w {
        LinearWeight::Bf16 { .. } => Ok(GgmlType::Bf16),
        LinearWeight::Q4K(_) => Ok(GgmlType::Q4K),
        LinearWeight::Q6K(_) => Ok(GgmlType::Q6K),
        LinearWeight::HTwistDot { mat, .. } => {
            if mat.group_chunks != 32 {
                return Err(format!(
                    "GGUF Twindragon tensors require group_size=128 (group_chunks=32), got group_chunks={}; use --format fspr for group_size=32",
                    mat.group_chunks
                ));
            }
            if (mat.mat.chunks * 4) % 256 != 0 {
                return Err(format!(
                    "GGUF Twindragon tensors require cols % 256 == 0, got cols={}",
                    mat.mat.chunks * 4
                ));
            }
            GgmlType::from_td_k_bits(mat.mat.k_bits)
        }
        LinearWeight::HTwist0Mul { .. } => Err(
            "HTwist0Mul legacy weights are only supported in .fspr format (use a dot profile for .gguf or pass --format fspr)"
                .to_string(),
        ),
        LinearWeight::HTwistNestedSoa { .. } => Err(
            "HTwistNestedSoa is an in-memory CPU runtime layout; serialize standard HTwistDot before enabling --nested-cpu"
                .to_string(),
        ),
    }
}

/// Serialize one `LinearWeight` into raw `GGML_TYPE_*` bytes matching `twindragon.cpp` byte-for-byte.
pub fn encode_linear_gguf_bytes(w: &LinearWeight) -> Result<(GgmlType, Vec<u8>), String> {
    let gtype = linear_ggml_type(w)?;
    match w {
        LinearWeight::Bf16 { data, .. } => {
            let mut out = Vec::with_capacity(data.len() * 2);
            for &v in data {
                out.extend_from_slice(&v.to_le_bytes());
            }
            Ok((gtype, out))
        }
        LinearWeight::Q4K(q) => {
            let mut out = Vec::with_capacity(q.blocks.len() * 144);
            for b in &q.blocks {
                out.extend_from_slice(&b.d.to_le_bytes());
                out.extend_from_slice(&b.dmin.to_le_bytes());
                out.extend_from_slice(&b.scales);
                out.extend_from_slice(&b.qs);
            }
            Ok((gtype, out))
        }
        LinearWeight::Q6K(q) => {
            let mut out = Vec::with_capacity(q.blocks.len() * 210);
            for b in &q.blocks {
                out.extend_from_slice(&b.ql);
                out.extend_from_slice(&b.qh);
                for &s in &b.scales {
                    out.push(s as u8);
                }
                out.extend_from_slice(&b.d.to_le_bytes());
            }
            Ok((gtype, out))
        }
        LinearWeight::HTwistDot { mat, .. } => {
            let rows = mat.mat.rows;
            let nb = mat.mat.num_blocks;
            let stride = mat.mat.block_stride;
            let (_, ggml_bsz) = gtype.block_layout();
            debug_assert_eq!(ggml_bsz, 4 + stride);

            let (rm_data_owned, rm_scales_owned);
            let (data, scales): (&[u8], &[f32]) = if mat.r4_interleaved {
                let (d, s) = mat.to_row_major_buffers();
                rm_data_owned = d;
                rm_scales_owned = s;
                (&rm_data_owned, &rm_scales_owned)
            } else {
                (&mat.mat.data, &mat.group_scales)
            };

            let mut out = Vec::with_capacity(rows * nb * ggml_bsz);
            for r in 0..rows {
                for b in 0..nb {
                    let g0 = r * mat.num_groups + b * 2;
                    let d0 = f32_to_f16(scales[g0]);
                    let d1 = f32_to_f16(scales[g0 + 1]);
                    out.extend_from_slice(&d0.to_le_bytes());
                    out.extend_from_slice(&d1.to_le_bytes());
                    let off = (r * nb + b) * stride;
                    out.extend_from_slice(&data[off..off + stride]);
                }
            }
            Ok((gtype, out))
        }
        LinearWeight::HTwist0Mul { .. } | LinearWeight::HTwistNestedSoa { .. } => unreachable!(),
    }
}

fn decode_q4_0_to_f32(raw: &[u8], n_elems: usize) -> Vec<f32> {
    let nb = n_elems / 32;
    let mut out = vec![0.0f32; n_elems];
    for b in 0..nb {
        let blk = &raw[b * 18..(b + 1) * 18];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let base = b * 32;
        for j in 0..16 {
            let q = blk[2 + j];
            out[base + j] = ((q & 0x0F) as i32 - 8) as f32 * d;
            out[base + j + 16] = ((q >> 4) as i32 - 8) as f32 * d;
        }
    }
    out
}

/// Same arithmetic as ggml's `quantize_row_q8_0_ref`.
fn encode_bf16_to_q8_0(data: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len() / 32 * 34);
    for blk in data.chunks_exact(32) {
        let x: Vec<f32> = blk.iter().map(|&u| f32::from_bits((u as u32) << 16)).collect();
        let amax = x.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend(x.iter().map(|&v| (v * id).round() as i8 as u8));
    }
    out
}

fn decode_q8_0_to_f32(raw: &[u8], n_elems: usize) -> Vec<f32> {
    let nb = n_elems / 32;
    let mut out = vec![0.0f32; n_elems];
    for b in 0..nb {
        let blk = &raw[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let base = b * 32;
        for j in 0..32 {
            out[base + j] = (blk[2 + j] as i8 as f32) * d;
        }
    }
    out
}

fn decode_q4k_raw(raw: &[u8], rows: usize, cols: usize) -> Q4KMatrix {
    let nb = (rows * cols) / 256;
    let mut blocks = Vec::with_capacity(nb);
    for b in 0..nb {
        let s = &raw[b * 144..(b + 1) * 144];
        let mut scales = [0u8; 12];
        let mut qs = [0u8; 128];
        scales.copy_from_slice(&s[4..16]);
        qs.copy_from_slice(&s[16..144]);
        blocks.push(BlockQ4K {
            d: u16::from_le_bytes([s[0], s[1]]),
            dmin: u16::from_le_bytes([s[2], s[3]]),
            scales,
            qs,
        });
    }
    Q4KMatrix { rows, cols, blocks }
}

fn decode_q6k_raw(raw: &[u8], rows: usize, cols: usize) -> Q6KMatrix {
    let nb = (rows * cols) / 256;
    let mut blocks = Vec::with_capacity(nb);
    for b in 0..nb {
        let s = &raw[b * 210..(b + 1) * 210];
        let mut ql = [0u8; 128];
        let mut qh = [0u8; 64];
        let mut scales = [0i8; 16];
        ql.copy_from_slice(&s[0..128]);
        qh.copy_from_slice(&s[128..192]);
        for i in 0..16 {
            scales[i] = s[192 + i] as i8;
        }
        blocks.push(BlockQ6K {
            ql,
            qh,
            scales,
            d: u16::from_le_bytes([s[208], s[209]]),
        });
    }
    Q6KMatrix { rows, cols, blocks }
}

fn decode_raw_to_f32(raw: &[u8], gtype: GgmlType, n_elems: usize) -> Result<Vec<f32>, String> {
    match gtype {
        GgmlType::F32 => {
            let mut out = Vec::with_capacity(n_elems);
            for ch in raw.chunks_exact(4) {
                out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
            }
            Ok(out)
        }
        GgmlType::F16 => {
            let mut out = Vec::with_capacity(n_elems);
            for ch in raw.chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
            }
            Ok(out)
        }
        GgmlType::Bf16 => {
            let mut out = Vec::with_capacity(n_elems);
            for ch in raw.chunks_exact(2) {
                let u = u16::from_le_bytes([ch[0], ch[1]]);
                out.push(f32::from_bits((u as u32) << 16));
            }
            Ok(out)
        }
        GgmlType::Q4_0 => Ok(decode_q4_0_to_f32(raw, n_elems)),
        GgmlType::Q8_0 => Ok(decode_q8_0_to_f32(raw, n_elems)),
        _ => Err(format!("cannot decode 1D/router tensor of type {gtype:?} as f32")),
    }
}

fn decode_linear_from_gguf_bytes(
    raw: &[u8],
    gtype: GgmlType,
    rows: usize,
    cols: usize,
    rht_mask: u64,
    rht_enabled: bool,
    act_qmax: i32,
) -> Result<LinearWeight, String> {
    if let Some(k_bits) = gtype.td_k_bits() {
        let (_, ggml_bsz) = gtype.block_layout();
        let nb = cols / 256;
        let stride = ggml_bsz - 4;
        let qs_bytes_per_block = if matches!(
            k_bits,
            K_BITS_F24 | K_BITS_F600 | K_BITS_C2G_O15 | K_BITS_C3G_O15
        ) {
            stride
        } else {
            stride - 8
        };
        let num_groups = nb * 2;
        let mut data = vec![0u8; rows * nb * stride];
        let mut group_scales = vec![0.0f32; rows * num_groups];

        for r in 0..rows {
            for b in 0..nb {
                let src_off = (r * nb + b) * ggml_bsz;
                let d0 = f16_to_f32(u16::from_le_bytes([raw[src_off], raw[src_off + 1]]));
                let d1 = f16_to_f32(u16::from_le_bytes([raw[src_off + 2], raw[src_off + 3]]));
                let g0 = r * num_groups + b * 2;
                group_scales[g0] = d0;
                group_scales[g0 + 1] = d1;
                let dst_off = (r * nb + b) * stride;
                data[dst_off..dst_off + stride]
                    .copy_from_slice(&raw[src_off + 4..src_off + ggml_bsz]);
            }
        }
        let packed_bytes = rows * nb * ggml_bsz;
        let rht_signs = if rht_enabled {
            Some(generate_rht_signs_from_mask64(cols, rht_mask))
        } else {
            None
        };
        #[allow(unused_mut)]
        let mut mat = HTwistGroupedDotMatrix {
            mat: HTwistDotMatrix {
                rows,
                chunks: cols / 4,
                num_blocks: nb,
                k_bits,
                qs_bytes_per_block,
                block_stride: stride,
                data,
            },
            group_chunks: 32,
            num_groups,
            group_scales,
            packed_bytes,
            rht_signs,
            rht_block_size: if rht_enabled { 64 } else { 0 },
            r4_interleaved: false,
        };
        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
        {
            static DO_R4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            if *DO_R4.get_or_init(|| std::env::var("TWINDRAGON_R4_REPACK").map(|v| v != "0").unwrap_or(true)) {
                mat.repack_r4_inplace();
            }
        }
        return Ok(LinearWeight::HTwistDot { mat, qmax: act_qmax });
    }

    match gtype {
        GgmlType::Bf16 => {
            let mut data = Vec::with_capacity(rows * cols);
            for ch in raw.chunks_exact(2) {
                data.push(u16::from_le_bytes([ch[0], ch[1]]));
            }
            Ok(LinearWeight::Bf16 { rows, cols, data })
        }
        GgmlType::F16 => {
            let mut data = Vec::with_capacity(rows * cols);
            for ch in raw.chunks_exact(2) {
                let f = f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
                data.push(f32_to_bf16(f));
            }
            Ok(LinearWeight::Bf16 { rows, cols, data })
        }
        GgmlType::F32 => {
            let mut data = Vec::with_capacity(rows * cols);
            for ch in raw.chunks_exact(4) {
                let f = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
                data.push(f32_to_bf16(f));
            }
            Ok(LinearWeight::Bf16 { rows, cols, data })
        }
        GgmlType::Q4K => Ok(LinearWeight::Q4K(decode_q4k_raw(raw, rows, cols))),
        GgmlType::Q6K => Ok(LinearWeight::Q6K(decode_q6k_raw(raw, rows, cols))),
        GgmlType::Q4_0 => {
            let f = decode_q4_0_to_f32(raw, rows * cols);
            let data = f.into_iter().map(f32_to_bf16).collect();
            Ok(LinearWeight::Bf16 { rows, cols, data })
        }
        GgmlType::Q8_0 => {
            let f = decode_q8_0_to_f32(raw, rows * cols);
            let data = f.into_iter().map(f32_to_bf16).collect();
            Ok(LinearWeight::Bf16 { rows, cols, data })
        }
        _ => unreachable!(),
    }
}

fn decode_linear_to_bf16_vec(w: &LinearWeight) -> Result<Vec<u16>, String> {
    match w {
        LinearWeight::Bf16 { data, .. } => Ok(data.clone()),
        LinearWeight::Q4K(q) => Ok(q.dequantize().into_iter().map(|v| f32_to_bf16(v as f32)).collect()),
        LinearWeight::Q6K(q) => Ok(q.dequantize().into_iter().map(|v| f32_to_bf16(v as f32)).collect()),
        LinearWeight::HTwistDot { mat, .. } => {
            let rows = mat.mat.rows;
            let cols = mat.mat.chunks * 4;
            let mut out = vec![0u16; rows * cols];
            let threads = std::thread::available_parallelism()
                .map(|n| n.get().min(8))
                .unwrap_or(4)
                .min(rows.max(1));
            let per = (rows + threads - 1) / threads;
            std::thread::scope(|s| {
                let mut rest = out.as_mut_slice();
                for t in 0..threads {
                    let r0 = t * per;
                    if r0 >= rows {
                        break;
                    }
                    let r1 = (r0 + per).min(rows);
                    let (chunk, rem) = rest.split_at_mut((r1 - r0) * cols);
                    rest = rem;
                    s.spawn(move || {
                        let mut buf = vec![0.0f32; cols];
                        for r in r0..r1 {
                            mat.decode_row_f32(r, &mut buf);
                            let dst = &mut chunk[(r - r0) * cols..(r - r0 + 1) * cols];
                            for i in 0..cols {
                                dst[i] = f32_to_bf16(buf[i]);
                            }
                        }
                    });
                }
            });
            Ok(out)
        }
        LinearWeight::HTwist0Mul { .. } | LinearWeight::HTwistNestedSoa { .. } => {
            Err("cannot decode HTwist0Mul/HTwistNestedSoa to bf16 embedding table".to_string())
        }
    }
}

// ============================================================================
// GGUF Header & Streaming Writer
// ============================================================================

#[derive(Clone, Debug)]
pub struct GgufTensorDesc {
    pub name: String,
    pub dims: Vec<u64>, // GGUF inner-most first: [cols, rows] or [cols, rows, experts]
    pub gtype: GgmlType,
    pub offset: u64,
    pub nbytes: usize,
}

pub struct GgufModelMetadata {
    pub arch: String,
    pub name: String,
    pub file_type: u32,
    pub cfg: ModelConfig,
    pub rht_sign_mask: u64,
    pub rht_enabled: bool,
    /// Dynamic activation quantization width (`63` or `127`; default `127`).
    pub activation_qmax: u32,
    /// Calibration provenance recorded in `twindragon.calibration` (`"zero-cal"` or `"imatrix"`).
    pub calibration: String,
    pub tokenizer: Option<BpeTokenizer>,
    pub chat_template: Option<String>,
}

/// The llama.cpp architecture name for a model, so that `twindragon.cpp` builds the same network.
pub fn infer_gguf_arch(cfg: &ModelConfig, has_qk_norm: bool, has_qkv_bias: bool) -> String {
    match (cfg.is_moe(), has_qk_norm) {
        (true, true) if !cfg.norm_topk_prob => "olmoe",
        (true, true) => "qwen3moe",
        (false, true) => "qwen3",
        (false, false) if has_qkv_bias => "qwen2",
        // Llama, Mistral and Mixtral
        _ => "llama",
    }
    .to_string()
}

/// llama.cpp stores the query and key rows of the `llama` architecture with the two halves of each
/// rotary pair next to each other; everything else in this crate keeps the Hugging Face order.
/// Rows are quantized independently, so reordering the encoded rows is exact.
fn reorder_rope_rows(raw: &[u8], rows: usize, heads: usize, to_llama: bool) -> Vec<u8> {
    let (rb, hd) = (raw.len() / rows, rows / heads);
    let mut out = vec![0u8; raw.len()];
    for r in 0..rows {
        let (h, p) = (r / hd, r % hd);
        let q = h * hd + (p % (hd / 2)) * 2 + p / (hd / 2);
        let (src, dst) = if to_llama { (r, q) } else { (q, r) };
        out[dst * rb..(dst + 1) * rb].copy_from_slice(&raw[src * rb..(src + 1) * rb]);
    }
    out
}

/// Query and key head counts if the metadata names the `llama` architecture.
fn llama_rope_heads<'a>(get: impl Fn(&str) -> Option<&'a GgufValue>) -> Option<(usize, usize)> {
    if get("general.architecture").and_then(|v| v.as_str()) != Some("llama") {
        return None;
    }
    let q = get("llama.attention.head_count").and_then(|v| v.as_usize())?;
    Some((q, get("llama.attention.head_count_kv").and_then(|v| v.as_usize()).unwrap_or(q)))
}

fn is_rope_row_tensor(name: &str) -> bool {
    name.ends_with(".attn_q.weight") || name.ends_with(".attn_k.weight")
}

/// Llama 3 rotary scaling as llama.cpp stores it: one divisor per frequency.
fn llama3_rope_factors(cfg: &ModelConfig) -> Option<Vec<f32>> {
    let RopeScaling::Llama3 { factor, low_freq_factor, high_freq_factor, original_max_position_embeddings } =
        cfg.rope_scaling
    else {
        return None;
    };
    let orig = original_max_position_embeddings as f64;
    let (low_wavelen, high_wavelen) = (orig / low_freq_factor, orig / high_freq_factor);
    Some(
        (0..cfg.head_dim / 2)
            .map(|i| {
                let wavelen =
                    2.0 * std::f64::consts::PI * cfg.rope_theta.powf((2 * i) as f64 / cfg.head_dim as f64);
                if wavelen < high_wavelen {
                    1.0
                } else if wavelen > low_wavelen {
                    factor as f32
                } else {
                    let smooth = (orig / wavelen - low_freq_factor) / (high_freq_factor - low_freq_factor);
                    (1.0 / ((1.0 - smooth) / factor + smooth)) as f32
                }
            })
            .collect(),
    )
}

/// Recover the scaling parameters from the divisors that `convert_hf_to_gguf.py` writes, or refuse.
fn llama3_scaling_from_factors(cfg: &ModelConfig, stored: &[f32]) -> Result<RopeScaling, String> {
    let factor = stored.iter().copied().fold(1.0f32, f32::max) as f64;
    let mut c = cfg.clone();
    c.rope_scaling = RopeScaling::Llama3 {
        factor,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192,
    };
    let want = llama3_rope_factors(&c).unwrap_or_default();
    if want.len() == stored.len() && want.iter().zip(stored).all(|(a, b)| (a - b).abs() <= 1e-4 * a.abs()) {
        Ok(c.rope_scaling)
    } else {
        Err("rope_freqs.weight does not match the Llama 3 rotary scaling".to_string())
    }
}

pub fn load_optional_tokenizer_and_template(dir: &Path) -> (Option<BpeTokenizer>, Option<String>) {
    let tmpl = crate::bpe::load_chat_template_from_dir(dir);
    let tok = BpeTokenizer::from_dir(dir).ok().map(|mut t| {
        if t.chat_template().is_none() {
            t.set_chat_template(tmpl.clone());
        }
        t
    });
    (tok, tmpl)
}

pub fn build_gguf_kvs(meta: &GgufModelMetadata) -> Vec<(String, GgufValue)> {
    let a = &meta.arch;
    let c = &meta.cfg;
    let act_qmax = match meta.activation_qmax {
        63 | 127 => meta.activation_qmax,
        _ => crate::engine::DEFAULT_ACTIVATION_QMAX,
    };
    let ctx_len = c.max_position_embeddings.max(1) as u32;
    let mut kvs: Vec<(String, GgufValue)> = vec![
        ("general.architecture".into(), GgufValue::Str(a.clone())),
        ("general.type".into(), GgufValue::Str("model".into())),
        ("general.name".into(), GgufValue::Str(meta.name.clone())),
        ("general.file_type".into(), GgufValue::U32(meta.file_type)),
        ("general.quantization_version".into(), GgufValue::U32(2)),
        ("general.alignment".into(), GgufValue::U32(GGUF_DEFAULT_ALIGNMENT as u32)),
        (format!("{a}.context_length"), GgufValue::U32(ctx_len)),
        (format!("{a}.embedding_length"), GgufValue::U32(c.hidden_size as u32)),
        (format!("{a}.block_count"), GgufValue::U32(c.num_hidden_layers as u32)),
        (format!("{a}.feed_forward_length"), GgufValue::U32(c.intermediate_size as u32)),
        (format!("{a}.attention.head_count"), GgufValue::U32(c.num_attention_heads as u32)),
        (format!("{a}.attention.head_count_kv"), GgufValue::U32(c.num_key_value_heads as u32)),
        (format!("{a}.attention.key_length"), GgufValue::U32(c.head_dim as u32)),
        (format!("{a}.attention.value_length"), GgufValue::U32(c.head_dim as u32)),
        (format!("{a}.attention.layer_norm_rms_epsilon"), GgufValue::F32(c.rms_norm_eps)),
        (format!("{a}.rope.freq_base"), GgufValue::F32(c.rope_theta as f32)),
        (format!("{a}.rope.dimension_count"), GgufValue::U32(c.head_dim as u32)),
        (format!("{a}.vocab_size"), GgufValue::U32(c.vocab_size as u32)),
        ("twindragon.schema_version".into(), GgufValue::U32(1)),
        ("twindragon.activation_qmax".into(), GgufValue::U32(act_qmax)),
        ("twindragon.calibration".into(), GgufValue::Str(meta.calibration.clone())),
        ("twindragon.rht64_sign_mask".into(), GgufValue::U64(meta.rht_sign_mask)),
        ("twindragon.rht64_enabled".into(), GgufValue::Bool(meta.rht_enabled)),
        ("twindragon.tie_word_embeddings".into(), GgufValue::Bool(c.tie_word_embeddings)),
        ("twindragon.norm_topk_prob".into(), GgufValue::Bool(c.norm_topk_prob)),
    ];
    if c.is_moe() {
        kvs.push((format!("{a}.expert_count"), GgufValue::U32(c.num_experts as u32)));
        kvs.push((format!("{a}.expert_used_count"), GgufValue::U32(c.num_experts_per_tok as u32)));
        kvs.push((
            format!("{a}.expert_feed_forward_length"),
            GgufValue::U32(c.moe_intermediate_size as u32),
        ));
    }
    match c.rope_scaling {
        RopeScaling::None => {}
        RopeScaling::Linear { factor } => {
            kvs.push((format!("{a}.rope.scaling.type"), GgufValue::Str("linear".into())));
            kvs.push((format!("{a}.rope.scaling.factor"), GgufValue::F32(factor as f32)));
        }
        RopeScaling::Llama3 {
            factor,
            low_freq_factor,
            high_freq_factor,
            original_max_position_embeddings,
        } => {
            kvs.push(("twindragon.rope_scaling.type".into(), GgufValue::Str("llama3".into())));
            kvs.push(("twindragon.rope_scaling.factor".into(), GgufValue::F64(factor)));
            kvs.push((
                "twindragon.rope_scaling.low_freq_factor".into(),
                GgufValue::F64(low_freq_factor),
            ));
            kvs.push((
                "twindragon.rope_scaling.high_freq_factor".into(),
                GgufValue::F64(high_freq_factor),
            ));
            kvs.push((
                "twindragon.rope_scaling.orig_ctx".into(),
                GgufValue::U32(original_max_position_embeddings as u32),
            ));
        }
        RopeScaling::Proportional {
            partial_rotary_factor,
        } => {
            kvs.push(("twindragon.rope_scaling.type".into(), GgufValue::Str("proportional".into())));
            kvs.push((
                "twindragon.rope_scaling.partial_rotary_factor".into(),
                GgufValue::F64(partial_rotary_factor),
            ));
        }
        RopeScaling::NoPE => {
            kvs.push(("twindragon.rope_scaling.type".into(), GgufValue::Str("nope".into())));
        }
    }
    if let Some(tok) = meta.tokenizer.as_ref() {
        let (mut tokens, merges, mut token_types) = tok.to_gguf_parts();
        let mut scores = if tok.is_sentencepiece() {
            let mut s = tok.scores().to_vec();
            s.resize(tokens.len(), 0.0);
            Some(s)
        } else {
            None
        };
        // Pad vocabulary to `cfg.vocab_size` (matching `llama.cpp`'s `convert_hf_to_gguf.py` for Qwen2/3)
        // so `llama.cpp` / `twindragon.cpp` sees `tokenizer.ggml.tokens.len() == token_embd.weight.ne[1]`.
        while tokens.len() < c.vocab_size {
            let idx = tokens.len();
            tokens.push(format!("[PAD{idx}]"));
            token_types.push(5); // LLAMA_TOKEN_TYPE_UNUSED
            if let Some(ref mut s) = scores {
                s.push(0.0);
            }
        }
        kvs.push(("tokenizer.ggml.model".into(), GgufValue::Str(tok.gguf_model_name().into())));
        if tok.is_sentencepiece() {
            kvs.push(("tokenizer.ggml.tokens".into(), GgufValue::ArrStr(tokens)));
            if let Some(sc) = scores {
                kvs.push(("tokenizer.ggml.scores".into(), GgufValue::ArrF32(sc)));
            }
            kvs.push(("tokenizer.ggml.token_type".into(), GgufValue::ArrI32(token_types)));
            kvs.push(("tokenizer.ggml.add_space_prefix".into(), GgufValue::Bool(tok.add_space_prefix())));
            kvs.push(("tokenizer.ggml.add_bos_token".into(), GgufValue::Bool(tok.add_bos_token())));
        } else {
            let pre = if tok.pre_type().is_empty() { "qwen2" } else { tok.pre_type() };
            kvs.push(("tokenizer.ggml.pre".into(), GgufValue::Str(pre.into())));
            kvs.push(("tokenizer.ggml.tokens".into(), GgufValue::ArrStr(tokens)));
            kvs.push(("tokenizer.ggml.merges".into(), GgufValue::ArrStr(merges)));
            kvs.push(("tokenizer.ggml.token_type".into(), GgufValue::ArrI32(token_types)));
        }
        if let Some(eos) = tok.eos_token_id_primary().or_else(|| tok.eos_token_ids().first().copied()) {
            kvs.push(("tokenizer.ggml.eos_token_id".into(), GgufValue::U32(eos)));
        }
        if let Some(bos) = tok
            .bos_token_id()
            .or_else(|| tok.special_token_id("<|begin_of_text|>"))
            .or_else(|| tok.special_token_id("<s>"))
            .or_else(|| tok.special_token_id("<|endoftext|>"))
        {
            kvs.push(("tokenizer.ggml.bos_token_id".into(), GgufValue::U32(bos)));
        }
        if let Some(unk) = tok.unk_token_id() {
            kvs.push(("tokenizer.ggml.unknown_token_id".into(), GgufValue::U32(unk)));
        }
    }
    let chat_tmpl = meta
        .chat_template
        .as_deref()
        .or_else(|| meta.tokenizer.as_ref().and_then(|t| t.chat_template()));
    if let Some(tmpl) = chat_tmpl {
        kvs.push(("tokenizer.chat_template".into(), GgufValue::Str(tmpl.to_string())));
    }
    kvs
}

/// Streaming seekable GGUF v3 file writer: writes the complete header & tensor directory up front,
/// then writes each tensor directly to its exact aligned offset (zero BF16 staging on disk!).
pub struct GgufStreamWriter {
    file: BufWriter<File>,
    data_start: u64,
    tensors: HashMap<String, GgufTensorDesc>,
    total_size: u64,
    /// Query and key head counts when the file uses llama.cpp's `llama` row order.
    rope_heads: Option<(usize, usize)>,
}

impl GgufStreamWriter {
    pub fn create<P: AsRef<Path>>(
        path: P,
        kvs: &[(String, GgufValue)],
        tensor_specs: Vec<(String, Vec<u64>, GgmlType)>,
    ) -> Result<Self, String> {
        let f = File::create(path).map_err(|e| e.to_string())?;
        let mut w = BufWriter::with_capacity(1 << 20, f);

        w.write_all(GGUF_MAGIC).map_err(|e| e.to_string())?;
        w_u32(&mut w, GGUF_VERSION)?;
        w_u64(&mut w, tensor_specs.len() as u64)?;
        w_u64(&mut w, kvs.len() as u64)?;

        for (k, v) in kvs {
            write_kv(&mut w, k, v)?;
        }

        let mut cur_offset = 0u64;
        let mut descs = Vec::with_capacity(tensor_specs.len());
        let mut map = HashMap::with_capacity(tensor_specs.len());
        for (name, dims, gtype) in tensor_specs {
            let nbytes = gtype.tensor_byte_size(&dims);
            cur_offset = align_up(cur_offset, GGUF_DEFAULT_ALIGNMENT);
            let desc = GgufTensorDesc {
                name: name.clone(),
                dims,
                gtype,
                offset: cur_offset,
                nbytes,
            };
            cur_offset += nbytes as u64;
            descs.push(desc.clone());
            map.insert(name, desc);
        }

        for d in &descs {
            w_str(&mut w, &d.name)?;
            w_u32(&mut w, d.dims.len() as u32)?;
            for &dim in &d.dims {
                w_u64(&mut w, dim)?;
            }
            w_u32(&mut w, d.gtype as u32)?;
            w_u64(&mut w, d.offset)?;
        }

        w.flush().map_err(|e| e.to_string())?;
        let header_end = w.stream_position().map_err(|e| e.to_string())?;
        let data_start = align_up(header_end, GGUF_DEFAULT_ALIGNMENT);
        let pad = (data_start - header_end) as usize;
        if pad > 0 {
            w.write_all(&vec![0u8; pad]).map_err(|e| e.to_string())?;
        }
        let total_size = data_start + cur_offset;

        Ok(Self {
            file: w,
            data_start,
            tensors: map,
            total_size,
            rope_heads: llama_rope_heads(|k| kvs.iter().find(|(n, _)| n == k).map(|(_, v)| v)),
        })
    }

    pub fn write_tensor_bytes(&mut self, name: &str, bytes: &[u8]) -> Result<(), String> {
        let d = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("GGUF writer: undeclared tensor '{name}'"))?;
        if bytes.len() != d.nbytes {
            return Err(format!(
                "GGUF writer: tensor '{name}' byte length mismatch (got {}, expected {})",
                bytes.len(),
                d.nbytes
            ));
        }
        let pos = self.data_start + d.offset;
        self.file
            .seek(SeekFrom::Start(pos))
            .map_err(|e| e.to_string())?;
        self.file.write_all(bytes).map_err(|e| e.to_string())
    }

    pub fn write_f32_tensor(&mut self, name: &str, vals: &[f32]) -> Result<(), String> {
        let mut buf = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        self.write_tensor_bytes(name, &buf)
    }

    /// Encode `w` for tensor `name`, storing it as Q8_0 where the header says so.
    fn encode_for(&self, name: &str, w: &LinearWeight) -> Result<Vec<u8>, String> {
        let bytes = match (self.tensors.get(name).map(|d| d.gtype), w) {
            (Some(GgmlType::Q8_0), LinearWeight::Bf16 { data, .. }) => encode_bf16_to_q8_0(data),
            _ => encode_linear_gguf_bytes(w)?.1,
        };
        match self.rope_heads {
            Some((q, kv)) if is_rope_row_tensor(name) => {
                let heads = if name.ends_with(".attn_q.weight") { q } else { kv };
                Ok(reorder_rope_rows(&bytes, w.rows(), heads, true))
            }
            _ => Ok(bytes),
        }
    }

    pub fn write_linear_tensor(&mut self, name: &str, w: &LinearWeight) -> Result<(), String> {
        let bytes = self.encode_for(name, w)?;
        self.write_tensor_bytes(name, &bytes)
    }

    /// Write a single expert slice `e_idx` inside a stacked 3D MoE tensor `[cols, rows, num_experts]`.
    pub fn write_expert_slice(
        &mut self,
        name: &str,
        e_idx: usize,
        w: &LinearWeight,
    ) -> Result<(), String> {
        let bytes = self.encode_for(name, w)?;
        let d = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("GGUF writer: undeclared MoE tensor '{name}'"))?;
        let slice_off = (e_idx as u64) * (bytes.len() as u64);
        if slice_off + bytes.len() as u64 > d.nbytes as u64 {
            return Err(format!(
                "GGUF writer: MoE tensor '{name}' expert {e_idx} out of bounds"
            ));
        }
        self.file
            .seek(SeekFrom::Start(self.data_start + d.offset + slice_off))
            .map_err(|e| e.to_string())?;
        self.file.write_all(&bytes).map_err(|e| e.to_string())
    }

    /// Write the rotary scaling as llama.cpp expects it, if the model has one.
    pub fn write_rope_freqs(&mut self, cfg: &ModelConfig) -> Result<(), String> {
        match llama3_rope_factors(cfg) {
            Some(f) => self.write_f32_tensor("rope_freqs.weight", &f),
            None => Ok(()),
        }
    }

    pub fn finish(mut self) -> Result<u64, String> {
        self.file.flush().map_err(|e| e.to_string())?;
        let end = self.file.seek(SeekFrom::End(0)).map_err(|e| e.to_string())?;
        if end < self.total_size {
            let pad = (self.total_size - end) as usize;
            self.file
                .write_all(&vec![0u8; pad])
                .map_err(|e| e.to_string())?;
            self.file.flush().map_err(|e| e.to_string())?;
        }
        Ok(self.total_size.max(end))
    }
}

/// The weight type each kind of tensor gets under a profile. `td_recipes` in `twindragon.cpp`
/// (`src/llama-quant.cpp`) is the counterpart: a profile must mean the same in both, so change them together.
///
/// Predict the exact `GgmlType` produced by `RuntimeModel::quantize_bf16_linear_ex(..., canonical_rht64 = true)`
/// for a given `(profile, is_sensitive, is_expert_gu, is_expert_down)` so streaming GGUF writers can
/// emit the exact header before downloading or quantizing a single layer!
pub fn profile_ggml_type(
    profile: QuantProfile,
    is_sensitive: bool,
    is_expert_gu: bool,
    is_expert_down: bool,
) -> GgmlType {
    match profile {
        QuantProfile::Bf16 => GgmlType::Bf16,
        QuantProfile::Q4KM => {
            if is_sensitive {
                GgmlType::Q6K
            } else {
                GgmlType::Q4K
            }
        }
        QuantProfile::H4DotA7 | QuantProfile::H4DotA8 | QuantProfile::H4DotM | QuantProfile::H4Nested => GgmlType::TdH4,
        QuantProfile::H45DotM | QuantProfile::H45DotMPlus => {
            if is_sensitive { GgmlType::TdH5 } else { GgmlType::TdH4 }
        }
        QuantProfile::H5Dot => GgmlType::TdH5,
        QuantProfile::H3Dot | QuantProfile::H3DotG32 => GgmlType::TdH3,
        QuantProfile::H23Dot => if is_sensitive { GgmlType::TdH3 } else { GgmlType::TdH2 },
        QuantProfile::H2Dot | QuantProfile::H2DotG32 => GgmlType::TdH2,
        QuantProfile::MoeH4 | QuantProfile::MoeH4Nested => {
            if is_expert_gu || is_expert_down { GgmlType::TdH4 } else { GgmlType::TdH5 }
        }
        QuantProfile::MoeH34 => {
            if is_expert_gu {
                GgmlType::TdH3
            } else if is_expert_down {
                GgmlType::TdH4
            } else {
                GgmlType::TdH5
            }
        }
        QuantProfile::MoeH3 | QuantProfile::MoeH3G32 => {
            if is_expert_gu || is_expert_down { GgmlType::TdH3 } else { GgmlType::TdH5 }
        }
        QuantProfile::MoeH23 => {
            if is_expert_gu {
                GgmlType::TdH2
            } else if is_expert_down {
                GgmlType::TdH3
            } else {
                GgmlType::TdH5
            }
        }
        QuantProfile::MoeH2 => {
            if is_expert_gu || is_expert_down { GgmlType::TdH2 } else { GgmlType::TdH5 }
        }
        QuantProfile::MoeH12 => {
            if is_expert_gu {
                GgmlType::TdH1
            } else if is_expert_down {
                GgmlType::TdH2
            } else {
                GgmlType::TdH5
            }
        }
        QuantProfile::MoeH1 => {
            if is_expert_gu || is_expert_down { GgmlType::TdH1 } else { GgmlType::TdH5 }
        }
        QuantProfile::MoeH34A4 => {
            if is_expert_gu { GgmlType::TdH3 } else { GgmlType::TdH4 }
        }
        QuantProfile::MoeH23A4 => {
            if is_expert_gu {
                GgmlType::TdH2
            } else if is_expert_down {
                GgmlType::TdH3
            } else {
                GgmlType::TdH4
            }
        }
        QuantProfile::H4ZeroMulA6 | QuantProfile::H4ZeroMulA8 => GgmlType::TdH4,
        QuantProfile::H3ZeroMulA6 => GgmlType::TdH3,
        QuantProfile::H2ZeroMulA6 => GgmlType::TdH2,
        QuantProfile::H1Dot => GgmlType::TdH1,
        QuantProfile::Td24 => GgmlType::TdF24,
        QuantProfile::Td600 => GgmlType::TdF600,
        QuantProfile::MoeTd24 => {
            if is_expert_gu || is_expert_down { GgmlType::TdF24 } else { GgmlType::TdH5 }
        }
        QuantProfile::MoeTd600 => {
            if is_expert_gu || is_expert_down { GgmlType::TdF600 } else { GgmlType::TdH5 }
        }
        QuantProfile::C2gO15Dot => GgmlType::TdC2gO15,
        QuantProfile::C3gO15Dot => GgmlType::TdC3gO15,
        QuantProfile::MoeC2gO15 => {
            if is_expert_gu || is_expert_down { GgmlType::TdC2gO15 } else { GgmlType::TdH5 }
        }
        QuantProfile::MoeC3gO15 => {
            if is_expert_gu || is_expert_down { GgmlType::TdC3gO15 } else { GgmlType::TdH5 }
        }
    }
}

/// The type of `output.weight`, or of `token_embd.weight` when it is tied: H4 for the all-H4 and
/// H4-attention profiles, H5 for every other Twindragon profile.
pub fn profile_lm_head_ggml_type(profile: QuantProfile) -> GgmlType {
    match profile {
        QuantProfile::Bf16 => GgmlType::Bf16,
        QuantProfile::Q4KM => GgmlType::Q6K,
        QuantProfile::H4DotA7
        | QuantProfile::H4DotA8
        | QuantProfile::H4DotM
        | QuantProfile::H4Nested
        | QuantProfile::H4ZeroMulA6
        | QuantProfile::H4ZeroMulA8
        | QuantProfile::H3ZeroMulA6
        | QuantProfile::H2ZeroMulA6
        | QuantProfile::MoeH34A4
        | QuantProfile::MoeH23A4 => GgmlType::TdH4,
        _ => GgmlType::TdH5,
    }
}

/// Build the full ordered GGUF tensor specification table for a model given its config & feature flags.
pub fn plan_gguf_tensors(
    cfg: &ModelConfig,
    profile: QuantProfile,
    has_separate_lm_head: bool,
    has_qk_norm: bool,
    has_qkv_bias: bool,
    shared_expert_inter: Option<usize>,
    has_shared_expert_gate: bool,
) -> Vec<(String, Vec<u64>, GgmlType)> {
    let mut specs = Vec::new();
    let d = cfg.hidden_size as u64;
    let v = cfg.vocab_size as u64;
    let q_dim = (cfg.num_attention_heads * cfg.head_dim) as u64;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as u64;
    let lm_t = profile_lm_head_ggml_type(profile);

    if has_separate_lm_head {
        specs.push(("token_embd.weight".into(), vec![d, v], GgmlType::Bf16));
        specs.push(("output.weight".into(), vec![d, v], lm_t));
    } else {
        specs.push(("token_embd.weight".into(), vec![d, v], lm_t));
    }
    specs.push(("output_norm.weight".into(), vec![d], GgmlType::F32));

    for l in 0..cfg.num_hidden_layers {
        let sensitive_down = if profile == QuantProfile::H45DotMPlus {
            true
        } else {
            l % 2 == 0 || l < cfg.num_hidden_layers / 8 || l >= 7 * cfg.num_hidden_layers / 8
        };
        let t_qko = profile_ggml_type(profile, false, false, false);
        let t_v = profile_ggml_type(profile, sensitive_down, false, false);

        specs.push((format!("blk.{l}.attn_norm.weight"), vec![d], GgmlType::F32));
        specs.push((format!("blk.{l}.ffn_norm.weight"), vec![d], GgmlType::F32));
        if has_qk_norm {
            // the norms span all heads in OLMoE and one head in Qwen3
            let all = cfg.is_moe() && !cfg.norm_topk_prob;
            let (qn, kn) = if all { (q_dim, kv_dim) } else { (cfg.head_dim as u64, cfg.head_dim as u64) };
            specs.push((format!("blk.{l}.attn_q_norm.weight"), vec![qn], GgmlType::F32));
            specs.push((format!("blk.{l}.attn_k_norm.weight"), vec![kn], GgmlType::F32));
        }
        specs.push((format!("blk.{l}.attn_q.weight"), vec![d, q_dim], t_qko));
        specs.push((format!("blk.{l}.attn_k.weight"), vec![d, kv_dim], t_qko));
        specs.push((format!("blk.{l}.attn_v.weight"), vec![d, kv_dim], t_v));
        specs.push((format!("blk.{l}.attn_output.weight"), vec![q_dim, d], t_qko));
        if has_qkv_bias {
            specs.push((format!("blk.{l}.attn_q.bias"), vec![q_dim], GgmlType::F32));
            specs.push((format!("blk.{l}.attn_k.bias"), vec![kv_dim], GgmlType::F32));
            specs.push((format!("blk.{l}.attn_v.bias"), vec![kv_dim], GgmlType::F32));
        }
        if cfg.is_moe() {
            let n_exp = cfg.num_experts as u64;
            let inter = cfg.expert_inter() as u64;
            let t_gu = profile_ggml_type(profile, false, true, false);
            let t_dn = profile_ggml_type(profile, sensitive_down, false, true);
            specs.push((format!("blk.{l}.ffn_gate_inp.weight"), vec![d, n_exp], GgmlType::F32));
            specs.push((format!("blk.{l}.ffn_gate_exps.weight"), vec![d, inter, n_exp], t_gu));
            specs.push((format!("blk.{l}.ffn_up_exps.weight"), vec![d, inter, n_exp], t_gu));
            specs.push((format!("blk.{l}.ffn_down_exps.weight"), vec![inter, d, n_exp], t_dn));
            if let Some(sh_inter) = shared_expert_inter {
                let si = sh_inter as u64;
                let t_sh = profile_ggml_type(profile, true, false, false);
                specs.push((format!("blk.{l}.ffn_gate_shexp.weight"), vec![d, si], t_sh));
                specs.push((format!("blk.{l}.ffn_up_shexp.weight"), vec![d, si], t_sh));
                specs.push((format!("blk.{l}.ffn_down_shexp.weight"), vec![si, d], t_sh));
                if has_shared_expert_gate {
                    specs.push((format!("blk.{l}.ffn_gate_inp_shexp.weight"), vec![d], GgmlType::F32));
                }
            }
        } else {
            let inter = cfg.intermediate_size as u64;
            let t_gu = profile_ggml_type(profile, false, false, false);
            let t_dn = profile_ggml_type(profile, sensitive_down, false, false);
            specs.push((format!("blk.{l}.ffn_gate.weight"), vec![d, inter], t_gu));
            specs.push((format!("blk.{l}.ffn_up.weight"), vec![d, inter], t_gu));
            specs.push((format!("blk.{l}.ffn_down.weight"), vec![inter, d], t_dn));
        }
    }
    if llama3_rope_factors(cfg).is_some() {
        specs.push(("rope_freqs.weight".into(), vec![cfg.head_dim as u64 / 2], GgmlType::F32));
    }
    // rows that do not divide into 256-weight blocks are stored as Q8_0, as twindragon.cpp does
    for (_, dims, t) in specs.iter_mut() {
        if t.td_k_bits().is_some() && dims[0] % 256 != 0 {
            *t = GgmlType::Q8_0;
        }
    }
    specs
}

/// Write a quantized `TransformerLayer` into an open `GgufStreamWriter` at layer index `l`.
pub fn write_layer_to_gguf(
    w: &mut GgufStreamWriter,
    l: usize,
    layer: &TransformerLayer,
) -> Result<(), String> {
    w.write_f32_tensor(&format!("blk.{l}.attn_norm.weight"), &layer.input_norm)?;
    w.write_f32_tensor(&format!("blk.{l}.ffn_norm.weight"), &layer.post_attn_norm)?;
    if let Some(qn) = layer.q_norm.as_ref() {
        w.write_f32_tensor(&format!("blk.{l}.attn_q_norm.weight"), qn)?;
    }
    if let Some(kn) = layer.k_norm.as_ref() {
        w.write_f32_tensor(&format!("blk.{l}.attn_k_norm.weight"), kn)?;
    }
    w.write_linear_tensor(&format!("blk.{l}.attn_q.weight"), &layer.q_proj)?;
    w.write_linear_tensor(&format!("blk.{l}.attn_k.weight"), &layer.k_proj)?;
    w.write_linear_tensor(&format!("blk.{l}.attn_v.weight"), &layer.v_proj)?;
    w.write_linear_tensor(&format!("blk.{l}.attn_output.weight"), &layer.o_proj)?;
    if let Some(qb) = layer.q_bias.as_ref() {
        w.write_f32_tensor(&format!("blk.{l}.attn_q.bias"), qb)?;
    }
    if let Some(kb) = layer.k_bias.as_ref() {
        w.write_f32_tensor(&format!("blk.{l}.attn_k.bias"), kb)?;
    }
    if let Some(vb) = layer.v_bias.as_ref() {
        w.write_f32_tensor(&format!("blk.{l}.attn_v.bias"), vb)?;
    }
    match &layer.mlp {
        LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
            w.write_linear_tensor(&format!("blk.{l}.ffn_gate.weight"), gate_proj)?;
            w.write_linear_tensor(&format!("blk.{l}.ffn_up.weight"), up_proj)?;
            w.write_linear_tensor(&format!("blk.{l}.ffn_down.weight"), down_proj)?;
        }
        LayerMlp::Moe(moe) => {
            w.write_f32_tensor(&format!("blk.{l}.ffn_gate_inp.weight"), &moe.router_gate)?;
            let g_name = format!("blk.{l}.ffn_gate_exps.weight");
            let u_name = format!("blk.{l}.ffn_up_exps.weight");
            let d_name = format!("blk.{l}.ffn_down_exps.weight");
            for (e_idx, exp) in moe.experts.iter().enumerate() {
                w.write_expert_slice(&g_name, e_idx, &exp.gate_proj)?;
                w.write_expert_slice(&u_name, e_idx, &exp.up_proj)?;
                w.write_expert_slice(&d_name, e_idx, &exp.down_proj)?;
            }
            if let Some(sh) = moe.shared_expert.as_ref() {
                w.write_linear_tensor(&format!("blk.{l}.ffn_gate_shexp.weight"), &sh.gate_proj)?;
                w.write_linear_tensor(&format!("blk.{l}.ffn_up_shexp.weight"), &sh.up_proj)?;
                w.write_linear_tensor(&format!("blk.{l}.ffn_down_shexp.weight"), &sh.down_proj)?;
            }
            if let Some(sg) = moe.shared_expert_gate.as_ref() {
                w.write_f32_tensor(&format!("blk.{l}.ffn_gate_inp_shexp.weight"), sg)?;
            }
        }
    }
    Ok(())
}

/// Save an in-memory `RuntimeModel` directly to a Twindragon-GGUF (v3) file.
pub fn save_gguf<P: AsRef<Path>>(
    model: &RuntimeModel,
    path: P,
    tokenizer: Option<BpeTokenizer>,
    chat_template: Option<String>,
) -> Result<u64, String> {
    let has_qk_norm = model.layers.first().map(|l| l.q_norm.is_some()).unwrap_or(false);
    let has_qkv_bias = model.layers.first().map(|l| l.q_bias.is_some()).unwrap_or(false);
    let arch = infer_gguf_arch(&model.cfg, has_qk_norm, has_qkv_bias);

    // Inspect body RHT flag & file_type from layer 0 q_proj
    let (rht_enabled, file_type) = match model.layers.first().map(|l| &l.q_proj) {
        Some(LinearWeight::HTwistDot { mat, .. }) => {
            let ft = match mat.mat.k_bits {
                1 => 144,
                K_BITS_F24 => 145,
                K_BITS_F600 => 146,
                2 => 147,
                3 => 148,
                4 => 149,
                5 => 150,
                K_BITS_C2G_O15 => 154,
                K_BITS_C3G_O15 => 155,
                _ => 149,
            };
            (mat.rht_signs.is_some(), ft)
        }
        Some(LinearWeight::Q4K(_)) => (false, 15),
        Some(LinearWeight::Bf16 { .. }) => (false, 32),
        _ => (true, 149),
    };

    let mut specs: Vec<(String, Vec<u64>, GgmlType)> = Vec::new();
    let d = model.cfg.hidden_size as u64;
    let v = model.cfg.vocab_size as u64;
    let lm_t = linear_ggml_type(&model.lm_head)?;

    let write_separate_emb = model.embed_bf16.is_some() && !model.cfg.tie_word_embeddings;
    if write_separate_emb {
        specs.push(("token_embd.weight".into(), vec![d, v], GgmlType::Bf16));
        specs.push(("output.weight".into(), vec![d, v], lm_t));
    } else {
        specs.push(("token_embd.weight".into(), vec![d, v], lm_t));
    }
    specs.push(("output_norm.weight".into(), vec![d], GgmlType::F32));

    for (l, layer) in model.layers.iter().enumerate() {
        specs.push((format!("blk.{l}.attn_norm.weight"), vec![layer.input_norm.len() as u64], GgmlType::F32));
        specs.push((format!("blk.{l}.ffn_norm.weight"), vec![layer.post_attn_norm.len() as u64], GgmlType::F32));
        if let Some(qn) = layer.q_norm.as_ref() {
            specs.push((format!("blk.{l}.attn_q_norm.weight"), vec![qn.len() as u64], GgmlType::F32));
        }
        if let Some(kn) = layer.k_norm.as_ref() {
            specs.push((format!("blk.{l}.attn_k_norm.weight"), vec![kn.len() as u64], GgmlType::F32));
        }
        specs.push((
            format!("blk.{l}.attn_q.weight"),
            vec![layer.q_proj.cols() as u64, layer.q_proj.rows() as u64],
            linear_ggml_type(&layer.q_proj)?,
        ));
        specs.push((
            format!("blk.{l}.attn_k.weight"),
            vec![layer.k_proj.cols() as u64, layer.k_proj.rows() as u64],
            linear_ggml_type(&layer.k_proj)?,
        ));
        specs.push((
            format!("blk.{l}.attn_v.weight"),
            vec![layer.v_proj.cols() as u64, layer.v_proj.rows() as u64],
            linear_ggml_type(&layer.v_proj)?,
        ));
        specs.push((
            format!("blk.{l}.attn_output.weight"),
            vec![layer.o_proj.cols() as u64, layer.o_proj.rows() as u64],
            linear_ggml_type(&layer.o_proj)?,
        ));
        if let Some(qb) = layer.q_bias.as_ref() {
            specs.push((format!("blk.{l}.attn_q.bias"), vec![qb.len() as u64], GgmlType::F32));
        }
        if let Some(kb) = layer.k_bias.as_ref() {
            specs.push((format!("blk.{l}.attn_k.bias"), vec![kb.len() as u64], GgmlType::F32));
        }
        if let Some(vb) = layer.v_bias.as_ref() {
            specs.push((format!("blk.{l}.attn_v.bias"), vec![vb.len() as u64], GgmlType::F32));
        }
        match &layer.mlp {
            LayerMlp::Dense { gate_proj, up_proj, down_proj } => {
                specs.push((
                    format!("blk.{l}.ffn_gate.weight"),
                    vec![gate_proj.cols() as u64, gate_proj.rows() as u64],
                    linear_ggml_type(gate_proj)?,
                ));
                specs.push((
                    format!("blk.{l}.ffn_up.weight"),
                    vec![up_proj.cols() as u64, up_proj.rows() as u64],
                    linear_ggml_type(up_proj)?,
                ));
                specs.push((
                    format!("blk.{l}.ffn_down.weight"),
                    vec![down_proj.cols() as u64, down_proj.rows() as u64],
                    linear_ggml_type(down_proj)?,
                ));
            }
            LayerMlp::Moe(moe) => {
                let n_exp = moe.experts.len() as u64;
                let e0 = &moe.experts[0];
                specs.push((
                    format!("blk.{l}.ffn_gate_inp.weight"),
                    vec![model.cfg.hidden_size as u64, n_exp],
                    GgmlType::F32,
                ));
                specs.push((
                    format!("blk.{l}.ffn_gate_exps.weight"),
                    vec![e0.gate_proj.cols() as u64, e0.gate_proj.rows() as u64, n_exp],
                    linear_ggml_type(&e0.gate_proj)?,
                ));
                specs.push((
                    format!("blk.{l}.ffn_up_exps.weight"),
                    vec![e0.up_proj.cols() as u64, e0.up_proj.rows() as u64, n_exp],
                    linear_ggml_type(&e0.up_proj)?,
                ));
                specs.push((
                    format!("blk.{l}.ffn_down_exps.weight"),
                    vec![e0.down_proj.cols() as u64, e0.down_proj.rows() as u64, n_exp],
                    linear_ggml_type(&e0.down_proj)?,
                ));
                if let Some(sh) = moe.shared_expert.as_ref() {
                    specs.push((
                        format!("blk.{l}.ffn_gate_shexp.weight"),
                        vec![sh.gate_proj.cols() as u64, sh.gate_proj.rows() as u64],
                        linear_ggml_type(&sh.gate_proj)?,
                    ));
                    specs.push((
                        format!("blk.{l}.ffn_up_shexp.weight"),
                        vec![sh.up_proj.cols() as u64, sh.up_proj.rows() as u64],
                        linear_ggml_type(&sh.up_proj)?,
                    ));
                    specs.push((
                        format!("blk.{l}.ffn_down_shexp.weight"),
                        vec![sh.down_proj.cols() as u64, sh.down_proj.rows() as u64],
                        linear_ggml_type(&sh.down_proj)?,
                    ));
                }
                if let Some(sg) = moe.shared_expert_gate.as_ref() {
                    specs.push((
                        format!("blk.{l}.ffn_gate_inp_shexp.weight"),
                        vec![sg.len() as u64],
                        GgmlType::F32,
                    ));
                }
            }
        }
    }

    if llama3_rope_factors(&model.cfg).is_some() {
        specs.push(("rope_freqs.weight".into(), vec![model.cfg.head_dim as u64 / 2], GgmlType::F32));
    }

    let activation_qmax = if let Some(q) = model.cfg.activation_qmax {
        crate::engine::validate_activation_qmax(q)?
    } else {
        match model.effective_act_qmax() {
            63 => 63,
            127 => 127,
            _ => crate::engine::DEFAULT_ACTIVATION_QMAX,
        }
    };
    let meta = GgufModelMetadata {
        arch,
        name: path
            .as_ref()
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("twindragon")
            .to_string(),
        file_type,
        cfg: model.cfg.clone(),
        rht_sign_mask: TD_RHT64_SIGN_MASK,
        rht_enabled,
        activation_qmax,
        calibration: "zero-cal".to_string(),
        tokenizer,
        chat_template,
    };
    let kvs = build_gguf_kvs(&meta);
    let mut writer = GgufStreamWriter::create(path, &kvs, specs)?;
    writer.write_rope_freqs(&model.cfg)?;

    if write_separate_emb {
        let emb = model.embed_bf16.as_ref().unwrap();
        let mut buf = Vec::with_capacity(emb.len() * 2);
        for &b in emb {
            buf.extend_from_slice(&b.to_le_bytes());
        }
        writer.write_tensor_bytes("token_embd.weight", &buf)?;
        writer.write_linear_tensor("output.weight", &model.lm_head)?;
    } else {
        writer.write_linear_tensor("token_embd.weight", &model.lm_head)?;
    }
    writer.write_f32_tensor("output_norm.weight", &model.final_norm)?;

    for (l, layer) in model.layers.iter().enumerate() {
        write_layer_to_gguf(&mut writer, l, layer)?;
    }
    writer.finish()
}

/// Streaming low-RAM layer-by-layer quantizer from a HuggingFace Safetensors directory directly
/// into a Twindragon-GGUF (v3) file — holds only ONE layer in RAM at a time and embeds the
/// HuggingFace tokenizer + chat template when present.
/// When `imatrix` is `None`, performs zero-calibration (data-free) PTQ; when `Some`, applies
/// imatrix-weighted scale calibration and records `twindragon.calibration = "imatrix"`.
pub fn quantize_hf_streaming_to_gguf<P1: AsRef<Path>, P2: AsRef<Path>>(
    hf_dir: P1,
    out_path: P2,
    profile: QuantProfile,
    num_threads: usize,
) -> Result<(usize, usize, usize), String> {
    quantize_hf_streaming_to_gguf_ex(hf_dir, out_path, profile, None, None, num_threads)
}

pub fn quantize_hf_streaming_to_gguf_with_imatrix<P1: AsRef<Path>, P2: AsRef<Path>>(
    hf_dir: P1,
    out_path: P2,
    profile: QuantProfile,
    imatrix: Option<&ImatrixTable>,
    num_threads: usize,
) -> Result<(usize, usize, usize), String> {
    quantize_hf_streaming_to_gguf_ex(hf_dir, out_path, profile, imatrix, None, num_threads)
}

pub fn quantize_hf_streaming_to_gguf_ex<P1: AsRef<Path>, P2: AsRef<Path>>(
    hf_dir: P1,
    out_path: P2,
    profile: QuantProfile,
    imatrix: Option<&ImatrixTable>,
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

    let has_separate_lm_head = !cfg.tie_word_embeddings && reader.contains("lm_head.weight");
    let has_qk_norm = reader.contains("model.layers.0.self_attn.q_norm.weight");
    let has_qkv_bias = reader.contains("model.layers.0.self_attn.q_proj.bias");
    let shared_expert_inter = reader
        .shape("model.layers.0.mlp.shared_expert.gate_proj.weight")
        .map(|s| s[0]);
    let has_shared_expert_gate = reader.contains("model.layers.0.mlp.shared_expert_gate.weight");

    let arch = infer_gguf_arch(&cfg, has_qk_norm, has_qkv_bias);
    let (tokenizer, chat_template) = load_optional_tokenizer_and_template(dir);
    let specs = plan_gguf_tensors(
        &cfg,
        profile,
        has_separate_lm_head,
        has_qk_norm,
        has_qkv_bias,
        shared_expert_inter,
        has_shared_expert_gate,
    );
    let meta = GgufModelMetadata {
        arch,
        name: dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("twindragon")
            .to_string(),
        file_type: ggml_ftype_for_profile(profile),
        cfg: cfg.clone(),
        rht_sign_mask: TD_RHT64_SIGN_MASK,
        rht_enabled: true,
        activation_qmax: act_qmax,
        calibration: if imatrix.is_some() { "imatrix" } else { "zero-cal" }.to_string(),
        tokenizer,
        chat_template,
    };
    let kvs = build_gguf_kvs(&meta);
    let mut writer = GgufStreamWriter::create(&out_path, &kvs, specs)?;
    writer.write_rope_freqs(&cfg)?;

    let embed_raw = reader.read_bf16_raw("model.embed_tokens.weight")?;
    let final_norm = reader.read_f32("model.norm.weight")?;
    if has_separate_lm_head {
        let mut emb_bytes = Vec::with_capacity(embed_raw.len() * 2);
        for &b in &embed_raw {
            emb_bytes.extend_from_slice(&b.to_le_bytes());
        }
        writer.write_tensor_bytes("token_embd.weight", &emb_bytes)?;
        drop(embed_raw);
        drop(emb_bytes);

        let head_raw = reader.read_bf16_raw("lm_head.weight")?;
        let lm_bf16 = LinearWeight::Bf16 {
            rows: cfg.vocab_size,
            cols: cfg.hidden_size,
            data: head_raw,
        };
        let lm_imp = imatrix.and_then(|im| im.lookup_2d("output.weight", "lm_head.weight", cfg.hidden_size));
        let lm_head = RuntimeModel::quantize_lm_head_bf16_ex_imatrix(
            &lm_bf16, profile, true, lm_imp, num_threads,
        );
        writer.write_linear_tensor("output.weight", &lm_head)?;
    } else {
        let lm_bf16 = LinearWeight::Bf16 {
            rows: cfg.vocab_size,
            cols: cfg.hidden_size,
            data: embed_raw,
        };
        let lm_imp = imatrix.and_then(|im| {
            im.lookup_2d("token_embd.weight", "model.embed_tokens.weight", cfg.hidden_size)
        });
        let lm_head = RuntimeModel::quantize_lm_head_bf16_ex_imatrix(
            &lm_bf16, profile, true, lm_imp, num_threads,
        );
        writer.write_linear_tensor("token_embd.weight", &lm_head)?;
    }
    writer.write_f32_tensor("output_norm.weight", &final_norm)?;
    drop(final_norm);

    let mut body_bytes = 0usize;
    let mut body_weights = 0usize;
    let mut active_bytes = 0usize;
    for l in 0..cfg.num_hidden_layers {
        let t_l = std::time::Instant::now();
        let raw_layer = RuntimeModel::load_hf_layer_bf16(&reader, &cfg, l)?;
        let q_layer = if profile == QuantProfile::Bf16 {
            raw_layer
        } else {
            RuntimeModel::quantize_layer_bf16_ex_imatrix(
                &raw_layer,
                l,
                cfg.num_hidden_layers,
                profile,
                true,
                imatrix,
                num_threads,
            )
        };
        body_bytes += q_layer.body_bytes();
        body_weights += q_layer.body_weights();
        active_bytes += q_layer.active_body_bytes();
        write_layer_to_gguf(&mut writer, l, &q_layer)?;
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
    writer.finish()?;
    Ok((body_bytes, body_weights, active_bytes))
}

// ============================================================================
// Importance Matrix Loader (`llama.cpp` GGUF `.imatrix` & legacy `.dat`)
// ============================================================================

/// Precomputed per-tensor diagonal importance matrix (`E[x_j^2]`), loadable from either
/// modern `llama.cpp` GGUF imatrix files (`<name>.in_sum2` + `<name>.counts`) or legacy `.dat` files.
#[derive(Clone, Debug, Default)]
pub struct ImatrixTable {
    /// Map from tensor name (GGUF or HF) to normalized per-channel importance values (`f64`).
    /// For 3D stacked MoE tensors (`blk.{l}.ffn_*_exps.weight`), length is `num_experts * cols`.
    pub entries: HashMap<String, Vec<f64>>,
}

impl ImatrixTable {
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Load an imatrix file from disk (auto-detects GGUF vs legacy binary `.dat` by magic bytes).
    pub fn load_file<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let p = path.as_ref();
        let mut f = File::open(p).map_err(|e| format!("open imatrix {}: {e}", p.display()))?;
        let mut magic = [0u8; 4];
        f.read_exact(&mut magic).map_err(|e| e.to_string())?;
        drop(f);
        if &magic == GGUF_MAGIC {
            Self::load_gguf_imatrix(p)
        } else {
            Self::load_legacy_dat(p)
        }
    }

    /// Parse a modern `llama.cpp` GGUF imatrix file (`<tensor>.in_sum2` + `<tensor>.counts`).
    fn load_gguf_imatrix(path: &Path) -> Result<Self, String> {
        let mut r = GgufReader::open(path)?;
        let names: Vec<String> = r.tensors.keys().cloned().collect();
        let mut entries = HashMap::new();
        for tname in &names {
            let Some(base) = tname.strip_suffix(".in_sum2") else {
                continue;
            };
            let sums = r.read_f32_vec(tname)?;
            if sums.is_empty() {
                continue;
            }
            let counts_name = format!("{base}.counts");
            let counts = if r.contains(&counts_name) {
                r.read_f32_vec(&counts_name)?
            } else {
                vec![1.0f32]
            };
            let ncounts = counts.len().max(1);
            let ne0 = sums.len() / ncounts;
            if ne0 == 0 {
                continue;
            }
            // f32 division, and 1 for a channel that was never seen, as in twindragon.cpp
            let mut vals = vec![1.0f64; sums.len()];
            for c in 0..ncounts {
                let cnt = counts.get(c).copied().unwrap_or(1.0);
                if cnt > 0.0 {
                    for j in 0..ne0 {
                        vals[c * ne0 + j] = ((sums[c * ne0 + j] / cnt) as f64).max(1e-12);
                    }
                }
            }
            entries.insert(base.to_string(), vals);
        }
        if entries.is_empty() {
            return Err(format!("GGUF imatrix {} contained no *.in_sum2 tensors", path.display()));
        }
        Ok(Self { entries })
    }

    /// Parse a legacy `llama.cpp` binary `.dat` imatrix file.
    fn load_legacy_dat(path: &Path) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        let mut r = BufReader::new(f);
        let n_entries = r_i32(&mut r)?;
        if n_entries <= 0 || n_entries > 1_000_000 {
            return Err(format!("invalid legacy imatrix entry count {n_entries}"));
        }
        let mut entries = HashMap::with_capacity(n_entries as usize);
        for _ in 0..n_entries {
            let len = r_i32(&mut r)? as usize;
            let mut nbuf = vec![0u8; len];
            r.read_exact(&mut nbuf).map_err(|e| e.to_string())?;
            let name = String::from_utf8_lossy(&nbuf).into_owned();
            let ncall = r_i32(&mut r)?;
            let nval = r_i32(&mut r)? as usize;
            if nval == 0 {
                continue;
            }
            let denom = if ncall > 0 { ncall as f64 } else { 1.0 };
            let mut raw = vec![0u8; nval * 4];
            r.read_exact(&mut raw).map_err(|e| e.to_string())?;
            let mut vals = Vec::with_capacity(nval);
            for ch in raw.chunks_exact(4) {
                let s = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64;
                vals.push((s / denom).max(1e-12));
            }
            entries.insert(name, vals);
        }
        Ok(Self { entries })
    }

    /// Look up a 2D weight tensor's diagonal importance vector by GGUF name or HF name.
    pub fn lookup_2d(&self, gguf_name: &str, hf_name: &str, cols: usize) -> Option<&[f64]> {
        for key in [gguf_name, hf_name] {
            if let Some(v) = self.entries.get(key) {
                if v.len() == cols {
                    return Some(v.as_slice());
                }
            }
        }
        None
    }

    /// Look up expert `e_idx`'s diagonal importance vector (supports stacked 3D GGUF
    /// `blk.{l}.ffn_{kind}_exps.weight` as well as per-expert GGUF or HF names).
    pub fn lookup_moe_expert(
        &self,
        l: usize,
        e_idx: usize,
        gguf_kind: &str,
        hf_kind: &str,
        cols: usize,
    ) -> Option<&[f64]> {
        let stacked = format!("blk.{l}.ffn_{gguf_kind}_exps.weight");
        if let Some(v) = self.entries.get(&stacked) {
            let start = e_idx * cols;
            if start + cols <= v.len() {
                return Some(&v[start..start + cols]);
            }
        }
        let per_exp_gguf = format!("blk.{l}.ffn_{gguf_kind}.{e_idx}.weight");
        let per_exp_hf = format!("model.layers.{l}.mlp.experts.{e_idx}.{hf_kind}.weight");
        self.lookup_2d(&per_exp_gguf, &per_exp_hf, cols)
    }
}

/// Read the `twindragon.calibration` metadata string from a GGUF file (`"zero-cal"` or `"imatrix"`).
pub fn read_gguf_calibration<P: AsRef<Path>>(path: P) -> Result<Option<String>, String> {
    let r = GgufReader::open(path)?;
    Ok(r.kvs
        .get("twindragon.calibration")
        .and_then(|v| v.as_str())
        .map(|s| s.to_string()))
}

// ============================================================================
// GGUF v3 Reader (supports both `twindragon.cpp` and `twindragon-runtime` GGUFs)
// ============================================================================

struct GgufReader {
    file: BufReader<File>,
    kvs: HashMap<String, GgufValue>,
    tensors: HashMap<String, GgufTensorDesc>,
    data_start: u64,
}

impl GgufReader {
    fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let f = File::open(path).map_err(|e| e.to_string())?;
        let mut r = BufReader::with_capacity(1 << 20, f);
        let mut magic = [0u8; 4];
        r.read_exact(&mut magic).map_err(|e| e.to_string())?;
        if &magic != GGUF_MAGIC {
            return Err("invalid GGUF file magic".to_string());
        }
        let version = r_u32(&mut r)?;
        if version < 2 || version > 3 {
            return Err(format!("unsupported GGUF version {version} (expected 2 or 3)"));
        }
        let n_tensors = r_u64(&mut r)? as usize;
        let n_kv = r_u64(&mut r)? as usize;

        let mut kvs = HashMap::with_capacity(n_kv);
        for _ in 0..n_kv {
            let key = r_str(&mut r)?;
            let vtype = r_u32(&mut r)?;
            let val = read_value(&mut r, vtype)?;
            kvs.insert(key, val);
        }

        let alignment = kvs
            .get("general.alignment")
            .and_then(|v| v.as_u64())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);

        let mut tensors = HashMap::with_capacity(n_tensors);
        for _ in 0..n_tensors {
            let name = r_str(&mut r)?;
            let n_dims = r_u32(&mut r)? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            for _ in 0..n_dims {
                dims.push(r_u64(&mut r)?);
            }
            let gtype = GgmlType::from_u32(r_u32(&mut r)?)?;
            let offset = r_u64(&mut r)?;
            let nbytes = gtype.tensor_byte_size(&dims);
            tensors.insert(
                name.clone(),
                GgufTensorDesc {
                    name,
                    dims,
                    gtype,
                    offset,
                    nbytes,
                },
            );
        }

        let header_end = r.stream_position().map_err(|e| e.to_string())?;
        let data_start = align_up(header_end, alignment);

        Ok(Self {
            file: r,
            kvs,
            tensors,
            data_start,
        })
    }

    fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn read_raw(&mut self, name: &str) -> Result<(GgufTensorDesc, Vec<u8>), String> {
        let d = self
            .tensors
            .get(name)
            .cloned()
            .ok_or_else(|| format!("GGUF missing required tensor '{name}'"))?;
        self.file
            .seek(SeekFrom::Start(self.data_start + d.offset))
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; d.nbytes];
        self.file
            .read_exact(&mut buf)
            .map_err(|e| format!("GGUF read failed for '{name}': {e}"))?;
        Ok((d, buf))
    }

    fn read_f32_vec(&mut self, name: &str) -> Result<Vec<f32>, String> {
        let (d, raw) = self.read_raw(name)?;
        let n_elems: usize = d.dims.iter().map(|&x| x as usize).product();
        decode_raw_to_f32(&raw, d.gtype, n_elems)
    }

    fn read_linear(
        &mut self,
        name: &str,
        rht_mask: u64,
        rht_enabled: bool,
        act_qmax: i32,
    ) -> Result<LinearWeight, String> {
        let (d, mut raw) = self.read_raw(name)?;
        // llama.cpp writes trailing dimensions of 1
        if d.dims.len() < 2 || d.dims[2..].iter().any(|&n| n != 1) {
            return Err(format!("GGUF tensor '{name}' expected 2D, got {:?}", d.dims));
        }
        let cols = d.dims[0] as usize;
        let rows = d.dims[1] as usize;
        if is_rope_row_tensor(name) {
            if let Some((q, kv)) = llama_rope_heads(|k| self.kvs.get(k)) {
                let heads = if name.ends_with(".attn_q.weight") { q } else { kv };
                raw = reorder_rope_rows(&raw, rows, heads, false);
            }
        }
        decode_linear_from_gguf_bytes(&raw, d.gtype, rows, cols, rht_mask, rht_enabled, act_qmax)
    }

    fn read_moe_stacked_experts(
        &mut self,
        name: &str,
        rht_mask: u64,
        rht_enabled: bool,
        act_qmax: i32,
    ) -> Result<Vec<LinearWeight>, String> {
        let (d, raw) = self.read_raw(name)?;
        if d.dims.len() < 3 || d.dims[3..].iter().any(|&n| n != 1) {
            return Err(format!("GGUF MoE tensor '{name}' expected 3D, got {:?}", d.dims));
        }
        let cols = d.dims[0] as usize;
        let rows = d.dims[1] as usize;
        let n_exp = d.dims[2] as usize;
        let per_exp = d.nbytes / n_exp;
        let mut out = Vec::with_capacity(n_exp);
        for e in 0..n_exp {
            let slice = &raw[e * per_exp..(e + 1) * per_exp];
            out.push(decode_linear_from_gguf_bytes(
                slice,
                d.gtype,
                rows,
                cols,
                rht_mask,
                rht_enabled,
                act_qmax,
            )?);
        }
        Ok(out)
    }

    fn extract_tokenizer(&self) -> Option<BpeTokenizer> {
        let tokens = match self.kvs.get("tokenizer.ggml.tokens") {
            Some(GgufValue::ArrStr(v)) if !v.is_empty() => v.clone(),
            _ => return None,
        };
        let ggml_model = self
            .kvs
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("gpt2");
        let ggml_pre = self.kvs.get("tokenizer.ggml.pre").and_then(|v| v.as_str());
        let merges = match self.kvs.get("tokenizer.ggml.merges") {
            Some(GgufValue::ArrStr(v)) => v.clone(),
            _ => Vec::new(),
        };
        let scores = match self.kvs.get("tokenizer.ggml.scores") {
            Some(GgufValue::ArrF32(v)) => Some(v.as_slice()),
            _ => None,
        };
        let token_types = match self.kvs.get("tokenizer.ggml.token_type") {
            Some(GgufValue::ArrI32(v)) => Some(v.as_slice()),
            _ => None,
        };
        let add_space_prefix = self
            .kvs
            .get("tokenizer.ggml.add_space_prefix")
            .and_then(|v| v.as_bool());
        let add_bos_token = self
            .kvs
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool());
        let bos_token_id = self
            .kvs
            .get("tokenizer.ggml.bos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let eos_token_id = self
            .kvs
            .get("tokenizer.ggml.eos_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let unk_token_id = self
            .kvs
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(|v| v.as_u64())
            .map(|v| v as u32);
        let chat_template = self
            .kvs
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        BpeTokenizer::from_gguf_full(
            ggml_model,
            ggml_pre,
            tokens,
            merges,
            scores,
            token_types,
            add_space_prefix,
            add_bos_token,
            bos_token_id,
            eos_token_id,
            unk_token_id,
            chat_template,
        )
        .ok()
    }
}

/// Load only the embedded tokenizer from a GGUF file (including vocab-only GGUF fixtures).
pub fn load_gguf_tokenizer<P: AsRef<Path>>(path: P) -> Result<BpeTokenizer, String> {
    let r = GgufReader::open(path)?;
    r.extract_tokenizer()
        .ok_or_else(|| "GGUF does not contain a valid tokenizer.ggml vocabulary".to_string())
}

/// Strictly validate `general.architecture` in GGUF against architectures truly implemented
/// by `GgufStream` / `twindragon-runtime`.
fn validate_supported_gguf_arch(arch: &str) -> Result<(), String> {
    const SUPPORTED_GGUF_ARCHS: &str = "llama, mistral, mixtral, qwen2, qwen2moe, qwen3, qwen3moe, olmoe";
    match arch {
        "llama" | "mistral" | "mixtral" | "qwen2" | "qwen2moe" | "qwen3" | "qwen3moe" | "olmoe" => {
            Ok(())
        }
        other => Err(format!(
            "unsupported GGUF model architecture '{other}' (supported: {SUPPORTED_GGUF_ARCHS})"
        )),
    }
}

/// Load a `RuntimeModel` (and optional embedded `BpeTokenizer`) from a Twindragon-GGUF (v2/v3) file.
/// Streaming `.gguf` (Twindragon-GGUF v3) layer-by-layer reader so GPU upload peaks at
/// ~1× model size + 1 layer instead of 2× on unified-memory GB10 & Apple Silicon!
pub struct GgufStream {
    r: GgufReader,
    cfg: ModelConfig,
    rht_mask: u64,
    rht_enabled: bool,
    act_qmax_cpu: i32,
    next_idx: usize,
}

impl GgufStream {
    pub fn open<P: AsRef<Path>>(
        path: P,
        max_seq: usize,
    ) -> Result<(crate::engine::ModelStreamHeader, Self), String> {
        let mut r = GgufReader::open(path)?;
        let arch = r
            .kvs
            .get("general.architecture")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "GGUF missing required metadata key 'general.architecture'".to_string())?
            .to_string();
        validate_supported_gguf_arch(&arch)?;

        let kv_usize = |k: &str| r.kvs.get(k).and_then(|v| v.as_usize());
        let kv_f64 = |k: &str| r.kvs.get(k).and_then(|v| v.as_f64());

        let hidden_size = kv_usize(&format!("{arch}.embedding_length"))
            .ok_or_else(|| format!("GGUF missing {arch}.embedding_length"))?;
        let num_hidden_layers = kv_usize(&format!("{arch}.block_count"))
            .ok_or_else(|| format!("GGUF missing {arch}.block_count"))?;
        let num_attention_heads = kv_usize(&format!("{arch}.attention.head_count"))
            .ok_or_else(|| format!("GGUF missing {arch}.attention.head_count"))?;
        let num_key_value_heads =
            kv_usize(&format!("{arch}.attention.head_count_kv")).unwrap_or(num_attention_heads);
        let head_dim = kv_usize(&format!("{arch}.attention.key_length"))
            .unwrap_or(hidden_size / num_attention_heads);
        let max_position_embeddings = kv_usize(&format!("{arch}.context_length")).unwrap_or(32768);
        let num_experts = kv_usize(&format!("{arch}.expert_count")).unwrap_or(0);
        let num_experts_per_tok = kv_usize(&format!("{arch}.expert_used_count")).unwrap_or(0);
        let moe_intermediate_size = if num_experts > 0 {
            kv_usize(&format!("{arch}.expert_feed_forward_length"))
                .or_else(|| kv_usize(&format!("{arch}.feed_forward_length")))
                .unwrap_or(0)
        } else {
            0
        };
        let intermediate_size = kv_usize(&format!("{arch}.feed_forward_length"))
            .unwrap_or(moe_intermediate_size);

        // Refuse unsupported normalization / attention / partial-RoPE variants in GGUF
        let rms_key = format!("{arch}.attention.layer_norm_rms_epsilon");
        let ln_key = format!("{arch}.attention.layer_norm_epsilon");
        if r.kvs.contains_key(&ln_key) && !r.kvs.contains_key(&rms_key) {
            return Err(format!(
                "unsupported GGUF normalization variant: '{ln_key}' present without RMSNorm '{rms_key}'"
            ));
        }
        let rms_norm_eps = kv_f64(&rms_key).unwrap_or(1e-6) as f32;
        if let Some(sw) = kv_usize(&format!("{arch}.attention.sliding_window")) {
            if sw > 0 {
                return Err(format!(
                    "unsupported GGUF setting '{arch}.attention.sliding_window={sw}'"
                ));
            }
        }
        if let Some(cap) = kv_f64(&format!("{arch}.attn_logit_softcapping")) {
            if cap > 0.0 {
                return Err(format!(
                    "unsupported GGUF setting '{arch}.attn_logit_softcapping={cap}'"
                ));
            }
        }
        if let Some(rope_dim) = kv_usize(&format!("{arch}.rope.dimension_count")) {
            if rope_dim != head_dim {
                return Err(format!(
                    "unsupported GGUF partial RoPE: {arch}.rope.dimension_count={rope_dim} != head_dim={head_dim}"
                ));
            }
        }

        let rope_theta = kv_f64(&format!("{arch}.rope.freq_base")).unwrap_or(10000.0);

        let emb_desc = r
            .tensors
            .get("token_embd.weight")
            .ok_or("GGUF missing token_embd.weight")?
            .clone();
        let vocab_size = kv_usize(&format!("{arch}.vocab_size"))
            .unwrap_or_else(|| emb_desc.dims.get(1).copied().unwrap_or(0) as usize);

        let has_output = r.contains("output.weight");
        let tie_word_embeddings = r
            .kvs
            .get("twindragon.tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(!has_output);
        let norm_topk_prob = r
            .kvs
            .get("twindragon.norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(arch != "olmoe");

        let rope_scaling = match r
            .kvs
            .get("twindragon.rope_scaling.type")
            .or_else(|| r.kvs.get(&format!("{arch}.rope.scaling.type")))
            .and_then(|v| v.as_str())
        {
            None | Some("none") | Some("default") => RopeScaling::None,
            Some("linear") => RopeScaling::Linear {
                factor: kv_f64(&format!("{arch}.rope.scaling.factor")).unwrap_or(1.0),
            },
            Some("llama3") => RopeScaling::Llama3 {
                factor: kv_f64("twindragon.rope_scaling.factor").unwrap_or(8.0),
                low_freq_factor: kv_f64("twindragon.rope_scaling.low_freq_factor").unwrap_or(1.0),
                high_freq_factor: kv_f64("twindragon.rope_scaling.high_freq_factor").unwrap_or(4.0),
                original_max_position_embeddings: kv_usize("twindragon.rope_scaling.orig_ctx")
                    .unwrap_or(8192),
            },
            Some("proportional") => RopeScaling::Proportional {
                partial_rotary_factor: kv_f64("twindragon.rope_scaling.partial_rotary_factor")
                    .unwrap_or(0.25),
            },
            Some("nope") => RopeScaling::NoPE,
            Some(other) => {
                return Err(format!(
                    "unsupported GGUF rope scaling type '{other}' (supported: none, default, linear, llama3, proportional, nope)"
                ))
            }
        };

        let has_td_tensors = r.tensors.values().any(|d| d.gtype.td_k_bits().is_some());
        let (declared_act_qmax, act_qmax_cpu) = match r.kvs.get("twindragon.activation_qmax") {
            Some(val) => {
                let raw = val.as_u64().ok_or_else(|| {
                    "invalid type for GGUF 'twindragon.activation_qmax': expected u32 (63 or 127)".to_string()
                })?;
                let q = crate::engine::validate_activation_qmax(raw as u32)?;
                (Some(q), q as i32)
            }
            None => {
                if has_td_tensors {
                    eprintln!(
                        "warning: GGUF file lacks required 'twindragon.activation_qmax' metadata; \
                         keeping backward-compatible activation width (qmax=63 on CPU)"
                    );
                }
                (None, 63)
            }
        };

        let rht_mask = r
            .kvs
            .get("twindragon.rht64_sign_mask")
            .and_then(|v| v.as_u64())
            .unwrap_or(TD_RHT64_SIGN_MASK);
        let rht_enabled = r
            .kvs
            .get("twindragon.rht64_enabled")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let mut cfg = ModelConfig {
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

        if cfg.rope_scaling == RopeScaling::None && r.contains("rope_freqs.weight") {
            let stored = r.read_f32_vec("rope_freqs.weight")?;
            cfg.rope_scaling = llama3_scaling_from_factors(&cfg, &stored)?;
        }

        let mut max_inter_hint = cfg.intermediate_size.max(cfg.expert_inter());
        for l in 0..cfg.num_hidden_layers {
            if let Some(desc) = r.tensors.get(&format!("blk.{l}.ffn_gate_shexp.weight")) {
                if let Some(&rows) = desc.dims.get(1) {
                    max_inter_hint = max_inter_hint.max(rows as usize);
                }
            }
        }

        let final_norm = r.read_f32_vec("output_norm.weight")?;
        let emb_lin = r.read_linear("token_embd.weight", rht_mask, rht_enabled, act_qmax_cpu)?;
        let (embed_bf16, lm_head) = if has_output {
            let emb_bf16 = decode_linear_to_bf16_vec(&emb_lin)?;
            let head = r.read_linear("output.weight", rht_mask, rht_enabled, act_qmax_cpu)?;
            (Some(emb_bf16), head)
        } else {
            let need_emb_bf16 = match &emb_lin {
                LinearWeight::Bf16 { .. } => false,
                LinearWeight::HTwistDot { mat, .. } => mat.rht_signs.is_some(),
                _ => true,
            };
            let emb_opt = if need_emb_bf16 {
                Some(decode_linear_to_bf16_vec(&emb_lin)?)
            } else {
                None
            };
            (emb_opt, emb_lin)
        };
        let chat_template = r
            .kvs
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .map(|s| s.to_string());
        let embedded_tok = r.extract_tokenizer();
        let (rope_cos, rope_sin) =
            build_rope_tables_scaled(max_seq, cfg.head_dim, cfg.rope_theta, &cfg.rope_scaling);

        let header = crate::engine::ModelStreamHeader {
            cfg: cfg.clone(),
            embed_bf16,
            lm_head,
            final_norm,
            rope_cos,
            rope_sin,
            max_seq,
            max_inter_hint,
            tokenizer: embedded_tok,
            chat_template,
        };
        Ok((
            header,
            Self {
                r,
                cfg,
                rht_mask,
                rht_enabled,
                act_qmax_cpu,
                next_idx: 0,
            },
        ))
    }

    /// Seek directly to `layer_idx` in O(1) without reading prior layers from disk.
    pub fn seek_layer(&mut self, layer_idx: usize) {
        self.next_idx = layer_idx.min(self.cfg.num_hidden_layers);
    }

    pub fn next_layer(&mut self) -> Result<Option<TransformerLayer>, String> {
        if self.next_idx >= self.cfg.num_hidden_layers {
            return Ok(None);
        }
        let l = self.next_idx;
        self.next_idx += 1;
        let r = &mut self.r;
        let cfg = &self.cfg;
        let rht_mask = self.rht_mask;
        let rht_enabled = self.rht_enabled;
        let act_qmax = self.act_qmax_cpu;

        let input_norm = r.read_f32_vec(&format!("blk.{l}.attn_norm.weight"))?;
        let post_attn_norm = r.read_f32_vec(&format!("blk.{l}.ffn_norm.weight"))?;
        let q_norm = if r.contains(&format!("blk.{l}.attn_q_norm.weight")) {
            Some(r.read_f32_vec(&format!("blk.{l}.attn_q_norm.weight"))?)
        } else {
            None
        };
        let k_norm = if r.contains(&format!("blk.{l}.attn_k_norm.weight")) {
            Some(r.read_f32_vec(&format!("blk.{l}.attn_k_norm.weight"))?)
        } else {
            None
        };
        let q_proj = r.read_linear(&format!("blk.{l}.attn_q.weight"), rht_mask, rht_enabled, act_qmax)?;
        let k_proj = r.read_linear(&format!("blk.{l}.attn_k.weight"), rht_mask, rht_enabled, act_qmax)?;
        let v_proj = r.read_linear(&format!("blk.{l}.attn_v.weight"), rht_mask, rht_enabled, act_qmax)?;
        let o_proj = r.read_linear(&format!("blk.{l}.attn_output.weight"), rht_mask, rht_enabled, act_qmax)?;
        let q_bias = if r.contains(&format!("blk.{l}.attn_q.bias")) {
            Some(r.read_f32_vec(&format!("blk.{l}.attn_q.bias"))?)
        } else {
            None
        };
        let k_bias = if r.contains(&format!("blk.{l}.attn_k.bias")) {
            Some(r.read_f32_vec(&format!("blk.{l}.attn_k.bias"))?)
        } else {
            None
        };
        let v_bias = if r.contains(&format!("blk.{l}.attn_v.bias")) {
            Some(r.read_f32_vec(&format!("blk.{l}.attn_v.bias"))?)
        } else {
            None
        };

        let mlp = if cfg.is_moe() && r.contains(&format!("blk.{l}.ffn_gate_inp.weight")) {
            let router_gate = r.read_f32_vec(&format!("blk.{l}.ffn_gate_inp.weight"))?;
            let (gates, ups, downs) = if r.contains(&format!("blk.{l}.ffn_gate_exps.weight")) {
                (
                    r.read_moe_stacked_experts(&format!("blk.{l}.ffn_gate_exps.weight"), rht_mask, rht_enabled, act_qmax)?,
                    r.read_moe_stacked_experts(&format!("blk.{l}.ffn_up_exps.weight"), rht_mask, rht_enabled, act_qmax)?,
                    r.read_moe_stacked_experts(&format!("blk.{l}.ffn_down_exps.weight"), rht_mask, rht_enabled, act_qmax)?,
                )
            } else {
                let mut gs = Vec::with_capacity(cfg.num_experts);
                let mut us = Vec::with_capacity(cfg.num_experts);
                let mut ds = Vec::with_capacity(cfg.num_experts);
                for e in 0..cfg.num_experts {
                    gs.push(r.read_linear(&format!("blk.{l}.ffn_gate.{e}.weight"), rht_mask, rht_enabled, act_qmax)?);
                    us.push(r.read_linear(&format!("blk.{l}.ffn_up.{e}.weight"), rht_mask, rht_enabled, act_qmax)?);
                    ds.push(r.read_linear(&format!("blk.{l}.ffn_down.{e}.weight"), rht_mask, rht_enabled, act_qmax)?);
                }
                (gs, us, ds)
            };
            let experts: Vec<ExpertMlp> = gates
                .into_iter()
                .zip(ups)
                .zip(downs)
                .map(|((gate_proj, up_proj), down_proj)| ExpertMlp {
                    gate_proj,
                    up_proj,
                    down_proj,
                })
                .collect();
            let shared_expert = if r.contains(&format!("blk.{l}.ffn_gate_shexp.weight")) {
                Some(Box::new(ExpertMlp {
                    gate_proj: r.read_linear(&format!("blk.{l}.ffn_gate_shexp.weight"), rht_mask, rht_enabled, act_qmax)?,
                    up_proj: r.read_linear(&format!("blk.{l}.ffn_up_shexp.weight"), rht_mask, rht_enabled, act_qmax)?,
                    down_proj: r.read_linear(&format!("blk.{l}.ffn_down_shexp.weight"), rht_mask, rht_enabled, act_qmax)?,
                }))
            } else {
                None
            };
            let shared_expert_gate = if r.contains(&format!("blk.{l}.ffn_gate_inp_shexp.weight")) {
                Some(r.read_f32_vec(&format!("blk.{l}.ffn_gate_inp_shexp.weight"))?)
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
                shared_expert_gate,
                router_scale: None,
                per_expert_scale: None,
            })
        } else {
            LayerMlp::Dense {
                gate_proj: r.read_linear(&format!("blk.{l}.ffn_gate.weight"), rht_mask, rht_enabled, act_qmax)?,
                up_proj: r.read_linear(&format!("blk.{l}.ffn_up.weight"), rht_mask, rht_enabled, act_qmax)?,
                down_proj: r.read_linear(&format!("blk.{l}.ffn_down.weight"), rht_mask, rht_enabled, act_qmax)?,
            }
        };

        Ok(Some(TransformerLayer {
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
        }))
    }
}

/// Works seamlessly with files created by BOTH `twindragon-runtime` AND `twindragon.cpp` (`llama-quantize`).
pub fn load_gguf<P: AsRef<Path>>(
    path: P,
    max_seq: usize,
) -> Result<(RuntimeModel, Option<BpeTokenizer>), String> {
    let (header, mut stream) = GgufStream::open(path, max_seq)?;
    let mut layers = Vec::with_capacity(header.cfg.num_hidden_layers);
    while let Some(layer) = stream.next_layer()? {
        layers.push(layer);
    }
    let (global_rope_cos, global_rope_sin, scalable_softmax_lut) =
        RuntimeModel::build_aux_tables(&header.cfg, header.max_seq);
    let model = RuntimeModel {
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
    };
    Ok((model, header.tokenizer))
}

/// Auto-detect and load either a `.gguf` (Twindragon-GGUF) or `.tdgn` (or legacy `.fspr`) checkpoint by magic bytes.
pub fn load_checkpoint<P: AsRef<Path>>(
    path: P,
    max_seq: usize,
) -> Result<(RuntimeModel, Option<BpeTokenizer>, CheckpointFormat), String> {
    let p = path.as_ref();
    let mut f = File::open(p).map_err(|e| e.to_string())?;
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).map_err(|e| e.to_string())?;
    drop(f);
    if &magic == GGUF_MAGIC {
        let (m, tok) = load_gguf(p, max_seq)?;
        Ok((m, tok, CheckpointFormat::Gguf))
    } else if &magic == b"TDGN" || &magic == b"FSPR" {
        let m = crate::format::load_fspr(p, max_seq)?;
        Ok((m, None, CheckpointFormat::Tdgn))
    } else {
        Err(format!(
            "unrecognized checkpoint file magic {:?} in {} (expected GGUF, TDGN, or legacy FSPR)",
            magic,
            p.display()
        ))
    }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{DecodeScratch, KvCache, KvPrecision};
    use crate::format::save_fspr;

    fn tiny_dense_cfg(tied: bool) -> ModelConfig {
        ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: tied,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            norm_topk_prob: false,
            ..Default::default()
        }
    }

    fn tiny_moe_cfg() -> ModelConfig {
        ModelConfig {
            hidden_size: 256,
            intermediate_size: 256,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            vocab_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            rope_scaling: RopeScaling::None,
            tie_word_embeddings: false,
            num_experts: 4,
            num_experts_per_tok: 2,
            moe_intermediate_size: 256,
            norm_topk_prob: true,
            ..Default::default()
        }
    }

    fn quantize_model_canonical(bf16: &RuntimeModel, profile: QuantProfile) -> RuntimeModel {
        let mut layers = Vec::with_capacity(bf16.layers.len());
        for (l, src) in bf16.layers.iter().enumerate() {
            layers.push(RuntimeModel::quantize_layer_bf16_ex(
                src,
                l,
                bf16.layers.len(),
                profile,
                true,
                2,
            ));
        }
        let lm_head = RuntimeModel::quantize_lm_head_bf16_ex(&bf16.lm_head, profile, true, 2);
        let embed_bf16 = if bf16.embed_bf16.is_some() {
            bf16.embed_bf16.clone()
        } else {
            Some(decode_linear_to_bf16_vec(&lm_head).unwrap())
        };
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
            nested_cpu_mode: crate::engine::NestedCpuMode::Off,
            split_plane: None,
        }
    }

    fn logits_for_prompt(model: &RuntimeModel, prompt: &[u32]) -> Vec<f32> {
        let mut kv = KvCache::new(&model.cfg, 64, KvPrecision::F32);
        let mut sc = DecodeScratch::new(&model.cfg, 64);
        let (pos, _) = model.prefill(prompt, 0, &mut kv, &mut sc, 2);
        model.step_token(prompt[prompt.len() - 1], pos, &mut kv, &mut sc, true, 2);
        sc.logits
    }

    /// Both engines must write the same bytes. `tests/test-twindragon-parity.cpp` in `twindragon.cpp`
    /// holds the same input and fingerprints; if a quantizer changes on purpose, change both.
    #[test]
    fn verify_quantizer_fingerprints_match_twindragon_cpp() {
        let (rows, cols) = (8usize, 512usize);
        let mut s = 0x5457494Eu64;
        let mut next = || {
            s = s.wrapping_add(0x9E3779B97F4A7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
            z ^ (z >> 31)
        };
        let mut data = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            for c in 0..cols {
                let v: i32 = (0..4).map(|_| (next() >> 58) as i32 - 32).sum();
                let mut x = v as f32 / 256.0;
                if r == 2 { x = 0.0; }
                if r == 4 { x *= 1.0 / 65536.0; }
                if r == 5 && c == 77 { x = 24.0; }
                let u = f32_to_bf16(x);
                assert_eq!(f32::from_bits((u as u32) << 16), x, "input must be exact in BF16");
                data.push(u);
            }
        }
        let imp: Vec<f64> = (0..cols).map(|_| ((next() >> 56) + 1) as f64 / 64.0).collect();
        let w = LinearWeight::Bf16 { rows, cols, data };
        for (profile, plain, weighted) in [
            (QuantProfile::H1Dot, 0x958F80E6B117CF58u64, 0x28AE7BE1E7203829u64),
            (QuantProfile::Td24, 0xD401CB472F25E217u64, 0xC62A44D12319F655u64),
            (QuantProfile::Td600, 0x3A7AA5450071FEB0u64, 0xC99A7923F53CA802u64),
            (QuantProfile::H2Dot, 0xCB9AFEE64D945C1Fu64, 0x466D9C47BBC0F562u64),
            (QuantProfile::H3Dot, 0x75FCA92C82352518u64, 0x58D1A66CFC0DBDAFu64),
            (QuantProfile::H4DotA7, 0x68F8B2BB2812BDD0u64, 0x4BDCEA1F40732BE4u64),
            (QuantProfile::H5Dot, 0x92868EFF0DAC343Du64, 0x1CD8A332DCDF96FBu64),
            (QuantProfile::C2gO15Dot, 0x174016DD0D3A42A4u64, 0x174016DD0D3A42A4u64),
            (QuantProfile::C3gO15Dot, 0xD381ED0BFF2911E6u64, 0xD381ED0BFF2911E6u64),
        ] {
            for (im, want) in [(None, plain), (Some(imp.as_slice()), weighted)] {
                let q = RuntimeModel::quantize_bf16_linear_ex_imatrix(
                    &w, profile, false, false, false, 0, true, true, im, 3,
                );
                let (_, bytes) = encode_linear_gguf_bytes(&q).unwrap();
                let h = bytes.iter().fold(0xCBF29CE484222325u64, |h, &b| {
                    (h ^ b as u64).wrapping_mul(0x100000001B3)
                });
                assert_eq!(h, want, "{} (imatrix: {})", profile.label(), im.is_some());
            }
        }
    }

    #[test]
    fn verify_llama_row_order_round_trip() {
        // 2 heads of 4 rows, 1 byte per row: rotary halves [0 1 | 2 3] become pairs [0 2 1 3]
        let hf: Vec<u8> = (0..8).collect();
        let ll = reorder_rope_rows(&hf, 8, 2, true);
        assert_eq!(ll, vec![0, 2, 1, 3, 4, 6, 5, 7]);
        assert_eq!(reorder_rope_rows(&ll, 8, 2, false), hf);
    }

    #[test]
    fn verify_llama3_rope_scaling_recovered_from_factors() {
        let mut cfg = ModelConfig::from_json_str(
            r#"{"model_type":"llama","hidden_size":2048,"intermediate_size":8192,"num_hidden_layers":1,"num_attention_heads":32,
                "vocab_size":8,"rope_theta":500000.0,"rope_scaling":{"rope_type":"llama3","factor":32.0,
                "low_freq_factor":1.0,"high_freq_factor":4.0,"original_max_position_embeddings":8192}}"#,
        )
        .unwrap();
        let f = llama3_rope_factors(&cfg).unwrap();
        let want = cfg.rope_scaling.clone();
        cfg.rope_scaling = RopeScaling::None;
        assert_eq!(llama3_scaling_from_factors(&cfg, &f).unwrap(), want);
        let mut bad = f;
        bad[17] *= 1.1;
        assert!(llama3_scaling_from_factors(&cfg, &bad).is_err());
    }

    /// Profile names accepted by both engines, in either spelling.
    #[test]
    fn verify_profile_names_shared_with_twindragon_cpp() {
        for (a, b) in [
            ("h4", "TD_H4"), ("td24", "TD_F24"), ("td600", "TD_F600"), ("moe-h34", "TD_MOE_H34"),
            ("moe-td600", "TD_MOE_F600"), ("c2g-o15", "TD_C2G_O15"), ("moe-h23-a4", "TD_MOE_H23_A4"),
            ("h45p", "TD_H45P"), ("td-c3g-o15", "TD_C3G_O15"),
        ] {
            assert_eq!(QuantProfile::from_str_name(a).unwrap(), QuantProfile::from_str_name(b).unwrap());
        }
    }

    #[test]
    fn verify_checkpoint_format_defaults_to_gguf() {
        assert_eq!(
            CheckpointFormat::resolve_output(Path::new("model.gguf"), None).unwrap(),
            CheckpointFormat::Gguf
        );
        assert_eq!(
            CheckpointFormat::resolve_output(Path::new("model.bin"), None).unwrap(),
            CheckpointFormat::Gguf
        );
        assert_eq!(
            CheckpointFormat::resolve_output(Path::new("model.tdgn"), None).unwrap(),
            CheckpointFormat::Tdgn
        );
        assert_eq!(
            CheckpointFormat::resolve_output(Path::new("model.fspr"), None).unwrap(),
            CheckpointFormat::Tdgn
        );
        assert_eq!(
            CheckpointFormat::resolve_output(Path::new("model.gguf"), Some("tdgn")).unwrap(),
            CheckpointFormat::Tdgn
        );
        assert_eq!(
            CheckpointFormat::resolve_output(Path::new("model.gguf"), Some("fspr")).unwrap(),
            CheckpointFormat::Tdgn
        );
        assert_eq!(
            CheckpointFormat::resolve_output(Path::new("model.tdgn"), Some("gguf")).unwrap(),
            CheckpointFormat::Gguf
        );
    }

    #[test]
    fn verify_dense_gguf_roundtrip_and_embedded_tokenizer() {
        let tok_json = r#"{
            "model": {
                "vocab": { "h": 0, "i": 1, "Ġ": 2, "w": 3, "o": 4, "hi": 5 },
                "merges": ["h i"]
            },
            "added_tokens": [
                {"id": 6, "content": "<|im_start|>"},
                {"id": 7, "content": "<|im_end|>"}
            ]
        }"#;
        let tok = BpeTokenizer::from_json_str(tok_json).unwrap();

        for (tied, profile) in [
            (true, QuantProfile::H4DotA7),
            (false, QuantProfile::H5Dot),
            (false, QuantProfile::Q4KM),
            (true, QuantProfile::Bf16),
        ] {
            let mut cfg = tiny_dense_cfg(tied);
            if !tied {
                cfg.rope_scaling = RopeScaling::Llama3 {
                    factor: 8.0,
                    low_freq_factor: 1.0,
                    high_freq_factor: 4.0,
                    original_max_position_embeddings: 8192,
                };
            }
            let bf16 = RuntimeModel::new_synthetic(cfg, 64, QuantProfile::Bf16, 0x1234);
            let model = quantize_model_canonical(&bf16, profile);
            let expected = logits_for_prompt(&model, &[1, 5, 9, 13]);

            let tmp = std::env::temp_dir().join(format!("twindragon_dense_{tied}_{profile:?}.gguf"));
            save_gguf(
                &model,
                &tmp,
                Some(BpeTokenizer::from_json_str(tok_json).unwrap()),
                Some("{% for m in messages %}{{ m.content }}{% endfor %}".to_string()),
            )
            .expect("save_gguf failed");

            let (loaded, emb_tok, fmt) = load_checkpoint(&tmp, 64).expect("load_checkpoint failed");
            assert_eq!(fmt, CheckpointFormat::Gguf);
            let mut expected_cfg = model.cfg.clone();
            expected_cfg.activation_qmax = loaded.cfg.activation_qmax;
            assert_eq!(loaded.cfg, expected_cfg);
            let emb_tok = emb_tok.expect("embedded GGUF tokenizer missing");
            assert_eq!(emb_tok.encode("<|im_start|>hi<|im_end|>"), tok.encode("<|im_start|>hi<|im_end|>"));

            let got = logits_for_prompt(&loaded, &[1, 5, 9, 13]);
            let max_diff = expected
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-4,
                "GGUF roundtrip logit mismatch for tied={tied} {profile:?}: max_diff={max_diff}"
            );
            let _ = std::fs::remove_file(&tmp);
        }
    }

    #[test]
    fn verify_moe_and_polytope_gguf_roundtrip_plus_fspr_autodetect() {
        // 1. MoE (stacked 3D expert tensors) across MoeH34 & MoeH23
        for profile in [QuantProfile::MoeH34, QuantProfile::MoeH23] {
            let bf16 = RuntimeModel::new_synthetic(tiny_moe_cfg(), 64, QuantProfile::Bf16, 0x7777);
            let model = quantize_model_canonical(&bf16, profile);
            let expected = logits_for_prompt(&model, &[2, 4, 8, 16]);

            let tmp_gguf = std::env::temp_dir().join(format!("twindragon_moe_{profile:?}.gguf"));
            save_gguf(&model, &tmp_gguf, None, None).expect("save_gguf MoE failed");
            let (loaded, _, fmt) = load_checkpoint(&tmp_gguf, 64).expect("load_checkpoint MoE failed");
            assert_eq!(fmt, CheckpointFormat::Gguf);
            let got = logits_for_prompt(&loaded, &[2, 4, 8, 16]);
            let max_diff = expected
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "MoE GGUF mismatch for {profile:?}: {max_diff}");
            let _ = std::fs::remove_file(&tmp_gguf);
        }

        // 2. Polytope F24 & F600 roundtrip through GGUF
        for (label, k_bits, mod_n) in [("f24", K_BITS_F24, 64usize), ("f600", K_BITS_F600, 256usize)] {
            let bf16 = RuntimeModel::new_synthetic(tiny_dense_cfg(false), 64, QuantProfile::Bf16, 0x9999);
            let mut model = quantize_model_canonical(&bf16, QuantProfile::H4DotA7);
            let cols = 256usize;
            let rows = 256usize;
            let chunks = cols / 4;
            let indices: Vec<u8> = (0..rows * chunks).map(|i| ((i * 37 + 11) % mod_n) as u8).collect();
            let scales = vec![0.02f64; rows * (chunks / 32)];
            let signs = Some(generate_rht_signs_from_mask64(cols, TD_RHT64_SIGN_MASK));
            model.layers[0].q_proj = LinearWeight::HTwistDot {
                mat: HTwistGroupedDotMatrix::from_polytope_indices(
                    &indices, rows, chunks, k_bits, 32, &scales, signs, 64,
                ),
                qmax: 63,
            };
            let expected = logits_for_prompt(&model, &[3, 7, 11]);
            let tmp = std::env::temp_dir().join(format!("twindragon_poly_{label}.gguf"));
            save_gguf(&model, &tmp, None, None).expect("save_gguf polytope failed");
            let (loaded, _, fmt) = load_checkpoint(&tmp, 64).expect("load_checkpoint polytope failed");
            assert_eq!(fmt, CheckpointFormat::Gguf);
            let got = logits_for_prompt(&loaded, &[3, 7, 11]);
            let max_diff = expected
                .iter()
                .zip(got.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "Polytope {label} GGUF mismatch: {max_diff}");
            let _ = std::fs::remove_file(&tmp);
        }

        // 3. Auto-detect .tdgn (TDGN0005) AND legacy .fspr (FSPR0005) via magic bytes even with neutral filename
        let model = RuntimeModel::new_synthetic(tiny_dense_cfg(true), 64, QuantProfile::H4DotA7, 0x5555);
        let tmp_tdgn = std::env::temp_dir().join("twindragon_autodetect_test.bin");
        save_fspr(&model, &tmp_tdgn).expect("save_fspr failed");
        let mut raw_bytes = std::fs::read(&tmp_tdgn).unwrap();
        assert_eq!(&raw_bytes[..8], b"TDGN0005");
        let (_, _, fmt) = load_checkpoint(&tmp_tdgn, 64).expect("load_checkpoint tdgn failed");
        assert_eq!(fmt, CheckpointFormat::Tdgn);
        // Legacy FSPR prefix must remain 100% readable for existing S3/Modal checkpoints
        raw_bytes[..8].copy_from_slice(b"FSPR0005");
        std::fs::write(&tmp_tdgn, &raw_bytes).unwrap();
        let (_, _, fmt_legacy) = load_checkpoint(&tmp_tdgn, 64).expect("load_checkpoint legacy fspr failed");
        assert_eq!(fmt_legacy, CheckpointFormat::Tdgn);
        let _ = std::fs::remove_file(&tmp_tdgn);
    }

    #[test]
    fn verify_imatrix_gguf_and_legacy_dat_loading() {
        let cols = 64usize;
        let n_exp = 3usize;

        // 1. Modern llama.cpp GGUF imatrix format (`<base>.in_sum2` + `<base>.counts`), including 3D MoE
        let gguf_im_path = std::env::temp_dir().join("twindragon_test.imatrix.gguf");
        {
            let kvs = vec![
                ("imatrix.chunk_count".to_string(), GgufValue::U32(4)),
            ];
            let specs = vec![
                ("blk.0.attn_q.weight.in_sum2".to_string(), vec![cols as u64], GgmlType::F32),
                ("blk.0.attn_q.weight.counts".to_string(), vec![1u64], GgmlType::F32),
                (
                    "blk.0.ffn_gate_exps.weight.in_sum2".to_string(),
                    vec![cols as u64, n_exp as u64],
                    GgmlType::F32,
                ),
                (
                    "blk.0.ffn_gate_exps.weight.counts".to_string(),
                    vec![n_exp as u64],
                    GgmlType::F32,
                ),
            ];
            let mut w = GgufStreamWriter::create(&gguf_im_path, &kvs, specs).unwrap();
            let q_sums: Vec<f32> = (0..cols).map(|i| 4.0 * (i as f32 + 1.0)).collect();
            w.write_f32_tensor("blk.0.attn_q.weight.in_sum2", &q_sums).unwrap();
            w.write_f32_tensor("blk.0.attn_q.weight.counts", &[4.0f32]).unwrap();
            let exp_counts = [2.0f32, 5.0, 10.0];
            let mut exp_sums = Vec::with_capacity(n_exp * cols);
            for (e, &cnt) in exp_counts.iter().enumerate() {
                for j in 0..cols {
                    exp_sums.push(cnt * ((e + 1) as f32 * 10.0 + j as f32));
                }
            }
            w.write_f32_tensor("blk.0.ffn_gate_exps.weight.in_sum2", &exp_sums).unwrap();
            w.write_f32_tensor("blk.0.ffn_gate_exps.weight.counts", &exp_counts).unwrap();
            w.finish().unwrap();
        }
        let tbl_gguf = ImatrixTable::load_file(&gguf_im_path).expect("load GGUF imatrix failed");
        assert_eq!(tbl_gguf.len(), 2);
        let q_imp = tbl_gguf
            .lookup_2d("blk.0.attn_q.weight", "model.layers.0.self_attn.q_proj.weight", cols)
            .expect("lookup_2d failed for GGUF imatrix");
        assert!((q_imp[0] - 1.0).abs() < 1e-5);
        assert!((q_imp[cols - 1] - cols as f64).abs() < 1e-5);
        for e in 0..n_exp {
            let e_imp = tbl_gguf
                .lookup_moe_expert(0, e, "gate", "gate_proj", cols)
                .expect("lookup_moe_expert failed for stacked 3D GGUF imatrix");
            assert!((e_imp[0] - ((e + 1) as f64 * 10.0)).abs() < 1e-4);
            assert!((e_imp[5] - ((e + 1) as f64 * 10.0 + 5.0)).abs() < 1e-4);
        }
        let _ = std::fs::remove_file(&gguf_im_path);

        // 2. Legacy llama.cpp binary `.dat` imatrix format (including HF per-expert fallback name)
        let dat_im_path = std::env::temp_dir().join("twindragon_test.imatrix.dat");
        {
            let mut buf = Vec::new();
            buf.extend_from_slice(&2i32.to_le_bytes()); // n_entries
            for (name, ncall, base) in [
                ("blk.0.attn_k.weight", 8i32, 3.0f32),
                ("model.layers.0.mlp.experts.1.down_proj.weight", 4i32, 7.0f32),
            ] {
                let nb = name.as_bytes();
                buf.extend_from_slice(&(nb.len() as i32).to_le_bytes());
                buf.extend_from_slice(nb);
                buf.extend_from_slice(&ncall.to_le_bytes());
                buf.extend_from_slice(&(cols as i32).to_le_bytes());
                for j in 0..cols {
                    let s = (ncall as f32) * (base + j as f32 * 0.5);
                    buf.extend_from_slice(&s.to_le_bytes());
                }
            }
            std::fs::write(&dat_im_path, &buf).unwrap();
        }
        let tbl_dat = ImatrixTable::load_file(&dat_im_path).expect("load legacy .dat imatrix failed");
        assert_eq!(tbl_dat.len(), 2);
        let k_imp = tbl_dat
            .lookup_2d("blk.0.attn_k.weight", "model.layers.0.self_attn.k_proj.weight", cols)
            .expect("lookup_2d failed for legacy .dat");
        assert!((k_imp[0] - 3.0).abs() < 1e-5);
        assert!((k_imp[4] - 5.0).abs() < 1e-5);
        let exp1_imp = tbl_dat
            .lookup_moe_expert(0, 1, "down", "down_proj", cols)
            .expect("lookup_moe_expert failed for HF name in legacy .dat");
        assert!((exp1_imp[0] - 7.0).abs() < 1e-5);
        assert!((exp1_imp[2] - 8.0).abs() < 1e-5);
        let _ = std::fs::remove_file(&dat_im_path);
    }
}

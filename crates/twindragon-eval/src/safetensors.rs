// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Zero-dependency Safetensors binary reader supporting BF16, F16, and F32 tensors.

use crate::json::parse_json;
use twindragon_kernels::q4k_baseline::f16_to_f32;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DType {
    BF16,
    F16,
    F32,
}

#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub len: usize,
}

pub struct SafetensorsReader {
    path: PathBuf,
    data_base: u64,
    pub tensors: HashMap<String, TensorInfo>,
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let lsb = (bits >> 16) & 1;
    let rounding = 0x7FFF + lsb;
    ((bits.wrapping_add(rounding)) >> 16) as u16
}

impl SafetensorsReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let path = path.as_ref().to_path_buf();
        let mut f = File::open(&path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        f.read_exact(&mut len_buf).map_err(|e| e.to_string())?;
        let header_len = u64::from_le_bytes(len_buf);
        let mut hdr_bytes = vec![0u8; header_len as usize];
        f.read_exact(&mut hdr_bytes).map_err(|e| e.to_string())?;
        let hdr_str = std::str::from_utf8(&hdr_bytes).map_err(|e| e.to_string())?;
        let hdr = parse_json(hdr_str)?;
        let obj = hdr.as_obj().ok_or("safetensors header must be object")?;

        let mut tensors = HashMap::with_capacity(obj.len());
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype_str = meta.get("dtype").and_then(|v| v.as_str()).ok_or("missing dtype")?;
            let dtype = match dtype_str {
                "BF16" => DType::BF16,
                "F16" => DType::F16,
                "F32" => DType::F32,
                other => return Err(format!("unsupported dtype {other} for {name}")),
            };
            let shape: Vec<usize> = meta
                .get("shape")
                .and_then(|v| v.as_arr())
                .ok_or("missing shape")?
                .iter()
                .map(|x| x.as_usize().unwrap())
                .collect();
            let offs = meta
                .get("data_offsets")
                .and_then(|v| v.as_arr())
                .ok_or("missing data_offsets")?;
            let start = offs[0].as_f64().unwrap() as u64;
            let end = offs[1].as_f64().unwrap() as u64;
            tensors.insert(
                name.clone(),
                TensorInfo {
                    dtype,
                    shape,
                    offset: start,
                    len: (end - start) as usize,
                },
            );
        }

        Ok(Self {
            path,
            data_base: 8 + header_len,
            tensors,
        })
    }

    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|t| t.shape.as_slice())
    }

    fn read_raw(&self, name: &str) -> Result<(TensorInfo, Vec<u8>), String> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("tensor not found: {name}"))?
            .clone();
        let mut f = File::open(&self.path).map_err(|e| e.to_string())?;
        f.seek(SeekFrom::Start(self.data_base + info.offset))
            .map_err(|e| e.to_string())?;
        let mut buf = vec![0u8; info.len];
        f.read_exact(&mut buf).map_err(|e| e.to_string())?;
        Ok((info, buf))
    }

    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let (info, raw) = self.read_raw(name)?;
        let n: usize = info.shape.iter().product();
        let mut out = Vec::with_capacity(n);
        match info.dtype {
            DType::BF16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(bf16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            DType::F16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]])));
                }
            }
            DType::F32 => {
                for ch in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
                }
            }
        }
        Ok(out)
    }

    #[allow(dead_code)]
    pub fn read_f64(&self, name: &str) -> Result<Vec<f64>, String> {
        Ok(self.read_f32(name)?.into_iter().map(|v| v as f64).collect())
    }

    pub fn read_bf16_raw(&self, name: &str) -> Result<Vec<u16>, String> {
        let (info, raw) = self.read_raw(name)?;
        let n: usize = info.shape.iter().product();
        let mut out = Vec::with_capacity(n);
        match info.dtype {
            DType::BF16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(u16::from_le_bytes([ch[0], ch[1]]));
                }
            }
            DType::F16 => {
                for ch in raw.chunks_exact(2) {
                    out.push(f32_to_bf16(f16_to_f32(u16::from_le_bytes([ch[0], ch[1]]))));
                }
            }
            DType::F32 => {
                for ch in raw.chunks_exact(4) {
                    out.push(f32_to_bf16(f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]])));
                }
            }
        }
        Ok(out)
    }
}

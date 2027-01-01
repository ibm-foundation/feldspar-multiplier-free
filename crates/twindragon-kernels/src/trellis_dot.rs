// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Vectorized SIMD super-block state-unpack and `vpdpbusd` / `sdot` kernels for `BetaTrellis` (WS-3 Part B1).
//!
//! Operates directly on packed 64-chunk (256-weight) `TrellisSuperBlock64` payloads with zero
//! expansion bloat:
//! - `1.50 bpw`: `48 B / 256 weights` (`4 lanes x 12 B`, 6 bits / 4D chunk)
//! - `2.00 bpw`: `64 B / 256 weights` (`4 lanes x 16 B`, 8 bits / 4D chunk)
//! - `2.50 bpw`: `80 B / 256 weights` (`4 lanes x 20 B`, 10 bits / 4D chunk)
//!
//! ## O(1)-Parallel Sub-Trellis State Unpack (Zero Serial Recurrence)
//! Every 16-chunk (64-weight = 1 full 512-bit ZMM) sub-trellis lane starts at `state = 0`:
//! - **Depth-1** (`2.00` & `2.50` bpw for all `S in {8, 16, 32}`, and `1.50` bpw `S = 8`):
//!   `b_in == log2(S)` -> `state[t] = branch[t - 1]` (`state[0] = 0`), computed across all 16 chunks
//!   simultaneously via a single byte/dword lane shift (`_mm_bslli_si128::<1>` / `valignd`).
//! - **Depth-2** (`1.50` bpw `S = 16, 32`):
//!   `b_in = 3` -> `state[t] = ((branch[t - 2] << 3) | branch[t - 1]) & (S - 1)`, computed in
//!   parallel via two byte shifts (`_mm_bslli_si128::<1>` and `_mm_bslli_si128::<2>`).
//!
//! ## Exact `det_mode=2` Integer Arithmetic
//! All decoded doubled-Hurwitz weights satisfy `|w_m| <= 60` (`TRELLIS_MAX_ABS_W`). Adding bias `+64`
//! yields unsigned `w_u8 = w + 64 in [4, 124]`, which:
//! - Guarantees zero `i16` saturation in AVX2 `_mm256_maddubs_epi16` even for `x = -128`
//!   (`124 * 128 * 2 = 31,744 < 32,768`).
//! - Feeds directly into AVX-512 VNNI `_mm512_dpbusd_epi32` (`vpdpbusd`), draining to exact `i64`
//!   every 64 super-blocks (`<= 260M << i32::MAX`) with `bias * sum(x)` hoisted out of the row loop.
//! - On AArch64, signed `i8` weights feed directly into `vdotq_s32` (`sdot`) with zero bias overhead.

use std::cell::RefCell;
use std::sync::OnceLock;

use twindragon_core::{
    pack_subtrellis_16, q8_mul_i8, unpack_subtrellis_16, BetaTrellisCodebook, BetaTrellisConfig,
    BetaTrellisRate, TrellisSuperBlock64, TRELLIS_LANES, TRELLIS_SUB_CHUNKS,
    TRELLIS_SUPERBLOCK_CHUNKS, TRELLIS_SUPERBLOCK_WEIGHTS,
};

use crate::htwist::apply_rht_forward_f32;
use crate::htwist_dot::{ceil_pow2_f32, ldexp_i64_f32, snap_nearest_pow2_f32};

/// Signed-to-unsigned weight bias for x86 `vpdpbusd` / `vpmaddubsw` (`w + 64 in [4, 124]`).
const TRELLIS_BIAS: i32 = 64;
const TRELLIS_BIAS_I64: i64 = 64;

/// Maximum super-blocks accumulated into a 32-bit SIMD vector before draining to exact `i64`.
/// Worst-case magnitude per ZMM across 64 super-blocks is `64 * 16 * 4 * 4 * 124 * 128 = 260,046,848 << i32::MAX`.
const DRAIN_SUPERBLOCKS: usize = 64;

/// Per-group scale representation for [`TrellisGroupedDotMatrix`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum TrellisScaleFormat {
    /// FP16-rounded per-group scale (`2 bytes / group`, `+0.125 bpw` at G128 / `+0.0625 bpw` at G256).
    Fp16,
    /// Exact power-of-two per-group scale (`1 byte / group` exponent, enabling zero-float `det_mode=2` `i64` accumulation).
    GroupPow2,
}

impl TrellisScaleFormat {
    /// Serialized byte size per group scale.
    #[inline]
    pub const fn bytes_per_group(self) -> usize {
        match self {
            Self::Fp16 => 2,
            Self::GroupPow2 => 1,
        }
    }
}

/// Pre-packed, cache-aligned lookup tables for one `(rate, num_states)` configuration.
#[repr(align(64))]
struct TrellisLutSet {
    /// Flat `i8x4` prototype table (`S * 2^rt_bits` entries, `256 B .. 16 KiB`), indexed by `(state << rt_bits) | t_code`.
    proto_u32: Box<[u32]>,
    /// Pre-expanded 8-way `Q_8` biased `(w + 64)` `u8x4` LUT (`S * 2^R` entries), built when `<= 32 KiB` (all configs except `2.50 S=16,32`).
    q8_bias64_u32: Option<Box<[u32]>>,
    /// Pre-expanded 8-way `Q_8` signed `i8x4` LUT (`S * 2^R` entries), built when `<= 32 KiB` (used by scalar & AArch64 NEON `sdot`).
    q8_signed_u32: Option<Box<[u32]>>,
    /// Pre-expanded 4-way (`u & 3`) biased `(w_pos + 64)` `u8x4` LUT (`S * 2^(R-1)` entries), built for `2.50 S=16` (`32 KiB`).
    q4_bias64_u32: Option<Box<[u32]>>,
    /// Planar `[axis][pidx]` `i8` prototype tables for zero-gather AVX-512 VBMI `vpermb`/`vpermi2b` (`1.50 bpw S=8,16`).
    proto_planar_i8: Option<[Box<[i8]>; 4]>,
}

#[inline]
const fn config_table_index(config: BetaTrellisConfig) -> usize {
    let r = match config.rate {
        BetaTrellisRate::Bpw150 => 0,
        BetaTrellisRate::Bpw200 => 1,
        BetaTrellisRate::Bpw250 => 2,
    };
    let s = match config.num_states {
        8 => 0,
        16 => 1,
        32 => 2,
        _ => panic!("unsupported BetaTrellisConfig num_states"),
    };
    r * 3 + s
}

#[inline]
const fn pack_i8x4(w: [i8; 4]) -> u32 {
    u32::from_le_bytes([w[0] as u8, w[1] as u8, w[2] as u8, w[3] as u8])
}

#[inline]
const fn pack_i8x4_bias64(w: [i8; 4]) -> u32 {
    u32::from_le_bytes([
        (w[0] as i16 + TRELLIS_BIAS as i16) as u8,
        (w[1] as i16 + TRELLIS_BIAS as i16) as u8,
        (w[2] as i16 + TRELLIS_BIAS as i16) as u8,
        (w[3] as i16 + TRELLIS_BIAS as i16) as u8,
    ])
}

fn build_lut_set(config: BetaTrellisConfig) -> TrellisLutSet {
    let cb = BetaTrellisCodebook::new(config);
    let protos = cb.protos();
    let rt_bits = config.rate.trellis_bits() as usize;
    let r_bits = config.rate.bits_per_chunk() as usize;
    let s_n = config.num_states;
    let num_t = 1usize << rt_bits;

    let proto_u32: Box<[u32]> = protos.iter().map(|&p| pack_i8x4(p)).collect();

    let q8_entries = s_n << r_bits;
    let (q8_bias64_u32, q8_signed_u32) = if q8_entries * 4 <= 32 * 1024 {
        let mut bias = vec![0u32; q8_entries];
        let mut signed = vec![0u32; q8_entries];
        for s in 0..s_n {
            for t_code in 0..num_t {
                let proto = protos[(s << rt_bits) | t_code];
                for u in 0u8..8 {
                    let w = q8_mul_i8(u, proto);
                    let code = (t_code << 3) | (u as usize);
                    let idx = (s << r_bits) | code;
                    bias[idx] = pack_i8x4_bias64(w);
                    signed[idx] = pack_i8x4(w);
                }
            }
        }
        (Some(bias.into_boxed_slice()), Some(signed.into_boxed_slice()))
    } else {
        (None, None)
    };

    let q4_entries = s_n << (r_bits - 1);
    let q4_bias64_u32 = if q8_bias64_u32.is_none() && q4_entries * 4 <= 32 * 1024 {
        let mut bias = vec![0u32; q4_entries];
        for s in 0..s_n {
            for t_code in 0..num_t {
                let proto = protos[(s << rt_bits) | t_code];
                for u in 0u8..4 {
                    let w = q8_mul_i8(u, proto);
                    let idx = (s << (r_bits - 1)) | (t_code << 2) | (u as usize);
                    bias[idx] = pack_i8x4_bias64(w);
                }
            }
        }
        Some(bias.into_boxed_slice())
    } else {
        None
    };

    let proto_planar_i8 = if config.rate == BetaTrellisRate::Bpw150 && (s_n == 8 || s_n == 16) {
        let mut p0 = vec![0i8; protos.len()];
        let mut p1 = vec![0i8; protos.len()];
        let mut p2 = vec![0i8; protos.len()];
        let mut p3 = vec![0i8; protos.len()];
        for (i, &p) in protos.iter().enumerate() {
            p0[i] = p[0];
            p1[i] = p[1];
            p2[i] = p[2];
            p3[i] = p[3];
        }
        Some([
            p0.into_boxed_slice(),
            p1.into_boxed_slice(),
            p2.into_boxed_slice(),
            p3.into_boxed_slice(),
        ])
    } else {
        None
    };

    TrellisLutSet {
        proto_u32,
        q8_bias64_u32,
        q8_signed_u32,
        q4_bias64_u32,
        proto_planar_i8,
    }
}

static TRELLIS_LUTS: [OnceLock<TrellisLutSet>; 9] = [
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
    OnceLock::new(),
];

#[inline]
fn get_lut_set(config: BetaTrellisConfig) -> &'static TrellisLutSet {
    let idx = config_table_index(config);
    TRELLIS_LUTS[idx].get_or_init(|| build_lut_set(config))
}

#[derive(Default)]
struct TrellisScratch {
    x_work: Vec<f32>,
    x_q: Vec<i8>,
    x_scales: Vec<f32>,
    x_pad_i8: Vec<i8>,
    bias_xsum: Vec<i32>,
}

thread_local! {
    static TRELLIS_SCRATCH: RefCell<TrellisScratch> = RefCell::new(TrellisScratch::default());
}

/// Row-major packed `BetaTrellis` matrix storing contiguous 64-chunk (256-weight) super-blocks
/// (`48 B`, `64 B`, or `80 B` per super-block = exact `1.50 / 2.00 / 2.50` base bpw).
#[derive(Clone)]
pub struct TrellisDotMatrix {
    pub config: BetaTrellisConfig,
    pub rows: usize,
    pub chunks: usize,
    pub num_blocks: usize,
    pub block_stride: usize,
    pub data: Vec<u8>,
    luts: &'static TrellisLutSet,
}

impl TrellisDotMatrix {
    /// Construct from row-major `TrellisSuperBlock64` slice of length `rows * num_blocks`.
    pub fn from_superblocks(
        config: BetaTrellisConfig,
        superblocks: &[TrellisSuperBlock64],
        rows: usize,
        chunks: usize,
    ) -> Self {
        let num_blocks = (chunks + TRELLIS_SUPERBLOCK_CHUNKS - 1) / TRELLIS_SUPERBLOCK_CHUNKS;
        assert_eq!(superblocks.len(), rows * num_blocks);
        let block_stride = config.superblock_payload_bytes();
        let mut data = vec![0u8; rows * num_blocks * block_stride];
        for (i, sb) in superblocks.iter().enumerate() {
            debug_assert_eq!(sb.config, config);
            let off = i * block_stride;
            data[off..off + block_stride].copy_from_slice(sb.payload_bytes());
        }
        Self {
            config,
            rows,
            chunks,
            num_blocks,
            block_stride,
            data,
            luts: get_lut_set(config),
        }
    }

    /// Construct directly from pre-packed row-major super-block payload bytes (`rows * num_blocks * block_stride`).
    pub fn from_payload_bytes(
        config: BetaTrellisConfig,
        data: Vec<u8>,
        rows: usize,
        chunks: usize,
    ) -> Self {
        let num_blocks = (chunks + TRELLIS_SUPERBLOCK_CHUNKS - 1) / TRELLIS_SUPERBLOCK_CHUNKS;
        let block_stride = config.superblock_payload_bytes();
        assert_eq!(data.len(), rows * num_blocks * block_stride);
        Self {
            config,
            rows,
            chunks,
            num_blocks,
            block_stride,
            data,
            luts: get_lut_set(config),
        }
    }

    /// Pack from row-major chunk codes (`rows * chunks`, each masked to `config.rate.bits_per_chunk()`).
    pub fn from_codes(
        config: BetaTrellisConfig,
        chunk_codes: &[u16],
        rows: usize,
        chunks: usize,
    ) -> Self {
        assert_eq!(chunk_codes.len(), rows * chunks);
        let num_blocks = (chunks + TRELLIS_SUPERBLOCK_CHUNKS - 1) / TRELLIS_SUPERBLOCK_CHUNKS;
        let block_stride = config.superblock_payload_bytes();
        let lane_bytes = config.rate.lane_bytes();
        let code_mask = (1u16 << config.rate.bits_per_chunk()) - 1;
        let mut data = vec![0u8; rows * num_blocks * block_stride];

        for r in 0..rows {
            let row_codes = &chunk_codes[r * chunks..(r + 1) * chunks];
            for b in 0..num_blocks {
                let blk_off = (r * num_blocks + b) * block_stride;
                for lane in 0..TRELLIS_LANES {
                    let mut sub = [0u16; TRELLIS_SUB_CHUNKS];
                    let c_base = b * TRELLIS_SUPERBLOCK_CHUNKS + lane * TRELLIS_SUB_CHUNKS;
                    for t in 0..TRELLIS_SUB_CHUNKS {
                        let gc = c_base + t;
                        if gc < chunks {
                            sub[t] = row_codes[gc] & code_mask;
                        }
                    }
                    pack_subtrellis_16(
                        config.rate,
                        &sub,
                        &mut data[blk_off + lane * lane_bytes..blk_off + (lane + 1) * lane_bytes],
                    );
                }
            }
        }

        Self {
            config,
            rows,
            chunks,
            num_blocks,
            block_stride,
            data,
            luts: get_lut_set(config),
        }
    }

    /// Packed payload size in bytes.
    #[inline]
    pub fn byte_size(&self) -> usize {
        self.data.len()
    }

    /// Exact packed bits per weight (for full super-block rows: `1.50`, `2.00`, or `2.50`).
    #[inline]
    pub fn bits_per_weight(&self) -> f64 {
        let total_w = self.rows * self.chunks * 4;
        if total_w == 0 {
            0.0
        } else {
            (self.byte_size() * 8) as f64 / (total_w as f64)
        }
    }

    /// Slice of packed payload bytes (`48`, `64`, or `80` B) for super-block `(row, blk)`.
    #[inline]
    pub fn payload_for_block(&self, row: usize, blk: usize) -> &[u8] {
        let off = (row * self.num_blocks + blk) * self.block_stride;
        &self.data[off..off + self.block_stride]
    }
}

/// Grouped `BetaTrellis` linear layer with G128 (`group_chunks = 32`) or G256 (`group_chunks = 64`)
/// scales (`FP16` or exact `GroupPow2`) and optional online RHT.
#[derive(Clone)]
pub struct TrellisGroupedDotMatrix {
    pub mat: TrellisDotMatrix,
    pub group_chunks: usize,
    pub num_groups: usize,
    pub scale_format: TrellisScaleFormat,
    /// Row-major per-group scales (`[rows * num_groups]`).
    pub group_scales: Vec<f32>,
    /// Packed serialized byte size (`mat.byte_size() + scale metadata bytes`).
    pub packed_bytes: usize,
    pub rht_signs: Option<Vec<i8>>,
    pub rht_block_size: usize,
}

impl TrellisGroupedDotMatrix {
    /// Construct a grouped `BetaTrellis` matrix from a packed [`TrellisDotMatrix`] and per-group scales.
    ///
    /// Supported group sizes:
    /// - `group_chunks = 32` (`G128`: 2 groups per 256-weight super-block)
    /// - `group_chunks = 64` (`G256`: 1 group per 256-weight super-block)
    pub fn new(
        mat: TrellisDotMatrix,
        group_chunks: usize,
        scale_format: TrellisScaleFormat,
        row_major_scales: &[f32],
        rht_signs: Option<Vec<i8>>,
        rht_block_size: usize,
    ) -> Self {
        assert!(
            group_chunks == 32 || group_chunks == 64,
            "TrellisGroupedDotMatrix supports G128 (group_chunks=32) and G256 (group_chunks=64)"
        );
        assert_eq!(
            mat.chunks % group_chunks,
            0,
            "chunks ({}) must be divisible by group_chunks ({group_chunks})",
            mat.chunks
        );
        let num_groups = mat.chunks / group_chunks;
        assert_eq!(row_major_scales.len(), mat.rows * num_groups);

        let group_scales: Vec<f32> = match scale_format {
            TrellisScaleFormat::Fp16 => row_major_scales.to_vec(),
            TrellisScaleFormat::GroupPow2 => row_major_scales
                .iter()
                .map(|&s| snap_nearest_pow2_f32(s))
                .collect(),
        };
        let packed_bytes =
            mat.byte_size() + mat.rows * num_groups * scale_format.bytes_per_group();
        Self {
            mat,
            group_chunks,
            num_groups,
            scale_format,
            group_scales,
            packed_bytes,
            rht_signs,
            rht_block_size,
        }
    }

    /// Construct directly from row-major `TrellisSuperBlock64`s (G256, one scale per super-block).
    pub fn from_superblocks_g256(
        config: BetaTrellisConfig,
        superblocks: &[TrellisSuperBlock64],
        rows: usize,
        chunks: usize,
        scale_format: TrellisScaleFormat,
        rht_signs: Option<Vec<i8>>,
        rht_block_size: usize,
    ) -> Self {
        let scales: Vec<f32> = superblocks.iter().map(|sb| sb.scale).collect();
        let mat = TrellisDotMatrix::from_superblocks(config, superblocks, rows, chunks);
        Self::new(mat, 64, scale_format, &scales, rht_signs, rht_block_size)
    }

    /// Total effective bits per weight including group scale metadata.
    #[inline]
    pub fn bits_per_weight(&self) -> f64 {
        let total_w = self.mat.rows * self.mat.chunks * 4;
        if total_w == 0 {
            0.0
        } else {
            (self.packed_bytes * 8) as f64 / (total_w as f64)
        }
    }
}

/// Returns `true` when the CPU supports AVX-512 VNNI (`avx512f + avx512bw + avx512vl + avx512vnni`).
#[inline]
pub fn has_avx512_vnni_trellis() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
            && std::is_x86_feature_detected!("avx512vnni")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when the CPU supports AVX2.
#[inline]
pub fn has_avx2_trellis() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Returns `true` when running on AArch64 with NEON `dotprod` (`sdot`) support.
#[inline]
pub fn has_neon_sdot_trellis() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Decode one 16-chunk (64-weight) sub-trellis lane to exact `i8` weights `[i8; 64]`.
#[inline]
fn decode_lane_i8_scalar(
    config: BetaTrellisConfig,
    luts: &TrellisLutSet,
    lane_bytes: &[u8],
    out_w: &mut [i8; 64],
) {
    let codes = unpack_subtrellis_16(config.rate, lane_bytes);
    let rt_bits = config.rate.trellis_bits() as usize;
    let br_mask = config.num_branches() - 1;
    let s_mask = config.num_states - 1;
    let b_in = config.branch_bits() as usize;
    let mut state = 0usize;

    if let Some(q8_lut) = luts.q8_signed_u32.as_deref() {
        let r_bits = config.rate.bits_per_chunk() as usize;
        for t in 0..TRELLIS_SUB_CHUNKS {
            let code = codes[t] as usize;
            let w_u32 = unsafe { *q8_lut.get_unchecked((state << r_bits) | code) };
            let bytes = w_u32.to_le_bytes();
            let base = t * 4;
            out_w[base] = bytes[0] as i8;
            out_w[base + 1] = bytes[1] as i8;
            out_w[base + 2] = bytes[2] as i8;
            out_w[base + 3] = bytes[3] as i8;
            let branch = (code >> 3) & br_mask;
            state = ((state << b_in) | branch) & s_mask;
        }
    } else {
        let proto_lut = &luts.proto_u32;
        for t in 0..TRELLIS_SUB_CHUNKS {
            let code = codes[t] as usize;
            let q8 = (code & 7) as u8;
            let t_code = code >> 3;
            let p_u32 = unsafe { *proto_lut.get_unchecked((state << rt_bits) | t_code) };
            let pb = p_u32.to_le_bytes();
            let w = q8_mul_i8(q8, [pb[0] as i8, pb[1] as i8, pb[2] as i8, pb[3] as i8]);
            let base = t * 4;
            out_w[base] = w[0];
            out_w[base + 1] = w[1];
            out_w[base + 2] = w[2];
            out_w[base + 3] = w[3];
            let branch = t_code & br_mask;
            state = ((state << b_in) | branch) & s_mask;
        }
    }
}

/// Scalar row worker for exact `i8 -> i64` matvec on `x_pad` (`len == num_blocks * 256`).
fn worker_scalar_i8(
    mat: &TrellisDotMatrix,
    x_pad: &[i8],
    out_slice: &mut [i64],
    r0: usize,
    r1: usize,
) {
    let nb = mat.num_blocks;
    let stride = mat.block_stride;
    let lb = mat.config.rate.lane_bytes();
    let mut w_lane = [0i8; 64];

    for r in r0..r1 {
        let mut acc = 0i64;
        for b in 0..nb {
            let blk_off = (r * nb + b) * stride;
            let blk = &mat.data[blk_off..blk_off + stride];
            let x_blk = &x_pad[b * TRELLIS_SUPERBLOCK_WEIGHTS..(b + 1) * TRELLIS_SUPERBLOCK_WEIGHTS];
            for lane in 0..TRELLIS_LANES {
                decode_lane_i8_scalar(
                    mat.config,
                    mat.luts,
                    &blk[lane * lb..(lane + 1) * lb],
                    &mut w_lane,
                );
                let xl = &x_blk[lane * 64..(lane + 1) * 64];
                let mut lane_acc = 0i32;
                for i in 0..64 {
                    lane_acc += (w_lane[i] as i32) * (xl[i] as i32);
                }
                acc += lane_acc as i64;
            }
        }
        out_slice[r - r0] = acc;
    }
}

/// Exact bit-exact scalar reference `BetaTrellis` GEMV (`i8 -> i64`, `det_mode=2`).
pub fn matvec_trellis_scalar(mat: &TrellisDotMatrix, x: &[i8], out: &mut [i64]) {
    let cols = mat.chunks * 4;
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), mat.rows);
    if mat.rows == 0 {
        return;
    }
    if mat.chunks == 0 {
        out.fill(0);
        return;
    }
    let padded_cols = mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    if padded_cols == cols {
        worker_scalar_i8(mat, x, out, 0, mat.rows);
    } else {
        let mut x_pad = vec![0i8; padded_cols];
        x_pad[..cols].copy_from_slice(x);
        worker_scalar_i8(mat, &x_pad, out, 0, mat.rows);
    }
}

/// Exact bit-exact scalar reference `BetaTrellis` GEMV for arbitrary-width `i32` activations (`i32 -> i64`).
pub fn matvec_trellis_i32_scalar(mat: &TrellisDotMatrix, x: &[i32], out: &mut [i64]) {
    let cols = mat.chunks * 4;
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), mat.rows);
    if mat.rows == 0 {
        return;
    }
    if mat.chunks == 0 {
        out.fill(0);
        return;
    }
    let padded_cols = mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    let x_pad_owned;
    let x_pad: &[i32] = if padded_cols == cols {
        x
    } else {
        let mut tmp = vec![0i32; padded_cols];
        tmp[..cols].copy_from_slice(x);
        x_pad_owned = tmp;
        &x_pad_owned
    };

    let nb = mat.num_blocks;
    let stride = mat.block_stride;
    let lb = mat.config.rate.lane_bytes();
    let mut w_lane = [0i8; 64];

    for r in 0..mat.rows {
        let mut acc = 0i64;
        for b in 0..nb {
            let blk_off = (r * nb + b) * stride;
            let blk = &mat.data[blk_off..blk_off + stride];
            let x_blk = &x_pad[b * TRELLIS_SUPERBLOCK_WEIGHTS..(b + 1) * TRELLIS_SUPERBLOCK_WEIGHTS];
            for lane in 0..TRELLIS_LANES {
                decode_lane_i8_scalar(
                    mat.config,
                    mat.luts,
                    &blk[lane * lb..(lane + 1) * lb],
                    &mut w_lane,
                );
                let xl = &x_blk[lane * 64..(lane + 1) * 64];
                for i in 0..64 {
                    acc += (w_lane[i] as i64) * (xl[i] as i64);
                }
            }
        }
        out[r] = acc;
    }
}

/// Scalar grouped `BetaTrellis` GEMV worker (prequantized `i8` activations).
fn worker_grouped_scalar(
    layer: &TrellisGroupedDotMatrix,
    x_q: &[i8],
    x_scales: &[f32],
    out_slice: &mut [f32],
    r0: usize,
    r1: usize,
) {
    let mat = &layer.mat;
    let nb = mat.num_blocks;
    let stride = mat.block_stride;
    let lb = mat.config.rate.lane_bytes();
    let ng = layer.num_groups;
    let is_g256 = layer.group_chunks == 64;
    let mut w_lane = [0i8; 64];

    for r in r0..r1 {
        let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
        let mut sum = 0.0f32;
        for b in 0..nb {
            let blk_off = (r * nb + b) * stride;
            let blk = &mat.data[blk_off..blk_off + stride];
            let x_base = b * TRELLIS_SUPERBLOCK_WEIGHTS;
            if is_g256 {
                let mut acc = 0i32;
                for lane in 0..TRELLIS_LANES {
                    decode_lane_i8_scalar(
                        mat.config,
                        mat.luts,
                        &blk[lane * lb..(lane + 1) * lb],
                        &mut w_lane,
                    );
                    let xl = &x_q[x_base + lane * 64..x_base + (lane + 1) * 64];
                    for i in 0..64 {
                        acc += (w_lane[i] as i32) * (xl[i] as i32);
                    }
                }
                sum += (acc as f32) * sc_row[b] * x_scales[b];
            } else {
                for h in 0..2usize {
                    let g_idx = b * 2 + h;
                    if g_idx >= ng {
                        break;
                    }
                    let mut acc = 0i32;
                    for sub in 0..2usize {
                        let lane = h * 2 + sub;
                        decode_lane_i8_scalar(
                            mat.config,
                            mat.luts,
                            &blk[lane * lb..(lane + 1) * lb],
                            &mut w_lane,
                        );
                        let xl = &x_q[x_base + lane * 64..x_base + (lane + 1) * 64];
                        for i in 0..64 {
                            acc += (w_lane[i] as i32) * (xl[i] as i32);
                        }
                    }
                    sum += (acc as f32) * sc_row[g_idx] * x_scales[g_idx];
                }
            }
        }
        out_slice[r - r0] = sum;
    }
}

// ============================================================================
// x86_64 AVX-512 VNNI (`vpdpbusd`) & AVX2 Kernels
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod x86_trellis {
    use super::*;
    use std::arch::x86_64::*;

    /// `vpshufb` byte-gather for 16 x 6-bit codes from 12 bytes (broadcast into both 128-bit lanes).
    #[repr(align(32))]
    struct Align32<T>(T);

    static SHUF_150: Align32<[u8; 32]> = Align32([
        0, 0x80, 0, 1, 1, 2, 2, 0x80, 3, 0x80, 3, 4, 4, 5, 5, 0x80,
        6, 0x80, 6, 7, 7, 8, 8, 0x80, 9, 0x80, 9, 10, 10, 11, 11, 0x80,
    ]);

    /// `mullo_epi16` multipliers placing each 6-bit code into bits `15..10` (followed by `srli_epi16::<10>`).
    static MUL_150: Align32<[u16; 16]> = Align32([
        1024, 16, 64, 256, 1024, 16, 64, 256, 1024, 16, 64, 256, 1024, 16, 64, 256,
    ]);

    /// `vpshufb` byte-gather for 16 x 10-bit codes from two 10-byte halves (placed at offsets 0..9 of each 128-bit lane).
    static SHUF_250: Align32<[u8; 32]> = Align32([
        0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9,
        0, 1, 1, 2, 2, 3, 3, 4, 5, 6, 6, 7, 7, 8, 8, 9,
    ]);

    /// `mullo_epi16` multipliers placing each 10-bit code into bits `15..6` (followed by `srli_epi16::<6>`).
    static MUL_250: Align32<[u16; 16]> = Align32([
        64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1, 64, 16, 4, 1,
    ]);

    #[repr(align(64))]
    struct Align64<T>(T);

    /// `Q_8` intra-dword byte-index XOR mask indexed by `u in 0..8`.
    static Q8_PERM_XOR_TBL: Align64<[u32; 16]> = Align64([
        0x0000_0000, 0x0101_0101, 0x0202_0202, 0x0303_0303,
        0x0000_0000, 0x0101_0101, 0x0202_0202, 0x0303_0303,
        0x0000_0000, 0x0101_0101, 0x0202_0202, 0x0303_0303,
        0x0000_0000, 0x0101_0101, 0x0202_0202, 0x0303_0303,
    ]);

    /// `Q_8` byte sign-flip mask (`0xFF` = negate, `0x00` = keep) indexed by `u in 0..8`.
    static Q8_SIGN_MASK_TBL: Align64<[u32; 16]> = Align64([
        0x0000_0000, // u=0: [+, +, +, +]
        0x00FF_00FF, // u=1: [-, +, -, +]
        0xFF00_00FF, // u=2: [-, +, +, -]
        0x0000_FFFF, // u=3: [-, -, +, +]
        0xFFFF_FFFF, // u=4: [-, -, -, -]
        0xFF00_FF00, // u=5: [+, -, +, -]
        0x00FF_FF00, // u=6: [+, -, -, +]
        0xFFFF_0000, // u=7: [+, +, -, -]
        0x0000_0000, 0x00FF_00FF, 0xFF00_00FF, 0x0000_FFFF,
        0xFFFF_FFFF, 0xFF00_FF00, 0x00FF_FF00, 0xFFFF_0000,
    ]);

    static BASE_0_15_64: Align64<[u8; 64]> = Align64([
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
        0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    ]);

    #[inline(always)]
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32::<0b01_00_11_10>(s1));
        let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b10_11_00_01>(s2));
        _mm_cvtsi128_si32(s3)
    }

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn hsum512_epi32(v: __m512i) -> i32 {
        _mm512_reduce_add_epi32(v)
    }

    /// Horizontally reduce 4 ZMM `i32` accumulators in parallel into `[h0, h1, h2, h3]`.
    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn hsum4_512(a0: __m512i, a1: __m512i, a2: __m512i, a3: __m512i) -> [i32; 4] {
        let t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
        let t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
        let s = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
        let y = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64::<1>(s));
        let x = _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y));
        let mut out = [0i32; 4];
        _mm_storeu_si128(out.as_mut_ptr() as *mut __m128i, x);
        out
    }

    /// Unpack 16 x 6-bit codes from 12 bytes into `16 x u8` in `__m128i` (values in `0..63`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn unpack_codes8_150_avx512(p: *const u8, shuf: __m256i, mul: __m256i) -> __m128i {
        let lo8 = _mm_loadl_epi64(p as *const __m128i);
        let hi4 = _mm_cvtsi32_si128((p.add(8) as *const i32).read_unaligned());
        let raw256 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo8, hi4));
        let s = _mm256_shuffle_epi8(raw256, shuf);
        let codes16 = _mm256_srli_epi16::<10>(_mm256_mullo_epi16(s, mul));
        _mm256_cvtepi16_epi8(codes16)
    }

    /// Unpack 16 x 10-bit codes from 20 bytes into `16 x i32` in `__m512i` (values in `0..1023`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn unpack_codes32_250_avx512(p: *const u8, shuf: __m256i, mul: __m256i) -> __m512i {
        let lo16 = _mm_loadu_si128(p as *const __m128i);
        let hi4 = _mm_cvtsi32_si128((p.add(16) as *const i32).read_unaligned());
        let hi10 = _mm_alignr_epi8::<10>(hi4, lo16);
        let raw256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo16), hi10);
        let s = _mm256_shuffle_epi8(raw256, shuf);
        let codes16 = _mm256_srli_epi16::<6>(_mm256_mullo_epi16(s, mul));
        _mm512_cvtepu16_epi32(codes16)
    }

    /// AVX-512 VBMI (`vpermb`) byte-gather maps for 48-byte `1.50 bpw` super-block (all 64 chunks at once).
    static B150_VBMI_MAP_LO: Align64<[u8; 64]> = Align64({
        let mut m = [0u8; 64];
        let mut g = 0usize;
        while g < 8 {
            let b0 = (3 * g) as u8;
            let b1 = (3 * g + 1) as u8;
            let b2 = (3 * g + 2) as u8;
            let o = g * 8;
            m[o] = b0; m[o + 1] = 63;
            m[o + 2] = b0; m[o + 3] = b1;
            m[o + 4] = b1; m[o + 5] = b2;
            m[o + 6] = b2; m[o + 7] = 63;
            g += 1;
        }
        m
    });

    static B150_VBMI_MAP_HI: Align64<[u8; 64]> = Align64({
        let mut m = [0u8; 64];
        let mut g = 0usize;
        while g < 8 {
            let b0 = (24 + 3 * g) as u8;
            let b1 = (24 + 3 * g + 1) as u8;
            let b2 = (24 + 3 * g + 2) as u8;
            let o = g * 8;
            m[o] = b0; m[o + 1] = 63;
            m[o + 2] = b0; m[o + 3] = b1;
            m[o + 4] = b1; m[o + 5] = b2;
            m[o + 6] = b2; m[o + 7] = 63;
            g += 1;
        }
        m
    });

    static B150_VBMI_SH_U16: Align64<[u16; 32]> = Align64([
        0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2,
        0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2, 0, 6, 4, 2,
    ]);

    /// Decode a full 48-byte `1.50 bpw` super-block (256 weights = 4 ZMMs) using AVX-512 VBMI:
    /// - `S = 8`: zero-gather in-register `vpermb` (4 ZMM tables) + planar quaternion `Q_8` algebra.
    /// - `S = 16, 32`: 4-lane-at-once VBMI 6-bit unpack + parallel depth-2 state shift + 4/8 KiB L1d gather.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
    unsafe fn decode_sb_150_vbmi_zmm4<const STATES: usize>(
        bp: *const u8,
        lut_ptr: *const i32,
        tbl_lo: [__m512i; 4],
        map_lo: __m512i,
        map_hi: __m512i,
        sh_u16: __m512i,
        mask63_u16: __m512i,
        mask07_512: __m512i,
        mask_sm1_512: __m512i,
        m01_512: __m512i,
        m02_512: __m512i,
        m04_512: __m512i,
        zero: __m512i,
        bias64: __m512i,
    ) -> [__m512i; 4] {
        // Touch strictly 48 bytes (32B + 16B) with bytes 48..63 guaranteed zero.
        let lo32 = _mm256_loadu_si256(bp as *const __m256i);
        let hi16 = _mm_loadu_si128(bp.add(32) as *const __m128i);
        let raw = _mm512_inserti32x4::<2>(_mm512_zextsi256_si512(lo32), hi16);
        let u0 = _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi8(map_lo, raw), sh_u16), mask63_u16);
        let u1 = _mm512_and_si512(_mm512_srlv_epi16(_mm512_permutexvar_epi8(map_hi, raw), sh_u16), mask63_u16);
        let codes64 = _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm512_cvtepi16_epi8(u0)),
            _mm512_cvtepi16_epi8(u1),
        );
        // All 4 128-bit lanes are independent 16-chunk sub-trellises: bslli_epi128 shifts all 4 in 1 op!
        let br64 = _mm512_and_si512(_mm512_srli_epi16::<3>(codes64), mask07_512);
        let states64 = if STATES == 8 {
            _mm512_bslli_epi128::<1>(br64)
        } else {
            let br1 = _mm512_bslli_epi128::<1>(br64);
            let br2 = _mm512_bslli_epi128::<2>(br64);
            _mm512_and_si512(_mm512_or_si512(_mm512_slli_epi16::<3>(br2), br1), mask_sm1_512)
        };

        if STATES == 8 {
            let pidx64 = _mm512_or_si512(_mm512_slli_epi16::<3>(states64), br64);
            let a = _mm512_permutexvar_epi8(pidx64, tbl_lo[0]);
            let b = _mm512_permutexvar_epi8(pidx64, tbl_lo[1]);
            let c = _mm512_permutexvar_epi8(pidx64, tbl_lo[2]);
            let d = _mm512_permutexvar_epi8(pidx64, tbl_lo[3]);

            // Exact planar Q_8 left-multiplication across all 64 chunks simultaneously:
            // u = (k2 << 2) | (k1 << 1) | k0 -> (-1)^(k2 ^ (k0 & k1)) * j^k1 * i^k0 * p
            let k0 = _mm512_test_epi8_mask(codes64, m01_512);
            let k1 = _mm512_test_epi8_mask(codes64, m02_512);
            let k2 = _mm512_test_epi8_mask(codes64, m04_512) ^ (k0 & k1);

            let a1 = _mm512_mask_sub_epi8(a, k0, zero, b);
            let b1 = _mm512_mask_mov_epi8(b, k0, a);
            let c1 = _mm512_mask_sub_epi8(c, k0, zero, d);
            let d1 = _mm512_mask_mov_epi8(d, k0, c);

            let a2 = _mm512_mask_sub_epi8(a1, k1, zero, c1);
            let b2 = _mm512_mask_mov_epi8(b1, k1, d1);
            let c2 = _mm512_mask_mov_epi8(c1, k1, a1);
            let d2 = _mm512_mask_sub_epi8(d1, k1, zero, b1);

            // Apply (-1)^k2 and +64 bias: k2==0 -> v + 64, k2==1 -> 64 - v.
            let w0 = _mm512_mask_sub_epi8(_mm512_add_epi8(a2, bias64), k2, bias64, a2);
            let w1 = _mm512_mask_sub_epi8(_mm512_add_epi8(b2, bias64), k2, bias64, b2);
            let w2 = _mm512_mask_sub_epi8(_mm512_add_epi8(c2, bias64), k2, bias64, c2);
            let w3 = _mm512_mask_sub_epi8(_mm512_add_epi8(d2, bias64), k2, bias64, d2);

            let p01_lo = _mm512_unpacklo_epi8(w0, w1);
            let p01_hi = _mm512_unpackhi_epi8(w0, w1);
            let p23_lo = _mm512_unpacklo_epi8(w2, w3);
            let p23_hi = _mm512_unpackhi_epi8(w2, w3);
            let t0 = _mm512_unpacklo_epi16(p01_lo, p23_lo);
            let t1 = _mm512_unpackhi_epi16(p01_lo, p23_lo);
            let t2 = _mm512_unpacklo_epi16(p01_hi, p23_hi);
            let t3 = _mm512_unpackhi_epi16(p01_hi, p23_hi);
            let q0 = _mm512_shuffle_i64x2::<0x44>(t0, t1);
            let q1 = _mm512_shuffle_i64x2::<0x44>(t2, t3);
            let q2 = _mm512_shuffle_i64x2::<0xEE>(t0, t1);
            let q3 = _mm512_shuffle_i64x2::<0xEE>(t2, t3);
            [
                _mm512_shuffle_i64x2::<0x88>(q0, q1),
                _mm512_shuffle_i64x2::<0xDD>(q0, q1),
                _mm512_shuffle_i64x2::<0x88>(q2, q3),
                _mm512_shuffle_i64x2::<0xDD>(q2, q3),
            ]
        } else {
            // STATES == 16 (4 KiB) or 32 (8 KiB): 4-lane VBMI unpack + L1d 8-way LUT gather (zero ZMM spills!).
            let c0 = _mm512_castsi512_si128(codes64);
            let c1 = _mm512_extracti32x4_epi32::<1>(codes64);
            let c2 = _mm512_extracti32x4_epi32::<2>(codes64);
            let c3 = _mm512_extracti32x4_epi32::<3>(codes64);
            let s0 = _mm512_castsi512_si128(states64);
            let s1 = _mm512_extracti32x4_epi32::<1>(states64);
            let s2 = _mm512_extracti32x4_epi32::<2>(states64);
            let s3 = _mm512_extracti32x4_epi32::<3>(states64);
            let i0 = _mm512_or_si512(_mm512_slli_epi32::<6>(_mm512_cvtepu8_epi32(s0)), _mm512_cvtepu8_epi32(c0));
            let i1 = _mm512_or_si512(_mm512_slli_epi32::<6>(_mm512_cvtepu8_epi32(s1)), _mm512_cvtepu8_epi32(c1));
            let i2 = _mm512_or_si512(_mm512_slli_epi32::<6>(_mm512_cvtepu8_epi32(s2)), _mm512_cvtepu8_epi32(c2));
            let i3 = _mm512_or_si512(_mm512_slli_epi32::<6>(_mm512_cvtepu8_epi32(s3)), _mm512_cvtepu8_epi32(c3));
            [
                _mm512_i32gather_epi32::<4>(i0, lut_ptr),
                _mm512_i32gather_epi32::<4>(i1, lut_ptr),
                _mm512_i32gather_epi32::<4>(i2, lut_ptr),
                _mm512_i32gather_epi32::<4>(i3, lut_ptr),
            ]
        }
    }

    /// Decode a full 64-byte `2.00 bpw` super-block (all 4 lanes at once) via ONE 512-bit load
    /// and ONE `_mm512_bslli_epi128::<1>` shift across all 4 independent sub-trellis lanes.
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn decode_sb_200_zmm4(
        bp: *const u8,
        lut_ptr: *const i32,
        mask_sm1_512: __m512i,
    ) -> [__m512i; 4] {
        let raw64 = _mm512_loadu_si512(bp as *const __m512i);
        let prev64 = _mm512_bslli_epi128::<1>(raw64);
        let states64 = _mm512_and_si512(_mm512_srli_epi16::<3>(prev64), mask_sm1_512);
        let lo = _mm512_unpacklo_epi8(raw64, states64);
        let hi = _mm512_unpackhi_epi8(raw64, states64);
        let l01 = _mm512_shuffle_i32x4::<0xD8>(_mm512_shuffle_i32x4::<0x44>(lo, hi), _mm512_shuffle_i32x4::<0x44>(lo, hi));
        let l23 = _mm512_shuffle_i32x4::<0xD8>(_mm512_shuffle_i32x4::<0xEE>(lo, hi), _mm512_shuffle_i32x4::<0xEE>(lo, hi));
        let i0 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(l01));
        let i1 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(l01));
        let i2 = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(l23));
        let i3 = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(l23));
        [
            _mm512_i32gather_epi32::<4>(i0, lut_ptr),
            _mm512_i32gather_epi32::<4>(i1, lut_ptr),
            _mm512_i32gather_epi32::<4>(i2, lut_ptr),
            _mm512_i32gather_epi32::<4>(i3, lut_ptr),
        ]
    }

    /// Const-generic AVX-512 decoder for ONE 16-chunk (64-weight) sub-trellis lane into biased `u8` (`w + 64`).
    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn decode_lane_u8_avx512<const RATE: u8, const STATES: usize>(
        p: *const u8,
        lut_ptr: *const i32,
        shuf: __m256i,
        mul: __m256i,
        mask_sm1_128: __m128i,
        mask07_128: __m128i,
        zero: __m512i,
        state_mask32: __m512i,
        v128_u8: __m512i,
        q8_sign_tbl: __m512i,
        base_0_15: __m512i,
        bias64: __m512i,
    ) -> __m512i {
        if RATE == 6 {
            let codes8 = unpack_codes8_150_avx512(p, shuf, mul);
            let br8 = _mm_and_si128(_mm_srli_epi16::<3>(codes8), mask07_128);
            let states8 = if STATES == 8 {
                _mm_bslli_si128::<1>(br8)
            } else {
                let br1 = _mm_bslli_si128::<1>(br8);
                let br2 = _mm_bslli_si128::<2>(br8);
                _mm_and_si128(_mm_or_si128(_mm_slli_epi16::<3>(br2), br1), mask_sm1_128)
            };
            let idx32 = _mm512_or_si512(
                _mm512_slli_epi32::<6>(_mm512_cvtepu8_epi32(states8)),
                _mm512_cvtepu8_epi32(codes8),
            );
            _mm512_i32gather_epi32::<4>(idx32, lut_ptr)
        } else if RATE == 8 {
            let raw = _mm_loadu_si128(p as *const __m128i);
            let prev = _mm_bslli_si128::<1>(raw);
            let states = _mm_and_si128(_mm_srli_epi16::<3>(prev), mask_sm1_128);
            let lo16 = _mm_unpacklo_epi8(raw, states);
            let hi16 = _mm_unpackhi_epi8(raw, states);
            let idx16 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo16), hi16);
            let idx32 = _mm512_cvtepu16_epi32(idx16);
            _mm512_i32gather_epi32::<4>(idx32, lut_ptr)
        } else {
            // RATE == 10 (2.50 bpw, all S in {8, 16, 32} are depth-1!)
            let codes32 = unpack_codes32_250_avx512(p, shuf, mul);
            let prev32 = _mm512_alignr_epi32::<15>(codes32, zero);
            let states32 = _mm512_and_si512(_mm512_srli_epi32::<3>(prev32), state_mask32);
            if STATES == 8 {
                let idx32 = _mm512_or_si512(_mm512_slli_epi32::<10>(states32), codes32);
                _mm512_i32gather_epi32::<4>(idx32, lut_ptr)
            } else if STATES == 16 {
                // 4-way (u & 3) biased LUT (32 KiB L1d) + conditional biased negate (128 - v).
                let t_part = _mm512_and_si512(_mm512_srli_epi32::<1>(codes32), _mm512_set1_epi32(0x1FC));
                let u_part = _mm512_and_si512(codes32, _mm512_set1_epi32(3));
                let idx4 = _mm512_ternarylogic_epi32::<0xFE>(_mm512_slli_epi32::<9>(states32), t_part, u_part);
                let v = _mm512_i32gather_epi32::<4>(idx4, lut_ptr);
                let neg_d = _mm512_srai_epi32::<31>(_mm512_slli_epi32::<29>(codes32));
                let neg_k64 = _mm512_movepi8_mask(neg_d);
                _mm512_mask_sub_epi8(v, neg_k64, v128_u8, v)
            } else {
                // STATES == 32: 16 KiB L1d prototype LUT + low-port-5-pressure SIMD Q_8 permute/sign/bias.
                let t_code = _mm512_srli_epi32::<3>(codes32);
                let pidx = _mm512_or_si512(_mm512_slli_epi32::<7>(states32), t_code);
                let proto = _mm512_i32gather_epi32::<4>(pidx, lut_ptr);
                let q8 = _mm512_and_si512(codes32, _mm512_set1_epi32(7));
                let u3 = _mm512_and_si512(codes32, _mm512_set1_epi32(3));
                let u3_16 = _mm512_or_si512(u3, _mm512_slli_epi32::<8>(u3));
                let perm_ctrl = _mm512_ternarylogic_epi32::<0x96>(base_0_15, u3_16, _mm512_slli_epi32::<16>(u3_16));
                let sign_msk = _mm512_permutexvar_epi32(q8, q8_sign_tbl);
                let permuted = _mm512_shuffle_epi8(proto, perm_ctrl);
                let w_signed = _mm512_sub_epi8(_mm512_xor_si512(permuted, sign_msk), sign_msk);
                _mm512_add_epi8(w_signed, bias64)
            }
        }
    }

    /// 2-row unrolled AVX-512 VBMI+VNNI worker for `1.50 bpw` (`S in {8, 16, 32}`).
    /// Consumes `w0` before decoding `w1` to stay strictly under 32 ZMM registers (zero spills).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    unsafe fn worker_raw_150_vbmi<const STATES: usize>(
        mat: &TrellisDotMatrix,
        x_pad: &[i8],
        bias_xsum_i64: i64,
        out_slice: &mut [i64],
        r0: usize,
        r1: usize,
    ) {
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let row_stride = nb * stride;
        let xp = x_pad.as_ptr();
        let lut_ptr = mat.luts.q8_bias64_u32.as_deref().unwrap().as_ptr() as *const i32;

        let zero = _mm512_setzero_si512();
        let bias64 = _mm512_set1_epi8(TRELLIS_BIAS as i8);
        let map_lo = _mm512_loadu_si512(B150_VBMI_MAP_LO.0.as_ptr() as *const __m512i);
        let map_hi = _mm512_loadu_si512(B150_VBMI_MAP_HI.0.as_ptr() as *const __m512i);
        let sh_u16 = _mm512_loadu_si512(B150_VBMI_SH_U16.0.as_ptr() as *const __m512i);
        let mask63_u16 = _mm512_set1_epi16(63);
        let mask07_512 = _mm512_set1_epi8(7);
        let mask_sm1_512 = _mm512_set1_epi8((STATES - 1) as i8);
        let m01_512 = _mm512_set1_epi8(1);
        let m02_512 = _mm512_set1_epi8(2);
        let m04_512 = _mm512_set1_epi8(4);

        let tbl_lo = if STATES == 8 {
            let p = mat.luts.proto_planar_i8.as_ref().unwrap();
            [
                _mm512_loadu_si512(p[0].as_ptr() as *const __m512i),
                _mm512_loadu_si512(p[1].as_ptr() as *const __m512i),
                _mm512_loadu_si512(p[2].as_ptr() as *const __m512i),
                _mm512_loadu_si512(p[3].as_ptr() as *const __m512i),
            ]
        } else {
            [zero; 4]
        };

        let mut r = r0;
        while r + 2 <= r1 {
            let rp0 = mat.data.as_ptr().add(r * row_stride);
            let rp1 = rp0.add(row_stride);
            let mut tot0 = -bias_xsum_i64;
            let mut tot1 = -bias_xsum_i64;
            let mut b = 0usize;
            while b < nb {
                let b_end = (b + DRAIN_SUPERBLOCKS).min(nb);
                let mut acc0 = zero;
                let mut acc1 = zero;
                while b < b_end {
                    let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                    let x0 = _mm512_loadu_si512(x_blk as *const __m512i);
                    let x1 = _mm512_loadu_si512(x_blk.add(64) as *const __m512i);
                    let x2 = _mm512_loadu_si512(x_blk.add(128) as *const __m512i);
                    let x3 = _mm512_loadu_si512(x_blk.add(192) as *const __m512i);
                    let w0 = decode_sb_150_vbmi_zmm4::<STATES>(
                        rp0.add(b * stride), lut_ptr, tbl_lo, map_lo, map_hi, sh_u16,
                        mask63_u16, mask07_512, mask_sm1_512, m01_512, m02_512, m04_512, zero, bias64,
                    );
                    acc0 = _mm512_dpbusd_epi32(acc0, w0[0], x0);
                    acc0 = _mm512_dpbusd_epi32(acc0, w0[1], x1);
                    acc0 = _mm512_dpbusd_epi32(acc0, w0[2], x2);
                    acc0 = _mm512_dpbusd_epi32(acc0, w0[3], x3);
                    let w1 = decode_sb_150_vbmi_zmm4::<STATES>(
                        rp1.add(b * stride), lut_ptr, tbl_lo, map_lo, map_hi, sh_u16,
                        mask63_u16, mask07_512, mask_sm1_512, m01_512, m02_512, m04_512, zero, bias64,
                    );
                    acc1 = _mm512_dpbusd_epi32(acc1, w1[0], x0);
                    acc1 = _mm512_dpbusd_epi32(acc1, w1[1], x1);
                    acc1 = _mm512_dpbusd_epi32(acc1, w1[2], x2);
                    acc1 = _mm512_dpbusd_epi32(acc1, w1[3], x3);
                    b += 1;
                }
                tot0 += hsum512_epi32(acc0) as i64;
                tot1 += hsum512_epi32(acc1) as i64;
            }
            out_slice[r - r0] = tot0;
            out_slice[r + 1 - r0] = tot1;
            r += 2;
        }
        while r < r1 {
            let rp = mat.data.as_ptr().add(r * row_stride);
            let mut tot = -bias_xsum_i64;
            let mut b = 0usize;
            while b < nb {
                let b_end = (b + DRAIN_SUPERBLOCKS).min(nb);
                let mut acc = zero;
                while b < b_end {
                    let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                    let w = decode_sb_150_vbmi_zmm4::<STATES>(
                        rp.add(b * stride), lut_ptr, tbl_lo, map_lo, map_hi, sh_u16,
                        mask63_u16, mask07_512, mask_sm1_512, m01_512, m02_512, m04_512, zero, bias64,
                    );
                    acc = _mm512_dpbusd_epi32(acc, w[0], _mm512_loadu_si512(x_blk as *const __m512i));
                    acc = _mm512_dpbusd_epi32(acc, w[1], _mm512_loadu_si512(x_blk.add(64) as *const __m512i));
                    acc = _mm512_dpbusd_epi32(acc, w[2], _mm512_loadu_si512(x_blk.add(128) as *const __m512i));
                    acc = _mm512_dpbusd_epi32(acc, w[3], _mm512_loadu_si512(x_blk.add(192) as *const __m512i));
                    b += 1;
                }
                tot += hsum512_epi32(acc) as i64;
            }
            out_slice[r - r0] = tot;
            r += 1;
        }
    }

    /// 2-row unrolled AVX-512 VBMI+VNNI grouped worker for `1.50 bpw` (`G128` / `G256`).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi,avx512vnni")]
    unsafe fn worker_grouped_150_vbmi<const STATES: usize, const IS_G256: bool>(
        layer: &TrellisGroupedDotMatrix,
        x_q: &[i8],
        x_scales: &[f32],
        bias_xsum: &[i32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let xp = x_q.as_ptr();
        let xsc = x_scales.as_ptr();
        let lut_ptr = mat.luts.q8_bias64_u32.as_deref().unwrap().as_ptr() as *const i32;

        let zero = _mm512_setzero_si512();
        let bias64 = _mm512_set1_epi8(TRELLIS_BIAS as i8);
        let map_lo = _mm512_loadu_si512(B150_VBMI_MAP_LO.0.as_ptr() as *const __m512i);
        let map_hi = _mm512_loadu_si512(B150_VBMI_MAP_HI.0.as_ptr() as *const __m512i);
        let sh_u16 = _mm512_loadu_si512(B150_VBMI_SH_U16.0.as_ptr() as *const __m512i);
        let mask63_u16 = _mm512_set1_epi16(63);
        let mask07_512 = _mm512_set1_epi8(7);
        let mask_sm1_512 = _mm512_set1_epi8((STATES - 1) as i8);
        let m01_512 = _mm512_set1_epi8(1);
        let m02_512 = _mm512_set1_epi8(2);
        let m04_512 = _mm512_set1_epi8(4);

        let tbl_lo = if STATES == 8 {
            let p = mat.luts.proto_planar_i8.as_ref().unwrap();
            [
                _mm512_loadu_si512(p[0].as_ptr() as *const __m512i),
                _mm512_loadu_si512(p[1].as_ptr() as *const __m512i),
                _mm512_loadu_si512(p[2].as_ptr() as *const __m512i),
                _mm512_loadu_si512(p[3].as_ptr() as *const __m512i),
            ]
        } else {
            [zero; 4]
        };

        let mut r = r0;
        while r + 2 <= r1 {
            let rp0 = mat.data.as_ptr().add(r * row_stride);
            let rp1 = rp0.add(row_stride);
            let sc0 = layer.group_scales.as_ptr().add(r * ng);
            let sc1 = sc0.add(ng);
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            for b in 0..nb {
                let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                let x0 = _mm512_loadu_si512(x_blk as *const __m512i);
                let x1 = _mm512_loadu_si512(x_blk.add(64) as *const __m512i);
                let x2 = _mm512_loadu_si512(x_blk.add(128) as *const __m512i);
                let x3 = _mm512_loadu_si512(x_blk.add(192) as *const __m512i);
                if IS_G256 {
                    let w0 = decode_sb_150_vbmi_zmm4::<STATES>(
                        rp0.add(b * stride), lut_ptr, tbl_lo, map_lo, map_hi, sh_u16,
                        mask63_u16, mask07_512, mask_sm1_512, m01_512, m02_512, m04_512, zero, bias64,
                    );
                    let a0 = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w0[0], x0), w0[1], x1), w0[2], x2),
                        w0[3], x3,
                    );
                    let w1 = decode_sb_150_vbmi_zmm4::<STATES>(
                        rp1.add(b * stride), lut_ptr, tbl_lo, map_lo, map_hi, sh_u16,
                        mask63_u16, mask07_512, mask_sm1_512, m01_512, m02_512, m04_512, zero, bias64,
                    );
                    let a1 = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w1[0], x0), w1[1], x1), w1[2], x2),
                        w1[3], x3,
                    );
                    let bxs = *bias_xsum.get_unchecked(b);
                    let xs = *xsc.add(b);
                    sum0 += ((hsum512_epi32(a0) - bxs) as f32) * (*sc0.add(b)) * xs;
                    sum1 += ((hsum512_epi32(a1) - bxs) as f32) * (*sc1.add(b)) * xs;
                } else {
                    let g0 = b * 2;
                    let g1 = b * 2 + 1;
                    let w0 = decode_sb_150_vbmi_zmm4::<STATES>(
                        rp0.add(b * stride), lut_ptr, tbl_lo, map_lo, map_hi, sh_u16,
                        mask63_u16, mask07_512, mask_sm1_512, m01_512, m02_512, m04_512, zero, bias64,
                    );
                    let a0_0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w0[0], x0), w0[1], x1);
                    let a0_1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w0[2], x2), w0[3], x3);
                    let w1 = decode_sb_150_vbmi_zmm4::<STATES>(
                        rp1.add(b * stride), lut_ptr, tbl_lo, map_lo, map_hi, sh_u16,
                        mask63_u16, mask07_512, mask_sm1_512, m01_512, m02_512, m04_512, zero, bias64,
                    );
                    let a1_0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w1[0], x0), w1[1], x1);
                    let a1_1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w1[2], x2), w1[3], x3);
                    let h = hsum4_512(a0_0, a0_1, a1_0, a1_1);
                    if g0 < ng {
                        let bxs = *bias_xsum.get_unchecked(g0);
                        let xs = *xsc.add(g0);
                        sum0 += ((h[0] - bxs) as f32) * (*sc0.add(g0)) * xs;
                        sum1 += ((h[2] - bxs) as f32) * (*sc1.add(g0)) * xs;
                    }
                    if g1 < ng {
                        let bxs = *bias_xsum.get_unchecked(g1);
                        let xs = *xsc.add(g1);
                        sum0 += ((h[1] - bxs) as f32) * (*sc0.add(g1)) * xs;
                        sum1 += ((h[3] - bxs) as f32) * (*sc1.add(g1)) * xs;
                    }
                }
            }
            out_slice[r - r0] = sum0;
            out_slice[r + 1 - r0] = sum1;
            r += 2;
        }
        while r < r1 {
            let rp = mat.data.as_ptr().add(r * row_stride);
            let sc = layer.group_scales.as_ptr().add(r * ng);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                let x0 = _mm512_loadu_si512(x_blk as *const __m512i);
                let x1 = _mm512_loadu_si512(x_blk.add(64) as *const __m512i);
                let x2 = _mm512_loadu_si512(x_blk.add(128) as *const __m512i);
                let x3 = _mm512_loadu_si512(x_blk.add(192) as *const __m512i);
                let w = decode_sb_150_vbmi_zmm4::<STATES>(
                    rp.add(b * stride), lut_ptr, tbl_lo, map_lo, map_hi, sh_u16,
                    mask63_u16, mask07_512, mask_sm1_512, m01_512, m02_512, m04_512, zero, bias64,
                );
                if IS_G256 {
                    let a = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w[0], x0), w[1], x1), w[2], x2),
                        w[3], x3,
                    );
                    sum += ((hsum512_epi32(a) - *bias_xsum.get_unchecked(b)) as f32) * (*sc.add(b)) * (*xsc.add(b));
                } else {
                    let g0 = b * 2;
                    if g0 < ng {
                        let a = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w[0], x0), w[1], x1);
                        sum += ((hsum512_epi32(a) - *bias_xsum.get_unchecked(g0)) as f32) * (*sc.add(g0)) * (*xsc.add(g0));
                    }
                    let g1 = b * 2 + 1;
                    if g1 < ng {
                        let a = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w[2], x2), w[3], x3);
                        sum += ((hsum512_epi32(a) - *bias_xsum.get_unchecked(g1)) as f32) * (*sc.add(g1)) * (*xsc.add(g1));
                    }
                }
            }
            out_slice[r - r0] = sum;
            r += 1;
        }
    }

    /// 4-row unrolled AVX-512 VNNI (`vpdpbusd`) worker for exact `i8 -> i64` GEMV (`det_mode=2`).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn worker_raw_avx512_impl<const RATE: u8, const STATES: usize>(
        mat: &TrellisDotMatrix,
        x_pad: &[i8],
        bias_xsum_i64: i64,
        out_slice: &mut [i64],
        r0: usize,
        r1: usize,
    ) {
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let lb = mat.config.rate.lane_bytes();
        let row_stride = nb * stride;
        let xp = x_pad.as_ptr();

        let lut_ptr: *const i32 = if RATE == 10 && STATES == 32 {
            mat.luts.proto_u32.as_ptr() as *const i32
        } else if RATE == 10 && STATES == 16 {
            mat.luts.q4_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        } else {
            mat.luts.q8_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        };

        let shuf = if RATE == 6 {
            _mm256_loadu_si256(SHUF_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(SHUF_250.0.as_ptr() as *const __m256i)
        };
        let mul = if RATE == 6 {
            _mm256_loadu_si256(MUL_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(MUL_250.0.as_ptr() as *const __m256i)
        };
        let mask_sm1_128 = _mm_set1_epi8((STATES - 1) as i8);
        let mask_sm1_512 = _mm512_set1_epi8((STATES - 1) as i8);
        let mask07_128 = _mm_set1_epi8(7);
        let zero = _mm512_setzero_si512();
        let state_mask32 = _mm512_set1_epi32((STATES - 1) as i32);
        let v128_u8 = _mm512_set1_epi8(128u8 as i8);
        let q8_sign_tbl = _mm512_loadu_si512(Q8_SIGN_MASK_TBL.0.as_ptr() as *const __m512i);
        let base_0_15 = _mm512_loadu_si512(BASE_0_15_64.0.as_ptr() as *const __m512i);
        let bias64 = _mm512_set1_epi8(TRELLIS_BIAS as i8);

        let mut r = r0;
        while r + 4 <= r1 {
            let rp0 = mat.data.as_ptr().add(r * row_stride);
            let rp1 = rp0.add(row_stride);
            let rp2 = rp1.add(row_stride);
            let rp3 = rp2.add(row_stride);
            let mut tot0 = -bias_xsum_i64;
            let mut tot1 = -bias_xsum_i64;
            let mut tot2 = -bias_xsum_i64;
            let mut tot3 = -bias_xsum_i64;

            let mut b = 0usize;
            while b < nb {
                let b_end = (b + DRAIN_SUPERBLOCKS).min(nb);
                let mut acc0 = zero;
                let mut acc1 = zero;
                let mut acc2 = zero;
                let mut acc3 = zero;
                while b < b_end {
                    let bp0 = rp0.add(b * stride);
                    let bp1 = rp1.add(b * stride);
                    let bp2 = rp2.add(b * stride);
                    let bp3 = rp3.add(b * stride);
                    let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);

                    if RATE == 8 {
                        let x0 = _mm512_loadu_si512(x_blk as *const __m512i);
                        let x1 = _mm512_loadu_si512(x_blk.add(64) as *const __m512i);
                        let x2 = _mm512_loadu_si512(x_blk.add(128) as *const __m512i);
                        let x3 = _mm512_loadu_si512(x_blk.add(192) as *const __m512i);
                        let w0 = decode_sb_200_zmm4(bp0, lut_ptr, mask_sm1_512);
                        acc0 = _mm512_dpbusd_epi32(acc0, w0[0], x0);
                        acc0 = _mm512_dpbusd_epi32(acc0, w0[1], x1);
                        acc0 = _mm512_dpbusd_epi32(acc0, w0[2], x2);
                        acc0 = _mm512_dpbusd_epi32(acc0, w0[3], x3);
                        let w1 = decode_sb_200_zmm4(bp1, lut_ptr, mask_sm1_512);
                        acc1 = _mm512_dpbusd_epi32(acc1, w1[0], x0);
                        acc1 = _mm512_dpbusd_epi32(acc1, w1[1], x1);
                        acc1 = _mm512_dpbusd_epi32(acc1, w1[2], x2);
                        acc1 = _mm512_dpbusd_epi32(acc1, w1[3], x3);
                        let w2 = decode_sb_200_zmm4(bp2, lut_ptr, mask_sm1_512);
                        acc2 = _mm512_dpbusd_epi32(acc2, w2[0], x0);
                        acc2 = _mm512_dpbusd_epi32(acc2, w2[1], x1);
                        acc2 = _mm512_dpbusd_epi32(acc2, w2[2], x2);
                        acc2 = _mm512_dpbusd_epi32(acc2, w2[3], x3);
                        let w3 = decode_sb_200_zmm4(bp3, lut_ptr, mask_sm1_512);
                        acc3 = _mm512_dpbusd_epi32(acc3, w3[0], x0);
                        acc3 = _mm512_dpbusd_epi32(acc3, w3[1], x1);
                        acc3 = _mm512_dpbusd_epi32(acc3, w3[2], x2);
                        acc3 = _mm512_dpbusd_epi32(acc3, w3[3], x3);
                    } else {
                        for lane in 0..TRELLIS_LANES {
                            let loff = lane * lb;
                            let xv = _mm512_loadu_si512(x_blk.add(lane * 64) as *const __m512i);
                            let w0 = decode_lane_u8_avx512::<RATE, STATES>(
                                bp0.add(loff), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                                state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                            );
                            let w1 = decode_lane_u8_avx512::<RATE, STATES>(
                                bp1.add(loff), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                                state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                            );
                            acc0 = _mm512_dpbusd_epi32(acc0, w0, xv);
                            acc1 = _mm512_dpbusd_epi32(acc1, w1, xv);
                            let w2 = decode_lane_u8_avx512::<RATE, STATES>(
                                bp2.add(loff), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                                state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                            );
                            let w3 = decode_lane_u8_avx512::<RATE, STATES>(
                                bp3.add(loff), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                                state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                            );
                            acc2 = _mm512_dpbusd_epi32(acc2, w2, xv);
                            acc3 = _mm512_dpbusd_epi32(acc3, w3, xv);
                        }
                    }
                    b += 1;
                }
                let h = hsum4_512(acc0, acc1, acc2, acc3);
                tot0 += h[0] as i64;
                tot1 += h[1] as i64;
                tot2 += h[2] as i64;
                tot3 += h[3] as i64;
            }
            out_slice[r - r0] = tot0;
            out_slice[r + 1 - r0] = tot1;
            out_slice[r + 2 - r0] = tot2;
            out_slice[r + 3 - r0] = tot3;
            r += 4;
        }

        while r < r1 {
            let rp = mat.data.as_ptr().add(r * row_stride);
            let mut tot = -bias_xsum_i64;
            let mut b = 0usize;
            while b < nb {
                let b_end = (b + DRAIN_SUPERBLOCKS).min(nb);
                let mut acc = zero;
                while b < b_end {
                    let bp = rp.add(b * stride);
                    let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                    if RATE == 8 {
                        let w = decode_sb_200_zmm4(bp, lut_ptr, mask_sm1_512);
                        acc = _mm512_dpbusd_epi32(acc, w[0], _mm512_loadu_si512(x_blk as *const __m512i));
                        acc = _mm512_dpbusd_epi32(acc, w[1], _mm512_loadu_si512(x_blk.add(64) as *const __m512i));
                        acc = _mm512_dpbusd_epi32(acc, w[2], _mm512_loadu_si512(x_blk.add(128) as *const __m512i));
                        acc = _mm512_dpbusd_epi32(acc, w[3], _mm512_loadu_si512(x_blk.add(192) as *const __m512i));
                    } else {
                        for lane in 0..TRELLIS_LANES {
                            let xv = _mm512_loadu_si512(x_blk.add(lane * 64) as *const __m512i);
                            let w = decode_lane_u8_avx512::<RATE, STATES>(
                                bp.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                                state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                            );
                            acc = _mm512_dpbusd_epi32(acc, w, xv);
                        }
                    }
                    b += 1;
                }
                tot += hsum512_epi32(acc) as i64;
            }
            out_slice[r - r0] = tot;
            r += 1;
        }
    }

    pub unsafe fn worker_raw_avx512(
        mat: &TrellisDotMatrix,
        x_pad: &[i8],
        bias_xsum_i64: i64,
        out_slice: &mut [i64],
        r0: usize,
        r1: usize,
    ) {
        if mat.config.rate == BetaTrellisRate::Bpw150 && std::is_x86_feature_detected!("avx512vbmi") {
            match mat.config.num_states {
                8 => worker_raw_150_vbmi::<8>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
                16 => worker_raw_150_vbmi::<16>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
                32 => worker_raw_150_vbmi::<32>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
                _ => unreachable!(),
            }
            return;
        }
        match (mat.config.rate, mat.config.num_states) {
            (BetaTrellisRate::Bpw150, 8) => worker_raw_avx512_impl::<6, 8>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 16) => worker_raw_avx512_impl::<6, 16>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 32) => worker_raw_avx512_impl::<6, 32>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 8) => worker_raw_avx512_impl::<8, 8>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 16) => worker_raw_avx512_impl::<8, 16>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 32) => worker_raw_avx512_impl::<8, 32>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 8) => worker_raw_avx512_impl::<10, 8>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 16) => worker_raw_avx512_impl::<10, 16>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 32) => worker_raw_avx512_impl::<10, 32>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            _ => unreachable!(),
        }
    }

    /// 4-row unrolled AVX-512 VNNI grouped GEMV worker (`G128` or `G256`).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn worker_grouped_avx512_impl<const RATE: u8, const STATES: usize, const IS_G256: bool>(
        layer: &TrellisGroupedDotMatrix,
        x_q: &[i8],
        x_scales: &[f32],
        bias_xsum: &[i32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let lb = mat.config.rate.lane_bytes();
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let xp = x_q.as_ptr();
        let xsc = x_scales.as_ptr();

        let lut_ptr: *const i32 = if RATE == 10 && STATES == 32 {
            mat.luts.proto_u32.as_ptr() as *const i32
        } else if RATE == 10 && STATES == 16 {
            mat.luts.q4_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        } else {
            mat.luts.q8_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        };

        let shuf = if RATE == 6 {
            _mm256_loadu_si256(SHUF_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(SHUF_250.0.as_ptr() as *const __m256i)
        };
        let mul = if RATE == 6 {
            _mm256_loadu_si256(MUL_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(MUL_250.0.as_ptr() as *const __m256i)
        };
        let mask_sm1_128 = _mm_set1_epi8((STATES - 1) as i8);
        let mask_sm1_512 = _mm512_set1_epi8((STATES - 1) as i8);
        let mask07_128 = _mm_set1_epi8(7);
        let zero = _mm512_setzero_si512();
        let state_mask32 = _mm512_set1_epi32((STATES - 1) as i32);
        let v128_u8 = _mm512_set1_epi8(128u8 as i8);
        let q8_sign_tbl = _mm512_loadu_si512(Q8_SIGN_MASK_TBL.0.as_ptr() as *const __m512i);
        let base_0_15 = _mm512_loadu_si512(BASE_0_15_64.0.as_ptr() as *const __m512i);
        let bias64 = _mm512_set1_epi8(TRELLIS_BIAS as i8);

        let mut r = r0;
        while r + 4 <= r1 {
            let rp0 = mat.data.as_ptr().add(r * row_stride);
            let rp1 = rp0.add(row_stride);
            let rp2 = rp1.add(row_stride);
            let rp3 = rp2.add(row_stride);
            let sc0 = layer.group_scales.as_ptr().add(r * ng);
            let sc1 = sc0.add(ng);
            let sc2 = sc1.add(ng);
            let sc3 = sc2.add(ng);
            let mut sum0 = 0.0f32;
            let mut sum1 = 0.0f32;
            let mut sum2 = 0.0f32;
            let mut sum3 = 0.0f32;

            for b in 0..nb {
                let bp0 = rp0.add(b * stride);
                let bp1 = rp1.add(b * stride);
                let bp2 = rp2.add(b * stride);
                let bp3 = rp3.add(b * stride);
                let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);

                if RATE == 8 {
                    let x0 = _mm512_loadu_si512(x_blk as *const __m512i);
                    let x1 = _mm512_loadu_si512(x_blk.add(64) as *const __m512i);
                    let x2 = _mm512_loadu_si512(x_blk.add(128) as *const __m512i);
                    let x3 = _mm512_loadu_si512(x_blk.add(192) as *const __m512i);
                    if IS_G256 {
                        let w0 = decode_sb_200_zmm4(bp0, lut_ptr, mask_sm1_512);
                        let a0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w0[0], x0), w0[1], x1), w0[2], x2), w0[3], x3);
                        let w1 = decode_sb_200_zmm4(bp1, lut_ptr, mask_sm1_512);
                        let a1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w1[0], x0), w1[1], x1), w1[2], x2), w1[3], x3);
                        let w2 = decode_sb_200_zmm4(bp2, lut_ptr, mask_sm1_512);
                        let a2 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w2[0], x0), w2[1], x1), w2[2], x2), w2[3], x3);
                        let w3 = decode_sb_200_zmm4(bp3, lut_ptr, mask_sm1_512);
                        let a3 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w3[0], x0), w3[1], x1), w3[2], x2), w3[3], x3);
                        let h = hsum4_512(a0, a1, a2, a3);
                        let bxs = *bias_xsum.get_unchecked(b);
                        let xs = *xsc.add(b);
                        sum0 += ((h[0] - bxs) as f32) * (*sc0.add(b)) * xs;
                        sum1 += ((h[1] - bxs) as f32) * (*sc1.add(b)) * xs;
                        sum2 += ((h[2] - bxs) as f32) * (*sc2.add(b)) * xs;
                        sum3 += ((h[3] - bxs) as f32) * (*sc3.add(b)) * xs;
                    } else {
                        let w0 = decode_sb_200_zmm4(bp0, lut_ptr, mask_sm1_512);
                        let a0_0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w0[0], x0), w0[1], x1);
                        let a0_1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w0[2], x2), w0[3], x3);
                        let w1 = decode_sb_200_zmm4(bp1, lut_ptr, mask_sm1_512);
                        let a1_0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w1[0], x0), w1[1], x1);
                        let a1_1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w1[2], x2), w1[3], x3);
                        let w2 = decode_sb_200_zmm4(bp2, lut_ptr, mask_sm1_512);
                        let a2_0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w2[0], x0), w2[1], x1);
                        let a2_1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w2[2], x2), w2[3], x3);
                        let w3 = decode_sb_200_zmm4(bp3, lut_ptr, mask_sm1_512);
                        let a3_0 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w3[0], x0), w3[1], x1);
                        let a3_1 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(zero, w3[2], x2), w3[3], x3);
                        let g0 = b * 2;
                        if g0 < ng {
                            let h = hsum4_512(a0_0, a1_0, a2_0, a3_0);
                            let bxs = *bias_xsum.get_unchecked(g0);
                            let xs = *xsc.add(g0);
                            sum0 += ((h[0] - bxs) as f32) * (*sc0.add(g0)) * xs;
                            sum1 += ((h[1] - bxs) as f32) * (*sc1.add(g0)) * xs;
                            sum2 += ((h[2] - bxs) as f32) * (*sc2.add(g0)) * xs;
                            sum3 += ((h[3] - bxs) as f32) * (*sc3.add(g0)) * xs;
                        }
                        let g1 = b * 2 + 1;
                        if g1 < ng {
                            let h = hsum4_512(a0_1, a1_1, a2_1, a3_1);
                            let bxs = *bias_xsum.get_unchecked(g1);
                            let xs = *xsc.add(g1);
                            sum0 += ((h[0] - bxs) as f32) * (*sc0.add(g1)) * xs;
                            sum1 += ((h[1] - bxs) as f32) * (*sc1.add(g1)) * xs;
                            sum2 += ((h[2] - bxs) as f32) * (*sc2.add(g1)) * xs;
                            sum3 += ((h[3] - bxs) as f32) * (*sc3.add(g1)) * xs;
                        }
                    }
                    continue;
                }

                if IS_G256 {
                    let mut a0 = zero;
                    let mut a1 = zero;
                    let mut a2 = zero;
                    let mut a3 = zero;
                    for lane in 0..TRELLIS_LANES {
                        let loff = lane * lb;
                        let xv = _mm512_loadu_si512(x_blk.add(lane * 64) as *const __m512i);
                        let w0 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp0.add(loff), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        let w1 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp1.add(loff), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        a0 = _mm512_dpbusd_epi32(a0, w0, xv);
                        a1 = _mm512_dpbusd_epi32(a1, w1, xv);
                        let w2 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp2.add(loff), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        let w3 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp3.add(loff), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        a2 = _mm512_dpbusd_epi32(a2, w2, xv);
                        a3 = _mm512_dpbusd_epi32(a3, w3, xv);
                    }
                    let h = hsum4_512(a0, a1, a2, a3);
                    let bxs = *bias_xsum.get_unchecked(b);
                    let xs = *xsc.add(b);
                    sum0 += ((h[0] - bxs) as f32) * (*sc0.add(b)) * xs;
                    sum1 += ((h[1] - bxs) as f32) * (*sc1.add(b)) * xs;
                    sum2 += ((h[2] - bxs) as f32) * (*sc2.add(b)) * xs;
                    sum3 += ((h[3] - bxs) as f32) * (*sc3.add(b)) * xs;
                } else {
                    for h_idx in 0..2usize {
                        let g_idx = b * 2 + h_idx;
                        if g_idx >= ng {
                            break;
                        }
                        let l0 = h_idx * 2;
                        let l1 = l0 + 1;
                        let xv0 = _mm512_loadu_si512(x_blk.add(l0 * 64) as *const __m512i);
                        let xv1 = _mm512_loadu_si512(x_blk.add(l1 * 64) as *const __m512i);

                        let w0_0 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp0.add(l0 * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        let w1_0 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp1.add(l0 * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        let mut a0 = _mm512_dpbusd_epi32(zero, w0_0, xv0);
                        let mut a1 = _mm512_dpbusd_epi32(zero, w1_0, xv0);
                        let w2_0 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp2.add(l0 * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        let w3_0 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp3.add(l0 * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        let mut a2 = _mm512_dpbusd_epi32(zero, w2_0, xv0);
                        let mut a3 = _mm512_dpbusd_epi32(zero, w3_0, xv0);

                        let w0_1 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp0.add(l1 * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        let w1_1 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp1.add(l1 * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        a0 = _mm512_dpbusd_epi32(a0, w0_1, xv1);
                        a1 = _mm512_dpbusd_epi32(a1, w1_1, xv1);
                        let w2_1 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp2.add(l1 * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        let w3_1 = decode_lane_u8_avx512::<RATE, STATES>(
                            bp3.add(l1 * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        a2 = _mm512_dpbusd_epi32(a2, w2_1, xv1);
                        a3 = _mm512_dpbusd_epi32(a3, w3_1, xv1);

                        let h = hsum4_512(a0, a1, a2, a3);
                        let bxs = *bias_xsum.get_unchecked(g_idx);
                        let xs = *xsc.add(g_idx);
                        sum0 += ((h[0] - bxs) as f32) * (*sc0.add(g_idx)) * xs;
                        sum1 += ((h[1] - bxs) as f32) * (*sc1.add(g_idx)) * xs;
                        sum2 += ((h[2] - bxs) as f32) * (*sc2.add(g_idx)) * xs;
                        sum3 += ((h[3] - bxs) as f32) * (*sc3.add(g_idx)) * xs;
                    }
                }
            }
            out_slice[r - r0] = sum0;
            out_slice[r + 1 - r0] = sum1;
            out_slice[r + 2 - r0] = sum2;
            out_slice[r + 3 - r0] = sum3;
            r += 4;
        }

        while r < r1 {
            let rp = mat.data.as_ptr().add(r * row_stride);
            let sc = layer.group_scales.as_ptr().add(r * ng);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let bp = rp.add(b * stride);
                let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                if IS_G256 {
                    let mut a = zero;
                    for lane in 0..TRELLIS_LANES {
                        let xv = _mm512_loadu_si512(x_blk.add(lane * 64) as *const __m512i);
                        let w = decode_lane_u8_avx512::<RATE, STATES>(
                            bp.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        a = _mm512_dpbusd_epi32(a, w, xv);
                    }
                    let dot = hsum512_epi32(a) - *bias_xsum.get_unchecked(b);
                    sum += (dot as f32) * (*sc.add(b)) * (*xsc.add(b));
                } else {
                    for h_idx in 0..2usize {
                        let g_idx = b * 2 + h_idx;
                        if g_idx >= ng {
                            break;
                        }
                        let mut a = zero;
                        for sub in 0..2usize {
                            let lane = h_idx * 2 + sub;
                            let xv = _mm512_loadu_si512(x_blk.add(lane * 64) as *const __m512i);
                            let w = decode_lane_u8_avx512::<RATE, STATES>(
                                bp.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                                state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                            );
                            a = _mm512_dpbusd_epi32(a, w, xv);
                        }
                        let dot = hsum512_epi32(a) - *bias_xsum.get_unchecked(g_idx);
                        sum += (dot as f32) * (*sc.add(g_idx)) * (*xsc.add(g_idx));
                    }
                }
            }
            out_slice[r - r0] = sum;
            r += 1;
        }
    }

    pub unsafe fn worker_grouped_avx512(
        layer: &TrellisGroupedDotMatrix,
        x_q: &[i8],
        x_scales: &[f32],
        bias_xsum: &[i32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let is_g256 = layer.group_chunks == 64;
        if layer.mat.config.rate == BetaTrellisRate::Bpw150
            && std::is_x86_feature_detected!("avx512vbmi")
        {
            match (layer.mat.config.num_states, is_g256) {
                (8, false) => worker_grouped_150_vbmi::<8, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
                (16, false) => worker_grouped_150_vbmi::<16, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
                (32, false) => worker_grouped_150_vbmi::<32, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
                (8, true) => worker_grouped_150_vbmi::<8, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
                (16, true) => worker_grouped_150_vbmi::<16, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
                (32, true) => worker_grouped_150_vbmi::<32, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
                _ => unreachable!(),
            }
            return;
        }
        match (layer.mat.config.rate, layer.mat.config.num_states, is_g256) {
            (BetaTrellisRate::Bpw150, 8, false) => worker_grouped_avx512_impl::<6, 8, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 16, false) => worker_grouped_avx512_impl::<6, 16, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 32, false) => worker_grouped_avx512_impl::<6, 32, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 8, false) => worker_grouped_avx512_impl::<8, 8, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 16, false) => worker_grouped_avx512_impl::<8, 16, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 32, false) => worker_grouped_avx512_impl::<8, 32, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 8, false) => worker_grouped_avx512_impl::<10, 8, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 16, false) => worker_grouped_avx512_impl::<10, 16, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 32, false) => worker_grouped_avx512_impl::<10, 32, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 8, true) => worker_grouped_avx512_impl::<6, 8, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 16, true) => worker_grouped_avx512_impl::<6, 16, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 32, true) => worker_grouped_avx512_impl::<6, 32, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 8, true) => worker_grouped_avx512_impl::<8, 8, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 16, true) => worker_grouped_avx512_impl::<8, 16, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 32, true) => worker_grouped_avx512_impl::<8, 32, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 8, true) => worker_grouped_avx512_impl::<10, 8, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 16, true) => worker_grouped_avx512_impl::<10, 16, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 32, true) => worker_grouped_avx512_impl::<10, 32, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            _ => unreachable!(),
        }
    }

    /// AVX-512F vectorized per-group symmetric `f32 -> i8` quantization + fused `64 * sum(x_q)` computation.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn quantize_groups_and_bias_xsums_avx512(
        src: &[f32],
        num_groups: usize,
        group_elems: usize,
        qmax_f: f32,
        dst_xq: &mut [i8],
        dst_xsc: &mut [f32],
        dst_bxs: &mut [i32],
    ) {
        let abs_mask = _mm512_set1_epi32(0x7FFF_FFFF);
        let sign_mask = _mm512_set1_epi32(i32::MIN);
        let almost_half = _mm512_set1_epi32(0x3EFF_FFFFu32 as i32);
        let qmax_i = qmax_f as i32;
        let v_qmax_i = _mm512_set1_epi32(qmax_i);
        let v_neg_qmax_i = _mm512_set1_epi32(-qmax_i);
        let ones = _mm512_set1_epi8(1);
        let zero = _mm512_setzero_si512();
        let sp = src.as_ptr();
        let dp = dst_xq.as_mut_ptr();

        for g in 0..num_groups {
            let base = g * group_elems;
            let mut vmax = _mm512_setzero_ps();
            let mut i = 0usize;
            while i < group_elems {
                let v = _mm512_loadu_ps(sp.add(base + i));
                let av = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(v), abs_mask));
                vmax = _mm512_max_ps(vmax, av);
                i += 16;
            }
            let amax = _mm512_reduce_max_ps(vmax);
            let s = amax / qmax_f;
            *dst_xsc.get_unchecked_mut(g) = s;
            if s > 1e-15 {
                let v_inv_s = _mm512_set1_ps(1.0 / s);
                let mut i = 0usize;
                while i < group_elems {
                    let v = _mm512_loadu_ps(sp.add(base + i));
                    let scaled = _mm512_mul_ps(v, v_inv_s);
                    let sgn = _mm512_and_si512(_mm512_castps_si512(scaled), sign_mask);
                    let adj_half = _mm512_castsi512_ps(_mm512_or_si512(almost_half, sgn));
                    let rounded = _mm512_cvttps_epi32(_mm512_add_ps(scaled, adj_half));
                    let clamped = _mm512_max_epi32(_mm512_min_epi32(rounded, v_qmax_i), v_neg_qmax_i);
                    let qi8 = _mm512_cvtsepi32_epi8(clamped);
                    _mm_storeu_si128(dp.add(base + i) as *mut __m128i, qi8);
                    i += 16;
                }
                let mut acc_s = zero;
                let mut j = 0usize;
                while j < group_elems {
                    acc_s = _mm512_dpbusd_epi32(acc_s, ones, _mm512_loadu_si512(dp.add(base + j) as *const __m512i));
                    j += 64;
                }
                *dst_bxs.get_unchecked_mut(g) = hsum512_epi32(acc_s) << 6;
            } else {
                std::ptr::write_bytes(dp.add(base), 0, group_elems);
                *dst_bxs.get_unchecked_mut(g) = 0;
            }
        }
    }

    /// Compute `64 * sum_{j in group g} x_q[j]` for every group `g` using AVX-512 VNNI.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub unsafe fn compute_bias_xsums_avx512(
        x_q: &[i8],
        num_groups: usize,
        is_g256: bool,
        out: &mut [i32],
    ) {
        let ones = _mm512_set1_epi8(1);
        let zero = _mm512_setzero_si512();
        let xp = x_q.as_ptr();
        if is_g256 {
            for g in 0..num_groups {
                let off = g * 256;
                let s = _mm512_dpbusd_epi32(
                    _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(
                            _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(xp.add(off) as *const __m512i)),
                            ones,
                            _mm512_loadu_si512(xp.add(off + 64) as *const __m512i),
                        ),
                        ones,
                        _mm512_loadu_si512(xp.add(off + 128) as *const __m512i),
                    ),
                    ones,
                    _mm512_loadu_si512(xp.add(off + 192) as *const __m512i),
                );
                *out.get_unchecked_mut(g) = hsum512_epi32(s) << 6;
            }
        } else {
            for g in 0..num_groups {
                let off = g * 128;
                let s = _mm512_dpbusd_epi32(
                    _mm512_dpbusd_epi32(zero, ones, _mm512_loadu_si512(xp.add(off) as *const __m512i)),
                    ones,
                    _mm512_loadu_si512(xp.add(off + 64) as *const __m512i),
                );
                *out.get_unchecked_mut(g) = hsum512_epi32(s) << 6;
            }
        }
    }

    // ------------------------------------------------------------------------
    // AVX2 Fallback (`vpshufb + vpmullw + vpgatherdd + vpmaddubsw + vpmaddwd`)
    // ------------------------------------------------------------------------

    /// Decode one 16-chunk (64-weight) sub-trellis lane into two biased `u8` `__m256i` vectors (`w + 64`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn decode_lane_u8_avx2<const RATE: u8, const STATES: usize>(
        p: *const u8,
        lut_ptr: *const i32,
        shuf: __m256i,
        mul: __m256i,
        mask_sm1_128: __m128i,
        mask07_128: __m128i,
        v128_256: __m256i,
        base_0_15_256: __m256i,
        bias64_256: __m256i,
    ) -> (__m256i, __m256i) {
        if RATE == 6 {
            let lo8 = _mm_loadl_epi64(p as *const __m128i);
            let hi4 = _mm_cvtsi32_si128((p.add(8) as *const i32).read_unaligned());
            let raw256 = _mm256_broadcastsi128_si256(_mm_unpacklo_epi64(lo8, hi4));
            let s = _mm256_shuffle_epi8(raw256, shuf);
            let codes16 = _mm256_srli_epi16::<10>(_mm256_mullo_epi16(s, mul));
            let c_lo = _mm256_castsi256_si128(codes16);
            let c_hi = _mm256_extracti128_si256::<1>(codes16);
            let codes8 = _mm_packus_epi16(c_lo, c_hi);
            let br8 = _mm_and_si128(_mm_srli_epi16::<3>(codes8), mask07_128);
            let states8 = if STATES == 8 {
                _mm_bslli_si128::<1>(br8)
            } else {
                let br1 = _mm_bslli_si128::<1>(br8);
                let br2 = _mm_bslli_si128::<2>(br8);
                _mm_and_si128(_mm_or_si128(_mm_slli_epi16::<3>(br2), br1), mask_sm1_128)
            };
            let st_lo = _mm256_cvtepu8_epi32(states8);
            let st_hi = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(states8));
            let cd_lo = _mm256_cvtepu8_epi32(codes8);
            let cd_hi = _mm256_cvtepu8_epi32(_mm_srli_si128::<8>(codes8));
            let idx_lo = _mm256_or_si256(_mm256_slli_epi32::<6>(st_lo), cd_lo);
            let idx_hi = _mm256_or_si256(_mm256_slli_epi32::<6>(st_hi), cd_hi);
            (
                _mm256_i32gather_epi32::<4>(lut_ptr, idx_lo),
                _mm256_i32gather_epi32::<4>(lut_ptr, idx_hi),
            )
        } else if RATE == 8 {
            let raw = _mm_loadu_si128(p as *const __m128i);
            let prev = _mm_bslli_si128::<1>(raw);
            let states = _mm_and_si128(_mm_srli_epi16::<3>(prev), mask_sm1_128);
            let lo16 = _mm_unpacklo_epi8(raw, states);
            let hi16 = _mm_unpackhi_epi8(raw, states);
            let idx_lo = _mm256_cvtepu16_epi32(lo16);
            let idx_hi = _mm256_cvtepu16_epi32(hi16);
            (
                _mm256_i32gather_epi32::<4>(lut_ptr, idx_lo),
                _mm256_i32gather_epi32::<4>(lut_ptr, idx_hi),
            )
        } else {
            // RATE == 10 (2.50 bpw, all depth-1)
            let lo16 = _mm_loadu_si128(p as *const __m128i);
            let hi4 = _mm_cvtsi32_si128((p.add(16) as *const i32).read_unaligned());
            let hi10 = _mm_alignr_epi8::<10>(hi4, lo16);
            let raw256 = _mm256_inserti128_si256::<1>(_mm256_castsi128_si256(lo16), hi10);
            let s = _mm256_shuffle_epi8(raw256, shuf);
            let codes16 = _mm256_srli_epi16::<6>(_mm256_mullo_epi16(s, mul));
            let c_lo128 = _mm256_castsi256_si128(codes16);
            let c_hi128 = _mm256_extracti128_si256::<1>(codes16);
            let prev_lo128 = _mm_bslli_si128::<2>(c_lo128);
            let prev_hi128 = _mm_alignr_epi8::<14>(c_hi128, c_lo128);
            let sm1_32 = _mm256_set1_epi32((STATES - 1) as i32);
            let st_lo = _mm256_and_si256(_mm256_srli_epi32::<3>(_mm256_cvtepu16_epi32(prev_lo128)), sm1_32);
            let st_hi = _mm256_and_si256(_mm256_srli_epi32::<3>(_mm256_cvtepu16_epi32(prev_hi128)), sm1_32);
            let cd_lo = _mm256_cvtepu16_epi32(c_lo128);
            let cd_hi = _mm256_cvtepu16_epi32(c_hi128);

            if STATES == 8 {
                let idx_lo = _mm256_or_si256(_mm256_slli_epi32::<10>(st_lo), cd_lo);
                let idx_hi = _mm256_or_si256(_mm256_slli_epi32::<10>(st_hi), cd_hi);
                (
                    _mm256_i32gather_epi32::<4>(lut_ptr, idx_lo),
                    _mm256_i32gather_epi32::<4>(lut_ptr, idx_hi),
                )
            } else if STATES == 16 {
                let m3 = _mm256_set1_epi32(3);
                let tu_lo = _mm256_or_si256(_mm256_slli_epi32::<2>(_mm256_srli_epi32::<3>(cd_lo)), _mm256_and_si256(cd_lo, m3));
                let tu_hi = _mm256_or_si256(_mm256_slli_epi32::<2>(_mm256_srli_epi32::<3>(cd_hi)), _mm256_and_si256(cd_hi, m3));
                let v_lo = _mm256_i32gather_epi32::<4>(lut_ptr, _mm256_or_si256(_mm256_slli_epi32::<9>(st_lo), tu_lo));
                let v_hi = _mm256_i32gather_epi32::<4>(lut_ptr, _mm256_or_si256(_mm256_slli_epi32::<9>(st_hi), tu_hi));
                let neg_lo = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<29>(cd_lo));
                let neg_hi = _mm256_srai_epi32::<31>(_mm256_slli_epi32::<29>(cd_hi));
                (
                    _mm256_blendv_epi8(v_lo, _mm256_sub_epi8(v128_256, v_lo), neg_lo),
                    _mm256_blendv_epi8(v_hi, _mm256_sub_epi8(v128_256, v_hi), neg_hi),
                )
            } else {
                // STATES == 32: 16 KiB prototype gather + AVX2 Q_8 permute/sign/bias.
                let pidx_lo = _mm256_or_si256(_mm256_slli_epi32::<7>(st_lo), _mm256_srli_epi32::<3>(cd_lo));
                let pidx_hi = _mm256_or_si256(_mm256_slli_epi32::<7>(st_hi), _mm256_srli_epi32::<3>(cd_hi));
                let p_lo = _mm256_i32gather_epi32::<4>(lut_ptr, pidx_lo);
                let p_hi = _mm256_i32gather_epi32::<4>(lut_ptr, pidx_hi);
                let m7 = _mm256_set1_epi32(7);
                let q_lo = _mm256_and_si256(cd_lo, m7);
                let q_hi = _mm256_and_si256(cd_hi, m7);
                let px_tbl = _mm256_loadu_si256(Q8_PERM_XOR_TBL.0.as_ptr() as *const __m256i);
                let sm_tbl = _mm256_loadu_si256(Q8_SIGN_MASK_TBL.0.as_ptr() as *const __m256i);

                let px_lo = _mm256_permutevar8x32_epi32(px_tbl, q_lo);
                let sm_lo = _mm256_permutevar8x32_epi32(sm_tbl, q_lo);
                let perm_lo = _mm256_shuffle_epi8(p_lo, _mm256_xor_si256(base_0_15_256, px_lo));
                let w_lo = _mm256_add_epi8(_mm256_sub_epi8(_mm256_xor_si256(perm_lo, sm_lo), sm_lo), bias64_256);

                let px_hi = _mm256_permutevar8x32_epi32(px_tbl, q_hi);
                let sm_hi = _mm256_permutevar8x32_epi32(sm_tbl, q_hi);
                let perm_hi = _mm256_shuffle_epi8(p_hi, _mm256_xor_si256(base_0_15_256, px_hi));
                let w_hi = _mm256_add_epi8(_mm256_sub_epi8(_mm256_xor_si256(perm_hi, sm_hi), sm_hi), bias64_256);
                (w_lo, w_hi)
            }
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn worker_raw_avx2_impl<const RATE: u8, const STATES: usize>(
        mat: &TrellisDotMatrix,
        x_pad: &[i8],
        bias_xsum_i64: i64,
        out_slice: &mut [i64],
        r0: usize,
        r1: usize,
    ) {
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let lb = mat.config.rate.lane_bytes();
        let row_stride = nb * stride;
        let xp = x_pad.as_ptr();

        let lut_ptr: *const i32 = if RATE == 10 && STATES == 32 {
            mat.luts.proto_u32.as_ptr() as *const i32
        } else if RATE == 10 && STATES == 16 {
            mat.luts.q4_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        } else {
            mat.luts.q8_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        };

        let shuf = if RATE == 6 {
            _mm256_loadu_si256(SHUF_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(SHUF_250.0.as_ptr() as *const __m256i)
        };
        let mul = if RATE == 6 {
            _mm256_loadu_si256(MUL_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(MUL_250.0.as_ptr() as *const __m256i)
        };
        let mask_sm1_128 = _mm_set1_epi8((STATES - 1) as i8);
        let mask07_128 = _mm_set1_epi8(7);
        let ones16 = _mm256_set1_epi16(1);
        let v128_256 = _mm256_set1_epi8(128u8 as i8);
        let base_0_15_256 = _mm256_loadu_si256(BASE_0_15_64.0.as_ptr() as *const __m256i);
        let bias64_256 = _mm256_set1_epi8(TRELLIS_BIAS as i8);

        let mut r = r0;
        while r + 2 <= r1 {
            let rp0 = mat.data.as_ptr().add(r * row_stride);
            let rp1 = rp0.add(row_stride);
            let mut tot0 = -bias_xsum_i64;
            let mut tot1 = -bias_xsum_i64;
            let mut b = 0usize;
            while b < nb {
                let b_end = (b + DRAIN_SUPERBLOCKS).min(nb);
                let mut acc0 = _mm256_setzero_si256();
                let mut acc1 = _mm256_setzero_si256();
                while b < b_end {
                    let bp0 = rp0.add(b * stride);
                    let bp1 = rp1.add(b * stride);
                    let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                    for lane in 0..TRELLIS_LANES {
                        let x_lo = _mm256_loadu_si256(x_blk.add(lane * 64) as *const __m256i);
                        let x_hi = _mm256_loadu_si256(x_blk.add(lane * 64 + 32) as *const __m256i);
                        let (w0_lo, w0_hi) = decode_lane_u8_avx2::<RATE, STATES>(
                            bp0.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128,
                            v128_256, base_0_15_256, bias64_256,
                        );
                        let (w1_lo, w1_hi) = decode_lane_u8_avx2::<RATE, STATES>(
                            bp1.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128,
                            v128_256, base_0_15_256, bias64_256,
                        );
                        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0_lo, x_lo), ones16));
                        acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_maddubs_epi16(w0_hi, x_hi), ones16));
                        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1_lo, x_lo), ones16));
                        acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_maddubs_epi16(w1_hi, x_hi), ones16));
                    }
                    b += 1;
                }
                tot0 += hsum256_epi32(acc0) as i64;
                tot1 += hsum256_epi32(acc1) as i64;
            }
            out_slice[r - r0] = tot0;
            out_slice[r + 1 - r0] = tot1;
            r += 2;
        }

        while r < r1 {
            let rp = mat.data.as_ptr().add(r * row_stride);
            let mut tot = -bias_xsum_i64;
            let mut b = 0usize;
            while b < nb {
                let b_end = (b + DRAIN_SUPERBLOCKS).min(nb);
                let mut acc = _mm256_setzero_si256();
                while b < b_end {
                    let bp = rp.add(b * stride);
                    let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                    for lane in 0..TRELLIS_LANES {
                        let x_lo = _mm256_loadu_si256(x_blk.add(lane * 64) as *const __m256i);
                        let x_hi = _mm256_loadu_si256(x_blk.add(lane * 64 + 32) as *const __m256i);
                        let (w_lo, w_hi) = decode_lane_u8_avx2::<RATE, STATES>(
                            bp.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128,
                            v128_256, base_0_15_256, bias64_256,
                        );
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, x_lo), ones16));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, x_hi), ones16));
                    }
                    b += 1;
                }
                tot += hsum256_epi32(acc) as i64;
            }
            out_slice[r - r0] = tot;
            r += 1;
        }
    }

    pub unsafe fn worker_raw_avx2(
        mat: &TrellisDotMatrix,
        x_pad: &[i8],
        bias_xsum_i64: i64,
        out_slice: &mut [i64],
        r0: usize,
        r1: usize,
    ) {
        match (mat.config.rate, mat.config.num_states) {
            (BetaTrellisRate::Bpw150, 8) => worker_raw_avx2_impl::<6, 8>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 16) => worker_raw_avx2_impl::<6, 16>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 32) => worker_raw_avx2_impl::<6, 32>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 8) => worker_raw_avx2_impl::<8, 8>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 16) => worker_raw_avx2_impl::<8, 16>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 32) => worker_raw_avx2_impl::<8, 32>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 8) => worker_raw_avx2_impl::<10, 8>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 16) => worker_raw_avx2_impl::<10, 16>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 32) => worker_raw_avx2_impl::<10, 32>(mat, x_pad, bias_xsum_i64, out_slice, r0, r1),
            _ => unreachable!(),
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn worker_grouped_avx2_impl<const RATE: u8, const STATES: usize, const IS_G256: bool>(
        layer: &TrellisGroupedDotMatrix,
        x_q: &[i8],
        x_scales: &[f32],
        bias_xsum: &[i32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let lb = mat.config.rate.lane_bytes();
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let xp = x_q.as_ptr();
        let xsc = x_scales.as_ptr();

        let lut_ptr: *const i32 = if RATE == 10 && STATES == 32 {
            mat.luts.proto_u32.as_ptr() as *const i32
        } else if RATE == 10 && STATES == 16 {
            mat.luts.q4_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        } else {
            mat.luts.q8_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        };

        let shuf = if RATE == 6 {
            _mm256_loadu_si256(SHUF_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(SHUF_250.0.as_ptr() as *const __m256i)
        };
        let mul = if RATE == 6 {
            _mm256_loadu_si256(MUL_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(MUL_250.0.as_ptr() as *const __m256i)
        };
        let mask_sm1_128 = _mm_set1_epi8((STATES - 1) as i8);
        let mask07_128 = _mm_set1_epi8(7);
        let ones16 = _mm256_set1_epi16(1);
        let v128_256 = _mm256_set1_epi8(128u8 as i8);
        let base_0_15_256 = _mm256_loadu_si256(BASE_0_15_64.0.as_ptr() as *const __m256i);
        let bias64_256 = _mm256_set1_epi8(TRELLIS_BIAS as i8);

        for r in r0..r1 {
            let rp = mat.data.as_ptr().add(r * row_stride);
            let sc = layer.group_scales.as_ptr().add(r * ng);
            let mut sum = 0.0f32;
            for b in 0..nb {
                let bp = rp.add(b * stride);
                let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                if IS_G256 {
                    let mut acc = _mm256_setzero_si256();
                    for lane in 0..TRELLIS_LANES {
                        let x_lo = _mm256_loadu_si256(x_blk.add(lane * 64) as *const __m256i);
                        let x_hi = _mm256_loadu_si256(x_blk.add(lane * 64 + 32) as *const __m256i);
                        let (w_lo, w_hi) = decode_lane_u8_avx2::<RATE, STATES>(
                            bp.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128,
                            v128_256, base_0_15_256, bias64_256,
                        );
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, x_lo), ones16));
                        acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, x_hi), ones16));
                    }
                    let dot = hsum256_epi32(acc) - *bias_xsum.get_unchecked(b);
                    sum += (dot as f32) * (*sc.add(b)) * (*xsc.add(b));
                } else {
                    for h_idx in 0..2usize {
                        let g_idx = b * 2 + h_idx;
                        if g_idx >= ng {
                            break;
                        }
                        let mut acc = _mm256_setzero_si256();
                        for sub in 0..2usize {
                            let lane = h_idx * 2 + sub;
                            let x_lo = _mm256_loadu_si256(x_blk.add(lane * 64) as *const __m256i);
                            let x_hi = _mm256_loadu_si256(x_blk.add(lane * 64 + 32) as *const __m256i);
                            let (w_lo, w_hi) = decode_lane_u8_avx2::<RATE, STATES>(
                                bp.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128,
                                v128_256, base_0_15_256, bias64_256,
                            );
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w_lo, x_lo), ones16));
                            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(_mm256_maddubs_epi16(w_hi, x_hi), ones16));
                        }
                        let dot = hsum256_epi32(acc) - *bias_xsum.get_unchecked(g_idx);
                        sum += (dot as f32) * (*sc.add(g_idx)) * (*xsc.add(g_idx));
                    }
                }
            }
            out_slice[r - r0] = sum;
        }
    }

    pub unsafe fn worker_grouped_avx2(
        layer: &TrellisGroupedDotMatrix,
        x_q: &[i8],
        x_scales: &[f32],
        bias_xsum: &[i32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let is_g256 = layer.group_chunks == 64;
        match (layer.mat.config.rate, layer.mat.config.num_states, is_g256) {
            (BetaTrellisRate::Bpw150, 8, false) => worker_grouped_avx2_impl::<6, 8, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 16, false) => worker_grouped_avx2_impl::<6, 16, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 32, false) => worker_grouped_avx2_impl::<6, 32, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 8, false) => worker_grouped_avx2_impl::<8, 8, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 16, false) => worker_grouped_avx2_impl::<8, 16, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 32, false) => worker_grouped_avx2_impl::<8, 32, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 8, false) => worker_grouped_avx2_impl::<10, 8, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 16, false) => worker_grouped_avx2_impl::<10, 16, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 32, false) => worker_grouped_avx2_impl::<10, 32, false>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 8, true) => worker_grouped_avx2_impl::<6, 8, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 16, true) => worker_grouped_avx2_impl::<6, 16, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw150, 32, true) => worker_grouped_avx2_impl::<6, 32, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 8, true) => worker_grouped_avx2_impl::<8, 8, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 16, true) => worker_grouped_avx2_impl::<8, 16, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw200, 32, true) => worker_grouped_avx2_impl::<8, 32, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 8, true) => worker_grouped_avx2_impl::<10, 8, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 16, true) => worker_grouped_avx2_impl::<10, 16, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            (BetaTrellisRate::Bpw250, 32, true) => worker_grouped_avx2_impl::<10, 32, true>(layer, x_q, x_scales, bias_xsum, out_slice, r0, r1),
            _ => unreachable!(),
        }
    }

    /// Compute exact per-group `i32` dot products for one row using AVX-512 VNNI (for `GroupPow2` `i64` exact path).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    unsafe fn row_group_dots_avx512_impl<const RATE: u8, const STATES: usize, const IS_G256: bool>(
        layer: &TrellisGroupedDotMatrix,
        row: usize,
        x_q: &[i8],
        bias_xsum: &[i32],
        out_dots: &mut [i32],
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let lb = mat.config.rate.lane_bytes();
        let ng = layer.num_groups;
        let rp = mat.data.as_ptr().add(row * nb * stride);
        let xp = x_q.as_ptr();

        let lut_ptr: *const i32 = if RATE == 10 && STATES == 32 {
            mat.luts.proto_u32.as_ptr() as *const i32
        } else if RATE == 10 && STATES == 16 {
            mat.luts.q4_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        } else {
            mat.luts.q8_bias64_u32.as_deref().unwrap().as_ptr() as *const i32
        };

        let shuf = if RATE == 6 {
            _mm256_loadu_si256(SHUF_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(SHUF_250.0.as_ptr() as *const __m256i)
        };
        let mul = if RATE == 6 {
            _mm256_loadu_si256(MUL_150.0.as_ptr() as *const __m256i)
        } else {
            _mm256_loadu_si256(MUL_250.0.as_ptr() as *const __m256i)
        };
        let mask_sm1_128 = _mm_set1_epi8((STATES - 1) as i8);
        let mask07_128 = _mm_set1_epi8(7);
        let zero = _mm512_setzero_si512();
        let state_mask32 = _mm512_set1_epi32((STATES - 1) as i32);
        let v128_u8 = _mm512_set1_epi8(128u8 as i8);
        let q8_sign_tbl = _mm512_loadu_si512(Q8_SIGN_MASK_TBL.0.as_ptr() as *const __m512i);
        let base_0_15 = _mm512_loadu_si512(BASE_0_15_64.0.as_ptr() as *const __m512i);
        let bias64 = _mm512_set1_epi8(TRELLIS_BIAS as i8);

        for b in 0..nb {
            let bp = rp.add(b * stride);
            let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
            if IS_G256 {
                let mut a = zero;
                for lane in 0..TRELLIS_LANES {
                    let xv = _mm512_loadu_si512(x_blk.add(lane * 64) as *const __m512i);
                    let w = decode_lane_u8_avx512::<RATE, STATES>(
                        bp.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                        state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                    );
                    a = _mm512_dpbusd_epi32(a, w, xv);
                }
                *out_dots.get_unchecked_mut(b) = hsum512_epi32(a) - *bias_xsum.get_unchecked(b);
            } else {
                for h_idx in 0..2usize {
                    let g_idx = b * 2 + h_idx;
                    if g_idx >= ng {
                        break;
                    }
                    let mut a = zero;
                    for sub in 0..2usize {
                        let lane = h_idx * 2 + sub;
                        let xv = _mm512_loadu_si512(x_blk.add(lane * 64) as *const __m512i);
                        let w = decode_lane_u8_avx512::<RATE, STATES>(
                            bp.add(lane * lb), lut_ptr, shuf, mul, mask_sm1_128, mask07_128, zero,
                            state_mask32, v128_u8, q8_sign_tbl, base_0_15, bias64,
                        );
                        a = _mm512_dpbusd_epi32(a, w, xv);
                    }
                    *out_dots.get_unchecked_mut(g_idx) = hsum512_epi32(a) - *bias_xsum.get_unchecked(g_idx);
                }
            }
        }
    }

    pub unsafe fn row_group_dots_avx512(
        layer: &TrellisGroupedDotMatrix,
        row: usize,
        x_q: &[i8],
        bias_xsum: &[i32],
        out_dots: &mut [i32],
    ) {
        let is_g256 = layer.group_chunks == 64;
        match (layer.mat.config.rate, layer.mat.config.num_states, is_g256) {
            (BetaTrellisRate::Bpw150, 8, false) => row_group_dots_avx512_impl::<6, 8, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw150, 16, false) => row_group_dots_avx512_impl::<6, 16, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw150, 32, false) => row_group_dots_avx512_impl::<6, 32, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw200, 8, false) => row_group_dots_avx512_impl::<8, 8, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw200, 16, false) => row_group_dots_avx512_impl::<8, 16, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw200, 32, false) => row_group_dots_avx512_impl::<8, 32, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw250, 8, false) => row_group_dots_avx512_impl::<10, 8, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw250, 16, false) => row_group_dots_avx512_impl::<10, 16, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw250, 32, false) => row_group_dots_avx512_impl::<10, 32, false>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw150, 8, true) => row_group_dots_avx512_impl::<6, 8, true>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw150, 16, true) => row_group_dots_avx512_impl::<6, 16, true>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw150, 32, true) => row_group_dots_avx512_impl::<6, 32, true>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw200, 8, true) => row_group_dots_avx512_impl::<8, 8, true>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw200, 16, true) => row_group_dots_avx512_impl::<8, 16, true>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw200, 32, true) => row_group_dots_avx512_impl::<8, 32, true>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw250, 8, true) => row_group_dots_avx512_impl::<10, 8, true>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw250, 16, true) => row_group_dots_avx512_impl::<10, 16, true>(layer, row, x_q, bias_xsum, out_dots),
            (BetaTrellisRate::Bpw250, 32, true) => row_group_dots_avx512_impl::<10, 32, true>(layer, row, x_q, bias_xsum, out_dots),
            _ => unreachable!(),
        }
    }
}

// ============================================================================
// AArch64 NEON `sdot` (`vdotq_s32`) Kernel
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod neon_trellis {
    use super::*;
    use std::arch::aarch64::*;

    /// Decode one 16-chunk (64-weight) sub-trellis lane directly into 4 signed `int8x16_t` vectors
    /// and accumulate `vdotq_s32` against 64 signed `i8` activations (zero bias overhead).
    #[inline]
    #[target_feature(enable = "neon,dotprod")]
    unsafe fn dot_lane_sdot(
        config: BetaTrellisConfig,
        luts: &TrellisLutSet,
        lane_ptr: *const u8,
        x_ptr: *const i8,
        acc: int32x4_t,
    ) -> int32x4_t {
        let mut w_u32 = [0u32; 16];
        let s_mask = (config.num_states - 1) as u8;

        match config.rate {
            BetaTrellisRate::Bpw200 => {
                // O(1)-parallel NEON state unpack via vextq_u8(0, raw, 15).
                let raw = vld1q_u8(lane_ptr);
                let prev = vextq_u8::<15>(vdupq_n_u8(0), raw);
                let states = vandq_u8(vshrq_n_u8::<3>(prev), vdupq_n_u8(s_mask));
                let mut codes_arr = [0u8; 16];
                let mut states_arr = [0u8; 16];
                vst1q_u8(codes_arr.as_mut_ptr(), raw);
                vst1q_u8(states_arr.as_mut_ptr(), states);
                let lut = luts.q8_signed_u32.as_deref().unwrap();
                for t in 0..16 {
                    let idx = ((states_arr[t] as usize) << 8) | (codes_arr[t] as usize);
                    w_u32[t] = *lut.get_unchecked(idx);
                }
            }
            BetaTrellisRate::Bpw150 => {
                let slice = std::slice::from_raw_parts(lane_ptr, 12);
                let codes = unpack_subtrellis_16(BetaTrellisRate::Bpw150, slice);
                let mut c8 = [0u8; 16];
                for t in 0..16 {
                    c8[t] = codes[t] as u8;
                }
                let raw = vld1q_u8(c8.as_ptr());
                let br = vandq_u8(vshrq_n_u8::<3>(raw), vdupq_n_u8(7));
                let states = if config.num_states == 8 {
                    vextq_u8::<15>(vdupq_n_u8(0), br)
                } else {
                    let br1 = vextq_u8::<15>(vdupq_n_u8(0), br);
                    let br2 = vextq_u8::<14>(vdupq_n_u8(0), br);
                    vandq_u8(vorrq_u8(vshlq_n_u8::<3>(br2), br1), vdupq_n_u8(s_mask))
                };
                let mut states_arr = [0u8; 16];
                vst1q_u8(states_arr.as_mut_ptr(), states);
                let lut = luts.q8_signed_u32.as_deref().unwrap();
                for t in 0..16 {
                    let idx = ((states_arr[t] as usize) << 6) | (c8[t] as usize);
                    w_u32[t] = *lut.get_unchecked(idx);
                }
            }
            BetaTrellisRate::Bpw250 => {
                let slice = std::slice::from_raw_parts(lane_ptr, 20);
                let codes = unpack_subtrellis_16(BetaTrellisRate::Bpw250, slice);
                let sm = config.num_states - 1;
                if let Some(lut) = luts.q8_signed_u32.as_deref() {
                    let mut st = 0usize;
                    for t in 0..16 {
                        let code = codes[t] as usize;
                        w_u32[t] = *lut.get_unchecked((st << 10) | code);
                        st = (code >> 3) & sm;
                    }
                } else {
                    let protos = &luts.proto_u32;
                    let mut st = 0usize;
                    for t in 0..16 {
                        let code = codes[t] as usize;
                        let t_code = code >> 3;
                        let pb = (*protos.get_unchecked((st << 7) | t_code)).to_le_bytes();
                        let w = q8_mul_i8((code & 7) as u8, [pb[0] as i8, pb[1] as i8, pb[2] as i8, pb[3] as i8]);
                        w_u32[t] = pack_i8x4(w);
                        st = t_code & sm;
                    }
                }
            }
        }

        let wp = w_u32.as_ptr() as *const i8;
        let mut a = acc;
        a = vdotq_s32(a, vld1q_s8(wp), vld1q_s8(x_ptr));
        a = vdotq_s32(a, vld1q_s8(wp.add(16)), vld1q_s8(x_ptr.add(16)));
        a = vdotq_s32(a, vld1q_s8(wp.add(32)), vld1q_s8(x_ptr.add(32)));
        a = vdotq_s32(a, vld1q_s8(wp.add(48)), vld1q_s8(x_ptr.add(48)));
        a
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn worker_raw_neon(
        mat: &TrellisDotMatrix,
        x_pad: &[i8],
        out_slice: &mut [i64],
        r0: usize,
        r1: usize,
    ) {
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let lb = mat.config.rate.lane_bytes();
        let row_stride = nb * stride;
        let xp = x_pad.as_ptr();

        for r in r0..r1 {
            let rp = mat.data.as_ptr().add(r * row_stride);
            let mut tot = 0i64;
            let mut b = 0usize;
            while b < nb {
                let b_end = (b + DRAIN_SUPERBLOCKS).min(nb);
                let mut acc = vdupq_n_s32(0);
                while b < b_end {
                    let bp = rp.add(b * stride);
                    let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                    for lane in 0..TRELLIS_LANES {
                        acc = dot_lane_sdot(
                            mat.config,
                            mat.luts,
                            bp.add(lane * lb),
                            x_blk.add(lane * 64),
                            acc,
                        );
                    }
                    b += 1;
                }
                tot += vaddvq_s32(acc) as i64;
            }
            out_slice[r - r0] = tot;
        }
    }

    #[target_feature(enable = "neon,dotprod")]
    pub unsafe fn worker_grouped_neon(
        layer: &TrellisGroupedDotMatrix,
        x_q: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        let mat = &layer.mat;
        let nb = mat.num_blocks;
        let stride = mat.block_stride;
        let lb = mat.config.rate.lane_bytes();
        let row_stride = nb * stride;
        let ng = layer.num_groups;
        let is_g256 = layer.group_chunks == 64;
        let xp = x_q.as_ptr();

        for r in r0..r1 {
            let rp = mat.data.as_ptr().add(r * row_stride);
            let sc = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut sum = 0.0f32;
            for b in 0..nb {
                let bp = rp.add(b * stride);
                let x_blk = xp.add(b * TRELLIS_SUPERBLOCK_WEIGHTS);
                if is_g256 {
                    let mut acc = vdupq_n_s32(0);
                    for lane in 0..TRELLIS_LANES {
                        acc = dot_lane_sdot(
                            mat.config,
                            mat.luts,
                            bp.add(lane * lb),
                            x_blk.add(lane * 64),
                            acc,
                        );
                    }
                    sum += (vaddvq_s32(acc) as f32) * sc[b] * x_scales[b];
                } else {
                    for h_idx in 0..2usize {
                        let g_idx = b * 2 + h_idx;
                        if g_idx >= ng {
                            break;
                        }
                        let mut acc = vdupq_n_s32(0);
                        for sub in 0..2usize {
                            let lane = h_idx * 2 + sub;
                            acc = dot_lane_sdot(
                                mat.config,
                                mat.luts,
                                bp.add(lane * lb),
                                x_blk.add(lane * 64),
                                acc,
                            );
                        }
                        sum += (vaddvq_s32(acc) as f32) * sc[g_idx] * x_scales[g_idx];
                    }
                }
            }
            out_slice[r - r0] = sum;
        }
    }
}

// ============================================================================
// Public Kernel Entrypoints (Scalar, AVX2, AVX-512 VNNI, NEON, Parallel, Grouped)
// ============================================================================

#[inline]
fn compute_bias_xsum_i64(x: &[i8]) -> i64 {
    let mut sum = 0i64;
    for &v in x {
        sum += v as i64;
    }
    sum * TRELLIS_BIAS_I64
}

#[inline]
fn compute_group_bias_xsums_scalar(x_q: &[i8], num_groups: usize, group_elems: usize, out: &mut [i32]) {
    for g in 0..num_groups {
        let base = g * group_elems;
        let mut s = 0i32;
        for i in 0..group_elems {
            s += x_q[base + i] as i32;
        }
        out[g] = s << 6;
    }
}

/// x86_64 AVX-512 VNNI (`vpdpbusd`) exact `i8 -> i64` GEMV (`det_mode=2`, single-threaded).
/// Falls back to scalar if AVX-512 VNNI is unavailable at runtime.
#[cfg(target_arch = "x86_64")]
pub fn matvec_trellis_avx512_vnni(mat: &TrellisDotMatrix, x: &[i8], out: &mut [i64]) {
    let cols = mat.chunks * 4;
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), mat.rows);
    if mat.rows == 0 {
        return;
    }
    if mat.chunks == 0 {
        out.fill(0);
        return;
    }
    if !has_avx512_vnni_trellis() {
        matvec_trellis_scalar(mat, x, out);
        return;
    }
    let bias_xsum = compute_bias_xsum_i64(x);
    let padded_cols = mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    if padded_cols == cols {
        unsafe { x86_trellis::worker_raw_avx512(mat, x, bias_xsum, out, 0, mat.rows) };
    } else {
        TRELLIS_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.x_pad_i8.len() < padded_cols {
                sc.x_pad_i8.resize(padded_cols, 0);
            }
            sc.x_pad_i8[..cols].copy_from_slice(x);
            sc.x_pad_i8[cols..padded_cols].fill(0);
            unsafe {
                x86_trellis::worker_raw_avx512(
                    mat,
                    &sc.x_pad_i8[..padded_cols],
                    bias_xsum,
                    out,
                    0,
                    mat.rows,
                )
            };
        });
    }
}

/// x86_64 AVX2 exact `i8 -> i64` GEMV (`det_mode=2`, single-threaded).
/// Falls back to scalar if AVX2 is unavailable at runtime.
#[cfg(target_arch = "x86_64")]
pub fn matvec_trellis_avx2(mat: &TrellisDotMatrix, x: &[i8], out: &mut [i64]) {
    let cols = mat.chunks * 4;
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), mat.rows);
    if mat.rows == 0 {
        return;
    }
    if mat.chunks == 0 {
        out.fill(0);
        return;
    }
    if !has_avx2_trellis() {
        matvec_trellis_scalar(mat, x, out);
        return;
    }
    let bias_xsum = compute_bias_xsum_i64(x);
    let padded_cols = mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    if padded_cols == cols {
        unsafe { x86_trellis::worker_raw_avx2(mat, x, bias_xsum, out, 0, mat.rows) };
    } else {
        TRELLIS_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.x_pad_i8.len() < padded_cols {
                sc.x_pad_i8.resize(padded_cols, 0);
            }
            sc.x_pad_i8[..cols].copy_from_slice(x);
            sc.x_pad_i8[cols..padded_cols].fill(0);
            unsafe {
                x86_trellis::worker_raw_avx2(
                    mat,
                    &sc.x_pad_i8[..padded_cols],
                    bias_xsum,
                    out,
                    0,
                    mat.rows,
                )
            };
        });
    }
}

/// AArch64 NEON `sdot` (`vdotq_s32`) exact `i8 -> i64` GEMV (`det_mode=2`, single-threaded).
#[cfg(target_arch = "aarch64")]
pub fn matvec_trellis_neon(mat: &TrellisDotMatrix, x: &[i8], out: &mut [i64]) {
    let cols = mat.chunks * 4;
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), mat.rows);
    if mat.rows == 0 {
        return;
    }
    if mat.chunks == 0 {
        out.fill(0);
        return;
    }
    if !has_neon_sdot_trellis() {
        matvec_trellis_scalar(mat, x, out);
        return;
    }
    let padded_cols = mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    if padded_cols == cols {
        unsafe { neon_trellis::worker_raw_neon(mat, x, out, 0, mat.rows) };
    } else {
        TRELLIS_SCRATCH.with(|cell| {
            let mut sc = cell.borrow_mut();
            if sc.x_pad_i8.len() < padded_cols {
                sc.x_pad_i8.resize(padded_cols, 0);
            }
            sc.x_pad_i8[..cols].copy_from_slice(x);
            sc.x_pad_i8[cols..padded_cols].fill(0);
            unsafe { neon_trellis::worker_raw_neon(mat, &sc.x_pad_i8[..padded_cols], out, 0, mat.rows) };
        });
    }
}

/// Auto-dispatched exact `BetaTrellis` GEMV (`i8 -> i64`, single-threaded, `det_mode=2`).
pub fn matvec_trellis(mat: &TrellisDotMatrix, x: &[i8], out: &mut [i64]) {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni_trellis() {
            matvec_trellis_avx512_vnni(mat, x, out);
            return;
        }
        if has_avx2_trellis() {
            matvec_trellis_avx2(mat, x, out);
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if has_neon_sdot_trellis() {
            matvec_trellis_neon(mat, x, out);
            return;
        }
    }
    matvec_trellis_scalar(mat, x, out);
}

/// Multi-threaded exact `BetaTrellis` GEMV (`i8 -> i64`, `det_mode=2`) using [`crate::pool::parallel_for_mut`].
pub fn matvec_trellis_par(mat: &TrellisDotMatrix, x: &[i8], out: &mut [i64], num_threads: usize) {
    let cols = mat.chunks * 4;
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), mat.rows);
    if mat.rows == 0 {
        return;
    }
    if mat.chunks == 0 {
        out.fill(0);
        return;
    }
    let threads = num_threads.max(1);
    if threads == 1 {
        matvec_trellis(mat, x, out);
        return;
    }

    let padded_cols = mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    let x_pad_owned;
    let x_ref: &[i8] = if padded_cols == cols {
        x
    } else {
        let mut tmp = vec![0i8; padded_cols];
        tmp[..cols].copy_from_slice(x);
        x_pad_owned = tmp;
        &x_pad_owned
    };

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni_trellis() {
            let bias_xsum = compute_bias_xsum_i64(x);
            crate::pool::parallel_for_mut(out, 4, threads, |r0, r1, out_slice| unsafe {
                x86_trellis::worker_raw_avx512(mat, x_ref, bias_xsum, out_slice, r0, r1);
            });
            return;
        }
        if has_avx2_trellis() {
            let bias_xsum = compute_bias_xsum_i64(x);
            crate::pool::parallel_for_mut(out, 2, threads, |r0, r1, out_slice| unsafe {
                x86_trellis::worker_raw_avx2(mat, x_ref, bias_xsum, out_slice, r0, r1);
            });
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if has_neon_sdot_trellis() {
            crate::pool::parallel_for_mut(out, 1, threads, |r0, r1, out_slice| unsafe {
                neon_trellis::worker_raw_neon(mat, x_ref, out_slice, r0, r1);
            });
            return;
        }
    }

    crate::pool::parallel_for_mut(out, 1, threads, |r0, r1, out_slice| {
        worker_scalar_i8(mat, x_ref, out_slice, r0, r1);
    });
}

/// Multi-threaded exact `BetaTrellis` GEMV for arbitrary-width `i32` activations (`i32 -> i64`, `det_mode=2`).
/// Automatically fast-paths to `i8` AVX-512 VNNI / AVX2 / NEON `sdot` whenever `x[j] in [-128, 127]`.
pub fn matvec_trellis_i32_par(
    mat: &TrellisDotMatrix,
    x: &[i32],
    out: &mut [i64],
    num_threads: usize,
) {
    let cols = mat.chunks * 4;
    assert_eq!(x.len(), cols);
    assert_eq!(out.len(), mat.rows);
    if mat.rows == 0 {
        return;
    }
    if mat.chunks == 0 {
        out.fill(0);
        return;
    }
    let fits_i8 = x.iter().all(|&v| v >= i8::MIN as i32 && v <= i8::MAX as i32);
    if fits_i8 {
        let x_i8: Vec<i8> = x.iter().map(|&v| v as i8).collect();
        matvec_trellis_par(mat, &x_i8, out, num_threads);
        return;
    }

    let padded_cols = mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    let x_pad_owned;
    let x_pad: &[i32] = if padded_cols == cols {
        x
    } else {
        let mut tmp = vec![0i32; padded_cols];
        tmp[..cols].copy_from_slice(x);
        x_pad_owned = tmp;
        &x_pad_owned
    };
    let nb = mat.num_blocks;
    let stride = mat.block_stride;
    let lb = mat.config.rate.lane_bytes();
    crate::pool::parallel_for_mut(out, 1, num_threads.max(1), |r0, r1, out_slice| {
        let mut w_lane = [0i8; 64];
        for r in r0..r1 {
            let mut acc = 0i64;
            for b in 0..nb {
                let blk_off = (r * nb + b) * stride;
                let blk = &mat.data[blk_off..blk_off + stride];
                let x_blk = &x_pad[b * TRELLIS_SUPERBLOCK_WEIGHTS..(b + 1) * TRELLIS_SUPERBLOCK_WEIGHTS];
                for lane in 0..TRELLIS_LANES {
                    decode_lane_i8_scalar(
                        mat.config,
                        mat.luts,
                        &blk[lane * lb..(lane + 1) * lb],
                        &mut w_lane,
                    );
                    let xl = &x_blk[lane * 64..(lane + 1) * 64];
                    for i in 0..64 {
                        acc += (w_lane[i] as i64) * (xl[i] as i64);
                    }
                }
            }
            out_slice[r - r0] = acc;
        }
    });
}

/// Multi-threaded grouped `BetaTrellis` GEMV on prequantized `i8` activations + per-group `f32` scales.
pub fn matvec_trellis_grouped_prequant_par(
    layer: &TrellisGroupedDotMatrix,
    x_q: &[i8],
    x_scales: &[f32],
    out: &mut [f32],
    num_threads: usize,
) {
    let padded_cols = layer.mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    assert!(x_q.len() >= padded_cols);
    assert_eq!(x_scales.len(), layer.num_groups);
    assert_eq!(out.len(), layer.mat.rows);
    if layer.mat.rows == 0 {
        return;
    }
    let threads = num_threads.max(1);
    let ng = layer.num_groups;
    let group_elems = layer.group_chunks * 4;
    let is_g256 = layer.group_chunks == 64;

    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni_trellis() {
            let mut stack_bxs = [0i32; 256];
            let mut heap_bxs;
            let bxs_slice: &mut [i32] = if ng <= 256 {
                &mut stack_bxs[..ng]
            } else {
                heap_bxs = vec![0i32; ng];
                &mut heap_bxs
            };
            unsafe {
                x86_trellis::compute_bias_xsums_avx512(x_q, ng, is_g256, bxs_slice);
            }
            let bxs_ref: &[i32] = bxs_slice;
            crate::pool::parallel_for_mut(out, 4, threads, |r0, r1, out_slice| unsafe {
                x86_trellis::worker_grouped_avx512(layer, x_q, x_scales, bxs_ref, out_slice, r0, r1);
            });
            return;
        }
        if has_avx2_trellis() {
            let mut stack_bxs = [0i32; 256];
            let mut heap_bxs;
            let bxs_slice: &mut [i32] = if ng <= 256 {
                &mut stack_bxs[..ng]
            } else {
                heap_bxs = vec![0i32; ng];
                &mut heap_bxs
            };
            compute_group_bias_xsums_scalar(x_q, ng, group_elems, bxs_slice);
            let bxs_ref: &[i32] = bxs_slice;
            crate::pool::parallel_for_mut(out, 1, threads, |r0, r1, out_slice| unsafe {
                x86_trellis::worker_grouped_avx2(layer, x_q, x_scales, bxs_ref, out_slice, r0, r1);
            });
            return;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        if has_neon_sdot_trellis() {
            crate::pool::parallel_for_mut(out, 1, threads, |r0, r1, out_slice| unsafe {
                neon_trellis::worker_grouped_neon(layer, x_q, x_scales, out_slice, r0, r1);
            });
            return;
        }
    }

    let _ = is_g256;
    let _ = group_elems;
    crate::pool::parallel_for_mut(out, 1, threads, |r0, r1, out_slice| {
        worker_grouped_scalar(layer, x_q, x_scales, out_slice, r0, r1);
    });
}

/// Multi-threaded end-to-end grouped `BetaTrellis` GEMV (`f32` -> optional RHT -> per-group `i8` quant -> SIMD GEMV -> `f32`).
pub fn matvec_trellis_grouped_par(
    layer: &TrellisGroupedDotMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    assert_eq!(x_f32.len(), cols);
    assert_eq!(out.len(), layer.mat.rows);
    assert!(qmax > 0 && qmax <= 127);
    if layer.mat.rows == 0 {
        return;
    }

    let padded_cols = layer.mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    let ng = layer.num_groups;
    let group_elems = layer.group_chunks * 4;
    let qmax_f = qmax as f32;
    let threads = num_threads.max(1);

    TRELLIS_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        let sc_ref = &mut *sc;
        if sc_ref.x_q.len() < padded_cols {
            sc_ref.x_q.resize(padded_cols, 0);
        } else if padded_cols > cols {
            sc_ref.x_q[cols..padded_cols].fill(0);
        }
        if sc_ref.x_scales.len() < ng {
            sc_ref.x_scales.resize(ng, 0.0);
        }
        if sc_ref.bias_xsum.len() < ng {
            sc_ref.bias_xsum.resize(ng, 0);
        }

        let src: &[f32] = if let Some(signs) = layer.rht_signs.as_deref() {
            if sc_ref.x_work.len() < cols {
                sc_ref.x_work.resize(cols, 0.0);
            }
            sc_ref.x_work[..cols].copy_from_slice(x_f32);
            apply_rht_forward_f32(&mut sc_ref.x_work[..cols], signs, layer.rht_block_size);
            &sc_ref.x_work[..cols]
        } else {
            x_f32
        };

        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni_trellis() {
            unsafe {
                x86_trellis::quantize_groups_and_bias_xsums_avx512(
                    src,
                    ng,
                    group_elems,
                    qmax_f,
                    &mut sc_ref.x_q[..padded_cols],
                    &mut sc_ref.x_scales[..ng],
                    &mut sc_ref.bias_xsum[..ng],
                );
            }
            let xq_ref = &sc_ref.x_q[..padded_cols];
            let xsc_ref = &sc_ref.x_scales[..ng];
            let bxs_ref = &sc_ref.bias_xsum[..ng];
            crate::pool::parallel_for_mut(out, 4, threads, |r0, r1, out_slice| unsafe {
                x86_trellis::worker_grouped_avx512(layer, xq_ref, xsc_ref, bxs_ref, out_slice, r0, r1);
            });
            return;
        }

        let x_q = &mut sc_ref.x_q;
        let x_scales = &mut sc_ref.x_scales;
        for g in 0..ng {
            let base = g * group_elems;
            let mut amax = 0.0f32;
            for i in 0..group_elems {
                let av = src[base + i].abs();
                if av > amax {
                    amax = av;
                }
            }
            let s = amax / qmax_f;
            x_scales[g] = s;
            if s > 1e-15 {
                let inv_s = 1.0 / s;
                for i in 0..group_elems {
                    x_q[base + i] = (src[base + i] * inv_s)
                        .round()
                        .clamp(-qmax_f, qmax_f) as i8;
                }
            } else {
                x_q[base..base + group_elems].fill(0);
            }
        }

        matvec_trellis_grouped_prequant_par(
            layer,
            &x_q[..padded_cols],
            &x_scales[..ng],
            out,
            threads,
        );
    });
}

/// Zero-float deterministic `det_mode=2` `GroupPow2` grouped `BetaTrellis` GEMV (`0 ULP` across backends).
///
/// Both weight group scales (exact powers of two) and activation group scales
/// (`ceil_pow2_f32(absmax / qmax)`) are exact powers of two `2^e`. Each group dot product is
/// computed in exact integer SIMD (`vpdpbusd` / scalar), aligned into a shared fixed-point `i64`
/// frame anchored at `e_base = max_g(e_w + e_x) - 30`, summed associatively with zero float
/// rounding, and converted once via `ldexp_i64_f32`.
pub fn matvec_trellis_grouped_pow2_i64_par(
    layer: &TrellisGroupedDotMatrix,
    x_f32: &[f32],
    out: &mut [f32],
    qmax: i32,
    num_threads: usize,
) {
    let cols = layer.mat.chunks * 4;
    assert_eq!(x_f32.len(), cols);
    assert_eq!(out.len(), layer.mat.rows);
    assert!(qmax > 0 && qmax <= 127);
    if layer.mat.rows == 0 {
        return;
    }

    let padded_cols = layer.mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
    let ng = layer.num_groups;
    let group_elems = layer.group_chunks * 4;
    let is_g256 = layer.group_chunks == 64;
    let qmax_f = qmax as f32;

    let mut x_work = x_f32.to_vec();
    if let Some(signs) = layer.rht_signs.as_deref() {
        apply_rht_forward_f32(&mut x_work, signs, layer.rht_block_size);
    }

    let mut x_q = vec![0i8; padded_cols];
    let mut x_exp = vec![i32::MIN; ng];
    for g in 0..ng {
        let base = g * group_elems;
        let mut amax = 0.0f32;
        for i in 0..group_elems {
            let av = x_work[base + i].abs();
            if av > amax {
                amax = av;
            }
        }
        let sc = ceil_pow2_f32(amax / qmax_f);
        if sc > 0.0 {
            let ex = ((sc.to_bits() >> 23) & 0xFF) as i32 - 127;
            x_exp[g] = ex;
            let inv_sc = f32::from_bits(((127 - ex) as u32) << 23);
            for i in 0..group_elems {
                x_q[base + i] = (x_work[base + i] * inv_sc)
                    .round_ties_even()
                    .clamp(-qmax_f, qmax_f) as i8;
            }
        }
    }

    let mut bias_xsum = vec![0i32; ng];
    #[cfg(target_arch = "x86_64")]
    let use_avx512 = has_avx512_vnni_trellis();
    #[cfg(not(target_arch = "x86_64"))]
    let use_avx512 = false;

    if use_avx512 {
        #[cfg(target_arch = "x86_64")]
        unsafe {
            x86_trellis::compute_bias_xsums_avx512(&x_q, ng, is_g256, &mut bias_xsum);
        }
    } else {
        compute_group_bias_xsums_scalar(&x_q, ng, group_elems, &mut bias_xsum);
    }

    let x_q_ref: &[i8] = &x_q;
    let x_exp_ref: &[i32] = &x_exp;
    let bxs_ref: &[i32] = &bias_xsum;
    let nb = layer.mat.num_blocks;
    let stride = layer.mat.block_stride;
    let lb = layer.mat.config.rate.lane_bytes();

    crate::pool::parallel_for_mut(out, 1, num_threads.max(1), |r0, r1, out_slice| {
        let mut d_buf = vec![0i32; ng];
        let mut e_buf = vec![i32::MIN; ng];
        let mut w_lane = [0i8; 64];

        for r in r0..r1 {
            if use_avx512 {
                #[cfg(target_arch = "x86_64")]
                unsafe {
                    x86_trellis::row_group_dots_avx512(layer, r, x_q_ref, bxs_ref, &mut d_buf);
                }
            } else {
                for b in 0..nb {
                    let blk_off = (r * nb + b) * stride;
                    let blk = &layer.mat.data[blk_off..blk_off + stride];
                    let x_base = b * TRELLIS_SUPERBLOCK_WEIGHTS;
                    if is_g256 {
                        let mut acc = 0i32;
                        for lane in 0..TRELLIS_LANES {
                            decode_lane_i8_scalar(
                                layer.mat.config,
                                layer.mat.luts,
                                &blk[lane * lb..(lane + 1) * lb],
                                &mut w_lane,
                            );
                            let xl = &x_q_ref[x_base + lane * 64..x_base + (lane + 1) * 64];
                            for i in 0..64 {
                                acc += (w_lane[i] as i32) * (xl[i] as i32);
                            }
                        }
                        d_buf[b] = acc;
                    } else {
                        for h_idx in 0..2usize {
                            let g_idx = b * 2 + h_idx;
                            if g_idx >= ng {
                                break;
                            }
                            let mut acc = 0i32;
                            for sub in 0..2usize {
                                let lane = h_idx * 2 + sub;
                                decode_lane_i8_scalar(
                                    layer.mat.config,
                                    layer.mat.luts,
                                    &blk[lane * lb..(lane + 1) * lb],
                                    &mut w_lane,
                                );
                                let xl = &x_q_ref[x_base + lane * 64..x_base + (lane + 1) * 64];
                                for i in 0..64 {
                                    acc += (w_lane[i] as i32) * (xl[i] as i32);
                                }
                            }
                            d_buf[g_idx] = acc;
                        }
                    }
                }
            }

            let sc_row = &layer.group_scales[r * ng..(r + 1) * ng];
            let mut e_max = i32::MIN;
            for g in 0..ng {
                let ex = x_exp_ref[g];
                let ws_f = sc_row[g];
                if ex == i32::MIN || ws_f <= 0.0 || d_buf[g] == 0 {
                    e_buf[g] = i32::MIN;
                    continue;
                }
                let ew = ((ws_f.to_bits() >> 23) & 0xFF) as i32 - 127;
                let eg = ew + ex;
                e_buf[g] = eg;
                if eg > e_max {
                    e_max = eg;
                }
            }
            if e_max == i32::MIN {
                out_slice[r - r0] = 0.0;
                continue;
            }
            let e_base = e_max - 30;
            let mut acc_i64 = 0i64;
            for g in 0..ng {
                let eg = e_buf[g];
                if eg == i32::MIN {
                    continue;
                }
                let sh = eg - e_base;
                if sh >= 0 {
                    acc_i64 += (d_buf[g] as i64) << (sh as u32);
                } else if sh > -63 {
                    acc_i64 += (d_buf[g] as i64) >> ((-sh) as u32);
                }
            }
            out_slice[r - r0] = ldexp_i64_f32(acc_i64, e_base);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_random_codes(config: BetaTrellisConfig, rows: usize, chunks: usize, seed: u64) -> Vec<u16> {
        let mask = (1u16 << config.rate.bits_per_chunk()) - 1;
        let mut s = seed;
        let mut out = Vec::with_capacity(rows * chunks);
        for _ in 0..(rows * chunks) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            out.push(((s >> 32) as u16) & mask);
        }
        out
    }

    fn make_random_x_i8(cols: usize, seed: u64) -> Vec<i8> {
        let mut s = seed;
        let mut out = Vec::with_capacity(cols);
        for _ in 0..cols {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            out.push(((s >> 24) & 0xFF) as u8 as i8);
        }
        out
    }

    #[test]
    fn det_mode2_bit_exact_all_9_configs_and_shapes() {
        let shapes = [
            (1, 1),
            (3, 13),
            (4, 16),
            (5, 17),
            (7, 63),
            (8, 64),
            (11, 65),
            (17, 131),
            (32, 256),
        ];

        for &config in &BetaTrellisConfig::ALL {
            let cb = BetaTrellisCodebook::new(config);
            for &(rows, chunks) in &shapes {
                let cols = chunks * 4;
                let codes = make_random_codes(
                    config,
                    rows,
                    chunks,
                    0xDEAD_BEEF ^ ((rows as u64) << 16) ^ (chunks as u64) ^ (config_table_index(config) as u64),
                );
                let mat = TrellisDotMatrix::from_codes(config, &codes, rows, chunks);

                // Test full-range random i8 (including -128 and +127) AND worst-case extreme vectors.
                let mut test_xs = vec![
                    make_random_x_i8(cols, 0x1234_5678 ^ (cols as u64)),
                    vec![i8::MIN; cols],
                    vec![i8::MAX; cols],
                ];
                let mut alt = vec![0i8; cols];
                for i in 0..cols {
                    alt[i] = if (i & 1) == 0 { i8::MIN } else { i8::MAX };
                }
                test_xs.push(alt);

                for (xi, x) in test_xs.iter().enumerate() {
                    // Independent ground truth via twindragon_core::BetaTrellisCodebook::dot_superblock_64_i8_i64
                    let mut core_ref = vec![0i64; rows];
                    let padded_cols = mat.num_blocks * TRELLIS_SUPERBLOCK_WEIGHTS;
                    let mut x_pad = vec![0i8; padded_cols];
                    x_pad[..cols].copy_from_slice(x);
                    for r in 0..rows {
                        let mut acc = 0i64;
                        for b in 0..mat.num_blocks {
                            let mut payload = [0u8; twindragon_core::TRELLIS_MAX_PAYLOAD_BYTES];
                            let src = mat.payload_for_block(r, b);
                            payload[..src.len()].copy_from_slice(src);
                            let sb = TrellisSuperBlock64 {
                                config,
                                scale: 1.0,
                                payload,
                            };
                            let xb: &[i8; 256] = x_pad[b * 256..(b + 1) * 256].try_into().unwrap();
                            acc += cb.dot_superblock_64_i8_i64(&sb, xb);
                        }
                        core_ref[r] = acc;
                    }

                    let mut out_scalar = vec![0i64; rows];
                    matvec_trellis_scalar(&mat, x, &mut out_scalar);
                    assert_eq!(
                        out_scalar, core_ref,
                        "scalar vs core_ref mismatch: {config:?} shape={rows}x{chunks} xi={xi}"
                    );

                    #[cfg(target_arch = "x86_64")]
                    {
                        if has_avx2_trellis() {
                            let mut out_avx2 = vec![0i64; rows];
                            matvec_trellis_avx2(&mat, x, &mut out_avx2);
                            assert_eq!(
                                out_avx2, core_ref,
                                "avx2 vs core_ref mismatch: {config:?} shape={rows}x{chunks} xi={xi}"
                            );
                        }
                        if has_avx512_vnni_trellis() {
                            let mut out_512 = vec![0i64; rows];
                            matvec_trellis_avx512_vnni(&mat, x, &mut out_512);
                            assert_eq!(
                                out_512, core_ref,
                                "avx512_vnni vs core_ref mismatch: {config:?} shape={rows}x{chunks} xi={xi}"
                            );
                        }
                    }

                    #[cfg(target_arch = "aarch64")]
                    {
                        if has_neon_sdot_trellis() {
                            let mut out_neon = vec![0i64; rows];
                            matvec_trellis_neon(&mat, x, &mut out_neon);
                            assert_eq!(
                                out_neon, core_ref,
                                "neon vs core_ref mismatch: {config:?} shape={rows}x{chunks} xi={xi}"
                            );
                        }
                    }

                    let mut out_par = vec![0i64; rows];
                    matvec_trellis_par(&mat, x, &mut out_par, 4);
                    assert_eq!(
                        out_par, core_ref,
                        "par vs core_ref mismatch: {config:?} shape={rows}x{chunks} xi={xi}"
                    );
                }
            }
        }
    }

    #[test]
    fn det_mode2_large_drain_boundary_and_wide_i32() {
        // 70 super-blocks (> DRAIN_SUPERBLOCKS = 64) to exercise multi-drain i32 -> i64 accumulation.
        let rows = 9usize;
        let chunks = 70 * TRELLIS_SUPERBLOCK_CHUNKS;
        let cols = chunks * 4;
        let x_min = vec![i8::MIN; cols];
        for &config in &[
            BetaTrellisConfig::new(BetaTrellisRate::Bpw150, 32).unwrap(),
            BetaTrellisConfig::new(BetaTrellisRate::Bpw200, 16).unwrap(),
            BetaTrellisConfig::new(BetaTrellisRate::Bpw250, 32).unwrap(),
        ] {
            let codes = make_random_codes(config, rows, chunks, 0xCAFE_1234);
            let mat = TrellisDotMatrix::from_codes(config, &codes, rows, chunks);
            let mut out_ref = vec![0i64; rows];
            let mut out_par = vec![0i64; rows];
            matvec_trellis_scalar(&mat, &x_min, &mut out_ref);
            matvec_trellis_par(&mat, &x_min, &mut out_par, 4);
            assert_eq!(out_par, out_ref, "drain boundary mismatch for {config:?}");

            // Wide i32 activation check (beyond i8 range)
            let x_wide: Vec<i32> = (0..cols).map(|i| ((i as i32 * 313) % 65535) - 32767).collect();
            let mut out_i32_ref = vec![0i64; rows];
            let mut out_i32_par = vec![0i64; rows];
            matvec_trellis_i32_scalar(&mat, &x_wide, &mut out_i32_ref);
            matvec_trellis_i32_par(&mat, &x_wide, &mut out_i32_par, 4);
            assert_eq!(out_i32_par, out_i32_ref, "wide i32 mismatch for {config:?}");
        }
    }

    #[test]
    fn grouped_g128_g256_and_pow2_parity() {
        let rows = 13usize;
        let chunks = 256usize; // 4 super-blocks -> 8 G128 groups or 4 G256 groups
        let cols = chunks * 4;
        let x_f32: Vec<f32> = (0..cols)
            .map(|i| (i as f32 * 0.37).sin() * 2.5)
            .collect();

        for &config in &BetaTrellisConfig::ALL {
            let codes = make_random_codes(config, rows, chunks, 0x9999 ^ (config_table_index(config) as u64));
            let mat = TrellisDotMatrix::from_codes(config, &codes, rows, chunks);

            for &group_chunks in &[32usize, 64usize] {
                let ng = chunks / group_chunks;
                let scales: Vec<f32> = (0..rows * ng)
                    .map(|i| 0.01 + ((i % 7) as f32) * 0.005)
                    .collect();

                // FP16 grouped parity vs scalar
                let layer_fp16 = TrellisGroupedDotMatrix::new(
                    mat.clone(),
                    group_chunks,
                    TrellisScaleFormat::Fp16,
                    &scales,
                    None,
                    0,
                );
                let mut out_par = vec![0.0f32; rows];
                matvec_trellis_grouped_par(&layer_fp16, &x_f32, &mut out_par, 127, 4);

                // Compare against scalar prequant with identical x_q and x_scales
                let group_elems = group_chunks * 4;
                let mut x_q = vec![0i8; cols];
                let mut x_sc = vec![0.0f32; ng];
                for g in 0..ng {
                    let base = g * group_elems;
                    let amax = x_f32[base..base + group_elems]
                        .iter()
                        .fold(0.0f32, |m, &v| m.max(v.abs()));
                    let s = amax / 127.0;
                    x_sc[g] = s;
                    if s > 1e-15 {
                        for i in 0..group_elems {
                            x_q[base + i] = (x_f32[base + i] / s).round().clamp(-127.0, 127.0) as i8;
                        }
                    }
                }
                let mut out_scalar = vec![0.0f32; rows];
                worker_grouped_scalar(&layer_fp16, &x_q, &x_sc, &mut out_scalar, 0, rows);
                for r in 0..rows {
                    let diff = (out_par[r] - out_scalar[r]).abs();
                    assert!(
                        diff <= 1e-4,
                        "grouped mismatch {config:?} g={group_chunks} row={r}: par={} scalar={} diff={diff}",
                        out_par[r],
                        out_scalar[r]
                    );
                }

                // GroupPow2 deterministic 0-ULP check (single-thread vs 4-thread bit-identical)
                let layer_p2 = TrellisGroupedDotMatrix::new(
                    mat.clone(),
                    group_chunks,
                    TrellisScaleFormat::GroupPow2,
                    &scales,
                    None,
                    0,
                );
                let mut out_p2_1 = vec![0.0f32; rows];
                let mut out_p2_4 = vec![0.0f32; rows];
                matvec_trellis_grouped_pow2_i64_par(&layer_p2, &x_f32, &mut out_p2_1, 127, 1);
                matvec_trellis_grouped_pow2_i64_par(&layer_p2, &x_f32, &mut out_p2_4, 127, 4);
                for r in 0..rows {
                    assert_eq!(
                        out_p2_1[r].to_bits(),
                        out_p2_4[r].to_bits(),
                        "GroupPow2 0-ULP mismatch {config:?} g={group_chunks} row={r}"
                    );
                }
            }
        }
    }
}

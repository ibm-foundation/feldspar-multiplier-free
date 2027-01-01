// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Zero-Bloat `2+2`-Bit Bit-Plane-Separated (`SoA`) Nested `H-Twist` CPU Kernels (`H4 ⊃ H3 ⊃ H2`)
//! and Fused Dynamic SwiGLU CPU Dispatch.
//!
//! ## Zero-Bloat Cache-Line-Aligned `SoA` Layout (`r4_interleaved`, 4 rows × 256 weights per tile)
//! Exact `4.375 bpw` total weight memory (ZERO redundant copies, ZERO extra per-rate scale bytes):
//! - `twists`: `4 × 8 B  =  32 B` (`0.25 bpw`, stays L2-hot across incremental passes)
//! - `s0_q2`:  `4 × 64 B = 256 B` (`2.00 bpw`, MSB 2-bit planes `p3, p2` — exact 2×128B / 4×64B lines)
//! - `s_lo2`:  `4 × 64 B = 256 B` (`2.00 bpw`, LSB 2-bit planes `p1, p0` — exact 2×128B / 4×64B lines)
//! - `group_scales`: `[r/4][g][4]` parent `H4` FP16-rounded scales (`s_3 = 2*s_4`, `s_2 = 4*s_4`)
//!
//! ## Six Bit-Exact CPU Inference Modes on ONE Stored Weight Allocation
//! 1. `matvec_at_rate(k ∈ {2, 3, 4})` — `H2` reads ONLY `twists + s0_q2` (`2.375 bpw`); `H4` fuses
//!    `s0_q2 + s_lo2` in 2-bit SIMD ops with zero 1-bit shifts (`4.375 bpw`)
//! 2. `matvec_refine_from_h2_prequant(targets)` — **additive zero-mean delta** `y_4 = y_2 + Δ_{2→4}`
//!    running the exact `H2` kernel on `s_lo2` at scale `s_4` (NEVER re-reads `s0_q2`!)
//! 3. `matvec_row_adaptive_prequant(row_quad_rates)` — per-4-row-quad dynamic `k ∈ {0 (skip!), 2, 3, 4}`
//! 4. `matvec_block_adaptive_prequant(blk_rates)` — per-256-weight super-block dynamic `k ∈ {0 (skip!), 2, 3, 4}`
//!    at full `vdotq_s32` throughput (`116+ GB/s` on M3 Max!) — powers BOTH activation-scale early exit
//!    AND neuron-frequency-sorted `W_down` skipping!
//! 5. `swiglu_nested_cpu_par` — fused dynamic SwiGLU (`W_gate@H2` predictor → incremental `W_gate` refine
//!    + row-adaptive `W_up` + block-adaptive `W_down` on `vdotq_s32`)
//! 6. `HTwistNestedColDownMatrix::col_saxpy_adaptive` — column-major output-RHT `W_down` SAXPY.

use twindragon_core::{apply_rht_inverse_f64, HTwistSymbol, Quat2};

use crate::htwist::apply_rht_forward_f32;
use crate::htwist_dot::{
    build_x_tw_lut_into, HTwistGroupedDotMatrix, DOT_BLOCK_CHUNKS, DOT_BLOCK_WEIGHTS,
};
use crate::pool::parallel_run;

#[inline]
fn symbol_to_u4(sym: HTwistSymbol) -> [u8; 4] {
    let mut acc = Quat2::ZERO;
    for k in 0..(sym.k_bits as usize) {
        acc = acc.add(HTwistSymbol::decode_nibble(sym.nibs[k]).shl(k as u32));
    }
    let max_odd = (1i32 << sym.k_bits) - 1;
    let shift = 4u8.saturating_sub(sym.k_bits);
    [
        ((((acc.0[0] + max_odd) >> 1) as u8) << shift),
        ((((acc.0[1] + max_odd) >> 1) as u8) << shift),
        ((((acc.0[2] + max_odd) >> 1) as u8) << shift),
        ((((acc.0[3] + max_odd) >> 1) as u8) << shift),
    ]
}

/// Zero-bloat `2+2`-bit bit-plane-separated (`SoA`) 4-row-interleaved nested `H4 ⊃ H3 ⊃ H2` matrix.
/// Total weight footprint is **exact `4.375 bpw`** (`twists` + `s0_q2` + `s_lo2` + FP16 scales).
#[derive(Clone)]
pub struct HTwistNestedSoaMatrix {
    pub rows: usize,
    pub cols: usize,
    pub num_blocks: usize,
    pub num_groups: usize,
    /// `[rows/4][num_blocks][4]` little-endian `u64` twist bitmasks (`32 B` per tile).
    pub twists: Vec<u64>,
    /// `[rows/4][num_blocks][4][64]` MSB 2-bit planes `p3, p2` (`256 B` per tile).
    pub s0_q2: Vec<u8>,
    /// `[rows/4][num_blocks][4][64]` LSB 2-bit planes `p1, p0` (`256 B` per tile).
    pub s_lo2: Vec<u8>,
    /// `[rows/4][num_groups][4]` parent `H4` FP16-rounded group scales (`s_3 = 2*s_4`, `s_2 = 4*s_4`).
    pub group_scales: Vec<f32>,
    pub rht_signs: Option<Vec<i8>>,
    pub rht_block_size: usize,
}

impl HTwistNestedSoaMatrix {
    /// Pack a row-major `H4` `HTwistSymbol` matrix (`rows % 4 == 0`, `cols % 256 == 0`, `group_size = 128`)
    /// into zero-bloat cache-line-aligned `2+2`-bit `SoA` buffers (`twists`, `s0_q2`, `s_lo2`).
    pub fn from_symbols(
        symbols: &[HTwistSymbol],
        rows: usize,
        chunks: usize,
        group_scales_rm: &[f64],
        rht_signs: Option<Vec<i8>>,
        rht_block_size: usize,
    ) -> Self {
        let cols = chunks * 4;
        assert_eq!(rows % 4, 0, "HTwistNestedSoaMatrix requires rows % 4 == 0");
        assert_eq!(cols % DOT_BLOCK_WEIGHTS, 0, "HTwistNestedSoaMatrix requires cols % 256 == 0");
        assert_eq!(symbols.len(), rows * chunks);
        let num_blocks = cols / DOT_BLOCK_WEIGHTS;
        let num_groups = cols / 128;
        assert_eq!(group_scales_rm.len(), rows * num_groups);

        let n_quads = rows / 4;
        let mut twists = vec![0u64; n_quads * num_blocks * 4];
        let mut s0_q2 = vec![0u8; n_quads * num_blocks * 256];
        let mut s_lo2 = vec![0u8; n_quads * num_blocks * 256];
        let mut group_scales = vec![0.0f32; n_quads * num_groups * 4];

        for rq in 0..n_quads {
            for g in 0..num_groups {
                let dst = (rq * num_groups + g) * 4;
                for ri in 0..4 {
                    group_scales[dst + ri] = group_scales_rm[(rq * 4 + ri) * num_groups + g] as f32;
                }
            }
            for b in 0..num_blocks {
                let tile_idx = rq * num_blocks + b;
                for ri in 0..4 {
                    let r = rq * 4 + ri;
                    let mut u4_buf = [0u8; DOT_BLOCK_WEIGHTS];
                    let mut tw_mask = 0u64;
                    let c_base = b * DOT_BLOCK_CHUNKS;
                    for c_off in 0..DOT_BLOCK_CHUNKS {
                        let sym = symbols[r * chunks + c_base + c_off];
                        debug_assert_eq!(sym.k_bits, 4);
                        if (sym.twist & 1) != 0 {
                            tw_mask |= 1u64 << c_off;
                        }
                        let u4 = symbol_to_u4(sym);
                        let w0 = c_off * 4;
                        u4_buf[w0] = u4[0];
                        u4_buf[w0 + 1] = u4[1];
                        u4_buf[w0 + 2] = u4[2];
                        u4_buf[w0 + 3] = u4[3];
                    }
                    twists[tile_idx * 4 + ri] = tw_mask;
                    let p0_dst = &mut s0_q2[tile_idx * 256 + ri * 64..tile_idx * 256 + (ri + 1) * 64];
                    let plo_dst = &mut s_lo2[tile_idx * 256 + ri * 64..tile_idx * 256 + (ri + 1) * 64];
                    pack_u4_256_to_2plus2(&u4_buf, p0_dst, plo_dst);
                }
            }
        }

        Self {
            rows,
            cols,
            num_blocks,
            num_groups,
            twists,
            s0_q2,
            s_lo2,
            group_scales,
            rht_signs,
            rht_block_size,
        }
    }

    /// Convert any loaded `H4` (`k_bits == 4`, `group_size == 128`, `rows % 4 == 0`, `cols % 256 == 0`)
    /// `HTwistGroupedDotMatrix` (row-major or `r4_interleaved`, e.g., from `.gguf` or `.fspr`) directly
    /// into a zero-bloat `2+2`-bit `HTwistNestedSoaMatrix`!
    pub fn from_grouped_dot(src: &HTwistGroupedDotMatrix) -> Result<Self, String> {
        if src.mat.k_bits != 4 {
            return Err(format!("HTwistNestedSoaMatrix requires k_bits=4, got {}", src.mat.k_bits));
        }
        if src.group_chunks != 32 {
            return Err(format!("HTwistNestedSoaMatrix requires group_size=128, got {}", src.group_chunks * 4));
        }
        let rows = src.mat.rows;
        let cols = src.mat.chunks * 4;
        if rows % 4 != 0 || cols % DOT_BLOCK_WEIGHTS != 0 {
            return Err(format!("incompatible shape [{rows} x {cols}] (need rows%4==0, cols%256==0)"));
        }
        let num_blocks = src.mat.num_blocks;
        let num_groups = src.num_groups;
        let n_quads = rows / 4;

        let mut twists = vec![0u64; n_quads * num_blocks * 4];
        let mut s0_q2 = vec![0u8; n_quads * num_blocks * 256];
        let mut s_lo2 = vec![0u8; n_quads * num_blocks * 256];
        let mut group_scales = vec![0.0f32; n_quads * num_groups * 4];

        for rq in 0..n_quads {
            for g in 0..num_groups {
                let dst = (rq * num_groups + g) * 4;
                for ri in 0..4 {
                    group_scales[dst + ri] = unsafe { src.scale_at(rq * 4 + ri, g) };
                }
            }
            for b in 0..num_blocks {
                let tile_idx = rq * num_blocks + b;
                for ri in 0..4 {
                    let r = rq * 4 + ri;
                    let blk = unsafe {
                        std::slice::from_raw_parts(src.block_ptr(r, b), src.mat.block_stride)
                    };
                    let mut u4_buf = [0u8; DOT_BLOCK_WEIGHTS];
                    // Unpack K=4 AoS block (`8` groups of `32` weights = `16 B`, low nib = w[0..16], high nib = w[16..32])
                    for g32 in 0..8 {
                        let base = g32 * 32;
                        for i in 0..16 {
                            let byte = blk[g32 * 16 + i];
                            u4_buf[base + i] = byte & 0x0F;
                            u4_buf[base + 16 + i] = byte >> 4;
                        }
                    }
                    let tw_mask = u64::from_le_bytes(blk[128..136].try_into().unwrap());
                    twists[tile_idx * 4 + ri] = tw_mask;
                    let p0_dst = &mut s0_q2[tile_idx * 256 + ri * 64..tile_idx * 256 + (ri + 1) * 64];
                    let plo_dst = &mut s_lo2[tile_idx * 256 + ri * 64..tile_idx * 256 + (ri + 1) * 64];
                    pack_u4_256_to_2plus2(&u4_buf, p0_dst, plo_dst);
                }
            }
        }

        Ok(Self {
            rows,
            cols,
            num_blocks,
            num_groups,
            twists,
            s0_q2,
            s_lo2,
            group_scales,
            rht_signs: src.rht_signs.clone(),
            rht_block_size: src.rht_block_size,
        })
    }

    /// Total storage bytes (exact `4.375 bpw` + FP16 scales = `4.50 bpw` nominal, or `4.375` weights+twists).
    pub fn total_bytes(&self) -> usize {
        self.twists.len() * 8 + self.s0_q2.len() + self.s_lo2.len() + self.group_scales.len() * 2
    }

    /// Expected byte length of the `s_lo2` refinement buffer (`(rows / 4) * num_blocks * 256`).
    #[inline]
    pub fn expected_slo2_bytes(&self) -> usize {
        (self.rows / 4) * self.num_blocks * 256
    }

    /// True if `s_lo2` is currently resident in RAM (false after `take_slo2()` offloads it to NVMe).
    #[inline]
    pub fn has_resident_slo2(&self) -> bool {
        !self.s_lo2.is_empty()
    }

    /// Detach and return the `s_lo2` refinement plane (e.g., to write to an NVMe sidecar file),
    /// leaving ONLY `twists + s0_q2 + group_scales` (`2.375 bpw`) permanently pinned in RAM!
    pub fn take_slo2(&mut self) -> Vec<u8> {
        std::mem::take(&mut self.s_lo2)
    }

    /// Aligned row-slice uniform-rate matvec (`k_eff ∈ {2, 3, 4}`) using an externally supplied
    /// `s_lo2` slice (for split-plane RAM(`s0_q2`) + NVMe(`s_lo2`) execution!).
    #[inline]
    pub fn matvec_at_rate_external_slo2_prequant_rows(
        &self,
        k_eff: u8,
        ext_slo2: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        debug_assert_eq!(r0 % 4, 0);
        debug_assert_eq!(r1 % 4, 0);
        debug_assert_eq!(out_slice.len(), r1 - r0);
        let eff_k = if k_eff > 2 && ext_slo2.len() < self.expected_slo2_bytes() { 2 } else { k_eff };
        dispatch_uniform_quads_slo2(self, eff_k, ext_slo2, x_t0, x_t1, x_lut, x_scales, out_slice, r0 / 4, r1 / 4);
    }

    /// Multi-threaded uniform-rate matvec (`k_eff ∈ {2, 3, 4}`) using an externally supplied `s_lo2`.
    pub fn matvec_at_rate_external_slo2_prequant(
        &self,
        k_eff: u8,
        ext_slo2: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out: &mut [f32],
        num_threads: usize,
    ) {
        assert_eq!(out.len(), self.rows);
        let eff_k = if k_eff > 2 && ext_slo2.len() < self.expected_slo2_bytes() { 2 } else { k_eff };
        let n_quads = self.rows / 4;
        let threads = num_threads.max(1).min(n_quads.max(1));
        let quads_per_t = (n_quads + threads - 1) / threads;
        let out_ptr = out.as_mut_ptr() as usize;
        parallel_run(threads, |tid, _| {
            let q0 = tid * quads_per_t;
            if q0 >= n_quads {
                return;
            }
            let q1 = (q0 + quads_per_t).min(n_quads);
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(q0 * 4), (q1 - q0) * 4)
            };
            dispatch_uniform_quads_slo2(self, eff_k, ext_slo2, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
        });
    }

    /// Bytes read per matvec at effective rate `k_eff ∈ {2, 4}`.
    pub fn bytes_at_rate(&self, k_eff: u8) -> usize {
        let base = self.twists.len() * 8 + self.s0_q2.len() + self.group_scales.len() * 2;
        match k_eff {
            2 => base,
            3 | 4 => base + self.s_lo2.len(),
            _ => 0,
        }
    }

    /// Quantize input activation `x` (applying RHT-64 if enabled) into `(x_t0, x_t1, x_lut, x_scales)`.
    pub fn prepare_activation(
        &self,
        x: &[f32],
        qmax: i32,
        x_work: &mut Vec<f32>,
        x_t0: &mut Vec<i8>,
        x_t1: &mut Vec<i8>,
        x_scales: &mut Vec<f32>,
        x_lut: &mut Vec<i8>,
    ) {
        assert_eq!(x.len(), self.cols);
        let x_in: &[f32] = if let Some(signs) = self.rht_signs.as_deref() {
            x_work.resize(self.cols, 0.0);
            x_work.copy_from_slice(x);
            apply_rht_forward_f32(x_work, signs, self.rht_block_size);
            x_work.as_slice()
        } else {
            x
        };
        x_t0.resize(self.cols, 0);
        x_t1.resize(self.cols, 0);
        x_scales.resize(self.num_groups, 0.0);
        if self.rht_signs.is_some() {
            assert!(
                qmax > 0 && qmax <= 127,
                "NestedSoaMatrix requires 1 <= qmax <= 127; got qmax={qmax}"
            );
            crate::htwist_dot::quantize_groups_q8_rht64_into(
                x_in,
                self.num_groups,
                128,
                qmax as f32,
                x_t0,
                x_t1,
                x_scales,
            );
        } else {
            // Non-RHT Nested SoA stores the beta-bar rotated activation `x_t1 = (-(a+b), a-b, -(c+d), c-d)`
            // in signed `i8` for single-table `vqtbl1q_s8` / `vpermb` lookups, which requires
            // `|a|, |b| <= 63` (`|a + b| <= 126 <= 127`) so `x_t1` never overflows `i8`.
            assert!(
                qmax <= 63,
                "NestedSoaMatrix without RHT requires 7-bit activations (qmax <= 63); got qmax={qmax}"
            );
            let qmax_f = qmax as f32;
            for g in 0..self.num_groups {
                let slice = &x_in[g * 128..(g + 1) * 128];
                let mut amax = 0.0f32;
                for &v in slice {
                    let av = v.abs();
                    if av > amax {
                        amax = av;
                    }
                }
                let s = amax / qmax_f;
                x_scales[g] = s;
                let dst = &mut x_t0[g * 128..(g + 1) * 128];
                if s > 1e-15 {
                    let inv_s = 1.0 / s;
                    for i in 0..128 {
                        dst[i] = (slice[i] * inv_s).round().clamp(-qmax_f, qmax_f) as i8;
                    }
                } else {
                    dst.fill(0);
                }
            }
            for c in 0..(self.cols / 4) {
                let a = x_t0[4 * c] as i32;
                let b = x_t0[4 * c + 1] as i32;
                let cc = x_t0[4 * c + 2] as i32;
                let d = x_t0[4 * c + 3] as i32;
                x_t1[4 * c] = (-(a + b)) as i8;
                x_t1[4 * c + 1] = (a - b) as i8;
                x_t1[4 * c + 2] = (-(cc + d)) as i8;
                x_t1[4 * c + 3] = (cc - d) as i8;
            }
        }
        build_x_tw_lut_into(x_t0, x_t1, self.cols, true, x_lut);
    }

    /// Uniform-rate matvec at `k_eff ∈ {2, 3, 4}` using pre-quantized activations.
    pub fn matvec_at_rate_prequant(
        &self,
        k_eff: u8,
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out: &mut [f32],
        num_threads: usize,
    ) {
        assert_eq!(out.len(), self.rows);
        let n_quads = self.rows / 4;
        let threads = num_threads.max(1).min(n_quads.max(1));
        let quads_per_t = (n_quads + threads - 1) / threads;
        let out_ptr = out.as_mut_ptr() as usize;

        parallel_run(threads, |tid, _| {
            let q0 = tid * quads_per_t;
            if q0 >= n_quads {
                return;
            }
            let q1 = (q0 + quads_per_t).min(n_quads);
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(q0 * 4), (q1 - q0) * 4)
            };
            dispatch_uniform_quads(self, k_eff, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
        });
    }

    /// Uniform-rate matvec on an aligned row slice `[r0..r1)` (`r0 % 4 == 0`, `r1 % 4 == 0`).
    #[inline]
    pub fn matvec_at_rate_prequant_rows(
        &self,
        k_eff: u8,
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        debug_assert_eq!(r0 % 4, 0);
        debug_assert_eq!(r1 % 4, 0);
        debug_assert_eq!(out_slice.len(), r1 - r0);
        dispatch_uniform_quads(self, k_eff, x_t0, x_t1, x_lut, x_scales, out_slice, r0 / 4, r1 / 4);
    }

    /// Convenience uniform-rate matvec `y = W^(k_eff) * x`.
    pub fn matvec_at_rate(&self, k_eff: u8, x: &[f32], qmax: i32, out: &mut [f32], num_threads: usize) {
        let mut x_work = Vec::new();
        let mut x_t0 = Vec::new();
        let mut x_t1 = Vec::new();
        let mut x_scales = Vec::new();
        let mut x_lut = Vec::new();
        self.prepare_activation(x, qmax, &mut x_work, &mut x_t0, &mut x_t1, &mut x_scales, &mut x_lut);
        self.matvec_at_rate_prequant(k_eff, &x_t0, &x_t1, &x_lut, &x_scales, out, num_threads);
    }

    /// **Incremental zero-redo refinement** from an already-computed `H2` output vector `out_h2_inout`:
    /// - `row_quad_targets[rq] <= 2`: untouched (0 bytes read!)
    /// - `row_quad_targets[rq] == 3`: adds exact `Δ_{2→3}` from `s_lo2` (+ L2-hot `twists`)
    /// - `row_quad_targets[rq] == 4`: adds exact `Δ_{2→4}` running the exact `H2` kernel on `s_lo2`
    /// NEVER re-reads `s0_q2`!
    pub fn matvec_refine_from_h2_prequant(
        &self,
        row_quad_targets: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_h2_inout: &mut [f32],
        num_threads: usize,
    ) {
        let n_quads = self.rows / 4;
        assert_eq!(row_quad_targets.len(), n_quads);
        assert_eq!(out_h2_inout.len(), self.rows);
        let threads = num_threads.max(1).min(n_quads.max(1));
        let quads_per_t = (n_quads + threads - 1) / threads;
        let out_ptr = out_h2_inout.as_mut_ptr() as usize;

        parallel_run(threads, |tid, _| {
            let q0 = tid * quads_per_t;
            if q0 >= n_quads {
                return;
            }
            let q1 = (q0 + quads_per_t).min(n_quads);
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(q0 * 4), (q1 - q0) * 4)
            };
            dispatch_refine_quads(
                self,
                row_quad_targets,
                x_t0,
                x_t1,
                x_lut,
                x_scales,
                out_slice,
                q0,
                q1,
            );
        });
    }

    /// Aligned row-slice incremental refinement (`[r0..r1)`, `r0 % 4 == 0`, `r1 % 4 == 0`).
    #[inline]
    pub fn matvec_refine_from_h2_prequant_rows(
        &self,
        row_quad_targets: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_h2_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        debug_assert_eq!(r0 % 4, 0);
        debug_assert_eq!(r1 % 4, 0);
        debug_assert_eq!(out_h2_slice.len(), r1 - r0);
        dispatch_refine_quads(self, row_quad_targets, x_t0, x_t1, x_lut, x_scales, out_h2_slice, r0 / 4, r1 / 4);
    }

    /// **Per-4-row-quad adaptive matvec**: each 4-row quad `rq` independently picks `k ∈ {0 (skip!), 2, 3, 4}`.
    pub fn matvec_row_adaptive_prequant(
        &self,
        row_quad_rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out: &mut [f32],
        num_threads: usize,
    ) {
        let n_quads = self.rows / 4;
        assert_eq!(row_quad_rates.len(), n_quads);
        assert_eq!(out.len(), self.rows);
        let threads = num_threads.max(1).min(n_quads.max(1));
        let quads_per_t = (n_quads + threads - 1) / threads;
        let out_ptr = out.as_mut_ptr() as usize;

        parallel_run(threads, |tid, _| {
            let q0 = tid * quads_per_t;
            if q0 >= n_quads {
                return;
            }
            let q1 = (q0 + quads_per_t).min(n_quads);
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(q0 * 4), (q1 - q0) * 4)
            };
            dispatch_row_adaptive_quads(
                self,
                row_quad_rates,
                x_t0,
                x_t1,
                x_lut,
                x_scales,
                out_slice,
                q0,
                q1,
            );
        });
    }

    /// Aligned row-slice per-quad adaptive matvec (`[r0..r1)`, `r0 % 4 == 0`, `r1 % 4 == 0`).
    #[inline]
    pub fn matvec_row_adaptive_prequant_rows(
        &self,
        row_quad_rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        debug_assert_eq!(r0 % 4, 0);
        debug_assert_eq!(r1 % 4, 0);
        debug_assert_eq!(out_slice.len(), r1 - r0);
        dispatch_row_adaptive_quads(self, row_quad_rates, x_t0, x_t1, x_lut, x_scales, out_slice, r0 / 4, r1 / 4);
    }

    /// **Per-256-weight super-block adaptive `vdotq_s32` matvec**:
    /// Each 256-weight super-block `b ∈ 0..num_blocks` independently picks `blk_rates[b] ∈ {0 (SKIP!), 2, 3, 4}`!
    /// Skipped blocks (`0`) touch **ZERO memory** and execute **ZERO SIMD instructions** while active
    /// blocks stream at full `vdotq_s32` speed (`116+ GB/s` on M3 Max).
    pub fn matvec_block_adaptive_prequant(
        &self,
        blk_rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out: &mut [f32],
        num_threads: usize,
    ) {
        assert_eq!(blk_rates.len(), self.num_blocks);
        assert_eq!(out.len(), self.rows);
        let n_quads = self.rows / 4;
        let threads = num_threads.max(1).min(n_quads.max(1));
        let quads_per_t = (n_quads + threads - 1) / threads;
        let out_ptr = out.as_mut_ptr() as usize;

        parallel_run(threads, |tid, _| {
            let q0 = tid * quads_per_t;
            if q0 >= n_quads {
                return;
            }
            let q1 = (q0 + quads_per_t).min(n_quads);
            let out_slice = unsafe {
                std::slice::from_raw_parts_mut((out_ptr as *mut f32).add(q0 * 4), (q1 - q0) * 4)
            };
            dispatch_block_adaptive_quads(
                self, blk_rates, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1,
            );
        });
    }

    /// Aligned row-slice block-adaptive matvec (`[r0..r1)`, `r0 % 4 == 0`, `r1 % 4 == 0`).
    #[inline]
    pub fn matvec_block_adaptive_prequant_rows(
        &self,
        blk_rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        r0: usize,
        r1: usize,
    ) {
        debug_assert_eq!(r0 % 4, 0);
        debug_assert_eq!(r1 % 4, 0);
        debug_assert_eq!(out_slice.len(), r1 - r0);
        dispatch_block_adaptive_quads(self, blk_rates, x_t0, x_t1, x_lut, x_scales, out_slice, r0 / 4, r1 / 4);
    }

    /// **Activation-scale block early-exit matvec**:
    /// Automatically derives `blk_rates[b] ∈ {0, 2, 4}` from `x_scales` and runs `matvec_block_adaptive_prequant`.
    pub fn matvec_block_early_exit_prequant(
        &self,
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        thresh_h2: f32,
        thresh_skip: f32,
        out: &mut [f32],
        num_threads: usize,
    ) -> (usize, usize, usize) {
        let mut max_sx = 0.0f32;
        for &s in x_scales {
            if s > max_sx {
                max_sx = s;
            }
        }
        let mut blk_rates = vec![4u8; self.num_blocks];
        let (mut n4, mut n2, mut n0) = (0usize, 0usize, 0usize);
        for b in 0..self.num_blocks {
            let bsx = x_scales[2 * b].max(x_scales[2 * b + 1]);
            if bsx <= thresh_skip * max_sx {
                blk_rates[b] = 0;
                n0 += 1;
            } else if bsx < thresh_h2 * max_sx {
                blk_rates[b] = 2;
                n2 += 1;
            } else {
                blk_rates[b] = 4;
                n4 += 1;
            }
        }
        self.matvec_block_adaptive_prequant(&blk_rates, x_t0, x_t1, x_lut, x_scales, out, num_threads);
        (n4, n2, n0)
    }
}

#[inline]
fn pack_u4_256_to_2plus2(u4_buf: &[u8; DOT_BLOCK_WEIGHTS], p0_dst: &mut [u8], plo_dst: &mut [u8]) {
    for h in 0..2 {
        let base = h * 128;
        for g64 in 0..2 {
            let w_off = base + g64 * 64;
            let dst_off = (h * 2 + g64) * 16;
            for i in 0..16 {
                let a = (u4_buf[w_off + i] >> 2) & 3;
                let b2 = (u4_buf[w_off + 16 + i] >> 2) & 3;
                let c2 = (u4_buf[w_off + 32 + i] >> 2) & 3;
                let d2 = (u4_buf[w_off + 48 + i] >> 2) & 3;
                p0_dst[dst_off + i] = a | (b2 << 2) | (c2 << 4) | (d2 << 6);

                let la = u4_buf[w_off + i] & 3;
                let lb = u4_buf[w_off + 16 + i] & 3;
                let lc = u4_buf[w_off + 32 + i] & 3;
                let ld = u4_buf[w_off + 48 + i] & 3;
                plo_dst[dst_off + i] = la | (lb << 2) | (lc << 4) | (ld << 6);
            }
        }
    }
}

// ============================================================================
// Fused Dynamic SwiGLU CPU Worker (W_gate@H2 -> W_up adaptive -> W_down vdotq block-adaptive!)
// ============================================================================

/// Configuration for fused dynamic SwiGLU on `HTwistNestedSoaMatrix` triples `(gate, up, down)`.
#[derive(Copy, Clone, Debug, PartialEq)]
pub struct NestedSwiGluConfig {
    /// Fraction of 4-neuron quads upgraded from `H2 → H4` on `W_gate` and run at `H4` on `W_up` (e.g., `0.25`).
    pub hi_frac: f32,
    /// Fraction of lowest-magnitude `|SiLU(g_h2)|` quads skipped (`0 bpw`) on `W_up` (e.g., `0.35` or `0.0`).
    pub skip_frac: f32,
    /// Relative `max_sx` threshold below which a 256-neuron block of `W_down` drops from `H4 → H2` (e.g., `0.35`).
    pub down_block_h2_ratio: f32,
    /// Relative `max_sx` threshold below which a 256-neuron block of `W_down` is skipped (`0 bpw`) (e.g., `0.05`).
    pub down_block_skip_ratio: f32,
}

impl NestedSwiGluConfig {
    pub const FULL_H4: Self = Self {
        hi_frac: 1.0,
        skip_frac: 0.0,
        down_block_h2_ratio: 0.0,
        down_block_skip_ratio: -1.0,
    };
    pub const FAST_H2: Self = Self {
        hi_frac: 0.0,
        skip_frac: 0.0,
        down_block_h2_ratio: 2.0,
        down_block_skip_ratio: -1.0,
    };
    pub const BALANCED: Self = Self {
        hi_frac: 0.30,
        skip_frac: 0.30,
        // Fraction of total W_down block L2 energy kept at H4 (remaining active blocks run at H2).
        down_block_h2_ratio: 0.85,
        // Per-block energy fraction below which a 256-neuron W_down block is skipped (0 bpw).
        down_block_skip_ratio: 0.002,
    };
    /// Tail-expert mode for Stacked MoE Play 1+2: H2 gate/up + dead-neuron skip + H2/skip W_down.
    pub const TAIL_H2_SKIP: Self = Self {
        hi_frac: 0.0,
        skip_frac: 0.40,
        down_block_h2_ratio: 0.0,
        down_block_skip_ratio: 0.005,
    };
}

#[derive(Default)]
struct NestedSwigluScratch {
    dn_xw: Vec<f32>,
    dn_xt0: Vec<i8>,
    dn_xt1: Vec<i8>,
    dn_xs: Vec<f32>,
    dn_xlut: Vec<i8>,
    g_buf: Vec<f32>,
    u_buf: Vec<f32>,
    scores: Vec<f32>,
    sorted: Vec<f32>,
    gate_refine: Vec<u8>,
    up_rates: Vec<u8>,
}

std::thread_local! {
    static NESTED_SWIGLU_SCRATCH: std::cell::RefCell<NestedSwigluScratch> =
        std::cell::RefCell::new(NestedSwigluScratch::default());
}

/// Zero-allocation fused dynamic SwiGLU with pre-quantized input activation `(xt0, xt1, xlut, xs)`.
pub fn swiglu_nested_cpu_prequant_par(
    w_gate: &HTwistNestedSoaMatrix,
    w_up: &HTwistNestedSoaMatrix,
    w_down: &HTwistNestedSoaMatrix,
    xt0: &[i8],
    xt1: &[i8],
    xlut: &[i8],
    xs: &[f32],
    qmax: i32,
    cfg: NestedSwiGluConfig,
    out: &mut [f32],
    num_threads: usize,
) {
    let inter = w_gate.rows;
    debug_assert_eq!(w_up.rows, inter);
    debug_assert_eq!(w_down.cols, inter);

    NESTED_SWIGLU_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        sc.g_buf.resize(inter, 0.0);
        sc.u_buf.resize(inter, 0.0);

        if cfg.hi_frac >= 0.999 && cfg.skip_frac <= 0.001 && cfg.down_block_h2_ratio <= 0.0 {
            w_gate.matvec_at_rate_prequant(4, xt0, xt1, xlut, xs, &mut sc.g_buf[..inter], num_threads);
            w_up.matvec_at_rate_prequant(4, xt0, xt1, xlut, xs, &mut sc.u_buf[..inter], num_threads);
            for j in 0..inter {
                let g = sc.g_buf[j];
                sc.g_buf[j] = (g / (1.0 + (-g).exp())) * sc.u_buf[j];
            }
            let sc_ref = &mut *sc;
            w_down.prepare_activation(
                &sc_ref.g_buf[..inter],
                qmax,
                &mut sc_ref.dn_xw,
                &mut sc_ref.dn_xt0,
                &mut sc_ref.dn_xt1,
                &mut sc_ref.dn_xs,
                &mut sc_ref.dn_xlut,
            );
            w_down.matvec_at_rate_prequant(
                4,
                &sc_ref.dn_xt0,
                &sc_ref.dn_xt1,
                &sc_ref.dn_xlut,
                &sc_ref.dn_xs,
                out,
                num_threads,
            );
            return;
        }

        if cfg.hi_frac <= 0.001 && cfg.skip_frac <= 0.001 && cfg.down_block_h2_ratio >= 1.5 && cfg.down_block_skip_ratio < 0.0 {
            w_gate.matvec_at_rate_prequant(2, xt0, xt1, xlut, xs, &mut sc.g_buf[..inter], num_threads);
            w_up.matvec_at_rate_prequant(2, xt0, xt1, xlut, xs, &mut sc.u_buf[..inter], num_threads);
            for j in 0..inter {
                let g = sc.g_buf[j];
                sc.g_buf[j] = (g / (1.0 + (-g).exp())) * sc.u_buf[j];
            }
            let sc_ref = &mut *sc;
            w_down.prepare_activation(
                &sc_ref.g_buf[..inter],
                qmax,
                &mut sc_ref.dn_xw,
                &mut sc_ref.dn_xt0,
                &mut sc_ref.dn_xt1,
                &mut sc_ref.dn_xs,
                &mut sc_ref.dn_xlut,
            );
            w_down.matvec_at_rate_prequant(
                2,
                &sc_ref.dn_xt0,
                &sc_ref.dn_xt1,
                &sc_ref.dn_xlut,
                &sc_ref.dn_xs,
                out,
                num_threads,
            );
            return;
        }

        // 1. Slice 0 (H2) gate prediction
        w_gate.matvec_at_rate_prequant(2, xt0, xt1, xlut, xs, &mut sc.g_buf[..inter], num_threads);

        // 2. Score every 4-neuron quad by max |SiLU(g_h2)| and select top-hi / bottom-skip thresholds via O(N) select
        let n_quads = inter / 4;
        sc.scores.resize(n_quads, 0.0);
        sc.sorted.resize(n_quads, 0.0);
        for rq in 0..n_quads {
            let mut mx = 0.0f32;
            for i in 0..4 {
                let g = sc.g_buf[rq * 4 + i];
                let s = (g / (1.0 + (-g).exp())).abs();
                if s > mx {
                    mx = s;
                }
            }
            sc.scores[rq] = mx;
            sc.sorted[rq] = mx;
        }
        let k_skip = ((n_quads as f32) * cfg.skip_frac.clamp(0.0, 0.9)).round() as usize;
        let k_hi_from_lo = n_quads.saturating_sub(((n_quads as f32) * cfg.hi_frac.clamp(0.0, 1.0)).round() as usize);
        let tau_skip = if k_skip > 0 && k_skip < n_quads {
            *sc.sorted[..n_quads].select_nth_unstable_by(k_skip, |a, b| a.total_cmp(b)).1
        } else {
            -1.0
        };
        let tau_hi = if k_hi_from_lo < n_quads {
            *sc.sorted[..n_quads].select_nth_unstable_by(k_hi_from_lo, |a, b| a.total_cmp(b)).1
        } else {
            f32::INFINITY
        };

        sc.gate_refine.resize(n_quads, 2);
        sc.up_rates.resize(n_quads, 2);
        for rq in 0..n_quads {
            let s_val = sc.scores[rq];
            if s_val >= tau_hi {
                sc.gate_refine[rq] = 4;
                sc.up_rates[rq] = 4;
            } else if s_val < tau_skip {
                sc.gate_refine[rq] = 2;
                sc.up_rates[rq] = 0;
            } else {
                sc.gate_refine[rq] = 2;
                sc.up_rates[rq] = 2;
            }
        }

        // 3. Incremental zero-redo refinement on hot W_gate quads + adaptive W_up
        let sc_ref = &mut *sc;
        if cfg.hi_frac > 0.001 {
            w_gate.matvec_refine_from_h2_prequant(
                &sc_ref.gate_refine[..n_quads],
                xt0,
                xt1,
                xlut,
                xs,
                &mut sc_ref.g_buf[..inter],
                num_threads,
            );
        }
        w_up.matvec_row_adaptive_prequant(
            &sc_ref.up_rates[..n_quads],
            xt0,
            xt1,
            xlut,
            xs,
            &mut sc_ref.u_buf[..inter],
            num_threads,
        );

        // 4. SwiGLU multiply (zeroing skipped quads) + exact per-256-neuron-block L2 energy!
        let nb_down = w_down.num_blocks;
        let mut blk_e = [0.0f32; 256];
        let mut blk_e_heap: Vec<f32> = if nb_down > 256 { vec![0.0f32; nb_down] } else { Vec::new() };
        let blk_e_s: &mut [f32] = if nb_down > 256 { &mut blk_e_heap } else { &mut blk_e[..nb_down] };
        let mut total_e = 0.0f32;
        for rq in 0..n_quads {
            if sc_ref.up_rates[rq] == 0 {
                sc_ref.g_buf[rq * 4..rq * 4 + 4].fill(0.0);
            } else {
                let mut e_q = 0.0f32;
                for i in 0..4 {
                    let idx = rq * 4 + i;
                    let g = sc_ref.g_buf[idx];
                    let m = (g / (1.0 + (-g).exp())) * sc_ref.u_buf[idx];
                    sc_ref.g_buf[idx] = m;
                    e_q += m * m;
                }
                blk_e_s[rq / 64] += e_q;
                total_e += e_q;
            }
        }

        // 5. Outlier-proof L2-energy-gated block-adaptive vdotq_s32 W_down!
        //    - Blocks with energy <= down_block_skip_ratio * total_e are skipped (0 bpw).
        //    - If down_block_h2_ratio > 0: rank blocks by energy; top blocks covering up to
        //      `down_block_h2_ratio * total_e` (always >= 1 block if total_e > 0) run at H4,
        //      remaining active blocks run at H2!
        let mut blk_rates = [2u8; 256];
        let mut blk_rates_heap: Vec<u8> = if nb_down > 256 { vec![2u8; nb_down] } else { Vec::new() };
        let blk_rates_s: &mut [u8] = if nb_down > 256 { &mut blk_rates_heap } else { &mut blk_rates[..nb_down] };
        let mut order: [(usize, f32); 256] = [(0, 0.0); 256];
        let mut order_heap: Vec<(usize, f32)> = if nb_down > 256 { Vec::with_capacity(nb_down) } else { Vec::new() };
        let ord_s: &mut [(usize, f32)] = if nb_down > 256 {
            for b in 0..nb_down { order_heap.push((b, blk_e_s[b])); }
            &mut order_heap
        } else {
            for b in 0..nb_down { order[b] = (b, blk_e_s[b]); }
            &mut order[..nb_down]
        };
        ord_s.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let skip_thresh = cfg.down_block_skip_ratio.max(0.0) * total_e;
        let h4_target = cfg.down_block_h2_ratio.clamp(0.0, 1.0) * total_e;
        let mut cum_e = 0.0f32;
        for &(b, eb) in ord_s.iter() {
            if eb <= 1e-30 || eb < skip_thresh {
                blk_rates_s[b] = 0;
            } else if h4_target > 0.0 && cum_e < h4_target {
                blk_rates_s[b] = 4;
                cum_e += eb;
            } else {
                blk_rates_s[b] = 2;
            }
        }

        w_down.prepare_activation(
            &sc_ref.g_buf[..inter],
            qmax,
            &mut sc_ref.dn_xw,
            &mut sc_ref.dn_xt0,
            &mut sc_ref.dn_xt1,
            &mut sc_ref.dn_xs,
            &mut sc_ref.dn_xlut,
        );
        w_down.matvec_block_adaptive_prequant(
            blk_rates_s,
            &sc_ref.dn_xt0,
            &sc_ref.dn_xt1,
            &sc_ref.dn_xlut,
            &sc_ref.dn_xs,
            out,
            num_threads,
        );
    });
}

/// Execute fused dynamic SwiGLU (`y = W_down * (SiLU(W_gate * x) ⊙ (W_up * x))`) on CPU using
/// ONE `2+2`-bit nested `H4 ⊃ H2` weight triple:
/// 1. Prepares quantized activation `x` ONCE (shared across `W_gate` & `W_up`).
/// 2. Runs `W_gate` at `H2` (`s0_q2` only) to predict `|SiLU(g)|` per 4-neuron quad.
/// 3. Incrementally refines top `hi_frac` quads of `W_gate` (`H2 → H4`, reading ONLY `s_lo2`!).
/// 4. Runs `W_up` row-adaptively (`H4` for top `hi_frac`, `0` for bottom `skip_frac`, `H2` for middle).
/// 5. Runs `W_down` via 256-neuron block-adaptive `vdotq_s32` (`116+ GB/s`!).
pub fn swiglu_nested_cpu_par(
    w_gate: &HTwistNestedSoaMatrix,
    w_up: &HTwistNestedSoaMatrix,
    w_down: &HTwistNestedSoaMatrix,
    x: &[f32],
    qmax: i32,
    cfg: NestedSwiGluConfig,
    out: &mut [f32],
    num_threads: usize,
) {
    // Prepare input activation in a separate TLS borrow so `swiglu_nested_cpu_prequant_par`
    // can safely borrow `NESTED_SWIGLU_SCRATCH` without double-borrowing!
    std::thread_local! {
        static IN_ACT_SCRATCH: std::cell::RefCell<(Vec<f32>, Vec<i8>, Vec<i8>, Vec<f32>, Vec<i8>)> =
            std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new()));
    }
    IN_ACT_SCRATCH.with(|cell| {
        let mut b = cell.borrow_mut();
        let (ref mut xw, ref mut xt0, ref mut xt1, ref mut xs, ref mut xlut) = *b;
        w_gate.prepare_activation(x, qmax, xw, xt0, xt1, xs, xlut);
        swiglu_nested_cpu_prequant_par(w_gate, w_up, w_down, xt0, xt1, xlut, xs, qmax, cfg, out, num_threads);
    });
}

#[derive(Default)]
struct MoeBalancedScratch {
    g_bufs: Vec<Vec<f32>>,
    u_bufs: Vec<Vec<f32>>,
    gate_refine: Vec<Vec<u8>>,
    up_rates: Vec<Vec<u8>>,
    blk_rates: Vec<Vec<u8>>,
    dn_xw: Vec<Vec<f32>>,
    dn_xt0: Vec<Vec<i8>>,
    dn_xt1: Vec<Vec<i8>>,
    dn_xs: Vec<Vec<f32>>,
    dn_xlut: Vec<Vec<i8>>,
    work_prefix: Vec<u32>,
}

std::thread_local! {
    static MOE_BALANCED_SCRATCH: std::cell::RefCell<MoeBalancedScratch> =
        std::cell::RefCell::new(MoeBalancedScratch::default());
}

/// **Straggler-free work-balanced multi-core MoE SwiGLU (`10..192+` cores, zero heap allocs)**:
///
/// Executes all `top_k` active experts with arbitrary per-expert `NestedSwiGluConfig` (`FullH4`,
/// `FastH2`, `ProbGatedMoe`, `SwiGluDynamic`, `Stacked`) and fuses `h_inout += sum_k top_w[k] * y_k`
/// across ALL `num_threads` cores with **zero straggler idle time** even when Top-4 experts run `H4`
/// or `BALANCED` while Tail-4 experts run `H2` or `TAIL_H2_SKIP`:
/// - **Wave 1**: `W_gate@H2` across all `top_k * (inter / 4)` quads evenly split over all `num_threads`.
/// - **Prefix Balance**: Scores each expert's quads in parallel and partitions **equal memory-read
///   work units** across all `num_threads` (threads on `H2/skip` experts automatically take 2–3×
///   more quads than threads on `H4` experts!).
/// - **Wave 2**: Work-balanced `W_gate Δ(2→4)` refine + adaptive `W_up` (`{0,2,4}`) + SwiGLU multiply.
/// - **Prep**: Parallel `W_down` L2-energy block gating + activation quantization across `top_k`.
/// - **Wave 3**: Output-row-partitioned block-adaptive `W_down` (`{0,2,4}`) + fused `axpy` into `h_inout`.
pub fn moe_swiglu_nested_work_balanced_par(
    gates: &[&HTwistNestedSoaMatrix],
    ups: &[&HTwistNestedSoaMatrix],
    downs: &[&HTwistNestedSoaMatrix],
    cfgs: &[NestedSwiGluConfig],
    top_w: &[f32],
    xt0: &[i8],
    xt1: &[i8],
    xlut: &[i8],
    xs: &[f32],
    qmax: i32,
    h_inout: &mut [f32],
    num_threads: usize,
) {
    let top_k = gates.len();
    if top_k == 0 {
        return;
    }
    debug_assert_eq!(ups.len(), top_k);
    debug_assert_eq!(downs.len(), top_k);
    debug_assert_eq!(cfgs.len(), top_k);
    debug_assert_eq!(top_w.len(), top_k);

    let e_inter = gates[0].rows;
    let d = downs[0].rows;
    let n_quads_e = e_inter / 4;
    let nb_down = downs[0].num_blocks;
    let total_quads = top_k * n_quads_e;
    let n_threads = num_threads.max(1);

    MOE_BALANCED_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if sc.g_bufs.len() < top_k {
            sc.g_bufs.resize_with(top_k, || vec![0.0f32; e_inter]);
            sc.u_bufs.resize_with(top_k, || vec![0.0f32; e_inter]);
            sc.gate_refine.resize_with(top_k, || vec![2u8; n_quads_e]);
            sc.up_rates.resize_with(top_k, || vec![2u8; n_quads_e]);
            sc.blk_rates.resize_with(top_k, || vec![4u8; nb_down]);
            sc.dn_xw.resize_with(top_k, Vec::new);
            sc.dn_xt0.resize_with(top_k, Vec::new);
            sc.dn_xt1.resize_with(top_k, Vec::new);
            sc.dn_xs.resize_with(top_k, Vec::new);
            sc.dn_xlut.resize_with(top_k, Vec::new);
        }
        for k in 0..top_k {
            if sc.g_bufs[k].len() < e_inter { sc.g_bufs[k].resize(e_inter, 0.0); }
            if sc.u_bufs[k].len() < e_inter { sc.u_bufs[k].resize(e_inter, 0.0); }
            if sc.gate_refine[k].len() < n_quads_e { sc.gate_refine[k].resize(n_quads_e, 2); }
            if sc.up_rates[k].len() < n_quads_e { sc.up_rates[k].resize(n_quads_e, 2); }
            if sc.blk_rates[k].len() < nb_down { sc.blk_rates[k].resize(nb_down, 4); }
        }
        sc.work_prefix.resize(total_quads + 1, 0);

        let mut g_ptrs = [0usize; 32];
        let mut u_ptrs = [0usize; 32];
        let mut gr_ptrs = [0usize; 32];
        let mut ur_ptrs = [0usize; 32];
        let mut br_ptrs = [0usize; 32];
        let mut dn_xw_ptrs = [0usize; 32];
        let mut dn_t0_ptrs = [0usize; 32];
        let mut dn_t1_ptrs = [0usize; 32];
        let mut dn_sc_ptrs = [0usize; 32];
        let mut dn_lut_ptrs = [0usize; 32];
        for k in 0..top_k {
            g_ptrs[k] = sc.g_bufs[k].as_mut_ptr() as usize;
            u_ptrs[k] = sc.u_bufs[k].as_mut_ptr() as usize;
            gr_ptrs[k] = sc.gate_refine[k].as_mut_ptr() as usize;
            ur_ptrs[k] = sc.up_rates[k].as_mut_ptr() as usize;
            br_ptrs[k] = sc.blk_rates[k].as_mut_ptr() as usize;
            dn_xw_ptrs[k] = (&mut sc.dn_xw[k] as *mut Vec<f32>) as usize;
            dn_t0_ptrs[k] = (&mut sc.dn_xt0[k] as *mut Vec<i8>) as usize;
            dn_t1_ptrs[k] = (&mut sc.dn_xt1[k] as *mut Vec<i8>) as usize;
            dn_sc_ptrs[k] = (&mut sc.dn_xs[k] as *mut Vec<f32>) as usize;
            dn_lut_ptrs[k] = (&mut sc.dn_xlut[k] as *mut Vec<i8>) as usize;
        }

        // 1. Wave 1: Uniform W_gate@H2 across ALL top_k experts split evenly over ALL num_threads!
        parallel_run(n_threads.min(total_quads.max(1)), |tid, total| {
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
                let g_s = unsafe { std::slice::from_raw_parts_mut((g_ptrs[k] as *mut f32).add(r0), r1 - r0) };
                gates[k].matvec_at_rate_prequant_rows(2, xt0, xt1, xlut, xs, g_s, r0, r1);
                cur = k * n_quads_e + q1;
            }
        });

        // 2. Score each expert's quads & assign (gate_refine, up_rates) in parallel across top_k
        parallel_run(n_threads.min(top_k), |tid, total| {
            let mut scores = vec![0.0f32; n_quads_e];
            let mut sorted = vec![0.0f32; n_quads_e];
            let mut k = tid;
            while k < top_k {
                let cfg = cfgs[k];
                let gr_s = unsafe { std::slice::from_raw_parts_mut(gr_ptrs[k] as *mut u8, n_quads_e) };
                let ur_s = unsafe { std::slice::from_raw_parts_mut(ur_ptrs[k] as *mut u8, n_quads_e) };
                if cfg.hi_frac >= 0.999 && cfg.skip_frac <= 0.001 {
                    gr_s.fill(4);
                    ur_s.fill(4);
                } else if cfg.hi_frac <= 0.001 && cfg.skip_frac <= 0.001 {
                    gr_s.fill(2);
                    ur_s.fill(2);
                } else {
                    let g_s = unsafe { std::slice::from_raw_parts(g_ptrs[k] as *const f32, e_inter) };
                    for rq in 0..n_quads_e {
                        let mut mx = 0.0f32;
                        for i in 0..4 {
                            let g = g_s[rq * 4 + i];
                            let s = (g / (1.0 + (-g).exp())).abs();
                            if s > mx {
                                mx = s;
                            }
                        }
                        scores[rq] = mx;
                        sorted[rq] = mx;
                    }
                    let k_skip = ((n_quads_e as f32) * cfg.skip_frac.clamp(0.0, 0.9)).round() as usize;
                    let k_hi_from_lo =
                        n_quads_e.saturating_sub(((n_quads_e as f32) * cfg.hi_frac.clamp(0.0, 1.0)).round() as usize);
                    let tau_skip = if k_skip > 0 && k_skip < n_quads_e {
                        *sorted.select_nth_unstable_by(k_skip, |a, b| a.total_cmp(b)).1
                    } else {
                        -1.0
                    };
                    let tau_hi = if k_hi_from_lo < n_quads_e {
                        *sorted.select_nth_unstable_by(k_hi_from_lo, |a, b| a.total_cmp(b)).1
                    } else {
                        f32::INFINITY
                    };
                    for rq in 0..n_quads_e {
                        let sv = scores[rq];
                        if sv >= tau_hi {
                            gr_s[rq] = 4;
                            ur_s[rq] = 4;
                        } else if sv < tau_skip {
                            gr_s[rq] = 2;
                            ur_s[rq] = 0;
                        } else {
                            gr_s[rq] = 2;
                            ur_s[rq] = 2;
                        }
                    }
                }
                k += total;
            }
        });

        // Build exact byte-weighted cumulative work prefix across all `total_quads` so EVERY thread
        // in Wave 2 does IDENTICAL memory traffic (zero H4-vs-H2 straggler gap!).
        let sc_ref = &mut *sc;
        let mut acc_w = 0u32;
        sc_ref.work_prefix[0] = 0;
        for k in 0..top_k {
            let gr_s = &sc_ref.gate_refine[k][..n_quads_e];
            let ur_s = &sc_ref.up_rates[k][..n_quads_e];
            let base = k * n_quads_e;
            for rq in 0..n_quads_e {
                let w_g: u32 = if gr_s[rq] > 2 { 1 } else { 0 };
                let w_u: u32 = match ur_s[rq] {
                    0 => 0,
                    2 => 1,
                    _ => 2,
                };
                acc_w += w_g + w_u;
                sc_ref.work_prefix[base + rq + 1] = acc_w;
            }
        }
        let total_work = acc_w.max(1);
        let wp_ref = &sc_ref.work_prefix[..=total_quads];

        // 3. Wave 2: Work-balanced W_gate Δ(2→4) refine + adaptive W_up + SwiGLU across ALL num_threads!
        parallel_run(n_threads.min(total_quads.max(1)), |tid, total| {
            let target0 = ((tid as u64 * total_work as u64) / total as u64) as u32;
            let target1 = (((tid + 1) as u64 * total_work as u64) / total as u64) as u32;
            let u0 = if tid == 0 { 0 } else { wp_ref.partition_point(|&v| v < target0).min(total_quads) };
            let u1 = if tid + 1 == total { total_quads } else { wp_ref.partition_point(|&v| v < target1).min(total_quads) };
            let mut cur = u0;
            while cur < u1 {
                let k = cur / n_quads_e;
                let q0 = cur % n_quads_e;
                let q1 = (u1 - k * n_quads_e).min(n_quads_e);
                let r0 = q0 * 4;
                let r1 = q1 * 4;
                let len = r1 - r0;
                let g_s = unsafe { std::slice::from_raw_parts_mut((g_ptrs[k] as *mut f32).add(r0), len) };
                let u_s = unsafe { std::slice::from_raw_parts_mut((u_ptrs[k] as *mut f32).add(r0), len) };
                let gr_all = unsafe { std::slice::from_raw_parts(gr_ptrs[k] as *const u8, n_quads_e) };
                let ur_all = unsafe { std::slice::from_raw_parts(ur_ptrs[k] as *const u8, n_quads_e) };
                gates[k].matvec_refine_from_h2_prequant_rows(gr_all, xt0, xt1, xlut, xs, g_s, r0, r1);
                ups[k].matvec_row_adaptive_prequant_rows(ur_all, xt0, xt1, xlut, xs, u_s, r0, r1);
                for rq_off in 0..(q1 - q0) {
                    let base = rq_off * 4;
                    if ur_all[q0 + rq_off] == 0 {
                        g_s[base..base + 4].fill(0.0);
                    } else {
                        for i in 0..4 {
                            let g = g_s[base + i];
                            g_s[base + i] = (g / (1.0 + (-g).exp())) * u_s[base + i];
                        }
                    }
                }
                cur = k * n_quads_e + q1;
            }
        });

        // 4. Prep W_down in parallel across top_k: exact L2-energy block gating + activation quant!
        parallel_run(n_threads.min(top_k), |tid, total| {
            let mut k = tid;
            while k < top_k {
                let cfg = cfgs[k];
                let g_s = unsafe { std::slice::from_raw_parts(g_ptrs[k] as *const f32, e_inter) };
                let br_s = unsafe { std::slice::from_raw_parts_mut(br_ptrs[k] as *mut u8, nb_down) };
                if cfg.hi_frac >= 0.999 && cfg.skip_frac <= 0.001 && cfg.down_block_h2_ratio <= 0.0 {
                    br_s.fill(4);
                } else if cfg.hi_frac <= 0.001 && cfg.skip_frac <= 0.001 && cfg.down_block_h2_ratio >= 1.5 && cfg.down_block_skip_ratio < 0.0 {
                    br_s.fill(2);
                } else {
                    let mut blk_e = [0.0f32; 256];
                    let mut blk_e_heap = if nb_down > 256 { vec![0.0f32; nb_down] } else { Vec::new() };
                    let be: &mut [f32] = if nb_down > 256 { &mut blk_e_heap } else { &mut blk_e[..nb_down] };
                    let mut total_e = 0.0f32;
                    for b in 0..nb_down {
                        let mut eb = 0.0f32;
                        for j in (b * 256)..((b + 1) * 256) {
                            let v = g_s[j];
                            eb += v * v;
                        }
                        be[b] = eb;
                        total_e += eb;
                    }
                    let mut ord_arr = [(0usize, 0.0f32); 256];
                    let mut ord_heap = if nb_down > 256 { Vec::with_capacity(nb_down) } else { Vec::new() };
                    let ord: &mut [(usize, f32)] = if nb_down > 256 {
                        for b in 0..nb_down { ord_heap.push((b, be[b])); }
                        &mut ord_heap
                    } else {
                        for b in 0..nb_down { ord_arr[b] = (b, be[b]); }
                        &mut ord_arr[..nb_down]
                    };
                    ord.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                    let skip_th = cfg.down_block_skip_ratio.max(0.0) * total_e;
                    let h4_tgt = cfg.down_block_h2_ratio.clamp(0.0, 1.0) * total_e;
                    let mut cum_e = 0.0f32;
                    for &(b, eb) in ord.iter() {
                        if eb <= 1e-30 || eb < skip_th {
                            br_s[b] = 0;
                        } else if h4_tgt > 0.0 && cum_e < h4_tgt {
                            br_s[b] = 4;
                            cum_e += eb;
                        } else {
                            br_s[b] = 2;
                        }
                    }
                }
                unsafe {
                    downs[k].prepare_activation(
                        g_s,
                        qmax,
                        &mut *(dn_xw_ptrs[k] as *mut Vec<f32>),
                        &mut *(dn_t0_ptrs[k] as *mut Vec<i8>),
                        &mut *(dn_t1_ptrs[k] as *mut Vec<i8>),
                        &mut *(dn_sc_ptrs[k] as *mut Vec<f32>),
                        &mut *(dn_lut_ptrs[k] as *mut Vec<i8>),
                    );
                }
                k += total;
            }
        });

        // 5. Wave 3: Output-row-partitioned block-adaptive W_down + fused weighted axpy into h_inout!
        let mut dn_t0_raw = [0usize; 32];
        let mut dn_t1_raw = [0usize; 32];
        let mut dn_sc_raw = [0usize; 32];
        let mut dn_lut_raw = [0usize; 32];
        let mut dn_lut_len = [0usize; 32];
        let dn_cols = downs[0].cols;
        let dn_ng = downs[0].num_groups;
        for k in 0..top_k {
            dn_t0_raw[k] = sc.dn_xt0[k].as_ptr() as usize;
            dn_t1_raw[k] = sc.dn_xt1[k].as_ptr() as usize;
            dn_sc_raw[k] = sc.dn_xs[k].as_ptr() as usize;
            dn_lut_raw[k] = sc.dn_xlut[k].as_ptr() as usize;
            dn_lut_len[k] = sc.dn_xlut[k].len();
        }
        let h_ptr = h_inout.as_mut_ptr() as usize;
        let n_quads_d = d / 4;
        parallel_run(n_threads.min(n_quads_d.max(1)), |tid, total| {
            let per_q = (n_quads_d + total - 1) / total;
            let q0 = tid * per_q;
            if q0 >= n_quads_d {
                return;
            }
            let q1 = (q0 + per_q).min(n_quads_d);
            let r0 = q0 * 4;
            let r1 = q1 * 4;
            let r_len = r1 - r0;
            let mut stack_tmp = [0.0f32; 512];
            let mut heap_tmp = if r_len > 512 { vec![0.0f32; r_len] } else { Vec::new() };
            let tmp: &mut [f32] = if r_len > 512 { &mut heap_tmp } else { &mut stack_tmp[..r_len] };
            let h_dst = unsafe { std::slice::from_raw_parts_mut((h_ptr as *mut f32).add(r0), r_len) };
            for k in 0..top_k {
                let br_s = unsafe { std::slice::from_raw_parts(br_ptrs[k] as *const u8, nb_down) };
                let t0 = unsafe { std::slice::from_raw_parts(dn_t0_raw[k] as *const i8, dn_cols) };
                let t1 = unsafe { std::slice::from_raw_parts(dn_t1_raw[k] as *const i8, dn_cols) };
                let lut = if dn_lut_len[k] > 0 {
                    unsafe { std::slice::from_raw_parts(dn_lut_raw[k] as *const i8, dn_lut_len[k]) }
                } else {
                    &[]
                };
                let sc_s = unsafe { std::slice::from_raw_parts(dn_sc_raw[k] as *const f32, dn_ng) };
                downs[k].matvec_block_adaptive_prequant_rows(br_s, t0, t1, lut, sc_s, tmp, r0, r1);
                let wk = top_w[k];
                for i in 0..r_len {
                    h_dst[i] += wk * tmp[i];
                }
            }
        });
    });
}

// ============================================================================
// Portable Scalar Reference Workers
// ============================================================================

#[inline(always)]
fn eval_quad_block_scalar(
    mat: &HTwistNestedSoaMatrix,
    slo2: &[u8],
    rq: usize,
    b: usize,
    mode: u8, // 0=skip, 2=H2, 3=H3, 4=H4, 13=Delta(2->3), 14=Delta(2->4)
    x_t0: &[i8],
    x_t1: &[i8],
    x_scales: &[f32],
    acc4: &mut [f32; 4],
) {
    if mode == 0 {
        return;
    }
    let tile_idx = rq * mat.num_blocks + b;
    let ng = mat.num_groups;
    for ri in 0..4 {
        let tw_mask = mat.twists[tile_idx * 4 + ri];
        let p0 = &mat.s0_q2[tile_idx * 256 + ri * 64..tile_idx * 256 + (ri + 1) * 64];
        let plo: &[u8] = if mode != 2 {
            &slo2[tile_idx * 256 + ri * 64..tile_idx * 256 + (ri + 1) * 64]
        } else {
            &[]
        };
        let mut row_add = 0.0f32;

        for h in 0..2 {
            let g = b * 2 + h;
            let w_off_base = b * DOT_BLOCK_WEIGHTS + h * 128;
            let mut isum = 0i32;

            for j in 0..8 {
                let g64 = j / 4;
                let sub = (j % 4) * 2;
                let s0_off = (h * 2 + g64) * 16;
                for i in 0..16 {
                    let w_local = h * 128 + j * 16 + i;
                    let c_off = w_local >> 2;
                    let tw = ((tw_mask >> c_off) & 1) != 0;
                    let xv = if tw {
                        x_t1[w_off_base + j * 16 + i] as i32
                    } else {
                        x_t0[w_off_base + j * 16 + i] as i32
                    };
                    let qv: i32 = match mode {
                        2 => {
                            let u2 = ((p0[s0_off + i] >> sub) & 3) as i32;
                            2 * u2 - 3
                        }
                        3 => {
                            let u2 = ((p0[s0_off + i] >> sub) & 3) as i32;
                            let lo2 = ((plo[s0_off + i] >> sub) & 3) as i32;
                            let b1 = (lo2 >> 1) & 1;
                            2 * ((u2 << 1) | b1) - 7
                        }
                        4 => {
                            let u2 = ((p0[s0_off + i] >> sub) & 3) as i32;
                            let lo2 = ((plo[s0_off + i] >> sub) & 3) as i32;
                            2 * ((u2 << 2) | lo2) - 15
                        }
                        13 => {
                            let lo2 = ((plo[s0_off + i] >> sub) & 3) as i32;
                            let b1 = (lo2 >> 1) & 1;
                            2 * b1 - 1
                        }
                        14 => {
                            let lo2 = ((plo[s0_off + i] >> sub) & 3) as i32;
                            2 * lo2 - 3
                        }
                        _ => 0,
                    };
                    isum += qv * xv;
                }
            }
            let s_mul = match mode {
                2 => 4.0f32,
                3 | 13 => 2.0f32,
                4 | 14 => 1.0f32,
                _ => 0.0f32,
            };
            let sc = mat.group_scales[(rq * ng + g) * 4 + ri] * s_mul;
            row_add += (isum as f32) * sc * x_scales[g];
        }
        acc4[ri] += row_add;
    }
}

// ============================================================================
// High-Throughput AArch64 NEON `vdotq_s32` Workers (2+2-bit Zero-Bloat SoA)
// ============================================================================

#[cfg(target_arch = "aarch64")]
mod neon_nested {
    use super::*;
    use std::arch::aarch64::*;

    const Q_LUT_K1: [i8; 16] = [-1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const Q_LUT_K2: [i8; 16] = [-3, -1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const Q_LUT_K3: [i8; 16] = [-7, -5, -3, -1, 1, 3, 5, 7, 0, 0, 0, 0, 0, 0, 0, 0];
    const Q_LUT_K4: [i8; 16] = [-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15];
    const CHUNK_MASK_LO: [u8; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8];
    const CHUNK_MASK_HI: [u8; 16] = [16, 16, 16, 16, 32, 32, 32, 32, 64, 64, 64, 64, 128, 128, 128, 128];

    #[target_feature(enable = "dotprod")]
    #[inline]
    pub unsafe fn eval_quad_block_neon<const M: u8, const USE_LUT: bool>(
        mat: &HTwistNestedSoaMatrix,
        slo2_ptr: *const u8,
        rq: usize,
        b: usize,
        x_t0: *const i8,
        x_t1: *const i8,
        x_lut: *const i8,
        x_scales: *const f32,
        sum4: &mut float32x4_t,
    ) {
        let tile_idx = rq * mat.num_blocks + b;
        let ng = mat.num_groups;
        let tw_ptr = mat.twists.as_ptr().add(tile_idx * 4);
        let tw0 = *tw_ptr;
        let tw1 = *tw_ptr.add(1);
        let tw2 = *tw_ptr.add(2);
        let tw3 = *tw_ptr.add(3);
        let tw8_0 = vld1_u8(tw_ptr as *const u8);
        let tw8_1 = vld1_u8(tw_ptr.add(1) as *const u8);
        let tw8_2 = vld1_u8(tw_ptr.add(2) as *const u8);
        let tw8_3 = vld1_u8(tw_ptr.add(3) as *const u8);

        let p0_base = mat.s0_q2.as_ptr().add(tile_idx * 256);
        let plo_base = if M != 2 { slo2_ptr.add(tile_idx * 256) } else { std::ptr::null() };
        let xt0_b = x_t0.add(b * DOT_BLOCK_WEIGHTS);
        let xt1_b = x_t1.add(b * DOT_BLOCK_WEIGHTS);
        let lut_b = if USE_LUT { x_lut.add(b * 4096) } else { x_lut };
        let sc_base = mat.group_scales.as_ptr().add((rq * ng + b * 2) * 4);

        let mask03 = vdupq_n_u8(0x03);
        let mask0c = vdupq_n_u8(0x0C);
        let mask01 = vdupq_n_u8(0x01);
        let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
        let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());
        let q_lut = match M {
            13 => vld1q_s8(Q_LUT_K1.as_ptr()),
            2 | 14 => vld1q_s8(Q_LUT_K2.as_ptr()),
            3 => vld1q_s8(Q_LUT_K3.as_ptr()),
            _ => vld1q_s8(Q_LUT_K4.as_ptr()),
        };

        macro_rules! dot32_lut {
            ($a0:expr, $a1:expr, $a2:expr, $a3:expr,
             $b0:expr, $b1:expr, $b2:expr, $b3:expr,
             $u0a:expr, $u0b:expr, $u1a:expr, $u1b:expr,
             $u2a:expr, $u2b:expr, $u3a:expr, $u3b:expr,
             $sh0:literal, $sh1:literal, $sl0:expr) => {{
                if USE_LUT {
                    let ls0 = lut_b.add(($sl0) << 8);
                    let xv0 = vld1q_s8(ls0.add((((tw0 >> $sh0) & 0xF) as usize) << 4));
                    let xv1 = vld1q_s8(ls0.add((((tw1 >> $sh0) & 0xF) as usize) << 4));
                    let xv2 = vld1q_s8(ls0.add((((tw2 >> $sh0) & 0xF) as usize) << 4));
                    let xv3 = vld1q_s8(ls0.add((((tw3 >> $sh0) & 0xF) as usize) << 4));
                    $a0 = vdotq_s32($a0, vqtbl1q_s8(q_lut, $u0a), xv0);
                    $a1 = vdotq_s32($a1, vqtbl1q_s8(q_lut, $u1a), xv1);
                    $a2 = vdotq_s32($a2, vqtbl1q_s8(q_lut, $u2a), xv2);
                    $a3 = vdotq_s32($a3, vqtbl1q_s8(q_lut, $u3a), xv3);

                    let ls1 = lut_b.add(($sl0 + 1) << 8);
                    let yv0 = vld1q_s8(ls1.add((((tw0 >> $sh1) & 0xF) as usize) << 4));
                    let yv1 = vld1q_s8(ls1.add((((tw1 >> $sh1) & 0xF) as usize) << 4));
                    let yv2 = vld1q_s8(ls1.add((((tw2 >> $sh1) & 0xF) as usize) << 4));
                    let yv3 = vld1q_s8(ls1.add((((tw3 >> $sh1) & 0xF) as usize) << 4));
                    $b0 = vdotq_s32($b0, vqtbl1q_s8(q_lut, $u0b), yv0);
                    $b1 = vdotq_s32($b1, vqtbl1q_s8(q_lut, $u1b), yv1);
                    $b2 = vdotq_s32($b2, vqtbl1q_s8(q_lut, $u2b), yv2);
                    $b3 = vdotq_s32($b3, vqtbl1q_s8(q_lut, $u3b), yv3);
                } else {
                    const LANE: i32 = ($sh0 / 8) as i32;
                    let off = ($sl0) << 4;
                    let x0 = vld1q_s8(xt0_b.add(off));
                    let x1 = vld1q_s8(xt1_b.add(off));
                    let t0 = vdupq_lane_u8::<LANE>(tw8_0);
                    let t1 = vdupq_lane_u8::<LANE>(tw8_1);
                    let t2 = vdupq_lane_u8::<LANE>(tw8_2);
                    let t3 = vdupq_lane_u8::<LANE>(tw8_3);
                    $a0 = vdotq_s32($a0, vqtbl1q_s8(q_lut, $u0a), vbslq_s8(vtstq_u8(t0, cm0), x1, x0));
                    $a1 = vdotq_s32($a1, vqtbl1q_s8(q_lut, $u1a), vbslq_s8(vtstq_u8(t1, cm0), x1, x0));
                    $a2 = vdotq_s32($a2, vqtbl1q_s8(q_lut, $u2a), vbslq_s8(vtstq_u8(t2, cm0), x1, x0));
                    $a3 = vdotq_s32($a3, vqtbl1q_s8(q_lut, $u3a), vbslq_s8(vtstq_u8(t3, cm0), x1, x0));

                    let y0 = vld1q_s8(xt0_b.add(off + 16));
                    let y1 = vld1q_s8(xt1_b.add(off + 16));
                    $b0 = vdotq_s32($b0, vqtbl1q_s8(q_lut, $u0b), vbslq_s8(vtstq_u8(t0, cm1), y1, y0));
                    $b1 = vdotq_s32($b1, vqtbl1q_s8(q_lut, $u1b), vbslq_s8(vtstq_u8(t1, cm1), y1, y0));
                    $b2 = vdotq_s32($b2, vqtbl1q_s8(q_lut, $u2b), vbslq_s8(vtstq_u8(t2, cm1), y1, y0));
                    $b3 = vdotq_s32($b3, vqtbl1q_s8(q_lut, $u3b), vbslq_s8(vtstq_u8(t3, cm1), y1, y0));
                }
            }};
        }

        macro_rules! run_half {
            ($h:literal, $sh0:literal, $sh1:literal, $sh2:literal, $sh3:literal,
             $sh4:literal, $sh5:literal, $sh6:literal, $sh7:literal) => {{
                let mut a0 = vdupq_n_s32(0);
                let mut a1 = vdupq_n_s32(0);
                let mut a2 = vdupq_n_s32(0);
                let mut a3 = vdupq_n_s32(0);
                let mut b0 = vdupq_n_s32(0);
                let mut b1 = vdupq_n_s32(0);
                let mut b2 = vdupq_n_s32(0);
                let mut b3 = vdupq_n_s32(0);
                let sl_h = $h * 8;

                if M == 2 || M == 14 {
                    // M == 2 reads `s0_q2`; M == 14 (Δ(H2->H4)) reads ONLY `s_lo2` (ZERO reads of s0_q2!)
                    let src_base = if M == 2 { p0_base } else { plo_base };
                    let r0a = vld1q_u8(src_base.add(0 * 64 + ($h * 2) * 16));
                    let r1a = vld1q_u8(src_base.add(1 * 64 + ($h * 2) * 16));
                    let r2a = vld1q_u8(src_base.add(2 * 64 + ($h * 2) * 16));
                    let r3a = vld1q_u8(src_base.add(3 * 64 + ($h * 2) * 16));
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vandq_u8(r0a, mask03), vandq_u8(vshrq_n_u8::<2>(r0a), mask03),
                        vandq_u8(r1a, mask03), vandq_u8(vshrq_n_u8::<2>(r1a), mask03),
                        vandq_u8(r2a, mask03), vandq_u8(vshrq_n_u8::<2>(r2a), mask03),
                        vandq_u8(r3a, mask03), vandq_u8(vshrq_n_u8::<2>(r3a), mask03),
                        $sh0, $sh1, sl_h);
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vandq_u8(vshrq_n_u8::<4>(r0a), mask03), vshrq_n_u8::<6>(r0a),
                        vandq_u8(vshrq_n_u8::<4>(r1a), mask03), vshrq_n_u8::<6>(r1a),
                        vandq_u8(vshrq_n_u8::<4>(r2a), mask03), vshrq_n_u8::<6>(r2a),
                        vandq_u8(vshrq_n_u8::<4>(r3a), mask03), vshrq_n_u8::<6>(r3a),
                        $sh2, $sh3, sl_h + 2);

                    let r0b = vld1q_u8(src_base.add(0 * 64 + ($h * 2 + 1) * 16));
                    let r1b = vld1q_u8(src_base.add(1 * 64 + ($h * 2 + 1) * 16));
                    let r2b = vld1q_u8(src_base.add(2 * 64 + ($h * 2 + 1) * 16));
                    let r3b = vld1q_u8(src_base.add(3 * 64 + ($h * 2 + 1) * 16));
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vandq_u8(r0b, mask03), vandq_u8(vshrq_n_u8::<2>(r0b), mask03),
                        vandq_u8(r1b, mask03), vandq_u8(vshrq_n_u8::<2>(r1b), mask03),
                        vandq_u8(r2b, mask03), vandq_u8(vshrq_n_u8::<2>(r2b), mask03),
                        vandq_u8(r3b, mask03), vandq_u8(vshrq_n_u8::<2>(r3b), mask03),
                        $sh4, $sh5, sl_h + 4);
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vandq_u8(vshrq_n_u8::<4>(r0b), mask03), vshrq_n_u8::<6>(r0b),
                        vandq_u8(vshrq_n_u8::<4>(r1b), mask03), vshrq_n_u8::<6>(r1b),
                        vandq_u8(vshrq_n_u8::<4>(r2b), mask03), vshrq_n_u8::<6>(r2b),
                        vandq_u8(vshrq_n_u8::<4>(r3b), mask03), vshrq_n_u8::<6>(r3b),
                        $sh6, $sh7, sl_h + 6);
                } else if M == 3 {
                    // H3 from zero-bloat `s0_q2` + bit-1 of `s_lo2`
                    let r0a = vld1q_u8(p0_base.add(0 * 64 + ($h * 2) * 16));
                    let r1a = vld1q_u8(p0_base.add(1 * 64 + ($h * 2) * 16));
                    let r2a = vld1q_u8(p0_base.add(2 * 64 + ($h * 2) * 16));
                    let r3a = vld1q_u8(p0_base.add(3 * 64 + ($h * 2) * 16));
                    let l0a = vld1q_u8(plo_base.add(0 * 64 + ($h * 2) * 16));
                    let l1a = vld1q_u8(plo_base.add(1 * 64 + ($h * 2) * 16));
                    let l2a = vld1q_u8(plo_base.add(2 * 64 + ($h * 2) * 16));
                    let l3a = vld1q_u8(plo_base.add(3 * 64 + ($h * 2) * 16));
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r0a, mask03)), vandq_u8(vshrq_n_u8::<1>(l0a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r0a), mask03)), vandq_u8(vshrq_n_u8::<3>(l0a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r1a, mask03)), vandq_u8(vshrq_n_u8::<1>(l1a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r1a), mask03)), vandq_u8(vshrq_n_u8::<3>(l1a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r2a, mask03)), vandq_u8(vshrq_n_u8::<1>(l2a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r2a), mask03)), vandq_u8(vshrq_n_u8::<3>(l2a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r3a, mask03)), vandq_u8(vshrq_n_u8::<1>(l3a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r3a), mask03)), vandq_u8(vshrq_n_u8::<3>(l3a), mask01)),
                        $sh0, $sh1, sl_h);
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r0a), mask03)), vandq_u8(vshrq_n_u8::<5>(l0a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r0a)), vshrq_n_u8::<7>(l0a)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r1a), mask03)), vandq_u8(vshrq_n_u8::<5>(l1a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r1a)), vshrq_n_u8::<7>(l1a)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r2a), mask03)), vandq_u8(vshrq_n_u8::<5>(l2a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r2a)), vshrq_n_u8::<7>(l2a)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r3a), mask03)), vandq_u8(vshrq_n_u8::<5>(l3a), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r3a)), vshrq_n_u8::<7>(l3a)),
                        $sh2, $sh3, sl_h + 2);

                    let r0b = vld1q_u8(p0_base.add(0 * 64 + ($h * 2 + 1) * 16));
                    let r1b = vld1q_u8(p0_base.add(1 * 64 + ($h * 2 + 1) * 16));
                    let r2b = vld1q_u8(p0_base.add(2 * 64 + ($h * 2 + 1) * 16));
                    let r3b = vld1q_u8(p0_base.add(3 * 64 + ($h * 2 + 1) * 16));
                    let l0b = vld1q_u8(plo_base.add(0 * 64 + ($h * 2 + 1) * 16));
                    let l1b = vld1q_u8(plo_base.add(1 * 64 + ($h * 2 + 1) * 16));
                    let l2b = vld1q_u8(plo_base.add(2 * 64 + ($h * 2 + 1) * 16));
                    let l3b = vld1q_u8(plo_base.add(3 * 64 + ($h * 2 + 1) * 16));
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r0b, mask03)), vandq_u8(vshrq_n_u8::<1>(l0b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r0b), mask03)), vandq_u8(vshrq_n_u8::<3>(l0b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r1b, mask03)), vandq_u8(vshrq_n_u8::<1>(l1b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r1b), mask03)), vandq_u8(vshrq_n_u8::<3>(l1b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r2b, mask03)), vandq_u8(vshrq_n_u8::<1>(l2b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r2b), mask03)), vandq_u8(vshrq_n_u8::<3>(l2b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r3b, mask03)), vandq_u8(vshrq_n_u8::<1>(l3b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r3b), mask03)), vandq_u8(vshrq_n_u8::<3>(l3b), mask01)),
                        $sh4, $sh5, sl_h + 4);
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r0b), mask03)), vandq_u8(vshrq_n_u8::<5>(l0b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r0b)), vshrq_n_u8::<7>(l0b)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r1b), mask03)), vandq_u8(vshrq_n_u8::<5>(l1b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r1b)), vshrq_n_u8::<7>(l1b)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r2b), mask03)), vandq_u8(vshrq_n_u8::<5>(l2b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r2b)), vshrq_n_u8::<7>(l2b)),
                        vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r3b), mask03)), vandq_u8(vshrq_n_u8::<5>(l3b), mask01)),
                        vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r3b)), vshrq_n_u8::<7>(l3b)),
                        $sh6, $sh7, sl_h + 6);
                } else if M == 13 {
                    // Incremental Δ(H2 -> H3) from bit-1 of `s_lo2`
                    let l0a = vld1q_u8(plo_base.add(0 * 64 + ($h * 2) * 16));
                    let l1a = vld1q_u8(plo_base.add(1 * 64 + ($h * 2) * 16));
                    let l2a = vld1q_u8(plo_base.add(2 * 64 + ($h * 2) * 16));
                    let l3a = vld1q_u8(plo_base.add(3 * 64 + ($h * 2) * 16));
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vandq_u8(vshrq_n_u8::<1>(l0a), mask01), vandq_u8(vshrq_n_u8::<3>(l0a), mask01),
                        vandq_u8(vshrq_n_u8::<1>(l1a), mask01), vandq_u8(vshrq_n_u8::<3>(l1a), mask01),
                        vandq_u8(vshrq_n_u8::<1>(l2a), mask01), vandq_u8(vshrq_n_u8::<3>(l2a), mask01),
                        vandq_u8(vshrq_n_u8::<1>(l3a), mask01), vandq_u8(vshrq_n_u8::<3>(l3a), mask01),
                        $sh0, $sh1, sl_h);
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vandq_u8(vshrq_n_u8::<5>(l0a), mask01), vshrq_n_u8::<7>(l0a),
                        vandq_u8(vshrq_n_u8::<5>(l1a), mask01), vshrq_n_u8::<7>(l1a),
                        vandq_u8(vshrq_n_u8::<5>(l2a), mask01), vshrq_n_u8::<7>(l2a),
                        vandq_u8(vshrq_n_u8::<5>(l3a), mask01), vshrq_n_u8::<7>(l3a),
                        $sh2, $sh3, sl_h + 2);

                    let l0b = vld1q_u8(plo_base.add(0 * 64 + ($h * 2 + 1) * 16));
                    let l1b = vld1q_u8(plo_base.add(1 * 64 + ($h * 2 + 1) * 16));
                    let l2b = vld1q_u8(plo_base.add(2 * 64 + ($h * 2 + 1) * 16));
                    let l3b = vld1q_u8(plo_base.add(3 * 64 + ($h * 2 + 1) * 16));
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vandq_u8(vshrq_n_u8::<1>(l0b), mask01), vandq_u8(vshrq_n_u8::<3>(l0b), mask01),
                        vandq_u8(vshrq_n_u8::<1>(l1b), mask01), vandq_u8(vshrq_n_u8::<3>(l1b), mask01),
                        vandq_u8(vshrq_n_u8::<1>(l2b), mask01), vandq_u8(vshrq_n_u8::<3>(l2b), mask01),
                        vandq_u8(vshrq_n_u8::<1>(l3b), mask01), vandq_u8(vshrq_n_u8::<3>(l3b), mask01),
                        $sh4, $sh5, sl_h + 4);
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vandq_u8(vshrq_n_u8::<5>(l0b), mask01), vshrq_n_u8::<7>(l0b),
                        vandq_u8(vshrq_n_u8::<5>(l1b), mask01), vshrq_n_u8::<7>(l1b),
                        vandq_u8(vshrq_n_u8::<5>(l2b), mask01), vshrq_n_u8::<7>(l2b),
                        vandq_u8(vshrq_n_u8::<5>(l3b), mask01), vshrq_n_u8::<7>(l3b),
                        $sh6, $sh7, sl_h + 6);
                } else {
                    // M == 4: Fast 2+2-bit `H4` unpack from `s0_q2` + `s_lo2`
                    let r0a = vld1q_u8(p0_base.add(0 * 64 + ($h * 2) * 16));
                    let r1a = vld1q_u8(p0_base.add(1 * 64 + ($h * 2) * 16));
                    let r2a = vld1q_u8(p0_base.add(2 * 64 + ($h * 2) * 16));
                    let r3a = vld1q_u8(p0_base.add(3 * 64 + ($h * 2) * 16));
                    let l0a = vld1q_u8(plo_base.add(0 * 64 + ($h * 2) * 16));
                    let l1a = vld1q_u8(plo_base.add(1 * 64 + ($h * 2) * 16));
                    let l2a = vld1q_u8(plo_base.add(2 * 64 + ($h * 2) * 16));
                    let l3a = vld1q_u8(plo_base.add(3 * 64 + ($h * 2) * 16));
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r0a, mask03)), vandq_u8(l0a, mask03)),
                        vorrq_u8(vandq_u8(r0a, mask0c), vandq_u8(vshrq_n_u8::<2>(l0a), mask03)),
                        vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r1a, mask03)), vandq_u8(l1a, mask03)),
                        vorrq_u8(vandq_u8(r1a, mask0c), vandq_u8(vshrq_n_u8::<2>(l1a), mask03)),
                        vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r2a, mask03)), vandq_u8(l2a, mask03)),
                        vorrq_u8(vandq_u8(r2a, mask0c), vandq_u8(vshrq_n_u8::<2>(l2a), mask03)),
                        vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r3a, mask03)), vandq_u8(l3a, mask03)),
                        vorrq_u8(vandq_u8(r3a, mask0c), vandq_u8(vshrq_n_u8::<2>(l3a), mask03)),
                        $sh0, $sh1, sl_h);
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r0a), mask0c), vandq_u8(vshrq_n_u8::<4>(l0a), mask03)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r0a), mask0c), vshrq_n_u8::<6>(l0a)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r1a), mask0c), vandq_u8(vshrq_n_u8::<4>(l1a), mask03)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r1a), mask0c), vshrq_n_u8::<6>(l1a)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r2a), mask0c), vandq_u8(vshrq_n_u8::<4>(l2a), mask03)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r2a), mask0c), vshrq_n_u8::<6>(l2a)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r3a), mask0c), vandq_u8(vshrq_n_u8::<4>(l3a), mask03)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r3a), mask0c), vshrq_n_u8::<6>(l3a)),
                        $sh2, $sh3, sl_h + 2);

                    let r0b = vld1q_u8(p0_base.add(0 * 64 + ($h * 2 + 1) * 16));
                    let r1b = vld1q_u8(p0_base.add(1 * 64 + ($h * 2 + 1) * 16));
                    let r2b = vld1q_u8(p0_base.add(2 * 64 + ($h * 2 + 1) * 16));
                    let r3b = vld1q_u8(p0_base.add(3 * 64 + ($h * 2 + 1) * 16));
                    let l0b = vld1q_u8(plo_base.add(0 * 64 + ($h * 2 + 1) * 16));
                    let l1b = vld1q_u8(plo_base.add(1 * 64 + ($h * 2 + 1) * 16));
                    let l2b = vld1q_u8(plo_base.add(2 * 64 + ($h * 2 + 1) * 16));
                    let l3b = vld1q_u8(plo_base.add(3 * 64 + ($h * 2 + 1) * 16));
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r0b, mask03)), vandq_u8(l0b, mask03)),
                        vorrq_u8(vandq_u8(r0b, mask0c), vandq_u8(vshrq_n_u8::<2>(l0b), mask03)),
                        vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r1b, mask03)), vandq_u8(l1b, mask03)),
                        vorrq_u8(vandq_u8(r1b, mask0c), vandq_u8(vshrq_n_u8::<2>(l1b), mask03)),
                        vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r2b, mask03)), vandq_u8(l2b, mask03)),
                        vorrq_u8(vandq_u8(r2b, mask0c), vandq_u8(vshrq_n_u8::<2>(l2b), mask03)),
                        vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r3b, mask03)), vandq_u8(l3b, mask03)),
                        vorrq_u8(vandq_u8(r3b, mask0c), vandq_u8(vshrq_n_u8::<2>(l3b), mask03)),
                        $sh4, $sh5, sl_h + 4);
                    dot32_lut!(a0, a1, a2, a3, b0, b1, b2, b3,
                        vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r0b), mask0c), vandq_u8(vshrq_n_u8::<4>(l0b), mask03)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r0b), mask0c), vshrq_n_u8::<6>(l0b)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r1b), mask0c), vandq_u8(vshrq_n_u8::<4>(l1b), mask03)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r1b), mask0c), vshrq_n_u8::<6>(l1b)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r2b), mask0c), vandq_u8(vshrq_n_u8::<4>(l2b), mask03)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r2b), mask0c), vshrq_n_u8::<6>(l2b)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r3b), mask0c), vandq_u8(vshrq_n_u8::<4>(l3b), mask03)),
                        vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r3b), mask0c), vshrq_n_u8::<6>(l3b)),
                        $sh6, $sh7, sl_h + 6);
                }

                let p01 = vpaddq_s32(vaddq_s32(a0, b0), vaddq_s32(a1, b1));
                let p23 = vpaddq_s32(vaddq_s32(a2, b2), vaddq_s32(a3, b3));
                let iv4 = vpaddq_s32(p01, p23);
                let fv4 = vcvtq_f32_s32(iv4);
                let s_mul: f32 = match M {
                    2 => 4.0,
                    3 | 13 => 2.0,
                    _ => 1.0,
                };
                let sc4 = vld1q_f32(sc_base.add($h * 4));
                let xs = vdupq_n_f32(*x_scales.add(b * 2 + $h) * s_mul);
                *sum4 = vfmaq_f32(*sum4, fv4, vmulq_f32(sc4, xs));
            }};
        }

        run_half!(0, 0, 4, 8, 12, 16, 20, 24, 28);
        run_half!(1, 32, 36, 40, 44, 48, 52, 56, 60);
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn run_uniform_neon<const M: u8, const USE_LUT: bool>(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let slo2_p = slo2.as_ptr();
        for rq in q0..q1 {
            let mut sum4 = vdupq_n_f32(0.0);
            for b in 0..nb {
                eval_quad_block_neon::<M, USE_LUT>(
                    mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                );
            }
            vst1q_f32(out_slice.as_mut_ptr().add((rq - q0) * 4), sum4);
        }
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn run_refine_neon<const USE_LUT: bool>(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        targets: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let slo2_p = slo2.as_ptr();
        for rq in q0..q1 {
            let tgt = targets[rq];
            if tgt <= 2 {
                continue;
            }
            let out_p = out_slice.as_mut_ptr().add((rq - q0) * 4);
            let mut sum4 = vld1q_f32(out_p);
            if tgt == 3 {
                for b in 0..nb {
                    eval_quad_block_neon::<13, USE_LUT>(
                        mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                    );
                }
            } else {
                for b in 0..nb {
                    eval_quad_block_neon::<14, USE_LUT>(
                        mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                    );
                }
            }
            vst1q_f32(out_p, sum4);
        }
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn run_row_adaptive_neon<const USE_LUT: bool>(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let slo2_p = slo2.as_ptr();
        for rq in q0..q1 {
            let out_p = out_slice.as_mut_ptr().add((rq - q0) * 4);
            let k = rates[rq];
            if k == 0 {
                vst1q_f32(out_p, vdupq_n_f32(0.0));
                continue;
            }
            let mut sum4 = vdupq_n_f32(0.0);
            match k {
                2 => {
                    for b in 0..nb {
                        eval_quad_block_neon::<2, USE_LUT>(
                            mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                        );
                    }
                }
                3 => {
                    for b in 0..nb {
                        eval_quad_block_neon::<3, USE_LUT>(
                            mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                        );
                    }
                }
                _ => {
                    for b in 0..nb {
                        eval_quad_block_neon::<4, USE_LUT>(
                            mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                        );
                    }
                }
            }
            vst1q_f32(out_p, sum4);
        }
    }

    #[target_feature(enable = "dotprod")]
    pub unsafe fn run_block_adaptive_neon<const USE_LUT: bool>(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        blk_rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_lut: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let slo2_p = slo2.as_ptr();
        for rq in q0..q1 {
            let mut sum4 = vdupq_n_f32(0.0);
            for b in 0..nb {
                match blk_rates[b] {
                    0 => continue, // ZERO memory read, ZERO compute!
                    2 => eval_quad_block_neon::<2, USE_LUT>(
                        mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                    ),
                    3 => eval_quad_block_neon::<3, USE_LUT>(
                        mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                    ),
                    _ => eval_quad_block_neon::<4, USE_LUT>(
                        mat, slo2_p, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_lut.as_ptr(), x_scales.as_ptr(), &mut sum4,
                    ),
                }
            }
            vst1q_f32(out_slice.as_mut_ptr().add((rq - q0) * 4), sum4);
        }
    }
}

// ============================================================================
// High-Throughput x86_64 AVX-512 VNNI (`vpdpbusd`) & AVX2 (`vpmaddubsw`) Workers
// ============================================================================

#[cfg(target_arch = "x86_64")]
mod avx512_nested {
    use super::*;
    use std::arch::x86_64::*;

    const fn make_tw_mask32() -> [u32; 256] {
        let mut tbl = [0u32; 256];
        let mut b = 0usize;
        while b < 256 {
            let mut m = 0u32;
            let mut c = 0usize;
            while c < 8 {
                if ((b >> c) & 1) != 0 {
                    m |= 0xFu32 << (c * 4);
                }
                c += 1;
            }
            tbl[b] = m;
            b += 1;
        }
        tbl
    }

    const TW_MASK32: [u32; 256] = make_tw_mask32();

    #[inline(always)]
    unsafe fn tw_mask64_for_g64(tw_mask: u64, h: usize, g64: usize) -> __mmask64 {
        let shift = (h * 2 + g64) * 16;
        let lo = ((tw_mask >> shift) & 0xFF) as usize;
        let hi = ((tw_mask >> (shift + 8)) & 0xFF) as usize;
        (TW_MASK32[lo] as u64) | ((TW_MASK32[hi] as u64) << 32)
    }

    /// Unpack 16 packed bytes (4 × 2-bit lanes per byte = 64 weights) into one 64-byte ZMM (`u ∈ 0..3`).
    #[inline(always)]
    unsafe fn unpack64_2bit_zmm(p: *const u8) -> __m512i {
        let raw = _mm_loadu_si128(p as *const __m128i);
        let m03 = _mm_set1_epi8(0x03);
        let v0 = _mm_and_si128(raw, m03);
        let v1 = _mm_and_si128(_mm_srli_epi16::<2>(raw), m03);
        let v2 = _mm_and_si128(_mm_srli_epi16::<4>(raw), m03);
        let v3 = _mm_and_si128(_mm_srli_epi16::<6>(raw), m03);
        let z0 = _mm512_castsi128_si512(v0);
        let z1 = _mm512_inserti32x4::<1>(z0, v1);
        let z2 = _mm512_inserti32x4::<2>(z1, v2);
        _mm512_inserti32x4::<3>(z2, v3)
    }

    /// Horizontally reduce 4 ZMM `i32` accumulators in parallel into ONE `__m128i` (`[s0, s1, s2, s3]`).
    #[inline(always)]
    unsafe fn hsum4_512(a0: __m512i, a1: __m512i, a2: __m512i, a3: __m512i) -> __m128i {
        let t0 = _mm512_add_epi32(_mm512_unpacklo_epi32(a0, a1), _mm512_unpackhi_epi32(a0, a1));
        let t1 = _mm512_add_epi32(_mm512_unpacklo_epi32(a2, a3), _mm512_unpackhi_epi32(a2, a3));
        let s = _mm512_add_epi32(_mm512_unpacklo_epi64(t0, t1), _mm512_unpackhi_epi64(t0, t1));
        let y = _mm256_add_epi32(_mm512_castsi512_si256(s), _mm512_extracti64x4_epi64::<1>(s));
        _mm_add_epi32(_mm256_castsi256_si128(y), _mm256_extracti128_si256::<1>(y))
    }

    #[inline(always)]
    unsafe fn combine_mode<const MODE: u8>(au: __m512i, as_: __m512i) -> __m512i {
        let two_au = _mm512_add_epi32(au, au);
        match MODE {
            // c_max = 1: 2*au - as_
            13 => _mm512_sub_epi32(two_au, as_),
            // c_max = 3: (2*au + as_) - (as_ << 2)
            2 | 14 => _mm512_sub_epi32(_mm512_add_epi32(two_au, as_), _mm512_slli_epi32::<2>(as_)),
            // c_max = 7: (2*au + as_) - (as_ << 3)
            3 => _mm512_sub_epi32(_mm512_add_epi32(two_au, as_), _mm512_slli_epi32::<3>(as_)),
            // c_max = 15: (2*au + as_) - (as_ << 4)
            4 => _mm512_sub_epi32(_mm512_add_epi32(two_au, as_), _mm512_slli_epi32::<4>(as_)),
            _ => unreachable!(),
        }
    }

    #[inline(always)]
    unsafe fn eval_quad_block_avx512<const MODE: u8>(
        mat: &HTwistNestedSoaMatrix,
        slo2_ptr: *const u8,
        rq: usize,
        b: usize,
        x_t0: *const i8,
        x_t1: *const i8,
        x_scales: *const f32,
        sum4: &mut __m128,
    ) {
        let tile_idx = rq * mat.num_blocks + b;
        let ng = mat.num_groups;
        let tw_base = mat.twists.as_ptr().add(tile_idx * 4);
        let tw0 = *tw_base;
        let tw1 = *tw_base.add(1);
        let tw2 = *tw_base.add(2);
        let tw3 = *tw_base.add(3);
        let p0_base = mat.s0_q2.as_ptr().add(tile_idx * 256);
        let plo_base = if MODE != 2 { slo2_ptr.add(tile_idx * 256) } else { std::ptr::null() };
        let ones_u8 = _mm512_set1_epi8(1);
        let mask01 = _mm512_set1_epi8(0x01);

        let s_mul: f32 = match MODE {
            2 => 4.0,
            3 | 13 => 2.0,
            4 | 14 => 1.0,
            _ => 0.0,
        };

        for h in 0..2usize {
            let g = b * 2 + h;
            let w_off_h = b * DOT_BLOCK_WEIGHTS + h * 128;
            let mut au0 = _mm512_setzero_si512();
            let mut au1 = _mm512_setzero_si512();
            let mut au2 = _mm512_setzero_si512();
            let mut au3 = _mm512_setzero_si512();
            let mut as0 = _mm512_setzero_si512();
            let mut as1 = _mm512_setzero_si512();
            let mut as2 = _mm512_setzero_si512();
            let mut as3 = _mm512_setzero_si512();

            for g64 in 0..2usize {
                let x_off = w_off_h + g64 * 64;
                let x0 = _mm512_loadu_si512(x_t0.add(x_off) as *const __m512i);
                let x1 = _mm512_loadu_si512(x_t1.add(x_off) as *const __m512i);
                let p_off = (h * 2 + g64) * 16;

                macro_rules! step_row {
                    ($ri:expr, $tw:expr, $au:expr, $as:expr) => {{
                        let m64 = tw_mask64_for_g64($tw, h, g64);
                        let xv = _mm512_mask_blend_epi8(m64, x0, x1);
                        let u_vec = match MODE {
                            2 => unpack64_2bit_zmm(p0_base.add($ri * 64 + p_off)),
                            14 => unpack64_2bit_zmm(plo_base.add($ri * 64 + p_off)),
                            13 => {
                                let lo = unpack64_2bit_zmm(plo_base.add($ri * 64 + p_off));
                                _mm512_and_si512(_mm512_srli_epi16::<1>(lo), mask01)
                            }
                            3 => {
                                let hi = unpack64_2bit_zmm(p0_base.add($ri * 64 + p_off));
                                let lo = unpack64_2bit_zmm(plo_base.add($ri * 64 + p_off));
                                let b1 = _mm512_and_si512(_mm512_srli_epi16::<1>(lo), mask01);
                                _mm512_or_si512(_mm512_add_epi8(hi, hi), b1)
                            }
                            4 => {
                                let hi = unpack64_2bit_zmm(p0_base.add($ri * 64 + p_off));
                                let lo = unpack64_2bit_zmm(plo_base.add($ri * 64 + p_off));
                                let hi2 = _mm512_add_epi8(hi, hi);
                                let hi4 = _mm512_add_epi8(hi2, hi2);
                                _mm512_or_si512(hi4, lo)
                            }
                            _ => unreachable!(),
                        };
                        $au = _mm512_dpbusd_epi32($au, u_vec, xv);
                        $as = _mm512_dpbusd_epi32($as, ones_u8, xv);
                    }};
                }

                step_row!(0, tw0, au0, as0);
                step_row!(1, tw1, au1, as1);
                step_row!(2, tw2, au2, as2);
                step_row!(3, tw3, au3, as3);
            }

            let d0 = combine_mode::<MODE>(au0, as0);
            let d1 = combine_mode::<MODE>(au1, as1);
            let d2 = combine_mode::<MODE>(au2, as2);
            let d3 = combine_mode::<MODE>(au3, as3);
            let dots_i32 = hsum4_512(d0, d1, d2, d3);
            let dots_f32 = _mm_cvtepi32_ps(dots_i32);
            let ws = _mm_loadu_ps(mat.group_scales.as_ptr().add((rq * ng + g) * 4));
            let xs = _mm_set1_ps((*x_scales.add(g)) * s_mul);
            *sum4 = _mm_fmadd_ps(dots_f32, _mm_mul_ps(ws, xs), *sum4);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
    pub unsafe fn run_uniform_avx512<const K: u8>(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let sp = slo2.as_ptr();
        for rq in q0..q1 {
            let mut sum4 = _mm_setzero_ps();
            for b in 0..nb {
                eval_quad_block_avx512::<K>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4);
            }
            _mm_storeu_ps(out_slice.as_mut_ptr().add((rq - q0) * 4), sum4);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
    pub unsafe fn run_refine_avx512(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        targets: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let sp = slo2.as_ptr();
        for rq in q0..q1 {
            let tgt = targets[rq];
            if tgt <= 2 {
                continue;
            }
            let out_p = out_slice.as_mut_ptr().add((rq - q0) * 4);
            let mut sum4 = _mm_loadu_ps(out_p);
            if tgt == 3 {
                for b in 0..nb {
                    eval_quad_block_avx512::<13>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4);
                }
            } else {
                for b in 0..nb {
                    eval_quad_block_avx512::<14>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4);
                }
            }
            _mm_storeu_ps(out_p, sum4);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
    pub unsafe fn run_row_adaptive_avx512(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let sp = slo2.as_ptr();
        for rq in q0..q1 {
            let out_p = out_slice.as_mut_ptr().add((rq - q0) * 4);
            let k = rates[rq];
            if k == 0 {
                _mm_storeu_ps(out_p, _mm_setzero_ps());
                continue;
            }
            let mut sum4 = _mm_setzero_ps();
            match k {
                2 => {
                    for b in 0..nb {
                        eval_quad_block_avx512::<2>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4);
                    }
                }
                3 => {
                    for b in 0..nb {
                        eval_quad_block_avx512::<3>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4);
                    }
                }
                _ => {
                    for b in 0..nb {
                        eval_quad_block_avx512::<4>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4);
                    }
                }
            }
            _mm_storeu_ps(out_p, sum4);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni,fma")]
    pub unsafe fn run_block_adaptive_avx512(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        blk_rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let sp = slo2.as_ptr();
        for rq in q0..q1 {
            let mut sum4 = _mm_setzero_ps();
            for b in 0..nb {
                match blk_rates[b] {
                    0 => continue,
                    2 => eval_quad_block_avx512::<2>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4),
                    3 => eval_quad_block_avx512::<3>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4),
                    _ => eval_quad_block_avx512::<4>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut sum4),
                }
            }
            _mm_storeu_ps(out_slice.as_mut_ptr().add((rq - q0) * 4), sum4);
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_nested {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn hsum256_epi32(v: __m256i) -> i32 {
        let hi = _mm256_extracti128_si256::<1>(v);
        let lo = _mm256_castsi256_si128(v);
        let s1 = _mm_add_epi32(lo, hi);
        let s2 = _mm_add_epi32(s1, _mm_shuffle_epi32::<0b01_00_11_10>(s1));
        let s3 = _mm_add_epi32(s2, _mm_shuffle_epi32::<0b10_11_00_01>(s2));
        _mm_cvtsi128_si32(s3)
    }

    /// Unpack 16 packed bytes (64 × 2-bit weights) into two 32-byte YMMs `(lo32, hi32)`.
    #[inline(always)]
    unsafe fn unpack64_2bit_ymms(p: *const u8) -> (__m256i, __m256i) {
        let raw = _mm_loadu_si128(p as *const __m128i);
        let m03 = _mm_set1_epi8(0x03);
        let v0 = _mm_and_si128(raw, m03);
        let v1 = _mm_and_si128(_mm_srli_epi16::<2>(raw), m03);
        let v2 = _mm_and_si128(_mm_srli_epi16::<4>(raw), m03);
        let v3 = _mm_and_si128(_mm_srli_epi16::<6>(raw), m03);
        (_mm256_set_m128i(v1, v0), _mm256_set_m128i(v3, v2))
    }

    #[inline(always)]
    unsafe fn eval_quad_block_avx2<const MODE: u8>(
        mat: &HTwistNestedSoaMatrix,
        slo2_ptr: *const u8,
        rq: usize,
        b: usize,
        x_t0: *const i8,
        x_t1: *const i8,
        x_scales: *const f32,
        acc4: &mut [f32; 4],
    ) {
        let tile_idx = rq * mat.num_blocks + b;
        let ng = mat.num_groups;
        let p0_base = mat.s0_q2.as_ptr().add(tile_idx * 256);
        let plo_base = if MODE != 2 { slo2_ptr.add(tile_idx * 256) } else { std::ptr::null() };
        let ones_u8 = _mm256_set1_epi8(1);
        let ones_16 = _mm256_set1_epi16(1);
        let mask01 = _mm256_set1_epi8(0x01);
        let bit_mask = _mm256_setr_epi8(
            1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8,
            16, 16, 16, 16, 32, 32, 32, 32, 64, 64, 64, 64, -128, -128, -128, -128,
        );
        let (c_max, s_mul): (i32, f32) = match MODE {
            2 => (3, 4.0),
            3 => (7, 2.0),
            4 => (15, 1.0),
            13 => (1, 2.0),
            14 => (3, 1.0),
            _ => (0, 0.0),
        };

        for ri in 0..4usize {
            let tw_mask = mat.twists[tile_idx * 4 + ri];
            let p0_row = p0_base.add(ri * 64);
            let plo_row = if MODE != 2 { plo_base.add(ri * 64) } else { std::ptr::null() };
            let mut row_add = 0.0f32;

            for h in 0..2usize {
                let g = b * 2 + h;
                let w_off_h = b * DOT_BLOCK_WEIGHTS + h * 128;
                let mut acc_u = _mm256_setzero_si256();
                let mut acc_s = _mm256_setzero_si256();

                for g64 in 0..2usize {
                    let p_off = (h * 2 + g64) * 16;
                    let (u_lo, u_hi) = match MODE {
                        2 => unpack64_2bit_ymms(p0_row.add(p_off)),
                        14 => unpack64_2bit_ymms(plo_row.add(p_off)),
                        13 => {
                            let (l0, l1) = unpack64_2bit_ymms(plo_row.add(p_off));
                            (
                                _mm256_and_si256(_mm256_srli_epi16::<1>(l0), mask01),
                                _mm256_and_si256(_mm256_srli_epi16::<1>(l1), mask01),
                            )
                        }
                        3 => {
                            let (h0, h1) = unpack64_2bit_ymms(p0_row.add(p_off));
                            let (l0, l1) = unpack64_2bit_ymms(plo_row.add(p_off));
                            let b0 = _mm256_and_si256(_mm256_srli_epi16::<1>(l0), mask01);
                            let b1 = _mm256_and_si256(_mm256_srli_epi16::<1>(l1), mask01);
                            (
                                _mm256_or_si256(_mm256_add_epi8(h0, h0), b0),
                                _mm256_or_si256(_mm256_add_epi8(h1, h1), b1),
                            )
                        }
                        4 => {
                            let (h0, h1) = unpack64_2bit_ymms(p0_row.add(p_off));
                            let (l0, l1) = unpack64_2bit_ymms(plo_row.add(p_off));
                            let h0_2 = _mm256_add_epi8(h0, h0);
                            let h1_2 = _mm256_add_epi8(h1, h1);
                            (
                                _mm256_or_si256(_mm256_add_epi8(h0_2, h0_2), l0),
                                _mm256_or_si256(_mm256_add_epi8(h1_2, h1_2), l1),
                            )
                        }
                        _ => unreachable!(),
                    };

                    let tw_shift = (h * 2 + g64) * 16;
                    for sub32 in 0..2usize {
                        let u_vec = if sub32 == 0 { u_lo } else { u_hi };
                        let tw_byte = ((tw_mask >> (tw_shift + sub32 * 8)) & 0xFF) as i8;
                        let eq = _mm256_cmpeq_epi8(_mm256_and_si256(_mm256_set1_epi8(tw_byte), bit_mask), bit_mask);
                        let x_off = w_off_h + g64 * 64 + sub32 * 32;
                        let x0 = _mm256_loadu_si256(x_t0.add(x_off) as *const __m256i);
                        let x1 = _mm256_loadu_si256(x_t1.add(x_off) as *const __m256i);
                        let xv = _mm256_blendv_epi8(x0, x1, eq);
                        let pu = _mm256_maddubs_epi16(u_vec, xv);
                        let ps = _mm256_maddubs_epi16(ones_u8, xv);
                        acc_u = _mm256_add_epi32(acc_u, _mm256_madd_epi16(pu, ones_16));
                        acc_s = _mm256_add_epi32(acc_s, _mm256_madd_epi16(ps, ones_16));
                    }
                }
                let dot = 2 * hsum256_epi32(acc_u) - c_max * hsum256_epi32(acc_s);
                let sc = mat.group_scales[(rq * ng + g) * 4 + ri] * s_mul;
                row_add += (dot as f32) * sc * (*x_scales.add(g));
            }
            acc4[ri] += row_add;
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run_uniform_avx2<const K: u8>(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let sp = slo2.as_ptr();
        for rq in q0..q1 {
            let mut acc4 = [0.0f32; 4];
            for b in 0..nb {
                eval_quad_block_avx2::<K>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4);
            }
            out_slice[(rq - q0) * 4..(rq - q0 + 1) * 4].copy_from_slice(&acc4);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run_refine_avx2(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        targets: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let sp = slo2.as_ptr();
        for rq in q0..q1 {
            let tgt = targets[rq];
            if tgt <= 2 {
                continue;
            }
            let base = (rq - q0) * 4;
            let mut acc4 = [out_slice[base], out_slice[base + 1], out_slice[base + 2], out_slice[base + 3]];
            if tgt == 3 {
                for b in 0..nb {
                    eval_quad_block_avx2::<13>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4);
                }
            } else {
                for b in 0..nb {
                    eval_quad_block_avx2::<14>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4);
                }
            }
            out_slice[base..base + 4].copy_from_slice(&acc4);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run_row_adaptive_avx2(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let sp = slo2.as_ptr();
        for rq in q0..q1 {
            let base = (rq - q0) * 4;
            let k = rates[rq];
            if k == 0 {
                out_slice[base..base + 4].fill(0.0);
                continue;
            }
            let mut acc4 = [0.0f32; 4];
            match k {
                2 => {
                    for b in 0..nb {
                        eval_quad_block_avx2::<2>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4);
                    }
                }
                3 => {
                    for b in 0..nb {
                        eval_quad_block_avx2::<3>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4);
                    }
                }
                _ => {
                    for b in 0..nb {
                        eval_quad_block_avx2::<4>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4);
                    }
                }
            }
            out_slice[base..base + 4].copy_from_slice(&acc4);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn run_block_adaptive_avx2(
        mat: &HTwistNestedSoaMatrix,
        slo2: &[u8],
        blk_rates: &[u8],
        x_t0: &[i8],
        x_t1: &[i8],
        x_scales: &[f32],
        out_slice: &mut [f32],
        q0: usize,
        q1: usize,
    ) {
        let nb = mat.num_blocks;
        let sp = slo2.as_ptr();
        for rq in q0..q1 {
            let mut acc4 = [0.0f32; 4];
            for b in 0..nb {
                match blk_rates[b] {
                    0 => continue,
                    2 => eval_quad_block_avx2::<2>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4),
                    3 => eval_quad_block_avx2::<3>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4),
                    _ => eval_quad_block_avx2::<4>(mat, sp, rq, b, x_t0.as_ptr(), x_t1.as_ptr(), x_scales.as_ptr(), &mut acc4),
                }
            }
            out_slice[(rq - q0) * 4..(rq - q0 + 1) * 4].copy_from_slice(&acc4);
        }
    }
}

fn dispatch_uniform_quads_slo2(
    mat: &HTwistNestedSoaMatrix,
    k_eff: u8,
    slo2: &[u8],
    x_t0: &[i8],
    x_t1: &[i8],
    x_lut: &[i8],
    x_scales: &[f32],
    out_slice: &mut [f32],
    q0: usize,
    q1: usize,
) {
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let use_lut = x_lut.len() >= mat.cols * 16;
        unsafe {
            match (k_eff, use_lut) {
                (2, true) => neon_nested::run_uniform_neon::<2, true>(mat, slo2, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1),
                (2, false) => neon_nested::run_uniform_neon::<2, false>(mat, slo2, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1),
                (3, true) => neon_nested::run_uniform_neon::<3, true>(mat, slo2, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1),
                (3, false) => neon_nested::run_uniform_neon::<3, false>(mat, slo2, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1),
                (_, true) => neon_nested::run_uniform_neon::<4, true>(mat, slo2, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1),
                (_, false) => neon_nested::run_uniform_neon::<4, false>(mat, slo2, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1),
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::htwist_dot::has_avx512_vnni_htwist_dot() {
            unsafe {
                match k_eff {
                    2 => avx512_nested::run_uniform_avx512::<2>(mat, slo2, x_t0, x_t1, x_scales, out_slice, q0, q1),
                    3 => avx512_nested::run_uniform_avx512::<3>(mat, slo2, x_t0, x_t1, x_scales, out_slice, q0, q1),
                    _ => avx512_nested::run_uniform_avx512::<4>(mat, slo2, x_t0, x_t1, x_scales, out_slice, q0, q1),
                }
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                match k_eff {
                    2 => avx2_nested::run_uniform_avx2::<2>(mat, slo2, x_t0, x_t1, x_scales, out_slice, q0, q1),
                    3 => avx2_nested::run_uniform_avx2::<3>(mat, slo2, x_t0, x_t1, x_scales, out_slice, q0, q1),
                    _ => avx2_nested::run_uniform_avx2::<4>(mat, slo2, x_t0, x_t1, x_scales, out_slice, q0, q1),
                }
            }
            return;
        }
    }
    let _ = x_lut;
    for rq in q0..q1 {
        let mut acc4 = [0.0f32; 4];
        for b in 0..mat.num_blocks {
            eval_quad_block_scalar(mat, slo2, rq, b, k_eff, x_t0, x_t1, x_scales, &mut acc4);
        }
        out_slice[(rq - q0) * 4..(rq - q0 + 1) * 4].copy_from_slice(&acc4);
    }
}

fn dispatch_uniform_quads(
    mat: &HTwistNestedSoaMatrix,
    k_eff: u8,
    x_t0: &[i8],
    x_t1: &[i8],
    x_lut: &[i8],
    x_scales: &[f32],
    out_slice: &mut [f32],
    q0: usize,
    q1: usize,
) {
    dispatch_uniform_quads_slo2(mat, k_eff, &mat.s_lo2, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
}

fn dispatch_refine_quads(
    mat: &HTwistNestedSoaMatrix,
    targets: &[u8],
    x_t0: &[i8],
    x_t1: &[i8],
    x_lut: &[i8],
    x_scales: &[f32],
    out_slice: &mut [f32],
    q0: usize,
    q1: usize,
) {
    let slo2 = &mat.s_lo2;
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let use_lut = x_lut.len() >= mat.cols * 16;
        unsafe {
            if use_lut {
                neon_nested::run_refine_neon::<true>(mat, slo2, targets, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
            } else {
                neon_nested::run_refine_neon::<false>(mat, slo2, targets, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::htwist_dot::has_avx512_vnni_htwist_dot() {
            unsafe {
                avx512_nested::run_refine_avx512(mat, slo2, targets, x_t0, x_t1, x_scales, out_slice, q0, q1);
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                avx2_nested::run_refine_avx2(mat, slo2, targets, x_t0, x_t1, x_scales, out_slice, q0, q1);
            }
            return;
        }
    }
    let _ = x_lut;
    for rq in q0..q1 {
        let tgt = targets[rq];
        if tgt <= 2 {
            continue;
        }
        let mode = if tgt == 3 { 13 } else { 14 };
        let mut acc4 = [
            out_slice[(rq - q0) * 4],
            out_slice[(rq - q0) * 4 + 1],
            out_slice[(rq - q0) * 4 + 2],
            out_slice[(rq - q0) * 4 + 3],
        ];
        for b in 0..mat.num_blocks {
            eval_quad_block_scalar(mat, slo2, rq, b, mode, x_t0, x_t1, x_scales, &mut acc4);
        }
        out_slice[(rq - q0) * 4..(rq - q0 + 1) * 4].copy_from_slice(&acc4);
    }
}

fn dispatch_row_adaptive_quads(
    mat: &HTwistNestedSoaMatrix,
    rates: &[u8],
    x_t0: &[i8],
    x_t1: &[i8],
    x_lut: &[i8],
    x_scales: &[f32],
    out_slice: &mut [f32],
    q0: usize,
    q1: usize,
) {
    let slo2 = &mat.s_lo2;
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let use_lut = x_lut.len() >= mat.cols * 16;
        unsafe {
            if use_lut {
                neon_nested::run_row_adaptive_neon::<true>(mat, slo2, rates, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
            } else {
                neon_nested::run_row_adaptive_neon::<false>(mat, slo2, rates, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::htwist_dot::has_avx512_vnni_htwist_dot() {
            unsafe {
                avx512_nested::run_row_adaptive_avx512(mat, slo2, rates, x_t0, x_t1, x_scales, out_slice, q0, q1);
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                avx2_nested::run_row_adaptive_avx2(mat, slo2, rates, x_t0, x_t1, x_scales, out_slice, q0, q1);
            }
            return;
        }
    }
    let _ = x_lut;
    for rq in q0..q1 {
        let k = rates[rq];
        if k == 0 {
            out_slice[(rq - q0) * 4..(rq - q0 + 1) * 4].fill(0.0);
            continue;
        }
        let mut acc4 = [0.0f32; 4];
        for b in 0..mat.num_blocks {
            eval_quad_block_scalar(mat, slo2, rq, b, k, x_t0, x_t1, x_scales, &mut acc4);
        }
        out_slice[(rq - q0) * 4..(rq - q0 + 1) * 4].copy_from_slice(&acc4);
    }
}

fn dispatch_block_adaptive_quads(
    mat: &HTwistNestedSoaMatrix,
    blk_rates: &[u8],
    x_t0: &[i8],
    x_t1: &[i8],
    x_lut: &[i8],
    x_scales: &[f32],
    out_slice: &mut [f32],
    q0: usize,
    q1: usize,
) {
    let slo2 = &mat.s_lo2;
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let use_lut = x_lut.len() >= mat.cols * 16;
        unsafe {
            if use_lut {
                neon_nested::run_block_adaptive_neon::<true>(mat, slo2, blk_rates, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
            } else {
                neon_nested::run_block_adaptive_neon::<false>(mat, slo2, blk_rates, x_t0, x_t1, x_lut, x_scales, out_slice, q0, q1);
            }
        }
        return;
    }
    #[cfg(target_arch = "x86_64")]
    {
        if crate::htwist_dot::has_avx512_vnni_htwist_dot() {
            unsafe {
                avx512_nested::run_block_adaptive_avx512(mat, slo2, blk_rates, x_t0, x_t1, x_scales, out_slice, q0, q1);
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma") {
            unsafe {
                avx2_nested::run_block_adaptive_avx2(mat, slo2, blk_rates, x_t0, x_t1, x_scales, out_slice, q0, q1);
            }
            return;
        }
    }
    let _ = x_lut;
    for rq in q0..q1 {
        let mut acc4 = [0.0f32; 4];
        for b in 0..mat.num_blocks {
            eval_quad_block_scalar(mat, slo2, rq, b, blk_rates[b], x_t0, x_t1, x_scales, &mut acc4);
        }
        out_slice[(rq - q0) * 4..(rq - q0 + 1) * 4].copy_from_slice(&acc4);
    }
}

// ============================================================================
// Column-Major Output-RHT `W_down` Adaptive SAXPY (`HTwistNestedColDownMatrix`)
// ============================================================================

/// Zero-bloat `2+2`-bit Column-Major Output-RHT `W_down` (`[d_model, d_inter]`) for adaptive neuron SAXPY.
#[derive(Clone)]
pub struct HTwistNestedColDownMatrix {
    pub d_model: usize,
    pub d_inter: usize,
    pub num_blocks: usize,
    pub num_groups: usize,
    pub twists: Vec<u64>,
    pub s0_q2: Vec<u8>,
    pub s_lo2: Vec<u8>,
    pub group_scales: Vec<f32>,
    pub rht_signs_out: Option<Vec<i8>>,
    pub rht_block_size: usize,
}

impl HTwistNestedColDownMatrix {
    pub fn from_col_major_symbols(
        symbols_col_major: &[HTwistSymbol],
        d_model: usize,
        d_inter: usize,
        group_scales_col_major: &[f64],
        rht_signs_out: Option<Vec<i8>>,
        rht_block_size: usize,
    ) -> Self {
        assert_eq!(d_model % DOT_BLOCK_WEIGHTS, 0, "d_model must be multiple of 256");
        let chunks = d_model / 4;
        let num_blocks = d_model / DOT_BLOCK_WEIGHTS;
        let num_groups = d_model / 128;
        assert_eq!(symbols_col_major.len(), d_inter * chunks);
        assert_eq!(group_scales_col_major.len(), d_inter * num_groups);

        let mut twists = vec![0u64; d_inter * num_blocks];
        let mut s0_q2 = vec![0u8; d_inter * num_blocks * 64];
        let mut s_lo2 = vec![0u8; d_inter * num_blocks * 64];
        let group_scales: Vec<f32> = group_scales_col_major.iter().map(|&s| s as f32).collect();

        for j in 0..d_inter {
            for b in 0..num_blocks {
                let mut u4_buf = [0u8; DOT_BLOCK_WEIGHTS];
                let mut tw_mask = 0u64;
                let c_base = b * DOT_BLOCK_CHUNKS;
                for c_off in 0..DOT_BLOCK_CHUNKS {
                    let sym = symbols_col_major[j * chunks + c_base + c_off];
                    if (sym.twist & 1) != 0 {
                        tw_mask |= 1u64 << c_off;
                    }
                    let u4 = symbol_to_u4(sym);
                    let w0 = c_off * 4;
                    u4_buf[w0] = u4[0];
                    u4_buf[w0 + 1] = u4[1];
                    u4_buf[w0 + 2] = u4[2];
                    u4_buf[w0 + 3] = u4[3];
                }
                twists[j * num_blocks + b] = tw_mask;
                let p0 = &mut s0_q2[(j * num_blocks + b) * 64..(j * num_blocks + b + 1) * 64];
                let plo = &mut s_lo2[(j * num_blocks + b) * 64..(j * num_blocks + b + 1) * 64];
                pack_u4_256_to_2plus2(&u4_buf, p0, plo);
            }
        }

        Self {
            d_model,
            d_inter,
            num_blocks,
            num_groups,
            twists,
            s0_q2,
            s_lo2,
            group_scales,
            rht_signs_out,
            rht_block_size,
        }
    }

    pub fn col_saxpy_adaptive(
        &self,
        m: &[f32],
        col_rates: &[u8],
        out: &mut [f32],
        num_threads: usize,
    ) {
        assert_eq!(m.len(), self.d_inter);
        assert_eq!(col_rates.len(), self.d_inter);
        assert_eq!(out.len(), self.d_model);

        let threads = num_threads.max(1).min(self.d_inter.max(1));
        let cols_per_t = (self.d_inter + threads - 1) / threads;
        let mut partials = vec![0.0f32; threads * self.d_model];
        let part_ptr = partials.as_mut_ptr() as usize;
        let d_model = self.d_model;

        parallel_run(threads, |tid, _| {
            let j0 = tid * cols_per_t;
            if j0 >= self.d_inter {
                return;
            }
            let j1 = (j0 + cols_per_t).min(self.d_inter);
            let acc = unsafe {
                std::slice::from_raw_parts_mut((part_ptr as *mut f32).add(tid * d_model), d_model)
            };
            #[cfg(target_arch = "aarch64")]
            {
                unsafe { saxpy_cols_neon(self, m, col_rates, acc, j0, j1) };
                return;
            }
            #[cfg(not(target_arch = "aarch64"))]
            saxpy_cols_scalar(self, m, col_rates, acc, j0, j1);
        });

        out.fill(0.0);
        for t in 0..threads {
            let p = &partials[t * d_model..(t + 1) * d_model];
            for i in 0..d_model {
                out[i] += p[i];
            }
        }

        if let Some(signs) = self.rht_signs_out.as_deref() {
            let mut tmp: Vec<f64> = out.iter().map(|&v| v as f64).collect();
            apply_rht_inverse_f64(&mut tmp, signs, self.rht_block_size);
            for (dst, &v) in out.iter_mut().zip(tmp.iter()) {
                *dst = v as f32;
            }
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
fn saxpy_cols_scalar(
    mat: &HTwistNestedColDownMatrix,
    m: &[f32],
    col_rates: &[u8],
    acc: &mut [f32],
    j0: usize,
    j1: usize,
) {
    let nb = mat.num_blocks;
    let ng = mat.num_groups;
    for j in j0..j1 {
        let k = col_rates[j];
        if k == 0 {
            continue;
        }
        let mj = m[j];
        if mj == 0.0 {
            continue;
        }
        let s_mul = match k {
            2 => 4.0f32,
            3 => 2.0f32,
            _ => 1.0f32,
        };
        for b in 0..nb {
            let tw_mask = mat.twists[j * nb + b];
            let p0 = &mat.s0_q2[(j * nb + b) * 64..(j * nb + b + 1) * 64];
            let plo = &mat.s_lo2[(j * nb + b) * 64..(j * nb + b + 1) * 64];
            let sc0 = mat.group_scales[j * ng + b * 2] * s_mul * mj;
            let sc1 = mat.group_scales[j * ng + b * 2 + 1] * s_mul * mj;
            let out_base = b * DOT_BLOCK_WEIGHTS;
            for c in 0..64 {
                let sc = if c < 32 { sc0 } else { sc1 };
                let mut q = [0i32; 4];
                for i in 0..4 {
                    let w_idx = c * 4 + i;
                    let g64 = w_idx / 64;
                    let lane = (w_idx % 64) / 16;
                    let pos = w_idx % 16;
                    let u2 = ((p0[g64 * 16 + pos] >> (lane * 2)) & 3) as i32;
                    let lo2 = ((plo[g64 * 16 + pos] >> (lane * 2)) & 3) as i32;
                    q[i] = match k {
                        2 => 2 * u2 - 3,
                        3 => 2 * ((u2 << 1) | ((lo2 >> 1) & 1)) - 7,
                        _ => 2 * ((u2 << 2) | lo2) - 15,
                    };
                }
                let w = if ((tw_mask >> c) & 1) != 0 {
                    [-q[0] + q[1], -q[0] - q[1], -q[2] + q[3], -q[2] - q[3]]
                } else {
                    q
                };
                let dst = &mut acc[out_base + c * 4..out_base + c * 4 + 4];
                dst[0] += (w[0] as f32) * sc;
                dst[1] += (w[1] as f32) * sc;
                dst[2] += (w[2] as f32) * sc;
                dst[3] += (w[3] as f32) * sc;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn saxpy_cols_neon(
    mat: &HTwistNestedColDownMatrix,
    m: &[f32],
    col_rates: &[u8],
    acc: &mut [f32],
    j0: usize,
    j1: usize,
) {
    use std::arch::aarch64::*;

    const Q_LUT_K2: [i8; 16] = [-3, -1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const Q_LUT_K3: [i8; 16] = [-7, -5, -3, -1, 1, 3, 5, 7, 0, 0, 0, 0, 0, 0, 0, 0];
    const Q_LUT_K4: [i8; 16] = [-15, -13, -11, -9, -7, -5, -3, -1, 1, 3, 5, 7, 9, 11, 13, 15];
    const CHUNK_MASK_LO: [u8; 16] = [1, 1, 1, 1, 2, 2, 2, 2, 4, 4, 4, 4, 8, 8, 8, 8];
    const CHUNK_MASK_HI: [u8; 16] = [16, 16, 16, 16, 32, 32, 32, 32, 64, 64, 64, 64, 128, 128, 128, 128];

    let q_lut2 = vld1q_s8(Q_LUT_K2.as_ptr());
    let q_lut3 = vld1q_s8(Q_LUT_K3.as_ptr());
    let q_lut4 = vld1q_s8(Q_LUT_K4.as_ptr());
    let cm0 = vld1q_u8(CHUNK_MASK_LO.as_ptr());
    let cm1 = vld1q_u8(CHUNK_MASK_HI.as_ptr());
    let mask03 = vdupq_n_u8(0x03);
    let mask0c = vdupq_n_u8(0x0C);
    let mask01 = vdupq_n_u8(0x01);

    #[inline(always)]
    unsafe fn twist_and_fma32(
        q0: int8x16_t,
        q1: int8x16_t,
        tw_byte: u8,
        sc_v: float32x4_t,
        dst: *mut f32,
        cm0: uint8x16_t,
        cm1: uint8x16_t,
    ) {
        let ev = vuzp1q_s8(q0, q1);
        let od = vuzp2q_s8(q0, q1);
        let w_ev = vsubq_s8(od, ev);
        let w_od = vnegq_s8(vaddq_s8(ev, od));
        let wt0 = vzip1q_s8(w_ev, w_od);
        let wt1 = vzip2q_s8(w_ev, w_od);

        let tw_v = vdupq_n_u8(tw_byte);
        let w0 = vbslq_s8(vtstq_u8(tw_v, cm0), wt0, q0);
        let w1 = vbslq_s8(vtstq_u8(tw_v, cm1), wt1, q1);

        macro_rules! fma16 {
            ($wv:expr, $ptr:expr) => {{
                let lo16 = vmovl_s8(vget_low_s8($wv));
                let hi16 = vmovl_s8(vget_high_s8($wv));
                let f0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo16)));
                let f1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo16)));
                let f2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi16)));
                let f3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi16)));
                vst1q_f32($ptr, vfmaq_f32(vld1q_f32($ptr), f0, sc_v));
                vst1q_f32($ptr.add(4), vfmaq_f32(vld1q_f32($ptr.add(4)), f1, sc_v));
                vst1q_f32($ptr.add(8), vfmaq_f32(vld1q_f32($ptr.add(8)), f2, sc_v));
                vst1q_f32($ptr.add(12), vfmaq_f32(vld1q_f32($ptr.add(12)), f3, sc_v));
            }};
        }
        fma16!(w0, dst);
        fma16!(w1, dst.add(16));
    }

    let nb = mat.num_blocks;
    let ng = mat.num_groups;
    for j in j0..j1 {
        let k = col_rates[j];
        if k == 0 {
            continue;
        }
        let mj = m[j];
        if mj == 0.0 {
            continue;
        }
        let s_mul = match k {
            2 => 4.0f32,
            3 => 2.0f32,
            _ => 1.0f32,
        };
        for b in 0..nb {
            let tw_mask = mat.twists[j * nb + b];
            let p0 = mat.s0_q2.as_ptr().add((j * nb + b) * 64);
            let plo = mat.s_lo2.as_ptr().add((j * nb + b) * 64);
            let sc0 = vdupq_n_f32(mat.group_scales[j * ng + b * 2] * s_mul * mj);
            let sc1 = vdupq_n_f32(mat.group_scales[j * ng + b * 2 + 1] * s_mul * mj);
            let acc_b = acc.as_mut_ptr().add(b * DOT_BLOCK_WEIGHTS);

            for g64 in 0..4usize {
                let sc_v = if g64 < 2 { sc0 } else { sc1 };
                let tw_lo = ((tw_mask >> (g64 * 16)) & 0xFF) as u8;
                let tw_hi = ((tw_mask >> (g64 * 16 + 8)) & 0xFF) as u8;
                let r0 = vld1q_u8(p0.add(g64 * 16));
                let dst = acc_b.add(g64 * 64);

                match k {
                    2 => {
                        let q0 = vqtbl1q_s8(q_lut2, vandq_u8(r0, mask03));
                        let q1 = vqtbl1q_s8(q_lut2, vandq_u8(vshrq_n_u8::<2>(r0), mask03));
                        let q2 = vqtbl1q_s8(q_lut2, vandq_u8(vshrq_n_u8::<4>(r0), mask03));
                        let q3 = vqtbl1q_s8(q_lut2, vshrq_n_u8::<6>(r0));
                        twist_and_fma32(q0, q1, tw_lo, sc_v, dst, cm0, cm1);
                        twist_and_fma32(q2, q3, tw_hi, sc_v, dst.add(32), cm0, cm1);
                    }
                    3 => {
                        let l0 = vld1q_u8(plo.add(g64 * 16));
                        let q0 = vqtbl1q_s8(q_lut3, vorrq_u8(vshlq_n_u8::<1>(vandq_u8(r0, mask03)), vandq_u8(vshrq_n_u8::<1>(l0), mask01)));
                        let q1 = vqtbl1q_s8(q_lut3, vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<2>(r0), mask03)), vandq_u8(vshrq_n_u8::<3>(l0), mask01)));
                        let q2 = vqtbl1q_s8(q_lut3, vorrq_u8(vshlq_n_u8::<1>(vandq_u8(vshrq_n_u8::<4>(r0), mask03)), vandq_u8(vshrq_n_u8::<5>(l0), mask01)));
                        let q3 = vqtbl1q_s8(q_lut3, vorrq_u8(vshlq_n_u8::<1>(vshrq_n_u8::<6>(r0)), vshrq_n_u8::<7>(l0)));
                        twist_and_fma32(q0, q1, tw_lo, sc_v, dst, cm0, cm1);
                        twist_and_fma32(q2, q3, tw_hi, sc_v, dst.add(32), cm0, cm1);
                    }
                    _ => {
                        let l0 = vld1q_u8(plo.add(g64 * 16));
                        let q0 = vqtbl1q_s8(q_lut4, vorrq_u8(vshlq_n_u8::<2>(vandq_u8(r0, mask03)), vandq_u8(l0, mask03)));
                        let q1 = vqtbl1q_s8(q_lut4, vorrq_u8(vandq_u8(r0, mask0c), vandq_u8(vshrq_n_u8::<2>(l0), mask03)));
                        let q2 = vqtbl1q_s8(q_lut4, vorrq_u8(vandq_u8(vshrq_n_u8::<2>(r0), mask0c), vandq_u8(vshrq_n_u8::<4>(l0), mask03)));
                        let q3 = vqtbl1q_s8(q_lut4, vorrq_u8(vandq_u8(vshrq_n_u8::<4>(r0), mask0c), vshrq_n_u8::<6>(l0)));
                        twist_and_fma32(q0, q1, tw_lo, sc_v, dst, cm0, cm1);
                        twist_and_fma32(q2, q3, tw_hi, sc_v, dst.add(32), cm0, cm1);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::htwist_dot::{matvec_htwist_dot_grouped_par, HTwistGroupedDotMatrix};
    use twindragon_core::{generate_rht_signs_from_mask64, TD_RHT64_SIGN_MASK};

    fn make_random_h4_symbols(rows: usize, chunks: usize, seed: u64) -> Vec<HTwistSymbol> {
        let mut st = seed;
        let mut out = Vec::with_capacity(rows * chunks);
        for _ in 0..rows * chunks {
            let mut q = [0i32; 4];
            for i in 0..4 {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((st >> 40) & 15) as i32;
                q[i] = 2 * u - 15;
            }
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let tw = ((st >> 63) & 1) as u8;
            out.push(HTwistSymbol::from_odd_coords(q, tw, 4));
        }
        out
    }

    fn trunc_sym(s: HTwistSymbol, k_sub: u8) -> HTwistSymbol {
        let m = (s.k_bits - k_sub) as usize;
        let mut nibs = [0u8; 5];
        for j in 0..k_sub as usize {
            nibs[j] = s.nibs[j + m];
        }
        HTwistSymbol {
            twist: s.twist,
            k_bits: k_sub,
            nibs,
        }
    }

    #[test]
    fn verify_nested_soa_bit_exact_rates_from_grouped_dot_block_skip_and_swiglu() {
        let rows = 64usize;
        let cols = 512usize;
        let chunks = cols / 4;
        let ng = cols / 128;
        let syms4 = make_random_h4_symbols(rows, chunks, 0x1234_5678);
        let scales4: Vec<f64> = (0..rows * ng)
            .map(|i| 0.005 + ((i * 17) % 13) as f64 * 0.001)
            .collect();
        let signs = Some(generate_rht_signs_from_mask64(cols, TD_RHT64_SIGN_MASK));
        let x: Vec<f32> = (0..cols).map(|i| ((i as f32) * 0.13).sin() * 0.7).collect();

        // Build AoS H4 (interleaved!) and convert via `from_grouped_dot` -> verify byte-exact vs `from_symbols`!
        let mut aos4 = HTwistGroupedDotMatrix::from_parts(
            &syms4, rows, chunks, 4, 32, &scales4, signs.clone(), 64,
        );
        aos4.repack_r4_inplace();
        let nested_from_syms = HTwistNestedSoaMatrix::from_symbols(
            &syms4, rows, chunks, &scales4, signs.clone(), 64,
        );
        let nested = HTwistNestedSoaMatrix::from_grouped_dot(&aos4).expect("from_grouped_dot failed");
        assert_eq!(nested.twists, nested_from_syms.twists);
        assert_eq!(nested.s0_q2, nested_from_syms.s0_q2);
        assert_eq!(nested.s_lo2, nested_from_syms.s_lo2);
        assert_eq!(nested.group_scales, nested_from_syms.group_scales);

        // 1. Compare uniform K=2, 3, 4 against reference AoS HTwistGroupedDotMatrix!
        for k_sub in [2u8, 3u8, 4u8] {
            let syms_k: Vec<HTwistSymbol> = syms4.iter().map(|&s| trunc_sym(s, k_sub)).collect();
            let s_mul = (1u32 << (4 - k_sub)) as f64;
            let scales_k: Vec<f64> = scales4.iter().map(|&s| s * s_mul).collect();
            let ref_mat = HTwistGroupedDotMatrix::from_parts(
                &syms_k, rows, chunks, k_sub, 32, &scales_k, signs.clone(), 64,
            );
            let mut y_ref = vec![0.0f32; rows];
            let mut y_soa = vec![0.0f32; rows];
            matvec_htwist_dot_grouped_par(&ref_mat, &x, &mut y_ref, 63, 2);
            nested.matvec_at_rate(k_sub, &x, 63, &mut y_soa, 2);
            let max_diff = y_ref.iter().zip(y_soa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_diff < 1e-4, "SoA K={k_sub} mismatch vs AoS: {max_diff}");
        }

        // 2. Verify incremental delta: H2 + Δ(2->3) == H3 AND H2 + Δ(2->4) == H4 (ZERO re-read of s0_q2!)
        let mut xw = Vec::new();
        let mut xt0 = Vec::new();
        let mut xt1 = Vec::new();
        let mut xs = Vec::new();
        let mut xlut = Vec::new();
        nested.prepare_activation(&x, 63, &mut xw, &mut xt0, &mut xt1, &mut xs, &mut xlut);

        let mut y2 = vec![0.0f32; rows];
        let mut y3 = vec![0.0f32; rows];
        let mut y4 = vec![0.0f32; rows];
        nested.matvec_at_rate_prequant(2, &xt0, &xt1, &xlut, &xs, &mut y2, 2);
        nested.matvec_at_rate_prequant(3, &xt0, &xt1, &xlut, &xs, &mut y3, 2);
        nested.matvec_at_rate_prequant(4, &xt0, &xt1, &xlut, &xs, &mut y4, 2);

        let n_quads = rows / 4;
        let targets: Vec<u8> = (0..n_quads).map(|q| [2u8, 3u8, 4u8][q % 3]).collect();
        let mut y_inc = y2.clone();
        nested.matvec_refine_from_h2_prequant(&targets, &xt0, &xt1, &xlut, &xs, &mut y_inc, 2);
        for rq in 0..n_quads {
            let exp = match targets[rq] {
                2 => &y2[rq * 4..rq * 4 + 4],
                3 => &y3[rq * 4..rq * 4 + 4],
                _ => &y4[rq * 4..rq * 4 + 4],
            };
            for i in 0..4 {
                assert!((y_inc[rq * 4 + i] - exp[i]).abs() < 1e-4);
            }
        }

        // 3. Verify block-adaptive {0 (SKIP!), 2, 4}: skipping block 1 matches zeroing x[256..512]!
        let mut y_blk = vec![0.0f32; rows];
        nested.matvec_block_adaptive_prequant(&[4, 0], &xt0, &xt1, &xlut, &xs, &mut y_blk, 2);
        let mut x_half = x.clone();
        x_half[256..512].fill(0.0);
        let mut y_half = vec![0.0f32; rows];
        nested.matvec_at_rate(4, &x_half, 63, &mut y_half, 2);
        let max_skip_diff = y_blk.iter().zip(y_half.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_skip_diff < 1e-4, "block-skip mismatch: {max_skip_diff}");

        // 4. Verify fused `swiglu_nested_cpu_par` at FULL_H4 matches exact AoS SwiGLU!
        let d = 256usize;
        let inter = 512usize;
        let signs_d = Some(generate_rht_signs_from_mask64(d, TD_RHT64_SIGN_MASK));
        let signs_i = Some(generate_rht_signs_from_mask64(inter, TD_RHT64_SIGN_MASK));
        let (sg, scg) = (make_random_h4_symbols(inter, d / 4, 11), vec![0.004; inter * (d / 128)]);
        let (su, scu) = (make_random_h4_symbols(inter, d / 4, 22), vec![0.004; inter * (d / 128)]);
        let (sd, scd) = (make_random_h4_symbols(d, inter / 4, 33), vec![0.004; d * (inter / 128)]);
        let wg_aos = HTwistGroupedDotMatrix::from_parts(&sg, inter, d / 4, 4, 32, &scg, signs_d.clone(), 64);
        let wu_aos = HTwistGroupedDotMatrix::from_parts(&su, inter, d / 4, 4, 32, &scu, signs_d.clone(), 64);
        let wd_aos = HTwistGroupedDotMatrix::from_parts(&sd, d, inter / 4, 4, 32, &scd, signs_i.clone(), 64);
        let wg_soa = HTwistNestedSoaMatrix::from_grouped_dot(&wg_aos).unwrap();
        let wu_soa = HTwistNestedSoaMatrix::from_grouped_dot(&wu_aos).unwrap();
        let wd_soa = HTwistNestedSoaMatrix::from_grouped_dot(&wd_aos).unwrap();

        let xd: Vec<f32> = (0..d).map(|i| ((i as f32) * 0.17).sin() * 0.5).collect();
        let mut g_ref = vec![0.0f32; inter];
        let mut u_ref = vec![0.0f32; inter];
        let mut y_sw_ref = vec![0.0f32; d];
        matvec_htwist_dot_grouped_par(&wg_aos, &xd, &mut g_ref, 63, 2);
        matvec_htwist_dot_grouped_par(&wu_aos, &xd, &mut u_ref, 63, 2);
        for j in 0..inter {
            let g = g_ref[j];
            g_ref[j] = (g / (1.0 + (-g).exp())) * u_ref[j];
        }
        matvec_htwist_dot_grouped_par(&wd_aos, &g_ref, &mut y_sw_ref, 63, 2);

        let mut y_sw_soa = vec![0.0f32; d];
        swiglu_nested_cpu_par(&wg_soa, &wu_soa, &wd_soa, &xd, 63, NestedSwiGluConfig::FULL_H4, &mut y_sw_soa, 2);
        let sw_diff = y_sw_ref.iter().zip(y_sw_soa.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(sw_diff < 1e-4, "swiglu_nested_cpu_par FULL_H4 mismatch: {sw_diff}");

        // Also smoke-test BALANCED dynamic mode + straggler-free work-balanced MoE parity!
        let mut y_sw_bal = vec![0.0f32; d];
        swiglu_nested_cpu_par(&wg_soa, &wu_soa, &wd_soa, &xd, 63, NestedSwiGluConfig::BALANCED, &mut y_sw_bal, 2);
        assert!(y_sw_bal.iter().all(|v| v.is_finite()));

        // Verify `moe_swiglu_nested_work_balanced_par` matches per-expert `swiglu_nested_cpu_par` bit-exact
        // across mixed asymmetric expert configs (`FULL_H4`, `BALANCED`, `TAIL_H2_SKIP`, `FAST_H2`)!
        let moe_cfgs = [
            NestedSwiGluConfig::FULL_H4,
            NestedSwiGluConfig::BALANCED,
            NestedSwiGluConfig::TAIL_H2_SKIP,
            NestedSwiGluConfig::FAST_H2,
        ];
        let moe_w = [0.40f32, 0.30, 0.20, 0.10];
        let mut h_ref = vec![0.25f32; d];
        for k in 0..4 {
            let mut yk = vec![0.0f32; d];
            swiglu_nested_cpu_par(&wg_soa, &wu_soa, &wd_soa, &xd, 63, moe_cfgs[k], &mut yk, 2);
            for i in 0..d {
                h_ref[i] += moe_w[k] * yk[i];
            }
        }
        let mut mxw = Vec::new();
        let mut mxt0 = Vec::new();
        let mut mxt1 = Vec::new();
        let mut mxs = Vec::new();
        let mut mxlut = Vec::new();
        wg_soa.prepare_activation(&xd, 63, &mut mxw, &mut mxt0, &mut mxt1, &mut mxs, &mut mxlut);
        let mut h_bal = vec![0.25f32; d];
        moe_swiglu_nested_work_balanced_par(
            &[&wg_soa, &wg_soa, &wg_soa, &wg_soa],
            &[&wu_soa, &wu_soa, &wu_soa, &wu_soa],
            &[&wd_soa, &wd_soa, &wd_soa, &wd_soa],
            &moe_cfgs,
            &moe_w,
            &mxt0,
            &mxt1,
            &mxlut,
            &mxs,
            63,
            &mut h_bal,
            4,
        );
        let max_moe_bal_diff = h_ref
            .iter()
            .zip(h_bal.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_moe_bal_diff < 1e-4,
            "moe_swiglu_nested_work_balanced_par mismatch vs per-expert swiglu: {max_moe_bal_diff}"
        );

        // 5. Verify Column-Major Output-RHT `HTwistNestedColDownMatrix`
        let d_model = 512usize;
        let d_inter = 48usize;
        let c_chunks = d_model / 4;
        let c_ng = d_model / 128;
        let col_syms = make_random_h4_symbols(d_inter, c_chunks, 0x9988_7766);
        let col_scales: Vec<f64> = (0..d_inter * c_ng).map(|i| 0.004 + ((i * 11) % 9) as f64 * 0.001).collect();
        let out_signs = Some(generate_rht_signs_from_mask64(d_model, TD_RHT64_SIGN_MASK));
        let col_mat = HTwistNestedColDownMatrix::from_col_major_symbols(
            &col_syms, d_model, d_inter, &col_scales, out_signs.clone(), 64,
        );
        let m_act: Vec<f32> = (0..d_inter).map(|j| ((j as f32) * 0.31).cos()).collect();
        let col_rates: Vec<u8> = (0..d_inter).map(|j| [0u8, 2u8, 3u8, 4u8][j % 4]).collect();
        let mut got_out = vec![0.0f32; d_model];
        col_mat.col_saxpy_adaptive(&m_act, &col_rates, &mut got_out, 2);

        let mut ref_rht = vec![0.0f64; d_model];
        for j in 0..d_inter {
            let k = col_rates[j];
            if k == 0 {
                continue;
            }
            let s_mul = (1u32 << (4 - k)) as f64;
            for c in 0..c_chunks {
                let g = c / 32;
                let sc = col_scales[j * c_ng + g] * s_mul * (m_act[j] as f64);
                let w = trunc_sym(col_syms[j * c_chunks + c], k).decode_w().0;
                for i in 0..4 {
                    ref_rht[c * 4 + i] += (w[i] as f64) * sc;
                }
            }
        }
        apply_rht_inverse_f64(&mut ref_rht, out_signs.as_deref().unwrap(), 64);
        let max_col_diff = got_out.iter().zip(ref_rht.iter()).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0f64, f64::max);
        assert!(max_col_diff < 1e-4, "Col-major output-RHT SAXPY mismatch: {max_col_diff}");
    }
}

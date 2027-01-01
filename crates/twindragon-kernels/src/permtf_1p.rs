// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! 1-Byte-Plane Quantized-Activation `PermTf-1p` Kernels (`act-tf` 2.0b & `act-t1` 2.5b).
//!
//! Combines tail-free (`T = 0`, 2.0 bpw) Hurwitz weights with 1-byte-plane Hurwitz activations:
//! - Weight layout (`PermTf1pMatrix`): 64-row tiled `[rows/64][chunks][64]` `PermTfCode` bytes.
//! - Static L1d LUT load (`16 KiB` for `act-tf`, `49 KiB` for `act-t1`) replaces runtime table build.
//! - On Apple Silicon / AArch64 NEON, holds all 64 rows live in 8 `int16x8_t` accumulators across
//!   each 16-chunk (64-channel) block using `vqtbl4q_s8` + `vshlq_s16` with ZERO multiplies!
//! - Exact integer contract: returns `sum_c 2 * <2^{o_w} V_w, 2^{o_x + sh} V_x> ∈ i64`,
//!   matching `matvec_ref(w, 2 * V_x) / 2` bit-for-bit!

use twindragon_core::{permtf_1p_tables, PermTfCode, Symbol, PERMTF_ZERO_IDX};

/// 64-row tiled `PermTf` weight matrix for 1-byte-plane (`act-tf` / `act-t1`) kernels.
/// Layout: `[num_blocks64][chunks][64]` of `PermTfCode` bytes (`2.0 bpw`, `1 B/chunk`).
#[derive(Clone)]
pub struct PermTf1pMatrix {
    pub rows: usize,
    pub padded_rows: usize,
    pub chunks: usize,
    pub data: Vec<u8>,
}

impl PermTf1pMatrix {
    /// Pack from `Symbol` slice (`tail_len == 0`).
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let codes: Vec<u8> = symbols
            .iter()
            .map(|s| s.to_permtf().expect("PermTf1pMatrix requires tail-free (T=0) symbols").0)
            .collect();
        Self::from_row_major_bytes(&codes, rows, chunks)
    }

    /// Pack from row-major `PermTfCode` bytes (`oct<<6 | idx49`).
    pub fn from_row_major_bytes(w_row_major: &[u8], rows: usize, chunks: usize) -> Self {
        assert_eq!(w_row_major.len(), rows * chunks);
        let padded_rows = (rows + 63) / 64 * 64;
        let num_blocks = padded_rows / 64;
        let mut data = vec![PERMTF_ZERO_IDX; num_blocks * chunks * 64];
        for blk in 0..num_blocks {
            let r_base = blk * 64;
            for c in 0..chunks {
                let dst_off = (blk * chunks + c) * 64;
                for lane in 0..64 {
                    let r = r_base + lane;
                    if r < rows {
                        data[dst_off + lane] = w_row_major[r * chunks + c];
                    }
                }
            }
        }
        Self {
            rows,
            padded_rows,
            chunks,
            data,
        }
    }

    /// Pack from `PermTfCode` slice.
    pub fn from_codes(codes: &[PermTfCode], rows: usize, chunks: usize) -> Self {
        let bytes: Vec<u8> = codes.iter().map(|c| c.0).collect();
        Self::from_row_major_bytes(&bytes, rows, chunks)
    }

    pub fn byte_size(&self) -> usize {
        self.data.len()
    }
}

/// Portable bit-exact scalar `permtf-1p-tf` (`act-tf`, 2.0 bpw W × 2.0 bpw A).
pub fn matvec_permtf_1p_tf_scalar(
    mat: &PermTf1pMatrix,
    x_codes: &[u8],
    x_shifts: &[u32],
    out: &mut [i64],
) {
    assert_eq!(mat.chunks % 16, 0, "chunks must be a multiple of 16 (64-channel blocks)");
    assert_eq!(x_codes.len(), mat.chunks);
    assert_eq!(x_shifts.len(), mat.chunks / 16);
    assert_eq!(out.len(), mat.rows);

    let tbls = permtf_1p_tables();
    let num_blocks = mat.chunks / 16;
    let num_row_blocks = mat.padded_rows / 64;
    out.fill(0);

    for rb in 0..num_row_blocks {
        let r_base = rb * 64;
        let valid = (mat.rows - r_base).min(64);
        let w_rb = &mat.data[rb * mat.chunks * 64..];
        let mut acc64 = [0i64; 64];

        for b in 0..num_blocks {
            let mut tile = [0i32; 64];
            for c in 0..16 {
                let ac = x_codes[b * 16 + c];
                if (ac & 0x3F) >= 48 {
                    continue;
                }
                let lut = &tbls.lut_tf[ac as usize].0;
                let w_c = &w_rb[(b * 16 + c) * 64..(b * 16 + c + 1) * 64];
                for lane in 0..valid {
                    let wc = w_c[lane];
                    let val = lut[(wc & 0x3F) as usize] as i32;
                    tile[lane] += val << (wc >> 6);
                }
            }
            let sh = x_shifts[b];
            for lane in 0..valid {
                acc64[lane] += (tile[lane] as i64) << sh;
            }
        }
        out[r_base..r_base + valid].copy_from_slice(&acc64[..valid]);
    }
}

/// Portable bit-exact scalar `permtf-1p-t1` (`act-t1`, 2.0 bpw W × 2.5 bpw A).
pub fn matvec_permtf_1p_t1_scalar(
    mat: &PermTf1pMatrix,
    x_syms: &[u16],
    x_shifts: &[u32],
    out: &mut [i64],
) {
    assert_eq!(mat.chunks % 16, 0, "chunks must be a multiple of 16 (64-channel blocks)");
    assert_eq!(x_syms.len(), mat.chunks);
    assert_eq!(x_shifts.len(), mat.chunks / 16);
    assert_eq!(out.len(), mat.rows);

    let tbls = permtf_1p_tables();
    let num_blocks = mat.chunks / 16;
    let num_row_blocks = mat.padded_rows / 64;
    out.fill(0);

    for rb in 0..num_row_blocks {
        let r_base = rb * 64;
        let valid = (mat.rows - r_base).min(64);
        let w_rb = &mat.data[rb * mat.chunks * 64..];
        let mut acc64 = [0i64; 64];

        for b in 0..num_blocks {
            let mut tile = [0i32; 64];
            for c in 0..16 {
                let sym = x_syms[b * 16 + c] as usize;
                if sym == 0 {
                    continue;
                }
                let lut = &tbls.lut_t1[sym].0;
                let w_c = &w_rb[(b * 16 + c) * 64..(b * 16 + c + 1) * 64];
                for lane in 0..valid {
                    let wc = w_c[lane];
                    let val = lut[(wc & 0x3F) as usize] as i32;
                    tile[lane] += val << (wc >> 6);
                }
            }
            let sh = x_shifts[b];
            for lane in 0..valid {
                acc64[lane] += (tile[lane] as i64) << sh;
            }
        }
        out[r_base..r_base + valid].copy_from_slice(&acc64[..valid]);
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_impl {
    use core::arch::aarch64::*;
    use twindragon_core::permtf_1p_tables;

    #[inline(always)]
    unsafe fn load_lut64_x4(ptr: *const i8) -> int8x16x4_t {
        int8x16x4_t(
            vld1q_s8(ptr),
            vld1q_s8(ptr.add(16)),
            vld1q_s8(ptr.add(32)),
            vld1q_s8(ptr.add(48)),
        )
    }

    #[inline(always)]
    unsafe fn widen_add_i16x8_to_i64(dst_ptr: *mut i64, tile_vec: int16x8_t, b_sh_vec: int64x2_t) {
        let lo32: int32x4_t = vmovl_s16(vget_low_s16(tile_vec));
        let hi32: int32x4_t = vmovl_high_s16(tile_vec);

        let v0 = vshlq_s64(vmovl_s32(vget_low_s32(lo32)), b_sh_vec);
        let v1 = vshlq_s64(vmovl_high_s32(lo32), b_sh_vec);
        let v2 = vshlq_s64(vmovl_s32(vget_low_s32(hi32)), b_sh_vec);
        let v3 = vshlq_s64(vmovl_high_s32(hi32), b_sh_vec);

        vst1q_s64(dst_ptr, vaddq_s64(vld1q_s64(dst_ptr), v0));
        vst1q_s64(dst_ptr.add(2), vaddq_s64(vld1q_s64(dst_ptr.add(2)), v1));
        vst1q_s64(dst_ptr.add(4), vaddq_s64(vld1q_s64(dst_ptr.add(4)), v2));
        vst1q_s64(dst_ptr.add(6), vaddq_s64(vld1q_s64(dst_ptr.add(6)), v3));
    }

    #[inline(always)]
    unsafe fn accum_64_rows_from_lut(
        w_ptr: *const u8,
        tbl: int8x16x4_t,
        mask_idx: uint8x16_t,
        t: &mut [int16x8_t; 8],
    ) {
        let wc0 = vld1q_u8(w_ptr);
        let wc1 = vld1q_u8(w_ptr.add(16));
        let wc2 = vld1q_u8(w_ptr.add(32));
        let wc3 = vld1q_u8(w_ptr.add(48));

        let r0 = vqtbl4q_s8(tbl, vandq_u8(wc0, mask_idx));
        let r1 = vqtbl4q_s8(tbl, vandq_u8(wc1, mask_idx));
        let r2 = vqtbl4q_s8(tbl, vandq_u8(wc2, mask_idx));
        let r3 = vqtbl4q_s8(tbl, vandq_u8(wc3, mask_idx));

        let o0 = vshrq_n_u8::<6>(wc0);
        let o1 = vshrq_n_u8::<6>(wc1);
        let o2 = vshrq_n_u8::<6>(wc2);
        let o3 = vshrq_n_u8::<6>(wc3);

        t[0] = vaddq_s16(t[0], vshlq_s16(vmovl_s8(vget_low_s8(r0)), vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(o0)))));
        t[1] = vaddq_s16(t[1], vshlq_s16(vmovl_high_s8(r0), vreinterpretq_s16_u16(vmovl_high_u8(o0))));
        t[2] = vaddq_s16(t[2], vshlq_s16(vmovl_s8(vget_low_s8(r1)), vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(o1)))));
        t[3] = vaddq_s16(t[3], vshlq_s16(vmovl_high_s8(r1), vreinterpretq_s16_u16(vmovl_high_u8(o1))));
        t[4] = vaddq_s16(t[4], vshlq_s16(vmovl_s8(vget_low_s8(r2)), vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(o2)))));
        t[5] = vaddq_s16(t[5], vshlq_s16(vmovl_high_s8(r2), vreinterpretq_s16_u16(vmovl_high_u8(o2))));
        t[6] = vaddq_s16(t[6], vshlq_s16(vmovl_s8(vget_low_s8(r3)), vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(o3)))));
        t[7] = vaddq_s16(t[7], vshlq_s16(vmovl_high_s8(r3), vreinterpretq_s16_u16(vmovl_high_u8(o3))));
    }

    pub unsafe fn block64_tf_neon(
        mut w_ptr: *const u8,
        x_codes: &[u8],
        x_shifts: &[u32],
        num_blocks: usize,
        out_ptr: *mut i64,
    ) {
        let tbls = permtf_1p_tables();
        let mask_idx = vdupq_n_u8(0x3F);
        for i in (0..64).step_by(2) {
            vst1q_s64(out_ptr.add(i), vdupq_n_s64(0));
        }

        for b in 0..num_blocks {
            let mut t = [vdupq_n_s16(0); 8];
            let xb = &x_codes[b * 16..(b + 1) * 16];
            for c in 0..16 {
                let ac = xb[c];
                if (ac & 0x3F) >= 48 {
                    w_ptr = w_ptr.add(64);
                    continue;
                }
                let tbl = load_lut64_x4(tbls.lut_tf[ac as usize].0.as_ptr());
                accum_64_rows_from_lut(w_ptr, tbl, mask_idx, &mut t);
                w_ptr = w_ptr.add(64);
            }
            let b_sh = vdupq_n_s64(x_shifts[b] as i64);
            for g in 0..8 {
                widen_add_i16x8_to_i64(out_ptr.add(g * 8), t[g], b_sh);
            }
        }
    }

    pub unsafe fn block64_t1_neon(
        mut w_ptr: *const u8,
        x_syms: &[u16],
        x_shifts: &[u32],
        num_blocks: usize,
        out_ptr: *mut i64,
    ) {
        let tbls = permtf_1p_tables();
        let mask_idx = vdupq_n_u8(0x3F);
        for i in (0..64).step_by(2) {
            vst1q_s64(out_ptr.add(i), vdupq_n_s64(0));
        }

        for b in 0..num_blocks {
            let mut t = [vdupq_n_s16(0); 8];
            let xb = &x_syms[b * 16..(b + 1) * 16];
            for c in 0..16 {
                let sym = xb[c] as usize;
                if sym == 0 {
                    w_ptr = w_ptr.add(64);
                    continue;
                }
                let tbl = load_lut64_x4(tbls.lut_t1[sym].0.as_ptr());
                accum_64_rows_from_lut(w_ptr, tbl, mask_idx, &mut t);
                w_ptr = w_ptr.add(64);
            }
            let b_sh = vdupq_n_s64(x_shifts[b] as i64);
            for g in 0..8 {
                widen_add_i16x8_to_i64(out_ptr.add(g * 8), t[g], b_sh);
            }
        }
    }
}

/// Bit-exact `permtf-1p-tf` (`act-tf`, 2.0 bpw W × 2.0 bpw A), auto-dispatched to Arm NEON on `aarch64`.
pub fn matvec_permtf_1p_tf(
    mat: &PermTf1pMatrix,
    x_codes: &[u8],
    x_shifts: &[u32],
    out: &mut [i64],
) {
    matvec_permtf_1p_tf_par(mat, x_codes, x_shifts, out, 1);
}

/// Multi-threaded bit-exact `permtf-1p-tf` (`act-tf`, 0 multiplies).
pub fn matvec_permtf_1p_tf_par(
    mat: &PermTf1pMatrix,
    x_codes: &[u8],
    x_shifts: &[u32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(mat.chunks % 16, 0, "chunks must be a multiple of 16");
    assert_eq!(x_codes.len(), mat.chunks);
    assert_eq!(x_shifts.len(), mat.chunks / 16);
    assert_eq!(out.len(), mat.rows);

    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = num_threads;
        matvec_permtf_1p_tf_scalar(mat, x_codes, x_shifts, out);
    }

    #[cfg(target_arch = "aarch64")]
    {
        let num_blocks = mat.chunks / 16;
        let total_rbs = mat.padded_rows / 64;
        let threads = num_threads.max(1).min(total_rbs.max(1));
        let rbs_per_t = (total_rbs + threads - 1) / threads;

        std::thread::scope(|s| {
            let mut rem = out;
            for t in 0..threads {
                let rb0 = t * rbs_per_t;
                if rb0 >= total_rbs {
                    break;
                }
                let rb1 = (rb0 + rbs_per_t).min(total_rbs);
                let r0 = rb0 * 64;
                let r1 = (rb1 * 64).min(mat.rows);
                let (out_chunk, rest) = rem.split_at_mut(r1 - r0);
                rem = rest;
                s.spawn(move || unsafe {
                    let mut tmp = [0i64; 64];
                    for rb in rb0..rb1 {
                        let w_ptr = mat.data.as_ptr().add(rb * mat.chunks * 64);
                        let row_start = rb * 64;
                        let valid = (mat.rows - row_start).min(64);
                        let dst_off = row_start - r0;
                        if valid == 64 {
                            neon_impl::block64_tf_neon(
                                w_ptr,
                                x_codes,
                                x_shifts,
                                num_blocks,
                                out_chunk.as_mut_ptr().add(dst_off),
                            );
                        } else {
                            neon_impl::block64_tf_neon(
                                w_ptr,
                                x_codes,
                                x_shifts,
                                num_blocks,
                                tmp.as_mut_ptr(),
                            );
                            out_chunk[dst_off..dst_off + valid].copy_from_slice(&tmp[..valid]);
                        }
                    }
                });
            }
        });
    }
}

/// Bit-exact `permtf-1p-t1` (`act-t1`, 2.0 bpw W × 2.5 bpw A), auto-dispatched to Arm NEON on `aarch64`.
pub fn matvec_permtf_1p_t1(
    mat: &PermTf1pMatrix,
    x_syms: &[u16],
    x_shifts: &[u32],
    out: &mut [i64],
) {
    matvec_permtf_1p_t1_par(mat, x_syms, x_shifts, out, 1);
}

/// Multi-threaded bit-exact `permtf-1p-t1` (`act-t1`, 0 multiplies).
pub fn matvec_permtf_1p_t1_par(
    mat: &PermTf1pMatrix,
    x_syms: &[u16],
    x_shifts: &[u32],
    out: &mut [i64],
    num_threads: usize,
) {
    assert_eq!(mat.chunks % 16, 0, "chunks must be a multiple of 16");
    assert_eq!(x_syms.len(), mat.chunks);
    assert_eq!(x_shifts.len(), mat.chunks / 16);
    assert_eq!(out.len(), mat.rows);

    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = num_threads;
        matvec_permtf_1p_t1_scalar(mat, x_syms, x_shifts, out);
    }

    #[cfg(target_arch = "aarch64")]
    {
        let num_blocks = mat.chunks / 16;
        let total_rbs = mat.padded_rows / 64;
        let threads = num_threads.max(1).min(total_rbs.max(1));
        let rbs_per_t = (total_rbs + threads - 1) / threads;

        std::thread::scope(|s| {
            let mut rem = out;
            for t in 0..threads {
                let rb0 = t * rbs_per_t;
                if rb0 >= total_rbs {
                    break;
                }
                let rb1 = (rb0 + rbs_per_t).min(total_rbs);
                let r0 = rb0 * 64;
                let r1 = (rb1 * 64).min(mat.rows);
                let (out_chunk, rest) = rem.split_at_mut(r1 - r0);
                rem = rest;
                s.spawn(move || unsafe {
                    let mut tmp = [0i64; 64];
                    for rb in rb0..rb1 {
                        let w_ptr = mat.data.as_ptr().add(rb * mat.chunks * 64);
                        let row_start = rb * 64;
                        let valid = (mat.rows - row_start).min(64);
                        let dst_off = row_start - r0;
                        if valid == 64 {
                            neon_impl::block64_t1_neon(
                                w_ptr,
                                x_syms,
                                x_shifts,
                                num_blocks,
                                out_chunk.as_mut_ptr().add(dst_off),
                            );
                        } else {
                            neon_impl::block64_t1_neon(
                                w_ptr,
                                x_syms,
                                x_shifts,
                                num_blocks,
                                tmp.as_mut_ptr(),
                            );
                            out_chunk[dst_off..dst_off + valid].copy_from_slice(&tmp[..valid]);
                        }
                    }
                });
            }
        });
    }
}

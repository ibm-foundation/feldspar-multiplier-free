// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Bit-packed 0-float / 0-multiply Code × Code Arm NEON (`vqtbl2q_s8`) GEMV kernels for
//! `H-Twist` (`Td-h2`, `Td-h3`, `Td-h4`), closing the `(H-Twist × 0-float coded-activation)`
//! cell of the Codebook × Substrate 2×2 matrix.
//!
//! Algebraic & hardware properties:
//! - Uses the universal `49 × 32` (`1,568 B`) [`HTwistCdpTable`] — 4× smaller than `fspec3`'s
//!   `49 × 128` `CdpTable` — where every entry satisfies `half ∈ [-4, +4]`.
//! - Every `(twist, nibble)` lookup resolves in a single 2-register NEON `vqtbl2q_s8` (sign
//!   included, zero weight-octave shift!).
//! - Bit-packed 64-row block-major layout streams **exact native weight rate** with ZERO bloat:
//!   - `K = 2` (`Td-h2`): `72 B` / 64-row chunk = **`2.25 bpw`** (`64 B` nibble pairs + `8 B` twist bits)
//!   - `K = 3` (`Td-h3`): `104 B` / 64-row chunk = **`3.25 bpw`** (`64 B` nib01 + `32 B` nib2 + `8 B` twist)
//!   - `K = 4` (`Td-h4`): `136 B` / 64-row chunk = **`4.25 bpw`** (`64 B` nib01 + `64 B` nib23 + `8 B` twist)
//! - Horner nibble accumulation stays inside signed `i8` (`|S| <= 12 / 28 / 60 <= 127` for `K=2/3/4`),
//!   widening cleanly into `i16 -> i32 -> i64` with **bit-exact** `i64` parity against
//!   [`twindragon_core::matvec_htwist_ref`].

use twindragon_core::{
    CdpTable, CodedNumeral, CodedTerm, HTwistCdpTable, HTwistSymbol,
};

use crate::coded_kernels::{build_plans_for_terms_with_table, CdpTilePlan};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

/// Exact byte stride of one 64-row chunk in [`HTwistCodedMatrix`] for `k_bits ∈ {2, 3, 4}`.
#[inline]
pub const fn htwist_coded_chunk_bytes(k_bits: u8) -> usize {
    match k_bits {
        2 => 72,  // 64 B (h0 | h1<<4) + 8 B twist bits -> 2.25 bpw
        3 => 104, // 64 B (h0 | h1<<4) + 32 B (h2[0..32] | h2[32..64]<<4) + 8 B twist -> 3.25 bpw
        4 => 136, // 64 B (h0 | h1<<4) + 64 B (h2 | h3<<4) + 8 B twist -> 4.25 bpw
        _ => panic!("htwist_coded_chunk_bytes supports k_bits in 2..=4"),
    }
}

/// Pack a row-major slice of `HTwistSymbol`s (`rows * chunks`) into 64-row block-major bit-packed
/// bytes (`[n_blocks][chunks][chunk_bytes]`).
pub fn pack_htwist_coded_blocks(
    symbols: &[HTwistSymbol],
    rows: usize,
    chunks: usize,
    k_bits: u8,
) -> Vec<u8> {
    assert_eq!(symbols.len(), rows * chunks);
    assert!((2..=4).contains(&k_bits), "k_bits must be 2, 3, or 4");
    let n_blocks = (rows + 63) / 64;
    let cbytes = htwist_coded_chunk_bytes(k_bits);
    let block_stride = chunks * cbytes;
    let mut code = vec![0u8; n_blocks * block_stride];

    for b in 0..n_blocks {
        let r0 = b * 64;
        let hi = (rows - r0).min(64);
        let blk = &mut code[b * block_stride..(b + 1) * block_stride];
        for c in 0..chunks {
            let dst = &mut blk[c * cbytes..(c + 1) * cbytes];
            let tw_off = cbytes - 8;
            for lane in 0..hi {
                let sym = symbols[(r0 + lane) * chunks + c];
                debug_assert_eq!(sym.k_bits, k_bits);
                dst[lane] = (sym.nibs[0] & 0x0F) | ((sym.nibs[1] & 0x0F) << 4);
                match k_bits {
                    2 => {}
                    3 => {
                        let n2 = sym.nibs[2] & 0x0F;
                        if lane < 32 {
                            dst[64 + lane] |= n2;
                        } else {
                            dst[64 + (lane - 32)] |= n2 << 4;
                        }
                    }
                    4 => {
                        dst[64 + lane] = (sym.nibs[2] & 0x0F) | ((sym.nibs[3] & 0x0F) << 4);
                    }
                    _ => unreachable!(),
                }
                if (sym.twist & 1) != 0 {
                    dst[tw_off + (lane >> 3)] |= 1u8 << (lane & 7);
                }
            }
        }
    }
    code
}

/// 64-row block-major bit-packed 0-float Code × Code matrix for `H-Twist` (`Td-h2`, `Td-h3`, `Td-h4`).
#[derive(Clone)]
pub struct HTwistCodedMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub n_blocks: usize,
    pub k_bits: u8,
    pub chunk_bytes: usize,
    pub table: HTwistCdpTable,
    plan_table: CdpTable,
    pub code: Vec<u8>,
}

impl HTwistCodedMatrix {
    /// Pack row-major `HTwistSymbol`s (`rows * chunks`) into exact native-rate 64-row blocks.
    pub fn from_symbols(symbols: &[HTwistSymbol], rows: usize, chunks: usize, k_bits: u8) -> Self {
        let code = pack_htwist_coded_blocks(symbols, rows, chunks, k_bits);
        Self {
            rows,
            chunks,
            n_blocks: (rows + 63) / 64,
            k_bits,
            chunk_bytes: htwist_coded_chunk_bytes(k_bits),
            table: HTwistCdpTable::build(),
            plan_table: CdpTable::build(0),
            code,
        }
    }

    /// Resident weight bytes per scalar weight (`2.25 / 8`, `3.25 / 8`, `4.25 / 8`).
    #[inline]
    pub fn weight_bytes_per_weight(&self) -> f64 {
        (self.chunk_bytes as f64) / (64.0 * 4.0)
    }

    /// Build `CdpTilePlan`s for a `CodedTerm` activation vector (100% overflow-safe for `K=2..=4`).
    pub fn build_term_plans(&self, terms: &[CodedTerm]) -> Result<Vec<CdpTilePlan>, &'static str> {
        build_plans_for_terms_with_table(&self.plan_table, terms, self.chunks)
    }

    /// Single-threaded bit-exact 0-float Code × Code GEMV with `CodedTerm` activations.
    pub fn gemv_terms(&self, terms: &[CodedTerm], out: &mut [i64]) -> Result<(), &'static str> {
        self.gemv_terms_par(terms, out, 1)
    }

    /// Multi-threaded bit-exact 0-float Code × Code GEMV with `CodedTerm` activations.
    pub fn gemv_terms_par(
        &self,
        terms: &[CodedTerm],
        out: &mut [i64],
        num_threads: usize,
    ) -> Result<(), &'static str> {
        assert_eq!(out.len(), self.rows);
        let plans = self.build_term_plans(terms)?;
        self.run_plans_par(&plans, out, num_threads);
        Ok(())
    }

    /// Multi-threaded bit-exact 0-float Code × Code GEMV with 1-term `CodedNumeral` slice.
    pub fn gemv_coded_par(
        &self,
        x: &[CodedNumeral],
        out: &mut [i64],
        num_threads: usize,
    ) -> Result<(), &'static str> {
        if x.len() != self.chunks {
            return Err("HTwistCodedMatrix::gemv_coded_par length mismatch");
        }
        let mut terms = Vec::with_capacity(self.chunks);
        for (c, &num) in x.iter().enumerate() {
            if !num.is_zero {
                terms.push(CodedTerm {
                    chunk: c as u32,
                    numeral: num,
                });
            }
        }
        self.gemv_terms_par(&terms, out, num_threads)
    }

    fn run_plans_par(&self, plans: &[CdpTilePlan], out: &mut [i64], num_threads: usize) {
        let block_stride = self.chunks * self.chunk_bytes;
        let threads = num_threads.max(1).min(self.n_blocks.max(1));
        if threads == 1 || self.n_blocks <= 1 {
            for b in 0..self.n_blocks {
                let first = b * 64;
                let hi = (self.rows - first).min(64);
                let blk = &self.code[b * block_stride..(b + 1) * block_stride];
                run_htwist_block_with_plans_overwrite(
                    blk,
                    self.k_bits,
                    plans,
                    &self.table,
                    &mut out[first..first + hi],
                    hi,
                );
            }
            return;
        }
        crate::pool::parallel_for_mut(out, 64, threads, |r0, r1, out_chunk| {
            debug_assert_eq!(r0 % 64, 0);
            let b0 = r0 / 64;
            let b1 = (r1 + 63) / 64;
            for b in b0..b1 {
                let local_off = (b - b0) * 64;
                let hi = (r1 - b * 64).min(64);
                let blk = &self.code[b * block_stride..(b + 1) * block_stride];
                run_htwist_block_with_plans_overwrite(
                    blk,
                    self.k_bits,
                    plans,
                    &self.table,
                    &mut out_chunk[local_off..local_off + hi],
                    hi,
                );
            }
        });
    }
}

/// Execute a raw 64-row H-Twist block against ONE `CdpTilePlan`, OVERWRITING `out_blk[..live_rows]`.
#[inline]
pub fn run_htwist_block_single_plan_overwrite(
    blk: &[u8],
    k_bits: u8,
    plan: &CdpTilePlan,
    table: &HTwistCdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    run_htwist_block_mode::<true>(blk, k_bits, plan, table, out_blk, live_rows);
}

/// Execute a raw 64-row H-Twist block against a slice of `CdpTilePlan`s, OVERWRITING `out_blk[..live_rows]`.
#[inline]
pub fn run_htwist_block_with_plans_overwrite(
    blk: &[u8],
    k_bits: u8,
    plans: &[CdpTilePlan],
    table: &HTwistCdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    if plans.is_empty() {
        out_blk[..live_rows].fill(0);
        return;
    }
    run_htwist_block_mode::<true>(blk, k_bits, &plans[0], table, out_blk, live_rows);
    for plan in &plans[1..] {
        run_htwist_block_mode::<false>(blk, k_bits, plan, table, out_blk, live_rows);
    }
}

/// Execute a 32-row half (`half_idx ∈ {0, 1}`) of a raw 64-row H-Twist block against ONE plan,
/// OVERWRITING `out_half[..live_rows]`.
#[inline]
pub fn run_htwist_half_block_single_plan_overwrite(
    blk: &[u8],
    k_bits: u8,
    half_idx: usize,
    plan: &CdpTilePlan,
    table: &HTwistCdpTable,
    out_half: &mut [i64],
    live_rows: usize,
) {
    debug_assert!(half_idx <= 1 && live_rows <= 32);
    run_htwist_half_block_mode::<true>(blk, k_bits, half_idx, plan, table, out_half, live_rows);
}

/// Execute a 32-row half (`half_idx ∈ {0, 1}`) against `plans`, OVERWRITING `out_half[..live_rows]`.
#[inline]
pub fn run_htwist_half_block_with_plans_overwrite(
    blk: &[u8],
    k_bits: u8,
    half_idx: usize,
    plans: &[CdpTilePlan],
    table: &HTwistCdpTable,
    out_half: &mut [i64],
    live_rows: usize,
) {
    debug_assert!(half_idx <= 1 && live_rows <= 32);
    if plans.is_empty() {
        out_half[..live_rows].fill(0);
        return;
    }
    run_htwist_half_block_mode::<true>(blk, k_bits, half_idx, &plans[0], table, out_half, live_rows);
    for plan in &plans[1..] {
        run_htwist_half_block_mode::<false>(blk, k_bits, half_idx, plan, table, out_half, live_rows);
    }
}

#[inline]
fn run_htwist_block_mode<const OVERWRITE: bool>(
    blk: &[u8],
    k_bits: u8,
    plan: &CdpTilePlan,
    table: &HTwistCdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    if live_rows == 0 {
        return;
    }
    if plan.n_groups() == 0 {
        if OVERWRITE {
            out_blk[..live_rows].fill(0);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        match k_bits {
            2 => htwist_block_neon::<2, OVERWRITE>(blk, plan, table, out_blk, live_rows),
            3 => htwist_block_neon::<3, OVERWRITE>(blk, plan, table, out_blk, live_rows),
            4 => htwist_block_neon::<4, OVERWRITE>(blk, plan, table, out_blk, live_rows),
            _ => unreachable!(),
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    run_htwist_block_scalar::<OVERWRITE>(blk, k_bits, 0, plan, table, out_blk, live_rows);
}

#[inline]
fn run_htwist_half_block_mode<const OVERWRITE: bool>(
    blk: &[u8],
    k_bits: u8,
    half_idx: usize,
    plan: &CdpTilePlan,
    table: &HTwistCdpTable,
    out_half: &mut [i64],
    live_rows: usize,
) {
    if live_rows == 0 {
        return;
    }
    if plan.n_groups() == 0 {
        if OVERWRITE {
            out_half[..live_rows].fill(0);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        match (k_bits, half_idx) {
            (2, 0) => htwist_half_block_neon::<2, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
            (2, 1) => htwist_half_block_neon::<2, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
            (3, 0) => htwist_half_block_neon::<3, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
            (3, 1) => htwist_half_block_neon::<3, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
            (4, 0) => htwist_half_block_neon::<4, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
            (4, 1) => htwist_half_block_neon::<4, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
            _ => unreachable!(),
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    run_htwist_block_scalar::<OVERWRITE>(
        blk,
        k_bits,
        half_idx * 32,
        plan,
        table,
        out_half,
        live_rows,
    );
}

#[cfg(not(target_arch = "aarch64"))]
fn run_htwist_block_scalar<const OVERWRITE: bool>(
    code: &[u8],
    k_bits: u8,
    row_off: usize,
    plan: &CdpTilePlan,
    table: &HTwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let cbytes = htwist_coded_chunk_bytes(k_bits);
    let tw_off = cbytes - 8;
    let mut tot = [0i64; 64];
    let mut a32 = [0i32; 64];
    let mut octave = 0u32;
    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let n_groups = plan.n_groups();

    for gi in 0..=n_groups {
        let last = gi == n_groups;
        if gi > 0 && (last || plan.group_flush(gi)) {
            let sh = octave + 1;
            for r in 0..live_rows {
                tot[r] += (a32[r] as i64) << sh;
                a32[r] = 0;
            }
        }
        if last {
            break;
        }
        let e = plan.group_octave(gi) as u32;
        if gi > 0 && !plan.group_flush(gi) {
            let gap = octave - e;
            for r in 0..live_rows {
                a32[r] <<= gap;
            }
        }
        octave = e;
        for i in plan.group_first(gi)..plan.group_end(gi) {
            let c = unsafe { *col_ptr.add(i) } as usize;
            let row = unsafe { *row_ptr.add(i) } as usize;
            let cj = &code[c * cbytes..(c + 1) * cbytes];
            let tab = &table.half[row];
            for r in 0..live_rows {
                let lane = row_off + r;
                let tw = ((cj[tw_off + (lane >> 3)] >> (lane & 7)) & 1) as usize;
                let tw_base = tw << 4;
                let b01 = cj[lane];
                let p0 = tab[tw_base | ((b01 & 0x0F) as usize)] as i32;
                let p1 = tab[tw_base | ((b01 >> 4) as usize)] as i32;
                let s = match k_bits {
                    2 => p0 + (p1 << 1),
                    3 => {
                        let b2 = cj[64 + (lane & 31)];
                        let n2 = if lane < 32 { b2 & 0x0F } else { b2 >> 4 };
                        let p2 = tab[tw_base | (n2 as usize)] as i32;
                        p0 + (p1 << 1) + (p2 << 2)
                    }
                    4 => {
                        let b23 = cj[64 + lane];
                        let p2 = tab[tw_base | ((b23 & 0x0F) as usize)] as i32;
                        let p3 = tab[tw_base | ((b23 >> 4) as usize)] as i32;
                        p0 + (p1 << 1) + (p2 << 2) + (p3 << 3)
                    }
                    _ => unreachable!(),
                };
                a32[r] += s;
            }
        }
    }
    if OVERWRITE {
        acc[..live_rows].copy_from_slice(&tot[..live_rows]);
    } else {
        for r in 0..live_rows {
            acc[r] += tot[r];
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn finish_no_flush_neon<const Q: usize, const OVERWRITE: bool>(
    a32: &[int32x4_t; Q],
    by: int64x2_t,
    acc: &mut [i64],
    live_rows: usize,
) {
    let n_rows = Q * 4;
    if live_rows == n_rows {
        let aptr = acc.as_mut_ptr();
        for q in 0..Q {
            let lo = vshlq_s64(vmovl_s32(vget_low_s32(a32[q])), by);
            let hi = vshlq_s64(vmovl_high_s32(a32[q]), by);
            let p = aptr.add(4 * q);
            if OVERWRITE {
                vst1q_s64(p, lo);
                vst1q_s64(p.add(2), hi);
            } else {
                vst1q_s64(p, vaddq_s64(vld1q_s64(p), lo));
                vst1q_s64(p.add(2), vaddq_s64(vld1q_s64(p.add(2)), hi));
            }
        }
    } else {
        let mut tmp = [0i64; 64];
        for q in 0..Q {
            let lo = vshlq_s64(vmovl_s32(vget_low_s32(a32[q])), by);
            let hi = vshlq_s64(vmovl_high_s32(a32[q]), by);
            let p = tmp.as_mut_ptr().add(4 * q);
            vst1q_s64(p, lo);
            vst1q_s64(p.add(2), hi);
        }
        if OVERWRITE {
            acc[..live_rows].copy_from_slice(&tmp[..live_rows]);
        } else {
            for r in 0..live_rows {
                acc[r] += tmp[r];
            }
        }
    }
}

/// Bit-exact 64-row block NEON `vqtbl2q_s8` kernel for `H-Twist` (`K ∈ {2, 3, 4}`).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn htwist_block_neon<const K: u8, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    table: &HTwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    // Max per-term |S| is 12 (K=2), 28 (K=3), 60 (K=4) => 512 * 60 = 30720 <= 32767.
    const DRAIN: usize = 512;
    let cbytes = htwist_coded_chunk_bytes(K);
    let tw_off = cbytes - 8;

    let nib_mask = vdupq_n_u8(0x0F);
    let tw_bit = vdupq_n_u8(0x10);
    let bit_mask: uint8x16_t = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
    let sel0: uint8x16_t = vld1q_u8([0u8, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1].as_ptr());
    let sel1: uint8x16_t = vld1q_u8([2u8, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3].as_ptr());
    let sel2: uint8x16_t = vld1q_u8([4u8, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5].as_ptr());
    let sel3: uint8x16_t = vld1q_u8([6u8, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7].as_ptr());

    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [vdupq_n_s32(0); 16];
    let mut octave = 0u32;
    let mut tot = std::mem::MaybeUninit::<[i64; 64]>::uninit();
    let mut flushed = false;
    let has_flush = plan.has_flush();
    let n_groups = plan.n_groups();

    for gi in 0..n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush(gi) {
                let by = vdupq_n_s64((octave + 1) as i64);
                let tbase = tot.as_mut_ptr() as *mut i64;
                for q in 0..16 {
                    let tptr = tbase.add(4 * q);
                    let lo = vshlq_s64(vmovl_s32(vget_low_s32(a32[q])), by);
                    let hi = vshlq_s64(vmovl_high_s32(a32[q]), by);
                    if flushed {
                        vst1q_s64(tptr, vaddq_s64(vld1q_s64(tptr), lo));
                        vst1q_s64(tptr.add(2), vaddq_s64(vld1q_s64(tptr.add(2)), hi));
                    } else {
                        vst1q_s64(tptr, lo);
                        vst1q_s64(tptr.add(2), hi);
                    }
                    a32[q] = vdupq_n_s32(0);
                }
                flushed = true;
            } else {
                let e = plan.group_octave(gi) as u32;
                let gap = vdupq_n_s32((octave - e) as i32);
                for q in 0..16 {
                    a32[q] = vshlq_s32(a32[q], gap);
                }
            }
        }
        octave = plan.group_octave(gi) as u32;

        let i1 = plan.group_end(gi);
        let mut i0 = plan.group_first(gi);
        while i0 < i1 {
            let stop = (i0 + DRAIN).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;
            let mut b4 = b0;
            let mut b5 = b0;
            let mut b6 = b0;
            let mut b7 = b0;

            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let cj = code.as_ptr().add(col * cbytes);
                let tab = vld1q_s8_x2(table.half.get_unchecked(row).as_ptr());
                let t8 = vld1_u8(cj.add(tw_off));
                let t16 = vcombine_u8(t8, t8);

                if K == 2 {
                    macro_rules! step_k2 {
                        ($lo:ident, $hi:ident, $off:expr, $sel:ident) => {{
                            let tm = vandq_u8(vtstq_u8(vqtbl1q_u8(t16, $sel), bit_mask), tw_bit);
                            let b01 = vld1q_u8(cj.add($off));
                            let p0 = vqtbl2q_s8(tab, vorrq_u8(vandq_u8(b01, nib_mask), tm));
                            let p1 = vqtbl2q_s8(tab, vorrq_u8(vshrq_n_u8(b01, 4), tm));
                            let s = vaddq_s8(p0, vshlq_n_s8(p1, 1));
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    step_k2!(b0, b1, 0, sel0);
                    step_k2!(b2, b3, 16, sel1);
                    step_k2!(b4, b5, 32, sel2);
                    step_k2!(b6, b7, 48, sel3);
                } else if K == 3 {
                    let b2_a = vld1q_u8(cj.add(64));
                    let b2_b = vld1q_u8(cj.add(80));
                    macro_rules! step_k3 {
                        ($lo:ident, $hi:ident, $off:expr, $sel:ident, $n2:expr) => {{
                            let tm = vandq_u8(vtstq_u8(vqtbl1q_u8(t16, $sel), bit_mask), tw_bit);
                            let b01 = vld1q_u8(cj.add($off));
                            let p0 = vqtbl2q_s8(tab, vorrq_u8(vandq_u8(b01, nib_mask), tm));
                            let p1 = vqtbl2q_s8(tab, vorrq_u8(vshrq_n_u8(b01, 4), tm));
                            let p2 = vqtbl2q_s8(tab, vorrq_u8($n2, tm));
                            let s12 = vaddq_s8(p1, vshlq_n_s8(p2, 1));
                            let s = vaddq_s8(p0, vshlq_n_s8(s12, 1));
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    step_k3!(b0, b1, 0, sel0, vandq_u8(b2_a, nib_mask));
                    step_k3!(b2, b3, 16, sel1, vandq_u8(b2_b, nib_mask));
                    step_k3!(b4, b5, 32, sel2, vshrq_n_u8(b2_a, 4));
                    step_k3!(b6, b7, 48, sel3, vshrq_n_u8(b2_b, 4));
                } else {
                    macro_rules! step_k4 {
                        ($lo:ident, $hi:ident, $off:expr, $sel:ident) => {{
                            let tm = vandq_u8(vtstq_u8(vqtbl1q_u8(t16, $sel), bit_mask), tw_bit);
                            let b01 = vld1q_u8(cj.add($off));
                            let b23 = vld1q_u8(cj.add(64 + $off));
                            let p0 = vqtbl2q_s8(tab, vorrq_u8(vandq_u8(b01, nib_mask), tm));
                            let p1 = vqtbl2q_s8(tab, vorrq_u8(vshrq_n_u8(b01, 4), tm));
                            let p2 = vqtbl2q_s8(tab, vorrq_u8(vandq_u8(b23, nib_mask), tm));
                            let p3 = vqtbl2q_s8(tab, vorrq_u8(vshrq_n_u8(b23, 4), tm));
                            let s23 = vaddq_s8(p2, vshlq_n_s8(p3, 1));
                            let s123 = vaddq_s8(p1, vshlq_n_s8(s23, 1));
                            let s = vaddq_s8(p0, vshlq_n_s8(s123, 1));
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    step_k4!(b0, b1, 0, sel0);
                    step_k4!(b2, b3, 16, sel1);
                    step_k4!(b4, b5, 32, sel2);
                    step_k4!(b6, b7, 48, sel3);
                }
            }

            let a16 = [b0, b1, b2, b3, b4, b5, b6, b7];
            for h in 0..8 {
                a32[2 * h] = vaddw_s16(a32[2 * h], vget_low_s16(a16[h]));
                a32[2 * h + 1] = vaddw_high_s16(a32[2 * h + 1], a16[h]);
            }
            i0 = stop;
        }
    }

    let by = vdupq_n_s64((octave + 1) as i64);
    if !flushed {
        finish_no_flush_neon::<16, OVERWRITE>(&a32, by, acc, live_rows);
    } else {
        let tbase = tot.as_mut_ptr() as *mut i64;
        for q in 0..16 {
            let tptr = tbase.add(4 * q);
            let lo = vshlq_s64(vmovl_s32(vget_low_s32(a32[q])), by);
            let hi = vshlq_s64(vmovl_high_s32(a32[q]), by);
            vst1q_s64(tptr, vaddq_s64(vld1q_s64(tptr), lo));
            vst1q_s64(tptr.add(2), vaddq_s64(vld1q_s64(tptr.add(2)), hi));
        }
        let tot_ref = tot.assume_init_ref();
        if OVERWRITE {
            acc[..live_rows].copy_from_slice(&tot_ref[..live_rows]);
        } else {
            for r in 0..live_rows {
                acc[r] += tot_ref[r];
            }
        }
    }
}

/// Bit-exact 32-row half-block NEON `vqtbl2q_s8` kernel for `H-Twist` (`K ∈ {2, 3, 4}`, `HALF ∈ {0, 1}`).
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn htwist_half_block_neon<const K: u8, const HALF: usize, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    table: &HTwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    const DRAIN: usize = 512;
    let cbytes = htwist_coded_chunk_bytes(K);
    let tw_off = cbytes - 8;
    let row_off = HALF * 32;

    let nib_mask = vdupq_n_u8(0x0F);
    let tw_bit = vdupq_n_u8(0x10);
    let bit_mask: uint8x16_t = vld1q_u8([1u8, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128].as_ptr());
    let sel_a: uint8x16_t = if HALF == 0 {
        vld1q_u8([0u8, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1].as_ptr())
    } else {
        vld1q_u8([4u8, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5].as_ptr())
    };
    let sel_b: uint8x16_t = if HALF == 0 {
        vld1q_u8([2u8, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3].as_ptr())
    } else {
        vld1q_u8([6u8, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7].as_ptr())
    };

    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [vdupq_n_s32(0); 8];
    let mut octave = 0u32;
    let mut tot = std::mem::MaybeUninit::<[i64; 32]>::uninit();
    let mut flushed = false;
    let has_flush = plan.has_flush();
    let n_groups = plan.n_groups();

    for gi in 0..n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush(gi) {
                let by = vdupq_n_s64((octave + 1) as i64);
                let tbase = tot.as_mut_ptr() as *mut i64;
                for q in 0..8 {
                    let tptr = tbase.add(4 * q);
                    let lo = vshlq_s64(vmovl_s32(vget_low_s32(a32[q])), by);
                    let hi = vshlq_s64(vmovl_high_s32(a32[q]), by);
                    if flushed {
                        vst1q_s64(tptr, vaddq_s64(vld1q_s64(tptr), lo));
                        vst1q_s64(tptr.add(2), vaddq_s64(vld1q_s64(tptr.add(2)), hi));
                    } else {
                        vst1q_s64(tptr, lo);
                        vst1q_s64(tptr.add(2), hi);
                    }
                    a32[q] = vdupq_n_s32(0);
                }
                flushed = true;
            } else {
                let e = plan.group_octave(gi) as u32;
                let gap = vdupq_n_s32((octave - e) as i32);
                for q in 0..8 {
                    a32[q] = vshlq_s32(a32[q], gap);
                }
            }
        }
        octave = plan.group_octave(gi) as u32;

        let i1 = plan.group_end(gi);
        let mut i0 = plan.group_first(gi);
        while i0 < i1 {
            let stop = (i0 + DRAIN).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;

            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let cj = code.as_ptr().add(col * cbytes);
                let tab = vld1q_s8_x2(table.half.get_unchecked(row).as_ptr());
                let t8 = vld1_u8(cj.add(tw_off));
                let t16 = vcombine_u8(t8, t8);

                if K == 2 {
                    macro_rules! step_k2 {
                        ($lo:ident, $hi:ident, $off:expr, $sel:ident) => {{
                            let tm = vandq_u8(vtstq_u8(vqtbl1q_u8(t16, $sel), bit_mask), tw_bit);
                            let b01 = vld1q_u8(cj.add($off));
                            let p0 = vqtbl2q_s8(tab, vorrq_u8(vandq_u8(b01, nib_mask), tm));
                            let p1 = vqtbl2q_s8(tab, vorrq_u8(vshrq_n_u8(b01, 4), tm));
                            let s = vaddq_s8(p0, vshlq_n_s8(p1, 1));
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    step_k2!(b0, b1, row_off, sel_a);
                    step_k2!(b2, b3, row_off + 16, sel_b);
                } else if K == 3 {
                    let b2_a = vld1q_u8(cj.add(64));
                    let b2_b = vld1q_u8(cj.add(80));
                    let n2_a = if HALF == 0 { vandq_u8(b2_a, nib_mask) } else { vshrq_n_u8(b2_a, 4) };
                    let n2_b = if HALF == 0 { vandq_u8(b2_b, nib_mask) } else { vshrq_n_u8(b2_b, 4) };
                    macro_rules! step_k3 {
                        ($lo:ident, $hi:ident, $off:expr, $sel:ident, $n2:ident) => {{
                            let tm = vandq_u8(vtstq_u8(vqtbl1q_u8(t16, $sel), bit_mask), tw_bit);
                            let b01 = vld1q_u8(cj.add($off));
                            let p0 = vqtbl2q_s8(tab, vorrq_u8(vandq_u8(b01, nib_mask), tm));
                            let p1 = vqtbl2q_s8(tab, vorrq_u8(vshrq_n_u8(b01, 4), tm));
                            let p2 = vqtbl2q_s8(tab, vorrq_u8($n2, tm));
                            let s12 = vaddq_s8(p1, vshlq_n_s8(p2, 1));
                            let s = vaddq_s8(p0, vshlq_n_s8(s12, 1));
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    step_k3!(b0, b1, row_off, sel_a, n2_a);
                    step_k3!(b2, b3, row_off + 16, sel_b, n2_b);
                } else {
                    macro_rules! step_k4 {
                        ($lo:ident, $hi:ident, $off:expr, $sel:ident) => {{
                            let tm = vandq_u8(vtstq_u8(vqtbl1q_u8(t16, $sel), bit_mask), tw_bit);
                            let b01 = vld1q_u8(cj.add($off));
                            let b23 = vld1q_u8(cj.add(64 + $off));
                            let p0 = vqtbl2q_s8(tab, vorrq_u8(vandq_u8(b01, nib_mask), tm));
                            let p1 = vqtbl2q_s8(tab, vorrq_u8(vshrq_n_u8(b01, 4), tm));
                            let p2 = vqtbl2q_s8(tab, vorrq_u8(vandq_u8(b23, nib_mask), tm));
                            let p3 = vqtbl2q_s8(tab, vorrq_u8(vshrq_n_u8(b23, 4), tm));
                            let s23 = vaddq_s8(p2, vshlq_n_s8(p3, 1));
                            let s123 = vaddq_s8(p1, vshlq_n_s8(s23, 1));
                            let s = vaddq_s8(p0, vshlq_n_s8(s123, 1));
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    step_k4!(b0, b1, row_off, sel_a);
                    step_k4!(b2, b3, row_off + 16, sel_b);
                }
            }

            let a16 = [b0, b1, b2, b3];
            for h in 0..4 {
                a32[2 * h] = vaddw_s16(a32[2 * h], vget_low_s16(a16[h]));
                a32[2 * h + 1] = vaddw_high_s16(a32[2 * h + 1], a16[h]);
            }
            i0 = stop;
        }
    }

    let by = vdupq_n_s64((octave + 1) as i64);
    if !flushed {
        finish_no_flush_neon::<8, OVERWRITE>(&a32, by, acc, live_rows);
    } else {
        let tbase = tot.as_mut_ptr() as *mut i64;
        for q in 0..8 {
            let tptr = tbase.add(4 * q);
            let lo = vshlq_s64(vmovl_s32(vget_low_s32(a32[q])), by);
            let hi = vshlq_s64(vmovl_high_s32(a32[q]), by);
            vst1q_s64(tptr, vaddq_s64(vld1q_s64(tptr), lo));
            vst1q_s64(tptr.add(2), vaddq_s64(vld1q_s64(tptr.add(2)), hi));
        }
        let tot_ref = tot.assume_init_ref();
        if OVERWRITE {
            acc[..live_rows].copy_from_slice(&tot_ref[..live_rows]);
        } else {
            for r in 0..live_rows {
                acc[r] += tot_ref[r];
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use twindragon_core::{emit_terms, matvec_htwist_ref, terms_to_vector, EmitRule};

    fn rand_htwist_syms(rows: usize, chunks: usize, k_bits: u8, seed: u64) -> Vec<HTwistSymbol> {
        let mut s = seed;
        let mut out = Vec::with_capacity(rows * chunks);
        for _ in 0..(rows * chunks) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let twist = ((s >> 60) & 1) as u8;
            let mut nibs = [0u8; 5];
            for k in 0..(k_bits as usize) {
                nibs[k] = ((s >> (32 + 4 * k)) & 0xF) as u8;
            }
            out.push(HTwistSymbol {
                twist,
                k_bits,
                nibs,
            });
        }
        out
    }

    #[test]
    fn verify_htwist_coded_neon_bit_exact_k2_k3_k4() {
        for k_bits in [2u8, 3u8, 4u8] {
            for &(rows, chunks) in &[(64usize, 32usize), (77, 130), (131, 310)] {
                let syms = rand_htwist_syms(rows, chunks, k_bits, 0x9E37_79B9u64 + k_bits as u64);
                let mat = HTwistCodedMatrix::from_symbols(&syms, rows, chunks, k_bits);
                assert!(
                    (mat.weight_bytes_per_weight() * 8.0 - (k_bits as f64 + 0.25)).abs() < 1e-12
                );

                // Multi-term coded activation spanning wide dynamic range (exercises octave shifts + flush)
                let mut raw_sum = vec![0i64; chunks * 4];
                for (i, v) in raw_sum.iter_mut().enumerate() {
                    let base = ((i as i64 * 7919) % 1000) - 500;
                    *v = if i % 29 == 0 { base << 14 } else { base };
                }
                let emitted = emit_terms(
                    &raw_sum,
                    EmitRule {
                        max_terms: 3,
                        window: 16,
                    },
                )
                .unwrap();
                let x_vec = terms_to_vector(&emitted.terms, chunks);
                let mut ref_out = vec![0i64; rows];
                matvec_htwist_ref(&syms, rows, chunks, &x_vec, &mut ref_out);

                let mut got_st = vec![0i64; rows];
                mat.gemv_terms(&emitted.terms, &mut got_st).unwrap();
                assert_eq!(got_st, ref_out, "HTwistCoded st mismatch K={k_bits} {rows}x{chunks}");

                let mut got_par = vec![0i64; rows];
                mat.gemv_terms_par(&emitted.terms, &mut got_par, 4).unwrap();
                assert_eq!(got_par, ref_out, "HTwistCoded par mismatch K={k_bits} {rows}x{chunks}");

                // Verify full-block and 32-row half-block overwrite entry points
                let plans = mat.build_term_plans(&emitted.terms).unwrap();
                let block_stride = chunks * mat.chunk_bytes;
                for b in 0..mat.n_blocks {
                    let first = b * 64;
                    let hi = (rows - first).min(64);
                    let blk = &mat.code[b * block_stride..(b + 1) * block_stride];
                    let mut ov = [0x1234_5678i64; 64];
                    run_htwist_block_with_plans_overwrite(
                        blk,
                        k_bits,
                        &plans,
                        &mat.table,
                        &mut ov[..hi],
                        hi,
                    );
                    assert_eq!(&ov[..hi], &ref_out[first..first + hi]);

                    let hi0 = hi.min(32);
                    let mut ov0 = [-999i64; 32];
                    run_htwist_half_block_with_plans_overwrite(
                        blk,
                        k_bits,
                        0,
                        &plans,
                        &mat.table,
                        &mut ov0[..hi0],
                        hi0,
                    );
                    assert_eq!(&ov0[..hi0], &ref_out[first..first + hi0]);

                    if hi > 32 {
                        let hi1 = hi - 32;
                        let mut ov1 = [777i64; 32];
                        run_htwist_half_block_with_plans_overwrite(
                            blk,
                            k_bits,
                            1,
                            &plans,
                            &mat.table,
                            &mut ov1[..hi1],
                            hi1,
                        );
                        assert_eq!(&ov1[..hi1], &ref_out[first + 32..first + 32 + hi1]);
                    }
                }
            }
        }
    }
}

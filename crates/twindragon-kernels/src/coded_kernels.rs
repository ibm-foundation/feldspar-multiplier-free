// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Multiplier-free Code × Code Arm NEON (`vqtbl`) GEMV/GEMM kernels and In-Codebook Attention
//! Matchers (`CodedKeyStore` for `Q·K` and `CodedValueStore` for `A·V`), ported from
//! `feldspar-refresh` (`coded_permute.h`, `coded_block_neon.h`, `coded_keys.h`) into pure Rust.
//!
//! Properties:
//! - **ZERO multiply instructions** in the select-add core, **ZERO per-token activation table
//!   builds**, and **1 byte plane at every tail length `T = 0..4`**.
//! - Works natively across all Twindragon `Fspec3Profile` rate classes (`Td-d0w`, `Td-e1w`..`Td-e4w`,
//!   `Td-d1w`..`Td-d4w-full`) and `Td-24` (`F24_LUT`).
//! - Bit-exact `i64` outputs matching `twindragon_core::matvec_ref` bit-for-bit on every input.

#[cfg(not(target_arch = "aarch64"))]
use twindragon_core::cdp_part1_field;
use twindragon_core::{
    cdp_fields, CdpTable, CodedNumeral, CodedTerm, Symbol, CDP_TILE, CODED_NUM_OCTAVES,
};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

const PLAN_INLINE_CAP: usize = 128;

/// Octave-grouped execution plan for one `CDP_TILE`-column tile of a coded activation vector.
/// Stores up to `128` live terms inline with zero heap allocation (covers 100% of `G128` groups
/// up to `terms = 4`).
#[derive(Clone)]
pub struct CdpTilePlan {
    col_inline: [u32; PLAN_INLINE_CAP],
    row_inline: [u8; PLAN_INLINE_CAP],
    col_heap: Vec<u32>,
    row_heap: Vec<u8>,
    use_inline: bool,
    n_groups: usize,
    has_flush: bool,
    group_first: [usize; CODED_NUM_OCTAVES],
    group_end: [usize; CODED_NUM_OCTAVES],
    group_octave: [u8; CODED_NUM_OCTAVES],
    group_flush: [bool; CODED_NUM_OCTAVES],
}

impl Default for CdpTilePlan {
    fn default() -> Self {
        Self {
            col_inline: [0u32; PLAN_INLINE_CAP],
            row_inline: [0u8; PLAN_INLINE_CAP],
            col_heap: Vec::new(),
            row_heap: Vec::new(),
            use_inline: true,
            n_groups: 0,
            has_flush: false,
            group_first: [0usize; CODED_NUM_OCTAVES],
            group_end: [0usize; CODED_NUM_OCTAVES],
            group_octave: [0u8; CODED_NUM_OCTAVES],
            group_flush: [false; CODED_NUM_OCTAVES],
        }
    }
}

impl CdpTilePlan {
    #[inline(always)]
    fn alloc_for(live_cnt: usize) -> Self {
        if live_cnt <= PLAN_INLINE_CAP {
            Self::default()
        } else {
            Self {
                col_inline: [0u32; PLAN_INLINE_CAP],
                row_inline: [0u8; PLAN_INLINE_CAP],
                col_heap: vec![0u32; live_cnt],
                row_heap: vec![0u8; live_cnt],
                use_inline: false,
                n_groups: 0,
                has_flush: false,
                group_first: [0usize; CODED_NUM_OCTAVES],
                group_end: [0usize; CODED_NUM_OCTAVES],
                group_octave: [0u8; CODED_NUM_OCTAVES],
                group_flush: [false; CODED_NUM_OCTAVES],
            }
        }
    }

    #[inline(always)]
    fn cols_mut(&mut self) -> &mut [u32] {
        if self.use_inline {
            &mut self.col_inline
        } else {
            &mut self.col_heap
        }
    }

    #[inline(always)]
    fn rows_mut(&mut self) -> &mut [u8] {
        if self.use_inline {
            &mut self.row_inline
        } else {
            &mut self.row_heap
        }
    }

    #[inline(always)]
    pub(crate) fn col_ptr(&self) -> *const u32 {
        if self.use_inline {
            self.col_inline.as_ptr()
        } else {
            self.col_heap.as_ptr()
        }
    }

    #[inline(always)]
    pub(crate) fn row_ptr(&self) -> *const u8 {
        if self.use_inline {
            self.row_inline.as_ptr()
        } else {
            self.row_heap.as_ptr()
        }
    }

    #[inline(always)]
    pub(crate) fn n_groups(&self) -> usize {
        self.n_groups
    }

    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn has_flush(&self) -> bool {
        self.has_flush
    }

    #[inline(always)]
    pub(crate) fn group_first(&self, gi: usize) -> usize {
        self.group_first[gi]
    }

    #[inline(always)]
    pub(crate) fn group_end(&self, gi: usize) -> usize {
        self.group_end[gi]
    }

    #[inline(always)]
    pub(crate) fn group_octave(&self, gi: usize) -> u8 {
        self.group_octave[gi]
    }

    #[inline(always)]
    pub(crate) fn group_flush(&self, gi: usize) -> bool {
        self.group_flush[gi]
    }
}

fn plan_groups(
    g: &CdpTable,
    count: &[u32; CODED_NUM_OCTAVES],
    next: &mut [usize; CODED_NUM_OCTAVES],
    plan: &mut CdpTilePlan,
) -> Result<(), &'static str> {
    plan.n_groups = 0;
    plan.has_flush = false;
    let mut at = 0usize;
    let mut bound = 0u64;
    let mut prev = 0u32;
    let a32_chunk_bound: u64 = match g.tail_len {
        4 => 381, // |2*p0 + p1| <= 3 * 127
        3 => 254, // |p0 + p1|   <= 2 * 127
        _ => 127, // |p0|        <= 127
    };
    for e in (0..CODED_NUM_OCTAVES).rev() {
        next[e] = at;
        let cnt = count[e];
        if cnt == 0 {
            continue;
        }
        if cnt > g.max_chunks {
            return Err("cdp_plan: octave group exceeds max_chunks 32-bit bound");
        }
        let gi = plan.n_groups;
        plan.n_groups += 1;
        plan.group_first[gi] = at;
        plan.group_end[gi] = at + cnt as usize;
        plan.group_octave[gi] = e as u8;
        plan.group_flush[gi] = false;
        let own = (cnt as u64) * a32_chunk_bound;
        bound = if gi > 0 {
            (bound << (prev - e as u32)) + own
        } else {
            own
        };
        if bound >= (1u64 << 31) {
            plan.group_flush[gi] = true;
            plan.has_flush = true;
            bound = own;
        }
        prev = e as u32;
        at += cnt as usize;
    }
    Ok(())
}

fn build_plans_for_numerals(
    g: &CdpTable,
    x: &[CodedNumeral],
    n_chunks: usize,
) -> Result<Vec<CdpTilePlan>, &'static str> {
    if x.len() != n_chunks {
        return Err("coded activation length mismatch");
    }
    if n_chunks as u32 > g.max_chunks {
        return Err("n_chunks exceeds CdpTable max_chunks");
    }
    let n_tiles = (n_chunks + CDP_TILE - 1) / CDP_TILE;
    let mut plans = Vec::with_capacity(n_tiles);
    for t in 0..n_tiles {
        let j0 = t * CDP_TILE;
        let j1 = (j0 + CDP_TILE).min(n_chunks);
        let mut count = [0u32; CODED_NUM_OCTAVES];
        let mut live_cnt = 0usize;
        for &a in &x[j0..j1] {
            if !a.is_valid() {
                return Err("invalid CodedNumeral field");
            }
            if !a.is_zero {
                count[a.octave as usize] += 1;
                live_cnt += 1;
            }
        }
        let mut plan = CdpTilePlan::alloc_for(live_cnt);
        let mut next = [0usize; CODED_NUM_OCTAVES];
        plan_groups(g, &count, &mut next, &mut plan)?;
        for j in j0..j1 {
            let a = x[j];
            if a.is_zero {
                continue;
            }
            let pos = next[a.octave as usize];
            next[a.octave as usize] = pos + 1;
            plan.cols_mut()[pos] = j as u32;
            plan.rows_mut()[pos] = a.table_row() as u8;
        }
        plans.push(plan);
    }
    Ok(plans)
}

fn build_single_tile_plan(
    g: &CdpTable,
    slice: &[CodedTerm],
) -> Result<CdpTilePlan, &'static str> {
    let mut count = [0u32; CODED_NUM_OCTAVES];
    let mut live_cnt = 0usize;
    for term in slice {
        if !term.numeral.is_zero {
            count[term.numeral.octave as usize] += 1;
            live_cnt += 1;
        }
    }
    let mut plan = CdpTilePlan::alloc_for(live_cnt);
    let mut next = [0usize; CODED_NUM_OCTAVES];
    plan_groups(g, &count, &mut next, &mut plan)?;
    for term in slice {
        if term.numeral.is_zero {
            continue;
        }
        let pos = next[term.numeral.octave as usize];
        next[term.numeral.octave as usize] = pos + 1;
        plan.cols_mut()[pos] = term.chunk;
        plan.rows_mut()[pos] = term.numeral.table_row() as u8;
    }
    Ok(plan)
}

fn build_plans_for_terms(
    g: &CdpTable,
    terms: &[CodedTerm],
    n_chunks: usize,
) -> Result<Vec<CdpTilePlan>, &'static str> {
    let mut last = 0u32;
    for t in terms {
        if (t.chunk as usize) >= n_chunks || t.chunk < last {
            return Err("CodedTerm list out of chunk order or out of bounds");
        }
        last = t.chunk;
        if !t.numeral.is_valid() {
            return Err("invalid CodedNumeral in CodedTerm");
        }
    }
    let n_tiles = (n_chunks + CDP_TILE - 1) / CDP_TILE;
    let mut plans = Vec::with_capacity(n_tiles);
    let mut idx = 0usize;
    for t in 0..n_tiles {
        let j1 = ((t + 1) * CDP_TILE) as u32;
        let i0 = idx;
        while idx < terms.len() && terms[idx].chunk < j1 {
            idx += 1;
        }
        plans.push(build_single_tile_plan(g, &terms[i0..idx])?);
    }
    Ok(plans)
}

/// Encode a single symbol's rebased code bytes for tail length `T ∈ 0..=4`.
/// Returns `[f0, f1, f2]` (only first `cdp_fields(T)` entries are used).
#[inline]
fn encode_rebased_symbol(sym: Symbol, tail_len: u8) -> [u8; 3] {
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
    debug_assert_eq!(sym.tail_len, tail_len);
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

/// 64-row-blocked Code × Code matrix for any fixed tail length `T ∈ 0..=4`
/// (supports `Td-d0w`, `Td-e1w`/`d1w`, `Td-e2w`/`d2w`, `Td-e3w`/`d3w`, `Td-e4w`/`d4w-full`, and `Td-24`).
///
/// Storage layout: `[n_blocks][n_chunks][fields][64]` (`1, 2, 2, 3, 3` bytes/chunk for `T = 0..4`).
#[derive(Clone)]
pub struct CodedPermuteMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub n_blocks: usize,
    pub tail_len: u8,
    pub fields: usize,
    pub table: CdpTable,
    /// Flat byte store: block `b` starts at `b * chunks * fields * 64`.
    pub code: Vec<u8>,
}

impl CodedPermuteMatrix {
    /// Pack a row-major slice of `Symbol`s (`rows * chunks`), all of tail length `tail_len` (or `ZERO`).
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize, tail_len: u8) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        assert!(tail_len <= 4);
        let table = CdpTable::build(tail_len);
        let fields = cdp_fields(tail_len);
        let n_blocks = (rows + 63) / 64;
        let zero_bytes = encode_rebased_symbol(Symbol::ZERO, tail_len);
        let block_stride = chunks * fields * 64;
        let mut code = vec![0u8; n_blocks * block_stride];

        // Fill default ZERO bytes for every lane (including padded trailing rows in last block)
        for b in 0..n_blocks {
            let blk = &mut code[b * block_stride..(b + 1) * block_stride];
            for c in 0..chunks {
                for f in 0..fields {
                    let off = (c * fields + f) * 64;
                    blk[off..off + 64].fill(zero_bytes[f]);
                }
            }
        }

        for r in 0..rows {
            let b = r / 64;
            let lane = r % 64;
            let blk = &mut code[b * block_stride..(b + 1) * block_stride];
            let src_row = &symbols[r * chunks..(r + 1) * chunks];
            for c in 0..chunks {
                let s = src_row[c];
                assert!(
                    s.is_zero || s.tail_len == tail_len,
                    "CodedPermuteMatrix(T={tail_len}) received symbol with T={}",
                    s.tail_len
                );
                let enc = encode_rebased_symbol(s, tail_len);
                for f in 0..fields {
                    blk[(c * fields + f) * 64 + lane] = enc[f];
                }
            }
        }

        Self {
            rows,
            chunks,
            n_blocks,
            tail_len,
            fields,
            table,
            code,
        }
    }

    /// Construct directly from pre-packed `code` bytes (zero-repack `.fsc3` checkpoint load).
    pub fn from_raw_code(
        rows: usize,
        chunks: usize,
        tail_len: u8,
        code: Vec<u8>,
    ) -> Result<Self, String> {
        if tail_len > 4 {
            return Err(format!("invalid tail_len {tail_len} (expected 0..=4)"));
        }
        let fields = cdp_fields(tail_len);
        let n_blocks = (rows + 63) / 64;
        let expected = n_blocks * chunks * fields * 64;
        if code.len() != expected {
            return Err(format!(
                "CodedPermuteMatrix code len mismatch: got {}, expected {expected}",
                code.len()
            ));
        }
        Ok(Self {
            rows,
            chunks,
            n_blocks,
            tail_len,
            fields,
            table: CdpTable::build(tail_len),
            code,
        })
    }

    /// Bytes stored per weight (`0.25 * fields`, i.e., `0.25, 0.50, 0.50, 0.75, 0.75 B/weight`).
    pub fn weight_bytes_per_weight(&self) -> f64 {
        (self.fields as f64) / 4.0
    }

    /// Single-threaded bit-exact Code × Code GEMV with `CodedNumeral` activations (0 multiplies).
    pub fn gemv_coded(&self, x: &[CodedNumeral], out: &mut [i64]) -> Result<(), &'static str> {
        self.gemv_coded_par(x, out, 1)
    }

    /// Multi-threaded bit-exact Code × Code GEMV with `CodedNumeral` activations.
    pub fn gemv_coded_par(
        &self,
        x: &[CodedNumeral],
        out: &mut [i64],
        num_threads: usize,
    ) -> Result<(), &'static str> {
        assert_eq!(out.len(), self.rows);
        let plans = build_plans_for_numerals(&self.table, x, self.chunks)?;
        self.run_plans_par(&plans, out, num_threads);
        Ok(())
    }

    /// Single-threaded bit-exact Code × Code GEMV with multi-term `CodedTerm` activations.
    pub fn gemv_terms(&self, terms: &[CodedTerm], out: &mut [i64]) -> Result<(), &'static str> {
        self.gemv_terms_par(terms, out, 1)
    }

    /// Precompute octave-grouped execution plans for a `CodedTerm` list so callers can reuse
    /// them across multiple 64-row blocks or sibling matrices with zero redundant planning.
    pub fn build_term_plans(&self, terms: &[CodedTerm]) -> Result<Vec<CdpTilePlan>, &'static str> {
        build_plans_for_terms(&self.table, terms, self.chunks)
    }

    /// Execute a single 64-row block `block_idx` against precomputed `plans`, accumulating into
    /// `out_blk[..live_rows]` (caller zeroes `out_blk` beforehand).
    #[inline]
    pub fn run_block_with_plans(
        &self,
        block_idx: usize,
        plans: &[CdpTilePlan],
        out_blk: &mut [i64],
        live_rows: usize,
    ) {
        let block_stride = self.chunks * self.fields * 64;
        let blk = &self.code[block_idx * block_stride..(block_idx + 1) * block_stride];
        for plan in plans {
            run_block(blk, plan, &self.table, out_blk, live_rows, None);
        }
    }
}

/// Build octave-grouped `CdpTilePlan`s directly from a `CdpTable`, for callers storing
/// contiguous block-major coded buffers outside `CodedPermuteMatrix`.
pub fn build_plans_for_terms_with_table(
    table: &CdpTable,
    terms: &[CodedTerm],
    chunks: usize,
) -> Result<Vec<CdpTilePlan>, &'static str> {
    build_plans_for_terms(table, terms, chunks)
}

/// Build a single `CdpTilePlan` directly when `chunks <= CDP_TILE` (zero `Vec` wrapper allocs!).
pub fn build_single_tile_plan_for_terms(
    table: &CdpTable,
    terms: &[CodedTerm],
    chunks: usize,
) -> Result<CdpTilePlan, &'static str> {
    if chunks > CDP_TILE {
        return Err("build_single_tile_plan_for_terms requires chunks <= CDP_TILE");
    }
    let mut last = 0u32;
    for t in terms {
        if (t.chunk as usize) >= chunks || t.chunk < last {
            return Err("CodedTerm list out of chunk order or out of bounds");
        }
        last = t.chunk;
        if !t.numeral.is_valid() {
            return Err("invalid CodedNumeral in CodedTerm");
        }
    }
    build_single_tile_plan(table, terms)
}

/// Execute a single raw 64-row block slice (`[chunks * fields * 64]`) against precomputed `plans`,
/// accumulating into `out_blk[..live_rows]` (caller zeroes `out_blk` beforehand).
#[inline]
pub fn run_raw_block_with_plans(
    blk: &[u8],
    plans: &[CdpTilePlan],
    table: &CdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    for plan in plans {
        run_block(blk, plan, table, out_blk, live_rows, None);
    }
}

/// Execute a single raw 64-row block slice against precomputed `plans`, OVERWRITING `out_blk[..live_rows]`
/// (caller does NOT need to zero `out_blk` beforehand!).
#[inline]
pub fn run_raw_block_with_plans_overwrite(
    blk: &[u8],
    plans: &[CdpTilePlan],
    table: &CdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    if plans.is_empty() {
        out_blk[..live_rows].fill(0);
        return;
    }
    run_block_mode::<true>(blk, &plans[0], table, out_blk, live_rows, None);
    for plan in &plans[1..] {
        run_block_mode::<false>(blk, plan, table, out_blk, live_rows, None);
    }
}

/// Execute a single raw 64-row block slice against ONE `CdpTilePlan`, OVERWRITING `out_blk[..live_rows]`.
#[inline]
pub fn run_raw_block_single_plan_overwrite(
    blk: &[u8],
    plan: &CdpTilePlan,
    table: &CdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    run_block_mode::<true>(blk, plan, table, out_blk, live_rows, None);
}

/// Specialized fast entry point for `T = 4` (`Td-e4w-full`/`Td-d4w-full`), 64-row block, single plan, overwrite.
#[inline]
pub fn run_raw_block_t4_single_overwrite(
    blk: &[u8],
    plan: &CdpTilePlan,
    table: &CdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    debug_assert_eq!(table.tail_len, 4);
    if live_rows == 0 {
        return;
    }
    if plan.n_groups == 0 {
        out_blk[..live_rows].fill(0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if !plan.has_flush {
            cdn_block_t4_noflush_neon::<true>(blk, plan, table, out_blk, live_rows);
        } else {
            cdn_block_tails_neon::<4, true>(blk, plan, table, out_blk, live_rows, None);
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    run_block_scalar::<true>(blk, 0, plan, table, out_blk, live_rows);
}

/// Specialized fast entry point for `T = 4`, 32-row half-block, single plan, overwrite.
#[inline]
pub fn run_raw_half_block_t4_single_overwrite(
    blk: &[u8],
    half_idx: usize,
    plan: &CdpTilePlan,
    table: &CdpTable,
    out_half: &mut [i64],
    live_rows: usize,
) {
    debug_assert_eq!(table.tail_len, 4);
    debug_assert!(half_idx <= 1 && live_rows <= 32);
    if live_rows == 0 {
        return;
    }
    if plan.n_groups == 0 {
        out_half[..live_rows].fill(0);
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if !plan.has_flush {
            cdn_half_block_t4_noflush_neon::<true>(
                blk,
                half_idx * 32,
                plan,
                table,
                out_half,
                live_rows,
            );
        } else {
            cdn_half_block_tails_neon::<4, true>(
                blk,
                half_idx * 32,
                plan,
                table,
                out_half,
                live_rows,
            );
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    run_block_scalar::<true>(blk, half_idx * 32, plan, table, out_half, live_rows);
}

/// Execute one 32-row half (`half_idx ∈ {0, 1}` -> rows `0..32` or `32..64`) of a raw 64-row block
/// slice against ONE `CdpTilePlan`, OVERWRITING `out_half[..live_rows]` (`live_rows <= 32`).
#[inline]
pub fn run_raw_half_block_single_plan_overwrite(
    blk: &[u8],
    half_idx: usize,
    plan: &CdpTilePlan,
    table: &CdpTable,
    out_half: &mut [i64],
    live_rows: usize,
) {
    debug_assert!(half_idx <= 1 && live_rows <= 32);
    run_half_block_mode::<true>(blk, half_idx * 32, plan, table, out_half, live_rows);
}

/// Execute one 32-row half (`half_idx ∈ {0, 1}`) against `plans`, OVERWRITING `out_half[..live_rows]`.
#[inline]
pub fn run_raw_half_block_with_plans_overwrite(
    blk: &[u8],
    half_idx: usize,
    plans: &[CdpTilePlan],
    table: &CdpTable,
    out_half: &mut [i64],
    live_rows: usize,
) {
    debug_assert!(half_idx <= 1 && live_rows <= 32);
    if plans.is_empty() {
        out_half[..live_rows].fill(0);
        return;
    }
    run_half_block_mode::<true>(blk, half_idx * 32, &plans[0], table, out_half, live_rows);
    for plan in &plans[1..] {
        run_half_block_mode::<false>(blk, half_idx * 32, plan, table, out_half, live_rows);
    }
}

impl CodedPermuteMatrix {

    /// Multi-threaded bit-exact Code × Code GEMV with multi-term `CodedTerm` activations.
    pub fn gemv_terms_par(
        &self,
        terms: &[CodedTerm],
        out: &mut [i64],
        num_threads: usize,
    ) -> Result<(), &'static str> {
        assert_eq!(out.len(), self.rows);
        let plans = build_plans_for_terms(&self.table, terms, self.chunks)?;
        self.run_plans_par(&plans, out, num_threads);
        Ok(())
    }

    /// Batched bit-exact Code × Code GEMM: reads each 256-chunk weight tile ONCE for all vectors
    /// in `xs`, writing vector `v`'s row `r` to `out[v * stride + r]`.
    pub fn gemm_coded(
        &self,
        xs: &[&[CodedNumeral]],
        out: &mut [i64],
        stride: usize,
    ) -> Result<(), &'static str> {
        assert!(stride >= self.rows);
        assert!(out.len() >= xs.len() * stride);
        let mut all_plans = Vec::with_capacity(xs.len());
        for &x in xs {
            all_plans.push(build_plans_for_numerals(&self.table, x, self.chunks)?);
        }
        for v in 0..xs.len() {
            out[v * stride..v * stride + self.rows].fill(0);
        }
        let block_stride = self.chunks * self.fields * 64;
        let n_tiles = (self.chunks + CDP_TILE - 1) / CDP_TILE;
        let unpack_batch = xs.len() >= 3;
        let mut ix_buf = if unpack_batch {
            vec![0u8; CDP_TILE * 64]
        } else {
            Vec::new()
        };
        let mut ob_buf = if unpack_batch {
            vec![0u8; CDP_TILE * 64]
        } else {
            Vec::new()
        };

        for t in 0..n_tiles {
            let j0 = t * CDP_TILE;
            let j1 = (j0 + CDP_TILE).min(self.chunks);
            for b in 0..self.n_blocks {
                let first = b * 64;
                let hi = (self.rows - first).min(64);
                let blk = &self.code[b * block_stride..(b + 1) * block_stride];
                if unpack_batch {
                    for c in j0..j1 {
                        let src = &blk[c * self.fields * 64..c * self.fields * 64 + 64];
                        let dst_off = (c - j0) * 64;
                        for lane in 0..64 {
                            let cb = src[lane];
                            ix_buf[dst_off + lane] = cb & 0x3f;
                            ob_buf[dst_off + lane] = cb >> 6;
                        }
                    }
                }
                for v in 0..xs.len() {
                    let acc = &mut out[v * stride + first..v * stride + first + hi];
                    let ix_opt = if unpack_batch {
                        Some((ix_buf.as_slice(), ob_buf.as_slice(), j0))
                    } else {
                        None
                    };
                    run_block(blk, &all_plans[v][t], &self.table, acc, hi, ix_opt);
                }
            }
        }
        Ok(())
    }

    fn run_plans_par(&self, plans: &[CdpTilePlan], out: &mut [i64], num_threads: usize) {
        out.fill(0);
        let block_stride = self.chunks * self.fields * 64;
        let threads = num_threads.max(1).min(self.n_blocks.max(1));
        if threads == 1 || self.n_blocks <= 1 {
            for plan in plans {
                for b in 0..self.n_blocks {
                    let first = b * 64;
                    let hi = (self.rows - first).min(64);
                    let blk = &self.code[b * block_stride..(b + 1) * block_stride];
                    run_block(blk, plan, &self.table, &mut out[first..first + hi], hi, None);
                }
            }
            return;
        }
        crate::pool::parallel_for_mut(out, 64, threads, |r0, r1, out_chunk| {
            debug_assert_eq!(r0 % 64, 0);
            let b0 = r0 / 64;
            let b1 = (r1 + 63) / 64;
            for plan in plans {
                for b in b0..b1 {
                    let local_off = (b - b0) * 64;
                    let hi = (r1 - b * 64).min(64);
                    let blk = &self.code[b * block_stride..(b + 1) * block_stride];
                    run_block(
                        blk,
                        plan,
                        &self.table,
                        &mut out_chunk[local_off..local_off + hi],
                        hi,
                        None,
                    );
                }
            }
        });
    }
}

/// Append-only In-Codebook KV Key Store (`T = 0..=2`: `2.00` bpw for `Td-d0w`/`Td-24`,
/// `2.75` bpw for `Td-e2w`, `3.00` bpw for `Td-d2w`) in 64-key column-major blocks for exact
/// multiplier-free `Q·K` attention scoring.
#[derive(Clone)]
pub struct CodedKeyStore {
    pub chunks: usize,
    pub n_keys: usize,
    pub tail_len: u8,
    pub fields: usize,
    pub table: CdpTable,
    blocks: Vec<Vec<u8>>, // each block holds [chunks][fields][64] bytes
}

impl CodedKeyStore {
    /// Create a tail-free (`T = 0`, `2 bpw`) key store.
    pub fn new(chunks: usize) -> Self {
        Self::new_with_tail(chunks, 0)
    }

    /// Create a key store for any tail length `tail_len ∈ 0..=4` (e.g., `0` for `Td-d0w`,
    /// `2` for `Td-e2w` / `Td-d2w`).
    pub fn new_with_tail(chunks: usize, tail_len: u8) -> Self {
        assert!(tail_len <= 4);
        Self {
            chunks,
            n_keys: 0,
            tail_len,
            fields: cdp_fields(tail_len),
            table: CdpTable::build(tail_len),
            blocks: Vec::new(),
        }
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.n_keys
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.n_keys == 0
    }

    /// Append one key (`chunks` symbols, each `ZERO` or `tail_len == self.tail_len`).
    /// Never moves existing blocks.
    pub fn append_symbols(&mut self, key: &[Symbol]) -> Result<(), &'static str> {
        if key.len() != self.chunks {
            return Err("CodedKeyStore: key length mismatch");
        }
        for &s in key {
            if !s.is_zero && s.tail_len != self.tail_len {
                return Err("CodedKeyStore: key symbol tail_len mismatch");
            }
        }
        let lane = self.n_keys % 64;
        if lane == 0 {
            let zero_b = encode_rebased_symbol(Symbol::ZERO, self.tail_len);
            let mut blk = vec![0u8; self.chunks * self.fields * 64];
            for c in 0..self.chunks {
                for f in 0..self.fields {
                    let off = (c * self.fields + f) * 64;
                    blk[off..off + 64].fill(zero_b[f]);
                }
            }
            self.blocks.push(blk);
        }
        let blk = self.blocks.last_mut().unwrap();
        for c in 0..self.chunks {
            let enc = encode_rebased_symbol(key[c], self.tail_len);
            for f in 0..self.fields {
                blk[(c * self.fields + f) * 64 + lane] = enc[f];
            }
        }
        self.n_keys += 1;
        Ok(())
    }

    /// Append one key given as `CodedNumeral`s with `octave < 4` (only for `tail_len == 0`).
    pub fn append_numerals(&mut self, key: &[CodedNumeral]) -> Result<(), &'static str> {
        if self.tail_len != 0 {
            return Err("CodedKeyStore::append_numerals requires tail_len == 0");
        }
        if key.len() != self.chunks {
            return Err("CodedKeyStore: key length mismatch");
        }
        let mut syms = Vec::with_capacity(self.chunks);
        for &n in key {
            syms.push(
                n.to_symbol()
                    .ok_or("CodedKeyStore: numeral octave must be < 4")?,
            );
        }
        self.append_symbols(&syms)
    }

    /// Score one coded query (`chunks` numerals) against all stored keys:
    /// `out[i] = sum_c <K_ic, Q_c>` (exact `i64`, 0 multiplies).
    pub fn scores_coded(&self, query: &[CodedNumeral], out: &mut [i64]) -> Result<(), &'static str> {
        assert_eq!(out.len(), self.n_keys);
        out.fill(0);
        if self.n_keys == 0 {
            return Ok(());
        }
        let plans = build_plans_for_numerals(&self.table, query, self.chunks)?;
        for plan in &plans {
            for (b, blk) in self.blocks.iter().enumerate() {
                let first = b * 64;
                let hi = (self.n_keys - first).min(64);
                run_block(blk, plan, &self.table, &mut out[first..first + hi], hi, None);
            }
        }
        Ok(())
    }

    /// Score one multi-term coded query (`CodedTerm`s) against all stored keys (exact `i64`).
    pub fn scores_terms(
        &self,
        query_terms: &[CodedTerm],
        out: &mut [i64],
    ) -> Result<(), &'static str> {
        assert_eq!(out.len(), self.n_keys);
        if self.n_keys == 0 {
            return Ok(());
        }
        let plans = build_plans_for_terms(&self.table, query_terms, self.chunks)?;
        self.scores_with_plans(&plans, out);
        Ok(())
    }

    /// Score against all stored keys using precomputed `plans` (reusable across residual KV layers!).
    #[inline]
    pub fn scores_with_plans(&self, plans: &[CdpTilePlan], out: &mut [i64]) {
        assert_eq!(out.len(), self.n_keys);
        if self.n_keys == 0 {
            return;
        }
        for (b, blk) in self.blocks.iter().enumerate() {
            let first = b * 64;
            let hi = (self.n_keys - first).min(64);
            run_raw_block_with_plans_overwrite(blk, plans, &self.table, &mut out[first..first + hi], hi);
        }
    }

    /// Score `queries.len()` queries against all stored keys, reading each key block ONCE per tile.
    pub fn scores_batch(
        &self,
        queries: &[&[CodedNumeral]],
        out: &mut [i64],
        stride: usize,
    ) -> Result<(), &'static str> {
        assert!(stride >= self.n_keys);
        assert!(out.len() >= queries.len() * stride);
        for q in 0..queries.len() {
            out[q * stride..q * stride + self.n_keys].fill(0);
        }
        if self.n_keys == 0 {
            return Ok(());
        }
        let mut all_plans = Vec::with_capacity(queries.len());
        for &q in queries {
            all_plans.push(build_plans_for_numerals(&self.table, q, self.chunks)?);
        }
        let n_tiles = (self.chunks + CDP_TILE - 1) / CDP_TILE;
        for t in 0..n_tiles {
            for (b, blk) in self.blocks.iter().enumerate() {
                let first = b * 64;
                let hi = (self.n_keys - first).min(64);
                for q in 0..queries.len() {
                    let acc = &mut out[q * stride + first..q * stride + first + hi];
                    run_block(blk, &all_plans[q][t], &self.table, acc, hi, None);
                }
            }
        }
        Ok(())
    }
}

/// Append-only In-Codebook Attention Value Store (`T = 0..=4`: `2 bpw` for `Td-d0w`, `2.75 bpw`
/// for `Td-e2w`) storing transposed Hurwitz value chunks along the sequence dimension for exact
/// multiplier-free `A·V` output computation!
#[derive(Clone)]
pub struct CodedValueStore {
    pub head_dim: usize,
    pub seq_chunks: usize,
    pub tail_len: u8,
    pub fields: usize,
    pub table: CdpTable,
    n_blocks: usize,
    blocks: Vec<Vec<u8>>, // [n_blocks], each grows by fields * 64 bytes per appended 4-token chunk
}

impl CodedValueStore {
    pub fn new(head_dim: usize) -> Self {
        Self::new_with_tail(head_dim, 0)
    }

    pub fn new_with_tail(head_dim: usize, tail_len: u8) -> Self {
        assert!(tail_len <= 4);
        let n_blocks = (head_dim + 63) / 64;
        Self {
            head_dim,
            seq_chunks: 0,
            tail_len,
            fields: cdp_fields(tail_len),
            table: CdpTable::build(tail_len),
            n_blocks,
            blocks: (0..n_blocks).map(|_| Vec::new()).collect(),
        }
    }

    /// Append one 4-token sequence chunk across all `head_dim` channels (`v_chunk.len() == head_dim`).
    /// Each `v_chunk[d]` is a `Symbol` of `tail_len == self.tail_len` (or `ZERO`) representing
    /// `(V[4c, d], V[4c+1, d], V[4c+2, d], V[4c+3, d])`.
    pub fn append_seq_chunk(&mut self, v_chunk: &[Symbol]) -> Result<(), &'static str> {
        if v_chunk.len() != self.head_dim {
            return Err("CodedValueStore: v_chunk length != head_dim");
        }
        for &s in v_chunk {
            if !s.is_zero && s.tail_len != self.tail_len {
                return Err("CodedValueStore: value symbol tail_len mismatch");
            }
        }
        let zero_b = encode_rebased_symbol(Symbol::ZERO, self.tail_len);
        for b in 0..self.n_blocks {
            let first = b * 64;
            let hi = (self.head_dim - first).min(64);
            let blk = &mut self.blocks[b];
            let base = blk.len();
            blk.resize(base + self.fields * 64, 0u8);
            for f in 0..self.fields {
                blk[base + f * 64..base + (f + 1) * 64].fill(zero_b[f]);
            }
            for lane in 0..hi {
                let enc = encode_rebased_symbol(v_chunk[first + lane], self.tail_len);
                for f in 0..self.fields {
                    blk[base + f * 64 + lane] = enc[f];
                }
            }
        }
        self.seq_chunks += 1;
        Ok(())
    }

    /// Compute exact in-codebook `A·V` (`out[d] = sum_{c < seq_chunks} <V_d[c], A[c]>`)
    /// from emitted attention weights `attn_terms` (`CodedTerm`s over `0..seq_chunks`).
    pub fn output_terms(
        &self,
        attn_terms: &[CodedTerm],
        out: &mut [i64],
    ) -> Result<(), &'static str> {
        assert_eq!(out.len(), self.head_dim);
        out.fill(0);
        if self.seq_chunks == 0 {
            return Ok(());
        }
        let plans = build_plans_for_terms(&self.table, attn_terms, self.seq_chunks)?;
        for plan in &plans {
            for (b, blk) in self.blocks.iter().enumerate() {
                let first = b * 64;
                let hi = (self.head_dim - first).min(64);
                run_block(blk, plan, &self.table, &mut out[first..first + hi], hi, None);
            }
        }
        Ok(())
    }
}

/// Dispatch one 64-row block to the NEON `vqtbl` kernel (on `aarch64`) or exact portable fallback.
#[inline]
fn run_block(
    code: &[u8],
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
    unpacked: Option<(&[u8], &[u8], usize)>,
) {
    run_block_mode::<false>(code, plan, g, acc, live_rows, unpacked);
}

#[inline]
fn run_block_mode<const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
    _unpacked: Option<(&[u8], &[u8], usize)>,
) {
    if live_rows == 0 {
        return;
    }
    if plan.n_groups == 0 {
        if OVERWRITE {
            acc[..live_rows].fill(0);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        match g.tail_len {
            0 => cdn_block_tailfree_neon::<OVERWRITE>(code, plan, g, acc, live_rows, _unpacked),
            1 => cdn_block_tails_neon::<1, OVERWRITE>(code, plan, g, acc, live_rows, _unpacked),
            2 => cdn_block_tails_neon::<2, OVERWRITE>(code, plan, g, acc, live_rows, _unpacked),
            3 => cdn_block_tails_neon::<3, OVERWRITE>(code, plan, g, acc, live_rows, _unpacked),
            4 => {
                if !plan.has_flush && _unpacked.is_none() {
                    cdn_block_t4_noflush_neon::<OVERWRITE>(code, plan, g, acc, live_rows);
                } else {
                    cdn_block_tails_neon::<4, OVERWRITE>(code, plan, g, acc, live_rows, _unpacked);
                }
            }
            _ => unreachable!(),
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    run_block_scalar::<OVERWRITE>(code, 0, plan, g, acc, live_rows);
}

#[inline]
fn run_half_block_mode<const OVERWRITE: bool>(
    code: &[u8],
    row_off: usize,
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    if live_rows == 0 {
        return;
    }
    if plan.n_groups == 0 {
        if OVERWRITE {
            acc[..live_rows].fill(0);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        match g.tail_len {
            0 => cdn_half_block_tailfree_neon::<OVERWRITE>(code, row_off, plan, g, acc, live_rows),
            1 => cdn_half_block_tails_neon::<1, OVERWRITE>(code, row_off, plan, g, acc, live_rows),
            2 => cdn_half_block_tails_neon::<2, OVERWRITE>(code, row_off, plan, g, acc, live_rows),
            3 => cdn_half_block_tails_neon::<3, OVERWRITE>(code, row_off, plan, g, acc, live_rows),
            4 => cdn_half_block_tails_neon::<4, OVERWRITE>(code, row_off, plan, g, acc, live_rows),
            _ => unreachable!(),
        }
        return;
    }
    #[cfg(not(target_arch = "aarch64"))]
    run_block_scalar::<OVERWRITE>(code, row_off, plan, g, acc, live_rows);
}

#[cfg(not(target_arch = "aarch64"))]
fn run_block_scalar<const OVERWRITE: bool>(
    code: &[u8],
    row_off: usize,
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let f = g.fields;
    let q_field = cdp_part1_field(g.tail_len);
    let mut tot = [0i64; 64];
    let mut a32 = [0i32; 64];
    let mut octave = 0u32;
    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();

    for gi in 0..=plan.n_groups {
        let last = gi == plan.n_groups;
        if gi > 0 && (last || plan.group_flush[gi]) {
            let sh = if g.tail_len == 0 { octave } else { octave + 1 };
            for r in 0..live_rows {
                tot[r] += (a32[r] as i64) << sh;
                a32[r] = 0;
            }
        }
        if last {
            break;
        }
        let e = plan.group_octave[gi] as u32;
        if gi > 0 && !plan.group_flush[gi] {
            let gap = octave - e;
            for r in 0..live_rows {
                a32[r] <<= gap;
            }
        }
        octave = e;
        for i in plan.group_first[gi]..plan.group_end[gi] {
            let c = unsafe { *col_ptr.add(i) } as usize;
            let row = unsafe { *row_ptr.add(i) } as usize;
            let cj = &code[c * f * 64..c * f * 64 + f * 64];
            if g.tail_len == 0 {
                let tab = &g.a[row];
                for r in 0..live_rows {
                    let cb = cj[row_off + r];
                    let ix = (cb & 0x3f) as usize;
                    let ob = (cb >> 6) as u32;
                    let v = if ix < 48 { tab[ix] as i32 } else { 0 };
                    a32[r] += v << ob;
                }
            } else {
                let ta = &g.an[row];
                let tb = &g.bn[row];
                for r in 0..live_rows {
                    let cb = cj[row_off + r];
                    let ix0 = (cb & 0x3f) as usize;
                    let ob = (cb >> 6) as u32;
                    let mut p0 = if ix0 < 48 { ta[ix0] as i32 } else { 0 };
                    let mut p1 = 0i32;
                    for k in 1..f {
                        let ixk = cj[k * 64 + row_off + r] as usize;
                        let vk = match (g.tail_len, k) {
                            (1, 1) => if ixk < 8 { ta[48 + ixk] as i32 } else { 0 },
                            (2, 1) | (3, 1) | (4, 1) => if ixk < 32 { tb[ixk] as i32 } else { 0 },
                            (3, 2) => if ixk < 8 { ta[48 + ixk] as i32 } else { 0 },
                            (4, 2) => if ixk < 32 { tb[32 + ixk] as i32 } else { 0 },
                            _ => 0,
                        };
                        if k == q_field {
                            p1 = vk;
                        } else {
                            p0 += vk;
                        }
                    }
                    a32[r] += (p0 << (ob + g.part0_shift as u32)) + (p1 << ob);
                }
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

/// Write/add `N` `int32x4_t` accumulators shifted by `by` directly into `acc[..live_rows]`.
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

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn cdn_block_tailfree_neon<const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
    unpacked: Option<(&[u8], &[u8], usize)>,
) {
    // Each `vshlq_s8` result is in [-127, 127], so summing up to 256 terms in `i16` never overflows!
    const DRAIN_TF: usize = 256;
    let index_bits = vdupq_n_u8(0x3f);
    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [vdupq_n_s32(0); 16];
    let mut octave = 0u32;
    let mut tot = std::mem::MaybeUninit::<[i64; 64]>::uninit();
    let mut flushed = false;
    let has_flush = plan.has_flush;

    for gi in 0..plan.n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush[gi] {
                let by = vdupq_n_s64(octave as i64);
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
                let e = plan.group_octave[gi] as u32;
                let gap = vdupq_n_s32((octave - e) as i32);
                for q in 0..16 {
                    a32[q] = vshlq_s32(a32[q], gap);
                }
            }
        }
        octave = plan.group_octave[gi] as u32;

        let i1 = plan.group_end[gi];
        let mut i0 = plan.group_first[gi];
        while i0 < i1 {
            let stop = (i0 + DRAIN_TF).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;
            let mut b4 = b0;
            let mut b5 = b0;
            let mut b6 = b0;
            let mut b7 = b0;

            if let Some((ix_buf, ob_buf, j0)) = unpacked {
                for i in i0..stop {
                    let col = *col_ptr.add(i) as usize;
                    let row = *row_ptr.add(i) as usize;
                    let tab = vld1q_u8_x3(g.a.get_unchecked(row).as_ptr() as *const u8);
                    let ixj = ix_buf.as_ptr().add((col - j0) * 64);
                    let obj = ob_buf.as_ptr().add((col - j0) * 64);
                    macro_rules! step_u {
                        ($lo:ident, $hi:ident, $off:expr) => {{
                            let ix = vld1q_u8(ixj.add($off));
                            let ob = vreinterpretq_s8_u8(vld1q_u8(obj.add($off)));
                            let sh = vshlq_s8(vreinterpretq_s8_u8(vqtbl3q_u8(tab, ix)), ob);
                            $lo = vaddw_s8($lo, vget_low_s8(sh));
                            $hi = vaddw_high_s8($hi, sh);
                        }};
                    }
                    step_u!(b0, b1, 0);
                    step_u!(b2, b3, 16);
                    step_u!(b4, b5, 32);
                    step_u!(b6, b7, 48);
                }
            } else {
                for i in i0..stop {
                    let col = *col_ptr.add(i) as usize;
                    let row = *row_ptr.add(i) as usize;
                    let tab = vld1q_u8_x3(g.a.get_unchecked(row).as_ptr() as *const u8);
                    let cj = code.as_ptr().add(col * 64);
                    macro_rules! step_p {
                        ($lo:ident, $hi:ident, $off:expr) => {{
                            let cb = vld1q_u8(cj.add($off));
                            let ix = vandq_u8(cb, index_bits);
                            let ob = vreinterpretq_s8_u8(vshrq_n_u8(cb, 6));
                            let sh = vshlq_s8(vreinterpretq_s8_u8(vqtbl3q_u8(tab, ix)), ob);
                            $lo = vaddw_s8($lo, vget_low_s8(sh));
                            $hi = vaddw_high_s8($hi, sh);
                        }};
                    }
                    step_p!(b0, b1, 0);
                    step_p!(b2, b3, 16);
                    step_p!(b4, b5, 32);
                    step_p!(b6, b7, 48);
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

    let by = vdupq_n_s64(octave as i64);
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

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn cdn_block_tails_neon<const T: u8, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
    unpacked: Option<(&[u8], &[u8], usize)>,
) {
    let f = cdp_fields(T);
    // Exact overflow-free i16 drain bounds:
    // - T == 4: |2*p0 + p1| <= 381 -> 85 * 381 = 32385 <= 32767 (allows fused `(b << 1) + c` in i16!)
    // - T == 3: |p0 + p1| <= 254   -> 128 * 254 = 32512 <= 32767 (allows fused `b + c` in i16!)
    // - T == 1, 2: |p0| <= 127     -> 256 * 127 = 32512 <= 32767
    let drain: usize = match T {
        4 => 85,
        3 => 128,
        _ => 256,
    };
    let index_bits = vdupq_n_u8(0x3f);
    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [vdupq_n_s32(0); 16];
    let mut octave = 0u32;
    let mut tot = std::mem::MaybeUninit::<[i64; 64]>::uninit();
    let mut flushed = false;
    let has_flush = plan.has_flush;

    for gi in 0..plan.n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush[gi] {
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
                let e = plan.group_octave[gi] as u32;
                let gap = vdupq_n_s32((octave - e) as i32);
                for q in 0..16 {
                    a32[q] = vshlq_s32(a32[q], gap);
                }
            }
        }
        octave = plan.group_octave[gi] as u32;

        let i1 = plan.group_end[gi];
        let mut i0 = plan.group_first[gi];
        while i0 < i1 {
            let stop = (i0 + drain).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;
            let mut b4 = b0;
            let mut b5 = b0;
            let mut b6 = b0;
            let mut b7 = b0;
            let mut c0 = b0;
            let mut c1 = b0;
            let mut c2 = b0;
            let mut c3 = b0;
            let mut c4 = b0;
            let mut c5 = b0;
            let mut c6 = b0;
            let mut c7 = b0;

            if T == 4 && unpacked.is_none() {
                // Specialized hot path for Td-e4w-full / Td-d4w-full (f = 3, q_field = 1, part0_shift = 1):
                // Phase-split table loads (tab_a3 [3 regs] -> tab_b_hi [2 regs] -> tab_b_lo [2 regs])
                // so peak register pressure stays well below 32 NEON registers!
                for i in i0..stop {
                    let col = *col_ptr.add(i) as usize;
                    let row = *row_ptr.add(i) as usize;
                    let cj = code.as_ptr().add(col * 192);
                    let an_ptr = g.an.get_unchecked(row).as_ptr() as *const u8;
                    let bn_ptr = g.bn.get_unchecked(row).as_ptr() as *const u8;

                    let cb0 = vld1q_u8(cj);
                    let cb1 = vld1q_u8(cj.add(16));
                    let cb2 = vld1q_u8(cj.add(32));
                    let cb3 = vld1q_u8(cj.add(48));
                    let tab_a3 = vld1q_u8_x3(an_ptr);

                    let t0_0 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb0, index_bits)));
                    let t0_1 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb1, index_bits)));
                    let t0_2 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb2, index_bits)));
                    let t0_3 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb3, index_bits)));

                    let ob0 = vreinterpretq_s8_u8(vshrq_n_u8(cb0, 6));
                    let ob1 = vreinterpretq_s8_u8(vshrq_n_u8(cb1, 6));
                    let ob2 = vreinterpretq_s8_u8(vshrq_n_u8(cb2, 6));
                    let ob3 = vreinterpretq_s8_u8(vshrq_n_u8(cb3, 6));

                    // Field 2 (d2, d3) -> tab_b_hi (bn[32..64]), adds into part 0 (b0..b7)
                    let tab_b_hi = vld1q_u8_x2(bn_ptr.add(32));
                    let p0_0 = vshlq_s8(
                        vaddq_s8(t0_0, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(128))))),
                        ob0,
                    );
                    b0 = vaddw_s8(b0, vget_low_s8(p0_0));
                    b1 = vaddw_high_s8(b1, p0_0);
                    let p0_1 = vshlq_s8(
                        vaddq_s8(t0_1, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(144))))),
                        ob1,
                    );
                    b2 = vaddw_s8(b2, vget_low_s8(p0_1));
                    b3 = vaddw_high_s8(b3, p0_1);
                    let p0_2 = vshlq_s8(
                        vaddq_s8(t0_2, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(160))))),
                        ob2,
                    );
                    b4 = vaddw_s8(b4, vget_low_s8(p0_2));
                    b5 = vaddw_high_s8(b5, p0_2);
                    let p0_3 = vshlq_s8(
                        vaddq_s8(t0_3, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(176))))),
                        ob3,
                    );
                    b6 = vaddw_s8(b6, vget_low_s8(p0_3));
                    b7 = vaddw_high_s8(b7, p0_3);

                    // Field 1 (d0, d1) -> tab_b_lo (bn[0..32]), adds into part 1 (c0..c7)
                    let tab_b_lo = vld1q_u8_x2(bn_ptr);
                    let p1_0 = vshlq_s8(
                        vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(64)))),
                        ob0,
                    );
                    c0 = vaddw_s8(c0, vget_low_s8(p1_0));
                    c1 = vaddw_high_s8(c1, p1_0);
                    let p1_1 = vshlq_s8(
                        vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(80)))),
                        ob1,
                    );
                    c2 = vaddw_s8(c2, vget_low_s8(p1_1));
                    c3 = vaddw_high_s8(c3, p1_1);
                    let p1_2 = vshlq_s8(
                        vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(96)))),
                        ob2,
                    );
                    c4 = vaddw_s8(c4, vget_low_s8(p1_2));
                    c5 = vaddw_high_s8(c5, p1_2);
                    let p1_3 = vshlq_s8(
                        vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(112)))),
                        ob3,
                    );
                    c6 = vaddw_s8(c6, vget_low_s8(p1_3));
                    c7 = vaddw_high_s8(c7, p1_3);
                }
            } else {
                for i in i0..stop {
                    let col = *col_ptr.add(i) as usize;
                    let row = *row_ptr.add(i) as usize;
                    let cj = code.as_ptr().add(col * f * 64);
                    let an_ptr = g.an.get_unchecked(row).as_ptr() as *const u8;
                    let bn_ptr = g.bn.get_unchecked(row).as_ptr() as *const u8;
                    let tab_a3 = vld1q_u8_x3(an_ptr);
                    let tab_a_odd = if T == 1 || T == 3 {
                        vld1q_u8(an_ptr.add(48))
                    } else {
                        tab_a3.0
                    };
                    let tab_b_lo = if T >= 2 {
                        vld1q_u8_x2(bn_ptr)
                    } else {
                        uint8x16x2_t(tab_a3.0, tab_a3.1)
                    };
                    let tab_b_hi = if T == 4 {
                        vld1q_u8_x2(bn_ptr.add(32))
                    } else {
                        tab_b_lo
                    };

                    macro_rules! look_k {
                        ($k:expr, $off:expr) => {{
                            let ixk = vld1q_u8(cj.add($k * 64 + $off));
                            let raw = if $k == 1 && T >= 2 {
                                vqtbl2q_u8(tab_b_lo, ixk)
                            } else if T == 4 && $k == 2 {
                                vqtbl2q_u8(tab_b_hi, ixk)
                            } else {
                                vqtbl1q_u8(tab_a_odd, ixk)
                            };
                            vreinterpretq_s8_u8(raw)
                        }};
                    }

                    macro_rules! step_t {
                        ($plo:ident, $phi:ident, $qlo:ident, $qhi:ident, $off:expr) => {{
                            let (ix, ob) = if let Some((ix_buf, ob_buf, j0)) = unpacked {
                                (
                                    vld1q_u8(ix_buf.as_ptr().add((col - j0) * 64 + $off)),
                                    vreinterpretq_s8_u8(vld1q_u8(
                                        ob_buf.as_ptr().add((col - j0) * 64 + $off),
                                    )),
                                )
                            } else {
                                let cb = vld1q_u8(cj.add($off));
                                (vandq_u8(cb, index_bits), vreinterpretq_s8_u8(vshrq_n_u8(cb, 6)))
                            };
                            let mut p0 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, ix));
                            if T == 1 || T == 2 || T == 3 {
                                p0 = vaddq_s8(p0, look_k!(1, $off));
                            } else if T == 4 {
                                p0 = vaddq_s8(p0, look_k!(2, $off));
                            }
                            p0 = vshlq_s8(p0, ob);
                            $plo = vaddw_s8($plo, vget_low_s8(p0));
                            $phi = vaddw_high_s8($phi, p0);
                            if T == 3 || T == 4 {
                                let p1 = if T == 3 {
                                    vshlq_s8(look_k!(2, $off), ob)
                                } else {
                                    vshlq_s8(look_k!(1, $off), ob)
                                };
                                $qlo = vaddw_s8($qlo, vget_low_s8(p1));
                                $qhi = vaddw_high_s8($qhi, p1);
                            }
                        }};
                    }

                    step_t!(b0, b1, c0, c1, 0);
                    step_t!(b2, b3, c2, c3, 16);
                    step_t!(b4, b5, c4, c5, 32);
                    step_t!(b6, b7, c6, c7, 48);
                }
            }

            let a16 = [b0, b1, b2, b3, b4, b5, b6, b7];
            let q16 = [c0, c1, c2, c3, c4, c5, c6, c7];
            for h in 0..8 {
                let comb = if T == 4 {
                    vaddq_s16(vshlq_n_s16::<1>(a16[h]), q16[h])
                } else if T == 3 {
                    vaddq_s16(a16[h], q16[h])
                } else {
                    a16[h]
                };
                a32[2 * h] = vaddw_s16(a32[2 * h], vget_low_s16(comb));
                a32[2 * h + 1] = vaddw_high_s16(a32[2 * h + 1], comb);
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

/// Zero-spill 32-row half-block NEON kernel (tail-free `T = 0`): keeps `a32[8]` + `b0..b3` in
/// NEON registers across ALL octave groups with zero stack spills.
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn cdn_half_block_tailfree_neon<const OVERWRITE: bool>(
    code: &[u8],
    row_off: usize,
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    const DRAIN_TF: usize = 256;
    let index_bits = vdupq_n_u8(0x3f);
    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [vdupq_n_s32(0); 8];
    let mut octave = 0u32;
    let mut tot = std::mem::MaybeUninit::<[i64; 32]>::uninit();
    let mut flushed = false;
    let has_flush = plan.has_flush;

    for gi in 0..plan.n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush[gi] {
                let by = vdupq_n_s64(octave as i64);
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
                let e = plan.group_octave[gi] as u32;
                let gap = vdupq_n_s32((octave - e) as i32);
                for q in 0..8 {
                    a32[q] = vshlq_s32(a32[q], gap);
                }
            }
        }
        octave = plan.group_octave[gi] as u32;

        let i1 = plan.group_end[gi];
        let mut i0 = plan.group_first[gi];
        while i0 < i1 {
            let stop = (i0 + DRAIN_TF).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;
            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let tab = vld1q_u8_x3(g.a.get_unchecked(row).as_ptr() as *const u8);
                let cj = code.as_ptr().add(col * 64 + row_off);
                let cb0 = vld1q_u8(cj);
                let cb1 = vld1q_u8(cj.add(16));
                let sh0 = vshlq_s8(
                    vreinterpretq_s8_u8(vqtbl3q_u8(tab, vandq_u8(cb0, index_bits))),
                    vreinterpretq_s8_u8(vshrq_n_u8(cb0, 6)),
                );
                let sh1 = vshlq_s8(
                    vreinterpretq_s8_u8(vqtbl3q_u8(tab, vandq_u8(cb1, index_bits))),
                    vreinterpretq_s8_u8(vshrq_n_u8(cb1, 6)),
                );
                b0 = vaddw_s8(b0, vget_low_s8(sh0));
                b1 = vaddw_high_s8(b1, sh0);
                b2 = vaddw_s8(b2, vget_low_s8(sh1));
                b3 = vaddw_high_s8(b3, sh1);
            }
            let a16 = [b0, b1, b2, b3];
            for h in 0..4 {
                a32[2 * h] = vaddw_s16(a32[2 * h], vget_low_s16(a16[h]));
                a32[2 * h + 1] = vaddw_high_s16(a32[2 * h + 1], a16[h]);
            }
            i0 = stop;
        }
    }

    let by = vdupq_n_s64(octave as i64);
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

/// Zero-spill 32-row half-block NEON kernel (`T = 1..=4`): keeps `a32[8]` (8 regs) +
/// `b0..b3` (4 regs) + `c0..c3` (4 regs) + phase-split tables (3 regs) = 25 regs total,
/// eliminating ALL stack spills across octave groups!
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn cdn_half_block_tails_neon<const T: u8, const OVERWRITE: bool>(
    code: &[u8],
    row_off: usize,
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let f = cdp_fields(T);
    let drain: usize = match T {
        4 => 85,
        3 => 128,
        _ => 256,
    };
    let index_bits = vdupq_n_u8(0x3f);
    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [vdupq_n_s32(0); 8];
    let mut octave = 0u32;
    let mut tot = std::mem::MaybeUninit::<[i64; 32]>::uninit();
    let mut flushed = false;
    let has_flush = plan.has_flush;

    for gi in 0..plan.n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush[gi] {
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
                let e = plan.group_octave[gi] as u32;
                let gap = vdupq_n_s32((octave - e) as i32);
                for q in 0..8 {
                    a32[q] = vshlq_s32(a32[q], gap);
                }
            }
        }
        octave = plan.group_octave[gi] as u32;

        let i1 = plan.group_end[gi];
        let mut i0 = plan.group_first[gi];
        while i0 < i1 {
            let stop = (i0 + drain).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;
            let mut c0 = b0;
            let mut c1 = b0;
            let mut c2 = b0;
            let mut c3 = b0;

            if T == 4 {
                for i in i0..stop {
                    let col = *col_ptr.add(i) as usize;
                    let row = *row_ptr.add(i) as usize;
                    let cj = code.as_ptr().add(col * 192 + row_off);
                    let an_ptr = g.an.get_unchecked(row).as_ptr() as *const u8;
                    let bn_ptr = g.bn.get_unchecked(row).as_ptr() as *const u8;

                    let cb0 = vld1q_u8(cj);
                    let cb1 = vld1q_u8(cj.add(16));
                    let tab_a3 = vld1q_u8_x3(an_ptr);
                    let t0_0 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb0, index_bits)));
                    let t0_1 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb1, index_bits)));
                    let ob0 = vreinterpretq_s8_u8(vshrq_n_u8(cb0, 6));
                    let ob1 = vreinterpretq_s8_u8(vshrq_n_u8(cb1, 6));

                    let tab_b_hi = vld1q_u8_x2(bn_ptr.add(32));
                    let p0_0 = vshlq_s8(
                        vaddq_s8(t0_0, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(128))))),
                        ob0,
                    );
                    b0 = vaddw_s8(b0, vget_low_s8(p0_0));
                    b1 = vaddw_high_s8(b1, p0_0);
                    let p0_1 = vshlq_s8(
                        vaddq_s8(t0_1, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(144))))),
                        ob1,
                    );
                    b2 = vaddw_s8(b2, vget_low_s8(p0_1));
                    b3 = vaddw_high_s8(b3, p0_1);

                    let tab_b_lo = vld1q_u8_x2(bn_ptr);
                    let p1_0 = vshlq_s8(
                        vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(64)))),
                        ob0,
                    );
                    c0 = vaddw_s8(c0, vget_low_s8(p1_0));
                    c1 = vaddw_high_s8(c1, p1_0);
                    let p1_1 = vshlq_s8(
                        vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(80)))),
                        ob1,
                    );
                    c2 = vaddw_s8(c2, vget_low_s8(p1_1));
                    c3 = vaddw_high_s8(c3, p1_1);
                }
            } else {
                for i in i0..stop {
                    let col = *col_ptr.add(i) as usize;
                    let row = *row_ptr.add(i) as usize;
                    let cj = code.as_ptr().add(col * f * 64 + row_off);
                    let an_ptr = g.an.get_unchecked(row).as_ptr() as *const u8;
                    let bn_ptr = g.bn.get_unchecked(row).as_ptr() as *const u8;
                    let tab_a3 = vld1q_u8_x3(an_ptr);
                    let tab_a_odd = if T == 1 || T == 3 {
                        vld1q_u8(an_ptr.add(48))
                    } else {
                        tab_a3.0
                    };
                    let tab_b_lo = if T >= 2 {
                        vld1q_u8_x2(bn_ptr)
                    } else {
                        uint8x16x2_t(tab_a3.0, tab_a3.1)
                    };

                    macro_rules! look_k {
                        ($k:expr, $off:expr) => {{
                            let ixk = vld1q_u8(cj.add($k * 64 + $off));
                            let raw = if $k == 1 && T >= 2 {
                                vqtbl2q_u8(tab_b_lo, ixk)
                            } else {
                                vqtbl1q_u8(tab_a_odd, ixk)
                            };
                            vreinterpretq_s8_u8(raw)
                        }};
                    }

                    macro_rules! step_h {
                        ($plo:ident, $phi:ident, $qlo:ident, $qhi:ident, $off:expr) => {{
                            let cb = vld1q_u8(cj.add($off));
                            let ix = vandq_u8(cb, index_bits);
                            let ob = vreinterpretq_s8_u8(vshrq_n_u8(cb, 6));
                            let mut p0 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, ix));
                            p0 = vaddq_s8(p0, look_k!(1, $off));
                            p0 = vshlq_s8(p0, ob);
                            $plo = vaddw_s8($plo, vget_low_s8(p0));
                            $phi = vaddw_high_s8($phi, p0);
                            if T == 3 {
                                let p1 = vshlq_s8(look_k!(2, $off), ob);
                                $qlo = vaddw_s8($qlo, vget_low_s8(p1));
                                $qhi = vaddw_high_s8($qhi, p1);
                            }
                        }};
                    }

                    step_h!(b0, b1, c0, c1, 0);
                    step_h!(b2, b3, c2, c3, 16);
                }
            }

            let a16 = [b0, b1, b2, b3];
            let q16 = [c0, c1, c2, c3];
            for h in 0..4 {
                let comb = if T == 4 {
                    vaddq_s16(vshlq_n_s16::<1>(a16[h]), q16[h])
                } else if T == 3 {
                    vaddq_s16(a16[h], q16[h])
                } else {
                    a16[h]
                };
                a32[2 * h] = vaddw_s16(a32[2 * h], vget_low_s16(comb));
                a32[2 * h + 1] = vaddw_high_s16(a32[2 * h + 1], comb);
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

/// Ultra-tight zero-`tot` `T = 4` 64-row NEON kernel when `!plan.has_flush` (common G128 hot path):
/// zero `tot[64]` stack allocation, zero mid-loop flush branches, direct `vst1q_s64` output!
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn cdn_block_t4_noflush_neon<const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    const DRAIN_T4: usize = 85;
    let index_bits = vdupq_n_u8(0x3f);
    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let an_base = g.an.as_ptr() as *const u8;
    let bn_base = g.bn.as_ptr() as *const u8;
    let code_ptr = code.as_ptr();
    let mut a32 = [vdupq_n_s32(0); 16];
    let mut octave = plan.group_octave[0] as u32;

    for gi in 0..plan.n_groups {
        let e = *plan.group_octave.get_unchecked(gi) as u32;
        if gi > 0 {
            let gap = vdupq_n_s32((octave - e) as i32);
            for q in 0..16 {
                a32[q] = vshlq_s32(a32[q], gap);
            }
            octave = e;
        }
        let i1 = *plan.group_end.get_unchecked(gi);
        let mut i0 = *plan.group_first.get_unchecked(gi);
        while i0 < i1 {
            let stop = (i0 + DRAIN_T4).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;
            let mut b4 = b0;
            let mut b5 = b0;
            let mut b6 = b0;
            let mut b7 = b0;
            let mut c0 = b0;
            let mut c1 = b0;
            let mut c2 = b0;
            let mut c3 = b0;
            let mut c4 = b0;
            let mut c5 = b0;
            let mut c6 = b0;
            let mut c7 = b0;

            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let cj = code_ptr.add(col * 192);
                let an_ptr = an_base.add(row * 64);
                let bn_ptr = bn_base.add(row * 64);

                let cb0 = vld1q_u8(cj);
                let cb1 = vld1q_u8(cj.add(16));
                let cb2 = vld1q_u8(cj.add(32));
                let cb3 = vld1q_u8(cj.add(48));
                let tab_a3 = vld1q_u8_x3(an_ptr);

                let t0_0 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb0, index_bits)));
                let t0_1 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb1, index_bits)));
                let t0_2 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb2, index_bits)));
                let t0_3 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb3, index_bits)));

                let ob0 = vreinterpretq_s8_u8(vshrq_n_u8(cb0, 6));
                let ob1 = vreinterpretq_s8_u8(vshrq_n_u8(cb1, 6));
                let ob2 = vreinterpretq_s8_u8(vshrq_n_u8(cb2, 6));
                let ob3 = vreinterpretq_s8_u8(vshrq_n_u8(cb3, 6));

                let tab_b_hi = vld1q_u8_x2(bn_ptr.add(32));
                let p0_0 = vshlq_s8(
                    vaddq_s8(t0_0, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(128))))),
                    ob0,
                );
                b0 = vaddw_s8(b0, vget_low_s8(p0_0));
                b1 = vaddw_high_s8(b1, p0_0);
                let p0_1 = vshlq_s8(
                    vaddq_s8(t0_1, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(144))))),
                    ob1,
                );
                b2 = vaddw_s8(b2, vget_low_s8(p0_1));
                b3 = vaddw_high_s8(b3, p0_1);
                let p0_2 = vshlq_s8(
                    vaddq_s8(t0_2, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(160))))),
                    ob2,
                );
                b4 = vaddw_s8(b4, vget_low_s8(p0_2));
                b5 = vaddw_high_s8(b5, p0_2);
                let p0_3 = vshlq_s8(
                    vaddq_s8(t0_3, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(176))))),
                    ob3,
                );
                b6 = vaddw_s8(b6, vget_low_s8(p0_3));
                b7 = vaddw_high_s8(b7, p0_3);

                let tab_b_lo = vld1q_u8_x2(bn_ptr);
                let p1_0 = vshlq_s8(
                    vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(64)))),
                    ob0,
                );
                c0 = vaddw_s8(c0, vget_low_s8(p1_0));
                c1 = vaddw_high_s8(c1, p1_0);
                let p1_1 = vshlq_s8(
                    vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(80)))),
                    ob1,
                );
                c2 = vaddw_s8(c2, vget_low_s8(p1_1));
                c3 = vaddw_high_s8(c3, p1_1);
                let p1_2 = vshlq_s8(
                    vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(96)))),
                    ob2,
                );
                c4 = vaddw_s8(c4, vget_low_s8(p1_2));
                c5 = vaddw_high_s8(c5, p1_2);
                let p1_3 = vshlq_s8(
                    vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(112)))),
                    ob3,
                );
                c6 = vaddw_s8(c6, vget_low_s8(p1_3));
                c7 = vaddw_high_s8(c7, p1_3);
            }

            let a16 = [b0, b1, b2, b3, b4, b5, b6, b7];
            let q16 = [c0, c1, c2, c3, c4, c5, c6, c7];
            for h in 0..8 {
                let comb = vaddq_s16(vshlq_n_s16::<1>(a16[h]), q16[h]);
                a32[2 * h] = vaddw_s16(a32[2 * h], vget_low_s16(comb));
                a32[2 * h + 1] = vaddw_high_s16(a32[2 * h + 1], comb);
            }
            i0 = stop;
        }
    }

    let by = vdupq_n_s64((octave + 1) as i64);
    finish_no_flush_neon::<16, OVERWRITE>(&a32, by, acc, live_rows);
}

/// Ultra-tight zero-spill, zero-`tot` `T = 4` 32-row half-block NEON kernel when `!plan.has_flush`!
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn cdn_half_block_t4_noflush_neon<const OVERWRITE: bool>(
    code: &[u8],
    row_off: usize,
    plan: &CdpTilePlan,
    g: &CdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    const DRAIN_T4: usize = 85;
    let index_bits = vdupq_n_u8(0x3f);
    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let an_base = g.an.as_ptr() as *const u8;
    let bn_base = g.bn.as_ptr() as *const u8;
    let code_ptr = code.as_ptr().add(row_off);
    let mut a32 = [vdupq_n_s32(0); 8];
    let mut octave = plan.group_octave[0] as u32;

    for gi in 0..plan.n_groups {
        let e = *plan.group_octave.get_unchecked(gi) as u32;
        if gi > 0 {
            let gap = vdupq_n_s32((octave - e) as i32);
            for q in 0..8 {
                a32[q] = vshlq_s32(a32[q], gap);
            }
            octave = e;
        }
        let i1 = *plan.group_end.get_unchecked(gi);
        let mut i0 = *plan.group_first.get_unchecked(gi);
        while i0 < i1 {
            let stop = (i0 + DRAIN_T4).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;
            let mut c0 = b0;
            let mut c1 = b0;
            let mut c2 = b0;
            let mut c3 = b0;

            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let cj = code_ptr.add(col * 192);
                let an_ptr = an_base.add(row * 64);
                let bn_ptr = bn_base.add(row * 64);

                let cb0 = vld1q_u8(cj);
                let cb1 = vld1q_u8(cj.add(16));
                let tab_a3 = vld1q_u8_x3(an_ptr);
                let t0_0 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb0, index_bits)));
                let t0_1 = vreinterpretq_s8_u8(vqtbl3q_u8(tab_a3, vandq_u8(cb1, index_bits)));
                let ob0 = vreinterpretq_s8_u8(vshrq_n_u8(cb0, 6));
                let ob1 = vreinterpretq_s8_u8(vshrq_n_u8(cb1, 6));

                let tab_b_hi = vld1q_u8_x2(bn_ptr.add(32));
                let p0_0 = vshlq_s8(
                    vaddq_s8(t0_0, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(128))))),
                    ob0,
                );
                b0 = vaddw_s8(b0, vget_low_s8(p0_0));
                b1 = vaddw_high_s8(b1, p0_0);
                let p0_1 = vshlq_s8(
                    vaddq_s8(t0_1, vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_hi, vld1q_u8(cj.add(144))))),
                    ob1,
                );
                b2 = vaddw_s8(b2, vget_low_s8(p0_1));
                b3 = vaddw_high_s8(b3, p0_1);

                let tab_b_lo = vld1q_u8_x2(bn_ptr);
                let p1_0 = vshlq_s8(
                    vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(64)))),
                    ob0,
                );
                c0 = vaddw_s8(c0, vget_low_s8(p1_0));
                c1 = vaddw_high_s8(c1, p1_0);
                let p1_1 = vshlq_s8(
                    vreinterpretq_s8_u8(vqtbl2q_u8(tab_b_lo, vld1q_u8(cj.add(80)))),
                    ob1,
                );
                c2 = vaddw_s8(c2, vget_low_s8(p1_1));
                c3 = vaddw_high_s8(c3, p1_1);
            }

            let a16 = [b0, b1, b2, b3];
            let q16 = [c0, c1, c2, c3];
            for h in 0..4 {
                let comb = vaddq_s16(vshlq_n_s16::<1>(a16[h]), q16[h]);
                a32[2 * h] = vaddw_s16(a32[2 * h], vget_low_s16(comb));
                a32[2 * h + 1] = vaddw_high_s16(a32[2 * h + 1], comb);
            }
            i0 = stop;
        }
    }

    let by = vdupq_n_s64((octave + 1) as i64);
    finish_no_flush_neon::<8, OVERWRITE>(&a32, by, acc, live_rows);
}

#[cfg(test)]
mod tests {
    use super::*;
    use twindragon_core::{
        emit_terms, enumerate_rate_class, matvec_ref, terms_to_vector, EmitRule,
    };

    fn rand_syms(rows: usize, chunks: usize, tail_len: u8, seed: u64) -> Vec<Symbol> {
        let cb = enumerate_rate_class(tail_len);
        let mut s = seed;
        let mut out = Vec::with_capacity(rows * chunks);
        for _ in 0..(rows * chunks) {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            out.push(cb[((s >> 32) as usize) % cb.len()]);
        }
        out
    }

    fn rand_numerals(chunks: usize, max_oct: u8, seed: u64) -> Vec<CodedNumeral> {
        let mut s = seed;
        let mut out = Vec::with_capacity(chunks);
        for _ in 0..chunks {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            if ((s >> 60) & 7) == 0 {
                out.push(CodedNumeral::ZERO);
            } else {
                let u = ((s >> 32) as usize % 24) as u8;
                let t = ((s >> 40) & 1) as u8;
                let o = ((s >> 44) as u8) % (max_oct + 1);
                out.push(CodedNumeral::new(u, t, o));
            }
        }
        out
    }

    #[test]
    fn verify_coded_permute_bit_exact_all_tails_and_batches() {
        let shapes = [(1usize, 1usize), (17, 13), (65, 270), (131, 69)];
        for tail_len in 0..=4u8 {
            for &(rows, chunks) in &shapes {
                let syms = rand_syms(rows, chunks, tail_len, 0xFACE ^ (tail_len as u64) ^ (rows as u64));
                let mat = CodedPermuteMatrix::from_symbols(&syms, rows, chunks, tail_len);

                // Test single-vector coded GEMV (wide octaves 0..10 to trigger flush!), par, and batch=4
                let xs: Vec<Vec<CodedNumeral>> = (0..4)
                    .map(|v| rand_numerals(chunks, 10, 0x100 + v * 997 + chunks as u64))
                    .collect();
                let mut refs = Vec::new();
                for v in 0..4 {
                    let mut x_i32 = Vec::with_capacity(chunks * 4);
                    for &num in &xs[v] {
                        x_i32.extend_from_slice(&num.decode_x2().0);
                    }
                    let mut r = vec![0i64; rows];
                    matvec_ref(&syms, rows, chunks, &x_i32, &mut r);
                    refs.push(r);
                }

                let mut got = vec![0i64; rows];
                mat.gemv_coded(&xs[0], &mut got).unwrap();
                assert_eq!(got, refs[0], "gemv_coded mismatch T={tail_len} {rows}x{chunks}");

                let mut got_par = vec![0i64; rows];
                mat.gemv_coded_par(&xs[0], &mut got_par, 4).unwrap();
                assert_eq!(got_par, refs[0], "gemv_coded_par mismatch T={tail_len} {rows}x{chunks}");

                let x_refs: Vec<&[CodedNumeral]> = xs.iter().map(|v| v.as_slice()).collect();
                let mut batch_out = vec![0i64; 4 * rows];
                mat.gemm_coded(&x_refs, &mut batch_out, rows).unwrap();
                for v in 0..4 {
                    assert_eq!(
                        &batch_out[v * rows..(v + 1) * rows],
                        refs[v].as_slice(),
                        "gemm_coded[{v}] mismatch T={tail_len} {rows}x{chunks}"
                    );
                }

                // Test multi-term gemv_terms via emit_terms!
                let mut raw_sum = vec![0i64; chunks * 4];
                for (i, v) in raw_sum.iter_mut().enumerate() {
                    *v = ((i as i64 * 7919) % 1000) - 500;
                }
                let emitted = emit_terms(
                    &raw_sum,
                    EmitRule {
                        max_terms: 3,
                        window: 12,
                    },
                )
                .unwrap();
                let x_terms = terms_to_vector(&emitted.terms, chunks);
                let mut ref_t = vec![0i64; rows];
                matvec_ref(&syms, rows, chunks, &x_terms, &mut ref_t);
                let mut got_t = vec![0i64; rows];
                mat.gemv_terms(&emitted.terms, &mut got_t).unwrap();
                assert_eq!(got_t, ref_t, "gemv_terms mismatch T={tail_len} {rows}x{chunks}");

                // Verify overwrite full-block & 32-row half-block kernels match bit-for-bit!
                let t_plans = build_plans_for_terms_with_table(&mat.table, &emitted.terms, chunks).unwrap();
                let block_stride = chunks * mat.fields * 64;
                for b in 0..mat.n_blocks {
                    let first = b * 64;
                    let hi = (rows - first).min(64);
                    let blk = &mat.code[b * block_stride..(b + 1) * block_stride];
                    let mut ov = [0x1234_5678i64; 64];
                    run_raw_block_with_plans_overwrite(blk, &t_plans, &mat.table, &mut ov[..hi], hi);
                    assert_eq!(
                        &ov[..hi],
                        &ref_t[first..first + hi],
                        "overwrite block mismatch T={tail_len} {rows}x{chunks} b={b}"
                    );
                    let hi0 = hi.min(32);
                    let mut ov0 = [-999i64; 32];
                    run_raw_half_block_with_plans_overwrite(
                        blk,
                        0,
                        &t_plans,
                        &mat.table,
                        &mut ov0[..hi0],
                        hi0,
                    );
                    assert_eq!(
                        &ov0[..hi0],
                        &ref_t[first..first + hi0],
                        "overwrite half0 mismatch T={tail_len} {rows}x{chunks} b={b}"
                    );
                    if hi > 32 {
                        let hi1 = hi - 32;
                        let mut ov1 = [777i64; 32];
                        run_raw_half_block_with_plans_overwrite(
                            blk,
                            1,
                            &t_plans,
                            &mat.table,
                            &mut ov1[..hi1],
                            hi1,
                        );
                        assert_eq!(
                            &ov1[..hi1],
                            &ref_t[first + 32..first + 32 + hi1],
                            "overwrite half1 mismatch T={tail_len} {rows}x{chunks} b={b}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn verify_coded_key_store_qk_and_value_store_av_bit_exact() {
        // 1. Q*K via CodedKeyStore (137 keys x 32 chunks = head_dim 128)
        let n_keys = 137usize;
        let chunks = 32usize;
        let key_syms = rand_syms(n_keys, chunks, 0, 0xAAAA);
        let mut ks = CodedKeyStore::new(chunks);
        for k in 0..n_keys {
            ks.append_symbols(&key_syms[k * chunks..(k + 1) * chunks]).unwrap();
        }
        assert_eq!(ks.len(), n_keys);

        let q = rand_numerals(chunks, 8, 0xBBBB);
        let mut q_i32 = Vec::with_capacity(chunks * 4);
        for &n in &q {
            q_i32.extend_from_slice(&n.decode_x2().0);
        }
        let mut ref_qk = vec![0i64; n_keys];
        matvec_ref(&key_syms, n_keys, chunks, &q_i32, &mut ref_qk);
        let mut got_qk = vec![0i64; n_keys];
        ks.scores_coded(&q, &mut got_qk).unwrap();
        assert_eq!(got_qk, ref_qk, "CodedKeyStore Q*K mismatch");

        // 2. A*V via CodedValueStore (head_dim = 128, seq_chunks = 67 => seq_len = 268)
        let head_dim = 128usize;
        let seq_chunks = 67usize;
        let v_syms = rand_syms(head_dim, seq_chunks, 0, 0xCCCC); // [head_dim][seq_chunks]
        let mut vs = CodedValueStore::new(head_dim);
        for c in 0..seq_chunks {
            let col: Vec<Symbol> = (0..head_dim).map(|d| v_syms[d * seq_chunks + c]).collect();
            vs.append_seq_chunk(&col).unwrap();
        }
        let attn_raw: Vec<i64> = (0..seq_chunks * 4)
            .map(|i| ((i * 131 + 17) % 256) as i64)
            .collect();
        let em_a = emit_terms(
            &attn_raw,
            EmitRule {
                max_terms: 3,
                window: 16,
            },
        )
        .unwrap();
        let a_vec = terms_to_vector(&em_a.terms, seq_chunks);
        let mut ref_av = vec![0i64; head_dim];
        matvec_ref(&v_syms, head_dim, seq_chunks, &a_vec, &mut ref_av);
        let mut got_av = vec![0i64; head_dim];
        vs.output_terms(&em_a.terms, &mut got_av).unwrap();
        assert_eq!(got_av, ref_av, "CodedValueStore A*V mismatch");
    }
}

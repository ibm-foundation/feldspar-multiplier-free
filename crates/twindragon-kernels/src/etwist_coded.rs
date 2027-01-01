// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Zero-bloat bit-packed 0-float / 0-multiply Code x Code GEMV kernels for `E-Twist`
//! (`Td-e2` at `T = 2` and `Td-e3` at `T = 3`).
//!
//! Algebraic & memory properties:
//! - Stores `E8`-glued 8-weight pairs `(chunk 2p, chunk 2p+1)` in 64-row block-major bit-packed
//!   form (`[n_blocks][n_pairs][pair_bytes]`) at **exact wire rate (0% RAM expansion)**:
//!   - `Td-e2` (`T = 2`): `20 bits / 8 weights` = `160 B / 64-row pair` = `80 B / 256w`
//!     = **`2.500 bpw`** payload (`+ 4 B` G128 scales = `84 B / 256w` = **`2.625 bpw`** total).
//!     - `[0..64]`:   `b0[lane] = (h0 & 0x7F) | ((d0 & 1) << 7)`
//!     - `[64..128]`: `b1[lane] = (h1 & 0x7F) | (((d0 >> 1) & 1) << 7)`
//!     - `[128..160]`: 4-bit nibbles `(d1_0 | (d1_1 << 2))` packed low=rows `0..32`, high=rows `32..64`
//!   - `Td-e3` (`T = 3`): `24 bits / 8 weights` = `192 B / 64-row pair` = `96 B / 256w`
//!     = **`3.000 bpw`** payload (`+ 4 B` G128 scales = `100 B / 256w` = **`3.125 bpw`** total).
//!     - `[0..64]`:   `b0[lane] = (h0 & 0x7F) | ((d0 & 1) << 7)`
//!     - `[64..128]`: `b1[lane] = (h1 & 0x7F) | (((d0 >> 1) & 1) << 7)`
//!     - `[128..192]`: `t[lane] = (d1_0 | (d2_0 << 2)) | ((d1_1 | (d2_1 << 2)) << 4)`
//! - Streams directly through `CdpTilePlan` + static `ETwistCdpTable` (derived from `CdpTable`):
//!   **ZERO floats, ZERO multiplies** in the inner loop!
//! - Because `E-Twist` heads span `slot = octave*2 + twist in 0..5` (`octave <= 2`, `120` live heads
//!   + `h = 120` ZERO), the octave-shifted head and tail dot products sum cleanly inside signed `i8`
//!   (`|S| <= 60` for `T = 2`, `|S| <= 120` for `T = 3`) with bit-exact `i64` parity against
//!   [`twindragon_core::matvec_ref`] and [`crate::CodedPermuteMatrix`].

use twindragon_core::{
    CdpTable, CodedNumeral, CodedTerm, Symbol, CDP_ROWS,
};

use crate::coded_kernels::{build_plans_for_terms_with_table, CdpTilePlan};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Static lookup mapping 7-bit `E-Twist` head `h in 0..128` -> `(slot << 4)`, where
/// `slot = h / 24 in 0..5` for live heads (`h < 120`) and `slot = 5` (`80`) for ZERO (`h >= 120`).
const SLOT_SH4: [u8; 128] = {
    let mut t = [5u8 << 4; 128];
    let mut h = 0usize;
    while h < 120 {
        t[h] = ((h / 24) as u8) << 4;
        h += 1;
    }
    t
};

/// Exact byte stride of one 64-row `E8`-glued pair (2 chunks = 8 weights x 64 rows = 512 weights)
/// in [`ETwistCodedMatrix`] for `tail_len in {2, 3}`.
#[inline]
pub const fn etwist_coded_pair_bytes(tail_len: u8) -> usize {
    match tail_len {
        2 => 160, // 64 B b0 + 64 B b1 + 32 B d1_nibbles -> 2.500 bpw (80 B / 256w)
        3 => 192, // 64 B b0 + 64 B b1 + 64 B d12_bytes  -> 3.000 bpw (96 B / 256w)
        _ => panic!("etwist_coded_pair_bytes supports tail_len 2 (Td-e2) or 3 (Td-e3)"),
    }
}

/// Static Code x Code signed-byte lookup table for `E-Twist` (`T = 2` or `T = 3`), derived directly
/// from [`CdpTable`] with weight octave shifts baked in (`oct in {0, 1, 2}`).
///
/// Every per-chunk sum fits in signed `i8` (`|S| <= 60` for `T = 2`, `|S| <= 120` for `T = 3`),
/// scaled by `1/2` (restored by `<< (octave + 1)` on flush, identical to `CdpTable`).
#[derive(Clone)]
pub struct ETwistCdpTable {
    pub tail_len: u8,
    /// `head[row][h]` for `h in 0..120` (`slot = h/24, u = h%24`), `0` for `h in 120..128`.
    pub head: [[i8; 128]; CDP_ROWS],
    /// `tail_d01[row][(slot << 4) | d0 | (d1 << 2)]` for `slot in 0..5`, `0` for `slot >= 5`.
    pub tail_d01: [[i8; 128]; CDP_ROWS],
    /// `tail_d2[row][(slot << 2) | d2]` for `T = 3` (`slot in 0..5`), `0` for `slot >= 5` or `T = 2`.
    pub tail_d2: [[i8; 64]; CDP_ROWS],
}

impl ETwistCdpTable {
    /// Build and self-verify the static `ETwistCdpTable` for `tail_len in {2, 3}`.
    pub fn build(tail_len: u8) -> Self {
        assert!(
            tail_len == 2 || tail_len == 3,
            "ETwistCdpTable supports tail_len 2 or 3 (got {tail_len})"
        );
        let cdp = CdpTable::build(tail_len);
        let mut head = [[0i8; 128]; CDP_ROWS];
        let mut tail_d01 = [[0i8; 128]; CDP_ROWS];
        let mut tail_d2 = [[0i8; 64]; CDP_ROWS];

        for row in 0..48usize {
            let mut max_h = 0i32;
            let mut max_01 = 0i32;
            let mut max_2 = 0i32;
            for h in 0..120usize {
                let slot = h / 24;
                let u = h % 24;
                let oct = slot / 2;
                let tw = slot & 1;
                let v = (cdp.an[row][tw * 24 + u] as i32) << oct;
                assert!((-127..=127).contains(&v), "ETwist head overflow: {v}");
                head[row][h] = v as i8;
                max_h = max_h.max(v.abs());
            }
            for slot in 0..5usize {
                let oct = slot / 2;
                let tw = slot & 1;
                for dd in 0..16usize {
                    let v = (cdp.bn[row][tw * 16 + dd] as i32) << oct;
                    assert!((-127..=127).contains(&v), "ETwist tail_d01 overflow: {v}");
                    tail_d01[row][(slot << 4) | dd] = v as i8;
                    max_01 = max_01.max(v.abs());
                }
                if tail_len == 3 {
                    for d2 in 0..4usize {
                        let v = (cdp.an[row][48 + tw * 4 + d2] as i32) << oct;
                        assert!((-127..=127).contains(&v), "ETwist tail_d2 overflow: {v}");
                        tail_d2[row][(slot << 2) | d2] = v as i8;
                        max_2 = max_2.max(v.abs());
                    }
                }
            }
            assert!(
                max_h + max_01 <= 64 && max_h + max_01 + max_2 <= 127,
                "ETwist i8 lane overflow bound exceeded: h={max_h} d01={max_01} d2={max_2}"
            );
        }

        Self {
            tail_len,
            head,
            tail_d01,
            tail_d2,
        }
    }

    /// Return a process-wide cached `&'static ETwistCdpTable` for `tail_len in {2, 3}` so every
    /// layer shares one L1-hot static table with zero per-layer RAM or stack overhead.
    pub fn shared(tail_len: u8) -> &'static Self {
        use std::sync::OnceLock;
        static TAB_T2: OnceLock<Box<ETwistCdpTable>> = OnceLock::new();
        static TAB_T3: OnceLock<Box<ETwistCdpTable>> = OnceLock::new();
        match tail_len {
            2 => TAB_T2.get_or_init(|| Box::new(Self::build(2))),
            3 => TAB_T3.get_or_init(|| Box::new(Self::build(3))),
            _ => panic!("ETwistCdpTable::shared supports tail_len 2 or 3 (got {tail_len})"),
        }
    }
}

#[inline]
fn encode_etwist_head(sym: Symbol, tail_len: u8) -> u8 {
    if sym.is_zero {
        120
    } else {
        assert_eq!(
            sym.tail_len, tail_len,
            "ETwistCodedMatrix(T={tail_len}) received symbol with T={}",
            sym.tail_len
        );
        let slot = sym.octave * 2 + sym.twist;
        assert!(
            slot < 5,
            "symbol out of E-Twist head range: octave={} twist={}",
            sym.octave,
            sym.twist
        );
        slot * 24 + sym.unit
    }
}

/// Pack a row-major slice of `E-Twist` `E8`-glued [`Symbol`]s (`rows * chunks`) into 64-row
/// block-major bit-packed bytes (`[n_blocks][n_pairs][pair_bytes]`).
///
/// Exact payload rate: `2.500 bpw` (`T = 2`, `160 B / 64-row pair`) or `3.000 bpw` (`T = 3`,
/// `192 B / 64-row pair`).
pub fn pack_etwist_coded_blocks_from_symbols(
    symbols: &[Symbol],
    rows: usize,
    chunks: usize,
    tail_len: u8,
) -> Vec<u8> {
    assert_eq!(symbols.len(), rows * chunks);
    assert!(
        tail_len == 2 || tail_len == 3,
        "ETwistCodedMatrix supports tail_len 2 or 3 (got {tail_len})"
    );
    let n_blocks = (rows + 63) / 64;
    let n_pairs = (chunks + 1) / 2;
    let pbytes = etwist_coded_pair_bytes(tail_len);
    let block_stride = n_pairs * pbytes;
    let mut code = vec![0u8; n_blocks * block_stride];

    for b in 0..n_blocks {
        let r0 = b * 64;
        let hi = (rows - r0).min(64);
        let blk = &mut code[b * block_stride..(b + 1) * block_stride];
        for p in 0..n_pairs {
            let dst = &mut blk[p * pbytes..(p + 1) * pbytes];
            // Default all 64 lanes to ZERO (h0 = 120, h1 = 120, d0 = 0, tails = 0).
            dst[0..64].fill(120);
            dst[64..128].fill(120);
            let c0 = 2 * p;
            let c1 = c0 + 1;
            for lane in 0..hi {
                let row_syms = &symbols[(r0 + lane) * chunks..(r0 + lane + 1) * chunks];
                let sa = row_syms[c0];
                let sb = if c1 < chunks { row_syms[c1] } else { Symbol::ZERO };
                assert!(
                    sa.is_zero || sb.is_zero || sa.digits[0] == sb.digits[0],
                    "ETwist E8 glue mismatch at row={} pair={p}: a.d0={} b.d0={}",
                    r0 + lane,
                    sa.digits[0],
                    sb.digits[0]
                );
                let h0 = encode_etwist_head(sa, tail_len);
                let h1 = encode_etwist_head(sb, tail_len);
                let d0 = if !sa.is_zero {
                    sa.digits[0] & 3
                } else if !sb.is_zero {
                    sb.digits[0] & 3
                } else {
                    0
                };
                dst[lane] = h0 | ((d0 & 1) << 7);
                dst[64 + lane] = h1 | (((d0 >> 1) & 1) << 7);
                if tail_len == 2 {
                    let d1_0 = if sa.is_zero { 0 } else { sa.digits[1] & 3 };
                    let d1_1 = if sb.is_zero { 0 } else { sb.digits[1] & 3 };
                    let nib = d1_0 | (d1_1 << 2);
                    if lane < 32 {
                        dst[128 + lane] |= nib;
                    } else {
                        dst[128 + (lane - 32)] |= nib << 4;
                    }
                } else {
                    let d12_0 = if sa.is_zero {
                        0
                    } else {
                        (sa.digits[1] & 3) | ((sa.digits[2] & 3) << 2)
                    };
                    let d12_1 = if sb.is_zero {
                        0
                    } else {
                        (sb.digits[1] & 3) | ((sb.digits[2] & 3) << 2)
                    };
                    dst[128 + lane] = d12_0 | (d12_1 << 4);
                }
            }
        }
    }
    code
}

/// Pack row-major canonical 20-bit (`T = 2`) or 24-bit (`T = 3`) `E8`-glued pair words
/// (`rows * (chunks / 2)`) directly into 64-row block-major bit-packed bytes.
pub fn pack_etwist_coded_blocks_from_pairs(
    pairs: &[u32],
    rows: usize,
    chunks: usize,
    tail_len: u8,
) -> Vec<u8> {
    assert_eq!(chunks % 2, 0, "pack_etwist_coded_blocks_from_pairs requires even chunks");
    assert!(tail_len == 2 || tail_len == 3);
    let n_pairs = chunks / 2;
    assert_eq!(pairs.len(), rows * n_pairs);
    let n_blocks = (rows + 63) / 64;
    let pbytes = etwist_coded_pair_bytes(tail_len);
    let block_stride = n_pairs * pbytes;
    let mut code = vec![0u8; n_blocks * block_stride];

    for b in 0..n_blocks {
        let r0 = b * 64;
        let hi = (rows - r0).min(64);
        let blk = &mut code[b * block_stride..(b + 1) * block_stride];
        for p in 0..n_pairs {
            let dst = &mut blk[p * pbytes..(p + 1) * pbytes];
            dst[0..64].fill(120);
            dst[64..128].fill(120);
            for lane in 0..hi {
                let word = pairs[(r0 + lane) * n_pairs + p];
                let h0 = (word & 0x7F) as u8;
                let h1 = ((word >> 7) & 0x7F) as u8;
                let d0 = ((word >> 14) & 0x3) as u8;
                dst[lane] = h0 | ((d0 & 1) << 7);
                dst[64 + lane] = h1 | (((d0 >> 1) & 1) << 7);
                if tail_len == 2 {
                    let nib = ((word >> 16) & 0xF) as u8;
                    if lane < 32 {
                        dst[128 + lane] |= nib;
                    } else {
                        dst[128 + (lane - 32)] |= nib << 4;
                    }
                } else {
                    dst[128 + lane] = ((word >> 16) & 0xFF) as u8;
                }
            }
        }
    }
    code
}

/// Unpack 64-row block-major bit-packed `E-Twist` bytes back into row-major [`Symbol`]s (`rows * chunks`).
pub fn unpack_etwist_coded_blocks_to_symbols(
    code: &[u8],
    rows: usize,
    chunks: usize,
    tail_len: u8,
) -> Vec<Symbol> {
    assert!(tail_len == 2 || tail_len == 3);
    let n_blocks = (rows + 63) / 64;
    let n_pairs = (chunks + 1) / 2;
    let pbytes = etwist_coded_pair_bytes(tail_len);
    let block_stride = n_pairs * pbytes;
    assert_eq!(code.len(), n_blocks * block_stride);

    let decode_one = |h: u8, d0: u8, d1: u8, d2: u8| -> Symbol {
        if h >= 120 {
            Symbol::ZERO
        } else {
            let slot = h / 24;
            let unit = h % 24;
            let oct = slot / 2;
            let tw = slot & 1;
            Symbol::general(unit, tw, oct, tail_len, [d0, d1, d2, 0])
        }
    };

    let mut syms = vec![Symbol::ZERO; rows * chunks];
    for r in 0..rows {
        let b = r / 64;
        let lane = r % 64;
        let blk = &code[b * block_stride..(b + 1) * block_stride];
        let dst_row = &mut syms[r * chunks..(r + 1) * chunks];
        for p in 0..n_pairs {
            let pj = &blk[p * pbytes..(p + 1) * pbytes];
            let v0 = pj[lane];
            let v1 = pj[64 + lane];
            let h0 = v0 & 0x7F;
            let h1 = v1 & 0x7F;
            let d0 = (v0 >> 7) | ((v1 >> 6) & 2);
            let (d1_0, d2_0, d1_1, d2_1) = if tail_len == 2 {
                let tb = pj[128 + (lane & 31)];
                let nib = if lane < 32 { tb & 0xF } else { tb >> 4 };
                (nib & 3, 0, (nib >> 2) & 3, 0)
            } else {
                let tb = pj[128 + lane];
                (tb & 3, (tb >> 2) & 3, (tb >> 4) & 3, (tb >> 6) & 3)
            };
            let c0 = 2 * p;
            dst_row[c0] = decode_one(h0, d0, d1_0, d2_0);
            if c0 + 1 < chunks {
                dst_row[c0 + 1] = decode_one(h1, d0, d1_1, d2_1);
            }
        }
    }
    syms
}

/// 64-row block-major bit-packed 0-float Code x Code matrix for `E-Twist`
/// (`Td-e2` at `2.500 bpw` payload / `2.625 bpw` w/ G128;
///  `Td-e3` at `3.000 bpw` payload / `3.125 bpw` w/ G128).
#[derive(Clone)]
pub struct ETwistCodedMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub n_pairs: usize,
    pub n_blocks: usize,
    pub tail_len: u8,
    pub pair_bytes: usize,
    pub table: ETwistCdpTable,
    pub plan_table: CdpTable,
    pub code: Vec<u8>,
}

impl ETwistCodedMatrix {
    /// Pack row-major `E-Twist` `E8`-glued [`Symbol`]s (`rows * chunks`) at exact native wire rate.
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize, tail_len: u8) -> Self {
        let code = pack_etwist_coded_blocks_from_symbols(symbols, rows, chunks, tail_len);
        Self {
            rows,
            chunks,
            n_pairs: (chunks + 1) / 2,
            n_blocks: (rows + 63) / 64,
            tail_len,
            pair_bytes: etwist_coded_pair_bytes(tail_len),
            table: ETwistCdpTable::build(tail_len),
            plan_table: CdpTable::build(tail_len),
            code,
        }
    }

    /// Pack directly from row-major canonical 20-bit / 24-bit `E8`-glued pair words.
    pub fn from_glued_pairs(pairs: &[u32], rows: usize, chunks: usize, tail_len: u8) -> Self {
        let code = pack_etwist_coded_blocks_from_pairs(pairs, rows, chunks, tail_len);
        Self {
            rows,
            chunks,
            n_pairs: chunks / 2,
            n_blocks: (rows + 63) / 64,
            tail_len,
            pair_bytes: etwist_coded_pair_bytes(tail_len),
            table: ETwistCdpTable::build(tail_len),
            plan_table: CdpTable::build(tail_len),
            code,
        }
    }

    /// Construct directly from pre-packed 64-row block-major `E-Twist` code bytes (zero-repack load).
    pub fn from_raw_code(
        rows: usize,
        chunks: usize,
        tail_len: u8,
        code: Vec<u8>,
    ) -> Result<Self, String> {
        if tail_len != 2 && tail_len != 3 {
            return Err(format!("invalid E-Twist tail_len {tail_len} (expected 2 or 3)"));
        }
        let n_blocks = (rows + 63) / 64;
        let n_pairs = (chunks + 1) / 2;
        let pair_bytes = etwist_coded_pair_bytes(tail_len);
        let expected = n_blocks * n_pairs * pair_bytes;
        if code.len() != expected {
            return Err(format!(
                "ETwistCodedMatrix code len mismatch: got {}, expected {expected}",
                code.len()
            ));
        }
        Ok(Self {
            rows,
            chunks,
            n_pairs,
            n_blocks,
            tail_len,
            pair_bytes,
            table: ETwistCdpTable::build(tail_len),
            plan_table: CdpTable::build(tail_len),
            code,
        })
    }

    /// Resident payload bytes per scalar weight (`0.3125` for `T=2`, `0.375` for `T=3`).
    #[inline]
    pub fn weight_bytes_per_weight(&self) -> f64 {
        (self.pair_bytes as f64) / (64.0 * 8.0)
    }

    /// Exact resident payload bits per weight (`2.500` for `Td-e2`, `3.000` for `Td-e3`).
    #[inline]
    pub fn bits_per_weight(&self) -> f64 {
        self.weight_bytes_per_weight() * 8.0
    }

    /// Exact resident bits per weight including `G128` 2-byte scales (`2.625` / `3.125 bpw`).
    #[inline]
    pub fn bits_per_weight_with_g128(&self) -> f64 {
        self.bits_per_weight() + 0.125
    }

    /// Build `CdpTilePlan`s for a `CodedTerm` activation vector.
    pub fn build_term_plans(&self, terms: &[CodedTerm]) -> Result<Vec<CdpTilePlan>, &'static str> {
        build_plans_for_terms_with_table(&self.plan_table, terms, self.chunks)
    }

    /// Single-threaded bit-exact 0-float Code x Code GEMV with `CodedTerm` activations.
    pub fn gemv_terms(&self, terms: &[CodedTerm], out: &mut [i64]) -> Result<(), &'static str> {
        self.gemv_terms_par(terms, out, 1)
    }

    /// Multi-threaded bit-exact 0-float Code x Code GEMV with `CodedTerm` activations.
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

    /// Single-threaded bit-exact 0-float Code x Code GEMV with 1-term `CodedNumeral` slice.
    pub fn gemv_coded(&self, x: &[CodedNumeral], out: &mut [i64]) -> Result<(), &'static str> {
        self.gemv_coded_par(x, out, 1)
    }

    /// Multi-threaded bit-exact 0-float Code x Code GEMV with 1-term `CodedNumeral` slice.
    pub fn gemv_coded_par(
        &self,
        x: &[CodedNumeral],
        out: &mut [i64],
        num_threads: usize,
    ) -> Result<(), &'static str> {
        if x.len() != self.chunks {
            return Err("ETwistCodedMatrix::gemv_coded_par length mismatch");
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

    /// Explicit scalar reference execution of `CodedTerm` GEMV (for parity verification).
    pub fn gemv_terms_scalar(
        &self,
        terms: &[CodedTerm],
        out: &mut [i64],
    ) -> Result<(), &'static str> {
        assert_eq!(out.len(), self.rows);
        let plans = self.build_term_plans(terms)?;
        let block_stride = self.n_pairs * self.pair_bytes;
        for b in 0..self.n_blocks {
            let first = b * 64;
            let hi = (self.rows - first).min(64);
            let blk = &self.code[b * block_stride..(b + 1) * block_stride];
            if plans.is_empty() {
                out[first..first + hi].fill(0);
            } else {
                run_etwist_block_scalar::<true>(blk, 0, &plans[0], &self.table, &mut out[first..first + hi], hi);
                for plan in &plans[1..] {
                    run_etwist_block_scalar::<false>(blk, 0, plan, &self.table, &mut out[first..first + hi], hi);
                }
            }
        }
        Ok(())
    }

    fn run_plans_par(&self, plans: &[CdpTilePlan], out: &mut [i64], num_threads: usize) {
        let block_stride = self.n_pairs * self.pair_bytes;
        let threads = num_threads.max(1).min(self.n_blocks.max(1));
        if threads == 1 || self.n_blocks <= 1 {
            for b in 0..self.n_blocks {
                let first = b * 64;
                let hi = (self.rows - first).min(64);
                let blk = &self.code[b * block_stride..(b + 1) * block_stride];
                run_etwist_block_with_plans_overwrite(
                    blk,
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
                run_etwist_block_with_plans_overwrite(
                    blk,
                    plans,
                    &self.table,
                    &mut out_chunk[local_off..local_off + hi],
                    hi,
                );
            }
        });
    }
}

/// Execute a raw 64-row `E-Twist` block against ONE `CdpTilePlan`, OVERWRITING `out_blk[..live_rows]`.
#[inline]
pub fn run_etwist_block_single_plan_overwrite(
    blk: &[u8],
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    run_etwist_block_mode::<true>(blk, plan, table, out_blk, live_rows);
}

/// Execute a raw 64-row `E-Twist` block against `plans`, OVERWRITING `out_blk[..live_rows]`.
#[inline]
pub fn run_etwist_block_with_plans_overwrite(
    blk: &[u8],
    plans: &[CdpTilePlan],
    table: &ETwistCdpTable,
    out_blk: &mut [i64],
    live_rows: usize,
) {
    if plans.is_empty() {
        out_blk[..live_rows].fill(0);
        return;
    }
    run_etwist_block_mode::<true>(blk, &plans[0], table, out_blk, live_rows);
    for plan in &plans[1..] {
        run_etwist_block_mode::<false>(blk, plan, table, out_blk, live_rows);
    }
}

/// Execute a 32-row half (`half_idx in {0, 1}`) of a raw 64-row `E-Twist` block against ONE plan,
/// OVERWRITING `out_half[..live_rows]`.
#[inline]
pub fn run_etwist_half_block_single_plan_overwrite(
    blk: &[u8],
    half_idx: usize,
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    out_half: &mut [i64],
    live_rows: usize,
) {
    debug_assert!(half_idx <= 1 && live_rows <= 32);
    run_etwist_half_block_mode::<true>(blk, half_idx, plan, table, out_half, live_rows);
}

/// Execute a 32-row half (`half_idx in {0, 1}`) against `plans`, OVERWRITING `out_half[..live_rows]`.
#[inline]
pub fn run_etwist_half_block_with_plans_overwrite(
    blk: &[u8],
    half_idx: usize,
    plans: &[CdpTilePlan],
    table: &ETwistCdpTable,
    out_half: &mut [i64],
    live_rows: usize,
) {
    debug_assert!(half_idx <= 1 && live_rows <= 32);
    if plans.is_empty() {
        out_half[..live_rows].fill(0);
        return;
    }
    run_etwist_half_block_mode::<true>(blk, half_idx, &plans[0], table, out_half, live_rows);
    for plan in &plans[1..] {
        run_etwist_half_block_mode::<false>(blk, half_idx, plan, table, out_half, live_rows);
    }
}

#[inline]
fn run_etwist_block_mode<const OVERWRITE: bool>(
    blk: &[u8],
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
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
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            unsafe {
                if table.tail_len == 2 {
                    etwist_block_avx512vbmi::<2, OVERWRITE>(blk, plan, table, out_blk, live_rows);
                } else {
                    etwist_block_avx512vbmi::<3, OVERWRITE>(blk, plan, table, out_blk, live_rows);
                }
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                if table.tail_len == 2 {
                    etwist_block_avx2::<2, OVERWRITE>(blk, plan, table, out_blk, live_rows);
                } else {
                    etwist_block_avx2::<3, OVERWRITE>(blk, plan, table, out_blk, live_rows);
                }
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        if table.tail_len == 2 {
            etwist_block_neon::<2, OVERWRITE>(blk, plan, table, out_blk, live_rows);
        } else {
            etwist_block_neon::<3, OVERWRITE>(blk, plan, table, out_blk, live_rows);
        }
        return;
    }
    #[allow(unreachable_code)]
    run_etwist_block_scalar::<OVERWRITE>(blk, 0, plan, table, out_blk, live_rows);
}

#[inline]
fn run_etwist_half_block_mode<const OVERWRITE: bool>(
    blk: &[u8],
    half_idx: usize,
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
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
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vl")
        {
            unsafe {
                match (table.tail_len, half_idx) {
                    (2, 0) => etwist_half_block_avx512vbmi::<2, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
                    (2, 1) => etwist_half_block_avx512vbmi::<2, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
                    (3, 0) => etwist_half_block_avx512vbmi::<3, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
                    (3, 1) => etwist_half_block_avx512vbmi::<3, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
                    _ => unreachable!(),
                }
            }
            return;
        }
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                match (table.tail_len, half_idx) {
                    (2, 0) => etwist_half_block_avx2::<2, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
                    (2, 1) => etwist_half_block_avx2::<2, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
                    (3, 0) => etwist_half_block_avx2::<3, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
                    (3, 1) => etwist_half_block_avx2::<3, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
                    _ => unreachable!(),
                }
            }
            return;
        }
    }
    #[cfg(target_arch = "aarch64")]
    unsafe {
        match (table.tail_len, half_idx) {
            (2, 0) => etwist_half_block_neon::<2, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
            (2, 1) => etwist_half_block_neon::<2, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
            (3, 0) => etwist_half_block_neon::<3, 0, OVERWRITE>(blk, plan, table, out_half, live_rows),
            (3, 1) => etwist_half_block_neon::<3, 1, OVERWRITE>(blk, plan, table, out_half, live_rows),
            _ => unreachable!(),
        }
        return;
    }
    #[allow(unreachable_code)]
    run_etwist_block_scalar::<OVERWRITE>(blk, half_idx * 32, plan, table, out_half, live_rows);
}

// ============================================================================
// Portable Scalar Reference Kernel (0 floats, 0 multiplies)
// ============================================================================

fn run_etwist_block_scalar<const OVERWRITE: bool>(
    code: &[u8],
    row_off: usize,
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let tail_len = table.tail_len;
    let pbytes = etwist_coded_pair_bytes(tail_len);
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
            let col = unsafe { *col_ptr.add(i) } as usize;
            let row = unsafe { *row_ptr.add(i) } as usize;
            let pair = col >> 1;
            let side = col & 1;
            let pj = &code[pair * pbytes..(pair + 1) * pbytes];
            let th = &table.head[row];
            let t01 = &table.tail_d01[row];
            let t2 = &table.tail_d2[row];
            for r in 0..live_rows {
                let lane = row_off + r;
                let v0 = pj[lane];
                let v1 = pj[64 + lane];
                let h = ((if side == 0 { v0 } else { v1 }) & 0x7F) as usize;
                let d0 = ((v0 >> 7) | ((v1 >> 6) & 2)) as usize;
                let slot_sh4 = SLOT_SH4[h] as usize;
                let p_head = th[h] as i32;
                if tail_len == 2 {
                    let tb = pj[128 + (lane & 31)];
                    let nib = if lane < 32 { tb & 0xF } else { tb >> 4 };
                    let d1 = if side == 0 { nib & 3 } else { (nib >> 2) & 3 } as usize;
                    let dd = d0 | (d1 << 2);
                    let p_tail = t01[slot_sh4 | dd] as i32;
                    a32[r] += p_head + p_tail;
                } else {
                    let tb = pj[128 + lane];
                    let d12 = if side == 0 { tb & 0xF } else { tb >> 4 };
                    let d1 = (d12 & 3) as usize;
                    let d2 = ((d12 >> 2) & 3) as usize;
                    let dd = d0 | (d1 << 2);
                    let p_d01 = t01[slot_sh4 | dd] as i32;
                    let p_d2 = t2[(slot_sh4 >> 2) | d2] as i32;
                    a32[r] += p_head + p_d01 + p_d2;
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

// ============================================================================
// x86_64 AVX-512VBMI Kernel (`vpermi2b`: 64-row ZMM / 32-row YMM, 0 floats, 0 muls)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn etwist_block_avx512vbmi<const T: u8, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let drain: usize = if T == 2 { 512 } else { 256 };
    let pbytes = etwist_coded_pair_bytes(T);

    let mask_7f = _mm512_set1_epi8(0x7F);
    let mask_01 = _mm512_set1_epi8(0x01);
    let mask_02 = _mm512_set1_epi8(0x02);
    let mask_03 = _mm512_set1_epi8(0x03);
    let mask_0c = _mm512_set1_epi8(0x0C);
    let mask_3c = _mm512_set1_epi8(0x3C);
    let slot_lo = _mm512_loadu_si512(SLOT_SH4.as_ptr() as *const __m512i);
    let slot_hi = _mm512_loadu_si512(SLOT_SH4.as_ptr().add(64) as *const __m512i);

    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [_mm512_setzero_si512(); 4]; // 4 x 16 = 64 rows
    let mut tot = [0i64; 64];
    let mut flushed = false;
    let mut octave = 0u32;
    let has_flush = plan.has_flush();
    let n_groups = plan.n_groups();

    for gi in 0..n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush(gi) {
                let sh_v = _mm_cvtsi32_si128((octave + 1) as i32);
                let tptr = tot.as_mut_ptr() as *mut __m512i;
                for q in 0..4 {
                    let lo8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32[q])), sh_v);
                    let hi8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(a32[q])), sh_v);
                    if flushed {
                        let p0 = tptr.add(2 * q);
                        let p1 = tptr.add(2 * q + 1);
                        _mm512_storeu_si512(p0, _mm512_add_epi64(_mm512_loadu_si512(p0), lo8));
                        _mm512_storeu_si512(p1, _mm512_add_epi64(_mm512_loadu_si512(p1), hi8));
                    } else {
                        _mm512_storeu_si512(tptr.add(2 * q), lo8);
                        _mm512_storeu_si512(tptr.add(2 * q + 1), hi8);
                    }
                    a32[q] = _mm512_setzero_si512();
                }
                flushed = true;
            } else {
                let e = plan.group_octave(gi) as u32;
                let gap_v = _mm_cvtsi32_si128((octave - e) as i32);
                for q in 0..4 {
                    a32[q] = _mm512_sll_epi32(a32[q], gap_v);
                }
            }
        }
        octave = plan.group_octave(gi) as u32;

        let i1 = plan.group_end(gi);
        let mut i0 = plan.group_first(gi);
        while i0 < i1 {
            let stop = (i0 + drain).min(i1);
            let mut b0 = _mm512_setzero_si512(); // rows 0..32 in i16
            let mut b1 = _mm512_setzero_si512(); // rows 32..64 in i16

            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let pair = col >> 1;
                let side = col & 1;
                let pj = code.as_ptr().add(pair * pbytes);

                let v0 = _mm512_loadu_si512(pj as *const __m512i);
                let v1 = _mm512_loadu_si512(pj.add(64) as *const __m512i);
                let vh = if side == 0 { v0 } else { v1 };
                let h = _mm512_and_si512(vh, mask_7f);

                let d0_lo = _mm512_and_si512(_mm512_srli_epi16(v0, 7), mask_01);
                let d0_hi = _mm512_and_si512(_mm512_srli_epi16(v1, 6), mask_02);
                let d0 = _mm512_or_si512(d0_lo, d0_hi);

                let head_ptr = table.head.get_unchecked(row).as_ptr() as *const __m512i;
                let h_lo = _mm512_loadu_si512(head_ptr);
                let h_hi = _mm512_loadu_si512(head_ptr.add(1));
                let p_head = _mm512_permutex2var_epi8(h_lo, h, h_hi);
                let slot_sh4 = _mm512_permutex2var_epi8(slot_lo, h, slot_hi);

                let t01_ptr = table.tail_d01.get_unchecked(row).as_ptr() as *const __m512i;
                let t01_lo = _mm512_loadu_si512(t01_ptr);
                let t01_hi = _mm512_loadu_si512(t01_ptr.add(1));

                let s = if T == 2 {
                    let t32 = _mm256_loadu_si256(pj.add(128) as *const __m256i);
                    let t_hi = _mm256_srli_epi16(t32, 4);
                    let t64 = _mm512_inserti64x4(_mm512_castsi256_si512(t32), t_hi, 1);
                    let d1_sh2 = if side == 0 {
                        _mm512_and_si512(_mm512_slli_epi16(t64, 2), mask_0c)
                    } else {
                        _mm512_and_si512(t64, mask_0c)
                    };
                    let tidx = _mm512_or_si512(slot_sh4, _mm512_or_si512(d0, d1_sh2));
                    let p_tail = _mm512_permutex2var_epi8(t01_lo, tidx, t01_hi);
                    _mm512_add_epi8(p_head, p_tail)
                } else {
                    let t64 = _mm512_loadu_si512(pj.add(128) as *const __m512i);
                    let (d1_sh2, d2) = if side == 0 {
                        (
                            _mm512_and_si512(_mm512_slli_epi16(t64, 2), mask_0c),
                            _mm512_and_si512(_mm512_srli_epi16(t64, 2), mask_03),
                        )
                    } else {
                        (
                            _mm512_and_si512(_mm512_srli_epi16(t64, 2), mask_0c),
                            _mm512_and_si512(_mm512_srli_epi16(t64, 6), mask_03),
                        )
                    };
                    let tidx = _mm512_or_si512(slot_sh4, _mm512_or_si512(d0, d1_sh2));
                    let p_d01 = _mm512_permutex2var_epi8(t01_lo, tidx, t01_hi);
                    let slot_sh2 = _mm512_and_si512(_mm512_srli_epi16(slot_sh4, 2), mask_3c);
                    let d2_idx = _mm512_or_si512(slot_sh2, d2);
                    let d2_tab = _mm512_loadu_si512(table.tail_d2.get_unchecked(row).as_ptr() as *const __m512i);
                    let p_d2 = _mm512_permutexvar_epi8(d2_idx, d2_tab);
                    _mm512_add_epi8(_mm512_add_epi8(p_head, p_d01), p_d2)
                };

                b0 = _mm512_add_epi16(b0, _mm512_cvtepi8_epi16(_mm512_castsi512_si256(s)));
                b1 = _mm512_add_epi16(b1, _mm512_cvtepi8_epi16(_mm512_extracti64x4_epi64::<1>(s)));
            }

            a32[0] = _mm512_add_epi32(a32[0], _mm512_cvtepi16_epi32(_mm512_castsi512_si256(b0)));
            a32[1] = _mm512_add_epi32(a32[1], _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(b0)));
            a32[2] = _mm512_add_epi32(a32[2], _mm512_cvtepi16_epi32(_mm512_castsi512_si256(b1)));
            a32[3] = _mm512_add_epi32(a32[3], _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(b1)));
            i0 = stop;
        }
    }

    let sh_v = _mm_cvtsi32_si128((octave + 1) as i32);
    if !flushed && live_rows == 64 {
        let aptr = acc.as_mut_ptr() as *mut __m512i;
        for q in 0..4 {
            let lo8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32[q])), sh_v);
            let hi8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(a32[q])), sh_v);
            let p0 = aptr.add(2 * q);
            let p1 = aptr.add(2 * q + 1);
            if OVERWRITE {
                _mm512_storeu_si512(p0, lo8);
                _mm512_storeu_si512(p1, hi8);
            } else {
                _mm512_storeu_si512(p0, _mm512_add_epi64(_mm512_loadu_si512(p0), lo8));
                _mm512_storeu_si512(p1, _mm512_add_epi64(_mm512_loadu_si512(p1), hi8));
            }
        }
    } else {
        let tptr = tot.as_mut_ptr() as *mut __m512i;
        for q in 0..4 {
            let lo8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32[q])), sh_v);
            let hi8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(a32[q])), sh_v);
            let p0 = tptr.add(2 * q);
            let p1 = tptr.add(2 * q + 1);
            if flushed {
                _mm512_storeu_si512(p0, _mm512_add_epi64(_mm512_loadu_si512(p0), lo8));
                _mm512_storeu_si512(p1, _mm512_add_epi64(_mm512_loadu_si512(p1), hi8));
            } else {
                _mm512_storeu_si512(p0, lo8);
                _mm512_storeu_si512(p1, hi8);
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
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vbmi")]
unsafe fn etwist_half_block_avx512vbmi<const T: u8, const HALF: usize, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let drain: usize = if T == 2 { 512 } else { 256 };
    let pbytes = etwist_coded_pair_bytes(T);
    let row_off = HALF * 32;

    let mask_7f = _mm512_set1_epi8(0x7F);
    let mask_01 = _mm256_set1_epi8(0x01);
    let mask_02 = _mm256_set1_epi8(0x02);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_0c = _mm256_set1_epi8(0x0C);
    let mask_3c = _mm256_set1_epi8(0x3C);
    let slot_lo = _mm512_loadu_si512(SLOT_SH4.as_ptr() as *const __m512i);
    let slot_hi = _mm512_loadu_si512(SLOT_SH4.as_ptr().add(64) as *const __m512i);

    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [_mm512_setzero_si512(); 2]; // 2 x 16 = 32 rows
    let mut tot = [0i64; 32];
    let mut flushed = false;
    let mut octave = 0u32;
    let has_flush = plan.has_flush();
    let n_groups = plan.n_groups();

    for gi in 0..n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush(gi) {
                let sh_v = _mm_cvtsi32_si128((octave + 1) as i32);
                let tptr = tot.as_mut_ptr() as *mut __m512i;
                for q in 0..2 {
                    let lo8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32[q])), sh_v);
                    let hi8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(a32[q])), sh_v);
                    if flushed {
                        let p0 = tptr.add(2 * q);
                        let p1 = tptr.add(2 * q + 1);
                        _mm512_storeu_si512(p0, _mm512_add_epi64(_mm512_loadu_si512(p0), lo8));
                        _mm512_storeu_si512(p1, _mm512_add_epi64(_mm512_loadu_si512(p1), hi8));
                    } else {
                        _mm512_storeu_si512(tptr.add(2 * q), lo8);
                        _mm512_storeu_si512(tptr.add(2 * q + 1), hi8);
                    }
                    a32[q] = _mm512_setzero_si512();
                }
                flushed = true;
            } else {
                let e = plan.group_octave(gi) as u32;
                let gap_v = _mm_cvtsi32_si128((octave - e) as i32);
                a32[0] = _mm512_sll_epi32(a32[0], gap_v);
                a32[1] = _mm512_sll_epi32(a32[1], gap_v);
            }
        }
        octave = plan.group_octave(gi) as u32;

        let i1 = plan.group_end(gi);
        let mut i0 = plan.group_first(gi);
        while i0 < i1 {
            let stop = (i0 + drain).min(i1);
            let mut b0 = _mm512_setzero_si512(); // 32 rows in i16

            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let pair = col >> 1;
                let side = col & 1;
                let pj = code.as_ptr().add(pair * pbytes);

                let v0 = _mm256_loadu_si256(pj.add(row_off) as *const __m256i);
                let v1 = _mm256_loadu_si256(pj.add(64 + row_off) as *const __m256i);
                let vh = if side == 0 { v0 } else { v1 };
                let h512 = _mm512_and_si512(_mm512_castsi256_si512(vh), mask_7f);

                let d0 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(v0, 7), mask_01),
                    _mm256_and_si256(_mm256_srli_epi16(v1, 6), mask_02),
                );

                let head_ptr = table.head.get_unchecked(row).as_ptr() as *const __m512i;
                let h_lo = _mm512_loadu_si512(head_ptr);
                let h_hi = _mm512_loadu_si512(head_ptr.add(1));
                let p_head = _mm512_castsi512_si256(_mm512_permutex2var_epi8(h_lo, h512, h_hi));
                let slot_sh4 = _mm512_castsi512_si256(_mm512_permutex2var_epi8(slot_lo, h512, slot_hi));

                let t01_ptr = table.tail_d01.get_unchecked(row).as_ptr() as *const __m512i;
                let t01_lo = _mm512_loadu_si512(t01_ptr);
                let t01_hi = _mm512_loadu_si512(t01_ptr.add(1));

                let s256 = if T == 2 {
                    let raw = _mm256_loadu_si256(pj.add(128) as *const __m256i);
                    let nib = if HALF == 0 { raw } else { _mm256_srli_epi16(raw, 4) };
                    let d1_sh2 = if side == 0 {
                        _mm256_and_si256(_mm256_slli_epi16(nib, 2), mask_0c)
                    } else {
                        _mm256_and_si256(nib, mask_0c)
                    };
                    let tidx = _mm256_or_si256(slot_sh4, _mm256_or_si256(d0, d1_sh2));
                    let p_tail = _mm512_castsi512_si256(_mm512_permutex2var_epi8(
                        t01_lo,
                        _mm512_castsi256_si512(tidx),
                        t01_hi,
                    ));
                    _mm256_add_epi8(p_head, p_tail)
                } else {
                    let t32 = _mm256_loadu_si256(pj.add(128 + row_off) as *const __m256i);
                    let (d1_sh2, d2) = if side == 0 {
                        (
                            _mm256_and_si256(_mm256_slli_epi16(t32, 2), mask_0c),
                            _mm256_and_si256(_mm256_srli_epi16(t32, 2), mask_03),
                        )
                    } else {
                        (
                            _mm256_and_si256(_mm256_srli_epi16(t32, 2), mask_0c),
                            _mm256_and_si256(_mm256_srli_epi16(t32, 6), mask_03),
                        )
                    };
                    let tidx = _mm256_or_si256(slot_sh4, _mm256_or_si256(d0, d1_sh2));
                    let p_d01 = _mm512_castsi512_si256(_mm512_permutex2var_epi8(
                        t01_lo,
                        _mm512_castsi256_si512(tidx),
                        t01_hi,
                    ));
                    let slot_sh2 = _mm256_and_si256(_mm256_srli_epi16(slot_sh4, 2), mask_3c);
                    let d2_idx = _mm256_or_si256(slot_sh2, d2);
                    let d2_tab = _mm512_loadu_si512(table.tail_d2.get_unchecked(row).as_ptr() as *const __m512i);
                    let p_d2 = _mm512_castsi512_si256(_mm512_permutexvar_epi8(
                        _mm512_castsi256_si512(d2_idx),
                        d2_tab,
                    ));
                    _mm256_add_epi8(_mm256_add_epi8(p_head, p_d01), p_d2)
                };

                b0 = _mm512_add_epi16(b0, _mm512_cvtepi8_epi16(s256));
            }

            a32[0] = _mm512_add_epi32(a32[0], _mm512_cvtepi16_epi32(_mm512_castsi512_si256(b0)));
            a32[1] = _mm512_add_epi32(a32[1], _mm512_cvtepi16_epi32(_mm512_extracti64x4_epi64::<1>(b0)));
            i0 = stop;
        }
    }

    let sh_v = _mm_cvtsi32_si128((octave + 1) as i32);
    if !flushed && live_rows == 32 {
        let aptr = acc.as_mut_ptr() as *mut __m512i;
        for q in 0..2 {
            let lo8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32[q])), sh_v);
            let hi8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(a32[q])), sh_v);
            let p0 = aptr.add(2 * q);
            let p1 = aptr.add(2 * q + 1);
            if OVERWRITE {
                _mm512_storeu_si512(p0, lo8);
                _mm512_storeu_si512(p1, hi8);
            } else {
                _mm512_storeu_si512(p0, _mm512_add_epi64(_mm512_loadu_si512(p0), lo8));
                _mm512_storeu_si512(p1, _mm512_add_epi64(_mm512_loadu_si512(p1), hi8));
            }
        }
    } else {
        let tptr = tot.as_mut_ptr() as *mut __m512i;
        for q in 0..2 {
            let lo8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_castsi512_si256(a32[q])), sh_v);
            let hi8 = _mm512_sll_epi64(_mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64::<1>(a32[q])), sh_v);
            let p0 = tptr.add(2 * q);
            let p1 = tptr.add(2 * q + 1);
            if flushed {
                _mm512_storeu_si512(p0, _mm512_add_epi64(_mm512_loadu_si512(p0), lo8));
                _mm512_storeu_si512(p1, _mm512_add_epi64(_mm512_loadu_si512(p1), hi8));
            } else {
                _mm512_storeu_si512(p0, lo8);
                _mm512_storeu_si512(p1, hi8);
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
}

// ============================================================================
// x86_64 AVX2 Kernel (`vpshufb` + `vpblendvb`, 0 floats, 0 muls)
// ============================================================================

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn lut128_avx2(tab: *const u8, idx: __m256i, mask_0f: __m256i) -> __m256i {
    let lo4 = _mm256_and_si256(idx, mask_0f);
    let m4 = _mm256_slli_epi16(idx, 3);
    let m5 = _mm256_slli_epi16(idx, 2);
    let m6 = _mm256_slli_epi16(idx, 1);

    let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab as *const __m128i));
    let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(16) as *const __m128i));
    let t2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(32) as *const __m128i));
    let t3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(48) as *const __m128i));
    let b01 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t0, lo4), _mm256_shuffle_epi8(t1, lo4), m4);
    let b23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t2, lo4), _mm256_shuffle_epi8(t3, lo4), m4);
    let b03 = _mm256_blendv_epi8(b01, b23, m5);

    let t4 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(64) as *const __m128i));
    let t5 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(80) as *const __m128i));
    let t6 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(96) as *const __m128i));
    let t7 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(112) as *const __m128i));
    let b45 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t4, lo4), _mm256_shuffle_epi8(t5, lo4), m4);
    let b67 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t6, lo4), _mm256_shuffle_epi8(t7, lo4), m4);
    let b47 = _mm256_blendv_epi8(b45, b67, m5);

    _mm256_blendv_epi8(b03, b47, m6)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn lut96_avx2(tab: *const u8, idx: __m256i, mask_0f: __m256i) -> __m256i {
    let lo4 = _mm256_and_si256(idx, mask_0f);
    let m4 = _mm256_slli_epi16(idx, 3);
    let m5 = _mm256_slli_epi16(idx, 2);
    let m6 = _mm256_slli_epi16(idx, 1);

    let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab as *const __m128i));
    let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(16) as *const __m128i));
    let t2 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(32) as *const __m128i));
    let t3 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(48) as *const __m128i));
    let b01 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t0, lo4), _mm256_shuffle_epi8(t1, lo4), m4);
    let b23 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t2, lo4), _mm256_shuffle_epi8(t3, lo4), m4);
    let b03 = _mm256_blendv_epi8(b01, b23, m5);

    let t4 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(64) as *const __m128i));
    let t5 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(80) as *const __m128i));
    let b45 = _mm256_blendv_epi8(_mm256_shuffle_epi8(t4, lo4), _mm256_shuffle_epi8(t5, lo4), m4);

    _mm256_blendv_epi8(b03, b45, m6)
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn lut32_avx2(tab: *const u8, idx: __m256i, mask_0f: __m256i) -> __m256i {
    let lo4 = _mm256_and_si256(idx, mask_0f);
    let m4 = _mm256_slli_epi16(idx, 3);
    let t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab as *const __m128i));
    let t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128(tab.add(16) as *const __m128i));
    _mm256_blendv_epi8(_mm256_shuffle_epi8(t0, lo4), _mm256_shuffle_epi8(t1, lo4), m4)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn etwist_half_block_avx2<const T: u8, const HALF: usize, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let drain: usize = if T == 2 { 512 } else { 256 };
    let pbytes = etwist_coded_pair_bytes(T);
    let row_off = HALF * 32;

    let mask_7f = _mm256_set1_epi8(0x7F);
    let mask_0f = _mm256_set1_epi8(0x0F);
    let mask_01 = _mm256_set1_epi8(0x01);
    let mask_02 = _mm256_set1_epi8(0x02);
    let mask_03 = _mm256_set1_epi8(0x03);
    let mask_0c = _mm256_set1_epi8(0x0C);
    let mask_3c = _mm256_set1_epi8(0x3C);

    let col_ptr = plan.col_ptr();
    let row_ptr = plan.row_ptr();
    let mut a32 = [_mm256_setzero_si256(); 4]; // 4 x 8 = 32 rows
    let mut tot = [0i64; 32];
    let mut flushed = false;
    let mut octave = 0u32;
    let has_flush = plan.has_flush();
    let n_groups = plan.n_groups();

    for gi in 0..n_groups {
        if gi > 0 {
            if has_flush && plan.group_flush(gi) {
                let sh_v = _mm_cvtsi32_si128((octave + 1) as i32);
                let tptr = tot.as_mut_ptr() as *mut __m256i;
                for q in 0..4 {
                    let lo4 = _mm256_sll_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(a32[q])), sh_v);
                    let hi4 = _mm256_sll_epi64(_mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(a32[q])), sh_v);
                    let p0 = tptr.add(2 * q);
                    let p1 = tptr.add(2 * q + 1);
                    if flushed {
                        _mm256_storeu_si256(p0, _mm256_add_epi64(_mm256_loadu_si256(p0), lo4));
                        _mm256_storeu_si256(p1, _mm256_add_epi64(_mm256_loadu_si256(p1), hi4));
                    } else {
                        _mm256_storeu_si256(p0, lo4);
                        _mm256_storeu_si256(p1, hi4);
                    }
                    a32[q] = _mm256_setzero_si256();
                }
                flushed = true;
            } else {
                let e = plan.group_octave(gi) as u32;
                let gap_v = _mm_cvtsi32_si128((octave - e) as i32);
                for q in 0..4 {
                    a32[q] = _mm256_sll_epi32(a32[q], gap_v);
                }
            }
        }
        octave = plan.group_octave(gi) as u32;

        let i1 = plan.group_end(gi);
        let mut i0 = plan.group_first(gi);
        while i0 < i1 {
            let stop = (i0 + drain).min(i1);
            let mut b0 = _mm256_setzero_si256(); // rows 0..16 in i16
            let mut b1 = _mm256_setzero_si256(); // rows 16..32 in i16

            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let pair = col >> 1;
                let side = col & 1;
                let pj = code.as_ptr().add(pair * pbytes);

                let v0 = _mm256_loadu_si256(pj.add(row_off) as *const __m256i);
                let v1 = _mm256_loadu_si256(pj.add(64 + row_off) as *const __m256i);
                let vh = if side == 0 { v0 } else { v1 };
                let h = _mm256_and_si256(vh, mask_7f);

                let d0 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(v0, 7), mask_01),
                    _mm256_and_si256(_mm256_srli_epi16(v1, 6), mask_02),
                );

                let head_ptr = table.head.get_unchecked(row).as_ptr() as *const u8;
                let t01_ptr = table.tail_d01.get_unchecked(row).as_ptr() as *const u8;
                let p_head = lut128_avx2(head_ptr, h, mask_0f);
                let slot_sh4 = lut128_avx2(SLOT_SH4.as_ptr(), h, mask_0f);

                let s = if T == 2 {
                    let raw = _mm256_loadu_si256(pj.add(128) as *const __m256i);
                    let nib = if HALF == 0 { raw } else { _mm256_srli_epi16(raw, 4) };
                    let d1_sh2 = if side == 0 {
                        _mm256_and_si256(_mm256_slli_epi16(nib, 2), mask_0c)
                    } else {
                        _mm256_and_si256(nib, mask_0c)
                    };
                    let tidx = _mm256_or_si256(slot_sh4, _mm256_or_si256(d0, d1_sh2));
                    let p_tail = lut96_avx2(t01_ptr, tidx, mask_0f);
                    _mm256_add_epi8(p_head, p_tail)
                } else {
                    let t32 = _mm256_loadu_si256(pj.add(128 + row_off) as *const __m256i);
                    let (d1_sh2, d2) = if side == 0 {
                        (
                            _mm256_and_si256(_mm256_slli_epi16(t32, 2), mask_0c),
                            _mm256_and_si256(_mm256_srli_epi16(t32, 2), mask_03),
                        )
                    } else {
                        (
                            _mm256_and_si256(_mm256_srli_epi16(t32, 2), mask_0c),
                            _mm256_and_si256(_mm256_srli_epi16(t32, 6), mask_03),
                        )
                    };
                    let tidx = _mm256_or_si256(slot_sh4, _mm256_or_si256(d0, d1_sh2));
                    let p_d01 = lut96_avx2(t01_ptr, tidx, mask_0f);
                    let slot_sh2 = _mm256_and_si256(_mm256_srli_epi16(slot_sh4, 2), mask_3c);
                    let d2_idx = _mm256_or_si256(slot_sh2, d2);
                    let d2_ptr = table.tail_d2.get_unchecked(row).as_ptr() as *const u8;
                    let p_d2 = lut32_avx2(d2_ptr, d2_idx, mask_0f);
                    _mm256_add_epi8(_mm256_add_epi8(p_head, p_d01), p_d2)
                };

                b0 = _mm256_add_epi16(b0, _mm256_cvtepi8_epi16(_mm256_castsi256_si128(s)));
                b1 = _mm256_add_epi16(b1, _mm256_cvtepi8_epi16(_mm256_extracti128_si256::<1>(s)));
            }

            a32[0] = _mm256_add_epi32(a32[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(b0)));
            a32[1] = _mm256_add_epi32(a32[1], _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(b0)));
            a32[2] = _mm256_add_epi32(a32[2], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(b1)));
            a32[3] = _mm256_add_epi32(a32[3], _mm256_cvtepi16_epi32(_mm256_extracti128_si256::<1>(b1)));
            i0 = stop;
        }
    }

    let sh_v = _mm_cvtsi32_si128((octave + 1) as i32);
    let tptr = tot.as_mut_ptr() as *mut __m256i;
    for q in 0..4 {
        let lo4 = _mm256_sll_epi64(_mm256_cvtepi32_epi64(_mm256_castsi256_si128(a32[q])), sh_v);
        let hi4 = _mm256_sll_epi64(_mm256_cvtepi32_epi64(_mm256_extracti128_si256::<1>(a32[q])), sh_v);
        let p0 = tptr.add(2 * q);
        let p1 = tptr.add(2 * q + 1);
        if flushed {
            _mm256_storeu_si256(p0, _mm256_add_epi64(_mm256_loadu_si256(p0), lo4));
            _mm256_storeu_si256(p1, _mm256_add_epi64(_mm256_loadu_si256(p1), hi4));
        } else {
            _mm256_storeu_si256(p0, lo4);
            _mm256_storeu_si256(p1, hi4);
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

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn etwist_block_avx2<const T: u8, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let hi0 = live_rows.min(32);
    etwist_half_block_avx2::<T, 0, OVERWRITE>(code, plan, table, &mut acc[..hi0], hi0);
    if live_rows > 32 {
        let hi1 = live_rows - 32;
        etwist_half_block_avx2::<T, 1, OVERWRITE>(code, plan, table, &mut acc[32..32 + hi1], hi1);
    }
}

// ============================================================================
// AArch64 NEON Kernel (`vqtbl4q_s8` / `vqtbl2q_s8`, 0 floats, 0 muls)
// ============================================================================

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
#[inline(always)]
unsafe fn load_s8x4(ptr: *const i8) -> int8x16x4_t {
    int8x16x4_t(
        vld1q_s8(ptr),
        vld1q_s8(ptr.add(16)),
        vld1q_s8(ptr.add(32)),
        vld1q_s8(ptr.add(48)),
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_u8x4(ptr: *const u8) -> uint8x16x4_t {
    uint8x16x4_t(
        vld1q_u8(ptr),
        vld1q_u8(ptr.add(16)),
        vld1q_u8(ptr.add(32)),
        vld1q_u8(ptr.add(48)),
    )
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn load_s8x2(ptr: *const i8) -> int8x16x2_t {
    int8x16x2_t(vld1q_s8(ptr), vld1q_s8(ptr.add(16)))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lut128_s8_neon(lo: int8x16x4_t, hi: int8x16x4_t, idx: uint8x16_t, v64: uint8x16_t) -> int8x16_t {
    vorrq_s8(vqtbl4q_s8(lo, idx), vqtbl4q_s8(hi, vsubq_u8(idx, v64)))
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn lut128_u8_neon(lo: uint8x16x4_t, hi: uint8x16x4_t, idx: uint8x16_t, v64: uint8x16_t) -> uint8x16_t {
    vorrq_u8(vqtbl4q_u8(lo, idx), vqtbl4q_u8(hi, vsubq_u8(idx, v64)))
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn etwist_block_neon<const T: u8, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let drain: usize = if T == 2 { 512 } else { 256 };
    let pbytes = etwist_coded_pair_bytes(T);

    let mask_7f = vdupq_n_u8(0x7F);
    let mask_02 = vdupq_n_u8(0x02);
    let mask_03 = vdupq_n_u8(0x03);
    let mask_0c = vdupq_n_u8(0x0C);
    let v64 = vdupq_n_u8(64);
    let slot_lo = load_u8x4(SLOT_SH4.as_ptr());
    let slot_hi = load_u8x4(SLOT_SH4.as_ptr().add(64));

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
            let stop = (i0 + drain).min(i1);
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
                let pair = col >> 1;
                let side = col & 1;
                let pj = code.as_ptr().add(pair * pbytes);

                let head_ptr = table.head.get_unchecked(row).as_ptr();
                let t01_ptr = table.tail_d01.get_unchecked(row).as_ptr();

                // Phase 1: head lookups + slot_sh4 + d0 across all 4 strips (keeps register pressure low).
                let h_lo = load_s8x4(head_ptr);
                let h_hi = load_s8x4(head_ptr.add(64));

                macro_rules! phase1 {
                    ($off:expr) => {{
                        let v0 = vld1q_u8(pj.add($off));
                        let v1 = vld1q_u8(pj.add(64 + $off));
                        let vh = if side == 0 { v0 } else { v1 };
                        let h = vandq_u8(vh, mask_7f);
                        let ph = lut128_s8_neon(h_lo, h_hi, h, v64);
                        let sl = lut128_u8_neon(slot_lo, slot_hi, h, v64);
                        let d0 = vorrq_u8(vshrq_n_u8::<7>(v0), vandq_u8(vshrq_n_u8::<6>(v1), mask_02));
                        (ph, sl, d0)
                    }};
                }
                let (ph0, sl0, d0_0) = phase1!(0);
                let (ph1, sl1, d0_1) = phase1!(16);
                let (ph2, sl2, d0_2) = phase1!(32);
                let (ph3, sl3, d0_3) = phase1!(48);

                // Phase 2: tail_d01 (+ tail_d2 for T=3) and accumulate into i16.
                let t01_lo = load_s8x4(t01_ptr);
                let t01_hi = load_s8x4(t01_ptr.add(64));

                if T == 2 {
                    let tb_a = vld1q_u8(pj.add(128));
                    let tb_b = vld1q_u8(pj.add(144));
                    macro_rules! phase2_t2 {
                        ($lo:ident, $hi:ident, $ph:ident, $sl:ident, $d0:ident, $nib:expr) => {{
                            let d1_sh2 = if side == 0 {
                                vandq_u8(vshlq_n_u8::<2>($nib), mask_0c)
                            } else {
                                vandq_u8($nib, mask_0c)
                            };
                            let tidx = vorrq_u8($sl, vorrq_u8($d0, d1_sh2));
                            let pt = lut128_s8_neon(t01_lo, t01_hi, tidx, v64);
                            let s = vaddq_s8($ph, pt);
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    phase2_t2!(b0, b1, ph0, sl0, d0_0, tb_a);
                    phase2_t2!(b2, b3, ph1, sl1, d0_1, tb_b);
                    phase2_t2!(b4, b5, ph2, sl2, d0_2, vshrq_n_u8::<4>(tb_a));
                    phase2_t2!(b6, b7, ph3, sl3, d0_3, vshrq_n_u8::<4>(tb_b));
                } else {
                    let d2_tab = load_s8x2(table.tail_d2.get_unchecked(row).as_ptr());
                    macro_rules! phase2_t3 {
                        ($lo:ident, $hi:ident, $ph:ident, $sl:ident, $d0:ident, $off:expr) => {{
                            let tb = vld1q_u8(pj.add(128 + $off));
                            let d12 = if side == 0 { tb } else { vshrq_n_u8::<4>(tb) };
                            let d1_sh2 = vandq_u8(vshlq_n_u8::<2>(d12), mask_0c);
                            let d2 = vandq_u8(vshrq_n_u8::<2>(d12), mask_03);
                            let tidx = vorrq_u8($sl, vorrq_u8($d0, d1_sh2));
                            let p01 = lut128_s8_neon(t01_lo, t01_hi, tidx, v64);
                            let d2_idx = vorrq_u8(vshrq_n_u8::<2>($sl), d2);
                            let p2 = vqtbl2q_s8(d2_tab, d2_idx);
                            let s = vaddq_s8(vaddq_s8($ph, p01), p2);
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    phase2_t3!(b0, b1, ph0, sl0, d0_0, 0);
                    phase2_t3!(b2, b3, ph1, sl1, d0_1, 16);
                    phase2_t3!(b4, b5, ph2, sl2, d0_2, 32);
                    phase2_t3!(b6, b7, ph3, sl3, d0_3, 48);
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

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn etwist_half_block_neon<const T: u8, const HALF: usize, const OVERWRITE: bool>(
    code: &[u8],
    plan: &CdpTilePlan,
    table: &ETwistCdpTable,
    acc: &mut [i64],
    live_rows: usize,
) {
    let drain: usize = if T == 2 { 512 } else { 256 };
    let pbytes = etwist_coded_pair_bytes(T);
    let row_off = HALF * 32;

    let mask_7f = vdupq_n_u8(0x7F);
    let mask_02 = vdupq_n_u8(0x02);
    let mask_03 = vdupq_n_u8(0x03);
    let mask_0c = vdupq_n_u8(0x0C);
    let v64 = vdupq_n_u8(64);
    let slot_lo = load_u8x4(SLOT_SH4.as_ptr());
    let slot_hi = load_u8x4(SLOT_SH4.as_ptr().add(64));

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
            let stop = (i0 + drain).min(i1);
            let mut b0 = vdupq_n_s16(0);
            let mut b1 = b0;
            let mut b2 = b0;
            let mut b3 = b0;

            for i in i0..stop {
                let col = *col_ptr.add(i) as usize;
                let row = *row_ptr.add(i) as usize;
                let pair = col >> 1;
                let side = col & 1;
                let pj = code.as_ptr().add(pair * pbytes);

                let head_ptr = table.head.get_unchecked(row).as_ptr();
                let t01_ptr = table.tail_d01.get_unchecked(row).as_ptr();
                let h_lo = load_s8x4(head_ptr);
                let h_hi = load_s8x4(head_ptr.add(64));

                macro_rules! phase1 {
                    ($off:expr) => {{
                        let v0 = vld1q_u8(pj.add($off));
                        let v1 = vld1q_u8(pj.add(64 + $off));
                        let vh = if side == 0 { v0 } else { v1 };
                        let h = vandq_u8(vh, mask_7f);
                        let ph = lut128_s8_neon(h_lo, h_hi, h, v64);
                        let sl = lut128_u8_neon(slot_lo, slot_hi, h, v64);
                        let d0 = vorrq_u8(vshrq_n_u8::<7>(v0), vandq_u8(vshrq_n_u8::<6>(v1), mask_02));
                        (ph, sl, d0)
                    }};
                }
                let (ph0, sl0, d0_0) = phase1!(row_off);
                let (ph1, sl1, d0_1) = phase1!(row_off + 16);

                let t01_lo = load_s8x4(t01_ptr);
                let t01_hi = load_s8x4(t01_ptr.add(64));

                if T == 2 {
                    let tb_a = vld1q_u8(pj.add(128));
                    let tb_b = vld1q_u8(pj.add(144));
                    let nib_a = if HALF == 0 { tb_a } else { vshrq_n_u8::<4>(tb_a) };
                    let nib_b = if HALF == 0 { tb_b } else { vshrq_n_u8::<4>(tb_b) };
                    macro_rules! phase2_t2 {
                        ($lo:ident, $hi:ident, $ph:ident, $sl:ident, $d0:ident, $nib:ident) => {{
                            let d1_sh2 = if side == 0 {
                                vandq_u8(vshlq_n_u8::<2>($nib), mask_0c)
                            } else {
                                vandq_u8($nib, mask_0c)
                            };
                            let tidx = vorrq_u8($sl, vorrq_u8($d0, d1_sh2));
                            let pt = lut128_s8_neon(t01_lo, t01_hi, tidx, v64);
                            let s = vaddq_s8($ph, pt);
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    phase2_t2!(b0, b1, ph0, sl0, d0_0, nib_a);
                    phase2_t2!(b2, b3, ph1, sl1, d0_1, nib_b);
                } else {
                    let d2_tab = load_s8x2(table.tail_d2.get_unchecked(row).as_ptr());
                    macro_rules! phase2_t3 {
                        ($lo:ident, $hi:ident, $ph:ident, $sl:ident, $d0:ident, $off:expr) => {{
                            let tb = vld1q_u8(pj.add(128 + $off));
                            let d12 = if side == 0 { tb } else { vshrq_n_u8::<4>(tb) };
                            let d1_sh2 = vandq_u8(vshlq_n_u8::<2>(d12), mask_0c);
                            let d2 = vandq_u8(vshrq_n_u8::<2>(d12), mask_03);
                            let tidx = vorrq_u8($sl, vorrq_u8($d0, d1_sh2));
                            let p01 = lut128_s8_neon(t01_lo, t01_hi, tidx, v64);
                            let d2_idx = vorrq_u8(vshrq_n_u8::<2>($sl), d2);
                            let p2 = vqtbl2q_s8(d2_tab, d2_idx);
                            let s = vaddq_s8(vaddq_s8($ph, p01), p2);
                            $lo = vaddw_s8($lo, vget_low_s8(s));
                            $hi = vaddw_high_s8($hi, s);
                        }};
                    }
                    phase2_t3!(b0, b1, ph0, sl0, d0_0, row_off);
                    phase2_t3!(b2, b3, ph1, sl1, d0_1, row_off + 16);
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
    use crate::CodedPermuteMatrix;
    use twindragon_core::{
        matvec_ref, pack_etwist_e2_symbols, pack_etwist_e3_symbols, CodedNumeral, CodedTerm,
    };

    fn make_etwist_glued_symbols(
        rows: usize,
        chunks: usize,
        tail_len: u8,
        seed: u64,
    ) -> Vec<Symbol> {
        let mut s = seed;
        let mut next = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            s
        };
        let mut out = vec![Symbol::ZERO; rows * chunks];
        for r in 0..rows {
            let mut c = 0usize;
            while c < chunks {
                let d0 = ((next() >> 32) & 3) as u8;
                let make_one = |rnd: u64, d0: u8| -> Symbol {
                    let h = ((rnd >> 32) % 128) as u8;
                    if h >= 120 {
                        Symbol::ZERO
                    } else {
                        let slot = h / 24;
                        let u = h % 24;
                        let d1 = ((rnd >> 24) & 3) as u8;
                        let d2 = if tail_len == 3 { ((rnd >> 20) & 3) as u8 } else { 0 };
                        Symbol::general(u, slot & 1, slot / 2, tail_len, [d0, d1, d2, 0])
                    }
                };
                out[r * chunks + c] = make_one(next(), d0);
                if c + 1 < chunks {
                    out[r * chunks + c + 1] = make_one(next(), d0);
                }
                c += 2;
            }
        }
        out
    }

    fn make_terms(chunks: usize, max_terms: usize, max_oct: u8, seed: u64) -> Vec<CodedTerm> {
        let mut s = seed;
        let mut next = || -> u64 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            s
        };
        let mut terms = Vec::new();
        for c in 0..chunks {
            let k = ((next() >> 40) as usize) % (max_terms + 1);
            for _ in 0..k {
                let u = ((next() >> 32) % 24) as u8;
                let tw = ((next() >> 28) & 1) as u8;
                let oct = ((next() >> 20) % (max_oct as u64 + 1)) as u8;
                terms.push(CodedTerm {
                    chunk: c as u32,
                    numeral: CodedNumeral::new(u, tw, oct),
                });
            }
        }
        terms
    }

    #[test]
    fn verify_etwist_coded_bit_exact_all_shapes_octaves_and_backends() {
        let shapes = [(1usize, 2usize), (17, 14), (32, 32), (64, 64), (65, 130), (131, 300)];
        for &tail_len in &[2u8, 3u8] {
            for &(rows, chunks) in &shapes {
                let syms = make_etwist_glued_symbols(rows, chunks, tail_len, 0xA5A5 + (rows * 97 + chunks) as u64);
                let oct_mat = ETwistCodedMatrix::from_symbols(&syms, rows, chunks, tail_len);
                let perm_mat = CodedPermuteMatrix::from_symbols(&syms, rows, chunks, tail_len);

                // Verify exact resident wire bpw (0% RAM expansion)
                let expected_bpw = if tail_len == 2 { 2.5 } else { 3.0 };
                assert!((oct_mat.bits_per_weight() - expected_bpw).abs() < 1e-12);
                assert!((oct_mat.bits_per_weight_with_g128() - (expected_bpw + 0.125)).abs() < 1e-12);
                // Verify exact symbol unpack roundtrip
                let unpacked = unpack_etwist_coded_blocks_to_symbols(&oct_mat.code, rows, chunks, tail_len);
                assert_eq!(unpacked, syms, "unpack roundtrip mismatch T={tail_len} {rows}x{chunks}");

                // Verify pair-word constructor produces byte-identical code
                if chunks % 2 == 0 {
                    let mut pairs = Vec::with_capacity(rows * (chunks / 2));
                    for r in 0..rows {
                        for p in 0..(chunks / 2) {
                            let a = syms[r * chunks + 2 * p];
                            let b = syms[r * chunks + 2 * p + 1];
                            let w = if tail_len == 2 {
                                pack_etwist_e2_symbols(a, b)
                            } else {
                                pack_etwist_e3_symbols(a, b)
                            };
                            pairs.push(w);
                        }
                    }
                    let oct_from_pairs = ETwistCodedMatrix::from_glued_pairs(&pairs, rows, chunks, tail_len);
                    assert_eq!(oct_from_pairs.code, oct_mat.code);
                }

                // Test across narrow, medium, and full 16-octave ranges (octaves 0..=15)
                for &(max_terms, max_oct) in &[(1usize, 5u8), (3, 12), (4, 15)] {
                    let terms = make_terms(chunks, max_terms, max_oct, (max_oct as u64) * 997 + rows as u64);

                    // Compute exact i64 reference via twindragon_core::matvec_ref on decoded x2
                    let mut x2 = vec![0i32; chunks * 4];
                    for t in &terms {
                        let v = t.numeral.decode_x2().0;
                        let base = (t.chunk as usize) * 4;
                        for k in 0..4 {
                            x2[base + k] += v[k];
                        }
                    }

                    let mut ref_perm = vec![0i64; rows];
                    perm_mat.gemv_terms_par(&terms, &mut ref_perm, 2).unwrap();

                    let mut ref_core = vec![0i64; rows];
                    matvec_ref(&syms, rows, chunks, &x2, &mut ref_core);
                    assert_eq!(ref_perm, ref_core, "CodedPermuteMatrix vs matvec_ref mismatch");

                    let mut out_scalar = vec![0i64; rows];
                    oct_mat.gemv_terms_scalar(&terms, &mut out_scalar).unwrap();
                    assert_eq!(
                        out_scalar, ref_perm,
                        "ETwist scalar mismatch T={tail_len} {rows}x{chunks} max_oct={max_oct}"
                    );

                    let mut out_st = vec![0i64; rows];
                    oct_mat.gemv_terms(&terms, &mut out_st).unwrap();
                    assert_eq!(
                        out_st, ref_perm,
                        "ETwist SIMD ST mismatch T={tail_len} {rows}x{chunks} max_oct={max_oct}"
                    );

                    let mut out_par = vec![0i64; rows];
                    oct_mat.gemv_terms_par(&terms, &mut out_par, 4).unwrap();
                    assert_eq!(
                        out_par, ref_perm,
                        "ETwist SIMD par mismatch T={tail_len} {rows}x{chunks} max_oct={max_oct}"
                    );

                    // Verify 32-row half-block entry points (both HALF=0 and HALF=1, overwrite + accumulate)
                    let plans = oct_mat.build_term_plans(&terms).unwrap();
                    let block_stride = oct_mat.n_pairs * oct_mat.pair_bytes;
                    let mut out_half = vec![-777i64; rows];
                    for b in 0..oct_mat.n_blocks {
                        let blk = &oct_mat.code[b * block_stride..(b + 1) * block_stride];
                        let r0 = b * 64;
                        let hi0 = (rows - r0).min(32);
                        run_etwist_half_block_with_plans_overwrite(
                            blk,
                            0,
                            &plans,
                            &oct_mat.table,
                            &mut out_half[r0..r0 + hi0],
                            hi0,
                        );
                        if r0 + 32 < rows {
                            let hi1 = (rows - (r0 + 32)).min(32);
                            run_etwist_half_block_with_plans_overwrite(
                                blk,
                                1,
                                &plans,
                                &oct_mat.table,
                                &mut out_half[r0 + 32..r0 + 32 + hi1],
                                hi1,
                            );
                        }
                    }
                    assert_eq!(
                        out_half, ref_perm,
                        "ETwist half-block mismatch T={tail_len} {rows}x{chunks} max_oct={max_oct}"
                    );

                    // Explicitly verify AVX2 path independently when running on an AVX-512 host!
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        let mut out_avx2 = vec![0i64; rows];
                        for b in 0..oct_mat.n_blocks {
                            let blk = &oct_mat.code[b * block_stride..(b + 1) * block_stride];
                            let first = b * 64;
                            let hi = (rows - first).min(64);
                            if !plans.is_empty() {
                                unsafe {
                                    if tail_len == 2 {
                                        etwist_block_avx2::<2, true>(blk, &plans[0], &oct_mat.table, &mut out_avx2[first..first + hi], hi);
                                        for pl in &plans[1..] {
                                            etwist_block_avx2::<2, false>(blk, pl, &oct_mat.table, &mut out_avx2[first..first + hi], hi);
                                        }
                                    } else {
                                        etwist_block_avx2::<3, true>(blk, &plans[0], &oct_mat.table, &mut out_avx2[first..first + hi], hi);
                                        for pl in &plans[1..] {
                                            etwist_block_avx2::<3, false>(blk, pl, &oct_mat.table, &mut out_avx2[first..first + hi], hi);
                                        }
                                    }
                                }
                            }
                        }
                        assert_eq!(
                            out_avx2, ref_perm,
                            "ETwist AVX2 mismatch T={tail_len} {rows}x{chunks} max_oct={max_oct}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn verify_etwist_coded_flush_path_bit_exact() {
        // Force `plan.has_flush() == true` by concentrating >300 terms at octave 15 + terms at octave 0
        // within a single 256-chunk tile (bound = 512 * 127 << 15 = 2.13e9 >= 2^31).
        let rows = 67usize;
        let chunks = 256usize;
        for &tail_len in &[2u8, 3u8] {
            let syms = make_etwist_glued_symbols(rows, chunks, tail_len, 0xF105_0000 + tail_len as u64);
            let oct_mat = ETwistCodedMatrix::from_symbols(&syms, rows, chunks, tail_len);
            let perm_mat = CodedPermuteMatrix::from_symbols(&syms, rows, chunks, tail_len);

            let mut terms = Vec::new();
            for c in 0..chunks {
                for k in 0..3 {
                    terms.push(CodedTerm {
                        chunk: c as u32,
                        numeral: CodedNumeral::new(((c + k * 7) % 24) as u8, ((c + k) & 1) as u8, 15),
                    });
                }
                terms.push(CodedTerm {
                    chunk: c as u32,
                    numeral: CodedNumeral::new((c % 24) as u8, (c & 1) as u8, 0),
                });
            }
            let plans = oct_mat.build_term_plans(&terms).unwrap();
            assert!(plans[0].has_flush(), "expected flush path to be exercised for T={tail_len}");

            let mut ref_perm = vec![0i64; rows];
            perm_mat.gemv_terms_par(&terms, &mut ref_perm, 2).unwrap();

            let mut out_sc = vec![0i64; rows];
            oct_mat.gemv_terms_scalar(&terms, &mut out_sc).unwrap();
            assert_eq!(out_sc, ref_perm, "flush scalar mismatch T={tail_len}");

            let mut out_simd = vec![0i64; rows];
            oct_mat.gemv_terms_par(&terms, &mut out_simd, 4).unwrap();
            assert_eq!(out_simd, ref_perm, "flush SIMD mismatch T={tail_len}");

            // Also verify 32-row half-blocks on flush path
            let block_stride = oct_mat.n_pairs * oct_mat.pair_bytes;
            let mut out_half = vec![0i64; rows];
            for b in 0..oct_mat.n_blocks {
                let blk = &oct_mat.code[b * block_stride..(b + 1) * block_stride];
                let r0 = b * 64;
                let hi0 = (rows - r0).min(32);
                run_etwist_half_block_with_plans_overwrite(
                    blk,
                    0,
                    &plans,
                    &oct_mat.table,
                    &mut out_half[r0..r0 + hi0],
                    hi0,
                );
                if r0 + 32 < rows {
                    let hi1 = (rows - (r0 + 32)).min(32);
                    run_etwist_half_block_with_plans_overwrite(
                        blk,
                        1,
                        &plans,
                        &oct_mat.table,
                        &mut out_half[r0 + 32..r0 + 32 + hi1],
                        hi1,
                    );
                }
            }
            assert_eq!(out_half, ref_perm, "flush half-block mismatch T={tail_len}");
        }
    }
}

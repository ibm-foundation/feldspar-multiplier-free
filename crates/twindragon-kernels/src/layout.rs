// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Packed matrix layouts for tail-free (1 byte/chunk), general factored (T=0..4), and dequant kernels.

use twindragon_core::{LutSmCode, Symbol};

/// Tail-free (`T = 0`) matrix stored in `LutSm` 1-byte/chunk layout, blocked by `ROW_BLK` rows
/// for SIMD column-walking (`permtf_avx2` uses `ROW_BLK = 32`, `permtf_avx512` uses `64`).
///
/// Memory layout: `[block_idx][chunk_idx][lane_in_block]`, padded to a multiple of `ROW_BLK`
/// with `LutSmCode::ZERO` bytes. Total size = `padded_rows * chunks` bytes (1 byte per 4 weights).
#[derive(Clone)]
pub struct LutSmBlockedMatrix {
    pub rows: usize,
    pub padded_rows: usize,
    pub chunks: usize,
    pub row_block: usize,
    pub data: Vec<u8>,
}

impl LutSmBlockedMatrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize, row_block: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        assert!(row_block.is_power_of_two());
        let padded_rows = (rows + row_block - 1) / row_block * row_block;
        let num_blocks = padded_rows / row_block;
        let mut data = vec![LutSmCode::ZERO.0; padded_rows * chunks];

        for b in 0..num_blocks {
            let r_base = b * row_block;
            let blk_off = b * chunks * row_block;
            for lane in 0..row_block {
                let r = r_base + lane;
                if r >= rows {
                    break;
                }
                let row_syms = &symbols[r * chunks..(r + 1) * chunks];
                for c in 0..chunks {
                    let code = row_syms[c]
                        .to_lutsm()
                        .expect("LutSmBlockedMatrix requires tail-free (T=0) symbols");
                    data[blk_off + c * row_block + lane] = code.0;
                }
            }
        }

        Self {
            rows,
            padded_rows,
            chunks,
            row_block,
            data,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.data.len()
    }
}

/// Tail-free (`T = 0`) row-major `LutSm` matrix (1 byte/chunk) for scalar & GPU row-per-thread kernels.
#[derive(Clone)]
pub struct LutSmRowMajorMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub data: Vec<u8>,
}

impl LutSmRowMajorMatrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let mut data = Vec::with_capacity(rows * chunks);
        for &s in symbols {
            data.push(
                s.to_lutsm()
                    .expect("LutSmRowMajorMatrix requires tail-free (T=0) symbols")
                    .0,
            );
        }
        Self { rows, chunks, data }
    }

    pub fn byte_size(&self) -> usize {
        self.data.len()
    }
}

/// Tail-free (`T = 0`) row-major `PermTf` matrix (1 byte/chunk) for 1-byte dequant (`dq1b`) kernels.
#[derive(Clone)]
pub struct PermTfRowMajorMatrix {
    pub rows: usize,
    pub chunks: usize,
    pub data: Vec<u8>,
}

impl PermTfRowMajorMatrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let mut data = Vec::with_capacity(rows * chunks);
        for &s in symbols {
            data.push(
                s.to_permtf()
                    .expect("PermTfRowMajorMatrix requires tail-free (T=0) symbols")
                    .0,
            );
        }
        Self { rows, chunks, data }
    }

    pub fn byte_size(&self) -> usize {
        self.data.len()
    }
}

/// Pre-decoded 16-bit integer weight matrix (8 bytes/chunk = 16 bits/weight) for `dq` baselines.
#[derive(Clone)]
pub struct Dq16Matrix {
    pub rows: usize,
    pub chunks: usize,
    /// Row-major `i16` weights `[rows * chunks * 4]`.
    pub weights: Vec<i16>,
}

impl Dq16Matrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let mut weights = Vec::with_capacity(rows * chunks * 4);
        for &s in symbols {
            let w = s.decode_w().0;
            weights.push(w[0] as i16);
            weights.push(w[1] as i16);
            weights.push(w[2] as i16);
            weights.push(w[3] as i16);
        }
        Self {
            rows,
            chunks,
            weights,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.weights.len() * std::mem::size_of::<i16>()
    }
}

/// General tail-length (`T = 0..=4`) factored matrix using the `β^2 = 2i` factoring theorem.
///
/// Every term in a symbol (leading unit + `T` tail digits) is encoded into a single byte:
/// - bits `[7:6]`: `shift_q ∈ {0, 1, 2}`
/// - bit  `[5]`:   `sign ∈ {0, 1}`
/// - bits `[4:0]`: `mag24 ∈ 0..24`, or `24` for zero/absent term
///
/// Blocked by 32 rows for SIMD column-walking. Every term indexes the SAME 24-entry table!
/// Storage per chunk: `(2 + max_tail)` bytes (1 byte octave + `1 + max_tail` term bytes).
#[derive(Clone)]
pub struct FactoredGeneralMatrix {
    pub rows: usize,
    pub padded_rows: usize,
    pub chunks: usize,
    pub row_block: usize,
    pub max_terms: usize, // 1 + max_tail in 1..=5
    /// Layout: `[block_idx][chunk_idx][0..32]` octaves, and `[block_idx][chunk_idx][term_idx][0..32]` term bytes.
    pub octaves: Vec<u8>,
    pub terms: Vec<u8>,
}

impl FactoredGeneralMatrix {
    pub fn from_symbols(symbols: &[Symbol], rows: usize, chunks: usize, row_block: usize) -> Self {
        assert_eq!(symbols.len(), rows * chunks);
        let max_tail = symbols
            .iter()
            .filter(|s| !s.is_zero)
            .map(|s| s.tail_len as usize)
            .max()
            .unwrap_or(0);
        let max_terms = 1 + max_tail;
        let padded_rows = (rows + row_block - 1) / row_block * row_block;
        let num_blocks = padded_rows / row_block;

        let mut octaves = vec![0u8; padded_rows * chunks];
        // Zero/absent term byte: shift_q=0, sign=0, mag24=24 -> 24u8
        let mut terms = vec![24u8; padded_rows * chunks * max_terms];

        for b in 0..num_blocks {
            let r_base = b * row_block;
            let oct_blk_off = b * chunks * row_block;
            let trm_blk_off = b * chunks * max_terms * row_block;
            for lane in 0..row_block {
                let r = r_base + lane;
                if r >= rows {
                    break;
                }
                let row_syms = &symbols[r * chunks..(r + 1) * chunks];
                for c in 0..chunks {
                    let fac = row_syms[c].factor();
                    octaves[oct_blk_off + c * row_block + lane] = fac.octave;
                    for ti in 0..(fac.num_terms as usize) {
                        let t = fac.terms[ti];
                        let byte = (t.shift_q << 6) | (t.sign << 5) | t.mag24;
                        terms[trm_blk_off + (c * max_terms + ti) * row_block + lane] = byte;
                    }
                }
            }
        }

        Self {
            rows,
            padded_rows,
            chunks,
            row_block,
            max_terms,
            octaves,
            terms,
        }
    }

    pub fn byte_size(&self) -> usize {
        self.octaves.len() + self.terms.len()
    }
}

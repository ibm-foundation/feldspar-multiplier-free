// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Portable scalar kernels (select-add `lutsm`, factored general, 1-byte dequant `dq1b`, and `dq16`).

use crate::layout::{
    Dq16Matrix, FactoredGeneralMatrix, LutSmRowMajorMatrix, PermTfRowMajorMatrix,
};
use twindragon_core::{build_table24, PERMTF_DECODE_I8};

const TILE_CHUNKS: usize = 64;

/// Portable scalar sign-magnitude tail-free kernel (`lutsm`, 1 byte/chunk, multiplier-free).
pub fn matvec_lutsm_scalar(mat: &LutSmRowMajorMatrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    out.fill(0);

    let mut tile_tables = [[0i32; 25]; TILE_CHUNKS];
    let mut c0 = 0;
    while c0 < mat.chunks {
        let len = (mat.chunks - c0).min(TILE_CHUNKS);
        for k in 0..len {
            let c = c0 + k;
            tile_tables[k] = build_table24([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]);
        }
        for r in 0..mat.rows {
            let row = &mat.data[r * mat.chunks + c0..r * mat.chunks + c0 + len];
            let mut acc = 0i64;
            for k in 0..len {
                let code = row[k];
                let mag = (code & 0x1F) as usize;
                let sign = ((code >> 5) & 1) as i32;
                let oct = (code >> 6) as u32;
                let raw = tile_tables[k][mag];
                // Branchless conditional negate: sign=0 -> +raw, sign=1 -> -raw
                let mask = -sign;
                let signed_val = (raw ^ mask) - mask;
                acc += (signed_val as i64) << oct;
            }
            out[r] += acc;
        }
        c0 += len;
    }
}

/// Portable scalar factored general kernel (`T = 0..=4`) using ONLY the 24-entry table!
pub fn matvec_factored_scalar(mat: &FactoredGeneralMatrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    out.fill(0);

    let rb = mat.row_block;
    let mt = mat.max_terms;
    let num_blocks = mat.padded_rows / rb;

    let mut tile_tables = [[0i32; 25]; TILE_CHUNKS];
    let mut c0 = 0;
    while c0 < mat.chunks {
        let len = (mat.chunks - c0).min(TILE_CHUNKS);
        for k in 0..len {
            let c = c0 + k;
            tile_tables[k] = build_table24([x[4 * c], x[4 * c + 1], x[4 * c + 2], x[4 * c + 3]]);
        }
        for b in 0..num_blocks {
            let r_base = b * rb;
            let valid = (mat.rows - r_base).min(rb);
            let oct_blk = b * mat.chunks * rb;
            let trm_blk = b * mat.chunks * mt * rb;
            for k in 0..len {
                let c = c0 + k;
                let tbl = &tile_tables[k];
                let oct_slice = &mat.octaves[oct_blk + c * rb..oct_blk + c * rb + valid];
                let trm_base = trm_blk + c * mt * rb;
                for lane in 0..valid {
                    let mut sum = 0i64;
                    for ti in 0..mt {
                        let byte = mat.terms[trm_base + ti * rb + lane];
                        let mag = (byte & 0x1F) as usize;
                        let sign = ((byte >> 5) & 1) as i32;
                        let shift_q = (byte >> 6) as u32;
                        let raw = tbl[mag];
                        let mask = -sign;
                        let signed_val = (raw ^ mask) - mask;
                        sum += (signed_val as i64) << shift_q;
                    }
                    out[r_base + lane] += sum << (oct_slice[lane] as u32);
                }
            }
        }
        c0 += len;
    }
}

/// Portable scalar 1-byte/chunk dequant kernel (`dq1b`, Section 7's fair opponent).
pub fn matvec_dq1b_scalar(mat: &PermTfRowMajorMatrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    for r in 0..mat.rows {
        let row = &mat.data[r * mat.chunks..(r + 1) * mat.chunks];
        let mut acc = 0i64;
        for c in 0..mat.chunks {
            let w = PERMTF_DECODE_I8[row[c] as usize];
            acc += (w[0] as i64) * (x[4 * c] as i64)
                + (w[1] as i64) * (x[4 * c + 1] as i64)
                + (w[2] as i64) * (x[4 * c + 2] as i64)
                + (w[3] as i64) * (x[4 * c + 3] as i64);
        }
        out[r] = acc;
    }
}

/// Portable scalar 8-byte/chunk `i16` dequant kernel (`dq16`).
pub fn matvec_dq16_scalar(mat: &Dq16Matrix, x: &[i32], out: &mut [i64]) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    let cols = mat.chunks * 4;
    for r in 0..mat.rows {
        let w = &mat.weights[r * cols..(r + 1) * cols];
        let mut acc = 0i64;
        for i in 0..cols {
            acc += (w[i] as i64) * (x[i] as i64);
        }
        out[r] = acc;
    }
}

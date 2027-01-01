// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Round-to-nearest quantizer for the 4D polytope codebooks (`Twindragon-24`, `Twindragon-600`).
//!
//! This is the counterpart of `td_quantize_block_polytope` in `twindragon.cpp`
//! (`ggml/src/ggml-twindragon.c`). Both work in `f32`, in the same order, and write identical bytes.

/// Group of 128 weights sharing one binary16 scale.
const GROUP: usize = 128;
const CHUNKS: usize = GROUP / 4;

fn rht64_forward_f32(v: &mut [f32], signs: &[i8]) {
    for (x, &s) in v.iter_mut().zip(signs) {
        if s < 0 {
            *x = -*x;
        }
    }
    let mut h = 1;
    while h < 64 {
        for i in (0..64).step_by(h << 1) {
            for j in i..i + h {
                let (a, b) = (v[j], v[j + h]);
                v[j] = a + b;
                v[j + h] = a - b;
            }
        }
        h <<= 1;
    }
    for x in v.iter_mut() {
        *x *= 0.125;
    }
}

#[inline]
fn nearest(v: [f32; 4], lut: &[[i8; 4]]) -> u8 {
    let mut best_d2 = 1e38f32;
    let mut best = 0u8;
    for (i, w) in lut.iter().enumerate() {
        let e0 = v[0] - w[0] as f32;
        let e1 = v[1] - w[1] as f32;
        let e2 = v[2] - w[2] as f32;
        let e3 = v[3] - w[3] as f32;
        let d2 = e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3;
        if d2 < best_d2 {
            best_d2 = d2;
            best = i as u8;
        }
    }
    best
}

#[inline]
fn scaled(xg: &[f32], c: usize, inv_d: f32) -> [f32; 4] {
    [xg[4 * c] * inv_d, xg[4 * c + 1] * inv_d, xg[4 * c + 2] * inv_d, xg[4 * c + 3] * inv_d]
}

/// Returns the group scale (already rounded by `to_f16`) and writes the 32 codeword indices.
fn quantize_group(
    xg: &[f32],
    imp: [f32; 2],
    lut: &[[i8; 4]],
    init_div: f32,
    to_f16: fn(f32) -> f32,
    out: &mut [u8],
) -> f32 {
    let amax = xg.iter().fold(0.0f32, |m, &x| if x.abs() > m { x.abs() } else { m });
    if amax < 1e-12 {
        out.fill(0);
        return 0.0;
    }
    let d_base = amax / init_div;
    let mut best_d = d_base;
    let mut best_err = 1e38f32;
    let mut best_idx = [0u8; CHUNKS];
    for mult in [0.75f32, 0.92, 1.08, 1.28] {
        let mut d = d_base * mult;
        for _ in 0..2 {
            if d < 1e-12 {
                break;
            }
            let inv_d = 1.0 / d;
            let (mut num, mut den) = (0.0f32, 0.0f32);
            let mut idx = [0u8; CHUNKS];
            for c in 0..CHUNKS {
                let w_imp = imp[c >> 4];
                idx[c] = nearest(scaled(xg, c, inv_d), lut);
                for (j, &w) in lut[idx[c] as usize].iter().enumerate() {
                    let wf = w as f32;
                    num += w_imp * xg[4 * c + j] * wf;
                    den += w_imp * wf * wf;
                }
            }
            let d_ls = if den > 1e-12 { (num / den).abs() } else { d };
            let mut err = 0.0f32;
            for c in 0..CHUNKS {
                let w_imp = imp[c >> 4];
                for (j, &w) in lut[idx[c] as usize].iter().enumerate() {
                    let diff = xg[4 * c + j] - d_ls * w as f32;
                    err += w_imp * diff * diff;
                }
            }
            if err < best_err {
                best_err = err;
                best_d = d_ls;
                best_idx = idx;
            }
            d = d_ls;
        }
    }
    // settle the codes under the scale as stored
    let df = to_f16(best_d);
    if df > 1e-12 {
        let inv_d = 1.0 / df;
        for c in 0..CHUNKS {
            out[c] = nearest(scaled(xg, c, inv_d), lut);
        }
    } else {
        out.copy_from_slice(&best_idx);
    }
    df
}

/// Quantize a `[rows x cols]` matrix (`cols % 256 == 0`) to codebook indices and group-128 scales.
///
/// `signs` are the RHT-64 signs, `imatrix` optional per-column importances. Returns
/// `(indices [rows * cols / 4], scales [rows * cols / 128])`.
pub fn quantize_matrix_polytope_rtn_par(
    w: &[f32],
    rows: usize,
    cols: usize,
    lut: &[[i8; 4]],
    signs: &[i8],
    imatrix: Option<&[f64]>,
    to_f16: fn(f32) -> f32,
    num_threads: usize,
) -> (Vec<u8>, Vec<f64>) {
    assert_eq!(w.len(), rows * cols);
    assert_eq!(cols % 256, 0);
    assert_eq!(signs.len(), cols);
    // largest coordinate reached by the widest useful codewords
    let init_div = if lut.len() == 64 { 2.0f32 } else { 26.0 };
    // the rotation spreads diagonal importance evenly over each 64 elements
    let imp: Vec<f32> = match imatrix {
        Some(im) => im
            .chunks_exact(64)
            .map(|b| b.iter().map(|&v| (v as f32).max(1e-12)).sum::<f32>() * (1.0 / 64.0))
            .collect(),
        None => vec![1.0; cols / 64],
    };
    let (per_row, groups) = (cols / 4, cols / GROUP);
    let mut indices = vec![0u8; rows * per_row];
    let mut scales = vec![0.0f64; rows * groups];
    let rows_per_t = rows.div_ceil(num_threads.max(1)).max(1);
    std::thread::scope(|s| {
        for ((wt, it), st) in w
            .chunks(rows_per_t * cols)
            .zip(indices.chunks_mut(rows_per_t * per_row))
            .zip(scales.chunks_mut(rows_per_t * groups))
        {
            let imp = &imp;
            s.spawn(move || {
                let mut x = vec![0.0f32; cols];
                for (r, row) in wt.chunks_exact(cols).enumerate() {
                    x.copy_from_slice(row);
                    for (xb, sb) in x.chunks_exact_mut(64).zip(signs.chunks_exact(64)) {
                        rht64_forward_f32(xb, sb);
                    }
                    for g in 0..groups {
                        let at = r * per_row + g * CHUNKS;
                        st[r * groups + g] = quantize_group(
                            &x[g * GROUP..(g + 1) * GROUP],
                            [imp[2 * g], imp[2 * g + 1]],
                            lut,
                            init_div,
                            to_f16,
                            &mut it[at..at + CHUNKS],
                        ) as f64;
                    }
                }
            });
        }
    });
    (indices, scales)
}

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! CPU-executable simulator of the CUDA/Metal CTA/threadgroup cooperative kernels.
//!
//! Mirrors the exact shared-memory cooperative build, barriers, thread-to-row mapping,
//! and per-symbol arithmetic of `cuda/twindragon_kernels.cu` so the GPU algorithm can be
//! tested bit-exact against `matvec_ref` without requiring a physical GPU.

use crate::layout::{FactoredGeneralMatrix, LutSmRowMajorMatrix};
use twindragon_core::build_table24;
use std::sync::{Arc, Barrier};

const GPU_TILE_CHUNKS: usize = 64;

/// Simulate the CUDA/Metal `twindragon_lutsm_tf_kernel` using real OS threads and barriers.
/// Tests threadgroups smaller than, equal to, and larger than `GPU_TILE_CHUNKS`.
pub fn simulate_gpu_lutsm_tf(
    mat: &LutSmRowMajorMatrix,
    x: &[i32],
    out: &mut [i64],
    block_dim: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(block_dim >= 1);

    let num_blocks = (mat.rows + block_dim - 1) / block_dim;
    for blk in 0..num_blocks {
        let r_start = blk * block_dim;
        let active_rows = (mat.rows - r_start).min(block_dim);
        // Simulate all `block_dim` threads (including inactive tail threads participating in barriers).
        let barrier = Arc::new(Barrier::new(block_dim));
        // Shared memory table: `GPU_TILE_CHUNKS * 25` i32 entries (6.4 KiB).
        let shared = Arc::new(std::sync::Mutex::new([[0i32; 25]; GPU_TILE_CHUNKS]));
        let results = Arc::new(std::sync::Mutex::new(vec![0i64; active_rows]));

        std::thread::scope(|s| {
            for tid in 0..block_dim {
                let b_ref = Arc::clone(&barrier);
                let sh_ref = Arc::clone(&shared);
                let res_ref = Arc::clone(&results);
                s.spawn(move || {
                    let row = r_start + tid;
                    let mut acc = 0i64;
                    let mut c0 = 0usize;
                    while c0 < mat.chunks {
                        let tile_len = (mat.chunks - c0).min(GPU_TILE_CHUNKS);
                        // Phase 1: Cooperative shared-memory table build across threads in CTA.
                        let mut k = tid;
                        while k < tile_len {
                            let c = c0 + k;
                            let t24 = build_table24([
                                x[4 * c],
                                x[4 * c + 1],
                                x[4 * c + 2],
                                x[4 * c + 3],
                            ]);
                            sh_ref.lock().unwrap()[k] = t24;
                            k += block_dim;
                        }
                        b_ref.wait(); // __syncthreads() #1

                        // Phase 2: Each active thread accumulates its own row over the tile,
                        // reading 4 code bytes at a time as a u32 word.
                        if row < mat.rows {
                            let tbl_snapshot = *sh_ref.lock().unwrap();
                            let row_bytes = &mat.data[row * mat.chunks + c0..row * mat.chunks + c0 + tile_len];
                            let mut j = 0usize;
                            while j + 4 <= tile_len {
                                let word = u32::from_le_bytes([
                                    row_bytes[j],
                                    row_bytes[j + 1],
                                    row_bytes[j + 2],
                                    row_bytes[j + 3],
                                ]);
                                for lane in 0..4 {
                                    let code = ((word >> (8 * lane)) & 0xFF) as u8;
                                    let mag = (code & 0x1F) as usize;
                                    let sign = ((code >> 5) & 1) as i32;
                                    let oct = (code >> 6) as u32;
                                    let raw = tbl_snapshot[j + lane][mag];
                                    let mask = -sign;
                                    let val = (raw ^ mask) - mask;
                                    acc += (val as i64) << oct;
                                }
                                j += 4;
                            }
                            while j < tile_len {
                                let code = row_bytes[j];
                                let mag = (code & 0x1F) as usize;
                                let sign = ((code >> 5) & 1) as i32;
                                let oct = (code >> 6) as u32;
                                let raw = tbl_snapshot[j][mag];
                                let mask = -sign;
                                let val = (raw ^ mask) - mask;
                                acc += (val as i64) << oct;
                                j += 1;
                            }
                        }
                        b_ref.wait(); // __syncthreads() #2
                        c0 += tile_len;
                    }
                    if tid < active_rows {
                        res_ref.lock().unwrap()[tid] = acc;
                    }
                });
            }
        });

        let block_out = results.lock().unwrap();
        out[r_start..r_start + active_rows].copy_from_slice(&block_out);
    }
}

/// Simulate the general `T = 0..=4` factored CUDA kernel sharing the exact same 24-entry table.
pub fn simulate_gpu_factored(
    mat: &FactoredGeneralMatrix,
    x: &[i32],
    out: &mut [i64],
    block_dim: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    let rb = mat.row_block;
    let mt = mat.max_terms;

    let num_blocks = (mat.rows + block_dim - 1) / block_dim;
    for blk in 0..num_blocks {
        let r_start = blk * block_dim;
        let active_rows = (mat.rows - r_start).min(block_dim);
        let barrier = Arc::new(Barrier::new(block_dim));
        let shared = Arc::new(std::sync::Mutex::new([[0i32; 25]; GPU_TILE_CHUNKS]));
        let results = Arc::new(std::sync::Mutex::new(vec![0i64; active_rows]));

        std::thread::scope(|s| {
            for tid in 0..block_dim {
                let b_ref = Arc::clone(&barrier);
                let sh_ref = Arc::clone(&shared);
                let res_ref = Arc::clone(&results);
                s.spawn(move || {
                    let row = r_start + tid;
                    let mut acc = 0i64;
                    let mut c0 = 0usize;
                    while c0 < mat.chunks {
                        let tile_len = (mat.chunks - c0).min(GPU_TILE_CHUNKS);
                        let mut k = tid;
                        while k < tile_len {
                            let c = c0 + k;
                            sh_ref.lock().unwrap()[k] = build_table24([
                                x[4 * c],
                                x[4 * c + 1],
                                x[4 * c + 2],
                                x[4 * c + 3],
                            ]);
                            k += block_dim;
                        }
                        b_ref.wait();

                        if row < mat.rows {
                            let tbl = *sh_ref.lock().unwrap();
                            let b_idx = row / rb;
                            let lane = row % rb;
                            let oct_blk = b_idx * mat.chunks * rb;
                            let trm_blk = b_idx * mat.chunks * mt * rb;
                            for k in 0..tile_len {
                                let c = c0 + k;
                                let mut sym_sum = 0i64;
                                for ti in 0..mt {
                                    let byte = mat.terms[trm_blk + (c * mt + ti) * rb + lane];
                                    let mag = (byte & 0x1F) as usize;
                                    let sign = ((byte >> 5) & 1) as i32;
                                    let shift_q = (byte >> 6) as u32;
                                    let raw = tbl[k][mag];
                                    let mask = -sign;
                                    let val = (raw ^ mask) - mask;
                                    sym_sum += (val as i64) << shift_q;
                                }
                                let oct = mat.octaves[oct_blk + c * rb + lane] as u32;
                                acc += sym_sum << oct;
                            }
                        }
                        b_ref.wait();
                        c0 += tile_len;
                    }
                    if tid < active_rows {
                        res_ref.lock().unwrap()[tid] = acc;
                    }
                });
            }
        });

        let block_out = results.lock().unwrap();
        out[r_start..r_start + active_rows].copy_from_slice(&block_out);
    }
}

/// Simulate the Metal/CUDA `twindragon_htwist_k{2,3,4}_metal` threadgroup cooperative kernel
/// (`4.35 KiB` `s_t16[64][17]` shared table, 32-row coalesced `HTwistBlockedMatrix` layout,
/// zero multiplies) using real OS threads and barriers.
pub fn simulate_gpu_htwist(
    mat: &crate::htwist::HTwistBlockedMatrix,
    x: &[i32],
    out: &mut [i64],
    block_dim: usize,
) {
    assert_eq!(x.len(), mat.chunks * 4);
    assert_eq!(out.len(), mat.rows);
    assert!(block_dim >= 1);

    let nib_planes = crate::htwist::HTwistBlockedMatrix::nib_planes_per_block(mat.chunks, mat.k_bits);
    let num_blocks = (mat.rows + block_dim - 1) / block_dim;
    for blk_tg in 0..num_blocks {
        let r_start = blk_tg * block_dim;
        let active_rows = (mat.rows - r_start).min(block_dim);
        let barrier = Arc::new(Barrier::new(block_dim));
        // Threadgroup shared memory: 64 * 17 * 4 = 4.35 KiB (odd stride avoids bank conflicts).
        let shared = Arc::new(std::sync::Mutex::new([[0i32; 17]; GPU_TILE_CHUNKS]));
        let results = Arc::new(std::sync::Mutex::new(vec![0i64; active_rows]));

        std::thread::scope(|s| {
            for tid in 0..block_dim {
                let b_ref = Arc::clone(&barrier);
                let sh_ref = Arc::clone(&shared);
                let res_ref = Arc::clone(&results);
                s.spawn(move || {
                    let row = r_start + tid;
                    let blk = row >> 5;
                    let lane = row & 31;
                    let nib_blk = blk * nib_planes * 32;
                    let tw_blk = blk * mat.chunks;
                    let mut acc = 0i64;
                    let mut c0 = 0usize;

                    while c0 < mat.chunks {
                        let tile_len = (mat.chunks - c0).min(GPU_TILE_CHUNKS);
                        let mut k = tid;
                        while k < tile_len {
                            let c = c0 + k;
                            let t16 = twindragon_core::build_htwist_table16([
                                x[4 * c],
                                x[4 * c + 1],
                                x[4 * c + 2],
                                x[4 * c + 3],
                            ]);
                            let mut guard = sh_ref.lock().unwrap();
                            guard[k][..16].copy_from_slice(&t16);
                            k += block_dim;
                        }
                        b_ref.wait(); // threadgroup_barrier #1

                        if row < mat.rows {
                            let tbl = *sh_ref.lock().unwrap();
                            let eval_term = |t16: &[i32; 17], tw_off: usize, nib: u8| -> i64 {
                                let raw = t16[tw_off | ((nib & 7) as usize)];
                                let mask = -(((nib >> 3) & 1) as i32);
                                ((raw ^ mask) - mask) as i64
                            };
                            for k in 0..tile_len {
                                let c = c0 + k;
                                let tw_off = (((mat.twists[tw_blk + c] >> lane) & 1) << 3) as usize;
                                let chunk_sum = match mat.k_bits {
                                    2 => {
                                        let n01 = mat.nibs[nib_blk + c * 32 + lane];
                                        eval_term(&tbl[k], tw_off, n01 & 0x0F)
                                            + (eval_term(&tbl[k], tw_off, n01 >> 4) << 1)
                                    }
                                    3 => {
                                        let pair = c >> 1;
                                        let is_odd = c & 1;
                                        let p_off = nib_blk + pair * 3 * 32;
                                        let n01 = mat.nibs[p_off + is_odd * 32 + lane];
                                        let n2p = mat.nibs[p_off + 2 * 32 + lane];
                                        let n2 = if is_odd == 0 { n2p & 0x0F } else { n2p >> 4 };
                                        eval_term(&tbl[k], tw_off, n01 & 0x0F)
                                            + (eval_term(&tbl[k], tw_off, n01 >> 4) << 1)
                                            + (eval_term(&tbl[k], tw_off, n2) << 2)
                                    }
                                    4 => {
                                        let n01 = mat.nibs[nib_blk + (2 * c) * 32 + lane];
                                        let n23 = mat.nibs[nib_blk + (2 * c + 1) * 32 + lane];
                                        eval_term(&tbl[k], tw_off, n01 & 0x0F)
                                            + (eval_term(&tbl[k], tw_off, n01 >> 4) << 1)
                                            + (eval_term(&tbl[k], tw_off, n23 & 0x0F) << 2)
                                            + (eval_term(&tbl[k], tw_off, n23 >> 4) << 3)
                                    }
                                    _ => unreachable!(),
                                };
                                acc += chunk_sum;
                            }
                        }
                        b_ref.wait(); // threadgroup_barrier #2
                        c0 += tile_len;
                    }
                    if tid < active_rows {
                        res_ref.lock().unwrap()[tid] = acc;
                    }
                });
            }
        });

        let block_out = results.lock().unwrap();
        out[r_start..r_start + active_rows].copy_from_slice(&block_out);
    }
}


// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

//! Cross-verification harness comparing the Twindragon CXL-NMC FPGA memory layout
//! and `twindragon_htwist_engine.sv` FSM directly against the real Rust
//! `twindragon_core` and `twindragon_kernels` crates (`HTwistBlockedMatrix` +
//! `matvec_htwist_ref` + `matvec_htwist_scalar`).

extern crate twindragon_core;
extern crate twindragon_kernels;

use twindragon_core::{build_htwist_table16, matvec_htwist_ref, HTwistSymbol};
use twindragon_kernels::{matvec_htwist_scalar, HTwistBlockedMatrix};

/// Exact byte-level mirror of `twindragon_htwist_engine.sv` operating over a
/// 64-byte cacheline HDM array populated directly from `HTwistBlockedMatrix`.
fn run_rtl_fsm_over_hdm(
    hdm: &mut [[u8; 64]],
    rows: usize,
    chunks: usize,
    k_bits: u8,
    addr_nibs: usize,
    addr_twists: usize,
    addr_act: usize,
    addr_out: usize,
) -> (usize, usize, usize) {
    let num_blocks = (rows + 31) / 32;
    let base_nibs_line = addr_nibs >> 6;
    let base_tw_line = addr_twists >> 6;
    let base_act_line = addr_act >> 6;
    let base_out_line = addr_out >> 6;

    let mut act_cache: Option<(usize, [u8; 64])> = None;
    let mut tw_cache: Option<(usize, [u8; 64])> = None;
    let mut nib_cache: Option<(usize, [u8; 64])> = None;
    let mut k3_p2_cache: Option<usize> = None;

    let mut n01_reg = [0u8; 32];
    let mut n23_reg = [0u8; 32];
    let mut tw_idx = 0usize;
    let mut k3_pair_plane_base = 0usize;
    let mut rd_lines = 0usize;
    let mut wr_lines = 0usize;
    let mut cycles = 0usize;

    for blk_idx in 0..num_blocks {
        let mut acc = [0i64; 32];
        cycles += 1; // S_CLR_ACC

        for chunk_idx in 0..chunks {
            // S_FETCH_ACT
            let act_line_req = base_act_line + (chunk_idx >> 3);
            cycles += 1;
            let act_line_data = match act_cache {
                Some((l, d)) if l == act_line_req => d,
                _ => {
                    let d = hdm[act_line_req];
                    act_cache = Some((act_line_req, d));
                    rd_lines += 1;
                    cycles += 1;
                    d
                }
            };

            // S_FETCH_TW
            let tw_line_req = base_tw_line + (tw_idx >> 4);
            cycles += 1;
            let tw_line_data = match tw_cache {
                Some((l, d)) if l == tw_line_req => d,
                _ => {
                    let d = hdm[tw_line_req];
                    tw_cache = Some((tw_line_req, d));
                    rd_lines += 1;
                    cycles += 1;
                    d
                }
            };

            // S_FETCH_N01
            let p01_plane = match k_bits {
                2 => tw_idx,
                3 => k3_pair_plane_base + (chunk_idx & 1),
                4 => tw_idx << 1,
                _ => unreachable!(),
            };
            let nib0_line_req = base_nibs_line + (p01_plane >> 1);
            cycles += 1;
            let nib_line_data = match nib_cache {
                Some((l, d)) if l == nib0_line_req => d,
                _ => {
                    let d = hdm[nib0_line_req];
                    nib_cache = Some((nib0_line_req, d));
                    rd_lines += 1;
                    cycles += 1;
                    d
                }
            };

            if (p01_plane & 1) != 0 {
                n01_reg.copy_from_slice(&nib_line_data[32..64]);
            } else {
                n01_reg.copy_from_slice(&nib_line_data[0..32]);
            }

            if k_bits == 4 {
                n23_reg.copy_from_slice(&nib_line_data[32..64]);
            } else if k_bits == 2 {
                n23_reg = [0u8; 32];
            } else {
                // S_FETCH_K3_P2
                let p2_plane = k3_pair_plane_base + 2;
                let p2_line_req = base_nibs_line + (p2_plane >> 1);
                cycles += 1;
                if k3_p2_cache != Some(p2_plane) {
                    let p2_data = match nib_cache {
                        Some((l, d)) if l == p2_line_req => d,
                        _ => {
                            let d = hdm[p2_line_req];
                            nib_cache = Some((p2_line_req, d));
                            rd_lines += 1;
                            cycles += 1;
                            d
                        }
                    };
                    if (p2_plane & 1) != 0 {
                        n23_reg.copy_from_slice(&p2_data[32..64]);
                    } else {
                        n23_reg.copy_from_slice(&p2_data[0..32]);
                    }
                    k3_p2_cache = Some(p2_plane);
                }
            }

            // S_COMPUTE (twindragon_t16_builder + 32x twindragon_htwist_pe)
            let act_off = (chunk_idx & 7) * 8;
            let a = i16::from_le_bytes([act_line_data[act_off], act_line_data[act_off + 1]]) as i32;
            let b = i16::from_le_bytes([act_line_data[act_off + 2], act_line_data[act_off + 3]]) as i32;
            let c = i16::from_le_bytes([act_line_data[act_off + 4], act_line_data[act_off + 5]]) as i32;
            let d = i16::from_le_bytes([act_line_data[act_off + 6], act_line_data[act_off + 7]]) as i32;
            let t16 = build_htwist_table16([a, b, c, d]);

            let tw_off = (tw_idx & 15) * 4;
            let tw_mask = u32::from_le_bytes([
                tw_line_data[tw_off],
                tw_line_data[tw_off + 1],
                tw_line_data[tw_off + 2],
                tw_line_data[tw_off + 3],
            ]);

            for g in 0..32 {
                let tw = ((tw_mask >> g) & 1) as usize;
                let nib0 = n01_reg[g] & 0xF;
                let nib1 = (n01_reg[g] >> 4) & 0xF;
                let nib2 = if k_bits == 3 && (chunk_idx & 1) != 0 {
                    (n23_reg[g] >> 4) & 0xF
                } else {
                    n23_reg[g] & 0xF
                };
                let nib3 = (n23_reg[g] >> 4) & 0xF;
                let nibs = [nib0, nib1, nib2, nib3];

                let mut delta = 0i64;
                for k in 0..(k_bits as usize) {
                    let raw = t16[(tw << 3) | ((nibs[k] & 7) as usize)] as i64;
                    let val = if (nibs[k] & 8) != 0 { -raw } else { raw };
                    delta += val << k;
                }
                acc[g] += delta;
            }

            cycles += 1;
            tw_idx += 1;
            if k_bits == 3 && (chunk_idx == chunks - 1 || (chunk_idx & 1) != 0) {
                k3_pair_plane_base += 3;
            }
        }

        // S_WRITEBACK
        for wb_beat in 0..4 {
            let mut wstrb = 0u64;
            let mut wdata = [0u8; 64];
            for i in 0..8 {
                let lane_id = (wb_beat << 3) | i;
                let row_id = (blk_idx << 5) | lane_id;
                wdata[i * 8..(i + 1) * 8].copy_from_slice(&acc[lane_id].to_le_bytes());
                if row_id < rows {
                    wstrb |= 0xFFu64 << (i * 8);
                }
            }
            cycles += 1;
            if wstrb != 0 {
                let out_line = base_out_line + ((blk_idx << 2) | wb_beat);
                for byte_i in 0..64 {
                    if ((wstrb >> byte_i) & 1) != 0 {
                        hdm[out_line][byte_i] = wdata[byte_i];
                    }
                }
                wr_lines += 1;
                cycles += 1;
            }
        }
    }

    (cycles, rd_lines, wr_lines)
}

fn next_rng(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

fn main() {
    let cases = [
        (1, 1, 2u8, 0x1111_2222u32),
        (37, 9, 2u8, 0x1234_5678u32),
        (1, 1, 3u8, 0x3333_4444u32),
        (45, 11, 3u8, 0x9ABC_DEF1u32),
        (64, 16, 3u8, 0x2468_ACE1u32),
        (50, 17, 4u8, 0xDEAD_C0DEu32),
        (128, 64, 4u8, 0xF31D_59A2u32),
    ];

    for (rows, chunks, k_bits, mut rng) in cases {
        let mut syms = Vec::with_capacity(rows * chunks);
        for _ in 0..(rows * chunks) {
            let r = next_rng(&mut rng);
            let mut nibs = [0u8; 5];
            nibs[0] = ((r >> 1) & 0xF) as u8;
            nibs[1] = ((r >> 5) & 0xF) as u8;
            nibs[2] = ((r >> 9) & 0xF) as u8;
            nibs[3] = ((r >> 13) & 0xF) as u8;
            syms.push(HTwistSymbol {
                twist: (r & 1) as u8,
                k_bits,
                nibs,
            });
        }

        // Full signed int16 edge-case activations including extremes (-32767..+32767)
        let mut x_i16 = Vec::with_capacity(chunks * 4);
        let mut x_i32 = Vec::with_capacity(chunks * 4);
        for i in 0..(chunks * 4) {
            let v: i16 = match i {
                0 => -32767,
                1 => 32767,
                2 => -128,
                3 => 127,
                _ => ((next_rng(&mut rng) as i32 % 65535) - 32767) as i16,
            };
            x_i16.push(v);
            x_i32.push(v as i32);
        }

        // Pack using the REAL Rust `HTwistBlockedMatrix::from_symbols`
        let mat = HTwistBlockedMatrix::from_symbols(&syms, rows, chunks, k_bits);

        let mut ref_out = vec![0i64; rows];
        let mut scalar_out = vec![0i64; rows];
        matvec_htwist_ref(&syms, rows, chunks, &x_i32, &mut ref_out);
        matvec_htwist_scalar(&mat, &x_i32, &mut scalar_out);
        assert_eq!(ref_out, scalar_out, "Rust ref vs scalar mismatch");

        // Load exact `HTwistBlockedMatrix` bytes straight into 64B-cacheline CXL HDM
        let mut hdm = vec![[0u8; 64]; 4096]; // 256 KiB HDM
        let addr_nibs = 0x00000usize;
        let addr_twists = 0x10000usize;
        let addr_act = 0x20000usize;
        let addr_out = 0x30000usize;

        for (i, byte) in mat.nibs.iter().enumerate() {
            let abs = addr_nibs + i;
            hdm[abs >> 6][abs & 63] = *byte;
        }
        for (i, word) in mat.twists.iter().enumerate() {
            let bytes = word.to_le_bytes();
            for b in 0..4 {
                let abs = addr_twists + i * 4 + b;
                hdm[abs >> 6][abs & 63] = bytes[b];
            }
        }
        for (i, val) in x_i16.iter().enumerate() {
            let bytes = val.to_le_bytes();
            for b in 0..2 {
                let abs = addr_act + i * 2 + b;
                hdm[abs >> 6][abs & 63] = bytes[b];
            }
        }

        // Plant guard canaries past `rows`
        let padded_rows = ((rows + 31) / 32) * 32;
        for r in 0..padded_rows {
            let abs = addr_out + r * 8;
            hdm[abs >> 6][(abs & 63)..(abs & 63) + 8]
                .copy_from_slice(&0xCAFE_BABE_DEAD_F00Du64.to_le_bytes());
        }

        let (cycles, rd_lines, wr_lines) = run_rtl_fsm_over_hdm(
            &mut hdm,
            rows,
            chunks,
            k_bits,
            addr_nibs,
            addr_twists,
            addr_act,
            addr_out,
        );

        for r in 0..padded_rows {
            let abs = addr_out + r * 8;
            let raw = &hdm[abs >> 6][(abs & 63)..(abs & 63) + 8];
            let got = i64::from_le_bytes(raw.try_into().unwrap());
            if r < rows {
                assert_eq!(
                    got, ref_out[r],
                    "BIT-EXACT MISMATCH at H{k_bits} ({rows}x{}) row {r}: got={got}, ref={}",
                    chunks * 4,
                    ref_out[r]
                );
            } else {
                assert_eq!(
                    got as u64, 0xCAFE_BABE_DEAD_F00D,
                    "Guard canary overwritten at padded row {r}"
                );
            }
        }

        println!(
            "PASS [Rust Parity | H{k_bits}-Twist | rows={rows:3}, K_dim={:3}]: \
             BIT-EXACT match vs twindragon-core | cycles={cycles:5} | HDM rd={rd_lines:3} wr={wr_lines:2} lines",
            chunks * 4
        );
    }

    println!("ALL RUST CROSS-VERIFICATION CASES PASSED (0 errors, 100% bit-exact int64)!");
}

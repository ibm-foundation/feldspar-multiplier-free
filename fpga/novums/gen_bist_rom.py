#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Converts Channel 0 (128x512 H4-Twist, 65,536 real Rust-quantized weights) from
`fpga/build/vectors/mc_h4_llm_512x512.bin` into synthesizable Verilog `.mem`
ROM files + `bist_params.svh` for live physical-FPGA execution on Novums.co
(Arty A7-100T, Nexys Video, ZCU104, or Alveo U250).
"""
from __future__ import annotations

import struct
from pathlib import Path


def main() -> None:
    fpga_dir = Path(__file__).resolve().parent.parent
    vec_path = fpga_dir / "build/vectors/mc_h4_llm_512x512.bin"
    out_dir = Path(__file__).resolve().parent / "rom"
    out_dir.mkdir(parents=True, exist_ok=True)

    data = vec_path.read_bytes()
    off = 0
    num_ch, total_rows, chunks, k_bits, rht_en, rht_sign_len = struct.unpack_from("<6I", data, off)
    off += 24
    cols = chunks * 4

    x_bytes = cols * 2
    x_raw = data[off : off + x_bytes]
    off += x_bytes
    off += rht_sign_len

    # Read Channel 0 (128 x 512 H4-Twist block)
    ch0_rows, nib_bytes, tw_words = struct.unpack_from("<3I", data, off)
    off += 12
    nibs = data[off : off + nib_bytes]
    off += nib_bytes
    tw_bytes_len = tw_words * 4
    twists = data[off : off + tw_bytes_len]
    off += tw_bytes_len
    exp_out = struct.unpack_from(f"<{ch0_rows}q", data, off)

    # Compact HDM address map inside LINE_ADDR_W = 10 (1024 lines = 64 KiB)
    #   Lines   0..511 (0x0000..0x7FFF): nibs   (32 KiB)
    #   Lines 512..543 (0x8000..0x87FF): twists (2 KiB)
    #   Lines 576..591 (0x9000..0x93FF): act    (1 KiB)
    #   Lines 640..655 (0xA000..0xA3FF): out    (1 KiB)
    TOTAL_INIT_LINES = 608  # covers 0..607 (nibs + twists + act)
    mem = bytearray(TOTAL_INIT_LINES * 64)
    mem[0x0000 : 0x0000 + len(nibs)] = nibs
    mem[0x8000 : 0x8000 + len(twists)] = twists
    mem[0x9000 : 0x9000 + len(x_raw)] = x_raw

    # Write 512-bit hex lines (MSB first for $readmemh)
    init_lines = []
    for l in range(TOTAL_INIT_LINES):
        chunk = mem[l * 64 : (l + 1) * 64]
        init_lines.append(chunk[::-1].hex())
    (out_dir / "bist_hdm_init.mem").write_text("\n".join(init_lines) + "\n")

    # Write 64-bit signed expected outputs (2's complement hex, 128 entries)
    exp_lines = [f"{v & ((1 << 64) - 1):016x}" for v in exp_out]
    (out_dir / "bist_exp_out.mem").write_text("\n".join(exp_lines) + "\n")

    svh = f"""// Auto-generated from Rust golden vector: {vec_path.name} (Ch 0: {ch0_rows}x{cols} H{k_bits})
localparam int BIST_ROWS        = {ch0_rows};
localparam int BIST_CHUNKS      = {chunks};
localparam int BIST_K_BITS      = {k_bits};
localparam int BIST_INIT_LINES  = {TOTAL_INIT_LINES};
localparam logic [39:0] BIST_ADDR_NIBS   = 40'h00_0000_0000;
localparam logic [39:0] BIST_ADDR_TWISTS = 40'h00_0000_8000;
localparam logic [39:0] BIST_ADDR_ACT    = 40'h00_0000_9000;
localparam logic [39:0] BIST_ADDR_OUT    = 40'h00_0000_A000;
"""
    (out_dir / "bist_params.svh").write_text(svh)
    print(f"Generated Novums BIST ROMs: {ch0_rows}x{cols} H{k_bits}, {TOTAL_INIT_LINES} lines (38 KiB), exp[0..3]={exp_out[:4]}")


if __name__ == "__main__":
    main()

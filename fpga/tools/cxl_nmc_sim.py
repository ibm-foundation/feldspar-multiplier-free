#!/usr/bin/env python3
# Copyright IBM Corp. 2026
# SPDX-License-Identifier: Apache-2.0

"""
Twindragon v0.2 CXL-NMC FPGA Proof-of-Concept:
  1. Cycle-accurate bit-exact behavioral model of `twindragon_cxl_device_top.sv`
     (CXL.io CSRs + CXL.mem 64B cacheline protocol + HDM arbiter + 32-lane H-Twist engine).
  2. Structural RTL static checker verifying port-name bindings, block balance,
     and zero runtime multipliers across all SystemVerilog files in `fpga/rtl/`.
"""

from __future__ import annotations

import argparse
import os
import re
import struct
import sys
from pathlib import Path
from typing import Dict, List, Tuple


# -----------------------------------------------------------------------------
# Exact Reference H-Twist Math (matches crates/twindragon-core/src/htwist.rs)
# -----------------------------------------------------------------------------
def build_t16(a: int, b: int, c: int, d: int) -> List[int]:
    ab_p = a + b
    ab_m = a - b
    cd_p = c + d
    cd_m = c - d
    return [
        ab_p + cd_p,
        ab_p + cd_m,
        ab_p - cd_m,
        ab_p - cd_p,
        ab_m + cd_p,
        ab_m + cd_m,
        ab_m - cd_m,
        ab_m - cd_p,
        -((b + d) << 1),
        -((b + c) << 1),
        (c - b) << 1,
        (d - b) << 1,
        -((a + d) << 1),
        -((a + c) << 1),
        (c - a) << 1,
        (d - a) << 1,
    ]


def dot_with_t16(t16: List[int], twist: int, k_bits: int, nibs: Tuple[int, int, int, int]) -> int:
    tw_off = (twist & 1) << 3
    acc = 0
    for k in range(k_bits):
        nib = nibs[k] & 0xF
        raw = t16[tw_off | (nib & 7)]
        val = -raw if (nib & 8) else raw
        acc += val << k
    return acc


# -----------------------------------------------------------------------------
# Cycle-Accurate Behavioral Model of `twindragon_cxl_device_top.sv`
# -----------------------------------------------------------------------------
class TwindragonCxlDeviceModel:
    def __init__(self, line_addr_w: int = 12):
        self.line_addr_w = line_addr_w
        self.num_lines = 1 << line_addr_w
        self.hdm = [bytearray(64) for _ in range(self.num_lines)]
        self.perf_cxl_rd = 0
        self.perf_cxl_wr = 0
        self.perf_nmc_cycles = 0
        self.perf_nmc_rd = 0
        self.perf_nmc_wr = 0

    def cxl_mem_write_line(self, byte_addr: int, data: bytes, wstrb: int = (1 << 64) - 1) -> None:
        assert (byte_addr & 0x3F) == 0, "CXL.mem address must be 64B aligned"
        line = byte_addr >> 6
        assert 0 <= line < self.num_lines, f"HDM OOB write at 0x{byte_addr:x}"
        assert len(data) == 64
        for b in range(64):
            if (wstrb >> b) & 1:
                self.hdm[line][b] = data[b]
        self.perf_cxl_wr += 1

    def cxl_mem_read_line(self, byte_addr: int) -> bytes:
        assert (byte_addr & 0x3F) == 0, "CXL.mem address must be 64B aligned"
        line = byte_addr >> 6
        assert 0 <= line < self.num_lines, f"HDM OOB read at 0x{byte_addr:x}"
        self.perf_cxl_rd += 1
        return bytes(self.hdm[line])

    def clear_perf(self) -> None:
        self.perf_cxl_rd = 0
        self.perf_cxl_wr = 0
        self.perf_nmc_cycles = 0
        self.perf_nmc_rd = 0
        self.perf_nmc_wr = 0

    def run_nmc_matvec(
        self,
        rows: int,
        chunks: int,
        k_bits: int,
        addr_nibs: int,
        addr_twists: int,
        addr_act: int,
        addr_out: int,
    ) -> None:
        """Executes the exact FSM of `twindragon_htwist_engine.sv` cycle by cycle."""
        assert rows >= 1 and chunks >= 1 and k_bits in (2, 3, 4)
        assert (addr_nibs & 0x3F) == 0 and (addr_twists & 0x3F) == 0
        assert (addr_act & 0x3F) == 0 and (addr_out & 0x3F) == 0

        num_blocks = (rows + 31) >> 5
        base_nibs_line = addr_nibs >> 6
        base_tw_line = addr_twists >> 6
        base_act_line = addr_act >> 6
        base_out_line = addr_out >> 6

        act_cache_valid, act_cache_line, act_cache_data = False, 0, bytes(64)
        tw_cache_valid, tw_cache_line, tw_cache_data = False, 0, bytes(64)
        nib_cache_valid, nib_cache_line, nib_cache_data = False, 0, bytes(64)
        k3_p2_valid, k3_p2_plane = False, 0
        n01_reg = bytes(32)
        n23_reg = bytes(32)

        tw_idx = 0
        k3_pair_plane_base = 0
        cycles = 0
        rd_lines = 0
        wr_lines = 0

        for blk_idx in range(num_blocks):
            # S_CLR_ACC (1 cycle)
            acc = [0] * 32
            cycles += 1

            for chunk_idx in range(chunks):
                # S_FETCH_ACT (+ S_WAIT_ACT on miss)
                act_line_req = base_act_line + (chunk_idx >> 3)
                cycles += 1
                if not (act_cache_valid and act_cache_line == act_line_req):
                    act_cache_data = bytes(self.hdm[act_line_req])
                    act_cache_line = act_line_req
                    act_cache_valid = True
                    rd_lines += 1
                    cycles += 1  # S_WAIT_ACT

                # S_FETCH_TW (+ S_WAIT_TW on miss)
                tw_line_req = base_tw_line + (tw_idx >> 4)
                cycles += 1
                if not (tw_cache_valid and tw_cache_line == tw_line_req):
                    tw_cache_data = bytes(self.hdm[tw_line_req])
                    tw_cache_line = tw_line_req
                    tw_cache_valid = True
                    rd_lines += 1
                    cycles += 1  # S_WAIT_TW

                # S_FETCH_N01 (+ S_WAIT_N01 on miss)
                if k_bits == 2:
                    p01_plane = tw_idx
                elif k_bits == 3:
                    p01_plane = k3_pair_plane_base + (chunk_idx & 1)
                else:
                    p01_plane = tw_idx << 1

                nib0_line_req = base_nibs_line + (p01_plane >> 1)
                cycles += 1
                if not (nib_cache_valid and nib_cache_line == nib0_line_req):
                    nib_cache_data = bytes(self.hdm[nib0_line_req])
                    nib_cache_line = nib0_line_req
                    nib_cache_valid = True
                    rd_lines += 1
                    cycles += 1  # S_WAIT_N01

                n01_reg = nib_cache_data[32:64] if (p01_plane & 1) else nib_cache_data[0:32]
                if k_bits == 4:
                    n23_reg = nib_cache_data[32:64]
                elif k_bits == 2:
                    n23_reg = bytes(32)
                else:
                    # S_FETCH_K3_P2 (+ S_WAIT_K3_P2 on miss)
                    p2_plane = k3_pair_plane_base + 2
                    p2_line_req = base_nibs_line + (p2_plane >> 1)
                    cycles += 1
                    if not (k3_p2_valid and k3_p2_plane == p2_plane):
                        if not (nib_cache_valid and nib_cache_line == p2_line_req):
                            nib_cache_data = bytes(self.hdm[p2_line_req])
                            nib_cache_line = p2_line_req
                            nib_cache_valid = True
                            rd_lines += 1
                            cycles += 1  # S_WAIT_K3_P2
                        n23_reg = nib_cache_data[32:64] if (p2_plane & 1) else nib_cache_data[0:32]
                        k3_p2_plane = p2_plane
                        k3_p2_valid = True

                # S_COMPUTE (1 cycle: T16 builder + 32 parallel H-Twist PEs)
                act_slot = chunk_idx & 7
                a, b, c_x, d = struct.unpack_from("<4h", act_cache_data, act_slot * 8)
                t16 = build_t16(a, b, c_x, d)

                tw_slot = tw_idx & 15
                tw_mask = struct.unpack_from("<I", tw_cache_data, tw_slot * 4)[0]

                for g in range(32):
                    nb01 = n01_reg[g]
                    nb23 = n23_reg[g]
                    nib0 = nb01 & 0xF
                    nib1 = (nb01 >> 4) & 0xF
                    nib2 = ((nb23 >> 4) & 0xF) if (k_bits == 3 and (chunk_idx & 1)) else (nb23 & 0xF)
                    nib3 = (nb23 >> 4) & 0xF
                    tw = (tw_mask >> g) & 1
                    acc[g] += dot_with_t16(t16, tw, k_bits, (nib0, nib1, nib2, nib3))

                cycles += 1
                tw_idx += 1
                if k_bits == 3 and (chunk_idx == chunks - 1 or (chunk_idx & 1)):
                    k3_pair_plane_base += 3

            # S_WRITEBACK (4 beats x 8 int64 = 32 lanes)
            for wb_beat in range(4):
                wdata = bytearray(64)
                wstrb = 0
                for i in range(8):
                    lane_id = (wb_beat << 3) | i
                    row_id = (blk_idx << 5) | lane_id
                    struct.pack_into("<q", wdata, i * 8, acc[lane_id])
                    if row_id < rows:
                        wstrb |= 0xFF << (i * 8)
                cycles += 1
                if wstrb != 0:
                    out_line = base_out_line + ((blk_idx << 2) | wb_beat)
                    for byte_i in range(64):
                        if (wstrb >> byte_i) & 1:
                            self.hdm[out_line][byte_i] = wdata[byte_i]
                    wr_lines += 1
                    cycles += 1  # S_WRITEBACK_WAIT

        self.perf_nmc_cycles = cycles
        self.perf_nmc_rd = rd_lines
        self.perf_nmc_wr = wr_lines


# -----------------------------------------------------------------------------
# Static SystemVerilog Structural Linter (Port Binding + Block Balance + 0 Mul)
# -----------------------------------------------------------------------------
def strip_sv_comments(src: str) -> str:
    src = re.sub(r"/\*.*?\*/", "", src, flags=re.S)
    src = re.sub(r"//.*", "", src)
    return src


def parse_module_ports(sv_text: str) -> Dict[str, List[str]]:
    """Extracts declared ANSI port names for each module in a SV file."""
    clean = strip_sv_comments(sv_text)
    modules: Dict[str, List[str]] = {}
    for m in re.finditer(r"\bmodule\s+(\w+)\s*(?:#\s*\([^;]*?\)\s*)?\(([^;]*?)\)\s*;", clean, flags=re.S):
        mod_name = m.group(1)
        port_blob = m.group(2)
        ports: List[str] = []
        for entry in port_blob.split(","):
            entry = entry.strip()
            if not entry:
                continue
            ident = re.findall(r"\b([A-Za-z_]\w*)\s*(?:\[[^\]]+\])?$", entry)
            if ident:
                ports.append(ident[-1])
        modules[mod_name] = ports
    return modules


def verify_rtl_files(rtl_dir: Path, tb_dir: Path) -> bool:
    ok = True
    sv_files = sorted(list(rtl_dir.glob("*.sv")) + list(tb_dir.glob("*.sv")))
    declared_ports: Dict[str, List[str]] = {}

    # Pass 1: Balance checks, zero-multiplier datapath check, port collection
    for path in sv_files:
        text = path.read_text()
        clean = strip_sv_comments(text)
        declared_ports.update(parse_module_ports(text))

        # Check structural keyword balance
        pairs = [
            ("module", "endmodule"),
            ("begin", "end"),
            ("case", "endcase"),
            ("function", "endfunction"),
            ("task", "endtask"),
            ("generate", "endgenerate"),
        ]
        for kw_open, kw_close in pairs:
            n_open = len(re.findall(rf"\b{kw_open}\b", clean))
            n_close = len(re.findall(rf"\b{kw_close}\b", clean))
            if n_open != n_close:
                print(f"RTL LINT FAIL [{path.name}]: {kw_open}({n_open}) != {kw_close}({n_close})")
                ok = False

        # Verify zero runtime multipliers in RTL modules (only parameter/indexed part-select `*` allowed)
        if path.parent == rtl_dir:
            for lineno, raw_line in enumerate(text.splitlines(), 1):
                code = re.sub(r"/\*.*?\*/", "", raw_line)
                code = re.sub(r"//.*", "", code)
                code = re.sub(r"\(\*.*?\*\)", "", code)  # strip synthesis attributes (* ram_style = ... *)
                if "*" not in code:
                    continue
                # Allowed constant-width / constant-stride index expressions:
                allowed = re.search(
                    r"(16\*T16_W|i\*T16_W|64\*ACT_W|\*ACT_W|g\*8|b\*8|\*\s*(64|32|16|8)\b)", code
                )
                if not allowed:
                    print(f"RTL LINT FAIL [{path.name}:{lineno}]: unexpected '*' operator: {raw_line.strip()}")
                    ok = False

    # Pass 2: Verify every submodule instantiation binds exact declared port names
    inst_re = re.compile(
        r"\b(\w+)\s+(?:#\s*\([^;]*?\)\s*)?(\w+)\s*\((.*?)\)\s*;",
        flags=re.S,
    )
    for path in sv_files:
        clean = strip_sv_comments(path.read_text())
        for m in inst_re.finditer(clean):
            callee, inst_name, body = m.group(1), m.group(2), m.group(3)
            if callee not in declared_ports:
                continue
            connected = re.findall(r"\.(\w+)\s*\(", body)
            expected = declared_ports[callee]
            missing = set(expected) - set(connected)
            extra = set(connected) - set(expected)
            if missing or extra:
                print(
                    f"RTL LINT FAIL [{path.name} -> {callee} {inst_name}]: "
                    f"missing={sorted(missing)}, extra={sorted(extra)}"
                )
                ok = False

    if ok:
        print(
            f"PASS [RTL Static Linter]: {len(sv_files)} SV files checked | "
            f"{len(declared_ports)} modules | all ports matched | 0 datapath multipliers!"
        )
    return ok


# -----------------------------------------------------------------------------
# Self-Test Matching tb_twindragon_cxl_device.sv + LLM 4096x4096 Bandwidth Report
# -----------------------------------------------------------------------------
def xorshift32(state: int) -> int:
    x = state & 0xFFFFFFFF
    x ^= (x << 13) & 0xFFFFFFFF
    x ^= (x >> 17) & 0xFFFFFFFF
    x ^= (x << 5) & 0xFFFFFFFF
    return x & 0xFFFFFFFF


def run_model_tests() -> bool:
    cases = [
        (37, 9, 2, 0x12345678),
        (45, 11, 3, 0x9ABCDEF1),
        (64, 16, 3, 0x2468ACE1),
        (50, 17, 4, 0xDEADC0DE),
        (96, 24, 4, 0xF31D59A2),
    ]
    dev = TwindragonCxlDeviceModel(line_addr_w=12)
    all_ok = True

    for rows, chunks, k_bits, seed in cases:
        rng = seed
        padded_rows = ((rows + 31) // 32) * 32
        num_blocks = padded_rows // 32
        if k_bits == 2:
            nib_planes_per_blk = chunks
        elif k_bits == 3:
            nib_planes_per_blk = ((chunks + 1) // 2) * 3
        else:
            nib_planes_per_blk = chunks * 2

        nib_buf = bytearray(num_blocks * nib_planes_per_blk * 32)
        tw_buf = [0] * (num_blocks * chunks)
        act_buf = [0] * (chunks * 4)
        exp_acc = [0] * rows

        for i in range(chunks * 4):
            rng = xorshift32(rng)
            act_buf[i] = (rng & 0x1FFF) - 4096

        for b in range(num_blocks):
            for c in range(chunks):
                tw_mask = 0
                for lane in range(32):
                    r = b * 32 + lane
                    if r < rows:
                        rng = xorshift32(rng)
                        tw = rng & 1
                        n0 = (rng >> 1) & 0xF
                        n1 = (rng >> 5) & 0xF
                        n2 = (rng >> 9) & 0xF
                        n3 = (rng >> 13) & 0xF
                        if tw:
                            tw_mask |= 1 << lane
                        if k_bits == 2:
                            nib_buf[(b * nib_planes_per_blk + c) * 32 + lane] = n0 | (n1 << 4)
                        elif k_bits == 3:
                            pair = c >> 1
                            is_odd = c & 1
                            p_off = (b * nib_planes_per_blk + pair * 3) * 32
                            nib_buf[p_off + is_odd * 32 + lane] = n0 | (n1 << 4)
                            if is_odd == 0:
                                nib_buf[p_off + 2 * 32 + lane] |= n2
                            else:
                                nib_buf[p_off + 2 * 32 + lane] |= n2 << 4
                        else:
                            idx = (b * nib_planes_per_blk + 2 * c) * 32 + lane
                            nib_buf[idx] = n0 | (n1 << 4)
                            nib_buf[idx + 32] = n2 | (n3 << 4)
                        t16 = build_t16(act_buf[4 * c], act_buf[4 * c + 1], act_buf[4 * c + 2], act_buf[4 * c + 3])
                        exp_acc[r] += dot_with_t16(t16, tw, k_bits, (n0, n1, n2, n3))
                tw_buf[b * chunks + c] = tw_mask

        addr_nibs, addr_tw, addr_act, addr_out = 0x00000, 0x10000, 0x20000, 0x30000

        # Load resident weights via CXL.mem
        for off in range(0, len(nib_buf), 64):
            chunk = bytes(nib_buf[off : off + 64]).ljust(64, b"\x00")
            dev.cxl_mem_write_line(addr_nibs + off, chunk)

        tw_bytes = struct.pack(f"<{len(tw_buf)}I", *tw_buf)
        for off in range(0, len(tw_bytes), 64):
            chunk = tw_bytes[off : off + 64].ljust(64, b"\x00")
            dev.cxl_mem_write_line(addr_tw + off, chunk)

        # Fill output region with canary to test partial-row strobes
        canary = struct.pack("<8Q", *([0xCAFEBABEDEADF00D] * 8))
        for i in range(num_blocks * 4):
            dev.cxl_mem_write_line(addr_out + i * 64, canary)

        # Measure steady-state per-token CXL traffic
        dev.clear_perf()
        act_bytes = struct.pack(f"<{len(act_buf)}h", *act_buf)
        for off in range(0, len(act_bytes), 64):
            chunk = act_bytes[off : off + 64].ljust(64, b"\x00")
            dev.cxl_mem_write_line(addr_act + off, chunk)

        dev.run_nmc_matvec(rows, chunks, k_bits, addr_nibs, addr_tw, addr_act, addr_out)

        # Read back exact int64 results via CXL.mem
        mismatches = 0
        for i in range(num_blocks * 4):
            line = dev.cxl_mem_read_line(addr_out + i * 64)
            vals = struct.unpack("<8q", line)
            uvals = struct.unpack("<8Q", line)
            for lane_i in range(8):
                r = i * 8 + lane_i
                if r < rows:
                    if vals[lane_i] != exp_acc[r]:
                        mismatches += 1
                else:
                    if uvals[lane_i] != 0xCAFEBABEDEADF00D:
                        print(f"FAIL: Canary clobbered at padded row {r}")
                        all_ok = False

        if mismatches != 0:
            print(f"FAIL [H{k_bits} {rows}x{chunks*4}]: {mismatches} mismatches")
            all_ok = False
        else:
            print(
                f"PASS [H{k_bits}-Twist | rows={rows:3d}, K_dim={chunks*4:3d}]: "
                f"0 mismatches | cycles={dev.perf_nmc_cycles:5d} | "
                f"local_HDM_rd={dev.perf_nmc_rd:3d} lines | "
                f"host_CXL={dev.perf_cxl_rd + dev.perf_cxl_wr:2d} lines "
                f"(rd={dev.perf_cxl_rd}, wr={dev.perf_cxl_wr})"
            )

    # Analytic 4096x4096 H4-Twist CXL traffic amplification projection
    rows_llm, chunks_llm = 4096, 1024
    num_blks = rows_llm // 32
    weight_lines = num_blks * chunks_llm + (num_blks * chunks_llm) // 16  # nibs + twists
    host_x_lines_i16 = chunks_llm // 8
    host_out_lines_i64 = num_blks * 4
    amp_i16_i64 = weight_lines / (host_x_lines_i16 + host_out_lines_i64)
    # Paper A8/i32 projection (4KB in + 16KB out vs 8.91MB weights)
    amp_a8_i32 = (weight_lines * 64) / (4096 + 16384)
    print(
        f"\n[4096x4096 H4-Twist Projection] "
        f"Local HDM weight reads = {weight_lines * 64 / 1e6:.2f} MB ({weight_lines:,} lines) | "
        f"Host CXL traffic (i16/i64 PoC) = {(host_x_lines_i16 + host_out_lines_i64)*64/1024:.1f} KiB "
        f"({amp_i16_i64:.1f}x reduction; {amp_a8_i32:.0f}x at A8/i32)"
    )
    return all_ok


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify-rtl", action="store_true", help="Run static RTL structural checks")
    args = parser.parse_args()

    fpga_root = Path(__file__).resolve().parent.parent
    ok = True
    if args.verify_rtl:
        ok = verify_rtl_files(fpga_root / "rtl", fpga_root / "tb") and ok
    ok = run_model_tests() and ok
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

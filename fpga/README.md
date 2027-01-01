# Twindragon v0.2 CXL 3.0 Near-Memory Compute (NMC) FPGA Proof-of-Concept

A synthesizable, hardware-verified SystemVerilog proof-of-concept for a **CXL 3.0 Type-3 memory expander with embedded Twindragon v0.2 `H-Twist` Near-Memory Compute** — implementing the multiplier-free, zero-DSP near-memory architecture from [`paper/main.tex`](../paper/main.tex) (Section 6) and verified **100% bit-exact (`int64`)** against `crates/twindragon-core` and `crates/twindragon-kernels` via live **Verilator 5**, **Icarus Verilog 13**, and **Yosys 0.72** Xilinx UltraScale+ synthesis.

## Architecture Overview

Real CXL FPGA devices (Intel Agilex 7 I-Series R-Tile CXL IP, AMD Versal CPM5, or Alveo U55C / XCVU47P) terminate the PCIe Gen5 SerDes PHY and CXL Flit/Link layer in hardened IP and expose `CXL.io` (BAR0 AXI4-Lite) and `CXL.mem` (512-bit / 64-byte cacheline HDM) to FPGA user logic.

This PoC provides both a **single-channel** device (`twindragon_cxl_device_top.sv`, 32 PEs) and a **4-channel row-sharded** CXL 3.0 device (`twindragon_cxl_multichan_top.sv`, **128 parallel PEs + 4 on-chip RHT-64 units, 0 DSPs**):

```text
  Host ── CXL.io (BAR0 AXI4-Lite) ──► ┌───────────────────────────────────────────────────────┐
       0x000..0x7FF: Ch 0..3 + DVSEC  │           twindragon_cxl_multichan_top.sv               │
       0x800..0x824: Global BCAST     │  • CXL 3.0 DVSEC (Vendor 0x1E98, HDM Decoder 0)       │
                                      │  • Global BROADCAST_START doorbell & aggregate perfs  │
  Host ── CXL.mem (512b / 64B line) ─►│  • CXL.mem Crossbar + Broadcast Write Aperture (b39)  │
       addr[39]=0: Unicast Ch 0..3    ├─────────────┬─────────────┬─────────────┬─────────────┤
       addr[39]=1: 1-txn BCAST to all │  Channel 0  │  Channel 1  │  Channel 2  │  Channel 3  │
                                      │ ┌─────────┐ │ ┌─────────┐ │ ┌─────────┐ │ ┌─────────┐ │
                                      │ │ CSR +   │ │ │ CSR +   │ │ │ CSR +   │ │ │ CSR +   │ │
                                      │ │ Arbiter │ │ │ Arbiter │ │ │ Arbiter │ │ │ Arbiter │ │
                                      │ └────┬────┘ │ └────┬────┘ │ └────┬────┘ │ └────┬────┘ │
                                      │  32x H-Twist│  32x H-Twist│  32x H-Twist│  32x H-Twist│
                                      │  PE (0 DSP) │  PE (0 DSP) │  PE (0 DSP) │  PE (0 DSP) │
                                      │  + RHT-64   │  + RHT-64   │  + RHT-64   │  + RHT-64   │
                                      │  + Act SRAM │  + Act SRAM │  + Act SRAM │  + Act SRAM │
                                      │  + 256K HDM │  + 256K HDM │  + 256K HDM │  + 256K HDM │
                                      └─────────────┴─────────────┴─────────────┴─────────────┘
```

### Key Hardware Features

- **Zero Multipliers / Zero DSPs:** Confirmed via Yosys UltraScale+ synthesis with DSP packing enabled (`0 DSP48` cells across the entire device). `twindragon_t16_builder.sv` computes all 16 `T16` entries in 16 adds/subs + 1-bit wire shifts; each `twindragon_htwist_pe.sv` lane performs 16-to-1 LUT selects, conditional sign, fixed wire shifts (`<< 0..3`), and 64-bit exact accumulation.
- **Native 64-Byte CXL Cacheline Alignment:** Operates directly on the Rust `HTwistBlockedMatrix` layout with zero repacking:
  - `H4-Twist` (`K=4`): `n01[32B] + n23[32B]` = **exact 1 cacheline (64B)** per chunk across 32 rows.
  - `H3-Twist` (`K=3`): `0.75` cachelines/chunk across 32 rows; `H2-Twist` (`K=2`): `0.5` cachelines/chunk.
  - `twists`: 16 chunks of 32-row twist masks per 64B line; `x` (`int16`): 8 chunks per 64B line; `acc` (`int64`): 4 lines/block with per-row byte strobes for arbitrary non-multiple-of-32 row counts.
- **On-Chip Activation Scratchpad & Multiplier-Free Block-64 RHT (`twindragon_rht64.sv`):** Prefetches `x` from HDM **once** per matvec into a 16 KiB single-port scratchpad SRAM, optionally applying the exact orthonormal integer Block-64 Randomized Hadamard Transform `(H_64 * diag(signs) * x) >>> 3` in 7 cycles per 64 elements with **0 multipliers** (matching `fwht_inplace_i64` in `crates/twindragon-core/src/codebook.rs`).
- **CXL 3.0 DVSEC & Broadcast Write Aperture:** Exposes CXL Consortium Vendor ID `0x1E98` DVSEC registers + HDM Decoder 0 (`0x100..0x124`), including live `Mem_Enable` gating (`CXL_RSP_ERR` + `poison` when disabled), plus a bit-39 CXL.mem broadcast aperture so the host uploads `x` across all channels in a **single** CXL.mem stream.

## Measured Live Verilator + Rust Co-Simulation Results

Executed on the real Verilator-compiled 4-channel (128-PE) RTL (`make cosim-4ch`) using binary golden vectors generated directly from `libtwindragon_core.rlib` and `libtwindragon_kernels.rlib`:

| Workload (4ch, 128 PEs) | Bit-Exact Errors | Cycles | Latency @ 250 MHz | Throughput | Local HDM Reads | Host `CXL.mem` (Rd+Wr) | Link Amplification |
|---|---:|---:|---:|---:|---:|---:|---:|
| `H2-Twist` `140×64` (non-32 rows) | **0** | 108 | 0.43 µs | 20.74 GW/s | 80 lines (11.85 GB/s) | 34 lines (32+2) | 2.35× |
| `H3-Twist` `180×108` (odd chunks) | **0** | 273 | 1.09 µs | 17.80 GW/s | 312 lines (18.29 GB/s) | 36 lines (32+4) | 8.67× |
| `H4-Twist + RHT64` `256×256` | **0** | 492 | 1.97 µs | 33.30 GW/s | 580 lines (18.86 GB/s) | 40 lines (32+8) | 14.50× |
| `H4-Twist` `512×512` | **0** | 1,733 | 6.93 µs | **37.82 GW/s** | 2,240 lines (20.68 GB/s) | 80 lines (64+16) | **28.00×** |
| `H4-Twist + RHT64` `512×512` | **0** | 1,814 | 7.26 µs | **36.13 GW/s** | 2,244 lines (19.79 GB/s) | 80 lines (64+16) | **28.05×** |

- Enabling full on-chip multiplier-free **RHT-64** on `512×512` adds only **+81 cycles (+4.7%)**.
- Scaling the same architecture to a `4096×4096` `H4-Twist` LLM projection keeps **8.91 MB** (`139,264` cachelines) of weight reads inside local device memory while crossing CXL with only **40 KiB** (`i16`/`i64`, **218×** reduction) or **20 KiB** (`A8`/`i32`, **435×** reduction).

## Measured Yosys Xilinx UltraScale+ (`xcup`) Synthesis Utilization

Synthesized with Yosys 0.72 (`synth_xilinx -family xcup`, DSP packing **enabled**, `ACT_W = 8` / `T16_W = 11` matching `paper/main.tex` Section 6):

| Module | LUTs (`LUT2..6`) | Est. LCs | `CARRY4` | FFs (`FD*`) | **DSPs** | % of XCVU47P LUTs |
|---|---:|---:|---:|---:|---:|---:|
| `twindragon_t16_builder` (shared / 32 lanes) | 157 | 79 | 72 | 0 | **0** | 0.01% |
| `twindragon_htwist_pe` (1 lane, `K=2,3,4`, `i64` acc) | 468 | 390 | 32 | 64 | **0** | 0.04% |
| `32 × twindragon_htwist_pe` (1 channel compute array) | 14,976 | 12,480 | 1,024 | 2,048 | **0** | 1.15% |
| `twindragon_rht64` (Block-64 multiplier-free RHT) | 5,315 | 5,071 | 697 | 965 | **0** | 0.41% |
| `twindragon_htwist_engine` control & caches | 4,364 | — | 150 | 4,309 | **0** | 0.33% |
| `cxl_io_csr` (AXI4-Lite BAR0 + CXL 3.0 DVSEC) | 547 | 525 | 0 | 574 | **0** | 0.04% |
| `cxl_hdm_arbiter` (512b CXL.mem + device-bias) | 1,203 | 686 | 16 | 86 | **0** | 0.09% |
| **Total 1-Channel CXL-NMC Logic (excl. HDM RAM)** | **26,562** | **22,381** | **1,959** | **8,016** | **0** | **2.04%** |

*(In Vivado, `RAM32X1D` LUTRAM packing shrinks the per-lane 16-to-1 `T16` lookup muxes further, and external HDM maps to HBM2/DDR5 controllers rather than LUTs.)*

## Directory Layout

| Path | Description |
|---|---|
| `rtl/twindragon_cxl_defs.svh` | CXL.mem opcodes, CXL 3.0 DVSEC (`0x1E98`), per-channel & multi-channel CSR map |
| `rtl/twindragon_t16_builder.sv` | Multiplier-free 16-entry `T16` table generator (exact match to `build_htwist_table16`) |
| `rtl/twindragon_htwist_pe.sv` | Single-lane multiplier-free H-Twist select-add PE (`K ∈ {2,3,4}`, `i64` acc) |
| `rtl/twindragon_rht64.sv` | 7-cycle iterative multiplier-free Block-64 RHT engine (`>>> 3`, 0 DSPs) |
| `rtl/twindragon_htwist_engine.sv` | 32-lane NMC engine + 16 KiB activation scratchpad + RHT-64 + zero-bubble fetch FSM |
| `rtl/cxl_io_csr.sv` | Compliant AXI4-Lite BAR0 CSRs + CXL 3.0 DVSEC + HDM Decoder 0 + IRQ |
| `rtl/cxl_hdm_arbiter.sv` | CXL.mem 512b arbiter with DVSEC `Mem_Enable` gate, device-bias guard & OOB ERR |
| `rtl/cxl_hdm_ram.sv` | Synthesizable 512b byte-enable local HDM RAM (URAM/BRAM PoC) |
| `rtl/twindragon_cxl_device_top.sv` | Single-channel (32-PE) CXL 3.0 NMC top-level |
| `rtl/twindragon_cxl_multichan_top.sv` | 4-channel (128-PE) row-sharded CXL 3.0 NMC top-level with broadcast aperture |
| `tb/tb_twindragon_cxl_device.sv` | Self-checking 1-channel SV testbench (BAR0, DVSEC, CXL.mem, `H2/H3/H4`) |
| `tb/tb_multichan_cosim.cpp` | Verilator C++ host driver for 4-channel Rust co-simulation (outputs VCD waveform) |
| `tools/gen_rust_vectors.rs` | Generates binary `HTwistBlockedMatrix` + `fwht_inplace_i64` vectors from Rust crates |
| `tools/verify_against_rust.rs` | Standalone Rust crate bit-exact parity verifier |
| `tools/cxl_nmc_sim.py` | Cycle-accurate Python model + static RTL port/zero-multiplier linter |
| `scripts/synth_yosys*.ys` | Open-source Yosys UltraScale+ synthesis scripts (full device & A8 compute core) |
| `scripts/synth_vivado.tcl` | Non-project-mode Vivado XCVU47P synthesis script |
| `constraints/twindragon_cxl_timing.xdc` | 250 MHz timing + `USE_DSP no` constraints |

## Running All Verification & Synthesis Flows

```bash
cd fpga

# Run strict Verilator -Wall lint, Icarus Verilog 1ch, Verilator 1ch, 4ch Rust co-sim, & Rust parity
make all

# Individual flows:
make lint-verilator   # Strict -Wall lint on both 1-ch and 4-ch tops (0 warnings)
make sim-iverilog     # Icarus Verilog 13 RTL simulation
make sim-verilator    # Verilator 5 1-channel SV testbench
make cosim-4ch        # 4-channel (128-PE) Verilator + Rust co-sim + VCD waveform
make synth-yosys-a8   # Yosys UltraScale+ synthesis of A8 compute core (T16, PE, RHT-64)
make synth-yosys      # Yosys UltraScale+ synthesis of full CXL device (proves 0 DSPs)
make synth-vivado     # Vivado XCVU47P out-of-context synthesis
```

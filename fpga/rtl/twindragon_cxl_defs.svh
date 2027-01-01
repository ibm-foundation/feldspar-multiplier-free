// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 CXL 3.0 Near-Memory Compute (NMC) FPGA Proof-of-Concept
// Shared protocol definitions, CXL.mem opcodes, CXL.io BAR0 CSRs, and DVSEC map.
// =============================================================================
`ifndef TWINDRAGON_CXL_DEFS_SVH
`define TWINDRAGON_CXL_DEFS_SVH

/* verilator lint_off UNUSEDPARAM */

// -----------------------------------------------------------------------------
// Device Identity & Capability Constants
// -----------------------------------------------------------------------------
localparam logic [31:0] TWINDRAGON_DEVICE_ID = 32'hF31D_0202; // Twindragon v0.2 CXL PoC v2 (RHT64+SRAM+DVSEC)
// CXL_CAP_HDR layout:
//   [31:24] = 8'h30 (CXL 3.0 Type-3 + Near-Memory Compute)
//   [23:16] = 8'd32 (LANES = 32 parallel H-Twist PEs per channel)
//   [15:8]  = 8'd64 (CXL.mem cacheline bytes = 64B / 512-bit)
//   [7:4]   = 4'b0111 (Supported rate classes: bit0=H2, bit1=H3, bit2=H4)
//   [3:0]   = 4'b0011 (bit0=ZERO_DSP, bit1=ONCHIP_RHT64)
localparam logic [31:0] TWINDRAGON_CXL_CAP_HDR = 32'h3020_4073;

// Official CXL Consortium PCIe Vendor ID (0x1E98) DVSEC constants
localparam logic [15:0] CXL_DVSEC_VENDOR_ID  = 16'h1E98;
localparam logic [31:0] CXL_DVSEC_HDR1_VAL   = {12'h03C, 4'h1, CXL_DVSEC_VENDOR_ID};
localparam logic [31:0] CXL_DVSEC_HDR2_VAL   = 32'h0000_0000; // PCIe DVSEC for CXL Device (ID=0)
// CXL Capability: IO_Cap=1[2], Mem_Cap=1[3], Mem_HwInit=1[4], HDM_Count=1[5:4->bits 5:4=01 -> 0x001D]
localparam logic [31:0] CXL_DVSEC_CAP_VAL    = 32'h0000_041C; // Type-3 IO+Mem+HwInit, 1 HDM decoder

// -----------------------------------------------------------------------------
// CXL.mem Request / Response Opcodes (CXL 2.0/3.0 HDM User-Logic Shim)
// -----------------------------------------------------------------------------
localparam logic [3:0] CXL_REQ_MEM_RD     = 4'h0; // Full 64B cacheline read
localparam logic [3:0] CXL_REQ_MEM_WR     = 4'h1; // Full 64B cacheline write
localparam logic [3:0] CXL_REQ_MEM_WR_PTL = 4'h2; // Partial 64B write (uses wstrb)

localparam logic [3:0] CXL_RSP_DRS        = 4'h0; // Data Response (MemRd completion)
localparam logic [3:0] CXL_RSP_NDR        = 4'h1; // No-Data Response (MemWr completion)
localparam logic [3:0] CXL_RSP_ERR        = 4'hF; // Protocol / Out-of-range Error

// CXL.mem Meta Field States
localparam logic [1:0] CXL_META_INVALID   = 2'b00;
localparam logic [1:0] CXL_META_ANY       = 2'b01;
localparam logic [1:0] CXL_META_SHARED    = 2'b10;

// -----------------------------------------------------------------------------
// Per-Channel CXL.io (PCIe BAR0 / AXI4-Lite) CSR Byte Offsets (0x000..0x1FF)
// -----------------------------------------------------------------------------
localparam logic [8:0] CSR_DEVICE_ID          = 9'h000; // RO: Device ID
localparam logic [8:0] CSR_CXL_CAP_HDR        = 9'h004; // RO: CXL NMC Capability Header
localparam logic [8:0] CSR_HDM_SIZE_KB        = 9'h008; // RO: Local HDM capacity in KiB
localparam logic [8:0] CSR_CTRL               = 9'h00C; // WO/RW: [0]=START, [1]=CLR_DONE, [2]=CLR_PERF, [3]=IRQ_EN
localparam logic [8:0] CSR_STATUS             = 9'h010; // RO: [0]=BUSY, [1]=DONE, [2]=ERR_CFG, [3]=HDM_LOCKED
localparam logic [8:0] CSR_CFG_ROWS           = 9'h014; // RW: Output rows R (>= 1)
localparam logic [8:0] CSR_CFG_CHUNKS         = 9'h018; // RW: 4-weight chunks C (K_dim = 4*C, >= 1)
localparam logic [8:0] CSR_CFG_K_BITS         = 9'h01C; // RW: H-Twist order K in {2, 3, 4}
localparam logic [8:0] CSR_ADDR_NIBS_LO       = 9'h020; // RW: HDM byte addr of HTwistBlockedMatrix.nibs (64B aligned)
localparam logic [8:0] CSR_ADDR_NIBS_HI       = 9'h024; // RW: Upper 32b of nibs addr
localparam logic [8:0] CSR_ADDR_TWISTS_LO     = 9'h028; // RW: HDM byte addr of HTwistBlockedMatrix.twists (64B aligned)
localparam logic [8:0] CSR_ADDR_TWISTS_HI     = 9'h02C; // RW: Upper 32b of twists addr
localparam logic [8:0] CSR_ADDR_ACT_LO        = 9'h030; // RW: HDM byte addr of int16 activations x (64B aligned)
localparam logic [8:0] CSR_ADDR_ACT_HI        = 9'h034; // RW: Upper 32b of act addr
localparam logic [8:0] CSR_ADDR_OUT_LO        = 9'h038; // RW: HDM byte addr of int64 outputs acc (64B aligned)
localparam logic [8:0] CSR_ADDR_OUT_HI        = 9'h03C; // RW: Upper 32b of out addr
localparam logic [8:0] CSR_PERF_NMC_CYCLES    = 9'h040; // RO: Elapsed clock cycles of last NMC matvec
localparam logic [8:0] CSR_PERF_NMC_RD_LINES  = 9'h044; // RO: Local 64B HDM reads by NMC (stays on-device)
localparam logic [8:0] CSR_PERF_NMC_WR_LINES  = 9'h048; // RO: Local 64B HDM writes by NMC (stays on-device)
localparam logic [8:0] CSR_PERF_CXL_RD_LINES  = 9'h04C; // RO: Host 64B CXL.mem reads (crosses CXL link)
localparam logic [8:0] CSR_PERF_CXL_WR_LINES  = 9'h050; // RO: Host 64B CXL.mem writes (crosses CXL link)
localparam logic [8:0] CSR_SCRATCH            = 9'h054; // RW: Host scratch register for BAR0 probe test
localparam logic [8:0] CSR_CFG_FLAGS          = 9'h058; // RW: [0]=RHT64_EN, [1]=BYPASS_ACT_SRAM
localparam logic [8:0] CSR_ADDR_RHT_LO        = 9'h05C; // RW: HDM byte addr of RHT-64 sign bitmasks (64B aligned)
localparam logic [8:0] CSR_ADDR_RHT_HI        = 9'h060; // RW: Upper 32b of RHT sign mask addr

// CXL 3.0 PCIe DVSEC Capability & HDM Decoder 0 Registers (BAR0 + 0x100..0x124)
localparam logic [8:0] CSR_DVSEC_HDR1         = 9'h100; // RO: CXL Vendor ID 0x1E98 + Rev + Len
localparam logic [8:0] CSR_DVSEC_HDR2         = 9'h104; // RO: DVSEC ID = 0x0000
localparam logic [8:0] CSR_CXL_DVSEC_CAP      = 9'h108; // RO: CXL.io + CXL.mem + HDM capabilities
localparam logic [8:0] CSR_CXL_DVSEC_CTRL     = 9'h10C; // RW: [0]=IO_EN, [1]=MEM_EN
localparam logic [8:0] CSR_CXL_DVSEC_STATUS   = 9'h110; // RO: [0]=MEM_ACTIVE
localparam logic [8:0] CSR_HDM_DEC0_BASE_LO   = 9'h114; // RW: HDM Decoder 0 Base Low
localparam logic [8:0] CSR_HDM_DEC0_BASE_HI   = 9'h118; // RW: HDM Decoder 0 Base High
localparam logic [8:0] CSR_HDM_DEC0_SIZE_LO   = 9'h11C; // RO: HDM Decoder 0 Size Low (bytes)
localparam logic [8:0] CSR_HDM_DEC0_SIZE_HI   = 9'h120; // RO: HDM Decoder 0 Size High (bytes)
localparam logic [8:0] CSR_HDM_DEC0_CTRL      = 9'h124; // RW: [0]=COMMIT, RO: [1]=COMMITTED

// -----------------------------------------------------------------------------
// Multi-Channel Global Controller CSRs (BAR0 + 0x800..0x824)
// -----------------------------------------------------------------------------
localparam logic [11:0] MC_CSR_DEVICE_ID      = 12'h800; // RO: Multi-channel Device ID
localparam logic [11:0] MC_CSR_INFO           = 12'h804; // RO: [31:16]=NUM_CH, [15:0]=LANES_PER_CH
localparam logic [11:0] MC_CSR_GLOBAL_CTRL    = 12'h808; // WO/RW: [0]=BCAST_START, [1]=BCAST_CLR_DONE, [2]=BCAST_CLR_PERF, [3]=IRQ_EN
localparam logic [11:0] MC_CSR_GLOBAL_STATUS  = 12'h80C; // RO: [7:0]=ch_busy, [15:8]=ch_done, [16]=ALL_DONE, [17]=ANY_BUSY, [18]=ANY_ERR
localparam logic [11:0] MC_CSR_BCAST_MASK     = 12'h810; // RW: Channel mask for CXL.mem broadcast writes
localparam logic [11:0] MC_CSR_PERF_CYCLES    = 12'h814; // RO: Wall-clock cycles of parallel multi-channel run
localparam logic [11:0] MC_CSR_PERF_HDM_RD    = 12'h818; // RO: Sum of local HDM 64B reads across all channels
localparam logic [11:0] MC_CSR_PERF_HDM_WR    = 12'h81C; // RO: Sum of local HDM 64B writes across all channels
localparam logic [11:0] MC_CSR_PERF_CXL_RD    = 12'h820; // RO: Total host CXL.mem 64B reads across CXL link
localparam logic [11:0] MC_CSR_PERF_CXL_WR    = 12'h824; // RO: Total host CXL.mem 64B writes across CXL link

/* verilator lint_on UNUSEDPARAM */

`endif // TWINDRAGON_CXL_DEFS_SVH

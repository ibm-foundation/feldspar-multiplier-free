// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 CXL 3.0 Type-3 + Near-Memory Compute (NMC) Single-Channel Top
// =============================================================================
`timescale 1ns/1ps
`include "twindragon_cxl_defs.svh"

module twindragon_cxl_device_top #(
    parameter int LINE_ADDR_W     = 12, // 4096 x 64B = 256 KiB local HDM
    parameter int ADDR_W          = 40, // 1 TiB CXL HDM address space
    parameter int ACT_W           = 16, // Signed activation width (16=A15, 8=A8)
    parameter int ACT_SRAM_ADDR_W = 8   // 256 lines = 16 KiB on-chip activation scratchpad
) (
    input  logic              clk,
    input  logic              rst_n,

    // CXL.io Interface (PCIe BAR0 AXI4-Lite Slave)
    input  logic [11:0]       cxl_io_awaddr,
    input  logic              cxl_io_awvalid,
    output logic              cxl_io_awready,
    input  logic [31:0]       cxl_io_wdata,
    input  logic [3:0]        cxl_io_wstrb,
    input  logic              cxl_io_wvalid,
    output logic              cxl_io_wready,
    output logic [1:0]        cxl_io_bresp,
    output logic              cxl_io_bvalid,
    input  logic              cxl_io_bready,
    input  logic [11:0]       cxl_io_araddr,
    input  logic              cxl_io_arvalid,
    output logic              cxl_io_arready,
    output logic [31:0]       cxl_io_rdata,
    output logic [1:0]        cxl_io_rresp,
    output logic              cxl_io_rvalid,
    input  logic              cxl_io_rready,

    // CXL.mem Interface (512-bit / 64-byte Cacheline Slave)
    input  logic              cxl_mem_req_valid,
    output logic              cxl_mem_req_ready,
    input  logic [3:0]        cxl_mem_req_opcode,
    input  logic [ADDR_W-1:0] cxl_mem_req_addr,
    input  logic [15:0]       cxl_mem_req_tag,
    input  logic [1:0]        cxl_mem_req_meta,
    input  logic [511:0]      cxl_mem_req_wdata,
    input  logic [63:0]       cxl_mem_req_wstrb,
    output logic              cxl_mem_rsp_valid,
    input  logic              cxl_mem_rsp_ready,
    output logic [3:0]        cxl_mem_rsp_opcode,
    output logic [15:0]       cxl_mem_rsp_tag,
    output logic [1:0]        cxl_mem_rsp_meta,
    output logic [511:0]      cxl_mem_rsp_rdata,
    output logic              cxl_mem_rsp_poison,

    // Host Completion Interrupt (MSI-X / CXL.io)
    output logic              irq_out
);

    logic              start_pulse;
    logic              perf_clr_pulse;
    logic [31:0]       cfg_rows;
    logic [31:0]       cfg_chunks;
    logic [2:0]        cfg_k_bits;
    logic              cfg_rht_en;
    logic              cfg_bypass_act_sram;
    logic [ADDR_W-1:0] addr_nibs;
    logic [ADDR_W-1:0] addr_twists;
    logic [ADDR_W-1:0] addr_act;
    logic [ADDR_W-1:0] addr_out;
    logic [ADDR_W-1:0] addr_rht_signs;
    logic              cxl_mem_en;

    logic              nmc_busy;
    logic              nmc_done_pulse;
    logic              nmc_err_cfg_pulse;
    logic [31:0]       perf_nmc_cycles;
    logic [31:0]       perf_nmc_rd_lines;
    logic [31:0]       perf_nmc_wr_lines;
    logic [31:0]       perf_cxl_rd_lines;
    logic [31:0]       perf_cxl_wr_lines;

    /* verilator lint_off UNUSEDSIGNAL */
    logic done_sticky_unused;
    logic err_cfg_sticky_unused;
    /* verilator lint_on UNUSEDSIGNAL */

    logic                   nmc_req_valid;
    logic                   nmc_req_ready;
    logic                   nmc_req_we;
    logic [LINE_ADDR_W-1:0] nmc_req_line_addr;
    logic [511:0]           nmc_req_wdata;
    logic [63:0]            nmc_req_wstrb;
    logic                   nmc_rsp_valid;
    logic                   nmc_rsp_ready;
    logic [511:0]           nmc_rsp_rdata;

    logic                   hdm_req_valid;
    logic                   hdm_req_ready;
    logic                   hdm_req_we;
    logic [LINE_ADDR_W-1:0] hdm_req_line_addr;
    logic [511:0]           hdm_req_wdata;
    logic [63:0]            hdm_req_wstrb;
    logic                   hdm_rsp_valid;
    logic                   hdm_rsp_ready;
    logic [511:0]           hdm_rsp_rdata;

    cxl_io_csr #(
        .LINE_ADDR_W(LINE_ADDR_W),
        .ADDR_W     (ADDR_W)
    ) u_cxl_io_csr (
        .clk                 (clk),
        .rst_n               (rst_n),
        .s_axil_awaddr       (cxl_io_awaddr),
        .s_axil_awvalid      (cxl_io_awvalid),
        .s_axil_awready      (cxl_io_awready),
        .s_axil_wdata        (cxl_io_wdata),
        .s_axil_wstrb        (cxl_io_wstrb),
        .s_axil_wvalid       (cxl_io_wvalid),
        .s_axil_wready       (cxl_io_wready),
        .s_axil_bresp        (cxl_io_bresp),
        .s_axil_bvalid       (cxl_io_bvalid),
        .s_axil_bready       (cxl_io_bready),
        .s_axil_araddr       (cxl_io_araddr),
        .s_axil_arvalid      (cxl_io_arvalid),
        .s_axil_arready      (cxl_io_arready),
        .s_axil_rdata        (cxl_io_rdata),
        .s_axil_rresp        (cxl_io_rresp),
        .s_axil_rvalid       (cxl_io_rvalid),
        .s_axil_rready       (cxl_io_rready),
        .ext_start_pulse     (1'b0),
        .ext_clr_done_pulse  (1'b0),
        .ext_clr_perf_pulse  (1'b0),
        .start_pulse         (start_pulse),
        .perf_clr_pulse      (perf_clr_pulse),
        .cfg_rows            (cfg_rows),
        .cfg_chunks          (cfg_chunks),
        .cfg_k_bits          (cfg_k_bits),
        .cfg_rht_en          (cfg_rht_en),
        .cfg_bypass_act_sram (cfg_bypass_act_sram),
        .addr_nibs           (addr_nibs),
        .addr_twists         (addr_twists),
        .addr_act            (addr_act),
        .addr_out            (addr_out),
        .addr_rht_signs      (addr_rht_signs),
        .cxl_mem_en_out      (cxl_mem_en),
        .nmc_busy            (nmc_busy),
        .nmc_done_pulse      (nmc_done_pulse),
        .nmc_err_cfg_pulse   (nmc_err_cfg_pulse),
        .perf_nmc_cycles     (perf_nmc_cycles),
        .perf_nmc_rd_lines   (perf_nmc_rd_lines),
        .perf_nmc_wr_lines   (perf_nmc_wr_lines),
        .perf_cxl_rd_lines   (perf_cxl_rd_lines),
        .perf_cxl_wr_lines   (perf_cxl_wr_lines),
        .done_sticky_out     (done_sticky_unused),
        .err_cfg_sticky_out  (err_cfg_sticky_unused),
        .irq_out             (irq_out)
    );

    twindragon_htwist_engine #(
        .LINE_ADDR_W    (LINE_ADDR_W),
        .ADDR_W         (ADDR_W),
        .ACT_W          (ACT_W),
        .ACT_SRAM_ADDR_W(ACT_SRAM_ADDR_W)
    ) u_htwist_engine (
        .clk                   (clk),
        .rst_n                 (rst_n),
        .start_pulse           (start_pulse),
        .perf_clr_pulse        (perf_clr_pulse),
        .cfg_rows              (cfg_rows),
        .cfg_chunks            (cfg_chunks),
        .cfg_k_bits            (cfg_k_bits),
        .cfg_rht_en            (cfg_rht_en),
        .cfg_bypass_act_sram   (cfg_bypass_act_sram),
        .addr_nibs             (addr_nibs),
        .addr_twists           (addr_twists),
        .addr_act              (addr_act),
        .addr_out              (addr_out),
        .addr_rht_signs        (addr_rht_signs),
        .busy                  (nmc_busy),
        .done_pulse            (nmc_done_pulse),
        .err_invalid_cfg_pulse (nmc_err_cfg_pulse),
        .perf_nmc_cycles       (perf_nmc_cycles),
        .perf_nmc_rd_lines     (perf_nmc_rd_lines),
        .perf_nmc_wr_lines     (perf_nmc_wr_lines),
        .mem_req_valid         (nmc_req_valid),
        .mem_req_ready         (nmc_req_ready),
        .mem_req_we            (nmc_req_we),
        .mem_req_line_addr     (nmc_req_line_addr),
        .mem_req_wdata         (nmc_req_wdata),
        .mem_req_wstrb         (nmc_req_wstrb),
        .mem_rsp_valid         (nmc_rsp_valid),
        .mem_rsp_ready         (nmc_rsp_ready),
        .mem_rsp_rdata         (nmc_rsp_rdata)
    );

    cxl_hdm_arbiter #(
        .LINE_ADDR_W(LINE_ADDR_W),
        .ADDR_W     (ADDR_W)
    ) u_hdm_arbiter (
        .clk                (clk),
        .rst_n              (rst_n),
        .nmc_busy           (nmc_busy),
        .cxl_mem_en         (cxl_mem_en),
        .perf_clr_pulse     (perf_clr_pulse),
        .cxl_mem_req_valid  (cxl_mem_req_valid),
        .cxl_mem_req_ready  (cxl_mem_req_ready),
        .cxl_mem_req_opcode (cxl_mem_req_opcode),
        .cxl_mem_req_addr   (cxl_mem_req_addr),
        .cxl_mem_req_tag    (cxl_mem_req_tag),
        .cxl_mem_req_meta   (cxl_mem_req_meta),
        .cxl_mem_req_wdata  (cxl_mem_req_wdata),
        .cxl_mem_req_wstrb  (cxl_mem_req_wstrb),
        .cxl_mem_rsp_valid  (cxl_mem_rsp_valid),
        .cxl_mem_rsp_ready  (cxl_mem_rsp_ready),
        .cxl_mem_rsp_opcode (cxl_mem_rsp_opcode),
        .cxl_mem_rsp_tag    (cxl_mem_rsp_tag),
        .cxl_mem_rsp_meta   (cxl_mem_rsp_meta),
        .cxl_mem_rsp_rdata  (cxl_mem_rsp_rdata),
        .cxl_mem_rsp_poison (cxl_mem_rsp_poison),
        .nmc_req_valid      (nmc_req_valid),
        .nmc_req_ready      (nmc_req_ready),
        .nmc_req_we         (nmc_req_we),
        .nmc_req_line_addr  (nmc_req_line_addr),
        .nmc_req_wdata      (nmc_req_wdata),
        .nmc_req_wstrb      (nmc_req_wstrb),
        .nmc_rsp_valid      (nmc_rsp_valid),
        .nmc_rsp_ready      (nmc_rsp_ready),
        .nmc_rsp_rdata      (nmc_rsp_rdata),
        .hdm_req_valid      (hdm_req_valid),
        .hdm_req_ready      (hdm_req_ready),
        .hdm_req_we         (hdm_req_we),
        .hdm_req_line_addr  (hdm_req_line_addr),
        .hdm_req_wdata      (hdm_req_wdata),
        .hdm_req_wstrb      (hdm_req_wstrb),
        .hdm_rsp_valid      (hdm_rsp_valid),
        .hdm_rsp_ready      (hdm_rsp_ready),
        .hdm_rsp_rdata      (hdm_rsp_rdata),
        .perf_cxl_rd_lines  (perf_cxl_rd_lines),
        .perf_cxl_wr_lines  (perf_cxl_wr_lines)
    );

    cxl_hdm_ram #(
        .LINE_ADDR_W(LINE_ADDR_W)
    ) u_hdm_ram (
        .clk           (clk),
        .rst_n         (rst_n),
        .req_valid     (hdm_req_valid),
        .req_ready     (hdm_req_ready),
        .req_we        (hdm_req_we),
        .req_line_addr (hdm_req_line_addr),
        .req_wdata     (hdm_req_wdata),
        .req_wstrb     (hdm_req_wstrb),
        .rsp_valid     (hdm_rsp_valid),
        .rsp_ready     (hdm_rsp_ready),
        .rsp_rdata     (hdm_rsp_rdata)
    );

endmodule

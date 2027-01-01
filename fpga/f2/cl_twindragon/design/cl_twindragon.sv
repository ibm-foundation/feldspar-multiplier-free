// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// AWS EC2 F2 Custom Logic Top-Level: `cl_twindragon`
//
// Maps the 4-channel (128-PE, 0-DSP48) Twindragon v0.2 H-Twist Near-Memory
// Compute device (`twindragon_cxl_multichan_top`) onto the official AWS F2
// `xdma_shell` (AMD Virtex UltraScale+ VU47P HBM):
//   - AppPF BAR0 (OCL AXI4-Lite, 32-bit)  -> 2-stage SLR skid slice -> CXL.io
//   - AppPF BAR4 (DMA PCIS AXI4, 512-bit) -> 2-stage SLR skid slice ->
//       registered `axi4_to_cxl_mem_bridge` -> 4x URAM HDM (2 MiB, 64 URAM288)
//       * Broadcast write aperture: BAR4 + 0x1000_0000 (bit 28 -> bit 39 bcast)
//   - Pipelined registered reset tree (zero combinational LUTs on reset)
//   - MSI-X AppPF IRQ 0 & Virtual LEDs
// =============================================================================
`timescale 1ns/1ps

module cl_twindragon #(
    parameter int EN_DDR          = 0,
    /* verilator lint_off UNUSEDPARAM */
    parameter int EN_HBM          = 0,
    /* verilator lint_on UNUSEDPARAM */
    parameter int NUM_CHANNELS    = 4,
    parameter int LINE_ADDR_W     = 13, // 512 KiB/ch -> 2 MiB on-chip URAM HDM
    parameter int ACT_W           = 16, // Full signed A15 + RHT-64 headroom (0 DSPs)
    parameter int ACT_SRAM_ADDR_W = 8   // 16 KiB/ch BRAM36 activation scratchpad
) (
    /* verilator lint_off UNUSEDSIGNAL */
    `include "cl_ports.vh"
    /* verilator lint_on UNUSEDSIGNAL */
);

`include "cl_id_defines.vh"

    // -------------------------------------------------------------------------
    // Fully Registered Reset Pipeline & Proper AWS F2 FLR Handshake
    // (Eliminates combinational LUT2 on reset net & cross-SLR reset fanout)
    // -------------------------------------------------------------------------
    (* DONT_TOUCH = "TRUE" *) logic rst_main_n_q1;
    (* DONT_TOUCH = "TRUE" *) logic rst_main_n_q2;
    (* DONT_TOUCH = "TRUE" *) logic flr_assert_q1;
    (* DONT_TOUCH = "TRUE" *) logic flr_assert_q2;
    (* DONT_TOUCH = "TRUE" *) logic cl_rst_n_q;
    (* DONT_TOUCH = "TRUE" *) logic cl_rst_n_slice_q;
    (* DONT_TOUCH = "TRUE" *) logic cl_rst_n_bridge_q;
    (* DONT_TOUCH = "TRUE" *) logic cl_rst_n_mc_q;

    always_ff @(posedge clk_main_a0) begin
        rst_main_n_q1     <= rst_main_n;
        rst_main_n_q2     <= rst_main_n_q1;
        flr_assert_q1     <= sh_cl_flr_assert;
        flr_assert_q2     <= flr_assert_q1;
        cl_rst_n_q        <= rst_main_n_q2 && !flr_assert_q2;
        cl_rst_n_slice_q  <= cl_rst_n_q;
        cl_rst_n_bridge_q <= cl_rst_n_q;
        cl_rst_n_mc_q     <= cl_rst_n_q;
    end

    always_ff @(posedge clk_main_a0) begin
        if (!rst_main_n_q2) begin
            cl_sh_flr_done <= 1'b0;
        end else begin
            cl_sh_flr_done <= flr_assert_q2 && !cl_sh_flr_done;
        end
    end

    // -------------------------------------------------------------------------
    // PCIe Identification, Status & Virtual LEDs
    // -------------------------------------------------------------------------
    logic feld_irq;
    logic feld_irq_q;
    logic irq_pending_q;

    always_ff @(posedge clk_main_a0) begin
        if (!cl_rst_n_q) begin
            feld_irq_q    <= 1'b0;
            irq_pending_q <= 1'b0;
        end else begin
            feld_irq_q <= feld_irq;
            if (feld_irq && !feld_irq_q) begin
                irq_pending_q <= 1'b1;
            end else if (sh_cl_apppf_irq_ack[0]) begin
                irq_pending_q <= 1'b0;
            end
        end
    end

    always_comb begin
        cl_sh_id0           = `CL_SH_ID0;
        cl_sh_id1           = `CL_SH_ID1;
        cl_sh_status0       = 32'hF31D_3004;
        cl_sh_status1       = {16'(NUM_CHANNELS), 16'(ACT_W)};
        cl_sh_status2       = {16'(LINE_ADDR_W), 15'd0, feld_irq};
        cl_sh_status_vled   = {8'hF2, 5'd0, irq_pending_q, feld_irq, cl_rst_n_q};
        cl_sh_dma_wr_full   = 1'b0;
        cl_sh_dma_rd_full   = 1'b0;
        cl_sh_apppf_irq_req = {15'd0, irq_pending_q};
    end

    // -------------------------------------------------------------------------
    // 2-Stage SLR-Crossing AXI4 Register Slices on `sh_cl_dma_pcis` (BAR4)
    // -------------------------------------------------------------------------
    logic [15:0]  pcis_awid_s;
    logic [63:0]  pcis_awaddr_s;
    logic [7:0]   pcis_awlen_s;
    logic         pcis_awvalid_s, pcis_awready_s;

    logic [511:0] pcis_wdata_s;
    logic [63:0]  pcis_wstrb_s;
    logic         pcis_wlast_s;
    logic         pcis_wvalid_s, pcis_wready_s;

    logic [15:0]  pcis_bid_s;
    logic [1:0]   pcis_bresp_s;
    logic         pcis_bvalid_s, pcis_bready_s;

    logic [15:0]  pcis_arid_s;
    logic [63:0]  pcis_araddr_s;
    logic [7:0]   pcis_arlen_s;
    logic         pcis_arvalid_s, pcis_arready_s;

    logic [15:0]  pcis_rid_s;
    logic [511:0] pcis_rdata_s;
    logic [1:0]   pcis_rresp_s;
    logic         pcis_rlast_s;
    logic         pcis_rvalid_s, pcis_rready_s;

    axi_skid_reg #(.W(16 + 64 + 8), .STAGES(2)) u_pcis_aw_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (sh_cl_dma_pcis_awvalid),
        .s_ready (cl_sh_dma_pcis_awready),
        .s_data  ({sh_cl_dma_pcis_awid, sh_cl_dma_pcis_awaddr, sh_cl_dma_pcis_awlen}),
        .m_valid (pcis_awvalid_s),
        .m_ready (pcis_awready_s),
        .m_data  ({pcis_awid_s, pcis_awaddr_s, pcis_awlen_s})
    );

    axi_skid_reg #(.W(512 + 64 + 1), .STAGES(2)) u_pcis_w_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (sh_cl_dma_pcis_wvalid),
        .s_ready (cl_sh_dma_pcis_wready),
        .s_data  ({sh_cl_dma_pcis_wdata, sh_cl_dma_pcis_wstrb, sh_cl_dma_pcis_wlast}),
        .m_valid (pcis_wvalid_s),
        .m_ready (pcis_wready_s),
        .m_data  ({pcis_wdata_s, pcis_wstrb_s, pcis_wlast_s})
    );

    axi_skid_reg #(.W(16 + 2), .STAGES(2)) u_pcis_b_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (pcis_bvalid_s),
        .s_ready (pcis_bready_s),
        .s_data  ({pcis_bid_s, pcis_bresp_s}),
        .m_valid (cl_sh_dma_pcis_bvalid),
        .m_ready (sh_cl_dma_pcis_bready),
        .m_data  ({cl_sh_dma_pcis_bid, cl_sh_dma_pcis_bresp})
    );

    axi_skid_reg #(.W(16 + 64 + 8), .STAGES(2)) u_pcis_ar_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (sh_cl_dma_pcis_arvalid),
        .s_ready (cl_sh_dma_pcis_arready),
        .s_data  ({sh_cl_dma_pcis_arid, sh_cl_dma_pcis_araddr, sh_cl_dma_pcis_arlen}),
        .m_valid (pcis_arvalid_s),
        .m_ready (pcis_arready_s),
        .m_data  ({pcis_arid_s, pcis_araddr_s, pcis_arlen_s})
    );

    axi_skid_reg #(.W(16 + 512 + 2 + 1), .STAGES(2)) u_pcis_r_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (pcis_rvalid_s),
        .s_ready (pcis_rready_s),
        .s_data  ({pcis_rid_s, pcis_rdata_s, pcis_rresp_s, pcis_rlast_s}),
        .m_valid (cl_sh_dma_pcis_rvalid),
        .m_ready (sh_cl_dma_pcis_rready),
        .m_data  ({cl_sh_dma_pcis_rid, cl_sh_dma_pcis_rdata, cl_sh_dma_pcis_rresp, cl_sh_dma_pcis_rlast})
    );

    // -------------------------------------------------------------------------
    // 2-Stage SLR-Crossing AXI4-Lite Register Slices on `ocl_cl` (BAR0)
    // -------------------------------------------------------------------------
    logic [11:0] ocl_awaddr_s, ocl_araddr_s;
    logic        ocl_awvalid_s, ocl_awready_s;
    logic [31:0] ocl_wdata_s;
    logic [3:0]  ocl_wstrb_s;
    logic        ocl_wvalid_s, ocl_wready_s;
    logic [1:0]  ocl_bresp_s;
    logic        ocl_bvalid_s, ocl_bready_s;
    logic        ocl_arvalid_s, ocl_arready_s;
    logic [31:0] ocl_rdata_s;
    logic [1:0]  ocl_rresp_s;
    logic        ocl_rvalid_s, ocl_rready_s;

    axi_skid_reg #(.W(12), .STAGES(2)) u_ocl_aw_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (ocl_cl_awvalid),
        .s_ready (cl_ocl_awready),
        .s_data  (ocl_cl_awaddr[11:0]),
        .m_valid (ocl_awvalid_s),
        .m_ready (ocl_awready_s),
        .m_data  (ocl_awaddr_s)
    );

    axi_skid_reg #(.W(32 + 4), .STAGES(2)) u_ocl_w_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (ocl_cl_wvalid),
        .s_ready (cl_ocl_wready),
        .s_data  ({ocl_cl_wdata, ocl_cl_wstrb}),
        .m_valid (ocl_wvalid_s),
        .m_ready (ocl_wready_s),
        .m_data  ({ocl_wdata_s, ocl_wstrb_s})
    );

    axi_skid_reg #(.W(2), .STAGES(2)) u_ocl_b_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (ocl_bvalid_s),
        .s_ready (ocl_bready_s),
        .s_data  (ocl_bresp_s),
        .m_valid (cl_ocl_bvalid),
        .m_ready (ocl_cl_bready),
        .m_data  (cl_ocl_bresp)
    );

    axi_skid_reg #(.W(12), .STAGES(2)) u_ocl_ar_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (ocl_cl_arvalid),
        .s_ready (cl_ocl_arready),
        .s_data  (ocl_cl_araddr[11:0]),
        .m_valid (ocl_arvalid_s),
        .m_ready (ocl_arready_s),
        .m_data  (ocl_araddr_s)
    );

    axi_skid_reg #(.W(32 + 2), .STAGES(2)) u_ocl_r_slice (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_slice_q),
        .s_valid (ocl_rvalid_s),
        .s_ready (ocl_rready_s),
        .s_data  ({ocl_rdata_s, ocl_rresp_s}),
        .m_valid (cl_ocl_rvalid),
        .m_ready (ocl_cl_rready),
        .m_data  ({cl_ocl_rdata, cl_ocl_rresp})
    );

    // -------------------------------------------------------------------------
    // Bridge: AWS F2 512-bit AXI4 DMA PCIS -> 512-bit CXL.mem
    // -------------------------------------------------------------------------
    logic         cxl_mem_req_valid;
    logic         cxl_mem_req_ready;
    logic [3:0]   cxl_mem_req_opcode;
    logic [39:0]  cxl_mem_req_addr;
    logic [15:0]  cxl_mem_req_tag;
    logic [1:0]   cxl_mem_req_meta;
    logic [511:0] cxl_mem_req_wdata;
    logic [63:0]  cxl_mem_req_wstrb;

    logic         cxl_mem_rsp_valid;
    logic         cxl_mem_rsp_ready;
    logic [3:0]   cxl_mem_rsp_opcode;
    logic [15:0]  cxl_mem_rsp_tag;
    logic [1:0]   cxl_mem_rsp_meta;
    logic [511:0] cxl_mem_rsp_rdata;
    logic         cxl_mem_rsp_poison;

    axi4_to_cxl_mem_bridge #(
        .ADDR_W    (40),
        .ID_W      (16),
        .BCAST_BIT (28)
    ) u_pcis_bridge (
        .clk                (clk_main_a0),
        .rst_n              (cl_rst_n_bridge_q),
        .s_axi_awid         (pcis_awid_s),
        .s_axi_awaddr       (pcis_awaddr_s),
        .s_axi_awlen        (pcis_awlen_s),
        .s_axi_awvalid      (pcis_awvalid_s),
        .s_axi_awready      (pcis_awready_s),
        .s_axi_wdata        (pcis_wdata_s),
        .s_axi_wstrb        (pcis_wstrb_s),
        .s_axi_wlast        (pcis_wlast_s),
        .s_axi_wvalid       (pcis_wvalid_s),
        .s_axi_wready       (pcis_wready_s),
        .s_axi_bid          (pcis_bid_s),
        .s_axi_bresp        (pcis_bresp_s),
        .s_axi_bvalid       (pcis_bvalid_s),
        .s_axi_bready       (pcis_bready_s),
        .s_axi_arid         (pcis_arid_s),
        .s_axi_araddr       (pcis_araddr_s),
        .s_axi_arlen        (pcis_arlen_s),
        .s_axi_arvalid      (pcis_arvalid_s),
        .s_axi_arready      (pcis_arready_s),
        .s_axi_rid          (pcis_rid_s),
        .s_axi_rdata        (pcis_rdata_s),
        .s_axi_rresp        (pcis_rresp_s),
        .s_axi_rlast        (pcis_rlast_s),
        .s_axi_rvalid       (pcis_rvalid_s),
        .s_axi_rready       (pcis_rready_s),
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
        .cxl_mem_rsp_poison (cxl_mem_rsp_poison)
    );

    // -------------------------------------------------------------------------
    // 1-Stage Registered Pipeline Slices between PCIS Bridge and 4-Ch Crossbar
    // (Isolates bit-39 broadcast URAM arbiter & SLR crossings for 250+ MHz)
    // -------------------------------------------------------------------------
    logic         cxl_mem_req_valid_p;
    logic         cxl_mem_req_ready_p;
    logic [3:0]   cxl_mem_req_opcode_p;
    logic [39:0]  cxl_mem_req_addr_p;
    logic [15:0]  cxl_mem_req_tag_p;
    logic [1:0]   cxl_mem_req_meta_p;
    logic [511:0] cxl_mem_req_wdata_p;
    logic [63:0]  cxl_mem_req_wstrb_p;

    logic         cxl_mem_rsp_valid_p;
    logic         cxl_mem_rsp_ready_p;
    logic [3:0]   cxl_mem_rsp_opcode_p;
    logic [15:0]  cxl_mem_rsp_tag_p;
    logic [1:0]   cxl_mem_rsp_meta_p;
    logic [511:0] cxl_mem_rsp_rdata_p;
    logic         cxl_mem_rsp_poison_p;

    axi_skid_reg #(.W(4 + 40 + 16 + 2 + 512 + 64), .STAGES(1)) u_cxl_mem_req_pipe (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_bridge_q),
        .s_valid (cxl_mem_req_valid),
        .s_ready (cxl_mem_req_ready),
        .s_data  ({cxl_mem_req_opcode, cxl_mem_req_addr, cxl_mem_req_tag,
                   cxl_mem_req_meta, cxl_mem_req_wdata, cxl_mem_req_wstrb}),
        .m_valid (cxl_mem_req_valid_p),
        .m_ready (cxl_mem_req_ready_p),
        .m_data  ({cxl_mem_req_opcode_p, cxl_mem_req_addr_p, cxl_mem_req_tag_p,
                   cxl_mem_req_meta_p, cxl_mem_req_wdata_p, cxl_mem_req_wstrb_p})
    );

    axi_skid_reg #(.W(4 + 16 + 2 + 512 + 1), .STAGES(1)) u_cxl_mem_rsp_pipe (
        .clk     (clk_main_a0),
        .rst_n   (cl_rst_n_bridge_q),
        .s_valid (cxl_mem_rsp_valid_p),
        .s_ready (cxl_mem_rsp_ready_p),
        .s_data  ({cxl_mem_rsp_opcode_p, cxl_mem_rsp_tag_p, cxl_mem_rsp_meta_p,
                   cxl_mem_rsp_rdata_p, cxl_mem_rsp_poison_p}),
        .m_valid (cxl_mem_rsp_valid),
        .m_ready (cxl_mem_rsp_ready),
        .m_data  ({cxl_mem_rsp_opcode, cxl_mem_rsp_tag, cxl_mem_rsp_meta,
                   cxl_mem_rsp_rdata, cxl_mem_rsp_poison})
    );

    assign cl_sh_dma_pcis_ruser = 64'd0;

    // -------------------------------------------------------------------------
    // Core Twindragon v0.2 Multi-Channel (4ch / 128-PE / 0-DSP48) Engine
    // -------------------------------------------------------------------------
    twindragon_cxl_multichan_top #(
        .NUM_CHANNELS    (NUM_CHANNELS),
        .LINE_ADDR_W     (LINE_ADDR_W),
        .ADDR_W          (40),
        .ACT_W           (ACT_W),
        .ACT_SRAM_ADDR_W (ACT_SRAM_ADDR_W)
    ) u_twindragon_mc (
        .clk                (clk_main_a0),
        .rst_n              (cl_rst_n_mc_q),
        // AppPF BAR0 OCL AXI4-Lite -> CXL.io CSR + DVSEC
        .cxl_io_awaddr      (ocl_awaddr_s),
        .cxl_io_awvalid     (ocl_awvalid_s),
        .cxl_io_awready     (ocl_awready_s),
        .cxl_io_wdata       (ocl_wdata_s),
        .cxl_io_wstrb       (ocl_wstrb_s),
        .cxl_io_wvalid      (ocl_wvalid_s),
        .cxl_io_wready      (ocl_wready_s),
        .cxl_io_bresp       (ocl_bresp_s),
        .cxl_io_bvalid      (ocl_bvalid_s),
        .cxl_io_bready      (ocl_bready_s),
        .cxl_io_araddr      (ocl_araddr_s),
        .cxl_io_arvalid     (ocl_arvalid_s),
        .cxl_io_arready     (ocl_arready_s),
        .cxl_io_rdata       (ocl_rdata_s),
        .cxl_io_rresp       (ocl_rresp_s),
        .cxl_io_rvalid      (ocl_rvalid_s),
        .cxl_io_rready      (ocl_rready_s),
        // AppPF BAR4 XDMA PCIS -> Pipelined CXL.mem Crossbar
        .cxl_mem_req_valid  (cxl_mem_req_valid_p),
        .cxl_mem_req_ready  (cxl_mem_req_ready_p),
        .cxl_mem_req_opcode (cxl_mem_req_opcode_p),
        .cxl_mem_req_addr   (cxl_mem_req_addr_p),
        .cxl_mem_req_tag    (cxl_mem_req_tag_p),
        .cxl_mem_req_meta   (cxl_mem_req_meta_p),
        .cxl_mem_req_wdata  (cxl_mem_req_wdata_p),
        .cxl_mem_req_wstrb  (cxl_mem_req_wstrb_p),
        .cxl_mem_rsp_valid  (cxl_mem_rsp_valid_p),
        .cxl_mem_rsp_ready  (cxl_mem_rsp_ready_p),
        .cxl_mem_rsp_opcode (cxl_mem_rsp_opcode_p),
        .cxl_mem_rsp_tag    (cxl_mem_rsp_tag_p),
        .cxl_mem_rsp_meta   (cxl_mem_rsp_meta_p),
        .cxl_mem_rsp_rdata  (cxl_mem_rsp_rdata_p),
        .cxl_mem_rsp_poison (cxl_mem_rsp_poison_p),
        .irq_out            (feld_irq)
    );

    // -------------------------------------------------------------------------
    // Mandatory AWS F2 Shell DDR Tie-off (`DDR_PRESENT = 0` -> 0 FPGA LUTs)
    // -------------------------------------------------------------------------
    /* verilator lint_off PINCONNECTEMPTY */
    sh_ddr #(
        .DDR_PRESENT (EN_DDR)
    ) SH_DDR (
        .clk                   (clk_main_a0),
        .rst_n                 (cl_rst_n_q),
        .stat_clk              (clk_main_a0),
        .stat_rst_n            (cl_rst_n_q),
        .CLK_DIMM_DP           (CLK_DIMM_DP),
        .CLK_DIMM_DN           (CLK_DIMM_DN),
        .M_ACT_N               (M_ACT_N),
        .M_MA                  (M_MA),
        .M_BA                  (M_BA),
        .M_BG                  (M_BG),
        .M_CKE                 (M_CKE),
        .M_ODT                 (M_ODT),
        .M_CS_N                (M_CS_N),
        .M_CLK_DN              (M_CLK_DN),
        .M_CLK_DP              (M_CLK_DP),
        .M_PAR                 (M_PAR),
        .M_DQ                  (M_DQ),
        .M_ECC                 (M_ECC),
        .M_DQS_DP              (M_DQS_DP),
        .M_DQS_DN              (M_DQS_DN),
        .cl_RST_DIMM_N         (RST_DIMM_N),
        .cl_sh_ddr_axi_awid    (16'd0),
        .cl_sh_ddr_axi_awaddr  (64'd0),
        .cl_sh_ddr_axi_awlen   (8'd0),
        .cl_sh_ddr_axi_awsize  (3'd0),
        .cl_sh_ddr_axi_awvalid (1'b0),
        .cl_sh_ddr_axi_awburst (2'd0),
        .cl_sh_ddr_axi_awuser  (1'b0),
        .cl_sh_ddr_axi_awready (),
        .cl_sh_ddr_axi_wdata   (512'd0),
        .cl_sh_ddr_axi_wstrb   (64'd0),
        .cl_sh_ddr_axi_wlast   (1'b0),
        .cl_sh_ddr_axi_wvalid  (1'b0),
        .cl_sh_ddr_axi_wready  (),
        .cl_sh_ddr_axi_bid     (),
        .cl_sh_ddr_axi_bresp   (),
        .cl_sh_ddr_axi_bvalid  (),
        .cl_sh_ddr_axi_bready  (1'b0),
        .cl_sh_ddr_axi_arid    (16'd0),
        .cl_sh_ddr_axi_araddr  (64'd0),
        .cl_sh_ddr_axi_arlen   (8'd0),
        .cl_sh_ddr_axi_arsize  (3'd0),
        .cl_sh_ddr_axi_arvalid (1'b0),
        .cl_sh_ddr_axi_arburst (2'd0),
        .cl_sh_ddr_axi_aruser  (1'b0),
        .cl_sh_ddr_axi_arready (),
        .cl_sh_ddr_axi_rid     (),
        .cl_sh_ddr_axi_rdata   (),
        .cl_sh_ddr_axi_rresp   (),
        .cl_sh_ddr_axi_rlast   (),
        .cl_sh_ddr_axi_rvalid  (),
        .cl_sh_ddr_axi_rready  (1'b0),
        .sh_ddr_stat_bus_addr  (8'd0),
        .sh_ddr_stat_bus_wdata (32'd0),
        .sh_ddr_stat_bus_wr    (1'b0),
        .sh_ddr_stat_bus_rd    (1'b0),
        .sh_ddr_stat_bus_ack   (),
        .sh_ddr_stat_bus_rdata (),
        .ddr_sh_stat_int       (),
        .sh_cl_ddr_is_ready    ()
    );
    /* verilator lint_on PINCONNECTEMPTY */

    // -------------------------------------------------------------------------
    // Unused Shell Interface Tie-Offs (PCIM, SDA, DDR Stats, HBM APB, JTAG, PCIe)
    // -------------------------------------------------------------------------
    always_comb begin
        cl_sh_pcim_awid      = '0;
        cl_sh_pcim_awaddr    = '0;
        cl_sh_pcim_awlen     = '0;
        cl_sh_pcim_awsize    = '0;
        cl_sh_pcim_awburst   = '0;
        cl_sh_pcim_awcache   = '0;
        cl_sh_pcim_awlock    = '0;
        cl_sh_pcim_awprot    = '0;
        cl_sh_pcim_awqos     = '0;
        cl_sh_pcim_awuser    = '0;
        cl_sh_pcim_awvalid   = '0;
        cl_sh_pcim_wid       = '0;
        cl_sh_pcim_wdata     = '0;
        cl_sh_pcim_wstrb     = '0;
        cl_sh_pcim_wlast     = '0;
        cl_sh_pcim_wuser     = '0;
        cl_sh_pcim_wvalid    = '0;
        cl_sh_pcim_bready    = '0;
        cl_sh_pcim_arid      = '0;
        cl_sh_pcim_araddr    = '0;
        cl_sh_pcim_arlen     = '0;
        cl_sh_pcim_arsize    = '0;
        cl_sh_pcim_arburst   = '0;
        cl_sh_pcim_arcache   = '0;
        cl_sh_pcim_arlock    = '0;
        cl_sh_pcim_arprot    = '0;
        cl_sh_pcim_arqos     = '0;
        cl_sh_pcim_aruser    = '0;
        cl_sh_pcim_arvalid   = '0;
        cl_sh_pcim_rready    = '0;

        cl_sda_awready       = 1'b0;
        cl_sda_wready        = 1'b0;
        cl_sda_bresp         = 2'b00;
        cl_sda_bvalid        = 1'b0;
        cl_sda_arready       = 1'b0;
        cl_sda_rdata         = 32'd0;
        cl_sda_rresp         = 2'b00;
        cl_sda_rvalid        = 1'b0;

        cl_sh_ddr_stat_ack   = 1'b1; // Tie high when DDR_PRESENT=0 per cl_ports.vh
        cl_sh_ddr_stat_rdata = 32'd0;
        cl_sh_ddr_stat_int   = 8'd0;

        tdo                  = 1'b0;

        hbm_apb_paddr_1      = '0;
        hbm_apb_pprot_1      = '0;
        hbm_apb_psel_1       = '0;
        hbm_apb_penable_1    = '0;
        hbm_apb_pwrite_1     = '0;
        hbm_apb_pwdata_1     = '0;
        hbm_apb_pstrb_1      = '0;
        hbm_apb_pready_1     = '0;
        hbm_apb_prdata_1     = '0;
        hbm_apb_pslverr_1    = '0;

        hbm_apb_paddr_0      = '0;
        hbm_apb_pprot_0      = '0;
        hbm_apb_psel_0       = '0;
        hbm_apb_penable_0    = '0;
        hbm_apb_pwrite_0     = '0;
        hbm_apb_pwdata_0     = '0;
        hbm_apb_pstrb_0      = '0;
        hbm_apb_pready_0     = '0;
        hbm_apb_prdata_0     = '0;
        hbm_apb_pslverr_0    = '0;

        PCIE_EP_TXP          = '0;
        PCIE_EP_TXN          = '0;
        PCIE_RP_PERSTN       = '0;
        PCIE_RP_TXP          = '0;
        PCIE_RP_TXN          = '0;
    end

endmodule

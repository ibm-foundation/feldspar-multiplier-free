// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// CXL.mem (512-bit / 64-byte Cacheline) <-> Local HDM Arbiter
//
// Arbitrates local HDM access between Host CXL.mem and the internal Twindragon
// NMC engine, honoring CXL 3.0 DVSEC Mem_Enable and device-bias backpressure.
// =============================================================================
`timescale 1ns/1ps
`include "twindragon_cxl_defs.svh"

module cxl_hdm_arbiter #(
    parameter int LINE_ADDR_W = 12,
    parameter int ADDR_W      = 40
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    nmc_busy,
    input  logic                    cxl_mem_en,
    input  logic                    perf_clr_pulse,

    // Host CXL.mem Request Channel (64B cacheline granularity)
    input  logic                    cxl_mem_req_valid,
    output logic                    cxl_mem_req_ready,
    input  logic [3:0]              cxl_mem_req_opcode,
    input  logic [ADDR_W-1:0]       cxl_mem_req_addr,
    input  logic [15:0]             cxl_mem_req_tag,
    input  logic [1:0]              cxl_mem_req_meta,
    input  logic [511:0]            cxl_mem_req_wdata,
    input  logic [63:0]             cxl_mem_req_wstrb,

    // Host CXL.mem Response Channel (DRS / NDR / ERR)
    output logic                    cxl_mem_rsp_valid,
    input  logic                    cxl_mem_rsp_ready,
    output logic [3:0]              cxl_mem_rsp_opcode,
    output logic [15:0]             cxl_mem_rsp_tag,
    output logic [1:0]              cxl_mem_rsp_meta,
    output logic [511:0]            cxl_mem_rsp_rdata,
    output logic                    cxl_mem_rsp_poison,

    // Internal NMC Engine Port
    input  logic                    nmc_req_valid,
    output logic                    nmc_req_ready,
    input  logic                    nmc_req_we,
    input  logic [LINE_ADDR_W-1:0]  nmc_req_line_addr,
    input  logic [511:0]            nmc_req_wdata,
    input  logic [63:0]             nmc_req_wstrb,
    output logic                    nmc_rsp_valid,
    input  logic                    nmc_rsp_ready,
    output logic [511:0]            nmc_rsp_rdata,

    // Downstream Local HDM Backend Port
    output logic                    hdm_req_valid,
    input  logic                    hdm_req_ready,
    output logic                    hdm_req_we,
    output logic [LINE_ADDR_W-1:0]  hdm_req_line_addr,
    output logic [511:0]            hdm_req_wdata,
    output logic [63:0]             hdm_req_wstrb,
    input  logic                    hdm_rsp_valid,
    output logic                    hdm_rsp_ready,
    input  logic [511:0]            hdm_rsp_rdata,

    // CXL.mem host traffic counters
    output logic [31:0]             perf_cxl_rd_lines,
    output logic [31:0]             perf_cxl_wr_lines
);

    logic        inflight_valid;
    logic        inflight_is_nmc;
    logic        inflight_is_wr;
    logic        inflight_is_err;
    logic [15:0] inflight_tag;
    logic [1:0]  inflight_meta;

    // Registered HDM request output stage (breaks engine/crossbar -> URAM288 cascade path)
    logic                   hdm_req_valid_q;
    logic                   hdm_req_we_q;
    logic [LINE_ADDR_W-1:0] hdm_req_line_addr_q;
    (* shreg_extract = "no" *) logic [511:0] hdm_req_wdata_q;
    (* shreg_extract = "no" *) logic [63:0]  hdm_req_wstrb_q;

    // Cacheline-aligned byte offset [5:0] is checked for alignment (must be 0)
    logic        cxl_addr_unaligned;
    logic        cxl_addr_oob;
    logic        cxl_op_is_rd;
    logic        cxl_op_is_wr;
    logic        cxl_op_is_wr_ptl;
    logic        cxl_req_bad;

    assign cxl_addr_unaligned = (cxl_mem_req_addr[5:0] != 6'd0);
    assign cxl_addr_oob       = (|cxl_mem_req_addr[ADDR_W-1 : LINE_ADDR_W+6]);
    assign cxl_op_is_rd       = (cxl_mem_req_opcode == CXL_REQ_MEM_RD);
    assign cxl_op_is_wr       = (cxl_mem_req_opcode == CXL_REQ_MEM_WR);
    assign cxl_op_is_wr_ptl   = (cxl_mem_req_opcode == CXL_REQ_MEM_WR_PTL);
    assign cxl_req_bad        = !cxl_mem_en || cxl_addr_oob || cxl_addr_unaligned ||
                                !(cxl_op_is_rd || cxl_op_is_wr || cxl_op_is_wr_ptl);

    logic nmc_can_accept;
    logic cxl_can_accept;
    logic grant_nmc;
    logic grant_cxl;

    // Pure FF ready signals (nmc_busy is always 1 whenever NMC engine issues requests,
    // eliminating the engine cache-hit combinational path out of cxl_mem_req_ready)
    assign nmc_can_accept = !inflight_valid;
    assign cxl_can_accept = !inflight_valid && !nmc_busy;

    assign nmc_req_ready     = nmc_can_accept;
    assign cxl_mem_req_ready = cxl_can_accept;

    assign grant_nmc = nmc_can_accept && nmc_req_valid;
    assign grant_cxl = cxl_can_accept && !nmc_req_valid && cxl_mem_req_valid;

    // Pure flip-flop outputs directly feeding local URAM288 HDM backend
    assign hdm_req_valid     = hdm_req_valid_q;
    assign hdm_req_we        = hdm_req_we_q;
    assign hdm_req_line_addr = hdm_req_line_addr_q;
    assign hdm_req_wdata     = hdm_req_wdata_q;
    assign hdm_req_wstrb     = hdm_req_wstrb_q;

    assign nmc_rsp_valid      = inflight_valid && inflight_is_nmc && hdm_rsp_valid;
    assign nmc_rsp_rdata      = hdm_rsp_rdata;

    assign cxl_mem_rsp_valid  = inflight_valid && !inflight_is_nmc &&
                                (inflight_is_err ? 1'b1 : hdm_rsp_valid);
    assign cxl_mem_rsp_opcode = inflight_is_err ? CXL_RSP_ERR :
                                (inflight_is_wr ? CXL_RSP_NDR : CXL_RSP_DRS);
    assign cxl_mem_rsp_tag    = inflight_tag;
    assign cxl_mem_rsp_meta   = inflight_meta;
    assign cxl_mem_rsp_rdata  = (inflight_is_err || inflight_is_wr) ? 512'd0 : hdm_rsp_rdata;
    assign cxl_mem_rsp_poison = inflight_is_err;

    assign hdm_rsp_ready      = inflight_valid && !inflight_is_err &&
                                (inflight_is_nmc ? nmc_rsp_ready : cxl_mem_rsp_ready);

    logic rsp_complete;
    assign rsp_complete = inflight_valid && (
        inflight_is_nmc ? (nmc_rsp_valid && nmc_rsp_ready)
                        : (cxl_mem_rsp_valid && cxl_mem_rsp_ready)
    );

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            inflight_valid      <= 1'b0;
            inflight_is_nmc     <= 1'b0;
            inflight_is_wr      <= 1'b0;
            inflight_is_err     <= 1'b0;
            inflight_tag        <= 16'd0;
            inflight_meta       <= 2'd0;
            hdm_req_valid_q     <= 1'b0;
            hdm_req_we_q        <= 1'b0;
            hdm_req_line_addr_q <= {LINE_ADDR_W{1'b0}};
            perf_cxl_rd_lines   <= 32'd0;
            perf_cxl_wr_lines   <= 32'd0;
        end else begin
            if (perf_clr_pulse) begin
                perf_cxl_rd_lines <= 32'd0;
                perf_cxl_wr_lines <= 32'd0;
            end else if (grant_cxl && !cxl_req_bad) begin
                if (cxl_op_is_rd) begin
                    perf_cxl_rd_lines <= perf_cxl_rd_lines + 32'd1;
                end else begin
                    perf_cxl_wr_lines <= perf_cxl_wr_lines + 32'd1;
                end
            end

            if (hdm_req_valid_q && hdm_req_ready) begin
                hdm_req_valid_q <= 1'b0;
            end

            if (rsp_complete) begin
                inflight_valid <= 1'b0;
            end else if (grant_nmc) begin
                inflight_valid      <= 1'b1;
                inflight_is_nmc     <= 1'b1;
                inflight_is_wr      <= nmc_req_we;
                inflight_is_err     <= 1'b0;
                inflight_tag        <= 16'd0;
                inflight_meta       <= 2'd0;
                hdm_req_valid_q     <= 1'b1;
                hdm_req_we_q        <= nmc_req_we;
                hdm_req_line_addr_q <= nmc_req_line_addr;
            end else if (grant_cxl) begin
                inflight_valid  <= 1'b1;
                inflight_is_nmc <= 1'b0;
                inflight_is_wr  <= cxl_op_is_wr || cxl_op_is_wr_ptl;
                inflight_is_err <= cxl_req_bad;
                inflight_tag    <= cxl_mem_req_tag;
                inflight_meta   <= cxl_mem_req_meta;
                if (!cxl_req_bad) begin
                    hdm_req_valid_q     <= 1'b1;
                    hdm_req_we_q        <= cxl_op_is_wr || cxl_op_is_wr_ptl;
                    hdm_req_line_addr_q <= cxl_mem_req_addr[LINE_ADDR_W+5 : 6];
                end
            end
        end
    end

    // Wide 512-bit write payload registers without async reset fanout
    always_ff @(posedge clk) begin
        if (grant_nmc) begin
            hdm_req_wdata_q <= nmc_req_wdata;
            hdm_req_wstrb_q <= nmc_req_wstrb;
        end else if (grant_cxl && !cxl_req_bad) begin
            hdm_req_wdata_q <= cxl_mem_req_wdata;
            hdm_req_wstrb_q <= cxl_op_is_wr ? {64{1'b1}} : cxl_mem_req_wstrb;
        end
    end

endmodule

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Synthesizable Local Host-Managed Device Memory (HDM) Model
//
// 512-bit (64-byte CXL cacheline) synchronous single-port RAM with byte-level
// write enables (64-bit wstrb) and clean valid/ready request & response ports.
//
// - In FPGA synthesis: infers UltraRAM / Block RAM for on-chip PoC sizing
//   (e.g., 256 KiB = 4096 cachelines).
// - For full board bring-up (Agilex 7 / Versal / VU47P): replace this module
//   with a thin AXI4-512 adapter to the board's DDR5 or HBM2 memory controller.
// =============================================================================
`timescale 1ns/1ps
module cxl_hdm_ram #(
    parameter int LINE_ADDR_W = 12 // 2^12 = 4096 cachelines = 256 KiB default
) (
    input  logic                    clk,
    input  logic                    rst_n,

    input  logic                    req_valid,
    output logic                    req_ready,
    input  logic                    req_we,
    input  logic [LINE_ADDR_W-1:0]  req_line_addr,
    input  logic [511:0]            req_wdata,
    input  logic [63:0]             req_wstrb,

    output logic                    rsp_valid,
    input  logic                    rsp_ready,
    output logic [511:0]            rsp_rdata
);

    localparam int NUM_LINES = (1 << LINE_ADDR_W);

    // 64-byte cacheline memory array
    (* ram_style = "ultra" *)
    logic [511:0] mem [0:NUM_LINES-1];

    logic         rsp_valid_q;
    logic [511:0] rsp_rdata_q;
    integer       b;

    // Ready whenever output buffer is empty or being drained this cycle
    assign req_ready = !rsp_valid_q || rsp_ready;
    assign rsp_valid = rsp_valid_q;
    assign rsp_rdata = rsp_rdata_q;

    // Pure synchronous URAM/BRAM access block (no async reset on RAM or rdata
    // so Vivado cleanly infers URAM288 / RAMB36E2 without falling back to FFs)
    always_ff @(posedge clk) begin
        if (req_valid && req_ready) begin
            if (req_we) begin
                for (b = 0; b < 64; b = b + 1) begin
                    if (req_wstrb[b]) begin
                        mem[req_line_addr][b*8 +: 8] <= req_wdata[b*8 +: 8];
                    end
                end
            end else begin
                rsp_rdata_q <= mem[req_line_addr];
            end
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            rsp_valid_q <= 1'b0;
        end else begin
            if (req_valid && req_ready) begin
                rsp_valid_q <= 1'b1;
            end else if (rsp_valid_q && rsp_ready) begin
                rsp_valid_q <= 1'b0;
            end
        end
    end

endmodule

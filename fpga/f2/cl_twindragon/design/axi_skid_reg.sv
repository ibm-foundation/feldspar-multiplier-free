// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Full-Bandwidth Registered AXI Valid/Ready Skid Buffer (`axi_skid_reg`)
//
// Breaks BOTH forward (valid/payload) and backward (ready) combinational paths
// across AWS F2 SLR2 (static shell) <-> SLR1 (Custom Logic) boundaries with
// zero throughput loss (1 beat/cycle sustained) and 0 DSP48 usage.
// =============================================================================
`timescale 1ns/1ps

/* verilator lint_off DECLFILENAME */
module axi_skid_stage #(
    parameter int W = 32
) (
    input  logic         clk,
    input  logic         rst_n,

    input  logic         s_valid,
    output logic         s_ready,
    input  logic [W-1:0] s_data,

    output logic         m_valid,
    input  logic         m_ready,
    output logic [W-1:0] m_data
);

    logic         out_valid_q;
    logic         skid_valid_q;
    (* shreg_extract = "no" *) logic [W-1:0] out_data_q;
    (* shreg_extract = "no" *) logic [W-1:0] skid_data_q;

    // Pure flip-flop outputs on both upstream (s_ready) and downstream (m_valid/m_data)
    assign s_ready = !skid_valid_q;
    assign m_valid = out_valid_q;
    assign m_data  = out_data_q;

    wire take_in  = s_valid && !skid_valid_q;
    wire take_out = out_valid_q && m_ready;

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            out_valid_q  <= 1'b0;
            skid_valid_q <= 1'b0;
        end else begin
            if (!out_valid_q) begin
                if (take_in) begin
                    out_valid_q <= 1'b1;
                end
            end else if (take_out) begin
                if (skid_valid_q) begin
                    skid_valid_q <= 1'b0;
                    out_valid_q  <= 1'b1;
                end else if (take_in) begin
                    out_valid_q  <= 1'b1;
                end else begin
                    out_valid_q  <= 1'b0;
                end
            end else begin
                if (take_in) begin
                    skid_valid_q <= 1'b1;
                end
            end
        end
    end

    // No reset on wide payload registers to avoid unnecessary reset fanout
    always_ff @(posedge clk) begin
        if (!out_valid_q) begin
            if (take_in) begin
                out_data_q <= s_data;
            end
        end else if (take_out) begin
            if (skid_valid_q) begin
                out_data_q <= skid_data_q;
            end else if (take_in) begin
                out_data_q <= s_data;
            end
        end else begin
            if (take_in) begin
                skid_data_q <= s_data;
            end
        end
    end

endmodule
/* verilator lint_on DECLFILENAME */

module axi_skid_reg #(
    parameter int W      = 32,
    parameter int STAGES = 2
) (
    input  logic         clk,
    input  logic         rst_n,

    input  logic         s_valid,
    output logic         s_ready,
    input  logic [W-1:0] s_data,

    output logic         m_valid,
    input  logic         m_ready,
    output logic [W-1:0] m_data
);

    logic [STAGES:0] v_bus;
    logic [STAGES:0] r_bus;
    logic [W-1:0]    d_bus [0:STAGES];

    assign v_bus[0] = s_valid;
    assign s_ready  = r_bus[0];
    assign d_bus[0] = s_data;

    assign m_valid       = v_bus[STAGES];
    assign r_bus[STAGES] = m_ready;
    assign m_data        = d_bus[STAGES];

    genvar g;
    generate
        for (g = 0; g < STAGES; g = g + 1) begin : gen_stage
            axi_skid_stage #(
                .W (W)
            ) u_stg (
                .clk     (clk),
                .rst_n   (rst_n),
                .s_valid (v_bus[g]),
                .s_ready (r_bus[g]),
                .s_data  (d_bus[g]),
                .m_valid (v_bus[g+1]),
                .m_ready (r_bus[g+1]),
                .m_data  (d_bus[g+1])
            );
        end
    endgenerate

endmodule

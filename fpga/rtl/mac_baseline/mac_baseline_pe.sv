// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Iso-Throughput INT4 x INT{8,16} MAC Baseline Processing Element (`mac_baseline_pe`)
//
// Processes 4 signed INT4 weights x 4 signed INT{ACT_W} activations per cycle
// into an exact 64-bit signed accumulator — matching the exact 4 weights/cycle
// throughput and 64-bit exact accumulation of `twindragon_htwist_pe`.
//
// Cleanly 3-stage pipelined (input reg -> product reg -> adder/acc) so Vivado
// infers optimal DSP48E2 blocks (USE_DSP_EN=1) or LUT/CARRY8 multipliers
// (USE_DSP_EN=0) at 250+ MHz without artificial timing handicaps.
// =============================================================================
`timescale 1ns/1ps

module mac_baseline_pe #(
    parameter int ACT_W      = 16,
    parameter int WGT_W      = 4,
    parameter int USE_DSP_EN = 1
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     acc_clr,
    input  logic                     acc_en,
    input  logic signed [ACT_W-1:0]  x0,
    input  logic signed [ACT_W-1:0]  x1,
    input  logic signed [ACT_W-1:0]  x2,
    input  logic signed [ACT_W-1:0]  x3,
    input  logic signed [WGT_W-1:0]  w0,
    input  logic signed [WGT_W-1:0]  w1,
    input  logic signed [WGT_W-1:0]  w2,
    input  logic signed [WGT_W-1:0]  w3,
    output logic signed [63:0]       acc_out
);

    localparam int PROD_W = ACT_W + WGT_W;
    localparam int SUM_W  = PROD_W + 2;

    // Stage 0: registered operands (enables DSP48E2 A/B input pipeline regs)
    logic signed [ACT_W-1:0] x0_q, x1_q, x2_q, x3_q;
    logic signed [WGT_W-1:0] w0_q, w1_q, w2_q, w3_q;
    logic                    vld1_q;

    // Stage 1: 4 parallel signed multipliers
    logic signed [PROD_W-1:0] p0_q, p1_q, p2_q, p3_q;
    logic                     vld2_q;

    generate
        if (USE_DSP_EN) begin : gen_dsp_mul
            (* use_dsp = "yes" *) logic signed [PROD_W-1:0] p0_r, p1_r, p2_r, p3_r;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    p0_r <= '0; p1_r <= '0; p2_r <= '0; p3_r <= '0;
                end else if (acc_clr) begin
                    p0_r <= '0; p1_r <= '0; p2_r <= '0; p3_r <= '0;
                end else if (vld1_q) begin
                    p0_r <= x0_q * w0_q;
                    p1_r <= x1_q * w1_q;
                    p2_r <= x2_q * w2_q;
                    p3_r <= x3_q * w3_q;
                end
            end
            assign p0_q = p0_r;
            assign p1_q = p1_r;
            assign p2_q = p2_r;
            assign p3_q = p3_r;
        end else begin : gen_lut_mul
            (* use_dsp = "no" *) logic signed [PROD_W-1:0] p0_r, p1_r, p2_r, p3_r;
            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    p0_r <= '0; p1_r <= '0; p2_r <= '0; p3_r <= '0;
                end else if (acc_clr) begin
                    p0_r <= '0; p1_r <= '0; p2_r <= '0; p3_r <= '0;
                end else if (vld1_q) begin
                    p0_r <= x0_q * w0_q;
                    p1_r <= x1_q * w1_q;
                    p2_r <= x2_q * w2_q;
                    p3_r <= x3_q * w3_q;
                end
            end
            assign p0_q = p0_r;
            assign p1_q = p1_r;
            assign p2_q = p2_r;
            assign p3_q = p3_r;
        end
    endgenerate

    // Stage 2: 4-input reduction -> exact 64-bit accumulator
    logic signed [SUM_W-1:0] delta_q;
    logic                    vld3_q;
    logic signed [SUM_W-1:0] s01_c, s23_c, delta_c;
    logic signed [63:0]      delta_ext_q;

    always_comb begin
        s01_c       = $signed({{2{p0_q[PROD_W-1]}}, p0_q}) + $signed({{2{p1_q[PROD_W-1]}}, p1_q});
        s23_c       = $signed({{2{p2_q[PROD_W-1]}}, p2_q}) + $signed({{2{p3_q[PROD_W-1]}}, p3_q});
        delta_c     = s01_c + s23_c;
        delta_ext_q = $signed({{(64-SUM_W){delta_q[SUM_W-1]}}, delta_q});
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            x0_q    <= '0; x1_q <= '0; x2_q <= '0; x3_q <= '0;
            w0_q    <= '0; w1_q <= '0; w2_q <= '0; w3_q <= '0;
            vld1_q  <= 1'b0;
            vld2_q  <= 1'b0;
            delta_q <= '0;
            vld3_q  <= 1'b0;
            acc_out <= 64'sd0;
        end else if (acc_clr) begin
            vld1_q  <= 1'b0;
            vld2_q  <= 1'b0;
            vld3_q  <= 1'b0;
            acc_out <= 64'sd0;
        end else begin
            vld1_q <= acc_en;
            if (acc_en) begin
                x0_q <= x0; x1_q <= x1; x2_q <= x2; x3_q <= x3;
                w0_q <= w0; w1_q <= w1; w2_q <= w2; w3_q <= w3;
            end
            vld2_q <= vld1_q;
            vld3_q <= vld2_q;
            if (vld2_q) begin
                delta_q <= delta_c;
            end
            if (vld3_q) begin
                acc_out <= acc_out + delta_ext_q;
            end
        end
    end

endmodule

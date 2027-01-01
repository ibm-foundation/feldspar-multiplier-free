// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// 4-Channel (128-PE, 512 Weights/cycle) Pipelined H-Twist Compute Core
//
// Exact structural twin of `mac_baseline_4ch_core` for apples-to-apples
// Vivado 2025.2 XCVU47P post-route area, DSP48E2, Fmax, and power comparison.
// =============================================================================
`timescale 1ns/1ps

module twindragon_htwist_4ch_core #(
    parameter int NUM_CHANNELS = 4,
    parameter int LANES_PER_CH = 32,
    parameter int ACT_W        = 16
) (
    input  logic                                         clk,
    input  logic                                         rst_n,
    input  logic                                         acc_clr,
    input  logic                                         acc_en,
    input  logic [2:0]                                   k_bits,
    input  logic                                         wgt_wr_en,
    input  logic [$clog2(NUM_CHANNELS*LANES_PER_CH)-1:0] wgt_wr_lane,
    input  logic [16:0]                                  wgt_wr_data, // {twist, nib3, nib2, nib1, nib0}
    input  logic [NUM_CHANNELS*4*ACT_W-1:0]              act_in,
    input  logic [$clog2(NUM_CHANNELS*LANES_PER_CH)-1:0] rd_lane_sel,
    output logic signed [63:0]                           rd_acc_out
);

    localparam int TOT_LANES = NUM_CHANNELS * LANES_PER_CH;
    localparam int T16_W     = ACT_W + 3;

    logic [16:0]                     lane_wgt_q [0:TOT_LANES-1];
    logic signed [63:0]              lane_acc   [0:TOT_LANES-1];
    logic [NUM_CHANNELS*4*ACT_W-1:0] act_in_q;
    logic [2:0]                      k_bits_q;

    always_ff @(posedge clk) begin
        act_in_q <= act_in;
        k_bits_q <= k_bits;
        if (wgt_wr_en) begin
            lane_wgt_q[wgt_wr_lane] <= wgt_wr_data;
        end
    end

    genvar ch, l;
    generate
        for (ch = 0; ch < NUM_CHANNELS; ch = ch + 1) begin : gen_ch
            logic signed [ACT_W-1:0] cx0, cx1, cx2, cx3;
            logic [16*T16_W-1:0]     t16_flat;
            (* KEEP = "TRUE", shreg_extract = "no" *) logic [16*T16_W-1:0] t16_q0, t16_q1, t16_q2, t16_q3;

            assign cx0 = $signed(act_in_q[(ch*4 + 0)*ACT_W +: ACT_W]);
            assign cx1 = $signed(act_in_q[(ch*4 + 1)*ACT_W +: ACT_W]);
            assign cx2 = $signed(act_in_q[(ch*4 + 2)*ACT_W +: ACT_W]);
            assign cx3 = $signed(act_in_q[(ch*4 + 3)*ACT_W +: ACT_W]);

            twindragon_t16_builder #(
                .ACT_W (ACT_W),
                .T16_W (T16_W)
            ) u_t16 (
                .x_a      (cx0),
                .x_b      (cx1),
                .x_c      (cx2),
                .x_d      (cx3),
                .t16_flat (t16_flat)
            );

            always_ff @(posedge clk) begin
                t16_q0 <= t16_flat;
                t16_q1 <= t16_flat;
                t16_q2 <= t16_flat;
                t16_q3 <= t16_flat;
            end

            for (l = 0; l < LANES_PER_CH; l = l + 1) begin : gen_lane
                localparam int IDX = ch * LANES_PER_CH + l;
                logic [16*T16_W-1:0] lane_t16;
                assign lane_t16 = (l < 8)  ? t16_q0 :
                                  (l < 16) ? t16_q1 :
                                  (l < 24) ? t16_q2 : t16_q3;

                twindragon_htwist_pe #(
                    .T16_W (T16_W)
                ) u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .acc_clr  (acc_clr),
                    .acc_en   (acc_en),
                    .k_bits   (k_bits_q),
                    .twist    (lane_wgt_q[IDX][16]),
                    .nib0     (lane_wgt_q[IDX][3:0]),
                    .nib1     (lane_wgt_q[IDX][7:4]),
                    .nib2     (lane_wgt_q[IDX][11:8]),
                    .nib3     (lane_wgt_q[IDX][15:12]),
                    .t16_flat (lane_t16),
                    .acc_out  (lane_acc[IDX])
                );
            end
        end
    endgenerate

    always_ff @(posedge clk) begin
        rd_acc_out <= lane_acc[rd_lane_sel];
    end

endmodule

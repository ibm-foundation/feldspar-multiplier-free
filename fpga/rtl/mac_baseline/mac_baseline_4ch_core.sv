// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// 4-Channel (128-Lane, 512 MACs/cycle) Iso-Throughput INT4 x INT{8,16} Baseline
//
// Exact structural twin of `twindragon_htwist_4ch_core` for apples-to-apples
// Vivado 2025.2 XCVU47P post-route area, DSP48E2, Fmax, and power comparison.
// Uses compact serial/LFSR-free registered feed buses so OOC I/O pins stay
// well below VU47P pin limits while keeping all 128 lanes 100% live and
// non-optimized-away.
// =============================================================================
`timescale 1ns/1ps

module mac_baseline_4ch_core #(
    parameter int    NUM_CHANNELS = 4,
    parameter int    LANES_PER_CH = 32,
    parameter int ACT_W        = 16,
    parameter int WGT_W        = 4,
    parameter int USE_DSP_EN   = 1
) (
    input  logic                                    clk,
    input  logic                                    rst_n,
    input  logic                                    acc_clr,
    input  logic                                    acc_en,
    input  logic                                    wgt_wr_en,
    input  logic [$clog2(NUM_CHANNELS*LANES_PER_CH)-1:0] wgt_wr_lane,
    input  logic [4*WGT_W-1:0]                      wgt_wr_data,
    input  logic [NUM_CHANNELS*4*ACT_W-1:0]         act_in,
    input  logic [$clog2(NUM_CHANNELS*LANES_PER_CH)-1:0] rd_lane_sel,
    output logic signed [63:0]                      rd_acc_out
);

    localparam int TOT_LANES = NUM_CHANNELS * LANES_PER_CH;

    logic [4*WGT_W-1:0]  lane_wgt_q [0:TOT_LANES-1];
    logic signed [63:0]  lane_acc   [0:TOT_LANES-1];
    logic [NUM_CHANNELS*4*ACT_W-1:0] act_in_q;

    always_ff @(posedge clk) begin
        act_in_q <= act_in;
        if (wgt_wr_en) begin
            lane_wgt_q[wgt_wr_lane] <= wgt_wr_data;
        end
    end

    genvar ch, l;
    generate
        for (ch = 0; ch < NUM_CHANNELS; ch = ch + 1) begin : gen_ch
            logic signed [ACT_W-1:0] cx0, cx1, cx2, cx3;
            assign cx0 = $signed(act_in_q[(ch*4 + 0)*ACT_W +: ACT_W]);
            assign cx1 = $signed(act_in_q[(ch*4 + 1)*ACT_W +: ACT_W]);
            assign cx2 = $signed(act_in_q[(ch*4 + 2)*ACT_W +: ACT_W]);
            assign cx3 = $signed(act_in_q[(ch*4 + 3)*ACT_W +: ACT_W]);

            for (l = 0; l < LANES_PER_CH; l = l + 1) begin : gen_lane
                localparam int IDX = ch * LANES_PER_CH + l;
                logic signed [WGT_W-1:0] lw0, lw1, lw2, lw3;
                assign lw0 = $signed(lane_wgt_q[IDX][0*WGT_W +: WGT_W]);
                assign lw1 = $signed(lane_wgt_q[IDX][1*WGT_W +: WGT_W]);
                assign lw2 = $signed(lane_wgt_q[IDX][2*WGT_W +: WGT_W]);
                assign lw3 = $signed(lane_wgt_q[IDX][3*WGT_W +: WGT_W]);

                mac_baseline_pe #(
                    .ACT_W      (ACT_W),
                    .WGT_W      (WGT_W),
                    .USE_DSP_EN (USE_DSP_EN)
                ) u_pe (
                    .clk     (clk),
                    .rst_n   (rst_n),
                    .acc_clr (acc_clr),
                    .acc_en  (acc_en),
                    .x0      (cx0),
                    .x1      (cx1),
                    .x2      (cx2),
                    .x3      (cx3),
                    .w0      (lw0),
                    .w1      (lw1),
                    .w2      (lw2),
                    .w3      (lw3),
                    .acc_out (lane_acc[IDX])
                );
            end
        end
    endgenerate

    // Registered readout mux (keeps all 128 64-bit accumulators observable)
    always_ff @(posedge clk) begin
        rd_acc_out <= lane_acc[rd_lane_sel];
    end

endmodule

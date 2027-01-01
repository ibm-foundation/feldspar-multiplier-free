// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// 4-Channel (128-Lane, 512 Weights/cycle) Code-to-Code Compute Core
//
// Exact structural twin of `twindragon_htwist_4ch_core` and
// `mac_baseline_4ch_core` for apples-to-apples Vivado 2025.2 XCVU47P post-route
// area, DSP48E2 (0), Fmax, and power comparison.
//
// Activation input per channel (11 bits per 4 activations = 2.75 bpa!):
//   act_in[ch*11 +: 11] = {act_zero (1b), act_oct (4b), act_sgn (1b), act_row (5b)}
// Weight code per lane:
//   HAS_TAIL2 = 0 (2.0 bpw): 8 bits  {w_oct[1:0], w_sgn, w_col[4:0]}
//   HAS_TAIL2 = 1 (3.0 bpw): 12 bits {w_digits[3:0], w_oct[1:0], w_sgn, w_col[4:0]}
// =============================================================================
`timescale 1ns/1ps

module twindragon_coded_4ch_core #(
    parameter int NUM_CHANNELS = 4,
    parameter int LANES_PER_CH = 32,
    parameter int HAS_TAIL2    = 0
) (
    input  logic                                         clk,
    input  logic                                         rst_n,
    input  logic                                         acc_clr,
    input  logic                                         acc_en,
    input  logic                                         wgt_wr_en,
    input  logic [$clog2(NUM_CHANNELS*LANES_PER_CH)-1:0] wgt_wr_lane,
    input  logic [((HAS_TAIL2 != 0) ? 12 : 8)-1:0]       wgt_wr_data,
    input  logic [NUM_CHANNELS*11-1:0]                   act_in,
    input  logic [$clog2(NUM_CHANNELS*LANES_PER_CH)-1:0] rd_lane_sel,
    output logic signed [63:0]                           rd_acc_out
);

    localparam int TOT_LANES = NUM_CHANNELS * LANES_PER_CH;
    localparam int WGT_W     = (HAS_TAIL2 != 0) ? 12 : 8;
    localparam int AN_BITS   = (HAS_TAIL2 != 0) ? 120 : 96;

    logic [WGT_W-1:0]           lane_wgt_q [0:TOT_LANES-1];
    logic signed [63:0]         lane_acc   [0:TOT_LANES-1];
    logic                       acc_en_q;
    logic                       acc_clr_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_en_q  <= 1'b0;
            acc_clr_q <= 1'b0;
        end else begin
            acc_en_q  <= acc_en;
            acc_clr_q <= acc_clr;
        end
    end

    always_ff @(posedge clk) begin
        if (wgt_wr_en) begin
            lane_wgt_q[wgt_wr_lane] <= wgt_wr_data;
        end
    end

    genvar ch, l;
    generate
        for (ch = 0; ch < NUM_CHANNELS; ch = ch + 1) begin : gen_ch
            logic [10:0]        ch_act;
            logic               ch_zero_c, ch_sgn_c;
            logic [3:0]         ch_oct_c;
            logic [4:0]         ch_row_c;
            logic [AN_BITS-1:0] an_row_c;
            logic [127:0]       bn_row_c;

            // Fanout-replicated channel ROM row registers (4 groups of 8 lanes)
            (* KEEP = "TRUE", shreg_extract = "no" *) logic [AN_BITS-1:0] an_q0, an_q1, an_q2, an_q3;
            (* KEEP = "TRUE", shreg_extract = "no" *) logic [5:0]         meta_q0, meta_q1, meta_q2, meta_q3;

            assign ch_act    = act_in[ch*11 +: 11];
            assign ch_row_c  = ch_act[4:0];
            assign ch_sgn_c  = ch_act[5];
            assign ch_oct_c  = ch_act[9:6];
            assign ch_zero_c = ch_act[10];

            if (HAS_TAIL2 == 0) begin : gen_rom_t0
                twindragon_coded_rom_t0 u_rom (
                    .row_idx (ch_row_c),
                    .an_row  (an_row_c)
                );
                assign bn_row_c = 128'h0;
            end else begin : gen_rom_t2
                twindragon_coded_rom_t2 u_rom (
                    .row_idx (ch_row_c),
                    .an_row  (an_row_c),
                    .bn_row  (bn_row_c)
                );
            end

            always_ff @(posedge clk) begin
                an_q0   <= an_row_c;
                an_q1   <= an_row_c;
                an_q2   <= an_row_c;
                an_q3   <= an_row_c;
                meta_q0 <= {ch_zero_c, ch_sgn_c, ch_oct_c};
                meta_q1 <= {ch_zero_c, ch_sgn_c, ch_oct_c};
                meta_q2 <= {ch_zero_c, ch_sgn_c, ch_oct_c};
                meta_q3 <= {ch_zero_c, ch_sgn_c, ch_oct_c};
            end

            logic [127:0] bn_q0, bn_q1, bn_q2, bn_q3;
            if (HAS_TAIL2 == 1) begin : gen_bn_reg
                (* KEEP = "TRUE", shreg_extract = "no" *) logic [127:0] bn_r0, bn_r1, bn_r2, bn_r3;
                always_ff @(posedge clk) begin
                    bn_r0 <= bn_row_c;
                    bn_r1 <= bn_row_c;
                    bn_r2 <= bn_row_c;
                    bn_r3 <= bn_row_c;
                end
                assign bn_q0 = bn_r0;
                assign bn_q1 = bn_r1;
                assign bn_q2 = bn_r2;
                assign bn_q3 = bn_r3;
            end else begin : gen_bn_zero
                logic _unused_bn;
                assign _unused_bn = &{1'b0, bn_row_c};
                assign bn_q0 = 128'h0;
                assign bn_q1 = 128'h0;
                assign bn_q2 = 128'h0;
                assign bn_q3 = 128'h0;
            end

            for (l = 0; l < LANES_PER_CH; l = l + 1) begin : gen_lane
                localparam int IDX = ch * LANES_PER_CH + l;
                logic [AN_BITS-1:0] lane_an;
                logic [127:0]       lane_bn;
                logic [5:0]         lane_meta;
                logic [3:0]         lane_digits;

                assign lane_an   = (l < 8) ? an_q0   : (l < 16) ? an_q1   : (l < 24) ? an_q2   : an_q3;
                assign lane_bn   = (l < 8) ? bn_q0   : (l < 16) ? bn_q1   : (l < 24) ? bn_q2   : bn_q3;
                assign lane_meta = (l < 8) ? meta_q0 : (l < 16) ? meta_q1 : (l < 24) ? meta_q2 : meta_q3;

                if (HAS_TAIL2 == 1) begin : gen_d
                    assign lane_digits = lane_wgt_q[IDX][11:8];
                end else begin : gen_nod
                    assign lane_digits = 4'h0;
                end

                twindragon_coded_pe #(
                    .HAS_TAIL2 (HAS_TAIL2)
                ) u_pe (
                    .clk      (clk),
                    .rst_n    (rst_n),
                    .acc_clr  (acc_clr_q),
                    .acc_en   (acc_en_q),
                    .act_zero (lane_meta[5]),
                    .act_sgn  (lane_meta[4]),
                    .act_oct  (lane_meta[3:0]),
                    .an_row   (lane_an),
                    .bn_row   (lane_bn),
                    .w_oct    (lane_wgt_q[IDX][7:6]),
                    .w_sgn    (lane_wgt_q[IDX][5]),
                    .w_col    (lane_wgt_q[IDX][4:0]),
                    .w_digits (lane_digits),
                    .acc_out  (lane_acc[IDX])
                );
            end
        end
    endgenerate

    always_ff @(posedge clk) begin
        rd_acc_out <= lane_acc[rd_lane_sel];
    end

endmodule

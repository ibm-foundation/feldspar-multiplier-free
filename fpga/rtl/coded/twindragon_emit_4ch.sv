// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// 4-Channel Zero-FP / Zero-Multiplier Codebook Emitter Array (`twindragon_emit_4ch`)
//
// Instantiates 4 parallel `twindragon_emit_nearest` units (1 per memory channel,
// emitting 4 Hurwitz code chunks = 16 output activations per cycle at 250+ MHz;
// 4-stage internal emitter pipeline + 1-cycle registered output mux = 5 cycles)
// with compact registered I/O for clean OOC Vivado XCVU47P P&R benchmarking.
// =============================================================================
`timescale 1ns/1ps

module twindragon_emit_4ch #(
    parameter int NUM_CHANNELS = 4,
    parameter int W            = 48
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                in_valid,
    input  logic [1:0]          wr_ch_sel,
    input  logic                wr_en,
    input  logic signed [W-1:0] r0_wr,
    input  logic signed [W-1:0] r1_wr,
    input  logic signed [W-1:0] r2_wr,
    input  logic signed [W-1:0] r3_wr,
    input  logic [1:0]          rd_ch_sel,
    output logic                out_valid,
    output logic                found_out,
    output logic                twist_out,
    output logic [4:0]          unit_out,
    output logic [5:0]          octave_out,
    output logic signed [W-1:0] r0_next_out,
    output logic signed [W-1:0] r1_next_out,
    output logic signed [W-1:0] r2_next_out,
    output logic signed [W-1:0] r3_next_out
);

    logic signed [W-1:0] r0_buf [0:NUM_CHANNELS-1];
    logic signed [W-1:0] r1_buf [0:NUM_CHANNELS-1];
    logic signed [W-1:0] r2_buf [0:NUM_CHANNELS-1];
    logic signed [W-1:0] r3_buf [0:NUM_CHANNELS-1];

    logic                ch_vld   [0:NUM_CHANNELS-1];
    logic                ch_found [0:NUM_CHANNELS-1];
    logic                ch_twist [0:NUM_CHANNELS-1];
    logic [4:0]          ch_unit  [0:NUM_CHANNELS-1];
    logic [5:0]          ch_oct   [0:NUM_CHANNELS-1];
    logic signed [W-1:0] ch_r0    [0:NUM_CHANNELS-1];
    logic signed [W-1:0] ch_r1    [0:NUM_CHANNELS-1];
    logic signed [W-1:0] ch_r2    [0:NUM_CHANNELS-1];
    logic signed [W-1:0] ch_r3    [0:NUM_CHANNELS-1];

    always_ff @(posedge clk) begin
        if (wr_en) begin
            r0_buf[wr_ch_sel] <= r0_wr;
            r1_buf[wr_ch_sel] <= r1_wr;
            r2_buf[wr_ch_sel] <= r2_wr;
            r3_buf[wr_ch_sel] <= r3_wr;
        end
    end

    genvar ch;
    generate
        for (ch = 0; ch < NUM_CHANNELS; ch = ch + 1) begin : gen_emit
            logic signed [W-1:0] unused_a0, unused_a1, unused_a2, unused_a3;
            twindragon_emit_nearest #(
                .W (W)
            ) u_emit (
                .clk       (clk),
                .rst_n     (rst_n),
                .in_valid  (in_valid),
                .r0_in     (r0_buf[ch]),
                .r1_in     (r1_buf[ch]),
                .r2_in     (r2_buf[ch]),
                .r3_in     (r3_buf[ch]),
                .out_valid (ch_vld[ch]),
                .found     (ch_found[ch]),
                .twist     (ch_twist[ch]),
                .unit      (ch_unit[ch]),
                .octave    (ch_oct[ch]),
                .atom0     (unused_a0),
                .atom1     (unused_a1),
                .atom2     (unused_a2),
                .atom3     (unused_a3),
                .r0_next   (ch_r0[ch]),
                .r1_next   (ch_r1[ch]),
                .r2_next   (ch_r2[ch]),
                .r3_next   (ch_r3[ch])
            );
        end
    endgenerate

    always_ff @(posedge clk) begin
        out_valid   <= ch_vld[rd_ch_sel];
        found_out   <= ch_found[rd_ch_sel];
        twist_out   <= ch_twist[rd_ch_sel];
        unit_out    <= ch_unit[rd_ch_sel];
        octave_out  <= ch_oct[rd_ch_sel];
        r0_next_out <= ch_r0[rd_ch_sel];
        r1_next_out <= ch_r1[rd_ch_sel];
        r2_next_out <= ch_r2[rd_ch_sel];
        r3_next_out <= ch_r3[rd_ch_sel];
    end

endmodule

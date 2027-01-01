// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 H-Twist Multiplier-Free Select-Add Processing Element (PE)
//
// Computes one 4-weight Hurwitz chunk inner product `dot_with_t16` for
// K in {2, 3, 4} (`H2-Twist`, `H3-Twist`, `H4-Twist`) and accumulates into an
// exact 64-bit signed accumulator matching `crates/twindragon-core/src/htwist.rs`:
//
//   delta = sum_{k=0}^{K-1} ( (nib_k[3] ? -T16[{twist, nib_k[2:0]}]
//                                       : +T16[{twist, nib_k[2:0]}]) << k )
//   acc  <= acc + sign_extend_64(delta)
//
// Hardware properties (250+ MHz pipelined, ZERO DSP48E2):
//   - ZERO multipliers, ZERO DSP blocks, ZERO variable barrel shifters.
//   - Algebraic 2's-complement sign folding eliminates 4 separate negator
//     carry chains per lane: (-r)<<k = (~r)<<k + (1<<k), folding the carry-in
//     bits s0, s1, s2 directly into the free zero LSBs of shifted terms t1..t3.
//   - 2-stage internal pipeline (Stage 1: 16:1 select + bit-plane sum -> delta_q;
//     Stage 2: 64-bit exact accumulation -> acc_out), sustaining 1 chunk/cycle
//     at 250+ MHz with a single 1-cycle drain at end of each 32-row block.
// =============================================================================
`timescale 1ns/1ps
module twindragon_htwist_pe #(
    parameter int T16_W = 19
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 acc_clr,
    input  logic                 acc_en,
    input  logic [2:0]           k_bits,    // 2, 3, or 4
    input  logic                 twist,
    input  logic [3:0]           nib0,
    input  logic [3:0]           nib1,
    input  logic [3:0]           nib2,
    input  logic [3:0]           nib3,
    input  logic [16*T16_W-1:0]  t16_flat,
    output logic signed [63:0]   acc_out
);

    localparam int SGN_W   = T16_W + 1; // Safe width for 1's-complement inversion
    localparam int DELTA_W = T16_W + 5; // Exact width for sum of 4 shifted terms (max 15 * |T16|)

    logic signed [T16_W-1:0]   t16 [0:15];
    logic [3:0]                idx0, idx1, idx2, idx3;
    logic signed [T16_W-1:0]   raw0, raw1, raw2, raw3;
    logic signed [SGN_W-1:0]   ext0, ext1, ext2, ext3;
    logic signed [SGN_W-1:0]   inv0, inv1, inv2, inv3;
    logic                      k_ge3, k_ge4;
    logic                      s0, s1, s2, s3;
    logic signed [DELTA_W-1:0] t0, t1, t2, t3, bias3;
    logic signed [DELTA_W-1:0] sum01, sum23, delta_c;
    integer i;

    // Stage 1 -> Stage 2 pipeline register
    logic signed [DELTA_W-1:0] delta_q;
    logic                      delta_vld_q;
    logic signed [63:0]        delta_ext_q;

    always_comb begin
        for (i = 0; i < 16; i = i + 1) begin
            t16[i] = $signed(t16_flat[i*T16_W +: T16_W]);
        end

        // 4-bit index into the shared 16-entry table: bit 3 = twist, bits [2:0] = magnitude
        idx0 = {twist, nib0[2:0]};
        idx1 = {twist, nib1[2:0]};
        idx2 = {twist, nib2[2:0]};
        idx3 = {twist, nib3[2:0]};

        raw0 = t16[idx0];
        raw1 = t16[idx1];
        raw2 = t16[idx2];
        raw3 = t16[idx3];

        ext0 = $signed({{1{raw0[T16_W-1]}}, raw0});
        ext1 = $signed({{1{raw1[T16_W-1]}}, raw1});
        ext2 = $signed({{1{raw2[T16_W-1]}}, raw2});
        ext3 = $signed({{1{raw3[T16_W-1]}}, raw3});

        k_ge3 = (k_bits >= 3'd3);
        k_ge4 = (k_bits >= 3'd4);

        s0 = nib0[3];
        s1 = nib1[3];
        s2 = k_ge3 && nib2[3];
        s3 = k_ge4 && nib3[3];

        // 1's-complement conditional bit-inversion (0 carry chains!)
        inv0 = s0 ? ~ext0 : ext0;
        inv1 = s1 ? ~ext1 : ext1;
        inv2 = k_ge3 ? (s2 ? ~ext2 : ext2) : $signed({SGN_W{1'b0}});
        inv3 = k_ge4 ? (s3 ? ~ext3 : ext3) : $signed({SGN_W{1'b0}});

        // Fold 2's-complement carry-ins (s0<<0, s1<<1, s2<<2) into free shifted LSBs
        t0    = $signed({{(DELTA_W-SGN_W){inv0[SGN_W-1]}}, inv0});
        t1    = $signed({{(DELTA_W-SGN_W-1){inv1[SGN_W-1]}}, inv1, s0});
        t2    = $signed({{(DELTA_W-SGN_W-2){inv2[SGN_W-1]}}, inv2, s1, 1'b0});
        t3    = $signed({{(DELTA_W-SGN_W-3){inv3[SGN_W-1]}}, inv3, s2, 2'b00});
        bias3 = s3 ? $signed({{(DELTA_W-4){1'b0}}, 4'd8}) : $signed({DELTA_W{1'b0}});

        sum01   = t0 + t1;
        sum23   = t2 + t3 + bias3;
        delta_c = sum01 + sum23;

        delta_ext_q = $signed({{(64-DELTA_W){delta_q[DELTA_W-1]}}, delta_q});
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            delta_vld_q <= 1'b0;
            delta_q     <= {DELTA_W{1'b0}};
            acc_out     <= 64'sd0;
        end else if (acc_clr) begin
            delta_vld_q <= 1'b0;
            delta_q     <= {DELTA_W{1'b0}};
            acc_out     <= 64'sd0;
        end else begin
            // Stage 1: latch chunk dot-product delta
            delta_vld_q <= acc_en;
            if (acc_en) begin
                delta_q <= delta_c;
            end
            // Stage 2: 64-bit exact accumulation (overlapped with next chunk fetch)
            if (delta_vld_q) begin
                acc_out <= acc_out + delta_ext_q;
            end
        end
    end

endmodule

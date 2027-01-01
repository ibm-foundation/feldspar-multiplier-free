// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon Unified Multiplier-Free Select-Add Processing Element (T16 + T24)
//
// Supports BOTH companion formats on one zero-DSP hardware datapath:
//   - mode_f24 = 0 (Part 1 H-Twist, K in {2, 3, 4}, 2.25..4.25 bpw):
//       Evaluates sum_{k=0}^{K-1} (s_k * T16[{twist, m_k}]) << k, with optional
//       `conj_en` bit applying the exact zero-repack quaternion conjugation
//       nibble permutation (`HTWIST_CONJ_NIB`) for multiplier-free backward passes.
//   - mode_f24 = 1 (Part 2 Twindragon-24 / F24-6, 1.50 bpw):
//       Evaluates one 6-bit F24 codeword `f24_code = {sign, mag[4:0]}` directly
//       from the 32-entry `t24_flat` table (maps to 11x RAM32X1D at ACT_W=8).
//
// Output: exact overflow-free signed 64-bit accumulator matching Rust `int64`.
// ZERO multipliers, ZERO DSP48 blocks.
// =============================================================================
`timescale 1ns/1ps
module twindragon_unified_pe #(
    parameter int T16_W = 11
) (
    input  logic                 clk,
    input  logic                 rst_n,
    input  logic                 acc_clr,
    input  logic                 acc_en,
    input  logic                 mode_f24,  // 0 = H-Twist (T16), 1 = Twindragon-24 (T24)
    input  logic                 conj_en,   // 1 = apply quaternion conjugation nibble perm (H-Twist)
    input  logic [2:0]           k_bits,    // 2, 3, or 4 when mode_f24 == 0
    input  logic                 twist,     // H-Twist coset bit
    input  logic [3:0]           nib0,
    input  logic [3:0]           nib1,
    input  logic [3:0]           nib2,
    input  logic [3:0]           nib3,
    input  logic [5:0]           f24_code,  // {sign, mag[4:0]} when mode_f24 == 1
    input  logic [32*T16_W-1:0]  t24_flat,  // Unified table (T16[0..7]=t24[0..7], T16[8..15]=t24[12..19])
    output logic signed [63:0]   acc_out
);

    localparam int SGN_W   = T16_W + 1;
    localparam int DELTA_W = T16_W + 5;

    // Exact quaternion conjugation on HALF_UNITS_8 nibbles (a, b, c, d) -> (a, -b, -c, -d):
    //   HALF_UNITS_8[0..7] = (+1, +/-1, +/-1, +/-1) where bits [2:0] encode (-b,-c,-d) signs:
    //   0:(+,+,+,+) -> 7:(+,-,-,-)
    //   1:(+,+,+,-) -> 6:(+,-,-,+)
    //   2:(+,+,-,+) -> 5:(+,-,+,-)
    //   3:(+,+,-,-) -> 4:(+,-,+,+)
    //   Thus for twist=0, conj(h) simply inverts the 3 magnitude bits: m -> m ^ 3'b111!
    //   For twist=1, conj(beta*h) = (-q0, -q1, -q2, -q3) on twisted coords ->
    //   beta^{-1}*conj(h)*conj(beta) flips (sign ^ m[2], {~m[2], ~m[1], ~m[0]}) on H-Twist basis.
    function automatic logic [3:0] conj_nibble(input logic [3:0] n, input logic tw);
        logic [2:0] m;
        logic       s;
        begin
            s = n[3];
            m = n[2:0];
            if (!tw) begin
                conj_nibble = {s, ~m};
            end else if (!m[2]) begin
                // a'=0 for m in 0..3 -> conj(0, b', c', d') = -(0, b', c', d')
                conj_nibble = {s ^ 1'b1, m};
            end else begin
                // b'=0 for m in 4..7 -> conj(-2, 0, c', d') = (-2, 0, -c', -d')
                conj_nibble = {s, 1'b1, ~m[1:0]};
            end
        end
    endfunction

    logic signed [T16_W-1:0]   t24 [0:31];
    logic signed [T16_W-1:0]   t16 [0:15];
    logic [3:0]                c0, c1, c2, c3;
    logic signed [T16_W-1:0]   raw0, raw1, raw2, raw3;
    logic signed [SGN_W-1:0]   val0, val1, val2, val3;
    logic signed [DELTA_W-1:0] term0, term1, term2, term3;
    logic signed [DELTA_W-1:0] delta_htwist;
    logic signed [T16_W-1:0]   raw_f24;
    logic signed [SGN_W-1:0]   val_f24;
    logic signed [DELTA_W-1:0] delta_f24;
    logic signed [DELTA_W-1:0] delta;
    logic signed [63:0]        delta_ext;
    integer i;

    always_comb begin
        for (i = 0; i < 32; i = i + 1) begin
            t24[i] = $signed(t24_flat[i*T16_W +: T16_W]);
        end
        for (i = 0; i < 8; i = i + 1) begin
            t16[i]     = t24[i];
            t16[8 + i] = t24[12 + i];
        end

        // Optional conjugation permutation for zero-repack backward pass
        c0 = conj_en ? conj_nibble(nib0, twist) : nib0;
        c1 = conj_en ? conj_nibble(nib1, twist) : nib1;
        c2 = conj_en ? conj_nibble(nib2, twist) : nib2;
        c3 = conj_en ? conj_nibble(nib3, twist) : nib3;

        raw0 = t16[{twist, c0[2:0]}];
        raw1 = t16[{twist, c1[2:0]}];
        raw2 = t16[{twist, c2[2:0]}];
        raw3 = t16[{twist, c3[2:0]}];

        val0 = c0[3] ? -$signed({{1{raw0[T16_W-1]}}, raw0}) : $signed({{1{raw0[T16_W-1]}}, raw0});
        val1 = c1[3] ? -$signed({{1{raw1[T16_W-1]}}, raw1}) : $signed({{1{raw1[T16_W-1]}}, raw1});
        val2 = c2[3] ? -$signed({{1{raw2[T16_W-1]}}, raw2}) : $signed({{1{raw2[T16_W-1]}}, raw2});
        val3 = c3[3] ? -$signed({{1{raw3[T16_W-1]}}, raw3}) : $signed({{1{raw3[T16_W-1]}}, raw3});

        term0 = $signed({{(DELTA_W-SGN_W){val0[SGN_W-1]}}, val0});
        term1 = $signed({{(DELTA_W-SGN_W-1){val1[SGN_W-1]}}, val1, 1'b0});
        term2 = (k_bits >= 3'd3)
                ? $signed({{(DELTA_W-SGN_W-2){val2[SGN_W-1]}}, val2, 2'b00})
                : $signed({DELTA_W{1'b0}});
        term3 = (k_bits >= 3'd4)
                ? $signed({{(DELTA_W-SGN_W-3){val3[SGN_W-1]}}, val3, 3'b000})
                : $signed({DELTA_W{1'b0}});

        delta_htwist = (term0 + term1) + (term2 + term3);

        // Twindragon-24 (F24-6) 32-to-1 LUTRAM lookup + conditional negate
        raw_f24   = t24[f24_code[4:0]];
        val_f24   = f24_code[5] ? -$signed({{1{raw_f24[T16_W-1]}}, raw_f24})
                                :  $signed({{1{raw_f24[T16_W-1]}}, raw_f24});
        delta_f24 = $signed({{(DELTA_W-SGN_W){val_f24[SGN_W-1]}}, val_f24});

        delta     = mode_f24 ? delta_f24 : delta_htwist;
        delta_ext = $signed({{(64-DELTA_W){delta[DELTA_W-1]}}, delta});
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            acc_out <= 64'sd0;
        end else if (acc_clr) begin
            acc_out <= 64'sd0;
        end else if (acc_en) begin
            acc_out <= acc_out + delta_ext;
        end
    end

endmodule

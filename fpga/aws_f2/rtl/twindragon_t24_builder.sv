// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon Unified Zero-Extra-Adder T16 / T24 Table Builder
//
// Computes BOTH:
//   - Part 1 H-Twist `t16_flat` (16 entries: U_half and beta*U_half)
//   - Part 2 Twindragon-24 `t24_flat` (32 sign-folded entries matching `F24_LUT`
//     in `crates/twindragon-core/src/polytope.rs` verbatim):
//       mag  0..7:  HALF_UNITS_8 . x             (= t16[0..7])
//       mag  8..11: Q8_4 . x = {2a, 2b, 2c, 2d}  (0 extra adders: <<1 wires)
//       mag 12..19: (beta*HALF_UNITS_8) . x      (= t16[8..15])
//       mag 20..23: (beta*Q8_4) . x              (0 extra adders: taps Stage 1!)
//                   = {-2(a+b), +2(a-b), -2(c+d), +2(c-d)}
//       mag 24..31: ((beta*HALF_UNITS_8)/2) . x  (0 extra adders: >>>1 wires)
//
// Hardware proof:
//   - Exact same 16 additions/subtractions as `twindragon_t16_builder.sv`!
//   - ZERO multipliers, ZERO DSP blocks, ZERO extra adders for T24.
//   - Tight magnitude bound: |t24[i]| <= 4 * max(|a|, |b|, |c|, |d|) -> T16_W = ACT_W + 3.
// =============================================================================
`timescale 1ns/1ps
module twindragon_t24_builder #(
    parameter int ACT_W = 8,
    parameter int T16_W = ACT_W + 3
) (
    input  logic signed [ACT_W-1:0] x_a,
    input  logic signed [ACT_W-1:0] x_b,
    input  logic signed [ACT_W-1:0] x_c,
    input  logic signed [ACT_W-1:0] x_d,
    output logic [16*T16_W-1:0]     t16_flat,
    output logic [32*T16_W-1:0]     t24_flat
);

    logic signed [T16_W-1:0] a, b, c, d;
    logic signed [T16_W-1:0] ab_p, ab_m, cd_p, cd_m;
    logic signed [T16_W-1:0] bd_p, bc_p, cb_m, db_m;
    logic signed [T16_W-1:0] ad_p, ac_p, ca_m, da_m;
    logic signed [T16_W-1:0] t16 [0:15];
    logic signed [T16_W-1:0] t24 [0:31];
    integer i;

    always_comb begin
        a = $signed({{(T16_W-ACT_W){x_a[ACT_W-1]}}, x_a});
        b = $signed({{(T16_W-ACT_W){x_b[ACT_W-1]}}, x_b});
        c = $signed({{(T16_W-ACT_W){x_c[ACT_W-1]}}, x_c});
        d = $signed({{(T16_W-ACT_W){x_d[ACT_W-1]}}, x_d});

        // Stage 1: Shared pair sums/differences (4 adders)
        // Reused directly by BOTH T16[0..7] AND T24[20..23] (beta * Q8_4)!
        ab_p = a + b;
        ab_m = a - b;
        cd_p = c + d;
        cd_m = c - d;

        // Stage 2a: Twist = 0 half-integer units (8 adders)
        t16[0] = ab_p + cd_p;
        t16[1] = ab_p + cd_m;
        t16[2] = ab_p - cd_m;
        t16[3] = ab_p - cd_p;
        t16[4] = ab_m + cd_p;
        t16[5] = ab_m + cd_m;
        t16[6] = ab_m - cd_m;
        t16[7] = ab_m - cd_p;

        // Stage 2b: Twist = 1 beta-twisted half-integer units (8 adders + <<1 wires)
        bd_p = b + d;
        bc_p = b + c;
        cb_m = c - b;
        db_m = d - b;
        ad_p = a + d;
        ac_p = a + c;
        ca_m = c - a;
        da_m = d - a;

        t16[8]  = -(bd_p <<< 1);
        t16[9]  = -(bc_p <<< 1);
        t16[10] =  (cb_m <<< 1);
        t16[11] =  (db_m <<< 1);
        t16[12] = -(ad_p <<< 1);
        t16[13] = -(ac_p <<< 1);
        t16[14] =  (ca_m <<< 1);
        t16[15] =  (da_m <<< 1);

        // Assemble T24[0..31] with ZERO extra adders:
        //   0..7:   HALF_UNITS_8 . x
        for (i = 0; i < 8; i = i + 1) begin
            t24[i] = t16[i];
        end
        //   8..11:  Q8_4 . x = {2a, 2b, 2c, 2d}
        t24[8]  = (a <<< 1);
        t24[9]  = (b <<< 1);
        t24[10] = (c <<< 1);
        t24[11] = (d <<< 1);
        //   12..19: (beta * HALF_UNITS_8) . x
        for (i = 0; i < 8; i = i + 1) begin
            t24[12 + i] = t16[8 + i];
        end
        //   20..23: (beta * Q8_4) . x = {-2(a+b), +2(a-b), -2(c+d), +2(c-d)}
        t24[20] = -(ab_p <<< 1);
        t24[21] =  (ab_m <<< 1);
        t24[22] = -(cd_p <<< 1);
        t24[23] =  (cd_m <<< 1);
        //   24..31: ((beta * HALF_UNITS_8) / 2) . x (exact >>1, all t16[8..15] even)
        t24[24] = -bd_p;
        t24[25] = -bc_p;
        t24[26] =  cb_m;
        t24[27] =  db_m;
        t24[28] = -ad_p;
        t24[29] = -ac_p;
        t24[30] =  ca_m;
        t24[31] =  da_m;

        for (i = 0; i < 16; i = i + 1) begin
            t16_flat[i*T16_W +: T16_W] = t16[i];
        end
        for (i = 0; i < 32; i = i + 1) begin
            t24_flat[i*T16_W +: T16_W] = t24[i];
        end
    end

endmodule

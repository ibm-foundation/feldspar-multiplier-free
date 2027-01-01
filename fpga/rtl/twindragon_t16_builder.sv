// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 H-Twist Single 16-Entry Table Builder (T16)
//
// Bit-exact hardware realization of `build_htwist_table16(x)` from
// `crates/twindragon-core/src/htwist.rs`:
//   - T16[0..7]:  2 * <HALF_UNITS_8[m], x>         (twist = 0)
//   - T16[8..15]: 2 * <beta * HALF_UNITS_8[m], x>  (twist = 1)
//
// Hardware properties:
//   - Pure combinational: 16 adds/subs + 1-bit wire shifts, ZERO multipliers.
//   - Tight magnitude bound: |T16[i]| <= 4 * max(|a|, |b|, |c|, |d|).
//   - Output width T16_W = ACT_W + 3 guarantees exact signed representation
//     (including safe negation -T16[i]) for every input in [-2^(ACT_W-1), 2^(ACT_W-1)-1].
//     * For ACT_W = 8  (A8):  T16_W = 11 bits signed (maps to 11x RAM32X1D LUTRAMs).
//     * For ACT_W = 16 (A15): T16_W = 19 bits signed.
// =============================================================================
`timescale 1ns/1ps
module twindragon_t16_builder #(
    parameter int ACT_W = 16,
    parameter int T16_W = ACT_W + 3
) (
    input  logic signed [ACT_W-1:0] x_a,
    input  logic signed [ACT_W-1:0] x_b,
    input  logic signed [ACT_W-1:0] x_c,
    input  logic signed [ACT_W-1:0] x_d,
    output logic [16*T16_W-1:0]     t16_flat
);

    // Sign-extend inputs to T16_W so all intermediate sums and <<1 shifts are exact.
    logic signed [T16_W-1:0] a, b, c, d;
    logic signed [T16_W-1:0] ab_p, ab_m, cd_p, cd_m;
    logic signed [T16_W-1:0] bd_p, bc_p, cb_m, db_m;
    logic signed [T16_W-1:0] ad_p, ac_p, ca_m, da_m;
    logic signed [T16_W-1:0] t [0:15];
    integer i;

    always_comb begin
        a = $signed({{(T16_W-ACT_W){x_a[ACT_W-1]}}, x_a});
        b = $signed({{(T16_W-ACT_W){x_b[ACT_W-1]}}, x_b});
        c = $signed({{(T16_W-ACT_W){x_c[ACT_W-1]}}, x_c});
        d = $signed({{(T16_W-ACT_W){x_d[ACT_W-1]}}, x_d});

        // Shared pair sums/differences (4 adders)
        ab_p = a + b;
        ab_m = a - b;
        cd_p = c + d;
        cd_m = c - d;

        // Twist = 0: (1, +/-1, +/-1, +/-1) . x  (8 adders)
        t[0] = ab_p + cd_p;
        t[1] = ab_p + cd_m;
        t[2] = ab_p - cd_m;
        t[3] = ab_p - cd_p;
        t[4] = ab_m + cd_p;
        t[5] = ab_m + cd_m;
        t[6] = ab_m - cd_m;
        t[7] = ab_m - cd_p;

        // Twist = 1: beta * (1, +/-1, +/-1, +/-1) . x  (exact cancellation; 8 adders + <<1 wires)
        bd_p = b + d;
        bc_p = b + c;
        cb_m = c - b;
        db_m = d - b;
        ad_p = a + d;
        ac_p = a + c;
        ca_m = c - a;
        da_m = d - a;

        t[8]  = -(bd_p <<< 1);
        t[9]  = -(bc_p <<< 1);
        t[10] =  (cb_m <<< 1);
        t[11] =  (db_m <<< 1);
        t[12] = -(ad_p <<< 1);
        t[13] = -(ac_p <<< 1);
        t[14] =  (ca_m <<< 1);
        t[15] =  (da_m <<< 1);

        for (i = 0; i < 16; i = i + 1) begin
            t16_flat[i*T16_W +: T16_W] = t[i];
        end
    end

endmodule

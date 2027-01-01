// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon Code-to-Code Multiplier-Free Processing Element (`twindragon_coded_pe`)
//
// Realizes the exact `feldspar-refresh` code-to-code inner product (`gemv_coded`)
// for both:
//   - HAS_TAIL2 = 0 (T=0, 2.0 bits/weight): 1 lookup in shared 24x24x4-bit ROM
//   - HAS_TAIL2 = 1 (T=2, 3.0 bits/weight): 1 unit lookup (24x5b) + 1 digit-pair
//     lookup (32x4b) + 5-bit add
//
// Zero multipliers, zero DSP48E2, zero runtime activation ladder/table builder.
// Supports arbitrary chunk order (linear sequential memory streaming; no host
// octave-sorting or scratchpad planning required) and multi-term `fld_term`
// streams, with exact 64-bit signed accumulation matching `fld_symbol_dot2`.
//
// 2-stage pipeline (Stage 1: ROM select + sign + octave shift -> delta_q;
// Stage 2: exact 64-bit accumulation -> acc_out), sustaining 1 chunk (4 weights)
// per cycle at 250-400+ MHz.
// =============================================================================
`timescale 1ns/1ps

module twindragon_coded_pe #(
    parameter int HAS_TAIL2 = 0
) (
    input  logic                            clk,
    input  logic                            rst_n,
    input  logic                            acc_clr,
    input  logic                            acc_en,
    // Shared channel-broadcast coded activation row & metadata
    input  logic                            act_zero,
    input  logic                            act_sgn,
    input  logic [3:0]                      act_oct,   // 0..15
    input  logic [((HAS_TAIL2 != 0) ? 120 : 96)-1:0] an_row,  // 24 x signed {4,5}-bit
    input  logic [127:0]                    bn_row,    // 32 x signed 4-bit (T=2 only)
    // Per-lane weight code (8 bits for T=0, +4 bits digits for T=2)
    input  logic [1:0]                      w_oct,     // 0..3
    input  logic                            w_sgn,
    input  logic [4:0]                      w_col,     // 0..23 valid; 24..31 = ZERO
    input  logic [3:0]                      w_digits,  // {d1[1:0], d0[1:0]} (T=2 only)
    output logic signed [63:0]              acc_out
);

    localparam int VAL_W   = (HAS_TAIL2 != 0) ? 5 : 4;
    localparam int FINE_W  = VAL_W + 3;     // after 0..3 fine shift: 7b (T=0) or 8b (T=2)
    localparam int DELTA_W = VAL_W + 20;    // after 0..18 shift + <<1: 24b (T=0) or 25b (T=2)

    logic                      w_is_zero;
    logic                      is_zero;
    logic                      eff_sgn;
    logic [4:0]                tot_shift;
    logic signed [VAL_W-1:0]   val_s;
    logic signed [FINE_W-1:0]  val_fine;
    logic signed [DELTA_W-1:0] delta_c;

    // Stage 1 -> Stage 2 pipeline registers
    logic signed [DELTA_W-1:0] delta_q;
    logic                      delta_vld_q;
    logic signed [63:0]        delta_ext_q;

    assign w_is_zero = w_col[4] & w_col[3]; // w_col >= 24
    assign is_zero   = act_zero | w_is_zero;
    assign eff_sgn   = act_sgn ^ w_sgn;
    assign tot_shift = {1'b0, act_oct} + {3'b000, w_oct}; // 0..18

    generate
        if (HAS_TAIL2 == 0) begin : gen_t0
            logic signed [3:0] an_arr [0:23];
            logic signed [3:0] raw_a;
            logic              _unused_t0;
            integer idx_a;

            assign _unused_t0 = &{1'b0, bn_row, w_digits};

            always_comb begin
                for (idx_a = 0; idx_a < 24; idx_a = idx_a + 1) begin
                    an_arr[idx_a] = $signed(an_row[idx_a*4 +: 4]);
                end
                raw_a = (w_col < 5'd24) ? an_arr[w_col] : 4'sd0;
                val_s = is_zero ? 4'sd0 : (eff_sgn ? -raw_a : raw_a);
            end
        end else begin : gen_t2
            logic signed [4:0] an_arr [0:23];
            logic signed [3:0] bn_arr [0:31];
            logic signed [4:0] raw_a, a_s;
            logic signed [3:0] raw_b, b_s;
            logic              w_twist;
            logic [4:0]        b_idx;
            integer idx_a, idx_b;

            always_comb begin
                for (idx_a = 0; idx_a < 24; idx_a = idx_a + 1) begin
                    an_arr[idx_a] = $signed(an_row[idx_a*5 +: 5]);
                end
                for (idx_b = 0; idx_b < 32; idx_b = idx_b + 1) begin
                    bn_arr[idx_b] = $signed(bn_row[idx_b*4 +: 4]);
                end
                raw_a   = (w_col < 5'd24) ? an_arr[w_col] : 5'sd0;
                a_s     = eff_sgn ? -raw_a : raw_a;
                w_twist = (w_col >= 5'd12);
                b_idx   = {w_twist, w_digits};
                raw_b   = bn_arr[b_idx];
                b_s     = act_sgn ? -raw_b : raw_b;
                val_s   = is_zero ? 5'sd0 : ($signed(a_s) + $signed({b_s[3], b_s}));
            end
        end
    endgenerate

    // Explicit 2-stage shift: fine (0..3) then coarse nibble placement (0,4,8,12,16) + <<1
    always_comb begin
        case (tot_shift[1:0])
            2'd0:    val_fine = $signed({{3{val_s[VAL_W-1]}}, val_s});
            2'd1:    val_fine = $signed({{2{val_s[VAL_W-1]}}, val_s, 1'b0});
            2'd2:    val_fine = $signed({{1{val_s[VAL_W-1]}}, val_s, 2'b00});
            default: val_fine = $signed({val_s, 3'b000});
        endcase

        case (tot_shift[4:2])
            3'd0:    delta_c = $signed({{(DELTA_W-FINE_W-1){val_fine[FINE_W-1]}},  val_fine, 1'b0});
            3'd1:    delta_c = $signed({{(DELTA_W-FINE_W-5){val_fine[FINE_W-1]}},  val_fine, 5'b0});
            3'd2:    delta_c = $signed({{(DELTA_W-FINE_W-9){val_fine[FINE_W-1]}},  val_fine, 9'b0});
            3'd3:    delta_c = $signed({{(DELTA_W-FINE_W-13){val_fine[FINE_W-1]}}, val_fine, 13'b0});
            default: delta_c = $signed({val_fine, 17'b0}); // tot_shift[4:2] == 4 (shift 16..18)
        endcase

        delta_ext_q = $signed({{(64-DELTA_W){delta_q[DELTA_W-1]}}, delta_q});
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            delta_vld_q <= 1'b0;
            delta_q     <= '0;
            acc_out     <= 64'sd0;
        end else if (acc_clr) begin
            delta_vld_q <= 1'b0;
            delta_q     <= '0;
            acc_out     <= 64'sd0;
        end else begin
            delta_vld_q <= acc_en;
            if (acc_en) begin
                delta_q <= delta_c;
            end
            if (delta_vld_q) begin
                acc_out <= acc_out + delta_ext_q;
            end
        end
    end

endmodule

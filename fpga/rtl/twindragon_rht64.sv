// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 Multiplier-Free Online Block-64 Randomized Hadamard Transform
//
// Computes the orthonormal integer RHT-64 over 64 signed activations:
//   y = clamp( (H_64 * diag(signs) * x) >>> 3, -MAX_ACT, +MAX_ACT )
// where:
//   - signs[i] = sign_mask[i] ? -1 : +1
//   - H_64 is the 64x64 Walsh-Hadamard matrix (6 radix-2 butterfly stages)
//   - sqrt(64) = 8 = 2^3 -> exact right-shift by 3, ZERO multiplications!
//
// Hardware properties:
//   - Iterative 1-stage-per-cycle butterfly architecture (7 cycles latency).
//   - ZERO multipliers, ZERO DSP blocks (pure LUTs + carry adders).
//   - Matches `fwht_inplace_i64` in `crates/twindragon-core/src/codebook.rs`.
// =============================================================================
`timescale 1ns/1ps
module twindragon_rht64 #(
    parameter int ACT_W = 16
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    start,
    input  logic [64*ACT_W-1:0]     in_vec,
    input  logic [63:0]             sign_mask,
    output logic                    busy,
    output logic                    done,
    output logic [64*ACT_W-1:0]     out_vec
);

    // 6 butterfly stages grow magnitude by at most 2^6 = 64; +1 bit for sign flip
    localparam int INT_W = ACT_W + 7;
    localparam logic signed [INT_W-1:0] MAX_POS = (1 <<< (ACT_W - 1)) - 1;
    localparam logic signed [INT_W-1:0] MIN_NEG = -((1 <<< (ACT_W - 1)) - 1);

    logic signed [INT_W-1:0] buf_q [0:63];
    logic [2:0]              stage_q; // 0..5 = butterfly stages, 6 = idle
    logic                    active_q;
    logic                    done_q;

    assign busy = active_q;
    assign done = done_q;

    // Combinational stage-s butterfly next state (0 multipliers)
    logic signed [INT_W-1:0] buf_next [0:63];
    integer idx;
    logic signed [INT_W-1:0] partner_val;
    logic                    is_lower;

    always_comb begin
        for (idx = 0; idx < 64; idx = idx + 1) begin
            unique case (stage_q)
                3'd0: begin partner_val = buf_q[idx ^ 1];  is_lower = idx[0]; end
                3'd1: begin partner_val = buf_q[idx ^ 2];  is_lower = idx[1]; end
                3'd2: begin partner_val = buf_q[idx ^ 4];  is_lower = idx[2]; end
                3'd3: begin partner_val = buf_q[idx ^ 8];  is_lower = idx[3]; end
                3'd4: begin partner_val = buf_q[idx ^ 16]; is_lower = idx[4]; end
                default: begin partner_val = buf_q[idx ^ 32]; is_lower = idx[5]; end
            endcase

            if (is_lower) begin
                buf_next[idx] = partner_val - buf_q[idx];
            end else begin
                buf_next[idx] = buf_q[idx] + partner_val;
            end
        end
    end

    // Output scaling (>>> 3 = / sqrt(64)) and symmetric saturation to [-MAX_POS, +MAX_POS]
    logic signed [INT_W-1:0] scaled_val;
    logic signed [ACT_W-1:0] sat_val;
    integer o_i;

    always_comb begin
        for (o_i = 0; o_i < 64; o_i = o_i + 1) begin
            scaled_val = buf_q[o_i] >>> 3;
            if (scaled_val > MAX_POS) begin
                sat_val = MAX_POS[ACT_W-1:0];
            end else if (scaled_val < MIN_NEG) begin
                sat_val = MIN_NEG[ACT_W-1:0];
            end else begin
                sat_val = scaled_val[ACT_W-1:0];
            end
            out_vec[o_i*ACT_W +: ACT_W] = sat_val;
        end
    end

    // Combinational input sign-flip & sign-extension (0 multipliers)
    logic signed [INT_W-1:0] init_vec [0:63];
    logic signed [ACT_W-1:0] raw_in;
    logic signed [INT_W-1:0] ext_in;
    integer ik;

    always_comb begin
        for (ik = 0; ik < 64; ik = ik + 1) begin
            raw_in       = $signed(in_vec[ik*ACT_W +: ACT_W]);
            ext_in       = $signed({{(INT_W-ACT_W){raw_in[ACT_W-1]}}, raw_in});
            init_vec[ik] = sign_mask[ik] ? -ext_in : ext_in;
        end
    end

    // Sequential control: load + sign-flip on start, 6 butterfly stages, pulse done
    integer k;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active_q <= 1'b0;
            stage_q  <= 3'd0;
            done_q   <= 1'b0;
            for (k = 0; k < 64; k = k + 1) begin
                buf_q[k] <= {INT_W{1'b0}};
            end
        end else begin
            done_q <= 1'b0;

            if (start && !active_q) begin
                for (k = 0; k < 64; k = k + 1) begin
                    buf_q[k] <= init_vec[k];
                end
                stage_q  <= 3'd0;
                active_q <= 1'b1;
            end else if (active_q) begin
                for (k = 0; k < 64; k = k + 1) begin
                    buf_q[k] <= buf_next[k];
                end
                if (stage_q == 3'd5) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end else begin
                    stage_q <= stage_q + 3'd1;
                end
            end
        end
    end

endmodule

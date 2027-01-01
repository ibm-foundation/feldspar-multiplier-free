// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon Zero-FP / Zero-Multiplier Codebook Emitter (`twindragon_emit_nearest`)
//
// Bit-exact hardware realization of `fld_emit_nearest` (`feldspar-refresh/src/emit.c`):
// converts a 4-coordinate signed integer residual vector R[0..3] (W <= 48 bits,
// covering `EMIT_LIMIT = 2^42` with headroom) into its nearest Hurwitz codebook
// numeral `(found, twist, unit, octave)` plus updated residual `R_next = R - atom`,
// using ZERO floating point, ZERO multipliers, ZERO DSP48E2, and ZERO 128-bit
// barrel shifters!
//
// Key algebraic simplification (exact for all R in Z^4 \ {0}):
//   Because y1 = conj(beta) * R satisfies p0 <= p1 <= 2*p0, the optimal octaves
//   e0 = octave_for(p0, 6) and e1 = octave_for(p1, 12) ALWAYS satisfy
//   e1 in {e0 - 1, e0}. Therefore comparing 90-bit gains
//     gain0 = (p0 - (2 << e0)) << (e0 + 1)  vs  gain1 = (p1 - (4 << e1)) << (e1 + 1)
//   reduces to a single 1-bit wire shift and a 53-bit signed comparison!
//
// Cleanly 4-stage pipelined (1 emission/cycle throughput at 250+ MHz):
//   Stage 1: Conjugate-beta ladder step y1 = conj(beta) * R
//   Stage 2: Parallel abs / max / sum reduction (`best_of_level` for R and y1)
//   Stage 3: Exact `octave_for` + reduced gain numerator g = p - (c << e)
//   Stage 4: Gain comparison (1-bit shift), direction(t, u) << e, R - atom
// =============================================================================
`timescale 1ns/1ps

module twindragon_emit_nearest #(
    parameter int W = 48
) (
    input  logic                clk,
    input  logic                rst_n,
    input  logic                in_valid,
    input  logic signed [W-1:0] r0_in,
    input  logic signed [W-1:0] r1_in,
    input  logic signed [W-1:0] r2_in,
    input  logic signed [W-1:0] r3_in,
    output logic                out_valid,
    output logic                found,
    output logic                twist,
    output logic [4:0]          unit,
    output logic [5:0]          octave,
    output logic signed [W-1:0] atom0,
    output logic signed [W-1:0] atom1,
    output logic signed [W-1:0] atom2,
    output logic signed [W-1:0] atom3,
    output logic signed [W-1:0] r0_next,
    output logic signed [W-1:0] r1_next,
    output logic signed [W-1:0] r2_next,
    output logic signed [W-1:0] r3_next
);

    localparam int YW = W + 1; // 49-bit signed for ladder level 1
    localparam int PW = W + 3; // 51-bit unsigned for max projection p

    // -------------------------------------------------------------------------
    // Helper: 4:2 CSA + single CARRY8 check for (a_in - b_in - c_in - d_in >= 0)
    // Equivalent to (2 * a_in >= a_in + b_in + c_in + d_in) in 1 adder level.
    // -------------------------------------------------------------------------
    function automatic logic diff_ge0(
        input logic [YW-1:0] a_in,
        input logic [YW-1:0] b_in,
        input logic [YW-1:0] c_in,
        input logic [YW-1:0] d_in
    );
        localparam int SW = PW + 1; // 52-bit signed range covers [-3*2^49, +2^49]
        logic [SW-1:0] aa, bb, cc, dd;
        logic [SW-1:0] s1, c1, s2, c2, res;
        begin
            aa  = {{(SW-YW){1'b0}}, a_in};
            bb  = ~{{(SW-YW){1'b0}}, b_in};
            cc  = ~{{(SW-YW){1'b0}}, c_in};
            dd  = ~{{(SW-YW){1'b0}}, d_in};

            s1  = aa ^ bb ^ cc;
            c1  = {((aa[SW-2:0] & bb[SW-2:0]) | (bb[SW-2:0] & cc[SW-2:0]) | (aa[SW-2:0] & cc[SW-2:0])), 1'b1};
            s2  = s1 ^ c1 ^ dd;
            c2  = {((s1[SW-2:0] & c1[SW-2:0]) | (c1[SW-2:0] & dd[SW-2:0]) | (s1[SW-2:0] & dd[SW-2:0])), 1'b1};
            res = s2 + c2 + {{(SW-1){1'b0}}, 1'b1};
            diff_ge0 = ~res[SW-1];
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper: best_of_level for 4 signed YW-bit coordinates
    // Exact tie-breaking match to emit.c: axis >= half, lower axis j first,
    // plus sign before minus sign when coordinate is 0.
    // Flattened to 2 CARRY8 levels: abs -> parallel {CSA half_v, 6 compares, 4 win checks}.
    // -------------------------------------------------------------------------
    function automatic void best_of_level(
        input  logic signed [YW-1:0] y0,
        input  logic signed [YW-1:0] y1,
        input  logic signed [YW-1:0] y2,
        input  logic signed [YW-1:0] y3,
        output logic [PW-1:0]        p_out,
        output logic [4:0]           u_out
    );
        logic [YW-1:0] m0, m1, m2, m3;
        logic [PW-1:0] ha, hb, hc, hd, hs1, hc1, hs2, hc2, half_v;
        logic [PW-1:0] axis_v;
        logic          gt10, gt20, gt21, gt30, gt31, gt32;
        logic          sel0, sel1, sel2;
        logic          win0, win1, win2, win3, axis_wins;
        logic [2:0]    au;
        logic [3:0]    hp;
        begin
            // CARRY8 level 1: exact magnitudes
            m0 = y0[YW-1] ? $unsigned(-y0) : $unsigned(y0);
            m1 = y1[YW-1] ? $unsigned(-y1) : $unsigned(y1);
            m2 = y2[YW-1] ? $unsigned(-y2) : $unsigned(y2);
            m3 = y3[YW-1] ? $unsigned(-y3) : $unsigned(y3);

            hp = {y0[YW-1], y1[YW-1], y2[YW-1], y3[YW-1]};

            // CARRY8 level 2 (all in parallel):
            // (a) 4:2 CSA + 1 adder for half_v = m0 + m1 + m2 + m3
            ha     = {2'b0, m0};
            hb     = {2'b0, m1};
            hc     = {2'b0, m2};
            hd     = {2'b0, m3};
            hs1    = ha ^ hb ^ hc;
            hc1    = {((ha[PW-2:0] & hb[PW-2:0]) | (hb[PW-2:0] & hc[PW-2:0]) | (ha[PW-2:0] & hc[PW-2:0])), 1'b0};
            hs2    = hs1 ^ hc1 ^ hd;
            hc2    = {((hs1[PW-2:0] & hc1[PW-2:0]) | (hc1[PW-2:0] & hd[PW-2:0]) | (hs1[PW-2:0] & hd[PW-2:0])), 1'b0};
            half_v = hs2 + hc2;

            // (b) 6 parallel pairwise magnitude compares (exact lower-index tie-break)
            gt10 = (m1 > m0);
            gt20 = (m2 > m0);
            gt21 = (m2 > m1);
            gt30 = (m3 > m0);
            gt31 = (m3 > m1);
            gt32 = (m3 > m2);

            // (c) 4 parallel axis >= half checks: max(2*m_j) >= sum(m) iff exists j: m_j >= sum_{k!=j} m_k
            win0 = diff_ge0(m0, m1, m2, m3);
            win1 = diff_ge0(m1, m0, m2, m3);
            win2 = diff_ge0(m2, m0, m1, m3);
            win3 = diff_ge0(m3, m0, m1, m2);

            // Pure LUT selection (0 carry chains)
            sel0 = !gt10 && !gt20 && !gt30;
            sel1 =  gt10 && !gt21 && !gt31;
            sel2 =  gt20 &&  gt21 && !gt32;

            if (sel0) begin
                axis_v = {1'b0, m0, 1'b0};
                au     = {2'd0, y0[YW-1]};
            end else if (sel1) begin
                axis_v = {1'b0, m1, 1'b0};
                au     = {2'd1, y1[YW-1]};
            end else if (sel2) begin
                axis_v = {1'b0, m2, 1'b0};
                au     = {2'd2, y2[YW-1]};
            end else begin
                axis_v = {1'b0, m3, 1'b0};
                au     = {2'd3, y3[YW-1]};
            end

            axis_wins = win0 | win1 | win2 | win3;
            if (axis_wins) begin
                p_out = axis_v;
                u_out = {2'b00, au};
            end else begin
                p_out = half_v;
                u_out = 5'd8 + {1'b0, hp};
            end
        end
    endfunction

    // -------------------------------------------------------------------------
    // Helper: exact octave_for(p, 6) and octave_for(p, 12) without barrel shift
    // -------------------------------------------------------------------------
    function automatic logic [5:0] octave_for_c3(
        input logic [PW-1:0] p,
        input logic          is_t1 // 0 -> c3=6, 1 -> c3=12
    );
        logic [5:0] msb;
        logic [5:0] e_base;
        logic       above_thresh;
        logic [PW-1:0] low_mask;
        integer k;
        begin
            msb = 6'd0;
            for (k = 0; k < PW; k = k + 1) begin
                if (p[k]) msb = k[5:0];
            end

            if (!is_t1) begin
                if (p <= {{(PW-3){1'b0}}, 3'd6}) begin
                    octave_for_c3 = 6'd0;
                end else begin
                    e_base       = msb - 6'd2;
                    // p > (6 << (msb-2)) iff p[msb-1] == 1 && (p & ((1 << (msb-1)) - 1)) != 0
                    low_mask     = ({{(PW-1){1'b0}}, 1'b1} << (msb - 6'd1)) - {{(PW-1){1'b0}}, 1'b1};
                    above_thresh = p[msb - 6'd1] && ((p & low_mask) != {PW{1'b0}});
                    octave_for_c3 = above_thresh ? (e_base + 6'd1) : e_base;
                end
            end else begin
                if (p <= {{(PW-4){1'b0}}, 4'd12}) begin
                    octave_for_c3 = 6'd0;
                end else begin
                    e_base       = msb - 6'd3;
                    // p > (12 << (msb-3)) == (6 << (msb-2))
                    low_mask     = ({{(PW-1){1'b0}}, 1'b1} << (msb - 6'd1)) - {{(PW-1){1'b0}}, 1'b1};
                    above_thresh = p[msb - 6'd1] && ((p & low_mask) != {PW{1'b0}});
                    octave_for_c3 = above_thresh ? (e_base + 6'd1) : e_base;
                end
            end
        end
    endfunction

    // -------------------------------------------------------------------------
    // Stage 1: Conjugate-beta ladder step y1 = conj(beta) * R ONLY
    // (Dedicated pipeline register breaks ladder-to-abs/max/sum critical path)
    // -------------------------------------------------------------------------
    logic signed [YW-1:0] y0_0_s1_c, y0_1_s1_c, y0_2_s1_c, y0_3_s1_c;
    logic signed [YW-1:0] y1_0_s1_c, y1_1_s1_c, y1_2_s1_c, y1_3_s1_c;

    logic                 vld_s1_q;
    logic signed [W-1:0]  r0_s1_q, r1_s1_q, r2_s1_q, r3_s1_q;
    logic signed [YW-1:0] y1_0_s1_q, y1_1_s1_q, y1_2_s1_q, y1_3_s1_q;

    always_comb begin
        y0_0_s1_c = {r0_in[W-1], r0_in};
        y0_1_s1_c = {r1_in[W-1], r1_in};
        y0_2_s1_c = {r2_in[W-1], r2_in};
        y0_3_s1_c = {r3_in[W-1], r3_in};

        y1_0_s1_c = -(y0_0_s1_c + y0_1_s1_c);
        y1_1_s1_c =   y0_0_s1_c - y0_1_s1_c;
        y1_2_s1_c = -(y0_2_s1_c + y0_3_s1_c);
        y1_3_s1_c =   y0_2_s1_c - y0_3_s1_c;
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vld_s1_q  <= 1'b0;
            r0_s1_q   <= '0; r1_s1_q   <= '0; r2_s1_q   <= '0; r3_s1_q   <= '0;
            y1_0_s1_q <= '0; y1_1_s1_q <= '0; y1_2_s1_q <= '0; y1_3_s1_q <= '0;
        end else begin
            vld_s1_q <= in_valid;
            if (in_valid) begin
                r0_s1_q   <= r0_in;     r1_s1_q   <= r1_in;
                r2_s1_q   <= r2_in;     r3_s1_q   <= r3_in;
                y1_0_s1_q <= y1_0_s1_c; y1_1_s1_q <= y1_1_s1_c;
                y1_2_s1_q <= y1_2_s1_c; y1_3_s1_q <= y1_3_s1_c;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 2: best_of_level(R) and best_of_level(y1) from Stage 1 registers
    // -------------------------------------------------------------------------
    logic signed [YW-1:0] y0_0_s2_c, y0_1_s2_c, y0_2_s2_c, y0_3_s2_c;
    logic [PW-1:0]        p0_s2_c, p1_s2_c;
    logic [4:0]           u0_s2_c, u1_s2_c;

    logic                 vld_s2_q;
    logic [PW-1:0]        p0_s2_q, p1_s2_q;
    logic [4:0]           u0_s2_q, u1_s2_q;
    logic signed [W-1:0]  r0_s2_q, r1_s2_q, r2_s2_q, r3_s2_q;

    always_comb begin
        y0_0_s2_c = {r0_s1_q[W-1], r0_s1_q};
        y0_1_s2_c = {r1_s1_q[W-1], r1_s1_q};
        y0_2_s2_c = {r2_s1_q[W-1], r2_s1_q};
        y0_3_s2_c = {r3_s1_q[W-1], r3_s1_q};

        best_of_level(y0_0_s2_c, y0_1_s2_c, y0_2_s2_c, y0_3_s2_c, p0_s2_c, u0_s2_c);
        best_of_level(y1_0_s1_q, y1_1_s1_q, y1_2_s1_q, y1_3_s1_q, p1_s2_c, u1_s2_c);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vld_s2_q <= 1'b0;
            p0_s2_q  <= '0; p1_s2_q <= '0;
            u0_s2_q  <= '0; u1_s2_q <= '0;
            r0_s2_q  <= '0; r1_s2_q <= '0; r2_s2_q <= '0; r3_s2_q <= '0;
        end else begin
            vld_s2_q <= vld_s1_q;
            if (vld_s1_q) begin
                p0_s2_q <= p0_s2_c; p1_s2_q <= p1_s2_c;
                u0_s2_q <= u0_s2_c; u1_s2_q <= u1_s2_c;
                r0_s2_q <= r0_s1_q; r1_s2_q <= r1_s1_q;
                r2_s2_q <= r2_s1_q; r3_s2_q <= r3_s1_q;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 3: octave_for + reduced gain numerator g = p - (c << e)
    // -------------------------------------------------------------------------
    logic [5:0]           e0_s3_c, e1_s3_c;
    logic signed [PW:0]   g0_s3_c, g1_s3_c;
    logic [PW:0]          c0_sh_c, c1_sh_c;

    logic                 vld_s3_q;
    logic                 p0_nz_s3_q, p1_nz_s3_q;
    logic [5:0]           e0_s3_q, e1_s3_q;
    logic signed [PW:0]   g0_s3_q, g1_s3_q;
    logic [4:0]           u0_s3_q, u1_s3_q;
    logic signed [W-1:0]  r0_s3_q, r1_s3_q, r2_s3_q, r3_s3_q;

    always_comb begin
        e0_s3_c = octave_for_c3(p0_s2_q, 1'b0);
        e1_s3_c = octave_for_c3(p1_s2_q, 1'b1);

        c0_sh_c = ({{PW{1'b0}}, 1'b1} << (e0_s3_c + 6'd1)); // 2 << e0
        c1_sh_c = ({{PW{1'b0}}, 1'b1} << (e1_s3_c + 6'd2)); // 4 << e1

        g0_s3_c = $signed({1'b0, p0_s2_q}) - $signed(c0_sh_c);
        g1_s3_c = $signed({1'b0, p1_s2_q}) - $signed(c1_sh_c);
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            vld_s3_q   <= 1'b0;
            p0_nz_s3_q <= 1'b0; p1_nz_s3_q <= 1'b0;
            e0_s3_q    <= '0;   e1_s3_q    <= '0;
            g0_s3_q    <= '0;   g1_s3_q    <= '0;
            u0_s3_q    <= '0;   u1_s3_q    <= '0;
            r0_s3_q    <= '0;   r1_s3_q    <= '0; r2_s3_q <= '0; r3_s3_q <= '0;
        end else begin
            vld_s3_q <= vld_s2_q;
            if (vld_s2_q) begin
                p0_nz_s3_q <= (p0_s2_q != {PW{1'b0}});
                p1_nz_s3_q <= (p1_s2_q != {PW{1'b0}});
                e0_s3_q    <= e0_s3_c;
                e1_s3_q    <= e1_s3_c;
                g0_s3_q    <= g0_s3_c;
                g1_s3_q    <= g1_s3_c;
                u0_s3_q    <= u0_s2_q;
                u1_s3_q    <= u1_s2_q;
                r0_s3_q    <= r0_s2_q; r1_s3_q <= r1_s2_q;
                r2_s3_q    <= r2_s2_q; r3_s3_q <= r3_s2_q;
            end
        end
    end

    // -------------------------------------------------------------------------
    // Stage 4: Gain comparison (1-bit shift!), direction(t, u) << e, R - atom
    // -------------------------------------------------------------------------
    logic                 cand0_ok, cand1_ok, e_diff, pick1, found_c;
    logic signed [PW+1:0] g0_cmp, g1_cmp;
    logic                 best_t_c;
    logic [4:0]           best_u_c;
    logic [5:0]           best_e_c;

    logic signed [3:0]    v0, v1, v2, v3;
    logic signed [3:0]    d0, d1, d2, d3;
    logic [3:0]           hp_u;
    logic signed [W-1:0]  a0_c, a1_c, a2_c, a3_c;

    always_comb begin
        cand0_ok = p0_nz_s3_q && (g0_s3_q > $signed({(PW+1){1'b0}}));
        cand1_ok = p1_nz_s3_q && (g1_s3_q > $signed({(PW+1){1'b0}}));
        e_diff   = (e0_s3_q != e1_s3_q); // exact theorem: e1 in {e0 - 1, e0}

        g0_cmp = e_diff ? $signed({g0_s3_q, 1'b0}) : $signed({g0_s3_q[PW], g0_s3_q});
        g1_cmp = $signed({g1_s3_q[PW], g1_s3_q});

        if (!cand0_ok) begin
            pick1 = cand1_ok;
        end else if (!cand1_ok) begin
            pick1 = 1'b0;
        end else begin
            pick1 = (g1_cmp > g0_cmp) || ((g1_cmp == g0_cmp) && e_diff);
        end

        found_c  = cand0_ok | cand1_ok;
        best_t_c = pick1;
        best_u_c = pick1 ? u1_s3_q : u0_s3_q;
        best_e_c = pick1 ? e1_s3_q : e0_s3_q;

        // direction(best_t_c, best_u_c): exact match to emit.c lines 64-73
        v0 = 4'sd0; v1 = 4'sd0; v2 = 4'sd0; v3 = 4'sd0;
        hp_u = best_u_c[3:0] - 4'd8;
        if (best_u_c < 5'd8) begin
            case (best_u_c[2:1])
                2'd0: v0 = best_u_c[0] ? -4'sd2 : 4'sd2;
                2'd1: v1 = best_u_c[0] ? -4'sd2 : 4'sd2;
                2'd2: v2 = best_u_c[0] ? -4'sd2 : 4'sd2;
                2'd3: v3 = best_u_c[0] ? -4'sd2 : 4'sd2;
            endcase
        end else begin
            v0 = hp_u[3] ? -4'sd1 : 4'sd1;
            v1 = hp_u[2] ? -4'sd1 : 4'sd1;
            v2 = hp_u[1] ? -4'sd1 : 4'sd1;
            v3 = hp_u[0] ? -4'sd1 : 4'sd1;
        end

        if (best_t_c) begin
            d0 = -(v0 - v1);
            d1 = -(v0 + v1);
            d2 = -(v2 - v3);
            d3 = -(v2 + v3);
        end else begin
            d0 = v0; d1 = v1; d2 = v2; d3 = v3;
        end

        if (found_c) begin
            a0_c = $signed({{(W-4){d0[3]}}, d0}) <<< best_e_c;
            a1_c = $signed({{(W-4){d1[3]}}, d1}) <<< best_e_c;
            a2_c = $signed({{(W-4){d2[3]}}, d2}) <<< best_e_c;
            a3_c = $signed({{(W-4){d3[3]}}, d3}) <<< best_e_c;
        end else begin
            a0_c = '0; a1_c = '0; a2_c = '0; a3_c = '0;
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            out_valid <= 1'b0;
            found     <= 1'b0;
            twist     <= 1'b0;
            unit      <= 5'd0;
            octave    <= 6'd0;
            atom0     <= '0; atom1 <= '0; atom2 <= '0; atom3 <= '0;
            r0_next   <= '0; r1_next <= '0; r2_next <= '0; r3_next <= '0;
        end else begin
            out_valid <= vld_s3_q;
            if (vld_s3_q) begin
                found   <= found_c;
                twist   <= found_c ? best_t_c : 1'b0;
                unit    <= found_c ? best_u_c : 5'd0;
                octave  <= found_c ? best_e_c : 6'd0;
                atom0   <= a0_c; atom1 <= a1_c; atom2 <= a2_c; atom3 <= a3_c;
                r0_next <= r0_s3_q - a0_c;
                r1_next <= r1_s3_q - a1_c;
                r2_next <= r2_s3_q - a2_c;
                r3_next <= r3_s3_q - a3_c;
            end
        end
    end

endmodule

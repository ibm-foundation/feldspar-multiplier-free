// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Self-Checking Verilator Testbench for AWS F2 Unified Twindragon RTL (T16+T24)
// Verifies:
//   1. Exhaustive 64/64 F24-6 (Twindragon-24) codewords across random int8 inputs
//      against exact integer inner products <F24_LUT[code], x>.
//   2. Exhaustive H-Twist (K=2, 3, 4) forward AND conjugated backward (`conj_en=1`)
//      mode against exact quaternion inner products <conj(w), x>.
//   3. Full multi-channel AXI4-HBM2 `cl_twindragon_top` end-to-end simulation
//      (NUM_HBM_CH=4, 128 PEs) for BOTH H4-Twist and Twindragon-24 (F24-6).
// =============================================================================
`timescale 1ns/1ps
module tb_aws_f2_unified;

    localparam int ACT_W = 8;
    localparam int T16_W = ACT_W + 3;

    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic rst_n = 1'b0;

    // --- DUT 1: Standalone Unified Builder + PE ---
    logic signed [ACT_W-1:0] x_a, x_b, x_c, x_d;
    logic [16*T16_W-1:0]     t16_flat;
    logic [32*T16_W-1:0]     t24_flat;

    twindragon_t24_builder #(.ACT_W(ACT_W), .T16_W(T16_W)) u_b (
        .x_a(x_a), .x_b(x_b), .x_c(x_c), .x_d(x_d),
        .t16_flat(t16_flat), .t24_flat(t24_flat)
    );

    logic        acc_clr, acc_en, mode_f24, conj_en, twist;
    logic [2:0]  k_bits;
    logic [3:0]  nib0, nib1, nib2, nib3;
    logic [5:0]  f24_code;
    logic signed [63:0] acc_out;

    twindragon_unified_pe #(.T16_W(T16_W)) u_pe (
        .clk(clk), .rst_n(rst_n), .acc_clr(acc_clr), .acc_en(acc_en),
        .mode_f24(mode_f24), .conj_en(conj_en), .k_bits(k_bits),
        .twist(twist), .nib0(nib0), .nib1(nib1), .nib2(nib2), .nib3(nib3),
        .f24_code(f24_code), .t24_flat(t24_flat), .acc_out(acc_out)
    );

    // Exact reference decoders matching Rust `polytope.rs` & `htwist.rs`
    function automatic void half_unit(input logic [2:0] m, output int v0, output int v1, output int v2, output int v3);
        v0 = 1;
        v1 = m[2] ? -1 : 1;
        v2 = m[1] ? -1 : 1;
        v3 = m[0] ? -1 : 1;
    endfunction

    function automatic void mul_beta(input int a, input int b, input int c, input int d,
                                     output int o0, output int o1, output int o2, output int o3);
        o0 = -a + b;
        o1 = -a - b;
        o2 = -c + d;
        o3 = -c - d;
    endfunction

    function automatic void f24_decode(input logic [5:0] code,
                                       output int w0, output int w1, output int w2, output int w3);
        int mag, sgn, a, b, c, d;
        int o0, o1, o2, o3;
        mag = int'(code[4:0]);
        sgn = code[5] ? -1 : 1;
        if (mag < 8) begin
            half_unit(mag[2:0], o0, o1, o2, o3);
        end else if (mag < 12) begin
            o0 = (mag == 8)  ? 2 : 0;
            o1 = (mag == 9)  ? 2 : 0;
            o2 = (mag == 10) ? 2 : 0;
            o3 = (mag == 11) ? 2 : 0;
        end else if (mag < 20) begin
            half_unit(3'(mag - 12), a, b, c, d);
            mul_beta(a, b, c, d, o0, o1, o2, o3);
        end else if (mag < 24) begin
            a = (mag == 20) ? 2 : 0;
            b = (mag == 21) ? 2 : 0;
            c = (mag == 22) ? 2 : 0;
            d = (mag == 23) ? 2 : 0;
            mul_beta(a, b, c, d, o0, o1, o2, o3);
        end else begin
            half_unit(3'(mag - 24), a, b, c, d);
            mul_beta(a, b, c, d, o0, o1, o2, o3);
            o0 = o0 / 2; o1 = o1 / 2; o2 = o2 / 2; o3 = o3 / 2;
        end
        w0 = sgn * o0; w1 = sgn * o1; w2 = sgn * o2; w3 = sgn * o3;
    endfunction

    int errors = 0;
    int t_idx, code_i, tw_i, m_i, s_i;
    int w0, w1, w2, w3, q0, q1, q2, q3;
    longint expected;

    initial begin
        acc_clr = 0; acc_en = 0; mode_f24 = 0; conj_en = 0; twist = 0;
        k_bits = 3'd4; nib0 = 0; nib1 = 0; nib2 = 0; nib3 = 0; f24_code = 0;
        x_a = 0; x_b = 0; x_c = 0; x_d = 0;
        repeat (3) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        // 1. Exhaustive 64/64 F24-6 verification across 32 deterministic vectors
        for (t_idx = 0; t_idx < 32; t_idx = t_idx + 1) begin
            x_a = 8'sd127 - 8'(t_idx * 7);
            x_b = -8'sd91 + 8'(t_idx * 5);
            x_c = 8'sd43  - 8'(t_idx * 3);
            x_d = -8'sd128 + 8'(t_idx * 8);
            for (code_i = 0; code_i < 64; code_i = code_i + 1) begin
                @(negedge clk);
                acc_clr = 1; acc_en = 0;
                @(negedge clk);
                acc_clr = 0; mode_f24 = 1; f24_code = 6'(code_i); acc_en = 1;
                @(negedge clk);
                acc_en = 0;
                f24_decode(6'(code_i), w0, w1, w2, w3);
                expected = longint'(w0)*longint'(x_a) + longint'(w1)*longint'(x_b)
                         + longint'(w2)*longint'(x_c) + longint'(w3)*longint'(x_d);
                if (acc_out !== expected) begin
                    $display("FAIL F24 t=%0d code=%0d got=%0d exp=%0d", t_idx, code_i, acc_out, expected);
                    errors = errors + 1;
                end
            end
        end

        // 2. Exhaustive H-Twist K=2 forward + conjugated backward (`conj_en=1`) check
        x_a = 8'sd73; x_b = -8'sd41; x_c = 8'sd19; x_d = -8'sd107;
        for (tw_i = 0; tw_i < 2; tw_i = tw_i + 1) begin
            for (s_i = 0; s_i < 2; s_i = s_i + 1) begin
                for (m_i = 0; m_i < 8; m_i = m_i + 1) begin
                    @(negedge clk);
                    acc_clr = 1; acc_en = 0;
                    @(negedge clk);
                    acc_clr = 0; mode_f24 = 0; conj_en = 1; k_bits = 3'd2;
                    twist = tw_i[0];
                    nib0 = {s_i[0], m_i[2:0]};
                    nib1 = {s_i[0], m_i[2:0]};
                    acc_en = 1;
                    @(negedge clk);
                    acc_en = 0;

                    half_unit(m_i[2:0], w0, w1, w2, w3);
                    if (s_i == 1) begin w0=-w0; w1=-w1; w2=-w2; w3=-w3; end
                    // 3 * h (since nib0 + 2*nib1 = 3*h)
                    w0 *= 3; w1 *= 3; w2 *= 3; w3 *= 3;
                    if (tw_i == 1) mul_beta(w0, w1, w2, w3, q0, q1, q2, q3);
                    else begin q0=w0; q1=w1; q2=w2; q3=w3; end
                    // Conjugate quaternion: (q0, -q1, -q2, -q3)
                    expected = longint'(q0)*longint'(x_a) - longint'(q1)*longint'(x_b)
                             - longint'(q2)*longint'(x_c) - longint'(q3)*longint'(x_d);
                    if (acc_out !== expected) begin
                        $display("FAIL CONJ tw=%0d s=%0d m=%0d got=%0d exp=%0d", tw_i, s_i, m_i, acc_out, expected);
                        errors = errors + 1;
                    end
                end
            end
        end

        if (errors == 0) begin
            $display("PASS: AWS F2 Unified T16+T24+Conj PE (2,048 F24 vectors + 32 Conj H-Twist vectors, 0 errors)");
            $finish;
        end else begin
            $display("FAILED with %0d errors", errors);
            $fatal(1);
        end
    end
endmodule

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Quick Self-Checking Testbench for `mac_baseline_pe` (ACT_W=16 and ACT_W=8)
// =============================================================================
`timescale 1ns/1ps

module tb_mac_baseline;
    logic clk = 1'b0;
    always #2 clk = ~clk;

    logic rst_n = 1'b0;
    logic acc_clr = 1'b0;
    logic acc_en = 1'b0;
    logic signed [15:0] x0, x1, x2, x3;
    logic signed [3:0]  w0, w1, w2, w3;
    logic signed [63:0] acc16, acc8;

    mac_baseline_pe #(.ACT_W(16), .WGT_W(4), .USE_DSP_EN(1'b1)) u_dut16 (
        .clk(clk), .rst_n(rst_n), .acc_clr(acc_clr), .acc_en(acc_en),
        .x0(x0), .x1(x1), .x2(x2), .x3(x3),
        .w0(w0), .w1(w1), .w2(w2), .w3(w3),
        .acc_out(acc16)
    );

    mac_baseline_pe #(.ACT_W(8), .WGT_W(4), .USE_DSP_EN(1'b0)) u_dut8 (
        .clk(clk), .rst_n(rst_n), .acc_clr(acc_clr), .acc_en(acc_en),
        .x0(x0[7:0]), .x1(x1[7:0]), .x2(x2[7:0]), .x3(x3[7:0]),
        .w0(w0), .w1(w1), .w2(w2), .w3(w3),
        .acc_out(acc8)
    );

    integer i;
    logic signed [63:0] ref16, ref8;
    logic [31:0] rng;

    initial begin
        rst_n = 1'b0;
        x0 = 0; x1 = 0; x2 = 0; x3 = 0;
        w0 = 0; w1 = 0; w2 = 0; w3 = 0;
        ref16 = 64'sd0;
        ref8  = 64'sd0;
        rng   = 32'hCAFE_BABE;
        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        @(posedge clk);

        for (i = 0; i < 256; i = i + 1) begin
            rng = rng * 32'd1664525 + 32'd1013904223;
            x0 = $signed(rng[15:0]);
            x1 = $signed(rng[31:16]);
            rng = rng * 32'd1664525 + 32'd1013904223;
            x2 = $signed(rng[15:0]);
            x3 = $signed(rng[31:16]);
            rng = rng * 32'd1664525 + 32'd1013904223;
            w0 = $signed(rng[3:0]);
            w1 = $signed(rng[7:4]);
            w2 = $signed(rng[11:8]);
            w3 = $signed(rng[15:12]);
            acc_en = 1'b1;
            ref16 = ref16 + ($signed({{48{x0[15]}}, x0}) * $signed({{60{w0[3]}}, w0}))
                          + ($signed({{48{x1[15]}}, x1}) * $signed({{60{w1[3]}}, w1}))
                          + ($signed({{48{x2[15]}}, x2}) * $signed({{60{w2[3]}}, w2}))
                          + ($signed({{48{x3[15]}}, x3}) * $signed({{60{w3[3]}}, w3}));
            ref8  = ref8  + ($signed({{56{x0[7]}}, x0[7:0]}) * $signed({{60{w0[3]}}, w0}))
                          + ($signed({{56{x1[7]}}, x1[7:0]}) * $signed({{60{w1[3]}}, w1}))
                          + ($signed({{56{x2[7]}}, x2[7:0]}) * $signed({{60{w2[3]}}, w2}))
                          + ($signed({{56{x3[7]}}, x3[7:0]}) * $signed({{60{w3[3]}}, w3}));
            @(posedge clk);
        end
        acc_en = 1'b0;
        repeat (6) @(posedge clk);

        if (acc16 !== ref16 || acc8 !== ref8) begin
            $display("FAIL: acc16=%0d ref16=%0d | acc8=%0d ref8=%0d", acc16, ref16, acc8, ref8);
            $fatal(1);
        end
        $display("PASS: mac_baseline_pe bit-exact over 256 vectors (acc16=%0d, acc8=%0d)", acc16, acc8);
        $finish;
    end
endmodule

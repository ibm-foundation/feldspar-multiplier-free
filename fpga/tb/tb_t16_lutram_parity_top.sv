// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Side-by-Side Parity Wrapper: Default T16 Builder/PE vs RAM32X1D LUTRAM PE
//
// Instantiates three identical H-Twist compute lanes in lockstep:
//   1. Default fabric `twindragon_t16_builder` + `twindragon_htwist_pe`
//   2. Explicit Xilinx `RAM32X1D` LUTRAM (`USE_LUTRAM_T16 = 1`)
//   3. Behavioral distributed-RAM bank (`USE_LUTRAM_T16 = 0`)
// Verifies bit-exact parity for K in {2, 3, 4} and simultaneous ping-pong bank
// loading (writing `wr_bank = ~rd_bank` while computing on `rd_bank`).
// =============================================================================
`timescale 1ns/1ps

module tb_t16_lutram_parity_top #(
    parameter int ACT_W = 16
) (
    input  logic                    clk,
    input  logic                    rst_n,
    // Active chunk activations (used by default fabric builder on compute bank)
    input  logic signed [ACT_W-1:0] act_a,
    input  logic signed [ACT_W-1:0] act_b,
    input  logic signed [ACT_W-1:0] act_c,
    input  logic signed [ACT_W-1:0] act_d,
    // Loader activations (streamed into inactive bank `load_bank`)
    input  logic                    load_start,
    input  logic                    load_bank,
    input  logic signed [ACT_W-1:0] load_a,
    input  logic signed [ACT_W-1:0] load_b,
    input  logic signed [ACT_W-1:0] load_c,
    input  logic signed [ACT_W-1:0] load_d,
    output logic                    load_busy,
    output logic                    load_done,
    // Compute inputs (shared by all 3 PEs)
    input  logic                    rd_bank,
    input  logic                    acc_clr,
    input  logic                    acc_en,
    input  logic [2:0]              k_bits,
    input  logic                    twist,
    input  logic [3:0]              nib0,
    input  logic [3:0]              nib1,
    input  logic [3:0]              nib2,
    input  logic [3:0]              nib3,
    // Outputs for bit-exact parity comparison
    output logic signed [63:0]      acc_fabric,
    output logic signed [63:0]      acc_lutram,
    output logic signed [63:0]      acc_behav
);

    localparam int T16_W = ACT_W + 3;

    // 1. Default fabric T16 builder + PE
    logic [16*T16_W-1:0] t16_flat;

    twindragon_t16_builder #(
        .ACT_W (ACT_W),
        .T16_W (T16_W)
    ) u_ref_builder (
        .x_a      (act_a),
        .x_b      (act_b),
        .x_c      (act_c),
        .x_d      (act_d),
        .t16_flat (t16_flat)
    );

    twindragon_htwist_pe #(
        .T16_W (T16_W)
    ) u_ref_pe (
        .clk      (clk),
        .rst_n    (rst_n),
        .acc_clr  (acc_clr),
        .acc_en   (acc_en),
        .k_bits   (k_bits),
        .twist    (twist),
        .nib0     (nib0),
        .nib1     (nib1),
        .nib2     (nib2),
        .nib3     (nib3),
        .t16_flat (t16_flat),
        .acc_out  (acc_fabric)
    );

    // 2. Shared 16-cycle T16 -> LUTRAM loader
    logic                    wr_en;
    logic                    wr_bank;
    logic [3:0]              wr_addr;
    logic signed [T16_W-1:0] wr_data;

    twindragon_t16_lutram_loader #(
        .ACT_W (ACT_W),
        .T16_W (T16_W)
    ) u_loader (
        .clk        (clk),
        .rst_n      (rst_n),
        .load_start (load_start),
        .load_bank  (load_bank),
        .x_a        (load_a),
        .x_b        (load_b),
        .x_c        (load_c),
        .x_d        (load_d),
        .load_busy  (load_busy),
        .load_done  (load_done),
        .wr_en      (wr_en),
        .wr_bank    (wr_bank),
        .wr_addr    (wr_addr),
        .wr_data    (wr_data)
    );

    // 3. Explicit Xilinx RAM32X1D LUTRAM PE (USE_LUTRAM_T16 = 1)
    twindragon_htwist_pe_lutram #(
        .T16_W          (T16_W),
        .USE_LUTRAM_T16 (1)
    ) u_lutram_pe (
        .clk         (clk),
        .rst_n       (rst_n),
        .acc_clr     (acc_clr),
        .acc_en      (acc_en),
        .k_bits      (k_bits),
        .twist       (twist),
        .nib0        (nib0),
        .nib1        (nib1),
        .nib2        (nib2),
        .nib3        (nib3),
        .t16_wr_en   (wr_en),
        .t16_wr_bank (wr_bank),
        .t16_wr_addr (wr_addr),
        .t16_wr_data (wr_data),
        .t16_rd_bank (rd_bank),
        .acc_out     (acc_lutram)
    );

    // 4. Behavioral distributed-RAM PE (USE_LUTRAM_T16 = 0)
    twindragon_htwist_pe_lutram #(
        .T16_W          (T16_W),
        .USE_LUTRAM_T16 (0)
    ) u_behav_pe (
        .clk         (clk),
        .rst_n       (rst_n),
        .acc_clr     (acc_clr),
        .acc_en      (acc_en),
        .k_bits      (k_bits),
        .twist       (twist),
        .nib0        (nib0),
        .nib1        (nib1),
        .nib2        (nib2),
        .nib3        (nib3),
        .t16_wr_en   (wr_en),
        .t16_wr_bank (wr_bank),
        .t16_wr_addr (wr_addr),
        .t16_wr_data (wr_data),
        .t16_rd_bank (rd_bank),
        .acc_out     (acc_behav)
    );

endmodule

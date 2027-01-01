// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 Runtime-T16 (K=4) Distributed LUTRAM Storage (`RAM32X1D`)
//
// Provides explicit AMD/Xilinx UltraScale+ `RAM32X1D` (32x1 dual-port SLICEM
// distributed LUTRAM) storage for the 16-entry runtime H-Twist table `T16[0..15]`,
// replacing 4x 16:1 fabric mux trees per PE with ping-pong double-buffered
// 1W4R distributed LUTRAMs:
//   - Bank 0 (addr[4] == 0): entries 0..15  (twist=0: 0..7, twist=1: 8..15)
//   - Bank 1 (addr[4] == 1): entries 16..31 (next chunk loaded while reading Bank 0)
//
// Parameter-gated (`USE_LUTRAM_T16`):
//   - USE_LUTRAM_T16 = 1: instantiates 4 * T16_W explicit `RAM32X1D` primitives
//       (44x RAM32X1D for ACT_W=8 / T16_W=11; 76x RAM32X1D for ACT_W=16 / T16_W=19).
//       Vivado binds directly to native UltraScale+ SLICEM `RAM32X1D` cells;
//       simulation (Verilator / Icarus) uses the behavioral model under `ifndef SYNTHESIS`.
//   - USE_LUTRAM_T16 = 0: generic behavioral distributed-RAM array (0 vendor prims).
//
// Modules in this file:
//   1. `RAM32X1D`                    (`ifndef SYNTHESIS` behavioral model)
//   2. `twindragon_t16_lutram`       (ping-pong 1W4R T16 LUTRAM bank)
//   3. `twindragon_t16_lutram_loader` (shared 16-cycle T16 -> LUTRAM bank streamer)
//   4. `twindragon_htwist_pe_lutram` (K=2/3/4 H-Twist PE backed by `twindragon_t16_lutram`)
// =============================================================================
`timescale 1ns/1ps

// -----------------------------------------------------------------------------
// 1. Xilinx UltraScale+ RAM32X1D Behavioral Simulation Model
//    Guarded out during Vivado / Yosys synthesis (`SYNTHESIS`) or when Xilinx
//    UNISIM libraries (`XILINX_UNISIM`) are compiled directly.
// -----------------------------------------------------------------------------
`ifndef SYNTHESIS
`ifndef XILINX_UNISIM
/* verilator lint_off DECLFILENAME */
module RAM32X1D #(
    parameter logic [31:0] INIT             = 32'h00000000,
    parameter logic [0:0]  IS_WCLK_INVERTED = 1'b0
) (
    output logic DPO,
    output logic SPO,
    input  logic A0,
    input  logic A1,
    input  logic A2,
    input  logic A3,
    input  logic A4,
    input  logic D,
    input  logic DPRA0,
    input  logic DPRA1,
    input  logic DPRA2,
    input  logic DPRA3,
    input  logic DPRA4,
    input  logic WCLK,
    input  logic WE
);
    logic [31:0] mem = INIT;

    generate
        if (IS_WCLK_INVERTED) begin : gen_negedge
            always_ff @(negedge WCLK) begin
                if (WE) begin
                    mem[{A4, A3, A2, A1, A0}] <= D;
                end
            end
        end else begin : gen_posedge
            always_ff @(posedge WCLK) begin
                if (WE) begin
                    mem[{A4, A3, A2, A1, A0}] <= D;
                end
            end
        end
    endgenerate

    assign SPO = mem[{A4, A3, A2, A1, A0}];
    assign DPO = mem[{DPRA4, DPRA3, DPRA2, DPRA1, DPRA0}];
endmodule
/* verilator lint_on DECLFILENAME */
`endif
`endif

// -----------------------------------------------------------------------------
// 2. Ping-Pong 1W4R Runtime-T16 Distributed LUTRAM Table
// -----------------------------------------------------------------------------
module twindragon_t16_lutram #(
    parameter int T16_W          = 19,
    parameter int USE_LUTRAM_T16 = 1
) (
    input  logic                     clk,
    // Write port (writes 1 entry/cycle into inactive bank `wr_bank`)
    input  logic                     wr_en,
    input  logic                     wr_bank,
    input  logic [3:0]               wr_addr,
    input  logic signed [T16_W-1:0]  wr_data,
    // 4 independent simultaneous read ports from active bank `rd_bank` (K=4)
    input  logic                     rd_bank,
    input  logic [3:0]               rd_addr0,
    input  logic [3:0]               rd_addr1,
    input  logic [3:0]               rd_addr2,
    input  logic [3:0]               rd_addr3,
    output logic signed [T16_W-1:0]  rd_data0,
    output logic signed [T16_W-1:0]  rd_data1,
    output logic signed [T16_W-1:0]  rd_data2,
    output logic signed [T16_W-1:0]  rd_data3
);

    generate
        if (USE_LUTRAM_T16 != 0) begin : gen_ram32x1d
            genvar b;
            for (b = 0; b < T16_W; b = b + 1) begin : gen_bit
                /* verilator lint_off UNUSEDSIGNAL */
                logic spo0_unused, spo1_unused, spo2_unused, spo3_unused;
                /* verilator lint_on UNUSEDSIGNAL */

                RAM32X1D #(
                    .INIT             (32'h00000000),
                    .IS_WCLK_INVERTED (1'b0)
                ) u_ram_p0 (
                    .DPO   (rd_data0[b]),
                    .SPO   (spo0_unused),
                    .A0    (wr_addr[0]),
                    .A1    (wr_addr[1]),
                    .A2    (wr_addr[2]),
                    .A3    (wr_addr[3]),
                    .A4    (wr_bank),
                    .D     (wr_data[b]),
                    .DPRA0 (rd_addr0[0]),
                    .DPRA1 (rd_addr0[1]),
                    .DPRA2 (rd_addr0[2]),
                    .DPRA3 (rd_addr0[3]),
                    .DPRA4 (rd_bank),
                    .WCLK  (clk),
                    .WE    (wr_en)
                );

                RAM32X1D #(
                    .INIT             (32'h00000000),
                    .IS_WCLK_INVERTED (1'b0)
                ) u_ram_p1 (
                    .DPO   (rd_data1[b]),
                    .SPO   (spo1_unused),
                    .A0    (wr_addr[0]),
                    .A1    (wr_addr[1]),
                    .A2    (wr_addr[2]),
                    .A3    (wr_addr[3]),
                    .A4    (wr_bank),
                    .D     (wr_data[b]),
                    .DPRA0 (rd_addr1[0]),
                    .DPRA1 (rd_addr1[1]),
                    .DPRA2 (rd_addr1[2]),
                    .DPRA3 (rd_addr1[3]),
                    .DPRA4 (rd_bank),
                    .WCLK  (clk),
                    .WE    (wr_en)
                );

                RAM32X1D #(
                    .INIT             (32'h00000000),
                    .IS_WCLK_INVERTED (1'b0)
                ) u_ram_p2 (
                    .DPO   (rd_data2[b]),
                    .SPO   (spo2_unused),
                    .A0    (wr_addr[0]),
                    .A1    (wr_addr[1]),
                    .A2    (wr_addr[2]),
                    .A3    (wr_addr[3]),
                    .A4    (wr_bank),
                    .D     (wr_data[b]),
                    .DPRA0 (rd_addr2[0]),
                    .DPRA1 (rd_addr2[1]),
                    .DPRA2 (rd_addr2[2]),
                    .DPRA3 (rd_addr2[3]),
                    .DPRA4 (rd_bank),
                    .WCLK  (clk),
                    .WE    (wr_en)
                );

                RAM32X1D #(
                    .INIT             (32'h00000000),
                    .IS_WCLK_INVERTED (1'b0)
                ) u_ram_p3 (
                    .DPO   (rd_data3[b]),
                    .SPO   (spo3_unused),
                    .A0    (wr_addr[0]),
                    .A1    (wr_addr[1]),
                    .A2    (wr_addr[2]),
                    .A3    (wr_addr[3]),
                    .A4    (wr_bank),
                    .D     (wr_data[b]),
                    .DPRA0 (rd_addr3[0]),
                    .DPRA1 (rd_addr3[1]),
                    .DPRA2 (rd_addr3[2]),
                    .DPRA3 (rd_addr3[3]),
                    .DPRA4 (rd_bank),
                    .WCLK  (clk),
                    .WE    (wr_en)
                );
            end
        end else begin : gen_behavioral
            (* ram_style = "distributed" *)
            logic signed [T16_W-1:0] mem [0:31];

            always_ff @(posedge clk) begin
                if (wr_en) begin
                    mem[{wr_bank, wr_addr}] <= wr_data;
                end
            end

            assign rd_data0 = mem[{rd_bank, rd_addr0}];
            assign rd_data1 = mem[{rd_bank, rd_addr1}];
            assign rd_data2 = mem[{rd_bank, rd_addr2}];
            assign rd_data3 = mem[{rd_bank, rd_addr3}];
        end
    endgenerate

endmodule

// -----------------------------------------------------------------------------
// 3. Shared Runtime-T16 -> LUTRAM Bank Streamer (`twindragon_t16_lutram_loader`)
//    Instantiates one `twindragon_t16_builder`, latches `t16_flat` on `load_start`,
//    and streams all 16 entries (0..15) into `wr_bank` at 1 entry/cycle.
// -----------------------------------------------------------------------------
/* verilator lint_off DECLFILENAME */
module twindragon_t16_lutram_loader #(
    parameter int ACT_W = 16,
    parameter int T16_W = ACT_W + 3
) (
    input  logic                    clk,
    input  logic                    rst_n,
    input  logic                    load_start,
    input  logic                    load_bank,
    input  logic signed [ACT_W-1:0] x_a,
    input  logic signed [ACT_W-1:0] x_b,
    input  logic signed [ACT_W-1:0] x_c,
    input  logic signed [ACT_W-1:0] x_d,
    output logic                    load_busy,
    output logic                    load_done,
    output logic                    wr_en,
    output logic                    wr_bank,
    output logic [3:0]              wr_addr,
    output logic signed [T16_W-1:0] wr_data
);

    logic [16*T16_W-1:0]     t16_comb;
    logic signed [T16_W-1:0] t16_arr_q [0:15];
    logic                    active_q;
    logic                    bank_q;
    logic [3:0]              idx_q;
    logic                    done_q;
    integer                  i;

    twindragon_t16_builder #(
        .ACT_W (ACT_W),
        .T16_W (T16_W)
    ) u_t16_builder (
        .x_a      (x_a),
        .x_b      (x_b),
        .x_c      (x_c),
        .x_d      (x_d),
        .t16_flat (t16_comb)
    );

    assign load_busy = active_q;
    assign load_done = done_q;
    assign wr_en     = active_q;
    assign wr_bank   = bank_q;
    assign wr_addr   = idx_q;
    assign wr_data   = t16_arr_q[idx_q];

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            active_q <= 1'b0;
            bank_q   <= 1'b0;
            idx_q    <= 4'd0;
            done_q   <= 1'b0;
        end else begin
            done_q <= 1'b0;
            if (load_start && !active_q) begin
                active_q <= 1'b1;
                bank_q   <= load_bank;
                idx_q    <= 4'd0;
            end else if (active_q) begin
                if (idx_q == 4'd15) begin
                    active_q <= 1'b0;
                    done_q   <= 1'b1;
                end else begin
                    idx_q <= idx_q + 4'd1;
                end
            end
        end
    end

    always_ff @(posedge clk) begin
        if (load_start && !active_q) begin
            for (i = 0; i < 16; i = i + 1) begin
                t16_arr_q[i] <= $signed(t16_comb[i*T16_W +: T16_W]);
            end
        end
    end

endmodule

// -----------------------------------------------------------------------------
// 4. H-Twist Select-Add PE Backed by Ping-Pong `RAM32X1D` Runtime-T16 LUTRAM
//    Bit-exact drop-in compute semantics matching `twindragon_htwist_pe.sv`
//    for K in {2, 3, 4} (H2/H3/H4-Twist), 0 DSP48E2, 2-stage internal pipeline.
// -----------------------------------------------------------------------------
module twindragon_htwist_pe_lutram #(
    parameter int T16_W          = 19,
    parameter int USE_LUTRAM_T16 = 1
) (
    input  logic                     clk,
    input  logic                     rst_n,
    input  logic                     acc_clr,
    input  logic                     acc_en,
    input  logic [2:0]               k_bits,    // 2, 3, or 4
    input  logic                     twist,
    input  logic [3:0]               nib0,
    input  logic [3:0]               nib1,
    input  logic [3:0]               nib2,
    input  logic [3:0]               nib3,
    // Shared T16 LUTRAM write stream (from `twindragon_t16_lutram_loader`)
    input  logic                     t16_wr_en,
    input  logic                     t16_wr_bank,
    input  logic [3:0]               t16_wr_addr,
    input  logic signed [T16_W-1:0]  t16_wr_data,
    // Active read bank (ping-pong with `t16_wr_bank`)
    input  logic                     t16_rd_bank,
    output logic signed [63:0]       acc_out
);

    localparam int SGN_W   = T16_W + 1;
    localparam int DELTA_W = T16_W + 5;

    logic [3:0]                idx0, idx1, idx2, idx3;
    logic signed [T16_W-1:0]   raw0, raw1, raw2, raw3;
    logic signed [SGN_W-1:0]   ext0, ext1, ext2, ext3;
    logic signed [SGN_W-1:0]   inv0, inv1, inv2, inv3;
    logic                      k_ge3, k_ge4;
    logic                      s0, s1, s2, s3;
    logic signed [DELTA_W-1:0] t0, t1, t2, t3, bias3;
    logic signed [DELTA_W-1:0] sum01, sum23, delta_c;

    // Stage 1 -> Stage 2 pipeline register
    logic signed [DELTA_W-1:0] delta_q;
    logic                      delta_vld_q;
    logic signed [63:0]        delta_ext_q;

    assign idx0 = {twist, nib0[2:0]};
    assign idx1 = {twist, nib1[2:0]};
    assign idx2 = {twist, nib2[2:0]};
    assign idx3 = {twist, nib3[2:0]};

    twindragon_t16_lutram #(
        .T16_W          (T16_W),
        .USE_LUTRAM_T16 (USE_LUTRAM_T16)
    ) u_t16_lutram (
        .clk      (clk),
        .wr_en    (t16_wr_en),
        .wr_bank  (t16_wr_bank),
        .wr_addr  (t16_wr_addr),
        .wr_data  (t16_wr_data),
        .rd_bank  (t16_rd_bank),
        .rd_addr0 (idx0),
        .rd_addr1 (idx1),
        .rd_addr2 (idx2),
        .rd_addr3 (idx3),
        .rd_data0 (raw0),
        .rd_data1 (raw1),
        .rd_data2 (raw2),
        .rd_data3 (raw3)
    );

    always_comb begin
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

        // Exact same algebraic 2's-complement sign folding as `twindragon_htwist_pe`
        inv0 = s0 ? ~ext0 : ext0;
        inv1 = s1 ? ~ext1 : ext1;
        inv2 = k_ge3 ? (s2 ? ~ext2 : ext2) : $signed({SGN_W{1'b0}});
        inv3 = k_ge4 ? (s3 ? ~ext3 : ext3) : $signed({SGN_W{1'b0}});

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
/* verilator lint_on DECLFILENAME */

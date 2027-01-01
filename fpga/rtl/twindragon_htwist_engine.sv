// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 H-Twist 32-Lane Near-Memory Compute (NMC) Engine (v2)
//
// Features:
//   - Bit-exact H2-Twist (K=2), H3-Twist (K=3), H4-Twist (K=4) over the exact
//     Rust `HTwistBlockedMatrix` layout, returning exact `int64` outputs.
//   - On-chip Activation Scratchpad SRAM (`ACT_SRAM_LINES = 2^ACT_SRAM_ADDR_W`
//     64B cachelines): prefetches `x` ONCE per matvec so multi-block projections
//     never re-read activations from HDM (with automatic streaming fallback if
//     `chunks > ACT_SRAM_LINES * 8`).
//   - Optional on-chip multiplier-free Block-64 Randomized Hadamard Transform
//     (`twindragon_rht64`) transforming activations into the scratchpad on the fly.
//   - ZERO multipliers and ZERO DSPs anywhere in compute, RHT, or address gen.
// =============================================================================
`timescale 1ns/1ps
module twindragon_htwist_engine #(
    parameter int LINE_ADDR_W     = 12,
    parameter int ADDR_W          = 40,
    parameter int ACT_W           = 16,
    parameter int ACT_SRAM_ADDR_W = 8  // 256 lines = 16 KiB = 8,192 int16 activations
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Control & configuration (from CXL.io CSRs)
    input  logic                    start_pulse,
    input  logic                    perf_clr_pulse,
    input  logic [31:0]             cfg_rows,
    input  logic [31:0]             cfg_chunks,
    input  logic [2:0]              cfg_k_bits,
    input  logic                    cfg_rht_en,
    input  logic                    cfg_bypass_act_sram,
    input  logic [ADDR_W-1:0]       addr_nibs,
    input  logic [ADDR_W-1:0]       addr_twists,
    input  logic [ADDR_W-1:0]       addr_act,
    input  logic [ADDR_W-1:0]       addr_out,
    input  logic [ADDR_W-1:0]       addr_rht_signs,

    // Status & hardware performance counters (to CXL.io CSRs)
    output logic                    busy,
    output logic                    done_pulse,
    output logic                    err_invalid_cfg_pulse,
    output logic [31:0]             perf_nmc_cycles,
    output logic [31:0]             perf_nmc_rd_lines,
    output logic [31:0]             perf_nmc_wr_lines,

    // Local 512-bit (64B) HDM master interface (to cxl_hdm_arbiter)
    output logic                    mem_req_valid,
    input  logic                    mem_req_ready,
    output logic                    mem_req_we,
    output logic [LINE_ADDR_W-1:0]  mem_req_line_addr,
    output logic [511:0]            mem_req_wdata,
    output logic [63:0]             mem_req_wstrb,
    input  logic                    mem_rsp_valid,
    output logic                    mem_rsp_ready,
    input  logic [511:0]            mem_rsp_rdata
);

    localparam int LANES          = 32;
    localparam int T16_W          = ACT_W + 3;
    localparam int ACT_SRAM_LINES = (1 << ACT_SRAM_ADDR_W);

    // -------------------------------------------------------------------------
    // FSM States
    // -------------------------------------------------------------------------
    typedef enum logic [4:0] {
        S_IDLE           = 5'd0,
        S_PREF_ACT_REQ   = 5'd1,
        S_PREF_ACT_WAIT  = 5'd2,
        S_RHT_SIGN_REQ   = 5'd3,
        S_RHT_SIGN_WAIT  = 5'd4,
        S_RHT_L0_REQ     = 5'd5,
        S_RHT_L0_WAIT    = 5'd6,
        S_RHT_L1_REQ     = 5'd7,
        S_RHT_L1_WAIT    = 5'd8,
        S_RHT_START      = 5'd9,
        S_RHT_RUN        = 5'd10,
        S_RHT_WB1        = 5'd11,
        S_CLR_ACC        = 5'd12,
        S_CHUNK_FETCH    = 5'd13,
        S_WAIT_ACT       = 5'd14,
        S_WAIT_TW        = 5'd15,
        S_WAIT_N01       = 5'd16,
        S_FETCH_K3_P2    = 5'd17,
        S_WAIT_K3_P2     = 5'd18,
        S_COMPUTE        = 5'd19,
        S_WRITEBACK      = 5'd20,
        S_WRITEBACK_WAIT = 5'd21,
        S_DONE           = 5'd22,
        S_WAIT_ACT_SRAM  = 5'd23,
        S_ACC_DRAIN      = 5'd24
    } state_t;

    state_t state;

    // Latched job configuration
    logic [31:0]            rows_q;
    logic [31:0]            chunks_q;
    logic [31:0]            num_blocks_q;
    logic [31:0]            act_total_lines_q;
    logic [31:0]            rht_total_blks_q;
    logic [2:0]             k_bits_q;
    logic                   use_act_sram_q;
    logic [LINE_ADDR_W-1:0] base_nibs_line_q;
    logic [LINE_ADDR_W-1:0] base_tw_line_q;
    logic [LINE_ADDR_W-1:0] base_act_line_q;
    logic [LINE_ADDR_W-1:0] base_out_line_q;
    logic [LINE_ADDR_W-1:0] base_rht_line_q;

    // Running multiplier-free loop & plane counters
    logic [31:0] blk_idx;
    logic [31:0] chunk_idx;
    logic [31:0] tw_idx;
    logic [31:0] k3_pair_plane_base;
    logic [1:0]  wb_beat;
    logic [31:0] pf_line_idx;
    logic [31:0] rht_blk_idx;

    // On-chip Activation Scratchpad SRAM (single-port BRAM36 — driven below)
    (* ram_style = "block" *)
    logic [511:0] act_sram [0:ACT_SRAM_LINES-1];
    logic                       act_sram_we_c;
    logic                       act_sram_re_c;
    logic [ACT_SRAM_ADDR_W-1:0] act_sram_addr_c;
    logic [511:0]               act_sram_wdata_c;
    logic [511:0]               act_sram_rdata_q;

    // 1-line (64B) caches for activations, twists, nibble planes, and RHT signs
    logic                   act_cache_valid;
    logic [LINE_ADDR_W-1:0] act_cache_line;
    logic [511:0]           act_cache_data;

    logic                   tw_cache_valid;
    logic [LINE_ADDR_W-1:0] tw_cache_line;
    logic [511:0]           tw_cache_data;

    logic                   nib_cache_valid;
    logic [LINE_ADDR_W-1:0] nib_cache_line;
    logic [511:0]           nib_cache_data;

    logic                   rht_sign_cache_valid;
    logic [LINE_ADDR_W-1:0] rht_sign_cache_line;
    logic [511:0]           rht_sign_cache_data;

    // RHT-64 input staging lines
    logic [511:0]           rht_in_lo_q;
    logic [511:0]           rht_in_hi_q;

    // Current chunk's 32-lane nibble planes
    logic [255:0]           n01_reg;
    logic [255:0]           n23_reg;
    logic                   k3_p2_valid;
    logic [31:0]            k3_p2_plane;

    // -------------------------------------------------------------------------
    // Combinational Address & Cache Hit Calculations (0 Multipliers)
    // -------------------------------------------------------------------------
    /* verilator lint_off UNUSEDSIGNAL */
    logic [31:0] act_line_off;
    logic [31:0] tw_line_off;
    logic [31:0] nib0_line_off;
    logic [31:0] p2_line_off;
    logic [31:0] out_line_off;
    logic [31:0] rht_sign_line_off;
    logic [31:0] rht_l0_off;
    logic [31:0] rht_l1_off;
    logic [31:0] act_total_lines_comb;
    logic        rht_busy_unused;
    /* verilator lint_on UNUSEDSIGNAL */

    logic [LINE_ADDR_W-1:0] act_line_req;
    logic                   act_cache_hit;
    logic [LINE_ADDR_W-1:0] tw_line_req;
    logic                   tw_cache_hit;
    logic [31:0]            p01_plane;
    logic [LINE_ADDR_W-1:0] nib0_line_req;
    logic                   nib0_cache_hit;
    logic [31:0]            p2_plane;
    logic [LINE_ADDR_W-1:0] p2_line_req;
    logic                   p2_reg_hit;
    logic                   p2_cache_hit;
    logic [LINE_ADDR_W-1:0] out_line_req;
    logic [LINE_ADDR_W-1:0] rht_sign_line_req;
    logic                   rht_sign_cache_hit;
    logic [LINE_ADDR_W-1:0] rht_l0_line_req;
    logic [LINE_ADDR_W-1:0] rht_l1_line_req;
    logic [LINE_ADDR_W-1:0] pref_act_line_req;

    always_comb begin
        act_line_off  = {3'd0, chunk_idx[31:3]};
        act_line_req  = base_act_line_q + act_line_off[LINE_ADDR_W-1:0];
        act_cache_hit = act_cache_valid && (act_cache_line == act_line_req);

        tw_line_off   = {4'd0, tw_idx[31:4]};
        tw_line_req   = base_tw_line_q + tw_line_off[LINE_ADDR_W-1:0];
        tw_cache_hit  = tw_cache_valid && (tw_cache_line == tw_line_req);

        unique case (k_bits_q)
            3'd2:    p01_plane = tw_idx;
            3'd3:    p01_plane = k3_pair_plane_base + {31'd0, chunk_idx[0]};
            default: p01_plane = {tw_idx[30:0], 1'b0};
        endcase

        nib0_line_off  = {1'b0, p01_plane[31:1]};
        nib0_line_req  = base_nibs_line_q + nib0_line_off[LINE_ADDR_W-1:0];
        nib0_cache_hit = nib_cache_valid && (nib_cache_line == nib0_line_req);

        p2_plane     = k3_pair_plane_base + 32'd2;
        p2_line_off  = {1'b0, p2_plane[31:1]};
        p2_line_req  = base_nibs_line_q + p2_line_off[LINE_ADDR_W-1:0];
        p2_reg_hit   = k3_p2_valid && (k3_p2_plane == p2_plane);
        p2_cache_hit = nib_cache_valid && (nib_cache_line == p2_line_req);

        out_line_off = {blk_idx[29:0], wb_beat};
        out_line_req = base_out_line_q + out_line_off[LINE_ADDR_W-1:0];

        rht_sign_line_off  = {3'd0, rht_blk_idx[31:3]};
        rht_sign_line_req  = base_rht_line_q + rht_sign_line_off[LINE_ADDR_W-1:0];
        rht_sign_cache_hit = rht_sign_cache_valid && (rht_sign_cache_line == rht_sign_line_req);

        rht_l0_off        = {rht_blk_idx[30:0], 1'b0};
        rht_l1_off        = {rht_blk_idx[30:0], 1'b1};
        rht_l0_line_req   = base_act_line_q + rht_l0_off[LINE_ADDR_W-1:0];
        rht_l1_line_req   = base_act_line_q + rht_l1_off[LINE_ADDR_W-1:0];
        pref_act_line_req = base_act_line_q + pf_line_idx[LINE_ADDR_W-1:0];

        act_total_lines_comb = (cfg_chunks + 32'd7) >> 3;
    end

    // -------------------------------------------------------------------------
    // On-Chip Multiplier-Free Block-64 RHT Engine
    // -------------------------------------------------------------------------
    logic                    rht_start;
    logic                    rht_done;
    logic [64*ACT_W-1:0]     rht_in_vec;
    logic [64*ACT_W-1:0]     rht_out_vec;
    logic [63:0]             rht_sign_mask;
    logic [511:0]            rht_out_lo_line;
    logic [511:0]            rht_out_hi_line;
    integer                  ri;
    logic signed [ACT_W-1:0] rht_tmp_lo, rht_tmp_hi;

    assign rht_start     = (state == S_RHT_START);
    assign rht_sign_mask = rht_sign_cache_data[rht_blk_idx[2:0] * 64 +: 64];

    always_comb begin
        for (ri = 0; ri < 32; ri = ri + 1) begin
            rht_in_vec[ri*ACT_W +: ACT_W]        = rht_in_lo_q[ri*16 +: ACT_W];
            rht_in_vec[(ri+32)*ACT_W +: ACT_W]   = rht_in_hi_q[ri*16 +: ACT_W];

            rht_tmp_lo = $signed(rht_out_vec[ri*ACT_W +: ACT_W]);
            rht_tmp_hi = $signed(rht_out_vec[(ri+32)*ACT_W +: ACT_W]);
            rht_out_lo_line[ri*16 +: 16] = {{(16-ACT_W){rht_tmp_lo[ACT_W-1]}}, rht_tmp_lo};
            rht_out_hi_line[ri*16 +: 16] = {{(16-ACT_W){rht_tmp_hi[ACT_W-1]}}, rht_tmp_hi};
        end
    end

    twindragon_rht64 #(
        .ACT_W(ACT_W)
    ) u_rht64 (
        .clk       (clk),
        .rst_n     (rst_n),
        .start     (rht_start),
        .in_vec    (rht_in_vec),
        .sign_mask (rht_sign_mask),
        .busy      (rht_busy_unused),
        .done      (rht_done),
        .out_vec   (rht_out_vec)
    );

    // -------------------------------------------------------------------------
    // Shared Multiplier-Free T16 Table Builder (1 instance feeds all 32 lanes)
    // -------------------------------------------------------------------------
    logic [63:0]              cur_act_chunk;
    logic signed [ACT_W-1:0]  act_a, act_b, act_c, act_d;
    logic [16*T16_W-1:0]      t16_flat;

    always_comb begin
        cur_act_chunk = act_cache_data[chunk_idx[2:0] * 64 +: 64];
        act_a = $signed(cur_act_chunk[0*16 +: ACT_W]);
        act_b = $signed(cur_act_chunk[1*16 +: ACT_W]);
        act_c = $signed(cur_act_chunk[2*16 +: ACT_W]);
        act_d = $signed(cur_act_chunk[3*16 +: ACT_W]);
    end

    twindragon_t16_builder #(
        .ACT_W(ACT_W),
        .T16_W(T16_W)
    ) u_t16_builder (
        .x_a      (act_a),
        .x_b      (act_b),
        .x_c      (act_c),
        .x_d      (act_d),
        .t16_flat (t16_flat)
    );

    // 4 fanout-replicated pipeline copies of T16 (8 PEs per copy) — cuts
    // act_cache -> T16 -> PE path in half with 0 extra cycles because
    // act_cache_data & chunk_idx are always stable >= 1 cycle before S_COMPUTE.
    (* KEEP = "TRUE", shreg_extract = "no" *) logic [16*T16_W-1:0] t16_flat_q0;
    (* KEEP = "TRUE", shreg_extract = "no" *) logic [16*T16_W-1:0] t16_flat_q1;
    (* KEEP = "TRUE", shreg_extract = "no" *) logic [16*T16_W-1:0] t16_flat_q2;
    (* KEEP = "TRUE", shreg_extract = "no" *) logic [16*T16_W-1:0] t16_flat_q3;

    always_ff @(posedge clk) begin
        t16_flat_q0 <= t16_flat;
        t16_flat_q1 <= t16_flat;
        t16_flat_q2 <= t16_flat;
        t16_flat_q3 <= t16_flat;
    end

    // -------------------------------------------------------------------------
    // 32-Lane Parallel H-Twist Select-Add PE Array (0 DSPs)
    // -------------------------------------------------------------------------
    logic [31:0]        cur_tw_mask;
    logic               pe_acc_clr;
    logic               pe_acc_en;
    logic signed [63:0] lane_acc [0:LANES-1];

    assign cur_tw_mask = tw_cache_data[tw_idx[3:0] * 32 +: 32];
    assign pe_acc_clr  = (state == S_CLR_ACC);
    assign pe_acc_en   = (state == S_COMPUTE);

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : gen_pe_lane
            logic [3:0] lane_nib0, lane_nib1, lane_nib2, lane_nib3;

            always_comb begin
                lane_nib0 = n01_reg[g*8 +: 4];
                lane_nib1 = n01_reg[g*8 + 4 +: 4];
                if (k_bits_q == 3'd3 && chunk_idx[0]) begin
                    lane_nib2 = n23_reg[g*8 + 4 +: 4];
                end else begin
                    lane_nib2 = n23_reg[g*8 +: 4];
                end
                lane_nib3 = n23_reg[g*8 + 4 +: 4];
            end

            logic [16*T16_W-1:0] lane_t16_flat;
            assign lane_t16_flat = (g < 8)  ? t16_flat_q0 :
                                   (g < 16) ? t16_flat_q1 :
                                   (g < 24) ? t16_flat_q2 : t16_flat_q3;

            twindragon_htwist_pe #(
                .T16_W(T16_W)
            ) u_pe (
                .clk      (clk),
                .rst_n    (rst_n),
                .acc_clr  (pe_acc_clr),
                .acc_en   (pe_acc_en),
                .k_bits   (k_bits_q),
                .twist    (cur_tw_mask[g]),
                .nib0     (lane_nib0),
                .nib1     (lane_nib1),
                .nib2     (lane_nib2),
                .nib3     (lane_nib3),
                .t16_flat (lane_t16_flat),
                .acc_out  (lane_acc[g])
            );
        end
    endgenerate

    // -------------------------------------------------------------------------
    // Writeback Line Assembly & Row-Boundary Byte Strobe Masking
    // -------------------------------------------------------------------------
    logic [511:0] wb_wdata;
    logic [63:0]  wb_wstrb;
    logic         wb_beat_has_valid_rows;
    logic [3:0]   wb_i;
    logic [4:0]   wb_lane_id;
    logic [31:0]  wb_row_id;

    always_comb begin
        wb_wdata = 512'd0;
        wb_wstrb = 64'd0;
        for (wb_i = 4'd0; wb_i < 4'd8; wb_i = wb_i + 4'd1) begin
            wb_lane_id = {wb_beat, wb_i[2:0]};
            wb_row_id  = {blk_idx[26:0], wb_lane_id};
            wb_wdata[wb_i[2:0]*64 +: 64] = lane_acc[wb_lane_id];
            if (wb_row_id < rows_q) begin
                wb_wstrb[wb_i[2:0]*8 +: 8] = 8'hFF;
            end
        end
        wb_beat_has_valid_rows = (wb_wstrb != 64'd0);
    end

    // -------------------------------------------------------------------------
    // HDM Request/Response Muxing
    // -------------------------------------------------------------------------
    assign busy          = (state != S_IDLE);
    assign done_pulse    = (state == S_DONE);
    assign mem_rsp_ready = 1'b1;

    always_comb begin
        mem_req_valid     = 1'b0;
        mem_req_we        = 1'b0;
        mem_req_line_addr = {LINE_ADDR_W{1'b0}};
        mem_req_wdata     = 512'd0;
        mem_req_wstrb     = 64'd0;

        unique case (state)
            S_PREF_ACT_REQ: begin
                mem_req_valid     = 1'b1;
                mem_req_line_addr = pref_act_line_req;
            end
            S_RHT_SIGN_REQ: begin
                if (!rht_sign_cache_hit) begin
                    mem_req_valid     = 1'b1;
                    mem_req_line_addr = rht_sign_line_req;
                end
            end
            S_RHT_L0_REQ: begin
                mem_req_valid     = 1'b1;
                mem_req_line_addr = rht_l0_line_req;
            end
            S_RHT_L1_REQ: begin
                mem_req_valid     = 1'b1;
                mem_req_line_addr = rht_l1_line_req;
            end
            S_CHUNK_FETCH: begin
                if (!act_cache_hit) begin
                    if (!use_act_sram_q) begin
                        mem_req_valid     = 1'b1;
                        mem_req_line_addr = act_line_req;
                    end
                end else if (!tw_cache_hit) begin
                    mem_req_valid     = 1'b1;
                    mem_req_line_addr = tw_line_req;
                end else if (!nib0_cache_hit) begin
                    mem_req_valid     = 1'b1;
                    mem_req_line_addr = nib0_line_req;
                end
            end
            S_FETCH_K3_P2: begin
                if (!p2_reg_hit && !p2_cache_hit) begin
                    mem_req_valid     = 1'b1;
                    mem_req_line_addr = p2_line_req;
                end
            end
            S_WRITEBACK: begin
                if (wb_beat_has_valid_rows) begin
                    mem_req_valid     = 1'b1;
                    mem_req_we        = 1'b1;
                    mem_req_line_addr = out_line_req;
                    mem_req_wdata     = wb_wdata;
                    mem_req_wstrb     = wb_wstrb;
                end
            end
            default: begin
                // No HDM request
            end
        endcase
    end

    // Pure synchronous BRAM36 block for On-Chip Activation Scratchpad SRAM
    always_comb begin
        act_sram_we_c    = 1'b0;
        act_sram_re_c    = 1'b0;
        act_sram_addr_c  = {ACT_SRAM_ADDR_W{1'b0}};
        act_sram_wdata_c = 512'd0;
        if (state == S_PREF_ACT_WAIT && mem_rsp_valid) begin
            act_sram_we_c    = 1'b1;
            act_sram_addr_c  = pf_line_idx[ACT_SRAM_ADDR_W-1:0];
            act_sram_wdata_c = mem_rsp_rdata;
        end else if (state == S_RHT_RUN && rht_done) begin
            act_sram_we_c    = 1'b1;
            act_sram_addr_c  = {rht_blk_idx[ACT_SRAM_ADDR_W-2:0], 1'b0};
            act_sram_wdata_c = rht_out_lo_line;
        end else if (state == S_RHT_WB1) begin
            act_sram_we_c    = 1'b1;
            act_sram_addr_c  = {rht_blk_idx[ACT_SRAM_ADDR_W-2:0], 1'b1};
            act_sram_wdata_c = rht_out_hi_line;
        end else if (state == S_CHUNK_FETCH && !act_cache_hit && use_act_sram_q) begin
            act_sram_re_c    = 1'b1;
            act_sram_addr_c  = act_line_off[ACT_SRAM_ADDR_W-1:0];
        end
    end

    always_ff @(posedge clk) begin
        if (act_sram_we_c) begin
            act_sram[act_sram_addr_c] <= act_sram_wdata_c;
        end else if (act_sram_re_c) begin
            act_sram_rdata_q <= act_sram[act_sram_addr_c];
        end
    end

    // -------------------------------------------------------------------------
    // Main FSM & Hardware Performance Counters
    // -------------------------------------------------------------------------
    logic cfg_use_sram_comb;
    logic cfg_addr_in_range;
    logic cfg_rht_valid;
    logic cfg_valid;

    assign cfg_use_sram_comb = !cfg_bypass_act_sram && (act_total_lines_comb <= ACT_SRAM_LINES);
    assign cfg_addr_in_range = (addr_nibs[ADDR_W-1 : LINE_ADDR_W+6] == '0) &&
                               (addr_twists[ADDR_W-1 : LINE_ADDR_W+6] == '0) &&
                               (addr_act[ADDR_W-1 : LINE_ADDR_W+6] == '0) &&
                               (addr_out[ADDR_W-1 : LINE_ADDR_W+6] == '0) &&
                               (!cfg_rht_en || (addr_rht_signs[ADDR_W-1 : LINE_ADDR_W+6] == '0));
    assign cfg_rht_valid     = !cfg_rht_en ||
                               (cfg_use_sram_comb && (cfg_chunks[3:0] == 4'd0) && (addr_rht_signs[5:0] == 6'd0));
    assign cfg_valid         = (cfg_rows != 32'd0) &&
                               (cfg_chunks != 32'd0) &&
                               (cfg_k_bits == 3'd2 || cfg_k_bits == 3'd3 || cfg_k_bits == 3'd4) &&
                               (addr_nibs[5:0] == 6'd0) &&
                               (addr_twists[5:0] == 6'd0) &&
                               (addr_act[5:0] == 6'd0) &&
                               (addr_out[5:0] == 6'd0) &&
                               cfg_addr_in_range &&
                               cfg_rht_valid;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state                 <= S_IDLE;
            rows_q                <= 32'd0;
            chunks_q              <= 32'd0;
            num_blocks_q          <= 32'd0;
            act_total_lines_q     <= 32'd0;
            rht_total_blks_q      <= 32'd0;
            k_bits_q              <= 3'd4;
            use_act_sram_q        <= 1'b0;
            base_nibs_line_q      <= {LINE_ADDR_W{1'b0}};
            base_tw_line_q        <= {LINE_ADDR_W{1'b0}};
            base_act_line_q       <= {LINE_ADDR_W{1'b0}};
            base_out_line_q       <= {LINE_ADDR_W{1'b0}};
            base_rht_line_q       <= {LINE_ADDR_W{1'b0}};
            blk_idx               <= 32'd0;
            chunk_idx             <= 32'd0;
            tw_idx                <= 32'd0;
            k3_pair_plane_base    <= 32'd0;
            wb_beat               <= 2'd0;
            pf_line_idx           <= 32'd0;
            rht_blk_idx           <= 32'd0;
            act_cache_valid       <= 1'b0;
            act_cache_line        <= {LINE_ADDR_W{1'b0}};
            act_cache_data        <= 512'd0;
            tw_cache_valid        <= 1'b0;
            tw_cache_line         <= {LINE_ADDR_W{1'b0}};
            tw_cache_data         <= 512'd0;
            nib_cache_valid       <= 1'b0;
            nib_cache_line        <= {LINE_ADDR_W{1'b0}};
            nib_cache_data        <= 512'd0;
            rht_sign_cache_valid  <= 1'b0;
            rht_sign_cache_line   <= {LINE_ADDR_W{1'b0}};
            rht_sign_cache_data   <= 512'd0;
            rht_in_lo_q           <= 512'd0;
            rht_in_hi_q           <= 512'd0;
            n01_reg               <= 256'd0;
            n23_reg               <= 256'd0;
            k3_p2_valid           <= 1'b0;
            k3_p2_plane           <= 32'd0;
            err_invalid_cfg_pulse <= 1'b0;
            perf_nmc_cycles       <= 32'd0;
            perf_nmc_rd_lines     <= 32'd0;
            perf_nmc_wr_lines     <= 32'd0;
        end else begin
            err_invalid_cfg_pulse <= 1'b0;

            // Performance counter tracking
            if (perf_clr_pulse) begin
                perf_nmc_cycles   <= 32'd0;
                perf_nmc_rd_lines <= 32'd0;
                perf_nmc_wr_lines <= 32'd0;
            end else begin
                if (state != S_IDLE && state != S_DONE) begin
                    perf_nmc_cycles <= perf_nmc_cycles + 32'd1;
                end
                if (mem_req_valid && mem_req_ready) begin
                    if (mem_req_we) begin
                        perf_nmc_wr_lines <= perf_nmc_wr_lines + 32'd1;
                    end else begin
                        perf_nmc_rd_lines <= perf_nmc_rd_lines + 32'd1;
                    end
                end
            end

            unique case (state)
                S_IDLE: begin
                    if (start_pulse) begin
                        if (!cfg_valid) begin
                            err_invalid_cfg_pulse <= 1'b1;
                        end else begin
                            rows_q               <= cfg_rows;
                            chunks_q             <= cfg_chunks;
                            num_blocks_q         <= (cfg_rows + 32'd31) >> 5;
                            act_total_lines_q    <= act_total_lines_comb;
                            rht_total_blks_q     <= {4'd0, cfg_chunks[31:4]};
                            k_bits_q             <= cfg_k_bits;
                            use_act_sram_q       <= cfg_use_sram_comb;
                            base_nibs_line_q     <= addr_nibs[LINE_ADDR_W+5 : 6];
                            base_tw_line_q       <= addr_twists[LINE_ADDR_W+5 : 6];
                            base_act_line_q      <= addr_act[LINE_ADDR_W+5 : 6];
                            base_out_line_q      <= addr_out[LINE_ADDR_W+5 : 6];
                            base_rht_line_q      <= addr_rht_signs[LINE_ADDR_W+5 : 6];
                            blk_idx              <= 32'd0;
                            chunk_idx            <= 32'd0;
                            tw_idx               <= 32'd0;
                            k3_pair_plane_base   <= 32'd0;
                            wb_beat              <= 2'd0;
                            pf_line_idx          <= 32'd0;
                            rht_blk_idx          <= 32'd0;
                            act_cache_valid      <= 1'b0;
                            tw_cache_valid       <= 1'b0;
                            nib_cache_valid      <= 1'b0;
                            rht_sign_cache_valid <= 1'b0;
                            k3_p2_valid          <= 1'b0;
                            perf_nmc_cycles      <= 32'd0;
                            perf_nmc_rd_lines    <= 32'd0;
                            perf_nmc_wr_lines    <= 32'd0;

                            if (cfg_rht_en) begin
                                state <= S_RHT_SIGN_REQ;
                            end else if (cfg_use_sram_comb) begin
                                state <= S_PREF_ACT_REQ;
                            end else begin
                                state <= S_CLR_ACC;
                            end
                        end
                    end
                end

                // ---- Path A: 1-Time Activation Prefetch into On-Chip SRAM ----
                S_PREF_ACT_REQ: begin
                    if (mem_req_ready) begin
                        state <= S_PREF_ACT_WAIT;
                    end
                end

                S_PREF_ACT_WAIT: begin
                    if (mem_rsp_valid) begin
                        if (pf_line_idx == (act_total_lines_q - 32'd1)) begin
                            state <= S_CLR_ACC;
                        end else begin
                            pf_line_idx <= pf_line_idx + 32'd1;
                            state       <= S_PREF_ACT_REQ;
                        end
                    end
                end

                // ---- Path B: On-Chip Multiplier-Free RHT-64 + SRAM Fill ----
                S_RHT_SIGN_REQ: begin
                    if (rht_sign_cache_hit) begin
                        state <= S_RHT_L0_REQ;
                    end else if (mem_req_ready) begin
                        state <= S_RHT_SIGN_WAIT;
                    end
                end

                S_RHT_SIGN_WAIT: begin
                    if (mem_rsp_valid) begin
                        rht_sign_cache_data  <= mem_rsp_rdata;
                        rht_sign_cache_line  <= rht_sign_line_req;
                        rht_sign_cache_valid <= 1'b1;
                        state                <= S_RHT_L0_REQ;
                    end
                end

                S_RHT_L0_REQ: begin
                    if (mem_req_ready) begin
                        state <= S_RHT_L0_WAIT;
                    end
                end

                S_RHT_L0_WAIT: begin
                    if (mem_rsp_valid) begin
                        rht_in_lo_q <= mem_rsp_rdata;
                        state       <= S_RHT_L1_REQ;
                    end
                end

                S_RHT_L1_REQ: begin
                    if (mem_req_ready) begin
                        state <= S_RHT_L1_WAIT;
                    end
                end

                S_RHT_L1_WAIT: begin
                    if (mem_rsp_valid) begin
                        rht_in_hi_q <= mem_rsp_rdata;
                        state       <= S_RHT_START;
                    end
                end

                S_RHT_START: begin
                    state <= S_RHT_RUN;
                end

                S_RHT_RUN: begin
                    if (rht_done) begin
                        state <= S_RHT_WB1;
                    end
                end

                S_RHT_WB1: begin
                    if (rht_blk_idx == (rht_total_blks_q - 32'd1)) begin
                        state <= S_CLR_ACC;
                    end else begin
                        rht_blk_idx <= rht_blk_idx + 32'd1;
                        state       <= S_RHT_SIGN_REQ;
                    end
                end

                // ---- Main 32-Row Block MatVec Execution ----
                S_CLR_ACC: begin
                    state <= S_CHUNK_FETCH;
                end

                S_CHUNK_FETCH: begin
                    if (!act_cache_hit) begin
                        if (use_act_sram_q) begin
                            // Synchronous BRAM36 read (1 cycle)
                            state <= S_WAIT_ACT_SRAM;
                        end else if (mem_req_ready) begin
                            state <= S_WAIT_ACT;
                        end
                    end else if (!tw_cache_hit) begin
                        if (mem_req_ready) begin
                            state <= S_WAIT_TW;
                        end
                    end else if (!nib0_cache_hit) begin
                        if (mem_req_ready) begin
                            state <= S_WAIT_N01;
                        end
                    end else begin
                        n01_reg <= p01_plane[0] ? nib_cache_data[511:256] : nib_cache_data[255:0];
                        if (k_bits_q == 3'd4) begin
                            n23_reg <= nib_cache_data[511:256];
                            state   <= S_COMPUTE;
                        end else if (k_bits_q == 3'd2) begin
                            n23_reg <= 256'd0;
                            state   <= S_COMPUTE;
                        end else begin
                            state   <= S_FETCH_K3_P2;
                        end
                    end
                end

                S_WAIT_ACT_SRAM: begin
                    act_cache_data  <= act_sram_rdata_q;
                    act_cache_line  <= act_line_req;
                    act_cache_valid <= 1'b1;
                    state           <= S_CHUNK_FETCH;
                end

                S_WAIT_ACT: begin
                    if (mem_rsp_valid) begin
                        act_cache_data  <= mem_rsp_rdata;
                        act_cache_line  <= act_line_req;
                        act_cache_valid <= 1'b1;
                        state           <= S_CHUNK_FETCH;
                    end
                end

                S_WAIT_TW: begin
                    if (mem_rsp_valid) begin
                        tw_cache_data  <= mem_rsp_rdata;
                        tw_cache_line  <= tw_line_req;
                        tw_cache_valid <= 1'b1;
                        state          <= S_CHUNK_FETCH;
                    end
                end

                S_WAIT_N01: begin
                    if (mem_rsp_valid) begin
                        nib_cache_data  <= mem_rsp_rdata;
                        nib_cache_line  <= nib0_line_req;
                        nib_cache_valid <= 1'b1;
                        n01_reg         <= p01_plane[0] ? mem_rsp_rdata[511:256] : mem_rsp_rdata[255:0];
                        if (k_bits_q == 3'd4) begin
                            n23_reg <= mem_rsp_rdata[511:256];
                            state   <= S_COMPUTE;
                        end else if (k_bits_q == 3'd2) begin
                            n23_reg <= 256'd0;
                            state   <= S_COMPUTE;
                        end else begin
                            state   <= S_FETCH_K3_P2;
                        end
                    end
                end

                S_FETCH_K3_P2: begin
                    if (p2_reg_hit) begin
                        state <= S_COMPUTE;
                    end else if (p2_cache_hit) begin
                        n23_reg     <= p2_plane[0] ? nib_cache_data[511:256] : nib_cache_data[255:0];
                        k3_p2_plane <= p2_plane;
                        k3_p2_valid <= 1'b1;
                        state       <= S_COMPUTE;
                    end else if (mem_req_ready) begin
                        state <= S_WAIT_K3_P2;
                    end
                end

                S_WAIT_K3_P2: begin
                    if (mem_rsp_valid) begin
                        nib_cache_data  <= mem_rsp_rdata;
                        nib_cache_line  <= p2_line_req;
                        nib_cache_valid <= 1'b1;
                        n23_reg         <= p2_plane[0] ? mem_rsp_rdata[511:256] : mem_rsp_rdata[255:0];
                        k3_p2_plane     <= p2_plane;
                        k3_p2_valid     <= 1'b1;
                        state           <= S_COMPUTE;
                    end
                end

                S_COMPUTE: begin
                    tw_idx <= tw_idx + 32'd1;

                    if (k_bits_q == 3'd3 && (chunk_idx == (chunks_q - 32'd1) || chunk_idx[0])) begin
                        k3_pair_plane_base <= k3_pair_plane_base + 32'd3;
                    end

                    if (chunk_idx == (chunks_q - 32'd1)) begin
                        wb_beat <= 2'd0;
                        state   <= S_ACC_DRAIN;
                    end else begin
                        chunk_idx <= chunk_idx + 32'd1;
                        state     <= S_CHUNK_FETCH;
                    end
                end

                // 1-cycle drain for PE Stage 2 (delta_q -> acc_out) before writeback
                S_ACC_DRAIN: begin
                    state <= S_WRITEBACK;
                end

                S_WRITEBACK: begin
                    if (!wb_beat_has_valid_rows) begin
                        if (wb_beat == 2'd3) begin
                            if (blk_idx == (num_blocks_q - 32'd1)) begin
                                state <= S_DONE;
                            end else begin
                                blk_idx   <= blk_idx + 32'd1;
                                chunk_idx <= 32'd0;
                                state     <= S_CLR_ACC;
                            end
                        end else begin
                            wb_beat <= wb_beat + 2'd1;
                        end
                    end else if (mem_req_ready) begin
                        state <= S_WRITEBACK_WAIT;
                    end
                end

                S_WRITEBACK_WAIT: begin
                    if (mem_rsp_valid) begin
                        if (wb_beat == 2'd3) begin
                            if (blk_idx == (num_blocks_q - 32'd1)) begin
                                state <= S_DONE;
                            end else begin
                                blk_idx   <= blk_idx + 32'd1;
                                chunk_idx <= 32'd0;
                                state     <= S_CLR_ACC;
                            end
                        end else begin
                            wb_beat <= wb_beat + 2'd1;
                            state   <= S_WRITEBACK;
                        end
                    end
                end

                S_DONE: begin
                    state <= S_IDLE;
                end

                default: begin
                    state <= S_IDLE;
                end
            endcase
        end
    end

endmodule

// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// AWS EC2 F2 (XCVU47P) Single HBM2 Channel Unified Twindragon Compute Slice
//
// Connects one 512-bit AXI4 memory master port (bridged from two 256-bit HBM2
// pseudo-channels on AWS F2 XCVU47P, or one 512-bit burst port) to:
//   - 1 shared zero-extra-adder `twindragon_t24_builder` (T16 + T24)
//   - 32 parallel `twindragon_unified_pe` lanes (0 DSP48, exact int64 acc)
//   - On-chip 16 KiB Activation Scratchpad SRAM (BRAM/URAM)
//   - Supports BOTH:
//       * Mode 0 (Part 1 H-Twist H2/H3/H4): 64B-aligned `HTwistBlockedMatrix`
//         with optional `conj_en` backward-pass mode
//       * Mode 1 (Part 2 Twindragon-24 F24-6): 24B-per-32-lanes packed 6-bit
//         symbols (packed 256 bits -> 3 chunks per 768b, or 32x 8b-padded
//         32B/chunk = 2 chunks per 64B HBM2 beat for zero-bubble streaming!)
//
// Burst HBM2 streaming design:
//   - Issues 64B (512-bit) AXI4 read bursts directly from local HBM2 stack;
//     weights stay inside HBM2 while only activations + int64 outputs cross PCIe.
// =============================================================================
`timescale 1ns/1ps
module cl_twindragon_hbm_channel #(
    parameter int AXI_ADDR_W      = 34,  // 16 GiB HBM2 address space on AWS F2 VU47P
    parameter int ACT_W           = 8,   // 8-bit activations -> 11-bit T16/T24 (11x RAM32X1D)
    parameter int ACT_SRAM_ADDR_W = 8    // 256 x 64B = 16 KiB activation scratchpad
) (
    input  logic                    clk,
    input  logic                    rst_n,

    // Control & configuration (from F2 OCL AXI4-Lite CSRs)
    input  logic                    start_pulse,
    input  logic                    mode_f24,      // 0 = H-Twist, 1 = Twindragon-24 (F24-6)
    input  logic                    conj_en,       // 1 = conjugated backward pass (H-Twist)
    input  logic [2:0]              cfg_k_bits,    // 2, 3, 4 (for H-Twist)
    input  logic [31:0]             cfg_blocks,    // Output blocks of 32 rows (R = 32 * cfg_blocks)
    input  logic [31:0]             cfg_chunks,    // 4-weight chunks C (K_dim = 4 * C)
    input  logic [AXI_ADDR_W-1:0]   base_w_addr,   // 64B-aligned weight payload in HBM2
    input  logic [AXI_ADDR_W-1:0]   base_tw_addr,  // 64B-aligned twist bitplanes (H-Twist only)
    input  logic [AXI_ADDR_W-1:0]   base_out_addr, // 64B-aligned int64 output buffer in HBM2

    // Activation scratchpad broadcast write port (from PCIS DMA -> all HBM channels in parallel)
    input  logic                    act_wr_en,
    input  logic [ACT_SRAM_ADDR_W-1:0] act_wr_addr,
    input  logic [511:0]            act_wr_data,

    // Status & performance counters
    output logic                    busy,
    output logic                    done_sticky,
    output logic [31:0]             perf_cycles,
    output logic [31:0]             perf_hbm_rd_beats,
    output logic [31:0]             perf_hbm_wr_beats,

    // AXI4 512-bit Master Port to AWS F2 HBM2 Subsystem
    output logic [AXI_ADDR_W-1:0]   m_axi_araddr,
    output logic [7:0]              m_axi_arlen,
    output logic [2:0]              m_axi_arsize,
    output logic [1:0]              m_axi_arburst,
    output logic                    m_axi_arvalid,
    input  logic                    m_axi_arready,
    input  logic [511:0]            m_axi_rdata,
    input  logic [1:0]              m_axi_rresp,
    input  logic                    m_axi_rlast,
    input  logic                    m_axi_rvalid,
    output logic                    m_axi_rready,

    output logic [AXI_ADDR_W-1:0]   m_axi_awaddr,
    output logic [7:0]              m_axi_awlen,
    output logic [2:0]              m_axi_awsize,
    output logic [1:0]              m_axi_awburst,
    output logic                    m_axi_awvalid,
    input  logic                    m_axi_awready,
    output logic [511:0]            m_axi_wdata,
    output logic [63:0]             m_axi_wstrb,
    output logic                    m_axi_wlast,
    output logic                    m_axi_wvalid,
    input  logic                    m_axi_wready,
    input  logic [1:0]              m_axi_bresp,
    input  logic                    m_axi_bvalid,
    output logic                    m_axi_bready
);

    localparam int LANES          = 32;
    localparam int T16_W          = ACT_W + 3;
    localparam int ACT_SRAM_LINES = (1 << ACT_SRAM_ADDR_W);

    /* verilator lint_off UNUSEDSIGNAL */
    logic [1:0] unused_rresp, unused_bresp;
    logic       unused_rlast;
    assign unused_rresp = m_axi_rresp;
    assign unused_bresp = m_axi_bresp;
    assign unused_rlast = m_axi_rlast;
    /* verilator lint_on UNUSEDSIGNAL */

    typedef enum logic [3:0] {
        S_IDLE       = 4'd0,
        S_CLR_ACC    = 4'd1,
        S_RD_TW_AR   = 4'd2,
        S_RD_TW_R    = 4'd3,
        S_RD_W_AR    = 4'd4,
        S_RD_W_R     = 4'd5,
        S_COMPUTE    = 4'd6,
        S_WB_AW      = 4'd7,
        S_WB_W       = 4'd8,
        S_WB_B       = 4'd9,
        S_DONE       = 4'd10
    } state_t;

    state_t state;

    // On-chip Activation Scratchpad SRAM (each 64B line holds 16 chunks of 4x int8 activations!)
    (* ram_style = "block" *)
    logic [511:0] act_sram [0:ACT_SRAM_LINES-1];
    always_ff @(posedge clk) begin
        if (act_wr_en) begin
            act_sram[act_wr_addr] <= act_wr_data;
        end
    end

    // Latched job state
    logic                  mode_f24_q, conj_en_q;
    logic [2:0]            k_bits_q;
    logic [31:0]           blocks_q, chunks_q;
    logic [AXI_ADDR_W-1:0] base_w_q, base_tw_q, base_out_q;
    logic [31:0]           blk_idx, chunk_idx, tw_word_idx;
    logic [1:0]            wb_beat;

    // 1-line caches for twists (16 chunks of 32 bits = 512b) and weights (64B)
    logic                  tw_valid_q;
    logic [31:0]           tw_line_idx_q;
    logic [511:0]          tw_line_q;
    logic                  w_valid_q;
    logic [31:0]           w_line_idx_q;
    logic [511:0]          w_line_q;

    // Activation read for current chunk_idx:
    // Each 64B SRAM line holds 16 chunks of 4 x int8 (4 bytes/chunk -> 16 chunks/line).
    logic [ACT_SRAM_ADDR_W-1:0] act_line_addr;
    logic [3:0]                 act_chunk_sel;
    logic [511:0]               act_line_rd;
    logic [31:0]                act_chunk_word;
    logic signed [ACT_W-1:0]    x_a, x_b, x_c, x_d;

    assign act_line_addr  = chunk_idx[ACT_SRAM_ADDR_W+3 : 4];
    assign act_chunk_sel  = chunk_idx[3:0];
    assign act_line_rd    = act_sram[act_line_addr];
    assign act_chunk_word = act_line_rd[act_chunk_sel * 32 +: 32];
    assign x_a            = $signed(act_chunk_word[0  +: ACT_W]);
    assign x_b            = $signed(act_chunk_word[8  +: ACT_W]);
    assign x_c            = $signed(act_chunk_word[16 +: ACT_W]);
    assign x_d            = $signed(act_chunk_word[24 +: ACT_W]);

    // Shared Unified T16/T24 Builder (16 adds, 0 extra adds for T24, 0 DSPs)
    /* verilator lint_off UNUSEDSIGNAL */
    logic [16*T16_W-1:0] t16_flat_unused;
    /* verilator lint_on UNUSEDSIGNAL */
    logic [32*T16_W-1:0] t24_flat;

    twindragon_t24_builder #(
        .ACT_W(ACT_W),
        .T16_W(T16_W)
    ) u_t24 (
        .x_a     (x_a),
        .x_b     (x_b),
        .x_c     (x_c),
        .x_d     (x_d),
        .t16_flat(t16_flat_unused),
        .t24_flat(t24_flat)
    );

    // Weight and twist line index arithmetic (0 multipliers)
    logic [31:0] linear_chunk; // blk_idx * chunks_q tracked via running counter `tw_word_idx`
    logic [31:0] need_tw_line;
    logic [31:0] need_w_line;
    logic        tw_hit, w_hit;
    logic [31:0] cur_tw_word;

    assign linear_chunk = tw_word_idx;
    assign need_tw_line = {4'd0, linear_chunk[31:4]};
    // Weight layout per chunk across 32 lanes:
    //   - mode_f24=1 (F24-6 byte-padded 32B/chunk for streaming): 2 chunks per 64B line
    //   - mode_f24=0, K=2 (H2): 32B/chunk -> 2 chunks per 64B line
    //   - mode_f24=0, K=4 (H4): 64B/chunk -> 1 chunk per 64B line
    assign need_w_line  = (mode_f24_q || (k_bits_q == 3'd2))
                          ? {1'b0, linear_chunk[31:1]}
                          : linear_chunk;
    assign tw_hit       = mode_f24_q || (tw_valid_q && (tw_line_idx_q == need_tw_line));
    assign w_hit        = w_valid_q && (w_line_idx_q == need_w_line);
    assign cur_tw_word  = tw_line_q[linear_chunk[3:0] * 32 +: 32];

    // 32 Parallel Unified Select-Add PEs (0 DSPs)
    logic signed [63:0] pe_acc [0:LANES-1];
    logic               pe_acc_clr, pe_acc_en;
    assign pe_acc_clr = (state == S_CLR_ACC);
    assign pe_acc_en  = (state == S_COMPUTE);

    genvar g;
    generate
        for (g = 0; g < LANES; g = g + 1) begin : gen_pe
            logic [7:0] w_byte_lo, w_byte_hi;
            logic [3:0] nib0_l, nib1_l, nib2_l, nib3_l;
            logic [5:0] f24_code_l;

            always_comb begin
                if (mode_f24_q || (k_bits_q == 3'd2)) begin
                    // Half-line select (32 bytes = 256 bits)
                    w_byte_lo = linear_chunk[0] ? w_line_q[256 + g*8 +: 8] : w_line_q[g*8 +: 8];
                    w_byte_hi = 8'd0;
                end else begin
                    // Full 64B line (H4: lower 32B = n01, upper 32B = n23)
                    w_byte_lo = w_line_q[g*8 +: 8];
                    w_byte_hi = w_line_q[256 + g*8 +: 8];
                end
                nib0_l     = w_byte_lo[3:0];
                nib1_l     = w_byte_lo[7:4];
                nib2_l     = w_byte_hi[3:0];
                nib3_l     = w_byte_hi[7:4];
                f24_code_l = w_byte_lo[5:0];
            end

            twindragon_unified_pe #(
                .T16_W(T16_W)
            ) u_pe (
                .clk     (clk),
                .rst_n   (rst_n),
                .acc_clr (pe_acc_clr),
                .acc_en  (pe_acc_en),
                .mode_f24(mode_f24_q),
                .conj_en (conj_en_q),
                .k_bits  (k_bits_q),
                .twist   (cur_tw_word[g]),
                .nib0    (nib0_l),
                .nib1    (nib1_l),
                .nib2    (nib2_l),
                .nib3    (nib3_l),
                .f24_code(f24_code_l),
                .t24_flat(t24_flat),
                .acc_out (pe_acc[g])
            );
        end
    endgenerate

    // Writeback mux (4 beats x 8 int64 lanes = 32 lanes = 256 bytes per block)
    logic [511:0] wb_data_mux;
    integer wi;
    always_comb begin
        wb_data_mux = 512'd0;
        for (wi = 0; wi < 8; wi = wi + 1) begin
            wb_data_mux[wi*64 +: 64] = pe_acc[{wb_beat, wi[2:0]}];
        end
    end

    // AXI4 constant signals (single 64B beat reads, 4-beat 256B burst writebacks)
    assign m_axi_arsize  = 3'd6;   // 64 bytes
    assign m_axi_arburst = 2'b01;  // INCR
    assign m_axi_arlen   = 8'd0;   // 1 beat (64B)
    assign m_axi_arvalid = (state == S_RD_TW_AR) || (state == S_RD_W_AR);
    assign m_axi_araddr  = (state == S_RD_TW_AR)
                           ? (base_tw_q + {need_tw_line[AXI_ADDR_W-7:0], 6'd0})
                           : (base_w_q  + {need_w_line[AXI_ADDR_W-7:0],  6'd0});
    assign m_axi_rready  = (state == S_RD_TW_R) || (state == S_RD_W_R);

    assign m_axi_awsize  = 3'd6;   // 64 bytes
    assign m_axi_awburst = 2'b01;  // INCR
    assign m_axi_awlen   = 8'd3;   // 4 beats = 256B = 32 int64 outputs
    assign m_axi_awvalid = (state == S_WB_AW);
    assign m_axi_awaddr  = base_out_q + {blk_idx[AXI_ADDR_W-9:0], 8'd0};
    assign m_axi_wvalid  = (state == S_WB_W);
    assign m_axi_wdata   = wb_data_mux;
    assign m_axi_wstrb   = 64'hFFFF_FFFF_FFFF_FFFF;
    assign m_axi_wlast   = (wb_beat == 2'd3);
    assign m_axi_bready  = (state == S_WB_B);

    assign busy          = (state != S_IDLE);

    // Main FSM
    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            state             <= S_IDLE;
            done_sticky       <= 1'b0;
            perf_cycles       <= 32'd0;
            perf_hbm_rd_beats <= 32'd0;
            perf_hbm_wr_beats <= 32'd0;
            mode_f24_q        <= 1'b0;
            conj_en_q         <= 1'b0;
            k_bits_q          <= 3'd4;
            blocks_q          <= 32'd0;
            chunks_q          <= 32'd0;
            base_w_q          <= '0;
            base_tw_q         <= '0;
            base_out_q        <= '0;
            blk_idx           <= 32'd0;
            chunk_idx         <= 32'd0;
            tw_word_idx       <= 32'd0;
            wb_beat           <= 2'd0;
            tw_valid_q        <= 1'b0;
            tw_line_idx_q     <= 32'd0;
            tw_line_q         <= 512'd0;
            w_valid_q         <= 1'b0;
            w_line_idx_q      <= 32'd0;
            w_line_q          <= 512'd0;
        end else begin
            if (state != S_IDLE) begin
                perf_cycles <= perf_cycles + 32'd1;
            end

            unique case (state)
                S_IDLE: begin
                    if (start_pulse && (cfg_blocks != 32'd0) && (cfg_chunks != 32'd0)) begin
                        done_sticky       <= 1'b0;
                        perf_cycles       <= 32'd0;
                        perf_hbm_rd_beats <= 32'd0;
                        perf_hbm_wr_beats <= 32'd0;
                        mode_f24_q        <= mode_f24;
                        conj_en_q         <= conj_en;
                        k_bits_q          <= cfg_k_bits;
                        blocks_q          <= cfg_blocks;
                        chunks_q          <= cfg_chunks;
                        base_w_q          <= base_w_addr;
                        base_tw_q         <= base_tw_addr;
                        base_out_q        <= base_out_addr;
                        blk_idx           <= 32'd0;
                        chunk_idx         <= 32'd0;
                        tw_word_idx       <= 32'd0;
                        tw_valid_q        <= 1'b0;
                        w_valid_q         <= 1'b0;
                        state             <= S_CLR_ACC;
                    end
                end

                S_CLR_ACC: begin
                    chunk_idx <= 32'd0;
                    if (!tw_hit)       state <= S_RD_TW_AR;
                    else if (!w_hit)   state <= S_RD_W_AR;
                    else               state <= S_COMPUTE;
                end

                S_RD_TW_AR: begin
                    if (m_axi_arready) state <= S_RD_TW_R;
                end

                S_RD_TW_R: begin
                    if (m_axi_rvalid) begin
                        tw_line_q         <= m_axi_rdata;
                        tw_line_idx_q     <= need_tw_line;
                        tw_valid_q        <= 1'b1;
                        perf_hbm_rd_beats <= perf_hbm_rd_beats + 32'd1;
                        if (!w_hit) state <= S_RD_W_AR;
                        else        state <= S_COMPUTE;
                    end
                end

                S_RD_W_AR: begin
                    if (m_axi_arready) state <= S_RD_W_R;
                end

                S_RD_W_R: begin
                    if (m_axi_rvalid) begin
                        w_line_q          <= m_axi_rdata;
                        w_line_idx_q      <= need_w_line;
                        w_valid_q         <= 1'b1;
                        perf_hbm_rd_beats <= perf_hbm_rd_beats + 32'd1;
                        state             <= S_COMPUTE;
                    end
                end

                S_COMPUTE: begin
                    tw_word_idx <= tw_word_idx + 32'd1;
                    if (chunk_idx + 32'd1 == chunks_q) begin
                        wb_beat <= 2'd0;
                        state   <= S_WB_AW;
                    end else begin
                        chunk_idx <= chunk_idx + 32'd1;
                        // Next chunk check happens on next cycle cleanly
                        state     <= S_RD_W_AR;
                    end
                end

                S_WB_AW: begin
                    if (m_axi_awready) state <= S_WB_W;
                end

                S_WB_W: begin
                    if (m_axi_wready) begin
                        perf_hbm_wr_beats <= perf_hbm_wr_beats + 32'd1;
                        if (wb_beat == 2'd3) begin
                            state <= S_WB_B;
                        end else begin
                            wb_beat <= wb_beat + 2'd1;
                        end
                    end
                end

                S_WB_B: begin
                    if (m_axi_bvalid) begin
                        if (blk_idx + 32'd1 == blocks_q) begin
                            state <= S_DONE;
                        end else begin
                            blk_idx <= blk_idx + 32'd1;
                            state   <= S_CLR_ACC;
                        end
                    end
                end

                S_DONE: begin
                    done_sticky <= 1'b1;
                    state       <= S_IDLE;
                end

                default: state <= S_IDLE;
            endcase
        end
    end

endmodule

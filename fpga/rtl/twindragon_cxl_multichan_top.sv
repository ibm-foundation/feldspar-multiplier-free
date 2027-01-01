// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 Multi-Channel CXL 3.0 Type-3 + Near-Memory Compute Top-Level
//
// Instantiates `NUM_CHANNELS` (default 4 -> 128 parallel H-Twist PEs, 0 DSPs)
// row-sharded CXL HDM channels behind:
//   1. Unified CXL.io (BAR0 AXI4-Lite) Router + Global Broadcast Controller:
//        - 0x000..0x1FF: Channel 0 CSRs + CXL 3.0 DVSEC
//        - 0x200..0x3FF: Channel 1 CSRs + CXL 3.0 DVSEC
//        - 0x400..0x5FF: Channel 2 CSRs + CXL 3.0 DVSEC
//        - 0x600..0x7FF: Channel 3 CSRs + CXL 3.0 DVSEC
//        - 0x800..0x824: Global Multi-Channel Controller (BROADCAST_START,
//                        GLOBAL_STATUS, aggregate HDM & CXL perf counters)
//   2. CXL.mem 512-bit Cacheline Crossbar with Activation Broadcast Aperture:
//        - addr[ADDR_W-1] == 0: Unicast channel = addr[CH_ADDR_LSB +: CH_BITS]
//        - addr[ADDR_W-1] == 1: Broadcast MemWr/MemWrPtl to all enabled
//          channels in a SINGLE CXL.mem link transaction!
// =============================================================================
`timescale 1ns/1ps
`include "twindragon_cxl_defs.svh"

module twindragon_cxl_multichan_top #(
    parameter int NUM_CHANNELS    = 4,  // Power of two (2, 4)
    parameter int LINE_ADDR_W     = 12, // 256 KiB / channel -> 1 MiB total for 4 ch
    parameter int ADDR_W          = 40, // 1 TiB CXL HDM address space
    parameter int ACT_W           = 16, // Signed activation width (16=A15, 8=A8)
    parameter int ACT_SRAM_ADDR_W = 8   // 16 KiB on-chip activation scratchpad / ch
) (
    input  logic              clk,
    input  logic              rst_n,

    // Unified CXL.io Interface (PCIe BAR0 AXI4-Lite Slave)
    input  logic [11:0]       cxl_io_awaddr,
    input  logic              cxl_io_awvalid,
    output logic              cxl_io_awready,
    input  logic [31:0]       cxl_io_wdata,
    input  logic [3:0]        cxl_io_wstrb,
    input  logic              cxl_io_wvalid,
    output logic              cxl_io_wready,
    output logic [1:0]        cxl_io_bresp,
    output logic              cxl_io_bvalid,
    input  logic              cxl_io_bready,
    input  logic [11:0]       cxl_io_araddr,
    input  logic              cxl_io_arvalid,
    output logic              cxl_io_arready,
    output logic [31:0]       cxl_io_rdata,
    output logic [1:0]        cxl_io_rresp,
    output logic              cxl_io_rvalid,
    input  logic              cxl_io_rready,

    // Unified CXL.mem Interface (512-bit / 64-byte Cacheline Slave)
    input  logic              cxl_mem_req_valid,
    output logic              cxl_mem_req_ready,
    input  logic [3:0]        cxl_mem_req_opcode,
    input  logic [ADDR_W-1:0] cxl_mem_req_addr,
    input  logic [15:0]       cxl_mem_req_tag,
    input  logic [1:0]        cxl_mem_req_meta,
    input  logic [511:0]      cxl_mem_req_wdata,
    input  logic [63:0]       cxl_mem_req_wstrb,
    output logic              cxl_mem_rsp_valid,
    input  logic              cxl_mem_rsp_ready,
    output logic [3:0]        cxl_mem_rsp_opcode,
    output logic [15:0]       cxl_mem_rsp_tag,
    output logic [1:0]        cxl_mem_rsp_meta,
    output logic [511:0]      cxl_mem_rsp_rdata,
    output logic              cxl_mem_rsp_poison,

    // Global Completion Interrupt (MSI-X / CXL.io)
    output logic              irq_out
);

    localparam int CH_BITS     = $clog2(NUM_CHANNELS);
    localparam int CH_ADDR_LSB = LINE_ADDR_W + 6;
    localparam logic [31:0] MC_DEVICE_ID_VAL = 32'hF31D_3000 | NUM_CHANNELS[31:0];

    // -------------------------------------------------------------------------
    // Per-Channel Wires
    // -------------------------------------------------------------------------
    logic [NUM_CHANNELS-1:0] ch_axil_awvalid, ch_axil_awready;
    logic [NUM_CHANNELS-1:0] ch_axil_wvalid,  ch_axil_wready;
    logic [NUM_CHANNELS-1:0] ch_axil_bvalid,  ch_axil_bready;
    logic [1:0]              ch_axil_bresp   [0:NUM_CHANNELS-1];
    logic [NUM_CHANNELS-1:0] ch_axil_arvalid, ch_axil_arready;
    logic [NUM_CHANNELS-1:0] ch_axil_rvalid,  ch_axil_rready;
    logic [31:0]             ch_axil_rdata   [0:NUM_CHANNELS-1];
    logic [1:0]              ch_axil_rresp   [0:NUM_CHANNELS-1];

    logic [NUM_CHANNELS-1:0] ch_ext_start;
    logic [NUM_CHANNELS-1:0] ch_ext_clr_done;
    logic [NUM_CHANNELS-1:0] ch_ext_clr_perf;

    logic [NUM_CHANNELS-1:0] ch_busy;
    logic [NUM_CHANNELS-1:0] ch_done_sticky;
    logic [NUM_CHANNELS-1:0] ch_err_sticky;
    logic [31:0]             ch_perf_rd_lines [0:NUM_CHANNELS-1];
    logic [31:0]             ch_perf_wr_lines [0:NUM_CHANNELS-1];

    logic [NUM_CHANNELS-1:0] ch_mem_req_valid, ch_mem_req_ready;
    logic [NUM_CHANNELS-1:0] ch_mem_rsp_valid, ch_mem_rsp_ready;
    logic [3:0]              ch_mem_rsp_opcode [0:NUM_CHANNELS-1];
    logic [15:0]             ch_mem_rsp_tag    [0:NUM_CHANNELS-1];
    logic [1:0]              ch_mem_rsp_meta   [0:NUM_CHANNELS-1];
    logic [511:0]            ch_mem_rsp_rdata  [0:NUM_CHANNELS-1];
    logic [NUM_CHANNELS-1:0] ch_mem_rsp_poison;

    // -------------------------------------------------------------------------
    // Global Multi-Channel Controller State
    // -------------------------------------------------------------------------
    logic [NUM_CHANNELS-1:0] mc_bcast_mask_q;
    logic                    mc_irq_en_q;
    logic [31:0]             mc_perf_cycles_q;
    logic [31:0]             mc_perf_cxl_rd_q;
    logic [31:0]             mc_perf_cxl_wr_q;
    logic                    mc_clr_perf_pulse;

    logic                    mc_any_busy;
    logic                    mc_all_done;
    logic                    mc_any_err;
    logic [31:0]             mc_tot_hdm_rd;
    logic [31:0]             mc_tot_hdm_wr;

    assign mc_any_busy = (|ch_busy);
    assign mc_all_done = (&(ch_done_sticky | ~mc_bcast_mask_q)) && (mc_bcast_mask_q != '0);
    assign mc_any_err  = (|ch_err_sticky);
    assign irq_out     = mc_irq_en_q && mc_all_done;

    integer ci;
    always_comb begin
        mc_tot_hdm_rd = 32'd0;
        mc_tot_hdm_wr = 32'd0;
        for (ci = 0; ci < NUM_CHANNELS; ci = ci + 1) begin
            mc_tot_hdm_rd = mc_tot_hdm_rd + ch_perf_rd_lines[ci];
            mc_tot_hdm_wr = mc_tot_hdm_wr + ch_perf_wr_lines[ci];
        end
    end

    // -------------------------------------------------------------------------
    // CXL.io AXI4-Lite Router (Global 0x800+ vs Per-Channel 0x000..0x7FF)
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        IO_WR_IDLE    = 2'd0,
        IO_WR_FWD_REQ = 2'd1,
        IO_WR_FWD_RSP = 2'd2,
        IO_WR_DONE    = 2'd3
    } io_wr_state_t;

    typedef enum logic [1:0] {
        IO_RD_IDLE    = 2'd0,
        IO_RD_FWD_REQ = 2'd1,
        IO_RD_FWD_RSP = 2'd2,
        IO_RD_DONE    = 2'd3
    } io_rd_state_t;

    io_wr_state_t io_wr_st;
    logic         io_aw_seen, io_w_seen;
    logic [11:0]  io_aw_addr_q;
    logic [31:0]  io_w_data_q;
    logic [3:0]   io_w_strb_q;
    logic [CH_BITS-1:0] io_wr_ch_q;
    logic         io_wr_aw_sent, io_wr_w_sent;
    logic [1:0]   io_bresp_q;

    io_rd_state_t io_rd_st;
    logic [8:0]   io_ar_addr_q;
    logic [CH_BITS-1:0] io_rd_ch_q;
    logic [31:0]  io_rdata_q;
    logic [1:0]   io_rresp_q;

    logic         io_wr_capture;
    logic [11:0]  io_wr_addr_c;
    logic [31:0]  io_wr_data_c;
    logic [3:0]   io_wr_strb_c;

    assign cxl_io_awready = (io_wr_st == IO_WR_IDLE) && !io_aw_seen;
    assign cxl_io_wready  = (io_wr_st == IO_WR_IDLE) && !io_w_seen;
    assign cxl_io_bvalid  = (io_wr_st == IO_WR_DONE);
    assign cxl_io_bresp   = io_bresp_q;

    assign io_wr_capture  = (io_wr_st == IO_WR_IDLE) &&
                            (io_aw_seen || cxl_io_awvalid) &&
                            (io_w_seen  || cxl_io_wvalid);
    assign io_wr_addr_c   = io_aw_seen ? io_aw_addr_q : cxl_io_awaddr;
    assign io_wr_data_c   = io_w_seen  ? io_w_data_q  : cxl_io_wdata;
    assign io_wr_strb_c   = io_w_seen  ? io_w_strb_q  : cxl_io_wstrb;

    assign cxl_io_arready = (io_rd_st == IO_RD_IDLE);
    assign cxl_io_rvalid  = (io_rd_st == IO_RD_DONE);
    assign cxl_io_rdata   = io_rdata_q;
    assign cxl_io_rresp   = io_rresp_q;

    // Global CSR Read Mux
    logic [31:0] mc_global_rd_mux;
    logic [7:0]  busy_pad8, done_pad8;
    always_comb begin
        busy_pad8 = 8'd0;
        done_pad8 = 8'd0;
        busy_pad8[NUM_CHANNELS-1:0] = ch_busy;
        done_pad8[NUM_CHANNELS-1:0] = ch_done_sticky;

        unique case (cxl_io_araddr)
            MC_CSR_DEVICE_ID:     mc_global_rd_mux = MC_DEVICE_ID_VAL;
            MC_CSR_INFO:          mc_global_rd_mux = {NUM_CHANNELS[15:0], 16'd32};
            MC_CSR_GLOBAL_CTRL:   mc_global_rd_mux = {28'd0, mc_irq_en_q, 3'd0};
            MC_CSR_GLOBAL_STATUS: mc_global_rd_mux = {13'd0, mc_any_err, mc_any_busy, mc_all_done, done_pad8, busy_pad8};
            MC_CSR_BCAST_MASK:    mc_global_rd_mux = {{(32-NUM_CHANNELS){1'b0}}, mc_bcast_mask_q};
            MC_CSR_PERF_CYCLES:   mc_global_rd_mux = mc_perf_cycles_q;
            MC_CSR_PERF_HDM_RD:   mc_global_rd_mux = mc_tot_hdm_rd;
            MC_CSR_PERF_HDM_WR:   mc_global_rd_mux = mc_tot_hdm_wr;
            MC_CSR_PERF_CXL_RD:   mc_global_rd_mux = mc_perf_cxl_rd_q;
            MC_CSR_PERF_CXL_WR:   mc_global_rd_mux = mc_perf_cxl_wr_q;
            default:              mc_global_rd_mux = 32'hDEAD_BEEF;
        endcase
    end

    // Drive per-channel AXI4-Lite valid/ready signals
    integer cj;
    always_comb begin
        for (cj = 0; cj < NUM_CHANNELS; cj = cj + 1) begin
            ch_axil_awvalid[cj] = (io_wr_st == IO_WR_FWD_REQ) && (io_wr_ch_q == cj[CH_BITS-1:0]) && !io_wr_aw_sent;
            ch_axil_wvalid[cj]  = (io_wr_st == IO_WR_FWD_REQ) && (io_wr_ch_q == cj[CH_BITS-1:0]) && !io_wr_w_sent;
            ch_axil_bready[cj]  = (io_wr_st == IO_WR_FWD_RSP) && (io_wr_ch_q == cj[CH_BITS-1:0]);
            ch_axil_arvalid[cj] = (io_rd_st == IO_RD_FWD_REQ) && (io_rd_ch_q == cj[CH_BITS-1:0]);
            ch_axil_rready[cj]  = (io_rd_st == IO_RD_FWD_RSP) && (io_rd_ch_q == cj[CH_BITS-1:0]);
        end
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            io_wr_st          <= IO_WR_IDLE;
            io_aw_seen        <= 1'b0;
            io_w_seen         <= 1'b0;
            io_aw_addr_q      <= 12'd0;
            io_w_data_q       <= 32'd0;
            io_w_strb_q       <= 4'd0;
            io_wr_ch_q        <= '0;
            io_wr_aw_sent     <= 1'b0;
            io_wr_w_sent      <= 1'b0;
            io_bresp_q        <= 2'b00;
            io_rd_st          <= IO_RD_IDLE;
            io_ar_addr_q      <= 9'd0;
            io_rd_ch_q        <= '0;
            io_rdata_q        <= 32'd0;
            io_rresp_q        <= 2'b00;
            mc_bcast_mask_q   <= {NUM_CHANNELS{1'b1}};
            mc_irq_en_q       <= 1'b0;
            mc_perf_cycles_q  <= 32'd0;
            mc_clr_perf_pulse <= 1'b0;
            ch_ext_start      <= '0;
            ch_ext_clr_done   <= '0;
            ch_ext_clr_perf   <= '0;
        end else begin
            mc_clr_perf_pulse <= 1'b0;
            ch_ext_start      <= '0;
            ch_ext_clr_done   <= '0;
            ch_ext_clr_perf   <= '0;

            if (mc_clr_perf_pulse) begin
                mc_perf_cycles_q <= 32'd0;
            end else if (mc_any_busy) begin
                mc_perf_cycles_q <= mc_perf_cycles_q + 32'd1;
            end

            // AXI4-Lite Write FSM
            unique case (io_wr_st)
                IO_WR_IDLE: begin
                    if (io_wr_capture) begin
                        io_aw_seen   <= 1'b0;
                        io_w_seen    <= 1'b0;
                        io_aw_addr_q <= io_wr_addr_c;
                        io_w_data_q  <= io_wr_data_c;
                        io_w_strb_q  <= io_wr_strb_c;
                        if (io_wr_addr_c[11]) begin
                            // Global multi-channel CSR write
                            if (io_wr_addr_c == MC_CSR_GLOBAL_CTRL && io_wr_strb_c[0]) begin
                                mc_irq_en_q <= io_wr_data_c[3];
                                if (io_wr_data_c[2]) begin
                                    mc_clr_perf_pulse <= 1'b1;
                                    ch_ext_clr_perf   <= {NUM_CHANNELS{1'b1}};
                                end
                                if (io_wr_data_c[1]) begin
                                    ch_ext_clr_done <= {NUM_CHANNELS{1'b1}};
                                end
                                if (io_wr_data_c[0] && !mc_any_busy) begin
                                    mc_perf_cycles_q <= 32'd0;
                                    ch_ext_start     <= mc_bcast_mask_q;
                                end
                            end else if (io_wr_addr_c == MC_CSR_BCAST_MASK && io_wr_strb_c[0]) begin
                                mc_bcast_mask_q <= io_wr_data_c[NUM_CHANNELS-1:0];
                            end
                            io_bresp_q <= 2'b00;
                            io_wr_st   <= IO_WR_DONE;
                        end else begin
                            io_wr_ch_q    <= io_wr_addr_c[9 +: CH_BITS];
                            io_wr_aw_sent <= 1'b0;
                            io_wr_w_sent  <= 1'b0;
                            io_wr_st      <= IO_WR_FWD_REQ;
                        end
                    end else begin
                        if (cxl_io_awvalid && cxl_io_awready) begin
                            io_aw_seen   <= 1'b1;
                            io_aw_addr_q <= cxl_io_awaddr;
                        end
                        if (cxl_io_wvalid && cxl_io_wready) begin
                            io_w_seen   <= 1'b1;
                            io_w_data_q <= cxl_io_wdata;
                            io_w_strb_q <= cxl_io_wstrb;
                        end
                    end
                end

                IO_WR_FWD_REQ: begin
                    if (ch_axil_awvalid[io_wr_ch_q] && ch_axil_awready[io_wr_ch_q]) begin
                        io_wr_aw_sent <= 1'b1;
                    end
                    if (ch_axil_wvalid[io_wr_ch_q] && ch_axil_wready[io_wr_ch_q]) begin
                        io_wr_w_sent <= 1'b1;
                    end
                    if ((io_wr_aw_sent || (ch_axil_awvalid[io_wr_ch_q] && ch_axil_awready[io_wr_ch_q])) &&
                        (io_wr_w_sent  || (ch_axil_wvalid[io_wr_ch_q]  && ch_axil_wready[io_wr_ch_q]))) begin
                        io_wr_st <= IO_WR_FWD_RSP;
                    end
                end

                IO_WR_FWD_RSP: begin
                    if (ch_axil_bvalid[io_wr_ch_q]) begin
                        io_bresp_q <= ch_axil_bresp[io_wr_ch_q];
                        io_wr_st   <= IO_WR_DONE;
                    end
                end

                IO_WR_DONE: begin
                    if (cxl_io_bready) begin
                        io_wr_st <= IO_WR_IDLE;
                    end
                end
            endcase

            // AXI4-Lite Read FSM
            unique case (io_rd_st)
                IO_RD_IDLE: begin
                    if (cxl_io_arvalid) begin
                        io_ar_addr_q <= cxl_io_araddr[8:0];
                        if (cxl_io_araddr[11]) begin
                            io_rdata_q <= mc_global_rd_mux;
                            io_rresp_q <= 2'b00;
                            io_rd_st   <= IO_RD_DONE;
                        end else begin
                            io_rd_ch_q <= cxl_io_araddr[9 +: CH_BITS];
                            io_rd_st   <= IO_RD_FWD_REQ;
                        end
                    end
                end

                IO_RD_FWD_REQ: begin
                    if (ch_axil_arready[io_rd_ch_q]) begin
                        io_rd_st <= IO_RD_FWD_RSP;
                    end
                end

                IO_RD_FWD_RSP: begin
                    if (ch_axil_rvalid[io_rd_ch_q]) begin
                        io_rdata_q <= ch_axil_rdata[io_rd_ch_q];
                        io_rresp_q <= ch_axil_rresp[io_rd_ch_q];
                        io_rd_st   <= IO_RD_DONE;
                    end
                end

                IO_RD_DONE: begin
                    if (cxl_io_rready) begin
                        io_rd_st <= IO_RD_IDLE;
                    end
                end
            endcase
        end
    end

    // -------------------------------------------------------------------------
    // Pipelined CXL.mem Crossbar + Broadcast Write Aperture (bit ADDR_W-1 == 1)
    //
    // Registers incoming requests (opcode, addr, tag, meta, wdata, wstrb) and
    // issues independently per channel from local pending bitmasks so channel i's
    // ready signal NEVER feeds channel j's request valid or URAM inputs.
    // Also registers read/write responses before driving cxl_mem_rsp_*.
    // -------------------------------------------------------------------------
    typedef enum logic [1:0] {
        XBAR_IDLE  = 2'd0,
        XBAR_ISSUE = 2'd1,
        XBAR_RSP   = 2'd2
    } xbar_state_t;

    xbar_state_t             xbar_st;
    logic                    xbar_is_bcast_q;
    logic [CH_BITS-1:0]      xbar_sel_ch_q;
    logic [3:0]              xbar_opcode_q;
    logic [ADDR_W-1:0]       xbar_local_addr_q;
    logic [15:0]             xbar_tag_q;
    logic [1:0]              xbar_meta_q;
    logic [NUM_CHANNELS-1:0] xbar_req_pend_q;
    logic [NUM_CHANNELS-1:0] xbar_rsp_pend_q;
    logic [3:0]              xbar_rsp_opcode_q;
    logic                    xbar_rsp_poison_q;
    logic                    xbar_rsp_zero_data_q;
    (* shreg_extract = "no" *) logic [511:0] xbar_wdata_q;
    (* shreg_extract = "no" *) logic [63:0]  xbar_wstrb_q;
    (* shreg_extract = "no" *) logic [511:0] xbar_rsp_rdata_q;

    logic                    req_is_bcast;
    logic                    req_is_wr_op;
    logic                    req_oob_unicast;
    logic                    req_oob_bcast;
    logic                    req_bad;
    logic [CH_BITS-1:0]      req_sel_ch;
    logic [ADDR_W-1:0]       req_local_addr;
    logic [NUM_CHANNELS-1:0] req_target_mask;

    assign req_is_bcast    = cxl_mem_req_addr[ADDR_W-1];
    assign req_is_wr_op    = (cxl_mem_req_opcode == CXL_REQ_MEM_WR) ||
                             (cxl_mem_req_opcode == CXL_REQ_MEM_WR_PTL);
    assign req_sel_ch      = cxl_mem_req_addr[CH_ADDR_LSB +: CH_BITS];
    assign req_oob_unicast = (|cxl_mem_req_addr[ADDR_W-2 : CH_ADDR_LSB + CH_BITS]);
    assign req_oob_bcast   = (|cxl_mem_req_addr[ADDR_W-2 : CH_ADDR_LSB]);
    assign req_bad         = req_is_bcast
                             ? (!req_is_wr_op || req_oob_bcast || (mc_bcast_mask_q == '0))
                             : req_oob_unicast;
    assign req_local_addr  = {{(ADDR_W-CH_ADDR_LSB){1'b0}}, cxl_mem_req_addr[CH_ADDR_LSB-1 : 0]};
    assign req_target_mask = req_is_bcast
                             ? mc_bcast_mask_q
                             : ({{(NUM_CHANNELS-1){1'b0}}, 1'b1} << req_sel_ch);

    // Pure flip-flop request ready (0 cross-channel fan-in)
    assign cxl_mem_req_ready = (xbar_st == XBAR_IDLE);

    // Independent per-channel request valid & response ready (pure FF decodes)
    integer ck;
    always_comb begin
        for (ck = 0; ck < NUM_CHANNELS; ck = ck + 1) begin
            ch_mem_req_valid[ck] = (xbar_st == XBAR_ISSUE) && xbar_req_pend_q[ck];
            ch_mem_rsp_ready[ck] = (xbar_st == XBAR_ISSUE) && xbar_rsp_pend_q[ck];
        end
    end

    // Next-cycle pending masks for XBAR_ISSUE
    logic [NUM_CHANNELS-1:0] next_req_pend;
    logic [NUM_CHANNELS-1:0] next_rsp_pend;
    logic                    bcast_any_poison_c;
    integer cn;
    always_comb begin
        next_req_pend      = xbar_req_pend_q;
        next_rsp_pend      = xbar_rsp_pend_q;
        bcast_any_poison_c = 1'b0;
        for (cn = 0; cn < NUM_CHANNELS; cn = cn + 1) begin
            if (ch_mem_req_valid[cn] && ch_mem_req_ready[cn]) begin
                next_req_pend[cn] = 1'b0;
            end
            if (ch_mem_rsp_valid[cn] && ch_mem_rsp_ready[cn]) begin
                next_rsp_pend[cn] = 1'b0;
                if (ch_mem_rsp_poison[cn]) begin
                    bcast_any_poison_c = 1'b1;
                end
            end
        end
    end

    // Registered CXL.mem response outputs
    assign cxl_mem_rsp_valid  = (xbar_st == XBAR_RSP);
    assign cxl_mem_rsp_opcode = xbar_rsp_opcode_q;
    assign cxl_mem_rsp_tag    = xbar_tag_q;
    assign cxl_mem_rsp_meta   = xbar_meta_q;
    assign cxl_mem_rsp_rdata  = xbar_rsp_zero_data_q ? 512'd0 : xbar_rsp_rdata_q;
    assign cxl_mem_rsp_poison = xbar_rsp_poison_q;

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            xbar_st              <= XBAR_IDLE;
            xbar_is_bcast_q      <= 1'b0;
            xbar_sel_ch_q        <= '0;
            xbar_opcode_q        <= 4'd0;
            xbar_local_addr_q    <= {ADDR_W{1'b0}};
            xbar_tag_q           <= 16'd0;
            xbar_meta_q          <= 2'd0;
            xbar_req_pend_q      <= '0;
            xbar_rsp_pend_q      <= '0;
            xbar_rsp_opcode_q    <= 4'd0;
            xbar_rsp_poison_q    <= 1'b0;
            xbar_rsp_zero_data_q <= 1'b0;
            mc_perf_cxl_rd_q     <= 32'd0;
            mc_perf_cxl_wr_q     <= 32'd0;
        end else begin
            if (mc_clr_perf_pulse) begin
                mc_perf_cxl_rd_q <= 32'd0;
                mc_perf_cxl_wr_q <= 32'd0;
            end else if ((xbar_st == XBAR_IDLE) && cxl_mem_req_valid && !req_bad) begin
                if (req_is_wr_op) begin
                    mc_perf_cxl_wr_q <= mc_perf_cxl_wr_q + 32'd1;
                end else begin
                    mc_perf_cxl_rd_q <= mc_perf_cxl_rd_q + 32'd1;
                end
            end

            unique case (xbar_st)
                XBAR_IDLE: begin
                    if (cxl_mem_req_valid) begin
                        xbar_is_bcast_q   <= req_is_bcast;
                        xbar_sel_ch_q     <= req_sel_ch;
                        xbar_opcode_q     <= cxl_mem_req_opcode;
                        xbar_local_addr_q <= req_local_addr;
                        xbar_tag_q        <= cxl_mem_req_tag;
                        xbar_meta_q       <= cxl_mem_req_meta;
                        if (req_bad) begin
                            xbar_req_pend_q      <= '0;
                            xbar_rsp_pend_q      <= '0;
                            xbar_rsp_opcode_q    <= CXL_RSP_ERR;
                            xbar_rsp_poison_q    <= 1'b1;
                            xbar_rsp_zero_data_q <= 1'b1;
                            xbar_st              <= XBAR_RSP;
                        end else begin
                            xbar_req_pend_q      <= req_target_mask;
                            xbar_rsp_pend_q      <= req_target_mask;
                            xbar_rsp_opcode_q    <= CXL_RSP_NDR;
                            xbar_rsp_poison_q    <= 1'b0;
                            xbar_rsp_zero_data_q <= req_is_bcast;
                            xbar_st              <= XBAR_ISSUE;
                        end
                    end
                end

                XBAR_ISSUE: begin
                    xbar_req_pend_q <= next_req_pend;
                    xbar_rsp_pend_q <= next_rsp_pend;

                    if (xbar_is_bcast_q) begin
                        if (bcast_any_poison_c) begin
                            xbar_rsp_poison_q <= 1'b1;
                            xbar_rsp_opcode_q <= CXL_RSP_ERR;
                        end
                    end else begin
                        if (ch_mem_rsp_valid[xbar_sel_ch_q] && ch_mem_rsp_ready[xbar_sel_ch_q]) begin
                            xbar_rsp_opcode_q <= ch_mem_rsp_opcode[xbar_sel_ch_q];
                            xbar_rsp_poison_q <= ch_mem_rsp_poison[xbar_sel_ch_q];
                            xbar_tag_q        <= ch_mem_rsp_tag[xbar_sel_ch_q];
                            xbar_meta_q       <= ch_mem_rsp_meta[xbar_sel_ch_q];
                        end
                    end

                    if ((next_req_pend == '0) && (next_rsp_pend == '0)) begin
                        xbar_st <= XBAR_RSP;
                    end
                end

                XBAR_RSP: begin
                    if (cxl_mem_rsp_ready) begin
                        xbar_st <= XBAR_IDLE;
                    end
                end

                default: xbar_st <= XBAR_IDLE;
            endcase
        end
    end

    // Wide 512-bit crossbar payload registers without async reset fanout
    always_ff @(posedge clk) begin
        if ((xbar_st == XBAR_IDLE) && cxl_mem_req_valid) begin
            xbar_wdata_q <= cxl_mem_req_wdata;
            xbar_wstrb_q <= cxl_mem_req_wstrb;
        end
        if ((xbar_st == XBAR_ISSUE) && !xbar_is_bcast_q &&
            ch_mem_rsp_valid[xbar_sel_ch_q] && ch_mem_rsp_ready[xbar_sel_ch_q]) begin
            xbar_rsp_rdata_q <= ch_mem_rsp_rdata[xbar_sel_ch_q];
        end
    end

    // -------------------------------------------------------------------------
    // Instantiate `NUM_CHANNELS` Independent CXL-NMC Channels
    // -------------------------------------------------------------------------
    genvar ch;
    generate
        for (ch = 0; ch < NUM_CHANNELS; ch = ch + 1) begin : gen_cxl_channel
            // Per-channel local registered reset tree (breaks cross-SLR async reset fanout)
            (* ASYNC_REG = "TRUE" *) logic l_rst_n_s1_q;
            (* MAX_FANOUT = 512 *)   logic l_rst_n_eng_q;
            (* MAX_FANOUT = 512 *)   logic l_rst_n_sys_q;

            always_ff @(posedge clk or negedge rst_n) begin
                if (!rst_n) begin
                    l_rst_n_s1_q <= 1'b0;
                end else begin
                    l_rst_n_s1_q <= 1'b1;
                end
            end

            always_ff @(posedge clk) begin
                l_rst_n_eng_q <= l_rst_n_s1_q;
                l_rst_n_sys_q <= l_rst_n_s1_q;
            end

            logic              l_start_pulse, l_perf_clr_pulse;
            logic [31:0]       l_cfg_rows, l_cfg_chunks;
            logic [2:0]        l_cfg_k_bits;
            logic              l_cfg_rht_en, l_cfg_bypass_act_sram;
            logic [ADDR_W-1:0] l_addr_nibs, l_addr_twists, l_addr_act, l_addr_out, l_addr_rht;
            logic              l_cxl_mem_en;
            logic              l_done_pulse, l_err_pulse;
            logic [31:0]       l_perf_cycles, l_perf_cxl_rd, l_perf_cxl_wr;
            /* verilator lint_off UNUSEDSIGNAL */
            logic              l_irq_unused;
            /* verilator lint_on UNUSEDSIGNAL */

            logic                   l_nmc_req_valid, l_nmc_req_ready, l_nmc_req_we;
            logic [LINE_ADDR_W-1:0] l_nmc_req_line;
            logic [511:0]           l_nmc_req_wdata, l_nmc_rsp_rdata;
            logic [63:0]            l_nmc_req_wstrb;
            logic                   l_nmc_rsp_valid, l_nmc_rsp_ready;

            logic                   l_hdm_req_valid, l_hdm_req_ready, l_hdm_req_we;
            logic [LINE_ADDR_W-1:0] l_hdm_req_line;
            logic [511:0]           l_hdm_req_wdata, l_hdm_rsp_rdata;
            logic [63:0]            l_hdm_req_wstrb;
            logic                   l_hdm_rsp_valid, l_hdm_rsp_ready;

            cxl_io_csr #(
                .LINE_ADDR_W(LINE_ADDR_W),
                .ADDR_W     (ADDR_W)
            ) u_csr (
                .clk                 (clk),
                .rst_n               (l_rst_n_sys_q),
                .s_axil_awaddr       ({3'd0, io_aw_addr_q[8:0]}),
                .s_axil_awvalid      (ch_axil_awvalid[ch]),
                .s_axil_awready      (ch_axil_awready[ch]),
                .s_axil_wdata        (io_w_data_q),
                .s_axil_wstrb        (io_w_strb_q),
                .s_axil_wvalid       (ch_axil_wvalid[ch]),
                .s_axil_wready       (ch_axil_wready[ch]),
                .s_axil_bresp        (ch_axil_bresp[ch]),
                .s_axil_bvalid       (ch_axil_bvalid[ch]),
                .s_axil_bready       (ch_axil_bready[ch]),
                .s_axil_araddr       ({3'd0, io_ar_addr_q[8:0]}),
                .s_axil_arvalid      (ch_axil_arvalid[ch]),
                .s_axil_arready      (ch_axil_arready[ch]),
                .s_axil_rdata        (ch_axil_rdata[ch]),
                .s_axil_rresp        (ch_axil_rresp[ch]),
                .s_axil_rvalid       (ch_axil_rvalid[ch]),
                .s_axil_rready       (ch_axil_rready[ch]),
                .ext_start_pulse     (ch_ext_start[ch]),
                .ext_clr_done_pulse  (ch_ext_clr_done[ch]),
                .ext_clr_perf_pulse  (ch_ext_clr_perf[ch]),
                .start_pulse         (l_start_pulse),
                .perf_clr_pulse      (l_perf_clr_pulse),
                .cfg_rows            (l_cfg_rows),
                .cfg_chunks          (l_cfg_chunks),
                .cfg_k_bits          (l_cfg_k_bits),
                .cfg_rht_en          (l_cfg_rht_en),
                .cfg_bypass_act_sram (l_cfg_bypass_act_sram),
                .addr_nibs           (l_addr_nibs),
                .addr_twists         (l_addr_twists),
                .addr_act            (l_addr_act),
                .addr_out            (l_addr_out),
                .addr_rht_signs      (l_addr_rht),
                .cxl_mem_en_out      (l_cxl_mem_en),
                .nmc_busy            (ch_busy[ch]),
                .nmc_done_pulse      (l_done_pulse),
                .nmc_err_cfg_pulse   (l_err_pulse),
                .perf_nmc_cycles     (l_perf_cycles),
                .perf_nmc_rd_lines   (ch_perf_rd_lines[ch]),
                .perf_nmc_wr_lines   (ch_perf_wr_lines[ch]),
                .perf_cxl_rd_lines   (l_perf_cxl_rd),
                .perf_cxl_wr_lines   (l_perf_cxl_wr),
                .done_sticky_out     (ch_done_sticky[ch]),
                .err_cfg_sticky_out  (ch_err_sticky[ch]),
                .irq_out             (l_irq_unused)
            );

            twindragon_htwist_engine #(
                .LINE_ADDR_W    (LINE_ADDR_W),
                .ADDR_W         (ADDR_W),
                .ACT_W          (ACT_W),
                .ACT_SRAM_ADDR_W(ACT_SRAM_ADDR_W)
            ) u_engine (
                .clk                   (clk),
                .rst_n                 (l_rst_n_eng_q),
                .start_pulse           (l_start_pulse),
                .perf_clr_pulse        (l_perf_clr_pulse),
                .cfg_rows              (l_cfg_rows),
                .cfg_chunks            (l_cfg_chunks),
                .cfg_k_bits            (l_cfg_k_bits),
                .cfg_rht_en            (l_cfg_rht_en),
                .cfg_bypass_act_sram   (l_cfg_bypass_act_sram),
                .addr_nibs             (l_addr_nibs),
                .addr_twists           (l_addr_twists),
                .addr_act              (l_addr_act),
                .addr_out              (l_addr_out),
                .addr_rht_signs        (l_addr_rht),
                .busy                  (ch_busy[ch]),
                .done_pulse            (l_done_pulse),
                .err_invalid_cfg_pulse (l_err_pulse),
                .perf_nmc_cycles       (l_perf_cycles),
                .perf_nmc_rd_lines     (ch_perf_rd_lines[ch]),
                .perf_nmc_wr_lines     (ch_perf_wr_lines[ch]),
                .mem_req_valid         (l_nmc_req_valid),
                .mem_req_ready         (l_nmc_req_ready),
                .mem_req_we            (l_nmc_req_we),
                .mem_req_line_addr     (l_nmc_req_line),
                .mem_req_wdata         (l_nmc_req_wdata),
                .mem_req_wstrb         (l_nmc_req_wstrb),
                .mem_rsp_valid         (l_nmc_rsp_valid),
                .mem_rsp_ready         (l_nmc_rsp_ready),
                .mem_rsp_rdata         (l_nmc_rsp_rdata)
            );

            cxl_hdm_arbiter #(
                .LINE_ADDR_W(LINE_ADDR_W),
                .ADDR_W     (ADDR_W)
            ) u_arbiter (
                .clk                (clk),
                .rst_n              (l_rst_n_sys_q),
                .nmc_busy           (ch_busy[ch]),
                .cxl_mem_en         (l_cxl_mem_en),
                .perf_clr_pulse     (l_perf_clr_pulse),
                .cxl_mem_req_valid  (ch_mem_req_valid[ch]),
                .cxl_mem_req_ready  (ch_mem_req_ready[ch]),
                .cxl_mem_req_opcode (xbar_opcode_q),
                .cxl_mem_req_addr   (xbar_local_addr_q),
                .cxl_mem_req_tag    (xbar_tag_q),
                .cxl_mem_req_meta   (xbar_meta_q),
                .cxl_mem_req_wdata  (xbar_wdata_q),
                .cxl_mem_req_wstrb  (xbar_wstrb_q),
                .cxl_mem_rsp_valid  (ch_mem_rsp_valid[ch]),
                .cxl_mem_rsp_ready  (ch_mem_rsp_ready[ch]),
                .cxl_mem_rsp_opcode (ch_mem_rsp_opcode[ch]),
                .cxl_mem_rsp_tag    (ch_mem_rsp_tag[ch]),
                .cxl_mem_rsp_meta   (ch_mem_rsp_meta[ch]),
                .cxl_mem_rsp_rdata  (ch_mem_rsp_rdata[ch]),
                .cxl_mem_rsp_poison (ch_mem_rsp_poison[ch]),
                .nmc_req_valid      (l_nmc_req_valid),
                .nmc_req_ready      (l_nmc_req_ready),
                .nmc_req_we         (l_nmc_req_we),
                .nmc_req_line_addr  (l_nmc_req_line),
                .nmc_req_wdata      (l_nmc_req_wdata),
                .nmc_req_wstrb      (l_nmc_req_wstrb),
                .nmc_rsp_valid      (l_nmc_rsp_valid),
                .nmc_rsp_ready      (l_nmc_rsp_ready),
                .nmc_rsp_rdata      (l_nmc_rsp_rdata),
                .hdm_req_valid      (l_hdm_req_valid),
                .hdm_req_ready      (l_hdm_req_ready),
                .hdm_req_we         (l_hdm_req_we),
                .hdm_req_line_addr  (l_hdm_req_line),
                .hdm_req_wdata      (l_hdm_req_wdata),
                .hdm_req_wstrb      (l_hdm_req_wstrb),
                .hdm_rsp_valid      (l_hdm_rsp_valid),
                .hdm_rsp_ready      (l_hdm_rsp_ready),
                .hdm_rsp_rdata      (l_hdm_rsp_rdata),
                .perf_cxl_rd_lines  (l_perf_cxl_rd),
                .perf_cxl_wr_lines  (l_perf_cxl_wr)
            );

            cxl_hdm_ram #(
                .LINE_ADDR_W(LINE_ADDR_W)
            ) u_hdm_ram (
                .clk           (clk),
                .rst_n         (l_rst_n_sys_q),
                .req_valid     (l_hdm_req_valid),
                .req_ready     (l_hdm_req_ready),
                .req_we        (l_hdm_req_we),
                .req_line_addr (l_hdm_req_line),
                .req_wdata     (l_hdm_req_wdata),
                .req_wstrb     (l_hdm_req_wstrb),
                .rsp_valid     (l_hdm_rsp_valid),
                .rsp_ready     (l_hdm_rsp_ready),
                .rsp_rdata     (l_hdm_rsp_rdata)
            );
        end
    endgenerate

endmodule

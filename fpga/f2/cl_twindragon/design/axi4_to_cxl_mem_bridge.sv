// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// AXI4 (512-bit AWS F2 sh_cl_dma_pcis) -> CXL.mem (512-bit Cacheline) Bridge
//
// Translates multi-beat 64-byte AXI4 INCR bursts from AWS F2's XDMA shell
// (AppPF BAR4) into 64-byte CXL.mem MemWr / MemWrPtl / MemRd transactions for
// `twindragon_cxl_multichan_top`.
//
// Timing-hardened for 250 MHz VU47P closure:
//   - All CXL.mem request outputs (wdata, wstrb, opcode, addr, valid) and AXI4
//     read-response outputs (rdata, rresp, rvalid) are registered in flip-flops.
//   - Zero combinational path from s_axi_wstrb/wvalid -> s_axi_wready or
//     s_axi_rready -> cxl_mem_rsp_ready.
//   - Broadcast aperture mapping: bit 28 (0x1000_0000) or bit 39 -> bit 39.
// =============================================================================
`timescale 1ns/1ps
`include "twindragon_cxl_defs.svh"

module axi4_to_cxl_mem_bridge #(
    parameter int ADDR_W    = 40,
    parameter int ID_W      = 16,
    parameter int BCAST_BIT = 28
) (
    input  logic               clk,
    input  logic               rst_n,

    // AXI4 Slave (AWS F2 sh_cl_dma_pcis, 512-bit / 64B beats)
    input  logic [ID_W-1:0]    s_axi_awid,
    input  logic [63:0]        s_axi_awaddr,
    input  logic [7:0]         s_axi_awlen,
    input  logic               s_axi_awvalid,
    output logic               s_axi_awready,

    input  logic [511:0]       s_axi_wdata,
    input  logic [63:0]        s_axi_wstrb,
    input  logic               s_axi_wlast,
    input  logic               s_axi_wvalid,
    output logic               s_axi_wready,

    output logic [ID_W-1:0]    s_axi_bid,
    output logic [1:0]         s_axi_bresp,
    output logic               s_axi_bvalid,
    input  logic               s_axi_bready,

    input  logic [ID_W-1:0]    s_axi_arid,
    input  logic [63:0]        s_axi_araddr,
    input  logic [7:0]         s_axi_arlen,
    input  logic               s_axi_arvalid,
    output logic               s_axi_arready,

    output logic [ID_W-1:0]    s_axi_rid,
    output logic [511:0]       s_axi_rdata,
    output logic [1:0]         s_axi_rresp,
    output logic               s_axi_rlast,
    output logic               s_axi_rvalid,
    input  logic               s_axi_rready,

    // CXL.mem 512-bit Cacheline Master -> twindragon_cxl_multichan_top
    output logic               cxl_mem_req_valid,
    input  logic               cxl_mem_req_ready,
    output logic [3:0]         cxl_mem_req_opcode,
    output logic [ADDR_W-1:0]  cxl_mem_req_addr,
    output logic [15:0]        cxl_mem_req_tag,
    output logic [1:0]         cxl_mem_req_meta,
    output logic [511:0]       cxl_mem_req_wdata,
    output logic [63:0]        cxl_mem_req_wstrb,

    input  logic               cxl_mem_rsp_valid,
    output logic               cxl_mem_rsp_ready,
    input  logic [3:0]         cxl_mem_rsp_opcode,
    input  logic [15:0]        cxl_mem_rsp_tag,
    input  logic [1:0]         cxl_mem_rsp_meta,
    input  logic [511:0]       cxl_mem_rsp_rdata,
    input  logic               cxl_mem_rsp_poison
);

    typedef enum logic [2:0] {
        ST_IDLE    = 3'd0,
        ST_WR_CAP  = 3'd1, // Capture AXI W beat into local FFs (s_axi_wready=1)
        ST_WR_SEND = 3'd2, // Drive registered CXL.mem MemWr/MemWrPtl request
        ST_WR_RSP  = 3'd3, // Wait for CXL.mem NDR/ERR response
        ST_WR_B    = 3'd4, // Send AXI B response
        ST_RD_REQ  = 3'd5, // Drive registered CXL.mem MemRd request
        ST_RD_RSP  = 3'd6, // Capture CXL.mem DRS/ERR response into local FFs
        ST_RD_OUT  = 3'd7  // Send registered AXI R beat
    } br_state_t;

    br_state_t            st;
    logic [ID_W-1:0]      cur_id_q;
    logic [BCAST_BIT-1:0] cur_off_q;
    logic                 cur_bcast_q;
    logic [7:0]           beats_left_q;
    logic                 wr_last_q;
    logic                 bresp_err_q;

    // Registered beat payload buffers (no reset needed on wide data)
    (* shreg_extract = "no" *) logic [511:0] wdata_q;
    (* shreg_extract = "no" *) logic [63:0]  wstrb_q;
    logic                 wfull_q;
    (* shreg_extract = "no" *) logic [511:0] rdata_q;
    logic                 rpoison_q;

    /* verilator lint_off UNUSEDSIGNAL */
    logic [3:0]  unused_rsp_op;
    logic [15:0] unused_rsp_tag;
    logic [1:0]  unused_rsp_meta;
    logic [63:0] unused_awaddr_hi;
    logic [63:0] unused_araddr_hi;
    /* verilator lint_on UNUSEDSIGNAL */
    assign unused_rsp_op    = cxl_mem_rsp_opcode;
    assign unused_rsp_tag   = cxl_mem_rsp_tag;
    assign unused_rsp_meta  = cxl_mem_rsp_meta;
    assign unused_awaddr_hi = s_axi_awaddr;
    assign unused_araddr_hi = s_axi_araddr;

    // AXI4 AW / AR acceptance (single active burst at a time, write priority on tie)
    assign s_axi_awready = (st == ST_IDLE);
    assign s_axi_arready = (st == ST_IDLE) && !s_axi_awvalid;

    // AXI4 W acceptance is purely a local FSM state decode (0 external fan-in!)
    assign s_axi_wready  = (st == ST_WR_CAP);

    // Registered CXL.mem Request outputs
    assign cxl_mem_req_valid  = (st == ST_WR_SEND) || (st == ST_RD_REQ);
    assign cxl_mem_req_opcode = (st == ST_RD_REQ)
                                ? CXL_REQ_MEM_RD
                                : (wfull_q ? CXL_REQ_MEM_WR : CXL_REQ_MEM_WR_PTL);
    assign cxl_mem_req_addr   = {cur_bcast_q, {(ADDR_W - 1 - BCAST_BIT){1'b0}}, cur_off_q};
    assign cxl_mem_req_tag    = cur_id_q[15:0];
    assign cxl_mem_req_meta   = 2'b00;
    assign cxl_mem_req_wdata  = wdata_q;
    assign cxl_mem_req_wstrb  = wstrb_q;

    // AXI4 B response
    assign s_axi_bvalid  = (st == ST_WR_B);
    assign s_axi_bid     = cur_id_q;
    assign s_axi_bresp   = bresp_err_q ? 2'b10 : 2'b00;

    // CXL.mem response ready is purely a local FSM state decode
    assign cxl_mem_rsp_ready = (st == ST_WR_RSP) || (st == ST_RD_RSP);

    // Registered AXI4 R response
    assign s_axi_rvalid  = (st == ST_RD_OUT);
    assign s_axi_rid     = cur_id_q;
    assign s_axi_rdata   = rdata_q;
    assign s_axi_rresp   = rpoison_q ? 2'b10 : 2'b00;
    assign s_axi_rlast   = (beats_left_q == 8'd0);

    always_ff @(posedge clk) begin
        if (!rst_n) begin
            st           <= ST_IDLE;
            cur_id_q     <= '0;
            cur_off_q    <= '0;
            cur_bcast_q  <= 1'b0;
            beats_left_q <= 8'd0;
            wr_last_q    <= 1'b0;
            bresp_err_q  <= 1'b0;
            wfull_q      <= 1'b0;
            rpoison_q    <= 1'b0;
        end else begin
            unique case (st)
                ST_IDLE: begin
                    if (s_axi_awvalid) begin
                        cur_id_q     <= s_axi_awid;
                        cur_off_q    <= {s_axi_awaddr[BCAST_BIT-1:6], 6'd0};
                        cur_bcast_q  <= s_axi_awaddr[BCAST_BIT] || s_axi_awaddr[ADDR_W-1];
                        beats_left_q <= s_axi_awlen;
                        wr_last_q    <= 1'b0;
                        bresp_err_q  <= 1'b0;
                        st           <= ST_WR_CAP;
                    end else if (s_axi_arvalid) begin
                        cur_id_q     <= s_axi_arid;
                        cur_off_q    <= {s_axi_araddr[BCAST_BIT-1:6], 6'd0};
                        cur_bcast_q  <= s_axi_araddr[BCAST_BIT] || s_axi_araddr[ADDR_W-1];
                        beats_left_q <= s_axi_arlen;
                        st           <= ST_RD_REQ;
                    end
                end

                ST_WR_CAP: begin
                    if (s_axi_wvalid) begin
                        wfull_q   <= (&s_axi_wstrb);
                        wr_last_q <= (beats_left_q == 8'd0) || s_axi_wlast;
                        st        <= ST_WR_SEND;
                    end
                end

                ST_WR_SEND: begin
                    if (cxl_mem_req_ready) begin
                        cur_off_q    <= cur_off_q + {{(BCAST_BIT-7){1'b0}}, 7'd64};
                        beats_left_q <= beats_left_q - 8'd1;
                        st           <= ST_WR_RSP;
                    end
                end

                ST_WR_RSP: begin
                    if (cxl_mem_rsp_valid) begin
                        if (cxl_mem_rsp_poison) begin
                            bresp_err_q <= 1'b1;
                        end
                        if (wr_last_q) begin
                            st <= ST_WR_B;
                        end else begin
                            st <= ST_WR_CAP;
                        end
                    end
                end

                ST_WR_B: begin
                    if (s_axi_bready) begin
                        st <= ST_IDLE;
                    end
                end

                ST_RD_REQ: begin
                    if (cxl_mem_req_ready) begin
                        st <= ST_RD_RSP;
                    end
                end

                ST_RD_RSP: begin
                    if (cxl_mem_rsp_valid) begin
                        rpoison_q <= cxl_mem_rsp_poison;
                        st        <= ST_RD_OUT;
                    end
                end

                ST_RD_OUT: begin
                    if (s_axi_rready) begin
                        if (beats_left_q == 8'd0) begin
                            st <= ST_IDLE;
                        end else begin
                            cur_off_q    <= cur_off_q + {{(BCAST_BIT-7){1'b0}}, 7'd64};
                            beats_left_q <= beats_left_q - 8'd1;
                            st           <= ST_RD_REQ;
                        end
                    end
                end

                default: st <= ST_IDLE;
            endcase
        end
    end

    // Wide 512-bit datapath capture registers without reset fanout
    always_ff @(posedge clk) begin
        if (st == ST_WR_CAP && s_axi_wvalid) begin
            wdata_q <= s_axi_wdata;
            wstrb_q <= s_axi_wstrb;
        end
        if (st == ST_RD_RSP && cxl_mem_rsp_valid) begin
            rdata_q <= cxl_mem_rsp_rdata;
        end
    end

endmodule

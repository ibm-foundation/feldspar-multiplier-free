// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 Self-Checking Live-Silicon Hardware BIST Top-Level (Novums.co)
//
// Targets ANY AMD/Xilinx FPGA board (Arty A7-100T, Nexys Video, ZCU104, U250):
//   1. Instantiates real `twindragon_cxl_device_top` (32 parallel zero-DSP PEs +
//      shared T16 + RHT-64 + 16 KiB BRAM activation SRAM + 64 KiB HDM RAM).
//   2. Streams a real Rust-quantized 128x512 H4-Twist matrix (65,536 weights)
//      from on-chip BRAM ROM into local HDM via CXL.mem.
//   3. Configures CXL.io CSRs, runs hardware matvec, reads back all 128 int64
//      results, and compares every single bit against the golden Rust int64 ROM.
//   4. Emits a human-readable 115200-baud UART telemetry banner (repeating
//      every ~2 seconds) and drives live status LEDs:
//        led[0] = heartbeat, led[1] = done, led[2] = PASS (0 errs), led[3] = FAIL
// =============================================================================
`timescale 1ns/1ps
`include "twindragon_cxl_defs.svh"

module twindragon_novums_bist_top #(
    parameter int    CLK_HZ       = 100_000_000,
    parameter int    BAUD_RATE    = 115_200,
    parameter int    ACT_W        = 16,
    parameter int    REPEAT_CLKS  = 200_000_000, // Repeat UART banner every 2s
    parameter string INIT_HEX     = "rom/bist_hdm_init.mem",
    parameter string EXP_HEX      = "rom/bist_exp_out.mem"
) (
    input  logic       clk,
    input  logic       rst_n,
    output logic       uart_tx_pin,
    output logic [3:0] led
);

`include "bist_params.svh"

    localparam int CLKS_PER_BIT = (CLK_HZ / BAUD_RATE);
    localparam int LINE_ADDR_W  = 10; // 1024 x 64B = 64 KiB local HDM
    localparam int ADDR_W       = 40;

    // Power-on reset stretcher so boards without external reset button start cleanly
    logic [7:0] por_cnt = 8'd0;
    logic       por_rst_n;
    always_ff @(posedge clk) begin
        if (!rst_n) begin
            por_cnt <= 8'd0;
        end else if (por_cnt != 8'hFF) begin
            por_cnt <= por_cnt + 8'd1;
        end
    end
    assign por_rst_n = rst_n && (por_cnt == 8'hFF);

    // -------------------------------------------------------------------------
    // Preloaded Golden Rust Vector ROMs (BRAM)
    // -------------------------------------------------------------------------
    (* rom_style = "block" *)
    logic [511:0] init_rom [0:BIST_INIT_LINES-1];
    (* rom_style = "block" *)
    logic [63:0]  exp_rom  [0:BIST_ROWS-1];

    initial begin
        $readmemh(INIT_HEX, init_rom);
        $readmemh(EXP_HEX,  exp_rom);
    end

    // -------------------------------------------------------------------------
    // Instantiate Real Twindragon CXL Device (32 PEs, Shared T16, 0 DSP48)
    // -------------------------------------------------------------------------
    logic [11:0] cxl_io_awaddr, cxl_io_araddr;
    logic        cxl_io_awvalid, cxl_io_awready;
    logic [31:0] cxl_io_wdata, cxl_io_rdata;
    logic [3:0]  cxl_io_wstrb;
    logic        cxl_io_wvalid, cxl_io_wready;
    logic [1:0]  cxl_io_bresp, cxl_io_rresp;
    logic        cxl_io_bvalid, cxl_io_bready;
    logic        cxl_io_arvalid, cxl_io_arready;
    logic        cxl_io_rvalid, cxl_io_rready;

    logic              cxl_mem_req_valid, cxl_mem_req_ready;
    logic [3:0]        cxl_mem_req_opcode;
    logic [ADDR_W-1:0] cxl_mem_req_addr;
    logic [15:0]       cxl_mem_req_tag;
    logic [1:0]        cxl_mem_req_meta;
    logic [511:0]      cxl_mem_req_wdata;
    logic [63:0]       cxl_mem_req_wstrb;

    logic              cxl_mem_rsp_valid, cxl_mem_rsp_ready;
    logic [3:0]        cxl_mem_rsp_opcode;
    logic [15:0]       cxl_mem_rsp_tag;
    logic [1:0]        cxl_mem_rsp_meta;
    logic [511:0]      cxl_mem_rsp_rdata;
    logic              cxl_mem_rsp_poison;
    logic              irq_out;

    twindragon_cxl_device_top #(
        .LINE_ADDR_W     (LINE_ADDR_W),
        .ADDR_W          (ADDR_W),
        .ACT_W           (ACT_W),
        .ACT_SRAM_ADDR_W (8)
    ) u_dut (
        .clk                (clk),
        .rst_n              (por_rst_n),
        .cxl_io_awaddr      (cxl_io_awaddr),
        .cxl_io_awvalid     (cxl_io_awvalid),
        .cxl_io_awready     (cxl_io_awready),
        .cxl_io_wdata       (cxl_io_wdata),
        .cxl_io_wstrb       (cxl_io_wstrb),
        .cxl_io_wvalid      (cxl_io_wvalid),
        .cxl_io_wready      (cxl_io_wready),
        .cxl_io_bresp       (cxl_io_bresp),
        .cxl_io_bvalid      (cxl_io_bvalid),
        .cxl_io_bready      (cxl_io_bready),
        .cxl_io_araddr      (cxl_io_araddr),
        .cxl_io_arvalid     (cxl_io_arvalid),
        .cxl_io_arready     (cxl_io_arready),
        .cxl_io_rdata       (cxl_io_rdata),
        .cxl_io_rresp       (cxl_io_rresp),
        .cxl_io_rvalid      (cxl_io_rvalid),
        .cxl_io_rready      (cxl_io_rready),
        .cxl_mem_req_valid  (cxl_mem_req_valid),
        .cxl_mem_req_ready  (cxl_mem_req_ready),
        .cxl_mem_req_opcode (cxl_mem_req_opcode),
        .cxl_mem_req_addr   (cxl_mem_req_addr),
        .cxl_mem_req_tag    (cxl_mem_req_tag),
        .cxl_mem_req_meta   (cxl_mem_req_meta),
        .cxl_mem_req_wdata  (cxl_mem_req_wdata),
        .cxl_mem_req_wstrb  (cxl_mem_req_wstrb),
        .cxl_mem_rsp_valid  (cxl_mem_rsp_valid),
        .cxl_mem_rsp_ready  (cxl_mem_rsp_ready),
        .cxl_mem_rsp_opcode (cxl_mem_rsp_opcode),
        .cxl_mem_rsp_tag    (cxl_mem_rsp_tag),
        .cxl_mem_rsp_meta   (cxl_mem_rsp_meta),
        .cxl_mem_rsp_rdata  (cxl_mem_rsp_rdata),
        .cxl_mem_rsp_poison (cxl_mem_rsp_poison),
        .irq_out            (irq_out)
    );

    // -------------------------------------------------------------------------
    // UART Transmitter
    // -------------------------------------------------------------------------
    logic [7:0] uart_byte;
    logic       uart_valid, uart_ready;

    uart_tx #(
        .CLKS_PER_BIT (CLKS_PER_BIT)
    ) u_uart (
        .clk      (clk),
        .rst_n    (por_rst_n),
        .tx_data  (uart_byte),
        .tx_valid (uart_valid),
        .tx_ready (uart_ready),
        .tx_pin   (uart_tx_pin)
    );

    // Hex nibble to ASCII
    function automatic logic [7:0] hex_ascii(input logic [3:0] n);
        hex_ascii = (n < 4'd10) ? (8'h30 + {4'd0, n}) : (8'h41 + {4'd0, n - 4'd10});
    endfunction

    // -------------------------------------------------------------------------
    // Self-Checking BIST Controller FSM
    // -------------------------------------------------------------------------
    typedef enum logic [3:0] {
        B_LOAD_RD_ROM  = 4'd0,
        B_LOAD_REQ     = 4'd1,
        B_LOAD_RSP     = 4'd2,
        B_CSR_WR_REQ   = 4'd3,
        B_CSR_WR_RSP   = 4'd4,
        B_POLL_REQ     = 4'd5,
        B_POLL_RSP     = 4'd6,
        B_RD_PERF_REQ  = 4'd7,
        B_RD_PERF_RSP  = 4'd8,
        B_VERIFY_REQ   = 4'd9,
        B_VERIFY_RSP   = 4'd10,
        B_VERIFY_CMP   = 4'd11,
        B_UART_SEND    = 4'd12,
        B_WAIT_REPEAT  = 4'd13
    } bist_st_t;

    bist_st_t     st;
    logic [10:0]  line_idx;
    logic [511:0] rom_line_q;
    logic [4:0]   csr_step;
    logic [2:0]   perf_step;
    logic [7:0]   cmp_row;
    logic [2:0]   cmp_lane;
    logic [511:0] out_line_q;
    logic [63:0]  exp_val_q;

    // Captured hardware telemetry
    logic [31:0]  dev_id_q;
    logic [31:0]  dvsec_q;
    logic [31:0]  cycles_q;
    logic [31:0]  hdm_rd_q;
    logic [31:0]  err_cnt_q;
    logic [63:0]  y0_q;
    logic         bist_done_q;
    logic [7:0]   msg_idx;
    logic [31:0]  rep_cnt;
    logic [24:0]  hb_cnt;

    // CSR configuration script table (14 writes)
    logic [8:0]  cfg_addr_c;
    logic [31:0] cfg_data_c;
    always_comb begin
        unique case (csr_step)
            5'd0:  begin cfg_addr_c = CSR_CFG_ROWS;       cfg_data_c = BIST_ROWS[31:0];       end
            5'd1:  begin cfg_addr_c = CSR_CFG_CHUNKS;     cfg_data_c = BIST_CHUNKS[31:0];     end
            5'd2:  begin cfg_addr_c = CSR_CFG_K_BITS;     cfg_data_c = BIST_K_BITS[31:0];     end
            5'd3:  begin cfg_addr_c = CSR_ADDR_NIBS_LO;   cfg_data_c = BIST_ADDR_NIBS[31:0];  end
            5'd4:  begin cfg_addr_c = CSR_ADDR_NIBS_HI;   cfg_data_c = 32'd0;                 end
            5'd5:  begin cfg_addr_c = CSR_ADDR_TWISTS_LO; cfg_data_c = BIST_ADDR_TWISTS[31:0];end
            5'd6:  begin cfg_addr_c = CSR_ADDR_TWISTS_HI; cfg_data_c = 32'd0;                 end
            5'd7:  begin cfg_addr_c = CSR_ADDR_ACT_LO;    cfg_data_c = BIST_ADDR_ACT[31:0];   end
            5'd8:  begin cfg_addr_c = CSR_ADDR_ACT_HI;    cfg_data_c = 32'd0;                 end
            5'd9:  begin cfg_addr_c = CSR_ADDR_OUT_LO;    cfg_data_c = BIST_ADDR_OUT[31:0];   end
            5'd10: begin cfg_addr_c = CSR_ADDR_OUT_HI;    cfg_data_c = 32'd0;                 end
            5'd11: begin cfg_addr_c = CSR_CFG_FLAGS;      cfg_data_c = 32'd0;                 end
            5'd12: begin cfg_addr_c = CSR_CTRL;           cfg_data_c = 32'h0000_0006;         end // CLR
            default: begin cfg_addr_c = CSR_CTRL;         cfg_data_c = 32'h0000_0001;         end // START
        endcase
    end

    // Performance/ID readback addresses (4 reads)
    logic [8:0] perf_addr_c;
    always_comb begin
        unique case (perf_step)
            3'd0: perf_addr_c = CSR_DEVICE_ID;
            3'd1: perf_addr_c = CSR_DVSEC_HDR1;
            3'd2: perf_addr_c = CSR_PERF_NMC_CYCLES;
            default: perf_addr_c = CSR_PERF_NMC_RD_LINES;
        endcase
    end

    // Compact 96-byte ASCII report string:
    // "TWINDRAGON H4 128x512 0DSP ID=XXXXXXXX DV=XXXXXXXX CYC=XXXXXXXX RD=XXXXXXXX ERR=XXXX Y0=XXXXXXXXXXXXXXXX PASS\r\n"
    localparam int MSG_LEN = 110;
    logic [7:0] msg_char;
    always_comb begin
        unique case (msg_idx)
            8'd0:  msg_char = "F";  8'd1:  msg_char = "E";  8'd2:  msg_char = "L";  8'd3:  msg_char = "D";
            8'd4:  msg_char = "S";  8'd5:  msg_char = "P";  8'd6:  msg_char = "A";  8'd7:  msg_char = "R";
            8'd8:  msg_char = " ";  8'd9:  msg_char = "H";  8'd10: msg_char = "4";  8'd11: msg_char = " ";
            8'd12: msg_char = "1";  8'd13: msg_char = "2";  8'd14: msg_char = "8";  8'd15: msg_char = "x";
            8'd16: msg_char = "5";  8'd17: msg_char = "1";  8'd18: msg_char = "2";  8'd19: msg_char = " ";
            8'd20: msg_char = "0";  8'd21: msg_char = "D";  8'd22: msg_char = "S";  8'd23: msg_char = "P";
            8'd24: msg_char = " ";  8'd25: msg_char = "I";  8'd26: msg_char = "D";  8'd27: msg_char = "=";
            8'd28: msg_char = hex_ascii(dev_id_q[31:28]);   8'd29: msg_char = hex_ascii(dev_id_q[27:24]);
            8'd30: msg_char = hex_ascii(dev_id_q[23:20]);   8'd31: msg_char = hex_ascii(dev_id_q[19:16]);
            8'd32: msg_char = hex_ascii(dev_id_q[15:12]);   8'd33: msg_char = hex_ascii(dev_id_q[11:8]);
            8'd34: msg_char = hex_ascii(dev_id_q[7:4]);     8'd35: msg_char = hex_ascii(dev_id_q[3:0]);
            8'd36: msg_char = " ";  8'd37: msg_char = "D";  8'd38: msg_char = "V";  8'd39: msg_char = "=";
            8'd40: msg_char = hex_ascii(dvsec_q[31:28]);    8'd41: msg_char = hex_ascii(dvsec_q[27:24]);
            8'd42: msg_char = hex_ascii(dvsec_q[23:20]);    8'd43: msg_char = hex_ascii(dvsec_q[19:16]);
            8'd44: msg_char = hex_ascii(dvsec_q[15:12]);    8'd45: msg_char = hex_ascii(dvsec_q[11:8]);
            8'd46: msg_char = hex_ascii(dvsec_q[7:4]);      8'd47: msg_char = hex_ascii(dvsec_q[3:0]);
            8'd48: msg_char = " ";  8'd49: msg_char = "C";  8'd50: msg_char = "Y";  8'd51: msg_char = "C";
            8'd52: msg_char = "=";
            8'd53: msg_char = hex_ascii(cycles_q[31:28]);   8'd54: msg_char = hex_ascii(cycles_q[27:24]);
            8'd55: msg_char = hex_ascii(cycles_q[23:20]);   8'd56: msg_char = hex_ascii(cycles_q[19:16]);
            8'd57: msg_char = hex_ascii(cycles_q[15:12]);   8'd58: msg_char = hex_ascii(cycles_q[11:8]);
            8'd59: msg_char = hex_ascii(cycles_q[7:4]);     8'd60: msg_char = hex_ascii(cycles_q[3:0]);
            8'd61: msg_char = " ";  8'd62: msg_char = "R";  8'd63: msg_char = "D";  8'd64: msg_char = "=";
            8'd65: msg_char = hex_ascii(hdm_rd_q[31:28]);   8'd66: msg_char = hex_ascii(hdm_rd_q[27:24]);
            8'd67: msg_char = hex_ascii(hdm_rd_q[23:20]);   8'd68: msg_char = hex_ascii(hdm_rd_q[19:16]);
            8'd69: msg_char = hex_ascii(hdm_rd_q[15:12]);   8'd70: msg_char = hex_ascii(hdm_rd_q[11:8]);
            8'd71: msg_char = hex_ascii(hdm_rd_q[7:4]);     8'd72: msg_char = hex_ascii(hdm_rd_q[3:0]);
            8'd73: msg_char = " ";  8'd74: msg_char = "E";  8'd75: msg_char = "R";  8'd76: msg_char = "R";
            8'd77: msg_char = "=";
            8'd78: msg_char = hex_ascii(err_cnt_q[15:12]);  8'd79: msg_char = hex_ascii(err_cnt_q[11:8]);
            8'd80: msg_char = hex_ascii(err_cnt_q[7:4]);    8'd81: msg_char = hex_ascii(err_cnt_q[3:0]);
            8'd82: msg_char = " ";  8'd83: msg_char = "Y";  8'd84: msg_char = "0";  8'd85: msg_char = "=";
            8'd86:  msg_char = hex_ascii(y0_q[63:60]);      8'd87:  msg_char = hex_ascii(y0_q[59:56]);
            8'd88:  msg_char = hex_ascii(y0_q[55:52]);      8'd89:  msg_char = hex_ascii(y0_q[51:48]);
            8'd90:  msg_char = hex_ascii(y0_q[47:44]);      8'd91:  msg_char = hex_ascii(y0_q[43:40]);
            8'd92:  msg_char = hex_ascii(y0_q[39:36]);      8'd93:  msg_char = hex_ascii(y0_q[35:32]);
            8'd94:  msg_char = hex_ascii(y0_q[31:28]);      8'd95:  msg_char = hex_ascii(y0_q[27:24]);
            8'd96:  msg_char = hex_ascii(y0_q[23:20]);      8'd97:  msg_char = hex_ascii(y0_q[19:16]);
            8'd98:  msg_char = hex_ascii(y0_q[15:12]);      8'd99:  msg_char = hex_ascii(y0_q[11:8]);
            8'd100: msg_char = hex_ascii(y0_q[7:4]);        8'd101: msg_char = hex_ascii(y0_q[3:0]);
            8'd102: msg_char = " ";
            8'd103: msg_char = (err_cnt_q == 32'd0) ? "P" : "F";
            8'd104: msg_char = (err_cnt_q == 32'd0) ? "A" : "A";
            8'd105: msg_char = (err_cnt_q == 32'd0) ? "S" : "I";
            8'd106: msg_char = (err_cnt_q == 32'd0) ? "S" : "L";
            8'd107: msg_char = 8'h0D; // \r
            8'd108: msg_char = 8'h0A; // \n
            default: msg_char = 8'h0A;
        endcase
    end

    // Bus signal assignments
    always_comb begin
        cxl_io_awaddr  = {3'd0, cfg_addr_c};
        cxl_io_awvalid = (st == B_CSR_WR_REQ);
        cxl_io_wdata   = cfg_data_c;
        cxl_io_wstrb   = 4'hF;
        cxl_io_wvalid  = (st == B_CSR_WR_REQ);
        cxl_io_bready  = (st == B_CSR_WR_RSP);

        cxl_io_araddr  = {3'd0, ((st == B_POLL_REQ) ? CSR_STATUS : perf_addr_c)};
        cxl_io_arvalid = (st == B_POLL_REQ) || (st == B_RD_PERF_REQ);
        cxl_io_rready  = (st == B_POLL_RSP) || (st == B_RD_PERF_RSP);

        cxl_mem_req_valid  = (st == B_LOAD_REQ) || (st == B_VERIFY_REQ);
        cxl_mem_req_opcode = (st == B_LOAD_REQ) ? CXL_REQ_MEM_WR : CXL_REQ_MEM_RD;
        cxl_mem_req_addr   = (st == B_LOAD_REQ)
                             ? {23'd0, line_idx, 6'd0}
                             : (BIST_ADDR_OUT + {23'd0, line_idx, 6'd0});
        cxl_mem_req_tag    = {5'd0, line_idx};
        cxl_mem_req_meta   = 2'b00;
        cxl_mem_req_wdata  = rom_line_q;
        cxl_mem_req_wstrb  = 64'hFFFF_FFFF_FFFF_FFFF;
        cxl_mem_rsp_ready  = (st == B_LOAD_RSP) || (st == B_VERIFY_RSP);

        uart_byte  = msg_char;
        uart_valid = (st == B_UART_SEND);
    end

    // Synchronous ROM reads (look-ahead exp_rom address so exp_val_q aligns with cmp_row)
    logic [6:0] exp_rd_addr_c;
    assign exp_rd_addr_c = (st == B_VERIFY_CMP) ? (cmp_row[6:0] + 7'd1) : cmp_row[6:0];
    always_ff @(posedge clk) begin
        if (st == B_LOAD_RD_ROM) begin
            rom_line_q <= init_rom[line_idx[9:0]];
        end
        exp_val_q <= exp_rom[exp_rd_addr_c];
    end

    logic [63:0] got_lane_val;
    assign got_lane_val = out_line_q[cmp_lane * 64 +: 64];

    always_ff @(posedge clk or negedge por_rst_n) begin
        if (!por_rst_n) begin
            st          <= B_LOAD_RD_ROM;
            line_idx    <= 11'd0;
            csr_step    <= 5'd0;
            perf_step   <= 3'd0;
            cmp_row     <= 8'd0;
            cmp_lane    <= 3'd0;
            out_line_q  <= 512'd0;
            dev_id_q    <= 32'd0;
            dvsec_q     <= 32'd0;
            cycles_q    <= 32'd0;
            hdm_rd_q    <= 32'd0;
            err_cnt_q   <= 32'd0;
            y0_q        <= 64'd0;
            bist_done_q <= 1'b0;
            msg_idx     <= 8'd0;
            rep_cnt     <= 32'd0;
            hb_cnt      <= 25'd0;
        end else begin
            hb_cnt <= hb_cnt + 25'd1;

            unique case (st)
                B_LOAD_RD_ROM: begin
                    st <= B_LOAD_REQ;
                end
                B_LOAD_REQ: begin
                    if (cxl_mem_req_ready) st <= B_LOAD_RSP;
                end
                B_LOAD_RSP: begin
                    if (cxl_mem_rsp_valid) begin
                        if (line_idx == BIST_INIT_LINES[10:0] - 11'd1) begin
                            line_idx <= 11'd0;
                            csr_step <= 5'd0;
                            st       <= B_CSR_WR_REQ;
                        end else begin
                            line_idx <= line_idx + 11'd1;
                            st       <= B_LOAD_RD_ROM;
                        end
                    end
                end
                B_CSR_WR_REQ: begin
                    if (cxl_io_awready && cxl_io_wready) st <= B_CSR_WR_RSP;
                end
                B_CSR_WR_RSP: begin
                    if (cxl_io_bvalid) begin
                        if (csr_step == 5'd13) begin
                            st <= B_POLL_REQ;
                        end else begin
                            csr_step <= csr_step + 5'd1;
                            st       <= B_CSR_WR_REQ;
                        end
                    end
                end
                B_POLL_REQ: begin
                    if (cxl_io_arready) st <= B_POLL_RSP;
                end
                B_POLL_RSP: begin
                    if (cxl_io_rvalid) begin
                        if (cxl_io_rdata[1] && !cxl_io_rdata[0]) begin
                            perf_step <= 3'd0;
                            st        <= B_RD_PERF_REQ;
                        end else begin
                            st <= B_POLL_REQ;
                        end
                    end
                end
                B_RD_PERF_REQ: begin
                    if (cxl_io_arready) st <= B_RD_PERF_RSP;
                end
                B_RD_PERF_RSP: begin
                    if (cxl_io_rvalid) begin
                        unique case (perf_step)
                            3'd0: dev_id_q <= cxl_io_rdata;
                            3'd1: dvsec_q  <= cxl_io_rdata;
                            3'd2: cycles_q <= cxl_io_rdata;
                            default: hdm_rd_q <= cxl_io_rdata;
                        endcase
                        if (perf_step == 3'd3) begin
                            line_idx  <= 11'd0;
                            cmp_row   <= 8'd0;
                            cmp_lane  <= 3'd0;
                            err_cnt_q <= 32'd0;
                            st        <= B_VERIFY_REQ;
                        end else begin
                            perf_step <= perf_step + 3'd1;
                            st        <= B_RD_PERF_REQ;
                        end
                    end
                end
                B_VERIFY_REQ: begin
                    if (cxl_mem_req_ready) st <= B_VERIFY_RSP;
                end
                B_VERIFY_RSP: begin
                    if (cxl_mem_rsp_valid) begin
                        out_line_q <= cxl_mem_rsp_rdata;
                        cmp_lane   <= 3'd0;
                        st         <= B_VERIFY_CMP;
                    end
                end
                B_VERIFY_CMP: begin
                    if (cmp_row == 8'd0) y0_q <= got_lane_val;
                    if (got_lane_val != exp_val_q) begin
                        err_cnt_q <= err_cnt_q + 32'd1;
                    end
                    if (cmp_row == BIST_ROWS[7:0] - 8'd1) begin
                        bist_done_q <= 1'b1;
                        msg_idx     <= 8'd0;
                        st          <= B_UART_SEND;
                    end else if (cmp_lane == 3'd7) begin
                        cmp_row  <= cmp_row + 8'd1;
                        line_idx <= line_idx + 11'd1;
                        st       <= B_VERIFY_REQ;
                    end else begin
                        cmp_row  <= cmp_row + 8'd1;
                        cmp_lane <= cmp_lane + 3'd1;
                    end
                end
                B_UART_SEND: begin
                    if (uart_ready) begin
                        if (msg_idx == MSG_LEN[7:0] - 8'd2) begin
                            rep_cnt <= 32'd0;
                            st      <= B_WAIT_REPEAT;
                        end else begin
                            msg_idx <= msg_idx + 8'd1;
                        end
                    end
                end
                B_WAIT_REPEAT: begin
                    if (rep_cnt == REPEAT_CLKS[31:0]) begin
                        msg_idx <= 8'd0;
                        st      <= B_UART_SEND;
                    end else begin
                        rep_cnt <= rep_cnt + 32'd1;
                    end
                end
                default: st <= B_WAIT_REPEAT;
            endcase
        end
    end

    assign led[0] = hb_cnt[24];
    assign led[1] = bist_done_q;
    assign led[2] = bist_done_q && (err_cnt_q == 32'd0);
    assign led[3] = bist_done_q && (err_cnt_q != 32'd0);

endmodule

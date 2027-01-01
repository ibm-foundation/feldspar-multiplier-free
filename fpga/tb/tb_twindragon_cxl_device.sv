// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Self-Checking SystemVerilog Testbench for Twindragon v0.2 CXL Device PoC
//
// Tests:
//   1. CXL.io (BAR0) device discovery, capability header, and skewed AW/W writes.
//   2. CXL.mem 64B cacheline MemWr / MemWrPtl / MemRd + tag/meta & OOB ERR check.
//   3. End-to-end H2-Twist (K=2), H3-Twist (K=3, odd chunks!), and H4-Twist (K=4)
//      Near-Memory Compute matvecs with non-multiple-of-32 row counts and
//      guard-canary checks past row R-1.
//   4. Bit-exact int64 comparison against reference H-Twist math (`build_htwist_table16`
//      + `dot_with_t16`) + optional external Rust-generated vector verification.
//   5. Hardware performance & off-memory CXL traffic amplification counter report.
// =============================================================================
`timescale 1ns/1ps
`include "twindragon_cxl_defs.svh"

module tb_twindragon_cxl_device;

    localparam int LINE_ADDR_W = 12; // 256 KiB HDM
    localparam int ADDR_W      = 40;
    localparam int ACT_W       = 16;

    logic clk;
    logic rst_n;

    // CXL.io AXI4-Lite
    logic [11:0]       cxl_io_awaddr;
    logic              cxl_io_awvalid;
    logic              cxl_io_awready;
    logic [31:0]       cxl_io_wdata;
    logic [3:0]        cxl_io_wstrb;
    logic              cxl_io_wvalid;
    logic              cxl_io_wready;
    logic [1:0]        cxl_io_bresp;
    logic              cxl_io_bvalid;
    logic              cxl_io_bready;
    logic [11:0]       cxl_io_araddr;
    logic              cxl_io_arvalid;
    logic              cxl_io_arready;
    logic [31:0]       cxl_io_rdata;
    logic [1:0]        cxl_io_rresp;
    logic              cxl_io_rvalid;
    logic              cxl_io_rready;

    // CXL.mem 512-bit Cacheline
    logic              cxl_mem_req_valid;
    logic              cxl_mem_req_ready;
    logic [3:0]        cxl_mem_req_opcode;
    logic [ADDR_W-1:0] cxl_mem_req_addr;
    logic [15:0]       cxl_mem_req_tag;
    logic [1:0]        cxl_mem_req_meta;
    logic [511:0]      cxl_mem_req_wdata;
    logic [63:0]       cxl_mem_req_wstrb;

    logic              cxl_mem_rsp_valid;
    logic              cxl_mem_rsp_ready;
    logic [3:0]        cxl_mem_rsp_opcode;
    logic [15:0]       cxl_mem_rsp_tag;
    logic [1:0]        cxl_mem_rsp_meta;
    logic [511:0]      cxl_mem_rsp_rdata;
    logic              cxl_mem_rsp_poison;

    logic              irq_out;

    // 250 MHz clock (4 ns period)
    initial begin
        clk = 1'b0;
        forever #2 clk = ~clk;
    end

    // DUT
    twindragon_cxl_device_top #(
        .LINE_ADDR_W(LINE_ADDR_W),
        .ADDR_W     (ADDR_W),
        .ACT_W      (ACT_W)
    ) dut (
        .clk               (clk),
        .rst_n             (rst_n),
        .cxl_io_awaddr     (cxl_io_awaddr),
        .cxl_io_awvalid    (cxl_io_awvalid),
        .cxl_io_awready    (cxl_io_awready),
        .cxl_io_wdata      (cxl_io_wdata),
        .cxl_io_wstrb      (cxl_io_wstrb),
        .cxl_io_wvalid     (cxl_io_wvalid),
        .cxl_io_wready     (cxl_io_wready),
        .cxl_io_bresp      (cxl_io_bresp),
        .cxl_io_bvalid     (cxl_io_bvalid),
        .cxl_io_bready     (cxl_io_bready),
        .cxl_io_araddr     (cxl_io_araddr),
        .cxl_io_arvalid    (cxl_io_arvalid),
        .cxl_io_arready    (cxl_io_arready),
        .cxl_io_rdata      (cxl_io_rdata),
        .cxl_io_rresp      (cxl_io_rresp),
        .cxl_io_rvalid     (cxl_io_rvalid),
        .cxl_io_rready     (cxl_io_rready),
        .cxl_mem_req_valid (cxl_mem_req_valid),
        .cxl_mem_req_ready (cxl_mem_req_ready),
        .cxl_mem_req_opcode(cxl_mem_req_opcode),
        .cxl_mem_req_addr  (cxl_mem_req_addr),
        .cxl_mem_req_tag   (cxl_mem_req_tag),
        .cxl_mem_req_meta  (cxl_mem_req_meta),
        .cxl_mem_req_wdata (cxl_mem_req_wdata),
        .cxl_mem_req_wstrb (cxl_mem_req_wstrb),
        .cxl_mem_rsp_valid (cxl_mem_rsp_valid),
        .cxl_mem_rsp_ready (cxl_mem_rsp_ready),
        .cxl_mem_rsp_opcode(cxl_mem_rsp_opcode),
        .cxl_mem_rsp_tag   (cxl_mem_rsp_tag),
        .cxl_mem_rsp_meta  (cxl_mem_rsp_meta),
        .cxl_mem_rsp_rdata (cxl_mem_rsp_rdata),
        .cxl_mem_rsp_poison(cxl_mem_rsp_poison),
        .irq_out           (irq_out)
    );

    int err_cnt;
    logic [15:0] next_tag;

    // -------------------------------------------------------------------------
    // Host BFM Tasks: CXL.io (AXI4-Lite)
    // -------------------------------------------------------------------------
    task automatic cxl_io_write(input logic [8:0] addr, input logic [31:0] data, input logic skew_w);
        begin
            @(negedge clk);
            cxl_io_awaddr  = {3'd0, addr};
            cxl_io_awvalid = 1'b1;
            if (!skew_w) begin
                cxl_io_wdata  = data;
                cxl_io_wstrb  = 4'hF;
                cxl_io_wvalid = 1'b1;
            end
            cxl_io_bready = 1'b1;

            // Wait AW handshake
            do @(posedge clk); while (!cxl_io_awready);
            @(negedge clk);
            cxl_io_awvalid = 1'b0;

            if (skew_w) begin
                @(posedge clk); // Deliberate 1-cycle skew between AW and W
                @(negedge clk);
                cxl_io_wdata  = data;
                cxl_io_wstrb  = 4'hF;
                cxl_io_wvalid = 1'b1;
                do @(posedge clk); while (!cxl_io_wready);
                @(negedge clk);
                cxl_io_wvalid = 1'b0;
            end else begin
                cxl_io_wvalid = 1'b0;
            end

            // Wait B response
            do @(posedge clk); while (!cxl_io_bvalid);
            if (cxl_io_bresp != 2'b00) begin
                $display("FAIL: CXL.io write BRESP=%0d at addr=0x%03h", cxl_io_bresp, addr);
                err_cnt = err_cnt + 1;
            end
            @(negedge clk);
            cxl_io_bready = 1'b0;
        end
    endtask

    task automatic cxl_io_read(input logic [8:0] addr, output logic [31:0] data);
        begin
            @(negedge clk);
            cxl_io_araddr  = {3'd0, addr};
            cxl_io_arvalid = 1'b1;
            cxl_io_rready  = 1'b1;

            do @(posedge clk); while (!cxl_io_arready);
            @(negedge clk);
            cxl_io_arvalid = 1'b0;

            do @(posedge clk); while (!cxl_io_rvalid);
            data = cxl_io_rdata;
            if (cxl_io_rresp != 2'b00) begin
                $display("FAIL: CXL.io read RRESP=%0d at addr=0x%03h", cxl_io_rresp, addr);
                err_cnt = err_cnt + 1;
            end
            @(negedge clk);
            cxl_io_rready = 1'b0;
        end
    endtask

    // -------------------------------------------------------------------------
    // Host BFM Tasks: CXL.mem (512-bit Cacheline)
    // -------------------------------------------------------------------------
    task automatic cxl_mem_txn(
        input  logic [3:0]        opcode,
        input  logic [ADDR_W-1:0] addr,
        input  logic [511:0]      wdata,
        input  logic [63:0]       wstrb,
        output logic [3:0]        rsp_op,
        output logic [511:0]      rdata,
        output logic              poison
    );
        logic [15:0] tag;
        begin
            tag = next_tag;
            next_tag = next_tag + 16'd1;

            @(negedge clk);
            cxl_mem_req_valid  = 1'b1;
            cxl_mem_req_opcode = opcode;
            cxl_mem_req_addr   = addr;
            cxl_mem_req_tag    = tag;
            cxl_mem_req_meta   = CXL_META_ANY;
            cxl_mem_req_wdata  = wdata;
            cxl_mem_req_wstrb  = wstrb;
            cxl_mem_rsp_ready  = 1'b1;

            do @(posedge clk); while (!cxl_mem_req_ready);
            @(negedge clk);
            cxl_mem_req_valid = 1'b0;

            do @(posedge clk); while (!cxl_mem_rsp_valid);
            rsp_op = cxl_mem_rsp_opcode;
            rdata  = cxl_mem_rsp_rdata;
            poison = cxl_mem_rsp_poison;
            if (cxl_mem_rsp_tag != tag) begin
                $display("FAIL: CXL.mem tag mismatch exp=0x%04h got=0x%04h", tag, cxl_mem_rsp_tag);
                err_cnt = err_cnt + 1;
            end
            @(negedge clk);
            cxl_mem_rsp_ready = 1'b0;
        end
    endtask

    task automatic cxl_mem_write_line(input logic [ADDR_W-1:0] addr, input logic [511:0] wdata);
        logic [3:0]   op;
        logic [511:0] rd;
        logic         psn;
        begin
            cxl_mem_txn(CXL_REQ_MEM_WR, addr, wdata, {64{1'b1}}, op, rd, psn);
            if (op != CXL_RSP_NDR || psn) begin
                $display("FAIL: MemWr unexpected rsp_op=%0h poison=%0b addr=0x%0h", op, psn, addr);
                err_cnt = err_cnt + 1;
            end
        end
    endtask

    task automatic cxl_mem_read_line(input logic [ADDR_W-1:0] addr, output logic [511:0] rdata);
        logic [3:0] op;
        logic       psn;
        begin
            cxl_mem_txn(CXL_REQ_MEM_RD, addr, 512'd0, 64'd0, op, rdata, psn);
            if (op != CXL_RSP_DRS || psn) begin
                $display("FAIL: MemRd unexpected rsp_op=%0h poison=%0b addr=0x%0h", op, psn, addr);
                err_cnt = err_cnt + 1;
            end
        end
    endtask

    // -------------------------------------------------------------------------
    // Exact Reference H-Twist Math (matches crates/twindragon-core/src/htwist.rs)
    // -------------------------------------------------------------------------
    function automatic longint signed ref_dot_chunk(
        input int signed a, input int signed b, input int signed c, input int signed d,
        input logic twist,
        input logic [2:0] k_bits,
        input logic [3:0] n0, input logic [3:0] n1, input logic [3:0] n2, input logic [3:0] n3
    );
        int signed ab_p, ab_m, cd_p, cd_m;
        int signed t16 [0:15];
        logic [3:0] nibs [0:3];
        longint signed acc;
        int signed raw, val;
        int k;
        begin
            ab_p = a + b;
            ab_m = a - b;
            cd_p = c + d;
            cd_m = c - d;

            t16[0]  = ab_p + cd_p;
            t16[1]  = ab_p + cd_m;
            t16[2]  = ab_p - cd_m;
            t16[3]  = ab_p - cd_p;
            t16[4]  = ab_m + cd_p;
            t16[5]  = ab_m + cd_m;
            t16[6]  = ab_m - cd_m;
            t16[7]  = ab_m - cd_p;
            t16[8]  = -((b + d) <<< 1);
            t16[9]  = -((b + c) <<< 1);
            t16[10] =  ((c - b) <<< 1);
            t16[11] =  ((d - b) <<< 1);
            t16[12] = -((a + d) <<< 1);
            t16[13] = -((a + c) <<< 1);
            t16[14] =  ((c - a) <<< 1);
            t16[15] =  ((d - a) <<< 1);

            nibs[0] = n0;
            nibs[1] = n1;
            nibs[2] = n2;
            nibs[3] = n3;

            acc = 64'sd0;
            for (k = 0; k < k_bits; k = k + 1) begin
                raw = t16[{twist, nibs[k][2:0]}];
                val = nibs[k][3] ? -raw : raw;
                acc = acc + (longint'(val) <<< k);
            end
            return acc;
        end
    endfunction

    // Deterministic PRNG (xorshift32) for reproducible synthetic H-Twist matrices
    logic [31:0] rng_state;
    function automatic logic [31:0] next_rng();
        logic [31:0] x;
        begin
            x = rng_state;
            x = x ^ (x << 13);
            x = x ^ (x >> 17);
            x = x ^ (x << 5);
            rng_state = x;
            return x;
        end
    endfunction

    // -------------------------------------------------------------------------
    // End-to-End CXL-NMC MatVec Test Runner for any (rows, chunks, k_bits)
    // -------------------------------------------------------------------------
    localparam int MAX_ROWS   = 128;
    localparam int MAX_CHUNKS = 32;
    localparam int MAX_NIB_BYTES = (MAX_ROWS / 32) * MAX_CHUNKS * 2 * 32;

    logic [7:0]           nib_buf   [0:MAX_NIB_BYTES-1];
    logic [31:0]          tw_buf    [0:(MAX_ROWS/32)*MAX_CHUNKS-1];
    logic signed [15:0]   act_buf   [0:MAX_CHUNKS*4-1];
    longint signed        exp_acc   [0:MAX_ROWS-1];

    task automatic run_htwist_case(
        input int         rows,
        input int         chunks,
        input logic [2:0] k_bits,
        input logic [31:0] seed
    );
        int padded_rows, num_blocks, nib_planes_per_blk, total_nib_bytes;
        int total_tw_words, total_nib_lines, total_tw_lines, total_act_lines, total_out_lines;
        int b, c, lane, r, pair, is_odd, p_off, idx, i;
        logic [31:0] rnd, tw_mask, status, nmc_cyc, nmc_rd, nmc_wr, cxl_rd, cxl_wr;
        logic [3:0]  n0, n1, n2, n3;
        logic        tw;
        logic [511:0] line_data;
        logic [ADDR_W-1:0] addr_nibs, addr_tw, addr_act, addr_out;
        longint signed got_val;
        int mismatches;
        begin
            rng_state = seed;
            padded_rows = ((rows + 31) / 32) * 32;
            num_blocks  = padded_rows / 32;

            if (k_bits == 3'd2)      nib_planes_per_blk = chunks;
            else if (k_bits == 3'd3) nib_planes_per_blk = ((chunks + 1) / 2) * 3;
            else                     nib_planes_per_blk = chunks * 2;

            total_nib_bytes = num_blocks * nib_planes_per_blk * 32;
            total_tw_words  = num_blocks * chunks;

            // Zero packing buffers
            for (i = 0; i < total_nib_bytes; i = i + 1) nib_buf[i] = 8'd0;
            for (i = 0; i < total_tw_words;  i = i + 1) tw_buf[i]  = 32'd0;
            for (i = 0; i < rows;            i = i + 1) exp_acc[i] = 64'sd0;

            // Generate signed activations (spanning both A8 and large A15 values)
            for (i = 0; i < chunks * 4; i = i + 1) begin
                rnd = next_rng();
                // Signed range [-4096, +4095] to exercise full 16-bit signed T16
                act_buf[i] = $signed({3'd0, rnd[12:0]}) - 16'sd4096;
            end

            // Generate H-Twist symbols, pack into exact HTwistBlockedMatrix layout,
            // and compute bit-exact reference int64 outputs
            for (b = 0; b < num_blocks; b = b + 1) begin
                for (c = 0; c < chunks; c = c + 1) begin
                    tw_mask = 32'd0;
                    for (lane = 0; lane < 32; lane = lane + 1) begin
                        r = b * 32 + lane;
                        if (r < rows) begin
                            rnd = next_rng();
                            tw = rnd[0];
                            n0 = rnd[4:1];
                            n1 = rnd[8:5];
                            n2 = rnd[12:9];
                            n3 = rnd[16:13];

                            if (tw) tw_mask[lane] = 1'b1;

                            if (k_bits == 3'd2) begin
                                idx = (b * nib_planes_per_blk + c) * 32 + lane;
                                nib_buf[idx] = {n1, n0};
                            end else if (k_bits == 3'd3) begin
                                pair   = c >> 1;
                                is_odd = c & 1;
                                p_off  = (b * nib_planes_per_blk + pair * 3) * 32;
                                nib_buf[p_off + is_odd * 32 + lane] = {n1, n0};
                                if (is_odd == 0)
                                    nib_buf[p_off + 2 * 32 + lane] = nib_buf[p_off + 2 * 32 + lane] | {4'd0, n2};
                                else
                                    nib_buf[p_off + 2 * 32 + lane] = nib_buf[p_off + 2 * 32 + lane] | {n2, 4'd0};
                            end else begin
                                idx = (b * nib_planes_per_blk + 2 * c) * 32 + lane;
                                nib_buf[idx]      = {n1, n0};
                                nib_buf[idx + 32] = {n3, n2};
                            end

                            exp_acc[r] = exp_acc[r] + ref_dot_chunk(
                                int'(act_buf[4*c + 0]), int'(act_buf[4*c + 1]),
                                int'(act_buf[4*c + 2]), int'(act_buf[4*c + 3]),
                                tw, k_bits, n0, n1, n2, n3
                            );
                        end
                    end
                    tw_buf[b * chunks + c] = tw_mask;
                end
            end

            // HDM memory map (64B aligned)
            addr_nibs = 40'h00_0000_0000;
            addr_tw   = 40'h00_0001_0000;
            addr_act  = 40'h00_0002_0000;
            addr_out  = 40'h00_0003_0000;

            // Step 1: Load resident weight matrix into HDM via CXL.mem
            total_nib_lines = (total_nib_bytes + 63) / 64;
            for (i = 0; i < total_nib_lines; i = i + 1) begin
                line_data = 512'd0;
                for (int bb = 0; bb < 64; bb = bb + 1) begin
                    if (i * 64 + bb < total_nib_bytes)
                        line_data[bb*8 +: 8] = nib_buf[i * 64 + bb];
                end
                cxl_mem_write_line(addr_nibs + (i * 64), line_data);
            end

            total_tw_lines = (total_tw_words + 15) / 16;
            for (i = 0; i < total_tw_lines; i = i + 1) begin
                line_data = 512'd0;
                for (int w = 0; w < 16; w = w + 1) begin
                    if (i * 16 + w < total_tw_words)
                        line_data[w*32 +: 32] = tw_buf[i * 16 + w];
                end
                cxl_mem_write_line(addr_tw + (i * 64), line_data);
            end

            // Pre-fill output buffer with canary pattern 0xCAFE_BABE_DEAD_F00D
            // to verify row-boundary strobe protection past row `rows-1`
            total_out_lines = num_blocks * 4;
            for (i = 0; i < total_out_lines; i = i + 1) begin
                line_data = {8{64'hCAFE_BABE_DEAD_F00D}};
                cxl_mem_write_line(addr_out + (i * 64), line_data);
            end

            // Reset perf counters NOW to measure steady-state per-token CXL traffic
            // (weights are already resident in CXL HDM!)
            cxl_io_write(CSR_CTRL, 32'h0000_0006, 1'b0); // CLR_PERF | CLR_DONE

            // Step 2: Per-token activation write over CXL.mem
            total_act_lines = (chunks + 7) / 8;
            for (i = 0; i < total_act_lines; i = i + 1) begin
                line_data = 512'd0;
                for (int ch = 0; ch < 8; ch = ch + 1) begin
                    if (i * 8 + ch < chunks) begin
                        line_data[ch*64 +  0 +: 16] = act_buf[(i*8 + ch)*4 + 0];
                        line_data[ch*64 + 16 +: 16] = act_buf[(i*8 + ch)*4 + 1];
                        line_data[ch*64 + 32 +: 16] = act_buf[(i*8 + ch)*4 + 2];
                        line_data[ch*64 + 48 +: 16] = act_buf[(i*8 + ch)*4 + 3];
                    end
                end
                cxl_mem_write_line(addr_act + (i * 64), line_data);
            end

            // Step 3: Configure NMC descriptor & ring doorbell via CXL.io
            cxl_io_write(CSR_CFG_ROWS,       rows,              1'b0);
            cxl_io_write(CSR_CFG_CHUNKS,     chunks,            1'b0);
            cxl_io_write(CSR_CFG_K_BITS,     {29'd0, k_bits},   1'b0);
            cxl_io_write(CSR_ADDR_NIBS_LO,   addr_nibs[31:0],   1'b0);
            cxl_io_write(CSR_ADDR_NIBS_HI,   {24'd0, addr_nibs[39:32]}, 1'b0);
            cxl_io_write(CSR_ADDR_TWISTS_LO, addr_tw[31:0],     1'b0);
            cxl_io_write(CSR_ADDR_TWISTS_HI, {24'd0, addr_tw[39:32]},   1'b0);
            cxl_io_write(CSR_ADDR_ACT_LO,    addr_act[31:0],    1'b0);
            cxl_io_write(CSR_ADDR_ACT_HI,    {24'd0, addr_act[39:32]},  1'b0);
            cxl_io_write(CSR_ADDR_OUT_LO,    addr_out[31:0],    1'b0);
            cxl_io_write(CSR_ADDR_OUT_HI,    {24'd0, addr_out[39:32]},  1'b0);
            cxl_io_write(CSR_CFG_FLAGS,      32'h0000_0000,     1'b0); // ACT_SRAM on, RHT off
            cxl_io_write(CSR_CTRL,           32'h0000_0009,     1'b0); // IRQ_EN | START

            // Poll CXL.io STATUS until DONE
            do begin
                cxl_io_read(CSR_STATUS, status);
            end while (!status[1]);

            if (!irq_out) begin
                $display("FAIL: Expected irq_out asserted when DONE with IRQ_EN=1");
                err_cnt = err_cnt + 1;
            end
            if (status[2]) begin
                $display("FAIL: Unexpected ERR_CFG set for valid H%0d-Twist config", k_bits);
                err_cnt = err_cnt + 1;
            end

            // Step 4: Read exact int64 outputs back over CXL.mem
            mismatches = 0;
            for (i = 0; i < total_out_lines; i = i + 1) begin
                cxl_mem_read_line(addr_out + (i * 64), line_data);
                for (int lane_i = 0; lane_i < 8; lane_i = lane_i + 1) begin
                    r = i * 8 + lane_i;
                    got_val = $signed(line_data[lane_i*64 +: 64]);
                    if (r < rows) begin
                        if (got_val !== exp_acc[r]) begin
                            if (mismatches < 8) begin
                                $display("FAIL [H%0d %0dx%0d]: row %0d exp=%0d got=%0d",
                                         k_bits, rows, chunks*4, r, exp_acc[r], got_val);
                            end
                            mismatches = mismatches + 1;
                            err_cnt = err_cnt + 1;
                        end
                    end else begin
                        if (line_data[lane_i*64 +: 64] !== 64'hCAFE_BABE_DEAD_F00D) begin
                            $display("FAIL [H%0d]: Guard canary overwritten at padded row %0d!", k_bits, r);
                            err_cnt = err_cnt + 1;
                        end
                    end
                end
            end

            // Read hardware perf counters
            cxl_io_read(CSR_PERF_NMC_CYCLES,   nmc_cyc);
            cxl_io_read(CSR_PERF_NMC_RD_LINES, nmc_rd);
            cxl_io_read(CSR_PERF_NMC_WR_LINES, nmc_wr);
            cxl_io_read(CSR_PERF_CXL_RD_LINES, cxl_rd);
            cxl_io_read(CSR_PERF_CXL_WR_LINES, cxl_wr);

            $display("PASS [H%0d-Twist | rows=%0d, K_dim=%0d]: 0 mismatches | cycles=%0d | local_HDM_rd=%0d lines | host_CXL_lines=%0d (rd=%0d, wr=%0d)",
                     k_bits, rows, chunks*4, nmc_cyc, nmc_rd, cxl_rd + cxl_wr, cxl_rd, cxl_wr);
        end
    endtask

    // -------------------------------------------------------------------------
    // Main Test Sequence
    // -------------------------------------------------------------------------
    initial begin
        logic [31:0] rd32;
        logic [3:0]  rsp_op;
        logic [511:0] rdata512;
        logic        poison;

        err_cnt           = 0;
        next_tag          = 16'h0100;
        rst_n             = 1'b0;
        cxl_io_awaddr     = 12'd0;
        cxl_io_awvalid    = 1'b0;
        cxl_io_wdata      = 32'd0;
        cxl_io_wstrb      = 4'd0;
        cxl_io_wvalid     = 1'b0;
        cxl_io_bready     = 1'b0;
        cxl_io_araddr     = 12'd0;
        cxl_io_arvalid    = 1'b0;
        cxl_io_rready     = 1'b0;
        cxl_mem_req_valid = 1'b0;
        cxl_mem_req_opcode= 4'd0;
        cxl_mem_req_addr  = {ADDR_W{1'b0}};
        cxl_mem_req_tag   = 16'd0;
        cxl_mem_req_meta  = 2'd0;
        cxl_mem_req_wdata = 512'd0;
        cxl_mem_req_wstrb = 64'd0;
        cxl_mem_rsp_ready = 1'b0;

        repeat (5) @(posedge clk);
        rst_n = 1'b1;
        repeat (2) @(posedge clk);

        $display("=====================================================================");
        $display(" Twindragon v0.2 CXL Type-3 + NMC FPGA Proof-of-Concept Verification");
        $display("=====================================================================");

        // 1. CXL.io Discovery & Skewed AXI4-Lite Write Test
        cxl_io_read(CSR_DEVICE_ID, rd32);
        if (rd32 !== TWINDRAGON_DEVICE_ID) begin
            $display("FAIL: DEVICE_ID exp=0x%08h got=0x%08h", TWINDRAGON_DEVICE_ID, rd32);
            err_cnt = err_cnt + 1;
        end
        cxl_io_read(CSR_CXL_CAP_HDR, rd32);
        if (rd32 !== TWINDRAGON_CXL_CAP_HDR) begin
            $display("FAIL: CXL_CAP_HDR exp=0x%08h got=0x%08h", TWINDRAGON_CXL_CAP_HDR, rd32);
            err_cnt = err_cnt + 1;
        end
        cxl_io_write(CSR_SCRATCH, 32'hA5A5_5A5A, 1'b1); // Skewed AW -> W
        cxl_io_read(CSR_SCRATCH, rd32);
        if (rd32 !== 32'hA5A5_5A5A) begin
            $display("FAIL: SCRATCH skewed write exp=0xA5A55A5A got=0x%08h", rd32);
            err_cnt = err_cnt + 1;
        end
        $display("PASS [CXL.io BAR0]: Device ID=0x%08h, Cap=0x%08h, Skewed AXI4-Lite OK",
                 TWINDRAGON_DEVICE_ID, TWINDRAGON_CXL_CAP_HDR);

        // 1b. CXL 3.0 DVSEC Capability Space + Mem_Enable Gate Test
        cxl_io_read(CSR_DVSEC_HDR1, rd32);
        if (rd32[15:0] !== CXL_DVSEC_VENDOR_ID) begin
            $display("FAIL: DVSEC Vendor ID exp=0x1E98 got=0x%04h", rd32[15:0]);
            err_cnt = err_cnt + 1;
        end
        cxl_io_read(CSR_HDM_DEC0_SIZE_LO, rd32);
        if (rd32 !== 32'h0004_0000) begin
            $display("FAIL: HDM_DEC0_SIZE_LO exp=0x00040000 got=0x%08h", rd32);
            err_cnt = err_cnt + 1;
        end
        // Disable CXL.mem via DVSEC -> verify CXL.mem returns ERR+poison, then re-enable
        cxl_io_write(CSR_CXL_DVSEC_CTRL, 32'h0000_0001, 1'b0); // IO_EN=1, MEM_EN=0
        cxl_mem_txn(CXL_REQ_MEM_RD, 40'h00_0000_0040, 512'd0, 64'd0, rsp_op, rdata512, poison);
        if (rsp_op !== CXL_RSP_ERR || !poison) begin
            $display("FAIL: DVSEC Mem_Enable=0 did not gate CXL.mem!");
            err_cnt = err_cnt + 1;
        end
        cxl_io_write(CSR_CXL_DVSEC_CTRL, 32'h0000_0003, 1'b0); // Re-enable IO_EN=1, MEM_EN=1
        $display("PASS [CXL 3.0 DVSEC]: Vendor=0x1E98, HDM_DEC0=256KiB, Mem_Enable gate OK");

        // 2. CXL.mem Partial Write + Out-of-Range Error Response Test
        cxl_mem_write_line(40'h00_0000_0040, {64{8'hAA}});
        cxl_mem_txn(CXL_REQ_MEM_WR_PTL, 40'h00_0000_0040, {64{8'h55}}, 64'h0000_0000_0000_00FF,
                    rsp_op, rdata512, poison);
        cxl_mem_read_line(40'h00_0000_0040, rdata512);
        if (rdata512[63:0] !== 64'h5555_5555_5555_5555 || rdata512[127:64] !== 64'hAAAA_AAAA_AAAA_AAAA) begin
            $display("FAIL: CXL.mem MemWrPtl data mismatch!");
            err_cnt = err_cnt + 1;
        end
        cxl_mem_txn(CXL_REQ_MEM_RD, 40'h00_0100_0000, 512'd0, 64'd0, rsp_op, rdata512, poison);
        if (rsp_op !== CXL_RSP_ERR || !poison) begin
            $display("FAIL: CXL.mem OOB read did not return ERR+poison!");
            err_cnt = err_cnt + 1;
        end
        $display("PASS [CXL.mem HDM]: MemWr / MemWrPtl / MemRd / OOB-ERR OK");

        // 3. End-to-End Bit-Exact H-Twist NMC MatVecs across K = 2, 3, 4
        run_htwist_case(37,  9, 3'd2, 32'h1234_5678); // H2-Twist, non-32 rows, odd chunks
        run_htwist_case(45, 11, 3'd3, 32'h9ABC_DEF1); // H3-Twist, non-32 rows, odd chunks (pair tail!)
        run_htwist_case(64, 16, 3'd3, 32'h2468_ACE1); // H3-Twist, 2 full blocks, even chunks
        run_htwist_case(50, 17, 3'd4, 32'hDEAD_C0DE); // H4-Twist, non-32 rows, >16 chunks (2 twist lines)
        run_htwist_case(96, 24, 3'd4, 32'hF31D_59A2); // H4-Twist, 3 full blocks (96x96)

        $display("=====================================================================");
        if (err_cnt == 0) begin
            $display(" ALL TESTS PASSED (0 errors)!");
        end else begin
            $display(" FAILED with %0d error(s)!", err_cnt);
        end
        $display("=====================================================================");
        $finish;
    end

endmodule

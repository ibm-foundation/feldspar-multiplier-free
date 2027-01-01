// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// CXL.io (PCIe BAR0) AXI4-Lite Slave CSR Register File + CXL 3.0 DVSEC Space
//
// - BAR0 + 0x000..0x060: Twindragon NMC descriptors, doorbell, status, RHT-64
//   config, and hardware bandwidth/cycle counters.
// - BAR0 + 0x100..0x124: CXL 3.0 PCIe DVSEC Capability Header (Vendor 0x1E98)
//   and HDM Decoder 0 Base/Size/Control registers.
// - Fully AXI4-Lite compliant (independent AWVALID / WVALID arrival).
// =============================================================================
`timescale 1ns/1ps
`include "twindragon_cxl_defs.svh"

module cxl_io_csr #(
    parameter int LINE_ADDR_W = 12,
    parameter int ADDR_W      = 40
) (
    input  logic              clk,
    input  logic              rst_n,

    // AXI4-Lite Slave (CXL.io BAR0, 9-bit local offset 0x000..0x1FF)
    input  logic [11:0]       s_axil_awaddr,
    input  logic              s_axil_awvalid,
    output logic              s_axil_awready,

    input  logic [31:0]       s_axil_wdata,
    input  logic [3:0]        s_axil_wstrb,
    input  logic              s_axil_wvalid,
    output logic              s_axil_wready,

    output logic [1:0]        s_axil_bresp,
    output logic              s_axil_bvalid,
    input  logic              s_axil_bready,

    input  logic [11:0]       s_axil_araddr,
    input  logic              s_axil_arvalid,
    output logic              s_axil_arready,

    output logic [31:0]       s_axil_rdata,
    output logic [1:0]        s_axil_rresp,
    output logic              s_axil_rvalid,
    input  logic              s_axil_rready,

    // External broadcast triggers (used by multi-channel top; tie 0 standalone)
    input  logic              ext_start_pulse,
    input  logic              ext_clr_done_pulse,
    input  logic              ext_clr_perf_pulse,

    // Control & descriptor outputs to NMC engine
    output logic              start_pulse,
    output logic              perf_clr_pulse,
    output logic [31:0]       cfg_rows,
    output logic [31:0]       cfg_chunks,
    output logic [2:0]        cfg_k_bits,
    output logic              cfg_rht_en,
    output logic              cfg_bypass_act_sram,
    output logic [ADDR_W-1:0] addr_nibs,
    output logic [ADDR_W-1:0] addr_twists,
    output logic [ADDR_W-1:0] addr_act,
    output logic [ADDR_W-1:0] addr_out,
    output logic [ADDR_W-1:0] addr_rht_signs,

    // CXL 3.0 DVSEC status/control outputs
    output logic              cxl_mem_en_out,

    // Status & performance counter inputs
    input  logic              nmc_busy,
    input  logic              nmc_done_pulse,
    input  logic              nmc_err_cfg_pulse,
    input  logic [31:0]       perf_nmc_cycles,
    input  logic [31:0]       perf_nmc_rd_lines,
    input  logic [31:0]       perf_nmc_wr_lines,
    input  logic [31:0]       perf_cxl_rd_lines,
    input  logic [31:0]       perf_cxl_wr_lines,

    // Status mirrors (for multi-channel aggregator) & MSI-X IRQ output
    output logic              done_sticky_out,
    output logic              err_cfg_sticky_out,
    output logic              irq_out
);

    localparam logic [31:0] HDM_SIZE_KB    = (32'd1 << (LINE_ADDR_W - 4));
    localparam logic [63:0] HDM_SIZE_BYTES = (64'd1 << (LINE_ADDR_W + 6));

    // AXI4-Lite write tracking
    logic        aw_seen;
    logic [8:0]  aw_addr_q;
    logic        w_seen;
    logic [31:0] w_data_q;
    logic [3:0]  w_strb_q;

    logic        wr_fire;
    logic [8:0]  wr_addr;
    logic [31:0] wr_data;
    logic [3:0]  wr_strb;
    logic [8:0]  rd_addr;

    // CSR backing registers
    logic        irq_en_q;
    logic        done_sticky_q;
    logic        err_cfg_sticky_q;
    logic [31:0] cfg_rows_q;
    logic [31:0] cfg_chunks_q;
    logic [2:0]  cfg_k_bits_q;
    logic        cfg_rht_en_q;
    logic        cfg_bypass_act_sram_q;
    logic [31:0] addr_nibs_lo_q,   addr_nibs_hi_q;
    logic [31:0] addr_twists_lo_q, addr_twists_hi_q;
    logic [31:0] addr_act_lo_q,    addr_act_hi_q;
    logic [31:0] addr_out_lo_q,    addr_out_hi_q;
    logic [31:0] addr_rht_lo_q,    addr_rht_hi_q;
    logic [31:0] scratch_q;

    // CXL 3.0 DVSEC backing registers
    logic        dvsec_io_en_q;
    logic        dvsec_mem_en_q;
    logic [31:0] hdm_dec0_base_lo_q;
    logic [31:0] hdm_dec0_base_hi_q;
    logic        hdm_dec0_commit_q;

    // Upper address bits above ADDR_W are stored in HI regs for full 64-bit SW visibility
    /* verilator lint_off UNUSEDSIGNAL */
    logic [63:0] addr_nibs_full;
    logic [63:0] addr_twists_full;
    logic [63:0] addr_act_full;
    logic [63:0] addr_out_full;
    logic [63:0] addr_rht_full;
    logic [2:0]  unused_aw_hi;
    logic [2:0]  unused_ar_hi;
    /* verilator lint_on UNUSEDSIGNAL */

    assign unused_aw_hi     = s_axil_awaddr[11:9];
    assign unused_ar_hi     = s_axil_araddr[11:9];
    assign addr_nibs_full   = {addr_nibs_hi_q,   addr_nibs_lo_q};
    assign addr_twists_full = {addr_twists_hi_q, addr_twists_lo_q};
    assign addr_act_full    = {addr_act_hi_q,    addr_act_lo_q};
    assign addr_out_full    = {addr_out_hi_q,    addr_out_lo_q};
    assign addr_rht_full    = {addr_rht_hi_q,    addr_rht_lo_q};

    assign cfg_rows            = cfg_rows_q;
    assign cfg_chunks          = cfg_chunks_q;
    assign cfg_k_bits          = cfg_k_bits_q;
    assign cfg_rht_en          = cfg_rht_en_q;
    assign cfg_bypass_act_sram = cfg_bypass_act_sram_q;
    assign addr_nibs           = addr_nibs_full[ADDR_W-1:0];
    assign addr_twists         = addr_twists_full[ADDR_W-1:0];
    assign addr_act            = addr_act_full[ADDR_W-1:0];
    assign addr_out            = addr_out_full[ADDR_W-1:0];
    assign addr_rht_signs      = addr_rht_full[ADDR_W-1:0];
    assign cxl_mem_en_out      = dvsec_mem_en_q && hdm_dec0_commit_q;
    assign done_sticky_out     = done_sticky_q;
    assign err_cfg_sticky_out  = err_cfg_sticky_q;
    assign irq_out             = irq_en_q && done_sticky_q;

    // Write channel handshakes
    assign s_axil_awready = !aw_seen && !s_axil_bvalid;
    assign s_axil_wready  = !w_seen  && !s_axil_bvalid;
    assign s_axil_bresp   = 2'b00; // OKAY

    assign wr_fire = !s_axil_bvalid &&
                     (aw_seen || s_axil_awvalid) &&
                     (w_seen  || s_axil_wvalid);
    assign wr_addr = aw_seen ? aw_addr_q : s_axil_awaddr[8:0];
    assign wr_data = w_seen  ? w_data_q  : s_axil_wdata;
    assign wr_strb = w_seen  ? w_strb_q  : s_axil_wstrb;
    assign rd_addr = s_axil_araddr[8:0];

    // Helper: apply 4-bit AXI byte strobes to a 32-bit register (Yosys/Verilator/Vivado portable)
    function automatic logic [31:0] apply_wstrb(
        input logic [31:0] cur_val,
        input logic [31:0] new_val,
        input logic [3:0]  strb
    );
        logic [31:0] res;
        integer b;
        begin
            res = cur_val;
            for (b = 0; b < 4; b = b + 1) begin
                if (strb[b]) begin
                    res[b*8 +: 8] = new_val[b*8 +: 8];
                end
            end
            apply_wstrb = res;
        end
    endfunction

    // Read channel handshakes
    assign s_axil_arready = !s_axil_rvalid;
    assign s_axil_rresp   = 2'b00; // OKAY

    logic [31:0] rd_mux;
    always_comb begin
        unique case (rd_addr)
            CSR_DEVICE_ID:         rd_mux = TWINDRAGON_DEVICE_ID;
            CSR_CXL_CAP_HDR:       rd_mux = TWINDRAGON_CXL_CAP_HDR;
            CSR_HDM_SIZE_KB:       rd_mux = HDM_SIZE_KB;
            CSR_CTRL:              rd_mux = {28'd0, irq_en_q, 3'd0};
            CSR_STATUS:            rd_mux = {28'd0, nmc_busy, err_cfg_sticky_q, done_sticky_q, nmc_busy};
            CSR_CFG_ROWS:          rd_mux = cfg_rows_q;
            CSR_CFG_CHUNKS:        rd_mux = cfg_chunks_q;
            CSR_CFG_K_BITS:        rd_mux = {29'd0, cfg_k_bits_q};
            CSR_ADDR_NIBS_LO:      rd_mux = addr_nibs_lo_q;
            CSR_ADDR_NIBS_HI:      rd_mux = addr_nibs_hi_q;
            CSR_ADDR_TWISTS_LO:    rd_mux = addr_twists_lo_q;
            CSR_ADDR_TWISTS_HI:    rd_mux = addr_twists_hi_q;
            CSR_ADDR_ACT_LO:       rd_mux = addr_act_lo_q;
            CSR_ADDR_ACT_HI:       rd_mux = addr_act_hi_q;
            CSR_ADDR_OUT_LO:       rd_mux = addr_out_lo_q;
            CSR_ADDR_OUT_HI:       rd_mux = addr_out_hi_q;
            CSR_PERF_NMC_CYCLES:   rd_mux = perf_nmc_cycles;
            CSR_PERF_NMC_RD_LINES: rd_mux = perf_nmc_rd_lines;
            CSR_PERF_NMC_WR_LINES: rd_mux = perf_nmc_wr_lines;
            CSR_PERF_CXL_RD_LINES: rd_mux = perf_cxl_rd_lines;
            CSR_PERF_CXL_WR_LINES: rd_mux = perf_cxl_wr_lines;
            CSR_SCRATCH:           rd_mux = scratch_q;
            CSR_CFG_FLAGS:         rd_mux = {30'd0, cfg_bypass_act_sram_q, cfg_rht_en_q};
            CSR_ADDR_RHT_LO:       rd_mux = addr_rht_lo_q;
            CSR_ADDR_RHT_HI:       rd_mux = addr_rht_hi_q;
            // CXL 3.0 DVSEC Capability Space
            CSR_DVSEC_HDR1:        rd_mux = CXL_DVSEC_HDR1_VAL;
            CSR_DVSEC_HDR2:        rd_mux = CXL_DVSEC_HDR2_VAL;
            CSR_CXL_DVSEC_CAP:     rd_mux = CXL_DVSEC_CAP_VAL;
            CSR_CXL_DVSEC_CTRL:    rd_mux = {30'd0, dvsec_mem_en_q, dvsec_io_en_q};
            CSR_CXL_DVSEC_STATUS:  rd_mux = {31'd0, (dvsec_mem_en_q && hdm_dec0_commit_q)};
            CSR_HDM_DEC0_BASE_LO:  rd_mux = hdm_dec0_base_lo_q;
            CSR_HDM_DEC0_BASE_HI:  rd_mux = hdm_dec0_base_hi_q;
            CSR_HDM_DEC0_SIZE_LO:  rd_mux = HDM_SIZE_BYTES[31:0];
            CSR_HDM_DEC0_SIZE_HI:  rd_mux = HDM_SIZE_BYTES[63:32];
            CSR_HDM_DEC0_CTRL:     rd_mux = {30'd0, hdm_dec0_commit_q, hdm_dec0_commit_q};
            default:               rd_mux = 32'hDEAD_BEEF;
        endcase
    end

    always_ff @(posedge clk or negedge rst_n) begin
        if (!rst_n) begin
            aw_seen               <= 1'b0;
            aw_addr_q             <= 9'd0;
            w_seen                <= 1'b0;
            w_data_q              <= 32'd0;
            w_strb_q              <= 4'd0;
            s_axil_bvalid         <= 1'b0;
            s_axil_rvalid         <= 1'b0;
            s_axil_rdata          <= 32'd0;
            start_pulse           <= 1'b0;
            perf_clr_pulse        <= 1'b0;
            irq_en_q              <= 1'b0;
            done_sticky_q         <= 1'b0;
            err_cfg_sticky_q      <= 1'b0;
            cfg_rows_q            <= 32'd0;
            cfg_chunks_q          <= 32'd0;
            cfg_k_bits_q          <= 3'd4;
            cfg_rht_en_q          <= 1'b0;
            cfg_bypass_act_sram_q <= 1'b0;
            addr_nibs_lo_q        <= 32'd0;
            addr_nibs_hi_q        <= 32'd0;
            addr_twists_lo_q      <= 32'd0;
            addr_twists_hi_q      <= 32'd0;
            addr_act_lo_q         <= 32'd0;
            addr_act_hi_q         <= 32'd0;
            addr_out_lo_q         <= 32'd0;
            addr_out_hi_q         <= 32'd0;
            addr_rht_lo_q         <= 32'd0;
            addr_rht_hi_q         <= 32'd0;
            scratch_q             <= 32'd0;
            // Default CXL.io + CXL.mem + HDM Decoder 0 committed for immediate PoC bring-up
            dvsec_io_en_q         <= 1'b1;
            dvsec_mem_en_q        <= 1'b1;
            hdm_dec0_base_lo_q    <= 32'd0;
            hdm_dec0_base_hi_q    <= 32'd0;
            hdm_dec0_commit_q     <= 1'b1;
        end else begin
            // Single-cycle pulses default low
            start_pulse    <= 1'b0;
            perf_clr_pulse <= 1'b0;

            // External broadcast triggers from multi-channel controller
            if (ext_clr_perf_pulse) begin
                perf_clr_pulse <= 1'b1;
            end
            if (ext_clr_done_pulse) begin
                done_sticky_q    <= 1'b0;
                err_cfg_sticky_q <= 1'b0;
            end
            if (ext_start_pulse && !nmc_busy) begin
                done_sticky_q    <= 1'b0;
                err_cfg_sticky_q <= 1'b0;
                start_pulse      <= 1'b1;
            end

            // Sticky status latches from NMC engine
            if (nmc_done_pulse) begin
                done_sticky_q <= 1'b1;
            end
            if (nmc_err_cfg_pulse) begin
                err_cfg_sticky_q <= 1'b1;
            end

            // AXI4-Lite Write Response drain
            if (s_axil_bvalid && s_axil_bready) begin
                s_axil_bvalid <= 1'b0;
            end

            // AXI4-Lite Write Commit
            if (wr_fire) begin
                aw_seen       <= 1'b0;
                w_seen        <= 1'b0;
                s_axil_bvalid <= 1'b1;

                unique case (wr_addr)
                    CSR_CTRL: begin
                        if (wr_strb[0]) begin
                            irq_en_q <= wr_data[3];
                            if (wr_data[2]) begin
                                perf_clr_pulse <= 1'b1;
                            end
                            if (wr_data[1]) begin
                                done_sticky_q    <= 1'b0;
                                err_cfg_sticky_q <= 1'b0;
                            end
                            if (wr_data[0] && !nmc_busy) begin
                                done_sticky_q    <= 1'b0;
                                err_cfg_sticky_q <= 1'b0;
                                start_pulse      <= 1'b1;
                            end
                        end
                    end
                    CSR_CFG_ROWS:       if (!nmc_busy) cfg_rows_q       <= apply_wstrb(cfg_rows_q, wr_data, wr_strb);
                    CSR_CFG_CHUNKS:     if (!nmc_busy) cfg_chunks_q     <= apply_wstrb(cfg_chunks_q, wr_data, wr_strb);
                    CSR_CFG_K_BITS:     if (!nmc_busy && wr_strb[0]) cfg_k_bits_q <= wr_data[2:0];
                    CSR_ADDR_NIBS_LO:   if (!nmc_busy) addr_nibs_lo_q   <= apply_wstrb(addr_nibs_lo_q, wr_data, wr_strb);
                    CSR_ADDR_NIBS_HI:   if (!nmc_busy) addr_nibs_hi_q   <= apply_wstrb(addr_nibs_hi_q, wr_data, wr_strb);
                    CSR_ADDR_TWISTS_LO: if (!nmc_busy) addr_twists_lo_q <= apply_wstrb(addr_twists_lo_q, wr_data, wr_strb);
                    CSR_ADDR_TWISTS_HI: if (!nmc_busy) addr_twists_hi_q <= apply_wstrb(addr_twists_hi_q, wr_data, wr_strb);
                    CSR_ADDR_ACT_LO:    if (!nmc_busy) addr_act_lo_q    <= apply_wstrb(addr_act_lo_q, wr_data, wr_strb);
                    CSR_ADDR_ACT_HI:    if (!nmc_busy) addr_act_hi_q    <= apply_wstrb(addr_act_hi_q, wr_data, wr_strb);
                    CSR_ADDR_OUT_LO:    if (!nmc_busy) addr_out_lo_q    <= apply_wstrb(addr_out_lo_q, wr_data, wr_strb);
                    CSR_ADDR_OUT_HI:    if (!nmc_busy) addr_out_hi_q    <= apply_wstrb(addr_out_hi_q, wr_data, wr_strb);
                    CSR_SCRATCH:        scratch_q <= apply_wstrb(scratch_q, wr_data, wr_strb);
                    CSR_CFG_FLAGS: begin
                        if (!nmc_busy && wr_strb[0]) begin
                            cfg_rht_en_q          <= wr_data[0];
                            cfg_bypass_act_sram_q <= wr_data[1];
                        end
                    end
                    CSR_ADDR_RHT_LO:    if (!nmc_busy) addr_rht_lo_q <= apply_wstrb(addr_rht_lo_q, wr_data, wr_strb);
                    CSR_ADDR_RHT_HI:    if (!nmc_busy) addr_rht_hi_q <= apply_wstrb(addr_rht_hi_q, wr_data, wr_strb);
                    CSR_CXL_DVSEC_CTRL: begin
                        if (wr_strb[0]) begin
                            dvsec_io_en_q  <= wr_data[0];
                            dvsec_mem_en_q <= wr_data[1];
                        end
                    end
                    CSR_HDM_DEC0_BASE_LO: hdm_dec0_base_lo_q <= apply_wstrb(hdm_dec0_base_lo_q, wr_data, wr_strb);
                    CSR_HDM_DEC0_BASE_HI: hdm_dec0_base_hi_q <= apply_wstrb(hdm_dec0_base_hi_q, wr_data, wr_strb);
                    CSR_HDM_DEC0_CTRL:    if (wr_strb[0]) hdm_dec0_commit_q <= wr_data[0];
                    default: begin
                        // Ignore writes to RO/unmapped registers
                    end
                endcase
            end else begin
                if (s_axil_awvalid && s_axil_awready) begin
                    aw_seen   <= 1'b1;
                    aw_addr_q <= s_axil_awaddr[8:0];
                end
                if (s_axil_wvalid && s_axil_wready) begin
                    w_seen   <= 1'b1;
                    w_data_q <= s_axil_wdata;
                    w_strb_q <= s_axil_wstrb;
                end
            end

            // AXI4-Lite Read Channel
            if (s_axil_arvalid && s_axil_arready) begin
                s_axil_rdata  <= rd_mux;
                s_axil_rvalid <= 1'b1;
            end else if (s_axil_rvalid && s_axil_rready) begin
                s_axil_rvalid <= 1'b0;
            end
        end
    end

endmodule

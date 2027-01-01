// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// AWS EC2 F2 Custom Logic Top-Level (`cl_twindragon_top`)
//
// Targets AMD/Xilinx Virtex UltraScale+ XCVU47P (16 GiB HBM2 @ 460 GB/s) on
// AWS EC2 F2 (`f2.6xlarge` / `f2.12xlarge` / `f2.48xlarge`) via aws-fpga HDK.
//
// Architecture:
//   - `NUM_HBM_CH` (default 16 -> 512 parallel zero-DSP PEs; configurable 4/16/32)
//     row-sharded unified T16+T24 compute slices wired directly to HBM2 AXI4 ports.
//   - OCL AXI4-Lite (BAR0, `fpga_pci_poke/peek`): global CSRs + broadcast START.
//   - Broadcast Activation Write Port: host DMA writes activation vector `x` ONCE;
//     it fans out into all `NUM_HBM_CH` on-chip 16 KiB scratchpad SRAMs simultaneously.
// =============================================================================
`timescale 1ns/1ps
module cl_twindragon_top #(
    parameter int NUM_HBM_CH      = 16,  // 16 x 32 PEs = 512 zero-DSP PEs (saturates 32 HBM2 PCs)
    parameter int AXI_ADDR_W      = 34,
    parameter int ACT_W           = 8,
    parameter int ACT_SRAM_ADDR_W = 8
) (
    input  logic                    clk_main_a0,
    input  logic                    rst_main_n,

    // AWS F2 OCL AXI4-Lite Slave (BAR0 CSRs)
    input  logic [31:0]             sh_ocl_awaddr,
    input  logic                    sh_ocl_awvalid,
    output logic                    ocl_sh_awready,
    input  logic [31:0]             sh_ocl_wdata,
    input  logic [3:0]              sh_ocl_wstrb,
    input  logic                    sh_ocl_wvalid,
    output logic                    ocl_sh_wready,
    output logic [1:0]              ocl_sh_bresp,
    output logic                    ocl_sh_bvalid,
    input  logic                    sh_ocl_bready,
    input  logic [31:0]             sh_ocl_araddr,
    input  logic                    sh_ocl_arvalid,
    output logic                    ocl_sh_arready,
    output logic [31:0]             ocl_sh_rdata,
    output logic [1:0]              ocl_sh_rresp,
    output logic                    ocl_sh_rvalid,
    input  logic                    sh_ocl_rready,

    // Broadcast Activation Scratchpad Write Port (from PCIS DMA aperture)
    input  logic                    act_bcast_en,
    input  logic [ACT_SRAM_ADDR_W-1:0] act_bcast_addr,
    input  logic [511:0]            act_bcast_data,

    // Flattened AXI4-512b HBM2 Master Ports (NUM_HBM_CH channels)
    output logic [NUM_HBM_CH*AXI_ADDR_W-1:0] hbm_araddr,
    output logic [NUM_HBM_CH*8-1:0]          hbm_arlen,
    output logic [NUM_HBM_CH*3-1:0]          hbm_arsize,
    output logic [NUM_HBM_CH*2-1:0]          hbm_arburst,
    output logic [NUM_HBM_CH-1:0]            hbm_arvalid,
    input  logic [NUM_HBM_CH-1:0]            hbm_arready,
    input  logic [NUM_HBM_CH*512-1:0]        hbm_rdata,
    input  logic [NUM_HBM_CH*2-1:0]          hbm_rresp,
    input  logic [NUM_HBM_CH-1:0]            hbm_rlast,
    input  logic [NUM_HBM_CH-1:0]            hbm_rvalid,
    output logic [NUM_HBM_CH-1:0]            hbm_rready,

    output logic [NUM_HBM_CH*AXI_ADDR_W-1:0] hbm_awaddr,
    output logic [NUM_HBM_CH*8-1:0]          hbm_awlen,
    output logic [NUM_HBM_CH*3-1:0]          hbm_awsize,
    output logic [NUM_HBM_CH*2-1:0]          hbm_awburst,
    output logic [NUM_HBM_CH-1:0]            hbm_awvalid,
    input  logic [NUM_HBM_CH-1:0]            hbm_awready,
    output logic [NUM_HBM_CH*512-1:0]        hbm_wdata,
    output logic [NUM_HBM_CH*64-1:0]         hbm_wstrb,
    output logic [NUM_HBM_CH-1:0]            hbm_wlast,
    output logic [NUM_HBM_CH-1:0]            hbm_wvalid,
    input  logic [NUM_HBM_CH-1:0]            hbm_wready,
    input  logic [NUM_HBM_CH*2-1:0]          hbm_bresp,
    input  logic [NUM_HBM_CH-1:0]            hbm_bvalid,
    output logic [NUM_HBM_CH-1:0]            hbm_bready
);

    /* verilator lint_off UNUSEDSIGNAL */
    logic [3:0]  unused_wstrb;
    logic [19:0] unused_aw_hi, unused_ar_hi;
    assign unused_wstrb = sh_ocl_wstrb;
    assign unused_aw_hi = sh_ocl_awaddr[31:12];
    assign unused_ar_hi = sh_ocl_araddr[31:12];
    /* verilator lint_on UNUSEDSIGNAL */

    // OCL CSR Register Map
    //   0x000: DEVICE_ID (0x7D24_F201 = Twindragon F2 Unified T16+T24 v1)
    //   0x004: CAP_INFO  ({NUM_HBM_CH[15:0], 16'd32})
    //   0x008: CTRL      ([0]=BCAST_START pulse, [1]=MODE_F24, [2]=CONJ_EN, [6:4]=K_BITS)
    //   0x00C: STATUS    ([0]=ANY_BUSY, [1]=ALL_DONE)
    //   0x010: CFG_BLOCKS_PER_CH
    //   0x014: CFG_CHUNKS
    //   0x018: BASE_W_LO  (byte offset within each HBM channel)
    //   0x01C: BASE_TW_LO
    //   0x020: BASE_OUT_LO
    //   0x024: PERF_CYCLES (ch 0 wall clock)
    //   0x028: PERF_HBM_RD_BEATS_TOTAL
    //   0x02C: PERF_HBM_WR_BEATS_TOTAL
    logic        bcast_start_pulse;
    logic        cfg_mode_f24, cfg_conj_en;
    logic [2:0]  cfg_k_bits;
    logic [31:0] cfg_blocks, cfg_chunks;
    logic [31:0] cfg_base_w, cfg_base_tw, cfg_base_out;

    logic [NUM_HBM_CH-1:0] ch_busy, ch_done;
    logic [31:0]           ch_perf_cyc [0:NUM_HBM_CH-1];
    logic [31:0]           ch_perf_rd  [0:NUM_HBM_CH-1];
    logic [31:0]           ch_perf_wr  [0:NUM_HBM_CH-1];
    logic [31:0]           tot_rd_beats, tot_wr_beats;

    integer ci;
    always_comb begin
        tot_rd_beats = 32'd0;
        tot_wr_beats = 32'd0;
        for (ci = 0; ci < NUM_HBM_CH; ci = ci + 1) begin
            tot_rd_beats = tot_rd_beats + ch_perf_rd[ci];
            tot_wr_beats = tot_wr_beats + ch_perf_wr[ci];
        end
    end

    // Simple AXI4-Lite OCL Responder
    logic        wr_aw_seen, wr_w_seen;
    logic [11:0] wr_addr_q;
    logic [31:0] wr_data_q;
    logic        bvalid_q, rvalid_q;
    logic [31:0] rdata_q;

    assign ocl_sh_awready = !wr_aw_seen && !bvalid_q;
    assign ocl_sh_wready  = !wr_w_seen  && !bvalid_q;
    assign ocl_sh_bvalid  = bvalid_q;
    assign ocl_sh_bresp   = 2'b00;
    assign ocl_sh_arready = !rvalid_q;
    assign ocl_sh_rvalid  = rvalid_q;
    assign ocl_sh_rdata   = rdata_q;
    assign ocl_sh_rresp   = 2'b00;

    always_ff @(posedge clk_main_a0 or negedge rst_main_n) begin
        if (!rst_main_n) begin
            wr_aw_seen        <= 1'b0;
            wr_w_seen         <= 1'b0;
            wr_addr_q         <= 12'd0;
            wr_data_q         <= 32'd0;
            bvalid_q          <= 1'b0;
            rvalid_q          <= 1'b0;
            rdata_q           <= 32'd0;
            bcast_start_pulse <= 1'b0;
            cfg_mode_f24      <= 1'b0;
            cfg_conj_en       <= 1'b0;
            cfg_k_bits        <= 3'd4;
            cfg_blocks        <= 32'd0;
            cfg_chunks        <= 32'd0;
            cfg_base_w        <= 32'd0;
            cfg_base_tw       <= 32'd0;
            cfg_base_out      <= 32'd0;
        end else begin
            bcast_start_pulse <= 1'b0;

            if (sh_ocl_awvalid && ocl_sh_awready) begin
                wr_aw_seen <= 1'b1;
                wr_addr_q  <= sh_ocl_awaddr[11:0];
            end
            if (sh_ocl_wvalid && ocl_sh_wready) begin
                wr_w_seen <= 1'b1;
                wr_data_q <= sh_ocl_wdata;
            end
            if ((wr_aw_seen || (sh_ocl_awvalid && ocl_sh_awready)) &&
                (wr_w_seen  || (sh_ocl_wvalid  && ocl_sh_wready))  && !bvalid_q) begin
                logic [11:0] wa;
                logic [31:0] wd;
                wa = wr_aw_seen ? wr_addr_q : sh_ocl_awaddr[11:0];
                wd = wr_w_seen  ? wr_data_q : sh_ocl_wdata;
                unique case (wa)
                    12'h008: begin
                        bcast_start_pulse <= wd[0];
                        cfg_mode_f24      <= wd[1];
                        cfg_conj_en       <= wd[2];
                        cfg_k_bits        <= wd[6:4];
                    end
                    12'h010: cfg_blocks   <= wd;
                    12'h014: cfg_chunks   <= wd;
                    12'h018: cfg_base_w   <= wd;
                    12'h01C: cfg_base_tw  <= wd;
                    12'h020: cfg_base_out <= wd;
                    default: ;
                endcase
                wr_aw_seen <= 1'b0;
                wr_w_seen  <= 1'b0;
                bvalid_q   <= 1'b1;
            end else if (bvalid_q && sh_ocl_bready) begin
                bvalid_q <= 1'b0;
            end

            if (sh_ocl_arvalid && ocl_sh_arready) begin
                unique case (sh_ocl_araddr[11:0])
                    12'h000: rdata_q <= 32'h7D24_F201;
                    12'h004: rdata_q <= {NUM_HBM_CH[15:0], 16'd32};
                    12'h008: rdata_q <= {25'd0, cfg_k_bits, 1'b0, cfg_conj_en, cfg_mode_f24, 1'b0};
                    12'h00C: rdata_q <= {30'd0, (&ch_done), (|ch_busy)};
                    12'h010: rdata_q <= cfg_blocks;
                    12'h014: rdata_q <= cfg_chunks;
                    12'h018: rdata_q <= cfg_base_w;
                    12'h01C: rdata_q <= cfg_base_tw;
                    12'h020: rdata_q <= cfg_base_out;
                    12'h024: rdata_q <= ch_perf_cyc[0];
                    12'h028: rdata_q <= tot_rd_beats;
                    12'h02C: rdata_q <= tot_wr_beats;
                    default: rdata_q <= 32'hDEAD_BEEF;
                endcase
                rvalid_q <= 1'b1;
            end else if (rvalid_q && sh_ocl_rready) begin
                rvalid_q <= 1'b0;
            end
        end
    end

    // Instantiate NUM_HBM_CH Parallel Unified Compute Slices (0 DSPs)
    genvar ch;
    generate
        for (ch = 0; ch < NUM_HBM_CH; ch = ch + 1) begin : gen_hbm_ch
            cl_twindragon_hbm_channel #(
                .AXI_ADDR_W     (AXI_ADDR_W),
                .ACT_W          (ACT_W),
                .ACT_SRAM_ADDR_W(ACT_SRAM_ADDR_W)
            ) u_ch (
                .clk              (clk_main_a0),
                .rst_n            (rst_main_n),
                .start_pulse      (bcast_start_pulse),
                .mode_f24         (cfg_mode_f24),
                .conj_en          (cfg_conj_en),
                .cfg_k_bits       (cfg_k_bits),
                .cfg_blocks       (cfg_blocks),
                .cfg_chunks       (cfg_chunks),
                .base_w_addr      ({{(AXI_ADDR_W-32){1'b0}}, cfg_base_w}),
                .base_tw_addr     ({{(AXI_ADDR_W-32){1'b0}}, cfg_base_tw}),
                .base_out_addr    ({{(AXI_ADDR_W-32){1'b0}}, cfg_base_out}),
                .act_wr_en        (act_bcast_en),
                .act_wr_addr      (act_bcast_addr),
                .act_wr_data      (act_bcast_data),
                .busy             (ch_busy[ch]),
                .done_sticky      (ch_done[ch]),
                .perf_cycles      (ch_perf_cyc[ch]),
                .perf_hbm_rd_beats(ch_perf_rd[ch]),
                .perf_hbm_wr_beats(ch_perf_wr[ch]),
                .m_axi_araddr     (hbm_araddr [ch*AXI_ADDR_W +: AXI_ADDR_W]),
                .m_axi_arlen      (hbm_arlen  [ch*8  +: 8]),
                .m_axi_arsize     (hbm_arsize [ch*3  +: 3]),
                .m_axi_arburst    (hbm_arburst[ch*2  +: 2]),
                .m_axi_arvalid    (hbm_arvalid[ch]),
                .m_axi_arready    (hbm_arready[ch]),
                .m_axi_rdata      (hbm_rdata  [ch*512 +: 512]),
                .m_axi_rresp      (hbm_rresp  [ch*2  +: 2]),
                .m_axi_rlast      (hbm_rlast  [ch]),
                .m_axi_rvalid     (hbm_rvalid [ch]),
                .m_axi_rready     (hbm_rready [ch]),
                .m_axi_awaddr     (hbm_awaddr [ch*AXI_ADDR_W +: AXI_ADDR_W]),
                .m_axi_awlen      (hbm_awlen  [ch*8  +: 8]),
                .m_axi_awsize     (hbm_awsize [ch*3  +: 3]),
                .m_axi_awburst    (hbm_awburst[ch*2  +: 2]),
                .m_axi_awvalid    (hbm_awvalid[ch]),
                .m_axi_awready    (hbm_awready[ch]),
                .m_axi_wdata      (hbm_wdata  [ch*512 +: 512]),
                .m_axi_wstrb      (hbm_wstrb  [ch*64 +: 64]),
                .m_axi_wlast      (hbm_wlast  [ch]),
                .m_axi_wvalid     (hbm_wvalid [ch]),
                .m_axi_wready     (hbm_wready [ch]),
                .m_axi_bresp      (hbm_bresp  [ch*2  +: 2]),
                .m_axi_bvalid     (hbm_bvalid [ch]),
                .m_axi_bready     (hbm_bready [ch])
            );
        end
    endgenerate

endmodule

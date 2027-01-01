// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Verilator Full AWS F2 Shell Co-Simulation Harness (`cl_twindragon`)
//
// Drives the exact AWS F2 Custom Logic top-level (`cl_twindragon` with real
// `cl_ports.vh`):
//   - AppPF BAR0 `ocl_cl_*` AXI4-Lite CSRs
//   - AppPF BAR4 `sh_cl_dma_pcis_*` 512-bit multi-beat AXI4 XDMA bursts
//   - Bit-28 BAR4 broadcast aperture (0x1000_0000) -> 4 channels in 1 burst
//   - Bit-exact verification against golden Rust `HTwistBlockedMatrix` vectors
// =============================================================================
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "Vcl_twindragon.h"
#include "verilated.h"

static constexpr uint64_t F2_CH_STRIDE      = 1ULL << 19; // LINE_ADDR_W=13 -> 512 KiB/ch
static constexpr uint64_t F2_BCAST_APERTURE = 1ULL << 28; // 0x1000_0000 (inside F2 BAR4)

static constexpr uint32_t CSR_CFG_ROWS       = 0x014;
static constexpr uint32_t CSR_CFG_CHUNKS     = 0x018;
static constexpr uint32_t CSR_CFG_K_BITS     = 0x01C;
static constexpr uint32_t CSR_ADDR_NIBS_LO   = 0x020;
static constexpr uint32_t CSR_ADDR_NIBS_HI   = 0x024;
static constexpr uint32_t CSR_ADDR_TWISTS_LO = 0x028;
static constexpr uint32_t CSR_ADDR_TWISTS_HI = 0x02C;
static constexpr uint32_t CSR_ADDR_ACT_LO    = 0x030;
static constexpr uint32_t CSR_ADDR_ACT_HI    = 0x034;
static constexpr uint32_t CSR_ADDR_OUT_LO    = 0x038;
static constexpr uint32_t CSR_ADDR_OUT_HI    = 0x03C;
static constexpr uint32_t CSR_CFG_FLAGS      = 0x058;
static constexpr uint32_t CSR_ADDR_RHT_LO    = 0x05C;
static constexpr uint32_t CSR_ADDR_RHT_HI    = 0x060;
static constexpr uint32_t CSR_DVSEC_HDR1     = 0x100;

static constexpr uint32_t MC_CSR_DEVICE_ID     = 0x800;
static constexpr uint32_t MC_CSR_INFO          = 0x804;
static constexpr uint32_t MC_CSR_GLOBAL_CTRL   = 0x808;
static constexpr uint32_t MC_CSR_GLOBAL_STATUS = 0x80C;
static constexpr uint32_t MC_CSR_BCAST_MASK    = 0x810;
static constexpr uint32_t MC_CSR_PERF_CYCLES   = 0x814;
static constexpr uint32_t MC_CSR_PERF_HDM_RD   = 0x818;
static constexpr uint32_t MC_CSR_PERF_HDM_WR   = 0x81C;
static constexpr uint32_t MC_CSR_PERF_CXL_RD   = 0x820;
static constexpr uint32_t MC_CSR_PERF_CXL_WR   = 0x824;

template <typename T>
static T read_le(std::ifstream& in) {
    T v{};
    in.read(reinterpret_cast<char*>(&v), sizeof(T));
    return v;
}

struct F2ShellDriver {
    Vcl_twindragon* dut;
    uint16_t next_id = 1;

    void tick() {
        dut->clk_main_a0 = 0;
        dut->eval();
        dut->clk_main_a0 = 1;
        dut->eval();
    }

    void reset() {
        dut->rst_main_n = 0;
        dut->sh_cl_flr_assert = 0;
        dut->sh_cl_apppf_irq_ack = 0;
        dut->ocl_cl_awaddr = 0;
        dut->ocl_cl_awvalid = 0;
        dut->ocl_cl_wdata = 0;
        dut->ocl_cl_wstrb = 0;
        dut->ocl_cl_wvalid = 0;
        dut->ocl_cl_bready = 0;
        dut->ocl_cl_araddr = 0;
        dut->ocl_cl_arvalid = 0;
        dut->ocl_cl_rready = 0;
        dut->sh_cl_dma_pcis_awid = 0;
        dut->sh_cl_dma_pcis_awaddr = 0;
        dut->sh_cl_dma_pcis_awlen = 0;
        dut->sh_cl_dma_pcis_awsize = 6; // 64 bytes
        dut->sh_cl_dma_pcis_awburst = 1; // INCR
        dut->sh_cl_dma_pcis_awvalid = 0;
        dut->sh_cl_dma_pcis_wstrb = 0;
        dut->sh_cl_dma_pcis_wlast = 0;
        dut->sh_cl_dma_pcis_wvalid = 0;
        dut->sh_cl_dma_pcis_bready = 0;
        dut->sh_cl_dma_pcis_arid = 0;
        dut->sh_cl_dma_pcis_araddr = 0;
        dut->sh_cl_dma_pcis_arlen = 0;
        dut->sh_cl_dma_pcis_arsize = 6;
        dut->sh_cl_dma_pcis_arburst = 1;
        dut->sh_cl_dma_pcis_arvalid = 0;
        dut->sh_cl_dma_pcis_rready = 0;
        std::memset(dut->sh_cl_dma_pcis_wdata.m_storage, 0, 64);
        for (int i = 0; i < 12; ++i) tick();
        dut->rst_main_n = 1;
        for (int i = 0; i < 12; ++i) tick();
    }

    // AppPF BAR0 OCL AXI4-Lite Write
    void ocl_write(uint32_t addr, uint32_t data) {
        dut->ocl_cl_awaddr = addr;
        dut->ocl_cl_awvalid = 1;
        dut->ocl_cl_wdata = data;
        dut->ocl_cl_wstrb = 0xF;
        dut->ocl_cl_wvalid = 1;
        dut->ocl_cl_bready = 1;
        bool aw_done = false, w_done = false;
        while (!aw_done || !w_done) {
            dut->eval();
            bool aw_ok = !aw_done && dut->cl_ocl_awready;
            bool w_ok  = !w_done  && dut->cl_ocl_wready;
            tick();
            if (aw_ok) { aw_done = true; dut->ocl_cl_awvalid = 0; }
            if (w_ok)  { w_done  = true; dut->ocl_cl_wvalid  = 0; }
        }
        while (!dut->cl_ocl_bvalid) tick();
        if (dut->cl_ocl_bresp != 0) {
            std::cerr << "FATAL: OCL BRESP=" << int(dut->cl_ocl_bresp) << "\n";
            std::exit(1);
        }
        tick();
        dut->ocl_cl_bready = 0;
    }

    // AppPF BAR0 OCL AXI4-Lite Read
    uint32_t ocl_read(uint32_t addr) {
        dut->ocl_cl_araddr = addr;
        dut->ocl_cl_arvalid = 1;
        dut->ocl_cl_rready = 1;
        while (true) {
            dut->eval();
            bool ok = dut->cl_ocl_arready;
            tick();
            if (ok) { dut->ocl_cl_arvalid = 0; break; }
        }
        while (!dut->cl_ocl_rvalid) tick();
        uint32_t val = dut->cl_ocl_rdata;
        tick();
        dut->ocl_cl_rready = 0;
        return val;
    }

    // AppPF BAR4 512-bit Multi-Beat AXI4 Burst Write (up to 64 beats = 4 KiB per burst)
    void pcis_dma_write(uint64_t addr, const uint8_t* data, size_t nbytes) {
        size_t total_beats = (nbytes + 63) / 64;
        size_t sent = 0;
        while (sent < total_beats) {
            size_t burst = std::min<size_t>(64, total_beats - sent);
            uint16_t id = next_id++;
            dut->sh_cl_dma_pcis_awid = id;
            dut->sh_cl_dma_pcis_awaddr = addr + sent * 64ULL;
            dut->sh_cl_dma_pcis_awlen = uint8_t(burst - 1);
            dut->sh_cl_dma_pcis_awvalid = 1;
            while (true) {
                dut->eval();
                bool ok = dut->cl_sh_dma_pcis_awready;
                tick();
                if (ok) { dut->sh_cl_dma_pcis_awvalid = 0; break; }
            }
            for (size_t b = 0; b < burst; ++b) {
                uint8_t line[64] = {0};
                size_t byte_off = (sent + b) * 64;
                size_t rem = (byte_off < nbytes) ? std::min<size_t>(64, nbytes - byte_off) : 0;
                if (rem > 0) std::memcpy(line, data + byte_off, rem);
                std::memcpy(dut->sh_cl_dma_pcis_wdata.m_storage, line, 64);
                dut->sh_cl_dma_pcis_wstrb = ~0ULL;
                dut->sh_cl_dma_pcis_wlast = (b + 1 == burst) ? 1 : 0;
                dut->sh_cl_dma_pcis_wvalid = 1;
                while (true) {
                    dut->eval();
                    bool ok = dut->cl_sh_dma_pcis_wready;
                    tick();
                    if (ok) { dut->sh_cl_dma_pcis_wvalid = 0; dut->sh_cl_dma_pcis_wlast = 0; break; }
                }
            }
            dut->sh_cl_dma_pcis_bready = 1;
            while (!dut->cl_sh_dma_pcis_bvalid) tick();
            if (dut->cl_sh_dma_pcis_bid != id || dut->cl_sh_dma_pcis_bresp != 0) {
                std::cerr << "FATAL: PCIS write BRESP=" << int(dut->cl_sh_dma_pcis_bresp) << "\n";
                std::exit(1);
            }
            tick();
            dut->sh_cl_dma_pcis_bready = 0;
            sent += burst;
        }
    }

    // AppPF BAR4 512-bit Multi-Beat AXI4 Burst Read
    void pcis_dma_read(uint64_t addr, uint8_t* out, size_t nbytes) {
        size_t total_beats = (nbytes + 63) / 64;
        size_t rcvd = 0;
        while (rcvd < total_beats) {
            size_t burst = std::min<size_t>(64, total_beats - rcvd);
            uint16_t id = next_id++;
            dut->sh_cl_dma_pcis_arid = id;
            dut->sh_cl_dma_pcis_araddr = addr + rcvd * 64ULL;
            dut->sh_cl_dma_pcis_arlen = uint8_t(burst - 1);
            dut->sh_cl_dma_pcis_arvalid = 1;
            while (true) {
                dut->eval();
                bool ok = dut->cl_sh_dma_pcis_arready;
                tick();
                if (ok) { dut->sh_cl_dma_pcis_arvalid = 0; break; }
            }
            dut->sh_cl_dma_pcis_rready = 1;
            for (size_t b = 0; b < burst; ++b) {
                while (!dut->cl_sh_dma_pcis_rvalid) tick();
                if (dut->cl_sh_dma_pcis_rid != id || dut->cl_sh_dma_pcis_rresp != 0) {
                    std::cerr << "FATAL: PCIS read RRESP=" << int(dut->cl_sh_dma_pcis_rresp) << "\n";
                    std::exit(1);
                }
                bool expect_last = (b + 1 == burst);
                if (bool(dut->cl_sh_dma_pcis_rlast) != expect_last) {
                    std::cerr << "FATAL: PCIS RLAST mismatch on beat " << b << "\n";
                    std::exit(1);
                }
                size_t byte_off = (rcvd + b) * 64;
                size_t rem = (byte_off < nbytes) ? std::min<size_t>(64, nbytes - byte_off) : 0;
                if (rem > 0) std::memcpy(out + byte_off, dut->cl_sh_dma_pcis_rdata.m_storage, rem);
                tick();
            }
            dut->sh_cl_dma_pcis_rready = 0;
            rcvd += burst;
        }
    }
};

static bool run_case(F2ShellDriver& drv, const std::string& path, const std::string& label) {
    std::ifstream in(path, std::ios::binary);
    if (!in) { std::cerr << "ERROR: cannot open " << path << "\n"; return false; }

    uint32_t num_ch       = read_le<uint32_t>(in);
    uint32_t rows         = read_le<uint32_t>(in);
    uint32_t chunks       = read_le<uint32_t>(in);
    uint32_t k_bits       = read_le<uint32_t>(in);
    uint32_t rht_en       = read_le<uint32_t>(in);
    uint32_t rht_sign_len = read_le<uint32_t>(in);
    uint32_t cols         = chunks * 4;

    std::vector<int16_t> x_raw(cols);
    in.read(reinterpret_cast<char*>(x_raw.data()), x_raw.size() * sizeof(int16_t));
    std::vector<uint8_t> rht_signs(rht_sign_len);
    if (rht_sign_len > 0) in.read(reinterpret_cast<char*>(rht_signs.data()), rht_sign_len);

    // Per-channel 512 KiB URAM HDM layout
    const uint64_t LOCAL_NIBS   = 0x00000;
    const uint64_t LOCAL_TWISTS = 0x40000;
    const uint64_t LOCAL_ACT    = 0x60000;
    const uint64_t LOCAL_RHT    = 0x68000;
    const uint64_t LOCAL_OUT    = 0x70000;

    std::vector<uint32_t> ch_rows(num_ch);
    std::vector<std::vector<int64_t>> exp_ch(num_ch);

    for (uint32_t c = 0; c < num_ch; ++c) {
        ch_rows[c] = read_le<uint32_t>(in);
        uint32_t nib_bytes = read_le<uint32_t>(in);
        uint32_t tw_words  = read_le<uint32_t>(in);
        std::vector<uint8_t> nibs(nib_bytes);
        std::vector<uint32_t> twists(tw_words);
        exp_ch[c].resize(ch_rows[c]);
        in.read(reinterpret_cast<char*>(nibs.data()), nib_bytes);
        in.read(reinterpret_cast<char*>(twists.data()), tw_words * sizeof(uint32_t));
        in.read(reinterpret_cast<char*>(exp_ch[c].data()), ch_rows[c] * sizeof(int64_t));

        uint64_t ch_base = uint64_t(c) * F2_CH_STRIDE;
        drv.pcis_dma_write(ch_base + LOCAL_NIBS, nibs.data(), nibs.size());
        drv.pcis_dma_write(ch_base + LOCAL_TWISTS, reinterpret_cast<const uint8_t*>(twists.data()),
                           twists.size() * sizeof(uint32_t));
    }

    if (rht_en && !rht_signs.empty()) {
        drv.pcis_dma_write(F2_BCAST_APERTURE + LOCAL_RHT, rht_signs.data(), rht_signs.size());
    }

    for (uint32_t c = 0; c < num_ch; ++c) {
        uint32_t b = c * 0x200U;
        drv.ocl_write(b + CSR_CFG_ROWS,       ch_rows[c]);
        drv.ocl_write(b + CSR_CFG_CHUNKS,     chunks);
        drv.ocl_write(b + CSR_CFG_K_BITS,     k_bits);
        drv.ocl_write(b + CSR_ADDR_NIBS_LO,   uint32_t(LOCAL_NIBS));
        drv.ocl_write(b + CSR_ADDR_NIBS_HI,   0);
        drv.ocl_write(b + CSR_ADDR_TWISTS_LO, uint32_t(LOCAL_TWISTS));
        drv.ocl_write(b + CSR_ADDR_TWISTS_HI, 0);
        drv.ocl_write(b + CSR_ADDR_ACT_LO,    uint32_t(LOCAL_ACT));
        drv.ocl_write(b + CSR_ADDR_ACT_HI,    0);
        drv.ocl_write(b + CSR_ADDR_OUT_LO,    uint32_t(LOCAL_OUT));
        drv.ocl_write(b + CSR_ADDR_OUT_HI,    0);
        drv.ocl_write(b + CSR_ADDR_RHT_LO,    uint32_t(LOCAL_RHT));
        drv.ocl_write(b + CSR_ADDR_RHT_HI,    0);
        drv.ocl_write(b + CSR_CFG_FLAGS,      rht_en ? 1U : 0U);
    }

    drv.ocl_write(MC_CSR_BCAST_MASK, (1U << num_ch) - 1U);
    drv.ocl_write(MC_CSR_GLOBAL_CTRL, 0x06U); // CLR_DONE + CLR_PERF

    // Single XDMA broadcast write delivers activations to all 4 channels!
    drv.pcis_dma_write(F2_BCAST_APERTURE + LOCAL_ACT,
                       reinterpret_cast<const uint8_t*>(x_raw.data()),
                       x_raw.size() * sizeof(int16_t));

    // Broadcast START + enable IRQ
    drv.ocl_write(MC_CSR_GLOBAL_CTRL, 0x09U);

    uint32_t polls = 0;
    while (true) {
        uint32_t st = drv.ocl_read(MC_CSR_GLOBAL_STATUS);
        if (st & (1U << 18)) { std::cerr << "ERROR: config error\n"; return false; }
        if ((st & (1U << 16)) && !(st & (1U << 17))) break;
        if (++polls > 200000) { std::cerr << "ERROR: timeout\n"; return false; }
    }
    // Verify MSI-X AppPF IRQ 0 asserted and acknowledge it
    if ((drv.dut->cl_sh_apppf_irq_req & 1U) == 0) {
        std::cerr << "ERROR: cl_sh_apppf_irq_req[0] did not assert\n";
        return false;
    }
    drv.dut->sh_cl_apppf_irq_ack = 1;
    drv.tick();
    drv.dut->sh_cl_apppf_irq_ack = 0;
    drv.tick();

    uint32_t cyc = drv.ocl_read(MC_CSR_PERF_CYCLES);
    uint32_t hdm_rd = drv.ocl_read(MC_CSR_PERF_HDM_RD);
    uint32_t hdm_wr = drv.ocl_read(MC_CSR_PERF_HDM_WR);

    int errors = 0;
    for (uint32_t c = 0; c < num_ch; ++c) {
        uint32_t padded = ((ch_rows[c] + 31) / 32) * 32;
        std::vector<int64_t> got(padded);
        drv.pcis_dma_read(uint64_t(c) * F2_CH_STRIDE + LOCAL_OUT,
                          reinterpret_cast<uint8_t*>(got.data()),
                          padded * sizeof(int64_t));
        for (uint32_t r = 0; r < ch_rows[c]; ++r) {
            if (got[r] != exp_ch[c][r]) {
                if (errors < 5) {
                    std::cerr << "  MISMATCH ch=" << c << " row=" << r
                              << " got=" << got[r] << " exp=" << exp_ch[c][r] << "\n";
                }
                ++errors;
            }
        }
    }

    uint32_t cxl_rd = drv.ocl_read(MC_CSR_PERF_CXL_RD);
    uint32_t cxl_wr = drv.ocl_read(MC_CSR_PERF_CXL_WR);
    double gws = (double(rows) * double(cols) * 0.25) / double(cyc);
    double amp = double(hdm_rd + hdm_wr) / double(std::max(1U, cxl_rd + cxl_wr));

    std::cout << "  [F2-SHELL " << (errors == 0 ? "PASS" : "FAIL") << "] "
              << std::left << std::setw(26) << label
              << " cyc=" << std::setw(6) << cyc
              << " @250MHz=" << std::fixed << std::setprecision(2) << gws << " GW/s"
              << " amp=" << std::setprecision(1) << amp << "x"
              << " errs=" << errors << "\n";
    return errors == 0;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vcl_twindragon;
    F2ShellDriver drv{dut};
    drv.reset();

    uint32_t id0 = dut->cl_sh_id0;
    uint32_t id1 = dut->cl_sh_id1;
    uint32_t mc_id = drv.ocl_read(MC_CSR_DEVICE_ID);
    uint32_t dvsec = drv.ocl_read(CSR_DVSEC_HDR1);
    std::cout << "====================================================================\n";
    std::cout << " AWS F2 `cl_twindragon` Verilator Shell Co-Simulation (OCL + PCIS)\n";
    std::cout << "====================================================================\n";
    std::cout << "  CL_SH_ID0=0x" << std::hex << id0 << " CL_SH_ID1=0x" << id1
              << " MC_ID=0x" << mc_id << " DVSEC=0x" << dvsec << std::dec << "\n";

    if (id0 != 0xF05D1D0FU || mc_id != 0xF31D3004U || (dvsec & 0xFFFFU) != 0x1E98U) {
        std::cerr << "ERROR: Unexpected ID/DVSEC readback\n";
        return 1;
    }

    std::string dir = (argc > 1) ? argv[1] : "build/vectors";
    bool ok = true;
    ok &= run_case(drv, dir + "/mc_h2_140x64.bin",     "H2 140x64 (tail rows)");
    ok &= run_case(drv, dir + "/mc_h3_180x108.bin",    "H3 180x108 (odd cols)");
    ok &= run_case(drv, dir + "/mc_h4_rht_256x256.bin","H4+RHT64 256x256");
    ok &= run_case(drv, dir + "/mc_h4_llm_512x512.bin","H4 512x512");
    ok &= run_case(drv, dir + "/mc_h4_rht_512x512.bin","H4+RHT64 512x512");

    delete dut;
    std::cout << "====================================================================\n";
    std::cout << (ok ? "ALL AWS F2 `cl_twindragon` SHELL CO-SIM SUITES PASSED (0 ERRORS)!\n"
                     : "FAILED!\n");
    return ok ? 0 : 1;
}

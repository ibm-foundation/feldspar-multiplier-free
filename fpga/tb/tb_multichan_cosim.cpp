// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Verilator + Rust End-to-End Hardware Co-Simulation Harness
//
// Drives the REAL compiled 4-channel SystemVerilog RTL (`twindragon_cxl_multichan_top`,
// 128 parallel zero-DSP H-Twist PEs + 4 on-chip RHT-64 units + CXL 3.0 DVSEC +
// CXL.mem broadcast crossbar) with golden `HTwistBlockedMatrix` vectors generated
// directly by `crates/twindragon-core` + `crates/twindragon-kernels`.
// =============================================================================
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#include "Vtwindragon_cxl_multichan_top.h"
#include "verilated.h"
#include "verilated_vcd_c.h"

static constexpr uint64_t CH_STRIDE      = 1ULL << 18; // 256 KiB / channel
static constexpr uint64_t BCAST_APERTURE = 1ULL << 39; // Bit 39 = CXL.mem broadcast write

// Per-channel CSR offsets
static constexpr uint16_t CSR_DEVICE_ID      = 0x000;
static constexpr uint16_t CSR_CXL_CAP_HDR    = 0x004;
static constexpr uint16_t CSR_CFG_ROWS       = 0x014;
static constexpr uint16_t CSR_CFG_CHUNKS     = 0x018;
static constexpr uint16_t CSR_CFG_K_BITS     = 0x01C;
static constexpr uint16_t CSR_ADDR_NIBS_LO   = 0x020;
static constexpr uint16_t CSR_ADDR_NIBS_HI   = 0x024;
static constexpr uint16_t CSR_ADDR_TWISTS_LO = 0x028;
static constexpr uint16_t CSR_ADDR_TWISTS_HI = 0x02C;
static constexpr uint16_t CSR_ADDR_ACT_LO    = 0x030;
static constexpr uint16_t CSR_ADDR_ACT_HI    = 0x034;
static constexpr uint16_t CSR_ADDR_OUT_LO    = 0x038;
static constexpr uint16_t CSR_ADDR_OUT_HI    = 0x03C;
static constexpr uint16_t CSR_CFG_FLAGS      = 0x058;
static constexpr uint16_t CSR_ADDR_RHT_LO    = 0x05C;
static constexpr uint16_t CSR_ADDR_RHT_HI    = 0x060;
static constexpr uint16_t CSR_DVSEC_HDR1     = 0x100;

// Multi-channel global CSRs
static constexpr uint16_t MC_CSR_DEVICE_ID     = 0x800;
static constexpr uint16_t MC_CSR_INFO          = 0x804;
static constexpr uint16_t MC_CSR_GLOBAL_CTRL   = 0x808;
static constexpr uint16_t MC_CSR_GLOBAL_STATUS = 0x80C;
static constexpr uint16_t MC_CSR_BCAST_MASK    = 0x810;
static constexpr uint16_t MC_CSR_PERF_CYCLES   = 0x814;
static constexpr uint16_t MC_CSR_PERF_HDM_RD   = 0x818;
static constexpr uint16_t MC_CSR_PERF_HDM_WR   = 0x81C;
static constexpr uint16_t MC_CSR_PERF_CXL_RD   = 0x820;
static constexpr uint16_t MC_CSR_PERF_CXL_WR   = 0x824;

struct CxlHostDriver {
    Vtwindragon_cxl_multichan_top* dut;
    VerilatedVcdC* tfp;
    uint64_t sim_time = 0;
    uint16_t next_tag = 0x0100;
    bool trace_active = false;

    void tick() {
        dut->clk = 0;
        dut->eval();
        if (tfp && trace_active) tfp->dump(sim_time);
        sim_time += 2;
        dut->clk = 1;
        dut->eval();
        if (tfp && trace_active) tfp->dump(sim_time);
        sim_time += 2;
    }

    void reset() {
        dut->rst_n = 0;
        dut->cxl_io_awaddr = 0;
        dut->cxl_io_awvalid = 0;
        dut->cxl_io_wdata = 0;
        dut->cxl_io_wstrb = 0;
        dut->cxl_io_wvalid = 0;
        dut->cxl_io_bready = 0;
        dut->cxl_io_araddr = 0;
        dut->cxl_io_arvalid = 0;
        dut->cxl_io_rready = 0;
        dut->cxl_mem_req_valid = 0;
        dut->cxl_mem_req_opcode = 0;
        dut->cxl_mem_req_addr = 0;
        dut->cxl_mem_req_tag = 0;
        dut->cxl_mem_req_meta = 0;
        dut->cxl_mem_req_wstrb = 0;
        dut->cxl_mem_rsp_ready = 0;
        std::memset(dut->cxl_mem_req_wdata.m_storage, 0, 64);
        for (int i = 0; i < 6; ++i) tick();
        dut->rst_n = 1;
        for (int i = 0; i < 2; ++i) tick();
    }

    void io_write(uint16_t addr, uint32_t data) {
        dut->cxl_io_awaddr = addr;
        dut->cxl_io_awvalid = 1;
        dut->cxl_io_wdata = data;
        dut->cxl_io_wstrb = 0xF;
        dut->cxl_io_wvalid = 1;
        dut->cxl_io_bready = 1;

        bool aw_done = false, w_done = false;
        while (!aw_done || !w_done) {
            dut->eval();
            bool aw_ok = !aw_done && dut->cxl_io_awready;
            bool w_ok  = !w_done  && dut->cxl_io_wready;
            tick();
            if (aw_ok) { aw_done = true; dut->cxl_io_awvalid = 0; }
            if (w_ok)  { w_done  = true; dut->cxl_io_wvalid  = 0; }
        }
        while (!dut->cxl_io_bvalid) tick();
        if (dut->cxl_io_bresp != 0) {
            std::cerr << "FATAL: CXL.io BRESP=" << int(dut->cxl_io_bresp) << "\n";
            std::exit(1);
        }
        tick();
        dut->cxl_io_bready = 0;
    }

    uint32_t io_read(uint16_t addr) {
        dut->cxl_io_araddr = addr;
        dut->cxl_io_arvalid = 1;
        dut->cxl_io_rready = 1;
        while (true) {
            dut->eval();
            bool ar_ok = dut->cxl_io_arready;
            tick();
            if (ar_ok) break;
        }
        dut->cxl_io_arvalid = 0;
        while (!dut->cxl_io_rvalid) tick();
        uint32_t val = dut->cxl_io_rdata;
        tick();
        dut->cxl_io_rready = 0;
        return val;
    }

    void mem_write_line(uint64_t addr, const uint8_t data[64]) {
        uint16_t tag = next_tag++;
        dut->cxl_mem_req_valid = 1;
        dut->cxl_mem_req_opcode = 1; // MemWr
        dut->cxl_mem_req_addr = addr;
        dut->cxl_mem_req_tag = tag;
        dut->cxl_mem_req_meta = 1; // ANY
        dut->cxl_mem_req_wstrb = ~0ULL;
        std::memcpy(dut->cxl_mem_req_wdata.m_storage, data, 64);
        dut->cxl_mem_rsp_ready = 1;

        while (true) {
            dut->eval();
            bool ok = dut->cxl_mem_req_ready;
            tick();
            if (ok) break;
        }
        dut->cxl_mem_req_valid = 0;

        while (!dut->cxl_mem_rsp_valid) tick();
        if (dut->cxl_mem_rsp_opcode != 1 || dut->cxl_mem_rsp_poison || dut->cxl_mem_rsp_tag != tag) {
            std::cerr << "FATAL: MemWr bad rsp op=" << int(dut->cxl_mem_rsp_opcode)
                      << " poison=" << int(dut->cxl_mem_rsp_poison)
                      << " addr=0x" << std::hex << addr << std::dec << "\n";
            std::exit(1);
        }
        tick();
        dut->cxl_mem_rsp_ready = 0;
    }

    void mem_read_line(uint64_t addr, uint8_t out[64]) {
        uint16_t tag = next_tag++;
        dut->cxl_mem_req_valid = 1;
        dut->cxl_mem_req_opcode = 0; // MemRd
        dut->cxl_mem_req_addr = addr;
        dut->cxl_mem_req_tag = tag;
        dut->cxl_mem_req_meta = 1;
        dut->cxl_mem_req_wstrb = 0;
        dut->cxl_mem_rsp_ready = 1;

        while (true) {
            dut->eval();
            bool ok = dut->cxl_mem_req_ready;
            tick();
            if (ok) break;
        }
        dut->cxl_mem_req_valid = 0;

        while (!dut->cxl_mem_rsp_valid) tick();
        if (dut->cxl_mem_rsp_opcode != 0 || dut->cxl_mem_rsp_poison || dut->cxl_mem_rsp_tag != tag) {
            std::cerr << "FATAL: MemRd bad rsp op=" << int(dut->cxl_mem_rsp_opcode)
                      << " poison=" << int(dut->cxl_mem_rsp_poison)
                      << " addr=0x" << std::hex << addr << std::dec << "\n";
            std::exit(1);
        }
        std::memcpy(out, dut->cxl_mem_rsp_rdata.m_storage, 64);
        tick();
        dut->cxl_mem_rsp_ready = 0;
    }
};

template <typename T>
static T read_le(std::ifstream& in) {
    T val{};
    in.read(reinterpret_cast<char*>(&val), sizeof(T));
    if (!in) {
        std::cerr << "FATAL: Unexpected EOF reading vector file\n";
        std::exit(1);
    }
    return val;
}

static int run_vector_file(CxlHostDriver& host, const std::string& path, bool record_vcd) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::cerr << "FATAL: Cannot open " << path << "\n";
        return 1;
    }

    uint32_t num_ch       = read_le<uint32_t>(in);
    uint32_t total_rows   = read_le<uint32_t>(in);
    uint32_t chunks       = read_le<uint32_t>(in);
    uint32_t k_bits       = read_le<uint32_t>(in);
    uint32_t rht_en       = read_le<uint32_t>(in);
    uint32_t rht_sign_len = read_le<uint32_t>(in);

    std::vector<int16_t> x_raw(chunks * 4);
    in.read(reinterpret_cast<char*>(x_raw.data()), x_raw.size() * sizeof(int16_t));

    std::vector<uint8_t> rht_signs(rht_sign_len);
    if (rht_sign_len > 0) {
        in.read(reinterpret_cast<char*>(rht_signs.data()), rht_sign_len);
    }

    // Per-channel local HDM layout (256 KiB per channel)
    const uint64_t LOCAL_NIBS   = 0x00000;
    const uint64_t LOCAL_TWISTS = 0x20000;
    const uint64_t LOCAL_ACT    = 0x30000;
    const uint64_t LOCAL_RHT    = 0x34000;
    const uint64_t LOCAL_OUT    = 0x38000;

    std::vector<uint32_t> ch_rows(num_ch);
    std::vector<std::vector<int64_t>> exp_ch(num_ch);

    // 1. Load resident weights into each channel's local HDM via unicast CXL.mem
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

        uint64_t ch_base = uint64_t(c) * CH_STRIDE;

        for (size_t off = 0; off < nibs.size(); off += 64) {
            uint8_t line[64] = {0};
            size_t n = std::min<size_t>(64, nibs.size() - off);
            std::memcpy(line, nibs.data() + off, n);
            host.mem_write_line(ch_base + LOCAL_NIBS + off, line);
        }

        const uint8_t* tw_ptr = reinterpret_cast<const uint8_t*>(twists.data());
        size_t tw_bytes = twists.size() * sizeof(uint32_t);
        for (size_t off = 0; off < tw_bytes; off += 64) {
            uint8_t line[64] = {0};
            size_t n = std::min<size_t>(64, tw_bytes - off);
            std::memcpy(line, tw_ptr + off, n);
            host.mem_write_line(ch_base + LOCAL_TWISTS + off, line);
        }

        // Plant guard canaries past ch_rows[c]
        uint32_t padded = ((ch_rows[c] + 31) / 32) * 32;
        uint8_t canary_line[64];
        for (int i = 0; i < 8; ++i) {
            uint64_t can = 0xCAFEBABEDEADF00DULL;
            std::memcpy(canary_line + i * 8, &can, 8);
        }
        for (uint32_t off = 0; off < padded * 8; off += 64) {
            host.mem_write_line(ch_base + LOCAL_OUT + off, canary_line);
        }
    }

    // Load RHT sign masks once (broadcast to all 4 channels!)
    if (rht_en && !rht_signs.empty()) {
        for (size_t off = 0; off < rht_signs.size(); off += 64) {
            uint8_t line[64] = {0};
            size_t n = std::min<size_t>(64, rht_signs.size() - off);
            std::memcpy(line, rht_signs.data() + off, n);
            host.mem_write_line(BCAST_APERTURE + LOCAL_RHT + off, line);
        }
    }

    // Configure per-channel NMC descriptors via CXL.io
    for (uint32_t c = 0; c < num_ch; ++c) {
        uint16_t base = uint16_t(c * 0x200);
        host.io_write(base + CSR_CFG_ROWS,       ch_rows[c]);
        host.io_write(base + CSR_CFG_CHUNKS,     chunks);
        host.io_write(base + CSR_CFG_K_BITS,     k_bits);
        host.io_write(base + CSR_ADDR_NIBS_LO,   uint32_t(LOCAL_NIBS));
        host.io_write(base + CSR_ADDR_NIBS_HI,   0);
        host.io_write(base + CSR_ADDR_TWISTS_LO, uint32_t(LOCAL_TWISTS));
        host.io_write(base + CSR_ADDR_TWISTS_HI, 0);
        host.io_write(base + CSR_ADDR_ACT_LO,    uint32_t(LOCAL_ACT));
        host.io_write(base + CSR_ADDR_ACT_HI,    0);
        host.io_write(base + CSR_ADDR_OUT_LO,    uint32_t(LOCAL_OUT));
        host.io_write(base + CSR_ADDR_OUT_HI,    0);
        host.io_write(base + CSR_CFG_FLAGS,      rht_en ? 1u : 0u);
        host.io_write(base + CSR_ADDR_RHT_LO,    uint32_t(LOCAL_RHT));
        host.io_write(base + CSR_ADDR_RHT_HI,    0);
    }

    // Clear perf counters right before per-token inference phase
    host.io_write(MC_CSR_GLOBAL_CTRL, 0x00000006); // BCAST_CLR_PERF | BCAST_CLR_DONE

    // Record waveform on the selected showcase case
    host.trace_active = record_vcd;

    // 2. Per-token activation upload: SINGLE CXL.mem BROADCAST to all 4 channels!
    const uint8_t* x_ptr = reinterpret_cast<const uint8_t*>(x_raw.data());
    size_t x_bytes = x_raw.size() * sizeof(int16_t);
    for (size_t off = 0; off < x_bytes; off += 64) {
        uint8_t line[64] = {0};
        size_t n = std::min<size_t>(64, x_bytes - off);
        std::memcpy(line, x_ptr + off, n);
        host.mem_write_line(BCAST_APERTURE + LOCAL_ACT + off, line);
    }

    // 3. Fire ALL 4 channels simultaneously via Global Broadcast Doorbell!
    host.io_write(MC_CSR_GLOBAL_CTRL, 0x00000009); // IRQ_EN | BCAST_START

    // Poll global status until ALL_DONE (bit 16)
    uint32_t gst = 0;
    do {
        gst = host.io_read(MC_CSR_GLOBAL_STATUS);
    } while ((gst & (1u << 16)) == 0);

    if (!host.dut->irq_out) {
        std::cerr << "FAIL: Expected global irq_out asserted on ALL_DONE\n";
        return 1;
    }
    if (gst & (1u << 18)) {
        std::cerr << "FAIL: Unexpected ANY_ERR set in MC_CSR_GLOBAL_STATUS\n";
        return 1;
    }

    // 4. Read exact int64 results back across all 4 channels via CXL.mem
    int mismatches = 0;
    for (uint32_t c = 0; c < num_ch; ++c) {
        uint64_t ch_base = uint64_t(c) * CH_STRIDE;
        uint32_t padded = ((ch_rows[c] + 31) / 32) * 32;
        for (uint32_t r = 0; r < padded; r += 8) {
            uint8_t line[64];
            host.mem_read_line(ch_base + LOCAL_OUT + r * 8, line);
            for (uint32_t i = 0; i < 8; ++i) {
                uint32_t row = r + i;
                int64_t got = 0;
                std::memcpy(&got, line + i * 8, 8);
                if (row < ch_rows[c]) {
                    if (got != exp_ch[c][row]) {
                        if (mismatches < 8) {
                            std::cerr << "FAIL [" << path << "] ch=" << c << " row=" << row
                                      << " exp=" << exp_ch[c][row] << " got=" << got << "\n";
                        }
                        mismatches++;
                    }
                } else {
                    if (uint64_t(got) != 0xCAFEBABEDEADF00DULL) {
                        std::cerr << "FAIL [" << path << "] Canary clobbered ch=" << c << " row=" << row << "\n";
                        mismatches++;
                    }
                }
            }
        }
    }

    host.trace_active = false;

    uint32_t cycles = host.io_read(MC_CSR_PERF_CYCLES);
    uint32_t hdm_rd = host.io_read(MC_CSR_PERF_HDM_RD);
    uint32_t cxl_rd = host.io_read(MC_CSR_PERF_CXL_RD);
    uint32_t cxl_wr = host.io_read(MC_CSR_PERF_CXL_WR);

    double us_250mhz  = double(cycles) / 250.0;
    double gweights_s = (double(total_rows) * double(chunks * 4)) / (us_250mhz * 1000.0);
    double hdm_gb_s   = (double(hdm_rd) * 64.0) / (us_250mhz * 1000.0);
    double amp_ratio  = double(hdm_rd) / double(cxl_rd + cxl_wr);

    std::cout << (mismatches == 0 ? "PASS" : "FAIL")
              << " [H" << k_bits << "-Twist" << (rht_en ? "+RHT64" : "      ")
              << " | " << std::setw(3) << total_rows << "x" << std::setw(3) << (chunks * 4)
              << " | 4ch/128PE]: " << mismatches << " err"
              << " | cyc=" << std::setw(4) << cycles
              << " (" << std::fixed << std::setprecision(2) << std::setw(5) << us_250mhz << " us @250MHz)"
              << " | " << std::setw(5) << gweights_s << " GW/s"
              << " | HDM=" << std::setw(4) << hdm_rd << "L (" << std::setw(4) << hdm_gb_s << " GB/s)"
              << " | CXL=" << std::setw(3) << (cxl_rd + cxl_wr) << "L (rd=" << cxl_rd << ",wr=" << cxl_wr << ")"
              << " | amp=" << std::setprecision(2) << amp_ratio << "x\n";

    return mismatches == 0 ? 0 : 1;
}

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Verilated::traceEverOn(true);

    auto* dut = new Vtwindragon_cxl_multichan_top;
    auto* tfp = new VerilatedVcdC;
    dut->trace(tfp, 99);
    tfp->open("build/twindragon_cxl_multichan.vcd");

    CxlHostDriver host{dut, tfp};
    host.reset();

    std::cout << "=====================================================================================================\n";
    std::cout << " Twindragon v0.2 4-Channel (128-PE, 0-DSP) CXL 3.0 NMC — Live Verilator + Rust Crate Co-Simulation\n";
    std::cout << "=====================================================================================================\n";

    // Verify Global & DVSEC Discovery over CXL.io
    uint32_t mc_id   = host.io_read(MC_CSR_DEVICE_ID);
    uint32_t mc_info = host.io_read(MC_CSR_INFO);
    uint32_t ch0_id  = host.io_read(0x000 + CSR_DEVICE_ID);
    uint32_t dvsec1  = host.io_read(0x000 + CSR_DVSEC_HDR1);
    if (mc_id != 0xF31D3004u || mc_info != 0x00040020u || ch0_id != 0xF31D0202u || (dvsec1 & 0xFFFFu) != 0x1E98u) {
        std::cerr << "FAIL: Discovery mismatch! mc_id=0x" << std::hex << mc_id
                  << " mc_info=0x" << mc_info << " ch0_id=0x" << ch0_id
                  << " dvsec1=0x" << dvsec1 << std::dec << "\n";
        return 1;
    }
    std::cout << "PASS [CXL 3.0 Discovery]: MC_ID=0x" << std::hex << mc_id
              << " | 4ch x 32PE = 128 PEs | CH0_ID=0x" << ch0_id
              << " | CXL DVSEC Vendor=0x" << (dvsec1 & 0xFFFFu) << std::dec << "\n";

    int fail = 0;
    fail |= run_vector_file(host, "build/vectors/mc_h2_140x64.bin",     false);
    fail |= run_vector_file(host, "build/vectors/mc_h3_180x108.bin",    false);
    fail |= run_vector_file(host, "build/vectors/mc_h4_rht_256x256.bin", true);  // Capture VCD!
    fail |= run_vector_file(host, "build/vectors/mc_h4_llm_512x512.bin", false);
    fail |= run_vector_file(host, "build/vectors/mc_h4_rht_512x512.bin", false);

    std::cout << "=====================================================================================================\n";
    if (fail == 0) {
        std::cout << " ALL 5 VERILATOR + RUST CO-SIMULATION WORKLOADS PASSED (0 errors, 100% BIT-EXACT int64)!\n";
        std::cout << " Waveform saved to: fpga/build/twindragon_cxl_multichan.vcd\n";
    } else {
        std::cout << " FAILED!\n";
    }
    std::cout << "=====================================================================================================\n";

    tfp->close();
    delete tfp;
    delete dut;
    return fail;
}

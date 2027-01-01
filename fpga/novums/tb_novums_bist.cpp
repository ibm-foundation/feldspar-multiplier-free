// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Verilator Testbench for `twindragon_novums_bist_top`:
// Decodes the physical 115200-baud UART TX pin bit-by-bit and verifies PASS.
// =============================================================================
#include <cstdint>
#include <iostream>
#include <string>
#include "Vtwindragon_novums_bist_top.h"
#include "verilated.h"

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    auto* dut = new Vtwindragon_novums_bist_top;
    dut->clk = 0;
    dut->rst_n = 0;

    auto tick = [&]() {
        dut->clk = 0; dut->eval();
        dut->clk = 1; dut->eval();
    };

    for (int i = 0; i < 8; ++i) tick();
    dut->rst_n = 1;

    // Using fast simulation baud override: CLKS_PER_BIT = 4 (passed via -GBAUD_RATE=25000000)
    const int cpb = 4;
    std::string rx_buf;
    int rx_state = 0; // 0=idle, 1=start, 2=data, 3=stop
    int rx_cnt = 0;
    int rx_bit = 0;
    uint8_t rx_byte = 0;

    for (uint64_t cyc = 0; cyc < 400000; ++cyc) {
        tick();
        int pin = dut->uart_tx_pin;
        if (rx_state == 0) {
            if (pin == 0) { rx_state = 1; rx_cnt = 0; }
        } else if (rx_state == 1) {
            if (++rx_cnt == cpb / 2) { rx_state = 2; rx_cnt = 0; rx_bit = 0; rx_byte = 0; }
        } else if (rx_state == 2) {
            if (++rx_cnt == cpb) {
                rx_cnt = 0;
                rx_byte |= uint8_t(pin << rx_bit);
                if (++rx_bit == 8) rx_state = 3;
            }
        } else if (rx_state == 3) {
            if (++rx_cnt == cpb) {
                rx_state = 0;
                rx_buf.push_back(char(rx_byte));
                if (rx_byte == '\n') break;
            }
        }
    }

    std::cout << "=== Decoded Physical UART TX Output ===\n" << rx_buf;
    std::cout << "LEDs: done=" << ((dut->led >> 1) & 1)
              << " PASS=" << ((dut->led >> 2) & 1)
              << " FAIL=" << ((dut->led >> 3) & 1) << "\n";

    bool ok = (rx_buf.find("ERR=0000") != std::string::npos) &&
              (rx_buf.find("PASS") != std::string::npos) &&
              (((dut->led >> 2) & 1) == 1) &&
              (((dut->led >> 3) & 1) == 0);
    delete dut;
    return ok ? 0 : 1;
}

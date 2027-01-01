// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Verilator Bit-Exact Parity Testbench:
//   Default `twindragon_t16_builder` + `twindragon_htwist_pe`
//   vs Xilinx `RAM32X1D` LUTRAM (`USE_LUTRAM_T16=1`)
//   vs Behavioral distributed-RAM (`USE_LUTRAM_T16=0`)
//
// Verifies BOTH ACT_W=16 (T16_W=19, 76x RAM32X1D) and ACT_W=8 (T16_W=11, 44x RAM32X1D):
//   - Simultaneous ping-pong streaming: loads next activation chunk into
//     `wr_bank = ~rd_bank` while continuously computing 16+ K=2/3/4 dot products
//     per bank on `rd_bank` with zero stalls!
//   - Extreme corner activations (-2^(ACT_W-1), +2^(ACT_W-1)-1, 0, alternating signs)
//   - 200 activation banks x 64 random weight vectors = 12,800 dot products/width
// =============================================================================
#include <cstdint>
#include <cstdio>
#include <cstdlib>

#include "Vtb_t16_lutram_parity_top.h"

static uint64_t rng_state = 0xD1B54A32D192ED03ULL;
static inline uint64_t xorshift64() {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static inline uint32_t mask_act(int32_t v) {
#if ACT_W == 8
    return static_cast<uint32_t>(v) & 0xFFu;
#else
    return static_cast<uint32_t>(v) & 0xFFFFu;
#endif
}

static inline int32_t rand_act() {
#if ACT_W == 8
    return static_cast<int32_t>(static_cast<int8_t>(xorshift64() & 0xFF));
#else
    return static_cast<int32_t>(static_cast<int16_t>(xorshift64() & 0xFFFF));
#endif
}

static void tick(Vtb_t16_lutram_parity_top* dut) {
    dut->clk = 0;
    dut->eval();
    dut->clk = 1;
    dut->eval();
}

int main() {
    auto* dut = new Vtb_t16_lutram_parity_top;
    dut->rst_n = 0;
    dut->act_a = dut->act_b = dut->act_c = dut->act_d = 0;
    dut->load_start = 0;
    dut->load_bank = 0;
    dut->load_a = dut->load_b = dut->load_c = dut->load_d = 0;
    dut->rd_bank = 0;
    dut->acc_clr = 0;
    dut->acc_en = 0;
    dut->k_bits = 4;
    dut->twist = 0;
    dut->nib0 = dut->nib1 = dut->nib2 = dut->nib3 = 0;

    for (int i = 0; i < 4; ++i) tick(dut);
    dut->rst_n = 1;
    dut->acc_clr = 1;
    tick(dut);
    dut->acc_clr = 0;
    tick(dut);

    const int32_t MIN_A = -(1 << (ACT_W - 1));
    const int32_t MAX_A =  (1 << (ACT_W - 1)) - 1;
    const int32_t corners[][4] = {
        {0, 0, 0, 0},
        {MAX_A, MAX_A, MAX_A, MAX_A},
        {MIN_A, MIN_A, MIN_A, MIN_A},
        {MAX_A, MIN_A, MAX_A, MIN_A},
        {MIN_A, MAX_A, 0, -1},
        {1, -1, 2, -2},
    };
    const int NUM_CORNERS = sizeof(corners) / sizeof(corners[0]);
    const int NUM_BANKS   = 200;
    const int VECS_PER_BANK = 64; // > 16 cycles -> exercises simultaneous ping-pong load + read

    auto get_act = [&](int b, int32_t out[4]) {
        if (b < NUM_CORNERS) {
            for (int i = 0; i < 4; ++i) out[i] = corners[b][i];
        } else {
            for (int i = 0; i < 4; ++i) out[i] = rand_act();
        }
    };

    // Pre-load Bank 0 before starting continuous ping-pong compute
    int32_t cur_x[4];
    get_act(0, cur_x);
    dut->load_bank = 0;
    dut->load_a = mask_act(cur_x[0]);
    dut->load_b = mask_act(cur_x[1]);
    dut->load_c = mask_act(cur_x[2]);
    dut->load_d = mask_act(cur_x[3]);
    dut->load_start = 1;
    tick(dut);
    dut->load_start = 0;
    while (!dut->load_done) tick(dut);

    int errors = 0;
    int total_vecs = 0;

    for (int bank_iter = 0; bank_iter < NUM_BANKS; ++bank_iter) {
        uint8_t active_bank = static_cast<uint8_t>(bank_iter & 1);
        uint8_t next_bank   = static_cast<uint8_t>(active_bank ^ 1);

        // Set default fabric builder to current active bank activations
        dut->rd_bank = active_bank;
        dut->act_a = mask_act(cur_x[0]);
        dut->act_b = mask_act(cur_x[1]);
        dut->act_c = mask_act(cur_x[2]);
        dut->act_d = mask_act(cur_x[3]);

        // Simultaneously start loading next bank while computing on active bank!
        int32_t next_x[4] = {0, 0, 0, 0};
        bool has_next = (bank_iter + 1 < NUM_BANKS);
        if (has_next) {
            get_act(bank_iter + 1, next_x);
            dut->load_bank = next_bank;
            dut->load_a = mask_act(next_x[0]);
            dut->load_b = mask_act(next_x[1]);
            dut->load_c = mask_act(next_x[2]);
            dut->load_d = mask_act(next_x[3]);
        }

        // Sweep K in {2, 3, 4} and all twists/nibbles on active_bank while loading next_bank
        for (int v = 0; v < VECS_PER_BANK; ++v) {
            dut->load_start = (has_next && v == 0) ? 1 : 0;
            uint64_t r = xorshift64();
            uint8_t kb = static_cast<uint8_t>(2 + ((bank_iter + v) % 3)); // 2, 3, 4
            dut->k_bits = kb;
            dut->twist  = static_cast<uint8_t>(r & 1);
            dut->nib0   = static_cast<uint8_t>((r >> 4) & 0xF);
            dut->nib1   = static_cast<uint8_t>((r >> 8) & 0xF);
            dut->nib2   = static_cast<uint8_t>((r >> 12) & 0xF);
            dut->nib3   = static_cast<uint8_t>((r >> 16) & 0xF);
            dut->acc_en = 1;
            tick(dut);
            total_vecs++;

            int64_t a_fab = static_cast<int64_t>(dut->acc_fabric);
            int64_t a_lut = static_cast<int64_t>(dut->acc_lutram);
            int64_t a_beh = static_cast<int64_t>(dut->acc_behav);
            if (a_fab != a_lut || a_fab != a_beh) {
                if (errors < 10) {
                    std::printf("MISMATCH ACT_W=%d bank=%d vec=%d: fabric=%lld ram32x1d=%lld behav=%lld\n",
                                ACT_W, bank_iter, v,
                                (long long)a_fab, (long long)a_lut, (long long)a_beh);
                }
                errors++;
            }
        }
        dut->load_start = 0;
        dut->acc_en = 0;

        // Drain 2-stage PE accumulator and verify exact end-of-bank parity
        for (int d = 0; d < 2; ++d) tick(dut);
        if (dut->acc_fabric != dut->acc_lutram || dut->acc_fabric != dut->acc_behav) {
            std::printf("DRAIN MISMATCH ACT_W=%d bank=%d: fabric=%lld ram32x1d=%lld behav=%lld\n",
                        ACT_W, bank_iter,
                        (long long)(int64_t)dut->acc_fabric,
                        (long long)(int64_t)dut->acc_lutram,
                        (long long)(int64_t)dut->acc_behav);
            errors++;
        }

        // Periodically clear accumulators to test acc_clr parity too
        if ((bank_iter % 25) == 24) {
            dut->acc_clr = 1;
            tick(dut);
            dut->acc_clr = 0;
        }

        if (has_next) {
            for (int i = 0; i < 4; ++i) cur_x[i] = next_x[i];
        }
    }

    std::printf("[T16 RAM32X1D Parity | ACT_W=%2d, T16_W=%2d, %2dx RAM32X1D] "
                "Verified %d banks x %d K={2,3,4} vectors (%d dot products, ping-pong overlap): %d mismatches\n",
                ACT_W, ACT_W + 3, 4 * (ACT_W + 3), NUM_BANKS, VECS_PER_BANK, total_vecs, errors);
    delete dut;
    return errors ? 1 : 0;
}

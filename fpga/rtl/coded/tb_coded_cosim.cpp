// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Bit-Exact Verilator Co-Simulation Testbench vs `feldspar-refresh` C Reference
//
// Directly links `feldspar-refresh/src/reference.c` and `emit.c` and verifies:
//   1. `twindragon_coded_4ch_core` (HAS_TAIL2=0, T=0 2.0 bpw): 128 lanes x 256 chunks
//   2. `twindragon_coded_4ch_core` (HAS_TAIL2=1, T=2 3.0 bpw): 128 lanes x 256 chunks
//   3. `twindragon_emit_nearest` (W=48): 25,000+ vectors (random, edge, tie, greedy loop)
// =============================================================================
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

extern "C" {
#include "feldspar.h"
}

#if defined(TEST_CODED_T0) || defined(TEST_CODED_T2)
#include "Vtwindragon_coded_4ch_core.h"
#elif defined(TEST_EMIT)
#include "Vtwindragon_emit_nearest.h"
#endif

static uint64_t rng_state = 0xCAFEBABE12345678ULL;
static inline uint64_t xorshift64() {
    uint64_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    rng_state = x;
    return x;
}

static inline void tu_to_canon(uint8_t t, uint8_t u, uint8_t &idx, uint8_t &sgn) {
    uint8_t iu;
    if (u < 8) {
        iu = u >> 1;
        sgn = u & 1;
    } else {
        uint8_t p = u - 8;
        if (p < 8) { iu = 4 + p; sgn = 0; }
        else       { iu = 4 + (p ^ 15); sgn = 1; }
    }
    idx = (uint8_t)(t * 12 + iu);
}

#if defined(TEST_CODED_T0) || defined(TEST_CODED_T2)
static void tick(Vtwindragon_coded_4ch_core *dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

int main() {
#ifdef TEST_CODED_T2
    const unsigned TAIL_LEN = 2;
    const char *TAG = "coded_t2_4ch (T=2, 3.0 bpw)";
#else
    const unsigned TAIL_LEN = 0;
    const char *TAG = "coded_t0_4ch (T=0, 2.0 bpw)";
#endif
    const int NUM_CH = 4;
    const int LANES_PER_CH = 32;
    const int TOT_LANES = NUM_CH * LANES_PER_CH;
    const int N_CHUNKS = 256;

    Vtwindragon_coded_4ch_core *dut = new Vtwindragon_coded_4ch_core();
    dut->rst_n = 0;
    dut->acc_clr = 0;
    dut->acc_en = 0;
    dut->wgt_wr_en = 0;
    dut->wgt_wr_lane = 0;
    dut->wgt_wr_data = 0;
    dut->act_in = 0;
    dut->rd_lane_sel = 0;
    for (int i = 0; i < 4; i++) tick(dut);
    dut->rst_n = 1;
    dut->acc_clr = 1;
    tick(dut);
    dut->acc_clr = 0;
    tick(dut);

    // Golden 64-bit accumulators for all 128 lanes
    std::vector<int64_t> golden(TOT_LANES, 0);

    for (int c = 0; c < N_CHUNKS; c++) {
        // 1) Generate random weights for all 128 lanes for this chunk & load them
        fld_symbol syms[TOT_LANES];
        for (int l = 0; l < TOT_LANES; l++) {
            std::memset(&syms[l], 0, sizeof(fld_symbol));
            syms[l].tail_len = (uint8_t)TAIL_LEN;
            uint64_t r = xorshift64();
            if ((r % 17) == 0) {
                syms[l].zero = 1;
            } else {
                syms[l].zero = 0;
                syms[l].twist = (uint8_t)((r >> 8) & 1);
                syms[l].unit = (uint8_t)((r >> 16) % 24);
                syms[l].octave = (uint8_t)((r >> 24) & 3);
                if (TAIL_LEN == 2) {
                    syms[l].digit[0] = (uint8_t)((r >> 32) & 3);
                    syms[l].digit[1] = (uint8_t)((r >> 34) & 3);
                }
            }

            uint16_t packed = 0;
            if (syms[l].zero) {
                packed = 24; // col >= 24 => ZERO
            } else {
                uint8_t col, sgn;
                tu_to_canon(syms[l].twist, syms[l].unit, col, sgn);
                packed = (uint16_t)((syms[l].octave << 6) | (sgn << 5) | col);
                if (TAIL_LEN == 2) {
                    uint16_t digs = (uint16_t)((syms[l].digit[1] << 2) | syms[l].digit[0]);
                    packed |= (uint16_t)(digs << 8);
                }
            }

            dut->acc_en = 0;
            dut->wgt_wr_en = 1;
            dut->wgt_wr_lane = l;
            dut->wgt_wr_data = packed;
            tick(dut);
        }
        dut->wgt_wr_en = 0;

        // 2) Generate 4 coded activations (1 per channel)
        fld_numeral acts[NUM_CH];
        uint64_t act_bus = 0;
        for (int ch = 0; ch < NUM_CH; ch++) {
            std::memset(&acts[ch], 0, sizeof(fld_numeral));
            uint64_t r = xorshift64();
            if ((r % 19) == 0) {
                acts[ch].zero = 1;
            } else {
                acts[ch].zero = 0;
                acts[ch].twist = (uint8_t)((r >> 8) & 1);
                acts[ch].unit = (uint8_t)((r >> 16) % 24);
                acts[ch].octave = (uint8_t)((r >> 24) & 15);
            }
            uint64_t a11 = 0;
            if (acts[ch].zero) {
                a11 = (1ULL << 10);
            } else {
                uint8_t row, sgn;
                tu_to_canon(acts[ch].twist, acts[ch].unit, row, sgn);
                a11 = ((uint64_t)acts[ch].octave << 6) | ((uint64_t)sgn << 5) | (uint64_t)row;
            }
            act_bus |= (a11 << (ch * 11));

            // Compute exact C reference ladder for this channel
            int32_t X[4], y[FLD_LEVELS][4];
            fld_numeral_vector(&acts[ch], X);
            fld_ladder(X, y);
            for (int lane = 0; lane < LANES_PER_CH; lane++) {
                int idx = ch * LANES_PER_CH + lane;
                golden[idx] += fld_symbol_dot2(&syms[idx], y);
            }
        }

        // 3) Fire 1 compute cycle
        dut->act_in = act_bus;
        dut->acc_en = 1;
        tick(dut);
        dut->acc_en = 0;
    }

    // Drain pipeline (3 cycles)
    for (int i = 0; i < 4; i++) tick(dut);

    // Read out and verify all 128 lanes bit-exact!
    int errs = 0;
    for (int l = 0; l < TOT_LANES; l++) {
        dut->rd_lane_sel = l;
        tick(dut);
        int64_t got = (int64_t)dut->rd_acc_out;
        if (got != golden[l]) {
            if (errs < 10) {
                std::printf("MISMATCH %s lane %d: got=%lld expected=%lld\n",
                            TAG, l, (long long)got, (long long)golden[l]);
            }
            errs++;
        }
    }

    std::printf("[%s] Verified %d lanes x %d chunks (%d 4-weight dot products): %d mismatches\n",
                TAG, TOT_LANES, N_CHUNKS, TOT_LANES * N_CHUNKS, errs);
    delete dut;
    return errs ? 1 : 0;
}
#endif

#ifdef TEST_EMIT
static void tick(Vtwindragon_emit_nearest *dut) {
    dut->clk = 0; dut->eval();
    dut->clk = 1; dut->eval();
}

static inline uint64_t mask48(int64_t v) {
    return (uint64_t)v & ((1ULL << 48) - 1ULL);
}

static inline int64_t sext48(uint64_t v) {
    v &= ((1ULL << 48) - 1ULL);
    if (v & (1ULL << 47)) v |= (~0ULL << 48);
    return (int64_t)v;
}

struct EmitCase {
    int64_t R[4];
};

int main() {
    Vtwindragon_emit_nearest *dut = new Vtwindragon_emit_nearest();
    dut->rst_n = 0;
    dut->in_valid = 0;
    dut->r0_in = 0; dut->r1_in = 0; dut->r2_in = 0; dut->r3_in = 0;
    for (int i = 0; i < 4; i++) tick(dut);
    dut->rst_n = 1;

    std::vector<EmitCase> cases;
    // 1. Exhaustive small grid [-3..+3]^4 (2,401 vectors: hits all ties, zero, small octaves)
    for (int a = -3; a <= 3; a++)
      for (int b = -3; b <= 3; b++)
        for (int c = -3; c <= 3; c++)
          for (int d = -3; d <= 3; d++)
            cases.push_back({{a, b, c, d}});

    // 2. Targeted threshold / tie cases around 6*2^e and 12*2^e
    for (int e = 0; e < 38; e++) {
        int64_t b = 1LL << e;
        cases.push_back({{3*b, 0, 0, 0}});
        cases.push_back({{-3*b, 0, 0, 0}});
        cases.push_back({{3*b + 1, 0, 0, 0}});
        cases.push_back({{3*b, 3*b, 0, 0}});
        cases.push_back({{b, b, b, b}});
        cases.push_back({{-b, b, -b, b}});
        cases.push_back({{2*b, b, b, 0}});
        cases.push_back({{6*b, 6*b, 6*b, 6*b}});
    }

    // 3. 20,000 random multi-scale vectors up to +-2^43 (beyond EMIT_LIMIT=2^42)
    for (int i = 0; i < 20000; i++) {
        int shift = (i % 43) + 1;
        EmitCase tc;
        for (int k = 0; k < 4; k++) {
            uint64_t r = xorshift64();
            int64_t v = (int64_t)(r & ((1ULL << shift) - 1ULL)) - (int64_t)(1ULL << (shift - 1));
            tc.R[k] = v;
        }
        cases.push_back(tc);
    }

    // 4. Multi-term greedy residual emission chains (4-step trajectories)
    for (int i = 0; i < 1000; i++) {
        int64_t R[4];
        for (int k = 0; k < 4; k++) {
            uint64_t r = xorshift64();
            R[k] = (int64_t)(r & ((1ULL << 40) - 1ULL)) - (1LL << 39);
        }
        for (int step = 0; step < 4; step++) {
            cases.push_back({{R[0], R[1], R[2], R[3]}});
            fld_numeral a; unsigned e = 0; int64_t atom[4] = {0,0,0,0};
            if (!fld_emit_nearest(R, &a, &e, atom)) break;
            for (int k = 0; k < 4; k++) R[k] -= atom[k];
        }
    }

    // Stream all cases back-to-back at 1 vector/cycle (verifies full pipelining!)
    int errs = 0;
    const size_t N = cases.size();
    const size_t LAT = 4; // 4-stage pipeline (ladder -> best_of_level -> octave/gain -> compare/sub)

    for (size_t cyc = 0; cyc < N + LAT - 1; cyc++) {
        if (cyc < N) {
            dut->in_valid = 1;
            dut->r0_in = mask48(cases[cyc].R[0]);
            dut->r1_in = mask48(cases[cyc].R[1]);
            dut->r2_in = mask48(cases[cyc].R[2]);
            dut->r3_in = mask48(cases[cyc].R[3]);
        } else {
            dut->in_valid = 0;
        }
        tick(dut);

        if (cyc >= LAT - 1) {
            size_t idx = cyc - (LAT - 1);
            if (!dut->out_valid) {
                std::printf("ERROR: out_valid=0 at idx=%zu\n", idx);
                errs++;
                continue;
            }
            fld_numeral ref_a;
            std::memset(&ref_a, 0, sizeof(ref_a));
            unsigned ref_e = 0;
            int64_t ref_atom[4] = {0, 0, 0, 0};
            int ref_found = fld_emit_nearest(cases[idx].R, &ref_a, &ref_e, ref_atom);

            int got_found = dut->found;
            int got_t = dut->twist;
            int got_u = dut->unit;
            unsigned got_e = dut->octave;
            int64_t got_atom[4] = {
                sext48(dut->atom0), sext48(dut->atom1),
                sext48(dut->atom2), sext48(dut->atom3)
            };
            int64_t got_rn[4] = {
                sext48(dut->r0_next), sext48(dut->r1_next),
                sext48(dut->r2_next), sext48(dut->r3_next)
            };

            bool ok = (got_found == ref_found);
            if (ref_found) {
                ok = ok && (got_t == ref_a.twist) && (got_u == ref_a.unit) && (got_e == ref_e);
            }
            for (int k = 0; k < 4; k++) {
                int64_t exp_a = ref_found ? ref_atom[k] : 0;
                int64_t exp_rn = cases[idx].R[k] - exp_a;
                if (got_atom[k] != exp_a || got_rn[k] != exp_rn) ok = false;
            }
            if (!ok) {
                if (errs < 10) {
                    std::printf("EMIT MISMATCH idx=%zu R=(%lld,%lld,%lld,%lld): "
                                "got=(f=%d,t=%d,u=%d,e=%u) ref=(f=%d,t=%u,u=%u,e=%u)\n",
                                idx,
                                (long long)cases[idx].R[0], (long long)cases[idx].R[1],
                                (long long)cases[idx].R[2], (long long)cases[idx].R[3],
                                got_found, got_t, got_u, got_e,
                                ref_found, ref_a.twist, ref_a.unit, ref_e);
                }
                errs++;
            }
        }
    }

    std::printf("[emit_nearest (W=48)] Verified %zu vectors at 1/cycle: %d mismatches\n", N, errs);
    delete dut;
    return errs ? 1 : 0;
}
#endif

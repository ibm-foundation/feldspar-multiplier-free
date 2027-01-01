// tb_qa_lane.cpp -- exact-match verification of qa_lane (and mac8_pe)
// against the Feldspar repo's own portable reference kernel.
// The case generator below is copied verbatim from qk_test.c (same seeds,
// same adversarial overlays), so the RTL is checked on the identical 36
// cases the software kernel is certified on. Golden model: qk_gemv_ref,
// linked from the repo unmodified.
#include "Vqa_lane.h"
#include "Vmac8_pe.h"
#include "verilated.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
extern "C" {
#include "qk_gemv.h"
}

#define NCASES 36

static uint32_t rs;
static uint32_t rnd(void) {
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return rs;
}

static void step(Vqa_lane* t) { t->clk = 0; t->eval(); t->clk = 1; t->eval(); }
static void stepm(Vmac8_pe* t) { t->clk = 0; t->eval(); t->clk = 1; t->eval(); }

int main(int argc, char** argv) {
    Verilated::commandArgs(argc, argv);
    Vqa_lane*  lane = new Vqa_lane;
    Vmac8_pe*  mac  = new Vmac8_pe;

    lane->rst = 1; lane->valid = 0; step(lane); lane->rst = 0;
    mac->rst = 1;  mac->valid = 0;  stepm(mac); mac->rst = 0;

    int lane_fail = 0, mac_fail = 0;

    for (int t = 0; t < NCASES; t++) {
        rs = 0x24CE11u + 0x9E3779B9u * (uint32_t)(t + 1);
        int k = 128 * (1 + (int)(rnd() % 32));
        int m = 5 + (int)(rnd() % 8);
        int8_t*  w = (int8_t*)malloc((size_t)m * (size_t)k);
        uint8_t* x = (uint8_t*)malloc((size_t)k);
        for (size_t i = 0; i < (size_t)m * (size_t)k; i++)
            w[i] = (int8_t)((int)(rnd() % 3) - 1);

        switch (t % 6) {
        case 0: memset(x, 0xFF, (size_t)k); break;
        case 1: memset(x, 0x00, (size_t)k); break;
        case 2: memset(x, 0x80, (size_t)k); break;
        case 3: for (int j = 0; j < k; j++) x[j] = (uint8_t)(1u << (j & 7)); break;
        default: for (int j = 0; j < k; j++) x[j] = (uint8_t)(rnd() & 0xFF);
        }
        for (int j = 0; j < k; j++) w[(size_t)0 * k + j] = 1;
        for (int j = 0; j < k; j++) w[(size_t)1 * k + j] = -1;
        for (int j = 0; j < k; j++) w[(size_t)2 * k + j] = 0;
        for (int j = 0; j < k; j++) w[(size_t)3 * k + j] = (j & 1) ? -1 : 1;
        for (int j = 0; j < k; j++) w[(size_t)4 * k + j] = 0;
        w[(size_t)4 * k + 0] = 1; w[(size_t)4 * k + (k - 1)] = -1;

        // golden: the repo's own packer + reference kernel
        qk_weights qw;
        if (qk_pack(w, m, k, &qw)) { fprintf(stderr, "pack fail\n"); return 2; }
        uint64_t* planes = (uint64_t*)malloc(8 * (size_t)(k / 64) * 8);
        qk_slice(x, k, planes);
        int32_t* yref = (int32_t*)malloc((size_t)m * 4);
        qk_gemv_ref(&qw, planes, yref);

        const int words = k / 64;
        for (int r = 0; r < m; r++) {
            // drive qa_lane over all (plane, word) beats of row r
            int32_t got = 0; int seen = 0;
            for (int b = 0; b < 8; b++) {
                for (int i = 0; i < words; i++) {
                    lane->valid     = 1;
                    lane->row_start = (b == 0 && i == 0);
                    lane->row_end   = (b == 7 && i == words - 1);
                    lane->plane     = b;
                    lane->pw = qw.plus [(size_t)r * words + i];
                    lane->mw = qw.minus[(size_t)r * words + i];
                    lane->xw = planes[(size_t)b * words + i];
                    step(lane);
                    if (lane->y_valid) { got = (int32_t)lane->y; seen = 1; }
                }
            }
            lane->valid = 0; step(lane);
            if (!seen || got != yref[r]) lane_fail++;

            // drive mac8_pe over the raw arrays for the same row
            int32_t gotm = 0; int seenm = 0;
            for (int j = 0; j < k; j++) {
                mac->valid     = 1;
                mac->row_start = (j == 0);
                mac->row_end   = (j == k - 1);
                mac->w = (uint8_t)w[(size_t)r * k + j];
                mac->x = x[j];
                stepm(mac);
                if (mac->y_valid) { gotm = (int32_t)mac->y; seenm = 1; }
            }
            mac->valid = 0; stepm(mac);
            if (!seenm || gotm != yref[r]) mac_fail++;
        }

        qk_weights_free(&qw);
        free(planes); free(yref); free(w); free(x);
    }

    printf("qa_lane : %s (%d row mismatches) over %d cases\n",
           lane_fail ? "FAIL" : "PASS exact", lane_fail, NCASES);
    printf("mac8_pe : %s (%d row mismatches) over %d cases\n",
           mac_fail ? "FAIL" : "PASS exact", mac_fail, NCASES);
    delete lane; delete mac;
    return (lane_fail || mac_fail) ? 1 : 0;
}

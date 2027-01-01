/* fcs_bench.c — single-thread microbenchmark of the spec v3.0 ladder
 * datapath, GEMV-shaped: per activation 4-block, one ladder build
 * (levels 0..3), then R chunk inner products against it, as in a column
 * sweep over R output rows. Reports ns/chunk by tail class.
 *
 * Scope: weight-GEMV kernel compute only, unpacked 6-byte symbols (no
 * bit unpacking, no attention path, no memory-format claims). T=0 is
 * work-equivalent to the v2 two-shell select-add, so the T columns are
 * the marginal cost of the positional tails.
 */
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

#include "../../../codec/fcs_kernel.h"

#define ROWS 4096
#define BLOCKS 1024          /* input dim 4096 = 1024 chunks of 4 */

static uint64_t sm_state = 12345;
static uint64_t sm_next(void)
{
    uint64_t z = (sm_state += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

int main(void)
{
    static fcs_sym w[ROWS * BLOCKS];       /* row-major: w[r*BLOCKS+b] */
    static int32_t x[BLOCKS][4];
    static int64_t acc[ROWS];

    for (int b = 0; b < BLOCKS; b++)
        for (int i = 0; i < 4; i++)
            x[b][i] = (int32_t)(sm_next() % 255) - 127;

    for (int T = 0; T <= FCS_MAX_T; T++) {
        for (size_t n = 0; n < (size_t)ROWS * BLOCKS; n++) {
            w[n].zero = (sm_next() % 16) == 0;
            w[n].o = sm_next() % 4;
            w[n].t = sm_next() % 2;
            w[n].u = sm_next() % 24;
            w[n].T = (uint8_t)T;
            for (int k = 0; k < FCS_MAX_T; k++) w[n].d[k] = sm_next() % 4;
        }
        /* block-major sweep: ladder once per block, R dots against it */
        double best = 1e30;
        int64_t sink = 0;
        for (int rep = 0; rep < 5; rep++) {
            for (int r = 0; r < ROWS; r++) acc[r] = 0;
            double t0 = now_s();
            for (int b = 0; b < BLOCKS; b++) {
                int32_t y[FCS_LADDER_LEVELS][4];
                fcs_ladder(x[b], y, FCS_LADDER_LEVELS);
                for (int r = 0; r < ROWS; r++)
                    acc[r] += fcs_chunk_dot2(&w[(size_t)r * BLOCKS + b], y);
            }
            double dt = now_s() - t0;
            if (dt < best) best = dt;
            sink ^= acc[ROWS - 1];
        }
        double chunks = (double)ROWS * BLOCKS;
        printf("T=%d: %6.2f ns/chunk  %7.1f Mchunk/s  (GEMV 4096x4096, "
               "1 thread, checksum %" PRIx64 ")\n",
               T, best / chunks * 1e9, chunks / best / 1e6, sink);
    }
    return 0;
}

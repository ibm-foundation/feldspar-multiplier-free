/* fk_ref.c — portable u64 anchor: the same bit-sliced algebra with
 * __builtin_popcountll. Runs on any host, so it is both the exactness
 * baseline the NEON variants are diffed against and the only variant
 * built on non-arm machines.
 */
#include "fk_gemv.h"

void fk_gemv_ref(const fk_weights *w, const uint64_t *planes, int32_t *y) {
    const int words = w->k / 64;
    for (int r = 0; r < w->m; r++) {
        const uint64_t *P = w->plus  + (size_t)r * words;
        const uint64_t *M = w->minus + (size_t)r * words;
        int32_t acc = 0;
        for (int b = 0; b < 8; b++) {
            const uint64_t *X = planes + (size_t)b * words;
            uint32_t cp = 0, cm = 0;
            for (int i = 0; i < words; i++) {
                cp += (uint32_t)__builtin_popcountll(P[i] & X[i]);
                cm += (uint32_t)__builtin_popcountll(M[i] & X[i]);
            }
            acc += (int32_t)(cp - cm) * (1 << b);
        }
        y[r] = acc;
    }
}

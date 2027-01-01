/* fk_pack.c — pack ternary weights into bitplanes, bit-slice activations.
 * Scalar, off the hot path: packing is offline, slicing is O(K) once per
 * GEMV and amortizes across the M rows. Bit k of a plane lives at word
 * k/64, bit k%64 — the only convention; pack and slice must agree, the
 * popcount algebra is layout-invariant beyond that.
 */
#define _POSIX_C_SOURCE 200809L
#include "fk_gemv.h"
#include <stdlib.h>
#include <string.h>

int fk_pack(const int8_t *w, int m, int k, fk_weights *out) {
    if (m <= 0 || k <= 0 || (k % 128) != 0) return -1;
    size_t words = (size_t)k / 64, bytes = (size_t)m * words * 8;
    void *p = NULL, *q = NULL;
    if (posix_memalign(&p, 64, bytes)) return -1;
    if (posix_memalign(&q, 64, bytes)) { free(p); return -1; }
    memset(p, 0, bytes);
    memset(q, 0, bytes);
    out->m = m; out->k = k;
    out->plus = p; out->minus = q;
    for (int r = 0; r < m; r++) {
        uint64_t *P = out->plus  + (size_t)r * words;
        uint64_t *M = out->minus + (size_t)r * words;
        for (int j = 0; j < k; j++) {
            int8_t v = w[(size_t)r * k + j];
            if (v > 0)      P[j >> 6] |= 1ull << (j & 63);
            else if (v < 0) M[j >> 6] |= 1ull << (j & 63);
        }
    }
    return 0;
}

void fk_weights_free(fk_weights *w) {
    free(w->plus); free(w->minus);
    w->plus = w->minus = NULL;
    w->m = w->k = 0;
}

void fk_slice(const uint8_t *x, int k, uint64_t *planes) {
    size_t words = (size_t)k / 64;
    memset(planes, 0, 8 * words * 8);
    for (int j = 0; j < k; j++) {
        uint8_t v = x[j];
        while (v) {
            int b = __builtin_ctz(v);
            planes[(size_t)b * words + (j >> 6)] |= 1ull << (j & 63);
            v &= (uint8_t)(v - 1);
        }
    }
}

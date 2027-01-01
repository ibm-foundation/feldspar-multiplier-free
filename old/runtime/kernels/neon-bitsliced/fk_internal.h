/* fk_internal.h — shared GEMV driver over an and-popcount primitive.
 * Each NEON translation unit instantiates this around its own reduction so
 * the SHA3 variant stays fully self-contained in its own -march=+sha3 TU
 * (no cross-TU inlining can leak eor3 into the generic path or vice versa).
 *
 * ANDPOP(row_bytes, plane_bytes, chunks) -> uint32_t popcount of the AND,
 * where chunks counts 16-byte (128-bit) blocks.
 */
#ifndef QK_INTERNAL_H
#define QK_INTERNAL_H

#define FK_GEMV_DRIVER(NAME, ANDPOP)                                          \
void NAME(const fk_weights *w, const uint64_t *planes, int32_t *y) {          \
    const int chunks = w->k / 128, words = w->k / 64;                         \
    for (int r = 0; r < w->m; r++) {                                          \
        const uint8_t *P = (const uint8_t *)(w->plus  + (size_t)r * words);   \
        const uint8_t *M = (const uint8_t *)(w->minus + (size_t)r * words);   \
        int32_t acc = 0;                                                      \
        for (int b = 0; b < 8; b++) {                                         \
            const uint8_t *X = (const uint8_t *)(planes + (size_t)b * words); \
            int32_t d = (int32_t)(ANDPOP(P, X, chunks) - ANDPOP(M, X, chunks));\
            acc += d * (1 << b);                                              \
        }                                                                     \
        y[r] = acc;                                                           \
    }                                                                         \
}

#endif /* QK_INTERNAL_H */

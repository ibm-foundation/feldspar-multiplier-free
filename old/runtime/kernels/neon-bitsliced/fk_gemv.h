/* fk_gemv.h — bit-sliced ternary × u8 GEMV (design v0.4).
 * Weights are ternary {-1,0,+1} stored as two K-bit planes per row (plus /
 * minus); activations are u8, bit-sliced into 8 K-bit planes. Every variant
 * computes exactly, in int32:
 *
 *   y[r] = sum_b 2^b * ( pc(plus_r & x_b) - pc(minus_r & x_b) )
 *        = sum_k w[r][k] * x[k]
 *
 * The sign stage is a plain AND; the feldspar plane circuits replace that
 * stage when the verified algebra lands, inheriting the CSA/CNT reduction
 * and the dispatch scaffolding unchanged.
 */
#ifndef FK_GEMV_H
#define FK_GEMV_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    int m, k;                /* k must be a multiple of 128 */
    uint64_t *plus, *minus;  /* m rows x k/64 words each, row-major */
} fk_weights;

/* Pack row-major int8 ternary weights into bitplanes. 0 on success. */
int  fk_pack(const int8_t *w, int m, int k, fk_weights *out);
void fk_weights_free(fk_weights *w);

/* Bit-slice u8 activations: planes = 8 x k/64 words, plane b holds bit b
 * of every activation. Shared across all M rows of a GEMV. */
void fk_slice(const uint8_t *x, int k, uint64_t *planes);

typedef void (*fk_gemv_fn)(const fk_weights *w, const uint64_t *planes,
                           int32_t *y);

void fk_gemv_ref(const fk_weights *w, const uint64_t *planes, int32_t *y);
#if defined(__aarch64__) || defined(_M_ARM64)
void fk_gemv_direct(const fk_weights *w, const uint64_t *planes, int32_t *y);
void fk_gemv_csa(const fk_weights *w, const uint64_t *planes, int32_t *y);
void fk_gemv_csa_eor3(const fk_weights *w, const uint64_t *planes,
                      int32_t *y);   /* only when fk_has_sha3() */
#endif

/* Runtime FEAT_SHA3 detection: getauxval on Linux, sysctl on macOS.
 * QK_NO_SHA3=1 in the environment forces 0 (exercises the generic path). */
int fk_has_sha3(void);

typedef struct { const char *name; fk_gemv_fn fn; int needs_sha3; } fk_variant;
extern const fk_variant fk_variants[];   /* terminated by name == NULL */

#endif /* FK_GEMV_H */

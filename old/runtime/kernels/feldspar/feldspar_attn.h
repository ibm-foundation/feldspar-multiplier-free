/* feldspar_attn.h — attention on the format (spec §7.5/§7.6).
 * Shared by engines so the coded-attention API is declared once instead
 * of per-engine ad hoc. Scale contract: for operands encoded by
 * fs_writeside from grid integers (value = int · 2^e, ebase_in = e), the
 * true dot product is  fs_qk_exact(...) · 2^(ebase_q + ebase_k + 2)
 * — machine-verified in tests/test_qk_exact.c across grids and dims. */
#ifndef FELDSPAR_ATTN_H
#define FELDSPAR_ATTN_H
#include <stdint.h>

typedef struct {                       /* per-head skeleton KV cache */
    int T;
    uint8_t *klab;                     /* T * nch conjugated labels  */
    uint8_t *kt;                       /* T * nch exponents          */
    int64_t *vq;                       /* T * dh quarter-unit values */
} fs_kv;

/* exact §7.5 scorer, head-dim-agnostic: both operands full triples as
 * fs_writeside stores them (labels conjugated). rho=(2,0,0,0) lanes
 * reduce to the skeleton pairing bit-identically (spec §11.4 check 6);
 * rho=0 lanes (zero symbol) score 0. */
int64_t fs_qk_exact(const uint8_t *qlab, const uint8_t *qt,
                    const int32_t (*qrho)[4],
                    const uint8_t *klab, const uint8_t *kt,
                    const int32_t (*krho)[4], int nch);

/* dyadic power-of-two attention weights from common-scale integer scores
 * (the strategy boundary of §7.6: declared, outside the codec) */
void fs_dyadic_weights(const int64_t *scores, int T, int64_t CQ, int CSH,
                       int8_t *kout, int *norm_shift);

/* legacy fixed-shape (dh 32) skeleton decode attention + its integer
 * reference (bench2/B10 path) */
void fs_attend(const uint8_t *qlab, const uint8_t *qt, const fs_kv *kv,
               int64_t CQ, int CSH, int64_t out[32], int *eout);
void fs_attend_ref(const uint8_t *qlab, const uint8_t *qt, const fs_kv *kv,
                   int64_t CQ, int CSH, int64_t out[32], int *eout);
#endif

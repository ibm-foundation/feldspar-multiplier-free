/* feldspar_attn.c — attention on the format, per B10's design:
 *  - QK scores: both operands coded — the existing two-path inner product
 *    verbatim (scalar per score; K cache holds skeleton triples)
 *  - softmax boundary, ROM-FREE: since weights are powers of two,
 *    exp2(scaled score) IS a shift: k_j = clamp(((s_j - s_max) * CQ) >> CSH, -9, 0)
 *    (CQ = fixed-point log2(e)/(sqrt(dh) * 4); constant multiply = CSD
 *    shift-adds in hardware)
 *  - shift-only sum normalization: 2^round(log2 sum)
 *  - AV mixing: shift-and-add of v chunks, zero-weight lanes skipped
 * Exactness: verified against a straightforward integer reference computing
 * the identical dyadic weights. */
#include "feldspar.h"
#include "feldspar_gen.h"
#include "feldspar_attn.h"
#include <string.h>
#include <stdlib.h>

#define DH 32
#define NCH (DH / 4)

/* doubled-coordinate Hurwitz multiply, as in feldspar.c */
static void hmul_d(const int64_t x[4], const int64_t y[4], int64_t r[4]) {
    int64_t A = x[0]*y[0] - x[1]*y[1] - x[2]*y[2] - x[3]*y[3];
    int64_t B = x[0]*y[1] + x[1]*y[0] + x[2]*y[3] - x[3]*y[2];
    int64_t C = x[0]*y[2] - x[1]*y[3] + x[2]*y[0] + x[3]*y[1];
    int64_t D = x[0]*y[3] + x[1]*y[2] - x[2]*y[1] + x[3]*y[0];
    r[0]=A>>1; r[1]=B>>1; r[2]=C>>1; r[3]=D>>1;
}

/* exact §7.5 two-path scorer: angle path is one label multiply, residual
 * pairing is Re(rho_q_bar * ELT[L'] * rho_k) in exact doubled-coordinate
 * arithmetic. Contract in feldspar_attn.h; verified in test_qk_exact.c. */
int64_t fs_qk_exact(const uint8_t *qlab, const uint8_t *qt,
                    const int32_t (*qrho)[4],
                    const uint8_t *klab, const uint8_t *kt,
                    const int32_t (*krho)[4], int nch) {
    int64_t acc = 0;
    for (int c = 0; c < nch; c++) {
        uint8_t pr = FS_LMUL[qlab[c]][FS_CONJ[klab[c]]];
        const int8_t *ev = FS_ELT[pr & 63];
        int64_t qc[4] = { qrho[c][0], -qrho[c][1], -qrho[c][2], -qrho[c][3] };
        int64_t e4[4] = { ev[0], ev[1], ev[2], ev[3] };
        int64_t k4[4] = { krho[c][0], krho[c][1], krho[c][2], krho[c][3] };
        int64_t t1[4], t2[4];
        hmul_d(qc, e4, t1);
        hmul_d(t1, k4, t2);
        acc += (t2[0] << 1) << (qt[c] + kt[c] + (pr >> 6));
    }
    return acc;
}

/* score in quarter units: q (skeleton triples) . k_j */
static int64_t fk_score(const uint8_t *qlab, const uint8_t *qt,
                        const uint8_t *klab, const uint8_t *kt) {
    int64_t acc = 0;
    for (int c = 0; c < NCH; c++) {
        /* both operands carry conjugated labels; one must be un-conjugated:
           Re(q_bar k) — q stores q_bar's label, k stores k_bar's; use k's
           plain label = conj of stored */
        uint8_t pr = FS_LMUL[qlab[c]][FS_CONJ[klab[c]]];
        int e = qt[c] + kt[c] + (pr >> 6);
        acc += ((int64_t)FS_ELT[pr & 63][0] << 1) << e;   /* skeleton: 2*Re */
    }
    return acc;
}

/* dyadic attention weights from integer scores */
void fs_dyadic_weights(const int64_t *scores, int T, int64_t CQ, int CSH,
                       int8_t *kout, int *norm_shift) {
    int64_t smax = scores[0];
    for (int j = 1; j < T; j++) if (scores[j] > smax) smax = scores[j];
    int64_t sum9 = 0;                                  /* in 2^-9 units */
    for (int j = 0; j < T; j++) {
        int64_t kk = ((scores[j] - smax) * CQ) >> CSH; /* <= 0 */
        if (kk < -9) { kout[j] = -128; continue; }     /* clamp to zero weight */
        kout[j] = (int8_t)kk;
        sum9 += 1LL << (9 + kk);
    }
    int sh = 0;                                        /* round(log2 sum9) */
    while ((1LL << (sh + 1)) <= sum9) sh++;
    if (sum9 - (1LL << sh) > (1LL << (sh + 1)) - sum9) sh++;
    *norm_shift = sh - 9;
}

/* one head of decode attention: q against the cache -> out quarter units at
 * scale 2^-(9+norm_shift) relative to v's quarter units (carried in *eout) */
void fs_attend(const uint8_t *qlab, const uint8_t *qt, const fs_kv *kv,
               int64_t CQ, int CSH, int64_t out[DH], int *eout) {
    int64_t *sc = malloc(sizeof(int64_t) * kv->T);
    int8_t *kw = malloc(kv->T);
    for (int j = 0; j < kv->T; j++)
        sc[j] = fk_score(qlab, qt, kv->klab + (size_t)j * NCH, kv->kt + (size_t)j * NCH);
    int ns;
    fs_dyadic_weights(sc, kv->T, CQ, CSH, kw, &ns);
    memset(out, 0, sizeof(int64_t) * DH);
    for (int j = 0; j < kv->T; j++) {
        if (kw[j] == -128) continue;                   /* sparsity skip */
        int sh = 9 + kw[j];
        const int64_t *v = kv->vq + (size_t)j * DH;
        for (int d = 0; d < DH; d++) out[d] += v[d] << sh;
    }
    *eout = -(9 + ns);
    free(sc); free(kw);
}

/* straightforward integer reference: reconstruct q,k to int vectors, dot,
 * same weight formula, same shift-adds — must match fs_attend exactly */
void fs_attend_ref(const uint8_t *qlab, const uint8_t *qt, const fs_kv *kv,
                   int64_t CQ, int CSH, int64_t out[DH], int *eout) {
    int64_t *sc = malloc(sizeof(int64_t) * kv->T);
    for (int j = 0; j < kv->T; j++) {
        int64_t acc = 0;
        for (int c = 0; c < NCH; c++) {
            /* reconstruct plain q,k chunk coords (stored labels are conjugated) */
            const int8_t *qe = FS_ELT[FS_CONJ[qlab[c]]];
            const int8_t *ke = FS_ELT[FS_CONJ[kv->klab[(size_t)j * NCH + c]]];
            int64_t d = 0;
            for (int i = 0; i < 4; i++) d += (int64_t)qe[i] * ke[i];
            acc += d << (qt[c] + kv->kt[(size_t)j * NCH + c]);
        }
        sc[j] = acc;
    }
    int8_t *kw = malloc(kv->T);
    int ns;
    fs_dyadic_weights(sc, kv->T, CQ, CSH, kw, &ns);
    memset(out, 0, sizeof(int64_t) * DH);
    for (int j = 0; j < kv->T; j++) {
        if (kw[j] == -128) continue;
        for (int d = 0; d < DH; d++) out[d] += kv->vq[(size_t)j * DH + d] << (9 + kw[j]);
    }
    *eout = -(9 + ns);
    free(sc); free(kw);
}

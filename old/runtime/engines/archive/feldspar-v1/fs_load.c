/* fs_load.c — real .fsm container loader for the feldspar-v1 candidate.
 *
 * Reads spec §6 .fs files produced by the engine-degenerate encoder
 * (S=1, power-of-two per-stage scale, row-uniform exponent — an encoder
 * operating point, spec §12; decodes identically under §6.1) and fills
 * the engine's fs_mat representation losslessly:
 *
 *   decoded chunk = 2^n · 2^(k_r - 8) · CB[label]
 *                 = CB[label] << (n + k_r - 8)          (per row)
 *
 * so per-row kw = (n + k_r - 8) - base, with base = min over rows folded
 * into the tensor's exponent-ledger contribution (returned to the caller).
 * Requirements checked loudly: magic, record_bits=10, S=1, pow2 scale,
 * row-uniform k, no zero-symbol chunks (t-field 3).
 */
#define _POSIX_C_SOURCE 200809L
#include "feldspar.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Read one .fs (must be nd=2). On success fills labels/kexp arrays
 * (callee-allocated, caller frees) and returns 0. */
static int fs_read_raw(const char *path, int *rows, int *in_dim,
                       uint8_t **labels, uint8_t **kexp, int *scale_log2,
                       char *err, size_t errlen) {
    FILE *f = fopen(path, "rb");
    if (!f) { snprintf(err, errlen, "open %s failed", path); return -1; }
    char magic[4];
    int32_t hdr[2];
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "FS01", 4) != 0) {
        snprintf(err, errlen, "%s: bad magic", path); goto fail;
    }
    int32_t nd;
    if (fread(&nd, 4, 1, f) != 1 || nd != 2) {
        snprintf(err, errlen, "%s: nd != 2", path); goto fail;
    }
    if (fread(hdr, 4, 2, f) != 2) goto short_read;
    int32_t rb, S;
    if (fread(&rb, 4, 1, f) != 1 || fread(&S, 4, 1, f) != 1) goto short_read;
    if (rb != 10) { snprintf(err, errlen, "%s: record_bits %d != 10", path, rb); goto fail; }
    if (S != 1) { snprintf(err, errlen, "%s: S=%d (engine needs S=1)", path, S); goto fail; }
    float scale;
    if (fread(&scale, 4, 1, f) != 1) goto short_read;
    int nexp;
    double frac = frexp((double)scale, &nexp);
    if (frac != 0.5 || scale <= 0) {
        snprintf(err, errlen, "%s: scale %g not a power of two "
                 "(engine-degenerate encoder required)", path, scale);
        goto fail;
    }
    *scale_log2 = nexp - 1;                  /* scale = 2^(nexp-1) */
    *rows = hdr[0]; *in_dim = hdr[1];
    if (*in_dim % 4) { snprintf(err, errlen, "%s: in %% 4", path); goto fail; }
    size_t N = (size_t)*rows * (*in_dim / 4);
    size_t nbytes = (10 * N + 7) / 8;
    uint8_t *payload = malloc(nbytes);
    if (fread(payload, 1, nbytes, f) != nbytes) { free(payload); goto short_read; }
    fclose(f);
    *labels = malloc(N);
    *kexp = malloc(N);
    for (size_t i = 0; i < N; i++) {         /* 10-bit LSB-first records */
        size_t b = 10 * i;
        uint32_t w = 0;
        for (int j = 0; j < 10; j++) {
            size_t bit = b + j;
            w |= (uint32_t)((payload[bit >> 3] >> (bit & 7)) & 1) << j;
        }
        (*labels)[i] = (uint8_t)(w & 63);
        (*kexp)[i] = (uint8_t)(w >> 6);
    }
    free(payload);
    return 0;
short_read:
    snprintf(err, errlen, "%s: short read", path);
fail:
    fclose(f);
    return -1;
}

static void mat_alloc_fill(fs_mat *m, int rows, int in_dim,
                           const uint8_t *labels, const uint8_t *krow) {
    m->rows = rows; m->nc = in_dim / 4; m->nw = (m->nc + 63) / 64;
    m->wlab = malloc((size_t)rows * m->nc);
    m->kw = malloc(rows);
    m->wpl = calloc((size_t)rows * 6 * m->nw, 8);
    memcpy(m->wlab, labels, (size_t)rows * m->nc);
    memcpy(m->kw, krow, rows);
    static const int sh[6] = {5, 4, 3, 2, 1, 0};
    for (int r = 0; r < rows; r++)
        for (int i = 0; i < m->nc; i++) {
            uint8_t c = m->wlab[(size_t)r * m->nc + i];
            int w = i >> 6, l = i & 63;
            for (int b = 0; b < 6; b++)
                if ((c >> sh[b]) & 1)
                    m->wpl[((size_t)r * 6 + b) * m->nw + w] |= 1ULL << l;
        }
}

/* Validate row-uniform k and no zero symbols; produce per-row effective
 * exponent (n + k_r - KBIAS) minus the min (returned as *base). */
static int rows_to_kw(const uint8_t *labels, const uint8_t *kexp, int rows,
                      int nc, int scale_log2, uint8_t *krow, int *base,
                      const char *what, char *err, size_t errlen) {
    int kmin = 1 << 20;
    int *keff = malloc(sizeof(int) * rows);
    for (int r = 0; r < rows; r++) {
        int kr = -1;
        for (int i = 0; i < nc; i++) {
            uint8_t lab = labels[(size_t)r * nc + i];
            if ((lab & 3) == 3) {
                snprintf(err, errlen, "%s row %d: zero-symbol chunk "
                         "(unsupported in engine path)", what, r);
                free(keff); return -1;
            }
            int k = kexp[(size_t)r * nc + i];
            if (kr < 0) kr = k;
            else if (k != kr) {
                snprintf(err, errlen, "%s row %d: non-uniform k (%d vs %d) — "
                         "re-export with the engine-degenerate encoder",
                         what, r, k, kr);
                free(keff); return -1;
            }
        }
        keff[r] = scale_log2 + kr - 8;       /* KBIAS = 8 */
        if (keff[r] < kmin) kmin = keff[r];
    }
    for (int r = 0; r < rows; r++) {
        int v = keff[r] - kmin;
        if (v > 255) { snprintf(err, errlen, "%s: kw spread too wide", what);
                       free(keff); return -1; }
        krow[r] = (uint8_t)v;
    }
    *base = kmin;
    free(keff);
    return 0;
}

/* Load a plain [rows, in] tensor. */
int fs_load_mat(const char *path, fs_mat *m, int *base,
                char *err, size_t errlen) {
    int rows, in_dim, n;
    uint8_t *labels, *kexp;
    if (fs_read_raw(path, &rows, &in_dim, &labels, &kexp, &n, err, errlen))
        return -1;
    uint8_t *krow = malloc(rows);
    if (rows_to_kw(labels, kexp, rows, in_dim / 4, n, krow, base,
                   path, err, errlen)) {
        free(labels); free(kexp); free(krow); return -1;
    }
    mat_alloc_fill(m, rows, in_dim, labels, krow);
    free(labels); free(kexp); free(krow);
    return 0;
}

/* Load a GPTNeoX fused query_key_value [3*nh*dh, in] and split into three
 * mats of [nh*dh, in]. Source row layout: h * (3*dh) + which * dh + d. */
int fs_load_qkv(const char *path, int nh, int dh,
                fs_mat *mq, fs_mat *mk, fs_mat *mv, int bases[3],
                char *err, size_t errlen) {
    int rows, in_dim, n;
    uint8_t *labels, *kexp;
    if (fs_read_raw(path, &rows, &in_dim, &labels, &kexp, &n, err, errlen))
        return -1;
    if (rows != 3 * nh * dh) {
        snprintf(err, errlen, "%s: rows %d != 3*%d*%d", path, rows, nh, dh);
        free(labels); free(kexp); return -1;
    }
    int nc = in_dim / 4, sub_rows = nh * dh;
    fs_mat *dst[3] = {mq, mk, mv};
    uint8_t *slab = malloc((size_t)sub_rows * nc);
    uint8_t *skexp = malloc((size_t)sub_rows * nc);
    uint8_t *krow = malloc(sub_rows);
    for (int which = 0; which < 3; which++) {
        for (int h = 0; h < nh; h++)
            for (int d = 0; d < dh; d++) {
                size_t src = ((size_t)h * 3 * dh + (size_t)which * dh + d) * nc;
                size_t dstr = ((size_t)h * dh + d) * nc;
                memcpy(slab + dstr, labels + src, nc);
                memcpy(skexp + dstr, kexp + src, nc);
            }
        if (rows_to_kw(slab, skexp, sub_rows, nc, n, krow, &bases[which],
                       path, err, errlen)) {
            free(labels); free(kexp); free(slab); free(skexp); free(krow);
            return -1;
        }
        mat_alloc_fill(dst[which], sub_rows, in_dim, slab, krow);
    }
    free(labels); free(kexp); free(slab); free(skexp); free(krow);
    return 0;
}

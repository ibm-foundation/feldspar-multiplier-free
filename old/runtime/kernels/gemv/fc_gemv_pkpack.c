/* fc_gemv_pkpack.c — the per-row bit-packed (pk) weight form, shared by
 * every pk kernel (CPU here, CUDA in fc_gemv_cuda.cu).
 *
 * Each row is scanned for its symbol profile (twist used? max tail
 * depth?) and packed at that profile's natural id width — the §6
 * fixed-width serialized rate, 7..16 bits per 4-weight chunk. Ids are
 * T-major so shallow rows get short widths; glue rows need no special
 * case (ids encode each chunk's VALUE). Ten profile decode tables
 * (id -> exact int16 4-vector, via fc_decode_w) total ~1 MiB.
 *
 * The bit layout is LSB-first: the id for chunk c sits at bit c*width
 * of the row's byte run, and readers assemble a 3-byte little-endian
 * window (width<=16, shift<=7 -> 23 bits). Rows start 4-byte aligned
 * with >=3 bytes of zero slack so the window never over-reads.
 */
#include <stdlib.h>
#include <string.h>

#include "fc_gemv_int.h"

uint32_t fc_pk_block(uint32_t twists, unsigned T)
{
    return twists * 96u << (2u * T);
}

uint32_t fc_pk_off(uint32_t twists, unsigned T)
{
    uint32_t o = 1;
    for (unsigned k = 0; k < T; k++) o += fc_pk_block(twists, k);
    return o;
}

uint32_t fc_pk_count(int profile)
{
    uint32_t twists = (profile >= 5) ? 2 : 1;
    unsigned Tmax = (unsigned)(profile % 5);
    return fc_pk_off(twists, Tmax + 1);
}

uint32_t fc_pk_width(int profile)
{
    uint32_t n = fc_pk_count(profile) - 1, w = 0;
    while (n) { w++; n >>= 1; }
    return w;
}

uint32_t fc_pk_local_id(const fcs_sym *s, uint32_t twists)
{
    if (s->zero) return 0;
    uint32_t tail = 0;
    for (unsigned k = 0; k < s->T; k++) tail |= (uint32_t)s->d[k] << (2 * k);
    uint32_t blockidx = (((uint32_t)s->t * 4u + s->o) * 24u + s->u);
    return fc_pk_off(twists, s->T) + (blockidx << (2u * s->T)) + tail;
}

size_t fc_pk_tables_total(void)
{
    size_t t = 0;
    for (int p = 0; p < 10; p++) t += fc_pk_count(p);
    return t;
}

int fc_pk_pack(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
               fc_pk_pack_t *out)
{
    memset(out, 0, sizeof *out);
    out->rowoff = malloc((size_t)n_rows * 4);
    out->rowmeta = malloc((size_t)n_rows * 2);
    if (!out->rowoff || !out->rowmeta) goto fail;

    size_t total = 0;
    for (uint32_t r = 0; r < n_rows; r++) {
        const fcs_sym *row = syms + (size_t)r * n_chunks;
        uint32_t twists = 1; unsigned Tmax = 0;
        for (uint32_t c = 0; c < n_chunks; c++) {
            if (row[c].zero) continue;
            if (row[c].t) twists = 2;
            if (row[c].T > Tmax) Tmax = row[c].T;
        }
        int prof = (int)(twists - 1) * 5 + (int)Tmax;
        uint32_t w = fc_pk_width(prof);
        out->rowmeta[r] = (uint16_t)(w | ((uint32_t)prof << 8));
        out->rowoff[r] = (uint32_t)total;
        total += (((size_t)n_chunks * w + 7) / 8 + 3 + 3) & ~(size_t)3;
    }
    out->pk_bytes = total;
    out->pk = calloc(1, total ? total : 1);
    if (!out->pk) goto fail;
    for (uint32_t r = 0; r < n_rows; r++) {
        const fcs_sym *row = syms + (size_t)r * n_chunks;
        uint32_t w = out->rowmeta[r] & 255u;
        uint32_t twists = ((out->rowmeta[r] >> 8) >= 5) ? 2 : 1;
        uint8_t *base = out->pk + out->rowoff[r];
        for (uint32_t c = 0; c < n_chunks; c++) {
            uint32_t id = fc_pk_local_id(&row[c], twists);
            uint64_t bit = (uint64_t)c * w;
            uint32_t v = id << (bit & 7u);
            uint8_t *p = base + (bit >> 3);
            p[0] |= (uint8_t)v;
            p[1] |= (uint8_t)(v >> 8);
            p[2] |= (uint8_t)(v >> 16);
        }
    }

    size_t ttotal = 0;
    for (int p = 0; p < 10; p++) { out->tab_off[p] = (uint32_t)ttotal;
                                   ttotal += fc_pk_count(p); }
    out->tab_elems = ttotal;
    out->tables = calloc(ttotal, 4 * sizeof(int16_t));
    if (!out->tables) goto fail;
    for (int p = 0; p < 10; p++) {
        uint32_t twists = (p >= 5) ? 2 : 1;
        unsigned Tmax = (unsigned)(p % 5);
        for (unsigned T = 0; T <= Tmax; T++)
          for (uint32_t t = 0; t < twists; t++)
            for (uint32_t o = 0; o < 4; o++)
              for (uint32_t u = 0; u < 24; u++)
                for (uint32_t tail = 0; tail < (1u << (2 * T)); tail++) {
                    fcs_sym s; memset(&s, 0, sizeof s);
                    s.o = (uint8_t)o; s.t = (uint8_t)t;
                    s.u = (uint8_t)u; s.T = (uint8_t)T;
                    for (unsigned k = 0; k < T; k++)
                        s.d[k] = (uint8_t)((tail >> (2 * k)) & 3u);
                    int32_t w4[4];
                    fc_decode_w(&s, w4);
                    int16_t *dst = out->tables
                        + 4 * ((size_t)out->tab_off[p]
                               + fc_pk_local_id(&s, twists));
                    for (int i = 0; i < 4; i++) {
                        if (w4[i] > 32767 || w4[i] < -32768) goto fail;
                        dst[i] = (int16_t)w4[i];
                    }
                }
    }
    return 0;
fail:
    fc_pk_pack_free(out);
    return -1;
}

void fc_pk_pack_free(fc_pk_pack_t *out)
{
    free(out->pk); free(out->rowoff); free(out->rowmeta); free(out->tables);
    memset(out, 0, sizeof *out);
}

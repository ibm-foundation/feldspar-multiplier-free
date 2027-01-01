/* fcs_read.c — .fs3 stream parser; mirrors fspec3/stream.py exactly. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fcs_read.h"

typedef struct {
    const uint8_t *data;
    size_t len, pos;
    uint64_t acc;
    unsigned n;
} bitreader;

static int br_get(bitreader *r, unsigned bits, uint32_t *out)
{
    while (r->n < bits) {
        if (r->pos >= r->len)
            return -1;
        r->acc |= (uint64_t)r->data[r->pos++] << r->n;
        r->n += 8;
    }
    *out = (uint32_t)(r->acc & ((1u << bits) - 1));
    r->acc >>= bits;
    r->n -= bits;
    return 0;
}

static int get_chunk(bitreader *r, const fcs_class *rc, int d0,
                     fcs_sym *s)
{
    uint32_t v;
    memset(s, 0, sizeof *s);
    if (br_get(r, 2, &v)) return -1;
    s->o = (uint8_t)v;
    if (rc->twist_free) {
        if (br_get(r, 1, &v)) return -1;
        s->t = (uint8_t)v;
    }
    if (br_get(r, 5, &v)) return -1;
    if (v >= 24) return -1;
    s->u = (uint8_t)v;
    s->T = rc->T;
    for (unsigned k = 0; k < rc->T; k++) {
        if (k == 0 && d0 >= 0) {
            s->d[0] = (uint8_t)d0;
        } else {
            if (br_get(r, 2, &v)) return -1;
            s->d[k] = (uint8_t)v;
        }
    }
    return 0;
}

/* minor 2 (packed): the 5-bit (ZERO|unit+1) field has been read as u
 * (1..24); read the body o, t, tail. */
static int get_chunk_packed(bitreader *r, const fcs_class *rc, uint32_t u,
                            int d0, fcs_sym *s)
{
    uint32_t v;
    memset(s, 0, sizeof *s);
    s->u = (uint8_t)(u - 1);
    if (br_get(r, 2, &v)) return -1;
    s->o = (uint8_t)v;
    if (rc->twist_free) {
        if (br_get(r, 1, &v)) return -1;
        s->t = (uint8_t)v;
    }
    s->T = rc->T;
    for (unsigned k = 0; k < rc->T; k++) {
        if (k == 0 && d0 >= 0) {
            s->d[0] = (uint8_t)d0;
        } else {
            if (br_get(r, 2, &v)) return -1;
            s->d[k] = (uint8_t)v;
        }
    }
    return 0;
}

static void set_zero(fcs_sym *s)
{
    memset(s, 0, sizeof *s);
    s->zero = 1;
}

/* Ternary tensor-class profile body (fspec3/ternary.py "STREAM BODY"):
 * row-header block (i8 e, u8 class per row), then plane 1 for every row,
 * then plane 2 for the depth-2 rows, each row's run packed five trits per
 * byte and padded to a byte. Validated here: class bytes are ternary,
 * every trit byte <= 242, and every per-weight string is NAF (no two
 * adjacent planes both nonzero) — a non-NAF string is an invalid stream,
 * not a value to be normalised. */
static int read_ternary_body(const uint8_t *data, size_t len, size_t pos,
                             unsigned minor, fcs_stream *out,
                             char *err, size_t errlen)
{
#define FAIL(msg) do { snprintf(err, errlen, "%s", msg); \
                       fcs_stream_free(out); return -1; } while (0)
    if (minor < 1) FAIL("ternary stream needs the per-row class byte");
    if (out->menu_id != 0) FAIL("ternary stream with a support menu");
    out->ternary = 1;
    uint32_t n_w = 4u * out->n_chunks;
    out->trit_row_bytes = (n_w + FCS_TRITS_PER_BYTE - 1) / FCS_TRITS_PER_BYTE;
    out->e = malloc(out->n_rows);
    out->row_class = malloc(out->n_rows);
    out->trit_depth = malloc(out->n_rows);
    if (!out->e || !out->row_class || !out->trit_depth) FAIL("alloc");
    if (pos + 2u * out->n_rows > len) FAIL("truncated row headers");
    uint32_t count[FCS_TRIT_MAX_DEPTH] = {0};
    for (uint32_t r = 0; r < out->n_rows; r++) {
        out->e[r] = (int8_t)data[pos++];
        uint8_t cid = data[pos++];
        if (cid >= FCS_N_CLASSES || !FCS_CLASSES[cid].ternary)
            FAIL("Hurwitz class byte inside a ternary stream");
        uint8_t d = FCS_CLASSES[cid].depth;
        if (d < 1 || d > FCS_TRIT_MAX_DEPTH) FAIL("ternary depth out of range");
        out->row_class[r] = cid;
        out->trit_depth[r] = d;
        if (d > out->trit_dmax) out->trit_dmax = d;
        for (unsigned k = 0; k < d; k++) count[k]++;
    }
    for (unsigned k = 0; k < out->trit_dmax; k++) {
        size_t bytes = (size_t)count[k] * out->trit_row_bytes;
        if (pos + bytes > len) FAIL("truncated trit plane");
        out->trit_plane[k] = malloc(bytes ? bytes : 1);
        out->trit_ord[k] = malloc((size_t)out->n_rows * sizeof(uint32_t));
        if (!out->trit_plane[k] || !out->trit_ord[k]) FAIL("alloc");
        memcpy(out->trit_plane[k], data + pos, bytes);
        for (size_t i = 0; i < bytes; i++)
            if (out->trit_plane[k][i] > 242) FAIL("invalid trit byte (> 242)");
        pos += bytes;
        uint32_t ord = 0;
        for (uint32_t r = 0; r < out->n_rows; r++)
            out->trit_ord[k][r] = out->trit_depth[r] > k ? ord++
                                                          : FCS_TRIT_ABSENT;
    }
    /* NAF validity across adjacent planes, per weight */
    for (unsigned k = 0; k + 1 < out->trit_dmax; k++) {
        for (uint32_t r = 0; r < out->n_rows; r++) {
            const uint8_t *a = fcs_trit_row(out, r, k);
            const uint8_t *b = fcs_trit_row(out, r, k + 1);
            if (!a || !b) continue;
            for (uint32_t i = 0; i < n_w; i++) {
                int ta = fcs_trit_at(a, i), tb = fcs_trit_at(b, i);
                if (ta && tb) FAIL("non-NAF trit string in stream");
            }
        }
    }
    (void)pos;
    return 0;
#undef FAIL
}

int fcs_read_stream(const uint8_t *data, size_t len, fcs_stream *out,
                    char *err, size_t errlen)
{
#define FAIL(msg) do { snprintf(err, errlen, "%s", msg); \
                       fcs_stream_free(out); return -1; } while (0)
    memset(out, 0, sizeof *out);
    if (len < 17 || memcmp(data, "FS3\0", 4) != 0)
        FAIL("not an FS3 stream");
    if (data[4] != 3)
        FAIL("codec major not 3");
    unsigned minor = data[5];
    if (minor > 2)
        FAIL("stream minor not readable (this reader: 0,1,2)");
    out->class_id = data[6];
    out->menu_id = data[7];
    if (out->class_id >= FCS_N_CLASSES)
        FAIL("unknown rate-class id");
    out->attn_qk = data[8];
    out->attn_av = data[9];
    out->attn_kv = data[10];
    out->attn_mf = data[11];
    unsigned note_len = data[12];
    if (13 + note_len + 8 > len)
        FAIL("truncated header");
    memcpy(out->attn_note, data + 13, note_len);
    out->attn_note[note_len] = 0;
    size_t pos = 13 + note_len;
    memcpy(&out->n_rows, data + pos, 4);
    memcpy(&out->n_chunks, data + pos + 4, 4);
    pos += 8;
    if (out->n_rows > (1u << 24) || out->n_chunks > (1u << 24))
        FAIL("implausible dimensions");
    const fcs_class *rc = &FCS_CLASSES[out->class_id];
    if (rc->ternary)
        return read_ternary_body(data, len, pos, minor, out, err, errlen);
    if (rc->glue && (out->n_chunks & 1))
        FAIL("glue stream with odd chunk count");
    out->e = malloc(out->n_rows);
    out->row_class = malloc(out->n_rows);
    out->syms = malloc((size_t)out->n_rows * out->n_chunks
                       * sizeof(fcs_sym));
    if (!out->e || !out->row_class || !out->syms)
        FAIL("alloc");
    for (uint32_t r = 0; r < out->n_rows; r++) {
        if (pos + (minor >= 1 ? 2u : 1u) > len)
            FAIL("truncated row header");
        out->e[r] = (int8_t)data[pos++];
        if (minor >= 1) {
            if (data[pos] >= FCS_N_CLASSES)
                FAIL("unknown per-row class id");
            if (FCS_CLASSES[data[pos]].ternary)
                FAIL("ternary class byte inside a Hurwitz stream");
            out->row_class[r] = data[pos++];
        } else {
            out->row_class[r] = out->class_id;
        }
        rc = &FCS_CLASSES[out->row_class[r]];
        if (rc->glue && (out->n_chunks & 1))
            FAIL("glue row with odd chunk count");
        bitreader br = {data, len, pos, 0, 0};
        fcs_sym *row = out->syms + (size_t)r * out->n_chunks;
        if (minor >= 2) {
            if (!rc->glue) {
                for (uint32_t c = 0; c < out->n_chunks; c++) {
                    uint32_t u;
                    if (br_get(&br, 5, &u)) FAIL("truncated chunk");
                    if (u > 24) FAIL("bad unit field");
                    if (u == 0) set_zero(&row[c]);
                    else if (get_chunk_packed(&br, rc, u, -1, &row[c]))
                        FAIL("bad chunk record");
                }
            } else {
                for (uint32_t c = 0; c < out->n_chunks; c += 2) {
                    uint32_t ua, ub, g;
                    if (br_get(&br, 5, &ua) || br_get(&br, 5, &ub))
                        FAIL("truncated pair");
                    if (ua > 24 || ub > 24) FAIL("bad unit field");
                    if (ua && ub) {
                        if (br_get(&br, 2, &g)) FAIL("truncated glue digit");
                        if (get_chunk_packed(&br, rc, ua, (int)g, &row[c]) ||
                            get_chunk_packed(&br, rc, ub, (int)g, &row[c + 1]))
                            FAIL("bad glued chunk");
                    } else if (ua) {
                        if (get_chunk_packed(&br, rc, ua, -1, &row[c]))
                            FAIL("bad chunk record");
                        set_zero(&row[c + 1]);
                    } else if (ub) {
                        set_zero(&row[c]);
                        if (get_chunk_packed(&br, rc, ub, -1, &row[c + 1]))
                            FAIL("bad chunk record");
                    } else {
                        set_zero(&row[c]);
                        set_zero(&row[c + 1]);
                    }
                }
            }
        } else if (!rc->glue) {
            for (uint32_t c = 0; c < out->n_chunks; c++) {
                uint32_t z;
                if (br_get(&br, 1, &z))
                    FAIL("truncated chunk");
                if (z)
                    set_zero(&row[c]);
                else if (get_chunk(&br, rc, -1, &row[c]))
                    FAIL("bad chunk record");
            }
        } else {
            for (uint32_t c = 0; c < out->n_chunks; c += 2) {
                uint32_t za, zb, g;
                if (br_get(&br, 1, &za) || br_get(&br, 1, &zb))
                    FAIL("truncated pair");
                if (!za && !zb) {
                    if (br_get(&br, 2, &g))
                        FAIL("truncated glue digit");
                    if (get_chunk(&br, rc, (int)g, &row[c]) ||
                        get_chunk(&br, rc, (int)g, &row[c + 1]))
                        FAIL("bad glued chunk");
                } else if (!za) {
                    if (get_chunk(&br, rc, -1, &row[c]))
                        FAIL("bad chunk record");
                    set_zero(&row[c + 1]);
                } else if (!zb) {
                    set_zero(&row[c]);
                    if (get_chunk(&br, rc, -1, &row[c + 1]))
                        FAIL("bad chunk record");
                } else {
                    set_zero(&row[c]);
                    set_zero(&row[c + 1]);
                }
            }
        }
        pos = br.pos;           /* rows are byte-aligned (writer aligns) */
    }
    return 0;
#undef FAIL
}

void fcs_stream_free(fcs_stream *s)
{
    free(s->e);
    free(s->row_class);
    free(s->syms);
    free(s->trit_depth);
    for (unsigned k = 0; k < FCS_TRIT_MAX_DEPTH; k++) {
        free(s->trit_plane[k]);
        free(s->trit_ord[k]);
        s->trit_plane[k] = NULL;
        s->trit_ord[k] = NULL;
    }
    s->e = NULL;
    s->row_class = NULL;
    s->syms = NULL;
    s->trit_depth = NULL;
    s->ternary = 0;
    s->trit_dmax = 0;
}

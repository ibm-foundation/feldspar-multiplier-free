/* fcs_hooks.c — chassis hooks making codec-vehicle a selectable candidate:
 *   make ENGINE=feldspar FELDSPAR_CANDIDATE=codec-vehicle
 *
 * SCOPE (declared, not implied): this is a codec-execution vehicle, not
 * a language model. fs_hook_load parses a real .fs3 stream; each
 * "token" of fs_hook_decode is one row GEMV over the loaded stream on
 * deterministic integer activations, so fc_bench tok/s measures codec
 * GEMV row throughput and MUST NOT be quoted as LM decode speed. There
 * is no attention path; the conformance declaration says so.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../../src/fc_engine.h"
#include "../../codec/fcs_kernel.h"
#include "../../codec/fcs_read.h"

extern const fc_conformance fcs_conformance;   /* codec_vehicle.c */

#define FCS_MAX_TENSORS 256
#define FCS_NAME_MAX 96

typedef struct {
    char name[FCS_NAME_MAX];
    fcs_stream s;
} fcs_tensor;

typedef struct {
    fcs_tensor *t;
    unsigned n;
} fcs_model;

static int load_stream_file(const char *path, fcs_stream *out)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "fs3: cannot open %s\n", path);
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc(len > 0 ? (size_t)len : 1);
    if (!buf || fread(buf, 1, (size_t)len, f) != (size_t)len) {
        fclose(f);
        free(buf);
        return -1;
    }
    fclose(f);
    char err[128];
    int rc = fcs_read_stream(buf, (size_t)len, out, err, sizeof err);
    if (rc)
        fprintf(stderr, "fs3: %s: %s\n", path, err);
    free(buf);
    return rc;
}

/* Load either a single .fs3 stream file or an fsc container directory
 * (manifest.tsv, header `fsc 2`; legacy `fs3c 1` accepted read-only and
 * reported). "coded" rows are loaded — embeddings included, they are
 * coded tensors now; "dyad"/"i32" side tensors (and legacy "fp32") are
 * declared out of scope for this vehicle and skipped — stated at load. */
void *fs_hook_load(const char *path)
{
    fcs_model *m = calloc(1, sizeof *m);
    if (!m)
        return NULL;
    m->t = calloc(FCS_MAX_TENSORS, sizeof *m->t);
    if (!m->t) {
        free(m);
        return NULL;
    }
    char mpath[1024];
    snprintf(mpath, sizeof mpath, "%s/manifest.tsv", path);
    FILE *mf = fopen(mpath, "r");
    if (!mf) {
        /* single-stream file */
        snprintf(m->t[0].name, FCS_NAME_MAX, "stream");
        if (load_stream_file(path, &m->t[0].s)) {
            free(m->t);
            free(m);
            return NULL;
        }
        m->n = 1;
    } else {
        char line[2048];
        int side_skipped = 0, fp_skipped = 0, legacy = 0;
        if (!fgets(line, sizeof line, mf) ||
            (strncmp(line, "fsc\t2", 5) != 0 &&
             !(legacy = strncmp(line, "fs3c\t1", 6) == 0))) {
            fprintf(stderr, "fs3: %s: not an fsc 2 manifest (nor legacy fs3c 1)\n", mpath);
            fclose(mf);
            free(m->t);
            free(m);
            return NULL;
        }
        if (legacy)
            fprintf(stderr, "fs3: LEGACY container (fs3c 1, fp32 sidecars) — "
                    "read-only support; new artifacts are fsc 2 with no fp32\n");
        int have_prov = 0;
        while (fgets(line, sizeof line, mf)) {
            char kind[16], name[FCS_NAME_MAX], rel[512];
            if (sscanf(line, "%15[^\t]\t%95[^\t]\t%511[^\t]",
                       kind, name, rel) < 1)
                continue;
            if (!strcmp(kind, "attn")) {
                fprintf(stderr, "fs3: container attn record: %s", line);
            } else if (!strcmp(kind, "prov")) {
                have_prov = 1;
                fprintf(stderr, "fs3: container provenance.tsv sha256 %s", name);
            } else if (!strcmp(kind, "dyad") || !strcmp(kind, "i32")) {
                side_skipped++;
            } else if (!strcmp(kind, "fp32")) {
                if (!legacy) {
                    fprintf(stderr, "fs3: %s: fp32 kind is not allowed in an "
                            "fsc 2 container — refusing\n", mpath);
                    fclose(mf);
                    free(m->t);
                    free(m);
                    return NULL;
                }
                fp_skipped++;
            } else if (!strcmp(kind, "coded")) {
                if (m->n >= FCS_MAX_TENSORS)
                    continue;
                char spath[1600];
                snprintf(spath, sizeof spath, "%s/%s", path, rel);
                fcs_tensor *t = &m->t[m->n];
                snprintf(t->name, FCS_NAME_MAX, "%s", name);
                if (load_stream_file(spath, &t->s) == 0)
                    m->n++;
            }
        }
        fclose(mf);
        if (!have_prov)
            fprintf(stderr, "fs3: container carries no provenance record — "
                    "UNATTRIBUTED (pre-2026-08-17 producer)\n");
        if (side_skipped)
            fprintf(stderr, "fs3: %d dyad/i32 side tensors present, "
                    "not executed by this vehicle (no LM graph)\n",
                    side_skipped);
        if (fp_skipped)
            fprintf(stderr, "fs3: %d LEGACY fp32 sidecars present, "
                    "not executed by this vehicle (no LM graph)\n",
                    fp_skipped);
        if (!m->n) {
            fprintf(stderr, "fs3: container held no readable streams\n");
            free(m->t);
            free(m);
            return NULL;
        }
    }
    uint64_t chunks = 0;
    for (unsigned i = 0; i < m->n; i++)
        chunks += (uint64_t)m->t[i].s.n_rows * m->t[i].s.n_chunks;
    fprintf(stderr,
            "fs3: loaded %s: %u coded tensor(s), %llu chunks, class[0]=%s"
            " attn[qk=%u av=%u kv=%u mf=%u] \"%s\"\n",
            path, m->n, (unsigned long long)chunks,
            FCS_CLASSES[m->t[0].s.class_id].name, m->t[0].s.attn_qk,
            m->t[0].s.attn_av, m->t[0].s.attn_kv, m->t[0].s.attn_mf,
            m->t[0].s.attn_note);
    return m;
}

void fs_hook_free(void *h)
{
    fcs_model *m = h;
    if (!m)
        return;
    for (unsigned i = 0; i < m->n; i++)
        fcs_stream_free(&m->t[i].s);
    free(m->t);
    free(m);
}

static uint64_t sm(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

int fs_hook_decode(void *h, const char *prompt,
                   void (*emit)(const char *, void *), void *ud,
                   volatile int *cancel_flag)
{
    fcs_model *m = h;
    if (!m)
        return -1;
    /* deterministic activations from the prompt (integer lattice) */
    uint64_t st0 = 0xF530001ULL;
    for (const char *p = prompt; *p; p++)
        st0 = st0 * 1099511628211ULL ^ (uint8_t)*p;
    long maxtok = 0;
    const char *mt = getenv("FC_MAX_TOKENS");
    if (mt)
        maxtok = atol(mt);
    uint64_t checksum = 0;
    char piece[160];
    /* one emitted piece per TENSOR GEMV sweep — the "token" of this
     * vehicle; every row of every stream is decoded and accumulated */
    for (unsigned ti = 0; ti < m->n; ti++) {
        if (*cancel_flag)
            return 1;
        if (maxtok && ti >= (unsigned long)maxtok)
            break;
        const fcs_stream *s = &m->t[ti].s;
        int32_t (*lad)[FCS_LADDER_LEVELS][4] =
            malloc((size_t)s->n_chunks * sizeof *lad);
        if (!lad)
            return -1;
        uint64_t st = st0 ^ (0x9E37ULL * (ti + 1));
        for (uint32_t c = 0; c < s->n_chunks; c++) {
            int32_t x[4];
            for (int i = 0; i < 4; i++)
                x[i] = (int32_t)(sm(&st) % 2001) - 1000;
            fcs_ladder(x, lad[c], FCS_LADDER_LEVELS);
        }
        uint64_t tsum = 0;
        for (uint32_t r = 0; r < s->n_rows; r++) {
            int64_t acc = 0;
            if (s->ternary) {
                /* ternary tensor-class profile: the same sweep over the
                 * sign-select-add datapath (planes as read, packed); the
                 * flat activation is ladder level 0 of every chunk */
                int32_t *xf = malloc((size_t)s->n_chunks * 4 * sizeof *xf);
                if (!xf) { free(lad); return -1; }
                for (uint32_t c = 0; c < s->n_chunks; c++)
                    for (int i = 0; i < 4; i++) xf[4 * c + i] = lad[c][0][i];
                acc = fcs_trit_row_dot2(fcs_trit_row(s, r, 0),
                                        fcs_trit_row(s, r, 1),
                                        4u * s->n_chunks, xf);
                free(xf);
            } else {
                const fcs_sym *row = s->syms + (size_t)r * s->n_chunks;
                for (uint32_t c = 0; c < s->n_chunks; c++)
                    acc += fcs_chunk_dot2(&row[c], lad[c]);
            }
            tsum = tsum * 1099511628211ULL ^ (uint64_t)acc;
        }
        free(lad);
        checksum = checksum * 1099511628211ULL ^ tsum;
        snprintf(piece, sizeof piece, "%s:%08llx ", m->t[ti].name,
                 (unsigned long long)(tsum & 0xFFFFFFFFULL));
        emit(piece, ud);
    }
    snprintf(piece, sizeof piece, "[fs3 gemv checksum %016llx]",
             (unsigned long long)checksum);
    emit(piece, ud);
    return 0;
}

const char *fs_hook_name(void)
{
    return "spec-v3 fs3 codec vehicle (tensor-GEMV tokens, no LM)";
}

const fc_conformance *fs_hook_conformance(void)
{
    return &fcs_conformance;
}

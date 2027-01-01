/* lm_model.c — container loading, the forward pass, and the run modes.
 *
 * One forward serves every current-line family. What varies is DATA:
 *
 *   dense vs MoE          arch.mlp
 *   full vs sliding       arch.layer_sliding[l], arch.sliding_window
 *   attention sinks       arch.has_sinks
 *   muP scalars           arch.emb_mult / attn_mult / res_mult / logit_scale
 *                         (Llama supplies the identity and 1/sqrt(DH))
 *
 * so a new family is a record, not a branch. See lm.h and DESIGN.md.
 *
 * Everything with a weight matrix goes through fc_gemv: attention q/k/v/o,
 * the dense gate/up/down, EVERY MoE expert, and the shared expert. That
 * is what makes --kernel meaningful for a whole model rather than part of
 * one, and what lets lm_kernel_parity assert bit-identical logits.
 */
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <string.h>

#include "lm.h"
#include "tok.h"

/* ------------------------------------------------------------ types */

typedef struct {
    fcs_stream s;
    fc_trit_mat tm;         /* ternary tensor-class profile: borrowed planes */
    fc_kctx   *k;
    int32_t   *perm;
    float     *bias;
    float     *rscale;      /* [rows] 2^e_r / 2 */
    int        rows, cols;
    int        present;
    void      *gpu;         /* spine per-matrix device cache (perm/rscale/bias) */
    int        dev_probe;   /* 0 unknown, 1 has gemv_batch_dev, -1 none */
} cmat;

typedef struct { cmat gate, up, down; } ffn;

typedef struct {
    float *ln1, *ln2;
    cmat   q, k, v, o;
    float *sinks;           /* [H] from the dyad side tensor (exact), or NULL */
    ffn    mlp;             /* dense path */
    float *router;          /* [n_experts * D] from the dyad side tensor (exact) */
    ffn   *experts;         /* [n_experts] */
    ffn    shared;
} layer;

typedef struct { char kind[8], name[192], rel[256]; long d0, d1; } mentry;

struct lm_model {
    lm_arch          a;
    const fc_kernel *kern;
    const fc_kernel *kern_trit;   /* selected on the first ternary tensor
                                     (FC_KERNEL_TRIT or auto); NULL if the
                                     container has none */
    int              n_ternary;   /* coded tensors on the ternary profile */
    char             dir[4096];

    mentry *ent;
    int     nent;
    int     legacy;         /* fs3c 1 container (fp32 sidecars): read-only support */

    float  *emb, *lm_head, *norm_f;
    layer  *L;

    /* work buffers */
    float   *h, *xn, *qv, *kvv, *vvv, *att, *gbuf, *ubuf, *ff, *sc;
    float   *mlp_out, *exp_out, *rlogits;
    float   *kc, *vc;
    int32_t *xq;
    int64_t *acc;
    int64_t *acc2, *acc3;   /* grouped-decode extra accumulators */
    fc_group *grp;          /* one-sync-per-phase GEMV grouping */
    struct lm_pool *pool;   /* persistent prefill worker pool */
    void *gpu_head;         /* FC_GPU_HEAD=1: device-resident fp32 head */
    void *spine;            /* FC_GPU_SPINE=1: resident batch spine */
    float   *logits;

    lm_tok *tok;

    size_t kernel_bytes;
    long   grid_clip;
    int    agrid_cap;
};

/* ---------------------------------------------------------- manifest */

static const mentry *find_ent(const lm_model *m, const char *name)
{
    for (int i = 0; i < m->nent; i++)
        if (!strcmp(m->ent[i].name, name)) return &m->ent[i];
    return NULL;
}

static float *load_f32(const char *dir, const char *rel, size_t n)
{
    char p[4352];
    snprintf(p, sizeof p, "%s/%s", dir, rel);
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    float *b = malloc(n * sizeof *b);
    size_t got = fread(b, sizeof *b, n, f);
    fclose(f);
    if (got != n) {
        fprintf(stderr, "lm: %s: short read (%zu/%zu)\n", rel, got, n);
        free(b);
        return NULL;
    }
    return b;
}

/* Container kind `dyad` (fsc 2): N little-endian int32 mantissas followed
 * by N int8 exponents; element = m * 2^e. Every value a producer wrote
 * from an f32 is f32-representable, so ldexpf is EXACT here — the fp core
 * reads the same number it did from the fp32 sidecar (no model change).
 * A dyad with |m| >= 2^24 would round; the reader says so once. */
static float *load_dyad_f32(const char *dir, const char *rel, size_t n)
{
    char p[4352];
    snprintf(p, sizeof p, "%s/%s", dir, rel);
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    int32_t *mant = malloc(n * sizeof *mant);
    int8_t  *expo = malloc(n);
    size_t g1 = fread(mant, sizeof *mant, n, f);
    size_t g2 = fread(expo, 1, n, f);
    fclose(f);
    if (g1 != n || g2 != n) {
        fprintf(stderr, "lm: %s: short dyad read (%zu+%zu of %zu)\n", rel, g1, g2, n);
        free(mant); free(expo);
        return NULL;
    }
    float *b = malloc(n * sizeof *b);
    int inexact = 0;
    for (size_t i = 0; i < n; i++) {
        int32_t mv = mant[i];      /* little-endian, like every other raw array here */
        if (mv > (1 << 24) || mv < -(1 << 24)) inexact = 1;
        b[i] = ldexpf((float)mv, expo[i]);
    }
    if (inexact)
        fprintf(stderr, "lm: %s: dyad mantissa beyond 24 bits — the fp core's "
                "f32 read of it is ROUNDED (declared)\n", rel);
    free(mant); free(expo);
    return b;
}

static int32_t *load_i32(const char *dir, const char *rel, size_t n)
{
    char p[4352];
    snprintf(p, sizeof p, "%s/%s", dir, rel);
    FILE *f = fopen(p, "rb");
    if (!f) return NULL;
    int32_t *b = malloc(n * sizeof *b);
    size_t got = fread(b, sizeof *b, n, f);
    fclose(f);
    if (got != n) {
        fprintf(stderr, "lm: %s: short read (%zu/%zu)\n", rel, got, n);
        free(b);
        return NULL;
    }
    return b;
}

/* A side tensor as f32: kind `dyad` (fsc 2, exact) or — LEGACY fs3c 1
 * containers only — kind `fp32`. Never a coded tensor. */
static float *sidecar(const lm_model *m, const char *name, size_t n_expect)
{
    const mentry *e = find_ent(m, name);
    if (!e) return NULL;
    int dyad = !strcmp(e->kind, "dyad");
    if (!dyad && !(m->legacy && !strcmp(e->kind, "fp32"))) return NULL;
    size_t n = (size_t)e->d0 * (e->d1 ? (size_t)e->d1 : 1);
    if (n_expect && n != n_expect) {
        fprintf(stderr, "lm: %s: %zu elements, expected %zu\n", name, n, n_expect);
        return NULL;
    }
    return dyad ? load_dyad_f32(m->dir, e->rel, n) : load_f32(m->dir, e->rel, n);
}

/* Integer bookkeeping (column permutations): kind `i32` (fsc 2), or a
 * LEGACY fp32 array of integers (fs3c 1), cast. n_expect must be given:
 * the manifest dims are checked, not trusted. */
static int32_t *sidecar_i32(const lm_model *m, const char *name, size_t n_expect)
{
    const mentry *e = find_ent(m, name);
    if (!e) return NULL;
    size_t n = (size_t)e->d0 * (e->d1 ? (size_t)e->d1 : 1);
    if (n != n_expect) {
        fprintf(stderr, "lm: %s: %zu elements, expected %zu\n", name, n, n_expect);
        return NULL;
    }
    if (!strcmp(e->kind, "i32")) return load_i32(m->dir, e->rel, n);
    if (m->legacy && !strcmp(e->kind, "fp32")) {
        float *pf = load_f32(m->dir, e->rel, n);
        if (!pf) return NULL;
        int32_t *b = malloc(n * sizeof *b);
        for (size_t i = 0; i < n; i++) b[i] = (int32_t)pf[i];
        free(pf);
        return b;
    }
    return NULL;
}

static int load_stream(const char *dir, const char *rel, fcs_stream *out)
{
    char p[4352];
    snprintf(p, sizeof p, "%s/%s", dir, rel);
    FILE *f = fopen(p, "rb");
    if (!f) return -1;
    fseek(f, 0, SEEK_END);
    long len = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = malloc((size_t)len);
    if (fread(buf, 1, (size_t)len, f) != (size_t)len) { fclose(f); free(buf); return -1; }
    fclose(f);
    char err[256];
    int rc = fcs_read_stream(buf, (size_t)len, out, err, sizeof err);
    free(buf);
    if (rc) fprintf(stderr, "lm: %s: %s\n", rel, err);
    return rc;
}

static int load_cmat(lm_model *m, const char *name, cmat *cm,
                     int rows_expect, int cols_expect, int required)
{
    const mentry *e = find_ent(m, name);
    if (!e || strcmp(e->kind, "coded")) {
        if (required) fprintf(stderr, "lm: missing coded tensor %s\n", name);
        return required ? -1 : 1;
    }
    if (load_stream(m->dir, e->rel, &cm->s)) return -1;
    cm->rows = (int)cm->s.n_rows;
    cm->cols = (int)cm->s.n_chunks * 4;
    if (cm->rows != rows_expect || cm->cols != cols_expect) {
        fprintf(stderr, "lm: %s is %dx%d, the arch record says %dx%d\n",
                name, cm->rows, cm->cols, rows_expect, cols_expect);
        return -1;
    }
    char key[256], err[256];
    snprintf(key, sizeof key, "%s.perm", name);
    cm->perm = sidecar_i32(m, key, (size_t)cm->cols);
    snprintf(key, sizeof key, "%s.bias", name);
    cm->bias = sidecar(m, key, (size_t)cm->rows);
    cm->rscale = malloc((size_t)cm->rows * sizeof *cm->rscale);
    /* Both weight codes hand back the DOUBLED integer product (fs3:
     * 2<V,x>; ternary: sum x(2 t1 + t2)), so one epilogue serves both. */
    for (int r = 0; r < cm->rows; r++) cm->rscale[r] = ldexpf(0.5f, cm->s.e[r]);

    if (cm->s.ternary) {
        /* ternary tensor-class profile (class T1/T2 streams): bound to the
         * ternary kernel, selected once — FC_KERNEL_TRIT or auto within the
         * code; a Hurwitz kernel name is refused, never substituted. */
        if (!m->kern_trit) {
            m->kern_trit = fc_kernel_select_code(FC_CODE_TRIT, NULL, err, sizeof err);
            if (!m->kern_trit) { fprintf(stderr, "lm: %s: %s\n", name, err); return -1; }
        }
        fc_trit_mat_from_stream(&cm->s, &cm->tm);
        cm->k = fc_kctx_new_trit(m->kern_trit, &cm->tm, err, sizeof err);
        if (!cm->k) { fprintf(stderr, "lm: %s: %s\n", name, err); return -1; }
        m->n_ternary++;
    } else {
        cm->k = fc_kctx_new(m->kern, cm->s.syms, cm->s.n_rows, cm->s.n_chunks,
                            err, sizeof err);
        if (!cm->k) { fprintf(stderr, "lm: %s: %s\n", name, err); return -1; }
    }
    m->kernel_bytes += fc_kctx_bytes(cm->k);
    cm->present = 1;
    return 0;
}

/* A coded tensor materialised to fp32: for tables read by INDEX (the
 * embedding, an untied head, the router) the codec buys nothing at serve
 * time. The decode is exact — the same integers the GEMV path uses. */
static float *coded_to_f32(lm_model *m, const char *name,
                           int rows_expect, int cols_expect)
{
    const mentry *e = find_ent(m, name);
    if (!e || strcmp(e->kind, "coded")) return NULL;
    fcs_stream s;
    if (load_stream(m->dir, e->rel, &s)) return NULL;
    int rows = (int)s.n_rows, cols = (int)s.n_chunks * 4;
    if (rows != rows_expect || cols != cols_expect) {
        fprintf(stderr, "lm: coded %s is %dx%d, expected %dx%d\n",
                name, rows, cols, rows_expect, cols_expect);
        fcs_stream_free(&s);
        return NULL;
    }
    char key[256];
    snprintf(key, sizeof key, "%s.perm", name);
    int32_t *pf = sidecar_i32(m, key, (size_t)cols);
    float *out = calloc((size_t)rows * cols, sizeof *out);
    for (int r = 0; r < rows; r++) {
        float rs = ldexpf(0.5f, s.e[r]);
        if (s.ternary) {
            /* ternary profile: doubled value 2 t1 + t2 per weight, exact */
            const uint8_t *p1 = fcs_trit_row(&s, r, 0), *p2 = fcs_trit_row(&s, r, 1);
            for (int j = 0; j < cols; j++) {
                int v2 = 2 * fcs_trit_at(p1, (uint32_t)j)
                       + (p2 ? fcs_trit_at(p2, (uint32_t)j) : 0);
                out[(size_t)r * cols + (pf ? (int)pf[j] : j)] = (float)v2 * rs;
            }
            continue;
        }
        const fcs_sym *row = s.syms + (size_t)r * s.n_chunks;
        for (uint32_t c = 0; c < s.n_chunks; c++) {
            int32_t w[4];
            fc_decode_w(&row[c], w);
            for (int i = 0; i < 4; i++) {
                int j = 4 * (int)c + i;
                out[(size_t)r * cols + (pf ? pf[j] : j)] = (float)w[i] * rs;
            }
        }
    }
    free(pf);
    fcs_stream_free(&s);
    return out;
}

/* A table read by INDEX (embedding, untied head, MoE router): a coded
 * tensor materialised (fsc 2: embeddings ARE coded tensors), else a dyad
 * side tensor (the router), else — legacy fs3c 1 only — an fp32 sidecar. */
static float *table(lm_model *m, const char *name, int rows, int cols)
{
    float *t = coded_to_f32(m, name, rows, cols);
    return t ? t : sidecar(m, name, (size_t)rows * cols);
}

/* ------------------------------------------------------- coded GEMV */

/* Per-vector power-of-two grid quantisation. DECLARED (spec §10): inside
 * the weights-only claim class the conversion of an fp residual into the
 * §8 integer block is stated-fp scope. */
static int grid_quant(lm_model *m, const float *x, int n)
{
    float amax = 0.f;
    for (int i = 0; i < n; i++) { float v = fabsf(x[i]); if (v > amax) amax = v; }
    if (amax == 0.f) return INT32_MIN;
    int e = (int)ceilf(log2f(amax / (float)m->agrid_cap));
    float inv = ldexpf(1.0f, -e);
    for (int i = 0; i < n; i++) {
        long q = lrintf(x[i] * inv);
        if (q >  m->agrid_cap) { q =  m->agrid_cap; m->grid_clip++; }
        if (q < -m->agrid_cap) { q = -m->agrid_cap; m->grid_clip++; }
        m->xq[i] = (int32_t)q;
    }
    return e;
}

static void coded_gemv(lm_model *m, const float *x, cmat *cm, float *y)
{
    int e = grid_quant(m, x, cm->cols);
    if (e == INT32_MIN) {
        for (int r = 0; r < cm->rows; r++) y[r] = cm->bias ? cm->bias[r] : 0.f;
        return;
    }
    /* Read the activation THROUGH the column permutation so the coded
     * frame is honoured exactly; the kernel sees a plain vector. */
    if (cm->perm) {
        int32_t *t = m->xq + cm->cols;
        for (int j = 0; j < cm->cols; j++) t[j] = m->xq[cm->perm[j]];
        fc_gemv(cm->k, t, m->acc);
    } else {
        fc_gemv(cm->k, m->xq, m->acc);
    }
    float xs = ldexpf(1.0f, e);
    for (int r = 0; r < cm->rows; r++) {
        float v = (float)m->acc[r] * cm->rscale[r] * xs;
        y[r] = cm->bias ? v + cm->bias[r] : v;
    }
}

/* Up to three GEMVs on ONE input vector with ONE synchronisation point
 * (q/k/v; gate/up). Exactly coded_gemv's math per matrix — same
 * quantization (once: same x, same cols), same permutation reads, same
 * epilogue order — batched through fc_group so a GPU kernel pays one
 * round trip for the phase instead of one per matrix (CPU kernels run
 * synchronously inside fc_group_gemv; numbers are identical either
 * way, and the whole-graph parity suite checks that, not this
 * comment). */
static void coded_gemv_group(lm_model *m, const float *x, cmat **cms,
                             float **ys, int ncm)
{
    if (!m->grp || ncm > 3) {
        for (int i = 0; i < ncm; i++) coded_gemv(m, x, cms[i], ys[i]);
        return;
    }
    int e = grid_quant(m, x, cms[0]->cols);
    if (e == INT32_MIN) {
        for (int i = 0; i < ncm; i++)
            for (int r = 0; r < cms[i]->rows; r++)
                ys[i][r] = cms[i]->bias ? cms[i]->bias[r] : 0.f;
        return;
    }
    int64_t *accs[3] = { m->acc, m->acc2, m->acc3 };
    for (int i = 0; i < ncm; i++) {
        const int32_t *xv = m->xq;
        if (cms[i]->perm) {
            int32_t *t = m->xq + cms[i]->cols;
            for (int j = 0; j < cms[i]->cols; j++)
                t[j] = m->xq[cms[i]->perm[j]];
            xv = t;                 /* fc_group_gemv copies x out */
        }
        fc_group_gemv(m->grp, cms[i]->k, xv, accs[i]);
    }
    fc_group_sync(m->grp);
    float xs = ldexpf(1.0f, e);
    for (int i = 0; i < ncm; i++) {
        cmat *cm = cms[i];
        for (int r = 0; r < cm->rows; r++) {
            float v = (float)accs[i][r] * cm->rscale[r] * xs;
            ys[i][r] = cm->bias ? v + cm->bias[r] : v;
        }
    }
}

/* -------------------------------------------- fp32 pieces (declared) */

static void rmsnorm(const float *x, const float *g, float *o, int n, float eps)
{
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    float inv = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) o[i] = x[i] * inv * g[i];
}

static void rope(const lm_arch *a, float *vec, int nheads, int pos)
{
    int half = a->DH / 2;
    for (int h = 0; h < nheads; h++) {
        float *v = vec + (size_t)h * a->DH;
        for (int i = 0; i < half; i++) {
            float inv_freq = powf(a->rope_theta, -(float)(2 * i) / (float)a->DH);
            float ang = (float)pos * inv_freq;
            float c = cosf(ang), s = sinf(ang);
            float x = v[i], y = v[i + half];
            v[i]        = x * c - y * s;
            v[i + half] = y * c + x * s;
        }
    }
}

static float silu(float x) { return x / (1.0f + expf(-x)); }

/* --------------------------------------------------------- attention */

/* sc is the caller's score scratch (>= ctx floats): m->sc on the
 * single-threaded paths, a per-thread buffer in threaded prefill —
 * per-position math is identical either way, so the answer is
 * bit-identical for every thread count (the threading contract). */
static void attention_at_sc(lm_model *m, int l, int pos,
                            const float *qv, float *att, float *sc)
{
    const lm_arch *a = &m->a;
    layer *L = &m->L[l];
    int DH = a->DH, KVH = a->KVH, grp = a->H / a->KVH;

    /* Sliding window: keep t > pos - W, i.e. the reference's mask of
     * (i - j) >= W. A layer with no window sees the whole prefix. */
    int lo = 0;
    if (a->sliding_window && a->layer_sliding && a->layer_sliding[l]) {
        lo = pos - a->sliding_window + 1;
        if (lo < 0) lo = 0;
    }

    for (int hh = 0; hh < a->H; hh++) {
        const float *qh = qv + (size_t)hh * DH;
        int kvh = hh / grp;
        float mx = -1e30f;
        for (int t = lo; t <= pos; t++) {
            const float *kr = m->kc + (((size_t)l * a->ctx + t) * KVH + kvh) * DH;
            float s = 0.f;
            for (int i = 0; i < DH; i++) s += qh[i] * kr[i];
            s *= a->attn_mult;              /* muP, or 1/sqrt(DH) for Llama */
            sc[t] = s;
            if (s > mx) mx = s;
        }
        float den = 0.f;
        for (int t = lo; t <= pos; t++) { sc[t] = expf(sc[t] - mx); den += sc[t]; }
        float idn = 1.0f / den;
        float *outh = att + (size_t)hh * DH;
        memset(outh, 0, (size_t)DH * sizeof(float));
        for (int t = lo; t <= pos; t++) {
            const float *vr = m->vc + (((size_t)l * a->ctx + t) * KVH + kvh) * DH;
            float p = sc[t] * idn;
            for (int i = 0; i < DH; i++) outh[i] += p * vr[i];
        }
        if (a->has_sinks && L->sinks) {
            /* Attention-sink scaling, sliding-window: out *= sigmoid(lse - sink_h),
             * with lse the log-sum-exp of the MASKED scores. Computed from
             * the running max and denominator already in hand, so the
             * softmax is not walked twice. */
            float lse = mx + logf(den);
            outh = att + (size_t)hh * DH;
            float g = 1.0f / (1.0f + expf(-(lse - L->sinks[hh])));
            for (int i = 0; i < DH; i++) outh[i] *= g;
        }
    }
}

static void attention_at(lm_model *m, int l, int pos,
                         const float *qv, float *att)
{
    attention_at_sc(m, l, pos, qv, att, m->sc);
}

/* --------------------------------------------------------------- MLP */

static void ffn_apply(lm_model *m, ffn *f, const float *x, float *out, int ffdim)
{
    cmat *gu[2] = { &f->gate, &f->up };
    float *ogu[2] = { m->gbuf, m->ubuf };
    coded_gemv_group(m, x, gu, ogu, 2);
    for (int i = 0; i < ffdim; i++) m->ff[i] = silu(m->gbuf[i]) * m->ubuf[i];
    coded_gemv(m, m->ff, &f->down, out);
}

static void mlp_moe(lm_model *m, int l, const float *x, float *out)
{
    const lm_arch *a = &m->a;
    layer *L = &m->L[l];
    int E = a->n_experts, K = a->top_k, D = a->D;

    for (int e = 0; e < E; e++) {
        const float *w = L->router + (size_t)e * D;
        float s = 0.f;
        for (int i = 0; i < D; i++) s += w[i] * x[i];
        m->rlogits[e] = s;
    }
    /* top-k by selection, then softmax over the SELECTED logits only —
     * the MuPMoe gating order. Softmaxing first and then truncating
     * would give different weights. */
    int idx[64];
    if (K > 64) K = 64;
    for (int i = 0; i < K; i++) {
        int best = -1;
        for (int e = 0; e < E; e++) {
            int taken = 0;
            for (int j = 0; j < i; j++) if (idx[j] == e) { taken = 1; break; }
            if (taken) continue;
            if (best < 0 || m->rlogits[e] > m->rlogits[best]) best = e;
        }
        idx[i] = best;
    }
    float mx = -1e30f;
    for (int i = 0; i < K; i++) if (m->rlogits[idx[i]] > mx) mx = m->rlogits[idx[i]];
    float den = 0.f, gates[64];
    for (int i = 0; i < K; i++) { gates[i] = expf(m->rlogits[idx[i]] - mx); den += gates[i]; }
    for (int i = 0; i < K; i++) gates[i] /= den;

    /* The per-expert result MUST land somewhere other than `out`: the
     * caller passes m->mlp_out as the accumulator, so writing each
     * expert there too would make this `out[j] += gate*out[j]` — every
     * expert scaling the running sum instead of adding to it. That bug
     * is bit-identical under every kernel, so kernel parity cannot see
     * it; the independent reference (tools/ptq/ref_forward.py) is what
     * caught it. */
    memset(out, 0, (size_t)a->D * sizeof *out);
    for (int i = 0; i < K; i++) {
        ffn_apply(m, &L->experts[idx[i]], x, m->exp_out, a->FF);
        for (int j = 0; j < a->D; j++) out[j] += gates[i] * m->exp_out[j];
    }
    if (a->shared_ff > 0 && L->shared.gate.present) {
        ffn_apply(m, &L->shared, x, m->exp_out, a->shared_ff);
        for (int j = 0; j < a->D; j++) out[j] += m->exp_out[j];
    }
}

/* ----------------------------------------------------------- forward */

static double now_s(void);

/* FC_PREFILL_PROF=1: accumulate per-phase wall across the whole
 * prefill and print greppable "PREFILL-PROF phase=... s=..." lines —
 * the lever after the next is chosen by THIS split, not by guesses
 * (2026-09-06: the pinned-staging guess bought 1%). */
enum { PF_NORM, PF_QKV, PF_ROPEKV, PF_ATTN, PF_O, PF_RES, PF_MLP,
       PF_SILU, PF_DOWN, PF_HEAD, PF_N };
static const char *pf_name[PF_N] = {
    "norm", "qkv_batch", "rope_kv", "attention", "o_batch", "residual",
    "gateup_batch", "silu", "down_batch", "head" };
static double pf_acc[PF_N];
static int pf_on(void)
{
    static int v = -1;
    if (v < 0) { const char *e = getenv("FC_PREFILL_PROF"); v = e && *e ? 1 : 0; }
    return v;
}
#define PF(phase, ...) do { \
        if (pf_on()) { double _t0 = now_s(); __VA_ARGS__; \
                       pf_acc[phase] += now_s() - _t0; } \
        else { __VA_ARGS__; } } while (0)
static double pf_dec[PF_N];
static int pf_dec_on(void)
{
    static int v = -1;
    if (v < 0) { const char *e = getenv("FC_DECODE_PROF"); v = e && *e ? 1 : 0; }
    return v;
}
#define PFD(phase, ...) do { \
        if (pf_dec_on()) { double _t0 = now_s(); __VA_ARGS__; \
                           pf_dec[phase] += now_s() - _t0; } \
        else { __VA_ARGS__; } } while (0)
void lm_decode_prof_dump(int ntok)
{
    if (!pf_dec_on()) return;
    double tot = 0;
    for (int i = 0; i < PF_N; i++) tot += pf_dec[i];
    for (int i = 0; i < PF_N; i++)
        fprintf(stderr, "DECODE-PROF ntok=%d phase=%-12s s=%7.3f share=%4.1f%%\n",
                ntok, pf_name[i], pf_dec[i], tot > 0 ? 100 * pf_dec[i] / tot : 0);
    fprintf(stderr, "DECODE-PROF ntok=%d phase=TOTAL-COVERED s=%7.3f\n", ntok, tot);
    memset(pf_dec, 0, sizeof pf_dec);
}

static void pf_dump(int ntok)
{
    if (!pf_on()) return;
    double tot = 0;
    for (int i = 0; i < PF_N; i++) tot += pf_acc[i];
    for (int i = 0; i < PF_N; i++)
        fprintf(stderr, "PREFILL-PROF ntok=%d phase=%-12s s=%7.3f share=%4.1f%%\n",
                ntok, pf_name[i], pf_acc[i], tot > 0 ? 100 * pf_acc[i] / tot : 0);
    fprintf(stderr, "PREFILL-PROF ntok=%d phase=TOTAL-COVERED s=%7.3f\n", ntok, tot);
    memset(pf_acc, 0, sizeof pf_acc);
}

#ifdef FC_CUDA
/* lm_gpu.cu: device fp32 head, bit-exact per-row sequential chain */
void *lm_gpu_head_init(const float *w, int V, int D);
void  lm_gpu_head_free(void *h);
int   lm_gpu_head_run(void *h, const float *xn, float *logits,
                      float inv_ls);
void *lm_gpu_spine_new(void);
void  lm_gpu_spine_free(void *p);
void  lm_gpu_spine_matfree(void *mdp);
int   lm_gpu_spine_gemv_batch(void *spv, fc_kctx *kc, const float *X,
                              uint32_t M, uint32_t n, uint32_t rows,
                              const int32_t *perm, const float *rscale,
                              const float *bias, void **mat_cache,
                              float *Y, int fresh,
                              void (*exponent_cb)(const float *, uint32_t,
                                                  float *, float *, void *),
                              void *ud, long *clips_out, int32_t cap);
#endif

/* forward declarations for the decode-side pool/profiler use */
static int prefill_threads(void);
struct lm_pool;
static struct lm_pool *lm_pool_of(lm_model *m);
static void lm_pool_run(struct lm_pool *pl,
                        void (*fn)(void *, int, int), void *ctx);
typedef struct {
    lm_model *m;
    const float *xn; float *logits; float inv_ls;
} head_job;
static void head_pool_run(void *p, int k, int nt);

void lm_forward(lm_model *m, int token, int pos, float *logits)
{
    const lm_arch *a = &m->a;
    int D = a->D, DH = a->DH, KVH = a->KVH;
    float *h = m->h;

    for (int i = 0; i < D; i++)
        h[i] = m->emb[(size_t)token * D + i] * a->emb_mult;

    for (int l = 0; l < a->L; l++) {
        layer *L = &m->L[l];
        PFD(PF_NORM, rmsnorm(h, L->ln1, m->xn, D, a->eps));
        PFD(PF_QKV, {
            cmat *qkv[3] = { &L->q, &L->k, &L->v };
            float *out3[3] = { m->qv, m->kvv, m->vvv };
            coded_gemv_group(m, m->xn, qkv, out3, 3);
        });
        PFD(PF_ROPEKV, {
            rope(a, m->qv, a->H, pos);
            rope(a, m->kvv, KVH, pos);
            memcpy(m->kc + ((size_t)l * a->ctx + pos) * KVH * DH, m->kvv,
                   (size_t)KVH * DH * sizeof(float));
            memcpy(m->vc + ((size_t)l * a->ctx + pos) * KVH * DH, m->vvv,
                   (size_t)KVH * DH * sizeof(float));
        });
        PFD(PF_ATTN, attention_at(m, l, pos, m->qv, m->att));
        PFD(PF_O, coded_gemv(m, m->att, &L->o, m->xn));
        for (int i = 0; i < D; i++) h[i] += a->res_mult * m->xn[i];

        PFD(PF_NORM, rmsnorm(h, L->ln2, m->xn, D, a->eps));
        PFD(PF_MLP, {
            if (a->mlp == LM_MLP_MOE) mlp_moe(m, l, m->xn, m->mlp_out);
            else ffn_apply(m, &L->mlp, m->xn, m->mlp_out, a->FF);
        });
        for (int i = 0; i < D; i++) h[i] += a->res_mult * m->mlp_out[i];
    }
    if (!logits) return;
    rmsnorm(h, m->norm_f, m->xn, D, a->eps);
    float inv_ls = 1.0f / a->logit_scale;
    /* the head is 0.26 GFLOP fp32 per decoded token — thread it via
     * the pool (disjoint vocab rows, per-row fp order unchanged =
     * bit-identical; same body the prefill head uses) */
    PFD(PF_HEAD, {
#ifdef FC_CUDA
        if (m->gpu_head &&
            lm_gpu_head_run(m->gpu_head, m->xn, logits, inv_ls) == 0) {
        } else
#endif
        if (prefill_threads() > 1 && lm_pool_of(m)) {
            head_job j = { m, m->xn, logits, inv_ls };
            lm_pool_run(m->pool, head_pool_run, &j);
        } else {
            for (int t = 0; t < a->V; t++) {
                const float *w = m->lm_head + (size_t)t * D;
                float s = 0.f;
                for (int i = 0; i < D; i++) s += w[i] * m->xn[i];
                logits[t] = s * inv_ls;
            }
        }
    });
}

void lm_reset(lm_model *m)
{
    size_t n = (size_t)m->a.L * m->a.ctx * m->a.KVH * m->a.DH;
    memset(m->kc, 0, n * sizeof(float));
    memset(m->vc, 0, n * sizeof(float));
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* ---------------------------------------------------------- prefill */
/* Batched coded GEMV: M per-token float inputs (X, stride ldx) through
 * ONE kernel batch call (the gemv_batch_rows entry — AMX tiles where
 * available). Token-identical arithmetic to coded_gemv: the SAME
 * per-token grid quantization and exponent, the SAME kernel integers
 * (the batch member's bit-exactness contract, layer T9), the SAME
 * float epilogue per token — so lm_prefill is bit-identical to the
 * lm_forward loop by construction, and lm_prefill_bench asserts it.
 * Falls back to the per-token path when the kernel has no batch entry
 * or refuses (out-of-gate). */
struct epi_ctx {
    cmat *cm; const int64_t *accb; const int *ev;
    float *Y; int ldy; size_t rows;
};

static int prefill_threads(void);
static void lm_parfor(lm_model *, int, size_t,
                      void (*)(void *, size_t, size_t), void *);

static void batch_epilogue_range(void *p, size_t lo, size_t hi)
{
    struct epi_ctx *c = (struct epi_ctx *)p;
    for (size_t t = lo; t < hi; t++) {
        float *y = c->Y + t * (size_t)c->ldy;
        if (c->ev[t] == INT32_MIN) {
            for (size_t r = 0; r < c->rows; r++)
                y[r] = c->cm->bias ? c->cm->bias[r] : 0.f;
            continue;
        }
        float xs = ldexpf(1.0f, c->ev[t]);
        const int64_t *acc = c->accb + t * c->rows;
        for (size_t r = 0; r < c->rows; r++) {
            float v = (float)acc[r] * c->cm->rscale[r] * xs;
            y[r] = c->cm->bias ? v + c->cm->bias[r] : v;
        }
    }
}

#ifdef FC_CUDA
/* the spine's per-token exponent decision — grid_quant's EXPRESSION,
 * same glibc libm on the host, so the grid is bit-identical */
static void spine_exponent_cb(const float *amax, uint32_t M, float *inv,
                              float *xs, void *ud)
{
    lm_model *m = (lm_model *)ud;
    for (uint32_t t = 0; t < M; t++) {
        if (amax[t] == 0.f) { inv[t] = 0.f; xs[t] = 0.f; continue; }
        int e = (int)ceilf(log2f(amax[t] / (float)m->agrid_cap));
        inv[t] = ldexpf(1.0f, -e);
        xs[t] = ldexpf(1.0f, e);
    }
}
#endif

static void coded_gemv_batch(lm_model *m, const float *X, int M, int ldx,
                             cmat *cm, float *Y, int ldy, int fresh)
{
    size_t cols = (size_t)cm->cols, rows = (size_t)cm->rows;
#ifdef FC_CUDA
    /* resident spine: quant/perm/GEMM/epilogue on device, one fp32
     * result download; -1 = no device path or any failure -> the host
     * path below runs unchanged (degrade loudly-equal). Requires the
     * tight layout the spine kernels assume. */
    if (m->spine && !cm->dev_probe)
        cm->dev_probe = fc_gemv_batch_dev(cm->k, NULL, 0, NULL, NULL) == 0
                        ? 1 : -1;
    if (m->spine && cm->dev_probe == 1 &&
        ldx == cm->cols && ldy == cm->rows &&
        lm_gpu_spine_gemv_batch(m->spine, cm->k, X, (uint32_t)M,
                                (uint32_t)cols, (uint32_t)rows, cm->perm,
                                cm->rscale, cm->bias, &cm->gpu, Y, fresh,
                                spine_exponent_cb, m,
                                &m->grid_clip, m->agrid_cap) == 0)
        return;
#else
    (void)fresh;
#endif
    int32_t *xb = NULL;
    int64_t *accb = NULL;
    int *ev = NULL;
    xb = malloc((size_t)M * cols * sizeof *xb);
    accb = malloc((size_t)M * rows * sizeof *accb);
    ev = malloc((size_t)M * sizeof *ev);
    int all_zero_ok = 1;
    if (!xb || !accb || !ev) goto fallback;
    for (int t = 0; t < M; t++) {
        int e = grid_quant(m, X + (size_t)t * ldx, cm->cols);
        ev[t] = e;
        if (e == INT32_MIN) {                    /* all-zero token */
            memset(xb + (size_t)t * cols, 0, cols * sizeof *xb);
            continue;
        }
        all_zero_ok = 0;
        if (cm->perm)
            for (size_t j = 0; j < cols; j++)
                xb[(size_t)t * cols + j] = m->xq[cm->perm[j]];
        else
            memcpy(xb + (size_t)t * cols, m->xq, cols * sizeof *xb);
    }
    (void)all_zero_ok;
    if (fc_gemv_batch_rows(cm->k, xb, (uint32_t)M, accb,
                           0, (uint32_t)rows) != 0)
        goto fallback;
    {
        struct epi_ctx c = { cm, accb, ev, Y, ldy, rows };
        lm_parfor(m, prefill_threads(), (size_t)M, batch_epilogue_range, &c);
    }
    free(xb); free(accb); free(ev);
    return;
fallback:
    free(xb); free(accb); free(ev);
    for (int t = 0; t < M; t++)
        coded_gemv(m, X + (size_t)t * ldx, cm, Y + (size_t)t * ldy);
}

/* Persistent worker pool for the prefill phases (2026-09-06: the
 * spawn-per-phase parfor cost ~10k pthread_create per 512-token
 * prefill — 003's nonmonotone thread curve). Workers park on a
 * condvar; a run posts fn/ctx/n under the lock and workers self-slice
 * by index. The INDEXED form hands (k, nt) to the body so each phase
 * picks its own mapping (contiguous ranges for elementwise, strided
 * for attention's triangular cost). Numbers are mapping-independent —
 * disjoint writes, identical per-element ops (the threading
 * contract); the prefill parity gate asserts it bitwise. */
typedef struct lm_pool {
    pthread_t th[64];
    int nt, generation, stop, remaining;
    pthread_mutex_t mu;
    pthread_cond_t go, done_cv;
    void (*fn)(void *, int, int);
    void *ctx;
} lm_pool;

static void *lm_pool_worker(void *p);

static lm_pool *lm_pool_new(int nt)
{
    if (nt < 2) return NULL;
    if (nt > 64) nt = 64;
    lm_pool *pl = calloc(1, sizeof *pl);
    if (!pl) return NULL;
    pthread_mutex_init(&pl->mu, NULL);
    pthread_cond_init(&pl->go, NULL);
    pthread_cond_init(&pl->done_cv, NULL);
    for (int i = 0; i < nt; i++) {
        /* worker index arrives via a small heap cell */
        struct wk { lm_pool *pl; int i; } *w = malloc(sizeof *w);
        if (!w) break;
        w->pl = pl; w->i = i;
        if (pthread_create(&pl->th[i], NULL, lm_pool_worker, w)) {
            free(w);
            break;
        }
        pl->nt++;
    }
    if (pl->nt < 2) {                   /* pool too small to help */
        pthread_mutex_lock(&pl->mu);
        pl->stop = 1;
        pthread_cond_broadcast(&pl->go);
        pthread_mutex_unlock(&pl->mu);
        for (int i = 0; i < pl->nt; i++) pthread_join(pl->th[i], NULL);
        free(pl);
        return NULL;
    }
    return pl;
}

static void lm_pool_free(lm_pool *pl)
{
    if (!pl) return;
    pthread_mutex_lock(&pl->mu);
    pl->stop = 1;
    pthread_cond_broadcast(&pl->go);
    pthread_mutex_unlock(&pl->mu);
    for (int i = 0; i < pl->nt; i++) pthread_join(pl->th[i], NULL);
    pthread_mutex_destroy(&pl->mu);
    pthread_cond_destroy(&pl->go);
    pthread_cond_destroy(&pl->done_cv);
    free(pl);
}

static void *lm_pool_worker(void *p)
{
    struct wk { lm_pool *pl; int i; } *w = p;
    lm_pool *pl = w->pl;
    int i = w->i;
    free(w);
    int seen = 0;
    for (;;) {
        pthread_mutex_lock(&pl->mu);
        while (!pl->stop && pl->generation == seen)
            pthread_cond_wait(&pl->go, &pl->mu);
        if (pl->stop) { pthread_mutex_unlock(&pl->mu); return NULL; }
        seen = pl->generation;
        void (*fn)(void *, int, int) = pl->fn;
        void *ctx = pl->ctx;
        int nt = pl->nt;
        pthread_mutex_unlock(&pl->mu);
        fn(ctx, i, nt);
        pthread_mutex_lock(&pl->mu);
        if (--pl->remaining == 0) pthread_cond_signal(&pl->done_cv);
        pthread_mutex_unlock(&pl->mu);
    }
}

/* Run fn(ctx, k, nt) for k in [0, nt); returns when all done. */
static void lm_pool_run(lm_pool *pl, void (*fn)(void *, int, int),
                        void *ctx)
{
    pthread_mutex_lock(&pl->mu);
    pl->fn = fn;
    pl->ctx = ctx;
    pl->remaining = pl->nt;
    pl->generation++;
    pthread_cond_broadcast(&pl->go);
    while (pl->remaining != 0)
        pthread_cond_wait(&pl->done_cv, &pl->mu);
    pthread_mutex_unlock(&pl->mu);
}

/* Generic flat-range parallel-for for the prefill's elementwise
 * phases. Disjoint [lo,hi) slices, per-element fp ops identical to
 * the serial loop, so results are thread-count-invariant; the prefill
 * parity gate asserts it bitwise every run. Serial when nthr<=1. */
struct lm_range_disp {
    void (*fn)(void *, size_t, size_t);
    void *ctx;
    size_t n;
};

static void lm_range_disp_run(void *p, int k, int nt)
{
    struct lm_range_disp *d = (struct lm_range_disp *)p;
    size_t lo = d->n * (size_t)k / nt, hi = d->n * (size_t)(k + 1) / nt;
    if (hi > lo) d->fn(d->ctx, lo, hi);
}

static lm_pool *lm_pool_of(lm_model *m);   /* lazy, sized once */

static void lm_parfor(lm_model *m, int nthr, size_t n,
                      void (*fn)(void *, size_t, size_t), void *ctx)
{
    lm_pool *pl = nthr > 1 ? lm_pool_of(m) : NULL;
    if (!pl || n < 2) { if (n) fn(ctx, 0, n); return; }
    struct lm_range_disp d = { fn, ctx, n };
    lm_pool_run(pl, lm_range_disp_run, &d);
}

/* --- prefill threading (FC_PREFILL_THREADS, default 1) ---
 *
 * In lm_prefill the KV cache for ALL M positions is written before the
 * attention loop runs, so per-token attention is embarrassingly
 * parallel: token t reads kc/vc [0..t] (complete, read-only by then)
 * and writes its own AT slice. Each thread gets its OWN score scratch;
 * per-token fp32 math is byte-identical to the serial path, so the
 * answer cannot depend on the thread count (the threading contract) —
 * and lm_prefill_bench asserts exactly that against the serial loop.
 * The fp32 logits head threads the same way (disjoint vocab rows). */

static int prefill_threads(void)
{
    const char *e = getenv("FC_PREFILL_THREADS");
    int v = e && *e ? atoi(e) : 1;
    if (v < 1) v = 1;
    if (v > 64) v = 64;
    return v;
}

static lm_pool *lm_pool_of(lm_model *m)
{
    if (!m->pool) m->pool = lm_pool_new(prefill_threads());
    return m->pool;
}

/* attention: strided token mapping (cost is triangular in t, so
 * contiguous ranges would load-imbalance ~2x) */
typedef struct {
    lm_model *m; int l, M;
    const float *QV; float *AT; size_t hd;
    float *scb;                     /* nt * ctx score scratch */
} att_job;

static void att_pool_run(void *p, int k, int nt)
{
    att_job *j = (att_job *)p;
    float *sc = j->scb + (size_t)k * j->m->a.ctx;
    for (int t = k; t < j->M; t += nt)
        attention_at_sc(j->m, j->l, t, j->QV + (size_t)t * j->hd,
                        j->AT + (size_t)t * j->hd, sc);
}

static void head_pool_run(void *p, int k, int nt)
{
    head_job *j = (head_job *)p;
    const lm_arch *a = &j->m->a;
    int v0 = (int)((long long)a->V * k / nt);
    int v1 = (int)((long long)a->V * (k + 1) / nt);
    for (int t = v0; t < v1; t++) {
        const float *w = j->m->lm_head + (size_t)t * a->D;
        float s = 0.f;
        for (int i = 0; i < a->D; i++) s += w[i] * j->xn[i];
        j->logits[t] = s * j->inv_ls;
    }
}


/* lm_prefill elementwise phase workers (see lm_parfor note) */
struct silu_ctx { const float *G, *U; float *FB; };
static void silu_range(void *p, size_t lo, size_t hi)
{
    struct silu_ctx *c = (struct silu_ctx *)p;
    for (size_t q = lo; q < hi; q++)
        c->FB[q] = silu(c->G[q]) * c->U[q];
}

struct norm_ctx { const float *H, *g; float *XN; int D; float eps; };
static void norm_range(void *p, size_t lo, size_t hi)
{
    struct norm_ctx *c = (struct norm_ctx *)p;
    for (size_t t = lo; t < hi; t++)
        rmsnorm(c->H + t * (size_t)c->D, c->g, c->XN + t * (size_t)c->D,
                c->D, c->eps);
}

struct res_ctx { float *H; const float *X; float mult; };
static void res_range(void *p, size_t lo, size_t hi)
{
    struct res_ctx *c = (struct res_ctx *)p;
    for (size_t i = lo; i < hi; i++)
        c->H[i] += c->mult * c->X[i];
}

struct ropekv_ctx {
    lm_model *m; const lm_arch *a; int l;
    float *QV, *KV, *VV; size_t hd, kd;
};
static void ropekv_range(void *p, size_t lo, size_t hi)
{
    struct ropekv_ctx *c = (struct ropekv_ctx *)p;
    const lm_arch *a = c->a;
    for (size_t t = lo; t < hi; t++) {
        rope(a, c->QV + t * c->hd, a->H, (int)t);
        rope(a, c->KV + t * c->kd, a->KVH, (int)t);
        memcpy(c->m->kc + ((size_t)c->l * a->ctx + t) * c->kd,
               c->KV + t * c->kd, c->kd * sizeof(float));
        memcpy(c->m->vc + ((size_t)c->l * a->ctx + t) * c->kd,
               c->VV + t * c->kd, c->kd * sizeof(float));
    }
}

/* Prefill positions [0, n_tok): layer-major so the q/k/v/o and dense
 * gate/up/down matmuls run as ONE M=n_tok batch per matrix per layer.
 * Attention stays per token inside the layer (causal, KV built in
 * order — same code as decode); MoE layers run per token (routing is
 * data-dependent). KV cache and (optional) last-token logits are
 * bit-identical to calling lm_forward n_tok times from a reset cache. */
void lm_prefill(lm_model *m, const int *tokens, int n_tok, float *logits)
{
    const lm_arch *a = &m->a;
    int D = a->D, DH = a->DH, KVH = a->KVH, M = n_tok;
    size_t hd = (size_t)a->H * DH, kd = (size_t)KVH * DH;
    int nthr = prefill_threads();
    float *scb = nthr > 1 ? malloc((size_t)nthr * a->ctx * sizeof *scb)
                          : NULL;   /* per-thread score scratch, or serial */
    float *H  = malloc((size_t)M * D * sizeof *H);
    float *XN = malloc((size_t)M * D * sizeof *XN);
    float *QV = malloc((size_t)M * hd * sizeof *QV);
    float *KV = malloc((size_t)M * kd * sizeof *KV);
    float *VV = malloc((size_t)M * kd * sizeof *VV);
    float *AT = malloc((size_t)M * hd * sizeof *AT);
    float *G  = malloc((size_t)M * a->FF * sizeof *G);
    float *U  = malloc((size_t)M * a->FF * sizeof *U);
    float *FB = malloc((size_t)M * a->FF * sizeof *FB);
    float *MO = malloc((size_t)M * D * sizeof *MO);
    if (!H || !XN || !QV || !KV || !VV || !AT || !G || !U || !FB || !MO) {
        free(scb);
        free(H); free(XN); free(QV); free(KV); free(VV); free(AT);
        free(G); free(U); free(FB); free(MO);
        for (int t = 0; t < n_tok; t++)          /* degrade loudly-equal */
            lm_forward(m, tokens[t], t, t == n_tok - 1 ? logits : NULL);
        return;
    }
    for (int t = 0; t < M; t++)
        for (int i = 0; i < D; i++)
            H[(size_t)t * D + i] = m->emb[(size_t)tokens[t] * D + i]
                                   * a->emb_mult;
    for (int l = 0; l < a->L; l++) {
        layer *L = &m->L[l];
        PF(PF_NORM, {
            struct norm_ctx c = { H, L->ln1, XN, D, a->eps };
            lm_parfor(m, nthr, (size_t)M, norm_range, &c);
        });
        PF(PF_QKV, {
            coded_gemv_batch(m, XN, M, D, &L->q, QV, (int)hd, 1);
            coded_gemv_batch(m, XN, M, D, &L->k, KV, (int)kd, 0);
            coded_gemv_batch(m, XN, M, D, &L->v, VV, (int)kd, 0);
        });
        PF(PF_ROPEKV, {
            struct ropekv_ctx c = { m, a, l, QV, KV, VV, hd, kd };
            lm_parfor(m, nthr, (size_t)M, ropekv_range, &c);
        });
        PF(PF_ATTN, {
            if (nthr > 1 && scb && lm_pool_of(m)) {
                att_job j = { m, l, M, QV, AT, hd, scb };
                lm_pool_run(m->pool, att_pool_run, &j);
            } else {
                for (int t = 0; t < M; t++)
                    attention_at(m, l, t, QV + (size_t)t * hd,
                                 AT + (size_t)t * hd);
            }
        });
        PF(PF_O, coded_gemv_batch(m, AT, M, (int)hd, &L->o, XN, D, 1));
        PF(PF_RES, {
            struct res_ctx c = { H, XN, a->res_mult };
            lm_parfor(m, nthr, (size_t)M * D, res_range, &c);
        });
        PF(PF_NORM, {
            struct norm_ctx c = { H, L->ln2, XN, D, a->eps };
            lm_parfor(m, nthr, (size_t)M, norm_range, &c);
        });
        if (a->mlp == LM_MLP_MOE) {
            for (int t = 0; t < M; t++)
                mlp_moe(m, l, XN + (size_t)t * D, MO + (size_t)t * D);
        } else {
            PF(PF_MLP, {
                coded_gemv_batch(m, XN, M, D, &L->mlp.gate, G, a->FF, 1);
                coded_gemv_batch(m, XN, M, D, &L->mlp.up, U, a->FF, 0);
            });
            PF(PF_SILU, {
                struct silu_ctx c = { G, U, FB };
                lm_parfor(m, nthr, (size_t)M * a->FF, silu_range, &c);
            });
            PF(PF_DOWN,
               coded_gemv_batch(m, FB, M, a->FF, &L->mlp.down, MO, D, 1));
        }
        PF(PF_RES, {
            struct res_ctx c = { H, MO, a->res_mult };
            lm_parfor(m, nthr, (size_t)M * D, res_range, &c);
        });
    }
    if (logits) {
        double _h0 = now_s();
        rmsnorm(H + (size_t)(M - 1) * D, m->norm_f, m->xn, D, a->eps);
        float inv_ls = 1.0f / a->logit_scale;
#ifdef FC_CUDA
        if (m->gpu_head &&
            lm_gpu_head_run(m->gpu_head, m->xn, logits, inv_ls) == 0) {
        } else
#endif
        if (nthr > 1 && lm_pool_of(m)) {
            head_job j = { m, m->xn, logits, inv_ls };
            lm_pool_run(m->pool, head_pool_run, &j);
        } else {
            for (int t = 0; t < a->V; t++) {
                const float *w = m->lm_head + (size_t)t * D;
                float s = 0.f;
                for (int i = 0; i < D; i++) s += w[i] * m->xn[i];
                logits[t] = s * inv_ls;
            }
        }
        if (pf_on()) pf_acc[PF_HEAD] += now_s() - _h0;
    }
    pf_dump(n_tok);
    free(scb);
    free(H); free(XN); free(QV); free(KV); free(VV); free(AT);
    free(G); free(U); free(FB); free(MO);
}

/* Parity gate + timing: lm_prefill vs the lm_forward loop on the same
 * synthetic prompt. Logits compared bitwise; the WRITTEN region of the
 * KV cache compared bytewise. A speed line prints only after parity
 * passes — a rate can never come from a wrong answer. */
int lm_prefill_bench(lm_model *m, int ntok, lm_emit emit, void *ud)
{
    const lm_arch *a = &m->a;
    if (ntok > a->ctx) ntok = a->ctx;
    int *toks = malloc((size_t)ntok * sizeof *toks);
    for (int t = 0; t < ntok; t++) toks[t] = t % a->V;
    size_t kd = (size_t)a->KVH * a->DH;
    size_t kv_n = (size_t)a->L * ntok * kd;
    float *ref_log = malloc((size_t)a->V * sizeof *ref_log);
    float *ref_kv = malloc(2 * kv_n * sizeof *ref_kv);
    char buf[512];

    lm_reset(m);
    double t0 = now_s();
    for (int t = 0; t < ntok; t++)
        lm_forward(m, toks[t], t, t == ntok - 1 ? m->logits : NULL);
    double loop_s = now_s() - t0;
    memcpy(ref_log, m->logits, (size_t)a->V * sizeof *ref_log);
    for (int l = 0; l < a->L; l++) {
        memcpy(ref_kv + (size_t)l * ntok * kd,
               m->kc + (size_t)l * a->ctx * kd, (size_t)ntok * kd * 4);
        memcpy(ref_kv + kv_n + (size_t)l * ntok * kd,
               m->vc + (size_t)l * a->ctx * kd, (size_t)ntok * kd * 4);
    }

    lm_reset(m);
    t0 = now_s();
    lm_prefill(m, toks, ntok, m->logits);
    double pre_s = now_s() - t0;

    long bad = 0;
    for (int t = 0; t < a->V; t++)
        if (memcmp(&ref_log[t], &m->logits[t], 4)) bad++;
    for (int l = 0; l < a->L && !bad; l++) {
        if (memcmp(ref_kv + (size_t)l * ntok * kd,
                   m->kc + (size_t)l * a->ctx * kd, (size_t)ntok * kd * 4))
            bad = -(l + 1);
        else if (memcmp(ref_kv + kv_n + (size_t)l * ntok * kd,
                        m->vc + (size_t)l * a->ctx * kd,
                        (size_t)ntok * kd * 4))
            bad = -(l + 1000);
    }
    if (bad) {
        snprintf(buf, sizeof buf, "PREFILL PARITY FAIL (%ld) — no speed "
                 "line; the batched path is wrong, fix it\n", bad);
        emit(buf, ud);
        fputs(buf, stderr);
    } else {
        snprintf(buf, sizeof buf,
                 "PREFILL %d tokens: batched %.3f s (%.1f tok/s), "
                 "lm_forward loop %.3f s (%.1f tok/s), %.2fx — parity "
                 "bit-identical (logits + written KV); kernel %s\n",
                 ntok, pre_s, ntok / pre_s, loop_s, ntok / loop_s,
                 loop_s / pre_s, m->kern->name);
        emit(buf, ud);
        fputs(buf, stderr);
    }
    fflush(stderr);
    free(toks); free(ref_log); free(ref_kv);
    return bad ? 1 : 0;
}

/* -------------------------------------------------------------- load */

static int load_ffn(lm_model *m, ffn *f, const char *prefix, int ffdim,
                    int required)
{
    char k[256];
    int rc;
    snprintf(k, sizeof k, "%s.gate_proj", prefix);
    if ((rc = load_cmat(m, k, &f->gate, ffdim, m->a.D, required))) return rc;
    snprintf(k, sizeof k, "%s.up_proj", prefix);
    if ((rc = load_cmat(m, k, &f->up, ffdim, m->a.D, 1))) return rc;
    snprintf(k, sizeof k, "%s.down_proj", prefix);
    if ((rc = load_cmat(m, k, &f->down, m->a.D, ffdim, 1))) return rc;
    return 0;
}

lm_model *lm_open(const char *dir, const lm_arch *a, const char *kernel,
                  char *err, size_t errlen)
{
    lm_model *m = calloc(1, sizeof *m);
    m->a = *a;
    /* Deep-copy the one field that owns memory. The struct copy above
     * would otherwise alias the caller's layer_sliding buffer, and every
     * caller frees its own lm_arch after lm_open returns — a
     * use-after-free on every sliding-window attention. It only bites the
     * sliding-window family, because that is the only one that allocates the
     * array, which is exactly why the suite check needed a sliding-window fixture
     * to find it. lm_close frees this copy. */
    if (a->layer_sliding && a->L > 0) {
        m->a.layer_sliding = malloc((size_t)a->L);
        memcpy(m->a.layer_sliding, a->layer_sliding, (size_t)a->L);
    }
    snprintf(m->dir, sizeof m->dir, "%s", dir);
    m->agrid_cap = lm_env_i("FC_AGRID", "FS_AGRID", 32767);

    m->kern = fc_kernel_select(kernel, err, errlen);
    if (!m->kern) { free(m); return NULL; }

    char mpath[4200];
    snprintf(mpath, sizeof mpath, "%s/manifest.tsv", dir);
    FILE *f = fopen(mpath, "r");
    if (!f) { snprintf(err, errlen, "no manifest at %s", mpath); free(m); return NULL; }
    m->ent = calloc(65536, sizeof *m->ent);
    char line[1024];
    int have_prov = 0;
    /* Header: `fsc\t2` is the container format (2026-08-17: no floating
     * point in artifacts — kinds coded/dyad/i32/attn/prov). `fs3c\t1` is
     * the LEGACY format (fp32 sidecars), accepted read-only and reported.
     * Anything else is refused: an unknown container is not served. */
    if (!fgets(line, sizeof line, f)) { fclose(f); snprintf(err, errlen, "empty manifest %s", mpath); goto fail; }
    if (!strncmp(line, "fsc\t2", 5)) {
        m->legacy = 0;
    } else if (!strncmp(line, "fs3c\t1", 6)) {
        m->legacy = 1;
        fprintf(stderr, "lm: LEGACY container (fs3c 1, fp32 sidecars) — read-only "
                "support; new artifacts are fsc 2 with no fp32\n");
    } else {
        fclose(f);
        line[strcspn(line, "\n")] = 0;
        snprintf(err, errlen, "unknown container header '%s' (want fsc\t2; fs3c\t1 legacy)", line);
        goto fail;
    }
    while (fgets(line, sizeof line, f)) {
        if (!strncmp(line, "attn\t", 5)) continue;
        if (!strncmp(line, "prov\t", 5)) {
            /* audit item 33: manifest cites the sha256 of provenance.tsv;
             * a loader reports it or says UNATTRIBUTED, never nothing. */
            have_prov = 1;
            fprintf(stderr, "lm: container provenance.tsv sha256 %s", line + 5);
            continue;
        }
        mentry *e = &m->ent[m->nent];
        if (sscanf(line, "%7s\t%191s\t%255s\t%ld\t%ld",
                   e->kind, e->name, e->rel, &e->d0, &e->d1) >= 4) {
            if (!m->legacy && !strcmp(e->kind, "fp32")) {
                fclose(f);
                snprintf(err, errlen, "fsc 2 container carries an fp32 kind (%s) — "
                         "refusing: an fsc 2 artifact holds no floating point", e->name);
                goto fail;
            }
            if (m->nent >= 65535) { fclose(f); snprintf(err, errlen, "manifest too long"); goto fail; }
            m->nent++;
        }
    }
    fclose(f);
    if (!have_prov)
        fprintf(stderr, "lm: container carries no provenance record — "
                "UNATTRIBUTED (synthetic fixture or pre-2026-08-17 producer)\n");

    m->emb = table(m, "embed_tokens", a->V, a->D);
    if (!m->emb) { snprintf(err, errlen, "no embed_tokens"); goto fail; }
    m->lm_head = table(m, "lm_head", a->V, a->D);
    if (!m->lm_head) {
        if (!a->tied) { snprintf(err, errlen,
            "arch record says the head is untied but the container has no "
            "lm_head"); goto fail; }
        m->lm_head = m->emb;
    }
#ifdef FC_CUDA
    m->gpu_head = lm_gpu_head_init(m->lm_head, a->V, a->D);
    /* spine precondition: post-clip |xq| <= agrid_cap must sit inside
     * the kernels' int16 gate, else the host gate could fire where the
     * spine has no check — refuse the spine, loudly */
    m->spine = lm_gpu_spine_new();
    if (m->spine && m->agrid_cap >= FC_X_SAFE_MAX) {
        fprintf(stderr, "lm_gpu: spine DISABLED — agrid_cap %d >= int16 "
                "gate %d (host gate could fire; spine has no check)\n",
                m->agrid_cap, (int)FC_X_SAFE_MAX);
        lm_gpu_spine_free(m->spine);
        m->spine = NULL;
    }
#endif
    m->norm_f = sidecar(m, "norm.weight", (size_t)a->D);
    if (!m->norm_f) { snprintf(err, errlen, "no norm.weight"); goto fail; }

    m->L = calloc((size_t)a->L, sizeof *m->L);
    for (int l = 0; l < a->L; l++) {
        layer *L = &m->L[l];
        char k[256];
        snprintf(k, sizeof k, "layers.%d.input_layernorm.weight", l);
        L->ln1 = sidecar(m, k, (size_t)a->D);
        snprintf(k, sizeof k, "layers.%d.post_attention_layernorm.weight", l);
        L->ln2 = sidecar(m, k, (size_t)a->D);
        if (!L->ln1 || !L->ln2) {
            snprintf(err, errlen, "norms missing at layer %d", l);
            goto fail;
        }
        snprintf(k, sizeof k, "layers.%d.self_attn.q_proj", l);
        if (load_cmat(m, k, &L->q, a->H * a->DH, a->D, 1)) goto failmsg;
        snprintf(k, sizeof k, "layers.%d.self_attn.k_proj", l);
        if (load_cmat(m, k, &L->k, a->KVH * a->DH, a->D, 1)) goto failmsg;
        snprintf(k, sizeof k, "layers.%d.self_attn.v_proj", l);
        if (load_cmat(m, k, &L->v, a->KVH * a->DH, a->D, 1)) goto failmsg;
        snprintf(k, sizeof k, "layers.%d.self_attn.o_proj", l);
        if (load_cmat(m, k, &L->o, a->D, a->H * a->DH, 1)) goto failmsg;

        if (a->has_sinks) {
            snprintf(k, sizeof k, "layers.%d.self_attn.sinks", l);
            L->sinks = sidecar(m, k, (size_t)a->H);
            if (!L->sinks) {
                snprintf(err, errlen,
                         "arch declares attention sinks but layer %d has no "
                         "self_attn.sinks — refusing to serve without them, "
                         "the output scale would be silently wrong", l);
                goto fail;
            }
        }

        if (a->mlp == LM_MLP_DENSE) {
            snprintf(k, sizeof k, "layers.%d.mlp", l);
            if (load_ffn(m, &L->mlp, k, a->FF, 1)) goto failmsg;
        } else {
            snprintf(k, sizeof k, "layers.%d.block_sparse_moe.router", l);
            L->router = table(m, k, a->n_experts, a->D);
            if (!L->router) {
                snprintf(err, errlen, "layer %d: no MoE router (%s)", l, k);
                goto fail;
            }
            L->experts = calloc((size_t)a->n_experts, sizeof *L->experts);
            for (int e = 0; e < a->n_experts; e++) {
                snprintf(k, sizeof k,
                         "layers.%d.block_sparse_moe.experts.%d", l, e);
                if (load_ffn(m, &L->experts[e], k, a->FF, 1)) goto failmsg;
            }
            if (a->shared_ff > 0) {
                snprintf(k, sizeof k, "layers.%d.shared_mlp", l);
                if (load_ffn(m, &L->shared, k, a->shared_ff, 1)) goto failmsg;
            }
        }
    }

    int maxdim = a->D;
    if (a->FF > maxdim) maxdim = a->FF;
    if (a->H * a->DH > maxdim) maxdim = a->H * a->DH;
    if (a->shared_ff > maxdim) maxdim = a->shared_ff;

    m->h   = calloc((size_t)a->D, 4);
    m->xn  = calloc((size_t)maxdim, 4);
    m->qv  = calloc((size_t)a->H * a->DH, 4);
    m->kvv = calloc((size_t)a->KVH * a->DH, 4);
    m->vvv = calloc((size_t)a->KVH * a->DH, 4);
    m->att = calloc((size_t)a->H * a->DH, 4);
    m->gbuf = calloc((size_t)maxdim, 4);
    m->ubuf = calloc((size_t)maxdim, 4);
    m->ff  = calloc((size_t)maxdim, 4);
    m->sc  = calloc((size_t)a->ctx, 4);
    m->mlp_out = calloc((size_t)maxdim, 4);
    m->exp_out = calloc((size_t)maxdim, 4);
    m->rlogits = calloc((size_t)(a->n_experts ? a->n_experts : 1), 4);
    m->kc  = calloc((size_t)a->L * a->ctx * a->KVH * a->DH, 4);
    m->vc  = calloc((size_t)a->L * a->ctx * a->KVH * a->DH, 4);
    m->xq  = calloc((size_t)maxdim * 2, sizeof *m->xq);
    m->acc = calloc((size_t)maxdim, sizeof *m->acc);
    m->acc2 = calloc((size_t)maxdim, sizeof *m->acc2);
    m->acc3 = calloc((size_t)maxdim, sizeof *m->acc3);
    m->grp = fc_group_new();    /* NULL => coded_gemv_group falls back */
    m->logits = calloc((size_t)a->V, 4);

    /* A tokenizer is optional: without one the engines take token ids and
     * say so. Its absence is reported, never disguised as text support. */
    char terr[256];
    m->tok = lm_tok_open(dir, terr, sizeof terr);
    if (m->tok) {
        int miss = lm_tok_missing_bytes(m->tok);
        fprintf(stderr, "lm: tokenizer %s, vocab %d%s\n",
                lm_tok_pattern(m->tok), lm_tok_vocab(m->tok),
                miss ? " (some byte tokens absent; encoding fails loudly if"
                       " one is hit)" : "");
        if (lm_tok_vocab(m->tok) != a->V)
            fprintf(stderr, "lm: WARNING tokenizer vocab %d != model vocab "
                    "%d - ids will not line up\n", lm_tok_vocab(m->tok), a->V);
    } else {
        fprintf(stderr, "lm: no tokenizer (%s); prompts are token ids\n", terr);
    }
    return m;

failmsg:
    snprintf(err, errlen, "container does not match the arch record "
             "(see the message above)");
fail:
    lm_close(m);
    return NULL;
}

static void free_cmat(cmat *c)
{
    if (!c->present) return;
    fc_kctx_free(c->k);
    fcs_stream_free(&c->s);
    free(c->perm); free(c->bias); free(c->rscale);
    memset(c, 0, sizeof *c);
#ifdef FC_CUDA
    lm_gpu_spine_matfree(c->gpu);
    c->gpu = NULL;
#endif
}
static void free_ffn(ffn *f) { free_cmat(&f->gate); free_cmat(&f->up); free_cmat(&f->down); }

void lm_close(lm_model *m)
{
    if (!m) return;
    if (m->L) {
        for (int l = 0; l < m->a.L; l++) {
            layer *L = &m->L[l];
            free(L->ln1); free(L->ln2); free(L->sinks); free(L->router);
            free_cmat(&L->q); free_cmat(&L->k); free_cmat(&L->v); free_cmat(&L->o);
            free_ffn(&L->mlp); free_ffn(&L->shared);
            if (L->experts) {
                for (int e = 0; e < m->a.n_experts; e++) free_ffn(&L->experts[e]);
                free(L->experts);
            }
        }
        free(m->L);
    }
    if (m->lm_head != m->emb) free(m->lm_head);
    free(m->a.layer_sliding);
    free(m->emb); free(m->norm_f); free(m->ent);
    free(m->h); free(m->xn); free(m->qv); free(m->kvv); free(m->vvv);
    free(m->att); free(m->gbuf); free(m->ubuf); free(m->ff); free(m->sc);
    free(m->mlp_out); free(m->exp_out); free(m->rlogits); free(m->kc); free(m->vc);
    free(m->xq); free(m->acc); free(m->logits);
    free(m->acc2); free(m->acc3); fc_group_free(m->grp);
    lm_pool_free(m->pool);
#ifdef FC_CUDA
    lm_gpu_head_free(m->gpu_head);
    lm_gpu_spine_free(m->spine);
#endif
    lm_tok_free(m->tok);
    free(m);
}

const fc_kernel *lm_kernel(const lm_model *m)      { return m->kern; }
const fc_kernel *lm_kernel_trit(const lm_model *m) { return m->kern_trit; }
int              lm_n_ternary(const lm_model *m)   { return m->n_ternary; }
size_t           lm_kernel_bytes(const lm_model *m){ return m->kernel_bytes; }
long             lm_grid_clips(const lm_model *m)  { return m->grid_clip; }
const lm_arch   *lm_model_arch(const lm_model *m)  { return &m->a; }

/* --------------------------------------------------------- rebinding */

static int rebind_cmat(lm_model *m, cmat *c, const fc_kernel *k,
                       char *err, size_t errlen)
{
    (void)m;
    if (!c->present) return 0;
    /* a rebind applies to the tensors of the kernel's weight code; the
     * other code's tensors keep their kernel */
    if ((k->code == FC_CODE_TRIT) != (c->s.ternary != 0)) return 0;
    fc_kctx_free(c->k);
    c->k = c->s.ternary ? fc_kctx_new_trit(k, &c->tm, err, errlen)
                        : fc_kctx_new(k, c->s.syms, c->s.n_rows, c->s.n_chunks,
                                      err, errlen);
    return c->k ? 0 : -1;
}
static int rebind_ffn(lm_model *m, ffn *f, const fc_kernel *k, char *e, size_t n)
{
    return rebind_cmat(m, &f->gate, k, e, n) || rebind_cmat(m, &f->up, k, e, n)
        || rebind_cmat(m, &f->down, k, e, n);
}

int lm_rebind(lm_model *m, const fc_kernel *k, char *err, size_t errlen)
{
    for (int l = 0; l < m->a.L; l++) {
        layer *L = &m->L[l];
        if (rebind_cmat(m, &L->q, k, err, errlen) ||
            rebind_cmat(m, &L->k, k, err, errlen) ||
            rebind_cmat(m, &L->v, k, err, errlen) ||
            rebind_cmat(m, &L->o, k, err, errlen) ||
            rebind_ffn(m, &L->mlp, k, err, errlen) ||
            rebind_ffn(m, &L->shared, k, err, errlen)) return -1;
        for (int e = 0; e < m->a.n_experts; e++)
            if (rebind_ffn(m, &L->experts[e], k, err, errlen)) return -1;
    }
    if (k->code == FC_CODE_TRIT) m->kern_trit = k; else m->kern = k;
    return 0;
}

/* -------------------------------------------------------- run modes */

long lm_kernel_parity(lm_model *m, const char *other, int ntok,
                      lm_emit emit, void *ud)
{
    char err[256], buf[512];
    const fc_kernel *first = m->kern;
    const fc_kernel *k2 = fc_kernel_select(other, err, sizeof err);
    if (!k2 && m->n_ternary) {
        /* a ternary kernel name: parity of the ternary tensors' datapath */
        char err2[256];
        k2 = fc_kernel_select_code(FC_CODE_TRIT, other, err2, sizeof err2);
        if (k2) first = m->kern_trit;
    }
    if (!k2) { fprintf(stderr, "lm: parity: %s\n", err); return -1; }

    float *ref = malloc((size_t)m->a.V * sizeof *ref);
    lm_reset(m);
    for (int p = 0; p < ntok; p++) lm_forward(m, p % m->a.V, p, m->logits);
    memcpy(ref, m->logits, (size_t)m->a.V * sizeof *ref);

    if (lm_rebind(m, k2, err, sizeof err)) {
        fprintf(stderr, "lm: parity: %s\n", err);
        free(ref);
        return -1;
    }
    lm_reset(m);
    for (int p = 0; p < ntok; p++) lm_forward(m, p % m->a.V, p, m->logits);

    long bad = 0;
    for (int t = 0; t < m->a.V; t++)
        if (memcmp(&ref[t], &m->logits[t], sizeof(float))) bad++;
    snprintf(buf, sizeof buf,
             "KERNEL PARITY %s vs %s over %d tokens: %ld/%d logits differ — %s\n",
             first->name, k2->name, ntok, bad, m->a.V, bad ? "FAIL" : "bit-identical");
    emit(buf, ud);
    /* Also on stderr: the bench harness counts token pieces rather than
     * printing them, so an emit-only verdict would be invisible. */
    fputs(buf, stderr);
    fflush(stderr);
    free(ref);
    return bad;
}

int lm_dump_logits(lm_model *m, int ntok, const char *path, lm_emit emit,
                   void *ud)
{
    FILE *f = fopen(path, "wb");
    if (!f) { fprintf(stderr, "lm: cannot write %s\n", path); return -1; }
    lm_reset(m);
    for (int p = 0; p < ntok; p++) {
        lm_forward(m, p % m->a.V, p, m->logits);
        if (fwrite(m->logits, sizeof(float), (size_t)m->a.V, f) != (size_t)m->a.V) {
            fclose(f);
            fprintf(stderr, "lm: short write to %s\n", path);
            return -1;
        }
    }
    fclose(f);
    char buf[512];
    snprintf(buf, sizeof buf,
             "DUMPED %d positions x %d logits (float32) to %s; kernel %s\n",
             ntok, m->a.V, path, m->kern->name);
    emit(buf, ud);
    fputs(buf, stderr);
    fflush(stderr);
    return 0;
}

int lm_eval(lm_model *m, const char *path, lm_emit emit, void *ud)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "lm: cannot open %s\n", path); return -1; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f) / 4;
    fseek(f, 0, SEEK_SET);
    int32_t *ids = malloc((size_t)n * 4);
    if (fread(ids, 4, (size_t)n, f) != (size_t)n) { fclose(f); free(ids); return -1; }
    fclose(f);

    long ctx = m->a.ctx, nwin = n / ctx, done = 0, cnt = 0;
    double tot = 0;
    int sh_i = 0, sh_n = 1;
    const char *sh = getenv("FC_EVAL_SHARD");
    if (!sh) sh = getenv("FS_EVAL_SHARD");
    if (sh) sscanf(sh, "%d/%d", &sh_i, &sh_n);

    for (long w = sh_i; w < nwin; w += sh_n) {
        long s = w * ctx;
        lm_reset(m);
        for (long p = 0; p < ctx; p++) {
            lm_forward(m, ids[s + p], (int)p, p + 1 < ctx ? m->logits : NULL);
            if (p + 1 < ctx) {
                float mx = -1e30f;
                for (int t = 0; t < m->a.V; t++) if (m->logits[t] > mx) mx = m->logits[t];
                double den = 0;
                for (int t = 0; t < m->a.V; t++) den += exp((double)m->logits[t] - mx);
                tot += -((double)m->logits[ids[s + p + 1]] - mx - log(den));
                cnt++;
            }
        }
        done++;
        /* best-to-date, greppable and flushed, as long runs must be */
        fprintf(stderr, "[shard %d/%d window %ld/%ld running nll %.4f]\n",
                sh_i, sh_n, w + 1, nwin, tot / cnt);
        fflush(stderr);
    }
    char buf[320];
    snprintf(buf, sizeof buf,
             "EVAL nll/tok = %.4f over %ld tokens (ctx %ld, %ld windows%s); "
             "grid clips %ld; kernel %s\n",
             cnt ? tot / cnt : 0.0, cnt, ctx, done, sh_n > 1 ? ", SHARD" : "",
             m->grid_clip, m->kern->name);
    emit(buf, ud);
    free(ids);
    return 0;
}

int lm_generate(lm_model *m, const char *prompt, long max_tokens,
                lm_emit emit, void *ud)
{
    int *ids = malloc((size_t)m->a.ctx * sizeof *ids);
    int n = 0;
    int as_text = m->tok != NULL;

    if (as_text) {
        n = lm_tok_encode(m->tok, prompt ? prompt : "", ids, m->a.ctx);
        if (n < 0) {
            fprintf(stderr, "lm: could not encode the prompt\n");
            free(ids);
            return -1;
        }
    } else {
        const char *p = prompt;
        while (p && *p && n < m->a.ctx) {
            char *e;
            long v = strtol(p, &e, 10);
            if (e == p) break;
            ids[n++] = (int)v;
            p = e;
        }
    }
    if (!n) ids[n++] = 0;
    lm_reset(m);
    for (int i = 0; i < n; i++)
        lm_forward(m, ids[i], i, i == n - 1 ? m->logits : NULL);
    int pos = n;
    char buf[32];
    for (long t = 0; t < max_tokens && pos < m->a.ctx; t++) {
        int best = 0;
        for (int v = 1; v < m->a.V; v++) if (m->logits[v] > m->logits[best]) best = v;
        if (as_text) {
            /* Emit the token's raw bytes. A piece can be a fragment of a
             * multi-byte character, so the consumer concatenates rather
             * than treating each piece as complete text. */
            int plen = 0;
            const char *piece = lm_tok_piece(m->tok, best, &plen);
            if (piece && plen < (int)sizeof buf) {
                memcpy(buf, piece, (size_t)plen);
                buf[plen] = 0;
                emit(buf, ud);
            }
        } else {
            snprintf(buf, sizeof buf, "%d ", best);
            emit(buf, ud);
        }
        lm_forward(m, best, pos++, m->logits);
    }
    lm_decode_prof_dump((int)max_tokens);
    free(ids);
    return 0;
}

/* ------------------------------------------------ attention declaration */

void lm_attn_declaration(const lm_model *m, lm_attn_decl *out)
{
    (void)m;
    out->qk = out->av = out->kv = 5;          /* FCS_ATTN_FP32 */
    out->softmax_fp = 1;
    out->mf_covers_attn = 0;
    out->note = "fp32 QK / softmax / AV and fp32 KV cache in the C core (declared, "
                "not covered by the multiplier-free claim). This core has no "
                "coded variant BY CHOICE, not by absence: the section 8 coded "
                "attention of this line lives in the Rust core "
                "(runtime/lm-rs/src/ops.rs AttnCoded over runtime/lm-rs/coded, "
                "select LM_IMPL=rust FC_ATTN=coded); the v2-codebook one in "
                "runtime/engines/moe-swa-v1 + runtime/kernels/feldspar/feldspar_attn.c.";
}

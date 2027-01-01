/* fc_registry.c — kernel registry, selection, and the bound context.
 *
 * Selection policy (DESIGN.md sec 5):
 *   1. an explicit name (FC_KERNEL, --kernel, or the API argument) is
 *      honoured or REFUSED with a reason. Never downgraded silently: a
 *      run that quietly fell back to a different datapath would publish a
 *      conformance record for a kernel that did not execute.
 *   2. "auto" (or no name) picks the highest-ranked available kernel.
 *      Rank order puts the vector dequant kernels first because they are
 *      the fastest; an engine that needs the multiplier_free claim must
 *      ASK for it (FC_KERNEL=lut) rather than hope for it. That is the
 *      spec v4.3+ position: multiplier-free is a claim you make, not a
 *      default you inherit.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fc_gemv.h"

extern const fc_kernel fc_kernel_ref;
extern const fc_kernel fc_kernel_lut;
extern const fc_kernel fc_kernel_dq;
/* ternary tensor-class profile (FC_CODE_TRIT), fc_gemv_trit.c */
extern const fc_kernel fc_kernel_trit_ref;
extern const fc_kernel fc_kernel_trit_sa;
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
extern const fc_kernel fc_kernel_trit_neon;
#endif
extern const fc_kernel fc_kernel_dqx;
extern const fc_kernel fc_kernel_pk;
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
extern const fc_kernel fc_kernel_dq_neon;
extern const fc_kernel fc_kernel_pk_neon;
#endif
#if defined(__AVX2__)
extern const fc_kernel fc_kernel_dq_avx2;
#endif
#if (defined(__AVX512F__) && defined(__AVX512BW__)) || \
    (defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__)))
/* same widened guard as the kernel's TU (fc_gemv_simd.c): the section
 * compiles via per-function target attributes under an -mavx2 baseline,
 * so the extern and the list entry must follow — a narrower guard here
 * made FC_KERNEL=dq-avx512 "unknown" in the very binary that finally
 * contained it (verdict job 1229393). */
extern const fc_kernel fc_kernel_dq_avx512;
#endif
#if defined(__VSX__)
extern const fc_kernel fc_kernel_dq_vsx;
#endif
#if defined(__s390x__) && defined(__VEC__)
extern const fc_kernel fc_kernel_dq_zvec;
#endif
#if defined(FC_METAL)
extern const fc_kernel fc_kernel_dq_metal;
/* fc_kernel_pk_metal is NOT declared: main's fc_gemv_metal.m predates
 * the pk kernel (the layer merge afad87f kept GPU TUs at main's
 * version, union unverified) — referencing it broke the arm64 link.
 * Restore the extern + KERNELS entry when the metal pk port lands. */
#endif
#if defined(FC_CUDA)
extern const fc_kernel fc_kernel_dq_cuda;
extern const fc_kernel fc_kernel_dq_cuda_c16;
extern const fc_kernel fc_kernel_dq_cuda_pk;
extern const fc_kernel fc_kernel_dq_cuda_mma;
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
/* guard matches fc_gemv_amx.c's TU guard exactly (the dq-avx512
 * lesson above: a narrower guard here orphans the kernel) */
extern const fc_kernel fc_kernel_dq_amx;
#endif
#if defined(FC_ACCEL) && defined(__APPLE__) && defined(__aarch64__)
/* guard matches fc_gemv_accel.c's TU guard exactly (same lesson) */
extern const fc_kernel fc_kernel_dq_accel;
#endif

static const fc_kernel *const KERNELS[] = {
    &fc_kernel_ref,
    &fc_kernel_lut,
    &fc_kernel_dq,
    &fc_kernel_dqx,
    &fc_kernel_pk,
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
    &fc_kernel_dq_neon,
    &fc_kernel_pk_neon,
#endif
#if defined(__AVX2__)
    &fc_kernel_dq_avx2,
#endif
#if (defined(__AVX512F__) && defined(__AVX512BW__)) || \
    (defined(__AVX2__) && (defined(__GNUC__) || defined(__clang__)))
    &fc_kernel_dq_avx512,
#endif
#if defined(__VSX__)
    &fc_kernel_dq_vsx,
#endif
#if defined(__s390x__) && defined(__VEC__)
    &fc_kernel_dq_zvec,
#endif
#if defined(FC_METAL)
    &fc_kernel_dq_metal,
#endif
#if defined(FC_CUDA)
    &fc_kernel_dq_cuda,
    &fc_kernel_dq_cuda_c16,
    &fc_kernel_dq_cuda_pk,
    &fc_kernel_dq_cuda_mma,
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    &fc_kernel_dq_amx,
#endif
#if defined(FC_ACCEL) && defined(__APPLE__) && defined(__aarch64__)
    &fc_kernel_dq_accel,
#endif
    /* FC_CODE_TRIT */
    &fc_kernel_trit_ref,
    &fc_kernel_trit_sa,
#if defined(__ARM_NEON) || defined(__ARM_NEON__) || defined(__aarch64__)
    &fc_kernel_trit_neon,
#endif
};

#define N_KERNELS ((int)(sizeof KERNELS / sizeof KERNELS[0]))

int fc_kernel_count(void) { return N_KERNELS; }

const fc_kernel *fc_kernel_at(int i)
{
    return (i >= 0 && i < N_KERNELS) ? KERNELS[i] : NULL;
}

static int kernel_available(const fc_kernel *k)
{
    return k->available ? k->available() : 1;
}

static const char *code_name(fc_code c)
{
    return c == FC_CODE_TRIT ? "ternary (trit planes)" : "Hurwitz (fs3 symbols)";
}

const fc_kernel *fc_kernel_select(const char *name, char *err, size_t errlen)
{
    return fc_kernel_select_code(FC_CODE_HURWITZ, name, err, errlen);
}

const fc_kernel *fc_kernel_select_code(fc_code code, const char *name,
                                       char *err, size_t errlen)
{
    if (!name || !*name)
        name = getenv(code == FC_CODE_TRIT ? "FC_KERNEL_TRIT" : "FC_KERNEL");
    if (name && *name && strcmp(name, "auto")) {
        for (int i = 0; i < N_KERNELS; i++) {
            if (strcmp(KERNELS[i]->name, name)) continue;
            if (KERNELS[i]->code != code) {
                snprintf(err, errlen,
                         "kernel '%s' computes the %s weight code; this matrix "
                         "is %s — refusing to substitute another datapath",
                         name, code_name(KERNELS[i]->code), code_name(code));
                return NULL;
            }
            if (!kernel_available(KERNELS[i])) {
                snprintf(err, errlen,
                         "kernel '%s' is compiled in but this CPU (%s) does "
                         "not support %s — refusing to substitute another "
                         "datapath", name, fc_cpu_name(), KERNELS[i]->isa);
                return NULL;
            }
            return KERNELS[i];
        }
        size_t n = snprintf(err, errlen, "unknown kernel '%s'; this %s build has:",
                            name, fc_cpu_name());
        for (int i = 0; i < N_KERNELS && n < errlen; i++)
            n += snprintf(err + n, errlen - n, " %s%s", KERNELS[i]->name,
                          kernel_available(KERNELS[i]) ? "" : "(unavailable)");
        return NULL;
    }

    const fc_kernel *best = NULL;
    for (int i = 0; i < N_KERNELS; i++)
        if (KERNELS[i]->code == code && kernel_available(KERNELS[i]) &&
            (!best || KERNELS[i]->rank > best->rank))
            best = KERNELS[i];
    if (!best) snprintf(err, errlen, "no %s kernel available on %s",
                        code_name(code), fc_cpu_name());
    return best;
}

const char *fc_kernel_name(const fc_kernel *k) { return k ? k->name : "(none)"; }

fc_code fc_kernel_code_of(const fc_kernel *k)
{
    return k ? k->code : FC_CODE_HURWITZ;
}

void fc_kernel_describe(const fc_kernel *k, char *buf, size_t n)
{
    if (!k) { snprintf(buf, n, "(none)"); return; }
    snprintf(buf, n, "%s/%s (%s; multiplier-free: %s)",
             k->name, k->isa, k->family, k->multiplier_free ? "yes" : "no");
}

/* ---------------------------------------------------------------- kctx */

struct fc_kctx {
    const fc_kernel *k;
    const fcs_sym   *syms;
    fc_trit_mat      trit;          /* FC_CODE_TRIT: the borrowed matrix */
    uint32_t         n_rows, n_chunks;
    void            *state;
    size_t           state_bytes;
    void            *scratch;
    size_t           scratch_bytes;
};

fc_kctx *fc_kctx_new(const fc_kernel *k, const fcs_sym *syms,
                     uint32_t n_rows, uint32_t n_chunks,
                     char *err, size_t errlen)
{
    if (!k) { snprintf(err, errlen, "no kernel"); return NULL; }
    if (k->code != FC_CODE_HURWITZ) {
        snprintf(err, errlen, "kernel '%s' computes the %s weight code; "
                 "fc_kctx_new binds Hurwitz (fs3 symbol) matrices only",
                 k->name, code_name(k->code));
        return NULL;
    }
    fc_kctx *c = calloc(1, sizeof *c);
    if (!c) { snprintf(err, errlen, "out of memory"); return NULL; }
    c->k = k; c->syms = syms; c->n_rows = n_rows; c->n_chunks = n_chunks;

    /* Refuse a ruinous precompute BEFORE allocating it. The dequant
     * family costs ~2 bytes per coded weight; `auto` selects it because
     * it is fastest, so pointing this at a real model would try to
     * allocate tens of GB at load and take the machine down with it.
     * Budget is per matrix, in MiB, via FC_MAX_PRECOMPUTE_MB (0 = no
     * limit). The refusal names the multiplier-free kernel, which has
     * zero precompute — so the answer is always one env var away. */
    if (k->prepare_bytes) {
        const char *cap_s = getenv("FC_MAX_PRECOMPUTE_MB");
        long cap_mb = cap_s ? atol(cap_s) : 1024;
        size_t want = k->prepare_bytes(n_rows, n_chunks);
        if (cap_mb > 0 && want > (size_t)cap_mb * 1024u * 1024u) {
            snprintf(err, errlen,
                     "kernel '%s' would allocate %.1f GiB of decoded weights "
                     "for one %ux%u matrix, over the %ld MiB budget. Use "
                     "FC_KERNEL=lut (multiplier-free, zero precompute), or "
                     "raise FC_MAX_PRECOMPUTE_MB deliberately.",
                     k->name, want / 1073741824.0, n_rows, n_chunks * 4, cap_mb);
            free(c);
            return NULL;
        }
    }

    if (k->prepare) {
        int rc = k->prepare(syms, n_rows, n_chunks, &c->state, &c->state_bytes);
        if (rc) {
            snprintf(err, errlen, "kernel '%s' prepare failed (%d)", k->name, rc);
            free(c);
            return NULL;
        }
    }
    size_t nb = k->scratch_bytes ? k->scratch_bytes(n_rows, n_chunks) : 0;
    c->scratch_bytes = nb;
    if (nb) {
        c->scratch = malloc(nb);
        if (!c->scratch) {
            snprintf(err, errlen, "kernel '%s': scratch alloc %zu failed",
                     k->name, nb);
            if (k->release) k->release(c->state);
            free(c);
            return NULL;
        }
    }
    return c;
}

fc_kctx *fc_kctx_new_trit(const fc_kernel *k, const fc_trit_mat *m,
                          char *err, size_t errlen)
{
    if (!k) { snprintf(err, errlen, "no kernel"); return NULL; }
    if (k->code != FC_CODE_TRIT || !k->gemv_trit) {
        snprintf(err, errlen, "kernel '%s' computes the %s weight code; "
                 "fc_kctx_new_trit binds ternary (trit plane) matrices only",
                 k->name, code_name(k->code));
        return NULL;
    }
    if (m->dmax < 1 || m->dmax > FC_TRIT_MAX_DEPTH) {
        snprintf(err, errlen, "ternary matrix depth %u out of range", m->dmax);
        return NULL;
    }
    fc_kctx *c = calloc(1, sizeof *c);
    if (!c) { snprintf(err, errlen, "out of memory"); return NULL; }
    c->k = k; c->trit = *m; c->n_rows = m->n_rows; c->n_chunks = m->n_chunks;
    if (k->prepare_bytes_trit) {
        const char *cap_s = getenv("FC_MAX_PRECOMPUTE_MB");
        long cap_mb = cap_s ? atol(cap_s) : 1024;
        size_t want = k->prepare_bytes_trit(m);
        if (cap_mb > 0 && want > (size_t)cap_mb * 1024u * 1024u) {
            snprintf(err, errlen,
                     "kernel '%s' would allocate %.1f GiB of unpacked trit "
                     "planes for one %ux%u matrix, over the %ld MiB budget. "
                     "Use FC_KERNEL_TRIT=trit-ref (packed planes, zero "
                     "precompute), or raise FC_MAX_PRECOMPUTE_MB deliberately.",
                     k->name, want / 1073741824.0, m->n_rows, m->n_chunks * 4,
                     cap_mb);
            free(c);
            return NULL;
        }
    }
    if (k->prepare_trit) {
        int rc = k->prepare_trit(m, &c->state, &c->state_bytes);
        if (rc) {
            snprintf(err, errlen, "kernel '%s' prepare failed (%d)", k->name, rc);
            free(c);
            return NULL;
        }
    }
    size_t nb = k->scratch_bytes_trit ? k->scratch_bytes_trit(m) : 0;
    c->scratch_bytes = nb;
    if (nb) {
        c->scratch = malloc(nb);
        if (!c->scratch) {
            snprintf(err, errlen, "kernel '%s': scratch alloc %zu failed",
                     k->name, nb);
            if (k->release) k->release(c->state);
            free(c);
            return NULL;
        }
    }
    return c;
}

fc_code fc_kctx_code(const fc_kctx *c) { return c ? c->k->code : FC_CODE_HURWITZ; }

int fc_trit_mat_from_stream(const fcs_stream *s, fc_trit_mat *m)
{
    memset(m, 0, sizeof *m);
    if (!s->ternary) return -1;
    m->n_rows = s->n_rows; m->n_chunks = s->n_chunks;
    m->dmax = s->trit_dmax; m->row_bytes = s->trit_row_bytes;
    m->depth = s->trit_depth;
    for (unsigned k = 0; k < FC_TRIT_MAX_DEPTH && k < s->trit_dmax; k++) {
        m->plane[k] = s->trit_plane[k];
        m->ord[k] = s->trit_ord[k];
    }
    return 0;
}

void fc_kctx_free(fc_kctx *c)
{
    if (!c) return;
    if (c->k->release) c->k->release(c->state);
    free(c->scratch);
    free(c);
}

size_t fc_kctx_bytes(const fc_kctx *c) { return c ? c->state_bytes : 0; }
const fc_kernel *fc_kctx_kernel(const fc_kctx *c) { return c ? c->k : NULL; }

size_t fc_kctx_scratch_bytes(const fc_kctx *c) { return c ? c->scratch_bytes : 0; }

/* ------------------------------------------------------- grouped GEMV */

#if defined(FC_CUDA)
/* CUDA-side hooks, defined in fc_gemv_cuda.cu. */
void  *fc_cu_stream_new(void);
void   fc_cu_stream_del(void *s);
void   fc_cu_stream_sync(void *s);
void  *fc_cu_pinned_alloc(size_t n);
void   fc_cu_pinned_free(void *p);
#endif

struct fc_group {
    void *stream;                       /* CUDA stream, or NULL */
    int   n;
    struct {
        int64_t *dst;                   /* caller's acc */
        int64_t *apin;                  /* pinned result, async only */
        uint32_t rows;
        int      async;
    } e[FC_GROUP_MAX];
    void  *xpin[FC_GROUP_MAX];
    size_t xcap[FC_GROUP_MAX];
    void  *apin[FC_GROUP_MAX];
    size_t acap[FC_GROUP_MAX];
};

fc_group *fc_group_new(void)
{
    fc_group *g = calloc(1, sizeof *g);
    if (!g) return NULL;
#if defined(FC_CUDA)
    g->stream = fc_cu_stream_new();     /* NULL if no device: sync mode */
#endif
    return g;
}

void fc_group_free(fc_group *g)
{
    if (!g) return;
#if defined(FC_CUDA)
    for (int i = 0; i < FC_GROUP_MAX; i++) {
        if (g->xpin[i]) fc_cu_pinned_free(g->xpin[i]);
        if (g->apin[i]) fc_cu_pinned_free(g->apin[i]);
    }
    if (g->stream) fc_cu_stream_del(g->stream);
#endif
    free(g);
}

int fc_group_gemv(fc_group *g, fc_kctx *c, const int32_t *x, int64_t *acc)
{
    if (!g || g->n >= FC_GROUP_MAX) { fc_gemv(c, x, acc); return 0; }
#if defined(FC_CUDA)
    size_t n = (size_t)c->n_chunks * 4;
    if (g->stream && c->k->gemv_async &&
        fc_absmax(x, n) < FC_X_SAFE_MAX) {
        int i = g->n;
        size_t xb = n * sizeof(int32_t);
        size_t ab = (size_t)c->n_rows * sizeof(int64_t);
        if (g->xcap[i] < xb) {
            if (g->xpin[i]) fc_cu_pinned_free(g->xpin[i]);
            g->xpin[i] = fc_cu_pinned_alloc(xb);
            g->xcap[i] = g->xpin[i] ? xb : 0;
        }
        if (g->acap[i] < ab) {
            if (g->apin[i]) fc_cu_pinned_free(g->apin[i]);
            g->apin[i] = fc_cu_pinned_alloc(ab);
            g->acap[i] = g->apin[i] ? ab : 0;
        }
        if (g->xpin[i] && g->apin[i]) {
            memcpy(g->xpin[i], x, xb);
            if (c->k->gemv_async(c->state, c->n_rows, c->n_chunks,
                                 (const int32_t *)g->xpin[i],
                                 (int64_t *)g->apin[i], g->stream) == 0) {
                g->e[i].dst = acc;
                g->e[i].apin = (int64_t *)g->apin[i];
                g->e[i].rows = c->n_rows;
                g->e[i].async = 1;
                g->n++;
                return 0;
            }
        }
    }
#endif
    /* synchronous fallback: result is already final at sync time */
    fc_gemv(c, x, acc);
    g->e[g->n].dst = acc;
    g->e[g->n].async = 0;
    g->n++;
    return 0;
}

void fc_group_sync(fc_group *g)
{
    if (!g) return;
#if defined(FC_CUDA)
    int any = 0;
    for (int i = 0; i < g->n; i++) any |= g->e[i].async;
    if (any && g->stream) fc_cu_stream_sync(g->stream);
    for (int i = 0; i < g->n; i++)
        if (g->e[i].async)
            memcpy(g->e[i].dst, g->e[i].apin,
                   (size_t)g->e[i].rows * sizeof(int64_t));
#endif
    g->n = 0;
}

/* Portable exact wide reference: direct symbol decode, int64 per-plane
 * accumulation. Valid for |x| <= 2^30 (products <= 2^38, rows < 2^52).
 * This is the fallback that makes fc_gemv_wide correct with EVERY
 * kernel; GPU kernels override it via gemv_wide for speed. */
static void wide_ref(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     uint32_t r0, uint32_t r1,
                     const int32_t *x4, int64_t *acc4)
{
    size_t n = (size_t)n_chunks * 4;
    for (uint32_t r = r0; r < r1; r++) {
        int64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        const fcs_sym *row = syms + (size_t)r * n_chunks;
        for (uint32_t ch = 0; ch < n_chunks; ch++) {
            int32_t w[4];
            fc_decode_w(&row[ch], w);
            for (int i = 0; i < 4; i++) {
                if (!w[i]) continue;
                size_t j = 4u * ch + i;
                a0 += (int64_t)w[i] * x4[j];
                a1 += (int64_t)w[i] * x4[n + j];
                a2 += (int64_t)w[i] * x4[2 * n + j];
                a3 += (int64_t)w[i] * x4[3 * n + j];
            }
        }
        acc4[r] = a0;
        acc4[n_rows + r] = a1;
        acc4[2 * (size_t)n_rows + r] = a2;
        acc4[3 * (size_t)n_rows + r] = a3;
    }
}

void fc_gemv_wide_rows(fc_kctx *c, const int32_t *x4, int64_t *acc4,
                       uint32_t r0, uint32_t r1)
{
    /* int64 row-sum bound: |limb·w| <= 2^30·160 < 2^38, so a row of
     * n = 4·n_chunks elements is exact iff n < 2^25. Refuse loudly
     * beyond it — silently overflowing an "exact" path is the worst
     * failure this layer can have. Real rows are < 2^14 elements. */
    if ((uint64_t)c->n_chunks * 4u >= (1u << 25)) {
        fprintf(stderr, "fc_gemv_wide_rows: row length %u exceeds the "
                "int64 exactness bound (2^25 elements) — REFUSING\n",
                c->n_chunks * 4u);
        abort();
    }
    if (r1 > c->n_rows) r1 = c->n_rows;
    if (r0 >= r1) return;
    if (c->k->gemv_wide_rows &&
        c->k->gemv_wide_rows(c->state, c->n_rows, c->n_chunks, r0, r1,
                             x4, acc4) == 0)
        return;
    if (r0 == 0 && r1 == c->n_rows && c->k->gemv_wide &&
        c->k->gemv_wide(c->state, c->n_rows, c->n_chunks, x4, acc4) == 0)
        return;
    wide_ref(c->syms, c->n_rows, c->n_chunks, r0, r1, x4, acc4);
}

void fc_gemv_wide(fc_kctx *c, const int32_t *x4, int64_t *acc4)
{
    fc_gemv_wide_rows(c, x4, acc4, 0, c->n_rows);
}

int fc_gemv_wide16_rows(fc_kctx *c, const int16_t *xp, uint32_t nplanes,
                        int64_t *acc, uint32_t r0, uint32_t r1)
{
    /* Same refusal as the 31-bit form, for the same reason: the int64
     * per-plane sum is exact iff the row length stays under the bound
     * (products < 2^23, so 2^25 elements keeps sums < 2^48). */
    if ((uint64_t)c->n_chunks * 4u >= (1u << 25)) {
        fprintf(stderr, "fc_gemv_wide16_rows: row length %u exceeds the "
                "int64 exactness bound (2^25 elements) — REFUSING\n",
                c->n_chunks * 4u);
        abort();
    }
    if (r1 > c->n_rows) r1 = c->n_rows;
    if (r0 >= r1) return 0;
    if (c->k->gemv_wide16_rows)
        return c->k->gemv_wide16_rows(c->state, c->n_rows, c->n_chunks,
                                      r0, r1, xp, nplanes, acc);
    return -1;   /* no int16 path: caller falls back to the 31-bit form */
}

int fc_gemv_batch_rows(fc_kctx *c, const int32_t *xb, uint32_t n_tokens,
                       int64_t *acc, uint32_t r0, uint32_t r1)
{
    if (r1 > c->n_rows) r1 = c->n_rows;
    if (r0 >= r1) return 0;
    if (c->k->gemv_batch_rows)
        return c->k->gemv_batch_rows(c->state, c->n_rows, c->n_chunks,
                                     r0, r1, xb, n_tokens, acc);
    return -1;   /* no batch path: caller loops the per-token kernel */
}

int fc_gemv_batch_dev(fc_kctx *c, const int32_t *d_xb, uint32_t n_tokens,
                      int64_t *d_accb, void *stream)
{
    if (!c || !c->k->gemv_batch_dev) return -1;
    return c->k->gemv_batch_dev(c->state, c->n_rows, c->n_chunks,
                                d_xb, n_tokens, d_accb, stream);
}

void fc_gemv(fc_kctx *c, const int32_t *x, int64_t *acc)
{
    fc_gemv_rows(c, x, acc, 0, c->n_rows, NULL);
}

/* Concurrency contract, stated where it is implemented: `state` is only
 * read here, `acc` writes are confined to [r0,r1), and every mutable
 * working buffer lives in `scratch`. So N threads may share one context
 * if and only if their ranges are disjoint and each passes its own
 * scratch. Passing NULL borrows the context's single scratch, which is
 * correct for one thread and a data race for two — hence the explicit
 * parameter rather than an internal thread-local, which would have made
 * the requirement invisible at the call site. */
void fc_gemv_rows(fc_kctx *c, const int32_t *x, int64_t *acc,
                  uint32_t r0, uint32_t r1, void *scratch)
{
    if (r1 > c->n_rows) r1 = c->n_rows;
    if (r0 >= r1) return;
    if (c->k->code == FC_CODE_TRIT)
        c->k->gemv_trit(&c->trit, r0, r1, x, acc, c->state,
                        scratch ? scratch : c->scratch);
    else
        c->k->gemv(c->syms, c->n_rows, c->n_chunks, r0, r1, x, acc, c->state,
                   scratch ? scratch : c->scratch);
}

const char *fc_residency_name(fc_residency r)
{
    switch (r) {
    case FC_RES_IN_REGISTER_DECODE:   return "in-register-decode";
    case FC_RES_LADDER:               return "ladder";
    case FC_RES_MATERIALIZED_DECODED: return "materialized-decoded";
    case FC_RES_MATERIALIZED_PARTIAL: return "materialized-partial";
    default:                          return "UNDECLARED";
    }
}

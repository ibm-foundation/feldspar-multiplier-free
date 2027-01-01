/* fc_gemv_accel.c — dq-accel: exact-in-fp32 limb GEMM on the Apple AMX
 * coprocessor via Accelerate sgemm — the PREFILL/BATCH kernel of the
 * dequant family on Apple silicon (the Hearty line, 2026-09-05).
 * Design: docs/apple-silicon-serving-direction.md lever 5; permission:
 * ledger D-hearty-1 (David: "Exact fp is OK, if verified"); kernel
 * choice from the M3 probe experiment apple-silicon-inference-fb4ab9-001
 * (Accelerate sgemm ~600 GMAC/s at M=512 vs ~210 best-NEON, and it
 * runs on the coprocessor, leaving the NEON pipes free).
 *
 * THE EXACTNESS ARGUMENT (why fp hardware can serve a bit-exact claim):
 * both operands are decomposed into small integer limbs —
 *   w (dq cache, |w| <= 255 by fc_dq range) = w1*2^5 + w0,
 *     w0 in [-16,15], w1 in [-8,8]
 *   x (int16 gate, |x| < 2^15)             = x2*2^12 + x1*2^6 + x0,
 *     x0,x1 in [-32,31], x2 in [-8,8]
 * Every limb product is an integer of magnitude <= 32*16 = 2^9, and a
 * K-length dot's ABSOLUTE sum is < K * 2^9, which this kernel REQUIRES
 * to be < 2^24 (it hands the call back above K = 2^15 elements). Then
 * every partial sum, in any association order, is an integer below the
 * fp32 mantissa limit — no operation ever rounds, so the sgemm result
 * IS the integer, recombined exactly in int64 with shifts
 * {0,5,6,11,12,17} (3 activation x 2 weight limb passes = 6 sgemms).
 *
 * THE VERIFY GATE IS LOAD-BEARING, NOT BELT-AND-SUSPENDERS (Wry's
 * review, 2026-09-05): the analytic bound covers DIRECT-SUMMATION
 * algorithms only. A library GEMM that switched to a Strassen-class
 * algorithm at some shape would form intermediate values outside the
 * operand bounds and could round while still being "fp32". Algorithm
 * choice is shape-dependent, so the gate verifies EVERY block of the
 * first call of every distinct (M, K, rows-block) shape against an
 * int64 reference over the same weights and activations — the shape
 * is recorded as trusted only after the whole call passes — PLUS one
 * synthetic extreme block per new shape (all limbs at their magnitude
 * bounds, expected output closed-form = -K*512 everywhere), which
 * catches magnitude-driven rounding that mild real data would miss
 * (FC_ACCEL_VERIFY=first, the default; =every verifies every call).
 * A mismatch poisons the kernel loudly and the call returns -1, so
 * the caller runs its own exact path — wrong numbers can never leave
 * this file. Do not relax the gate citing the algebra.
 *
 * RULED (David, 2026-09-05 — D-hearty-1 ruling 4): =first is the
 * accepted serving default, AND the assumption underneath it
 * (Accelerate = direct summation at every served shape) is a
 * REGISTERED BAFFLE — experiments/main/baffles.md B1 — with a
 * regime-change sweep action: after any macOS/Accelerate/hardware
 * change, re-run a full workload under FC_ACCEL_VERIFY=every. Any
 * BANKED number from this kernel comes from an =every run; =first
 * serves, it does not certify.
 *
 * SELF-CONTAINED PRECONDITION (Wry's review): the limb split needs
 * |w| <= 255. That bound is a fact of today's format (FC_W_MAX=160,
 * re-measured every T1 run) but this kernel ASSERTS it at prepare()
 * by scanning the dq cache; a matrix violating it serves on the
 * int16 SIMD path instead, loudly, so the exactness argument does
 * not depend on another file's invariant.
 *
 * Structure mirrors dq-amx: batch >= FC_ACCEL_MIN_BATCH (default 32,
 * projected from the probe's crossover, tune when measurement is
 * allowed) runs the coprocessor; smaller batches and per-token gemv
 * run the measured-better int16 SIMD path over the same dq cache — an
 * adaptive bit-exact set, policy = batch size (D-ardent-3 pattern).
 * Residency (spec v4.9): materialized-decoded int16 cache (the dq
 * family's 2 B/weight); the fp32 limb planes are TRANSIENT per-call
 * tiles, never resident.
 *
 * STATUS: compile-checked only, NOT RUN — the T-gate suite on Apple
 * hardware is owed before any number is quoted (laptop runs suspended
 * 2026-09-05, D-hearty-1 amendment).
 */
#include "fc_gemv_int.h"

#if defined(FC_ACCEL) && defined(__APPLE__) && defined(__aarch64__)

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <pthread.h>

#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#include <Accelerate/Accelerate.h>

#define ACCEL_RBLK 512u            /* rows per sgemm block             */
#define ACCEL_KMAX (1u << 15)      /* K * 2^9 < 2^24  =>  K < 2^15     */
#define ACCEL_NSHAPES 64

typedef struct {
    void *dq;                      /* fc_dq_state, owned via fc_dq_*   */
    pthread_mutex_t mu;            /* guards shapes[] / poisoned       */
    struct { uint32_t m, k, rb; } shapes[ACCEL_NSHAPES];
    int nshapes;
    int poisoned;                  /* verify failed once: never serve  */
    int w_ok;                      /* |w| <= 255 asserted at prepare   */
} fc_accel_state;

static int accel_available(void) { return 1; }

static int accel_min_batch(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("FC_ACCEL_MIN_BATCH");
        v = e && *e ? atoi(e) : 32;
        if (v < 1) v = 1;
    }
    return v;
}

/* 1 = verify every call, 0 = first call per shape (default) */
static int accel_verify_every(void) {
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("FC_ACCEL_VERIFY");
        v = e && !strcmp(e, "every") ? 1 : 0;
    }
    return v;
}

static int accel_prepare(const fcs_sym *syms, uint32_t n_rows,
                         uint32_t n_chunks, void **state, size_t *bytes) {
    fc_accel_state *st = calloc(1, sizeof *st);
    if (!st) return -1;
    size_t dq_bytes = 0;
    if (fc_dq_prepare(syms, n_rows, n_chunks, &st->dq, &dq_bytes) != 0) {
        free(st);
        return -1;
    }
    pthread_mutex_init(&st->mu, NULL);

    /* assert the limb split's own precondition (see header): scan the
     * cache once; violation demotes THIS MATRIX to the SIMD path. */
    const fc_dq_state *dq = st->dq;
    size_t nw = (size_t)4 * n_chunks;
    st->w_ok = 1;
    for (uint32_t r = 0; r < n_rows && st->w_ok; r++) {
        const int16_t *wr = dq->w16 + (size_t)r * dq->row_stride;
        for (size_t k = 0; k < nw; k++)
            if (wr[k] > 255 || wr[k] < -255) {
                fprintf(stderr, "dq-accel: |weight| %d exceeds the 255 "
                        "limb bound at (row %u) — the fp32 batch path is "
                        "DISABLED for this matrix (int16 SIMD path serves "
                        "it instead)\n", wr[k], r);
                st->w_ok = 0;
                break;
            }
    }
    *state = st;
    if (bytes) *bytes = dq_bytes + sizeof *st;
    return 0;
}

/* Synthetic extreme block for a NEW shape (see header): every A limb
 * at -32, every B limb at +16 — the worst magnitudes the split can
 * produce. Expected output is closed-form: every element = -(K*512),
 * an integer < 2^24 by the same bound the kernel enforces, so this
 * costs ONE sgemm and no reference GEMM. Returns 0 on pass. */
static int accel_synth_check(uint32_t m, uint32_t k, uint32_t rb) {
    float *a = malloc((size_t)m * k * sizeof(float));
    float *b = malloc((size_t)k * rb * sizeof(float));
    float *c = malloc((size_t)m * rb * sizeof(float));
    if (!a || !b || !c) { free(a); free(b); free(c); return -1; }
    for (size_t i = 0; i < (size_t)m * k; i++) a[i] = -32.0f;
    for (size_t i = 0; i < (size_t)k * rb; i++) b[i] = 16.0f;
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                (int)m, (int)rb, (int)k, 1.0f, a, (int)k, b, (int)rb,
                0.0f, c, (int)rb);
    float want = -(float)((int64_t)k * 512);
    int rc = 0;
    for (size_t i = 0; i < (size_t)m * rb; i++)
        if (c[i] != want) {
            fprintf(stderr, "dq-accel: SYNTHETIC EXTREME CHECK FAIL at "
                    "shape (M=%u,K=%u,RB=%u): %.1f vs %.1f\n",
                    m, k, rb, (double)c[i], (double)want);
            rc = -1;
            break;
        }
    free(a); free(b); free(c);
    return rc;
}

static void accel_release(void *state) {
    fc_accel_state *st = state;
    if (!st) return;
    pthread_mutex_destroy(&st->mu);
    fc_dq_release(st->dq);
    free(st);
}

/* Per-token gemv: the measured-good int16 SIMD path over the dq cache
 * (the probe's M=1 row: the coprocessor loses badly at decode shapes,
 * same verdict as SPR AMX / D-ardent-3). Out-of-gate -> reference. */
static void accel_gemv(const fcs_sym *syms, uint32_t n_rows,
                       uint32_t n_chunks, uint32_t r0, uint32_t r1,
                       const int32_t *x, int64_t *acc, void *state,
                       void *scratch) {
    fc_accel_state *st = state;
    int16_t *x16 = fc_dq_prologue(n_chunks, x, scratch);
    if (!x16) {
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
        return;
    }
    fc_dq_wide16_rows(st->dq, n_rows, n_chunks, r0, r1, x16, 1, acc);
}

/* Small-batch / refused-shape path: loop the int16 SIMD kernel per
 * token (identical to dq-amx's small-batch member). */
static int accel_batch_simd_loop(fc_accel_state *st, uint32_t n_rows,
                                 uint32_t n_chunks, uint32_t r0, uint32_t r1,
                                 const int32_t *xb, uint32_t n_tokens,
                                 int64_t *acc) {
    size_t n = (size_t)4 * n_chunks;
    int16_t *x16 = malloc(n * sizeof(int16_t));
    int64_t *tmp = malloc((size_t)n_rows * sizeof(int64_t));
    if (!x16 || !tmp) { free(x16); free(tmp); return -1; }
    for (uint32_t t = 0; t < n_tokens; t++) {
        for (size_t j = 0; j < n; j++)
            x16[j] = (int16_t)xb[(size_t)t * n + j];
        memset(tmp, 0, (size_t)n_rows * sizeof(int64_t));
        if (fc_dq_wide16_rows(st->dq, n_rows, n_chunks, r0, r1,
                              x16, 1, tmp) != 0) {
            free(x16); free(tmp); return -1;
        }
        for (uint32_t r = r0; r < r1; r++)
            acc[(size_t)t * n_rows + r] = tmp[r];
    }
    free(x16); free(tmp);
    return 0;
}

/* Has this (M, K, rows-block) shape already passed the gate? If not,
 * the CALLER runs the verify and records it on success. */
static int accel_shape_seen(fc_accel_state *st, uint32_t m, uint32_t k,
                            uint32_t rb) {
    int seen = 0;
    pthread_mutex_lock(&st->mu);
    for (int i = 0; i < st->nshapes; i++)
        if (st->shapes[i].m == m && st->shapes[i].k == k
            && st->shapes[i].rb == rb) { seen = 1; break; }
    pthread_mutex_unlock(&st->mu);
    return seen;
}

static void accel_shape_record(fc_accel_state *st, uint32_t m, uint32_t k,
                               uint32_t rb) {
    pthread_mutex_lock(&st->mu);
    if (st->nshapes < ACCEL_NSHAPES) {
        st->shapes[st->nshapes].m = m;
        st->shapes[st->nshapes].k = k;
        st->shapes[st->nshapes].rb = rb;
        st->nshapes++;
        /* greppable, one line per trusted shape: baffle B1's sweep
         * enumerates the served-shape set FROM RUN LOGS via this line
         * (Sleepy's registry review: enumerable, not prose) */
        fprintf(stderr, "dq-accel-shape-trusted: M=%u K=%u RB=%u\n",
                m, k, rb);
    } /* table full: later shapes simply verify every time (safe side) */
    pthread_mutex_unlock(&st->mu);
}

static int accel_gemv_batch_rows(void *state, uint32_t n_rows,
                                 uint32_t n_chunks, uint32_t r0, uint32_t r1,
                                 const int32_t *xb, uint32_t n_tokens,
                                 int64_t *acc) {
    fc_accel_state *st = state;
    const fc_dq_state *dq = st->dq;
    size_t n = (size_t)4 * n_chunks;

    /* int16 gate over the whole batch: any out-of-gate token means the
     * caller must run its own (reference) path — refuse honestly
     * (same contract as dq-amx). */
    for (size_t i = 0; i < (size_t)n_tokens * n; i++)
        if (xb[i] >= FC_X_SAFE_MAX || xb[i] <= -FC_X_SAFE_MAX) return -1;

    if (st->poisoned || !st->w_ok || n_tokens < (uint32_t)accel_min_batch()
        || n >= ACCEL_KMAX) {
        if (n >= ACCEL_KMAX) {
            static int warned = 0;
            if (!warned) {
                warned = 1;
                fprintf(stderr, "dq-accel: K=%zu exceeds the 2^24 "
                        "no-rounding bound (K < %u) — serving this matrix "
                        "on the int16 SIMD path instead\n", n, ACCEL_KMAX);
            }
        }
        return accel_batch_simd_loop(st, n_rows, n_chunks, r0, r1, xb,
                                     n_tokens, acc);
    }

    /* --- activation limb planes (transient, M x K floats x 3) -------- */
    size_t mk = (size_t)n_tokens * n;
    float *xf = malloc(3 * mk * sizeof(float));
    if (!xf) return -1;
    for (size_t i = 0; i < mk; i++) {
        int32_t v = xb[i];
        int32_t x0 = ((v + 32) & 63) - 32;
        int32_t vh = (v - x0) >> 6;
        int32_t x1 = ((vh + 32) & 63) - 32;
        int32_t x2 = (vh - x1) >> 6;
        xf[i]          = (float)x0;
        xf[mk + i]     = (float)x1;
        xf[2 * mk + i] = (float)x2;
    }

    float *bf = malloc(2 * (size_t)n * ACCEL_RBLK * sizeof(float));
    float *cf = malloc((size_t)n_tokens * ACCEL_RBLK * sizeof(float));
    int64_t *blk = malloc((size_t)n_tokens * ACCEL_RBLK * sizeof(int64_t));
    if (!bf || !cf || !blk) {
        free(xf); free(bf); free(cf); free(blk);
        return -1;
    }

    int rc = 0;
    /* Shapes newly verified by THIS call: recorded as trusted only
     * after every block of the call has passed (so "first call
     * compared in full" is literally true — Wry's review finding 3).
     * A call sees at most two distinct row-block shapes (full + tail). */
    struct { uint32_t rb; int synth_done; } newshape[2] = {{0,0},{0,0}};
    int n_new = 0;
    for (uint32_t rb0 = r0; rb0 < r1 && rc == 0; rb0 += ACCEL_RBLK) {
        uint32_t rbn = r1 - rb0 > ACCEL_RBLK ? ACCEL_RBLK : r1 - rb0;

        /* weight limb planes for this row block (transient) */
        float *bf0 = bf, *bf1 = bf + (size_t)n * rbn;
        for (uint32_t c = 0; c < rbn; c++) {
            const int16_t *wr = dq->w16 + (size_t)(rb0 + c) * dq->row_stride;
            for (size_t k = 0; k < n; k++) {
                int32_t w = wr[k];
                int32_t w0 = ((w + 16) & 31) - 16;
                int32_t w1 = (w - w0) >> 5;
                bf0[k * rbn + c] = (float)w0;
                bf1[k * rbn + c] = (float)w1;
            }
        }

        memset(blk, 0, (size_t)n_tokens * rbn * sizeof(int64_t));
        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++) {
                cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                            (int)n_tokens, (int)rbn, (int)n, 1.0f,
                            xf + (size_t)i * mk, (int)n,
                            j ? bf1 : bf0, (int)rbn, 0.0f, cf, (int)rbn);
                int shift = 6 * i + 5 * j;
                for (size_t e = 0; e < (size_t)n_tokens * rbn; e++)
                    blk[e] += ((int64_t)cf[e]) << shift;
            }

        /* --- the load-bearing gate (see header) ---------------------- */
        int unseen = !accel_shape_seen(st, n_tokens, (uint32_t)n, rbn);
        if (accel_verify_every() || unseen) {
            if (unseen) {
                int idx = -1;
                for (int s = 0; s < n_new; s++)
                    if (newshape[s].rb == rbn) idx = s;
                if (idx < 0 && n_new < 2) {
                    idx = n_new++;
                    newshape[idx].rb = rbn;
                    newshape[idx].synth_done = 0;
                }
                if (idx >= 0 && !newshape[idx].synth_done) {
                    if (accel_synth_check(n_tokens, (uint32_t)n, rbn) != 0) {
                        pthread_mutex_lock(&st->mu);
                        st->poisoned = 1;
                        pthread_mutex_unlock(&st->mu);
                        rc = -1;
                        break;
                    }
                    newshape[idx].synth_done = 1;
                }
            }
            for (uint32_t t = 0; t < n_tokens && rc == 0; t++)
                for (uint32_t c = 0; c < rbn; c++) {
                    const int16_t *wr =
                        dq->w16 + (size_t)(rb0 + c) * dq->row_stride;
                    const int32_t *xt = xb + (size_t)t * n;
                    int64_t ref = 0;
                    for (size_t k = 0; k < n; k++)
                        ref += (int64_t)wr[k] * xt[k];
                    if (ref != blk[(size_t)t * rbn + c]) {
                        fprintf(stderr, "dq-accel: VERIFY FAIL at "
                                "(tok %u, row %u): sgemm %lld vs ref %lld "
                                "— POISONING the kernel; caller falls back "
                                "to its exact path\n", t, rb0 + c,
                                (long long)blk[(size_t)t * rbn + c],
                                (long long)ref);
                        pthread_mutex_lock(&st->mu);
                        st->poisoned = 1;
                        pthread_mutex_unlock(&st->mu);
                        rc = -1;
                        break;
                    }
                }
        }

        if (rc == 0)
            for (uint32_t t = 0; t < n_tokens; t++)
                for (uint32_t c = 0; c < rbn; c++)
                    acc[(size_t)t * n_rows + rb0 + c] =
                        blk[(size_t)t * rbn + c];
    }

    /* every block of the call passed: NOW the shapes become trusted */
    if (rc == 0)
        for (int s = 0; s < n_new; s++)
            accel_shape_record(st, n_tokens, (uint32_t)n, newshape[s].rb);

    free(xf); free(bf); free(cf); free(blk);
    return rc;
}

const fc_kernel fc_kernel_dq_accel = {
    .name = "dq-accel",
    .isa = "accelerate-amx",
    .family = "dequant-and-multiply",
    .note = "exact-in-fp32 limb GEMM on the Apple AMX coprocessor "
            "(Accelerate sgemm; 3 act x 2 weight limbs, shifts "
            "0/5/6/11/12/17; no fp op ever rounds by the K*2^9 < 2^24 "
            "bound); PER-SHAPE VERIFY GATE IS LOAD-BEARING "
            "(FC_ACCEL_VERIFY=first|every, D-hearty-1); "
            "batch>=FC_ACCEL_MIN_BATCH(32) on the coprocessor, smaller "
            "batches + per-token gemv on the int16 SIMD path — an "
            "adaptive bit-exact set, policy = batch size",
    .multiplier_free = 0,
    .residency = FC_RES_MATERIALIZED_DECODED,
    .residency_bits = 16,
    .rank = 22,            /* below dq-neon: auto never prefers it; the
                              prefill path asks for it by name */
    .available = accel_available,
    .prepare_bytes = fc_dq_prepare_bytes,
    .prepare = accel_prepare,
    .release = accel_release,
    .scratch_bytes = fc_dq_scratch,
    .gemv = accel_gemv,
    .gemv_batch_rows = accel_gemv_batch_rows,
};

#pragma clang diagnostic pop

#else  /* !FC_ACCEL: keep the TU non-empty under ISO C */
typedef int fc_accel_not_built_on_this_target;
#endif

/* fc_gemv_test.c — the bit-exactness contract for the kernel layer.
 *
 * A kernel choice is only honest if the choice cannot change the answer.
 * This harness is what makes "--kernel dq-avx2 is conformant" a checked
 * statement rather than a claim:
 *
 *   T1  exhaustive symbol enumeration. Every symbol the format can encode
 *       (o 0..3, t 0..1, T 0..4, u 0..23, all digit codes) is decoded to
 *       its explicit integer 4-vector and required to reproduce
 *       fcs_chunk_dot2 exactly on random activations. This is what proves
 *       the dequant family is exact rather than approximate, and it
 *       measures the real |w| bound behind FC_W_MAX.
 *
 *   T2  every registered kernel vs `ref`, int64-identical, on randomised
 *       matrices across all rate classes and shapes.
 *
 *   T3  the range gate. Activations above 2^15 must still be exact —
 *       kernels are required to defer to the int64 reference there, and
 *       this checks they actually do instead of wrapping.
 *
 * Usage: fc_gemv_test [--bench]
 * Exit status 0 = every kernel bit-exact. Anything else must block a
 * commit that touched this directory.
 */
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fc_gemv.h"

/* xorshift64*, so the vectors are identical on every platform — a
 * cross-ISA comparison is worthless if the inputs differ. */
static uint64_t rng_s = 0x9E3779B97F4A7C15ull;
static uint64_t rnd(void)
{
    rng_s ^= rng_s >> 12; rng_s ^= rng_s << 25; rng_s ^= rng_s >> 27;
    return rng_s * 0x2545F4914F6CDD1Dull;
}
static int32_t rnd_range(int32_t lo, int32_t hi)
{
    return lo + (int32_t)(rnd() % (uint64_t)(hi - lo + 1));
}

static int failures;

static void fail(const char *fmt, ...)
{
    va_list ap; va_start(ap, fmt);
    fprintf(stderr, "FAIL: "); vfprintf(stderr, fmt, ap); fprintf(stderr, "\n");
    va_end(ap);
    failures++;
}

/* ------------------------------------------------------------------ T1 */

static int32_t t1_wmax;

static void t1_one(fcs_sym *s)
{
    int32_t w[4];
    fc_decode_w(s, w);
    for (int i = 0; i < 4; i++) {
        int32_t a = w[i] < 0 ? -w[i] : w[i];
        if (a > t1_wmax) t1_wmax = a;
    }
    for (int trial = 0; trial < 4; trial++) {
        int32_t x[4];
        int32_t y[FCS_LADDER_LEVELS][4];
        for (int i = 0; i < 4; i++) x[i] = rnd_range(-32767, 32767);
        fcs_ladder(x, y, FCS_LADDER_LEVELS);
        int64_t want = fcs_chunk_dot2(s, y);
        int64_t got = 0;
        for (int i = 0; i < 4; i++) got += (int64_t)w[i] * x[i];
        if (got != want)
            fail("T1 decode mismatch: zero=%u o=%u t=%u u=%u T=%u "
                 "d=%u,%u,%u,%u  ladder=%lld decoded=%lld",
                 s->zero, s->o, s->t, s->u, s->T,
                 s->d[0], s->d[1], s->d[2], s->d[3],
                 (long long)want, (long long)got);
    }
}

static void t1_exhaustive(void)
{
    fcs_sym s;
    long n = 0;

    memset(&s, 0, sizeof s);
    s.zero = 1;
    t1_one(&s);
    n++;

    for (unsigned o = 0; o < 4; o++)
      for (unsigned t = 0; t < 2; t++)
        for (unsigned T = 0; T <= FCS_MAX_T; T++)
          for (unsigned u = 0; u < 24; u++) {
            unsigned combos = 1;
            for (unsigned k = 0; k < T; k++) combos *= 4;
            for (unsigned cmb = 0; cmb < combos; cmb++) {
                memset(&s, 0, sizeof s);
                s.o = (uint8_t)o; s.t = (uint8_t)t; s.T = (uint8_t)T;
                s.u = (uint8_t)u;
                unsigned v = cmb;
                for (unsigned k = 0; k < T; k++) { s.d[k] = v & 3; v >>= 2; }
                t1_one(&s);
                n++;
            }
          }
    printf("T1 exhaustive symbol decode: %ld symbols, max |w_i| = %d "
           "(FC_W_MAX = %d) — %s\n", n, t1_wmax, FC_W_MAX,
           t1_wmax <= FC_W_MAX ? "in bound" : "OUT OF BOUND");
    if (t1_wmax > FC_W_MAX)
        fail("T1 |w| bound %d exceeds FC_W_MAX %d — the int16 weight "
             "cache would truncate", t1_wmax, FC_W_MAX);
}

/* ------------------------------------------------------------------ T2 */

/* Random coded matrix. Rate class (hence T, and whether the twist bit is
 * free) is constant per ROW, as the format requires. */
static void fill_matrix(fcs_sym *syms, uint32_t rows, uint32_t chunks)
{
    for (uint32_t r = 0; r < rows; r++) {
        unsigned T = (unsigned)rnd_range(0, FCS_MAX_T);
        unsigned twist_free = (rnd() & 1);
        for (uint32_t c = 0; c < chunks; c++) {
            fcs_sym *s = &syms[(size_t)r * chunks + c];
            memset(s, 0, sizeof *s);
            if ((rnd() % 16) == 0) { s->zero = 1; continue; }
            s->o = (uint8_t)rnd_range(0, 3);
            s->t = twist_free ? (uint8_t)(rnd() & 1) : 0;
            s->T = (uint8_t)T;
            s->u = (uint8_t)rnd_range(0, 23);
            for (unsigned k = 0; k < T; k++) s->d[k] = (uint8_t)rnd_range(0, 3);
        }
    }
}

static void compare_all(const char *label, const fcs_sym *syms,
                        uint32_t rows, uint32_t chunks, const int32_t *x)
{
    char err[256];
    int64_t *want = malloc((size_t)rows * sizeof *want);
    int64_t *got  = malloc((size_t)rows * sizeof *got);

    const fc_kernel *ref = fc_kernel_select("ref", err, sizeof err);
    fc_kctx *cref = fc_kctx_new(ref, syms, rows, chunks, err, sizeof err);
    if (!cref) { fail("%s: ref context: %s", label, err); goto out; }
    fc_gemv(cref, x, want);
    fc_kctx_free(cref);

    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (!strcmp(k->name, "ref")) continue;
        if (k->code != FC_CODE_HURWITZ) continue;     /* T5-T7 cover trit */
        if (k->available && !k->available()) {
            printf("  %-10s SKIP (not available on %s)\n", k->name, fc_cpu_name());
            continue;
        }
        fc_kctx *c = fc_kctx_new(k, syms, rows, chunks, err, sizeof err);
        if (!c) { fail("%s/%s: context: %s", label, k->name, err); continue; }
        memset(got, 0xA5, (size_t)rows * sizeof *got);
        fc_gemv(c, x, got);
        uint32_t bad = 0;
        for (uint32_t r = 0; r < rows; r++)
            if (got[r] != want[r]) {
                if (!bad)
                    fail("%s/%s: row %u: ref %lld, got %lld", label, k->name,
                         r, (long long)want[r], (long long)got[r]);
                bad++;
            }
        if (!bad)
            printf("  %-10s ok  (%s, %zu KiB precompute)\n", k->name, k->isa,
                   fc_kctx_bytes(c) / 1024);
        fc_kctx_free(c);
    }
out:
    free(want); free(got);
}

static void t2_random(void)
{
    const struct { uint32_t rows, chunks; } shapes[] = {
        {1, 1}, {3, 7}, {16, 32}, {64, 129}, {257, 64}, {33, 512},
    };
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        uint32_t rows = shapes[i].rows, chunks = shapes[i].chunks;
        fcs_sym *syms = malloc((size_t)rows * chunks * sizeof *syms);
        int32_t *x = malloc((size_t)chunks * 4 * sizeof *x);
        fill_matrix(syms, rows, chunks);
        for (uint32_t j = 0; j < chunks * 4; j++)
            x[j] = rnd_range(-32767, 32767);
        char label[64];
        snprintf(label, sizeof label, "T2 %ux%u", rows, chunks);
        printf("%s (in gate)\n", label);
        compare_all(label, syms, rows, chunks, x);
        free(syms); free(x);
    }
}

/* ------------------------------------------------------------------ T3 */

static void t3_out_of_gate(void)
{
    uint32_t rows = 48, chunks = 96;
    fcs_sym *syms = malloc((size_t)rows * chunks * sizeof *syms);
    int32_t *x = malloc((size_t)chunks * 4 * sizeof *x);
    fill_matrix(syms, rows, chunks);
    for (uint32_t j = 0; j < chunks * 4; j++)
        x[j] = rnd_range(-(1 << 22), 1 << 22);
    printf("T3 %ux%u (activations above the 2^%d gate — kernels must "
           "defer to the int64 reference)\n", rows, chunks, FC_X_SAFE_BITS);
    compare_all("T3", syms, rows, chunks, x);
    free(syms); free(x);
}

/* ------------------------------------------------------------------ T4 */

/* Splitting a GEMV by rows must not change a single accumulator. This is
 * the arithmetic half of the threading contract; the concurrency half
 * (disjoint ranges + per-thread scratch) is checked at the engine level
 * by test_threads.sh. Done here without threads on purpose: if row
 * splitting were not exact, a threading bug and an arithmetic bug would
 * be indistinguishable in the engine test. */
static void t4_row_splits(void)
{
    uint32_t rows = 137, chunks = 73;      /* deliberately not round */
    fcs_sym *syms = malloc((size_t)rows * chunks * sizeof *syms);
    int32_t *x = malloc((size_t)chunks * 4 * sizeof *x);
    int64_t *whole = malloc((size_t)rows * sizeof *whole);
    int64_t *split = malloc((size_t)rows * sizeof *split);
    char err[256];
    fill_matrix(syms, rows, chunks);
    for (uint32_t j = 0; j < chunks * 4; j++) x[j] = rnd_range(-32767, 32767);

    printf("T4 %ux%u row-split equivalence (1, 2, 3, 8, 64 pieces)\n",
           rows, chunks);
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (k->code != FC_CODE_HURWITZ) continue;
        if (k->available && !k->available()) continue;
        fc_kctx *c = fc_kctx_new(k, syms, rows, chunks, err, sizeof err);
        if (!c) { fail("T4 %s: %s", k->name, err); continue; }
        size_t sb = fc_kctx_scratch_bytes(c);
        void *scratch = sb ? malloc(sb) : NULL;
        fc_gemv(c, x, whole);
        int bad = 0;
        const int pieces[] = { 1, 2, 3, 8, 64 };
        for (size_t pi = 0; pi < sizeof pieces / sizeof pieces[0]; pi++) {
            int np = pieces[pi];
            memset(split, 0xA5, (size_t)rows * sizeof *split);
            for (int p = 0; p < np; p++) {
                uint32_t r0 = (uint32_t)((uint64_t)rows * p / np);
                uint32_t r1 = (uint32_t)((uint64_t)rows * (p + 1) / np);
                fc_gemv_rows(c, x, split, r0, r1, scratch);
            }
            for (uint32_t r = 0; r < rows; r++)
                if (split[r] != whole[r]) {
                    if (!bad) fail("T4 %s: %d pieces, row %u: whole %lld "
                                   "split %lld", k->name, np, r,
                                   (long long)whole[r], (long long)split[r]);
                    bad++;
                }
        }
        if (!bad) printf("  %-10s ok\n", k->name);
        free(scratch);
        fc_kctx_free(c);
    }
    free(syms); free(x); free(whole); free(split);
}

/* ------------------------------------------------------------------ T8 */
/* Token-batched path (gemv_batch_rows, the prefill/AMX entry). For
 * every Hurwitz kernel exposing it: batches on BOTH sides of any
 * internal batch-size policy (n_tokens 3 and 20 straddle the dq-amx
 * default of 8) must be int64-identical, token by token, to the
 * per-token ref GEMV; a row-split batch call must equal the whole;
 * and a batch containing one out-of-gate token must be REFUSED (-1),
 * never silently narrowed. */
static void t9_batch(void)
{
    uint32_t rows = 137, chunks = 96;      /* rows not tile-round */
    size_t n = (size_t)chunks * 4;
    const uint32_t tok_counts[2] = {3, 20};
    uint32_t max_t = 20;
    fcs_sym *syms = malloc((size_t)rows * chunks * sizeof *syms);
    int32_t *xb = malloc((size_t)max_t * n * sizeof *xb);
    int64_t *want = malloc((size_t)max_t * rows * sizeof *want);
    int64_t *got = malloc((size_t)max_t * rows * sizeof *got);
    char err[256];
    fill_matrix(syms, rows, chunks);
    for (size_t i = 0; i < (size_t)max_t * n; i++)
        xb[i] = (int32_t)rnd_range(-(FC_X_SAFE_MAX - 1), FC_X_SAFE_MAX - 1);

    const fc_kernel *ref = fc_kernel_select("ref", err, sizeof err);
    fc_kctx *cref = fc_kctx_new(ref, syms, rows, chunks, err, sizeof err);
    if (!cref) { fail("T9: ref context: %s", err); goto out; }
    for (uint32_t t = 0; t < max_t; t++)
        fc_gemv(cref, xb + (size_t)t * n, want + (size_t)t * rows);
    fc_kctx_free(cref);

    printf("T9 %ux%u token-batched path (tokens 3 and 20, row splits, "
           "out-of-gate refusal)\n", rows, chunks);
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (k->code != FC_CODE_HURWITZ) continue;
        if (!k->gemv_batch_rows) continue;
        if (k->available && !k->available()) {
            printf("  %-10s SKIP (not available on %s)\n", k->name,
                   fc_cpu_name());
            continue;
        }
        fc_kctx *c = fc_kctx_new(k, syms, rows, chunks, err, sizeof err);
        if (!c) { fail("T9 %s: %s", k->name, err); continue; }
        int bad = 0;
        for (int ti = 0; ti < 2 && !bad; ti++) {
            uint32_t nt = tok_counts[ti];
            /* whole-range batch */
            memset(got, 0, (size_t)nt * rows * sizeof *got);
            if (fc_gemv_batch_rows(c, xb, nt, got, 0, rows) != 0) {
                fail("T9 %s: batch of %u refused in-gate", k->name, nt);
                bad = 1;
                break;
            }
            for (uint32_t t = 0; t < nt && !bad; t++)
                for (uint32_t r = 0; r < rows; r++)
                    if (got[(size_t)t * rows + r] !=
                        want[(size_t)t * rows + r]) {
                        fail("T9 %s: tokens=%u t=%u row=%u got %lld "
                             "want %lld", k->name, nt, t, r,
                             (long long)got[(size_t)t * rows + r],
                             (long long)want[(size_t)t * rows + r]);
                        bad = 1;
                        break;
                    }
            /* row-split equivalence: [0,53) + [53,rows) */
            if (!bad) {
                memset(got, 0, (size_t)nt * rows * sizeof *got);
                if (fc_gemv_batch_rows(c, xb, nt, got, 0, 53) != 0 ||
                    fc_gemv_batch_rows(c, xb, nt, got, 53, rows) != 0) {
                    fail("T9 %s: split batch refused", k->name);
                    bad = 1;
                }
                for (uint32_t t = 0; t < nt && !bad; t++)
                    for (uint32_t r = 0; r < rows; r++)
                        if (got[(size_t)t * rows + r] !=
                            want[(size_t)t * rows + r]) {
                            fail("T9 %s: split tokens=%u t=%u row=%u",
                                 k->name, nt, t, r);
                            bad = 1;
                            break;
                        }
            }
        }
        /* out-of-gate refusal: poison ONE element of token 1 */
        if (!bad) {
            int32_t save = xb[n + 7];
            xb[n + 7] = FC_X_SAFE_MAX;
            if (fc_gemv_batch_rows(c, xb, 3, got, 0, rows) != -1)
                fail("T9 %s: out-of-gate batch NOT refused", k->name);
            xb[n + 7] = save;
        }
        if (!bad) printf("  %-10s ok\n", k->name);
        fc_kctx_free(c);
    }
out:
    free(syms); free(xb); free(want); free(got);
}

/* ------------------------------------------------------- T5/T6/T7 trit */

/* Ternary tensor-class profile (FC_CODE_TRIT). The definition of the
 * answer is written out here independently of any kernel: acc2 =
 * sum_i x_i (2 t1_i + t2_i) over the UNPACKED trits the test itself drew
 * (the definition is allowed to multiply; the kernels are not).
 *   T5  every trit byte 0..242 decodes to the five trits it was packed
 *       from (packing defined here, decoding by the codec table), and the
 *       243 five-trit tuples map to 243 distinct bytes.
 *   T6  randomised matrices, mixed per-row depth (1/2), adversarial rows
 *       (all +1, all -1, all 0, alternating, lone trit at either end),
 *       in-gate and out-of-gate activations, columns beyond one drain
 *       block: every trit kernel int64-identical to the definition; plus
 *       the cross-code refusals (a Hurwitz kernel never binds a trit
 *       matrix and vice versa).
 *   T7  row-split equivalence for the trit kernels (T4's contract). */

typedef struct {
    fc_trit_mat m;
    uint8_t  *depth;
    uint8_t  *plane[FC_TRIT_MAX_DEPTH];
    uint32_t *ord[FC_TRIT_MAX_DEPTH];
    int8_t   *trit;               /* [rows][2][n_w] unpacked truth */
    uint32_t  rows, n_w;
} trit_fixture;

static uint8_t pack5(const int8_t *t)
{
    return (uint8_t)((t[0]+1) + 3*(t[1]+1) + 9*(t[2]+1) + 27*(t[3]+1)
                     + 81*(t[4]+1));
}

static void trit_fixture_free(trit_fixture *f)
{
    free(f->depth); free(f->trit);
    for (int k = 0; k < FC_TRIT_MAX_DEPTH; k++) { free(f->plane[k]); free(f->ord[k]); }
}

/* Draw NAF strings per weight; rows get depth 1 or 2 (mixed unless
 * force_depth); some rows adversarial. */
static void trit_fixture_make(trit_fixture *f, uint32_t rows, uint32_t chunks,
                              int force_depth)
{
    memset(f, 0, sizeof *f);
    uint32_t n_w = 4 * chunks;
    f->rows = rows; f->n_w = n_w;
    f->depth = malloc(rows);
    f->trit  = calloc((size_t)rows * 2 * n_w, 1);
    uint8_t dmax = 1;
    for (uint32_t r = 0; r < rows; r++) {
        f->depth[r] = force_depth ? (uint8_t)force_depth : (uint8_t)(1 + (rnd() & 1));
        if (f->depth[r] > dmax) dmax = f->depth[r];
        int8_t *t1 = f->trit + ((size_t)r * 2) * n_w, *t2 = t1 + n_w;
        unsigned adv = rows > 8 ? (unsigned)(r % 8) : 7;
        for (uint32_t i = 0; i < n_w; i++) {
            int a, b = 0;
            switch (adv) {
            case 0: a = 1; break;
            case 1: a = -1; break;
            case 2: a = 0; break;
            case 3: a = (i & 1) ? 1 : -1; break;
            case 4: a = (i == 0) ? 1 : 0; break;
            case 5: a = (i == n_w - 1) ? -1 : 0; break;
            default: a = (int)(rnd() % 3) - 1; break;
            }
            if (f->depth[r] == 2) {                  /* NAF: b only where a == 0 */
                if (adv >= 6) b = (a == 0) ? (int)(rnd() % 3) - 1 : 0;
                else b = (a == 0 && (i & 2)) ? -1 : 0;
            }
            t1[i] = (int8_t)a; t2[i] = (int8_t)b;
        }
    }
    uint32_t rb = (n_w + 4) / 5;
    for (unsigned k = 0; k < dmax; k++) {
        uint32_t cnt = 0;
        for (uint32_t r = 0; r < rows; r++) cnt += f->depth[r] > k;
        f->plane[k] = calloc((size_t)cnt * rb + 1, 1);
        f->ord[k] = malloc(rows * sizeof(uint32_t));
        uint32_t o = 0;
        for (uint32_t r = 0; r < rows; r++) {
            if (f->depth[r] <= k) { f->ord[k][r] = FC_TRIT_ABSENT; continue; }
            f->ord[k][r] = o++;
            const int8_t *src = f->trit + ((size_t)r * 2 + k) * n_w;
            uint8_t *dst = f->plane[k] + (size_t)f->ord[k][r] * rb;
            for (uint32_t i = 0; i < n_w; i += 5) {
                int8_t five[5] = {0, 0, 0, 0, 0};
                for (uint32_t j = 0; j < 5 && i + j < n_w; j++) five[j] = src[i + j];
                dst[i / 5] = pack5(five);
            }
        }
    }
    f->m.n_rows = rows; f->m.n_chunks = chunks; f->m.dmax = dmax;
    f->m.row_bytes = rb; f->m.depth = f->depth;
    for (unsigned k = 0; k < FC_TRIT_MAX_DEPTH; k++) {
        f->m.plane[k] = f->plane[k]; f->m.ord[k] = f->ord[k];
    }
}

static void trit_definition(const trit_fixture *f, const int32_t *x, int64_t *acc)
{
    for (uint32_t r = 0; r < f->rows; r++) {
        const int8_t *t1 = f->trit + ((size_t)r * 2) * f->n_w, *t2 = t1 + f->n_w;
        int64_t a = 0;
        for (uint32_t i = 0; i < f->n_w; i++)
            a += (int64_t)x[i] * (2 * t1[i] + t2[i]);
        acc[r] = a;
    }
}

static void t5_trit_bytes(void)
{
    const int8_t (*T)[5] = fcs_trit_table();
    int bad = 0;
    for (int b = 0; b < 243; b++) {
        int8_t t[5];
        for (int j = 0; j < 5; j++) t[j] = T[b][j];
        if (pack5(t) != b) { if (!bad) fail("T5 byte %d does not round-trip", b); bad++; }
        for (int j = 0; j < 5; j++)
            if (t[j] < -1 || t[j] > 1) { fail("T5 byte %d trit %d out of alphabet", b, j); bad++; }
    }
    int seen[243] = {0};
    for (int n = 0; n < 243; n++) {
        int8_t t[5]; int v = n;
        for (int j = 0; j < 5; j++) { t[j] = (int8_t)(v % 3 - 1); v /= 3; }
        seen[pack5(t)]++;
    }
    for (int b = 0; b < 243; b++) if (seen[b] != 1) { fail("T5 byte %d hit %d times", b, seen[b]); bad++; }
    printf("T5 trit packing: 243 bytes x 5 trits round-trip through the codec table%s\n",
           bad ? " — FAIL" : "");
}

static void trit_compare_all(const char *label, trit_fixture *f, const int32_t *x)
{
    char err[256];
    int64_t *want = malloc((size_t)f->rows * sizeof *want);
    int64_t *got  = malloc((size_t)f->rows * sizeof *got);
    trit_definition(f, x, want);
    int n_k = 0;
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (k->code != FC_CODE_TRIT) continue;
        if (k->available && !k->available()) {
            printf("  %-10s SKIP (not available on %s)\n", k->name, fc_cpu_name());
            continue;
        }
        n_k++;
        fc_kctx *c = fc_kctx_new_trit(k, &f->m, err, sizeof err);
        if (!c) { fail("%s/%s: context: %s", label, k->name, err); continue; }
        memset(got, 0xA5, (size_t)f->rows * sizeof *got);
        fc_gemv(c, x, got);
        uint32_t bad = 0;
        for (uint32_t r = 0; r < f->rows; r++)
            if (got[r] != want[r]) {
                if (!bad) fail("%s/%s: row %u: definition %lld, got %lld", label,
                               k->name, r, (long long)want[r], (long long)got[r]);
                bad++;
            }
        if (!bad) printf("  %-10s ok  (%s, %zu KiB precompute)\n", k->name, k->isa,
                         fc_kctx_bytes(c) / 1024);
        fc_kctx_free(c);
    }
    if (n_k < 2) fail("%s: fewer than two trit kernels ran", label);
    /* the refusals are part of the contract */
    const fc_kernel *href = fc_kernel_select("ref", err, sizeof err);
    if (fc_kctx_new_trit(href, &f->m, err, sizeof err))
        fail("%s: a Hurwitz kernel was bound to a trit matrix", label);
    const fc_kernel *tref = fc_kernel_select_code(FC_CODE_TRIT, "trit-ref", err, sizeof err);
    if (!tref) fail("%s: trit-ref not selectable: %s", label, err);
    else if (fc_kctx_new(tref, NULL, 1, 1, err, sizeof err))
        fail("%s: a trit kernel was bound to a Hurwitz matrix", label);
    if (fc_kernel_select_code(FC_CODE_HURWITZ, "trit-ref", err, sizeof err))
        fail("%s: select_code(HURWITZ, trit-ref) did not refuse", label);
    free(want); free(got);
}

static void t6_trit_random(void)
{
    const struct { uint32_t rows, chunks; int depth; } shapes[] = {
        {1, 1, 1}, {1, 1, 2}, {3, 7, 0}, {16, 32, 0}, {64, 129, 0},
        {257, 64, 0}, {33, 512, 0}, {9, 1030, 0} /* > one drain block */,
    };
    for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++) {
        trit_fixture f;
        trit_fixture_make(&f, shapes[i].rows, shapes[i].chunks, shapes[i].depth);
        int32_t *x = malloc((size_t)f.n_w * sizeof *x);
        for (uint32_t j = 0; j < f.n_w; j++) x[j] = rnd_range(-32767, 32767);
        char label[64];
        snprintf(label, sizeof label, "T6 trit %ux%u dmax=%u", f.rows, shapes[i].chunks, f.m.dmax);
        printf("%s (in gate)\n", label);
        trit_compare_all(label, &f, x);
        for (uint32_t j = 0; j < f.n_w; j++) x[j] = rnd_range(-(1 << 22), 1 << 22);
        snprintf(label, sizeof label, "T6 trit %ux%u out-of-gate", f.rows, shapes[i].chunks);
        printf("%s (activations above 2^%d)\n", label, FC_X_SAFE_BITS);
        trit_compare_all(label, &f, x);
        free(x);
        trit_fixture_free(&f);
    }
}

static void t7_trit_row_splits(void)
{
    trit_fixture f;
    trit_fixture_make(&f, 137, 73, 0);
    int32_t *x = malloc((size_t)f.n_w * sizeof *x);
    int64_t *whole = malloc((size_t)f.rows * sizeof *whole);
    int64_t *split = malloc((size_t)f.rows * sizeof *split);
    char err[256];
    for (uint32_t j = 0; j < f.n_w; j++) x[j] = rnd_range(-32767, 32767);
    printf("T7 trit %ux%u row-split equivalence (1, 2, 3, 8, 64 pieces)\n", f.rows, 73);
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (k->code != FC_CODE_TRIT) continue;
        if (k->available && !k->available()) continue;
        fc_kctx *c = fc_kctx_new_trit(k, &f.m, err, sizeof err);
        if (!c) { fail("T7 %s: %s", k->name, err); continue; }
        size_t sb = fc_kctx_scratch_bytes(c);
        void *scratch = sb ? malloc(sb) : NULL;
        fc_gemv(c, x, whole);
        int bad = 0;
        const int pieces[] = { 1, 2, 3, 8, 64 };
        for (size_t pi = 0; pi < sizeof pieces / sizeof pieces[0]; pi++) {
            int np = pieces[pi];
            memset(split, 0xA5, (size_t)f.rows * sizeof *split);
            for (int p = 0; p < np; p++) {
                uint32_t r0 = (uint32_t)((uint64_t)f.rows * p / np);
                uint32_t r1 = (uint32_t)((uint64_t)f.rows * (p + 1) / np);
                fc_gemv_rows(c, x, split, r0, r1, scratch);
            }
            for (uint32_t r = 0; r < f.rows; r++)
                if (split[r] != whole[r]) {
                    if (!bad) fail("T7 %s: %d pieces, row %u", k->name, np, r);
                    bad++;
                }
        }
        if (!bad) printf("  %-10s ok\n", k->name);
        free(scratch);
        fc_kctx_free(c);
    }
    free(x); free(whole); free(split);
    trit_fixture_free(&f);
}

static double now_s(void);

static void bench_trit(void)
{
    trit_fixture f;
    trit_fixture_make(&f, 2048, 512, 2);
    int32_t *x = malloc((size_t)f.n_w * sizeof *x);
    int64_t *acc = malloc((size_t)f.rows * sizeof *acc);
    char err[256];
    for (uint32_t j = 0; j < f.n_w; j++) x[j] = rnd_range(-32767, 32767);
    printf("\nTernary GEMV microbenchmark — %ux%u depth-2 matrix, %s. KERNEL\n"
           "throughput on synthetic trits, not model decode speed.\n",
           f.rows, f.n_w, fc_cpu_name());
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (k->code != FC_CODE_TRIT) continue;
        if (k->available && !k->available()) continue;
        fc_kctx *c = fc_kctx_new_trit(k, &f.m, err, sizeof err);
        if (!c) continue;
        fc_gemv(c, x, acc);
        int iters = 20;
        double t0 = now_s();
        for (int it = 0; it < iters; it++) fc_gemv(c, x, acc);
        double dt = (now_s() - t0) / iters;
        printf("  %-10s %8.3f ms/GEMV  %7.2f Gweight/s  %6zu KiB precompute\n",
               k->name, dt * 1e3, (double)f.rows * f.n_w / dt / 1e9,
               fc_kctx_bytes(c) / 1024);
        fc_kctx_free(c);
    }
    free(x); free(acc);
    trit_fixture_free(&f);
}

/* ---------------------------------------------------------------- bench */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static void bench(void)
{
    uint32_t rows = 2048, chunks = 512;      /* a 2048x2048 coded matrix */
    /* FC_BENCH_ROWS/CHUNKS: probe other regimes (e.g. DRAM-resident
     * working sets, where the packed forms' traffic advantage binds). */
    const char *er = getenv("FC_BENCH_ROWS"), *ec = getenv("FC_BENCH_CHUNKS");
    if (er) rows = (uint32_t)atoi(er);
    if (ec) chunks = (uint32_t)atoi(ec);
    fcs_sym *syms = malloc((size_t)rows * chunks * sizeof *syms);
    int32_t *x = malloc((size_t)chunks * 4 * sizeof *x);
    int64_t *acc = malloc((size_t)rows * sizeof *acc);
    char err[256];
    fill_matrix(syms, rows, chunks);
    for (uint32_t j = 0; j < chunks * 4; j++) x[j] = rnd_range(-32767, 32767);

    printf("\nGEMV microbenchmark — %ux%u coded matrix, %s. This is KERNEL\n"
           "throughput on synthetic symbols, not model decode speed.\n",
           rows, chunks * 4, fc_cpu_name());
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (k->code != FC_CODE_HURWITZ) continue;
        if (k->available && !k->available()) continue;
        fc_kctx *c = fc_kctx_new(k, syms, rows, chunks, err, sizeof err);
        if (!c) continue;
        fc_gemv(c, x, acc);                                   /* warm */
        int iters = 20;
        double t0 = now_s();
        for (int it = 0; it < iters; it++) fc_gemv(c, x, acc);
        double dt = (now_s() - t0) / iters;
        printf("  %-10s %8.3f ms/GEMV  %7.2f Gsym/s  %6zu KiB precompute\n",
               k->name, dt * 1e3,
               (double)rows * chunks / dt / 1e9, fc_kctx_bytes(c) / 1024);
        fc_kctx_free(c);
    }

    /* --- token-batched bench (gemv_batch_rows, the prefill entry) ---
     * Loop baseline: the best per-token vector kernel called M times —
     * what an engine WITHOUT the batch entry does. Batch results are
     * verified int64-identical to the looped baseline before timing,
     * so a speed row can never come from a wrong answer. */
    {
        const uint32_t Ms[3] = {8, 64, 256};
        const uint32_t mmax = 256;
        size_t n = (size_t)chunks * 4;
        int32_t *xb = malloc((size_t)mmax * n * sizeof *xb);
        int64_t *accb = malloc((size_t)mmax * rows * sizeof *accb);
        int64_t *accl = malloc((size_t)mmax * rows * sizeof *accl);
        for (size_t j = 0; j < (size_t)mmax * n; j++)
            xb[j] = rnd_range(-32767, 32767);
        char berr[256];
        const fc_kernel *base = fc_kernel_select("dq-avx512", berr,
                                                 sizeof berr);
        if (!base || (base->available && !base->available()))
            base = fc_kernel_select("dq", berr, sizeof berr);
        fc_kctx *cb = base ? fc_kctx_new(base, syms, rows, chunks,
                                         berr, sizeof berr) : NULL;
        printf("\nToken-batched bench (loop baseline = %s per token)\n",
               cb ? base->name : "NONE");
        for (int i = 0; i < fc_kernel_count(); i++) {
            const fc_kernel *k = fc_kernel_at(i);
            if (k->code != FC_CODE_HURWITZ || !k->gemv_batch_rows) continue;
            if (k->available && !k->available()) continue;
            fc_kctx *c = fc_kctx_new(k, syms, rows, chunks, err, sizeof err);
            if (!c) continue;
            for (int mi = 0; mi < 3; mi++) {
                uint32_t M = Ms[mi];
                memset(accb, 0, (size_t)M * rows * sizeof *accb);
                if (fc_gemv_batch_rows(c, xb, M, accb, 0, rows) != 0) {
                    printf("  %-10s M=%3u batch refused\n", k->name, M);
                    continue;
                }
                if (cb) {
                    int bad = 0;
                    for (uint32_t t = 0; t < M; t++)
                        fc_gemv(cb, xb + (size_t)t * n,
                                accl + (size_t)t * rows);
                    for (size_t q = 0; q < (size_t)M * rows && !bad; q++)
                        if (accb[q] != accl[q]) {
                            fail("batch bench %s M=%u: mismatch vs looped "
                                 "%s", k->name, M, base->name);
                            bad = 1;
                        }
                    if (bad) continue;
                }
                int iters = M >= 256 ? 5 : 20;
                double t0 = now_s();
                for (int it = 0; it < iters; it++)
                    fc_gemv_batch_rows(c, xb, M, accb, 0, rows);
                double bt = (now_s() - t0) / iters;
                double lt = 0;
                if (cb) {
                    t0 = now_s();
                    for (int it = 0; it < iters; it++)
                        for (uint32_t t = 0; t < M; t++)
                            fc_gemv(cb, xb + (size_t)t * n,
                                    accl + (size_t)t * rows);
                    lt = (now_s() - t0) / iters;
                }
                printf("  %-10s M=%3u  batch %8.3f ms  loop %8.3f ms  "
                       "%5.2fx\n", k->name, M, bt * 1e3, lt * 1e3,
                       lt > 0 ? lt / bt : 0.0);
            }
            fc_kctx_free(c);
        }
        if (cb) fc_kctx_free(cb);
        free(xb); free(accb); free(accl);
    }
    free(syms); free(x); free(acc);
}

/* ------------------------------------------------------------------ T8 */

/* The wide (4-limb) path of the EXACT-PROFILE core: fc_gemv_wide must be
 * (a) per-plane identical to the ladder reference when the planes are
 * small enough for the ladder (ties the wide loop to the normative
 * datapath), and (b) identical across every kernel at full limb range
 * (|x| <= 2^30), which exercises the CUDA k_pk4 override where built. */
static void t8_wide(void)
{
    uint32_t rows = 129, chunks = 67;
    size_t n = (size_t)chunks * 4;
    fcs_sym *syms = malloc((size_t)rows * chunks * sizeof *syms);
    int32_t *x4 = malloc(4 * n * sizeof *x4);
    int64_t *acc4 = malloc(4 * (size_t)rows * sizeof *acc4);
    int64_t *want4 = malloc(4 * (size_t)rows * sizeof *want4);
    int64_t *plane = malloc((size_t)rows * sizeof *plane);
    char err[256];
    fill_matrix(syms, rows, chunks);

    printf("T8 %ux%u wide 4-limb path (profile arithmetic)\n", rows, chunks);

    /* (a) small planes: per-plane ladder reference defines the answer */
    for (size_t j = 0; j < 4 * n; j++) x4[j] = rnd_range(-4095, 4095);
    {
        const fc_kernel *kr = fc_kernel_select("ref", err, sizeof err);
        fc_kctx *cr0 = fc_kctx_new(kr, syms, rows, chunks, err, sizeof err);
        if (!cr0) { fail("T8 ref ctx: %s", err); return; }
        for (int pl = 0; pl < 4; pl++) {
            fc_gemv(cr0, x4 + (size_t)pl * n, plane);
            memcpy(want4 + (size_t)pl * rows, plane, rows * sizeof *plane);
        }
        fc_kctx_free(cr0);
    }
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (k->code != FC_CODE_HURWITZ) continue;  /* trit: T5-T7 */
        if (k->available && !k->available()) continue;
        fc_kctx *c = fc_kctx_new(k, syms, rows, chunks, err, sizeof err);
        if (!c) { fail("T8 %s: %s", k->name, err); continue; }
        fc_gemv_wide(c, x4, acc4);
        int bad = 0;
        for (size_t q = 0; q < 4 * (size_t)rows; q++)
            if (acc4[q] != want4[q] && !bad++)
                fail("T8 %s small plane %zu: %lld want %lld",
                     k->name, q, (long long)acc4[q], (long long)want4[q]);
        if (!bad) printf("  %-10s small-plane ok\n", k->name);
        fc_kctx_free(c);
    }

    /* (b) full limb range: every kernel identical to the portable wide
     * reference (which (a) just tied to the ladder). */
    for (size_t j = 0; j < 4 * n; j++)
        x4[j] = rnd_range(-(1 << 30), (1 << 30) - 1);
    const fc_kernel *kref = fc_kernel_at(0);       /* ref: no gemv_wide */
    fc_kctx *cr = fc_kctx_new(kref, syms, rows, chunks, err, sizeof err);
    fc_gemv_wide(cr, x4, want4);
    fc_kctx_free(cr);
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        if (k->code != FC_CODE_HURWITZ) continue;  /* trit: T5-T7 */
        if (k->available && !k->available()) continue;
        fc_kctx *c = fc_kctx_new(k, syms, rows, chunks, err, sizeof err);
        if (!c) { fail("T8 %s: %s", k->name, err); continue; }
        fc_gemv_wide(c, x4, acc4);
        int bad = 0;
        for (size_t q = 0; q < 4 * (size_t)rows; q++)
            if (acc4[q] != want4[q] && !bad++)
                fail("T8 %s limb plane %zu: %lld want %lld",
                     k->name, q, (long long)acc4[q], (long long)want4[q]);
        if (!bad) printf("  %-10s full-limb ok\n", k->name);
        /* row-split equivalence: the threaded caller's contract */
        memset(acc4, 0xA5, 4 * (size_t)rows * sizeof *acc4);
        uint32_t cut = rows / 3;
        fc_gemv_wide_rows(c, x4, acc4, 0, cut);
        fc_gemv_wide_rows(c, x4, acc4, cut, rows - 7);
        fc_gemv_wide_rows(c, x4, acc4, rows - 7, rows);
        for (size_t q = 0; q < 4 * (size_t)rows && bad == 0; q++)
            if (acc4[q] != want4[q])
                fail("T8 %s row-split plane %zu: %lld want %lld",
                     k->name, q, (long long)acc4[q], (long long)want4[q]),
                bad++;
        if (!bad) printf("  %-10s wide row-split ok\n", k->name);
        fc_kctx_free(c);
    }
    free(syms); free(x4); free(acc4); free(want4); free(plane);
}

int main(int argc, char **argv)
{
    int do_bench = 0;
    for (int i = 1; i < argc; i++)
        if (!strcmp(argv[i], "--bench")) do_bench = 1;

    printf("fc_gemv kernel layer — build target %s, %d kernel(s) compiled in\n",
           fc_cpu_name(), fc_kernel_count());
    for (int i = 0; i < fc_kernel_count(); i++) {
        const fc_kernel *k = fc_kernel_at(i);
        char d[160];
        fc_kernel_describe(k, d, sizeof d);
        printf("  %-40s %s\n", d,
               (k->available && !k->available()) ? "UNAVAILABLE on this CPU"
                                                 : "available");
    }
    putchar('\n');

    t1_exhaustive();
    putchar('\n');
    t2_random();
    putchar('\n');
    t3_out_of_gate();
    putchar('\n');
    t8_wide();
    putchar('\n');
    t4_row_splits();
    putchar('\n');
    t9_batch();
    putchar('\n');
    t5_trit_bytes();
    putchar('\n');
    t6_trit_random();
    putchar('\n');
    t7_trit_row_splits();

    if (do_bench) { bench(); bench_trit(); }

    printf("\n%s\n", failures ? "FAILURES PRESENT"
           : "all kernels bit-exact vs ref (Hurwitz vs ref; ternary vs the "
             "trit definition and trit-ref)");
    return failures ? 1 : 0;
}

/* fk_bench.c — single-core GMAC/s per variant plus the two ratios the
 * roofline ledger cares about: the EOR3 factor (csa_eor3 / csa) and
 * CSA-vs-direct (does carry-save-before-popcount still win on parts where
 * CNT is full-rate?). One MAC = one ternary-weight x u8-activation pair;
 * zeros count — they are part of the format. Activation slicing is outside
 * the timed region (it amortizes across the M rows of a real GEMV).
 *
 * Also prints a projected decode tok/s per variant: GMAC/s divided by the
 * active-MACs-per-token of a target model (-a, in millions of active
 * params; default 600 = the 3B-MoE). This is the MAC-only ceiling —
 * attention, activations, sampling, and slicing are outside it — and it
 * is per core; multiply by P-cores only while bandwidth allows.
 *
 * usage: fk_bench [-m rows] [-k cols] [-t target_ms_per_variant]
 *                 [-a active_params_millions]
 */
#define _POSIX_C_SOURCE 200809L
#include "fk_gemv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define MAXV 8

static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec / 1e6;
}

static uint32_t rs = 0x24CE11u;
static uint32_t rnd(void) {
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return rs;
}

int main(int argc, char **argv) {
    int m = 256, k = 4096;
    double target = 400.0, act_m = 600.0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-m") && i + 1 < argc) m = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-k") && i + 1 < argc) k = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) target = atof(argv[++i]);
        else if (!strcmp(argv[i], "-a") && i + 1 < argc) act_m = atof(argv[++i]);
        else { fprintf(stderr, "usage: fk_bench [-m rows] [-k cols] [-t ms] "
                               "[-a active_params_M]\n"); return 1; }
    }
    if (act_m <= 0) act_m = 600.0;
    if (m <= 0 || k <= 0 || (k % 128) != 0) {
        fprintf(stderr, "fk_bench: k must be a positive multiple of 128\n");
        return 1;
    }

    int8_t  *w = malloc((size_t)m * (size_t)k);
    uint8_t *x = malloc((size_t)k);
    for (size_t i = 0; i < (size_t)m * (size_t)k; i++)
        w[i] = (int8_t)((int)(rnd() % 3) - 1);
    for (int j = 0; j < k; j++) x[j] = (uint8_t)(rnd() & 0xFF);

    fk_weights W;
    if (fk_pack(w, m, k, &W) != 0) { fprintf(stderr, "pack failed\n"); return 1; }
    uint64_t *planes = malloc(8 * (size_t)(k / 64) * 8);
    fk_slice(x, k, planes);
    int32_t *y = malloc((size_t)m * 4);

    int sha3 = fk_has_sha3();
    printf("bit-sliced ternary x u8 GEMV (2.0 bpw planes)  m=%d k=%d  (%.2f MMAC/call)  FEAT_SHA3: %s\n",
           m, k, (double)m * k / 1e6, sha3 ? "yes" : "no");

    double gm[MAXV] = {0};
    const char *names[MAXV] = {0};
    int vi = 0;
    for (const fk_variant *v = fk_variants; v->name; v++, vi++) {
        names[vi] = v->name;
        if (v->needs_sha3 && !sha3) {
            printf("%-9s skipped (no FEAT_SHA3)\n", v->name);
            continue;
        }
        v->fn(&W, planes, y);                       /* warm caches + page-in */
        long reps = 1;
        double t0, dt;
        for (;;) {                                  /* calibrate */
            t0 = now_ms();
            for (long i = 0; i < reps; i++) v->fn(&W, planes, y);
            dt = now_ms() - t0;
            if (dt > 25.0 || reps >= (1L << 30)) break;
            reps *= 2;
        }
        long total = (long)((double)reps * target / dt);
        if (total < reps) total = reps;
        t0 = now_ms();
        for (long i = 0; i < total; i++) v->fn(&W, planes, y);
        dt = now_ms() - t0;
        gm[vi] = (double)m * k * total / (dt / 1e3) / 1e9;
        printf("%-9s %8.2f GMAC/s  ~%6.1f tok/s/core   (%ld calls, %.0f ms, y[0]=%d)\n",
               v->name, gm[vi], gm[vi] / (act_m / 1e3), total, dt, y[0]);
    }
    printf("tok/s = GMAC/s / %.2f GMAC/token (%.0fM active params): MAC-only\n"
           "ceiling, single core — attention/activations/slicing excluded.\n",
           act_m / 1e3, act_m);

    double r_direct = 0, r_csa = 0, r_eor3 = 0;
    for (int i = 0; i < vi; i++) {
        if (names[i] && !strcmp(names[i], "direct"))   r_direct = gm[i];
        if (names[i] && !strcmp(names[i], "csa"))      r_csa = gm[i];
        if (names[i] && !strcmp(names[i], "csa_eor3")) r_eor3 = gm[i];
    }
    if (r_eor3 > 0 && r_csa > 0)
        printf("EOR3 factor      (csa_eor3 / csa)    %5.2fx\n", r_eor3 / r_csa);
    if (r_csa > 0 && r_direct > 0)
        printf("CSA vs direct    (csa / direct)      %5.2fx\n", r_csa / r_direct);
    if (r_eor3 > 0 && r_direct > 0)
        printf("CSA-EOR3 vs direct                   %5.2fx\n", r_eor3 / r_direct);

    fk_weights_free(&W);
    free(planes); free(w); free(x); free(y);
    return 0;
}

/* fk_test.c — exact-integer verification of every available variant.
 * 36 randomized cases (seeded xorshift, sizes 128..4096 x 5..12 rows),
 * each overlaid with adversarial rows (all +1, all -1, all 0, alternating,
 * lone +-1 at the row ends) and cycling adversarial activation patterns
 * (all 0xFF, all 0, top plane only, one-hot planes). Every case is checked
 * for exact int32 match against a naive ground truth computed over the raw
 * int8/u8 arrays. Exit 0 iff every variant is exact on every case.
 */
#include "fk_gemv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NCASES 36
#define MAXV   8

static uint32_t rs;
static uint32_t rnd(void) {
    rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5;
    return rs;
}

static void gemv_naive(const int8_t *w, const uint8_t *x, int m, int k,
                       int32_t *y) {
    for (int r = 0; r < m; r++) {
        int32_t acc = 0;
        for (int j = 0; j < k; j++)
            acc += (int32_t)w[(size_t)r * k + j] * (int32_t)x[j];
        y[r] = acc;
    }
}

int main(void) {
    int sha3 = fk_has_sha3();
    int fails[MAXV] = {0};
    printf("neon-bitsliced fk_test: %d cases, FEAT_SHA3: %s\n",
           NCASES, sha3 ? "yes" : "no");

    for (int t = 0; t < NCASES; t++) {
        rs = 0x24CE11u + 0x9E3779B9u * (uint32_t)(t + 1);
        int k = 128 * (1 + (int)(rnd() % 32));   /* 128 .. 4096       */
        int m = 5 + (int)(rnd() % 8);            /* room for 5 adversarial rows */
        int8_t  *w = malloc((size_t)m * (size_t)k);
        uint8_t *x = malloc((size_t)k);
        for (size_t i = 0; i < (size_t)m * (size_t)k; i++)
            w[i] = (int8_t)((int)(rnd() % 3) - 1);

        switch (t % 6) {   /* adversarial activation patterns */
        case 0: memset(x, 0xFF, (size_t)k); break;               /* planes full */
        case 1: memset(x, 0x00, (size_t)k); break;               /* planes empty */
        case 2: memset(x, 0x80, (size_t)k); break;               /* top plane only */
        case 3: for (int j = 0; j < k; j++) x[j] = (uint8_t)(1u << (j & 7)); break;
        default: for (int j = 0; j < k; j++) x[j] = (uint8_t)(rnd() & 0xFF);
        }

        /* adversarial rows overlaid on the random matrix */
        for (int j = 0; j < k; j++) w[(size_t)0 * k + j] = 1;
        for (int j = 0; j < k; j++) w[(size_t)1 * k + j] = -1;
        for (int j = 0; j < k; j++) w[(size_t)2 * k + j] = 0;
        for (int j = 0; j < k; j++) w[(size_t)3 * k + j] = (j & 1) ? -1 : 1;
        memset(w + (size_t)4 * k, 0, (size_t)k);
        w[(size_t)4 * k] = 1;
        w[(size_t)4 * k + k - 1] = -1;

        int32_t *gt  = malloc((size_t)m * 4);
        int32_t *got = malloc((size_t)m * 4);
        gemv_naive(w, x, m, k, gt);

        fk_weights W;
        if (fk_pack(w, m, k, &W) != 0) { fprintf(stderr, "pack failed\n"); return 2; }
        uint64_t *planes = malloc(8 * (size_t)(k / 64) * 8);
        fk_slice(x, k, planes);

        int vi = 0;
        for (const fk_variant *v = fk_variants; v->name; v++, vi++) {
            if (v->needs_sha3 && !sha3) continue;
            memset(got, 0xAA, (size_t)m * 4);
            v->fn(&W, planes, got);
            if (memcmp(gt, got, (size_t)m * 4) != 0) {
                fails[vi]++;
                for (int r = 0; r < m; r++)
                    if (gt[r] != got[r]) {
                        printf("FAIL case %d %s: row %d want %d got %d (m=%d k=%d)\n",
                               t, v->name, r, gt[r], got[r], m, k);
                        break;
                    }
            }
        }

        fk_weights_free(&W);
        free(planes); free(gt); free(got); free(w); free(x);
    }

    int bad = 0, vi = 0;
    for (const fk_variant *v = fk_variants; v->name; v++, vi++) {
        if (v->needs_sha3 && !sha3) {
            printf("SKIP %-8s (no FEAT_SHA3)\n", v->name);
            continue;
        }
        printf("%s %-8s %d/%d exact\n", fails[vi] ? "FAIL" : "PASS",
               v->name, NCASES - fails[vi], NCASES);
        bad += fails[vi];
    }
    return bad ? 1 : 0;
}

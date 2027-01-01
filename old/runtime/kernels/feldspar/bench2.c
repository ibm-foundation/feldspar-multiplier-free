/* bench2.c — verification + benchmark for the three kernel algorithms and the
 * attention path. Workload: pythia-70m-shaped decode with a full attention
 * step per layer (8 heads x dh=32, KV context 96), feldspar format throughout
 * the linear path, ROM-free dyadic softmax, shift-add AV mixing.
 * Modes: verify | bench [algo]        algo in {0 bitsliced, 1 vperm, 2 collapse, all}
 */
#include "feldspar.h"
#include "feldspar_gen.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef int64_t (*fs_row_fn)(const fs_acts *, const fs_mat *, int);
extern fs_row_fn fs_row_algos[4];
extern const char *fs_algo_names[4];

#define DH 32
#define NCH (DH / 4)
typedef struct { int T; uint8_t *klab; uint8_t *kt; int64_t *vq; } fs_kv;
void fs_attend(const uint8_t *, const uint8_t *, const fs_kv *, int64_t, int, int64_t *, int *);
void fs_attend_ref(const uint8_t *, const uint8_t *, const fs_kv *, int64_t, int, int64_t *, int *);

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static void rand_acts(fs_acts *a, int nc, uint64_t *seed) {
    a->nc = nc; a->nw = (nc + 63) / 64;
    for (int i = 0; i < nc; i++) {
        uint8_t c;
        do { c = fs_rng(seed) & 63; } while ((c & 3) == 3);
        a->vlab[i] = c;
        a->texp[i] = fs_rng(seed) & 3;
        if ((fs_rng(seed) & 3) == 0) {   /* ~1/4 lanes carry a residual so
                                          * every algo's residual tail is
                                          * cross-verified, not just the
                                          * skeleton plane path */
            for (int k = 0; k < 4; k++)
                a->rho[i][k] = (int32_t)(fs_rng(seed) % 4001) - 2000;
        } else {
            a->rho[i][0] = 2; a->rho[i][1] = a->rho[i][2] = a->rho[i][3] = 0;
        }
    }
    a->ebase = 0;
    fs_acts_pack(a);
}

int main(int argc, char **argv) {
    int verify = argc > 1 && !strcmp(argv[1], "verify");
    int algo_sel = (argc > 2) ? atoi(argv[2]) : -1;
    fs_selftest();
    uint64_t seed = 0x5EED2027ULL;

    const int D = 512, DFF = 2048, L = 6, NH = D / DH, CTX = 96;
    const int TOK = verify ? 3 : 24;

    /* ---- algorithm cross-verification on random skeleton GEMVs ---------- */
    fs_acts a; fs_acts_alloc(&a, DFF / 4);
    fs_mat M; fs_mat_init(&M, 128, 512, &seed);
    rand_acts(&a, 128, &seed);
    long ok = 0, tot = 0;
    for (int r = 0; r < M.rows; r++) {
        int64_t ref = fs_row_scalar(&a, M.wlab + (size_t)r * M.nc, M.kw[r]);
        for (int g = 0; g < 4; g++) {
            int64_t got = fs_row_algos[g](&a, &M, r);
            if (got != ref) { fprintf(stderr, "ALGO %s row %d: %lld != %lld\n",
                fs_algo_names[g], r, (long long)got, (long long)ref); return 1; }
            ok++; tot++;
        }
    }
    printf("algo cross-verify: %ld/%ld rows exact (4 algos vs scalar)\n", ok, tot);

    /* ---- attention exactness -------------------------------------------- */
    fs_kv kv; kv.T = CTX;
    kv.klab = malloc((size_t)CTX * NCH); kv.kt = malloc((size_t)CTX * NCH);
    kv.vq = malloc(sizeof(int64_t) * CTX * DH);
    for (int j = 0; j < CTX; j++) {
        for (int c = 0; c < NCH; c++) {
            uint8_t cc;
            do { cc = fs_rng(&seed) & 63; } while ((cc & 3) == 3);
            kv.klab[(size_t)j * NCH + c] = cc;
            kv.kt[(size_t)j * NCH + c] = fs_rng(&seed) & 3;
        }
        for (int d = 0; d < DH; d++) kv.vq[(size_t)j * DH + d] = (int64_t)(fs_rng(&seed) % 4001) - 2000;
    }
    uint8_t qlab[NCH], qt[NCH];
    const int64_t CQ = 47;               /* fixed-point weight temperature */
    const int CSH = 12;
    long aok = 0;
    for (int trial = 0; trial < 64; trial++) {
        for (int c = 0; c < NCH; c++) {
            uint8_t cc;
            do { cc = fs_rng(&seed) & 63; } while ((cc & 3) == 3);
            qlab[c] = cc; qt[c] = fs_rng(&seed) & 3;
        }
        int64_t o1[DH], o2[DH]; int e1, e2;
        fs_attend(qlab, qt, &kv, CQ, CSH, o1, &e1);
        fs_attend_ref(qlab, qt, &kv, CQ, CSH, o2, &e2);
        if (e1 != e2 || memcmp(o1, o2, sizeof o1)) { fprintf(stderr, "attn mismatch trial %d\n", trial); return 1; }
        aok++;
    }
    printf("attention exactness: %ld/64 trials exact (format path == integer reference)\n", aok);
    if (verify) { printf("VERIFY PASS\n"); return 0; }

    /* ---- benchmark: decode block(s) per algorithm ------------------------ */
    double macs_tok = (4.0 * D * D + 2.0 * D * DFF) * L;
    fs_mat lay[6];
    int shapes[6][2] = {{D,D},{D,D},{D,D},{D,D},{DFF,D},{D,DFF}};
    for (int mmi = 0; mmi < 6; mmi++) fs_mat_init(&lay[mmi], shapes[mmi][0], shapes[mmi][1], &seed);
    int64_t *y = malloc(sizeof(int64_t) * DFF);
    int glo = (algo_sel < 0) ? 0 : algo_sel, ghi = (algo_sel < 0) ? 3 : algo_sel;
    for (int g = glo; g <= ghi; g++) {
        rand_acts(&a, D / 4, &seed);
        double t0 = now_s();
        for (int tk = 0; tk < TOK; tk++)
            for (int l = 0; l < L; l++)
                for (int mmi = 0; mmi < 6; mmi++) {
                    fs_mat *Mm = &lay[mmi];
                    for (int r = 0; r < Mm->rows; r++) y[r] = fs_row_algos[g](&a, Mm, r);
                    a.nc = Mm->rows / 4; a.nw = (a.nc + 63) / 64;
                    fs_writeside(y, Mm->rows, a.ebase, &a, 0);
                }
        double dt = (now_s() - t0) / TOK;
        printf("GEMV path [%9s]: %7.2f ms/token  %6.2f GMAC/s\n",
               fs_algo_names[g], 1e3 * dt, macs_tok / dt / 1e9);
    }
    /* attention path timing: NH heads x L layers per token */
    double t0 = now_s();
    int64_t o[DH]; int eo;
    int reps = TOK * L * NH;
    for (int i = 0; i < reps; i++) {
        for (int c = 0; c < NCH; c++) { qlab[c] = FS_V24[fs_rng(&seed) % 24]; qt[c] = fs_rng(&seed) & 3; }
        fs_attend(qlab, qt, &kv, CQ, CSH, o, &eo);
    }
    double dta = (now_s() - t0) / TOK;
    printf("attention path (%d heads x %d layers, ctx %d): %6.2f ms/token (scalar QK; ROM-free dyadic softmax; shift-add AV)\n",
           NH, L, CTX, 1e3 * dta);
    return 0;
}

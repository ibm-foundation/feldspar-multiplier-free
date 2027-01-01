/* bench.c — transformer-shaped benchmark for the Feldspar C implementation.
 *
 * Workload: the linear-layer path of a pythia-70m-shaped decode step
 * (d=512, dff=2048, 6 layers; per layer: 4x[512x512] + [512x2048] + [2048x512]
 * chained GEMVs, ~3.15M MAC/layer, ~18.9M MAC/token). Attention mixing and
 * softmax are excluded: they are the numeric island of proposal S7 and not
 * part of the claim surface, which is the linear execution path plus the
 * write-side factorization between layers.
 *
 * Modes:
 *   verify  — small dims, every row bitsliced == scalar exact (bit-exact)
 *   bench   — timings: feldspar bitsliced (occupancy 0/25/100%), feldspar scalar,
 *             write-side factorize, int8 and fp32 baselines
 */
#include "feldspar.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

/* ---- baselines ---- */
static void gemv_i8(const int8_t *W, const int8_t *x, int32_t *y, int rows, int n) {
    for (int r = 0; r < rows; r++) {
        int32_t acc = 0;
        const int8_t *w = W + (size_t)r * n;
        for (int i = 0; i < n; i++) acc += (int32_t)w[i] * x[i];
        y[r] = acc;
    }
}
static void gemv_f32(const float *W, const float *x, float *y, int rows, int n) {
    for (int r = 0; r < rows; r++) {
        float acc = 0;
        const float *w = W + (size_t)r * n;
        for (int i = 0; i < n; i++) acc += w[i] * x[i];
        y[r] = acc;
    }
}

/* ---- model ---- */
typedef struct { int nmat; fs_mat mat[8]; int dims[8][2]; } layer_t;

static void init_acts_random(fs_acts *a, int nc, double occ_frac, uint64_t *seed) {
    for (int i = 0; i < nc; i++) {
        uint8_t c;
        do { c = fs_rng(seed) & 63; } while ((c & 3) == 3);
        a->vlab[i] = c;
        a->texp[i] = fs_rng(seed) & 3;
        if ((fs_rng(seed) % 1000) < (uint64_t)(occ_frac * 1000)) {
            for (;;) {                      /* small odd-norm residual, b<=3 */
                int32_t r[4]; int64_t n = 0;
                for (int k = 0; k < 4; k++) { r[k] = (int32_t)(((int)(fs_rng(seed) % 7) - 3) * 2); n += (int64_t)r[k]*r[k]; }
                n >>= 2;
                if (n && (n & 1)) { memcpy(a->rho[i], r, 16); break; }
            }
        } else { a->rho[i][0] = 2; a->rho[i][1] = a->rho[i][2] = a->rho[i][3] = 0; }
    }
    a->ebase = 0;
    fs_acts_pack(a);
}

int main(int argc, char **argv) {
    int verify = argc > 1 && !strcmp(argv[1], "verify");
    int quick  = argc > 1 && !strcmp(argv[1], "quick");
    fs_selftest();

    const int D = verify ? 64 : 512, DFF = verify ? 128 : 2048;
    const int L = verify ? 2 : 6;
    const int TOK = verify ? 4 : (quick ? 8 : 40);
    uint64_t seed = 0x5EED2026ULL;

    layer_t *lay = malloc(sizeof(layer_t) * L);
    double macs_layer = 0;
    for (int l = 0; l < L; l++) {
        int shapes[6][2] = {{D,D},{D,D},{D,D},{D,D},{DFF,D},{D,DFF}};
        lay[l].nmat = 6;
        for (int m = 0; m < 6; m++) {
            lay[l].dims[m][0] = shapes[m][0]; lay[l].dims[m][1] = shapes[m][1];
            fs_mat_init(&lay[l].mat[m], shapes[m][0], shapes[m][1], &seed);
            if (!l) macs_layer += (double)shapes[m][0] * shapes[m][1];
        }
    }
    double macs_tok = macs_layer * L;
    printf("model: d=%d dff=%d layers=%d  MAC/token=%.3fM  tokens=%d\n",
           D, DFF, L, macs_tok / 1e6, TOK);

    fs_acts a0, a1; fs_acts_alloc(&a0, DFF / 4); fs_acts_alloc(&a1, DFF / 4);
    int64_t *ybuf = malloc(sizeof(int64_t) * DFF);
    int64_t *ybuf2 = malloc(sizeof(int64_t) * DFF);

    /* -------- verification: full stack, bitsliced == scalar, every row ---- */
    if (verify) {
        double occs[3] = {0.0, 0.25, 1.0};
        for (int oc = 0; oc < 3; oc++) {
            a0.nc = D / 4; a0.nw = (a0.nc + 63) / 64;
            init_acts_random(&a0, a0.nc, occs[oc], &seed);
            long rows_ok = 0, rows_tot = 0;
            for (int tk = 0; tk < TOK; tk++) {
                fs_acts *cur = &a0, *nxt = &a1;
                for (int l = 0; l < L; l++) for (int m = 0; m < lay[l].nmat; m++) {
                    fs_mat *M = &lay[l].mat[m];
                    fs_gemv_bitsliced(cur, M, ybuf);
                    fs_gemv_scalar(cur, M, ybuf2);
                    for (int r = 0; r < M->rows; r++) {
                        if (ybuf[r] != ybuf2[r]) {
                            fprintf(stderr, "MISMATCH tok %d layer %d mat %d row %d: %lld vs %lld\n",
                                    tk, l, m, r, (long long)ybuf[r], (long long)ybuf2[r]);
                            return 1;
                        }
                        rows_ok++; rows_tot++;
                    }
                    nxt->nc = M->rows / 4; nxt->nw = (nxt->nc + 63) / 64;
                    fs_writeside(ybuf, M->rows, cur->ebase, nxt, occs[oc] > 0);
                    fs_acts *t = cur; cur = nxt; nxt = t;
                }
            }
            printf("verify occ=%.2f: %ld/%ld rows bit-exact through %d-layer stack\n",
                   occs[oc], rows_ok, rows_tot, L);
        }
        printf("VERIFY PASS\n");
        return 0;
    }

    /* -------- benchmark --------------------------------------------------- */
    double occs[2] = {0.0, 1.0};             /* b=0 skeleton vs companded carry (b<=30, sat->skeleton) */
    extern long fs_sat_count;
    for (int oc = 0; oc < 2; oc++) {
        a0.nc = D / 4; a0.nw = (a0.nc + 63) / 64;
        init_acts_random(&a0, a0.nc, occs[oc], &seed);
        fs_sat_count = 0;
        double t_gemv = 0, t_ws = 0;
        double t0 = now_s();
        for (int tk = 0; tk < TOK; tk++) {
            fs_acts *cur = &a0, *nxt = &a1;
            for (int l = 0; l < L; l++) for (int m = 0; m < lay[l].nmat; m++) {
                fs_mat *M = &lay[l].mat[m];
                double g0 = now_s();
                fs_gemv_bitsliced(cur, M, ybuf);
                double g1 = now_s();
                nxt->nc = M->rows / 4; nxt->nw = (nxt->nc + 63) / 64;
                fs_writeside(ybuf, M->rows, cur->ebase, nxt, occs[oc] > 0);
                double g2 = now_s();
                t_gemv += g1 - g0; t_ws += g2 - g1;
                fs_acts *t = cur; cur = nxt; nxt = t;
            }
        }
        double tt = now_s() - t0;
        printf("feldspar bitsliced %s: %7.2f ms/token  (gemv %.2f + writeside %.2f)  %6.2f GMAC/s  sat=%ld\n",
               oc ? "companded (b<=30)  " : "skeleton (b=0)     ", 1e3 * tt / TOK, 1e3 * t_gemv / TOK, 1e3 * t_ws / TOK,
               macs_tok / (t_gemv / TOK) / 1e9, fs_sat_count);
    }

    /* scalar exact path, occ=0 */
    a0.nc = D / 4; a0.nw = (a0.nc + 63) / 64;
    init_acts_random(&a0, a0.nc, 0.0, &seed);
    {
        double t0 = now_s();
        for (int tk = 0; tk < TOK; tk++) {
            fs_acts *cur = &a0, *nxt = &a1;
            for (int l = 0; l < L; l++) for (int m = 0; m < lay[l].nmat; m++) {
                fs_mat *M = &lay[l].mat[m];
                fs_gemv_scalar(cur, M, ybuf);
                nxt->nc = M->rows / 4; nxt->nw = (nxt->nc + 63) / 64;
                fs_writeside(ybuf, M->rows, cur->ebase, nxt, 0);
                fs_acts *t = cur; cur = nxt; nxt = t;
            }
        }
        double tt = now_s() - t0;
        printf("feldspar scalar exact:       %7.2f ms/token                                %6.2f GMAC/s\n",
               1e3 * tt / TOK, macs_tok / (tt / TOK) / 1e9);
    }

    /* int8 / fp32 baselines, same shapes */
    {
        int8_t *W8 = malloc((size_t)(4 * D * D + 2 * D * DFF));
        float  *WF = malloc(sizeof(float) * (4 * D * D + 2 * D * DFF));
        for (size_t i = 0; i < (size_t)(4 * D * D + 2 * D * DFF); i++) {
            W8[i] = (int8_t)(fs_rng(&seed) & 255); WF[i] = (float)W8[i] / 64.f;
        }
        int8_t *x8 = malloc(DFF); int32_t *y32 = malloc(sizeof(int32_t) * DFF);
        float *xf = malloc(sizeof(float) * DFF), *yf = malloc(sizeof(float) * DFF);
        for (int i = 0; i < DFF; i++) { x8[i] = (int8_t)(fs_rng(&seed) & 255); xf[i] = (float)x8[i]; }
        int shapes[6][2] = {{D,D},{D,D},{D,D},{D,D},{DFF,D},{D,DFF}};
        double t0 = now_s();
        for (int tk = 0; tk < TOK; tk++)
            for (int l = 0; l < L; l++) { size_t off = 0;
                for (int m = 0; m < 6; m++) {
                    gemv_i8(W8 + off, x8, y32, shapes[m][0], shapes[m][1]);
                    off += (size_t)shapes[m][0] * shapes[m][1];
                    for (int i = 0; i < shapes[m][0]; i++) x8[i] = (int8_t)(y32[i] >> 8);
                } }
        double t8 = (now_s() - t0) / TOK;
        t0 = now_s();
        for (int tk = 0; tk < TOK; tk++)
            for (int l = 0; l < L; l++) { size_t off = 0;
                for (int m = 0; m < 6; m++) {
                    gemv_f32(WF + off, xf, yf, shapes[m][0], shapes[m][1]);
                    off += (size_t)shapes[m][0] * shapes[m][1];
                    for (int i = 0; i < shapes[m][0]; i++) xf[i] = yf[i] * 0.01f;
                } }
        double tf = (now_s() - t0) / TOK;
        printf("int8 baseline:             %7.2f ms/token                                %6.2f GMAC/s\n",
               1e3 * t8, macs_tok / t8 / 1e9);
        printf("fp32 baseline:             %7.2f ms/token                                %6.2f GMAC/s\n",
               1e3 * tf, macs_tok / tf / 1e9);
    }

    /* traffic ledger (weight-side, decode) */
    double wchunks = macs_tok / 4.0;
    printf("weight traffic/token: feldspar %.2f MB (6b/chunk + row scale)  int8 %.2f MB  fp32 %.2f MB  (int8/feldspar = %.2fx)\n",
           wchunks * 0.75 / 1e6, macs_tok / 1e6, macs_tok * 4 / 1e6,
           (macs_tok) / (wchunks * 0.75));
    return 0;
}

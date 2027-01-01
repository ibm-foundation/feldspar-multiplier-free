/* feldspar.c — see feldspar.h */
#include "feldspar.h"
#include "feldspar_gen.h"
#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <assert.h>
#include <limits.h>

#define POPC(x) ((int64_t)__builtin_popcountll(x))

uint64_t fs_rng(uint64_t *s) {          /* xorshift64* — identical on all ISAs */
    uint64_t x = *s;
    x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
    *s = x;
    return x * 0x2545F4914F6CDD1DULL;
}

/* ---------------- exact Hurwitz arithmetic (doubled int64 coords) --------- */
static void hmul(const int64_t x[4], const int64_t y[4], int64_t r[4]) {
    int64_t A = x[0]*y[0] - x[1]*y[1] - x[2]*y[2] - x[3]*y[3];
    int64_t B = x[0]*y[1] + x[1]*y[0] + x[2]*y[3] - x[3]*y[2];
    int64_t C = x[0]*y[2] - x[1]*y[3] + x[2]*y[0] + x[3]*y[1];
    int64_t D = x[0]*y[3] + x[1]*y[2] - x[2]*y[1] + x[3]*y[0];
    r[0]=A>>1; r[1]=B>>1; r[2]=C>>1; r[3]=D>>1;
}
static int64_t hnorm(const int64_t x[4]) {
    return (x[0]*x[0]+x[1]*x[1]+x[2]*x[2]+x[3]*x[3]) >> 2;
}
static int code_of(const int64_t x[4]) {          /* coords -> label code */
    for (int c = 0; c < 64; c++) {
        if (FS_LMUL[c][c] == 0xFF && FS_CONJ[c] == 0xFF) continue;
        if (FS_ELT[c][0]==x[0] && FS_ELT[c][1]==x[1] &&
            FS_ELT[c][2]==x[2] && FS_ELT[c][3]==x[3]) return c;
    }
    return -1;
}

/* select-add: <rho, v'> with v' codebook coords in {0,+-1,+-2}; no multiply.
 * Returns doubled*doubled units (4x true). */
static inline int64_t select_add(const int32_t rho[4], const int8_t *vp) {
    int64_t acc = 0;
    for (int c = 0; c < 4; c++) {
        int8_t w = vp[c];
        if (!w) continue;
        int64_t t = (w > 0) ? rho[c] : -(int64_t)rho[c];
        if (w == 2 || w == -2) t <<= 1;
        acc += t;
    }
    return acc;
}

/* ---------------- scalar exact path --------------------------------------- */
int64_t fs_row_scalar(const fs_acts *a, const uint8_t *wlab, int kw) {
    int64_t acc = 0;
    for (int i = 0; i < a->nc; i++) {
        uint8_t pr = FS_LMUL[a->vlab[i]][wlab[i]];
        int e = a->texp[i] + kw + (pr >> 6);
        acc += select_add(a->rho[i], FS_ELT[pr & 63]) << e;
    }
    return acc;                                  /* quarter units */
}

/* ---------------- bit-sliced path ------------------------------------------ */
int64_t fs_row_bitsliced(const fs_acts *a, const fs_mat *m, int r) {
    const uint64_t *W = m->wpl + (size_t)r * 6 * m->nw;
    const int kw = m->kw[r];
    int64_t acc = 0;
    for (int w = 0; w < a->nw; w++) {
        uint64_t A[6], B[6], P[6], kp;
        for (int b = 0; b < 6; b++) { A[b] = a->pl[b][w]; B[b] = W[(size_t)b*m->nw + w]; }
        fs_bs_label_mul(A, B, P, &kp);
        uint64_t half, one, sgn;
        fs_bs_reclass(P, &half, &one, &sgn);
        const uint64_t base = a->valid[w] & ~a->occ[w];
        const uint64_t t0 = a->tp[0][w], t1 = a->tp[1][w], t2 = a->tp[2][w];
        for (int v = 0; v < 8; v++) {
            uint64_t eq = base & ((v&1)?t0:~t0) & ((v&2)?t1:~t1) & ((v&4)?t2:~t2);
            if (!eq) continue;
            for (int kb = 0; kb < 2; kb++) {
                uint64_t mm = eq & (kb ? kp : ~kp);
                if (!mm) continue;
                int e = v + kb + kw;
                int64_t d1 = POPC(one  & ~sgn & mm) - POPC(one  & sgn & mm);
                int64_t dh = POPC(half & ~sgn & mm) - POPC(half & sgn & mm);
                acc += (d1 << (e + 2)) + (dh << (e + 1));
            }
        }
    }
    /* residual lanes: masked sign-select-add, occupancy-gated */
    for (int j = 0; j < a->nocc; j++) {
        int i = a->occ_idx[j];
        uint8_t pr = FS_LMUL[a->vlab[i]][m->wlab[(size_t)r * m->nc + i]];
        int e = a->texp[i] + kw + (pr >> 6);
        acc += select_add(a->rho[i], FS_ELT[pr & 63]) << e;
    }
    return acc;
}

void fs_gemv_bitsliced(const fs_acts *a, const fs_mat *m, int64_t *y) {
    for (int r = 0; r < m->rows; r++) y[r] = fs_row_bitsliced(a, m, r);
}
void fs_gemv_scalar(const fs_acts *a, const fs_mat *m, int64_t *y) {
    for (int r = 0; r < m->rows; r++)
        y[r] = fs_row_scalar(a, m->wlab + (size_t)r * m->nc, m->kw[r]);
}

/* ---------------- packing -------------------------------------------------- */
void fs_acts_alloc(fs_acts *a, int nc) {
    memset(a, 0, sizeof *a);
    a->nc = nc; a->nw = (nc + 63) / 64;
    a->vlab = malloc(nc); a->texp = malloc(nc); a->rho = malloc((size_t)nc * 16);
    for (int b = 0; b < 6; b++) a->pl[b] = calloc(a->nw, 8);
    for (int b = 0; b < 3; b++) a->tp[b] = calloc(a->nw, 8);
    a->valid = calloc(a->nw, 8); a->occ = calloc(a->nw, 8);
    a->occ_idx = malloc(sizeof(int32_t) * nc);
}
void fs_acts_pack(fs_acts *a) {
    memset(a->valid, 0, (size_t)a->nw * 8);
    memset(a->occ,   0, (size_t)a->nw * 8);
    for (int b = 0; b < 6; b++) memset(a->pl[b], 0, (size_t)a->nw * 8);
    for (int b = 0; b < 3; b++) memset(a->tp[b], 0, (size_t)a->nw * 8);
    a->nocc = 0;
    for (int i = 0; i < a->nc; i++) {
        int w = i >> 6, l = i & 63;
        uint64_t bit = 1ULL << l;
        uint8_t c = a->vlab[i];
        a->valid[w] |= bit;
        const int sh[6] = {5, 4, 3, 2, 1, 0};
        for (int b = 0; b < 6; b++) if ((c >> sh[b]) & 1) a->pl[b][w] |= bit;
        uint8_t t = a->texp[i];
        for (int b = 0; b < 3; b++) if ((t >> b) & 1) a->tp[b][w] |= bit;
        const int32_t *r = a->rho[i];
        if (!(r[0]==2 && r[1]==0 && r[2]==0 && r[3]==0)) {
            a->occ[w] |= bit;
            a->occ_idx[a->nocc++] = i;
        }
    }
}
void fs_mat_init(fs_mat *m, int rows, int in_dim, uint64_t *seed) {
    m->rows = rows; m->nc = in_dim / 4; m->nw = (m->nc + 63) / 64;
    m->wlab = malloc((size_t)rows * m->nc);
    m->kw = malloc(rows);
    m->wpl = calloc((size_t)rows * 6 * m->nw, 8);
    for (int r = 0; r < rows; r++) {
        m->kw[r] = fs_rng(seed) & 1;             /* per-row dyadic scale */
        for (int i = 0; i < m->nc; i++) {
            uint8_t c;
            do {                                  /* uniform over 48 valid codes */
                c = fs_rng(seed) & 63;
            } while ((c & 3) == 3);
            m->wlab[(size_t)r * m->nc + i] = c;
            int w = i >> 6, l = i & 63;
            const int sh[6] = {5, 4, 3, 2, 1, 0};
            for (int b = 0; b < 6; b++)
                if ((c >> sh[b]) & 1)
                    m->wpl[((size_t)r * 6 + b) * m->nw + w] |= 1ULL << l;
        }
    }
}

/* ---------------- write side: factorization ------------------------------- */
static const int64_t SIGBAR[4] = {2, -2, 0, 0};

static double clampf_num, clampf_den;
long fs_sat_count = 0;

static void factorize4(const int64_t hin[4], int *t, uint8_t *vcode, int64_t rho[4]) {
    int64_t h[4]; memcpy(h, hin, sizeof h);
    int64_t n = hnorm(h);
    /* n<=0 means the norm squares overflowed int64 upstream; without this
     * the sigma-stripping loop below spins forever on a wrapped zero.
     * Callers must renormalize coordinate width before writeside. */
    assert(n > 0 && "hnorm overflow: renormalize coordinates before writeside");
    int a = 0;
    while ((n & 1) == 0) { n >>= 1; a++; }
    int64_t g[4]; memcpy(g, h, sizeof g);
    for (int i = 0; i < a; i++) {                 /* left sigma-division */
        int64_t y[4]; hmul(SIGBAR, g, y);
        for (int c = 0; c < 4; c++) { assert(!(y[c] & 1)); g[c] = y[c] >> 1; }
    }
    int m2 = a >> 1, r = a & 1;
    static const int64_t IP[4][4] = {{2,0,0,0},{0,2,0,0},{-2,0,0,0},{0,-2,0,0}};
    int64_t w0[4]; memcpy(w0, IP[m2 & 3], sizeof w0);
    if (r) { int64_t s[4] = {2,2,0,0}, y[4]; hmul(w0, s, y); memcpy(w0, y, sizeof y); }
    int64_t best = INT64_MIN; int bu = 0;
    for (int u = 0; u < 24; u++) {                /* adds-and-compares butterfly */
        const int8_t *e = FS_ELT[FS_V24[u]];
        int64_t d = e[0]*g[0] + e[1]*g[1] + e[2]*g[2] + e[3]*g[3];
        if (d > best) { best = d; bu = u; }
    }
    const int8_t *ue = FS_ELT[FS_V24[bu]];
    int64_t uc[4] = {ue[0], -ue[1], -ue[2], -ue[3]};   /* unit inverse = conj */
    hmul(uc, g, rho);
    int64_t ub[4] = {ue[0], ue[1], ue[2], ue[3]}, v4[4];
    hmul(w0, ub, v4);
    int vc = code_of(v4);
    assert(vc >= 0);
    *t = m2; *vcode = (uint8_t)vc;
#ifndef NDEBUG
    { int64_t chk[4]; hmul(v4, rho, chk);
      for (int c = 0; c < 4; c++) assert((chk[c] << m2) == hin[c]); }
#endif
}

double fs_writeside(const int64_t *y, int n, int64_t ebase_in, fs_acts *out, int keep_rho) {
    /* y: quarter-unit row outputs, grouped 4 -> chunks. Doubled coords of the
     * integer quaternion (y0..y3) are (2y0..2y3) at base exponent ebase_in-2. */
    clampf_num = clampf_den = 0;
    int nc = n / 4;
    int *tt = malloc(sizeof(int) * nc);
    int tmax = -1;
    for (int c = 0; c < nc; c++) {
        int64_t h[4] = {2*y[4*c], 2*y[4*c+1], 2*y[4*c+2], 2*y[4*c+3]};
        if (!h[0] && !h[1] && !h[2] && !h[3]) {   /* zero symbol: mask */
            out->vlab[c] = FS_CONJ[0x10];          /* code of -1? use +1, rho=0 */
            out->vlab[c] = 0;                      /* code(+1) = 0 */
            tt[c] = 0;
            memset(out->rho[c], 0, 16);
            continue;
        }
        int t; uint8_t vc; int64_t rho[4];
        factorize4(h, &t, &vc, rho);
        out->vlab[c] = FS_CONJ[vc];                /* store conjugated angle */
        tt[c] = t;
        if (keep_rho) {
            int sat = 0;
            for (int k = 0; k < 4; k++) { if (rho[k] > INT32_MAX/2 || rho[k] < INT32_MIN/2) sat = 1; }
            if (!sat) for (int k = 0; k < 4; k++) out->rho[c][k] = (int32_t)rho[k];
            else { fs_sat_count++;                       /* b=14 truncation event */
                   out->rho[c][0]=2; out->rho[c][1]=out->rho[c][2]=out->rho[c][3]=0; }
        } else { out->rho[c][0]=2; out->rho[c][1]=out->rho[c][2]=out->rho[c][3]=0; }
        if (t > tmax) tmax = t;
    }
    int base = tmax > 7 ? tmax - 7 : 0;            /* per-tensor window, W=8 */
    for (int c = 0; c < nc; c++) {
        int t = tt[c] - base;
        clampf_den += 1;
        if (t < 0) { t = 0; clampf_num += 1; }     /* GB4-style window clamp */
        out->texp[c] = (uint8_t)t;
    }
    out->ebase = ebase_in - 2 + base;
    free(tt);
    fs_acts_pack(out);
    return clampf_den ? clampf_num / clampf_den : 0.0;
}

/* ---------------- self test ------------------------------------------------ */
void fs_selftest(void) {
    /* 1: plane circuit vs scalar table, all 48x48, one lane at a time in a
     * populated word (also exercises masking) */
    for (int c1 = 0; c1 < 64; c1++) {
        if ((c1 & 3) == 3) continue;
        for (int c2 = 0; c2 < 64; c2++) {
            if ((c2 & 3) == 3) continue;
            uint64_t A[6], B[6], P[6], kp;
            const int sh[6] = {5, 4, 3, 2, 1, 0};
            for (int b = 0; b < 6; b++) {
                A[b] = ((c1 >> sh[b]) & 1) ? ~0ULL : 0;
                B[b] = ((c2 >> sh[b]) & 1) ? ~0ULL : 0;
            }
            fs_bs_label_mul(A, B, P, &kp);
            uint8_t got = 0;
            for (int b = 0; b < 6; b++) got |= (uint8_t)((P[b] & 1) << sh[b]);
            got |= (uint8_t)((kp & 1) << 6);
            if (got != FS_LMUL[c1][c2]) {
                fprintf(stderr, "circuit mismatch %d*%d: %d != %d\n", c1, c2, got, FS_LMUL[c1][c2]);
                exit(1);
            }
            uint64_t half, one, sgn;
            fs_bs_reclass(P, &half, &one, &sgn);
            uint8_t rc = FS_RECLASS[FS_LMUL[c1][c2] & 63];
            int eh = rc & 1, eo = (rc >> 1) & 1, es = (rc >> 2) & 1;
            if ((int)(half & 1) != eh || (int)(one & 1) != eo ||
                ((eh | eo) && (int)(sgn & 1) != es)) {
                fprintf(stderr, "reclass mismatch at %d*%d\n", c1, c2); exit(1);
            }
        }
    }
    /* 2: golden GEMV from the Python reference (mixed residuals) */
    fs_acts a; fs_acts_alloc(&a, FS_GOLD_NC);
    for (int i = 0; i < FS_GOLD_NC; i++) {
        a.vlab[i] = FS_GOLD_ALAB[i];
        a.texp[i] = FS_GOLD_AT[i];
        memcpy(a.rho[i], FS_GOLD_ARHO[i], 16);
    }
    fs_acts_pack(&a);
    for (int r = 0; r < FS_GOLD_NR; r++) {
        int64_t s = fs_row_scalar(&a, FS_GOLD_W[r], FS_GOLD_KW[r]);
        if (s != FS_GOLD_OUT[r]) { fprintf(stderr, "golden scalar row %d: %lld != %lld\n",
            r, (long long)s, (long long)FS_GOLD_OUT[r]); exit(1); }
        fs_mat m; m.rows = 1; m.nc = FS_GOLD_NC; m.nw = a.nw;
        m.wlab = (uint8_t *)FS_GOLD_W[r]; m.kw = (uint8_t *)&FS_GOLD_KW[r];
        uint64_t wpl[6 * 8] = {0};
        const int sh[6] = {5, 4, 3, 2, 1, 0};
        for (int i = 0; i < FS_GOLD_NC; i++)
            for (int b = 0; b < 6; b++)
                if ((FS_GOLD_W[r][i] >> sh[b]) & 1) wpl[b * m.nw + (i >> 6)] |= 1ULL << (i & 63);
        m.wpl = wpl;
        int64_t bs = fs_row_bitsliced(&a, &m, 0);
        if (bs != FS_GOLD_OUT[r]) { fprintf(stderr, "golden bitsliced row %d: %lld != %lld\n",
            r, (long long)bs, (long long)FS_GOLD_OUT[r]); exit(1); }
    }
    printf("selftest: circuit 2304/2304, reclass 2304/2304, golden %d/%d rows (scalar+bitsliced)\n",
           FS_GOLD_NR, FS_GOLD_NR);
}

/* xattn_probe2.cu — END-TO-END exact-attention head probe: integer
 * Q/K/V -> wmma limb-GEMM scores -> declared rne fold to the score
 * grid -> the (already-proven) two-pass base-2 softmax + pxV. The new
 * risky stage vs probe 1 is the QK production: 4x4 balanced radix-2^7
 * s8 limb planes, 16 wmma passes folded into SEVEN s32 accumulators by
 * shift sharing (s = i+j in 0..6, shift 7s), int64 recombine, then
 * round-to-nearest-even shift onto the 2^-F_S grid. Bounds: |q|,|k| <
 * 2^27 (4 balanced radix-2^7 limbs, census span class); products <=
 * 2^12; per-accumulator worst 4 pairs x 64 x 2^12 = 2^20 << s32.
 * Everything integer => any tile order is the sequential answer;
 * equality is CHECKED against a scalar int64 reference, per element
 * (scores) and end-to-end (out, den).
 *
 * Build: nvcc -O3 -arch=sm_90 -o xattn_probe2 xattn_probe2.cu
 */
#include <cuda_runtime.h>
#include <mma.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define S_SPAN 16
#define F_S 8
#define F_T 20
#define K_P 24
#define NTAB (1 << F_S)
#define DH 64                       /* head dim (4 wmma k-steps) */
#define NLIMB 4                     /* radix-2^7 balanced limbs */
#define FOLD 13                     /* score fold shift (probe param) */
#define QMAX ((1 << 27) - 1)        /* operand range covered by limbs */

static int64_t h_tab[NTAB];
__constant__ int64_t c_tab[NTAB];

static void build_table(void)
{
    for (int j = 0; j < NTAB; j++)
        h_tab[j] = (int64_t)rint(exp2(-(double)j / NTAB) * (double)(1 << F_T));
}

/* round-to-nearest-even SHIFT: x / 2^n with rne — exact, no fp. */
__host__ __device__ static inline int64_t rne_shr(int64_t x, int n)
{
    int64_t q = x >> n;                      /* floor */
    int64_t r = x - (q << n);
    int64_t half = (int64_t)1 << (n - 1);
    if (r > half || (r == half && (q & 1))) q++;
    return q;
}

__host__ __device__ static inline int64_t rne_div_u(int64_t num, int64_t den)
{
    int64_t q = num / den, r = num - q * den, two_r = r << 1;
    if (two_r > den || (two_r == den && (q & 1))) return q + 1;
    return q;
}

/* balanced radix-2^7 limb split, 4 limbs, digits in [-64,63] except
 * the top which carries the remainder (|top| <= 64 for |v| < 2^27). */
__host__ __device__ static inline void limb4(int32_t v, int8_t out[NLIMB])
{
    int32_t x = v;
    for (int l = 0; l < NLIMB - 1; l++) {
        int32_t d = ((x + 64) & 127) - 64;
        out[l] = (int8_t)d;
        x = (x - d) >> 7;
    }
    out[NLIMB - 1] = (int8_t)x;
}

/* ---------------- scalar reference ---------------------------------- */

static void ref_head(const int32_t *Qm, const int32_t *Km,
                     const uint8_t *valid, int Q, int T,
                     const int32_t *V, int dh,
                     int64_t *sref, int64_t *out, int64_t *den_out)
{
    for (int q = 0; q < Q; q++) {
        for (int t = 0; t < T; t++) {
            int64_t dot = 0;
            for (int d = 0; d < DH; d++)
                dot += (int64_t)Qm[(size_t)q * DH + d]
                     * (int64_t)Km[(size_t)t * DH + d];
            sref[(size_t)q * T + t] = rne_shr(dot, FOLD);
        }
    }
    for (int q = 0; q < Q; q++) {
        const int64_t *s = sref + (size_t)q * T;
        const uint8_t *va = valid + (size_t)q * T;
        int64_t smax = INT64_MIN;
        for (int t = 0; t < T; t++)
            if (va[t] && s[t] > smax) smax = s[t];
        int64_t *o = out + (size_t)q * dh;
        for (int d = 0; d < dh; d++) o[d] = 0;
        if (smax == INT64_MIN) { den_out[q] = 1; continue; }
        int64_t den = 0;
        static int64_t *num = NULL; static int cap = 0;
        if (cap < T) { free(num); num = (int64_t *)malloc((size_t)T * 8); cap = T; }
        for (int t = 0; t < T; t++) {
            int64_t u = va[t] ? smax - s[t] : -1;
            num[t] = (u < 0 || u > ((int64_t)S_SPAN << F_S)) ? 0
                     : h_tab[u & (NTAB - 1)] << (S_SPAN - (u >> F_S));
            den += num[t];
        }
        if (den < 1) den = 1;
        den_out[q] = den;
        for (int t = 0; t < T; t++) {
            if (!num[t]) continue;
            int64_t p = rne_div_u(num[t] << K_P, den);
            for (int d = 0; d < dh; d++)
                o[d] += p * (int64_t)V[(size_t)t * dh + d];
        }
    }
}

/* ---------------- GPU: QK limb GEMM -> folded scores ----------------- */

#define MT 16
/* Q limbs: plane-major [NLIMB][Qp][DH] s8 row-major; K limbs likewise
 * [NLIMB][Tp][DH] (col_major B: b[n*ldb+k] with n=key). One warp per
 * (16q x 16k) tile: 4 k-steps x (4x4 limb pairs -> 7 accumulators). */
__global__ void k_qk(const int8_t *ql, const int8_t *kl,
                     int64_t *sfx, int Qp, int Tp, int T, int Qreal)
{
    using namespace nvcuda::wmma;
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int tiles_t = Tp / MT;
    int tq = warp / tiles_t, tt = warp % tiles_t;
    if (tq * MT >= Qp) return;
    fragment<matrix_a, MT, MT, MT, signed char, row_major> fa;
    fragment<matrix_b, MT, MT, MT, signed char, col_major> fb;
    fragment<accumulator, MT, MT, MT, int> c[7];
    for (int s = 0; s < 7; s++) fill_fragment(c[s], 0);
    for (int k0 = 0; k0 < DH; k0 += MT) {
        for (int j = 0; j < NLIMB; j++) {           /* K limb */
            load_matrix_sync(fb, kl + ((size_t)j * Tp + tt * MT) * DH + k0, DH);
            for (int i = 0; i < NLIMB; i++) {       /* Q limb */
                load_matrix_sync(fa, ql + ((size_t)i * Qp + tq * MT) * DH + k0, DH);
                mma_sync(c[i + j], fa, fb, c[i + j]);
            }
        }
    }
    __shared__ __align__(16) int32_t stg[4][7][MT * MT];
    int wl = (threadIdx.x >> 5) & 3;
    for (int s = 0; s < 7; s++)
        store_matrix_sync(stg[wl][s], c[s], MT, mem_row_major);
    __syncwarp();
    int lane = threadIdx.x & 31;
    for (int e = lane; e < MT * MT; e += 32) {
        int qq = tq * MT + e / MT, kk = tt * MT + e % MT;
        long long dot = 0;
        for (int s = 0; s < 7; s++)
            dot += (long long)stg[wl][s][e] << (7 * s);
        if (qq < Qreal && kk < T)
            sfx[(size_t)qq * T + kk] = rne_shr(dot, FOLD);
    }
}

/* ---------------- softmax stages (proven in probe 1, unchanged) ----- */

__global__ void k_rowmax(const int64_t *S, const uint8_t *valid,
                         int Q, int T, int64_t *rowmax)
{
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= Q) return;
    const int64_t *s = S + (size_t)warp * T;
    const uint8_t *va = valid + (size_t)warp * T;
    long long mx = INT64_MIN;
    for (int t = lane; t < T; t += 32)
        if (va[t] && s[t] > mx) mx = s[t];
    for (int off = 16; off; off >>= 1) {
        long long o = __shfl_down_sync(0xffffffffu, mx, off);
        if (o > mx) mx = o;
    }
    if (lane == 0) rowmax[warp] = mx;
}

__global__ void k_num_den(const int64_t *S, const uint8_t *valid,
                          const int64_t *rowmax, int Q, int T,
                          int64_t *numbuf, int64_t *den)
{
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (warp >= Q) return;
    const int64_t *s = S + (size_t)warp * T;
    const uint8_t *va = valid + (size_t)warp * T;
    int64_t *nb = numbuf + (size_t)warp * T;
    long long smax = rowmax[warp], dsum = 0;
    for (int t = lane; t < T; t += 32) {
        long long nm = 0;
        if (smax != INT64_MIN && va[t]) {
            long long u = smax - s[t];
            if (u >= 0 && u <= ((long long)S_SPAN << F_S))
                nm = c_tab[u & (NTAB - 1)] << (S_SPAN - (u >> F_S));
        }
        nb[t] = nm;
        dsum += nm;
    }
    for (int off = 16; off; off >>= 1)
        dsum += __shfl_down_sync(0xffffffffu, dsum, off);
    if (lane == 0) den[warp] = dsum < 1 ? 1 : dsum;
}

#define WPD 8
__global__ void k_pav(const int64_t *numbuf, const int64_t *den,
                      const int32_t *V, int Q, int T, int dh, int64_t *out)
{
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int slices = (dh + WPD - 1) / WPD;
    int q = warp / slices, sl = warp % slices;
    if (q >= Q) return;
    const int64_t *nb = numbuf + (size_t)q * T;
    long long dn = den[q];
    int d0 = sl * WPD, dn_dh = dh - d0 < WPD ? dh - d0 : WPD;
    long long acc[WPD];
    for (int d = 0; d < WPD; d++) acc[d] = 0;
    for (int t = lane; t < T; t += 32) {
        long long nm = nb[t];
        if (!nm) continue;
        long long p = rne_div_u(nm << K_P, dn);
        const int32_t *v = V + (size_t)t * dh + d0;
        for (int d = 0; d < dn_dh; d++) acc[d] += p * (long long)v[d];
    }
    for (int off = 16; off; off >>= 1)
        for (int d = 0; d < dn_dh; d++)
            acc[d] += __shfl_down_sync(0xffffffffu, acc[d], off);
    if (lane == 0)
        for (int d = 0; d < dn_dh; d++)
            out[(size_t)q * dh + d0 + d] = acc[d];
}

/* ---------------- harness ------------------------------------------- */

static double now_s(void)
{
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}
static uint64_t rng = 0x9E3779B97F4A7C15ULL;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static int run_case(int Q, int T, int bench)
{
    int dh = DH;
    int Qp = (Q + MT - 1) & ~(MT - 1), Tp = (T + MT - 1) & ~(MT - 1);
    int32_t *Qm = (int32_t *)malloc((size_t)Q * DH * 4);
    int32_t *Km = (int32_t *)malloc((size_t)T * DH * 4);
    int32_t *V = (int32_t *)malloc((size_t)T * dh * 4);
    uint8_t *va = (uint8_t *)malloc((size_t)Q * T);
    for (size_t i = 0; i < (size_t)Q * DH; i++)
        Qm[i] = (int32_t)(xr() % (2 * QMAX + 1)) - QMAX;
    for (size_t i = 0; i < (size_t)T * DH; i++)
        Km[i] = (int32_t)(xr() % (2 * QMAX + 1)) - QMAX;
    for (size_t i = 0; i < (size_t)T * dh; i++)
        V[i] = (int32_t)(xr() % 65536) - 32768;
    for (int q = 0; q < Q; q++)
        for (int t = 0; t < T; t++) va[(size_t)q * T + t] = t <= q;

    int64_t *sref = (int64_t *)malloc((size_t)Q * T * 8);
    int64_t *ro = (int64_t *)malloc((size_t)Q * dh * 8);
    int64_t *rd = (int64_t *)malloc((size_t)Q * 8);
    ref_head(Qm, Km, va, Q, T, V, dh, sref, ro, rd);

    /* limb planes, zero-padded */
    int8_t *hq = (int8_t *)calloc((size_t)NLIMB * Qp * DH, 1);
    int8_t *hk = (int8_t *)calloc((size_t)NLIMB * Tp * DH, 1);
    for (int q = 0; q < Q; q++)
        for (int d = 0; d < DH; d++) {
            int8_t l[NLIMB]; limb4(Qm[(size_t)q * DH + d], l);
            for (int i = 0; i < NLIMB; i++)
                hq[((size_t)i * Qp + q) * DH + d] = l[i];
        }
    for (int t = 0; t < T; t++)
        for (int d = 0; d < DH; d++) {
            int8_t l[NLIMB]; limb4(Km[(size_t)t * DH + d], l);
            for (int i = 0; i < NLIMB; i++)
                hk[((size_t)i * Tp + t) * DH + d] = l[i];
        }

    int8_t *dq, *dk; int32_t *dV; uint8_t *dva;
    int64_t *dsfx, *dnum, *dden, *dout, *drm;
    cudaMalloc(&dq, (size_t)NLIMB * Qp * DH);
    cudaMalloc(&dk, (size_t)NLIMB * Tp * DH);
    cudaMalloc(&dV, (size_t)T * dh * 4);
    cudaMalloc(&dva, (size_t)Q * T);
    cudaMalloc(&dsfx, (size_t)Q * T * 8);
    cudaMalloc(&dnum, (size_t)Q * T * 8);
    cudaMalloc(&dden, (size_t)Q * 8);
    cudaMalloc(&dout, (size_t)Q * dh * 8);
    cudaMalloc(&drm, (size_t)Q * 8);
    cudaMemcpy(dq, hq, (size_t)NLIMB * Qp * DH, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk, (size_t)NLIMB * Tp * DH, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V, (size_t)T * dh * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dva, va, (size_t)Q * T, cudaMemcpyHostToDevice);

    int tb = 128, wpb = tb / 32;
    int ntiles = (Qp / MT) * (Tp / MT);
    int slices = (dh + WPD - 1) / WPD;
    double t0 = now_s();
    int iters = bench ? 20 : 1;
    for (int it = 0; it < iters; it++) {
        k_qk<<<(ntiles + wpb - 1) / wpb, tb>>>(dq, dk, dsfx, Qp, Tp, T, Q);
        k_rowmax<<<(Q + wpb - 1) / wpb, tb>>>(dsfx, dva, Q, T, drm);
        k_num_den<<<(Q + wpb - 1) / wpb, tb>>>(dsfx, dva, drm, Q, T, dnum, dden);
        k_pav<<<((size_t)Q * slices + wpb - 1) / wpb, tb>>>(dnum, dden, dV,
                                                            Q, T, dh, dout);
    }
    cudaDeviceSynchronize();
    double dt = (now_s() - t0) / iters;

    int64_t *gs = (int64_t *)malloc((size_t)Q * T * 8);
    int64_t *go = (int64_t *)malloc((size_t)Q * dh * 8);
    int64_t *gd = (int64_t *)malloc((size_t)Q * 8);
    cudaMemcpy(gs, dsfx, (size_t)Q * T * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(go, dout, (size_t)Q * dh * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(gd, dden, (size_t)Q * 8, cudaMemcpyDeviceToHost);

    long bad = 0;
    for (size_t i = 0; i < (size_t)Q * T && bad < 5; i++)
        if (gs[i] != sref[i]) {
            printf("MISMATCH score i=%zu gpu=%lld ref=%lld\n", i,
                   (long long)gs[i], (long long)sref[i]);
            bad++;
        }
    for (int q = 0; q < Q && bad < 5; q++) {
        if (gd[q] != rd[q]) { printf("MISMATCH den q=%d\n", q); bad++; }
        for (int d = 0; d < dh && bad < 5; d++)
            if (go[(size_t)q * dh + d] != ro[(size_t)q * dh + d]) {
                printf("MISMATCH out q=%d d=%d\n", q, d); bad++;
            }
    }
    if (!bad)
        printf("%s Q=%d T=%d dh=%d: %s%.3f ms (%.2f Gpos/s) — scores+out+den bit-identical\n",
               bench ? "BENCH" : "OK", Q, T, dh,
               bench ? "" : "", dt * 1e3, (double)Q * T / dt / 1e9);
    cudaFree(dq); cudaFree(dk); cudaFree(dV); cudaFree(dva);
    cudaFree(dsfx); cudaFree(dnum); cudaFree(dden); cudaFree(dout);
    cudaFree(drm);
    free(Qm); free(Km); free(V); free(va); free(sref); free(ro); free(rd);
    free(hq); free(hk); free(gs); free(go); free(gd);
    return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
    int bench = argc > 1 && !strcmp(argv[1], "--bench");
    build_table();
    cudaMemcpyToSymbol(c_tab, h_tab, sizeof h_tab);
    int fails = 0;
    if (!bench) {
        int shapes[][2] = { {1,1}, {3,7}, {16,16}, {17,33}, {64,129},
                            {128,128}, {33,512}, {257,64} };
        for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++)
            fails += run_case(shapes[i][0], shapes[i][1], 0);
        printf(fails ? "XATTN-PROBE2 FAIL (%d)\n" : "XATTN-PROBE2 ALL OK\n",
               fails);
    } else {
        int bs[][2] = { {128,128}, {512,512}, {512,4096}, {4096,4096} };
        for (size_t i = 0; i < sizeof bs / sizeof bs[0]; i++)
            fails += run_case(bs[i][0], bs[i][1], 1);
    }
    return fails ? 1 : 0;
}

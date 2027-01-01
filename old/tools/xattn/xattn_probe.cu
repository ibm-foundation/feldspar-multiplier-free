/* xattn_probe.cu — GPU exact-attention probe: the two-pass integer
 * softmax_b2 schedule (docs/gpu-exact-attention-design.md), verified
 * bitwise against a verbatim scalar reference before any timing.
 *
 * Scope (r19 — the risky new stage only): scores ARRIVE as fixed-point
 * int64 on the 2^-F_S grid (synthesized here; producing them via limb
 * GEMMs is already-gated tech, dq-cuda-mma). The probe verifies the
 * max -> window -> shift x table -> den -> rne_div -> pxV pipeline
 * under tiling, including the edge cases that break naive tilings:
 * max ties, u exactly at the window boundary, all-masked rows,
 * denominator clamp, rne ties.
 *
 * Semantics mirrored VERBATIM from tools/attn/attn_incodec.py
 * softmax_b2_windowed (S_SPAN=16, F_S=8, F_T=20, K_P=24,
 * RECIP=intdiv_rne). The table is built ONCE on the host and shared by
 * reference and GPU — table-vs-Python equality is a separate gate
 * (test_softmax_b2 vectors), not this probe's question.
 *
 * Exactness of the tiling: integer adds associate, so any tile order
 * of den and pxV equals the sequential order; num_t depends only on
 * (s_t, s_max_final) — pass 1 finds s_max exactly (integer max is
 * order-free), pass 2 stages num for the row and accumulates den,
 * then p_t = rne_div(num_t << K_P, den) and out[d] += p_t * v_t[d]
 * in int64. Bitwise equality is CHECKED, not argued.
 *
 * Build: nvcc -O3 -arch=sm_90 -o xattn_probe xattn_probe.cu
 * Run: ./xattn_probe [--bench]
 */
#include <cuda_runtime.h>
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

static int64_t h_tab[NTAB];
__constant__ int64_t c_tab[NTAB];

static void build_table(void)
{
    for (int j = 0; j < NTAB; j++)
        h_tab[j] = (int64_t)rint(exp2(-(double)j / NTAB) * (double)(1 << F_T));
}

/* round-to-nearest-even integer division, nonneg operands (num>=0,den>=1) */
__host__ __device__ static inline int64_t rne_div_u(int64_t num, int64_t den)
{
    int64_t q = num / den;
    int64_t r = num - q * den;
    int64_t two_r = r << 1;
    if (two_r > den) return q + 1;
    if (two_r == den && (q & 1)) return q + 1;
    return q;
}

/* ---------------- scalar reference (host, sequential, verbatim) ----- */

static void ref_row(const int64_t *s, const uint8_t *valid, int T,
                    const int32_t *V, int dh, int64_t *out, int64_t *den_out)
{
    int64_t smax = INT64_MIN;
    for (int t = 0; t < T; t++)
        if (valid[t] && s[t] > smax) smax = s[t];
    int64_t den = 0;
    if (smax == INT64_MIN) {                 /* all masked */
        for (int d = 0; d < dh; d++) out[d] = 0;
        *den_out = 1;
        return;
    }
    /* num pass */
    static int64_t *num = NULL;
    static int cap = 0;
    if (cap < T) { free(num); num = (int64_t *)malloc((size_t)T * 8); cap = T; }
    for (int t = 0; t < T; t++) {
        int64_t u = valid[t] ? smax - s[t] : -1;
        if (u < 0 || u > ((int64_t)S_SPAN << F_S)) { num[t] = 0; continue; }
        int64_t i = u >> F_S, j = u & (NTAB - 1);
        num[t] = h_tab[j] << (S_SPAN - i);
    }
    for (int t = 0; t < T; t++) den += num[t];
    if (den < 1) den = 1;
    for (int d = 0; d < dh; d++) out[d] = 0;
    for (int t = 0; t < T; t++) {
        if (!num[t]) continue;
        int64_t p = rne_div_u(num[t] << K_P, den);
        for (int d = 0; d < dh; d++)
            out[d] += p * (int64_t)V[(size_t)t * dh + d];
    }
    *den_out = den;
}

/* ---------------- GPU two-pass ------------------------------------- */

/* pass 1: per query row, tiled integer max over valid positions.
 * warp per row, lane-strided, shuffle-reduce — order-free. */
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

/* pass 2a: stage num for the row, accumulate den (order-free int64). */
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
    long long smax = rowmax[warp];
    long long dsum = 0;
    for (int t = lane; t < T; t += 32) {
        long long nm = 0;
        if (smax != INT64_MIN && va[t]) {
            long long u = smax - s[t];
            if (u >= 0 && u <= ((long long)S_SPAN << F_S)) {
                long long i = u >> F_S, j = u & (NTAB - 1);
                nm = c_tab[j] << (S_SPAN - i);
            }
        }
        nb[t] = nm;
        dsum += nm;
    }
    for (int off = 16; off; off >>= 1)
        dsum += __shfl_down_sync(0xffffffffu, dsum, off);
    if (lane == 0) den[warp] = dsum < 1 ? 1 : dsum;
}

/* pass 2b: out[d] = sum_t rne_div(num<<K_P, den) * v[t][d]; warp per
 * (row, d-slice): lane-strided t, int64 accumulate, shuffle-reduce.
 * One warp handles WPD dims to amortize the p recompute. */
#define WPD 8
__global__ void k_pav(const int64_t *numbuf, const int64_t *den,
                      const int32_t *V, int Q, int T, int dh,
                      int64_t *out)
{
    int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int slices = (dh + WPD - 1) / WPD;
    int q = warp / slices, sl = warp % slices;
    if (q >= Q) return;
    const int64_t *nb = numbuf + (size_t)q * T;
    long long dn = den[q];
    int d0 = sl * WPD;
    int dn_dh = dh - d0 < WPD ? dh - d0 : WPD;
    long long acc[WPD];
    for (int d = 0; d < WPD; d++) acc[d] = 0;
    for (int t = lane; t < T; t += 32) {
        long long nm = nb[t];
        if (!nm) continue;
        long long p = rne_div_u(nm << K_P, dn);
        const int32_t *v = V + (size_t)t * dh + d0;
        for (int d = 0; d < dn_dh; d++)
            acc[d] += p * (long long)v[d];
    }
    for (int off = 16; off; off >>= 1)
        for (int d = 0; d < dn_dh; d++)
            acc[d] += __shfl_down_sync(0xffffffffu, acc[d], off);
    if (lane == 0)
        for (int d = 0; d < dn_dh; d++)
            out[(size_t)q * dh + d0 + d] = acc[d];
}

/* ---------------- harness ------------------------------------------ */

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + 1e-9 * ts.tv_nsec;
}

static uint64_t rng = 0x2545F4914F6CDD1DULL;
static uint64_t xr(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return rng; }

static int run_case(int Q, int T, int dh, int mode, int bench)
{
    /* mode 0: random causal; 1: max-tie + boundary adversarial;
     * 2: rows fully masked; 3: single-position rows */
    size_t sn = (size_t)Q * T;
    int64_t *S = (int64_t *)malloc(sn * 8);
    uint8_t *va = (uint8_t *)malloc(sn);
    int32_t *V = (int32_t *)malloc((size_t)T * dh * 4);
    for (size_t i = 0; i < (size_t)T * dh; i++)
        V[i] = (int32_t)(xr() % 65536) - 32768;
    for (int q = 0; q < Q; q++)
        for (int t = 0; t < T; t++) {
            size_t i = (size_t)q * T + t;
            va[i] = mode == 2 ? 0 : (mode == 3 ? (t == q % T) : t <= q);
            long long base = (long long)(xr() % (6 * (S_SPAN << F_S)))
                             - 3 * (S_SPAN << F_S);
            if (mode == 1) {
                /* force max ties and exact window-boundary u values */
                int r = (int)(xr() % 4);
                base = r == 0 ? 1000
                     : r == 1 ? 1000 - ((long long)S_SPAN << F_S)
                     : r == 2 ? 1000 - ((long long)S_SPAN << F_S) - 1
                     : 999;
            }
            S[i] = base;
        }

    int64_t *ro = (int64_t *)malloc((size_t)Q * dh * 8);
    int64_t *rd = (int64_t *)malloc((size_t)Q * 8);
    for (int q = 0; q < Q; q++)
        ref_row(S + (size_t)q * T, va + (size_t)q * T, T, V, dh,
                ro + (size_t)q * dh, rd + q);

    int64_t *dS, *dnum, *dden, *dout, *drm;
    uint8_t *dva; int32_t *dV;
    cudaMalloc(&dS, sn * 8); cudaMalloc(&dva, sn);
    cudaMalloc(&dV, (size_t)T * dh * 4);
    cudaMalloc(&dnum, sn * 8); cudaMalloc(&dden, (size_t)Q * 8);
    cudaMalloc(&dout, (size_t)Q * dh * 8); cudaMalloc(&drm, (size_t)Q * 8);
    cudaMemcpy(dS, S, sn * 8, cudaMemcpyHostToDevice);
    cudaMemcpy(dva, va, sn, cudaMemcpyHostToDevice);
    cudaMemcpy(dV, V, (size_t)T * dh * 4, cudaMemcpyHostToDevice);

    int tb = 128, wpb = tb / 32;
    int slices = (dh + WPD - 1) / WPD;
    double t0 = now_s();
    int iters = bench ? 20 : 1;
    for (int it = 0; it < iters; it++) {
        k_rowmax<<<(Q + wpb - 1) / wpb, tb>>>(dS, dva, Q, T, drm);
        k_num_den<<<(Q + wpb - 1) / wpb, tb>>>(dS, dva, drm, Q, T, dnum, dden);
        k_pav<<<((size_t)Q * slices + wpb - 1) / wpb, tb>>>(dnum, dden, dV,
                                                            Q, T, dh, dout);
    }
    cudaDeviceSynchronize();
    double dt = (now_s() - t0) / iters;

    int64_t *go = (int64_t *)malloc((size_t)Q * dh * 8);
    int64_t *gd = (int64_t *)malloc((size_t)Q * 8);
    cudaMemcpy(go, dout, (size_t)Q * dh * 8, cudaMemcpyDeviceToHost);
    cudaMemcpy(gd, dden, (size_t)Q * 8, cudaMemcpyDeviceToHost);

    long bad = 0;
    for (int q = 0; q < Q && bad < 5; q++) {
        if (gd[q] != rd[q]) {
            printf("MISMATCH den q=%d gpu=%lld ref=%lld\n", q,
                   (long long)gd[q], (long long)rd[q]);
            bad++;
        }
        for (int d = 0; d < dh; d++)
            if (go[(size_t)q * dh + d] != ro[(size_t)q * dh + d]) {
                printf("MISMATCH out q=%d d=%d gpu=%lld ref=%lld\n", q, d,
                       (long long)go[(size_t)q * dh + d],
                       (long long)ro[(size_t)q * dh + d]);
                if (++bad >= 5) break;
            }
    }
    if (!bad && bench)
        printf("BENCH Q=%d T=%d dh=%d: %.3f ms  (%.2f Gpos/s)\n", Q, T, dh,
               dt * 1e3, (double)Q * T / dt / 1e9);
    if (!bad && !bench)
        printf("OK Q=%d T=%d dh=%d mode=%d — bit-identical (out + den)\n",
               Q, T, dh, mode);
    cudaFree(dS); cudaFree(dva); cudaFree(dV); cudaFree(dnum);
    cudaFree(dden); cudaFree(dout); cudaFree(drm);
    free(S); free(va); free(V); free(ro); free(rd); free(go); free(gd);
    return bad ? 1 : 0;
}

int main(int argc, char **argv)
{
    int bench = argc > 1 && !strcmp(argv[1], "--bench");
    build_table();
    cudaMemcpyToSymbol(c_tab, h_tab, sizeof h_tab);
    int fails = 0;
    if (!bench) {
        int shapes[][3] = { {1,1,8}, {3,7,8}, {16,32,64}, {64,129,64},
                            {128,128,64}, {33,512,64}, {257,64,128} };
        for (size_t i = 0; i < sizeof shapes / sizeof shapes[0]; i++)
            for (int mode = 0; mode < 4; mode++)
                fails += run_case(shapes[i][0], shapes[i][1], shapes[i][2],
                                  mode, 0);
        printf(fails ? "XATTN-PROBE FAIL (%d)\n" : "XATTN-PROBE ALL OK\n",
               fails);
    } else {
        int bs[][3] = { {128,128,64}, {512,512,64}, {512,4096,64},
                        {4096,4096,64} };
        for (size_t i = 0; i < sizeof bs / sizeof bs[0]; i++)
            fails += run_case(bs[i][0], bs[i][1], bs[i][2], 0, 1);
    }
    return fails ? 1 : 0;
}

/* cuda_profile_bench.cu — where does coded-weight GEMV land against the
 * standard inference profiles on an NVIDIA GPU?
 *
 * Standalone traffic-profile bench (SYNTHETIC: random bytes, no codec
 * semantics — the exactness story lives in fc_gemv_test; this measures
 * the memory-bound decode regime only). One thread per output row, K
 * scalar weights per row, activations resident float. Weight formats:
 *
 *   fp32   4   B/weight   float MAC
 *   bf16   2   B/weight   __nv_bfloat16 -> float FMA
 *   fp8    1   B/weight   __nv_fp8_e4m3 -> float FMA
 *   i16    2   B/weight   int16 cache, integer MAC (dq-cuda class)
 *   c16    0.5 B/weight   uint16 id per 4-weight chunk + 512 KiB
 *                         id->int16x4 table (dq-cuda-c16 class)
 *
 * At batch-1 decode every one of these is bandwidth-bound at large
 * shapes, so ms should track bytes/weight; the interesting number is
 * how much of the 4x (vs bf16) / 2x (vs fp8) traffic advantage the c16
 * form actually converts.
 *
 * Build: nvcc -O3 -arch=<sm> -o cuda_profile_bench cuda_profile_bench.cu
 */
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#if __CUDACC_VER_MAJOR__ >= 12 || (__CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 8)
#include <cuda_fp8.h>
#define HAVE_FP8 1
#else
#define HAVE_FP8 0
#endif
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), \
            __FILE__, __LINE__); exit(1); } } while (0)

__device__ __forceinline__ float warp_sum(float v)
{
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ long long warp_sum_ll(long long v)
{
    for (int o = 16; o; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);
    return v;
}

/* one WARP per output row; lanes stride K with coalesced loads */
__global__ void g_fp32(const float *w, const float *x, float *out,
                       int m, int K)
{
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (r >= m) return;
    const float *wr = w + (size_t)r * K;
    float a = 0.f;
    for (int i = lane; i < K; i += 32) a = fmaf(wr[i], x[i], a);
    a = warp_sum(a);
    if (!lane) out[r] = a;
}

__global__ void g_bf16(const __nv_bfloat16 *w, const float *x, float *out,
                       int m, int K)
{
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (r >= m) return;
    const __nv_bfloat16 *wr = w + (size_t)r * K;
    float a = 0.f;
    for (int i = lane; i < K; i += 32)
        a = fmaf(__bfloat162float(wr[i]), x[i], a);
    a = warp_sum(a);
    if (!lane) out[r] = a;
}

#if HAVE_FP8
__global__ void g_fp8(const __nv_fp8_e4m3 *w, const float *x, float *out,
                      int m, int K)
{
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (r >= m) return;
    const __nv_fp8_e4m3 *wr = w + (size_t)r * K;
    float a = 0.f;
    for (int i = lane; i < K; i += 32) a = fmaf((float)wr[i], x[i], a);
    a = warp_sum(a);
    if (!lane) out[r] = a;
}
#endif

__global__ void g_i16(const int16_t *w, const int32_t *x, int64_t *out,
                      int m, int K)
{
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (r >= m) return;
    const int16_t *wr = w + (size_t)r * K;
    long long a64 = 0; int a32 = 0; int n = 0;
    for (int i = lane; i < K; i += 32) {
        a32 += (int)wr[i] * x[i];
        if (++n == 128) { a64 += a32; a32 = 0; n = 0; }
    }
    a64 = warp_sum_ll(a64 + a32);
    if (!lane) out[r] = a64;
}

__global__ void g_c16(const uint16_t *ids, const short4 *table,
                      const int32_t *x, int64_t *out, int m, int C)
{
    int r = blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    int lane = threadIdx.x & 31;
    if (r >= m) return;
    const uint16_t *ir = ids + (size_t)r * C;
    long long a64 = 0; int a32 = 0; int n = 0;
    for (int c = lane; c < C; c += 32) {
        short4 w = table[ir[c]];
        const int32_t *xc = x + 4 * c;
        a32 += (int)w.x * xc[0] + (int)w.y * xc[1]
             + (int)w.z * xc[2] + (int)w.w * xc[3];
        if (++n == 32) { a64 += a32; a32 = 0; n = 0; }
    }
    a64 = warp_sum_ll(a64 + a32);
    if (!lane) out[r] = a64;
}

static float bench(void (*launch)(void), int iters)
{
    cudaEvent_t t0, t1;
    CK(cudaEventCreate(&t0)); CK(cudaEventCreate(&t1));
    float best = 1e9f;
    for (int i = 0; i < iters + 5; i++) {
        CK(cudaEventRecord(t0));
        launch();
        CK(cudaEventRecord(t1));
        CK(cudaEventSynchronize(t1));
        float ms; CK(cudaEventElapsedTime(&ms, t0, t1));
        if (i >= 5 && ms < best) best = ms;
    }
    cudaEventDestroy(t0); cudaEventDestroy(t1);
    return best;
}

/* launch closures via globals (C-style) */
static int g_m, g_K, g_C;
static float *d_w32, *d_x32, *d_o32;
static __nv_bfloat16 *d_wb;
#if HAVE_FP8
static __nv_fp8_e4m3 *d_w8;
#endif
static int16_t *d_wi; static int32_t *d_xi; static int64_t *d_oi;
static uint16_t *d_ids; static short4 *d_tab;

static void L32(void)  { g_fp32<<<(g_m+7)/8,256>>>(d_w32, d_x32, d_o32, g_m, g_K); }
static void Lb16(void) { g_bf16<<<(g_m+7)/8,256>>>(d_wb, d_x32, d_o32, g_m, g_K); }
#if HAVE_FP8
static void L8(void)   { g_fp8<<<(g_m+7)/8,256>>>(d_w8, d_x32, d_o32, g_m, g_K); }
#endif
static void Li16(void) { g_i16<<<(g_m+7)/8,256>>>(d_wi, d_xi, d_oi, g_m, g_K); }
static void Lc16(void) { g_c16<<<(g_m+7)/8,256>>>(d_ids, d_tab, d_xi, d_oi, g_m, g_C); }

int main(int argc, char **argv)
{
    int shapes[][2] = {{4096, 16384}, {8192, 8192}, {16384, 16384},
                       {2048, 2048}};
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    /* memoryClockRate was removed in CUDA 13; report achieved GB/s only */
    printf("device: %s, %d SMs, bus %d-bit\n", prop.name,
           prop.multiProcessorCount, prop.memoryBusWidth);
    printf("%-14s %8s %8s %8s %8s %8s | ratios vs bf16\n",
           "shape(m,K)", "fp32", "bf16", "fp8", "i16", "c16");
    for (size_t si = 0; si < sizeof shapes / sizeof *shapes; si++) {
        g_m = shapes[si][0]; g_K = shapes[si][1]; g_C = g_K / 4;
        size_t nw = (size_t)g_m * g_K;
        CK(cudaMalloc(&d_w32, nw * 4)); CK(cudaMalloc(&d_x32, g_K * 4));
        CK(cudaMalloc(&d_o32, g_m * 4)); CK(cudaMalloc(&d_wb, nw * 2));
#if HAVE_FP8
        CK(cudaMalloc(&d_w8, nw));
#endif
        CK(cudaMalloc(&d_wi, nw * 2)); CK(cudaMalloc(&d_xi, g_K * 4));
        CK(cudaMalloc(&d_oi, g_m * 8));
        CK(cudaMalloc(&d_ids, (size_t)g_m * g_C * 2));
        CK(cudaMalloc(&d_tab, 65536 * sizeof(short4)));
        /* fill with pseudo-random bytes; values are irrelevant to traffic */
        CK(cudaMemset(d_w32, 0x3c, nw * 4));
        CK(cudaMemset(d_x32, 0x3c, g_K * 4));
        CK(cudaMemset(d_wb, 0x3c, nw * 2));
#if HAVE_FP8
        CK(cudaMemset(d_w8, 0x35, nw));
#endif
        CK(cudaMemset(d_wi, 0x01, nw * 2));
        CK(cudaMemset(d_xi, 0x01, g_K * 4));
        CK(cudaMemset(d_ids, 0x37, (size_t)g_m * g_C * 2));
        CK(cudaMemset(d_tab, 0x01, 65536 * sizeof(short4)));

        float t32 = bench(L32, 30), tb = bench(Lb16, 30);
#if HAVE_FP8
        float t8 = bench(L8, 30);
#else
        float t8 = -1.f;
#endif
        float ti = bench(Li16, 30), tc = bench(Lc16, 30);
        printf("(%5d,%6d) %8.3f %8.3f %8.3f %8.3f %8.3f | "
               "fp32 %.2fx fp8 %.2fx i16 %.2fx c16 %.2fx  "
               "[c16 wgt GB/s %.0f]\n",
               g_m, g_K, t32, tb, t8, ti, tc,
               tb / t32, t8 > 0 ? tb / t8 : 0.f, tb / ti, tb / tc,
               ((size_t)g_m * g_C * 2) / tc / 1e6);
        cudaFree(d_w32); cudaFree(d_x32); cudaFree(d_o32); cudaFree(d_wb);
#if HAVE_FP8
        cudaFree(d_w8);
#endif
        cudaFree(d_wi); cudaFree(d_xi); cudaFree(d_oi);
        cudaFree(d_ids); cudaFree(d_tab);
    }
    printf("note: ratios >1 mean the column is FASTER than bf16.\n");
    return 0;
}

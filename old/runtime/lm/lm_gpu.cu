/* lm_gpu.cu — GPU offload for the fp32 LOGITS HEAD (decode's measured
 * 24% share at 7 ms/token even threaded, job 1442726). NOT attention:
 * this file computes the lm_head projection only.
 *
 * BIT-EXACTNESS ARGUMENT: the CPU head is, per vocab row, a
 * sequential fp32 chain `s = fma-free (s + w[i]*x[i])` (the runtime
 * builds with -ffp-contract=off) followed by one multiply. The kernel
 * runs ONE THREAD PER ROW executing the same chain with explicit
 * __fmul_rn/__fadd_rn (round-to-nearest, no fusion) — identical IEEE
 * ops in identical order produce identical bits on any conforming
 * device. No reduction reassociation exists to go wrong. The engine
 * parity gates (kernel parity, prefill parity) compare logits bitwise
 * every run and would catch any deviation.
 *
 * Opt-in: FC_GPU_HEAD=1 (default off). Any CUDA error at init or run
 * returns nonzero and the caller keeps the CPU path — degrade
 * loudly-equal. */
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {

typedef struct {
    float *d_w;                 /* V x D fp32 head, resident */
    float *d_x;                 /* D activations */
    float *d_y;                 /* V logits */
    float *h_y;                 /* pinned staging */
    int V, D;
} lm_gpu_head;

__global__ static void k_head(const float *w, const float *x, float *y,
                              int V, int D, float inv_ls)
{
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= V) return;
    const float *wr = w + (size_t)t * D;
    float s = 0.f;
    for (int i = 0; i < D; i++)
        s = __fadd_rn(s, __fmul_rn(wr[i], x[i]));
    y[t] = __fmul_rn(s, inv_ls);
}

void *lm_gpu_head_init(const float *w, int V, int D)
{
    const char *e = getenv("FC_GPU_HEAD");
    if (!e || !*e || *e == '0') return NULL;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return NULL;
    lm_gpu_head *h = (lm_gpu_head *)calloc(1, sizeof *h);
    if (!h) return NULL;
    h->V = V; h->D = D;
    size_t wb = (size_t)V * D * sizeof(float);
    if (cudaMalloc(&h->d_w, wb) != cudaSuccess ||
        cudaMalloc(&h->d_x, (size_t)D * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&h->d_y, (size_t)V * sizeof(float)) != cudaSuccess ||
        cudaMallocHost((void **)&h->h_y,
                       (size_t)V * sizeof(float)) != cudaSuccess ||
        cudaMemcpy(h->d_w, w, wb, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (h->d_w) cudaFree(h->d_w);
        if (h->d_x) cudaFree(h->d_x);
        if (h->d_y) cudaFree(h->d_y);
        if (h->h_y) cudaFreeHost(h->h_y);
        free(h);
        return NULL;
    }
    fprintf(stderr, "lm_gpu: head resident on device (%d x %d fp32, "
            "%.2f GiB; bit-exact per-row sequential chain)\n",
            V, D, wb / 1073741824.0);
    return h;
}

void lm_gpu_head_free(void *hp)
{
    lm_gpu_head *h = (lm_gpu_head *)hp;
    if (!h) return;
    cudaFree(h->d_w); cudaFree(h->d_x); cudaFree(h->d_y);
    cudaFreeHost(h->h_y);
    free(h);
}

int lm_gpu_head_run(void *hp, const float *xn, float *logits, float inv_ls)
{
    lm_gpu_head *h = (lm_gpu_head *)hp;
    if (!h) return -1;
    if (cudaMemcpy(h->d_x, xn, (size_t)h->D * sizeof(float),
                   cudaMemcpyHostToDevice) != cudaSuccess) return -1;
    int tb = 256, nb = (h->V + tb - 1) / tb;
    k_head<<<nb, tb>>>(h->d_w, h->d_x, h->d_y, h->V, h->D, inv_ls);
    if (cudaMemcpy(h->h_y, h->d_y, (size_t)h->V * sizeof(float),
                   cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    for (int i = 0; i < h->V; i++) logits[i] = h->h_y[i];
    return 0;
}

} /* extern "C" */

/* ================= resident batch spine (FC_GPU_SPINE=1) =============
 *
 * Keeps the batch activations on device across quantize / permute /
 * coded GEMM / epilogue; the host sees only the fp32 results (and
 * runs attention + silu — the bit-exactness-constrained
 * transcendentals — plus the per-token EXPONENT DECISION, which goes
 * through the same glibc log2f expression as grid_quant so the
 * quantization grid is bit-identical to the CPU path; everything
 * device-side is deterministic IEEE, __fmul_rn/__fadd_rn where the
 * CPU order must be matched). The prefill/kernel parity gates verify
 * bitwise on every run. NOT attention: no attention math lives here. */

__global__ static void k_sp_amax(const float *X, float *amax,
                                 uint32_t M, uint32_t n)
{
    __shared__ float sm[256];
    uint32_t t = blockIdx.x;
    const float *x = X + (size_t)t * n;
    float mx = 0.f;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = fabsf(x[i]);
        if (v > mx) mx = v;
    }
    sm[threadIdx.x] = mx;
    __syncthreads();
    for (uint32_t s = blockDim.x / 2; s; s >>= 1) {
        if (threadIdx.x < s && sm[threadIdx.x + s] > sm[threadIdx.x])
            sm[threadIdx.x] = sm[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) amax[t] = sm[0];
}

/* xq = clip(lrintf(x * inv[t])); inv is an exact power of two so the
 * product rounds identically to the CPU's x*inv; lrintf = rint =
 * round-nearest-even on both. inv[t] == 0 marks an all-zero token
 * (xq stays 0). Clips counted atomically (order-free sum). */
__global__ static void k_sp_scale(const float *X, const float *inv,
                                  int32_t *xq, uint32_t M, uint32_t n,
                                  int32_t cap, unsigned int *clips)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * n) return;
    uint32_t t = (uint32_t)(i / n);
    float iv = inv[t];
    long q = iv == 0.f ? 0 : lrintf(__fmul_rn(X[i], iv));
    if (q > cap)  { q = cap;  atomicAdd(clips, 1u); }
    if (q < -cap) { q = -cap; atomicAdd(clips, 1u); }
    xq[i] = (int32_t)q;
}

__global__ static void k_sp_perm(const int32_t *xq, const int32_t *perm,
                                 int32_t *xp, uint32_t M, uint32_t n)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * n) return;
    uint32_t t = (uint32_t)(i / n), j = (uint32_t)(i % n);
    xp[i] = xq[(size_t)t * n + perm[j]];
}

/* y = ((float)acc * rscale[r]) * xs[t] [+ bias[r]] — the CPU epilogue's
 * exact op order with explicit round-to-nearest ops; xs[t] = 2^e exact.
 * xs[t] == 0 marks an all-zero token: y = bias (or 0). */
__global__ static void k_sp_epi(const int64_t *acc, const float *rscale,
                                const float *bias, const float *xs,
                                float *Y, uint32_t M, uint32_t rows)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * rows) return;
    uint32_t t = (uint32_t)(i / rows), r = (uint32_t)(i % rows);
    float xst = xs[t];
    if (xst == 0.f) {
        Y[i] = bias ? bias[r] : 0.f;
        return;
    }
    float v = __fmul_rn(__fmul_rn((float)acc[i], rscale[r]), xst);
    Y[i] = bias ? __fadd_rn(v, bias[r]) : v;
}

extern "C" {
#include "../kernels/gemv/fc_gemv.h"
}

#define LM_SP_MAXM 4096

extern "C" {

typedef struct {
    float   *d_X;   size_t c_X;
    float   *d_amax, *d_inv, *d_xs;      /* LM_SP_MAXM each */
    int32_t *d_xq;  size_t c_xq;
    int32_t *d_xp;  size_t c_xp;
    int64_t *d_acc; size_t c_acc;
    float   *d_Y;   size_t c_Y;
    float   *h_amax;                     /* pinned, 3*LM_SP_MAXM */
    float   *h_Y;   size_t c_hY;
    unsigned int *d_clips;
    uint32_t q_M, q_n;                   /* current quantized input */
    int      have_q;
} lm_spine;

typedef struct { int32_t *perm; float *rscale, *bias; } lm_matdev;

static int sp_grow(void **buf, size_t *cap, size_t bytes, int host)
{
    if (*cap >= bytes) return 0;
    if (*buf) {
        if (host) cudaFreeHost(*buf); else cudaFree(*buf);
        *buf = NULL;
    }
    cudaError_t rc = host ? cudaMallocHost(buf, bytes)
                          : cudaMalloc(buf, bytes);
    *cap = rc == cudaSuccess ? bytes : 0;
    return *cap ? 0 : -1;
}

void *lm_gpu_spine_new(void)
{
    const char *e = getenv("FC_GPU_SPINE");
    if (!e || !*e || *e == '0') return NULL;
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return NULL;
    lm_spine *sp = (lm_spine *)calloc(1, sizeof *sp);
    if (!sp) return NULL;
    if (cudaMalloc(&sp->d_clips, 4) != cudaSuccess ||
        cudaMalloc(&sp->d_amax, LM_SP_MAXM * 4) != cudaSuccess ||
        cudaMalloc(&sp->d_inv, LM_SP_MAXM * 4) != cudaSuccess ||
        cudaMalloc(&sp->d_xs, LM_SP_MAXM * 4) != cudaSuccess ||
        cudaMallocHost((void **)&sp->h_amax,
                       3 * LM_SP_MAXM * 4) != cudaSuccess) {
        cudaFree(sp->d_clips); cudaFree(sp->d_amax);
        cudaFree(sp->d_inv); cudaFree(sp->d_xs);
        if (sp->h_amax) cudaFreeHost(sp->h_amax);
        free(sp);
        return NULL;
    }
    cudaMemset(sp->d_clips, 0, 4);
    fprintf(stderr, "lm_gpu: resident batch spine enabled\n");
    return sp;
}

void lm_gpu_spine_free(void *p)
{
    lm_spine *sp = (lm_spine *)p;
    if (!sp) return;
    cudaFree(sp->d_X); cudaFree(sp->d_amax); cudaFree(sp->d_inv);
    cudaFree(sp->d_xs); cudaFree(sp->d_xq); cudaFree(sp->d_xp);
    cudaFree(sp->d_acc); cudaFree(sp->d_Y); cudaFree(sp->d_clips);
    cudaFreeHost(sp->h_amax); cudaFreeHost(sp->h_Y);
    free(sp);
}

void lm_gpu_spine_matfree(void *mdp)
{
    lm_matdev *md = (lm_matdev *)mdp;
    if (!md) return;
    cudaFree(md->perm); cudaFree(md->rscale); cudaFree(md->bias);
    free(md);
}

/* One spine batch step. `fresh` nonzero = X carries NEW data: upload,
 * reduce amax, let exponent_cb (grid_quant's own host expression)
 * decide inv/xs per token, quantize. fresh == 0 = reuse the quantized
 * input from the previous call (q/k/v share one input; gate/up too —
 * freshness is the CALLER's knowledge, never inferred from pointers:
 * the engine reuses buffers with new contents every layer).
 * Returns 0 (Y filled, clips accumulated), -1 = run the host path. */
int lm_gpu_spine_gemv_batch(void *spv, fc_kctx *kc, const float *X,
                            uint32_t M, uint32_t n, uint32_t rows,
                            const int32_t *perm, const float *rscale,
                            const float *bias, void **mat_cache,
                            float *Y, int fresh,
                            void (*exponent_cb)(const float *amax,
                                                uint32_t M, float *inv,
                                                float *xs, void *ud),
                            void *ud, long *clips_out, int32_t cap)
{
    lm_spine *sp = (lm_spine *)spv;
    if (!sp || M > LM_SP_MAXM) return -1;
    size_t xe = (size_t)M * n;

    lm_matdev *md = (lm_matdev *)*mat_cache;
    if (!md) {
        md = (lm_matdev *)calloc(1, sizeof *md);
        if (!md) return -1;
        int ok = 1;
        if (perm)
            ok = cudaMalloc(&md->perm, (size_t)n * 4) == cudaSuccess &&
                 cudaMemcpy(md->perm, perm, (size_t)n * 4,
                            cudaMemcpyHostToDevice) == cudaSuccess;
        if (ok)
            ok = cudaMalloc(&md->rscale, (size_t)rows * 4) == cudaSuccess &&
                 cudaMemcpy(md->rscale, rscale, (size_t)rows * 4,
                            cudaMemcpyHostToDevice) == cudaSuccess;
        if (ok && bias)
            ok = cudaMalloc(&md->bias, (size_t)rows * 4) == cudaSuccess &&
                 cudaMemcpy(md->bias, bias, (size_t)rows * 4,
                            cudaMemcpyHostToDevice) == cudaSuccess;
        if (!ok) { lm_gpu_spine_matfree(md); return -1; }
        *mat_cache = md;
    }

    if (fresh || !sp->have_q || sp->q_M != M || sp->q_n != n) {
        if (sp_grow((void **)&sp->d_X, &sp->c_X, xe * 4, 0) ||
            sp_grow((void **)&sp->d_xq, &sp->c_xq, xe * 4, 0))
            return -1;
        if (cudaMemcpy(sp->d_X, X, xe * 4,
                       cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        k_sp_amax<<<M, 256>>>(sp->d_X, sp->d_amax, M, n);
        if (cudaMemcpy(sp->h_amax, sp->d_amax, (size_t)M * 4,
                       cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
        float *h_inv = sp->h_amax + LM_SP_MAXM;
        float *h_xs = sp->h_amax + 2 * LM_SP_MAXM;
        exponent_cb(sp->h_amax, M, h_inv, h_xs, ud);
        if (cudaMemcpy(sp->d_inv, h_inv, (size_t)M * 4,
                       cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(sp->d_xs, h_xs, (size_t)M * 4,
                       cudaMemcpyHostToDevice) != cudaSuccess) return -1;
        uint32_t tb = 256, nb = (uint32_t)((xe + tb - 1) / tb);
        k_sp_scale<<<nb, tb>>>(sp->d_X, sp->d_inv, sp->d_xq, M,
                               n, cap, sp->d_clips);
        sp->q_M = M; sp->q_n = n; sp->have_q = 1;
    }

    const int32_t *xin = sp->d_xq;
    if (md->perm) {
        if (sp_grow((void **)&sp->d_xp, &sp->c_xp, xe * 4, 0)) return -1;
        uint32_t tb = 256, nb = (uint32_t)((xe + tb - 1) / tb);
        k_sp_perm<<<nb, tb>>>(sp->d_xq, md->perm, sp->d_xp, M, n);
        xin = sp->d_xp;
    }

    size_t ye = (size_t)M * rows;
    if (sp_grow((void **)&sp->d_acc, &sp->c_acc, ye * 8, 0) ||
        sp_grow((void **)&sp->d_Y, &sp->c_Y, ye * 4, 0) ||
        sp_grow((void **)&sp->h_Y, &sp->c_hY, ye * 4, 1))
        return -1;
    if (fc_gemv_batch_dev(kc, xin, M, sp->d_acc, NULL) != 0)
        return -1;                       /* no device path: host fallback */
    {
        uint32_t tb = 256, nb = (uint32_t)((ye + tb - 1) / tb);
        k_sp_epi<<<nb, tb>>>(sp->d_acc, md->rscale, md->bias, sp->d_xs,
                             sp->d_Y, M, rows);
    }
    if (cudaMemcpy(sp->h_Y, sp->d_Y, ye * 4,
                   cudaMemcpyDeviceToHost) != cudaSuccess) return -1;
    memcpy(Y, sp->h_Y, ye * 4);

    unsigned int c = 0;
    if (cudaMemcpy(&c, sp->d_clips, 4, cudaMemcpyDeviceToHost)
        == cudaSuccess && c) {
        cudaMemset(sp->d_clips, 0, 4);
        *clips_out += (long)c;
    }
    return 0;
}

} /* extern "C" (spine) */

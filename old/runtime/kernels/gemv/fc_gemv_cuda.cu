/* fc_gemv_cuda.cu — dequantize-and-multiply datapaths on NVIDIA GPUs.
 *
 * (Restored 2026-09-06: the 2026-09 kernel-layer union merge reverted
 * this file to its first 2-kernel version while fc_registry.c kept
 * expecting all three kernels plus the group/async hooks — FC_CUDA=1
 * did not link from main. This is the full version, renamed to the
 * fcs_* symbol type and with initializers modernized to the current
 * fc_kernel contract.)
 *
 * Three kernels, same family and same contract as fc_gemv_dq.c:
 *
 *   dq-cuda      decoded int16 weight cache in device memory (8 B/chunk,
 *                the dq family layout) — the baseline GPU port. Weight
 *                traffic is bf16-CLASS (16 bits/weight): correct and
 *                fast, but no bandwidth advantage over half-precision.
 *
 *   dq-cuda-c16  COMPACT form: one uint16 symbol id per chunk
 *                (2 B/chunk = 4 bits/weight of traffic) + a 512 KiB
 *                id -> int16x4 decode table that lives in L2. This is
 *                the memory-bound serving form: weight traffic 4x below
 *                fp8, 8x below bf16. The whole encodable symbol space
 *                (65,473 symbols incl. ZERO) fits the 16-bit id.
 *
 * Both are bit-exact vs the ladder reference (fc_gemv_test T1-T4 gate
 * them wherever this file is built). Exactness on device: per element
 * |w*x| <= FC_W_MAX * 2^15 < 2^23; int32 partials are widened into an
 * int64 every 128 elements (2^30 worst case). Out-of-gate activations
 * are handed to the CPU int64 reference, never clamped.
 *
 * Build: make CUDA=1 (adds -DFC_CUDA and this object via nvcc).
 * Opt-in at runtime: FC_KERNEL=dq-cuda | dq-cuda-c16 (rank 1; auto
 * never picks a GPU). Engine calls serialize on a per-context mutex —
 * run the engine with FC_THREADS=1 when selecting these.
 */
#include <cuda_runtime.h>
#include <pthread.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "fc_gemv_int.h"
}

#define FC_CU_ALIGN_ELEMS 32            /* match the dq cache layout */
#define FC_CU_NSYMS 65536               /* id space; 65,473 encodable */

/* ---------------------------------------------------------------- device */

/* Warp per row x K-stripes with vectorized int16x4 loads — the
 * streaming kernel's job is pure bandwidth (2 B/weight, no table),
 * so the shape is everything (2026-09-06: thread-per-row measured
 * 45 GMAC/s against a ~1000 GMAC/s traffic floor). Same atomic int64
 * stripe accumulation as k_c16: order-free, bit-exact for any
 * schedule; rows zeroed on-stream by the launcher. */
__global__ void k_dq16(const int16_t *w, const int32_t *x, int64_t *acc,
                       uint32_t n_elems, uint32_t row_stride, uint32_t r0,
                       uint32_t nrows, uint32_t ksplit)
{
    uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t rw = warp / ksplit, stripe = warp % ksplit;
    if (rw >= nrows) return;
    uint32_t row = r0 + rw;
    const short4 *wr = (const short4 *)(w + (size_t)row * row_stride);
    uint32_t nq = n_elems >> 2;             /* row_stride is 32-aligned */
    long long a64 = 0;
    int a32 = 0;
    uint32_t it = 0;
    for (uint32_t qidx = lane + 32u * stripe; qidx < nq;
         qidx += 32u * ksplit) {
        const short4 wv = wr[qidx];
        const int32_t *xc = x + 4u * qidx;
        a32 += (int)wv.x * xc[0] + (int)wv.y * xc[1]
             + (int)wv.z * xc[2] + (int)wv.w * xc[3];
        if ((++it & 31u) == 0u) { a64 += a32; a32 = 0; }
    }
    /* row_stride-padded tail elems are zero in the cache: covered by
     * the quad loop since row_stride is a multiple of 32 elems. */
    a64 += a32;
    for (int off = 16; off; off >>= 1)
        a64 += __shfl_down_sync(0xffffffffu, a64, off);
    if (lane == 0)
        atomicAdd((unsigned long long *)&acc[row],
                  (unsigned long long)a64);
}

/* Warp per row, lane-strided chunks, warp reduction — the k_pk layout
 * (2026-09-06: the original thread-per-row loop put n_rows THREADS on
 * the whole GPU — 2560 threads = 20 warps on a 132-SM H100, <1%
 * occupancy at decode shapes; measured 3.7x slower than warp-per-row
 * pk on the same fixture, job 1439746). Exactness discipline is the
 * same widen-every-32-iterations argument, per lane. */
/* ksplit: K-striped warps per row for occupancy at NARROW matrices
 * (512-row k/v projections gave 512 warps = ~4/SM on H100). Stripes
 * accumulate exact int64 partials into acc[row] via atomicAdd —
 * integer adds are order-independent, so the split stays bit-exact
 * for ANY stripe schedule (caller zeroes acc rows first). */
__global__ void k_c16(const uint16_t *ids, const short4 *table,
                      const int32_t *x, int64_t *acc,
                      uint32_t n_chunks, uint32_t r0, uint32_t nrows,
                      uint32_t ksplit)
{
    uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t rw = warp / ksplit, stripe = warp % ksplit;
    if (rw >= nrows) return;
    uint32_t row = r0 + rw;
    const uint16_t *ir = ids + (size_t)row * n_chunks;
    long long a64 = 0;
    int a32 = 0;
    uint32_t it = 0;
    for (uint32_t c = lane + 32u * stripe; c < n_chunks;
         c += 32u * ksplit) {
        const short4 w = table[ir[c]];
        const int32_t *xc = x + 4u * c;
        a32 += (int)w.x * xc[0] + (int)w.y * xc[1]
             + (int)w.z * xc[2] + (int)w.w * xc[3];
        if ((++it & 31u) == 0u) { a64 += a32; a32 = 0; }
    }
    a64 += a32;
    for (int off = 16; off; off >>= 1)
        a64 += __shfl_down_sync(0xffffffffu, a64, off);
    if (lane == 0)
        atomicAdd((unsigned long long *)&acc[row],
                  (unsigned long long)a64);
}

/* ---- dq-cuda-pk: per-row bit-packed class-local ids, warp per row ----
 *
 * Each row is scanned for its symbol profile (twist used? max tail
 * depth?) and its chunks are packed at that profile's natural id width:
 * 7 bits (C0⁻-shaped rows) up to 16 (C4 with twist). That is the §6
 * fixed-width serialized rate — weight traffic 1.75–4 bits/weight, at
 * or near the on-disk stream rate. Glue rows need no special case: the
 * id encodes each chunk's VALUE independently, so exactness never
 * depends on how the stream shared bits. Decode tables for all ten
 * profiles total ~1 MiB and live in L2.
 *
 * The kernel is warp-per-row with lane-strided chunks and a warp
 * reduction — the layout that saturates HBM in cuda_profile_bench —
 * rather than the thread-per-row loop of the two kernels above. */

__constant__ uint32_t c_pk_tab_off[10];

__global__ void k_pk(const uint8_t *pk, const uint32_t *rowoff,
                     const uint16_t *rowmeta, const short4 *tables,
                     const int32_t *x, int64_t *acc,
                     uint32_t n_chunks, uint32_t r0, uint32_t nrows)
{
    uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp >= nrows) return;
    uint32_t row = r0 + warp;
    uint32_t meta = rowmeta[row];
    uint32_t wbits = meta & 255u;
    const short4 *tab = tables + c_pk_tab_off[meta >> 8];
    const uint8_t *base = pk + rowoff[row];
    long long a64 = 0;
    int a32 = 0;
    uint32_t it = 0;
    for (uint32_t c = lane; c < n_chunks; c += 32) {
        uint64_t bit = (uint64_t)c * wbits;
        const uint8_t *p = base + (bit >> 3);
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                   | ((uint32_t)p[2] << 16);        /* wbits<=16, shift<=7 */
        uint32_t id = (v >> (bit & 7u)) & ((1u << wbits) - 1u);
        const short4 w = tab[id];
        const int32_t *xc = x + 4u * c;
        a32 += (int)w.x * xc[0] + (int)w.y * xc[1]
             + (int)w.z * xc[2] + (int)w.w * xc[3];
        if ((++it & 31u) == 0u) { a64 += a32; a32 = 0; }
    }
    a64 += a32;
    for (int off = 16; off; off >>= 1)
        a64 += __shfl_down_sync(0xffffffffu, a64, off);
    if (lane == 0) acc[row] = a64;
}

__global__ void k_pk4(const uint8_t *pk, const uint32_t *rowoff,
                      const uint16_t *rowmeta, const short4 *tables,
                      const int32_t *x4, int64_t *acc4,
                      uint32_t n_chunks, uint32_t n_rows)
{
    uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    if (warp >= n_rows) return;
    uint32_t row = warp;
    uint32_t meta = rowmeta[row];
    uint32_t wbits = meta & 255u;
    const short4 *tab = tables + c_pk_tab_off[meta >> 8];
    const uint8_t *base = pk + rowoff[row];
    const size_t n = (size_t)n_chunks * 4u;
    long long a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (uint32_t c = lane; c < n_chunks; c += 32) {
        uint64_t bit = (uint64_t)c * wbits;
        const uint8_t *p = base + (bit >> 3);
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                   | ((uint32_t)p[2] << 16);
        uint32_t id = (v >> (bit & 7u)) & ((1u << wbits) - 1u);
        const short4 w = tab[id];
        const uint32_t j = 4u * c;
        const int32_t *q0 = x4 + j, *q1 = x4 + n + j,
                      *q2 = x4 + 2 * n + j, *q3 = x4 + 3 * n + j;
        a0 += (long long)w.x * q0[0] + (long long)w.y * q0[1]
            + (long long)w.z * q0[2] + (long long)w.w * q0[3];
        a1 += (long long)w.x * q1[0] + (long long)w.y * q1[1]
            + (long long)w.z * q1[2] + (long long)w.w * q1[3];
        a2 += (long long)w.x * q2[0] + (long long)w.y * q2[1]
            + (long long)w.z * q2[2] + (long long)w.w * q2[3];
        a3 += (long long)w.x * q3[0] + (long long)w.y * q3[1]
            + (long long)w.z * q3[2] + (long long)w.w * q3[3];
    }
    for (int off = 16; off; off >>= 1) {
        a0 += __shfl_down_sync(0xffffffffu, a0, off);
        a1 += __shfl_down_sync(0xffffffffu, a1, off);
        a2 += __shfl_down_sync(0xffffffffu, a2, off);
        a3 += __shfl_down_sync(0xffffffffu, a3, off);
    }
    if (lane == 0) {
        acc4[row] = a0;
        acc4[n_rows + row] = a1;
        acc4[2 * (size_t)n_rows + row] = a2;
        acc4[3 * (size_t)n_rows + row] = a3;
    }
}

/* ---- c16 token-batched tile (gemv_batch_rows, the prefill path) ----
 *
 * Warp per row x strip of FC_CU_TM tokens: each lane decodes its
 * chunk's short4 ONCE (L2 table) and MACs it against all FC_CU_TM
 * tokens' activations — the weight-reuse argument that made the CPU
 * batch path 6-10x (dq-amx, job 1437241), here also amortizing the
 * per-call host round trip across the whole batch. Exactness is the
 * k_c16 discipline per token: products < 2^23 (int16 gate on x, done
 * host-side for the whole batch), int32 partials widened into int64
 * every 32 chunks, int64 warp reduction — bit-identical to the
 * per-token kernel by the same argument that gates it. */

#define FC_CU_TM 8

__global__ void k_c16_batch(const uint16_t *ids, const short4 *table,
                            const int32_t *xb, int64_t *accb,
                            uint32_t n_chunks, uint32_t n_rows,
                            uint32_t r0, uint32_t nrows, uint32_t n_tokens)
{
    uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nstrips = (n_tokens + FC_CU_TM - 1) / FC_CU_TM;
    uint32_t rw = warp / nstrips;           /* row within [0, nrows) */
    uint32_t strip = warp % nstrips;
    if (rw >= nrows) return;
    uint32_t row = r0 + rw;
    uint32_t t0 = strip * FC_CU_TM;
    uint32_t tn = n_tokens - t0 < FC_CU_TM ? n_tokens - t0 : FC_CU_TM;
    const uint16_t *ir = ids + (size_t)row * n_chunks;
    const size_t n = (size_t)n_chunks * 4u;
    long long a64[FC_CU_TM];
    int a32[FC_CU_TM];
    for (int t = 0; t < FC_CU_TM; t++) { a64[t] = 0; a32[t] = 0; }
    uint32_t it = 0;
    for (uint32_t c = lane; c < n_chunks; c += 32) {
        const short4 w = table[ir[c]];
        const size_t j = 4u * c;
        for (uint32_t t = 0; t < tn; t++) {
            const int32_t *xc = xb + (size_t)(t0 + t) * n + j;
            a32[t] += (int)w.x * xc[0] + (int)w.y * xc[1]
                    + (int)w.z * xc[2] + (int)w.w * xc[3];
        }
        if ((++it & 31u) == 0u)
            for (uint32_t t = 0; t < tn; t++) { a64[t] += a32[t]; a32[t] = 0; }
    }
    for (uint32_t t = 0; t < tn; t++) {
        long long a = a64[t] + a32[t];
        for (int off = 16; off; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0)
            accb[(size_t)(t0 + t) * n_rows + row] = a;
    }
}

/* ---- pk token-batched tile: the k_pk layout (warp-per-row,
 * lane-strided chunks — measured 3.7x over c16's thread-per-row at
 * single GEMV, job 1439746) x the FC_CU_TM token strip of k_c16_batch.
 * Each lane unpacks + table-decodes its chunk ONCE and MACs it against
 * the whole strip. Same exactness discipline: int16-gated x
 * (host-side), int32 partials widened every 32 chunk iterations,
 * int64 warp reduction per token. */
__global__ void k_pk_batch(const uint8_t *pk, const uint32_t *rowoff,
                           const uint16_t *rowmeta, const short4 *tables,
                           const int32_t *xb, int64_t *accb,
                           uint32_t n_chunks, uint32_t n_rows,
                           uint32_t r0, uint32_t nrows, uint32_t n_tokens)
{
    uint32_t warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nstrips = (n_tokens + FC_CU_TM - 1) / FC_CU_TM;
    uint32_t rw = warp / nstrips;
    uint32_t strip = warp % nstrips;
    if (rw >= nrows) return;
    uint32_t row = r0 + rw;
    uint32_t t0 = strip * FC_CU_TM;
    uint32_t tn = n_tokens - t0 < FC_CU_TM ? n_tokens - t0 : FC_CU_TM;
    uint32_t meta = rowmeta[row];
    uint32_t wbits = meta & 255u;
    const short4 *tab = tables + c_pk_tab_off[meta >> 8];
    const uint8_t *base = pk + rowoff[row];
    const size_t n = (size_t)n_chunks * 4u;
    long long a64[FC_CU_TM];
    int a32[FC_CU_TM];
    for (int t = 0; t < FC_CU_TM; t++) { a64[t] = 0; a32[t] = 0; }
    uint32_t it = 0;
    for (uint32_t c = lane; c < n_chunks; c += 32) {
        uint64_t bit = (uint64_t)c * wbits;
        const uint8_t *p = base + (bit >> 3);
        uint32_t v = (uint32_t)p[0] | ((uint32_t)p[1] << 8)
                   | ((uint32_t)p[2] << 16);        /* wbits<=16, shift<=7 */
        uint32_t id = (v >> (bit & 7u)) & ((1u << wbits) - 1u);
        const short4 w = tab[id];
        const size_t j = 4u * c;
        for (uint32_t t = 0; t < tn; t++) {
            const int32_t *xc = xb + (size_t)(t0 + t) * n + j;
            a32[t] += (int)w.x * xc[0] + (int)w.y * xc[1]
                    + (int)w.z * xc[2] + (int)w.w * xc[3];
        }
        if ((++it & 31u) == 0u)
            for (uint32_t t = 0; t < tn; t++) { a64[t] += a32[t]; a32[t] = 0; }
    }
    for (uint32_t t = 0; t < tn; t++) {
        long long a = a64[t] + a32[t];
        for (int off = 16; off; off >>= 1)
            a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0)
            accb[(size_t)(t0 + t) * n_rows + row] = a;
    }
}

/* ---- dq-cuda-mma: tensor-core int8-limb batch GEMM (prefill) --------
 *
 * The compute-bound lane. Both operands decompose into BALANCED
 * radix-2^7 signed-char limbs:
 *   w (|w| <= 16320, enforced at prepare) = w1*2^7 + w0,
 *       w0 in [-64,63], w1 in [-128,127]      (|w|<=160 today: |w1|<=2)
 *   x (int16 gate)                       = x2*2^14 + x1*2^7 + x0,
 *       x0,x1 in [-64,63], x2 in [-2,2]
 * Six wmma s8xs8 passes fold into FOUR s32 accumulators by shift
 * sharing (shift 7s for s = i+j in {0,1,2,3}); worst accumulator
 * magnitude 2*K*2^12 <= 2^28 at K = 2^15, so s32 never wraps, and the
 * int64 recombine sum_s C_s << 7s is the exact integer dot — integer
 * adds associate, so the tiled order is bit-identical to the looped
 * reference BY CONSTRUCTION (T9 verifies it anyway).
 *
 * Residency (spec v4.9): MATERIALIZED_DECODED, 16 bits/weight — the
 * two s8 limb planes are prepared on the host and resident on device
 * (same bytes as dq-cuda's int16 cache). This kernel is deliberately
 * NOT the in-register-decode lane (c16/pk); it is the
 * tensor-core-rate lane for batch/prefill, and it declares what it
 * spends. */

#include <mma.h>
#include <cuda_pipeline.h>

#define MMA_T 16                        /* wmma m16n16k16 */
#define MMA_NW 4                        /* warps (row tiles) per block */

/* int32 activations -> three padded s8 limb planes (device side).
 * Pads to (Mp x Kp) with zeros — zero rows/cols contribute exact 0. */
__global__ void k_mma_xsplit(const int32_t *xb, int8_t *x0, int8_t *x1,
                             int8_t *x2, uint32_t m, uint32_t k,
                             uint32_t mp, uint32_t kp)
{
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= mp * kp) return;
    uint32_t r = i / kp, c = i % kp;
    int32_t v = (r < m && c < k) ? xb[(size_t)r * k + c] : 0;
    int32_t l0 = ((v + 64) & 127) - 64;
    int32_t vh = (v - l0) >> 7;
    int32_t l1 = ((vh + 64) & 127) - 64;
    int32_t l2 = (vh - l1) >> 7;
    x0[i] = (int8_t)l0;
    x1[i] = (int8_t)l1;
    x2[i] = (int8_t)l2;
}

__global__ void k_mma_batch(const int8_t *x0, const int8_t *x1,
                            const int8_t *x2, const int8_t *b0,
                            const int8_t *b1, int64_t *accb,
                            uint32_t kp, uint32_t n_rows, uint32_t np,
                            uint32_t n_tokens)
{
    /* v2 (2026-09-06): shared-memory staged, cp.async double-buffered.
     * v1 loaded every fragment straight from global — the 4 warps of a
     * block re-fetched the SAME A tiles 4x and every K-step stalled on
     * gmem latency (~2-3% of tensor-core peak). The mma sequence and
     * the shift-shared s32 accumulate are UNCHANGED — integer ops in
     * identical association — so bitwise equality with v1/reference is
     * by construction (and T9 checks it, not this comment).
     * Layout per K-step in shared: A row_major 3 planes x 16x16 (ld 16),
     * B col_major MMA_NW n-tiles x 2 planes x 16x16 (ld 16); 16-byte
     * rows = one cp.async each. */
    using namespace nvcuda::wmma;
    __shared__ __align__(16) int8_t sa[2][3][MMA_T * MMA_T];
    __shared__ __align__(16) int8_t sb[2][MMA_NW][2][MMA_T * MMA_T];
    uint32_t warp = threadIdx.x >> 5;
    uint32_t tile_n = blockIdx.x * MMA_NW + warp;
    uint32_t tile_m = blockIdx.y;
    uint32_t tid = threadIdx.x;

    fragment<matrix_a, MMA_T, MMA_T, MMA_T, signed char, row_major> fa;
    fragment<matrix_b, MMA_T, MMA_T, MMA_T, signed char, col_major> fb;
    fragment<accumulator, MMA_T, MMA_T, MMA_T, int> c0, c1, c2, c3;
    fill_fragment(c0, 0); fill_fragment(c1, 0);
    fill_fragment(c2, 0); fill_fragment(c3, 0);

    const size_t arow = (size_t)tile_m * MMA_T * kp;
    const uint32_t bn0 = blockIdx.x * MMA_NW;
    uint32_t nsteps = kp / MMA_T;

    /* async copy of one K-step into buffer `buf`: 48 A-rows + up to
     * 128 B-rows of 16 bytes, spread over the 128 threads. */
    auto stage = [&](uint32_t step, int buf) {
        uint32_t k0 = step * MMA_T;
        /* A: plane p, row m -> row index p*16+m in [0,48) */
        for (uint32_t r = tid; r < 3 * MMA_T; r += blockDim.x) {
            uint32_t pl = r / MMA_T, m = r % MMA_T;
            const int8_t *src = (pl == 0 ? x0 : pl == 1 ? x1 : x2)
                                + arow + (size_t)m * kp + k0;
            __pipeline_memcpy_async(&sa[buf][pl][m * MMA_T], src, MMA_T);
        }
        /* B: ntile w, plane p, row n -> index in [0, MMA_NW*2*16) */
        for (uint32_t r = tid; r < MMA_NW * 2 * MMA_T; r += blockDim.x) {
            uint32_t w = r / (2 * MMA_T);
            uint32_t pl = (r / MMA_T) & 1;
            uint32_t n = r % MMA_T;
            uint32_t gn = (bn0 + w) * MMA_T + n;
            if (gn >= np) continue;        /* grid may overshoot np */
            const int8_t *src = (pl ? b1 : b0) + (size_t)gn * kp + k0;
            __pipeline_memcpy_async(&sb[buf][w][pl][n * MMA_T], src, MMA_T);
        }
        __pipeline_commit();
    };

    stage(0, 0);
    for (uint32_t st = 0; st < nsteps; st++) {
        int cur = st & 1;
        if (st + 1 < nsteps) stage(st + 1, cur ^ 1);
        __pipeline_wait_prior(st + 1 < nsteps ? 1 : 0);
        __syncthreads();
        if (tile_n * MMA_T < np) {
            load_matrix_sync(fb, sb[cur][warp][0], MMA_T);
            load_matrix_sync(fa, sa[cur][0], MMA_T);
            mma_sync(c0, fa, fb, c0);                 /* x0*b0: s=0 */
            load_matrix_sync(fa, sa[cur][1], MMA_T);
            mma_sync(c1, fa, fb, c1);                 /* x1*b0: s=1 */
            load_matrix_sync(fa, sa[cur][2], MMA_T);
            mma_sync(c2, fa, fb, c2);                 /* x2*b0: s=2 */
            load_matrix_sync(fb, sb[cur][warp][1], MMA_T);
            mma_sync(c3, fa, fb, c3);                 /* x2*b1: s=3 */
            load_matrix_sync(fa, sa[cur][0], MMA_T);
            mma_sync(c1, fa, fb, c1);                 /* x0*b1: s=1 */
            load_matrix_sync(fa, sa[cur][1], MMA_T);
            mma_sync(c2, fa, fb, c2);                 /* x1*b1: s=2 */
        }
        __syncthreads();
    }
    if (tile_n * MMA_T >= np) return;

    __shared__ int32_t stg[MMA_NW][4][MMA_T * MMA_T];
    store_matrix_sync(stg[warp][0], c0, MMA_T, mem_row_major);
    store_matrix_sync(stg[warp][1], c1, MMA_T, mem_row_major);
    store_matrix_sync(stg[warp][2], c2, MMA_T, mem_row_major);
    store_matrix_sync(stg[warp][3], c3, MMA_T, mem_row_major);
    __syncwarp();
    uint32_t lane = threadIdx.x & 31u;
    for (uint32_t e = lane; e < MMA_T * MMA_T; e += 32) {
        uint32_t tm = e / MMA_T, tn = e % MMA_T;
        uint32_t tok = tile_m * MMA_T + tm;
        uint32_t row = tile_n * MMA_T + tn;
        if (tok >= n_tokens || row >= n_rows) continue;
        long long v = (long long)stg[warp][0][e]
                    + ((long long)stg[warp][1][e] << 7)
                    + ((long long)stg[warp][2][e] << 14)
                    + ((long long)stg[warp][3][e] << 21);
        accb[(size_t)tok * n_rows + row] = v;
    }
}

/* ------------------------------------------------------------------ host */

extern "C" {

static int g_cuda_ready = 0;            /* 0 unknown, 1 ok, -1 none */

static int fc_cu_available(void)
{
    if (!g_cuda_ready) {
        int n = 0;
        g_cuda_ready = (cudaGetDeviceCount(&n) == cudaSuccess && n > 0)
                       ? 1 : -1;
    }
    return g_cuda_ready == 1;
}

/* The compact symbol id: 0 = ZERO, else
 * 1 + ((t*4+o)*24+u)*341 + (4^T-1)/3 + sum_k d[k]*4^k.  341 = tail
 * configurations per (t,o,u); max id 65,472. The table and the ids are
 * built by the same function, so the encoding is self-consistent by
 * construction and its VALUES are pinned by fc_decode_w (T1 gate). */
static uint32_t sym_id(const fcs_sym *s)
{
    if (s->zero) return 0;
    uint32_t tail = ((1u << (2 * s->T)) - 1) / 3;   /* (4^T-1)/3 */
    for (unsigned k = 0; k < s->T; k++) tail += (uint32_t)s->d[k] << (2 * k);
    return 1 + (((uint32_t)s->t * 4 + s->o) * 24 + s->u) * 341 + tail;
}

typedef struct {
    int16_t  *d_w;                      /* dq-cuda: device int16 cache */
    uint16_t *d_ids;                    /* dq-cuda-c16: device id matrix */
    short4   *d_table;                  /* dq-cuda-c16: 65536 x int16x4 */
    uint8_t  *d_pk;                     /* dq-cuda-pk: bit-packed ids */
    uint32_t *d_rowoff;                 /* dq-cuda-pk: row byte offsets */
    uint16_t *d_rowmeta;                /* dq-cuda-pk: width | profile<<8 */
    short4   *d_ptab;                   /* dq-cuda-pk: all profile tables */
    int32_t  *d_x;
    int64_t  *d_acc;
    int32_t  *d_x4;                     /* wide path: 4 limb planes */
    int64_t  *d_acc4;
    int32_t  *d_xb;                     /* batch path: token-major x */
    int64_t  *d_accb;                   /* batch path: token-major acc */
    size_t    xb_cap, accb_cap;         /* current capacities, elems */
    void     *h_xb, *h_acc;             /* pinned staging (bytes caps) */
    size_t    hxb_cap, hacc_cap;
    size_t    row_stride;               /* int16 elems (dq-cuda) */
    uint32_t  n_rows, n_chunks;
    int       kind;                     /* 0 dq16, 1 c16, 2 pk */
    pthread_mutex_t mu;
} fc_cu_state;

/* ---- group hooks (fc_registry.c fc_group implementation) ---- */

void *fc_cu_stream_new(void)
{
    if (!fc_cu_available()) return NULL;
    cudaStream_t s;
    return (cudaStreamCreate(&s) == cudaSuccess) ? (void *)s : NULL;
}
void fc_cu_stream_del(void *s)  { cudaStreamDestroy((cudaStream_t)s); }
void fc_cu_stream_sync(void *s) { cudaStreamSynchronize((cudaStream_t)s); }
void *fc_cu_pinned_alloc(size_t n)
{
    void *p = NULL;
    return (cudaMallocHost(&p, n) == cudaSuccess) ? p : NULL;
}
void fc_cu_pinned_free(void *p) { cudaFreeHost(p); }

/* Pinned host staging for the batch paths: pageable H2D/D2H ran at
 * ~1/3 of PCIe rate and the 512-token batch moves ~4-5 GB per prefill
 * (2026-09-06). ensure() grows a pinned buffer; on allocation failure
 * callers fall back to direct pageable transfers — slower, identical
 * numbers. cap is in BYTES. */
static void *cu_pin_ensure(void **buf, size_t *cap, size_t bytes)
{
    if (*cap >= bytes) return *buf;
    if (*buf) { cudaFreeHost(*buf); *buf = NULL; }
    *cap = (cudaMallocHost(buf, bytes) == cudaSuccess) ? bytes : 0;
    return *cap ? *buf : NULL;
}


/* launch the state's kernel for rows [r0, r0+nrows) on `stream`
   (0 = default stream, then callers sync via the memcpy) */
static void cu_launch(fc_cu_state *st, uint32_t n, uint32_t r0,
                      uint32_t nrows, cudaStream_t stream)
{
    if (st->kind == 2) {
        uint32_t tb = 256, nb = (nrows + (tb / 32) - 1) / (tb / 32);
        k_pk<<<nb, tb, 0, stream>>>(st->d_pk, st->d_rowoff, st->d_rowmeta,
                                    st->d_ptab, st->d_x, st->d_acc,
                                    st->n_chunks, r0, nrows);
    } else if (st->kind == 1) {
        /* warp-per-row x K-stripes (see k_c16); rows zeroed for the
         * atomic accumulation */
        uint32_t ks = 1;
        while (nrows * ks < 8192u && ks < 32u) ks <<= 1;
        cudaMemsetAsync(st->d_acc + r0, 0, (size_t)nrows * sizeof(int64_t),
                        stream);
        uint32_t warps = nrows * ks, tb = 256;
        uint32_t nb = (warps + (tb / 32) - 1) / (tb / 32);
        k_c16<<<nb, tb, 0, stream>>>(st->d_ids, st->d_table, st->d_x,
                                     st->d_acc, st->n_chunks, r0, nrows,
                                     ks);
    } else {
        uint32_t ks = 1;
        while (nrows * ks < 8192u && ks < 32u) ks <<= 1;
        cudaMemsetAsync(st->d_acc + r0, 0, (size_t)nrows * sizeof(int64_t),
                        stream);
        uint32_t warps = nrows * ks, tb = 256;
        uint32_t nb = (warps + (tb / 32) - 1) / (tb / 32);
        k_dq16<<<nb, tb, 0, stream>>>(st->d_w, st->d_x, st->d_acc, n,
                                      (uint32_t)st->row_stride, r0, nrows,
                                      ks);
    }
}

/* fc_kernel.gemv_async: enqueue H2D + kernel + D2H on the group stream.
   Pinned buffers are owned by the group; no synchronisation here. */
static int cu_gemv_async(void *state, uint32_t n_rows, uint32_t n_chunks,
                         const int32_t *x_pinned, int64_t *acc_pinned,
                         void *stream)
{
    fc_cu_state *st = (fc_cu_state *)state;
    cudaStream_t s = (cudaStream_t)stream;
    size_t n = (size_t)n_chunks * 4;
    if (cudaMemcpyAsync(st->d_x, x_pinned, n * sizeof(int32_t),
                        cudaMemcpyHostToDevice, s) != cudaSuccess)
        return -1;
    cu_launch(st, (uint32_t)n, 0, n_rows, s);
    return (cudaMemcpyAsync(acc_pinned, st->d_acc,
                            (size_t)n_rows * sizeof(int64_t),
                            cudaMemcpyDeviceToHost, s) == cudaSuccess)
           ? 0 : -1;
}

static size_t cu_row_stride(uint32_t n_chunks)
{
    size_t n = (size_t)n_chunks * 4;
    return (n + FC_CU_ALIGN_ELEMS - 1) / FC_CU_ALIGN_ELEMS
           * FC_CU_ALIGN_ELEMS;
}

static void fc_cu_release(void *state)
{
    fc_cu_state *st = (fc_cu_state *)state;
    if (!st) return;
    if (st->d_w) cudaFree(st->d_w);
    if (st->d_ids) cudaFree(st->d_ids);
    if (st->d_table) cudaFree(st->d_table);
    if (st->d_pk) cudaFree(st->d_pk);
    if (st->d_rowoff) cudaFree(st->d_rowoff);
    if (st->d_rowmeta) cudaFree(st->d_rowmeta);
    if (st->d_ptab) cudaFree(st->d_ptab);
    if (st->d_x) cudaFree(st->d_x);
    if (st->d_acc) cudaFree(st->d_acc);
    if (st->d_x4) cudaFree(st->d_x4);
    if (st->d_acc4) cudaFree(st->d_acc4);
    if (st->d_xb) cudaFree(st->d_xb);
    if (st->d_accb) cudaFree(st->d_accb);
    if (st->h_xb) cudaFreeHost(st->h_xb);
    if (st->h_acc) cudaFreeHost(st->h_acc);
    pthread_mutex_destroy(&st->mu);
    free(st);
}

static fc_cu_state *cu_state_new(uint32_t n_rows, uint32_t n_chunks)
{
    fc_cu_state *st = (fc_cu_state *)calloc(1, sizeof *st);
    if (!st) return NULL;
    st->n_rows = n_rows;
    st->n_chunks = n_chunks;
    st->row_stride = cu_row_stride(n_chunks);
    pthread_mutex_init(&st->mu, NULL);
    if (cudaMalloc(&st->d_x, st->row_stride * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&st->d_acc, (size_t)n_rows * sizeof(int64_t)) != cudaSuccess) {
        fc_cu_release(st);
        return NULL;
    }
    return st;
}

/* ---- dq-cuda: int16 cache ---- */

static size_t cu16_prepare_bytes(uint32_t n_rows, uint32_t n_chunks)
{
    return (size_t)n_rows * cu_row_stride(n_chunks) * sizeof(int16_t);
}

static int cu16_prepare(const fcs_sym *syms, uint32_t n_rows,
                        uint32_t n_chunks, void **state, size_t *bytes)
{
    if (!fc_cu_available()) return -3;
    fc_cu_state *st = cu_state_new(n_rows, n_chunks);
    if (!st) return -1;
    st->kind = 0;
    size_t nb = (size_t)n_rows * st->row_stride * sizeof(int16_t);
    int16_t *h = (int16_t *)calloc(1, nb);
    if (!h || cudaMalloc(&st->d_w, nb) != cudaSuccess) {
        free(h); fc_cu_release(st); return -1;
    }
    for (uint32_t r = 0; r < n_rows; r++) {
        int16_t *dst = h + (size_t)r * st->row_stride;
        const fcs_sym *row = syms + (size_t)r * n_chunks;
        for (uint32_t c = 0; c < n_chunks; c++) {
            int32_t w[4];
            fc_decode_w(&row[c], w);
            for (int i = 0; i < 4; i++) {
                if (w[i] > 32767 || w[i] < -32768) {
                    free(h); fc_cu_release(st); return -2;
                }
                dst[4 * (size_t)c + i] = (int16_t)w[i];
            }
        }
    }
    cudaMemcpy(st->d_w, h, nb, cudaMemcpyHostToDevice);
    free(h);
    *state = st;
    *bytes = nb;
    return 0;
}

/* ---- dq-cuda-c16: compact ids + decode table ---- */

static size_t c16_prepare_bytes(uint32_t n_rows, uint32_t n_chunks)
{
    return (size_t)n_rows * n_chunks * sizeof(uint16_t)
           + FC_CU_NSYMS * sizeof(short4);
}

static int c16_prepare(const fcs_sym *syms, uint32_t n_rows,
                       uint32_t n_chunks, void **state, size_t *bytes)
{
    if (!fc_cu_available()) return -3;
    fc_cu_state *st = cu_state_new(n_rows, n_chunks);
    if (!st) return -1;
    st->kind = 1;
    size_t nid = (size_t)n_rows * n_chunks;

    /* decode table for the full id space; unreachable ids stay zero */
    short4 *ht = (short4 *)calloc(FC_CU_NSYMS, sizeof(short4));
    uint16_t *hi = (uint16_t *)malloc(nid * sizeof(uint16_t));
    if (!ht || !hi ||
        cudaMalloc(&st->d_table, FC_CU_NSYMS * sizeof(short4)) != cudaSuccess ||
        cudaMalloc(&st->d_ids, nid * sizeof(uint16_t)) != cudaSuccess) {
        free(ht); free(hi); fc_cu_release(st); return -1;
    }
    for (size_t s = 0; s < nid; s++) {
        uint32_t id = sym_id(&syms[s]);
        int32_t w[4];
        fc_decode_w(&syms[s], w);
        for (int i = 0; i < 4; i++)
            if (w[i] > 32767 || w[i] < -32768) {
                free(ht); free(hi); fc_cu_release(st); return -2;
            }
        short4 v; v.x = (short)w[0]; v.y = (short)w[1];
        v.z = (short)w[2]; v.w = (short)w[3];
        ht[id] = v;                     /* same id => same symbol => same w */
        hi[s] = (uint16_t)id;
    }
    cudaMemcpy(st->d_table, ht, FC_CU_NSYMS * sizeof(short4),
               cudaMemcpyHostToDevice);
    cudaMemcpy(st->d_ids, hi, nid * sizeof(uint16_t), cudaMemcpyHostToDevice);
    free(ht); free(hi);
    *state = st;
    *bytes = nid * sizeof(uint16_t) + FC_CU_NSYMS * sizeof(short4);
    return 0;
}

/* ---- dq-cuda-pk: prepare ---- */

static size_t pk_prepare_bytes(uint32_t n_rows, uint32_t n_chunks)
{
    /* worst case (16-bit rows) + row meta + all profile tables */
    return (size_t)n_rows * (((size_t)n_chunks * 2 + 7 + 3) & ~(size_t)3)
           + (size_t)n_rows * 6 + fc_pk_tables_total() * sizeof(short4);
}

static int pk_prepare(const fcs_sym *syms, uint32_t n_rows,
                      uint32_t n_chunks, void **state, size_t *bytes)
{
    if (!fc_cu_available()) return -3;
    fc_cu_state *st = cu_state_new(n_rows, n_chunks);
    if (!st) return -1;
    st->kind = 2;

    fc_pk_pack_t pkp;
    if (fc_pk_pack(syms, n_rows, n_chunks, &pkp)) { fc_cu_release(st);
                                                    return -2; }
    int rc = -1;
    if (cudaMalloc(&st->d_pk, pkp.pk_bytes) == cudaSuccess &&
        cudaMalloc(&st->d_rowoff, (size_t)n_rows * 4) == cudaSuccess &&
        cudaMalloc(&st->d_rowmeta, (size_t)n_rows * 2) == cudaSuccess &&
        cudaMalloc(&st->d_ptab, pkp.tab_elems * sizeof(short4))
            == cudaSuccess) {
        cudaMemcpy(st->d_pk, pkp.pk, pkp.pk_bytes, cudaMemcpyHostToDevice);
        cudaMemcpy(st->d_rowoff, pkp.rowoff, (size_t)n_rows * 4,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(st->d_rowmeta, pkp.rowmeta, (size_t)n_rows * 2,
                   cudaMemcpyHostToDevice);
        cudaMemcpy(st->d_ptab, pkp.tables, pkp.tab_elems * sizeof(short4),
                   cudaMemcpyHostToDevice);
        rc = (cudaMemcpyToSymbol(c_pk_tab_off, pkp.tab_off,
                                 sizeof pkp.tab_off) == cudaSuccess)
             ? 0 : -1;
    }
    size_t nb = pkp.pk_bytes + (size_t)n_rows * 6
              + pkp.tab_elems * sizeof(short4);
    fc_pk_pack_free(&pkp);
    if (rc) { fc_cu_release(st); return rc; }
    *state = st;
    *bytes = nb;
    return 0;
}

/* ---- shared gemv ---- */

static void cu_gemv(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1, const int32_t *x, int64_t *acc,
                    void *state, void *scratch, int compact)
{
    fc_cu_state *st = (fc_cu_state *)state;
    size_t n = (size_t)n_chunks * 4;
    if (fc_absmax(x, n) >= FC_X_SAFE_MAX) {
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
        return;
    }
    pthread_mutex_lock(&st->mu);
    cudaMemcpy(st->d_x, x, n * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (st->row_stride > n)
        cudaMemset(st->d_x + n, 0, (st->row_stride - n) * sizeof(int32_t));
    uint32_t nrows = r1 - r0;
    (void)compact;
    cu_launch(st, (uint32_t)n, r0, nrows, 0);
    cudaMemcpy(acc + r0, st->d_acc + r0, (size_t)nrows * sizeof(int64_t),
               cudaMemcpyDeviceToHost);        /* implicit sync */
    pthread_mutex_unlock(&st->mu);
}

static void cu16_gemv(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                      uint32_t r0, uint32_t r1, const int32_t *x, int64_t *acc,
                      void *state, void *scratch)
{
    cu_gemv(syms, n_rows, n_chunks, r0, r1, x, acc, state, scratch, 0);
}

static void c16_gemv(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     uint32_t r0, uint32_t r1, const int32_t *x, int64_t *acc,
                     void *state, void *scratch)
{
    cu_gemv(syms, n_rows, n_chunks, r0, r1, x, acc, state, scratch, 1);
}

/* fc_kernel.gemv_batch_rows for dq-cuda-c16 (the prefill path): one
 * H2D + one launch + one D2H for the whole token batch — the round
 * trip the per-token contract pays per call is paid once per matrix.
 * Refuses (-1, caller loops the honest per-token path) when any token
 * is outside the int16 gate — the amx_gemv_batch_rows convention. */
static int c16_gemv_batch_rows(void *state, uint32_t n_rows,
                               uint32_t n_chunks, uint32_t r0, uint32_t r1,
                               const int32_t *xb, uint32_t n_tokens,
                               int64_t *acc)
{
    fc_cu_state *st = (fc_cu_state *)state;
    size_t n = (size_t)n_chunks * 4;
    if (!n_tokens) return 0;
    for (size_t i = 0; i < (size_t)n_tokens * n; i++)
        if (xb[i] >= FC_X_SAFE_MAX || xb[i] <= -FC_X_SAFE_MAX) return -1;

    int rc = -1;
    pthread_mutex_lock(&st->mu);
    size_t xe = (size_t)n_tokens * n;
    size_t ae = (size_t)n_tokens * n_rows;
    if (st->xb_cap < xe) {
        if (st->d_xb) { cudaFree(st->d_xb); st->d_xb = NULL; }
        st->xb_cap = cudaMalloc(&st->d_xb, xe * sizeof(int32_t))
                     == cudaSuccess ? xe : 0;
    }
    if (st->accb_cap < ae) {
        if (st->d_accb) { cudaFree(st->d_accb); st->d_accb = NULL; }
        st->accb_cap = cudaMalloc(&st->d_accb, ae * sizeof(int64_t))
                       == cudaSuccess ? ae : 0;
    }
    const int32_t *xsrc = xb;
    {
        int32_t *hx = (int32_t *)cu_pin_ensure(&st->h_xb, &st->hxb_cap,
                                               xe * sizeof(int32_t));
        if (hx) { memcpy(hx, xb, xe * sizeof(int32_t)); xsrc = hx; }
    }
    if (st->d_xb && st->d_accb &&
        cudaMemcpy(st->d_xb, xsrc, xe * sizeof(int32_t),
                   cudaMemcpyHostToDevice) == cudaSuccess) {
        uint32_t nrows = r1 - r0;
        uint32_t nstrips = (n_tokens + FC_CU_TM - 1) / FC_CU_TM;
        uint32_t nwarps = nrows * nstrips, tb = 128;
        uint32_t nb = (nwarps * 32 + tb - 1) / tb;
        k_c16_batch<<<nb, tb>>>(st->d_ids, st->d_table, st->d_xb,
                                st->d_accb, n_chunks, n_rows, r0, nrows,
                                n_tokens);
        int64_t *ha = (int64_t *)cu_pin_ensure(&st->h_acc, &st->hacc_cap,
                                               ae * sizeof(int64_t));
        int64_t *dst = ha ? ha : acc;      /* full-range pageable fallback */
        if (ha || (r0 == 0 && r1 == n_rows)) {
            rc = cudaMemcpy(dst, st->d_accb, ae * sizeof(int64_t),
                            cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
            if (rc == 0 && ha) {
                if (r0 == 0 && r1 == n_rows)
                    memcpy(acc, ha, ae * sizeof(int64_t));
                else
                    for (uint32_t t = 0; t < n_tokens; t++)
                        memcpy(acc + (size_t)t * n_rows + r0,
                               ha + (size_t)t * n_rows + r0,
                               (size_t)(r1 - r0) * sizeof(int64_t));
            }
        } else {
            rc = 0;
            for (uint32_t t = 0; t < n_tokens && rc == 0; t++)
                rc = cudaMemcpy(acc + (size_t)t * n_rows + r0,
                                st->d_accb + (size_t)t * n_rows + r0,
                                (size_t)(r1 - r0) * sizeof(int64_t),
                                cudaMemcpyDeviceToHost) == cudaSuccess
                     ? 0 : -1;
        }
    }
    pthread_mutex_unlock(&st->mu);
    return rc;
}

/* fc_kernel.gemv_wide for dq-cuda-pk: 4 limb planes in, 4 int64 acc
 * planes out, weights read once. Synchronous; per-call device buffers
 * for the wide shapes are cached in the state on first use. */
static int pk_gemv_wide(void *state, uint32_t n_rows, uint32_t n_chunks,
                        const int32_t *x4, int64_t *acc4)
{
    fc_cu_state *st = (fc_cu_state *)state;
    size_t n = (size_t)n_chunks * 4;
    pthread_mutex_lock(&st->mu);
    if (!st->d_x4 &&
        cudaMalloc(&st->d_x4, 4 * n * sizeof(int32_t)) != cudaSuccess) {
        pthread_mutex_unlock(&st->mu); return -1;
    }
    if (!st->d_acc4 &&
        cudaMalloc(&st->d_acc4, 4 * (size_t)n_rows * sizeof(int64_t))
            != cudaSuccess) {
        pthread_mutex_unlock(&st->mu); return -1;
    }
    cudaMemcpy(st->d_x4, x4, 4 * n * sizeof(int32_t),
               cudaMemcpyHostToDevice);
    uint32_t tb = 256, nb = (n_rows + (tb / 32) - 1) / (tb / 32);
    k_pk4<<<nb, tb>>>(st->d_pk, st->d_rowoff, st->d_rowmeta, st->d_ptab,
                      st->d_x4, st->d_acc4, n_chunks, n_rows);
    int rc = (cudaMemcpy(acc4, st->d_acc4,
                         4 * (size_t)n_rows * sizeof(int64_t),
                         cudaMemcpyDeviceToHost) == cudaSuccess) ? 0 : -1;
    pthread_mutex_unlock(&st->mu);
    return rc;
}

/* device-resident entries for c16/pk: same batch kernels, enqueue-only
 * (the T9-gated exactness argument carries over; caller gates/syncs) */
static int c16_gemv_batch_dev(void *state, uint32_t n_rows,
                              uint32_t n_chunks, const int32_t *d_xb,
                              uint32_t n_tokens, int64_t *d_accb,
                              void *stream)
{
    fc_cu_state *st = (fc_cu_state *)state;
    if (!n_tokens) return 0;
    pthread_mutex_lock(&st->mu);
    uint32_t nstrips = (n_tokens + FC_CU_TM - 1) / FC_CU_TM;
    uint32_t nwarps = n_rows * nstrips, tb = 128;
    uint32_t nb = (nwarps * 32 + tb - 1) / tb;
    k_c16_batch<<<nb, tb, 0, (cudaStream_t)stream>>>(
        st->d_ids, st->d_table, d_xb, d_accb, n_chunks, n_rows, 0,
        n_rows, n_tokens);
    pthread_mutex_unlock(&st->mu);
    return 0;
}

static int pk_gemv_batch_dev(void *state, uint32_t n_rows,
                             uint32_t n_chunks, const int32_t *d_xb,
                             uint32_t n_tokens, int64_t *d_accb,
                             void *stream)
{
    fc_cu_state *st = (fc_cu_state *)state;
    if (!n_tokens) return 0;
    pthread_mutex_lock(&st->mu);
    uint32_t nstrips = (n_tokens + FC_CU_TM - 1) / FC_CU_TM;
    uint32_t nwarps = n_rows * nstrips, tb = 128;
    uint32_t nb = (nwarps * 32 + tb - 1) / tb;
    k_pk_batch<<<nb, tb, 0, (cudaStream_t)stream>>>(
        st->d_pk, st->d_rowoff, st->d_rowmeta, st->d_ptab, d_xb, d_accb,
        n_chunks, n_rows, 0, n_rows, n_tokens);
    pthread_mutex_unlock(&st->mu);
    return 0;
}

/* fc_kernel.gemv_batch_rows for dq-cuda-pk: identical host contract to
 * c16_gemv_batch_rows (int16 gate, one H2D/launch/D2H per batch,
 * refuse -1 out of gate), the k_pk_batch device layout. */
static int pk_gemv_batch_rows(void *state, uint32_t n_rows,
                              uint32_t n_chunks, uint32_t r0, uint32_t r1,
                              const int32_t *xb, uint32_t n_tokens,
                              int64_t *acc)
{
    fc_cu_state *st = (fc_cu_state *)state;
    size_t n = (size_t)n_chunks * 4;
    if (!n_tokens) return 0;
    for (size_t i = 0; i < (size_t)n_tokens * n; i++)
        if (xb[i] >= FC_X_SAFE_MAX || xb[i] <= -FC_X_SAFE_MAX) return -1;

    int rc = -1;
    pthread_mutex_lock(&st->mu);
    size_t xe = (size_t)n_tokens * n;
    size_t ae = (size_t)n_tokens * n_rows;
    if (st->xb_cap < xe) {
        if (st->d_xb) { cudaFree(st->d_xb); st->d_xb = NULL; }
        st->xb_cap = cudaMalloc(&st->d_xb, xe * sizeof(int32_t))
                     == cudaSuccess ? xe : 0;
    }
    if (st->accb_cap < ae) {
        if (st->d_accb) { cudaFree(st->d_accb); st->d_accb = NULL; }
        st->accb_cap = cudaMalloc(&st->d_accb, ae * sizeof(int64_t))
                       == cudaSuccess ? ae : 0;
    }
    const int32_t *xsrc = xb;
    {
        int32_t *hx = (int32_t *)cu_pin_ensure(&st->h_xb, &st->hxb_cap,
                                               xe * sizeof(int32_t));
        if (hx) { memcpy(hx, xb, xe * sizeof(int32_t)); xsrc = hx; }
    }
    if (st->d_xb && st->d_accb &&
        cudaMemcpy(st->d_xb, xsrc, xe * sizeof(int32_t),
                   cudaMemcpyHostToDevice) == cudaSuccess) {
        uint32_t nrows = r1 - r0;
        uint32_t nstrips = (n_tokens + FC_CU_TM - 1) / FC_CU_TM;
        uint32_t nwarps = nrows * nstrips, tb = 128;
        uint32_t nb = (nwarps * 32 + tb - 1) / tb;
        k_pk_batch<<<nb, tb>>>(st->d_pk, st->d_rowoff, st->d_rowmeta,
                               st->d_ptab, st->d_xb, st->d_accb,
                               n_chunks, n_rows, r0, nrows, n_tokens);
        int64_t *ha = (int64_t *)cu_pin_ensure(&st->h_acc, &st->hacc_cap,
                                               ae * sizeof(int64_t));
        int64_t *dst = ha ? ha : acc;      /* full-range pageable fallback */
        if (ha || (r0 == 0 && r1 == n_rows)) {
            rc = cudaMemcpy(dst, st->d_accb, ae * sizeof(int64_t),
                            cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
            if (rc == 0 && ha) {
                if (r0 == 0 && r1 == n_rows)
                    memcpy(acc, ha, ae * sizeof(int64_t));
                else
                    for (uint32_t t = 0; t < n_tokens; t++)
                        memcpy(acc + (size_t)t * n_rows + r0,
                               ha + (size_t)t * n_rows + r0,
                               (size_t)(r1 - r0) * sizeof(int64_t));
            }
        } else {
            rc = 0;
            for (uint32_t t = 0; t < n_tokens && rc == 0; t++)
                rc = cudaMemcpy(acc + (size_t)t * n_rows + r0,
                                st->d_accb + (size_t)t * n_rows + r0,
                                (size_t)(r1 - r0) * sizeof(int64_t),
                                cudaMemcpyDeviceToHost) == cudaSuccess
                     ? 0 : -1;
        }
    }
    pthread_mutex_unlock(&st->mu);
    return rc;
}

static void pk_gemv(const fcs_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                    uint32_t r0, uint32_t r1, const int32_t *x, int64_t *acc,
                    void *state, void *scratch)
{
    fc_cu_state *st = (fc_cu_state *)state;
    size_t n = (size_t)n_chunks * 4;
    if (fc_absmax(x, n) >= FC_X_SAFE_MAX) {
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
        return;
    }
    pthread_mutex_lock(&st->mu);
    cudaMemcpy(st->d_x, x, n * sizeof(int32_t), cudaMemcpyHostToDevice);
    if (st->row_stride > n)
        cudaMemset(st->d_x + n, 0, (st->row_stride - n) * sizeof(int32_t));
    uint32_t nrows = r1 - r0;
    cu_launch(st, (uint32_t)n, r0, nrows, 0);
    cudaMemcpy(acc + r0, st->d_acc + r0, (size_t)nrows * sizeof(int64_t),
               cudaMemcpyDeviceToHost);        /* implicit sync */
    pthread_mutex_unlock(&st->mu);
}

/* ---- dq-cuda-mma host side ---- */

typedef struct {
    int8_t  *d_b0, *d_b1;              /* weight limb planes, Np x Kp  */
    int32_t *d_xb;                     /* raw batch activations        */
    int8_t  *d_x0, *d_x1, *d_x2;       /* activation limb planes       */
    int64_t *d_accb;
    size_t   xb_cap, xp_cap, accb_cap; /* elems */
    void    *h_xb, *h_acc;             /* pinned staging (bytes caps) */
    size_t   hxb_cap, hacc_cap;
    uint32_t n_rows, n_chunks, np, kp;
    pthread_mutex_t mu;
} fc_mma_state;

static uint32_t mma_pad(uint32_t v) { return (v + MMA_T - 1) & ~(uint32_t)(MMA_T - 1); }

static size_t mma_prepare_bytes(uint32_t n_rows, uint32_t n_chunks)
{
    return 2 * (size_t)mma_pad(n_rows) * mma_pad(4 * n_chunks);
}

static void mma_release(void *state)
{
    fc_mma_state *st = (fc_mma_state *)state;
    if (!st) return;
    if (st->d_b0) cudaFree(st->d_b0);
    if (st->d_b1) cudaFree(st->d_b1);
    if (st->d_xb) cudaFree(st->d_xb);
    if (st->d_x0) cudaFree(st->d_x0);
    if (st->d_x1) cudaFree(st->d_x1);
    if (st->d_x2) cudaFree(st->d_x2);
    if (st->d_accb) cudaFree(st->d_accb);
    if (st->h_xb) cudaFreeHost(st->h_xb);
    if (st->h_acc) cudaFreeHost(st->h_acc);
    pthread_mutex_destroy(&st->mu);
    free(st);
}

static int mma_prepare(const fcs_sym *syms, uint32_t n_rows,
                       uint32_t n_chunks, void **state, size_t *bytes)
{
    if (!fc_cu_available()) return -3;
    fc_mma_state *st = (fc_mma_state *)calloc(1, sizeof *st);
    if (!st) return -1;
    st->n_rows = n_rows;
    st->n_chunks = n_chunks;
    st->np = mma_pad(n_rows);
    st->kp = mma_pad(4 * n_chunks);
    pthread_mutex_init(&st->mu, NULL);
    size_t pb = (size_t)st->np * st->kp;
    int8_t *h0 = (int8_t *)calloc(pb, 1);
    int8_t *h1 = (int8_t *)calloc(pb, 1);
    if (!h0 || !h1 ||
        cudaMalloc(&st->d_b0, pb) != cudaSuccess ||
        cudaMalloc(&st->d_b1, pb) != cudaSuccess) {
        free(h0); free(h1); mma_release(st); return -1;
    }
    for (uint32_t r = 0; r < n_rows; r++) {
        const fcs_sym *row = syms + (size_t)r * n_chunks;
        for (uint32_t c = 0; c < n_chunks; c++) {
            int32_t w[4];
            fc_decode_w(&row[c], w);
            for (int i = 0; i < 4; i++) {
                /* self-enforced limb precondition: w1 must fit s8.
                 * |w| <= 160 today (T1), but THIS kernel's exactness
                 * argument owns its own bound. */
                if (w[i] > 16320 || w[i] < -16320) {
                    free(h0); free(h1); mma_release(st); return -2;
                }
                int32_t l0 = ((w[i] + 64) & 127) - 64;
                int32_t l1 = (w[i] - l0) >> 7;
                size_t at = (size_t)r * st->kp + 4u * c + i;
                h0[at] = (int8_t)l0;
                h1[at] = (int8_t)l1;
            }
        }
    }
    cudaMemcpy(st->d_b0, h0, pb, cudaMemcpyHostToDevice);
    cudaMemcpy(st->d_b1, h1, pb, cudaMemcpyHostToDevice);
    free(h0); free(h1);
    *state = st;
    *bytes = 2 * pb;
    return 0;
}

static int mma_gemv_batch_rows(void *state, uint32_t n_rows,
                               uint32_t n_chunks, uint32_t r0, uint32_t r1,
                               const int32_t *xb, uint32_t n_tokens,
                               int64_t *acc)
{
    fc_mma_state *st = (fc_mma_state *)state;
    size_t n = (size_t)n_chunks * 4;
    if (!n_tokens) return 0;
    for (size_t i = 0; i < (size_t)n_tokens * n; i++)
        if (xb[i] >= FC_X_SAFE_MAX || xb[i] <= -FC_X_SAFE_MAX) return -1;

    int rc = -1;
    pthread_mutex_lock(&st->mu);
    uint32_t mp = mma_pad(n_tokens);
    size_t xe = (size_t)n_tokens * n;
    size_t pe = (size_t)mp * st->kp;
    size_t ae = (size_t)n_tokens * n_rows;
    if (st->xb_cap < xe) {
        if (st->d_xb) { cudaFree(st->d_xb); st->d_xb = NULL; }
        st->xb_cap = cudaMalloc(&st->d_xb, xe * sizeof(int32_t))
                     == cudaSuccess ? xe : 0;
    }
    if (st->xp_cap < pe) {
        if (st->d_x0) { cudaFree(st->d_x0); st->d_x0 = NULL; }
        if (st->d_x1) { cudaFree(st->d_x1); st->d_x1 = NULL; }
        if (st->d_x2) { cudaFree(st->d_x2); st->d_x2 = NULL; }
        st->xp_cap = (cudaMalloc(&st->d_x0, pe) == cudaSuccess &&
                      cudaMalloc(&st->d_x1, pe) == cudaSuccess &&
                      cudaMalloc(&st->d_x2, pe) == cudaSuccess) ? pe : 0;
    }
    if (st->accb_cap < ae) {
        if (st->d_accb) { cudaFree(st->d_accb); st->d_accb = NULL; }
        st->accb_cap = cudaMalloc(&st->d_accb, ae * sizeof(int64_t))
                       == cudaSuccess ? ae : 0;
    }
    const int32_t *xsrc = xb;
    {
        int32_t *hx = (int32_t *)cu_pin_ensure(&st->h_xb, &st->hxb_cap,
                                               xe * sizeof(int32_t));
        if (hx) { memcpy(hx, xb, xe * sizeof(int32_t)); xsrc = hx; }
    }
    if (st->d_xb && st->xp_cap && st->d_accb &&
        cudaMemcpy(st->d_xb, xsrc, xe * sizeof(int32_t),
                   cudaMemcpyHostToDevice) == cudaSuccess) {
        uint32_t tb = 256, nb = (uint32_t)((pe + tb - 1) / tb);
        k_mma_xsplit<<<nb, tb>>>(st->d_xb, st->d_x0, st->d_x1, st->d_x2,
                                 n_tokens, (uint32_t)n, mp, st->kp);
        dim3 grid((st->np / MMA_T + MMA_NW - 1) / MMA_NW, mp / MMA_T);
        k_mma_batch<<<grid, 32 * MMA_NW>>>(st->d_x0, st->d_x1, st->d_x2,
                                           st->d_b0, st->d_b1, st->d_accb,
                                           st->kp, n_rows, st->np,
                                           n_tokens);
        int64_t *ha = (int64_t *)cu_pin_ensure(&st->h_acc, &st->hacc_cap,
                                               ae * sizeof(int64_t));
        int64_t *dst = ha ? ha : acc;      /* full-range pageable fallback */
        if (ha || (r0 == 0 && r1 == n_rows)) {
            rc = cudaMemcpy(dst, st->d_accb, ae * sizeof(int64_t),
                            cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
            if (rc == 0 && ha) {
                if (r0 == 0 && r1 == n_rows)
                    memcpy(acc, ha, ae * sizeof(int64_t));
                else
                    for (uint32_t t = 0; t < n_tokens; t++)
                        memcpy(acc + (size_t)t * n_rows + r0,
                               ha + (size_t)t * n_rows + r0,
                               (size_t)(r1 - r0) * sizeof(int64_t));
            }
        } else {
            rc = 0;
            for (uint32_t t = 0; t < n_tokens && rc == 0; t++)
                rc = cudaMemcpy(acc + (size_t)t * n_rows + r0,
                                st->d_accb + (size_t)t * n_rows + r0,
                                (size_t)(r1 - r0) * sizeof(int64_t),
                                cudaMemcpyDeviceToHost) == cudaSuccess
                     ? 0 : -1;
        }
    }
    pthread_mutex_unlock(&st->mu);
    return rc;
}

/* fc_kernel.gemv_batch_dev: the resident-spine entry — device
 * pointers, enqueue-only on `stream`, no gate (caller's, on device),
 * no transfers, no sync. Same kernels as the host batch path, so the
 * T9-gated exactness argument carries over unchanged. */
static int mma_gemv_batch_dev(void *state, uint32_t n_rows,
                              uint32_t n_chunks, const int32_t *d_xb,
                              uint32_t n_tokens, int64_t *d_accb,
                              void *stream)
{
    fc_mma_state *st = (fc_mma_state *)state;
    cudaStream_t sm = (cudaStream_t)stream;
    if (!n_tokens) return 0;
    pthread_mutex_lock(&st->mu);
    uint32_t mp = mma_pad(n_tokens);
    size_t n = (size_t)n_chunks * 4;
    size_t pe = (size_t)mp * st->kp;
    if (st->xp_cap < pe) {
        if (st->d_x0) { cudaFree(st->d_x0); st->d_x0 = NULL; }
        if (st->d_x1) { cudaFree(st->d_x1); st->d_x1 = NULL; }
        if (st->d_x2) { cudaFree(st->d_x2); st->d_x2 = NULL; }
        st->xp_cap = (cudaMalloc(&st->d_x0, pe) == cudaSuccess &&
                      cudaMalloc(&st->d_x1, pe) == cudaSuccess &&
                      cudaMalloc(&st->d_x2, pe) == cudaSuccess) ? pe : 0;
    }
    if (!st->xp_cap) { pthread_mutex_unlock(&st->mu); return -1; }
    uint32_t tb = 256, nb = (uint32_t)((pe + tb - 1) / tb);
    k_mma_xsplit<<<nb, tb, 0, sm>>>(d_xb, st->d_x0, st->d_x1, st->d_x2,
                                    n_tokens, (uint32_t)n, mp, st->kp);
    dim3 grid((st->np / MMA_T + MMA_NW - 1) / MMA_NW, mp / MMA_T);
    k_mma_batch<<<grid, 32 * MMA_NW, 0, sm>>>(st->d_x0, st->d_x1,
                                              st->d_x2, st->d_b0,
                                              st->d_b1, d_accb, st->kp,
                                              n_rows, st->np, n_tokens);
    pthread_mutex_unlock(&st->mu);
    return 0;
}

/* Single-token gemv: the batch path at M=1 (padded to one 16-token
 * tile — wasteful, but this kernel is opt-in for BATCH serving; auto
 * never picks it and decode asks for c16/pk). Out-of-gate defers to
 * the int64 reference like every dq kernel. */
static void mma_gemv(const fcs_sym *syms, uint32_t n_rows,
                     uint32_t n_chunks, uint32_t r0, uint32_t r1,
                     const int32_t *x, int64_t *acc, void *state,
                     void *scratch)
{
    size_t n = (size_t)n_chunks * 4;
    if (fc_absmax(x, n) >= FC_X_SAFE_MAX) {
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
        return;
    }
    if (mma_gemv_batch_rows(state, n_rows, n_chunks, r0, r1, x, 1, acc))
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
}

/* `extern` is REQUIRED here: C++ gives namespace-scope const objects
 * internal linkage even inside extern "C", which would make the
 * registry's extern declarations undefined at link. Designated
 * initializers (in declaration order — the GNU C++ restriction nvcc's
 * host compiler enforces): the fc_kernel struct grows by field
 * insertion as well as appension, and a positional initializer here
 * already misassigned once (the 2026-09 union merge carried positional
 * initializers written before the residency/code/trit fields existed). */
extern const fc_kernel fc_kernel_dq_cuda;
const fc_kernel fc_kernel_dq_cuda = {
    .name            = "dq-cuda",
    .isa             = "cuda",
    .family          = "dequant-and-multiply",
    .note            = "decoded int16 cache in device memory; GPU integer "
                       "MAC with int64 widening, bit-exact vs ref; weight "
                       "traffic bf16-class; opt-in (never auto)",
    .multiplier_free = 0,
    .residency       = FC_RES_MATERIALIZED_DECODED,
    .residency_bits  = 16,
    .rank            = 1,
    .available       = fc_cu_available,
    .prepare_bytes   = cu16_prepare_bytes,
    .prepare         = cu16_prepare,
    .release         = fc_cu_release,
    .scratch_bytes   = fc_dq_scratch,
    .gemv            = cu16_gemv,
    .gemv_async      = cu_gemv_async,
};

extern const fc_kernel fc_kernel_dq_cuda_c16;
const fc_kernel fc_kernel_dq_cuda_c16 = {
    .name            = "dq-cuda-c16",
    .isa             = "cuda",
    .family          = "dequant-and-multiply",
    .note            = "compact 16-bit symbol ids (4 bits/weight traffic) "
                       "+ 512 KiB L2 decode table; GPU integer MAC, "
                       "bit-exact vs ref; opt-in (never auto)",
    .multiplier_free = 0,
    .residency       = FC_RES_IN_REGISTER_DECODE,
    .rank            = 1,
    .available       = fc_cu_available,
    .prepare_bytes   = c16_prepare_bytes,
    .prepare         = c16_prepare,
    .release         = fc_cu_release,
    .scratch_bytes   = fc_dq_scratch,
    .gemv            = c16_gemv,
    .gemv_async      = cu_gemv_async,
    .gemv_batch_rows = c16_gemv_batch_rows,
    .gemv_batch_dev  = c16_gemv_batch_dev,
};

extern const fc_kernel fc_kernel_dq_cuda_pk;
const fc_kernel fc_kernel_dq_cuda_pk = {
    .name            = "dq-cuda-pk",
    .isa             = "cuda",
    .family          = "dequant-and-multiply",
    .note            = "per-row bit-packed class-local ids (1.75-4 "
                       "bits/weight of traffic, the section-6 "
                       "fixed-width rate) + ~1 MiB L2 profile tables; "
                       "warp-per-row integer MAC, bit-exact vs ref; "
                       "opt-in (never auto)",
    .multiplier_free = 0,
    .residency       = FC_RES_IN_REGISTER_DECODE,
    .rank            = 1,
    .available       = fc_cu_available,
    .prepare_bytes   = pk_prepare_bytes,
    .prepare         = pk_prepare,
    .release         = fc_cu_release,
    .scratch_bytes   = fc_dq_scratch,
    .gemv            = pk_gemv,
    .gemv_async      = cu_gemv_async,
    .gemv_wide       = pk_gemv_wide,
    .gemv_batch_rows = pk_gemv_batch_rows,
    .gemv_batch_dev  = pk_gemv_batch_dev,
};

extern const fc_kernel fc_kernel_dq_cuda_mma;
const fc_kernel fc_kernel_dq_cuda_mma = {
    .name            = "dq-cuda-mma",
    .isa             = "cuda-wmma",
    .family          = "dequant-and-multiply",
    .note            = "tensor-core int8-limb batch GEMM (wmma s8, "
                       "radix-2^7 balanced limbs 3x2, s32 accumulate "
                       "with shift sharing, int64 recombine — exact by "
                       "integer associativity); the compute-bound "
                       "prefill lane; opt-in (never auto)",
    .multiplier_free = 0,
    .residency       = FC_RES_MATERIALIZED_DECODED,
    .residency_bits  = 16,
    .rank            = 1,
    .available       = fc_cu_available,
    .prepare_bytes   = mma_prepare_bytes,
    .prepare         = mma_prepare,
    .release         = mma_release,
    .scratch_bytes   = fc_dq_scratch,
    .gemv            = mma_gemv,
    .gemv_batch_rows = mma_gemv_batch_rows,
    .gemv_batch_dev  = mma_gemv_batch_dev,
};

} /* extern "C" */

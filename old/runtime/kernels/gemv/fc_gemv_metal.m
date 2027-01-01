/* fc_gemv_metal.m — dequantize-and-multiply datapath on the Apple GPU.
 *
 * Same family and same contract as fc_gemv_dq.c: the decoded int16 weight
 * cache (exact, fc_decode_w) lives in a unified-memory MTLBuffer, the GEMV
 * is an integer multiply-accumulate on the GPU, and the result must be
 * int64-identical to the `ref` ladder — fc_gemv_test T2/T3 enforce it like
 * any other kernel. Out-of-gate activations (|x| >= 2^15) are handed to
 * the int64 reference on the CPU, never clamped.
 *
 * Accumulation exactness on the GPU: per element |w*x| <= FC_W_MAX * 2^15
 * < 2^23, partial int32 sums are widened into an int64 every 128 elements
 * (2^30 worst case, in range), so no lane ever overflows.
 *
 * Concurrency: the engine may call gemv() from several threads with
 * disjoint row ranges on one context. GPU dispatch shares per-context
 * buffers, so calls are serialized on a mutex — correct, but the win of
 * this kernel is one dispatch for the whole matrix; run the engine
 * single-threaded (FC_THREADS=1) when selecting it.
 *
 * Opt-in only (rank 1): FC_KERNEL=dq-metal. `auto` never picks the GPU.
 */
#if defined(__APPLE__)

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <pthread.h>
#include <string.h>

#include "fc_gemv_int.h"

#define FC_MTL_ALIGN_ELEMS 32               /* match the dq cache layout */

static const char *FC_MTL_SRC =
"#include <metal_stdlib>\n"
"using namespace metal;\n"
"struct P { uint n_elems, row_stride, r0, pad; };\n"
"kernel void gemv_i16(device const short *w   [[buffer(0)]],\n"
"                     device const int   *x   [[buffer(1)]],\n"
"                     device long        *acc [[buffer(2)]],\n"
"                     constant P         &p   [[buffer(3)]],\n"
"                     uint gid [[thread_position_in_grid]]) {\n"
"    const uint row = p.r0 + gid;\n"
"    device const short *wr = w + (ulong)row * p.row_stride;\n"
"    long a64 = 0;\n"
"    int  a32 = 0;\n"
"    uint i = 0;\n"
"    for (; i + 4 <= p.n_elems; i += 4) {\n"
"        a32 += (int)wr[i]   * x[i]   + (int)wr[i+1] * x[i+1]\n"
"             + (int)wr[i+2] * x[i+2] + (int)wr[i+3] * x[i+3];\n"
"        if ((i & 127u) == 124u) { a64 += a32; a32 = 0; }\n"
"    }\n"
"    for (; i < p.n_elems; i++) a32 += (int)wr[i] * x[i];\n"
"    acc[row] = a64 + a32;\n"
"}\n";

typedef struct {
    uint32_t n_elems, row_stride, r0, pad;
} fc_mtl_params;

typedef struct {
    id<MTLBuffer> wbuf, xbuf, accbuf;
    size_t        row_stride;              /* int16 elements */
    uint32_t      n_rows, n_chunks;
    pthread_mutex_t mu;
} fc_mtl_state;

static id<MTLDevice>               g_dev;
static id<MTLCommandQueue>         g_queue;
static id<MTLComputePipelineState> g_pipe;
static int                         g_ready;   /* 0 unknown, 1 ok, -1 failed */

static void fc_mtl_init_once(void)
{
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        @autoreleasepool {
            g_dev = MTLCreateSystemDefaultDevice();
            if (!g_dev) { g_ready = -1; return; }
            NSError *err = nil;
            id<MTLLibrary> lib = [g_dev
                newLibraryWithSource:[NSString stringWithUTF8String:FC_MTL_SRC]
                             options:nil error:&err];
            id<MTLFunction> fn = [lib newFunctionWithName:@"gemv_i16"];
            g_pipe = fn ? [g_dev newComputePipelineStateWithFunction:fn
                                                               error:&err]
                        : nil;
            g_queue = [g_dev newCommandQueue];
            g_ready = (g_pipe && g_queue) ? 1 : -1;
        }
    });
}

static int fc_mtl_available(void)
{
    fc_mtl_init_once();
    return g_ready == 1;
}

static size_t mtl_row_stride(uint32_t n_chunks)
{
    size_t n = (size_t)n_chunks * 4;
    return (n + FC_MTL_ALIGN_ELEMS - 1) / FC_MTL_ALIGN_ELEMS
           * FC_MTL_ALIGN_ELEMS;
}

static size_t fc_mtl_prepare_bytes(uint32_t n_rows, uint32_t n_chunks)
{
    return (size_t)n_rows * mtl_row_stride(n_chunks) * sizeof(int16_t);
}

static void fc_mtl_release(void *state);

static int fc_mtl_prepare(const fs3_sym *syms, uint32_t n_rows,
                          uint32_t n_chunks, void **state, size_t *bytes)
{
    fc_mtl_init_once();
    if (g_ready != 1) return -3;
    fc_mtl_state *st = calloc(1, sizeof *st);
    if (!st) return -1;
    st->n_rows = n_rows;
    st->n_chunks = n_chunks;
    st->row_stride = mtl_row_stride(n_chunks);
    pthread_mutex_init(&st->mu, NULL);

    size_t nb = (size_t)n_rows * st->row_stride * sizeof(int16_t);
    @autoreleasepool {
        /* new* returns an owned (+1) reference under MRC; kept in state. */
        st->wbuf = [g_dev newBufferWithLength:nb
                        options:MTLResourceStorageModeShared];
        st->xbuf = [g_dev newBufferWithLength:st->row_stride * sizeof(int32_t)
                        options:MTLResourceStorageModeShared];
        st->accbuf = [g_dev newBufferWithLength:(size_t)n_rows * sizeof(int64_t)
                          options:MTLResourceStorageModeShared];
    }
    if (!st->wbuf || !st->xbuf || !st->accbuf) { fc_mtl_release(st); return -1; }
    memset(st->wbuf.contents, 0, nb);

    int16_t *w16 = st->wbuf.contents;
    for (uint32_t r = 0; r < n_rows; r++) {
        int16_t *dst = w16 + (size_t)r * st->row_stride;
        const fs3_sym *row = syms + (size_t)r * n_chunks;
        for (uint32_t c = 0; c < n_chunks; c++) {
            int32_t w[4];
            fc_decode_w(&row[c], w);
            for (int i = 0; i < 4; i++) {
                if (w[i] > 32767 || w[i] < -32768) {           /* fail loud */
                    fc_mtl_release(st);
                    return -2;
                }
                dst[4 * (size_t)c + i] = (int16_t)w[i];
            }
        }
    }
    *state = st;
    *bytes = nb;
    return 0;
}

static void fc_mtl_release(void *state)
{
    fc_mtl_state *st = state;
    if (!st) return;
    [st->wbuf release];
    [st->xbuf release];
    [st->accbuf release];
    pthread_mutex_destroy(&st->mu);
    free(st);
}

static void mtl_gemv(const fs3_sym *syms, uint32_t n_rows, uint32_t n_chunks,
                     uint32_t r0, uint32_t r1,
                     const int32_t *x, int64_t *acc, void *state,
                     void *scratch)
{
    fc_mtl_state *st = state;
    size_t n = (size_t)n_chunks * 4;
    if (fc_absmax(x, n) >= FC_X_SAFE_MAX) {
        fc_dq_fallback(syms, n_rows, n_chunks, r0, r1, x, acc, scratch);
        return;
    }
    pthread_mutex_lock(&st->mu);
    @autoreleasepool {
        int32_t *xd = st->xbuf.contents;
        memcpy(xd, x, n * sizeof(int32_t));
        memset(xd + n, 0, (st->row_stride - n) * sizeof(int32_t));
        fc_mtl_params p = { (uint32_t)n, (uint32_t)st->row_stride, r0, 0 };
        id<MTLCommandBuffer> cb = [g_queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:g_pipe];
        [e setBuffer:st->wbuf offset:0 atIndex:0];
        [e setBuffer:st->xbuf offset:0 atIndex:1];
        [e setBuffer:st->accbuf offset:0 atIndex:2];
        [e setBytes:&p length:sizeof p atIndex:3];
        [e dispatchThreads:MTLSizeMake(r1 - r0, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const int64_t *out = st->accbuf.contents;
        memcpy(acc + r0, out + r0, (size_t)(r1 - r0) * sizeof(int64_t));
    }
    pthread_mutex_unlock(&st->mu);
}

const fc_kernel fc_kernel_dq_metal = {
    .name            = "dq-metal",
    .isa             = "metal",
    .family          = "dequant-and-multiply",
    .note            = "decoded int16 cache in unified memory; Apple-GPU "
                       "integer MAC with int64 widening, bit-exact vs ref; "
                       "opt-in (never auto)",
    .multiplier_free = 0,
    .rank            = 1,
    .available       = fc_mtl_available,
    .prepare_bytes   = fc_mtl_prepare_bytes,
    .prepare         = fc_mtl_prepare,
    .release         = fc_mtl_release,
    .scratch_bytes   = fc_dq_scratch,
    .gemv            = mtl_gemv,
};

#endif /* __APPLE__ */

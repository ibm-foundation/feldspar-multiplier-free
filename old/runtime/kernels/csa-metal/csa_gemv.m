// Host harness for the base-beta^2 carry-save GEMV (Metal).
//
// Correctness first (handoff §5.5): the CPU carries an exact int64
// reference (doubled coordinates, quaternion arithmetic) and an exact
// CPU port of the carry-save algorithm; the GPU result must resolve to
// the exact reference value on every output — bit-exact, no tolerance.
// The float path is the comparand; its error vs exact is reported, not
// forgiven. Then timing: native-fp baseline (activations pre-collapsed
// once), float-collapse (collapse every pass), carry-save.
//
// Convention: like fs3_chunk_dot2, values here are doubled — the CSA
// resolve yields 2*<x,u> in doubled z1 coords; the host halves once.
//
// Build: make (clang + Metal.framework, runtime kernel compilation).
// Run from this directory (reads csa_gemv.metal).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <assert.h>
#include "csa_table.h"

#define L_STR 28          // digit positions incl. headroom
#define L_ACT 16          // active (nonzero) positions in generated x

typedef struct { uint32_t m, k, L; } Params;

// ---------------------------------------------------------------- exact CPU

static void hmul64(const int64_t a[4], const int64_t b[4], int64_t r[4]) {
    int64_t p[4] = {
        a[0]*b[0] - a[1]*b[1] - a[2]*b[2] - a[3]*b[3],
        a[0]*b[1] + a[1]*b[0] + a[2]*b[3] - a[3]*b[2],
        a[0]*b[2] - a[1]*b[3] + a[2]*b[0] + a[3]*b[1],
        a[0]*b[3] + a[1]*b[2] - a[2]*b[1] + a[3]*b[0]};
    for (int i = 0; i < 4; i++) {
        assert((p[i] & 1) == 0);
        r[i] = p[i] >> 1;                      // doubled-coords product
    }
}

// value of a joint digit string, doubled coords, Horner (x = sum (2i)^q d_q)
static void xval64(const uint8_t *dig, int L, int64_t v[4]) {
    v[0] = v[1] = v[2] = v[3] = 0;
    for (int q = L - 1; q >= 0; q--) {
        int64_t a = v[0], b = v[1], c = v[2], d = v[3];
        v[0] = -2*b; v[1] = 2*a; v[2] = -2*d; v[3] = 2*c;   // *2i
        const int8_t *p = &csa_joint_pts[4 * dig[q]];
        v[0] += p[0]; v[1] += p[1]; v[2] += p[2]; v[3] += p[3];
    }
}

// exact z1 dot for one output row: sum_j 2^o * z1(x_j * conj(u)), doubled
static void ref_dot(const uint8_t *w, const int64_t (*xv)[4], int k,
                    int64_t out[2]) {
    out[0] = out[1] = 0;
    for (int j = 0; j < k; j++) {
        unsigned u = w[j] & 31u;
        if (u == CSA_WZERO) continue;
        int o = (w[j] >> 5) & 3;
        int64_t uc[4] = {csa_joint_pts[0], 0, 0, 0}; // filled below
        // unit values are the first 24 nrd-1 joint points? NO — use the
        // float table's source: conj(unit) doubled = 2*csa_unit_conj_val.
        uc[0] = (int64_t)(csa_unit_conj_val[4*u]   * 2.0f);
        uc[1] = (int64_t)(csa_unit_conj_val[4*u+1] * 2.0f);
        uc[2] = (int64_t)(csa_unit_conj_val[4*u+2] * 2.0f);
        uc[3] = (int64_t)(csa_unit_conj_val[4*u+3] * 2.0f);
        int64_t pr[4];
        hmul64(xv[j], uc, pr);
        out[0] += pr[0] << o;
        out[1] += pr[1] << o;
    }
}

// CPU port of the carry-save kernel (bit-for-bit the Metal algorithm)
static void cpu_csa(const uint8_t *xdig, const uint8_t *w, int k, int L,
                    uint8_t *S, uint8_t *C) {
    memset(S, 0, L); memset(C, 0, L);
    for (int j = 0; j < k; j++) {
        unsigned u = w[j] & 31u;
        if (u == CSA_WZERO) continue;
        int o = (w[j] >> 5) & 3;
        const uint8_t *rl = &csa_relab_z1[u * 169];
        const uint8_t *ro = &csa_rot[o * 25];
        const uint8_t *xq = &xdig[j * L];
        uint8_t carry = 0;
        for (int q = 0; q < L; q++) {
            uint8_t t = (q >= o) ? ro[rl[xq[q - o]]] : 0;
            int va = csa_half_pts[2*S[q]] + csa_half_pts[2*C[q]]
                   + csa_half_pts[2*t];
            int vb = csa_half_pts[2*S[q]+1] + csa_half_pts[2*C[q]+1]
                   + csa_half_pts[2*t+1];
            unsigned idx = (unsigned)(va + 12) * 25u + (unsigned)(vb + 12);
            assert(csa_half_s[idx] != 0xFF);
            S[q] = csa_half_s[idx];
            C[q] = carry;
            carry = csa_half_c[idx];
        }
        assert(carry == 0 && "top carry: insufficient headroom");
    }
}

// resolve (S, C) to the exact doubled z1 value
static void resolve64(const uint8_t *S, const uint8_t *C, int L,
                      int64_t out[2]) {
    int64_t sa = 0, sb = 0, ca = 0, cb = 0;
    for (int q = L - 1; q >= 0; q--) {
        int64_t t;
        t = sa; sa = -2*sb; sb = 2*t;                       // *2i
        sa += csa_half_pts[2*S[q]]; sb += csa_half_pts[2*S[q]+1];
        t = ca; ca = -2*cb; cb = 2*t;
        ca += csa_half_pts[2*C[q]]; cb += csa_half_pts[2*C[q]+1];
    }
    out[0] = sa + ca; out[1] = sb + cb;
}

// ---------------------------------------------------------------- fixtures

static uint64_t rng_state = 0x243F6A8885A308D3ull;
static uint32_t rnd(void) {   // splitmix-ish, deterministic
    rng_state += 0x9E3779B97F4A7C15ull;
    uint64_t z = rng_state;
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (uint32_t)((z ^ (z >> 31)) >> 32);
}

static void gen_fixture_d(uint8_t *xdig, uint8_t *w, int m, int k, int L,
                          int lact) {
    for (int j = 0; j < k; j++)
        for (int q = 0; q < L; q++)
            xdig[j*L + q] = (q < lact) ? (uint8_t)(rnd() % 169) : 0;
    for (int i = 0; i < m; i++)
        for (int j = 0; j < k; j++) {
            unsigned u = rnd() % 30 < 6 ? CSA_WZERO : rnd() % 24;
            w[i*k + j] = (uint8_t)(u | ((rnd() % 4) << 5));
        }
}

static void gen_fixture(uint8_t *xdig, uint8_t *w, int m, int k, int L) {
    gen_fixture_d(xdig, w, m, k, L, L_ACT);
}

// ---------------------------------------------------------------- main

int main(int argc, char **argv) { @autoreleasepool {
    setbuf(stdout, NULL);
    // ---- golden fixture: CPU CSA vs the Python-generated expectation
    {
        uint8_t S[L_STR], C[L_STR];
        for (int i = 0; i < CSA_GOLD_M; i++) {
            cpu_csa(csa_gold_x, &csa_gold_w[i*CSA_GOLD_K],
                    CSA_GOLD_K, CSA_GOLD_L, S, C);
            int64_t z[2];
            resolve64(S, C, CSA_GOLD_L, z);
            if (z[0] != csa_gold_z1[2*i] || z[1] != csa_gold_z1[2*i+1]) {
                printf("GOLDEN FAIL row %d: got (%lld,%lld) want (%lld,%lld)\n",
                       i, z[0], z[1], csa_gold_z1[2*i], csa_gold_z1[2*i+1]);
                return 1;
            }
        }
        printf("golden: %d rows Python<->C exact PASS\n", CSA_GOLD_M);
    }

    // ---- Metal setup
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) { printf("no Metal device\n"); return 1; }
    NSError *err = nil;
    NSString *src = [NSString stringWithContentsOfFile:@"csa_gemv.metal"
                     encoding:NSUTF8StringEncoding error:&err];
    if (!src) { printf("cannot read csa_gemv.metal: %s\n",
                       err.localizedDescription.UTF8String); return 1; }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) { printf("metal compile: %s\n",
                       err.localizedDescription.UTF8String); return 1; }
    id<MTLComputePipelineState> pCsa =
        [dev newComputePipelineStateWithFunction:
             [lib newFunctionWithName:@"csa_gemv"] error:&err];
    id<MTLComputePipelineState> pCol =
        [dev newComputePipelineStateWithFunction:
             [lib newFunctionWithName:@"collapse_x"] error:&err];
    id<MTLComputePipelineState> pFp =
        [dev newComputePipelineStateWithFunction:
             [lib newFunctionWithName:@"fp_gemv"] error:&err];
    id<MTLComputePipelineState> pIcol =
        [dev newComputePipelineStateWithFunction:
             [lib newFunctionWithName:@"icollapse_x"] error:&err];
    id<MTLComputePipelineState> pInt =
        [dev newComputePipelineStateWithFunction:
             [lib newFunctionWithName:@"int_gemv"] error:&err];
    id<MTLComputePipelineState> pF16 =
        [dev newComputePipelineStateWithFunction:
             [lib newFunctionWithName:@"fp16w_gemv"] error:&err];
    if (!pCsa || !pCol || !pFp || !pIcol || !pInt || !pF16) {
        printf("pipeline fail\n"); return 1; }
    id<MTLCommandQueue> queue = [dev newCommandQueue];

    float unit_val[24*4];                      // conj(conj(u)) = u
    int32_t unit_int[24*4];                    // doubled int coords of u
    for (int u = 0; u < 24; u++) {
        unit_val[4*u]   =  csa_unit_conj_val[4*u];
        unit_val[4*u+1] = -csa_unit_conj_val[4*u+1];
        unit_val[4*u+2] = -csa_unit_conj_val[4*u+2];
        unit_val[4*u+3] = -csa_unit_conj_val[4*u+3];
        for (int c = 0; c < 4; c++)
            unit_int[4*u+c] = (int32_t)(unit_val[4*u+c] * 2.0f);
    }

    // helper to run one csa_gemv dispatch
    __block Params prm; // set per shape; __block so the tables block
                        // sees the CURRENT value, not a creation-time copy
    void (^encodeTables)(id<MTLComputeCommandEncoder>) =
      ^(id<MTLComputeCommandEncoder> e) {
        [e setBytes:&prm length:sizeof prm atIndex:3];
        [e setBytes:csa_half_pts length:sizeof csa_half_pts atIndex:4];
        [e setBytes:csa_half_s length:sizeof csa_half_s atIndex:5];
        [e setBytes:csa_half_c length:sizeof csa_half_c atIndex:6];
        [e setBytes:csa_relab_z1 length:sizeof csa_relab_z1 atIndex:7];
        [e setBytes:csa_rot length:sizeof csa_rot atIndex:8];
      };

    // ---- correctness sweep: >= 1e6 dot products, exact equality
    {
        int m = 8192, k = 96, L = L_STR, iters = 128, checked = 0;
        prm = (Params){(uint32_t)m, (uint32_t)k, (uint32_t)L};
        uint8_t *xd = malloc((size_t)k*L), *wb = malloc((size_t)m*k);
        int64_t (*xv)[4] = malloc((size_t)k * sizeof *xv);
        id<MTLBuffer> bx = [dev newBufferWithLength:(size_t)k*L
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:(size_t)m*k
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:(size_t)m*2*L
                             options:MTLResourceStorageModeShared];
        for (int it = 0; it < iters; it++) {
            gen_fixture(xd, wb, m, k, L);
            memcpy(bx.contents, xd, (size_t)k*L);
            memcpy(bw.contents, wb, (size_t)m*k);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pCsa];
            [e setBuffer:bx offset:0 atIndex:0];
            [e setBuffer:bw offset:0 atIndex:1];
            [e setBuffer:bo offset:0 atIndex:2];
            encodeTables(e);
            [e dispatchThreads:MTLSizeMake(m,1,1)
                threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            for (int j = 0; j < k; j++) xval64(&xd[j*L], L, xv[j]);
            const uint8_t *out = bo.contents;
            for (int i = 0; i < m; i++) {
                int64_t want[2], got[2];
                ref_dot(&wb[i*k], xv, k, want);
                resolve64(&out[i*2*L], &out[i*2*L+L], L, got);
                if (want[0] != got[0] || want[1] != got[1]) {
                    printf("MISMATCH it=%d row=%d got(%lld,%lld) "
                           "want(%lld,%lld)\n", it, i,
                           got[0], got[1], want[0], want[1]);
                    return 1;
                }
                checked++;
            }
        }
        printf("correctness: %d dot products GPU==exact reference: PASS\n",
               checked);
        free(xd); free(wb); free(xv);
    }

    // ---- timing
    printf("\n%-16s %8s %8s %8s %8s | %7s %7s %7s | %s\n",
           "shape(m,k,lact)", "csa ms", "fp ms", "int ms", "f16w ms",
           "csa/fp", "int/fp", "f16w/fp",
           "fp max|rel err| (int bit-exact, asserted)");
    int shapes[][3] = {{2048, 96, L_ACT}, {2048, 512, L_ACT},
                       {256, 96, L_ACT}, {8192, 96, L_ACT},
                       {4096, 4096, 10}, {8192, 2048, 10}};
    for (size_t si = 0; si < sizeof shapes / sizeof *shapes; si++) {
        int m = shapes[si][0], k = shapes[si][1], L = L_STR;
        int lact = shapes[si][2];
        prm = (Params){(uint32_t)m, (uint32_t)k, (uint32_t)L};
        uint8_t *xd = malloc((size_t)k*L), *wb = malloc((size_t)m*k);
        gen_fixture_d(xd, wb, m, k, L, lact);
        id<MTLBuffer> bx = [dev newBufferWithBytes:xd length:(size_t)k*L
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithBytes:wb length:(size_t)m*k
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bo = [dev newBufferWithLength:(size_t)m*2*L
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> bxf = [dev newBufferWithLength:(size_t)k*16
                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> bfo = [dev newBufferWithLength:(size_t)m*4
                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> bxi = [dev newBufferWithLength:(size_t)k*16
                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> bio = [dev newBufferWithLength:(size_t)m*4
                              options:MTLResourceStorageModeShared];
        // pre-dequantized fp16 weight buffer (8 B/chunk vs 1 B coded)
        id<MTLBuffer> bwh = [dev newBufferWithLength:(size_t)m*k*8
                              options:MTLResourceStorageModeShared];
        {
            __fp16 *wh = bwh.contents;
            for (size_t t = 0; t < (size_t)m*k; t++) {
                unsigned u = wb[t] & 31u;
                float sc = (u == CSA_WZERO) ? 0.0f
                         : (float)(1u << ((wb[t] >> 5) & 3u));
                for (int c = 0; c < 4; c++)
                    wh[4*t+c] = (__fp16)(sc * (u == CSA_WZERO ? 0.0f
                                               : unit_val[4*u+c]));
            }
        }
        const int warm = 5, iters = 100;
        double tCsa = 1e9, tFp = 1e9, tCol = 1e9;
        for (int it = 0; it < warm + iters; it++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pCsa];
            [e setBuffer:bx offset:0 atIndex:0];
            [e setBuffer:bw offset:0 atIndex:1];
            [e setBuffer:bo offset:0 atIndex:2];
            encodeTables(e);
            [e dispatchThreads:MTLSizeMake(m,1,1)
                threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            if (it >= warm) { double t = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (t < tCsa) tCsa = t; }
        }
        // collapse once (native-fp baseline uses this xf)
        for (int it = 0; it < warm + iters; it++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pCol];
            [e setBuffer:bx offset:0 atIndex:0];
            [e setBuffer:bxf offset:0 atIndex:1];
            [e setBytes:&prm length:sizeof prm atIndex:2];
            [e setBytes:csa_joint_val length:sizeof csa_joint_val atIndex:3];
            [e dispatchThreads:MTLSizeMake(k,1,1)
                threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            if (it >= warm) { double t = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (t < tCol) tCol = t; }
        }
        for (int it = 0; it < warm + iters; it++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pFp];
            [e setBuffer:bxf offset:0 atIndex:0];
            [e setBuffer:bw offset:0 atIndex:1];
            [e setBuffer:bfo offset:0 atIndex:2];
            [e setBytes:&prm length:sizeof prm atIndex:3];
            [e setBytes:unit_val length:sizeof unit_val atIndex:4];
            [e dispatchThreads:MTLSizeMake(m,1,1)
                threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            if (it >= warm) { double t = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (t < tFp) tFp = t; }
        }
        // integer-collapse path: icollapse once, then int_gemv timed
        double tInt = 1e9;
        {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pIcol];
            [e setBuffer:bx offset:0 atIndex:0];
            [e setBuffer:bxi offset:0 atIndex:1];
            [e setBytes:&prm length:sizeof prm atIndex:2];
            [e setBytes:csa_joint_pts length:sizeof csa_joint_pts atIndex:3];
            [e dispatchThreads:MTLSizeMake(k,1,1)
                threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
        }
        for (int it = 0; it < warm + iters; it++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pInt];
            [e setBuffer:bxi offset:0 atIndex:0];
            [e setBuffer:bw offset:0 atIndex:1];
            [e setBuffer:bio offset:0 atIndex:2];
            [e setBytes:&prm length:sizeof prm atIndex:3];
            [e setBytes:unit_int length:sizeof unit_int atIndex:4];
            [e dispatchThreads:MTLSizeMake(m,1,1)
                threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            if (it >= warm) { double t = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (t < tInt) tInt = t; }
        }
        double tF16 = 1e9;
        for (int it = 0; it < warm + iters; it++) {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:pF16];
            [e setBuffer:bxf offset:0 atIndex:0];
            [e setBuffer:bwh offset:0 atIndex:1];
            [e setBuffer:bfo offset:0 atIndex:2];
            [e setBytes:&prm length:sizeof prm atIndex:3];
            [e dispatchThreads:MTLSizeMake(m,1,1)
                threadsPerThreadgroup:MTLSizeMake(64,1,1)];
            [e endEncoding];
            [cb commit]; [cb waitUntilCompleted];
            if (it >= warm) { double t = (cb.GPUEndTime - cb.GPUStartTime) * 1e3; if (t < tF16) tF16 = t; }
        }
        // min-over-iters protocol: least-interference kernel time

        // fp error vs exact (doubled convention: exact = 2*fp)
        int64_t (*xv)[4] = malloc((size_t)k * sizeof *xv);
        for (int j = 0; j < k; j++) xval64(&xd[j*L], L, xv[j]);
        const float *fo = bfo.contents;
        const int32_t *io = bio.contents;
        double maxrel = 0;
        for (int i = 0; i < m; i++) {
            int64_t want[2];
            ref_dot(&wb[i*k], xv, k, want);
            double w2 = (double)want[0] / 2.0;   // undoubled exact
            double d = fabs(fo[i] - w2);
            double rel = d / (fabs(w2) > 1 ? fabs(w2) : 1);
            if (rel > maxrel) maxrel = rel;
            // int path: dot on doubled x and doubled u = 4<x,u> = 2*want
            if ((int64_t)io[i] != 2 * want[0]) {
                printf("INT PATH MISMATCH row %d: %d vs %lld\n",
                       i, io[i], 2*want[0]);
                return 1;
            }
        }
        free(xv);
        double gbCoded = (double)m*k*1e-6 / tFp;      // GB/s, coded weights
        double gbF16   = (double)m*k*8e-6 / tF16;     // GB/s, fp16 weights
        printf("(%5d,%5d,%2d) %8.3f %8.3f %8.3f %8.3f | %7.2f %7.3f %7.3f | %.1e"
               "   [wgt GB/s: coded %.0f, f16 %.0f]\n",
               m, k, lact, tCsa, tFp, tInt, tF16, tCsa/tFp,
               tInt/tFp, tF16/tFp, maxrel, gbCoded, gbF16);
        free(xd); free(wb);
    }

    printf("\nDRAM bytes/output element (analytic, k=96,L=28): "
           "csa in %d B + out %d B; fp in %d B (xf amortized) + out 4 B; "
           "redundant (S,C) never leaves registers except the final "
           "resolve write.\n", 96*1 + 0, 2*L_STR, 96*1);
    return 0;
} }

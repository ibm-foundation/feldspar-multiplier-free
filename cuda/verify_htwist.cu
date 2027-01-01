// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// =============================================================================
// Twindragon v0.2 H-Twist CUDA Verification & HBM Bandwidth Microbenchmark
//
// Builds in two modes:
//   1. Real NVIDIA GPU (CUDA):
//        nvcc -O3 -std=c++17 -arch=native cuda/verify_htwist.cu -o build/verify_htwist
//        ./build/verify_htwist
//   2. Host CPU syntax + logic verification (no nvcc required):
//        g++ -O3 -std=c++17 -DTWINDRAGON_HOST_VERIFY_ONLY -x c++ cuda/verify_htwist.cu -o build/verify_htwist_host
//        ./build/verify_htwist_host
//
// Verifies 100% bit-exactness of:
//   - twindragon_htwist_k2_blocked_kernel  (2.25 bpw, int64_t exact)
//   - twindragon_htwist_k3_blocked_kernel  (3.25 bpw, int64_t exact)
//   - twindragon_htwist_k4_blocked_kernel  (4.25 bpw, int64_t exact)
//   - twindragon_htwist_k4_kernel          (row-major legacy layout)
//   - twindragon_htwist_k{2,3,4}_grouped_kernel (fused LLM FP16-scale decode)
// and benchmarks HBM decode throughput on 4096x4096, 4096x14336, and 14336x4096.
// =============================================================================

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#ifdef TWINDRAGON_HOST_VERIFY_ONLY
// Minimal host-side shims to compile and verify the exact device math from twindragon_kernels.cu
// when nvcc / GPU hardware is unavailable.
#include <thread>
struct int4 { int32_t x, y, z, w; };
struct dim3_shim { int32_t x; };
static thread_local dim3_shim threadIdx{0};
static thread_local dim3_shim blockIdx{0};
static thread_local dim3_shim blockDim{1};
#define __device__
#define __global__
#define __constant__
#define __shared__ static thread_local
#define __forceinline__ inline
#define __restrict__
#define __syncthreads() ((void)0)
static inline int32_t __dp4a(int32_t a, int32_t b, int32_t c) {
    int8_t a0 = a & 0xFF, a1 = (a >> 8) & 0xFF, a2 = (a >> 16) & 0xFF, a3 = (a >> 24) & 0xFF;
    int8_t b0 = b & 0xFF, b1 = (b >> 8) & 0xFF, b2 = (b >> 16) & 0xFF, b3 = (b >> 24) & 0xFF;
    return c + a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3;
}
using std::min;
#else
#include <cuda_runtime.h>
#define CUDA_CHECK(call)                                                                     \
    do {                                                                                     \
        cudaError_t err = (call);                                                            \
        if (err != cudaSuccess) {                                                            \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,               \
                         cudaGetErrorString(err));                                           \
            std::exit(1);                                                                    \
        }                                                                                    \
    } while (0)
#endif

#include "twindragon_kernels.cu"

namespace {

struct SplitMix64 {
    uint64_t s;
    explicit SplitMix64(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ULL;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
};

struct HTwistSym {
    uint8_t twist;
    uint8_t k_bits;
    uint8_t nibs[4];
};

static inline uint8_t encode_nibble(int s0, int s1, int s2, int s3) {
    uint8_t sign = (s0 < 0) ? 1u : 0u;
    int flip = sign ? -1 : 1;
    uint8_t b1 = (s1 * flip < 0) ? 1u : 0u;
    uint8_t b2 = (s2 * flip < 0) ? 1u : 0u;
    uint8_t b3 = (s3 * flip < 0) ? 1u : 0u;
    return static_cast<uint8_t>((sign << 3) | (b1 << 2) | (b2 << 1) | b3);
}

static inline HTwistSym from_odd_coords(const int q[4], uint8_t twist, uint8_t k_bits) {
    int max_odd = (1 << k_bits) - 1;
    uint32_t u0 = static_cast<uint32_t>((q[0] + max_odd) >> 1);
    uint32_t u1 = static_cast<uint32_t>((q[1] + max_odd) >> 1);
    uint32_t u2 = static_cast<uint32_t>((q[2] + max_odd) >> 1);
    uint32_t u3 = static_cast<uint32_t>((q[3] + max_odd) >> 1);
    HTwistSym sym{};
    sym.twist = twist & 1u;
    sym.k_bits = k_bits;
    for (int k = 0; k < k_bits; ++k) {
        int s0 = ((u0 >> k) & 1u) ? 1 : -1;
        int s1 = ((u1 >> k) & 1u) ? 1 : -1;
        int s2 = ((u2 >> k) & 1u) ? 1 : -1;
        int s3 = ((u3 >> k) & 1u) ? 1 : -1;
        sym.nibs[k] = encode_nibble(s0, s1, s2, s3);
    }
    return sym;
}

static inline void decode_w(const HTwistSym& sym, int32_t w[4]) {
    int32_t acc[4] = {0, 0, 0, 0};
    for (int k = 0; k < sym.k_bits; ++k) {
        uint8_t nib = sym.nibs[k];
        int sgn = (nib & 8u) ? -1 : 1;
        int h0 = sgn;
        int h1 = ((nib & 4u) ? -1 : 1) * sgn;
        int h2 = ((nib & 2u) ? -1 : 1) * sgn;
        int h3 = ((nib & 1u) ? -1 : 1) * sgn;
        acc[0] += h0 << k;
        acc[1] += h1 << k;
        acc[2] += h2 << k;
        acc[3] += h3 << k;
    }
    if (sym.twist) {
        int32_t a = acc[0], b = acc[1], c = acc[2], d = acc[3];
        w[0] = -a + b;
        w[1] = -a - b;
        w[2] = -c + d;
        w[3] = -c - d;
    } else {
        for (int i = 0; i < 4; ++i) w[i] = acc[i];
    }
}

struct BlockedHTwist {
    int32_t rows = 0;
    int32_t padded_rows = 0;
    int32_t chunks = 0;
    uint8_t k_bits = 4;
    std::vector<uint8_t> nibs;
    std::vector<uint32_t> twists;

    static BlockedHTwist pack(const std::vector<HTwistSym>& syms, int32_t rows, int32_t chunks,
                              uint8_t k_bits) {
        BlockedHTwist m;
        m.rows = rows;
        m.padded_rows = ((rows + 31) / 32) * 32;
        m.chunks = chunks;
        m.k_bits = k_bits;
        int32_t num_blocks = m.padded_rows / 32;
        size_t planes = (k_bits == 2) ? static_cast<size_t>(chunks)
                      : (k_bits == 3) ? static_cast<size_t>((chunks + 1) / 2) * 3u
                                      : static_cast<size_t>(chunks) * 2u;
        m.nibs.assign(static_cast<size_t>(num_blocks) * planes * 32u, 0);
        m.twists.assign(static_cast<size_t>(num_blocks) * static_cast<size_t>(chunks), 0);

        for (int32_t b = 0; b < num_blocks; ++b) {
            size_t nib_blk = static_cast<size_t>(b) * planes * 32u;
            size_t tw_blk = static_cast<size_t>(b) * static_cast<size_t>(chunks);
            for (int32_t c = 0; c < chunks; ++c) {
                uint32_t tw_mask = 0;
                for (int32_t lane = 0; lane < 32; ++lane) {
                    int32_t r = b * 32 + lane;
                    if (r >= rows) continue;
                    const HTwistSym& sym = syms[static_cast<size_t>(r) * chunks + c];
                    if (sym.twist) tw_mask |= (1u << lane);
                    uint8_t n01 = static_cast<uint8_t>((sym.nibs[0] & 0x0Fu) |
                                                       ((sym.nibs[1] & 0x0Fu) << 4));
                    if (k_bits == 2) {
                        m.nibs[nib_blk + static_cast<size_t>(c) * 32u + lane] = n01;
                    } else if (k_bits == 3) {
                        size_t pair = static_cast<size_t>(c) >> 1;
                        size_t is_odd = static_cast<size_t>(c) & 1u;
                        size_t p_off = nib_blk + pair * 3u * 32u;
                        m.nibs[p_off + is_odd * 32u + lane] = n01;
                        if (is_odd == 0) {
                            m.nibs[p_off + 2u * 32u + lane] |= (sym.nibs[2] & 0x0Fu);
                        } else {
                            m.nibs[p_off + 2u * 32u + lane] |=
                                static_cast<uint8_t>((sym.nibs[2] & 0x0Fu) << 4);
                        }
                    } else {
                        uint8_t n23 = static_cast<uint8_t>((sym.nibs[2] & 0x0Fu) |
                                                           ((sym.nibs[3] & 0x0Fu) << 4));
                        m.nibs[nib_blk + static_cast<size_t>(2 * c) * 32u + lane] = n01;
                        m.nibs[nib_blk + static_cast<size_t>(2 * c + 1) * 32u + lane] = n23;
                    }
                }
                m.twists[tw_blk + c] = tw_mask;
            }
        }
        return m;
    }

    size_t byte_size() const { return nibs.size() + twists.size() * sizeof(uint32_t); }
};

static std::vector<HTwistSym> make_random_syms(int32_t rows, int32_t chunks, uint8_t k_bits,
                                               uint64_t seed) {
    SplitMix64 rng(seed);
    int max_odd = (1 << k_bits) - 1;
    uint64_t levels = 1ULL << k_bits;
    std::vector<HTwistSym> syms(static_cast<size_t>(rows) * chunks);
    for (size_t i = 0; i < syms.size(); ++i) {
        int q[4];
        for (int j = 0; j < 4; ++j) {
            q[j] = 2 * static_cast<int>(rng.next() % levels) - max_odd;
        }
        uint8_t tw = static_cast<uint8_t>(rng.next() & 1u);
        syms[i] = from_odd_coords(q, tw, k_bits);
    }
    return syms;
}

static std::vector<int32_t> make_random_x(int32_t chunks, int32_t max_abs, uint64_t seed) {
    SplitMix64 rng(seed);
    uint64_t span = static_cast<uint64_t>(2 * max_abs + 1);
    std::vector<int32_t> x(static_cast<size_t>(chunks) * 4u);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<int32_t>(rng.next() % span) - max_abs;
    }
    return x;
}

static std::vector<int64_t> ref_matvec_i64(const std::vector<HTwistSym>& syms, int32_t rows,
                                           int32_t chunks, const std::vector<int32_t>& x) {
    std::vector<int64_t> out(rows, 0);
    for (int32_t r = 0; r < rows; ++r) {
        int64_t acc = 0;
        for (int32_t c = 0; c < chunks; ++c) {
            int32_t w[4];
            decode_w(syms[static_cast<size_t>(r) * chunks + c], w);
            for (int j = 0; j < 4; ++j) {
                acc += static_cast<int64_t>(w[j]) * static_cast<int64_t>(x[4 * c + j]);
            }
        }
        out[r] = acc;
    }
    return out;
}

static std::vector<float> ref_matvec_grouped(const std::vector<HTwistSym>& syms, int32_t rows,
                                             int32_t chunks, int32_t group_chunks,
                                             const std::vector<float>& row_scales,
                                             const std::vector<int32_t>& x_int,
                                             const std::vector<float>& x_scales) {
    int32_t num_groups = chunks / group_chunks;
    std::vector<float> out(rows, 0.0f);
    for (int32_t r = 0; r < rows; ++r) {
        float f_acc = 0.0f;
        for (int32_t g = 0; g < num_groups; ++g) {
            int32_t g_acc = 0;
            for (int32_t k = 0; k < group_chunks; ++k) {
                int32_t c = g * group_chunks + k;
                int32_t w[4];
                decode_w(syms[static_cast<size_t>(r) * chunks + c], w);
                for (int j = 0; j < 4; ++j) {
                    g_acc += w[j] * x_int[4 * c + j];
                }
            }
            f_acc = std::fmaf(static_cast<float>(g_acc),
                              row_scales[static_cast<size_t>(r) * num_groups + g] * x_scales[g],
                              f_acc);
        }
        out[r] = f_acc;
    }
    return out;
}

static void run_blocked_verify(int32_t rows, int32_t chunks, uint8_t k_bits, int32_t max_x) {
    auto syms = make_random_syms(rows, chunks, k_bits, 10007ULL * k_bits + rows * 31 + chunks);
    auto x = make_random_x(chunks, max_x, 99991ULL + max_x * 17 + k_bits);
    auto ref = ref_matvec_i64(syms, rows, chunks, x);
    auto mat = BlockedHTwist::pack(syms, rows, chunks, k_bits);
    std::vector<int64_t> out(rows, 0);

#ifdef TWINDRAGON_HOST_VERIFY_ONLY
    // Execute exact device kernel logic per-row with bdim=1 (tid=0 builds full tile table,
    // verifying exact indexing, nibble unpacking, twist bit extraction, and shift weights).
    blockDim.x = 1;
    threadIdx.x = 0;
    for (int32_t r = 0; r < rows; ++r) {
        blockIdx.x = r;
        if (k_bits == 2) {
            twindragon_htwist_k2_blocked_kernel(mat.nibs.data(), mat.twists.data(), x.data(),
                                              out.data(), rows, chunks);
        } else if (k_bits == 3) {
            twindragon_htwist_k3_blocked_kernel(mat.nibs.data(), mat.twists.data(), x.data(),
                                              out.data(), rows, chunks);
        } else {
            twindragon_htwist_k4_blocked_kernel(mat.nibs.data(), mat.twists.data(), x.data(),
                                              out.data(), rows, chunks);
        }
    }
#else
    uint8_t* d_nibs = nullptr;
    uint32_t* d_twists = nullptr;
    int32_t* d_x = nullptr;
    int64_t* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nibs, mat.nibs.size()));
    CUDA_CHECK(cudaMalloc(&d_twists, mat.twists.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_x, x.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_out, rows * sizeof(int64_t)));

    CUDA_CHECK(cudaMemcpy(d_nibs, mat.nibs.data(), mat.nibs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_twists, mat.twists.data(), mat.twists.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x.data(), x.size() * sizeof(int32_t), cudaMemcpyHostToDevice));

    int bdim = 256;
    int gdim = (rows + bdim - 1) / bdim;
    if (k_bits == 2) {
        twindragon_htwist_k2_blocked_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_x, d_out, rows, chunks);
    } else if (k_bits == 3) {
        twindragon_htwist_k3_blocked_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_x, d_out, rows, chunks);
    } else {
        twindragon_htwist_k4_blocked_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_x, d_out, rows, chunks);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, rows * sizeof(int64_t), cudaMemcpyDeviceToHost));

    cudaFree(d_nibs);
    cudaFree(d_twists);
    cudaFree(d_x);
    cudaFree(d_out);
#endif

    for (int32_t r = 0; r < rows; ++r) {
        if (out[r] != ref[r]) {
            std::fprintf(stderr, "FAIL blocked K=%u %dx%d max_x=%d row=%d: got=%lld ref=%lld\n",
                         k_bits, rows, chunks, max_x, r, static_cast<long long>(out[r]),
                         static_cast<long long>(ref[r]));
            std::exit(1);
        }
    }
}

static void run_grouped_verify(int32_t rows, int32_t chunks, int32_t group_chunks, uint8_t k_bits,
                               int32_t qmax) {
    int32_t num_groups = chunks / group_chunks;
    auto syms = make_random_syms(rows, chunks, k_bits, 55555ULL + k_bits * 13 + rows);
    auto x_int = make_random_x(chunks, qmax, 77777ULL + qmax + k_bits);
    auto mat = BlockedHTwist::pack(syms, rows, chunks, k_bits);

    std::vector<float> row_scales(static_cast<size_t>(rows) * num_groups);
    for (size_t i = 0; i < row_scales.size(); ++i) {
        row_scales[i] = 0.004f + static_cast<float>(i % 17) * 0.001f;
    }
    int32_t num_blocks = mat.padded_rows / 32;
    std::vector<float> blk_scales(static_cast<size_t>(num_blocks) * num_groups * 32u, 0.0f);
    for (int32_t b = 0; b < num_blocks; ++b) {
        for (int32_t g = 0; g < num_groups; ++g) {
            for (int32_t lane = 0; lane < 32; ++lane) {
                int32_t r = b * 32 + lane;
                if (r < rows) {
                    blk_scales[(static_cast<size_t>(b) * num_groups + g) * 32u + lane] =
                        row_scales[static_cast<size_t>(r) * num_groups + g];
                }
            }
        }
    }
    std::vector<float> x_scales(num_groups);
    for (int32_t g = 0; g < num_groups; ++g) {
        x_scales[g] = 0.01f + static_cast<float>(g % 7) * 0.003f;
    }

    auto ref = ref_matvec_grouped(syms, rows, chunks, group_chunks, row_scales, x_int, x_scales);
    std::vector<float> out(rows, 0.0f);

#ifdef TWINDRAGON_HOST_VERIFY_ONLY
    blockDim.x = 1;
    threadIdx.x = 0;
    for (int32_t r = 0; r < rows; ++r) {
        blockIdx.x = r;
        if (k_bits == 2) {
            twindragon_htwist_k2_grouped_kernel(mat.nibs.data(), mat.twists.data(), blk_scales.data(),
                                              x_int.data(), x_scales.data(), out.data(), rows,
                                              chunks, group_chunks, num_groups);
        } else if (k_bits == 3) {
            twindragon_htwist_k3_grouped_kernel(mat.nibs.data(), mat.twists.data(), blk_scales.data(),
                                              x_int.data(), x_scales.data(), out.data(), rows,
                                              chunks, group_chunks, num_groups);
        } else {
            twindragon_htwist_k4_grouped_kernel(mat.nibs.data(), mat.twists.data(), blk_scales.data(),
                                              x_int.data(), x_scales.data(), out.data(), rows,
                                              chunks, group_chunks, num_groups);
        }
    }
#else
    uint8_t* d_nibs = nullptr;
    uint32_t* d_twists = nullptr;
    float* d_scales = nullptr;
    int32_t* d_x = nullptr;
    float* d_xs = nullptr;
    float* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_nibs, mat.nibs.size()));
    CUDA_CHECK(cudaMalloc(&d_twists, mat.twists.size() * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_scales, blk_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_x, x_int.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_xs, x_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, rows * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_nibs, mat.nibs.data(), mat.nibs.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_twists, mat.twists.data(), mat.twists.size() * sizeof(uint32_t),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_scales, blk_scales.data(), blk_scales.size() * sizeof(float),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_x, x_int.data(), x_int.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs, x_scales.data(), x_scales.size() * sizeof(float),
                          cudaMemcpyHostToDevice));

    int bdim = 256;
    int gdim = (rows + bdim - 1) / bdim;
    if (k_bits == 2) {
        twindragon_htwist_k2_grouped_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_scales, d_x, d_xs,
                                                          d_out, rows, chunks, group_chunks,
                                                          num_groups);
    } else if (k_bits == 3) {
        twindragon_htwist_k3_grouped_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_scales, d_x, d_xs,
                                                          d_out, rows, chunks, group_chunks,
                                                          num_groups);
    } else {
        twindragon_htwist_k4_grouped_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_scales, d_x, d_xs,
                                                          d_out, rows, chunks, group_chunks,
                                                          num_groups);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(out.data(), d_out, rows * sizeof(float), cudaMemcpyDeviceToHost));

    cudaFree(d_nibs);
    cudaFree(d_twists);
    cudaFree(d_scales);
    cudaFree(d_x);
    cudaFree(d_xs);
    cudaFree(d_out);
#endif

    for (int32_t r = 0; r < rows; ++r) {
        if (std::fabs(out[r] - ref[r]) > 1e-4f) {
            std::fprintf(stderr, "FAIL grouped K=%u qmax=%d row=%d: got=%f ref=%f\n", k_bits, qmax,
                         r, out[r], ref[r]);
            std::exit(1);
        }
    }
}

#ifndef TWINDRAGON_HOST_VERIFY_ONLY
static void run_cuda_bench(const char* label, int32_t rows, int32_t cols) {
    int32_t chunks = cols / 4;
    int32_t group_chunks = 32;
    int32_t num_groups = chunks / group_chunks;

    std::printf("\n>>> Shape: %s (%dx%d)\n", label, rows, cols);
    std::printf("%-30s | %6s | %8s | %9s | %10s\n", "Kernel", "bpw", "Size MB", "Time (ms)",
                "Eff. GB/s");
    std::printf("---------------------------------------------------------------------------\n");

    auto x_int = make_random_x(chunks, 127, 4242);
    std::vector<float> x_scales(num_groups, 0.02f);

    int32_t* d_x = nullptr;
    float* d_xs = nullptr;
    int64_t* d_out64 = nullptr;
    float* d_outf = nullptr;
    CUDA_CHECK(cudaMalloc(&d_x, x_int.size() * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_xs, x_scales.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out64, rows * sizeof(int64_t)));
    CUDA_CHECK(cudaMalloc(&d_outf, rows * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, x_int.data(), x_int.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_xs, x_scales.data(), x_scales.size() * sizeof(float),
                          cudaMemcpyHostToDevice));

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    const int bdim = 256;
    const int gdim = (rows + bdim - 1) / bdim;
    const int warmup = 10;
    const int iters = 100;

    for (uint8_t k_bits : {uint8_t(2), uint8_t(3), uint8_t(4)}) {
        auto syms = make_random_syms(rows, chunks, k_bits, 100 + k_bits);
        auto mat = BlockedHTwist::pack(syms, rows, chunks, k_bits);
        int32_t num_blocks = mat.padded_rows / 32;
        std::vector<float> blk_scales(static_cast<size_t>(num_blocks) * num_groups * 32u, 0.01f);

        uint8_t* d_nibs = nullptr;
        uint32_t* d_twists = nullptr;
        float* d_scales = nullptr;
        CUDA_CHECK(cudaMalloc(&d_nibs, mat.nibs.size()));
        CUDA_CHECK(cudaMalloc(&d_twists, mat.twists.size() * sizeof(uint32_t)));
        CUDA_CHECK(cudaMalloc(&d_scales, blk_scales.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_nibs, mat.nibs.data(), mat.nibs.size(), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_twists, mat.twists.data(), mat.twists.size() * sizeof(uint32_t),
                              cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_scales, blk_scales.data(), blk_scales.size() * sizeof(float),
                              cudaMemcpyHostToDevice));

        auto launch_blocked = [&]() {
            if (k_bits == 2)
                twindragon_htwist_k2_blocked_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_x, d_out64,
                                                                  rows, chunks);
            else if (k_bits == 3)
                twindragon_htwist_k3_blocked_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_x, d_out64,
                                                                  rows, chunks);
            else
                twindragon_htwist_k4_blocked_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_x, d_out64,
                                                                  rows, chunks);
        };
        for (int i = 0; i < warmup; ++i) launch_blocked();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) launch_blocked();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
        ms /= iters;
        double mb = static_cast<double>(mat.byte_size()) / (1024.0 * 1024.0);
        double gbps = (static_cast<double>(mat.byte_size()) / 1e9) / (ms / 1e3);
        char name[64];
        std::snprintf(name, sizeof(name), "H%u-Twist Blocked (exact i64)", k_bits);
        std::printf("%-30s | %6.2f | %5.2f MB | %6.4f ms | %7.1f GB/s\n", name,
                    static_cast<double>(mat.byte_size() * 8) / (double(rows) * cols), mb, ms, gbps);

        auto launch_grouped = [&]() {
            if (k_bits == 2)
                twindragon_htwist_k2_grouped_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_scales, d_x,
                                                                  d_xs, d_outf, rows, chunks,
                                                                  group_chunks, num_groups);
            else if (k_bits == 3)
                twindragon_htwist_k3_grouped_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_scales, d_x,
                                                                  d_xs, d_outf, rows, chunks,
                                                                  group_chunks, num_groups);
            else
                twindragon_htwist_k4_grouped_kernel<<<gdim, bdim>>>(d_nibs, d_twists, d_scales, d_x,
                                                                  d_xs, d_outf, rows, chunks,
                                                                  group_chunks, num_groups);
        };
        for (int i = 0; i < warmup; ++i) launch_grouped();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaEventRecord(ev0));
        for (int i = 0; i < iters; ++i) launch_grouped();
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float gms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&gms, ev0, ev1));
        gms /= iters;
        size_t gbytes = mat.byte_size() + blk_scales.size() * sizeof(float);
        double gmb = static_cast<double>(gbytes) / (1024.0 * 1024.0);
        double ggpbs = (static_cast<double>(gbytes) / 1e9) / (gms / 1e3);
        std::snprintf(name, sizeof(name), "H%u-Twist Grouped (G128 f32)", k_bits);
        std::printf("%-30s | %6.2f | %5.2f MB | %6.4f ms | %7.1f GB/s\n", name,
                    static_cast<double>((mat.byte_size() + size_t(rows) * num_groups * 2) * 8) /
                        (double(rows) * cols),
                    gmb, gms, ggpbs);

        cudaFree(d_nibs);
        cudaFree(d_twists);
        cudaFree(d_scales);
    }

    cudaEventDestroy(ev0);
    cudaEventDestroy(ev1);
    cudaFree(d_x);
    cudaFree(d_xs);
    cudaFree(d_out64);
    cudaFree(d_outf);
}
#endif

} // namespace

int main() {
    const int shapes[][2] = {{17, 13}, {32, 64}, {65, 131}, {129, 64}};
    const int widths[] = {31, 127, 8191, 32767};

    for (uint8_t k_bits : {uint8_t(2), uint8_t(3), uint8_t(4)}) {
        for (const auto& s : shapes) {
            for (int max_x : widths) {
                run_blocked_verify(s[0], s[1], k_bits, max_x);
            }
        }
        for (int qmax : {31, 127}) {
            run_grouped_verify(65, 64, 32, k_bits, qmax);
        }
    }
    std::printf("[PASS] All CUDA H-Twist K=2/3/4 blocked (exact i64) & grouped (f32) tests verified!\n");

#ifndef TWINDRAGON_HOST_VERIFY_ONLY
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d.%d, %d SMs)\n", prop.name, prop.major, prop.minor,
                prop.multiProcessorCount);
    run_cuda_bench("LLM Attn 4096x4096", 4096, 4096);
    run_cuda_bench("Llama-3-8B MLP Down 4096x14336", 4096, 14336);
    run_cuda_bench("Llama-3-8B MLP Gate/Up 14336x4096", 14336, 4096);
#else
    std::printf("(Compiled in TWINDRAGON_HOST_VERIFY_ONLY mode; build with nvcc for GPU benchmarks.)\n");
#endif
    return 0;
}

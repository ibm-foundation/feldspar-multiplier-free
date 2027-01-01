// Copyright IBM Corp. 2026
// SPDX-License-Identifier: Apache-2.0

// Zero-Dependency Native Apple Silicon Metal GPU Verifier & Benchmark for Twindragon v0.2 H-Twist
//
// Compiles directly using macOS Command Line Tools (no Xcode CLI `metal` or Cargo crates needed —
// compiles `metal/twindragon_htwist.metal` at runtime via Apple's Metal framework!):
//   clang++ -O3 -std=c++17 -fobjc-arc -framework Metal -framework Foundation \
//       metal/bench_metal_native.mm -o target/bench_metal_native
//   ./target/bench_metal_native metal/twindragon_htwist.metal

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <vector>

struct HTwistParams {
    uint32_t rows;
    uint32_t chunks;
};

struct HTwistGroupedParams {
    uint32_t rows;
    uint32_t chunks;
    uint32_t group_chunks;
    uint32_t num_groups;
};

struct HTwistDotParams {
    uint32_t rows;
    uint32_t num_blocks;
    uint32_t block_stride;
};

struct HTwistDotGroupedParams {
    uint32_t rows;
    uint32_t num_blocks;
    uint32_t block_stride;
    uint32_t num_groups;
};

static int64_t eval_dot_row_cpu(
    uint32_t k_bits, uint32_t row, uint32_t nb, uint32_t stride,
    const uint8_t* data, const int8_t* x8
) {
    const uint8_t* row_ptr = data + size_t(row) * nb * stride;
    int32_t max_odd = (1 << k_bits) - 1;
    int64_t acc = 0;
    uint8_t u[256];
    for (uint32_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row_ptr + size_t(b) * stride;
        uint32_t q_bytes = k_bits * 32u;
        uint64_t tw = 0;
        for (int i = 0; i < 8; ++i) tw |= uint64_t(blk[q_bytes + i]) << (8 * i);
        if (k_bits == 2) {
            for (int g = 0; g < 4; ++g)
                for (int i = 0; i < 16; ++i) {
                    uint8_t v = blk[g * 16 + i];
                    u[g * 64 + i]      = v & 3;
                    u[g * 64 + 16 + i] = (v >> 2) & 3;
                    u[g * 64 + 32 + i] = (v >> 4) & 3;
                    u[g * 64 + 48 + i] = v >> 6;
                }
        } else if (k_bits == 3) {
            for (int g = 0; g < 4; ++g)
                for (int i = 0; i < 16; ++i) {
                    uint8_t v = blk[g * 16 + i];
                    u[g * 64 + i]      = v & 3;
                    u[g * 64 + 16 + i] = (v >> 2) & 3;
                    u[g * 64 + 32 + i] = (v >> 4) & 3;
                    u[g * 64 + 48 + i] = v >> 6;
                }
            for (int h = 0; h < 2; ++h)
                for (int i = 0; i < 16; ++i) {
                    uint8_t v = blk[64 + h * 16 + i];
                    for (int p = 0; p < 8; ++p) u[h * 128 + p * 16 + i] |= ((v >> p) & 1) << 2;
                }
        } else {
            for (int g = 0; g < 8; ++g)
                for (int i = 0; i < 16; ++i) {
                    uint8_t v = blk[g * 16 + i];
                    u[g * 32 + i]      = v & 15;
                    u[g * 32 + 16 + i] = v >> 4;
                }
        }
        const int8_t* xb = x8 + size_t(b) * 256u;
        for (int c = 0; c < 64; ++c) {
            int32_t q0 = (int32_t(u[4 * c + 0]) << 1) - max_odd;
            int32_t q1 = (int32_t(u[4 * c + 1]) << 1) - max_odd;
            int32_t q2 = (int32_t(u[4 * c + 2]) << 1) - max_odd;
            int32_t q3 = (int32_t(u[4 * c + 3]) << 1) - max_odd;
            if ((tw >> c) & 1ULL) {
                acc += int64_t(-q0 + q1) * xb[4 * c + 0]
                     + int64_t(-q0 - q1) * xb[4 * c + 1]
                     + int64_t(-q2 + q3) * xb[4 * c + 2]
                     + int64_t(-q2 - q3) * xb[4 * c + 3];
            } else {
                acc += int64_t(q0) * xb[4 * c + 0]
                     + int64_t(q1) * xb[4 * c + 1]
                     + int64_t(q2) * xb[4 * c + 2]
                     + int64_t(q3) * xb[4 * c + 3];
            }
        }
    }
    return acc;
}

static inline void build_t16_cpu(const int32_t x[4], int32_t t[16]) {
    int32_t a = x[0], b = x[1], c = x[2], d = x[3];
    int32_t ab_p = a + b, ab_m = a - b, cd_p = c + d, cd_m = c - d;
    t[0]  = ab_p + cd_p; t[1]  = ab_p + cd_m; t[2]  = ab_p - cd_m; t[3]  = ab_p - cd_p;
    t[4]  = ab_m + cd_p; t[5]  = ab_m + cd_m; t[6]  = ab_m - cd_m; t[7]  = ab_m - cd_p;
    t[8]  = -((b + d) << 1); t[9]  = -((b + c) << 1); t[10] = (c - b) << 1; t[11] = (d - b) << 1;
    t[12] = -((a + d) << 1); t[13] = -((a + c) << 1); t[14] = (c - a) << 1; t[15] = (d - a) << 1;
}

static inline int64_t eval_nib_cpu(const int32_t t[16], uint32_t tw_off, uint32_t nib) {
    int64_t raw = t[tw_off | (nib & 7u)];
    return (nib & 8u) ? -raw : raw;
}

static size_t nib_planes_per_block(uint32_t chunks, uint32_t k_bits) {
    if (k_bits == 2) return chunks;
    if (k_bits == 3) return ((chunks + 1u) / 2u) * 3u;
    return size_t(chunks) * 2u;
}

static int64_t eval_row_cpu(
    uint32_t k_bits, uint32_t row, uint32_t chunks,
    const uint8_t* nibs, const uint32_t* twists, const int32_t* x4
) {
    uint32_t blk = row >> 5;
    uint32_t lane = row & 31u;
    size_t planes = nib_planes_per_block(chunks, k_bits);
    const uint8_t* nib_blk = nibs + size_t(blk) * planes * 32u;
    const uint32_t* tw_blk = twists + size_t(blk) * chunks;

    int64_t acc = 0;
    int32_t t[16];
    for (uint32_t c = 0; c < chunks; ++c) {
        build_t16_cpu(&x4[c * 4], t);
        uint32_t tw_off = ((tw_blk[c] >> lane) & 1u) << 3;
        if (k_bits == 2) {
            uint8_t n01 = nib_blk[c * 32u + lane];
            acc += eval_nib_cpu(t, tw_off, n01 & 0xFu)
                 + (eval_nib_cpu(t, tw_off, n01 >> 4) << 1);
        } else if (k_bits == 3) {
            uint32_t pair = c >> 1, is_odd = c & 1u;
            size_t p_off = size_t(pair) * 3u * 32u;
            uint8_t n01 = nib_blk[p_off + is_odd * 32u + lane];
            uint8_t n2p = nib_blk[p_off + 2u * 32u + lane];
            uint8_t n2 = is_odd ? (n2p >> 4) : (n2p & 0xFu);
            acc += eval_nib_cpu(t, tw_off, n01 & 0xFu)
                 + (eval_nib_cpu(t, tw_off, n01 >> 4) << 1)
                 + (eval_nib_cpu(t, tw_off, n2) << 2);
        } else {
            uint8_t n01 = nib_blk[(2u * c) * 32u + lane];
            uint8_t n23 = nib_blk[(2u * c + 1u) * 32u + lane];
            acc += eval_nib_cpu(t, tw_off, n01 & 0xFu)
                 + (eval_nib_cpu(t, tw_off, n01 >> 4) << 1)
                 + (eval_nib_cpu(t, tw_off, n23 & 0xFu) << 2)
                 + (eval_nib_cpu(t, tw_off, n23 >> 4) << 3);
        }
    }
    return acc;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::fprintf(stderr, "No Metal GPU device available.\n");
            return 1;
        }
        std::printf("Apple Metal GPU Device: %s (Unified Memory: %s)\n",
                    [[device name] UTF8String],
                    [device hasUnifiedMemory] ? "YES" : "NO");

        const char* shader_path = (argc > 1) ? argv[1] : "metal/twindragon_htwist.metal";
        std::ifstream ifs(shader_path);
        if (!ifs) {
            std::fprintf(stderr, "Could not open %s\n", shader_path);
            return 1;
        }
        std::stringstream ss;
        ss << ifs.rdbuf();
        NSString* src = [NSString stringWithUTF8String:ss.str().c_str()];

        NSError* err = nil;
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        id<MTLLibrary> lib = [device newLibraryWithSource:src options:opts error:&err];
        if (!lib) {
            std::fprintf(stderr, "Metal compile error:\n%s\n", [[err localizedDescription] UTF8String]);
            return 1;
        }
        std::printf("Metal runtime compiler accepted %s cleanly!\n\n", shader_path);

        auto make_pipe = [&](const char* name) -> id<MTLComputePipelineState> {
            id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
            assert(fn != nil && "Missing Metal kernel function");
            NSError* perr = nil;
            id<MTLComputePipelineState> p = [device newComputePipelineStateWithFunction:fn error:&perr];
            if (!p) {
                std::fprintf(stderr, "Pipeline error for %s: %s\n", name, [[perr localizedDescription] UTF8String]);
                std::exit(1);
            }
            return p;
        };

        id<MTLComputePipelineState> pipe_k2     = make_pipe("twindragon_htwist_k2_metal");
        id<MTLComputePipelineState> pipe_k3     = make_pipe("twindragon_htwist_k3_metal");
        id<MTLComputePipelineState> pipe_k4     = make_pipe("twindragon_htwist_k4_metal");
        id<MTLComputePipelineState> pipe_k2_1p  = make_pipe("twindragon_htwist_k2_1p_metal");
        id<MTLComputePipelineState> pipe_k4_1p      = make_pipe("twindragon_htwist_k4_1p_metal");
        id<MTLComputePipelineState> pipe_k4_grp     = make_pipe("twindragon_htwist_k4_grouped_metal");
        id<MTLComputePipelineState> pipe_dot_k2     = make_pipe("twindragon_htwist_dot_k2_metal");
        id<MTLComputePipelineState> pipe_dot_k3     = make_pipe("twindragon_htwist_dot_k3_metal");
        id<MTLComputePipelineState> pipe_dot_k4     = make_pipe("twindragon_htwist_dot_k4_metal");
        id<MTLComputePipelineState> pipe_dot_k4_grp = make_pipe("twindragon_htwist_dot_k4_grouped_metal");
        id<MTLCommandQueue> queue = [device newCommandQueue];

        struct Shape { uint32_t rows; uint32_t cols; int iters; const char* label; };
        Shape shapes[] = {
            {4096,  4096,  60, "4096x4096 (LLM attn)"},
            {4096,  14336, 40, "4096x14336 (Llama-3-8B MLP)"},
            {16384, 16384, 15, "16384x16384 (DRAM stream)"},
        };

        uint64_t rng_st = 0xFE1D59A2B3C4D5E6ULL;
        auto next_rng = [&]() {
            rng_st ^= rng_st << 13; rng_st ^= rng_st >> 7; rng_st ^= rng_st << 17;
            return rng_st;
        };

        for (const auto& sh : shapes) {
            uint32_t rows = sh.rows;
            uint32_t padded_rows = ((rows + 31u) / 32u) * 32u;
            uint32_t num_blocks = padded_rows / 32u;
            uint32_t chunks = sh.cols / 4u;
            HTwistParams params{rows, chunks};

            size_t tw_bytes = size_t(num_blocks) * chunks * sizeof(uint32_t);
            id<MTLBuffer> buf_tw   = [device newBufferWithLength:tw_bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_x15  = [device newBufferWithLength:size_t(chunks) * 4 * sizeof(int32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_x6   = [device newBufferWithLength:size_t(chunks) * 4 * sizeof(int32_t) options:MTLResourceStorageModeShared];
            id<MTLBuffer> buf_out  = [device newBufferWithLength:size_t(rows) * sizeof(int64_t) options:MTLResourceStorageModeShared];

            uint32_t* tw_ptr = (uint32_t*)[buf_tw contents];
            int32_t* x15_ptr = (int32_t*)[buf_x15 contents];
            int32_t* x6_ptr  = (int32_t*)[buf_x6 contents];
            int64_t* out_ptr = (int64_t*)[buf_out contents];

            for (size_t i = 0; i < size_t(num_blocks) * chunks; ++i) tw_ptr[i] = uint32_t(next_rng());
            for (size_t i = 0; i < size_t(chunks) * 4; ++i) {
                x15_ptr[i] = int32_t(next_rng() % 65535u) - 32767;
                x6_ptr[i]  = int32_t(next_rng() % 63u) - 31;
            }

            std::printf("=== Apple Metal GPU: %s ===\n", sh.label);
            std::printf("  %-36s | %8s | %9s | %10s | %s\n",
                        "Kernel", "Size MB", "Time ms", "BW GB/s", "GWeights/s");
            std::printf("  --------------------------------------------------------------------------------------\n");

            struct BenchSpec {
                const char* name;
                id<MTLComputePipelineState> pipe;
                uint32_t k_bits;
                bool is_1p;
            };
            BenchSpec specs[] = {
                {"H2-Twist (A15, 4.35 KiB SRAM)", pipe_k2,    2, false},
                {"H2-Twist (A6 1p, 1.09 KiB SRAM)", pipe_k2_1p, 2, true},
                {"H3-Twist (A15, 4.35 KiB SRAM)", pipe_k3,    3, false},
                {"H4-Twist (A15, 4.35 KiB SRAM)", pipe_k4,    4, false},
                {"H4-Twist (A6 1p, 1.09 KiB SRAM)", pipe_k4_1p, 4, true},
            };

            for (const auto& sp : specs) {
                size_t nib_bytes = size_t(num_blocks) * nib_planes_per_block(chunks, sp.k_bits) * 32u;
                id<MTLBuffer> buf_nib = [device newBufferWithLength:nib_bytes options:MTLResourceStorageModeShared];
                uint8_t* nib_ptr = (uint8_t*)[buf_nib contents];
                for (size_t i = 0; i < nib_bytes; ++i) nib_ptr[i] = uint8_t(next_rng());

                id<MTLBuffer> buf_x = sp.is_1p ? buf_x6 : buf_x15;
                int32_t* x_ptr = sp.is_1p ? x6_ptr : x15_ptr;

                auto dispatch_once = [&]() -> double {
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:sp.pipe];
                    [enc setBuffer:buf_nib offset:0 atIndex:0];
                    [enc setBuffer:buf_tw  offset:0 atIndex:1];
                    [enc setBuffer:buf_x   offset:0 atIndex:2];
                    [enc setBuffer:buf_out offset:0 atIndex:3];
                    [enc setBytes:&params length:sizeof(params) atIndex:4];
                    MTLSize tg = MTLSizeMake(256, 1, 1);
                    MTLSize grid = MTLSizeMake(((padded_rows + 255u) / 256u) * 256u, 1, 1);
                    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    return ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1e3;
                };

                // Bit-exact verification on first 32 rows + last row!
                dispatch_once();
                for (uint32_t r = 0; r < 32; ++r) {
                    int64_t ref = eval_row_cpu(sp.k_bits, r, chunks, nib_ptr, tw_ptr, x_ptr);
                    assert(out_ptr[r] == ref && "Metal H-Twist bit-exact mismatch!");
                }
                {
                    uint32_t r_last = rows - 1;
                    int64_t ref = eval_row_cpu(sp.k_bits, r_last, chunks, nib_ptr, tw_ptr, x_ptr);
                    assert(out_ptr[r_last] == ref && "Metal H-Twist last-row mismatch!");
                }

                // Warmup + GPU-timestamped timed runs (excludes CPU submit latency)
                for (int w = 0; w < 5; ++w) dispatch_once();
                double total_gpu_ms = 0.0;
                for (int it = 0; it < sh.iters; ++it) total_gpu_ms += dispatch_once();
                double ms = total_gpu_ms / sh.iters;

                double total_bytes = double(nib_bytes + tw_bytes);
                double mb = total_bytes / (1024.0 * 1024.0);
                double gbs = total_bytes / (ms * 1e-3) / 1e9;
                double gweights = (double(rows) * double(sh.cols)) / (ms * 1e-3) / 1e9;
                std::printf("  %-36s | %8.2f | %9.4f | %10.2f | %8.1f\n",
                            sp.name, mb, ms, gbs, gweights);
            }

            // Also verify + benchmark fused H4-Twist grouped FP16-scale LLM decode kernel (G128)
            {
                uint32_t group_chunks = 32; // 128 weights per group
                uint32_t num_groups = chunks / group_chunks;
                HTwistGroupedParams gp{rows, chunks, group_chunks, num_groups};
                size_t nib_bytes = size_t(num_blocks) * nib_planes_per_block(chunks, 4) * 32u;
                size_t gs_bytes = size_t(num_blocks) * num_groups * 32u * sizeof(float);
                id<MTLBuffer> buf_nib = [device newBufferWithLength:nib_bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_gs  = [device newBufferWithLength:gs_bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_xs  = [device newBufferWithLength:num_groups * sizeof(float) options:MTLResourceStorageModeShared];
                id<MTLBuffer> buf_fo  = [device newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];

                uint8_t* nib_ptr = (uint8_t*)[buf_nib contents];
                float* gs_ptr = (float*)[buf_gs contents];
                float* xs_ptr = (float*)[buf_xs contents];
                float* fo_ptr = (float*)[buf_fo contents];
                for (size_t i = 0; i < nib_bytes; ++i) nib_ptr[i] = uint8_t(next_rng());
                for (size_t i = 0; i < size_t(num_blocks) * num_groups * 32u; ++i) gs_ptr[i] = 0.005f;
                for (uint32_t g = 0; g < num_groups; ++g) xs_ptr[g] = 0.01f;

                auto dispatch_grp = [&]() -> double {
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipe_k4_grp];
                    [enc setBuffer:buf_nib offset:0 atIndex:0];
                    [enc setBuffer:buf_tw  offset:0 atIndex:1];
                    [enc setBuffer:buf_gs  offset:0 atIndex:2];
                    [enc setBuffer:buf_x6  offset:0 atIndex:3];
                    [enc setBuffer:buf_xs  offset:0 atIndex:4];
                    [enc setBuffer:buf_fo  offset:0 atIndex:5];
                    [enc setBytes:&gp length:sizeof(gp) atIndex:6];
                    MTLSize tg = MTLSizeMake(256, 1, 1);
                    MTLSize grid = MTLSizeMake(((padded_rows + 255u) / 256u) * 256u, 1, 1);
                    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    return ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1e3;
                };

                dispatch_grp();
                for (uint32_t r = 0; r < 8; ++r) {
                    int64_t ref_i = eval_row_cpu(4, r, chunks, nib_ptr, tw_ptr, x6_ptr);
                    float ref_f = float(ref_i) * 0.005f * 0.01f;
                    assert(std::fabs(fo_ptr[r] - ref_f) < 1e-2f && "Metal H4 grouped mismatch!");
                }

                for (int w = 0; w < 5; ++w) dispatch_grp();
                double total_gpu_ms = 0.0;
                for (int it = 0; it < sh.iters; ++it) total_gpu_ms += dispatch_grp();
                double ms = total_gpu_ms / sh.iters;

                double total_bytes = double(nib_bytes + tw_bytes + size_t(rows) * num_groups * 2u);
                double mb = total_bytes / (1024.0 * 1024.0);
                double gbs = total_bytes / (ms * 1e-3) / 1e9;
                double gweights = (double(rows) * double(sh.cols)) / (ms * 1e-3) / 1e9;
                std::printf("  %-36s | %8.2f | %9.4f | %10.2f | %8.1f\n",
                            "H4-Twist Grouped G128 (0-mul float)", mb, ms, gbs, gweights);
            }

            // Benchmark high-throughput simdgroup-cooperative integer-dot kernels!
            std::printf("  --------------------------------------------------------------------------------------\n");
            {
                uint32_t nb = chunks / 64u;
                id<MTLBuffer> buf_x8 = [device newBufferWithLength:size_t(nb) * 256u options:MTLResourceStorageModeShared];
                int8_t* x8_ptr = (int8_t*)[buf_x8 contents];
                for (size_t i = 0; i < size_t(nb) * 256u; ++i) x8_ptr[i] = int8_t(int32_t(next_rng() % 255u) - 127);

                struct DotSpec {
                    const char* name;
                    id<MTLComputePipelineState> pipe;
                    uint32_t k_bits;
                };
                DotSpec dspecs[] = {
                    {"H2-Twist Dot (simd_sum, A8)", pipe_dot_k2, 2},
                    {"H3-Twist Dot (simd_sum, A8)", pipe_dot_k3, 3},
                    {"H4-Twist Dot (simd_sum, A8)", pipe_dot_k4, 4},
                };
                for (const auto& ds : dspecs) {
                    uint32_t stride = ds.k_bits * 32u + 8u;
                    size_t data_bytes = size_t(rows) * nb * stride;
                    id<MTLBuffer> buf_d = [device newBufferWithLength:data_bytes options:MTLResourceStorageModeShared];
                    uint8_t* d_ptr = (uint8_t*)[buf_d contents];
                    for (size_t i = 0; i < data_bytes; ++i) d_ptr[i] = uint8_t(next_rng());
                    HTwistDotParams dp{rows, nb, stride};

                    auto dispatch_dot = [&]() -> double {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:ds.pipe];
                        [enc setBuffer:buf_d offset:0 atIndex:0];
                        [enc setBuffer:buf_x8 offset:0 atIndex:1];
                        [enc setBuffer:buf_out offset:0 atIndex:2];
                        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
                        MTLSize tg = MTLSizeMake(128, 1, 1); // 4 simdgroups = 4 rows per TG
                        MTLSize grid = MTLSizeMake(((rows + 3u) / 4u) * 128u, 1, 1);
                        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        return ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1e3;
                    };

                    // Bit-exact verification against CPU reference!
                    dispatch_dot();
                    for (uint32_t r = 0; r < 16; ++r) {
                        int64_t ref = eval_dot_row_cpu(ds.k_bits, r, nb, stride, d_ptr, x8_ptr);
                        assert(out_ptr[r] == ref && "Metal H-Twist Dot bit-exact mismatch!");
                    }
                    {
                        uint32_t r_last = rows - 1;
                        int64_t ref = eval_dot_row_cpu(ds.k_bits, r_last, nb, stride, d_ptr, x8_ptr);
                        assert(out_ptr[r_last] == ref && "Metal H-Twist Dot last-row mismatch!");
                    }

                    for (int w = 0; w < 5; ++w) dispatch_dot();
                    double tot_ms = 0.0;
                    for (int it = 0; it < sh.iters; ++it) tot_ms += dispatch_dot();
                    double ms = tot_ms / sh.iters;

                    double mb = double(data_bytes) / (1024.0 * 1024.0);
                    double gbs = double(data_bytes) / (ms * 1e-3) / 1e9;
                    double gweights = (double(rows) * double(sh.cols)) / (ms * 1e-3) / 1e9;
                    std::printf("  %-36s | %8.2f | %9.4f | %10.2f | %8.1f\n",
                                ds.name, mb, ms, gbs, gweights);
                }

                // Fused H4-Twist Dot G128 LLM decode kernel
                {
                    uint32_t stride = 136u;
                    uint32_t num_groups = nb * 2u;
                    size_t data_bytes = size_t(rows) * nb * stride;
                    id<MTLBuffer> buf_d  = [device newBufferWithLength:data_bytes options:MTLResourceStorageModeShared];
                    id<MTLBuffer> buf_gs = [device newBufferWithLength:size_t(rows) * num_groups * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> buf_xs = [device newBufferWithLength:num_groups * sizeof(float) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> buf_fo = [device newBufferWithLength:rows * sizeof(float) options:MTLResourceStorageModeShared];
                    uint8_t* d_ptr = (uint8_t*)[buf_d contents];
                    float* gs_ptr = (float*)[buf_gs contents];
                    float* xs_ptr = (float*)[buf_xs contents];
                    float* fo_ptr = (float*)[buf_fo contents];
                    for (size_t i = 0; i < data_bytes; ++i) d_ptr[i] = uint8_t(next_rng());
                    for (size_t i = 0; i < size_t(rows) * num_groups; ++i) gs_ptr[i] = 0.005f;
                    for (uint32_t g = 0; g < num_groups; ++g) xs_ptr[g] = 0.01f;
                    HTwistDotGroupedParams dgp{rows, nb, stride, num_groups};

                    auto dispatch_dgrp = [&]() -> double {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
                        [enc setComputePipelineState:pipe_dot_k4_grp];
                        [enc setBuffer:buf_d offset:0 atIndex:0];
                        [enc setBuffer:buf_gs offset:0 atIndex:1];
                        [enc setBuffer:buf_x8 offset:0 atIndex:2];
                        [enc setBuffer:buf_xs offset:0 atIndex:3];
                        [enc setBuffer:buf_fo offset:0 atIndex:4];
                        [enc setBytes:&dgp length:sizeof(dgp) atIndex:5];
                        MTLSize tg = MTLSizeMake(128, 1, 1);
                        MTLSize grid = MTLSizeMake(((rows + 3u) / 4u) * 128u, 1, 1);
                        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        return ([cmd GPUEndTime] - [cmd GPUStartTime]) * 1e3;
                    };

                    dispatch_dgrp();
                    for (uint32_t r = 0; r < 8; ++r) {
                        int64_t ref_i = eval_dot_row_cpu(4, r, nb, stride, d_ptr, x8_ptr);
                        float ref_f = float(ref_i) * 0.005f * 0.01f;
                        assert(std::fabs(fo_ptr[r] - ref_f) < 1e-2f && "Metal H4 Dot Grouped mismatch!");
                    }

                    for (int w = 0; w < 5; ++w) dispatch_dgrp();
                    double tot_ms = 0.0;
                    for (int it = 0; it < sh.iters; ++it) tot_ms += dispatch_dgrp();
                    double ms = tot_ms / sh.iters;

                    double total_bytes = double(data_bytes + size_t(rows) * num_groups * 2u);
                    double mb = total_bytes / (1024.0 * 1024.0);
                    double gbs = total_bytes / (ms * 1e-3) / 1e9;
                    double gweights = (double(rows) * double(sh.cols)) / (ms * 1e-3) / 1e9;
                    std::printf("  %-36s | %8.2f | %9.4f | %10.2f | %8.1f\n\n",
                                "H4-Twist Dot G128 (simd_sum float)", mb, ms, gbs, gweights);
                }
            }
        }
        std::printf("All Metal GPU kernels passed bit-exact / numeric verification!\n");
    }
    return 0;
}
